/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "kernels/tsdf_fusion.hpp"

#include <cmath>
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <float.h>

namespace lfs::training::tsdf_kernels {

    namespace {

        using namespace lfs::training::tsdf_cam;

        constexpr uint32_t kInvalidBlock = 0xffffffffu;
        constexpr uint32_t kOverflowBlock = 0xfffffffeu;
        constexpr uint32_t kSfmAnchorBit = 0x80000000u;
        constexpr uint32_t kSupportCountMask = 0x7fffffffu;
        constexpr int32_t kCoordBias = 1 << 20; // signed 21-bit block range [-1048576, 1048575]
        constexpr uint64_t kCoordMask = (1ull << 21) - 1ull;
        constexpr uint64_t kValidKeyBit = 1ull << 63;

        __device__ __forceinline__ int32_t floor_div8(const int32_t x) {
            const int64_t x64 = static_cast<int64_t>(x);
            return static_cast<int32_t>(x64 >= 0 ? (x64 >> 3) : -(((-x64) + 7) >> 3));
        }

        __device__ __forceinline__ bool world_to_voxel(
            const TsdfGridDevice& grid,
            const float x,
            const float y,
            const float z,
            int32_t& vx,
            int32_t& vy,
            int32_t& vz) {
            const float fx = floorf((x - grid.origin_x) * grid.inv_voxel_size);
            const float fy = floorf((y - grid.origin_y) * grid.inv_voxel_size);
            const float fz = floorf((z - grid.origin_z) * grid.inv_voxel_size);
            constexpr float kMaxVoxelCoord = 8388000.0f; // safely within signed 21-bit block range * 8
            if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) ||
                fabsf(fx) > kMaxVoxelCoord || fabsf(fy) > kMaxVoxelCoord || fabsf(fz) > kMaxVoxelCoord) {
                return false;
            }
            vx = static_cast<int32_t>(fx);
            vy = static_cast<int32_t>(fy);
            vz = static_cast<int32_t>(fz);
            return true;
        }

        __device__ __forceinline__ bool pack_block_key(
            const int32_t bx,
            const int32_t by,
            const int32_t bz,
            uint64_t& out_key) {
            const int64_t ux = static_cast<int64_t>(bx) + kCoordBias;
            const int64_t uy = static_cast<int64_t>(by) + kCoordBias;
            const int64_t uz = static_cast<int64_t>(bz) + kCoordBias;
            if (ux < 0 || ux > static_cast<int64_t>(kCoordMask) ||
                uy < 0 || uy > static_cast<int64_t>(kCoordMask) ||
                uz < 0 || uz > static_cast<int64_t>(kCoordMask)) {
                return false;
            }
            out_key = kValidKeyBit |
                      (static_cast<uint64_t>(ux) & kCoordMask) |
                      ((static_cast<uint64_t>(uy) & kCoordMask) << 21) |
                      ((static_cast<uint64_t>(uz) & kCoordMask) << 42);
            return true;
        }

        __device__ __forceinline__ uint32_t hash_u64(uint64_t x) {
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdull;
            x ^= x >> 33;
            x *= 0xc4ceb9fe1a85ec53ull;
            x ^= x >> 33;
            return static_cast<uint32_t>(x);
        }

        __device__ __forceinline__ bool inside_hull(const TsdfGridDevice& grid, const float x, const float y, const float z) {
            if (!grid.has_hull)
                return true;
            if (x < grid.hull_min_x || x > grid.hull_max_x ||
                y < grid.hull_min_y || y > grid.hull_max_y ||
                z < grid.hull_min_z || z > grid.hull_max_z) {
                return false;
            }
            const float dx = x - grid.hull_cx;
            const float dy = y - grid.hull_cy;
            const float dz = z - grid.hull_cz;
            return (dx * dx + dy * dy + dz * dz) <= grid.hull_max_r2;
        }

        __device__ __forceinline__ uint32_t find_block(
            const TsdfGridDevice& grid,
            const int32_t bx,
            const int32_t by,
            const int32_t bz) {
            uint64_t key = 0;
            if (!pack_block_key(bx, by, bz, key))
                return kInvalidBlock;
            uint32_t slot = hash_u64(key) & grid.table_mask;
            constexpr uint32_t kMaxProbe = 128u;
            for (uint32_t p = 0; p < kMaxProbe; ++p) {
                const uint64_t cur = grid.table[slot].key;
                if (cur == key) {
                    const uint32_t bidx = grid.table[slot].block_index;
                    return (bidx < grid.block_capacity) ? bidx : kInvalidBlock;
                }
                if (cur == 0ull)
                    return kInvalidBlock;
                slot = (slot + 1u) & grid.table_mask;
            }
            return kInvalidBlock;
        }

        __device__ __forceinline__ uint32_t find_or_insert_block(
            const TsdfGridDevice& grid,
            const int32_t bx,
            const int32_t by,
            const int32_t bz) {
            uint64_t key = 0;
            if (!pack_block_key(bx, by, bz, key)) {
                atomicAdd(grid.overflow, 1u);
                return kInvalidBlock;
            }
            uint32_t slot = hash_u64(key) & grid.table_mask;
            constexpr uint32_t kMaxProbe = 128u;
            for (uint32_t p = 0; p < kMaxProbe; ++p) {
                unsigned long long* key_ptr = reinterpret_cast<unsigned long long*>(&grid.table[slot].key);
                uint64_t cur = atomicAdd(key_ptr, 0ull);
                if (cur == 0ull) {
                    const uint64_t prev = atomicCAS(key_ptr, 0ull, key);
                    if (prev == 0ull) {
                        const uint32_t bidx = atomicAdd(grid.block_count, 1u);
                        if (bidx >= grid.block_capacity) {
                            atomicAdd(grid.overflow, 1u);
                            grid.table[slot].block_index = kOverflowBlock;
                            cuda::atomic_ref<uint32_t, cuda::thread_scope_device> state_ref(grid.table[slot].state);
                            state_ref.store(2u, cuda::memory_order_release);
                            return kInvalidBlock;
                        }
                        grid.block_coords[bidx] = TsdfBlockCoord{bx, by, bz, 0u};
                        grid.table[slot].block_index = bidx;
                        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> state_ref(grid.table[slot].state);
                        state_ref.store(2u, cuda::memory_order_release);
                        return bidx;
                    }
                    cur = prev;
                }
                if (cur == key) {
                    // Device-scope acquire wait guarantees visibility of block_coords and block_index.
                    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> state_ref(grid.table[slot].state);
                    while (state_ref.load(cuda::memory_order_acquire) < 2u) {
                    }
                    const uint32_t bidx = grid.table[slot].block_index;
                    return (bidx < grid.block_capacity) ? bidx : kInvalidBlock;
                }
                slot = (slot + 1u) & grid.table_mask;
            }
            atomicAdd(grid.overflow, 1u);
            return kInvalidBlock;
        }

        __device__ __forceinline__ bool read_voxel_sdf(
            const TsdfGridDevice& grid,
            const int32_t vx,
            const int32_t vy,
            const int32_t vz,
            float& out_f,
            float& out_w,
            float& out_var,
            uint32_t& out_sup) {
            const int32_t bx = floor_div8(vx);
            const int32_t by = floor_div8(vy);
            const int32_t bz = floor_div8(vz);
            const uint32_t bidx = find_block(grid, bx, by, bz);
            if (bidx == kInvalidBlock)
                return false;
            const int32_t lx = vx - bx * kBlockSide;
            const int32_t ly = vy - by * kBlockSide;
            const int32_t lz = vz - bz * kBlockSide;
            const TsdfVoxel v = grid.blocks[bidx].voxel[lx + 8 * ly + 64 * lz];
            if (!(v.sum_w > 0.0f) || !isfinite(v.sum_ws) || !isfinite(v.sum_w) || !isfinite(v.sum_ws2))
                return false;
            out_f = v.sum_ws / v.sum_w;
            out_w = v.sum_w;
            out_var = fmaxf(0.0f, v.sum_ws2 / v.sum_w - out_f * out_f);
            out_sup = v.support;
            return isfinite(out_f) && isfinite(out_var);
        }

        __device__ __forceinline__ bool inside_aperture_guard(
            const DepthSeedViewGpu& view,
            const float px,
            const float py) {
            if (!view.has_aperture_guard)
                return true;
            const float dx = px - view.aperture_cx_px;
            const float dy = py - view.aperture_cy_px;
            return (dx * dx + dy * dy) <= view.aperture_r2_px;
        }

        __device__ __forceinline__ bool decode_calibrated_depth(
            const DepthSeedViewGpu& view,
            const float raw_prior,
            const float min_valid_depth,
            float& out_depth) {
            if (!isfinite(raw_prior) || raw_prior <= 0.0f)
                return false;
            if (view.quantized_depth && view.anchor_model == 1 && view.anchor_scale > 0.0f &&
                raw_prior >= 0.99f)
                return false;
            const float fit = view.anchor_scale * raw_prior + view.anchor_shift;
            if (!isfinite(fit) || !(fit > 0.0f))
                return false;
            float d = 0.0f;
            if (view.anchor_model == 1) {
                d = fit;
            } else {
                const float inv_fit = 1.0f / fit;
                if (!isfinite(inv_fit))
                    return false;
                d = inv_fit - view.anchor_floor;
            }
            if (!isfinite(d) || !(d > min_valid_depth))
                return false;
            out_depth = d;
            return true;
        }

        __device__ __forceinline__ bool unproject_camera_ray_and_pose(
            const TsdfCameraModel& cam,
            const float px,
            const float py,
            float (&d_cam)[3],
            float (&R_w2c)[9],
            float (&t_w2c)[3],
            float (&C_w)[3]) {
            if (!cam.valid || !cam.calib_residual_zero)
                return false;
            if (px < 0.0f || px >= static_cast<float>(cam.width) ||
                py < 0.0f || py >= static_cast<float>(cam.height))
                return false;

            if (cam.lens.kind == fast_lfs::rasterization::ProjectionKind::Pinhole) {
                if (!(cam.fx > 0.0f) || !(cam.fy > 0.0f))
                    return false;
                const float ux = (px - cam.cx) / cam.fx;
                const float uy = (py - cam.cy) / cam.fy;
                const float inv = rsqrtf(ux * ux + uy * uy + 1.0f);
                d_cam[0] = ux * inv;
                d_cam[1] = uy * inv;
                d_cam[2] = inv;
            } else {
                if (!unproject_native_ray(cam.undistort, px, py, cam.lens.domain_limit, d_cam))
                    return false;
                const auto rt = fast_lfs::rasterization::native::project<float>(
                    cam.lens, cam.fx, cam.fy, cam.cx, cam.cy, d_cam[0], d_cam[1], d_cam[2]);
                if (!rt.valid)
                    return false;
                const float err = hypotf(rt.mean_x - px, rt.mean_y - py);
                if (!isfinite(err) || err >= 0.1f)
                    return false;
            }

            const float u_rs = rolling_shutter_time(cam, px, py);
            rolling_shutter_pose_at(cam, u_rs, R_w2c, t_w2c, C_w);
            return true;
        }

        __device__ __forceinline__ bool camera_normal_to_world(
            const DepthSeedViewGpu& view,
            const float R_rs[9],
            const float nc[3],
            float (&nw_out)[3]) {
            const float r00 = view.normal_was_world_space ? view.cam.w2c[0] : R_rs[0];
            const float r01 = view.normal_was_world_space ? view.cam.w2c[1] : R_rs[1];
            const float r02 = view.normal_was_world_space ? view.cam.w2c[2] : R_rs[2];
            const float r10 = view.normal_was_world_space ? view.cam.w2c[4] : R_rs[3];
            const float r11 = view.normal_was_world_space ? view.cam.w2c[5] : R_rs[4];
            const float r12 = view.normal_was_world_space ? view.cam.w2c[6] : R_rs[5];
            const float r20 = view.normal_was_world_space ? view.cam.w2c[8] : R_rs[6];
            const float r21 = view.normal_was_world_space ? view.cam.w2c[9] : R_rs[7];
            const float r22 = view.normal_was_world_space ? view.cam.w2c[10] : R_rs[8];

            float nw[3] = {
                r00 * nc[0] + r10 * nc[1] + r20 * nc[2],
                r01 * nc[0] + r11 * nc[1] + r21 * nc[2],
                r02 * nc[0] + r12 * nc[1] + r22 * nc[2],
            };
            const float len = sqrtf(nw[0] * nw[0] + nw[1] * nw[1] + nw[2] * nw[2]);
            if (!isfinite(len) || !(len > 1.0e-6f))
                return false;
            nw_out[0] = nw[0] / len;
            nw_out[1] = nw[1] / len;
            nw_out[2] = nw[2] / len;
            return true;
        }

        __device__ __forceinline__ float apply_depth_cal(
            const DepthSeedViewGpu& view,
            const float d_cam[3],
            const float d_aff_radial) {
            if (!view.has_depth_cal || !(view.depth_cal_ref_length > 0.0f) || !isfinite(view.depth_cal_ref_length))
                return d_aff_radial;
            const float dx = d_cam[0];
            const float dy = d_cam[1];
            const float dz = d_cam[2];
            const float ref_l = view.depth_cal_ref_length;
            const float d_norm = fminf(fmaxf(d_aff_radial / ref_l, 0.05f), 8.0f);
            const float ld = fminf(fmaxf(logf(d_norm), -2.5f), 2.0f);
            const float* b = view.depth_cal_beta;
            const float f = b[0] + b[1] * dx + b[2] * dy + b[3] * dz +
                            b[4] * (dx * dx - dy * dy) + b[5] * dx * dy +
                            b[6] * dx * dz + b[7] * dy * dz +
                            b[8] * ld + b[9] * ld * ld +
                            b[10] * dx * ld + b[11] * dy * ld + b[12] * dz * ld;
            if (!isfinite(f))
                return d_aff_radial;
            return d_aff_radial * expf(fminf(fmaxf(f, -0.35f), 0.35f));
        }

        __device__ __forceinline__ bool decode_pixel_surface(
            const DepthSeedViewGpu& view,
            const int ix,
            const int iy,
            const float mask_thr,
            const float min_valid_depth,
            float (&P_w)[3],
            float (&nw)[3],
            float (&rw)[3],
            float& out_radial_d,
            float& out_cos_inc) {
            if (ix < 0 || iy < 0 || ix >= view.width || iy >= view.height)
                return false;
            const float px = static_cast<float>(ix) + 0.5f;
            const float py = static_cast<float>(iy) + 0.5f;
            if (!inside_aperture_guard(view, px, py))
                return false;
            const size_t pidx = static_cast<size_t>(iy) * static_cast<size_t>(view.width) + static_cast<size_t>(ix);
            if (view.mask != nullptr && view.mask[pidx] < mask_thr)
                return false;
            if (view.ray_state != nullptr &&
                view.ray_state[pidx] != static_cast<uint8_t>(DepthSeedRayState::Finite)) {
                return false;
            }
            float d_cal = 0.0f;
            if (!decode_calibrated_depth(view, view.depth[pidx], min_valid_depth, d_cal))
                return false;

            const size_t plane = static_cast<size_t>(view.width) * static_cast<size_t>(view.height);
            const float nc[3] = {
                view.normal[pidx],
                view.normal[plane + pidx],
                view.normal[2u * plane + pidx],
            };
            const float nnorm = sqrtf(nc[0] * nc[0] + nc[1] * nc[1] + nc[2] * nc[2]);
            if (!isfinite(nnorm) || nnorm < 0.5f)
                return false;

            float d_cam[3], R_rs[9], t_rs[3], C_w[3];
            if (!unproject_camera_ray_and_pose(view.cam, px, py, d_cam, R_rs, t_rs, C_w))
                return false;
            float ray_len = d_cal;
            if (view.use_optical_axis_depth) {
                if (!(d_cam[2] > 1.0e-4f))
                    return false;
                ray_len = d_cal / d_cam[2];
            }
            ray_len = apply_depth_cal(view, d_cam, ray_len);
            if (!isfinite(ray_len) || !(ray_len > min_valid_depth))
                return false;

            rw[0] = R_rs[0] * d_cam[0] + R_rs[3] * d_cam[1] + R_rs[6] * d_cam[2];
            rw[1] = R_rs[1] * d_cam[0] + R_rs[4] * d_cam[1] + R_rs[7] * d_cam[2];
            rw[2] = R_rs[2] * d_cam[0] + R_rs[5] * d_cam[1] + R_rs[8] * d_cam[2];
            const float rlen = sqrtf(rw[0] * rw[0] + rw[1] * rw[1] + rw[2] * rw[2]);
            if (!isfinite(rlen) || !(rlen > 1.0e-6f))
                return false;
            rw[0] /= rlen;
            rw[1] /= rlen;
            rw[2] /= rlen;

            if (!camera_normal_to_world(view, R_rs, nc, nw))
                return false;
            float cos_inc = -(nw[0] * rw[0] + nw[1] * rw[1] + nw[2] * rw[2]);
            if (cos_inc < 0.0f) {
                nw[0] = -nw[0];
                nw[1] = -nw[1];
                nw[2] = -nw[2];
                cos_inc = -cos_inc;
            }
            if (!isfinite(cos_inc) || cos_inc < 0.05f)
                return false;

            P_w[0] = C_w[0] + ray_len * rw[0];
            P_w[1] = C_w[1] + ray_len * rw[1];
            P_w[2] = C_w[2] + ray_len * rw[2];
            out_radial_d = ray_len;
            out_cos_inc = cos_inc;
            return true;
        }

        // Plane-aware 4-neighbor continuity check:
        // Flat grazing roads have n^T (P_nb - P_0) == 0 and pass 100%, while monocular depth
        // ramps across house corners / occlusion edges have huge perpendicular jumps and are rejected!
        __device__ __forceinline__ bool pixel_plane_continuous(
            const DepthSeedViewGpu& view,
            const int ix,
            const int iy,
            const float P0[3],
            const float n0[3],
            const float d0,
            const float voxel_size,
            const float mask_thr,
            const float min_valid_depth) {
            if (ix < 1 || iy < 1 || ix + 1 >= view.width || iy + 1 >= view.height)
                return false;
            const float max_plane_err = fmaxf(2.0f * voxel_size, 0.025f * d0);
            const int offs[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
            for (int k = 0; k < 4; ++k) {
                float Pj[3], nj[3], rj[3];
                float dj = 0.0f, cj = 0.0f;
                if (!decode_pixel_surface(view, ix + offs[k][0], iy + offs[k][1],
                                          mask_thr, min_valid_depth, Pj, nj, rj, dj, cj)) {
                    return false;
                }
                const float dx = Pj[0] - P0[0];
                const float dy = Pj[1] - P0[1];
                const float dz = Pj[2] - P0[2];
                const float e0 = fabsf(n0[0] * dx + n0[1] * dy + n0[2] * dz);
                const float ej = fabsf(nj[0] * dx + nj[1] * dy + nj[2] * dz);
                if (fmaxf(e0, ej) > max_plane_err)
                    return false;
            }
            return true;
        }

        // Convert sRGB [0, 1] -> linear RGB [0, 1] for physically linear multi-view color averaging.
        __device__ __forceinline__ float srgb_to_linear(const float c) {
            const float x = fminf(fmaxf(c, 0.0f), 1.0f);
            return (x <= 0.04045f) ? (x / 12.92f) : powf((x + 0.055f) / 1.055f, 2.4f);
        }

        __device__ __forceinline__ float linear_to_srgb(const float c) {
            const float x = fminf(fmaxf(c, 0.0f), 1.0f);
            return (x <= 0.0031308f) ? (12.92f * x) : (1.055f * powf(x, 1.0f / 2.4f) - 0.055f);
        }

        __device__ __forceinline__ void sample_rgb_linear(
            const DepthSeedViewGpu& view,
            const float px,
            const float py,
            float (&lin_out)[3]) {
            const float fx = fminf(fmaxf(px - 0.5f, 0.0f), static_cast<float>(view.width - 1));
            const float fy = fminf(fmaxf(py - 0.5f, 0.0f), static_cast<float>(view.height - 1));
            const int x0 = static_cast<int>(floorf(fx));
            const int y0 = static_cast<int>(floorf(fy));
            const int x1 = min(x0 + 1, view.width - 1);
            const int y1 = min(y0 + 1, view.height - 1);
            const float wx = fx - static_cast<float>(x0);
            const float wy = fy - static_cast<float>(y0);
            const float w00 = (1.0f - wx) * (1.0f - wy);
            const float w10 = wx * (1.0f - wy);
            const float w01 = (1.0f - wx) * wy;
            const float w11 = wx * wy;
            const size_t plane = static_cast<size_t>(view.width) * static_cast<size_t>(view.height);
            const size_t i00 = static_cast<size_t>(y0) * static_cast<size_t>(view.width) + static_cast<size_t>(x0);
            const size_t i10 = static_cast<size_t>(y0) * static_cast<size_t>(view.width) + static_cast<size_t>(x1);
            const size_t i01 = static_cast<size_t>(y1) * static_cast<size_t>(view.width) + static_cast<size_t>(x0);
            const size_t i11 = static_cast<size_t>(y1) * static_cast<size_t>(view.width) + static_cast<size_t>(x1);
            for (int c = 0; c < 3; ++c) {
                const float* ch = view.rgb + static_cast<size_t>(c) * plane;
                const float val = w00 * srgb_to_linear(ch[i00]) +
                                  w10 * srgb_to_linear(ch[i10]) +
                                  w01 * srgb_to_linear(ch[i01]) +
                                  w11 * srgb_to_linear(ch[i11]);
                lin_out[c] = isfinite(val) ? fminf(fmaxf(val, 0.0f), 1.0f) : 0.25f;
            }
        }

        __global__ void tsdf_init_table_kernel(
            TsdfHashEntry* __restrict__ table,
            const uint32_t table_size) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= table_size)
                return;
            table[i].key = 0ull;
            table[i].block_index = kInvalidBlock;
            table[i].state = 0u;
        }

        constexpr double kAnchorFixedScale = 16777216.0; // 2^24 exact scale-invariant fixed-point

        __global__ void tsdf_load_tile_blocks_kernel(
            const TsdfGridDevice grid,
            const TsdfBlockCoord* __restrict__ tile_coords,
            const uint32_t tile_block_count) {
            const uint32_t bidx = blockIdx.x * blockDim.x + threadIdx.x;
            if (bidx >= tile_block_count || bidx >= grid.block_capacity)
                return;
            const TsdfBlockCoord bc = tile_coords[bidx];
            grid.block_coords[bidx] = TsdfBlockCoord{bc.bx, bc.by, bc.bz, 0u};
            uint64_t key = 0;
            if (!pack_block_key(bc.bx, bc.by, bc.bz, key)) {
                atomicAdd(grid.overflow, 1u);
                return;
            }
            uint32_t slot = hash_u64(key) & grid.table_mask;
            constexpr uint32_t kMaxProbe = 128u;
            for (uint32_t p = 0; p < kMaxProbe; ++p) {
                unsigned long long* key_ptr = reinterpret_cast<unsigned long long*>(&grid.table[slot].key);
                const uint64_t prev = atomicCAS(key_ptr, 0ull, key);
                if (prev == 0ull || prev == key) {
                    grid.table[slot].block_index = bidx;
                    grid.table[slot].state = 2u;
                    return;
                }
                slot = (slot + 1u) & grid.table_mask;
            }
            atomicAdd(grid.overflow, 1u);
        }

        // --- Pass 0: SfM / Surface-Seed Anchor Allocation & Deterministic Fixed-Point Stamping ---

        __global__ void tsdf_anchor_allocate_kernel(
            const TsdfGridDevice grid,
            const float* __restrict__ positions,
            const float* __restrict__ normals,
            const float* __restrict__ planarity,
            const uint32_t n_points,
            const float min_planarity) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n_points)
                return;
            if (planarity != nullptr && (!isfinite(planarity[i]) || planarity[i] < min_planarity))
                return;
            const float px = positions[i * 3u + 0u];
            const float py = positions[i * 3u + 1u];
            const float pz = positions[i * 3u + 2u];
            const float nx = normals[i * 3u + 0u];
            const float ny = normals[i * 3u + 1u];
            const float nz = normals[i * 3u + 2u];
            if (!isfinite(px) || !isfinite(py) || !isfinite(pz) ||
                !isfinite(nx) || !isfinite(ny) || !isfinite(nz))
                return;
            if ((nx * nx + ny * ny + nz * nz) < 0.25f)
                return;
            if (!inside_hull(grid, px, py, pz))
                return;

            int32_t cx = 0, cy = 0, cz = 0;
            if (!world_to_voxel(grid, px, py, pz, cx, cy, cz))
                return;
            const int32_t bx0 = floor_div8(cx - 1), bx1 = floor_div8(cx + 1);
            const int32_t by0 = floor_div8(cy - 1), by1 = floor_div8(cy + 1);
            const int32_t bz0 = floor_div8(cz - 1), bz1 = floor_div8(cz + 1);
            for (int32_t bz = bz0; bz <= bz1; ++bz)
                for (int32_t by = by0; by <= by1; ++by)
                    for (int32_t bx = bx0; bx <= bx1; ++bx)
                        static_cast<void>(find_or_insert_block(grid, bx, by, bz));
        }

        __global__ void tsdf_anchor_stamp_fixed_kernel(
            const TsdfGridDevice grid,
            const float* __restrict__ positions,
            const float* __restrict__ normals,
            const float* __restrict__ planarity,
            const uint32_t n_points,
            const float min_planarity,
            TsdfAnchorFixedVoxel* __restrict__ anchor_scratch) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n_points)
                return;
            const float plan = (planarity != nullptr) ? planarity[i] : 1.0f;
            if (!isfinite(plan) || plan < min_planarity)
                return;
            const float px = positions[i * 3u + 0u];
            const float py = positions[i * 3u + 1u];
            const float pz = positions[i * 3u + 2u];
            float nx = normals[i * 3u + 0u];
            float ny = normals[i * 3u + 1u];
            float nz = normals[i * 3u + 2u];
            const float nlen = sqrtf(nx * nx + ny * ny + nz * nz);
            if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(nlen) || nlen < 0.5f)
                return;
            if (!inside_hull(grid, px, py, pz))
                return;
            nx /= nlen;
            ny /= nlen;
            nz /= nlen;

            const float v = grid.voxel_size;
            // Dimensionless scale-invariant weight w_norm = w_anchor * v^2 in [3.43, 6.86].
            const double w_norm =
                (0.5 + 0.5 * static_cast<double>(fminf(fmaxf(plan, 0.0f), 1.0f))) /
                (0.25 * 0.25 + 1.0 / 12.0);
            const float mu_anchor = 1.7320508f * v;

            int32_t cx = 0, cy = 0, cz = 0;
            if (!world_to_voxel(grid, px, py, pz, cx, cy, cz))
                return;
            for (int32_t dz = -1; dz <= 1; ++dz) {
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        const int32_t vx = cx + dx;
                        const int32_t vy = cy + dy;
                        const int32_t vz = cz + dz;
                        const float Xx = grid.origin_x + (static_cast<float>(vx) + 0.5f) * v;
                        const float Xy = grid.origin_y + (static_cast<float>(vy) + 0.5f) * v;
                        const float Xz = grid.origin_z + (static_cast<float>(vz) + 0.5f) * v;
                        const float rx = Xx - px;
                        const float ry = Xy - py;
                        const float rz = Xz - pz;
                        const float s = nx * rx + ny * ry + nz * rz;
                        if (fabsf(s) > mu_anchor)
                            continue;
                        const float tx = rx - s * nx;
                        const float ty = ry - s * ny;
                        const float tz = rz - s * nz;
                        if ((tx * tx + ty * ty + tz * tz) > (1.5f * v) * (1.5f * v))
                            continue;
                        const int32_t bx = floor_div8(vx);
                        const int32_t by = floor_div8(vy);
                        const int32_t bz = floor_div8(vz);
                        const uint32_t bidx = find_block(grid, bx, by, bz);
                        if (bidx == kInvalidBlock)
                            continue;
                        const int32_t lx = vx - bx * kBlockSide;
                        const int32_t ly = vy - by * kBlockSide;
                        const int32_t lz = vz - bz * kBlockSide;
                        const size_t vidx =
                            static_cast<size_t>(bidx) * static_cast<size_t>(kBlockVoxels) +
                            static_cast<size_t>(lx + 8 * ly + 64 * lz);
                        const double s_norm = static_cast<double>(s) / static_cast<double>(v);
                        const int64_t ws_q = llround(w_norm * s_norm * kAnchorFixedScale);
                        const uint64_t w_q = static_cast<uint64_t>(llround(w_norm * kAnchorFixedScale));
                        const uint64_t ws2_q = static_cast<uint64_t>(llround(w_norm * s_norm * s_norm * kAnchorFixedScale));
                        atomicAdd(reinterpret_cast<unsigned long long*>(&anchor_scratch[vidx].sum_ws_q),
                                  static_cast<unsigned long long>(ws_q));
                        atomicAdd(reinterpret_cast<unsigned long long*>(&anchor_scratch[vidx].sum_w_q),
                                  static_cast<unsigned long long>(w_q));
                        atomicAdd(reinterpret_cast<unsigned long long*>(&anchor_scratch[vidx].sum_ws2_q),
                                  static_cast<unsigned long long>(ws2_q));
                    }
                }
            }
        }

        __global__ void tsdf_anchor_commit_fixed_kernel(
            const TsdfGridDevice grid,
            const uint32_t block_count,
            const TsdfAnchorFixedVoxel* __restrict__ anchor_scratch) {
            const uint32_t bidx = blockIdx.x;
            if (bidx >= block_count || bidx >= grid.block_capacity)
                return;
            const double v = static_cast<double>(grid.voxel_size);
            const double inv_scale_v2 = 1.0 / (kAnchorFixedScale * v * v);
            const double inv_scale_v = 1.0 / (kAnchorFixedScale * v);
            const double inv_scale = 1.0 / kAnchorFixedScale;
            for (uint32_t tid = threadIdx.x; tid < static_cast<uint32_t>(kBlockVoxels); tid += blockDim.x) {
                const size_t vidx = static_cast<size_t>(bidx) * static_cast<size_t>(kBlockVoxels) + tid;
                const TsdfAnchorFixedVoxel av = anchor_scratch[vidx];
                if (av.sum_w_q == 0ull)
                    continue;
                TsdfVoxel& vox = grid.blocks[bidx].voxel[tid];
                vox.sum_w += static_cast<float>(static_cast<double>(av.sum_w_q) * inv_scale_v2);
                vox.sum_ws += static_cast<float>(static_cast<double>(av.sum_ws_q) * inv_scale_v);
                vox.sum_ws2 += static_cast<float>(static_cast<double>(av.sum_ws2_q) * inv_scale);
                vox.support |= kSfmAnchorBit;
            }
        }

        // --- Pass 1a: Per-View Narrow-Band Perpendicular Block Allocation / Discovery ---

        __global__ void tsdf_discover_view_kernel(
            const TsdfGridDevice grid,
            const DepthSeedViewGpu view,
            const float mask_valid_threshold,
            const float min_valid_depth) {
            const int ix = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int iy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (ix < 1 || iy < 1 || ix + 1 >= view.width || iy + 1 >= view.height)
                return;
            float P[3], nw[3], rw[3];
            float d_rad = 0.0f, cos_inc = 0.0f;
            if (!decode_pixel_surface(view, ix, iy, mask_valid_threshold, min_valid_depth,
                                      P, nw, rw, d_rad, cos_inc)) {
                return;
            }
            if (!inside_hull(grid, P[0], P[1], P[2]))
                return;
            if (!pixel_plane_continuous(view, ix, iy, P, nw, d_rad,
                                        grid.voxel_size, mask_valid_threshold, min_valid_depth)) {
                return;
            }
            const float mu = grid.trunc_dist;
            const float offsets[3] = {-mu, 0.0f, mu};
            int32_t prev_bx = 0x7fffffff, prev_by = 0x7fffffff, prev_bz = 0x7fffffff;
            for (int k = 0; k < 3; ++k) {
                const float qx = P[0] + offsets[k] * nw[0];
                const float qy = P[1] + offsets[k] * nw[1];
                const float qz = P[2] + offsets[k] * nw[2];
                int32_t vx = 0, vy = 0, vz = 0;
                if (!world_to_voxel(grid, qx, qy, qz, vx, vy, vz))
                    continue;
                const int32_t bx = floor_div8(vx);
                const int32_t by = floor_div8(vy);
                const int32_t bz = floor_div8(vz);
                if (bx == prev_bx && by == prev_by && bz == prev_bz)
                    continue;
                prev_bx = bx;
                prev_by = by;
                prev_bz = bz;
                static_cast<void>(find_or_insert_block(grid, bx, by, bz));
            }
        }

        __global__ void tsdf_allocate_view_kernel(
            const TsdfGridDevice grid,
            const DepthSeedViewGpu view,
            const float mask_valid_threshold,
            const float min_valid_depth,
            const uint32_t view_stamp,
            uint32_t* __restrict__ active_blocks,
            uint32_t* __restrict__ active_count,
            const uint32_t max_active_blocks,
            const bool lookup_only) {
            const int ix = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int iy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (ix < 1 || iy < 1 || ix + 1 >= view.width || iy + 1 >= view.height)
                return;

            float P[3], nw[3], rw[3];
            float d_rad = 0.0f, cos_inc = 0.0f;
            if (!decode_pixel_surface(view, ix, iy, mask_valid_threshold, min_valid_depth,
                                      P, nw, rw, d_rad, cos_inc)) {
                return;
            }
            if (!inside_hull(grid, P[0], P[1], P[2]))
                return;
            if (!pixel_plane_continuous(view, ix, iy, P, nw, d_rad,
                                        grid.voxel_size, mask_valid_threshold, min_valid_depth)) {
                return;
            }

            // Allocate (or look up) blocks along the compact perpendicular band [P - mu*n, P + mu*n].
            const float mu = grid.trunc_dist;
            const float offsets[3] = {-mu, 0.0f, mu};
            int32_t prev_bx = 0x7fffffff, prev_by = 0x7fffffff, prev_bz = 0x7fffffff;
            for (int k = 0; k < 3; ++k) {
                const float qx = P[0] + offsets[k] * nw[0];
                const float qy = P[1] + offsets[k] * nw[1];
                const float qz = P[2] + offsets[k] * nw[2];
                int32_t vx = 0, vy = 0, vz = 0;
                if (!world_to_voxel(grid, qx, qy, qz, vx, vy, vz))
                    continue;
                const int32_t bx = floor_div8(vx);
                const int32_t by = floor_div8(vy);
                const int32_t bz = floor_div8(vz);
                if (bx == prev_bx && by == prev_by && bz == prev_bz)
                    continue;
                prev_bx = bx;
                prev_by = by;
                prev_bz = bz;
                const uint32_t bidx = lookup_only
                                          ? find_block(grid, bx, by, bz)
                                          : find_or_insert_block(grid, bx, by, bz);
                if (bidx == kInvalidBlock)
                    continue;
                if (atomicExch(&grid.block_coords[bidx].last_view_stamp, view_stamp) != view_stamp) {
                    const uint32_t pos = atomicAdd(active_count, 1u);
                    if (pos < max_active_blocks)
                        active_blocks[pos] = bidx;
                }
            }
        }

        // --- Pass 1b: Block-Centric Gather TSDF Integration (512 threads/block, ZERO atomics!) ---

        __global__ void tsdf_integrate_view_kernel(
            const TsdfGridDevice grid,
            const DepthSeedViewGpu view,
            const float mask_valid_threshold,
            const float min_valid_depth,
            const uint32_t* __restrict__ active_blocks,
            const uint32_t active_count) {
            const uint32_t ab = blockIdx.x;
            if (ab >= active_count)
                return;
            const uint32_t bidx = active_blocks[ab];
            if (bidx >= grid.block_capacity)
                return;

            const TsdfBlockCoord bc = grid.block_coords[bidx];
            const float v = grid.voxel_size;
            const float f_eff = fmaxf(0.5f * (view.cam.fx + view.cam.fy), 1.0f);
            const float px_rad = 1.0f / f_eff;

            for (uint32_t tid = threadIdx.x; tid < static_cast<uint32_t>(kBlockVoxels); tid += blockDim.x) {
                const int32_t lx = static_cast<int32_t>(tid & 7u);
                const int32_t ly = static_cast<int32_t>((tid >> 3) & 7u);
                const int32_t lz = static_cast<int32_t>(tid >> 6);

                const float X[3] = {
                    grid.origin_x + (static_cast<float>(bc.bx * kBlockSide + lx) + 0.5f) * v,
                    grid.origin_y + (static_cast<float>(bc.by * kBlockSide + ly) + 0.5f) * v,
                    grid.origin_z + (static_cast<float>(bc.bz * kBlockSide + lz) + 0.5f) * v,
                };
                if (!inside_hull(grid, X[0], X[1], X[2]))
                    continue;

                float px = 0.0f, py = 0.0f, d_x = 0.0f;
                if (!project_world_point(view.cam, X, px, py, d_x))
                    continue;
                if (!(d_x > min_valid_depth))
                    continue;
                if (!inside_aperture_guard(view, px, py))
                    continue;
                const int ix = static_cast<int>(floorf(px));
                const int iy = static_cast<int>(floorf(py));
                if (ix < 1 || iy < 1 || ix + 1 >= view.width || iy + 1 >= view.height)
                    continue;

                // Check 4 nearest mask taps strictly inside mask & aperture.
                if (view.mask != nullptr) {
                    const int x0 = static_cast<int>(floorf(px - 0.5f));
                    const int y0 = static_cast<int>(floorf(py - 0.5f));
                    if (x0 < 0 || y0 < 0 || x0 + 1 >= view.width || y0 + 1 >= view.height)
                        continue;
                    const int w = view.width;
                    if (view.mask[y0 * w + x0] < mask_valid_threshold ||
                        view.mask[y0 * w + x0 + 1] < mask_valid_threshold ||
                        view.mask[(y0 + 1) * w + x0] < mask_valid_threshold ||
                        view.mask[(y0 + 1) * w + x0 + 1] < mask_valid_threshold) {
                        continue;
                    }
                }

                float P_obs[3], nw[3], rw[3];
                float d_obs = 0.0f, cos_inc = 0.0f;
                if (!decode_pixel_surface(view, ix, iy, mask_valid_threshold, min_valid_depth,
                                          P_obs, nw, rw, d_obs, cos_inc)) {
                    continue;
                }
                if (!pixel_plane_continuous(view, ix, iy, P_obs, nw, d_obs,
                                            v, mask_valid_threshold, min_valid_depth)) {
                    continue;
                }

                // Exact world-space oriented perpendicular signed distance:
                // positive in front of surface (camera side), negative behind surface!
                const float s_perp = nw[0] * (X[0] - P_obs[0]) +
                                     nw[1] * (X[1] - P_obs[1]) +
                                     nw[2] * (X[2] - P_obs[2]);
                // Curless & Levoy (1996) guarded asymmetric perpendicular TSDF update:
                //   - Behind surface (s_perp < -trunc): occluded -> DO NOTHING (zero erosion!).
                //   - Narrow surface band (|s_perp| <= trunc): exact unbiased signed perpendicular distance.
                //   - Guard zone (trunc < s_perp <= 1.25*trunc): neutral (zero bias on grazing road depth noise!).
                //   - Confirmed open front free space (1.25*trunc < s_perp <= 4*trunc, strictly in front along ray,
                //     non-grazing cos_inc >= 0.20): gentle +trunc push kills parallel floating ghost sheets!
                if (!isfinite(s_perp) || s_perp < -grid.trunc_dist || s_perp > 4.0f * grid.trunc_dist)
                    continue;
                const bool is_front_freespace = (s_perp > 1.25f * grid.trunc_dist);
                if (s_perp > grid.trunc_dist && !is_front_freespace)
                    continue;
                if (is_front_freespace && (d_x >= d_obs - 1.25f * grid.trunc_dist || cos_inc < 0.20f))
                    continue;
                const float s_eff = is_front_freespace ? grid.trunc_dist : s_perp;

                // Check orthogonal distance from voxel X to the pixel's viewing ray (P_obs, rw)
                // rather than raw plane-tangent displacement (a voxel displaced by s_perp
                // off a grazing road naturally shifts |s_perp|*tan(theta) along the road plane; the
                // orthogonal ray-distance check preserves 100% of grazing road voxels while rejecting
                // any unprojection mismatch!).
                if (!is_front_freespace) {
                    const float ux = X[0] - P_obs[0];
                    const float uy = X[1] - P_obs[1];
                    const float uz = X[2] - P_obs[2];
                    const float along = ux * rw[0] + uy * rw[1] + uz * rw[2];
                    const float rx = ux - along * rw[0];
                    const float ry = uy - along * rw[1];
                    const float rz = uz - along * rw[2];
                    const float max_ray_off = fmaxf(1.5f * v, 1.5f * d_obs * px_rad);
                    if ((rx * rx + ry * ry + rz * rz) > max_ray_off * max_ray_off)
                        continue;
                }

                // Discretization- and calibration-aware inverse-variance weight:
                // Incorporates per-camera measured held-out relative residual plus physical angular/pitch
                // uncertainty sigma_ang = 0.5 * sigma_rel_cam * d_obs, giving natural 1/d^2 falloff
                // so close views dominate over distant grazing views without scene-specific distance caps.
                const float sigma_rel_cam = fmaxf(view.depth_cal_sigma_rel, 0.015f);
                const float sigma_d = fmaxf(sigma_rel_cam * d_obs, 0.5f * v);
                const float sigma_ang = 0.5f * sigma_rel_cam * d_obs;
                const float sigma_px = d_obs * px_rad;
                const float sigma_perp2 = (sigma_d * cos_inc) * (sigma_d * cos_inc) +
                                          sigma_ang * sigma_ang +
                                          sigma_px * sigma_px +
                                          (v * v) / 12.0f;
                const float w_base = (sigma_perp2 > 0.0f) ? (1.0f / sigma_perp2) : 0.0f;
                const float w = is_front_freespace ? (0.25f * w_base) : w_base;

                TsdfVoxel& vox = grid.blocks[bidx].voxel[tid];
                vox.sum_ws += w * s_eff;
                vox.sum_w += w;
                vox.sum_ws2 += w * s_eff * s_eff;
                if (!is_front_freespace) {
                    const uint32_t cnt = vox.support & kSupportCountMask;
                    if (cnt < kSupportCountMask)
                        vox.support = (vox.support & kSfmAnchorBit) | (cnt + 1u);
                }
            }
        }

        // --- Pass 2: Deterministic 2-Pass 3-Axis Zero-Crossing Extraction (ZERO crossing cap!) ---

        __device__ __forceinline__ uint64_t pack_crossing_key(
            const int32_t vx,
            const int32_t vy,
            const int32_t vz,
            const int axis) {
            constexpr int64_t kVoxBias = 1ll << 19;
            constexpr uint64_t kVoxMask = (1ull << 20) - 1ull;
            const uint64_t ux = static_cast<uint64_t>(static_cast<int64_t>(vx) + kVoxBias) & kVoxMask;
            const uint64_t uy = static_cast<uint64_t>(static_cast<int64_t>(vy) + kVoxBias) & kVoxMask;
            const uint64_t uz = static_cast<uint64_t>(static_cast<int64_t>(vz) + kVoxBias) & kVoxMask;
            return (ux << 42) | (uy << 22) | (uz << 2) | static_cast<uint64_t>(axis & 3);
        }

        template <bool WritePass>
        __global__ void tsdf_extract_crossings_block_kernel(
            const TsdfGridDevice grid,
            const uint32_t owned_block_count,
            uint32_t* __restrict__ block_counts_or_offsets,
            uint32_t* __restrict__ total_crossings_out,
            TsdfCrossing* __restrict__ crossings,
            const uint32_t max_crossings) {
            const uint32_t bidx = blockIdx.x;
            if (bidx >= owned_block_count || bidx >= grid.block_capacity)
                return;

            const uint32_t tid = threadIdx.x; // blockDim.x == 512 (kBlockVoxels)
            const TsdfBlockCoord bc = grid.block_coords[bidx];
            const float v = grid.voxel_size;
            TsdfCrossing local_c[3];
            uint32_t local_n = 0u;

            if (tid < static_cast<uint32_t>(kBlockVoxels)) {
                const int32_t lx = static_cast<int32_t>(tid & 7u);
                const int32_t ly = static_cast<int32_t>((tid >> 3) & 7u);
                const int32_t lz = static_cast<int32_t>(tid >> 6);
                const TsdfVoxel va = grid.blocks[bidx].voxel[tid];
                if ((va.sum_w > 0.0f) && isfinite(va.sum_ws) && isfinite(va.sum_w) && isfinite(va.sum_ws2)) {
                    const float fa = va.sum_ws / va.sum_w;
                    const float var_a = fmaxf(0.0f, va.sum_ws2 / va.sum_w - fa * fa);
                    if (isfinite(fa) && isfinite(var_a)) {
                        const int32_t vx = bc.bx * kBlockSide + lx;
                        const int32_t vy = bc.by * kBlockSide + ly;
                        const int32_t vz = bc.bz * kBlockSide + lz;
                        const float Ax = grid.origin_x + (static_cast<float>(vx) + 0.5f) * v;
                        const float Ay = grid.origin_y + (static_cast<float>(vy) + 0.5f) * v;
                        const float Az = grid.origin_z + (static_cast<float>(vz) + 0.5f) * v;
                        const int32_t dirs[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                        for (int axis = 0; axis < 3; ++axis) {
                            const int32_t nx_v = vx + dirs[axis][0];
                            const int32_t ny_v = vy + dirs[axis][1];
                            const int32_t nz_v = vz + dirs[axis][2];
                            float fb = 0.0f, wb = 0.0f, var_b = 0.0f;
                            uint32_t sup_b = 0u;
                            const int32_t nlx = lx + dirs[axis][0];
                            const int32_t nly = ly + dirs[axis][1];
                            const int32_t nlz = lz + dirs[axis][2];
                            if (nlx < kBlockSide && nly < kBlockSide && nlz < kBlockSide) {
                                const TsdfVoxel vb = grid.blocks[bidx].voxel[nlx + 8 * nly + 64 * nlz];
                                if (!(vb.sum_w > 0.0f) || !isfinite(vb.sum_ws) || !isfinite(vb.sum_w) || !isfinite(vb.sum_ws2))
                                    continue;
                                fb = vb.sum_ws / vb.sum_w;
                                wb = vb.sum_w;
                                var_b = fmaxf(0.0f, vb.sum_ws2 / vb.sum_w - fb * fb);
                                sup_b = vb.support;
                            } else {
                                if (!read_voxel_sdf(grid, nx_v, ny_v, nz_v, fb, wb, var_b, sup_b))
                                    continue;
                            }
                            if (!isfinite(fb) || !isfinite(var_b))
                                continue;
                            const bool crosses = (fa <= 0.0f && fb > 0.0f) || (fb <= 0.0f && fa > 0.0f);
                            if (!crosses)
                                continue;

                            const bool sfm_anchored = ((va.support | sup_b) & kSfmAnchorBit) != 0u;
                            const uint32_t max_obs = max(va.support & kSupportCountMask, sup_b & kSupportCountMask);
                            if (!sfm_anchored && max_obs < 3u)
                                continue;
                            if (fabsf(fa - fb) > 1.5f * v)
                                continue;
                            if (!sfm_anchored && fmaxf(var_a, var_b) > (1.25f * v) * (1.25f * v))
                                continue;

                            const float denom = fa - fb;
                            if (fabsf(denom) < 1.0e-6f * v)
                                continue;
                            const float t = fminf(fmaxf(fa / denom, 0.0f), 1.0f);
                            const float Px = Ax + t * static_cast<float>(dirs[axis][0]) * v;
                            const float Py = Ay + t * static_cast<float>(dirs[axis][1]) * v;
                            const float Pz = Az + t * static_cast<float>(dirs[axis][2]) * v;
                            if (!inside_hull(grid, Px, Py, Pz))
                                continue;

                            const int32_t gx_c = (t < 0.5f) ? vx : nx_v;
                            const int32_t gy_c = (t < 0.5f) ? vy : ny_v;
                            const int32_t gz_c = (t < 0.5f) ? vz : nz_v;
                            const float fc = (t < 0.5f) ? fa : fb;
                            float g[3] = {0.0f, 0.0f, 0.0f};
                            int valid_grad_axes = 0;
                            for (int k = 0; k < 3; ++k) {
                                float fp = 0.0f, fm = 0.0f, wp = 0.0f, wm = 0.0f, vp = 0.0f, vm = 0.0f;
                                uint32_t sp = 0u, sm = 0u;
                                const bool hp = read_voxel_sdf(grid, gx_c + dirs[k][0], gy_c + dirs[k][1], gz_c + dirs[k][2], fp, wp, vp, sp);
                                const bool hm = read_voxel_sdf(grid, gx_c - dirs[k][0], gy_c - dirs[k][1], gz_c - dirs[k][2], fm, wm, vm, sm);
                                if (hp && hm) {
                                    g[k] = 0.5f * (fp - fm) * grid.inv_voxel_size;
                                    ++valid_grad_axes;
                                } else if (hp) {
                                    g[k] = (fp - fc) * grid.inv_voxel_size;
                                    ++valid_grad_axes;
                                } else if (hm) {
                                    g[k] = (fc - fm) * grid.inv_voxel_size;
                                    ++valid_grad_axes;
                                }
                            }
                            if (valid_grad_axes < 2)
                                continue;
                            const float glen = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
                            if (!isfinite(glen) || glen < 0.40f || glen > 1.75f)
                                continue;
                            const float nrm_x = g[0] / glen;
                            const float nrm_y = g[1] / glen;
                            const float nrm_z = g[2] / glen;
                            const float l1_n = fmaxf(fabsf(nrm_x) + fabsf(nrm_y) + fabsf(nrm_z), 1.0f);
                            const float h_i = v * rsqrtf(l1_n);
                            const float w_comb = va.sum_w + wb;
                            const float sigma_perp = fmaxf(0.25f * v, sqrtf(0.5f * (var_a + var_b) + (v * v) / 12.0f));

                            if constexpr (WritePass) {
                                local_c[local_n] = TsdfCrossing{
                                    pack_crossing_key(vx, vy, vz, axis),
                                    Px,
                                    Py,
                                    Pz,
                                    nrm_x,
                                    nrm_y,
                                    nrm_z,
                                    h_i,
                                    sigma_perp,
                                    0.5f * w_comb,
                                    max_obs,
                                    sfm_anchored ? 1u : 0u,
                                };
                            }
                            ++local_n;
                        }
                    }
                }
            }

            // Deterministic intra-block exclusive scan over 512 voxels.
            __shared__ uint32_t s_scan[kBlockVoxels];
            s_scan[tid] = local_n;
            __syncthreads();
            for (uint32_t offset = 1u; offset < static_cast<uint32_t>(kBlockVoxels); offset <<= 1u) {
                const uint32_t val = (tid >= offset) ? s_scan[tid - offset] : 0u;
                __syncthreads();
                s_scan[tid] += val;
                __syncthreads();
            }
            const uint32_t inclusive = s_scan[tid];
            const uint32_t exclusive = inclusive - local_n;

            if constexpr (!WritePass) {
                if (tid == static_cast<uint32_t>(kBlockVoxels - 1)) {
                    block_counts_or_offsets[bidx] = inclusive;
                    if (total_crossings_out != nullptr)
                        atomicAdd(total_crossings_out, inclusive);
                }
            } else {
                const uint32_t base = block_counts_or_offsets[bidx];
                for (uint32_t k = 0u; k < local_n; ++k) {
                    const uint32_t dst = base + exclusive + k;
                    if (dst < max_crossings)
                        crossings[dst] = local_c[k];
                }
            }
        }

        // --- Trusted Front-Surface Range Renderer & RayState Classifier ---

        __global__ void tsdf_clear_front_hits_kernel(
            uint64_t* __restrict__ front_hits,
            const size_t num_pixels) {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx < num_pixels)
                front_hits[idx] = kEmptyFrontHit;
        }

        __global__ void tsdf_render_front_surface_kernel(
            const DepthSeedViewGpu view,
            const float* __restrict__ sfm_positions,
            const float* __restrict__ sfm_normals,
            const float* __restrict__ sfm_spacing,
            const float* __restrict__ sfm_planarity,
            const uint32_t n_sfm,
            const float min_planarity,
            const float min_valid_depth,
            uint64_t* __restrict__ front_hits) {
            const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k >= n_sfm)
                return;
            if (sfm_planarity != nullptr && (!isfinite(sfm_planarity[k]) || sfm_planarity[k] < min_planarity))
                return;
            const float P[3] = {
                sfm_positions[k * 3u + 0u],
                sfm_positions[k * 3u + 1u],
                sfm_positions[k * 3u + 2u],
            };
            float n_w[3] = {
                sfm_normals[k * 3u + 0u],
                sfm_normals[k * 3u + 1u],
                sfm_normals[k * 3u + 2u],
            };
            const float sp = sfm_spacing[k];
            const float n2 = n_w[0] * n_w[0] + n_w[1] * n_w[1] + n_w[2] * n_w[2];
            if (!isfinite(P[0]) || !isfinite(P[1]) || !isfinite(P[2]) ||
                !isfinite(n2) || !(n2 > 0.25f) || !isfinite(sp) || !(sp > 0.0f)) {
                return;
            }
            const float inv_n = rsqrtf(n2);
            n_w[0] *= inv_n;
            n_w[1] *= inv_n;
            n_w[2] *= inv_n;

            float u_c = 0.0f, v_c = 0.0f, d_x = 0.0f;
            if (!project_world_point(view.cam, P, u_c, v_c, d_x))
                return;
            if (!(d_x > min_valid_depth))
                return;

            // Area-equivalent disk radius strictly within local sample support (never bleeds across doorways).
            const float r_world = 0.85f * sp;
            const float r_world2 = r_world * r_world;
            const float f_eff = fmaxf(view.cam.fx, view.cam.fy);
            const float r_px_f = fminf(fmaxf(r_world * f_eff / fmaxf(d_x, min_valid_depth) + 0.75f, 1.0f), 24.0f);
            const int r_px = static_cast<int>(ceilf(r_px_f));
            const int cx_i = static_cast<int>(floorf(u_c));
            const int cy_i = static_cast<int>(floorf(v_c));
            const int x0 = max(0, cx_i - r_px);
            const int x1 = min(view.width - 1, cx_i + r_px);
            const int y0 = max(0, cy_i - r_px);
            const int y1 = min(view.height - 1, cy_i + r_px);
            if (x0 > x1 || y0 > y1)
                return;

            for (int py = y0; py <= y1; ++py) {
                for (int px = x0; px <= x1; ++px) {
                    const float fx = static_cast<float>(px) + 0.5f;
                    const float fy = static_cast<float>(py) + 0.5f;
                    if (!inside_aperture_guard(view, fx, fy))
                        continue;
                    float d_cam[3], R_rs[9], t_rs[3], C_w[3];
                    if (!unproject_camera_ray_and_pose(view.cam, fx, fy, d_cam, R_rs, t_rs, C_w))
                        continue;
                    const float rw[3] = {
                        R_rs[0] * d_cam[0] + R_rs[3] * d_cam[1] + R_rs[6] * d_cam[2],
                        R_rs[1] * d_cam[0] + R_rs[4] * d_cam[1] + R_rs[7] * d_cam[2],
                        R_rs[2] * d_cam[0] + R_rs[5] * d_cam[1] + R_rs[8] * d_cam[2],
                    };
                    const float denom = n_w[0] * rw[0] + n_w[1] * rw[1] + n_w[2] * rw[2];
                    if (fabsf(denom) < 0.05f)
                        continue;
                    const float dp[3] = {P[0] - C_w[0], P[1] - C_w[1], P[2] - C_w[2]};
                    const float t = (n_w[0] * dp[0] + n_w[1] * dp[1] + n_w[2] * dp[2]) / denom;
                    if (!isfinite(t) || !(t > min_valid_depth))
                        continue;
                    const float qx = C_w[0] + t * rw[0] - P[0];
                    const float qy = C_w[1] + t * rw[1] - P[1];
                    const float qz = C_w[2] + t * rw[2] - P[2];
                    if ((qx * qx + qy * qy + qz * qz) > r_world2)
                        continue;
                    const uint64_t packed =
                        (static_cast<uint64_t>(__float_as_uint(t)) << 32) | static_cast<uint64_t>(k);
                    const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(view.width) +
                                        static_cast<size_t>(px);
                    atomicMin(reinterpret_cast<unsigned long long*>(&front_hits[pidx]),
                              static_cast<unsigned long long>(packed));
                }
            }
        }

        __global__ void tsdf_classify_ray_states_kernel(
            const DepthSeedViewGpu view,
            const uint8_t* __restrict__ sky_fg_bwd,
            const float* __restrict__ sky_seal_depth,
            const bool sky_path_active,
            const uint64_t* __restrict__ front_hits,
            const float mask_valid_threshold,
            const float min_valid_depth,
            uint8_t* __restrict__ out_ray_state,
            TsdfRayStateCounts* __restrict__ counts) {
            const int ix = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int iy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (ix >= view.width || iy >= view.height)
                return;
            const size_t pidx = static_cast<size_t>(iy) * static_cast<size_t>(view.width) + static_cast<size_t>(ix);
            const float px = static_cast<float>(ix) + 0.5f;
            const float py = static_cast<float>(iy) + 0.5f;

            if (!inside_aperture_guard(view, px, py)) {
                out_ray_state[pidx] = static_cast<uint8_t>(DepthSeedRayState::Unknown);
                return;
            }
            if (view.mask != nullptr && view.mask[pidx] < mask_valid_threshold) {
                out_ray_state[pidx] = static_cast<uint8_t>(DepthSeedRayState::Unknown);
                return;
            }
            const float raw_d = view.depth[pidx];
            float d_cal = 0.0f;
            const bool has_finite_depth = decode_calibrated_depth(view, raw_d, min_valid_depth, d_cal);
            const bool blocked_by_front = (front_hits != nullptr && front_hits[pidx] != kEmptyFrontHit);

            if (!sky_path_active) {
                if (has_finite_depth) {
                    out_ray_state[pidx] = static_cast<uint8_t>(DepthSeedRayState::Finite);
                    if (counts != nullptr)
                        atomicAdd(reinterpret_cast<unsigned long long*>(&counts->finite), 1ull);
                } else {
                    out_ray_state[pidx] = static_cast<uint8_t>(DepthSeedRayState::Unknown);
                }
                return;
            }

            // Active open-sky scene: require BOTH BackgroundSH fg_bwd and seal_depth (fail closed if absent!).
            if (sky_fg_bwd == nullptr || sky_seal_depth == nullptr) {
                out_ray_state[pidx] = static_cast<uint8_t>(DepthSeedRayState::Unknown);
                return;
            }

            const float seal = sky_seal_depth[pidx];
            const bool foreground = (seal == -1.0f || seal == -1.25f);
            const bool open_sky = (seal == -2.0f);

            if (foreground) {
                if (has_finite_depth && sky_fg_bwd[pidx] != 0u) {
                    out_ray_state[pidx] = static_cast<uint8_t>(DepthSeedRayState::Finite);
                    if (counts != nullptr)
                        atomicAdd(reinterpret_cast<unsigned long long*>(&counts->finite), 1ull);
                } else {
                    out_ray_state[pidx] = static_cast<uint8_t>(DepthSeedRayState::Unknown);
                }
                return;
            }

            // Non-foreground sky label (-2.0f open, -0.25f bare-tree gap, -0.05f dome match, 0.0f border):
            // NEVER accept leaked finite DA3 depth into TSDF integration!
            if (has_finite_depth && counts != nullptr) {
                if (open_sky)
                    atomicAdd(reinterpret_cast<unsigned long long*>(&counts->excl_open_leak), 1ull);
                else if (seal == -0.25f)
                    atomicAdd(reinterpret_cast<unsigned long long*>(&counts->excl_gap_leak), 1ull);
                else if (seal == -0.05f)
                    atomicAdd(reinterpret_cast<unsigned long long*>(&counts->excl_dome_leak), 1ull);
                else
                    atomicAdd(reinterpret_cast<unsigned long long*>(&counts->excl_border_leak), 1ull);
            }

            if (blocked_by_front) {
                out_ray_state[pidx] = static_cast<uint8_t>(DepthSeedRayState::Unknown);
                return;
            }

            // Emit Infinity ONLY when verified open sky (seal == -2.0f && fg_bwd == 0) AND explicit finite
            // zero-depth provenance (raw_d == 0.0f, NOT NaN/Inf!) independently agree, with zero front SfM hit.
            // Bare-tree gaps (-0.25f), dome matches (-0.05f), borders (0.0f), and leaked finite sky remain Unknown.
            if (open_sky && sky_fg_bwd[pidx] == 0u && isfinite(raw_d) && raw_d == 0.0f) {
                out_ray_state[pidx] = static_cast<uint8_t>(DepthSeedRayState::Infinity);
                if (counts != nullptr)
                    atomicAdd(reinterpret_cast<unsigned long long*>(&counts->infinity), 1ull);
                return;
            }
            out_ray_state[pidx] = static_cast<uint8_t>(DepthSeedRayState::Unknown);
        }

        // --- Pass 3a: Independent Visibility Validation + Front-Surface Occlusion + Verified Infinity ---

        __global__ void tsdf_validate_view_kernel(
            const TsdfGridDevice grid,
            const DepthSeedViewGpu view,
            const float mask_valid_threshold,
            const float min_valid_depth,
            const TsdfCrossing* __restrict__ crossings,
            const uint32_t num_crossings,
            TsdfVisibility* __restrict__ vis,
            const uint64_t* __restrict__ front_hits,
            const float* __restrict__ sfm_normals,
            const float* __restrict__ sfm_spacing,
            const uint32_t n_sfm) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= num_crossings)
                return;
            const TsdfCrossing c = crossings[i];
            const float P[3] = {c.x, c.y, c.z};

            float px = 0.0f, py = 0.0f, d_x = 0.0f;
            if (!project_world_point(view.cam, P, px, py, d_x))
                return;
            if (!(d_x > min_valid_depth))
                return;
            if (!inside_aperture_guard(view, px, py))
                return;
            const int ix = static_cast<int>(floorf(px));
            const int iy = static_cast<int>(floorf(py));
            if (ix < 1 || iy < 1 || ix + 1 >= view.width || iy + 1 >= view.height)
                return;

            // Compute exact camera-to-crossing ray at exposure time for facing check.
            float d_cam[3], R_rs[9], t_rs[3], C_w[3];
            if (!unproject_camera_ray_and_pose(view.cam, px, py, d_cam, R_rs, t_rs, C_w))
                return;
            const float rx = P[0] - C_w[0];
            const float ry = P[1] - C_w[1];
            const float rz = P[2] - C_w[2];
            const float rlen = sqrtf(rx * rx + ry * ry + rz * rz);
            if (!isfinite(rlen) || !(rlen > min_valid_depth))
                return;
            const float rux = rx / rlen, ruy = ry / rlen, ruz = rz / rlen;
            const float cos_c = -(c.nx * rux + c.ny * ruy + c.nz * ruz);
            if (cos_c < 0.05f)
                return; // Back-facing view -> unknown!

            const size_t center_pidx =
                static_cast<size_t>(iy) * static_cast<size_t>(view.width) + static_cast<size_t>(ix);

            // Trusted front-surface occlusion check BEFORE assigning support/free evidence.
            // Uses conservative interval separation sup(I_f) < inf(I_i) so occluded rays abstain (UNKNOWN)
            // without voting against real statues/back-walls while blocking underground phantom floors!
            if (front_hits != nullptr && sfm_normals != nullptr && sfm_spacing != nullptr) {
                const uint64_t fpack = front_hits[center_pidx];
                if (fpack != kEmptyFrontHit) {
                    const float t_f = __uint_as_float(static_cast<uint32_t>(fpack >> 32));
                    const uint32_t src_id = static_cast<uint32_t>(fpack & 0xffffffffu);
                    if (src_id < n_sfm && isfinite(t_f) && t_f > min_valid_depth) {
                        const float nfx = sfm_normals[src_id * 3u + 0u];
                        const float nfy = sfm_normals[src_id * 3u + 1u];
                        const float nfz = sfm_normals[src_id * 3u + 2u];
                        const float nf2 = nfx * nfx + nfy * nfy + nfz * nfz;
                        const float sp_f = sfm_spacing[src_id];
                        if (isfinite(nf2) && nf2 > 0.25f && isfinite(sp_f) && sp_f > 0.0f) {
                            const float cos_f = fabsf(nfx * rux + nfy * ruy + nfz * ruz) * rsqrtf(nf2);
                            if (cos_f >= 0.05f) {
                                const float mu_f = fmaxf(sp_f, grid.voxel_size);
                                const float mu_i = grid.trunc_dist;
                                const float sup_if = t_f + mu_f / cos_f;
                                const float inf_ii = rlen - mu_i / cos_c;
                                if (sup_if < inf_ii) {
                                    // Diagnostic count if this blocked ray would otherwise have supported c.
                                    float P_dbg[3], nw_dbg[3], rw_dbg[3];
                                    float d_dbg = 0.0f, cos_dbg = 0.0f;
                                    if (decode_pixel_surface(view, ix, iy, mask_valid_threshold, min_valid_depth,
                                                             P_dbg, nw_dbg, rw_dbg, d_dbg, cos_dbg)) {
                                        const float sp_dbg = nw_dbg[0] * (P[0] - P_dbg[0]) +
                                                             nw_dbg[1] * (P[1] - P_dbg[1]) +
                                                             nw_dbg[2] * (P[2] - P_dbg[2]);
                                        const float nd_dbg = c.nx * nw_dbg[0] + c.ny * nw_dbg[1] + c.nz * nw_dbg[2];
                                        if (fabsf(sp_dbg) <= grid.trunc_dist && nd_dbg > 0.35f)
                                            vis[i].blocked_support_views += 1u;
                                    }
                                    return;
                                }
                            }
                        }
                    }
                }
            }

            // Verified-infinity (open-sky) free-space vote.
            // BackgroundSH seal==-2.0f && fg_bwd==0 is already 7x7 eroded; do not double-erode.
            if (view.ray_state != nullptr && cos_c >= 0.15f &&
                view.ray_state[center_pidx] == static_cast<uint8_t>(DepthSeedRayState::Infinity) &&
                (front_hits == nullptr || front_hits[center_pidx] == kEmptyFrontHit)) {
                TsdfVisibility& vo = vis[i];
                vo.free_views += 1u;
                vo.sky_free_views += 1u;
                return;
            }

            // Decode observed finite surface at (ix, iy) (automatically skips Unknown & Infinity!).
            float P_obs[3], nw[3], rw[3];
            float d_obs = 0.0f, cos_obs = 0.0f;
            if (!decode_pixel_surface(view, ix, iy, mask_valid_threshold, min_valid_depth,
                                      P_obs, nw, rw, d_obs, cos_obs)) {
                return; // Masked, leaked sky, or invalid depth -> UNKNOWN!
            }

            const float s_perp = nw[0] * (P[0] - P_obs[0]) +
                                 nw[1] * (P[1] - P_obs[1]) +
                                 nw[2] * (P[2] - P_obs[2]);
            const float n_dot = c.nx * nw[0] + c.ny * nw[1] + c.nz * nw[2];
            const float f_eff = fmaxf(0.5f * (view.cam.fx + view.cam.fy), 1.0f);
            const float px_rad = 1.0f / f_eff;
            const float v = grid.voxel_size;
            const float sigma_rel_cam = fmaxf(view.depth_cal_sigma_rel, 0.015f);
            const float sigma_d = fmaxf(sigma_rel_cam * d_obs, 0.5f * v);
            const float sigma_ang = 0.5f * sigma_rel_cam * d_obs;
            const float sigma_perp2 = (sigma_d * cos_obs) * (sigma_d * cos_obs) +
                                      sigma_ang * sigma_ang +
                                      (d_obs * px_rad) * (d_obs * px_rad) +
                                      (v * v) / 12.0f;
            const float w = (sigma_perp2 > 0.0f) ? (1.0f / sigma_perp2) : 0.0f;

            // State 1: Surface Support (agrees perpendicularly AND normal agrees).
            if (fabsf(s_perp) <= grid.trunc_dist && n_dot > 0.35f) {
                TsdfVisibility& vo = vis[i];
                vo.support_w += w;
                vo.support_views += 1u;
                float lin_rgb[3];
                sample_rgb_linear(view, px, py, lin_rgb);
                const float w_rgb = w * cos_c;
                vo.rgb_r += w_rgb * lin_rgb[0];
                vo.rgb_g += w_rgb * lin_rgb[1];
                vo.rgb_b += w_rgb * lin_rgb[2];
                vo.rgb_w += w_rgb;
                return;
            }

            // State 2: Occluded (observed surface is strictly closer than candidate) -> UNKNOWN!
            if (d_obs < rlen)
                return;

            // State 3: Conservative Free Space:
            // Require BOTH perpendicular clearance AND ALL 9 pixels in 3x3 strictly behind candidate
            // using per-neighbor ray unprojection and candidate tangent-plane comparison.
            const float perp_free_margin = fmaxf(1.0f * grid.trunc_dist, 0.025f * rlen);
            const float radial_free_margin = fmaxf(1.0f * grid.trunc_dist, 0.04f * rlen);
            if (((d_obs - rlen) * cos_c) <= perp_free_margin ||
                (d_obs - rlen) <= radial_free_margin || cos_c < 0.15f)
                return;
            const int w_img = view.width;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx_i = ix + dx;
                    const int ny_i = iy + dy;
                    const float npx = static_cast<float>(nx_i) + 0.5f;
                    const float npy = static_cast<float>(ny_i) + 0.5f;
                    if (!inside_aperture_guard(view, npx, npy))
                        return;
                    const size_t npidx = static_cast<size_t>(ny_i) * static_cast<size_t>(w_img) + static_cast<size_t>(nx_i);
                    if (view.mask != nullptr && view.mask[npidx] < mask_valid_threshold)
                        return;
                    // Verified infinity in neighbor pixel is strictly beyond any finite candidate!
                    if (view.ray_state != nullptr &&
                        view.ray_state[npidx] == static_cast<uint8_t>(DepthSeedRayState::Infinity)) {
                        continue;
                    }
                    if (view.ray_state != nullptr &&
                        view.ray_state[npidx] != static_cast<uint8_t>(DepthSeedRayState::Finite)) {
                        return;
                    }
                    float dj = 0.0f;
                    if (!decode_calibrated_depth(view, view.depth[npidx], min_valid_depth, dj))
                        return;
                    float d_cam_q[3], R_q[9], t_q[3], C_q[3];
                    if (!unproject_camera_ray_and_pose(view.cam, npx, npy, d_cam_q, R_q, t_q, C_q))
                        return;
                    float ray_dj = dj;
                    if (view.use_optical_axis_depth) {
                        if (!(d_cam_q[2] > 1.0e-4f))
                            return;
                        ray_dj = dj / d_cam_q[2];
                    }
                    ray_dj = apply_depth_cal(view, d_cam_q, ray_dj);
                    if (!isfinite(ray_dj))
                        return;
                    const float rq[3] = {
                        R_q[0] * d_cam_q[0] + R_q[3] * d_cam_q[1] + R_q[6] * d_cam_q[2],
                        R_q[1] * d_cam_q[0] + R_q[4] * d_cam_q[1] + R_q[7] * d_cam_q[2],
                        R_q[2] * d_cam_q[0] + R_q[5] * d_cam_q[1] + R_q[8] * d_cam_q[2],
                    };
                    const float rq_len = sqrtf(rq[0] * rq[0] + rq[1] * rq[1] + rq[2] * rq[2]);
                    if (!(rq_len > 1.0e-6f))
                        return;
                    const float rqx = rq[0] / rq_len, rqy = rq[1] / rq_len, rqz = rq[2] / rq_len;
                    const float cos_q = -(c.nx * rqx + c.ny * rqy + c.nz * rqz);
                    if (cos_q < 0.15f)
                        return;
                    const float t_iq =
                        (c.nx * (P[0] - C_q[0]) + c.ny * (P[1] - C_q[1]) + c.nz * (P[2] - C_q[2])) / (-cos_q);
                    if (!isfinite(t_iq) || !(t_iq > min_valid_depth))
                        return;
                    const float rad_m = fmaxf(1.0f * grid.trunc_dist, 0.04f * t_iq);
                    const float perp_m = fmaxf(1.0f * grid.trunc_dist, 0.025f * t_iq);
                    if ((ray_dj - t_iq) <= rad_m || ((ray_dj - t_iq) * cos_q) <= perp_m)
                        return;
                }
            }

            // Confirmed independent free-space ray passing cleanly through candidate.
            vis[i].free_views += 1u;
        }

        // --- Pass 3b: Deterministic 2-Pass Final Surfel Compaction (Symmetric Visibility S >= 3 && I >= 3 && S > F) ---

        __device__ __forceinline__ bool evaluate_surfel_acceptance(
            const TsdfGridDevice& grid,
            const TsdfCrossing& c,
            const TsdfVisibility& vo,
            uint32_t& reject_code) {
            // reject_code: 0=accept, 1=hull, 2=unintegrated, 3=unsupported, 4=blocked, 5=freespace
            if (!inside_hull(grid, c.x, c.y, c.z)) {
                reject_code = 1u;
                return false;
            }
            if (c.integration_views < 3u) {
                reject_code = 2u;
                return false;
            }
            if (vo.support_views < 3u) {
                reject_code = (vo.blocked_support_views > 0u) ? 4u : 3u;
                return false;
            }
            if (!(vo.support_views > vo.free_views)) {
                reject_code = 5u;
                return false;
            }
            reject_code = 0u;
            return true;
        }

        template <bool WritePass>
        __global__ void tsdf_finalize_surfels_block_kernel(
            const TsdfGridDevice grid,
            const TsdfCrossing* __restrict__ crossings,
            const TsdfVisibility* __restrict__ vis,
            const uint32_t num_crossings,
            uint32_t* __restrict__ block_counts_or_offsets,
            TsdfSurfelOut* __restrict__ out_surfels,
            TsdfExtractStats* __restrict__ stats) {
            constexpr uint32_t kFinThreads = 256u;
            const uint32_t tid = threadIdx.x;
            const uint32_t i = blockIdx.x * kFinThreads + tid;
            bool accept = false;
            uint32_t rej = 0u;
            TsdfCrossing c{};
            TsdfVisibility vo{};
            if (i < num_crossings) {
                c = crossings[i];
                vo = vis[i];
                accept = evaluate_surfel_acceptance(grid, c, vo, rej);
                if constexpr (!WritePass) {
                    if (!accept && stats != nullptr) {
                        if (rej == 1u)
                            atomicAdd(&stats->rejected_hull, 1u);
                        else if (rej == 2u)
                            atomicAdd(&stats->rejected_unintegrated, 1u);
                        else if (rej == 3u)
                            atomicAdd(&stats->rejected_unsupported, 1u);
                        else if (rej == 4u)
                            atomicAdd(&stats->rejected_blocked, 1u);
                        else if (rej == 5u)
                            atomicAdd(&stats->rejected_freespace, 1u);
                    }
                }
            }

            __shared__ uint32_t s_scan[kFinThreads];
            const uint32_t flag = accept ? 1u : 0u;
            s_scan[tid] = flag;
            __syncthreads();
            for (uint32_t offset = 1u; offset < kFinThreads; offset <<= 1u) {
                const uint32_t val = (tid >= offset) ? s_scan[tid - offset] : 0u;
                __syncthreads();
                s_scan[tid] += val;
                __syncthreads();
            }
            const uint32_t inclusive = s_scan[tid];
            const uint32_t exclusive = inclusive - flag;

            if constexpr (!WritePass) {
                if (tid == kFinThreads - 1u) {
                    block_counts_or_offsets[blockIdx.x] = inclusive;
                }
            } else if (accept) {
                const uint32_t out_idx = block_counts_or_offsets[blockIdx.x] + exclusive;
                float r = 0.5f, g = 0.5f, b = 0.5f;
                if (isfinite(vo.rgb_w) && vo.rgb_w > 0.0f) {
                    r = linear_to_srgb(vo.rgb_r / vo.rgb_w);
                    g = linear_to_srgb(vo.rgb_g / vo.rgb_w);
                    b = linear_to_srgb(vo.rgb_b / vo.rgb_w);
                }
                const float weight_out = vo.support_w;
                const float ratio = static_cast<float>(vo.support_views) /
                                    fmaxf(static_cast<float>(vo.support_views + vo.free_views), 1.0f);
                const float view_ramp = fminf(1.0f, static_cast<float>(vo.support_views) / 4.0f);
                const float depth_conf = fminf(1.0f, fmaxf(0.15f, ratio * view_ramp));
                const float normal_conf = fminf(1.0f, fmaxf(0.0f, ratio * view_ramp));
                if (stats != nullptr) {
                    atomicAdd(&stats->accepted_surfels, 1u);
                    if (tsdf_crossing_photo_valid(c.integration_views, vo.support_views, vo.free_views))
                        atomicAdd(&stats->photo_validated_surfels, 1u);
                }
                out_surfels[out_idx] = TsdfSurfelOut{
                    c.x,
                    c.y,
                    c.z,
                    c.nx,
                    c.ny,
                    c.nz,
                    r,
                    g,
                    b,
                    c.spacing,
                    c.sigma_perp,
                    weight_out,
                    c.tsdf_weight,
                    depth_conf,
                    normal_conf,
                    c.integration_views,
                    vo.support_views,
                    vo.free_views,
                    vo.sky_free_views,
                    vo.blocked_support_views,
                    c.flags,
                };
            }
        }

        __global__ void tsdf_exclusive_scan_blocks_kernel(
            uint32_t* __restrict__ block_counts_inplace,
            const uint32_t num_blocks,
            uint32_t* __restrict__ total_out,
            const uint32_t cap_total) {
            if (blockIdx.x != 0 || threadIdx.x != 0)
                return;
            uint32_t running = 0u;
            for (uint32_t b = 0u; b < num_blocks; ++b) {
                const uint32_t c = block_counts_inplace[b];
                block_counts_inplace[b] = running;
                running += c;
            }
            if (total_out != nullptr)
                *total_out = (cap_total > 0u && running > cap_total) ? cap_total : running;
        }

    } // namespace

    bool launch_tsdf_init_grid(
        const TsdfGridDevice& grid,
        const uint32_t table_size,
        const cudaStream_t stream) {
        if (!grid.table || !grid.blocks || !grid.block_count || !grid.overflow || table_size == 0u)
            return false;
        const uint32_t threads = 256u;
        const uint32_t blocks = (table_size + threads - 1u) / threads;
        tsdf_init_table_kernel<<<blocks, threads, 0, stream>>>(grid.table, table_size);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        if (cudaMemsetAsync(grid.blocks, 0, static_cast<size_t>(grid.block_capacity) * sizeof(TsdfBlock), stream) != cudaSuccess)
            return false;
        if (cudaMemsetAsync(grid.block_count, 0, sizeof(uint32_t), stream) != cudaSuccess)
            return false;
        if (cudaMemsetAsync(grid.overflow, 0, sizeof(uint32_t), stream) != cudaSuccess)
            return false;
        return true;
    }

    bool launch_tsdf_init_key_table(
        TsdfHashEntry* d_table,
        const uint32_t table_size,
        uint32_t* d_block_count,
        uint32_t* d_overflow,
        const cudaStream_t stream) {
        if (!d_table || !d_block_count || !d_overflow || table_size == 0u)
            return false;
        const uint32_t threads = 256u;
        const uint32_t blocks = (table_size + threads - 1u) / threads;
        tsdf_init_table_kernel<<<blocks, threads, 0, stream>>>(d_table, table_size);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        if (cudaMemsetAsync(d_block_count, 0, sizeof(uint32_t), stream) != cudaSuccess)
            return false;
        if (cudaMemsetAsync(d_overflow, 0, sizeof(uint32_t), stream) != cudaSuccess)
            return false;
        return true;
    }

    bool launch_tsdf_discover_sfm_blocks(
        const TsdfGridDevice& grid,
        const float* d_positions,
        const float* d_normals,
        const float* d_planarity,
        const uint32_t n_points,
        const float min_planarity,
        const cudaStream_t stream) {
        if (n_points == 0u || !d_positions || !d_normals)
            return true;
        const uint32_t threads = 256u;
        const uint32_t blocks = (n_points + threads - 1u) / threads;
        tsdf_anchor_allocate_kernel<<<blocks, threads, 0, stream>>>(
            grid, d_positions, d_normals, d_planarity, n_points, min_planarity);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launch_tsdf_discover_view_blocks(
        const TsdfGridDevice& grid,
        const DepthSeedViewGpu& view,
        const float mask_valid_threshold,
        const float min_valid_depth,
        const cudaStream_t stream) {
        if (view.width <= 2 || view.height <= 2 || !view.depth || !view.normal)
            return true;
        const dim3 block(16, 16);
        const dim3 grid_dim(
            (static_cast<uint32_t>(view.width) + block.x - 1u) / block.x,
            (static_cast<uint32_t>(view.height) + block.y - 1u) / block.y);
        tsdf_discover_view_kernel<<<grid_dim, block, 0, stream>>>(
            grid, view, mask_valid_threshold, min_valid_depth);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launch_tsdf_load_tile_blocks(
        const TsdfGridDevice& grid,
        const uint32_t table_size,
        const TsdfBlockCoord* d_tile_coords,
        const uint32_t tile_block_count,
        const cudaStream_t stream) {
        if (!grid.table || !grid.blocks || !grid.block_coords || !grid.overflow ||
            table_size == 0u || tile_block_count > grid.block_capacity) {
            return false;
        }
        const uint32_t threads = 256u;
        const uint32_t t_blocks = (table_size + threads - 1u) / threads;
        tsdf_init_table_kernel<<<t_blocks, threads, 0, stream>>>(grid.table, table_size);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        if (cudaMemsetAsync(grid.overflow, 0, sizeof(uint32_t), stream) != cudaSuccess)
            return false;
        if (tile_block_count > 0u) {
            if (!d_tile_coords)
                return false;
            if (cudaMemsetAsync(grid.blocks, 0, static_cast<size_t>(tile_block_count) * sizeof(TsdfBlock), stream) != cudaSuccess)
                return false;
            const uint32_t c_blocks = (tile_block_count + threads - 1u) / threads;
            tsdf_load_tile_blocks_kernel<<<c_blocks, threads, 0, stream>>>(
                grid, d_tile_coords, tile_block_count);
            if (cudaGetLastError() != cudaSuccess)
                return false;
        }
        return true;
    }

    bool launch_tsdf_anchor_sfm_deterministic(
        const TsdfGridDevice& grid,
        const uint32_t tile_block_count,
        const float* d_positions,
        const float* d_normals,
        const float* d_planarity,
        const uint32_t n_points,
        const float min_planarity,
        TsdfAnchorFixedVoxel* d_anchor_scratch,
        const cudaStream_t stream) {
        if (n_points == 0u || tile_block_count == 0u || !d_positions || !d_normals)
            return true;
        if (!d_anchor_scratch)
            return false;
        const size_t n_vox = static_cast<size_t>(tile_block_count) * static_cast<size_t>(kBlockVoxels);
        if (cudaMemsetAsync(d_anchor_scratch, 0, n_vox * sizeof(TsdfAnchorFixedVoxel), stream) != cudaSuccess)
            return false;
        const uint32_t threads = 256u;
        const uint32_t pt_blocks = (n_points + threads - 1u) / threads;
        tsdf_anchor_stamp_fixed_kernel<<<pt_blocks, threads, 0, stream>>>(
            grid, d_positions, d_normals, d_planarity, n_points, min_planarity, d_anchor_scratch);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        tsdf_anchor_commit_fixed_kernel<<<tile_block_count, 256u, 0, stream>>>(
            grid, tile_block_count, d_anchor_scratch);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launch_tsdf_anchor_sfm(
        const TsdfGridDevice& grid,
        const float* d_positions,
        const float* d_normals,
        const float* d_planarity,
        const uint32_t n_points,
        const float min_planarity,
        const cudaStream_t stream) {
        if (n_points == 0u || !d_positions || !d_normals)
            return true;
        const uint32_t threads = 256u;
        const uint32_t blocks = (n_points + threads - 1u) / threads;
        tsdf_anchor_allocate_kernel<<<blocks, threads, 0, stream>>>(
            grid, d_positions, d_normals, d_planarity, n_points, min_planarity);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        uint32_t h_bc = 0u;
        if (cudaMemcpyAsync(&h_bc, grid.block_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        h_bc = std::min(h_bc, grid.block_capacity);
        if (h_bc == 0u)
            return true;
        TsdfAnchorFixedVoxel* d_scratch = nullptr;
        const size_t bytes = static_cast<size_t>(h_bc) * static_cast<size_t>(kBlockVoxels) * sizeof(TsdfAnchorFixedVoxel);
        if (cudaMalloc(&d_scratch, bytes) != cudaSuccess)
            return false;
        const bool ok = launch_tsdf_anchor_sfm_deterministic(
            grid, h_bc, d_positions, d_normals, d_planarity, n_points, min_planarity, d_scratch, stream);
        (void)cudaStreamSynchronize(stream);
        cudaFree(d_scratch);
        return ok;
    }

    bool launch_tsdf_allocate_view(
        const TsdfGridDevice& grid,
        const DepthSeedViewGpu& view,
        const float mask_valid_threshold,
        const float min_valid_depth,
        const uint32_t view_stamp,
        uint32_t* d_active_blocks,
        uint32_t* d_active_count,
        const uint32_t max_active_blocks,
        const cudaStream_t stream,
        const bool lookup_only) {
        if (view.width <= 2 || view.height <= 2 || !view.depth || !view.normal)
            return true;
        const dim3 block(16, 16);
        const dim3 grid_dim(
            (static_cast<uint32_t>(view.width) + block.x - 1u) / block.x,
            (static_cast<uint32_t>(view.height) + block.y - 1u) / block.y);
        tsdf_allocate_view_kernel<<<grid_dim, block, 0, stream>>>(
            grid, view, mask_valid_threshold, min_valid_depth, view_stamp,
            d_active_blocks, d_active_count, max_active_blocks, lookup_only);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launch_tsdf_integrate_view(
        const TsdfGridDevice& grid,
        const DepthSeedViewGpu& view,
        const float mask_valid_threshold,
        const float min_valid_depth,
        const uint32_t* d_active_blocks,
        const uint32_t active_count,
        const cudaStream_t stream) {
        if (active_count == 0u || !d_active_blocks)
            return true;
        tsdf_integrate_view_kernel<<<active_count, 256u, 0, stream>>>(
            grid, view, mask_valid_threshold, min_valid_depth, d_active_blocks, active_count);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launch_tsdf_count_crossings(
        const TsdfGridDevice& grid,
        const uint32_t owned_block_count,
        uint32_t* d_block_crossing_counts,
        uint32_t* d_total_crossings,
        const cudaStream_t stream) {
        if (d_total_crossings != nullptr &&
            cudaMemsetAsync(d_total_crossings, 0, sizeof(uint32_t), stream) != cudaSuccess) {
            return false;
        }
        if (owned_block_count == 0u)
            return true;
        if (!d_block_crossing_counts)
            return false;
        tsdf_extract_crossings_block_kernel<false><<<owned_block_count, static_cast<uint32_t>(kBlockVoxels), 0, stream>>>(
            grid, owned_block_count, d_block_crossing_counts, d_total_crossings, nullptr, 0u);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launch_tsdf_extract_crossings_deterministic(
        const TsdfGridDevice& grid,
        const uint32_t owned_block_count,
        const uint32_t* d_block_crossing_offsets,
        TsdfCrossing* d_crossings,
        const uint32_t total_crossings,
        const cudaStream_t stream) {
        if (owned_block_count == 0u || total_crossings == 0u)
            return true;
        if (!d_block_crossing_offsets || !d_crossings)
            return false;
        tsdf_extract_crossings_block_kernel<true><<<owned_block_count, static_cast<uint32_t>(kBlockVoxels), 0, stream>>>(
            grid, owned_block_count, const_cast<uint32_t*>(d_block_crossing_offsets), nullptr, d_crossings, total_crossings);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launch_tsdf_extract_crossings(
        const TsdfGridDevice& grid,
        const uint32_t block_count,
        TsdfCrossing* d_crossings,
        const uint32_t max_crossings,
        TsdfExtractStats* d_stats,
        const cudaStream_t stream) {
        if (block_count == 0u || max_crossings == 0u)
            return true;
        uint32_t* d_counts = nullptr;
        uint32_t* d_total = nullptr;
        if (cudaMalloc(&d_counts, static_cast<size_t>(block_count) * sizeof(uint32_t)) != cudaSuccess)
            return false;
        if (cudaMalloc(&d_total, sizeof(uint32_t)) != cudaSuccess) {
            cudaFree(d_counts);
            return false;
        }
        bool ok = launch_tsdf_count_crossings(grid, block_count, d_counts, d_total, stream);
        if (ok) {
            tsdf_exclusive_scan_blocks_kernel<<<1, 1, 0, stream>>>(d_counts, block_count, d_total, 0u);
            ok = (cudaGetLastError() == cudaSuccess);
        }
        uint32_t h_total = 0u;
        if (ok) {
            ok = (cudaMemcpyAsync(&h_total, d_total, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                  cudaStreamSynchronize(stream) == cudaSuccess);
        }
        if (ok && d_stats != nullptr) {
            TsdfExtractStats h_st{};
            (void)cudaMemcpy(&h_st, d_stats, sizeof(TsdfExtractStats), cudaMemcpyDeviceToHost);
            h_st.provisional_crossings = h_total;
            h_st.crossing_overflow = (h_total > max_crossings) ? (h_total - max_crossings) : 0u;
            (void)cudaMemcpy(d_stats, &h_st, sizeof(TsdfExtractStats), cudaMemcpyHostToDevice);
        }
        if (ok && h_total > 0u) {
            ok = launch_tsdf_extract_crossings_deterministic(
                grid, block_count, d_counts, d_crossings, std::min(h_total, max_crossings), stream);
            (void)cudaStreamSynchronize(stream);
        }
        cudaFree(d_counts);
        cudaFree(d_total);
        return ok;
    }

    bool launch_tsdf_render_front_surface(
        const DepthSeedViewGpu& view,
        const float* d_sfm_positions,
        const float* d_sfm_normals,
        const float* d_sfm_spacing,
        const float* d_sfm_planarity,
        const uint32_t n_sfm,
        const float min_planarity,
        const float min_valid_depth,
        uint64_t* d_front_hits,
        const cudaStream_t stream) {
        if (!d_front_hits || view.width <= 0 || view.height <= 0)
            return false;
        const size_t npix = static_cast<size_t>(view.width) * static_cast<size_t>(view.height);
        constexpr uint32_t kThreads = 256u;
        const uint32_t pix_blocks = static_cast<uint32_t>((npix + kThreads - 1u) / kThreads);
        tsdf_clear_front_hits_kernel<<<pix_blocks, kThreads, 0, stream>>>(d_front_hits, npix);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        if (n_sfm == 0u || !d_sfm_positions || !d_sfm_normals || !d_sfm_spacing)
            return true;
        const uint32_t pt_blocks = (n_sfm + kThreads - 1u) / kThreads;
        tsdf_render_front_surface_kernel<<<pt_blocks, kThreads, 0, stream>>>(
            view, d_sfm_positions, d_sfm_normals, d_sfm_spacing, d_sfm_planarity,
            n_sfm, min_planarity, min_valid_depth, d_front_hits);
        return cudaGetLastError() == cudaSuccess;
    }

    // --- Pass 3c (C5): Joint First-Surface Competing-Surface Visibility Qualification ---

    namespace {
        __global__ void tsdf_render_observed_supported_kernel(
            const TsdfGridDevice grid,
            const DepthSeedViewGpu view,
            const float mask_valid_threshold,
            const float min_valid_depth,
            const TsdfSurfelOut* __restrict__ surfels,
            const uint32_t num_surfels,
            const uint64_t* __restrict__ front_hits,
            const float* __restrict__ sfm_normals,
            const float* __restrict__ sfm_spacing,
            const uint32_t n_sfm,
            uint64_t* __restrict__ obs_back_hits) {
            const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k >= num_surfels)
                return;
            const TsdfSurfelOut s = surfels[k];
            const float P[3] = {s.x, s.y, s.z};
            float px = 0.0f, py = 0.0f, d_x = 0.0f;
            if (!project_world_point(view.cam, P, px, py, d_x))
                return;
            if (!(d_x > min_valid_depth) || !inside_aperture_guard(view, px, py))
                return;
            const int cx = static_cast<int>(floorf(px));
            const int cy = static_cast<int>(floorf(py));
            if (cx < 1 || cy < 1 || cx + 1 >= view.width || cy + 1 >= view.height)
                return;

            float d_cam[3], R_rs[9], t_rs[3], C_w[3];
            if (!unproject_camera_ray_and_pose(view.cam, px, py, d_cam, R_rs, t_rs, C_w))
                return;
            const float rx = P[0] - C_w[0], ry = P[1] - C_w[1], rz = P[2] - C_w[2];
            const float rlen = sqrtf(rx * rx + ry * ry + rz * rz);
            if (!isfinite(rlen) || !(rlen > min_valid_depth))
                return;
            const float rux = rx / rlen, ruy = ry / rlen, ruz = rz / rlen;
            const float cos_s = -(s.nx * rux + s.ny * ruy + s.nz * ruz);
            if (cos_s < 0.05f)
                return;

            const size_t cpidx = static_cast<size_t>(cy) * static_cast<size_t>(view.width) + static_cast<size_t>(cx);
            // Exclude candidates blocked by a trusted SfM front surface in this view.
            if (front_hits != nullptr && sfm_normals != nullptr && sfm_spacing != nullptr) {
                const uint64_t fpack = front_hits[cpidx];
                if (fpack != kEmptyFrontHit) {
                    const float t_f = __uint_as_float(static_cast<uint32_t>(fpack >> 32));
                    const uint32_t src_id = static_cast<uint32_t>(fpack & 0xffffffffu);
                    if (src_id < n_sfm && isfinite(t_f) && t_f > min_valid_depth) {
                        const float nfx = sfm_normals[src_id * 3u + 0u];
                        const float nfy = sfm_normals[src_id * 3u + 1u];
                        const float nfz = sfm_normals[src_id * 3u + 2u];
                        const float nf2 = nfx * nfx + nfy * nfy + nfz * nfz;
                        const float sp_f = sfm_spacing[src_id];
                        if (isfinite(nf2) && nf2 > 0.25f && isfinite(sp_f) && sp_f > 0.0f) {
                            const float cos_f = fabsf(nfx * rux + nfy * ruy + nfz * ruz) * rsqrtf(nf2);
                            if (cos_f >= 0.05f) {
                                const float sup_if = t_f + fmaxf(sp_f, grid.voxel_size) / cos_f;
                                const float inf_is = rlen - grid.trunc_dist / cos_s;
                                if (sup_if < inf_is)
                                    return;
                            }
                        }
                    }
                }
            }

            // Record ONLY surfels directly supported by view's actual calibrated measurement!
            float P_obs[3], nw[3], rw[3];
            float d_obs = 0.0f, cos_obs = 0.0f;
            if (!decode_pixel_surface(view, cx, cy, mask_valid_threshold, min_valid_depth,
                                      P_obs, nw, rw, d_obs, cos_obs)) {
                return;
            }
            const float s_perp = nw[0] * (P[0] - P_obs[0]) + nw[1] * (P[1] - P_obs[1]) + nw[2] * (P[2] - P_obs[2]);
            const float n_dot = s.nx * nw[0] + s.ny * nw[1] + s.nz * nw[2];
            if (fabsf(s_perp) > grid.trunc_dist || n_dot <= 0.35f)
                return;

            // Always register B at its exact projected pixel (cx, cy) so subpixel-sized distant
            // surfels (r_world < pixel footprint) are never dropped by pixel-center point sampling!
            const uint64_t center_pack =
                (static_cast<uint64_t>(__float_as_uint(rlen)) << 32) | static_cast<uint64_t>(k);
            atomicMax(reinterpret_cast<unsigned long long*>(&obs_back_hits[cpidx]),
                      static_cast<unsigned long long>(center_pack));

            const float r_world = 0.85f * fmaxf(s.spacing, grid.voxel_size);
            const float r_world2 = r_world * r_world;
            const float f_eff = fmaxf(view.cam.fx, view.cam.fy);
            const float r_px_f = r_world * f_eff / rlen;
            if (r_px_f <= 0.5f)
                return;
            const int r_px = static_cast<int>(ceilf(fminf(r_px_f + 0.5f, 8.0f)));
            const int x0 = max(1, cx - r_px);
            const int x1 = min(view.width - 2, cx + r_px);
            const int y0 = max(1, cy - r_px);
            const int y1 = min(view.height - 2, cy + r_px);
            for (int qy = y0; qy <= y1; ++qy) {
                for (int qx = x0; qx <= x1; ++qx) {
                    if (qx == cx && qy == cy)
                        continue;
                    const float qfx = static_cast<float>(qx) + 0.5f;
                    const float qfy = static_cast<float>(qy) + 0.5f;
                    if (!inside_aperture_guard(view, qfx, qfy))
                        continue;
                    float q_dcam[3], q_R[9], q_t[3], q_C[3];
                    if (!unproject_camera_ray_and_pose(view.cam, qfx, qfy, q_dcam, q_R, q_t, q_C))
                        continue;
                    const float qrw[3] = {
                        q_R[0] * q_dcam[0] + q_R[3] * q_dcam[1] + q_R[6] * q_dcam[2],
                        q_R[1] * q_dcam[0] + q_R[4] * q_dcam[1] + q_R[7] * q_dcam[2],
                        q_R[2] * q_dcam[0] + q_R[5] * q_dcam[1] + q_R[8] * q_dcam[2],
                    };
                    const float denom = s.nx * qrw[0] + s.ny * qrw[1] + s.nz * qrw[2];
                    if (denom > -0.05f)
                        continue;
                    const float dp[3] = {P[0] - q_C[0], P[1] - q_C[1], P[2] - q_C[2]};
                    const float t_q = (s.nx * dp[0] + s.ny * dp[1] + s.nz * dp[2]) / denom;
                    if (!isfinite(t_q) || !(t_q > min_valid_depth))
                        continue;
                    const float dx = q_C[0] + t_q * qrw[0] - P[0];
                    const float dy = q_C[1] + t_q * qrw[1] - P[1];
                    const float dz = q_C[2] + t_q * qrw[2] - P[2];
                    if ((dx * dx + dy * dy + dz * dz) > r_world2)
                        continue;
                    const uint64_t pack =
                        (static_cast<uint64_t>(__float_as_uint(t_q)) << 32) | static_cast<uint64_t>(k);
                    const size_t qpidx = static_cast<size_t>(qy) * static_cast<size_t>(view.width) +
                                         static_cast<size_t>(qx);
                    atomicMax(reinterpret_cast<unsigned long long*>(&obs_back_hits[qpidx]),
                              static_cast<unsigned long long>(pack));
                }
            }
        }

        __global__ void tsdf_joint_competing_visibility_kernel(
            const TsdfGridDevice grid,
            const DepthSeedViewGpu view,
            const float mask_valid_threshold,
            const float min_valid_depth,
            const TsdfSurfelOut* __restrict__ surfels,
            const uint32_t num_surfels,
            const uint64_t* __restrict__ obs_back_hits,
            const uint64_t* __restrict__ front_hits,
            const float* __restrict__ sfm_normals,
            const float* __restrict__ sfm_spacing,
            const uint32_t n_sfm,
            uint32_t* __restrict__ joint_extra_free) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= num_surfels)
                return;
            const TsdfSurfelOut a = surfels[i];
            const float Pa[3] = {a.x, a.y, a.z};

            float px = 0.0f, py = 0.0f, d_x = 0.0f;
            if (!project_world_point(view.cam, Pa, px, py, d_x))
                return;
            if (!(d_x > min_valid_depth) || !inside_aperture_guard(view, px, py))
                return;
            const int ix = static_cast<int>(floorf(px));
            const int iy = static_cast<int>(floorf(py));
            if (ix < 1 || iy < 1 || ix + 1 >= view.width || iy + 1 >= view.height)
                return;

            float d_cam[3], R_rs[9], t_rs[3], C_w[3];
            if (!unproject_camera_ray_and_pose(view.cam, px, py, d_cam, R_rs, t_rs, C_w))
                return;
            const float rx = Pa[0] - C_w[0], ry = Pa[1] - C_w[1], rz = Pa[2] - C_w[2];
            const float rlen_a = sqrtf(rx * rx + ry * ry + rz * rz);
            if (!isfinite(rlen_a) || !(rlen_a > min_valid_depth))
                return;
            const float rux = rx / rlen_a, ruy = ry / rlen_a, ruz = rz / rlen_a;
            const float cos_a = -(a.nx * rux + a.ny * ruy + a.nz * ruz);
            if (cos_a < 0.15f)
                return;

            const size_t cpidx = static_cast<size_t>(iy) * static_cast<size_t>(view.width) + static_cast<size_t>(ix);
            const uint64_t bpack = obs_back_hits[cpidx];
            if (bpack == 0ull)
                return;
            const float t_b = __uint_as_float(static_cast<uint32_t>(bpack >> 32));
            const uint32_t id_b = static_cast<uint32_t>(bpack & 0xffffffffu);
            if (id_b >= num_surfels || id_b == i || !isfinite(t_b) || !(t_b > rlen_a))
                return; // B is not strictly behind A (occluded rear hypotheses strictly abstain!).

            // Respect trusted SfM front-surface occlusion on A as in Pass 3a.
            if (front_hits != nullptr && sfm_normals != nullptr && sfm_spacing != nullptr) {
                const uint64_t fpack = front_hits[cpidx];
                if (fpack != kEmptyFrontHit) {
                    const float t_f = __uint_as_float(static_cast<uint32_t>(fpack >> 32));
                    const uint32_t src_id = static_cast<uint32_t>(fpack & 0xffffffffu);
                    if (src_id < n_sfm && isfinite(t_f) && t_f > min_valid_depth) {
                        const float nfx = sfm_normals[src_id * 3u + 0u];
                        const float nfy = sfm_normals[src_id * 3u + 1u];
                        const float nfz = sfm_normals[src_id * 3u + 2u];
                        const float nf2 = nfx * nfx + nfy * nfy + nfz * nfz;
                        const float sp_f = sfm_spacing[src_id];
                        if (isfinite(nf2) && nf2 > 0.25f && isfinite(sp_f) && sp_f > 0.0f) {
                            const float cos_f = fabsf(nfx * rux + nfy * ruy + nfz * ruz) * rsqrtf(nf2);
                            if (cos_f >= 0.05f &&
                                (t_f + fmaxf(sp_f, grid.voxel_size) / cos_f) < (rlen_a - grid.trunc_dist / cos_a)) {
                                return;
                            }
                        }
                    }
                }
            }

            // Never double-count a view that already voted Infinity, Support, or Pass-3a Free for A!
            if (view.ray_state != nullptr &&
                view.ray_state[cpidx] == static_cast<uint8_t>(DepthSeedRayState::Infinity)) {
                return;
            }
            float P_obs[3], nw[3], rw[3];
            float d_obs = 0.0f, cos_obs = 0.0f;
            if (!decode_pixel_surface(view, ix, iy, mask_valid_threshold, min_valid_depth,
                                      P_obs, nw, rw, d_obs, cos_obs)) {
                return;
            }
            const float s_perp_a = nw[0] * (Pa[0] - P_obs[0]) + nw[1] * (Pa[1] - P_obs[1]) + nw[2] * (Pa[2] - P_obs[2]);
            const float n_dot_a = a.nx * nw[0] + a.ny * nw[1] + a.nz * nw[2];
            if (fabsf(s_perp_a) <= grid.trunc_dist && n_dot_a > 0.35f)
                return; // View supported A.
            if (d_obs < rlen_a)
                return; // Observed surface is in front of A -> occluded!

            // Require smooth continuous rear surface observation (zero silhouette / corner bleed!).
            if (!pixel_plane_continuous(view, ix, iy, P_obs, nw, d_obs, grid.voxel_size,
                                        mask_valid_threshold, min_valid_depth)) {
                return;
            }

            // Check if Pass 3a ALREADY counted this view as finite free-space for A.
            const float perp_free_margin = fmaxf(1.0f * grid.trunc_dist, 0.025f * rlen_a);
            const float radial_free_margin = fmaxf(1.0f * grid.trunc_dist, 0.04f * rlen_a);
            if (((d_obs - rlen_a) * cos_a) > perp_free_margin && (d_obs - rlen_a) > radial_free_margin) {
                bool pass3a_all_behind = true;
                const int w_img = view.width;
                for (int dy = -1; dy <= 1 && pass3a_all_behind; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx_i = ix + dx, ny_i = iy + dy;
                        const float npx = static_cast<float>(nx_i) + 0.5f;
                        const float npy = static_cast<float>(ny_i) + 0.5f;
                        if (!inside_aperture_guard(view, npx, npy)) {
                            pass3a_all_behind = false;
                            break;
                        }
                        const size_t npidx = static_cast<size_t>(ny_i) * static_cast<size_t>(w_img) + static_cast<size_t>(nx_i);
                        if (view.mask != nullptr && view.mask[npidx] < mask_valid_threshold) {
                            pass3a_all_behind = false;
                            break;
                        }
                        if (view.ray_state != nullptr &&
                            view.ray_state[npidx] == static_cast<uint8_t>(DepthSeedRayState::Infinity)) {
                            continue;
                        }
                        float P_nb[3], nw_nb[3], rw_nb[3];
                        float d_nb = 0.0f, cos_nb = 0.0f;
                        if (!decode_pixel_surface(view, nx_i, ny_i, mask_valid_threshold, min_valid_depth,
                                                  P_nb, nw_nb, rw_nb, d_nb, cos_nb)) {
                            pass3a_all_behind = false;
                            break;
                        }
                        const float d_perp_nb = a.nx * (Pa[0] - P_nb[0]) +
                                                a.ny * (Pa[1] - P_nb[1]) +
                                                a.nz * (Pa[2] - P_nb[2]);
                        if (d_perp_nb <= 0.5f * perp_free_margin) {
                            pass3a_all_behind = false;
                            break;
                        }
                    }
                }
                if (pass3a_all_behind)
                    return; // Already counted in a.free_views during Pass 3a!
            }

            // Statistical interval separation between A and independently-supported observed rear surface B
            // using ONLY measured sigma_perp (zero hardcoded distance cutoffs!).
            const TsdfSurfelOut b = surfels[id_b];
            const float cos_b = -(b.nx * rux + b.ny * ruy + b.nz * ruz);
            if (cos_b < 0.05f)
                return;
            const float sig_a = fmaxf(a.sigma_perp, 0.25f * grid.voxel_size);
            const float sig_b = fmaxf(b.sigma_perp, 0.25f * grid.voxel_size);
            const float sig_perp_comb = sqrtf(sig_a * sig_a + sig_b * sig_b);
            const float sig_ta = sig_a / cos_a;
            const float sig_tb = sig_b / cos_b;
            const float sig_t_comb = sqrtf(sig_ta * sig_ta + sig_tb * sig_tb);
            const float sep_perp = a.nx * (a.x - b.x) + a.ny * (a.y - b.y) + a.nz * (a.z - b.z);
            if ((t_b - rlen_a) > 2.5f * sig_t_comb && sep_perp > 2.5f * sig_perp_comb) {
                joint_extra_free[i] += 1u;
            }
        }
    } // namespace

    bool launch_tsdf_classify_ray_states(
        const DepthSeedViewGpu& view,
        const uint8_t* d_sky_fg_bwd,
        const uint64_t* d_front_hits,
        const float mask_valid_threshold,
        const float min_valid_depth,
        uint8_t* d_out_ray_state,
        const cudaStream_t stream,
        const float* d_sky_seal_depth,
        const bool sky_path_active,
        TsdfRayStateCounts* d_counts) {
        if (!d_out_ray_state || !view.depth || view.width <= 0 || view.height <= 0)
            return false;
        if (sky_path_active && (!d_sky_fg_bwd || !d_sky_seal_depth))
            return false;
        const dim3 block(16, 16);
        const dim3 grid_dim(
            (static_cast<uint32_t>(view.width) + block.x - 1u) / block.x,
            (static_cast<uint32_t>(view.height) + block.y - 1u) / block.y);
        tsdf_classify_ray_states_kernel<<<grid_dim, block, 0, stream>>>(
            view, d_sky_fg_bwd, d_sky_seal_depth, sky_path_active, d_front_hits,
            mask_valid_threshold, min_valid_depth, d_out_ray_state, d_counts);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launch_tsdf_validate_view(
        const TsdfGridDevice& grid,
        const DepthSeedViewGpu& view,
        const float mask_valid_threshold,
        const float min_valid_depth,
        const TsdfCrossing* d_crossings,
        const uint32_t num_crossings,
        TsdfVisibility* d_vis,
        const cudaStream_t stream,
        const uint64_t* d_front_hits,
        const float* d_sfm_normals,
        const float* d_sfm_spacing,
        const uint32_t n_sfm) {
        if (num_crossings == 0u || !d_crossings || !d_vis)
            return true;
        const uint32_t threads = 256u;
        const uint32_t blocks = (num_crossings + threads - 1u) / threads;
        tsdf_validate_view_kernel<<<blocks, threads, 0, stream>>>(
            grid, view, mask_valid_threshold, min_valid_depth, d_crossings, num_crossings, d_vis,
            d_front_hits, d_sfm_normals, d_sfm_spacing, n_sfm);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launch_tsdf_joint_competing_visibility(
        const TsdfGridDevice& grid,
        const DepthSeedViewGpu& view,
        const float mask_valid_threshold,
        const float min_valid_depth,
        const TsdfSurfelOut* d_surfels,
        const uint32_t num_surfels,
        uint64_t* d_obs_back_hits,
        uint32_t* d_joint_extra_free,
        const cudaStream_t stream,
        const uint64_t* d_front_hits,
        const float* d_sfm_normals,
        const float* d_sfm_spacing,
        const uint32_t n_sfm) {
        if (num_surfels == 0u || !d_surfels || !d_obs_back_hits || !d_joint_extra_free)
            return true;
        const size_t npix = static_cast<size_t>(view.width) * static_cast<size_t>(view.height);
        if (cudaMemsetAsync(d_obs_back_hits, 0, npix * sizeof(uint64_t), stream) != cudaSuccess)
            return false;
        constexpr uint32_t kThreads = 256u;
        const uint32_t blocks = (num_surfels + kThreads - 1u) / kThreads;
        tsdf_render_observed_supported_kernel<<<blocks, kThreads, 0, stream>>>(
            grid, view, mask_valid_threshold, min_valid_depth, d_surfels, num_surfels,
            d_front_hits, d_sfm_normals, d_sfm_spacing, n_sfm, d_obs_back_hits);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        tsdf_joint_competing_visibility_kernel<<<blocks, kThreads, 0, stream>>>(
            grid, view, mask_valid_threshold, min_valid_depth, d_surfels, num_surfels,
            d_obs_back_hits, d_front_hits, d_sfm_normals, d_sfm_spacing, n_sfm, d_joint_extra_free);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launch_tsdf_finalize_surfels(
        const TsdfGridDevice& grid,
        const TsdfCrossing* d_crossings,
        const TsdfVisibility* d_vis,
        const uint32_t num_crossings,
        TsdfSurfelOut* d_out_surfels,
        TsdfExtractStats* d_stats,
        const cudaStream_t stream) {
        if (num_crossings == 0u || !d_crossings || !d_vis || !d_out_surfels)
            return true;
        constexpr uint32_t kThreads = 256u;
        const uint32_t blocks = (num_crossings + kThreads - 1u) / kThreads;
        uint32_t* d_block_offsets = nullptr;
        if (cudaMalloc(&d_block_offsets, static_cast<size_t>(blocks) * sizeof(uint32_t)) != cudaSuccess)
            return false;
        tsdf_finalize_surfels_block_kernel<false><<<blocks, kThreads, 0, stream>>>(
            grid, d_crossings, d_vis, num_crossings, d_block_offsets, nullptr, d_stats);
        bool ok = (cudaGetLastError() == cudaSuccess);
        if (ok) {
            tsdf_exclusive_scan_blocks_kernel<<<1, 1, 0, stream>>>(d_block_offsets, blocks, nullptr, 0u);
            ok = (cudaGetLastError() == cudaSuccess);
        }
        if (ok) {
            tsdf_finalize_surfels_block_kernel<true><<<blocks, kThreads, 0, stream>>>(
                grid, d_crossings, d_vis, num_crossings, d_block_offsets, d_out_surfels, d_stats);
            ok = (cudaGetLastError() == cudaSuccess);
        }
        (void)cudaStreamSynchronize(stream);
        cudaFree(d_block_offsets);
        return ok;
    }

    namespace {

        constexpr int kCalZbufSide = 512;
        constexpr uint32_t kCalZbufFltMaxBits = 0x7f7fffffu;

        __global__ void tsdf_cal_init_zbuf_kernel(uint32_t* __restrict__ zbuf) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx < kCalZbufSide * kCalZbufSide)
                zbuf[idx] = kCalZbufFltMaxBits;
        }

        __global__ void tsdf_cal_zbuf_kernel(
            const DepthSeedViewGpu view,
            const float* __restrict__ sfm_positions,
            const float* __restrict__ sfm_normals,
            const uint32_t n_sfm,
            const float min_valid_depth,
            uint32_t* __restrict__ zbuf) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n_sfm)
                return;
            const float P[3] = {
                sfm_positions[i * 3u + 0u],
                sfm_positions[i * 3u + 1u],
                sfm_positions[i * 3u + 2u],
            };
            if (!isfinite(P[0]) || !isfinite(P[1]) || !isfinite(P[2]))
                return;
            float px = 0.0f, py = 0.0f, d_x = 0.0f;
            if (!project_world_point(view.cam, P, px, py, d_x))
                return;
            if (!(d_x > min_valid_depth) || !inside_aperture_guard(view, px, py))
                return;
            if (px < 1.0f || py < 1.0f ||
                px >= static_cast<float>(view.width - 1) ||
                py >= static_cast<float>(view.height - 1)) {
                return;
            }
            float d_cam[3], R_rs[9], t_rs[3], C_w[3];
            if (!unproject_camera_ray_and_pose(view.cam, px, py, d_cam, R_rs, t_rs, C_w))
                return;
            const float rx = P[0] - C_w[0];
            const float ry = P[1] - C_w[1];
            const float rz = P[2] - C_w[2];
            const float r_sfm = sqrtf(rx * rx + ry * ry + rz * rz);
            if (!isfinite(r_sfm) || !(r_sfm > min_valid_depth))
                return;
            if (sfm_normals != nullptr) {
                const float nx = sfm_normals[i * 3u + 0u];
                const float ny = sfm_normals[i * 3u + 1u];
                const float nz = sfm_normals[i * 3u + 2u];
                const float n2 = nx * nx + ny * ny + nz * nz;
                if (isfinite(n2) && n2 > 0.25f) {
                    const float ndot = (nx * rx + ny * ry + nz * rz) / (r_sfm * sqrtf(n2));
                    if (ndot > -0.10f)
                        return;
                }
            }
            const int gx = min(max(static_cast<int>(px * static_cast<float>(kCalZbufSide) /
                                                    static_cast<float>(view.width)),
                                   0),
                               kCalZbufSide - 1);
            const int gy = min(max(static_cast<int>(py * static_cast<float>(kCalZbufSide) /
                                                    static_cast<float>(view.height)),
                                   0),
                               kCalZbufSide - 1);
            atomicMin(&zbuf[gy * kCalZbufSide + gx], __float_as_uint(r_sfm));
        }

        __device__ __forceinline__ bool eval_cal_sfm_sample(
            const DepthSeedViewGpu& view,
            const float* __restrict__ sfm_positions,
            const float* __restrict__ sfm_normals,
            const uint32_t i,
            const float mask_valid_threshold,
            const float min_valid_depth,
            const uint32_t* __restrict__ zbuf,
            TsdfDepthCalSample& out) {
            const float P[3] = {
                sfm_positions[i * 3u + 0u],
                sfm_positions[i * 3u + 1u],
                sfm_positions[i * 3u + 2u],
            };
            if (!isfinite(P[0]) || !isfinite(P[1]) || !isfinite(P[2]))
                return false;
            float px = 0.0f, py = 0.0f, d_x = 0.0f;
            if (!project_world_point(view.cam, P, px, py, d_x))
                return false;
            if (!(d_x > min_valid_depth) || !inside_aperture_guard(view, px, py))
                return false;
            const int ix = static_cast<int>(floorf(px));
            const int iy = static_cast<int>(floorf(py));
            if (ix < 1 || iy < 1 || ix + 1 >= view.width || iy + 1 >= view.height)
                return false;
            const size_t pidx = static_cast<size_t>(iy) * static_cast<size_t>(view.width) + static_cast<size_t>(ix);
            if (view.mask != nullptr && view.mask[pidx] < mask_valid_threshold)
                return false;
            if (view.ray_state != nullptr &&
                view.ray_state[pidx] != static_cast<uint8_t>(DepthSeedRayState::Finite)) {
                return false;
            }

            float d_cam[3], R_rs[9], t_rs[3], C_w[3];
            if (!unproject_camera_ray_and_pose(view.cam, px, py, d_cam, R_rs, t_rs, C_w))
                return false;
            const float rx = P[0] - C_w[0];
            const float ry = P[1] - C_w[1];
            const float rz = P[2] - C_w[2];
            const float r_sfm = sqrtf(rx * rx + ry * ry + rz * rz);
            const float min_cal_depth =
                (view.depth_cal_ref_length > 0.0f && isfinite(view.depth_cal_ref_length))
                    ? fmaxf(min_valid_depth, 0.05f * view.depth_cal_ref_length)
                    : min_valid_depth;
            if (!isfinite(r_sfm) || !(r_sfm > min_cal_depth))
                return false;
            if (sfm_normals != nullptr) {
                const float nx = sfm_normals[i * 3u + 0u];
                const float ny = sfm_normals[i * 3u + 1u];
                const float nz = sfm_normals[i * 3u + 2u];
                const float n2 = nx * nx + ny * ny + nz * nz;
                if (isfinite(n2) && n2 > 0.25f) {
                    const float ndot = (nx * rx + ny * ry + nz * rz) / (r_sfm * sqrtf(n2));
                    if (ndot > -0.10f)
                        return false;
                }
            }
            const int gx = min(max(static_cast<int>(px * static_cast<float>(kCalZbufSide) /
                                                    static_cast<float>(view.width)),
                                   0),
                               kCalZbufSide - 1);
            const int gy = min(max(static_cast<int>(py * static_cast<float>(kCalZbufSide) /
                                                    static_cast<float>(view.height)),
                                   0),
                               kCalZbufSide - 1);
            const uint32_t zb = zbuf[gy * kCalZbufSide + gx];
            if (zb == kCalZbufFltMaxBits)
                return false;
            const float front_r = __uint_as_float(zb);
            if (r_sfm > 1.05f * front_r)
                return false;

            float d_aff = 0.0f;
            if (!decode_calibrated_depth(view, view.depth[pidx], min_valid_depth, d_aff))
                return false;
            if (view.use_optical_axis_depth) {
                if (!(d_cam[2] > 1.0e-4f))
                    return false;
                d_aff = d_aff / d_cam[2];
            }
            if (!isfinite(d_aff) || !(d_aff > min_cal_depth))
                return false;
            const float ratio = r_sfm / d_aff;
            if (ratio < 0.45f || ratio > 2.2f)
                return false;
            out = TsdfDepthCalSample{d_cam[0], d_cam[1], d_cam[2], d_aff, r_sfm, i};
            return true;
        }

        __device__ __forceinline__ uint32_t permute_cal_point_id(
            const uint32_t tid,
            const uint32_t n_sfm,
            const uint32_t camera_uid) {
            return static_cast<uint32_t>(
                (static_cast<uint64_t>(tid) * 1000000007ull +
                 static_cast<uint64_t>(camera_uid) * 2654435761ull) %
                static_cast<uint64_t>(n_sfm));
        }

        __global__ void tsdf_cal_mark_and_count_kernel(
            const DepthSeedViewGpu view,
            const float* __restrict__ sfm_positions,
            const float* __restrict__ sfm_normals,
            const uint32_t n_sfm,
            const uint32_t camera_uid,
            const float mask_valid_threshold,
            const float min_valid_depth,
            const uint32_t* __restrict__ zbuf,
            uint8_t* __restrict__ valid_flags,
            uint32_t* __restrict__ block_counts) {
            constexpr uint32_t kCalThreads = 256u;
            const uint32_t lid = threadIdx.x;
            const uint32_t tid = blockIdx.x * kCalThreads + lid;
            uint32_t ok = 0u;
            if (tid < n_sfm) {
                const uint32_t pid = permute_cal_point_id(tid, n_sfm, camera_uid);
                TsdfDepthCalSample tmp{};
                ok = eval_cal_sfm_sample(view, sfm_positions, sfm_normals, pid,
                                         mask_valid_threshold, min_valid_depth, zbuf, tmp)
                         ? 1u
                         : 0u;
                valid_flags[tid] = static_cast<uint8_t>(ok);
            }
            __shared__ uint32_t s_sum[kCalThreads];
            s_sum[lid] = ok;
            __syncthreads();
            for (uint32_t s = kCalThreads >> 1; s > 0u; s >>= 1) {
                if (lid < s)
                    s_sum[lid] += s_sum[lid + s];
                __syncthreads();
            }
            if (lid == 0u)
                block_counts[blockIdx.x] = s_sum[0];
        }

        __global__ void tsdf_cal_compact_samples_kernel(
            const DepthSeedViewGpu view,
            const float* __restrict__ sfm_positions,
            const float* __restrict__ sfm_normals,
            const uint32_t n_sfm,
            const uint32_t camera_uid,
            const float mask_valid_threshold,
            const float min_valid_depth,
            const uint32_t* __restrict__ zbuf,
            const uint8_t* __restrict__ valid_flags,
            const uint32_t* __restrict__ block_offsets,
            TsdfDepthCalSample* __restrict__ out_samples,
            const uint32_t max_samples) {
            constexpr uint32_t kCalThreads = 256u;
            const uint32_t base = block_offsets[blockIdx.x];
            if (base >= max_samples)
                return;
            const uint32_t lid = threadIdx.x;
            const uint32_t tid = blockIdx.x * kCalThreads + lid;
            const uint32_t flag = (tid < n_sfm) ? static_cast<uint32_t>(valid_flags[tid]) : 0u;
            __shared__ uint32_t s_scan[kCalThreads];
            s_scan[lid] = flag;
            __syncthreads();
            for (uint32_t offset = 1u; offset < kCalThreads; offset <<= 1u) {
                const uint32_t val = (lid >= offset) ? s_scan[lid - offset] : 0u;
                __syncthreads();
                s_scan[lid] += val;
                __syncthreads();
            }
            const uint32_t pos = base + (s_scan[lid] - flag);
            if (flag != 0u && pos < max_samples) {
                const uint32_t pid = permute_cal_point_id(tid, n_sfm, camera_uid);
                TsdfDepthCalSample s{};
                if (eval_cal_sfm_sample(view, sfm_positions, sfm_normals, pid,
                                        mask_valid_threshold, min_valid_depth, zbuf, s)) {
                    out_samples[pos] = s;
                }
            }
        }

    } // namespace

    bool launch_tsdf_sample_sfm_residuals(
        const DepthSeedViewGpu& view,
        const float* d_sfm_positions,
        const float* d_sfm_normals,
        const uint32_t n_sfm,
        const uint32_t camera_uid,
        const float mask_valid_threshold,
        const float min_valid_depth,
        uint32_t* d_coarse_zbuf,
        uint8_t* d_valid_flags,
        uint32_t* d_block_counts,
        TsdfDepthCalSample* d_out_samples,
        uint32_t* d_out_count,
        const uint32_t max_samples,
        const cudaStream_t stream) {
        if (!d_sfm_positions || n_sfm == 0u || !d_coarse_zbuf || !d_valid_flags || !d_block_counts ||
            !d_out_samples || !d_out_count || max_samples == 0u || !view.depth ||
            view.width <= 2 || view.height <= 2) {
            return false;
        }
        if (cudaMemsetAsync(d_out_count, 0, sizeof(uint32_t), stream) != cudaSuccess)
            return false;
        constexpr uint32_t kThreads = 256u;
        const uint32_t zb_blocks = (static_cast<uint32_t>(kCalZbufSide * kCalZbufSide) + kThreads - 1u) / kThreads;
        tsdf_cal_init_zbuf_kernel<<<zb_blocks, kThreads, 0, stream>>>(d_coarse_zbuf);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        const uint32_t pt_blocks = (n_sfm + kThreads - 1u) / kThreads;
        tsdf_cal_zbuf_kernel<<<pt_blocks, kThreads, 0, stream>>>(
            view, d_sfm_positions, d_sfm_normals, n_sfm, min_valid_depth, d_coarse_zbuf);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        tsdf_cal_mark_and_count_kernel<<<pt_blocks, kThreads, 0, stream>>>(
            view, d_sfm_positions, d_sfm_normals, n_sfm, camera_uid, mask_valid_threshold, min_valid_depth,
            d_coarse_zbuf, d_valid_flags, d_block_counts);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        tsdf_exclusive_scan_blocks_kernel<<<1, 1, 0, stream>>>(
            d_block_counts, pt_blocks, d_out_count, max_samples);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        tsdf_cal_compact_samples_kernel<<<pt_blocks, kThreads, 0, stream>>>(
            view, d_sfm_positions, d_sfm_normals, n_sfm, camera_uid, mask_valid_threshold, min_valid_depth,
            d_coarse_zbuf, d_valid_flags, d_block_counts, d_out_samples, max_samples);
        return cudaGetLastError() == cudaSuccess;
    }

} // namespace lfs::training::tsdf_kernels
