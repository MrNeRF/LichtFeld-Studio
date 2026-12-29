/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "blend_bookkeeping.cuh"
#include "buffer_utils.h"
#include "gaussian_evaluation.cuh"
#include "helper_math.h"
#include "instance_sort.cuh"
#include "kernel_utils.cuh"
#include "lfs/training/screen_share.cuh"
#include "rasterization_config.h"
#include "rolling_shutter.cuh"
#include "utils.h"
#include <cooperative_groups.h>
#include <cstdint>
#include <cub/block/block_scan.cuh>
namespace cg = cooperative_groups;

namespace fast_lfs::rasterization::kernels::forward {

    __device__ __forceinline__ void report_forward_status(
        FastGSForwardStatus* __restrict__ status,
        const unsigned int flag,
        const uint source_index,
        const uint tile_index,
        const std::uint64_t value,
        const uint4 bounds,
        const uint expected_count,
        const uint actual_count) {
        report_fastgs_status(
            status,
            flag,
            source_index,
            tile_index,
            value,
            bounds,
            expected_count,
            actual_count);
    }

    __device__ __forceinline__ uint depth_sort_key(float depth) {
        return __float_as_uint(depth);
    }

    __device__ __forceinline__ std::uint64_t load_acquire_u64(const std::uint64_t* ptr) {
        std::uint64_t val;
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
        return val;
    }

    __device__ __forceinline__ void store_release_u64(std::uint64_t* ptr, const std::uint64_t val) {
        asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
    }

    static __global__ void iota_u32_cu(uint* __restrict__ out, const uint count) {
        const uint index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index < count)
            out[index] = index;
    }

    static __global__ void forward_prologue_clear_cu(
        uint2* __restrict__ tile_instance_ranges,
        const uint n_tiles,
        FastGSForwardStatus* __restrict__ forward_status,
        std::uint64_t* __restrict__ scan_words,
        const uint n_scan_words,
        std::uint8_t* __restrict__ active_block_flag,
        const uint n_blocks,
        uint* __restrict__ tile_lpt_scratch,
        const uint n_lpt_scratch) {
        const uint tid = blockIdx.x * blockDim.x + threadIdx.x;
        const uint stride = gridDim.x * blockDim.x;
        if (tid == 0u && forward_status != nullptr) {
            *forward_status = FastGSForwardStatus{};
        }
        for (uint i = tid; i < n_tiles; i += stride) {
            tile_instance_ranges[i] = make_uint2(0u, 0u);
        }
        for (uint i = tid; i < n_scan_words; i += stride) {
            scan_words[i] = 0ull;
        }
        for (uint i = tid; i < n_blocks; i += stride) {
            active_block_flag[i] = 0u;
        }
        for (uint i = tid; i < n_lpt_scratch; i += stride) {
            tile_lpt_scratch[i] = 0u;
        }
    }

    // Monotonic 8-bit log-bucket mapping for tile instance counts:
    // exact for 0..31, 4-bit mantissa (16 bins/octave) up to 524,287, clamped at 255.
    __device__ __forceinline__ uint tile_lpt_bin(const uint count) {
        if (count < 16u)
            return count;
        const uint msb = 31u - static_cast<uint>(__clz(static_cast<int>(count)));
        const uint mantissa = (count >> (msb - 4u)) & 0xfu;
        return min((msb - 3u) * 16u + mantissa, 255u);
    }

    // Kernel 1 of 2-kernel 8-bit log-bucket LPT sort: accumulates per-bin histogram
    // into scratch[0..255]; the last retiring block computes descending exclusive
    // scatter offsets into scratch[256..511] and resets scratch[0..255] and scratch[512].
    static __global__ void __launch_bounds__(256) tile_lpt_histogram_cu(
        const uint2* __restrict__ tile_instance_ranges,
        uint* __restrict__ scratch,
        const uint n_tiles) {
        const uint tid = threadIdx.x;
        __shared__ uint s_hist[kTileLptBins];
        s_hist[tid] = 0u;
        __syncthreads();

        const uint idx = blockIdx.x * 256u + tid;
        if (idx < n_tiles) {
            const uint2 r = tile_instance_ranges[idx];
            const uint cnt = (r.y > r.x) ? (r.y - r.x) : 0u;
            atomicAdd(&s_hist[tile_lpt_bin(cnt)], 1u);
        }
        __syncthreads();

        const uint local_cnt = s_hist[tid];
        if (local_cnt != 0u) {
            atomicAdd(&scratch[tid], local_cnt);
        }
        __threadfence();
        __syncthreads();

        __shared__ bool s_is_last;
        if (tid == 0u) {
            s_is_last = (atomicAdd(&scratch[kTileLptBins * 2], 1u) + 1u == gridDim.x);
            if (s_is_last) {
                __threadfence();
            }
        }
        __syncthreads();

        if (s_is_last) {
            const uint rev_bin = static_cast<uint>(kTileLptBins - 1) - tid;
            const uint h = __ldcg(&scratch[rev_bin]);
            using BlockScan = cub::BlockScan<uint, 256>;
            __shared__ typename BlockScan::TempStorage scan_temp;
            uint excl = 0u;
            BlockScan(scan_temp).ExclusiveSum(h, excl);
            scratch[static_cast<uint>(kTileLptBins) + rev_bin] = excl;
            scratch[rev_bin] = 0u;
            if (tid == 0u) {
                scratch[kTileLptBins * 2] = 0u;
            }
        }
    }

    // Kernel 2 of 2-kernel 8-bit log-bucket LPT sort: per-CTA shared-memory binning
    // claims one contiguous global slot range per non-empty bin and scatters tile IDs.
    static __global__ void __launch_bounds__(256) tile_lpt_scatter_cu(
        const uint2* __restrict__ tile_instance_ranges,
        uint* __restrict__ scratch,
        uint* __restrict__ tile_order,
        const uint n_tiles) {
        const uint tid = threadIdx.x;
        __shared__ uint s_count[kTileLptBins];
        __shared__ uint s_base[kTileLptBins];
        s_count[tid] = 0u;
        __syncthreads();

        const uint idx = blockIdx.x * 256u + tid;
        uint bin = 0u;
        uint local_pos = 0u;
        if (idx < n_tiles) {
            const uint2 r = tile_instance_ranges[idx];
            const uint cnt = (r.y > r.x) ? (r.y - r.x) : 0u;
            bin = tile_lpt_bin(cnt);
            local_pos = atomicAdd(&s_count[bin], 1u);
        }
        __syncthreads();

        const uint c = s_count[tid];
        if (c > 0u) {
            s_base[tid] = atomicAdd(&scratch[static_cast<uint>(kTileLptBins) + tid], c);
        }
        __syncthreads();

        if (idx < n_tiles) {
            tile_order[s_base[bin] + local_pos] = idx;
        }
    }

    // Single-pass forward preprocess + conservative frustum cull + compact 64-bit
    // decoupled-lookback visibility compaction. Assigns deterministic ascending work_idx
    // with 8-byte lookback tiles (no per-instance prefix scan or dead offset store).
    // HAS_AUX=false specializes the hot RGB/center-depth path (no surface_depth plane or
    // camera normals) so rotation/variance/cov3d die before tile counting -> 0 local spills.
    template <int ACTIVE_SH_BASES, bool SH_Q16, bool HAS_AUX, typename... NativeLensArg>
    __global__ void __launch_bounds__(config::block_size_preprocess, 4) preprocess_single_pass_cu(
        const float3* __restrict__ means,
        const float3* __restrict__ raw_scales,
        const float4* __restrict__ raw_rotations,
        const float* __restrict__ raw_opacities,
        const float3* __restrict__ sh_coefficients_0,
        const float4* __restrict__ sh_coefficients_rest,
        const float2* __restrict__ sh_value_bounds,
        const uint sh_value_n_cells,
        const uint sh_value_bits,
        const float4* __restrict__ w2c,
        const float3* __restrict__ cam_position,
        ScanHeader* __restrict__ scan_header,
        std::uint64_t* __restrict__ scan_tiles,
        std::uint8_t* __restrict__ active_block_flag,
        uint* __restrict__ active_block_ids,
        uint* __restrict__ primitive_work_indices,
        uint* __restrict__ visible_indices,
        uint* __restrict__ primitive_depth_keys,
        float3* __restrict__ primitive_depth_planes,
        uint* __restrict__ primitive_n_touched_tiles,
        ushort4* __restrict__ primitive_screen_bounds,
        PackedMeanBBox* __restrict__ projected_geometry,
        ProjectedAttrs* __restrict__ projected_attrs,
        float3* __restrict__ primitive_normals,
        const uint n_primitives,
        const uint visible_cap,
        const uint n_blocks,
        const uint grid_width,
        const uint grid_height,
        const uint sh_layout_slots,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const float clip_left,
        const float clip_right,
        const float clip_top,
        const float clip_bottom,
        const float near_,
        const float far_,
        const bool mip_filter,
        const float dilation_scale,
        const bool surface_depth,
        const bool radial_sort,
        float* __restrict__ max_screen_share,
        const NativeLensArg... lens) {
        static_assert(native_lens_pack_v<NativeLensArg...>);
        constexpr bool NATIVE = native_lens_v<NativeLensArg...>;
        static_assert(config::block_size_preprocess == 256, "single-pass preprocess assumes 256-thread blocks");
        const uint tid = threadIdx.x;
        const uint lane = tid & 31u;
        const uint warp = tid >> 5;

        __shared__ uint s_bid;
        if (tid == 0u) {
            s_bid = atomicAdd(&scan_header->next_block, 1u);
        }
        __syncthreads();
        const uint bid = s_bid;
        const uint primitive_idx = bid * 256u + tid;
        const bool in_range = primitive_idx < n_primitives;
        bool active = in_range;

        float4 w2c_r1 = w2c[0];
        float4 w2c_r2 = w2c[1];
        float4 w2c_r3 = w2c[2];

        const float3 mean3d = active ? means[primitive_idx] : make_float3(0.0f, 0.0f, 0.0f);
        constexpr bool ROLLING = (std::is_base_of_v<RollingLens, NativeLensArg> || ...);
        [[maybe_unused]] rolling::Projection rs{};
        float3 camera_center = cam_position[0];
        if constexpr (ROLLING) {
            rs = rolling::solve_rolling_shutter_projection(mean3d, lens..., fx, fy, cx, cy);
            active = active && rs.p.valid;
            const auto* mid = reinterpret_cast<const float*>(w2c);
            const auto mid_center = -(glm::transpose(rolling::rotation(mid)) * rolling::translation(mid));
            camera_center += rolling::xyz(rs.pose.C - mid_center);
            w2c_r1 = rs.pose.row(0);
            w2c_r2 = rs.pose.row(1);
            w2c_r3 = rs.pose.row(2);
        }
        float depth = w2c_r3.x * mean3d.x + w2c_r3.y * mean3d.y + w2c_r3.z * mean3d.z + w2c_r3.w;
        [[maybe_unused]] float3 cam_point;
        if constexpr (ROLLING) {
            depth = rs.p.depth;
        } else if constexpr (NATIVE) {
            cam_point = make_float3(w2c_r1.x * mean3d.x + w2c_r1.y * mean3d.y + w2c_r1.z * mean3d.z + w2c_r1.w,
                                    w2c_r2.x * mean3d.x + w2c_r2.y * mean3d.y + w2c_r2.z * mean3d.z + w2c_r2.w,
                                    depth);
            // A fisheye culls and orders by ray distance, a distorted perspective by camera z.
            if (((lens.kind == ProjectionKind::Fisheye) && ...))
                depth = length(cam_point);
        }
        if (!isfinite(mean3d.x) || !isfinite(mean3d.y) || !isfinite(mean3d.z) ||
            depth < near_ || depth > far_) {
            active = false;
        }

        uint n_touched_tiles = 0u;
        uint4 screen_bounds = make_uint4(0u, 0u, 0u, 0u);
        float2 mean2d = make_float2(0.0f, 0.0f);
        float3 conic = make_float3(0.0f, 0.0f, 0.0f);
        float output_opacity = 0.0f;
        float extent_x_full = 0.0f;
        float extent_y_full = 0.0f;
        float3 cam_normal = make_float3(0.0f, 0.0f, 0.0f);
        float3 depth_plane = make_float3(0.0f, 0.0f, 0.0f);
        float screen_share_val = 0.0f;

        if (__ballot_sync(0xffffffffu, active) != 0u) {
            const float raw_opacity = active ? raw_opacities[primitive_idx] : -100.0f;
            float opacity = 0.0f;
            if constexpr (HAS_AUX) {
                opacity = 1.0f / (1.0f + expf(-raw_opacity));
                if (!isfinite(raw_opacity) || opacity < config::min_alpha_threshold) {
                    active = false;
                }
            } else {
                // For raw_opacity < -5.545, sigmoid(raw_opacity) < 0.003892 < 1/255 strictly.
                if (!isfinite(raw_opacity) || raw_opacity < -5.545f) {
                    active = false;
                } else {
                    opacity = 1.0f / (1.0f + expf(-raw_opacity));
                    if (opacity < config::min_alpha_threshold) {
                        active = false;
                    }
                }
            }

            if (__ballot_sync(0xffffffffu, active) != 0u) {
                const float3 raw_scale = active ? raw_scales[primitive_idx] : make_float3(0.0f, 0.0f, 0.0f);
                if (!isfinite(raw_scale.x) || !isfinite(raw_scale.y) || !isfinite(raw_scale.z)) {
                    active = false;
                }

                const float inv_depth = active ? (1.0f / depth) : 0.0f;
                const float x = (w2c_r1.x * mean3d.x + w2c_r1.y * mean3d.y + w2c_r1.z * mean3d.z + w2c_r1.w) * inv_depth;
                const float y = (w2c_r2.x * mean3d.x + w2c_r2.y * mean3d.y + w2c_r2.z * mean3d.z + w2c_r2.w) * inv_depth;
                mean2d = make_float2(x * fx + cx, y * fy + cy);

                const float tx = clamp(x, clip_left, clip_right);
                const float ty = clamp(y, clip_top, clip_bottom);
                const float j11 = fx * inv_depth;
                const float j13 = -j11 * tx;
                const float j22 = fy * inv_depth;
                const float j23 = -j22 * ty;
                float3 jw_r1 = make_float3(
                    j11 * w2c_r1.x + j13 * w2c_r3.x,
                    j11 * w2c_r1.y + j13 * w2c_r3.y,
                    j11 * w2c_r1.z + j13 * w2c_r3.z);
                float3 jw_r2 = make_float3(
                    j22 * w2c_r2.x + j23 * w2c_r3.x,
                    j22 * w2c_r2.y + j23 * w2c_r3.y,
                    j22 * w2c_r2.z + j23 * w2c_r3.z);
                [[maybe_unused]] native::Projection<float> projection{};
                if constexpr (ROLLING) {
                    projection = rs.p;
                    mean2d = make_float2(projection.mean_x, projection.mean_y);
                    // All frustum, tile and pixel bounds below use the same sheared
                    // ellipse as blending, including the implicit scanline factor.
                    jw_r1 = rs.world_row(rs.k0);
                    jw_r2 = rs.world_row(rs.k1);
                } else if constexpr (NATIVE) {
                    if (active)
                        projection = native::project<float>(
                            lens..., fx, fy, cx, cy, cam_point.x, cam_point.y, cam_point.z);
                    if (!projection.valid)
                        active = false;
                    mean2d = make_float2(projection.mean_x, projection.mean_y);
                    jw_r1 = native::jw_row(projection.j[0], projection.j[1], projection.j[2], w2c_r1, w2c_r2, w2c_r3);
                    jw_r2 = native::jw_row(projection.j[3], projection.j[4], projection.j[5], w2c_r1, w2c_r2, w2c_r3);
                }

                const float3 clamped_scale = make_float3(
                    fminf(raw_scale.x, config::max_raw_scale),
                    fminf(raw_scale.y, config::max_raw_scale),
                    fminf(raw_scale.z, config::max_raw_scale));
                const float kernel_size = (mip_filter ? config::dilation_mip_filter : config::dilation) * dilation_scale;

                // Conservative frustum rejection using isotropic upper bound on cov2d before loading rotations.
                const float w_tiles = static_cast<float>(grid_width * static_cast<uint>(config::tile_width));
                const float h_tiles = static_cast<float>(grid_height * static_cast<uint>(config::tile_height));
                const float dist_x = fmaxf(-mean2d.x, mean2d.x - w_tiles);
                const float dist_y = fmaxf(-mean2d.y, mean2d.y - h_tiles);
                if (active && (dist_x > 0.0f || dist_y > 0.0f)) {
                    const float max_s = fmaxf(fmaxf(clamped_scale.x, clamped_scale.y), clamped_scale.z);
                    const float max_v = expf(2.0f * max_s);
                    const float max_ext_x = 3.34f * sqrtf(max_v * dot(jw_r1, jw_r1) + kernel_size);
                    const float max_ext_y = 3.34f * sqrtf(max_v * dot(jw_r2, jw_r2) + kernel_size);
                    if (dist_x > max_ext_x + 1.0f || dist_y > max_ext_y + 1.0f) {
                        active = false;
                    }
                }

                if (__ballot_sync(0xffffffffu, active) != 0u) {
                    const float4 raw_rotation = active ? raw_rotations[primitive_idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (!isfinite(raw_rotation.x) || !isfinite(raw_rotation.y) ||
                        !isfinite(raw_rotation.z) || !isfinite(raw_rotation.w)) {
                        active = false;
                    }
                    const float qr = raw_rotation.x;
                    const float qx = raw_rotation.y;
                    const float qy = raw_rotation.z;
                    const float qz = raw_rotation.w;
                    const float qrr_raw = qr * qr, qxx_raw = qx * qx, qyy_raw = qy * qy, qzz_raw = qz * qz;
                    const float q_norm_sq = qrr_raw + qxx_raw + qyy_raw + qzz_raw;
                    if (q_norm_sq < 1e-8f) {
                        active = false;
                    }

                    if (__ballot_sync(0xffffffffu, active) != 0u) {
                        const float3 variance = make_float3(
                            expf(2.0f * clamped_scale.x),
                            expf(2.0f * clamped_scale.y),
                            expf(2.0f * clamped_scale.z));
                        const float q_norm_sq_safe = fmaxf(q_norm_sq, 1e-8f);
                        const float inv_q_norm_sq = 2.0f / q_norm_sq_safe;
                        const float qxx = qxx_raw * inv_q_norm_sq, qyy = qyy_raw * inv_q_norm_sq, qzz = qzz_raw * inv_q_norm_sq;
                        const float qxy = qx * qy * inv_q_norm_sq, qxz = qx * qz * inv_q_norm_sq, qyz = qy * qz * inv_q_norm_sq;
                        const float qrx = qr * qx * inv_q_norm_sq, qry = qr * qy * inv_q_norm_sq, qrz = qr * qz * inv_q_norm_sq;
                        const mat3x3 rotation = {
                            1.0f - (qyy + qzz), qxy - qrz, qry + qxz,
                            qrz + qxy, 1.0f - (qxx + qzz), qyz - qrx,
                            qxz - qry, qrx + qyz, 1.0f - (qxx + qyy)};
                        const mat3x3 rotation_scaled = {
                            rotation.m11 * variance.x, rotation.m12 * variance.y, rotation.m13 * variance.z,
                            rotation.m21 * variance.x, rotation.m22 * variance.y, rotation.m23 * variance.z,
                            rotation.m31 * variance.x, rotation.m32 * variance.y, rotation.m33 * variance.z};
                        const mat3x3_triu cov3d{
                            rotation_scaled.m11 * rotation.m11 + rotation_scaled.m12 * rotation.m12 + rotation_scaled.m13 * rotation.m13,
                            rotation_scaled.m11 * rotation.m21 + rotation_scaled.m12 * rotation.m22 + rotation_scaled.m13 * rotation.m23,
                            rotation_scaled.m11 * rotation.m31 + rotation_scaled.m12 * rotation.m32 + rotation_scaled.m13 * rotation.m33,
                            rotation_scaled.m21 * rotation.m21 + rotation_scaled.m22 * rotation.m22 + rotation_scaled.m23 * rotation.m23,
                            rotation_scaled.m21 * rotation.m31 + rotation_scaled.m22 * rotation.m32 + rotation_scaled.m23 * rotation.m33,
                            rotation_scaled.m31 * rotation.m31 + rotation_scaled.m32 * rotation.m32 + rotation_scaled.m33 * rotation.m33,
                        };
                        const float3 jwc_r1 = make_float3(
                            jw_r1.x * cov3d.m11 + jw_r1.y * cov3d.m12 + jw_r1.z * cov3d.m13,
                            jw_r1.x * cov3d.m12 + jw_r1.y * cov3d.m22 + jw_r1.z * cov3d.m23,
                            jw_r1.x * cov3d.m13 + jw_r1.y * cov3d.m23 + jw_r1.z * cov3d.m33);
                        const float3 jwc_r2 = make_float3(
                            jw_r2.x * cov3d.m11 + jw_r2.y * cov3d.m12 + jw_r2.z * cov3d.m13,
                            jw_r2.x * cov3d.m12 + jw_r2.y * cov3d.m22 + jw_r2.z * cov3d.m23,
                            jw_r2.x * cov3d.m13 + jw_r2.y * cov3d.m23 + jw_r2.z * cov3d.m33);
                        float3 cov2d = make_float3(dot(jwc_r1, jw_r1), dot(jwc_r1, jw_r2), dot(jwc_r2, jw_r2));

                        const float det_raw = mip_filter ? fmaxf(cov2d.x * cov2d.z - cov2d.y * cov2d.y, 0.0f) : 0.0f;
                        cov2d.x += kernel_size;
                        cov2d.z += kernel_size;
                        const float det = cov2d.x * cov2d.z - cov2d.y * cov2d.y;
                        if (det < config::min_cov2d_determinant) {
                            active = false;
                        }
                        if constexpr (NATIVE) {
                            if (!isfinite(det))
                                active = false;
                        }
                        const float det_rcp = 1.0f / det;
                        output_opacity = mip_filter ? opacity * sqrtf(det_raw * det_rcp) : opacity;
                        if (output_opacity < config::min_alpha_threshold) {
                            active = false;
                        }

                        conic = make_float3(cov2d.z * det_rcp, -cov2d.y * det_rcp, cov2d.x * det_rcp);
                        const float power_threshold = logf(output_opacity * config::min_alpha_threshold_rcp);
                        const float power_threshold_factor = sqrtf(2.0f * power_threshold);
                        const float extent_x = fmaxf(power_threshold_factor * sqrtf(cov2d.x) - 0.5f, 0.0f);
                        const float extent_y = fmaxf(power_threshold_factor * sqrtf(cov2d.z) - 0.5f, 0.0f);
                        if constexpr (NATIVE) {
                            if (!native::valid_ellipse_diagonals(cov2d.x, cov2d.z, conic.x, conic.z))
                                active = false;
                            screen_bounds = active
                                                ? compute_screen_tile_bounds<true>(mean2d, extent_x, extent_y,
                                                                                   min(grid_width, 65535u), min(grid_height, 65535u))
                                                : make_uint4(0u, 0u, 0u, 0u);
                            // For rear-hemisphere fisheye primitives (theta > 95 deg), the linearized EWA
                            // Jacobian inflates by theta/sin(theta) and can bleed across the entire image
                            // onto physically unreachable rays (biasing road depth & depth-coherence).
                            // Compute the exact oriented ellipsoid support cone in camera coordinates
                            // (Sigma_cam = (R_c R_g) diag(sigma^2) (R_c R_g)^T) when the shutter pose is
                            // stationary (moving rolling-shutter scanline shear and readout motion sweep
                            // can legitimately cover tiles beyond the single-pose u_0 cone).
                            bool cone_clamp_ok = true;
                            if constexpr (ROLLING) {
                                const float w2 = rs.omega.x * rs.omega.x + rs.omega.y * rs.omega.y + rs.omega.z * rs.omega.z;
                                const float v2 = rs.velocity.x * rs.velocity.x + rs.velocity.y * rs.velocity.y +
                                                 rs.velocity.z * rs.velocity.z;
                                const float vo2 = rs.v_origin.x * rs.v_origin.x + rs.v_origin.y * rs.v_origin.y +
                                                  rs.v_origin.z * rs.v_origin.z;
                                cone_clamp_ok = (w2 == 0.0f && v2 == 0.0f && vo2 == 0.0f);
                            }
                            if (active && cone_clamp_ok && ((lens.kind == ProjectionKind::Fisheye) && ...) &&
                                projection.uz < -0.08715574f) {
                                const float3 u_dir = make_float3(projection.ux, projection.uy, projection.uz);
                                const float u_xy = hypotf(u_dir.x, u_dir.y);
                                const float domain_lim = ((lens.domain_limit), ...);
                                const float theta_c = acosf(fmaxf(fminf(u_dir.z, 1.0f), -1.0f));
                                const float r_min_dx = ((lens.render_min_dx), ...);
                                const float r_max_dx = ((lens.render_max_dx), ...);
                                const float r_min_dy = ((lens.render_min_dy), ...);
                                const float r_max_dy = ((lens.render_max_dy), ...);
                                // Camera-frame Gaussian principal axes B = R_c * R_g (columns b0, b1, b2).
                                const float3 b0 = make_float3(
                                    w2c_r1.x * rotation.m11 + w2c_r1.y * rotation.m21 + w2c_r1.z * rotation.m31,
                                    w2c_r2.x * rotation.m11 + w2c_r2.y * rotation.m21 + w2c_r2.z * rotation.m31,
                                    w2c_r3.x * rotation.m11 + w2c_r3.y * rotation.m21 + w2c_r3.z * rotation.m31);
                                const float3 b1 = make_float3(
                                    w2c_r1.x * rotation.m12 + w2c_r1.y * rotation.m22 + w2c_r1.z * rotation.m32,
                                    w2c_r2.x * rotation.m12 + w2c_r2.y * rotation.m22 + w2c_r2.z * rotation.m32,
                                    w2c_r3.x * rotation.m12 + w2c_r3.y * rotation.m22 + w2c_r3.z * rotation.m32);
                                const float3 b2 = make_float3(
                                    w2c_r1.x * rotation.m13 + w2c_r1.y * rotation.m23 + w2c_r1.z * rotation.m33,
                                    w2c_r2.x * rotation.m13 + w2c_r2.y * rotation.m23 + w2c_r2.z * rotation.m33,
                                    w2c_r3.x * rotation.m13 + w2c_r3.y * rotation.m23 + w2c_r3.z * rotation.m33);
                                const float k2 = 2.0f * power_threshold;
                                // Rolling-shutter readout motion slightly widens the conservative bound;
                                // static captures use the exact oriented ellipsoid support without inflation.
                                const float var_scale = ROLLING ? (1.10f * 1.10f) : 1.0f;
                                const float vx = variance.x * var_scale;
                                const float vy = variance.y * var_scale;
                                const float vz = variance.z * var_scale;
                                const float sx = sqrtf(fmaxf(vx, 1e-12f));
                                const float sy = sqrtf(fmaxf(vy, 1e-12f));
                                const float sz = sqrtf(fmaxf(vz, 1e-12f));
                                const float bu0 = dot(b0, u_dir);
                                const float bu1 = dot(b1, u_dir);
                                const float bu2 = dot(b2, u_dir);
                                const float D = projection.depth;
                                // Inflated whitened center q = Sigma_inf^{-1/2} mu for cone expansion.
                                // When d_mahal2 <= k2, the 3D support ellipsoid contains the camera origin
                                // so its visual cone covers the full sphere S^2; leaving screen_bounds
                                // unchanged preserves exact rim continuity for both static and rolling shutter.
                                const float q0 = D * bu0 / sx;
                                const float q1 = D * bu1 / sy;
                                const float q2 = D * bu2 / sz;
                                const float d_mahal2 = q0 * q0 + q1 * q1 + q2 * q2;
                                if (d_mahal2 > k2) {
                                    // Exact 3D ellipsoid visual cone via circumscribed 32-gon in whitened space
                                    // mapped back through Sigma^{1/2}, plus interval arithmetic on every geodesic
                                    // edge. Guaranteed conservative for arbitrary anisotropy, oblique poses, and
                                    // near-antipode cones (zero missed interior extrema, zero false culling).
                                    const float q_norm = sqrtf(d_mahal2);
                                    const float inv_q = 1.0f / q_norm;
                                    const float3 q_hat = make_float3(q0 * inv_q, q1 * inv_q, q2 * inv_q);
                                    const float sin_alpha = fminf(sqrtf(k2) * inv_q, 0.999999f);
                                    const float cos_alpha = sqrtf(fmaxf(1.0f - sin_alpha * sin_alpha, 0.0f));
                                    const float3 ref = (fabsf(q_hat.x) < 0.9f) ? make_float3(1.0f, 0.0f, 0.0f)
                                                                             : make_float3(0.0f, 1.0f, 0.0f);
                                    float3 t1 = make_float3(
                                        q_hat.y * ref.z - q_hat.z * ref.y,
                                        q_hat.z * ref.x - q_hat.x * ref.z,
                                        q_hat.x * ref.y - q_hat.y * ref.x);
                                    const float t1_inv = rsqrtf(fmaxf(dot(t1, t1), 1e-12f));
                                    t1.x *= t1_inv;
                                    t1.y *= t1_inv;
                                    t1.z *= t1_inv;
                                    const float3 t2 = make_float3(
                                        q_hat.y * t1.z - q_hat.z * t1.y,
                                        q_hat.z * t1.x - q_hat.x * t1.z,
                                        q_hat.x * t1.y - q_hat.y * t1.x);

                                    constexpr int kPolyN = 32;
                                    constexpr float kTwoPiOverN = 6.28318530718f / static_cast<float>(kPolyN);
                                    constexpr float kSecH = 1.00485f; // >= 1 / cos(pi / 32)
                                    const float s_circ = sin_alpha * kSecH;
                                    const auto map_sigma_half = [&](const float3 w) {
                                        const float wx = w.x * sx;
                                        const float wy = w.y * sy;
                                        const float wz = w.z * sz;
                                        return make_float3(
                                            wx * b0.x + wy * b1.x + wz * b2.x,
                                            wx * b0.y + wy * b1.y + wz * b2.y,
                                            wx * b0.z + wy * b1.z + wz * b2.z);
                                    };
                                    const float c0_scale = cos_alpha * inv_q * D;
                                    const float3 c0 = make_float3(c0_scale * u_dir.x, c0_scale * u_dir.y, c0_scale * u_dir.z);
                                    const float3 c1 = map_sigma_half(make_float3(s_circ * t1.x, s_circ * t1.y, s_circ * t1.z));
                                    const float3 c2 = map_sigma_half(make_float3(s_circ * t2.x, s_circ * t2.y, s_circ * t2.z));

                                    // Exact test for whether the circumscribed cone contains +Z or -Z.
                                    const float cos_alpha_circ =
                                        cos_alpha * rsqrtf(fmaxf(cos_alpha * cos_alpha + s_circ * s_circ, 1e-12f));
                                    const float3 vz_w = make_float3(b0.z / sx, b1.z / sy, b2.z / sz);
                                    const float vz_dot = dot(vz_w, q_hat);
                                    const float vz_norm = sqrtf(fmaxf(dot(vz_w, vz_w), 1e-12f));
                                    const bool circ_contains_pos_z = (vz_dot >= cos_alpha_circ * vz_norm);
                                    const bool circ_contains_neg_z = (-vz_dot >= cos_alpha_circ * vz_norm);

                                    float kd[10];
                                    native::load_distortion(lens..., kd);
                                    const auto eval_radial_fisheye = [&](const float th) {
                                        const float t = th * th;
                                        return th * (1.0f + t * (kd[0] + t * (kd[1] + t * (kd[2] + t * kd[3]))));
                                    };
                                    const float pad = power_threshold_factor * sqrtf(kernel_size) +
                                                      (ROLLING ? 16.0f : 4.0f);
                                    const bool has_sensor_box = (r_max_dx > r_min_dx);
                                    const float s_min_x = r_min_dx - pad / fx;
                                    const float s_max_x = r_max_dx + pad / fx;
                                    const float s_min_y = r_min_dy - pad / fy;
                                    const float s_max_y = r_max_dy + pad / fy;
                                    const float th_cap = fminf(domain_lim * 0.9999f, 3.140f);

                                    float cmin_x = (theta_c < domain_lim) ? mean2d.x : 1e30f;
                                    float cmax_x = (theta_c < domain_lim) ? mean2d.x : -1e30f;
                                    float cmin_y = (theta_c < domain_lim) ? mean2d.y : 1e30f;
                                    float cmax_y = (theta_c < domain_lim) ? mean2d.y : -1e30f;
                                    float global_th_min = circ_contains_pos_z ? 0.0f : 4.0f;
                                    bool any_edge_hits_sensor = false;
                                    bool bounds_valid = true;

                                    const auto poly_vertex = [&](const int j) {
                                        float sn = 0.0f, cs = 1.0f;
                                        sincosf(static_cast<float>(j) * kTwoPiOverN, &sn, &cs);
                                        float3 v = make_float3(
                                            c0.x + cs * c1.x + sn * c2.x,
                                            c0.y + cs * c1.y + sn * c2.y,
                                            c0.z + cs * c1.z + sn * c2.z);
                                        const float inv_v = rsqrtf(fmaxf(dot(v, v), 1e-12f));
                                        return make_float3(v.x * inv_v, v.y * inv_v, v.z * inv_v);
                                    };
                                    const float3 v_first = poly_vertex(0);
                                    float3 v_prev = v_first;
                                    for (int j = 1; j <= kPolyN; ++j) {
                                        const float3 v_curr = (j == kPolyN) ? v_first : poly_vertex(j);
                                        const float3 a = v_prev;
                                        const float3 b = v_curr;
                                        v_prev = v_curr;

                                        // Exact global polar-angle [th_lo, th_hi] on geodesic arc a -> b.
                                        float cz_min = fminf(a.z, b.z);
                                        float cz_max = fmaxf(a.z, b.z);
                                        const float ab = dot(a, b);
                                        const float denom = (a.z + b.z) * (ab - 1.0f);
                                        if (fabsf(denom) > 1e-12f) {
                                            const float t_star = (a.z * ab - b.z) / denom;
                                            if (t_star > 0.0f && t_star < 1.0f) {
                                                const float om = 1.0f - t_star;
                                                const float z_star =
                                                    (om * a.z + t_star * b.z) *
                                                    rsqrtf(fmaxf(om * om + t_star * t_star + 2.0f * ab * om * t_star,
                                                                 1e-12f));
                                                cz_min = fminf(cz_min, z_star);
                                                cz_max = fmaxf(cz_max, z_star);
                                            }
                                        }
                                        const float th_lo = acosf(fmaxf(fminf(cz_max, 1.0f), -1.0f));
                                        const float th_hi = acosf(fmaxf(fminf(cz_min, 1.0f), -1.0f));
                                        global_th_min = fminf(global_th_min, th_lo);

                                        // Exact [cos(phi)] and [sin(phi)] intervals on XY projection of arc a -> b.
                                        const float ra = hypotf(a.x, a.y);
                                        const float rb = hypotf(b.x, b.y);
                                        const float cross_xy = a.x * b.y - a.y * b.x;
                                        const float dot_xy = a.x * b.x + a.y * b.y;
                                        float cx_lo = -1.0f, cx_hi = 1.0f, sy_lo = -1.0f, sy_hi = 1.0f;
                                        if (ra > 1e-6f && rb > 1e-6f &&
                                            !(fabsf(cross_xy) <= 1e-6f * ra * rb && dot_xy <= 0.0f)) {
                                            const float cxa = a.x / ra, cxb = b.x / rb;
                                            const float sya = a.y / ra, syb = b.y / rb;
                                            cx_lo = fminf(cxa, cxb);
                                            cx_hi = fmaxf(cxa, cxb);
                                            sy_lo = fminf(sya, syb);
                                            sy_hi = fmaxf(sya, syb);
                                            if ((a.y < 0.0f) != (b.y < 0.0f)) {
                                                const float ty = a.y / (a.y - b.y);
                                                const float xc = a.x + ty * (b.x - a.x);
                                                if (xc >= 0.0f)
                                                    cx_hi = 1.0f;
                                                else
                                                    cx_lo = -1.0f;
                                            }
                                            if ((a.x < 0.0f) != (b.x < 0.0f)) {
                                                const float tx = a.x / (a.x - b.x);
                                                const float yc = a.y + tx * (b.y - a.y);
                                                if (yc >= 0.0f)
                                                    sy_hi = 1.0f;
                                                else
                                                    sy_lo = -1.0f;
                                            }
                                        }

                                        // Interval-arithmetic fisheye projection bounds over [th_lo_e, th_hi_e].
                                        const float th_lo_e = fminf(th_lo, th_cap);
                                        const float th_hi_e = fminf(th_hi, th_cap);
                                        const float r_lo = fmaxf(eval_radial_fisheye(th_lo_e), 0.0f);
                                        const float r_hi = fmaxf(eval_radial_fisheye(th_hi_e), r_lo);
                                        if (!isfinite(r_lo) || !isfinite(r_hi)) {
                                            bounds_valid = false;
                                            break;
                                        }
                                        const float t_hi = th_hi_e * th_hi_e;
                                        const float err_x =
                                            (fabsf(kd[4]) + 3.0f * fabsf(kd[5]) + fabsf(kd[6])) * t_hi +
                                            fabsf(kd[7]) * t_hi * t_hi;
                                        const float err_y =
                                            (3.0f * fabsf(kd[4]) + fabsf(kd[5]) + fabsf(kd[8])) * t_hi +
                                            fabsf(kd[9]) * t_hi * t_hi;
                                        const float dx_lo = (cx_lo < 0.0f ? r_hi : r_lo) * cx_lo - err_x;
                                        const float dx_hi = (cx_hi > 0.0f ? r_hi : r_lo) * cx_hi + err_x;
                                        const float dy_lo = (sy_lo < 0.0f ? r_hi : r_lo) * sy_lo - err_y;
                                        const float dy_hi = (sy_hi > 0.0f ? r_hi : r_lo) * sy_hi + err_y;

                                        if (!circ_contains_neg_z) {
                                            cmin_x = fminf(cmin_x, cx + fx * dx_lo);
                                            cmax_x = fmaxf(cmax_x, cx + fx * dx_hi);
                                            cmin_y = fminf(cmin_y, cy + fy * dy_lo);
                                            cmax_y = fmaxf(cmax_y, cy + fy * dy_hi);
                                        } else if (th_lo < domain_lim) {
                                            if (!(dx_hi < s_min_x || dx_lo > s_max_x ||
                                                  dy_hi < s_min_y || dy_lo > s_max_y)) {
                                                any_edge_hits_sensor = true;
                                            }
                                        }
                                    }

                                    if (bounds_valid) {
                                        if (global_th_min >= domain_lim) {
                                            // Entire oriented ellipsoid lies outside the valid fisheye lens domain.
                                            active = false;
                                        } else if (circ_contains_neg_z) {
                                            // Cone encircles -Z: by Jordan curve separation around (0,0) (outside
                                            // the cone since +Z is excluded), if every valid boundary edge stays
                                            // strictly outside the full padded sensor, the entire sensor lies in
                                            // the disjoint interior hole and receives zero physical coverage.
                                            if (!circ_contains_pos_z && has_sensor_box &&
                                                s_min_x <= 0.0f && s_max_x >= 0.0f &&
                                                s_min_y <= 0.0f && s_max_y >= 0.0f &&
                                                !any_edge_hits_sensor) {
                                                active = false;
                                            }
                                        } else {
                                            if (circ_contains_pos_z) {
                                                cmin_x = fminf(cmin_x, cx);
                                                cmax_x = fmaxf(cmax_x, cx);
                                                cmin_y = fminf(cmin_y, cy);
                                                cmax_y = fmaxf(cmax_y, cy);
                                            }
                                            if (cmin_x <= cmax_x && cmin_y <= cmax_y) {
                                                const float2 cone_mid = make_float2(
                                                    0.5f * (cmin_x + cmax_x), 0.5f * (cmin_y + cmax_y));
                                                const float cone_ext_x = 0.5f * (cmax_x - cmin_x) + pad;
                                                const float cone_ext_y = 0.5f * (cmax_y - cmin_y) + pad;
                                                const uint4 cone_bounds = compute_screen_tile_bounds<true>(
                                                    cone_mid, cone_ext_x, cone_ext_y,
                                                    min(grid_width, 65535u), min(grid_height, 65535u));
                                                screen_bounds.x = max(screen_bounds.x, cone_bounds.x);
                                                screen_bounds.y = min(screen_bounds.y, cone_bounds.y);
                                                screen_bounds.z = max(screen_bounds.z, cone_bounds.z);
                                                screen_bounds.w = min(screen_bounds.w, cone_bounds.w);
                                                if (screen_bounds.x >= screen_bounds.y ||
                                                    screen_bounds.z >= screen_bounds.w) {
                                                    active = false;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            screen_bounds = compute_screen_tile_bounds(
                                mean2d, extent_x, extent_y, grid_width, grid_height);
                        }
                        const uint n_touched_tiles_max =
                            (screen_bounds.y - screen_bounds.x) * (screen_bounds.w - screen_bounds.z);
                        if (n_touched_tiles_max == 0u) {
                            active = false;
                        }

                        if (__ballot_sync(0xffffffffu, active) != 0u) {
                            // Lanes with at least 32 rows to scan share them across the warp.
                            const uint n_scan = active ? min(screen_bounds.y - screen_bounds.x,
                                                             screen_bounds.w - screen_bounds.z)
                                                       : 0u;
                            const bool long_scan = n_scan >= 32u;
                            const uint max_scan = lfs::core::warp_ops::warp_reduce_max(n_scan);
                            n_touched_tiles = compute_exact_n_touched_tiles<NATIVE>(
                                mean2d, conic, screen_bounds, power_threshold, active && !long_scan, lens.tiles...);
                            if (max_scan >= 32u) {
                                const uint n_long_tiles = compute_exact_n_touched_tiles_coop_warp<NATIVE>(
                                    mean2d, conic, screen_bounds, power_threshold, active && long_scan, lens.tiles...);
                                if (long_scan)
                                    n_touched_tiles = n_long_tiles;
                            }
                            if (n_touched_tiles == 0u) {
                                active = false;
                            }
                            if (active) {
                                extent_x_full = power_threshold_factor * sqrtf(cov2d.x);
                                extent_y_full = power_threshold_factor * sqrtf(cov2d.z);
                                if (primitive_depth_planes != nullptr) {
                                    depth_plane = make_float3(inv_depth, 0.0f, 0.0f);
                                    if constexpr (HAS_AUX) {
                                        if constexpr (NATIVE) {
                                            if constexpr ((NativeLensArg::kSurface && ...)) {
                                                native::SurfacePlane plane;
                                                if (surface_depth && native::surface_plane(lens..., projection, mean3d - camera_center, rotation, variance, w2c_r1, w2c_r2, w2c_r3, cov2d, make_float4(conic, output_opacity), kernel_size, plane))
                                                    depth_plane = make_float3(inv_depth, plane.slope.x, plane.slope.y);
                                            }
                                        } else if (surface_depth) {
                                            const float3 d_world = mean3d - camera_center;
                                            const float3 d_local = make_float3(
                                                rotation.m11 * d_world.x + rotation.m21 * d_world.y + rotation.m31 * d_world.z,
                                                rotation.m12 * d_world.x + rotation.m22 * d_world.y + rotation.m32 * d_world.z,
                                                rotation.m13 * d_world.x + rotation.m23 * d_world.y + rotation.m33 * d_world.z);
                                            const float3 inv_var = make_float3(
                                                1.0f / fmaxf(variance.x, 1e-12f),
                                                1.0f / fmaxf(variance.y, 1e-12f),
                                                1.0f / fmaxf(variance.z, 1e-12f));
                                            const float3 m_local = make_float3(
                                                inv_var.x * d_local.x,
                                                inv_var.y * d_local.y,
                                                inv_var.z * d_local.z);
                                            const float kappa = dot(d_local, m_local);
                                            if (isfinite(kappa) && kappa > 1e-20f) {
                                                const float inv_kappa = 1.0f / kappa;
                                                const float3 q = make_float3(
                                                    (rotation.m11 * m_local.x + rotation.m12 * m_local.y + rotation.m13 * m_local.z) * inv_kappa,
                                                    (rotation.m21 * m_local.x + rotation.m22 * m_local.y + rotation.m23 * m_local.z) * inv_kappa,
                                                    (rotation.m31 * m_local.x + rotation.m32 * m_local.y + rotation.m33 * m_local.z) * inv_kappa);
                                                const float2 a_raw = make_float2(
                                                    (w2c_r1.x * q.x + w2c_r1.y * q.y + w2c_r1.z * q.z) / fx,
                                                    (w2c_r2.x * q.x + w2c_r2.y * q.y + w2c_r2.z * q.z) / fy);
                                                const float2 a_sh = make_float2(
                                                    a_raw.x - kernel_size * (conic.x * a_raw.x + conic.y * a_raw.y),
                                                    a_raw.y - kernel_size * (conic.y * a_raw.x + conic.z * a_raw.y));
                                                const float quad = cov2d.x * a_sh.x * a_sh.x +
                                                                   2.0f * cov2d.y * a_sh.x * a_sh.y +
                                                                   cov2d.z * a_sh.y * a_sh.y;
                                                const float rho = power_threshold_factor * depth * sqrtf(fmaxf(quad, 0.0f));
                                                const float lim = (isfinite(rho) && rho > 0.5f) ? (0.5f / rho) : 1.0f;
                                                const float2 a_lim = make_float2(lim * a_sh.x, lim * a_sh.y);
                                                if (isfinite(a_lim.x) && isfinite(a_lim.y)) {
                                                    depth_plane = make_float3(inv_depth, a_lim.x, a_lim.y);
                                                }
                                            }
                                        }
                                    }
                                }
                                if (max_screen_share != nullptr) {
                                    const float3 campos = camera_center;
                                    if constexpr (HAS_AUX) {
                                        screen_share_val = lfs::training::gaussian_screen_share(
                                            mean3d.x, mean3d.y, mean3d.z,
                                            campos.x, campos.y, campos.z,
                                            raw_scale.x, raw_scale.y, raw_scale.z,
                                            raw_opacity);
                                    } else {
                                        const float3 rs_share = raw_scales[primitive_idx];
                                        const float ro_share = raw_opacities[primitive_idx];
                                        screen_share_val = lfs::training::gaussian_screen_share(
                                            mean3d.x, mean3d.y, mean3d.z,
                                            campos.x, campos.y, campos.z,
                                            rs_share.x, rs_share.y, rs_share.z,
                                            ro_share);
                                    }
                                }
                                if constexpr (HAS_AUX) {
                                    if (primitive_normals != nullptr) {
                                        const float3 axis = (variance.x <= variance.y && variance.x <= variance.z)
                                                                ? make_float3(rotation.m11, rotation.m21, rotation.m31)
                                                            : (variance.y <= variance.z)
                                                                ? make_float3(rotation.m12, rotation.m22, rotation.m32)
                                                                : make_float3(rotation.m13, rotation.m23, rotation.m33);
                                        const float3 view_dir = mean3d - camera_center;
                                        const float3 normal_world = dot(axis, view_dir) > 0.0f
                                                                        ? make_float3(-axis.x, -axis.y, -axis.z)
                                                                        : axis;
                                        cam_normal = make_float3(
                                            w2c_r1.x * normal_world.x + w2c_r1.y * normal_world.y + w2c_r1.z * normal_world.z,
                                            w2c_r2.x * normal_world.x + w2c_r2.y * normal_world.y + w2c_r2.z * normal_world.z,
                                            w2c_r3.x * normal_world.x + w2c_r3.y * normal_world.y + w2c_r3.z * normal_world.z);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        const bool visible = active;
        const unsigned vis_ballot = __ballot_sync(0xffffffffu, visible);
        const uint lane_vis_excl = __popc(vis_ballot & ((1u << lane) - 1u));
        const uint warp_vis_total = __popc(vis_ballot);

        std::uint64_t warp_inst = visible ? static_cast<std::uint64_t>(n_touched_tiles) : 0ull;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            warp_inst += __shfl_down_sync(0xffffffffu, warp_inst, offset);
        }

        __shared__ uint s_warp_vis[8];
        __shared__ uint s_warp_vis_off[8];
        __shared__ std::uint64_t s_warp_inst[8];
        __shared__ uint s_prefix_vis;

        if (lane == 0u) {
            s_warp_vis[warp] = warp_vis_total;
            s_warp_inst[warp] = warp_inst;
        }
        __syncthreads();

        if (warp == 0u) {
            uint block_vis = 0u;
            if (lane == 0u) {
                std::uint64_t block_inst = 0ull;
#pragma unroll
                for (uint w = 0u; w < 8u; ++w) {
                    s_warp_vis_off[w] = block_vis;
                    block_vis += s_warp_vis[w];
                    block_inst += s_warp_inst[w];
                }
                if (block_vis > 0u) {
                    if (active_block_flag != nullptr)
                        active_block_flag[bid] = 1u;
                    if (active_block_ids != nullptr)
                        active_block_ids[atomicAdd(&scan_header->n_active_blocks, 1u)] = bid;
                    if (block_inst > 0ull) {
                        atomicAdd(reinterpret_cast<unsigned long long*>(&scan_header->n_instances),
                                  static_cast<unsigned long long>(block_inst));
                    }
                }
                store_release_u64(&scan_tiles[bid],
                                  ((bid == 0u ? 2ull : 1ull) << 62) | static_cast<std::uint64_t>(block_vis));
            }
            block_vis = __shfl_sync(0xffffffffu, block_vis, 0);
            uint excl_vis = 0u;
            if (bid != 0u) {
                // Warp-parallel decoupled lookback: each probe inspects 32 predecessors
                // and stops at the nearest inclusive prefix (deterministic integer sum).
                int look_base = static_cast<int>(bid) - 1;
                while (true) {
                    const int look = look_base - static_cast<int>(lane);
                    std::uint64_t word = 2ull << 62;
                    if (look >= 0) {
                        do {
                            word = load_acquire_u64(&scan_tiles[look]);
                        } while ((word >> 62) == 0ull);
                    }
                    const unsigned inc_mask = __ballot_sync(0xffffffffu, (word >> 62) == 2ull);
                    const int first_inc = (inc_mask != 0u) ? (__ffs(inc_mask) - 1) : 32;
                    uint add = (static_cast<int>(lane) <= first_inc) ? static_cast<uint>(word & 0xffffffffull) : 0u;
#pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1)
                        add += __shfl_xor_sync(0xffffffffu, add, offset);
                    excl_vis += add;
                    if (inc_mask != 0u)
                        break;
                    look_base -= 32;
                }
                if (lane == 0u)
                    store_release_u64(&scan_tiles[bid], (2ull << 62) | static_cast<std::uint64_t>(excl_vis + block_vis));
            }
            if (lane == 0u) {
                s_prefix_vis = excl_vis;
                if (bid == n_blocks - 1u) {
                    scan_header->n_visible = excl_vis + block_vis;
                }
            }
        }
        __syncthreads();

        if (!in_range)
            return;

        const uint work_idx = s_prefix_vis + s_warp_vis_off[warp] + lane_vis_excl;
        primitive_work_indices[primitive_idx] = visible ? work_idx : 0xffffffffu;
        if (!visible)
            return;

        if (max_screen_share != nullptr) {
            lfs::training::atomic_max_float(max_screen_share + primitive_idx, screen_share_val);
        }
        if (work_idx >= visible_cap)
            return;

        if constexpr (ROLLING)
            ((lens.frame.samples[work_idx] = make_float4(camera_center, rs.u)), ...);
        visible_indices[work_idx] = primitive_idx;
        primitive_n_touched_tiles[work_idx] = n_touched_tiles;
        primitive_screen_bounds[work_idx] = make_ushort4(
            static_cast<ushort>(screen_bounds.x),
            static_cast<ushort>(screen_bounds.y),
            static_cast<ushort>(screen_bounds.z),
            static_cast<ushort>(screen_bounds.w));

        const auto edge = [](float value) { return NATIVE ? native::clamp_box_edge(value) : value; };
        const int px_min = max(0, __float2int_rd(edge(mean2d.x - extent_x_full - 0.5f)));
        const int py_min = max(0, __float2int_rd(edge(mean2d.y - extent_y_full - 0.5f)));
        const int px_max = max(px_min, __float2int_ru(edge(mean2d.x + extent_x_full - 0.5f)) + 1);
        const int py_max = max(py_min, __float2int_ru(edge(mean2d.y + extent_y_full - 0.5f)) + 1);
        PackedMeanBBox packed{};
        packed.mean2d = mean2d;
        packed.pixel_bbox = make_ushort4(
            static_cast<ushort>(min(px_min, 65535)),
            static_cast<ushort>(min(px_max, 65535)),
            static_cast<ushort>(min(py_min, 65535)),
            static_cast<ushort>(min(py_max, 65535)));
        if constexpr (HAS_AUX) {
            const float3 sh_color = convert_sh_to_color_fast<ACTIVE_SH_BASES, SH_Q16>(
                sh_coefficients_0, sh_coefficients_rest,
                mean3d, camera_center,
                primitive_idx, sh_layout_slots,
                sh_value_bounds, sh_value_n_cells, sh_value_bits);
            projected_geometry[work_idx] = packed;
            projected_attrs[work_idx] = ProjectedAttrs{
                make_float4(conic, output_opacity),
                make_float4(sh_color, depth)};
            // Split views of one photograph share its centre, so squared distance to it orders their common
            // Gaussians identically under every face rotation, as it orders rays through a fisheye that reach
            // behind the image plane. depth stays camera Z for perspective projection, the ray distance for a fisheye.
            const float3 sort_delta = mean3d - camera_center;
            primitive_depth_keys[work_idx] = depth_sort_key(radial_sort ? dot(sort_delta, sort_delta) : depth);
            if (primitive_depth_planes != nullptr) {
                primitive_depth_planes[work_idx] = depth_plane;
            }
            if (primitive_normals != nullptr) {
                primitive_normals[work_idx] = cam_normal;
            }
        } else {
            // Flush geometry/bounds/plane/key stores before SH evaluation so their live ranges
            // end before convert_sh_to_color_fast consumes registers.
            if (primitive_depth_planes != nullptr) {
                primitive_depth_planes[work_idx] = depth_plane;
            }
            const float3 sort_delta = mean3d - camera_center;
            primitive_depth_keys[work_idx] = depth_sort_key(radial_sort ? dot(sort_delta, sort_delta) : depth);
            projected_geometry[work_idx] = packed;
            const float3 sh_color = convert_sh_to_color_fast<ACTIVE_SH_BASES, SH_Q16>(
                sh_coefficients_0, sh_coefficients_rest,
                mean3d, camera_center,
                primitive_idx, sh_layout_slots,
                sh_value_bounds, sh_value_n_cells, sh_value_bits);
            projected_attrs[work_idx] = ProjectedAttrs{
                make_float4(conic, output_opacity),
                make_float4(sh_color, depth)};
        }
    }

    template <bool NATIVE, typename Key>
    __device__ __forceinline__ void emit_ellipse_tile_span(
        const uint2 span,
        const uint scan_index,
        const bool along_x,
        const uint grid_width,
        const uint depth_key,
        const uint primitive_idx,
        uint& write_at,
        const uint write_end,
        Key* __restrict__ instance_keys,
        uint* __restrict__ instance_primitive_indices, NativeLensTiles tiles) {
        for (uint t = span.x; t < span.y && write_at < write_end; t++) {
            if constexpr (NATIVE) {
                if (!tiles.active(along_x, scan_index, t))
                    continue;
            }
            const uint tile_key = along_x ? (scan_index * grid_width + t) : (t * grid_width + scan_index);
            instance_keys[write_at] = make_instance_key<Key>(tile_key, depth_key);
            instance_primitive_indices[write_at] = primitive_idx;
            write_at++;
        }
    }

    // Long-tail primitives: 32 lanes cooperate over rows of one source lane
    // at a time. Isolated so the serial emit path does not inherit its
    // register footprint; force-inlined under -rdc=true for launch-bound portability.
    template <bool NATIVE, typename Key>
#if defined(__CUDACC_RDC__)
    __device__ __forceinline__ void create_instances_coop_warp(
#else
    __device__ __noinline__ void create_instances_coop_warp(
#endif
        const bool active,
        const uint n_scan,
        const uint scan0,
        const uint cross0,
        const uint cross1,
        const uint write_offset_end,
        const uint current_write_offset,
        const uint primitive_idx,
        const uint depth_key,
        const bool scan_along_x,
        const float2 mean2d_shifted,
        const float3 conic,
        const float radius_sq,
        const uint grid_width,
        const uint4 diagnostic_bounds,
        Key* __restrict__ instance_keys,
        uint* __restrict__ instance_primitive_indices,
        FastGSForwardStatus* __restrict__ status, NativeLensTiles tiles) {
        const uint lane = threadIdx.x & 31u;
        unsigned src_mask = __ballot_sync(0xffffffffu, active && n_scan != 0u);
        while (src_mask != 0u) {
            const int src = __ffs(src_mask) - 1;
            src_mask &= src_mask - 1u;
            const uint src_n_scan = __shfl_sync(0xffffffffu, n_scan, src);
            const uint src_scan0 = __shfl_sync(0xffffffffu, scan0, src);
            const uint src_cross0 = __shfl_sync(0xffffffffu, cross0, src);
            const uint src_cross1 = __shfl_sync(0xffffffffu, cross1, src);
            const uint src_write_end = __shfl_sync(0xffffffffu, write_offset_end, src);
            const uint src_write = __shfl_sync(0xffffffffu, current_write_offset, src);
            const uint src_prim = __shfl_sync(0xffffffffu, primitive_idx, src);
            const uint src_dkey = __shfl_sync(0xffffffffu, depth_key, src);
            const bool src_along_x = __shfl_sync(0xffffffffu, static_cast<unsigned>(scan_along_x), src) != 0u;
            const float2 src_mean = make_float2(
                __shfl_sync(0xffffffffu, mean2d_shifted.x, src),
                __shfl_sync(0xffffffffu, mean2d_shifted.y, src));
            const float3 src_conic = make_float3(
                __shfl_sync(0xffffffffu, conic.x, src),
                __shfl_sync(0xffffffffu, conic.y, src),
                __shfl_sync(0xffffffffu, conic.z, src));
            const float src_radius_sq = __shfl_sync(0xffffffffu, radius_sq, src);

            uint emitted_unclamped = 0u;
            for (uint row0 = 0; row0 < src_n_scan; row0 += 32u) {
                const uint row = row0 + lane;
                uint2 span = make_uint2(0, 0);
                uint cnt = 0u;
                const uint scan_index = src_scan0 + row;
                if (row < src_n_scan) {
                    span = ellipse_touched_tile_span(
                        src_conic, src_radius_sq, src_mean, src_along_x, scan_index, src_cross0, src_cross1);
                    cnt = supported_span_count<NATIVE>(span, src_along_x, scan_index, tiles);
                }
                const uint excl = warp_exclusive_scan_uint(cnt);
                uint write_at = src_write + emitted_unclamped + excl;
                if (row < src_n_scan) {
                    emit_ellipse_tile_span<NATIVE>(
                        span, scan_index, src_along_x, grid_width, src_dkey, src_prim,
                        write_at, src_write_end, instance_keys, instance_primitive_indices, tiles);
                }
                emitted_unclamped += lfs::core::warp_ops::warp_reduce_sum(cnt);
            }

            if (lane == static_cast<uint>(src)) {
                const uint actual = src_write + emitted_unclamped > src_write_end
                                        ? src_write_end
                                        : src_write + emitted_unclamped;
                if (actual != src_write_end) {
                    if constexpr (NATIVE) {
                        for (uint slot = actual; slot < src_write_end; ++slot) {
                            instance_keys[slot] = make_instance_key<Key>(~0u, src_dkey);
                            instance_primitive_indices[slot] = src_prim;
                        }
                    }
                    report_forward_status(
                        status,
                        kFastGSForwardStatusInstanceWriteMismatch,
                        src_prim,
                        0,
                        actual,
                        diagnostic_bounds,
                        src_write_end,
                        actual);
                }
            }
        }
    }

    // based on https://github.com/r4dl/StopThePop-Rasterization/blob/d8cad09919ff49b11be3d693d1e71fa792f559bb/cuda_rasterizer/stopthepop/stopthepop_common.cuh#L325
    template <typename Key, bool DepthOrdered, bool NATIVE, bool EMIT_WORK_IDX>
    __device__ __forceinline__ void create_instances(
        const uint* __restrict__ primitive_n_touched_tiles,
        const uint* __restrict__ primitive_offsets,
        const uint* __restrict__ primitive_depth_keys,
        const ushort4* __restrict__ primitive_screen_bounds,
        const PackedMeanBBox* __restrict__ projected_geometry,
        const ProjectedAttrs* __restrict__ projected_attrs,
        const uint* __restrict__ visible_primitive_indices,
        const uint* __restrict__ depth_work_order,
        Key* __restrict__ instance_keys,
        uint* __restrict__ instance_primitive_indices,
        FastGSForwardStatus* __restrict__ status,
        const uint grid_width,
        const uint n_visible,
        const uint max_instances, NativeLensTiles tiles) {
        uint idx = cg::this_grid().thread_rank();

        bool active = idx < n_visible;
        if (!active) {
            active = false;
            idx = n_visible - 1;
        }

        const uint work_idx = DepthOrdered ? depth_work_order[idx] : idx;
        const uint emitted_idx = EMIT_WORK_IDX ? work_idx : (active ? visible_primitive_indices[work_idx] : 0u);
        const uint n_touched_tiles = active ? primitive_n_touched_tiles[work_idx] : 0u;
        active = active && n_touched_tiles > 0u;

        if (__ballot_sync(0xffffffffu, active) == 0u)
            return;

        const ushort4 screen_bounds = active ? primitive_screen_bounds[work_idx] : make_ushort4(0, 0, 0, 0);
        const uint4 diagnostic_bounds = make_uint4(screen_bounds.x, screen_bounds.y, screen_bounds.z, screen_bounds.w);
        // Tile-only keys (depth-ordered path) never read the depth key.
        constexpr bool kPackedKey = sizeof(Key) == sizeof(InstanceKey);
        const uint depth_key = (kPackedKey && active) ? primitive_depth_keys[work_idx] : 0u;
        const uint write_offset_end_raw = active ? primitive_offsets[idx] : 0u;
        // clamp to sort-buffer capacity; flag overflow for host re-run.
        if (active && write_offset_end_raw > max_instances) {
            report_forward_status(
                status,
                kFastGSForwardStatusSortCapacityOverflow,
                emitted_idx,
                0,
                write_offset_end_raw,
                diagnostic_bounds,
                max_instances,
                write_offset_end_raw);
        }
        const uint write_offset_end =
            write_offset_end_raw > max_instances ? max_instances : write_offset_end_raw;

        uint current_write_offset = idx == 0 ? 0u : primitive_offsets[idx - 1];
        if (current_write_offset > max_instances) {
            current_write_offset = max_instances;
        }

        const uint screen_bounds_width = static_cast<uint>(screen_bounds.y - screen_bounds.x);
        const uint screen_bounds_height = static_cast<uint>(screen_bounds.w - screen_bounds.z);
        const bool scan_along_x = screen_bounds_height <= screen_bounds_width;
        const uint scan0 = scan_along_x ? static_cast<uint>(screen_bounds.z) : static_cast<uint>(screen_bounds.x);
        const uint scan1 = scan_along_x ? static_cast<uint>(screen_bounds.w) : static_cast<uint>(screen_bounds.y);
        const uint cross0 = scan_along_x ? static_cast<uint>(screen_bounds.x) : static_cast<uint>(screen_bounds.z);
        const uint cross1 = scan_along_x ? static_cast<uint>(screen_bounds.y) : static_cast<uint>(screen_bounds.w);
        const uint n_scan = active && scan1 >= scan0 ? scan1 - scan0 : 0u;
        const uint box_area = screen_bounds_width * screen_bounds_height;
        const bool full_box = active && (n_touched_tiles == box_area) && (n_scan < 32u);

        // Fast path: when every active lane's ellipse covers its entire tile bounding box,
        // emit the box directly without loading projected attributes or running logf/sqrtf.
        // A full count also proves that every tile of the box is active, so the full-box
        // emits skip the support bitset.
        if (__ballot_sync(0xffffffffu, active && !full_box) == 0u) {
            if (active) {
                for (uint scan_index = scan0; scan_index < scan1 && current_write_offset < write_offset_end; scan_index++) {
                    emit_ellipse_tile_span<false>(
                        make_uint2(cross0, cross1), scan_index, scan_along_x, grid_width, depth_key, emitted_idx,
                        current_write_offset, write_offset_end, instance_keys, instance_primitive_indices, NativeLensTiles{});
                }
                if (current_write_offset != write_offset_end) {
                    if constexpr (NATIVE) {
                        for (uint slot = current_write_offset; slot < write_offset_end; ++slot) {
                            instance_keys[slot] = make_instance_key<Key>(~0u, depth_key);
                            instance_primitive_indices[slot] = emitted_idx;
                        }
                    }
                    report_forward_status(
                        status,
                        kFastGSForwardStatusInstanceWriteMismatch,
                        emitted_idx,
                        0,
                        current_write_offset,
                        diagnostic_bounds,
                        write_offset_end,
                        current_write_offset);
                }
            }
            return;
        }

        const bool load_ellipse = active && !full_box;
        float2 mean2d_shifted = make_float2(0.0f, 0.0f);
        float4 conic_opacity_loaded = make_float4(0.0f, 0.0f, 0.0f, config::min_alpha_threshold);
        if (load_ellipse) {
            mean2d_shifted = projected_geometry[work_idx].mean2d - 0.5f;
            conic_opacity_loaded = projected_attrs[work_idx].conic_opacity;
        }
        const float3 conic = make_float3(conic_opacity_loaded);
        const float power_threshold_precomputed = load_ellipse ? logf(conic_opacity_loaded.w * config::min_alpha_threshold_rcp) : 0.0f;
        const float radius_sq = 2.0f * power_threshold_precomputed;

        const bool long_scan = load_ellipse && (n_scan >= 32u);
        const uint max_scan = lfs::core::warp_ops::warp_reduce_max(n_scan);

        if (active && !long_scan) {
            if (full_box) {
                for (uint scan_index = scan0; scan_index < scan1 && current_write_offset < write_offset_end; scan_index++) {
                    emit_ellipse_tile_span<false>(
                        make_uint2(cross0, cross1), scan_index, scan_along_x, grid_width, depth_key, emitted_idx,
                        current_write_offset, write_offset_end, instance_keys, instance_primitive_indices, NativeLensTiles{});
                }
            } else {
                for (uint scan_index = scan0; scan_index < scan1 && current_write_offset < write_offset_end; scan_index++) {
                    const uint2 span = ellipse_touched_tile_span(
                        conic, radius_sq, mean2d_shifted, scan_along_x, scan_index, cross0, cross1);
                    emit_ellipse_tile_span<NATIVE>(
                        span, scan_index, scan_along_x, grid_width, depth_key, emitted_idx,
                        current_write_offset, write_offset_end, instance_keys, instance_primitive_indices, tiles);
                }
            }
            if (current_write_offset != write_offset_end) {
                if constexpr (NATIVE) {
                    for (uint slot = current_write_offset; slot < write_offset_end; ++slot) {
                        instance_keys[slot] = make_instance_key<Key>(~0u, depth_key);
                        instance_primitive_indices[slot] = emitted_idx;
                    }
                }
                report_forward_status(
                    status,
                    kFastGSForwardStatusInstanceWriteMismatch,
                    emitted_idx,
                    0,
                    current_write_offset,
                    diagnostic_bounds,
                    write_offset_end,
                    current_write_offset);
            }
        }
        if (max_scan >= 32u) {
            create_instances_coop_warp<NATIVE>(
                long_scan, long_scan ? n_scan : 0u, scan0, cross0, cross1, write_offset_end, current_write_offset,
                emitted_idx, depth_key, scan_along_x, mean2d_shifted, conic, radius_sq,
                grid_width, diagnostic_bounds, instance_keys, instance_primitive_indices, status, tiles);
        }
    }

    template <typename Key, bool DepthOrdered, bool EmitWorkIdx>
    __global__ void create_instances_cu(
        const uint* __restrict__ primitive_n_touched_tiles,
        const uint* __restrict__ primitive_offsets,
        const uint* __restrict__ primitive_depth_keys,
        const ushort4* __restrict__ primitive_screen_bounds,
        const PackedMeanBBox* __restrict__ projected_geometry,
        const ProjectedAttrs* __restrict__ projected_attrs,
        const uint* __restrict__ visible_primitive_indices,
        const uint* __restrict__ depth_work_order,
        Key* __restrict__ instance_keys,
        uint* __restrict__ instance_primitive_indices,
        FastGSForwardStatus* __restrict__ status,
        const uint grid_width,
        const uint n_visible,
        const uint max_instances) {
        create_instances<Key, DepthOrdered, false, EmitWorkIdx>(
            primitive_n_touched_tiles, primitive_offsets, primitive_depth_keys, primitive_screen_bounds,
            projected_geometry, projected_attrs,
            visible_primitive_indices, depth_work_order, instance_keys, instance_primitive_indices, status, grid_width,
            n_visible, max_instances, {});
    }

    template <typename Key, bool DepthOrdered, bool EmitWorkIdx>
    __global__ void create_instances_cu(
        const uint* __restrict__ primitive_n_touched_tiles,
        const uint* __restrict__ primitive_offsets,
        const uint* __restrict__ primitive_depth_keys,
        const ushort4* __restrict__ primitive_screen_bounds,
        const PackedMeanBBox* __restrict__ projected_geometry,
        const ProjectedAttrs* __restrict__ projected_attrs,
        const uint* __restrict__ visible_primitive_indices,
        const uint* __restrict__ depth_work_order,
        Key* __restrict__ instance_keys,
        uint* __restrict__ instance_primitive_indices,
        FastGSForwardStatus* __restrict__ status,
        const uint grid_width,
        const uint n_visible,
        const uint max_instances, NativeLensTiles tiles) {
        create_instances<Key, DepthOrdered, true, EmitWorkIdx>(
            primitive_n_touched_tiles, primitive_offsets, primitive_depth_keys, primitive_screen_bounds,
            projected_geometry, projected_attrs,
            visible_primitive_indices, depth_work_order, instance_keys, instance_primitive_indices, status, grid_width,
            n_visible, max_instances, tiles);
    }

    // Per-pixel background: CHW image if given, else solid color, else black.
    __device__ __forceinline__ float3 load_pixel_background(
        const float* bg_image,
        const float* bg_color,
        const int pixel_idx,
        const int n_pixels) {
        if (bg_image != nullptr)
            return make_float3(bg_image[pixel_idx], bg_image[pixel_idx + n_pixels], bg_image[pixel_idx + 2 * n_pixels]);
        if (bg_color != nullptr)
            return make_float3(bg_color[0], bg_color[1], bg_color[2]);
        return make_float3(0.0f, 0.0f, 0.0f);
    }

    // Front-to-back blend. Eight warps own one 8x4 sub-tile each (1 pixel/thread),
    // staging up to 256 splats per batch with per-chunk warp coverage masks (no SMEM
    // atomics) and ballot compaction.
    //
    // warp_cull_mode: 0 = enabled (production), 1 = disabled (mask all-1s, reference),
    //                 2 = deliberately incorrect empty mask for negative coverage.
    // blend_batch_size_runtime: multiple of 32 in [32, block_size_blend_forward]; 0 -> config default.
    template <bool kRenderNormal, bool kRenderDepth>
    __global__ void __launch_bounds__(config::block_size_blend_forward, (kRenderNormal || kRenderDepth) ? 3 : 5) blend_cu(
        uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ tile_order,
        uint* __restrict__ instance_primitive_indices,
        unsigned char* __restrict__ contributor_masks,
        uint* __restrict__ contributor_positions,
        const uint* __restrict__ primitive_work_indices,
        const PackedMeanBBox* __restrict__ projected_geometry,
        const ProjectedAttrs* __restrict__ projected_attrs,
        const float3* __restrict__ primitive_depth_planes,
        const float3* __restrict__ primitive_normals,
        float* __restrict__ image,
        float* __restrict__ alpha_map,
        float* __restrict__ depth_map,
        float* __restrict__ normal_map,
        uint* __restrict__ tile_n_contributions,
        float* __restrict__ tile_final_transmittance,
        const float* __restrict__ bg_color,
        const float* __restrict__ bg_image,
        const uint width,
        const uint height,
        const uint grid_width,
        const int warp_cull_mode,
        const int blend_batch_size_runtime) {
        auto block = cg::this_thread_block();
        static_assert(config::tile_width == 16 && config::tile_height == 16, "sub-tile layout assumes 16x16 tiles");
        static_assert(config::block_size_blend_forward == 256, "eight warps, one 8x4 sub-tile each");
        static_assert(config::warp_subtile_width == 8 && config::warp_subtile_height == 4,
                      "coverage bits address 8x4 regions");

        const uint thread_rank = block.thread_rank();
        const uint lane = thread_rank & 31u;
        const uint warp = thread_rank >> 5;
        const uint tile_x = (warp & 1u) * 8u + (lane & 7u);
        const uint tile_y = (warp >> 1) * 4u + (lane >> 3);

        const uint tile_idx = (tile_order != nullptr) ? tile_order[blockIdx.x] : blockIdx.x;
        const uint tile_col = tile_idx % grid_width;
        const uint tile_row = tile_idx / grid_width;
        const uint origin_x = tile_col * static_cast<uint>(config::tile_width);
        const uint origin_y = tile_row * static_cast<uint>(config::tile_height);
        const uint pixel_x = origin_x + tile_x;
        const uint pixel_y = origin_y + tile_y;
        const float center_x = __uint2float_rn(pixel_x) + 0.5f;
        // Match the dual-row (mean2d.y - center_y0) - row_off rounding to preserve exact pixel values.
        const float center_y_pair = __uint2float_rn(pixel_y & ~1u) + 0.5f;
        const float dy_row_off = (pixel_y & 1u) ? 1.0f : 0.0f;

        const bool inside = pixel_x < width && pixel_y < height;
        float transmittance = signed_transmittance(1.0f, !inside);
        float3 color = make_float3(0.0f);
        float3 normal = make_float3(0.0f);
        float depth = 0.0f;
        uint contributions = 0u;

        const uint2 tile_range = tile_instance_ranges[tile_idx];
        const int n_points_total = static_cast<int>(tile_range.y - tile_range.x);
        int batch_size = blend_batch_size_runtime > 0 ? blend_batch_size_runtime : config::blend_batch_size;
        batch_size = max(32, min(batch_size, config::block_size_blend_forward)) & ~31;

        __shared__ uint collected_ids[config::block_size_blend_forward];
        __shared__ unsigned char collected_regions[config::block_size_blend_forward];
        __shared__ float2 collected_mean2d[config::block_size_blend_forward];
        __shared__ float4 collected_conic_opacity[config::block_size_blend_forward];
        __shared__ float3 collected_color[config::block_size_blend_forward];
        __shared__ float3 collected_depth_plane[kRenderDepth ? config::block_size_blend_forward : 1];
        __shared__ float3 collected_normal[kRenderNormal ? config::block_size_blend_forward : 1];
        __shared__ uint s_chunk_blended[8][8];
        uint kept_count = 0u;

        for (int n_points_remaining = n_points_total, batch_base = 0;
             n_points_remaining > 0;
             n_points_remaining -= batch_size, batch_base += batch_size) {
            if (static_cast<int>(thread_rank) < batch_size) {
                const int fetch_idx = static_cast<int>(tile_range.x) + batch_base + static_cast<int>(thread_rank);
                unsigned regions = 0u;
                if (fetch_idx < static_cast<int>(tile_range.y)) {
                    const uint primitive_idx = instance_primitive_indices[fetch_idx];
                    collected_ids[thread_rank] = primitive_idx;
                    const uint work_idx = primitive_work_indices[primitive_idx];
                    const PackedMeanBBox geom = projected_geometry[work_idx];
                    const ushort4 bb = geom.pixel_bbox;
#pragma unroll
                    for (uint band = 0u; band < 4u; ++band) {
                        const uint y0 = origin_y + band * 4u;
                        if (static_cast<uint>(bb.z) < y0 + 4u && static_cast<uint>(bb.w) > y0) {
                            if (static_cast<uint>(bb.x) < origin_x + 8u && static_cast<uint>(bb.y) > origin_x)
                                regions |= 1u << (2u * band);
                            if (static_cast<uint>(bb.x) < origin_x + 16u && static_cast<uint>(bb.y) > origin_x + 8u)
                                regions |= 2u << (2u * band);
                        }
                    }
                    if (regions != 0u || warp_cull_mode == 1) {
                        const ProjectedAttrs attrs = projected_attrs[work_idx];
                        collected_mean2d[thread_rank] = geom.mean2d;
                        collected_conic_opacity[thread_rank] =
                            make_float4(base2_conic(make_float3(attrs.conic_opacity)), attrs.conic_opacity.w);
                        collected_color[thread_rank] =
                            fminf(fmaxf(make_float3(attrs.color_depth), 0.0f), config::max_blend_color);
                        if constexpr (kRenderDepth)
                            collected_depth_plane[thread_rank] = primitive_depth_planes[work_idx];
                        if constexpr (kRenderNormal)
                            collected_normal[thread_rank] = primitive_normals[work_idx];
                    }
                }
                collected_regions[thread_rank] = static_cast<unsigned char>(regions);
            }
            block.sync();

            const int current_batch_size = min(batch_size, n_points_remaining);
            for (int chunk = 0, j_base = 0; j_base < current_batch_size; ++chunk, j_base += 32) {
                const int j_test = j_base + static_cast<int>(lane);
                const unsigned regions = j_test < current_batch_size ? collected_regions[j_test] : 0u;
                unsigned mine = __ballot_sync(0xffffffffu, (regions >> warp) & 1u);
                if (warp_cull_mode == 1) {
                    mine = 0xffffffffu >> (32 - min(32, current_batch_size - j_base));
                } else if (warp_cull_mode == 2) {
                    mine = 0u;
                }
                if (!__any_sync(0xffffffffu, !transmittance_complete(transmittance))) {
                    mine = 0u;
                }
                unsigned blended = 0u;
                while (mine) {
                    const int k = __ffs(mine) - 1;
                    mine &= mine - 1;
                    const int j = j_base + k;
                    if (!transmittance_complete(transmittance)) {
                        const float4 conic_opacity = collected_conic_opacity[j];
                        const float3 conic = make_float3(conic_opacity);
                        const float2 mean2d = collected_mean2d[j];
                        const AlphaColumn column = AlphaColumn::at(conic, conic_opacity.w, mean2d.x - center_x);
                        const float dy = (mean2d.y - center_y_pair) - dy_row_off;
                        const float unclamped = column.alpha(conic.z, dy);
                        if (alpha_accepted(unclamped)) {
                            const float alpha = clamped_alpha(unclamped);
                            const float magnitude = transmittance_magnitude(transmittance);
                            const float weight = magnitude * alpha;
                            color += weight * collected_color[j];
                            if constexpr (kRenderDepth) {
                                const float3 splat_plane = collected_depth_plane[j];
                                const float inv_z = splat_plane.x +
                                                    splat_plane.y * (center_x - mean2d.x) +
                                                    splat_plane.z * (-dy);
                                const float splat_depth = 1.0f / fmaxf(inv_z, 0.25f * splat_plane.x);
                                depth += weight * splat_depth;
                            }
                            if constexpr (kRenderNormal)
                                normal += weight * collected_normal[j];
                            const float after = magnitude * (1.0f - alpha);
                            const bool complete = after < config::transmittance_threshold;
                            transmittance = signed_transmittance(after, complete);
                            contributions = static_cast<uint>(batch_base + j + 1);
                            blended |= (1u << k);
                        }
                    }
                }
                __syncwarp();
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    blended |= __shfl_xor_sync(0xffffffffu, blended, offset);
                if (lane == 0u)
                    s_chunk_blended[chunk][warp] = blended;
            }

            // Single barrier serves both s_chunk_blended visibility and all-done early-exit check.
            const bool all_done =
                (__syncthreads_count(transmittance_complete(transmittance)) == config::block_size_blend_forward);
            const uint n_chunks = static_cast<uint>((current_batch_size + 31) >> 5);
            uint coverage = 0u;
            if (static_cast<int>(thread_rank) < current_batch_size) {
                const unsigned bit = 1u << lane;
#pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    if (s_chunk_blended[warp][r] & bit)
                        coverage |= 1u << r;
                }
            }
            const bool kept = coverage != 0u;
            const unsigned kept_mask = __ballot_sync(0xffffffffu, kept);
            const uint lane_rank = __popc(kept_mask & ((1u << lane) - 1u));

            // Compute per-chunk kept counts directly from s_chunk_blended without a second barrier.
            uint chunk_cnt = 0u;
            if (lane < n_chunks) {
                const uint any_blended =
                    s_chunk_blended[lane][0] | s_chunk_blended[lane][1] |
                    s_chunk_blended[lane][2] | s_chunk_blended[lane][3] |
                    s_chunk_blended[lane][4] | s_chunk_blended[lane][5] |
                    s_chunk_blended[lane][6] | s_chunk_blended[lane][7];
                chunk_cnt = __popc(any_blended);
            }
            uint warp_offset = 0u;
            uint total = 0u;
#pragma unroll
            for (uint w = 0u; w < 8u; ++w) {
                const uint c = __shfl_sync(0xffffffffu, chunk_cnt, w);
                if (w < warp)
                    warp_offset += c;
                total += c;
            }
            if (kept) {
                const uint destination = tile_range.x + kept_count + warp_offset + lane_rank;
                instance_primitive_indices[destination] = collected_ids[thread_rank];
                contributor_masks[destination] = static_cast<unsigned char>(coverage);
                contributor_positions[destination] = batch_base + thread_rank;
            }
            kept_count += total;
            if (all_done)
                break;
        }
        if (thread_rank == 0u)
            tile_instance_ranges[tile_idx].y = tile_range.x + kept_count;

        const int n_pixels = width * height;
        const float final_transmittance = transmittance_magnitude(transmittance);
        const uint pixel_rank = tile_y * static_cast<uint>(config::tile_width) + tile_x;
        tile_final_transmittance[tile_idx * config::block_size_blend + pixel_rank] = inside ? final_transmittance : 1.0f;
        if (!inside)
            return;
        const int pixel_idx = width * pixel_y + pixel_x;
        const float3 bg = load_pixel_background(bg_image, bg_color, pixel_idx, n_pixels);
        image[pixel_idx] = color.x + final_transmittance * bg.x;
        image[pixel_idx + n_pixels] = color.y + final_transmittance * bg.y;
        image[pixel_idx + n_pixels * 2] = color.z + final_transmittance * bg.z;
        alpha_map[pixel_idx] = 1.0f - final_transmittance;
        if constexpr (kRenderDepth)
            depth_map[pixel_idx] = depth;
        if constexpr (kRenderNormal) {
            normal_map[pixel_idx] = normal.x;
            normal_map[pixel_idx + n_pixels] = normal.y;
            normal_map[pixel_idx + n_pixels * 2] = normal.z;
        }
        tile_n_contributions[pixel_idx] = contributions;
    }

    // Front-to-back RGB blend, optionally with depth and normals, split into four 64-thread quadrants per 16x16 tile: each
    // CTA owns one 16x4 band (two 8x4 warps), exits as soon as its own 64 pixels are
    // complete, and leaves the tile instance list uncompacted. Consumes work_idx
    // directly, checks 16x4 band overlap on PackedMeanBBox (16B) before loading
    // ProjectedAttrs (32B), and defers color loads into accepted fragments.
    template <bool DEPTH, bool NORMAL = false>
    __global__ void __launch_bounds__(64, (DEPTH || NORMAL) ? 16 : 20) blend_quadrant_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ tile_order,
        const uint* __restrict__ instance_work_indices,
        unsigned char* __restrict__ contributor_masks,
        const PackedMeanBBox* __restrict__ projected_geometry,
        const ProjectedAttrs* __restrict__ projected_attrs,
        const float3* __restrict__ primitive_depth_planes,
        const float3* __restrict__ primitive_normals,
        float* __restrict__ image,
        float* __restrict__ alpha_map,
        float* __restrict__ depth_map,
        float* __restrict__ normal_map,
        uint* __restrict__ tile_n_contributions,
        float* __restrict__ tile_final_transmittance,
        const float* __restrict__ bg_color,
        const float* __restrict__ bg_image,
        const uint width,
        const uint height,
        const uint grid_width) {
        static_assert(config::tile_width == 16 && config::tile_height == 16, "quadrant layout assumes 16x16 tiles");
        static_assert(config::warp_subtile_width == 8 && config::warp_subtile_height == 4,
                      "coverage bits address 8x4 regions");
        constexpr int kBatch = 64;

        const uint thread_rank = threadIdx.x;
        const uint lane = thread_rank & 31u;
        const uint local_warp = thread_rank >> 5;
        const uint tile_pos = blockIdx.x >> 2;
        const uint band = blockIdx.x & 3u;
        const uint sub_base = band << 1;
        const uint warp = sub_base + local_warp;
        const uint tile_x = (warp & 1u) * 8u + (lane & 7u);
        const uint tile_y = (warp >> 1) * 4u + (lane >> 3);

        const uint tile_idx = (tile_order != nullptr) ? tile_order[tile_pos] : tile_pos;
        const uint origin_x = (tile_idx % grid_width) * static_cast<uint>(config::tile_width);
        const uint origin_y = (tile_idx / grid_width) * static_cast<uint>(config::tile_height);
        const uint pixel_x = origin_x + tile_x;
        const uint pixel_y = origin_y + tile_y;
        const float center_x = __uint2float_rn(pixel_x) + 0.5f;
        // Match the dual-row (mean2d.y - center_y0) - row_off rounding to preserve exact pixel values.
        const float center_y_pair = __uint2float_rn(pixel_y & ~1u) + 0.5f;
        const float dy_row_off = (pixel_y & 1u) ? 1.0f : 0.0f;

        const bool inside = pixel_x < width && pixel_y < height;
        float transmittance = signed_transmittance(1.0f, !inside);
        float3 color = make_float3(0.0f);
        float depth = 0.0f;
        float3 normal_acc = make_float3(0.0f);
        uint contributions = 0u;

        const uint2 tile_range = tile_instance_ranges[tile_idx];
        const int n_points_total = static_cast<int>(tile_range.y - tile_range.x);
        const uint band_y0 = origin_y + band * 4u;

        __shared__ float2 collected_mean2d[kBatch];
        __shared__ float4 collected_conic_opacity[kBatch];
        __shared__ float3 collected_color[kBatch];
        __shared__ float3 collected_depth_plane[DEPTH ? kBatch : 1];
        __shared__ float3 collected_normal[NORMAL ? kBatch : 1];
        __shared__ unsigned char collected_regions[kBatch];
        __shared__ uint s_chunk_blended[2][2];

        for (int batch_base = 0; batch_base < n_points_total; batch_base += kBatch) {
            const int fetch_idx = static_cast<int>(tile_range.x) + batch_base + static_cast<int>(thread_rank);
            {
                unsigned regions = 0u;
                if (fetch_idx < static_cast<int>(tile_range.y)) {
                    const uint work_idx = instance_work_indices[fetch_idx];
                    const PackedMeanBBox geom = projected_geometry[work_idx];
                    const ushort4 bb = geom.pixel_bbox;
                    if (static_cast<uint>(bb.z) < band_y0 + 4u && static_cast<uint>(bb.w) > band_y0) {
                        if (static_cast<uint>(bb.x) < origin_x + 8u && static_cast<uint>(bb.y) > origin_x)
                            regions |= 1u;
                        if (static_cast<uint>(bb.x) < origin_x + 16u && static_cast<uint>(bb.y) > origin_x + 8u)
                            regions |= 2u;
                    }
                    if (regions != 0u) {
                        const ProjectedAttrs attrs = projected_attrs[work_idx];
                        collected_mean2d[thread_rank] = geom.mean2d;
                        collected_conic_opacity[thread_rank] =
                            make_float4(base2_conic(make_float3(attrs.conic_opacity)), attrs.conic_opacity.w);
                        collected_color[thread_rank] =
                            fminf(fmaxf(make_float3(attrs.color_depth), 0.0f), config::max_blend_color);
                        if constexpr (DEPTH)
                            collected_depth_plane[thread_rank] = primitive_depth_planes[work_idx];
                        if constexpr (NORMAL)
                            collected_normal[thread_rank] = primitive_normals[work_idx];
                    }
                }
                collected_regions[thread_rank] = static_cast<unsigned char>(regions);
            }
            __syncthreads();

            const int current_batch_size = min(kBatch, n_points_total - batch_base);
#pragma unroll
            for (int chunk = 0; chunk < 2; ++chunk) {
                const int j_base = chunk * 32;
                unsigned blended = 0u;
                if (j_base < current_batch_size) {
                    const int j_test = j_base + static_cast<int>(lane);
                    const unsigned regions = j_test < current_batch_size ? collected_regions[j_test] : 0u;
                    unsigned mine = __ballot_sync(0xffffffffu, (regions >> local_warp) & 1u);
                    if (!__any_sync(0xffffffffu, !transmittance_complete(transmittance)))
                        mine = 0u;
                    while (mine) {
                        const int k = __ffs(mine) - 1;
                        mine &= mine - 1;
                        const int j = j_base + k;
                        const float4 conic_opacity = collected_conic_opacity[j];
                        const float2 mean2d = collected_mean2d[j];
                        const bool active_lane = !transmittance_complete(transmittance);
                        const float3 conic = make_float3(conic_opacity);
                        const AlphaColumn column = AlphaColumn::at(conic, conic_opacity.w, mean2d.x - center_x);
                        const float dy = (mean2d.y - center_y_pair) - dy_row_off;
                        const float power = __fmaf_rn(__fmaf_rn(conic.z, dy, column.slope), dy, column.constant);
                        // For opacity <= 1, power < -8 guarantees opacity * exp2(power) < 1/256 < 1/255.
                        const bool maybe = active_lane && (power >= -8.0f || conic_opacity.w > 1.0f);
                        if (__any_sync(0xffffffffu, maybe)) {
                            if (maybe) {
                                const float unclamped = __fmul_rn(column.opacity, exp2_approx(power));
                                if (alpha_accepted(unclamped)) {
                                    const float alpha = clamped_alpha(unclamped);
                                    const float magnitude = transmittance_magnitude(transmittance);
                                    const float weight = magnitude * alpha;
                                    color += weight * collected_color[j];
                                    if constexpr (DEPTH) {
                                        const float3 splat_plane = collected_depth_plane[j];
                                        const float inv_z = splat_plane.x +
                                                            splat_plane.y * (center_x - mean2d.x) +
                                                            splat_plane.z * (-dy);
                                        const float splat_depth = 1.0f / fmaxf(inv_z, 0.25f * splat_plane.x);
                                        depth += weight * splat_depth;
                                    }
                                    if constexpr (NORMAL)
                                        normal_acc += weight * collected_normal[j];
                                    const float after = magnitude * (1.0f - alpha);
                                    const bool complete = after < config::transmittance_threshold;
                                    transmittance = signed_transmittance(after, complete);
                                    contributions = static_cast<uint>(batch_base + j + 1);
                                    blended |= (1u << k);
                                }
                            }
                        }
                    }
                    __syncwarp();
#if __CUDA_ARCH__ >= 800
                    blended = __reduce_or_sync(0xffffffffu, blended);
#else
#pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1)
                        blended |= __shfl_xor_sync(0xffffffffu, blended, offset);
#endif
                }
                if (lane == 0u)
                    s_chunk_blended[chunk][local_warp] = blended;
            }

            // One barrier publishes the chunk masks and checks whether the band is done.
            const bool all_done = __syncthreads_count(transmittance_complete(transmittance)) == kBatch;
            {
                // Consecutive lanes own consecutive mask bytes; OR the up to four bytes
                // of one 32-bit word inside the warp so its lowest lane issues one atomic.
                const uint chunk = thread_rank >> 5;
                const uint cov2 = static_cast<int>(thread_rank) < current_batch_size
                                      ? ((s_chunk_blended[chunk][0] >> lane) & 1u) |
                                            (((s_chunk_blended[chunk][1] >> lane) & 1u) << 1)
                                      : 0u;
                const uint idx = static_cast<uint>(fetch_idx);
                const uint byte_in_word = idx & 3u;
                uint word_bits = (cov2 << sub_base) << (byte_in_word * 8u);
                const uint next1 = __shfl_down_sync(0xffffffffu, word_bits, 1);
                if (byte_in_word != 3u && lane != 31u)
                    word_bits |= next1;
                const uint next2 = __shfl_down_sync(0xffffffffu, word_bits, 2);
                if (byte_in_word < 2u && lane < 30u)
                    word_bits |= next2;
                if ((byte_in_word == 0u || lane == 0u) && word_bits != 0u)
                    atomicOr(reinterpret_cast<unsigned int*>(contributor_masks) + (idx >> 2), word_bits);
            }
            if (all_done)
                break;
        }

        const int n_pixels = width * height;
        const float final_transmittance = transmittance_magnitude(transmittance);
        const uint pixel_rank = tile_y * static_cast<uint>(config::tile_width) + tile_x;
        tile_final_transmittance[tile_idx * config::block_size_blend + pixel_rank] = inside ? final_transmittance : 1.0f;
        if (!inside)
            return;
        const int pixel_idx = width * pixel_y + pixel_x;
        const float3 bg = load_pixel_background(bg_image, bg_color, pixel_idx, n_pixels);
        image[pixel_idx] = color.x + final_transmittance * bg.x;
        image[pixel_idx + n_pixels] = color.y + final_transmittance * bg.y;
        image[pixel_idx + n_pixels * 2] = color.z + final_transmittance * bg.z;
        alpha_map[pixel_idx] = 1.0f - final_transmittance;
        if constexpr (DEPTH)
            depth_map[pixel_idx] = depth;
        if constexpr (NORMAL) {
            normal_map[pixel_idx] = normal_acc.x;
            normal_map[pixel_idx + n_pixels] = normal_acc.y;
            normal_map[pixel_idx + n_pixels * 2] = normal_acc.z;
        }
        tile_n_contributions[pixel_idx] = contributions;
    }

} // namespace fast_lfs::rasterization::kernels::forward
