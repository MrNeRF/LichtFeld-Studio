/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "lfs/core/warp_reduce.cuh"
#include "lfs/training/joint_adam_codec.cuh"
#include "lidar_prior_internal.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace lfs::training {

    using namespace lidar_detail;

    namespace {

        __global__ void count_occupied_voxel_keys_kernel(
            const uint64_t* __restrict__ table,
            const size_t cap,
            int32_t* __restrict__ occupied_out) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const bool occupied = (i < cap) && (table[i] != kEmptyVoxelKey);
            const unsigned int mask = __ballot_sync(0xFFFFFFFFu, occupied);
            if ((threadIdx.x & 31) == 0 && mask != 0u) {
                atomicAdd(occupied_out, __popc(mask));
            }
        }

        __global__ void rehash_voxel_keys_kernel(
            const uint64_t* __restrict__ src_table,
            const size_t src_cap,
            uint64_t* __restrict__ dst_table,
            const size_t dst_mask,
            int32_t* __restrict__ overflow_count) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= src_cap)
                return;
            const uint64_t key = src_table[i];
            if (key == kEmptyVoxelKey)
                return;
            voxel_hash_insert(dst_table, dst_mask, key, overflow_count);
        }

        void compact_voxel_hash_table(
            core::Tensor& keys_table,
            size_t& hash_mask,
            core::Tensor& scratch_i32,
            const cudaStream_t stream,
            const char* tag) {
            const size_t cur_cap = keys_table.numel();
            if (!keys_table.is_valid() || cur_cap <= 65536) {
                return;
            }
            LFS_CUDA_CHECK(cudaMemsetAsync(scratch_i32.data_ptr(), 0, sizeof(int32_t), stream));
            const int blocks = static_cast<int>((cur_cap + kThreads - 1) / kThreads);
            count_occupied_voxel_keys_kernel<<<blocks, kThreads, 0, stream>>>(
                reinterpret_cast<const uint64_t*>(keys_table.data_ptr()), cur_cap,
                scratch_i32.ptr<int32_t>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.count_hash_keys");
            int32_t occupied_host = 0;
            LFS_CUDA_CHECK(cudaMemcpyAsync(&occupied_host, scratch_i32.ptr<int32_t>(), sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
            const size_t occupied = static_cast<size_t>(std::max<int32_t>(0, occupied_host));
            size_t target_cap = next_power_of_two(std::max<size_t>(65536, occupied * 2));
            while (target_cap < cur_cap) {
                core::Tensor compact = core::Tensor::empty({target_cap}, core::Device::CUDA, core::DataType::Int64);
                compact.set_stream(stream);
                LFS_CUDA_CHECK(cudaMemsetAsync(compact.data_ptr(), 0xFF, target_cap * sizeof(uint64_t), stream));
                LFS_CUDA_CHECK(cudaMemsetAsync(scratch_i32.data_ptr(), 0, sizeof(int32_t), stream));
                rehash_voxel_keys_kernel<<<blocks, kThreads, 0, stream>>>(
                    reinterpret_cast<const uint64_t*>(keys_table.data_ptr()), cur_cap,
                    reinterpret_cast<uint64_t*>(compact.data_ptr()), target_cap - 1,
                    scratch_i32.ptr<int32_t>());
                LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.compact_hash");
                int32_t rehash_overflow = 0;
                LFS_CUDA_CHECK(cudaMemcpyAsync(&rehash_overflow, scratch_i32.ptr<int32_t>(), sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream));
                LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
                if (rehash_overflow == 0) {
                    keys_table = std::move(compact);
                    hash_mask = target_cap - 1;
                    LOG_DEBUG("Compacted LiDAR %s voxel hash: %zu -> %zu slots (%zu occupied, %.1f%% load)",
                              tag, cur_cap, target_cap, occupied,
                              100.0 * static_cast<double>(occupied) / static_cast<double>(target_cap));
                    return;
                }
                target_cap *= 2;
            }
        }

        __global__ void build_visual_voxel_hash_kernel(
            const float* __restrict__ positions,
            const size_t num_points,
            const float inv_voxel,
            uint64_t* __restrict__ table,
            const size_t table_mask) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_points)
                return;
            const float px = positions[i * 3 + 0];
            const float py = positions[i * 3 + 1];
            const float pz = positions[i * 3 + 2];
            if (!isfinite(px) || !isfinite(py) || !isfinite(pz))
                return;
            const int32_t cx = static_cast<int32_t>(floorf(px * inv_voxel));
            const int32_t cy = static_cast<int32_t>(floorf(py * inv_voxel));
            const int32_t cz = static_cast<int32_t>(floorf(pz * inv_voxel));
            voxel_hash_insert(table, table_mask, pack_voxel_key(cx, cy, cz), nullptr);
        }

        __global__ void build_lidar_voxel_hash_kernel(
            const float* __restrict__ positions,
            const size_t num_points,
            const float inv_fine_voxel,
            uint64_t* __restrict__ fine_table,
            const size_t fine_mask,
            const float inv_coarse_voxel,
            uint64_t* __restrict__ coarse_table,
            const size_t coarse_mask,
            int32_t* __restrict__ overflow_counts) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_points)
                return;
            const float px = positions[i * 3 + 0];
            const float py = positions[i * 3 + 1];
            const float pz = positions[i * 3 + 2];
            if (!isfinite(px) || !isfinite(py) || !isfinite(pz))
                return;

            const int32_t fx = static_cast<int32_t>(floorf(px * inv_fine_voxel));
            const int32_t fy = static_cast<int32_t>(floorf(py * inv_fine_voxel));
            const int32_t fz = static_cast<int32_t>(floorf(pz * inv_fine_voxel));
            voxel_hash_insert(fine_table, fine_mask, pack_voxel_key(fx, fy, fz),
                              overflow_counts ? &overflow_counts[0] : nullptr);

            const int32_t cx = static_cast<int32_t>(floorf(px * inv_coarse_voxel));
            const int32_t cy = static_cast<int32_t>(floorf(py * inv_coarse_voxel));
            const int32_t cz = static_cast<int32_t>(floorf(pz * inv_coarse_voxel));
            voxel_hash_insert(coarse_table, coarse_mask, pack_voxel_key(cx, cy, cz),
                              overflow_counts ? &overflow_counts[1] : nullptr);
        }

        __global__ void assign_voxel_payload_indices_kernel(
            const uint64_t* __restrict__ fine_table,
            const size_t fine_cap,
            int32_t* __restrict__ payload_idx,
            int32_t* __restrict__ num_voxels_out) {
            const size_t slot = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (slot >= fine_cap)
                return;
            if (fine_table[slot] != kEmptyVoxelKey) {
                payload_idx[slot] = atomicAdd(num_voxels_out, 1);
            } else {
                payload_idx[slot] = -1;
            }
        }

        __global__ void accumulate_surfel_field_kernel(
            const float* __restrict__ positions,
            const float* __restrict__ normals,
            const float* __restrict__ planarity,
            const float* __restrict__ linearity,
            const float* __restrict__ major_axis,
            const float* __restrict__ radii,
            const size_t num_points,
            const float inv_fine_voxel,
            const float inv_radius_scale,
            const bool oriented_normals,
            const uint64_t* __restrict__ fine_table,
            const int32_t* __restrict__ payload_idx,
            const size_t fine_mask,
            float* __restrict__ surfel_pos,         // [num_voxels * 4]
            float* __restrict__ surfel_nrm,         // [num_voxels * 4]
            float* __restrict__ surfel_outer,       // nullable: [num_voxels * 6] when !oriented_normals
            float* __restrict__ surfel_line_accum,  // nullable: [num_voxels * 4] (dir.xyz, linear_cnt)
            int32_t* __restrict__ surfel_cnt,       // [num_voxels * 2]: (pos_cnt, valid_nrm_cnt)
            uint64_t* __restrict__ subvoxel_mask) { // nullable: [num_voxels] 4x4x4 raw-point occupancy bits
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_points)
                return;
            const float px = positions[i * 3 + 0];
            const float py = positions[i * 3 + 1];
            const float pz = positions[i * 3 + 2];
            if (!isfinite(px) || !isfinite(py) || !isfinite(pz))
                return;

            const int32_t fx = static_cast<int32_t>(floorf(px * inv_fine_voxel));
            const int32_t fy = static_cast<int32_t>(floorf(py * inv_fine_voxel));
            const int32_t fz = static_cast<int32_t>(floorf(pz * inv_fine_voxel));
            const int64_t slot = voxel_hash_lookup_slot(fine_table, fine_mask, pack_voxel_key(fx, fy, fz));
            if (slot < 0)
                return;
            const int32_t vid = payload_idx[slot];
            if (vid < 0)
                return;

            if (subvoxel_mask != nullptr) {
                const int32_t sx =
                    min(3, max(0, static_cast<int32_t>(floorf((px * inv_fine_voxel - static_cast<float>(fx)) * 4.0f))));
                const int32_t sy =
                    min(3, max(0, static_cast<int32_t>(floorf((py * inv_fine_voxel - static_cast<float>(fy)) * 4.0f))));
                const int32_t sz =
                    min(3, max(0, static_cast<int32_t>(floorf((pz * inv_fine_voxel - static_cast<float>(fz)) * 4.0f))));
                const unsigned long long bit = 1ULL << (sx + (sy << 2) + (sz << 4));
                atomicOr(reinterpret_cast<unsigned long long*>(&subvoxel_mask[vid]), bit);
            }

            const float spacing = radii != nullptr ? (radii[i] * inv_radius_scale) : 0.04f;
            const size_t base = static_cast<size_t>(vid) * 4;
            atomicAdd(&surfel_pos[base + 0], px);
            atomicAdd(&surfel_pos[base + 1], py);
            atomicAdd(&surfel_pos[base + 2], pz);
            atomicAdd(&surfel_pos[base + 3], isfinite(spacing) && spacing > 0.0f ? spacing : 0.04f);
            atomicAdd(&surfel_cnt[static_cast<size_t>(vid) * 2 + 0], 1);

            // Accumulate K=32 k-NN 1D linear bar/pole direction strictly for non-planar linear points
            // (avoids single-voxel Livox scanline false positives on flat walls while working even at pos_cnt==1).
            if (surfel_line_accum != nullptr && linearity != nullptr && major_axis != nullptr) {
                const float lin = linearity[i];
                const float plan = (planarity != nullptr && isfinite(planarity[i])) ? planarity[i] : 0.0f;
                if (isfinite(lin) && lin >= 0.65f && plan < 0.25f) {
                    float lx = major_axis[i * 3 + 0];
                    float ly = major_axis[i * 3 + 1];
                    float lz = major_axis[i * 3 + 2];
                    const float l2 = lx * lx + ly * ly + lz * lz;
                    if (isfinite(l2) && l2 > 0.25f) {
                        const float inv_l = rsqrtf(l2);
                        lx *= inv_l;
                        ly *= inv_l;
                        lz *= inv_l;
                        const float ax = fabsf(lx), ay = fabsf(ly), az = fabsf(lz);
                        const bool flip = (ax >= ay && ax >= az) ? (lx < 0.0f)
                                                                 : ((ay >= az) ? (ly < 0.0f) : (lz < 0.0f));
                        if (flip) {
                            lx = -lx;
                            ly = -ly;
                            lz = -lz;
                        }
                        atomicAdd(&surfel_line_accum[base + 0], lx);
                        atomicAdd(&surfel_line_accum[base + 1], ly);
                        atomicAdd(&surfel_line_accum[base + 2], lz);
                        atomicAdd(&surfel_line_accum[base + 3], 1.0f);
                    }
                }
            }

            float nx = normals[i * 3 + 0];
            float ny = normals[i * 3 + 1];
            float nz = normals[i * 3 + 2];
            const float n2 = nx * nx + ny * ny + nz * nz;
            if (isfinite(n2) && n2 > 0.25f) {
                const float inv_n = rsqrtf(n2);
                nx *= inv_n;
                ny *= inv_n;
                nz *= inv_n;
                const float p = (planarity != nullptr && isfinite(planarity[i]))
                                    ? fminf(1.0f, fmaxf(0.0f, planarity[i]))
                                    : 0.0f;
                if (oriented_normals || surfel_outer == nullptr) {
                    if (!oriented_normals) {
                        const float ax = fabsf(nx), ay = fabsf(ny), az = fabsf(nz);
                        const bool flip = (ax >= ay && ax >= az) ? (nx < 0.0f)
                                                                 : ((ay >= az) ? (ny < 0.0f) : (nz < 0.0f));
                        if (flip) {
                            nx = -nx;
                            ny = -ny;
                            nz = -nz;
                        }
                    }
                    atomicAdd(&surfel_nrm[base + 0], nx);
                    atomicAdd(&surfel_nrm[base + 1], ny);
                    atomicAdd(&surfel_nrm[base + 2], nz);
                } else {
                    const size_t ob = static_cast<size_t>(vid) * 6;
                    atomicAdd(&surfel_outer[ob + 0], nx * nx);
                    atomicAdd(&surfel_outer[ob + 1], nx * ny);
                    atomicAdd(&surfel_outer[ob + 2], nx * nz);
                    atomicAdd(&surfel_outer[ob + 3], ny * ny);
                    atomicAdd(&surfel_outer[ob + 4], ny * nz);
                    atomicAdd(&surfel_outer[ob + 5], nz * nz);
                }
                atomicAdd(&surfel_nrm[base + 3], p);
                atomicAdd(&surfel_cnt[static_cast<size_t>(vid) * 2 + 1], 1);
            }
        }

        __global__ void finalize_surfel_field_kernel(
            float* __restrict__ surfel_pos,
            float* __restrict__ surfel_nrm,
            const float* __restrict__ surfel_outer, // nullable: non-null for unoriented RP^2 averaging
            float4* __restrict__ surfel_line_inout, // nullable: in (sum dir.xyz, cnt), out (unit dir.xyz, r_perp)
            const int32_t* __restrict__ surfel_cnt, // [num_voxels * 2]: (pos_cnt, valid_nrm_cnt)
            const size_t num_voxels) {
            const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (vid >= num_voxels)
                return;
            const int32_t pos_cnt = surfel_cnt[vid * 2 + 0];
            const int32_t nrm_cnt = surfel_cnt[vid * 2 + 1];
            const size_t base = vid * 4;
            if (pos_cnt <= 0) {
                surfel_nrm[base + 0] = 0.0f;
                surfel_nrm[base + 1] = 0.0f;
                surfel_nrm[base + 2] = 0.0f;
                surfel_nrm[base + 3] = 0.0f;
                if (surfel_line_inout != nullptr) {
                    surfel_line_inout[vid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                return;
            }
            const float inv_pc = 1.0f / static_cast<float>(pos_cnt);
            surfel_pos[base + 0] *= inv_pc;
            surfel_pos[base + 1] *= inv_pc;
            surfel_pos[base + 2] *= inv_pc;
            surfel_pos[base + 3] *= inv_pc;

            if (surfel_line_inout != nullptr) {
                const float4 la = surfel_line_inout[vid];
                const float lcnt = la.w;
                const float llen = sqrtf(la.x * la.x + la.y * la.y + la.z * la.z);
                if (lcnt >= 0.5f && lcnt * 2.0f >= static_cast<float>(pos_cnt) && llen > 0.5f * lcnt) {
                    const float inv_l = 1.0f / llen;
                    const float r_perp = fminf(fmaxf(0.55f * surfel_pos[base + 3], 0.008f), 0.025f);
                    surfel_line_inout[vid] = make_float4(la.x * inv_l, la.y * inv_l, la.z * inv_l, r_perp);
                } else {
                    surfel_line_inout[vid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }

            if (nrm_cnt <= 0) {
                surfel_nrm[base + 0] = 0.0f;
                surfel_nrm[base + 1] = 0.0f;
                surfel_nrm[base + 2] = 0.0f;
                surfel_nrm[base + 3] = 0.0f;
                return;
            }
            const float inv_nc = 1.0f / static_cast<float>(nrm_cnt);
            const float mean_plan = fminf(1.0f, fmaxf(0.0f, surfel_nrm[base + 3] * inv_nc));

            if (surfel_outer != nullptr) {
                const size_t ob = vid * 6;
                float lam_max = 0.0f;
                const float3 n_vec = largest_eigenvector_sym3x3(
                    surfel_outer[ob + 0] * inv_nc,
                    surfel_outer[ob + 1] * inv_nc,
                    surfel_outer[ob + 2] * inv_nc,
                    surfel_outer[ob + 3] * inv_nc,
                    surfel_outer[ob + 4] * inv_nc,
                    surfel_outer[ob + 5] * inv_nc,
                    lam_max);
                // lam_max in [1/3, 1]: 1.0 on flat wall, 0.5 on 90-deg corner, 1/3 on isotropic scatter.
                const float coherence = sqrtf(fminf(1.0f, fmaxf(0.0f, (3.0f * lam_max - 1.0f) * 0.5f)));
                surfel_nrm[base + 0] = n_vec.x;
                surfel_nrm[base + 1] = n_vec.y;
                surfel_nrm[base + 2] = n_vec.z;
                surfel_nrm[base + 3] = mean_plan * coherence;
                return;
            }

            const float nx = surfel_nrm[base + 0];
            const float ny = surfel_nrm[base + 1];
            const float nz = surfel_nrm[base + 2];
            const float n_len = sqrtf(nx * nx + ny * ny + nz * nz);
            if (n_len > 1e-4f) {
                const float inv_n = 1.0f / n_len;
                const float coherence = fminf(1.0f, n_len * inv_nc);
                surfel_nrm[base + 0] = nx * inv_n;
                surfel_nrm[base + 1] = ny * inv_n;
                surfel_nrm[base + 2] = nz * inv_n;
                surfel_nrm[base + 3] = mean_plan * coherence;
            } else {
                surfel_nrm[base + 0] = 0.0f;
                surfel_nrm[base + 1] = 0.0f;
                surfel_nrm[base + 2] = 0.0f;
                surfel_nrm[base + 3] = 0.0f;
            }
        }

        __global__ void record_voxel_keys_by_vid_kernel(
            const uint64_t* __restrict__ table,
            const int32_t* __restrict__ payload_idx,
            const size_t cap,
            uint64_t* __restrict__ keys_by_vid) {
            const size_t slot = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (slot >= cap)
                return;
            const int32_t vid = payload_idx[slot];
            if (vid >= 0) {
                keys_by_vid[vid] = table[slot];
            }
        }

        // Bilateral 3x3x3 plane smoothing for the fine LiDAR surfel field:
        // Averages only agreeing coplanar neighbors (normal agreement >= 0.85, same orientation when
        // normals are oriented, AND point-to-plane offset <= max_plane_off) and projects each planar
        // voxel centroid purely along the denoised local normal. Preserves sharp 90-deg corners,
        // curb steps, thin two-sided walls/parapets, column edges, and moldings without promoting
        // non-planar corner voxels into planar faces.
        __global__ void smooth_surfel_field_kernel(
            const uint64_t* __restrict__ fine_table,
            const int32_t* __restrict__ fine_payload_idx,
            const size_t fine_mask,
            const uint64_t* __restrict__ keys_by_vid,
            const float4* __restrict__ pos_in,
            const float4* __restrict__ nrm_in,
            const size_t num_voxels,
            const bool oriented_normals,
            float4* __restrict__ pos_out,
            float4* __restrict__ nrm_out) {
            const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (vid >= num_voxels)
                return;
            float4 sp = pos_in[vid];
            float4 sn = nrm_in[vid];
            if (!isfinite(sn.w) || sn.w < 0.65f) {
                pos_out[vid] = sp;
                nrm_out[vid] = sn;
                return;
            }
            const float n2 = sn.x * sn.x + sn.y * sn.y + sn.z * sn.z;
            if (!isfinite(n2) || n2 < 0.5f) {
                pos_out[vid] = sp;
                nrm_out[vid] = sn;
                return;
            }
            const float inv_n = rsqrtf(n2);
            const float sx = sn.x * inv_n;
            const float sy = sn.y * inv_n;
            const float sz = sn.z * inv_n;
            const float max_plane_off = fminf(fmaxf(0.85f * sp.w, 0.025f), 0.045f);

            int32_t ix = 0, iy = 0, iz = 0;
            unpack_voxel_key(keys_by_vid[vid], ix, iy, iz);

            float sum_px = 0.0f, sum_py = 0.0f, sum_pz = 0.0f;
            float sum_nx = 0.0f, sum_ny = 0.0f, sum_nz = 0.0f;
            float sum_plan = 0.0f;
            float sum_w = 0.0f;
            int agree_cnt = 0;

            for (int32_t dz = -1; dz <= 1; ++dz) {
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        const int64_t slot = voxel_hash_lookup_slot(
                            fine_table, fine_mask, pack_voxel_key(ix + dx, iy + dy, iz + dz));
                        if (slot < 0)
                            continue;
                        const int32_t nvid = fine_payload_idx[slot];
                        if (nvid < 0)
                            continue;
                        const float4 nsn = nrm_in[nvid];
                        if (!isfinite(nsn.w) || nsn.w < 0.55f)
                            continue;
                        const float nn2 = nsn.x * nsn.x + nsn.y * nsn.y + nsn.z * nsn.z;
                        if (!isfinite(nn2) || nn2 < 0.5f)
                            continue;
                        const float inv_nn = rsqrtf(nn2);
                        float nx = nsn.x * inv_nn;
                        float ny = nsn.y * inv_nn;
                        float nz = nsn.z * inv_nn;
                        const float d = nx * sx + ny * sy + nz * sz;
                        if (oriented_normals) {
                            if (d < 0.85f)
                                continue;
                        } else {
                            if (fabsf(d) < 0.85f)
                                continue;
                            if (d < 0.0f) {
                                nx = -nx;
                                ny = -ny;
                                nz = -nz;
                            }
                        }
                        const float4 nsp = pos_in[nvid];
                        // Bilateral plane-offset gate: reject step edges (curbs, recessed doors)
                        // and opposite faces of thin two-sided walls/parapets.
                        const float plane_off =
                            fabsf((nsp.x - sp.x) * sx + (nsp.y - sp.y) * sy + (nsp.z - sp.z) * sz);
                        if (!isfinite(plane_off) || plane_off > max_plane_off)
                            continue;
                        const float w = nsn.w;
                        sum_px += w * nsp.x;
                        sum_py += w * nsp.y;
                        sum_pz += w * nsp.z;
                        sum_nx += w * nx;
                        sum_ny += w * ny;
                        sum_nz += w * nz;
                        sum_plan += w * nsn.w;
                        sum_w += w;
                        ++agree_cnt;
                    }
                }
            }

            if (agree_cnt >= 4 && sum_w > 1e-4f) {
                const float an_len = sqrtf(sum_nx * sum_nx + sum_ny * sum_ny + sum_nz * sum_nz);
                if (an_len > 1e-4f) {
                    const float inv_an = 1.0f / an_len;
                    const float anx = sum_nx * inv_an;
                    const float any = sum_ny * inv_an;
                    const float anz = sum_nz * inv_an;
                    const float inv_w = 1.0f / sum_w;
                    const float avg_px = sum_px * inv_w;
                    const float avg_py = sum_py * inv_w;
                    const float avg_pz = sum_pz * inv_w;
                    // Orthogonal projection onto denoised local plane: removes range noise without tangential drift.
                    const float dn = (sp.x - avg_px) * anx + (sp.y - avg_py) * any + (sp.z - avg_pz) * anz;
                    sp.x -= dn * anx;
                    sp.y -= dn * any;
                    sp.z -= dn * anz;
                    const float coherence = fminf(1.0f, an_len * inv_w);
                    sn = make_float4(anx, any, anz, fminf(sn.w, (sum_plan * inv_w) * coherence));
                }
            }
            pos_out[vid] = sp;
            nrm_out[vid] = sn;
        }

        // Pass 1 of LiDAR Solid Field: geometric classification over 5x5x5 neighborhood
        // requiring >= 4 coplanar neighbors and 2D tangent-plane isotropy >= 0.12 (rejects
        // 1D iron bars/spokes/wires and 3D isotropic foliage while keeping dense & 10cm sparse walls).

        __global__ void compute_corridor_radii_hash_kernel(
            const float* __restrict__ cam_centers, // [K, 3]
            const size_t num_cams,
            const uint64_t* __restrict__ fine_table,
            const int32_t* __restrict__ fine_payload_idx,
            const float4* __restrict__ fine_surfel_pos,
            const size_t fine_mask,
            const float inv_fine_voxel,
            const int search_r,
            const float safety_fraction,
            const float max_radius,
            const float min_lidar_distance,
            float4* __restrict__ out_spheres) {
            const size_t cam_idx = static_cast<size_t>(blockIdx.x);
            if (cam_idx >= num_cams)
                return;

            const float cx = cam_centers[cam_idx * 3 + 0];
            const float cy = cam_centers[cam_idx * 3 + 1];
            const float cz = cam_centers[cam_idx * 3 + 2];
            const int32_t bx = static_cast<int32_t>(floorf(cx * inv_fine_voxel));
            const int32_t by = static_cast<int32_t>(floorf(cy * inv_fine_voxel));
            const int32_t bz = static_cast<int32_t>(floorf(cz * inv_fine_voxel));

            const int side = 2 * search_r + 1;
            const int total_cells = side * side * side;
            float local_min_d2 = 1e30f;

            for (int lin = static_cast<int>(threadIdx.x); lin < total_cells; lin += blockDim.x) {
                const int dz = lin / (side * side) - search_r;
                const int rem = lin % (side * side);
                const int dy = rem / side - search_r;
                const int dx = rem % side - search_r;
                const int64_t slot = voxel_hash_lookup_slot(
                    fine_table, fine_mask, pack_voxel_key(bx + dx, by + dy, bz + dz));
                if (slot < 0)
                    continue;
                const int32_t vid = fine_payload_idx[slot];
                if (vid < 0)
                    continue;
                const float4 sp = fine_surfel_pos[vid];
                const float vx = sp.x - cx;
                const float vy = sp.y - cy;
                const float vz = sp.z - cz;
                const float d2 = vx * vx + vy * vy + vz * vz;
                if (d2 < local_min_d2)
                    local_min_d2 = d2;
            }

            __shared__ float s_min[kThreads];
            s_min[threadIdx.x] = local_min_d2;
            __syncthreads();
            for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
                if (threadIdx.x < stride && s_min[threadIdx.x + stride] < s_min[threadIdx.x]) {
                    s_min[threadIdx.x] = s_min[threadIdx.x + stride];
                }
                __syncthreads();
            }

            if (threadIdx.x == 0) {
                const float d_min = sqrtf(s_min[0]);
                // If no LiDAR voxel fell inside search_r (>= max_radius / safety_fraction),
                // the corridor is clear up to max_radius.
                float r = 0.0f;
                if (s_min[0] >= 1e29f) {
                    r = max_radius;
                } else if (isfinite(d_min) && d_min >= min_lidar_distance) {
                    r = fminf(max_radius, safety_fraction * d_min);
                }
                out_spheres[cam_idx] = make_float4(cx, cy, cz, r * r);
            }
        }

        __global__ void compute_corridor_radii_kernel(
            const float* __restrict__ cam_centers, // [K, 3]
            const size_t num_cams,
            const float* __restrict__ lidar_positions, // [M, 3]
            const size_t num_points,
            const float safety_fraction,
            const float max_radius,
            const float min_lidar_distance,
            float4* __restrict__ out_spheres) {
            const size_t cam_idx = static_cast<size_t>(blockIdx.x);
            if (cam_idx >= num_cams)
                return;

            const float cx = cam_centers[cam_idx * 3 + 0];
            const float cy = cam_centers[cam_idx * 3 + 1];
            const float cz = cam_centers[cam_idx * 3 + 2];

            float local_min_d2 = 1e30f;
            for (size_t j = threadIdx.x; j < num_points; j += blockDim.x) {
                const float dx = lidar_positions[j * 3 + 0] - cx;
                const float dy = lidar_positions[j * 3 + 1] - cy;
                const float dz = lidar_positions[j * 3 + 2] - cz;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < local_min_d2)
                    local_min_d2 = d2;
            }

            __shared__ float s_min[kThreads];
            s_min[threadIdx.x] = local_min_d2;
            __syncthreads();
            for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
                if (threadIdx.x < stride && s_min[threadIdx.x + stride] < s_min[threadIdx.x]) {
                    s_min[threadIdx.x] = s_min[threadIdx.x + stride];
                }
                __syncthreads();
            }

            if (threadIdx.x == 0) {
                const float d_min = sqrtf(s_min[0]);
                const float r = (isfinite(d_min) && d_min >= min_lidar_distance)
                                    ? fminf(max_radius, safety_fraction * d_min)
                                    : 0.0f;
                out_spheres[cam_idx] = make_float4(cx, cy, cz, r * r);
            }
        }

        template <int N_ATTR, typename MutateFn>
        __device__ __forceinline__ void update_joint16_block_moments(
            uint8_t* __restrict__ packed,
            float* __restrict__ bounds,
            const size_t prim,
            const size_t num_splats,
            const bool thread_modified,
            MutateFn&& mutate_fn) {
            if (packed == nullptr || bounds == nullptr)
                return;
            if (!__syncthreads_or(thread_modified))
                return;
            using C = lfs::training::joint_adam::DeviceCodec<16>;
            // Match fastgs zero-exact 16-bit bounds so code 32768 decodes to exact u == 0.0f
            // and s_q == 0 decodes to exact log_s == 0.0f (s_min == 0.0f ALWAYS).
            constexpr float kQ16ZeroExactHiRatio = 32767.0f / 32768.0f;
            constexpr float kQ16ZeroExactHiInvRatio = 32768.0f / 32767.0f;
            constexpr float kMinZeroExactU = 1e-4f;
            constexpr float kMinZeroExactS = 1e-4f;
            const int bidx = static_cast<int>(blockIdx.x);
            const float4 old_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
            const bool in_range = prim < num_splats;
            const bool old_all_zero =
                (old_mm.x == 0.0f && old_mm.y == 0.0f && old_mm.z == 0.0f && old_mm.w == 0.0f);
            const bool old_zero_exact =
                (old_mm.z == 0.0f && old_mm.w > 0.0f && old_mm.x < 0.0f && old_mm.y > 0.0f);

            float mod_u[N_ATTR];
            float mod_s[N_ATTR];
            bool need_rebound = !old_zero_exact;
            if (in_range && thread_modified) {
                float m[N_ATTR];
                float v[N_ATTR];
#pragma unroll
                for (int a = 0; a < N_ATTR; ++a) {
                    const float2 mv = C::decode_g1g2(packed, static_cast<int64_t>(prim) * N_ATTR + a, old_mm);
                    m[a] = mv.x;
                    v[a] = mv.y;
                }
                mutate_fn(m, v);
#pragma unroll
                for (int a = 0; a < N_ATTR; ++a) {
                    const float2 prim_us = C::g1g2_to_us(m[a], v[a]);
                    mod_u[a] = prim_us.x;
                    mod_s[a] = prim_us.y;
                    if (old_all_zero) {
                        if (prim_us.x != 0.0f || prim_us.y != 0.0f)
                            need_rebound = true;
                    } else if (old_zero_exact) {
                        if (prim_us.x < old_mm.x || prim_us.x > old_mm.y ||
                            prim_us.y < 0.0f || prim_us.y > old_mm.w) {
                            need_rebound = true;
                        }
                    }
                }
            } else if (old_all_zero) {
                need_rebound = false;
            }

            // Fast path: when old_mm is already zero-exact (or all-zero and stays zero) and every
            // modified cell fits inside old_mm, encode ONLY modified rows in place with zero
            // neighbor quantization drift and zero bounds churn.
            if (!__syncthreads_or(need_rebound)) {
                if (!old_all_zero && in_range && thread_modified) {
                    const float inv_u = 1.0f / fmaxf(old_mm.y - old_mm.x, lfs::training::joint_adam::kEpsDevice);
                    const float inv_s = 1.0f / fmaxf(old_mm.w - old_mm.z, lfs::training::joint_adam::kEpsDevice);
#pragma unroll
                    for (int a = 0; a < N_ATTR; ++a) {
                        C::encode_us(packed, static_cast<int64_t>(prim) * N_ATTR + a,
                                     mod_u[a], mod_s[a], old_mm.x, old_mm.z, inv_u, inv_s);
                    }
                }
                __syncthreads();
                return;
            }

            float us_u[N_ATTR];
            float us_s[N_ATTR];
            float local_max_u = 0.0f;
            float local_max_s = 0.0f;
            if (in_range) {
                if (thread_modified) {
#pragma unroll
                    for (int a = 0; a < N_ATTR; ++a) {
                        us_u[a] = mod_u[a];
                        us_s[a] = mod_s[a];
                        local_max_u = fmaxf(local_max_u, fabsf(us_u[a]));
                        local_max_s = fmaxf(local_max_s, us_s[a]);
                    }
                } else {
#pragma unroll
                    for (int a = 0; a < N_ATTR; ++a) {
                        const float2 prim_us = C::decode_us(packed, static_cast<int64_t>(prim) * N_ATTR + a, old_mm);
                        us_u[a] = prim_us.x;
                        us_s[a] = fmaxf(prim_us.y, 0.0f);
                        local_max_u = fmaxf(local_max_u, fabsf(us_u[a]));
                        local_max_s = fmaxf(local_max_s, us_s[a]);
                    }
                }
            }

            const float2 red = lfs::core::warp_ops::block_reduce_min2(make_float2(-local_max_u, -local_max_s));
            __shared__ float4 sm_bounds;
            if (threadIdx.x == 0) {
                const float max_u = -red.x;
                const float max_s = -red.y;
                float4 nb;
                if (max_u <= 0.0f && max_s <= 0.0f) {
                    nb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                } else {
                    const float u_lim = fmaxf(max_u * kQ16ZeroExactHiInvRatio, kMinZeroExactU);
                    nb = make_float4(-u_lim, u_lim * kQ16ZeroExactHiRatio, 0.0f, fmaxf(max_s, kMinZeroExactS));
                }
                sm_bounds = nb;
                *reinterpret_cast<float4*>(bounds + 4 * bidx) = nb;
            }
            __syncthreads();
            const float4 new_mm = sm_bounds;
            const float inv_u = 1.0f / fmaxf(new_mm.y - new_mm.x, lfs::training::joint_adam::kEpsDevice);
            const float inv_s = 1.0f / fmaxf(new_mm.w - new_mm.z, lfs::training::joint_adam::kEpsDevice);
            if (in_range) {
#pragma unroll
                for (int a = 0; a < N_ATTR; ++a) {
                    C::encode_us(packed, static_cast<int64_t>(prim) * N_ATTR + a,
                                 us_u[a], us_s[a], new_mm.x, new_mm.z, inv_u, inv_s);
                }
            }
            __syncthreads();
        }

        __global__ void enforce_support_shell_kernel(
            float* __restrict__ means,
            float* __restrict__ raw_opacities,
            float* __restrict__ scaling_raw,
            float* __restrict__ rotations_raw,
            const bool* __restrict__ frozen_mask,
            const size_t frozen_size,
            const bool* __restrict__ deleted_mask,
            const size_t deleted_size,
            const size_t num_splats,
            const uint64_t* __restrict__ fine_table,
            const int32_t* __restrict__ fine_payload_idx,
            const float4* __restrict__ fine_surfel_pos,
            const float4* __restrict__ fine_surfel_nrm,
            const float4* __restrict__ fine_surfel_line,
            const uint64_t* __restrict__ fine_subvoxel_mask,
            const uint8_t* __restrict__ fine_solid,
            const size_t fine_mask,
            const float inv_fine_voxel,
            const float fine_voxel_size,
            const uint64_t* __restrict__ coarse_table,
            const int32_t* __restrict__ coarse_payload_idx,
            const float4* __restrict__ coarse_surfel_pos,
            const float4* __restrict__ coarse_surfel_nrm,
            const size_t coarse_mask,
            const float inv_coarse_voxel,
            const float coarse_voxel_size,
            const uint64_t* __restrict__ bridge_table,
            const int32_t* __restrict__ bridge_payload_idx,
            const float4* __restrict__ bridge_surfel_pos,
            const float4* __restrict__ bridge_surfel_nrm,
            const size_t bridge_mask,
            const float inv_bridge_voxel,
            const uint64_t* __restrict__ visual_table,
            const size_t visual_mask,
            const bool oriented_normals,
            const float4* __restrict__ corridor_spheres,
            const size_t num_corridor_spheres,
            const float* __restrict__ near_cam_anchors,
            const size_t num_near_cams,
            const float near_field_r2,
            const float mid_field_r2,
            const float zone_b_ang_cap,
            const float up_x,
            const float up_y,
            const float up_z,
            const bool has_up_axis,
            const float shell_cx,
            const float shell_cy,
            const float shell_cz,
            const float shell_far_sky_r2,
            const bool allow_distant_sky,
            const bool project_surface,
            const float max_flatness_ratio,
            const bool floater_only_mode,
            uint8_t* __restrict__ adam_means_packed,
            float* __restrict__ adam_means_bounds,
            uint8_t* __restrict__ adam_scaling_packed,
            float* __restrict__ adam_scaling_bounds,
            uint8_t* __restrict__ adam_rot_packed,
            float* __restrict__ adam_rot_bounds,
            uint8_t* __restrict__ adam_op_packed,
            float* __restrict__ adam_op_bounds,
            bool* __restrict__ lidar_core_mask_out,
            bool* __restrict__ raw_support_mask_out,
            bool* __restrict__ solid_band_mask_out,
            bool* __restrict__ bridge_candidate_mask_out,
            bool* __restrict__ flat_class_mask_out,
            bool* __restrict__ planar_surfel_mask_out,
            bool* __restrict__ zone_b_supported_mask_out,
            uint8_t* __restrict__ splat_zone_flags_out,
            int32_t* __restrict__ out_count) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            bool active = (i < num_splats) &&
                          !(frozen_mask != nullptr && i < frozen_size && frozen_mask[i]) &&
                          !(deleted_mask != nullptr && i < deleted_size && deleted_mask[i]);
            bool kill = false;
            float mx = 0.0f, my = 0.0f, mz = 0.0f;
            float raw_op = -10.0f;
            if (active) {
                raw_op = raw_opacities[i];
                if (!isfinite(raw_op) || raw_op <= -9.5f) {
                    active = false;
                } else {
                    mx = means[i * 3 + 0];
                    my = means[i * 3 + 1];
                    mz = means[i * 3 + 2];
                    if (!isfinite(mx) || !isfinite(my) || !isfinite(mz)) {
                        kill = true;
                    }
                }
            }

            // Pass 1: LiDAR-verified clear camera-corridor bubbles (shared-memory tiled).
            // Kills camera-blinding floaters inside min(0.8m, 0.7 * d_nearest_lidar) around cameras.
            if (num_corridor_spheres > 0) {
                __shared__ float4 s_spheres[kThreads];
                for (size_t base = 0; base < num_corridor_spheres; base += kThreads) {
                    const size_t idx = base + threadIdx.x;
                    s_spheres[threadIdx.x] =
                        (idx < num_corridor_spheres) ? corridor_spheres[idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    __syncthreads();
                    if (active && !kill) {
                        const size_t tile_n = min(static_cast<size_t>(kThreads), num_corridor_spheres - base);
                        for (size_t k = 0; k < tile_n; ++k) {
                            const float4 sp = s_spheres[k];
                            const float dx = mx - sp.x;
                            const float dy = my - sp.y;
                            const float dz = mz - sp.z;
                            if (dx * dx + dy * dy + dz * dz < sp.w) {
                                kill = true;
                                break;
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            auto min_cam_dist2 = [&](float& out_cx, float& out_cy, float& out_cz) -> float {
                if (num_near_cams == 0 || near_cam_anchors == nullptr) {
                    out_cx = mx;
                    out_cy = my;
                    out_cz = mz;
                    return 0.0f;
                }
                float best = 1e30f;
                float bcx = 0.0f, bcy = 0.0f, bcz = 0.0f;
                for (size_t k = 0; k < num_near_cams; ++k) {
                    const float ax = near_cam_anchors[k * 3 + 0];
                    const float ay = near_cam_anchors[k * 3 + 1];
                    const float az = near_cam_anchors[k * 3 + 2];
                    const float dx = mx - ax;
                    const float dy = my - ay;
                    const float dz = mz - az;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best) {
                        best = d2;
                        bcx = ax;
                        bcy = ay;
                        bcz = az;
                    }
                }
                out_cx = bcx;
                out_cy = bcy;
                out_cz = bcz;
                return best;
            };

            bool means_clamped = false;
            float means_nx = 0.0f, means_ny = 0.0f, means_nz = 0.0f;
            uint32_t scale_clamped_mask = 0u;
            bool rot_clamped = false;
            bool beyond = false;
            bool visually_supported = false;
            bool distant_sky_kept = false;
            float d_cam2_saved = 0.0f;
            bool raw_own_ok = false;
            bool on_planar_surface = false;
            bool in_fine_solid_band = false;
            bool in_porous_core = false;
            bool bridge_candidate = false;
            bool ivy_shadow_kept = false;
            bool near_shadow_kept = false;
            bool near_coarse_surface = false;
            bool in_coarse_shell = false;
            bool in_fine = false;
            bool is_fine_porous = false;
            bool is_planar_surfel = false;
            bool geom_planar_surfel = false;
            int porous_nb_count = 0;
            float bridge_dn = 0.0f;
            float bridge_nx = 0.0f, bridge_ny = 0.0f, bridge_nz = 0.0f;
            float abs_dn_planar = 1e30f;

            // Pass 2: Three-zone LiDAR occupancy shell + Euclidean overhang clamping + denoised
            // planar projection + Zone-B beyond-LiDAR survival with distance-scaled angular cap.
            if (active && !kill && fine_mask > 0) {
                float near_cx = mx, near_cy = my, near_cz = mz;
                const float d_cam2 = min_cam_dist2(near_cx, near_cy, near_cz);
                d_cam2_saved = d_cam2;
                const bool near_zone = (d_cam2 <= near_field_r2);
                const bool mid_zone = (!near_zone && d_cam2 <= mid_field_r2);
                raw_own_ok = has_raw_subvoxel_own(
                    fine_table, fine_payload_idx, fine_subvoxel_mask, fine_mask, inv_fine_voxel, mx, my, mz);

                const int32_t fx = static_cast<int32_t>(floorf(mx * inv_fine_voxel));
                const int32_t fy = static_cast<int32_t>(floorf(my * inv_fine_voxel));
                const int32_t fz = static_cast<int32_t>(floorf(mz * inv_fine_voxel));
                int32_t best_vid = -1;
                float best_fine_d2 = 1e30f;
                float4 active_line = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float active_line_dperp = 0.0f;
                if (fine_payload_idx != nullptr && fine_surfel_pos != nullptr) {
                    best_vid = query_nearest_surfel(
                        fine_table, fine_payload_idx, fine_surfel_pos, fine_mask,
                        fx, fy, fz, mx, my, mz, best_fine_d2, fine_solid);
                    if (best_vid >= 0) {
                        const float4 sp = fine_surfel_pos[best_vid];
                        // W2: Never treat a POROUS fine voxel (bars/foliage) as planar.
                        is_fine_porous = (fine_solid != nullptr && fine_solid[best_vid] == kSolidPorous);
                        const bool has_planar_nrm =
                            (!is_fine_porous && fine_surfel_nrm != nullptr &&
                             isfinite(fine_surfel_nrm[best_vid].w) && fine_surfel_nrm[best_vid].w >= 0.65f);
                        if (has_planar_nrm) {
                            const float4 sn = fine_surfel_nrm[best_vid];
                            const float an2 = sn.x * sn.x + sn.y * sn.y + sn.z * sn.z;
                            const float r_near_planar = fminf(fmaxf(1.20f * sp.w, 0.050f), 0.062f);
                            if (isfinite(an2) && an2 > 0.5f) {
                                const float inv_an = rsqrtf(an2);
                                const float dn = (mx - sp.x) * (sn.x * inv_an) +
                                                 (my - sp.y) * (sn.y * inv_an) +
                                                 (mz - sp.z) * (sn.z * inv_an);
                                const float d_tang2 = fmaxf(0.0f, best_fine_d2 - dn * dn);
                                // Allow in-plane split children to tile smoothly across LiDAR scanline
                                // gaps on asphalt roads and masonry (4.5-11.5cm tangential) while keeping
                                // out-of-plane normal thickness |dn| strictly clamped (<=5-6.2cm).
                                const float r_tang = fminf(fmaxf(1.30f * sp.w, 0.045f), 0.115f);
                                if (fabsf(dn) <= r_near_planar && d_tang2 <= r_tang * r_tang) {
                                    in_fine = true;
                                    abs_dn_planar = fabsf(dn);
                                    on_planar_surface = (abs_dn_planar <= 0.018f);
                                } else {
                                    best_vid = -1;
                                }
                            } else if (best_fine_d2 <= r_near_planar * r_near_planar) {
                                in_fine = true;
                            } else {
                                best_vid = -1;
                            }
                        } else if (is_fine_porous) {
                            // W2: Tight line envelope for 1D linear bars/poles (linearity >= 0.60),
                            // and tight 1.5-2.5cm radius for non-linear porous scrollwork/foliage.
                            const float4 ln = (fine_surfel_line != nullptr)
                                                  ? fine_surfel_line[best_vid]
                                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (ln.w > 0.0f) {
                                const float dx = mx - sp.x;
                                const float dy = my - sp.y;
                                const float dz = mz - sp.z;
                                const float d_along = dx * ln.x + dy * ln.y + dz * ln.z;
                                const float d_perp2 = fmaxf(0.0f, best_fine_d2 - d_along * d_along);
                                const float r_env = ln.w + 0.007f;
                                const float along_cap = fmaxf(1.25f * fine_voxel_size, 0.060f);
                                if (d_perp2 <= r_env * r_env && (raw_own_ok || fabsf(d_along) <= along_cap)) {
                                    in_fine = true;
                                    active_line = ln;
                                    active_line_dperp = sqrtf(d_perp2);
                                } else {
                                    best_vid = -1;
                                }
                            } else {
                                // Distinguish volumetric 3D foliage/clutter (>=2 non-linear porous
                                // neighbors in 3x3x3: hedges, ivy, bushes, bicycles) from isolated
                                // single-voxel silhouette tips (0-1 neighbors) so dense outer foliage
                                // stays intact without admitting overhanging bokeh splats into open air.
                                bool dummy_within = false;
                                porous_nb_count = count_volumetric_porous_neighbors(
                                    fine_table, fine_payload_idx, fine_surfel_pos, fine_solid, fine_surfel_line,
                                    fine_mask, fx, fy, fz, mx, my, mz, 0.0f, dummy_within);
                                const float r_near_porous =
                                    (porous_nb_count >= 2)
                                        ? fminf(fmaxf(1.35f * sp.w, 0.055f), 0.080f)
                                        : fminf(fmaxf(1.05f * sp.w, 0.032f), 0.055f);
                                if (raw_own_ok || best_fine_d2 <= r_near_porous * r_near_porous) {
                                    in_fine = true;
                                } else {
                                    best_vid = -1;
                                }
                            }
                        } else {
                            // Non-planar SOLID corner/vault/rosette/column arris admission (3.0-4.5cm)
                            // plus own raw-point immunity so carved stone details stay sharp without column smoke.
                            const float r_near_edge = fminf(fmaxf(0.95f * sp.w, 0.030f), 0.045f);
                            if (raw_own_ok || best_fine_d2 <= r_near_edge * r_near_edge) {
                                in_fine = true;
                            } else {
                                best_vid = -1;
                            }
                        }
                    } else if (raw_own_ok) {
                        in_fine = true;
                    }
                } else {
                    in_fine = voxel_hash_contains_3x3x3(fine_table, fine_mask, fx, fy, fz);
                }

                // W2 neighbor inheritance: if a bar/pole splat sits off-plane (>1.8cm) from an adjacent
                // solid pillar/wall whose centroid happened to win best_vid, inherit active_line from
                // the closest 3x3x3 porous linear bar voxel so W2 perpendicular clamping still fires.
                if (in_fine && active_line.w <= 0.0f && !on_planar_surface &&
                    fine_payload_idx != nullptr && fine_surfel_pos != nullptr &&
                    fine_surfel_line != nullptr && fine_solid != nullptr) {
                    float best_n_dperp2 = 1e30f;
                    float4 best_nln = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const float along_cap = fmaxf(1.25f * fine_voxel_size, 0.060f);
                    for (int32_t dz = -1; dz <= 1; ++dz) {
                        for (int32_t dy = -1; dy <= 1; ++dy) {
                            for (int32_t dx = -1; dx <= 1; ++dx) {
                                const int64_t slot = voxel_hash_lookup_slot(
                                    fine_table, fine_mask, pack_voxel_key(fx + dx, fy + dy, fz + dz));
                                if (slot < 0)
                                    continue;
                                const int32_t nvid = fine_payload_idx[slot];
                                if (nvid < 0 || fine_solid[nvid] != kSolidPorous)
                                    continue;
                                const float4 nln = fine_surfel_line[nvid];
                                if (nln.w <= 0.0f)
                                    continue;
                                const float4 nsp = fine_surfel_pos[nvid];
                                const float vx = mx - nsp.x;
                                const float vy = my - nsp.y;
                                const float vz = mz - nsp.z;
                                const float d_along = vx * nln.x + vy * nln.y + vz * nln.z;
                                if (fabsf(d_along) > along_cap)
                                    continue;
                                const float d_perp2 = fmaxf(0.0f, vx * vx + vy * vy + vz * vz - d_along * d_along);
                                const float r_env = nln.w + 0.007f;
                                if (d_perp2 <= r_env * r_env && d_perp2 < best_n_dperp2) {
                                    best_n_dperp2 = d_perp2;
                                    best_nln = nln;
                                }
                            }
                        }
                    }
                    if (best_nln.w > 0.0f) {
                        active_line = best_nln;
                        active_line_dperp = sqrtf(best_n_dperp2);
                        is_fine_porous = true;
                    }
                }

                if (in_fine && fine_solid != nullptr) {
                    const SolidPhiResult phi_res = eval_solid_phi(
                        fine_table, fine_payload_idx, fine_surfel_pos, fine_surfel_nrm, fine_solid,
                        fine_mask, inv_fine_voxel, fine_voxel_size, mx, my, mz);
                    const float solid_band_tol = fmaxf(0.025f, 0.50f * fine_voxel_size);
                    if (phi_res.on_corner || phi_res.within(solid_band_tol)) {
                        in_fine_solid_band = true;
                    }
                }
                if (in_fine && is_fine_porous) {
                    // Protect raw-supported foliage, 1D linear bars, and volumetric foliage
                    // (>=2 porous neighbors within 5.0cm) from per-step LOS X-ray self-carving,
                    // while leaving isolated empty-air overhang splats cleanly carved.
                    in_porous_core =
                        raw_own_ok ||
                        (active_line.w > 0.0f
                             ? (active_line_dperp <= active_line.w + 0.010f)
                             : (porous_nb_count >= 2 && best_fine_d2 <= 0.050f * 0.050f));
                }

                int32_t best_cid = -1;
                if (!in_fine) {
                    bool keep = false;
                    if (allow_distant_sky && shell_far_sky_r2 > 0.0f) {
                        const float dx = mx - shell_cx;
                        const float dy = my - shell_cy;
                        const float dz = mz - shell_cz;
                        if (dx * dx + dy * dy + dz * dz > shell_far_sky_r2) {
                            keep = true;
                            distant_sky_kept = true;
                        }
                    }
                    bool in_coarse_3x3x3 = false;
                    bool coarse_planar_off_plane = false;
                    if (!keep && !near_zone && coarse_table != nullptr && coarse_mask > 0) {
                        const int32_t cx = static_cast<int32_t>(floorf(mx * inv_coarse_voxel));
                        const int32_t cy = static_cast<int32_t>(floorf(my * inv_coarse_voxel));
                        const int32_t cz = static_cast<int32_t>(floorf(mz * inv_coarse_voxel));
                        in_coarse_3x3x3 = voxel_hash_contains_3x3x3(coarse_table, coarse_mask, cx, cy, cz);
                        if (coarse_payload_idx != nullptr && coarse_surfel_pos != nullptr) {
                            float best_c_d2 = 1e30f;
                            best_cid = query_nearest_surfel(
                                coarse_table, coarse_payload_idx, coarse_surfel_pos, coarse_mask,
                                cx, cy, cz, mx, my, mz, best_c_d2);
                            if (best_cid >= 0) {
                                const float4 cp = coarse_surfel_pos[best_cid];
                                const float c_w = cp.w;
                                const float r_coarse = mid_zone
                                                           ? fminf(fmaxf(1.75f * c_w, 0.24f), 0.45f)
                                                           : fminf(fmaxf(2.20f * c_w, 0.40f), 0.90f);
                                // P1: For planar coarse facades (coherence-weighted planarity >= 0.65),
                                // replace the 0.45-0.90m isotropic ball with a tight +-8..15cm planar slab
                                // so mid-air puffs hovering in front of sparse facades are killed.
                                bool used_planar_slab = false;
                                if (coarse_surfel_nrm != nullptr &&
                                    isfinite(coarse_surfel_nrm[best_cid].w) &&
                                    coarse_surfel_nrm[best_cid].w >= 0.65f) {
                                    const float4 cn = coarse_surfel_nrm[best_cid];
                                    const float cn2 = cn.x * cn.x + cn.y * cn.y + cn.z * cn.z;
                                    if (isfinite(cn2) && cn2 > 0.5f) {
                                        const float inv_cn = rsqrtf(cn2);
                                        const float dn = (mx - cp.x) * (cn.x * inv_cn) +
                                                         (my - cp.y) * (cn.y * inv_cn) +
                                                         (mz - cp.z) * (cn.z * inv_cn);
                                        const float d_tang2 = fmaxf(0.0f, best_c_d2 - dn * dn);
                                        const float dn_cap = fminf(fmaxf(0.60f * c_w, 0.08f), 0.15f);
                                        if (d_tang2 <= r_coarse * r_coarse) {
                                            if (fabsf(dn) <= dn_cap) {
                                                keep = true;
                                                near_coarse_surface = true;
                                                in_coarse_shell = true;
                                            } else if (mid_zone) {
                                                // P1: Kill mid-air puffs hovering 20-65cm directly in front of
                                                // a mid-zone (6-12m) vertical planar coarse facade without erasing
                                                // vehicles/curbs standing above horizontal planar roads, behind-wall
                                                // bushes, corner walkways, or sparse >12m far roofs.
                                                const bool is_horiz_ground =
                                                    has_up_axis &&
                                                    (fabsf((cn.x * inv_cn) * up_x + (cn.y * inv_cn) * up_y +
                                                           (cn.z * inv_cn) * up_z) >= 0.70f);
                                                const float puff_dn_min = fmaxf(dn_cap, 0.20f);
                                                const bool puff_band = !is_horiz_ground &&
                                                                       (oriented_normals ? (dn > puff_dn_min && dn <= 0.65f)
                                                                                         : (fabsf(dn) > puff_dn_min && fabsf(dn) <= 0.65f));
                                                if (puff_band) {
                                                    coarse_planar_off_plane = true;
                                                }
                                            }
                                        }
                                        used_planar_slab = true;
                                    }
                                }
                                if (!used_planar_slab) {
                                    keep = (best_c_d2 <= r_coarse * r_coarse);
                                    if (keep) {
                                        in_coarse_shell = true;
                                        if (best_c_d2 <= 0.25f * 0.25f) {
                                            near_coarse_surface = true;
                                        }
                                    }
                                }
                            }
                        } else {
                            keep = in_coarse_3x3x3;
                            if (keep) {
                                in_coarse_shell = true;
                            }
                        }
                    }
                    // Safe planar gap bridging in near/mid/roof zones (<= 35m from cameras):
                    // bridges dark fresco dropouts, 2nd-floor cornice/windowsill shadows, recessed
                    // tower windows, and high dormer-shadowed roof slopes strictly inside a +-3.5cm
                    // planar slab anchored by verified SOLID planes (validated by free-space sweep).
                    if (!keep && d_cam2 <= 35.0f * 35.0f && bridge_table != nullptr && bridge_mask > 0) {
                        if (eval_planar_bridge(bridge_table, bridge_payload_idx, bridge_surfel_pos, bridge_surfel_nrm,
                                               bridge_mask, inv_bridge_voxel, mx, my, mz,
                                               bridge_dn, bridge_nx, bridge_ny, bridge_nz)) {
                            keep = true;
                            bridge_candidate = true;
                            on_planar_surface = true;
                            abs_dn_planar = fabsf(bridge_dn);
                        }
                    }
                    // Visual-only Zone-B support hash (0.25m voxels from SLAM visual landmarks &
                    // in-trainer multi-view seeder): safely opens the 6-12m moat, sparse coarse-edge
                    // transition, and steep roofs >35 deg ONLY where multi-view verified non-sky
                    // structure exists, without admitting an outer fog dome.
                    if (!keep && !near_zone && visual_table != nullptr && visual_mask > 0) {
                        const int32_t vx = static_cast<int32_t>(floorf(mx * inv_coarse_voxel));
                        const int32_t vy = static_cast<int32_t>(floorf(my * inv_coarse_voxel));
                        const int32_t vz = static_cast<int32_t>(floorf(mz * inv_coarse_voxel));
                        if (voxel_hash_contains_3x3x3(visual_table, visual_mask, vx, vy, vz)) {
                            keep = true;
                            beyond = true;
                            visually_supported = true;
                        }
                    }
                    // Zone B (real 3D beyond near-field LiDAR): seamlessly open beyond near_field_radius (6m)
                    // in unmeasured sparse-LiDAR gaps (excluding off-plane puffs hovering directly in front of
                    // a planar coarse facade) so street ends, opposite facades, sloped embankments, and grazing-angle
                    // roads never hit a 6-12m kill moat, while elevation gating ([-55, +38 deg]), angular scale cap,
                    // LOS carving, and free-space sweeps prevent outer sky fog domes or deep underground ghosts.
                    if (!keep && !near_zone && !coarse_planar_off_plane) {
                        bool zone_b_elev_ok = true;
                        if (!allow_distant_sky && has_up_axis) {
                            const float el_sin =
                                ((mx - near_cx) * up_x + (my - near_cy) * up_y + (mz - near_cz) * up_z) *
                                rsqrtf(fmaxf(d_cam2, 1e-6f));
                            zone_b_elev_ok = (el_sin >= -0.82f && el_sin <= 0.62f);
                        }
                        if (zone_b_elev_ok) {
                            keep = true;
                            beyond = true;
                        }
                    }
                    // Bounded near-zone LiDAR shadow & specular/grazing ground-dropout admission:
                    // (a) Volumetric porous foliage shadow (<= 0.60m behind >=2 non-linear porous voxels,
                    //     excluding 1D linear bars/poles).
                    // (b) Solid-occluder LiDAR shadow (behind a measured SOLID parapet/wall/sill/frame
                    //     between the splat and the nearest LiDAR camera anchor, up to 3.5m behind).
                    // (c) Below-camera ground/water/cobblestone dropout (strictly downward >10 deg below
                    //     the nearest camera, el_sin <= -0.18, near coarse LiDAR context, never eye-level
                    //     open-air smoke).
                    // Transient sky-see-through voxels and off-plane front-of-wall puffs are strictly excluded.
                    bool own_is_transient = false;
                    if (fine_solid != nullptr && fine_payload_idx != nullptr) {
                        const int64_t own_slot =
                            voxel_hash_lookup_slot(fine_table, fine_mask, pack_voxel_key(fx, fy, fz));
                        if (own_slot >= 0) {
                            const int32_t own_vid = fine_payload_idx[own_slot];
                            if (own_vid >= 0 && fine_solid[own_vid] == kSolidTransient)
                                own_is_transient = true;
                        }
                    }
                    if (!keep && near_zone && !own_is_transient && !coarse_planar_off_plane &&
                        fine_payload_idx != nullptr && fine_surfel_pos != nullptr &&
                        fine_solid != nullptr && d_cam2 > 0.04f) {
                        const float d_cam = sqrtf(d_cam2);
                        const float max_ivy_march = fminf(0.60f, 0.5f * d_cam);
                        const float max_solid_march = fminf(1.50f, fmaxf(0.0f, d_cam - 0.25f));
                        const float step_len = fmaxf(0.5f * fine_voxel_size, 0.025f);
                        const float inv_d = 1.0f / d_cam;
                        const float dir_x = (near_cx - mx) * inv_d;
                        const float dir_y = (near_cy - my) * inv_d;
                        const float dir_z = (near_cz - mz) * inv_d;
                        for (float s = step_len; s <= max_solid_march; s += step_len) {
                            const float qx = mx + s * dir_x;
                            const float qy = my + s * dir_y;
                            const float qz = mz + s * dir_z;
                            const int32_t qix = static_cast<int32_t>(floorf(qx * inv_fine_voxel));
                            const int32_t qiy = static_cast<int32_t>(floorf(qy * inv_fine_voxel));
                            const int32_t qiz = static_cast<int32_t>(floorf(qz * inv_fine_voxel));
                            const int64_t qslot =
                                voxel_hash_lookup_slot(fine_table, fine_mask, pack_voxel_key(qix, qiy, qiz));
                            if (qslot < 0)
                                continue;
                            const int32_t qvid = fine_payload_idx[qslot];
                            if (qvid < 0)
                                continue;
                            const uint8_t qstate = fine_solid[qvid];
                            if (qstate >= kSolidPlanarPos && qstate <= kSolidCorner && s >= 0.12f) {
                                keep = true;
                                near_shadow_kept = true;
                                break;
                            }
                            if (s <= max_ivy_march && qstate == kSolidPorous) {
                                if (fine_surfel_line != nullptr && fine_surfel_line[qvid].w > 0.0f)
                                    continue;
                                bool dummy_w = false;
                                const int qnb = count_volumetric_porous_neighbors(
                                    fine_table, fine_payload_idx, fine_surfel_pos, fine_solid, fine_surfel_line,
                                    fine_mask, qix, qiy, qiz, qx, qy, qz, 0.0f, dummy_w);
                                if (qnb >= 2) {
                                    keep = true;
                                    ivy_shadow_kept = true;
                                    break;
                                }
                            }
                        }
                    }
                    // Detect translucent mist/haze hovering 10-65cm directly above measured non-porous
                    // horizontal LiDAR ground (e.g. operator-feet mask shadow over grass). Water puddles
                    // have no solid LiDAR ground underneath, grass blades sit inside in_fine/<=10cm, and
                    // opaque objects/bushes have raw_op >= logit(0.70) or kSolidPorous/in_fine support.
                    bool ground_hover_puff = false;
                    if (!keep && near_zone && !own_is_transient && !coarse_planar_off_plane &&
                        has_up_axis && !raw_own_ok && raw_op < 0.847298f &&
                        fine_payload_idx != nullptr && fine_surfel_pos != nullptr &&
                        fine_surfel_nrm != nullptr && fine_solid != nullptr) {
                        const float max_gtang = fmaxf(1.5f * fine_voxel_size, 0.16f);
                        const float max_gtang2 = max_gtang * max_gtang;
                        constexpr float kGroundProbeSteps[5] = {0.12f, 0.22f, 0.34f, 0.46f, 0.58f};
                        for (int s_idx = 0; s_idx < 5 && !ground_hover_puff; ++s_idx) {
                            const float step = kGroundProbeSteps[s_idx];
                            const float qx = mx - step * up_x;
                            const float qy = my - step * up_y;
                            const float qz = mz - step * up_z;
                            const int32_t qix = static_cast<int32_t>(floorf(qx * inv_fine_voxel));
                            const int32_t qiy = static_cast<int32_t>(floorf(qy * inv_fine_voxel));
                            const int32_t qiz = static_cast<int32_t>(floorf(qz * inv_fine_voxel));
                            const int64_t gslot =
                                voxel_hash_lookup_slot(fine_table, fine_mask, pack_voxel_key(qix, qiy, qiz));
                            if (gslot < 0)
                                continue;
                            const int32_t gvid = fine_payload_idx[gslot];
                            if (gvid < 0 || fine_solid[gvid] == kSolidPorous ||
                                fine_solid[gvid] == kSolidTransient)
                                continue;
                            const float4 gn = fine_surfel_nrm[gvid];
                            const float gn2 = gn.x * gn.x + gn.y * gn.y + gn.z * gn.z;
                            if (!isfinite(gn2) || gn2 <= 0.5f)
                                continue;
                            const float inv_gn = rsqrtf(gn2);
                            const float gdot_up = fabsf((gn.x * up_x + gn.y * up_y + gn.z * up_z) * inv_gn);
                            if (gdot_up < 0.65f)
                                continue;
                            const float4 gp = fine_surfel_pos[gvid];
                            const float vx = mx - gp.x;
                            const float vy = my - gp.y;
                            const float vz = mz - gp.z;
                            const float h_up = vx * up_x + vy * up_y + vz * up_z;
                            if (h_up > 0.10f && h_up <= 0.65f) {
                                const float d_horiz2 = fmaxf(0.0f, vx * vx + vy * vy + vz * vz - h_up * h_up);
                                if (d_horiz2 <= max_gtang2) {
                                    ground_hover_puff = true;
                                }
                            }
                        }
                    }
                    if (!keep && near_zone && !own_is_transient && !coarse_planar_off_plane &&
                        !ground_hover_puff && has_up_axis && d_cam2 >= 1.0f) {
                        const float el_sin =
                            ((mx - near_cx) * up_x + (my - near_cy) * up_y + (mz - near_cz) * up_z) *
                            rsqrtf(d_cam2);
                        if (el_sin <= -0.18f && el_sin >= -0.98f) {
                            // Below-camera water / dark-ground LiDAR dropout (>10 deg below
                            // camera, outside the 1m camera corridor). Translucent puffs hovering
                            // 10-65cm above measured solid ground are excluded via ground_hover_puff.
                            keep = true;
                            near_shadow_kept = true;
                        }
                    }
                    if (!keep && near_zone && !own_is_transient && !coarse_planar_off_plane &&
                        !ground_hover_puff && visual_table != nullptr && visual_mask > 0) {
                        const int32_t vx = static_cast<int32_t>(floorf(mx * inv_coarse_voxel));
                        const int32_t vy = static_cast<int32_t>(floorf(my * inv_coarse_voxel));
                        const int32_t vz = static_cast<int32_t>(floorf(mz * inv_coarse_voxel));
                        if (voxel_hash_contains_3x3x3(visual_table, visual_mask, vx, vy, vz)) {
                            keep = true;
                            near_shadow_kept = true;
                        }
                    }
                    if (!keep) {
                        if (!floater_only_mode || own_is_transient || coarse_planar_off_plane) {
                            kill = true;
                        } else {
                            // Phase 2 floater-only release: keep unmeasured surfaces (water, glass,
                            // dark stone, overhangs) while still hard-killing mid-air puffs hovering
                            // 12-65cm directly in front of a measured non-horizontal planar wall or
                            // translucent ground-hover mist 10-65cm above measured horizontal ground.
                            bool fine_front_puff = ground_hover_puff;
                            if (near_zone && !raw_own_ok && fine_payload_idx != nullptr &&
                                fine_surfel_pos != nullptr && fine_surfel_nrm != nullptr &&
                                fine_solid != nullptr) {
                                const float max_tang = fmaxf(1.5f * fine_voxel_size, 0.15f);
                                const float max_tang2 = max_tang * max_tang;
                                for (int32_t dz = -1; dz <= 1 && !fine_front_puff; ++dz) {
                                    for (int32_t dy = -1; dy <= 1 && !fine_front_puff; ++dy) {
                                        for (int32_t dx = -1; dx <= 1; ++dx) {
                                            const int64_t slot = voxel_hash_lookup_slot(
                                                fine_table, fine_mask, pack_voxel_key(fx + dx, fy + dy, fz + dz));
                                            if (slot < 0)
                                                continue;
                                            const int32_t vid = fine_payload_idx[slot];
                                            if (vid < 0 || fine_solid[vid] == kSolidPorous ||
                                                fine_solid[vid] == kSolidTransient)
                                                continue;
                                            const float4 fn = fine_surfel_nrm[vid];
                                            if (!isfinite(fn.w) || fn.w < 0.70f)
                                                continue;
                                            const float fn2 = fn.x * fn.x + fn.y * fn.y + fn.z * fn.z;
                                            if (!isfinite(fn2) || fn2 <= 0.5f)
                                                continue;
                                            const float inv_fn = rsqrtf(fn2);
                                            const float nx = fn.x * inv_fn;
                                            const float ny = fn.y * inv_fn;
                                            const float nz = fn.z * inv_fn;
                                            if (has_up_axis &&
                                                fabsf(nx * up_x + ny * up_y + nz * up_z) >= 0.70f)
                                                continue;
                                            const float4 fp = fine_surfel_pos[vid];
                                            const float vx = mx - fp.x;
                                            const float vy = my - fp.y;
                                            const float vz = mz - fp.z;
                                            const float dn = vx * nx + vy * ny + vz * nz;
                                            const float puff_dn = oriented_normals ? dn : fabsf(dn);
                                            if (puff_dn > 0.12f && puff_dn <= 0.65f) {
                                                const float d_tang2 =
                                                    fmaxf(0.0f, vx * vx + vy * vy + vz * vz - dn * dn);
                                                if (d_tang2 <= max_tang2) {
                                                    fine_front_puff = true;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (!fine_front_puff && near_zone && !raw_own_ok &&
                                coarse_table != nullptr && coarse_mask > 0 &&
                                coarse_payload_idx != nullptr && coarse_surfel_pos != nullptr &&
                                coarse_surfel_nrm != nullptr) {
                                const int32_t cx = static_cast<int32_t>(floorf(mx * inv_coarse_voxel));
                                const int32_t cy = static_cast<int32_t>(floorf(my * inv_coarse_voxel));
                                const int32_t cz = static_cast<int32_t>(floorf(mz * inv_coarse_voxel));
                                float best_near_cd2 = 1e30f;
                                const int32_t ncid = query_nearest_surfel(
                                    coarse_table, coarse_payload_idx, coarse_surfel_pos, coarse_mask,
                                    cx, cy, cz, mx, my, mz, best_near_cd2);
                                if (ncid >= 0 && isfinite(coarse_surfel_nrm[ncid].w) &&
                                    coarse_surfel_nrm[ncid].w >= 0.70f) {
                                    const float4 cn = coarse_surfel_nrm[ncid];
                                    const float cn2 = cn.x * cn.x + cn.y * cn.y + cn.z * cn.z;
                                    if (isfinite(cn2) && cn2 > 0.5f) {
                                        const float inv_cn = rsqrtf(cn2);
                                        const float nx = cn.x * inv_cn;
                                        const float ny = cn.y * inv_cn;
                                        const float nz = cn.z * inv_cn;
                                        const bool is_horiz =
                                            has_up_axis &&
                                            fabsf(nx * up_x + ny * up_y + nz * up_z) >= 0.70f;
                                        if (!is_horiz) {
                                            const float4 cp = coarse_surfel_pos[ncid];
                                            const float dn = (mx - cp.x) * nx + (my - cp.y) * ny + (mz - cp.z) * nz;
                                            const float puff_dn = oriented_normals ? dn : fabsf(dn);
                                            const float d_tang2 = fmaxf(0.0f, best_near_cd2 - dn * dn);
                                            const float max_ctang = fmaxf(1.25f * coarse_voxel_size, 0.35f);
                                            if (puff_dn > 0.14f && puff_dn <= 0.65f &&
                                                d_tang2 <= max_ctang * max_ctang) {
                                                fine_front_puff = true;
                                            }
                                        }
                                    }
                                }
                            }
                            if (fine_front_puff) {
                                kill = true;
                            } else {
                                beyond = true;
                            }
                        }
                    }
                }

                if (!floater_only_mode && !kill && (ivy_shadow_kept || near_shadow_kept)) {
                    if (scaling_raw != nullptr) {
                        const float d_cam = sqrtf(fmaxf(d_cam2, 1.0f));
                        const float shadow_cap = ivy_shadow_kept
                                                     ? fminf(fmaxf(zone_b_ang_cap * d_cam, 0.025f), 0.060f)
                                                     : fminf(fmaxf(zone_b_ang_cap * d_cam, 0.035f), 0.140f);
                        const float log_shadow_cap = logf(shadow_cap);
                        for (int a = 0; a < 3; ++a) {
                            const float ls = scaling_raw[i * 3 + a];
                            if (isfinite(ls) && ls > log_shadow_cap) {
                                scaling_raw[i * 3 + a] = log_shadow_cap;
                                scale_clamped_mask |= (1u << a);
                            }
                        }
                    }
                } else if (!floater_only_mode && !kill && bridge_candidate) {
                    // Planar bridge projection: keep within +-2.5cm of the bridged wall plane,
                    // cap tangent scale at full wall_cap (no polka dots), and align normal inside 25 deg.
                    const float wall_cap = fminf(fmaxf(1.75f * fine_voxel_size, 0.095f), 0.108f);
                    if (scaling_raw != nullptr) {
                        const float log_wall_cap = logf(wall_cap);
                        for (int a = 0; a < 3; ++a) {
                            const float ls = scaling_raw[i * 3 + a];
                            if (isfinite(ls) && ls > log_wall_cap) {
                                scaling_raw[i * 3 + a] = log_wall_cap;
                                scale_clamped_mask |= (1u << a);
                            }
                        }
                    }
                    if (project_surface && fabsf(bridge_dn) > 0.025f) {
                        const float shift = bridge_dn - copysignf(0.025f, bridge_dn);
                        mx -= shift * bridge_nx;
                        my -= shift * bridge_ny;
                        mz -= shift * bridge_nz;
                        means[i * 3 + 0] = mx;
                        means[i * 3 + 1] = my;
                        means[i * 3 + 2] = mz;
                        means_clamped = true;
                        means_nx = bridge_nx;
                        means_ny = bridge_ny;
                        means_nz = bridge_nz;
                    }
                } else if (!floater_only_mode && !kill && near_zone && in_fine) {
                    const bool raw_ok = has_raw_subvoxel_support(
                        fine_table, fine_payload_idx, fine_subvoxel_mask, fine_mask, inv_fine_voxel, mx, my, mz);
                    // 1) Near-field smooth Euclidean overhang shrink + strict off-surface smoke scale cap:
                    //    On-surface splats (raw_ok, planar surface, or verified solid-band corners/vaults/sills)
                    //    keep full wall_cap (9.5-10.8cm) for seamless masonry; genuinely off-surface non-solid
                    //    floaters remain capped at 1.8-2.5cm so they never inflate into mid-air arch smoke.
                    if (scaling_raw != nullptr && rotations_raw != nullptr) {
                        const float ls0 = scaling_raw[i * 3 + 0];
                        const float ls1 = scaling_raw[i * 3 + 1];
                        const float ls2 = scaling_raw[i * 3 + 2];
                        const float max_ls = fmaxf(ls0, fmaxf(ls1, ls2));
                        const float edge_cap = fminf(fmaxf(0.38f * fine_voxel_size, 0.015f), 0.025f);
                        const float sp_w_ref =
                            (best_vid >= 0 && fine_surfel_pos != nullptr)
                                ? fine_surfel_pos[best_vid].w
                                : fine_voxel_size;
                        const bool is_volumetric_porous = is_fine_porous && active_line.w <= 0.0f;
                        const bool is_below_camera_ground =
                            has_up_axis && d_cam2 >= 1.0f &&
                            (((mx - near_cx) * up_x + (my - near_cy) * up_y + (mz - near_cz) * up_z) *
                             rsqrtf(d_cam2)) <= -0.18f;
                        const float wall_cap =
                            is_volumetric_porous
                                ? (raw_ok
                                       ? fminf(fmaxf(1.35f * fine_voxel_size, 0.075f), 0.095f)
                                       : fminf(fmaxf(1.05f * fine_voxel_size, 0.055f), 0.075f))
                                : ((raw_ok || on_planar_surface || in_fine_solid_band || is_below_camera_ground)
                                       ? fminf(fmaxf(1.75f * fine_voxel_size, 0.095f), 0.108f)
                                       : fminf(fmaxf(0.55f * sp_w_ref, 0.018f), 0.025f));
                        const bool skip_endpoint_shrink = is_volumetric_porous || is_below_camera_ground;
                        const float s_floor = fminf(wall_cap, fmaxf(0.55f * sp_w_ref, edge_cap));
                        float gate_floor = s_floor;
                        if (active_line.w > 0.0f) {
                            const float r_allow = fmaxf(0.003f, (active_line.w + 0.007f) - active_line_dperp);
                            gate_floor = fminf(gate_floor, fmaxf(0.003f, r_allow / 2.5f));
                        }
                        const float log_floor = logf(gate_floor);
                        if (isfinite(max_ls) && max_ls > log_floor) {
                            float qw = rotations_raw[i * 4 + 0];
                            float qx = rotations_raw[i * 4 + 1];
                            float qy = rotations_raw[i * 4 + 2];
                            float qz = rotations_raw[i * 4 + 3];
                            const float qn2 = qw * qw + qx * qx + qy * qy + qz * qz;
                            if (isfinite(qn2) && qn2 > 1e-12f) {
                                const float inv_q = rsqrtf(qn2);
                                qw *= inv_q;
                                qx *= inv_q;
                                qy *= inv_q;
                                qz *= inv_q;
                                const float axes[3][3] = {
                                    {1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy + qw * qz), 2.0f * (qx * qz - qw * qy)},
                                    {2.0f * (qx * qy - qw * qz), 1.0f - 2.0f * (qx * qx + qz * qz), 2.0f * (qy * qz + qw * qx)},
                                    {2.0f * (qx * qz + qw * qy), 2.0f * (qy * qz - qw * qx), 1.0f - 2.0f * (qx * qx + qy * qy)}};
                                const float r_end = fminf(
                                    fmaxf(fmaxf(1.20f * fine_voxel_size, 1.45f * sp_w_ref), 0.045f), 0.065f);
                                const float r_end2 = r_end * r_end;
                                const float lscales[3] = {ls0, ls1, ls2};
                                const bool use_euclid_end = (fine_payload_idx != nullptr && fine_surfel_pos != nullptr);
                                auto endpoints_in = [&](const int a, const float s_try) -> bool {
                                    const float ext = 2.5f * s_try;
                                    const float ax = axes[a][0] * ext;
                                    const float ay = axes[a][1] * ext;
                                    const float az = axes[a][2] * ext;
                                    const bool check_mid = (is_fine_porous && s_try > 0.025f);
                                    if (use_euclid_end) {
                                        const bool tips =
                                            fine_surfel_within_radius(
                                                fine_table, fine_payload_idx, fine_surfel_pos, fine_mask,
                                                inv_fine_voxel, mx + ax, my + ay, mz + az, r_end2, fine_solid) &&
                                            fine_surfel_within_radius(
                                                fine_table, fine_payload_idx, fine_surfel_pos, fine_mask,
                                                inv_fine_voxel, mx - ax, my - ay, mz - az, r_end2, fine_solid);
                                        if (!tips || !check_mid)
                                            return tips;
                                        // Midpoint check prevents a porous splat from bridging 10cm across empty air
                                        // between two adjacent wrought-iron bars.
                                        return fine_surfel_within_radius(
                                                   fine_table, fine_payload_idx, fine_surfel_pos, fine_mask,
                                                   inv_fine_voxel, mx + 0.5f * ax, my + 0.5f * ay, mz + 0.5f * az, r_end2,
                                                   fine_solid) &&
                                               fine_surfel_within_radius(
                                                   fine_table, fine_payload_idx, fine_surfel_pos, fine_mask,
                                                   inv_fine_voxel, mx - 0.5f * ax, my - 0.5f * ay, mz - 0.5f * az, r_end2,
                                                   fine_solid);
                                    }
                                    return voxel_hash_contains_3x3x3(
                                               fine_table, fine_mask,
                                               static_cast<int32_t>(floorf((mx + ax) * inv_fine_voxel)),
                                               static_cast<int32_t>(floorf((my + ay) * inv_fine_voxel)),
                                               static_cast<int32_t>(floorf((mz + az) * inv_fine_voxel))) &&
                                           voxel_hash_contains_3x3x3(
                                               fine_table, fine_mask,
                                               static_cast<int32_t>(floorf((mx - ax) * inv_fine_voxel)),
                                               static_cast<int32_t>(floorf((my - ay) * inv_fine_voxel)),
                                               static_cast<int32_t>(floorf((mz - az) * inv_fine_voxel)));
                                };
                                for (int a = 0; a < 3; ++a) {
                                    const float ls = lscales[a];
                                    if (!isfinite(ls))
                                        continue;
                                    const float s_orig = expf(fminf(ls, 4.0f));
                                    float s_cap_axis = wall_cap;
                                    float s_floor_axis = s_floor;
                                    // W2: Clamp perpendicular half-extent on 1D linear bar/pole voxels
                                    // while leaving extent along the bar unconstrained.
                                    if (active_line.w > 0.0f) {
                                        const float dot_a =
                                            axes[a][0] * active_line.x +
                                            axes[a][1] * active_line.y +
                                            axes[a][2] * active_line.z;
                                        const float u_perp = sqrtf(fmaxf(0.0f, 1.0f - dot_a * dot_a));
                                        if (u_perp > 1e-3f) {
                                            const float r_allow =
                                                fmaxf(0.003f, (active_line.w + 0.007f) - active_line_dperp);
                                            const float s_perp_cap = fmaxf(0.003f, r_allow / (2.5f * u_perp));
                                            s_cap_axis = fminf(s_cap_axis, s_perp_cap);
                                            s_floor_axis = fminf(s_floor_axis, s_perp_cap);
                                        }
                                    }
                                    if (s_orig <= s_floor_axis && s_orig <= s_cap_axis)
                                        continue;
                                    float s_try = fminf(s_orig, s_cap_axis);
                                    bool shrunk = (s_try < s_orig);
                                    if (!skip_endpoint_shrink && s_try > s_floor_axis && !endpoints_in(a, s_try)) {
                                        shrunk = true;
                                        bool ok = false;
                                        for (int k = 0; k < 4; ++k) {
                                            s_try = fmaxf(0.5f * s_try, s_floor_axis);
                                            if (s_try <= s_floor_axis * 1.001f || endpoints_in(a, s_try)) {
                                                ok = true;
                                                break;
                                            }
                                        }
                                        if (!ok) {
                                            s_try = s_floor_axis;
                                        }
                                    }
                                    if (shrunk) {
                                        scaling_raw[i * 3 + a] = logf(fmaxf(s_try, 0.002f));
                                        scale_clamped_mask |= (1u << a);
                                    }
                                }
                            }
                        }
                    }

                    // 2) GPU LidarSurfelField planar normal-offset projection + planarity-adaptive normal cone clamp.
                    //    Gated by !is_fine_porous and coherence-weighted planarity >= 0.65 so iron bars,
                    //    corners, and leafy foliage stay untouched.
                    if (project_surface && !is_fine_porous && best_vid >= 0 && fine_surfel_nrm != nullptr) {
                        const float4 sp = fine_surfel_pos[best_vid];
                        const float4 sn = fine_surfel_nrm[best_vid];
                        const float plan = sn.w;
                        if (isfinite(plan) && plan >= 0.65f) {
                            float anx = sn.x;
                            float any = sn.y;
                            float anz = sn.z;
                            const float an2 = anx * anx + any * any + anz * anz;
                            if (isfinite(an2) && an2 > 0.5f) {
                                const float inv_an = rsqrtf(an2);
                                anx *= inv_an;
                                any *= inv_an;
                                anz *= inv_an;

                                // A. Clamp signed normal offset: tight outward tau_out (1.2-1.8cm) when
                                //    oriented & lacking 4x4x4 raw LiDAR support (kills front-of-wall fringe),
                                //    while keeping ±2.2-3.6cm inward/raw tolerance for Livox SLAM range drift.
                                const float dn = (mx - sp.x) * anx + (my - sp.y) * any + (mz - sp.z) * anz;
                                const float tau = (oriented_normals && !raw_ok && dn > 0.0f)
                                                      ? fminf(fmaxf(0.45f * sp.w, 0.012f), 0.018f)
                                                      : fminf(fmaxf(0.70f * sp.w, 0.022f), 0.036f);
                                if (isfinite(dn) && fabsf(dn) > tau) {
                                    const float shift = dn - copysignf(tau, dn);
                                    mx -= shift * anx;
                                    my -= shift * any;
                                    mz -= shift * anz;
                                    means[i * 3 + 0] = mx;
                                    means[i * 3 + 1] = my;
                                    means[i * 3 + 2] = mz;
                                    means_clamped = true;
                                    means_nx = anx;
                                    means_ny = any;
                                    means_nz = anz;
                                }

                                // B. Clamp thin-axis normal inside planarity-adaptive cone [40 deg -> 12 deg].
                                if (scaling_raw != nullptr && rotations_raw != nullptr) {
                                    const float ls0 = scaling_raw[i * 3 + 0];
                                    const float ls1 = scaling_raw[i * 3 + 1];
                                    const float ls2 = scaling_raw[i * 3 + 2];
                                    int min_ax = 0;
                                    if (ls1 < ls0 && ls1 <= ls2)
                                        min_ax = 1;
                                    else if (ls2 < ls0 && ls2 < ls1)
                                        min_ax = 2;

                                    float qw = rotations_raw[i * 4 + 0];
                                    float qx = rotations_raw[i * 4 + 1];
                                    float qy = rotations_raw[i * 4 + 2];
                                    float qz = rotations_raw[i * 4 + 3];
                                    const float qn2 = qw * qw + qx * qx + qy * qy + qz * qz;
                                    if (isfinite(qn2) && qn2 > 1e-12f) {
                                        const float q_norm = sqrtf(qn2);
                                        const float inv_q = 1.0f / q_norm;
                                        qw *= inv_q;
                                        qx *= inv_q;
                                        qy *= inv_q;
                                        qz *= inv_q;
                                        float gnx, gny, gnz;
                                        if (min_ax == 0) {
                                            gnx = 1.0f - 2.0f * (qy * qy + qz * qz);
                                            gny = 2.0f * (qx * qy + qw * qz);
                                            gnz = 2.0f * (qx * qz - qw * qy);
                                        } else if (min_ax == 1) {
                                            gnx = 2.0f * (qx * qy - qw * qz);
                                            gny = 1.0f - 2.0f * (qx * qx + qz * qz);
                                            gnz = 2.0f * (qy * qz + qw * qx);
                                        } else {
                                            gnx = 2.0f * (qx * qz + qw * qy);
                                            gny = 2.0f * (qy * qz - qw * qx);
                                            gnz = 1.0f - 2.0f * (qx * qx + qy * qy);
                                        }
                                        float dot_ga = gnx * anx + gny * any + gnz * anz;
                                        if (dot_ga < 0.0f) {
                                            anx = -anx;
                                            any = -any;
                                            anz = -anz;
                                            dot_ga = -dot_ga;
                                        }
                                        const float pt = fminf(1.0f, fmaxf(0.0f, (plan - 0.65f) / 0.25f));
                                        const float ps = pt * pt * (3.0f - 2.0f * pt);
                                        constexpr float kDegToRad = 0.01745329252f;
                                        const float theta_max = (40.0f - 28.0f * ps) * kDegToRad;
                                        if (dot_ga < cosf(theta_max)) {
                                            const float theta = acosf(fminf(1.0f, fmaxf(-1.0f, dot_ga)));
                                            const float delta = theta - theta_max;
                                            float ux = gny * anz - gnz * any;
                                            float uy = gnz * anx - gnx * anz;
                                            float uz = gnx * any - gny * anx;
                                            const float u2 = ux * ux + uy * uy + uz * uz;
                                            if (u2 > 1e-12f) {
                                                const float inv_u = rsqrtf(u2);
                                                ux *= inv_u;
                                                uy *= inv_u;
                                                uz *= inv_u;
                                                const float half = 0.5f * delta;
                                                const float dw = cosf(half);
                                                const float ds = sinf(half);
                                                const float dx = ux * ds;
                                                const float dy = uy * ds;
                                                const float dz = uz * ds;
                                                const float nw = dw * qw - dx * qx - dy * qy - dz * qz;
                                                const float nx = dw * qx + dx * qw + dy * qz - dz * qy;
                                                const float ny = dw * qy - dx * qz + dy * qw + dz * qx;
                                                const float nz = dw * qz + dx * qy - dy * qx + dz * qw;
                                                const float nn2 = nw * nw + nx * nx + ny * ny + nz * nz;
                                                if (isfinite(nn2) && nn2 > 1e-12f) {
                                                    const float scale_q = rsqrtf(nn2);
                                                    rotations_raw[i * 4 + 0] = nw * scale_q;
                                                    rotations_raw[i * 4 + 1] = nx * scale_q;
                                                    rotations_raw[i * 4 + 2] = ny * scale_q;
                                                    rotations_raw[i * 4 + 3] = nz * scale_q;
                                                    rot_clamped = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 2b) Secondary 3x3x3 front-of-planar-wall fringe check for non-raw-supported splats
                    //     whose nearest voxel was non-planar (e.g. parapet ledge edge or column base beside wall).
                    //     Exempt verified dense volumetric foliage/bicycles (in_porous_core) and 1D linear bars
                    //     standing in front of walls, while still carving parapet-ledge and column-base fringe.
                    if (!kill && project_surface && oriented_normals && !raw_ok && !in_porous_core &&
                        active_line.w <= 0.0f &&
                        fine_payload_idx != nullptr && fine_surfel_pos != nullptr && fine_surfel_nrm != nullptr) {
                        const float max_tang2 = (0.85f * fine_voxel_size) * (0.85f * fine_voxel_size);
                        float worst_dn = 0.0f;
                        float worst_nx = 0.0f, worst_ny = 0.0f, worst_nz = 0.0f;
                        for (int32_t dz = -1; dz <= 1; ++dz) {
                            for (int32_t dy = -1; dy <= 1; ++dy) {
                                for (int32_t dx = -1; dx <= 1; ++dx) {
                                    const int64_t slot = voxel_hash_lookup_slot(
                                        fine_table, fine_mask, pack_voxel_key(fx + dx, fy + dy, fz + dz));
                                    if (slot < 0)
                                        continue;
                                    const int32_t nvid = fine_payload_idx[slot];
                                    if (nvid < 0)
                                        continue;
                                    const float4 nsn = fine_surfel_nrm[nvid];
                                    if (!isfinite(nsn.w) || nsn.w < 0.65f)
                                        continue;
                                    const float nn2 = nsn.x * nsn.x + nsn.y * nsn.y + nsn.z * nsn.z;
                                    if (!isfinite(nn2) || nn2 < 0.5f)
                                        continue;
                                    const float inv_nn = rsqrtf(nn2);
                                    const float nx = nsn.x * inv_nn;
                                    const float ny = nsn.y * inv_nn;
                                    const float nz = nsn.z * inv_nn;
                                    const float4 nsp = fine_surfel_pos[nvid];
                                    const float vx = mx - nsp.x;
                                    const float vy = my - nsp.y;
                                    const float vz = mz - nsp.z;
                                    const float dn = vx * nx + vy * ny + vz * nz;
                                    if (dn > 0.022f && dn <= 0.10f) {
                                        const float d_tang2 = fmaxf(0.0f, vx * vx + vy * vy + vz * vz - dn * dn);
                                        if (d_tang2 <= max_tang2 && dn > worst_dn) {
                                            worst_dn = dn;
                                            worst_nx = nx;
                                            worst_ny = ny;
                                            worst_nz = nz;
                                        }
                                    }
                                }
                            }
                        }
                        if (worst_dn > 0.045f) {
                            kill = true;
                        } else if (worst_dn > 0.022f) {
                            const float shift = worst_dn - 0.015f;
                            mx -= shift * worst_nx;
                            my -= shift * worst_ny;
                            mz -= shift * worst_nz;
                            means[i * 3 + 0] = mx;
                            means[i * 3 + 1] = my;
                            means[i * 3 + 2] = mz;
                            means_clamped = true;
                            means_nx = worst_nx;
                            means_ny = worst_ny;
                            means_nz = worst_nz;
                        }
                    }
                } else if (!kill && beyond && (!floater_only_mode || d_cam2 > mid_field_r2)) {
                    // Zone B screen-footprint anisotropic angular cap: bounds unanchored Zone-B splats
                    // proportionally to camera distance (~7 px angular footprint, <= 2.5m perp / 3.5m
                    // max axis) so distant 40-150m facades/trees keep natural scale without fog domes.
                    if (scaling_raw != nullptr && zone_b_ang_cap > 0.0f) {
                        const float d_cam = sqrtf(fmaxf(d_cam2, 1.0f));
                        const float max_s_perp = fminf(fmaxf(zone_b_ang_cap * d_cam, 0.015f), 2.50f);
                        const float inv_d = 1.0f / d_cam;
                        const float rdx = (mx - near_cx) * inv_d;
                        const float rdy = (my - near_cy) * inv_d;
                        const float rdz = (mz - near_cz) * inv_d;
                        bool have_rot = false;
                        float axes[3][3];
                        if (rotations_raw != nullptr) {
                            float qw = rotations_raw[i * 4 + 0];
                            float qx = rotations_raw[i * 4 + 1];
                            float qy = rotations_raw[i * 4 + 2];
                            float qz = rotations_raw[i * 4 + 3];
                            const float qn2 = qw * qw + qx * qx + qy * qy + qz * qz;
                            if (isfinite(qn2) && qn2 > 1e-12f) {
                                const float inv_q = rsqrtf(qn2);
                                qw *= inv_q;
                                qx *= inv_q;
                                qy *= inv_q;
                                qz *= inv_q;
                                axes[0][0] = 1.0f - 2.0f * (qy * qy + qz * qz);
                                axes[0][1] = 2.0f * (qx * qy + qw * qz);
                                axes[0][2] = 2.0f * (qx * qz - qw * qy);
                                axes[1][0] = 2.0f * (qx * qy - qw * qz);
                                axes[1][1] = 1.0f - 2.0f * (qx * qx + qz * qz);
                                axes[1][2] = 2.0f * (qy * qz + qw * qx);
                                axes[2][0] = 2.0f * (qx * qz + qw * qy);
                                axes[2][1] = 2.0f * (qy * qz - qw * qx);
                                axes[2][2] = 1.0f - 2.0f * (qx * qx + qy * qy);
                                have_rot = true;
                            }
                        }
                        for (int a = 0; a < 3; ++a) {
                            const float ls = scaling_raw[i * 3 + a];
                            float max_s_axis = max_s_perp;
                            if (have_rot) {
                                const float cos_r = fabsf(axes[a][0] * rdx + axes[a][1] * rdy + axes[a][2] * rdz);
                                const float sin_r = sqrtf(fmaxf(0.0f, 1.0f - cos_r * cos_r));
                                max_s_axis = fminf(max_s_perp / fmaxf(sin_r, 0.40f), 3.50f);
                            }
                            const float log_max_s = logf(max_s_axis);
                            if (isfinite(ls) && ls > log_max_s) {
                                scaling_raw[i * 3 + a] = log_max_s;
                                scale_clamped_mask |= (1u << a);
                            }
                        }
                    }
                } else if (!floater_only_mode && !kill && !near_zone && !distant_sky_kept &&
                           scaling_raw != nullptr && rotations_raw != nullptr &&
                           coarse_table != nullptr && coarse_mask > 0) {
                    // Mid/far-field smooth overhang shrink & max-scale clamp on LiDAR-anchored surfels:
                    // anchor s_ref to coarse voxel spacing (never fine 5cm spacing at 6-30m!) while
                    // keeping hard ceilings <= 0.48m so anchored street-end cars, walls, bushes, and
                    // roofs stay crisp and solid with zero bloated >50cm blobs.
                    const float ls0 = scaling_raw[i * 3 + 0];
                    const float ls1 = scaling_raw[i * 3 + 1];
                    const float ls2 = scaling_raw[i * 3 + 2];
                    const float max_ls = fmaxf(ls0, fmaxf(ls1, ls2));
                    const bool is_planar_far =
                        (best_vid >= 0 && fine_surfel_nrm != nullptr &&
                         isfinite(fine_surfel_nrm[best_vid].w) && fine_surfel_nrm[best_vid].w >= 0.65f) ||
                        (best_cid >= 0 && coarse_surfel_nrm != nullptr &&
                         isfinite(coarse_surfel_nrm[best_cid].w) && coarse_surfel_nrm[best_cid].w >= 0.65f);
                    const float s_ref =
                        (best_cid >= 0 && coarse_surfel_pos != nullptr)
                            ? fmaxf(coarse_surfel_pos[best_cid].w, coarse_voxel_size)
                            : coarse_voxel_size;
                    const float far_edge_cap = mid_zone
                                                   ? fminf(fmaxf(0.50f * s_ref, 0.065f), 0.140f)
                                                   : fminf(fmaxf(0.60f * s_ref, 0.085f), 0.160f);
                    const float far_wall_cap =
                        is_planar_far
                            ? (mid_zone ? fminf(fmaxf(2.00f * s_ref, 0.24f), 0.40f)
                                        : fminf(fmaxf(2.20f * s_ref, 0.32f), 0.48f))
                            : (mid_zone ? fminf(fmaxf(1.50f * s_ref, 0.18f), 0.28f)
                                        : fminf(fmaxf(1.80f * s_ref, 0.24f), 0.38f));
                    const float far_floor = fminf(far_wall_cap, fmaxf(0.55f * s_ref, far_edge_cap));
                    const float px_floor = fmaxf(0.003f, 0.0005f * sqrtf(fmaxf(d_cam2, 1.0f)));
                    float far_gate_floor = far_floor;
                    if (active_line.w > 0.0f) {
                        const float r_allow = fmaxf(px_floor, (active_line.w + 0.007f) - active_line_dperp);
                        far_gate_floor = fminf(far_gate_floor, fmaxf(px_floor, r_allow / 2.5f));
                    }
                    const float log_floor = logf(far_gate_floor);
                    if (isfinite(max_ls) && max_ls > log_floor) {
                        float qw = rotations_raw[i * 4 + 0];
                        float qx = rotations_raw[i * 4 + 1];
                        float qy = rotations_raw[i * 4 + 2];
                        float qz = rotations_raw[i * 4 + 3];
                        const float qn2 = qw * qw + qx * qx + qy * qy + qz * qz;
                        if (isfinite(qn2) && qn2 > 1e-12f) {
                            const float inv_q = rsqrtf(qn2);
                            qw *= inv_q;
                            qx *= inv_q;
                            qy *= inv_q;
                            qz *= inv_q;
                            const float axes[3][3] = {
                                {1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy + qw * qz), 2.0f * (qx * qz - qw * qy)},
                                {2.0f * (qx * qy - qw * qz), 1.0f - 2.0f * (qx * qx + qz * qz), 2.0f * (qy * qz + qw * qx)},
                                {2.0f * (qx * qz + qw * qy), 2.0f * (qy * qz - qw * qx), 1.0f - 2.0f * (qx * qx + qy * qy)}};
                            const float r_c_end = mid_zone
                                                      ? fminf(fmaxf(1.85f * s_ref, 0.30f), 0.50f)
                                                      : fminf(fmaxf(2.20f * s_ref, 0.45f), 0.80f);
                            const float r_c_end2 = r_c_end * r_c_end;
                            const bool use_euclid_coarse =
                                (coarse_payload_idx != nullptr && coarse_surfel_pos != nullptr);
                            const float lscales[3] = {ls0, ls1, ls2};
                            auto coarse_endpoints_in = [&](const int a, const float s_try) -> bool {
                                const float ext = 2.0f * s_try;
                                const float ax = axes[a][0] * ext;
                                const float ay = axes[a][1] * ext;
                                const float az = axes[a][2] * ext;
                                if (use_euclid_coarse) {
                                    return fine_surfel_within_radius(
                                               coarse_table, coarse_payload_idx, coarse_surfel_pos, coarse_mask,
                                               inv_coarse_voxel, mx + ax, my + ay, mz + az, r_c_end2) &&
                                           fine_surfel_within_radius(
                                               coarse_table, coarse_payload_idx, coarse_surfel_pos, coarse_mask,
                                               inv_coarse_voxel, mx - ax, my - ay, mz - az, r_c_end2);
                                }
                                return voxel_hash_contains_3x3x3(
                                           coarse_table, coarse_mask,
                                           static_cast<int32_t>(floorf((mx + ax) * inv_coarse_voxel)),
                                           static_cast<int32_t>(floorf((my + ay) * inv_coarse_voxel)),
                                           static_cast<int32_t>(floorf((mz + az) * inv_coarse_voxel))) &&
                                       voxel_hash_contains_3x3x3(
                                           coarse_table, coarse_mask,
                                           static_cast<int32_t>(floorf((mx - ax) * inv_coarse_voxel)),
                                           static_cast<int32_t>(floorf((my - ay) * inv_coarse_voxel)),
                                           static_cast<int32_t>(floorf((mz - az) * inv_coarse_voxel)));
                            };
                            for (int a = 0; a < 3; ++a) {
                                const float ls = lscales[a];
                                if (!isfinite(ls))
                                    continue;
                                const float s_orig = expf(fminf(ls, 4.0f));
                                float s_cap_axis = far_wall_cap;
                                float s_floor_axis = far_floor;
                                if (active_line.w > 0.0f) {
                                    const float dot_a =
                                        axes[a][0] * active_line.x +
                                        axes[a][1] * active_line.y +
                                        axes[a][2] * active_line.z;
                                    const float u_perp = sqrtf(fmaxf(0.0f, 1.0f - dot_a * dot_a));
                                    if (u_perp > 1e-3f) {
                                        const float r_allow =
                                            fmaxf(px_floor, (active_line.w + 0.007f) - active_line_dperp);
                                        const float s_perp_cap = fmaxf(px_floor, r_allow / (2.5f * u_perp));
                                        s_cap_axis = fminf(s_cap_axis, s_perp_cap);
                                        s_floor_axis = fminf(s_floor_axis, s_perp_cap);
                                    }
                                }
                                if (s_orig <= s_floor_axis && s_orig <= s_cap_axis)
                                    continue;
                                float s_try = fminf(s_orig, s_cap_axis);
                                bool shrunk = (s_try < s_orig);
                                if (s_try > s_floor_axis && !coarse_endpoints_in(a, s_try)) {
                                    shrunk = true;
                                    bool ok = false;
                                    for (int k = 0; k < 4; ++k) {
                                        s_try = fmaxf(0.5f * s_try, s_floor_axis);
                                        if (s_try <= s_floor_axis * 1.001f || coarse_endpoints_in(a, s_try)) {
                                            ok = true;
                                            break;
                                        }
                                    }
                                    if (!ok) {
                                        s_try = s_floor_axis;
                                    }
                                }
                                if (shrunk) {
                                    scaling_raw[i * 3 + a] = logf(fmaxf(s_try, fminf(s_floor_axis, px_floor)));
                                    scale_clamped_mask |= (1u << a);
                                }
                            }
                        }
                    }
                }

                // 3) Q4: Flatness enforcement strictly on verified SOLID planar surfels ONLY
                //    (never flattening porous iron bars/foliage/bicycles or Zone-B distant buildings,
                //    and fully released in Phase 2 floater_only_mode so MRNF attains full 3D sharpness).
                //    `geom_planar_surfel` persists across Phase 1 and Phase 2 so the non-planar
                //    wafer thickness floor keeps skipping verified planar LiDAR walls/cobblestones.
                geom_planar_surfel =
                    !kill && !beyond && !distant_sky_kept &&
                    (bridge_candidate ||
                     (!is_fine_porous && best_vid >= 0 && fine_surfel_nrm != nullptr &&
                      isfinite(fine_surfel_nrm[best_vid].w) && fine_surfel_nrm[best_vid].w >= 0.65f) ||
                     (!in_fine && !is_fine_porous && best_cid >= 0 && coarse_surfel_nrm != nullptr &&
                      isfinite(coarse_surfel_nrm[best_cid].w) && coarse_surfel_nrm[best_cid].w >= 0.65f));
                is_planar_surfel = !floater_only_mode && geom_planar_surfel;
                if (is_planar_surfel &&
                    max_flatness_ratio > 0.0f && max_flatness_ratio < 1.0f && scaling_raw != nullptr) {
                    const float ls0 = scaling_raw[i * 3 + 0];
                    const float ls1 = scaling_raw[i * 3 + 1];
                    const float ls2 = scaling_raw[i * 3 + 2];
                    if (isfinite(ls0) && isfinite(ls1) && isfinite(ls2)) {
                        int min_ax = 0;
                        float mid_ls = fminf(ls1, ls2);
                        if (ls1 < ls0 && ls1 <= ls2) {
                            min_ax = 1;
                            mid_ls = fminf(ls0, ls2);
                        } else if (ls2 < ls0 && ls2 < ls1) {
                            min_ax = 2;
                            mid_ls = fminf(ls0, ls1);
                        }
                        const float min_ls = (min_ax == 0) ? ls0 : ((min_ax == 1) ? ls1 : ls2);
                        // 1.5mm physical thickness floor keeps sub-1.8cm fine geometry (bicycle spokes,
                        // railings) from turning into sub-millimeter wafers while planar walls >=2cm
                        // retain full max_flatness_ratio flattening.
                        constexpr float kMinPlanarLogThickness = -6.5022902f; // log(0.0015f)
                        const float max_min_ls = fmaxf(mid_ls + logf(max_flatness_ratio), kMinPlanarLogThickness);
                        if (min_ls > max_min_ls) {
                            scaling_raw[i * 3 + min_ax] = max_min_ls;
                            scale_clamped_mask |= (1u << min_ax);
                        }
                    }
                }
                // Phase-2 near-field bloat guard: after Phase-1 surface clamp ends, keep a
                // lightweight distance-scaled safety ceiling within <= 6m of cameras so pure
                // off-surface blobs (> 30cm radius, excluding near/ivy shadow-kept surfaces)
                // are killed and near-path ground/wall pancakes cannot bloat into 30-100cm
                // mushy smudges, while leaving sharp grass, foliage, masonry, and distant > 6m
                // buildings completely untouched.
                if (floater_only_mode && !kill && near_zone && num_near_cams > 0 && scaling_raw != nullptr) {
                    const float ls0 = scaling_raw[i * 3 + 0];
                    const float ls1 = scaling_raw[i * 3 + 1];
                    const float ls2 = scaling_raw[i * 3 + 2];
                    if (isfinite(ls0) && isfinite(ls1) && isfinite(ls2)) {
                        const float d_cam = sqrtf(fmaxf(d_cam2_saved, 1e-4f));
                        const float max_s = expf(fminf(fmaxf(ls0, fmaxf(ls1, ls2)), 4.0f));
                        const bool off_surface_near = !in_fine && !bridge_candidate && !distant_sky_kept;
                        if (off_surface_near && !near_shadow_kept && !ivy_shadow_kept && max_s > 0.30f) {
                            kill = true;
                        } else {
                            const float s_cap = off_surface_near
                                                    ? fminf(fmaxf(0.030f * d_cam, 0.08f), 0.14f)
                                                    : fminf(fmaxf(0.035f * d_cam, 0.10f), 0.16f);
                            const float log_s_cap = logf(s_cap);
                            if (ls0 > log_s_cap) {
                                scaling_raw[i * 3 + 0] = log_s_cap;
                                scale_clamped_mask |= 1u;
                            }
                            if (ls1 > log_s_cap) {
                                scaling_raw[i * 3 + 1] = log_s_cap;
                                scale_clamped_mask |= 2u;
                            }
                            if (ls2 > log_s_cap) {
                                scaling_raw[i * 3 + 2] = log_s_cap;
                                scale_clamped_mask |= 4u;
                            }
                        }
                    }
                }
            }

            const bool live_unfrozen = (i < num_splats) &&
                                       !(frozen_mask != nullptr && i < frozen_size && frozen_mask[i]) &&
                                       !(deleted_mask != nullptr && i < deleted_size && deleted_mask[i]);
            // Guard ONLY non-deleted, non-frozen rows: MRNF uses zero quaternions on deleted_mask
            // rows as a fast-path forward culling tombstone and must never be resurrected.
            if (live_unfrozen && rotations_raw != nullptr) {
                const float qw = rotations_raw[i * 4 + 0];
                const float qx = rotations_raw[i * 4 + 1];
                const float qy = rotations_raw[i * 4 + 2];
                const float qz = rotations_raw[i * 4 + 3];
                const float qmax = fmaxf(fmaxf(fabsf(qw), fabsf(qx)), fmaxf(fabsf(qy), fabsf(qz)));
                if (!isfinite(qw) || !isfinite(qx) || !isfinite(qy) || !isfinite(qz) || qmax <= 1e-6f) {
                    rotations_raw[i * 4 + 0] = 1.0f;
                    rotations_raw[i * 4 + 1] = 0.0f;
                    rotations_raw[i * 4 + 2] = 0.0f;
                    rotations_raw[i * 4 + 3] = 0.0f;
                } else if (qmax > 4.0f || qmax < 0.25f) {
                    const float inv_max = 1.0f / qmax;
                    const float s0 = qw * inv_max;
                    const float s1 = qx * inv_max;
                    const float s2 = qy * inv_max;
                    const float s3 = qz * inv_max;
                    const float inv_norm = rsqrtf(fmaxf(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3, 1e-12f));
                    rotations_raw[i * 4 + 0] = s0 * inv_norm;
                    rotations_raw[i * 4 + 1] = s1 * inv_norm;
                    rotations_raw[i * 4 + 2] = s2 * inv_norm;
                    rotations_raw[i * 4 + 3] = s3 * inv_norm;
                }
            }

            if (active && kill) {
                raw_opacities[i] = -10.0f;
                atomicAdd(out_count, 1);
            }
            if (i < num_splats) {
                const bool is_near_zone = (d_cam2_saved <= near_field_r2);
                const bool in_coarse_supported = (!beyond && !distant_sky_kept && (in_fine || in_coarse_shell));
                if (lidar_core_mask_out != nullptr) {
                    // Protect all surviving LiDAR fine, coarse, and planar-bridge splats from
                    // Zone-B unsupported pruning and hidden-behind-hedge false kills, while
                    // keeping true off-LiDAR Zone-B splats eligible for sky_nullspace and haze prune.
                    lidar_core_mask_out[i] =
                        (active && !kill && (in_coarse_supported || bridge_candidate));
                }
                if (raw_support_mask_out != nullptr) {
                    // Near-field (<=6m): strict raw/solid/porous/bridge support so off-surface floaters
                    // never earn keep-covered retirement immunity. Mid/far (>6m): protect ONLY real
                    // LiDAR-anchored coarse surfaces (NEVER unanchored Zone-B `beyond` floaters!).
                    const bool midfar_anchored = (!is_near_zone && in_coarse_supported);
                    raw_support_mask_out[i] =
                        (active && !kill &&
                         (raw_own_ok || in_fine_solid_band || in_porous_core || bridge_candidate ||
                          near_coarse_surface || midfar_anchored ||
                          (on_planar_surface && abs_dn_planar <= 0.025f)));
                }
                if (solid_band_mask_out != nullptr) {
                    // Protect solid-wall band, verified LiDAR-measured porous core (hedges, bushes,
                    // bicycles, 1D linear bars), planar bridges, and surviving mid/far coarse-LiDAR
                    // surfaces from per-step LOS X-ray self-carving, while keeping empty air,
                    // front-of-wall smoke, and inter-bar gaps fully carved.
                    solid_band_mask_out[i] =
                        (active && !kill &&
                         (in_fine_solid_band || in_porous_core || bridge_candidate ||
                          (!is_near_zone && in_coarse_supported)));
                }
                if (bridge_candidate_mask_out != nullptr) {
                    bridge_candidate_mask_out[i] = (active && !kill && bridge_candidate);
                }
                if (flat_class_mask_out != nullptr) {
                    flat_class_mask_out[i] = (active && is_planar_surfel);
                }
                if (planar_surfel_mask_out != nullptr) {
                    planar_surfel_mask_out[i] = (active && !kill && geom_planar_surfel);
                }
                if (zone_b_supported_mask_out != nullptr) {
                    zone_b_supported_mask_out[i] =
                        (active && !kill && ((beyond && visually_supported) || ivy_shadow_kept));
                }
                if (splat_zone_flags_out != nullptr) {
                    uint8_t zf = 0u;
                    if (active && !kill) {
                        if (beyond) {
                            const uint8_t cls = visually_supported ? 2u : 3u;
                            const float d_cam = sqrtf(fmaxf(d_cam2_saved, 1.0f));
                            const float step_mult = fminf(fmaxf(d_cam * 0.05f, 1.125f), 2.0f);
                            const int step_q = min(max(static_cast<int>(rintf((step_mult - 1.0f) * 8.0f)), 0), 63);
                            zf = static_cast<uint8_t>(cls | (static_cast<uint8_t>(step_q) << 2u));
                        } else if (!(in_fine_solid_band || bridge_candidate || is_planar_surfel ||
                                     ivy_shadow_kept || near_shadow_kept)) {
                            zf = 1u; // Zone A porous / non-planar (foliage, bars, branches)
                        }
                    }
                    splat_zone_flags_out[i] = zf;
                }
            }

            // Pass 3: Keep joint-16 Adam moments consistent with geometric projection & kills.
            // Block-guarded via __syncthreads_or so untouched 256-splat blocks pay zero memory traffic.
            const bool killed = active && kill;
            update_joint16_block_moments<3>(
                adam_means_packed, adam_means_bounds, i, num_splats,
                killed || means_clamped,
                [&](float m[3], float v[3]) {
                    if (killed) {
                        m[0] = m[1] = m[2] = 0.0f;
                        v[0] = v[1] = v[2] = 0.0f;
                    } else if (means_clamped) {
                        // Bound projected first moments by the existing per-row |u| = |m| / sqrt(v)
                        // so cross-axis projection onto a zero/tiny-v axis can never explode joint-16 u.
                        float max_old_u = 0.0f;
#pragma unroll
                        for (int a = 0; a < 3; ++a) {
                            if (v[a] > 0.0f) {
                                const float ua = fabsf(m[a]) / (sqrtf(v[a]) + lfs::training::joint_adam::kEpsDevice);
                                max_old_u = fmaxf(max_old_u, ua);
                            }
                        }
                        const float u_cap = fminf(max_old_u, 8.0f);
                        const float dot_mn = m[0] * means_nx + m[1] * means_ny + m[2] * means_nz;
                        const float proj[3] = {
                            m[0] - dot_mn * means_nx,
                            m[1] - dot_mn * means_ny,
                            m[2] - dot_mn * means_nz,
                        };
#pragma unroll
                        for (int a = 0; a < 3; ++a) {
                            if (v[a] <= 0.0f) {
                                m[a] = 0.0f;
                            } else {
                                const float lim = u_cap * (sqrtf(v[a]) + lfs::training::joint_adam::kEpsDevice);
                                m[a] = fminf(fmaxf(proj[a], -lim), lim);
                            }
                        }
                    }
                });

            update_joint16_block_moments<3>(
                adam_scaling_packed, adam_scaling_bounds, i, num_splats,
                killed || (scale_clamped_mask != 0u),
                [&](float m[3], float v[3]) {
                    if (killed) {
                        m[0] = m[1] = m[2] = 0.0f;
                        v[0] = v[1] = v[2] = 0.0f;
                    } else {
                        // param -= step: negative first moment pushes scale UP into upper cap.
                        if (scale_clamped_mask & 1u)
                            m[0] = fmaxf(m[0], 0.0f);
                        if (scale_clamped_mask & 2u)
                            m[1] = fmaxf(m[1], 0.0f);
                        if (scale_clamped_mask & 4u)
                            m[2] = fmaxf(m[2], 0.0f);
                    }
                });

            update_joint16_block_moments<4>(
                adam_rot_packed, adam_rot_bounds, i, num_splats,
                killed || rot_clamped,
                [&](float m[4], float v[4]) {
                    if (killed) {
                        m[0] = m[1] = m[2] = m[3] = 0.0f;
                        v[0] = v[1] = v[2] = v[3] = 0.0f;
                    } else if (rot_clamped) {
                        // Zero rotational first moment while preserving diagonal second moments v:
                        // prevents lazy Adam coasting out of the planar cone AND eliminates cross-axis
                        // m / sqrt(v) blowup when v is anisotropic or zero on some quaternion lanes.
                        m[0] = m[1] = m[2] = m[3] = 0.0f;
                    }
                });

            update_joint16_block_moments<1>(
                adam_op_packed, adam_op_bounds, i, num_splats,
                killed,
                [&](float m[1], float v[1]) {
                    m[0] = 0.0f;
                    v[0] = 0.0f;
                });
        }

    } // namespace

    namespace lidar_detail {

        void launch_assign_voxel_payload_indices(
            const uint64_t* keys,
            const size_t cap,
            int32_t* payload_idx,
            int32_t* num_voxels_out,
            cudaStream_t stream) {
            const int blocks = static_cast<int>((cap + kThreads - 1) / kThreads);
            assign_voxel_payload_indices_kernel<<<blocks, kThreads, 0, stream>>>(
                keys, cap, payload_idx, num_voxels_out);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.assign_voxel_payload");
        }

        void launch_finalize_surfel_field(
            float* surfel_pos,
            float* surfel_nrm,
            const float* surfel_outer,
            float4* surfel_line_inout,
            const int32_t* surfel_cnt,
            const size_t num_voxels,
            cudaStream_t stream) {
            const int blocks = static_cast<int>((num_voxels + kThreads - 1) / kThreads);
            finalize_surfel_field_kernel<<<blocks, kThreads, 0, stream>>>(
                surfel_pos, surfel_nrm, surfel_outer, surfel_line_inout, surfel_cnt, num_voxels);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.finalize_surfel_field");
        }

    } // namespace lidar_detail

    void LidarPriorProjector::build_support_shell(const cudaStream_t stream,
                                                  const core::Tensor& linearity,
                                                  const core::Tensor& major_axis) {
        fine_voxel_keys_ = core::Tensor{};
        fine_voxel_payload_idx_ = core::Tensor{};
        fine_surfel_pos_ = core::Tensor{};
        fine_surfel_nrm_ = core::Tensor{};
        fine_surfel_line_ = core::Tensor{};
        fine_subvoxel_mask_ = core::Tensor{};
        coarse_voxel_keys_ = core::Tensor{};
        coarse_voxel_payload_idx_ = core::Tensor{};
        coarse_surfel_pos_ = core::Tensor{};
        coarse_surfel_nrm_ = core::Tensor{};
        fine_keys_by_vid_ = core::Tensor{};
        fine_solid_ = core::Tensor{};
        fine_has_behind_ = core::Tensor{};
        fine_sky_vis_cnt_ = core::Tensor{};
        fine_sky_see_through_cnt_ = core::Tensor{};
        point_solid_ = core::Tensor{};
        bridge_voxel_keys_ = core::Tensor{};
        bridge_voxel_payload_idx_ = core::Tensor{};
        bridge_surfel_pos_ = core::Tensor{};
        bridge_surfel_nrm_ = core::Tensor{};
        visual_points_ = core::Tensor{};
        visual_voxel_keys_ = core::Tensor{};
        zone_b_supported_mask_ = core::Tensor{};
        planar_surfel_mask_ = core::Tensor{};
        splat_zone_flags_ = core::Tensor{};
        fine_hash_mask_ = 0;
        num_fine_surfels_ = 0;
        num_solid_surfels_ = 0;
        num_transient_surfels_ = 0;
        coarse_hash_mask_ = 0;
        num_coarse_surfels_ = 0;
        bridge_hash_mask_ = 0;
        num_bridge_surfels_ = 0;
        visual_hash_mask_ = 0;
        visual_point_count_ = 0;
        voxel_hash_overflow_count_ = 0;
        if (count_ == 0 || !positions_.is_valid())
            return;

        // Estimate characteristic point spacing from radii_ (which was scaled by radius_scale).
        float med_knn = 0.04f;
        if (radii_.is_valid() && radii_.numel() > 0) {
            const auto r_cpu = radii_.cpu().contiguous();
            const float* rp = r_cpu.ptr<float>();
            const size_t stride = std::max<size_t>(1, count_ / 16384);
            std::vector<float> sample;
            sample.reserve(count_ / stride + 1);
            const float inv_scale = 1.0f / std::max(config_.radius_scale, 0.1f);
            for (size_t i = 0; i < count_; i += stride) {
                const float v = rp[i] * inv_scale;
                if (std::isfinite(v) && v > 0.0f)
                    sample.push_back(v);
            }
            if (!sample.empty()) {
                std::nth_element(sample.begin(), sample.begin() + sample.size() / 2, sample.end());
                med_knn = sample[sample.size() / 2];
            }
        }
        fine_voxel_size_ = std::clamp(1.5f * med_knn, 0.045f, 0.08f);
        coarse_voxel_size_ = std::clamp(4.5f * fine_voxel_size_, 0.22f, 0.32f);
        near_field_radius_ = 6.0f;
        mid_field_radius_ = 12.0f;

        // Compute LiDAR cloud centroid & far bounding radius (for optional distant-sky protection).
        const auto pos_cpu = positions_.cpu().contiguous();
        const float* pp = pos_cpu.ptr<float>();
        const size_t stride = std::max<size_t>(1, count_ / 32768);
        double sx = 0.0, sy = 0.0, sz = 0.0;
        size_t valid_n = 0;
        for (size_t i = 0; i < count_; i += stride) {
            const float x = pp[i * 3 + 0];
            const float y = pp[i * 3 + 1];
            const float z = pp[i * 3 + 2];
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                sx += x;
                sy += y;
                sz += z;
                ++valid_n;
            }
        }
        if (valid_n > 0) {
            shell_center_[0] = static_cast<float>(sx / static_cast<double>(valid_n));
            shell_center_[1] = static_cast<float>(sy / static_cast<double>(valid_n));
            shell_center_[2] = static_cast<float>(sz / static_cast<double>(valid_n));
            float max_r2 = 0.0f;
            for (size_t i = 0; i < count_; i += stride) {
                const float dx = pp[i * 3 + 0] - shell_center_[0];
                const float dy = pp[i * 3 + 1] - shell_center_[1];
                const float dz = pp[i * 3 + 2] - shell_center_[2];
                const float r2 = dx * dx + dy * dy + dz * dz;
                if (std::isfinite(r2) && r2 > max_r2)
                    max_r2 = r2;
            }
            const float far_r = std::sqrt(max_r2) * 1.15f;
            shell_far_sky_r2_ = far_r * far_r;
        }

        constexpr size_t kMaxFineCap = size_t{1} << 26;
        constexpr size_t kMaxCoarseCap = size_t{1} << 24;
        size_t fine_cap = std::min<size_t>(
            kMaxFineCap, next_power_of_two(std::max<size_t>(65536, count_ * 4)));
        size_t coarse_cap = std::min<size_t>(
            kMaxCoarseCap, next_power_of_two(std::max<size_t>(65536, count_ * 2)));

        core::Tensor overflow_dev = core::Tensor::zeros({2}, core::Device::CUDA, core::DataType::Int32);
        overflow_dev.set_stream(stream);
        const int blocks = static_cast<int>((count_ + kThreads - 1) / kThreads);
        int32_t overflow_host[2] = {0, 0};

        constexpr int kMaxHashAttempts = 3;
        for (int attempt = 0; attempt < kMaxHashAttempts; ++attempt) {
            fine_voxel_keys_ = core::Tensor::empty({fine_cap}, core::Device::CUDA, core::DataType::Int64);
            coarse_voxel_keys_ = core::Tensor::empty({coarse_cap}, core::Device::CUDA, core::DataType::Int64);
            fine_voxel_keys_.set_stream(stream);
            coarse_voxel_keys_.set_stream(stream);
            LFS_CUDA_CHECK(cudaMemsetAsync(fine_voxel_keys_.data_ptr(), 0xFF, fine_cap * sizeof(uint64_t), stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(coarse_voxel_keys_.data_ptr(), 0xFF, coarse_cap * sizeof(uint64_t), stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(overflow_dev.data_ptr(), 0, 2 * sizeof(int32_t), stream));

            fine_hash_mask_ = fine_cap - 1;
            coarse_hash_mask_ = coarse_cap - 1;

            build_lidar_voxel_hash_kernel<<<blocks, kThreads, 0, stream>>>(
                positions_.ptr<float>(), count_,
                1.0f / fine_voxel_size_,
                reinterpret_cast<uint64_t*>(fine_voxel_keys_.data_ptr()), fine_hash_mask_,
                1.0f / coarse_voxel_size_,
                reinterpret_cast<uint64_t*>(coarse_voxel_keys_.data_ptr()), coarse_hash_mask_,
                overflow_dev.ptr<int32_t>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.build_shell");
            LFS_CUDA_CHECK(cudaMemcpyAsync(overflow_host, overflow_dev.ptr<int32_t>(), 2 * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(stream));

            const bool retry_fine = overflow_host[0] > 0 && fine_cap < kMaxFineCap;
            const bool retry_coarse = overflow_host[1] > 0 && coarse_cap < kMaxCoarseCap;
            if ((!retry_fine && !retry_coarse) || attempt + 1 >= kMaxHashAttempts) {
                break;
            }
            if (retry_fine)
                fine_cap = std::min(kMaxFineCap, fine_cap * 2);
            if (retry_coarse)
                coarse_cap = std::min(kMaxCoarseCap, coarse_cap * 2);
        }
        fine_cap = fine_voxel_keys_.numel();
        coarse_cap = coarse_voxel_keys_.numel();
        voxel_hash_overflow_count_ = static_cast<size_t>(std::max<int32_t>(0, overflow_host[0])) +
                                     static_cast<size_t>(std::max<int32_t>(0, overflow_host[1]));
        if (voxel_hash_overflow_count_ > 0) {
            LOG_WARN("LiDAR voxel hash overflowed (fine=%d at cap=%zu, coarse=%d at cap=%zu)",
                     overflow_host[0], fine_cap, overflow_host[1], coarse_cap);
        }

        // Compact both hash tables before allocating payload-index arrays so steady-state
        // capacity tracks actual occupied voxel count rather than worst-case raw point count.
        if (config_.compact_voxel_hash) {
            compact_voxel_hash_table(fine_voxel_keys_, fine_hash_mask_, overflow_dev, stream, "fine");
            compact_voxel_hash_table(coarse_voxel_keys_, coarse_hash_mask_, overflow_dev, stream, "coarse");
        }
        fine_cap = fine_voxel_keys_.numel();
        coarse_cap = coarse_voxel_keys_.numel();

        const float inv_radius_scale = 1.0f / std::max(config_.radius_scale, 0.1f);

        // Build compact GPU LidarSurfelField payloads for every occupied fine voxel (race-free 4 passes,
        // including 1-pass bilateral 3x3x3 plane smoothing to remove single-point Livox range jitter).
        fine_voxel_payload_idx_ = core::Tensor::empty({fine_cap}, core::Device::CUDA, core::DataType::Int32);
        fine_voxel_payload_idx_.set_stream(stream);
        core::Tensor num_voxels_dev = core::Tensor::zeros({1}, core::Device::CUDA, core::DataType::Int32);
        num_voxels_dev.set_stream(stream);
        const int cap_blocks = static_cast<int>((fine_cap + kThreads - 1) / kThreads);
        assign_voxel_payload_indices_kernel<<<cap_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr()), fine_cap,
            fine_voxel_payload_idx_.ptr<int32_t>(), num_voxels_dev.ptr<int32_t>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.assign_surfel_ids");

        int32_t num_voxels_host = 0;
        LFS_CUDA_CHECK(cudaMemcpyAsync(&num_voxels_host, num_voxels_dev.ptr<int32_t>(), sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        num_fine_surfels_ = static_cast<size_t>(std::max<int32_t>(0, num_voxels_host));

        if (num_fine_surfels_ > 0) {
            fine_surfel_pos_ = core::Tensor::zeros(
                {num_fine_surfels_ * 4}, core::Device::CUDA, core::DataType::Float32);
            fine_surfel_nrm_ = core::Tensor::zeros(
                {num_fine_surfels_ * 4}, core::Device::CUDA, core::DataType::Float32);
            fine_surfel_line_ = core::Tensor::zeros(
                {num_fine_surfels_ * 4}, core::Device::CUDA, core::DataType::Float32);
            fine_subvoxel_mask_ = core::Tensor::zeros(
                {num_fine_surfels_}, core::Device::CUDA, core::DataType::Int64);
            core::Tensor surfel_cnt = core::Tensor::zeros(
                {num_fine_surfels_ * 2}, core::Device::CUDA, core::DataType::Int32);
            fine_keys_by_vid_ = core::Tensor::empty(
                {num_fine_surfels_}, core::Device::CUDA, core::DataType::Int64);
            fine_surfel_pos_.set_stream(stream);
            fine_surfel_nrm_.set_stream(stream);
            fine_surfel_line_.set_stream(stream);
            fine_subvoxel_mask_.set_stream(stream);
            surfel_cnt.set_stream(stream);
            fine_keys_by_vid_.set_stream(stream);

            record_voxel_keys_by_vid_kernel<<<cap_blocks, kThreads, 0, stream>>>(
                reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr()),
                fine_voxel_payload_idx_.ptr<int32_t>(), fine_cap,
                reinterpret_cast<uint64_t*>(fine_keys_by_vid_.data_ptr()));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.record_fine_keys");

            core::Tensor surfel_outer;
            if (!oriented_normals_) {
                surfel_outer = core::Tensor::zeros(
                    {num_fine_surfels_ * 6}, core::Device::CUDA, core::DataType::Float32);
                surfel_outer.set_stream(stream);
            }

            const float* lin_ptr =
                (linearity.is_valid() && linearity.numel() == count_) ? linearity.ptr<float>() : nullptr;
            const float* maj_ptr =
                (major_axis.is_valid() && major_axis.numel() == count_ * 3) ? major_axis.ptr<float>() : nullptr;
            accumulate_surfel_field_kernel<<<blocks, kThreads, 0, stream>>>(
                positions_.ptr<float>(),
                normals_.ptr<float>(),
                planarity_.is_valid() ? planarity_.ptr<float>() : nullptr,
                lin_ptr,
                maj_ptr,
                radii_.is_valid() ? radii_.ptr<float>() : nullptr,
                count_,
                1.0f / fine_voxel_size_,
                inv_radius_scale,
                oriented_normals_,
                reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr()),
                fine_voxel_payload_idx_.ptr<int32_t>(),
                fine_hash_mask_,
                fine_surfel_pos_.ptr<float>(),
                fine_surfel_nrm_.ptr<float>(),
                surfel_outer.is_valid() ? surfel_outer.ptr<float>() : nullptr,
                fine_surfel_line_.ptr<float>(),
                surfel_cnt.ptr<int32_t>(),
                reinterpret_cast<uint64_t*>(fine_subvoxel_mask_.data_ptr()));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.accum_surfel_field");

            const int vox_blocks = static_cast<int>((num_fine_surfels_ + kThreads - 1) / kThreads);
            finalize_surfel_field_kernel<<<vox_blocks, kThreads, 0, stream>>>(
                fine_surfel_pos_.ptr<float>(),
                fine_surfel_nrm_.ptr<float>(),
                surfel_outer.is_valid() ? surfel_outer.ptr<float>() : nullptr,
                reinterpret_cast<float4*>(fine_surfel_line_.ptr<float>()),
                surfel_cnt.ptr<int32_t>(),
                num_fine_surfels_);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.finalize_surfel_field");

            core::Tensor smoothed_pos = core::Tensor::empty(
                {num_fine_surfels_ * 4}, core::Device::CUDA, core::DataType::Float32);
            core::Tensor smoothed_nrm = core::Tensor::empty(
                {num_fine_surfels_ * 4}, core::Device::CUDA, core::DataType::Float32);
            smoothed_pos.set_stream(stream);
            smoothed_nrm.set_stream(stream);
            smooth_surfel_field_kernel<<<vox_blocks, kThreads, 0, stream>>>(
                reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr()),
                fine_voxel_payload_idx_.ptr<int32_t>(),
                fine_hash_mask_,
                reinterpret_cast<const uint64_t*>(fine_keys_by_vid_.data_ptr()),
                reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>()),
                reinterpret_cast<const float4*>(fine_surfel_nrm_.ptr<float>()),
                num_fine_surfels_,
                oriented_normals_,
                reinterpret_cast<float4*>(smoothed_pos.ptr<float>()),
                reinterpret_cast<float4*>(smoothed_nrm.ptr<float>()));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.smooth_surfel_field");
            fine_surfel_pos_ = std::move(smoothed_pos);
            fine_surfel_nrm_ = std::move(smoothed_nrm);
        }

        // Build compact coarse surfel centroids + normals + coherence-weighted planarity for
        // mid/far planar facade recognition and near-zone bridged shadow-gap protection.
        coarse_voxel_payload_idx_ = core::Tensor::empty({coarse_cap}, core::Device::CUDA, core::DataType::Int32);
        coarse_voxel_payload_idx_.set_stream(stream);
        LFS_CUDA_CHECK(cudaMemsetAsync(num_voxels_dev.ptr<int32_t>(), 0, sizeof(int32_t), stream));
        const int coarse_cap_blocks = static_cast<int>((coarse_cap + kThreads - 1) / kThreads);
        assign_voxel_payload_indices_kernel<<<coarse_cap_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const uint64_t*>(coarse_voxel_keys_.data_ptr()), coarse_cap,
            coarse_voxel_payload_idx_.ptr<int32_t>(), num_voxels_dev.ptr<int32_t>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.assign_coarse_ids");

        int32_t num_coarse_host = 0;
        LFS_CUDA_CHECK(cudaMemcpyAsync(&num_coarse_host, num_voxels_dev.ptr<int32_t>(), sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        num_coarse_surfels_ = static_cast<size_t>(std::max<int32_t>(0, num_coarse_host));

        if (num_coarse_surfels_ > 0) {
            coarse_surfel_pos_ = core::Tensor::zeros(
                {num_coarse_surfels_ * 4}, core::Device::CUDA, core::DataType::Float32);
            coarse_surfel_nrm_ = core::Tensor::zeros(
                {num_coarse_surfels_ * 4}, core::Device::CUDA, core::DataType::Float32);
            core::Tensor coarse_cnt = core::Tensor::zeros(
                {num_coarse_surfels_ * 2}, core::Device::CUDA, core::DataType::Int32);
            coarse_surfel_pos_.set_stream(stream);
            coarse_surfel_nrm_.set_stream(stream);
            coarse_cnt.set_stream(stream);

            core::Tensor coarse_outer;
            if (!oriented_normals_) {
                coarse_outer = core::Tensor::zeros(
                    {num_coarse_surfels_ * 6}, core::Device::CUDA, core::DataType::Float32);
                coarse_outer.set_stream(stream);
            }

            accumulate_surfel_field_kernel<<<blocks, kThreads, 0, stream>>>(
                positions_.ptr<float>(),
                normals_.ptr<float>(),
                planarity_.is_valid() ? planarity_.ptr<float>() : nullptr,
                /*linearity=*/nullptr,
                /*major_axis=*/nullptr,
                radii_.is_valid() ? radii_.ptr<float>() : nullptr,
                count_,
                1.0f / coarse_voxel_size_,
                inv_radius_scale,
                oriented_normals_,
                reinterpret_cast<const uint64_t*>(coarse_voxel_keys_.data_ptr()),
                coarse_voxel_payload_idx_.ptr<int32_t>(),
                coarse_hash_mask_,
                coarse_surfel_pos_.ptr<float>(),
                coarse_surfel_nrm_.ptr<float>(),
                coarse_outer.is_valid() ? coarse_outer.ptr<float>() : nullptr,
                /*surfel_line_accum=*/nullptr,
                coarse_cnt.ptr<int32_t>(),
                /*subvoxel_mask=*/nullptr);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.accum_coarse_surfels");

            const int coarse_vox_blocks = static_cast<int>((num_coarse_surfels_ + kThreads - 1) / kThreads);
            finalize_surfel_field_kernel<<<coarse_vox_blocks, kThreads, 0, stream>>>(
                coarse_surfel_pos_.ptr<float>(),
                coarse_surfel_nrm_.ptr<float>(),
                coarse_outer.is_valid() ? coarse_outer.ptr<float>() : nullptr,
                /*surfel_line_inout=*/nullptr,
                coarse_cnt.ptr<int32_t>(),
                num_coarse_surfels_);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.finalize_coarse_surfels");
        }
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    size_t LidarPriorProjector::add_visual_support_points(const core::Tensor& points, cudaStream_t stream) {
        if (!points.is_valid() || points.ndim() != 2 || points.shape()[1] != 3 || points.shape()[0] == 0) {
            return visual_point_count_;
        }
        stream = stream ? stream : core::getCurrentCUDAStream();
        core::Tensor pts_cuda = (points.device() == core::Device::CUDA &&
                                 points.dtype() == core::DataType::Float32 && points.is_contiguous())
                                    ? points
                                    : points.to(core::DataType::Float32).cuda().contiguous();
        pts_cuda.sync_to_stream(stream);
        if (visual_points_.is_valid() && visual_point_count_ > 0) {
            visual_points_ = core::Tensor::cat({visual_points_, pts_cuda}, 0).contiguous();
        } else {
            visual_points_ = pts_cuda.clone();
        }
        visual_points_.set_stream(stream);
        visual_point_count_ = visual_points_.shape()[0];

        size_t cap = 4096;
        const size_t want = std::max<size_t>(4096, visual_point_count_ * 4);
        while (cap < want && cap < (size_t{1} << 24)) {
            cap <<= 1;
        }
        visual_voxel_keys_ = core::Tensor::empty({cap}, core::Device::CUDA, core::DataType::Int64);
        visual_voxel_keys_.set_stream(stream);
        LFS_CUDA_CHECK(cudaMemsetAsync(visual_voxel_keys_.data_ptr(), 0xFF, cap * sizeof(uint64_t), stream));
        visual_hash_mask_ = cap - 1;

        const float inv_v = (coarse_voxel_size_ > 0.0f) ? (1.0f / coarse_voxel_size_) : 4.0f;
        const int blocks = static_cast<int>((visual_point_count_ + kThreads - 1) / kThreads);
        build_visual_voxel_hash_kernel<<<blocks, kThreads, 0, stream>>>(
            visual_points_.ptr<float>(),
            visual_point_count_,
            inv_v,
            reinterpret_cast<uint64_t*>(visual_voxel_keys_.data_ptr()),
            visual_hash_mask_);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.visual_support_hash");
        LOG_INFO("LiDAR visual Zone-B support hash updated: %zu points (%zu slots, voxel=%.2fm)",
                 visual_point_count_, cap, 1.0f / inv_v);
        return visual_point_count_;
    }

    size_t LidarPriorProjector::set_camera_corridor(std::span<const std::shared_ptr<core::Camera>> cameras,
                                                    const float safety_fraction,
                                                    const float max_radius,
                                                    const float min_lidar_distance,
                                                    const float dedup_spacing,
                                                    cudaStream_t stream) {
        corridor_spheres_ = core::Tensor{};
        corridor_count_ = 0;
        near_cam_anchors_ = core::Tensor{};
        near_cam_anchors_host_.clear();
        near_cam_count_ = 0;
        if (count_ == 0 || cameras.empty() || safety_fraction <= 0.0f || max_radius <= 0.0f)
            return 0;

        // Deduplicate training camera centers: fine spacing (0.10m) for exact corridor bubbles
        // and coarse spacing (1.0m) for fast near-field vs far-field support-shell dispatch.
        std::vector<float> unique_centers;
        std::vector<float> coarse_anchors;
        std::vector<float> focal_samples;
        unique_centers.reserve(std::min<size_t>(cameras.size(), 2048) * 3);
        coarse_anchors.reserve(256 * 3);
        focal_samples.reserve(cameras.size());
        const float spacing2 = std::max(dedup_spacing, 1e-3f) * std::max(dedup_spacing, 1e-3f);
        constexpr float kAnchorSpacing2 = 1.0f; // 1.0 m
        for (const auto& cam : cameras) {
            if (!cam)
                continue;
            const float f_cam = 0.5f * (cam->focal_x() + cam->focal_y());
            if (std::isfinite(f_cam) && f_cam > 10.0f) {
                focal_samples.push_back(f_cam);
            }
            const auto& cp_t = cam->cam_position();
            if (!cp_t.is_valid() || cp_t.numel() < 3)
                continue;
            const auto cp_cpu = cp_t.cpu().contiguous();
            const float* p = cp_cpu.ptr<float>();
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
                continue;

            bool dup = false;
            const size_t n_cur = unique_centers.size() / 3;
            for (size_t k = 0; k < n_cur; ++k) {
                const float dx = p[0] - unique_centers[k * 3 + 0];
                const float dy = p[1] - unique_centers[k * 3 + 1];
                const float dz = p[2] - unique_centers[k * 3 + 2];
                if (dx * dx + dy * dy + dz * dz < spacing2) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                unique_centers.push_back(p[0]);
                unique_centers.push_back(p[1]);
                unique_centers.push_back(p[2]);
            }

            bool a_dup = false;
            const size_t n_anc = coarse_anchors.size() / 3;
            for (size_t k = 0; k < n_anc; ++k) {
                const float dx = p[0] - coarse_anchors[k * 3 + 0];
                const float dy = p[1] - coarse_anchors[k * 3 + 1];
                const float dz = p[2] - coarse_anchors[k * 3 + 2];
                if (dx * dx + dy * dy + dz * dz < kAnchorSpacing2) {
                    a_dup = true;
                    break;
                }
            }
            if (!a_dup) {
                coarse_anchors.push_back(p[0]);
                coarse_anchors.push_back(p[1]);
                coarse_anchors.push_back(p[2]);
            }
        }

        const size_t num_cams = unique_centers.size() / 3;
        if (num_cams == 0)
            return 0;

        stream = stream ? stream : core::getCurrentCUDAStream();
        if (!focal_samples.empty()) {
            std::nth_element(focal_samples.begin(), focal_samples.begin() + focal_samples.size() / 2,
                             focal_samples.end());
            const float f_med = focal_samples[focal_samples.size() / 2];
            zone_b_ang_cap_ = std::clamp(7.0f / f_med, 0.0055f, 0.0085f);
        }
        if (!coarse_anchors.empty()) {
            near_cam_count_ = coarse_anchors.size() / 3;
            near_cam_anchors_host_ = coarse_anchors;
            near_cam_anchors_ = core::Tensor::from_vector(coarse_anchors, {near_cam_count_, 3}, core::Device::CUDA);
            near_cam_anchors_.set_stream(stream);
        }

        core::Tensor centers_gpu = core::Tensor::from_vector(unique_centers, {num_cams, 3}, core::Device::CUDA);
        core::Tensor raw_spheres = core::Tensor::empty({num_cams * 4}, core::Device::CUDA, core::DataType::Float32);
        centers_gpu.set_stream(stream);
        raw_spheres.set_stream(stream);

        const float search_dist =
            (safety_fraction > 1e-4f ? (max_radius / safety_fraction) : max_radius) + fine_voxel_size_;
        const int search_r =
            (fine_voxel_size_ > 1e-4f) ? static_cast<int>(std::ceil(search_dist / fine_voxel_size_)) : 1000;
        const bool use_hash_corridor =
            fine_hash_mask_ > 0 && num_fine_surfels_ > 0 &&
            fine_voxel_keys_.is_valid() && fine_voxel_payload_idx_.is_valid() && fine_surfel_pos_.is_valid() &&
            search_r > 0 && search_r <= 24;

        if (use_hash_corridor) {
            compute_corridor_radii_hash_kernel<<<static_cast<int>(num_cams), kThreads, 0, stream>>>(
                centers_gpu.ptr<float>(), num_cams,
                reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr()),
                fine_voxel_payload_idx_.ptr<int32_t>(),
                reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>()),
                fine_hash_mask_, 1.0f / fine_voxel_size_, search_r,
                safety_fraction, max_radius, min_lidar_distance,
                reinterpret_cast<float4*>(raw_spheres.ptr<float>()));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.corridor_init_hash");
        } else {
            compute_corridor_radii_kernel<<<static_cast<int>(num_cams), kThreads, 0, stream>>>(
                centers_gpu.ptr<float>(), num_cams,
                positions_.ptr<float>(), count_,
                safety_fraction, max_radius, min_lidar_distance,
                reinterpret_cast<float4*>(raw_spheres.ptr<float>()));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.corridor_init");
        }
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));

        const auto spheres_cpu = raw_spheres.cpu().contiguous();
        const float* sp = spheres_cpu.ptr<float>();
        std::vector<float> active_spheres;
        active_spheres.reserve(num_cams * 4);
        std::vector<float> active_radii;
        active_radii.reserve(num_cams);
        for (size_t k = 0; k < num_cams; ++k) {
            const float r2 = sp[k * 4 + 3];
            if (r2 > 1e-6f) {
                active_spheres.push_back(sp[k * 4 + 0]);
                active_spheres.push_back(sp[k * 4 + 1]);
                active_spheres.push_back(sp[k * 4 + 2]);
                active_spheres.push_back(r2);
                active_radii.push_back(std::sqrt(r2));
            }
        }
        corridor_count_ = active_radii.size();
        if (corridor_count_ > 0) {
            corridor_spheres_ = core::Tensor::from_vector(active_spheres, {corridor_count_ * 4}, core::Device::CUDA);
            corridor_spheres_.set_stream(stream);
            if (!fs_count_dev_.is_valid() || fs_count_dev_.numel() < 8) {
                fs_count_dev_ = core::Tensor::zeros({8}, core::Device::CUDA, core::DataType::Int32);
                fs_count_dev_.set_stream(stream);
            }
            std::sort(active_radii.begin(), active_radii.end());
            const float med_r = active_radii[active_radii.size() / 2];
            const float max_r = active_radii.back();
            LOG_INFO("LiDAR camera-corridor & shell initialized: %zu active bubbles from %zu centers (median r=%.2fm, max r=%.2fm, %zu near-field anchors)",
                     corridor_count_, num_cams, med_r, max_r, near_cam_count_);
        }
        return corridor_count_;
    }

    size_t LidarPriorProjector::enforce_support_shell(core::Tensor& means,
                                                      core::Tensor& raw_opacities,
                                                      core::Tensor& scaling_raw,
                                                      core::Tensor& rotations_raw,
                                                      const core::Tensor& frozen_mask,
                                                      const core::Tensor& deleted_mask,
                                                      const bool allow_distant_sky,
                                                      cudaStream_t stream,
                                                      const bool project_surface,
                                                      const bool readback_count,
                                                      const ShellAdamState& adam_state,
                                                      const float max_flatness_ratio,
                                                      const std::array<float, 3> up_axis,
                                                      const bool floater_only_mode) {
        if ((fine_hash_mask_ == 0 && corridor_count_ == 0) ||
            !means.is_valid() || !raw_opacities.is_valid() || means.shape()[0] == 0) {
            return 0;
        }
        const size_t num_splats = means.shape()[0];
        if (raw_opacities.numel() != num_splats)
            return 0;

        stream = stream ? stream : core::getCurrentCUDAStream();
        if (!fs_count_dev_.is_valid() || fs_count_dev_.numel() < 8) {
            fs_count_dev_ = core::Tensor::zeros({8}, core::Device::CUDA, core::DataType::Int32);
            fs_count_dev_.set_stream(stream);
        }
        if (readback_count) {
            LFS_CUDA_CHECK(cudaMemsetAsync(fs_count_dev_.ptr<int32_t>(), 0, sizeof(int32_t), stream));
        }

        const int blocks = static_cast<int>((num_splats + kThreads - 1) / kThreads);
        const bool* frozen_ptr = (frozen_mask.is_valid() && frozen_mask.numel() > 0) ? frozen_mask.ptr<bool>() : nullptr;
        const size_t frozen_n = frozen_ptr ? frozen_mask.numel() : 0;
        const bool* deleted_ptr = (deleted_mask.is_valid() && deleted_mask.numel() > 0) ? deleted_mask.ptr<bool>() : nullptr;
        const size_t deleted_n = deleted_ptr ? deleted_mask.numel() : 0;
        float* scaling_ptr =
            (scaling_raw.is_valid() && scaling_raw.shape()[0] == num_splats && scaling_raw.numel() == num_splats * 3)
                ? scaling_raw.ptr<float>()
                : nullptr;
        float* rotations_ptr =
            (rotations_raw.is_valid() && rotations_raw.shape()[0] == num_splats &&
             rotations_raw.numel() == num_splats * 4)
                ? rotations_raw.ptr<float>()
                : nullptr;
        const uint64_t* fine_ptr =
            (fine_hash_mask_ > 0 && fine_voxel_keys_.is_valid())
                ? reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr())
                : nullptr;
        const int32_t* fine_payload_ptr =
            (num_fine_surfels_ > 0 && fine_voxel_payload_idx_.is_valid())
                ? fine_voxel_payload_idx_.ptr<int32_t>()
                : nullptr;
        const float4* fine_pos_ptr =
            (num_fine_surfels_ > 0 && fine_surfel_pos_.is_valid())
                ? reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>())
                : nullptr;
        const float4* fine_nrm_ptr =
            (num_fine_surfels_ > 0 && fine_surfel_nrm_.is_valid())
                ? reinterpret_cast<const float4*>(fine_surfel_nrm_.ptr<float>())
                : nullptr;
        const float4* fine_line_ptr =
            (num_fine_surfels_ > 0 && fine_surfel_line_.is_valid() &&
             fine_surfel_line_.numel() == num_fine_surfels_ * 4)
                ? reinterpret_cast<const float4*>(fine_surfel_line_.ptr<float>())
                : nullptr;
        const uint64_t* fine_subvoxel_ptr =
            (num_fine_surfels_ > 0 && fine_subvoxel_mask_.is_valid())
                ? reinterpret_cast<const uint64_t*>(fine_subvoxel_mask_.data_ptr())
                : nullptr;
        const uint8_t* fine_solid_ptr =
            (num_fine_surfels_ > 0 && fine_solid_.is_valid()) ? fine_solid_.ptr<uint8_t>() : nullptr;
        const uint64_t* coarse_ptr =
            (coarse_hash_mask_ > 0 && coarse_voxel_keys_.is_valid())
                ? reinterpret_cast<const uint64_t*>(coarse_voxel_keys_.data_ptr())
                : nullptr;
        const int32_t* coarse_payload_ptr =
            (num_coarse_surfels_ > 0 && coarse_voxel_payload_idx_.is_valid())
                ? coarse_voxel_payload_idx_.ptr<int32_t>()
                : nullptr;
        const float4* coarse_pos_ptr =
            (num_coarse_surfels_ > 0 && coarse_surfel_pos_.is_valid())
                ? reinterpret_cast<const float4*>(coarse_surfel_pos_.ptr<float>())
                : nullptr;
        const float4* coarse_nrm_ptr =
            (num_coarse_surfels_ > 0 && coarse_surfel_nrm_.is_valid())
                ? reinterpret_cast<const float4*>(coarse_surfel_nrm_.ptr<float>())
                : nullptr;
        const uint64_t* bridge_ptr =
            (bridge_hash_mask_ > 0 && bridge_voxel_keys_.is_valid())
                ? reinterpret_cast<const uint64_t*>(bridge_voxel_keys_.data_ptr())
                : nullptr;
        const int32_t* bridge_payload_ptr =
            (num_bridge_surfels_ > 0 && bridge_voxel_payload_idx_.is_valid())
                ? bridge_voxel_payload_idx_.ptr<int32_t>()
                : nullptr;
        const float4* bridge_pos_ptr =
            (num_bridge_surfels_ > 0 && bridge_surfel_pos_.is_valid())
                ? reinterpret_cast<const float4*>(bridge_surfel_pos_.ptr<float>())
                : nullptr;
        const float4* bridge_nrm_ptr =
            (num_bridge_surfels_ > 0 && bridge_surfel_nrm_.is_valid())
                ? reinterpret_cast<const float4*>(bridge_surfel_nrm_.ptr<float>())
                : nullptr;
        const uint64_t* visual_ptr =
            (visual_hash_mask_ > 0 && visual_voxel_keys_.is_valid())
                ? reinterpret_cast<const uint64_t*>(visual_voxel_keys_.data_ptr())
                : nullptr;
        const float4* spheres_ptr =
            (corridor_count_ > 0 && corridor_spheres_.is_valid())
                ? reinterpret_cast<const float4*>(corridor_spheres_.ptr<float>())
                : nullptr;
        const float* anchors_ptr =
            (near_cam_count_ > 0 && near_cam_anchors_.is_valid()) ? near_cam_anchors_.ptr<float>() : nullptr;

        auto valid_j16 = [&](const ShellAdamParam& p) -> bool {
            return p.joint_bits == 16 && p.packed != nullptr && p.bounds != nullptr && p.num_rows >= num_splats;
        };
        uint8_t* adam_means_packed = valid_j16(adam_state.means) ? adam_state.means.packed : nullptr;
        float* adam_means_bounds = adam_means_packed ? adam_state.means.bounds : nullptr;
        uint8_t* adam_scaling_packed = valid_j16(adam_state.scaling) ? adam_state.scaling.packed : nullptr;
        float* adam_scaling_bounds = adam_scaling_packed ? adam_state.scaling.bounds : nullptr;
        uint8_t* adam_rot_packed = valid_j16(adam_state.rotation) ? adam_state.rotation.packed : nullptr;
        float* adam_rot_bounds = adam_rot_packed ? adam_state.rotation.bounds : nullptr;
        uint8_t* adam_op_packed = valid_j16(adam_state.opacity) ? adam_state.opacity.packed : nullptr;
        float* adam_op_bounds = adam_op_packed ? adam_state.opacity.bounds : nullptr;

        if (!lidar_core_mask_.is_valid() || lidar_core_mask_.numel() != num_splats) {
            lidar_core_mask_ = core::Tensor::zeros_bool({num_splats}, core::Device::CUDA);
        }
        if (!raw_support_mask_.is_valid() || raw_support_mask_.numel() != num_splats) {
            raw_support_mask_ = core::Tensor::zeros_bool({num_splats}, core::Device::CUDA);
        }
        if (!solid_band_mask_.is_valid() || solid_band_mask_.numel() != num_splats) {
            solid_band_mask_ = core::Tensor::zeros_bool({num_splats}, core::Device::CUDA);
        }
        if (!bridge_candidate_mask_.is_valid() || bridge_candidate_mask_.numel() != num_splats) {
            bridge_candidate_mask_ = core::Tensor::zeros_bool({num_splats}, core::Device::CUDA);
        }
        if (!flat_class_mask_.is_valid() || flat_class_mask_.numel() != num_splats) {
            flat_class_mask_ = core::Tensor::zeros_bool({num_splats}, core::Device::CUDA);
        }
        if (!planar_surfel_mask_.is_valid() || planar_surfel_mask_.numel() != num_splats) {
            planar_surfel_mask_ = core::Tensor::zeros_bool({num_splats}, core::Device::CUDA);
        }
        if (!zone_b_supported_mask_.is_valid() || zone_b_supported_mask_.numel() != num_splats) {
            zone_b_supported_mask_ = core::Tensor::zeros_bool({num_splats}, core::Device::CUDA);
        }
        if (!splat_zone_flags_.is_valid() || splat_zone_flags_.numel() != num_splats) {
            splat_zone_flags_ = core::Tensor::zeros({num_splats}, core::Device::CUDA, core::DataType::UInt8);
        }
        lidar_core_mask_.set_stream(stream);
        raw_support_mask_.set_stream(stream);
        solid_band_mask_.set_stream(stream);
        bridge_candidate_mask_.set_stream(stream);
        flat_class_mask_.set_stream(stream);
        planar_surfel_mask_.set_stream(stream);
        zone_b_supported_mask_.set_stream(stream);
        splat_zone_flags_.set_stream(stream);

        float up_x = up_axis[0], up_y = up_axis[1], up_z = up_axis[2];
        const float up_n = std::sqrt(up_x * up_x + up_y * up_y + up_z * up_z);
        const bool has_up_axis = std::isfinite(up_n) && up_n > 1e-6f;
        if (has_up_axis) {
            up_x /= up_n;
            up_y /= up_n;
            up_z /= up_n;
        } else {
            up_x = up_y = up_z = 0.0f;
        }

        enforce_support_shell_kernel<<<blocks, kThreads, 0, stream>>>(
            means.ptr<float>(), raw_opacities.ptr<float>(),
            scaling_ptr, rotations_ptr,
            frozen_ptr, frozen_n, deleted_ptr, deleted_n, num_splats,
            fine_ptr, fine_payload_ptr, fine_pos_ptr, fine_nrm_ptr, fine_line_ptr, fine_subvoxel_ptr, fine_solid_ptr,
            fine_hash_mask_, 1.0f / fine_voxel_size_, fine_voxel_size_,
            coarse_ptr, coarse_payload_ptr, coarse_pos_ptr, coarse_nrm_ptr,
            coarse_hash_mask_, 1.0f / coarse_voxel_size_, coarse_voxel_size_,
            bridge_ptr, bridge_payload_ptr, bridge_pos_ptr, bridge_nrm_ptr,
            bridge_hash_mask_, (bridge_voxel_size_ > 0.0f) ? (1.0f / bridge_voxel_size_) : 0.0f,
            visual_ptr, visual_hash_mask_,
            oriented_normals_,
            spheres_ptr, corridor_count_,
            anchors_ptr, near_cam_count_,
            near_field_radius_ * near_field_radius_,
            mid_field_radius_ * mid_field_radius_,
            zone_b_ang_cap_,
            up_x, up_y, up_z, has_up_axis,
            shell_center_[0], shell_center_[1], shell_center_[2], shell_far_sky_r2_,
            allow_distant_sky,
            project_surface,
            max_flatness_ratio,
            floater_only_mode,
            adam_means_packed, adam_means_bounds,
            adam_scaling_packed, adam_scaling_bounds,
            adam_rot_packed, adam_rot_bounds,
            adam_op_packed, adam_op_bounds,
            lidar_core_mask_.ptr<bool>(),
            raw_support_mask_.ptr<bool>(),
            solid_band_mask_.ptr<bool>(),
            bridge_candidate_mask_.ptr<bool>(),
            flat_class_mask_.ptr<bool>(),
            planar_surfel_mask_.ptr<bool>(),
            zone_b_supported_mask_.ptr<bool>(),
            splat_zone_flags_.ptr<uint8_t>(),
            fs_count_dev_.ptr<int32_t>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.enforce_shell");

        if (!readback_count) {
            return 0;
        }
        int32_t count_host = 0;
        LFS_CUDA_CHECK(cudaMemcpyAsync(&count_host, fs_count_dev_.ptr<int32_t>(), sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        return static_cast<size_t>(std::max<int32_t>(0, count_host));
    }

    void LidarPriorProjector::for_each_splat_mask(
        const std::function<void(core::Tensor&)>& visit,
        const size_t expected_n) {
        if (!visit || expected_n == 0) {
            return;
        }
        for (auto* mask : {&lidar_core_mask_, &raw_support_mask_, &solid_band_mask_,
                           &bridge_candidate_mask_, &flat_class_mask_, &planar_surfel_mask_,
                           &zone_b_supported_mask_, &splat_zone_flags_}) {
            if (mask->is_valid() && mask->ndim() == 1 && mask->numel() == expected_n &&
                mask->is_contiguous()) {
                visit(*mask);
            }
        }
    }

} // namespace lfs::training
