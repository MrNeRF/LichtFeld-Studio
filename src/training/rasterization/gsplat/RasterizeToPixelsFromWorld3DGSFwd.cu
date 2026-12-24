/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include "Cameras.cuh"
#include "Common.h"
#include "FromWorldRay.cuh"
#include "GeometryFeatures.h"
#include "Rasterization.h"
#include "Utils.cuh"

namespace gsplat_lfs {

    namespace cg = cooperative_groups;

    // 16x16 tile, 128 threads = 4 warps mapped to four 8x8 quadrants, two horizontally
    // adjacent pixels per thread; all 128 threads cooperate to stage 128 splats per batch.
    constexpr uint32_t kFwdDualThreads = 128u;
    constexpr uint32_t kFwdDualBatch = 128u;

    ////////////////////////////////////////////////////////////////
    // Forward Dual-Pixel Kernel (CDIM == 3, 16x16 CTA)
    ////////////////////////////////////////////////////////////////

    template <bool kStagedOrigin>
    __device__ __forceinline__ void eval_fwd_pixel(
        const vec3& ray_d,
        const mat3& iscl_rot,
        const vec3& gro,
        const float3& rgb,
        const float opac,
        const float max_gray_dist,
        const uint32_t isect_id,
        float& T,
        float (&pix_out)[3],
        uint32_t& cur_idx,
        bool& done) {
        const vec3 grd_raw = iscl_rot * ray_d;
        bool use_fast = (max_gray_dist >= 0.0f);
        if constexpr (!kStagedOrigin) {
            if (use_fast) {
                const float gro_max = fmaxf(fabsf(gro.x), fmaxf(fabsf(gro.y), fabsf(gro.z)));
                use_fast = (gro_max >= 1e-7f && gro_max <= 1e7f);
            }
        }
        float grayDist;
        if (use_fast) {
            if (!(glm::dot(grd_raw, gro) < 0.0f)) {
                return;
            }
            const float grd_sq = glm::dot(grd_raw, grd_raw);
            const vec3 c = glm::cross(grd_raw, gro);
            const float c_sq = glm::dot(c, c);
            if (!(c_sq <= max_gray_dist * grd_sq)) {
                return;
            }
            grayDist = c_sq / grd_sq;
        } else {
            const vec3 grd = safe_normalize(grd_raw);
            if (!(glm::dot(grd, gro) < 0.0f)) {
                return;
            }
            const vec3 gcrod = glm::cross(grd, gro);
            grayDist = glm::dot(gcrod, gcrod);
        }
        if (!(grayDist >= 0.0f) || !isfinite(grayDist)) {
            return;
        }
        const float raw_alpha = opac * __expf(-0.5f * grayDist);
        if (!(raw_alpha >= ALPHA_THRESHOLD) || !isfinite(raw_alpha)) {
            return;
        }
        const float alpha = fminf(0.999f, raw_alpha);

        const float next_T = T * (1.0f - alpha);
        if (next_T <= 1e-4f) { // this pixel is done: exclusive
            done = true;
            return;
        }

        const float vis = alpha * T;
        pix_out[0] += rgb.x * vis;
        pix_out[1] += rgb.y * vis;
        pix_out[2] += rgb.z * vis;
        cur_idx = isect_id;
        T = next_T;
    }

    template <bool kPerfectPinhole, bool kStagedOrigin>
    __device__ __forceinline__ void init_fwd_dual_pixel(
        const uint32_t i,
        const uint32_t j,
        const uint32_t image_width,
        const uint32_t image_height,
        const size_t num_pix,
        const GlobalShutterPose& pose,
        const uint32_t band_y0,
        const float4* ray_d_band,
        const float4* ray_o_band,
        const float2* camera_rays_oct,
        const float* render_colors,
        const float* render_alphas,
        const bool shared_origin,
        vec3& ray_d,
        vec3& ray_o,
        bool& done) {
        const bool inside = (i < image_height && j < image_width);
        const int64_t pix_id = static_cast<int64_t>(i) * image_width + j;
        ray_d = vec3(0.0f);
        ray_o = shared_origin ? pose.origin() : vec3(0.0f);
        bool ray_valid = false;
        if (inside) {
            if constexpr (kPerfectPinhole) {
                const CameraRay camera_ray =
                    perfect_pinhole_camera_ray(pose, static_cast<float>(j) + 0.5f, static_cast<float>(i) + 0.5f);
                ray_d = pose.to_world(camera_ray.ray_dir);
                ray_valid = camera_ray.valid_flag;
            } else if (camera_rays_oct != nullptr) {
                const CameraRay camera_ray = decode_camera_ray_oct(camera_rays_oct[pix_id]);
                ray_d = pose.to_world(camera_ray.ray_dir);
                ray_valid = camera_ray.valid_flag;
            } else if (shared_origin) {
                ray_d = vec3(
                    render_colors[pix_id],
                    render_colors[num_pix + pix_id],
                    render_colors[2u * num_pix + pix_id]);
                ray_valid = render_alphas[pix_id] != 0.0f;
            } else {
                const size_t band_pix = static_cast<size_t>(i - band_y0) * image_width + j;
                const float4 d = ray_d_band[band_pix];
                const float4 o = ray_o_band[band_pix];
                ray_d = vec3(d.x, d.y, d.z);
                ray_o = vec3(o.x, o.y, o.z);
                ray_valid = d.w != 0.0f;
            }
        }
        done = !ray_valid;
    }

    template <typename scalar_t, bool kPerfectPinhole, bool kStagedOrigin, bool kBatched, bool kMipFilter>
    __global__ void __launch_bounds__(kFwdDualThreads, 7)
        rasterize_to_pixels_from_world_3dgs_fwd_dual_kernel(
            const uint32_t C,
            const uint32_t N,
            const uint32_t n_isects,
            const bool packed,
            const vec3* __restrict__ means,
            const vec4* __restrict__ quats,
            const vec3* __restrict__ scales,
            const scalar_t* __restrict__ colors,
            const scalar_t* __restrict__ opacities,
            const scalar_t* __restrict__ backgrounds,
            const scalar_t* __restrict__ bg_images,
            const bool* __restrict__ masks,
            const scalar_t* __restrict__ compensations,
            const scalar_t* __restrict__ dilations,
            const uint32_t image_width,
            const uint32_t image_height,
            const uint32_t tile_size,
            const uint32_t tile_width,
            const uint32_t tile_height,
            const scalar_t* __restrict__ viewmats0,
            const scalar_t* __restrict__ Ks,
            const CameraModelType /*camera_model_type*/,
            const uint32_t block_y_offset,
            const float4* __restrict__ ray_d_band,
            const float4* __restrict__ ray_o_band,
            const float2* __restrict__ camera_rays_oct,
            const int32_t* __restrict__ tile_offsets,
            const int32_t* __restrict__ flatten_ids,
            const float* __restrict__ means2d,
            const int32_t* __restrict__ radii,
            scalar_t* __restrict__ render_colors,
            scalar_t* __restrict__ render_alphas,
            int32_t* __restrict__ last_ids,
            const TileRange tiles,
            const bool /*surface_depth*/) {
        static_assert(!kPerfectPinhole || kStagedOrigin);

        auto block = cg::this_thread_block();
        const uint32_t cid = block.group_index().x;
        const uint32_t band_y0 = block_y_offset * 16u;
        const uint32_t block_y0 = band_y0 + block.group_index().y * 16u;
        const uint32_t block_x0 = block.group_index().z * 16u;
        const uint32_t tile_id =
            (block_y0 / tile_size) * tile_width + (block_x0 / tile_size);
        if constexpr (kBatched) {
            if (tile_id < tiles.begin || tile_id >= tiles.end)
                return;
        }

        // 4 warps = four 8x8 quadrants; each thread owns 2 horizontally adjacent pixels.
        const uint32_t tr = block.thread_rank();
        const uint32_t warp_id = tr >> 5;
        const uint32_t lane = tr & 31u;
        const uint32_t qx = warp_id & 1u;
        const uint32_t qy = warp_id >> 1;
        const uint32_t lx = lane & 3u;
        const uint32_t ly = lane >> 2;
        const uint32_t i = block_y0 + qy * 8u + ly;
        const uint32_t j0 = block_x0 + qx * 8u + lx * 2u;
        const uint32_t j1 = j0 + 1u;

        const size_t num_pix = static_cast<size_t>(image_height) * image_width;
        const size_t cam_tiles = static_cast<size_t>(tile_height) * tile_width;
        tile_offsets += static_cast<size_t>(cid) * cam_tiles;
        render_colors += static_cast<size_t>(cid) * num_pix * 3u;
        render_alphas += static_cast<size_t>(cid) * num_pix;
        last_ids += static_cast<size_t>(cid) * num_pix;
        if (backgrounds != nullptr) {
            backgrounds += static_cast<size_t>(cid) * 3u;
        }
        if (bg_images != nullptr) {
            bg_images += static_cast<size_t>(cid) * 3u * num_pix;
        }
        if (masks != nullptr) {
            masks += static_cast<size_t>(cid) * cam_tiles;
        }

        auto write_empty_pixel = [&](const bool in, const int64_t pid) {
            if (!in)
                return;
            render_alphas[pid] = 0.0f;
            last_ids[pid] = 0;
#pragma unroll
            for (uint32_t k = 0; k < 3u; ++k) {
                float bg_val = 0.0f;
                if (bg_images != nullptr) {
                    bg_val = bg_images[static_cast<size_t>(k) * num_pix + pid];
                } else if (backgrounds != nullptr) {
                    bg_val = backgrounds[k];
                }
                render_colors[chw_pix(k, pid, image_height, image_width)] = bg_val;
            }
        };

        if (masks != nullptr && !masks[tile_id]) {
            write_empty_pixel(i < image_height && j0 < image_width, static_cast<int64_t>(i) * image_width + j0);
            write_empty_pixel(i < image_height && j1 < image_width, static_cast<int64_t>(i) * image_width + j1);
            return;
        }

        // Static shared memory stays a multiple of 16 bytes so s[] stays float4-aligned.
        __shared__ GlobalShutterPose s_pose;
        __shared__ uint32_t s_warp_bits[4][4];
        const bool shared_origin = kStagedOrigin || ray_o_band == nullptr;
        if (shared_origin) {
            if (tr == 0u)
                init_global_shutter_pose(s_pose, viewmats0 + cid * 16u, Ks + cid * 9u);
            block.sync();
        }

        vec3 ray_d0, ray_o0, ray_d1, ray_o1;
        bool done0 = true, done1 = true;
        init_fwd_dual_pixel<kPerfectPinhole, kStagedOrigin>(
            i, j0, image_width, image_height, num_pix, s_pose, band_y0,
            ray_d_band, ray_o_band, camera_rays_oct, render_colors, render_alphas, shared_origin,
            ray_d0, ray_o0, done0);
        init_fwd_dual_pixel<kPerfectPinhole, kStagedOrigin>(
            i, j1, image_width, image_height, num_pix, s_pose, band_y0,
            ray_d_band, ray_o_band, camera_rays_oct, render_colors, render_alphas, shared_origin,
            ray_d1, ray_o1, done1);

        const int32_t range_start = tile_offsets[tile_id];
        const int32_t range_end = tile_offsets[tile_id + 1];
        const uint32_t num_batches =
            (range_end > range_start)
                ? static_cast<uint32_t>((range_end - range_start + static_cast<int32_t>(kFwdDualBatch) - 1) /
                                        static_cast<int32_t>(kFwdDualBatch))
                : 0u;

        extern __shared__ float4 s[];
        float4* splat_batch = s;
        float* max_gray_dist_batch = reinterpret_cast<float*>(&splat_batch[kFwdDualBatch * 4u]);

        const float bx0_f = static_cast<float>(block_x0);
        const float by0_f = static_cast<float>(block_y0);
        const vec3 cam_o = kStagedOrigin ? s_pose.origin() : vec3(0.0f);

        float T0 = 1.0f, T1 = 1.0f;
        uint32_t cur_idx0 = 0u, cur_idx1 = 0u;
        float pix_out0[3] = {0.f, 0.f, 0.f};
        float pix_out1[3] = {0.f, 0.f, 0.f};

        for (uint32_t b = 0; b < num_batches; ++b) {
            if (__syncthreads_count(done0 && done1) >= kFwdDualThreads) {
                break;
            }

            const uint32_t batch_start = static_cast<uint32_t>(range_start) + kFwdDualBatch * b;
            const uint32_t idx = batch_start + tr;
            uint8_t qmask = 0u;
            if (idx < static_cast<uint32_t>(range_end)) {
                const int32_t g = flatten_ids[idx];
                qmask = compute_quad_mask_16x16(means2d, radii, g, bx0_f, by0_f);
                if (qmask != 0u) {
                    float opac = activated_opacity(opacities[g]);
                    if constexpr (kMipFilter) {
                        if (compensations != nullptr)
                            opac *= compensations[g];
                    }
                    if (isfinite(opac) && opac >= ALPHA_THRESHOLD) {
                        const float3 xyz_f = load_float3(reinterpret_cast<const float*>(&means[g]));
                        vec3 scale = activated_scale(scales[g]);
                        if constexpr (kMipFilter) {
                            if (dilations != nullptr)
                                scale = dilated_scale(scale, dilations[g]);
                        }
                        const mat3 iscl_rot = inverse_scale_rotation(quat_to_rotmat(quats[g]), scale);
                        vec3 w(xyz_f.x, xyz_f.y, xyz_f.z);
                        if constexpr (kStagedOrigin)
                            w = iscl_rot * (cam_o - w);
                        const float3 c = load_float3(colors + static_cast<size_t>(g) * 3u);
                        float4* const splat = &splat_batch[tr * 4u];
                        splat[0] = make_float4(iscl_rot[0].x, iscl_rot[0].y, iscl_rot[0].z, w.x);
                        splat[1] = make_float4(iscl_rot[1].x, iscl_rot[1].y, iscl_rot[1].z, w.y);
                        splat[2] = make_float4(iscl_rot[2].x, iscl_rot[2].y, iscl_rot[2].z, w.z);
                        splat[3] = make_float4(c.x, c.y, c.z, opac);

                        const float min_s = fminf(scale.x, fminf(scale.y, scale.z));
                        const float max_s = fmaxf(scale.x, fmaxf(scale.y, scale.z));
                        bool safe_range = (min_s >= 1e-7f && max_s <= 1e7f);
                        if constexpr (kStagedOrigin) {
                            const float gro_max = fmaxf(fabsf(w.x), fmaxf(fabsf(w.y), fabsf(w.z)));
                            safe_range = safe_range && (gro_max >= 1e-7f && gro_max <= 1e7f);
                        }
                        max_gray_dist_batch[tr] = safe_range ? (2.0f * logf(opac * 255.0f) + 1e-3f) : -2.0f;
                    } else {
                        qmask = 0u;
                    }
                }
            }
            const uint32_t m0 = __ballot_sync(0xffffffffu, (qmask & 1u) != 0u);
            const uint32_t m1 = __ballot_sync(0xffffffffu, (qmask & 2u) != 0u);
            const uint32_t m2 = __ballot_sync(0xffffffffu, (qmask & 4u) != 0u);
            const uint32_t m3 = __ballot_sync(0xffffffffu, (qmask & 8u) != 0u);
            if (lane == 0u) {
                s_warp_bits[0][warp_id] = m0;
                s_warp_bits[1][warp_id] = m1;
                s_warp_bits[2][warp_id] = m2;
                s_warp_bits[3][warp_id] = m3;
            }

            block.sync();

            if (!__all_sync(0xffffffffu, done0 && done1)) {
                const uint32_t batch_size = min(kFwdDualBatch, static_cast<uint32_t>(range_end) - batch_start);
                bool warp_done = false;
#pragma unroll
                for (uint32_t chunk = 0u; chunk < 4u && !warp_done; ++chunk) {
                    const uint32_t chunk_base = chunk << 5;
                    if (chunk_base >= batch_size)
                        break;
                    uint32_t mask = s_warp_bits[warp_id][chunk];
                    if (batch_size < chunk_base + 32u) {
                        mask &= ((1u << (batch_size - chunk_base)) - 1u);
                    }
                    while (mask != 0u) {
                        const uint32_t bit = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= mask - 1u;
                        const uint32_t t = chunk_base + bit;
                        const float4 c0 = splat_batch[t * 4u + 0u];
                        const float4 c1 = splat_batch[t * 4u + 1u];
                        const float4 c2 = splat_batch[t * 4u + 2u];
                        const float4 c3 = splat_batch[t * 4u + 3u];
                        const float max_gray_dist = max_gray_dist_batch[t];
                        const mat3 iscl_rot(c0.x, c0.y, c0.z, c1.x, c1.y, c1.z, c2.x, c2.y, c2.z);
                        const vec3 w(c0.w, c1.w, c2.w);
                        const float3 rgb = make_float3(c3.x, c3.y, c3.z);
                        const float opac = c3.w;
                        const uint32_t isect_id = batch_start + t;
                        if (!done0) {
                            const vec3 gro0 = kStagedOrigin ? w : (iscl_rot * (ray_o0 - w));
                            eval_fwd_pixel<kStagedOrigin>(
                                ray_d0, iscl_rot, gro0, rgb, opac, max_gray_dist, isect_id,
                                T0, pix_out0, cur_idx0, done0);
                        }
                        if (!done1) {
                            const vec3 gro1 = kStagedOrigin ? w : (iscl_rot * (ray_o1 - w));
                            eval_fwd_pixel<kStagedOrigin>(
                                ray_d1, iscl_rot, gro1, rgb, opac, max_gray_dist, isect_id,
                                T1, pix_out1, cur_idx1, done1);
                        }
                        if (__all_sync(0xffffffffu, done0 && done1)) {
                            warp_done = true;
                            break;
                        }
                    }
                }
            }
        }

        auto write_pixel = [&](const bool in, const int64_t pid, const float T,
                               const float(&pix_out)[3], const uint32_t cur_idx) {
            if (!in)
                return;
            render_alphas[pid] = 1.0f - T;
#pragma unroll
            for (uint32_t k = 0; k < 3u; ++k) {
                float bg_val = 0.0f;
                if (bg_images != nullptr) {
                    bg_val = bg_images[static_cast<size_t>(k) * num_pix + pid];
                } else if (backgrounds != nullptr) {
                    bg_val = backgrounds[k];
                }
                render_colors[chw_pix(k, pid, image_height, image_width)] = pix_out[k] + T * bg_val;
            }
            last_ids[pid] = static_cast<int32_t>(cur_idx);
        };
        if (i < image_height) {
            const int64_t row_base = static_cast<int64_t>(i) * image_width;
            write_pixel(j0 < image_width, row_base + j0, T0, pix_out0, cur_idx0);
            write_pixel(j1 < image_width, row_base + j1, T1, pix_out1, cur_idx1);
        }
    }

    ////////////////////////////////////////////////////////////////
    // General Forward Kernel (CDIM = 1, 4, 8 and small tiles)
    ////////////////////////////////////////////////////////////////

    // Rays come from one of four places: computed inline (kPerfectPinhole), decoded from cached
    // camera rays (global shutter, camera_rays_oct != nullptr), left in the render targets by
    // launch_precompute_world_rays_fwd (global shutter), or read from a row band (rolling
    // shutter, ray_o_band != nullptr).
    // kStagedOrigin: three channels and one origin per camera, so gro is staged once per gaussian.
    // kMipFilter is a template parameter so the unfiltered kernel carries none of the filter's code.
    template <uint32_t CDIM, typename scalar_t, bool kPerfectPinhole, bool kStagedOrigin, bool kBatched, bool kMipFilter>
    __global__ void rasterize_to_pixels_from_world_3dgs_fwd_kernel(
        const uint32_t C,
        const uint32_t N,
        const uint32_t n_isects,
        const bool packed,
        const vec3* __restrict__ means,           // [N, 3]
        const vec4* __restrict__ quats,           // [N, 4]
        const vec3* __restrict__ scales,          // [N, 3]
        const scalar_t* __restrict__ colors,      // [C, N, CDIM] or [nnz, CDIM]
        const scalar_t* __restrict__ opacities,   // [C, N] or [nnz]
        const scalar_t* __restrict__ backgrounds, // [C, CDIM] - solid color (mutually exclusive with bg_images)
        const scalar_t* __restrict__ bg_images,   // [C, CDIM, H, W] - per-pixel background (mutually exclusive with backgrounds)
        const bool* __restrict__ masks,           // [C, tile_height, tile_width]
        const scalar_t* __restrict__ compensations,
        const scalar_t* __restrict__ dilations,
        const uint32_t image_width,
        const uint32_t image_height,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        // camera model
        const scalar_t* __restrict__ viewmats0, // [C, 4, 4]
        const scalar_t* __restrict__ Ks,        // [C, 3, 3]
        const CameraModelType camera_model_type,
        // rolling-shutter row band
        const uint32_t block_y_offset,         // first block row of this launch
        const float4* __restrict__ ray_d_band, // [band rows, image_width] direction, validity
        const float4* __restrict__ ray_o_band, // [band rows, image_width] origin
        // global-shutter camera rays, octahedral
        const float2* __restrict__ camera_rays_oct, // [image_height, image_width] or nullptr
        // intersections
        const int32_t* __restrict__ tile_offsets, // [C, tile_height, tile_width]
        const int32_t* __restrict__ flatten_ids,  // [n_isects]
        const float* __restrict__ means2d,        // [C, N, 2] optional AABB cull
        const int32_t* __restrict__ radii,        // [C, N, 2] optional AABB cull
        scalar_t* __restrict__ render_colors,     // [C, CDIM, image_height, image_width]
        scalar_t* __restrict__ render_alphas,     // [C, image_height, image_width, 1]
        int32_t* __restrict__ last_ids,           // [C, image_height, image_width]
        const TileRange tiles,
        const bool surface_depth) {
        static_assert(!kStagedOrigin || CDIM == 3u);
        static_assert(!kPerfectPinhole || kStagedOrigin);

        auto block = cg::this_thread_block();
        const uint32_t cid = block.group_index().x;
        const uint32_t block_tile_size = block.group_dim().x;
        const uint32_t band_y0 = block_y_offset * block_tile_size;
        const uint32_t block_y0 = band_y0 + block.group_index().y * block_tile_size;
        const uint32_t block_x0 = block.group_index().z * block_tile_size;
        const uint32_t tile_id =
            (block_y0 / tile_size) * tile_width + (block_x0 / tile_size);
        if constexpr (kBatched) {
            if (tile_id < tiles.begin || tile_id >= tiles.end)
                return;
        }
        const uint32_t i = block_y0 + block.thread_index().y;
        const uint32_t j = block_x0 + block.thread_index().x;

        const size_t num_pix = static_cast<size_t>(image_height) * image_width;
        const size_t cam_tiles = static_cast<size_t>(tile_height) * tile_width;
        tile_offsets += static_cast<size_t>(cid) * cam_tiles;
        render_colors += static_cast<size_t>(cid) * num_pix * CDIM;
        render_alphas += static_cast<size_t>(cid) * num_pix;
        last_ids += static_cast<size_t>(cid) * num_pix;
        if (backgrounds != nullptr) {
            backgrounds += static_cast<size_t>(cid) * CDIM;
        }
        if (bg_images != nullptr) {
            bg_images += static_cast<size_t>(cid) * 3u * num_pix;
        }
        if (masks != nullptr) {
            masks += static_cast<size_t>(cid) * cam_tiles;
        }

        const int64_t pix_id = static_cast<int64_t>(i) * image_width + j;
        const bool inside = (i < image_height && j < image_width);

        if (masks != nullptr && !masks[tile_id]) {
            if (inside) {
                render_alphas[pix_id] = 0.0f;
                last_ids[pix_id] = 0;
#pragma unroll
                for (uint32_t k = 0; k < CDIM; ++k) {
                    float bg_val = 0.0f;
                    if (bg_images != nullptr && k < 3u) {
                        bg_val = bg_images[static_cast<size_t>(k) * num_pix + pix_id];
                    } else if (backgrounds != nullptr && k < 3u) {
                        bg_val = backgrounds[k];
                    }
                    render_colors[chw_pix(k, pix_id, image_height, image_width)] = bg_val;
                }
            }
            return;
        }

        const uint32_t tr = block.thread_rank();

        __shared__ GlobalShutterPose s_pose;
        const bool shared_origin = kStagedOrigin || ray_o_band == nullptr;
        if (shared_origin) {
            if (tr == 0u)
                init_global_shutter_pose(s_pose, viewmats0 + cid * 16u, Ks + cid * 9u);
            block.sync();
        }

        vec3 ray_d(0.0f);
        vec3 ray_o(0.0f);
        bool ray_valid = false;
        if (shared_origin)
            ray_o = s_pose.origin();
        if (inside) {
            if constexpr (kPerfectPinhole) {
                const CameraRay camera_ray =
                    perfect_pinhole_camera_ray(s_pose, (float)j + 0.5f, (float)i + 0.5f);
                ray_d = s_pose.to_world(camera_ray.ray_dir);
                ray_valid = camera_ray.valid_flag;
            } else if (camera_rays_oct != nullptr) {
                const CameraRay camera_ray = decode_camera_ray_oct(camera_rays_oct[pix_id]);
                ray_d = s_pose.to_world(camera_ray.ray_dir);
                ray_valid = camera_ray.valid_flag;
            } else if (shared_origin) {
                if constexpr (CDIM == 1u) {
                    ray_d = vec3(render_colors[pix_id], render_alphas[pix_id], __int_as_float(last_ids[pix_id]));
                    ray_valid = (__float_as_uint(ray_d.x) & 0x7fffffffu) <= 0x7f800000u;
                } else {
                    ray_d = vec3(render_colors[pix_id],
                                 render_colors[num_pix + pix_id],
                                 render_colors[2u * num_pix + pix_id]);
                    ray_valid = render_alphas[pix_id] != 0.0f;
                }
            } else {
                const size_t band_pix = static_cast<size_t>(i - band_y0) * image_width + j;
                const float4 d = ray_d_band[band_pix];
                const float4 o = ray_o_band[band_pix];
                ray_d = vec3(d.x, d.y, d.z);
                ray_o = vec3(o.x, o.y, o.z);
                ray_valid = d.w != 0.0f;
            }
        }
        bool done = !ray_valid;

        constexpr uint32_t kDepthCh = (CDIM == 1u) ? 0u : 3u;
        float sigma_px = 1.0f;
        if constexpr (CDIM != 3u) {
            if (camera_model_type == CameraModelType::PINHOLE) {
                const scalar_t* v = viewmats0 + cid * 16;
                sigma_px = v[8] * ray_d.x + v[9] * ray_d.y + v[10] * ray_d.z;
            }
        }

        int32_t range_start = tile_offsets[tile_id];
        int32_t range_end = tile_offsets[tile_id + 1];
        const uint32_t block_size = block.size();
        const uint32_t stage_n =
            (CDIM == 3 && block_size == 256u) ? 128u : block_size;
        uint32_t num_batches =
            (range_end > range_start) ? static_cast<uint32_t>((range_end - range_start + stage_n - 1) / stage_n) : 0u;

        extern __shared__ float4 s[];
        float4* splat_batch = s;
        float* rgbs_batch = nullptr;
        mat3* iscl_rot_batch = nullptr;
        float* max_gray_dist_batch = nullptr;
        uint8_t* rowpair_mask_batch = nullptr;
        if constexpr (CDIM == 3u) {
            max_gray_dist_batch = reinterpret_cast<float*>(&splat_batch[stage_n * 4u]);
            rowpair_mask_batch = reinterpret_cast<uint8_t*>(&max_gray_dist_batch[stage_n]);
        } else {
            rgbs_batch = reinterpret_cast<float*>(&splat_batch[stage_n]);
            iscl_rot_batch = reinterpret_cast<mat3*>(&rgbs_batch[stage_n * CDIM]);
            max_gray_dist_batch = reinterpret_cast<float*>(&iscl_rot_batch[stage_n]);
            rowpair_mask_batch = reinterpret_cast<uint8_t*>(&max_gray_dist_batch[stage_n]);
        }

        const float bx0_f = static_cast<float>(block_x0);
        const float by0_f = static_cast<float>(block_y0);
        const float block_tile_f = static_cast<float>(block_tile_size);
        const uint8_t warp_row_bit = (block_tile_size == 16u)
                                         ? static_cast<uint8_t>(1u << (tr >> 5))
                                         : 0xffu;

        float T = 1.0f;
        uint32_t cur_idx = 0;

        float pix_out[CDIM] = {0.f};
        for (uint32_t b = 0; b < num_batches; ++b) {
            if (__syncthreads_count(done) >= block_size) {
                break;
            }

            uint32_t batch_start = range_start + stage_n * b;
            uint32_t idx = batch_start + tr;
            if (tr < stage_n) {
                uint8_t rmask = 0u;
                if (idx < static_cast<uint32_t>(range_end)) {
                    int32_t g = flatten_ids[idx];
                    rmask = compute_rowpair_mask_16x16(means2d, radii, g, bx0_f, by0_f, block_tile_f);
                    if (rmask != 0u) {
                        float opac = activated_opacity(opacities[g]);
                        if constexpr (kMipFilter) {
                            if (compensations != nullptr)
                                opac *= compensations[g];
                        }
                        if (isfinite(opac) && opac >= ALPHA_THRESHOLD) {
                            const float3 xyz_f = load_float3(reinterpret_cast<const float*>(&means[g]));
                            vec3 scale = activated_scale(scales[g]);
                            if constexpr (kMipFilter) {
                                if (dilations != nullptr)
                                    scale = dilated_scale(scale, dilations[g]);
                            }
                            const mat3 iscl_rot = inverse_scale_rotation(quat_to_rotmat(quats[g]), scale);
                            const float min_s = fminf(scale.x, fminf(scale.y, scale.z));
                            const float max_s = fmaxf(scale.x, fmaxf(scale.y, scale.z));
                            bool safe_range = (min_s >= 1e-7f && max_s <= 1e7f);
                            if constexpr (CDIM == 3) {
                                vec3 w = vec3(xyz_f.x, xyz_f.y, xyz_f.z);
                                if constexpr (kStagedOrigin) {
                                    w = iscl_rot * (ray_o - w);
                                    const float gro_max = fmaxf(fabsf(w.x), fmaxf(fabsf(w.y), fabsf(w.z)));
                                    safe_range = safe_range && (gro_max >= 1e-7f && gro_max <= 1e7f);
                                }
                                const float3 c = load_float3(colors + static_cast<size_t>(g) * 3u);
                                float4* splat = &splat_batch[tr * 4u];
                                splat[0] = make_float4(iscl_rot[0].x, iscl_rot[0].y, iscl_rot[0].z, w.x);
                                splat[1] = make_float4(iscl_rot[1].x, iscl_rot[1].y, iscl_rot[1].z, w.y);
                                splat[2] = make_float4(iscl_rot[2].x, iscl_rot[2].y, iscl_rot[2].z, w.z);
                                splat[3] = make_float4(c.x, c.y, c.z, opac);
                            } else {
                                splat_batch[tr] = make_float4(xyz_f.x, xyz_f.y, xyz_f.z, opac);
                                iscl_rot_batch[tr] = iscl_rot;
                                if constexpr (CDIM == 4) {
                                    const float4 c = load_float4(colors + static_cast<size_t>(g) * 4u);
                                    rgbs_batch[tr * 4u + 0] = c.x;
                                    rgbs_batch[tr * 4u + 1] = c.y;
                                    rgbs_batch[tr * 4u + 2] = c.z;
                                    rgbs_batch[tr * 4u + 3] = c.w;
                                } else {
#pragma unroll
                                    for (uint32_t k = 0; k < CDIM; ++k) {
                                        rgbs_batch[tr * CDIM + k] = colors[static_cast<size_t>(g) * CDIM + k];
                                    }
                                }
                            }
                            max_gray_dist_batch[tr] =
                                safe_range ? (2.0f * logf(opac * 255.0f) + 1e-3f) : -2.0f;
                        } else {
                            rmask = 0u;
                        }
                    }
                }
                rowpair_mask_batch[tr] = rmask;
            }

            block.sync();

            uint32_t batch_size = min(stage_n, static_cast<uint32_t>(range_end) - batch_start);
            for (uint32_t t = 0; (t < batch_size) && !done; ++t) {
                if ((rowpair_mask_batch[t] & warp_row_bit) == 0u) {
                    continue;
                }
                float opac;
                float3 rgb = {0.f, 0.f, 0.f};
                vec3 xyz;
                vec3 gro;
                mat3 iscl_rot;
                if constexpr (CDIM == 3) {
                    const float4 c0 = splat_batch[t * 4u + 0u];
                    const float4 c1 = splat_batch[t * 4u + 1u];
                    const float4 c2 = splat_batch[t * 4u + 2u];
                    const float4 c3 = splat_batch[t * 4u + 3u];
                    iscl_rot = mat3(c0.x, c0.y, c0.z, c1.x, c1.y, c1.z, c2.x, c2.y, c2.z);
                    if constexpr (kStagedOrigin)
                        gro = vec3(c0.w, c1.w, c2.w);
                    else
                        gro = iscl_rot * (ray_o - vec3(c0.w, c1.w, c2.w));
                    rgb = make_float3(c3.x, c3.y, c3.z);
                    opac = c3.w;
                } else {
                    const float4 xyz_opac = splat_batch[t];
                    opac = xyz_opac.w;
                    xyz = vec3(xyz_opac.x, xyz_opac.y, xyz_opac.z);
                    iscl_rot = iscl_rot_batch[t];
                    gro = iscl_rot * (ray_o - xyz);
                }

                const vec3 grd_raw = iscl_rot * ray_d;
                const float max_gray_dist = max_gray_dist_batch[t];
                bool use_fast = (max_gray_dist >= 0.0f);
                if constexpr (!kStagedOrigin) {
                    if (use_fast) {
                        const float gro_max = fmaxf(fabsf(gro.x), fmaxf(fabsf(gro.y), fabsf(gro.z)));
                        use_fast = (gro_max >= 1e-7f && gro_max <= 1e7f);
                    }
                }
                float grayDist;
                if (use_fast) {
                    if (!(glm::dot(grd_raw, gro) < 0.0f)) {
                        continue;
                    }
                    const float grd_sq = glm::dot(grd_raw, grd_raw);
                    const vec3 c = glm::cross(grd_raw, gro);
                    const float c_sq = glm::dot(c, c);
                    if (!(c_sq <= max_gray_dist * grd_sq)) {
                        continue;
                    }
                    grayDist = c_sq / grd_sq;
                } else {
                    const vec3 grd = safe_normalize(grd_raw);
                    if (!(glm::dot(grd, gro) < 0.0f)) {
                        continue;
                    }
                    const vec3 gcrod = glm::cross(grd, gro);
                    grayDist = glm::dot(gcrod, gcrod);
                }
                if (!(grayDist >= 0.0f) || !isfinite(grayDist)) {
                    continue;
                }
                const float power = -0.5f * grayDist;

                const float raw_alpha = opac * __expf(power);
                if (!(raw_alpha >= 1.f / 255.f) || !isfinite(raw_alpha)) {
                    continue;
                }
                const float alpha = fminf(0.999f, raw_alpha);

                const float next_T = T * (1.0f - alpha);
                if (next_T <= 1e-4f) { // this pixel is done: exclusive
                    done = true;
                    break;
                }

                const float vis = alpha * T;
                if constexpr (CDIM == 3) {
                    pix_out[0] += rgb.x * vis;
                    pix_out[1] += rgb.y * vis;
                    pix_out[2] += rgb.z * vis;
                } else {
                    float depth_val = rgbs_batch[t * CDIM + kDepthCh];
                    if (surface_depth) {
                        const float grd_m =
                            fmaxf(fabsf(grd_raw.x), fmaxf(fabsf(grd_raw.y), fabsf(grd_raw.z)));
                        if (grd_m > 1e-10f && isfinite(grd_m)) {
                            const float s = safe_rescale_factor(grd_m);
                            const float inv_ms = 1.0f / (grd_m * s);
                            const vec3 grd_u = (grd_raw * s) * inv_ms;
                            const vec3 gro_u = (gro * s) * inv_ms;
                            const float b_sq_u = glm::dot(grd_u, grd_u);
                            const float raw_t = -glm::dot(grd_u, gro_u) / b_sq_u;
                            const float rd_sq = glm::dot(ray_d, ray_d);
                            const float t_c =
                                (rd_sq > 1e-20f) ? (glm::dot(xyz - ray_o, ray_d) / rd_sq) : 0.0f;
                            if (isfinite(raw_t) && t_c > 1e-4f) {
                                const float t_lo = 0.67f * t_c;
                                const float t_hi = 2.0f * t_c;
                                const float t_clamped = fminf(fmaxf(raw_t, t_lo), t_hi);
                                depth_val = sigma_px * t_clamped;
                            }
                        }
                    }
                    if constexpr (CDIM == 4) {
                        const float4 c = load_float4(&rgbs_batch[t * 4u]);
                        pix_out[0] += c.x * vis;
                        pix_out[1] += c.y * vis;
                        pix_out[2] += c.z * vis;
                        pix_out[3] += depth_val * vis;
                    } else {
#pragma unroll
                        for (uint32_t k = 0; k < CDIM; ++k) {
                            const float ck = (k == kDepthCh) ? depth_val : rgbs_batch[t * CDIM + k];
                            pix_out[k] += ck * vis;
                        }
                    }
                }
                cur_idx = batch_start + t;

                T = next_T;
            }
        }

        if (inside) {
            render_alphas[pix_id] = 1.0f - T;
#pragma unroll
            for (uint32_t k = 0; k < CDIM; ++k) {
                float bg_val = 0.0f;
                if (bg_images != nullptr && k < 3u) {
                    bg_val = bg_images[static_cast<size_t>(k) * num_pix + pix_id];
                } else if (backgrounds != nullptr && k < 3u) {
                    bg_val = backgrounds[k];
                }
                render_colors[chw_pix(k, pix_id, image_height, image_width)] = pix_out[k] + T * bg_val;
            }
            last_ids[pix_id] = static_cast<int32_t>(cur_idx);
        }
    }

    ////////////////////////////////////////////////////////////////
    // Empty-Render Background Fill
    ////////////////////////////////////////////////////////////////

    template <uint32_t CDIM, typename scalar_t>
    __global__ void fill_empty_render_kernel(
        const uint32_t image_width,
        const uint32_t image_height,
        const scalar_t* __restrict__ backgrounds,
        const scalar_t* __restrict__ bg_images,
        scalar_t* __restrict__ render_colors,
        scalar_t* __restrict__ render_alphas,
        int32_t* __restrict__ last_ids) {
        const size_t num_pix = static_cast<size_t>(image_width) * image_height;
        const size_t pix_id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (pix_id >= num_pix)
            return;
        const size_t cid = blockIdx.y;
        const scalar_t* bg = backgrounds ? backgrounds + cid * CDIM : nullptr;
        const scalar_t* bg_img = bg_images ? bg_images + cid * 3u * num_pix : nullptr;
        scalar_t* out = render_colors + cid * CDIM * num_pix;
#pragma unroll
        for (uint32_t k = 0; k < CDIM; ++k) {
            float bg_val = 0.0f;
            if (bg_img != nullptr && k < 3u)
                bg_val = bg_img[static_cast<size_t>(k) * num_pix + pix_id];
            else if (bg != nullptr && k < 3u)
                bg_val = bg[k];
            out[static_cast<size_t>(k) * num_pix + pix_id] = bg_val;
        }
        render_alphas[cid * num_pix + pix_id] = 0.0f;
        last_ids[cid * num_pix + pix_id] = 0;
    }

    ////////////////////////////////////////////////////////////////
    // Launch Function
    ////////////////////////////////////////////////////////////////

    template <uint32_t CDIM>
    void launch_rasterize_to_pixels_from_world_3dgs_fwd_kernel(
        const float* means,
        const float* quats,
        const float* scales,
        const float* colors,
        const float* opacities,
        const float* backgrounds,
        const float* bg_images,
        const bool* masks,
        const float* compensations,
        const float* dilations,
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        const int32_t* tile_offsets,
        const int32_t* flatten_ids,
        float* renders,
        float* alphas,
        int32_t* last_ids,
        cudaStream_t stream, TileRange tiles, bool surface_depth,
        const float2* camera_rays_oct,
        const float* means2d,
        const int32_t* radii) {
        const bool packed = false; // Only support non-packed for now
        LFS_ASSERT_MSG(C == 1u, "gsplat from-world forward rasterization requires C == 1");
        LFS_ASSERT_MSG(tile_size > 0u && (tile_size <= 16u || (tile_size % 16u) == 0u),
                       "gsplat tile_size must be in 1..16 or a positive multiple of 16");
        LFS_ASSERT_MSG(static_cast<uint64_t>(image_width) * image_height <= static_cast<uint64_t>(INT32_MAX),
                       "gsplat image pixel count exceeds INT32_MAX");
        const uint32_t tile_width = (image_width + tile_size - 1u) / tile_size;
        const uint32_t tile_height = (image_height + tile_size - 1u) / tile_size;
        const uint32_t block_tile_size =
            (tile_size >= 16u && (tile_size % 16u) == 0u) ? 16u : tile_size;
        const uint32_t block_width = (image_width + block_tile_size - 1u) / block_tile_size;

        const bool global_shutter = is_global_shutter_launch(rs_type, viewmats1);
        const bool perfect_pinhole = is_perfect_pinhole_launch(
            camera_model, radial_coeffs, tangential_coeffs, thin_prism_coeffs);

        if (n_isects == 0 && tiles.end == UINT32_MAX) {
            const size_t num_pix = static_cast<size_t>(image_height) * image_width;
            if (backgrounds == nullptr && bg_images == nullptr) {
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(renders, 0,
                                    static_cast<size_t>(C) * num_pix * CDIM * sizeof(float), stream),
                    "gsplat empty-forward render clear");
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(alphas, 0,
                                    static_cast<size_t>(C) * num_pix * sizeof(float), stream),
                    "gsplat empty-forward alpha clear");
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(last_ids, 0,
                                    static_cast<size_t>(C) * num_pix * sizeof(int32_t), stream),
                    "gsplat empty-forward last-id clear");
                return;
            }
            if (C > 0 && num_pix > 0) {
                constexpr uint32_t kThreads = 256u;
                const uint32_t fill_blocks = static_cast<uint32_t>((num_pix + kThreads - 1u) / kThreads);
                const dim3 fill_grid(fill_blocks, C, 1u);
                fill_empty_render_kernel<CDIM, float><<<fill_grid, kThreads, 0, stream>>>(
                    image_width, image_height, backgrounds, bg_images, renders, alphas, last_ids);
                LFS_CUDA_LAUNCH_CHECK(stream, "gsplat empty-forward background fill");
            }
            return;
        }

        // Pixel rows of one launch and, for rolling shutter, their rays. rays_oct holds the cached
        // camera rays of the whole image for a global shutter.
        struct RowBand {
            uint32_t y_begin;
            uint32_t y_end;
            const float4* ray_d;
            const float4* ray_o;
            const float2* rays_oct = nullptr;
        };

        auto launch_with = [&](auto kernel, const RowBand& band, const dim3 threads, const size_t shmem_size) {
            set_kernel_max_dynamic_smem(
                kernel, static_cast<int>(shmem_size), "gsplat forward");
            const uint32_t block_rows =
                (band.y_end - band.y_begin + block_tile_size - 1u) / block_tile_size;
            const dim3 grid(C, block_rows, block_width);
            kernel<<<grid, threads, shmem_size, stream>>>(
                C,
                N,
                n_isects,
                packed,
                reinterpret_cast<const vec3*>(means),
                reinterpret_cast<const vec4*>(quats),
                reinterpret_cast<const vec3*>(scales),
                colors,
                opacities,
                backgrounds,
                bg_images,
                masks,
                compensations,
                dilations,
                image_width,
                image_height,
                tile_size,
                tile_width,
                tile_height,
                viewmats0,
                Ks,
                camera_model,
                band.y_begin / block_tile_size,
                band.ray_d,
                band.ray_o,
                band.rays_oct,
                tile_offsets,
                flatten_ids,
                means2d,
                radii,
                renders,
                alphas,
                last_ids, tiles, surface_depth);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.rasterize_to_pixels_fwd");
        };

        auto dispatch = [&]<bool kBatched, bool kMipFilter>(const RowBand& band) {
            if constexpr (CDIM == 3) {
                if (block_tile_size == 16u) {
                    const dim3 dual_threads(kFwdDualThreads, 1, 1);
                    const size_t dual_shmem =
                        size_t{kFwdDualBatch} * (4u * sizeof(float4) + sizeof(float));
                    if (global_shutter && perfect_pinhole) {
                        launch_with(
                            rasterize_to_pixels_from_world_3dgs_fwd_dual_kernel<float, true, true, kBatched, kMipFilter>,
                            band, dual_threads, dual_shmem);
                        return;
                    }
                    if (global_shutter) {
                        launch_with(
                            rasterize_to_pixels_from_world_3dgs_fwd_dual_kernel<float, false, true, kBatched, kMipFilter>,
                            band, dual_threads, dual_shmem);
                        return;
                    }
                    launch_with(
                        rasterize_to_pixels_from_world_3dgs_fwd_dual_kernel<float, false, false, kBatched, kMipFilter>,
                        band, dual_threads, dual_shmem);
                    return;
                }
            }

            const dim3 threads(block_tile_size, block_tile_size, 1);
            const uint32_t n_stage =
                (CDIM == 3 && block_tile_size == 16u) ? 128u : (block_tile_size * block_tile_size);
            const size_t splat_bytes =
                CDIM == 3 ? (4u * sizeof(float4) + sizeof(float) + sizeof(uint8_t))
                          : (sizeof(float4) + sizeof(mat3) + sizeof(float) * (CDIM + 1u) + sizeof(uint8_t));
            const size_t shmem_size = n_stage * splat_bytes;
            if constexpr (CDIM == 3) {
                if (global_shutter && perfect_pinhole) {
                    launch_with(
                        rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM, float, true, true, kBatched, kMipFilter>,
                        band, threads, shmem_size);
                    return;
                }
                if (global_shutter) {
                    launch_with(
                        rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM, float, false, true, kBatched, kMipFilter>,
                        band, threads, shmem_size);
                    return;
                }
            }
            launch_with(
                rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM, float, false, false, kBatched, kMipFilter>,
                band, threads, shmem_size);
        };
        auto dispatch_batched = [&]<bool kMipFilter>(const RowBand& band) {
            if (tiles.end == UINT32_MAX)
                dispatch.template operator()<false, kMipFilter>(band);
            else
                dispatch.template operator()<true, kMipFilter>(band);
        };
        auto render_rows = [&](const RowBand& band) {
            if (dilations != nullptr || compensations != nullptr)
                dispatch_batched.template operator()<true>(band);
            else
                dispatch_batched.template operator()<false>(band);
        };

        if (global_shutter) {
            if ((CDIM != 3 || !perfect_pinhole) && camera_rays_oct == nullptr) {
                launch_precompute_world_rays_fwd(
                    viewmats0, Ks, camera_model, radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                    C, image_width, image_height, tile_size, CDIM, masks, renders, alphas, last_ids,
                    stream, tiles);
            }
            render_rows({0u, image_height, nullptr, nullptr, camera_rays_oct});
            return;
        }

        // Rolling shutter: every pixel has its own origin, so rays need a buffer of their own.
        const RayBandPlan plan = plan_ray_bands(image_width, image_height, block_tile_size, true);
        auto* const ray_d = static_cast<float4*>(ensure_gsplat_ray_workspace(plan.bytes, stream));
        float4* const ray_o = ray_d + plan.pixels;
        for (uint32_t y_begin = 0; y_begin < image_height; y_begin += plan.rows) {
            const uint32_t y_end = min(y_begin + plan.rows, image_height);
            if (!tile_range_touches_rows(tiles, tile_width, tile_size, y_begin, y_end))
                continue;
            launch_precompute_world_rays_band(
                viewmats0, viewmats1, Ks, camera_model, rs_type, radial_coeffs, tangential_coeffs,
                thin_prism_coeffs, image_width, image_height, tile_size, y_begin, y_end, masks,
                ray_d, ray_o, stream, tiles);
            render_rows({y_begin, y_end, ray_d, ray_o});
        }
    }

    ////////////////////////////////////////////////////////////////
    // Explicit Instantiations
    ////////////////////////////////////////////////////////////////

#define __INS__(CDIM)                                                          \
    template void launch_rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM>( \
        const float* means,                                                    \
        const float* quats,                                                    \
        const float* scales,                                                   \
        const float* colors,                                                   \
        const float* opacities,                                                \
        const float* backgrounds,                                              \
        const float* bg_images,                                                \
        const bool* masks,                                                     \
        const float* compensations,                                            \
        const float* dilations,                                                \
        uint32_t C,                                                            \
        uint32_t N,                                                            \
        uint32_t n_isects,                                                     \
        uint32_t image_width,                                                  \
        uint32_t image_height,                                                 \
        uint32_t tile_size,                                                    \
        const float* viewmats0,                                                \
        const float* viewmats1,                                                \
        const float* Ks,                                                       \
        CameraModelType camera_model,                                          \
        const UnscentedTransformParameters& ut_params,                         \
        ShutterType rs_type,                                                   \
        const float* radial_coeffs,                                            \
        const float* tangential_coeffs,                                        \
        const float* thin_prism_coeffs,                                        \
        const int32_t* tile_offsets,                                           \
        const int32_t* flatten_ids,                                            \
        float* renders,                                                        \
        float* alphas,                                                         \
        int32_t* last_ids,                                                     \
        cudaStream_t stream, TileRange tiles, bool surface_depth,              \
        const float2* camera_rays_oct,                                         \
        const float* means2d,                                                  \
        const int32_t* radii);

    __INS__(1)
    __INS__(3)
    __INS__(4)
    __INS__(8)
#undef __INS__

} // namespace gsplat_lfs
