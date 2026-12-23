/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include "Cameras.cuh"
#include "Common.h"
#include "FromWorldRay.cuh"
#include "Rasterization.h"
#include "Utils.cuh"

namespace gsplat_lfs {

    namespace cg = cooperative_groups;

    ////////////////////////////////////////////////////////////////
    // Forward Kernel
    ////////////////////////////////////////////////////////////////

    // kMipFilter is a template parameter so the unfiltered kernel compiles exactly as before.
    template <uint32_t CDIM, typename scalar_t, bool kPerfectPinhole, bool kBatched, bool kMipFilter>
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
        const scalar_t* __restrict__ viewmats1, // [C, 4, 4] optional for rolling shutter
        const scalar_t* __restrict__ Ks,        // [C, 3, 3]
        const CameraModelType camera_model_type,
        // uncented transform
        const UnscentedTransformParameters ut_params,
        const ShutterType rs_type,
        const scalar_t* __restrict__ radial_coeffs,     // [C, 6] or [C, 4] optional
        const scalar_t* __restrict__ tangential_coeffs, // [C, 2] optional
        const scalar_t* __restrict__ thin_prism_coeffs, // [C, 2] optional
        // intersections
        const int32_t* __restrict__ tile_offsets, // [C, tile_height, tile_width]
        const int32_t* __restrict__ flatten_ids,  // [n_isects]
        scalar_t* __restrict__ render_colors,     // [C, CDIM, image_height, image_width]
        scalar_t* __restrict__ render_alphas,     // [C, image_height, image_width, 1]
        int32_t* __restrict__ last_ids,           // [C, image_height, image_width]
        const TileRange tiles,
        const bool surface_depth) {
        // each thread draws one pixel, but also timeshares caching gaussians in a
        // shared tile

        auto block = cg::this_thread_block();
        const uint32_t cid = block.group_index().x;
        const uint32_t block_tile_size = block.group_dim().x;
        const uint32_t block_y0 = block.group_index().y * block_tile_size;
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
            bg_images += static_cast<size_t>(cid) * CDIM * num_pix;
        }
        if (masks != nullptr) {
            masks += static_cast<size_t>(cid) * cam_tiles;
        }

        float px = (float)j + 0.5f;
        float py = (float)i + 0.5f;
        const int64_t pix_id = static_cast<int64_t>(i) * image_width + j;

        const WorldRay ray = from_world_pixel_ray<kPerfectPinhole>(
            camera_model_type, rs_type, image_width, image_height, px, py,
            viewmats0, viewmats1, Ks, cid,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs);
        const vec3 ray_d = ray.ray_dir;
        const vec3 ray_o = ray.ray_org;
        constexpr uint32_t kDepthCh = (CDIM == 1u) ? 0u : 3u;
        float sigma_px = 1.0f;
        if constexpr (CDIM != 3u) {
            if (camera_model_type == CameraModelType::PINHOLE) {
                const scalar_t* v = viewmats0 + cid * 16;
                sigma_px = v[8] * ray_d.x + v[9] * ray_d.y + v[10] * ray_d.z;
            }
        }

        // return if out of bounds
        // keep not rasterizing threads around for reading data
        bool inside = (i < image_height && j < image_width);
        bool done = (!inside) || (!ray.valid_flag);

        // when the mask is provided, render the background color and return
        // if this tile is labeled as False (CTA-uniform return avoids __syncthreads deadlock)
        if (masks != nullptr && !masks[tile_id]) {
            if (inside) {
                render_alphas[pix_id] = 0.0f;
                last_ids[pix_id] = 0;
#pragma unroll
                for (uint32_t k = 0; k < CDIM; ++k) {
                    float bg_val = 0.0f;
                    if (bg_images != nullptr && k < 3u) {
                        // bg_images is [CDIM, H, W] for this camera
                        bg_val = bg_images[static_cast<size_t>(k) * num_pix + pix_id];
                    } else if (backgrounds != nullptr && k < 3u) {
                        bg_val = backgrounds[k];
                    }
                    render_colors[chw_pix(k, pix_id, image_height, image_width)] = bg_val;
                }
            }
            return;
        }

        // have all threads in tile process the same gaussians in batches
        // first collect gaussians between range.x and range.y in batches
        // which gaussians to look through in this tile
        int32_t range_start = tile_offsets[tile_id];
        int32_t range_end = tile_offsets[tile_id + 1];
        const uint32_t block_size = block.size();
        const uint32_t stage_n =
            (CDIM == 3 && block_size == 256u) ? 128u : block_size;
        uint32_t num_batches =
            (range_end - range_start + stage_n - 1) / stage_n;

        extern __shared__ int s[];
        vec4* xyz_opacity_batch = reinterpret_cast<vec4*>(s); // [stage_n]
        mat3* iscl_rot_batch =
            reinterpret_cast<mat3*>(&xyz_opacity_batch[stage_n]); // [stage_n]
        float* rgbs_batch =
            reinterpret_cast<float*>(&iscl_rot_batch[stage_n]); // [stage_n * CDIM]

        // current visibility left to render
        // transmittance is gonna be used in the backward pass which requires a high
        // numerical precision so we use double for it. However double make bwd 1.5x
        // slower so we stick with float for now.
        float T = 1.0f;
        // index of most recent gaussian to write to this thread's pixel
        uint32_t cur_idx = 0;

        // collect and process batches of gaussians
        // each thread loads one gaussian at a time before rasterizing its
        // designated pixel
        uint32_t tr = block.thread_rank();

        float pix_out[CDIM] = {0.f};
        for (uint32_t b = 0; b < num_batches; ++b) {
            // resync all threads before beginning next batch
            // end early if entire tile is done
            if (__syncthreads_count(done) >= block_size) {
                break;
            }

            // each thread fetch 1 gaussian from front to back
            // index of gaussian to load
            uint32_t batch_start = range_start + stage_n * b;
            uint32_t idx = batch_start + tr;
            if (tr < stage_n && idx < range_end) {
                int32_t g = flatten_ids[idx]; // flatten index in [C * N] or [nnz]
                const float3 xyz_f = load_float3(reinterpret_cast<const float*>(&means[g]));
                float opac = activated_opacity(opacities[g]);
                if constexpr (kMipFilter)
                    opac *= compensations[g];
                xyz_opacity_batch[tr] = {xyz_f.x, xyz_f.y, xyz_f.z, opac};

                const vec4 quat = quats[g];
                vec3 scale = activated_scale(scales[g]);
                mat3 R = quat_to_rotmat(quat);
                mat3 S = mat3(
                    1.0f / scale[0],
                    0.f,
                    0.f,
                    0.f,
                    1.0f / scale[1],
                    0.f,
                    0.f,
                    0.f,
                    1.0f / scale[2]);
                iscl_rot_batch[tr] = S * glm::transpose(R);
                if constexpr (kMipFilter)
                    iscl_rot_batch[tr] = inverse_scale_matrix(dilated_scale(scale, dilations[g])) * glm::transpose(R);
                if constexpr (CDIM == 3) {
                    const float3 c = load_float3(colors + g * 3);
                    rgbs_batch[tr * 3u + 0] = c.x;
                    rgbs_batch[tr * 3u + 1] = c.y;
                    rgbs_batch[tr * 3u + 2] = c.z;
                } else if constexpr (CDIM == 4) {
                    const float4 c = load_float4(colors + g * 4);
                    rgbs_batch[tr * 4u + 0] = c.x;
                    rgbs_batch[tr * 4u + 1] = c.y;
                    rgbs_batch[tr * 4u + 2] = c.z;
                    rgbs_batch[tr * 4u + 3] = c.w;
                } else {
#pragma unroll
                    for (uint32_t k = 0; k < CDIM; ++k) {
                        rgbs_batch[tr * CDIM + k] = colors[g * CDIM + k];
                    }
                }
            }

            // wait for other threads to collect the gaussians in batch
            block.sync();

            // process gaussians in the current batch for this pixel
            uint32_t batch_size = min(stage_n, range_end - batch_start);
            for (uint32_t t = 0; (t < batch_size) && !done; ++t) {
                const float4 xyz_opac = load_float4(reinterpret_cast<const float*>(&xyz_opacity_batch[t]));
                const float opac = xyz_opac.w;
                const vec3 xyz = {xyz_opac.x, xyz_opac.y, xyz_opac.z};
                const mat3 iscl_rot = iscl_rot_batch[t];

                const vec3 gro = iscl_rot * (ray_o - xyz);
                const vec3 grd_raw = iscl_rot * ray_d;
                const vec3 grd = safe_normalize(grd_raw);
                if (!(glm::dot(grd, gro) < 0.0f)) {
                    continue;
                }
                const vec3 gcrod = glm::cross(grd, gro);
                const float grayDist = glm::dot(gcrod, gcrod);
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
                    const float3 c = load_float3(&rgbs_batch[t * 3u]);
                    pix_out[0] += c.x * vis;
                    pix_out[1] += c.y * vis;
                    pix_out[2] += c.z * vis;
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
            // Here T is the transmittance AFTER the last gaussian in this pixel.
            // We (should) store double precision as T would be used in backward
            // pass and it can be very small and causing large diff in gradients
            // with float32. However, double precision makes the backward pass 1.5x
            // slower so we stick with float for now.
            render_alphas[pix_id] = 1.0f - T;
#pragma unroll
            for (uint32_t k = 0; k < CDIM; ++k) {
                float bg_val = 0.0f;
                if (bg_images != nullptr && k < 3u) {
                    // bg_images is [CDIM, H, W] for this camera
                    bg_val = bg_images[static_cast<size_t>(k) * num_pix + pix_id];
                } else if (backgrounds != nullptr && k < 3u) {
                    bg_val = backgrounds[k];
                }
                render_colors[chw_pix(k, pix_id, image_height, image_width)] = pix_out[k] + T * bg_val;
            }
            // index in bin of last gaussian in this pixel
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
        const scalar_t* bg_img = bg_images ? bg_images + cid * CDIM * num_pix : nullptr;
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
        cudaStream_t stream, TileRange tiles, bool surface_depth) {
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
        const uint32_t block_height = (image_height + block_tile_size - 1u) / block_tile_size;

        // Each CTA covers a block_tile_size x block_tile_size pixel sub-block
        // contained entirely within one macro-bin tile_id.
        dim3 threads = {block_tile_size, block_tile_size, 1};
        dim3 grid = {C, block_height, block_width};

        const bool global_shutter = is_global_shutter_launch(rs_type, viewmats1);
        const bool perfect_pinhole = is_perfect_pinhole_launch(
            camera_model, radial_coeffs, tangential_coeffs, thin_prism_coeffs);

        const uint32_t n_stage =
            (CDIM == 3 && block_tile_size == 16u) ? 128u : (block_tile_size * block_tile_size);
        int64_t shmem_size =
            n_stage *
            (sizeof(vec4) + sizeof(mat3) + sizeof(float) * CDIM);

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

        auto launch = [&](auto kernel) {
            set_kernel_max_dynamic_smem(
                kernel, static_cast<int>(shmem_size), "gsplat forward");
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
                viewmats1,
                Ks,
                camera_model,
                ut_params,
                rs_type,
                radial_coeffs,
                tangential_coeffs,
                thin_prism_coeffs,
                tile_offsets,
                flatten_ids,
                renders,
                alphas,
                last_ids, tiles, surface_depth);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.rasterize_to_pixels_fwd");
        };

        auto dispatch = [&]<bool kBatched, bool kMipFilter>() {
            if constexpr (CDIM == 3) {
                if (global_shutter && perfect_pinhole) {
                    launch(rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM, float, true, kBatched, kMipFilter>);
                    return;
                }
            }
            launch(rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM, float, false, kBatched, kMipFilter>);
        };
        auto dispatch_batched = [&]<bool kMipFilter>() {
            if (tiles.end == UINT32_MAX)
                dispatch.template operator()<false, kMipFilter>();
            else
                dispatch.template operator()<true, kMipFilter>();
        };
        if (dilations != nullptr)
            dispatch_batched.template operator()<true>();
        else
            dispatch_batched.template operator()<false>();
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
        cudaStream_t stream, TileRange tiles, bool surface_depth);

    __INS__(1)
    __INS__(3)
    __INS__(4)
    __INS__(8)
#undef __INS__

} // namespace gsplat_lfs
