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
#include "core/cuda/sigmoid.cuh"

// Use standard CUDA atomic add
#ifndef gpuAtomicAdd
#define gpuAtomicAdd atomicAdd
#endif

namespace gsplat_lfs {

    namespace cg = cooperative_groups;

    // 16x16 tile, 128 threads, two horizontally adjacent pixels per thread.
    constexpr uint32_t kBwdDualThreads = 128;
    constexpr uint32_t kBwdDualBatch = 256;
    // A raster block has at most 256 threads.
    constexpr uint32_t kMaxBlockWarps = 8;

    struct PixelBwd {
        int64_t pix_id;
        int32_t bin_final;  // index of the last contributing gaussian; -1 when the pixel is skipped
        bool has_loss_grad; // any colour or alpha gradient; otherwise the pixel only feeds statistics
        vec3 ray_d;
        float T;
        float T_final;
        float buffer[3];
        float v_render_c[3];
        float v_render_a;
        float bg_accum;
        float pixel_error;
        float edge_weight;
    };

    // What one gaussian receives from the pixels of a thread, then of a warp.
    struct SplatGrad {
        float v_rgb[3] = {0.f, 0.f, 0.f};
        vec3 v_gro = vec3(0.f);
        // kSharedOrigin: outer(v_grd, ray_d) only; the origin term follows from v_gro on lane 0.
        // Otherwise the complete gradient of S^-1 R^T.
        mat3 v_Mt = mat3(0.f);
        vec3 v_scale = vec3(0.f);
        float v_opacity = 0.f;
        float dens_w = 0.f;
        float dens_e = 0.f;
        float edge_score = 0.f;
    };

    // Result bits of contribute_pixel.
    constexpr uint32_t kPixelHit = 1u;       // the gaussian contributes to the pixel
    constexpr uint32_t kPixelGrad = 2u;      // ... and the pixel has a loss gradient
    constexpr uint32_t kPixelUnclamped = 4u; // ... and alpha is not clamped, so geometry gets one

    template <bool kPerfectPinhole, bool kEdgeScoring>
    __device__ __forceinline__ void init_pixel_bwd(
        PixelBwd& pix,
        const uint32_t i,
        const uint32_t j,
        const uint32_t image_width,
        const uint32_t image_height,
        const GlobalShutterPose& pose,
        const float4* ray_d_band,
        const uint32_t band_y0,
        const float2* camera_rays_oct,
        const float* render_alphas,
        const int32_t* last_ids,
        const float* v_render_colors,
        const float* v_render_alphas,
        const float* backgrounds,
        const float* bg_images,
        const bool do_dens,
        const bool have_dens_weight,
        const float* densification_error_map,
        const float* edge_weight_map) {
        pix = PixelBwd{};
        pix.bin_final = -1;
        if (i >= image_height || j >= image_width)
            return;
        const int64_t num_pix = static_cast<int64_t>(image_width) * image_height;
        const int64_t pix_id = static_cast<int64_t>(i) * image_width + j;
        pix.pix_id = pix_id;
#pragma unroll
        for (uint32_t k = 0; k < 3; ++k) {
            pix.v_render_c[k] = v_render_colors[static_cast<int64_t>(k) * num_pix + pix_id];
        }
        pix.v_render_a = v_render_alphas != nullptr ? v_render_alphas[pix_id] : 0.f;
        pix.has_loss_grad = pix.v_render_c[0] != 0.f || pix.v_render_c[1] != 0.f ||
                            pix.v_render_c[2] != 0.f || pix.v_render_a != 0.f;
        if (do_dens)
            pix.pixel_error = densification_error_map[pix_id];
        if constexpr (kEdgeScoring)
            pix.edge_weight = edge_weight_map[pix_id];
        const bool need_dens = do_dens && (have_dens_weight || pix.pixel_error != 0.f);
        const bool need_edge = kEdgeScoring && pix.edge_weight > 0.f;
        if (!pix.has_loss_grad && !need_dens && !need_edge)
            return;

        // Only pixels that contribute something need their ray.
        if constexpr (kPerfectPinhole) {
            const CameraRay camera_ray =
                perfect_pinhole_camera_ray(pose, (float)j + 0.5f, (float)i + 0.5f);
            if (!camera_ray.valid_flag)
                return;
            pix.ray_d = pose.to_world(camera_ray.ray_dir);
        } else if (camera_rays_oct != nullptr) {
            const CameraRay camera_ray = decode_camera_ray_oct(camera_rays_oct[pix_id]);
            if (!camera_ray.valid_flag)
                return;
            pix.ray_d = pose.to_world(camera_ray.ray_dir);
        } else {
            const float4 d = ray_d_band[static_cast<size_t>(i - band_y0) * image_width + j];
            if (d.w == 0.f)
                return;
            pix.ray_d = vec3(d.x, d.y, d.z);
        }

        if (bg_images != nullptr || backgrounds != nullptr) {
#pragma unroll
            for (uint32_t k = 0; k < 3; ++k) {
                const float bg_val = bg_images != nullptr
                                         ? bg_images[static_cast<int64_t>(k) * num_pix + pix_id]
                                         : backgrounds[k];
                pix.bg_accum += bg_val * pix.v_render_c[k];
            }
        }
        pix.T_final = 1.0f - render_alphas[pix_id];
        pix.T = pix.T_final;
        pix.bin_final = last_ids[pix_id];
    }

    template <bool kSharedOrigin, bool kEdgeScoring>
    __device__ __forceinline__ uint32_t contribute_pixel(
        PixelBwd& pix,
        const int32_t isect_idx,
        const float opac,
        const mat3& Mt,
        const vec3& gro,
        const vec3& o_minus_mu, // read only when !kSharedOrigin
        const float rgb0,
        const float rgb1,
        const float rgb2,
        const bool have_bg,
        const bool do_dens,
        SplatGrad& grad) {
        if (isect_idx > pix.bin_final) {
            return 0u;
        }
        const vec3 grd = Mt * pix.ray_d;
        const vec3 grd_n = safe_normalize(grd);
        if (!(glm::dot(grd_n, gro) < 0.0f)) {
            return 0u;
        }
        const vec3 gcrod = glm::cross(grd_n, gro);
        const float grayDist = glm::dot(gcrod, gcrod);
        if (!(grayDist >= 0.0f) || !isfinite(grayDist)) {
            return 0u;
        }
        const float power = -0.5f * grayDist;
        const float vis = __expf(power);
        const float raw_alpha = opac * vis;
        if (!(raw_alpha >= 1.f / 255.f) || !isfinite(raw_alpha)) {
            return 0u;
        }
        const float alpha = fminf(0.999f, raw_alpha);

        const float ra = 1.0f / (1.0f - alpha);
        pix.T *= ra;
        const float fac = alpha * pix.T;
        if constexpr (kEdgeScoring) {
            const float edge_contribution = fac * pix.edge_weight;
            if (pix.edge_weight > 0.0f && isfinite(edge_contribution)) {
                grad.edge_score += edge_contribution;
            }
        }
        if (do_dens) {
            grad.dens_w += fac;
            grad.dens_e += fac * pix.pixel_error;
        }
        // Every remaining term is a multiple of the pixel's gradient.
        if (!pix.has_loss_grad) {
            return kPixelHit;
        }

        grad.v_rgb[0] += fac * pix.v_render_c[0];
        grad.v_rgb[1] += fac * pix.v_render_c[1];
        grad.v_rgb[2] += fac * pix.v_render_c[2];
        float v_alpha = (rgb0 * pix.T - pix.buffer[0] * ra) * pix.v_render_c[0] +
                        (rgb1 * pix.T - pix.buffer[1] * ra) * pix.v_render_c[1] +
                        (rgb2 * pix.T - pix.buffer[2] * ra) * pix.v_render_c[2];
        v_alpha += pix.T_final * ra * pix.v_render_a;
        if (have_bg) {
            v_alpha += -pix.T_final * ra * pix.bg_accum;
        }

        uint32_t result = kPixelHit | kPixelGrad;
        if (raw_alpha <= 0.999f) {
            result |= kPixelUnclamped;
            const float v_vis = opac * v_alpha;
            const float v_gradDist = -0.5f * vis * v_vis;
            const vec3 v_gcrod = 2.0f * v_gradDist * gcrod;
            const vec3 v_grd_n = -glm::cross(v_gcrod, gro);
            const vec3 v_gro = glm::cross(v_gcrod, grd_n);
            const vec3 v_grd = safe_normalize_bw(grd, v_grd_n);
            // Guard v_gro and v_Mt independently so one overflowing pixel never poisons the warp sum.
            const bool gro_finite = all_finite(v_gro);
            if (gro_finite) {
                grad.v_gro += v_gro;
            }
            if (all_finite(v_grd) && (kSharedOrigin || gro_finite)) {
                mat3 v_Mt = glm::outerProduct(v_grd, pix.ray_d);
                if constexpr (!kSharedOrigin) {
                    v_Mt += glm::outerProduct(v_gro, o_minus_mu);
                }
                if (all_finite(v_Mt[0]) && all_finite(v_Mt[1]) && all_finite(v_Mt[2])) {
                    grad.v_Mt += v_Mt;
                }
            }
            accumulate_log_scale_vjp(v_gro, gro, v_grd, grd, grad.v_scale);
            grad.v_opacity += vis * v_alpha;
        }

        pix.buffer[0] += rgb0 * fac;
        pix.buffer[1] += rgb1 * fac;
        pix.buffer[2] += rgb2 * fac;
        return result;
    }

    // Sum over the warp of a value that is zero on every lane outside mask (mask != 0).
    __device__ __forceinline__ float reduce_field(float v, const unsigned mask) {
        if ((mask & (mask - 1u)) == 0u) {
            return __shfl_sync(0xffffffffu, v, __ffs(mask) - 1);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            v += __shfl_xor_sync(0xffffffffu, v, offset);
        }
        return v;
    }

    __device__ __forceinline__ void reduce_field(vec3& v, const unsigned mask) {
        v.x = reduce_field(v.x, mask);
        v.y = reduce_field(v.y, mask);
        v.z = reduce_field(v.z, mask);
    }

    // d(log s) / d(log s0) for the scale s the kernel used: 1 without mip, or (s0 / s)^2 for
    // s = sqrt(s0^2 + sigma2) under the mip filter (always in [0, 1], overflow-free).
    __device__ __forceinline__ vec3 log_scale_chain(const vec3 scale_act, const vec3 eff_scale, const bool mip_filter) {
        if (!mip_filter)
            return vec3(1.0f, 1.0f, 1.0f);
        const vec3 r = scale_act / eff_scale;
        return r * r;
    }

    __device__ __forceinline__ void atomic_add_vec3(vec3* dst, const vec3& v) {
        float* p = reinterpret_cast<float*>(dst);
        gpuAtomicAdd(p, v.x);
        gpuAtomicAdd(p + 1, v.y);
        gpuAtomicAdd(p + 2, v.z);
    }

    __device__ __forceinline__ void atomic_add_vec4(vec4* dst, const vec4& v) {
        float* p = reinterpret_cast<float*>(dst);
        gpuAtomicAdd(p, v.x);
        gpuAtomicAdd(p + 1, v.y);
        gpuAtomicAdd(p + 2, v.z);
        gpuAtomicAdd(p + 3, v.w);
    }

    // One past the last intersection any pixel of the block still needs. Every thread of the
    // block takes part; s_warp_max is shared memory with one slot per warp.
    template <class WarpT>
    __device__ __forceinline__ int32_t block_effective_range_end(
        cg::thread_block& block,
        WarpT& warp,
        int32_t* s_warp_max,
        const int32_t warp_bin_final,
        const int32_t range_end) {
        if (warp.thread_rank() == 0) {
            s_warp_max[block.thread_rank() / 32u] = warp_bin_final;
        }
        block.sync();
        const uint32_t n_warps = (block.size() + 31u) / 32u;
        int32_t block_bin_final = -1;
        for (uint32_t w = 0; w < n_warps; ++w) {
            block_bin_final = max(block_bin_final, s_warp_max[w]);
        }
        return min(range_end, block_bin_final + 1);
    }

    // kSharedOrigin: global shutter, one camera origin per launch; otherwise ray_o_band holds one
    // per pixel. kPerfectPinhole computes directions inline; otherwise they come from the cached
    // camera rays (kSharedOrigin, camera_rays_oct != nullptr) or from ray_d_band.
    template <typename scalar_t, bool kSharedOrigin, bool kPerfectPinhole, bool kEdgeScoring, bool kBatched>
    __global__ void rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel(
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
        const scalar_t* __restrict__ render_alphas,
        const int32_t* __restrict__ last_ids,
        const scalar_t* __restrict__ v_render_colors,
        const scalar_t* __restrict__ v_render_alphas,
        vec3* __restrict__ v_means,
        vec4* __restrict__ v_quats,
        vec3* __restrict__ v_scales,
        scalar_t* __restrict__ v_colors,
        scalar_t* __restrict__ v_opacities,
        float* __restrict__ densification_weight,
        float* __restrict__ densification_error,
        const scalar_t* __restrict__ densification_error_map,
        const float* __restrict__ edge_weight_map,
        float* __restrict__ edge_score_out, const TileRange tiles, const bool /*surface_depth*/,
        const bool /*value_only_geometry_grad*/) {
        static_assert(!kPerfectPinhole || kSharedOrigin);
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
        const uint32_t tx = block.thread_index().x;
        const uint32_t ty = block.thread_index().y;
        const uint32_t i = block_y0 + ty;
        const uint32_t j0 = block_x0 + tx * 2u;
        const uint32_t j1 = j0 + 1u;

        const size_t num_pix = static_cast<size_t>(image_height) * image_width;
        const size_t cam_tiles = static_cast<size_t>(tile_height) * tile_width;
        tile_offsets += static_cast<size_t>(cid) * cam_tiles;
        render_alphas += static_cast<size_t>(cid) * num_pix;
        last_ids += static_cast<size_t>(cid) * num_pix;
        v_render_colors += static_cast<size_t>(cid) * num_pix * 3u;
        if (v_render_alphas != nullptr) {
            v_render_alphas += static_cast<size_t>(cid) * num_pix;
        }
        if (backgrounds != nullptr) {
            backgrounds += static_cast<size_t>(cid) * 3u;
        }
        if (bg_images != nullptr) {
            bg_images += static_cast<size_t>(cid) * 3u * num_pix;
        }
        if (masks != nullptr) {
            masks += static_cast<size_t>(cid) * cam_tiles;
        }
        if constexpr (kEdgeScoring) {
            edge_weight_map += static_cast<size_t>(cid) * num_pix;
            edge_score_out += static_cast<size_t>(cid) * N;
        }
        if (masks != nullptr && !masks[tile_id]) {
            return;
        }
        const int32_t range_start = tile_offsets[tile_id];
        const int32_t range_end = tile_offsets[tile_id + 1];
        if (range_end <= range_start) {
            return;
        }

        const bool have_bg = bg_images != nullptr || backgrounds != nullptr;
        const bool do_dens = densification_error != nullptr && densification_error_map != nullptr;

        // Static shared memory stays a multiple of 16 bytes so s[] below is float4-aligned.
        // Every return above is CTA-uniform, so all threads reach the barriers.
        __shared__ GlobalShutterPose s_pose;
        __shared__ int32_t s_warp_max[kMaxBlockWarps];
        const uint32_t tr = block.thread_rank();
        if constexpr (kSharedOrigin) {
            if (tr == 0u)
                init_global_shutter_pose(s_pose, viewmats0 + cid * 16u, Ks + cid * 9u);
            // The pixel setup below already reads the pose in these cases. The condition is the
            // same for the whole block.
            if (kPerfectPinhole || camera_rays_oct != nullptr)
                block.sync();
        }

        PixelBwd pix0, pix1;
        init_pixel_bwd<kPerfectPinhole, kEdgeScoring>(
            pix0, i, j0, image_width, image_height, s_pose, ray_d_band, band_y0,
            kSharedOrigin ? camera_rays_oct : nullptr,
            render_alphas, last_ids, v_render_colors, v_render_alphas, backgrounds, bg_images,
            do_dens, densification_weight != nullptr, densification_error_map, edge_weight_map);
        init_pixel_bwd<kPerfectPinhole, kEdgeScoring>(
            pix1, i, j1, image_width, image_height, s_pose, ray_d_band, band_y0,
            kSharedOrigin ? camera_rays_oct : nullptr,
            render_alphas, last_ids, v_render_colors, v_render_alphas, backgrounds, bg_images,
            do_dens, densification_weight != nullptr, densification_error_map, edge_weight_map);

        cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
        const int32_t warp_bin_final =
            cg::reduce(warp, max(pix0.bin_final, pix1.bin_final), cg::greater<int>());
        const int32_t eff_range_end =
            block_effective_range_end(block, warp, s_warp_max, warp_bin_final, range_end);
        if (eff_range_end <= range_start) {
            return;
        }

        // The barrier inside block_effective_range_end also published s_pose.
        vec3 cam_o(0.f);
        vec3 ray_o0(0.f);
        vec3 ray_o1(0.f);
        if constexpr (kSharedOrigin) {
            cam_o = s_pose.origin();
        } else {
            const size_t band_row = static_cast<size_t>(i - band_y0) * image_width;
            if (pix0.bin_final >= 0) {
                const float4 o = ray_o_band[band_row + j0];
                ray_o0 = vec3(o.x, o.y, o.z);
            }
            if (pix1.bin_final >= 0) {
                const float4 o = ray_o_band[band_row + j1];
                ray_o1 = vec3(o.x, o.y, o.z);
            }
        }

        const uint32_t num_batches =
            (eff_range_end - range_start + kBwdDualBatch - 1) / kBwdDualBatch;

        extern __shared__ float4 s[];
        // xyz: gro = S^-1 R^T (cam_o - center) for a shared origin, else the center; w: opacity.
        float4* origin_opacity_batch = s;
        mat3* mt_batch = reinterpret_cast<mat3*>(&origin_opacity_batch[kBwdDualBatch]);
        float* rgbs_batch = reinterpret_cast<float*>(&mt_batch[kBwdDualBatch]);
        int32_t* id_batch = reinterpret_cast<int32_t*>(&rgbs_batch[kBwdDualBatch * 3u]);
        float* edge_score_batch = nullptr;
        if constexpr (kEdgeScoring) {
            edge_score_batch = reinterpret_cast<float*>(&id_batch[kBwdDualBatch]);
        }

        auto stage_splat = [&](const int32_t idx, const uint32_t slot) {
            if constexpr (kEdgeScoring) {
                edge_score_batch[slot] = 0.f;
            }
            if (idx >= range_start) {
                const int32_t g = flatten_ids[idx];
                id_batch[slot] = g;
                float opac = activated_opacity(opacities[g]);
                if (compensations != nullptr)
                    opac *= compensations[g];
                vec3 scale = activated_scale(scales[g]);
                if (dilations != nullptr)
                    scale = dilated_scale(scale, dilations[g]);
                const mat3 Mt = inverse_scale_rotation(quat_to_rotmat(quats[g]), scale);
                mt_batch[slot] = Mt;
                vec3 origin = means[g];
                if constexpr (kSharedOrigin)
                    origin = Mt * (cam_o - origin);
                origin_opacity_batch[slot] = make_float4(origin.x, origin.y, origin.z, opac);
                const size_t color = static_cast<size_t>(g) * 3u;
                rgbs_batch[slot * 3u + 0] = colors[color + 0];
                rgbs_batch[slot * 3u + 1] = colors[color + 1];
                rgbs_batch[slot * 3u + 2] = colors[color + 2];
            }
        };

        for (uint32_t b = 0; b < num_batches; ++b) {
            block.sync();
            const int32_t batch_end = eff_range_end - 1 - static_cast<int32_t>(kBwdDualBatch * b);
            const int32_t batch_size = min(static_cast<int32_t>(kBwdDualBatch), batch_end + 1 - range_start);
            stage_splat(batch_end - static_cast<int32_t>(tr), tr);
            stage_splat(batch_end - static_cast<int32_t>(tr + kBwdDualThreads), tr + kBwdDualThreads);
            block.sync();

            for (uint32_t t = max(0, batch_end - warp_bin_final); t < static_cast<uint32_t>(batch_size); ++t) {
                const int32_t isect_idx = batch_end - static_cast<int32_t>(t);
                const float4 origin_opac = origin_opacity_batch[t];
                const vec3 origin(origin_opac.x, origin_opac.y, origin_opac.z);
                const float opac = origin_opac.w;
                const mat3 Mt = mt_batch[t];
                const float rgb0 = rgbs_batch[t * 3u + 0];
                const float rgb1 = rgbs_batch[t * 3u + 1];
                const float rgb2 = rgbs_batch[t * 3u + 2];

                SplatGrad grad;
                uint32_t hit = 0u;
                if constexpr (kSharedOrigin) {
                    hit = contribute_pixel<true, kEdgeScoring>(
                        pix0, isect_idx, opac, Mt, origin, origin, rgb0, rgb1, rgb2, have_bg, do_dens, grad);
                    hit |= contribute_pixel<true, kEdgeScoring>(
                        pix1, isect_idx, opac, Mt, origin, origin, rgb0, rgb1, rgb2, have_bg, do_dens, grad);
                } else {
                    const vec3 o_minus_mu0 = ray_o0 - origin;
                    const vec3 o_minus_mu1 = ray_o1 - origin;
                    hit = contribute_pixel<false, kEdgeScoring>(
                        pix0, isect_idx, opac, Mt, Mt * o_minus_mu0, o_minus_mu0,
                        rgb0, rgb1, rgb2, have_bg, do_dens, grad);
                    hit |= contribute_pixel<false, kEdgeScoring>(
                        pix1, isect_idx, opac, Mt, Mt * o_minus_mu1, o_minus_mu1,
                        rgb0, rgb1, rgb2, have_bg, do_dens, grad);
                }

                const unsigned valid_mask = __ballot_sync(0xffffffffu, hit != 0u);
                if (valid_mask == 0u) {
                    continue;
                }
                const unsigned grad_mask = __ballot_sync(0xffffffffu, (hit & kPixelGrad) != 0u);
                const unsigned unclamped_mask = __ballot_sync(0xffffffffu, (hit & kPixelUnclamped) != 0u);
                if (grad_mask != 0u) {
                    grad.v_rgb[0] = reduce_field(grad.v_rgb[0], grad_mask);
                    grad.v_rgb[1] = reduce_field(grad.v_rgb[1], grad_mask);
                    grad.v_rgb[2] = reduce_field(grad.v_rgb[2], grad_mask);
                }
                if (unclamped_mask != 0u) {
                    reduce_field(grad.v_gro, unclamped_mask);
                    reduce_field(grad.v_Mt[0], unclamped_mask);
                    reduce_field(grad.v_Mt[1], unclamped_mask);
                    reduce_field(grad.v_Mt[2], unclamped_mask);
                    reduce_field(grad.v_scale, unclamped_mask);
                    grad.v_opacity = reduce_field(grad.v_opacity, unclamped_mask);
                }
                if (do_dens) {
                    if (densification_weight != nullptr)
                        grad.dens_w = reduce_field(grad.dens_w, valid_mask);
                    grad.dens_e = reduce_field(grad.dens_e, valid_mask);
                }
                if constexpr (kEdgeScoring) {
                    grad.edge_score = reduce_field(grad.edge_score, valid_mask);
                }

                if (warp.thread_rank() == 0) {
                    const int32_t g = id_batch[t];
                    if (grad_mask != 0u) {
                        float* v_rgb_ptr = v_colors + static_cast<size_t>(g) * 3u;
                        gpuAtomicAdd(v_rgb_ptr, grad.v_rgb[0]);
                        gpuAtomicAdd(v_rgb_ptr + 1, grad.v_rgb[1]);
                        gpuAtomicAdd(v_rgb_ptr + 2, grad.v_rgb[2]);
                    }
                    if (unclamped_mask != 0u) {
                        const vec3 v_mean = -(glm::transpose(Mt) * grad.v_gro);
                        if (all_finite(v_mean)) {
                            atomic_add_vec3(v_means + g, v_mean);
                        }

                        const vec3 scale_act = activated_scale(scales[g]);
                        const vec3 eff_scale =
                            dilations != nullptr ? dilated_scale(scale_act, dilations[g]) : scale_act;
                        atomic_add_vec3(
                            v_scales + g,
                            grad.v_scale * log_scale_chain(scale_act, eff_scale, dilations != nullptr));

                        // The quaternion VJP is linear in v_Mt, so it runs once on the warp's sum.
                        mat3 v_Mt = grad.v_Mt;
                        if constexpr (kSharedOrigin)
                            v_Mt += glm::outerProduct(grad.v_gro, cam_o - means[g]);
                        vec4 v_quat(0.f, 0.f, 0.f, 0.f);
                        quat_log_scale_to_preci_half_vjp_quat_only(
                            quats[g], eff_scale, glm::transpose(v_Mt), v_quat);
                        atomic_add_vec4(v_quats + g, v_quat);

                        // The compensation scales the opacity gradient only and stays detached from the
                        // covariance: feeding this determinant ratio into the scale and rotation gradients
                        // creates long splats.
                        float v_opacity = grad.v_opacity;
                        if (compensations != nullptr)
                            v_opacity *= compensations[g];
                        gpuAtomicAdd(v_opacities + g,
                                     v_opacity * lfs::core::sigmoid_derivative_from_logit(opacities[g]));
                    }
                    if (do_dens) {
                        if (densification_weight != nullptr)
                            gpuAtomicAdd(densification_weight + g, grad.dens_w);
                        gpuAtomicAdd(densification_error + g, grad.dens_e);
                    }
                    if constexpr (kEdgeScoring) {
                        if (grad.edge_score != 0.f)
                            gpuAtomicAdd(&edge_score_batch[t], grad.edge_score);
                    }
                }
            }
            if constexpr (kEdgeScoring) {
                block.sync();
                for (uint32_t t = tr; t < static_cast<uint32_t>(batch_size); t += block.size()) {
                    if (edge_score_batch[t] != 0.f)
                        gpuAtomicAdd(&edge_score_out[id_batch[t]], edge_score_batch[t]);
                }
            }
        }
    }

    // Rays as in the dual kernel; ray_o_band is null for a global shutter.
    template <uint32_t CDIM, typename scalar_t, bool kPerfectPinhole, bool kEdgeScoring, bool kBatched>
    __global__ void rasterize_to_pixels_from_world_3dgs_bwd_kernel(
        const uint32_t C,
        const uint32_t N,
        const uint32_t n_isects,
        const bool packed,
        // fwd inputs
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
        // row band
        const uint32_t block_y_offset,         // first block row of this launch
        const float4* __restrict__ ray_d_band, // [band rows, image_width] direction, validity
        const float4* __restrict__ ray_o_band, // [band rows, image_width] origin
        // global-shutter camera rays, octahedral
        const float2* __restrict__ camera_rays_oct, // [image_height, image_width] or nullptr
        // intersections
        const int32_t* __restrict__ tile_offsets, // [C, tile_height, tile_width]
        const int32_t* __restrict__ flatten_ids,  // [n_isects]
        // fwd outputs
        const scalar_t* __restrict__ render_alphas, // [C, image_height, image_width, 1]
        const int32_t* __restrict__ last_ids,       // [C, image_height, image_width]
        // grad outputs
        const scalar_t* __restrict__ v_render_colors, // [C, CDIM, image_height, image_width]
        const scalar_t* __restrict__ v_render_alphas, // [C, image_height, image_width, 1] or nullptr
        // grad inputs
        vec3* __restrict__ v_means,                           // [N, 3]
        vec4* __restrict__ v_quats,                           // [N, 4]
        vec3* __restrict__ v_scales,                          // [N, 3]
        scalar_t* __restrict__ v_colors,                      // [C, N, CDIM] or [nnz, CDIM]
        scalar_t* __restrict__ v_opacities,                   // [C, N] or [nnz]
        float* __restrict__ densification_weight,             // [N] or nullptr
        float* __restrict__ densification_error,              // [N] or nullptr
        const scalar_t* __restrict__ densification_error_map, // [H, W] or nullptr
        const float* __restrict__ edge_weight_map,
        float* __restrict__ edge_score_out, const TileRange tiles, const bool surface_depth,
        const bool value_only_geometry_grad) {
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
        render_alphas += static_cast<size_t>(cid) * num_pix;
        last_ids += static_cast<size_t>(cid) * num_pix;
        v_render_colors += static_cast<size_t>(cid) * num_pix * CDIM;
        if (v_render_alphas != nullptr) {
            v_render_alphas += static_cast<size_t>(cid) * num_pix;
        }
        if (backgrounds != nullptr) {
            backgrounds += static_cast<size_t>(cid) * CDIM;
        }
        if (bg_images != nullptr) {
            bg_images += static_cast<size_t>(cid) * 3u * num_pix;
        }
        if (masks != nullptr) {
            masks += static_cast<size_t>(cid) * cam_tiles;
        }
        if constexpr (kEdgeScoring) {
            edge_weight_map += static_cast<size_t>(cid) * num_pix;
            edge_score_out += static_cast<size_t>(cid) * N;
        }

        // when the mask is provided, do nothing and return if
        // this tile is labeled as False
        if (masks != nullptr && !masks[tile_id]) {
            return;
        }

        // have all threads in tile process the same gaussians in batches
        // first collect gaussians between range.x and range.y in batches
        // which gaussians to look through in this tile
        const int32_t range_start = tile_offsets[tile_id];
        const int32_t range_end = tile_offsets[tile_id + 1];
        if (range_end <= range_start) {
            return;
        }

        // Static shared memory stays a multiple of 16 bytes so s[] below is float4-aligned.
        // Every return above is CTA-uniform, so all threads reach the barriers.
        __shared__ GlobalShutterPose s_pose;
        __shared__ int32_t s_warp_max[kMaxBlockWarps];
        const uint32_t tr = block.thread_rank();
        const bool shared_origin = kPerfectPinhole || ray_o_band == nullptr;
        if (shared_origin) {
            if (tr == 0u)
                init_global_shutter_pose(s_pose, viewmats0 + cid * 16u, Ks + cid * 9u);
            block.sync();
        }

        // clamp this value to the last pixel
        const int64_t pix_id =
            min(static_cast<int64_t>(i) * image_width + j, static_cast<int64_t>(num_pix) - 1);
        // keep not rasterizing threads around for reading data
        bool active = i < image_height && j < image_width;
        vec3 ray_d(0.f);
        vec3 ray_o(0.f);
        if (shared_origin)
            ray_o = s_pose.origin();
        if (active) {
            if constexpr (kPerfectPinhole) {
                const CameraRay camera_ray =
                    perfect_pinhole_camera_ray(s_pose, (float)j + 0.5f, (float)i + 0.5f);
                ray_d = s_pose.to_world(camera_ray.ray_dir);
                active = camera_ray.valid_flag;
            } else if (camera_rays_oct != nullptr) {
                const CameraRay camera_ray = decode_camera_ray_oct(camera_rays_oct[pix_id]);
                ray_d = s_pose.to_world(camera_ray.ray_dir);
                active = camera_ray.valid_flag;
            } else {
                const size_t band_pix = static_cast<size_t>(i - band_y0) * image_width + j;
                const float4 d = ray_d_band[band_pix];
                ray_d = vec3(d.x, d.y, d.z);
                active = d.w != 0.f;
                if (!shared_origin) {
                    const float4 o = ray_o_band[band_pix];
                    ray_o = vec3(o.x, o.y, o.z);
                }
            }
        }
        constexpr uint32_t kDepthCh = (CDIM == 1u) ? 0u : 3u;
        float sigma_px = 1.0f;
        if constexpr (CDIM != 3u) {
            if (camera_model_type == CameraModelType::PINHOLE) {
                const scalar_t* v = viewmats0 + cid * 16;
                sigma_px = v[8] * ray_d.x + v[9] * ray_d.y + v[10] * ray_d.z;
            }
        }

        // df/d_out for this pixel
        float v_render_c[CDIM];
        bool has_loss_grad = false;
#pragma unroll
        for (uint32_t k = 0; k < CDIM; ++k) {
            v_render_c[k] = v_render_colors[chw_pix(k, pix_id, image_height, image_width)];
            has_loss_grad = has_loss_grad || v_render_c[k] != 0.f;
        }
        const float v_render_a = v_render_alphas != nullptr ? v_render_alphas[pix_id] : 0.f;
        has_loss_grad = has_loss_grad || v_render_a != 0.f;

        const bool do_dens = densification_error != nullptr && densification_error_map != nullptr;
        const float pixel_error = do_dens ? densification_error_map[pix_id] : 0.f;
        float edge_weight = 0.f;
        if constexpr (kEdgeScoring) {
            edge_weight = edge_weight_map[pix_id];
        }
        // A pixel without a loss gradient only matters for the statistics.
        const bool need_dens = do_dens && (densification_weight != nullptr || pixel_error != 0.f);
        const bool need_edge = kEdgeScoring && edge_weight > 0.f;
        active = active && (has_loss_grad || need_dens || need_edge);
        // index of last gaussian to contribute to this pixel
        const int32_t bin_final = active ? last_ids[pix_id] : -1;

        cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
        const int32_t warp_bin_final =
            cg::reduce(warp, bin_final, cg::greater<int>());
        const int32_t eff_range_end =
            block_effective_range_end(block, warp, s_warp_max, warp_bin_final, range_end);
        if (eff_range_end <= range_start) {
            return;
        }

        const uint32_t block_size = block.size();
        const uint32_t num_batches =
            (eff_range_end - range_start + block_size - 1) / block_size;

        extern __shared__ float4 s[];
        float4* xyz_opacity_batch = s; // [block_size]
        vec4* quat_batch =
            reinterpret_cast<vec4*>(&xyz_opacity_batch[block_size]); // [block_size]
        vec3* scale_batch =
            reinterpret_cast<vec3*>(&quat_batch[block_size]); // [block_size]
        mat3* mt_batch =
            reinterpret_cast<mat3*>(&scale_batch[block_size]); // [block_size]
        float* rgbs_batch =
            reinterpret_cast<float*>(&mt_batch[block_size]); // [block_size * CDIM]
        int32_t* id_batch =
            reinterpret_cast<int32_t*>(&rgbs_batch[block_size * CDIM]); // [block_size]
        float* edge_score_batch = nullptr;
        if constexpr (kEdgeScoring) {
            edge_score_batch = reinterpret_cast<float*>(&id_batch[block_size]);
        }

        // this is the T AFTER the last gaussian in this pixel
        const float T_final = 1.0f - render_alphas[pix_id];
        float T = T_final;
        // the contribution from gaussians behind the current one
        float buffer[CDIM] = {0.f};

        const bool have_bg = bg_images != nullptr || backgrounds != nullptr;
        float bg_accum = 0.f;
        if (have_bg) {
#pragma unroll
            for (uint32_t k = 0; k < CDIM; ++k) {
                float bg_val;
                if (bg_images != nullptr && k < 3u) {
                    bg_val = bg_images[static_cast<size_t>(k) * num_pix + pix_id];
                } else if (backgrounds != nullptr && k < 3u) {
                    bg_val = backgrounds[k];
                } else {
                    bg_val = 0.0f;
                }
                bg_accum += bg_val * v_render_c[k];
            }
        }

        // collect and process batches of gaussians
        // each thread loads one gaussian at a time before rasterizing
        for (uint32_t b = 0; b < num_batches; ++b) {
            // resync all threads before writing next batch of shared mem
            block.sync();

            // each thread fetch 1 gaussian from back to front
            // 0 index will be furthest back in batch
            // index of gaussian to load
            // batch end is the index of the last gaussian in the batch
            // These values can be negative so must be int32 instead of uint32
            const int32_t batch_end = eff_range_end - 1 - static_cast<int32_t>(block_size * b);
            const int32_t batch_size = min(static_cast<int32_t>(block_size), batch_end + 1 - range_start);
            const int32_t idx = batch_end - static_cast<int32_t>(tr);
            if constexpr (kEdgeScoring) {
                edge_score_batch[tr] = 0.f;
            }
            if (idx >= range_start) {
                int32_t g = flatten_ids[idx]; // flatten index in [C * N] or [nnz]
                id_batch[tr] = g;
                const vec3 xyz = means[g];
                float opac = activated_opacity(opacities[g]);
                if (compensations != nullptr)
                    opac *= compensations[g];
                xyz_opacity_batch[tr] = make_float4(xyz.x, xyz.y, xyz.z, opac);
                vec3 scale = activated_scale(scales[g]);
                if (dilations != nullptr)
                    scale = dilated_scale(scale, dilations[g]);
                const vec4 quat = quats[g];
                scale_batch[tr] = scale;
                quat_batch[tr] = quat;
                mt_batch[tr] = inverse_scale_rotation(quat_to_rotmat(quat), scale);
#pragma unroll
                for (uint32_t k = 0; k < CDIM; ++k) {
                    rgbs_batch[tr * CDIM + k] = colors[static_cast<size_t>(g) * CDIM + k];
                }
            }
            // wait for other threads to collect the gaussians in batch
            block.sync();
            // process gaussians in the current batch for this pixel
            // 0 index is the furthest back gaussian in the batch
            for (uint32_t t = max(0, batch_end - warp_bin_final); t < static_cast<uint32_t>(batch_size);
                 ++t) {
                bool valid = batch_end - static_cast<int32_t>(t) <= bin_final;
                float alpha = 0.f;
                float opac = 0.f;
                float vis = 0.f;
                vec3 xyz, o_minus_mu, gro, grd, grd_n, gcrod;
                mat3 Mt;
                if (valid) {
                    const float4 xyz_opac = xyz_opacity_batch[t];
                    opac = xyz_opac.w;
                    xyz = vec3(xyz_opac.x, xyz_opac.y, xyz_opac.z);
                    Mt = mt_batch[t];
                    o_minus_mu = ray_o - xyz;
                    gro = Mt * o_minus_mu;
                    grd = Mt * ray_d;
                    grd_n = safe_normalize(grd);
                    if (!(glm::dot(grd_n, gro) < 0.0f)) {
                        valid = false;
                    } else {
                        gcrod = glm::cross(grd_n, gro);
                        const float grayDist = glm::dot(gcrod, gcrod);
                        if (!(grayDist >= 0.0f) || !isfinite(grayDist)) {
                            valid = false;
                        } else {
                            const float power = -0.5f * grayDist;
                            vis = __expf(power);
                            const float raw_alpha = opac * vis;
                            if (!(raw_alpha >= 1.f / 255.f) || !isfinite(raw_alpha)) {
                                valid = false;
                            } else {
                                alpha = fminf(0.999f, raw_alpha);
                            }
                        }
                    }
                }

                const unsigned valid_mask = __ballot_sync(0xffffffffu, valid);
                if (valid_mask == 0u) {
                    continue;
                }
                const unsigned grad_mask = __ballot_sync(0xffffffffu, valid && has_loss_grad);
                float v_rgb_local[CDIM] = {0.f};
                vec3 v_mean_local = {0.f, 0.f, 0.f};
                vec3 v_scale_local = {0.f, 0.f, 0.f};
                vec4 v_quat_local = {0.f, 0.f, 0.f, 0.f};
                float v_opacity_local = 0.f;
                float densification_weight_local = 0.f;
                float densification_error_weighted_local = 0.f;
                float edge_score_local = 0.f;
                if (valid) {
                    const float ra = 1.0f / (1.0f - alpha);
                    T *= ra;
                    const float fac = alpha * T;
                    if (do_dens) {
                        densification_weight_local = fac;
                        densification_error_weighted_local = fac * pixel_error;
                    }
                    if constexpr (kEdgeScoring) {
                        const float edge_contribution = fac * edge_weight;
                        if (edge_weight > 0.0f && isfinite(edge_contribution)) {
                            edge_score_local = edge_contribution;
                        }
                    }
                    // Every remaining term is a multiple of the pixel's gradient.
                    if (has_loss_grad) {
                        bool use_surface_val = false;
                        bool use_surface_grad = false;
                        float clamp_tc_scale = 0.0f;
                        float clamp_inv_rd_sq = 0.0f;
                        float grd_s = 1.0f;
                        float grd_inv_ms = 0.0f;
                        float b_sq_u = 0.0f;
                        vec3 grd_u = {0.f, 0.f, 0.f};
                        vec3 gro_u = {0.f, 0.f, 0.f};
                        float t_star = 0.0f;
                        float depth_val = 0.0f;
                        if constexpr (CDIM != 3u) {
                            depth_val = rgbs_batch[t * CDIM + kDepthCh];
                            if (surface_depth) {
                                const float grd_m = fmaxf(fabsf(grd.x), fmaxf(fabsf(grd.y), fabsf(grd.z)));
                                if (grd_m > 1e-10f && isfinite(grd_m)) {
                                    grd_s = safe_rescale_factor(grd_m);
                                    grd_inv_ms = 1.0f / (grd_m * grd_s);
                                    grd_u = (grd * grd_s) * grd_inv_ms;
                                    gro_u = (gro * grd_s) * grd_inv_ms;
                                    b_sq_u = glm::dot(grd_u, grd_u);
                                    const float raw_t = -glm::dot(grd_u, gro_u) / b_sq_u;
                                    const float rd_sq = glm::dot(ray_d, ray_d);
                                    const float t_c =
                                        (rd_sq > 1e-20f) ? (-glm::dot(o_minus_mu, ray_d) / rd_sq) : 0.0f;
                                    if (isfinite(raw_t) && t_c > 1e-4f) {
                                        const float t_lo = 0.67f * t_c;
                                        const float t_hi = 2.0f * t_c;
                                        use_surface_val = true;
                                        if (raw_t > t_lo && raw_t < t_hi) {
                                            t_star = raw_t;
                                            use_surface_grad = true;
                                        } else if (raw_t <= t_lo) {
                                            t_star = t_lo;
                                            clamp_tc_scale = 0.67f;
                                            clamp_inv_rd_sq = 1.0f / rd_sq;
                                        } else {
                                            t_star = t_hi;
                                            clamp_tc_scale = 2.0f;
                                            clamp_inv_rd_sq = 1.0f / rd_sq;
                                        }
                                        depth_val = sigma_px * t_star;
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (uint32_t k = 0; k < CDIM; ++k) {
                            if constexpr (CDIM != 3u) {
                                if (k == kDepthCh && use_surface_val) {
                                    v_rgb_local[k] = 0.f;
                                    continue;
                                }
                            }
                            v_rgb_local[k] = fac * v_render_c[k];
                        }
                        float v_alpha = 0.f;
#pragma unroll
                        for (uint32_t k = 0; k < CDIM; ++k) {
                            if constexpr (CDIM != 3u) {
                                if (value_only_geometry_grad && (CDIM == 1u || k >= 3u)) {
                                    continue;
                                }
                            }
                            const float ck = (CDIM != 3u && k == kDepthCh) ? depth_val : rgbs_batch[t * CDIM + k];
                            v_alpha += (ck * T - buffer[k] * ra) * v_render_c[k];
                        }
                        v_alpha += T_final * ra * v_render_a;
                        if (have_bg) {
                            v_alpha += -T_final * ra * bg_accum;
                        }

                        const bool vis_unclamped = (opac * vis <= 0.999f);
                        const float s_surf =
                            (CDIM != 3u && use_surface_grad) ? (fac * v_render_c[kDepthCh] * sigma_px) : 0.f;
                        if (vis_unclamped || s_surf != 0.f) {
                            vec3 v_gro = {0.f, 0.f, 0.f};
                            vec3 v_grd = {0.f, 0.f, 0.f};
                            if (vis_unclamped) {
                                const float v_vis = opac * v_alpha;
                                const float v_gradDist = -0.5f * vis * v_vis;
                                const vec3 v_gcrod = 2.0f * v_gradDist * gcrod;
                                const vec3 v_grd_n = -glm::cross(v_gcrod, gro);
                                v_gro = glm::cross(v_gcrod, grd_n);
                                v_grd = safe_normalize_bw(grd, v_grd_n);
                                v_opacity_local = vis * v_alpha;
                            }
                            if constexpr (CDIM != 3u) {
                                if (s_surf != 0.f) {
                                    const float inv_b_u = ((-s_surf / b_sq_u) * grd_s) * grd_inv_ms;
                                    v_gro += inv_b_u * grd_u;
                                    v_grd += inv_b_u * (gro_u + (2.0f * t_star) * grd_u);
                                }
                            }
                            const mat3 v_Mt = glm::outerProduct(v_grd, ray_d) +
                                              glm::outerProduct(v_gro, o_minus_mu);
                            const vec3 v_o_minus_mu = glm::transpose(Mt) * v_gro;
                            if (all_finite(v_o_minus_mu)) {
                                v_mean_local += -v_o_minus_mu;
                            }
                            quat_log_scale_to_preci_half_vjp(
                                quat_batch[t], scale_batch[t], glm::transpose(v_Mt), v_gro, gro, v_grd, grd,
                                v_quat_local, v_scale_local);
                        }

                        if constexpr (CDIM != 3u) {
                            if (clamp_tc_scale > 0.0f) {
                                const float s_clamp =
                                    clamp_tc_scale * fac * v_render_c[kDepthCh] * sigma_px * clamp_inv_rd_sq;
                                v_mean_local += s_clamp * ray_d;
                            }
                        }

#pragma unroll
                        for (uint32_t k = 0; k < CDIM; ++k) {
                            const float ck = (CDIM != 3u && k == kDepthCh) ? depth_val : rgbs_batch[t * CDIM + k];
                            buffer[k] += ck * fac;
                        }
                    }
                }
                if (grad_mask != 0u) {
                    warpSum<CDIM>(v_rgb_local, warp);
                    warpSum(v_mean_local, warp);
                    warpSum(v_scale_local, warp);
                    warpSum(v_quat_local, warp);
                    warpSum(v_opacity_local, warp);
                }
                if (do_dens) {
                    warpSum(densification_weight_local, warp);
                    warpSum(densification_error_weighted_local, warp);
                }
                if constexpr (kEdgeScoring) {
                    warpSum(edge_score_local, warp);
                }
                if (warp.thread_rank() == 0) {
                    const int32_t g = id_batch[t];
                    if (grad_mask != 0u) {
                        float* v_rgb_ptr = v_colors + static_cast<size_t>(g) * CDIM;
#pragma unroll
                        for (uint32_t k = 0; k < CDIM; ++k) {
                            gpuAtomicAdd(v_rgb_ptr + k, v_rgb_local[k]);
                        }
                        atomic_add_vec3(v_means + g, v_mean_local);
                        const vec3 scale_chain = log_scale_chain(
                            activated_scale(scales[g]), scale_batch[t], dilations != nullptr);
                        atomic_add_vec3(v_scales + g, v_scale_local * scale_chain);
                        atomic_add_vec4(v_quats + g, v_quat_local);

                        // Detached from the covariance, as above.
                        if (compensations != nullptr)
                            v_opacity_local *= compensations[g];
                        const float derivative = lfs::core::sigmoid_derivative_from_logit(opacities[g]);
                        gpuAtomicAdd(v_opacities + g, v_opacity_local * derivative);
                    }
                    if (do_dens) {
                        if (densification_weight != nullptr)
                            gpuAtomicAdd(densification_weight + g, densification_weight_local);
                        gpuAtomicAdd(densification_error + g, densification_error_weighted_local);
                    }
                    if constexpr (kEdgeScoring) {
                        if (edge_score_local != 0.f)
                            gpuAtomicAdd(&edge_score_batch[t], edge_score_local);
                    }
                }
            }
            if constexpr (kEdgeScoring) {
                block.sync();
                if (tr < static_cast<uint32_t>(batch_size) && edge_score_batch[tr] != 0.f) {
                    gpuAtomicAdd(edge_score_out + id_batch[tr], edge_score_batch[tr]);
                }
            }
        }
    }

    ////////////////////////////////////////////////////////////////
    // Launch Function
    ////////////////////////////////////////////////////////////////

    template <uint32_t CDIM>
    void launch_rasterize_to_pixels_from_world_3dgs_bwd_kernel(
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
        const float* render_alphas,
        const int32_t* last_ids,
        const float* v_render_colors,
        const float* v_render_alphas,
        float* v_means,
        float* v_quats,
        float* v_scales,
        float* v_colors,
        float* v_opacities,
        float* densification_weight,
        float* densification_error,
        const float* densification_error_map,
        const float* edge_weight_map,
        float* edge_score_out,
        cudaStream_t stream, TileRange tiles, bool surface_depth, bool value_only_geometry_grad,
        const float2* camera_rays_oct) {
        const bool packed = false; // Only support non-packed for now
        LFS_ASSERT_MSG(C == 1u, "gsplat from-world backward rasterization requires C == 1");
        LFS_ASSERT_MSG(tile_size > 0u && (tile_size <= 16u || (tile_size % 16u) == 0u),
                       "gsplat tile_size must be in 1..16 or a positive multiple of 16");
        LFS_ASSERT_MSG(static_cast<uint64_t>(image_width) * image_height <= static_cast<uint64_t>(INT32_MAX),
                       "gsplat image pixel count exceeds INT32_MAX");
        const uint32_t tile_width = (image_width + tile_size - 1u) / tile_size;
        const uint32_t tile_height = (image_height + tile_size - 1u) / tile_size;
        const uint32_t block_tile_size =
            (tile_size >= 16u && (tile_size % 16u) == 0u) ? 16u : tile_size;
        const uint32_t block_width = (image_width + block_tile_size - 1u) / block_tile_size;

        if (n_isects == 0) {
            // Skip kernel launch if no intersections
            return;
        }

        const bool global_shutter = is_global_shutter_launch(rs_type, viewmats1);
        const bool perfect_pinhole = is_perfect_pinhole_launch(
            camera_model, radial_coeffs, tangential_coeffs, thin_prism_coeffs);
        const bool edge_scoring = edge_weight_map != nullptr && edge_score_out != nullptr;

        // Pixel rows of one launch and the rays for them. ray_d is null when the kernel computes
        // its own or reads rays_oct, the cached camera rays of the whole image; ray_o is null
        // whenever the whole image shares one origin.
        struct RowBand {
            uint32_t y_begin;
            uint32_t y_end;
            const float4* ray_d;
            const float4* ray_o;
            const float2* rays_oct = nullptr;
        };

        auto launch_args = [&](auto kernel, const RowBand& band, const dim3 threads, const size_t shmem_size) {
            set_kernel_max_dynamic_smem(
                kernel, static_cast<int>(shmem_size), "gsplat backward");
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
                render_alphas,
                last_ids,
                v_render_colors,
                v_render_alphas,
                reinterpret_cast<vec3*>(v_means),
                reinterpret_cast<vec4*>(v_quats),
                reinterpret_cast<vec3*>(v_scales),
                v_colors,
                v_opacities,
                densification_weight,
                densification_error,
                densification_error_map,
                edge_weight_map,
                edge_score_out, tiles, surface_depth, value_only_geometry_grad);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.rasterize_to_pixels_bwd");
        };

        auto dispatch = [&]<bool kEdgeScoring, bool kBatched>(const RowBand& band) {
            if constexpr (CDIM == 3) {
                if (block_tile_size == 16u) {
                    const dim3 threads(8, 16, 1);
                    // gro or center with opacity, S^-1 R^T, colour, id, edge score
                    const size_t shmem_size =
                        size_t{kBwdDualBatch} *
                        (sizeof(float4) + sizeof(mat3) + sizeof(float) * 3u + sizeof(int32_t) +
                         (kEdgeScoring ? sizeof(float) : 0u));
                    if (global_shutter && perfect_pinhole) {
                        launch_args(
                            rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel<float, true, true, kEdgeScoring, kBatched>,
                            band, threads, shmem_size);
                    } else if (global_shutter) {
                        launch_args(
                            rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel<float, true, false, kEdgeScoring, kBatched>,
                            band, threads, shmem_size);
                    } else {
                        launch_args(
                            rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel<float, false, false, kEdgeScoring, kBatched>,
                            band, threads, shmem_size);
                    }
                    return;
                }
            }

            const dim3 threads(block_tile_size, block_tile_size, 1);
            const size_t block_pixels = size_t{block_tile_size} * block_tile_size;
            size_t shmem_size =
                block_pixels *
                (sizeof(float4) + sizeof(vec4) + sizeof(vec3) + sizeof(mat3) +
                 sizeof(float) * CDIM + sizeof(int32_t));
            if constexpr (CDIM == 3) {
                constexpr size_t kOccCapBytes = 49152;
                if (shmem_size < kOccCapBytes) {
                    shmem_size = kOccCapBytes;
                }
            }
            if constexpr (kEdgeScoring) {
                shmem_size += block_pixels * sizeof(float);
            }
            if constexpr (CDIM == 3) {
                if (global_shutter && perfect_pinhole) {
                    launch_args(
                        rasterize_to_pixels_from_world_3dgs_bwd_kernel<CDIM, float, true, kEdgeScoring, kBatched>,
                        band, threads, shmem_size);
                    return;
                }
            }
            launch_args(
                rasterize_to_pixels_from_world_3dgs_bwd_kernel<CDIM, float, false, kEdgeScoring, kBatched>,
                band, threads, shmem_size);
        };
        auto dispatch_batched = [&]<bool kEdgeScoring>(const RowBand& band) {
            if (tiles.end == UINT32_MAX)
                dispatch.template operator()<kEdgeScoring, false>(band);
            else
                dispatch.template operator()<kEdgeScoring, true>(band);
        };
        auto backward_rows = [&](const RowBand& band) {
            if (edge_scoring)
                dispatch_batched.template operator()<true>(band);
            else
                dispatch_batched.template operator()<false>(band);
        };

        if (global_shutter && ((CDIM == 3 && perfect_pinhole) || camera_rays_oct != nullptr)) {
            backward_rows({0u, image_height, nullptr, nullptr, camera_rays_oct});
            return;
        }

        const RayBandPlan plan =
            plan_ray_bands(image_width, image_height, block_tile_size, !global_shutter);
        auto* const ray_d = static_cast<float4*>(ensure_gsplat_ray_workspace(plan.bytes, stream));
        float4* const ray_o = global_shutter ? nullptr : ray_d + plan.pixels;
        for (uint32_t y_begin = 0; y_begin < image_height; y_begin += plan.rows) {
            const uint32_t y_end = min(y_begin + plan.rows, image_height);
            if (!tile_range_touches_rows(tiles, tile_width, tile_size, y_begin, y_end))
                continue;
            launch_precompute_world_rays_band(
                viewmats0, viewmats1, Ks, camera_model, rs_type, radial_coeffs, tangential_coeffs,
                thin_prism_coeffs, image_width, image_height, tile_size, y_begin, y_end, masks,
                ray_d, ray_o, stream, tiles);
            backward_rows({y_begin, y_end, ray_d, ray_o});
        }
    }

    ////////////////////////////////////////////////////////////////
    // Explicit Instantiations
    ////////////////////////////////////////////////////////////////

#define __INS__(CDIM)                                                                            \
    template void launch_rasterize_to_pixels_from_world_3dgs_bwd_kernel<CDIM>(                   \
        const float* means,                                                                      \
        const float* quats,                                                                      \
        const float* scales,                                                                     \
        const float* colors,                                                                     \
        const float* opacities,                                                                  \
        const float* backgrounds,                                                                \
        const float* bg_images,                                                                  \
        const bool* masks,                                                                       \
        const float* compensations,                                                              \
        const float* dilations,                                                                  \
        uint32_t C,                                                                              \
        uint32_t N,                                                                              \
        uint32_t n_isects,                                                                       \
        uint32_t image_width,                                                                    \
        uint32_t image_height,                                                                   \
        uint32_t tile_size,                                                                      \
        const float* viewmats0,                                                                  \
        const float* viewmats1,                                                                  \
        const float* Ks,                                                                         \
        CameraModelType camera_model,                                                            \
        const UnscentedTransformParameters& ut_params,                                           \
        ShutterType rs_type,                                                                     \
        const float* radial_coeffs,                                                              \
        const float* tangential_coeffs,                                                          \
        const float* thin_prism_coeffs,                                                          \
        const int32_t* tile_offsets,                                                             \
        const int32_t* flatten_ids,                                                              \
        const float* render_alphas,                                                              \
        const int32_t* last_ids,                                                                 \
        const float* v_render_colors,                                                            \
        const float* v_render_alphas,                                                            \
        float* v_means,                                                                          \
        float* v_quats,                                                                          \
        float* v_scales,                                                                         \
        float* v_colors,                                                                         \
        float* v_opacities,                                                                      \
        float* densification_weight,                                                             \
        float* densification_error,                                                              \
        const float* densification_error_map,                                                    \
        const float* edge_weight_map,                                                            \
        float* edge_score_out,                                                                   \
        cudaStream_t stream, TileRange tiles, bool surface_depth, bool value_only_geometry_grad, \
        const float2* camera_rays_oct);

    __INS__(1)
    __INS__(3)
    __INS__(4)
    __INS__(8)
#undef __INS__

} // namespace gsplat_lfs
