/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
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

    // 16x16 tile, 128 threads = 4 warps mapped to four 8x8 quadrants, two horizontally
    // adjacent pixels per thread; 128-splat batches share ~18-19 KB smem with s_acc[128][F].
    constexpr uint32_t kBwdDualThreads = 128u;
    constexpr uint32_t kBwdDualBatch = 128u;
    // A raster block has at most 256 threads.
    constexpr uint32_t kMaxBlockWarps = 8u;

    struct PixelBwd {
        int32_t bin_final;  // index of the last contributing gaussian; -1 when the pixel is skipped
        bool has_loss_grad; // any colour or alpha gradient; otherwise the pixel only feeds statistics
        vec3 ray_d;
        float T;
        float buffer[3];
        float v_render_c[3];
        // Precombined T_final * (v_render_a - bg_accum); collapses 3 per-pixel fields into 1.
        float tail_alpha_grad;
        float pixel_error;
        float edge_weight;
    };

    // Per-thread gradient accumulation for one gaussian. v_scale is algebraically derived
    // once per CTA during flush as -(v_gro * gro + sum_c Mt[c] * v_Mt[c]).
    struct SplatGrad {
        float v_rgb[3] = {0.f, 0.f, 0.f};
        vec3 v_gro = vec3(0.f);
        // kSharedOrigin: outer(v_grd, ray_d) only; the origin term follows from v_gro at flush.
        // Otherwise the complete gradient of S^-1 R^T.
        mat3 v_Mt = mat3(0.f);
        float v_opacity = 0.f;
        float dens_w = 0.f;
        float dens_e = 0.f;
        float edge_score = 0.f;
    };

    // Result bits of contribute_pixel.
    constexpr uint32_t kPixelHit = 1u;       // the gaussian contributes to the pixel
    constexpr uint32_t kPixelGrad = 2u;      // ... and the pixel has a loss gradient
    constexpr uint32_t kPixelUnclamped = 4u; // ... and geometry gets a gradient (unclamped alpha or surface depth)
    constexpr uint32_t kPixelMt = 8u;        // ... and Mt / scale / quat get a gradient

    // Per-slot CTA accumulation flags in s_flags[128].
    constexpr uint32_t kFlagGrad = 1u;
    constexpr uint32_t kFlagUnclamped = 2u;
    constexpr uint32_t kFlagDens = 4u;
    constexpr uint32_t kFlagEdge = 8u;
    constexpr uint32_t kFlagMt = 16u;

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
#pragma unroll
        for (uint32_t k = 0; k < 3; ++k) {
            pix.v_render_c[k] = v_render_colors[static_cast<int64_t>(k) * num_pix + pix_id];
        }
        const float v_render_a = v_render_alphas != nullptr ? v_render_alphas[pix_id] : 0.f;
        pix.has_loss_grad = pix.v_render_c[0] != 0.f || pix.v_render_c[1] != 0.f ||
                            pix.v_render_c[2] != 0.f || v_render_a != 0.f;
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

        float bg_accum = 0.f;
        if (bg_images != nullptr || backgrounds != nullptr) {
#pragma unroll
            for (uint32_t k = 0; k < 3; ++k) {
                const float bg_val = bg_images != nullptr
                                         ? bg_images[static_cast<int64_t>(k) * num_pix + pix_id]
                                         : backgrounds[k];
                bg_accum += bg_val * pix.v_render_c[k];
            }
        }
        const float T_final = 1.0f - render_alphas[pix_id];
        pix.T = T_final;
        pix.tail_alpha_grad = T_final * (v_render_a - bg_accum);
        pix.bin_final = last_ids[pix_id];
    }

    template <bool kSharedOrigin, bool kEdgeScoring>
    __device__ __forceinline__ uint32_t contribute_pixel(
        PixelBwd& pix,
        const int32_t isect_idx,
        const float opac,
        const float max_gray_dist,
        const mat3& Mt,
        const vec3& gro,
        const vec3& o_minus_mu, // read only when !kSharedOrigin
        const float rgb0,
        const float rgb1,
        const float rgb2,
        const bool do_dens,
        SplatGrad& grad) {
        if (isect_idx > pix.bin_final) {
            return 0u;
        }
        const vec3 grd = Mt * pix.ray_d;
        bool use_fast = (max_gray_dist >= 0.0f);
        if constexpr (!kSharedOrigin) {
            if (use_fast) {
                const float gro_max = fmaxf(fabsf(gro.x), fmaxf(fabsf(gro.y), fabsf(gro.z)));
                use_fast = (gro_max >= 1e-7f && gro_max <= 1e7f);
            }
        }
        vec3 grd_n(0.f);
        vec3 gcrod(0.f);
        vec3 c_unnorm(0.f);
        float inv_len = 0.f;
        float grayDist;
        if (use_fast) {
            if (!(glm::dot(grd, gro) < 0.0f)) {
                return 0u;
            }
            const float grd_sq = glm::dot(grd, grd);
            c_unnorm = glm::cross(grd, gro);
            const float c_sq = glm::dot(c_unnorm, c_unnorm);
            if (!(c_sq <= max_gray_dist * grd_sq)) {
                return 0u;
            }
            inv_len = rsqrtf(grd_sq);
            grayDist = c_sq * (inv_len * inv_len);
        } else {
            grd_n = safe_normalize(grd);
            if (!(glm::dot(grd_n, gro) < 0.0f)) {
                return 0u;
            }
            gcrod = glm::cross(grd_n, gro);
            grayDist = glm::dot(gcrod, gcrod);
        }
        if (!(grayDist >= 0.0f) || !isfinite(grayDist)) {
            return 0u;
        }
        const float vis = __expf(-0.5f * grayDist);
        const float raw_alpha = opac * vis;
        if (!(raw_alpha >= ALPHA_THRESHOLD) || !isfinite(raw_alpha)) {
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
        const float v_alpha = (rgb0 * pix.T - pix.buffer[0] * ra) * pix.v_render_c[0] +
                              (rgb1 * pix.T - pix.buffer[1] * ra) * pix.v_render_c[1] +
                              (rgb2 * pix.T - pix.buffer[2] * ra) * pix.v_render_c[2] +
                              pix.tail_alpha_grad * ra;

        uint32_t result = kPixelHit | kPixelGrad;
        if (raw_alpha <= 0.999f) {
            result |= kPixelUnclamped;
            if (use_fast) {
                grd_n = grd * inv_len;
                gcrod = c_unnorm * inv_len;
            }
            const float v_vis = opac * v_alpha;
            const float v_gradDist = -0.5f * vis * v_vis;
            const vec3 v_gcrod = 2.0f * v_gradDist * gcrod;
            const vec3 v_grd_n = -glm::cross(v_gcrod, gro);
            const vec3 v_gro = glm::cross(v_gcrod, grd_n);
            const vec3 v_grd = use_fast ? safe_normalize_bw_fast(grd_n, inv_len, v_grd_n)
                                        : safe_normalize_bw(grd, v_grd_n);
            // Guard v_gro and v_Mt independently so one overflowing pixel never poisons the CTA sum.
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
            grad.v_opacity += vis * v_alpha;
        }

        pix.buffer[0] += rgb0 * fac;
        pix.buffer[1] += rgb1 * fac;
        pix.buffer[2] += rgb2 * fac;
        return result;
    }

    // Transposed warp reduce-scatter for 16 fields in 16 SHFLs (natural linear lane order).
    // On return, lane l (0 <= l < 16) holds sum_{j=0..31} a_j[l].
    __device__ __forceinline__ float warp_reduce_scatter_16(const float (&a)[16], const uint32_t lane) {
        float s8[8];
        const bool b3 = (lane & 8u) != 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float keep = b3 ? a[i + 8] : a[i];
            const float send = b3 ? a[i] : a[i + 8];
            s8[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
        }

        float s4[4];
        const bool b2 = (lane & 4u) != 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float keep = b2 ? s8[i + 4] : s8[i];
            const float send = b2 ? s8[i] : s8[i + 4];
            s4[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
        }

        float s2[2];
        const bool b1 = (lane & 2u) != 0u;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float keep = b1 ? s4[i + 2] : s4[i];
            const float send = b1 ? s4[i] : s4[i + 2];
            s2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 2);
        }

        const bool b0 = (lane & 1u) != 0u;
        const float keep0 = b0 ? s2[1] : s2[0];
        const float send0 = b0 ? s2[0] : s2[1];
        const float s1 = keep0 + __shfl_xor_sync(0xffffffffu, send0, 1);

        return s1 + __shfl_xor_sync(0xffffffffu, s1, 16);
    }

    // Transposed warp reduce-scatter for 8 fields in 9 SHFLs.
    // On return, lane l holds sum_{j=0..31} a_j[l & 7].
    __device__ __forceinline__ float warp_reduce_scatter_8(const float (&a)[8], const uint32_t lane) {
        float s4[4];
        const bool b2 = (lane & 4u) != 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float keep = b2 ? a[i + 4] : a[i];
            const float send = b2 ? a[i] : a[i + 4];
            s4[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
        }

        float s2[2];
        const bool b1 = (lane & 2u) != 0u;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float keep = b1 ? s4[i + 2] : s4[i];
            const float send = b1 ? s4[i] : s4[i + 2];
            s2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 2);
        }

        const bool b0 = (lane & 1u) != 0u;
        float s = (b0 ? s2[1] : s2[0]) + __shfl_xor_sync(0xffffffffu, b0 ? s2[0] : s2[1], 1);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        return s;
    }

    // Transposed warp reduce-scatter for up to 4 fields in 6 SHFLs.
    // On return, lane l holds the warp sum of field (l & 3).
    __device__ __forceinline__ float warp_reduce_scatter_4(
        const float e0, const float e1, const float e2, const float e3, const uint32_t lane) {
        const bool b1 = (lane & 2u) != 0u;
        const float a0 = (b1 ? e2 : e0) + __shfl_xor_sync(0xffffffffu, b1 ? e0 : e2, 2);
        const float a1 = (b1 ? e3 : e1) + __shfl_xor_sync(0xffffffffu, b1 ? e1 : e3, 2);
        const bool b0 = (lane & 1u) != 0u;
        float s = (b0 ? a1 : a0) + __shfl_xor_sync(0xffffffffu, b0 ? a0 : a1, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        return s;
    }

    // Transposed warp reduce-scatter for 2 fields in 5 SHFLs.
    // On return, lane l holds the warp sum of field (l & 1).
    __device__ __forceinline__ float warp_reduce_scatter_2(
        const float e0, const float e1, const uint32_t lane) {
        const bool b0 = (lane & 1u) != 0u;
        float s = (b0 ? e1 : e0) + __shfl_xor_sync(0xffffffffu, b0 ? e0 : e1, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        return s;
    }

    __device__ __forceinline__ float warp_reduce_1(float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        return v;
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
    // kMipFilter removes dilation/compensation loads and math on unfiltered runs.
    template <typename scalar_t, bool kSharedOrigin, bool kPerfectPinhole, bool kEdgeScoring, bool kBatched, bool kMipFilter>
    __global__ void __launch_bounds__(kBwdDualThreads, kSharedOrigin ? 4 : 3)
        rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel(
            const uint32_t C,
            const uint32_t N,
            const uint32_t n_isects,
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

        // Map the 4 warps to four 8x8 quadrants; each thread owns 2 horizontally adjacent pixels.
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

        const bool do_dens = densification_error != nullptr && densification_error_map != nullptr;

        // Static shared memory stays a multiple of 16 bytes so s[] below is float4-aligned.
        // Every return above is CTA-uniform, so all threads reach the barriers.
        __shared__ GlobalShutterPose s_pose;
        __shared__ int32_t s_warp_max[kMaxBlockWarps];
        __shared__ uint32_t s_warp_bits[4][4];
        if constexpr (kSharedOrigin) {
            if (tr == 0u)
                init_global_shutter_pose(s_pose, viewmats0 + cid * 16u, Ks + cid * 9u);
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
            (eff_range_end - range_start + static_cast<int32_t>(kBwdDualBatch) - 1) /
            static_cast<int32_t>(kBwdDualBatch);
        const uint32_t s_acc_stride = do_dens ? 19u : 17u;

        extern __shared__ float4 s[];
        // xyz: gro = S^-1 R^T (cam_o - center) for a shared origin, else the center; w: opacity.
        float4* origin_opacity_batch = s;
        // xyz: rgb color; w: max_gray_dist (>= 0 normal fast path, -2 extreme-scale fallback).
        float4* rgbs_maxdist_batch = &origin_opacity_batch[kBwdDualBatch];
        mat3* mt_batch = reinterpret_cast<mat3*>(&rgbs_maxdist_batch[kBwdDualBatch]);
        int32_t* id_batch = reinterpret_cast<int32_t*>(&mt_batch[kBwdDualBatch]);
        uint32_t* s_flags = reinterpret_cast<uint32_t*>(&id_batch[kBwdDualBatch]);
        // Odd stride (17 or 19) gives zero bank conflicts for both warp RED.SHARED and 128-thr flush.
        float* s_acc = reinterpret_cast<float*>(&s_flags[kBwdDualBatch]);

        // Zero our owned accumulator slot once; CTA flush re-zeroes only touched fields.
        s_flags[tr] = 0u;
        {
            float* const my_acc = &s_acc[tr * s_acc_stride];
            for (uint32_t f = 0u; f < s_acc_stride; ++f) {
                my_acc[f] = 0.0f;
            }
        }

        const float bx0_f = static_cast<float>(block_x0);
        const float by0_f = static_cast<float>(block_y0);

        for (uint32_t b = 0; b < num_batches; ++b) {
            const int32_t batch_end = eff_range_end - 1 - static_cast<int32_t>(kBwdDualBatch * b);
            const int32_t batch_size = min(static_cast<int32_t>(kBwdDualBatch), batch_end + 1 - range_start);
            const int32_t idx = batch_end - static_cast<int32_t>(tr);

            // Step 1: 128 threads cooperatively stage 128 splats + compute 8x8 quadrant bitmasks.
            // No barrier is needed after previous batch's flush because each thread exclusively
            // owns slot `tr` during both flush(b-1) and stage(b).
            uint8_t qmask = 0u;
            if (idx >= range_start) {
                const int32_t g = flatten_ids[idx];
                qmask = compute_quad_mask_16x16(means2d, radii, g, bx0_f, by0_f);
                if (qmask != 0u) {
                    float opac = activated_opacity(opacities[g]);
                    if constexpr (kMipFilter) {
                        if (compensations != nullptr)
                            opac *= compensations[g];
                    }
                    if (isfinite(opac) && opac >= ALPHA_THRESHOLD) {
                        id_batch[tr] = g;
                        vec3 scale = activated_scale(scales[g]);
                        if constexpr (kMipFilter) {
                            if (dilations != nullptr)
                                scale = dilated_scale(scale, dilations[g]);
                        }
                        const mat3 Mt = inverse_scale_rotation(quat_to_rotmat(quats[g]), scale);
                        mt_batch[tr] = Mt;
                        vec3 origin = means[g];
                        if constexpr (kSharedOrigin)
                            origin = Mt * (cam_o - origin);
                        origin_opacity_batch[tr] = make_float4(origin.x, origin.y, origin.z, opac);

                        const float min_s = fminf(scale.x, fminf(scale.y, scale.z));
                        const float max_s = fmaxf(scale.x, fmaxf(scale.y, scale.z));
                        bool safe_range = (min_s >= 1e-7f && max_s <= 1e7f);
                        if constexpr (kSharedOrigin) {
                            const float gro_max = fmaxf(fabsf(origin.x), fmaxf(fabsf(origin.y), fabsf(origin.z)));
                            safe_range = safe_range && (gro_max >= 1e-7f && gro_max <= 1e7f);
                        }
                        const float max_gray_dist = safe_range ? (2.0f * logf(opac * 255.0f) + 1e-3f) : -2.0f;
                        const size_t color = static_cast<size_t>(g) * 3u;
                        rgbs_maxdist_batch[tr] = make_float4(
                            colors[color + 0], colors[color + 1], colors[color + 2], max_gray_dist);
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

            // Barrier 1: publish staged splats, bitmasks, and clean s_acc/s_flags.
            block.sync();

            // Step 2: each warp walks ONLY splats touching its 8x8 quadrant and active in [t_begin, batch_size).
            uint32_t t_begin = static_cast<uint32_t>(batch_size);
            if (warp_bin_final >= batch_end - (batch_size - 1)) {
                t_begin = (warp_bin_final >= batch_end)
                              ? 0u
                              : static_cast<uint32_t>(batch_end - warp_bin_final);
            }
            const uint32_t t_end = static_cast<uint32_t>(batch_size);

#pragma unroll
            for (uint32_t chunk = 0u; chunk < 4u; ++chunk) {
                const uint32_t chunk_base = chunk << 5;
                if (chunk_base >= t_end)
                    break;
                if (chunk_base + 32u <= t_begin)
                    continue;
                uint32_t mask = s_warp_bits[warp_id][chunk];
                if (t_begin > chunk_base) {
                    mask &= (0xffffffffu << (t_begin - chunk_base));
                }
                if (t_end < chunk_base + 32u) {
                    mask &= ((1u << (t_end - chunk_base)) - 1u);
                }
                while (mask != 0u) {
                    const uint32_t bit = static_cast<uint32_t>(__ffs(mask) - 1);
                    mask &= mask - 1u;
                    const uint32_t t = chunk_base + bit;
                    const int32_t isect_idx = batch_end - static_cast<int32_t>(t);
                    const float4 origin_opac = origin_opacity_batch[t];
                    const vec3 origin(origin_opac.x, origin_opac.y, origin_opac.z);
                    const float opac = origin_opac.w;
                    const float4 rgb_md = rgbs_maxdist_batch[t];
                    const mat3 Mt = mt_batch[t];

                    SplatGrad grad;
                    uint32_t hit = 0u;
                    if constexpr (kSharedOrigin) {
                        hit = contribute_pixel<true, kEdgeScoring>(
                            pix0, isect_idx, opac, rgb_md.w, Mt, origin, origin,
                            rgb_md.x, rgb_md.y, rgb_md.z, do_dens, grad);
                        hit |= contribute_pixel<true, kEdgeScoring>(
                            pix1, isect_idx, opac, rgb_md.w, Mt, origin, origin,
                            rgb_md.x, rgb_md.y, rgb_md.z, do_dens, grad);
                    } else {
                        const vec3 o_minus_mu0 = ray_o0 - origin;
                        const vec3 o_minus_mu1 = ray_o1 - origin;
                        hit = contribute_pixel<false, kEdgeScoring>(
                            pix0, isect_idx, opac, rgb_md.w, Mt, Mt * o_minus_mu0, o_minus_mu0,
                            rgb_md.x, rgb_md.y, rgb_md.z, do_dens, grad);
                        hit |= contribute_pixel<false, kEdgeScoring>(
                            pix1, isect_idx, opac, rgb_md.w, Mt, Mt * o_minus_mu1, o_minus_mu1,
                            rgb_md.x, rgb_md.y, rgb_md.z, do_dens, grad);
                    }

                    const unsigned valid_mask = __ballot_sync(0xffffffffu, hit != 0u);
                    if (valid_mask == 0u) {
                        continue;
                    }
                    const unsigned grad_mask = __ballot_sync(0xffffffffu, (hit & kPixelGrad) != 0u);
                    const unsigned unclamped_mask = __ballot_sync(0xffffffffu, (hit & kPixelUnclamped) != 0u);

                    float my_val = 0.0f;
                    bool do_write = false;
                    uint32_t warp_flags = 0u;

                    if (unclamped_mask != 0u) {
                        warp_flags |= kFlagGrad | kFlagUnclamped;
                        const float a[16] = {
                            grad.v_rgb[0], grad.v_rgb[1], grad.v_rgb[2],
                            grad.v_gro.x, grad.v_gro.y, grad.v_gro.z,
                            grad.v_Mt[0].x, grad.v_Mt[0].y, grad.v_Mt[0].z,
                            grad.v_Mt[1].x, grad.v_Mt[1].y, grad.v_Mt[1].z,
                            grad.v_Mt[2].x, grad.v_Mt[2].y, grad.v_Mt[2].z,
                            grad.v_opacity};
                        const float core_sum = warp_reduce_scatter_16(a, lane);
                        if (lane < 16u) {
                            my_val = core_sum;
                            do_write = true;
                        }
                    } else if (grad_mask != 0u) {
                        warp_flags |= kFlagGrad;
                        const float rgb_sum = warp_reduce_scatter_4(
                            grad.v_rgb[0], grad.v_rgb[1], grad.v_rgb[2], 0.0f, lane);
                        if (lane < 3u) {
                            my_val = rgb_sum;
                            do_write = true;
                        }
                    }

                    if (do_dens || kEdgeScoring) {
                        float stats_sum = 0.0f;
                        uint32_t stats_count = 0u;
                        if (do_dens) {
                            warp_flags |= kFlagDens;
                            if constexpr (kEdgeScoring) {
                                warp_flags |= kFlagEdge;
                                stats_sum = warp_reduce_scatter_4(
                                    grad.dens_e, grad.dens_w, grad.edge_score, 0.0f, lane);
                                stats_count = 3u;
                            } else {
                                stats_sum = warp_reduce_scatter_2(grad.dens_e, grad.dens_w, lane);
                                stats_count = 2u;
                            }
                        } else if constexpr (kEdgeScoring) {
                            warp_flags |= kFlagEdge;
                            stats_sum = warp_reduce_1(grad.edge_score);
                            stats_count = 1u;
                        }
                        if (lane >= 16u && lane < 16u + stats_count) {
                            my_val = stats_sum;
                            do_write = true;
                        }
                    }

                    if (do_write && my_val != 0.0f) {
                        atomicAdd(&s_acc[t * s_acc_stride + lane], my_val);
                    }
                    if (lane == 0u && warp_flags != 0u) {
                        atomicOr(&s_flags[t], warp_flags);
                    }
                }
            }

            // Barrier 2: all 4 warps finished accumulating into s_acc[0..batch_size-1].
            block.sync();

            // Step 3: 128-thread parallel CTA flush (4x fewer global REDs & quat VJPs than per-warp).
            if (tr < static_cast<uint32_t>(batch_size)) {
                const uint32_t flags = s_flags[tr];
                if (flags != 0u) {
                    const int32_t g = id_batch[tr];
                    float* const acc = &s_acc[tr * s_acc_stride];

                    if (flags & kFlagGrad) {
                        const float vr = acc[0];
                        const float vg = acc[1];
                        const float vb = acc[2];
                        acc[0] = 0.0f;
                        acc[1] = 0.0f;
                        acc[2] = 0.0f;
                        if (vr != 0.0f || vg != 0.0f || vb != 0.0f) {
                            float* const v_rgb_ptr = v_colors + static_cast<size_t>(g) * 3u;
                            gpuAtomicAdd(v_rgb_ptr, vr);
                            gpuAtomicAdd(v_rgb_ptr + 1, vg);
                            gpuAtomicAdd(v_rgb_ptr + 2, vb);
                        }
                    }

                    if (flags & kFlagUnclamped) {
                        const vec3 v_gro(acc[3], acc[4], acc[5]);
                        mat3 v_Mt(
                            vec3(acc[6], acc[7], acc[8]),
                            vec3(acc[9], acc[10], acc[11]),
                            vec3(acc[12], acc[13], acc[14]));
                        float v_opacity = acc[15];
#pragma unroll
                        for (uint32_t f = 3u; f < 16u; ++f) {
                            acc[f] = 0.0f;
                        }

                        const mat3 Mt = mt_batch[tr];
                        const vec3 v_mean = -(glm::transpose(Mt) * v_gro);
                        if (all_finite(v_mean)) {
                            atomic_add_vec3(v_means + g, v_mean);
                        }

                        // Exact algebraic identity:
                        // v_log_scale = -(v_gro * gro + sum_c Mt[c] * v_Mt[c]) for kSharedOrigin,
                        // and -(sum_c Mt[c] * v_Mt[c]) for !kSharedOrigin (v_Mt already includes o-mu).
                        vec3 v_scale_raw = -(Mt[0] * v_Mt[0] + Mt[1] * v_Mt[1] + Mt[2] * v_Mt[2]);
                        if constexpr (kSharedOrigin) {
                            const float4 orig_opac = origin_opacity_batch[tr];
                            const vec3 gro(orig_opac.x, orig_opac.y, orig_opac.z);
                            v_scale_raw -= v_gro * gro;
                        }
                        if (!isfinite(v_scale_raw.x))
                            v_scale_raw.x = 0.0f;
                        if (!isfinite(v_scale_raw.y))
                            v_scale_raw.y = 0.0f;
                        if (!isfinite(v_scale_raw.z))
                            v_scale_raw.z = 0.0f;

                        const vec3 scale_act = activated_scale(scales[g]);
                        vec3 eff_scale = scale_act;
                        if constexpr (kMipFilter) {
                            if (dilations != nullptr) {
                                eff_scale = dilated_scale(scale_act, dilations[g]);
                                v_scale_raw *= log_scale_chain(scale_act, eff_scale, true);
                            }
                        }
                        if (v_scale_raw.x != 0.0f || v_scale_raw.y != 0.0f || v_scale_raw.z != 0.0f) {
                            atomic_add_vec3(v_scales + g, v_scale_raw);
                        }

                        // The quaternion VJP is linear in v_Mt, so it runs once on the CTA's sum.
                        if constexpr (kSharedOrigin) {
                            v_Mt += glm::outerProduct(v_gro, cam_o - means[g]);
                        }
                        vec4 v_quat(0.f, 0.f, 0.f, 0.f);
                        quat_log_scale_to_preci_half_vjp_quat_only(
                            quats[g], eff_scale, glm::transpose(v_Mt), v_quat);
                        if (v_quat.x != 0.0f || v_quat.y != 0.0f || v_quat.z != 0.0f || v_quat.w != 0.0f) {
                            atomic_add_vec4(v_quats + g, v_quat);
                        }

                        // Compensation scales opacity gradient only and stays detached from covariance.
                        if constexpr (kMipFilter) {
                            if (compensations != nullptr)
                                v_opacity *= compensations[g];
                        }
                        if (v_opacity != 0.0f) {
                            gpuAtomicAdd(v_opacities + g,
                                         v_opacity * lfs::core::sigmoid_derivative_from_logit(opacities[g]));
                        }
                    }

                    if (flags & kFlagDens) {
                        const float de = acc[16];
                        const float dw = acc[17];
                        acc[16] = 0.0f;
                        acc[17] = 0.0f;
                        if (densification_weight != nullptr && dw != 0.0f) {
                            gpuAtomicAdd(densification_weight + g, dw);
                        }
                        if (de != 0.0f) {
                            gpuAtomicAdd(densification_error + g, de);
                        }
                    }

                    if constexpr (kEdgeScoring) {
                        if (flags & kFlagEdge) {
                            const uint32_t edge_slot = do_dens ? 18u : 16u;
                            const float es = acc[edge_slot];
                            acc[edge_slot] = 0.0f;
                            if (es != 0.0f) {
                                gpuAtomicAdd(edge_score_out + g, es);
                            }
                        }
                    }

                    s_flags[tr] = 0u;
                }
            }
        }
    }

    ////////////////////////////////////////////////////////////////
    // Backward Dual-Pixel Geometry Kernel (CDIM == 4 or 8, 16x16 CTA)
    ////////////////////////////////////////////////////////////////

    template <uint32_t CDIM>
    struct PixelBwdGeom {
        int32_t bin_final;
        bool has_loss_grad;
        vec3 ray_d;
        float sigma_px;
        float T;
        float buffer[CDIM];
        float v_render_c[CDIM];
        float tail_alpha_grad;
        float pixel_error;
        float edge_weight;
    };

    template <uint32_t CDIM>
    struct SplatGradGeom {
        float v_rgb[CDIM] = {0.f};
        vec3 v_gro = vec3(0.f);
        mat3 v_Mt = mat3(0.f);
        float v_opacity = 0.f;
        vec3 v_mean_extra = vec3(0.f);
        float dens_w = 0.f;
        float dens_e = 0.f;
        float edge_score = 0.f;
    };

    template <uint32_t CDIM, bool kPerfectPinhole, bool kEdgeScoring>
    __device__ __forceinline__ void init_pixel_bwd_geom(
        PixelBwdGeom<CDIM>& pix,
        const uint32_t i,
        const uint32_t j,
        const uint32_t image_width,
        const uint32_t image_height,
        const GlobalShutterPose& pose,
        const float* viewmat0,
        const CameraModelType camera_model_type,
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
        pix = PixelBwdGeom<CDIM>{};
        pix.bin_final = -1;
        pix.sigma_px = 1.0f;
        if (i >= image_height || j >= image_width)
            return;
        const int64_t num_pix = static_cast<int64_t>(image_width) * image_height;
        const int64_t pix_id = static_cast<int64_t>(i) * image_width + j;
        bool has_grad = false;
#pragma unroll
        for (uint32_t k = 0; k < CDIM; ++k) {
            pix.v_render_c[k] = v_render_colors[static_cast<int64_t>(k) * num_pix + pix_id];
            has_grad = has_grad || (pix.v_render_c[k] != 0.f);
        }
        const float v_render_a = v_render_alphas != nullptr ? v_render_alphas[pix_id] : 0.f;
        pix.has_loss_grad = has_grad || (v_render_a != 0.f);
        if (do_dens)
            pix.pixel_error = densification_error_map[pix_id];
        if constexpr (kEdgeScoring)
            pix.edge_weight = edge_weight_map[pix_id];
        const bool need_dens = do_dens && (have_dens_weight || pix.pixel_error != 0.f);
        const bool need_edge = kEdgeScoring && pix.edge_weight > 0.f;
        if (!pix.has_loss_grad && !need_dens && !need_edge)
            return;

        if constexpr (kPerfectPinhole) {
            const CameraRay camera_ray =
                perfect_pinhole_camera_ray(pose, static_cast<float>(j) + 0.5f, static_cast<float>(i) + 0.5f);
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

        if (camera_model_type == CameraModelType::PINHOLE) {
            pix.sigma_px = viewmat0[8] * pix.ray_d.x + viewmat0[9] * pix.ray_d.y + viewmat0[10] * pix.ray_d.z;
        }

        float bg_accum = 0.f;
        if (bg_images != nullptr || backgrounds != nullptr) {
#pragma unroll
            for (uint32_t k = 0; k < 3u; ++k) {
                const float bg_val = bg_images != nullptr
                                         ? bg_images[static_cast<int64_t>(k) * num_pix + pix_id]
                                         : backgrounds[k];
                bg_accum += bg_val * pix.v_render_c[k];
            }
        }
        const float T_final = 1.0f - render_alphas[pix_id];
        pix.T = T_final;
        pix.tail_alpha_grad = T_final * (v_render_a - bg_accum);
        pix.bin_final = last_ids[pix_id];
    }

    template <uint32_t CDIM, bool kSharedOrigin, bool kEdgeScoring>
    __device__ __forceinline__ uint32_t contribute_pixel_geom(
        PixelBwdGeom<CDIM>& pix,
        const int32_t isect_idx,
        const float opac,
        const float max_gray_dist,
        const mat3& Mt,
        const vec3& gro,
        const vec3& o_minus_mu,
        const float* __restrict__ rgbs,
        const bool surface_depth,
        const bool value_only_geometry_grad,
        const bool do_dens,
        SplatGradGeom<CDIM>& grad) {
        constexpr uint32_t kDepthCh = 3u;
        if (isect_idx > pix.bin_final) {
            return 0u;
        }
        const vec3 grd = Mt * pix.ray_d;
        bool use_fast = (max_gray_dist >= 0.0f);
        if constexpr (!kSharedOrigin) {
            if (use_fast) {
                const float gro_max = fmaxf(fabsf(gro.x), fmaxf(fabsf(gro.y), fabsf(gro.z)));
                use_fast = (gro_max >= 1e-7f && gro_max <= 1e7f);
            }
        }
        vec3 grd_n(0.f);
        vec3 gcrod(0.f);
        vec3 c_unnorm(0.f);
        float inv_len = 0.f;
        float grayDist;
        if (use_fast) {
            if (!(glm::dot(grd, gro) < 0.0f)) {
                return 0u;
            }
            const float grd_sq = glm::dot(grd, grd);
            c_unnorm = glm::cross(grd, gro);
            const float c_sq = glm::dot(c_unnorm, c_unnorm);
            if (!(c_sq <= max_gray_dist * grd_sq)) {
                return 0u;
            }
            inv_len = rsqrtf(grd_sq);
            grayDist = c_sq * (inv_len * inv_len);
        } else {
            grd_n = safe_normalize(grd);
            if (!(glm::dot(grd_n, gro) < 0.0f)) {
                return 0u;
            }
            gcrod = glm::cross(grd_n, gro);
            grayDist = glm::dot(gcrod, gcrod);
        }
        if (!(grayDist >= 0.0f) || !isfinite(grayDist)) {
            return 0u;
        }
        const float vis = __expf(-0.5f * grayDist);
        const float raw_alpha = opac * vis;
        if (!(raw_alpha >= ALPHA_THRESHOLD) || !isfinite(raw_alpha)) {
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
        if (!pix.has_loss_grad) {
            return kPixelHit;
        }

        bool use_surface_val = false;
        bool use_surface_grad = false;
        float clamp_tc_scale = 0.0f;
        float clamp_inv_rd_sq = 0.0f;
        float grd_s = 1.0f;
        float grd_inv_ms = 0.0f;
        float b_sq_u = 0.0f;
        vec3 grd_u(0.f);
        vec3 gro_u(0.f);
        float t_star = 0.0f;
        float depth_val = rgbs[kDepthCh];
        if (surface_depth) {
            const float grd_m = fmaxf(fabsf(grd.x), fmaxf(fabsf(grd.y), fabsf(grd.z)));
            if (grd_m > 1e-10f && isfinite(grd_m)) {
                grd_s = safe_rescale_factor(grd_m);
                grd_inv_ms = 1.0f / (grd_m * grd_s);
                grd_u = (grd * grd_s) * grd_inv_ms;
                gro_u = (gro * grd_s) * grd_inv_ms;
                b_sq_u = glm::dot(grd_u, grd_u);
                const float raw_t = -glm::dot(grd_u, gro_u) / b_sq_u;
                const float rd_sq = glm::dot(pix.ray_d, pix.ray_d);
                const float t_c =
                    (rd_sq > 1e-20f) ? (-glm::dot(o_minus_mu, pix.ray_d) / rd_sq) : 0.0f;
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
                    depth_val = pix.sigma_px * t_star;
                }
            }
        }

#pragma unroll
        for (uint32_t k = 0; k < CDIM; ++k) {
            if (k == kDepthCh && use_surface_val)
                continue;
            grad.v_rgb[k] += fac * pix.v_render_c[k];
        }

        float v_alpha = pix.tail_alpha_grad * ra;
#pragma unroll
        for (uint32_t k = 0; k < CDIM; ++k) {
            if (value_only_geometry_grad && k >= 3u)
                continue;
            const float ck = (k == kDepthCh) ? depth_val : rgbs[k];
            v_alpha += (ck * pix.T - pix.buffer[k] * ra) * pix.v_render_c[k];
        }

        uint32_t result = kPixelHit | kPixelGrad;
        const bool vis_unclamped = (raw_alpha <= 0.999f);
        const float s_surf = use_surface_grad ? (fac * pix.v_render_c[kDepthCh] * pix.sigma_px) : 0.f;
        if (vis_unclamped || s_surf != 0.f) {
            result |= kPixelUnclamped | kPixelMt;
            vec3 v_gro(0.f);
            vec3 v_grd(0.f);
            if (vis_unclamped) {
                if (use_fast) {
                    grd_n = grd * inv_len;
                    gcrod = c_unnorm * inv_len;
                }
                const float v_vis = opac * v_alpha;
                const float v_gradDist = -0.5f * vis * v_vis;
                const vec3 v_gcrod = 2.0f * v_gradDist * gcrod;
                const vec3 v_grd_n = -glm::cross(v_gcrod, gro);
                v_gro = glm::cross(v_gcrod, grd_n);
                v_grd = use_fast ? safe_normalize_bw_fast(grd_n, inv_len, v_grd_n)
                                 : safe_normalize_bw(grd, v_grd_n);
                grad.v_opacity += vis * v_alpha;
            }
            if (s_surf != 0.f) {
                const float inv_b_u = ((-s_surf / b_sq_u) * grd_s) * grd_inv_ms;
                v_gro += inv_b_u * grd_u;
                v_grd += inv_b_u * (gro_u + (2.0f * t_star) * grd_u);
            }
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
        }
        if (clamp_tc_scale > 0.0f) {
            result |= kPixelUnclamped;
            const float s_clamp =
                clamp_tc_scale * fac * pix.v_render_c[kDepthCh] * pix.sigma_px * clamp_inv_rd_sq;
            grad.v_mean_extra += s_clamp * pix.ray_d;
        }

#pragma unroll
        for (uint32_t k = 0; k < CDIM; ++k) {
            const float ck = (k == kDepthCh) ? depth_val : rgbs[k];
            pix.buffer[k] += ck * fac;
        }
        return result;
    }

    template <uint32_t CDIM, typename scalar_t, bool kSharedOrigin, bool kPerfectPinhole, bool kEdgeScoring, bool kBatched, bool kMipFilter>
    __global__ void __launch_bounds__(kBwdDualThreads, CDIM == 4u ? 4 : 3)
        rasterize_to_pixels_from_world_3dgs_bwd_dual_geom_kernel(
            const uint32_t C,
            const uint32_t N,
            const uint32_t n_isects,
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
            const CameraModelType camera_model_type,
            const uint32_t block_y_offset,
            const float4* __restrict__ ray_d_band,
            const float4* __restrict__ ray_o_band,
            const float2* __restrict__ camera_rays_oct,
            const int32_t* __restrict__ tile_offsets,
            const int32_t* __restrict__ flatten_ids,
            const float* __restrict__ means2d,
            const int32_t* __restrict__ radii,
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
            float* __restrict__ edge_score_out,
            const TileRange tiles,
            const bool surface_depth,
            const bool value_only_geometry_grad) {
        static_assert(CDIM == 4u || CDIM == 8u);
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
        if (masks != nullptr && !masks[tile_id]) {
            return;
        }
        const int32_t range_start = tile_offsets[tile_id];
        const int32_t range_end = tile_offsets[tile_id + 1];
        if (range_end <= range_start) {
            return;
        }

        const bool do_dens = densification_error != nullptr && densification_error_map != nullptr;

        __shared__ GlobalShutterPose s_pose;
        __shared__ int32_t s_warp_max[kMaxBlockWarps];
        __shared__ uint32_t s_warp_bits[4][4];
        if constexpr (kSharedOrigin) {
            if (tr == 0u)
                init_global_shutter_pose(s_pose, viewmats0 + cid * 16u, Ks + cid * 9u);
            if (kPerfectPinhole || camera_rays_oct != nullptr)
                block.sync();
        }

        PixelBwdGeom<CDIM> pix0, pix1;
        init_pixel_bwd_geom<CDIM, kPerfectPinhole, kEdgeScoring>(
            pix0, i, j0, image_width, image_height, s_pose, viewmats0 + cid * 16u, camera_model_type,
            ray_d_band, band_y0, kSharedOrigin ? camera_rays_oct : nullptr,
            render_alphas, last_ids, v_render_colors, v_render_alphas, backgrounds, bg_images,
            do_dens, densification_weight != nullptr, densification_error_map, edge_weight_map);
        init_pixel_bwd_geom<CDIM, kPerfectPinhole, kEdgeScoring>(
            pix1, i, j1, image_width, image_height, s_pose, viewmats0 + cid * 16u, camera_model_type,
            ray_d_band, band_y0, kSharedOrigin ? camera_rays_oct : nullptr,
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
            (eff_range_end - range_start + static_cast<int32_t>(kBwdDualBatch) - 1) /
            static_cast<int32_t>(kBwdDualBatch);
        const uint32_t raw_stride = 16u + CDIM + (do_dens ? 2u : 0u) + (kEdgeScoring ? 1u : 0u);
        const uint32_t s_acc_stride = raw_stride | 1u;

        extern __shared__ float4 s[];
        float4* origin_opacity_batch = s;
        float4* xyz_maxdist_batch = &origin_opacity_batch[kBwdDualBatch];
        mat3* mt_batch = reinterpret_cast<mat3*>(&xyz_maxdist_batch[kBwdDualBatch]);
        float* rgbs_batch = reinterpret_cast<float*>(&mt_batch[kBwdDualBatch]);
        int32_t* id_batch = reinterpret_cast<int32_t*>(&rgbs_batch[kBwdDualBatch * CDIM]);
        uint32_t* s_flags = reinterpret_cast<uint32_t*>(&id_batch[kBwdDualBatch]);
        float* s_acc = reinterpret_cast<float*>(&s_flags[kBwdDualBatch]);

        s_flags[tr] = 0u;
        {
            float* const my_acc = &s_acc[tr * s_acc_stride];
            for (uint32_t f = 0u; f < s_acc_stride; ++f) {
                my_acc[f] = 0.0f;
            }
        }

        const float bx0_f = static_cast<float>(block_x0);
        const float by0_f = static_cast<float>(block_y0);

        for (uint32_t b = 0; b < num_batches; ++b) {
            const int32_t batch_end = eff_range_end - 1 - static_cast<int32_t>(kBwdDualBatch * b);
            const int32_t batch_size = min(static_cast<int32_t>(kBwdDualBatch), batch_end + 1 - range_start);
            const int32_t idx = batch_end - static_cast<int32_t>(tr);

            uint8_t qmask = 0u;
            if (idx >= range_start) {
                const int32_t g = flatten_ids[idx];
                qmask = compute_quad_mask_16x16(means2d, radii, g, bx0_f, by0_f);
                if (qmask != 0u) {
                    float opac = activated_opacity(opacities[g]);
                    if constexpr (kMipFilter) {
                        if (compensations != nullptr)
                            opac *= compensations[g];
                    }
                    if (isfinite(opac) && opac >= ALPHA_THRESHOLD) {
                        id_batch[tr] = g;
                        vec3 scale = activated_scale(scales[g]);
                        if constexpr (kMipFilter) {
                            if (dilations != nullptr)
                                scale = dilated_scale(scale, dilations[g]);
                        }
                        const mat3 Mt = inverse_scale_rotation(quat_to_rotmat(quats[g]), scale);
                        mt_batch[tr] = Mt;
                        const vec3 xyz = means[g];
                        vec3 origin = xyz;
                        if constexpr (kSharedOrigin)
                            origin = Mt * (cam_o - xyz);
                        origin_opacity_batch[tr] = make_float4(origin.x, origin.y, origin.z, opac);

                        const float min_s = fminf(scale.x, fminf(scale.y, scale.z));
                        const float max_s = fmaxf(scale.x, fmaxf(scale.y, scale.z));
                        bool safe_range = (min_s >= 1e-7f && max_s <= 1e7f);
                        if constexpr (kSharedOrigin) {
                            const float gro_max = fmaxf(fabsf(origin.x), fmaxf(fabsf(origin.y), fabsf(origin.z)));
                            safe_range = safe_range && (gro_max >= 1e-7f && gro_max <= 1e7f);
                        }
                        const float max_gray_dist = safe_range ? (2.0f * logf(opac * 255.0f) + 1e-3f) : -2.0f;
                        xyz_maxdist_batch[tr] = make_float4(xyz.x, xyz.y, xyz.z, max_gray_dist);
                        if constexpr (CDIM == 4u) {
                            const float4 c = load_float4(colors + static_cast<size_t>(g) * 4u);
                            rgbs_batch[tr * 4u + 0u] = c.x;
                            rgbs_batch[tr * 4u + 1u] = c.y;
                            rgbs_batch[tr * 4u + 2u] = c.z;
                            rgbs_batch[tr * 4u + 3u] = c.w;
                        } else {
#pragma unroll
                            for (uint32_t k = 0; k < CDIM; ++k) {
                                rgbs_batch[tr * CDIM + k] = colors[static_cast<size_t>(g) * CDIM + k];
                            }
                        }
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

            uint32_t t_begin = static_cast<uint32_t>(batch_size);
            if (warp_bin_final >= batch_end - (batch_size - 1)) {
                t_begin = (warp_bin_final >= batch_end)
                              ? 0u
                              : static_cast<uint32_t>(batch_end - warp_bin_final);
            }
            const uint32_t t_end = static_cast<uint32_t>(batch_size);

#pragma unroll
            for (uint32_t chunk = 0u; chunk < 4u; ++chunk) {
                const uint32_t chunk_base = chunk << 5;
                if (chunk_base >= t_end)
                    break;
                if (chunk_base + 32u <= t_begin)
                    continue;
                uint32_t mask = s_warp_bits[warp_id][chunk];
                if (t_begin > chunk_base) {
                    mask &= (0xffffffffu << (t_begin - chunk_base));
                }
                if (t_end < chunk_base + 32u) {
                    mask &= ((1u << (t_end - chunk_base)) - 1u);
                }
                while (mask != 0u) {
                    const uint32_t bit = static_cast<uint32_t>(__ffs(mask) - 1);
                    mask &= mask - 1u;
                    const uint32_t t = chunk_base + bit;
                    const int32_t isect_idx = batch_end - static_cast<int32_t>(t);
                    const float4 origin_opac = origin_opacity_batch[t];
                    const vec3 origin(origin_opac.x, origin_opac.y, origin_opac.z);
                    const float opac = origin_opac.w;
                    const float4 xyz_md = xyz_maxdist_batch[t];
                    const vec3 xyz(xyz_md.x, xyz_md.y, xyz_md.z);
                    const mat3 Mt = mt_batch[t];
                    const float* const rgbs = &rgbs_batch[t * CDIM];

                    SplatGradGeom<CDIM> grad;
                    uint32_t hit = 0u;
                    if constexpr (kSharedOrigin) {
                        const vec3 o_minus_mu = cam_o - xyz;
                        hit = contribute_pixel_geom<CDIM, true, kEdgeScoring>(
                            pix0, isect_idx, opac, xyz_md.w, Mt, origin, o_minus_mu,
                            rgbs, surface_depth, value_only_geometry_grad, do_dens, grad);
                        hit |= contribute_pixel_geom<CDIM, true, kEdgeScoring>(
                            pix1, isect_idx, opac, xyz_md.w, Mt, origin, o_minus_mu,
                            rgbs, surface_depth, value_only_geometry_grad, do_dens, grad);
                    } else {
                        const vec3 o_minus_mu0 = ray_o0 - xyz;
                        const vec3 o_minus_mu1 = ray_o1 - xyz;
                        hit = contribute_pixel_geom<CDIM, false, kEdgeScoring>(
                            pix0, isect_idx, opac, xyz_md.w, Mt, Mt * o_minus_mu0, o_minus_mu0,
                            rgbs, surface_depth, value_only_geometry_grad, do_dens, grad);
                        hit |= contribute_pixel_geom<CDIM, false, kEdgeScoring>(
                            pix1, isect_idx, opac, xyz_md.w, Mt, Mt * o_minus_mu1, o_minus_mu1,
                            rgbs, surface_depth, value_only_geometry_grad, do_dens, grad);
                    }

                    const unsigned valid_mask = __ballot_sync(0xffffffffu, hit != 0u);
                    if (valid_mask == 0u) {
                        continue;
                    }
                    const unsigned grad_mask = __ballot_sync(0xffffffffu, (hit & kPixelGrad) != 0u);
                    const unsigned geom_mask = __ballot_sync(0xffffffffu, (hit & kPixelUnclamped) != 0u);
                    const unsigned mt_mask = __ballot_sync(0xffffffffu, (hit & kPixelMt) != 0u);

                    float my_val = 0.0f;
                    bool do_write = false;
                    uint32_t warp_flags = 0u;

                    if (geom_mask != 0u) {
                        warp_flags |= kFlagUnclamped;
                        if (mt_mask != 0u)
                            warp_flags |= kFlagMt;
                        const float a[16] = {
                            grad.v_gro.x, grad.v_gro.y, grad.v_gro.z,
                            grad.v_Mt[0].x, grad.v_Mt[0].y, grad.v_Mt[0].z,
                            grad.v_Mt[1].x, grad.v_Mt[1].y, grad.v_Mt[1].z,
                            grad.v_Mt[2].x, grad.v_Mt[2].y, grad.v_Mt[2].z,
                            grad.v_opacity,
                            grad.v_mean_extra.x, grad.v_mean_extra.y, grad.v_mean_extra.z};
                        const float core_sum = warp_reduce_scatter_16(a, lane);
                        if (lane < 16u) {
                            my_val = core_sum;
                            do_write = true;
                        }
                    }

                    if (grad_mask != 0u) {
                        warp_flags |= kFlagGrad;
                        float color_sum = 0.0f;
                        if constexpr (CDIM == 4u) {
                            color_sum = warp_reduce_scatter_4(
                                grad.v_rgb[0], grad.v_rgb[1], grad.v_rgb[2], grad.v_rgb[3], lane);
                        } else {
                            color_sum = warp_reduce_scatter_8(grad.v_rgb, lane);
                        }
                        if (lane >= 16u && lane < 16u + CDIM) {
                            my_val = color_sum;
                            do_write = true;
                        }
                    }

                    if (do_dens || kEdgeScoring) {
                        constexpr uint32_t kStatsBase = 16u + CDIM;
                        float stats_sum = 0.0f;
                        uint32_t stats_count = 0u;
                        if (do_dens) {
                            warp_flags |= kFlagDens;
                            if constexpr (kEdgeScoring) {
                                warp_flags |= kFlagEdge;
                                stats_sum = warp_reduce_scatter_4(
                                    grad.dens_e, grad.dens_w, grad.edge_score, 0.0f, lane);
                                stats_count = 3u;
                            } else {
                                stats_sum = warp_reduce_scatter_2(grad.dens_e, grad.dens_w, lane);
                                stats_count = 2u;
                            }
                        } else if constexpr (kEdgeScoring) {
                            warp_flags |= kFlagEdge;
                            stats_sum = warp_reduce_1(grad.edge_score);
                            stats_count = 1u;
                        }
                        if (lane >= kStatsBase && lane < kStatsBase + stats_count) {
                            my_val = stats_sum;
                            do_write = true;
                        }
                    }

                    if (do_write && my_val != 0.0f) {
                        atomicAdd(&s_acc[t * s_acc_stride + lane], my_val);
                    }
                    if (lane == 0u && warp_flags != 0u) {
                        atomicOr(&s_flags[t], warp_flags);
                    }
                }
            }

            block.sync();

            if (tr < static_cast<uint32_t>(batch_size)) {
                const uint32_t flags = s_flags[tr];
                if (flags != 0u) {
                    const int32_t g = id_batch[tr];
                    float* const acc = &s_acc[tr * s_acc_stride];

                    if (flags & kFlagGrad) {
                        float* const v_rgb_ptr = v_colors + static_cast<size_t>(g) * CDIM;
#pragma unroll
                        for (uint32_t k = 0; k < CDIM; ++k) {
                            const float vk = acc[16u + k];
                            acc[16u + k] = 0.0f;
                            if (vk != 0.0f) {
                                gpuAtomicAdd(v_rgb_ptr + k, vk);
                            }
                        }
                    }

                    if (flags & kFlagUnclamped) {
                        const vec3 v_gro(acc[0], acc[1], acc[2]);
                        mat3 v_Mt(
                            vec3(acc[3], acc[4], acc[5]),
                            vec3(acc[6], acc[7], acc[8]),
                            vec3(acc[9], acc[10], acc[11]));
                        float v_opacity = acc[12];
                        const vec3 v_mean_extra(acc[13], acc[14], acc[15]);
#pragma unroll
                        for (uint32_t f = 0u; f < 16u; ++f) {
                            acc[f] = 0.0f;
                        }

                        const mat3 Mt = mt_batch[tr];
                        const vec3 v_mean = -(glm::transpose(Mt) * v_gro) + v_mean_extra;
                        if ((v_mean.x != 0.0f || v_mean.y != 0.0f || v_mean.z != 0.0f) && all_finite(v_mean)) {
                            atomic_add_vec3(v_means + g, v_mean);
                        }

                        if (flags & kFlagMt) {
                            vec3 v_scale_raw = -(Mt[0] * v_Mt[0] + Mt[1] * v_Mt[1] + Mt[2] * v_Mt[2]);
                            if constexpr (kSharedOrigin) {
                                const float4 orig_opac = origin_opacity_batch[tr];
                                const vec3 gro(orig_opac.x, orig_opac.y, orig_opac.z);
                                v_scale_raw -= v_gro * gro;
                            }
                            if (!isfinite(v_scale_raw.x))
                                v_scale_raw.x = 0.0f;
                            if (!isfinite(v_scale_raw.y))
                                v_scale_raw.y = 0.0f;
                            if (!isfinite(v_scale_raw.z))
                                v_scale_raw.z = 0.0f;

                            const vec3 scale_act = activated_scale(scales[g]);
                            vec3 eff_scale = scale_act;
                            if constexpr (kMipFilter) {
                                if (dilations != nullptr) {
                                    eff_scale = dilated_scale(scale_act, dilations[g]);
                                    v_scale_raw *= log_scale_chain(scale_act, eff_scale, true);
                                }
                            }
                            if (v_scale_raw.x != 0.0f || v_scale_raw.y != 0.0f || v_scale_raw.z != 0.0f) {
                                atomic_add_vec3(v_scales + g, v_scale_raw);
                            }

                            if constexpr (kSharedOrigin) {
                                const float4 xyz_md = xyz_maxdist_batch[tr];
                                v_Mt += glm::outerProduct(v_gro, cam_o - vec3(xyz_md.x, xyz_md.y, xyz_md.z));
                            }
                            vec4 v_quat(0.f, 0.f, 0.f, 0.f);
                            quat_log_scale_to_preci_half_vjp_quat_only(
                                quats[g], eff_scale, glm::transpose(v_Mt), v_quat);
                            if (v_quat.x != 0.0f || v_quat.y != 0.0f || v_quat.z != 0.0f || v_quat.w != 0.0f) {
                                atomic_add_vec4(v_quats + g, v_quat);
                            }
                        }

                        if (v_opacity != 0.0f) {
                            if constexpr (kMipFilter) {
                                if (compensations != nullptr)
                                    v_opacity *= compensations[g];
                            }
                            gpuAtomicAdd(v_opacities + g,
                                         v_opacity * lfs::core::sigmoid_derivative_from_logit(opacities[g]));
                        }
                    }

                    if (flags & kFlagDens) {
                        const float de = acc[16u + CDIM];
                        const float dw = acc[16u + CDIM + 1u];
                        acc[16u + CDIM] = 0.0f;
                        acc[16u + CDIM + 1u] = 0.0f;
                        if (densification_weight != nullptr && dw != 0.0f) {
                            gpuAtomicAdd(densification_weight + g, dw);
                        }
                        if (de != 0.0f) {
                            gpuAtomicAdd(densification_error + g, de);
                        }
                    }

                    if constexpr (kEdgeScoring) {
                        if (flags & kFlagEdge) {
                            const uint32_t edge_slot = 16u + CDIM + (do_dens ? 2u : 0u);
                            const float es = acc[edge_slot];
                            acc[edge_slot] = 0.0f;
                            if (es != 0.0f) {
                                gpuAtomicAdd(edge_score_out + g, es);
                            }
                        }
                    }

                    s_flags[tr] = 0u;
                }
            }
        }
    }

    // General backward kernel for CDIM = 1, 4, 8 and small tiles.
    // Uses linear v_Mt warp hoisting (32x fewer quat/scale VJPs), 0-MUFU early reject,
    // and conservative CTA / row-pair AABB culling.
    template <uint32_t CDIM, typename scalar_t, bool kPerfectPinhole, bool kEdgeScoring, bool kBatched>
    __global__ void rasterize_to_pixels_from_world_3dgs_bwd_kernel(
        const uint32_t C,
        const uint32_t N,
        const uint32_t n_isects,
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
        const float* __restrict__ means2d,        // [C, N, 2] optional AABB cull
        const int32_t* __restrict__ radii,        // [C, N, 2] optional AABB cull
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

        if (masks != nullptr && !masks[tile_id]) {
            return;
        }

        const int32_t range_start = tile_offsets[tile_id];
        const int32_t range_end = tile_offsets[tile_id + 1];
        if (range_end <= range_start) {
            return;
        }

        __shared__ GlobalShutterPose s_pose;
        __shared__ int32_t s_warp_max[kMaxBlockWarps];
        const uint32_t tr = block.thread_rank();
        const bool shared_origin = kPerfectPinhole || ray_o_band == nullptr;
        if (shared_origin) {
            if (tr == 0u)
                init_global_shutter_pose(s_pose, viewmats0 + cid * 16u, Ks + cid * 9u);
            block.sync();
        }

        const int64_t pix_id =
            min(static_cast<int64_t>(i) * image_width + j, static_cast<int64_t>(num_pix) - 1);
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
        const bool need_dens = do_dens && (densification_weight != nullptr || pixel_error != 0.f);
        const bool need_edge = kEdgeScoring && edge_weight > 0.f;
        active = active && (has_loss_grad || need_dens || need_edge);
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
            (eff_range_end - range_start + static_cast<int32_t>(block_size) - 1) /
            static_cast<int32_t>(block_size);

        extern __shared__ float4 s[];
        float4* xyz_opacity_batch = s;
        mat3* mt_batch = reinterpret_cast<mat3*>(&xyz_opacity_batch[block_size]);
        float* rgbs_batch = reinterpret_cast<float*>(&mt_batch[block_size]);
        float* max_gray_dist_batch = reinterpret_cast<float*>(&rgbs_batch[block_size * CDIM]);
        int32_t* id_batch = reinterpret_cast<int32_t*>(&max_gray_dist_batch[block_size]);
        float* edge_score_batch = nullptr;
        uint8_t* rowpair_mask_batch = nullptr;
        if constexpr (kEdgeScoring) {
            edge_score_batch = reinterpret_cast<float*>(&id_batch[block_size]);
            rowpair_mask_batch = reinterpret_cast<uint8_t*>(&edge_score_batch[block_size]);
        } else {
            rowpair_mask_batch = reinterpret_cast<uint8_t*>(&id_batch[block_size]);
        }

        const float T_final = 1.0f - render_alphas[pix_id];
        float T = T_final;
        float buffer[CDIM] = {0.f};

        float bg_accum = 0.f;
        if (bg_images != nullptr || backgrounds != nullptr) {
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
        const float tail_alpha_grad = T_final * (v_render_a - bg_accum);

        const float bx0_f = static_cast<float>(block_x0);
        const float by0_f = static_cast<float>(block_y0);
        const float block_tile_f = static_cast<float>(block_tile_size);
        const uint8_t warp_row_bit = (block_tile_size == 16u)
                                         ? static_cast<uint8_t>(1u << (tr >> 5))
                                         : 0xffu;

        for (uint32_t b = 0; b < num_batches; ++b) {
            block.sync();

            const int32_t batch_end = eff_range_end - 1 - static_cast<int32_t>(block_size * b);
            const int32_t batch_size = min(static_cast<int32_t>(block_size), batch_end + 1 - range_start);
            const int32_t idx = batch_end - static_cast<int32_t>(tr);
            if constexpr (kEdgeScoring) {
                edge_score_batch[tr] = 0.f;
            }
            uint8_t rmask = 0u;
            if (idx >= range_start) {
                const int32_t g = flatten_ids[idx];
                rmask = compute_rowpair_mask_16x16(means2d, radii, g, bx0_f, by0_f, block_tile_f);
                if (rmask != 0u) {
                    float opac = activated_opacity(opacities[g]);
                    if (compensations != nullptr)
                        opac *= compensations[g];
                    if (isfinite(opac) && opac >= ALPHA_THRESHOLD) {
                        id_batch[tr] = g;
                        const vec3 xyz = means[g];
                        xyz_opacity_batch[tr] = make_float4(xyz.x, xyz.y, xyz.z, opac);
                        vec3 scale = activated_scale(scales[g]);
                        if (dilations != nullptr)
                            scale = dilated_scale(scale, dilations[g]);
                        mt_batch[tr] = inverse_scale_rotation(quat_to_rotmat(quats[g]), scale);
                        const float min_s = fminf(scale.x, fminf(scale.y, scale.z));
                        const float max_s = fmaxf(scale.x, fmaxf(scale.y, scale.z));
                        const bool safe_range = (min_s >= 1e-7f && max_s <= 1e7f);
                        max_gray_dist_batch[tr] =
                            safe_range ? (2.0f * logf(opac * 255.0f) + 1e-3f) : -2.0f;
#pragma unroll
                        for (uint32_t k = 0; k < CDIM; ++k) {
                            rgbs_batch[tr * CDIM + k] = colors[static_cast<size_t>(g) * CDIM + k];
                        }
                    } else {
                        rmask = 0u;
                    }
                }
            }
            rowpair_mask_batch[tr] = rmask;
            block.sync();

            uint32_t t_begin = static_cast<uint32_t>(batch_size);
            if (warp_bin_final >= batch_end - (batch_size - 1)) {
                t_begin = (warp_bin_final >= batch_end)
                              ? 0u
                              : static_cast<uint32_t>(batch_end - warp_bin_final);
            }
            for (uint32_t t = t_begin; t < static_cast<uint32_t>(batch_size); ++t) {
                if ((rowpair_mask_batch[t] & warp_row_bit) == 0u) {
                    continue;
                }
                bool valid = batch_end - static_cast<int32_t>(t) <= bin_final;
                float alpha = 0.f;
                float opac = 0.f;
                float vis = 0.f;
                float inv_len = 0.f;
                bool use_fast = false;
                vec3 xyz(0.f), o_minus_mu(0.f), gro(0.f), grd(0.f), grd_n(0.f), gcrod(0.f), c_unnorm(0.f);
                mat3 Mt;
                if (valid) {
                    const float4 xyz_opac = xyz_opacity_batch[t];
                    opac = xyz_opac.w;
                    xyz = vec3(xyz_opac.x, xyz_opac.y, xyz_opac.z);
                    Mt = mt_batch[t];
                    o_minus_mu = ray_o - xyz;
                    gro = Mt * o_minus_mu;
                    grd = Mt * ray_d;
                    const float max_gray_dist = max_gray_dist_batch[t];
                    use_fast = (max_gray_dist >= 0.0f);
                    if (use_fast) {
                        const float gro_max = fmaxf(fabsf(gro.x), fmaxf(fabsf(gro.y), fabsf(gro.z)));
                        use_fast = (gro_max >= 1e-7f && gro_max <= 1e7f);
                    }
                    float grayDist = -1.f;
                    if (use_fast) {
                        if (!(glm::dot(grd, gro) < 0.0f)) {
                            valid = false;
                        } else {
                            const float grd_sq = glm::dot(grd, grd);
                            c_unnorm = glm::cross(grd, gro);
                            const float c_sq = glm::dot(c_unnorm, c_unnorm);
                            if (!(c_sq <= max_gray_dist * grd_sq)) {
                                valid = false;
                            } else {
                                inv_len = rsqrtf(grd_sq);
                                grayDist = c_sq * (inv_len * inv_len);
                            }
                        }
                    } else {
                        grd_n = safe_normalize(grd);
                        if (!(glm::dot(grd_n, gro) < 0.0f)) {
                            valid = false;
                        } else {
                            gcrod = glm::cross(grd_n, gro);
                            grayDist = glm::dot(gcrod, gcrod);
                        }
                    }
                    if (valid) {
                        if (!(grayDist >= 0.0f) || !isfinite(grayDist)) {
                            valid = false;
                        } else {
                            vis = __expf(-0.5f * grayDist);
                            const float raw_alpha = opac * vis;
                            if (!(raw_alpha >= ALPHA_THRESHOLD) || !isfinite(raw_alpha)) {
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
                vec3 v_mean_local(0.f);
                mat3 v_Mt_local(0.f);
                float v_opacity_local = 0.f;
                float densification_weight_local = 0.f;
                float densification_error_weighted_local = 0.f;
                float edge_score_local = 0.f;
                bool did_mt = false;
                bool did_geom = false;
                bool did_opac = false;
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
                    if (has_loss_grad) {
                        bool use_surface_val = false;
                        bool use_surface_grad = false;
                        float clamp_tc_scale = 0.0f;
                        float clamp_inv_rd_sq = 0.0f;
                        float grd_s = 1.0f;
                        float grd_inv_ms = 0.0f;
                        float b_sq_u = 0.0f;
                        vec3 grd_u(0.f);
                        vec3 gro_u(0.f);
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
                        float v_alpha = tail_alpha_grad * ra;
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

                        const bool vis_unclamped = (opac * vis <= 0.999f);
                        const float s_surf =
                            (CDIM != 3u && use_surface_grad) ? (fac * v_render_c[kDepthCh] * sigma_px) : 0.f;
                        if (vis_unclamped || s_surf != 0.f) {
                            did_mt = true;
                            did_geom = true;
                            vec3 v_gro(0.f);
                            vec3 v_grd(0.f);
                            if (vis_unclamped) {
                                did_opac = true;
                                if (use_fast) {
                                    grd_n = grd * inv_len;
                                    gcrod = c_unnorm * inv_len;
                                }
                                const float v_vis = opac * v_alpha;
                                const float v_gradDist = -0.5f * vis * v_vis;
                                const vec3 v_gcrod = 2.0f * v_gradDist * gcrod;
                                const vec3 v_grd_n = -glm::cross(v_gcrod, gro);
                                v_gro = glm::cross(v_gcrod, grd_n);
                                v_grd = use_fast ? safe_normalize_bw_fast(grd_n, inv_len, v_grd_n)
                                                 : safe_normalize_bw(grd, v_grd_n);
                                v_opacity_local = vis * v_alpha;
                            }
                            if constexpr (CDIM != 3u) {
                                if (s_surf != 0.f) {
                                    const float inv_b_u = ((-s_surf / b_sq_u) * grd_s) * grd_inv_ms;
                                    v_gro += inv_b_u * grd_u;
                                    v_grd += inv_b_u * (gro_u + (2.0f * t_star) * grd_u);
                                }
                            }
                            if (all_finite(v_gro)) {
                                const vec3 v_o_minus_mu = glm::transpose(Mt) * v_gro;
                                if (all_finite(v_o_minus_mu)) {
                                    v_mean_local += -v_o_minus_mu;
                                }
                            }
                            if (all_finite(v_grd) && all_finite(v_gro)) {
                                const mat3 v_Mt = glm::outerProduct(v_grd, ray_d) +
                                                  glm::outerProduct(v_gro, o_minus_mu);
                                if (all_finite(v_Mt[0]) && all_finite(v_Mt[1]) && all_finite(v_Mt[2])) {
                                    v_Mt_local = v_Mt;
                                }
                            }
                        }

                        if constexpr (CDIM != 3u) {
                            if (clamp_tc_scale > 0.0f) {
                                did_geom = true;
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
                const unsigned geom_mask = __ballot_sync(0xffffffffu, did_geom);
                const unsigned mt_mask = __ballot_sync(0xffffffffu, did_mt);
                const unsigned opac_mask = __ballot_sync(0xffffffffu, did_opac);
                if (grad_mask != 0u) {
                    warpSum<CDIM>(v_rgb_local, warp);
                    if (geom_mask != 0u) {
                        warpSum(v_mean_local, warp);
                    }
                    if (mt_mask != 0u) {
                        warpSum(v_Mt_local, warp);
                    }
                    if (opac_mask != 0u) {
                        warpSum(v_opacity_local, warp);
                    }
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
                            if (v_rgb_local[k] != 0.f) {
                                gpuAtomicAdd(v_rgb_ptr + k, v_rgb_local[k]);
                            }
                        }
                        if (geom_mask != 0u && all_finite(v_mean_local)) {
                            atomic_add_vec3(v_means + g, v_mean_local);
                        }
                        if (mt_mask != 0u) {
                            const mat3 Mt_w = mt_batch[t];
                            // v_Mt_local includes both outer(v_grd, ray_d) and outer(v_gro, o_minus_mu),
                            // so -(sum_c Mt[c] * v_Mt[c]) == sum_p -(v_grd * grd + v_gro * gro).
                            vec3 v_scale_w = -(Mt_w[0] * v_Mt_local[0] +
                                               Mt_w[1] * v_Mt_local[1] +
                                               Mt_w[2] * v_Mt_local[2]);
                            if (!isfinite(v_scale_w.x))
                                v_scale_w.x = 0.0f;
                            if (!isfinite(v_scale_w.y))
                                v_scale_w.y = 0.0f;
                            if (!isfinite(v_scale_w.z))
                                v_scale_w.z = 0.0f;

                            const vec3 scale_act = activated_scale(scales[g]);
                            const vec3 eff_scale =
                                dilations != nullptr ? dilated_scale(scale_act, dilations[g]) : scale_act;
                            atomic_add_vec3(
                                v_scales + g,
                                v_scale_w * log_scale_chain(scale_act, eff_scale, dilations != nullptr));

                            vec4 v_quat_w(0.f, 0.f, 0.f, 0.f);
                            quat_log_scale_to_preci_half_vjp_quat_only(
                                quats[g], eff_scale, glm::transpose(v_Mt_local), v_quat_w);
                            atomic_add_vec4(v_quats + g, v_quat_w);
                        }
                        if (opac_mask != 0u) {
                            if (compensations != nullptr)
                                v_opacity_local *= compensations[g];
                            const float derivative = lfs::core::sigmoid_derivative_from_logit(opacities[g]);
                            gpuAtomicAdd(v_opacities + g, v_opacity_local * derivative);
                        }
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
    static void launch_rasterize_bwd(Workspace& saved, const RasterView& view, const RasterGradients& grads, cudaStream_t stream) {
        const RasterGrid grid(view);
        if (view.n_isects == 0) {
            // Skip kernel launch if no intersections
            return;
        }

        const bool global_shutter = view.global_shutter();
        const bool perfect_pinhole = view.perfect_pinhole();
        const bool edge_scoring = grads.edge_weight_map != nullptr && grads.edge_score_out != nullptr;
        const bool do_dens = grads.densification_error != nullptr && grads.densification_error_map != nullptr;
        const bool mip_filter = (view.dilations != nullptr || view.compensations != nullptr);

        auto launch_args = [&](auto kernel, const RowBand& band, const dim3 threads, const size_t shmem_size) {
            set_kernel_max_dynamic_smem(
                kernel, static_cast<int>(shmem_size), "gsplat backward");
            const uint32_t block_rows =
                (band.y_end - band.y_begin + grid.block_tile_size - 1u) / grid.block_tile_size;
            const dim3 blocks(view.C, block_rows, grid.block_width);
            kernel<<<blocks, threads, shmem_size, stream>>>(
                view.C,
                view.N,
                view.n_isects,
                reinterpret_cast<const vec3*>(view.means),
                reinterpret_cast<const vec4*>(view.quats),
                reinterpret_cast<const vec3*>(view.scales),
                view.colors,
                view.opacities,
                view.backgrounds,
                view.bg_images,
                view.masks,
                view.compensations,
                view.dilations,
                view.image_width,
                view.image_height,
                view.tile_size,
                grid.tile_width,
                grid.tile_height,
                view.viewmats0,
                view.Ks,
                view.camera_model,
                band.y_begin / grid.block_tile_size,
                band.ray_d,
                band.ray_o,
                band.rays_oct,
                view.tile_offsets,
                view.flatten_ids,
                view.means2d,
                view.radii,
                grads.render_alphas,
                grads.last_ids,
                grads.v_render_colors,
                grads.v_render_alphas,
                reinterpret_cast<vec3*>(grads.v_means),
                reinterpret_cast<vec4*>(grads.v_quats),
                reinterpret_cast<vec3*>(grads.v_scales),
                grads.v_colors,
                grads.v_opacities,
                grads.densification_weight,
                grads.densification_error,
                grads.densification_error_map,
                grads.edge_weight_map,
                grads.edge_score_out, view.tiles, view.surface_depth, grads.value_only_geometry_grad);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.rasterize_to_pixels_bwd");
        };

        auto dispatch_dual = [&]<bool kEdgeScoring, bool kBatched, bool kMipFilter>(const RowBand& band) {
            const dim3 threads(kBwdDualThreads, 1, 1);
            const uint32_t s_acc_stride = do_dens ? 19u : 17u;
            const size_t shmem_size =
                size_t{kBwdDualBatch} *
                (2u * sizeof(float4) + sizeof(mat3) + sizeof(int32_t) + sizeof(uint32_t) +
                 size_t{s_acc_stride} * sizeof(float));
            if (global_shutter && perfect_pinhole) {
                launch_args(
                    rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel<float, true, true, kEdgeScoring, kBatched, kMipFilter>,
                    band, threads, shmem_size);
            } else if (global_shutter) {
                launch_args(
                    rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel<float, true, false, kEdgeScoring, kBatched, kMipFilter>,
                    band, threads, shmem_size);
            } else {
                launch_args(
                    rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel<float, false, false, kEdgeScoring, kBatched, kMipFilter>,
                    band, threads, shmem_size);
            }
        };

        auto dispatch_dual_geom = [&]<bool kEdgeScoring, bool kBatched, bool kMipFilter>(const RowBand& band) {
            if constexpr (CDIM == 4 || CDIM == 8) {
                const dim3 threads(kBwdDualThreads, 1, 1);
                const uint32_t raw_stride = 16u + CDIM + (do_dens ? 2u : 0u) + (kEdgeScoring ? 1u : 0u);
                const uint32_t s_acc_stride = raw_stride | 1u;
                const size_t shmem_size =
                    size_t{kBwdDualBatch} *
                    (2u * sizeof(float4) + sizeof(mat3) + sizeof(int32_t) + sizeof(uint32_t) +
                     (size_t{CDIM} + size_t{s_acc_stride}) * sizeof(float));
                if (global_shutter && perfect_pinhole) {
                    launch_args(
                        rasterize_to_pixels_from_world_3dgs_bwd_dual_geom_kernel<CDIM, float, true, true, kEdgeScoring, kBatched, kMipFilter>,
                        band, threads, shmem_size);
                } else if (global_shutter) {
                    launch_args(
                        rasterize_to_pixels_from_world_3dgs_bwd_dual_geom_kernel<CDIM, float, true, false, kEdgeScoring, kBatched, kMipFilter>,
                        band, threads, shmem_size);
                } else {
                    launch_args(
                        rasterize_to_pixels_from_world_3dgs_bwd_dual_geom_kernel<CDIM, float, false, false, kEdgeScoring, kBatched, kMipFilter>,
                        band, threads, shmem_size);
                }
            }
        };

        auto dispatch = [&]<bool kEdgeScoring, bool kBatched>(const RowBand& band) {
            if constexpr (CDIM == 3) {
                if (grid.block_tile_size == 16u) {
                    if (mip_filter)
                        dispatch_dual.template operator()<kEdgeScoring, kBatched, true>(band);
                    else
                        dispatch_dual.template operator()<kEdgeScoring, kBatched, false>(band);
                    return;
                }
            } else if constexpr (CDIM == 4 || CDIM == 8) {
                if (grid.block_tile_size == 16u) {
                    if (mip_filter)
                        dispatch_dual_geom.template operator()<kEdgeScoring, kBatched, true>(band);
                    else
                        dispatch_dual_geom.template operator()<kEdgeScoring, kBatched, false>(band);
                    return;
                }
            }

            const dim3 threads(grid.block_tile_size, grid.block_tile_size, 1);
            const size_t block_pixels = size_t{grid.block_tile_size} * grid.block_tile_size;
            size_t shmem_size =
                block_pixels *
                (sizeof(float4) + sizeof(mat3) + sizeof(float) * (CDIM + 1u) +
                 sizeof(int32_t) + sizeof(uint8_t));
            if constexpr (kEdgeScoring) {
                shmem_size += block_pixels * sizeof(float);
            }
            if constexpr (CDIM == 3) {
                constexpr size_t kOccCapBytes = 49152;
                if (shmem_size < kOccCapBytes) {
                    shmem_size = kOccCapBytes;
                }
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
            if (view.tiles.end == UINT32_MAX)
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

        const bool supports_inline_pinhole =
            perfect_pinhole &&
            (CDIM == 3 || ((CDIM == 4 || CDIM == 8) && grid.block_tile_size == 16u));
        if (global_shutter && (supports_inline_pinhole || view.camera_rays_oct != nullptr)) {
            backward_rows({0u, view.image_height, nullptr, nullptr, view.camera_rays_oct});
            return;
        }

        for_each_ray_band(saved, view, grid, stream, backward_rows);
    }

    void launch_rasterize_bwd(Workspace& saved, const RasterView& view, const uint32_t channels, const RasterGradients& grads,
                              cudaStream_t stream) {
        dispatch_channels(channels, [&]<uint32_t CDIM>() { launch_rasterize_bwd<CDIM>(saved, view, grads, stream); });
    }

} // namespace gsplat_lfs
