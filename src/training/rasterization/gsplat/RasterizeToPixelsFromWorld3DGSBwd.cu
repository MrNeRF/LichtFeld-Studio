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

    struct PixelBwd {
        bool active;
        int64_t pix_id;
        int32_t bin_final;
        vec3 ray_o;
        vec3 ray_d;
        float T;
        float T_final;
        float buffer[3];
        float v_render_c[3];
        float v_render_a;
        float bg_accum;
        float pixel_error;
    };

    template <bool kPerfectPinhole>
    __device__ __forceinline__ void init_pixel_bwd(
        PixelBwd& pix,
        const uint32_t i,
        const uint32_t j,
        const uint32_t image_width,
        const uint32_t image_height,
        const CameraModelType camera_model_type,
        const ShutterType rs_type,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        const uint32_t cid,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        const float* render_alphas,
        const int32_t* last_ids,
        const float* v_render_colors,
        const float* v_render_alphas,
        const float* backgrounds,
        const float* bg_images,
        const bool have_bg,
        const bool do_dens,
        const float* densification_error_map) {
        const float px = (float)j + 0.5f;
        const float py = (float)i + 0.5f;
        const int64_t num_pix = static_cast<int64_t>(image_width) * image_height;
        pix.pix_id = min(static_cast<int64_t>(i) * image_width + j, num_pix - 1);
        const WorldRay ray = from_world_pixel_ray<kPerfectPinhole>(
            camera_model_type, rs_type, image_width, image_height, px, py,
            viewmats0, viewmats1, Ks, cid,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs);
        pix.ray_d = ray.ray_dir;
        pix.ray_o = ray.ray_org;
        pix.active = (i < image_height && j < image_width) && ray.valid_flag;
        pix.T_final = 1.0f - render_alphas[pix.pix_id];
        pix.T = pix.T_final;
#pragma unroll
        for (uint32_t k = 0; k < 3; ++k) {
            pix.buffer[k] = 0.f;
            pix.v_render_c[k] = v_render_colors[chw_pix(k, pix.pix_id, image_height, image_width)];
        }
        pix.bin_final = pix.active ? last_ids[pix.pix_id] : 0;
        pix.v_render_a = v_render_alphas[pix.pix_id];
        pix.bg_accum = 0.f;
        if (have_bg) {
#pragma unroll
            for (uint32_t k = 0; k < 3; ++k) {
                float bg_val;
                if (bg_images != nullptr) {
                    bg_val = bg_images[static_cast<int64_t>(k) * num_pix + pix.pix_id];
                } else {
                    bg_val = backgrounds[k];
                }
                pix.bg_accum += bg_val * pix.v_render_c[k];
            }
        }
        pix.pixel_error = do_dens ? densification_error_map[pix.pix_id] : 0.f;
    }

    template <bool kEdgeScoring>
    __device__ __forceinline__ bool contribute_pixel(
        PixelBwd& pix,
        const int32_t isect_idx,
        const float opac,
        const mat3 Mt,
        const vec3 gro,
        const vec3 o_minus_mu,
        const vec3 scale_act,
        const vec4 quat,
        const float rgb0,
        const float rgb1,
        const float rgb2,
        const bool have_bg,
        const bool do_dens,
        float v_rgb[3],
        vec3& v_mean,
        vec3& v_scale,
        vec4& v_quat,
        float& v_opacity,
        float& dens_w,
        float& dens_e,
        const float* edge_weight_map,
        float& edge_score,
        mat3& R,
        bool& have_R) {
        bool valid = pix.active;
        if (isect_idx > pix.bin_final) {
            valid = false;
        }
        if (!valid) {
            return false;
        }
        const vec3 grd = Mt * pix.ray_d;
        const vec3 grd_n = safe_normalize(grd);
        if (!(glm::dot(grd_n, gro) < 0.0f)) {
            return false;
        }
        const vec3 gcrod = glm::cross(grd_n, gro);
        const float grayDist = glm::dot(gcrod, gcrod);
        if (!(grayDist >= 0.0f) || !isfinite(grayDist)) {
            return false;
        }
        const float power = -0.5f * grayDist;
        const float vis = __expf(power);
        const float raw_alpha = opac * vis;
        if (!(raw_alpha >= 1.f / 255.f) || !isfinite(raw_alpha)) {
            return false;
        }
        const float alpha = fminf(0.999f, raw_alpha);

        const float ra = 1.0f / (1.0f - alpha);
        pix.T *= ra;
        const float fac = alpha * pix.T;
        if constexpr (kEdgeScoring) {
            const float edge_weight = edge_weight_map[pix.pix_id];
            const float edge_contribution = fac * edge_weight;
            if (edge_weight > 0.0f && isfinite(edge_contribution)) {
                edge_score += edge_contribution;
            }
        }
        v_rgb[0] += fac * pix.v_render_c[0];
        v_rgb[1] += fac * pix.v_render_c[1];
        v_rgb[2] += fac * pix.v_render_c[2];
        if (do_dens) {
            dens_w += fac;
            dens_e += fac * pix.pixel_error;
        }
        float v_alpha = (rgb0 * pix.T - pix.buffer[0] * ra) * pix.v_render_c[0] +
                        (rgb1 * pix.T - pix.buffer[1] * ra) * pix.v_render_c[1] +
                        (rgb2 * pix.T - pix.buffer[2] * ra) * pix.v_render_c[2];
        v_alpha += pix.T_final * ra * pix.v_render_a;
        if (have_bg) {
            v_alpha += -pix.T_final * ra * pix.bg_accum;
        }

        if (opac * vis <= 0.999f) {
            const float v_vis = opac * v_alpha;
            const float v_gradDist = -0.5f * vis * v_vis;
            const vec3 v_gcrod = 2.0f * v_gradDist * gcrod;
            const vec3 v_grd_n = -glm::cross(v_gcrod, gro);
            const vec3 v_gro = glm::cross(v_gcrod, grd_n);
            const vec3 v_grd = safe_normalize_bw(grd, v_grd_n);
            const mat3 v_Mt = glm::outerProduct(v_grd, pix.ray_d) +
                              glm::outerProduct(v_gro, o_minus_mu);
            const vec3 v_o_minus_mu = glm::transpose(Mt) * v_gro;
            v_mean += -v_o_minus_mu;
            if (!have_R) {
                R = quat_to_rotmat(quat);
                have_R = true;
            }
            quat_log_scale_to_preci_half_vjp(
                quat, scale_act, R, glm::transpose(v_Mt), v_gro, gro, v_grd, grd, v_quat, v_scale);
            v_opacity += vis * v_alpha;
        }

        pix.buffer[0] += rgb0 * fac;
        pix.buffer[1] += rgb1 * fac;
        pix.buffer[2] += rgb2 * fac;
        return true;
    }

    template <bool kSharedOrigin, bool kEdgeScoring>
    __device__ __forceinline__ void contribute_pixel_pair(
        PixelBwd& pix0,
        PixelBwd& pix1,
        const int32_t isect_idx,
        const vec4 xyz_opac,
        const mat3 Mt,
        const vec3 scale_act,
        const vec4 quat,
        const float rgb0,
        const float rgb1,
        const float rgb2,
        const bool have_bg,
        const bool do_dens,
        float v_rgb[3],
        vec3& v_mean,
        vec3& v_scale,
        vec4& v_quat,
        float& v_opacity,
        float& dens_w,
        float& dens_e,
        const float* edge_weight_map,
        float& edge_score,
        bool& hit0,
        bool& hit1) {
        const float opac = xyz_opac[3];
        const vec3 xyz = {xyz_opac[0], xyz_opac[1], xyz_opac[2]};
        vec3 o_minus_mu0, o_minus_mu1, gro0, gro1;
        if constexpr (kSharedOrigin) {
            const vec3 ray_o = pix0.active ? pix0.ray_o : pix1.ray_o;
            o_minus_mu0 = ray_o - xyz;
            gro0 = Mt * o_minus_mu0;
            o_minus_mu1 = o_minus_mu0;
            gro1 = gro0;
        } else {
            o_minus_mu0 = pix0.ray_o - xyz;
            gro0 = Mt * o_minus_mu0;
            o_minus_mu1 = pix1.ray_o - xyz;
            gro1 = Mt * o_minus_mu1;
        }
        mat3 R;
        bool have_R = false;
        hit0 = contribute_pixel<kEdgeScoring>(
            pix0, isect_idx, opac, Mt, gro0, o_minus_mu0, scale_act, quat,
            rgb0, rgb1, rgb2, have_bg, do_dens, v_rgb, v_mean, v_scale, v_quat,
            v_opacity, dens_w, dens_e, edge_weight_map, edge_score, R, have_R);
        hit1 = contribute_pixel<kEdgeScoring>(
            pix1, isect_idx, opac, Mt, gro1, o_minus_mu1, scale_act, quat,
            rgb0, rgb1, rgb2, have_bg, do_dens, v_rgb, v_mean, v_scale, v_quat,
            v_opacity, dens_w, dens_e, edge_weight_map, edge_score, R, have_R);
    }

    __device__ __forceinline__ float reduce_field(float v, const unsigned n_contrib, const int src_lane) {
        if (n_contrib == 1u) {
            return __shfl_sync(0xffffffffu, v, src_lane);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            v += __shfl_xor_sync(0xffffffffu, v, offset);
        }
        return v;
    }

    // d(log s) / d(log s0) for the scale s the kernel used: 1 without mip, or (s0 / s)^2 for
    // s = sqrt(s0^2 + sigma2) under the mip filter (always in [0, 1], overflow-free).
    __device__ __forceinline__ vec3 log_scale_chain(const vec3 scale_act, const vec3* scales, const float* dilations,
                                                    const int32_t g) {
        if (dilations == nullptr)
            return vec3(1.0f, 1.0f, 1.0f);
        const vec3 r = activated_scale(scales[g]) / scale_act;
        return r * r;
    }

    __device__ __forceinline__ void flush_splat_grads(
        const int32_t g,
        const uint32_t N,
        const bool do_dens,
        const float v_rgb[3],
        const vec3 v_mean,
        const vec3 v_scale,
        const vec4 v_quat,
        const float v_opacity,
        const float dens_w,
        const float dens_e,
        const vec3 scale_act,
        const float opacity_raw,
        vec3* v_means,
        vec4* v_quats,
        vec3* v_scales,
        float* v_colors,
        float* v_opacities,
        float* densification_weight,
        float* densification_error) {
        float* v_rgb_ptr = v_colors + 3 * g;
        gpuAtomicAdd(v_rgb_ptr, v_rgb[0]);
        gpuAtomicAdd(v_rgb_ptr + 1, v_rgb[1]);
        gpuAtomicAdd(v_rgb_ptr + 2, v_rgb[2]);
        float* v_mean_ptr = (float*)(v_means) + 3 * g;
        gpuAtomicAdd(v_mean_ptr, v_mean.x);
        gpuAtomicAdd(v_mean_ptr + 1, v_mean.y);
        gpuAtomicAdd(v_mean_ptr + 2, v_mean.z);
        float* v_scale_ptr = (float*)(v_scales) + 3 * g;
        gpuAtomicAdd(v_scale_ptr, v_scale.x * scale_act.x);
        gpuAtomicAdd(v_scale_ptr + 1, v_scale.y * scale_act.y);
        gpuAtomicAdd(v_scale_ptr + 2, v_scale.z * scale_act.z);
        float* v_quat_ptr = (float*)(v_quats) + 4 * g;
        gpuAtomicAdd(v_quat_ptr, v_quat.x);
        gpuAtomicAdd(v_quat_ptr + 1, v_quat.y);
        gpuAtomicAdd(v_quat_ptr + 2, v_quat.z);
        gpuAtomicAdd(v_quat_ptr + 3, v_quat.w);
        gpuAtomicAdd(v_opacities + g, v_opacity * lfs::core::sigmoid_derivative_from_logit(opacity_raw));
        if (do_dens) {
            if (densification_weight != nullptr)
                gpuAtomicAdd(densification_weight + g, dens_w);
            gpuAtomicAdd(densification_error + g, dens_e);
        }
    }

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
        const scalar_t* __restrict__ viewmats1,
        const scalar_t* __restrict__ Ks,
        const CameraModelType camera_model_type,
        const UnscentedTransformParameters ut_params,
        const ShutterType rs_type,
        const scalar_t* __restrict__ radial_coeffs,
        const scalar_t* __restrict__ tangential_coeffs,
        const scalar_t* __restrict__ thin_prism_coeffs,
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
        auto block = cg::this_thread_block();
        const uint32_t cid = block.group_index().x;
        const uint32_t block_y0 = block.group_index().y * 16u;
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
        v_render_alphas += static_cast<size_t>(cid) * num_pix;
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

        const bool have_bg = bg_images != nullptr || backgrounds != nullptr;
        const bool do_dens = densification_error != nullptr && densification_error_map != nullptr;

        PixelBwd pix0, pix1;
        init_pixel_bwd<kPerfectPinhole>(
            pix0, i, j0, image_width, image_height,
            camera_model_type, rs_type, viewmats0, viewmats1, Ks, cid,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            render_alphas, last_ids, v_render_colors, v_render_alphas,
            backgrounds, bg_images, have_bg, do_dens, densification_error_map);
        init_pixel_bwd<kPerfectPinhole>(
            pix1, i, j1, image_width, image_height,
            camera_model_type, rs_type, viewmats0, viewmats1, Ks, cid,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            render_alphas, last_ids, v_render_colors, v_render_alphas,
            backgrounds, bg_images, have_bg, do_dens, densification_error_map);

        const int32_t range_start = tile_offsets[tile_id];
        const int32_t range_end = tile_offsets[tile_id + 1];
        const uint32_t num_batches =
            (range_end - range_start + kBwdDualBatch - 1) / kBwdDualBatch;

        extern __shared__ int s[];
        int32_t* id_batch = (int32_t*)s;
        vec4* xyz_opacity_batch = reinterpret_cast<vec4*>(&id_batch[kBwdDualBatch]);
        vec3* scale_batch = reinterpret_cast<vec3*>(&xyz_opacity_batch[kBwdDualBatch]);
        vec4* quat_batch = reinterpret_cast<vec4*>(&scale_batch[kBwdDualBatch]);
        mat3* mt_batch = reinterpret_cast<mat3*>(&quat_batch[kBwdDualBatch]);
        float* rgbs_batch = reinterpret_cast<float*>(&mt_batch[kBwdDualBatch]);
        float* edge_score_batch = nullptr;
        if constexpr (kEdgeScoring) {
            edge_score_batch = reinterpret_cast<float*>(&rgbs_batch[kBwdDualBatch * 3u]);
        }

        const uint32_t tr = block.thread_rank();
        cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
        const int32_t warp_bin_final =
            cg::reduce(warp, max(pix0.bin_final, pix1.bin_final), cg::greater<int>());

        auto stage_splat = [&](const int32_t idx, const uint32_t slot) {
            if (idx >= range_start) {
                const int32_t g = flatten_ids[idx];
                id_batch[slot] = g;
                const vec3 xyz = means[g];
                float opac = activated_opacity(opacities[g]);
                if (compensations != nullptr)
                    opac *= compensations[g];
                xyz_opacity_batch[slot] = {xyz.x, xyz.y, xyz.z, opac};
                const vec3 scale_act = activated_scale(scales[g]);
                const vec4 quat = quats[g];
                scale_batch[slot] = scale_act;
                quat_batch[slot] = quat;
                const mat3 R = quat_to_rotmat(quat);
                const mat3 S = mat3(
                    1.0f / scale_act[0], 0.f, 0.f,
                    0.f, 1.0f / scale_act[1], 0.f,
                    0.f, 0.f, 1.0f / scale_act[2]);
                mt_batch[slot] = glm::transpose(R * S);
                if (dilations != nullptr) { // mip filter; kept apart so the unfiltered path is computed as before
                    scale_batch[slot] = dilated_scale(scale_act, dilations[g]);
                    mt_batch[slot] = glm::transpose(R * inverse_scale_matrix(scale_batch[slot]));
                }
                rgbs_batch[slot * 3u + 0] = colors[g * 3u + 0];
                rgbs_batch[slot * 3u + 1] = colors[g * 3u + 1];
                rgbs_batch[slot * 3u + 2] = colors[g * 3u + 2];
            }
        };

        for (uint32_t b = 0; b < num_batches; ++b) {
            block.sync();
            if constexpr (kEdgeScoring) {
                for (uint32_t slot = tr; slot < kBwdDualBatch; slot += block.size()) {
                    edge_score_batch[slot] = 0.f;
                }
                block.sync();
            }
            const int32_t batch_end = range_end - 1 - static_cast<int32_t>(kBwdDualBatch * b);
            const int32_t batch_size = min(static_cast<int32_t>(kBwdDualBatch), batch_end + 1 - range_start);
            stage_splat(batch_end - static_cast<int32_t>(tr), tr);
            stage_splat(batch_end - static_cast<int32_t>(tr + kBwdDualThreads), tr + kBwdDualThreads);
            block.sync();

            for (uint32_t t = max(0, batch_end - warp_bin_final); t < static_cast<uint32_t>(batch_size); ++t) {
                const int32_t isect_idx = batch_end - static_cast<int32_t>(t);
                const vec4 xyz_opac = xyz_opacity_batch[t];
                const mat3 Mt = mt_batch[t];
                const vec3 scale_act = scale_batch[t];
                const vec4 quat = quat_batch[t];
                const float rgb0 = rgbs_batch[t * 3u + 0];
                const float rgb1 = rgbs_batch[t * 3u + 1];
                const float rgb2 = rgbs_batch[t * 3u + 2];

                float v_rgb_local[3] = {0.f, 0.f, 0.f};
                vec3 v_mean_local = {0.f, 0.f, 0.f};
                vec3 v_scale_local = {0.f, 0.f, 0.f};
                vec4 v_quat_local = {0.f, 0.f, 0.f, 0.f};
                float v_opacity_local = 0.f;
                float densification_weight_local = 0.f;
                float densification_error_weighted_local = 0.f;
                float edge_score_local = 0.f;

                bool hit0 = false;
                bool hit1 = false;
                contribute_pixel_pair<kSharedOrigin, kEdgeScoring>(
                    pix0, pix1, isect_idx, xyz_opac, Mt, scale_act, quat, rgb0, rgb1, rgb2,
                    have_bg, do_dens, v_rgb_local, v_mean_local, v_scale_local, v_quat_local,
                    v_opacity_local, densification_weight_local, densification_error_weighted_local,
                    edge_weight_map, edge_score_local, hit0, hit1);

                const unsigned valid_mask = __ballot_sync(0xffffffffu, hit0 || hit1);
                if (valid_mask == 0u) {
                    if constexpr (!kEdgeScoring) {
                        continue;
                    }
                }
                if (valid_mask != 0u) {
                    const unsigned n_contrib = __popc(valid_mask);
                    const int src_lane = __ffs(valid_mask) - 1;
                    v_rgb_local[0] = reduce_field(v_rgb_local[0], n_contrib, src_lane);
                    v_rgb_local[1] = reduce_field(v_rgb_local[1], n_contrib, src_lane);
                    v_rgb_local[2] = reduce_field(v_rgb_local[2], n_contrib, src_lane);
                    v_mean_local.x = reduce_field(v_mean_local.x, n_contrib, src_lane);
                    v_mean_local.y = reduce_field(v_mean_local.y, n_contrib, src_lane);
                    v_mean_local.z = reduce_field(v_mean_local.z, n_contrib, src_lane);
                    v_scale_local.x = reduce_field(v_scale_local.x, n_contrib, src_lane);
                    v_scale_local.y = reduce_field(v_scale_local.y, n_contrib, src_lane);
                    v_scale_local.z = reduce_field(v_scale_local.z, n_contrib, src_lane);
                    v_quat_local.x = reduce_field(v_quat_local.x, n_contrib, src_lane);
                    v_quat_local.y = reduce_field(v_quat_local.y, n_contrib, src_lane);
                    v_quat_local.z = reduce_field(v_quat_local.z, n_contrib, src_lane);
                    v_quat_local.w = reduce_field(v_quat_local.w, n_contrib, src_lane);
                    v_opacity_local = reduce_field(v_opacity_local, n_contrib, src_lane);
                    densification_weight_local = reduce_field(densification_weight_local, n_contrib, src_lane);
                    densification_error_weighted_local =
                        reduce_field(densification_error_weighted_local, n_contrib, src_lane);
                    if constexpr (kEdgeScoring) {
                        edge_score_local = reduce_field(edge_score_local, n_contrib, src_lane);
                    }
                    if (warp.thread_rank() == 0) {
                        // The compensation scales the opacity gradient only and stays detached from the
                        // covariance: feeding this determinant ratio into the scale and rotation gradients
                        // creates long splats.
                        if (compensations != nullptr)
                            v_opacity_local *= compensations[id_batch[t]];
                        flush_splat_grads(
                            id_batch[t], N, do_dens, v_rgb_local, v_mean_local, v_scale_local,
                            v_quat_local, v_opacity_local, densification_weight_local,
                            densification_error_weighted_local,
                            log_scale_chain(scale_act, scales, dilations, id_batch[t]), opacities[id_batch[t]],
                            v_means, v_quats, v_scales, v_colors, v_opacities, densification_weight,
                            densification_error);
                    }
                }
                if constexpr (kEdgeScoring) {
                    warpSum(edge_score_local, warp);
                    if (warp.thread_rank() == 0) {
                        gpuAtomicAdd(&edge_score_batch[t], edge_score_local);
                    }
                }
            }
            if constexpr (kEdgeScoring) {
                block.sync();
                for (uint32_t t = tr; t < static_cast<uint32_t>(batch_size); t += block.size()) {
                    gpuAtomicAdd(&edge_score_out[id_batch[t]], edge_score_batch[t]);
                }
                block.sync();
            }
        }
    }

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
        // fwd outputs
        const scalar_t* __restrict__ render_alphas, // [C, image_height, image_width, 1]
        const int32_t* __restrict__ last_ids,       // [C, image_height, image_width]
        // grad outputs
        const scalar_t* __restrict__ v_render_colors, // [C, CDIM, image_height, image_width]
        const scalar_t* __restrict__ v_render_alphas, // [C, image_height, image_width, 1]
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
        render_alphas += static_cast<size_t>(cid) * num_pix;
        last_ids += static_cast<size_t>(cid) * num_pix;
        v_render_colors += static_cast<size_t>(cid) * num_pix * CDIM;
        v_render_alphas += static_cast<size_t>(cid) * num_pix;
        if (backgrounds != nullptr) {
            backgrounds += static_cast<size_t>(cid) * CDIM;
        }
        if (bg_images != nullptr) {
            bg_images += static_cast<size_t>(cid) * CDIM * num_pix;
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

        const float px = (float)j + 0.5f;
        const float py = (float)i + 0.5f;
        // clamp this value to the last pixel
        const int64_t pix_id =
            min(static_cast<int64_t>(i) * image_width + j, static_cast<int64_t>(num_pix) - 1);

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

        // keep not rasterizing threads around for reading data
        const bool active = (i < image_height && j < image_width) && ray.valid_flag;

        // have all threads in tile process the same gaussians in batches
        // first collect gaussians between range.x and range.y in batches
        // which gaussians to look through in this tile
        int32_t range_start = tile_offsets[tile_id];
        int32_t range_end = tile_offsets[tile_id + 1];
        const uint32_t block_size = block.size();
        const uint32_t num_batches =
            (range_end - range_start + block_size - 1) / block_size;

        extern __shared__ int s[];
        int32_t* id_batch = (int32_t*)s; // [block_size]
        vec4* xyz_opacity_batch =
            reinterpret_cast<vec4*>(&id_batch[block_size]); // [block_size]
        vec3* scale_batch =
            reinterpret_cast<vec3*>(&xyz_opacity_batch[block_size]); // [block_size]
        vec4* quat_batch =
            reinterpret_cast<vec4*>(&scale_batch[block_size]); // [block_size]
        mat3* mt_batch =
            reinterpret_cast<mat3*>(&quat_batch[block_size]); // [block_size]
        float* rgbs_batch =
            reinterpret_cast<float*>(&mt_batch[block_size]); // [block_size * CDIM]
        float* edge_score_batch = nullptr;
        if constexpr (kEdgeScoring) {
            edge_score_batch = reinterpret_cast<float*>(&rgbs_batch[block_size * CDIM]);
        }

        // this is the T AFTER the last gaussian in this pixel
        float T_final = 1.0f - render_alphas[pix_id];
        float T = T_final;
        // the contribution from gaussians behind the current one
        float buffer[CDIM] = {0.f};
        // index of last gaussian to contribute to this pixel
        const int32_t bin_final = active ? last_ids[pix_id] : 0;

        // df/d_out for this pixel
        float v_render_c[CDIM];
#pragma unroll
        for (uint32_t k = 0; k < CDIM; ++k) {
            v_render_c[k] = v_render_colors[chw_pix(k, pix_id, image_height, image_width)];
        }
        const float v_render_a = v_render_alphas[pix_id];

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
        const bool do_dens = densification_error != nullptr && densification_error_map != nullptr;
        const float pixel_error = do_dens ? densification_error_map[pix_id] : 0.f;

        // collect and process batches of gaussians
        // each thread loads one gaussian at a time before rasterizing
        const uint32_t tr = block.thread_rank();
        cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
        const int32_t warp_bin_final =
            cg::reduce(warp, bin_final, cg::greater<int>());
        for (uint32_t b = 0; b < num_batches; ++b) {
            // resync all threads before writing next batch of shared mem
            block.sync();
            if constexpr (kEdgeScoring) {
                for (uint32_t slot = tr; slot < block_size; slot += block.size()) {
                    edge_score_batch[slot] = 0.f;
                }
                block.sync();
            }

            // each thread fetch 1 gaussian from back to front
            // 0 index will be furthest back in batch
            // index of gaussian to load
            // batch end is the index of the last gaussian in the batch
            // These values can be negative so must be int32 instead of uint32
            const int32_t batch_end = range_end - 1 - block_size * b;
            const int32_t batch_size = min(block_size, batch_end + 1 - range_start);
            const int32_t idx = batch_end - tr;
            if (idx >= range_start) {
                int32_t g = flatten_ids[idx]; // flatten index in [C * N] or [nnz]
                id_batch[tr] = g;
                const vec3 xyz = means[g];
                float opac = activated_opacity(opacities[g]);
                if (compensations != nullptr)
                    opac *= compensations[g];
                xyz_opacity_batch[tr] = {xyz.x, xyz.y, xyz.z, opac};
                const vec3 scale_act = activated_scale(scales[g]);
                const vec4 quat = quats[g];
                scale_batch[tr] = scale_act;
                quat_batch[tr] = quat;
                const mat3 R = quat_to_rotmat(quat);
                const mat3 S = mat3(
                    1.0f / scale_act[0], 0.f, 0.f,
                    0.f, 1.0f / scale_act[1], 0.f,
                    0.f, 0.f, 1.0f / scale_act[2]);
                mt_batch[tr] = glm::transpose(R * S);
                if (dilations != nullptr) { // mip filter, as above
                    scale_batch[tr] = dilated_scale(scale_act, dilations[g]);
                    mt_batch[tr] = glm::transpose(R * inverse_scale_matrix(scale_batch[tr]));
                }
#pragma unroll
                for (uint32_t k = 0; k < CDIM; ++k) {
                    rgbs_batch[tr * CDIM + k] = colors[g * CDIM + k];
                }
            }
            // wait for other threads to collect the gaussians in batch
            block.sync();
            // process gaussians in the current batch for this pixel
            // 0 index is the furthest back gaussian in the batch
            for (uint32_t t = max(0, batch_end - warp_bin_final); t < batch_size;
                 ++t) {
                bool valid = active;
                if (batch_end - static_cast<int32_t>(t) > bin_final) {
                    valid = false;
                }
                float alpha = 0.f;
                float opac = 0.f;
                float vis = 0.f;
                vec3 xyz, o_minus_mu, gro, grd, grd_n, gcrod;
                mat3 Mt;
                if (valid) {
                    const vec4 xyz_opac = xyz_opacity_batch[t];
                    opac = xyz_opac[3];
                    xyz = {xyz_opac[0], xyz_opac[1], xyz_opac[2]};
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
                    if constexpr (!kEdgeScoring) {
                        continue;
                    }
                }
                float v_rgb_local[CDIM] = {0.f};
                vec3 v_mean_local = {0.f, 0.f, 0.f};
                vec3 v_scale_local = {0.f, 0.f, 0.f};
                vec4 v_quat_local = {0.f, 0.f, 0.f, 0.f};
                float v_opacity_local = 0.f;
                float densification_weight_local = 0.f;
                float densification_error_weighted_local = 0.f;
                float edge_score_local = 0.f;
                if (valid_mask != 0u) {
                    const float ra = 1.0f / (1.0f - alpha);
                    if (valid) {
                        T *= ra;
                        const float fac = alpha * T;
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
                        if (do_dens) {
                            densification_weight_local = fac;
                            densification_error_weighted_local = fac * pixel_error;
                        }
                        if constexpr (kEdgeScoring) {
                            const float edge_weight = edge_weight_map[pix_id];
                            const float edge_contribution = fac * edge_weight;
                            if (edge_weight > 0.0f && isfinite(edge_contribution)) {
                                edge_score_local = edge_contribution;
                            }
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
                            v_mean_local += -v_o_minus_mu;
                            const vec3 scale_act = scale_batch[t];
                            const vec4 quat = quat_batch[t];
                            const mat3 R = quat_to_rotmat(quat);
                            quat_log_scale_to_preci_half_vjp(
                                quat, scale_act, R, glm::transpose(v_Mt), v_gro, gro, v_grd, grd,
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
                    warpSum<CDIM>(v_rgb_local, warp);
                    warpSum(v_mean_local, warp);
                    warpSum(v_scale_local, warp);
                    warpSum(v_quat_local, warp);
                    warpSum(v_opacity_local, warp);
                    warpSum(densification_weight_local, warp);
                    warpSum(densification_error_weighted_local, warp);
                    if (warp.thread_rank() == 0) {
                        const int32_t g = id_batch[t];
                        float* v_rgb_ptr = (float*)(v_colors) + CDIM * g;
#pragma unroll
                        for (uint32_t k = 0; k < CDIM; ++k) {
                            gpuAtomicAdd(v_rgb_ptr + k, v_rgb_local[k]);
                        }
                        float* v_mean_ptr = (float*)(v_means) + 3 * g;
                        gpuAtomicAdd(v_mean_ptr, v_mean_local.x);
                        gpuAtomicAdd(v_mean_ptr + 1, v_mean_local.y);
                        gpuAtomicAdd(v_mean_ptr + 2, v_mean_local.z);

                        float* v_scale_ptr = (float*)(v_scales) + 3 * g;
                        const vec3 scale_act = log_scale_chain(scale_batch[t], scales, dilations, g);
                        gpuAtomicAdd(v_scale_ptr, v_scale_local.x * scale_act.x);
                        gpuAtomicAdd(v_scale_ptr + 1, v_scale_local.y * scale_act.y);
                        gpuAtomicAdd(v_scale_ptr + 2, v_scale_local.z * scale_act.z);

                        float* v_quat_ptr = (float*)(v_quats) + 4 * g;
                        gpuAtomicAdd(v_quat_ptr, v_quat_local.x);
                        gpuAtomicAdd(v_quat_ptr + 1, v_quat_local.y);
                        gpuAtomicAdd(v_quat_ptr + 2, v_quat_local.z);
                        gpuAtomicAdd(v_quat_ptr + 3, v_quat_local.w);

                        // Detached from the covariance, as above.
                        if (compensations != nullptr)
                            v_opacity_local *= compensations[g];
                        const float derivative = lfs::core::sigmoid_derivative_from_logit(opacities[g]);
                        gpuAtomicAdd(v_opacities + g, v_opacity_local * derivative);
                        if (do_dens) {
                            if (densification_weight != nullptr)
                                gpuAtomicAdd(densification_weight + g, densification_weight_local);
                            gpuAtomicAdd(densification_error + g, densification_error_weighted_local);
                        }
                    }
                }
                if constexpr (kEdgeScoring) {
                    warpSum(edge_score_local, warp);
                    if (warp.thread_rank() == 0) {
                        gpuAtomicAdd(&edge_score_batch[t], edge_score_local);
                    }
                }
            }
            if constexpr (kEdgeScoring) {
                block.sync();
                for (uint32_t t = tr; t < static_cast<uint32_t>(batch_size); t += block.size()) {
                    gpuAtomicAdd(edge_score_out + id_batch[t], edge_score_batch[t]);
                }
                block.sync();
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
        cudaStream_t stream, TileRange tiles, bool surface_depth, bool value_only_geometry_grad) {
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
        const uint32_t block_height = (image_height + block_tile_size - 1u) / block_tile_size;

        if (n_isects == 0) {
            // Skip kernel launch if no intersections
            return;
        }

        const bool global_shutter = is_global_shutter_launch(rs_type, viewmats1);
        const bool perfect_pinhole = is_perfect_pinhole_launch(
            camera_model, radial_coeffs, tangential_coeffs, thin_prism_coeffs);

        auto launch_args = [&](auto kernel, dim3 grid, dim3 threads, int64_t shmem_size) {
            set_kernel_max_dynamic_smem(
                kernel, static_cast<int>(shmem_size), "gsplat backward");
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

        auto dispatch = [&]<bool kBatched>() {
            if constexpr (CDIM == 3) {
                if (block_tile_size == 16u) {
                    dim3 threads = {8, 16, 1};
                    dim3 grid = {C, block_height, block_width};
                    int64_t shmem_size =
                        int64_t(kBwdDualBatch) *
                        (sizeof(int32_t) + sizeof(vec4) + sizeof(vec3) + sizeof(vec4) +
                         sizeof(mat3) + sizeof(float) * CDIM);
                    const int64_t edge_shmem_size =
                        shmem_size + int64_t(kBwdDualBatch) * sizeof(float);
                    if (global_shutter) {
                        if (perfect_pinhole) {
                            if (edge_weight_map != nullptr && edge_score_out != nullptr) {
                                launch_args(
                                    rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel<float, true, true, true, kBatched>,
                                    grid, threads, edge_shmem_size);
                            } else {
                                launch_args(
                                    rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel<float, true, true, false, kBatched>,
                                    grid, threads, shmem_size);
                            }
                        } else {
                            if (edge_weight_map != nullptr && edge_score_out != nullptr) {
                                launch_args(
                                    rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel<float, true, false, true, kBatched>,
                                    grid, threads, edge_shmem_size);
                            } else {
                                launch_args(
                                    rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel<float, true, false, false, kBatched>,
                                    grid, threads, shmem_size);
                            }
                        }
                        return;
                    }
                    if (edge_weight_map != nullptr && edge_score_out != nullptr) {
                        launch_args(
                            rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel<float, false, false, true, kBatched>,
                            grid, threads, edge_shmem_size);
                    } else {
                        launch_args(
                            rasterize_to_pixels_from_world_3dgs_bwd_dual_kernel<float, false, false, false, kBatched>,
                            grid, threads, shmem_size);
                    }
                    return;
                }
            }

            dim3 threads = {block_tile_size, block_tile_size, 1};
            dim3 grid = {C, block_height, block_width};
            const int64_t block_pixels = int64_t(block_tile_size) * block_tile_size;
            int64_t shmem_size =
                block_pixels *
                (sizeof(int32_t) + sizeof(vec4) + sizeof(vec3) + sizeof(vec4) +
                 sizeof(mat3) + sizeof(float) * CDIM);
            if constexpr (CDIM == 3) {
                constexpr int64_t kOccCapBytes = 49152;
                if (shmem_size < kOccCapBytes) {
                    shmem_size = kOccCapBytes;
                }
            }
            const int64_t edge_shmem_size = shmem_size + block_pixels * sizeof(float);
            if constexpr (CDIM == 3) {
                if (global_shutter && perfect_pinhole) {
                    if (edge_weight_map != nullptr && edge_score_out != nullptr) {
                        launch_args(
                            rasterize_to_pixels_from_world_3dgs_bwd_kernel<CDIM, float, true, true, kBatched>,
                            grid, threads, edge_shmem_size);
                    } else {
                        launch_args(
                            rasterize_to_pixels_from_world_3dgs_bwd_kernel<CDIM, float, true, false, kBatched>,
                            grid, threads, shmem_size);
                    }
                    return;
                }
            }
            if (edge_weight_map != nullptr && edge_score_out != nullptr) {
                launch_args(
                    rasterize_to_pixels_from_world_3dgs_bwd_kernel<CDIM, float, false, true, kBatched>,
                    grid, threads, edge_shmem_size);
            } else {
                launch_args(
                    rasterize_to_pixels_from_world_3dgs_bwd_kernel<CDIM, float, false, false, kBatched>,
                    grid, threads, shmem_size);
            }
        };
        if (tiles.end == UINT32_MAX)
            dispatch.template operator()<false>();
        else
            dispatch.template operator()<true>();
    }

    ////////////////////////////////////////////////////////////////
    // Explicit Instantiations
    ////////////////////////////////////////////////////////////////

#define __INS__(CDIM)                                                          \
    template void launch_rasterize_to_pixels_from_world_3dgs_bwd_kernel<CDIM>( \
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
        const float* render_alphas,                                            \
        const int32_t* last_ids,                                               \
        const float* v_render_colors,                                          \
        const float* v_render_alphas,                                          \
        float* v_means,                                                        \
        float* v_quats,                                                        \
        float* v_scales,                                                       \
        float* v_colors,                                                       \
        float* v_opacities,                                                    \
        float* densification_weight,                                           \
        float* densification_error,                                            \
        const float* densification_error_map,                                  \
        const float* edge_weight_map,                                          \
        float* edge_score_out,                                                 \
        cudaStream_t stream, TileRange tiles, bool surface_depth, bool value_only_geometry_grad);

    __INS__(1)
    __INS__(3)
    __INS__(4)
    __INS__(8)
#undef __INS__

} // namespace gsplat_lfs
