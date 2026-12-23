/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "../../kernels/kernel_stream.hpp"
#include "FromWorldRay.cuh"
#include "GeometryFeatures.h"
#include "PopScores.h"
#include "Utils.cuh"

namespace gsplat_lfs {
    __device__ float pop_alpha(const PopScoreInputs& p, int g, const vec3& ray_o, const vec3& ray_d) {
        const vec3 xyz = reinterpret_cast<const vec3*>(p.means)[g];
        vec3 scale = activated_scale(reinterpret_cast<const vec3*>(p.scales)[g]);
        if (p.dilations != nullptr)
            scale = dilated_scale(scale, p.dilations[g]);
        if (!(scale[0] > 0.f) || !(scale[1] > 0.f) || !(scale[2] > 0.f))
            return 0.f;
        const mat3 R = quat_to_rotmat(reinterpret_cast<const vec4*>(p.quats)[g]);
        const mat3 iscl_rot = inverse_scale_rotation(R, scale);
        const vec3 gro = iscl_rot * (ray_o - xyz);
        const vec3 grd = safe_normalize(iscl_rot * ray_d);
        if (!(glm::dot(grd, gro) < 0.0f))
            return 0.0f;
        const vec3 cross = glm::cross(grd, gro);
        const float grayDist = glm::dot(cross, cross);
        if (!(grayDist >= 0.0f) || !isfinite(grayDist))
            return 0.0f;
        const float opacity = activated_opacity(p.opacities[g]) * (p.compensations ? p.compensations[g] : 1.f);
        const float raw_alpha = opacity * __expf(-0.5f * grayDist);
        if (!(raw_alpha >= 1.f / 255.f) || !isfinite(raw_alpha))
            return 0.0f;
        return fminf(0.999f, raw_alpha);
    }

    // Scores pixels [pix_begin, pix_end). Perfect pinhole rays are computed here; every other
    // camera decodes the cached camera rays or, without them, reads ray_d_band, whose first entry
    // is pix_begin.
    template <bool Perfect>
    __global__ void pop_scores_kernel(PopScoreInputs p, double* scores, const float4* ray_d_band,
                                      size_t pix_begin, size_t pix_end) {
        __shared__ GlobalShutterPose s_pose;
        if (threadIdx.x == 0)
            init_global_shutter_pose(s_pose, p.viewmat, p.K);
        __syncthreads();
        const size_t pix = pix_begin + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t pixels = static_cast<size_t>(p.width) * p.height;
        if (pix >= pix_end)
            return;
        const uint32_t x = static_cast<uint32_t>(pix % p.width);
        const uint32_t y = static_cast<uint32_t>(pix / p.width);
        // The ray prepass skips tiles outside the range, so test the tile before reading a ray.
        const uint32_t tile = (y / p.tile_size) * ((p.width + p.tile_size - 1) / p.tile_size) + x / p.tile_size;
        if (p.tiles.end != UINT32_MAX && (tile < p.tiles.begin || tile >= p.tiles.end))
            return;
        const vec3 ray_o = s_pose.origin();
        vec3 ray_d;
        if constexpr (Perfect) {
            const CameraRay camera_ray = perfect_pinhole_camera_ray(s_pose, float(x) + 0.5f, float(y) + 0.5f);
            if (!camera_ray.valid_flag)
                return;
            ray_d = s_pose.to_world(camera_ray.ray_dir);
        } else if (p.camera_rays_oct != nullptr) {
            const CameraRay camera_ray = decode_camera_ray_oct(p.camera_rays_oct[pix]);
            if (!camera_ray.valid_flag)
                return;
            ray_d = s_pose.to_world(camera_ray.ray_dir);
        } else {
            const float4 d = ray_d_band[pix - pix_begin];
            if (d.w == 0.f)
                return;
            ray_d = vec3(d.x, d.y, d.z);
        }
        const int begin = p.offsets[tile], end = p.offsets[tile + 1];
        // Replay the forward's exclusive cutoff; no bounded contributor buffer.
        float T = 1.f;
        int stop = end;
        for (int i = begin; i < end; ++i) {
            const float a = pop_alpha(p, p.ids[i], ray_o, ray_d);
            if (a < 1.f / 255.f)
                continue;
            const float next = T * (1.f - a);
            if (next <= 1.e-4f) {
                stop = i;
                break;
            }
            T = next;
        }
        double behind[3];
        for (int c = 0; c < 3; ++c)
            behind[c] = p.background_image ? p.background_image[static_cast<size_t>(c) * pixels + pix] : (p.background ? p.background[c] : 0.f);
        double transmittance = T;
        for (int i = stop - 1; i >= begin; --i) {
            const int g = p.ids[i];
            const float a = pop_alpha(p, g, ray_o, ray_d);
            if (a < 1.f / 255.f)
                continue;
            transmittance /= (1.f - a);
            double score = 0;
            for (int c = 0; c < 3; ++c) {
                const double color = p.colors[g * p.channels + c];
                const double delta = transmittance * a * (color - behind[c]);
                score += delta * delta;
                behind[c] = a * color + (1.f - a) * behind[c];
            }
            atomicAdd(scores + g, score);
        }
    }

    void launch_pop_scores(const PopScoreInputs& p, double* scores, cudaStream_t stream) {
        stream = lfs::resolve_stream(stream);
        const uint64_t pixels = static_cast<uint64_t>(p.width) * p.height;
        if (pixels == 0)
            return;
        const bool perfect_pinhole =
            is_perfect_pinhole_launch(p.camera_model, p.radial, p.tangential, p.thin_prism);
        if (perfect_pinhole || p.camera_rays_oct != nullptr) {
            const uint32_t blocks = static_cast<uint32_t>((pixels + 255u) / 256u);
            const auto kernel = perfect_pinhole ? pop_scores_kernel<true> : pop_scores_kernel<false>;
            kernel<<<blocks, 256, 0, stream>>>(p, scores, nullptr, 0, pixels);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.pop_scores");
            return;
        }
        const uint32_t tile_width = (p.width + p.tile_size - 1u) / p.tile_size;
        const RayBandPlan plan = plan_ray_bands(p.width, p.height, 16u, false);
        auto* const ray_d = static_cast<float4*>(ensure_gsplat_ray_workspace(plan.bytes, stream));
        for (uint32_t y_begin = 0; y_begin < p.height; y_begin += plan.rows) {
            const uint32_t y_end = min(y_begin + plan.rows, static_cast<uint32_t>(p.height));
            if (!tile_range_touches_rows(p.tiles, tile_width, p.tile_size, y_begin, y_end))
                continue;
            launch_precompute_world_rays_band(p.viewmat, nullptr, p.K, p.camera_model, ShutterType::GLOBAL,
                                              p.radial, p.tangential, p.thin_prism, p.width, p.height,
                                              p.tile_size, y_begin, y_end, nullptr, ray_d, nullptr,
                                              stream, p.tiles);
            const size_t pix_begin = static_cast<size_t>(y_begin) * p.width;
            const size_t pix_end = static_cast<size_t>(y_end) * p.width;
            const uint32_t blocks = static_cast<uint32_t>((pix_end - pix_begin + 255u) / 256u);
            pop_scores_kernel<false><<<blocks, 256, 0, stream>>>(p, scores, ray_d, pix_begin, pix_end);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.pop_scores");
        }
    }
} // namespace gsplat_lfs
