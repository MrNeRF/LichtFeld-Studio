/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "scene/slam_live_visuals.hpp"

#include "core/cuda_error.hpp"
#include "core/tensor_cuda_interop.hpp"

#include <cmath>

namespace lfs::vis {

    namespace {

        struct DeviceSurfaceParams {
            size_t begin;
            size_t end;
            float up_x, up_y, up_z;
            float l_x, l_y, l_z;
            float now_sec;
            float wave_duration_sec;
            int scan_wave_enabled;
            int ceiling_cut_enabled;
            float ceiling_cut_dh;
            float ceiling_soft_dh;
            float ceiling_normal_cos;
            int color_mode;
            float lidar_h_lo;
            float lidar_inv_span;
            uint32_t anchor_count;
            float4 anchors[kSlamMaxCeilingAnchors];
        };

        __device__ __forceinline__ float clamp01(float v) {
            return fminf(1.0f, fmaxf(0.0f, v));
        }

        __device__ __forceinline__ float3 turboColormap(float t) {
            t = clamp01(t);
            const float r = clamp01(((((t * 59.28637943f - 152.94239396f) * t + 132.13108234f) * t - 42.66032258f) * t +
                                     4.61539260f) *
                                        t +
                                    0.13572138f);
            const float g = clamp01(((((t * 2.82956604f + 4.27729857f) * t - 14.18503333f) * t + 4.84296658f) * t +
                                     2.19418839f) *
                                        t +
                                    0.09140261f);
            const float b = clamp01(((((t * 27.34824973f - 89.90310912f) * t + 110.36276771f) * t - 60.58204836f) * t +
                                     12.64194608f) *
                                        t +
                                    0.10667330f);
            return make_float3(r, g, b);
        }

        __global__ void slamLiveSurfaceDisplayKernel(
            const float* __restrict__ src_points,
            const float* __restrict__ src_colors,
            const float* __restrict__ src_normals,
            const float* __restrict__ birth_times,
            float* __restrict__ dst_points,
            float* __restrict__ dst_colors,
            DeviceSurfaceParams p) {
            const size_t idx = p.begin + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= p.end) {
                return;
            }

            const size_t base = idx * 3;
            const float px = src_points[base + 0];
            const float py = src_points[base + 1];
            const float pz = src_points[base + 2];

            if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) {
                const float qnan = nanf("");
                dst_points[base + 0] = qnan;
                dst_points[base + 1] = qnan;
                dst_points[base + 2] = qnan;
                dst_colors[base + 0] = 0.0f;
                dst_colors[base + 1] = 0.0f;
                dst_colors[base + 2] = 0.0f;
                return;
            }

            float nx = p.up_x;
            float ny = p.up_y;
            float nz = p.up_z;
            if (src_normals != nullptr) {
                const float raw_nx = src_normals[base + 0];
                const float raw_ny = src_normals[base + 1];
                const float raw_nz = src_normals[base + 2];
                const float n2 = raw_nx * raw_nx + raw_ny * raw_ny + raw_nz * raw_nz;
                if (isfinite(n2) && n2 > 1e-8f) {
                    const float inv_n = rsqrtf(n2);
                    nx = raw_nx * inv_n;
                    ny = raw_ny * inv_n;
                    nz = raw_nz * inv_n;
                }
            }

            const float h = px * p.up_x + py * p.up_y + pz * p.up_z;

            // Lossless display-only indoor ceiling cutaway using local camera height along the trajectory.
            bool culled = false;
            if (p.ceiling_cut_enabled && p.anchor_count > 0) {
                float best_d2 = 1e30f;
                float local_cam_h = p.anchors[0].w;
                for (uint32_t a = 0; a < p.anchor_count; ++a) {
                    const float4 anc = p.anchors[a];
                    const float dx = px - anc.x;
                    const float dy = py - anc.y;
                    const float dz = pz - anc.z;
                    // Horizontal distance squared (remove vertical component so ramps/stairs select closest plan position).
                    const float d_up = dx * p.up_x + dy * p.up_y + dz * p.up_z;
                    const float d2 = (dx * dx + dy * dy + dz * dz) - d_up * d_up;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        local_cam_h = anc.w;
                    }
                }
                const float dh = h - local_cam_h;
                const float n_up = nx * p.up_x + ny * p.up_y + nz * p.up_z;
                if (dh > p.ceiling_cut_dh || (dh > p.ceiling_soft_dh && n_up < p.ceiling_normal_cos)) {
                    culled = true;
                }
            }

            if (culled) {
                const float qnan = nanf("");
                dst_points[base + 0] = qnan;
                dst_points[base + 1] = qnan;
                dst_points[base + 2] = qnan;
            } else {
                dst_points[base + 0] = px;
                dst_points[base + 1] = py;
                dst_points[base + 2] = pz;
            }

            float3 out_col;
            if (p.color_mode == static_cast<int>(SlamColorMode::LidarHeight)) {
                out_col = turboColormap((h - p.lidar_h_lo) * p.lidar_inv_span);
            } else if (p.color_mode == static_cast<int>(SlamColorMode::RawRgb)) {
                out_col = make_float3(clamp01(src_colors[base + 0]),
                                      clamp01(src_colors[base + 1]),
                                      clamp01(src_colors[base + 2]));
            } else {
                // Balanced live RGB with subtle directional shading and gentle saturation so
                // overcast scenes stay faithful without blowing out mid-grays into white.
                const float r0 = clamp01(src_colors[base + 0]);
                const float g0 = clamp01(src_colors[base + 1]);
                const float b0 = clamp01(src_colors[base + 2]);
                const float ndl = 0.5f + 0.5f * (nx * p.l_x + ny * p.l_y + nz * p.l_z);
                const float shade = 0.94f + 0.08f * ndl;
                float r = clamp01(r0 * shade);
                float g = clamp01(g0 * shade);
                float b = clamp01(b0 * shade);
                const float lum = 0.299f * r + 0.587f * g + 0.114f * b;
                r = clamp01(lum + (r - lum) * 1.08f);
                g = clamp01(lum + (g - lum) * 1.08f);
                b = clamp01(lum + (b - lum) * 1.08f);

                if (p.scan_wave_enabled && birth_times != nullptr) {
                    const float age = p.now_sec - birth_times[idx];
                    if (age >= -0.30f && age < p.wave_duration_sec) {
                        const float eff_age = fmaxf(0.0f, age);
                        const float w_fast = expf(-eff_age * 4.8f);
                        const float w_trail = expf(-eff_age * 2.2f);
                        const float scan = fminf(1.0f, 0.85f * w_fast + 0.28f * w_trail);
                        const float cy_r = 0.08f + 0.68f * w_fast;
                        const float cy_g = 0.88f + 0.10f * w_fast;
                        const float cy_b = 1.00f;
                        const float blend = scan * 0.70f;
                        r = r + (cy_r - r) * blend;
                        g = g + (cy_g - g) * blend;
                        b = b + (cy_b - b) * blend;
                    }
                }
                out_col = make_float3(clamp01(r), clamp01(g), clamp01(b));
            }

            dst_colors[base + 0] = out_col.x;
            dst_colors[base + 1] = out_col.y;
            dst_colors[base + 2] = out_col.z;
        }

        __global__ void slamInitBirthTimesKernel(
            const float* __restrict__ src_points,
            float* __restrict__ birth_times,
            size_t begin,
            size_t end,
            float cx, float cy, float cz,
            float fx, float fy, float fz,
            float now_sec,
            float inv_max_dist,
            float max_ripple_delay_sec,
            int only_forward_cone) {
            const size_t idx = begin + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= end) {
                return;
            }
            const size_t base = idx * 3;
            const float dx = src_points[base + 0] - cx;
            const float dy = src_points[base + 1] - cy;
            const float dz = src_points[base + 2] - cz;
            const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
            const float norm_d = clamp01(dist * inv_max_dist);
            if (only_forward_cone) {
                const float fwd_proj = dx * fx + dy * fy + dz * fz;
                if (fwd_proj > 0.05f && dist > 1e-4f && (fwd_proj / dist) > 0.45f && norm_d < 0.95f) {
                    birth_times[idx] = now_sec - 0.15f + norm_d * max_ripple_delay_sec;
                } else {
                    birth_times[idx] = -1000.0f;
                }
            } else {
                // Subtle spatial sweep outward from the live camera frustum + tiny per-index shimmer.
                const float jitter = static_cast<float>(idx & 31u) * (0.08f / 31.0f);
                birth_times[idx] = now_sec + norm_d * max_ripple_delay_sec + jitter;
            }
        }

        CUstream_st* nativeQueue(const core::TensorExecutionTarget queue) {
            return static_cast<CUstream_st*>(queue.native_handle());
        }

    } // namespace

    bool slamLiveVisualsSupported(const core::Tensor& points) noexcept {
        return core::tensor_uses_cuda_storage(points);
    }

    void launchSlamLiveSurfaceDisplay(
        const float* src_points,
        const float* src_colors,
        const float* src_normals,
        const float* birth_times,
        float* dst_points,
        float* dst_colors,
        const SlamSurfaceDisplayParams& params,
        const core::TensorExecutionTarget queue) {
        if (!src_points || !src_colors || !dst_points || !dst_colors || params.end <= params.begin) {
            return;
        }
        DeviceSurfaceParams dev{};
        dev.begin = params.begin;
        dev.end = params.end;
        dev.up_x = params.up_vec[0];
        dev.up_y = params.up_vec[1];
        dev.up_z = params.up_vec[2];
        dev.l_x = params.light_dir[0];
        dev.l_y = params.light_dir[1];
        dev.l_z = params.light_dir[2];
        dev.now_sec = params.now_sec;
        dev.wave_duration_sec = params.wave_duration_sec;
        dev.scan_wave_enabled = params.scan_wave_enabled ? 1 : 0;
        dev.ceiling_cut_enabled = params.ceiling_cut_enabled ? 1 : 0;
        dev.ceiling_cut_dh = params.ceiling_cut_dh;
        dev.ceiling_soft_dh = params.ceiling_soft_dh;
        dev.ceiling_normal_cos = params.ceiling_normal_cos;
        dev.color_mode = static_cast<int>(params.color_mode);
        dev.lidar_h_lo = params.lidar_h_lo;
        dev.lidar_inv_span = 1.0f / fmaxf(1e-3f, params.lidar_h_hi - params.lidar_h_lo);
        dev.anchor_count = params.anchor_count > kSlamMaxCeilingAnchors
                               ? static_cast<uint32_t>(kSlamMaxCeilingAnchors)
                               : params.anchor_count;
        for (uint32_t i = 0; i < dev.anchor_count; ++i) {
            dev.anchors[i] = make_float4(params.anchors[i][0], params.anchors[i][1],
                                         params.anchors[i][2], params.anchors[i][3]);
        }

        const size_t count = params.end - params.begin;
        constexpr int kBlock = 256;
        const unsigned int grid = static_cast<unsigned int>((count + kBlock - 1) / kBlock);
        auto* const stream = nativeQueue(queue);
        slamLiveSurfaceDisplayKernel<<<grid, kBlock, 0, stream>>>(
            src_points, src_colors, src_normals, birth_times, dst_points, dst_colors, dev);
        LFS_CUDA_LAUNCH_CHECK(stream, "slam.live_surface_display");
    }

    void launchSlamInitBirthTimes(
        const float* src_points,
        float* birth_times,
        const SlamWavefrontInitParams& params,
        const core::TensorExecutionTarget queue) {
        if (!src_points || !birth_times || params.end <= params.begin) {
            return;
        }
        const size_t count = params.end - params.begin;
        constexpr int kBlock = 256;
        const unsigned int grid = static_cast<unsigned int>((count + kBlock - 1) / kBlock);
        const float inv_max_dist = 1.0f / fmaxf(1e-3f, params.max_wave_dist);
        auto* const stream = nativeQueue(queue);
        slamInitBirthTimesKernel<<<grid, kBlock, 0, stream>>>(
            src_points, birth_times, params.begin, params.end,
            params.cam_pos[0], params.cam_pos[1], params.cam_pos[2],
            params.cam_fwd[0], params.cam_fwd[1], params.cam_fwd[2],
            params.now_sec, inv_max_dist, params.max_ripple_delay_sec,
            params.only_forward_cone ? 1 : 0);
        LFS_CUDA_LAUNCH_CHECK(stream, "slam.init_birth_times");
    }

} // namespace lfs::vis
