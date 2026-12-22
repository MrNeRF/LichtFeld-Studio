/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/initial_scales.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "lidar_prior_internal.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace lfs::training {

    using namespace lidar_detail;

    namespace {

        __global__ void prepare_surfels_kernel(
            const float* __restrict__ stored_normals, // nullable: viewpoint-oriented SLAM normals
            const float* __restrict__ reflectivity,   // nullable: optional [N] normalized reflectivity in [0, 1]
            float* __restrict__ pca_normals,          // [N, 3] in/out: refined unit normals
            float* __restrict__ planarity,            // [N] in/out in [0, 1]
            float* __restrict__ normal_weights,       // [N] out in [0, 1]
            uint8_t* __restrict__ surfel_oriented,    // [N] out: 1 if stored normal was valid
            float* __restrict__ radii,                // [N] in/out
            const size_t n,
            const float radius_scale,
            const float min_radius,
            const float max_radius,
            const float min_planarity,
            const float full_planarity,
            const float retroreflector_threshold,
            const float zero_intensity_planarity_guard) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n)
                return;

            const float r_raw = radii[i];
            const float r_scaled = isfinite(r_raw) && r_raw > 0.0f ? r_raw * radius_scale : min_radius;
            radii[i] = fminf(fmaxf(r_scaled, min_radius), max_radius);

            float* nr = pca_normals + i * 3;
            float nx = nr[0];
            float ny = nr[1];
            float nz = nr[2];
            float n2 = nx * nx + ny * ny + nz * nz;

            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
            bool has_stored = false;
            if (stored_normals != nullptr) {
                sx = stored_normals[i * 3 + 0];
                sy = stored_normals[i * 3 + 1];
                sz = stored_normals[i * 3 + 2];
                const float s2 = sx * sx + sy * sy + sz * sz;
                if (isfinite(s2) && s2 > 0.0625f) {
                    const float inv_s = rsqrtf(s2);
                    sx *= inv_s;
                    sy *= inv_s;
                    sz *= inv_s;
                    has_stored = true;
                }
            }
            if (surfel_oriented != nullptr) {
                surfel_oriented[i] = has_stored ? 1u : 0u;
            }

            if (isfinite(n2) && n2 > 0.0625f) {
                const float inv = rsqrtf(n2);
                nx *= inv;
                ny *= inv;
                nz *= inv;
                // Orient clean kNN PCA normal consistently with viewpoint-oriented stored normal.
                if (has_stored && (nx * sx + ny * sy + nz * sz) < 0.0f) {
                    nx = -nx;
                    ny = -ny;
                    nz = -nz;
                }
                nr[0] = nx;
                nr[1] = ny;
                nr[2] = nz;
            } else if (has_stored) {
                nr[0] = sx;
                nr[1] = sy;
                nr[2] = sz;
            } else {
                nr[0] = 0.0f;
                nr[1] = 0.0f;
                nr[2] = 0.0f;
            }

            bool refl_anomalous = false;
            if (reflectivity != nullptr) {
                const float rv = reflectivity[i];
                if (isfinite(rv)) {
                    const float p_raw = (planarity != nullptr && isfinite(planarity[i])) ? planarity[i] : 0.0f;
                    const bool saturated_retro =
                        (retroreflector_threshold > 0.0f && rv >= retroreflector_threshold);
                    const bool zero_edge_ghost =
                        (rv <= 0.0f && zero_intensity_planarity_guard > 0.0f &&
                         p_raw < zero_intensity_planarity_guard);
                    if (saturated_retro || zero_edge_ghost) {
                        refl_anomalous = true;
                        if (planarity != nullptr && isfinite(planarity[i])) {
                            planarity[i] = fminf(planarity[i], 0.40f);
                        }
                    }
                }
            }

            float nw = 1.0f;
            if (refl_anomalous) {
                nw = 0.0f;
            } else if (min_planarity > 0.0f && planarity != nullptr) {
                const float p = planarity[i];
                if (!isfinite(p) || p <= min_planarity) {
                    nw = 0.0f;
                } else if (p < full_planarity && full_planarity > min_planarity) {
                    const float t = (p - min_planarity) / (full_planarity - min_planarity);
                    nw = t * t * (3.0f - 2.0f * t);
                }
            }
            normal_weights[i] = nw;
        }

        __global__ void clear_kernel(
            const ProjectorCameraParams cam,
            uint32_t* __restrict__ zbuf_u32,
            float* __restrict__ accum_w,
            float* __restrict__ accum_depth,
            float* __restrict__ accum_nrm_w,
            float* __restrict__ accum_nrm) {
            const size_t num_pixels = static_cast<size_t>(cam.width) * static_cast<size_t>(cam.height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            zbuf_u32[idx] = kFltMaxBits;
            accum_w[idx] = 0.0f;
            accum_depth[idx] = 0.0f;
            if (accum_nrm_w != nullptr && accum_nrm != nullptr) {
                accum_nrm_w[idx] = 0.0f;
                accum_nrm[idx] = 0.0f;
                accum_nrm[num_pixels + idx] = 0.0f;
                accum_nrm[2 * num_pixels + idx] = 0.0f;
            }
        }

        template <bool AccumPass, bool Direct>
        __global__ void surfel_splat_kernel(
            const float* __restrict__ positions,
            const float* __restrict__ normals,
            const float* __restrict__ normal_weights,
            const uint8_t* __restrict__ surfel_oriented,
            const float* __restrict__ radii,
            const uint8_t* __restrict__ point_solid,
            const size_t num_points,
            const float* __restrict__ w2c,
            const ProjectorCameraParams cam,
            uint32_t* __restrict__ zbuf_u32,
            uint32_t* __restrict__ zbuf_max_u32,
            uint32_t* __restrict__ zbuf_solid_u32,
            float* __restrict__ accum_w,
            float* __restrict__ accum_depth,
            float* __restrict__ accum_nrm_w,
            float* __restrict__ accum_nrm) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_points)
                return;
            const uint8_t pstate = (point_solid != nullptr) ? point_solid[i] : kSolidPlanarPos;
            if (pstate == kSolidTransient)
                return;

            const float px_w = positions[i * 3 + 0];
            const float py_w = positions[i * 3 + 1];
            const float pz_w = positions[i * 3 + 2];
            const float nx_w = normals[i * 3 + 0];
            const float ny_w = normals[i * 3 + 1];
            const float nz_w = normals[i * 3 + 2];
            if (nx_w * nx_w + ny_w * ny_w + nz_w * nz_w < 0.25f)
                return;

            // World-to-camera transform (row-major 4x4 matching Camera::world_view_transform).
            const float3 p_c = make_float3(
                w2c[0] * px_w + w2c[1] * py_w + w2c[2] * pz_w + w2c[3],
                w2c[4] * px_w + w2c[5] * py_w + w2c[6] * pz_w + w2c[7],
                w2c[8] * px_w + w2c[9] * py_w + w2c[10] * pz_w + w2c[11]);

            const float dist2_c = p_c.x * p_c.x + p_c.y * p_c.y + p_c.z * p_c.z;
            if (dist2_c < cam.min_depth * cam.min_depth || dist2_c > cam.max_depth * cam.max_depth)
                return;
            const float dist_c = sqrtf(dist2_c);

            float3 n_c = make_float3(
                w2c[0] * nx_w + w2c[1] * ny_w + w2c[2] * nz_w,
                w2c[4] * nx_w + w2c[5] * ny_w + w2c[6] * nz_w,
                w2c[8] * nx_w + w2c[9] * ny_w + w2c[10] * nz_w);
            float p_dot_n = p_c.x * n_c.x + p_c.y * n_c.y + p_c.z * n_c.z;
            const bool orig_front_facing = (p_dot_n <= 0.0f);
            const bool oriented = cam.oriented_normals && (surfel_oriented == nullptr || surfel_oriented[i] != 0u);
            if (!oriented && p_dot_n > 0.0f) {
                n_c = make_float3(-n_c.x, -n_c.y, -n_c.z);
                p_dot_n = -p_dot_n;
            }
            // Front-facing check: camera-facing normal satisfies dot(p_c, n_c) < 0.
            const float cos_view = -p_dot_n / dist_c;
            if (cos_view < cam.min_view_cos)
                return;

            float u = 0.0f, v = 0.0f;
            if (!project_camera_point(cam, p_c, u, v))
                return;

            const bool is_porous_pt = (pstate == kSolidPorous);
            // W1: cap porous point depth discs ONLY during training depth projection (porous_max_radius > 0),
            // never during conservative free-space carving sweeps; cap near points during Pass-2 pass-through.
            float r_world = radii[i] * cam.radius_mult;
            if (is_porous_pt && cam.porous_max_radius > 0.0f) {
                r_world = fminf(r_world, cam.porous_max_radius);
            }
            if (cam.near_max_radius > 0.0f && (cam.near_max_dist <= 0.0f || dist_c <= cam.near_max_dist)) {
                r_world = fminf(r_world, cam.near_max_radius);
            }
            const float r_world2 = r_world * r_world;
            const float f_eff = surfel_focal(cam, p_c, dist_c);
            const float proj_denom = (cam.model == static_cast<int>(::CameraModelType::PINHOLE))
                                         ? fmaxf(p_c.z, cam.min_depth)
                                         : dist_c;
            const int r_py = min(cam.max_splat_px, max(1, static_cast<int>(ceilf(f_eff * r_world / proj_denom))));
            const float cos_lat = cam.wrap_x ? equirect_cos_lat(p_c, dist_c) : 1.0f;
            const int r_px = cam.wrap_x
                                 ? equirect_x_radius(f_eff, r_world, proj_denom, cos_lat, cam.max_splat_px)
                                 : r_py;

            int x0 = static_cast<int>(floorf(u)) - r_px;
            int x1 = static_cast<int>(ceilf(u)) + r_px;
            if (!cam.wrap_x) {
                x0 = max(0, x0);
                x1 = min(cam.width - 1, x1);
            } else if (x1 - x0 + 1 >= cam.width) {
                x0 = 0;
                x1 = cam.width - 1;
            }
            const int y0 = max(0, static_cast<int>(floorf(v)) - r_py);
            const int y1 = min(cam.height - 1, static_cast<int>(ceilf(v)) + r_py);
            if (x0 > x1 || y0 > y1)
                return;

            const size_t num_pixels = static_cast<size_t>(cam.width) * static_cast<size_t>(cam.height);
            const float inv_r2 = 1.0f / fmaxf(r_world2, 1e-8f);
            // Gate normal supervision strictly on verified non-porous planar surfels (never needles/foliage).
            const float nrm_conf = is_porous_pt ? 0.0f : (normal_weights ? normal_weights[i] : 1.0f);

            for (int py = y0; py <= y1; ++py) {
                const size_t row_off = static_cast<size_t>(py) * static_cast<size_t>(cam.width);
                for (int px_raw = x0; px_raw <= x1; ++px_raw) {
                    const int px = cam.wrap_x ? wrap_col(px_raw, cam.width) : px_raw;
                    const size_t idx = row_off + static_cast<size_t>(px);
                    const float4 ray = compute_unit_camera_ray<Direct>(cam, px, py);
                    if (ray.w < 0.5f)
                        continue;

                    // Ray-plane intersection: (t * ray - p_c) . n_c = 0 => t = (p_c . n_c) / (ray . n_c).
                    const float denom = ray.x * n_c.x + ray.y * n_c.y + ray.z * n_c.z;
                    if (denom > -0.10f)
                        continue;
                    const float t = p_dot_n / denom;
                    if (!(t >= cam.min_depth && t <= cam.max_depth))
                        continue;

                    const float dx = t * ray.x - p_c.x;
                    const float dy = t * ray.y - p_c.y;
                    const float dz = t * ray.z - p_c.z;
                    const float d2_plane = dx * dx + dy * dy + dz * dz;
                    if (d2_plane > r_world2)
                        continue;

                    const float d_val = cam.use_radial_depth ? t : (t * ray.z);
                    if (!(d_val >= cam.min_depth && d_val <= cam.max_depth))
                        continue;

                    if constexpr (!AccumPass) {
                        const uint32_t d_bits = __float_as_uint(d_val);
                        atomicMin(&zbuf_u32[idx], d_bits);
                        const bool zbuf_front_ok =
                            !cam.zbuf_max_front_only ||
                            (surfel_oriented != nullptr && surfel_oriented[i] == 0u) ||
                            orig_front_facing;
                        if (zbuf_max_u32 != nullptr && zbuf_front_ok) {
                            atomicMax(&zbuf_max_u32[idx], d_bits);
                        }
                        if (zbuf_solid_u32 != nullptr && !is_porous_pt) {
                            atomicMin(&zbuf_solid_u32[idx], d_bits);
                        }
                    } else {
                        const uint32_t z_bits = zbuf_u32[idx];
                        if (z_bits == kFltMaxBits)
                            continue;
                        const float z_front = __uint_as_float(z_bits);
                        const float tol = fmaxf(0.05f, 0.025f * z_front);
                        if (d_val > z_front + tol)
                            continue;

                        const float w = expf(-2.0f * d2_plane * inv_r2) * fmaxf(-denom, 0.1f);
                        atomicAdd(&accum_w[idx], w);
                        atomicAdd(&accum_depth[idx], w * d_val);
                        if (accum_nrm_w != nullptr && accum_nrm != nullptr && nrm_conf > 1e-4f) {
                            const float wn = w * nrm_conf;
                            atomicAdd(&accum_nrm_w[idx], wn);
                            atomicAdd(&accum_nrm[idx], wn * n_c.x);
                            atomicAdd(&accum_nrm[num_pixels + idx], wn * n_c.y);
                            atomicAdd(&accum_nrm[2 * num_pixels + idx], wn * n_c.z);
                        }
                    }
                }
            }
        }

        __global__ void finalize_surfel_maps_kernel(
            const uint32_t* __restrict__ zbuf_u32,
            const float* __restrict__ accum_w,
            const float* __restrict__ accum_depth,
            const float* __restrict__ accum_nrm_w,
            const float* __restrict__ accum_nrm,
            float* __restrict__ depth_out,
            float* __restrict__ normal_out,
            float* __restrict__ normal_conf_out,
            const int width,
            const int height,
            const int erosion_px,
            const float f_eff,
            const bool wrap_x) {
            const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            const float w = accum_w[idx];
            if (w > 1e-6f) {
                // Depth-aware 8-direction silhouette erosion on measured depth jumps plus open-sky
                // boundary erosion (>= 2px empty run) so foreground column/roof surfel disks never
                // bleed depth onto background archways or sky edges.
                const uint32_t z_bits = zbuf_u32[idx];
                if (z_bits != kFltMaxBits && erosion_px > 0) {
                    const float z_here = __uint_as_float(z_bits);
                    const int px = static_cast<int>(idx % static_cast<size_t>(width));
                    const int py = static_cast<int>(idx / static_cast<size_t>(width));
                    const auto is_empty = [&](int nx, const int ny) -> bool {
                        if (ny < 0 || ny >= height)
                            return false;
                        if (wrap_x) {
                            nx = wrap_col(nx, width);
                        } else if (nx < 0 || nx >= width) {
                            return false;
                        }
                        return zbuf_u32[static_cast<size_t>(ny) * static_cast<size_t>(width) +
                                        static_cast<size_t>(nx)] == kFltMaxBits;
                    };
                    const auto is_jump = [&](int nx, const int ny) -> bool {
                        if (ny < 0 || ny >= height)
                            return false;
                        if (wrap_x) {
                            nx = wrap_col(nx, width);
                        } else if (nx < 0 || nx >= width) {
                            return false;
                        }
                        const uint32_t nb_bits =
                            zbuf_u32[static_cast<size_t>(ny) * static_cast<size_t>(width) + static_cast<size_t>(nx)];
                        if (nb_bits == kFltMaxBits)
                            return false;
                        const float z_nb = __uint_as_float(nb_bits);
                        const float jump_tol = fmaxf(0.18f, 0.09f * fminf(z_here, z_nb));
                        // One-sided erosion: erode foreground edge pixels next to a farther background
                        // (preventing foreground disk depth bleed), while preserving true far background
                        // depth right beside column/ledge silhouettes so depth loss crushes fringe floaters.
                        return (z_nb - z_here) > jump_tol;
                    };
                    const int jump_r = min(
                        6, max(erosion_px, static_cast<int>(ceilf(0.018f * f_eff / fmaxf(z_here, 0.5f)))));
                    const int diag_r = max(1, (jump_r * 7 + 5) / 10);
                    bool near_jump = false;
                    for (int d = 1; d <= jump_r; ++d) {
                        if (is_jump(px - d, py) || is_jump(px + d, py) ||
                            is_jump(px, py - d) || is_jump(px, py + d)) {
                            near_jump = true;
                            break;
                        }
                        if (d <= diag_r &&
                            (is_jump(px - d, py - d) || is_jump(px + d, py - d) ||
                             is_jump(px - d, py + d) || is_jump(px + d, py + d))) {
                            near_jump = true;
                            break;
                        }
                    }
                    if (!near_jump) {
                        const int sky_r = min(3, max(1, erosion_px));
                        for (int d = 1; d <= sky_r; ++d) {
                            if ((is_empty(px - d, py) && is_empty(px - d - 1, py)) ||
                                (is_empty(px + d, py) && is_empty(px + d + 1, py)) ||
                                (is_empty(px, py - d) && is_empty(px, py - d - 1)) ||
                                (is_empty(px, py + d) && is_empty(px, py + d + 1))) {
                                near_jump = true;
                                break;
                            }
                        }
                    }
                    if (near_jump) {
                        depth_out[idx] = 0.0f;
                        if (normal_out != nullptr) {
                            normal_out[idx] = 0.0f;
                            normal_out[num_pixels + idx] = 0.0f;
                            normal_out[2 * num_pixels + idx] = 0.0f;
                        }
                        if (normal_conf_out != nullptr)
                            normal_conf_out[idx] = 0.0f;
                        return;
                    }
                }

                depth_out[idx] = accum_depth[idx] / w;
                if (normal_out == nullptr && normal_conf_out == nullptr) {
                    return;
                }
                const float wn = (accum_nrm_w != nullptr) ? accum_nrm_w[idx] : 0.0f;
                if (wn > 1e-6f && accum_nrm != nullptr) {
                    const float nx = accum_nrm[idx];
                    const float ny = accum_nrm[num_pixels + idx];
                    const float nz = accum_nrm[2 * num_pixels + idx];
                    const float n2 = nx * nx + ny * ny + nz * nz;
                    if (n2 > 1e-12f) {
                        const float norm_n = sqrtf(n2);
                        const float inv = 1.0f / norm_n;
                        if (normal_out != nullptr) {
                            normal_out[idx] = nx * inv;
                            normal_out[num_pixels + idx] = ny * inv;
                            normal_out[2 * num_pixels + idx] = nz * inv;
                        }
                        if (normal_conf_out != nullptr)
                            normal_conf_out[idx] = fminf(norm_n / w, 1.0f);
                        return;
                    }
                }
                if (normal_out != nullptr) {
                    normal_out[idx] = 0.0f;
                    normal_out[num_pixels + idx] = 0.0f;
                    normal_out[2 * num_pixels + idx] = 0.0f;
                }
                if (normal_conf_out != nullptr)
                    normal_conf_out[idx] = 0.0f;
            } else {
                depth_out[idx] = 0.0f;
                if (normal_out != nullptr) {
                    normal_out[idx] = 0.0f;
                    normal_out[num_pixels + idx] = 0.0f;
                    normal_out[2 * num_pixels + idx] = 0.0f;
                }
                if (normal_conf_out != nullptr)
                    normal_conf_out[idx] = 0.0f;
            }
        }

        // Angle-free, planarity-free LiDAR disc coverage pass for foreground-vs-sky classification:
        // marks every pixel hit by any LiDAR point (including grazing walls, curbs, and far facades)
        // using a tight 0.60 * radius disc so rooflines never bloat into open sky.
        __global__ void splat_fg_coverage_kernel(
            const float* __restrict__ positions,
            const float* __restrict__ radii,
            const size_t num_points,
            const float* __restrict__ w2c,
            const ProjectorCameraParams cam,
            uint8_t* __restrict__ cov_raw) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_points)
                return;

            const float px_w = positions[i * 3 + 0];
            const float py_w = positions[i * 3 + 1];
            const float pz_w = positions[i * 3 + 2];
            const float3 p_c = make_float3(
                w2c[0] * px_w + w2c[1] * py_w + w2c[2] * pz_w + w2c[3],
                w2c[4] * px_w + w2c[5] * py_w + w2c[6] * pz_w + w2c[7],
                w2c[8] * px_w + w2c[9] * py_w + w2c[10] * pz_w + w2c[11]);

            const float dist2_c = p_c.x * p_c.x + p_c.y * p_c.y + p_c.z * p_c.z;
            if (dist2_c < cam.min_depth * cam.min_depth || dist2_c > cam.max_depth * cam.max_depth)
                return;
            const float dist_c = sqrtf(dist2_c);

            float u = 0.0f, v = 0.0f;
            if (!project_camera_point(cam, p_c, u, v))
                return;

            const float r_world = fminf(fmaxf(0.55f * radii[i], 0.015f), 0.10f);
            const float proj_denom = (cam.model == static_cast<int>(::CameraModelType::PINHOLE))
                                         ? fmaxf(p_c.z, cam.min_depth)
                                         : dist_c;
            const int r_px = min(24, max(1, static_cast<int>(ceilf(surfel_focal(cam, p_c, dist_c) * r_world / proj_denom))));
            const int cx = static_cast<int>(floorf(u));
            const int cy = static_cast<int>(floorf(v));
            const int x0 = max(0, cx - r_px);
            const int x1 = min(cam.width - 1, cx + r_px);
            const int y0 = max(0, cy - r_px);
            const int y1 = min(cam.height - 1, cy + r_px);
            if (x0 > x1 || y0 > y1)
                return;

            const float r2 = static_cast<float>(r_px * r_px);
            for (int py = y0; py <= y1; ++py) {
                const float dy = static_cast<float>(py) + 0.5f - v;
                const size_t row_off = static_cast<size_t>(py) * static_cast<size_t>(cam.width);
                for (int px = x0; px <= x1; ++px) {
                    const float dx = static_cast<float>(px) + 0.5f - u;
                    if (dx * dx + dy * dy <= r2) {
                        cov_raw[row_off + static_cast<size_t>(px)] = 1u;
                    }
                }
            }
        }

        // Separable 1D morphological filter: H+V dilate (r=3) closes internal <=6px LiDAR scanline gaps
        // inside walls/facades, then H+V erode (r=8) pulls outer silhouettes 5px strictly INSIDE rooflines,
        // spires, and branches so 0% of open sky ever receives random background (zero white roof halo!).
        template <bool Horizontal, bool Dilate, int Radius>
        __global__ void morph_u8_1d_kernel(
            const uint8_t* __restrict__ src,
            uint8_t* __restrict__ dst,
            const int width,
            const int height) {
            const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            const int px = static_cast<int>(idx % static_cast<size_t>(width));
            const int py = static_cast<int>(idx / static_cast<size_t>(width));
            if constexpr (Dilate) {
                uint8_t hit = 0u;
                if constexpr (Horizontal) {
                    const int x0 = max(0, px - Radius);
                    const int x1 = min(width - 1, px + Radius);
                    const size_t row = static_cast<size_t>(py) * static_cast<size_t>(width);
                    for (int nx = x0; nx <= x1; ++nx) {
                        if (src[row + static_cast<size_t>(nx)] != 0u) {
                            hit = 1u;
                            break;
                        }
                    }
                } else {
                    const int y0 = max(0, py - Radius);
                    const int y1 = min(height - 1, py + Radius);
                    for (int ny = y0; ny <= y1; ++ny) {
                        if (src[static_cast<size_t>(ny) * static_cast<size_t>(width) + static_cast<size_t>(px)] != 0u) {
                            hit = 1u;
                            break;
                        }
                    }
                }
                dst[idx] = hit;
            } else {
                uint8_t all = 1u;
                if constexpr (Horizontal) {
                    const int x0 = max(0, px - Radius);
                    const int x1 = min(width - 1, px + Radius);
                    const size_t row = static_cast<size_t>(py) * static_cast<size_t>(width);
                    for (int nx = x0; nx <= x1; ++nx) {
                        if (src[row + static_cast<size_t>(nx)] == 0u) {
                            all = 0u;
                            break;
                        }
                    }
                } else {
                    const int y0 = max(0, py - Radius);
                    const int y1 = min(height - 1, py + Radius);
                    for (int ny = y0; ny <= y1; ++ny) {
                        if (src[static_cast<size_t>(ny) * static_cast<size_t>(width) + static_cast<size_t>(px)] == 0u) {
                            all = 0u;
                            break;
                        }
                    }
                }
                dst[idx] = all;
            }
        }

        // Final vertical erosion pass (radius=8 -> net -5px inward safety margin from outer sky silhouettes)
        // + below-horizon classification: outputs 255 for foreground (interior closed LiDAR coverage OR
        // below horizontal plane elev_sin <= -0.02) and 0 for open sky (above horizon with no LiDAR).
        __global__ void erode_v_and_horizon_fg_mask_kernel(
            const uint8_t* __restrict__ cov_h_eroded,
            const float* __restrict__ w2c,
            const ProjectorCameraParams cam,
            const float up_x,
            const float up_y,
            const float up_z,
            kernels::PhotoCHW photo_chw,
            uint8_t* __restrict__ fg_mask_out) {
            const size_t num_pixels = static_cast<size_t>(cam.width) * static_cast<size_t>(cam.height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            const int px = static_cast<int>(idx % static_cast<size_t>(cam.width));
            const int py = static_cast<int>(idx / static_cast<size_t>(cam.width));

            bool closed_cov = (cov_h_eroded[idx] != 0u);
            if (closed_cov) {
                const int y0 = max(0, py - 10);
                const int y1 = min(cam.height - 1, py + 10);
                for (int ny = y0; ny <= y1; ++ny) {
                    if (cov_h_eroded[static_cast<size_t>(ny) * static_cast<size_t>(cam.width) +
                                     static_cast<size_t>(px)] == 0u) {
                        closed_cov = false;
                        break;
                    }
                }
            }
            if (closed_cov) {
                fg_mask_out[idx] = 255u;
                return;
            }
            const float4 rc = compute_unit_camera_ray(cam, px, py);
            if (rc.w < 0.5f) {
                fg_mask_out[idx] = 255u;
                return;
            }
            const float dw_x = w2c[0] * rc.x + w2c[4] * rc.y + w2c[8] * rc.z;
            const float dw_y = w2c[1] * rc.x + w2c[5] * rc.y + w2c[9] * rc.z;
            const float dw_z = w2c[2] * rc.x + w2c[6] * rc.y + w2c[10] * rc.z;
            const float elev_sin = dw_x * up_x + dw_y * up_y + dw_z * up_z;
            if (elev_sin <= -0.02f) {
                fg_mask_out[idx] = 255u;
                return;
            }
            fg_mask_out[idx] = photo_is_sky_like(photo_chw, cam.width, cam.height, px, py) ? 0u : 255u;
        }

        __global__ void build_solid_only_sky_mask_kernel(
            const float* __restrict__ solid_depth,
            const uint8_t* __restrict__ fg_render_mask,
            const uint8_t* __restrict__ /*behind_porous_mask*/,
            uint8_t* __restrict__ out_mask,
            const size_t num_pixels) {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            // Any pixel with measured SOLID depth (even behind porous ivy/foliage) cannot see open sky:
            // seal over random background so walls behind ivy stay watertight instead of showing sky holes.
            const bool solid_clean = (solid_depth != nullptr && solid_depth[idx] > 0.25f);
            const bool enclosed_hole = (fg_render_mask != nullptr && fg_render_mask[idx] == 254u);
            out_mask[idx] = (solid_clean || enclosed_hole) ? 255u : 0u;
        }

        __global__ void build_foreground_seal_mask_kernel(
            const float* __restrict__ solid_depth,
            const uint8_t* __restrict__ fg_render_mask,
            const uint8_t* __restrict__ fg_bwd_mask,
            uint8_t* __restrict__ out_seal_mask,
            float* __restrict__ out_seal_depth,
            const int width,
            const int height) {
            const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            const int px = static_cast<int>(idx % static_cast<size_t>(width));
            const int py = static_cast<int>(idx / static_cast<size_t>(width));

            const float sd = (solid_depth != nullptr) ? solid_depth[idx] : 0.0f;
            const bool solid_clean = (isfinite(sd) && sd > 0.25f);
            const uint8_t fg = (fg_render_mask != nullptr) ? fg_render_mask[idx] : 0u;
            const bool enclosed_hole = (fg == 254u);

            bool fg_eroded = false;
            if (!solid_clean && !enclosed_hole && fg >= 254u && fg_render_mask != nullptr) {
                fg_eroded = true;
                const int y0 = max(0, py - 2);
                const int y1 = min(height - 1, py + 2);
                const int x0 = max(0, px - 2);
                const int x1 = min(width - 1, px + 2);
                for (int ny = y0; ny <= y1 && fg_eroded; ++ny) {
                    const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(width);
                    for (int nx = x0; nx <= x1; ++nx) {
                        if (fg_render_mask[row + static_cast<size_t>(nx)] == 0u) {
                            fg_eroded = false;
                            break;
                        }
                    }
                }
            }

            const bool seal = solid_clean || enclosed_hole || fg_eroded;
            out_seal_mask[idx] = seal ? 255u : 0u;
            if (out_seal_depth != nullptr) {
                if (solid_clean) {
                    out_seal_depth[idx] = sd;
                } else if (seal) {
                    out_seal_depth[idx] = -1.0f;
                } else if (fg_bwd_mask != nullptr && fg_bwd_mask[idx] == 0u) {
                    bool open_sky_eroded = true;
                    const int y0 = max(0, py - 2);
                    const int y1 = min(height - 1, py + 2);
                    const int x0 = max(0, px - 2);
                    const int x1 = min(width - 1, px + 2);
                    for (int ny = y0; ny <= y1 && open_sky_eroded; ++ny) {
                        const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(width);
                        for (int nx = x0; nx <= x1; ++nx) {
                            if (fg_bwd_mask[row + static_cast<size_t>(nx)] != 0u) {
                                open_sky_eroded = false;
                                break;
                            }
                        }
                    }
                    out_seal_depth[idx] = open_sky_eroded ? -2.0f : 0.0f;
                } else {
                    out_seal_depth[idx] = 0.0f;
                }
            }
        }

        __global__ void add_solid_hole_error_boost_kernel(
            const float* __restrict__ alpha,
            const float* __restrict__ solid_depth,
            const uint8_t* __restrict__ fg_render_mask,
            const float* __restrict__ valid_mask,
            const float* __restrict__ roi_weight,
            float* __restrict__ error_map,
            const size_t num_pixels,
            const float gamma) {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            float w = 1.0f;
            if (valid_mask != nullptr) {
                const float vm = valid_mask[idx];
                if (!isfinite(vm) || !(vm > 0.0f))
                    return;
                w *= vm;
            }
            if (roi_weight != nullptr) {
                const float rw = roi_weight[idx];
                if (!isfinite(rw) || !(rw > 0.0f))
                    return;
                w *= rw;
            }
            const float sd = (solid_depth != nullptr) ? solid_depth[idx] : 0.0f;
            const bool is_solid =
                (isfinite(sd) && (sd > 0.25f || (sd < -0.5f && sd > -1.5f))) ||
                (fg_render_mask != nullptr && fg_render_mask[idx] == 254u);
            if (!is_solid)
                return;
            const float a = alpha[idx];
            if (!isfinite(a) || a >= 0.995f)
                return;
            const float t = fminf(1.0f, fmaxf(0.0f, 1.0f - a));
            error_map[idx] += w * gamma * t;
        }

        __global__ void clear_zbuf_kernel(
            const ProjectorCameraParams cam,
            uint32_t* __restrict__ zbuf_u32,
            uint32_t* __restrict__ zbuf_max_u32 = nullptr,
            uint32_t* __restrict__ zbuf_solid_u32 = nullptr) {
            const size_t num_pixels = static_cast<size_t>(cam.width) * static_cast<size_t>(cam.height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            zbuf_u32[idx] = kFltMaxBits;
            if (zbuf_max_u32 != nullptr) {
                zbuf_max_u32[idx] = 0u;
            }
            if (zbuf_solid_u32 != nullptr) {
                zbuf_solid_u32[idx] = kFltMaxBits;
            }
        }

        __global__ void finalize_zbuf_depth_kernel(
            const uint32_t* __restrict__ zbuf_u32,
            float* __restrict__ depth_out,
            const size_t num_pixels,
            const uint32_t* __restrict__ zbuf_max_u32 = nullptr,
            float* __restrict__ max_depth_out = nullptr,
            const uint32_t* __restrict__ zbuf_solid_u32 = nullptr,
            float* __restrict__ solid_depth_out = nullptr) {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            const uint32_t bits = zbuf_u32[idx];
            depth_out[idx] = (bits == kFltMaxBits) ? 0.0f : __uint_as_float(bits);
            if (zbuf_max_u32 != nullptr && max_depth_out != nullptr) {
                const uint32_t mbits = zbuf_max_u32[idx];
                max_depth_out[idx] = (mbits == 0u) ? 0.0f : __uint_as_float(mbits);
            }
            if (zbuf_solid_u32 != nullptr && solid_depth_out != nullptr) {
                const uint32_t sbits = zbuf_solid_u32[idx];
                solid_depth_out[idx] = (sbits == kFltMaxBits) ? 0.0f : __uint_as_float(sbits);
            }
        }

    } // namespace

    namespace lidar_detail {

        void launch_project_depth_zbuf(
            const float* positions,
            const float* normals,
            const float* radii,
            const uint8_t* point_solid,
            const size_t count,
            const float* w2c,
            const ProjectorCameraParams& cp,
            uint32_t* zbuf_u32,
            float* depth_out,
            cudaStream_t stream) {
            const size_t num_pixels = static_cast<size_t>(cp.width) * static_cast<size_t>(cp.height);
            const int pixel_blocks = static_cast<int>((num_pixels + kThreads - 1) / kThreads);
            const int point_blocks = static_cast<int>((count + kThreads - 1) / kThreads);
            clear_zbuf_kernel<<<pixel_blocks, kThreads, 0, stream>>>(cp, zbuf_u32);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.zbuf_clear");
            const auto zpass = direct_rays(cp) ? surfel_splat_kernel<false, true> : surfel_splat_kernel<false, false>;
            zpass<<<point_blocks, kThreads, 0, stream>>>(
                positions, normals, nullptr, nullptr, radii, point_solid, count, w2c, cp,
                zbuf_u32, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.zbuf_splat");
            finalize_zbuf_depth_kernel<<<pixel_blocks, kThreads, 0, stream>>>(zbuf_u32, depth_out, num_pixels);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.zbuf_finalize");
        }

    } // namespace lidar_detail

    int LidarPriorProjector::scaled_max_splat_px(const int base_max_splat_px, const float f_eff) noexcept {
        const int base = std::max(1, base_max_splat_px);
        if (!std::isfinite(f_eff) || f_eff <= 0.0f) {
            return base;
        }
        const int scaled = static_cast<int>(std::lround(static_cast<float>(base) * (f_eff / 444.0f)));
        return std::clamp(scaled, base, 32);
    }

    int LidarPriorProjector::scaled_erosion_px(const float f_eff) noexcept {
        return (std::isfinite(f_eff) && f_eff >= 700.0f) ? 2 : 1;
    }

    bool LidarPriorProjector::initialize(const core::Tensor& means,
                                         const core::Tensor& normals,
                                         const Config& config,
                                         const core::Tensor& reflectivity) {
        count_ = 0;
        oriented_normals_ = false;
        reflectivity_ = core::Tensor{};
        config_ = config;
        if (!means.is_valid() || means.ndim() != 2 || means.shape()[1] != 3 || means.shape()[0] < 3) {
            return false;
        }

        const size_t n = means.shape()[0];
        positions_ = (means.device() == core::Device::CUDA && means.dtype() == core::DataType::Float32)
                         ? means.clone().contiguous()
                         : means.to(core::DataType::Float32).cuda().contiguous();

        core::Tensor stored_normals;
        if (normals.is_valid() && normals.ndim() == 2 && normals.shape()[0] == n && normals.shape()[1] == 3) {
            stored_normals = (normals.device() == core::Device::CUDA && normals.dtype() == core::DataType::Float32)
                                 ? normals.contiguous()
                                 : normals.to(core::DataType::Float32).cuda().contiguous();
            oriented_normals_ = true;
        }

        if (reflectivity.is_valid() &&
            ((reflectivity.ndim() == 1 && reflectivity.shape()[0] == n) ||
             (reflectivity.ndim() == 2 && reflectivity.shape()[0] == n && reflectivity.shape()[1] == 1))) {
            core::Tensor refl_dev = (reflectivity.device() == core::Device::CUDA &&
                                     reflectivity.dtype() == core::DataType::Float32)
                                        ? reflectivity.clone().contiguous()
                                        : reflectivity.to(core::DataType::Float32).cuda().contiguous();
            if (refl_dev.ndim() == 2)
                refl_dev = refl_dev.squeeze(1).contiguous();
            // Activate the reflectivity guard only when the stream actually carries non-zero returns.
            if (refl_dev.gt(0.0f).to(core::DataType::Float32).mean().item() > 0.0f) {
                reflectivity_ = std::move(refl_dev);
            }
        }

        normals_ = core::Tensor::empty({n, 3}, core::Device::CUDA, core::DataType::Float32);
        planarity_ = core::Tensor::empty({n}, core::Device::CUDA, core::DataType::Float32);
        core::Tensor linearity = core::Tensor::empty({n}, core::Device::CUDA, core::DataType::Float32);
        core::Tensor major_axis = core::Tensor::empty({n, 3}, core::Device::CUDA, core::DataType::Float32);
        core::cuda::estimate_knn_normals(positions_, normals_, &planarity_, &linearity, &major_axis);

        normal_weights_ = core::Tensor::empty({n}, core::Device::CUDA, core::DataType::Float32);
        surfel_oriented_ = core::Tensor::empty({n}, core::Device::CUDA, core::DataType::UInt8);
        radii_ = core::Tensor::empty({n}, core::Device::CUDA, core::DataType::Float32);
        core::cuda::mean_knn_distances(positions_, radii_);

        const cudaStream_t stream = positions_.stream();
        const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
        prepare_surfels_kernel<<<blocks, kThreads, 0, stream>>>(
            stored_normals.is_valid() ? stored_normals.ptr<float>() : nullptr,
            reflectivity_.is_valid() ? reflectivity_.ptr<float>() : nullptr,
            normals_.ptr<float>(),
            planarity_.ptr<float>(),
            normal_weights_.ptr<float>(),
            surfel_oriented_.ptr<uint8_t>(),
            radii_.ptr<float>(),
            n,
            config_.radius_scale,
            config_.min_radius,
            config_.max_radius,
            config_.min_planarity,
            config_.full_planarity,
            config_.retroreflector_threshold,
            config_.zero_intensity_planarity_guard);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.init");
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));

        count_ = n;
        build_support_shell(stream, linearity, major_axis);
        const float planar_frac = normal_weights_.gt(0.0f).to(core::DataType::Float32).mean().item();
        LOG_INFO("LiDAR prior projector initialized: %zu surfels (oriented=%d, refl=%d, planar=%.1f%%, radius=[%.3f, %.3f]m, shell_voxels=[%.2f, %.2f]m, fine_cells=%zu, coarse_cells=%zu)",
                 count_, oriented_normals_ ? 1 : 0, reflectivity_.is_valid() ? 1 : 0, planar_frac * 100.0f,
                 config_.min_radius, config_.max_radius, fine_voxel_size_, coarse_voxel_size_,
                 num_fine_surfels_, num_coarse_surfels_);
        return true;
    }

    void LidarPriorProjector::ensure_sweep_buffers(const int width, const int height, const cudaStream_t stream) {
        const size_t w = static_cast<size_t>(width);
        const size_t h = static_cast<size_t>(height);
        const size_t num_pixels = w * h;
        const auto valid_2d = [&](const core::Tensor& t) {
            return t.is_valid() && t.ndim() == 2 && t.shape()[0] == h && t.shape()[1] == w;
        };
        const bool ready =
            sweep_w_ == width && sweep_h_ == height &&
            sweep_zbuf_u32_.is_valid() && sweep_zbuf_u32_.numel() == num_pixels &&
            sweep_zbuf_max_u32_.is_valid() && sweep_zbuf_max_u32_.numel() == num_pixels &&
            sweep_zbuf_solid_u32_.is_valid() && sweep_zbuf_solid_u32_.numel() == num_pixels &&
            valid_2d(sweep_depth_) && valid_2d(sweep_max_depth_) && valid_2d(sweep_solid_depth_);
        if (!ready) {
            // Release prior storage first so dimensions and buffers stay coherent on partial OOM.
            release_sweep_buffers();
            auto zbuf = core::Tensor::empty({num_pixels}, core::Device::CUDA, core::DataType::Int32);
            auto zbuf_max = core::Tensor::empty({num_pixels}, core::Device::CUDA, core::DataType::Int32);
            auto zbuf_solid = core::Tensor::empty({num_pixels}, core::Device::CUDA, core::DataType::Int32);
            auto depth = core::Tensor::empty({h, w}, core::Device::CUDA, core::DataType::Float32);
            auto max_depth = core::Tensor::empty({h, w}, core::Device::CUDA, core::DataType::Float32);
            auto solid_depth = core::Tensor::empty({h, w}, core::Device::CUDA, core::DataType::Float32);
            if (!zbuf.is_valid() || !zbuf_max.is_valid() || !zbuf_solid.is_valid() ||
                !depth.is_valid() || !max_depth.is_valid() || !solid_depth.is_valid()) {
                throw std::bad_alloc();
            }
            sweep_zbuf_u32_ = std::move(zbuf);
            sweep_zbuf_max_u32_ = std::move(zbuf_max);
            sweep_zbuf_solid_u32_ = std::move(zbuf_solid);
            sweep_depth_ = std::move(depth);
            sweep_max_depth_ = std::move(max_depth);
            sweep_solid_depth_ = std::move(solid_depth);
            sweep_w_ = width;
            sweep_h_ = height;
        }
        sweep_zbuf_u32_.set_stream(stream);
        sweep_zbuf_max_u32_.set_stream(stream);
        sweep_zbuf_solid_u32_.set_stream(stream);
        sweep_depth_.set_stream(stream);
        sweep_max_depth_.set_stream(stream);
        sweep_solid_depth_.set_stream(stream);
    }

    void LidarPriorProjector::release_sweep_buffers() {
        sweep_zbuf_u32_ = {};
        sweep_zbuf_max_u32_ = {};
        sweep_zbuf_solid_u32_ = {};
        sweep_depth_ = {};
        sweep_max_depth_ = {};
        sweep_solid_depth_ = {};
        sweep_w_ = 0;
        sweep_h_ = 0;
    }

    void LidarPriorProjector::release_freespace_buffers() {
        fs_violations_ = {};
        fs_surface_hit_ = {};
        fs_occluded_ = {};
        fs_open_ = {};
        fs_virt_violations_ = {};
        fs_lobe_violations_ = {};
    }

    core::Tensor LidarPriorProjector::borrow_projection_scratch(const size_t offset_floats,
                                                                const core::TensorShape& shape,
                                                                cudaStream_t stream) {
        const size_t needed = shape.elements();
        if (needed == 0 || !projection_scratch_.is_valid() ||
            projection_scratch_.dtype() != core::DataType::Float32 ||
            offset_floats > projection_scratch_.numel() ||
            needed > projection_scratch_.numel() - offset_floats) {
            return {};
        }
        stream = stream ? stream : core::getCurrentCUDAStream();
        projection_scratch_.set_stream(stream);
        auto view = projection_scratch_.slice(0, offset_floats, offset_floats + needed).reshape(shape);
        view.set_stream(stream);
        return view;
    }

    float* LidarPriorProjector::ensure_work_buffers(const int width, const int height, const cudaStream_t stream) {
        // Z (1), then either six accumulation planes or
        // four solid-label planes and a byte barrier. Coverage uses two byte planes alone.
        const size_t words = 7 * static_cast<size_t>(width) * height;
        if (projection_scratch_.numel() < words) {
            projection_scratch_ = {};
            projection_scratch_ = core::Tensor::empty_exact({words}, core::DataType::Float32);
        }
        // Rehoming bridges the previous stream before the next write, even on a size hit.
        projection_scratch_.set_stream(stream);
        return projection_scratch_.ptr<float>();
    }

    void LidarPriorProjector::ensure_freespace_buffers(const size_t num_splats, const cudaStream_t stream) {
        const bool ready =
            fs_violations_.is_valid() && fs_violations_.numel() == num_splats &&
            fs_surface_hit_.is_valid() && fs_surface_hit_.numel() == num_splats &&
            fs_occluded_.is_valid() && fs_occluded_.numel() == num_splats &&
            fs_open_.is_valid() && fs_open_.numel() == num_splats &&
            fs_virt_violations_.is_valid() && fs_virt_violations_.numel() == num_splats &&
            fs_lobe_violations_.is_valid() && fs_lobe_violations_.numel() == num_splats &&
            fs_count_dev_.is_valid() && fs_count_dev_.numel() >= 8;
        if (!ready) {
            release_freespace_buffers();
            auto violations = core::Tensor::zeros({num_splats}, core::Device::CUDA, core::DataType::Int32);
            auto surface_hit = core::Tensor::zeros({num_splats}, core::Device::CUDA, core::DataType::Int32);
            auto occluded = core::Tensor::zeros({num_splats}, core::Device::CUDA, core::DataType::Int32);
            auto open = core::Tensor::zeros({num_splats}, core::Device::CUDA, core::DataType::Int32);
            auto virt_violations = core::Tensor::zeros({num_splats}, core::Device::CUDA, core::DataType::Int32);
            auto lobe_violations = core::Tensor::zeros({num_splats}, core::Device::CUDA, core::DataType::Int32);
            core::Tensor count_dev =
                (fs_count_dev_.is_valid() && fs_count_dev_.numel() >= 8)
                    ? fs_count_dev_
                    : core::Tensor::zeros({8}, core::Device::CUDA, core::DataType::Int32);
            if (!violations.is_valid() || !surface_hit.is_valid() || !occluded.is_valid() ||
                !open.is_valid() || !virt_violations.is_valid() || !lobe_violations.is_valid() ||
                !count_dev.is_valid()) {
                throw std::bad_alloc();
            }
            fs_violations_ = std::move(violations);
            fs_surface_hit_ = std::move(surface_hit);
            fs_occluded_ = std::move(occluded);
            fs_open_ = std::move(open);
            fs_virt_violations_ = std::move(virt_violations);
            fs_lobe_violations_ = std::move(lobe_violations);
            fs_count_dev_ = std::move(count_dev);
        }
        fs_violations_.set_stream(stream);
        fs_surface_hit_.set_stream(stream);
        fs_occluded_.set_stream(stream);
        fs_open_.set_stream(stream);
        fs_virt_violations_.set_stream(stream);
        fs_lobe_violations_.set_stream(stream);
        fs_count_dev_.set_stream(stream);
    }

    bool LidarPriorProjector::project(const core::Camera& cam,
                                      const int width,
                                      const int height,
                                      core::Tensor& depth_out,
                                      core::Tensor* normal_out,
                                      cudaStream_t stream,
                                      const int tile_x_offset,
                                      const int tile_y_offset,
                                      const int full_width,
                                      const int full_height,
                                      core::Tensor* normal_confidence_out) {
        if (count_ == 0 || width <= 0 || height <= 0)
            return false;
        const float* w2c = cam.world_view_transform_ptr();
        if (w2c == nullptr)
            return false;

        stream = stream ? stream : core::getCurrentCUDAStream();
        auto* scratch = ensure_work_buffers(width, height, stream);

        const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        if (!depth_out.is_valid() || depth_out.ndim() != 2 ||
            depth_out.shape()[0] != static_cast<size_t>(height) ||
            depth_out.shape()[1] != static_cast<size_t>(width)) {
            depth_out = core::Tensor::empty(
                {static_cast<size_t>(height), static_cast<size_t>(width)},
                core::Device::CUDA, core::DataType::Float32);
        }
        depth_out.set_stream(stream);

        float* normal_out_ptr = nullptr;
        if (normal_out != nullptr) {
            if (!normal_out->is_valid() || normal_out->ndim() != 3 ||
                normal_out->shape()[0] != 3 ||
                normal_out->shape()[1] != static_cast<size_t>(height) ||
                normal_out->shape()[2] != static_cast<size_t>(width)) {
                *normal_out = core::Tensor::empty(
                    {3, static_cast<size_t>(height), static_cast<size_t>(width)},
                    core::Device::CUDA, core::DataType::Float32);
            }
            normal_out->set_stream(stream);
            normal_out_ptr = normal_out->ptr<float>();
        }

        float* normal_conf_ptr = nullptr;
        if (normal_confidence_out != nullptr) {
            if (!normal_confidence_out->is_valid() || normal_confidence_out->ndim() != 2 ||
                normal_confidence_out->shape()[0] != static_cast<size_t>(height) ||
                normal_confidence_out->shape()[1] != static_cast<size_t>(width)) {
                *normal_confidence_out = core::Tensor::empty(
                    {static_cast<size_t>(height), static_cast<size_t>(width)},
                    core::Device::CUDA, core::DataType::Float32);
            }
            normal_confidence_out->set_stream(stream);
            normal_conf_ptr = normal_confidence_out->ptr<float>();
        }

        ProjectorCameraParams cp = build_camera_params(
            cam, width, height, tile_x_offset, tile_y_offset, config_, oriented_normals_,
            full_width, full_height);
        const auto rays = kernels::cache_camera_rays(cp, stream, tile_x_offset, tile_y_offset, full_width, full_height);
        cp.porous_max_radius = 0.018f;

        const bool want_normals = (normal_out_ptr != nullptr) || (normal_conf_ptr != nullptr);
        const int pixel_blocks = static_cast<int>((num_pixels + kThreads - 1) / kThreads);
        const int point_blocks = static_cast<int>((count_ + kThreads - 1) / kThreads);
        auto* zbuf_ptr = reinterpret_cast<uint32_t*>(scratch);
        auto* accum_w = scratch + num_pixels;
        auto* accum_depth = accum_w + num_pixels;
        auto* accum_nrm_w = want_normals ? (accum_depth + num_pixels) : nullptr;
        auto* accum_nrm = want_normals ? (accum_nrm_w + num_pixels) : nullptr;

        clear_kernel<<<pixel_blocks, kThreads, 0, stream>>>(
            cp, zbuf_ptr,
            accum_w, accum_depth,
            accum_nrm_w, accum_nrm);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.clear");

        const uint8_t* point_solid_ptr =
            (point_solid_.is_valid() && point_solid_.numel() == count_) ? point_solid_.ptr<uint8_t>() : nullptr;
        const uint8_t* surfel_oriented_ptr =
            (surfel_oriented_.is_valid() && surfel_oriented_.numel() == count_) ? surfel_oriented_.ptr<uint8_t>() : nullptr;
        const auto zpass = direct_rays(cp) ? surfel_splat_kernel<false, true> : surfel_splat_kernel<false, false>;
        zpass<<<point_blocks, kThreads, 0, stream>>>(
            positions_.ptr<float>(), normals_.ptr<float>(), normal_weights_.ptr<float>(), surfel_oriented_ptr,
            radii_.ptr<float>(), point_solid_ptr, count_, w2c, cp, zbuf_ptr, nullptr, nullptr,
            accum_w, accum_depth,
            accum_nrm_w, accum_nrm);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.zpass");

        const auto accumulate = direct_rays(cp) ? surfel_splat_kernel<true, true> : surfel_splat_kernel<true, false>;
        accumulate<<<point_blocks, kThreads, 0, stream>>>(
            positions_.ptr<float>(), normals_.ptr<float>(), normal_weights_.ptr<float>(), surfel_oriented_ptr,
            radii_.ptr<float>(), point_solid_ptr, count_, w2c, cp, zbuf_ptr, nullptr, nullptr,
            accum_w, accum_depth,
            accum_nrm_w, accum_nrm);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.accum");

        finalize_surfel_maps_kernel<<<pixel_blocks, kThreads, 0, stream>>>(
            zbuf_ptr,
            accum_w, accum_depth,
            accum_nrm_w, accum_nrm,
            depth_out.ptr<float>(), normal_out_ptr, normal_conf_ptr,
            width, height, cp.erosion_px, cp.f_eff, cp.wrap_x);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.finalize");

        return true;
    }

    bool LidarPriorProjector::project_depth_only(const core::Camera& cam,
                                                 const int width,
                                                 const int height,
                                                 core::Tensor& depth_out,
                                                 cudaStream_t stream,
                                                 const int tile_x_offset,
                                                 const int tile_y_offset,
                                                 const float max_near_splat_radius,
                                                 const float near_max_dist,
                                                 core::Tensor* max_depth_out,
                                                 const float radius_mult,
                                                 core::Tensor* solid_depth_out,
                                                 const int full_width,
                                                 const int full_height) {
        if (count_ == 0 || width <= 0 || height <= 0)
            return false;
        const float* w2c = cam.world_view_transform_ptr();
        if (w2c == nullptr)
            return false;

        stream = stream ? stream : core::getCurrentCUDAStream();
        ensure_sweep_buffers(width, height, stream);

        const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        if (!depth_out.is_valid() || depth_out.ndim() != 2 ||
            depth_out.shape()[0] != static_cast<size_t>(height) ||
            depth_out.shape()[1] != static_cast<size_t>(width)) {
            depth_out = core::Tensor::empty(
                {static_cast<size_t>(height), static_cast<size_t>(width)},
                core::Device::CUDA, core::DataType::Float32);
        }
        depth_out.set_stream(stream);

        uint32_t* zbuf_max_ptr = nullptr;
        float* max_depth_ptr = nullptr;
        if (max_depth_out != nullptr) {
            if (!max_depth_out->is_valid() || max_depth_out->ndim() != 2 ||
                max_depth_out->shape()[0] != static_cast<size_t>(height) ||
                max_depth_out->shape()[1] != static_cast<size_t>(width)) {
                *max_depth_out = core::Tensor::empty(
                    {static_cast<size_t>(height), static_cast<size_t>(width)},
                    core::Device::CUDA, core::DataType::Float32);
            }
            max_depth_out->set_stream(stream);
            zbuf_max_ptr = reinterpret_cast<uint32_t*>(sweep_zbuf_max_u32_.ptr<int32_t>());
            max_depth_ptr = max_depth_out->ptr<float>();
        }
        uint32_t* zbuf_solid_ptr = nullptr;
        float* solid_depth_ptr = nullptr;
        if (solid_depth_out != nullptr) {
            if (!solid_depth_out->is_valid() || solid_depth_out->ndim() != 2 ||
                solid_depth_out->shape()[0] != static_cast<size_t>(height) ||
                solid_depth_out->shape()[1] != static_cast<size_t>(width)) {
                *solid_depth_out = core::Tensor::empty(
                    {static_cast<size_t>(height), static_cast<size_t>(width)},
                    core::Device::CUDA, core::DataType::Float32);
            }
            solid_depth_out->set_stream(stream);
            zbuf_solid_ptr = reinterpret_cast<uint32_t*>(sweep_zbuf_solid_u32_.ptr<int32_t>());
            solid_depth_ptr = solid_depth_out->ptr<float>();
        }

        // Treat all non-transient LiDAR surfels as conservative DOUBLE-SIDED occluders for
        // free-space Z-buffering (porous_max_radius = 0 so sparse bicycles/bushes/doorways never
        // x-ray); optional near_max_radius is used ONLY by build_solid_field Pass 2 pass-through.
        ProjectorCameraParams cp = build_camera_params(
            cam, width, height, tile_x_offset, tile_y_offset, config_, /*oriented_normals=*/false,
            full_width, full_height);
        const auto rays = kernels::cache_camera_rays(cp, stream, tile_x_offset, tile_y_offset, full_width, full_height);
        cp.min_view_cos = 0.05f;
        cp.radius_mult = radius_mult;
        cp.porous_max_radius = 0.0f;
        cp.near_max_radius = max_near_splat_radius;
        cp.near_max_dist = near_max_dist;
        // Lock 1: when normals are viewpoint-oriented, zbuf_max_u32 only records front-facing
        // static surfaces visible from this side (never back-facing opposite walls of solid buildings).
        cp.zbuf_max_front_only = oriented_normals_;
        const int pixel_blocks = static_cast<int>((num_pixels + kThreads - 1) / kThreads);
        const int point_blocks = static_cast<int>((count_ + kThreads - 1) / kThreads);
        auto* zbuf_ptr = reinterpret_cast<uint32_t*>(sweep_zbuf_u32_.ptr<int32_t>());

        clear_zbuf_kernel<<<pixel_blocks, kThreads, 0, stream>>>(
            cp, zbuf_ptr, zbuf_max_ptr, zbuf_solid_ptr);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.sweep_clear");

        const uint8_t* point_solid_ptr =
            (point_solid_.is_valid() && point_solid_.numel() == count_) ? point_solid_.ptr<uint8_t>() : nullptr;
        const uint8_t* surfel_oriented_ptr =
            (surfel_oriented_.is_valid() && surfel_oriented_.numel() == count_) ? surfel_oriented_.ptr<uint8_t>() : nullptr;
        const auto zpass = direct_rays(cp) ? surfel_splat_kernel<false, true> : surfel_splat_kernel<false, false>;
        zpass<<<point_blocks, kThreads, 0, stream>>>(
            positions_.ptr<float>(), normals_.ptr<float>(), nullptr, surfel_oriented_ptr,
            radii_.ptr<float>(), point_solid_ptr, count_, w2c, cp, zbuf_ptr, zbuf_max_ptr, zbuf_solid_ptr,
            nullptr, nullptr, nullptr, nullptr);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.sweep_zpass");

        finalize_zbuf_depth_kernel<<<pixel_blocks, kThreads, 0, stream>>>(
            zbuf_ptr, depth_out.ptr<float>(), num_pixels, zbuf_max_ptr, max_depth_ptr,
            zbuf_solid_ptr, solid_depth_ptr);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.sweep_finalize");
        return true;
    }

    bool LidarPriorProjector::build_foreground_sky_mask(const core::Camera& cam,
                                                        const int width,
                                                        const int height,
                                                        const std::array<float, 3>& up_axis,
                                                        core::Tensor& fg_mask_out,
                                                        cudaStream_t stream,
                                                        const int tile_x_offset,
                                                        const int tile_y_offset,
                                                        const core::Tensor& photo_chw,
                                                        const int full_width,
                                                        const int full_height) {
        if (count_ == 0 || width <= 0 || height <= 0)
            return false;
        const float* w2c = cam.world_view_transform_ptr();
        if (w2c == nullptr)
            return false;

        stream = stream ? stream : core::getCurrentCUDAStream();
        auto* scratch = ensure_work_buffers(width, height, stream);

        const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        if (!fg_mask_out.is_valid() || fg_mask_out.ndim() != 2 ||
            fg_mask_out.shape()[0] != static_cast<size_t>(height) ||
            fg_mask_out.shape()[1] != static_cast<size_t>(width) ||
            fg_mask_out.device() != core::Device::CUDA ||
            fg_mask_out.dtype() != core::DataType::UInt8) {
            fg_mask_out = core::Tensor::empty(
                {static_cast<size_t>(height), static_cast<size_t>(width)},
                core::Device::CUDA, core::DataType::UInt8);
        }
        fg_mask_out.set_stream(stream);
        auto* fg_cov_raw = reinterpret_cast<uint8_t*>(scratch);
        auto* fg_cov_dil = fg_cov_raw + num_pixels;
        LFS_CUDA_CHECK(cudaMemsetAsync(fg_cov_raw, 0, num_pixels, stream));

        ProjectorCameraParams cp = build_camera_params(
            cam, width, height, tile_x_offset, tile_y_offset, config_, /*oriented_normals=*/false,
            full_width, full_height);
        const auto rays = kernels::cache_camera_rays(cp, stream, tile_x_offset, tile_y_offset, full_width, full_height);
        const int point_blocks = static_cast<int>((count_ + kThreads - 1) / kThreads);
        const int pixel_blocks = static_cast<int>((num_pixels + kThreads - 1) / kThreads);

        splat_fg_coverage_kernel<<<point_blocks, kThreads, 0, stream>>>(
            positions_.ptr<float>(), radii_.ptr<float>(), count_, w2c, cp, fg_cov_raw);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.fg_cov_splat");

        // Asymmetric separable closing (dilate r=3, erode r=8): bridges internal <=6px wall gaps while
        // pulling outer silhouettes 5px strictly INSIDE roofs/spires/branches (zero white roof halo!).
        morph_u8_1d_kernel<true, true, 3><<<pixel_blocks, kThreads, 0, stream>>>(
            fg_cov_raw, fg_cov_dil, width, height);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.fg_cov_dilate_h");
        morph_u8_1d_kernel<false, true, 3><<<pixel_blocks, kThreads, 0, stream>>>(
            fg_cov_dil, fg_mask_out.ptr<uint8_t>(), width, height);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.fg_cov_dilate_v");
        morph_u8_1d_kernel<true, false, 10><<<pixel_blocks, kThreads, 0, stream>>>(
            fg_mask_out.ptr<uint8_t>(), fg_cov_dil, width, height);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.fg_cov_erode_h");

        float ux = up_axis[0], uy = up_axis[1], uz = up_axis[2];
        const float un = std::sqrt(ux * ux + uy * uy + uz * uz);
        if (std::isfinite(un) && un > 1e-6f) {
            ux /= un;
            uy /= un;
            uz /= un;
        } else {
            ux = 0.0f;
            uy = -1.0f;
            uz = 0.0f;
        }
        core::Tensor photo_c;
        kernels::PhotoCHW photo;
        if (photo_chw.is_valid() && photo_chw.device() == core::Device::CUDA &&
            (photo_chw.dtype() == core::DataType::Float32 || photo_chw.dtype() == core::DataType::UInt8) &&
            photo_chw.ndim() == 3 && photo_chw.shape()[0] == 3 &&
            photo_chw.shape()[1] == static_cast<size_t>(height) &&
            photo_chw.shape()[2] == static_cast<size_t>(width)) {
            photo = prepare_photo(photo_chw, photo_c, stream);
        }
        erode_v_and_horizon_fg_mask_kernel<<<pixel_blocks, kThreads, 0, stream>>>(
            fg_cov_dil, w2c, cp, ux, uy, uz, photo, fg_mask_out.ptr<uint8_t>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.fg_mask_finalize");
        return true;
    }

    void LidarPriorProjector::build_solid_only_sky_mask(const core::Tensor& solid_depth,
                                                        const core::Tensor& fg_render_mask,
                                                        const core::Tensor& behind_porous_mask,
                                                        core::Tensor& out_mask,
                                                        cudaStream_t stream) {
        if (!fg_render_mask.is_valid() || fg_render_mask.ndim() != 2 ||
            fg_render_mask.dtype() != core::DataType::UInt8 ||
            fg_render_mask.device() != core::Device::CUDA) {
            out_mask = {};
            return;
        }
        const size_t H = fg_render_mask.shape()[0];
        const size_t W = fg_render_mask.shape()[1];
        const size_t num_pixels = H * W;
        if (num_pixels == 0) {
            out_mask = {};
            return;
        }
        stream = stream ? stream : core::getCurrentCUDAStream();
        if (!out_mask.is_valid() || out_mask.ndim() != 2 ||
            out_mask.shape()[0] != H || out_mask.shape()[1] != W ||
            out_mask.device() != core::Device::CUDA ||
            out_mask.dtype() != core::DataType::UInt8) {
            out_mask = core::Tensor::empty({H, W}, core::Device::CUDA, core::DataType::UInt8);
        }
        out_mask.set_stream(stream);
        fg_render_mask.sync_to_stream(stream);
        const float* solid_depth_ptr = nullptr;
        if (solid_depth.is_valid() && solid_depth.device() == core::Device::CUDA &&
            solid_depth.dtype() == core::DataType::Float32 && solid_depth.numel() == num_pixels) {
            solid_depth.sync_to_stream(stream);
            solid_depth_ptr = solid_depth.ptr<float>();
        }
        const uint8_t* behind_ptr = nullptr;
        if (behind_porous_mask.is_valid() && behind_porous_mask.device() == core::Device::CUDA &&
            behind_porous_mask.dtype() == core::DataType::UInt8 && behind_porous_mask.numel() == num_pixels) {
            behind_porous_mask.sync_to_stream(stream);
            behind_ptr = behind_porous_mask.ptr<uint8_t>();
        }
        const int blocks = static_cast<int>((num_pixels + kThreads - 1) / kThreads);
        build_solid_only_sky_mask_kernel<<<blocks, kThreads, 0, stream>>>(
            solid_depth_ptr, fg_render_mask.ptr<uint8_t>(), behind_ptr, out_mask.ptr<uint8_t>(), num_pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_only_sky_mask");
    }

    void LidarPriorProjector::build_foreground_seal_mask(const core::Tensor& solid_depth,
                                                         const core::Tensor& fg_render_mask,
                                                         const core::Tensor& fg_bwd_mask,
                                                         core::Tensor& out_seal_mask,
                                                         core::Tensor& out_seal_depth,
                                                         cudaStream_t stream) {
        if (!fg_render_mask.is_valid() || fg_render_mask.ndim() != 2 ||
            fg_render_mask.dtype() != core::DataType::UInt8 ||
            fg_render_mask.device() != core::Device::CUDA) {
            out_seal_mask = {};
            out_seal_depth = {};
            return;
        }
        const size_t H = fg_render_mask.shape()[0];
        const size_t W = fg_render_mask.shape()[1];
        const size_t num_pixels = H * W;
        if (num_pixels == 0) {
            out_seal_mask = {};
            out_seal_depth = {};
            return;
        }
        stream = stream ? stream : core::getCurrentCUDAStream();
        if (!out_seal_mask.is_valid() || out_seal_mask.ndim() != 2 ||
            out_seal_mask.shape()[0] != H || out_seal_mask.shape()[1] != W ||
            out_seal_mask.device() != core::Device::CUDA ||
            out_seal_mask.dtype() != core::DataType::UInt8) {
            out_seal_mask = core::Tensor::empty({H, W}, core::Device::CUDA, core::DataType::UInt8);
        }
        if (!out_seal_depth.is_valid() || out_seal_depth.ndim() != 2 ||
            out_seal_depth.shape()[0] != H || out_seal_depth.shape()[1] != W ||
            out_seal_depth.device() != core::Device::CUDA ||
            out_seal_depth.dtype() != core::DataType::Float32) {
            out_seal_depth = core::Tensor::empty({H, W}, core::Device::CUDA, core::DataType::Float32);
        }
        out_seal_mask.set_stream(stream);
        out_seal_depth.set_stream(stream);
        fg_render_mask.sync_to_stream(stream);
        const float* solid_depth_ptr = nullptr;
        if (solid_depth.is_valid() && solid_depth.device() == core::Device::CUDA &&
            solid_depth.dtype() == core::DataType::Float32 && solid_depth.numel() == num_pixels) {
            solid_depth.sync_to_stream(stream);
            solid_depth_ptr = solid_depth.ptr<float>();
        }
        const uint8_t* fg_bwd_ptr = nullptr;
        if (fg_bwd_mask.is_valid() && fg_bwd_mask.device() == core::Device::CUDA &&
            fg_bwd_mask.dtype() == core::DataType::UInt8 && fg_bwd_mask.numel() == num_pixels) {
            fg_bwd_mask.sync_to_stream(stream);
            fg_bwd_ptr = fg_bwd_mask.ptr<uint8_t>();
        }
        const int blocks = static_cast<int>((num_pixels + kThreads - 1) / kThreads);
        build_foreground_seal_mask_kernel<<<blocks, kThreads, 0, stream>>>(
            solid_depth_ptr, fg_render_mask.ptr<uint8_t>(), fg_bwd_ptr,
            out_seal_mask.ptr<uint8_t>(), out_seal_depth.ptr<float>(),
            static_cast<int>(W), static_cast<int>(H));
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.foreground_seal_mask");
    }

    void LidarPriorProjector::add_solid_hole_error_boost(const core::Tensor& rendered_alpha,
                                                         const core::Tensor& solid_depth,
                                                         const core::Tensor& fg_render_mask,
                                                         core::Tensor& error_map,
                                                         const float gamma,
                                                         cudaStream_t stream,
                                                         const core::Tensor* valid_mask,
                                                         const core::Tensor* roi_weight) {
        if (!(gamma > 0.0f) || !rendered_alpha.is_valid() || !error_map.is_valid() ||
            error_map.dtype() != core::DataType::Float32 || error_map.numel() == 0) {
            return;
        }
        core::Tensor alpha_2d =
            (rendered_alpha.ndim() == 3 && rendered_alpha.shape()[0] == 1)
                ? rendered_alpha.squeeze(0)
                : rendered_alpha;
        const size_t num_pixels = error_map.numel();
        if (alpha_2d.numel() != num_pixels || alpha_2d.dtype() != core::DataType::Float32)
            return;
        stream = stream ? stream : core::getCurrentCUDAStream();
        alpha_2d = alpha_2d.is_contiguous() ? alpha_2d : alpha_2d.contiguous();
        alpha_2d.sync_to_stream(stream);
        error_map.sync_to_stream(stream);
        const float* sd_ptr =
            (solid_depth.is_valid() && solid_depth.numel() == num_pixels &&
             solid_depth.dtype() == core::DataType::Float32)
                ? solid_depth.ptr<float>()
                : nullptr;
        const uint8_t* fg_ptr =
            (fg_render_mask.is_valid() && fg_render_mask.numel() == num_pixels &&
             fg_render_mask.dtype() == core::DataType::UInt8)
                ? fg_render_mask.ptr<uint8_t>()
                : nullptr;
        if (sd_ptr == nullptr && fg_ptr == nullptr)
            return;
        if (sd_ptr != nullptr)
            solid_depth.sync_to_stream(stream);
        if (fg_ptr != nullptr)
            fg_render_mask.sync_to_stream(stream);

        core::Tensor vm_c;
        const float* vm_ptr = nullptr;
        if (valid_mask != nullptr && valid_mask->is_valid() && valid_mask->numel() == num_pixels &&
            valid_mask->dtype() == core::DataType::Float32 &&
            valid_mask->device() == core::Device::CUDA) {
            const core::CUDAStreamGuard guard(stream);
            vm_c = valid_mask->is_contiguous() ? *valid_mask : valid_mask->contiguous();
            vm_c.sync_to_stream(stream);
            vm_ptr = vm_c.ptr<float>();
        }
        core::Tensor rw_c;
        const float* rw_ptr = nullptr;
        if (roi_weight != nullptr && roi_weight->is_valid() && roi_weight->numel() == num_pixels &&
            roi_weight->dtype() == core::DataType::Float32 &&
            roi_weight->device() == core::Device::CUDA) {
            const core::CUDAStreamGuard guard(stream);
            rw_c = roi_weight->is_contiguous() ? *roi_weight : roi_weight->contiguous();
            rw_c.sync_to_stream(stream);
            rw_ptr = rw_c.ptr<float>();
        }

        const int blocks = static_cast<int>((num_pixels + kThreads - 1) / kThreads);
        add_solid_hole_error_boost_kernel<<<blocks, kThreads, 0, stream>>>(
            alpha_2d.ptr<float>(), sd_ptr, fg_ptr, vm_ptr, rw_ptr,
            error_map.ptr<float>(), num_pixels, gamma);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_hole_error_boost");
    }

} // namespace lfs::training
