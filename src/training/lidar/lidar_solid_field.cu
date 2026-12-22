/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/logger.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "lidar_prior_internal.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace lfs::training {

    using namespace lidar_detail;

    namespace {

        __global__ void clear_solid_zbuf_kernel(
            const ProjectorCameraParams cam,
            uint32_t* __restrict__ zbuf_solid_u32,
            uint32_t* __restrict__ zbuf_porous_u32,
            uint32_t* __restrict__ zbuf_porous_far_u32,
            uint8_t* __restrict__ visual_barrier_u8) {
            const size_t num_pixels = static_cast<size_t>(cam.width) * static_cast<size_t>(cam.height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            zbuf_solid_u32[idx] = kFltMaxBits;
            if (zbuf_porous_u32 != nullptr) {
                zbuf_porous_u32[idx] = kFltMaxBits;
            }
            if (zbuf_porous_far_u32 != nullptr) {
                zbuf_porous_far_u32[idx] = 0u;
            }
            if (visual_barrier_u8 != nullptr) {
                visual_barrier_u8[idx] = 0u;
            }
        }

        __global__ void splat_visual_barrier_kernel(
            const float* __restrict__ visual_points,
            const size_t num_points,
            const float* __restrict__ w2c,
            const ProjectorCameraParams cam,
            uint8_t* __restrict__ visual_barrier_u8) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_points)
                return;
            const float wx = visual_points[i * 3 + 0];
            const float wy = visual_points[i * 3 + 1];
            const float wz = visual_points[i * 3 + 2];
            if (!isfinite(wx) || !isfinite(wy) || !isfinite(wz))
                return;
            const float3 p_c = make_float3(
                w2c[0] * wx + w2c[1] * wy + w2c[2] * wz + w2c[3],
                w2c[4] * wx + w2c[5] * wy + w2c[6] * wz + w2c[7],
                w2c[8] * wx + w2c[9] * wy + w2c[10] * wz + w2c[11]);
            const float dist2_c = p_c.x * p_c.x + p_c.y * p_c.y + p_c.z * p_c.z;
            if (dist2_c < 9.0f || dist2_c > 160.0f * 160.0f)
                return;
            float u = 0.0f, v = 0.0f;
            if (!project_camera_point(cam, p_c, u, v))
                return;
            const int cx = static_cast<int>(floorf(u));
            const int cy = static_cast<int>(floorf(v));
            const int rad = min(max(static_cast<int>(rintf(0.008f * cam.f_eff)), 2), 6);
            if (cx + rad < 0 || cx - rad >= cam.width || cy + rad < 0 || cy - rad >= cam.height)
                return;
            const int x0 = max(0, cx - rad);
            const int x1 = min(cam.width - 1, cx + rad);
            const int y0 = max(0, cy - rad);
            const int y1 = min(cam.height - 1, cy + rad);
            const int r2 = rad * rad;
            for (int py = y0; py <= y1; ++py) {
                const int dy = py - cy;
                const size_t row = static_cast<size_t>(py) * static_cast<size_t>(cam.width);
                for (int px = x0; px <= x1; ++px) {
                    const int dx = px - cx;
                    if (dx * dx + dy * dy <= r2) {
                        visual_barrier_u8[row + static_cast<size_t>(px)] = 1u;
                    }
                }
            }
        }

        // Single-pass 3-channel Z-buffer splat separating verified SOLID surfels (ray-plane
        // intersection at 1.15x radius for planar walls, tight disc for corners/sills) from
        // POROUS/THIN points (W1: tight 0.50x radius in [0.8, 3.0]cm <= 6px, plus atomicMax
        // background depth for planar sparse facades behind porous bars).
        template <bool Direct>
        __global__ void splat_solid_and_porous_zbuf_kernel(
            const float* __restrict__ positions,
            const float* __restrict__ normals,
            const float* __restrict__ radii,
            const float* __restrict__ planarity,
            const uint8_t* __restrict__ point_solid,
            const size_t num_points,
            const float* __restrict__ w2c,
            const ProjectorCameraParams cam,
            uint32_t* __restrict__ zbuf_solid_u32,
            uint32_t* __restrict__ zbuf_porous_u32,
            uint32_t* __restrict__ zbuf_porous_far_u32) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_points)
                return;

            const uint8_t pstate = point_solid[i];
            if (pstate == kSolidTransient || (pstate == kSolidPorous && zbuf_porous_u32 == nullptr))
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

            const float f_eff = surfel_focal(cam, p_c, dist_c);
            const float proj_denom = (cam.model == static_cast<int>(::CameraModelType::PINHOLE))
                                         ? fmaxf(p_c.z, cam.min_depth)
                                         : dist_c;
            const float d_center = cam.use_radial_depth ? dist_c : p_c.z;
            if (!(d_center >= cam.min_depth && d_center <= cam.max_depth))
                return;

            if (pstate == kSolidPlanarPos || pstate == kSolidPlanarNeg) {
                const float nx_w = normals[i * 3 + 0];
                const float ny_w = normals[i * 3 + 1];
                const float nz_w = normals[i * 3 + 2];
                const float n2 = nx_w * nx_w + ny_w * ny_w + nz_w * nz_w;
                if (n2 >= 0.25f) {
                    const float inv_n = rsqrtf(n2);
                    float3 n_c = make_float3(
                        (w2c[0] * nx_w + w2c[1] * ny_w + w2c[2] * nz_w) * inv_n,
                        (w2c[4] * nx_w + w2c[5] * ny_w + w2c[6] * nz_w) * inv_n,
                        (w2c[8] * nx_w + w2c[9] * ny_w + w2c[10] * nz_w) * inv_n);
                    float p_dot_n = p_c.x * n_c.x + p_c.y * n_c.y + p_c.z * n_c.z;
                    if (p_dot_n > 0.0f) {
                        n_c = make_float3(-n_c.x, -n_c.y, -n_c.z);
                        p_dot_n = -p_dot_n;
                    }
                    const float cos_view = -p_dot_n / dist_c;
                    if (cos_view < 0.08f)
                        return;

                    const float r_world = fminf(fmaxf(1.15f * radii[i], 0.022f), 0.25f);
                    const float r_world2 = r_world * r_world;
                    const int r_py = min(cam.max_splat_px, max(1, static_cast<int>(ceilf(f_eff * r_world / proj_denom))));
                    const float cos_lat = cam.wrap_x ? equirect_cos_lat(p_c, dist_c) : 1.0f;
                    const int r_px = cam.wrap_x
                                         ? equirect_x_radius(cam.f_eff, r_world, proj_denom, cos_lat, cam.max_splat_px)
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
                    for (int py = y0; py <= y1; ++py) {
                        const size_t row_off = static_cast<size_t>(py) * static_cast<size_t>(cam.width);
                        for (int px_raw = x0; px_raw <= x1; ++px_raw) {
                            const int px = cam.wrap_x ? wrap_col(px_raw, cam.width) : px_raw;
                            const size_t idx = row_off + static_cast<size_t>(px);
                            const float4 ray = compute_unit_camera_ray<Direct>(cam, px, py);
                            if (ray.w < 0.5f)
                                continue;
                            const float denom = ray.x * n_c.x + ray.y * n_c.y + ray.z * n_c.z;
                            if (denom > -0.08f)
                                continue;
                            const float t = p_dot_n / denom;
                            if (!(t >= cam.min_depth && t <= cam.max_depth))
                                continue;
                            const float dx = t * ray.x - p_c.x;
                            const float dy = t * ray.y - p_c.y;
                            const float dz = t * ray.z - p_c.z;
                            if (dx * dx + dy * dy + dz * dz > r_world2)
                                continue;
                            const float d_val = cam.use_radial_depth ? t : (t * ray.z);
                            if (d_val >= cam.min_depth && d_val <= cam.max_depth) {
                                atomicMin(&zbuf_solid_u32[idx], __float_as_uint(d_val));
                            }
                        }
                    }
                    return;
                }
            }

            // Corner/sill SOLID or POROUS/THIN disc splat into respective Z-buffer.
            const bool is_solid = (pstate != kSolidPorous);
            const float r_world = is_solid
                                      ? fminf(fmaxf(0.75f * radii[i], 0.018f), 0.10f)
                                      : fminf(fmaxf(0.50f * radii[i], 0.008f), 0.030f);
            const int max_r = is_solid ? cam.max_splat_px : min(cam.max_splat_px, 6);
            const int r_py = min(max_r, max(1, static_cast<int>(ceilf(f_eff * r_world / proj_denom))));
            const float cos_lat = cam.wrap_x ? equirect_cos_lat(p_c, dist_c) : 1.0f;
            const int r_px = cam.wrap_x
                                 ? equirect_x_radius(cam.f_eff, r_world, proj_denom, cos_lat, max_r)
                                 : r_py;
            const int cx = static_cast<int>(floorf(u));
            const int cy = static_cast<int>(floorf(v));
            int x0 = cx - r_px;
            int x1 = cx + r_px;
            if (!cam.wrap_x) {
                x0 = max(0, x0);
                x1 = min(cam.width - 1, x1);
            } else if (x1 - x0 + 1 >= cam.width) {
                x0 = 0;
                x1 = cam.width - 1;
            }
            const int y0 = max(0, cy - r_py);
            const int y1 = min(cam.height - 1, cy + r_py);
            if (x0 > x1 || y0 > y1)
                return;
            const float r2 = static_cast<float>(r_py * r_py);
            const uint32_t d_bits = __float_as_uint(d_center);
            uint32_t* const target_zbuf = is_solid ? zbuf_solid_u32 : zbuf_porous_u32;
            // Record atomicMax depth for locally planar sparse facade points (never 3D tree leaves)
            // so porous bars in front of a sparse wall know a real wall lies behind them.
            const bool record_planar_bg =
                (!is_solid && zbuf_porous_far_u32 != nullptr &&
                 planarity != nullptr && isfinite(planarity[i]) && planarity[i] >= 0.45f);
            for (int py = y0; py <= y1; ++py) {
                const float dy = static_cast<float>(py) + 0.5f - v;
                const size_t row_off = static_cast<size_t>(py) * static_cast<size_t>(cam.width);
                for (int px_raw = x0; px_raw <= x1; ++px_raw) {
                    const float dx = (static_cast<float>(px_raw) + 0.5f - u) * cos_lat;
                    if (dx * dx + dy * dy <= r2) {
                        const int px = cam.wrap_x ? wrap_col(px_raw, cam.width) : px_raw;
                        const size_t pidx = row_off + static_cast<size_t>(px);
                        atomicMin(&target_zbuf[pidx], d_bits);
                        if (record_planar_bg) {
                            atomicMax(&zbuf_porous_far_u32[pidx], d_bits);
                        }
                    }
                }
            }
        }

        __global__ void solid_minmax_h_kernel(
            const uint32_t* __restrict__ zbuf_solid_u32,
            float* __restrict__ min_h_out,
            float* __restrict__ max_h_out,
            const int width,
            const int height,
            const int r_e) {
            const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            const int px = static_cast<int>(idx % static_cast<size_t>(width));
            const int py = static_cast<int>(idx / static_cast<size_t>(width));
            const size_t row = static_cast<size_t>(py) * static_cast<size_t>(width);
            const int x0 = max(0, px - r_e);
            const int x1 = min(width - 1, px + r_e);
            float d_min = 1e30f;
            float d_max = 0.0f;
            for (int nx = x0; nx <= x1; ++nx) {
                const uint32_t bits = zbuf_solid_u32[row + static_cast<size_t>(nx)];
                if (bits == kFltMaxBits) {
                    min_h_out[idx] = 0.0f;
                    max_h_out[idx] = 0.0f;
                    return;
                }
                const float d = __uint_as_float(bits);
                if (!(d > 0.25f) || !isfinite(d)) {
                    min_h_out[idx] = 0.0f;
                    max_h_out[idx] = 0.0f;
                    return;
                }
                d_min = fminf(d_min, d);
                d_max = fmaxf(d_max, d);
            }
            min_h_out[idx] = d_min;
            max_h_out[idx] = d_max;
        }

        // Emits per-view 4-class LiDAR Solid Field labels:
        // - SOLID_CLEAN: fg_render=255, fg_bwd=255, behind_porous=0, solid_depth=D_s
        // - SOLID_BEHIND_POROUS: fg_render=255, fg_bwd=255, behind_porous=255 (black bg), solid_depth=D_s
        // - ENCLOSED_SOLID_HOLE (narrow dropout <= ~64px surrounded on all 4 sides by SOLID):
        //   fg_render=254 (kept_share=1 + MRNF boost), fg_bwd=255, behind_porous=0, solid_depth=0
        // - POROUS (above horizon): fg_render=0 (skybox), fg_bwd=255 (zero sky grad), behind_porous=0, solid_depth=0
        // - OPEN (above horizon): fg_render=0, fg_bwd=0, behind_porous=0, solid_depth=0

        template <bool Direct>
        __global__ void finalize_solid_labels_kernel(
            const uint32_t* __restrict__ zbuf_solid_u32,
            const uint32_t* __restrict__ zbuf_porous_u32,
            const uint32_t* __restrict__ zbuf_porous_far_u32,
            const float* __restrict__ min_h,
            const float* __restrict__ max_h,
            const float* __restrict__ w2c,
            const ProjectorCameraParams cam,
            const int r_e,
            const int r_hole,
            const float up_x,
            const float up_y,
            const float up_z,
            const uint8_t* __restrict__ visual_barrier_u8,
            kernels::PhotoCHW photo_chw,
            uint8_t* __restrict__ fg_render_mask_out,
            uint8_t* __restrict__ fg_sky_bwd_mask_out,
            uint8_t* __restrict__ behind_porous_mask_out,
            float* __restrict__ solid_depth_out) {
            const size_t num_pixels = static_cast<size_t>(cam.width) * static_cast<size_t>(cam.height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            const int px = static_cast<int>(idx % static_cast<size_t>(cam.width));
            const int py = static_cast<int>(idx / static_cast<size_t>(cam.width));

            const uint32_t s_bits = zbuf_solid_u32[idx];
            const float d_solid = (s_bits == kFltMaxBits) ? 0.0f : __uint_as_float(s_bits);
            const uint32_t p_bits = (zbuf_porous_u32 != nullptr) ? zbuf_porous_u32[idx] : kFltMaxBits;
            const float d_porous = (p_bits == kFltMaxBits) ? 0.0f : __uint_as_float(p_bits);

            bool has_all_solid_neighbors = (d_solid > 0.25f) && (min_h[idx] > 0.25f);
            float d_min = 1e30f;
            float d_max = 0.0f;
            if (has_all_solid_neighbors) {
                const int y0 = max(0, py - r_e);
                const int y1 = min(cam.height - 1, py + r_e);
                for (int ny = y0; ny <= y1; ++ny) {
                    const size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(cam.width) + static_cast<size_t>(px);
                    const float lo = min_h[nidx];
                    const float hi = max_h[nidx];
                    if (!(lo > 0.25f)) {
                        has_all_solid_neighbors = false;
                        break;
                    }
                    d_min = fminf(d_min, lo);
                    d_max = fmaxf(d_max, hi);
                }
            }

            // Planar-invariant inverse-depth curvature check: 1/d is strictly affine on any 3D plane
            // regardless of grazing angle (floors, cobblestones, tilted walls) and smoothly bounded on
            // curved vaults/arches, while rejecting true foreground-vs-background depth discontinuities.
            bool solid_interior = has_all_solid_neighbors;
            if (solid_interior && (d_max - d_min > fmaxf(0.05f, 0.025f * d_min))) {
                bool planar_ok = (d_max <= 1.50f * d_min);
                if (planar_ok) {
                    const int step = max(1, r_e);
                    const float inv_c = 1.0f / d_solid;
                    if (px >= step && px + step < cam.width) {
                        const size_t row = static_cast<size_t>(py) * static_cast<size_t>(cam.width);
                        const uint32_t bl = zbuf_solid_u32[row + static_cast<size_t>(px - step)];
                        const uint32_t br = zbuf_solid_u32[row + static_cast<size_t>(px + step)];
                        if (bl == kFltMaxBits || br == kFltMaxBits) {
                            planar_ok = false;
                        } else {
                            const float curv_x = fabsf(1.0f / __uint_as_float(bl) + 1.0f / __uint_as_float(br) - 2.0f * inv_c) * d_solid;
                            if (curv_x > 0.045f)
                                planar_ok = false;
                        }
                    } else {
                        planar_ok = false;
                    }
                    if (planar_ok) {
                        if (py >= step && py + step < cam.height) {
                            const uint32_t bu = zbuf_solid_u32[static_cast<size_t>(py - step) * static_cast<size_t>(cam.width) + static_cast<size_t>(px)];
                            const uint32_t bd = zbuf_solid_u32[static_cast<size_t>(py + step) * static_cast<size_t>(cam.width) + static_cast<size_t>(px)];
                            if (bu == kFltMaxBits || bd == kFltMaxBits) {
                                planar_ok = false;
                            } else {
                                const float curv_y = fabsf(1.0f / __uint_as_float(bu) + 1.0f / __uint_as_float(bd) - 2.0f * inv_c) * d_solid;
                                if (curv_y > 0.045f)
                                    planar_ok = false;
                            }
                        } else {
                            planar_ok = false;
                        }
                    }
                }
                solid_interior = planar_ok;
            }

            if (fg_render_mask_out == nullptr) {
                solid_depth_out[idx] = solid_interior ? d_solid : 0.0f;
                return;
            }
            if (solid_interior) {
                const bool behind_porous =
                    (d_porous > 0.25f) && (d_porous < d_solid - fmaxf(0.06f, 0.025f * d_solid));
                fg_render_mask_out[idx] = 255u;
                fg_sky_bwd_mask_out[idx] = 255u;
                behind_porous_mask_out[idx] = behind_porous ? 255u : 0u;
                solid_depth_out[idx] = d_solid;
                return;
            }

            // Check narrow enclosed solid dropout hole (dark fresco patch / recessed window /
            // cornice shadow surrounded on all 4 cardinal sides by depth-consistent SOLID walls).
            bool enclosed_solid_hole = false;
            if (!(d_solid > 0.25f) && !(d_porous > 0.25f) && r_hole >= 4) {
                float dl = 0.0f, dr = 0.0f, du = 0.0f, dd = 0.0f;
                const size_t row = static_cast<size_t>(py) * static_cast<size_t>(cam.width);
                for (int s = 2; s <= r_hole && px - s >= 0; s += 2) {
                    const uint32_t b = zbuf_solid_u32[row + static_cast<size_t>(px - s)];
                    if (b != kFltMaxBits) {
                        dl = __uint_as_float(b);
                        break;
                    }
                }
                if (dl > 0.25f) {
                    for (int s = 2; s <= r_hole && px + s < cam.width; s += 2) {
                        const uint32_t b = zbuf_solid_u32[row + static_cast<size_t>(px + s)];
                        if (b != kFltMaxBits) {
                            dr = __uint_as_float(b);
                            break;
                        }
                    }
                }
                if (dr > 0.25f) {
                    for (int s = 2; s <= r_hole && py - s >= 0; s += 2) {
                        const uint32_t b =
                            zbuf_solid_u32[static_cast<size_t>(py - s) * static_cast<size_t>(cam.width) +
                                           static_cast<size_t>(px)];
                        if (b != kFltMaxBits) {
                            du = __uint_as_float(b);
                            break;
                        }
                    }
                }
                if (du > 0.25f) {
                    for (int s = 2; s <= r_hole && py + s < cam.height; s += 2) {
                        const uint32_t b =
                            zbuf_solid_u32[static_cast<size_t>(py + s) * static_cast<size_t>(cam.width) +
                                           static_cast<size_t>(px)];
                        if (b != kFltMaxBits) {
                            dd = __uint_as_float(b);
                            break;
                        }
                    }
                }
                if (dd > 0.25f) {
                    const float min4 = fminf(fminf(dl, dr), fminf(du, dd));
                    const float max4 = fmaxf(fmaxf(dl, dr), fmaxf(du, dd));
                    if (max4 - min4 <= fmaxf(0.20f, 0.12f * min4)) {
                        enclosed_solid_hole = true;
                    }
                }
            }

            if (enclosed_solid_hole) {
                fg_render_mask_out[idx] = 254u; // BackgroundSH kept_share=1 + MRNF solid-hole boost
                fg_sky_bwd_mask_out[idx] = 255u;
                behind_porous_mask_out[idx] = 0u;
                solid_depth_out[idx] = 0.0f;
                return;
            }

            const float4 rc = compute_unit_camera_ray<Direct>(cam, px, py);
            bool below_horizon = true;
            if (rc.w >= 0.5f) {
                const float dw_x = w2c[0] * rc.x + w2c[4] * rc.y + w2c[8] * rc.z;
                const float dw_y = w2c[1] * rc.x + w2c[5] * rc.y + w2c[9] * rc.z;
                const float dw_z = w2c[2] * rc.x + w2c[6] * rc.y + w2c[10] * rc.z;
                const float elev_sin = dw_x * up_x + dw_y * up_y + dw_z * up_z;
                below_horizon = (elev_sin <= -0.02f);
            }

            const bool vis_bar = (visual_barrier_u8 != nullptr && visual_barrier_u8[idx] != 0u);
            solid_depth_out[idx] = 0.0f;
            if (d_porous > 0.25f) {
                if (below_horizon) {
                    fg_render_mask_out[idx] = 255u;
                    fg_sky_bwd_mask_out[idx] = 255u;
                    behind_porous_mask_out[idx] = 0u;
                } else {
                    const float behind_thr = d_porous + fmaxf(0.30f, 0.08f * d_porous);
                    const bool solid_wall_behind = (d_solid > behind_thr);
                    const uint32_t pf_bits =
                        (zbuf_porous_far_u32 != nullptr) ? zbuf_porous_far_u32[idx] : 0u;
                    const float d_porous_far = (pf_bits == 0u) ? 0.0f : __uint_as_float(pf_bits);
                    const bool planar_wall_behind = (d_porous_far > behind_thr);
                    if (solid_wall_behind) {
                        fg_render_mask_out[idx] = 255u;
                        fg_sky_bwd_mask_out[idx] = 255u;
                        behind_porous_mask_out[idx] = 255u;
                    } else if (planar_wall_behind) {
                        fg_render_mask_out[idx] = 255u;
                        fg_sky_bwd_mask_out[idx] = 255u;
                        behind_porous_mask_out[idx] = 0u;
                    } else {
                        // POROUS above horizon without a measured wall behind (bare winter trees,
                        // foliage crowns, iron bars): NEVER seal with B/W random bg + log-barrier
                        // completeness (which turns porous branch gaps into opaque frosted blobs),
                        // while ALWAYS keeping fg_sky_bwd=255 so BackgroundSH never absorbs branches.
                        fg_render_mask_out[idx] = 0u;
                        fg_sky_bwd_mask_out[idx] = 255u;
                        behind_porous_mask_out[idx] = 0u;
                    }
                }
                return;
            }
            if (d_solid > 0.25f) {
                // Non-interior SOLID pixel: keep fg_render=255 when below horizon OR surrounded by
                // valid solid returns (curved arches/capitals/vaults); only genuine sky rooflines
                // adjacent to no-return pixels stay 0 so roof silhouettes never halo.
                fg_render_mask_out[idx] = (below_horizon || has_all_solid_neighbors) ? 255u : 0u;
                fg_sky_bwd_mask_out[idx] = 255u;
                behind_porous_mask_out[idx] = 0u;
                return;
            }

            if (below_horizon) {
                fg_render_mask_out[idx] = 255u;
                fg_sky_bwd_mask_out[idx] = 255u;
                behind_porous_mask_out[idx] = 0u;
                return;
            }

            // Above-horizon pixel with no LiDAR return: treat as OPEN sky ONLY when it is not covered
            // by a visual landmark AND the photo shows smooth sky. Textured far buildings, trees, and
            // valleys beyond LiDAR range hold fg_sky_bwd=255 so BackgroundSH never absorbs far
            // structure; only non-sky-colored pixels (or visual landmarks) set fg_render=255 so bright
            // sky gaps between bare winter twigs are never sealed into opaque white blobs.
            const bool sky_like = photo_is_sky_like(photo_chw, cam.width, cam.height, px, py);
            const bool hold = vis_bar || !sky_like;
            const bool seal_fg =
                vis_bar || (!sky_like && !photo_pixel_has_sky_color(photo_chw, cam.width, cam.height, px, py));
            fg_render_mask_out[idx] = seal_fg ? 255u : 0u;
            fg_sky_bwd_mask_out[idx] = hold ? 255u : 0u;
            behind_porous_mask_out[idx] = 0u;
        }

        __global__ void classify_solid_voxels_geo_kernel(
            const uint64_t* __restrict__ fine_table,
            const int32_t* __restrict__ fine_payload_idx,
            const size_t fine_mask,
            const uint64_t* __restrict__ keys_by_vid,
            const float4* __restrict__ pos_in,
            const float4* __restrict__ nrm_in,
            const float4* __restrict__ line_in,
            const size_t num_voxels,
            const float fine_voxel_size,
            const bool oriented_normals,
            uint8_t* __restrict__ solid_out) {
            const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (vid >= num_voxels)
                return;
            const float4 sn = nrm_in[vid];
            // Force isolated non-planar 1D linear bar/pole/wire voxels strictly to POROUS.
            if (line_in != nullptr && line_in[vid].w > 0.0f && (!isfinite(sn.w) || sn.w < 0.25f)) {
                solid_out[vid] = kSolidPorous;
                return;
            }
            if (!isfinite(sn.w) || sn.w < 0.55f) {
                solid_out[vid] = kSolidPorous;
                return;
            }
            const float n2 = sn.x * sn.x + sn.y * sn.y + sn.z * sn.z;
            if (!isfinite(n2) || n2 < 0.5f) {
                solid_out[vid] = kSolidPorous;
                return;
            }
            const float inv_n = rsqrtf(n2);
            const float sx = sn.x * inv_n;
            const float sy = sn.y * inv_n;
            const float sz = sn.z * inv_n;
            const float4 sp = pos_in[vid];

            // Orthonormal tangent basis (t1, t2) perpendicular to unit normal (sx, sy, sz).
            float rx = (fabsf(sx) < 0.8f) ? 1.0f : 0.0f;
            float ry = (fabsf(sx) < 0.8f) ? 0.0f : 1.0f;
            float rz = 0.0f;
            float t1x = sy * rz - sz * ry;
            float t1y = sz * rx - sx * rz;
            float t1z = sx * ry - sy * rx;
            const float t1_inv = rsqrtf(fmaxf(t1x * t1x + t1y * t1y + t1z * t1z, 1e-12f));
            t1x *= t1_inv;
            t1y *= t1_inv;
            t1z *= t1_inv;
            const float t2x = sy * t1z - sz * t1y;
            const float t2y = sz * t1x - sx * t1z;
            const float t2z = sx * t1y - sy * t1x;

            int32_t ix = 0, iy = 0, iz = 0;
            unpack_voxel_key(keys_by_vid[vid], ix, iy, iz);
            const float max_plane_off = fmaxf(0.05f, 1.0f * fine_voxel_size);

            int coplanar_cnt = 0;
            float s11 = 0.0f, s12 = 0.0f, s22 = 0.0f;
            for (int32_t dz = -2; dz <= 2; ++dz) {
                for (int32_t dy = -2; dy <= 2; ++dy) {
                    for (int32_t dx = -2; dx <= 2; ++dx) {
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
                        const float d = (nsn.x * sx + nsn.y * sy + nsn.z * sz) * inv_nn;
                        if (oriented_normals ? (d < 0.80f) : (fabsf(d) < 0.80f))
                            continue;
                        const float4 nsp = pos_in[nvid];
                        const float vx = nsp.x - sp.x;
                        const float vy = nsp.y - sp.y;
                        const float vz = nsp.z - sp.z;
                        const float plane_off = fabsf(vx * sx + vy * sy + vz * sz);
                        if (!isfinite(plane_off) || plane_off > max_plane_off)
                            continue;
                        ++coplanar_cnt;
                        if (static_cast<size_t>(nvid) != vid) {
                            const float u = vx * t1x + vy * t1y + vz * t1z;
                            const float v = vx * t2x + vy * t2y + vz * t2z;
                            s11 += u * u;
                            s12 += u * v;
                            s22 += v * v;
                        }
                    }
                }
            }
            const float tr = s11 + s22;
            const float diff = s11 - s22;
            const float disc = sqrtf(fmaxf(0.0f, diff * diff + 4.0f * s12 * s12));
            const float lam_max = 0.5f * (tr + disc);
            const float lam_min = 0.5f * fmaxf(0.0f, tr - disc);
            const float tang_iso = (lam_max > 1e-6f) ? (lam_min / lam_max) : 0.0f;
            solid_out[vid] = (coplanar_cnt >= 4 && tang_iso >= 0.12f) ? kSolidPlanarPos : kSolidPorous;
        }

        // Pass 4 of LiDAR Solid Field (AFTER pass-through rejection): promote 90-deg corners,
        // parapet sill lips, cornice edges, and curved vault ribs touching >= 4 surviving planar
        // SOLID voxels in 3x3x3 to kSolidCorner, and count total SOLID voxels.
        __global__ void promote_solid_corners_kernel(
            const uint64_t* __restrict__ fine_table,
            const int32_t* __restrict__ fine_payload_idx,
            const size_t fine_mask,
            const uint64_t* __restrict__ keys_by_vid,
            const float4* __restrict__ fine_surfel_pos,
            const uint8_t* __restrict__ solid_in,
            const size_t num_voxels,
            uint8_t* __restrict__ solid_out,
            uint8_t* __restrict__ fine_has_behind,
            int32_t* __restrict__ solid_count_out) {
            const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (vid >= num_voxels)
                return;
            const uint8_t cur = solid_in[vid];
            if (cur != kSolidPorous) {
                solid_out[vid] = cur;
                if (solid_count_out != nullptr && cur != kSolidTransient) {
                    atomicAdd(solid_count_out, 1);
                }
                return;
            }
            int32_t ix = 0, iy = 0, iz = 0;
            unpack_voxel_key(keys_by_vid[vid], ix, iy, iz);
            int planar_nb = 0;
            for (int32_t dz = -1; dz <= 1; ++dz) {
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0 && dz == 0)
                            continue;
                        const int64_t slot = voxel_hash_lookup_slot(
                            fine_table, fine_mask, pack_voxel_key(ix + dx, iy + dy, iz + dz));
                        if (slot < 0)
                            continue;
                        const int32_t nvid = fine_payload_idx[slot];
                        if (nvid >= 0 &&
                            (solid_in[nvid] == kSolidPlanarPos || solid_in[nvid] == kSolidPlanarNeg)) {
                            ++planar_nb;
                        }
                    }
                }
            }
            const uint8_t next = (planar_nb >= 4) ? kSolidCorner : kSolidPorous;
            solid_out[vid] = next;
            // Lock 2 (corners): dense architectural corners/sills/cornices promoted to kSolidCorner
            // (spacing < 5.5cm) must also never be candidates for transient sky-see-through removal.
            if (next == kSolidCorner && fine_has_behind != nullptr &&
                fine_surfel_pos != nullptr && fine_surfel_pos[vid].w < 0.055f) {
                fine_has_behind[vid] = 0u;
            }
            if (solid_count_out != nullptr && next != kSolidPorous) {
                atomicAdd(solid_count_out, 1);
            }
        }

        // Pass 2 of LiDAR Solid Field: high-res multi-view ray pass-through rejection + behind-surface
        // detection + unoriented normal sign voting.
        // - Counts pass-through ONLY when measured farther LiDAR returns lie on BOTH opposite sides
        //   (or >= 3 of 4 cardinal spans [step_px, step_px+2]) around a voxel -> cleanly flags
        //   wrought-iron fences as POROUS with ~0% false positives on solid walls.
        // - Counts `behind_cnt` whenever a measured farther LiDAR surface lies directly behind the
        //   voxel in its 3x3 pixel neighborhood (gates sky-see-through transient detection).
        __global__ void accumulate_solid_passthrough_kernel(
            const float4* __restrict__ fine_surfel_pos,
            const float4* __restrict__ fine_surfel_nrm,
            const uint8_t* __restrict__ fine_solid,
            const size_t num_voxels,
            const float* __restrict__ w2c,
            const ProjectorCameraParams cam,
            const float* __restrict__ lidar_depth,
            const float* __restrict__ lidar_max_depth,
            int32_t* __restrict__ hit_cnt,
            int32_t* __restrict__ pass_cnt,
            int32_t* __restrict__ behind_cnt,
            int32_t* __restrict__ orient_votes) {
            const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (vid >= num_voxels)
                return;
            const uint8_t state = fine_solid[vid];
            if (state == kSolidTransient)
                return;

            const float4 sp = fine_surfel_pos[vid];
            const float3 p_c = make_float3(
                w2c[0] * sp.x + w2c[1] * sp.y + w2c[2] * sp.z + w2c[3],
                w2c[4] * sp.x + w2c[5] * sp.y + w2c[6] * sp.z + w2c[7],
                w2c[8] * sp.x + w2c[9] * sp.y + w2c[10] * sp.z + w2c[11]);
            const float dist2_c = p_c.x * p_c.x + p_c.y * p_c.y + p_c.z * p_c.z;
            if (dist2_c < cam.min_depth * cam.min_depth || dist2_c > cam.max_depth * cam.max_depth)
                return;
            float u = 0.0f, v = 0.0f;
            if (!project_camera_point(cam, p_c, u, v))
                return;
            const int px = static_cast<int>(floorf(u));
            const int py = static_cast<int>(floorf(v));
            if (px < 1 || px + 1 >= cam.width || py < 1 || py + 1 >= cam.height)
                return;

            const float dist_c = sqrtf(dist2_c);
            const float d_v = cam.use_radial_depth ? dist_c : p_c.z;
            if (!(d_v > 0.25f))
                return;

            // Check 3x3 front-most depth for occlusion and surface hit, and 3x3 max depth for behind_cnt.
            const float occ_thr = d_v - fmaxf(0.15f, 0.05f * d_v);
            const float hit_tol = fmaxf(0.08f, 0.03f * d_v);
            const float far_thr = d_v + fmaxf(0.30f, 0.08f * d_v);
            float z_min3 = 1e30f;
            float z_max3 = 0.0f;
            bool is_hit = false;
            for (int dy = -1; dy <= 1; ++dy) {
                const size_t row = static_cast<size_t>(py + dy) * static_cast<size_t>(cam.width);
                for (int dx = -1; dx <= 1; ++dx) {
                    const size_t q = row + static_cast<size_t>(px + dx);
                    const float d = lidar_depth[q];
                    if (d > 0.25f && isfinite(d)) {
                        z_min3 = fminf(z_min3, d);
                        if (fabsf(d - d_v) <= hit_tol)
                            is_hit = true;
                    }
                    if (lidar_max_depth != nullptr) {
                        const float dm = lidar_max_depth[q];
                        if (dm > z_max3 && isfinite(dm))
                            z_max3 = dm;
                    }
                }
            }
            // Skip occluded views (another wall stands strictly in front of this voxel).
            if (z_min3 < occ_thr)
                return;

            if (behind_cnt != nullptr && z_max3 > far_thr) {
                behind_cnt[vid] += 1;
            }
            if (state == kSolidPorous)
                return;

            if (is_hit) {
                hit_cnt[vid] += 1;
                if (orient_votes != nullptr && state == kSolidPlanarPos) {
                    const float4 sn = fine_surfel_nrm[vid];
                    const float3 n_c = make_float3(
                        w2c[0] * sn.x + w2c[1] * sn.y + w2c[2] * sn.z,
                        w2c[4] * sn.x + w2c[5] * sn.y + w2c[6] * sn.z,
                        w2c[8] * sn.x + w2c[9] * sn.y + w2c[10] * sn.z);
                    const float p_dot_n = p_c.x * n_c.x + p_c.y * n_c.y + p_c.z * n_c.z;
                    orient_votes[vid] += (p_dot_n <= 0.0f) ? 1 : -1;
                }
            }

            // Step ~3.4cm outside the bar center (just beyond the 3.0cm Pass-2 near splat cap)
            // so thin 1.5cm wrought-iron bars probe into the open gaps on both sides while
            // watertight <=4.2cm solid walls and >=10cm stone mullions remain 100% SOLID.
            const float proj_denom = (cam.model == static_cast<int>(::CameraModelType::PINHOLE))
                                         ? fmaxf(p_c.z, cam.min_depth)
                                         : dist_c;
            const int step_px = min(12, max(2, static_cast<int>(ceilf(cam.f_eff * 0.034f / proj_denom))));
            const int max_off = step_px + 2;
            if (px < max_off || px + max_off >= cam.width || py < max_off || py + max_off >= cam.height)
                return;

            const auto is_far = [&](const int qx, const int qy) -> bool {
                const float d = lidar_depth[static_cast<size_t>(qy) * static_cast<size_t>(cam.width) +
                                            static_cast<size_t>(qx)];
                return (d > far_thr && isfinite(d));
            };
            const bool far_l = is_far(px - step_px, py) || is_far(px - step_px - 1, py) || is_far(px - step_px - 2, py);
            const bool far_r = is_far(px + step_px, py) || is_far(px + step_px + 1, py) || is_far(px + step_px + 2, py);
            const bool far_u = is_far(px, py - step_px) || is_far(px, py - step_px - 1) || is_far(px, py - step_px - 2);
            const bool far_d = is_far(px, py + step_px) || is_far(px, py + step_px + 1) || is_far(px, py + step_px + 2);
            const int far_cnt = static_cast<int>(far_l) + static_cast<int>(far_r) +
                                static_cast<int>(far_u) + static_cast<int>(far_d);
            if ((far_l && far_r) || (far_u && far_d) || far_cnt >= 3) {
                pass_cnt[vid] += 1;
            }
        }

        __global__ void finalize_solid_voxels_kernel(
            const float4* __restrict__ fine_surfel_pos,
            uint8_t* __restrict__ fine_solid,
            uint8_t* __restrict__ fine_has_behind,
            const int32_t* __restrict__ hit_cnt,
            const int32_t* __restrict__ pass_cnt,
            const int32_t* __restrict__ behind_cnt,
            const int32_t* __restrict__ orient_votes,
            const size_t num_voxels,
            const bool oriented_normals) {
            const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (vid >= num_voxels)
                return;
            uint8_t state = fine_solid[vid];
            if (state != kSolidPorous && state != kSolidTransient) {
                if (pass_cnt != nullptr && hit_cnt != nullptr) {
                    const int32_t p = pass_cnt[vid];
                    const int32_t h = hit_cnt[vid];
                    // Wrought-iron fences open gaps mainly in roughly-perpendicular views (~15-35% of
                    // total views), whereas solid walls have ~0% opposite-side pass-through.
                    if (p >= 3 && p * 10 >= h) {
                        state = kSolidPorous;
                        fine_solid[vid] = kSolidPorous;
                    }
                }
                if (state == kSolidPlanarPos && !oriented_normals && orient_votes != nullptr && orient_votes[vid] < 0) {
                    state = kSolidPlanarNeg;
                    fine_solid[vid] = kSolidPlanarNeg;
                }
            }
            if (fine_has_behind != nullptr) {
                // Lock 2: Never flag dense planar SOLID masonry walls (spacing < 7.2cm) or static
                // planar facades with mostly direct surface hits (behind_cnt < hit_cnt / 3, e.g.
                // occasional window/eave pass-through) as transient sky-see-through candidates;
                // only sparse fleeting clusters or porous voxels with consistent background qualify.
                const bool is_planar_solid = (state == kSolidPlanarPos || state == kSolidPlanarNeg);
                const bool dense_solid_wall =
                    is_planar_solid &&
                    (fine_surfel_pos != nullptr && fine_surfel_pos[vid].w < 0.072f);
                const bool mostly_solid_facade =
                    is_planar_solid &&
                    hit_cnt != nullptr && behind_cnt != nullptr &&
                    hit_cnt[vid] >= 6 && behind_cnt[vid] * 3 < hit_cnt[vid];
                fine_has_behind[vid] =
                    (!dense_solid_wall && !mostly_solid_facade &&
                     behind_cnt != nullptr && behind_cnt[vid] >= 3)
                        ? 1u
                        : 0u;
            }
        }

        // Accumulates per-voxel sky-see-through evidence during training for voxels that have
        // measured static LiDAR behind them (fine_has_behind == 1): detects transient moving
        // objects baked into points3D (e.g., passing trucks/pedestrians) that are seen straight
        // through into pure smooth sky matching the SH3 skybox in other views.
        template <bool MaskU8>
        __global__ void accumulate_transient_sky_kernel(
            const float4* __restrict__ fine_surfel_pos,
            const float4* __restrict__ fine_surfel_line,
            const uint8_t* __restrict__ fine_solid,
            const uint8_t* __restrict__ fine_has_behind,
            const size_t num_voxels,
            const float* __restrict__ w2c,
            const ProjectorCameraParams cam,
            const float up_x,
            const float up_y,
            const float up_z,
            kernels::PhotoCHW photo_chw,
            const float* __restrict__ sky_sh_coeffs,
            const int sky_sh_degree,
            const float* __restrict__ exposure_ev_ptr,
            const void* __restrict__ mask_ptr,
            const float* __restrict__ lidar_depth,
            int32_t* __restrict__ sky_vis_cnt,
            int32_t* __restrict__ sky_see_cnt) {
            const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (vid >= num_voxels)
                return;
            if (fine_has_behind[vid] == 0u || fine_solid[vid] == kSolidTransient)
                return;
            // Protect static 1D linear structures (street lamp poles, railings, signposts) from
            // transient mis-marking when sub-pixel pose jitter places +/-2px corners onto sky.
            if (fine_surfel_line != nullptr && fine_surfel_line[vid].w > 0.0f)
                return;

            const float4 sp = fine_surfel_pos[vid];
            const float3 p_c = make_float3(
                w2c[0] * sp.x + w2c[1] * sp.y + w2c[2] * sp.z + w2c[3],
                w2c[4] * sp.x + w2c[5] * sp.y + w2c[6] * sp.z + w2c[7],
                w2c[8] * sp.x + w2c[9] * sp.y + w2c[10] * sp.z + w2c[11]);
            const float dist2_c = p_c.x * p_c.x + p_c.y * p_c.y + p_c.z * p_c.z;
            if (dist2_c < 0.36f || dist2_c > 144.0f) // [0.6m, 12.0m]
                return;
            const float dist_c = sqrtf(dist2_c);
            const float inv_d = 1.0f / dist_c;
            const float rcx = p_c.x * inv_d;
            const float rcy = p_c.y * inv_d;
            const float rcz = p_c.z * inv_d;
            // World-space camera->voxel unit ray direction (R_c2w * ray_c).
            const float dw_x = w2c[0] * rcx + w2c[4] * rcy + w2c[8] * rcz;
            const float dw_y = w2c[1] * rcx + w2c[5] * rcy + w2c[9] * rcz;
            const float dw_z = w2c[2] * rcx + w2c[6] * rcy + w2c[10] * rcz;
            const float elev_sin = dw_x * up_x + dw_y * up_y + dw_z * up_z;
            if (elev_sin <= 0.12f) // strictly above horizon (avoids horizon sun-glare on facades)
                return;

            float u = 0.0f, v = 0.0f;
            if (!project_camera_point(cam, p_c, u, v))
                return;
            const int px = static_cast<int>(floorf(u));
            const int py = static_cast<int>(floorf(v));
            if (px < 3 || px + 3 >= cam.width || py < 3 || py + 3 >= cam.height)
                return;

            const size_t W = static_cast<size_t>(cam.width);
            const size_t num_pixels = W * static_cast<size_t>(cam.height);
            const size_t pidx = static_cast<size_t>(py) * W + static_cast<size_t>(px);
            if (mask_ptr != nullptr) {
                for (int dy = -2; dy <= 2; ++dy) {
                    const size_t row = static_cast<size_t>(py + dy) * W;
                    for (int dx = -2; dx <= 2; ++dx) {
                        const size_t q = row + static_cast<size_t>(px + dx);
                        if constexpr (MaskU8) {
                            if (static_cast<const uint8_t*>(mask_ptr)[q] < 128u)
                                return;
                        } else {
                            if (static_cast<const float*>(mask_ptr)[q] < 0.5f)
                                return;
                        }
                    }
                }
            }
            const float d_v = cam.use_radial_depth ? dist_c : p_c.z;
            if (!(d_v > 0.30f))
                return;
            if (lidar_depth != nullptr) {
                const float dl = lidar_depth[pidx];
                if (dl > 0.25f && isfinite(dl) && dl < d_v - fmaxf(0.15f, 0.05f * d_v))
                    return; // occluded by closer static wall
            }

            sky_vis_cnt[vid] += 1;

            float sky_rgb[3];
            lfs::core::eval_skybox_sh_rgb_raw(sky_sh_coeffs, sky_sh_degree, dw_x, dw_y, dw_z, sky_rgb);
            float exp_gain = 1.0f;
            if (exposure_ev_ptr != nullptr) {
                const float ev = exposure_ev_ptr[0];
                if (isfinite(ev)) {
                    exp_gain = exp2f(fminf(fmaxf(ev, -4.0f), 4.0f));
                }
            }
            const float sr = fminf(fmaxf(sky_rgb[0] * exp_gain, 0.0f), 1.0f);
            const float sg = fminf(fmaxf(sky_rgb[1] * exp_gain, 0.0f), 1.0f);
            const float sb = fminf(fmaxf(sky_rgb[2] * exp_gain, 0.0f), 1.0f);

            // Lock 3: Require ultra-smooth sky patch (std < 0.012), real sky brightness or blue hue,
            // chromaticity neutrality (rejects warm/sunlit white plaster walls), AND center + all 4
            // corners tightly matching the actual SH3 skybox color (diff < 0.06, no blind bright-white
            // bypass that falsely punches holes through sunlit plaster facades).
            const auto pixel_matches_sky = [&](const size_t q) -> bool {
                const float pr = photo_chw[q];
                const float pg = photo_chw[num_pixels + q];
                const float pb = photo_chw[2 * num_pixels + q];
                if (!isfinite(pr) || !isfinite(pg) || !isfinite(pb))
                    return false;
                const float lum = 0.299f * pr + 0.587f * pg + 0.114f * pb;
                if (lum < 0.70f && (pb - pr) < 0.06f)
                    return false;
                if ((sr - sb) <= 0.03f && (pr - pb) > 0.02f)
                    return false;
                const float dr = pr - sr;
                const float dg = pg - sg;
                const float db = pb - sb;
                return (dr * dr + dg * dg + db * db) < (0.06f * 0.06f);
            };
            if (!pixel_matches_sky(pidx) ||
                !pixel_matches_sky(pidx - 2 * W - 2) || !pixel_matches_sky(pidx - 2 * W + 2) ||
                !pixel_matches_sky(pidx + 2 * W - 2) || !pixel_matches_sky(pidx + 2 * W + 2)) {
                return;
            }
            float sum_l = 0.0f;
            float sum_l2 = 0.0f;
            for (int dy = -2; dy <= 2; ++dy) {
                const size_t row = static_cast<size_t>(py + dy) * W;
                for (int dx = -2; dx <= 2; ++dx) {
                    const size_t q = row + static_cast<size_t>(px + dx);
                    const float lum =
                        0.299f * photo_chw[q] +
                        0.587f * photo_chw[num_pixels + q] +
                        0.114f * photo_chw[2 * num_pixels + q];
                    sum_l += lum;
                    sum_l2 += lum * lum;
                }
            }
            const float mean_l = sum_l * (1.0f / 25.0f);
            const float var_l = fmaxf(0.0f, sum_l2 * (1.0f / 25.0f) - mean_l * mean_l);
            if (var_l < 0.012f * 0.012f) {
                sky_see_cnt[vid] += 1;
            }
        }

        __global__ void mark_transient_voxels_kernel(
            const uint8_t* __restrict__ fine_has_behind,
            const int32_t* __restrict__ sky_vis_cnt,
            const int32_t* __restrict__ sky_see_cnt,
            const size_t num_voxels,
            uint8_t* __restrict__ fine_solid,
            int32_t* __restrict__ newly_marked_out) {
            const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (vid >= num_voxels)
                return;
            if (fine_solid[vid] == kSolidTransient || fine_has_behind[vid] == 0u)
                return;
            const int32_t vis = sky_vis_cnt[vid];
            const int32_t see = sky_see_cnt[vid];
            if (see >= 5 && vis > 0 && see * 2 >= vis) {
                fine_solid[vid] = kSolidTransient;
                if (newly_marked_out != nullptr) {
                    atomicAdd(newly_marked_out, 1);
                }
            }
        }

        __global__ void dilate_transient_voxels_kernel(
            const uint64_t* __restrict__ fine_table,
            const int32_t* __restrict__ fine_payload_idx,
            const size_t fine_mask,
            const uint64_t* __restrict__ keys_by_vid,
            const uint8_t* __restrict__ fine_has_behind,
            const int32_t* __restrict__ sky_vis_cnt,
            const int32_t* __restrict__ sky_see_cnt,
            const uint8_t* __restrict__ solid_in,
            const size_t num_voxels,
            uint8_t* __restrict__ solid_out,
            uint64_t* __restrict__ fine_subvoxel_mask,
            int32_t* __restrict__ total_transient_out) {
            const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (vid >= num_voxels)
                return;
            uint8_t st = solid_in[vid];
            if (st != kSolidTransient && fine_has_behind[vid] != 0u) {
                const int32_t vis = sky_vis_cnt[vid];
                const int32_t see = sky_see_cnt[vid];
                if (see >= 4 && vis > 0 && see * 3 >= vis) {
                    int32_t ix = 0, iy = 0, iz = 0;
                    unpack_voxel_key(keys_by_vid[vid], ix, iy, iz);
                    bool adj_trans = false;
                    for (int32_t dz = -1; dz <= 1 && !adj_trans; ++dz) {
                        for (int32_t dy = -1; dy <= 1 && !adj_trans; ++dy) {
                            for (int32_t dx = -1; dx <= 1; ++dx) {
                                if (dx == 0 && dy == 0 && dz == 0)
                                    continue;
                                const int64_t slot = voxel_hash_lookup_slot(
                                    fine_table, fine_mask, pack_voxel_key(ix + dx, iy + dy, iz + dz));
                                if (slot < 0)
                                    continue;
                                const int32_t nvid = fine_payload_idx[slot];
                                if (nvid >= 0 && solid_in[nvid] == kSolidTransient) {
                                    adj_trans = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (adj_trans) {
                        st = kSolidTransient;
                    }
                }
            }
            solid_out[vid] = st;
            if (st == kSolidTransient) {
                if (fine_subvoxel_mask != nullptr) {
                    fine_subvoxel_mask[vid] = 0ULL;
                }
                if (total_transient_out != nullptr) {
                    atomicAdd(total_transient_out, 1);
                }
            }
        }

        __global__ void assign_point_solid_kernel(
            const float* __restrict__ positions,
            const float* __restrict__ reflectivity,
            const float* __restrict__ planarity,
            const size_t num_points,
            const float inv_fine_voxel,
            const float retroreflector_threshold,
            const float zero_intensity_planarity_guard,
            const uint64_t* __restrict__ fine_table,
            const int32_t* __restrict__ fine_payload_idx,
            const uint8_t* __restrict__ fine_solid,
            const size_t fine_mask,
            uint8_t* __restrict__ point_solid_out) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_points)
                return;
            const float px = positions[i * 3 + 0];
            const float py = positions[i * 3 + 1];
            const float pz = positions[i * 3 + 2];
            if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) {
                point_solid_out[i] = kSolidPorous;
                return;
            }
            const int32_t fx = static_cast<int32_t>(floorf(px * inv_fine_voxel));
            const int32_t fy = static_cast<int32_t>(floorf(py * inv_fine_voxel));
            const int32_t fz = static_cast<int32_t>(floorf(pz * inv_fine_voxel));
            const int64_t slot = voxel_hash_lookup_slot(fine_table, fine_mask, pack_voxel_key(fx, fy, fz));
            if (slot < 0) {
                point_solid_out[i] = kSolidPorous;
                return;
            }
            const int32_t vid = fine_payload_idx[slot];
            uint8_t state = (vid >= 0) ? fine_solid[vid] : kSolidPorous;
            if (reflectivity != nullptr && state != kSolidPorous && state != kSolidTransient) {
                const float rv = reflectivity[i];
                if (isfinite(rv)) {
                    const float p_val = (planarity != nullptr && isfinite(planarity[i])) ? planarity[i] : 0.0f;
                    const bool saturated_retro =
                        (retroreflector_threshold > 0.0f && rv >= retroreflector_threshold);
                    const bool zero_edge_ghost =
                        (rv <= 0.0f && zero_intensity_planarity_guard > 0.0f &&
                         p_val < zero_intensity_planarity_guard);
                    if (saturated_retro || zero_edge_ghost) {
                        state = kSolidPorous;
                    }
                }
            }
            point_solid_out[i] = state;
        }

        __global__ void build_bridge_voxel_hash_kernel(
            const float4* __restrict__ fine_surfel_pos,
            const uint8_t* __restrict__ fine_solid,
            const size_t num_fine_voxels,
            const float inv_bridge_voxel,
            uint64_t* __restrict__ bridge_table,
            const size_t bridge_mask) {
            const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (vid >= num_fine_voxels)
                return;
            const uint8_t st = fine_solid[vid];
            if (st != kSolidPlanarPos && st != kSolidPlanarNeg)
                return;
            const float4 sp = fine_surfel_pos[vid];
            if (!isfinite(sp.x) || !isfinite(sp.y) || !isfinite(sp.z))
                return;
            const int32_t bx = static_cast<int32_t>(floorf(sp.x * inv_bridge_voxel));
            const int32_t by = static_cast<int32_t>(floorf(sp.y * inv_bridge_voxel));
            const int32_t bz = static_cast<int32_t>(floorf(sp.z * inv_bridge_voxel));
            voxel_hash_insert(bridge_table, bridge_mask, pack_voxel_key(bx, by, bz), nullptr);
        }

        __global__ void accumulate_bridge_field_kernel(
            const float4* __restrict__ fine_surfel_pos,
            const float4* __restrict__ fine_surfel_nrm,
            const uint8_t* __restrict__ fine_solid,
            const size_t num_fine_voxels,
            const float inv_bridge_voxel,
            const uint64_t* __restrict__ bridge_table,
            const int32_t* __restrict__ bridge_payload_idx,
            const size_t bridge_mask,
            float* __restrict__ bridge_pos,
            float* __restrict__ bridge_nrm,
            int32_t* __restrict__ bridge_cnt) {
            const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (vid >= num_fine_voxels)
                return;
            const uint8_t st = fine_solid[vid];
            if (st != kSolidPlanarPos && st != kSolidPlanarNeg)
                return;
            const float4 sp = fine_surfel_pos[vid];
            const float4 sn = fine_surfel_nrm[vid];
            if (!isfinite(sp.x) || !isfinite(sn.w) || sn.w < 0.65f)
                return;
            const float n2 = sn.x * sn.x + sn.y * sn.y + sn.z * sn.z;
            if (!isfinite(n2) || n2 < 0.5f)
                return;
            const int32_t bx = static_cast<int32_t>(floorf(sp.x * inv_bridge_voxel));
            const int32_t by = static_cast<int32_t>(floorf(sp.y * inv_bridge_voxel));
            const int32_t bz = static_cast<int32_t>(floorf(sp.z * inv_bridge_voxel));
            const int64_t slot = voxel_hash_lookup_slot(bridge_table, bridge_mask, pack_voxel_key(bx, by, bz));
            if (slot < 0)
                return;
            const int32_t bvid = bridge_payload_idx[slot];
            if (bvid < 0)
                return;

            const float sgn = (st == kSolidPlanarNeg) ? -1.0f : 1.0f;
            const float inv_n = sgn * rsqrtf(n2);
            const size_t base = static_cast<size_t>(bvid) * 4;
            atomicAdd(&bridge_pos[base + 0], sp.x);
            atomicAdd(&bridge_pos[base + 1], sp.y);
            atomicAdd(&bridge_pos[base + 2], sp.z);
            atomicAdd(&bridge_pos[base + 3], sp.w);
            atomicAdd(&bridge_cnt[static_cast<size_t>(bvid) * 2 + 0], 1);
            atomicAdd(&bridge_nrm[base + 0], sn.x * inv_n);
            atomicAdd(&bridge_nrm[base + 1], sn.y * inv_n);
            atomicAdd(&bridge_nrm[base + 2], sn.z * inv_n);
            atomicAdd(&bridge_nrm[base + 3], sn.w);
            atomicAdd(&bridge_cnt[static_cast<size_t>(bvid) * 2 + 1], 1);
        }

        __global__ void query_solid_phi_kernel(
            const float* __restrict__ query_points,
            const size_t num_queries,
            const uint64_t* __restrict__ fine_table,
            const int32_t* __restrict__ fine_payload_idx,
            const float4* __restrict__ fine_surfel_pos,
            const float4* __restrict__ fine_surfel_nrm,
            const uint8_t* __restrict__ fine_solid,
            const size_t fine_mask,
            const float inv_fine_voxel,
            const float fine_voxel_size,
            float* __restrict__ phi_out,
            uint8_t* __restrict__ valid_out) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_queries)
                return;
            const SolidPhiResult r = eval_solid_phi(
                fine_table, fine_payload_idx, fine_surfel_pos, fine_surfel_nrm, fine_solid,
                fine_mask, inv_fine_voxel, fine_voxel_size,
                query_points[i * 3 + 0], query_points[i * 3 + 1], query_points[i * 3 + 2]);
            phi_out[i] = r.valid ? r.phi : (2.0f * fine_voxel_size);
            valid_out[i] = r.valid ? 1u : 0u;
        }

        // Fast O(1)-in-cloud-size corridor radius kernel using the fine voxel hash + surfel centroids.
        // Each block evaluates one camera center over (2*search_r + 1)^3 local fine voxels.

    } // namespace

    void LidarPriorProjector::rebuild_bridge_hash(const cudaStream_t stream) {
        bridge_voxel_keys_ = core::Tensor{};
        bridge_voxel_payload_idx_ = core::Tensor{};
        bridge_surfel_pos_ = core::Tensor{};
        bridge_surfel_nrm_ = core::Tensor{};
        bridge_hash_mask_ = 0;
        num_bridge_surfels_ = 0;

        if (num_solid_surfels_ == 0 || num_fine_surfels_ == 0 || !fine_solid_.is_valid() ||
            !fine_surfel_pos_.is_valid() || !fine_surfel_nrm_.is_valid()) {
            return;
        }
        const int vox_blocks = static_cast<int>((num_fine_surfels_ + kThreads - 1) / kThreads);
        bridge_voxel_size_ = 0.50f;
        const size_t bridge_cap = std::min<size_t>(
            size_t{1} << 22, next_power_of_two(std::max<size_t>(16384, num_solid_surfels_ / 2)));
        bridge_voxel_keys_ = core::Tensor::empty({bridge_cap}, core::Device::CUDA, core::DataType::Int64);
        bridge_voxel_keys_.set_stream(stream);
        LFS_CUDA_CHECK(cudaMemsetAsync(bridge_voxel_keys_.data_ptr(), 0xFF, bridge_cap * sizeof(uint64_t), stream));
        bridge_hash_mask_ = bridge_cap - 1;

        build_bridge_voxel_hash_kernel<<<vox_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>()),
            fine_solid_.ptr<uint8_t>(),
            num_fine_surfels_,
            1.0f / bridge_voxel_size_,
            reinterpret_cast<uint64_t*>(bridge_voxel_keys_.data_ptr()),
            bridge_hash_mask_);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.bridge_hash");

        bridge_voxel_payload_idx_ = core::Tensor::empty({bridge_cap}, core::Device::CUDA, core::DataType::Int32);
        bridge_voxel_payload_idx_.set_stream(stream);
        core::Tensor bridge_cnt_dev = core::Tensor::zeros({1}, core::Device::CUDA, core::DataType::Int32);
        bridge_cnt_dev.set_stream(stream);
        launch_assign_voxel_payload_indices(
            reinterpret_cast<const uint64_t*>(bridge_voxel_keys_.data_ptr()),
            bridge_cap,
            bridge_voxel_payload_idx_.ptr<int32_t>(),
            bridge_cnt_dev.ptr<int32_t>(),
            stream);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.bridge_ids");

        int32_t num_bridge_host = 0;
        LFS_CUDA_CHECK(cudaMemcpyAsync(&num_bridge_host, bridge_cnt_dev.ptr<int32_t>(), sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        num_bridge_surfels_ = static_cast<size_t>(std::max<int32_t>(0, num_bridge_host));

        if (num_bridge_surfels_ > 0) {
            bridge_surfel_pos_ = core::Tensor::zeros({num_bridge_surfels_ * 4}, core::Device::CUDA, core::DataType::Float32);
            bridge_surfel_nrm_ = core::Tensor::zeros({num_bridge_surfels_ * 4}, core::Device::CUDA, core::DataType::Float32);
            core::Tensor bridge_cnt = core::Tensor::zeros({num_bridge_surfels_ * 2}, core::Device::CUDA, core::DataType::Int32);
            bridge_surfel_pos_.set_stream(stream);
            bridge_surfel_nrm_.set_stream(stream);
            bridge_cnt.set_stream(stream);

            accumulate_bridge_field_kernel<<<vox_blocks, kThreads, 0, stream>>>(
                reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>()),
                reinterpret_cast<const float4*>(fine_surfel_nrm_.ptr<float>()),
                fine_solid_.ptr<uint8_t>(),
                num_fine_surfels_,
                1.0f / bridge_voxel_size_,
                reinterpret_cast<const uint64_t*>(bridge_voxel_keys_.data_ptr()),
                bridge_voxel_payload_idx_.ptr<int32_t>(),
                bridge_hash_mask_,
                bridge_surfel_pos_.ptr<float>(),
                bridge_surfel_nrm_.ptr<float>(),
                bridge_cnt.ptr<int32_t>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.bridge_accum");

            launch_finalize_surfel_field(
                bridge_surfel_pos_.ptr<float>(),
                bridge_surfel_nrm_.ptr<float>(),
                nullptr,
                nullptr,
                bridge_cnt.ptr<int32_t>(),
                num_bridge_surfels_,
                stream);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.bridge_finalize");
        }
    }

    size_t LidarPriorProjector::build_solid_field(std::span<const std::shared_ptr<core::Camera>> cameras,
                                                  cudaStream_t stream,
                                                  const int max_views,
                                                  const int max_sweep_dim) {
        fine_solid_ = core::Tensor{};
        fine_has_behind_ = core::Tensor{};
        fine_sky_vis_cnt_ = core::Tensor{};
        fine_sky_see_through_cnt_ = core::Tensor{};
        point_solid_ = core::Tensor{};
        bridge_voxel_keys_ = core::Tensor{};
        bridge_voxel_payload_idx_ = core::Tensor{};
        bridge_surfel_pos_ = core::Tensor{};
        bridge_surfel_nrm_ = core::Tensor{};
        num_solid_surfels_ = 0;
        num_transient_surfels_ = 0;
        bridge_hash_mask_ = 0;
        num_bridge_surfels_ = 0;

        if (count_ == 0 || num_fine_surfels_ == 0 || fine_hash_mask_ == 0 ||
            !fine_voxel_keys_.is_valid() || !fine_voxel_payload_idx_.is_valid() ||
            !fine_surfel_pos_.is_valid() || !fine_surfel_nrm_.is_valid() || !fine_keys_by_vid_.is_valid()) {
            return 0;
        }

        stream = stream ? stream : core::getCurrentCUDAStream();
        const int vox_blocks = static_cast<int>((num_fine_surfels_ + kThreads - 1) / kThreads);

        core::Tensor geo_solid = core::Tensor::zeros({num_fine_surfels_}, core::Device::CUDA, core::DataType::UInt8);
        fine_solid_ = core::Tensor::zeros({num_fine_surfels_}, core::Device::CUDA, core::DataType::UInt8);
        fine_has_behind_ = core::Tensor::zeros({num_fine_surfels_}, core::Device::CUDA, core::DataType::UInt8);
        fine_sky_vis_cnt_ = core::Tensor::zeros({num_fine_surfels_}, core::Device::CUDA, core::DataType::Int32);
        fine_sky_see_through_cnt_ = core::Tensor::zeros({num_fine_surfels_}, core::Device::CUDA, core::DataType::Int32);
        geo_solid.set_stream(stream);
        fine_solid_.set_stream(stream);
        fine_has_behind_.set_stream(stream);
        fine_sky_vis_cnt_.set_stream(stream);
        fine_sky_see_through_cnt_.set_stream(stream);

        const float4* fine_line_ptr =
            (fine_surfel_line_.is_valid() && fine_surfel_line_.numel() == num_fine_surfels_ * 4)
                ? reinterpret_cast<const float4*>(fine_surfel_line_.ptr<float>())
                : nullptr;

        // Pass 1: 5x5x5 coplanar neighbor support + 2D tangent isotropy (isolated 1D linear voxels -> POROUS).
        classify_solid_voxels_geo_kernel<<<vox_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr()),
            fine_voxel_payload_idx_.ptr<int32_t>(),
            fine_hash_mask_,
            reinterpret_cast<const uint64_t*>(fine_keys_by_vid_.data_ptr()),
            reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>()),
            reinterpret_cast<const float4*>(fine_surfel_nrm_.ptr<float>()),
            fine_line_ptr,
            num_fine_surfels_,
            fine_voxel_size_,
            oriented_normals_,
            geo_solid.ptr<uint8_t>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_geo");

        // Pass 2: high-res multi-view ray pass-through rejection + behind-surface detection + orientation voting.
        // Uses tight <=1.5cm near splat radius (d <= 4.5m) so wrought-iron fence gaps open cleanly while
        // far background walls (>4.5m) stay watertight.
        core::Tensor hit_cnt;
        core::Tensor pass_cnt;
        core::Tensor behind_cnt;
        core::Tensor orient_votes;
        if (!cameras.empty() && max_views > 0 && max_sweep_dim >= 32) {
            struct SweepBuffersGuard {
                LidarPriorProjector* self;
                ~SweepBuffersGuard() { self->release_sweep_buffers(); }
            } sweep_guard{this};
            hit_cnt = core::Tensor::zeros({num_fine_surfels_}, core::Device::CUDA, core::DataType::Int32);
            pass_cnt = core::Tensor::zeros({num_fine_surfels_}, core::Device::CUDA, core::DataType::Int32);
            behind_cnt = core::Tensor::zeros({num_fine_surfels_}, core::Device::CUDA, core::DataType::Int32);
            hit_cnt.set_stream(stream);
            pass_cnt.set_stream(stream);
            behind_cnt.set_stream(stream);
            if (!oriented_normals_) {
                orient_votes = core::Tensor::zeros({num_fine_surfels_}, core::Device::CUDA, core::DataType::Int32);
                orient_votes.set_stream(stream);
            }
            const size_t total_cams = cameras.size();
            const size_t n_select = std::min(total_cams, static_cast<size_t>(max_views));
            const double step = static_cast<double>(total_cams) / static_cast<double>(n_select);
            for (size_t k = 0; k < n_select; ++k) {
                const size_t idx = std::min(total_cams - 1, static_cast<size_t>(std::floor(static_cast<double>(k) * step)));
                const auto& cam = cameras[idx];
                if (!cam || cam->world_view_transform_ptr() == nullptr)
                    continue;
                const int src_w = cam->image_width();
                const int src_h = cam->image_height();
                if (src_w <= 0 || src_h <= 0)
                    continue;
                const int max_dim = std::max(src_w, src_h);
                const float scale = (max_dim > max_sweep_dim)
                                        ? (static_cast<float>(max_sweep_dim) / static_cast<float>(max_dim))
                                        : 1.0f;
                const int sw = std::max(32, static_cast<int>(std::lround(static_cast<float>(src_w) * scale)));
                const int sh = std::max(32, static_cast<int>(std::lround(static_cast<float>(src_h) * scale)));
                if (!project_depth_only(*cam, sw, sh, sweep_depth_, stream, 0, 0,
                                        /*max_near_splat_radius=*/0.030f, /*near_max_dist=*/4.5f,
                                        &sweep_max_depth_, /*radius_mult=*/0.85f))
                    continue;
                const ProjectorCameraParams cp = build_camera_params(
                    *cam, sw, sh, 0, 0, config_, oriented_normals_);
                accumulate_solid_passthrough_kernel<<<vox_blocks, kThreads, 0, stream>>>(
                    reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>()),
                    reinterpret_cast<const float4*>(fine_surfel_nrm_.ptr<float>()),
                    geo_solid.ptr<uint8_t>(),
                    num_fine_surfels_,
                    cam->world_view_transform_ptr(),
                    cp,
                    sweep_depth_.ptr<float>(),
                    sweep_max_depth_.ptr<float>(),
                    hit_cnt.ptr<int32_t>(),
                    pass_cnt.ptr<int32_t>(),
                    behind_cnt.ptr<int32_t>(),
                    orient_votes.is_valid() ? orient_votes.ptr<int32_t>() : nullptr);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_passthrough");
            }
        }

        // Pass 3: reject pass-through planar voxels (wrought-iron fences) to POROUS, record behind flag
        // (gating out dense solid masonry walls), and orient unoriented planar voxel normals.
        finalize_solid_voxels_kernel<<<vox_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>()),
            geo_solid.ptr<uint8_t>(),
            fine_has_behind_.ptr<uint8_t>(),
            hit_cnt.is_valid() ? hit_cnt.ptr<int32_t>() : nullptr,
            pass_cnt.is_valid() ? pass_cnt.ptr<int32_t>() : nullptr,
            behind_cnt.is_valid() ? behind_cnt.ptr<int32_t>() : nullptr,
            orient_votes.is_valid() ? orient_votes.ptr<int32_t>() : nullptr,
            num_fine_surfels_,
            oriented_normals_);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_finalize");

        // Pass 4 (AFTER pass-through rejection): promote 90-deg stone corners, parapet sill lips,
        // cornice edges, and curved vault ribs touching >= 4 surviving planar SOLID voxels to kSolidCorner
        // (free-standing porous wrought-iron bars have 0 planar SOLID neighbors and stay POROUS).
        core::Tensor solid_cnt_dev = core::Tensor::zeros({1}, core::Device::CUDA, core::DataType::Int32);
        solid_cnt_dev.set_stream(stream);
        promote_solid_corners_kernel<<<vox_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr()),
            fine_voxel_payload_idx_.ptr<int32_t>(),
            fine_hash_mask_,
            reinterpret_cast<const uint64_t*>(fine_keys_by_vid_.data_ptr()),
            reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>()),
            geo_solid.ptr<uint8_t>(),
            num_fine_surfels_,
            fine_solid_.ptr<uint8_t>(),
            fine_has_behind_.ptr<uint8_t>(),
            solid_cnt_dev.ptr<int32_t>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_corners");

        int32_t solid_cnt_host = 0;
        LFS_CUDA_CHECK(cudaMemcpyAsync(&solid_cnt_host, solid_cnt_dev.ptr<int32_t>(), sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        num_solid_surfels_ = static_cast<size_t>(std::max<int32_t>(0, solid_cnt_host));

        // Pass 5: map per-voxel solid state to per-point solid mask and build 0.50m planar bridge hash.
        point_solid_ = core::Tensor::zeros({count_}, core::Device::CUDA, core::DataType::UInt8);
        point_solid_.set_stream(stream);
        const int pt_blocks = static_cast<int>((count_ + kThreads - 1) / kThreads);
        assign_point_solid_kernel<<<pt_blocks, kThreads, 0, stream>>>(
            positions_.ptr<float>(),
            reflectivity_.is_valid() ? reflectivity_.ptr<float>() : nullptr,
            planarity_.is_valid() ? planarity_.ptr<float>() : nullptr,
            count_,
            1.0f / fine_voxel_size_,
            config_.retroreflector_threshold,
            config_.zero_intensity_planarity_guard,
            reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr()),
            fine_voxel_payload_idx_.ptr<int32_t>(),
            fine_solid_.ptr<uint8_t>(),
            fine_hash_mask_,
            point_solid_.ptr<uint8_t>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.point_solid");

        rebuild_bridge_hash(stream);
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        LOG_INFO("LiDAR Solid Field initialized: %zu / %zu fine voxels SOLID (%.1f%%), %zu planar bridge cells (0.50m)",
                 num_solid_surfels_, num_fine_surfels_,
                 num_fine_surfels_ > 0
                     ? (100.0 * static_cast<double>(num_solid_surfels_) / static_cast<double>(num_fine_surfels_))
                     : 0.0,
                 num_bridge_surfels_);
        return num_solid_surfels_;
    }

    void LidarPriorProjector::accumulate_transient_sky_evidence(const core::Camera& cam,
                                                                const int width,
                                                                const int height,
                                                                const std::array<float, 3>& up_axis,
                                                                const core::Tensor& photo_chw,
                                                                const core::Tensor& sky_sh_coeffs,
                                                                const int sky_sh_degree,
                                                                const float* exposure_ev_ptr,
                                                                const core::Tensor& mask,
                                                                const core::Tensor& lidar_depth,
                                                                cudaStream_t stream,
                                                                const int tile_x_offset,
                                                                const int tile_y_offset,
                                                                const int full_width,
                                                                const int full_height) {
        if (!has_solid_field() || !fine_has_behind_.is_valid() ||
            !fine_sky_vis_cnt_.is_valid() || !fine_sky_see_through_cnt_.is_valid() ||
            width <= 6 || height <= 6) {
            return;
        }
        const float* w2c = cam.world_view_transform_ptr();
        if (w2c == nullptr)
            return;
        if (!photo_chw.is_valid() || photo_chw.device() != core::Device::CUDA ||
            (photo_chw.dtype() != core::DataType::Float32 && photo_chw.dtype() != core::DataType::UInt8) ||
            photo_chw.ndim() != 3 ||
            photo_chw.shape()[0] != 3 ||
            photo_chw.shape()[1] != static_cast<size_t>(height) ||
            photo_chw.shape()[2] != static_cast<size_t>(width)) {
            return;
        }
        if (!sky_sh_coeffs.is_valid() || sky_sh_coeffs.device() != core::Device::CUDA ||
            sky_sh_coeffs.dtype() != core::DataType::Float32) {
            return;
        }
        const int deg = std::clamp(sky_sh_degree, 0, 3);
        const size_t need_sh = static_cast<size_t>((deg + 1) * (deg + 1)) * 3u;
        if (sky_sh_coeffs.numel() < need_sh)
            return;

        stream = stream ? stream : core::getCurrentCUDAStream();
        core::Tensor photo_c;
        const auto photo = prepare_photo(photo_chw, photo_c, stream);
        const core::Tensor sky_c = sky_sh_coeffs.is_contiguous() ? sky_sh_coeffs : sky_sh_coeffs.contiguous();
        sky_c.sync_to_stream(stream);

        const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        const float* depth_ptr = nullptr;
        core::Tensor depth_c;
        if (lidar_depth.is_valid() && lidar_depth.device() == core::Device::CUDA &&
            lidar_depth.dtype() == core::DataType::Float32 && lidar_depth.numel() == num_pixels) {
            depth_c = lidar_depth.is_contiguous() ? lidar_depth : lidar_depth.contiguous();
            depth_c.sync_to_stream(stream);
            depth_ptr = depth_c.ptr<float>();
        }

        const void* mask_ptr = nullptr;
        bool mask_u8 = false;
        core::Tensor mask_c;
        if (mask.is_valid() && mask.device() == core::Device::CUDA && mask.numel() == num_pixels &&
            (mask.dtype() == core::DataType::UInt8 || mask.dtype() == core::DataType::Float32)) {
            mask_c = mask.is_contiguous() ? mask : mask.contiguous();
            mask_c.sync_to_stream(stream);
            mask_ptr = mask_c.data_ptr();
            mask_u8 = (mask_c.dtype() == core::DataType::UInt8);
        }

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

        ProjectorCameraParams cp = build_camera_params(
            cam, width, height, tile_x_offset, tile_y_offset, config_, oriented_normals_,
            full_width, full_height);
        const int vox_blocks = static_cast<int>((num_fine_surfels_ + kThreads - 1) / kThreads);
        const float4* fine_line_ptr =
            (fine_surfel_line_.is_valid() && fine_surfel_line_.numel() == num_fine_surfels_ * 4)
                ? reinterpret_cast<const float4*>(fine_surfel_line_.ptr<float>())
                : nullptr;
        if (mask_u8) {
            accumulate_transient_sky_kernel<true><<<vox_blocks, kThreads, 0, stream>>>(
                reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>()),
                fine_line_ptr,
                fine_solid_.ptr<uint8_t>(),
                fine_has_behind_.ptr<uint8_t>(),
                num_fine_surfels_,
                w2c,
                cp,
                ux, uy, uz,
                photo,
                sky_c.ptr<float>(),
                deg,
                exposure_ev_ptr,
                mask_ptr,
                depth_ptr,
                fine_sky_vis_cnt_.ptr<int32_t>(),
                fine_sky_see_through_cnt_.ptr<int32_t>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.transient_sky_accum");
        } else {
            accumulate_transient_sky_kernel<false><<<vox_blocks, kThreads, 0, stream>>>(
                reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>()),
                fine_line_ptr,
                fine_solid_.ptr<uint8_t>(),
                fine_has_behind_.ptr<uint8_t>(),
                num_fine_surfels_,
                w2c,
                cp,
                ux, uy, uz,
                photo,
                sky_c.ptr<float>(),
                deg,
                exposure_ev_ptr,
                mask_ptr,
                depth_ptr,
                fine_sky_vis_cnt_.ptr<int32_t>(),
                fine_sky_see_through_cnt_.ptr<int32_t>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.transient_sky_accum");
        }
    }

    size_t LidarPriorProjector::finalize_transient_voxels(cudaStream_t stream) {
        if (!has_solid_field() || !fine_has_behind_.is_valid() ||
            !fine_sky_vis_cnt_.is_valid() || !fine_sky_see_through_cnt_.is_valid()) {
            return num_transient_surfels_;
        }
        stream = stream ? stream : core::getCurrentCUDAStream();
        const int vox_blocks = static_cast<int>((num_fine_surfels_ + kThreads - 1) / kThreads);
        core::Tensor cnt_dev = core::Tensor::zeros({2}, core::Device::CUDA, core::DataType::Int32);
        cnt_dev.set_stream(stream);

        mark_transient_voxels_kernel<<<vox_blocks, kThreads, 0, stream>>>(
            fine_has_behind_.ptr<uint8_t>(),
            fine_sky_vis_cnt_.ptr<int32_t>(),
            fine_sky_see_through_cnt_.ptr<int32_t>(),
            num_fine_surfels_,
            fine_solid_.ptr<uint8_t>(),
            cnt_dev.ptr<int32_t>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.transient_mark");

        core::Tensor dilated = core::Tensor::empty({num_fine_surfels_}, core::Device::CUDA, core::DataType::UInt8);
        dilated.set_stream(stream);
        dilate_transient_voxels_kernel<<<vox_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr()),
            fine_voxel_payload_idx_.ptr<int32_t>(),
            fine_hash_mask_,
            reinterpret_cast<const uint64_t*>(fine_keys_by_vid_.data_ptr()),
            fine_has_behind_.ptr<uint8_t>(),
            fine_sky_vis_cnt_.ptr<int32_t>(),
            fine_sky_see_through_cnt_.ptr<int32_t>(),
            fine_solid_.ptr<uint8_t>(),
            num_fine_surfels_,
            dilated.ptr<uint8_t>(),
            fine_subvoxel_mask_.is_valid() ? reinterpret_cast<uint64_t*>(fine_subvoxel_mask_.data_ptr()) : nullptr,
            cnt_dev.ptr<int32_t>() + 1);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.transient_dilate");
        fine_solid_ = std::move(dilated);

        int32_t cnt_host[2] = {0, 0};
        LFS_CUDA_CHECK(cudaMemcpyAsync(cnt_host, cnt_dev.ptr<int32_t>(), 2 * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        const size_t prev_trans = num_transient_surfels_;
        num_transient_surfels_ = static_cast<size_t>(std::max<int32_t>(0, cnt_host[1]));
        if (num_transient_surfels_ > prev_trans) {
            const int pt_blocks = static_cast<int>((count_ + kThreads - 1) / kThreads);
            assign_point_solid_kernel<<<pt_blocks, kThreads, 0, stream>>>(
                positions_.ptr<float>(),
                reflectivity_.is_valid() ? reflectivity_.ptr<float>() : nullptr,
                planarity_.is_valid() ? planarity_.ptr<float>() : nullptr,
                count_,
                1.0f / fine_voxel_size_,
                config_.retroreflector_threshold,
                config_.zero_intensity_planarity_guard,
                reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr()),
                fine_voxel_payload_idx_.ptr<int32_t>(),
                fine_solid_.ptr<uint8_t>(),
                fine_hash_mask_,
                point_solid_.ptr<uint8_t>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.transient_point_solid");
            rebuild_bridge_hash(stream);
            LOG_INFO("LiDAR transient sky-see-through filter: %zu / %zu fine voxels marked TRANSIENT (+%zu new), rebuilt %zu bridge cells",
                     num_transient_surfels_, num_fine_surfels_,
                     num_transient_surfels_ - prev_trans, num_bridge_surfels_);
        }
        return num_transient_surfels_;
    }

    void LidarPriorProjector::release_transient_evidence() {
        fine_has_behind_ = {};
        fine_sky_vis_cnt_ = {};
        fine_sky_see_through_cnt_ = {};
        fine_keys_by_vid_ = {};
    }

    bool LidarPriorProjector::query_solid_phi(const core::Tensor& points,
                                              core::Tensor& phi_out,
                                              core::Tensor& valid_out,
                                              cudaStream_t stream) const {
        if (!has_solid_field() || !points.is_valid() || points.ndim() != 2 || points.shape()[1] != 3 ||
            points.shape()[0] == 0) {
            return false;
        }
        stream = stream ? stream : core::getCurrentCUDAStream();
        const size_t n = points.shape()[0];
        core::Tensor pts = (points.device() == core::Device::CUDA && points.dtype() == core::DataType::Float32 &&
                            points.is_contiguous())
                               ? points
                               : points.to(core::DataType::Float32).cuda().contiguous();
        pts.sync_to_stream(stream);
        if (!phi_out.is_valid() || phi_out.ndim() != 1 || phi_out.shape()[0] != n ||
            phi_out.device() != core::Device::CUDA || phi_out.dtype() != core::DataType::Float32) {
            phi_out = core::Tensor::empty({n}, core::Device::CUDA, core::DataType::Float32);
        }
        if (!valid_out.is_valid() || valid_out.ndim() != 1 || valid_out.shape()[0] != n ||
            valid_out.device() != core::Device::CUDA || valid_out.dtype() != core::DataType::UInt8) {
            valid_out = core::Tensor::empty({n}, core::Device::CUDA, core::DataType::UInt8);
        }
        phi_out.set_stream(stream);
        valid_out.set_stream(stream);

        const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
        query_solid_phi_kernel<<<blocks, kThreads, 0, stream>>>(
            pts.ptr<float>(), n,
            reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr()),
            fine_voxel_payload_idx_.ptr<int32_t>(),
            reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>()),
            reinterpret_cast<const float4*>(fine_surfel_nrm_.ptr<float>()),
            fine_solid_.ptr<uint8_t>(),
            fine_hash_mask_, 1.0f / fine_voxel_size_, fine_voxel_size_,
            phi_out.ptr<float>(), valid_out.ptr<uint8_t>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.query_solid_phi");
        return true;
    }

    bool LidarPriorProjector::project_solid_labels(const core::Camera& cam,
                                                   const int width,
                                                   const int height,
                                                   const std::array<float, 3>& up_axis,
                                                   core::Tensor& fg_render_mask_out,
                                                   core::Tensor& fg_sky_bwd_mask_out,
                                                   core::Tensor& behind_porous_mask_out,
                                                   core::Tensor& solid_depth_out,
                                                   cudaStream_t stream,
                                                   const int tile_x_offset,
                                                   const int tile_y_offset,
                                                   const core::Tensor& photo_chw,
                                                   const int full_width,
                                                   const int full_height) {
        if (!has_solid_field() || !point_solid_.is_valid() || count_ == 0 || width <= 0 || height <= 0)
            return false;
        const float* w2c = cam.world_view_transform_ptr();
        if (w2c == nullptr)
            return false;

        stream = stream ? stream : core::getCurrentCUDAStream();
        auto* scratch = ensure_work_buffers(width, height, stream);

        const size_t H = static_cast<size_t>(height);
        const size_t W = static_cast<size_t>(width);
        const size_t num_pixels = H * W;
        auto ensure_u8 = [&](core::Tensor& t) {
            if (!t.is_valid() || t.ndim() != 2 || t.shape()[0] != H || t.shape()[1] != W ||
                t.device() != core::Device::CUDA || t.dtype() != core::DataType::UInt8) {
                t = core::Tensor::empty({H, W}, core::Device::CUDA, core::DataType::UInt8);
            }
            t.set_stream(stream);
        };
        ensure_u8(fg_render_mask_out);
        ensure_u8(fg_sky_bwd_mask_out);
        ensure_u8(behind_porous_mask_out);
        if (!solid_depth_out.is_valid() || solid_depth_out.ndim() != 2 ||
            solid_depth_out.shape()[0] != H || solid_depth_out.shape()[1] != W ||
            solid_depth_out.device() != core::Device::CUDA || solid_depth_out.dtype() != core::DataType::Float32) {
            solid_depth_out = core::Tensor::empty({H, W}, core::Device::CUDA, core::DataType::Float32);
        }
        solid_depth_out.set_stream(stream);

        ProjectorCameraParams cp = build_camera_params(
            cam, width, height, tile_x_offset, tile_y_offset, config_, /*oriented_normals=*/false,
            full_width, full_height);
        const auto rays = kernels::cache_camera_rays(cp, stream, tile_x_offset, tile_y_offset, full_width, full_height);
        const int pixel_blocks = static_cast<int>((num_pixels + kThreads - 1) / kThreads);
        const int point_blocks = static_cast<int>((count_ + kThreads - 1) / kThreads);
        auto* zbuf_solid = reinterpret_cast<uint32_t*>(scratch);
        auto* solid_min_h = scratch + 3 * num_pixels;
        auto* solid_max_h = solid_min_h + num_pixels;
        auto* zbuf_porous = zbuf_solid + num_pixels;
        auto* zbuf_porous_far = zbuf_porous + num_pixels;
        auto* visual_barrier = reinterpret_cast<uint8_t*>(solid_max_h + num_pixels);

        clear_solid_zbuf_kernel<<<pixel_blocks, kThreads, 0, stream>>>(
            cp, zbuf_solid, zbuf_porous, zbuf_porous_far, visual_barrier);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_label_clear");

        if (visual_point_count_ > 0 && visual_points_.is_valid()) {
            const int vis_blocks = static_cast<int>((visual_point_count_ + kThreads - 1) / kThreads);
            splat_visual_barrier_kernel<<<vis_blocks, kThreads, 0, stream>>>(
                visual_points_.ptr<float>(), visual_point_count_, w2c, cp,
                visual_barrier);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.visual_barrier_splat");
        }

        const auto splat = direct_rays(cp) ? splat_solid_and_porous_zbuf_kernel<true> : splat_solid_and_porous_zbuf_kernel<false>;
        splat<<<point_blocks, kThreads, 0, stream>>>(
            positions_.ptr<float>(), normals_.ptr<float>(), radii_.ptr<float>(),
            planarity_.is_valid() ? planarity_.ptr<float>() : nullptr,
            point_solid_.ptr<uint8_t>(), count_, w2c, cp,
            zbuf_solid, zbuf_porous, zbuf_porous_far);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_label_splat");

        const int r_e = std::clamp(cp.erosion_px + 1, 2, 4);
        const int r_hole = std::clamp(static_cast<int>(std::lround(0.025f * cp.f_eff)), 12, 32);
        solid_minmax_h_kernel<<<pixel_blocks, kThreads, 0, stream>>>(
            zbuf_solid, solid_min_h, solid_max_h, width, height, r_e);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_label_minmax_h");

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
            photo_chw.shape()[1] == H && photo_chw.shape()[2] == W) {
            photo = prepare_photo(photo_chw, photo_c, stream);
        }

        const auto finalize = direct_rays(cp) ? finalize_solid_labels_kernel<true> : finalize_solid_labels_kernel<false>;
        finalize<<<pixel_blocks, kThreads, 0, stream>>>(
            zbuf_solid, zbuf_porous, zbuf_porous_far,
            solid_min_h, solid_max_h,
            w2c, cp, r_e, r_hole, ux, uy, uz,
            visual_barrier,
            photo,
            fg_render_mask_out.ptr<uint8_t>(),
            fg_sky_bwd_mask_out.ptr<uint8_t>(),
            behind_porous_mask_out.ptr<uint8_t>(),
            solid_depth_out.ptr<float>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_label_finalize");
        return true;
    }

    bool LidarPriorProjector::project_solid_depth_only(const core::Camera& cam,
                                                       const int width,
                                                       const int height,
                                                       core::Tensor& solid_depth_out,
                                                       cudaStream_t stream,
                                                       const int tile_x_offset,
                                                       const int tile_y_offset,
                                                       const int full_width,
                                                       const int full_height) {
        if (!has_solid_field() || !point_solid_.is_valid() || count_ == 0 || width <= 0 || height <= 0)
            return false;
        const float* w2c = cam.world_view_transform_ptr();
        if (w2c == nullptr)
            return false;

        stream = stream ? stream : core::getCurrentCUDAStream();
        auto* scratch = ensure_work_buffers(width, height, stream);

        const size_t H = static_cast<size_t>(height);
        const size_t W = static_cast<size_t>(width);
        const size_t num_pixels = H * W;
        if (!solid_depth_out.is_valid() || solid_depth_out.ndim() != 2 ||
            solid_depth_out.shape()[0] != H || solid_depth_out.shape()[1] != W ||
            solid_depth_out.device() != core::Device::CUDA || solid_depth_out.dtype() != core::DataType::Float32) {
            solid_depth_out = core::Tensor::empty({H, W}, core::Device::CUDA, core::DataType::Float32);
        }
        solid_depth_out.set_stream(stream);

        ProjectorCameraParams cp = build_camera_params(
            cam, width, height, tile_x_offset, tile_y_offset, config_, /*oriented_normals=*/false,
            full_width, full_height);
        const auto rays = kernels::cache_camera_rays(cp, stream, tile_x_offset, tile_y_offset, full_width, full_height);
        const int pixel_blocks = static_cast<int>((num_pixels + kThreads - 1) / kThreads);
        const int point_blocks = static_cast<int>((count_ + kThreads - 1) / kThreads);
        auto* zbuf_solid = reinterpret_cast<uint32_t*>(scratch);
        auto* solid_min_h = scratch + 3 * num_pixels;
        auto* solid_max_h = solid_min_h + num_pixels;

        clear_solid_zbuf_kernel<<<pixel_blocks, kThreads, 0, stream>>>(
            cp, zbuf_solid, nullptr, nullptr, nullptr);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_depth_clear");

        const auto splat = direct_rays(cp) ? splat_solid_and_porous_zbuf_kernel<true> : splat_solid_and_porous_zbuf_kernel<false>;
        splat<<<point_blocks, kThreads, 0, stream>>>(
            positions_.ptr<float>(), normals_.ptr<float>(), radii_.ptr<float>(),
            planarity_.is_valid() ? planarity_.ptr<float>() : nullptr,
            point_solid_.ptr<uint8_t>(), count_, w2c, cp,
            zbuf_solid, nullptr, nullptr);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_depth_splat");

        const int r_e = std::clamp(cp.erosion_px + 1, 2, 4);
        solid_minmax_h_kernel<<<pixel_blocks, kThreads, 0, stream>>>(
            zbuf_solid, solid_min_h, solid_max_h, width, height, r_e);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_depth_minmax_h");

        const auto finalize = direct_rays(cp) ? finalize_solid_labels_kernel<true> : finalize_solid_labels_kernel<false>;
        finalize<<<pixel_blocks, kThreads, 0, stream>>>(
            zbuf_solid, nullptr, nullptr,
            solid_min_h, solid_max_h,
            w2c, cp, r_e, /*r_hole=*/0, 0.0f, -1.0f, 0.0f,
            nullptr, nullptr,
            nullptr, nullptr, nullptr,
            solid_depth_out.ptr<float>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.solid_depth_finalize");
        return true;
    }

    namespace {
        __global__ void apply_ignore_mask_to_sky_and_seal_maps_kernel(
            const float* __restrict__ mask_f32,
            const uint8_t* __restrict__ mask_u8,
            const bool* __restrict__ mask_bool,
            const bool segment_and_ignore,
            const size_t num_pixels,
            uint8_t* __restrict__ fg_bwd_mask,
            float* __restrict__ seal_depth,
            float* __restrict__ solid_depth) {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels)
                return;
            constexpr float kKeepMin = 250.5f / 255.0f;
            bool ignored = false;
            if (mask_f32 != nullptr) {
                const float v = mask_f32[idx];
                ignored = segment_and_ignore ? !(v > kKeepMin) : !(v >= 0.5f);
            } else if (mask_u8 != nullptr) {
                const uint8_t v = mask_u8[idx];
                ignored = segment_and_ignore ? (v <= 250u) : (v == 0u);
            } else if (mask_bool != nullptr) {
                ignored = !mask_bool[idx];
            } else {
                return;
            }
            if (!ignored)
                return;
            if (fg_bwd_mask != nullptr)
                fg_bwd_mask[idx] = 255u;
            if (seal_depth != nullptr)
                seal_depth[idx] = 0.0f;
            if (solid_depth != nullptr)
                solid_depth[idx] = 0.0f;
        }
    } // namespace

    void LidarPriorProjector::apply_ignore_mask_to_sky_and_seal_maps(const core::Tensor& mask,
                                                                     const bool segment_and_ignore,
                                                                     core::Tensor* fg_bwd_mask,
                                                                     core::Tensor* seal_depth,
                                                                     core::Tensor* solid_depth,
                                                                     cudaStream_t stream) {
        if (!mask.is_valid() || mask.numel() == 0)
            return;
        stream = stream ? stream : core::getCurrentCUDAStream();
        core::Tensor m = mask;
        if (m.ndim() == 3 && m.shape()[0] == 1)
            m = m.squeeze(0);
        if (m.ndim() != 2) {
            LOG_WARN("apply_ignore_mask_to_sky_and_seal_maps: ignoring mask with unsupported ndim=%zu",
                     m.ndim());
            return;
        }
        if (m.device() != core::Device::CUDA) {
            const core::CUDAStreamGuard guard(stream);
            m = m.cuda();
        }
        if (!m.is_contiguous()) {
            const core::CUDAStreamGuard guard(stream);
            m = m.contiguous();
        }
        m.sync_to_stream(stream);
        const size_t H = m.shape()[0];
        const size_t W = m.shape()[1];
        const size_t num_pixels = H * W;
        if (num_pixels == 0)
            return;

        uint8_t* fg_ptr = nullptr;
        if (fg_bwd_mask != nullptr && fg_bwd_mask->is_valid()) {
            if (fg_bwd_mask->device() == core::Device::CUDA &&
                fg_bwd_mask->dtype() == core::DataType::UInt8 &&
                fg_bwd_mask->is_contiguous() &&
                fg_bwd_mask->ndim() == 2 &&
                fg_bwd_mask->shape()[0] == H && fg_bwd_mask->shape()[1] == W) {
                fg_bwd_mask->sync_to_stream(stream);
                fg_ptr = fg_bwd_mask->ptr<uint8_t>();
            } else {
                LOG_WARN("apply_ignore_mask_to_sky_and_seal_maps: skipping fg_bwd_mask due to layout/shape mismatch");
            }
        }
        float* seal_ptr = nullptr;
        if (seal_depth != nullptr && seal_depth->is_valid()) {
            if (seal_depth->device() == core::Device::CUDA &&
                seal_depth->dtype() == core::DataType::Float32 &&
                seal_depth->is_contiguous() &&
                seal_depth->ndim() == 2 &&
                seal_depth->shape()[0] == H && seal_depth->shape()[1] == W) {
                seal_depth->sync_to_stream(stream);
                seal_ptr = seal_depth->ptr<float>();
            } else {
                LOG_WARN("apply_ignore_mask_to_sky_and_seal_maps: skipping seal_depth due to layout/shape mismatch");
            }
        }
        float* solid_ptr = nullptr;
        if (solid_depth != nullptr && solid_depth->is_valid()) {
            if (solid_depth->device() == core::Device::CUDA &&
                solid_depth->dtype() == core::DataType::Float32 &&
                solid_depth->is_contiguous() &&
                solid_depth->ndim() == 2 &&
                solid_depth->shape()[0] == H && solid_depth->shape()[1] == W) {
                solid_depth->sync_to_stream(stream);
                solid_ptr = solid_depth->ptr<float>();
            } else {
                LOG_WARN("apply_ignore_mask_to_sky_and_seal_maps: skipping solid_depth due to layout/shape mismatch");
            }
        }
        if (fg_ptr == nullptr && seal_ptr == nullptr && solid_ptr == nullptr)
            return;

        const float* mf = (m.dtype() == core::DataType::Float32) ? m.ptr<float>() : nullptr;
        const uint8_t* mu = (m.dtype() == core::DataType::UInt8) ? m.ptr<uint8_t>() : nullptr;
        const bool* mb = (m.dtype() == core::DataType::Bool) ? m.ptr<bool>() : nullptr;
        if (mf == nullptr && mu == nullptr && mb == nullptr) {
            LOG_WARN("apply_ignore_mask_to_sky_and_seal_maps: skipping mask with unsupported dtype");
            return;
        }

        const int blocks = static_cast<int>((num_pixels + kThreads - 1) / kThreads);
        apply_ignore_mask_to_sky_and_seal_maps_kernel<<<blocks, kThreads, 0, stream>>>(
            mf, mu, mb, segment_and_ignore, num_pixels, fg_ptr, seal_ptr, solid_ptr);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.apply_ignore_mask");
    }

    namespace {
        __global__ void count_valid_and_no_return_kernel(
            const ProjectorCameraParams cp,
            const float* __restrict__ depth_map,
            const float* __restrict__ mask_f32,
            const uint8_t* __restrict__ mask_u8,
            const bool* __restrict__ mask_bool,
            const int mask_w,
            const int mask_h,
            unsigned long long* __restrict__ counts_out) {
            const size_t num_pixels = static_cast<size_t>(cp.width) * static_cast<size_t>(cp.height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

            unsigned int local_valid = 0u;
            unsigned int local_noret = 0u;
            if (idx < num_pixels) {
                const int px = static_cast<int>(idx % static_cast<size_t>(cp.width));
                const int py = static_cast<int>(idx / static_cast<size_t>(cp.width));
                const float4 ray = compute_unit_camera_ray(cp, px, py);
                if (ray.w >= 0.5f) {
                    bool kept = true;
                    if (mask_w > 0 && mask_h > 0 && (mask_f32 != nullptr || mask_u8 != nullptr || mask_bool != nullptr)) {
                        const int mx = min(mask_w - 1, max(0, (px * mask_w) / max(cp.width, 1)));
                        const int my = min(mask_h - 1, max(0, (py * mask_h) / max(cp.height, 1)));
                        const size_t midx = static_cast<size_t>(my) * static_cast<size_t>(mask_w) + static_cast<size_t>(mx);
                        if (mask_f32 != nullptr) {
                            kept = (mask_f32[midx] >= 0.5f);
                        } else if (mask_u8 != nullptr) {
                            kept = (mask_u8[midx] != 0u);
                        } else if (mask_bool != nullptr) {
                            kept = mask_bool[midx];
                        }
                    }
                    if (kept) {
                        local_valid = 1u;
                        const float d = depth_map[idx];
                        if (!isfinite(d) || !(d > 0.25f)) {
                            local_noret = 1u;
                        }
                    }
                }
            }

            __shared__ unsigned int s_valid[kThreads];
            __shared__ unsigned int s_noret[kThreads];
            s_valid[threadIdx.x] = local_valid;
            s_noret[threadIdx.x] = local_noret;
            __syncthreads();
            for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
                if (threadIdx.x < stride) {
                    s_valid[threadIdx.x] += s_valid[threadIdx.x + stride];
                    s_noret[threadIdx.x] += s_noret[threadIdx.x + stride];
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                if (s_valid[0] > 0u)
                    atomicAdd(&counts_out[0], static_cast<unsigned long long>(s_valid[0]));
                if (s_noret[0] > 0u)
                    atomicAdd(&counts_out[1], static_cast<unsigned long long>(s_noret[0]));
            }
        }
    } // namespace

    LidarPriorProjector::EnclosureStats LidarPriorProjector::measure_no_return_fraction(
        std::span<const std::shared_ptr<core::Camera>> cameras,
        const bool apply_ignore_masks,
        const int resize_factor,
        const int max_width,
        const bool invert_masks,
        const float mask_threshold,
        cudaStream_t stream,
        const int max_views,
        const int max_dim,
        const std::array<float, 3>* up_axis) {
        EnclosureStats stats{};
        if (count_ == 0 || cameras.empty() || max_views <= 0 || max_dim < 32)
            return stats;

        stream = stream ? stream : core::getCurrentCUDAStream();
        const size_t total_cams = cameras.size();
        const size_t n_select = std::min(total_cams, static_cast<size_t>(max_views));

        // Build non-aliasing sample index list:
        // 1) When up_axis is provided, reserve up to 1/4 of slots for the most upward-tilted cameras
        //    so sky-facing views in multi-camera rigs or expanded fisheye sets are never missed.
        // 2) Fill remaining slots with a golden-ratio low-discrepancy permutation across all cameras
        //    so periodic rig cadences (2, 3, 4, 5, 6, ... views per capture) cannot alias.
        std::vector<size_t> selected;
        selected.reserve(n_select);
        std::vector<uint8_t> chosen(total_cams, 0u);
        if (n_select == total_cams) {
            for (size_t i = 0; i < total_cams; ++i)
                selected.push_back(i);
        } else {
            if (up_axis != nullptr) {
                const float ux = (*up_axis)[0], uy = (*up_axis)[1], uz = (*up_axis)[2];
                const float un = std::sqrt(ux * ux + uy * uy + uz * uz);
                if (std::isfinite(un) && un > 1e-6f) {
                    const float inv_un = 1.0f / un;
                    const float ax = ux * inv_un, ay = uy * inv_un, az = uz * inv_un;
                    std::vector<std::pair<float, size_t>> up_scores;
                    up_scores.reserve(total_cams);
                    for (size_t i = 0; i < total_cams; ++i) {
                        const auto& c = cameras[i];
                        if (!c || !c->R().is_valid() || c->R().numel() < 9)
                            continue;
                        const auto rv = c->R().cpu().contiguous().to_vector();
                        // Row 2 of world-to-camera R is camera forward (+Z_cam) in world space.
                        const float dot = rv[6] * ax + rv[7] * ay + rv[8] * az;
                        if (std::isfinite(dot))
                            up_scores.emplace_back(dot, i);
                    }
                    const size_t n_up = std::min(up_scores.size(), std::max<size_t>(1, n_select / 4));
                    if (n_up > 0 && up_scores.size() > n_up) {
                        std::nth_element(
                            up_scores.begin(), up_scores.begin() + static_cast<std::ptrdiff_t>(n_up),
                            up_scores.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
                    }
                    for (size_t i = 0; i < n_up; ++i) {
                        const size_t idx = up_scores[i].second;
                        if (!chosen[idx]) {
                            chosen[idx] = 1u;
                            selected.push_back(idx);
                        }
                    }
                }
            }
            constexpr double kPhiConj = 0.6180339887498948482;
            for (size_t k = 0; selected.size() < n_select && k < total_cams * 2; ++k) {
                const double u = std::fmod((static_cast<double>(k) + 0.5) * kPhiConj, 1.0);
                size_t idx = std::min(total_cams - 1, static_cast<size_t>(std::floor(u * static_cast<double>(total_cams))));
                while (chosen[idx]) {
                    idx = (idx + 1) % total_cams;
                }
                chosen[idx] = 1u;
                selected.push_back(idx);
            }
        }

        core::Tensor counts_dev =
            core::Tensor::zeros({selected.size(), 2}, core::Device::CUDA, core::DataType::Int64);
        counts_dev.set_stream(stream);
        auto* counts_base = reinterpret_cast<unsigned long long*>(counts_dev.data_ptr());

        size_t slot_idx = 0;
        struct SweepBuffersGuard {
            LidarPriorProjector* self;
            ~SweepBuffersGuard() { self->release_sweep_buffers(); }
        } sweep_guard{this};
        for (const size_t idx : selected) {
            const auto& cam = cameras[idx];
            if (!cam || cam->world_view_transform_ptr() == nullptr)
                continue;
            const int src_w = cam->image_width();
            const int src_h = cam->image_height();
            if (src_w <= 0 || src_h <= 0)
                continue;
            const int max_src = std::max(src_w, src_h);
            const float scale = (max_src > max_dim)
                                    ? (static_cast<float>(max_dim) / static_cast<float>(max_src))
                                    : 1.0f;
            const int sw = std::max(32, static_cast<int>(std::lround(static_cast<float>(src_w) * scale)));
            const int sh = std::max(32, static_cast<int>(std::lround(static_cast<float>(src_h) * scale)));
            if (!project_depth_only(*cam, sw, sh, sweep_depth_, stream, 0, 0,
                                    0.0f, 0.0f, nullptr, /*radius_mult=*/1.0f)) {
                continue;
            }

            core::Tensor mask_t;
            const float* mf = nullptr;
            const uint8_t* mu = nullptr;
            const bool* mb = nullptr;
            int mw = 0, mh = 0;
            bool skip_view = false;
            if (apply_ignore_masks && cam->has_mask()) {
                const bool had_cached_mask = cam->has_cached_mask();
                try {
                    core::Tensor loaded = cam->load_and_get_mask(
                        resize_factor, max_width, invert_masks, mask_threshold, /*binarize=*/true);
                    if (loaded.is_valid() && loaded.numel() > 0) {
                        if (loaded.ndim() == 3 && loaded.shape()[0] == 1)
                            loaded = loaded.squeeze(0);
                        if (loaded.ndim() == 2) {
                            const core::CUDAStreamGuard guard(stream);
                            if (loaded.device() != core::Device::CUDA)
                                loaded = loaded.cuda();
                            if (!loaded.is_contiguous())
                                loaded = loaded.contiguous();
                            loaded.sync_to_stream(stream);
                            loaded.set_stream(stream);
                            mask_t = std::move(loaded);
                            mh = static_cast<int>(mask_t.shape()[0]);
                            mw = static_cast<int>(mask_t.shape()[1]);
                            if (mask_t.dtype() == core::DataType::Float32)
                                mf = mask_t.ptr<float>();
                            else if (mask_t.dtype() == core::DataType::UInt8)
                                mu = mask_t.ptr<uint8_t>();
                            else if (mask_t.dtype() == core::DataType::Bool)
                                mb = mask_t.ptr<bool>();
                        } else {
                            skip_view = true;
                        }
                    } else {
                        skip_view = true;
                    }
                } catch (const std::exception& e) {
                    // Exclude views whose ignore mask could not be decoded rather than measuring unmasked.
                    LOG_WARN("measure_no_return_fraction: skipping view with unreadable ignore mask: %s", e.what());
                    skip_view = true;
                } catch (...) {
                    LOG_WARN("measure_no_return_fraction: skipping view with unreadable ignore mask");
                    skip_view = true;
                }
                if (!had_cached_mask) {
                    cam->release_cached_mask();
                }
            }
            if (skip_view)
                continue;

            ProjectorCameraParams cp = build_camera_params(
                *cam, sw, sh, 0, 0, config_, /*oriented_normals=*/false);
            const auto rays = kernels::cache_camera_rays(cp, stream);
            const size_t num_pixels = static_cast<size_t>(sw) * static_cast<size_t>(sh);
            const int blocks = static_cast<int>((num_pixels + kThreads - 1) / kThreads);
            count_valid_and_no_return_kernel<<<blocks, kThreads, 0, stream>>>(
                cp, sweep_depth_.ptr<float>(), mf, mu, mb, mw, mh,
                counts_base + slot_idx * 2);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.enclosure_count");
            ++slot_idx;
        }

        if (slot_idx == 0)
            return stats;
        std::vector<uint64_t> counts_host(slot_idx * 2, 0);
        LFS_CUDA_CHECK(cudaMemcpyAsync(counts_host.data(), counts_dev.data_ptr(),
                                       counts_host.size() * sizeof(uint64_t),
                                       cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        uint64_t total_valid = 0;
        uint64_t total_noret = 0;
        float max_view_frac = 0.0f;
        size_t informative_views = 0;
        for (size_t i = 0; i < slot_idx; ++i) {
            const uint64_t v = counts_host[i * 2 + 0];
            const uint64_t nr = counts_host[i * 2 + 1];
            total_valid += v;
            total_noret += nr;
            if (v >= 1000) {
                ++informative_views;
                const float f = static_cast<float>(static_cast<double>(nr) / static_cast<double>(v));
                if (f > max_view_frac)
                    max_view_frac = f;
            }
        }
        stats.views_sampled = informative_views;
        stats.total_valid_pixels = static_cast<size_t>(total_valid);
        stats.no_return_fraction =
            (total_valid > 0)
                ? static_cast<float>(static_cast<double>(total_noret) / static_cast<double>(total_valid))
                : 1.0f;
        stats.max_view_no_return_fraction = (informative_views > 0) ? max_view_frac : 1.0f;
        return stats;
    }

} // namespace lfs::training
