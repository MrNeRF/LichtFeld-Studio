/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Immutable multiscale camera free-space clearance field for MRNF training.
//
// Attribution: Geometric camera free-space priors for suppressing near-camera
// floater shells ("world-in-world" artifacts) are inspired by SERV (Signed
// Evidence Ratio Voting) by Juan Rafael Salas Molina:
//   Project page: https://juanrafaelsalas.github.io/serv/
//   Repository:   https://github.com/JuanRafaelSalas/LichtFeld-Studio (branch `serv`)
//   Paper:        https://juanrafaelsalas.github.io/serv/paper/serv.pdf
//
// Whereas SERV uses a single global free-space voxel grid, this implementation
// upgrades the free-space check to an exact multiscale dyadic spatial hash over
// conservative per-camera clearance spheres B(c_j, r_j), scaling cleanly from
// compact indoor rooms to multi-hundred-meter outdoor 360-degree trajectories
// with exact sphere distances and compact VRAM footprint (~16 B/sphere plus hash tables).

#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define LFS_CLEARANCE_FN __host__ __device__ inline
#else
#define LFS_CLEARANCE_FN inline
#endif

namespace lfs::training::mrnf_strategy {

    struct CameraClearanceSphere {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float inv_r = 0.0f; // 1 / r_j (strictly positive for valid spheres)
    };

    struct CameraClearanceRange {
        std::uint32_t start = 0u;
        std::uint32_t count = 0u;
    };

    struct CameraClearanceParams {
        static constexpr int kMaxLevels = 6;
        static constexpr int kDirectScanLimit = 64;
        static constexpr std::uint32_t kMaxProbes = 128u;

        const CameraClearanceSphere* spheres = nullptr;
        int num_spheres = 0;
        int num_levels = 0;
        float origin_x = 0.0f;
        float origin_y = 0.0f;
        float origin_z = 0.0f;
        float inv_cell[kMaxLevels] = {};
        const std::uint64_t* hash_keys[kMaxLevels] = {};
        const CameraClearanceRange* hash_ranges[kMaxLevels] = {};
        std::uint32_t hash_mask[kMaxLevels] = {};
    };

    namespace clearance_detail {

        LFS_CLEARANCE_FN int32_t quantize_cell(
            const float coord, const float origin, const float inv_cell) {
            constexpr float kQuantLimit = 1048574.0f; // leaves headroom for +/-1 neighbor offset
            const float q = (coord - origin) * inv_cell;
            const float clamped = q < -kQuantLimit ? -kQuantLimit : (q > kQuantLimit ? kQuantLimit : q);
#ifdef __CUDA_ARCH__
            return __float2int_rd(clamped);
#else
            return static_cast<int32_t>(std::floor(clamped));
#endif
        }

        LFS_CLEARANCE_FN std::uint64_t pack_cell_key(const int32_t ix, const int32_t iy, const int32_t iz) {
            constexpr int32_t kBias = 1 << 20;
            constexpr int32_t kMaxCoord = (1 << 20) - 1;
            const auto clamp_q = [&](const int32_t v) -> std::uint64_t {
                const int32_t c = v < -kMaxCoord ? -kMaxCoord : (v > kMaxCoord ? kMaxCoord : v);
                return static_cast<std::uint64_t>(c + kBias) & ((1ULL << 21) - 1ULL);
            };
            return (1ULL << 63) | (clamp_q(ix) << 42) | (clamp_q(iy) << 21) | clamp_q(iz);
        }

        LFS_CLEARANCE_FN std::uint64_t hash_cell_key(std::uint64_t x) {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            x ^= x >> 31;
            return x;
        }

        LFS_CLEARANCE_FN float sphere_penetration(
            const CameraClearanceSphere& s, const float x, const float y, const float z) {
            const float dx = x - s.x;
            const float dy = y - s.y;
            const float dz = z - s.z;
            const float nr2 = (dx * dx + dy * dy + dz * dz) * (s.inv_r * s.inv_r);
            return nr2 < 1.0f ? (1.0f - ::sqrtf(nr2)) : 0.0f;
        }

        // Inverse-rotate the camera ray into the local diagonal covariance frame.
        // The largest axis bounds the directional standard deviation for every ray.
        struct Extent {
            float w, x, y, z;
            float sx, sy, sz;
            float margin;
        };

        LFS_CLEARANCE_FN Extent extent(const float* log_scales, const float* rotation) {
            if (!log_scales || !rotation)
                return {};
            const float w = rotation[0], x = rotation[1], y = rotation[2], z = rotation[3];
            const float inv = 1.f / ::sqrtf(::fmaxf(w * w + x * x + y * y + z * z, 1.e-24f));
            const float sx = ::expf(log_scales[0]), sy = ::expf(log_scales[1]), sz = ::expf(log_scales[2]);
            return {w * inv, x * inv, y * inv, z * inv, sx, sy, sz, 1.5f * ::fmaxf(sx, ::fmaxf(sy, sz))};
        }

        LFS_CLEARANCE_FN float penetration(const CameraClearanceSphere& sphere,
                                           float x, float y, float z, const Extent& e) {
            if (!(e.margin > 0.f))
                return sphere_penetration(sphere, x, y, z);
            const float dx = x - sphere.x, dy = y - sphere.y, dz = z - sphere.z;
            const float d = ::sqrtf(dx * dx + dy * dy + dz * dz);
            if ((d - e.margin) * sphere.inv_r >= 1.f)
                return 0.f;
            if (d == 0.f)
                return 1.f;
            // R^T v = v - w t + q_xyz x t, t = 2 q_xyz x v (unit quaternion wxyz).
            const float tx = 2.f * (e.y * dz - e.z * dy);
            const float ty = 2.f * (e.z * dx - e.x * dz);
            const float tz = 2.f * (e.x * dy - e.y * dx);
            const float a = e.sx * (dx - e.w * tx + e.y * tz - e.z * ty);
            const float b = e.sy * (dy - e.w * ty + e.z * tx - e.x * tz);
            const float c = e.sz * (dz - e.w * tz + e.x * ty - e.y * tx);
            const float sigma = ::sqrtf(a * a + b * b + c * c) / d;
            return ::fmaxf(0.f, 1.f - ::fmaxf(0.f, d - 1.5f * sigma) * sphere.inv_r);
        }

    } // namespace clearance_detail

    // Point queries keep the original metric. With log-scales and a raw wxyz rotation,
    // measure free-space penetration at the near 1.5-sigma support plane.
    LFS_CLEARANCE_FN float eval_camera_clearance_penetration(
        const CameraClearanceParams& params,
        const float x,
        const float y,
        const float z,
        const float* log_scales = nullptr,
        const float* rotation = nullptr) {
        if (params.spheres == nullptr || params.num_spheres <= 0)
            return 0.0f;
#ifdef __CUDA_ARCH__
        if (!isfinite(x) || !isfinite(y) || !isfinite(z))
            return 0.0f;
#else
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            return 0.0f;
#endif
        float max_pen = 0.0f;

        const auto e = clearance_detail::extent(log_scales, rotation);
        // Avoid unbounded cubic hash walks for very large clouds. All levels
        // share the same packed sphere array, so the fallback is exact.
        bool scan = params.num_spheres <= CameraClearanceParams::kDirectScanLimit || params.num_levels <= 0;
        if (e.margin > 0.f) {
            for (int lv = 0; lv < params.num_levels; ++lv)
                scan |= e.margin * params.inv_cell[lv] > 2.f;
        }
        if (scan) {
            for (int i = 0; i < params.num_spheres; ++i) {
                max_pen = ::fmaxf(max_pen, clearance_detail::penetration(params.spheres[i], x, y, z, e));
                if (max_pen >= 1.f)
                    break;
            }
            return max_pen;
        }

        for (int lv = 0; lv < params.num_levels; ++lv) {
            const std::uint64_t* keys = params.hash_keys[lv];
            const CameraClearanceRange* ranges = params.hash_ranges[lv];
            const std::uint32_t mask = params.hash_mask[lv];
            const float inv_h = params.inv_cell[lv];
            if (keys == nullptr || ranges == nullptr || mask == 0u || !(inv_h > 0.0f))
                continue;

            // Each sphere radius is bounded by one cell at its level. Search
            // the cells intersecting the support box plus that one-cell halo.
            const int32_t xmin = clearance_detail::quantize_cell(x - e.margin, params.origin_x, inv_h) - 1;
            const int32_t ymin = clearance_detail::quantize_cell(y - e.margin, params.origin_y, inv_h) - 1;
            const int32_t zmin = clearance_detail::quantize_cell(z - e.margin, params.origin_z, inv_h) - 1;
            const int32_t xmax = clearance_detail::quantize_cell(x + e.margin, params.origin_x, inv_h) + 1;
            const int32_t ymax = clearance_detail::quantize_cell(y + e.margin, params.origin_y, inv_h) + 1;
            const int32_t zmax = clearance_detail::quantize_cell(z + e.margin, params.origin_z, inv_h) + 1;
            for (int32_t ix = xmin; ix <= xmax; ++ix) {
                for (int32_t iy = ymin; iy <= ymax; ++iy) {
                    for (int32_t iz = zmin; iz <= zmax; ++iz) {
                        const std::uint64_t key = clearance_detail::pack_cell_key(ix, iy, iz);
                        std::uint32_t slot = static_cast<std::uint32_t>(clearance_detail::hash_cell_key(key)) & mask;
                        for (std::uint32_t p = 0u; p < CameraClearanceParams::kMaxProbes; ++p) {
                            const std::uint64_t cur = keys[slot];
                            if (cur == 0ULL)
                                break;
                            if (cur == key) {
                                const CameraClearanceRange r = ranges[slot];
                                for (std::uint32_t k = 0u; k < r.count; ++k) {
                                    const float pen = clearance_detail::penetration(
                                        params.spheres[r.start + k], x, y, z, e);
                                    if (pen > max_pen)
                                        max_pen = pen;
                                }
                                break;
                            }
                            slot = (slot + 1u) & mask;
                        }
                    }
                }
            }
        }
        return max_pen;
    }

    // Per-camera monotonicity check: returns true iff moving from (ox, oy, oz) to (nx, ny, nz)
    // increases penetration into ANY individual camera's clearance sphere beyond `eps`.
    // Stronger than comparing global max_j pen_j across overlapping spheres.
    LFS_CLEARANCE_FN bool any_camera_clearance_penetration_increases(
        const CameraClearanceParams& params,
        const float ox, const float oy, const float oz,
        const float nx, const float ny, const float nz,
        const float eps = 1e-5f) {
        if (params.spheres == nullptr || params.num_spheres <= 0)
            return false;
#ifdef __CUDA_ARCH__
        if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz) || !isfinite(ox) || !isfinite(oy) || !isfinite(oz))
            return false;
#else
        if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz) ||
            !std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz))
            return false;
#endif
        if (params.num_spheres <= CameraClearanceParams::kDirectScanLimit || params.num_levels <= 0) {
            for (int i = 0; i < params.num_spheres; ++i) {
                const CameraClearanceSphere s = params.spheres[i];
                const float pen_new = clearance_detail::sphere_penetration(s, nx, ny, nz);
                if (pen_new > eps) {
                    const float pen_old = clearance_detail::sphere_penetration(s, ox, oy, oz);
                    if (pen_new > pen_old + eps)
                        return true;
                }
            }
            return false;
        }

        for (int lv = 0; lv < params.num_levels; ++lv) {
            const std::uint64_t* keys = params.hash_keys[lv];
            const CameraClearanceRange* ranges = params.hash_ranges[lv];
            const std::uint32_t mask = params.hash_mask[lv];
            const float inv_h = params.inv_cell[lv];
            if (keys == nullptr || ranges == nullptr || mask == 0u || !(inv_h > 0.0f))
                continue;

            const int32_t bx = clearance_detail::quantize_cell(nx, params.origin_x, inv_h);
            const int32_t by = clearance_detail::quantize_cell(ny, params.origin_y, inv_h);
            const int32_t bz = clearance_detail::quantize_cell(nz, params.origin_z, inv_h);

            for (int32_t dx_c = -1; dx_c <= 1; ++dx_c) {
                for (int32_t dy_c = -1; dy_c <= 1; ++dy_c) {
                    for (int32_t dz_c = -1; dz_c <= 1; ++dz_c) {
                        const std::uint64_t key =
                            clearance_detail::pack_cell_key(bx + dx_c, by + dy_c, bz + dz_c);
                        std::uint32_t slot = static_cast<std::uint32_t>(clearance_detail::hash_cell_key(key)) & mask;
                        for (std::uint32_t p = 0u; p < CameraClearanceParams::kMaxProbes; ++p) {
                            const std::uint64_t cur = keys[slot];
                            if (cur == 0ULL)
                                break;
                            if (cur == key) {
                                const CameraClearanceRange r = ranges[slot];
                                for (std::uint32_t k = 0u; k < r.count; ++k) {
                                    const CameraClearanceSphere s = params.spheres[r.start + k];
                                    const float pen_new = clearance_detail::sphere_penetration(s, nx, ny, nz);
                                    if (pen_new > eps) {
                                        const float pen_old = clearance_detail::sphere_penetration(s, ox, oy, oz);
                                        if (pen_new > pen_old + eps)
                                            return true;
                                    }
                                }
                                break;
                            }
                            slot = (slot + 1u) & mask;
                        }
                    }
                }
            }
        }
        return false;
    }

    LFS_CLEARANCE_FN bool is_inside_camera_clearance(
        const CameraClearanceParams& params,
        const float x,
        const float y,
        const float z,
        const float min_penetration = 0.0f) {
        return eval_camera_clearance_penetration(params, x, y, z) > min_penetration;
    }

} // namespace lfs::training::mrnf_strategy

#undef LFS_CLEARANCE_FN
