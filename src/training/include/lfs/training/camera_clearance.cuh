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

    } // namespace clearance_detail

    // Exact maximum camera-clearance penetration P_C(x) = max_j max(0, 1 - ||x - c_j|| / r_j) in [0, 1].
    // Returns 0 when the clearance field is empty/invalid or the point lies outside every camera sphere.
    LFS_CLEARANCE_FN float eval_camera_clearance_penetration(
        const CameraClearanceParams& params,
        const float x,
        const float y,
        const float z) {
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

        if (params.num_spheres <= CameraClearanceParams::kDirectScanLimit || params.num_levels <= 0) {
            for (int i = 0; i < params.num_spheres; ++i) {
                const CameraClearanceSphere s = params.spheres[i];
                const float dx = x - s.x;
                const float dy = y - s.y;
                const float dz = z - s.z;
                const float d2 = dx * dx + dy * dy + dz * dz;
                const float nr2 = d2 * (s.inv_r * s.inv_r);
                if (nr2 < 1.0f) {
                    const float pen = 1.0f - ::sqrtf(nr2);
                    if (pen > max_pen)
                        max_pen = pen;
                }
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

            const int32_t bx = clearance_detail::quantize_cell(x, params.origin_x, inv_h);
            const int32_t by = clearance_detail::quantize_cell(y, params.origin_y, inv_h);
            const int32_t bz = clearance_detail::quantize_cell(z, params.origin_z, inv_h);

            for (int32_t ox = -1; ox <= 1; ++ox) {
                for (int32_t oy = -1; oy <= 1; ++oy) {
                    for (int32_t oz = -1; oz <= 1; ++oz) {
                        const std::uint64_t key =
                            clearance_detail::pack_cell_key(bx + ox, by + oy, bz + oz);
                        std::uint32_t slot = static_cast<std::uint32_t>(clearance_detail::hash_cell_key(key)) & mask;
                        for (std::uint32_t p = 0u; p < CameraClearanceParams::kMaxProbes; ++p) {
                            const std::uint64_t cur = keys[slot];
                            if (cur == 0ULL)
                                break;
                            if (cur == key) {
                                const CameraClearanceRange r = ranges[slot];
                                for (std::uint32_t k = 0u; k < r.count; ++k) {
                                    const float pen = clearance_detail::sphere_penetration(
                                        params.spheres[r.start + k], x, y, z);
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
