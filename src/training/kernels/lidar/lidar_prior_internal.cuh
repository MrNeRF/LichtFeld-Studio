/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda_error.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "core/tensor_image.hpp"
#include "lfs/training/depth_lens.hpp"
#include "lidar_prior_projector.hpp"
#include "training/kernels/background_sh.hpp"
#include "training/kernels/depth_loss.hpp"
#include "training/rasterization/gsplat/Cameras.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace lfs::training::lidar_detail {

    constexpr int kThreads = 256;
    constexpr uint32_t kFltMaxBits = 0x7f7fffffu;
    constexpr uint64_t kEmptyVoxelKey = 0xffffffffffffffffull;
    constexpr int32_t kVoxelCoordBias = (1 << 20);
    constexpr int32_t kVoxelCoordLimit = (1 << 21);
    constexpr uint32_t kMaxHashProbes = 64;
    constexpr uint8_t kSolidPorous = 0u;
    constexpr uint8_t kSolidPlanarPos = 1u;
    constexpr uint8_t kSolidPlanarNeg = 2u;
    constexpr uint8_t kSolidCorner = 3u;
    constexpr uint8_t kSolidTransient = 4u;

    __device__ __forceinline__ uint64_t pack_voxel_key(const int32_t ix, const int32_t iy, const int32_t iz) {
        const int32_t ux = ix + kVoxelCoordBias;
        const int32_t uy = iy + kVoxelCoordBias;
        const int32_t uz = iz + kVoxelCoordBias;
        if (ux < 0 || ux >= kVoxelCoordLimit ||
            uy < 0 || uy >= kVoxelCoordLimit ||
            uz < 0 || uz >= kVoxelCoordLimit) {
            return kEmptyVoxelKey;
        }
        return static_cast<uint64_t>(ux) |
               (static_cast<uint64_t>(uy) << 21) |
               (static_cast<uint64_t>(uz) << 42);
    }

    __device__ __forceinline__ void unpack_voxel_key(
        const uint64_t key, int32_t& ix, int32_t& iy, int32_t& iz) {
        constexpr uint64_t kMask21 = (uint64_t{1} << 21) - 1;
        ix = static_cast<int32_t>(key & kMask21) - kVoxelCoordBias;
        iy = static_cast<int32_t>((key >> 21) & kMask21) - kVoxelCoordBias;
        iz = static_cast<int32_t>((key >> 42) & kMask21) - kVoxelCoordBias;
    }

    __device__ __forceinline__ uint64_t hash_voxel_key(uint64_t key) {
        key ^= key >> 30;
        key *= 0xbf58476d1ce4e5b9ull;
        key ^= key >> 27;
        key *= 0x94d049bb133111ebull;
        key ^= key >> 31;
        return key;
    }

    __device__ __forceinline__ void voxel_hash_insert(
        uint64_t* __restrict__ table,
        const size_t mask,
        const uint64_t key,
        int32_t* __restrict__ overflow_count) {
        if (key == kEmptyVoxelKey || mask == 0)
            return;
        size_t slot = static_cast<size_t>(hash_voxel_key(key)) & mask;
        for (uint32_t probe = 0; probe < kMaxHashProbes; ++probe) {
            const unsigned long long prev = atomicCAS(
                reinterpret_cast<unsigned long long*>(&table[slot]),
                static_cast<unsigned long long>(kEmptyVoxelKey),
                static_cast<unsigned long long>(key));
            if (prev == static_cast<unsigned long long>(kEmptyVoxelKey) ||
                prev == static_cast<unsigned long long>(key)) {
                return;
            }
            slot = (slot + 1) & mask;
        }
        if (overflow_count != nullptr) {
            atomicAdd(overflow_count, 1);
        }
    }

    __device__ __forceinline__ int64_t voxel_hash_lookup_slot(
        const uint64_t* __restrict__ table,
        const size_t mask,
        const uint64_t key) {
        if (key == kEmptyVoxelKey || mask == 0)
            return -1;
        size_t slot = static_cast<size_t>(hash_voxel_key(key)) & mask;
        for (uint32_t probe = 0; probe < kMaxHashProbes; ++probe) {
            const uint64_t entry = table[slot];
            if (entry == key)
                return static_cast<int64_t>(slot);
            if (entry == kEmptyVoxelKey)
                return -1;
            slot = (slot + 1) & mask;
        }
        return -1;
    }

    __device__ __forceinline__ bool voxel_hash_contains(
        const uint64_t* __restrict__ table,
        const size_t mask,
        const uint64_t key) {
        return voxel_hash_lookup_slot(table, mask, key) >= 0;
    }

    __device__ __forceinline__ int32_t query_nearest_surfel(
        const uint64_t* __restrict__ table,
        const int32_t* __restrict__ payload_idx,
        const float4* __restrict__ surfel_pos,
        const size_t mask,
        const int32_t ix,
        const int32_t iy,
        const int32_t iz,
        const float mx,
        const float my,
        const float mz,
        float& out_d2,
        const uint8_t* __restrict__ surfel_solid = nullptr) {
        int32_t best_vid = -1;
        float best_d2 = 1e30f;
        for (int32_t dz = -1; dz <= 1; ++dz) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const int64_t slot = voxel_hash_lookup_slot(
                        table, mask, pack_voxel_key(ix + dx, iy + dy, iz + dz));
                    if (slot < 0)
                        continue;
                    const int32_t vid = payload_idx[slot];
                    if (vid < 0)
                        continue;
                    if (surfel_solid != nullptr && surfel_solid[vid] == kSolidTransient)
                        continue;
                    const float4 sp = surfel_pos[vid];
                    const float rx = mx - sp.x;
                    const float ry = my - sp.y;
                    const float rz = mz - sp.z;
                    const float d2 = rx * rx + ry * ry + rz * rz;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_vid = vid;
                    }
                }
            }
        }
        out_d2 = best_d2;
        return best_vid;
    }

    __device__ __forceinline__ bool fine_surfel_within_radius(
        const uint64_t* __restrict__ table,
        const int32_t* __restrict__ payload_idx,
        const float4* __restrict__ surfel_pos,
        const size_t mask,
        const float inv_voxel,
        const float px,
        const float py,
        const float pz,
        const float r2,
        const uint8_t* __restrict__ surfel_solid = nullptr) {
        const int32_t ix = static_cast<int32_t>(floorf(px * inv_voxel));
        const int32_t iy = static_cast<int32_t>(floorf(py * inv_voxel));
        const int32_t iz = static_cast<int32_t>(floorf(pz * inv_voxel));
        const int64_t cslot = voxel_hash_lookup_slot(table, mask, pack_voxel_key(ix, iy, iz));
        if (cslot >= 0) {
            const int32_t cvid = payload_idx[cslot];
            if (cvid >= 0 && !(surfel_solid != nullptr && surfel_solid[cvid] == kSolidTransient)) {
                const float4 sp = surfel_pos[cvid];
                const float rx = px - sp.x;
                const float ry = py - sp.y;
                const float rz = pz - sp.z;
                if (rx * rx + ry * ry + rz * rz <= r2)
                    return true;
            }
        }
        const float r = sqrtf(fmaxf(r2, 0.0f));
        const int32_t cr = min(max(static_cast<int32_t>(ceilf(r * inv_voxel)), 1), 2);
        const float voxel = 1.0f / inv_voxel;
        for (int32_t dz = -cr; dz <= cr; ++dz) {
            const float cmin_z = static_cast<float>(iz + dz) * voxel;
            const float dbox_z = pz < cmin_z ? (cmin_z - pz) : (pz > cmin_z + voxel ? (pz - (cmin_z + voxel)) : 0.0f);
            const float dbox_z2 = dbox_z * dbox_z;
            if (dbox_z2 > r2)
                continue;
            for (int32_t dy = -cr; dy <= cr; ++dy) {
                const float cmin_y = static_cast<float>(iy + dy) * voxel;
                const float dbox_y = py < cmin_y ? (cmin_y - py) : (py > cmin_y + voxel ? (py - (cmin_y + voxel)) : 0.0f);
                const float dbox_yz2 = dbox_z2 + dbox_y * dbox_y;
                if (dbox_yz2 > r2)
                    continue;
                for (int32_t dx = -cr; dx <= cr; ++dx) {
                    if (dx == 0 && dy == 0 && dz == 0)
                        continue;
                    const float cmin_x = static_cast<float>(ix + dx) * voxel;
                    const float dbox_x = px < cmin_x ? (cmin_x - px) : (px > cmin_x + voxel ? (px - (cmin_x + voxel)) : 0.0f);
                    if (dbox_yz2 + dbox_x * dbox_x > r2)
                        continue;
                    const int64_t slot = voxel_hash_lookup_slot(
                        table, mask, pack_voxel_key(ix + dx, iy + dy, iz + dz));
                    if (slot < 0)
                        continue;
                    const int32_t vid = payload_idx[slot];
                    if (vid < 0 || (surfel_solid != nullptr && surfel_solid[vid] == kSolidTransient))
                        continue;
                    const float4 sp = surfel_pos[vid];
                    const float rx = px - sp.x;
                    const float ry = py - sp.y;
                    const float rz = pz - sp.z;
                    if (rx * rx + ry * ry + rz * rz <= r2)
                        return true;
                }
            }
        }
        return false;
    }

    // Counts non-linear 3D porous LiDAR fine surfels in the 3x3x3 neighborhood around (ix, iy, iz)
    // (cypress/ivy hedges, bushes, trees, bicycles — excluding flat solid walls, transient voxels,
    // and 1D linear iron bars/poles so gate-bar gaps and wall fronts stay tightly carved).
    __device__ __forceinline__ int count_volumetric_porous_neighbors(
        const uint64_t* __restrict__ table,
        const int32_t* __restrict__ payload_idx,
        const float4* __restrict__ surfel_pos,
        const uint8_t* __restrict__ surfel_solid,
        const float4* __restrict__ surfel_line,
        const size_t mask,
        const int32_t ix,
        const int32_t iy,
        const int32_t iz,
        const float px,
        const float py,
        const float pz,
        const float r2,
        bool& within_r2_out) {
        within_r2_out = false;
        if (table == nullptr || payload_idx == nullptr || surfel_pos == nullptr ||
            surfel_solid == nullptr || mask == 0)
            return 0;
        int count = 0;
        for (int32_t dz = -1; dz <= 1; ++dz) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const int64_t slot = voxel_hash_lookup_slot(
                        table, mask, pack_voxel_key(ix + dx, iy + dy, iz + dz));
                    if (slot < 0)
                        continue;
                    const int32_t vid = payload_idx[slot];
                    if (vid < 0 || surfel_solid[vid] != kSolidPorous)
                        continue;
                    if (surfel_line != nullptr && surfel_line[vid].w > 0.0f)
                        continue;
                    ++count;
                    if (!within_r2_out && r2 > 0.0f) {
                        const float4 sp = surfel_pos[vid];
                        const float rx = px - sp.x;
                        const float ry = py - sp.y;
                        const float rz = pz - sp.z;
                        if (rx * rx + ry * ry + rz * rz <= r2)
                            within_r2_out = true;
                    }
                }
            }
        }
        return count;
    }

    // Checks whether (px, py, pz) sits inside a dense volumetric non-linear porous cluster
    // (>= min_neighbors non-linear kSolidPorous voxels in 3x3x3 AND within r2 of one),
    // excluding outer silhouette overhang voxels so hedge-edge bokeh orbs remain carved.
    __device__ __forceinline__ bool fine_volumetric_porous_interior(
        const uint64_t* __restrict__ table,
        const int32_t* __restrict__ payload_idx,
        const float4* __restrict__ surfel_pos,
        const uint8_t* __restrict__ surfel_solid,
        const float4* __restrict__ surfel_line,
        const size_t mask,
        const float inv_voxel,
        const float px,
        const float py,
        const float pz,
        const float r2,
        const int min_neighbors) {
        const int32_t ix = static_cast<int32_t>(floorf(px * inv_voxel));
        const int32_t iy = static_cast<int32_t>(floorf(py * inv_voxel));
        const int32_t iz = static_cast<int32_t>(floorf(pz * inv_voxel));
        bool within = false;
        const int cnt = count_volumetric_porous_neighbors(
            table, payload_idx, surfel_pos, surfel_solid, surfel_line,
            mask, ix, iy, iz, px, py, pz, r2, within);
        return within && (cnt >= min_neighbors);
    }

    __device__ __forceinline__ int32_t div_floor_4(const int32_t a) {
        return (a >= 0) ? (a >> 2) : -(((-a) + 3) >> 2);
    }

    // Strict own 4x4x4 sub-voxel raw-LiDAR-point query (~1.25-1.9cm, single hash lookup):
    // used for carving immunity and MRNF raw-support gating so 3-6cm front-of-wall floaters
    // never borrow immunity from adjacent sub-voxels.
    __device__ __forceinline__ bool has_raw_subvoxel_own(
        const uint64_t* __restrict__ fine_table,
        const int32_t* __restrict__ fine_payload_idx,
        const uint64_t* __restrict__ fine_subvoxel_mask,
        const size_t fine_mask,
        const float inv_fine_voxel,
        const float mx,
        const float my,
        const float mz) {
        if (fine_subvoxel_mask == nullptr || fine_payload_idx == nullptr || fine_mask == 0)
            return false;
        const int32_t gx = static_cast<int32_t>(floorf(mx * inv_fine_voxel * 4.0f));
        const int32_t gy = static_cast<int32_t>(floorf(my * inv_fine_voxel * 4.0f));
        const int32_t gz = static_cast<int32_t>(floorf(mz * inv_fine_voxel * 4.0f));
        const int32_t vx = div_floor_4(gx);
        const int32_t vy = div_floor_4(gy);
        const int32_t vz = div_floor_4(gz);
        const int64_t slot = voxel_hash_lookup_slot(fine_table, fine_mask, pack_voxel_key(vx, vy, vz));
        if (slot < 0)
            return false;
        const int32_t vid = fine_payload_idx[slot];
        if (vid < 0)
            return false;
        const uint64_t bits = fine_subvoxel_mask[vid];
        if (bits == 0ULL)
            return false;
        const int32_t lx = gx - vx * 4;
        const int32_t ly = gy - vy * 4;
        const int32_t lz = gz - vz * 4;
        return ((bits >> (lx + (ly << 2) + (lz << 4))) & 1ULL) != 0ULL;
    }

    // Centered 2x2x2 sub-voxel raw-LiDAR-point proximity query (~1.8-2.5cm max per-axis reach,
    // half the width of 3x3x3 with zero grid-boundary aliasing): probes [floor(u-0.5)..+1].
    __device__ __forceinline__ bool has_raw_subvoxel_support(
        const uint64_t* __restrict__ fine_table,
        const int32_t* __restrict__ fine_payload_idx,
        const uint64_t* __restrict__ fine_subvoxel_mask,
        const size_t fine_mask,
        const float inv_fine_voxel,
        const float mx,
        const float my,
        const float mz) {
        if (fine_subvoxel_mask == nullptr || fine_payload_idx == nullptr || fine_mask == 0)
            return false;
        const int32_t gx0 = static_cast<int32_t>(floorf(mx * inv_fine_voxel * 4.0f - 0.5f));
        const int32_t gy0 = static_cast<int32_t>(floorf(my * inv_fine_voxel * 4.0f - 0.5f));
        const int32_t gz0 = static_cast<int32_t>(floorf(mz * inv_fine_voxel * 4.0f - 0.5f));
        const int32_t vx0 = div_floor_4(gx0);
        const int32_t vx1 = div_floor_4(gx0 + 1);
        const int32_t vy0 = div_floor_4(gy0);
        const int32_t vy1 = div_floor_4(gy0 + 1);
        const int32_t vz0 = div_floor_4(gz0);
        const int32_t vz1 = div_floor_4(gz0 + 1);
        for (int32_t vz = vz0; vz <= vz1; ++vz) {
            const int32_t lz0 = max(0, gz0 - (vz * 4));
            const int32_t lz1 = min(3, (gz0 + 1) - (vz * 4));
            for (int32_t vy = vy0; vy <= vy1; ++vy) {
                const int32_t ly0 = max(0, gy0 - (vy * 4));
                const int32_t ly1 = min(3, (gy0 + 1) - (vy * 4));
                for (int32_t vx = vx0; vx <= vx1; ++vx) {
                    const int64_t slot =
                        voxel_hash_lookup_slot(fine_table, fine_mask, pack_voxel_key(vx, vy, vz));
                    if (slot < 0)
                        continue;
                    const int32_t vid = fine_payload_idx[slot];
                    if (vid < 0)
                        continue;
                    const uint64_t bits = fine_subvoxel_mask[vid];
                    if (bits == 0ULL)
                        continue;
                    const int32_t lx0 = max(0, gx0 - (vx * 4));
                    const int32_t lx1 = min(3, (gx0 + 1) - (vx * 4));
                    uint64_t qmask = 0ULL;
                    for (int32_t lz = lz0; lz <= lz1; ++lz) {
                        for (int32_t ly = ly0; ly <= ly1; ++ly) {
                            for (int32_t lx = lx0; lx <= lx1; ++lx) {
                                qmask |= (1ULL << (lx + (ly << 2) + (lz << 4)));
                            }
                        }
                    }
                    if ((bits & qmask) != 0ULL)
                        return true;
                }
            }
        }
        return false;
    }

    __device__ __forceinline__ bool voxel_hash_contains_3x3x3(
        const uint64_t* __restrict__ table,
        const size_t mask,
        const int32_t ix,
        const int32_t iy,
        const int32_t iz) {
        // Fast path: 95%+ of on-surface Gaussians hit their own voxel on probe 0.
        if (voxel_hash_contains(table, mask, pack_voxel_key(ix, iy, iz)))
            return true;
        for (int32_t dz = -1; dz <= 1; ++dz) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0 && dz == 0)
                        continue;
                    if (voxel_hash_contains(table, mask, pack_voxel_key(ix + dx, iy + dy, iz + dz)))
                        return true;
                }
            }
        }
        return false;
    }

    struct SolidPhiResult {
        float phi = 0.0f;
        float best_dist2 = 1e30f;
        bool valid = false;
        bool on_corner = false;

        __device__ __forceinline__ bool within(const float tol) const {
            return valid && best_dist2 <= tol * tol;
        }
    };

    // Analytic signed distance phi(x) over the 3x3x3 SOLID fine voxel neighborhood:
    // minimizes tangent-clamped disk distance dv^2 + max(0, tv - rv)^2 so 90-deg corners,
    // cornice lips, and windowsills stay razor-sharp without TSDF grid blurring.
    __device__ __forceinline__ SolidPhiResult eval_solid_phi(
        const uint64_t* __restrict__ fine_table,
        const int32_t* __restrict__ fine_payload_idx,
        const float4* __restrict__ fine_surfel_pos,
        const float4* __restrict__ fine_surfel_nrm,
        const uint8_t* __restrict__ fine_solid,
        const size_t fine_mask,
        const float inv_fine_voxel,
        const float fine_voxel_size,
        const float mx,
        const float my,
        const float mz) {
        SolidPhiResult res{};
        if (fine_solid == nullptr || fine_table == nullptr || fine_payload_idx == nullptr ||
            fine_surfel_pos == nullptr || fine_surfel_nrm == nullptr || fine_mask == 0) {
            return res;
        }
        const int32_t fx = static_cast<int32_t>(floorf(mx * inv_fine_voxel));
        const int32_t fy = static_cast<int32_t>(floorf(my * inv_fine_voxel));
        const int32_t fz = static_cast<int32_t>(floorf(mz * inv_fine_voxel));
        float best_dist2 = 1e30f;
        float best_dv = 0.0f;
        bool found_planar = false;
        float best_corner_d2 = 1e30f;
        for (int32_t dz = -1; dz <= 1; ++dz) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const int64_t slot = voxel_hash_lookup_slot(
                        fine_table, fine_mask, pack_voxel_key(fx + dx, fy + dy, fz + dz));
                    if (slot < 0)
                        continue;
                    const int32_t vid = fine_payload_idx[slot];
                    if (vid < 0)
                        continue;
                    const uint8_t state = fine_solid[vid];
                    if (state == kSolidPorous || state == kSolidTransient)
                        continue;
                    const float4 sp = fine_surfel_pos[vid];
                    const float rx = mx - sp.x;
                    const float ry = my - sp.y;
                    const float rz = mz - sp.z;
                    const float r2 = rx * rx + ry * ry + rz * rz;
                    if (state == kSolidCorner) {
                        if (r2 < best_corner_d2)
                            best_corner_d2 = r2;
                        continue;
                    }
                    const float4 sn = fine_surfel_nrm[vid];
                    const float n2 = sn.x * sn.x + sn.y * sn.y + sn.z * sn.z;
                    if (!isfinite(n2) || n2 < 0.25f)
                        continue;
                    const float sgn = (state == kSolidPlanarNeg) ? -1.0f : 1.0f;
                    const float inv_n = sgn * rsqrtf(n2);
                    const float nx = sn.x * inv_n;
                    const float ny = sn.y * inv_n;
                    const float nz = sn.z * inv_n;
                    const float dv = rx * nx + ry * ny + rz * nz;
                    const float tv = sqrtf(fmaxf(0.0f, r2 - dv * dv));
                    const float rv = fminf(fmaxf(1.25f * fine_voxel_size, 1.25f * sp.w), 0.12f);
                    const float tang_ex = fmaxf(0.0f, tv - rv);
                    const float dist2 = dv * dv + tang_ex * tang_ex;
                    if (dist2 < best_dist2) {
                        best_dist2 = dist2;
                        best_dv = dv;
                        found_planar = true;
                    }
                }
            }
        }
        const float phi_clamp = 2.0f * fine_voxel_size;
        const float corner_r = fmaxf(0.035f, 0.70f * fine_voxel_size);
        if (best_corner_d2 <= corner_r * corner_r) {
            res.on_corner = true;
        }
        if (found_planar) {
            res.valid = true;
            res.best_dist2 = best_dist2;
            res.phi = fminf(fmaxf(best_dv, -phi_clamp), phi_clamp);
        } else if (res.on_corner) {
            res.valid = true;
            res.best_dist2 = best_corner_d2;
            res.phi = fminf(sqrtf(best_corner_d2), phi_clamp);
        }
        return res;
    }

    // Queries the 0.50m planar solid bridge hash over a 3x3x3 neighborhood (including self)
    // for safe LiDAR shadow-dropout bridging (dark frescoes, 2nd-floor cornices/windowsills,
    // recessed windows). Requires |dn| <= 3.5cm and either two-sided opposite planar anchors
    // within 1.05m (spanning <= 2.1m interior dropouts) or one-sided extension <= 0.45m.
    __device__ __forceinline__ bool eval_planar_bridge(
        const uint64_t* __restrict__ bridge_table,
        const int32_t* __restrict__ bridge_payload_idx,
        const float4* __restrict__ bridge_pos,
        const float4* __restrict__ bridge_nrm,
        const size_t bridge_mask,
        const float inv_bridge_voxel,
        const float mx,
        const float my,
        const float mz,
        float& out_dn,
        float& out_nx,
        float& out_ny,
        float& out_nz) {
        if (bridge_table == nullptr || bridge_payload_idx == nullptr ||
            bridge_pos == nullptr || bridge_nrm == nullptr || bridge_mask == 0) {
            return false;
        }
        const int32_t bx = static_cast<int32_t>(floorf(mx * inv_bridge_voxel));
        const int32_t by = static_cast<int32_t>(floorf(my * inv_bridge_voxel));
        const int32_t bz = static_cast<int32_t>(floorf(mz * inv_bridge_voxel));

        constexpr float kMaxPlaneOff = 0.035f;
        constexpr float kMaxTwoSidedTang = 1.05f;
        constexpr float kMaxOneSidedTang = 0.45f;
        constexpr float kMaxTwoSidedTang2 = kMaxTwoSidedTang * kMaxTwoSidedTang;

        int32_t best_vid = -1;
        float best_abs_dn = 1e30f;
        float best_dn = 0.0f;
        float best_nx = 0.0f, best_ny = 0.0f, best_nz = 0.0f;
        float best_px = 0.0f, best_py = 0.0f, best_pz = 0.0f;

        for (int32_t dz = -1; dz <= 1; ++dz) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const int64_t slot = voxel_hash_lookup_slot(
                        bridge_table, bridge_mask, pack_voxel_key(bx + dx, by + dy, bz + dz));
                    if (slot < 0)
                        continue;
                    const int32_t vid = bridge_payload_idx[slot];
                    if (vid < 0)
                        continue;
                    const float4 bn = bridge_nrm[vid];
                    if (!isfinite(bn.w) || bn.w < 0.70f)
                        continue;
                    const float n2 = bn.x * bn.x + bn.y * bn.y + bn.z * bn.z;
                    if (!isfinite(n2) || n2 < 0.5f)
                        continue;
                    const float inv_n = rsqrtf(n2);
                    const float nx = bn.x * inv_n;
                    const float ny = bn.y * inv_n;
                    const float nz = bn.z * inv_n;
                    const float4 bp = bridge_pos[vid];
                    const float rx = mx - bp.x;
                    const float ry = my - bp.y;
                    const float rz = mz - bp.z;
                    const float dn = rx * nx + ry * ny + rz * nz;
                    const float abs_dn = fabsf(dn);
                    if (abs_dn > kMaxPlaneOff)
                        continue;
                    const float tang2 = fmaxf(0.0f, rx * rx + ry * ry + rz * rz - dn * dn);
                    if (tang2 > kMaxTwoSidedTang2)
                        continue;
                    if (abs_dn < best_abs_dn) {
                        best_abs_dn = abs_dn;
                        best_dn = dn;
                        best_vid = vid;
                        best_nx = nx;
                        best_ny = ny;
                        best_nz = nz;
                        best_px = bp.x;
                        best_py = bp.y;
                        best_pz = bp.z;
                    }
                }
            }
        }
        if (best_vid < 0)
            return false;

        // Verify two-sided vs one-sided support along the matched plane.
        float3 dirs[8];
        int n_dirs = 0;
        float min_tang = 1e30f;
        bool two_sided = false;
        for (int32_t dz = -1; dz <= 1; ++dz) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const int64_t slot = voxel_hash_lookup_slot(
                        bridge_table, bridge_mask, pack_voxel_key(bx + dx, by + dy, bz + dz));
                    if (slot < 0)
                        continue;
                    const int32_t vid = bridge_payload_idx[slot];
                    if (vid < 0)
                        continue;
                    const float4 bn = bridge_nrm[vid];
                    if (!isfinite(bn.w) || bn.w < 0.70f)
                        continue;
                    const float n2 = bn.x * bn.x + bn.y * bn.y + bn.z * bn.z;
                    if (!isfinite(n2) || n2 < 0.5f)
                        continue;
                    const float inv_n = rsqrtf(n2);
                    const float d_n = (bn.x * best_nx + bn.y * best_ny + bn.z * best_nz) * inv_n;
                    if (fabsf(d_n) < 0.90f)
                        continue;
                    const float4 bp = bridge_pos[vid];
                    const float copl =
                        fabsf((bp.x - best_px) * best_nx + (bp.y - best_py) * best_ny + (bp.z - best_pz) * best_nz);
                    if (copl > 0.05f)
                        continue;
                    const float vx = bp.x - mx;
                    const float vy = bp.y - my;
                    const float vz = bp.z - mz;
                    const float vn = vx * best_nx + vy * best_ny + vz * best_nz;
                    const float tx = vx - vn * best_nx;
                    const float ty = vy - vn * best_ny;
                    const float tz = vz - vn * best_nz;
                    const float t2 = tx * tx + ty * ty + tz * tz;
                    if (t2 > kMaxTwoSidedTang2)
                        continue;
                    const float tlen = sqrtf(t2);
                    if (tlen < min_tang)
                        min_tang = tlen;
                    if (tlen > 0.05f) {
                        const float inv_t = 1.0f / tlen;
                        const float3 u = make_float3(tx * inv_t, ty * inv_t, tz * inv_t);
                        for (int k = 0; k < n_dirs; ++k) {
                            if (dirs[k].x * u.x + dirs[k].y * u.y + dirs[k].z * u.z < -0.25f) {
                                two_sided = true;
                            }
                        }
                        if (n_dirs < 8) {
                            dirs[n_dirs++] = u;
                        }
                    }
                }
            }
        }
        if ((two_sided && min_tang <= kMaxTwoSidedTang) || (!two_sided && min_tang <= kMaxOneSidedTang)) {
            out_dn = best_dn;
            out_nx = best_nx;
            out_ny = best_ny;
            out_nz = best_nz;
            return true;
        }
        return false;
    }

    inline size_t next_power_of_two(size_t v) {
        if (v <= 1)
            return 1;
        --v;
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        if constexpr (sizeof(size_t) > 4)
            v |= v >> 32;
        return v + 1;
    }

    struct ProjectorCameraParams : kernels::BackgroundShCamera {
        float radial[6]{};
        float tangential[2]{};
        float thin_prism[4]{};
        bool has_pinhole_distortion = false;
        bool use_radial_depth = false;
        bool oriented_normals = false;
        bool zbuf_max_front_only = false;
        bool wrap_x = false;
        float min_depth = 0.30f;
        float max_depth = 60.0f;
        float min_view_cos = 0.15f;
        float f_eff = 0.0f;
        float radius_mult = 1.0f;
        float porous_max_radius = 0.0f;
        float near_max_radius = 0.0f;
        float near_max_dist = 0.0f;
        int max_splat_px = 14;
        int erosion_px = 1;
    };

    inline ProjectorCameraParams build_camera_params(const core::Camera& cam,
                                                     const int width,
                                                     const int height,
                                                     const int tile_x_offset,
                                                     const int tile_y_offset,
                                                     const LidarPriorProjectorConfig& config,
                                                     const bool oriented_normals,
                                                     const int full_width = 0,
                                                     const int full_height = 0) {
        ProjectorCameraParams cp{};
        const bool undistorted = cam.is_undistort_prepared();
        const auto cam_model = undistorted
                                   ? ::CameraModelType::PINHOLE
                                   : static_cast<::CameraModelType>(static_cast<int>(cam.camera_model_type()));
        cp.model = static_cast<int>(cam_model);
        cp.width = width;
        cp.height = height;
        const int eff_full_w = full_width > 0 ? full_width : width;
        const int eff_full_h = full_height > 0 ? full_height : height;
        assert((tile_x_offset == 0 && tile_y_offset == 0) || (full_width > 0 && full_height > 0));
        assert(tile_x_offset >= 0 && tile_y_offset >= 0 &&
               tile_x_offset + width <= eff_full_w && tile_y_offset + height <= eff_full_h);
        assert(cam_model != ::CameraModelType::EQUIRECTANGULAR ||
               (tile_x_offset == 0 && tile_y_offset == 0 && width == eff_full_w && height == eff_full_h));
        const auto [fx, fy, cx, cy] = cam.get_intrinsics();
        const float sx = cam.image_width() > 0
                             ? static_cast<float>(eff_full_w) / static_cast<float>(cam.image_width())
                             : 1.0f;
        const float sy = cam.image_height() > 0
                             ? static_cast<float>(eff_full_h) / static_cast<float>(cam.image_height())
                             : 1.0f;
        cp.fx = fx * sx;
        cp.fy = fy * sy;
        cp.cx = cx * sx - static_cast<float>(tile_x_offset);
        cp.cy = cy * sy - static_cast<float>(tile_y_offset);
        if (!undistorted && config.native_lens_domain) {
            const auto lens = kernels::resolve_depth_lens(cam);
            cp.calibrated = lens.kind != core::ProjectionKind::Pinhole;
            cp.native_lens_domain = true;
            cp.radial_limit = lens.domain_limit;
            cp.num_distortion = lens.num_distortion;
            std::copy_n(lens.distortion, lens.num_distortion, cp.distortion);
        } else if (!undistorted) {
            auto copy_dist = [](const core::Tensor& t, float* dst, size_t max_n) {
                if (!t.is_valid() || t.numel() == 0)
                    return;
                const auto h = t.cpu().contiguous();
                std::copy_n(h.ptr<float>(), std::min(max_n, h.numel()), dst);
            };
            copy_dist(cam.radial_distortion(), cp.radial, 6);
            if (cam.camera_model_type() == core::CameraModelType::THIN_PRISM_FISHEYE)
                copy_dist(cam.tangential_distortion(), cp.thin_prism, 4);
            else
                copy_dist(cam.tangential_distortion(), cp.tangential, 2);
            if (cam_model == ::CameraModelType::PINHOLE) {
                for (float c : cp.radial)
                    if (c != 0.0f)
                        cp.has_pinhole_distortion = true;
                for (float c : cp.tangential)
                    if (c != 0.0f)
                        cp.has_pinhole_distortion = true;
            }
        }
        // Match depth_loss.cu + depth_prior_ray_grid convention:
        // - Non-pinhole native cameras render radial distance ||p_cam||.
        // - Undistorted split views and single-view undistorted non-pinhole lenses (keeps_ray_distance)
        //   have depth_prior_ray_grid convert z -> radial distance.
        // - Plain pinhole cameras render planar z_cam.
        const bool radial_undistorted = undistorted && core::keeps_ray_distance(cam.undistort_params());
        cp.use_radial_depth = (cam_model != ::CameraModelType::PINHOLE) || radial_undistorted;
        cp.oriented_normals = oriented_normals;
        cp.wrap_x = (cam_model == ::CameraModelType::EQUIRECTANGULAR &&
                     tile_x_offset == 0 && width == eff_full_w);
        cp.min_depth = config.min_depth;
        cp.max_depth = config.max_depth;
        cp.min_view_cos = config.min_view_cos;
        const float f_eff = (cam_model == ::CameraModelType::EQUIRECTANGULAR)
                                ? (static_cast<float>(width) / 6.2831853f)
                                : std::max(cp.fx, cp.fy);
        cp.f_eff = f_eff;
        cp.max_splat_px = LidarPriorProjector::scaled_max_splat_px(config.max_splat_px, f_eff);
        cp.erosion_px = LidarPriorProjector::scaled_erosion_px(f_eff);
        return cp;
    }

    // Effective focal length for surfel search bounds. Accounts for fisheye
    // tangential/radial distortion magnification and virtual equirectangular fallback.
    __device__ __forceinline__ float surfel_focal(const ProjectorCameraParams& cam, float3 p, float distance) {
        if (cam.model == static_cast<int>(::CameraModelType::EQUIRECTANGULAR))
            return cam.f_eff > 0.f ? cam.f_eff : static_cast<float>(cam.width) / 6.2831853f;
        if (cam.model != static_cast<int>(::CameraModelType::FISHEYE) &&
            cam.model != static_cast<int>(::CameraModelType::THIN_PRISM_FISHEYE))
            return cam.f_eff;
        const float r = sqrtf(p.x * p.x + p.y * p.y);
        const float theta = atan2f(r, p.z);
        const float t2 = theta * theta;
        const float* const k = cam.native_lens_domain ? cam.distortion : cam.radial;
        const float poly = 1.f + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])));
        const float dpoly = 1.f + t2 * (3.f * k[0] + t2 * (5.f * k[1] + t2 * (7.f * k[2] + t2 * 9.f * k[3])));
        const float sin_theta = r / fmaxf(distance, 1e-6f);
        const float tan_scale = sin_theta > 1e-5f ? fminf(theta / sin_theta, 64.f) : (p.z >= 0.f ? 1.f : 64.f);
        const float tangential = fminf(tan_scale * fmaxf(poly, 0.f), 64.f);
        float mag = fmaxf(1.f, fmaxf(tangential, dpoly));
        if (cam.model == static_cast<int>(::CameraModelType::THIN_PRISM_FISHEYE)) {
            const float p1 = cam.native_lens_domain ? (cam.num_distortion > 4 ? cam.distortion[4] : 0.f) : cam.thin_prism[0];
            const float p2 = cam.native_lens_domain ? (cam.num_distortion > 5 ? cam.distortion[5] : 0.f) : cam.thin_prism[1];
            const float s1 = cam.native_lens_domain ? (cam.num_distortion > 6 ? cam.distortion[6] : 0.f) : cam.thin_prism[2];
            const float s2 = cam.native_lens_domain ? (cam.num_distortion > 7 ? cam.distortion[7] : 0.f) : 0.f;
            const float s3 = cam.native_lens_domain ? (cam.num_distortion > 8 ? cam.distortion[8] : 0.f) : cam.thin_prism[3];
            const float s4 = cam.native_lens_domain ? (cam.num_distortion > 9 ? cam.distortion[9] : 0.f) : 0.f;
            mag += fmaxf(1.f, tan_scale) * (6.f * theta * hypotf(p1, p2) + 2.f * theta * (hypotf(s1, s3) + 2.f * t2 * hypotf(s2, s4)));
        }
        return cam.f_eff * fminf(mag, 64.f);
    }

    __device__ __forceinline__ float equirect_cos_lat(const float3 p_c, const float dist_c) {
        return fmaxf(sqrtf(p_c.x * p_c.x + p_c.z * p_c.z) / fmaxf(dist_c, 1e-6f), 0.25f);
    }

    __device__ __forceinline__ int equirect_x_radius(
        const float f_eff, const float r_world, const float proj_denom,
        const float cos_lat, const int max_r) {
        return min(4 * max_r, max(1, static_cast<int>(ceilf(f_eff * r_world / (proj_denom * cos_lat)))));
    }

    __device__ __forceinline__ int wrap_col(const int px, const int width) {
        const int m = px % width;
        return m < 0 ? m + width : m;
    }

    // Compile the iterative camera models out of calibrated and plain pinhole splat loops.
    inline bool direct_rays(const ProjectorCameraParams& cam) {
        return cam.ray_lut || (cam.model == static_cast<int>(::CameraModelType::PINHOLE) &&
                               !cam.calibrated && !cam.has_pinhole_distortion);
    }

    template <bool Direct = false>
    __device__ __forceinline__ float4 compute_unit_camera_ray(
        const ProjectorCameraParams& cam, const int px, const int py) {
        if (cam.ray_lut) {
            float3 ray;
            if (!kernels::decode_oct_ray(cam.ray_lut[static_cast<size_t>(py) * cam.ray_stride + px], ray))
                return make_float4(0.f, 0.f, 1.f, 0.f);
            return make_float4(ray.x, ray.y, ray.z, 1.f);
        }
        if (!Direct && cam.calibrated) {
            float dir[3];
            const bool valid = kernels::calibrated_camera_ray(cam, px, py, dir);
            return make_float4(dir[0], dir[1], dir[2], valid ? 1.f : 0.f);
        }
        const glm::fvec2 uv{static_cast<float>(px) + 0.5f, static_cast<float>(py) + 0.5f};
        if (Direct || cam.model == static_cast<int>(::CameraModelType::PINHOLE)) {
            if (!Direct && cam.has_pinhole_distortion) {
                OpenCVPinholeCameraModel<>::Parameters k{};
                k.resolution = {static_cast<uint32_t>(cam.width), static_cast<uint32_t>(cam.height)};
                k.focal_length = {cam.fx, cam.fy};
                k.principal_point = {cam.cx, cam.cy};
                for (int i = 0; i < 6; ++i)
                    k.radial_coeffs[i] = cam.radial[i];
                for (int i = 0; i < 2; ++i)
                    k.tangential_coeffs[i] = cam.tangential[i];
                const auto cr = OpenCVPinholeCameraModel<>(k).image_point_to_camera_ray(uv);
                if (!cr.valid_flag)
                    return make_float4(0.0f, 0.0f, 1.0f, 0.0f);
                const float inv = rsqrtf(fmaxf(cr.ray_dir.x * cr.ray_dir.x +
                                                   cr.ray_dir.y * cr.ray_dir.y +
                                                   cr.ray_dir.z * cr.ray_dir.z,
                                               1e-12f));
                return make_float4(cr.ray_dir.x * inv, cr.ray_dir.y * inv, cr.ray_dir.z * inv, 1.0f);
            }
            const float rx = (uv.x - cam.cx) / cam.fx;
            const float ry = (uv.y - cam.cy) / cam.fy;
            const float inv = rsqrtf(rx * rx + ry * ry + 1.0f);
            return make_float4(rx * inv, ry * inv, inv, 1.0f);
        }
        if (cam.model == static_cast<int>(::CameraModelType::FISHEYE)) {
            OpenCVFisheyeCameraModel<>::Parameters k{};
            k.resolution = {static_cast<uint32_t>(cam.width), static_cast<uint32_t>(cam.height)};
            k.focal_length = {cam.fx, cam.fy};
            k.principal_point = {cam.cx, cam.cy};
            for (int i = 0; i < 4; ++i)
                k.radial_coeffs[i] = cam.radial[i];
            const auto cr = OpenCVFisheyeCameraModel<>(k).image_point_to_camera_ray(uv);
            if (!cr.valid_flag)
                return make_float4(0.0f, 0.0f, 1.0f, 0.0f);
            const float inv = rsqrtf(fmaxf(cr.ray_dir.x * cr.ray_dir.x +
                                               cr.ray_dir.y * cr.ray_dir.y +
                                               cr.ray_dir.z * cr.ray_dir.z,
                                           1e-12f));
            return make_float4(cr.ray_dir.x * inv, cr.ray_dir.y * inv, cr.ray_dir.z * inv, 1.0f);
        }
        if (cam.model == static_cast<int>(::CameraModelType::THIN_PRISM_FISHEYE)) {
            ThinPrismFisheyeCameraModel<>::Parameters k{};
            k.resolution = {static_cast<uint32_t>(cam.width), static_cast<uint32_t>(cam.height)};
            k.focal_length = {cam.fx, cam.fy};
            k.principal_point = {cam.cx, cam.cy};
            for (int i = 0; i < 4; ++i) {
                k.radial_coeffs[i] = cam.radial[i];
                k.thin_prism_coeffs[i] = cam.thin_prism[i];
            }
            const auto cr = ThinPrismFisheyeCameraModel<>(k).image_point_to_camera_ray(uv);
            if (!cr.valid_flag)
                return make_float4(0.0f, 0.0f, 1.0f, 0.0f);
            const float inv = rsqrtf(fmaxf(cr.ray_dir.x * cr.ray_dir.x +
                                               cr.ray_dir.y * cr.ray_dir.y +
                                               cr.ray_dir.z * cr.ray_dir.z,
                                           1e-12f));
            return make_float4(cr.ray_dir.x * inv, cr.ray_dir.y * inv, cr.ray_dir.z * inv, 1.0f);
        }
        if (cam.model == static_cast<int>(::CameraModelType::EQUIRECTANGULAR)) {
            EquirectangularCameraModel::Parameters k{};
            k.resolution = {static_cast<uint32_t>(cam.width), static_cast<uint32_t>(cam.height)};
            const auto cr = EquirectangularCameraModel(k).image_point_to_camera_ray(uv);
            if (!cr.valid_flag)
                return make_float4(0.0f, 0.0f, 1.0f, 0.0f);
            const float inv = rsqrtf(fmaxf(cr.ray_dir.x * cr.ray_dir.x +
                                               cr.ray_dir.y * cr.ray_dir.y +
                                               cr.ray_dir.z * cr.ray_dir.z,
                                           1e-12f));
            return make_float4(cr.ray_dir.x * inv, cr.ray_dir.y * inv, cr.ray_dir.z * inv, 1.0f);
        }
        return make_float4(0.0f, 0.0f, 1.0f, 0.0f);
    }

    __device__ __forceinline__ bool project_camera_point(
        const ProjectorCameraParams& cam,
        const float3 p_c,
        float& u_out,
        float& v_out) {
        if (cam.calibrated) {
            float2 uv;
            float depth;
            if (!kernels::project_camera_point(cam, p_c, uv, depth))
                return false;
            u_out = uv.x;
            v_out = uv.y;
            return true;
        }
        if (cam.model == static_cast<int>(::CameraModelType::PINHOLE)) {
            if (p_c.z <= 1e-4f)
                return false;
            if (cam.has_pinhole_distortion) {
                OpenCVPinholeCameraModel<>::Parameters k{};
                k.resolution = {static_cast<uint32_t>(cam.width), static_cast<uint32_t>(cam.height)};
                k.focal_length = {cam.fx, cam.fy};
                k.principal_point = {cam.cx, cam.cy};
                for (int i = 0; i < 6; ++i)
                    k.radial_coeffs[i] = cam.radial[i];
                for (int i = 0; i < 2; ++i)
                    k.tangential_coeffs[i] = cam.tangential[i];
                const auto res = OpenCVPinholeCameraModel<>(k).camera_ray_to_image_point(
                    glm::fvec3{p_c.x, p_c.y, p_c.z}, 0.05f);
                if (!res.valid_flag)
                    return false;
                u_out = res.imagePoint.x;
                v_out = res.imagePoint.y;
                return isfinite(u_out) && isfinite(v_out);
            }
            u_out = cam.fx * (p_c.x / p_c.z) + cam.cx;
            v_out = cam.fy * (p_c.y / p_c.z) + cam.cy;
            return isfinite(u_out) && isfinite(v_out);
        }
        const float inv_r = rsqrtf(fmaxf(p_c.x * p_c.x + p_c.y * p_c.y + p_c.z * p_c.z, 1e-12f));
        const glm::fvec3 ray{p_c.x * inv_r, p_c.y * inv_r, p_c.z * inv_r};
        if (cam.model == static_cast<int>(::CameraModelType::FISHEYE)) {
            OpenCVFisheyeCameraModel<>::Parameters k{};
            k.resolution = {static_cast<uint32_t>(cam.width), static_cast<uint32_t>(cam.height)};
            k.focal_length = {cam.fx, cam.fy};
            k.principal_point = {cam.cx, cam.cy};
            for (int i = 0; i < 4; ++i)
                k.radial_coeffs[i] = cam.radial[i];
            const auto res = OpenCVFisheyeCameraModel<>(k).camera_ray_to_image_point(ray, 0.05f);
            if (!res.valid_flag)
                return false;
            u_out = res.imagePoint.x;
            v_out = res.imagePoint.y;
            return true;
        }
        if (cam.model == static_cast<int>(::CameraModelType::THIN_PRISM_FISHEYE)) {
            ThinPrismFisheyeCameraModel<>::Parameters k{};
            k.resolution = {static_cast<uint32_t>(cam.width), static_cast<uint32_t>(cam.height)};
            k.focal_length = {cam.fx, cam.fy};
            k.principal_point = {cam.cx, cam.cy};
            for (int i = 0; i < 4; ++i) {
                k.radial_coeffs[i] = cam.radial[i];
                k.thin_prism_coeffs[i] = cam.thin_prism[i];
            }
            const auto res = ThinPrismFisheyeCameraModel<>(k).camera_ray_to_image_point(ray, 0.05f);
            if (!res.valid_flag)
                return false;
            u_out = res.imagePoint.x;
            v_out = res.imagePoint.y;
            return true;
        }
        if (cam.model == static_cast<int>(::CameraModelType::EQUIRECTANGULAR)) {
            EquirectangularCameraModel::Parameters k{};
            k.resolution = {static_cast<uint32_t>(cam.width), static_cast<uint32_t>(cam.height)};
            const auto res = EquirectangularCameraModel(k).camera_ray_to_image_point(ray, 0.05f);
            if (!res.valid_flag)
                return false;
            u_out = res.imagePoint.x;
            v_out = res.imagePoint.y;
            return true;
        }
        return false;
    }

    // Largest eigenvector + eigenvalue of a 3x3 symmetric PSD matrix via cyclic Jacobi.
    // Used for sign-invariant orientation averaging sum(n_i n_i^T) of unoriented normals
    // so vertical walls (nz ~ 0) and 45-deg walls have zero +/- sign cancelation.
    __device__ __forceinline__ float3 largest_eigenvector_sym3x3(
        float a00, float a01, float a02,
        float a11, float a12, float a22,
        float& out_max_eval) {
        float A[3][3] = {
            {a00, a01, a02},
            {a01, a11, a12},
            {a02, a12, a22},
        };
        float V[3][3] = {
            {1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f},
        };
        constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (int sweep = 0; sweep < 6; ++sweep) {
            for (int pair = 0; pair < 3; ++pair) {
                const int p = pairs[pair][0];
                const int q = pairs[pair][1];
                const float apq = A[p][q];
                if (fabsf(apq) <= 1e-12f)
                    continue;
                const float tau = (A[q][q] - A[p][p]) / (2.0f * apq);
                const float t = (tau >= 0.0f ? 1.0f : -1.0f) / (fabsf(tau) + sqrtf(1.0f + tau * tau));
                const float c = rsqrtf(1.0f + t * t);
                const float s = t * c;
                const float app = A[p][p];
                const float aqq = A[q][q];
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = A[q][p] = 0.0f;
                const int r = 3 - p - q;
                const float arp = A[r][p];
                const float arq = A[r][q];
                A[r][p] = A[p][r] = c * arp - s * arq;
                A[r][q] = A[q][r] = s * arp + c * arq;
                for (int k = 0; k < 3; ++k) {
                    const float vkp = V[k][p];
                    const float vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
        }
        const float d0 = fmaxf(A[0][0], 0.0f);
        const float d1 = fmaxf(A[1][1], 0.0f);
        const float d2 = fmaxf(A[2][2], 0.0f);
        int max_col = 0;
        float lam_max = d0;
        if (d1 > lam_max) {
            max_col = 1;
            lam_max = d1;
        }
        if (d2 > lam_max) {
            max_col = 2;
            lam_max = d2;
        }
        out_max_eval = lam_max;
        float nx = V[0][max_col];
        float ny = V[1][max_col];
        float nz = V[2][max_col];
        const float inv = rsqrtf(fmaxf(nx * nx + ny * ny + nz * nz, 1e-12f));
        nx *= inv;
        ny *= inv;
        nz *= inv;
        // Canonicalize output sign deterministically by dominant absolute axis.
        const float ax = fabsf(nx), ay = fabsf(ny), az = fabsf(nz);
        const bool flip = (ax >= ay && ax >= az) ? (nx < 0.0f)
                                                 : ((ay >= az) ? (ny < 0.0f) : (nz < 0.0f));
        if (flip) {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }
        return make_float3(nx, ny, nz);
    }

    inline kernels::PhotoCHW prepare_photo(const core::Tensor& input, core::Tensor& storage, cudaStream_t stream) {
        input.sync_to_stream(stream);
        const core::CUDAStreamGuard guard(stream);
        storage = input.is_contiguous() ? input : input.contiguous();
        return {storage.data_ptr(), storage.dtype() == core::DataType::UInt8};
    }

    // Photo-based sky predicate for LiDAR solid-label gating (no dependency on learned SH sky).
    // Returns true when the pixel sits in a locally smooth (5x5 luma std < 0.022), bright or bluish
    // non-warm patch consistent with real open sky, rejecting textured far buildings, trees, valleys,
    // and masonry behind ivy so BackgroundSH never absorbs far structure into a beige horizon.
    // Returns true when photo_chw is null for backward compatibility with geometry-only callers.
    __device__ __forceinline__ bool photo_is_sky_like(
        kernels::PhotoCHW photo_chw,
        const int width,
        const int height,
        const int px,
        const int py) {
        if (!photo_chw || width <= 0 || height <= 0)
            return true;
        const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        const size_t cidx = static_cast<size_t>(py) * static_cast<size_t>(width) + static_cast<size_t>(px);
        const float r = photo_chw[cidx];
        const float g = photo_chw[num_pixels + cidx];
        const float b = photo_chw[2 * num_pixels + cidx];
        if (!isfinite(r) || !isfinite(g) || !isfinite(b))
            return false;
        const float lum = 0.299f * r + 0.587f * g + 0.114f * b;
        const bool bluish = (b - r) >= 0.055f;
        if (lum < 0.56f && !bluish)
            return false;
        // Reject warm tan/beige/ochre facades and sunlit stone walls that lack blue sky hue.
        if (!bluish && (r - b) > 0.045f)
            return false;
        float sum_l = 0.0f;
        float sum_l2 = 0.0f;
        for (int dy = -2; dy <= 2; ++dy) {
            const int ny = min(max(py + dy, 0), height - 1);
            const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(width);
            for (int dx = -2; dx <= 2; ++dx) {
                const int nx = min(max(px + dx, 0), width - 1);
                const size_t q = row + static_cast<size_t>(nx);
                const float nl = 0.299f * photo_chw[q] +
                                 0.587f * photo_chw[num_pixels + q] +
                                 0.114f * photo_chw[2 * num_pixels + q];
                sum_l += nl;
                sum_l2 += nl * nl;
            }
        }
        const float mean_l = sum_l * (1.0f / 25.0f);
        const float var_l = fmaxf(0.0f, sum_l2 * (1.0f / 25.0f) - mean_l * mean_l);
        return var_l < (0.022f * 0.022f);
    }

    // Single-pixel sky-color check (no 5x5 smoothness requirement): true when this pixel itself
    // looks like bright neutral/overcast or bluish sky (e.g. sky visible through bare winter twigs
    // where 5x5 variance is high due to adjacent branches). Prevents B/W sealing + log-barrier
    // completeness from turning porous twig crowns into opaque frosted-white blobs while keeping
    // warm/dark far buildings sealed.
    __device__ __forceinline__ bool photo_pixel_has_sky_color(
        kernels::PhotoCHW photo_chw,
        const int width,
        const int height,
        const int px,
        const int py) {
        if (!photo_chw || width <= 0 || height <= 0 ||
            px < 0 || py < 0 || px >= width || py >= height)
            return false;
        const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        const size_t cidx = static_cast<size_t>(py) * static_cast<size_t>(width) + static_cast<size_t>(px);
        const float r = photo_chw[cidx];
        const float g = photo_chw[num_pixels + cidx];
        const float b = photo_chw[2 * num_pixels + cidx];
        if (!isfinite(r) || !isfinite(g) || !isfinite(b))
            return false;
        const float lum = 0.299f * r + 0.587f * g + 0.114f * b;
        const bool bluish = (b - r) >= 0.055f && b >= 0.45f;
        if (bluish)
            return true;
        return (lum >= 0.62f) && ((r - b) <= 0.035f);
    }

    // Cross-TU CUDA launchers shared between support shell, solid field, projection, and carving.
    void launch_assign_voxel_payload_indices(
        const uint64_t* keys,
        size_t cap,
        int32_t* payload_idx,
        int32_t* num_voxels_out,
        cudaStream_t stream);

    void launch_finalize_surfel_field(
        float* surfel_pos,
        float* surfel_nrm,
        const float* surfel_outer,
        float4* surfel_line_inout,
        const int32_t* surfel_cnt,
        size_t num_voxels,
        cudaStream_t stream);

    void launch_project_depth_zbuf(
        const float* positions,
        const float* normals,
        const float* radii,
        const uint8_t* point_solid,
        size_t count,
        const float* w2c,
        const ProjectorCameraParams& cp,
        uint32_t* zbuf_u32,
        float* depth_out,
        cudaStream_t stream);

} // namespace lfs::training::lidar_detail
