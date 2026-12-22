/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "lidar_prior_internal.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace lfs::training {

    using namespace lidar_detail;

    namespace {

        template <bool MaskU8>
        __global__ void accumulate_freespace_kernel(
            const float* __restrict__ means,
            const float* __restrict__ raw_opacities,
            const float* __restrict__ scaling_raw,
            const float* __restrict__ rotations_raw,
            const bool* __restrict__ frozen_mask,
            const size_t frozen_size,
            const bool* __restrict__ deleted_mask,
            const size_t deleted_size,
            const size_t num_splats,
            const float* __restrict__ w2c,
            const ProjectorCameraParams cam,
            const float* __restrict__ lidar_depth,
            const float* __restrict__ lidar_solid_depth,
            const void* __restrict__ mask_ptr,
            const uint64_t* __restrict__ fine_table,
            const int32_t* __restrict__ fine_payload_idx,
            const float4* __restrict__ fine_surfel_pos,
            const float4* __restrict__ fine_surfel_nrm,
            const uint8_t* __restrict__ fine_solid,
            const float4* __restrict__ fine_surfel_line,
            const uint64_t* __restrict__ fine_subvoxel_mask,
            const size_t fine_mask,
            const float inv_fine_voxel,
            const float fine_voxel_size,
            const bool virtual_view,
            int32_t* __restrict__ violations,
            int32_t* __restrict__ surface_hits,
            int32_t* __restrict__ occluded,
            int32_t* __restrict__ open_views,
            int32_t* __restrict__ virt_violations,
            int32_t* __restrict__ lobe_violations) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_splats)
                return;
            if (frozen_mask != nullptr && i < frozen_size && frozen_mask[i])
                return;
            if (deleted_mask != nullptr && i < deleted_size && deleted_mask[i])
                return;

            const float raw_op = raw_opacities[i];
            if (!isfinite(raw_op) || raw_op < -5.6f) // already below MRNF prune threshold
                return;

            const float px_w = means[i * 3 + 0];
            const float py_w = means[i * 3 + 1];
            const float pz_w = means[i * 3 + 2];

            // Strict own 4x4x4 sub-voxel raw-LiDAR-point immunity (~1.25-1.9cm): protects real
            // laser points while letting 2-5cm front-of-column/parapet fringe floaters be carved.
            bool raw_own_ok = false;
            if (fine_table != nullptr && fine_mask > 0) {
                if (fine_subvoxel_mask != nullptr && fine_payload_idx != nullptr) {
                    raw_own_ok = has_raw_subvoxel_own(
                        fine_table, fine_payload_idx, fine_subvoxel_mask, fine_mask, inv_fine_voxel, px_w, py_w, pz_w);
                } else {
                    const int32_t fx = static_cast<int32_t>(floorf(px_w * inv_fine_voxel));
                    const int32_t fy = static_cast<int32_t>(floorf(py_w * inv_fine_voxel));
                    const int32_t fz = static_cast<int32_t>(floorf(pz_w * inv_fine_voxel));
                    raw_own_ok = voxel_hash_contains(fine_table, fine_mask, pack_voxel_key(fx, fy, fz));
                }
            }

            auto sample_5tap_minmax =
                [&](const int px, const int py, float& d_center_out, float& d_near_out, float& d_max_out) -> bool {
                const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(cam.width) + static_cast<size_t>(px);
                if (mask_ptr != nullptr) {
                    if constexpr (MaskU8) {
                        if (static_cast<const uint8_t*>(mask_ptr)[pidx] < 128)
                            return false;
                    } else {
                        if (static_cast<const float*>(mask_ptr)[pidx] < 0.5f)
                            return false;
                    }
                }
                const float dc = lidar_depth[pidx];
                d_center_out = dc;
                if (!(dc > 0.5f) || !isfinite(dc)) {
                    d_near_out = 0.0f;
                    d_max_out = 0.0f;
                    return true;
                }
                float dn = dc;
                float dm = dc;
                if (px > 0) {
                    const float d = lidar_depth[pidx - 1];
                    if (d > 0.5f && isfinite(d)) {
                        dn = fminf(dn, d);
                        dm = fmaxf(dm, d);
                    }
                }
                if (px + 1 < cam.width) {
                    const float d = lidar_depth[pidx + 1];
                    if (d > 0.5f && isfinite(d)) {
                        dn = fminf(dn, d);
                        dm = fmaxf(dm, d);
                    }
                }
                if (py > 0) {
                    const float d = lidar_depth[pidx - static_cast<size_t>(cam.width)];
                    if (d > 0.5f && isfinite(d)) {
                        dn = fminf(dn, d);
                        dm = fmaxf(dm, d);
                    }
                }
                if (py + 1 < cam.height) {
                    const float d = lidar_depth[pidx + static_cast<size_t>(cam.width)];
                    if (d > 0.5f && isfinite(d)) {
                        dn = fminf(dn, d);
                        dm = fmaxf(dm, d);
                    }
                }
                d_near_out = dn;
                d_max_out = dm;
                return true;
            };

            // On real views, test p ± 2*sigma_max along the major axis even for raw-supported
            // splats so oversized column/sill surfels overhanging into open arch air get halved.
            if (!virtual_view && scaling_raw != nullptr && rotations_raw != nullptr && lobe_violations != nullptr) {
                const float ls0 = scaling_raw[i * 3 + 0];
                const float ls1 = scaling_raw[i * 3 + 1];
                const float ls2 = scaling_raw[i * 3 + 2];
                int max_ax = 0;
                float max_ls = ls0;
                if (ls1 > max_ls) {
                    max_ax = 1;
                    max_ls = ls1;
                }
                if (ls2 > max_ls) {
                    max_ax = 2;
                    max_ls = ls2;
                }
                if (isfinite(max_ls) && max_ls > -3.101093f) { // exp(-3.1011) = 0.045m
                    const float qw = rotations_raw[i * 4 + 0];
                    const float qx = rotations_raw[i * 4 + 1];
                    const float qy = rotations_raw[i * 4 + 2];
                    const float qz = rotations_raw[i * 4 + 3];
                    const float qn2 = qw * qw + qx * qx + qy * qy + qz * qz;
                    if (isfinite(qn2) && qn2 > 1e-12f) {
                        const float inv_q = rsqrtf(qn2);
                        const float nw = qw * inv_q;
                        const float nx = qx * inv_q;
                        const float ny = qy * inv_q;
                        const float nz = qz * inv_q;
                        float ax = 0.0f, ay = 0.0f, az = 0.0f;
                        if (max_ax == 0) {
                            ax = 1.0f - 2.0f * (ny * ny + nz * nz);
                            ay = 2.0f * (nx * ny + nw * nz);
                            az = 2.0f * (nx * nz - nw * ny);
                        } else if (max_ax == 1) {
                            ax = 2.0f * (nx * ny - nw * nz);
                            ay = 1.0f - 2.0f * (nx * nx + nz * nz);
                            az = 2.0f * (ny * nz + nw * nx);
                        } else {
                            ax = 2.0f * (nx * nz + nw * ny);
                            ay = 2.0f * (ny * nz - nw * nx);
                            az = 1.0f - 2.0f * (nx * nx + ny * ny);
                        }
                        const float ext = 2.0f * expf(fminf(max_ls, 3.0f));
                        bool lobe_viol = false;
                        for (int sgn = -1; sgn <= 1; sgn += 2) {
                            const float lx = px_w + static_cast<float>(sgn) * ext * ax;
                            const float ly = py_w + static_cast<float>(sgn) * ext * ay;
                            const float lz = pz_w + static_cast<float>(sgn) * ext * az;
                            if (fine_table != nullptr && fine_mask > 0 && fine_subvoxel_mask != nullptr &&
                                fine_payload_idx != nullptr &&
                                has_raw_subvoxel_own(fine_table, fine_payload_idx, fine_subvoxel_mask,
                                                     fine_mask, inv_fine_voxel, lx, ly, lz)) {
                                continue;
                            }
                            if (fine_solid != nullptr && fine_table != nullptr && fine_mask > 0) {
                                const SolidPhiResult tip_phi = eval_solid_phi(
                                    fine_table, fine_payload_idx, fine_surfel_pos, fine_surfel_nrm, fine_solid,
                                    fine_mask, inv_fine_voxel, fine_voxel_size, lx, ly, lz);
                                if (tip_phi.on_corner || tip_phi.within(fmaxf(0.03f, 0.60f * fine_voxel_size))) {
                                    continue;
                                }
                            }
                            const float3 lc = make_float3(
                                w2c[0] * lx + w2c[1] * ly + w2c[2] * lz + w2c[3],
                                w2c[4] * lx + w2c[5] * ly + w2c[6] * lz + w2c[7],
                                w2c[8] * lx + w2c[9] * ly + w2c[10] * lz + w2c[11]);
                            const float ld2 = lc.x * lc.x + lc.y * lc.y + lc.z * lc.z;
                            // Restrict lobe-overhang halving (3cm floor) to dense near-field LiDAR range
                            // (<= 8m: archways, columns, sills) so sparse 8-60m roads/vehicles/roofs whose
                            // tips span LiDAR scan-ring gaps are never shredded into Swiss-cheese holes.
                            const float lobe_max_d = fminf(cam.max_depth, 8.0f);
                            if (ld2 < 0.04f || ld2 > lobe_max_d * lobe_max_d)
                                continue;
                            float lu = 0.0f, lv = 0.0f;
                            if (!project_camera_point(cam, lc, lu, lv))
                                continue;
                            const int lpx = static_cast<int>(floorf(lu));
                            const int lpy = static_cast<int>(floorf(lv));
                            if (lpx < 0 || lpx >= cam.width || lpy < 0 || lpy >= cam.height)
                                continue;
                            float ldc = 0.0f, ldn = 0.0f, ldm = 0.0f;
                            if (!sample_5tap_minmax(lpx, lpy, ldc, ldn, ldm) || !(ldc > 0.5f))
                                continue;
                            const float d_lobe = cam.use_radial_depth ? sqrtf(ld2) : lc.z;
                            const float lmargin = fmaxf(0.045f, 0.02f * ldn);
                            if (d_lobe > 0.15f && d_lobe < ldn - lmargin) {
                                lobe_viol = true;
                                break;
                            }
                        }
                        if (lobe_viol) {
                            lobe_violations[i] += 1;
                        }
                    }
                }
            }

            if (raw_own_ok) {
                return;
            }
            if (fine_solid != nullptr && fine_table != nullptr && fine_mask > 0) {
                const SolidPhiResult c_phi = eval_solid_phi(
                    fine_table, fine_payload_idx, fine_surfel_pos, fine_surfel_nrm, fine_solid,
                    fine_mask, inv_fine_voxel, fine_voxel_size, px_w, py_w, pz_w);
                if (c_phi.on_corner || c_phi.within(fmaxf(0.015f, 0.30f * fine_voxel_size))) {
                    return;
                }
            }

            // Virtual raised views additionally skip any splat within 5cm of a non-transient fine LiDAR surfel.
            if (virtual_view && fine_table != nullptr && fine_payload_idx != nullptr &&
                fine_surfel_pos != nullptr && fine_mask > 0 &&
                fine_surfel_within_radius(fine_table, fine_payload_idx, fine_surfel_pos, fine_mask,
                                          inv_fine_voxel, px_w, py_w, pz_w, 0.05f * 0.05f, fine_solid)) {
                return;
            }

            const float3 p_c = make_float3(
                w2c[0] * px_w + w2c[1] * py_w + w2c[2] * pz_w + w2c[3],
                w2c[4] * px_w + w2c[5] * py_w + w2c[6] * pz_w + w2c[7],
                w2c[8] * px_w + w2c[9] * py_w + w2c[10] * pz_w + w2c[11]);

            const float dist2_c = p_c.x * p_c.x + p_c.y * p_c.y + p_c.z * p_c.z;
            const float fs_max_d = fmaxf(cam.max_depth, 150.0f);
            if (dist2_c < 0.04f || dist2_c > fs_max_d * fs_max_d)
                return;

            float u = 0.0f, v = 0.0f;
            if (!project_camera_point(cam, p_c, u, v))
                return;
            const int px = static_cast<int>(floorf(u));
            const int py = static_cast<int>(floorf(v));
            if (px < 0 || px >= cam.width || py < 0 || py >= cam.height)
                return;

            const float d_splat = cam.use_radial_depth ? sqrtf(dist2_c) : p_c.z;
            if (!(d_splat > 0.15f))
                return;

            if (virtual_view) {
                if (virt_violations == nullptr || px < 1 || px + 1 >= cam.width || py < 1 || py + 1 >= cam.height)
                    return;
                // Require full 3x3 valid consistent LiDAR neighborhood to prevent silhouette x-raying.
                float d_min = 1e30f;
                float d_max = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    const size_t row = static_cast<size_t>(py + dy) * static_cast<size_t>(cam.width);
                    for (int dx = -1; dx <= 1; ++dx) {
                        const float d = lidar_depth[row + static_cast<size_t>(px + dx)];
                        if (!(d > 0.5f) || !isfinite(d))
                            return;
                        d_min = fminf(d_min, d);
                        d_max = fmaxf(d_max, d);
                    }
                }
                if (d_max - d_min > fmaxf(0.15f, 0.15f * d_min))
                    return;
                const float v_margin = fmaxf(0.075f, 0.025f * d_min);
                const float v_surf = fmaxf(0.06f, 0.025f * d_min);
                if (d_splat < d_min - v_margin) {
                    virt_violations[i] += 1;
                } else if (fabsf(d_splat - d_min) <= v_surf) {
                    surface_hits[i] += 1;
                }
                return;
            }

            float d_center = 0.0f, d_near = 0.0f, d_max = 0.0f;
            if (!sample_5tap_minmax(px, py, d_center, d_near, d_max))
                return;

            const bool c_ok = (d_center > 0.5f && isfinite(d_center));
            if (!c_ok) {
                if (open_views != nullptr)
                    open_views[i] += 1;
                return;
            }

            // Conservative 5-tap d_near classification (protects bicycles, bushes, doorways, and bars
            // from x-ray over-carving), plus surgical F1 mid-air puff carving strictly in empty space
            // (>8cm from any fine surfel) between a foreground bar and a far background wall.
            // Inside volumetric non-linear porous LiDAR clouds (hedges, ivy, foliage, bicycles within 6.5cm
            // of >=2 non-linear kSolidPorous fine surfels), use a wider 18cm/6% depth margin so outer leaves
            // and bicycle frames are never X-ray murdered by deeper laser returns, while single isolated
            // column/parapet edge voxels never earn an 18cm smoke bubble.
            const bool in_vol_porous = fine_volumetric_porous_interior(
                fine_table, fine_payload_idx, fine_surfel_pos, fine_solid, fine_surfel_line,
                fine_mask, inv_fine_voxel, px_w, py_w, pz_w, 0.12f * 0.12f, 2);
            bool hit_is_verified_solid = (lidar_solid_depth == nullptr);
            if (lidar_solid_depth != nullptr) {
                const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(cam.width) + static_cast<size_t>(px);
                const float ds = lidar_solid_depth[pidx];
                hit_is_verified_solid =
                    (ds > 0.5f && isfinite(ds) && fabsf(ds - d_near) <= fmaxf(0.10f, 0.04f * d_near));
            }
            // Reserve the wide 22cm / 7% cushion strictly for splats genuinely INSIDE volumetric
            // porous foliage (hedges, ivy, bushes, trees). Floating empty-air haze above uneven
            // grass or non-planar ground (!in_vol_porous && !hit_is_verified_solid) keeps a tight
            // 8.5cm / 3.5% margin so rough grass stays hole-free while 10-50cm ground mist is carved.
            const float margin =
                in_vol_porous ? fmaxf(0.22f, 0.07f * d_near)
                              : (hit_is_verified_solid ? fmaxf(0.055f, 0.025f * d_near)
                                                       : fmaxf(0.085f, 0.035f * d_near));
            const float surf_band =
                in_vol_porous ? fmaxf(0.18f, 0.06f * d_near)
                              : (hit_is_verified_solid ? fmaxf(0.060f, 0.028f * d_near)
                                                       : fmaxf(0.070f, 0.030f * d_near));
            const bool mid_air_between_bar_and_wall =
                (d_center > d_near + fmaxf(0.50f, 0.15f * d_near)) &&
                (d_splat > d_near + fmaxf(0.18f, 0.05f * d_near)) &&
                (d_splat < d_center - fmaxf(0.18f, 0.05f * d_center)) &&
                !(fine_table != nullptr && fine_payload_idx != nullptr && fine_surfel_pos != nullptr &&
                  fine_mask > 0 &&
                  fine_surfel_within_radius(fine_table, fine_payload_idx, fine_surfel_pos, fine_mask,
                                            inv_fine_voxel, px_w, py_w, pz_w, 0.08f * 0.08f, fine_solid));
            if (mid_air_between_bar_and_wall) {
                violations[i] += 1;
            } else if (d_splat < d_near - margin) {
                violations[i] += 1;
            } else if (fabsf(d_splat - d_near) <= surf_band) {
                surface_hits[i] += 1;
            } else if (occluded != nullptr) {
                // Occlusion ("hidden") tests strictly against non-porous SOLID LiDAR when available so
                // bare winter tree branches and ivy never count as impenetrable walls that kill distant
                // buildings, valleys, or ivy-shadowed stone behind them.
                float d_occ_ref = d_near;
                if (lidar_solid_depth != nullptr) {
                    const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(cam.width) + static_cast<size_t>(px);
                    const float ds = lidar_solid_depth[pidx];
                    if (!(ds > 0.5f) || !isfinite(ds)) {
                        if (open_views != nullptr)
                            open_views[i] += 1;
                        return;
                    }
                    d_occ_ref = ds;
                }
                const float occ_margin = fmaxf(0.30f, 0.08f * d_occ_ref);
                if (d_splat > d_occ_ref + occ_margin) {
                    occluded[i] += 1;
                }
            }
        }

        // Tests candidate raised virtual poses C_virt = C_anchor + h * up_axis along 8 vertical
        // samples from C_anchor to C_virt: marks clear[k] = 1 only when no LiDAR ceiling/wall lies
        // within 0.30m of the path or raised pose.
        __global__ void check_virtual_pose_clearance_kernel(
            const float* __restrict__ anchors,
            const size_t num_anchors,
            const float up_x,
            const float up_y,
            const float up_z,
            const float lift_h,
            const uint64_t* __restrict__ fine_table,
            const int32_t* __restrict__ fine_payload_idx,
            const float4* __restrict__ fine_surfel_pos,
            const size_t fine_mask,
            const float inv_fine_voxel,
            uint8_t* __restrict__ clear_out) {
            const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (k >= num_anchors)
                return;
            const float ax = anchors[k * 3 + 0];
            const float ay = anchors[k * 3 + 1];
            const float az = anchors[k * 3 + 2];
            constexpr float kClearR2 = 0.30f * 0.30f;
            bool ok = true;
            for (int s = 2; s <= 8; ++s) {
                const float t = static_cast<float>(s) * (0.125f * lift_h);
                if (fine_surfel_within_radius(
                        fine_table, fine_payload_idx, fine_surfel_pos, fine_mask, inv_fine_voxel,
                        ax + t * up_x, ay + t * up_y, az + t * up_z, kClearR2)) {
                    ok = false;
                    break;
                }
            }
            clear_out[k] = ok ? 1u : 0u;
        }

        __global__ void suppress_freespace_kernel(
            const float* __restrict__ means,
            float* __restrict__ raw_opacities,
            float* __restrict__ scaling_raw,
            const float* __restrict__ rotations_raw,
            const bool* __restrict__ frozen_mask,
            const size_t frozen_size,
            const bool* __restrict__ deleted_mask,
            const size_t deleted_size,
            const bool* __restrict__ lidar_core_mask,
            const size_t lidar_core_size,
            const bool* __restrict__ bridge_candidate_mask,
            const size_t bridge_size,
            const bool* __restrict__ zone_b_supported_mask,
            const size_t zone_b_supported_size,
            const uint64_t* __restrict__ fine_table,
            const int32_t* __restrict__ fine_payload_idx,
            const float4* __restrict__ fine_surfel_pos,
            const float4* __restrict__ fine_surfel_nrm,
            const uint8_t* __restrict__ fine_solid,
            const uint64_t* __restrict__ fine_subvoxel_mask,
            const size_t fine_mask,
            const float inv_fine_voxel,
            const float fine_voxel_size,
            int32_t* __restrict__ violations,
            int32_t* __restrict__ surface_hits,
            int32_t* __restrict__ occluded,
            int32_t* __restrict__ open_views,
            int32_t* __restrict__ virt_violations,
            int32_t* __restrict__ lobe_violations,
            const size_t num_splats,
            const int32_t min_violations,
            const int32_t min_hidden_occ,
            const float max_logit_to_suppress,
            const bool carve_opaque,
            const bool carve_hidden_and_haze,
            const bool track_reason_counts,
            const float logit_penalty,
            int32_t* __restrict__ out_count) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_splats)
                return;
            const int32_t v = violations[i];
            const int32_t s = surface_hits[i];
            const int32_t occ = (occluded != nullptr) ? occluded[i] : 0;
            const int32_t open = (open_views != nullptr) ? open_views[i] : 0;
            const int32_t vv = (virt_violations != nullptr) ? virt_violations[i] : 0;
            const int32_t lv = (lobe_violations != nullptr) ? lobe_violations[i] : 0;
            violations[i] = 0;
            surface_hits[i] = 0;
            if (occluded != nullptr)
                occluded[i] = 0;
            if (open_views != nullptr)
                open_views[i] = 0;
            if (virt_violations != nullptr)
                virt_violations[i] = 0;
            if (lobe_violations != nullptr)
                lobe_violations[i] = 0;

            if (frozen_mask != nullptr && i < frozen_size && frozen_mask[i])
                return;
            if (deleted_mask != nullptr && i < deleted_size && deleted_mask[i])
                return;

            const float raw_op = raw_opacities[i];
            if (!isfinite(raw_op) || raw_op <= -9.5f)
                return;

            constexpr float kOpaqueLogitThreshold = 1.734601f; // logit(0.85)
            // reason: 1=real_carve, 2=hidden_kill, 3=virt_kill, 4=virt_soft, 5=zone_b_haze
            int reason = 0;
            bool hard_kill = false;
            bool soft_suppress = false;

            const bool is_bridge =
                (bridge_candidate_mask != nullptr && i < bridge_size && bridge_candidate_mask[i]);
            if (is_bridge && (v >= 2 || (occ >= 4 && open == 0))) {
                hard_kill = true;
                reason = (v >= 2) ? 1 : 2;
            }
            if (!hard_kill && v >= min_violations) {
                hard_kill =
                    (!carve_opaque)
                        ? (raw_op < max_logit_to_suppress && s * 4 <= v)
                        : (raw_op >= kOpaqueLogitThreshold
                               ? (v >= max(min_violations + 1, 4) && s * 5 <= v)
                               : (s * 4 <= v));
                if (hard_kill) {
                    reason = 1;
                }
            }
            if (!hard_kill && carve_hidden_and_haze) {
                const bool outside_lidar_core =
                    (lidar_core_mask == nullptr || i >= lidar_core_size || !lidar_core_mask[i]);
                const bool is_zone_b_supported =
                    (zone_b_supported_mask != nullptr && i < zone_b_supported_size && zone_b_supported_mask[i]);
                // Hidden deeply behind LiDAR (>= 30cm / 8%) outside LiDAR core in >= min_hidden_occ
                // views, never seen through an open ray, never on a surface. Exempt visually-supported
                // Zone-B splats because distant buildings/cars are routinely occluded by near walls.
                if (outside_lidar_core && !is_zone_b_supported && occ >= min_hidden_occ && open == 0 && s == 0) {
                    hard_kill = true;
                    reason = 2;
                } else if (vv >= 2 && v >= 2 && s == 0) {
                    hard_kill = true;
                    reason = 3;
                } else if (vv >= 4 && s == 0 && raw_op > -4.0f) {
                    soft_suppress = true;
                    reason = 4;
                } else if (outside_lidar_core && s == 0 && raw_op < -0.200671f &&
                           (is_zone_b_supported ? (v >= min_violations)
                                                : (v >= min_violations || (occ >= min_hidden_occ && open == 0)))) {
                    // F2: Mid-air translucent puff kill outside LiDAR core (op < 0.45):
                    // kill on real free-space violations (v >= 2) or purely hidden behind-wall puffs
                    // (occ >= min_hidden_occ && open == 0), without murdering distant street-end buildings/vans
                    // seen through open street rays (open >= 1) that happen to be occluded from side alleys.
                    // Never execute blind opacity-only Zone-B kills without geometric evidence: MRNF's
                    // blend-peak ghost prune recycles genuinely dead splats without wiping nascent far structure.
                    hard_kill = true;
                    reason = 5;
                }
            }

            if (hard_kill) {
                raw_opacities[i] = fmaxf(raw_op - logit_penalty, -10.0f);
                atomicAdd(&out_count[0], 1);
                if (track_reason_counts && reason > 0) {
                    atomicAdd(&out_count[reason], 1);
                }
                return;
            }
            if (soft_suppress) {
                raw_opacities[i] = fmaxf(raw_op - 4.0f, -10.0f);
                atomicAdd(&out_count[0], 1);
                if (track_reason_counts && reason > 0) {
                    atomicAdd(&out_count[reason], 1);
                }
                return;
            }

            // Surviving oversized splat (> 4.5cm) with overhanging major-axis lobe into free space:
            // use 4-step bisection edge-preserving trim against the Solid Field (2*sigma_new >= e)
            // down to a 3.0cm floor so sill/cornice edges never shred into pinholes.
            if (lv >= max(min_violations + 1, 4) && scaling_raw != nullptr) {
                const float ls0 = scaling_raw[i * 3 + 0];
                const float ls1 = scaling_raw[i * 3 + 1];
                const float ls2 = scaling_raw[i * 3 + 2];
                int max_ax = 0;
                float max_ls = ls0;
                if (ls1 > max_ls) {
                    max_ax = 1;
                    max_ls = ls1;
                }
                if (ls2 > max_ls) {
                    max_ax = 2;
                    max_ls = ls2;
                }
                if (isfinite(max_ls) && max_ls > -3.506558f) { // log(0.030)
                    float new_ls = fmaxf(max_ls - 0.2876821f, -3.506558f);
                    if (fine_solid != nullptr && means != nullptr && rotations_raw != nullptr &&
                        fine_table != nullptr && fine_mask > 0) {
                        const float qw = rotations_raw[i * 4 + 0];
                        const float qx = rotations_raw[i * 4 + 1];
                        const float qy = rotations_raw[i * 4 + 2];
                        const float qz = rotations_raw[i * 4 + 3];
                        const float qn2 = qw * qw + qx * qx + qy * qy + qz * qz;
                        if (isfinite(qn2) && qn2 > 1e-12f) {
                            const float inv_q = rsqrtf(qn2);
                            const float nw = qw * inv_q;
                            const float nx = qx * inv_q;
                            const float ny = qy * inv_q;
                            const float nz = qz * inv_q;
                            float ax = 0.0f, ay = 0.0f, az = 0.0f;
                            if (max_ax == 0) {
                                ax = 1.0f - 2.0f * (ny * ny + nz * nz);
                                ay = 2.0f * (nx * ny + nw * nz);
                                az = 2.0f * (nx * nz - nw * ny);
                            } else if (max_ax == 1) {
                                ax = 2.0f * (nx * ny - nw * nz);
                                ay = 1.0f - 2.0f * (nx * nx + nz * nz);
                                az = 2.0f * (ny * nz + nw * nx);
                            } else {
                                ax = 2.0f * (nx * nz + nw * ny);
                                ay = 2.0f * (ny * nz - nw * nx);
                                az = 1.0f - 2.0f * (nx * nx + ny * ny);
                            }
                            const float px_w = means[i * 3 + 0];
                            const float py_w = means[i * 3 + 1];
                            const float pz_w = means[i * 3 + 2];
                            const float s_old = expf(fminf(max_ls, 3.0f));
                            const float solid_tol = fmaxf(0.03f, 0.60f * fine_voxel_size);
                            auto both_tips_supported = [&](const float e) -> bool {
                                for (int sgn = -1; sgn <= 1; sgn += 2) {
                                    const float lx = px_w + static_cast<float>(sgn) * e * ax;
                                    const float ly = py_w + static_cast<float>(sgn) * e * ay;
                                    const float lz = pz_w + static_cast<float>(sgn) * e * az;
                                    bool ok = (fine_subvoxel_mask != nullptr && fine_payload_idx != nullptr &&
                                               has_raw_subvoxel_own(fine_table, fine_payload_idx, fine_subvoxel_mask,
                                                                    fine_mask, inv_fine_voxel, lx, ly, lz));
                                    if (!ok) {
                                        const SolidPhiResult pr = eval_solid_phi(
                                            fine_table, fine_payload_idx, fine_surfel_pos, fine_surfel_nrm,
                                            fine_solid, fine_mask, inv_fine_voxel, fine_voxel_size, lx, ly, lz);
                                        ok = pr.on_corner || pr.within(solid_tol);
                                    }
                                    if (!ok)
                                        return false;
                                }
                                return true;
                            };
                            float lo = 0.06f;
                            float hi = 2.0f * s_old;
                            if (hi > lo) {
                                for (int step = 0; step < 4; ++step) {
                                    const float mid = 0.5f * (lo + hi);
                                    if (both_tips_supported(mid)) {
                                        lo = mid;
                                    } else {
                                        hi = mid;
                                    }
                                }
                            }
                            const float s_new = fminf(s_old, fmaxf(0.5f * lo, 0.03f));
                            new_ls = logf(s_new);
                        }
                    }
                    if (new_ls < max_ls - 1e-4f) {
                        scaling_raw[i * 3 + max_ax] = new_ls;
                        if (track_reason_counts) {
                            atomicAdd(&out_count[6], 1);
                        }
                    }
                }
            }
        }

    } // namespace

    void LidarPriorProjector::reset_freespace_counters(cudaStream_t stream) {
        stream = stream ? stream : core::getCurrentCUDAStream();
        auto zero_buf = [&](core::Tensor& t) {
            if (t.is_valid() && t.numel() > 0) {
                LFS_CUDA_CHECK(cudaMemsetAsync(t.ptr<int32_t>(), 0, t.numel() * sizeof(int32_t), stream));
            }
        };
        zero_buf(fs_violations_);
        zero_buf(fs_surface_hit_);
        zero_buf(fs_occluded_);
        zero_buf(fs_open_);
        zero_buf(fs_virt_violations_);
        zero_buf(fs_lobe_violations_);
    }

    size_t LidarPriorProjector::sweep_freespace_floaters(std::span<const std::shared_ptr<core::Camera>> cameras,
                                                         const core::Tensor& means,
                                                         core::Tensor& raw_opacities,
                                                         const core::Tensor& frozen_mask,
                                                         const core::Tensor& deleted_mask,
                                                         const int max_views,
                                                         const int max_sweep_dim,
                                                         const int min_violations,
                                                         const float logit_penalty,
                                                         cudaStream_t stream,
                                                         core::Tensor* scaling_raw,
                                                         const core::Tensor* rotations_raw,
                                                         const std::array<float, 3> up_axis,
                                                         const bool enable_virtual_raised,
                                                         const bool carve_opaque,
                                                         const float max_logit_to_suppress) {
        if (count_ == 0 || cameras.empty() || !means.is_valid() || !raw_opacities.is_valid() ||
            means.shape()[0] == 0 || max_views <= 0 || max_sweep_dim < 32) {
            return 0;
        }
        stream = stream ? stream : core::getCurrentCUDAStream();
        const size_t num_splats = means.shape()[0];
        ensure_freespace_buffers(num_splats, stream);
        reset_freespace_counters(stream);

        const int blocks = static_cast<int>((num_splats + kThreads - 1) / kThreads);
        const bool* frozen_ptr = (frozen_mask.is_valid() && frozen_mask.numel() > 0) ? frozen_mask.ptr<bool>() : nullptr;
        const size_t frozen_n = frozen_ptr ? frozen_mask.numel() : 0;
        const bool* deleted_ptr = (deleted_mask.is_valid() && deleted_mask.numel() > 0) ? deleted_mask.ptr<bool>() : nullptr;
        const size_t deleted_n = deleted_ptr ? deleted_mask.numel() : 0;
        float* scaling_ptr =
            (scaling_raw != nullptr && scaling_raw->is_valid() &&
             scaling_raw->shape()[0] == num_splats && scaling_raw->numel() == num_splats * 3)
                ? scaling_raw->ptr<float>()
                : nullptr;
        const float* rotations_ptr =
            (rotations_raw != nullptr && rotations_raw->is_valid() &&
             rotations_raw->shape()[0] == num_splats && rotations_raw->numel() == num_splats * 4)
                ? rotations_raw->ptr<float>()
                : nullptr;
        const uint64_t* fine_ptr =
            (fine_hash_mask_ > 0 && fine_voxel_keys_.is_valid())
                ? reinterpret_cast<const uint64_t*>(fine_voxel_keys_.data_ptr())
                : nullptr;
        const int32_t* fine_payload_ptr =
            (num_fine_surfels_ > 0 && fine_voxel_payload_idx_.is_valid())
                ? fine_voxel_payload_idx_.ptr<int32_t>()
                : nullptr;
        const float4* fine_pos_ptr =
            (num_fine_surfels_ > 0 && fine_surfel_pos_.is_valid())
                ? reinterpret_cast<const float4*>(fine_surfel_pos_.ptr<float>())
                : nullptr;
        const float4* fine_nrm_ptr =
            (num_fine_surfels_ > 0 && fine_surfel_nrm_.is_valid())
                ? reinterpret_cast<const float4*>(fine_surfel_nrm_.ptr<float>())
                : nullptr;
        const uint8_t* fine_solid_ptr =
            (num_fine_surfels_ > 0 && fine_solid_.is_valid()) ? fine_solid_.ptr<uint8_t>() : nullptr;
        const float4* fine_line_ptr =
            (num_fine_surfels_ > 0 && fine_surfel_line_.is_valid())
                ? reinterpret_cast<const float4*>(fine_surfel_line_.ptr<float>())
                : nullptr;
        const uint64_t* fine_subvoxel_ptr =
            (num_fine_surfels_ > 0 && fine_subvoxel_mask_.is_valid())
                ? reinterpret_cast<const uint64_t*>(fine_subvoxel_mask_.data_ptr())
                : nullptr;
        const float inv_fine = (fine_voxel_size_ > 0.0f) ? (1.0f / fine_voxel_size_) : 0.0f;

        const size_t total_cams = cameras.size();
        const size_t n_select = std::min(total_cams, static_cast<size_t>(max_views));
        const double step = static_cast<double>(total_cams) / static_cast<double>(n_select);
        // F3: Golden-ratio phase rotation across consecutive sweeps so 15 sweeps cover ~3,600+
        // distinct views instead of repeating the exact same 240 views.
        const double phase =
            (n_select < total_cams)
                ? std::fmod(0.6180339887498949 * static_cast<double>(sweep_iter_count_++), 1.0)
                : 0.0;
        int swept_views = 0;
        for (size_t k = 0; k < n_select; ++k) {
            const size_t idx = std::min(
                total_cams - 1,
                static_cast<size_t>(std::floor((static_cast<double>(k) + phase) * step)));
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
            const bool use_solid_occ = has_solid_field();
            if (!project_depth_only(*cam, sw, sh, sweep_depth_, stream, 0, 0, 0.0f, 0.0f, nullptr, 0.50f,
                                    use_solid_occ ? &sweep_solid_depth_ : nullptr))
                continue;
            const ProjectorCameraParams cp = build_camera_params(
                *cam, sw, sh, 0, 0, config_, oriented_normals_);
            accumulate_freespace_kernel<false><<<blocks, kThreads, 0, stream>>>(
                means.ptr<float>(), raw_opacities.ptr<float>(),
                scaling_ptr, rotations_ptr,
                frozen_ptr, frozen_n, deleted_ptr, deleted_n, num_splats,
                cam->world_view_transform_ptr(), cp, sweep_depth_.ptr<float>(),
                use_solid_occ ? sweep_solid_depth_.ptr<float>() : nullptr, nullptr,
                fine_ptr, fine_payload_ptr, fine_pos_ptr, fine_nrm_ptr, fine_solid_ptr, fine_line_ptr,
                fine_subvoxel_ptr, fine_hash_mask_, inv_fine, fine_voxel_size_,
                /*virtual_view=*/false,
                fs_violations_.ptr<int32_t>(), fs_surface_hit_.ptr<int32_t>(),
                fs_occluded_.ptr<int32_t>(), fs_open_.ptr<int32_t>(),
                nullptr, fs_lobe_violations_.ptr<int32_t>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.sweep_accum");
            ++swept_views;
        }
        if (swept_views < min_violations) {
            reset_freespace_counters(stream);
            return 0;
        }

        // Virtual raised 360-deg equirectangular LiDAR poses (+1.5m and +3.0m along up_axis):
        // carves elevated novel-view smoke behind columns, arches, parapet sills, and bicycles
        // that coplanar eye-level walking cameras never see in front of a LiDAR wall.
        if (enable_virtual_raised && near_cam_count_ > 0 && near_cam_anchors_.is_valid() &&
            near_cam_anchors_host_.size() >= near_cam_count_ * 3 &&
            fine_ptr != nullptr && fine_payload_ptr != nullptr && fine_pos_ptr != nullptr) {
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
            constexpr int kVirtW = 512;
            constexpr int kVirtH = 256;
            constexpr size_t kMaxVirtAnchors = 20;
            ensure_sweep_buffers(kVirtW, kVirtH, stream);
            if (!sweep_depth_.is_valid() || sweep_depth_.ndim() != 2 ||
                sweep_depth_.shape()[0] != static_cast<size_t>(kVirtH) ||
                sweep_depth_.shape()[1] != static_cast<size_t>(kVirtW)) {
                sweep_depth_ = core::Tensor::empty({static_cast<size_t>(kVirtH), static_cast<size_t>(kVirtW)},
                                                   core::Device::CUDA, core::DataType::Float32);
            }
            sweep_depth_.set_stream(stream);
            if (!virt_w2c_dev_.is_valid() || virt_w2c_dev_.numel() != 12) {
                virt_w2c_dev_ = core::Tensor::empty({12}, core::Device::CUDA, core::DataType::Float32);
            }
            virt_w2c_dev_.set_stream(stream);

            ProjectorCameraParams vcp{};
            vcp.model = static_cast<int>(::CameraModelType::EQUIRECTANGULAR);
            vcp.width = kVirtW;
            vcp.height = kVirtH;
            vcp.f_eff = static_cast<float>(kVirtW) / 6.2831853f;
            vcp.min_depth = config_.min_depth;
            vcp.max_depth = config_.max_depth;
            vcp.min_view_cos = 0.05f;
            vcp.radius_mult = 0.65f;
            vcp.max_splat_px = 14;
            vcp.oriented_normals = false;
            vcp.use_radial_depth = true;

            auto* zbuf_ptr = reinterpret_cast<uint32_t*>(sweep_zbuf_u32_.ptr<int32_t>());

            core::Tensor clear_dev = core::Tensor::zeros({near_cam_count_}, core::Device::CUDA, core::DataType::UInt8);
            clear_dev.set_stream(stream);
            const int anc_blocks = static_cast<int>((near_cam_count_ + kThreads - 1) / kThreads);
            const size_t anc_stride = std::max<size_t>(1, (near_cam_count_ + kMaxVirtAnchors - 1) / kMaxVirtAnchors);

            constexpr float kLiftHeights[2] = {1.5f, 3.0f};
            for (const float lift_h : kLiftHeights) {
                check_virtual_pose_clearance_kernel<<<anc_blocks, kThreads, 0, stream>>>(
                    near_cam_anchors_.ptr<float>(), near_cam_count_,
                    ux, uy, uz, lift_h,
                    fine_ptr, fine_payload_ptr, fine_pos_ptr, fine_hash_mask_, inv_fine,
                    clear_dev.ptr<uint8_t>());
                LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.virt_clearance");
                LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto clear_cpu = clear_dev.cpu().contiguous();
                const uint8_t* clear_p = clear_cpu.ptr<uint8_t>();

                for (size_t k = 0; k < near_cam_count_; k += anc_stride) {
                    if (clear_p[k] == 0u)
                        continue;
                    const float cx = near_cam_anchors_host_[k * 3 + 0] + lift_h * ux;
                    const float cy = near_cam_anchors_host_[k * 3 + 1] + lift_h * uy;
                    const float cz = near_cam_anchors_host_[k * 3 + 2] + lift_h * uz;
                    const float w2c_h[12] = {
                        1.0f, 0.0f, 0.0f, -cx,
                        0.0f, 1.0f, 0.0f, -cy,
                        0.0f, 0.0f, 1.0f, -cz};
                    LFS_CUDA_CHECK(cudaMemcpyAsync(
                        virt_w2c_dev_.ptr<float>(), w2c_h, sizeof(w2c_h), cudaMemcpyHostToDevice, stream));

                    const uint8_t* point_solid_ptr =
                        (point_solid_.is_valid() && point_solid_.numel() == count_)
                            ? point_solid_.ptr<uint8_t>()
                            : nullptr;
                    launch_project_depth_zbuf(
                        positions_.ptr<float>(), normals_.ptr<float>(), radii_.ptr<float>(),
                        point_solid_ptr, count_, virt_w2c_dev_.ptr<float>(), vcp,
                        zbuf_ptr, sweep_depth_.ptr<float>(), stream);
                    accumulate_freespace_kernel<false><<<blocks, kThreads, 0, stream>>>(
                        means.ptr<float>(), raw_opacities.ptr<float>(),
                        nullptr, nullptr,
                        frozen_ptr, frozen_n, deleted_ptr, deleted_n, num_splats,
                        virt_w2c_dev_.ptr<float>(), vcp, sweep_depth_.ptr<float>(), nullptr, nullptr,
                        fine_ptr, fine_payload_ptr, fine_pos_ptr, fine_nrm_ptr, fine_solid_ptr, fine_line_ptr,
                        fine_subvoxel_ptr, fine_hash_mask_, inv_fine, fine_voxel_size_,
                        /*virtual_view=*/true,
                        fs_violations_.ptr<int32_t>(), fs_surface_hit_.ptr<int32_t>(),
                        nullptr, nullptr,
                        fs_virt_violations_.ptr<int32_t>(), nullptr);
                    LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.virt_sweep_accum");
                }
            }
        }

        LFS_CUDA_CHECK(cudaMemsetAsync(fs_count_dev_.ptr<int32_t>(), 0, 8 * sizeof(int32_t), stream));
        const bool* core_ptr =
            (lidar_core_mask_.is_valid() && lidar_core_mask_.numel() == num_splats)
                ? lidar_core_mask_.ptr<bool>()
                : nullptr;
        const size_t core_n = core_ptr ? lidar_core_mask_.numel() : 0;
        const bool* bridge_cand_ptr =
            (bridge_candidate_mask_.is_valid() && bridge_candidate_mask_.numel() == num_splats)
                ? bridge_candidate_mask_.ptr<bool>()
                : nullptr;
        const size_t bridge_cand_n = bridge_cand_ptr ? bridge_candidate_mask_.numel() : 0;
        const bool* zone_b_supp_ptr =
            (zone_b_supported_mask_.is_valid() && zone_b_supported_mask_.numel() == num_splats)
                ? zone_b_supported_mask_.ptr<bool>()
                : nullptr;
        const size_t zone_b_supp_n = zone_b_supp_ptr ? zone_b_supported_mask_.numel() : 0;
        const int32_t min_viol_clamped = static_cast<int32_t>(std::max(1, min_violations));
        const int32_t min_hidden_occ = min_viol_clamped;
        suppress_freespace_kernel<<<blocks, kThreads, 0, stream>>>(
            means.ptr<float>(),
            raw_opacities.ptr<float>(),
            scaling_ptr,
            rotations_ptr,
            frozen_ptr, frozen_n, deleted_ptr, deleted_n,
            core_ptr, core_n,
            bridge_cand_ptr, bridge_cand_n,
            zone_b_supp_ptr, zone_b_supp_n,
            fine_ptr, fine_payload_ptr, fine_pos_ptr, fine_nrm_ptr, fine_solid_ptr,
            fine_subvoxel_ptr, fine_hash_mask_, inv_fine, fine_voxel_size_,
            fs_violations_.ptr<int32_t>(), fs_surface_hit_.ptr<int32_t>(),
            fs_occluded_.ptr<int32_t>(), fs_open_.ptr<int32_t>(),
            fs_virt_violations_.ptr<int32_t>(), fs_lobe_violations_.ptr<int32_t>(),
            num_splats,
            min_viol_clamped,
            min_hidden_occ,
            /*max_logit_to_suppress=*/max_logit_to_suppress,
            /*carve_opaque=*/carve_opaque,
            /*carve_hidden_and_haze=*/enable_virtual_raised,
            /*track_reason_counts=*/true,
            logit_penalty,
            fs_count_dev_.ptr<int32_t>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.lidar_prior.sweep_suppress");

        int32_t counts_host[8] = {};
        LFS_CUDA_CHECK(cudaMemcpyAsync(counts_host, fs_count_dev_.ptr<int32_t>(), 8 * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (counts_host[0] > 0 || counts_host[6] > 0) {
            LOG_INFO("LiDAR free-space sweep breakdown: total=%d, real_carve=%d, hidden=%d, virt_kill=%d, virt_soft=%d, zone_b_haze=%d, lobe_halved=%d",
                     counts_host[0], counts_host[1], counts_host[2], counts_host[3],
                     counts_host[4], counts_host[5], counts_host[6]);
        }
        // Release infrequent per-splat sweep counters and sweep scratch between sweeps.
        fs_violations_ = {};
        fs_surface_hit_ = {};
        fs_occluded_ = {};
        fs_open_ = {};
        fs_virt_violations_ = {};
        fs_lobe_violations_ = {};
        release_sweep_buffers();
        return static_cast<size_t>(std::max<int32_t>(0, counts_host[0]));
    }

} // namespace lfs::training
