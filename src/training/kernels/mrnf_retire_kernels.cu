/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "lfs/training/signed_evidence.cuh"
#include "mrnf_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::mrnf_strategy {

    // Opacity floor for reach-based retirement and keep-covered protection: splats at or above this
    // opacity are treated as solid surfaces (ranked by pure reach, and eligible for keep-covered
    // when large and occluded); fainter splats rank by peak / floor and are never spared by
    // keep-covered so front-floating haze and large translucent veils cannot persist.
    constexpr float MRNF_RETIRE_REACH_OPACITY_FLOOR = 0.35f;

    // A row's reach: clamp(peak / max(sigmoid(raw opacity), 1e-6), 0, 1).
    __device__ __forceinline__ float row_reach(const float peak, const float raw_opacity) {
        const float opacity = fmaxf(1.0f / (1.0f + expf(-raw_opacity)), 1e-6f);
        // Explicit at and above the opacity: the fast-math division need not give exactly 1 there.
        return peak >= opacity ? 1.0f : fminf(fmaxf(peak / opacity, 0.0f), 1.0f);
    }

    __device__ __forceinline__ bool is_strong_multiview_conflicted(const signed_evidence::Summary& ev) {
        return signed_evidence::is_multiview_conflicted(ev) &&
               ev.distinct_observers >= 4 &&
               ev.neg_observers >= 3 &&
               ev.n_eff >= 5.0f;
    }

    // Evaluates the conservative retirement-only keep-covered override for a row currently shielded
    // by keep-covered. Requires: sufficient observations, visually inactive (peak < dead_peak and
    // reach < max_reach), oversized (>= giant_log_size_floor), quiet in the current refine window
    // (window_error == 0), no persistent high need, valid observed ray-depth anchor, and either
    // reliable local burial or verified grid-clipped 2D DDA observer-ray terrain crossing.
    // Returns 0 (keep protected), 1 (local burial override), or 2 (observer-ray crossing override).
    __device__ __forceinline__ uint8_t classify_conservative_burial_dev(
        const SubsurfaceEvidenceArgs& subsurf,
        const float peak_val,
        const float renders_val,
        const float raw_opacity,
        const float grace,
        const float dead_peak,
        const size_t idx) {
        if (subsurf.env.grid == nullptr || subsurf.means == nullptr || subsurf.log_scales == nullptr ||
            (!subsurf.enable_local && !subsurf.enable_ray_crossing)) {
            return 0u;
        }
        const float proj = subsurf.rendered_count != nullptr ? subsurf.rendered_count[idx] : renders_val;
        const bool sufficient_evidence = (renders_val >= grace) && (proj >= subsurf.min_proj);
        if (!sufficient_evidence)
            return 0u;
        const float largest = fmaxf(
            fmaxf(subsurf.log_scales[idx * 3u + 0u], subsurf.log_scales[idx * 3u + 1u]),
            subsurf.log_scales[idx * 3u + 2u]);
        if (!(largest >= subsurf.giant_log_size_floor))
            return 0u;
        if (subsurf.opp_error != nullptr && subsurf.view_count != nullptr &&
            subsurf.opp_error[idx] > subsurf.view_count[idx]) {
            return 0u;
        }

        const float reach_val = row_reach(peak_val, raw_opacity);
        const bool visually_inactive =
            (subsurf.max_reach <= 0.03f)
                ? ((peak_val < dead_peak) && (reach_val < subsurf.max_reach))
                : (reach_val < subsurf.max_reach);
        const bool current_window_quiet =
            (subsurf.max_win_err_per_view < 0.0f) ||
            ((subsurf.window_error != nullptr) &&
             isfinite(subsurf.window_error[idx]) &&
             ((subsurf.max_win_err_per_view == 0.0f)
                  ? (subsurf.window_error[idx] == 0.0f)
                  : (subsurf.window_error[idx] <= subsurf.max_win_err_per_view * fmaxf(1.0f, proj))));

        // Fast production path (no diagnostics): reject active/noisy rows before reading means/grid
        // unless deep-burial win_err bypass is active (which depends on depth below h_cut).
        const bool can_bypass_win_err = (subsurf.deep_local_min_depth > 0.0f) || subsurf.ray_bypass_win_err;
        if (subsurf.diag_counts == nullptr) {
            if (!visually_inactive || (!current_window_quiet && !can_bypass_win_err))
                return 0u;
        }

        bool valid_observer = false;
        float ax = 0.0f, ay = 0.0f, az = 0.0f;
        if (subsurf.ray_depth_state != nullptr) {
            const float* row = subsurf.ray_depth_state + idx * 6u;
            if (row[5] >= 0.0f && isfinite(row[0]) && isfinite(row[1]) && isfinite(row[2])) {
                ax = row[0];
                ay = row[1];
                az = row[2];
                valid_observer = true;
            }
        }
        if (!valid_observer) {
            if (subsurf.diag_counts != nullptr && visually_inactive && (current_window_quiet || can_bypass_win_err))
                atomicAdd(&subsurf.diag_counts[2], 1u);
            return 0u;
        }

        const float mx = subsurf.means[idx * 3u + 0u];
        const float my = subsurf.means[idx * 3u + 1u];
        const float mz = subsurf.means[idx * 3u + 2u];
        if (!isfinite(mx) || !isfinite(my) || !isfinite(mz))
            return 0u;

        const SupportEnvelopeParams& env = subsurf.env;
        const float u_a = ax * env.e1_x + ay * env.e1_y + az * env.e1_z;
        const float v_a = ax * env.e2_x + ay * env.e2_y + az * env.e2_z;
        const float h_a = ax * env.n_x + ay * env.n_y + az * env.n_z;
        const float u_m = mx * env.e1_x + my * env.e1_y + mz * env.e1_z;
        const float v_m = mx * env.e2_x + my * env.e2_y + mz * env.e2_z;
        const float h_m = mx * env.n_x + my * env.n_y + mz * env.n_z;

        const bool reliable_local_burial =
            subsurf.enable_local && eval_local_burial_dev(env, u_m, v_m, h_m, h_a, subsurf.min_depth);
        const bool deep_local_burial =
            reliable_local_burial && subsurf.deep_local_min_depth > 0.0f &&
            eval_local_burial_dev(env, u_m, v_m, h_m, h_a, subsurf.deep_local_min_depth);
        const float ray_depth = subsurf.ray_min_depth > 0.0f ? subsurf.ray_min_depth : subsurf.min_depth;
        const bool verified_ray_crossing =
            !reliable_local_burial && subsurf.enable_ray_crossing &&
            eval_observer_ray_crossing_dda_dev(
                env, u_a, v_a, h_a, u_m, v_m, h_m, ray_depth, subsurf.ray_min_plunge_tan);

        if (!reliable_local_burial && !verified_ray_crossing)
            return 0u;

        if (!visually_inactive) {
            if (subsurf.diag_counts != nullptr)
                atomicAdd(&subsurf.diag_counts[3], 1u);
            return 0u;
        }
        const bool bypass_win_err =
            deep_local_burial || (verified_ray_crossing && subsurf.ray_bypass_win_err);
        if (!current_window_quiet && !bypass_win_err) {
            if (subsurf.diag_counts != nullptr)
                atomicAdd(&subsurf.diag_counts[4], 1u);
            return 0u;
        }

        const uint8_t cat = reliable_local_burial ? 1u : 2u;
        if (subsurf.diag_counts != nullptr)
            atomicAdd(&subsurf.diag_counts[cat == 1u ? 0 : 1], 1u);
        return cat;
    }

    __global__ void blend_peak_update_kernel(float* __restrict__ step_peak, float* __restrict__ peak,
                                             float* __restrict__ renders, const float peak_decay, const size_t N) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        const float step = step_peak[idx];
        step_peak[idx] = 0.0f;
        if (step > 0.0f)
            renders[idx] += 1.0f;
        peak[idx] = fmaxf(peak[idx] * peak_decay, step);
    }
    void launch_blend_peak_update(float* step_peak, float* peak, float* renders, const float peak_decay,
                                  const size_t N, void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        blend_peak_update_kernel<<<blocks, threads, 0, s>>>(step_peak, peak, renders, peak_decay, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.blend_peak_update");
    }
    __global__ void mrnf_covered_factor_kernel(
        const float* __restrict__ peak,
        const float* __restrict__ renders,
        const float* __restrict__ raw_opacities,
        const float* __restrict__ log_scales,
        float grace,
        float keep_reach,
        float log_size_floor,
        size_t N,
        float* __restrict__ factor,
        const float* __restrict__ means,
        const CameraClearanceParams camera_clearance,
        const float* __restrict__ signed_evidence,
        const float* __restrict__ rotations,
        const SupportEnvelopeParams support_envelope,
        const OccludedCloudFilterParams cloud_filter) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        // Within the grace: unknown, treated as visible.
        const float op = 1.0f / (1.0f + expf(-raw_opacities[idx]));
        const float r = renders[idx] >= grace ? row_reach(peak[idx], raw_opacities[idx]) : 1.0f;
        const float largest = fmaxf(fmaxf(log_scales[idx * 3 + 0], log_scales[idx * 3 + 1]), log_scales[idx * 3 + 2]);
        bool keep = (op >= MRNF_RETIRE_REACH_OPACITY_FLOOR && r < keep_reach && largest >= log_size_floor);
        if (keep) {
            bool revoke = false;
            signed_evidence::Summary ev{};
            if (signed_evidence != nullptr) {
                ev = signed_evidence::evaluate(
                    signed_evidence + idx * static_cast<size_t>(signed_evidence::kStateStride));
                if (signed_evidence::is_multiview_carved(ev) || is_strong_multiview_conflicted(ev))
                    revoke = true;
            }
            if (!revoke && camera_clearance.spheres != nullptr && camera_clearance.num_spheres > 0 && means != nullptr) {
                const float pen = eval_camera_clearance_penetration(
                    camera_clearance, means[idx * 3u + 0u], means[idx * 3u + 1u], means[idx * 3u + 2u],
                    log_scales + 3 * idx, rotations ? rotations + 4 * idx : nullptr);
                if (pen > 0.0f && ((rotations && pen > 0.15f) || !signed_evidence::has_strong_positive_consensus(ev)))
                    revoke = true;
            }
            if (revoke)
                keep = false;
        }
        // Keep covered_factor() decay shelter untouched for buried/cloud rows (matching
        // covered_factor unit contracts); mrnf_decay_kernel overrides r = 1.0f directly for
        // buried_below_support and oversized_occluded_cloud.
        (void)support_envelope;
        (void)cloud_filter;
        factor[idx] = keep ? r : 1.0f;
    }
    void launch_mrnf_covered_factor(
        const float* peak,
        const float* renders,
        const float* raw_opacities,
        const float* log_scales,
        float grace,
        float keep_reach,
        float log_size_floor,
        size_t N,
        float* factor,
        void* stream,
        const float* means,
        const CameraClearanceParams* camera_clearance,
        const float* signed_evidence,
        const float* rotations,
        const SupportEnvelopeParams* support_envelope,
        const OccludedCloudFilterParams* cloud_filter) {

        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        const CameraClearanceParams clearance_arg =
            camera_clearance ? *camera_clearance : CameraClearanceParams{};
        const SupportEnvelopeParams envelope_arg =
            support_envelope ? *support_envelope : SupportEnvelopeParams{};
        const OccludedCloudFilterParams cloud_arg =
            cloud_filter ? *cloud_filter : OccludedCloudFilterParams{};
        mrnf_covered_factor_kernel<<<blocks, threads, 0, s>>>(
            peak, renders, raw_opacities, log_scales, grace, keep_reach, log_size_floor, N, factor,
            means, clearance_arg, signed_evidence, rotations, envelope_arg, cloud_arg);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.covered_factor");
    }

    __global__ void mrnf_retire_key_kernel(const float* __restrict__ peak, const float* __restrict__ raw_opacities,
                                           const float dead_peak, const size_t N, float* __restrict__ key) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        const float p = peak[idx];
        // Dead rows land in [-1, -1 + dead_peak), below every live key in [0, 1].
        if (p < dead_peak) {
            key[idx] = p - 1.0f;
            return;
        }
        const float denom = fmaxf(1.0f / (1.0f + expf(-raw_opacities[idx])), MRNF_RETIRE_REACH_OPACITY_FLOOR);
        key[idx] = p >= denom ? 1.0f : fminf(fmaxf(p / denom, 0.0f), 1.0f);
    }
    void launch_mrnf_retire_key(const float* peak, const float* raw_opacities, const float dead_peak, const size_t N,
                                float* key, void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        mrnf_retire_key_kernel<<<blocks, threads, 0, s>>>(peak, raw_opacities, dead_peak, N, key);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.retire_key");
    }

    __global__ void mrnf_retire_candidates_and_key_kernel(
        const float* __restrict__ peak,
        const float* __restrict__ renders,
        const float* __restrict__ raw_opacities,
        const bool* __restrict__ prune_mask,
        const bool* __restrict__ free_mask,
        const bool* __restrict__ frozen_mask,
        const size_t frozen_mask_size,
        const float* __restrict__ covered_factor,
        const float grace,
        const float keep_reach,
        const float dead_peak,
        const size_t N,
        bool* __restrict__ eligible_out,
        float* __restrict__ key_out,
        const SubsurfaceEvidenceArgs subsurf) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        if (subsurf.category_out != nullptr)
            subsurf.category_out[idx] = 0u;
        const bool blocked =
            (prune_mask != nullptr && prune_mask[idx]) ||
            (free_mask != nullptr && free_mask[idx]) ||
            (frozen_mask != nullptr && idx < frozen_mask_size && frozen_mask[idx]);
        if (blocked) {
            eligible_out[idx] = false;
            key_out[idx] = 1.0f;
            return;
        }
        const float p = peak[idx];
        const float ren = renders[idx];
        const float raw_op = raw_opacities[idx];
        bool kept = (covered_factor != nullptr && covered_factor[idx] < keep_reach);
        float clearance_pen = 0.0f;
        signed_evidence::Summary ev{};
        bool have_ev = false;
        if (subsurf.camera_clearance.spheres != nullptr && subsurf.camera_clearance.num_spheres > 0 &&
            subsurf.means != nullptr) {
            clearance_pen = eval_camera_clearance_penetration(
                subsurf.camera_clearance,
                subsurf.means[idx * 3u + 0u], subsurf.means[idx * 3u + 1u], subsurf.means[idx * 3u + 2u],
                subsurf.log_scales ? subsurf.log_scales + 3 * idx : nullptr,
                subsurf.rotations ? subsurf.rotations + 4 * idx : nullptr);
        }
        if (subsurf.signed_evidence != nullptr && (kept || clearance_pen > 0.0f)) {
            ev = signed_evidence::evaluate(
                subsurf.signed_evidence + idx * static_cast<size_t>(signed_evidence::kStateStride));
            have_ev = true;
        }
        const bool clearance_retire =
            clearance_pen > 0.15f && ren >= grace &&
            (subsurf.rotations || !(have_ev && signed_evidence::has_strong_positive_consensus(ev)));
        if (clearance_retire) {
            kept = false;
        } else if (kept && have_ev &&
                   (signed_evidence::is_multiview_carved(ev) || is_strong_multiview_conflicted(ev))) {
            kept = false;
        }
        uint8_t burial_cat = 0u;
        if ((kept || !subsurf.kept_only) && subsurf.env.grid != nullptr) {
            burial_cat = classify_conservative_burial_dev(subsurf, p, ren, raw_op, grace, dead_peak, idx);
            if (burial_cat != 0u) {
                kept = false;
                if (subsurf.category_out != nullptr)
                    subsurf.category_out[idx] = burial_cat;
            }
        }
        bool cloud_retire = false;
        const bool cloud_win_err_quiet =
            subsurf.window_error != nullptr && isfinite(subsurf.window_error[idx]) &&
            subsurf.window_error[idx] <= 1e-6f;
        if (cloud_win_err_quiet && subsurf.cloud_filter.min_focal_px > 0.0f &&
            subsurf.means != nullptr && subsurf.log_scales != nullptr) {
            if (!have_ev && subsurf.signed_evidence != nullptr) {
                ev = signed_evidence::evaluate(
                    subsurf.signed_evidence + idx * static_cast<size_t>(signed_evidence::kStateStride));
                have_ev = true;
            }
            const bool coherent_positive_support =
                have_ev && (signed_evidence::has_strong_positive_consensus(ev) ||
                            (ev.pos_observers >= 2 && ev.n_eff >= 1.5f &&
                             ev.signed_ratio > 0.55f && ev.coherence > 0.40f));
            cloud_retire = is_oversized_occluded_cloud(
                idx, subsurf.cloud_filter, subsurf.means, subsurf.log_scales, raw_opacities,
                subsurf.giant_log_size_floor, coherent_positive_support);
            if (cloud_retire) {
                kept = false;
            }
        }
        eligible_out[idx] = ((ren >= grace) || cloud_retire) && !kept;
        // Dead rows ALWAYS rank first in [-1.00, -1.00 + dead_peak), never displaced.
        if (p < dead_peak) {
            key_out[idx] = p - 1.0f;
            return;
        }
        // SERV-inspired free-space contradiction band [-0.90, -0.60]: strictly behind dead rows,
        // strictly ahead of subsurface burial [-0.50, -0.01] and normal reach [0, 1].
        if (clearance_retire) {
            key_out[idx] = -0.90f + 0.30f * fmaxf(0.0f, 1.0f - clearance_pen);
            return;
        }
        const float denom = fmaxf(1.0f / (1.0f + expf(-raw_op)), MRNF_RETIRE_REACH_OPACITY_FLOOR);
        const float reach_key = p >= denom ? 1.0f : fminf(fmaxf(p / denom, 0.0f), 1.0f);
        // Optional post-dead band [-0.50, -0.01]: strictly behind all dead rows, ordered by lowest reach.
        if ((burial_cat != 0u && subsurf.post_dead_priority) || cloud_retire) {
            key_out[idx] = -0.50f + 0.49f * reach_key;
            return;
        }
        key_out[idx] = reach_key;
    }

    void launch_mrnf_retire_candidates_and_key(
        const float* peak,
        const float* renders,
        const float* raw_opacities,
        const bool* prune_mask,
        const bool* free_mask,
        const bool* frozen_mask,
        const size_t frozen_mask_size,
        const float* covered_factor,
        const float grace,
        const float keep_reach,
        const float dead_peak,
        const size_t N,
        bool* eligible_out,
        float* key_out,
        void* stream,
        const SubsurfaceEvidenceArgs* subsurf) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        const SubsurfaceEvidenceArgs sub = subsurf ? *subsurf : SubsurfaceEvidenceArgs{};
        mrnf_retire_candidates_and_key_kernel<<<blocks, threads, 0, s>>>(
            peak, renders, raw_opacities, prune_mask, free_mask, frozen_mask, frozen_mask_size,
            covered_factor, grace, keep_reach, dead_peak, N, eligible_out, key_out, sub);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.retire_candidates_and_key");
    }

    namespace {
        constexpr float kCellGuardMinOpacity = 0.15f;
        constexpr float kCellGuardPi = 3.14159265358979323846f;
        constexpr uint32_t kCellGuardMaxProbes = 128u;

        __device__ __forceinline__ uint64_t pack_cell_key(const float x, const float y, const float z,
                                                          const float inv_h) {
            constexpr int32_t kBias = 1 << 20; // +/- 1,048,575 cells (~83 km at 8 cm)
            constexpr int32_t kMaxCoord = (1 << 20) - 1;
            const auto quant = [&](const float v) -> uint64_t {
                const float clamped =
                    fminf(fmaxf(floorf(v * inv_h), -static_cast<float>(kMaxCoord)), static_cast<float>(kMaxCoord));
                const int32_t q = static_cast<int32_t>(clamped);
                return static_cast<uint64_t>(q + kBias) & ((1ULL << 21) - 1ULL);
            };
            return (1ULL << 63) | (quant(x) << 42) | (quant(y) << 21) | quant(z);
        }

        __device__ __forceinline__ uint64_t hash_cell_key(uint64_t x) {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            x ^= x >> 31;
            return x;
        }

        __device__ __forceinline__ unsigned long long surfel_effective_area_mm2(
            const float* __restrict__ log_scales, const size_t row, const float op) {
            const float ls0 = fminf(fmaxf(log_scales[row * 3u + 0u], -12.0f), 3.0f);
            const float ls1 = fminf(fmaxf(log_scales[row * 3u + 1u], -12.0f), 3.0f);
            const float ls2 = fminf(fmaxf(log_scales[row * 3u + 2u], -12.0f), 3.0f);
            const float s_min = fminf(ls0, fminf(ls1, ls2));
            // Product of the two largest scales: exp(ls0 + ls1 + ls2 - s_min).
            const float area_m2 = kCellGuardPi * expf(ls0 + ls1 + ls2 - s_min) * fminf(1.0f, op * 2.0f);
            const float mm2 = fminf(fmaxf(area_m2 * 1.0e6f, 1.0f), 1.0e8f);
            return static_cast<unsigned long long>(mm2);
        }

        // Pass 0: insert ONLY candidate cells into the hash table (table sized from n_cand,
        // saving 150-300 MB transient VRAM and removing all CAS contention from the N-row pass).
        __global__ void insert_candidate_cells_kernel(
            const float* __restrict__ means,
            const float* __restrict__ raw_opacities,
            const bool* __restrict__ raw_support,
            const size_t N,
            const int64_t* __restrict__ cand_rows,
            const size_t n_cand,
            const float inv_h,
            unsigned long long* __restrict__ keys,
            const uint32_t table_mask) {
            const size_t k = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
            if (k >= n_cand)
                return;
            const int64_t row_i64 = cand_rows[k];
            if (row_i64 < 0 || static_cast<size_t>(row_i64) >= N)
                return;
            const size_t row = static_cast<size_t>(row_i64);
            if (!raw_support[row])
                return;
            const float op = 1.0f / (1.0f + expf(-raw_opacities[row]));
            if (!(op >= kCellGuardMinOpacity))
                return;
            const float x = means[row * 3u + 0u];
            const float y = means[row * 3u + 1u];
            const float z = means[row * 3u + 2u];
            if (!isfinite(x) || !isfinite(y) || !isfinite(z))
                return;

            const unsigned long long key = static_cast<unsigned long long>(pack_cell_key(x, y, z, inv_h));
            uint32_t slot = static_cast<uint32_t>(hash_cell_key(key)) & table_mask;
            for (uint32_t p = 0; p < kCellGuardMaxProbes; ++p) {
                const unsigned long long cur = keys[slot];
                if (cur == key)
                    return;
                if (cur == 0ULL) {
                    const unsigned long long prev = atomicCAS(&keys[slot], 0ULL, key);
                    if (prev == 0ULL || prev == key)
                        return;
                }
                slot = (slot + 1u) & table_mask;
            }
        }

        // Pass 1: read-only probe against candidate-only keys; non-candidate cells exit
        // immediately on keys[slot] == 0 with zero atomics and zero writes.
        __global__ void accumulate_cell_coverage_kernel(
            const float* __restrict__ means,
            const float* __restrict__ log_scales,
            const float* __restrict__ raw_opacities,
            const bool* __restrict__ raw_support,
            const bool* __restrict__ free_mask,
            const bool* __restrict__ already_pruned,
            const size_t N,
            const float inv_h,
            const unsigned long long* __restrict__ keys,
            int* __restrict__ counts,
            unsigned long long* __restrict__ areas_mm2,
            const uint32_t table_mask) {
            const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
            if (idx >= N)
                return;
            if (!raw_support[idx])
                return;
            if (free_mask != nullptr && free_mask[idx])
                return;
            if (already_pruned != nullptr && already_pruned[idx])
                return;
            const float op = 1.0f / (1.0f + expf(-raw_opacities[idx]));
            if (!(op >= kCellGuardMinOpacity))
                return;
            const float x = means[idx * 3u + 0u];
            const float y = means[idx * 3u + 1u];
            const float z = means[idx * 3u + 2u];
            if (!isfinite(x) || !isfinite(y) || !isfinite(z))
                return;

            const unsigned long long key = static_cast<unsigned long long>(pack_cell_key(x, y, z, inv_h));
            uint32_t slot = static_cast<uint32_t>(hash_cell_key(key)) & table_mask;
            for (uint32_t p = 0; p < kCellGuardMaxProbes; ++p) {
                const unsigned long long cur = keys[slot];
                if (cur == 0ULL)
                    return;
                if (cur == key) {
                    const unsigned long long area_mm2 = surfel_effective_area_mm2(log_scales, idx, op);
                    atomicAdd(&counts[slot], 1);
                    atomicAdd(&areas_mm2[slot], area_mm2);
                    return;
                }
                slot = (slot + 1u) & table_mask;
            }
        }

        __global__ void filter_victims_coverage_kernel(
            const float* __restrict__ means,
            const float* __restrict__ log_scales,
            const float* __restrict__ raw_opacities,
            const bool* __restrict__ raw_support,
            const size_t N,
            const int64_t* __restrict__ cand_rows,
            const size_t n_cand,
            const float inv_h,
            const unsigned long long* __restrict__ keys,
            int* __restrict__ counts,
            unsigned long long* __restrict__ areas_mm2,
            const uint32_t table_mask,
            const int min_cell_count,
            const unsigned long long min_cell_area_mm2,
            bool* __restrict__ accepted_mask) {
            const size_t k = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
            if (k >= n_cand)
                return;
            const int64_t row_i64 = cand_rows[k];
            if (row_i64 < 0 || static_cast<size_t>(row_i64) >= N) {
                accepted_mask[k] = false;
                return;
            }
            const size_t row = static_cast<size_t>(row_i64);
            // Off-surface floaters & already-dead dust are never guarded by the LiDAR surface floor.
            if (!raw_support[row]) {
                accepted_mask[k] = true;
                return;
            }
            const float op = 1.0f / (1.0f + expf(-raw_opacities[row]));
            if (!(op >= kCellGuardMinOpacity)) {
                accepted_mask[k] = true;
                return;
            }
            const float x = means[row * 3u + 0u];
            const float y = means[row * 3u + 1u];
            const float z = means[row * 3u + 2u];
            if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
                accepted_mask[k] = true;
                return;
            }

            const unsigned long long key = static_cast<unsigned long long>(pack_cell_key(x, y, z, inv_h));
            uint32_t slot = static_cast<uint32_t>(hash_cell_key(key)) & table_mask;
            uint32_t found = table_mask + 1u;
            for (uint32_t p = 0; p < kCellGuardMaxProbes; ++p) {
                const unsigned long long cur = keys[slot];
                if (cur == key) {
                    found = slot;
                    break;
                }
                if (cur == 0ULL)
                    break;
                slot = (slot + 1u) & table_mask;
            }
            if (found > table_mask) {
                // Hash overflow fallback: conservatively protect the surface row.
                accepted_mask[k] = false;
                return;
            }

            // Lock-free exact reservation: decrement count only while count - 1 >= min_cell_count.
            int cur_cnt = counts[found];
            while (cur_cnt > min_cell_count) {
                const int prev = atomicCAS(&counts[found], cur_cnt, cur_cnt - 1);
                if (prev == cur_cnt)
                    break;
                cur_cnt = prev;
            }
            if (cur_cnt <= min_cell_count) {
                accepted_mask[k] = false;
                return;
            }

            // Lock-free exact reservation: decrement area only while remaining area >= min_cell_area_mm2.
            const unsigned long long area_mm2 = surfel_effective_area_mm2(log_scales, row, op);
            unsigned long long cur_area = areas_mm2[found];
            bool area_ok = false;
            while (cur_area >= area_mm2 + min_cell_area_mm2) {
                const unsigned long long prev = atomicCAS(&areas_mm2[found], cur_area, cur_area - area_mm2);
                if (prev == cur_area) {
                    area_ok = true;
                    break;
                }
                cur_area = prev;
            }
            if (!area_ok) {
                atomicAdd(&counts[found], 1);
                accepted_mask[k] = false;
                return;
            }
            accepted_mask[k] = true;
        }
    } // namespace

    void launch_filter_victims_by_cell_coverage(
        const float* means,
        const float* log_scales,
        const float* raw_opacities,
        const bool* raw_support,
        const bool* free_mask,
        const bool* already_pruned,
        const size_t N,
        const int64_t* cand_rows,
        const size_t n_cand,
        const float cell_size,
        const int min_cell_count,
        const float min_cell_area_m2,
        bool* accepted_mask,
        void* stream) {
        if (n_cand == 0 || N == 0 || !means || !log_scales || !raw_opacities || !raw_support || !cand_rows ||
            !accepted_mask || !(cell_size > 1e-4f)) {
            return;
        }
        cudaStream_t s = resolve_stream(stream);
        // Candidate-only power-of-two table (load factor <= 0.25 over n_cand distinct cells).
        size_t table_size = 1024;
        const size_t target = std::clamp<size_t>(n_cand * 4u, 1024u, size_t{16} << 20);
        while (table_size < target)
            table_size <<= 1;
        const uint32_t table_mask = static_cast<uint32_t>(table_size - 1u);

        unsigned long long* d_keys = nullptr;
        int* d_counts = nullptr;
        unsigned long long* d_areas = nullptr;
        struct AsyncGuard {
            cudaStream_t stream;
            unsigned long long*& keys;
            int*& counts;
            unsigned long long*& areas;
            ~AsyncGuard() {
                if (areas)
                    cudaFreeAsync(areas, stream);
                if (counts)
                    cudaFreeAsync(counts, stream);
                if (keys)
                    cudaFreeAsync(keys, stream);
            }
        } guard{s, d_keys, d_counts, d_areas};

        LFS_CUDA_CHECK(cudaMallocAsync(&d_keys, table_size * sizeof(unsigned long long), s));
        LFS_CUDA_CHECK(cudaMallocAsync(&d_counts, table_size * sizeof(int), s));
        LFS_CUDA_CHECK(cudaMallocAsync(&d_areas, table_size * sizeof(unsigned long long), s));
        LFS_CUDA_CHECK(cudaMemsetAsync(d_keys, 0, table_size * sizeof(unsigned long long), s));
        LFS_CUDA_CHECK(cudaMemsetAsync(d_counts, 0, table_size * sizeof(int), s));
        LFS_CUDA_CHECK(cudaMemsetAsync(d_areas, 0, table_size * sizeof(unsigned long long), s));

        constexpr int threads = 256;
        const float inv_h = 1.0f / cell_size;
        const int c_blocks = static_cast<int>((n_cand + threads - 1) / threads);
        insert_candidate_cells_kernel<<<c_blocks, threads, 0, s>>>(
            means, raw_opacities, raw_support, N, cand_rows, n_cand, inv_h, d_keys, table_mask);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.insert_candidate_cells");

        const int n_blocks = static_cast<int>((N + threads - 1) / threads);
        accumulate_cell_coverage_kernel<<<n_blocks, threads, 0, s>>>(
            means, log_scales, raw_opacities, raw_support, free_mask, already_pruned,
            N, inv_h, d_keys, d_counts, d_areas, table_mask);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.accumulate_cell_coverage");

        const auto min_area_mm2 = static_cast<unsigned long long>(std::max(0.0f, min_cell_area_m2 * 1.0e6f));
        filter_victims_coverage_kernel<<<c_blocks, threads, 0, s>>>(
            means, log_scales, raw_opacities, raw_support, N, cand_rows, n_cand,
            inv_h, d_keys, d_counts, d_areas, table_mask, std::max(0, min_cell_count), min_area_mm2, accepted_mask);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.filter_victims_coverage");
    }

} // namespace lfs::training::mrnf_strategy
