/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Signed multiview opacity-gradient evidence per splat (32 B/splat, 128-bit aligned: 4 EMA moments +
// 4 rotating-epoch polarity-split observer-mask floats).
//
// Attribution: Both the Signed Evidence Ratio Voting statistic
//     v = (sum rho^k r_k) / (sum rho^k |r_k| + eps)
// and the noise-debiased directional agreement statistic
//     C = max(0, S^2 - Q) / (A^2 - Q + eps)
// are adapted from SERV (Signed Evidence Ratio Voting) by Juan Rafael Salas Molina:
//   Project page: https://juanrafaelsalas.github.io/serv/
//   Repository:   https://github.com/JuanRafaelSalas/LichtFeld-Studio (branch `serv`)
//   Paper:        https://juanrafaelsalas.github.io/serv/paper/serv.pdf
//
// Mathematical invariants:
// 1. Updating (S, A, Q) with
//        S <- rho * S + r,   A <- rho * A + |r|,   Q <- rho^2 * Q + r^2
//    preserves |S| <= A and Q <= A^2 by induction for every finite sequence {r_k}.
//    After a single observation, S^2 - Q == 0 and A^2 - Q == 0, giving C == 0 identically
//    and n_eff = r^2 / (r^2 + eps) < 1.0 (approaching 1.0 for r^2 >> eps).
// 2. Polarity-aware rotating-epoch observer diversity: four IEEE-754 normal floats store separate
//    two-epoch (current + previous) 21-bit masks of distinct quantized physical camera-center
//    buckets voting positive (row[4..5], increase opacity) versus negative (row[6..7], decrease
//    opacity), plus a 5-bit per-splat sighting counter that rotates cur -> prev every 32 sightings.
//    Every stored float stays finite and normal in {0.0f} U (1.0f, 2.0f). Both opposite-polarity
//    and same-polarity observer bits are mathematically guaranteed to expire within [32, 63]
//    sightings, matching the kDecay=0.92 EMA memory window (0.92^32 ~= 0.069, max n_eff=24).

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define LFS_SIGNED_EVIDENCE_FN __host__ __device__ inline
#else
#define LFS_SIGNED_EVIDENCE_FN inline
#endif

namespace lfs::training::signed_evidence {

    // Per-splat layout (8 floats = 32 B, 128-bit aligned):
    //   row[0..3]: S, A, Q, g_ema
    //   row[4]:    pos_cur  [0..20] | tick[1:0] in [21..22]
    //   row[5]:    pos_prev [0..20] | tick[3:2] in [21..22]
    //   row[6]:    neg_cur  [0..20] | tick[4]   in [21]
    //   row[7]:    neg_prev [0..20]
    inline constexpr int kStateStride = 8;
    inline constexpr int kNumObserverBuckets = 21;                            // 21 physical-position buckets per polarity x 2 epochs
    inline constexpr uint32_t kBucketMask = (1u << kNumObserverBuckets) - 1u; // 0x1FFFFFu
    inline constexpr uint32_t kObserverEpochSightings = 32u;
    // Exponential decay per sighting (effective memory ~12.5 sightings; max n_eff = (1+rho)/(1-rho) = 24).
    inline constexpr float kDecay = 0.92f;
    inline constexpr float kDecaySq = kDecay * kDecay;
    inline constexpr float kGradEmaAlpha = 0.10f;
    inline constexpr float kEps = 1e-8f;

    namespace detail {
        LFS_SIGNED_EVIDENCE_FN uint32_t float_to_bits(const float f) {
#ifdef __CUDA_ARCH__
            return __float_as_uint(f);
#else
            uint32_t u = 0u;
            std::memcpy(&u, &f, sizeof(u));
            return u;
#endif
        }

        LFS_SIGNED_EVIDENCE_FN float bits_to_float(const uint32_t u) {
#ifdef __CUDA_ARCH__
            return __uint_as_float(u);
#else
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
#endif
        }

        LFS_SIGNED_EVIDENCE_FN uint32_t decode_mask23(const float f) {
            const uint32_t bits = float_to_bits(f);
            // Only normal positive floats in [1.0, 2.0) carry an active 23-bit mantissa mask.
            if ((bits & 0xFF800000u) != 0x3F800000u)
                return 0u;
            return bits & 0x7FFFFFu;
        }

        LFS_SIGNED_EVIDENCE_FN float encode_mask23(uint32_t mask) {
            mask &= 0x7FFFFFu;
            if (mask == 0u)
                return 0.0f;
            return bits_to_float(0x3F800000u | mask);
        }

        LFS_SIGNED_EVIDENCE_FN int popcount32(uint32_t x) {
#ifdef __CUDA_ARCH__
            return __popc(x);
#else
            x = x - ((x >> 1) & 0x55555555u);
            x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
            return static_cast<int>((((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
#endif
        }
    } // namespace detail

    struct Summary {
        float signed_ratio = 0.0f;  // v in [-1, 1]: +1 views agree opacity UP, -1 views agree opacity DOWN
        float coherence = 0.0f;     // C in [0, 1]: noise-debiased directional agreement (0 for single-view or conflict)
        float n_eff = 0.0f;         // effective sighting count A^2 / (Q + eps)
        int pos_observers = 0;      // distinct recent physical camera-center buckets voting opacity UP (0..21)
        int neg_observers = 0;      // distinct recent physical camera-center buckets voting opacity DOWN (0..21)
        int distinct_observers = 0; // distinct recent physical camera-center buckets across polarities (0..21)
    };

    // Maps a physical world-space camera center (cx, cy, cz) relative to an origin (ox, oy, oz)
    // and grid inverse cell size inv_cell into [0, kNumObserverBuckets). Concentric lenses at the
    // same physical position quantize to the same cell and cannot double-count as independent views.
    // Returns -1 if any coordinate or inv_cell is non-finite or non-positive.
    LFS_SIGNED_EVIDENCE_FN int compute_observer_bucket(
        const float cx, const float cy, const float cz,
        const float ox, const float oy, const float oz,
        const float inv_cell) {
#ifdef __CUDA_ARCH__
        if (!isfinite(cx) || !isfinite(cy) || !isfinite(cz) ||
            !isfinite(ox) || !isfinite(oy) || !isfinite(oz) ||
            !isfinite(inv_cell) || !(inv_cell > 0.0f))
            return -1;
#else
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(cz) ||
            !std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz) ||
            !std::isfinite(inv_cell) || !(inv_cell > 0.0f))
            return -1;
#endif
        const auto quant = [&](const float v) -> int64_t {
            const float s = ::floorf(v * inv_cell);
            const float clamped = ::fminf(::fmaxf(s, -1.0e9f), 1.0e9f);
            return static_cast<int64_t>(clamped);
        };
        const uint64_t ux = static_cast<uint64_t>(quant(cx - ox));
        const uint64_t uy = static_cast<uint64_t>(quant(cy - oy));
        const uint64_t uz = static_cast<uint64_t>(quant(cz - oz));
        uint64_t h = (ux * 0x9E3779B97F4A7C15ULL) ^
                     (uy * 0xBF58476D1CE4E5B9ULL) ^
                     (uz * 0x94D049BB133111EBULL);
        h ^= (h >> 30);
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= (h >> 27);
        h *= 0x94D049BB133111EBULL;
        h ^= (h >> 31);
        return static_cast<int>(h % static_cast<uint64_t>(kNumObserverBuckets));
    }

    // Records one view's photometric opacity-logit data gradient g_op = dL/d(opacity_raw) and its
    // quantized physical camera-center bucket in [0, kNumObserverBuckets).
    // Sign convention: gradient descent steps opacity_raw -= lr * g_op, so g_op < 0 votes +1
    // (increase opacity / support surface) and g_op > 0 votes -1 (decrease opacity / carve floater).
    LFS_SIGNED_EVIDENCE_FN void observe_opacity_gradient(
        float* row, const float g_op, const int observer_bucket = -1) {
        if (row == nullptr)
            return;
#ifdef __CUDA_ARCH__
        if (!isfinite(g_op) || g_op == 0.0f)
            return;
#else
        if (!std::isfinite(g_op) || g_op == 0.0f)
            return;
#endif
        const float g_abs = ::fabsf(g_op);
        const float prev_ema = row[3];
        const float g_ema = (prev_ema > 0.0f)
                                ? ((1.0f - kGradEmaAlpha) * prev_ema + kGradEmaAlpha * g_abs)
                                : g_abs;
        const float r = -g_op / (g_abs + 0.5f * g_ema + kEps);
        const float abs_r = ::fabsf(r);
        const float S = kDecay * row[0] + r;
        const float A = kDecay * row[1] + abs_r;
        const float Q = kDecaySq * row[2] + r * r;
        row[0] = S;
        row[1] = A;
        row[2] = Q;
        row[3] = g_ema;

        const uint32_t w_pos_cur = detail::decode_mask23(row[4]);
        const uint32_t w_pos_prev = detail::decode_mask23(row[5]);
        const uint32_t w_neg_cur = detail::decode_mask23(row[6]);
        const uint32_t w_neg_prev = detail::decode_mask23(row[7]);
        uint32_t pos_cur = w_pos_cur & kBucketMask;
        uint32_t pos_prev = w_pos_prev & kBucketMask;
        uint32_t neg_cur = w_neg_cur & kBucketMask;
        uint32_t neg_prev = w_neg_prev & kBucketMask;
        uint32_t tick = ((w_pos_cur >> kNumObserverBuckets) & 0x3u) |
                        (((w_pos_prev >> kNumObserverBuckets) & 0x3u) << 2) |
                        (((w_neg_cur >> kNumObserverBuckets) & 0x1u) << 4);

        if (observer_bucket >= 0 && observer_bucket < kNumObserverBuckets) {
            const uint32_t bit = 1u << static_cast<unsigned>(observer_bucket);
            if (r > 0.0f) {
                pos_cur |= bit;
                neg_cur &= ~bit;
                neg_prev &= ~bit;
            } else {
                neg_cur |= bit;
                pos_cur &= ~bit;
                pos_prev &= ~bit;
            }
        }
        // Rotate epoch window every kObserverEpochSightings sightings so both same-polarity and
        // opposite-polarity stale observers expire within [32, 63] sightings (matching kDecay=0.92).
        tick += 1u;
        if (tick >= kObserverEpochSightings) {
            tick = 0u;
            pos_prev = pos_cur;
            pos_cur = 0u;
            neg_prev = neg_cur;
            neg_cur = 0u;
        }
        // Also expire stale opposite-polarity masks once decayed EMA strongly commits to one side.
        if (A > kEps && Q > 0.0f) {
            const float n_eff = (A * A) / (Q + kEps);
            const float ratio = S / (A + kEps);
            if (n_eff >= 6.0f && ratio > 0.85f) {
                neg_cur = 0u;
                neg_prev = 0u;
            } else if (n_eff >= 6.0f && ratio < -0.85f) {
                pos_cur = 0u;
                pos_prev = 0u;
            }
        }
        const uint32_t out_pos_cur = pos_cur | ((tick & 0x3u) << kNumObserverBuckets);
        const uint32_t out_pos_prev = pos_prev | (((tick >> 2) & 0x3u) << kNumObserverBuckets);
        const uint32_t out_neg_cur = neg_cur | (((tick >> 4) & 0x1u) << kNumObserverBuckets);
        const uint32_t out_neg_prev = neg_prev;
        row[4] = detail::encode_mask23(out_pos_cur);
        row[5] = detail::encode_mask23(out_pos_prev);
        row[6] = detail::encode_mask23(out_neg_cur);
        row[7] = detail::encode_mask23(out_neg_prev);
    }

    LFS_SIGNED_EVIDENCE_FN Summary evaluate(const float* row) {
        Summary out{};
        if (row == nullptr)
            return out;
        const uint32_t pos_mask =
            (detail::decode_mask23(row[4]) & kBucketMask) | (detail::decode_mask23(row[5]) & kBucketMask);
        const uint32_t neg_mask =
            (detail::decode_mask23(row[6]) & kBucketMask) | (detail::decode_mask23(row[7]) & kBucketMask);
        out.pos_observers = detail::popcount32(pos_mask);
        out.neg_observers = detail::popcount32(neg_mask);
        out.distinct_observers = detail::popcount32(pos_mask | neg_mask);
        const float S = row[0];
        const float A = row[1];
        const float Q = row[2];
        if (!(A > kEps) || !(Q > 0.0f))
            return out;
        out.signed_ratio = ::fminf(::fmaxf(S / (A + kEps), -1.0f), 1.0f);
        out.n_eff = (A * A) / (Q + kEps);
        const float denom = A * A - Q;
        if (denom > 1e-6f) {
            const float numer = ::fmaxf(0.0f, S * S - Q);
            out.coherence = ::fminf(numer / denom, 1.0f);
        }
        return out;
    }

    // Multiple distinct physical viewpoints strongly agree this splat should stay opaque
    // (protects genuine close-up surfaces even if a camera passes nearby).
    LFS_SIGNED_EVIDENCE_FN bool has_strong_positive_consensus(const Summary& s) {
        return s.pos_observers >= 4 && s.n_eff >= 4.0f && s.signed_ratio > 0.55f && s.coherence > 0.40f;
    }

    // Multiple distinct physical viewpoints consistently vote to carve this splat's opacity down.
    LFS_SIGNED_EVIDENCE_FN bool is_multiview_carved(const Summary& s) {
        return s.neg_observers >= 3 && s.n_eff >= 3.5f && s.signed_ratio < -0.30f && s.coherence > 0.20f;
    }

    // Multiple distinct physical viewpoints actively disagree on whether this splat should be opaque
    // or transparent (signature of view-dependent floaters / miniature-world foreground shells):
    // requires >= 1 supporting camera, >= 2 distinct carving cameras (so 1 noisy camera cannot mark
    // a real surface conflicted), and >= 3 distinct physical observers overall.
    LFS_SIGNED_EVIDENCE_FN bool is_multiview_conflicted(const Summary& s) {
        return s.distinct_observers >= 3 && s.pos_observers >= 1 && s.neg_observers >= 2 &&
               s.n_eff >= 3.5f && s.coherence < 0.08f && ::fabsf(s.signed_ratio) < 0.25f;
    }

} // namespace lfs::training::signed_evidence

#undef LFS_SIGNED_EVIDENCE_FN
