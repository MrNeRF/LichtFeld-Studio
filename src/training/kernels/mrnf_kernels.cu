/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/tensor_generic_ops.cuh"
#include "lfs/cuda_scratch.hpp"
#include "lfs/training/ray_depth_step.cuh"
#include "lfs/training/signed_evidence.cuh"
#include "mrnf_kernels.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <limits>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include "core/cuda/radix_sort.cuh"
#include "kernel_stream.hpp"

namespace lfs::training::mrnf_strategy {

    namespace {

        __device__ __forceinline__ float d_sigmoid(float x) {
            return 1.0f / (1.0f + expf(-x));
        }

        __device__ __forceinline__ float d_logit(float p) {
            if (isnan(p))
                return p;
            // The upper bound must be representable below 1 in float32.
            p = fminf(fmaxf(p, 1e-12f), nextafterf(1.0f, 0.0f));
            return logf(p / (1.0f - p));
        }

        __device__ __forceinline__ bool is_strong_multiview_conflicted(
            const signed_evidence::Summary& ev) {
            return signed_evidence::is_multiview_conflicted(ev) &&
                   ev.distinct_observers >= 4 &&
                   ev.neg_observers >= 3 &&
                   ev.n_eff >= 5.0f;
        }

        // Unsigned bits that order like the float: a larger key has larger bits.
        // Matches cub::Traits<float>::TwiddleIn bit-for-bit.
        __host__ __device__ __forceinline__ uint32_t orderable_bits(const uint32_t bits) {
            return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        }

        __host__ __device__ __forceinline__ uint32_t float_bits_from_orderable(const uint32_t bits) {
            return (bits & 0x80000000u) ? (bits & 0x7fffffffu) : ~bits;
        }

        constexpr int kBoundsRadixBits = 8;
        constexpr int kBoundsRadixBins = 1 << kBoundsRadixBits;

        struct AscRadixState {
            uint32_t prefix;
            uint32_t remaining;
        };

        struct MedianRadixState {
            uint32_t prefix;
            uint32_t remaining;
            uint32_t total;
        };

        __global__ void percentile_bounds_hist_kernel(
            const float* __restrict__ means,
            const bool* __restrict__ include_mask,
            const size_t N,
            const AscRadixState* __restrict__ state,
            const int shift,
            uint32_t* __restrict__ histogram) {
            __shared__ uint32_t s_hist[6][kBoundsRadixBins];
            for (int bin = threadIdx.x; bin < kBoundsRadixBins; bin += blockDim.x) {
#pragma unroll
                for (int q = 0; q < 6; ++q)
                    s_hist[q][bin] = 0u;
            }
            __syncthreads();

            uint32_t pref[6];
#pragma unroll
            for (int q = 0; q < 6; ++q)
                pref[q] = state[q].prefix;
            const uint32_t decided =
                (shift + kBoundsRadixBits >= 32) ? 0u : (0xffffffffu << (shift + kBoundsRadixBits));
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

            if (shift == 24) {
                for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
                    if (include_mask != nullptr && !include_mask[i])
                        continue;
                    const float x = means[i * 3u + 0u];
                    const float y = means[i * 3u + 1u];
                    const float z = means[i * 3u + 2u];
                    const uint32_t kx = orderable_bits(__float_as_uint(x));
                    const uint32_t ky = orderable_bits(__float_as_uint(y));
                    const uint32_t kz = orderable_bits(__float_as_uint(z));
                    atomicAdd(&s_hist[0][(kx >> 24) & 0xffu], 1u);
                    atomicAdd(&s_hist[2][(ky >> 24) & 0xffu], 1u);
                    atomicAdd(&s_hist[4][(kz >> 24) & 0xffu], 1u);
                }
            } else {
                for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
                    if (include_mask != nullptr && !include_mask[i])
                        continue;
                    const float x = means[i * 3u + 0u];
                    const float y = means[i * 3u + 1u];
                    const float z = means[i * 3u + 2u];
                    const uint32_t k[3] = {
                        orderable_bits(__float_as_uint(x)),
                        orderable_bits(__float_as_uint(y)),
                        orderable_bits(__float_as_uint(z)),
                    };
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        const uint32_t ka = k[a];
                        const uint32_t digit = (ka >> shift) & 0xffu;
                        if (((ka ^ pref[2 * a + 0]) & decided) == 0u)
                            atomicAdd(&s_hist[2 * a + 0][digit], 1u);
                        if (((ka ^ pref[2 * a + 1]) & decided) == 0u)
                            atomicAdd(&s_hist[2 * a + 1][digit], 1u);
                    }
                }
            }
            __syncthreads();

            for (int bin = threadIdx.x; bin < kBoundsRadixBins; bin += blockDim.x) {
                if (shift == 24) {
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        const uint32_t c = s_hist[2 * a][bin];
                        if (c != 0u)
                            atomicAdd(&histogram[(2 * a) * kBoundsRadixBins + bin], c);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 6; ++q) {
                        const uint32_t c = s_hist[q][bin];
                        if (c != 0u)
                            atomicAdd(&histogram[q * kBoundsRadixBins + bin], c);
                    }
                }
            }
        }

        __global__ void percentile_bounds_pick_kernel(
            AscRadixState* __restrict__ state,
            uint32_t* __restrict__ histogram,
            const int shift) {
            const int q = threadIdx.x;
            if (q >= 6)
                return;
            const int src_q = (shift == 24) ? (q & ~1) : q;
            const uint32_t* const hist_in = histogram + src_q * kBoundsRadixBins;
            const uint32_t rem = state[q].remaining;
            uint32_t below = 0u;
            for (int d = 0; d < kBoundsRadixBins; ++d) {
                const uint32_t c = hist_in[d];
                if (below + c > rem) {
                    state[q].prefix |= static_cast<uint32_t>(d) << shift;
                    state[q].remaining = rem - below;
                    break;
                }
                below += c;
            }
            __syncthreads();
            uint32_t* const hist_clear = histogram + q * kBoundsRadixBins;
            for (int d = 0; d < kBoundsRadixBins; ++d)
                hist_clear[d] = 0u;
        }

        __global__ void median_geomean_hist_kernel(
            const float* __restrict__ scaling_raw,
            const bool* __restrict__ include_mask,
            const size_t N,
            const MedianRadixState* __restrict__ state,
            const int shift,
            uint32_t* __restrict__ histogram) {
            if (shift < 24 && state->total == 0u)
                return;
            __shared__ uint32_t s_hist[kBoundsRadixBins];
            for (int bin = threadIdx.x; bin < kBoundsRadixBins; bin += blockDim.x)
                s_hist[bin] = 0u;
            __syncthreads();

            const uint32_t pref = state->prefix;
            const uint32_t decided =
                (shift + kBoundsRadixBits >= 32) ? 0u : (0xffffffffu << (shift + kBoundsRadixBits));
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
                if (include_mask != nullptr && !include_mask[i])
                    continue;
                const float s0 = scaling_raw[i * 3u + 0u];
                const float s1 = scaling_raw[i * 3u + 1u];
                const float s2 = scaling_raw[i * 3u + 2u];
                const float g = expf((s0 + s1 + s2) * (1.0f / 3.0f));
                if (!isfinite(g) || !(g > 0.0f))
                    continue;
                const uint32_t key = orderable_bits(__float_as_uint(g));
                if (shift == 24 || (((key ^ pref) & decided) == 0u))
                    atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
            __syncthreads();

            for (int bin = threadIdx.x; bin < kBoundsRadixBins; bin += blockDim.x) {
                const uint32_t c = s_hist[bin];
                if (c != 0u)
                    atomicAdd(&histogram[bin], c);
            }
        }

        __global__ void median_geomean_pick_kernel(
            MedianRadixState* __restrict__ state,
            uint32_t* __restrict__ histogram,
            const int shift) {
            if (shift == 24) {
                uint32_t total = 0u;
                for (int d = 0; d < kBoundsRadixBins; ++d)
                    total += histogram[d];
                state->total = total;
                state->prefix = 0u;
                state->remaining = total / 2u;
                if (total == 0u) {
                    for (int d = 0; d < kBoundsRadixBins; ++d)
                        histogram[d] = 0u;
                    return;
                }
            } else if (state->total == 0u) {
                return;
            }
            const uint32_t rem = state->remaining;
            uint32_t below = 0u;
            for (int d = 0; d < kBoundsRadixBins; ++d) {
                const uint32_t c = histogram[d];
                if (below + c > rem) {
                    state->prefix |= static_cast<uint32_t>(d) << shift;
                    state->remaining = rem - below;
                    break;
                }
                below += c;
            }
            for (int d = 0; d < kBoundsRadixBins; ++d)
                histogram[d] = 0u;
        }

    } // namespace

    // Matches normalizing a copy by the positive median, then mul_(weight)
    // and add_(1) as separate roundings.
    __device__ __forceinline__ float edge_guidance_factor(const EdgeGuidance& edge, const size_t i) {
        const float score = edge.scores[i];
        const float normalized = (edge.median > 0.0f && !isnan(score))
                                     ? score / fmaxf(edge.median, 1e-9f)
                                     : 0.0f;
        return __fadd_rn(__fmul_rn(normalized, edge.weight), 1.0f);
    }

    __global__ void replace_parent_weights_kernel(
        const float* __restrict__ raw_opacities,
        const float* __restrict__ visibility,
        const bool* __restrict__ active_mask,
        const bool* __restrict__ trainable_mask,
        const EdgeGuidance edge_guidance,
        float* __restrict__ output,
        size_t N) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        const float opacity = 1.0f / (1.0f + expf(-raw_opacities[i]));
        float weight = opacity * static_cast<float>(visibility[i] > 0.0f);
        if (active_mask)
            weight = weight * static_cast<float>(active_mask[i]);
        if (trainable_mask)
            weight = weight * static_cast<float>(trainable_mask[i]);
        if (edge_guidance.scores)
            weight = weight * edge_guidance_factor(edge_guidance, i);
        output[i] = weight;
    }

    void launch_replace_parent_weights(
        const float* raw_opacities,
        const float* visibility,
        const bool* active_mask,
        const bool* trainable_mask,
        const EdgeGuidance edge_guidance,
        float* output,
        size_t N,
        void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        replace_parent_weights_kernel<<<blocks, threads, 0, s>>>(
            raw_opacities, visibility, active_mask, trainable_mask, edge_guidance, output, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.replace_parent_weights");
    }

    __global__ void apply_edge_guidance_kernel(float* __restrict__ weights,
                                               const EdgeGuidance edge_guidance, const size_t N) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        weights[i] = weights[i] * edge_guidance_factor(edge_guidance, i);
    }

    void launch_apply_edge_guidance(float* weights, const EdgeGuidance edge_guidance, const size_t N,
                                    void* stream) {
        if (N == 0 || edge_guidance.scores == nullptr)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        apply_edge_guidance_kernel<<<blocks, threads, 0, s>>>(weights, edge_guidance, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.apply_edge_guidance");
    }

    // Ascending float order as unsigned radix keys, matching sort_less_op:
    // NaN after everything and -0 equal to +0.
    __device__ __forceinline__ uint32_t ascending_float_key(const float value) {
        const uint32_t bits = __float_as_uint(value);
        if ((bits & 0x7fffffffu) > 0x7f800000u)
            return 0xffffffffu;
        if (bits == 0x80000000u)
            return 0x80000000u;
        return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    }

    // Eligible rows by ascending value, a NaN still below every ineligible row,
    // stored bit-inverted so the lowest rows are the largest keys.
    __global__ void lowest_eligible_inverted_keys_kernel(
        const float* __restrict__ values,
        const bool* __restrict__ eligible,
        uint32_t* __restrict__ keys,
        const size_t N) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        keys[i] = ~(eligible[i] ? min(ascending_float_key(values[i]), 0xfffffffeu) : 0xffffffffu);
    }

    __global__ void fill_index_mask_kernel(
        const int64_t* __restrict__ indices,
        const size_t count,
        bool* __restrict__ mask) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < count)
            mask[indices[i]] = true;
    }

    void launch_fill_index_mask(
        const int64_t* indices,
        const size_t count,
        bool* mask,
        void* stream) {
        if (count == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((count + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        fill_index_mask_kernel<<<blocks, threads, 0, s>>>(indices, count, mask);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fill_index_mask");
    }

    __global__ void __launch_bounds__(256, 6) mrnf_noise_injection_kernel(
        float* __restrict__ means,
        const float* __restrict__ raw_opacities,
        const float* __restrict__ vis_count,
        const bool* __restrict__ frozen_mask,
        size_t frozen_mask_size,
        float lr_mean,
        float noise_weight,
        float median_scale,
        float max_logit,
        size_t N,
        uint64_t seed,
        const SupportEnvelopeParams support_envelope) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;

        // Host-precomputed logit ceiling above which (1 - sigmoid(x))^150 * scale < 1e-12
        // strictly holds; exits after one coalesced float load for high-opacity splats.
        const float raw_opac = raw_opacities[idx];
        if (raw_opac > max_logit)
            return;
        if (frozen_mask != nullptr && idx < frozen_mask_size && frozen_mask[idx])
            return;

        if (vis_count[idx] <= 0.0f)
            return;

        // 1 - sigmoid(x) == sigmoid(-x) == 1 / (1 + exp(x)), avoiding cancellation at large logits.
        const float inv_opac = 1.0f / (1.0f + expf(raw_opac));
        float weight = powf(fmaxf(inv_opac, 0.0f), 150.0f) * (lr_mean * noise_weight);

        if (weight < 1e-12f)
            return;

        curandStatePhilox4_32_10_t rng;
        curand_init(seed, idx, 0, &rng);
        const float4 n = curand_normal4(&rng);
        const float noise_xyz[3] = {n.x, n.y, n.z};

        float old_xyz[3];
        float new_xyz[3];
        for (int d = 0; d < 3; ++d) {
            old_xyz[d] = means[idx * 3 + d];
            const float noise = noise_xyz[d] * weight;
            const float clamped_noise = fminf(fmaxf(noise, -median_scale), median_scale);
            new_xyz[d] = old_xyz[d] + clamped_noise;
        }
        if (support_envelope.grid != nullptr) {
            clamp_descent_against_support_envelope(support_envelope, old_xyz, new_xyz);
        }
        for (int d = 0; d < 3; ++d) {
            means[idx * 3 + d] = new_xyz[d];
        }
    }

    void launch_mrnf_noise_injection(
        float* means,
        const float* raw_opacities,
        const float* vis_count,
        const bool* frozen_mask,
        size_t frozen_mask_size,
        float lr_mean,
        float noise_weight,
        float median_scale,
        size_t N,
        uint64_t seed,
        void* stream,
        const SupportEnvelopeParams* support_envelope) {

        if (N == 0)
            return;

        const double scale = static_cast<double>(lr_mean) * static_cast<double>(noise_weight);
        if (std::isfinite(scale) && scale < 1e-12)
            return;

        float max_logit = std::numeric_limits<float>::infinity();
        if (std::isfinite(scale) && scale > 0.0) {
            const double p_min = std::pow(1e-12 / scale, 1.0 / 150.0);
            if (p_min > 0.0 && p_min < 1.0 - 1e-4) {
                max_logit = static_cast<float>(std::log((1.0 - p_min) / p_min)) + 1e-2f;
            }
        }

        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        const SupportEnvelopeParams env_arg =
            support_envelope ? *support_envelope : SupportEnvelopeParams{};

        mrnf_noise_injection_kernel<<<blocks, threads, 0, s>>>(
            means, raw_opacities, vis_count,
            frozen_mask, frozen_mask_size,
            lr_mean, noise_weight, median_scale, max_logit, N, seed, env_arg);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.noise_injection");
    }

    template <bool RenderedOnly, bool OpaquePreserving, bool ScaleRenderedOnly = false>
    __global__ void mrnf_decay_kernel(
        float* __restrict__ raw_opacities,
        float* __restrict__ log_scales,
        const bool* __restrict__ frozen_mask,
        size_t frozen_mask_size,
        float opacity_decay,
        float scale_decay,
        float train_t,
        size_t N,
        const float* __restrict__ rendered_count,
        const float* __restrict__ reach,
        float log_soft_elongation,
        const bool* __restrict__ planar_surfel_mask,
        size_t planar_surfel_mask_size,
        float opacity_decay_solid,
        const float* __restrict__ means,
        const CameraClearanceParams camera_clearance,
        const float* __restrict__ signed_evidence,
        const float* __restrict__ rotations,
        const SupportEnvelopeParams support_envelope,
        const float covered_log_size_floor,
        const OccludedCloudFilterParams cloud_filter,
        const bool extent_clearance,
        float* __restrict__ persistent_screen_share,
        const float exterior_ewa_limit) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        if (frozen_mask != nullptr && idx < frozen_mask_size && frozen_mask[idx])
            return;

        const bool is_planar_wall =
            (planar_surfel_mask != nullptr && idx < planar_surfel_mask_size && planar_surfel_mask[idx]);
        const bool use_extent_clearance = extent_clearance && (rotations != nullptr);

        signed_evidence::Summary ev{};
        bool have_ev = false;
        if (!is_planar_wall && signed_evidence != nullptr) {
            ev = signed_evidence::evaluate(
                signed_evidence + idx * static_cast<size_t>(signed_evidence::kStateStride));
            have_ev = true;
        }

        // SERV-inspired free-space clearance and multiview contradiction acceleration (Juan Rafael Salas Molina,
        // https://juanrafaelsalas.github.io/serv/): splats sitting inside a camera's conservative free-space
        // sphere without strong unanimous multi-view positive support, or strongly carved/conflicted across
        // distinct physical cameras anywhere in the scene, lose reach shelter and receive accelerated opacity
        // decay so near-camera shells and view-dependent floaters dissolve before filling capacity.
        float clearance_pen = 0.0f;
        float penetration = 0.0f;
        if (!is_planar_wall && camera_clearance.spheres != nullptr && camera_clearance.num_spheres > 0 &&
            means != nullptr) {
            const float pen = eval_camera_clearance_penetration(
                camera_clearance, means[idx * 3u + 0u], means[idx * 3u + 1u], means[idx * 3u + 2u],
                log_scales + 3 * idx, use_extent_clearance ? rotations + 4 * idx : nullptr);
            penetration = pen;
            if (pen > 0.0f) {
                const bool protected_close_surface =
                    have_ev && signed_evidence::has_strong_positive_consensus(ev);
                if (!protected_close_surface || (use_extent_clearance && pen > 0.15f))
                    clearance_pen = pen;
            }
        }

        float evidence_decay_boost = 0.0f;
        if (have_ev) {
            if (signed_evidence::is_multiview_carved(ev)) {
                const float strength = fminf(1.0f, (-ev.signed_ratio) * fminf(1.0f, ev.coherence * 1.5f));
                evidence_decay_boost = 0.5f + 2.0f * strength;
            } else if (is_strong_multiview_conflicted(ev)) {
                const float disagree = fmaxf(0.0f, 1.0f - ev.coherence / 0.08f);
                evidence_decay_boost = 0.5f + 1.0f * disagree;
            }
        }

        // 2 equal positive EMA observations yield n_eff ~= 1.9965, so require n_eff >= 1.5
        // (never rejecting genuinely dual-supported surfaces due to EMA rounding).
        const bool positive_support =
            have_ev && (signed_evidence::has_strong_positive_consensus(ev) ||
                        (ev.signed_ratio > 0.10f && ev.n_eff >= 1.5f));
        const bool coherent_positive_support =
            have_ev && (signed_evidence::has_strong_positive_consensus(ev) ||
                        (ev.pos_observers >= 2 && ev.n_eff >= 1.5f &&
                         ev.signed_ratio > 0.55f && ev.coherence > 0.40f));

        // Ground-support burial applies even to completely occluded underground blobs (do not
        // gate on rendered_count > 0); positive multi-view surface support stays protected so
        // real multi-level terrain or underpasses are never destructively eroded, except for
        // giant (>= 24x scene median) slabs that are multi-observer buried below the global
        // scene floor behind solid ground rays.
        const bool multi_obs_buried =
            !is_planar_wall && support_envelope.grid != nullptr && means != nullptr &&
            is_multi_observer_buried_below_support_envelope_dev(
                support_envelope, means[idx * 3u + 0u], means[idx * 3u + 1u], means[idx * 3u + 2u]);
        const bool buried_giant_below_support =
            multi_obs_buried && isfinite(covered_log_size_floor) &&
            fmaxf(log_scales[idx * 3u + 0u],
                  fmaxf(log_scales[idx * 3u + 1u], log_scales[idx * 3u + 2u])) >=
                covered_log_size_floor + 1.3862944f;
        const bool buried_below_support =
            buried_giant_below_support ||
            (!is_planar_wall && !positive_support &&
             support_envelope.grid != nullptr && means != nullptr &&
             (multi_obs_buried ||
              is_buried_below_support_envelope(
                  support_envelope, means[idx * 3u + 0u], means[idx * 3u + 1u], means[idx * 3u + 2u])));

        // Surface-level Gaussians protruding > 0.5 * cell underground get vertical-axis-only flattening
        // without opacity decay or horizontal footprint loss so street/terrain opacity stays solid
        // while spiky underground skirts disappear. Requires valid rotations so flat horizontal
        // road splats are never misclassified via their wide horizontal extent.
        const bool protruding_below_support =
            !is_planar_wall && !buried_below_support &&
            rotations != nullptr && support_envelope.grid != nullptr && means != nullptr &&
            protrudes_below_support_envelope(
                support_envelope, means[idx * 3u + 0u], means[idx * 3u + 1u], means[idx * 3u + 2u],
                log_scales + 3 * idx, rotations + 4 * idx);

        // Revoke keep-covered reach shelter and tighten oversized scale on BOTH partially and
        // completely occluded giant volumetric backing clouds and exterior giant flat backing
        // sheets using the shared mip-safe, positive-support-aware predicate.
        bool oversized_occluded_cloud =
            !is_planar_wall &&
            is_oversized_occluded_cloud(
                idx, cloud_filter, means, log_scales, raw_opacities,
                covered_log_size_floor, coherent_positive_support);
        // Also revoke shelter on mostly-occluded strictly exterior giant blobs without positive
        // multiview support using matching window-scoped contributing views vs projections.
        if (!oversized_occluded_cloud && !is_planar_wall && !positive_support &&
            means != nullptr && cloud_filter.min_focal_px > 0.0f && isfinite(covered_log_size_floor)) {
            const float ext_r = cloud_filter.orbit_radius > 0.0f ? cloud_filter.orbit_radius : cloud_filter.cam_max_radius;
            if (ext_r > 0.0f &&
                cloud_filter.projected_count != nullptr && idx < cloud_filter.projected_count_size &&
                cloud_filter.projected_count[idx] >= 24.0f) {
                const bool have_win_views =
                    cloud_filter.window_contrib_views != nullptr && idx < cloud_filter.window_contrib_views_size;
                const float contrib_views =
                    have_win_views
                        ? cloud_filter.window_contrib_views[idx]
                        : (cloud_filter.renders != nullptr ? cloud_filter.renders[idx] : 1e9f);
                const float mx = means[idx * 3u + 0u];
                const float my = means[idx * 3u + 1u];
                const float mz = means[idx * 3u + 2u];
                const float ls_max = fmaxf(log_scales[idx * 3u + 0u],
                                           fmaxf(log_scales[idx * 3u + 1u], log_scales[idx * 3u + 2u]));
                if (isfinite(mx) && isfinite(my) && isfinite(mz) && isfinite(ls_max) &&
                    ls_max >= fmaxf(covered_log_size_floor + 1.0986123f, 0.0f)) {
                    const float dx = mx - cloud_filter.cam_centroid_x;
                    const float dy = my - cloud_filter.cam_centroid_y;
                    const float dz = mz - cloud_filter.cam_centroid_z;
                    const float d_centroid = sqrtf(dx * dx + dy * dy + dz * dz);
                    if (d_centroid > 1.10f * ext_r &&
                        contrib_views < 0.15f * cloud_filter.projected_count[idx]) {
                        oversized_occluded_cloud = true;
                    }
                }
            }
        }

        // Both decays scale by the row's reach (1 without one); reach 1 gives exactly the plain decay.
        // Persistently oversized slabs (> ~18 px sigma) keep full opacity shelter (zero holes)
        // while shedding keep-covered scale-decay immunity so broad mud patches can contract cleanly.
        const float r = (clearance_pen > 0.0f || evidence_decay_boost > 0.0f ||
                         buried_below_support || oversized_occluded_cloud)
                            ? 1.0f
                            : (reach != nullptr ? fminf(fmaxf(reach[idx], 0.0f), 1.0f) : 1.0f);
        const bool strong_pos_consensus =
            have_ev && signed_evidence::has_strong_positive_consensus(ev);
        const bool oversized_persistent_slab =
            !ScaleRenderedOnly && !is_planar_wall && persistent_screen_share != nullptr &&
            isfinite(persistent_screen_share[idx]) && persistent_screen_share[idx] > 0.030f;
        const bool unverified_mud_slab =
            oversized_persistent_slab && !strong_pos_consensus &&
            persistent_screen_share[idx] > 0.035f;
        const float r_scale = oversized_persistent_slab ? 1.0f : r;
        const float base_t = (oversized_occluded_cloud || buried_below_support)
                                 ? fmaxf(1.0f - train_t, 0.35f)
                                 : (1.0f - train_t);
        const float t_shrink = base_t * r;
        const float t_shrink_scale = base_t * r_scale;

        const float opacity_delta = opacity_decay * t_shrink;
        const float op_before_decay = d_sigmoid(raw_opacities[idx]);
        // A sigmoid/logit round trip loses finite saturated logits even when
        // decay is disabled. Still repair infinities from older checkpoints.
        if ((clearance_pen > 0.0f || buried_below_support || oversized_occluded_cloud ||
             !RenderedOnly || rendered_count[idx] > 0.0f) &&
            (opacity_delta != 0.0f || isinf(raw_opacities[idx]))) {
            const float op = op_before_decay;
            float eff_delta = opacity_delta;
            const float total_boost = fmaxf(4.0f * clearance_pen, evidence_decay_boost);
            if (total_boost > 0.0f) {
                eff_delta = opacity_delta * (1.0f + total_boost);
            } else if (buried_below_support || oversized_occluded_cloud) {
                // Plain 1x base opacity decay (revokes OpaquePreserving shelter while preserving
                // exact 1x decay behavior on occluded volumetric clouds).
                eff_delta = opacity_delta;
            } else if (is_planar_wall) {
                // Verified planar LiDAR walls: pure (1 - op)^2 relief stops o ~= 0.999
                // wall surfels from eroding every refine while translucent haze still decays.
                const float one_minus = fmaxf(1.0f - op, 0.0f);
                eff_delta = opacity_delta * one_minus * one_minus;
            } else if constexpr (OpaquePreserving) {
                const float one_minus = fmaxf(1.0f - op, 0.0f);
                if constexpr (ScaleRenderedOnly) {
                    // LiDAR surfel mode: preserve gentle recycling on stale high-opacity surfels
                    // while keeping strong decay on translucent floaters.
                    eff_delta = opacity_delta * (0.35f + 0.65f * one_minus * one_minus);
                } else {
                    // Fade opaque relief continuously even below the hard clearance
                    // threshold or before contradiction reaches carving consensus.
                    const float negative = fmaxf(0.f, -ev.signed_ratio) * fminf(1.f, ev.n_eff / 4.f);
                    const float risk = use_extent_clearance ? fminf(1.f, fmaxf(penetration / 0.15f, negative)) : 0.f;
                    const float slab_floor =
                        (unverified_mud_slab && persistent_screen_share[idx] > 0.040f) ? 0.15f : 0.0f;
                    eff_delta = opacity_delta * (slab_floor + (1.0f - slab_floor) * one_minus * one_minus);
                    eff_delta += risk * (opacity_delta - eff_delta);
                }
            } else if (opacity_decay_solid >= 0.0f) {
                // Translucent splats take the full decay, solid ones their own rate.
                const float solid_delta = opacity_decay_solid * t_shrink;
                const float h = fmaxf(1.0f - op, 0.0f);
                eff_delta = solid_delta + (opacity_delta - solid_delta) * h * h;
            }
            if (eff_delta != 0.0f || isinf(raw_opacities[idx])) {
                raw_opacities[idx] = d_logit(op - eff_delta);
            }
        }
        const bool allow_normal_scale_decay =
            (r_scale > 0.0f) &&
            (!RenderedOnly || buried_below_support || oversized_occluded_cloud ||
             oversized_persistent_slab ||
             clearance_pen > 0.0f || evidence_decay_boost > 0.0f ||
             rendered_count[idx] > 0.0f || (!ScaleRenderedOnly && !OpaquePreserving));
        const bool apply_protrusion_flatten =
            protruding_below_support && !coherent_positive_support && scale_decay > 0.0f &&
            rotations != nullptr && means != nullptr;
        // Exterior EWA 1-pixel perspective-linearization bound (f * (sigma / d)^2 <= 1 px):
        // Close-up interior geometry uses MRNF slab_reserve subdivision, whereas splats strictly
        // outside the camera hull (d_centroid > 1.10 * orbit_radius) are not subdivided by
        // slab_reserve and can inflate into opaque horizon billboards under the global hinge.
        // Smoothly contract only axes exceeding the opacity-exact camera-intrinsic EWA 1-pixel
        // bound, leaving interior surfaces, opacity, unrendered LiDAR surfels, and thin thickness
        // axes completely untouched.
        bool exterior_ewa_excess = false;
        float ewa_excess_log = 0.0f;
        float ewa_q_cur = 0.0f;
        float ewa_op_term_before = 0.0f;
        const bool allow_exterior_ewa =
            !is_planar_wall && exterior_ewa_limit > 0.0f && exterior_ewa_limit < 1.0f &&
            persistent_screen_share != nullptr && means != nullptr &&
            (!ScaleRenderedOnly || !RenderedOnly || rendered_count[idx] > 0.0f);
        if (allow_exterior_ewa) {
            const float ext_r =
                cloud_filter.orbit_radius > 0.0f ? cloud_filter.orbit_radius : cloud_filter.cam_max_radius;
            const float cur_share = persistent_screen_share[idx];
            if (ext_r > 0.0f && isfinite(cur_share) && cur_share > 0.0f) {
                const float mx = means[idx * 3u + 0u];
                const float my = means[idx * 3u + 1u];
                const float mz = means[idx * 3u + 2u];
                if (isfinite(mx) && isfinite(my) && isfinite(mz)) {
                    const float dx = mx - cloud_filter.cam_centroid_x;
                    const float dy = my - cloud_filter.cam_centroid_y;
                    const float dz = mz - cloud_filter.cam_centroid_z;
                    const float ext_cut = 1.10f * ext_r;
                    if (dx * dx + dy * dy + dz * dz > ext_cut * ext_cut) {
                        const float op_term = logf(fmaxf(255.0f * op_before_decay, 1.0f));
                        if (op_term > 0.0f) {
                            // Exact algebraic inverse of gaussian_screen_share:
                            //   s = q / (1 + sqrt(1 - q^2))  <=>  q = 2s / (1 + s^2) = r / d
                            // Scale the alpha=1 limit q_l by sqrt(log(255*op)/log(255)) so
                            // f * (sigma / d)^2 <= 1 px holds for all opacities > 1/255.
                            const float s_c = fminf(cur_share, 0.999999f);
                            const float q_c = (2.0f * s_c) / (1.0f + s_c * s_c);
                            const float q_l = (2.0f * exterior_ewa_limit) /
                                              (1.0f + exterior_ewa_limit * exterior_ewa_limit);
                            const float q_l_eff = q_l * sqrtf(op_term / 5.541263545f);
                            if (q_l_eff > 0.0f && q_c > q_l_eff) {
                                exterior_ewa_excess = true;
                                ewa_q_cur = q_c;
                                ewa_op_term_before = op_term;
                                ewa_excess_log = logf(q_c / q_l_eff);
                            }
                        }
                    }
                }
            }
        }
        if (!allow_normal_scale_decay && !apply_protrusion_flatten && !exterior_ewa_excess)
            return;

        const float decay_factor = allow_normal_scale_decay ? [&]() {
            float eff_scale_decay = scale_decay;
            if (is_planar_wall) {
                // Verified planar LiDAR surfaces: soften scale decay on high-opacity surfels
                // (35% floor vs 100%) to prevent wall pinhole erosion while retaining enough decay
                // so flat lawns and paths still shrink and split into fine grass/leaf detail.
                const float op_s = d_sigmoid(raw_opacities[idx]);
                eff_scale_decay *= (0.35f + 0.65f * fmaxf(1.0f - op_s * op_s, 0.0f));
            } else if (oversized_occluded_cloud || buried_below_support) {
                if (scale_decay > 0.0f)
                    eff_scale_decay = fmaxf(eff_scale_decay, 0.14f);
            } else if (unverified_mud_slab) {
                // Gently contract unverified oversized walking-path pancakes so wrong-depth mud
                // splats shrink and yield to crisp subdivided detail while sharp/consensus ground stays intact.
                if (scale_decay > 0.0f)
                    eff_scale_decay = fmaxf(eff_scale_decay, 0.045f);
            } else if constexpr (OpaquePreserving && ScaleRenderedOnly) {
                // Protect solid opaque cobblestone/wall surfels from shrinking into micro-crack
                // slivers while keeping strong scale decay on translucent floaters.
                const float op_s = d_sigmoid(raw_opacities[idx]);
                eff_scale_decay *= (0.15f + 0.85f * fmaxf(1.0f - op_s * op_s, 0.0f));
            }
            return 1.0f - eff_scale_decay * t_shrink_scale;
        }()
                                                            : 1.0f;

        float vert_shrink[3] = {1.0f, 1.0f, 1.0f};
        if (apply_protrusion_flatten) {
            const float qw = rotations[idx * 4u + 0u];
            const float qx = rotations[idx * 4u + 1u];
            const float qy = rotations[idx * 4u + 2u];
            const float qz = rotations[idx * 4u + 3u];
            const float qn2 = qw * qw + qx * qx + qy * qy + qz * qz;
            if (isfinite(qn2) && qn2 > 1e-12f) {
                const float inv_qn = rsqrtf(qn2);
                const float w = qw * inv_qn, a = qx * inv_qn, b = qy * inv_qn, c = qz * inv_qn;
                const float r00 = 1.0f - 2.0f * (b * b + c * c);
                const float r10 = 2.0f * (a * b + c * w);
                const float r20 = 2.0f * (a * c - b * w);
                const float r01 = 2.0f * (a * b - c * w);
                const float r11 = 1.0f - 2.0f * (a * a + c * c);
                const float r21 = 2.0f * (b * c + a * w);
                const float r02 = 2.0f * (a * c + b * w);
                const float r12 = 2.0f * (b * c - a * w);
                const float r22 = 1.0f - 2.0f * (a * a + b * b);
                const float up_proj[3] = {
                    fabsf(r00 * support_envelope.n_x + r10 * support_envelope.n_y + r20 * support_envelope.n_z),
                    fabsf(r01 * support_envelope.n_x + r11 * support_envelope.n_y + r21 * support_envelope.n_z),
                    fabsf(r02 * support_envelope.n_x + r12 * support_envelope.n_y + r22 * support_envelope.n_z),
                };
                const float mx = means[idx * 3u + 0u];
                const float my = means[idx * 3u + 1u];
                const float mz = means[idx * 3u + 2u];
                const float u_m = support_envelope.e1_x * mx + support_envelope.e1_y * my + support_envelope.e1_z * mz;
                const float v_m = support_envelope.e2_x * mx + support_envelope.e2_y * my + support_envelope.e2_z * mz;
                const float h_m = support_envelope.n_x * mx + support_envelope.n_y * my + support_envelope.n_z * mz;
                const float h_cut = lookup_h_cut_or_floor(support_envelope, u_m, v_m);
                const float s0 = expf(fminf(log_scales[idx * 3u + 0u], 20.0f));
                const float s1 = expf(fminf(log_scales[idx * 3u + 1u], 20.0f));
                const float s2 = expf(fminf(log_scales[idx * 3u + 2u], 20.0f));
                const float v_var[3] = {
                    (up_proj[0] * s0) * (up_proj[0] * s0),
                    (up_proj[1] * s1) * (up_proj[1] * s1),
                    (up_proj[2] * s2) * (up_proj[2] * s2),
                };
                const float sigma_n2 = fmaxf(1e-12f, v_var[0] + v_var[1] + v_var[2]);
                const float sigma_n = sqrtf(sigma_n2);
                // Contract axes proportionally to their actual vertical variance share
                // (up_proj[d] * s_d)^2 / sigma_n^2 toward the scale-equivariant permissible
                // normal extent, handling tilted elongated Gaussians while leaving horizontal
                // road axes and opacity untouched.
                float target_ratio = 0.65f;
                const float env_cell = support_envelope.inv_cell > 0.0f ? (1.0f / support_envelope.inv_cell) : 0.0f;
                if (isfinite(h_cut) && isfinite(h_m) && sigma_n > 1e-6f && env_cell > 0.0f) {
                    const float max_sigma_n =
                        fmaxf(0.05f * env_cell, 0.5f * fmaxf(0.0f, h_m - h_cut + 0.35f * env_cell));
                    const float needed = fminf(1.0f, max_sigma_n / sigma_n);
                    target_ratio = 1.0f - 0.40f * (1.0f - needed);
                }
#pragma unroll
                for (int d = 0; d < 3; ++d) {
                    const float var_share = v_var[d] / sigma_n2;
                    // Only contract axes with genuine vertical alignment (up_proj > 0.20) so
                    // horizontal street-surface axes are never eroded while tilted spikes flatten.
                    if (up_proj[d] > 0.20f && var_share > 0.20f) {
                        vert_shrink[d] = 1.0f - var_share * (1.0f - target_ratio);
                    }
                }
            }
        }
        const float ls_max_before =
            fmaxf(log_scales[idx * 3 + 0], fmaxf(log_scales[idx * 3 + 1], log_scales[idx * 3 + 2]));
        float ls[3];
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            const float scale = expf(log_scales[idx * 3 + d]) * decay_factor * vert_shrink[d];
            ls[d] = logf(fmaxf(scale, 1e-12f));
        }
        if (allow_normal_scale_decay && log_soft_elongation > 0.0f && isfinite(ls[0]) && isfinite(ls[1]) && isfinite(ls[2])) {
            int max_ax = 0;
            float s_max = ls[0];
            float s_a = ls[1];
            float s_b = ls[2];
            if (ls[1] > s_max) {
                max_ax = 1;
                s_max = ls[1];
                s_a = ls[0];
                s_b = ls[2];
            }
            if (ls[2] > s_max) {
                max_ax = 2;
                s_max = ls[2];
                s_a = ls[0];
                s_b = ls[1];
            }
            const float s_mid = fmaxf(s_a, s_b);
            // Grazing views can expose the thinnest axis. Only pull toward that
            // stricter bound on intruders or confirmed multiview contradictions.
            const bool suspect = use_extent_clearance && (clearance_pen > 0.15f || evidence_decay_boost > 0.f);
            const float soft_cap = (suspect ? fminf(s_a, s_b) : s_mid) + log_soft_elongation;
            if (s_max > soft_cap) {
                // Soft decoupled pull on s_max only; hard cap and outward Adam momentum clamp run in trainer.
                constexpr float kSoftPullFrac = 0.12f;
                ls[max_ax] = s_max - (kSoftPullFrac * r) * (s_max - soft_cap);
            }
        }
        if (exterior_ewa_excess && isfinite(ls_max_before) && isfinite(ls[0]) && isfinite(ls[1]) && isfinite(ls[2])) {
            const float ewa_log_cap = ls_max_before - ewa_excess_log;
#pragma unroll
            for (int d = 0; d < 3; ++d) {
                if (ls[d] > ewa_log_cap) {
                    ls[d] = ls[d] - 0.5f * (ls[d] - ewa_log_cap);
                }
            }
            const float ls_max_after = fmaxf(ls[0], fmaxf(ls[1], ls[2]));
            const float op_after = d_sigmoid(raw_opacities[idx]);
            const float op_term_after = logf(fmaxf(255.0f * op_after, 1.0f));
            const float op_scale =
                (ewa_op_term_before > 0.0f) ? sqrtf(fmaxf(op_term_after, 0.0f) / ewa_op_term_before) : 1.0f;
            const float q_new =
                fminf(fmaxf(ewa_q_cur * expf(ls_max_after - ls_max_before) * op_scale, 0.0f), 1.0f);
            persistent_screen_share[idx] = q_new / (1.0f + sqrtf(fmaxf(1.0f - q_new * q_new, 0.0f)));
        }
        log_scales[idx * 3 + 0] = ls[0];
        log_scales[idx * 3 + 1] = ls[1];
        log_scales[idx * 3 + 2] = ls[2];
    }

    __global__ void compute_mrnf_unsupported_cloud_mask_kernel(
        const float* __restrict__ means,
        const float* __restrict__ log_scales,
        const float* __restrict__ raw_opacities,
        const float* __restrict__ blend_peak,
        const float* __restrict__ renders,
        const float* __restrict__ projected_count,
        const float* __restrict__ window_error,
        const float* __restrict__ signed_evidence,
        const bool* __restrict__ planar_surfel_mask,
        size_t planar_surfel_mask_size,
        const SupportEnvelopeParams support_envelope,
        const OccludedCloudFilterParams cloud_filter,
        const float covered_log_size_floor,
        const bool final_audit,
        const size_t N,
        bool* __restrict__ out_mask) {
        const size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
        if (idx >= N)
            return;
        out_mask[idx] = false;
        const bool is_planar_wall =
            planar_surfel_mask != nullptr && idx < planar_surfel_mask_size && planar_surfel_mask[idx];
        // Require valid current-window projection counts and error buffers before any direct
        // destructive pruning (never substitute historical sightings or bypass the error veto).
        if (is_planar_wall || means == nullptr || log_scales == nullptr || raw_opacities == nullptr ||
            blend_peak == nullptr || renders == nullptr ||
            projected_count == nullptr || window_error == nullptr) {
            return;
        }
        // Conservative safeguard: during normal refines, never directly prune rows that carry
        // active reconstruction error in the current window. During final_audit, tolerate only a
        // tiny residual (<= 2e-3) on visually negligible occluded exterior/buried candidates.
        const float win_err = window_error[idx];
        const float max_win_err = final_audit ? 2e-3f : 1e-6f;
        if (!isfinite(win_err) || win_err > max_win_err) {
            return;
        }
        const bool strict_quiet = (win_err <= 1e-6f);
        signed_evidence::Summary ev{};
        const bool have_ev = (signed_evidence != nullptr);
        if (have_ev) {
            ev = signed_evidence::evaluate(
                signed_evidence + idx * static_cast<size_t>(signed_evidence::kStateStride));
        }
        const bool positive_support =
            have_ev && (signed_evidence::has_strong_positive_consensus(ev) ||
                        (ev.signed_ratio > 0.10f && ev.n_eff >= 1.5f));
        const bool coherent_positive_support =
            have_ev && (signed_evidence::has_strong_positive_consensus(ev) ||
                        (ev.pos_observers >= 2 && ev.n_eff >= 1.5f &&
                         ev.signed_ratio > 0.55f && ev.coherence > 0.40f));

        const float op = 1.0f / (1.0f + expf(-raw_opacities[idx]));
        const float peak = blend_peak[idx];
        const float proj = projected_count[idx];
        const float true_reach = op >= 0.05f ? fminf(fmaxf(peak / op, 0.0f), 1.0f) : 1.0f;
        const float ls_max = fmaxf(log_scales[idx * 3u + 0u],
                                   fmaxf(log_scales[idx * 3u + 1u], log_scales[idx * 3u + 2u]));
        float fp_ratio = 1.0f;
        float contrib_ratio = 1.0f;
        float exp_alpha = 0.0f;
        const bool have_fp = eval_cloud_footprint_occlusion(idx, cloud_filter, fp_ratio, contrib_ratio, exp_alpha);
        const bool terminal = cloud_filter.terminal_audit;
        const bool footprint_wing_occluded =
            have_fp && proj >= 24.0f && exp_alpha >= 64.0f &&
            (terminal
                 ? (fp_ratio < 0.012f && contrib_ratio < 0.15f && peak < 0.20f)
                 : (fp_ratio < 0.020f && contrib_ratio < 0.20f && peak < 0.35f));
        const bool footprint_buried_occluded =
            have_fp && proj >= 10.0f && exp_alpha >= 32.0f &&
            (terminal
                 ? (fp_ratio < 0.015f && peak < 0.20f)
                 : (fp_ratio < 0.025f && peak < 0.35f));

        // 1) Verified occluded underground blobs below ground support envelope: require
        //    actual camera projections (never deletes freshly split children with proj == 0),
        //    quiet error window, visually inactive reach/peak (or severe footprint occlusion),
        //    and oversized scale or deep plunge below the global floor.
        const bool buried_giant_candidate =
            isfinite(covered_log_size_floor) && ls_max >= covered_log_size_floor + 1.3862944f;
        if ((!positive_support || buried_giant_candidate) && support_envelope.grid != nullptr && proj >= 10.0f) {
            const float mx = means[idx * 3u + 0u];
            const float my = means[idx * 3u + 1u];
            const float mz = means[idx * 3u + 2u];
            const bool buried_local_or_steep =
                !positive_support && is_buried_below_support_envelope(support_envelope, mx, my, mz);
            const bool buried_multi_obs =
                (!buried_local_or_steep || (buried_giant_candidate && final_audit)) &&
                is_multi_observer_buried_below_support_envelope_dev(support_envelope, mx, my, mz);
            if (buried_local_or_steep || buried_multi_obs) {
                const float h = support_envelope.n_x * mx +
                                support_envelope.n_y * my +
                                support_envelope.n_z * mz;
                const float cell = support_envelope.inv_cell > 0.0f ? (1.0f / support_envelope.inv_cell) : 1.0f;
                const bool deep_plunge =
                    isfinite(h) && (h < (support_envelope.floor_h - support_envelope.floor_margin - 2.0f * cell));
                const bool giant_or_deep = (ls_max >= covered_log_size_floor) || deep_plunge;
                const float peak_cap = strict_quiet ? (final_audit ? 0.08f : 0.05f) : 0.05f;
                const float reach_cap = strict_quiet ? (final_audit ? 0.20f : 0.15f) : 0.12f;
                if (giant_or_deep &&
                    ((buried_giant_candidate && buried_multi_obs && final_audit) ||
                     (peak < peak_cap && true_reach < reach_cap) || footprint_buried_occluded)) {
                    out_mask[idx] = true;
                    return;
                }
            }
        }

        // 2) Verified giant occluded volumetric backing clouds, exterior giant flat backing
        //    sheets, and severely footprint-occluded perimeter wisps via the shared predicate.
        const float peak_cap = strict_quiet ? (final_audit ? 0.08f : 0.05f) : 0.05f;
        const float reach_cap = strict_quiet ? (final_audit ? 0.20f : 0.15f) : 0.12f;
        if (proj >= 24.0f && is_oversized_occluded_cloud(
                                 idx, cloud_filter, means, log_scales, raw_opacities,
                                 covered_log_size_floor, coherent_positive_support)) {
            if ((peak < peak_cap && true_reach < reach_cap) || footprint_wing_occluded) {
                out_mask[idx] = true;
                return;
            }
        }

        // 3) Verified occluded exterior backing sheets strictly outside 1.10x raw camera orbit
        //    radius (including multi-layer backing sheets during final_audit whose scale sits
        //    above covered_log_size_floor): never touches interior facades/trees/poles or
        //    positively supported distant landmarks.
        const float sheet_min_proj = final_audit ? 16.0f : 24.0f;
        if (!coherent_positive_support && proj >= sheet_min_proj && op >= 0.05f &&
            cloud_filter.min_focal_px > 0.0f && isfinite(cloud_filter.min_focal_px) &&
            isfinite(covered_log_size_floor)) {
            const bool has_window_vis =
                cloud_filter.window_vis != nullptr && idx < cloud_filter.window_vis_size &&
                cloud_filter.window_vis[idx] > 0.0f;
            const bool sheet_completely_occluded = !has_window_vis && (peak < 0.01f);
            const float sheet_peak_cap = strict_quiet ? (final_audit ? 0.06f : 0.03f) : 0.04f;
            const float sheet_reach_cap = strict_quiet ? (final_audit ? 0.15f : 0.08f) : 0.10f;
            const bool sheet_partially_occluded =
                has_window_vis && ((renders[idx] >= 30.0f) || (proj >= 24.0f)) &&
                (((peak < sheet_peak_cap) && (true_reach < sheet_reach_cap)) || footprint_wing_occluded);
            if (sheet_completely_occluded || sheet_partially_occluded) {
                const float ls0 = log_scales[idx * 3u + 0u];
                const float ls1 = log_scales[idx * 3u + 1u];
                const float ls2 = log_scales[idx * 3u + 2u];
                if (isfinite(ls0) && isfinite(ls1) && isfinite(ls2)) {
                    const float ls_min = fminf(ls0, fminf(ls1, ls2));
                    const float ls_mid = ls0 + ls1 + ls2 - ls_max - ls_min;
                    const float log_aspect = ls_min - ls_max;
                    const float req_ls_max =
                        final_audit ? covered_log_size_floor : fmaxf(covered_log_size_floor + 0.6931472f, 0.0f);
                    const float req_ls_mid =
                        final_audit ? (covered_log_size_floor - 0.6931472f) : covered_log_size_floor;
                    if (log_aspect <= -1.7147984f && ls_max >= req_ls_max && ls_mid >= req_ls_mid) {
                        const float mx = means[idx * 3u + 0u];
                        const float my = means[idx * 3u + 1u];
                        const float mz = means[idx * 3u + 2u];
                        if (isfinite(mx) && isfinite(my) && isfinite(mz)) {
                            const float dx = mx - cloud_filter.cam_centroid_x;
                            const float dy = my - cloud_filter.cam_centroid_y;
                            const float dz = mz - cloud_filter.cam_centroid_z;
                            const float d_centroid = sqrtf(dx * dx + dy * dy + dz * dz);
                            const float ext_r =
                                cloud_filter.orbit_radius > 0.0f ? cloud_filter.orbit_radius : cloud_filter.cam_max_radius;
                            if (ext_r > 0.0f && d_centroid > 1.10f * ext_r) {
                                const float d_max = d_centroid + cloud_filter.cam_max_radius;
                                const float d_eff = d_max * (1.0f + cloud_filter.rs_omega_shear) + cloud_filter.rs_dt_shear;
                                if (d_eff > 1e-6f && isfinite(d_eff)) {
                                    const float s_mid = expf(fminf(ls_mid, 20.0f));
                                    const float sigma_mid_px_lb = cloud_filter.min_focal_px * s_mid / d_eff;
                                    const float s_min_sheet = expf(fminf(ls_min, 20.0f));
                                    const float sigma_min_sheet = cloud_filter.min_focal_px * s_min_sheet / d_eff;
                                    const float v_min_sheet = sigma_min_sheet * sigma_min_sheet;
                                    const float dilation = cloud_filter.mip_filter ? 0.1f : 0.3f;
                                    const float amp_lb =
                                        cloud_filter.mip_filter ? (v_min_sheet / (v_min_sheet + dilation)) : 1.0f;
                                    const float reach_lb_sheet = amp_lb * expf(-0.25f / (v_min_sheet + dilation));
                                    if (sigma_mid_px_lb >= cloud_filter.min_sigma_px &&
                                        (footprint_wing_occluded || true_reach < reach_lb_sheet)) {
                                        out_mask[idx] = true;
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    void launch_compute_mrnf_unsupported_cloud_mask(
        const float* means,
        const float* log_scales,
        const float* raw_opacities,
        const float* blend_peak,
        const float* renders,
        const float* projected_count,
        const float* window_error,
        const float* signed_evidence,
        const bool* planar_surfel_mask,
        size_t planar_surfel_mask_size,
        const SupportEnvelopeParams* support_envelope,
        const OccludedCloudFilterParams* cloud_filter,
        float covered_log_size_floor,
        bool final_audit,
        size_t N,
        bool* out_mask,
        void* stream) {
        if (N == 0 || out_mask == nullptr)
            return;
        const SupportEnvelopeParams env_arg =
            support_envelope ? *support_envelope : SupportEnvelopeParams{};
        const OccludedCloudFilterParams cloud_arg =
            cloud_filter ? *cloud_filter : OccludedCloudFilterParams{};
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        compute_mrnf_unsupported_cloud_mask_kernel<<<blocks, threads, 0, s>>>(
            means, log_scales, raw_opacities, blend_peak, renders, projected_count, window_error,
            signed_evidence, planar_surfel_mask, planar_surfel_mask_size, env_arg, cloud_arg,
            covered_log_size_floor, final_audit, N, out_mask);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.unsupported_cloud_mask");
    }

    void launch_mrnf_decay(
        float* raw_opacities,
        float* log_scales,
        const bool* frozen_mask,
        size_t frozen_mask_size,
        float opacity_decay,
        float scale_decay,
        float train_t,
        size_t N,
        void* stream,
        const float* rendered_count,
        const float* reach,
        const bool opaque_preserving,
        const bool scale_decay_rendered_only,
        const float max_elongation_ratio,
        const bool* planar_surfel_mask,
        size_t planar_surfel_mask_size,
        const float opacity_decay_solid,
        const float* means,
        const CameraClearanceParams* camera_clearance,
        const float* signed_evidence,
        const float* rotations,
        const SupportEnvelopeParams* support_envelope,
        const float covered_log_size_floor,
        const OccludedCloudFilterParams* cloud_filter,
        const bool extent_clearance,
        float* persistent_screen_share,
        const float exterior_ewa_limit) {

        if (N == 0)
            return;

        // Equal rates take the plain path, whose rounding the taper would not reproduce.
        const float solid_decay =
            opacity_decay_solid >= 0.0f && opacity_decay_solid != opacity_decay ? opacity_decay_solid : -1.0f;

        float log_soft_elongation = 0.0f;
        if (std::isfinite(max_elongation_ratio) && max_elongation_ratio > 1.0f) {
            const float soft_ratio = 1.0f + 0.5f * (max_elongation_ratio - 1.0f);
            log_soft_elongation = std::log(soft_ratio);
        }

        const CameraClearanceParams clearance_arg =
            camera_clearance ? *camera_clearance : CameraClearanceParams{};
        const SupportEnvelopeParams envelope_arg =
            support_envelope ? *support_envelope : SupportEnvelopeParams{};
        const OccludedCloudFilterParams cloud_arg =
            cloud_filter ? *cloud_filter : OccludedCloudFilterParams{};
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);

        if (rendered_count != nullptr) {
            if (opaque_preserving) {
                if (scale_decay_rendered_only) {
                    mrnf_decay_kernel<true, true, true><<<blocks, threads, 0, s>>>(
                        raw_opacities, log_scales, frozen_mask, frozen_mask_size,
                        opacity_decay, scale_decay, train_t, N, rendered_count, reach,
                        log_soft_elongation, planar_surfel_mask, planar_surfel_mask_size, solid_decay,
                        means, clearance_arg, signed_evidence, rotations, envelope_arg, covered_log_size_floor,
                        cloud_arg, extent_clearance, persistent_screen_share, exterior_ewa_limit);
                    LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.decay_with_rendered_count");
                } else {
                    mrnf_decay_kernel<true, true, false><<<blocks, threads, 0, s>>>(
                        raw_opacities, log_scales, frozen_mask, frozen_mask_size,
                        opacity_decay, scale_decay, train_t, N, rendered_count, reach,
                        log_soft_elongation, planar_surfel_mask, planar_surfel_mask_size, solid_decay,
                        means, clearance_arg, signed_evidence, rotations, envelope_arg, covered_log_size_floor,
                        cloud_arg, extent_clearance, persistent_screen_share, exterior_ewa_limit);
                    LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.decay_with_rendered_count");
                }
            } else {
                if (scale_decay_rendered_only) {
                    mrnf_decay_kernel<true, false, true><<<blocks, threads, 0, s>>>(
                        raw_opacities, log_scales, frozen_mask, frozen_mask_size,
                        opacity_decay, scale_decay, train_t, N, rendered_count, reach,
                        log_soft_elongation, planar_surfel_mask, planar_surfel_mask_size, solid_decay,
                        means, clearance_arg, signed_evidence, rotations, envelope_arg, covered_log_size_floor,
                        cloud_arg, extent_clearance, persistent_screen_share, exterior_ewa_limit);
                    LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.decay_with_rendered_count");
                } else {
                    mrnf_decay_kernel<true, false, false><<<blocks, threads, 0, s>>>(
                        raw_opacities, log_scales, frozen_mask, frozen_mask_size,
                        opacity_decay, scale_decay, train_t, N, rendered_count, reach,
                        log_soft_elongation, planar_surfel_mask, planar_surfel_mask_size, solid_decay,
                        means, clearance_arg, signed_evidence, rotations, envelope_arg, covered_log_size_floor,
                        cloud_arg, extent_clearance, persistent_screen_share, exterior_ewa_limit);
                    LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.decay_with_rendered_count");
                }
            }
        } else {
            if (opaque_preserving) {
                mrnf_decay_kernel<false, true, false><<<blocks, threads, 0, s>>>(
                    raw_opacities, log_scales, frozen_mask, frozen_mask_size,
                    opacity_decay, scale_decay, train_t, N, nullptr, reach,
                    log_soft_elongation, planar_surfel_mask, planar_surfel_mask_size, solid_decay,
                    means, clearance_arg, signed_evidence, rotations, envelope_arg, covered_log_size_floor,
                    cloud_arg, extent_clearance, persistent_screen_share, exterior_ewa_limit);
                LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.decay_without_rendered_count");
            } else {
                mrnf_decay_kernel<false, false, false><<<blocks, threads, 0, s>>>(
                    raw_opacities, log_scales, frozen_mask, frozen_mask_size,
                    opacity_decay, scale_decay, train_t, N, nullptr, reach,
                    log_soft_elongation, planar_surfel_mask, planar_surfel_mask_size, solid_decay,
                    means, clearance_arg, signed_evidence, rotations, envelope_arg, covered_log_size_floor,
                    cloud_arg, extent_clearance, persistent_screen_share, exterior_ewa_limit);
                LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.decay_without_rendered_count");
            }
        }
    }

    __global__ void update_persistent_screen_share_kernel(
        float* __restrict__ persistent,
        const float* __restrict__ window_max,
        const float decay,
        const size_t N) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        const float prev = isfinite(persistent[idx]) ? fmaxf(persistent[idx], 0.0f) * decay : 0.0f;
        const float cur = isfinite(window_max[idx]) ? fmaxf(window_max[idx], 0.0f) : 0.0f;
        persistent[idx] = fmaxf(prev, cur);
    }

    void launch_update_persistent_screen_share(
        float* persistent,
        const float* window_max,
        const float decay,
        const size_t N,
        void* stream) {
        if (N == 0 || persistent == nullptr || window_max == nullptr)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        update_persistent_screen_share_kernel<<<blocks, threads, 0, s>>>(
            persistent, window_max, decay, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.update_persistent_screen_share");
    }

    std::pair<size_t, size_t> percentile_bounds_ranks(const size_t n, const float percentile) {
        LFS_ASSERT(n > 0);
        LFS_ASSERT_MSG(std::isfinite(percentile) && percentile >= 0.0f && percentile <= 1.0f,
                       "MRNF bounds percentile must be finite and within [0, 1]");
        LFS_ASSERT_MSG(n <= static_cast<size_t>(std::numeric_limits<int>::max()),
                       "MRNF percentile input exceeds CUB's int item-count limit");
        const size_t last = n - 1;
        const auto rank = [last](const double fraction) {
            return std::min(last, static_cast<size_t>(fraction * static_cast<double>(last)));
        };
        const double low = (1.0 - static_cast<double>(percentile)) * 0.5;
        return {rank(low), rank(1.0 - low)};
    }

    void launch_percentile_bounds(
        const float* means,
        size_t N,
        float percentile,
        MRNFBounds* bounds,
        void* stream,
        const bool* include_mask,
        size_t active_n) {

        LFS_ASSERT(bounds != nullptr);
        cudaStream_t s = resolve_stream(stream);

        size_t eff_n = N;
        if (include_mask != nullptr) {
            if (active_n > 0) {
                eff_n = active_n;
            } else if (N > 0) {
                eff_n = static_cast<size_t>(
                    thrust::count(thrust::cuda::par.on(s), include_mask, include_mask + N, true));
            }
        }
        const auto [low_idx, high_idx] = percentile_bounds_ranks(eff_n, percentile);

        // 4-pass masked on-the-fly 6-way 8-bit radix select: ~6 KB scratch, 1 D2H sync,
        // 0 full sorts, bit-exact with cub::DeviceRadixSort::SortKeys.
        cuda_scratch::DeviceBuffer state_buf(6 * sizeof(AscRadixState), s, "mrnf.percentile.state");
        cuda_scratch::DeviceBuffer hist_buf(
            6 * kBoundsRadixBins * sizeof(uint32_t), s, "mrnf.percentile.hist");
        auto* d_state = state_buf.as<AscRadixState>();
        auto* d_hist = hist_buf.as<uint32_t>();

        AscRadixState h_init[6];
        for (int a = 0; a < 3; ++a) {
            h_init[2 * a + 0] = {0u, static_cast<uint32_t>(low_idx)};
            h_init[2 * a + 1] = {0u, static_cast<uint32_t>(high_idx)};
        }
        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(d_state, h_init, sizeof(h_init), cudaMemcpyHostToDevice, s),
            "MRNF percentile state upload");
        LFS_CUDA_CHECK_MSG(
            cudaMemsetAsync(d_hist, 0, 6 * kBoundsRadixBins * sizeof(uint32_t), s),
            "MRNF percentile hist clear");

        constexpr int threads = 256;
        int device = 0;
        int sms = 0;
        LFS_CUDA_CHECK(cudaGetDevice(&device));
        LFS_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        const int blocks = static_cast<int>(std::min<size_t>(
            (N + threads - 1) / threads, static_cast<size_t>(std::max(sms, 1)) * 8));

        for (int shift = 24; shift >= 0; shift -= 8) {
            percentile_bounds_hist_kernel<<<blocks, threads, 0, s>>>(
                means, include_mask, N, d_state, shift, d_hist);
            LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.percentile_hist");
            percentile_bounds_pick_kernel<<<1, 6, 0, s>>>(d_state, d_hist, shift);
            LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.percentile_pick");
        }

        AscRadixState h_out[6]{};
        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(h_out, d_state, sizeof(h_out), cudaMemcpyDeviceToHost, s),
            "MRNF percentile state readback");
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(s), "MRNF percentile stream sync");

        float extents[3], centers[3];
        for (int a = 0; a < 3; ++a) {
            const uint32_t lo_bits = float_bits_from_orderable(h_out[2 * a + 0].prefix);
            const uint32_t hi_bits = float_bits_from_orderable(h_out[2 * a + 1].prefix);
            float h_low = 0.0f;
            float h_high = 0.0f;
            std::memcpy(&h_low, &lo_bits, sizeof(float));
            std::memcpy(&h_high, &hi_bits, sizeof(float));
            centers[a] = (h_low + h_high) * 0.5f;
            extents[a] = (h_high - h_low) * 0.5f;
        }

        for (int i = 0; i < 3; ++i) {
            bounds->center[i] = centers[i];
            bounds->extent[i] = extents[i];
        }

        float sorted_ext[3] = {extents[0], extents[1], extents[2]};
        std::sort(sorted_ext, sorted_ext + 3);
        bounds->median_size = sorted_ext[1] * 2.0f;
        bounds->max_extent = sorted_ext[2];
    }

    void launch_median_geomean_extent(
        const float* scaling_raw,
        size_t N,
        float* out_median,
        bool* out_valid,
        void* stream,
        const bool* include_mask) {

        LFS_ASSERT(out_median != nullptr);
        LFS_ASSERT(out_valid != nullptr);
        *out_median = 0.0f;
        *out_valid = false;
        if (N == 0 || scaling_raw == nullptr)
            return;
        LFS_ASSERT_MSG(N <= static_cast<size_t>(std::numeric_limits<int>::max()),
                       "MRNF median-extent input exceeds CUB's int item-count limit");

        cudaStream_t s = resolve_stream(stream);
        cuda_scratch::DeviceBuffer state_buf(sizeof(MedianRadixState), s, "mrnf.median_extent.state");
        cuda_scratch::DeviceBuffer hist_buf(
            kBoundsRadixBins * sizeof(uint32_t), s, "mrnf.median_extent.hist");
        auto* d_state = state_buf.as<MedianRadixState>();
        auto* d_hist = hist_buf.as<uint32_t>();
        LFS_CUDA_CHECK_MSG(cudaMemsetAsync(d_state, 0, sizeof(MedianRadixState), s),
                           "MRNF median-extent state clear");
        LFS_CUDA_CHECK_MSG(cudaMemsetAsync(d_hist, 0, kBoundsRadixBins * sizeof(uint32_t), s),
                           "MRNF median-extent hist clear");

        constexpr int threads = 256;
        int device = 0;
        int sms = 0;
        LFS_CUDA_CHECK(cudaGetDevice(&device));
        LFS_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        const int blocks = static_cast<int>(std::min<size_t>(
            (N + threads - 1) / threads, static_cast<size_t>(std::max(sms, 1)) * 8));

        for (int shift = 24; shift >= 0; shift -= 8) {
            median_geomean_hist_kernel<<<blocks, threads, 0, s>>>(
                scaling_raw, include_mask, N, d_state, shift, d_hist);
            LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.median_extent_hist");
            median_geomean_pick_kernel<<<1, 1, 0, s>>>(d_state, d_hist, shift);
            LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.median_extent_pick");
        }

        MedianRadixState h_state{};
        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(&h_state, d_state, sizeof(h_state), cudaMemcpyDeviceToHost, s),
            "MRNF median-extent state readback");
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(s), "MRNF median-extent stream sync");
        if (h_state.total == 0u) {
            *out_median = 0.0f;
            *out_valid = false;
            return;
        }
        const uint32_t m_bits = float_bits_from_orderable(h_state.prefix);
        float m = 0.0f;
        std::memcpy(&m, &m_bits, sizeof(float));
        if (std::isfinite(m) && m > 0.0f) {
            *out_median = m;
            *out_valid = true;
        } else {
            *out_median = 0.0f;
            *out_valid = false;
        }
    }

    namespace {
        // Non-positive and NaN weights get 0, below every real key.
        __global__ void gumbel_key_bits_kernel(
            const float* __restrict__ weights,
            uint32_t* __restrict__ key_bits,
            const size_t N,
            const uint64_t seed) {
            const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
            if (idx >= N)
                return;

            const float w = weights[idx];
            if (!(w > 0.0f)) {
                key_bits[idx] = 0u;
                return;
            }

            curandStatePhilox4_32_10_t rng;
            curand_init(seed, idx, 0, &rng);
            float u = curand_uniform(&rng);
            u = fmaxf(u, 1e-10f);
            u = fminf(u, 1.0f - 1e-7f);

            key_bits[idx] = orderable_bits(__float_as_uint(-logf(-logf(u)) + logf(w)));
        }

        __global__ void orderable_value_bits_kernel(
            const float* __restrict__ values,
            const bool* __restrict__ include,
            uint32_t* __restrict__ key_bits,
            const size_t N) {
            const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
            if (idx < N) {
                key_bits[idx] = include && !include[idx] ? 0u : orderable_bits(__float_as_uint(values[idx]));
            }
        }

        // Radix select state: bits decided so far, how many keys rank above
        // them, and how many of the keys equal to them are still wanted.
        struct RadixSelectState {
            uint32_t prefix;
            uint32_t remaining;
            uint32_t greater;
            uint32_t equal;
        };

        constexpr int RADIX_BITS = 8;
        constexpr int RADIX_BINS = 1 << RADIX_BITS;

        __global__ void radix_histogram_kernel(
            const uint32_t* __restrict__ keys,
            const size_t n,
            const RadixSelectState* __restrict__ state,
            const int shift,
            uint32_t* __restrict__ histogram) {
            __shared__ uint32_t local[RADIX_BINS];
            for (int bin = threadIdx.x; bin < RADIX_BINS; bin += blockDim.x)
                local[bin] = 0;
            __syncthreads();

            const uint32_t prefix = state->prefix;
            const uint32_t decided = shift + RADIX_BITS >= 32 ? 0u : (0xffffffffu << (shift + RADIX_BITS));
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += stride) {
                const uint32_t key = keys[i];
                if (((key ^ prefix) & decided) == 0)
                    atomicAdd(&local[(key >> shift) & (RADIX_BINS - 1)], 1u);
            }
            __syncthreads();
            for (int bin = threadIdx.x; bin < RADIX_BINS; bin += blockDim.x) {
                if (local[bin] != 0)
                    atomicAdd(&histogram[bin], local[bin]);
            }
        }

        __global__ void radix_pick_kernel(
            RadixSelectState* __restrict__ state,
            uint32_t* __restrict__ histogram,
            const int shift) {
            uint32_t above = 0;
            for (int digit = RADIX_BINS - 1; digit >= 0; --digit) {
                const uint32_t count = histogram[digit];
                if (above + count >= state->remaining) {
                    state->prefix |= static_cast<uint32_t>(digit) << shift;
                    state->remaining -= above;
                    state->greater += above;
                    state->equal = count;
                    break;
                }
                above += count;
            }
            for (int digit = 0; digit < RADIX_BINS; ++digit)
                histogram[digit] = 0;
        }

        struct KeyAbove {
            const uint32_t* keys;
            uint32_t threshold;
            __host__ __device__ bool operator()(const uint32_t i) const { return keys[i] > threshold; }
        };

        struct KeyEquals {
            const uint32_t* keys;
            uint32_t threshold;
            __host__ __device__ bool operator()(const uint32_t i) const { return keys[i] == threshold; }
        };

        __global__ void gather_key_bits_kernel(
            const uint32_t* __restrict__ keys,
            const uint32_t* __restrict__ rows,
            uint32_t* __restrict__ out,
            const size_t K) {
            const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
            if (idx < K)
                out[idx] = keys[rows[idx]];
        }

        __global__ void widen_gumbel_indices_kernel(
            const uint32_t* __restrict__ input,
            int64_t* __restrict__ output,
            size_t N) {
            const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
            if (idx < N) {
                output[idx] = static_cast<int64_t>(input[idx]);
            }
        }

        struct RadixThreshold {
            uint32_t bits = 0;
            size_t greater = 0;
            size_t equal = 0;
            size_t remaining = 0;
        };

        // The K-th largest of `keys` by 8-bit radix passes over the data:
        // a 256-bin histogram per pass instead of sorting every key.
        RadixThreshold radix_select_largest(const uint32_t* keys, const size_t n, const size_t K, const cudaStream_t s) {
            cuda_scratch::DeviceBuffer state_buffer(sizeof(RadixSelectState), s, "mrnf.topk.state");
            cuda_scratch::DeviceBuffer histogram_buffer(RADIX_BINS * sizeof(uint32_t), s, "mrnf.topk.histogram");
            auto* state = state_buffer.as<RadixSelectState>();
            auto* histogram = histogram_buffer.as<uint32_t>();
            const RadixSelectState initial{0u, static_cast<uint32_t>(K), 0u, 0u};
            LFS_CUDA_CHECK_MSG(cudaMemcpyAsync(state, &initial, sizeof(initial), cudaMemcpyHostToDevice, s),
                               "MRNF top-k state upload");
            LFS_CUDA_CHECK_MSG(cudaMemsetAsync(histogram, 0, RADIX_BINS * sizeof(uint32_t), s),
                               "MRNF top-k histogram clear");

            constexpr int threads = 256;
            int device = 0;
            int sms = 0;
            LFS_CUDA_CHECK(cudaGetDevice(&device));
            LFS_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
            const int blocks = static_cast<int>(std::min<size_t>((n + threads - 1) / threads,
                                                                 static_cast<size_t>(std::max(sms, 1)) * 8));
            for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
                radix_histogram_kernel<<<blocks, threads, 0, s>>>(keys, n, state, shift, histogram);
                LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.topk_histogram");
                radix_pick_kernel<<<1, 1, 0, s>>>(state, histogram, shift);
                LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.topk_pick");
            }
            RadixSelectState result{};
            LFS_CUDA_CHECK_MSG(cudaMemcpyAsync(&result, state, sizeof(result), cudaMemcpyDeviceToHost, s),
                               "MRNF top-k state readback");
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(s), "MRNF top-k state sync");
            return {result.prefix, result.greater, result.equal, result.remaining};
        }

        template <typename Predicate>
        void select_rows(const Predicate predicate, const size_t n, uint32_t* out, const cudaStream_t s) {
            cuda_scratch::DeviceBuffer count_buffer(sizeof(int), s, "mrnf.topk.selected");
            const auto rows = thrust::counting_iterator<uint32_t>(0);
            auto select = [&](void* workspace, size_t& workspace_bytes) {
                return cub::DeviceSelect::If(workspace, workspace_bytes, rows, out, count_buffer.as<int>(),
                                             static_cast<int>(n), predicate, s);
            };
            cuda_scratch::CubWorkspace workspace("cub::DeviceSelect::If", s, select);
            workspace.run(select);
        }

        // Rows of the K largest keys in descending key order, ties by ascending row,
        // as a stable descending sort of all N keys would give. Only the K winners
        // are sorted: radix select finds the threshold, DeviceSelect keeps row order.
        void write_largest_key_rows(const uint32_t* keys, const size_t N, const size_t K,
                                    int64_t* output_indices, const cudaStream_t s) {
            const auto threshold = radix_select_largest(keys, N, K, s);

            const size_t pick_bytes = cuda_scratch::checked_bytes(K, sizeof(uint32_t), "MRNF top-k picks");
            cuda_scratch::DeviceBuffer rows_buffer(pick_bytes, s, "mrnf.topk.rows");
            cuda_scratch::DeviceBuffer rows_sorted_buffer(pick_bytes, s, "mrnf.topk.rows_sorted");
            cuda_scratch::DeviceBuffer pick_keys_buffer(pick_bytes, s, "mrnf.topk.pick_keys");
            cuda_scratch::DeviceBuffer pick_keys_sorted_buffer(pick_bytes, s, "mrnf.topk.pick_keys_sorted");
            auto* rows = rows_buffer.as<uint32_t>();

            select_rows(KeyAbove{keys, threshold.bits}, N, rows, s);
            if (threshold.remaining > 0) {
                // Ties at the threshold go to the lowest rows.
                cuda_scratch::DeviceBuffer equal_buffer(
                    cuda_scratch::checked_bytes(threshold.equal, sizeof(uint32_t), "MRNF top-k ties"), s,
                    "mrnf.topk.ties");
                select_rows(KeyEquals{keys, threshold.bits}, N, equal_buffer.as<uint32_t>(), s);
                LFS_CUDA_CHECK_MSG(cudaMemcpyAsync(rows + threshold.greater, equal_buffer.as<uint32_t>(),
                                                   threshold.remaining * sizeof(uint32_t),
                                                   cudaMemcpyDeviceToDevice, s),
                                   "MRNF top-k tie rows");
            }

            constexpr int threads = 256;
            const int output_blocks = static_cast<int>((K + threads - 1) / threads);
            gather_key_bits_kernel<<<output_blocks, threads, 0, s>>>(keys, rows, pick_keys_buffer.as<uint32_t>(), K);
            LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.topk_pick_keys");

            cub::DoubleBuffer<uint32_t> key_buffers(pick_keys_buffer.as<uint32_t>(),
                                                    pick_keys_sorted_buffer.as<uint32_t>());
            cub::DoubleBuffer<uint32_t> row_buffers(rows, rows_sorted_buffer.as<uint32_t>());
            auto sort_pairs = [&](void* workspace, size_t& workspace_bytes) {
                return lfs::core::cuda::DeviceRadixSort::SortPairsDescending(
                    workspace, workspace_bytes, key_buffers, row_buffers, static_cast<int>(K), 0, 32, s);
            };
            cuda_scratch::CubWorkspace sort_workspace("cub::DeviceRadixSort::SortPairsDescending", s, sort_pairs);
            sort_workspace.run(sort_pairs);

            widen_gumbel_indices_kernel<<<output_blocks, threads, 0, s>>>(row_buffers.Current(), output_indices, K);
            LFS_CUDA_LAUNCH_CHECK(s, "MRNF top-k uint32 output widening");
        }
    } // namespace

    float launch_kth_largest(
        const float* values,
        const bool* include,
        const size_t N,
        const size_t K,
        void* stream) {
        LFS_ASSERT(K > 0 && K <= N);
        LFS_ASSERT_MSG(N <= static_cast<size_t>(std::numeric_limits<int>::max()),
                       "k-th largest input exceeds CUB's int item-count limit");
        const cudaStream_t s = resolve_stream(stream);
        cuda_scratch::DeviceBuffer key_buffer(
            cuda_scratch::checked_bytes(N, sizeof(uint32_t), "k-th largest keys"), s, "mrnf.kth.keys");
        constexpr int threads = 256;
        orderable_value_bits_kernel<<<static_cast<int>((N + threads - 1) / threads), threads, 0, s>>>(
            values, include, key_buffer.as<uint32_t>(), N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.kth_keys");
        const auto threshold = radix_select_largest(key_buffer.as<uint32_t>(), N, K, s);
        const uint32_t bits = float_bits_from_orderable(threshold.bits);
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    void launch_gumbel_topk(
        const float* weights,
        size_t N,
        size_t K,
        uint64_t seed,
        int64_t* output_indices,
        void* stream) {

        LFS_ASSERT(K <= N);
        if (K == 0)
            return;

        LFS_ASSERT_MSG(N <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
                       "MRNF Gumbel input exceeds the uint32 payload contract");
        LFS_ASSERT_MSG(N <= static_cast<size_t>(std::numeric_limits<int>::max()),
                       "MRNF Gumbel input exceeds CUB's int item-count limit");

        cudaStream_t s = resolve_stream(stream);

        if (K == N) {
            auto out_ptr = thrust::device_pointer_cast(output_indices);
            // Caller may consume output_indices via a Tensor whose home stream
            // is not `s` (scratch allocated earlier). Keep the host wait.
            thrust::sequence(thrust::cuda::par.on(s), out_ptr, out_ptr + N);
            return;
        }

        // Keys for every row (4 B each); the K winners are found by radix
        // select and only they are sorted, in descending key order with ties
        // by row as a stable sort of all keys would give.
        cuda_scratch::DeviceBuffer key_buffer(
            cuda_scratch::checked_bytes(N, sizeof(uint32_t), "MRNF Gumbel keys"), s, "mrnf.gumbel.keys");
        auto* keys = key_buffer.as<uint32_t>();
        constexpr int threads = 256;
        gumbel_key_bits_kernel<<<static_cast<int>((N + threads - 1) / threads), threads, 0, s>>>(
            weights, keys, N, seed);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.gumbel_keys");

        write_largest_key_rows(keys, N, K, output_indices, s);
    }

    void launch_lowest_eligible_rows(
        const float* values,
        const bool* eligible,
        const size_t N,
        const size_t count,
        int64_t* rows,
        void* stream) {
        if (N == 0 || count == 0)
            return;
        LFS_ASSERT_MSG(N <= static_cast<size_t>(INT_MAX) && count <= N,
                       "MRNF lowest rows exceed int32 row capacity");
        const cudaStream_t s = resolve_stream(stream);
        cuda_scratch::DeviceBuffer key_buffer(
            cuda_scratch::checked_bytes(N, sizeof(uint32_t), "MRNF lowest-row keys"), s, "mrnf.lowest.keys");
        constexpr int threads = 256;
        lowest_eligible_inverted_keys_kernel<<<static_cast<int>((N + threads - 1) / threads), threads, 0, s>>>(
            values, eligible, key_buffer.as<uint32_t>(), N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.lowest_eligible_keys");
        // The largest inverted keys, ties to the lowest rows, in descending
        // inverted order: the first `count` rows of a stable ascending sort.
        write_largest_key_rows(key_buffer.as<uint32_t>(), N, count, rows, s);
    }

    __global__ void far_field_mask_kernel(
        const float* __restrict__ means,
        float centroid_x,
        float centroid_y,
        float centroid_z,
        float far_radius_sq,
        bool* __restrict__ far_out,
        size_t N) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;

        const float dx = means[idx * 3 + 0] - centroid_x;
        const float dy = means[idx * 3 + 1] - centroid_y;
        const float dz = means[idx * 3 + 2] - centroid_z;
        far_out[idx] = (dx * dx + dy * dy + dz * dz) > far_radius_sq;
    }

    void launch_far_field_mask(
        const float* means,
        float centroid_x,
        float centroid_y,
        float centroid_z,
        float far_radius,
        bool* far_out,
        size_t N,
        void* stream) {

        if (N == 0)
            return;
        LFS_ASSERT(means != nullptr);
        LFS_ASSERT(far_out != nullptr);

        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        const float far_radius_sq = far_radius * far_radius;
        far_field_mask_kernel<<<blocks, threads, 0, s>>>(
            means, centroid_x, centroid_y, centroid_z, far_radius_sq, far_out, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.far_field_mask");
    }

    __global__ void ray_depth_inherit_kernel(
        float* __restrict__ state,
        const int64_t* __restrict__ parents,
        const int64_t* __restrict__ children,
        size_t K) {
        namespace rd = lfs::training::ray_depth;
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= K)
            return;
        float* const parent = state + parents[idx] * rd::kStateStride;
        float* const child = state + children[idx] * rd::kStateStride;
        if (parent[5] < 0.0f) {
            for (int k = 0; k < rd::kStateStride; ++k)
                child[k] = rd::kUnobserved;
            return;
        }
        for (int k = 0; k < 4; ++k)
            child[k] = parent[k];
        child[4] = child[5] = parent[4] = parent[5] = 0.0f;
    }

    void launch_ray_depth_inherit(
        float* state,
        const int64_t* parents,
        const int64_t* children,
        size_t K,
        void* stream) {
        if (K == 0)
            return;
        LFS_ASSERT(state != nullptr && parents != nullptr && children != nullptr);
        constexpr int threads = 256;
        const int blocks = static_cast<int>((K + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        ray_depth_inherit_kernel<<<blocks, threads, 0, s>>>(state, parents, children, K);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.ray_depth_inherit");
    }

} // namespace lfs::training::mrnf_strategy
