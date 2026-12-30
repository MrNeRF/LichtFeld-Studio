/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gsplat_rasterizer.hpp"
#include "core/crash_handler.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/cuda_error.hpp"
#include "core/environment.hpp"
#include "core/error.hpp"
#include "core/logger.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/stream_lifetime.hpp"
#include "gsplat/GeometryFeatures.h"
#include "gsplat/Ops.h"
#include "gsplat/Rasterization.h"
#include "gsplat/SphericalHarmonics.h"
#include "lfs/training/splat_dilation.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/grad_alpha.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <format>
#include <span>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace lfs::training {

    namespace {
        struct PinnedDeviceFloats {
            float* pinned = nullptr;
            size_t pinned_cap = 0;
            size_t bump = 0;

            void release() noexcept {
                if (pinned) {
                    (void)cudaFreeHost(pinned);
                    pinned = nullptr;
                    pinned_cap = 0;
                    bump = 0;
                }
            }

            ~PinnedDeviceFloats() { release(); }

            void begin_frame() {
                bump = 0;
                // K(9) + radial(6) + tangential(2) + thin-prism(4)
                ensure_pinned(32);
            }

            void ensure_pinned(size_t n) {
                if (n <= pinned_cap && pinned) {
                    return;
                }
                float* next = nullptr;
                LFS_CUDA_CHECK(cudaMallocHost(&next, n * sizeof(float)));
                if (pinned) {
                    if (bump > 0) {
                        std::memcpy(next, pinned, bump * sizeof(float));
                    }
                    (void)cudaFreeHost(pinned);
                }
                pinned = next;
                pinned_cap = n;
            }

            void copy_to(core::Tensor& dest, const float* src, size_t n, cudaStream_t stream) {
                if (n == 0) {
                    dest = {};
                    return;
                }
                ensure_pinned(bump + n);
                float* const slot = pinned + bump;
                bump += n;
                std::memcpy(slot, src, n * sizeof(float));
                if (!dest.is_valid() || dest.numel() < n) {
                    dest = core::Tensor::empty(
                        {n}, core::Device::CUDA, core::DataType::Float32);
                }
                if (dest.stream() != stream) {
                    dest.set_stream(stream);
                }
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    dest.ptr<float>(), slot, n * sizeof(float),
                    cudaMemcpyHostToDevice, stream));
            }
        };

        class MacroBinTuner {
        public:
            static constexpr uint32_t kMinBin = 16u;
            static constexpr uint32_t kMaxBin = 64u;
            static constexpr uint32_t kWarmupSteps = 12u;
            static constexpr uint32_t kRetunePeriod = 250u;
            static constexpr uint32_t kProbeHysteresisSteps = 20u;
            static constexpr uint32_t kSamplesPerCandidate = 5u;
            static constexpr uint32_t kMaxAttemptsPerCandidate = 8u;
            static constexpr uint32_t kMaxProbeMismatchSteps = 4u;
            static constexpr uint32_t kMaxRecordFailures = 2u;
            static constexpr uint32_t kMaxUnmatchedInferenceSkips = 16u;
            static constexpr float kSwitchImproveFactor = 0.94f;
            static constexpr size_t kRingSize = 4u;

            struct Plan {
                uint32_t tile_size = kMinBin;
                uint32_t max_auto_tile_size = kMaxBin;
                uint64_t token = 0;
                uint64_t scratch_gen_before = 0;
                bool track_events = false;
            };

            struct EnvMode {
                bool pinned = false;
                uint32_t bin_size = kMinBin;
            };

            [[nodiscard]] static EnvMode read_env_mode() noexcept {
                const auto value = core::environment::value("LFS_GSPLAT_BIN_SIZE");
                if (!value || value->empty() || *value == "auto") {
                    return EnvMode{.pinned = false, .bin_size = kMinBin};
                }
                if (*value == "16") {
                    return EnvMode{.pinned = true, .bin_size = 16u};
                }
                if (*value == "32") {
                    return EnvMode{.pinned = true, .bin_size = 32u};
                }
                if (*value == "64") {
                    return EnvMode{.pinned = true, .bin_size = 64u};
                }
                static thread_local bool warned_invalid = false;
                if (!warned_invalid) {
                    warned_invalid = true;
                    LOG_WARN("Ignoring unsupported LFS_GSPLAT_BIN_SIZE='{}' (expected 16, 32, 64, or auto)",
                             *value);
                }
                return EnvMode{.pinned = false, .bin_size = kMinBin};
            }

            [[nodiscard]] static bool bin_eligible(const uint32_t bin,
                                                   const uint32_t width,
                                                   const uint32_t height) noexcept {
                if (bin <= kMinBin) {
                    return true;
                }
                if (width == 0u || height == 0u) {
                    return false;
                }
                const uint64_t tw = (static_cast<uint64_t>(width) + bin - 1u) / bin;
                const uint64_t th = (static_cast<uint64_t>(height) + bin - 1u) / bin;
                return tw * th >= 2u;
            }

            [[nodiscard]] static uint32_t clamp_eligible_bin(uint32_t bin,
                                                             const uint32_t width,
                                                             const uint32_t height) noexcept {
                while (bin > kMinBin && !bin_eligible(bin, width, height)) {
                    bin /= 2u;
                }
                return std::max(bin, kMinBin);
            }

            [[nodiscard]] uint32_t active_bin_size() const noexcept {
                const EnvMode env = read_env_mode();
                return env.pinned ? env.bin_size : active_bin_;
            }

            [[nodiscard]] GsplatMacroBinTunerStats stats() const noexcept {
                return GsplatMacroBinTunerStats{
                    .active_bin = active_bin_size(),
                    .completed_steps = completed_steps_,
                    .completed_probes = completed_probes_,
                    .rollbacks = rollbacks_,
                    .pair_trims = pair_trims_,
                    .last_n_sort = last_n_sort_,
                    .probe_active = probe_active_,
                };
            }

            void reset() noexcept {
                for (auto& slot : ring_) {
                    slot.in_use = false;
                    slot.end_recorded = false;
                    slot.token = 0;
                    slot.probe_epoch = 0;
                }
                active_bin_ = kMinBin;
                completed_steps_ = 0;
                completed_probes_ = 0;
                rollbacks_ = 0;
                pair_trims_ = 0;
                last_n_sort_ = 0;
                steps_since_probe_ = 0;
                has_probed_once_ = false;
                probe_followup_ = false;
                active_overflow_seen_ = false;
                tuned_width_ = 0;
                tuned_height_ = 0;
                tuned_n_ = 0;
                tuned_channels_ = 0;
                probe_active_ = false;
                probe_abort_pending_ = false;
                probe_any_grew_ = false;
                probe_discarded_grew_ = false;
                reprobe_blocked_until_training_step_ = false;
                probe_count_ = 0;
                probe_cursor_ = 0;
                probe_mismatch_steps_ = 0;
                probe_record_failures_ = 0;
                probe_unmatched_skips_ = 0;
                ++probe_epoch_;
                pending_rollback_ = false;
                pending_pair_trim_ = false;
                pending_pair_trim_target_ = 0;
            }

            void release() noexcept {
                reset();
                for (auto& slot : ring_) {
                    destroy_event(slot.start_event);
                    destroy_event(slot.end_event);
                }
                events_initialized_ = false;
                events_available_ = false;
            }

            ~MacroBinTuner() { release(); }

            Plan begin_forward(const uint32_t width,
                               const uint32_t height,
                               const uint32_t n,
                               const uint32_t channels,
                               const cudaStream_t stream) {
                const EnvMode env = read_env_mode();
                // Any slot without an end event belongs to an inference-only
                // forward on this thread (TLS gsplat buffers are single-slot).
                discard_unmatched_slots(stream);
                if (probe_active_ && probe_abort_pending_) {
                    abort_probe(stream, /*rollback_trial=*/true);
                }
                harvest_completed(stream);

                if (env.pinned) {
                    if (probe_active_) {
                        abort_probe(stream, /*rollback_trial=*/true);
                    }
                    flush_pending_maintenance(stream);
                    return Plan{
                        .tile_size = env.bin_size,
                        .max_auto_tile_size = 0u,
                        .token = 0,
                        .scratch_gen_before = 0,
                        .track_events = false,
                    };
                }

                const uint32_t effective_bin = clamp_eligible_bin(active_bin_, width, height);
                flush_pending_maintenance(stream);

                if (n == 0u || width == 0u || height == 0u) {
                    return Plan{
                        .tile_size = effective_bin,
                        .max_auto_tile_size = kMaxBin,
                        .token = 0,
                        .scratch_gen_before = 0,
                        .track_events = false,
                    };
                }

                if (!probe_active_ && should_start_probe(width, height, n, channels)) {
                    start_probe(effective_bin, width, height, n, channels);
                }

                const uint64_t token = next_token_++;
                if (probe_active_) {
                    if (width == probe_width_ &&
                        height == probe_height_ &&
                        channels == probe_channels_) {
                        probe_mismatch_steps_ = 0;
                        const int cand_idx = select_next_candidate();
                        if (cand_idx >= 0) {
                            if (!ensure_events()) {
                                abort_probe(stream, /*rollback_trial=*/true);
                            } else if (Slot* const slot = acquire_slot()) {
                                if (cudaEventRecord(slot->start_event, stream) == cudaSuccess) {
                                    auto& cand = probe_candidates_[static_cast<size_t>(cand_idx)];
                                    const uint64_t scratch_gen =
                                        gsplat_lfs::snapshot_intersect_scratch().growth_generation;
                                    slot->in_use = true;
                                    slot->end_recorded = false;
                                    slot->token = token;
                                    slot->probe_epoch = probe_epoch_;
                                    slot->candidate_idx = cand_idx;
                                    slot->stream = stream;
                                    slot->scratch_gen_before = scratch_gen;
                                    slot->n_isects = 0;
                                    slot->grew_scratch = false;
                                    slot->overflowed = false;
                                    ++cand.in_flight;
                                    return Plan{
                                        .tile_size = cand.bin,
                                        .max_auto_tile_size = kMaxBin,
                                        .token = token,
                                        .scratch_gen_before = scratch_gen,
                                        .track_events = true,
                                    };
                                } else if (++probe_record_failures_ >= kMaxRecordFailures) {
                                    abort_probe(stream, /*rollback_trial=*/true);
                                }
                            }
                        }
                    } else if (++probe_mismatch_steps_ >= kMaxProbeMismatchSteps) {
                        abort_probe(stream, /*rollback_trial=*/true);
                    }
                }

                return Plan{
                    .tile_size = effective_bin,
                    .max_auto_tile_size = kMaxBin,
                    .token = token,
                    .scratch_gen_before = 0,
                    .track_events = false,
                };
            }

            void record_forward_outcome(const Plan& plan,
                                        const uint32_t actual_bin,
                                        const int64_t n_isects,
                                        const int32_t n_sort,
                                        const bool had_batches) noexcept {
                last_n_sort_ = n_sort;
                if (!plan.track_events || plan.token == 0) {
                    return;
                }
                Slot* const slot = find_open_slot(plan.token);
                if (!slot) {
                    return;
                }
                slot->n_isects = n_isects;
                const uint64_t gen_after =
                    gsplat_lfs::snapshot_intersect_scratch().growth_generation;
                if (gen_after != plan.scratch_gen_before) {
                    mark_slot_scratch_grew(*slot);
                }
                if (actual_bin != plan.tile_size || had_batches) {
                    // Deferred to harvest_completed() so inference-only forwards
                    // cannot bias training candidate selection.
                    slot->overflowed = true;
                }
            }

            void abort_forward(const uint64_t token) noexcept {
                if (token == 0) {
                    return;
                }
                Slot* const slot = find_open_slot(token);
                if (!slot) {
                    return;
                }
                const uint64_t gen_now =
                    gsplat_lfs::snapshot_intersect_scratch().growth_generation;
                if (gen_now != slot->scratch_gen_before) {
                    mark_slot_scratch_grew(*slot);
                }
                if (probe_active_ && slot->probe_epoch == probe_epoch_) {
                    if (slot->grew_scratch) {
                        probe_discarded_grew_ = true;
                    }
                    if (slot->candidate_idx >= 0 && slot->candidate_idx < probe_count_) {
                        auto& cand = probe_candidates_[static_cast<size_t>(slot->candidate_idx)];
                        if (cand.in_flight > 0u) {
                            --cand.in_flight;
                        }
                        ++cand.completed_attempts;
                    }
                }
                slot->in_use = false;
                slot->end_recorded = false;
                slot->token = 0;
            }

            void end_backward(const GsplatRasterizeContext& ctx,
                              const cudaStream_t stream,
                              const uint64_t scratch_gen_before_bwd) noexcept {
                const EnvMode env = read_env_mode();
                if (env.pinned || ctx.tuner_token == 0) {
                    return;
                }

                ++completed_steps_;
                ++steps_since_probe_;
                reprobe_blocked_until_training_step_ = false;

                if (Slot* const slot = find_open_slot(ctx.tuner_token)) {
                    probe_unmatched_skips_ = 0;
                    if (slot->stream == stream) {
                        const uint64_t gen_after =
                            gsplat_lfs::snapshot_intersect_scratch().growth_generation;
                        if (gen_after != slot->scratch_gen_before ||
                            gen_after != scratch_gen_before_bwd) {
                            mark_slot_scratch_grew(*slot);
                        }
                        if (cudaEventRecord(slot->end_event, stream) == cudaSuccess) {
                            probe_record_failures_ = 0;
                            slot->end_recorded = true;
                            return;
                        }
                        if (++probe_record_failures_ >= kMaxRecordFailures) {
                            probe_abort_pending_ = true;
                        }
                    }
                    // Stream mismatch or event record failure: retire slot cleanly.
                    abort_forward(ctx.tuner_token);
                    return;
                }

                // Non-probe steady-state step: note overflow so the next eligible
                // boundary can evaluate coarser bins.
                if (!probe_active_ &&
                    ((ctx.tuner_requested_tile_size != 0u &&
                      ctx.tile_size != ctx.tuner_requested_tile_size) ||
                     !ctx.batches.empty())) {
                    active_overflow_seen_ = true;
                }
            }

        private:
            struct Candidate {
                uint32_t bin = kMinBin;
                uint32_t completed_attempts = 0;
                uint32_t in_flight = 0;
                uint32_t clean_count = 0;
                int64_t max_pairs = 0;
                std::array<float, kSamplesPerCandidate> samples_ms{};
                bool grew_scratch = false;
                bool overflowed = false;
            };

            struct Slot {
                cudaEvent_t start_event = nullptr;
                cudaEvent_t end_event = nullptr;
                cudaStream_t stream = nullptr;
                uint64_t token = 0;
                uint64_t probe_epoch = 0;
                uint64_t scratch_gen_before = 0;
                int64_t n_isects = 0;
                int candidate_idx = -1;
                bool in_use = false;
                bool end_recorded = false;
                bool grew_scratch = false;
                bool overflowed = false;
            };

            static void destroy_event(cudaEvent_t& event) noexcept {
                cudaEvent_t handle = std::exchange(event, nullptr);
                if (!handle || core::gpu_process_teardown_started()) {
                    return;
                }
                const cudaError_t status = cudaEventDestroy(handle);
                if (status != cudaSuccess && status != cudaErrorCudartUnloading) {
                    core::ensure_cuda_success(
                        status, "cudaEventDestroy(gsplat macro-bin tuner)", {},
                        LFS_SOURCE_SITE_CURRENT(),
                        core::CudaFailureDisposition::LogOnlyNoLatch);
                }
            }

            void mark_slot_scratch_grew(Slot& slot) noexcept {
                slot.grew_scratch = true;
                if (probe_active_ && slot.probe_epoch == probe_epoch_) {
                    probe_any_grew_ = true;
                    if (slot.candidate_idx >= 0 && slot.candidate_idx < probe_count_) {
                        probe_candidates_[static_cast<size_t>(slot.candidate_idx)].grew_scratch = true;
                    }
                }
            }

            bool ensure_events() noexcept {
                if (events_initialized_) {
                    return events_available_;
                }
                events_initialized_ = true;
                events_available_ = true;
                for (auto& slot : ring_) {
                    if (cudaEventCreate(&slot.start_event) != cudaSuccess ||
                        cudaEventCreate(&slot.end_event) != cudaSuccess) {
                        events_available_ = false;
                        break;
                    }
                }
                if (!events_available_) {
                    for (auto& slot : ring_) {
                        destroy_event(slot.start_event);
                        destroy_event(slot.end_event);
                    }
                }
                return events_available_;
            }

            Slot* find_open_slot(const uint64_t token) noexcept {
                for (auto& slot : ring_) {
                    if (slot.in_use && !slot.end_recorded && slot.token == token) {
                        return &slot;
                    }
                }
                return nullptr;
            }

            Slot* acquire_slot() noexcept {
                for (auto& slot : ring_) {
                    if (!slot.in_use) {
                        return &slot;
                    }
                }
                return nullptr;
            }

            void discard_unmatched_slots(const cudaStream_t stream) {
                bool discarded_probe_slot = false;
                for (auto& slot : ring_) {
                    if (!slot.in_use || slot.end_recorded) {
                        continue;
                    }
                    const uint64_t gen_now =
                        gsplat_lfs::snapshot_intersect_scratch().growth_generation;
                    if (gen_now != slot.scratch_gen_before) {
                        mark_slot_scratch_grew(slot);
                    }
                    if (probe_active_ && slot.probe_epoch == probe_epoch_) {
                        if (slot.grew_scratch) {
                            probe_discarded_grew_ = true;
                        }
                        if (slot.candidate_idx >= 0 && slot.candidate_idx < probe_count_) {
                            auto& cand = probe_candidates_[static_cast<size_t>(slot.candidate_idx)];
                            if (cand.in_flight > 0u) {
                                --cand.in_flight;
                            }
                            discarded_probe_slot = true;
                        }
                    }
                    slot.in_use = false;
                    slot.token = 0;
                }
                if (discarded_probe_slot && probe_active_ &&
                    ++probe_unmatched_skips_ >= kMaxUnmatchedInferenceSkips) {
                    abort_probe(stream, /*rollback_trial=*/true);
                }
            }

            void harvest_completed(const cudaStream_t stream) {
                for (auto& slot : ring_) {
                    if (!slot.in_use || !slot.end_recorded) {
                        continue;
                    }
                    const cudaError_t status = cudaEventQuery(slot.end_event);
                    if (status == cudaErrorNotReady) {
                        continue;
                    }
                    float elapsed_ms = -1.0f;
                    const bool ok =
                        (status == cudaSuccess) &&
                        (cudaEventElapsedTime(&elapsed_ms, slot.start_event, slot.end_event) == cudaSuccess) &&
                        std::isfinite(elapsed_ms) && elapsed_ms >= 0.0f;

                    if (probe_active_ && slot.probe_epoch == probe_epoch_ &&
                        slot.candidate_idx >= 0 && slot.candidate_idx < probe_count_) {
                        auto& cand = probe_candidates_[static_cast<size_t>(slot.candidate_idx)];
                        if (cand.in_flight > 0u) {
                            --cand.in_flight;
                        }
                        ++cand.completed_attempts;
                        if (slot.grew_scratch) {
                            cand.grew_scratch = true;
                            probe_any_grew_ = true;
                            if (!ok) {
                                probe_discarded_grew_ = true;
                            }
                        }
                        if (slot.overflowed) {
                            cand.overflowed = true;
                        }
                        if (slot.n_isects > cand.max_pairs) {
                            cand.max_pairs = slot.n_isects;
                        }
                        if (ok && !slot.grew_scratch && cand.clean_count < kSamplesPerCandidate) {
                            cand.samples_ms[cand.clean_count++] = elapsed_ms;
                        }
                    }

                    slot.in_use = false;
                    slot.end_recorded = false;
                    slot.token = 0;
                }

                if (probe_active_ && probe_is_resolved()) {
                    finalize_probe(stream);
                }
            }

            [[nodiscard]] bool should_start_probe(const uint32_t width,
                                                  const uint32_t height,
                                                  const uint32_t n,
                                                  const uint32_t channels) const noexcept {
                if (events_initialized_ && !events_available_) {
                    return false;
                }
                if (reprobe_blocked_until_training_step_) {
                    return false;
                }
                if (completed_steps_ < kWarmupSteps) {
                    return false;
                }
                if (!bin_eligible(32u, width, height)) {
                    return false;
                }
                if (!has_probed_once_) {
                    return true;
                }
                if (steps_since_probe_ < kProbeHysteresisSteps) {
                    return false;
                }
                if (probe_followup_ || active_overflow_seen_) {
                    return true;
                }
                if (steps_since_probe_ >= kRetunePeriod) {
                    return true;
                }
                if (width != tuned_width_ || height != tuned_height_ || channels != tuned_channels_) {
                    return true;
                }
                const uint32_t diff_n = (n > tuned_n_) ? (n - tuned_n_) : (tuned_n_ - n);
                const uint32_t threshold_n = std::max<uint32_t>(1u, tuned_n_ / 4u);
                return diff_n >= threshold_n;
            }

            void start_probe(const uint32_t baseline_bin,
                             const uint32_t width,
                             const uint32_t height,
                             const uint32_t n,
                             const uint32_t channels) noexcept {
                probe_candidates_ = {};
                probe_count_ = 0;

                auto push_candidate = [&](const uint32_t bin) {
                    if (!bin_eligible(bin, width, height)) {
                        return;
                    }
                    for (int i = 0; i < probe_count_; ++i) {
                        if (probe_candidates_[static_cast<size_t>(i)].bin == bin) {
                            return;
                        }
                    }
                    probe_candidates_[static_cast<size_t>(probe_count_++)].bin = bin;
                };

                // Candidate 0 is always the currently effective bin; add immediate neighbors.
                push_candidate(baseline_bin);
                if (baseline_bin == 16u) {
                    push_candidate(32u);
                    if (active_overflow_seen_) {
                        push_candidate(64u);
                    }
                } else if (baseline_bin == 32u) {
                    push_candidate(16u);
                    push_candidate(64u);
                } else {
                    push_candidate(32u);
                }

                if (probe_count_ < 2) {
                    return;
                }

                probe_active_ = true;
                probe_abort_pending_ = false;
                probe_any_grew_ = false;
                probe_discarded_grew_ = false;
                probe_cursor_ = 0;
                probe_mismatch_steps_ = 0;
                probe_record_failures_ = 0;
                probe_unmatched_skips_ = 0;
                ++probe_epoch_;
                probe_width_ = width;
                probe_height_ = height;
                probe_n_ = n;
                probe_channels_ = channels;
                probe_baseline_snapshot_ = gsplat_lfs::snapshot_intersect_scratch();
            }

            [[nodiscard]] int select_next_candidate() noexcept {
                for (int step = 0; step < probe_count_; ++step) {
                    const int idx = (probe_cursor_ + step) % probe_count_;
                    const auto& cand = probe_candidates_[static_cast<size_t>(idx)];
                    const uint32_t total_scheduled = cand.completed_attempts + cand.in_flight;
                    if (cand.clean_count + cand.in_flight < kSamplesPerCandidate &&
                        total_scheduled < kMaxAttemptsPerCandidate) {
                        probe_cursor_ = (idx + 1) % probe_count_;
                        return idx;
                    }
                }
                return -1;
            }

            [[nodiscard]] bool probe_is_resolved() const noexcept {
                for (int i = 0; i < probe_count_; ++i) {
                    const auto& cand = probe_candidates_[static_cast<size_t>(i)];
                    if (cand.in_flight > 0u) {
                        return false;
                    }
                    if (cand.clean_count < kSamplesPerCandidate &&
                        cand.completed_attempts < kMaxAttemptsPerCandidate) {
                        return false;
                    }
                }
                return true;
            }

            [[nodiscard]] static float trimmed_mean_ms(const Candidate& cand) noexcept {
                std::array<float, kSamplesPerCandidate> sorted = cand.samples_ms;
                std::sort(sorted.begin(), sorted.begin() + cand.clean_count);
                const uint32_t keep = (cand.clean_count >= 3u) ? (cand.clean_count - 1u) : cand.clean_count;
                float sum = 0.0f;
                for (uint32_t i = 0; i < keep; ++i) {
                    sum += sorted[i];
                }
                return sum / static_cast<float>(keep);
            }

            void finalize_probe(const cudaStream_t stream) {
                const uint32_t prev_bin = active_bin_;
                int winner_idx = 0;

                bool have_all_scores = true;
                std::array<float, 3> scores{};
                for (int i = 0; i < probe_count_; ++i) {
                    const auto& cand = probe_candidates_[static_cast<size_t>(i)];
                    if (cand.clean_count < 2u) {
                        have_all_scores = false;
                        break;
                    }
                    scores[static_cast<size_t>(i)] = trimmed_mean_ms(cand);
                }

                if (!have_all_scores) {
                    abort_probe(stream, /*rollback_trial=*/true);
                    return;
                }

                const bool active_overflowed = probe_candidates_[0].overflowed;
                int best_non_overflow = -1;
                int best_any = 0;
                for (int i = 0; i < probe_count_; ++i) {
                    const auto& cand = probe_candidates_[static_cast<size_t>(i)];
                    if (scores[static_cast<size_t>(i)] < scores[static_cast<size_t>(best_any)]) {
                        best_any = i;
                    }
                    if (!cand.overflowed &&
                        (best_non_overflow < 0 ||
                         scores[static_cast<size_t>(i)] <
                             scores[static_cast<size_t>(best_non_overflow)])) {
                        best_non_overflow = i;
                    }
                }

                if (active_overflowed && best_non_overflow > 0) {
                    winner_idx = best_non_overflow;
                } else {
                    const int best_idx = (best_non_overflow >= 0) ? best_non_overflow : best_any;
                    if (best_idx != 0 &&
                        scores[static_cast<size_t>(best_idx)] <=
                            scores[0] * kSwitchImproveFactor) {
                        winner_idx = best_idx;
                    }
                }

                const auto& winner_cand = probe_candidates_[static_cast<size_t>(winner_idx)];
                const uint32_t winner_bin = winner_cand.bin;

                // Roll back VMM/CUB scratch if any rejected candidate or discarded
                // (inference/failed) sample expanded scratch during the probe so
                // trial probing retains zero VRAM bloat.
                bool needs_rollback = probe_discarded_grew_;
                if (!needs_rollback) {
                    for (int i = 0; i < probe_count_; ++i) {
                        const auto& cand = probe_candidates_[static_cast<size_t>(i)];
                        if (cand.grew_scratch && i != winner_idx) {
                            needs_rollback = true;
                            break;
                        }
                    }
                }

                active_bin_ = winner_bin;
                has_probed_once_ = true;
                ++completed_probes_;
                tuned_width_ = probe_width_;
                tuned_height_ = probe_height_;
                tuned_n_ = probe_n_;
                tuned_channels_ = probe_channels_;
                steps_since_probe_ = 0;
                active_overflow_seen_ = false;
                probe_followup_ = (prev_bin == 16u && winner_bin == 32u &&
                                   bin_eligible(64u, probe_width_, probe_height_));

                const int64_t winner_max_pairs = winner_cand.max_pairs;
                probe_active_ = false;
                probe_abort_pending_ = false;
                probe_any_grew_ = false;
                probe_discarded_grew_ = false;
                probe_count_ = 0;
                ++probe_epoch_;

                if (needs_rollback) {
                    pending_rollback_ = true;
                    pending_rollback_snapshot_ = probe_baseline_snapshot_;
                }
                if (winner_bin > prev_bin && winner_max_pairs > 0) {
                    const size_t target = static_cast<size_t>(winner_max_pairs);
                    pending_pair_trim_ = true;
                    pending_pair_trim_target_ = target + target / 8u;
                }
                flush_pending_maintenance(stream);
            }

            void abort_probe(const cudaStream_t stream, const bool rollback_trial) {
                bool any_grew = probe_any_grew_;
                if (!any_grew) {
                    for (int i = 0; i < probe_count_; ++i) {
                        if (probe_candidates_[static_cast<size_t>(i)].grew_scratch) {
                            any_grew = true;
                            break;
                        }
                    }
                }
                probe_active_ = false;
                probe_abort_pending_ = false;
                probe_any_grew_ = false;
                probe_discarded_grew_ = false;
                reprobe_blocked_until_training_step_ = true;
                probe_count_ = 0;
                ++probe_epoch_;
                if (rollback_trial && any_grew) {
                    pending_rollback_ = true;
                    pending_rollback_snapshot_ = probe_baseline_snapshot_;
                    flush_pending_maintenance(stream);
                }
            }

            void flush_pending_maintenance(const cudaStream_t stream) {
                if (pending_rollback_) {
                    const bool reclaimed =
                        gsplat_lfs::rollback_intersect_scratch(pending_rollback_snapshot_, stream);
                    pending_rollback_ = false;
                    if (reclaimed) {
                        ++rollbacks_;
                    }
                }
                if (pending_pair_trim_) {
                    const bool reclaimed =
                        gsplat_lfs::trim_intersect_scratch_to_pairs(pending_pair_trim_target_, stream);
                    pending_pair_trim_ = false;
                    pending_pair_trim_target_ = 0;
                    if (reclaimed) {
                        ++pair_trims_;
                    }
                }
            }

            std::array<Slot, kRingSize> ring_{};
            bool events_initialized_ = false;
            bool events_available_ = false;

            uint32_t active_bin_ = kMinBin;
            uint64_t next_token_ = 1;
            uint64_t completed_steps_ = 0;
            uint64_t completed_probes_ = 0;
            uint64_t rollbacks_ = 0;
            uint64_t pair_trims_ = 0;
            int32_t last_n_sort_ = 0;
            uint64_t steps_since_probe_ = 0;
            bool has_probed_once_ = false;
            bool probe_followup_ = false;
            bool active_overflow_seen_ = false;

            uint32_t tuned_width_ = 0;
            uint32_t tuned_height_ = 0;
            uint32_t tuned_n_ = 0;
            uint32_t tuned_channels_ = 0;

            bool probe_active_ = false;
            bool probe_abort_pending_ = false;
            bool probe_any_grew_ = false;
            bool probe_discarded_grew_ = false;
            bool reprobe_blocked_until_training_step_ = false;
            int probe_count_ = 0;
            int probe_cursor_ = 0;
            uint32_t probe_mismatch_steps_ = 0;
            uint32_t probe_record_failures_ = 0;
            uint32_t probe_unmatched_skips_ = 0;
            uint64_t probe_epoch_ = 0;
            uint32_t probe_width_ = 0;
            uint32_t probe_height_ = 0;
            uint32_t probe_n_ = 0;
            uint32_t probe_channels_ = 0;
            std::array<Candidate, 3> probe_candidates_{};
            gsplat_lfs::IntersectScratchSnapshot probe_baseline_snapshot_{};

            bool pending_rollback_ = false;
            gsplat_lfs::IntersectScratchSnapshot pending_rollback_snapshot_{};
            bool pending_pair_trim_ = false;
            size_t pending_pair_trim_target_ = 0;
        };

        [[nodiscard]] ::ShutterType to_gsplat_shutter_type(const core::ShutterType type) noexcept {
            switch (type) {
            case core::ShutterType::ROLLING_TOP_TO_BOTTOM:
                return ShutterType::ROLLING_TOP_TO_BOTTOM;
            case core::ShutterType::ROLLING_LEFT_TO_RIGHT:
                return ShutterType::ROLLING_LEFT_TO_RIGHT;
            case core::ShutterType::ROLLING_BOTTOM_TO_TOP:
                return ShutterType::ROLLING_BOTTOM_TO_TOP;
            case core::ShutterType::ROLLING_RIGHT_TO_LEFT:
                return ShutterType::ROLLING_RIGHT_TO_LEFT;
            case core::ShutterType::GLOBAL:
            default:
                return ShutterType::GLOBAL;
            }
        }

        struct GsplatThreadLocalCaches {
            struct ActiveRollingShutter {
                uint64_t frame_id = 0;
                const float* viewmat0 = nullptr;
                const float* viewmat1 = nullptr;
                ::ShutterType rs_type = ShutterType::GLOBAL;
            };
            static constexpr size_t kRollingShutterRingSize = 8u;

            PinnedDeviceFloats staging;
            MacroBinTuner macro_bin_tuner;
            core::Tensor K;
            core::Tensor radial;
            core::Tensor tangential;
            core::Tensor thin_prism;
            core::Tensor image_chw;
            core::Tensor alpha_chw;
            core::Tensor depth_chw;
            core::Tensor camera_rays;
            core::Tensor geometry_bg;
            std::array<ActiveRollingShutter, kRollingShutterRingSize> rolling_shutter_frames{};
            size_t rolling_shutter_cursor = 0u;

            void record_rolling_shutter(const uint64_t frame_id,
                                        const float* viewmat0,
                                        const float* viewmat1,
                                        const ::ShutterType rs_type) noexcept {
                for (auto& slot : rolling_shutter_frames) {
                    if (slot.frame_id == frame_id) {
                        slot = {frame_id, viewmat0, viewmat1, rs_type};
                        return;
                    }
                }
                rolling_shutter_frames[rolling_shutter_cursor] = {frame_id, viewmat0, viewmat1, rs_type};
                rolling_shutter_cursor = (rolling_shutter_cursor + 1u) % kRollingShutterRingSize;
            }

            [[nodiscard]] ActiveRollingShutter take_rolling_shutter(const uint64_t frame_id,
                                                                    const float* fallback_viewmat) noexcept {
                for (auto& slot : rolling_shutter_frames) {
                    // Frame zero is valid and also the default ID of an empty slot.
                    if (slot.viewmat0 != nullptr && slot.frame_id == frame_id) {
                        const ActiveRollingShutter found = slot;
                        slot = {};
                        return found;
                    }
                }
                return ActiveRollingShutter{frame_id, fallback_viewmat, nullptr, ShutterType::GLOBAL};
            }

            void clear_rolling_shutter(const uint64_t frame_id) noexcept {
                for (auto& slot : rolling_shutter_frames) {
                    if (slot.frame_id == frame_id)
                        slot = {};
                }
            }
        };

        thread_local GsplatThreadLocalCaches gsplat_thread_caches;

        struct GsplatLossScratchState {
            gsplat_lfs::DeadSortScratch scratch{};
            std::array<size_t, 4> cursors{};
            uint64_t frame_id = 0;

            char* allocate(const size_t raw_size) {
                if (raw_size == 0u) {
                    return nullptr;
                }
                constexpr size_t kAlign = 256u;
                if (raw_size > std::numeric_limits<size_t>::max() - (kAlign - 1u)) {
                    return nullptr;
                }
                const size_t size = (raw_size + (kAlign - 1u)) & ~(kAlign - 1u);
                for (size_t i = 0; i < scratch.count; ++i) {
                    const size_t avail =
                        scratch.regions[i].bytes > cursors[i] ? (scratch.regions[i].bytes - cursors[i]) : 0u;
                    if (size <= avail) {
                        char* const ptr = scratch.regions[i].data + cursors[i];
                        cursors[i] += size;
                        return ptr;
                    }
                }
                // Overflow fallback to the active forward arena frame (e.g. tiny scenes whose
                // VMM pair buffers are smaller than a full-res loss buffer) so callers never
                // encounter false OOMs and storage frees cleanly on arena.end_frame.
                auto& arena = core::GlobalArenaManager::instance().get_arena();
                auto fallback = arena.get_allocator(frame_id, "gsplat.loss_phase");
                return fallback(size);
            }
        };
    } // namespace

    std::function<char*(size_t)> gsplat_begin_loss_phase(const GsplatRasterizeContext& ctx) {
        const cudaStream_t stream = ctx.stream
                                        ? ctx.stream
                                        : (core::getCurrentCUDAStream()
                                               ? core::getCurrentCUDAStream()
                                               : ctx.means.stream());
        auto state = std::make_shared<GsplatLossScratchState>();
        state->scratch = gsplat_lfs::gsplat_dead_sort_scratch(ctx.flatten_ids_ptr);
        state->frame_id = ctx.frame_id;
        if (state->scratch.count > 0u) {
            gsplat_lfs::record_intersect_scratch_use(stream);
        }
        return [state = std::move(state)](const size_t size) -> char* {
            return state->allocate(size);
        };
    }

    size_t gsplat_loss_phase_available_bytes(const GsplatRasterizeContext& ctx) noexcept {
        const auto scratch = gsplat_lfs::gsplat_dead_sort_scratch(ctx.flatten_ids_ptr);
        return scratch.count > 0u ? scratch.regions[0].bytes : 0u;
    }

    std::expected<std::pair<RenderOutput, GsplatRasterizeContext>, std::string> gsplat_rasterize_forward(
        core::Camera& viewpoint_camera,
        core::SplatData& gaussian_model,
        core::Tensor& bg_color,
        int tile_x_offset,
        int tile_y_offset,
        int tile_width,
        int tile_height,
        float scaling_modifier,
        bool mip_filter,
        GsplatRenderMode render_mode,
        bool use_gut,
        const core::Tensor& bg_image,
        const GsplatTemporalSample* temporal,
        bool surface_depth,
        int render_width,
        int render_height) {
        if (scaling_modifier != 1.0f)
            return std::unexpected(std::format("gsplat rasterization supports only scaling_modifier == 1, got {}", scaling_modifier));

        // Begin arena frame for memory allocation
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        uint64_t frame_id = arena.begin_frame(core::getCurrentCUDAStream());
        auto arena_allocator = arena.get_allocator(frame_id, "gsplat.forward");
        uint64_t tuner_token = 0;
        try {

            // Full image dimensions (optional coarse-resolution override when > 0)
            const int cam_image_height = viewpoint_camera.image_height();
            const int cam_image_width = viewpoint_camera.image_width();
            const uint32_t full_image_height =
                (render_height > 0) ? static_cast<uint32_t>(render_height)
                                    : static_cast<uint32_t>(cam_image_height);
            const uint32_t full_image_width =
                (render_width > 0) ? static_cast<uint32_t>(render_width)
                                   : static_cast<uint32_t>(cam_image_width);

            // Render dimensions (0 = full image)
            const uint32_t image_width = (tile_width > 0) ? static_cast<uint32_t>(tile_width) : full_image_width;
            const uint32_t image_height = (tile_height > 0) ? static_cast<uint32_t>(tile_height) : full_image_height;

            const float* viewmat_ptr = viewpoint_camera.world_view_transform_ptr();
            const bool has_rolling_shutter =
                viewpoint_camera.has_rolling_shutter() &&
                viewpoint_camera.world_view_transform_start_ptr() != nullptr &&
                viewpoint_camera.world_view_transform_end_ptr() != nullptr;
            const ::ShutterType rs_type = has_rolling_shutter
                                              ? to_gsplat_shutter_type(viewpoint_camera.shutter_type())
                                              : ShutterType::GLOBAL;
            const float* const viewmat0_ptr =
                has_rolling_shutter ? viewpoint_camera.world_view_transform_start_ptr() : viewmat_ptr;
            const float* const viewmat1_ptr =
                has_rolling_shutter ? viewpoint_camera.world_view_transform_end_ptr() : nullptr;

            // Prepared undistortion already supplies pinhole intrinsics and undistorted images.
            // Ignore the retained camera model and coefficients to avoid applying distortion twice.
            const bool undistorted = viewpoint_camera.is_undistort_prepared();
            const ::CameraModelType camera_model = undistorted ? CameraModelType::PINHOLE : static_cast<::CameraModelType>(static_cast<int>(viewpoint_camera.camera_model_type()));

            // Build K directly from intrinsics to avoid extra CUDA->CPU->CUDA roundtrips.
            auto [fx, fy, cx, cy] = viewpoint_camera.get_intrinsics();
            if (render_width > 0 && cam_image_width > 0 && render_width != cam_image_width) {
                const float sx = static_cast<float>(render_width) / static_cast<float>(cam_image_width);
                fx *= sx;
                cx *= sx;
            }
            if (render_height > 0 && cam_image_height > 0 && render_height != cam_image_height) {
                const float sy = static_cast<float>(render_height) / static_cast<float>(cam_image_height);
                fy *= sy;
                cy *= sy;
            }
            float k00 = fx;
            float k11 = fy;
            float k02 = cx - static_cast<float>(tile_x_offset);
            float k12 = cy - static_cast<float>(tile_y_offset);

            // For equirectangular cameras in tile mode, encode tile info in K matrix.
            // The CUDA kernels read these values as:
            //   K[0][0] (focal_length.x) = full_image_width
            //   K[1][1] (focal_length.y) = full_image_height
            //   K[0][2] (principal_point.x) = tile_x_offset
            //   K[1][2] (principal_point.y) = tile_y_offset
            if (camera_model == CameraModelType::EQUIRECTANGULAR) {
                k00 = static_cast<float>(full_image_width);
                k11 = static_cast<float>(full_image_height);
                k02 = static_cast<float>(tile_x_offset);
                k12 = static_cast<float>(tile_y_offset);
            }

            core::Tensor K_tensor;

            // Raw parameters: kernels apply sigmoid/exp/normalize internally.
            auto ensure_contiguous = [](core::Tensor t) -> core::Tensor {
                return t.is_contiguous() ? t : t.contiguous();
            };
            auto means = ensure_contiguous(gaussian_model.get_means());
            auto opacities = ensure_contiguous(gaussian_model.opacity_raw());
            auto scales = ensure_contiguous(gaussian_model.scaling_raw());
            auto quats = ensure_contiguous(gaussian_model.rotation_raw());
            auto sh0 = ensure_contiguous(gaussian_model.sh0());
            auto shN = ensure_contiguous(gaussian_model.shN());
            const uint32_t sh_degree = static_cast<uint32_t>(gaussian_model.get_active_sh_degree());
            const uint32_t sh_layout_degree =
                static_cast<uint32_t>(gaussian_model.get_max_sh_degree());

            // Squeeze opacities if needed
            if (opacities.ndim() == 2 && opacities.shape()[1] == 1) {
                opacities = opacities.squeeze(-1);
                if (!opacities.is_contiguous()) {
                    opacities = opacities.contiguous();
                }
            }

            core::pin_operands({&means, &opacities, &scales, &quats, &sh0, &shN});

            // Current-stream-first (the caller's guard), tensor stream as
            // fallback — matches the lib-wide rule and the begin_frame stream,
            // so a metrics-thread render lands its kernels and consumers on the
            // same stream as the arena frame.
            const cudaStream_t fwd_stream = core::getCurrentCUDAStream()
                                                ? core::getCurrentCUDAStream()
                                                : means.stream();

            TemporalRasterTensors canonical;
            if (temporal) {
                canonical = {means, quats, opacities};
                auto pose = temporal_forward_pose(means, quats, opacities, *temporal, fwd_stream);
                means = std::move(pose.means);
                quats = std::move(pose.rotations);
                opacities = std::move(pose.logits);
            }

            const std::array<float, 9> K_host = {
                k00, 0.0f, k02,
                0.0f, k11, k12,
                0.0f, 0.0f, 1.0f};
            gsplat_thread_caches.staging.begin_frame();
            gsplat_thread_caches.staging.copy_to(
                gsplat_thread_caches.K, K_host.data(), 9, fwd_stream);
            K_tensor = gsplat_thread_caches.K;

            // Get raw pointers
            const float* means_ptr = means.ptr<float>();
            const float* opacities_ptr = opacities.ptr<float>();
            const float* scales_ptr = scales.ptr<float>();
            const float* quats_ptr = quats.ptr<float>();
            const float* sh0_ptr = sh0.ptr<float>();
            const float* shN_ptr = nullptr;
            const float* sh_value_bounds = nullptr;
            if (sh_degree > 0 && shN.is_valid() && shN.numel() > 0) {
                if (gaussian_model.shN_value_quantized() &&
                    gaussian_model.shN_value_bounds().is_valid()) {
                    const auto q16 = core::resolve_q16_bind_ptrs(gaussian_model);
                    shN_ptr = q16.codes;
                    sh_value_bounds = q16.bounds;
                } else {
                    if (shN.dtype() != core::DataType::Float32) {
                        LOG_ERROR(
                            "gsplat SH-rest requires Float32 or valid q16 codes+bounds; "
                            "refusing to reinterpret non-Float32 storage");
                        throw std::runtime_error(
                            "gsplat_rasterize_forward: unsupported SH-rest storage; "
                            "expected Float32 or valid q16 codes+bounds");
                    }
                    shN_ptr = shN.ptr<float>();
                }
            }

            // Background color and image pointers
            // bg_color and bg_image are mutually exclusive - use one or the other
            const bool use_bg_image = bg_image.is_valid() && !bg_image.is_empty();
            // The kernels read the background with the strides of the rendered region.
            if (use_bg_image &&
                (bg_image.ndim() != 3 || bg_image.shape()[0] != 3 || bg_image.shape()[1] != image_height ||
                 bg_image.shape()[2] != image_width)) {
                throw std::runtime_error(std::format(
                    "gsplat_rasterize_forward: background image {} does not match the {}x{} render",
                    bg_image.shape().str(), image_width, image_height));
            }
            const float* bg_color_ptr = nullptr;
            const float* bg_image_ptr = nullptr;

            if (use_bg_image) {
                // Use per-pixel background image - passed directly to gsplat kernel
                core::pin_operands({&bg_image});
                bg_image_ptr = bg_image.ptr<float>();
            } else if (bg_color.is_valid() && bg_color.numel() > 0) {
                core::pin_operands({&bg_color});
                bg_color_ptr = bg_color.ptr<float>();
            }

            // Settings
            const float eps2d = mip_filter ? kMipFilterDilation : kSplatDilation;
            constexpr float near_plane = 0.01f;
            constexpr float far_plane = 10000.0f;
            constexpr float radius_clip = 0.0f;
            const bool calc_compensations = mip_filter;
            const float* K_ptr = K_tensor.ptr<float>();

            // Distortion coefficients. CPU tensors are uploaded through the
            // persistent pinned staging (distinct slots from K). Device tensors
            // are reused as-is.
            const core::Tensor radial_dist = viewpoint_camera.radial_distortion();
            const core::Tensor tangential_dist = viewpoint_camera.tangential_distortion();
            core::Tensor radial_cuda, tangential_cuda, thin_prism_cuda;
            const float* radial_ptr = nullptr;
            const float* tangential_ptr = nullptr;
            const float* thin_prism_ptr = nullptr;

            // Key of the cached camera-space rays. Coefficients that already live on the device
            // would need a synchronizing read back, so such cameras are not cached.
            gsplat_lfs::CameraRayCacheKey ray_key{
                .model = camera_model,
                .width = image_width,
                .height = image_height,
                .k_bits = {std::bit_cast<uint32_t>(k00), std::bit_cast<uint32_t>(k11),
                           std::bit_cast<uint32_t>(k02), std::bit_cast<uint32_t>(k12)}};
            bool can_cache_camera_rays = true;

            // key_bits receives the uploaded coefficients, one per uploaded float.
            auto upload_fixed_dist = [&](const core::Tensor& src, core::Tensor& dest,
                                         const std::span<uint32_t> key_bits, uint8_t& key_present) {
                const size_t fixed_size = key_bits.size();
                if (!src.is_valid() || src.numel() == 0) {
                    dest = {};
                    return;
                }
                if (src.ndim() != 1 || src.dtype() != core::DataType::Float32 ||
                    src.numel() > fixed_size) {
                    throw std::runtime_error("Invalid camera distortion coefficient tensor");
                }
                const size_t copy_n = src.numel();
                key_present = 1;
                if (src.device() != core::Device::CPU) {
                    can_cache_camera_rays = false;
                }
                if (src.device() == core::Device::CUDA) {
                    core::Tensor src_contig = src.is_contiguous() ? src : src.contiguous();
                    src_contig.sync_to_stream(fwd_stream);
                    if (copy_n == fixed_size) {
                        dest = src_contig;
                        if (dest.stream() != fwd_stream) {
                            dest.set_stream(fwd_stream);
                        }
                        return;
                    }
                    // Pad short CUDA distortion vectors directly on GPU to avoid a per-iter D2H sync.
                    if (!dest.is_valid() || dest.numel() < fixed_size) {
                        dest = core::Tensor::empty(
                            {fixed_size}, core::Device::CUDA, core::DataType::Float32);
                    }
                    if (dest.stream() != fwd_stream) {
                        dest.set_stream(fwd_stream);
                    }
                    LFS_CUDA_CHECK(cudaMemsetAsync(
                        dest.ptr<float>(), 0, fixed_size * sizeof(float), fwd_stream));
                    LFS_CUDA_CHECK(cudaMemcpyAsync(
                        dest.ptr<float>(), src_contig.ptr<float>(),
                        copy_n * sizeof(float), cudaMemcpyDeviceToDevice, fwd_stream));
                    return;
                }
                core::Tensor host = src;
                if (!host.is_contiguous()) {
                    host = host.contiguous();
                }
                std::array<float, 6> padded{};
                std::memcpy(padded.data(), host.ptr<float>(), copy_n * sizeof(float));
                std::memcpy(key_bits.data(), padded.data(), key_bits.size_bytes());
                gsplat_thread_caches.staging.copy_to(
                    dest, padded.data(), fixed_size, fwd_stream);
            };

            if (!undistorted) {
                switch (camera_model) {
                case CameraModelType::THIN_PRISM_FISHEYE:
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        if (radial_dist.numel() != 4) {
                            throw std::runtime_error(
                                "Thin-prism fisheye requires four radial coefficients");
                        }
                        upload_fixed_dist(radial_dist, gsplat_thread_caches.radial,
                                          std::span(ray_key.radial_bits).first<4>(), ray_key.has_radial);
                        radial_cuda = gsplat_thread_caches.radial;
                    }
                    if (tangential_dist.is_valid() && tangential_dist.numel() > 0) {
                        if (tangential_dist.numel() != 4) {
                            throw std::runtime_error(
                                "Thin-prism fisheye requires four tangential and prism coefficients");
                        }
                        upload_fixed_dist(tangential_dist, gsplat_thread_caches.thin_prism,
                                          ray_key.thin_prism_bits, ray_key.has_thin_prism);
                        thin_prism_cuda = gsplat_thread_caches.thin_prism;
                    }
                    break;
                case CameraModelType::FISHEYE:
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        upload_fixed_dist(radial_dist, gsplat_thread_caches.radial,
                                          std::span(ray_key.radial_bits).first<4>(), ray_key.has_radial);
                        radial_cuda = gsplat_thread_caches.radial;
                    }
                    break;
                case CameraModelType::PINHOLE: {
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        const size_t radial_count = radial_dist.numel();
                        if (radial_count > 3 && radial_count != 6) {
                            throw std::runtime_error(
                                "Pinhole cameras require at most three polynomial radial coefficients or six rational radial coefficients");
                        }
                        upload_fixed_dist(radial_dist, gsplat_thread_caches.radial,
                                          ray_key.radial_bits, ray_key.has_radial);
                        radial_cuda = gsplat_thread_caches.radial;
                    }
                    if (tangential_dist.is_valid() && tangential_dist.numel() > 0) {
                        if (tangential_dist.numel() != 2) {
                            throw std::runtime_error(
                                "Pinhole cameras require two tangential coefficients");
                        }
                        upload_fixed_dist(tangential_dist, gsplat_thread_caches.tangential,
                                          ray_key.tangential_bits, ray_key.has_tangential);
                        tangential_cuda = gsplat_thread_caches.tangential;
                    }
                    break;
                }
                default:
                    break;
                }
            }
            if (radial_cuda.is_valid() && radial_cuda.numel() > 0) {
                radial_ptr = radial_cuda.ptr<float>();
            }
            if (tangential_cuda.is_valid() && tangential_cuda.numel() > 0) {
                tangential_ptr = tangential_cuda.ptr<float>();
            }
            if (thin_prism_cuda.is_valid() && thin_prism_cuda.numel() > 0) {
                thin_prism_ptr = thin_prism_cuda.ptr<float>();
            }

            UnscentedTransformParameters ut_params;

            // Calculate buffer dimensions
            const uint32_t N = static_cast<uint32_t>(means.shape()[0]);
            const uint32_t C = 1;                                   // Single camera
            const uint32_t K = (sh_degree + 1u) * (sh_degree + 1u); // active SH coefficients including sh0
            const uint32_t H = image_height;
            const uint32_t W = image_width;
            if (static_cast<uint64_t>(W) * H > static_cast<uint64_t>(INT32_MAX)) {
                throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::BoundsViolation,
                    .domain = lfs::ErrorDomain::Rendering,
                    .user_message = "Render dimensions exceed supported gsplat image size.",
                    .detail = std::format("gsplat_rasterize_forward: image {}x{} exceeds INT32_MAX pixels", W, H),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
            // Allocate tile_offsets for the finest macro-bin size (16px) so any
            // active or auto-coarsened bin (16/32/64) fits without reallocation.
            const uint32_t max_tiles_y = (H + MacroBinTuner::kMinBin - 1u) / MacroBinTuner::kMinBin;
            const uint32_t max_tiles_x = (W + MacroBinTuner::kMinBin - 1u) / MacroBinTuner::kMinBin;

            // Determine channels based on render mode
            uint32_t channels = 3;
            if (render_mode == GsplatRenderMode::D || render_mode == GsplatRenderMode::ED) {
                channels = 1;
            } else if (render_mode == GsplatRenderMode::RGB_D || render_mode == GsplatRenderMode::RGB_ED) {
                channels = 4;
            } else if (render_mode == GsplatRenderMode::RGB_D_N) {
                channels = 8;
            }

            // Geometry has zero background; only RGB contributes background color.
            // The kernels read three planes of a background image, so bg_image is used as it is.
            core::Tensor feature_bg;
            if (channels != 3) {
                auto& cached_bg = gsplat_thread_caches.geometry_bg;
                if (!cached_bg.is_valid() || cached_bg.numel() != channels)
                    cached_bg = core::Tensor::empty({channels}, core::Device::CUDA);
                feature_bg = cached_bg;
                feature_bg.set_stream(fwd_stream);
                feature_bg.zero_();
                if (channels > 1 && bg_color_ptr) {
                    LFS_CUDA_CHECK(cudaMemcpyAsync(feature_bg.ptr<float>(), bg_color_ptr, 3 * sizeof(float), cudaMemcpyDeviceToDevice, fwd_stream));
                }
                bg_color_ptr = feature_bg.ptr<float>();
            }

            // Calculate total memory needed (with alignment)
            auto align = [](size_t size, size_t alignment = 128) {
                return (size + alignment - 1) & ~(alignment - 1);
            };

            // Buffer sizes in bytes (wide arithmetic to avoid 32-bit overflow)
            const size_t c_sz = C;
            const size_t n_sz = N;
            const size_t h_sz = H;
            const size_t w_sz = W;
            const size_t ch_sz = channels;
            const size_t radii_size = align(c_sz * n_sz * 2u * sizeof(int32_t));
            const size_t means2d_size = align(c_sz * n_sz * 2u * sizeof(float));
            const size_t depths_size = align(c_sz * n_sz * sizeof(float));
            const size_t conics_size = align(c_sz * n_sz * 3u * sizeof(float));
            // The mip filter writes the compensations and, after them, the dilations.
            const size_t compensations_size = calc_compensations ? align(2u * c_sz * n_sz * sizeof(float)) : 0;
            const size_t tiles_per_gauss_size = align(c_sz * n_sz * sizeof(int32_t));
            const size_t tile_offsets_size =
                align((c_sz * static_cast<size_t>(max_tiles_y) * max_tiles_x + 1u) * sizeof(int32_t));
            const size_t colors_size = align(c_sz * n_sz * ch_sz * sizeof(float));
            const size_t last_ids_size = align(c_sz * h_sz * w_sz * sizeof(int32_t));

            const size_t total_size = radii_size + means2d_size + depths_size +
                                      conics_size + compensations_size + tiles_per_gauss_size +
                                      tile_offsets_size + colors_size + last_ids_size;

            // Allocate from arena
            char* blob = arena_allocator(total_size);
            if (blob == nullptr) {
                throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::ResourceExhausted,
                    .domain = lfs::ErrorDomain::CUDA,
                    .user_message = "Ran out of GPU memory while rendering during training.",
                    .detail = std::format("gsplat forward arena allocation failed ({} bytes)", total_size),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }

            // Carve out buffers (aligned) — no dirs allocation; SH reads means + viewmats inline.
            char* ptr = blob;
            auto* radii_ptr_out = reinterpret_cast<int32_t*>(ptr);
            ptr += radii_size;
            auto* means2d_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += means2d_size;
            auto* depths_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += depths_size;
            auto* conics_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += conics_size;
            float* compensations_ptr_out = nullptr;
            float* dilations_ptr_out = nullptr;
            if (calc_compensations) {
                compensations_ptr_out = reinterpret_cast<float*>(ptr);
                dilations_ptr_out = compensations_ptr_out + C * N;
                ptr += compensations_size;
            }
            auto* tiles_per_gauss_ptr = reinterpret_cast<int32_t*>(ptr);
            ptr += tiles_per_gauss_size;
            auto* tile_offsets_ptr_out = reinterpret_cast<int32_t*>(ptr);
            ptr += tile_offsets_size;
            auto* colors_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += colors_size;
            auto* last_ids_ptr_out = reinterpret_cast<int32_t*>(ptr);

            auto& cached_image_chw = gsplat_thread_caches.image_chw;
            auto& cached_alpha_chw = gsplat_thread_caches.alpha_chw;
            auto& cached_depth_chw = gsplat_thread_caches.depth_chw;
            const core::TensorShape image_shape = {
                static_cast<size_t>(channels), static_cast<size_t>(H), static_cast<size_t>(W)};
            if (!cached_image_chw.is_valid() || cached_image_chw.shape() != image_shape) {
                cached_image_chw = core::Tensor::empty(image_shape, core::Device::CUDA, core::DataType::Float32);
            }
            if (cached_image_chw.stream() != fwd_stream) {
                cached_image_chw.set_stream(fwd_stream);
            }
            const core::TensorShape alpha_shape = {1UL, static_cast<size_t>(H), static_cast<size_t>(W)};
            if (!cached_alpha_chw.is_valid() || cached_alpha_chw.shape() != alpha_shape) {
                cached_alpha_chw = core::Tensor::empty(alpha_shape, core::Device::CUDA, core::DataType::Float32);
            }
            if (cached_alpha_chw.stream() != fwd_stream) {
                cached_alpha_chw.set_stream(fwd_stream);
            }
            float* const render_colors_ptr_out = cached_image_chw.ptr<float>();
            float* const render_alphas_ptr_out = cached_alpha_chw.ptr<float>();

            const MacroBinTuner::Plan tuner_plan =
                gsplat_thread_caches.macro_bin_tuner.begin_forward(W, H, N, channels, fwd_stream);
            tuner_token = tuner_plan.token;

            // Camera-space rays depend on the intrinsics alone, so views of one camera share them.
            // Perfect pinhole rays are cheaper to compute than to read; rolling shutter computes
            // per-band world rays via for_each_ray_band instead of reusing global-shutter rays.
            std::shared_ptr<const gsplat_lfs::CameraRayOctEntry> camera_rays_oct_ref;
            const bool perfect_pinhole = camera_model == CameraModelType::PINHOLE &&
                                         !radial_ptr && !tangential_ptr && !thin_prism_ptr;
            if (can_cache_camera_rays && !perfect_pinhole && rs_type == ShutterType::GLOBAL) {
                LFS_CUDA_CHECK(cudaGetDevice(&ray_key.device));
                camera_rays_oct_ref = gsplat_lfs::ensure_gsplat_camera_rays_oct(
                    ray_key, K_ptr, radial_ptr, tangential_ptr, thin_prism_ptr, fwd_stream);
            }
            const float2* const camera_rays_oct_ptr =
                camera_rays_oct_ref ? camera_rays_oct_ref->data() : nullptr;

            // Step 1: Projection
            gsplat_lfs::projection_ut_3dgs_fused(
                means_ptr, quats_ptr, scales_ptr, opacities_ptr,
                viewmat0_ptr, viewmat1_ptr, K_ptr,
                N, C, image_width, image_height,
                eps2d, near_plane, far_plane, radius_clip,
                calc_compensations, camera_model,
                ut_params, rs_type,
                radial_ptr, tangential_ptr, thin_prism_ptr,
                radii_ptr_out, means2d_ptr_out, depths_ptr_out, conics_ptr_out,
                compensations_ptr_out, dilations_ptr_out, fwd_stream);

            // Step 2a: Queue tile-intersection Pass 1 + block scan + async count readback
            // without synchronizing so SH evaluation runs on the GPU while host reads counts.
            uint32_t active_tile_size = tuner_plan.tile_size;
            uint32_t active_tile_width = (W + active_tile_size - 1u) / active_tile_size;
            uint32_t active_tile_height = (H + active_tile_size - 1u) / active_tile_size;
            // Single-pose 2D slabs are valid only under global shutter (matching Rasterization.cpp).
            const float* const slab_ptr = (rs_type == ShutterType::GLOBAL) ? conics_ptr_out : nullptr;

            const auto count_state = gsplat_lfs::intersect_tile_count_async(
                means2d_ptr_out, radii_ptr_out,
                N, active_tile_size, active_tile_width, active_tile_height,
                tiles_per_gauss_ptr, fwd_stream, {}, slab_ptr);

            // Step 3 (overlapped with count D2H): evaluate SH directly from means + camera pose
            // with radii > 0 culling (no dirs buffer!) and optional geometry features.
            if (N > 0u) {
                if (render_mode == GsplatRenderMode::RGB ||
                    render_mode == GsplatRenderMode::RGB_D ||
                    render_mode == GsplatRenderMode::RGB_ED ||
                    render_mode == GsplatRenderMode::RGB_D_N) {
                    gsplat_lfs::launch_spherical_harmonics_swizzled_fwd_kernel(
                        sh_degree, sh_layout_degree, channels,
                        means_ptr, viewmat0_ptr, C, N,
                        sh0_ptr, shN_ptr, nullptr, radii_ptr_out,
                        colors_ptr_out, fwd_stream, sh_value_bounds);
                }
                if (channels != 3u) {
                    gsplat_lfs::geometry_features_fwd(
                        means_ptr, quats_ptr, scales_ptr, viewmat0_ptr, colors_ptr_out,
                        N, C, channels, camera_model, fwd_stream);
                }
            }

            // Step 2b: Finish the exact 2-stage 32-bit stable sort.
            auto whole = gsplat_lfs::intersect_tile_finish_sort(
                count_state, means2d_ptr_out, radii_ptr_out, depths_ptr_out,
                tiles_per_gauss_ptr, tile_offsets_ptr_out, fwd_stream);

            auto intersect_range = [&](const uint32_t ts, const uint32_t tw, const uint32_t th,
                                       const gsplat_lfs::TileRange tiles) {
                return gsplat_lfs::intersect_tile(
                    means2d_ptr_out, radii_ptr_out, depths_ptr_out,
                    N, ts, tw, th, tiles_per_gauss_ptr, tile_offsets_ptr_out,
                    fwd_stream, tiles, slab_ptr);
            };

            if (whole.n_isects > 0 && whole.n_sort == 0 &&
                tuner_plan.max_auto_tile_size > active_tile_size) {
                uint32_t candidate = active_tile_size;
                while (candidate < tuner_plan.max_auto_tile_size) {
                    if (candidate > UINT32_MAX / 2u) {
                        break;
                    }
                    const uint32_t next_ts = candidate * 2u;
                    if (next_ts > tuner_plan.max_auto_tile_size || (next_ts % 16u) != 0u) {
                        break;
                    }
                    const uint32_t next_tw = (W + next_ts - 1u) / next_ts;
                    const uint32_t next_th = (H + next_ts - 1u) / next_ts;
                    if (static_cast<uint64_t>(next_tw) * next_th < 2u) {
                        break;
                    }
                    const auto coarsened = intersect_range(next_ts, next_tw, next_th, {});
                    active_tile_size = next_ts;
                    active_tile_width = next_tw;
                    active_tile_height = next_th;
                    whole = coarsened;
                    candidate = next_ts;
                    if (whole.n_isects == 0 || whole.n_sort > 0) {
                        break;
                    }
                }
            }

            // Step 4: Rasterize (single batch or recursive TileRange fallback)
            const bool depth_only =
                (render_mode == GsplatRenderMode::D || render_mode == GsplatRenderMode::ED);
            const float* const render_backgrounds = depth_only ? nullptr : bg_color_ptr;
            const float* const render_bg_images = depth_only ? nullptr : bg_image_ptr;

            int32_t* final_flatten_ids = nullptr;
            int32_t final_n_sort = 0;
            std::vector<gsplat_lfs::TileBatch> batches;

            auto render_batch = [&](const gsplat_lfs::IntersectTileResult& batch,
                                    const gsplat_lfs::TileRange tiles) {
                final_flatten_ids = batch.flatten_ids;
                final_n_sort = batch.n_sort;
                const uint32_t raster_n_isects =
                    batch.n_isects == 0 ? 0u : static_cast<uint32_t>(batch.n_sort);
                gsplat_lfs::launch_rasterize_fwd(
                    {.means = means_ptr,
                     .quats = quats_ptr,
                     .scales = scales_ptr,
                     .colors = colors_ptr_out,
                     .opacities = opacities_ptr,
                     .backgrounds = render_backgrounds,
                     .bg_images = render_bg_images,
                     .compensations = compensations_ptr_out,
                     .dilations = dilations_ptr_out,
                     .N = N,
                     .n_isects = raster_n_isects,
                     .image_width = image_width,
                     .image_height = image_height,
                     .tile_size = active_tile_size,
                     .viewmats0 = viewmat0_ptr,
                     .viewmats1 = viewmat1_ptr,
                     .Ks = K_ptr,
                     .camera_model = camera_model,
                     .rs_type = rs_type,
                     .radial_coeffs = radial_ptr,
                     .tangential_coeffs = tangential_ptr,
                     .thin_prism_coeffs = thin_prism_ptr,
                     .tile_offsets = tile_offsets_ptr_out,
                     .flatten_ids = batch.flatten_ids,
                     .means2d = (rs_type == ShutterType::GLOBAL) ? means2d_ptr_out : nullptr,
                     .radii = (rs_type == ShutterType::GLOBAL) ? radii_ptr_out : nullptr,
                     .camera_rays_oct = camera_rays_oct_ptr,
                     .tiles = tiles,
                     .surface_depth = surface_depth},
                    channels,
                    {.colors = render_colors_ptr_out, .alphas = render_alphas_ptr_out, .last_ids = last_ids_ptr_out},
                    fwd_stream);
                if (raster_n_isects > 0u) {
                    gsplat_lfs::record_intersect_scratch_use(fwd_stream);
                }
            };

            const int64_t total_n_isects = whole.n_isects;
            if (whole.n_isects == 0 || whole.n_sort > 0) {
                render_batch(whole, {});
            } else {
                auto visit = [&](auto&& self, const gsplat_lfs::TileRange tiles) -> void {
                    const auto batch =
                        intersect_range(active_tile_size, active_tile_width, active_tile_height, tiles);
                    if (batch.n_isects > 0 && batch.n_sort == 0) {
                        LFS_ASSERT(tiles.end - tiles.begin > 1u);
                        const uint32_t mid = tiles.begin + (tiles.end - tiles.begin) / 2u;
                        self(self, {tiles.begin, mid});
                        self(self, {mid, tiles.end});
                        return;
                    }
                    batches.push_back({tiles, batch.n_isects});
                    render_batch(batch, tiles);
                };
                const uint32_t n_tiles_total = active_tile_width * active_tile_height;
                const uint32_t mid = n_tiles_total / 2u;
                visit(visit, {0u, mid});
                visit(visit, {mid, n_tiles_total});
                final_flatten_ids = nullptr;
                final_n_sort = 0;
            }

            const uint32_t num_tiles_y = active_tile_height;
            const uint32_t num_tiles_x = active_tile_width;
            gsplat_thread_caches.macro_bin_tuner.record_forward_outcome(
                tuner_plan, active_tile_size, total_n_isects, final_n_sort,
                !batches.empty());

            RenderOutput render_output;
            render_output.alpha = cached_alpha_chw;

            auto ensure_expected_depth = [&](const float* accum_depth_ptr) -> core::Tensor {
                const core::TensorShape depth_shape = {
                    1UL, static_cast<size_t>(H), static_cast<size_t>(W)};
                if (!cached_depth_chw.is_valid() || cached_depth_chw.shape() != depth_shape) {
                    cached_depth_chw =
                        core::Tensor::empty(depth_shape, core::Device::CUDA, core::DataType::Float32);
                }
                if (cached_depth_chw.stream() != fwd_stream) {
                    cached_depth_chw.set_stream(fwd_stream);
                }
                gsplat_lfs::expected_depth_fwd(
                    accum_depth_ptr, render_alphas_ptr_out,
                    cached_depth_chw.ptr<float>(), W * H, fwd_stream);
                return cached_depth_chw;
            };

            switch (render_mode) {
            case GsplatRenderMode::RGB:
                render_output.image = cached_image_chw;
                break;
            case GsplatRenderMode::D:
                render_output.depth = cached_image_chw;
                break;
            case GsplatRenderMode::ED:
                render_output.depth = ensure_expected_depth(render_colors_ptr_out);
                break;
            case GsplatRenderMode::RGB_D_N:
                render_output.normal = cached_image_chw.slice(0, 4, 7);
                [[fallthrough]];
            case GsplatRenderMode::RGB_D:
                render_output.image = cached_image_chw.slice(0, 0, 3);
                render_output.depth = cached_image_chw.slice(0, 3, 4);
                break;
            case GsplatRenderMode::RGB_ED:
                render_output.image = cached_image_chw.slice(0, 0, 3);
                render_output.depth =
                    ensure_expected_depth(render_colors_ptr_out + 3ULL * H * W);
                break;
            }

            // NOTE: Background image blending is now handled inside gsplat kernel directly
            // No post-blending needed - bg_image participates in compositing

            render_output.width = static_cast<int>(image_width);
            render_output.height = static_cast<int>(image_height);

            // Build context for backward - store raw pointers
            GsplatRasterizeContext ctx;
            if (channels == 8) {
                auto& rays = gsplat_thread_caches.camera_rays;
                const core::TensorShape shape{H, W, 3UL};
                if (!rays.is_valid() || rays.shape() != shape)
                    rays = core::Tensor::empty(shape, core::Device::CUDA);
                ctx.camera_rays = rays;
                ctx.camera_rays.set_stream(fwd_stream);
                gsplat_lfs::geometry_camera_rays(ctx.camera_rays.ptr<float>(), W, H, K_ptr,
                                                 camera_model, radial_ptr, tangential_ptr, thin_prism_ptr, fwd_stream,
                                                 camera_rays_oct_ptr);
            }

            // Store raw pointers directly (arena memory stays valid until end_frame)
            ctx.render_colors_ptr = render_colors_ptr_out;
            ctx.render_alphas_ptr = render_alphas_ptr_out;
            ctx.radii_ptr = radii_ptr_out;
            ctx.means2d_ptr = means2d_ptr_out;
            ctx.depths_ptr = depths_ptr_out;
            ctx.colors_ptr = colors_ptr_out;
            ctx.tile_offsets_ptr = tile_offsets_ptr_out;
            ctx.last_ids_ptr = last_ids_ptr_out;
            ctx.compensations_ptr = compensations_ptr_out;
            ctx.dilations_ptr = dilations_ptr_out;
            ctx.conics_ptr = conics_ptr_out;

            // Borrowed TLS VMM pointers (valid through backward; do not free)
            ctx.flatten_ids_ptr = final_flatten_ids;
            ctx.n_isects = total_n_isects;
            ctx.batches = std::move(batches);
            ctx.tiles_per_gauss_ptr = tiles_per_gauss_ptr;
            ctx.n_sort = final_n_sort;

            // Save input tensors for backward (these are references, not copies)
            ctx.means = means;
            if (temporal) {
                ctx.temporal = *temporal;
                ctx.canonical = std::move(canonical);
            }
            ctx.quats = quats;
            ctx.scales = scales;
            ctx.opacities = opacities;
            ctx.sh0 = sh0;
            ctx.shN = shN;
            ctx.shN_value_bounds = gaussian_model.shN_value_bounds();
            ctx.shN_ptr = shN_ptr;
            ctx.shN_bounds_ptr = sh_value_bounds;

            // Store camera pointers
            ctx.viewmat_ptr = viewmat_ptr;
            ctx.cam_position_ptr = viewpoint_camera.cam_position_ptr();
            ctx.K_ptr = K_ptr;
            ctx.K_tensor = K_tensor;
            ctx.bg_color = channels == 3 ? bg_color : feature_bg;
            ctx.bg_image = bg_image; // [3, H, W] in every render mode; kept for the backward pass

            // Distortion coefficients
            ctx.radial_ptr = radial_ptr;
            ctx.tangential_ptr = tangential_ptr;
            ctx.thin_prism_ptr = thin_prism_ptr;
            ctx.radial_cuda = radial_cuda;
            ctx.tangential_cuda = tangential_cuda;
            ctx.thin_prism_cuda = thin_prism_cuda;
            ctx.camera_rays_oct_ref = std::move(camera_rays_oct_ref);

            // Save settings
            ctx.N = N;
            ctx.K_sh = K;
            ctx.channels = channels;
            ctx.sh_degree = sh_degree;
            ctx.sh_layout_degree = sh_layout_degree;
            ctx.image_width = image_width;
            ctx.image_height = image_height;
            ctx.tile_size = active_tile_size;
            ctx.tile_width = num_tiles_x;
            ctx.tile_height = num_tiles_y;
            ctx.far_plane = far_plane;
            ctx.scaling_modifier = scaling_modifier;
            ctx.surface_depth = surface_depth;
            ctx.render_mode = render_mode;
            ctx.camera_model = camera_model;
            ctx.frame_id = frame_id;
            ctx.stream = fwd_stream;
            ctx.tuner_token = tuner_plan.token;
            ctx.tuner_requested_tile_size = tuner_plan.tile_size;
            ctx.render_tile_x_offset = tile_x_offset;
            ctx.render_tile_y_offset = tile_y_offset;
            ctx.render_tile_width = tile_width;
            ctx.render_tile_height = tile_height;

            if (rs_type != ShutterType::GLOBAL) {
                gsplat_thread_caches.record_rolling_shutter(frame_id, viewmat0_ptr, viewmat1_ptr, rs_type);
            } else {
                gsplat_thread_caches.clear_rolling_shutter(frame_id);
            }

            return std::pair{render_output, ctx};
        } catch (const lfs::Exception& exception) {
            gsplat_thread_caches.clear_rolling_shutter(frame_id);
            gsplat_thread_caches.macro_bin_tuner.abort_forward(tuner_token);
            arena.end_frame(frame_id, core::getCurrentCUDAStream());
            auto error = exception.error();
            lfs::SmallFields fields;
            fields.add("camera", viewpoint_camera.image_name());
            throw lfs::Exception(std::move(error).with_context(
                "gsplat_rasterize_forward", LFS_SOURCE_SITE_CURRENT(), std::move(fields)));
        } catch (...) {
            // Isect buffers belong to the TLS VMM cache; only unwind the arena.
            // End on the same stream begin_frame used (same guard → same value),
            // not the streamless device-sync path, so the arena frame chain stays
            // intact for the next frame instead of falling back to a full sync.
            gsplat_thread_caches.clear_rolling_shutter(frame_id);
            gsplat_thread_caches.macro_bin_tuner.abort_forward(tuner_token);
            arena.end_frame(frame_id, core::getCurrentCUDAStream());
            throw;
        }
    }

    std::optional<GsplatPendingShNStep> gsplat_rasterize_backward(
        const GsplatRasterizeContext& ctx,
        const core::Tensor& grad_image,
        const core::Tensor& grad_alpha,
        core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        const core::Tensor& pixel_error_map,
        const core::Tensor& edge_weight_map,
        core::Tensor edge_score_out,
        const core::Tensor& grad_depth,
        const core::Tensor& grad_normal,
        float flatten_weight,
        TemporalRasterTensors* temporal_gradient_scratch,
        bool value_only_geometry_grad,
        bool discard_shN_grad) {

        // Get arena for temporary allocations
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        auto arena_allocator = arena.get_allocator(ctx.frame_id, "gsplat.backward");
        // Run the backward work + arena frame release on the exact stream the
        // forward began the frame on (ctx.stream), so begin_frame and end_frame
        // chain on the same stream rather than relying on the caller's guard
        // matching. Falls back to the current/tensor stream only if unset.
        const cudaStream_t stream = ctx.stream
                                        ? ctx.stream
                                        : (core::getCurrentCUDAStream()
                                               ? core::getCurrentCUDAStream()
                                               : ctx.means.stream());
        const uint64_t scratch_gen_before_bwd =
            gsplat_lfs::snapshot_intersect_scratch().growth_generation;
        try {
            // A caller may produce loss gradients on a different stream from
            // the saved forward context. Order every raw-pointer read explicitly.
            for (const auto* gradient : {&grad_image, &grad_alpha, &grad_depth, &grad_normal}) {
                if (gradient->is_valid() && gradient->numel() > 0) {
                    gradient->sync_to_stream(stream);
                }
            }

            const uint32_t N = ctx.N;
            const uint32_t K = ctx.K_sh;
            const uint32_t H = ctx.image_height;
            const uint32_t W = ctx.image_width;
            const uint32_t channels = ctx.channels;

            // Pixel-error densification input ([H, W] or [1, H, W])
            const auto densification_rows = gaussian_model.densification_rows(N);
            const bool update_densification_info = densification_rows.error != nullptr;
            core::Tensor error_map_2d;
            if (update_densification_info && pixel_error_map.is_valid() && pixel_error_map.numel() > 0) {
                error_map_2d = pixel_error_map;
                if (error_map_2d.ndim() == 3 && error_map_2d.shape()[0] == 1) {
                    error_map_2d = error_map_2d.squeeze(0);
                }
                assert(error_map_2d.ndim() == 2 &&
                       static_cast<uint32_t>(error_map_2d.shape()[0]) == H &&
                       static_cast<uint32_t>(error_map_2d.shape()[1]) == W &&
                       "pixel_error_map must have shape [H, W] or [1, H, W]");
                if (error_map_2d.device() != core::Device::CUDA) {
                    error_map_2d = error_map_2d.cuda();
                }
                if (!error_map_2d.is_contiguous()) {
                    error_map_2d = error_map_2d.contiguous();
                }
            }
            const float* const pixel_error_map_ptr = (update_densification_info && error_map_2d.is_valid())
                                                         ? error_map_2d.ptr<float>()
                                                         : nullptr;
            // Calculate sizes for arena allocation
            auto align = [](size_t size, size_t alignment = 128) {
                return (size + alignment - 1) & ~(alignment - 1);
            };

            const bool have_color_grad = channels == 3 && grad_image.is_valid() && grad_image.numel() > 0;
            const bool expected_depth = ctx.render_mode == GsplatRenderMode::ED || ctx.render_mode == GsplatRenderMode::RGB_ED;
            const bool have_direct_depth_grad =
                ctx.render_mode == GsplatRenderMode::D && grad_depth.is_valid() && grad_depth.numel() > 0;
            const bool alias_v_render_colors = have_color_grad || have_direct_depth_grad;
            const bool have_alpha_grad = !expected_depth && grad_alpha.is_valid() && grad_alpha.numel() > 0;
            const size_t h_sz = H;
            const size_t w_sz = W;
            const size_t ch_sz = channels;
            const size_t n_sz = N;
            const size_t v_render_colors_size =
                alias_v_render_colors ? 0 : align(h_sz * w_sz * ch_sz * sizeof(float));
            // Expected depth adds its own alpha gradient to the caller's, so it needs a writable copy.
            // Without either gradient the backward takes a null pointer.
            const bool stage_alpha_grad =
                expected_depth && (!value_only_geometry_grad || (grad_alpha.is_valid() && grad_alpha.numel() > 0));
            const size_t v_render_alphas_size = stage_alpha_grad ? align(h_sz * w_sz * sizeof(float)) : 0;
            // Gaussian gradients add straight into the optimizer's gradients.
            // Stage posed gradients for the temporal chain rule, or means alone for densification.
            const bool stage_densification = densification_rows.weight != nullptr && pixel_error_map_ptr == nullptr;
            const bool stage_temporal = ctx.temporal.has_value() && N != 0;
            const bool stage_means = stage_temporal || stage_densification;
            const size_t v_means_size = stage_means ? align(n_sz * 3u * sizeof(float)) : 0;
            const size_t v_quats_size = stage_temporal ? align(n_sz * 4u * sizeof(float)) : 0;
            const size_t v_opacities_size = stage_temporal ? align(n_sz * sizeof(float)) : 0;
            if (stage_temporal && !ctx.temporal->gradient.is_valid())
                throw std::invalid_argument("Temporal backward requires a motion gradient buffer");

            const size_t staged_gauss_size = v_means_size + v_quats_size + v_opacities_size;
            const size_t total_bwd_size = v_render_colors_size + v_render_alphas_size + staged_gauss_size;

            char* bwd_blob = total_bwd_size > 0 ? arena_allocator(total_bwd_size) : nullptr;
            if (total_bwd_size > 0 && bwd_blob == nullptr) {
                throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::ResourceExhausted,
                    .domain = lfs::ErrorDomain::CUDA,
                    .user_message = "Ran out of GPU memory during training backward.",
                    .detail = std::format("gsplat backward arena allocation failed ({} bytes)", total_bwd_size),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }

            // Carve out backward buffers
            char* bwd_ptr = bwd_blob;
            float* v_render_colors_ptr = nullptr;
            float* v_render_alphas_ptr = nullptr;
            if (have_color_grad) {
                v_render_colors_ptr = const_cast<float*>(grad_image.ptr<float>());
            } else if (have_direct_depth_grad) {
                LFS_ASSERT_MSG(grad_depth.numel() == h_sz * w_sz && grad_depth.is_contiguous(),
                               "GUT geometry gradient shape mismatch");
                core::pin_operands({&grad_depth});
                v_render_colors_ptr = const_cast<float*>(grad_depth.ptr<float>());
            } else {
                v_render_colors_ptr = reinterpret_cast<float*>(bwd_ptr);
                bwd_ptr += v_render_colors_size;
            }
            if (stage_alpha_grad) {
                v_render_alphas_ptr = reinterpret_cast<float*>(bwd_ptr);
                bwd_ptr += v_render_alphas_size;
            } else if (have_alpha_grad) {
                v_render_alphas_ptr = const_cast<float*>(grad_alpha.ptr<float>());
            }
            char* const staged_gauss_ptr = bwd_ptr;
            auto& means_grad = optimizer.get_grad(ParamType::Means);
            auto& rotation_grad = optimizer.get_grad(ParamType::Rotation);
            auto& scaling_grad = optimizer.get_grad(ParamType::Scaling);
            auto& opacity_grad = optimizer.get_grad(ParamType::Opacity);
            for (auto* grad : {&means_grad, &rotation_grad, &scaling_grad, &opacity_grad}) {
                grad->set_stream(stream);
            }
            float* const v_means_ptr = stage_means ? reinterpret_cast<float*>(staged_gauss_ptr) : means_grad.ptr<float>();
            float* const v_quats_ptr = stage_temporal ? reinterpret_cast<float*>(staged_gauss_ptr + v_means_size) : rotation_grad.ptr<float>();
            float* const v_scales_ptr = scaling_grad.ptr<float>();
            float* const v_opacities_ptr = stage_temporal ? reinterpret_cast<float*>(staged_gauss_ptr + v_means_size + v_quats_size) : opacity_grad.ptr<float>();

            // Zero only slices not overwritten by D2D gradient copies (avoids 132-265 MB
            // redundant v_render_colors and 33 MB v_render_alphas memsets).
            if (staged_gauss_size > 0u) {
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(staged_gauss_ptr, 0, staged_gauss_size, stream),
                    "gsplat backward staged Gaussian gradient clear");
            }

            const size_t plane_bytes = h_sz * w_sz * sizeof(float);
            if (!alias_v_render_colors) {
                if (channels == 3u) {
                    LFS_CUDA_CHECK_MSG(
                        cudaMemsetAsync(v_render_colors_ptr, 0, 3u * plane_bytes, stream),
                        "gsplat backward empty RGB gradient clear");
                } else {
                    auto copy_or_zero_grad = [&](const core::Tensor& grad, const int offset, const int count) -> bool {
                        float* const dst = v_render_colors_ptr + static_cast<size_t>(offset) * h_sz * w_sz;
                        const size_t bytes = static_cast<size_t>(count) * plane_bytes;
                        if (!grad.is_valid() || grad.numel() == 0) {
                            LFS_CUDA_CHECK_MSG(
                                cudaMemsetAsync(dst, 0, bytes, stream),
                                "gsplat backward missing geometry gradient clear");
                            return false;
                        }
                        LFS_ASSERT_MSG(grad.numel() == static_cast<size_t>(count) * h_sz * w_sz && grad.is_contiguous(),
                                       "GUT geometry gradient shape mismatch");
                        core::pin_operands({&grad});
                        LFS_CUDA_CHECK(cudaMemcpyAsync(
                            dst, grad.ptr<float>(), bytes, cudaMemcpyDeviceToDevice, stream));
                        return true;
                    };
                    if (channels > 1u) {
                        (void)copy_or_zero_grad(grad_image, 0, 3);
                    }
                    const bool has_depth_grad = copy_or_zero_grad(grad_depth, channels == 1u ? 0 : 3, 1);
                    if (channels == 8u) {
                        (void)copy_or_zero_grad(grad_normal, 4, 3);
                        LFS_CUDA_CHECK_MSG(
                            cudaMemsetAsync(v_render_colors_ptr + 7u * h_sz * w_sz, 0, plane_bytes, stream),
                            "gsplat backward padding plane clear");
                    }
                    if (expected_depth) {
                        if (stage_alpha_grad) {
                            if (grad_alpha.is_valid() && grad_alpha.numel() > 0) {
                                core::pin_operands({&grad_alpha});
                                LFS_CUDA_CHECK(cudaMemcpyAsync(
                                    v_render_alphas_ptr, grad_alpha.ptr<float>(),
                                    plane_bytes, cudaMemcpyDeviceToDevice, stream));
                            } else {
                                LFS_CUDA_CHECK_MSG(
                                    cudaMemsetAsync(v_render_alphas_ptr, 0, plane_bytes, stream),
                                    "gsplat backward expected-depth alpha gradient clear");
                            }
                        }
                        if (has_depth_grad) {
                            const size_t depth_offset = channels == 1u ? 0u : 3ULL * h_sz * w_sz;
                            gsplat_lfs::expected_depth_bwd(
                                ctx.render_colors_ptr + depth_offset, ctx.render_alphas_ptr,
                                v_render_colors_ptr + depth_offset,
                                value_only_geometry_grad ? nullptr : v_render_alphas_ptr, H * W, stream);
                        }
                    }
                }
            }

            // Get background color and image pointers (same as forward)
            const bool use_bg_image = ctx.bg_image.is_valid() && !ctx.bg_image.is_empty();
            const float* bg_color_ptr = nullptr;
            const float* bg_image_ptr = nullptr;

            if (use_bg_image) {
                // Use per-pixel background image
                bg_image_ptr = ctx.bg_image.ptr<float>();
            } else if (ctx.bg_color.is_valid() && ctx.bg_color.numel() > 0) {
                bg_color_ptr = ctx.bg_color.ptr<float>();
            }

            const bool edge_scoring =
                edge_weight_map.is_valid() && edge_score_out.is_valid() &&
                edge_weight_map.device() == core::Device::CUDA &&
                edge_score_out.device() == core::Device::CUDA &&
                edge_weight_map.dtype() == core::DataType::Float32 &&
                edge_score_out.dtype() == core::DataType::Float32 &&
                edge_weight_map.ndim() == 2 && edge_score_out.ndim() == 1 &&
                edge_weight_map.shape()[0] == static_cast<size_t>(H) &&
                edge_weight_map.shape()[1] == static_cast<size_t>(W) &&
                edge_score_out.numel() == static_cast<size_t>(N);
            const float* const edge_weight_map_ptr =
                edge_scoring ? edge_weight_map.ptr<float>() : nullptr;
            float* const edge_score_out_ptr =
                edge_scoring ? edge_score_out.ptr<float>() : nullptr;

            // SH gradients add straight into the optimizer's sh0 / shN
            // gradients; an [N, K, 3] staging buffer would cost 192 B per
            // Gaussian at degree 3.
            // An optimizer armed for it steps SH-rest straight from the color gradients, once this backward is done,
            // and needs no SH-rest gradient. Depth-only renders have no color gradients.
            const bool renders_color =
                ctx.render_mode != GsplatRenderMode::D && ctx.render_mode != GsplatRenderMode::ED;
            const bool defer_shN_step =
                !discard_shN_grad &&
                optimizer.begin_fused_shN_step(gaussian_model, ctx.sh_degree) && renders_color && !stage_temporal &&
                n_sz == static_cast<size_t>(gaussian_model.size());
            gsplat_lfs::ShGradientTarget sh_grads;
            {
                auto& sh0_grad = optimizer.get_grad(ParamType::Sh0);
                sh0_grad.set_stream(stream);
                sh_grads.sh0 = sh0_grad.ptr<float>();
                if (K > 1 && !defer_shN_step && !discard_shN_grad) {
                    auto& shN_grad = optimizer.get_grad(ParamType::ShN);
                    if (shN_grad.is_valid() && shN_grad.numel() > 0) {
                        shN_grad.set_stream(stream);
                        sh_grads.shN = shN_grad.ptr<float>();
                        sh_grads.shN_slots = lfs::core::sh_float4_slots_for_rest(
                            static_cast<std::uint32_t>(gaussian_model.max_sh_coeffs_rest()));
                    }
                }
            }

            const auto bwd_rs = gsplat_thread_caches.take_rolling_shutter(ctx.frame_id, ctx.viewmat_ptr);
            const float2* camera_rays_oct_ptr = nullptr;
            if (bwd_rs.rs_type == ShutterType::GLOBAL && ctx.camera_rays_oct_ref) {
                ctx.camera_rays_oct_ref->prepare_for_stream(stream);
                camera_rays_oct_ptr = ctx.camera_rays_oct_ref->data();
            }

            gsplat_lfs::rasterize_from_world_with_sh_bwd(
                {.view = {.means = ctx.means.ptr<float>(),
                          .quats = ctx.quats.ptr<float>(),
                          .scales = ctx.scales.ptr<float>(),
                          .colors = ctx.colors_ptr,
                          .opacities = ctx.opacities.ptr<float>(),
                          .backgrounds = bg_color_ptr,
                          .bg_images = bg_image_ptr,
                          .compensations = ctx.compensations_ptr,
                          .dilations = ctx.dilations_ptr,
                          .N = N,
                          // Batched contexts have no retained list; backward replays each leaf.
                          .n_isects = static_cast<uint32_t>(ctx.n_sort),
                          .image_width = ctx.image_width,
                          .image_height = ctx.image_height,
                          .tile_size = ctx.tile_size,
                          .viewmats0 = bwd_rs.viewmat0,
                          .viewmats1 = bwd_rs.viewmat1,
                          .Ks = ctx.K_ptr,
                          .camera_model = ctx.camera_model,
                          .rs_type = bwd_rs.rs_type,
                          .radial_coeffs = ctx.radial_ptr,
                          .tangential_coeffs = ctx.tangential_ptr,
                          .thin_prism_coeffs = ctx.thin_prism_ptr,
                          .tile_offsets = ctx.tile_offsets_ptr,
                          .flatten_ids = ctx.flatten_ids_ptr,
                          .means2d = ctx.means2d_ptr,
                          .radii = ctx.radii_ptr,
                          .camera_rays_oct = camera_rays_oct_ptr,
                          .surface_depth = ctx.surface_depth},
                 .grads = {.render_alphas = ctx.render_alphas_ptr,
                           .last_ids = ctx.last_ids_ptr,
                           .v_render_colors = v_render_colors_ptr,
                           .v_render_alphas = v_render_alphas_ptr,
                           .v_means = v_means_ptr,
                           .v_quats = v_quats_ptr,
                           .v_scales = v_scales_ptr,
                           .v_opacities = v_opacities_ptr,
                           .densification_weight = densification_rows.weight,
                           .densification_error = densification_rows.error,
                           .densification_error_map = pixel_error_map_ptr,
                           .edge_weight_map = edge_weight_map_ptr,
                           .edge_score_out = edge_score_out_ptr,
                           .value_only_geometry_grad = value_only_geometry_grad},
                 .render_mode = static_cast<int>(ctx.render_mode),
                 .scaling_modifier = ctx.scaling_modifier,
                 .sh0 = ctx.sh0.ptr<float>(),
                 .shN = ctx.shN_ptr,
                 .sh_value_bounds = ctx.shN_bounds_ptr,
                 .sh_degree = ctx.sh_degree,
                 .sh_layout_degree = ctx.sh_layout_degree,
                 .K = K,
                 .sh_grads = sh_grads,
                 .batches = ctx.batches,
                 .tiles_per_gauss = ctx.tiles_per_gauss_ptr,
                 .depths = ctx.depths_ptr,
                 .slabs = ctx.conics_ptr},
                stream);

            gsplat_lfs::flatten_scale_grad(ctx.scales.ptr<float>(), v_scales_ptr, N, flatten_weight, stream);
            if (!stage_temporal)
                optimizer.set_ray_depth_view(ctx.cam_position_ptr, ctx.far_plane);

            if (stage_temporal) {
                if (temporal_gradient_scratch) {
                    auto& scratch = *temporal_gradient_scratch;
                    if (!scratch.means.is_valid() ||
                        scratch.means.shape() != ctx.means.shape() ||
                        scratch.rotations.shape() != ctx.quats.shape() ||
                        scratch.logits.shape() != ctx.opacities.shape()) {
                        const core::CUDAStreamGuard guard(stream);
                        scratch = {core::Tensor::zeros_like(ctx.means),
                                   core::Tensor::zeros_like(ctx.quats),
                                   core::Tensor::zeros_like(ctx.opacities)};
                    }
                    for (auto* tensor : {&scratch.means, &scratch.rotations, &scratch.logits})
                        tensor->sync_to_stream(stream);
                    kernels::launch_grad_accumulate(scratch.means.ptr<float>(), v_means_ptr, N * 3, stream);
                    kernels::launch_grad_accumulate(scratch.rotations.ptr<float>(), v_quats_ptr, N * 4, stream);
                    kernels::launch_grad_accumulate(scratch.logits.ptr<float>(), v_opacities_ptr, N, stream);
                    for (auto* tensor : {&scratch.means, &scratch.rotations, &scratch.logits})
                        tensor->set_stream(stream);
                } else {
                    accumulate_temporal_gradients(ctx.canonical, *ctx.temporal,
                                                  {v_means_ptr, v_quats_ptr, v_opacities_ptr},
                                                  means_grad, rotation_grad, opacity_grad, stream);
                }
            } else if (stage_means) {
                kernels::launch_grad_accumulate(means_grad.ptr<float>(), v_means_ptr, N * 3, stream);
            }
            if (stage_densification) {
                gaussian_model._densification_info.set_stream(stream);
                kernels::launch_grad_norm_accumulate(
                    densification_rows.weight,
                    v_means_ptr,
                    N,
                    stream);
            }

            // Projection is shared by all tile batches. Publish only after the
            // complete backward succeeds, while its full-frame radii are alive.
            // Inference and strategies that do not request this metric do no work.
            auto& shares = gaussian_model._max_screen_share;
            if (optimizer.collect_projected_screen_share() &&
                shares.is_valid() && shares.numel() == N && N > 0) {
                shares.sync_to_stream(stream);
                kernels::launch_accumulate_projected_screen_share(
                    ctx.radii_ptr, ctx.means2d_ptr, shares.ptr<float>(), N, W, H, stream);
                shares.set_stream(stream);
            }

            // The color gradients of the whole frame, batched or not, are still in this thread's workspace: nothing
            // since the SH backward has requested it, and the same size returns it untouched. Only the next backward
            // requests it again.
            std::optional<GsplatPendingShNStep> pending_shN_step;
            if (defer_shN_step) {
                pending_shN_step = GsplatPendingShNStep{
                    .color_grad = static_cast<const float*>(gsplat_lfs::ensure_gsplat_color_grad_workspace(
                        n_sz * ch_sz * sizeof(float), stream)),
                    .channels = channels,
                    .means = ctx.means,
                    .viewmat = bwd_rs.viewmat0,
                    .stream = stream};
            }

            gsplat_thread_caches.macro_bin_tuner.end_backward(
                ctx, stream, scratch_gen_before_bwd);

            // Isect/flatten ids stay in the TLS VMM cache for the next forward.
            // Arena still ends with the frame.
            arena.end_frame(ctx.frame_id, stream);
            return pending_shN_step;
        } catch (...) {
            gsplat_thread_caches.clear_rolling_shutter(ctx.frame_id);
            gsplat_thread_caches.macro_bin_tuner.abort_forward(ctx.tuner_token);
            arena.end_frame(ctx.frame_id, stream);
            throw;
        }
    }

    bool release_gsplat_rasterizer_thread_local_caches() noexcept {
        const bool had_gsplat_activity = gsplat_thread_caches.K.is_valid();
        gsplat_thread_caches.staging.release();
        gsplat_thread_caches.macro_bin_tuner.release();
        gsplat_thread_caches.rolling_shutter_frames = {};
        gsplat_thread_caches.rolling_shutter_cursor = 0u;
        gsplat_thread_caches.K = {};
        gsplat_thread_caches.radial = {};
        gsplat_thread_caches.tangential = {};
        gsplat_thread_caches.thin_prism = {};
        gsplat_thread_caches.image_chw = {};
        gsplat_thread_caches.alpha_chw = {};
        gsplat_thread_caches.depth_chw = {};
        gsplat_thread_caches.camera_rays = {};
        gsplat_thread_caches.geometry_bg = {};
        const bool rays_released = gsplat_lfs::release_gsplat_ray_workspace();
        // Only drop the process-wide camera-ray cache when this thread actually ran gsplat so
        // an unused thread cleaning up TLS never binds a CUDA context or evicts another thread.
        const bool camera_rays_released =
            had_gsplat_activity ? gsplat_lfs::release_gsplat_camera_ray_cache() : true;
        return rays_released && camera_rays_released &&
               !gsplat_thread_caches.K.is_valid() &&
               !gsplat_thread_caches.image_chw.is_valid() &&
               !gsplat_thread_caches.alpha_chw.is_valid() &&
               !gsplat_thread_caches.depth_chw.is_valid();
    }

    uint32_t gsplat_active_macro_bin_size() noexcept {
        return gsplat_thread_caches.macro_bin_tuner.active_bin_size();
    }

    GsplatMacroBinTunerStats gsplat_macro_bin_tuner_stats() noexcept {
        return gsplat_thread_caches.macro_bin_tuner.stats();
    }

    void gsplat_reset_macro_bin_tuner() noexcept {
        gsplat_thread_caches.macro_bin_tuner.reset();
    }

    namespace {
        // main-thread TLS gsplat caches and process-wide camera ray cache released before pool shutdown.
        const bool g_gsplat_tls_release_hook_registered = [] {
            lfs::core::register_gpu_pre_shutdown_hook([]() noexcept {
                (void)release_gsplat_rasterizer_thread_local_caches();
                (void)gsplat_lfs::release_gsplat_camera_ray_cache();
                (void)gsplat_lfs::release_intersect_thread_local_cache();
            });
            return true;
        }();
    } // namespace

} // namespace lfs::training
