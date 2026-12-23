/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "Intersect.h"
#include "Common.h"
#include "IntersectionCount.h"
#include "Ops.h"
#include "core/crash_handler.hpp"
#include "core/cuda/vmm_device_buffer.hpp"
#include "core/environment.hpp"
#include "core/error.hpp"
#include "core/tensor/internal/stream_lifetime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <format>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

namespace gsplat_lfs {

    namespace {
        struct IntersectBufferCache {
            struct RollingPeak {
                static constexpr size_t kBucketCalls = 256;
                static constexpr size_t kBucketCount = 2;

                std::array<size_t, kBucketCount> maxima{};
                std::array<size_t, kBucketCount> counts{};
                size_t active_bucket = 0;
                size_t samples = 0;

                void observe(const size_t value) {
                    if (counts[active_bucket] == kBucketCalls) {
                        active_bucket = (active_bucket + 1) % kBucketCount;
                        counts[active_bucket] = 0;
                        maxima[active_bucket] = 0;
                    }
                    maxima[active_bucket] = std::max(maxima[active_bucket], value);
                    ++counts[active_bucket];
                    ++samples;
                }

                [[nodiscard]] size_t peak() const noexcept {
                    return std::max(maxima[0], maxima[1]);
                }

                [[nodiscard]] bool has_samples() const noexcept {
                    return samples != 0;
                }
            };

            static constexpr size_t kTrimWindowCalls = 512;
            static constexpr size_t kTrimHysteresisBytes = 64u * 1024u * 1024u;

            lfs::core::VmmDeviceBuffer cum_tiles;
            // Separate regions keep both addresses stable as the count grows.
            std::optional<lfs::core::VmmDeviceBuffer> isect_ids_storage;
            std::optional<lfs::core::VmmDeviceBuffer> isect_values_storage;
            std::optional<lfs::core::VmmDeviceBuffer> sort_ids_storage;
            std::optional<lfs::core::VmmDeviceBuffer> sort_values_storage;
            size_t cum_tiles_capacity = 0;
            size_t isect_capacity = 0;
            size_t sort_capacity = 0;
            size_t pair_budget = 0;
            cudaEvent_t sort_reuse_event = nullptr;
            bool sort_reuse_event_recorded = false;
            cudaEvent_t consumer_done_event = nullptr;
            bool consumer_done_event_recorded = false;
            int64_t* h_n_isects_pinned = nullptr;
            bool h_n_isects_is_pinned = false;
            cudaEvent_t n_isects_ready_event = nullptr;
            bool n_isects_ready_event_recorded = false;
            size_t cub_sort_ws_bytes = 0;
            int64_t cub_sort_n = 0;
            uint32_t cub_sort_end_bit = 0;
            RollingPeak cum_tiles_peak;
            RollingPeak isect_peak;
            size_t call_count = 0;
            uint64_t growth_generation = 0;
            bool trim_used_in_window = false;
            bool scratch_quarantined = false;
            bool cub_trim_pending = false;
            cudaStream_t bound_stream = nullptr;
            bool has_bound_stream = false;
            cudaStream_t consumer_stream = nullptr;
            bool has_consumer_stream = false;

            void ensure_count_readback() {
                if (h_n_isects_pinned) {
                    return;
                }
#if CUDART_VERSION >= 11020
                void* ptr = nullptr;
                if (cudaMallocHost(&ptr, sizeof(int64_t)) == cudaSuccess) {
                    h_n_isects_pinned = static_cast<int64_t*>(ptr);
                    h_n_isects_is_pinned = true;
                    *h_n_isects_pinned = 0;
                }
#endif
                if (!h_n_isects_pinned) {
                    h_n_isects_pinned = new int64_t(0);
                    h_n_isects_is_pinned = false;
                }
                if (cudaEventCreateWithFlags(&n_isects_ready_event, cudaEventDisableTiming) !=
                    cudaSuccess) {
                    n_isects_ready_event = nullptr;
                }
            }

            [[nodiscard]] size_t granularity_bytes() const noexcept {
                if (cum_tiles) {
                    return cum_tiles.granularity_bytes();
                }
                if (isect_ids_storage) {
                    return isect_ids_storage->granularity_bytes();
                }
                if (isect_values_storage) {
                    return isect_values_storage->granularity_bytes();
                }
                if (sort_ids_storage) {
                    return sort_ids_storage->granularity_bytes();
                }
                if (sort_values_storage) {
                    return sort_values_storage->granularity_bytes();
                }
                return lfs::core::VmmDeviceBuffer::kGranularityBytes;
            }

            [[nodiscard]] size_t pair_committed_bytes() const noexcept {
                size_t bytes = 0;
                for (const auto* storage : {&isect_ids_storage, &isect_values_storage,
                                            &sort_ids_storage, &sort_values_storage}) {
                    if (*storage) {
                        bytes += (*storage)->committed_bytes();
                    }
                }
                return bytes;
            }

            size_t pair_reservation_bytes(const size_t element_bytes) const {
                constexpr size_t kMaxIntersectionCount =
                    static_cast<size_t>(std::numeric_limits<int32_t>::max());
                constexpr size_t kPairBytes =
                    kMaxIntersectionCount * (sizeof(int64_t) + sizeof(int32_t));

                size_t free_bytes = 0;
                size_t total_bytes = 0;
                LFS_CUDA_CHECK_MSG(cudaMemGetInfo(&free_bytes, &total_bytes),
                                   "gsplat VMM intersection reservation sizing");
                (void)free_bytes;
                const size_t granularity = granularity_bytes();
                const size_t pair_budget = std::max(
                    granularity, (std::min(total_bytes, kPairBytes) / granularity) * granularity);
                const size_t element_budget = pair_budget / (sizeof(int64_t) + sizeof(int32_t));
                return std::max(
                    granularity,
                    ((element_budget * element_bytes + granularity - 1) / granularity) *
                        granularity);
            }

            static lfs::core::VmmDeviceBuffer create_vmm_buffer(
                const size_t reservation_bytes, const char* label) {
                auto result = lfs::core::VmmDeviceBuffer::create(reservation_bytes, label);
                if (!result) {
                    throw lfs::Exception(std::move(result).error());
                }
                return std::move(*result);
            }

            static void commit_vmm_buffer(lfs::core::VmmDeviceBuffer& buffer,
                                          const size_t bytes) {
                auto result = buffer.commit(bytes);
                if (!result) {
                    throw lfs::Exception(std::move(result).error());
                }
            }

            static void decommit_vmm_buffer(lfs::core::VmmDeviceBuffer& buffer,
                                            const size_t bytes) {
                auto result = buffer.decommit_tail(bytes);
                if (!result) {
                    throw lfs::Exception(std::move(result).error());
                }
            }

            static bool exceeds_hysteresis(const lfs::core::VmmDeviceBuffer& buffer,
                                           const size_t required_bytes) {
                return buffer && buffer.committed_bytes() > required_bytes &&
                       buffer.committed_bytes() - required_bytes >= kTrimHysteresisBytes;
            }

            static void destroy_cuda_event(cudaEvent_t& event, const char* label) noexcept {
                cudaEvent_t handle = std::exchange(event, nullptr);
                if (!handle || lfs::core::gpu_process_teardown_started()) {
                    return;
                }
                const cudaError_t status = cudaEventDestroy(handle);
                if (status != cudaSuccess && status != cudaErrorCudartUnloading) {
                    lfs::core::ensure_cuda_success(
                        status, label, {},
                        LFS_SOURCE_SITE_CURRENT(),
                        lfs::core::CudaFailureDisposition::LogOnlyNoLatch);
                }
            }

            void drain_consumers_for_mutation(const cudaStream_t extra_stream,
                                              const char* context) {
                try {
                    if (sort_reuse_event && sort_reuse_event_recorded) {
                        LFS_CUDA_CHECK_MSG(cudaEventSynchronize(sort_reuse_event),
                                           "gsplat scratch sort wait ({})", context);
                    }
                    if (n_isects_ready_event && n_isects_ready_event_recorded) {
                        LFS_CUDA_CHECK_MSG(cudaEventSynchronize(n_isects_ready_event),
                                           "gsplat scratch count wait ({})", context);
                    }
                    if (consumer_done_event && consumer_done_event_recorded) {
                        LFS_CUDA_CHECK_MSG(cudaEventSynchronize(consumer_done_event),
                                           "gsplat scratch consumer wait ({})", context);
                    }
                    bool need_device_sync = scratch_quarantined;
                    if (has_bound_stream) {
                        if (lfs::core::is_stream_retired(bound_stream)) {
                            need_device_sync = true;
                        } else {
                            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(bound_stream),
                                               "gsplat scratch bound-stream wait ({})", context);
                        }
                    }
                    if (has_consumer_stream &&
                        (!has_bound_stream || consumer_stream != bound_stream)) {
                        if (lfs::core::is_stream_retired(consumer_stream)) {
                            need_device_sync = true;
                        } else {
                            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(consumer_stream),
                                               "gsplat scratch consumer-stream wait ({})", context);
                        }
                    }
                    if (extra_stream &&
                        (!has_bound_stream || extra_stream != bound_stream) &&
                        (!has_consumer_stream || extra_stream != consumer_stream)) {
                        if (lfs::core::is_stream_retired(extra_stream)) {
                            need_device_sync = true;
                        } else {
                            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(extra_stream),
                                               "gsplat scratch stream wait ({})", context);
                        }
                    }
                    if (need_device_sync) {
                        LFS_CUDA_CHECK_MSG(cudaDeviceSynchronize(),
                                           "gsplat scratch device drain ({})", context);
                    }
                    has_consumer_stream = false;
                    consumer_stream = nullptr;
                    consumer_done_event_recorded = false;
                    scratch_quarantined = false;
                } catch (...) {
                    scratch_quarantined = true;
                    throw;
                }
            }

            void record_consumer_use(const cudaStream_t stream) noexcept {
                if (lfs::core::gpu_process_teardown_started()) {
                    return;
                }
                if (!consumer_done_event) {
                    if (cudaEventCreateWithFlags(&consumer_done_event, cudaEventDisableTiming) !=
                        cudaSuccess) {
                        consumer_done_event = nullptr;
                        consumer_done_event_recorded = false;
                        consumer_stream = stream;
                        has_consumer_stream = true;
                        scratch_quarantined = true;
                        return;
                    }
                }
                // Chain prior consumer event onto the new stream so re-recording
                // consumer_done_event preserves transitive completion across all
                // distinct consumer streams (e.g. PopScores on B, backward on C).
                if (consumer_done_event_recorded && has_consumer_stream &&
                    consumer_stream != stream) {
                    if (cudaStreamWaitEvent(stream, consumer_done_event, 0) != cudaSuccess) {
                        consumer_done_event_recorded = false;
                        scratch_quarantined = true;
                        return;
                    }
                }
                consumer_stream = stream;
                has_consumer_stream = true;
                if (cudaEventRecord(consumer_done_event, stream) == cudaSuccess) {
                    consumer_done_event_recorded = true;
                } else {
                    consumer_done_event_recorded = false;
                    scratch_quarantined = true;
                }
            }

            struct CapacitySyncGuard {
                IntersectBufferCache* self = nullptr;
                bool reset_cub = false;
                ~CapacitySyncGuard() {
                    if (self) {
                        self->update_capacities();
                        if (reset_cub) {
                            self->cub_sort_ws_bytes = 0;
                            self->cub_sort_n = 0;
                        }
                    }
                }
            };

            static void safe_decommit_optional(std::optional<lfs::core::VmmDeviceBuffer>& storage,
                                               const size_t target_bytes,
                                               const bool enforce_ceiling = false) {
                if (!storage || !(*storage) || storage->committed_bytes() <= target_bytes) {
                    return;
                }
                try {
                    decommit_vmm_buffer(*storage, target_bytes);
                    // VMM decommits whole chunks; if a single chunk spans across
                    // target_bytes, decommit to 0 so oversized allocations are
                    // actually reclaimed while keeping the virtual reservation.
                    if (enforce_ceiling && storage->committed_bytes() > target_bytes) {
                        decommit_vmm_buffer(*storage, 0u);
                    }
                } catch (...) {
                    // Invalidate partially decommitted buffer so subsequent calls
                    // can never skip recommit into unmapped virtual addresses.
                    storage.reset();
                    throw;
                }
            }

            static void safe_decommit_buffer(lfs::core::VmmDeviceBuffer& buffer,
                                             const size_t target_bytes,
                                             const bool enforce_ceiling = false) {
                if (!buffer || buffer.committed_bytes() <= target_bytes) {
                    return;
                }
                try {
                    decommit_vmm_buffer(buffer, target_bytes);
                    if (enforce_ceiling && buffer.committed_bytes() > target_bytes) {
                        decommit_vmm_buffer(buffer, 0u);
                    }
                } catch (...) {
                    buffer.release();
                    throw;
                }
            }

            void update_capacities() noexcept {
                cum_tiles_capacity = cum_tiles
                                         ? cum_tiles.committed_bytes() / sizeof(int64_t)
                                         : 0;
                isect_capacity = isect_ids_storage && isect_values_storage &&
                                         *isect_ids_storage && *isect_values_storage
                                     ? std::min(
                                           isect_ids_storage->committed_bytes() / sizeof(int64_t),
                                           isect_values_storage->committed_bytes() / sizeof(int32_t))
                                     : 0;
                sort_capacity = sort_ids_storage && sort_values_storage &&
                                        *sort_ids_storage && *sort_values_storage
                                    ? std::min(
                                          sort_ids_storage->committed_bytes() / sizeof(int64_t),
                                          sort_values_storage->committed_bytes() / sizeof(int32_t))
                                    : 0;
            }

            void trim_to_recent_peak() {
                if (trim_used_in_window || !has_bound_stream) {
                    return;
                }

                const size_t cum_need = cum_tiles_peak.has_samples()
                                            ? checked_bytes(cum_tiles_peak.peak(), sizeof(int64_t),
                                                            "gsplat cumulative tile trim")
                                            : 0;
                const size_t isect_need = isect_peak.has_samples()
                                              ? checked_bytes(isect_peak.peak(), sizeof(int64_t),
                                                              "gsplat intersection trim")
                                              : 0;
                const size_t value_need = isect_peak.has_samples()
                                              ? checked_bytes(isect_peak.peak(), sizeof(int32_t),
                                                              "gsplat flatten-id trim")
                                              : 0;
                const bool should_trim =
                    exceeds_hysteresis(cum_tiles, cum_need) ||
                    (isect_ids_storage && exceeds_hysteresis(*isect_ids_storage, isect_need)) ||
                    (isect_values_storage &&
                     exceeds_hysteresis(*isect_values_storage, value_need)) ||
                    (sort_ids_storage && exceeds_hysteresis(*sort_ids_storage, isect_need)) ||
                    (sort_values_storage &&
                     exceeds_hysteresis(*sort_values_storage, value_need));
                if (!should_trim) {
                    return;
                }

                drain_consumers_for_mutation(nullptr, "gsplat intersection-cache trim wait");

                CapacitySyncGuard guard{this, /*reset_cub=*/true};
                safe_decommit_buffer(cum_tiles, cum_need);
                safe_decommit_optional(isect_ids_storage, isect_need);
                safe_decommit_optional(isect_values_storage, value_need);
                safe_decommit_optional(sort_ids_storage, isect_need);
                safe_decommit_optional(sort_values_storage, value_need);
                trim_used_in_window = true;
            }

            void begin_call(const size_t n_elements, cudaStream_t stream) {
                // Cleanup also runs on workers that never render with gsplat.
                // Allocate readback resources only for a real intersection.
                ensure_count_readback();
                ++call_count;
                if (call_count > 1 && (call_count - 1) % kTrimWindowCalls == 0) {
                    trim_used_in_window = false;
                }
                cum_tiles_peak.observe(n_elements);
                const bool consumer_differs = has_consumer_stream && consumer_stream != stream;
                if (scratch_quarantined ||
                    (has_bound_stream && bound_stream != stream) ||
                    consumer_differs) {
                    drain_consumers_for_mutation(nullptr, "gsplat intersection-cache stream handoff");
                }
                trim_to_recent_peak();
                bound_stream = stream;
                has_bound_stream = true;
            }

            [[nodiscard]] IntersectScratchSnapshot snapshot() const noexcept {
                return IntersectScratchSnapshot{
                    .cum_tiles_bytes = cum_tiles ? cum_tiles.committed_bytes() : 0u,
                    .isect_ids_bytes = isect_ids_storage ? isect_ids_storage->committed_bytes() : 0u,
                    .isect_values_bytes = isect_values_storage ? isect_values_storage->committed_bytes() : 0u,
                    .sort_ids_bytes = sort_ids_storage ? sort_ids_storage->committed_bytes() : 0u,
                    .sort_values_bytes = sort_values_storage ? sort_values_storage->committed_bytes() : 0u,
                    .cub_workspace_bytes = gsplat_cub_workspace_capacity_bytes(),
                    .growth_generation = growth_generation + gsplat_cub_workspace_growth_generation(),
                };
            }

            bool rollback(const IntersectScratchSnapshot& target, const cudaStream_t stream) {
                const auto before = snapshot();
                const bool vmm_grew =
                    (cum_tiles && cum_tiles.committed_bytes() > target.cum_tiles_bytes) ||
                    (isect_ids_storage && isect_ids_storage->committed_bytes() > target.isect_ids_bytes) ||
                    (isect_values_storage && isect_values_storage->committed_bytes() > target.isect_values_bytes) ||
                    (sort_ids_storage && sort_ids_storage->committed_bytes() > target.sort_ids_bytes) ||
                    (sort_values_storage && sort_values_storage->committed_bytes() > target.sort_values_bytes);
                const bool cub_grew = gsplat_cub_workspace_capacity_bytes() > target.cub_workspace_bytes;
                if (!vmm_grew && !cub_grew && !cub_trim_pending) {
                    return false;
                }

                drain_consumers_for_mutation(stream, "gsplat scratch rollback wait");

                if (cub_grew) {
                    cub_trim_pending = true;
                }
                if (vmm_grew) {
                    CapacitySyncGuard guard{this, /*reset_cub=*/true};
                    safe_decommit_buffer(cum_tiles, target.cum_tiles_bytes, /*enforce_ceiling=*/true);
                    safe_decommit_optional(isect_ids_storage, target.isect_ids_bytes, /*enforce_ceiling=*/true);
                    safe_decommit_optional(isect_values_storage, target.isect_values_bytes, /*enforce_ceiling=*/true);
                    safe_decommit_optional(sort_ids_storage, target.sort_ids_bytes, /*enforce_ceiling=*/true);
                    safe_decommit_optional(sort_values_storage, target.sort_values_bytes, /*enforce_ceiling=*/true);
                }
                if (cub_grew || cub_trim_pending) {
                    if (release_gsplat_cub_workspace()) {
                        cub_trim_pending = false;
                    }
                    cub_sort_ws_bytes = 0;
                    cub_sort_n = 0;
                }
                const auto after = snapshot();
                return after.cum_tiles_bytes < before.cum_tiles_bytes ||
                       after.isect_ids_bytes < before.isect_ids_bytes ||
                       after.isect_values_bytes < before.isect_values_bytes ||
                       after.sort_ids_bytes < before.sort_ids_bytes ||
                       after.sort_values_bytes < before.sort_values_bytes ||
                       after.cub_workspace_bytes < before.cub_workspace_bytes;
            }

            bool trim_to_pairs(const size_t target_pairs, const cudaStream_t stream) {
                const auto before = snapshot();
                const size_t gran = granularity_bytes();
                auto align_up_gran = [gran](const size_t bytes) {
                    if (bytes == 0u) {
                        return size_t{0};
                    }
                    const size_t rem = bytes % gran;
                    return rem == 0u ? bytes : (bytes + (gran - rem));
                };
                const size_t id_target = align_up_gran(
                    checked_bytes(target_pairs, sizeof(int64_t), "gsplat trim pair ids"));
                const size_t val_target = align_up_gran(
                    checked_bytes(target_pairs, sizeof(int32_t), "gsplat trim pair values"));

                const bool should_trim =
                    (isect_ids_storage && isect_ids_storage->committed_bytes() > id_target) ||
                    (isect_values_storage && isect_values_storage->committed_bytes() > val_target) ||
                    (sort_ids_storage && sort_ids_storage->committed_bytes() > id_target) ||
                    (sort_values_storage && sort_values_storage->committed_bytes() > val_target);
                if (!should_trim && !cub_trim_pending) {
                    return false;
                }

                drain_consumers_for_mutation(stream, "gsplat scratch pair-trim wait");

                cub_trim_pending = true;
                if (should_trim) {
                    CapacitySyncGuard guard{this, /*reset_cub=*/true};
                    safe_decommit_optional(isect_ids_storage, id_target, /*enforce_ceiling=*/true);
                    safe_decommit_optional(isect_values_storage, val_target, /*enforce_ceiling=*/true);
                    safe_decommit_optional(sort_ids_storage, id_target, /*enforce_ceiling=*/true);
                    safe_decommit_optional(sort_values_storage, val_target, /*enforce_ceiling=*/true);
                }
                if (release_gsplat_cub_workspace()) {
                    cub_trim_pending = false;
                }
                cub_sort_ws_bytes = 0;
                cub_sort_n = 0;
                const auto after = snapshot();
                return after.isect_ids_bytes < before.isect_ids_bytes ||
                       after.isect_values_bytes < before.isect_values_bytes ||
                       after.sort_ids_bytes < before.sort_ids_bytes ||
                       after.sort_values_bytes < before.sort_values_bytes ||
                       after.cub_workspace_bytes < before.cub_workspace_bytes;
            }

            void finish_call(const int64_t n_isects) {
                if (n_isects >= 0) {
                    isect_peak.observe(static_cast<size_t>(n_isects));
                }
            }

            int64_t* isect_ids() const {
                return isect_ids_storage ? isect_ids_storage->as<int64_t>() : nullptr;
            }

            int32_t* flatten_ids() const {
                return isect_values_storage ? isect_values_storage->as<int32_t>() : nullptr;
            }

            int64_t* sorted_isect_ids() const {
                return sort_ids_storage ? sort_ids_storage->as<int64_t>() : nullptr;
            }

            int32_t* sorted_flatten_ids() const {
                return sort_values_storage ? sort_values_storage->as<int32_t>() : nullptr;
            }

            void commit_vmm_buffer_tracked(lfs::core::VmmDeviceBuffer& buffer,
                                           const size_t bytes) {
                const size_t before = buffer ? buffer.committed_bytes() : 0u;
                struct GrowthTrackGuard {
                    const lfs::core::VmmDeviceBuffer& buf;
                    size_t before_bytes;
                    uint64_t& gen;
                    ~GrowthTrackGuard() {
                        if (buf && buf.committed_bytes() > before_bytes) {
                            ++gen;
                        }
                    }
                } guard{buffer, before, growth_generation};
                commit_vmm_buffer(buffer, bytes);
            }

            void ensure_cum_tiles(size_t n_elements) {
                if (n_elements <= cum_tiles_capacity && cum_tiles) {
                    return;
                }
                if (n_elements > cum_tiles_capacity) {
                    CapacitySyncGuard guard{this, /*reset_cub=*/false};
                    if (!cum_tiles) {
                        cum_tiles = create_vmm_buffer(
                            pair_reservation_bytes(sizeof(int64_t)),
                            "rasterizer.gsplat.cumulative_tiles");
                    }
                    commit_vmm_buffer_tracked(
                        cum_tiles,
                        checked_bytes(n_elements, sizeof(int64_t),
                                      "gsplat cumulative tiles"));
                }
            }

            void ensure_isect_buffers(size_t n_isects) {
                if (n_isects == 0) {
                    return;
                }
                if (n_isects <= isect_capacity) {
                    return;
                }
                CapacitySyncGuard guard{this, /*reset_cub=*/true};
                if (!isect_ids_storage) {
                    isect_ids_storage = create_vmm_buffer(
                        pair_reservation_bytes(sizeof(int64_t)),
                        "rasterizer.gsplat.intersection_ids");
                }
                commit_vmm_buffer_tracked(
                    *isect_ids_storage,
                    checked_bytes(n_isects, sizeof(int64_t), "gsplat intersection ids"));
                if (!isect_values_storage) {
                    isect_values_storage = create_vmm_buffer(
                        pair_reservation_bytes(sizeof(int32_t)),
                        "rasterizer.gsplat.intersection_flatten_ids");
                }
                commit_vmm_buffer_tracked(
                    *isect_values_storage,
                    checked_bytes(n_isects, sizeof(int32_t),
                                  "gsplat intersection flatten ids"));
            }

            void ensure_sort_buffers(size_t n_isects, cudaStream_t stream) {
                if (!sort_reuse_event) {
                    LFS_CUDA_CHECK_MSG(
                        cudaEventCreateWithFlags(&sort_reuse_event, cudaEventDisableTiming),
                        "gsplat sort-cache event creation");
                }
                if (sort_reuse_event_recorded) {
                    LFS_CUDA_CHECK_MSG(
                        cudaStreamWaitEvent(stream, sort_reuse_event, 0),
                        "gsplat sort-cache stream handoff");
                }
                if (n_isects > sort_capacity) {
                    CapacitySyncGuard guard{this, /*reset_cub=*/true};
                    if (!sort_ids_storage) {
                        sort_ids_storage = create_vmm_buffer(
                            pair_reservation_bytes(sizeof(int64_t)),
                            "rasterizer.gsplat.sorted_intersection_ids");
                    }
                    commit_vmm_buffer_tracked(
                        *sort_ids_storage,
                        checked_bytes(n_isects, sizeof(int64_t),
                                      "gsplat sorted intersection ids"));
                    if (!sort_values_storage) {
                        sort_values_storage = create_vmm_buffer(
                            pair_reservation_bytes(sizeof(int32_t)),
                            "rasterizer.gsplat.sorted_intersection_flatten_ids");
                    }
                    commit_vmm_buffer_tracked(
                        *sort_values_storage,
                        checked_bytes(n_isects, sizeof(int32_t),
                                      "gsplat sorted intersection flatten ids"));
                }
            }

            void record_sort_use(cudaStream_t stream) {
                LFS_ASSERT(sort_reuse_event != nullptr);
                const cudaError_t status = cudaEventRecord(sort_reuse_event, stream);
                if (status != cudaSuccess) {
                    // Without an event, the only safe recovery is to drain the
                    // stream before allowing another caller to reuse the cache.
                    sort_reuse_event_recorded = false;
                    const cudaError_t sync_status = cudaStreamSynchronize(stream);
                    if (sync_status != cudaSuccess) {
                        lfs::core::ensure_cuda_success(
                            sync_status, "cudaStreamSynchronize(gsplat sort-cache fallback)", {},
                            LFS_SOURCE_SITE_CURRENT(),
                            lfs::core::CudaFailureDisposition::LogOnly);
                    }
                    LFS_ENSURE_CUDA_SUCCESS_MSG(
                        status, "cudaEventRecord(gsplat sort cache)",
                        "fallback=stream synchronization");
                }
                sort_reuse_event_recorded = true;
            }

            bool release() noexcept {
                cum_tiles.release();
                isect_ids_storage.reset();
                isect_values_storage.reset();
                sort_ids_storage.reset();
                sort_values_storage.reset();
                cum_tiles_capacity = 0;
                isect_capacity = 0;
                sort_capacity = 0;
                pair_budget = 0;
                cum_tiles_peak = {};
                isect_peak = {};
                call_count = 0;
                trim_used_in_window = false;
                scratch_quarantined = false;
                cub_trim_pending = false;
                bound_stream = nullptr;
                has_bound_stream = false;
                consumer_stream = nullptr;
                has_consumer_stream = false;
                cub_sort_ws_bytes = 0;
                cub_sort_n = 0;
                cub_sort_end_bit = 0;
                sort_reuse_event_recorded = false;
                consumer_done_event_recorded = false;
                n_isects_ready_event_recorded = false;
                destroy_cuda_event(sort_reuse_event, "cudaEventDestroy(gsplat sort cache)");
                destroy_cuda_event(consumer_done_event, "cudaEventDestroy(gsplat consumer cache)");
                // Explicit cleanup runs before Windows takes the loader lock for TLS teardown.
                release_count_readback();
                const bool cub_released = release_gsplat_cub_workspace();
                const bool color_grad_released = release_gsplat_color_grad_workspace();
                const bool ray_released = release_gsplat_ray_workspace();
                return !cum_tiles && !isect_ids_storage && !isect_values_storage &&
                       !sort_ids_storage && !sort_values_storage &&
                       sort_reuse_event == nullptr && consumer_done_event == nullptr &&
                       n_isects_ready_event == nullptr && h_n_isects_pinned == nullptr &&
                       cub_released && color_grad_released && ray_released;
            }

            void release_count_readback() noexcept {
                destroy_cuda_event(n_isects_ready_event, "cudaEventDestroy(gsplat count cache)");
                if (h_n_isects_pinned) {
                    if (h_n_isects_is_pinned) {
                        if (!lfs::core::gpu_process_teardown_started()) {
                            (void)cudaFreeHost(h_n_isects_pinned);
                        }
                    } else {
                        delete h_n_isects_pinned;
                    }
                    h_n_isects_pinned = nullptr;
                    h_n_isects_is_pinned = false;
                }
            }

            ~IntersectBufferCache() { release(); }
        };

        IntersectBufferCache& get_cache() {
            static thread_local IntersectBufferCache cache;
            return cache;
        }
    } // namespace

    IntersectScratchSnapshot snapshot_intersect_scratch() noexcept {
        return get_cache().snapshot();
    }

    bool rollback_intersect_scratch(const IntersectScratchSnapshot& snapshot,
                                    const cudaStream_t stream) {
        return get_cache().rollback(snapshot, stream);
    }

    bool trim_intersect_scratch_to_pairs(const size_t target_pairs,
                                         const cudaStream_t stream) {
        return get_cache().trim_to_pairs(target_pairs, stream);
    }

    void record_intersect_scratch_use(const cudaStream_t stream) noexcept {
        get_cache().record_consumer_use(stream);
    }

    bool release_intersect_thread_local_cache() noexcept {
        return get_cache().release();
    }

    IntersectTileResult intersect_tile(
        const float* means2d,
        const int32_t* radii,
        const float* depths,
        const int32_t* camera_ids,
        const int32_t* gaussian_ids,
        uint32_t C,
        uint32_t N,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        bool sort,
        int32_t* tiles_per_gauss_out,
        cudaStream_t stream,
        int32_t* isect_offsets, TileRange tiles, const float* slabs,
        bool exact_sort_capacity,
        size_t min_pair_budget) {
        auto bounds_failure = [](const std::string& message, lfs::ErrorCode code = lfs::ErrorCode::BoundsViolation) {
            throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = message,
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        };
        const bool packed = (camera_ids != nullptr && gaussian_ids != nullptr);
        const uint64_t dense_elements = static_cast<uint64_t>(C) * N;
        const uint64_t tile_count = static_cast<uint64_t>(tile_width) * tile_height;
        if (C == 0 || tile_count == 0 || tile_count > INT32_MAX ||
            (!packed && dense_elements > INT32_MAX)) {
            bounds_failure("gsplat primitive or tile grid exceeds the supported index range");
        }
        if ((tiles.end == UINT32_MAX && tiles.begin != 0) ||
            (tiles.end != UINT32_MAX && (tiles.begin >= tiles.end || tiles.end > tile_count))) {
            bounds_failure("gsplat tile batch is outside the image grid");
        }
        uint32_t n_elements = packed ? 0 : static_cast<uint32_t>(dense_elements);
        uint32_t nnz = 0;

        uint32_t n_tiles = static_cast<uint32_t>(tile_count);
        uint32_t tile_n_bits = static_cast<uint32_t>(floor(log2(n_tiles))) + 1;
        // A single camera needs no key bits: its id is 0, and the sentinel's tile field (n_tiles)
        // already fits in tile_n_bits.
        const uint32_t cam_n_bits = C > 1u ? static_cast<uint32_t>(floor(log2(C))) + 1u : 0u;
        if (tile_n_bits + cam_n_bits > 32) {
            bounds_failure("gsplat camera/tile key exceeds 64 bits");
        }

        IntersectTileResult result = {};
        result.tiles_per_gauss = tiles_per_gauss_out;
        result.isect_ids = nullptr;
        result.flatten_ids = nullptr;
        result.n_isects = 0;
        result.n_sort = 0;

        if (n_elements == 0 && nnz == 0) {
            return result;
        }

        auto& cache = get_cache();
        cache.begin_call(n_elements, stream);
        {
            // Training state grows in place as the model densifies, so the
            // budget follows current free VRAM (plus the pair buffers this
            // cache already holds) instead of the first call's.
            size_t free_bytes = 0, total_bytes = 0;
            LFS_CUDA_CHECK_MSG(cudaMemGetInfo(&free_bytes, &total_bytes), "gsplat pair budget");
            // 24 bytes/pair for the two key/value sets; reserve additional
            // space for CUB, forward/backward tensors and the optimizer.
            cache.pair_budget = std::max<size_t>(
                1, std::min<size_t>(INT32_MAX, (free_bytes + cache.pair_committed_bytes()) / 64));
            if (const auto value = lfs::core::environment::value("LFS_GSPLAT_PAIR_BUDGET")) {
                const auto requested = lfs::core::environment::unsigned_integer<size_t>(*value);
                if (requested && *requested > 0) {
                    cache.pair_budget = std::min(cache.pair_budget, *requested);
                }
            }
        }
        // A whole tile is indivisible and has at most C*N pairs. Only a
        // one-tile leaf may exceed the target, so tiny test budgets still
        // exercise every split even when most Gaussians are invisible.
        const bool single_tile = n_tiles == 1 || (tiles.end != UINT32_MAX && tiles.end - tiles.begin == 1);
        const size_t base_budget = single_tile
                                       ? std::max<size_t>(n_elements, cache.pair_budget)
                                       : cache.pair_budget;
        const size_t budget = std::min<size_t>(INT32_MAX, std::max(base_budget, min_pair_budget));

        launch_intersect_tile_kernel(
            means2d, radii, depths,
            nullptr, nullptr,
            C, N, nnz, packed,
            tile_size, tile_width, tile_height,
            nullptr,
            tiles_per_gauss_out,
            nullptr, nullptr,
            stream, -1, tiles, slabs);

        cache.ensure_cum_tiles(n_elements);
        int64_t* d_cum_tiles = cache.cum_tiles.as<int64_t>();
        compute_cumsum_gpu(tiles_per_gauss_out, d_cum_tiles, n_elements, stream);

        LFS_ASSERT_MSG(cache.h_n_isects_pinned != nullptr,
                       "gsplat intersection cache missing pinned n_isects slot");

        const int64_t sentinel_key =
            (static_cast<int64_t>(C - 1) << (32 + tile_n_bits)) |
            (static_cast<int64_t>(n_tiles) << 32);

        auto drain_count = [&]() {
            if (cache.n_isects_ready_event) {
                LFS_CUDA_CHECK_MSG(
                    cudaEventSynchronize(cache.n_isects_ready_event),
                    "gsplat n_isects event wait");
            } else {
                LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream),
                                   "gsplat intersection-count stream sync");
            }
            const int64_t n = *cache.h_n_isects_pinned;
            if (auto status = validate_intersection_count(n); !status) {
                throw lfs::Exception(std::move(status).error());
            }
            return n;
        };

        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(cache.h_n_isects_pinned, d_cum_tiles + n_elements - 1,
                            sizeof(int64_t), cudaMemcpyDeviceToHost, stream),
            "gsplat intersection-count readback");
        if (cache.n_isects_ready_event) {
            LFS_CUDA_CHECK_MSG(
                cudaEventRecord(cache.n_isects_ready_event, stream),
                "gsplat n_isects event record");
            cache.n_isects_ready_event_recorded = true;
        }

        auto fill_and_sort_capacity = [&](const size_t cap, const bool exact_sort) {
            cache.ensure_isect_buffers(cap);
            const size_t sort_n = exact_sort
                                      ? std::min(cap, budget)
                                      : intersection_sort_capacity(cache.isect_capacity, budget);
            cache.ensure_sort_buffers(sort_n, stream);
            launch_fill_isect_sentinels_kernel(
                cache.isect_ids(), cache.flatten_ids(),
                static_cast<int64_t>(sort_n), sentinel_key, stream);
            launch_intersect_tile_kernel(
                means2d, radii, depths,
                nullptr, nullptr,
                C, N, nnz, packed,
                tile_size, tile_width, tile_height,
                d_cum_tiles,
                nullptr,
                cache.isect_ids(), cache.flatten_ids(),
                stream, static_cast<int64_t>(sort_n), tiles, slabs);

            int64_t* keys_out = cache.isect_ids();
            int32_t* vals_out = cache.flatten_ids();
            if (sort && sort_n > 0) {
                try {
                    radix_sort_double_buffer(
                        static_cast<int64_t>(sort_n), tile_n_bits, cam_n_bits,
                        cache.isect_ids(), cache.flatten_ids(),
                        cache.sorted_isect_ids(), cache.sorted_flatten_ids(),
                        &keys_out, &vals_out,
                        cache.cub_sort_ws_bytes, cache.cub_sort_n, cache.cub_sort_end_bit,
                        stream);
                } catch (...) {
                    cache.record_sort_use(stream);
                    throw;
                }
                cache.record_sort_use(stream);
            }
            result.isect_ids = keys_out;
            result.flatten_ids = vals_out;
            result.n_sort = static_cast<int32_t>(sort_n);
        };

        auto launch_offsets = [&]() {
            if (!isect_offsets) {
                return;
            }
            intersect_offset(
                result.isect_ids, result.n_sort,
                C, tile_width, tile_height,
                isect_offsets, stream);
        };

        if (cache.isect_capacity == 0 || exact_sort_capacity) {
            const int64_t n_isects = drain_count();
            result.n_isects = n_isects;
            if (n_isects > static_cast<int64_t>(budget)) {
                // The caller subdivides whole tiles. Never accept a truncated
                // speculative fill or allocate the full-frame pair list.
                result.isect_ids = nullptr;
                result.flatten_ids = nullptr;
                result.n_sort = 0;
                return result;
            }
            if (n_isects == 0) {
                cache.finish_call(n_isects);
                launch_offsets();
                return result;
            }
            fill_and_sort_capacity(static_cast<size_t>(n_isects), exact_sort_capacity);
            launch_offsets();
            cache.finish_call(n_isects);
            return result;
        }

        fill_and_sort_capacity(cache.isect_capacity, /*exact_sort=*/false);
        launch_offsets();
        // Count event was recorded before fill; fill/sort/offsets are already
        // queued so this wait does not drain the GPU.
        const int64_t n_isects = drain_count();
        result.n_isects = n_isects;
        if (n_isects > static_cast<int64_t>(budget)) {
            // The caller subdivides whole tiles. Never accept a truncated
            // speculative fill or allocate the full-frame pair list.
            result.isect_ids = nullptr;
            result.flatten_ids = nullptr;
            result.n_sort = 0;
            return result;
        }
        if (n_isects > static_cast<int64_t>(result.n_sort)) {
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream),
                               "gsplat intersection overflow drain");
            fill_and_sort_capacity(static_cast<size_t>(n_isects), /*exact_sort=*/false);
            launch_offsets();
        }

        cache.finish_call(n_isects);
        return result;
    }

    void intersect_offset(
        const int64_t* isect_ids,
        int32_t n_isects,
        uint32_t C,
        uint32_t tile_width,
        uint32_t tile_height,
        int32_t* isect_offsets,
        cudaStream_t stream) {
        const uint32_t n_keys = n_isects < 0 ? 0u : static_cast<uint32_t>(n_isects);
        if (n_keys == 0) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(isect_offsets, 0,
                                (static_cast<size_t>(C) * tile_height * tile_width + 1u) *
                                    sizeof(int32_t),
                                stream),
                "gsplat empty intersection-offset output");
            return;
        }

        launch_intersect_offset_kernel(
            isect_ids, n_keys,
            C, tile_width, tile_height,
            isect_offsets, stream);
    }

} // namespace gsplat_lfs
