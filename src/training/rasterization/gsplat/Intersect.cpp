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
#include <bit>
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
        thread_local bool g_omit_packed_keys64 = false;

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
            static constexpr size_t kMemInfoRefreshPeriod = 64u;

            lfs::core::VmmDeviceBuffer cum_tiles;
            // Separate 32-bit key/value VMM regions keep addresses stable as counts grow
            // while halving key storage from 8 B/pair to 4 B/pair (-8 B/pair double-buffered).
            std::optional<lfs::core::VmmDeviceBuffer> isect_ids_storage;
            std::optional<lfs::core::VmmDeviceBuffer> isect_values_storage;
            std::optional<lfs::core::VmmDeviceBuffer> sort_ids_storage;
            std::optional<lfs::core::VmmDeviceBuffer> sort_values_storage;
            // Lazily allocated ONLY when a direct intersect_tile caller asks to
            // materialize legacy 64-bit packed keys (never allocated by gsplat_rasterizer).
            std::optional<lfs::core::VmmDeviceBuffer> packed_keys64_storage;
            size_t cum_tiles_capacity_bytes = 0;
            size_t isect_capacity = 0;
            size_t sort_capacity = 0;
            size_t packed_keys64_capacity = 0;
            size_t pair_budget = 0;
            size_t cached_free_budget = 0;
            size_t calls_since_mem_info = kMemInfoRefreshPeriod;
            cudaEvent_t sort_reuse_event = nullptr;
            bool sort_reuse_event_recorded = false;
            cudaEvent_t consumer_done_event = nullptr;
            bool consumer_done_event_recorded = false;
            IntersectBlockCounts* h_counts_pinned = nullptr;
            bool h_counts_is_pinned = false;
            cudaEvent_t n_isects_ready_event = nullptr;
            bool n_isects_ready_event_recorded = false;
            size_t cub_depth_ws_bytes = 0;
            int64_t cub_depth_n = 0;
            uint32_t cub_depth_end_bit = 0;
            size_t cub_tile_u16_ws_bytes = 0;
            int64_t cub_tile_u16_n = 0;
            uint32_t cub_tile_u16_end_bit = 0;
            size_t cub_tile_u32_ws_bytes = 0;
            int64_t cub_tile_u32_n = 0;
            uint32_t cub_tile_u32_end_bit = 0;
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

            void reset_cub_queries() noexcept {
                cub_depth_ws_bytes = 0;
                cub_depth_n = 0;
                cub_depth_end_bit = 0;
                cub_tile_u16_ws_bytes = 0;
                cub_tile_u16_n = 0;
                cub_tile_u16_end_bit = 0;
                cub_tile_u32_ws_bytes = 0;
                cub_tile_u32_n = 0;
                cub_tile_u32_end_bit = 0;
            }

            void ensure_count_readback() {
                if (h_counts_pinned) {
                    return;
                }
#if CUDART_VERSION >= 11020
                void* ptr = nullptr;
                if (cudaMallocHost(&ptr, sizeof(IntersectBlockCounts)) == cudaSuccess) {
                    h_counts_pinned = static_cast<IntersectBlockCounts*>(ptr);
                    h_counts_is_pinned = true;
                    *h_counts_pinned = IntersectBlockCounts{0, 0u, 0u};
                }
#endif
                if (!h_counts_pinned) {
                    h_counts_pinned = new IntersectBlockCounts{0, 0u, 0u};
                    h_counts_is_pinned = false;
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
                                            &sort_ids_storage, &sort_values_storage,
                                            &packed_keys64_storage}) {
                    if (*storage) {
                        bytes += (*storage)->committed_bytes();
                    }
                }
                return bytes;
            }

            size_t pair_reservation_bytes(const size_t element_bytes) const {
                constexpr size_t kMaxCount =
                    static_cast<size_t>(std::numeric_limits<int32_t>::max());
                constexpr size_t kPairBytes = kMaxCount * kIntersectionPairBytes;

                size_t free_bytes = 0;
                size_t total_bytes = 0;
                LFS_CUDA_CHECK_MSG(cudaMemGetInfo(&free_bytes, &total_bytes),
                                   "gsplat VMM intersection reservation sizing");
                (void)free_bytes;
                const size_t granularity = granularity_bytes();
                const size_t reservation_budget = std::max(
                    granularity, (std::min(total_bytes, kPairBytes) / granularity) * granularity);
                const size_t element_budget = reservation_budget / kIntersectionPairBytes;
                return std::max(
                    granularity,
                    ((element_budget * element_bytes + granularity - 1) / granularity) *
                        granularity);
            }

            void refresh_pair_budget(const bool force_mem_info) {
                if (force_mem_info || cached_free_budget == 0 ||
                    calls_since_mem_info >= kMemInfoRefreshPeriod) {
                    size_t free_bytes = 0;
                    size_t total_bytes = 0;
                    LFS_CUDA_CHECK_MSG(cudaMemGetInfo(&free_bytes, &total_bytes),
                                       "gsplat pair budget");
                    (void)total_bytes;
                    // 16 bytes/pair for the two 32-bit key/value sets; keep conservative
                    // headroom for CUB, forward/backward tensors and the optimizer.
                    cached_free_budget = std::max<size_t>(
                        1, std::min<size_t>(INT32_MAX,
                                            (free_bytes + pair_committed_bytes()) / 64));
                    calls_since_mem_info = 0;
                } else {
                    ++calls_since_mem_info;
                }
                pair_budget = cached_free_budget;
                if (const auto value = lfs::core::environment::value("LFS_GSPLAT_PAIR_BUDGET")) {
                    const auto requested = lfs::core::environment::unsigned_integer<size_t>(*value);
                    if (requested && *requested > 0) {
                        pair_budget = std::min(pair_budget, *requested);
                    }
                }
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
                            self->reset_cub_queries();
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
                    if (enforce_ceiling && storage->committed_bytes() > target_bytes) {
                        decommit_vmm_buffer(*storage, 0u);
                    }
                } catch (...) {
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
                cum_tiles_capacity_bytes = cum_tiles ? cum_tiles.committed_bytes() : 0u;
                isect_capacity = isect_ids_storage && isect_values_storage &&
                                         *isect_ids_storage && *isect_values_storage
                                     ? std::min(
                                           isect_ids_storage->committed_bytes() / sizeof(uint32_t),
                                           isect_values_storage->committed_bytes() / sizeof(int32_t))
                                     : 0u;
                sort_capacity = sort_ids_storage && sort_values_storage &&
                                        *sort_ids_storage && *sort_values_storage
                                    ? std::min(
                                          sort_ids_storage->committed_bytes() / sizeof(uint32_t),
                                          sort_values_storage->committed_bytes() / sizeof(int32_t))
                                    : 0u;
                packed_keys64_capacity = packed_keys64_storage && *packed_keys64_storage
                                             ? packed_keys64_storage->committed_bytes() / sizeof(int64_t)
                                             : 0u;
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
                                              ? checked_bytes(isect_peak.peak(), sizeof(uint32_t),
                                                              "gsplat intersection trim")
                                              : 0;
                const size_t value_need = isect_peak.has_samples()
                                              ? checked_bytes(isect_peak.peak(), sizeof(int32_t),
                                                              "gsplat flatten-id trim")
                                              : 0;
                const size_t packed64_need = isect_peak.has_samples()
                                                 ? checked_bytes(isect_peak.peak(), sizeof(int64_t),
                                                                 "gsplat packed-id trim")
                                                 : 0;
                const bool should_trim =
                    exceeds_hysteresis(cum_tiles, cum_need) ||
                    (isect_ids_storage && exceeds_hysteresis(*isect_ids_storage, isect_need)) ||
                    (isect_values_storage &&
                     exceeds_hysteresis(*isect_values_storage, value_need)) ||
                    (sort_ids_storage && exceeds_hysteresis(*sort_ids_storage, isect_need)) ||
                    (sort_values_storage &&
                     exceeds_hysteresis(*sort_values_storage, value_need)) ||
                    (packed_keys64_storage &&
                     exceeds_hysteresis(*packed_keys64_storage, packed64_need));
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
                safe_decommit_optional(packed_keys64_storage, packed64_need);
                calls_since_mem_info = kMemInfoRefreshPeriod;
                trim_used_in_window = true;
            }

            void begin_call(const size_t n_elements, cudaStream_t stream) {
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
                const bool packed64_grew =
                    packed_keys64_storage && packed_keys64_storage->committed_bytes() > 0u;
                const bool vmm_grew =
                    (cum_tiles && cum_tiles.committed_bytes() > target.cum_tiles_bytes) ||
                    (isect_ids_storage && isect_ids_storage->committed_bytes() > target.isect_ids_bytes) ||
                    (isect_values_storage && isect_values_storage->committed_bytes() > target.isect_values_bytes) ||
                    (sort_ids_storage && sort_ids_storage->committed_bytes() > target.sort_ids_bytes) ||
                    (sort_values_storage && sort_values_storage->committed_bytes() > target.sort_values_bytes) ||
                    packed64_grew;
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
                    safe_decommit_optional(packed_keys64_storage, 0u, /*enforce_ceiling=*/true);
                }
                if (cub_grew || cub_trim_pending) {
                    if (release_gsplat_cub_workspace()) {
                        cub_trim_pending = false;
                    }
                    reset_cub_queries();
                }
                calls_since_mem_info = kMemInfoRefreshPeriod;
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
                    checked_bytes(target_pairs, sizeof(uint32_t), "gsplat trim pair ids"));
                const size_t val_target = align_up_gran(
                    checked_bytes(target_pairs, sizeof(int32_t), "gsplat trim pair values"));
                const size_t packed64_target = align_up_gran(
                    checked_bytes(target_pairs, sizeof(int64_t), "gsplat trim packed pair ids"));

                const bool should_trim =
                    (isect_ids_storage && isect_ids_storage->committed_bytes() > id_target) ||
                    (isect_values_storage && isect_values_storage->committed_bytes() > val_target) ||
                    (sort_ids_storage && sort_ids_storage->committed_bytes() > id_target) ||
                    (sort_values_storage && sort_values_storage->committed_bytes() > val_target) ||
                    (packed_keys64_storage && packed_keys64_storage->committed_bytes() > packed64_target);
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
                    safe_decommit_optional(packed_keys64_storage, packed64_target, /*enforce_ceiling=*/true);
                }
                if (release_gsplat_cub_workspace()) {
                    cub_trim_pending = false;
                }
                reset_cub_queries();
                calls_since_mem_info = kMemInfoRefreshPeriod;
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

            [[nodiscard]] DeadSortScratch dead_sort_scratch(
                const int32_t* const live_flatten_ids) const noexcept {
                DeadSortScratch out{};
                auto push = [&](const lfs::core::VmmDeviceBuffer& buf) {
                    if (!buf || buf.committed_bytes() == 0u || out.count >= out.regions.size()) {
                        return;
                    }
                    out.regions[out.count++] = DeadSortScratchRegion{
                        .data = buf.as<char>(),
                        .bytes = buf.committed_bytes(),
                    };
                    out.total_bytes += buf.committed_bytes();
                };
                if (isect_ids_storage) {
                    push(*isect_ids_storage);
                }
                if (sort_ids_storage) {
                    push(*sort_ids_storage);
                }
                if (isect_values_storage &&
                    isect_values_storage->as<int32_t>() != live_flatten_ids) {
                    push(*isect_values_storage);
                }
                if (sort_values_storage &&
                    sort_values_storage->as<int32_t>() != live_flatten_ids) {
                    push(*sort_values_storage);
                }
                if (cum_tiles && out.count < out.regions.size()) {
                    push(cum_tiles);
                }
                // Sort largest contiguous region first so single-buffer consumers
                // (e.g. thin_structure_workspace) hit the biggest region first.
                for (size_t i = 1; i < out.count; ++i) {
                    const DeadSortScratchRegion key = out.regions[i];
                    size_t j = i;
                    while (j > 0 && out.regions[j - 1].bytes < key.bytes) {
                        out.regions[j] = out.regions[j - 1];
                        --j;
                    }
                    out.regions[j] = key;
                }
                return out;
            }

            uint32_t* isect_keys_u32() const {
                return isect_ids_storage ? isect_ids_storage->as<uint32_t>() : nullptr;
            }

            int32_t* flatten_ids() const {
                return isect_values_storage ? isect_values_storage->as<int32_t>() : nullptr;
            }

            uint32_t* sorted_keys_u32() const {
                return sort_ids_storage ? sort_ids_storage->as<uint32_t>() : nullptr;
            }

            int32_t* sorted_flatten_ids() const {
                return sort_values_storage ? sort_values_storage->as<int32_t>() : nullptr;
            }

            int64_t* packed_keys64() const {
                return packed_keys64_storage ? packed_keys64_storage->as<int64_t>() : nullptr;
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

            void ensure_cum_tiles(const size_t n_elements, const size_t n_blocks) {
                const size_t need_bytes = std::max(
                    checked_bytes(n_elements, sizeof(int64_t), "gsplat cumulative tiles"),
                    checked_bytes(n_blocks, sizeof(IntersectBlockCounts), "gsplat block counts"));
                if (need_bytes <= cum_tiles_capacity_bytes && cum_tiles) {
                    return;
                }
                CapacitySyncGuard guard{this, /*reset_cub=*/false};
                if (!cum_tiles) {
                    cum_tiles = create_vmm_buffer(
                        pair_reservation_bytes(sizeof(int64_t)),
                        "rasterizer.gsplat.cumulative_tiles");
                }
                commit_vmm_buffer_tracked(cum_tiles, need_bytes);
            }

            void ensure_isect_buffers(const size_t n_isects) {
                if (n_isects == 0 || n_isects <= isect_capacity) {
                    return;
                }
                CapacitySyncGuard guard{this, /*reset_cub=*/true};
                if (!isect_ids_storage) {
                    isect_ids_storage = create_vmm_buffer(
                        pair_reservation_bytes(sizeof(uint32_t)),
                        "rasterizer.gsplat.intersection_ids");
                }
                commit_vmm_buffer_tracked(
                    *isect_ids_storage,
                    checked_bytes(n_isects, sizeof(uint32_t), "gsplat intersection ids"));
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

            void ensure_sort_buffers(const size_t n_isects, cudaStream_t stream) {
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
                            pair_reservation_bytes(sizeof(uint32_t)),
                            "rasterizer.gsplat.sorted_intersection_ids");
                    }
                    commit_vmm_buffer_tracked(
                        *sort_ids_storage,
                        checked_bytes(n_isects, sizeof(uint32_t),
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

            void ensure_packed_keys64(const size_t n_isects) {
                if (n_isects == 0 || n_isects <= packed_keys64_capacity) {
                    return;
                }
                CapacitySyncGuard guard{this, /*reset_cub=*/false};
                if (!packed_keys64_storage) {
                    packed_keys64_storage = create_vmm_buffer(
                        pair_reservation_bytes(sizeof(int64_t)),
                        "rasterizer.gsplat.packed_intersection_ids64");
                }
                commit_vmm_buffer_tracked(
                    *packed_keys64_storage,
                    checked_bytes(n_isects, sizeof(int64_t), "gsplat packed intersection ids64"));
            }

            void record_sort_use(cudaStream_t stream) {
                LFS_ASSERT(sort_reuse_event != nullptr);
                const cudaError_t status = cudaEventRecord(sort_reuse_event, stream);
                if (status != cudaSuccess) {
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
                packed_keys64_storage.reset();
                cum_tiles_capacity_bytes = 0;
                isect_capacity = 0;
                sort_capacity = 0;
                packed_keys64_capacity = 0;
                pair_budget = 0;
                cached_free_budget = 0;
                calls_since_mem_info = kMemInfoRefreshPeriod;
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
                reset_cub_queries();
                sort_reuse_event_recorded = false;
                consumer_done_event_recorded = false;
                n_isects_ready_event_recorded = false;
                destroy_cuda_event(sort_reuse_event, "cudaEventDestroy(gsplat sort cache)");
                destroy_cuda_event(consumer_done_event, "cudaEventDestroy(gsplat consumer cache)");
                release_count_readback();
                const bool cub_released = release_gsplat_cub_workspace();
                const bool color_grad_released = release_gsplat_color_grad_workspace();
                const bool ray_released = release_gsplat_ray_workspace();
                return !cum_tiles && !isect_ids_storage && !isect_values_storage &&
                       !sort_ids_storage && !sort_values_storage && !packed_keys64_storage &&
                       sort_reuse_event == nullptr && consumer_done_event == nullptr &&
                       n_isects_ready_event == nullptr && h_counts_pinned == nullptr &&
                       cub_released && color_grad_released && ray_released;
            }

            void release_count_readback() noexcept {
                destroy_cuda_event(n_isects_ready_event, "cudaEventDestroy(gsplat count cache)");
                if (h_counts_pinned) {
                    if (h_counts_is_pinned) {
                        if (!lfs::core::gpu_process_teardown_started()) {
                            (void)cudaFreeHost(h_counts_pinned);
                        }
                    } else {
                        delete h_counts_pinned;
                    }
                    h_counts_pinned = nullptr;
                    h_counts_is_pinned = false;
                }
            }

            ~IntersectBufferCache() { release(); }
        };

        IntersectBufferCache& get_cache() {
            static thread_local IntersectBufferCache cache;
            return cache;
        }
    } // namespace

    ScopedIntersectOmitPackedKeys::ScopedIntersectOmitPackedKeys(const bool omit) noexcept
        : previous_(g_omit_packed_keys64) {
        g_omit_packed_keys64 = omit;
    }

    ScopedIntersectOmitPackedKeys::~ScopedIntersectOmitPackedKeys() noexcept {
        g_omit_packed_keys64 = previous_;
    }

    DeadSortScratch gsplat_dead_sort_scratch(const int32_t* const live_flatten_ids) noexcept {
        return get_cache().dead_sort_scratch(live_flatten_ids);
    }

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

    IntersectCountState intersect_tile_count_async(
        const float* means2d,
        const int32_t* radii,
        const int32_t* camera_ids,
        const int32_t* gaussian_ids,
        const uint32_t C,
        const uint32_t N,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        int32_t* tiles_per_gauss_out,
        cudaStream_t stream,
        const TileRange tiles,
        const float* slabs,
        const size_t min_pair_budget) {
        auto bounds_failure = [](const std::string& message,
                                 const lfs::ErrorCode code = lfs::ErrorCode::BoundsViolation) {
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

        const uint32_t n_elements = packed ? 0u : static_cast<uint32_t>(dense_elements);
        const uint32_t nnz = 0u;
        const uint32_t n_tiles = static_cast<uint32_t>(tile_count);
        const uint32_t tile_n_bits = static_cast<uint32_t>(floor(log2(n_tiles))) + 1u;
        const uint32_t cam_n_bits =
            C > 1u ? static_cast<uint32_t>(floor(log2(C))) + 1u : 0u;
        if (tile_n_bits + cam_n_bits > 32u) {
            bounds_failure("gsplat camera/tile key exceeds 64 bits");
        }

        IntersectCountState state{};
        state.C = C;
        state.N = N;
        state.nnz = nnz;
        state.n_elements = n_elements;
        state.tile_size = tile_size;
        state.tile_width = tile_width;
        state.tile_height = tile_height;
        state.n_tiles = n_tiles;
        state.tile_n_bits = tile_n_bits;
        state.cam_n_bits = cam_n_bits;
        state.tiles = tiles;
        state.slabs = slabs;
        state.packed = packed;
        state.single_tile =
            n_tiles == 1u || (tiles.end != UINT32_MAX && tiles.end - tiles.begin == 1u);

        if (n_elements == 0u && nnz == 0u) {
            state.empty = true;
            return state;
        }
        state.empty = false;

        auto& cache = get_cache();
        cache.begin_call(n_elements, stream);
        cache.refresh_pair_budget(/*force_mem_info=*/false);

        const size_t base_budget = state.single_tile
                                       ? std::max<size_t>(n_elements, cache.pair_budget)
                                       : cache.pair_budget;
        state.budget = std::min<size_t>(INT32_MAX, std::max(base_budget, min_pair_budget));
        state.min_pair_budget = min_pair_budget;

        constexpr uint32_t kBlockThreads = 256u;
        state.n_blocks = (n_elements + kBlockThreads - 1u) / kBlockThreads;
        cache.ensure_cum_tiles(n_elements, state.n_blocks);
        auto* const d_block_counts = cache.cum_tiles.as<IntersectBlockCounts>();

        launch_intersect_tile_count_blocks_kernel(
            means2d, radii, C, N, nnz, packed,
            tile_size, tile_width, tile_height,
            tiles_per_gauss_out, d_block_counts,
            stream, tiles, slabs);

        scan_intersect_block_counts_gpu(d_block_counts, state.n_blocks, stream);

        LFS_ASSERT_MSG(cache.h_counts_pinned != nullptr,
                       "gsplat intersection cache missing pinned count slot");
        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(cache.h_counts_pinned, d_block_counts + (state.n_blocks - 1u),
                            sizeof(IntersectBlockCounts), cudaMemcpyDeviceToHost, stream),
            "gsplat intersection-count readback");
        if (cache.n_isects_ready_event) {
            LFS_CUDA_CHECK_MSG(
                cudaEventRecord(cache.n_isects_ready_event, stream),
                "gsplat n_isects event record");
            cache.n_isects_ready_event_recorded = true;
        }
        return state;
    }

    IntersectTileResult intersect_tile_finish_sort(
        const IntersectCountState& state,
        const float* means2d,
        const int32_t* radii,
        const float* depths,
        const bool sort,
        int32_t* tiles_per_gauss_out,
        cudaStream_t stream,
        int32_t* isect_offsets,
        const bool exact_sort_capacity,
        const bool materialize_64bit_keys) {
        (void)exact_sort_capacity; // 2-stage sort always sorts exact n_isects with 0 sentinel waste.

        IntersectTileResult result = {};
        result.tiles_per_gauss = tiles_per_gauss_out;
        result.isect_ids = nullptr;
        result.flatten_ids = nullptr;
        result.n_isects = 0;
        result.n_sort = 0;

        if (state.empty) {
            if (isect_offsets) {
                const size_t offset_count =
                    static_cast<size_t>(state.C) * static_cast<size_t>(state.n_tiles) + 1u;
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(isect_offsets, 0, offset_count * sizeof(int32_t), stream),
                    "gsplat empty intersection-offset output");
            }
            return result;
        }

        auto& cache = get_cache();
        if (cache.n_isects_ready_event) {
            LFS_CUDA_CHECK_MSG(
                cudaEventSynchronize(cache.n_isects_ready_event),
                "gsplat n_isects event wait");
        } else {
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream),
                               "gsplat intersection-count stream sync");
        }

        const IntersectBlockCounts counts = *cache.h_counts_pinned;
        if (auto status = validate_intersection_count(counts.isects); !status) {
            throw lfs::Exception(std::move(status).error());
        }
        if (auto status = validate_visible_count(counts.vis, counts.isects, state.n_elements);
            !status) {
            throw lfs::Exception(std::move(status).error());
        }

        const int64_t n_isects = counts.isects;
        const uint32_t n_vis = counts.vis;
        result.n_isects = n_isects;

        size_t effective_budget = state.budget;
        if (n_isects > static_cast<int64_t>(effective_budget)) {
            // Re-check live free VRAM before rejecting a frame on a throttled budget.
            cache.refresh_pair_budget(/*force_mem_info=*/true);
            const size_t refreshed_base = state.single_tile
                                              ? std::max<size_t>(state.n_elements, cache.pair_budget)
                                              : cache.pair_budget;
            effective_budget =
                std::min<size_t>(INT32_MAX, std::max(refreshed_base, state.min_pair_budget));
        }

        if (n_isects > static_cast<int64_t>(effective_budget)) {
            result.isect_ids = nullptr;
            result.flatten_ids = nullptr;
            result.n_sort = 0;
            return result;
        }

        if (n_isects == 0 || n_vis == 0u) {
            cache.finish_call(0);
            if (isect_offsets) {
                const size_t offset_count =
                    static_cast<size_t>(state.C) * static_cast<size_t>(state.n_tiles) + 1u;
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(isect_offsets, 0, offset_count * sizeof(int32_t), stream),
                    "gsplat empty intersection-offset output");
            }
            return result;
        }

        const size_t sort_n = static_cast<size_t>(n_isects);
        cache.ensure_isect_buffers(sort_n);
        cache.ensure_sort_buffers(sort_n, stream);

        uint32_t* const k0 = cache.isect_keys_u32();
        int32_t* const v0 = cache.flatten_ids();
        uint32_t* const k1 = cache.sorted_keys_u32();
        int32_t* const v1 = cache.sorted_flatten_ids();
        auto* const d_cum_tiles = cache.cum_tiles.as<int64_t>();
        const auto* const d_block_counts = cache.cum_tiles.as<const IntersectBlockCounts>();

        if (!sort) {
            compute_cumsum_gpu(tiles_per_gauss_out, d_cum_tiles, state.n_elements, stream);
            launch_intersect_tile_emit_unsorted_u32_kernel(
                means2d, radii, nullptr, d_cum_tiles,
                state.C, state.N, state.nnz, state.packed,
                state.tile_size, state.tile_width, state.tile_height, state.tile_n_bits,
                k0, v0, n_isects, stream, state.tiles, state.slabs);
            if (isect_offsets) {
                launch_intersect_offset_u32_kernel(
                    k0, static_cast<uint32_t>(n_isects),
                    state.C, state.tile_width, state.tile_height,
                    isect_offsets, stream);
            }
            if (materialize_64bit_keys) {
                cache.ensure_packed_keys64(sort_n);
                launch_pack_isect_ids64_u32_kernel(
                    k0, v0, depths, static_cast<uint32_t>(n_isects),
                    cache.packed_keys64(), stream);
                result.isect_ids = cache.packed_keys64();
            }
            result.flatten_ids = v0;
            result.n_sort = static_cast<int32_t>(n_isects);
            cache.finish_call(n_isects);
            return result;
        }

        // Stage 1a: deterministically compact visible primitives (ascending idx order)
        // directly into the leading n_vis <= n_isects slots of (k0, v0) with 0 extra VRAM.
        launch_collect_visible_depth_keys_kernel(
            tiles_per_gauss_out, depths, d_block_counts,
            state.n_elements, k0, v0, stream);

        // Stage 1b: 32-bit stable radix sort of n_vis visible primitives by uint32 depth bits.
        uint32_t* depth_keys_cur = k0;
        int32_t* sorted_vis_ids = v0;
        if (n_vis > 1u) {
            try {
                radix_sort_pairs_u32_double_buffer(
                    static_cast<int64_t>(n_vis), 32u,
                    k0, v0, k1, v1,
                    &depth_keys_cur, &sorted_vis_ids,
                    cache.cub_depth_ws_bytes, cache.cub_depth_n, cache.cub_depth_end_bit,
                    stream);
            } catch (...) {
                cache.record_sort_use(stream);
                throw;
            }
        }
        (void)depth_keys_cur;

        // Emit flatten_ids into the value buffer disjoint from sorted_vis_ids so
        // sorted_vis_ids remains untouched while emitting, then acts as alternate in Stage 2b.
        int32_t* const emit_vals = (sorted_vis_ids == v0) ? v1 : v0;
        int32_t* const sort_vals_alt = sorted_vis_ids;

        // Stage 1c: prefix sum of tiles_per_gauss[sorted_vis_ids[k]] into cum_tiles[0..n_vis-1].
        if (n_vis > 1u) {
            compute_gathered_cumsum_gpu(
                tiles_per_gauss_out, sorted_vis_ids, d_cum_tiles, n_vis, stream);
        }

        // Stage 2: emit depth-ordered (tile_key, flatten_id) pairs and run stable radix sort
        // on tile_key only. Use 16-bit keys (in the leading half of k0/k1) whenever C == 1 and
        // n_tiles <= 65536 (<= 2 Onesweep passes @ 6 B/pair vs 6 passes @ 12 B/pair for 64-bit).
        const bool use_u16_tile_keys = (state.C == 1u && state.n_tiles <= 65536u);
        int32_t* vals_out = emit_vals;

        if (use_u16_tile_keys) {
            auto* const k0_u16 = reinterpret_cast<uint16_t*>(k0);
            auto* const k1_u16 = reinterpret_cast<uint16_t*>(k1);
            launch_intersect_tile_emit_u16_kernel(
                means2d, radii, sorted_vis_ids, d_cum_tiles, n_vis,
                state.tile_size, state.tile_width, state.tile_height,
                k0_u16, emit_vals, n_isects, stream, state.tiles, state.slabs);

            uint16_t* keys_out_u16 = k0_u16;
            if (state.n_tiles > 1u && n_isects > 1) {
                const uint32_t sort_end_bit =
                    static_cast<uint32_t>(std::bit_width(state.n_tiles - 1u));
                try {
                    radix_sort_pairs_u16_double_buffer(
                        n_isects, sort_end_bit,
                        k0_u16, emit_vals, k1_u16, sort_vals_alt,
                        &keys_out_u16, &vals_out,
                        cache.cub_tile_u16_ws_bytes, cache.cub_tile_u16_n,
                        cache.cub_tile_u16_end_bit, stream);
                } catch (...) {
                    cache.record_sort_use(stream);
                    throw;
                }
            }
            cache.record_sort_use(stream);

            if (isect_offsets) {
                launch_intersect_offset_u16_kernel(
                    keys_out_u16, static_cast<uint32_t>(n_isects),
                    state.tile_width, state.tile_height, isect_offsets, stream);
            }
            if (materialize_64bit_keys) {
                cache.ensure_packed_keys64(sort_n);
                launch_pack_isect_ids64_u16_kernel(
                    keys_out_u16, vals_out, depths, static_cast<uint32_t>(n_isects),
                    cache.packed_keys64(), stream);
                result.isect_ids = cache.packed_keys64();
            }
        } else {
            launch_intersect_tile_emit_u32_kernel(
                means2d, radii, nullptr, sorted_vis_ids, d_cum_tiles,
                state.C, state.N, n_vis, state.packed,
                state.tile_size, state.tile_width, state.tile_height, state.tile_n_bits,
                k0, emit_vals, n_isects, stream, state.tiles, state.slabs);

            uint32_t* keys_out_u32 = k0;
            if ((state.C > 1u || state.n_tiles > 1u) && n_isects > 1) {
                const uint32_t sort_end_bit =
                    (state.C == 1u)
                        ? static_cast<uint32_t>(std::bit_width(state.n_tiles - 1u))
                        : (state.tile_n_bits + state.cam_n_bits);
                try {
                    radix_sort_pairs_u32_double_buffer(
                        n_isects, sort_end_bit,
                        k0, emit_vals, k1, sort_vals_alt,
                        &keys_out_u32, &vals_out,
                        cache.cub_tile_u32_ws_bytes, cache.cub_tile_u32_n,
                        cache.cub_tile_u32_end_bit, stream);
                } catch (...) {
                    cache.record_sort_use(stream);
                    throw;
                }
            }
            cache.record_sort_use(stream);

            if (isect_offsets) {
                launch_intersect_offset_u32_kernel(
                    keys_out_u32, static_cast<uint32_t>(n_isects),
                    state.C, state.tile_width, state.tile_height, isect_offsets, stream);
            }
            if (materialize_64bit_keys) {
                cache.ensure_packed_keys64(sort_n);
                launch_pack_isect_ids64_u32_kernel(
                    keys_out_u32, vals_out, depths, static_cast<uint32_t>(n_isects),
                    cache.packed_keys64(), stream);
                result.isect_ids = cache.packed_keys64();
            }
        }

        result.flatten_ids = vals_out;
        result.n_sort = static_cast<int32_t>(n_isects);
        cache.finish_call(n_isects);
        return result;
    }

    IntersectTileResult intersect_tile(
        const float* means2d,
        const int32_t* radii,
        const float* depths,
        const int32_t* camera_ids,
        const int32_t* gaussian_ids,
        const uint32_t C,
        const uint32_t N,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        const bool sort,
        int32_t* tiles_per_gauss_out,
        cudaStream_t stream,
        int32_t* isect_offsets,
        const TileRange tiles,
        const float* slabs,
        const bool exact_sort_capacity,
        const size_t min_pair_budget) {
        const auto count_state = intersect_tile_count_async(
            means2d, radii, camera_ids, gaussian_ids,
            C, N, tile_size, tile_width, tile_height,
            tiles_per_gauss_out, stream, tiles, slabs, min_pair_budget);
        return intersect_tile_finish_sort(
            count_state, means2d, radii, depths, sort,
            tiles_per_gauss_out, stream, isect_offsets,
            exact_sort_capacity, /*materialize_64bit_keys=*/!g_omit_packed_keys64);
    }

    void intersect_offset(
        const int64_t* isect_ids,
        const int32_t n_isects,
        const uint32_t C,
        const uint32_t tile_width,
        const uint32_t tile_height,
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
