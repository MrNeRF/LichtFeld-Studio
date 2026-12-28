/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "vksplat_viewport_renderer.hpp"
#include "core/native_fs.hpp"
#include "rendering/rasterizer/vulkan/src/display_color.h"

#include "lod_page_dequant_cuda.hpp"

#include "core/assert.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/executable_path.hpp"
#include "core/exportable_storage.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/path_utils.hpp"
#include "core/sh_value_quant.hpp"
#include "core/splat_data_transform.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "io/formats/rad.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/rasterizer/vulkan/src/custom_effect_layout.h"
#include "rendering/rasterizer/vulkan/src/indirect_layout.h"
#include "rendering/rasterizer/vulkan/src/viewport_scratch_bucket.h"
#include "rendering/rasterizer/vulkan/src/visible_mask.h"
#include "rendering/vulkan_wait.hpp"
#include "shaders/shader_service.hpp"
#include "viewport/vksplat_compose.comp.spv.h"
#include "vksplat_input_packer.hpp"
#include "vksplat_overlay_params.hpp"
#include "vksplat_shared_scratch_install.hpp"
#include "vulkan_external_tensor.hpp"
#include "window/vulkan_result.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <glm/glm.hpp>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <source_location>
#include <stdexcept>
#include <stop_token>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace lfs::vis {
    namespace {
        std::map<std::string, std::string> makeVkSplatSpirvPaths();
    }

    void preloadVkSplatSpirvFiles() {
        const auto paths = makeVkSplatSpirvPaths();
        std::vector<std::string> unique_paths;
        unique_paths.reserve(paths.size());
        for (const auto& [unused_name, path] : paths) {
            (void)unused_name;
            if (std::find(unique_paths.begin(), unique_paths.end(), path) == unique_paths.end())
                unique_paths.push_back(path);
        }
        preloadSpirvFiles(unique_paths);
    }

    namespace {
        namespace indirect = lfs::rendering::vulkan::indirect_layout;

        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        constexpr std::uint32_t kVkSplatCameraModelPinhole = 0u;
        constexpr std::uint32_t kVkSplatCameraModelOrthographic = 1u;
        constexpr std::uint32_t kVkSplatCameraModelEquirectangular = 3u;
        constexpr std::uint32_t kVkSplatProjectionModeShift = 8u;
        constexpr std::uint32_t kVkSplatProjectionModeGut = 1u;
        constexpr std::uint32_t kVkSplatRayQuadFlag = kCameraModelRayQuadFlag;
        constexpr std::uint32_t kRingPickNoHit = std::numeric_limits<std::uint32_t>::max();
        constexpr std::uint32_t kRingPickPhaseNone = 0u;
        constexpr std::uint32_t kRingPickPhaseFindMin = 1u;
        constexpr std::uint32_t kRingPickPhaseWritePick = 2u;
        constexpr std::uint32_t kRingPickPhaseMarkWinners = 3u;
        // Readback frames of deferred-wants-with-zero-admissions before the
        // pool counts as frozen: long enough to outlast the publish
        // protection window (3) and the eviction freshness window (12), so
        // only a genuinely unevictable pool qualifies.
        constexpr std::uint32_t kLodAdmissionFrozenFrames = 30u;

        // Bytes one pool page occupies on the GPU: canonical quantized
        // page-input regions (mirrors ensureLodPageInputStorage's layout)
        // plus the per-node traversal metadata (bounds 16 B + links 16 B).
        std::size_t lodPageDeviceBytes(const lfs::core::SplatData& splat_data) {
            const std::size_t page_splats = LodPageCache::kChunkSplats;
            const std::uint32_t layout_rest =
                static_cast<std::uint32_t>(splat_data.max_sh_coeffs_rest());
            std::size_t bytes = page_splats * (lodq::kXyzBytes + lodq::kSh0Bytes +
                                               lodq::kRotationBytes + lodq::kScalingBytes +
                                               lodq::kOpacityBytes);
            bytes += layout_rest == 0u
                         ? 4u * sizeof(float)
                         : lfs::core::sh_swizzled_byte_count(page_splats, layout_rest) / 4u;
            bytes += lodq::kPageFrameBytes;
            bytes += page_splats * (lodq::kMetaBoundsBytes + lodq::kMetaLinksBytes);
            return bytes;
        }

        std::size_t requestedLodPhysicalPages(const std::size_t logical_chunks,
                                              const lfs::core::SplatData& splat_data,
                                              const std::size_t pool_budget_splats,
                                              const float pool_vram_fraction,
                                              const std::size_t current_pool_pages) {
            if (logical_chunks == 0 || splat_data.has_deleted_mask()) {
                return logical_chunks;
            }
            const bool rad_backed = splat_data.lod_tree && splat_data.lod_tree->rad_source.valid();
            const bool host_resident_leaves =
                rad_backed && splat_data.means_raw().device() != lfs::core::Device::CUDA;
            const bool out_of_core =
                rad_backed &&
                splat_data.lod_tree->total_nodes() > static_cast<std::size_t>(splat_data.size());
            if (!out_of_core && !host_resident_leaves) {
                // Tensors live in VRAM (non-RAD, or RAD fully migrated at
                // load): a bounded pool would only add double residency.
                return logical_chunks;
            }
            if (!out_of_core && pool_budget_splats > 0) {
                // Explicit splat budget for host-resident streaming.
                constexpr std::size_t kMinBudgetPoolPages = 2048;
                const std::size_t budget_pages =
                    (pool_budget_splats + LodPageCache::kChunkSplats - 1) / LodPageCache::kChunkSplats;
                return std::clamp(budget_pages, std::min(kMinBudgetPoolPages, logical_chunks),
                                  logical_chunks);
            }
            // Out-of-core, or host-resident leaves on auto budget: the pool is
            // real VRAM the renderer must share — size it from headroom. A
            // host-resident model previously fell through to a FULL pool here,
            // which allocates pages x page_bytes regardless of free VRAM
            // (issue #1295: 94K pages = 16.6 GB on a card with 11.8 free).
            {
                // Only a coarse LOD prefix is host-resident, so the pool must
                // hold the cut's whole working set or streaming thrashes. Size
                // it from VRAM headroom; the splat-count budget setting was
                // tuned for host-resident streaming and is far too small here.
                constexpr std::size_t kMinPoolPages = 2048;
                const std::size_t page_bytes = std::max<std::size_t>(lodPageDeviceBytes(splat_data), 1);
                std::size_t free_bytes = 0;
                std::size_t total_bytes = 0;
                if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && free_bytes > 0) {
                    // The current pool's own allocation counts as available to
                    // its replacement, otherwise resizing feeds back on itself.
                    const double budget_bytes =
                        (static_cast<double>(free_bytes) +
                         static_cast<double>(current_pool_pages) * static_cast<double>(page_bytes)) *
                        std::clamp(pool_vram_fraction, 0.05f, 0.9f);
                    auto budget_pages =
                        static_cast<std::size_t>(budget_bytes / static_cast<double>(page_bytes));
                    // Scratch/ring reallocations wobble the free-VRAM reading
                    // by a few pages between frames; an unquantized re-derive
                    // reconfigure-loops (each pool reset moves free VRAM,
                    // landing on a new count, resetting again). Page-quantum
                    // steps absorb the wobble so the re-derive is idempotent.
                    constexpr std::size_t kPoolPageQuantum = 512;
                    budget_pages -= budget_pages % kPoolPageQuantum;
                    return std::clamp(budget_pages,
                                      std::min(kMinPoolPages, logical_chunks),
                                      logical_chunks);
                }
                LOG_ERROR("LOD pool sizing: cudaMemGetInfo failed; using minimum pool");
                return std::min(kMinPoolPages, logical_chunks);
            }
        }

        std::vector<std::uint32_t> collectProtectedLodChunks(
            const lfs::rendering::ViewportRenderRequest& request,
            const std::size_t chunk_count) {
            std::vector<std::uint32_t> protected_chunks;
            if (request.lod_logical_indices == nullptr || request.lod_count == 0 || chunk_count == 0) {
                return protected_chunks;
            }

            protected_chunks.reserve(std::min(request.lod_count, chunk_count));
            for (std::size_t i = 0; i < request.lod_count; ++i) {
                const std::uint32_t chunk =
                    request.lod_logical_indices[i] /
                    static_cast<std::uint32_t>(LodPageCache::kChunkSplats);
                if (chunk < chunk_count) {
                    protected_chunks.push_back(chunk);
                }
            }
            std::sort(protected_chunks.begin(), protected_chunks.end());
            protected_chunks.erase(std::unique(protected_chunks.begin(), protected_chunks.end()),
                                   protected_chunks.end());
            return protected_chunks;
        }

        template <typename Fn>
        class ScopeExit final {
        public:
            explicit ScopeExit(Fn fn) : fn_(std::move(fn)) {}
            ScopeExit(const ScopeExit&) = delete;
            ScopeExit& operator=(const ScopeExit&) = delete;

            ScopeExit(ScopeExit&& other) noexcept
                : fn_(std::move(other.fn_)),
                  active_(std::exchange(other.active_, false)) {}

            ~ScopeExit() {
                if (active_) {
                    fn_();
                }
            }

        private:
            Fn fn_;
            bool active_ = true;
        };

        class RasterizerArenaRenderGuard final {
        public:
            RasterizerArenaRenderGuard(
                lfs::core::RasterizerMemoryArena::RenderHandoffToken* const handoff_token,
                const bool camera_navigating)
                : handoff_token_(handoff_token),
                  camera_navigating_(camera_navigating) {
                arena_ = &lfs::core::GlobalArenaManager::instance().get_arena();
                arena_->set_rendering_active(true);
                render_pending_ = true;
                try {
                    // Strictly non-blocking claim: the caller preflights arena
                    // readiness before entering the model-read epoch. Waiting
                    // here would stall the GUI thread or deadlock on refining
                    // iterations where training holds the arena while wanting
                    // the exclusive render lock our caller's shared lock excludes.
                    const auto token = handoff_token ? *handoff_token : 0;
                    auto frame_id = arena_->try_begin_render_frame(token);
                    if (!frame_id) {
                        // Callers park and retry non-blockingly via
                        // queueSharedScratchRetry / pollParkedArenaRetry.
                        throw std::runtime_error("rasterizer arena is busy");
                    }
                    if (handoff_token && token != 0) {
                        *handoff_token = 0;
                    }
                    frame_id_ = *frame_id;
                    arena_generation_ = arena_->turn_budget_generation();
                    frame_active_ = true;
                    // The guard claims the same offset-zero epoch as FastGS.
                    // The arena assertion covers the existing CUDA-event or
                    // imported Vulkan-timeline handoff before Vulkan records
                    // any reads from the shared block.
                    arena_->assert_frame_handoff(frame_id_);
                    arena_->set_rendering_active(false);
                    render_pending_ = false;
                } catch (...) {
                    if (render_pending_) {
                        arena_->set_rendering_active(false);
                    }
                    arena_ = nullptr;
                    throw;
                }
            }

            RasterizerArenaRenderGuard(const RasterizerArenaRenderGuard&) = delete;
            RasterizerArenaRenderGuard& operator=(const RasterizerArenaRenderGuard&) = delete;
            RasterizerArenaRenderGuard(RasterizerArenaRenderGuard&&) = delete;
            RasterizerArenaRenderGuard& operator=(RasterizerArenaRenderGuard&&) = delete;

            ~RasterizerArenaRenderGuard() {
                if (!arena_) {
                    return;
                }
                if (frame_active_) {
                    std::optional<std::uint32_t> owed;
                    if (camera_navigating_) {
                        const auto stats = arena_->turn_stats();
                        owed = trainingTurnsPerViewerFrame(stats.viewer_turn_ms + stats.viewer_record_ms, stats.training_step_ms);
                    }
                    releaseViewerArenaFrame(*arena_, frame_id_, handoff_token_, owed);
                }
            }

            // Called after Vulkan submission. Queue its completion wait after
            // the input uploads; the arena admits its next tenant only after
            // that wait's event completes. A device sync alone cannot observe
            // Vulkan work still reading the shared scratch.
            void awaitVulkanRelease(cudaExternalSemaphore_t semaphore, std::uint64_t value, cudaStream_t stream) const {
                if (arena_ && frame_active_ && semaphore != nullptr) {
                    arena_->await_external_release(semaphore, value, stream);
                }
            }

            void abandonExternalBacking(const void* device_ptr) const noexcept {
                if (arena_ && frame_active_ && device_ptr != nullptr) {
                    arena_->abandon_external_backing_for_frame(frame_id_, device_ptr);
                }
            }

            [[nodiscard]] std::uint64_t arenaGeneration() const noexcept {
                return arena_generation_;
            }

        private:
            lfs::core::RasterizerMemoryArena* arena_ = nullptr;
            lfs::core::RasterizerMemoryArena::RenderHandoffToken* handoff_token_ = nullptr;
            bool camera_navigating_ = false;
            std::uint64_t frame_id_ = 0;
            std::uint64_t arena_generation_ = 0;
            bool frame_active_ = false;
            bool render_pending_ = false;
        };

        [[nodiscard]] std::string vkError(
            const std::string_view operation,
            const VkResult result,
            const std::string_view details = {},
            const std::source_location location = std::source_location::current()) {
            return formatVkCheckFailure(
                operation,
                result,
                details,
                location.file_name(),
                static_cast<int>(location.line()));
        }

        [[nodiscard]] const char* waitOutcomeLabel(
            const lfs::rendering::WaitOutcome outcome) noexcept {
            using lfs::rendering::WaitOutcome;
            switch (outcome) {
            case WaitOutcome::Ready: return "Ready";
            case WaitOutcome::Cancelled: return "Cancelled";
            case WaitOutcome::Shutdown: return "Shutdown";
            case WaitOutcome::Quarantined: return "Quarantined";
            }
            return "Unknown";
        }

        [[nodiscard]] std::string formatWaitFailure(
            const lfs::Result<lfs::rendering::WaitOutcome>& outcome) {
            if (outcome.has_value()) {
                return waitOutcomeLabel(*outcome);
            }
            return std::string(outcome.error().detail());
        }

        // Boundary bridge for APIs migrated to lfs::Result/Status while callers
        // still speak std::expected<..., std::string>.
        [[nodiscard]] std::string legacyErrorString(const lfs::Error& error) {
            if (!error.user_message().empty()) {
                return std::string(error.user_message());
            }
            if (!error.detail().empty()) {
                return std::string(error.detail());
            }
            return lfs::format_for_developer(error);
        }

        [[nodiscard]] std::optional<std::string> validateQueueSubmit(
            const std::string_view operation,
            const VkQueue queue,
            const VkSubmitInfo& submit,
            const VkFence fence,
            const bool require_fence,
            const std::source_location location = std::source_location::current()) {
            const VkTimelineSemaphoreSubmitInfo* timeline = nullptr;
            for (auto* next = static_cast<const VkBaseInStructure*>(submit.pNext);
                 next != nullptr;
                 next = next->pNext) {
                if (next->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    timeline = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(next);
                    break;
                }
            }
            const bool command_array_valid =
                submit.commandBufferCount > 0 && submit.pCommandBuffers != nullptr;
            bool command_handles_valid = command_array_valid;
            if (command_array_valid) {
                for (std::uint32_t i = 0; i < submit.commandBufferCount; ++i) {
                    command_handles_valid &= submit.pCommandBuffers[i] != VK_NULL_HANDLE;
                }
            }
            const bool wait_arrays_valid =
                submit.waitSemaphoreCount == 0 ||
                (submit.pWaitSemaphores != nullptr && submit.pWaitDstStageMask != nullptr);
            const bool signal_array_valid =
                submit.signalSemaphoreCount == 0 || submit.pSignalSemaphores != nullptr;
            const bool timeline_counts_valid =
                timeline == nullptr ||
                (timeline->waitSemaphoreValueCount == submit.waitSemaphoreCount &&
                 timeline->signalSemaphoreValueCount == submit.signalSemaphoreCount);
            const bool fence_valid = !require_fence || fence != VK_NULL_HANDLE;
            if (queue != VK_NULL_HANDLE && command_handles_valid && wait_arrays_valid &&
                signal_array_valid && timeline_counts_valid && fence_valid) {
                return std::nullopt;
            }

            return std::format(
                "{} requires a non-null queue, valid command buffers, semaphore arrays matching their counts, timeline value counts matching semaphore counts, and the requested fence (queue={:#x}, command_buffer_count={}, command_buffer_array={:#x}, first_command_buffer={:#x}, wait_semaphore_count={}, wait_semaphore_array={:#x}, wait_stage_array={:#x}, signal_semaphore_count={}, signal_semaphore_array={:#x}, timeline_present={}, timeline_wait_value_count={}, timeline_signal_value_count={}, require_fence={}, fence={:#x}) ({}:{})",
                operation,
                vkHandleValue(queue),
                submit.commandBufferCount,
                reinterpret_cast<std::uintptr_t>(submit.pCommandBuffers),
                submit.commandBufferCount > 0 && submit.pCommandBuffers != nullptr
                    ? vkHandleValue(submit.pCommandBuffers[0])
                    : 0,
                submit.waitSemaphoreCount,
                reinterpret_cast<std::uintptr_t>(submit.pWaitSemaphores),
                reinterpret_cast<std::uintptr_t>(submit.pWaitDstStageMask),
                submit.signalSemaphoreCount,
                reinterpret_cast<std::uintptr_t>(submit.pSignalSemaphores),
                timeline != nullptr,
                timeline != nullptr ? timeline->waitSemaphoreValueCount : 0,
                timeline != nullptr ? timeline->signalSemaphoreValueCount : 0,
                require_fence,
                vkHandleValue(fence),
                location.file_name(),
                location.line());
        }

        struct TimelineSubmitWait {
            VkTimelineSemaphoreSubmitInfo timeline_info{};
            VkSemaphore wait_semaphore = VK_NULL_HANDLE;
            std::uint64_t wait_value = 0;
            VkPipelineStageFlags wait_stage = 0;
            VkSemaphore signal_semaphore = VK_NULL_HANDLE;
            std::uint64_t signal_value = 0;

            void attach(VkSubmitInfo& submit_info,
                        const VkSemaphore wait_sem,
                        const std::uint64_t wait_val,
                        const VkPipelineStageFlags wait_dst_stage,
                        const VkSemaphore signal_sem = VK_NULL_HANDLE,
                        const std::uint64_t signal_val = 0) {
                wait_semaphore = wait_sem;
                wait_value = wait_val;
                wait_stage = wait_dst_stage;
                signal_semaphore = signal_sem;
                signal_value = signal_val;
                timeline_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                timeline_info.waitSemaphoreValueCount = 1;
                timeline_info.pWaitSemaphoreValues = &wait_value;
                if (signal_semaphore != VK_NULL_HANDLE) {
                    timeline_info.signalSemaphoreValueCount = 1;
                    timeline_info.pSignalSemaphoreValues = &signal_value;
                    submit_info.signalSemaphoreCount = 1;
                    submit_info.pSignalSemaphores = &signal_semaphore;
                }
                submit_info.pNext = &timeline_info;
                submit_info.waitSemaphoreCount = 1;
                submit_info.pWaitSemaphores = &wait_semaphore;
                submit_info.pWaitDstStageMask = &wait_stage;
            }
        };

        constexpr VkPipelineStageFlags kOutputImageReadbackWaitStage =
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;

        void acquireOutputImageForReadback(VulkanContext& context,
                                           const VkCommandBuffer command_buffer,
                                           const VkImage image,
                                           const std::uint64_t image_generation) {
            using AccessScope = VulkanImageBarrierTracker::AccessScope;
            constexpr AccessScope external_producer{};
            constexpr AccessScope transfer_read{
                VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            };
            // Acquire half of the compute→readback semaphore dependency. TOP_OF_PIPE
            // (or TRANSFER) on the submit wait prevents this leading layout transition
            // from executing early; empty source scope, transfer-only destination.
            context.imageBarriers().transitionImage(command_buffer,
                                                    image,
                                                    image_generation,
                                                    VK_IMAGE_ASPECT_COLOR_BIT,
                                                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                    external_producer,
                                                    transfer_read);
        }

        // Transfer-queue cmdbufs must not emit fragment stages. Clamp restore scopes
        // to TRANSFER/ALL_COMMANDS (never FRAGMENT_SHADER from SHADER_READ_ONLY).
        void restoreOutputImageAfterReadback(VulkanContext& context,
                                             const VkCommandBuffer command_buffer,
                                             const VkImage image,
                                             const std::uint64_t image_generation,
                                             const VkImageLayout restore_layout,
                                             const bool transfer_queue) {
            using AccessScope = VulkanImageBarrierTracker::AccessScope;
            if (!transfer_queue) {
                context.imageBarriers().transitionImage(command_buffer,
                                                        image,
                                                        image_generation,
                                                        VK_IMAGE_ASPECT_COLOR_BIT,
                                                        restore_layout);
                return;
            }
            constexpr AccessScope transfer_write{
                VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
            };
            constexpr AccessScope all_commands_read{
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_READ_BIT,
            };
            context.imageBarriers().transitionImage(command_buffer,
                                                    image,
                                                    image_generation,
                                                    VK_IMAGE_ASPECT_COLOR_BIT,
                                                    restore_layout,
                                                    transfer_write,
                                                    all_commands_read);
        }

        // Retire GUI frames that may still fragment-sample a published Main/split
        // output image before a readback layout transition. Preview images are
        // never bound by the viewport pass, so they skip the consumer wait.
        [[nodiscard]] bool waitForOutputImageConsumers(VulkanContext& context,
                                                       const VksplatViewportRenderer::OutputSlot slot) {
            if (slot == VksplatViewportRenderer::OutputSlot::Preview) {
                return true;
            }
            const std::uint64_t serial = context.lastFrameSubmitSerial();
            return context.waitForRetiredFrameSubmitSerial(serial);
        }

        void recordUpdateBufferChunks(
            VkCommandBuffer command_buffer,
            const _VulkanBuffer& dst,
            const void* src_data,
            const std::size_t byte_size,
            const std::size_t dst_byte_offset = 0) {
            if (command_buffer == VK_NULL_HANDLE || dst.buffer == VK_NULL_HANDLE ||
                src_data == nullptr || byte_size == 0 ||
                dst_byte_offset > dst.size || byte_size > dst.size - dst_byte_offset ||
                !dst.containsRange(dst_byte_offset, byte_size)) {
                throw std::logic_error(std::format(
                    "VkSplat buffer update requires live handles and a range within both the view and backing buffer (command_buffer={:#x}, destination_buffer={:#x}, source={:#x}, backing_size={}, view_offset={}, view_capacity={}, view_size={}, destination_byte_offset={}, update_size={}, label='{}') ({}:{})",
                    vkHandleValue(command_buffer),
                    vkHandleValue(dst.buffer),
                    reinterpret_cast<std::uintptr_t>(src_data),
                    dst.allocSize,
                    dst.offset,
                    dst.capacity,
                    dst.size,
                    dst_byte_offset,
                    byte_size,
                    dst.label != nullptr ? dst.label : "<unnamed>",
                    __FILE__,
                    __LINE__));
            }
            if ((dst.offset + dst_byte_offset) % 4 != 0 || byte_size % 4 != 0) {
                throw std::logic_error(std::format(
                    "vkCmdUpdateBuffer requires 4-byte-aligned offset and size (destination_buffer={:#x}, absolute_offset={}, update_size={}, view_offset={}, destination_byte_offset={}, label='{}') ({}:{})",
                    vkHandleValue(dst.buffer),
                    dst.offset + dst_byte_offset,
                    byte_size,
                    dst.offset,
                    dst_byte_offset,
                    dst.label != nullptr ? dst.label : "<unnamed>",
                    __FILE__,
                    __LINE__));
            }

            // Vulkan requires vkCmdUpdateBuffer update chunks <= 65536 bytes and
            // 4-byte aligned.
            constexpr std::size_t kMaxUpdateBytes = 65536;
            const auto* src = static_cast<const std::uint8_t*>(src_data);
            std::size_t offset = 0;
            while (offset < byte_size) {
                const std::size_t chunk = std::min(kMaxUpdateBytes, byte_size - offset);
                vkCmdUpdateBuffer(command_buffer,
                                  dst.buffer,
                                  dst.offset + dst_byte_offset + offset,
                                  chunk,
                                  src + offset);
                offset += chunk;
            }
        }

        // GPU-side constant fill; orders of magnitude cheaper than streaming
        // host data through 64 KB vkCmdUpdateBuffer chunks for sentinel init.
        void recordFillBuffer(
            VkCommandBuffer command_buffer,
            const _VulkanBuffer& dst,
            const std::uint32_t value) {
            if (command_buffer == VK_NULL_HANDLE || dst.buffer == VK_NULL_HANDLE || dst.size == 0 ||
                !dst.containsRange(0, dst.size) ||
                dst.offset % 4 != 0 || dst.size % 4 != 0) {
                throw std::logic_error(std::format(
                    "VkSplat buffer fill requires live handles and a 4-byte-aligned range within the view and backing buffer (command_buffer={:#x}, destination_buffer={:#x}, backing_size={}, view_capacity={}, fill_offset={}, fill_size={}, fill_value={:#x}, label='{}') ({}:{})",
                    vkHandleValue(command_buffer),
                    vkHandleValue(dst.buffer),
                    dst.allocSize,
                    dst.capacity,
                    dst.offset,
                    dst.size,
                    value,
                    dst.label != nullptr ? dst.label : "<unnamed>",
                    __FILE__,
                    __LINE__));
            }
            vkCmdFillBuffer(command_buffer, dst.buffer, dst.offset, dst.size, value);
            VkBufferMemoryBarrier barrier{
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = dst.buffer,
                .offset = dst.offset,
                .size = dst.size,
            };
            vkCmdPipelineBarrier(command_buffer,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 1, &barrier, 0, nullptr);
        }

        [[nodiscard]] std::uint32_t vksplatBaseCameraModel(
            const lfs::rendering::FrameView& frame_view,
            const bool equirectangular) {
            if (equirectangular) {
                return kVkSplatCameraModelEquirectangular;
            }
            return frame_view.orthographic ? kVkSplatCameraModelOrthographic
                                           : kVkSplatCameraModelPinhole;
        }

        [[nodiscard]] const char* outputSlotDiagnosticName(const VksplatViewportRenderer::OutputSlot slot) {
            switch (slot) {
            case VksplatViewportRenderer::OutputSlot::Main:
                return "main";
            case VksplatViewportRenderer::OutputSlot::SplitLeft:
                return "split_left";
            case VksplatViewportRenderer::OutputSlot::SplitRight:
                return "split_right";
            case VksplatViewportRenderer::OutputSlot::Preview:
                return "preview";
            case VksplatViewportRenderer::OutputSlot::VrLeft:
                return "vr_left";
            case VksplatViewportRenderer::OutputSlot::VrRight:
                return "vr_right";
            }
            return "unknown";
        }

        [[nodiscard]] std::uint32_t packedVksplatCameraModel(
            const lfs::rendering::FrameView& frame_view,
            const bool equirectangular,
            const bool gut,
            const bool ray_quad = false) {
            const std::uint32_t base = vksplatBaseCameraModel(frame_view, equirectangular);
            // Ray-Quad evaluates exact pinhole rays; other camera models keep the 3DGUT path.
            const bool rq = gut && ray_quad && base == kVkSplatCameraModelPinhole;
            return base | (gut ? (kVkSplatProjectionModeGut << kVkSplatProjectionModeShift) : 0u) |
                   (rq ? kVkSplatRayQuadFlag : 0u);
        }

        [[nodiscard]] std::uint32_t shLayoutSlotsForDegree(const int layout_sh_degree) {
            if (layout_sh_degree <= 0) {
                return 0;
            }
            return lfs::core::sh_float4_slots_for_rest(
                lfs::core::sh_rest_coefficients_for_degree(layout_sh_degree));
        }

        [[nodiscard]] std::uint32_t renderShNLayoutSlots(
            const int active_sh_degree,
            const int input_layout_sh_degree) {
            if (active_sh_degree <= 0) {
                return 0;
            }
            return shLayoutSlotsForDegree(input_layout_sh_degree);
        }

        [[nodiscard]] int effectiveRenderShDegree(
            const lfs::core::SplatData& splat_data,
            const int requested_sh_degree,
            const std::vector<int>& node_degrees) {
            const int max_model_degree = std::min(3, splat_data.get_max_sh_degree());
            const int active_model_degree = std::clamp(
                node_degrees.empty() ? splat_data.get_active_sh_degree()
                                     : *std::max_element(node_degrees.begin(), node_degrees.end()),
                0,
                max_model_degree);
            return std::clamp(requested_sh_degree, 0, active_model_degree);
        }

        [[nodiscard]] std::uint64_t mixLodSignature(std::uint64_t seed,
                                                    const std::uint64_t value) {
            seed ^= value + 0x9e3779b97f4a7c15ull + (seed << 6u) + (seed >> 2u);
            return seed;
        }

        [[nodiscard]] std::uint64_t lodTreeSignature(const lfs::core::SplatLodTree& tree) {
            constexpr std::uint64_t kGpuLodTreeLayoutVersion = 2;
            std::uint64_t signature = 1469598103934665603ull;
            const auto mix_size = [&](const std::size_t value) {
                signature = mixLodSignature(signature, static_cast<std::uint64_t>(value));
            };
            const auto mix_ptr = [&](const auto* ptr) {
                signature = mixLodSignature(
                    signature,
                    static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr)));
            };

            signature = mixLodSignature(signature, kGpuLodTreeLayoutVersion);
            mix_size(tree.total_nodes());
            mix_size(tree.child_start.size());
            mix_size(tree.child_count.size());
            mix_size(tree.lod_level.size());
            mix_size(tree.centers.size());
            mix_size(tree.sizes.size());
            mix_ptr(tree.child_start.data());
            mix_ptr(tree.child_count.data());
            mix_ptr(tree.lod_level.data());
            mix_ptr(tree.centers.data());
            mix_ptr(tree.sizes.data());
            mix_size(tree.meta_view.node_count);
            mix_ptr(tree.meta_view.bounds);
            mix_ptr(tree.meta_view.links);
            signature = mixLodSignature(signature, tree.lod_opacity_encoded ? 1ull : 0ull);
            return signature;
        }

        [[nodiscard]] std::filesystem::path resolveVkSplatSpirvRoot() {
            constexpr std::string_view probe_file = "generated/projection_forward.spv";
            std::vector<std::filesystem::path> search_paths;

            search_paths.push_back(lfs::core::getResourceBaseDir() / "shaders" / "vulkan_rasterizer");

#ifdef LFS_VULKAN_RASTERIZER_DEV_SPV_DIR
            search_paths.push_back(lfs::core::utf8_to_path(LFS_VULKAN_RASTERIZER_DEV_SPV_DIR));
#endif

#ifdef PROJECT_ROOT_PATH
            search_paths.push_back(lfs::core::utf8_to_path(PROJECT_ROOT_PATH) /
                                   "src/rendering/rasterizer/vulkan/shader");
#endif

            for (const auto& path : search_paths) {
                if (lfs::core::native_fs::exists(path / probe_file)) {
                    return path;
                }
            }

            std::string error = "Cannot find VkSplat SPIR-V shaders. Searched in:";
            for (const auto& path : search_paths) {
                error += "\n  - " + lfs::core::path_to_utf8(path);
            }
            error += "\nExecutable directory: " + lfs::core::path_to_utf8(lfs::core::getExecutableDir());
            throw std::runtime_error(error);
        }

        [[nodiscard]] std::map<std::string, std::string> makeVkSplatSpirvPaths() {
            const std::filesystem::path root = resolveVkSplatSpirvRoot();
            return {
                {"rasterize_stochastic", lfs::core::path_to_utf8(root / "generated/rasterize_stochastic.spv")},
                {"rasterize_stochastic_plain", lfs::core::path_to_utf8(root / "generated/rasterize_stochastic_plain.spv")},
                {"stochastic_reuse", lfs::core::path_to_utf8(root / "generated/stochastic_reuse.spv")},
                {"stochastic_resolve", lfs::core::path_to_utf8(root / "generated/stochastic_resolve.spv")},
                {"projection_forward", lfs::core::path_to_utf8((root / "generated/projection_forward.spv"))},
                {"projection_forward_3dgut", lfs::core::path_to_utf8((root / "generated/projection_forward_3dgut.spv"))},
                {"projection_forward_quant", lfs::core::path_to_utf8((root / "generated/projection_forward_quant.spv"))},
                {"projection_forward_quant_3dgut",
                 lfs::core::path_to_utf8((root / "generated/projection_forward_quant_3dgut.spv"))},
                {"projection_forward_shn_f16",
                 lfs::core::path_to_utf8((root / "generated/projection_forward_shn_f16.spv"))},
                {"projection_forward_shn_f16_3dgut",
                 lfs::core::path_to_utf8((root / "generated/projection_forward_shn_f16_3dgut.spv"))},
                {"projection_forward_shn_q16",
                 lfs::core::path_to_utf8((root / "generated/projection_forward_shn_q16.spv"))},
                {"projection_forward_shn_q16_3dgut",
                 lfs::core::path_to_utf8((root / "generated/projection_forward_shn_q16_3dgut.spv"))},
                {"selection_mask", lfs::core::path_to_utf8((root / "generated/selection_mask.spv"))},
                {"selection_polygon_rasterize",
                 lfs::core::path_to_utf8((root / "generated/selection_polygon_rasterize.spv"))},
                {"generate_keys_wave", lfs::core::path_to_utf8((root / "generated/generate_keys_wave.spv"))},
                {"compute_tile_ranges", lfs::core::path_to_utf8((root / "generated/compute_tile_ranges.spv"))},
                {"compute_tile_ranges_and_batch_counts",
                 lfs::core::path_to_utf8((root / "generated/compute_tile_ranges_and_batch_counts.spv"))},
                {"rasterize_outline", lfs::core::path_to_utf8((root / "generated/rasterize_outline.spv"))},
                {"rasterize_outline_gut", lfs::core::path_to_utf8((root / "generated/rasterize_outline_gut.spv"))},
                {"rasterize_outline_gut_rad", lfs::core::path_to_utf8((root / "generated/rasterize_outline_gut_rad.spv"))},
                {"rasterize_outline_gut_plain_rad", lfs::core::path_to_utf8((root / "generated/rasterize_outline_gut_plain_rad.spv"))},
                {"rasterize_outline_plain", lfs::core::path_to_utf8((root / "generated/rasterize_outline_plain.spv"))},
                {"rasterize_outline_gut_plain", lfs::core::path_to_utf8((root / "generated/rasterize_outline_gut_plain.spv"))},
                {"selection_outline_background_init", lfs::core::path_to_utf8((root / "generated/selection_outline_background_init.spv"))},
                {"selection_outline_background_union", lfs::core::path_to_utf8((root / "generated/selection_outline_background_union.spv"))},
                {"selection_outline_seeds", lfs::core::path_to_utf8((root / "generated/selection_outline_seeds.spv"))},
                {"selection_outline_horizontal", lfs::core::path_to_utf8((root / "generated/selection_outline_horizontal.spv"))},
                {"selection_outline_resolve", lfs::core::path_to_utf8((root / "generated/selection_outline_resolve.spv"))},
                {"selection_outline_mask", lfs::core::path_to_utf8((root / "generated/selection_outline_mask.spv"))},
                {"selection_outline_coverage", lfs::core::path_to_utf8((root / "generated/selection_outline_coverage.spv"))},
                {"selection_outline_tiles", lfs::core::path_to_utf8((root / "generated/selection_outline_tiles.spv"))},
                {"rasterize_forward", lfs::core::path_to_utf8((root / "generated/rasterize_forward.spv"))},
                {"rasterize_forward_3dgut", lfs::core::path_to_utf8((root / "generated/rasterize_forward_3dgut.spv"))},
                {"rasterize_forward_plain", lfs::core::path_to_utf8((root / "generated/rasterize_forward_plain.spv"))},
                {"rasterize_forward_3dgut_plain",
                 lfs::core::path_to_utf8((root / "generated/rasterize_forward_3dgut_plain.spv"))},
                {"rasterize_forward_3dgut_rayquad",
                 lfs::core::path_to_utf8((root / "generated/rasterize_forward_3dgut_rayquad.spv"))},
                {"rasterize_forward_3dgut_plain_rayquad",
                 lfs::core::path_to_utf8((root / "generated/rasterize_forward_3dgut_plain_rayquad.spv"))},
                {"rasterize_forward_3dgut_rad",
                 lfs::core::path_to_utf8((root / "generated/rasterize_forward_3dgut_rad.spv"))},
                {"rasterize_forward_3dgut_plain_rad",
                 lfs::core::path_to_utf8((root / "generated/rasterize_forward_3dgut_plain_rad.spv"))},
                {"rasterize_forward_light",
                 lfs::core::path_to_utf8((root / "generated/rasterize_forward_light.spv"))},
                {"rasterize_forward_light_plain",
                 lfs::core::path_to_utf8((root / "generated/rasterize_forward_light_plain.spv"))},
                {"tile_batch_descriptors", lfs::core::path_to_utf8((root / "generated/tile_batch_descriptors.spv"))},
                {"rasterize_forward_batches",
                 lfs::core::path_to_utf8((root / "generated/rasterize_forward_batches.spv"))},
                {"rasterize_forward_batches_plain",
                 lfs::core::path_to_utf8((root / "generated/rasterize_forward_batches_plain.spv"))},
                {"compose_tile_batches",
                 lfs::core::path_to_utf8((root / "generated/compose_tile_batches.spv"))},
                {"compose_tile_batches_plain",
                 lfs::core::path_to_utf8((root / "generated/compose_tile_batches_plain.spv"))},
                {"cumsum_single_pass", lfs::core::path_to_utf8((root / "generated/cumsum_single_pass.spv"))},
                {"cumsum_block_scan", lfs::core::path_to_utf8((root / "generated/cumsum_block_scan.spv"))},
                {"cumsum_scan_block_sums", lfs::core::path_to_utf8((root / "generated/cumsum_scan_block_sums.spv"))},
                {"cumsum_add_block_offsets", lfs::core::path_to_utf8((root / "generated/cumsum_add_block_offsets.spv"))},
                {"radix_histogram_clear", lfs::core::path_to_utf8((root / "generated/radix_histogram_clear.spv"))},
                {"expected_depth_finalize",
                 lfs::core::path_to_utf8((root / "generated/expected_depth_finalize.spv"))},
                {"radix_sort/upsweep_indirect", lfs::core::path_to_utf8((root / "radix_sort/upsweep_indirect.spv"))},
                {"radix_sort/spine_indirect", lfs::core::path_to_utf8((root / "radix_sort/spine_indirect.spv"))},
                {"radix_sort/downsweep_indirect", lfs::core::path_to_utf8((root / "radix_sort/downsweep_indirect.spv"))},
                {"apply_depth_ordering", lfs::core::path_to_utf8((root / "generated/apply_depth_ordering.spv"))},
                {"visible_flags", lfs::core::path_to_utf8((root / "generated/visible_flags.spv"))},
                {"prepare_visible_sort", lfs::core::path_to_utf8((root / "generated/prepare_visible_sort.spv"))},
                {"prepare_tile_sort", lfs::core::path_to_utf8((root / "generated/prepare_tile_sort.spv"))},
                {"compact_visible_primitives", lfs::core::path_to_utf8((root / "generated/compact_visible_primitives.spv"))},
                {"lod_map_indices", lfs::core::path_to_utf8((root / "generated/lod_map_indices.spv"))},
                {"lod_select_threshold", lfs::core::path_to_utf8((root / "generated/lod_select_threshold.spv"))},
                {"lod_compact_touch", lfs::core::path_to_utf8((root / "generated/lod_compact_touch.spv"))},
                {"cull_splats", lfs::core::path_to_utf8((root / "generated/cull_splats.spv"))},
                {"cull_prepare", lfs::core::path_to_utf8((root / "generated/cull_prepare.spv"))},
                {"projection_forward_survivors",
                 lfs::core::path_to_utf8((root / "generated/projection_forward_survivors.spv"))},
                {"projection_forward_quant_survivors",
                 lfs::core::path_to_utf8((root / "generated/projection_forward_quant_survivors.spv"))},
                {"projection_forward_shn_f16_survivors",
                 lfs::core::path_to_utf8((root / "generated/projection_forward_shn_f16_survivors.spv"))},
                {"projection_forward_shn_q16_survivors",
                 lfs::core::path_to_utf8((root / "generated/projection_forward_shn_q16_survivors.spv"))},
                {"prepare_visible_chain", lfs::core::path_to_utf8((root / "generated/prepare_visible_chain.spv"))},
                {"copy_visible_indices", lfs::core::path_to_utf8((root / "generated/copy_visible_indices.spv"))},
                {"prepare_stable_depth_sort", lfs::core::path_to_utf8((root / "generated/prepare_stable_depth_sort.spv"))},
                {"cumsum_block_scan_indirect",
                 lfs::core::path_to_utf8((root / "generated/cumsum_block_scan_indirect.spv"))},
                {"cumsum_scan_block_sums_indirect",
                 lfs::core::path_to_utf8((root / "generated/cumsum_scan_block_sums_indirect.spv"))},
                {"cumsum_add_block_offsets_indirect",
                 lfs::core::path_to_utf8((root / "generated/cumsum_add_block_offsets_indirect.spv"))},
                {"prepare_tile_sort_visible",
                 lfs::core::path_to_utf8((root / "generated/prepare_tile_sort_visible.spv"))},
                {"wave_partition", lfs::core::path_to_utf8((root / "generated/wave_partition.spv"))},
                {"wave_partition_visible",
                 lfs::core::path_to_utf8((root / "generated/wave_partition_visible.spv"))},
                {"macro_coverage", lfs::core::path_to_utf8((root / "generated/macro_coverage.spv"))},
                {"generate_macro_keys_wave",
                 lfs::core::path_to_utf8((root / "generated/generate_macro_keys_wave.spv"))},
                {"compute_macro_ranges", lfs::core::path_to_utf8((root / "generated/compute_macro_ranges.spv"))},
                {"macro_batch_prepare", lfs::core::path_to_utf8((root / "generated/macro_batch_prepare.spv"))},
                {"macro_raster", lfs::core::path_to_utf8((root / "generated/macro_raster.spv"))},
                {"macro_raster_fp32", lfs::core::path_to_utf8((root / "generated/macro_raster_fp32.spv"))},
                {"macro_raster_overlays", lfs::core::path_to_utf8((root / "generated/macro_raster_overlays.spv"))},
                {"macro_raster_overlays_fp32",
                 lfs::core::path_to_utf8((root / "generated/macro_raster_overlays_fp32.spv"))},
                {"macro_compose", lfs::core::path_to_utf8((root / "generated/macro_compose.spv"))},
                {"macro_compose_overlays", lfs::core::path_to_utf8((root / "generated/macro_compose_overlays.spv"))},
            };
        }

        [[nodiscard]] std::array<float, 16> rowMajorMat4(const glm::mat4& matrix) {
            std::array<float, 16> row_major{};
            for (int row = 0; row < 4; ++row) {
                for (int col = 0; col < 4; ++col) {
                    row_major[static_cast<std::size_t>(row * 4 + col)] = matrix[col][row];
                }
            }
            return row_major;
        }

        [[nodiscard]] std::size_t alignUp(const std::size_t value, const std::size_t alignment) {
            return ((value + alignment - 1) / alignment) * alignment;
        }

        [[nodiscard]] void* exportableDevicePtr(const std::shared_ptr<lfs::core::ExportableBlock>& block) {
            return block ? block->device_ptr : nullptr;
        }

        [[nodiscard]] std::size_t exportableMappedBytes(const std::shared_ptr<lfs::core::ExportableBlock>& block) {
            return block ? block->committedPrefixBytes() : 0;
        }

        [[nodiscard]] std::size_t outputSlotIndex(const VksplatViewportRenderer::OutputSlot slot) {
            constexpr std::size_t kOutputSlotEnumCount =
                static_cast<std::size_t>(VksplatViewportRenderer::OutputSlot::VrRight) + 1;
            const std::size_t index = static_cast<std::size_t>(slot);
            if (index >= kOutputSlotEnumCount) [[unlikely]] {
                throw std::out_of_range(std::format(
                    "VkSplat output-slot enum is outside the output arrays (observed_enum_value={}, output_slot_count={}) ({}:{})",
                    index,
                    kOutputSlotEnumCount,
                    __FILE__,
                    __LINE__));
            }
            return index;
        }

        [[nodiscard]] bool hasDeviceBuffer(const _VulkanBuffer& buffer) {
            return buffer.buffer != VK_NULL_HANDLE && buffer.size > 0;
        }

        template <typename T>
        [[nodiscard]] bool hasDeviceBuffer(const Buffer<T>& buffer) {
            return hasDeviceBuffer(buffer.deviceBuffer);
        }

        template <typename T>
        void releaseHostStorage(Buffer<T>& buffer) {
            auto& host = static_cast<std::vector<T>&>(buffer);
            if (!host.empty() || host.capacity() != 0) {
                std::vector<T>{}.swap(host);
            }
        }

        void releaseInputHostStorage(VulkanGSPipelineBuffers& buffers) {
            releaseHostStorage(buffers.xyz_ws);
            releaseHostStorage(buffers.sh0);
            releaseHostStorage(buffers.shN);
            releaseHostStorage(buffers.rotations);
            releaseHostStorage(buffers.scaling_raw);
            releaseHostStorage(buffers.opacity_raw);
            releaseHostStorage(buffers.scales_opacs);
            releaseHostStorage(buffers.sh_coeffs);
        }

        [[nodiscard]] double gib(const std::size_t bytes) {
            return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
        }

        [[nodiscard]] std::size_t denseTileBatchCapacity(const std::size_t tile_instances,
                                                         const std::size_t num_tiles) {
            const std::size_t max_dense_tiles =
                std::min(num_tiles, tile_instances / (RASTER_DENSE_TILE_THRESHOLD + 1u));
            return std::max<std::size_t>(
                1u,
                _CEIL_DIV(tile_instances, static_cast<std::size_t>(RASTER_BATCH_SIZE)) + max_dense_tiles);
        }

        // Size the depth-wave budget to scene/viewport demand instead of pinning
        // the 4M offline maximum (~80-125 MiB lighter at <=1.5M splats).
        [[nodiscard]] std::size_t depthWaveCapacity(const std::size_t num_splats,
                                                    const std::size_t num_tiles,
                                                    const bool conditional_rendering) {
            if (!conditional_rendering) {
                return std::size_t{HIGS_DEPTH_WAVE_INSTANCES};
            }
            const std::size_t floor_cap =
                num_splats > 5'000'000u
                    ? std::size_t{2097152u}
                    : ((num_splats > 1'500'000u || num_tiles > 4096u)
                           ? std::size_t{1048576u}
                           : std::size_t{524288u});
            const std::size_t min_for_tiles = std::max(floor_cap, num_tiles * 4u);
            return std::clamp<std::size_t>(
                std::bit_ceil(min_for_tiles),
                floor_cap,
                std::size_t{HIGS_DEPTH_WAVE_INSTANCES});
        }

        template <typename T>
        [[nodiscard]] std::size_t viewBytes(const Buffer<T>& buffer) {
            return buffer.deviceBuffer.size;
        }

        template <std::size_t RegionCount>
        [[nodiscard]] std::size_t layoutRegions(const std::array<std::size_t, RegionCount>& region_bytes,
                                                std::array<std::size_t, RegionCount>& region_offset,
                                                const std::size_t alignment) {
            std::size_t cursor = 0;
            for (std::size_t i = 0; i < RegionCount; ++i) {
                region_offset[i] = cursor;
                cursor += alignUp(region_bytes[i], alignment);
            }
            return cursor;
        }

        [[nodiscard]] std::size_t growRegionCapacity(const std::size_t current,
                                                     const std::size_t required,
                                                     const std::size_t minimum) {
            if (current >= required) {
                return current;
            }
            const std::size_t target = std::max({required, minimum, std::size_t{4}});
            const std::size_t slack =
                target >= (1u << 20)
                    ? std::max(target / 4, static_cast<std::size_t>(8u << 20))
                    : std::max(target / 2, static_cast<std::size_t>(16u << 10));
            if (target > std::numeric_limits<std::size_t>::max() - slack) {
                return alignUp(target, 4);
            }
            return alignUp(target + slack, 4);
        }

        [[nodiscard]] _VulkanBuffer makeBufferView(const VkBuffer buffer,
                                                   const std::size_t backing_bytes,
                                                   const VkDeviceSize offset,
                                                   const std::size_t capacity_bytes,
                                                   const std::size_t active_bytes) {
            _VulkanBuffer view{};
            view.buffer = buffer;
            view.allocation = VK_NULL_HANDLE;
            view.allocSize = backing_bytes;
            view.capacity = capacity_bytes;
            view.offset = offset;
            view.size = active_bytes;
            if (!view.hasValidViewBounds() || active_bytes > capacity_bytes) {
                throw std::logic_error(std::format(
                    "VkSplat buffer view must fit inside its backing VkBuffer (buffer={:#x}, backing_size={}, view_offset={}, view_capacity={}, active_size={}) ({}:{})",
                    vkHandleValue(buffer),
                    backing_bytes,
                    offset,
                    capacity_bytes,
                    active_bytes,
                    __FILE__,
                    __LINE__));
            }
            return view;
        }

        [[nodiscard]] _VulkanBuffer makeRegionView(const VulkanContext::ExternalBuffer& buffer,
                                                   const std::size_t offset,
                                                   const std::size_t bytes) {
            return makeBufferView(buffer.buffer,
                                  static_cast<std::size_t>(buffer.size),
                                  offset,
                                  bytes,
                                  bytes);
        }

        [[nodiscard]] _VulkanBuffer makeBorrowedBufferView(const VkBuffer buffer,
                                                           const std::size_t backing_bytes,
                                                           const std::size_t capacity_bytes,
                                                           const std::size_t active_bytes,
                                                           const VkDeviceSize offset = 0) {
            return makeBufferView(buffer,
                                  backing_bytes,
                                  offset,
                                  capacity_bytes,
                                  active_bytes);
        }

        [[nodiscard]] _VulkanBuffer makeResizableRegionView(const VulkanContext::ExternalBuffer& buffer,
                                                            const std::size_t offset,
                                                            const std::size_t capacity_bytes) {
            return makeBufferView(buffer.buffer,
                                  static_cast<std::size_t>(buffer.size),
                                  offset,
                                  capacity_bytes,
                                  0);
        }

        [[nodiscard]] std::expected<void, std::string> ensureCudaInteropBuffer(
            VulkanContext& context,
            std::shared_ptr<lfs::core::ExportableBlock>& block,
            VulkanContext::ExternalBuffer& buffer,
            const std::size_t required_bytes,
            const std::string_view diagnostic_scope,
            const std::string_view diagnostic_label,
            const std::string_view error_label) {
            if (required_bytes == 0) {
                return std::unexpected(std::format("VkSplat {} slot '{}' requested zero-byte allocation",
                                                   error_label,
                                                   diagnostic_label));
            }
            const bool label_matches =
                buffer.diagnostic_scope == diagnostic_scope &&
                buffer.diagnostic_label.starts_with(std::string(diagnostic_label));
            if (buffer.buffer != VK_NULL_HANDLE && buffer.size >= required_bytes && label_matches &&
                exportableDevicePtr(block) != nullptr) {
                return {};
            }

            context.destroyExternalBuffer(buffer);
            block.reset();

            int device = 0;
            if (const cudaError_t err = cudaGetDevice(&device); err != cudaSuccess) {
                return std::unexpected(std::format(
                    "VkSplat external {} buffer '{}' cudaGetDevice failed: {} ({})",
                    error_label,
                    diagnostic_label,
                    cudaGetErrorName(err),
                    cudaGetErrorString(err)));
            }

            auto block_result = lfs::core::allocateExportableDeviceBlock(
                required_bytes, device, /*track_splat_bytes=*/false, required_bytes);
            if (!block_result) {
                return std::unexpected(std::format("VkSplat external {} buffer '{}' allocation failed: {}",
                                                   error_label,
                                                   diagnostic_label,
                                                   block_result.error()));
            }

            const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            if (!context.importExportableBlock(**block_result,
                                               usage,
                                               buffer,
                                               diagnostic_scope,
                                               diagnostic_label)) {
                return std::unexpected(std::format("VkSplat external {} buffer '{}' allocation failed: {}",
                                                   error_label,
                                                   diagnostic_label,
                                                   context.lastError()));
            }
            if (exportableDevicePtr(*block_result) == nullptr) {
                context.destroyExternalBuffer(buffer);
                return std::unexpected(std::format("VkSplat external {} buffer '{}' mapped to a null CUDA pointer",
                                                   error_label,
                                                   diagnostic_label));
            }
            block = std::move(*block_result);
            return {};
        }

        constexpr std::size_t kSharedScratchPageBytes = std::size_t{2} << 20;
        constexpr std::size_t kSharedScratchMinBytes = std::size_t{32} << 20;
        constexpr uint32_t kSharedScratchIdleReservationTimeoutMs = 15;

        enum InputRegion : std::size_t {
            InputXyzWs = 0,
            InputSh0 = 1,
            InputShN = 2,
            InputRotations = 3,
            InputScalingRaw = 4,
            InputOpacityRaw = 5,
            InputPageFrames = 6,
        };

        enum OverlayRegion : std::size_t {
            OverlaySelectionMask = 0,
            OverlayPreviewMask = 1,
            OverlaySelectionColors = 2,
            OverlayTransformIndices = 3,
            OverlayNodeMask = 4,
            OverlayParams = 5,
            OverlayModelTransforms = 6,
        };

        enum SelectionQueryRegion : std::size_t {
            SelectionQueryTransformIndices = 0,
            SelectionQueryNodeMask = 1,
            SelectionQueryPrimitives = 2,
            SelectionQueryModelTransforms = 3,
            SelectionQueryPolygonVertices = 4,
            SelectionQueryPolygonMask = 5,
            SelectionQueryRingPick = 6,
        };

        [[nodiscard]] bool hasOverlayTensor(const Tensor* const tensor, const std::size_t num_splats) {
            return tensor && tensor->is_valid() && tensor->numel() == num_splats && num_splats > 0;
        }

        [[nodiscard]] bool hasOverlayTensor(const std::shared_ptr<Tensor>& tensor, const std::size_t num_splats) {
            return tensor && hasOverlayTensor(tensor.get(), num_splats);
        }

        [[nodiscard]] std::expected<Tensor, std::string> prepareOverlayMaskTensor(
            Tensor tensor,
            const std::size_t num_splats,
            const std::string_view label) {
            if (!tensor.is_valid() || tensor.numel() != num_splats || num_splats == 0) {
                return std::unexpected(std::format(
                    "VkSplat selection overlay expected {} mask with exactly {} entries",
                    label,
                    num_splats));
            }
            try {
                if (tensor.dtype() != DataType::UInt8 && tensor.dtype() != DataType::Bool) {
                    tensor = tensor.to(DataType::UInt8);
                }
                if (tensor.device() != Device::CUDA) {
                    tensor = tensor.to(Device::CUDA);
                }
                if (!tensor.is_contiguous()) {
                    tensor = tensor.contiguous();
                }
            } catch (const std::exception& e) {
                return std::unexpected(std::format("VkSplat failed to prepare {} mask: {}", label, e.what()));
            }
            if (tensor.bytes() < num_splats) {
                return std::unexpected(std::format(
                    "VkSplat {} mask has {} bytes, expected at least {}",
                    label,
                    tensor.bytes(),
                    num_splats));
            }
            return tensor;
        }

        void stageSelectionColorTableCpu(std::vector<float>& dst,
                                         const lfs::rendering::GaussianOverlayState& overlay) {
            dst.resize(lfs::rendering::kSelectionColorTableCount * 4u);
            for (std::size_t i = 0; i < lfs::rendering::kSelectionColorTableCount; ++i) {
                const glm::vec4 color = overlay.selection_colors[i];
                dst[i * 4u + 0u] = color.r;
                dst[i * 4u + 1u] = color.g;
                dst[i * 4u + 2u] = color.b;
                dst[i * 4u + 3u] = color.a;
            }
        }

        using namespace vksplat_overlay;

        [[nodiscard]] bool hasTransformIndices(const std::shared_ptr<Tensor>& tensor,
                                               const std::size_t num_splats) {
            return tensor && tensor->is_valid() && tensor->numel() >= num_splats;
        }

        [[nodiscard]] bool hasExactTransformIndices(const std::shared_ptr<Tensor>& tensor,
                                                    const std::size_t num_splats) {
            return tensor && tensor->is_valid() && tensor->numel() == num_splats;
        }

        [[nodiscard]] std::expected<Tensor, std::string> prepareTransformIndicesTensor(
            const std::shared_ptr<Tensor>& tensor,
            const std::size_t num_splats) {
            try {
                if (!hasTransformIndices(tensor, num_splats)) {
                    return Tensor::zeros({std::size_t{1}}, Device::CUDA, DataType::Int32);
                }
                Tensor prepared = *tensor;
                if (prepared.dtype() != DataType::Int32) {
                    prepared = prepared.to(DataType::Int32);
                }
                if (prepared.device() != Device::CUDA) {
                    prepared = prepared.to(Device::CUDA);
                }
                if (!prepared.is_contiguous()) {
                    prepared = prepared.contiguous();
                }
                return prepared;
            } catch (const std::exception& e) {
                return std::unexpected(std::format("VkSplat failed to stage transform indices: {}", e.what()));
            }
        }

        void stageNodeMaskCpu(std::vector<std::uint8_t>& dst,
                              const std::vector<bool>& mask,
                              const std::size_t byte_count) {
            dst.assign(byte_count, 0u);
            const std::size_t count = std::min(mask.size(), byte_count);
            for (std::size_t i = 0; i < count; ++i) {
                dst[i] = mask[i] ? 1u : 0u;
            }
        }

        // Bit 0 keeps a node undimmed, bit 1 keeps it drawn; nodes past a mask's end keep that bit.
        void stageForwardNodeMaskCpu(std::vector<std::uint8_t>& dst,
                                     const std::vector<bool>& emphasized,
                                     const std::vector<bool>& visible,
                                     const std::size_t byte_count) {
            dst.assign(byte_count, 0u);
            const std::size_t count = std::min(std::max(emphasized.size(), visible.size()), byte_count);
            for (std::size_t i = 0; i < count; ++i) {
                const bool undimmed = i >= emphasized.size() || emphasized[i];
                const bool drawn = i >= visible.size() || visible[i];
                dst[i] = static_cast<std::uint8_t>((undimmed ? 1u : 0u) | (drawn ? 2u : 0u));
            }
        }

        void stageSelectionPrimitivesCpu(std::vector<float>& dst,
                                         const std::vector<glm::vec4>& primitives) {
            const std::size_t count = std::max<std::size_t>(primitives.size(), 1u);
            dst.resize(count * 4u);
            std::fill(dst.begin(), dst.end(), 0.0f);
            for (std::size_t i = 0; i < primitives.size(); ++i) {
                dst[i * 4u + 0u] = primitives[i].x;
                dst[i * 4u + 1u] = primitives[i].y;
                dst[i * 4u + 2u] = primitives[i].z;
                dst[i * 4u + 3u] = primitives[i].w;
            }
        }

        void stageSelectionPolygonVerticesCpu(std::vector<float>& dst,
                                              const std::vector<glm::vec2>& vertices) {
            const std::size_t count = std::max<std::size_t>(vertices.size(), 1u);
            dst.resize(count * 2u);
            std::fill(dst.begin(), dst.end(), 0.0f);
            for (std::size_t i = 0; i < vertices.size(); ++i) {
                dst[i * 2u + 0u] = vertices[i].x;
                dst[i * 2u + 1u] = vertices[i].y;
            }
        }

        [[nodiscard]] std::expected<void, std::string> copyHostBytesToInteropRegion(
            const std::shared_ptr<lfs::core::ExportableBlock>& block,
            const void* src,
            const std::size_t src_byte_count,
            const std::size_t byte_count,
            const std::size_t dst_offset,
            const cudaStream_t stream,
            const std::string_view label) {
            if (byte_count == 0 || src_byte_count < byte_count || src == nullptr) {
                return std::unexpected(std::format(
                    "VkSplat {} upload requested {} bytes from {} bytes",
                    label,
                    byte_count,
                    src_byte_count));
            }
            const std::size_t mapped = exportableMappedBytes(block);
            if (dst_offset > mapped || byte_count > mapped - dst_offset) {
                return std::unexpected(std::format(
                    "VkSplat {} upload range [{}, {}+{}) exceeds mapped query buffer {}",
                    label,
                    dst_offset,
                    dst_offset,
                    byte_count,
                    mapped));
            }
            auto* const base = static_cast<std::uint8_t*>(exportableDevicePtr(block));
            if (base == nullptr) {
                return std::unexpected(std::format(
                    "VkSplat {} upload requires a mapped CUDA/Vulkan buffer",
                    label));
            }
            const cudaError_t status = cudaMemcpyAsync(base + dst_offset,
                                                       src,
                                                       byte_count,
                                                       cudaMemcpyHostToDevice,
                                                       stream);
            if (status != cudaSuccess) {
                return std::unexpected(std::format("VkSplat {} H2D upload failed: {} ({})",
                                                   label,
                                                   cudaGetErrorName(status),
                                                   cudaGetErrorString(status)));
            }
            return {};
        }

        [[nodiscard]] std::expected<void, std::string> copyHostFloatsToInteropRegion(
            const std::shared_ptr<lfs::core::ExportableBlock>& block,
            const std::vector<float>& src,
            const std::size_t byte_count,
            const std::size_t dst_offset,
            const cudaStream_t stream,
            const std::string_view label) {
            return copyHostBytesToInteropRegion(block,
                                                src.data(),
                                                src.size() * sizeof(float),
                                                byte_count,
                                                dst_offset,
                                                stream,
                                                label);
        }

        [[nodiscard]] std::expected<void, std::string> copyHostBytesToInteropRegion(
            const std::shared_ptr<lfs::core::ExportableBlock>& block,
            const std::vector<std::uint8_t>& src,
            const std::size_t byte_count,
            const std::size_t dst_offset,
            const cudaStream_t stream,
            const std::string_view label) {
            return copyHostBytesToInteropRegion(block,
                                                src.data(),
                                                src.size(),
                                                byte_count,
                                                dst_offset,
                                                stream,
                                                label);
        }

        [[nodiscard]] std::expected<void, std::string> copyTensorToBlockRegion(
            const std::shared_ptr<lfs::core::ExportableBlock>& block,
            lfs::core::Tensor& keep_alive,
            const lfs::core::Tensor& tensor,
            const std::size_t byte_count,
            const std::size_t dst_offset,
            const cudaStream_t stream,
            const std::string_view label) {
            if (exportableDevicePtr(block) == nullptr) {
                return std::unexpected(std::format(
                    "VkSplat {} copy requires a mapped exportable block",
                    label));
            }
            if (stream == nullptr) {
                return std::unexpected(std::format(
                    "VkSplat {} copy requires an explicit non-default stream",
                    label));
            }
            const std::size_t mapped = exportableMappedBytes(block);
            if (byte_count == 0 || dst_offset > mapped || byte_count > mapped - dst_offset) {
                return std::unexpected(std::format(
                    "VkSplat {} copy range [{}, {}+{}) exceeds mapped buffer {}",
                    label,
                    dst_offset,
                    dst_offset,
                    byte_count,
                    mapped));
            }
            if (!tensor.is_valid() || tensor.data_ptr() == nullptr) {
                return std::unexpected(std::format(
                    "VkSplat {} copy requires valid tensor storage",
                    label));
            }
            keep_alive = tensor;
            if (keep_alive.device() != lfs::core::Device::CUDA) {
                keep_alive = keep_alive.to(lfs::core::Device::CUDA, stream);
            }
            if (!keep_alive.is_contiguous()) {
                keep_alive = keep_alive.contiguous();
            }
            if (byte_count > keep_alive.bytes()) {
                return std::unexpected(std::format(
                    "VkSplat {} copy requested {} bytes from {} byte tensor",
                    label,
                    byte_count,
                    keep_alive.bytes()));
            }
            keep_alive.sync_to_stream(stream);
            auto* const dst = static_cast<std::uint8_t*>(exportableDevicePtr(block)) + dst_offset;
            const cudaError_t status = cudaMemcpyAsync(
                dst, keep_alive.data_ptr(), byte_count, cudaMemcpyDeviceToDevice, stream);
            if (status != cudaSuccess) {
                return std::unexpected(std::format("VkSplat {} D2D copy failed: {} ({})",
                                                   label,
                                                   cudaGetErrorName(status),
                                                   cudaGetErrorString(status)));
            }
            return {};
        }

        struct PolygonAabb {
            std::uint32_t x0 = 0;
            std::uint32_t y0 = 0;
            std::uint32_t w = 0;
            std::uint32_t h = 0;
        };

        [[nodiscard]] PolygonAabb computePolygonAabbClipped(
            const std::vector<glm::vec2>& vertices,
            const glm::ivec2 viewport_size) {
            if (vertices.empty() || viewport_size.x <= 0 || viewport_size.y <= 0) {
                return {};
            }
            float min_x = vertices[0].x;
            float min_y = vertices[0].y;
            float max_x = vertices[0].x;
            float max_y = vertices[0].y;
            for (std::size_t i = 1; i < vertices.size(); ++i) {
                min_x = std::min(min_x, vertices[i].x);
                min_y = std::min(min_y, vertices[i].y);
                max_x = std::max(max_x, vertices[i].x);
                max_y = std::max(max_y, vertices[i].y);
            }
            const int clipped_x0 = std::max(0, static_cast<int>(std::floor(min_x)));
            const int clipped_y0 = std::max(0, static_cast<int>(std::floor(min_y)));
            const int clipped_x1 = std::min(viewport_size.x, static_cast<int>(std::ceil(max_x)));
            const int clipped_y1 = std::min(viewport_size.y, static_cast<int>(std::ceil(max_y)));
            if (clipped_x1 <= clipped_x0 || clipped_y1 <= clipped_y0) {
                return {};
            }
            PolygonAabb aabb;
            aabb.x0 = static_cast<std::uint32_t>(clipped_x0);
            aabb.y0 = static_cast<std::uint32_t>(clipped_y0);
            aabb.w = static_cast<std::uint32_t>(clipped_x1 - clipped_x0);
            aabb.h = static_cast<std::uint32_t>(clipped_y1 - clipped_y0);
            return aabb;
        }

        [[nodiscard]] std::size_t modelTransformCount(const std::vector<glm::mat4>* const transforms) {
            return transforms && !transforms->empty() ? transforms->size() : std::size_t{1};
        }

        // CPU-only build of the model-transform upload payload. H2D is paid
        // only when the bytes differ from the cached copy.
        [[nodiscard]] std::expected<std::vector<float>, std::string> buildModelTransformsCpuFloats(
            const std::vector<glm::mat4>* const transforms,
            const std::vector<int>* const node_degrees = nullptr) {
            try {
                const std::size_t count = modelTransformCount(transforms);
                if (node_degrees && !node_degrees->empty() && node_degrees->size() != count) {
                    return std::unexpected("VkSplat node SH limits do not match transform slots");
                }
                std::vector<float> cpu(count * 16u, 0.0f);
                for (std::size_t i = 0; i < count; ++i) {
                    const glm::mat4 transform =
                        transforms && i < transforms->size() ? (*transforms)[i] : glm::mat4(1.0f);
                    const auto rows = rowMajorMat4(transform);
                    std::memcpy(cpu.data() + i * 16u, rows.data(), rows.size() * sizeof(float));
                    // GPU model transforms use only three affine rows. Reserve
                    // row3.x for degree+1; zero means the model-wide limit.
                    // Keep CPU transforms intact for camera/culling/exports.
                    cpu[i * 16u + 12u] = node_degrees && !node_degrees->empty()
                                             ? static_cast<float>(std::clamp((*node_degrees)[i], 0, 3) + 1)
                                             : 0.0f;
                }
                return cpu;
            } catch (const std::exception& e) {
                return std::unexpected(std::format("VkSplat failed to stage model transforms: {}", e.what()));
            }
        }

        void writeVec4(float* dst, const std::size_t index, const glm::vec4& value) {
            dst[index * 4 + 0] = value.x;
            dst[index * 4 + 1] = value.y;
            dst[index * 4 + 2] = value.z;
            dst[index * 4 + 3] = value.w;
        }

        void writeMat4Rows(float* dst, const std::size_t index, const glm::mat4& matrix) {
            for (int row = 0; row < 4; ++row) {
                writeVec4(dst,
                          index + static_cast<std::size_t>(row),
                          glm::vec4(matrix[0][row],
                                    matrix[1][row],
                                    matrix[2][row],
                                    matrix[3][row]));
            }
        }

        void writeMat4AffineRows(float* dst, const std::size_t index, const glm::mat4& matrix) {
            for (int row = 0; row < 3; ++row) {
                writeVec4(dst,
                          index + static_cast<std::size_t>(row),
                          glm::vec4(matrix[0][row],
                                    matrix[1][row],
                                    matrix[2][row],
                                    matrix[3][row]));
            }
        }

        // Builds the overlay parameter table on CPU only. The H2D transfer is
        // performed at the call site, conditionally on an output-bytes diff.
        [[nodiscard]] std::expected<std::vector<float>, std::string> buildOverlayParamsCpuFloats(
            const lfs::rendering::ViewportRenderRequest& request,
            const bool selection_enabled,
            const bool preview_enabled,
            const bool transform_indices_enabled,
            const std::size_t node_mask_count,
            const bool node_visibility_cull) {
            try {
                std::vector<float> cpu(static_cast<std::size_t>(ParamCount) * 4u, 0.0f);
                float* const dst = cpu.data();

                if (request.reveal) {
                    const auto& reveal = *request.reveal;
                    writeVec4(dst, RevealParams, glm::vec4(1.0f + std::clamp(reveal.softness, 0.001f, 1.0f), reveal.min_y, reveal.max_y, std::clamp(reveal.progress, 0.0f, 1.0f)));
                    writeVec4(dst, RevealEffectBounds, glm::vec4(static_cast<float>(reveal.effect), reveal.center_x, reveal.center_z, reveal.radius));
                }

                const auto write_crop = [&](const lfs::rendering::GaussianScopedBoxFilter& crop,
                                            const std::size_t flags_index) {
                    writeVec4(dst,
                              flags_index,
                              glm::vec4(1.0f,
                                        crop.inverse ? 1.0f : 0.0f,
                                        crop.desaturate ? 1.0f : 0.0f,
                                        static_cast<float>(crop.parent_node_index)));
                    writeVec4(dst, flags_index + 1, glm::vec4(crop.bounds.min, 0.0f));
                    writeVec4(dst, flags_index + 2, glm::vec4(crop.bounds.max, 0.0f));
                    writeMat4Rows(dst, flags_index + 3, crop.bounds.transform);
                };
                const auto write_ellipsoid = [&](const lfs::rendering::GaussianScopedEllipsoidFilter& ellipsoid,
                                                 const std::size_t flags_index) {
                    writeVec4(dst,
                              flags_index,
                              glm::vec4(1.0f,
                                        ellipsoid.inverse ? 1.0f : 0.0f,
                                        ellipsoid.desaturate ? 1.0f : 0.0f,
                                        static_cast<float>(ellipsoid.parent_node_index)));
                    writeVec4(dst, flags_index + 1, glm::vec4(ellipsoid.bounds.radii, 0.0f));
                    writeMat4AffineRows(dst, flags_index + 2, ellipsoid.bounds.transform);
                };

                const auto& crop_regions = request.filters.crop_regions;
                if (!crop_regions.empty()) {
                    write_crop(crop_regions.front(), CropFlags);
                    const std::size_t extra_count = std::min<std::size_t>(crop_regions.size() - 1u, CropExtraCount);
                    for (std::size_t i = 0; i < extra_count; ++i) {
                        write_crop(crop_regions[i + 1u], CropExtraBase + i * CropParamStride);
                    }
                } else if (request.filters.crop_region) {
                    write_crop(*request.filters.crop_region, CropFlags);
                }

                const auto& ellipsoid_regions = request.filters.ellipsoid_regions;
                if (!ellipsoid_regions.empty()) {
                    write_ellipsoid(ellipsoid_regions.front(), EllipsoidFlags);
                    const std::size_t extra_count = std::min<std::size_t>(ellipsoid_regions.size() - 1u, EllipsoidExtraCount);
                    for (std::size_t i = 0; i < extra_count; ++i) {
                        write_ellipsoid(ellipsoid_regions[i + 1u], EllipsoidExtraBase + i * EllipsoidParamStride);
                    }
                } else if (request.filters.ellipsoid_region) {
                    write_ellipsoid(*request.filters.ellipsoid_region, EllipsoidFlags);
                }

                std::size_t polygon_slot = 0;
                for (const auto& polygon : request.filters.crop_polygon_regions) {
                    const auto& vertices = polygon.bounds.vertices;
                    if (polygon_slot >= CropPolygonCount ||
                        vertices.size() < lfs::core::crop_polygon::kMinVertices ||
                        vertices.size() > lfs::core::crop_polygon::kMaxVertices) {
                        continue;
                    }
                    const std::size_t flags_index = CropPolygonBase + polygon_slot++ * CropPolygonParamStride;
                    writeVec4(dst,
                              flags_index,
                              glm::vec4(1.0f,
                                        polygon.inverse ? 1.0f : 0.0f,
                                        polygon.desaturate ? 1.0f : 0.0f,
                                        static_cast<float>(polygon.parent_node_index)));
                    writeVec4(dst, flags_index + CropPolygonParams,
                              glm::vec4(polygon.bounds.half_depth, static_cast<float>(vertices.size()), 0.0f, 0.0f));
                    writeMat4Rows(dst, flags_index + CropPolygonTransform, polygon.bounds.transform);
                    for (std::size_t i = 0; i < vertices.size(); i += 2) {
                        const glm::vec2 next = i + 1 < vertices.size() ? vertices[i + 1] : glm::vec2(0.0f);
                        writeVec4(dst, flags_index + CropPolygonVertices + i / 2, glm::vec4(vertices[i], next));
                    }
                }

                if (request.filters.view_volume) {
                    writeVec4(dst,
                              ViewFlags,
                              glm::vec4(1.0f,
                                        request.filters.cull_outside_view_volume ? 1.0f : 0.0f,
                                        0.0f,
                                        0.0f));
                    writeVec4(dst, ViewMin, glm::vec4(request.filters.view_volume->min, 0.0f));
                    writeVec4(dst, ViewMax, glm::vec4(request.filters.view_volume->max, 0.0f));
                    writeMat4Rows(dst, ViewTransform, request.filters.view_volume->transform);
                }

                const float clip_near = lfs::rendering::effectiveNearPlane(
                    request.frame_view.orthographic, request.frame_view.near_plane);
                const float clip_far = lfs::rendering::effectiveFarPlane(request.frame_view.far_plane);
                writeVec4(dst,
                          VisibilityFlags,
                          glm::vec4(node_visibility_cull ? 1.0f : 0.0f,
                                    clip_near,
                                    clip_far,
                                    1.0f));
                writeVec4(dst,
                          EmphasisFlags,
                          glm::vec4(request.overlay.emphasis.dim_non_emphasized ? 1.0f : 0.0f,
                                    transform_indices_enabled ? 1.0f : 0.0f,
                                    static_cast<float>(node_mask_count),
                                    0.0f));
                writeVec4(dst,
                          CursorFlags,
                          glm::vec4(request.overlay.cursor.enabled ? 1.0f : 0.0f,
                                    request.overlay.cursor.saturation_preview ? 1.0f : 0.0f,
                                    request.overlay.cursor.saturation_amount,
                                    request.overlay.markers.ring_width));
                writeVec4(dst,
                          MarkerFlags,
                          glm::vec4(request.overlay.markers.show_rings ? 1.0f : 0.0f,
                                    request.overlay.markers.show_center_markers ? 1.0f : 0.0f,
                                    request.overlay.markers.show_object_outline ? 1.0f : 0.0f,
                                    std::isfinite(request.overlay.markers.outline_threshold) ? std::clamp(request.overlay.markers.outline_threshold, 0.05f, 0.95f) : 0.5f));
                const bool cursor_selection_enabled =
                    !request.overlay.cursor.saturation_preview &&
                    request.overlay.cursor.enabled &&
                    request.overlay.cursor.radius > 0.0f;
                writeVec4(dst,
                          SelectionCursor,
                          glm::vec4(request.overlay.cursor.cursor.x,
                                    request.overlay.cursor.cursor.y,
                                    std::max(request.overlay.cursor.radius, 0.0f),
                                    cursor_selection_enabled ? 1.0f : 0.0f));
                writeVec4(dst,
                          SelectionFlags,
                          glm::vec4(selection_enabled ? 1.0f : 0.0f,
                                    preview_enabled ? 1.0f : 0.0f,
                                    request.overlay.emphasis.transient_mask.additive ? 1.0f : 0.0f,
                                    request.overlay.emphasis.focused_gaussian_id >= 0
                                        ? static_cast<float>(request.overlay.emphasis.focused_gaussian_id)
                                        : -1.0f));

                return cpu;
            } catch (const std::exception& e) {
                return std::unexpected(std::format("VkSplat failed to stage overlay parameters: {}", e.what()));
            }
        }

        [[nodiscard]] VksplatViewportRenderer::ModelInputSnapshot makeModelInputSnapshot(
            const lfs::core::SplatData& splat_data) {
            const auto tensor_ptr = [](const Tensor& tensor) -> const void* {
                // Prefer generation-checked exportable base so a grow cannot
                // leave a baked pointer in the snapshot (matches FastGS bind).
                if (!tensor.is_valid()) {
                    return nullptr;
                }
                if (tensor.has_exportable_provenance()) {
                    return lfs::core::resolve_exportable_device_ptr(tensor);
                }
                return tensor.data_ptr();
            };
            const auto tensor_bytes = [](const Tensor& tensor) -> std::size_t {
                return tensor.is_valid() ? tensor.bytes() : 0;
            };

            const Tensor& means = splat_data.means_raw();
            const Tensor& scaling = splat_data.scaling_raw();
            const Tensor& rotation = splat_data.rotation_raw();
            const Tensor& opacity = splat_data.opacity_raw();
            const Tensor& sh0 = splat_data.sh0_raw();
            const Tensor& shn = splat_data.shN_raw();
            const Tensor& shn_bounds = splat_data.shN_value_bounds();
            const Tensor* deleted_ptr_src =
                splat_data.has_deleted_mask() ? &splat_data.deleted() : nullptr;
            const bool shn_q16 = splat_data.shN_value_quantized();
            std::uint64_t exportable_generation = 0;
            if (shn.is_valid() && shn.has_exportable_provenance()) {
                exportable_generation = shn.exportable_bound_generation();
                if (auto ctrl = shn.exportable_control()) {
                    const auto* c =
                        static_cast<const lfs::core::SplatExportableStorage::Control*>(
                            ctrl.get());
                    if (c) {
                        exportable_generation = c->generation;
                    }
                }
            }
            return VksplatViewportRenderer::ModelInputSnapshot{
                .model = &splat_data,
                .count = static_cast<std::size_t>(splat_data.size()),
                .max_sh_degree = splat_data.get_max_sh_degree(),
                .active_sh_degree = splat_data.get_active_sh_degree(),
                .means = tensor_ptr(means),
                .scaling = tensor_ptr(scaling),
                .rotation = tensor_ptr(rotation),
                .opacity = tensor_ptr(opacity),
                .sh0 = tensor_ptr(sh0),
                .shn = tensor_ptr(shn),
                .shn_bounds = tensor_ptr(shn_bounds),
                .deleted = deleted_ptr_src ? tensor_ptr(*deleted_ptr_src) : nullptr,
                .deleted_version = splat_data.deleted_mask_version(),
                .exportable_generation = exportable_generation,
                .shn_q16 = shn_q16,
                .means_bytes = tensor_bytes(means),
                .scaling_bytes = tensor_bytes(scaling),
                .rotation_bytes = tensor_bytes(rotation),
                .opacity_bytes = tensor_bytes(opacity),
                .sh0_bytes = tensor_bytes(sh0),
                .shn_bytes = tensor_bytes(shn),
                .shn_bounds_bytes = tensor_bytes(shn_bounds),
                .deleted_bytes = deleted_ptr_src ? tensor_bytes(*deleted_ptr_src) : 0,
            };
        }

        [[nodiscard]] bool matchesExceptDeletedMask(
            const VksplatViewportRenderer::ModelInputSnapshot& a,
            const VksplatViewportRenderer::ModelInputSnapshot& b) {
            return a.valid() && b.valid() &&
                   a.model == b.model &&
                   a.count == b.count &&
                   a.max_sh_degree == b.max_sh_degree &&
                   a.active_sh_degree == b.active_sh_degree &&
                   a.exportable_generation == b.exportable_generation &&
                   a.shn_q16 == b.shn_q16 &&
                   a.means == b.means &&
                   a.scaling == b.scaling &&
                   a.rotation == b.rotation &&
                   a.opacity == b.opacity &&
                   a.sh0 == b.sh0 &&
                   a.shn == b.shn &&
                   a.shn_bounds == b.shn_bounds &&
                   a.means_bytes == b.means_bytes &&
                   a.scaling_bytes == b.scaling_bytes &&
                   a.rotation_bytes == b.rotation_bytes &&
                   a.opacity_bytes == b.opacity_bytes &&
                   a.sh0_bytes == b.sh0_bytes &&
                   a.shn_bytes == b.shn_bytes &&
                   a.shn_bounds_bytes == b.shn_bounds_bytes;
        }

        [[nodiscard]] std::shared_ptr<VulkanExternalTensorStorage> vulkanExternalStorage(
            const Tensor& tensor) {
            if (!tensor.is_valid() || !tensor.is_external_storage() ||
                tensor.external_storage_kind() != "vulkan_external_buffer") {
                return nullptr;
            }
            auto owner = tensor.external_storage_owner();
            if (!owner) {
                return nullptr;
            }
            return std::static_pointer_cast<VulkanExternalTensorStorage>(std::move(owner));
        }

        [[nodiscard]] std::expected<void, std::string> waitForInputTensorStream(
            const cudaStream_t stream,
            const Tensor& tensor,
            const std::string_view label) {
            try {
                // sync_to_stream (not waitForCUDAStream) so the home stream and
                // any recorded cross-stream uses are ordered before the
                // render-stream read, and the read is recorded for the free.
                tensor.sync_to_stream(stream);
                return {};
            } catch (const std::exception& e) {
                return std::unexpected(std::format(
                    "VkSplat failed to order {} stream before Vulkan read: {}",
                    label,
                    e.what()));
            }
        }

        [[nodiscard]] std::expected<void, std::string> waitForSplatInputStreams(
            const cudaStream_t stream,
            const lfs::core::SplatData& splat_data) {
            if (auto ok = waitForInputTensorStream(stream, splat_data.means_raw(), "means"); !ok) {
                return std::unexpected(ok.error());
            }
            if (auto ok = waitForInputTensorStream(stream, splat_data.sh0_raw(), "sh0"); !ok) {
                return std::unexpected(ok.error());
            }
            if (splat_data.shN_raw().is_valid() && splat_data.shN_raw().numel() > 0) {
                if (auto ok = waitForInputTensorStream(stream, splat_data.shN_raw(), "shN"); !ok) {
                    return std::unexpected(ok.error());
                }
            }
            if (splat_data.shN_value_quantized()) {
                if (auto ok = waitForInputTensorStream(stream, splat_data.shN_value_bounds(), "shN bounds"); !ok) {
                    return std::unexpected(ok.error());
                }
            }
            if (auto ok = waitForInputTensorStream(stream, splat_data.rotation_raw(), "rotation"); !ok) {
                return std::unexpected(ok.error());
            }
            if (auto ok = waitForInputTensorStream(stream, splat_data.scaling_raw(), "scaling"); !ok) {
                return std::unexpected(ok.error());
            }
            if (auto ok = waitForInputTensorStream(stream, splat_data.opacity_raw(), "opacity"); !ok) {
                return std::unexpected(ok.error());
            }
            if (splat_data.deleted_mask_matches_size()) {
                if (auto ok = waitForInputTensorStream(stream, splat_data.deleted(), "deleted mask"); !ok)
                    return std::unexpected(ok.error());
            }
            return {};
        }

        [[nodiscard]] std::expected<void, std::string> requireCudaFloat32ContiguousTensor(
            const Tensor& tensor,
            const std::string_view label) {
            if (!tensor.is_valid() || tensor.data_ptr() == nullptr) {
                return std::unexpected(std::format("VkSplat LOD page upload missing {}", label));
            }
            if (tensor.dtype() != DataType::Float32) {
                return std::unexpected(std::format("VkSplat LOD page upload expected Float32 {}", label));
            }
            if (tensor.device() != Device::CUDA) {
                return std::unexpected(std::format("VkSplat LOD page upload expected CUDA {}", label));
            }
            if (!tensor.is_contiguous()) {
                return std::unexpected(std::format("VkSplat LOD page upload expected contiguous {}", label));
            }
            return {};
        }

        void populateVksplatCameraUniforms(
            VulkanGSRendererUniforms& uniforms,
            const lfs::rendering::FrameView& frame_view,
            const int active_sh_degree,
            const std::uint32_t shN_layout_slots,
            const std::size_t num_splats,
            const std::size_t model_num_splats,
            const bool equirectangular,
            const bool gut,
            const bool mip_filter,
            const float eye_setback = 0.0f,
            const bool ray_quad = false) {
            uniforms = {};
            uniforms.image_width = static_cast<std::uint32_t>(frame_view.size.x);
            uniforms.image_height = static_cast<std::uint32_t>(frame_view.size.y);
            uniforms.grid_width = _CEIL_DIV(uniforms.image_width, TILE_WIDTH);
            uniforms.grid_height = _CEIL_DIV(uniforms.image_height, TILE_HEIGHT);
            const glm::ivec2 camera_size = frame_view.cameraSize();
            uniforms.render_origin_x = static_cast<std::uint32_t>(std::max(frame_view.subregion_origin.x, 0));
            uniforms.render_origin_y = static_cast<std::uint32_t>(std::max(frame_view.subregion_origin.y, 0));
            uniforms.camera_width = static_cast<std::uint32_t>(std::max(camera_size.x, 1));
            uniforms.camera_height = static_cast<std::uint32_t>(std::max(camera_size.y, 1));
            uniforms.num_splats = static_cast<std::uint32_t>(num_splats);
            uniforms.model_num_splats = static_cast<std::uint32_t>(
                std::min<std::size_t>(model_num_splats, std::numeric_limits<std::uint32_t>::max()));
            uniforms.active_sh = static_cast<std::uint32_t>(active_sh_degree);
            uniforms.shN_layout_slots = shN_layout_slots;
            uniforms.camera_model = packedVksplatCameraModel(frame_view, equirectangular, gut, ray_quad);
            uniforms.mip_filter = mip_filter ? 1u : 0u;
            uniforms.rasterization_scale =
                std::isfinite(frame_view.rasterization_scale) && frame_view.rasterization_scale > 0.0f
                    ? frame_view.rasterization_scale
                    : 1.0f;

            const auto intrinsics = frame_view.getCameraIntrinsics();
            uniforms.fx = intrinsics.focal_x;
            uniforms.fy = intrinsics.focal_y;
            uniforms.cx = intrinsics.center_x;
            uniforms.cy = intrinsics.center_y;
            if (frame_view.orthographic && (frame_view.ortho_shear.x != 0.0f || frame_view.ortho_shear.y != 0.0f)) {
                // Data camera space is +X right, +Y down, +Z forward (shifted by eye_setback).
                uniforms.dist_coeffs[0] = frame_view.ortho_shear.x;
                uniforms.dist_coeffs[1] = -frame_view.ortho_shear.y;
                uniforms.dist_coeffs[2] = frame_view.ortho_focus_distance + eye_setback;
                uniforms.dist_coeffs[3] = 0.0f;
            }

            const glm::mat3 camera_to_world =
                lfs::rendering::dataCameraToWorldFromVisualizerRotation(frame_view.rotation);
            const glm::mat3 world_to_camera = glm::transpose(camera_to_world);
            const glm::vec3 translation = -world_to_camera * frame_view.translation;

            std::array<float, 16> row_major_view{};
            row_major_view[15] = 1.0f;
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 3; ++col) {
                    row_major_view[static_cast<std::size_t>(row * 4 + col)] = world_to_camera[col][row];
                }
            }
            row_major_view[3] = translation.x;
            row_major_view[7] = translation.y;
            row_major_view[11] = translation.z + eye_setback;
            uniforms.depth_offset = eye_setback;
            for (int row = 0; row < 4; ++row) {
                for (int col = 0; col < 4; ++col) {
                    uniforms.world_view_transform[4 * row + col] =
                        row_major_view[static_cast<std::size_t>(4 * col + row)];
                }
            }
        }

        [[nodiscard]] VulkanGSLodSelectUniforms makeGpuLodSelectUniforms(
            const lfs::rendering::GaussianLodGpuTraversalState& state,
            const std::size_t output_capacity,
            const std::size_t physical_node_count,
            const std::size_t logical_chunk_count,
            const std::uint32_t current_frame,
            const std::uint32_t fade_frames) {
            constexpr float kDegreesToRadians = 3.14159265358979323846f / 180.0f;
            const float inner_degrees = std::clamp(state.cone_inner_degrees, 0.0f, 180.0f);
            const float outer_degrees = std::clamp(state.cone_outer_degrees, 0.0f, 180.0f);
            const float cone_dot0 =
                inner_degrees > 0.0f
                    ? std::cos(inner_degrees * 0.5f * kDegreesToRadians)
                    : 1.0f;
            const float raw_cone_dot =
                outer_degrees > 0.0f
                    ? std::cos(outer_degrees * 0.5f * kDegreesToRadians)
                    : 1.0f;
            const float cone_dot = std::min(raw_cone_dot, cone_dot0);

            VulkanGSLodSelectUniforms uniforms{};
            uniforms.node_count = static_cast<std::uint32_t>(
                std::min<std::size_t>(state.node_count, std::numeric_limits<std::uint32_t>::max()));
            uniforms.output_capacity = static_cast<std::uint32_t>(
                std::min<std::size_t>(output_capacity, std::numeric_limits<std::uint32_t>::max()));
            uniforms.chunk_splats = static_cast<std::uint32_t>(lfs::core::SplatLodTree::kChunkSplats);
            uniforms.invalid_page = lfs::core::SplatLodTree::kInvalidPage;
            uniforms.pixel_scale_limit = state.pixel_scale_limit;
            uniforms.object_scale = state.object_scale;
            uniforms.behind_camera_penalty = state.behind_camera_penalty;
            uniforms.cone_foveation = state.cone_foveation;
            uniforms.cone_dot0 = cone_dot0;
            uniforms.cone_dot = cone_dot;
            uniforms.cone_blend_denominator = cone_dot0 - cone_dot;
            uniforms.cone_tail_valid = cone_dot >= 1.0e-6f ? 1.0f : 0.0f;
            const glm::mat4& object_to_view = state.object_to_view;
            uniforms.view_row0[0] = object_to_view[0][0];
            uniforms.view_row0[1] = object_to_view[1][0];
            uniforms.view_row0[2] = object_to_view[2][0];
            uniforms.view_row0[3] = object_to_view[3][0];
            uniforms.view_row1[0] = object_to_view[0][1];
            uniforms.view_row1[1] = object_to_view[1][1];
            uniforms.view_row1[2] = object_to_view[2][1];
            uniforms.view_row1[3] = object_to_view[3][1];
            uniforms.view_row2[0] = object_to_view[0][2];
            uniforms.view_row2[1] = object_to_view[1][2];
            uniforms.view_row2[2] = object_to_view[2][2];
            uniforms.view_row2[3] = object_to_view[3][2];
            uniforms.outside_view_foveation = std::clamp(state.outside_view_foveation, 0.0f, 1.0f);
            uniforms.viewport_half_tan_x = state.viewport_half_tan_x;
            uniforms.viewport_half_tan_y = state.viewport_half_tan_y;
            uniforms.ortho_half_width = state.ortho_half_width;
            uniforms.ortho_half_height = state.ortho_half_height;
            uniforms.viewport_foveation = state.viewport_foveation ? 1u : 0u;
            uniforms.orthographic = state.orthographic ? 1u : 0u;
            uniforms.physical_node_count = static_cast<std::uint32_t>(
                std::min<std::size_t>(physical_node_count, std::numeric_limits<std::uint32_t>::max()));
            uniforms.logical_chunk_count = static_cast<std::uint32_t>(
                std::min<std::size_t>(logical_chunk_count, std::numeric_limits<std::uint32_t>::max()));
            uniforms.current_frame = current_frame;
            uniforms.fade_frames = fade_frames;
            return uniforms;
        }

        struct ComposePushConstants {
            std::uint32_t width = 0;
            std::uint32_t height = 0;
            std::uint32_t transparent_background = 0;
            std::uint32_t depth_view = 0;
            glm::vec4 background{0.0f, 0.0f, 0.0f, 1.0f};
            float depth_min = 0.0f;
            float depth_max = 1.0f;
            std::uint32_t depth_visualization_mode = 0;
            float pad2 = 0.0f;
            float color_exposure = 1.0f;
            std::uint32_t color_tonemapping = 0;
            std::uint32_t splat_render_profile = 0;
            std::uint32_t normal_view = 0;
            glm::vec4 normal_intrinsics{};  // fx, fy, cx, cy in full camera pixels
            glm::uvec4 normal_camera{};     // full extent, subregion origin
            glm::uvec4 normal_projection{}; // packed model in x
        };
        static_assert(sizeof(ComposePushConstants) == 112);

    } // namespace

    struct VksplatViewportRenderer::ComposePipeline {
        VkShaderModule shader_module = VK_NULL_HANDLE;
        VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
        VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        std::array<std::uint32_t, 3> max_group_count{};

        void destroy(VkDevice device) {
            if (device == VK_NULL_HANDLE) {
                return;
            }
            if (pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, pipeline, nullptr);
            }
            if (pipeline_layout != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
            }
            if (descriptor_set_layout != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(device, descriptor_set_layout, nullptr);
            }
            if (shader_module != VK_NULL_HANDLE) {
                vkDestroyShaderModule(device, shader_module, nullptr);
            }
            *this = {};
        }
    };

    std::expected<void, std::string>
    VksplatViewportRenderer::CudaTimelineHandoff::initialize(
        VulkanContext& context,
        const std::string_view error_label,
        const std::string_view debug_name) {
        if (!context.createExternalTimelineSemaphore(0, vk_semaphore, "vulkan.vksplat.timeline_semaphore")) {
            return std::unexpected(std::format(
                "{} creation failed: {}", error_label, context.lastError()));
        }

        const auto handle = context.releaseExternalSemaphoreNativeHandle(vk_semaphore);
        if (!VulkanContext::externalNativeHandleValid(handle)) {
            context.destroyExternalSemaphore(vk_semaphore);
            return std::unexpected(std::format("{} export failed", error_label));
        }

        lfs::rendering::CudaVulkanExternalSemaphoreImport import{
            .semaphore_handle = handle,
            .initial_value = vk_semaphore.initial_value,
        };
        if (!cuda_semaphore.init(import)) {
            const std::string error = cuda_semaphore.lastError();
            context.destroyExternalSemaphore(vk_semaphore);
            return std::unexpected(std::format("{} CUDA import failed: {}", error_label, error));
        }

        value = 0;
        context.setDebugObjectName(VK_OBJECT_TYPE_SEMAPHORE, vk_semaphore.semaphore, debug_name);
        return {};
    }

    void VksplatViewportRenderer::CudaTimelineHandoff::reset(VulkanContext* const context) {
        cuda_semaphore.reset();
        if (context != nullptr) {
            context->destroyExternalSemaphore(vk_semaphore);
        } else {
            vk_semaphore = {};
        }
        value = 0;
    }

    VksplatViewportRenderer::VksplatViewportRenderer() {
        // Created here (not in ensureInitialized) so the trainer↔viewer
        // handshake can target the render stream from the very first frame.
        cudaStreamCreateWithFlags(&render_stream_, cudaStreamNonBlocking);
    }

    VksplatViewportRenderer::VksplatViewportRenderer(DeferRenderStream) {
        // Point-cloud frames keep their current CUDA stream until the first handshake.
    }

    VksplatViewportRenderer::~VksplatViewportRenderer() {
        try {
            reset();
        } catch (const lfs::Exception& e) {
            if (context_)
                context_->noteFailure(e);
            LOG_ERROR("VkSplat viewport renderer reset failed during destruction: {}",
                      lfs::format_for_developer(e.error()));
        } catch (const std::exception& e) {
            if (context_)
                context_->noteFailure(e);
            LOG_ERROR("VkSplat viewport renderer reset failed during destruction: {}", e.what());
        } catch (...) {
            LOG_ERROR("VkSplat viewport renderer reset failed during destruction with an unknown error");
        }
    }

    struct VksplatViewportRenderer::SharedScratchGroupState {
        static constexpr std::size_t kMaxSubmissions = 8;
        std::size_t depth = 0;
        std::optional<RasterizerArenaRenderGuard> guard;
        std::uint64_t last_submitted_value = 0;
        std::uint64_t arena_generation = 0;
        std::uint64_t turn_id = 0;
        bool backing_abandoned = false;
        std::array<std::pair<VkSemaphore, std::uint64_t>, kMaxSubmissions> submitted_timings{};
        std::size_t submitted_count = 0;

        void recordTimingSubmission(const VkSemaphore semaphore,
                                    const std::uint64_t value) noexcept {
            if (semaphore == VK_NULL_HANDLE || value == 0) {
                return;
            }
            if (submitted_count < kMaxSubmissions) {
                submitted_timings[submitted_count++] = {semaphore, value};
            } else {
                submitted_timings[kMaxSubmissions - 1u] = {semaphore, value};
            }
        }

        void recordSubmission(const VkSemaphore render_semaphore,
                              const std::uint64_t completion_value) noexcept {
            last_submitted_value = completion_value;
            recordTimingSubmission(render_semaphore, completion_value);
        }
    };

    VksplatViewportRenderer::ScopedSharedScratchGroup::ScopedSharedScratchGroup(
        VksplatViewportRenderer* const owner) noexcept
        : owner_(owner) {
        if (owner_) {
            owner_->beginSharedScratchGroup();
        }
    }

    VksplatViewportRenderer::ScopedSharedScratchGroup::ScopedSharedScratchGroup(
        ScopedSharedScratchGroup&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)) {}

    VksplatViewportRenderer::ScopedSharedScratchGroup::~ScopedSharedScratchGroup() {
        if (owner_) {
            owner_->endSharedScratchGroup();
        }
    }

    void VksplatViewportRenderer::beginSharedScratchGroup() noexcept {
        if (!shared_scratch_group_) {
            try {
                shared_scratch_group_ = std::make_unique<SharedScratchGroupState>();
            } catch (const std::exception& e) {
                LOG_ERROR("VkSplat shared scratch group allocation failed: {}", e.what());
                return;
            } catch (...) {
                LOG_ERROR("VkSplat shared scratch group allocation failed with an unknown error");
                return;
            }
        }
        ++shared_scratch_group_->depth;
    }

    void VksplatViewportRenderer::endSharedScratchGroup() noexcept {
        if (!shared_scratch_group_ || shared_scratch_group_->depth == 0) {
            return;
        }
        --shared_scratch_group_->depth;
        if (shared_scratch_group_->depth > 0) {
            return;
        }
        auto& group = *shared_scratch_group_;
        if (group.guard) {
            if (!group.backing_abandoned &&
                group.last_submitted_value != 0 &&
                render_complete_cuda_.handle() != nullptr) {
                group.guard->awaitVulkanRelease(
                    render_complete_cuda_.handle(),
                    group.last_submitted_value,
                    render_stream_);
            }
            if (!group.backing_abandoned && group.submitted_count > 0) {
                const std::uint64_t turn_id =
                    group.turn_id != 0 ? group.turn_id : ++shared_scratch_turn_serial_;
                for (std::size_t i = 0; i < group.submitted_count; ++i) {
                    recordSharedScratchTiming(
                        group.submitted_timings[i].first,
                        group.submitted_timings[i].second,
                        group.arena_generation,
                        turn_id,
                        /*is_turn_final=*/i + 1u == group.submitted_count);
                }
            }
            group.guard.reset();
        }
        group.last_submitted_value = 0;
        group.arena_generation = 0;
        group.turn_id = 0;
        group.backing_abandoned = false;
        group.submitted_count = 0;
    }

    void VksplatViewportRenderer::recordSharedScratchTiming(
        const VkSemaphore signal_semaphore,
        const std::uint64_t completion_value,
        const std::uint64_t arena_generation,
        const std::uint64_t turn_id,
        const bool is_turn_final) noexcept {
        if (signal_semaphore == VK_NULL_HANDLE || completion_value == 0) {
            return;
        }
        if (pending_timing_count_ == kPendingTimingCapacity) {
            pending_timing_head_ = (pending_timing_head_ + 1u) % kPendingTimingCapacity;
            --pending_timing_count_;
        }
        const std::size_t tail = (pending_timing_head_ + pending_timing_count_) % kPendingTimingCapacity;
        pending_shared_scratch_timings_[tail] = PendingSharedScratchTiming{
            .signal_semaphore = signal_semaphore,
            .completion_value = completion_value,
            .arena_generation = arena_generation,
            .turn_id = turn_id,
            .is_turn_final = is_turn_final,
        };
        ++pending_timing_count_;
    }

    void VksplatViewportRenderer::requestArenaHandoff() {
        auto& arena = lfs::core::GlobalArenaManager::instance().get_arena();
        arena_handoff_token_ = arena.request_render_handoff(arena_handoff_token_);
    }

    void VksplatViewportRenderer::resetPassiveHandoffWait() noexcept {
        passive_handoff_wait_started_at_ = {};
        passive_handoff_wait_ms_ = 0.0;
        passive_handoff_wait_recorded_ = false;
    }

    void VksplatViewportRenderer::recordPassiveHandoffPoll(
        const bool ready,
        const std::chrono::steady_clock::time_point now) noexcept {
        const bool waiting = passive_handoff_wait_started_at_ != std::chrono::steady_clock::time_point{};
        if (!ready) {
            if (!waiting) {
                passive_handoff_wait_started_at_ = now;
            }
            passive_handoff_wait_recorded_ = false;
            return;
        }
        if (waiting) {
            const double wait_ms = std::clamp(
                std::chrono::duration<double, std::milli>(now - passive_handoff_wait_started_at_).count(),
                0.0, 200.0);
            passive_handoff_wait_ms_ = passive_handoff_wait_ms_ > 0.0
                                           ? 0.7 * passive_handoff_wait_ms_ + 0.3 * wait_ms
                                           : wait_ms;
            passive_handoff_wait_started_at_ = {};
            passive_handoff_wait_recorded_ = true;
        } else if (!std::exchange(passive_handoff_wait_recorded_, false)) {
            passive_handoff_wait_ms_ *= 0.7;
        }
    }

    void VksplatViewportRenderer::cancelArenaHandoff() {
        handoff_wait_started_at_ = {};
        // Keep the smoothed wait: idle scratch release cancels handoffs while
        // training runs, and the preview budget still needs the estimate.
        passive_handoff_wait_started_at_ = {};
        passive_handoff_wait_recorded_ = false;
        if (arena_handoff_token_ == 0) {
            return;
        }
        if (auto* arena = lfs::core::GlobalArenaManager::instance().try_get_arena()) {
            arena->cancel_render_handoff(arena_handoff_token_);
        }
        arena_handoff_token_ = 0;
    }

    void VksplatViewportRenderer::setCameraNavigating(const bool navigating) {
        if (camera_navigating_ && !navigating) {
            // The last navigation frame kept the next window; hand it back now
            // instead of letting training wait out the lease.
            cancelArenaHandoff();
        }
        camera_navigating_ = navigating;
        camera_navigating_atomic_.store(navigating, std::memory_order_release);
    }

    bool VksplatViewportRenderer::preferPrivateScratchDuringTraining(
        const std::size_t required_bytes) const noexcept {
        if (force_shared_scratch_for_testing_) {
            return false;
        }
        if (shared_scratch_group_ && shared_scratch_group_->depth > 0 &&
            shared_scratch_group_->guard.has_value()) {
            return false;
        }
        if (lfs::core::MemoryPressureCoordinator::instance().pressure_active()) {
            return false;
        }
        if (const auto* arena = lfs::core::GlobalArenaManager::instance().try_get_arena();
            arena != nullptr && arena->is_under_memory_pressure()) {
            return false;
        }

        const auto now = std::chrono::steady_clock::now();
        constexpr auto kVramProbeInterval = std::chrono::milliseconds(100);
        if (!last_private_scratch_vram_valid_ ||
            now - last_private_scratch_vram_check_ >= kVramProbeInterval) {
            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                last_private_scratch_vram_valid_ = false;
                return false;
            }
            last_private_scratch_free_bytes_ = free_bytes;
            last_private_scratch_vram_check_ = now;
            last_private_scratch_vram_valid_ = true;
        }

        constexpr std::size_t kMinScratchEstimateBytes = std::size_t{256} << 20;
        constexpr std::size_t kHeadroomMarginBytes = std::size_t{2} << 30;
        const std::size_t need = std::max({required_bytes, last_viewer_scratch_bytes_, kMinScratchEstimateBytes});
        if (need > (std::numeric_limits<std::size_t>::max() - kHeadroomMarginBytes) / 2u) {
            return false;
        }
        return last_private_scratch_free_bytes_ >= need * 2u + kHeadroomMarginBytes;
    }

    void VksplatViewportRenderer::harvestCompletedGpuTimings() {
        if (!initialized_) {
            return;
        }
        renderer_.harvestCompletedTimestamps();
    }

    bool VksplatViewportRenderer::pollArenaHandoff() {
        harvestCompletedGpuTimings();
        renewArenaHandoff();
        return lfs::core::GlobalArenaManager::instance().get_arena().render_frame_ready(arena_handoff_token_);
    }

    bool VksplatViewportRenderer::pollOrReserveArenaForRender(
        const bool is_explicit_edit,
        const bool trainer_actively_running) {
        harvestCompletedGpuTimings();
        auto& arena = lfs::core::GlobalArenaManager::instance().get_arena();
        arena_handoff_token_ = arena.request_render_handoff(arena_handoff_token_);
        if (arena_handoff_token_ == 0) {
            handoff_wait_started_at_ = {};
            passive_handoff_wait_started_at_ = {};
            passive_handoff_wait_recorded_ = false;
            return false;
        }
        const auto now = std::chrono::steady_clock::now();
        if (!trainer_actively_running) {
            // A paused trainer cannot run owed training turns; reclaim them
            // immediately so passive and explicit refreshes never starve.
            arena.withdraw_render_handoff_training_frames(arena_handoff_token_);
            handoff_wait_started_at_ = {};
            resetPassiveHandoffWait();
        } else {
            if (handoff_wait_started_at_ == std::chrono::steady_clock::time_point{}) {
                handoff_wait_started_at_ = now;
            } else if (now - handoff_wait_started_at_ >= kNavigationTrainingGrace) {
                // Reclaim owed training turns only when training is idle; an
                // active trainer retains its owed turns.
                arena.withdraw_render_handoff_training_frames(arena_handoff_token_);
            }
        }
        const bool ready = arena.render_frame_ready(arena_handoff_token_);
        if (trainer_actively_running) {
            if (is_explicit_edit) {
                passive_handoff_wait_started_at_ = {};
                passive_handoff_wait_recorded_ = false;
            } else {
                recordPassiveHandoffPoll(ready, now);
            }
        }
        if (ready) {
            handoff_wait_started_at_ = {};
        }
        return ready;
    }

    bool VksplatViewportRenderer::waitForArenaHandoff(const std::chrono::milliseconds timeout) {
        return waitForViewerArenaWindow(lfs::core::GlobalArenaManager::instance().get_arena(),
                                        arena_handoff_token_, timeout, kNavigationTrainingGrace);
    }

    void VksplatViewportRenderer::renewArenaHandoff() {
        if (arena_handoff_token_ == 0) {
            return;
        }
        auto& arena = lfs::core::GlobalArenaManager::instance().get_arena();
        arena_handoff_token_ = arena.request_render_handoff(arena_handoff_token_);
    }

    void VksplatViewportRenderer::releaseOutputSlot(const OutputSlot output_slot, const bool evict) {
        if (!context_) {
            return;
        }

        const std::size_t output_index = outputSlotIndex(output_slot);
        const std::uint64_t producer = last_submitted_render_value_;
        const std::uint64_t consumer = context_->lastFrameSubmitSerial();
        ring_.clearLogical(output_index, [&](OutputImageSlot& slot) {
            if (slot.image.image != VK_NULL_HANDLE) {
                context_->imageBarriers().forgetImage(slot.image.image, slot.image_generation);
            }
            if (slot.depth_image.image != VK_NULL_HANDLE) {
                context_->imageBarriers().forgetImage(slot.depth_image.image, slot.image_generation);
            }
            // Slot holds non-owning copies; pool owns the images. Serial 0 = never
            // acquired — must not call release.
            if (slot.color_pool_serial != 0) {
                output_pool_.release(slot.color_pool_serial, producer, consumer, evict);
            }
            if (slot.depth_pool_serial != 0) {
                output_pool_.release(slot.depth_pool_serial, producer, consumer, evict);
            }
        });
        releaseUnusedStochasticBuffers(output_slot, 0u);
    }

    void VksplatViewportRenderer::releaseIdleReadbackStagingBuffersLocked() {
        if (!context_ || context_->allocator() == VK_NULL_HANDLE) {
            return;
        }
        std::size_t remaining_bytes = 0;
        for (std::size_t i = 0; i < readback_slots_.size(); ++i) {
            auto& slot = readback_slots_[i];
            if (slot.staging_buffer == VK_NULL_HANDLE) {
                continue;
            }
            if (readback_ring_.cell(i).state == ReadbackTicketRing::State::Free) {
                vmaDestroyBuffer(context_->allocator(),
                                 slot.staging_buffer,
                                 slot.staging_allocation);
                slot.staging_buffer = VK_NULL_HANDLE;
                slot.staging_allocation = VK_NULL_HANDLE;
                slot.staging_info = {};
                slot.staging_capacity = 0;
            } else {
                remaining_bytes += static_cast<std::size_t>(slot.staging_capacity);
            }
        }
        lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
            "vulkan.vksplat.readback_buffer", "shared", remaining_bytes);
    }

    void VksplatViewportRenderer::releasePreviewResources() {
        std::lock_guard<std::mutex> readback_lock(readback_mutex_);
        if (!context_) {
            return;
        }

        releaseOutputSlot(OutputSlot::Preview, /*evict=*/true);
        releasePrivateScratchBuffers();
        releaseSharedScratchArena();
        drainRetiredScratchBuffers(false);
        reclaimCompletedFailedReadbackCells();
        releaseIdleReadbackStagingBuffersLocked();
        drainOutputImagePool(false, /*readback_mutex_held=*/true);
        trimOutputImagePoolAged();
        logVramBreakdownIfChanged("preview_release");
    }

    void VksplatViewportRenderer::retainPublishedSplitImages(const VkImageView left,
                                                             const VkImageView right) {
        const std::array views{left, right};
        if (views[0] == published_split_outputs_[0].view &&
            views[1] == published_split_outputs_[1].view) {
            return;
        }
        const std::uint64_t consumer = context_ ? context_->lastFrameSubmitSerial() : 0;
        for (std::size_t panel = 0; panel < views.size(); ++panel) {
            auto& published = published_split_outputs_[panel];
            if (published.view == views[panel]) {
                continue;
            }
            std::uint64_t serial = 0;
            if (views[panel] != VK_NULL_HANDLE) {
                // Only renderer-owned views belong to this pool. Interop and staged
                // panels have separate owners; the output ring has a fixed size.
                for (const auto& logical : ring_.table()) {
                    for (const auto& slot : logical) {
                        if (slot.image.view == views[panel]) {
                            serial = slot.color_pool_serial;
                        }
                    }
                }
                if (serial != 0) {
                    [[maybe_unused]] const bool retained = output_pool_.retain(serial);
                    LFS_VK_DEBUG_ASSERT(retained,
                                        "Published split image is not owned by the output pool (serial={})",
                                        serial);
                }
            }
            if (published.serial != 0) {
                // A partially rendered pair can retire one output while later GUI
                // frames still sample the previous publication.
                output_pool_.releaseRetained(published.serial, consumer);
            }
            published = {.view = views[panel], .serial = serial};
        }
    }

    void VksplatViewportRenderer::releaseSplitOutputResources() {
        std::lock_guard<std::mutex> readback_lock(readback_mutex_);
        if (!context_) {
            return;
        }

        const auto slot_has_resources = [this](const OutputSlot output_slot) {
            const auto& slots = ring_.table()[outputSlotIndex(output_slot)];
            return std::ranges::any_of(slots, [](const OutputImageSlot& slot) {
                return slot.image.image != VK_NULL_HANDLE ||
                       slot.depth_image.image != VK_NULL_HANDLE;
            });
        };
        if (!slot_has_resources(OutputSlot::SplitLeft) &&
            !slot_has_resources(OutputSlot::SplitRight)) {
            return;
        }

        releaseOutputSlot(OutputSlot::SplitLeft, /*evict=*/true);
        releaseOutputSlot(OutputSlot::SplitRight, /*evict=*/true);
        reclaimCompletedFailedReadbackCells();
        drainOutputImagePool(false, /*readback_mutex_held=*/true);
        trimOutputImagePoolAged();
        logVramBreakdownIfChanged("split_output_release");
    }

    void VksplatViewportRenderer::releaseSceneResources() {
        std::lock_guard<std::mutex> readback_lock(readback_mutex_);
        if (!context_) {
            return;
        }

        bool safe_to_release = true;
        try {
            renderer_.waitForPendingBatch();
        } catch (const std::exception& e) {
            if (context_)
                context_->noteFailure(e);
            LOG_WARN("VkSplat scene resource release falling back to device idle: {}", e.what());
            safe_to_release = false;
        }
        if (safe_to_release && !context_->waitForSubmittedFrames()) {
            LOG_WARN("VkSplat scene resource release falling back to device idle: {}",
                     context_->lastError());
            safe_to_release = false;
        }
        if (!safe_to_release && !context_->deviceWaitIdle()) {
            LOG_WARN("VkSplat scene resource release failed to idle device: {}", context_->lastError());
            return;
        }

        stopLodStreaming("LOD scene released before upload completed");
        releaseStochasticBuffers();
        detachManagedBuffers();
        for (std::size_t ring_slot = 0; ring_slot < kInputRingSize; ++ring_slot) {
            releaseDeletedMaskSlot(*context_, ring_slot);
            auto& overlay = cuda_overlays_[ring_slot];
            context_->destroyExternalBuffer(overlay.buffer);
            overlay = {};
        }
        context_->destroyExternalBuffer(cuda_selection_query_.buffer);
        cuda_selection_query_ = {};
        for (auto& snap : ring_uploaded_) {
            snap = {};
        }
        buffers_.num_splats = 0;
        buffers_.num_indices = 0;
        buffers_.is_unsorted_1 = true;
        resident_depth_wave_armed_ = 0;
        resident_sort_bits_ = 0;
        last_render_used_macro_chain_ = false;
        macro_chain_warmup_pending_ = true;
        uploaded_lod_indices_ = {};
        uploaded_lod_logical_indices_ = {};
        uploaded_lod_levels_ = {};
        uploaded_lod_weights_ = {};
        lod_indices_upload_pending_ = false;
        lod_logical_indices_upload_pending_ = false;
        lod_levels_upload_pending_ = false;
        lod_weights_upload_pending_ = false;
        gpu_lod_pixel_scale_feedback_ = 1.0f;
        gpu_lod_frozen_frames_ = 0;
        gpu_lod_last_candidate_count_ = 0;
        gpu_lod_last_overflow_count_ = 0;
        context_->destroyExternalBuffer(lod_page_inputs_.buffer);
        lod_page_inputs_ = {};
        releaseGpuLodTreeStorage();
        current_input_sh_degree_ = -1;

        const auto release_scene_lod_buffer = [&](auto& typed_buffer) {
            auto& dev = typed_buffer.deviceBuffer;
            if (dev.buffer == VK_NULL_HANDLE) {
                return;
            }
            const char* const label = dev.label;
            const auto extra_usage = dev.extra_usage;
            _VulkanBuffer owned = dev;
            dev = {};
            dev.label = label;
            dev.extra_usage = extra_usage;
            typed_buffer.clear();
            typed_buffer.shrink_to_fit();
            if (owned.allocation != VK_NULL_HANDLE) {
                renderer_.destroyBuffer(owned);
            }
        };
        release_scene_lod_buffer(buffers_.lod_indices);
        release_scene_lod_buffer(buffers_.lod_logical_indices);
        release_scene_lod_buffer(buffers_.lod_levels);
        release_scene_lod_buffer(buffers_.lod_weights);
        buffers_.has_lod_indices = false;
        buffers_.has_lod_logical_indices = false;
        buffers_.has_lod_levels = false;
        buffers_.has_lod_weights = false;

        releaseOutputSlot(OutputSlot::Preview, /*evict=*/true);
        releaseOutputSlot(OutputSlot::VrLeft, /*evict=*/true);
        releaseOutputSlot(OutputSlot::VrRight, /*evict=*/true);

        releasePrivateScratchBuffers();
        releaseSharedScratchArena();
        drainRetiredScratchBuffers(false);
        reclaimCompletedFailedReadbackCells();
        releaseIdleReadbackStagingBuffersLocked();
        drainOutputImagePool(false, /*readback_mutex_held=*/true);
        trimOutputImagePoolIdle();
        logVramBreakdownIfChanged("scene_release");
    }

    void VksplatViewportRenderer::reset() {
        finishBackgroundPrewarm(nullptr);
        prewarm_started_ = false;
        // Arena boundary callbacks take sync_mutex_ before readback_mutex_. Keep
        // cancellation in that same order so reset cannot invert the pair.
        cancelArenaHandoff();
        resetPassiveHandoffWait();
        clearPendingSharedScratchTimings();
        last_render_used_shared_scratch_ = false;
        last_viewer_scratch_bytes_ = 0;
        last_private_scratch_vram_valid_ = false;
        camera_navigating_ = false;
        camera_navigating_atomic_.store(false, std::memory_order_release);
        pending_group_scratch_bytes_ = 0;
        pending_lod_engine_wait_value_ = 0;
        submitted_lod_engine_wait_value_ = 0;
        pending_lod_resident_wait_values_.fill(0);
        submitted_lod_resident_wait_values_.fill(0);
        if (shared_scratch_group_) {
            if (shared_scratch_group_->guard &&
                shared_scratch_group_->last_submitted_value != 0 &&
                render_complete_cuda_.handle() != nullptr) {
                shared_scratch_group_->guard->awaitVulkanRelease(
                    render_complete_cuda_.handle(),
                    shared_scratch_group_->last_submitted_value,
                    render_stream_);
            }
            shared_scratch_group_->guard.reset();
            shared_scratch_group_->last_submitted_value = 0;
            shared_scratch_group_->arena_generation = 0;
            shared_scratch_group_->turn_id = 0;
            shared_scratch_group_->submitted_count = 0;
            shared_scratch_group_->depth = 0;
        }
        std::lock_guard<std::mutex> readback_lock(readback_mutex_);
        retainPublishedSplitImages(VK_NULL_HANDLE, VK_NULL_HANDLE);
        live_submit_callback_ = {};
        if (context_ && context_->device() != VK_NULL_HANDLE) {
            const VkDevice device = context_->device();
            const VkResult idle_result = lfs::rendering::vk_device_wait_idle_synced(device);
            if (idle_result != VK_SUCCESS) {
                LOG_ERROR("Vulkan: {}",
                          formatVkCheckFailure(
                              "vkDeviceWaitIdle(device)",
                              idle_result,
                              std::format("VkSplat renderer reset could not retire device work before resource destruction (device={:#x}, readback_timeline={:#x}, graphics_pool={:#x}, transfer_pool={:#x})",
                                          vkHandleValue(device),
                                          vkHandleValue(readback_timeline_),
                                          vkHandleValue(readback_graphics_pool_),
                                          vkHandleValue(readback_transfer_pool_)),
                              __FILE__,
                              __LINE__));
            }
            // Fail outstanding tickets after device idle so any waiter state sees error.
            readback_ring_.failAllOutstanding("VkSplat renderer reset destroyed outstanding readbacks");
            for (std::size_t i = 0; i < readback_slots_.size(); ++i) {
                auto& slot = readback_slots_[i];
                if (slot.staging_buffer != VK_NULL_HANDLE) {
                    vmaDestroyBuffer(context_->allocator(),
                                     slot.staging_buffer,
                                     slot.staging_allocation);
                }
                slot = {};
                readback_ring_.freeCell(i);
            }
            lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                "vulkan.vksplat.readback_buffer", "shared", 0);
            if (readback_graphics_pool_ != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, readback_graphics_pool_, nullptr);
                readback_graphics_pool_ = VK_NULL_HANDLE;
            }
            if (readback_transfer_pool_ != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, readback_transfer_pool_, nullptr);
                readback_transfer_pool_ = VK_NULL_HANDLE;
            }
            if (readback_timeline_ != VK_NULL_HANDLE) {
                vkDestroySemaphore(device, readback_timeline_, nullptr);
                readback_timeline_ = VK_NULL_HANDLE;
            }
            next_readback_ticket_ = 0;
            readback_ring_.reset();
        }
        stopLodStreaming("VkSplat renderer reset before LOD upload completed");
        releaseSharedScratchArena();
        drainRetiredScratchBuffers(true);
        if (render_stream_) {
            // release_stream synchronizes the stream before migrating its blocks
            // (and vkDeviceWaitIdle above already idled the device), so no separate
            // cudaStreamSynchronize is needed here.
            lfs::core::CudaMemoryPool::instance().release_stream(render_stream_);
            cudaStreamDestroy(render_stream_);
            render_stream_ = nullptr;
        }
        // Detach our managed VkBuffers from buffers_ before the renderer's
        // cleanupBuffers runs so it does not vkDestroyBuffer them out from
        // under us.
        if (initialized_) {
            detachManagedBuffers();
            releaseGpuLodTreeStorage();
            try {
                releaseStochasticBuffers();
                renderer_.cleanupBuffers(buffers_);
                renderer_.cleanup();
            } catch (const lfs::Exception& e) {
                if (context_)
                    context_->noteFailure(e);
                LOG_ERROR("VkSplat renderer cleanup during reset failed: {}",
                          lfs::format_for_developer(e.error()));
            } catch (const std::exception& e) {
                if (context_)
                    context_->noteFailure(e);
                LOG_ERROR("VkSplat renderer cleanup during reset failed: {}", e.what());
            } catch (...) {
                LOG_ERROR("VkSplat renderer cleanup during reset failed with an unknown error");
            }
        }
        for (auto& slot : cuda_deleted_mask_copies_) {
            if (context_) {
                context_->destroyExternalBuffer(slot.buffer);
            }
            slot = {};
        }
        for (auto& slot : cuda_overlays_) {
            if (context_) {
                context_->destroyExternalBuffer(slot.buffer);
            }
            slot = {};
        }
        if (context_) {
            context_->destroyExternalBuffer(cuda_selection_query_.buffer);
        }
        cuda_selection_query_ = {};
        if (context_) {
            context_->destroyExternalBuffer(lod_page_inputs_.buffer);
        }
        lod_page_inputs_ = {};
        for (auto& snap : ring_uploaded_) {
            snap = {};
        }
        for (auto& timeline : upload_timelines_) {
            timeline.reset(context_);
        }
        for (auto& timeline : overlay_upload_timelines_) {
            timeline.reset(context_);
        }
        selection_query_timeline_.reset(context_);
        lod_engine_timeline_.reset(context_);
        if (context_) {
            // After device idle: release live slot acquisitions into the pool,
            // then force-drain so every pooled image is destroyed exactly once.
            const std::uint64_t producer = last_submitted_render_value_;
            const std::uint64_t consumer = context_->lastFrameSubmitSerial();
            for (std::size_t logical = 0; logical < OutputSlotRing::kOutputSlotCount; ++logical) {
                ring_.clearLogical(logical, [&](OutputImageSlot& slot) {
                    if (slot.image.image != VK_NULL_HANDLE) {
                        context_->imageBarriers().forgetImage(slot.image.image, slot.image_generation);
                    }
                    if (slot.depth_image.image != VK_NULL_HANDLE) {
                        context_->imageBarriers().forgetImage(slot.depth_image.image,
                                                              slot.image_generation);
                    }
                    if (slot.color_pool_serial != 0) {
                        output_pool_.release(slot.color_pool_serial, producer, consumer);
                    }
                    if (slot.depth_pool_serial != 0) {
                        output_pool_.release(slot.depth_pool_serial, producer, consumer);
                    }
                });
            }
            drainOutputImagePool(true);
            if (compose_) {
                compose_->destroy(context_->device());
            }
            render_complete_cuda_.reset();
            if (render_complete_external_.semaphore != VK_NULL_HANDLE) {
                context_->destroyExternalSemaphore(render_complete_external_);
            } else if (render_complete_timeline_ != VK_NULL_HANDLE) {
                vkDestroySemaphore(context_->device(), render_complete_timeline_, nullptr);
            }
            if (vulkan_render_complete_timeline_ != VK_NULL_HANDLE) {
                vkDestroySemaphore(context_->device(), vulkan_render_complete_timeline_, nullptr);
            }
        }
        render_complete_external_ = {};
        render_complete_timeline_ = VK_NULL_HANDLE;
        vulkan_render_complete_timeline_ = VK_NULL_HANDLE;
        last_submitted_render_value_.store(0, std::memory_order_release);
        ring_graphics_consumer_serial_.fill(0);
        last_lod_page_borrow_value_ = 0;
        retired_input_storages_.clear();
        ring_.reset();
        current_input_sh_degree_ = -1;
        resident_depth_wave_armed_ = 0;
        resident_sort_bits_ = 0;
        last_render_used_macro_chain_ = false;
        macro_chain_warmup_pending_ = true;
        compose_.reset();
        buffers_ = {};
        uploaded_lod_indices_ = {};
        uploaded_lod_logical_indices_ = {};
        uploaded_lod_levels_ = {};
        uploaded_lod_weights_ = {};
        lod_indices_upload_pending_ = false;
        lod_logical_indices_upload_pending_ = false;
        lod_levels_upload_pending_ = false;
        lod_weights_upload_pending_ = false;
        gpu_lod_pixel_scale_feedback_ = 1.0f;
        gpu_lod_frozen_frames_ = 0;
        gpu_lod_last_candidate_count_ = 0;
        gpu_lod_last_overflow_count_ = 0;
        lod_page_cache_model_ = nullptr;
        lod_page_cache_.reset();
        gpu_lod_tree_ = {};
        // cleanup() dropped every program set and invalidated unpublished builds.
        program_sets_.clear();
        initialized_ = false;
        context_ = nullptr;
    }

    lfs::Result<bool> VksplatViewportRenderer::preparePrograms(const std::shared_ptr<const shaders::ShaderPrograms>& programs,
                                                               ProgramSetHandle& handle, std::function<void()> finished, const bool live) {
        if (!programs) {
            handle.reset();
            return true;
        }
        if (!initialized_)
            return false;
        std::erase_if(program_sets_, [&](const auto& entry) { return !entry.second.second || entry.second.first.expired() || entry.second.second->generation != renderer_.deviceGeneration(); });
        auto& cached = program_sets_[programs.get()];
        if (!cached.second) {
            std::vector<VulkanGSRenderer::ComputeProgramSource> sources;
            for (const auto& program : programs->hosts)
                sources.push_back({{.label = program->label, .bindings = program->bindings, .workgroup = program->workgroup, .required_subgroup_size = program->subgroup_size}, program->spirv});
            auto requested = renderer_.prepareProgramSet(std::move(sources), std::move(finished), live);
            if (!requested)
                return requested.error();
            cached = {programs, *requested};
        }
        handle = cached.second;
        return renderer_.programSetReady(handle);
    }

    std::expected<VksplatViewportRenderer::PreparedDraw, std::string> VksplatViewportRenderer::prepare(
        VulkanContext& context, const core::SplatData& model, const rendering::ViewportRenderRequest& request,
        const OutputSlot output_slot, const bool synchronize_input_upload, const bool capture) {
        if (auto ready = ensureInitialized(context); !ready)
            return std::unexpected(ready.error());
        const core::CUDAStreamGuard stream_guard(render_stream_);
        const auto reconcile = ScopeExit([&] { clampOrphanedInputRetirements(); });
        const bool lod = (request.lod_count > 0 && request.lod_indices) ||
                         (request.lod_gpu_traversal.enabled && request.lod_gpu_traversal.node_count > 0 && request.lod_gpu_traversal.output_capacity > 0);
        const auto degree = effectiveRenderShDegree(model, request.sh_degree, request.scene.node_active_sh_degrees);
        if (lod && model.lod_tree && model.lod_tree->rad_source.valid() && ensureLodPageCacheSnapshot(model)) {
            if (auto ready = ensureLodPageInputStorage(context, model, degree); !ready)
                return std::unexpected(ready.error());
        } else {
            const auto slot =
                synchronize_input_upload ? acquireTrainingRingSlot() : acquireRingSlot();
            if (auto ready = waitForRingSlot(slot, "shader preparation"); !ready)
                return std::unexpected(legacyErrorString(ready.error()));
            if (auto ready = prepareInputs(context, model, slot, false, degree); !ready)
                return std::unexpected(ready.error());
        }
        return prepareDecision(request, output_slot, synchronize_input_upload, capture);
    }

    VksplatViewportRenderer::PreparedDraw VksplatViewportRenderer::prepareDecision(
        const rendering::ViewportRenderRequest& request, OutputSlot output_slot, bool synchronize_input_upload, const bool capture) {
        const bool lod = (request.lod_count > 0 && request.lod_indices) ||
                         (request.lod_gpu_traversal.enabled && request.lod_gpu_traversal.node_count > 0 && request.lod_gpu_traversal.output_capacity > 0);
        const int mode = static_cast<int>(request.transparency_mode);
        const auto& guides = request.overlay.markers;
        const bool stochastic = (mode == 1 || mode == 2) && !request.gut && !lod && !depth_capture_mode_ && !capture &&
                                !request.deterministic_export && !request.depth_view && !request.normal_view && !request.require_exact_depth && output_slot != OutputSlot::Preview &&
                                !guides.show_rings && !guides.show_center_markers && !guides.show_object_outline;
        const bool candidate = !stochastic && !request.normal_view && !request.gut && renderer_.supportsFloat16Storage() && !synchronize_input_upload && !depth_capture_mode_ && !capture;
        const bool warmup = candidate && macro_chain_warmup_pending_ && !request.deterministic_export;
        VulkanGSRenderer::HostInputs inputs{buffers_.quant_pool, buffers_.shN_q16, buffers_.shN_f16,
                                            request.gut, candidate && !warmup, ((candidate && !warmup) || request.gut) && output_slot == OutputSlot::Preview && request.frame_view.subregion_full_size.y > 0};
        return PreparedDraw{inputs, hostsFor(inputs), renderer_.deviceGeneration(), stochastic, warmup};
    }

    VksplatViewportRenderer::GpuLodSelectionStatus
    VksplatViewportRenderer::gpuLodSelectionStatus() const {
        GpuLodSelectionStatus status;
        status.active = gpu_lod_selection_active_;
        status.capacity = gpu_lod_render_capacity_last_;
        status.selected = std::min(gpu_lod_last_candidate_count_, gpu_lod_render_capacity_last_);
        status.overflow = gpu_lod_last_overflow_count_;
        status.pixel_scale_feedback = gpu_lod_pixel_scale_feedback_;
        if (lod_page_cache_.configured()) {
            status.resident_chunks = lod_page_cache_.snapshot().resident_chunks;
            status.chunk_count = lod_page_cache_.snapshot().logical_chunks;
            status.pool_pages = lod_page_cache_.snapshot().physical_pages;
            status.streaming_jobs = lod_page_cache_.outstandingWorkCount();
        }
        status.touched_chunks = gpu_lod_protected_chunks_.size() + gpu_lod_prefetch_requests_.size();
        status.miss_chunks = gpu_lod_last_miss_count_;
        status.deferred_requests = lod_page_cache_.deferredRequestCount();
        status.admission_frozen = gpu_lod_frozen_frames_ >= kLodAdmissionFrozenFrames;
        return status;
    }

    std::optional<LodPageCache::Snapshot> VksplatViewportRenderer::ensureLodPageCacheSnapshot(
        const lfs::core::SplatData& splat_data) {
        const std::size_t logical_chunks =
            splat_data.lod_tree ? splat_data.lod_tree->chunk_count() : 0;
        if (logical_chunks == 0) {
            return std::nullopt;
        }

        const bool same_model =
            lod_page_cache_model_ == &splat_data &&
            lod_page_cache_.configured() &&
            lod_page_cache_.snapshot().logical_chunks == logical_chunks;
        const bool sizing_dirty = lod_pool_sizing_dirty_;
        // The VRAM-derived size is computed once per model attach and then
        // sticks: free VRAM keeps moving as the pool's own buffers allocate,
        // and reconfiguring resets the whole cache. The pool budget setting or
        // VRAM fraction changing re-arms the computation.
        std::size_t physical_pages;
        if (same_model && !sizing_dirty) {
            physical_pages = lod_page_cache_.snapshot().physical_pages;
        } else {
            physical_pages = requestedLodPhysicalPages(
                logical_chunks,
                splat_data,
                lod_page_pool_splats_,
                lod_pool_vram_fraction_,
                lod_page_inputs_.model == &splat_data ? lod_page_inputs_.physical_pages : 0);
            lod_pool_sizing_dirty_ = false;
        }
        const bool needs_configure = detail::lodPageCacheNeedsReconfigure(
            same_model, sizing_dirty, lod_page_cache_.snapshot().physical_pages, physical_pages);
        if (needs_configure) {
            lod_page_cache_model_ = &splat_data;
            const bool disk_backed =
                splat_data.lod_tree && splat_data.lod_tree->rad_source.valid() &&
                splat_data.lod_tree->meta_view.valid();
            lod_page_cache_.configure(logical_chunks, physical_pages, 1,
                                      lodPageDeviceBytes(splat_data), disk_backed);
            LOG_INFO("LOD page cache configured: logical_chunks={} physical_pages={} partial={} rad_source={}",
                     logical_chunks,
                     physical_pages,
                     physical_pages < logical_chunks ? 1 : 0,
                     splat_data.lod_tree && splat_data.lod_tree->rad_source.valid() ? 1 : 0);
        }
        // RAD-file streaming needs the sidecar-backed meta view (the upload
        // engine and page sink are gated on it). In-core trees without it
        // keep the resident-tensor upload path; routing them to the decode
        // scheduler would strand every request on a never-installed sink.
        const bool rad_streamable =
            splat_data.lod_tree && splat_data.lod_tree->rad_source.valid() &&
            splat_data.lod_tree->meta_view.valid();
        lod_page_cache_.setRadSource(rad_streamable ? &splat_data.lod_tree->rad_source : nullptr,
                                     splat_data.get_max_sh_degree(),
                                     splat_data.lod_tree ? splat_data.lod_tree->lod_opacity_encoded : false);
        const bool rad_page_inputs =
            splat_data.lod_tree &&
            splat_data.lod_tree->rad_source.valid();
        if (lod_page_cache_.fullyResident() &&
            !rad_page_inputs &&
            lod_page_inputs_.buffer.buffer != VK_NULL_HANDLE &&
            context_ != nullptr) {
            discardLodEngineResults(lod_upload_engine_.configure({}, nullptr),
                                    "LOD page input storage retired before upload completed");
            lod_engine_layout_ = {};
            lod_sink_model_ = nullptr;
            context_->destroyExternalBuffer(lod_page_inputs_.buffer);
            lod_page_inputs_ = {};
        }
        return lod_page_cache_.snapshot();
    }

    void VksplatViewportRenderer::configureLodUploadEngine(const lfs::core::SplatData& splat_data) {
        if (exportableDevicePtr(lod_page_inputs_.block) == nullptr ||
            lod_page_inputs_.splat_capacity == 0 ||
            lod_page_inputs_.model != &splat_data) {
            return;
        }
        const auto* tree = splat_data.lod_tree.get();
        if (tree == nullptr || !tree->rad_source.valid() || !tree->meta_view.valid()) {
            return;
        }
        const std::uint32_t dst_rest = std::min<std::uint32_t>(
            static_cast<std::uint32_t>(splat_data.max_sh_coeffs_rest()),
            lfs::core::sh_rest_coefficients_for_degree(lod_page_inputs_.input_sh_degree));
        const LodUploadEngine::DeviceLayout layout{
            .device_base = exportableDevicePtr(lod_page_inputs_.block),
            .region_offset = lod_page_inputs_.region_offset,
            .splat_capacity = lod_page_inputs_.splat_capacity,
            .dst_rest = dst_rest,
            .dst_slots = lfs::core::sh_float4_slots_for_rest(dst_rest),
            .meta_base = exportableDevicePtr(lod_tree_meta_.block),
            .meta_bounds_offset = lod_tree_meta_.bounds_offset,
            .meta_links_offset = lod_tree_meta_.links_offset,
            .meta_capacity_nodes = lod_tree_meta_.capacity_nodes,
        };
        if (layout == lod_engine_layout_ && lod_sink_model_ == &splat_data) {
            return;
        }
        const lfs::rendering::CudaTimelineSemaphore* const timeline =
            lod_engine_timeline_.cuda_semaphore.valid() ? &lod_engine_timeline_.cuda_semaphore
                                                        : nullptr;
        discardLodEngineResults(lod_upload_engine_.configure(layout, timeline),
                                "LOD pool layout changed before upload completed");
        lod_engine_layout_ = layout;
        lod_sink_model_ = &splat_data;

        // Decode-worker sink: read bytes were handed over by the scheduler.
        // Inflate the chunk's still-quantized planes plus its sidecar
        // metadata into a pinned staging slot; the engine copies the slot to
        // device scratch and the dequant kernel expands payload, swizzled SH,
        // and tree metadata directly into the pool regions.
        const auto* view = &tree->meta_view;
        const int max_sh = splat_data.get_max_sh_degree();
        const bool lod_opacity = tree->lod_opacity_encoded;
        lod_page_cache_.setPageSink(
            [this, view, max_sh, lod_opacity](
                const std::uint32_t chunk,
                const std::uint32_t page,
                const std::uint64_t generation,
                const std::span<const std::uint8_t> chunk_bytes) -> std::string {
                auto* const slot = lod_upload_engine_.acquireStagingSlot();
                if (slot == nullptr) {
                    return "LOD upload engine unavailable";
                }
                const auto staging = lod_upload_engine_.stagingLayout();
                auto desc = lfs::io::decode_rad_chunk_packed(
                    chunk_bytes,
                    max_sh,
                    lod_opacity,
                    LodPageCache::kChunkSplats,
                    *view,
                    chunk,
                    std::span<std::uint8_t>(slot->data, staging.total_bytes));
                if (!desc) {
                    lod_upload_engine_.releaseSlot(slot);
                    return std::move(desc.error());
                }
                lod_upload_engine_.submitPackedPage(slot, *desc, page, generation);
                return {};
            });
    }

    void VksplatViewportRenderer::stopLodStreaming(const std::string_view reason) {
        // Decode workers own the page sink and can acquire a staging slot at any time. Join them
        // before draining/unconfiguring the upload engine; draining first leaves a window where a
        // worker submits a new kernel after the drain and into storage the caller is about to free.
        lod_page_cache_.reset();
        lod_page_cache_model_ = nullptr;
        discardLodEngineResults(lod_upload_engine_.configure({}, nullptr), reason);
        lod_engine_layout_ = {};
        lod_sink_model_ = nullptr;
    }

    void VksplatViewportRenderer::discardLodEngineResults(
        std::vector<LodPageCache::PendingUpload>&& results,
        const std::string_view reason) {
        if (results.empty()) {
            return;
        }
        // Marking them failed releases the page reservations without
        // publishing; the chunks simply get re-requested against the new
        // pool storage.
        for (auto& upload : results) {
            if (upload.error.empty()) {
                upload.error = std::string(reason);
            }
        }
        lod_page_cache_.completeUploads(results);
    }

    void VksplatViewportRenderer::logLodUploadProgress(const std::size_t published_pages) {
        ++lod_upload_log_batches_;
        const auto& snapshot = lod_page_cache_.snapshot();
        const bool converged =
            snapshot.resident_chunks == snapshot.logical_chunks ||
            (snapshot.physical_pages > 0 && snapshot.resident_chunks >= snapshot.physical_pages);
        const bool milestone = converged && !lod_upload_log_converged_;
        lod_upload_log_converged_ = converged;
        if (lod_upload_log_batches_ % 32 == 1 || milestone) {
            LOG_PERF("vksplat.lod_page_upload pages={} resident_chunks={} logical_chunks={} physical_pages={} generation={}",
                     published_pages,
                     snapshot.resident_chunks,
                     snapshot.logical_chunks,
                     snapshot.physical_pages,
                     snapshot.generation);
        }
    }

    std::expected<void, std::string> VksplatViewportRenderer::ensureGpuLodTreeStorage(
        const lfs::core::SplatData& splat_data) {
        if (!splat_data.lod_tree || !splat_data.lod_tree->has_tree()) {
            releaseGpuLodTreeStorage();
            return {};
        }

        auto page_snapshot = ensureLodPageCacheSnapshot(splat_data);
        if (!page_snapshot) {
            releaseGpuLodTreeStorage();
            return {};
        }

        const auto& tree = *splat_data.lod_tree;
        const std::size_t node_count = tree.total_nodes();
        const bool tree_view_backed = tree.meta_view.valid();
        if (node_count == 0 ||
            (!tree_view_backed &&
             (tree.child_start.size() < node_count ||
              tree.child_count.size() < node_count))) {
            releaseGpuLodTreeStorage();
            return {};
        }
        if (node_count > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            releaseGpuLodTreeStorage();
            return std::unexpected("VkSplat GPU LOD tree storage only supports up to 2^32-1 nodes");
        }
        constexpr std::size_t kLodChunkSplats = lfs::core::SplatLodTree::kChunkSplats;
        if (page_snapshot->physical_pages >
            std::numeric_limits<std::size_t>::max() / kLodChunkSplats) {
            releaseGpuLodTreeStorage();
            return std::unexpected("VkSplat GPU LOD tree storage physical page capacity would overflow");
        }
        const std::size_t physical_node_capacity =
            page_snapshot->physical_pages * kLodChunkSplats;
        if (physical_node_capacity > std::numeric_limits<std::size_t>::max() / 4u) {
            releaseGpuLodTreeStorage();
            return std::unexpected("VkSplat GPU LOD tree storage node bounds would overflow");
        }
        if (physical_node_capacity > std::numeric_limits<std::size_t>::max() / 4u) {
            releaseGpuLodTreeStorage();
            return std::unexpected("VkSplat GPU LOD tree storage node links would overflow");
        }

        gpu_lod_tree_.node_bounds.deviceBuffer.label = "lod_gpu_node_bounds";
        gpu_lod_tree_.node_links.deviceBuffer.label = "lod_gpu_node_links";
        gpu_lod_tree_.page_to_chunk.deviceBuffer.label = "lod_gpu_page_to_chunk";
        gpu_lod_tree_.chunk_to_page.deviceBuffer.label = "lod_gpu_chunk_to_page";

        const std::uint64_t tree_signature = lodTreeSignature(tree);
        const bool tree_changed =
            !gpu_lod_tree_.valid ||
            gpu_lod_tree_.model != &splat_data ||
            gpu_lod_tree_.node_count != node_count ||
            gpu_lod_tree_.physical_node_capacity != physical_node_capacity ||
            gpu_lod_tree_.tree_signature != tree_signature;

        const bool page_maps_changed =
            !gpu_lod_tree_.valid ||
            gpu_lod_tree_.model != &splat_data ||
            gpu_lod_tree_.logical_chunks != page_snapshot->logical_chunks ||
            gpu_lod_tree_.physical_pages != page_snapshot->physical_pages ||
            gpu_lod_tree_.page_map_generation != page_snapshot->generation;

        std::vector<std::uint32_t> changed_physical_pages;
        std::vector<std::uint32_t> rebuilt_parent_indices;
        std::vector<std::uint32_t> page_to_chunk_upload;
        std::vector<std::uint32_t> chunk_to_page_upload;
        std::vector<std::uint32_t> page_age_upload;

        if (tree_changed || page_maps_changed) {
            const bool has_cached_centers =
                tree_view_backed || tree.centers.size() >= node_count;
            const bool has_cached_sizes =
                tree_view_backed || tree.sizes.size() >= node_count;
            const bool out_of_core_nodes = node_count > static_cast<std::size_t>(splat_data.size());
            if (!has_cached_centers && out_of_core_nodes) {
                releaseGpuLodTreeStorage();
                return std::unexpected(
                    "VkSplat GPU LOD tree storage requires RAD node centers for out-of-core models");
            }
            if (!has_cached_sizes && out_of_core_nodes) {
                releaseGpuLodTreeStorage();
                return std::unexpected(
                    "VkSplat GPU LOD tree storage requires RAD node sizes for out-of-core models");
            }

            // Sidecar-backed trees carry parent links in their links plane;
            // the full-tree parent vector (4 B/node) is only for in-RAM trees.
            if (!tree_view_backed &&
                (tree_changed ||
                 gpu_lod_tree_.parent_indices.size() != node_count)) {
                rebuilt_parent_indices.assign(node_count, lfs::core::SplatLodTree::kInvalidPage);
                for (std::size_t parent = 0; parent < node_count; ++parent) {
                    const std::uint32_t child_start = tree.child_start[parent];
                    const std::uint32_t child_count = tree.child_count[parent];
                    for (std::uint32_t c = 0; c < child_count; ++c) {
                        const std::uint32_t child = child_start + c;
                        if (child < node_count) {
                            rebuilt_parent_indices[child] = static_cast<std::uint32_t>(parent);
                        }
                    }
                }
            }

            const std::size_t physical_page_count =
                std::min(page_snapshot->physical_pages, page_snapshot->page_to_chunk.size());
            if (tree_changed) {
                // Resident pages upload per page below; the rest of the pool
                // gets a GPU-side sentinel fill instead of streaming gigabytes
                // of host-built invalid entries through the command buffer.
                for (std::size_t page = 0; page < physical_page_count; ++page) {
                    if (page_snapshot->page_to_chunk[page] != lfs::core::SplatLodTree::kInvalidPage) {
                        changed_physical_pages.push_back(static_cast<std::uint32_t>(page));
                    }
                }
            } else if (page_maps_changed) {
                for (std::size_t page = 0; page < physical_page_count; ++page) {
                    const std::uint32_t previous =
                        page < gpu_lod_tree_.page_to_chunk_cpu.size()
                            ? gpu_lod_tree_.page_to_chunk_cpu[page]
                            : lfs::core::SplatLodTree::kInvalidPage;
                    if (previous != page_snapshot->page_to_chunk[page]) {
                        changed_physical_pages.push_back(static_cast<std::uint32_t>(page));
                    }
                }
            }
        }

        if (page_maps_changed) {
            page_to_chunk_upload = page_snapshot->page_to_chunk;
            chunk_to_page_upload = page_snapshot->chunk_to_page;
            page_age_upload = page_snapshot->page_resident_frame;
        }

        const auto resize_buffer = [&](auto& buffer, const std::size_t element_count) {
            if (element_count == 0) {
                return;
            }
            renderer_.resizeDeviceBuffer(buffer, element_count, true);
        };

        try {
            if (lod_tree_meta_.capacity_nodes != physical_node_capacity) {
                if (context_ == nullptr) {
                    return std::unexpected("VkSplat GPU LOD tree storage requires a Vulkan context");
                }
                // In-flight engine kernels may target the old metadata
                // buffer. Stop the producers, then unconfigure the engine so
                // its layout cannot dangle on the freed buffer (see
                // ensureLodPageInputStorage).
                lod_page_cache_.reset();
                lod_page_cache_model_ = nullptr;
                discardLodEngineResults(lod_upload_engine_.configure({}, nullptr),
                                        "LOD tree metadata storage reallocated before upload completed");
                lod_engine_layout_ = {};
                lod_sink_model_ = nullptr;
                std::array<std::size_t, 2> meta_bytes{
                    physical_node_capacity * lodq::kMetaBoundsBytes,
                    physical_node_capacity * lodq::kMetaLinksBytes};
                std::array<std::size_t, 2> meta_offsets{};
                const std::size_t meta_total =
                    layoutRegions(meta_bytes, meta_offsets, kRegionAlignment);
                if (auto ok = ensureCudaInteropBuffer(*context_,
                                                      lod_tree_meta_.block,
                                                      lod_tree_meta_.buffer,
                                                      meta_total,
                                                      "vulkan.vksplat.lod_tree_meta",
                                                      std::format("nodes{}", physical_node_capacity),
                                                      "LOD tree metadata");
                    !ok) {
                    return std::unexpected(ok.error());
                }
                lod_tree_meta_.bounds_offset = meta_offsets[0];
                lod_tree_meta_.links_offset = meta_offsets[1];
                lod_tree_meta_.capacity_nodes = physical_node_capacity;
                gpu_lod_tree_.node_bounds.deviceBuffer =
                    makeRegionView(lod_tree_meta_.buffer, meta_offsets[0], meta_bytes[0]);
                gpu_lod_tree_.node_links.deviceBuffer =
                    makeRegionView(lod_tree_meta_.buffer, meta_offsets[1], meta_bytes[1]);
                gpu_lod_tree_.node_bounds.deviceBuffer.label = "lod_gpu_node_bounds";
                gpu_lod_tree_.node_links.deviceBuffer.label = "lod_gpu_node_links";
            }
            resize_buffer(gpu_lod_tree_.page_frames,
                          (physical_node_capacity / kLodChunkSplats) *
                              (lodq::kPageFrameBytes / sizeof(float)));
            resize_buffer(gpu_lod_tree_.page_to_chunk, page_to_chunk_upload.size());
            resize_buffer(gpu_lod_tree_.chunk_to_page, chunk_to_page_upload.size());
            resize_buffer(gpu_lod_tree_.page_age, page_age_upload.size());

            if (tree_changed ||
                !changed_physical_pages.empty() ||
                !page_to_chunk_upload.empty() ||
                !chunk_to_page_upload.empty()) {
                auto batch = DeviceGuard(&renderer_);
                if (tree_changed) {
                    recordFillBuffer(renderer_.activeCommandBuffer(),
                                     gpu_lod_tree_.node_links.deviceBuffer,
                                     lfs::core::SplatLodTree::kInvalidPage);
                }
                // Engine-streamed pages carry their metadata in the page
                // upload itself; for view-backed trees only sync-published
                // (pinned root) pages need render-thread expansion here.
                std::vector<std::uint32_t> meta_pages;
                if (!tree_view_backed) {
                    meta_pages = changed_physical_pages;
                } else {
                    for (const std::uint32_t page : changed_physical_pages) {
                        if (std::find(lod_sync_meta_pages_.begin(),
                                      lod_sync_meta_pages_.end(),
                                      page) != lod_sync_meta_pages_.end()) {
                            meta_pages.push_back(page);
                        }
                    }
                }
                if (!meta_pages.empty()) {
                    std::vector<std::uint32_t> page_bounds(kLodChunkSplats * 2u, 0u);
                    std::vector<std::uint32_t> page_links(kLodChunkSplats * 3u,
                                                          lfs::core::SplatLodTree::kInvalidPage);
                    std::array<float, 8> page_frame{};
                    const std::vector<std::uint32_t>* parent_indices =
                        rebuilt_parent_indices.empty() ? &gpu_lod_tree_.parent_indices : &rebuilt_parent_indices;
                    const bool has_cached_centers =
                        tree_view_backed || tree.centers.size() >= node_count;
                    const bool has_cached_sizes =
                        tree_view_backed || tree.sizes.size() >= node_count;
                    const float* means_ptr = nullptr;
                    const float* scales_ptr = nullptr;
                    lfs::core::Tensor means_cpu;
                    lfs::core::Tensor scaling_cpu;
                    if (!has_cached_centers) {
                        means_cpu = splat_data.means().cpu();
                        means_ptr = means_cpu.ptr<float>();
                    }
                    if (!has_cached_sizes) {
                        scaling_cpu = splat_data.scaling_raw().cpu();
                        scales_ptr = scaling_cpu.ptr<float>();
                    }
                    const auto node_center = [&](const std::size_t logical_node_index) {
                        if (has_cached_centers) {
                            return tree.centers[logical_node_index];
                        }
                        return glm::vec3(means_ptr[logical_node_index * 3u + 0u],
                                         means_ptr[logical_node_index * 3u + 1u],
                                         means_ptr[logical_node_index * 3u + 2u]);
                    };
                    const auto node_size = [&](const std::size_t logical_node_index) {
                        float size = 0.0f;
                        if (has_cached_sizes) {
                            size = tree.sizes[logical_node_index];
                        } else {
                            const float sx = std::exp(scales_ptr[logical_node_index * 3u + 0u]);
                            const float sy = std::exp(scales_ptr[logical_node_index * 3u + 1u]);
                            const float sz = std::exp(scales_ptr[logical_node_index * 3u + 2u]);
                            size = 2.0f * std::max({sx, sy, sz});
                        }
                        return std::max(size, 1.0e-8f);
                    };
                    // Quantize a chunk against its own frame, mirroring the
                    // sidecar builder; pass A derives the frame, pass B emits
                    // RadMetaBoundsQ / RadMetaLinksQ records.
                    const auto quantize_chunk = [&](const std::size_t logical_start,
                                                    const std::size_t node_run) {
                        glm::vec3 lo(std::numeric_limits<float>::max());
                        glm::vec3 hi(std::numeric_limits<float>::lowest());
                        float log_lo = std::numeric_limits<float>::max();
                        float log_hi = std::numeric_limits<float>::lowest();
                        for (std::size_t offset = 0; offset < node_run; ++offset) {
                            const glm::vec3 c = node_center(logical_start + offset);
                            lo = glm::min(lo, c);
                            hi = glm::max(hi, c);
                            const float ls = std::log(node_size(logical_start + offset));
                            log_lo = std::min(log_lo, ls);
                            log_hi = std::max(log_hi, ls);
                        }
                        const glm::vec3 extent = glm::max(hi - lo, glm::vec3(0.0f));
                        const float log_range = std::max(log_hi - log_lo, 0.0f);
                        page_frame = {lo.x, lo.y, lo.z, log_lo,
                                      extent.x, extent.y, extent.z, log_range};
                        const auto quant = [](const float v, const float base, const float range) {
                            if (range <= 0.0f) {
                                return std::uint32_t{0};
                            }
                            const float t = std::clamp((v - base) / range, 0.0f, 1.0f);
                            return static_cast<std::uint32_t>(std::lround(t * 65535.0f));
                        };
                        for (std::size_t offset = 0; offset < node_run; ++offset) {
                            const std::size_t node = logical_start + offset;
                            const glm::vec3 c = node_center(node);
                            const std::uint32_t qx = quant(c.x, lo.x, extent.x);
                            const std::uint32_t qy = quant(c.y, lo.y, extent.y);
                            const std::uint32_t qz = quant(c.z, lo.z, extent.z);
                            const std::uint32_t qsize =
                                quant(std::log(node_size(node)), log_lo, log_range);
                            page_bounds[offset * 2u + 0u] = qx | (qy << 16u);
                            page_bounds[offset * 2u + 1u] = qz | (qsize << 16u);

                            const std::uint32_t child_count = tree.child_count[node];
                            const std::uint32_t level =
                                node < tree.lod_level.size()
                                    ? static_cast<std::uint32_t>(tree.lod_level[node])
                                    : 0u;
                            std::uint32_t flags = 0u;
                            if (child_count == 0u) {
                                flags |= 1u;
                            }
                            if (node == 0u) {
                                flags |= 2u;
                            }
                            if (tree.lod_opacity_encoded) {
                                flags |= 4u;
                            }
                            page_links[offset * 3u + 0u] = tree.child_start[node];
                            page_links[offset * 3u + 1u] =
                                (child_count & 0xffffu) |
                                ((level & 0xffu) << 16u) |
                                ((flags & 0xffu) << 24u);
                            page_links[offset * 3u + 2u] = (*parent_indices)[node];
                        }
                    };

                    for (const std::uint32_t page : meta_pages) {
                        std::fill(page_bounds.begin(), page_bounds.end(), 0u);
                        std::fill(page_links.begin(), page_links.end(), lfs::core::SplatLodTree::kInvalidPage);
                        page_frame = {};
                        if (page < page_snapshot->page_to_chunk.size()) {
                            const std::uint32_t chunk = page_snapshot->page_to_chunk[page];
                            if (chunk != lfs::core::SplatLodTree::kInvalidPage &&
                                static_cast<std::size_t>(chunk) < page_snapshot->logical_chunks &&
                                static_cast<std::size_t>(chunk) <=
                                    std::numeric_limits<std::size_t>::max() / kLodChunkSplats) {
                                const std::size_t logical_start =
                                    static_cast<std::size_t>(chunk) * kLodChunkSplats;
                                if (logical_start < node_count) {
                                    const std::size_t node_run =
                                        std::min(kLodChunkSplats, node_count - logical_start);
                                    if (tree_view_backed) {
                                        std::memcpy(page_bounds.data(),
                                                    tree.meta_view.bounds + logical_start,
                                                    node_run * lodq::kMetaBoundsBytes);
                                        std::memcpy(page_links.data(),
                                                    tree.meta_view.links + logical_start,
                                                    node_run * lodq::kMetaLinksBytes);
                                        const auto& record = tree.meta_view.chunks[chunk];
                                        page_frame = {record.bbox_min[0], record.bbox_min[1],
                                                      record.bbox_min[2], record.log_size_min,
                                                      record.bbox_extent[0], record.bbox_extent[1],
                                                      record.bbox_extent[2], record.log_size_range};
                                    } else {
                                        quantize_chunk(logical_start, node_run);
                                    }
                                }
                            }
                        }
                        recordUpdateBufferChunks(renderer_.activeCommandBuffer(),
                                                 gpu_lod_tree_.node_bounds.deviceBuffer,
                                                 page_bounds.data(),
                                                 page_bounds.size() * sizeof(std::uint32_t),
                                                 static_cast<std::size_t>(page) * kLodChunkSplats * lodq::kMetaBoundsBytes);
                        recordUpdateBufferChunks(renderer_.activeCommandBuffer(),
                                                 gpu_lod_tree_.node_links.deviceBuffer,
                                                 page_links.data(),
                                                 page_links.size() * sizeof(std::uint32_t),
                                                 static_cast<std::size_t>(page) * kLodChunkSplats * lodq::kMetaLinksBytes);
                        // The selector binds the pool's frame region when the
                        // quant pool is wired and the tree-storage buffer
                        // otherwise; keep both current for sync pages.
                        const std::size_t frame_offset =
                            static_cast<std::size_t>(page) * lodq::kPageFrameBytes +
                            lodq::kPageFrameBoundsOffset;
                        if (gpu_lod_tree_.page_frames.deviceBuffer.buffer != VK_NULL_HANDLE) {
                            recordUpdateBufferChunks(renderer_.activeCommandBuffer(),
                                                     gpu_lod_tree_.page_frames.deviceBuffer,
                                                     page_frame.data(),
                                                     page_frame.size() * sizeof(float),
                                                     frame_offset);
                        }
                        if (buffers_.page_frames.deviceBuffer.buffer != VK_NULL_HANDLE) {
                            recordUpdateBufferChunks(renderer_.activeCommandBuffer(),
                                                     buffers_.page_frames.deviceBuffer,
                                                     page_frame.data(),
                                                     page_frame.size() * sizeof(float),
                                                     frame_offset);
                        }
                    }
                }
                if (!page_to_chunk_upload.empty()) {
                    recordUpdateBufferChunks(renderer_.activeCommandBuffer(),
                                             gpu_lod_tree_.page_to_chunk.deviceBuffer,
                                             page_to_chunk_upload.data(),
                                             page_to_chunk_upload.size() * sizeof(std::uint32_t));
                }
                if (!chunk_to_page_upload.empty()) {
                    recordUpdateBufferChunks(renderer_.activeCommandBuffer(),
                                             gpu_lod_tree_.chunk_to_page.deviceBuffer,
                                             chunk_to_page_upload.data(),
                                             chunk_to_page_upload.size() * sizeof(std::uint32_t));
                }
                if (!page_age_upload.empty()) {
                    recordUpdateBufferChunks(renderer_.activeCommandBuffer(),
                                             gpu_lod_tree_.page_age.deviceBuffer,
                                             page_age_upload.data(),
                                             page_age_upload.size() * sizeof(std::uint32_t));
                }
            }
        } catch (const std::exception& e) {
            if (context_)
                context_->noteFailure(e);
            releaseGpuLodTreeStorage();
            return std::unexpected(std::format("VkSplat GPU LOD tree storage upload failed: {}", e.what()));
        }

        gpu_lod_tree_.model = &splat_data;
        gpu_lod_tree_.node_count = node_count;
        gpu_lod_tree_.physical_node_capacity = physical_node_capacity;
        gpu_lod_tree_.logical_chunks = page_snapshot->logical_chunks;
        gpu_lod_tree_.physical_pages = page_snapshot->physical_pages;
        gpu_lod_tree_.tree_signature = tree_signature;
        gpu_lod_tree_.page_map_generation = page_snapshot->generation;
        if (!rebuilt_parent_indices.empty()) {
            gpu_lod_tree_.parent_indices = std::move(rebuilt_parent_indices);
        }
        gpu_lod_tree_.page_to_chunk_cpu = page_snapshot->page_to_chunk;
        gpu_lod_tree_.valid = true;

        if (tree_changed) {
            LOG_PERF(
                "VkSplat GPU LOD tree storage uploaded: logical_nodes={} physical_nodes={} changed_pages={} logical_chunks={} physical_pages={} page_generation={} tree_bytes={} page_map_bytes={}",
                gpu_lod_tree_.node_count,
                gpu_lod_tree_.physical_node_capacity,
                changed_physical_pages.size(),
                gpu_lod_tree_.logical_chunks,
                gpu_lod_tree_.physical_pages,
                gpu_lod_tree_.page_map_generation,
                gpu_lod_tree_.node_bounds.deviceBuffer.size + gpu_lod_tree_.node_links.deviceBuffer.size,
                gpu_lod_tree_.page_to_chunk.deviceBuffer.size + gpu_lod_tree_.chunk_to_page.deviceBuffer.size);
        }

        return {};
    }

    std::expected<void, std::string> VksplatViewportRenderer::ensureLodPageInputStorage(
        VulkanContext& context,
        const lfs::core::SplatData& splat_data,
        const int upload_sh_degree) {
        const auto snapshot = ensureLodPageCacheSnapshot(splat_data);
        if (!snapshot || !lod_page_cache_.configured()) {
            return {};
        }
        if (splat_data.has_deleted_mask()) {
            return std::unexpected(
                "VkSplat LOD page input storage does not support deleted-mask opacity baking");
        }
        if (!context.externalMemoryInteropEnabled()) {
            return std::unexpected(
                "VkSplat LOD page input storage requires CUDA/Vulkan external-memory interop");
        }
        if (snapshot->physical_pages == 0) {
            return std::unexpected("VkSplat LOD page input storage requested zero physical pages");
        }
        if (snapshot->physical_pages >
            std::numeric_limits<std::size_t>::max() / LodPageCache::kChunkSplats) {
            return std::unexpected("VkSplat LOD page input storage capacity overflow");
        }

        const std::size_t splat_capacity = snapshot->physical_pages * LodPageCache::kChunkSplats;
        const int effective_upload_sh_degree =
            upload_sh_degree < 0
                ? splat_data.get_max_sh_degree()
                : std::clamp(upload_sh_degree, 0, splat_data.get_max_sh_degree());
        const std::uint32_t source_rest = static_cast<std::uint32_t>(splat_data.max_sh_coeffs_rest());
        const std::uint32_t layout_rest = std::min<std::uint32_t>(
            source_rest,
            lfs::core::sh_rest_coefficients_for_degree(effective_upload_sh_degree));

        // Canonical quantized regions (lod_pool_quant.hpp): xyz stays f32 for
        // the quant-unaware cull/selection shaders; the swizzled SH region
        // shrinks 4x (s8 per component); per-page dequant frames ride last.
        std::array<std::size_t, kInputRegionCount> region_bytes{};
        region_bytes[InputXyzWs] = splat_capacity * lodq::kXyzBytes;
        region_bytes[InputSh0] = splat_capacity * lodq::kSh0Bytes;
        region_bytes[InputShN] =
            layout_rest == 0u
                ? 4u * sizeof(float)
                : lfs::core::sh_swizzled_byte_count(splat_capacity, layout_rest) / 4u;
        region_bytes[InputRotations] = splat_capacity * lodq::kRotationBytes;
        region_bytes[InputScalingRaw] = splat_capacity * lodq::kScalingBytes;
        region_bytes[InputOpacityRaw] = splat_capacity * lodq::kOpacityBytes;
        region_bytes[InputPageFrames] = snapshot->physical_pages * lodq::kPageFrameBytes;

        std::array<std::size_t, kInputRegionCount> region_offset{};
        const std::size_t total_bytes = layoutRegions(region_bytes, region_offset, kRegionAlignment);
        const bool storage_config_changed =
            lod_page_inputs_.model != &splat_data ||
            lod_page_inputs_.physical_pages != snapshot->physical_pages ||
            lod_page_inputs_.splat_capacity != splat_capacity ||
            lod_page_inputs_.input_sh_degree != effective_upload_sh_degree ||
            lod_page_inputs_.region_bytes != region_bytes ||
            lod_page_inputs_.region_offset != region_offset;
        const VkBuffer previous_buffer = lod_page_inputs_.buffer.buffer;
        const VkDeviceSize previous_size = lod_page_inputs_.buffer.size;

        // In-flight engine work targets the old pool memory. Stop the
        // producers first: resetting the cache joins the decode workers, so
        // no sink call can submit after the drain. Then UNCONFIGURE the
        // engine, not just drain it — its layout_ would otherwise dangle on
        // the freed buffer until configureLodUploadEngine runs, and any
        // error-out in between leaves next frame's bootstrap submits
        // launching kernels on freed memory (cudaErrorIllegalAddress, dead
        // context).
        if (storage_config_changed && previous_buffer != VK_NULL_HANDLE) {
            lod_page_cache_.reset();
            lod_page_cache_model_ = nullptr;
            discardLodEngineResults(lod_upload_engine_.configure({}, nullptr),
                                    "LOD pool storage reconfigured before upload completed");
            lod_engine_layout_ = {};
            lod_sink_model_ = nullptr;
        }

        if (auto ok = ensureCudaInteropBuffer(context,
                                              lod_page_inputs_.block,
                                              lod_page_inputs_.buffer,
                                              total_bytes,
                                              "vulkan.vksplat.lod_page_inputs",
                                              std::format("pages{}.sh{}",
                                                          snapshot->physical_pages,
                                                          effective_upload_sh_degree),
                                              "LOD page input");
            !ok) {
            return std::unexpected(ok.error());
        }
        if (exportableDevicePtr(lod_page_inputs_.block) == nullptr) {
            return std::unexpected("VkSplat LOD page input storage is not mapped");
        }

        const bool storage_recreated =
            previous_buffer != lod_page_inputs_.buffer.buffer ||
            previous_size != lod_page_inputs_.buffer.size;
        lod_page_inputs_.region_offset = region_offset;
        lod_page_inputs_.region_bytes = region_bytes;
        lod_page_inputs_.model = &splat_data;
        lod_page_inputs_.physical_pages = snapshot->physical_pages;
        lod_page_inputs_.splat_capacity = splat_capacity;
        lod_page_inputs_.input_sh_degree = effective_upload_sh_degree;

        const auto view = [&](const std::size_t region) {
            return makeRegionView(lod_page_inputs_.buffer,
                                  lod_page_inputs_.region_offset[region],
                                  lod_page_inputs_.region_bytes[region]);
        };
        buffers_.xyz_ws.deviceBuffer = view(InputXyzWs);
        buffers_.sh0.deviceBuffer = view(InputSh0);
        buffers_.shN.deviceBuffer = view(InputShN);
        buffers_.rotations.deviceBuffer = view(InputRotations);
        buffers_.scaling_raw.deviceBuffer = view(InputScalingRaw);
        buffers_.opacity_raw.deviceBuffer = view(InputOpacityRaw);
        buffers_.deleted_mask.deviceBuffer = {};
        buffers_.page_frames.deviceBuffer = view(InputPageFrames);
        buffers_.quant_pool = true;
        buffers_.shN_f16 = false;
        buffers_.shN_q16 = false;
        buffers_.shN_n_cells = 0;
        buffers_.shN_address = 0;
        buffers_.shN_committed_bytes = 0;
        buffers_.shN_bounds.deviceBuffer = {};
        buffers_.pool_page_splats = static_cast<std::uint32_t>(LodPageCache::kChunkSplats);
        buffers_.scales_opacs.deviceBuffer = {};
        buffers_.sh_coeffs.deviceBuffer = {};
        releaseInputHostStorage(buffers_);
        buffers_.num_splats = splat_capacity;
        if (storage_config_changed || storage_recreated) {
            buffers_.num_indices = 0;
            buffers_.is_unsorted_1 = true;
        }
        current_input_sh_degree_ = effective_upload_sh_degree;

        if ((storage_config_changed || storage_recreated) &&
            previous_buffer != VK_NULL_HANDLE) {
            // Resident pages reference the old buffer layout; reset and
            // restream instead of re-uploading (the engine refills the pool
            // in seconds and the pinned roots republish on reconfigure).
            lod_page_cache_.reset();
            lod_page_cache_model_ = nullptr;
            if (!ensureLodPageCacheSnapshot(splat_data)) {
                return std::unexpected("VkSplat LOD page cache reconfigure failed");
            }
        }

        return {};
    }

    std::expected<void, std::string> VksplatViewportRenderer::uploadLodPageInputs(
        const lfs::core::SplatData& splat_data,
        const std::span<const LodPageCache::PendingUpload> uploads,
        const std::size_t ring_slot) {
        if (uploads.empty()) {
            return {};
        }
        if (ring_slot >= upload_timelines_.size()) {
            return std::unexpected("VkSplat LOD page upload received an invalid ring slot");
        }
        if (lod_page_inputs_.model != &splat_data ||
            exportableDevicePtr(lod_page_inputs_.block) == nullptr ||
            lod_page_inputs_.physical_pages == 0 ||
            lod_page_inputs_.splat_capacity == 0) {
            return std::unexpected("VkSplat LOD page upload requires initialized page input storage");
        }

        // lod_page_inputs_ is a single persistent buffer (not per-ring): order
        // this frame's page uploads after the last frame that read it, GPU-side
        // via the imported render-complete timeline.
        if (last_lod_page_borrow_value_ != 0 && render_complete_cuda_.valid()) {
            if (!render_complete_cuda_.cudaWait(last_lod_page_borrow_value_, render_stream_)) {
                return std::unexpected(std::format(
                    "VkSplat LOD page upload fence wait failed: {}",
                    render_complete_cuda_.lastError()));
            }
        }

        auto* const base = static_cast<std::uint8_t*>(exportableDevicePtr(lod_page_inputs_.block));
        const auto region_ptr = [&](const std::size_t region) -> std::uint8_t* {
            return base + lod_page_inputs_.region_offset[region];
        };
        LodPoolDeviceView pool_view{};
        pool_view.means = reinterpret_cast<float*>(region_ptr(InputXyzWs));
        pool_view.sh0 = reinterpret_cast<uint2*>(region_ptr(InputSh0));
        pool_view.shN = reinterpret_cast<std::uint32_t*>(region_ptr(InputShN));
        pool_view.rotation = reinterpret_cast<uint2*>(region_ptr(InputRotations));
        pool_view.scaling = reinterpret_cast<uint2*>(region_ptr(InputScalingRaw));
        pool_view.opacity = reinterpret_cast<std::uint16_t*>(region_ptr(InputOpacityRaw));
        pool_view.page_frames = reinterpret_cast<float4*>(region_ptr(InputPageFrames));

        // RAD page payloads stream through LodUploadEngine; the only
        // pending uploads left are pinned-root/in-core pages whose data
        // lives in the resident tensors (device-to-device below).
        auto raw_layout = vksplat::rawDeviceInputLayout(splat_data, lod_page_inputs_.input_sh_degree);
        if (!raw_layout) {
            return std::unexpected(raw_layout.error());
        }
        pool_view.dst_rest = raw_layout->shN_layout_rest;
        pool_view.dst_slots = lfs::core::sh_float4_slots_for_rest(raw_layout->shN_layout_rest);

        const Tensor& means = splat_data.means_raw();
        const Tensor& sh0 = splat_data.sh0_raw();
        const Tensor& shN = splat_data.shN_raw();
        const Tensor& rotations = splat_data.rotation_raw();
        const Tensor& scaling = splat_data.scaling_raw();
        const Tensor& opacity = splat_data.opacity_raw();
        if (auto ok = requireCudaFloat32ContiguousTensor(means, "means"); !ok) {
            return std::unexpected(ok.error());
        }
        if (auto ok = requireCudaFloat32ContiguousTensor(sh0, "sh0"); !ok) {
            return std::unexpected(ok.error());
        }
        if (!raw_layout->omits_shN) {
            if (!shN.is_valid() || shN.device() != Device::CUDA || !shN.is_contiguous() ||
                (shN.dtype() != DataType::Float32 && shN.dtype() != DataType::Float16)) {
                return std::unexpected("VkSplat LOD page upload expected contiguous CUDA SH rest storage");
            }
            if (raw_layout->shN_q16) {
                if (auto ok = requireCudaFloat32ContiguousTensor(splat_data.shN_value_bounds(), "shN bounds"); !ok) {
                    return std::unexpected(ok.error());
                }
            }
        }
        if (auto ok = requireCudaFloat32ContiguousTensor(rotations, "rotation"); !ok) {
            return std::unexpected(ok.error());
        }
        if (auto ok = requireCudaFloat32ContiguousTensor(scaling, "scaling"); !ok) {
            return std::unexpected(ok.error());
        }
        if (auto ok = requireCudaFloat32ContiguousTensor(opacity, "opacity"); !ok) {
            return std::unexpected(ok.error());
        }

        const cudaStream_t stream = render_stream_;
        if (auto ok = waitForSplatInputStreams(stream, splat_data); !ok) {
            return std::unexpected(ok.error());
        }

        const auto* const means_src = static_cast<const float*>(means.data_ptr());
        const auto* const sh0_src = static_cast<const float*>(sh0.data_ptr());
        const void* const shN_src = raw_layout->omits_shN ? nullptr : shN.data_ptr();
        const auto* const rotations_src = static_cast<const float*>(rotations.data_ptr());
        const auto* const scaling_src = static_cast<const float*>(scaling.data_ptr());
        const auto* const opacity_src = static_cast<const float*>(opacity.data_ptr());

        const std::size_t n = static_cast<std::size_t>(splat_data.size());
        bool queued_upload = false;
        std::size_t uploaded_splats = 0;
        std::vector<LodPageCache::PendingUpload> completed_uploads;
        completed_uploads.reserve(uploads.size());
        for (const auto& upload : uploads) {
            if (!upload.error.empty()) {
                return std::unexpected(upload.error);
            }
            if (upload.page == LodPageCache::kInvalidPage ||
                upload.chunk == LodPageCache::kInvalidPage ||
                upload.page >= lod_page_inputs_.physical_pages) {
                continue;
            }
            const std::size_t logical_start =
                static_cast<std::size_t>(upload.chunk) * LodPageCache::kChunkSplats;
            const std::size_t dst_start =
                static_cast<std::size_t>(upload.page) * LodPageCache::kChunkSplats;
            if (logical_start >= n || dst_start >= lod_page_inputs_.splat_capacity) {
                continue;
            }
            const std::size_t count = std::min({
                LodPageCache::kChunkSplats,
                n - logical_start,
                lod_page_inputs_.splat_capacity - dst_start,
            });
            if (count == 0) {
                continue;
            }

            const std::uint32_t src_rest =
                static_cast<std::uint32_t>(splat_data.max_sh_coeffs_rest());
            const LodPageTensorSources sources{
                .means = means_src + logical_start * 3u,
                .sh0 = sh0_src + logical_start * 3u,
                .shN = shN_src,
                .shN_bounds = raw_layout->shN_q16
                                  ? static_cast<const float2*>(splat_data.shN_value_bounds().data_ptr())
                                  : nullptr,
                .rotation = rotations_src + logical_start * 4u,
                .scaling = scaling_src + logical_start * 3u,
                .opacity = opacity_src + logical_start,
                .src_rest = src_rest,
                .src_splat_offset = static_cast<std::uint32_t>(logical_start),
                .shN_f16 = raw_layout->shN_f16,
                .shN_q16 = raw_layout->shN_q16,
                .count = static_cast<std::uint32_t>(count),
            };
            if (const cudaError_t status = launchLodPageQuantizeFromTensors(
                    sources, pool_view, upload.page,
                    static_cast<std::uint32_t>(LodPageCache::kChunkSplats), stream);
                status != cudaSuccess) {
                return std::unexpected(std::format(
                    "VkSplat LOD page quantize failed: {} ({})",
                    cudaGetErrorName(status), cudaGetErrorString(status)));
            }
            queued_upload = true;
            uploaded_splats += count;
            completed_uploads.push_back(upload);
        }
        if (!queued_upload) {
            return {};
        }
        if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) {
            return std::unexpected(std::format("VkSplat LOD page SH upload failed: {} ({})",
                                               cudaGetErrorName(status),
                                               cudaGetErrorString(status)));
        }

        auto& timeline = upload_timelines_[ring_slot];
        const std::uint64_t signal_value = ++timeline.value;
        if (!timeline.cuda_semaphore.cudaSignal(signal_value, stream)) {
            return std::unexpected(std::format("VkSplat LOD page upload signal failed: {}",
                                               timeline.cuda_semaphore.lastError()));
        }
        pending_lod_resident_wait_values_[ring_slot] =
            std::max(pending_lod_resident_wait_values_[ring_slot], signal_value);
        lod_page_cache_.completeUploads(completed_uploads);
        const auto& page_snapshot = lod_page_cache_.snapshot();
        LOG_INFO("vksplat.lod_page_upload source=resident pages={} splats={} resident_chunks={} physical_pages={} generation={}",
                 completed_uploads.size(),
                 uploaded_splats,
                 page_snapshot.resident_chunks,
                 page_snapshot.physical_pages,
                 page_snapshot.generation);
        return {};
    }

    void VksplatViewportRenderer::detachManagedBuffers() {
        const auto detach = [](_VulkanBuffer& dev) {
            dev.buffer = VK_NULL_HANDLE;
            dev.allocation = VK_NULL_HANDLE;
            dev.allocSize = 0;
            dev.capacity = 0;
            dev.size = 0;
            dev.offset = 0;
        };
        detach(buffers_.xyz_ws.deviceBuffer);
        detach(buffers_.rotations.deviceBuffer);
        detach(buffers_.scales_opacs.deviceBuffer);
        detach(buffers_.sh_coeffs.deviceBuffer);
        detach(buffers_.sh0.deviceBuffer);
        detach(buffers_.shN.deviceBuffer);
        buffers_.shN_address = 0;
        buffers_.shN_committed_bytes = 0;
        detach(buffers_.scaling_raw.deviceBuffer);
        detach(buffers_.opacity_raw.deviceBuffer);
        detach(buffers_.deleted_mask.deviceBuffer);
    }

    void VksplatViewportRenderer::releaseDeletedMaskSlot(VulkanContext& context, const std::size_t ring_slot) {
        LFS_VK_DEBUG_ASSERT(
            ring_slot < cuda_deleted_mask_copies_.size(),
            "VkSplat deleted-mask ring slot must be in range before release (ring_slot={}, ring_size={})",
            ring_slot,
            cuda_deleted_mask_copies_.size());
        auto& slot = cuda_deleted_mask_copies_[ring_slot];
        const VkBuffer released_buffer = slot.buffer.buffer;

        if (released_buffer != VK_NULL_HANDLE &&
            buffers_.deleted_mask.deviceBuffer.buffer == released_buffer &&
            buffers_.deleted_mask.deviceBuffer.allocation == VK_NULL_HANDLE) {
            buffers_.deleted_mask.deviceBuffer = {};
        }

        context.destroyExternalBuffer(slot.buffer);
        slot = {};
    }

    std::size_t VksplatViewportRenderer::estimateSharedScratchBytes(
        const std::size_t num_splats,
        const std::size_t visible_capacity,
        const bool macro_chain,
        const std::size_t sort_capacity,
        const std::size_t image_width,
        const std::size_t image_height) const {
        // Callers pass logical extents; pixel/tile rows size from the 64-px bucket.
        const auto scratch_bucket = lfs::rendering::vulkan::viewportScratchBucket(
            static_cast<std::uint32_t>(image_width),
            static_cast<std::uint32_t>(image_height));
        const std::size_t alloc_pixels = scratch_bucket.alloc_pixels;
        const std::size_t alloc_tiles = scratch_bucket.alloc_tiles;

        std::size_t cursor = 0;
        const auto add = [&](const std::size_t bytes) {
            cursor = alignUp(cursor, kRegionAlignment);
            cursor += alignUp(std::max<std::size_t>(bytes, 4), kRegionAlignment);
        };
        const auto add_count = [&](const std::size_t count, const std::size_t elem_size) {
            add(count * elem_size);
        };
        const std::size_t wave_capacity =
            std::clamp<std::size_t>(sort_capacity, 1u, std::size_t{HIGS_DEPTH_WAVE_INSTANCES});
        const std::size_t dense_batch_capacity =
            denseTileBatchCapacity(wave_capacity, alloc_tiles);
        // CUDA training can require N-wide sort scratch while the Vulkan wave
        // chain runs in wave_capacity chunks. Both consumers share this arena.
        const std::size_t sort_region_elems = std::max(num_splats, wave_capacity);
        // Macro chain: per-splat outputs live at compact slots (visible
        // capacity), and the legacy-only buffers are not part of the frame.
        const std::size_t per_visible = macro_chain ? visible_capacity : num_splats;
        const std::size_t cumsum_elements = std::max(per_visible, alloc_tiles);

        if (macro_chain) {
            add_count(num_splats, sizeof(std::int32_t)); // survivors
        }
        if (!macro_chain) {
            add_count(num_splats, sizeof(std::uint32_t)); // primitive_depth_keys
            add_count(num_splats, sizeof(std::int32_t));  // tiles_touched
        }
        add_count(per_visible, sizeof(std::int64_t)); // rect_tile_space
        add_count(2 * per_visible, sizeof(float));    // xy_vs
        add_count(per_visible, sizeof(float));        // depths
        add_count(4 * per_visible, sizeof(float));    // inv_cov_vs_opacity
        add_count(3 * per_visible, sizeof(float));    // rgb
        add_count(per_visible, sizeof(std::uint8_t)); // overlay_flags (region alignment pads the last word)
        if (macro_chain) {
            add_count(per_visible, sizeof(std::int32_t)); // orig_ids
        }
        add_count(per_visible, sizeof(std::int32_t)); // primitive_sort_indices
        add_count(per_visible, sizeof(std::int32_t)); // tiles_touched_depth_ordered
        if (!macro_chain) {
            add_count(lfs::rendering::vulkan::visible_mask::maskWordCount(num_splats),
                      sizeof(std::int32_t)); // packed visible mask
            add_count(lfs::rendering::vulkan::visible_mask::workgroupCount(num_splats),
                      sizeof(std::int32_t)); // visible block counts
            add_count(lfs::rendering::vulkan::visible_mask::workgroupCount(num_splats),
                      sizeof(std::int32_t)); // scanned visible block counts
        }
        add_count(2, sizeof(std::uint32_t));                                                                          // visible_count
        add_count(indirect::VisibleSortDispatch::kLayout.word_count, sizeof(std::uint32_t));                          // visible_sort_dispatch_args
        add_count(per_visible, sizeof(std::int32_t));                                                                 // index_buffer_offset
        add_count(sort_region_elems, sizeof(sortingKey_t));                                                           // sorting_keys_1
        add_count(sort_region_elems, sizeof(sortingKey_t));                                                           // sorting_keys_2
        add_count(sort_region_elems, sizeof(std::int32_t));                                                           // sorting_gauss_idx_1
        add_count(sort_region_elems, sizeof(std::int32_t));                                                           // sorting_gauss_idx_2
        add_count(1, sizeof(std::uint32_t));                                                                          // tile_sort_count
        add_count(alloc_tiles + 1, sizeof(std::int32_t));                                                             // tile_ranges
        add_count(alloc_tiles, sizeof(std::int32_t));                                                                 // tile_batch_counts
        add_count(alloc_tiles, sizeof(std::int32_t));                                                                 // tile_batch_offsets
        add_count(indirect::TileBatchDispatch::kLayout.word_count, sizeof(std::uint32_t));                            // tile_batch_dispatch_args
        add_count(4 * dense_batch_capacity, sizeof(std::uint32_t));                                                   // tile_batch_descriptors
        add_count(4 * dense_batch_capacity * TILE_WIDTH * TILE_HEIGHT, sizeof(float));                                // tile_batch_pixel_state
        add_count(dense_batch_capacity * TILE_WIDTH * TILE_HEIGHT, sizeof(std::int32_t));                             // tile_batch_n_contributors
        add_count(4 * alloc_pixels, sizeof(float));                                                                   // pixel_state
        add_count(alloc_pixels, sizeof(float));                                                                       // pixel_depth
        add_count(alloc_pixels, sizeof(float));                                                                       // pixel_depth_weight
        add_count(alloc_pixels, sizeof(std::int32_t));                                                                // n_contributors
        add_count(_CEIL_DIV(cumsum_elements, std::size_t{1024}), sizeof(std::int32_t));                               // _cumsum_blockSums
        add_count(_CEIL_DIV(_CEIL_DIV(cumsum_elements, std::size_t{1024}), std::size_t{1024}), sizeof(std::int32_t)); // _cumsum_blockSums2
        add_count(8 * 256, sizeof(std::int32_t));                                                                     // _sorting_histogram
        add_count(_CEIL_DIV(sort_region_elems, std::size_t{512 * 8}) * 256, sizeof(std::int32_t));                    // _sorting_histogram_cumsum
        return alignUp(cursor, kRegionAlignment);
    }

    std::expected<void, std::string> VksplatViewportRenderer::ensureSharedScratchArena(
        VulkanContext& context,
        const std::size_t required_bytes) {
        if (required_bytes == 0) {
            return std::unexpected("VkSplat shared scratch requested zero bytes");
        }
        if (!context.externalMemoryInteropEnabled()) {
            return std::unexpected("VkSplat shared scratch requires CUDA/Vulkan external-memory interop");
        }

        // This is the viewer's next use of the shared block (including the
        // training-start prime), so a prior idle boundary no longer permits the
        // trainer to trim below the viewer's tracked high-water. Raise the
        // floor to at least required_bytes before checking capacity so a
        // training boundary shrink between ensureSharedScratchArena() and
        // active_shared_guard acquisition cannot trim below this frame's need.
        shared_scratch_.viewer_idle_reclaim_eligible.store(false, std::memory_order_release);
        {
            std::size_t floor = shared_scratch_.viewer_high_water_bytes.load(std::memory_order_acquire);
            while (floor < required_bytes &&
                   !shared_scratch_.viewer_high_water_bytes.compare_exchange_weak(
                       floor, required_bytes, std::memory_order_acq_rel, std::memory_order_acquire)) {
            }
        }

        // 12.5% headroom keeps sparse chunk regrows infrequent without
        // over-committing 50% dead tail above the live requirement. Only the
        // first allocation adds it, and only while VRAM is not short.
        const auto* const pressure_arena =
            shared_scratch_.block ? nullptr : lfs::core::GlobalArenaManager::instance().try_get_arena();
        const bool under_pressure = pressure_arena && pressure_arena->is_under_memory_pressure();
        const std::size_t slack = under_pressure ? 0 : required_bytes / 8;
        const std::size_t target_bytes = alignUp(
            std::max(required_bytes + slack, kSharedScratchMinBytes),
            kSharedScratchPageBytes);
        int device = 0;
        if (const cudaError_t err = cudaGetDevice(&device); err != cudaSuccess) {
            return std::unexpected(std::format("VkSplat shared scratch cudaGetDevice failed: {} ({})",
                                               cudaGetErrorName(err),
                                               cudaGetErrorString(err)));
        }

        VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        // wave_predicates remains a private tiny buffer because conditional
        // rendering has a distinct usage bit. Include that bit on the shared
        // parent when the device supports the extension, so any future shared
        // predicate view would retain identical Vulkan usage semantics.
        if (renderer_.supportsConditionalRendering()) {
            usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
        }

        // The per-region rows are published by bindSharedScratchBuffers (the single
        // source of truth for the breakdown); here we only refresh the capacity gauge.
        const auto publish_capacity = [this]() {
            const std::size_t cap = shared_scratch_.bytes.load(std::memory_order_acquire);
            auto& profiler = lfs::diagnostics::VramProfiler::instance();
            profiler.setGauge("vram.audit.shared_scratch.capacity",
                              static_cast<double>(cap));
            // C4: first-class process field for ledger root E (shared scratch).
            profiler.setSharedScratchBytes(cap);
        };

        // Grow callback handed to the arena: training-thread append of CUDA
        // chunks under the stable VA. Vulkan bind of the new chunks happens on
        // the render thread in reimportSharedScratchIfGrown.
        const auto make_grow_fn = [this](std::shared_ptr<lfs::core::ExportableBlock> block) {
            return [this, block = std::move(block)](std::size_t need) -> std::size_t {
                std::lock_guard<std::mutex> scratch_lock(shared_scratch_.mutex);
                const std::size_t exact_need = alignUp(need, kSharedScratchPageBytes);
                auto grew = lfs::core::growExportableDeviceBlock(block, exact_need);
                if (!grew) {
                    LOG_ERROR("VkSplat shared scratch grow to {} MiB failed: {}",
                              exact_need >> 20, grew.error());
                }
                const std::size_t committed = block->committedPrefixBytes();
                if (shared_scratch_.block == block) {
                    shared_scratch_.bytes.store(committed, std::memory_order_release);
                }
                return committed;
            };
        };

        // Boundary trim runs after the arena has waited on the last Vulkan
        // release timeline. Drop the current import before closing the export
        // handles; otherwise NVIDIA may observe a live VkDeviceMemory import
        // while cuMemUnmap/cuMemRelease tears down a chunk.
        const auto make_shrink_fn = [this](std::shared_ptr<lfs::core::ExportableBlock> block) {
            return [this, block = std::move(block)](std::size_t target) -> std::size_t {
                std::lock_guard<std::mutex> scratch_lock(shared_scratch_.mutex);
                if (!prepareSharedScratchForArenaShrinkLocked(block)) {
                    return 0;
                }
                auto shrunk = lfs::core::shrinkExportableDeviceBlock(block, target);
                if (!shrunk) {
                    LOG_WARN("VkSplat shared scratch shrink failed: {}", shrunk.error());
                    return 0;
                }
                const std::size_t committed = block->committedPrefixBytes();
                shared_scratch_.bytes.store(committed, std::memory_order_release);
                shared_scratch_.generation.fetch_add(1, std::memory_order_acq_rel);
                auto& profiler = lfs::diagnostics::VramProfiler::instance();
                profiler.setGauge("vram.audit.shared_scratch.capacity",
                                  static_cast<double>(committed));
                profiler.setSharedScratchBytes(committed);
                return committed;
            };
        };
        const auto make_minimum_size_fn = [this]() -> std::size_t {
            if (shared_scratch_.viewer_idle_reclaim_eligible.load(std::memory_order_acquire)) {
                return 0;
            }
            return shared_scratch_.viewer_high_water_bytes.load(std::memory_order_acquire);
        };

        const auto make_external_backing = [&](const std::shared_ptr<lfs::core::ExportableBlock>& block) {
            return lfs::core::RasterizerMemoryArena::ExternalBacking{
                .device_ptr = block->device_ptr,
                .size = block->committedPrefixBytes(),
                .device = device,
                .owner = std::shared_ptr<void>(block),
                .label = "vksplat.shared_scratch",
                .grow = make_grow_fn(block),
                .shrink = make_shrink_fn(block),
                .minimum_size = make_minimum_size_fn,
            };
        };

        const auto try_install_existing = [&]() -> bool {
            if (!shared_scratch_.block) {
                return false;
            }
            auto backing = make_external_backing(shared_scratch_.block);
            return lfs::core::GlobalArenaManager::instance().try_install_external_backing(
                std::move(backing), kSharedScratchIdleReservationTimeoutMs);
        };

        // NOTE: if the training thread grew the block in place (new export handle),
        // the Vulkan re-import is NOT done here — doing it on the render thread
        // without holding the arena frame would race training's grow. It is done
        // in reimportSharedScratchIfGrown() once the render owns the arena frame
        // (which excludes training), so the block is stable when we read it.

        // B3 pause/end can detach the backing on the training thread without
        // changing this renderer's cached installation flag. Reinstall the same
        // block before either the capacity fast path or growth uses it again.
        if (shared_scratch_.block) {
            if (!ensureRetainedSharedScratchInstalled(
                    shared_scratch_.installed_in_training_arena,
                    [&] {
                        return lfs::core::GlobalArenaManager::instance().get_arena().using_external_backing(
                            shared_scratch_.block->device_ptr);
                    },
                    try_install_existing)) {
                return std::unexpected("VkSplat shared scratch training rasterizer arena is busy");
            }
        }

        // Fast path: an installed block already large enough for this frame.
        bool fast_path_ready = false;
        bool fast_path_reimport_pending = false;
        {
            std::lock_guard<std::mutex> scratch_lock(shared_scratch_.mutex);
            if (shared_scratch_.block) {
                const std::size_t committed = shared_scratch_.bytes.load(std::memory_order_acquire);
                if (committed >= required_bytes) {
                    if (shared_scratch_.imported_buffer.buffer != VK_NULL_HANDLE) {
                        fast_path_ready = true;
                    } else {
                        fast_path_reimport_pending = true;
                    }
                }
            }
        }
        if (fast_path_ready) {
            if (shared_scratch_.installed_in_training_arena || try_install_existing()) {
                shared_scratch_.installed_in_training_arena = true;
                publish_capacity();
                return {};
            }
            return std::unexpected("VkSplat shared scratch training rasterizer arena is busy");
        }

        // Training growth/shrink deliberately detaches the stale Vulkan import
        // before modifying CUDA physical handles. Keep using that same block and
        // let reimportSharedScratchIfGrown() recreate the import after the render
        // owns the arena frame. Falling through to first allocation here would try
        // to install a second reserve while the grown block is still authoritative.
        if (fast_path_reimport_pending) {
            if (shared_scratch_.installed_in_training_arena || try_install_existing()) {
                shared_scratch_.installed_in_training_arena = true;
                return {};
            }
            return std::unexpected("VkSplat shared scratch training rasterizer arena is busy");
        }

        // Grow path: append CUDA chunks under the stable VA, then bind the new
        // chunks into the existing sparse VkBuffer.
        if (shared_scratch_.block && shared_scratch_.installed_in_training_arena) {
            void* const device_ptr = shared_scratch_.block->device_ptr;
            std::string commit_error;
            const auto commit = [&](std::size_t new_size) -> bool {
                std::lock_guard<std::mutex> scratch_lock(shared_scratch_.mutex);
                auto grew = lfs::core::growExportableDeviceBlock(shared_scratch_.block, new_size);
                if (!grew) {
                    commit_error = grew.error();
                    return false;
                }
                if (shared_scratch_.imported_buffer.buffer == VK_NULL_HANDLE) {
                    VulkanContext::ExternalBuffer imported{};
                    if (!context.importExportableBlock(*shared_scratch_.block,
                                                       usage,
                                                       imported,
                                                       "shared.scratch",
                                                       "cuda_vulkan_arena")) {
                        commit_error = context.lastError();
                        return false;
                    }
                    shared_scratch_.imported_buffer = imported;
                } else if (!context.bindNewChunks(shared_scratch_.imported_buffer, *shared_scratch_.block)) {
                    commit_error = context.lastError();
                    return false;
                }
                shared_scratch_.bytes.store(shared_scratch_.block->committedPrefixBytes(), std::memory_order_release);
                shared_scratch_.generation.fetch_add(1, std::memory_order_acq_rel);
                return true;
            };
            const std::size_t exact_required_bytes = alignUp(required_bytes, kSharedScratchPageBytes);
            using GrowFailure = lfs::core::RasterizerMemoryArena::ExternalGrowFailure;
            GrowFailure failure = GrowFailure::None;
            bool grew = lfs::core::GlobalArenaManager::instance().grow_external_backing(
                device_ptr, exact_required_bytes, commit, kSharedScratchIdleReservationTimeoutMs, &failure);
            if (!grew) {
                if (failure == GrowFailure::Busy || failure == GrowFailure::BackingMissing) {
                    if (failure == GrowFailure::BackingMissing) {
                        shared_scratch_.installed_in_training_arena = false;
                    }
                    LOG_PERF("VkSplat shared scratch grow deferred: {}",
                             failure == GrowFailure::Busy ? "arena busy" : "backing detached; reinstall next frame");
                    return std::unexpected("VkSplat shared scratch training rasterizer arena is busy");
                }
                if (commit_error.empty()) {
                    commit_error = failure == GrowFailure::CudaFailure
                                       ? "CUDA synchronization failed (see preceding CUDA diagnostic)"
                                       : "allocation or Vulkan binding callback failed without detail";
                }
                LOG_ERROR("VkSplat shared scratch grow to {} MiB failed: {}",
                          exact_required_bytes >> 20,
                          commit_error);
                return std::unexpected(std::format("VkSplat shared scratch grow failed: {}", commit_error));
            }
            shared_scratch_.installed_in_training_arena = true;
            publish_capacity();
            LOG_DEBUG(
                "vksplat.scratch.arena.grow bytes={}MiB generation={} (stable address)",
                shared_scratch_.bytes.load(std::memory_order_acquire) >> 20,
                shared_scratch_.generation.load(std::memory_order_acquire));
            return {};
        }

        // First allocation: reserve a large virtual range (free) so the block can
        // grow in place up to whatever the densifying model needs, but commit only
        // the current target. The reservation is bounded by total device memory.
        std::size_t reserve_bytes = target_bytes;
        {
            std::size_t free_mem = 0, total_mem = 0;
            if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && total_mem > reserve_bytes) {
                reserve_bytes = total_mem;
            }
        }

        auto block_result = lfs::core::allocateExportableDeviceBlock(target_bytes, device, false, reserve_bytes);
        if (!block_result) {
            return std::unexpected(std::format("VkSplat shared scratch CUDA allocation failed: {}",
                                               block_result.error()));
        }

        VulkanContext::ExternalBuffer imported{};
        if (!context.importExportableBlock(**block_result,
                                           usage,
                                           imported,
                                           "shared.scratch",
                                           "cuda_vulkan_arena")) {
            return std::unexpected(std::format("VkSplat shared scratch Vulkan import failed: {}",
                                               context.lastError()));
        }

        auto backing = make_external_backing(*block_result);
        const bool installed = lfs::core::GlobalArenaManager::instance().try_install_external_backing(
            std::move(backing), kSharedScratchIdleReservationTimeoutMs);

        // Retain the allocated block + Vulkan import even if the training arena
        // is busy right now so the next retry installs it directly without
        // destroying and reallocating VMM + VkDeviceMemory on every frame.
        releaseSharedScratchImportOnly();
        {
            std::lock_guard<std::mutex> scratch_lock(shared_scratch_.mutex);
            shared_scratch_.block = std::move(*block_result);
            shared_scratch_.imported_buffer = imported;
            shared_scratch_.bytes.store(shared_scratch_.block->committedPrefixBytes(), std::memory_order_release);
            shared_scratch_.installed_in_training_arena = installed;
            shared_scratch_.generation.fetch_add(1, std::memory_order_acq_rel);
        }
        if (!installed) {
            return std::unexpected("VkSplat shared scratch training rasterizer arena is busy");
        }

        publish_capacity();

        LOG_DEBUG(
            "vksplat.scratch.arena.alloc bytes={}MiB reserve={}MiB generation={}",
            shared_scratch_.bytes.load(std::memory_order_acquire) >> 20,
            reserve_bytes >> 20,
            shared_scratch_.generation.load(std::memory_order_acquire));
        return {};
    }

    std::expected<void, std::string>
    VksplatViewportRenderer::reimportSharedScratchIfGrown(VulkanContext& context) {
        std::lock_guard<std::mutex> scratch_lock(shared_scratch_.mutex);
        if (!shared_scratch_.block) {
            return {};
        }
        VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        if (renderer_.supportsConditionalRendering()) {
            usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
        }
        if (shared_scratch_.imported_buffer.buffer == VK_NULL_HANDLE) {
            VulkanContext::ExternalBuffer imported{};
            if (!context.importExportableBlock(*shared_scratch_.block,
                                               usage,
                                               imported,
                                               "shared.scratch",
                                               "cuda_vulkan_arena")) {
                return std::unexpected(std::format(
                    "VkSplat shared scratch import after grow failed: {}",
                    context.lastError()));
            }
            shared_scratch_.imported_buffer = imported;
        } else if (shared_scratch_.imported_buffer.bound_chunks < shared_scratch_.block->chunks.size()) {
            if (!context.bindNewChunks(shared_scratch_.imported_buffer, *shared_scratch_.block)) {
                return std::unexpected(std::format(
                    "VkSplat shared scratch bindNewChunks after grow failed: {}",
                    context.lastError()));
            }
        } else {
            shared_scratch_.bytes.store(shared_scratch_.block->committedPrefixBytes(), std::memory_order_release);
            return {};
        }
        const std::size_t committed = shared_scratch_.block->committedPrefixBytes();
        shared_scratch_.bytes.store(committed, std::memory_order_release);
        const std::uint64_t gen = shared_scratch_.generation.fetch_add(1, std::memory_order_acq_rel) + 1;
        {
            auto& profiler = lfs::diagnostics::VramProfiler::instance();
            profiler.setGauge("vram.audit.shared_scratch.capacity",
                              static_cast<double>(committed));
            profiler.setSharedScratchBytes(committed);
        }
        LOG_DEBUG(
            "vksplat.scratch.arena.bind_chunks bytes={}MiB generation={} bound={}",
            committed >> 20,
            gen,
            shared_scratch_.imported_buffer.bound_chunks);
        return {};
    }

    std::expected<void, std::string> VksplatViewportRenderer::ensureTrainingSharedScratchReady(
        VulkanContext& context,
        const std::size_t num_splats,
        const glm::ivec2 viewport_size) {
        if (num_splats == 0 || viewport_size.x <= 0 || viewport_size.y <= 0) {
            return {};
        }
        if (auto ok = ensureInitialized(context); !ok) {
            return std::unexpected(ok.error());
        }

        const std::size_t width = static_cast<std::size_t>(viewport_size.x);
        const std::size_t height = static_cast<std::size_t>(viewport_size.y);
        if (height != 0 && width > (std::numeric_limits<std::size_t>::max() / height)) {
            return std::unexpected("VkSplat training shared-scratch prime viewport size overflows size_t");
        }
        // estimateSharedScratchBytes buckets pixel/tile rows from logical extents.
        const std::size_t grid_w = _CEIL_DIV(width, std::size_t{TILE_WIDTH});
        const std::size_t grid_h = _CEIL_DIV(height, std::size_t{TILE_HEIGHT});
        const std::size_t wave_capacity = depthWaveCapacity(
            num_splats, grid_w * grid_h, renderer_.supportsConditionalRendering());
        const std::size_t required_shared_scratch =
            estimateSharedScratchBytes(num_splats,
                                       num_splats,
                                       false,
                                       wave_capacity,
                                       width,
                                       height);

        releasePrivateScratchBuffers();
        return ensureSharedScratchArena(context, required_shared_scratch);
    }

    bool VksplatViewportRenderer::bindSharedScratchBuffers(
        const std::size_t num_splats,
        const std::size_t visible_capacity,
        const bool macro_chain,
        const std::size_t sort_capacity,
        const std::size_t image_width,
        const std::size_t image_height) {
        VulkanContext::ExternalBuffer imported_snapshot{};
        std::size_t committed_bytes = 0;
        {
            std::lock_guard<std::mutex> scratch_lock(shared_scratch_.mutex);
            if (shared_scratch_.imported_buffer.buffer == VK_NULL_HANDLE) {
                return false;
            }
            imported_snapshot = shared_scratch_.imported_buffer;
            committed_bytes = shared_scratch_.bytes.load(std::memory_order_acquire);
        }
        // Callers pass logical extents; pixel/tile rows size from the 64-px bucket.
        // Must mirror estimateSharedScratchBytes exactly.
        const auto scratch_bucket = lfs::rendering::vulkan::viewportScratchBucket(
            static_cast<std::uint32_t>(image_width),
            static_cast<std::uint32_t>(image_height));
        const std::size_t alloc_pixels = scratch_bucket.alloc_pixels;
        const std::size_t alloc_tiles = scratch_bucket.alloc_tiles;
        if (scratch_bucket.alloc_w != scratch_bucket_alloc_w_ ||
            scratch_bucket.alloc_h != scratch_bucket_alloc_h_) {
            LOG_DEBUG(
                "vksplat.scratch.bucket logical={}x{} alloc={}x{} pixels_cap={} tiles_cap={}",
                image_width,
                image_height,
                scratch_bucket.alloc_w,
                scratch_bucket.alloc_h,
                alloc_pixels,
                alloc_tiles);
            scratch_bucket_alloc_w_ = scratch_bucket.alloc_w;
            scratch_bucket_alloc_h_ = scratch_bucket.alloc_h;
        }

        // All region views below collapse to this parent in the barrier planner;
        // without adoption the whole shared-scratch path stays conservative
        // (spec §2.2, sweep_d F-D03).
        renderer_.trackExternalParent(imported_snapshot.buffer);

        std::size_t cursor = 0;
        const auto bind_bytes = [&](auto& typed_buffer, const std::size_t bytes) {
            auto& dev = typed_buffer.deviceBuffer;
            const char* const label = dev.label;
            renderer_.destroyBuffer(dev);
            cursor = alignUp(cursor, kRegionAlignment);
            const std::size_t capacity = alignUp(std::max<std::size_t>(bytes, 4), kRegionAlignment);
            dev = makeResizableRegionView(imported_snapshot, cursor, capacity);
            dev.label = label;
            cursor += capacity;
        };
        const auto bind_count = [&](auto& typed_buffer, const std::size_t count) {
            using Value = typename std::remove_reference_t<decltype(typed_buffer)>::value_type;
            bind_bytes(typed_buffer, count * sizeof(Value));
        };

        // Mirror estimateSharedScratchBytes exactly; the two walk the same
        // cursor so every region lands at the estimated offset.
        const std::size_t per_visible = macro_chain ? visible_capacity : num_splats;
        const std::size_t cumsum_elements = std::max(per_visible, alloc_tiles);
        if (macro_chain) {
            bind_count(buffers_.survivors, num_splats);
        }
        if (!macro_chain) {
            bind_count(buffers_.primitive_depth_keys, num_splats);
            bind_count(buffers_.tiles_touched, num_splats);
        }
        bind_count(buffers_.rect_tile_space, per_visible);
        bind_count(buffers_.xy_vs, 2 * per_visible);
        bind_count(buffers_.depths, per_visible);
        bind_count(buffers_.inv_cov_vs_opacity, 4 * per_visible);
        bind_count(buffers_.rgb, 3 * per_visible);
        bind_count(buffers_.overlay_flags, per_visible);
        if (macro_chain) {
            bind_count(buffers_.orig_ids, per_visible);
        }
        bind_count(buffers_.primitive_sort_indices, per_visible);
        bind_count(buffers_.tiles_touched_depth_ordered, per_visible);
        if (!macro_chain) {
            bind_count(buffers_.visible_flags,
                       lfs::rendering::vulkan::visible_mask::maskWordCount(num_splats));
            bind_count(buffers_.visible_block_counts,
                       lfs::rendering::vulkan::visible_mask::workgroupCount(num_splats));
            bind_count(buffers_.visible_prefix,
                       lfs::rendering::vulkan::visible_mask::workgroupCount(num_splats));
        }
        bind_count(buffers_.visible_count, 2);
        bind_count(buffers_.visible_sort_dispatch_args,
                   indirect::VisibleSortDispatch::kLayout.word_count);
        bind_count(buffers_.index_buffer_offset, per_visible);
        const std::size_t per_splat_end = cursor;
        const std::size_t wave_capacity =
            std::clamp<std::size_t>(sort_capacity, 1u, std::size_t{HIGS_DEPTH_WAVE_INSTANCES});
        const std::size_t sort_region_elems = std::max(num_splats, wave_capacity);
        bind_count(buffers_.sorting_keys_1, sort_region_elems);
        bind_count(buffers_.sorting_keys_2, sort_region_elems);
        bind_count(buffers_.sorting_gauss_idx_1, sort_region_elems);
        bind_count(buffers_.sorting_gauss_idx_2, sort_region_elems);
        const std::size_t sort_end = cursor;
        bind_count(buffers_.tile_sort_count, 1);
        bind_count(buffers_.tile_ranges, alloc_tiles + 1);
        const std::size_t dense_batch_capacity =
            denseTileBatchCapacity(wave_capacity, alloc_tiles);
        bind_count(buffers_.tile_batch_counts, alloc_tiles);
        bind_count(buffers_.tile_batch_offsets, alloc_tiles);
        bind_count(buffers_.tile_batch_dispatch_args,
                   indirect::TileBatchDispatch::kLayout.word_count);
        bind_count(buffers_.tile_batch_descriptors, 4 * dense_batch_capacity);
        bind_count(buffers_.tile_batch_pixel_state, 4 * dense_batch_capacity * TILE_WIDTH * TILE_HEIGHT);
        bind_count(buffers_.tile_batch_n_contributors, dense_batch_capacity * TILE_WIDTH * TILE_HEIGHT);
        const std::size_t tiles_end = cursor;
        bind_count(buffers_.pixel_state, 4 * alloc_pixels);
        bind_count(buffers_.pixel_depth, alloc_pixels);
        bind_count(buffers_.pixel_depth_weight, alloc_pixels);
        bind_count(buffers_.n_contributors, alloc_pixels);
        const std::size_t pixel_end = cursor;
        bind_count(buffers_._cumsum_blockSums, _CEIL_DIV(cumsum_elements, std::size_t{1024}));
        bind_count(buffers_._cumsum_blockSums2, _CEIL_DIV(_CEIL_DIV(cumsum_elements, std::size_t{1024}), std::size_t{1024}));
        bind_count(buffers_._sorting_histogram, 8 * 256);
        bind_count(buffers_._sorting_histogram_cumsum,
                   _CEIL_DIV(sort_region_elems, std::size_t{512 * 8}) * 256);

        if (cursor > committed_bytes) {
            LOG_ERROR(
                "VkSplat shared-scratch binding ({} MiB) exceeds committed block ({} MiB); refusing unbound sparse dispatch",
                (cursor + (1u << 20) - 1u) >> 20,
                committed_bytes >> 20);
            detachSharedScratchBuffers();
            return false;
        }

        // Track the current frame's scratch requirement (not a forever-monotonic
        // high-water mark) so boundary shrinks can reclaim VRAM when splat count
        // or viewport size drops.
        shared_scratch_.viewer_high_water_bytes.store(cursor, std::memory_order_release);
        shared_scratch_.bound.store(true, std::memory_order_release);

        // Attribute the committed arena exactly: each region's span comes straight from
        // the bind cursor, and reserve_unbound is the committed-but-unbound remainder.
        // Their sum equals committed_bytes (the real committed VMM footprint), so
        // the HUD breaks the single "shared" row into its true components with no estimate.
        auto& profiler = lfs::diagnostics::VramProfiler::instance();
        const auto record_region = [&](const char* region, const std::size_t bytes) {
            profiler.recordCurrentBytes("shared.scratch", region, bytes);
        };
        record_region("per_splat", per_splat_end);
        record_region("sort_buffers", sort_end - per_splat_end);
        record_region("tiles", tiles_end - sort_end);
        record_region("pixel", pixel_end - tiles_end);
        record_region("scan", cursor - pixel_end);
        record_region("reserve_unbound",
                      committed_bytes > cursor ? committed_bytes - cursor : 0);
        profiler.setGauge("vram.audit.shared_scratch.vksplat_view_bytes", static_cast<double>(cursor));
        return true;
    }

    void VksplatViewportRenderer::releasePrivateScratchBuffers() {
        stochastic_projection_cache_ = {};
        std::size_t released_bytes = 0;
        const bool destroy_now =
            render_complete_timeline_ == VK_NULL_HANDLE || last_submitted_render_value_ == 0;
        const auto release = [&](auto& typed_buffer) {
            auto& dev = typed_buffer.deviceBuffer;
            if (dev.buffer == VK_NULL_HANDLE) {
                return;
            }
            const char* const label = dev.label;
            const auto extra_usage = dev.extra_usage;
            _VulkanBuffer owned = dev;
            dev = {};
            dev.label = label;
            dev.extra_usage = extra_usage;
            typed_buffer.clear();
            typed_buffer.shrink_to_fit();
            // Aliases carry capacity but do not own an allocation. Clear them
            // with their owners, or the next resize can reuse a retired handle.
            if (owned.allocation == VK_NULL_HANDLE)
                return;
            released_bytes += owned.allocSize;
            if (destroy_now) {
                renderer_.destroyBuffer(owned);
            } else {
                retired_private_scratch_buffers_.emplace_back(last_submitted_render_value_, owned);
            }
        };

#define RELEASE_PRIVATE_SCRATCH(name) release(buffers_.name)
        RELEASE_PRIVATE_SCRATCH(tiles_touched);
        RELEASE_PRIVATE_SCRATCH(rect_tile_space);
        RELEASE_PRIVATE_SCRATCH(xy_vs);
        RELEASE_PRIVATE_SCRATCH(depths);
        RELEASE_PRIVATE_SCRATCH(inv_cov_vs_opacity);
        RELEASE_PRIVATE_SCRATCH(rgb);
        RELEASE_PRIVATE_SCRATCH(custom_geometry);
        RELEASE_PRIVATE_SCRATCH(overlay_flags);
        RELEASE_PRIVATE_SCRATCH(primitive_depth_keys);
        RELEASE_PRIVATE_SCRATCH(primitive_sort_indices);
        RELEASE_PRIVATE_SCRATCH(tiles_touched_depth_ordered);
        RELEASE_PRIVATE_SCRATCH(visible_flags);
        RELEASE_PRIVATE_SCRATCH(visible_block_counts);
        RELEASE_PRIVATE_SCRATCH(visible_prefix);
        RELEASE_PRIVATE_SCRATCH(visible_count);
        RELEASE_PRIVATE_SCRATCH(visible_sort_dispatch_args);
        RELEASE_PRIVATE_SCRATCH(index_buffer_offset);
        RELEASE_PRIVATE_SCRATCH(sorting_keys_1);
        RELEASE_PRIVATE_SCRATCH(sorting_keys_2);
        RELEASE_PRIVATE_SCRATCH(sorting_gauss_idx_1);
        RELEASE_PRIVATE_SCRATCH(sorting_gauss_idx_2);
        RELEASE_PRIVATE_SCRATCH(tile_sort_count);
        RELEASE_PRIVATE_SCRATCH(tile_ranges);
        RELEASE_PRIVATE_SCRATCH(tile_batch_counts);
        RELEASE_PRIVATE_SCRATCH(tile_batch_offsets);
        RELEASE_PRIVATE_SCRATCH(tile_batch_dispatch_args);
        RELEASE_PRIVATE_SCRATCH(tile_batch_descriptors);
        RELEASE_PRIVATE_SCRATCH(tile_batch_pixel_state);
        RELEASE_PRIVATE_SCRATCH(tile_batch_n_contributors);
        RELEASE_PRIVATE_SCRATCH(pixel_state);
        RELEASE_PRIVATE_SCRATCH(pixel_depth);
        RELEASE_PRIVATE_SCRATCH(outline_tiles);
        RELEASE_PRIVATE_SCRATCH(outline_seeds);
        RELEASE_PRIVATE_SCRATCH(outline_nearest);
        RELEASE_PRIVATE_SCRATCH(outline_background);
        RELEASE_PRIVATE_SCRATCH(pixel_outline_ids);
        RELEASE_PRIVATE_SCRATCH(pixel_outline_scene_depth);
        RELEASE_PRIVATE_SCRATCH(pixel_depth_weight);
        RELEASE_PRIVATE_SCRATCH(n_contributors);
        RELEASE_PRIVATE_SCRATCH(_cumsum_blockSums);
        RELEASE_PRIVATE_SCRATCH(_cumsum_blockSums2);
        RELEASE_PRIVATE_SCRATCH(_sorting_histogram);
        RELEASE_PRIVATE_SCRATCH(_sorting_histogram_cumsum);
        RELEASE_PRIVATE_SCRATCH(survivors);
        RELEASE_PRIVATE_SCRATCH(survivor_state);
        RELEASE_PRIVATE_SCRATCH(visible_emit_count);
        RELEASE_PRIVATE_SCRATCH(orig_ids);
        RELEASE_PRIVATE_SCRATCH(cumsum_counts);
        RELEASE_PRIVATE_SCRATCH(visible_dispatch);
        RELEASE_PRIVATE_SCRATCH(macro_partials);
        RELEASE_PRIVATE_SCRATCH(macro_active_mask);
        RELEASE_PRIVATE_SCRATCH(exact_depth_sample_mask);
        RELEASE_PRIVATE_SCRATCH(macro_wave_args);
        RELEASE_PRIVATE_SCRATCH(depth_wave_dispatch);
        RELEASE_PRIVATE_SCRATCH(wave_predicates);
        RELEASE_PRIVATE_SCRATCH(lod_gpu_indices);
        RELEASE_PRIVATE_SCRATCH(lod_gpu_logical_indices);
        RELEASE_PRIVATE_SCRATCH(lod_gpu_weights);
        RELEASE_PRIVATE_SCRATCH(lod_gpu_counts);
        RELEASE_PRIVATE_SCRATCH(lod_chunk_touch);
        RELEASE_PRIVATE_SCRATCH(lod_compact_counts);
        RELEASE_PRIVATE_SCRATCH(lod_compact_protected);
        RELEASE_PRIVATE_SCRATCH(lod_compact_misses);
        RELEASE_PRIVATE_SCRATCH(lod_gpu_levels);
#undef RELEASE_PRIVATE_SCRATCH

        if (released_bytes != 0) {
            buffers_.num_indices = 0;
            buffers_.is_unsorted_1 = true;
            LOG_PERF("vksplat.memory.release_private_scratch bytes={}MiB",
                     released_bytes >> 20);
        }
    }

    void VksplatViewportRenderer::releaseLegacyWarmupBuffers(const std::uint64_t retire_value) {
        const auto retire = [&](auto& typed_buffer) {
            auto& dev = typed_buffer.deviceBuffer;
            if (dev.buffer == VK_NULL_HANDLE) {
                return;
            }
            const char* const label = dev.label;
            const auto extra_usage = dev.extra_usage;
            _VulkanBuffer owned = dev;
            dev = {};
            dev.label = label;
            dev.extra_usage = extra_usage;
            typed_buffer.clear();
            typed_buffer.shrink_to_fit();
            if (owned.allocation == VK_NULL_HANDLE) {
                return;
            }
            if (render_complete_timeline_ == VK_NULL_HANDLE || retire_value == 0) {
                renderer_.destroyBuffer(owned);
            } else {
                retired_private_scratch_buffers_.emplace_back(retire_value, owned);
            }
        };

        // Frame 1 legacy warmup allocates full-N and tile-batch scratch buffers that
        // the steady-state HiGS macro chain no longer uses. Retire them as soon as
        // the warmup frame completes so they do not stay resident indefinitely.
        retire(buffers_.tile_batch_pixel_state);
        retire(buffers_.tile_batch_n_contributors);
        retire(buffers_.pixel_depth_weight);
        retire(buffers_.visible_flags);
        retire(buffers_.tiles_touched);
        retire(buffers_.index_buffer_offset);
    }

    void VksplatViewportRenderer::releaseGpuLodTreeStorage() {
        const auto release = [&](auto& typed_buffer) {
            auto& dev = typed_buffer.deviceBuffer;
            if (dev.buffer == VK_NULL_HANDLE || dev.allocation == VK_NULL_HANDLE) {
                return;
            }
            renderer_.destroyBuffer(dev);
            typed_buffer.clear();
            typed_buffer.shrink_to_fit();
        };

        release(gpu_lod_tree_.node_bounds);
        release(gpu_lod_tree_.node_links);
        release(gpu_lod_tree_.page_frames);
        release(gpu_lod_tree_.page_to_chunk);
        release(gpu_lod_tree_.chunk_to_page);
        release(gpu_lod_tree_.page_age);
        gpu_lod_tree_ = {};

        if (lod_tree_meta_.buffer.buffer != VK_NULL_HANDLE) {
            lod_page_cache_.reset();
            lod_page_cache_model_ = nullptr;
            discardLodEngineResults(lod_upload_engine_.configure({}, nullptr),
                                    "LOD tree metadata storage released before upload completed");
            if (context_ != nullptr) {
                context_->destroyExternalBuffer(lod_tree_meta_.buffer);
            }
            lod_tree_meta_ = {};
            lod_engine_layout_ = {};
            lod_sink_model_ = nullptr;
        }
    }

    void VksplatViewportRenderer::detachSharedScratchBuffers() {
        stochastic_projection_cache_ = {};
        VkBuffer shared_buffer = VK_NULL_HANDLE;
        {
            std::lock_guard<std::mutex> scratch_lock(shared_scratch_.mutex);
            shared_buffer = shared_scratch_.imported_buffer.buffer;
        }
        if (shared_buffer == VK_NULL_HANDLE) {
            shared_scratch_.bound.store(false, std::memory_order_release);
            return;
        }
        renderer_.untrackExternalParent(shared_buffer);
        const auto detach = [shared_buffer](_VulkanBuffer& dev) {
            if (dev.buffer != shared_buffer || dev.allocation != VK_NULL_HANDLE) {
                return;
            }
            const char* const label = dev.label;
            dev = {};
            dev.label = label;
        };

#define DETACH_SHARED(name) detach(buffers_.name.deviceBuffer)
        DETACH_SHARED(tiles_touched);
        DETACH_SHARED(rect_tile_space);
        DETACH_SHARED(xy_vs);
        DETACH_SHARED(depths);
        DETACH_SHARED(inv_cov_vs_opacity);
        DETACH_SHARED(rgb);
        DETACH_SHARED(overlay_flags);
        DETACH_SHARED(primitive_depth_keys);
        DETACH_SHARED(primitive_sort_indices);
        DETACH_SHARED(tiles_touched_depth_ordered);
        DETACH_SHARED(visible_flags);
        DETACH_SHARED(visible_block_counts);
        DETACH_SHARED(visible_prefix);
        DETACH_SHARED(visible_count);
        DETACH_SHARED(visible_sort_dispatch_args);
        DETACH_SHARED(index_buffer_offset);
        DETACH_SHARED(sorting_keys_1);
        DETACH_SHARED(sorting_keys_2);
        DETACH_SHARED(sorting_gauss_idx_1);
        DETACH_SHARED(sorting_gauss_idx_2);
        DETACH_SHARED(tile_sort_count);
        DETACH_SHARED(tile_ranges);
        DETACH_SHARED(tile_batch_counts);
        DETACH_SHARED(tile_batch_offsets);
        DETACH_SHARED(tile_batch_dispatch_args);
        DETACH_SHARED(tile_batch_descriptors);
        DETACH_SHARED(tile_batch_pixel_state);
        DETACH_SHARED(tile_batch_n_contributors);
        DETACH_SHARED(pixel_state);
        DETACH_SHARED(pixel_depth);
        DETACH_SHARED(pixel_depth_weight);
        DETACH_SHARED(n_contributors);
        DETACH_SHARED(_cumsum_blockSums);
        DETACH_SHARED(_cumsum_blockSums2);
        DETACH_SHARED(_sorting_histogram);
        DETACH_SHARED(_sorting_histogram_cumsum);
        DETACH_SHARED(survivors);
        DETACH_SHARED(orig_ids);
#undef DETACH_SHARED

        buffers_.num_indices = 0;
        buffers_.is_unsorted_1 = true;
        shared_scratch_.bound.store(false, std::memory_order_release);
    }

    void VksplatViewportRenderer::releaseScratchOnIdle(const bool release_shared,
                                                       const bool allow_shared_reclaim) {
        cancelArenaHandoff();
        clearPendingSharedScratchTimings();
        if (release_shared) {
            // No training run shares this scratch any more, or its arena is rebuilt.
            resetPassiveHandoffWait();
            pending_group_scratch_bytes_ = 0;
        }
        if (shared_scratch_group_) {
            if (shared_scratch_group_->guard &&
                shared_scratch_group_->last_submitted_value != 0 &&
                render_complete_cuda_.handle() != nullptr) {
                shared_scratch_group_->guard->awaitVulkanRelease(
                    render_complete_cuda_.handle(),
                    shared_scratch_group_->last_submitted_value,
                    render_stream_);
            }
            shared_scratch_group_->guard.reset();
            shared_scratch_group_->last_submitted_value = 0;
            shared_scratch_group_->arena_generation = 0;
            shared_scratch_group_->turn_id = 0;
            shared_scratch_group_->submitted_count = 0;
            shared_scratch_group_->depth = 0;
        }
        std::lock_guard<std::mutex> readback_lock(readback_mutex_);
        if (context_ == nullptr) {
            return;
        }

        releasePrivateScratchBuffers();
        if (release_shared) {
            shared_scratch_.viewer_idle_reclaim_eligible.store(false, std::memory_order_release);
            releaseSharedScratchArena();
        } else if (allow_shared_reclaim) {
            shared_scratch_.viewer_idle_reclaim_eligible.store(true, std::memory_order_release);
        }
        drainRetiredScratchBuffers(false);
        reclaimCompletedFailedReadbackCells();
        releaseIdleReadbackStagingBuffersLocked();
        drainOutputImagePool(false, /*readback_mutex_held=*/true);
        trimOutputImagePoolIdle();
    }

    void VksplatViewportRenderer::markSharedScratchReclaimEligible() noexcept {
        if (shared_scratch_.block) {
            shared_scratch_.viewer_idle_reclaim_eligible.store(true, std::memory_order_release);
        }
    }

    bool VksplatViewportRenderer::prepareSharedScratchForArenaShrinkLocked(
        const std::shared_ptr<lfs::core::ExportableBlock>& block) {
        if (!shared_scratch_.block || shared_scratch_.block != block) {
            return false;
        }
        // Fail closed if the viewer currently holds shared-scratch buffer bindings;
        // buffers_ / renderer_ are viewer-thread owned and must never be mutated
        // from the training thread.
        if (shared_scratch_.bound.load(std::memory_order_acquire)) {
            return false;
        }
        // Defer boundary shrink while the user is actively orbiting so the next
        // navigation frame never stalls on synchronous VkDeviceMemory re-import
        // and vkQueueBindSparse.
        if (camera_navigating_atomic_.load(std::memory_order_acquire)) {
            return false;
        }

        // The arena has already waited on the external release semaphore. Keep
        // this independent timeline check as a fail-closed guard for callers
        // that reach the callback through a future boundary path.
        if (!renderTimelineValueRetired(last_submitted_render_value_.load(std::memory_order_acquire))) {
            return false;
        }

        if (shared_scratch_.imported_buffer.buffer != VK_NULL_HANDLE) {
            if (context_ == nullptr) {
                return false;
            }
            context_->destroyExternalBuffer(shared_scratch_.imported_buffer);
        }
        return true;
    }

    void VksplatViewportRenderer::releaseSharedScratchImportOnly() {
        detachSharedScratchBuffers();
        VulkanContext::ExternalBuffer old_import{};
        std::size_t prev_bytes = 0;
        {
            std::lock_guard<std::mutex> scratch_lock(shared_scratch_.mutex);
            old_import = std::move(shared_scratch_.imported_buffer);
            shared_scratch_.imported_buffer = {};
            prev_bytes = shared_scratch_.bytes.exchange(0, std::memory_order_acq_rel);
            shared_scratch_.block.reset();
            shared_scratch_.viewer_high_water_bytes.store(0, std::memory_order_release);
            shared_scratch_.viewer_idle_reclaim_eligible.store(false, std::memory_order_release);
            shared_scratch_.generation.store(0, std::memory_order_release);
            shared_scratch_.installed_in_training_arena = false;
        }
        if (old_import.buffer != VK_NULL_HANDLE) {
            retireSharedScratchBuffer(std::move(old_import));
        }
        if (prev_bytes != 0) {
            auto& profiler = lfs::diagnostics::VramProfiler::instance();
            profiler.clearScope("shared.scratch");
            profiler.setGauge("vram.audit.shared_scratch.capacity", 0.0);
            profiler.setGauge("vram.audit.shared_scratch.vksplat_view_bytes", 0.0);
            profiler.setSharedScratchBytes(0);
        }
    }

    void VksplatViewportRenderer::releaseSharedScratchArena() {
        // CUDA may still have an imported-timeline wait enqueued even after B3
        // detached the backing. Retire it before reset destroys the semaphore.
        if (auto* arena = lfs::core::GlobalArenaManager::instance().try_get_arena()) {
            arena->drain_external_release();
        }
        if (shared_scratch_.installed_in_training_arena && shared_scratch_.block) {
            lfs::core::GlobalArenaManager::instance().clear_external_backing(shared_scratch_.block->device_ptr);
        }
        releaseSharedScratchImportOnly();
    }

    void VksplatViewportRenderer::retireSharedScratchBuffer(VulkanContext::ExternalBuffer&& old) {
        if (old.buffer == VK_NULL_HANDLE || context_ == nullptr) {
            if (context_ != nullptr) {
                context_->destroyExternalBuffer(old);
            }
            old = {};
            return;
        }
        // last_submitted_render_value_ is the value the most recently submitted batch
        // signals; that batch is the last one that could reference this buffer
        // (the current frame rebinds to the new import before recording). When no
        // frame has been submitted, the buffer was never seen by the GPU.
        if (render_complete_timeline_ == VK_NULL_HANDLE || last_submitted_render_value_ == 0) {
            context_->destroyExternalBuffer(old);
            old = {};
            return;
        }
        retired_scratch_buffers_.emplace_back(last_submitted_render_value_, std::move(old));
        old = {};
    }

    bool VksplatViewportRenderer::renderTimelineValueRetired(const std::uint64_t value) {
        if (value == 0 || render_complete_timeline_ == VK_NULL_HANDLE) {
            return true;
        }
        try {
            return renderer_.timelineValueComplete(render_complete_timeline_, value);
        } catch (const std::exception& e) {
            if (context_)
                context_->noteFailure(e);
            return false;
        }
    }

    void VksplatViewportRenderer::drainRetiredScratchBuffers(bool force) {
        if (retired_scratch_buffers_.empty() && retired_input_storages_.empty() &&
            retired_private_scratch_buffers_.empty()) {
            return;
        }
        auto retired = [&](std::uint64_t value) {
            return force || renderTimelineValueRetired(value);
        };
        if (context_ != nullptr) {
            auto it = retired_scratch_buffers_.begin();
            while (it != retired_scratch_buffers_.end()) {
                if (retired(it->first)) {
                    context_->destroyExternalBuffer(it->second);
                    it = retired_scratch_buffers_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        auto private_it = retired_private_scratch_buffers_.begin();
        while (private_it != retired_private_scratch_buffers_.end()) {
            if (retired(private_it->first)) {
                // Timeline-retired (or force post-idle): skip destroyBuffer's waitForPendingBatch.
                renderer_.destroyBufferRetired(private_it->second);
                private_it = retired_private_scratch_buffers_.erase(private_it);
            } else {
                ++private_it;
            }
        }
        auto storage_it = retired_input_storages_.begin();
        while (storage_it != retired_input_storages_.end()) {
            if (retired(storage_it->first)) {
                storage_it = retired_input_storages_.erase(storage_it);
            } else {
                ++storage_it;
            }
        }
    }

    void VksplatViewportRenderer::reclaimCompletedFailedReadbackCells() const {
        if (context_ == nullptr || readback_timeline_ == VK_NULL_HANDLE) {
            return;
        }
        std::uint64_t current = 0;
        if (vkGetSemaphoreCounterValue(context_->device(), readback_timeline_, &current) !=
            VK_SUCCESS) {
            return;
        }
        struct Ctx {
            std::uint64_t current = 0;
        } ctx{current};
        readback_ring_.reclaimFailedIf(
            [](const std::uint64_t ticket, void* raw) -> bool {
                const auto* c = static_cast<const Ctx*>(raw);
                return ticket != 0 && c->current >= ticket;
            },
            &ctx);
    }

    void VksplatViewportRenderer::drainOutputImagePool(const bool force,
                                                       const bool readback_mutex_held) {
        if (context_ == nullptr) {
            return;
        }
        if (!force) {
            if (readback_mutex_held) {
                reclaimCompletedFailedReadbackCells();
            } else {
                std::lock_guard<std::mutex> lock(readback_mutex_);
                reclaimCompletedFailedReadbackCells();
            }
        }
        const auto destroy_fn = [this](VulkanContext::ExternalImage& image) {
            context_->destroyExternalImage(image);
        };
        // Pool pin (#1574): AND "no non-Free ticket sources this image".
        // Mapping (not a deviation): consumer_pred is called with the consumer
        // frame serial, not acquisition_serial, so we pin by VkImage handle —
        // which is 1:1 with an acquisition while the entry is Retired. Intent
        // remains "no pool free while a ticket references the image."
        // Never re-lock readback_mutex_ when the caller already holds it.
        auto producer_pred = [this, readback_mutex_held](const VulkanContext::ExternalImage& image,
                                                         const std::uint64_t value) {
            if (!renderTimelineValueRetired(value)) {
                return false;
            }
            if (readback_mutex_held) {
                return !readback_ring_.hasOutstandingForImage(image.image);
            }
            std::lock_guard<std::mutex> lock(readback_mutex_);
            return !readback_ring_.hasOutstandingForImage(image.image);
        };
        const std::uint64_t retired_serial = context_->retiredFrameSubmitSerial();
        auto consumer_pred = [retired_serial](const std::uint64_t serial) {
            return serial <= retired_serial;
        };
        output_pool_.drain(force, producer_pred, consumer_pred, destroy_fn);
    }

    void VksplatViewportRenderer::trimOutputImagePoolAged() {
        if (context_ == nullptr) {
            return;
        }
        const auto destroy_fn = [this](VulkanContext::ExternalImage& image) {
            context_->destroyExternalImage(image);
        };
        output_pool_.trimAged(destroy_fn);
    }

    void VksplatViewportRenderer::trimOutputImagePoolIdle() {
        if (context_ == nullptr) {
            return;
        }
        const auto destroy_fn = [this](VulkanContext::ExternalImage& image) {
            context_->destroyExternalImage(image);
        };
        output_pool_.trimIdle(destroy_fn);
    }

    void VksplatViewportRenderer::clampOrphanedInputRetirements() {
        // prepareInputs/overlay key a retirement to the frame's predicted
        // completion value before the submit is confirmed. If the frame fails or
        // returns before signalling that value, the entry would only be reclaimed
        // once a later frame's monotonic timeline happens to pass it — and never,
        // under a persistent-failure storm. Clamp any entry past the last
        // confirmed value down to it: the unsubmitted batch never read those
        // storages, so reclaiming them when the last real frame completes is safe.
        for (auto& entry : retired_input_storages_) {
            if (entry.first > last_submitted_render_value_) {
                entry.first = last_submitted_render_value_;
            }
        }
    }

    std::expected<VksplatViewportRenderer::OverlayBindingViews, std::string>
    VksplatViewportRenderer::uploadOverlayBindings(
        VulkanContext& context,
        const lfs::rendering::ViewportRenderRequest& request,
        const std::size_t num_splats,
        const std::size_t ring_slot,
        const OutputSlot output_slot,
        const std::span<const float> custom_tail) {
        if (num_splats == 0) {
            return std::unexpected("VkSplat overlay bindings cannot bind an empty model");
        }
        if (!context.externalMemoryInteropEnabled()) {
            return std::unexpected("VkSplat overlay bindings require CUDA/Vulkan external-memory interop");
        }
        LFS_VK_DEBUG_ASSERT(
            ring_slot < cuda_overlays_.size(),
            "VkSplat overlay ring slot must be in range before upload (ring_slot={}, ring_size={}, splats={})",
            ring_slot,
            cuda_overlays_.size(),
            num_splats);
        // Keep overlay uploads on the current stream. Selection/preview masks
        // can be produced by foreign CUDA streams; the legacy default stream
        // preserves ordering for the current interop handoff without the
        // selection flicker seen with a detached upload stream.
        auto& slot = cuda_overlays_[ring_slot];

        // Gate on both tensor presence and the host non-empty selection flag from
        // the same request snapshot. A stale all-zero mask must not pin the slow
        // overlay raster path; preview/cursor still engage via preview_enabled /
        // cursor.enabled independently of has_selection.
        const bool selection_enabled =
            !request.overlay.cursor.saturation_preview &&
            request.overlay.has_selection &&
            hasOverlayTensor(request.overlay.emphasis.mask, num_splats);
        const bool preview_enabled =
            !request.overlay.cursor.saturation_preview &&
            hasOverlayTensor(request.overlay.emphasis.transient_mask.mask, num_splats);
        const bool transform_indices_enabled = hasTransformIndices(request.scene.transform_indices, num_splats);

        // Compare/split view and hidden nodes of a consolidated model restrict which
        // scene nodes may draw via request.scene.node_visibility_mask. Without
        // per-splat indices every splat belongs to node 0. The node_mask buffer
        // carries emphasis and culling in separate bits.
        const auto& node_visibility_mask = request.scene.node_visibility_mask;
        const bool node_visibility_restricts =
            std::any_of(node_visibility_mask.begin(), node_visibility_mask.end(),
                        [](const bool visible) { return !visible; });
        const auto& emphasized_node_mask = request.overlay.emphasis.emphasized_node_mask;
        static const std::vector<bool> kNoCulling;
        const std::vector<bool>& culling_node_mask = node_visibility_restricts ? node_visibility_mask : kNoCulling;
        const std::size_t node_mask_count = std::max(emphasized_node_mask.size(), culling_node_mask.size());

        // Whether the forward rasterizer must run the overlay/selection path.
        // Projection-only filters such as crop/use, depth hide, and split-view
        // node visibility still run in executeProjectionForward, but they do
        // not need the per-pixel overlay shader unless they visibly dim or draw
        // selection/marker/color overlays.
        const auto& emphasis = request.overlay.emphasis;
        const bool crop_dims =
            request.filters.crop_region.has_value() && request.filters.crop_region->desaturate;
        const bool ellipsoid_dims =
            request.filters.ellipsoid_region.has_value() && request.filters.ellipsoid_region->desaturate;
        const bool polygon_dims =
            std::any_of(request.filters.crop_polygon_regions.begin(), request.filters.crop_polygon_regions.end(),
                        [](const auto& polygon) { return polygon.desaturate; });
        // A depth filter that does not hide dims what lies outside it; the dimming is
        // applied by the overlay shader, so that path has to run.
        const bool view_volume_dims =
            request.filters.view_volume.has_value() && !request.filters.cull_outside_view_volume;
        const bool raster_overlays_active =
            selection_enabled ||
            preview_enabled ||
            crop_dims ||
            ellipsoid_dims ||
            polygon_dims ||
            view_volume_dims ||
            emphasis.dim_non_emphasized ||
            emphasis.focused_gaussian_id >= 0 ||
            request.overlay.cursor.enabled ||
            request.overlay.markers.show_rings ||
            request.overlay.markers.show_center_markers;

        // Only reserve the per-gaussian mask regions when their feature is active.
        // The compose shader reads selection_mask/preview_mask solely under the
        // matching selection flag (alphablend_shader.slang), and the C++ upload is
        // likewise gated below — so when nothing is selected these collapse to a few
        // bytes instead of num_splats × ring-slots (~30 MiB at 5M splats).
        const std::size_t selection_mask_region_bytes =
            alignUp(selection_enabled ? num_splats : std::size_t{1}, 4);
        const std::size_t preview_mask_region_bytes =
            alignUp(preview_enabled ? num_splats : std::size_t{1}, 4);
        const std::size_t color_region_bytes =
            lfs::rendering::kSelectionColorTableCount * 4 * sizeof(float);
        const std::size_t transform_region_bytes =
            std::max<std::size_t>(transform_indices_enabled ? num_splats * sizeof(std::int32_t)
                                                            : sizeof(std::int32_t),
                                  sizeof(std::int32_t));
        const std::size_t node_mask_region_bytes =
            alignUp(std::max<std::size_t>(node_mask_count, 1), 4);
        const std::size_t overlay_params_region_bytes =
            (static_cast<std::size_t>(ParamCount) * 4 + custom_tail.size()) * sizeof(float);
        const std::size_t model_transforms_region_bytes =
            modelTransformCount(request.scene.model_transforms) * 16 * sizeof(float);
        std::array<std::size_t, kOverlayRegionCount> region_bytes{};
        region_bytes[OverlaySelectionMask] = selection_mask_region_bytes;
        region_bytes[OverlayPreviewMask] = preview_mask_region_bytes;
        region_bytes[OverlaySelectionColors] = color_region_bytes;
        region_bytes[OverlayTransformIndices] = transform_region_bytes;
        region_bytes[OverlayNodeMask] = node_mask_region_bytes;
        region_bytes[OverlayParams] = overlay_params_region_bytes;
        region_bytes[OverlayModelTransforms] = model_transforms_region_bytes;
        std::array<std::size_t, kOverlayRegionCount> region_offset{};
        const std::size_t total_bytes = layoutRegions(region_bytes, region_offset, kRegionAlignment);
        const bool overlay_buffer_reallocated =
            slot.buffer.buffer == VK_NULL_HANDLE || slot.buffer.size < total_bytes;
        const auto previous_region_offset = slot.region_offset;
        const auto previous_region_bytes = slot.region_bytes;

        {
            LOG_TIMER("uploadOverlayBindings.ensure_buffer");
            if (auto ok = ensureCudaInteropBuffer(context,
                                                  slot.block,
                                                  slot.buffer,
                                                  total_bytes,
                                                  "vulkan.vksplat.overlay_bindings",
                                                  std::format("ring{}.overlay_bindings", ring_slot),
                                                  "overlay bindings");
                !ok) {
                return std::unexpected(ok.error());
            }
        }
        slot.region_offset = region_offset;
        slot.region_bytes = region_bytes;
        const auto region_storage_changed = [&](const std::size_t region) {
            return overlay_buffer_reallocated ||
                   previous_region_offset[region] != region_offset[region] ||
                   previous_region_bytes[region] != region_bytes[region];
        };
        if (region_storage_changed(OverlaySelectionColors)) {
            slot.color_table_uploaded = false;
        }
        if (region_storage_changed(OverlayTransformIndices)) {
            slot.transform_indices_uploaded = false;
        }
        if (region_storage_changed(OverlayNodeMask)) {
            slot.node_mask_uploaded = false;
        }
        if (region_storage_changed(OverlayParams)) {
            slot.overlay_params_uploaded = false;
        }
        if (region_storage_changed(OverlayModelTransforms)) {
            slot.model_transforms_uploaded = false;
        }

        {
            LOG_TIMER("uploadOverlayBindings.prepare_sources");
            if (selection_enabled) {
                LOG_TIMER("uploadOverlayBindings.prepare_sources.selection_mask");
                auto prepared = prepareOverlayMaskTensor(*request.overlay.emphasis.mask, num_splats, "selection");
                if (!prepared) {
                    return std::unexpected(prepared.error());
                }
                slot.selection_source = std::move(*prepared);
            } else {
                slot.selection_source = {};
            }
            if (preview_enabled) {
                LOG_TIMER("uploadOverlayBindings.prepare_sources.preview_mask");
                auto prepared = prepareOverlayMaskTensor(*request.overlay.emphasis.transient_mask.mask,
                                                         num_splats,
                                                         "preview selection");
                if (!prepared) {
                    return std::unexpected(prepared.error());
                }
                slot.preview_source = std::move(*prepared);
            } else {
                slot.preview_source = {};
            }
            // Palette is constant across most lasso-drag frames; rebuilding the
            // 1 KB CUDA tensor cost ~5 ms (CPU alloc + H2D + sync). Skip on hit.
            // GPU-side region is refreshed only when the bytes or target storage
            // changed.
            const bool color_table_cache_hit =
                !slot.color_table_upload_cpu.empty() &&
                slot.cached_color_palette == request.overlay.selection_colors;
            if (!color_table_cache_hit) {
                LOG_TIMER("uploadOverlayBindings.prepare_sources.color_table");
                stageSelectionColorTableCpu(slot.color_table_upload_cpu, request.overlay);
                slot.cached_color_palette = request.overlay.selection_colors;
                slot.color_table_uploaded = false;
            }
            if (transform_indices_enabled) {
                LOG_TIMER("uploadOverlayBindings.prepare_sources.transform_indices");
                auto transform_indices = prepareTransformIndicesTensor(request.scene.transform_indices, num_splats);
                if (!transform_indices) {
                    return std::unexpected(transform_indices.error());
                }
                const bool transform_indices_cache_hit =
                    slot.transform_indices_source.is_valid() &&
                    slot.cached_transform_indices_ptr == transform_indices->data_ptr() &&
                    slot.cached_transform_indices_bytes == transform_indices->bytes();
                slot.transform_indices_source = std::move(*transform_indices);
                if (!transform_indices_cache_hit) {
                    slot.cached_transform_indices_ptr = slot.transform_indices_source.data_ptr();
                    slot.cached_transform_indices_bytes = slot.transform_indices_source.bytes();
                    slot.transform_indices_uploaded = false;
                }
            } else {
                slot.transform_indices_source = {};
                slot.cached_transform_indices_ptr = nullptr;
                slot.cached_transform_indices_bytes = 0;
                slot.transform_indices_uploaded = true;
            }
            // Same caching pattern as color_table: the emphasized-node mask only
            // changes when the user selects a different scene-tree node. During
            // a lasso drag it is constant, but rebuilding the staging tensor +
            // H2D copy was costing ~6.5 ms/frame.
            const bool node_mask_cache_hit =
                !slot.node_mask_upload_cpu.empty() &&
                slot.cached_node_mask_output_slot == output_slot &&
                slot.cached_emphasized_node_mask == emphasized_node_mask &&
                slot.cached_culling_node_mask == culling_node_mask;
            if (!node_mask_cache_hit) {
                LOG_TIMER("uploadOverlayBindings.prepare_sources.node_mask");
                stageForwardNodeMaskCpu(slot.node_mask_upload_cpu,
                                        emphasized_node_mask,
                                        culling_node_mask,
                                        slot.region_bytes[OverlayNodeMask]);
                slot.cached_emphasized_node_mask = emphasized_node_mask;
                slot.cached_culling_node_mask = culling_node_mask;
                slot.cached_node_mask_output_slot = output_slot;
                slot.node_mask_uploaded = false;
            }
            {
                // Output-bytes fingerprint cache. The CPU build is sub-µs; the
                // former ~6 ms cost was entirely the .to(Device::CUDA) sync.
                LOG_TIMER("uploadOverlayBindings.prepare_sources.overlay_params");
                auto overlay_params_cpu = buildOverlayParamsCpuFloats(
                    request,
                    selection_enabled,
                    preview_enabled,
                    transform_indices_enabled,
                    node_mask_count,
                    node_visibility_restricts);
                if (!overlay_params_cpu) {
                    return std::unexpected(overlay_params_cpu.error());
                }
                overlay_params_cpu->insert(overlay_params_cpu->end(), custom_tail.begin(), custom_tail.end());
                const bool overlay_params_cache_hit =
                    slot.cached_overlay_params_cpu == *overlay_params_cpu;
                if (!overlay_params_cache_hit) {
                    slot.cached_overlay_params_cpu = std::move(*overlay_params_cpu);
                    slot.overlay_params_upload_cpu = slot.cached_overlay_params_cpu;
                    slot.overlay_params_uploaded = false;
                }
            }
            {
                // Same output-bytes fingerprint pattern as overlay_params.
                LOG_TIMER("uploadOverlayBindings.prepare_sources.model_transforms");
                auto model_transforms_cpu =
                    buildModelTransformsCpuFloats(request.scene.model_transforms,
                                                  &request.scene.node_active_sh_degrees);
                if (!model_transforms_cpu) {
                    return std::unexpected(model_transforms_cpu.error());
                }
                const bool model_transforms_cache_hit =
                    slot.cached_model_transforms_cpu == *model_transforms_cpu;
                if (!model_transforms_cache_hit) {
                    slot.cached_model_transforms_cpu = std::move(*model_transforms_cpu);
                    slot.model_transforms_upload_cpu = slot.cached_model_transforms_cpu;
                    slot.model_transforms_uploaded = false;
                }
            }
        }

        // Upload on the render stream; bridge from whichever stream wrote the
        // overlay sources with explicit event edges.
        const cudaStream_t stream = render_stream_;
        if (selection_enabled) {
            slot.selection_source.sync_to_stream(stream);
        } else if (preview_enabled) {
            slot.preview_source.sync_to_stream(stream);
        }

        {
            LOG_TIMER("uploadOverlayBindings.copy_to_interop");
            if (selection_enabled) {
                LOG_TIMER("uploadOverlayBindings.copy_to_interop.selection_mask");
                if (auto ok = copyTensorToBlockRegion(slot.block,
                                                      slot.copy_keep_alive,
                                                      slot.selection_source,
                                                      num_splats,
                                                      slot.region_offset[OverlaySelectionMask],
                                                      stream,
                                                      "selection mask");
                    !ok) {
                    return std::unexpected(ok.error());
                }
            }
            if (preview_enabled) {
                LOG_TIMER("uploadOverlayBindings.copy_to_interop.preview_mask");
                if (auto ok = copyTensorToBlockRegion(slot.block,
                                                      slot.copy_keep_alive,
                                                      slot.preview_source,
                                                      num_splats,
                                                      slot.region_offset[OverlayPreviewMask],
                                                      stream,
                                                      "preview selection mask");
                    !ok) {
                    return std::unexpected(ok.error());
                }
            }
            {
                LOG_TIMER("uploadOverlayBindings.copy_to_interop.color_table");
                if (!slot.color_table_uploaded) {
                    if (auto ok = copyHostFloatsToInteropRegion(slot.block,
                                                                slot.color_table_upload_cpu,
                                                                slot.region_bytes[OverlaySelectionColors],
                                                                slot.region_offset[OverlaySelectionColors],
                                                                stream,
                                                                "selection color table");
                        !ok) {
                        return std::unexpected(ok.error());
                    }
                    slot.color_table_uploaded = true;
                }
            }
            if (transform_indices_enabled && !slot.transform_indices_uploaded) {
                LOG_TIMER("uploadOverlayBindings.copy_to_interop.transform_indices");
                if (auto ok = copyTensorToBlockRegion(slot.block,
                                                      slot.copy_keep_alive,
                                                      slot.transform_indices_source,
                                                      slot.region_bytes[OverlayTransformIndices],
                                                      slot.region_offset[OverlayTransformIndices],
                                                      stream,
                                                      "transform-index");
                    !ok) {
                    return std::unexpected(ok.error());
                }
                slot.transform_indices_uploaded = true;
            }
            {
                LOG_TIMER("uploadOverlayBindings.copy_to_interop.node_mask");
                if (!slot.node_mask_uploaded) {
                    if (auto ok = copyHostBytesToInteropRegion(slot.block,
                                                               slot.node_mask_upload_cpu,
                                                               slot.region_bytes[OverlayNodeMask],
                                                               slot.region_offset[OverlayNodeMask],
                                                               stream,
                                                               "node mask");
                        !ok) {
                        return std::unexpected(ok.error());
                    }
                    slot.node_mask_uploaded = true;
                }
            }
            {
                LOG_TIMER("uploadOverlayBindings.copy_to_interop.overlay_params");
                if (!slot.overlay_params_uploaded) {
                    if (auto ok = copyHostFloatsToInteropRegion(slot.block,
                                                                slot.overlay_params_upload_cpu,
                                                                slot.region_bytes[OverlayParams],
                                                                slot.region_offset[OverlayParams],
                                                                stream,
                                                                "overlay parameter");
                        !ok) {
                        return std::unexpected(ok.error());
                    }
                    slot.overlay_params_uploaded = true;
                }
            }
            {
                LOG_TIMER("uploadOverlayBindings.copy_to_interop.model_transforms");
                if (!slot.model_transforms_uploaded) {
                    if (auto ok = copyHostFloatsToInteropRegion(slot.block,
                                                                slot.model_transforms_upload_cpu,
                                                                slot.region_bytes[OverlayModelTransforms],
                                                                slot.region_offset[OverlayModelTransforms],
                                                                stream,
                                                                "model transform");
                        !ok) {
                        return std::unexpected(ok.error());
                    }
                    slot.model_transforms_uploaded = true;
                }
            }
        }

        {
            LOG_TIMER("uploadOverlayBindings.signal_timeline");
            auto& timeline = overlay_upload_timelines_[ring_slot];
            const std::uint64_t signal_value = ++timeline.value;
            if (!timeline.cuda_semaphore.cudaSignal(signal_value, stream)) {
                return std::unexpected(std::format("VkSplat overlay binding upload signal failed: {}",
                                                   timeline.cuda_semaphore.lastError()));
            }
            renderer_.addTimelineWait(timeline.vk_semaphore.semaphore,
                                      signal_value,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }

        const auto view = [&](const std::size_t region) {
            return makeRegionView(slot.buffer, slot.region_offset[region], slot.region_bytes[region]);
        };
        return OverlayBindingViews{
            .selection_mask = view(OverlaySelectionMask),
            .preview_mask = view(OverlayPreviewMask),
            .selection_colors = view(OverlaySelectionColors),
            .transform_indices = view(OverlayTransformIndices),
            .node_mask = view(OverlayNodeMask),
            .overlay_params = view(OverlayParams),
            .model_transforms = view(OverlayModelTransforms),
            .raster_overlays_active = raster_overlays_active,
        };
    }

    void VksplatViewportRenderer::startBackgroundPrewarm(VulkanContext& context) {
        const auto device = context.device();
        if (initialized_ || prewarm_started_ || !device ||
            context.rendererTerminalState() != RendererTerminalState::Running)
            return;

        prewarm_started_ = true;
        prewarm_device_ = device;
        try {
            // Snapshot on the owner thread. No worker borrows the context or its live cache.
            prewarm_thread_ = std::jthread(
                [this, device, physical_device = context.physicalDevice(), paths = makeVkSplatSpirvPaths(),
                 seed = VulkanGSRenderer::snapshotPipelineCache(device, context.pipelineCache())](std::stop_token stop) {
                    try {
                        auto cache = VulkanGSRenderer::prewarmPipelineCache(device, paths, stop, physical_device, seed);
                        if (!cache)
                            return;
                        const auto release = ScopeExit([&] {
                            if (cache)
                                vkDestroyPipelineCache(device, cache, nullptr);
                        });
                        const std::lock_guard lock(prewarm_mutex_);
                        prewarmed_cache_ = std::exchange(cache, VK_NULL_HANDLE);
                    } catch (const std::exception& e) {
                        LOG_WARN("VkSplat pipeline prewarm failed: {}", e.what());
                    } catch (...) {
                        LOG_WARN("VkSplat pipeline prewarm failed with an unknown error");
                    }
                });
        } catch (const std::exception& e) {
            prewarm_device_ = VK_NULL_HANDLE;
            LOG_WARN("Could not start VkSplat pipeline prewarm: {}", e.what());
        }
    }

    void VksplatViewportRenderer::finishBackgroundPrewarm(VulkanContext* destination) {
        if (!prewarm_thread_.joinable())
            return;
        const bool adopt = destination && destination->device() == prewarm_device_ && destination->pipelineCache();
        if (!adopt)
            prewarm_thread_.request_stop();
        prewarm_thread_.join();

        const std::lock_guard lock(prewarm_mutex_);
        const auto cache = std::exchange(prewarmed_cache_, VK_NULL_HANDLE);
        const auto device = std::exchange(prewarm_device_, VK_NULL_HANDLE);
        if (!cache)
            return;
        const auto release = ScopeExit([&] { vkDestroyPipelineCache(device, cache, nullptr); });
        if (adopt) {
            const auto result = vkMergePipelineCaches(device, destination->pipelineCache(), 1, &cache);
            if (result != VK_SUCCESS)
                LOG_WARN("VkSplat prewarm cache merge failed ({})", static_cast<int>(result));
        }
    }

    std::expected<void, std::string> VksplatViewportRenderer::ensureInitialized(VulkanContext& context) {
        if (context_ != nullptr && context_ != &context) {
            reset();
        }
        context_ = &context;
        if (context.rendererTerminalState() != RendererTerminalState::Running)
            return std::unexpected("renderer is unavailable after a GPU failure; restart LichtFeld Studio");
        if (initialized_) {
            return {};
        }
        // Mark provisional ownership so reset() tears down the renderer as well as every timeline
        // created before a later initialization step fails. Without this rollback, retry overwrote
        // live CUDA imports/Vulkan handles while initialized_ remained false.
        initialized_ = true;
        // The programs shown while nothing drew have no set yet.
        bool initialization_committed = false;
        auto rollback = ScopeExit([&]() {
            if (initialization_committed) {
                return;
            }
            try {
                reset();
            } catch (const std::exception& error) {
                LOG_ERROR("VkSplat initialization rollback failed: {}", error.what());
            } catch (...) {
                LOG_ERROR("VkSplat initialization rollback failed with an unknown error");
            }
        });
        try {
            if (!render_stream_) {
                const cudaError_t status =
                    cudaStreamCreateWithFlags(&render_stream_, cudaStreamNonBlocking);
                if (status != cudaSuccess) {
                    return std::unexpected(std::format(
                        "VkSplat render stream creation failed: {} ({})",
                        cudaGetErrorName(status),
                        cudaGetErrorString(status)));
                }
            }
            // Submit the splat dispatch chain on the dedicated async-compute queue
            // when the device exposes one (NVIDIA family 2, AMD family 1, etc.). The
            // existing per-frame timeline-semaphore wait that gates the swapchain pass
            // on the rasterizer's output already provides cross-queue ordering, so
            // graphics-queue work (RmlUi, viewport overlays) can overlap the splat
            // compute pass with no additional synchronization.
            const bool use_async_compute = context.hasDedicatedComputeQueue();
            finishBackgroundPrewarm(&context);
            renderer_.initializeExternal(makeVkSplatSpirvPaths(),
                                         context.instance(),
                                         context.physicalDevice(),
                                         context.device(),
                                         use_async_compute ? context.computeQueue()
                                                           : context.graphicsQueue(),
                                         use_async_compute ? context.computeQueueFamily()
                                                           : context.graphicsQueueFamily(),
                                         context.allocator(),
                                         context.pipelineCache(),
                                         context.hasConditionalRendering(),
                                         context.vkCmdBeginConditionalRendering(),
                                         context.vkCmdEndConditionalRendering());
            context.flushPipelineCache();
            renderer_.assignBufferLabels(buffers_);
            renderer_.setCpuTimerCallback([](const std::string_view name, const double ms) {
                LOG_PERF("{} took {:.2f}ms", name, ms);
            });
            renderer_.addTimerCallback([this](const std::vector<std::pair<size_t, double>>& updates) {
                for (size_t stage = 0; stage < updates.size() && stage < PerfTimer::stage_count(); ++stage) {
                    const auto [count, seconds] = updates[stage];
                    if (count == 0)
                        continue;
                    LOG_PERF("vksplat.gpu.{} took {:.3f}ms count={}",
                             PerfTimer::stage_name(stage),
                             seconds * 1000.0,
                             count);
                }
                const auto [signal_sem, signal_val] = renderer_.activeTimerCallbackSignal();
                const VkSemaphore retire_sem = renderer_.bufferRetireTimeline();
                if (signal_sem == VK_NULL_HANDLE || signal_val == 0 ||
                    (signal_sem != render_complete_timeline_ && signal_sem != retire_sem)) {
                    return;
                }
                std::optional<PendingSharedScratchTiming> matched_timing;
                std::size_t write_offset = 0;
                for (std::size_t i = 0; i < pending_timing_count_; ++i) {
                    const auto entry =
                        pending_shared_scratch_timings_[(pending_timing_head_ + i) % kPendingTimingCapacity];
                    if (entry.signal_semaphore == signal_sem && entry.completion_value <= signal_val) {
                        if (entry.completion_value == signal_val) {
                            matched_timing = entry;
                        }
                        continue;
                    }
                    pending_shared_scratch_timings_[(pending_timing_head_ + write_offset) % kPendingTimingCapacity] =
                        entry;
                    ++write_offset;
                }
                pending_timing_count_ = write_offset;
                if (pending_timing_count_ == 0) {
                    pending_timing_head_ = 0;
                }
                if (matched_timing.has_value()) {
                    double batch_ms = 0.0;
                    if (updates.size() > static_cast<size_t>(PerfTimer::ViewportFrame) &&
                        updates[PerfTimer::ViewportFrame].first > 0) {
                        batch_ms = updates[PerfTimer::ViewportFrame].second * 1000.0;
                    } else {
                        for (size_t stage = 0; stage < updates.size() && stage < PerfTimer::stage_count(); ++stage) {
                            if (stage == static_cast<size_t>(PerfTimer::ViewportFrame) || updates[stage].first == 0) {
                                continue;
                            }
                            batch_ms += updates[stage].second * 1000.0;
                        }
                    }
                    if (active_timing_turn_id_ != matched_timing->turn_id) {
                        active_timing_turn_id_ = matched_timing->turn_id;
                        active_timing_turn_ms_ = 0.0;
                    }
                    active_timing_turn_ms_ += batch_ms;
                    if (matched_timing->is_turn_final) {
                        const double total_turn_ms = active_timing_turn_ms_;
                        active_timing_turn_id_ = 0;
                        active_timing_turn_ms_ = 0.0;
                        if (total_turn_ms > 0.0) {
                            if (auto* arena = lfs::core::GlobalArenaManager::instance().try_get_arena()) {
                                arena->record_viewer_gpu_time(total_turn_ms, matched_timing->arena_generation);
                            }
                        }
                    }
                }
            });

            // Exportable so CUDA (the trainer's release-fence wait) can consume
            // the same monotonic counter Vulkan signals at batch completion.
            if (!context.createExternalTimelineSemaphore(0,
                                                         render_complete_external_,
                                                         "vulkan.vksplat.render_complete_semaphore")) {
                return std::unexpected(std::format(
                    "VkSplat render completion timeline creation failed: {}",
                    context.lastError()));
            }
            render_complete_timeline_ = render_complete_external_.semaphore;
            const auto completion_handle =
                context.releaseExternalSemaphoreNativeHandle(render_complete_external_);
            if (!VulkanContext::externalNativeHandleValid(completion_handle)) {
                context.destroyExternalSemaphore(render_complete_external_);
                render_complete_timeline_ = VK_NULL_HANDLE;
                return std::unexpected("VkSplat render completion timeline export failed");
            }
            lfs::rendering::CudaVulkanExternalSemaphoreImport completion_import{};
            completion_import.semaphore_handle = completion_handle;
            completion_import.initial_value = render_complete_external_.initial_value;
            if (!render_complete_cuda_.init(completion_import)) {
                std::string err = render_complete_cuda_.lastError();
                context.destroyExternalSemaphore(render_complete_external_);
                render_complete_timeline_ = VK_NULL_HANDLE;
                return std::unexpected(std::format(
                    "VkSplat render completion timeline CUDA import failed: {}", err));
            }
            context.setDebugObjectName(VK_OBJECT_TYPE_SEMAPHORE,
                                       render_complete_timeline_,
                                       "interop.timeline.render");
            VkSemaphoreTypeCreateInfo vulkan_timeline_type{};
            vulkan_timeline_type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
            vulkan_timeline_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            vulkan_timeline_type.initialValue = 0;
            VkSemaphoreCreateInfo vulkan_timeline_info{};
            vulkan_timeline_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            vulkan_timeline_info.pNext = &vulkan_timeline_type;
            const VkResult vulkan_timeline_result =
                vkCreateSemaphore(context.device(),
                                  &vulkan_timeline_info,
                                  nullptr,
                                  &vulkan_render_complete_timeline_);
            if (vulkan_timeline_result != VK_SUCCESS) {
                return std::unexpected(vkError(
                    "vkCreateSemaphore(VkSplat Vulkan render completion timeline)",
                    vulkan_timeline_result));
            }
            context.setDebugObjectName(VK_OBJECT_TYPE_SEMAPHORE,
                                       vulkan_render_complete_timeline_,
                                       "vksplat.timeline.render.vulkan");
            last_submitted_render_value_ = 0;
        } catch (const std::exception& e) {
            if (context_)
                context_->noteFailure(e);
            return std::unexpected(std::format("VkSplat initialization failed: {}", e.what()));
        }

        for (std::size_t slot = 0; slot < upload_timelines_.size(); ++slot) {
            const auto result = upload_timelines_[slot].initialize(
                context,
                "VkSplat upload timeline semaphore",
                std::format("interop.timeline.upload[{}]", slot));
            if (!result) {
                return result;
            }
        }
        for (std::size_t slot = 0; slot < overlay_upload_timelines_.size(); ++slot) {
            const auto result = overlay_upload_timelines_[slot].initialize(
                context,
                "VkSplat overlay upload timeline semaphore",
                std::format("interop.timeline.overlay[{}]", slot));
            if (!result) {
                return result;
            }
        }
        if (const auto result = lod_engine_timeline_.initialize(
                context,
                "VkSplat LOD upload engine timeline semaphore",
                "interop.timeline.lod_engine");
            !result) {
            return result;
        }
        if (const auto result = selection_query_timeline_.initialize(
                context,
                "VkSplat selection query timeline semaphore",
                "interop.timeline.selection_query");
            !result) {
            return result;
        }

        initialization_committed = true;
        return {};
    }

    lfs::Result<std::uint64_t>
    VksplatViewportRenderer::nextRenderCompletionValue(const std::string_view pass) const {
        if (render_complete_timeline_ == VK_NULL_HANDLE ||
            vulkan_render_complete_timeline_ == VK_NULL_HANDLE) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = std::format(
                    "VkSplat {} cannot choose a completion value without both render timelines "
                    "(external_timeline={:#x}, vulkan_timeline={:#x}, last_submitted_value={})",
                    pass,
                    vkHandleValue(render_complete_timeline_),
                    vkHandleValue(vulkan_render_complete_timeline_),
                    last_submitted_render_value_.load(std::memory_order_acquire)),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        if (last_submitted_render_value_.load(std::memory_order_acquire) ==
            std::numeric_limits<std::uint64_t>::max()) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::ResourceExhausted,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = std::format(
                    "VkSplat {} completion timeline exhausted uint64 values "
                    "(timeline={:#x}, last_submitted_value={}, uint64_max={})",
                    pass,
                    vkHandleValue(render_complete_timeline_),
                    last_submitted_render_value_.load(std::memory_order_acquire),
                    std::numeric_limits<std::uint64_t>::max()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        // Failed recording leaves last_submitted_render_value_ unchanged. The caller
        // commits only after vkQueueSubmit accepts the timeline signal; a host
        // cancellation signal could overtake an outstanding queue signal.
        return last_submitted_render_value_.load(std::memory_order_acquire) + 1;
    }

    lfs::Status VksplatViewportRenderer::waitForRingSlot(
        const std::size_t ring_slot,
        const std::string_view reason) {
        // Timeline handle check stays on the renderer; the ring is GPU-free.
        if (render_complete_timeline_ == VK_NULL_HANDLE) {
            // Still honor readback cell pins when the render timeline is absent.
            return waitReadbackPinsForFrameRingCell(ring_slot);
        }
        auto status = ring_.waitUntilReusable(
            ring_slot,
            reason,
            [this](const std::uint64_t value) {
                return renderer_.timelineValueComplete(render_complete_timeline_, value);
            },
            [this, ring_slot, reason](const std::uint64_t value) -> lfs::Status {
                LOG_TIMER("vksplat.ring_slot.wait_reuse");
                VkSemaphoreWaitInfo wait_info{};
                wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                wait_info.semaphoreCount = 1;
                wait_info.pSemaphores = &render_complete_timeline_;
                wait_info.pValues = &value;
                // Inject the quarantine flag at this bounded ring wait
                // (not owned by OutputSlotRing). Non-Ready leaves the watermark
                // intact (no manufactured free slot) — enforced by the ring.
                lfs::rendering::WaitContext wait_ctx;
                wait_ctx.fingerprint = "vksplat.ring_slot.wait_reuse";
                wait_ctx.owner_quarantine_flag = &gpu_wait_quarantined_;
                auto wait_outcome = lfs::rendering::wait_semaphores_bounded(
                    context_->device(),
                    wait_info,
                    std::stop_token{},
                    lfs::rendering::VulkanWaitPolicy{},
                    wait_ctx);
                if (!wait_outcome.has_value() ||
                    *wait_outcome != lfs::rendering::WaitOutcome::Ready) {
                    return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::DeadlineExceeded,
                        .domain = lfs::ErrorDomain::Rendering,
                        .user_message = std::format(
                            "VkSplat {} ring-slot wait did not reach Ready "
                            "(semaphore={:#x}, value={}, slot={}): {}",
                            reason,
                            lfs::rendering::vkHandleValue(render_complete_timeline_),
                            value,
                            ring_slot,
                            formatWaitFailure(wait_outcome)),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }));
                }
                return {};
            });
        if (!status) {
            return status;
        }
        // Ring-cell pin (#1574): replace the serialization the old host fence wait
        // provided against the next compute-queue render of this frame-ring cell.
        if (auto pin_status = waitReadbackPinsForFrameRingCell(ring_slot); !pin_status) {
            return pin_status;
        }
        // On dedicated async-compute GPUs, the 2-slot training output ring (or a
        // cached GUI frame) can still have a graphics frame in flight sampling
        // `ring_slot` even after the compute timeline for that slot has signaled.
        // Wait for the graphics consumer before async compute transitions/writes
        // the slot's output images.
        if (context_ != nullptr && context_->hasDedicatedComputeQueue() &&
            ring_slot < ring_graphics_consumer_serial_.size()) {
            const std::uint64_t submitted_gfx = context_->lastFrameSubmitSerial();
            std::uint64_t required_retired = ring_graphics_consumer_serial_[ring_slot];
            for (std::size_t logical = 0; logical < OutputSlotRing::kOutputSlotCount; ++logical) {
                const auto& slot = ring_.slotAt(logical, ring_slot);
                if (slot.image.image != VK_NULL_HANDLE &&
                    ring_.latestRingSlot(logical) == ring_slot) {
                    required_retired = std::max(required_retired, submitted_gfx);
                }
            }
            if (required_retired != 0 &&
                submitted_gfx >= required_retired &&
                context_->retiredFrameSubmitSerial() < required_retired) {
                if (!context_->waitForRetiredFrameSubmitSerial(required_retired)) {
                    return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::DeadlineExceeded,
                        .domain = lfs::ErrorDomain::Rendering,
                        .user_message = std::format(
                            "VkSplat {} ring-slot graphics retirement wait failed (slot={}, required_serial={}): {}",
                            reason, ring_slot, required_retired, context_->lastError()),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }));
                }
            }
        }
        return {};
    }

    lfs::Status VksplatViewportRenderer::waitReadbackPinsForFrameRingCell(
        const std::size_t ring_slot) const {
        std::lock_guard<std::mutex> lock(readback_mutex_);
        if (readback_timeline_ == VK_NULL_HANDLE) {
            return {};
        }
        const std::uint64_t pin = readback_ring_.maxTicketForFrameRingCell(ring_slot);
        if (pin == 0) {
            return {};
        }
        std::uint64_t current = 0;
        if (vkGetSemaphoreCounterValue(context_->device(), readback_timeline_, &current) ==
                VK_SUCCESS &&
            current >= pin) {
            return {};
        }
        readback_ring_.noteCellPinWait();
        LOG_PERF("vksplat.readback.cell_pin_wait ring_cell={} ticket={} (must be 0 steady-state)",
                 ring_slot,
                 pin);
        auto waited = waitReadbackTimelineValue(pin, "vksplat.readback.cell_pin");
        if (!waited) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::DeadlineExceeded,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = waited.error(),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        return {};
    }

    std::size_t VksplatViewportRenderer::acquireRingSlot() {
        return ring_.acquire();
    }

    std::size_t VksplatViewportRenderer::latestOutputRingSlot(const OutputSlot output_slot) const {
        return ring_.latestRingSlot(outputSlotIndex(output_slot));
    }

    bool VksplatViewportRenderer::nextOutputImagesNeedResize(
        const glm::ivec2 size,
        const OutputSlot output_slot) const {
        if (size.x <= 0 || size.y <= 0) {
            return false;
        }
        const int bucket_w = static_cast<int>(ceil64(static_cast<std::uint32_t>(size.x)));
        const int bucket_h = static_cast<int>(ceil64(static_cast<std::uint32_t>(size.y)));
        const glm::ivec2 bucket{bucket_w, bucket_h};
        const auto& output_ring = ring_.table()[outputSlotIndex(output_slot)];
        for (std::size_t ring_slot = 0; ring_slot < output_ring.size(); ++ring_slot) {
            const auto& slot = output_ring[ring_slot];
            const bool replacing_existing_output =
                slot.image.image != VK_NULL_HANDLE ||
                slot.depth_image.image != VK_NULL_HANDLE;
            if (replacing_existing_output && slot.alloc_size != bucket) {
                return true;
            }
        }
        return false;
    }

    std::expected<VksplatViewportRenderer::InputBindingResult, std::string> VksplatViewportRenderer::prepareInputs(
        VulkanContext& context,
        const lfs::core::SplatData& splat_data,
        const std::size_t ring_slot,
        const bool force_upload,
        const int upload_sh_degree) {
        const std::size_t n = static_cast<std::size_t>(splat_data.size());
        if (n == 0) {
            return std::unexpected("VkSplat cannot render an empty model");
        }

        if (!context.externalMemoryInteropEnabled()) {
            return std::unexpected("VkSplat input binding requires CUDA/Vulkan external-memory interop");
        }
        LFS_VK_DEBUG_ASSERT(
            ring_slot < ring_uploaded_.size(),
            "VkSplat input-upload ring slot must be in range before snapshot access (ring_slot={}, ring_size={}, splats={}, force_upload={}, requested_sh_degree={})",
            ring_slot,
            ring_uploaded_.size(),
            n,
            force_upload,
            upload_sh_degree);

        // Single-buffer: pad-dropped q16 is resident throughout training. Densify
        // expands a float workspace only under trainer render_mutex exclusive;
        // passive preview try-locks and retains the last frame across that window,
        // so the zero-copy path never projects mid-encode rest (no DC-only fallback).
        //
        // Active degree 0 never samples rest SH. Force the
        // upload-degree-0 (omits_shN) layout so the q16 projection pipeline and
        // codes+bounds descriptors are first installed on the 0→1 flip under the
        // live shared model lock with generation-checked handles — never against a
        // mid-mutation or degree-transition half-state.
        const int effective_upload_sh_degree =
            upload_sh_degree < 0
                ? splat_data.get_max_sh_degree()
                : std::clamp(upload_sh_degree, 0, splat_data.get_max_sh_degree());
        auto upload_layout = vksplat::rawDeviceInputLayout(splat_data, effective_upload_sh_degree);
        if (!upload_layout) {
            return std::unexpected(upload_layout.error());
        }
        auto external_layout = vksplat::rawDeviceInputLayout(splat_data, splat_data.get_max_sh_degree());
        if (!external_layout) {
            return std::unexpected(external_layout.error());
        }
        // In-place edits preserve tensor addresses. Invalidate every slot so
        // each buffered copy is refreshed when that slot is next acquired.
        if (force_upload) {
            for (auto& snapshot : ring_uploaded_) {
                snapshot = {};
            }
        }
        const auto current_input_snapshot = makeModelInputSnapshot(splat_data);
        const auto& uploaded_input_snapshot = ring_uploaded_[ring_slot];
        const bool input_snapshot_changed =
            !uploaded_input_snapshot.valid() || uploaded_input_snapshot != current_input_snapshot;
        const bool deleted_mask_only_change =
            input_snapshot_changed &&
            matchesExceptDeletedMask(uploaded_input_snapshot, current_input_snapshot);
        const bool input_upload_requested = force_upload || input_snapshot_changed;

        std::shared_ptr<VulkanExternalTensorStorage> means_storage, sh0_storage, shN_storage,
            shN_bounds_storage, rotations_storage, scaling_storage, opacity_storage, deleted_storage;
        {
            LOG_TIMER("prepareInputs.storage_lookup");
            means_storage = vulkanExternalStorage(splat_data.means_raw());
            sh0_storage = vulkanExternalStorage(splat_data.sh0_raw());
            shN_storage = vulkanExternalStorage(splat_data.shN_raw());
            shN_bounds_storage = vulkanExternalStorage(splat_data.shN_value_bounds());
            rotations_storage = vulkanExternalStorage(splat_data.rotation_raw());
            scaling_storage = vulkanExternalStorage(splat_data.scaling_raw());
            opacity_storage = vulkanExternalStorage(splat_data.opacity_raw());
            if (splat_data.deleted_mask_matches_size() && (n % 4u) == 0u)
                deleted_storage = vulkanExternalStorage(splat_data.deleted());
        }
        const bool has_deleted_mask = splat_data.deleted_mask_matches_size();
        const std::size_t mask_bytes = n * sizeof(bool);
        const std::size_t mask_descriptor_bytes = (mask_bytes + 3u) & ~std::size_t{3u};
        const bool base_inputs_external =
            means_storage && sh0_storage && rotations_storage && scaling_storage;
        // q16-throughout: shN must be exportable pad-dropped codes (+ bounds) for
        // zero-copy. A mid-densify float workspace is excluded by render_mutex_;
        // if a reader observes a non-external float shN tensor, fall through to
        // copy upload rather than binding a transient workspace. Static PLY models
        // legitimately keep float shN in Vulkan-external storage and can bind it.
        // Models without the exportable allocator declare float shN as final and
        // bind it externally.
        const bool shN_float_workspace =
            splat_data.has_tensor_allocator() &&
            splat_data.shN_raw().is_valid() &&
            splat_data.shN_raw().numel() > 0 &&
            splat_data.shN_raw().dtype() == lfs::core::DataType::Float32 &&
            !splat_data.shN_value_quantized() &&
            !shN_storage;
        // Generation-checked q16 pair (same machinery as FastGS bind). Required
        // before the viewer installs zero-copy codes+bounds descriptors.
        const lfs::core::Q16BindPtrs q16_bind =
            (!upload_layout->omits_shN && splat_data.shN_value_quantized())
                ? lfs::core::resolve_q16_bind_ptrs(splat_data)
                : lfs::core::Q16BindPtrs{};
        const bool q16_pair_ok =
            !splat_data.shN_value_quantized() ||
            upload_layout->omits_shN ||
            (q16_bind.codes != nullptr && q16_bind.bounds != nullptr &&
             q16_bind.n_cells_per_prim > 0u);
        const bool shN_ok =
            upload_layout->omits_shN ||
            (shN_storage &&
             (!upload_layout->shN_q16 || (shN_bounds_storage && q16_pair_ok)));
        const bool can_bind_external =
            base_inputs_external &&
            shN_ok &&
            !shN_float_workspace &&
            opacity_storage;
        // Active degree 0 omits shN so the q16 projection pipeline never arms.
        const bool force_viewer_omit_shN = effective_upload_sh_degree <= 0;
        std::optional<decltype(upload_layout)> omit_layout_holder;
        if (force_viewer_omit_shN && !upload_layout->omits_shN) {
            omit_layout_holder = vksplat::rawDeviceInputLayout(splat_data, /*upload_sh_degree=*/0);
            if (!omit_layout_holder || !*omit_layout_holder) {
                return std::unexpected(
                    omit_layout_holder ? omit_layout_holder->error()
                                       : std::string("VkSplat omit-SH layout failed"));
            }
        }
        const bool use_external_sh =
            !force_viewer_omit_shN &&
            can_bind_external && shN_storage &&
            !upload_layout->omits_shN &&
            effective_upload_sh_degree > 0;
        const auto& layout =
            use_external_sh
                ? external_layout
                : (omit_layout_holder ? **omit_layout_holder : upload_layout);

        std::vector<std::string> input_copy_reasons;
        const auto note_missing_storage =
            [&](const std::shared_ptr<VulkanExternalTensorStorage>& storage,
                const char* const name) {
                if (!storage) {
                    input_copy_reasons.emplace_back(std::format("missing_{}", name));
                }
            };
        note_missing_storage(means_storage, "means");
        note_missing_storage(sh0_storage, "sh0");
        note_missing_storage(rotations_storage, "rotation");
        note_missing_storage(scaling_storage, "scaling");
        note_missing_storage(opacity_storage, "opacity");
        if (!upload_layout->omits_shN) {
            note_missing_storage(shN_storage, "shN");
        }
        if (shN_float_workspace) {
            input_copy_reasons.emplace_back("non_external_float_shN_workspace");
        }
        if (!upload_layout->omits_shN && shN_storage && upload_layout->shN_q16 &&
            !(shN_bounds_storage && q16_pair_ok)) {
            input_copy_reasons.emplace_back(
                shN_bounds_storage ? "shN_q16_pair_unresolved" : "missing_shN_bounds");
        }
        std::string input_copy_reason = "unknown";
        if (!input_copy_reasons.empty()) {
            input_copy_reason.clear();
            for (const auto& reason : input_copy_reasons) {
                if (!input_copy_reason.empty()) {
                    input_copy_reason += "+";
                }
                input_copy_reason += reason;
            }
        }

        const auto update_input_metadata = [&](const bool reset_cached_raster_state) {
            releaseInputHostStorage(buffers_);
            buffers_.num_splats = n;
            if (reset_cached_raster_state) {
                buffers_.num_indices = 0;
                buffers_.is_unsorted_1 = true;
            }
        };

        if (can_bind_external) {
            const auto require_capacity =
                [](const std::shared_ptr<VulkanExternalTensorStorage>& storage,
                   const std::size_t bytes,
                   const char* const label) -> std::expected<void, std::string> {
                if (!storage) {
                    return std::unexpected(std::format(
                        "VkSplat Vulkan-external {} storage is missing",
                        label));
                }
                if (storage->vkBuffer() == VK_NULL_HANDLE || storage->bytes() < bytes) {
                    return std::unexpected(std::format(
                        "VkSplat Vulkan-external {} storage is too small: have {} bytes, need {}",
                        label,
                        storage->bytes(),
                        bytes));
                }
                return {};
            };
            {
                LOG_TIMER("prepareInputs.require_capacity");
                if (auto ok = require_capacity(means_storage, layout->xyz_bytes, "means"); !ok) {
                    return std::unexpected(ok.error());
                }
                if (auto ok = require_capacity(sh0_storage, layout->sh0_bytes, "sh0"); !ok) {
                    return std::unexpected(ok.error());
                }
                if (!layout->omits_shN) {
                    if (auto ok = require_capacity(shN_storage, layout->shN_bytes, "shN"); !ok) {
                        return std::unexpected(ok.error());
                    }
                    if (layout->shN_q16) {
                        if (auto ok = require_capacity(
                                shN_bounds_storage, layout->shN_bounds_bytes, "shN_value_bounds");
                            !ok) {
                            return std::unexpected(ok.error());
                        }
                    }
                }
                if (auto ok = require_capacity(rotations_storage, layout->rotations_bytes, "rotation"); !ok) {
                    return std::unexpected(ok.error());
                }
                if (auto ok = require_capacity(scaling_storage, layout->scaling_bytes, "scaling"); !ok) {
                    return std::unexpected(ok.error());
                }
                if (auto ok = require_capacity(opacity_storage, layout->opacity_bytes, "opacity"); !ok) {
                    return std::unexpected(ok.error());
                }
                if (deleted_storage) {
                    if (auto ok = require_capacity(deleted_storage, mask_descriptor_bytes, "deleted mask"); !ok) {
                        return std::unexpected(ok.error());
                    }
                }
            }

            auto& mask_slot = cuda_deleted_mask_copies_[ring_slot];
            bool mask_copy_upload_needed = false;
            if (has_deleted_mask && !deleted_storage) {
                const VkBuffer previous_mask_buffer = mask_slot.buffer.buffer;
                const std::size_t previous_mask_bytes = mask_slot.bytes;
                {
                    LOG_TIMER("prepareInputs.deleted_mask.ensure_buffer");
                    if (auto ok = ensureCudaInteropBuffer(context,
                                                          mask_slot.block,
                                                          mask_slot.buffer,
                                                          mask_descriptor_bytes,
                                                          "vulkan.vksplat.deleted_mask_copy",
                                                          std::format("ring{}.deleted_mask", ring_slot),
                                                          "deleted mask");
                        !ok) {
                        return std::unexpected(ok.error());
                    }
                }
                mask_copy_upload_needed =
                    input_upload_requested ||
                    previous_mask_buffer == VK_NULL_HANDLE ||
                    mask_slot.buffer.buffer != previous_mask_buffer ||
                    previous_mask_bytes != mask_bytes;
                mask_slot.bytes = mask_bytes;
            } else if (mask_slot.buffer.buffer != VK_NULL_HANDLE) {
                LOG_PERF("vksplat.memory.release_deleted_mask_copy ring={} bytes={} reason=direct_or_no_mask",
                         ring_slot,
                         static_cast<std::size_t>(mask_slot.buffer.allocation_size));
                releaseDeletedMaskSlot(context, ring_slot);
            }

            if (has_deleted_mask && !deleted_storage && exportableDevicePtr(mask_slot.block) == nullptr) {
                return std::unexpected("VkSplat deleted-mask buffer is not mapped");
            }
            buffers_.opacity_raw.deviceBuffer = makeBorrowedBufferView(
                opacity_storage->vkBuffer(),
                opacity_storage->vkBufferSize(),
                opacity_storage->bytes(),
                layout->opacity_bytes,
                opacity_storage->vkOffset());
            buffers_.deleted_mask.deviceBuffer = deleted_storage
                                                     ? makeBorrowedBufferView(
                                                           deleted_storage->vkBuffer(),
                                                           deleted_storage->vkBufferSize(),
                                                           deleted_storage->bytes(),
                                                           mask_descriptor_bytes,
                                                           deleted_storage->vkOffset())
                                                 : has_deleted_mask
                                                     ? makeRegionView(mask_slot.buffer, 0, mask_descriptor_bytes)
                                                     : _VulkanBuffer{};

            if (has_deleted_mask && !deleted_storage) {
                LOG_PERF("vksplat.memory.deleted_mask_copy ring={} bytes={} upload_needed={}",
                         ring_slot, mask_bytes, mask_copy_upload_needed);
            }

            {
                LOG_TIMER("prepareInputs.borrow_views");
                buffers_.xyz_ws.deviceBuffer = makeBorrowedBufferView(
                    means_storage->vkBuffer(),
                    means_storage->vkBufferSize(),
                    means_storage->bytes(),
                    layout->xyz_bytes,
                    means_storage->vkOffset());
                buffers_.sh0.deviceBuffer = makeBorrowedBufferView(
                    sh0_storage->vkBuffer(),
                    sh0_storage->vkBufferSize(),
                    sh0_storage->bytes(),
                    layout->sh0_bytes,
                    sh0_storage->vkOffset());
                // q16/f16 rest SH is addressed via buffer device address; fp32 and
                // omit-placeholder still bind a storage-buffer descriptor. q16
                // codes/bounds use the FULL exportable region capacity as the
                // committed BDA range (not live-N only) so reorder-tail loads near
                // N stay in-range.
                buffers_.shN_address = 0;
                buffers_.shN_committed_bytes = 0;
                const bool shN_bda = !layout->omits_shN && (layout->shN_q16 || layout->shN_f16);
                if (layout->omits_shN) {
                    buffers_.shN.deviceBuffer = makeBorrowedBufferView(
                        rotations_storage->vkBuffer(),
                        rotations_storage->vkBufferSize(),
                        rotations_storage->bytes(),
                        layout->shN_bytes,
                        rotations_storage->vkOffset());
                } else if (shN_bda) {
                    buffers_.shN.deviceBuffer = {};
                    buffers_.shN_address = shN_storage->vkDeviceAddress();
                    buffers_.shN_committed_bytes =
                        std::max(shN_storage->bytes(), layout->shN_bytes);
                    if (buffers_.shN_address == 0) {
                        return std::unexpected(
                            "VkSplat q16/f16 SH requires a non-zero shN buffer device address");
                    }
                    const auto splat_count = splat_data.size();
                    const auto rest = static_cast<std::uint32_t>(splat_data.max_sh_coeffs_rest());
                    const std::size_t need_bytes = layout->shN_q16
                                                       ? lfs::core::sh_value_quant::sh_value_u16_count(splat_count, rest) * 2u
                                                       : lfs::core::sh_swizzled_f16_byte_count(splat_count, rest);
                    if (need_bytes > buffers_.shN_committed_bytes) {
                        return std::unexpected(std::format(
                            "VkSplat shN BDA region is smaller than the live index footprint: "
                            "need {} bytes, committed {}",
                            need_bytes,
                            buffers_.shN_committed_bytes));
                    }
                } else {
                    const std::size_t shN_bind_capacity =
                        std::max(shN_storage->bytes(), layout->shN_bytes);
                    buffers_.shN.deviceBuffer = makeBorrowedBufferView(
                        shN_storage->vkBuffer(),
                        shN_storage->vkBufferSize(),
                        shN_bind_capacity,
                        layout->shN_bytes,
                        shN_storage->vkOffset());
                }
                buffers_.rotations.deviceBuffer = makeBorrowedBufferView(
                    rotations_storage->vkBuffer(),
                    rotations_storage->vkBufferSize(),
                    rotations_storage->bytes(),
                    layout->rotations_bytes,
                    rotations_storage->vkOffset());
                buffers_.scaling_raw.deviceBuffer = makeBorrowedBufferView(
                    scaling_storage->vkBuffer(),
                    scaling_storage->vkBufferSize(),
                    scaling_storage->bytes(),
                    layout->scaling_bytes,
                    scaling_storage->vkOffset());
                buffers_.scales_opacs.deviceBuffer = {};
                buffers_.sh_coeffs.deviceBuffer = {};
                buffers_.page_frames.deviceBuffer = {};
                buffers_.quant_pool = false;
                buffers_.pool_page_splats = 0;
                // Feature gate: q16 zero-copy needs 16-bit storage support (same
                // checks as gs_renderer macro chain). Fall back to f16 flag only
                // when the model is IEEE f16; q16 without feature support leaves
                // both false so the host refuses / uses a non-q16 pipeline.
                const bool q16_supported =
                    layout->shN_q16 && renderer_.supportsFloat16Storage() && q16_pair_ok;
                buffers_.shN_q16 = q16_supported;
                buffers_.shN_f16 = layout->shN_f16 && !buffers_.shN_q16;
                // Training zero-copies fp32 non-SH attrs; attrs_f16 is for lodq
                // / future half-resident paths (layout detects tensor dtype).
                buffers_.attrs_f16 = layout->attrs_f16 && !buffers_.quant_pool;
                buffers_.shN_n_cells =
                    buffers_.shN_q16
                        ? (q16_bind.n_cells_per_prim > 0u ? q16_bind.n_cells_per_prim
                                                          : layout->shN_n_cells)
                        : 0u;
                if (buffers_.shN_q16 && shN_bounds_storage) {
                    const std::size_t bounds_capacity =
                        std::max(shN_bounds_storage->bytes(), layout->shN_bounds_bytes);
                    buffers_.shN_bounds.deviceBuffer = makeBorrowedBufferView(
                        shN_bounds_storage->vkBuffer(),
                        shN_bounds_storage->vkBufferSize(),
                        bounds_capacity,
                        bounds_capacity,
                        shN_bounds_storage->vkOffset());
                } else {
                    buffers_.shN_bounds.deviceBuffer = {};
                }
                if (layout->shN_q16 && !q16_supported) {
                    if (!q16_pair_ok) {
                        return std::unexpected(
                            "VkSplat q16 SH bind refused: generation-checked codes+bounds "
                            "pair incomplete during first enable");
                    }
                    return std::unexpected(
                        "VkSplat q16 SH requires shaderFloat16+storageBuffer16BitAccess; "
                        "device lacks 16-bit storage (fp16 fallback is standalone-only)");
                }
                update_input_metadata(input_snapshot_changed && !deleted_mask_only_change);

                // Keep the borrowed storages alive until the frame that binds
                // them retires: a trainer topology reallocation may drop its
                // references while this frame's batch is still in flight.
                const auto retirement_value =
                    nextRenderCompletionValue("input-storage retirement");
                if (!retirement_value) {
                    return std::unexpected(legacyErrorString(retirement_value.error()));
                }
                retired_input_storages_.emplace_back(
                    *retirement_value,
                    std::vector<std::shared_ptr<void>>{
                        means_storage, sh0_storage, shN_storage, shN_bounds_storage,
                        rotations_storage, scaling_storage, opacity_storage, deleted_storage});
            }

            const cudaStream_t stream = render_stream_;
            {
                LOG_TIMER("prepareInputs.wait_streams");
                if (auto ok = waitForSplatInputStreams(stream, splat_data); !ok) {
                    return std::unexpected(ok.error());
                }
            }
            if (has_deleted_mask && !deleted_storage && mask_copy_upload_needed) {
                LOG_TIMER("prepareInputs.deleted_mask.copy");
                const cudaError_t status = cudaMemcpyAsync(
                    exportableDevicePtr(mask_slot.block),
                    splat_data.deleted().data_ptr(),
                    mask_bytes,
                    cudaMemcpyDeviceToDevice,
                    stream);
                if (status != cudaSuccess)
                    return std::unexpected(std::format("VkSplat deleted-mask copy failed: {}", cudaGetErrorString(status)));
            }
            // No CPU sync for live training models anymore: the upload-timeline
            // signal below is enqueued on the render stream after the copies, so
            // Vulkan's wait covers them; trainer writes are ordered by the
            // beginModelRead/publishViewerBorrow handshake.
            {
                LOG_TIMER("prepareInputs.cuda_signal");
                auto& timeline = upload_timelines_[ring_slot];
                const std::uint64_t signal_value = ++timeline.value;
                if (!timeline.cuda_semaphore.cudaSignal(signal_value, stream)) {
                    return std::unexpected(std::format("VkSplat CUDA input-ready signal failed: {}",
                                                       timeline.cuda_semaphore.lastError()));
                }
                renderer_.addTimelineWait(timeline.vk_semaphore.semaphore,
                                          signal_value,
                                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            }

            {
                LOG_TIMER("prepareInputs.snapshot");
                ring_uploaded_[ring_slot] = current_input_snapshot;
            }
            // Resident SH layout degree: omit path keeps the active/upload degree
            // (0 until first enable); q16 external binds the max-layout codes.
            current_input_sh_degree_ =
                (buffers_.shN_q16 || (shN_storage && !layout->omits_shN))
                    ? splat_data.get_max_sh_degree()
                    : effective_upload_sh_degree;
            return InputBindingResult{
                .model_snapshot_changed = input_snapshot_changed && !deleted_mask_only_change,
            };
        }

        if (cuda_deleted_mask_copies_[ring_slot].buffer.buffer != VK_NULL_HANDLE) {
            LOG_PERF("vksplat.memory.release_deleted_mask_copy ring={} bytes={} reason=missing_external_storage",
                     ring_slot,
                     static_cast<std::size_t>(cuda_deleted_mask_copies_[ring_slot].buffer.allocation_size));
            releaseDeletedMaskSlot(context, ring_slot);
        }
        ring_uploaded_[ring_slot] = {};
        return std::unexpected(std::format(
            "VkSplat refusing full input-copy fallback; model tensors must use Vulkan-external storage ({})",
            input_copy_reason));
    }

    void VksplatViewportRenderer::logVramBreakdownIfChanged(const std::string_view reason) {
        const std::size_t owned_total = buffers_.getTotalOwnedAllocSize();
        const std::size_t pipeline_current = renderer_.getCurrentAllocSize();
        const std::size_t pipeline_peak = renderer_.getPeakAllocSize();
        const std::size_t input_view_bytes =
            viewBytes(buffers_.xyz_ws) +
            viewBytes(buffers_.sh0) +
            viewBytes(buffers_.shN) +
            viewBytes(buffers_.rotations) +
            viewBytes(buffers_.scaling_raw) +
            viewBytes(buffers_.opacity_raw);
        const std::size_t sort_buffer_bytes =
            buffers_.sorting_keys_1.deviceBuffer.capacity +
            buffers_.sorting_keys_2.deviceBuffer.capacity +
            buffers_.sorting_gauss_idx_1.deviceBuffer.capacity +
            buffers_.sorting_gauss_idx_2.deviceBuffer.capacity;

        std::size_t deleted_mask_copy_bytes = 0;
        for (const auto& slot : cuda_deleted_mask_copies_) {
            deleted_mask_copy_bytes += static_cast<std::size_t>(slot.buffer.allocation_size);
        }
        std::size_t overlay_bytes = 0;
        for (const auto& slot : cuda_overlays_) {
            overlay_bytes += static_cast<std::size_t>(slot.buffer.allocation_size);
        }
        overlay_bytes += static_cast<std::size_t>(cuda_selection_query_.buffer.allocation_size);

        std::size_t output_image_bytes = 0;
        for (const auto& output_slots : ring_.table()) {
            for (const auto& slot : output_slots) {
                output_image_bytes += static_cast<std::size_t>(slot.image.allocation_size);
                output_image_bytes += static_cast<std::size_t>(slot.depth_image.allocation_size);
            }
        }
        const std::size_t output_pool_idle_bytes = output_pool_.idleBytes();
        const std::size_t shared_scratch_bytes = shared_scratch_.bytes;

        const auto mix = [](const std::size_t seed, const std::size_t value) {
            return seed ^ (value + 0x9e3779b97f4a7c15ull + (seed << 6u) + (seed >> 2u));
        };
        std::size_t signature = 0;
        signature = mix(signature, owned_total);
        signature = mix(signature, pipeline_current);
        signature = mix(signature, pipeline_peak);
        signature = mix(signature, input_view_bytes);
        signature = mix(signature, deleted_mask_copy_bytes);
        signature = mix(signature, overlay_bytes);
        signature = mix(signature, output_image_bytes);
        signature = mix(signature, output_pool_idle_bytes);
        signature = mix(signature, sort_buffer_bytes);
        signature = mix(signature, shared_scratch_bytes);
        if (signature == last_vram_report_signature_) {
            return;
        }
        last_vram_report_signature_ = signature;

        std::vector<std::pair<std::string, std::size_t>> entries;
        for (const auto& [name, bytes] : buffers_.getOwnedVramBreakdown()) {
            if (bytes != 0) {
                entries.emplace_back(name, bytes);
            }
        }
        std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
            return a.second > b.second;
        });

        std::string top;
        const std::size_t top_count = std::min<std::size_t>(entries.size(), 10);
        for (std::size_t i = 0; i < top_count; ++i) {
            if (!top.empty()) {
                top += ", ";
            }
            top += std::format("{}={:.2f}GiB", entries[i].first, gib(entries[i].second));
        }

        LOG_PERF("vksplat.memory reason={} renderer_owned={:.2f}GiB pipeline_current={:.2f}GiB pipeline_peak={:.2f}GiB input_views={:.2f}GiB deleted_mask_copies={:.2f}GiB overlays={:.2f}GiB outputs={:.2f}GiB output_pool_idle={:.2f}GiB sort_buffers={:.2f}GiB shared_scratch={:.2f}GiB sort_capacity={} top=[{}]",
                 reason,
                 gib(owned_total),
                 gib(pipeline_current),
                 gib(pipeline_peak),
                 gib(input_view_bytes),
                 gib(deleted_mask_copy_bytes),
                 gib(overlay_bytes),
                 gib(output_image_bytes),
                 gib(output_pool_idle_bytes),
                 gib(sort_buffer_bytes),
                 gib(shared_scratch_bytes),
                 buffers_.num_indices,
                 top);
    }

    void VksplatViewportRenderer::releaseVrResources() {
        std::lock_guard<std::mutex> readback_lock(readback_mutex_);
        releaseOutputSlot(OutputSlot::VrLeft, true);
        releaseOutputSlot(OutputSlot::VrRight, true);
        drainOutputImagePool(false, /*readback_mutex_held=*/true);
        trimOutputImagePoolIdle();
    }

    lfs::Status VksplatViewportRenderer::ensureOutputImages(
        VulkanContext& context,
        const glm::ivec2 size,
        const OutputSlot output_slot,
        const std::size_t ring_slot) {
        const std::size_t output_index = outputSlotIndex(output_slot);
        if (output_index >= OutputSlotRing::kOutputSlotCount ||
            ring_slot >= OutputSlotRing::kFrameRingSize || size.x <= 0 || size.y <= 0) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = std::format(
                    "VkSplat output allocation requires valid slot/ring indices and positive dimensions (output_slot={}, output_index={}, output_slot_count={}, ring_slot={}, ring_size={}, requested_size={}x{}) ({}:{})",
                    outputSlotDiagnosticName(output_slot),
                    output_index,
                    OutputSlotRing::kOutputSlotCount,
                    ring_slot,
                    OutputSlotRing::kFrameRingSize,
                    size.x,
                    size.y,
                    __FILE__,
                    __LINE__),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        auto& slot = ring_.slotAt(output_index, ring_slot);
        const glm::ivec2 valid = size;
        const int bucket_w = static_cast<int>(ceil64(static_cast<std::uint32_t>(size.x)));
        const int bucket_h = static_cast<int>(ceil64(static_cast<std::uint32_t>(size.y)));
        const glm::ivec2 bucket{bucket_w, bucket_h};
        if (slot.image.image != VK_NULL_HANDLE && slot.depth_image.image != VK_NULL_HANDLE &&
            slot.alloc_size == bucket) {
            slot.size = valid;
            return {};
        }

        // Deferred retirement replaces waitForSubmittedFrames: forget tracker
        // registration, release pool serials with producer/consumer watermarks.
        if (slot.image.image != VK_NULL_HANDLE) {
            context.imageBarriers().forgetImage(slot.image.image, slot.image_generation);
        }
        if (slot.depth_image.image != VK_NULL_HANDLE) {
            context.imageBarriers().forgetImage(slot.depth_image.image, slot.image_generation);
        }
        const std::uint64_t producer = last_submitted_render_value_;
        const std::uint64_t consumer = context.lastFrameSubmitSerial();
        if (slot.color_pool_serial != 0) {
            output_pool_.release(slot.color_pool_serial, producer, consumer);
        }
        if (slot.depth_pool_serial != 0) {
            output_pool_.release(slot.depth_pool_serial, producer, consumer);
        }
        slot.image = {};
        slot.depth_image = {};
        slot.color_pool_serial = 0;
        slot.depth_pool_serial = 0;
        slot.size = {0, 0};
        slot.alloc_size = {0, 0};
        slot.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        slot.depth_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        slot.completion_value = 0;
        slot.image_generation = 0;

        // Pool key uses bucketed allocation extent; slot.size stays logical.
        constexpr VkImageUsageFlags kExternalImageUsage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        const VkExtent2D extent{
            .width = static_cast<std::uint32_t>(bucket.x),
            .height = static_cast<std::uint32_t>(bucket.y),
        };
        const OutputImagePool::Key color_key{
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = extent,
            .usage = kExternalImageUsage,
            .external = true,
        };
        const OutputImagePool::Key depth_key{
            .format = VK_FORMAT_R32_SFLOAT,
            .extent = extent,
            .usage = kExternalImageUsage,
            .external = true,
        };

        // Optional return: on nullopt the create error is in context.lastError().
        auto acquire_or_create = [&](const OutputImagePool::Key& key,
                                     const std::string_view label)
            -> std::optional<OutputImagePool::Acquired> {
            if (auto hit = output_pool_.acquire(key)) {
                return hit;
            }
            VulkanContext::ExternalImage created{};
            if (!context.createExternalImage(extent,
                                             key.format,
                                             created,
                                             "vulkan.vksplat.output_pool",
                                             label)) {
                return std::nullopt;
            }
            return output_pool_.registerCreated(key, std::move(created));
        };

        auto color = acquire_or_create(
            color_key,
            std::format("{}.color.ring{}", outputSlotDiagnosticName(output_slot), ring_slot));
        if (!color) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::ResourceExhausted,
                .domain = lfs::ErrorDomain::Vulkan,
                .user_message = context.lastError(),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        auto depth = acquire_or_create(
            depth_key,
            std::format("{}.depth.ring{}", outputSlotDiagnosticName(output_slot), ring_slot));
        if (!depth) {
            const std::string error = context.lastError();
            // Color is live in the pool; release with trivial predicates so the
            // next drain free-lists it. Do not destroy from the slot.
            output_pool_.release(color->acquisition_serial, /*producer_value=*/0, /*consumer_serial=*/0);
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::ResourceExhausted,
                .domain = lfs::ErrorDomain::Vulkan,
                .user_message = error,
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }

        slot.image = color->image;
        slot.depth_image = depth->image;
        slot.color_pool_serial = color->acquisition_serial;
        slot.depth_pool_serial = depth->acquisition_serial;
        // Tracker generation shared by color+depth (same as pre-pool invariant).
        slot.image_generation = color->acquisition_serial;

        context.setDebugObjectNamef(VK_OBJECT_TYPE_IMAGE,
                                    slot.image.image,
                                    "vksplat.output[{}].{}.color",
                                    ring_slot,
                                    outputSlotDiagnosticName(output_slot));
        context.setDebugObjectNamef(VK_OBJECT_TYPE_IMAGE_VIEW,
                                    slot.image.view,
                                    "vksplat.output[{}].{}.color.view",
                                    ring_slot,
                                    outputSlotDiagnosticName(output_slot));
        context.setDebugObjectNamef(VK_OBJECT_TYPE_DEVICE_MEMORY,
                                    slot.image.memory,
                                    "vksplat.output[{}].{}.color.memory",
                                    ring_slot,
                                    outputSlotDiagnosticName(output_slot));
        context.setDebugObjectNamef(VK_OBJECT_TYPE_IMAGE,
                                    slot.depth_image.image,
                                    "vksplat.output[{}].{}.depth",
                                    ring_slot,
                                    outputSlotDiagnosticName(output_slot));
        context.setDebugObjectNamef(VK_OBJECT_TYPE_IMAGE_VIEW,
                                    slot.depth_image.view,
                                    "vksplat.output[{}].{}.depth.view",
                                    ring_slot,
                                    outputSlotDiagnosticName(output_slot));
        context.setDebugObjectNamef(VK_OBJECT_TYPE_DEVICE_MEMORY,
                                    slot.depth_image.memory,
                                    "vksplat.output[{}].{}.depth.memory",
                                    ring_slot,
                                    outputSlotDiagnosticName(output_slot));
        context.imageBarriers().registerImage(slot.image.image,
                                              slot.image_generation,
                                              VK_IMAGE_ASPECT_COLOR_BIT,
                                              VK_IMAGE_LAYOUT_UNDEFINED,
                                              /*external=*/true);
        context.imageBarriers().registerImage(slot.depth_image.image,
                                              slot.image_generation,
                                              VK_IMAGE_ASPECT_COLOR_BIT,
                                              VK_IMAGE_LAYOUT_UNDEFINED,
                                              /*external=*/true);
        slot.size = valid;
        slot.alloc_size = bucket;
        return {};
    }

    std::expected<void, std::string> VksplatViewportRenderer::ensureComposePipeline(VulkanContext& context) {
        if (compose_ && compose_->pipeline != VK_NULL_HANDLE) {
            return {};
        }
        compose_ = std::make_unique<ComposePipeline>();
        VkDevice device = context.device();
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(context.physicalDevice(), &properties);
        compose_->max_group_count = {
            properties.limits.maxComputeWorkGroupCount[0],
            properties.limits.maxComputeWorkGroupCount[1],
            properties.limits.maxComputeWorkGroupCount[2],
        };
        VkResult result = VK_SUCCESS;

        VkShaderModuleCreateInfo shader_info{};
        shader_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        shader_info.codeSize = sizeof(viewport_shaders::kVkSplatComposeCompSpv);
        shader_info.pCode = viewport_shaders::kVkSplatComposeCompSpv;
        result = vkCreateShaderModule(device, &shader_info, nullptr, &compose_->shader_module);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError(
                "vkCreateShaderModule(device, &shader_info, nullptr, &compose_->shader_module)",
                result,
                std::format("VkSplat compose shader-module creation failed (device={:#x}, code_ptr={:#x}, code_size={})",
                            vkHandleValue(device),
                            reinterpret_cast<std::uintptr_t>(shader_info.pCode),
                            shader_info.codeSize)));
        }
        context.setDebugObjectName(VK_OBJECT_TYPE_SHADER_MODULE,
                                   compose_->shader_module,
                                   "vksplat.compose.shader");

        std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[3].binding = 3;
        bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[3].descriptorCount = 1;
        bindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo layout_info{};
        layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        layout_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
        layout_info.pBindings = bindings.data();
        result = vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &compose_->descriptor_set_layout);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError(
                "vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &compose_->descriptor_set_layout)",
                result,
                std::format("VkSplat compose descriptor-set layout creation failed (device={:#x}, binding_count={}, flags={:#x})",
                            vkHandleValue(device),
                            layout_info.bindingCount,
                            static_cast<std::uint32_t>(layout_info.flags))));
        }
        context.setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                                   compose_->descriptor_set_layout,
                                   "vksplat.compose.descriptor.layout");

        VkPushConstantRange push_range{};
        push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push_range.size = sizeof(ComposePushConstants);
        VkPipelineLayoutCreateInfo pipeline_layout_info{};
        pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipeline_layout_info.setLayoutCount = 1;
        pipeline_layout_info.pSetLayouts = &compose_->descriptor_set_layout;
        pipeline_layout_info.pushConstantRangeCount = 1;
        pipeline_layout_info.pPushConstantRanges = &push_range;
        result = vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &compose_->pipeline_layout);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError(
                "vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &compose_->pipeline_layout)",
                result,
                std::format("VkSplat compose pipeline-layout creation failed (device={:#x}, descriptor_layout={:#x}, set_layout_count={}, push_constant_bytes={})",
                            vkHandleValue(device),
                            vkHandleValue(compose_->descriptor_set_layout),
                            pipeline_layout_info.setLayoutCount,
                            push_range.size)));
        }
        context.setDebugObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT,
                                   compose_->pipeline_layout,
                                   "vksplat.compose.pipeline.layout");

        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = compose_->shader_module;
        stage.pName = "main";
        VkComputePipelineCreateInfo pipeline_info{};
        pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipeline_info.stage = stage;
        pipeline_info.layout = compose_->pipeline_layout;
        result = vkCreateComputePipelines(device, context.pipelineCache(), 1, &pipeline_info, nullptr, &compose_->pipeline);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError(
                "vkCreateComputePipelines(device, context.pipelineCache(), 1, &pipeline_info, nullptr, &compose_->pipeline)",
                result,
                std::format("VkSplat compose compute-pipeline creation failed (device={:#x}, pipeline_cache={:#x}, pipeline_layout={:#x})",
                            vkHandleValue(device),
                            vkHandleValue(context.pipelineCache()),
                            vkHandleValue(compose_->pipeline_layout))));
        }
        context.setDebugObjectName(VK_OBJECT_TYPE_PIPELINE,
                                   compose_->pipeline,
                                   "vksplat.compose.pipeline");
        return {};
    }

    lfs::Status VksplatViewportRenderer::composePixelState(
        VulkanContext& context,
        VkCommandBuffer cmd,
        const VulkanGSRendererUniforms& uniforms,
        const glm::vec3& background,
        const OutputSlot output_slot,
        const std::size_t output_ring_slot,
        const bool transparent_background,
        const bool depth_view,
        const float depth_min,
        const float depth_max,
        const lfs::rendering::DepthVisualizationMode depth_visualization_mode,
        const bool normal_view,
        const _VulkanBuffer* color_override) {
        if (auto ok = ensureComposePipeline(context); !ok) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = ok.error(),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        const std::size_t output_index = outputSlotIndex(output_slot);
        const auto& color_buffer = color_override != nullptr ? *color_override : buffers_.pixel_state.deviceBuffer;
        if (cmd == VK_NULL_HANDLE || output_index >= OutputSlotRing::kOutputSlotCount ||
            output_ring_slot >= OutputSlotRing::kFrameRingSize) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = std::format(
                    "VkSplat composition requires a command buffer and in-range output slot (command_buffer={:#x}, output_slot={}, output_index={}, output_slot_count={}, ring_slot={}, ring_size={}) ({}:{})",
                    vkHandleValue(cmd),
                    outputSlotDiagnosticName(output_slot),
                    output_index,
                    OutputSlotRing::kOutputSlotCount,
                    output_ring_slot,
                    OutputSlotRing::kFrameRingSize,
                    __FILE__,
                    __LINE__),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        auto& output = ring_.slotAt(output_index, output_ring_slot);
        if (output.image.image == VK_NULL_HANDLE || output.image.view == VK_NULL_HANDLE ||
            output.depth_image.image == VK_NULL_HANDLE || output.depth_image.view == VK_NULL_HANDLE) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = std::format(
                    "VkSplat composition requires complete color/depth output images (output_slot={}, ring_slot={}, color_image={:#x}, color_view={:#x}, depth_image={:#x}, depth_view={:#x}, size={}x{}) ({}:{})",
                    outputSlotDiagnosticName(output_slot),
                    output_ring_slot,
                    vkHandleValue(output.image.image),
                    vkHandleValue(output.image.view),
                    vkHandleValue(output.depth_image.image),
                    vkHandleValue(output.depth_image.view),
                    output.size.x,
                    output.size.y,
                    __FILE__,
                    __LINE__),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        // Do not let a failed recording/submission expose the value belonging to
        // this ring image's previous use. The caller publishes the new value only
        // after vkQueueSubmit has accepted its signal operation.
        ring_.clearSlotCompletion(output_index, output_ring_slot);

        using AccessScope = VulkanImageBarrierTracker::AccessScope;
        const bool cross_queue_output = context.hasDedicatedComputeQueue();
        const AccessScope viewport_sample{
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT,
        };
        const AccessScope external_dependency{};
        const auto transitionToProducer = [&](const VkImage image,
                                              const VkImageLayout layout,
                                              const AccessScope producer) {
            // Dedicated-compute slots are reused only after the three-slot output
            // ring has passed the two submitted graphics-frame fences. That host
            // wait retires the previous fragment read; it is not work performed by
            // this queue and therefore has an empty source scope here.
            const bool has_previous_contents =
                context.imageBarriers().imageLayout(image, output.image_generation) !=
                VK_IMAGE_LAYOUT_UNDEFINED;
            const AccessScope source = has_previous_contents && !cross_queue_output
                                           ? viewport_sample
                                           : external_dependency;
            context.imageBarriers().transitionImage(cmd,
                                                    image,
                                                    output.image_generation,
                                                    VK_IMAGE_ASPECT_COLOR_BIT,
                                                    layout,
                                                    source,
                                                    producer);
        };
        const auto releaseToFragmentSampling = [&](const VkImage image,
                                                   const AccessScope producer) {
            // On the async-compute path the batch's timeline signal and the GUI
            // submit's shader-stage wait form the consumer dependency. A
            // fragment destination stage in this compute-family command buffer is
            // both invalid and unable to synchronize the other queue.
            context.imageBarriers().transitionImage(
                cmd,
                image,
                output.image_generation,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                producer,
                cross_queue_output ? external_dependency : viewport_sample);
        };

        const bool has_pixel_state = uniforms.sort_capacity > 0 &&
                                     buffers_.pixel_state.deviceBuffer.buffer != VK_NULL_HANDLE &&
                                     buffers_.pixel_state.deviceBuffer.size > 0 &&
                                     buffers_.pixel_depth.deviceBuffer.buffer != VK_NULL_HANDLE &&
                                     buffers_.pixel_depth.deviceBuffer.size > 0;
        if (!has_pixel_state) {
            constexpr AccessScope transfer_write{
                VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
            };
            transitionToProducer(output.image.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 transfer_write);
            transitionToProducer(output.depth_image.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 transfer_write);
            const auto clear_background = !depth_view && !normal_view && uniforms.splat_render_profile == 0u
                                              ? lfs::rendering::lfsDisplayTone(glm::max(background, glm::vec3(0)), uniforms.color_tonemapping, uniforms.color_exposure)
                                              : background;
            VkClearColorValue clear = transparent_background
                                          ? VkClearColorValue{{0.0f, 0.0f, 0.0f, 0.0f}}
                                          : VkClearColorValue{{clear_background.r, clear_background.g, clear_background.b, 1.0f}};
            VkClearColorValue depth_clear{{1.0e10f, 0.0f, 0.0f, 0.0f}};
            VkImageSubresourceRange range{};
            range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            range.levelCount = 1;
            range.layerCount = 1;
            vkCmdClearColorImage(cmd,
                                 output.image.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &clear,
                                 1,
                                 &range);
            vkCmdClearColorImage(cmd,
                                 output.depth_image.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &depth_clear,
                                 1,
                                 &range);
            releaseToFragmentSampling(output.image.image, transfer_write);
            releaseToFragmentSampling(output.depth_image.image, transfer_write);
            output.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            output.depth_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            output.generation = ring_.bumpGeneration(output_index);
            ring_.markLatest(output_index, output_ring_slot);
            return {};
        }

        VkDescriptorBufferInfo pixel_info{};
        const auto valid_buffer_range = [](const _VulkanBuffer& buffer) {
            return buffer.size > 0 && buffer.containsRange(0, buffer.size);
        };
        if (!valid_buffer_range(color_buffer) ||
            !valid_buffer_range(buffers_.pixel_depth.deviceBuffer)) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = std::format(
                    "VkSplat composition buffer ranges must fit their allocations (pixel_buffer={:#x}, pixel_offset={}, pixel_size={}, pixel_allocation={}, depth_buffer={:#x}, depth_offset={}, depth_size={}, depth_allocation={}) ({}:{})",
                    vkHandleValue(color_buffer.buffer),
                    color_buffer.offset,
                    color_buffer.size,
                    color_buffer.allocSize,
                    vkHandleValue(buffers_.pixel_depth.deviceBuffer.buffer),
                    buffers_.pixel_depth.deviceBuffer.offset,
                    buffers_.pixel_depth.deviceBuffer.size,
                    buffers_.pixel_depth.deviceBuffer.allocSize,
                    __FILE__,
                    __LINE__),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        pixel_info.buffer = color_buffer.buffer;
        pixel_info.offset = color_buffer.offset;
        pixel_info.range = color_buffer.size;
        VkDescriptorBufferInfo depth_info{};
        depth_info.buffer = buffers_.pixel_depth.deviceBuffer.buffer;
        depth_info.offset = buffers_.pixel_depth.deviceBuffer.offset;
        depth_info.range = buffers_.pixel_depth.deviceBuffer.size;
        VkDescriptorImageInfo image_info{};
        image_info.imageView = output.image.view;
        image_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkDescriptorImageInfo depth_image_info{};
        depth_image_info.imageView = output.depth_image.view;
        depth_image_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        std::array<VkWriteDescriptorSet, 4> writes{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstBinding = 0;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].descriptorCount = 1;
        writes[0].pBufferInfo = &pixel_info;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstBinding = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].descriptorCount = 1;
        writes[1].pBufferInfo = &depth_info;
        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstBinding = 2;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[2].descriptorCount = 1;
        writes[2].pImageInfo = &image_info;
        writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[3].dstBinding = 3;
        writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[3].descriptorCount = 1;
        writes[3].pImageInfo = &depth_image_info;

        std::array<VkBufferMemoryBarrier2, 2> pixel_barriers{};
        pixel_barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        pixel_barriers[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        pixel_barriers[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        pixel_barriers[0].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        pixel_barriers[0].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        pixel_barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pixel_barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pixel_barriers[0].buffer = color_buffer.buffer;
        pixel_barriers[0].offset = color_buffer.offset;
        pixel_barriers[0].size = color_buffer.size;
        pixel_barriers[1] = pixel_barriers[0];
        pixel_barriers[1].buffer = buffers_.pixel_depth.deviceBuffer.buffer;
        pixel_barriers[1].offset = buffers_.pixel_depth.deviceBuffer.offset;
        pixel_barriers[1].size = buffers_.pixel_depth.deviceBuffer.size;
        VkDependencyInfo pixel_dep{};
        pixel_dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        pixel_dep.bufferMemoryBarrierCount = static_cast<std::uint32_t>(pixel_barriers.size());
        pixel_dep.pBufferMemoryBarriers = pixel_barriers.data();
        vkCmdPipelineBarrier2(cmd, &pixel_dep);

        constexpr AccessScope compute_storage_write{
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        };
        transitionToProducer(output.image.image,
                             VK_IMAGE_LAYOUT_GENERAL,
                             compute_storage_write);
        transitionToProducer(output.depth_image.image,
                             VK_IMAGE_LAYOUT_GENERAL,
                             compute_storage_write);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compose_->pipeline);
        context.vkCmdPushDescriptorSet()(cmd,
                                         VK_PIPELINE_BIND_POINT_COMPUTE,
                                         compose_->pipeline_layout,
                                         0,
                                         static_cast<std::uint32_t>(writes.size()),
                                         writes.data());
        // Internal Vulkan viewport/split-view compositing uses premultiplied alpha (mode 2) so
        // bilinear filtering and spatial sharpening never mix empty backdrop pixels into edges;
        // external PNG/video readback (OutputSlot::Preview) keeps straight alpha (mode 1).
        const std::uint32_t transparent_mode =
            !transparent_background ? 0u : (output_slot == OutputSlot::Preview ? 1u : 2u);
        ComposePushConstants push{
            .width = uniforms.image_width,
            .height = uniforms.image_height,
            .transparent_background = transparent_mode,
            .depth_view = depth_view ? 1u : 0u,
            .background = glm::vec4(background, 1.0f),
            .depth_min = depth_min,
            .depth_max = depth_max,
            .depth_visualization_mode = static_cast<std::uint32_t>(depth_visualization_mode),
            .color_exposure = uniforms.color_exposure,
            .color_tonemapping = uniforms.color_tonemapping,
            .splat_render_profile = uniforms.splat_render_profile,
            .normal_view = normal_view ? 1u : 0u,
            .normal_intrinsics = {uniforms.fx, uniforms.fy, uniforms.cx, uniforms.cy},
            .normal_camera = {uniforms.camera_width, uniforms.camera_height, uniforms.render_origin_x, uniforms.render_origin_y},
            .normal_projection = {uniforms.camera_model, 0u, 0u, 0u},
        };
        vkCmdPushConstants(cmd,
                           compose_->pipeline_layout,
                           VK_SHADER_STAGE_COMPUTE_BIT,
                           0,
                           sizeof(push),
                           &push);
        const std::uint32_t group_x = _CEIL_DIV(uniforms.image_width, 16);
        const std::uint32_t group_y = _CEIL_DIV(uniforms.image_height, 16);
        constexpr std::uint32_t group_z = 1;
        if (group_x == 0 || group_y == 0 ||
            group_x > compose_->max_group_count[0] ||
            group_y > compose_->max_group_count[1] ||
            group_z > compose_->max_group_count[2]) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = std::format(
                    "VkSplat compose dispatch groups must be non-zero and within maxComputeWorkGroupCount (groups=[{},{},{}], max=[{},{},{}], image={}x{}, local_size=16x16) ({}:{})",
                    group_x,
                    group_y,
                    group_z,
                    compose_->max_group_count[0],
                    compose_->max_group_count[1],
                    compose_->max_group_count[2],
                    uniforms.image_width,
                    uniforms.image_height,
                    __FILE__,
                    __LINE__),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        vkCmdDispatch(cmd, group_x, group_y, group_z);
        releaseToFragmentSampling(output.image.image, compute_storage_write);
        releaseToFragmentSampling(output.depth_image.image, compute_storage_write);
        output.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        output.depth_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        output.generation = ring_.bumpGeneration(output_index);
        ring_.markLatest(output_index, output_ring_slot);
        return {};
    }

    std::expected<void, std::string> VksplatViewportRenderer::ensureReadbackContext() const {
        if (!context_ || context_->device() == VK_NULL_HANDLE) {
            return std::unexpected("VkSplat readback context requested before device initialization");
        }
        if (readback_graphics_pool_ != VK_NULL_HANDLE && readback_timeline_ != VK_NULL_HANDLE) {
            return {};
        }
        const VkDevice device = context_->device();

        auto create_pool = [&](const uint32_t family,
                               VkCommandPool& pool,
                               const std::string_view name) -> std::expected<void, std::string> {
            if (pool != VK_NULL_HANDLE) {
                return {};
            }
            VkCommandPoolCreateInfo pool_info{};
            pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pool_info.queueFamilyIndex = family;
            if (const VkResult r = vkCreateCommandPool(device, &pool_info, nullptr, &pool);
                r != VK_SUCCESS) {
                return std::unexpected(vkError(
                    "vkCreateCommandPool(readback)",
                    r,
                    std::format("VkSplat readback command-pool creation failed (device={:#x}, queue_family={}, name={})",
                                vkHandleValue(device),
                                family,
                                name)));
            }
            context_->setDebugObjectName(VK_OBJECT_TYPE_COMMAND_POOL, pool, name);
            return {};
        };

        if (const auto g = create_pool(context_->graphicsQueueFamily(),
                                       readback_graphics_pool_,
                                       "vksplat.readback.pool.graphics");
            !g) {
            return g;
        }
        if (context_->hasDedicatedTransferQueue()) {
            if (const auto t = create_pool(context_->transferQueueFamily(),
                                           readback_transfer_pool_,
                                           "vksplat.readback.pool.transfer");
                !t) {
                return t;
            }
        }

        for (std::size_t i = 0; i < readback_slots_.size(); ++i) {
            auto& slot = readback_slots_[i];
            if (slot.graphics_cmd == VK_NULL_HANDLE) {
                VkCommandBufferAllocateInfo command_info{};
                command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                command_info.commandPool = readback_graphics_pool_;
                command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                command_info.commandBufferCount = 1;
                if (const VkResult r =
                        vkAllocateCommandBuffers(device, &command_info, &slot.graphics_cmd);
                    r != VK_SUCCESS) {
                    return std::unexpected(vkError(
                        "vkAllocateCommandBuffers(readback graphics)",
                        r,
                        std::format("cell={}", i)));
                }
                context_->setDebugObjectNamef(VK_OBJECT_TYPE_COMMAND_BUFFER,
                                              slot.graphics_cmd,
                                              "vksplat.readback.cmd.graphics[{}]",
                                              i);
            }
            if (readback_transfer_pool_ != VK_NULL_HANDLE && slot.transfer_cmd == VK_NULL_HANDLE) {
                VkCommandBufferAllocateInfo command_info{};
                command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                command_info.commandPool = readback_transfer_pool_;
                command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                command_info.commandBufferCount = 1;
                if (const VkResult r =
                        vkAllocateCommandBuffers(device, &command_info, &slot.transfer_cmd);
                    r != VK_SUCCESS) {
                    return std::unexpected(vkError(
                        "vkAllocateCommandBuffers(readback transfer)",
                        r,
                        std::format("cell={}", i)));
                }
                context_->setDebugObjectNamef(VK_OBJECT_TYPE_COMMAND_BUFFER,
                                              slot.transfer_cmd,
                                              "vksplat.readback.cmd.transfer[{}]",
                                              i);
            }
        }

        if (readback_timeline_ == VK_NULL_HANDLE) {
            VkSemaphoreTypeCreateInfo type_info{};
            type_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
            type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            type_info.initialValue = 0;
            VkSemaphoreCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            info.pNext = &type_info;
            if (const VkResult r = vkCreateSemaphore(device, &info, nullptr, &readback_timeline_);
                r != VK_SUCCESS) {
                return std::unexpected(vkError(
                    "vkCreateSemaphore(vksplat.timeline.readback)",
                    r));
            }
            context_->setDebugObjectName(VK_OBJECT_TYPE_SEMAPHORE,
                                         readback_timeline_,
                                         "vksplat.timeline.readback");
            next_readback_ticket_ = 0;
        }
        return {};
    }

    std::expected<void, std::string> VksplatViewportRenderer::ensureReadbackSlotStaging(
        VulkanContext& context,
        const std::size_t cell,
        const VkDeviceSize required_bytes) const {
        if (required_bytes == 0) {
            return std::unexpected("VkSplat readback staging buffer requested with zero bytes");
        }
        if (cell >= readback_slots_.size()) {
            return std::unexpected("VkSplat readback staging cell out of range");
        }
        auto& slot = readback_slots_[cell];
        if (slot.staging_buffer != VK_NULL_HANDLE &&
            slot.staging_capacity >= required_bytes &&
            slot.staging_info.pMappedData != nullptr) {
            return {};
        }

        constexpr VkDeviceSize kReadbackAlignment = VkDeviceSize{64} << 10;
        const VkDeviceSize current_growth =
            slot.staging_capacity > std::numeric_limits<VkDeviceSize>::max() / 3u
                ? slot.staging_capacity
                : slot.staging_capacity + slot.staging_capacity / 2u;
        const VkDeviceSize target = std::max(required_bytes, current_growth);
        if (target > std::numeric_limits<VkDeviceSize>::max() - (kReadbackAlignment - 1u)) {
            return std::unexpected("VkSplat readback staging capacity overflow");
        }
        const VkDeviceSize capacity =
            ((target + kReadbackAlignment - 1u) / kReadbackAlignment) * kReadbackAlignment;

        VkBufferCreateInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = capacity;
        buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo alloc_info{};
        alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        alloc_info.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT;

        VkBuffer new_buffer = VK_NULL_HANDLE;
        VmaAllocation new_allocation = VK_NULL_HANDLE;
        VmaAllocationInfo new_info{};
        const VkResult result = vmaCreateBuffer(
            context.allocator(),
            &buffer_info,
            &alloc_info,
            &new_buffer,
            &new_allocation,
            &new_info);
        if (result != VK_SUCCESS || new_buffer == VK_NULL_HANDLE) {
            return std::unexpected(vkError(
                "vmaCreateBuffer(readback staging)",
                result,
                std::format("cell={}, required={}, capacity={}", cell, required_bytes, capacity)));
        }
        if (new_info.pMappedData == nullptr || new_info.size < capacity) {
            vmaDestroyBuffer(context.allocator(), new_buffer, new_allocation);
            return std::unexpected(std::format(
                "VkSplat readback staging must be mapped (cell={}, capacity={})",
                cell,
                capacity));
        }
        context.setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                    new_buffer,
                                    "vksplat.readback.staging[{}][{}]",
                                    cell,
                                    capacity);

        if (slot.staging_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator(), slot.staging_buffer, slot.staging_allocation);
        }
        slot.staging_buffer = new_buffer;
        slot.staging_allocation = new_allocation;
        slot.staging_info = new_info;
        slot.staging_capacity = capacity;

        std::size_t total = 0;
        for (const auto& s : readback_slots_) {
            total += static_cast<std::size_t>(s.staging_info.size);
        }
        lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
            "vulkan.vksplat.readback_buffer",
            "shared",
            total);
        return {};
    }

    std::expected<std::size_t, std::string> VksplatViewportRenderer::acquireReadbackCell() const {
        // Reclaim failed cells whose timeline is already complete before acquire.
        reclaimCompletedFailedReadbackCells();
        if (auto free = readback_ring_.tryAcquireCell(); free.has_value()) {
            return *free;
        }
        // Ring-full: bounded-wait the oldest active (Outstanding or Failed) ticket.
        const auto oldest = readback_ring_.oldestActiveCell();
        if (!oldest.has_value()) {
            return std::unexpected("VkSplat readback ring full with no active tickets");
        }
        readback_ring_.noteRingFullWait();
        const std::uint64_t ticket = readback_ring_.cell(*oldest).ticket_value;
        const auto state = readback_ring_.cell(*oldest).state;
        LOG_PERF("vksplat.readback.ring_full_wait ticket={} state={} (must be 0 steady-state)",
                 ticket,
                 state == ReadbackTicketRing::State::Failed ? "Failed" : "Outstanding");
        if (state == ReadbackTicketRing::State::Failed) {
            // Wait timeline only — do not deliver; free once complete.
            if (const auto waited =
                    waitReadbackTimelineValue(ticket, "vksplat.readback.reclaim_failed");
                !waited) {
                return std::unexpected(waited.error());
            }
            readback_ring_.freeCell(*oldest);
        } else if (const auto waited = waitReadbackTicketLocked(ticket); !waited) {
            // Wait failed → markFailed left the cell pinned; try reclaim if timeline advanced.
            reclaimCompletedFailedReadbackCells();
            if (auto free = readback_ring_.tryAcquireCell(); free.has_value()) {
                return *free;
            }
            return std::unexpected(waited.error());
        }
        reclaimCompletedFailedReadbackCells();
        if (auto free = readback_ring_.tryAcquireCell(); free.has_value()) {
            return *free;
        }
        return std::unexpected("VkSplat readback ring still full after waiting oldest ticket");
    }

    std::expected<std::uint64_t, std::string> VksplatViewportRenderer::submitReadbackTicket(
        VulkanContext& /*context*/,
        const std::size_t cell,
        const VkCommandBuffer command_buffer,
        const VkQueue submit_queue,
        const std::uint64_t completion_value,
        const VkPipelineStageFlags wait_stage,
        ReadbackTicketRing::TicketMeta meta,
        const std::string_view validation_label,
        const std::string_view operation_label,
        const std::source_location location) const {
        const auto submit_t0 = std::chrono::steady_clock::now();
        if (readback_timeline_ == VK_NULL_HANDLE) {
            return std::unexpected("VkSplat readback timeline missing");
        }
        if (next_readback_ticket_ == std::numeric_limits<std::uint64_t>::max()) {
            return std::unexpected("VkSplat readback ticket counter exhausted");
        }
        const std::uint64_t ticket = ++next_readback_ticket_;
        meta.ticket_value = ticket;

        VkSubmitInfo submit_info{};
        submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &command_buffer;
        TimelineSubmitWait render_wait{};
        render_wait.attach(
            submit_info,
            vulkan_render_complete_timeline_,
            completion_value,
            wait_stage,
            readback_timeline_,
            ticket);

        if (auto error = validateQueueSubmit(
                validation_label, submit_queue, submit_info, VK_NULL_HANDLE, false, location)) {
            return std::unexpected(std::move(*error));
        }

        const VkResult result = lfs::rendering::vk_queue_submit_synced(submit_queue, 1, &submit_info, VK_NULL_HANDLE);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError(
                std::format("vkQueueSubmit({})", operation_label),
                result,
                std::string_view{},
                location));
        }
        try {
            readback_ring_.markSubmitted(cell, std::move(meta));
        } catch (const std::exception& e) {
            if (context_)
                context_->noteFailure(e);
            return std::unexpected(std::format(
                "VkSplat {} readback ticket bookkeeping failed: {}",
                operation_label,
                e.what()));
        }
        LOG_PERF("vksplat.readback.submit_us={}",
                 std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - submit_t0)
                     .count());
        return ticket;
    }

    std::expected<void, std::string> VksplatViewportRenderer::waitReadbackTimelineValue(
        const std::uint64_t value,
        const std::string_view fingerprint) const {
        if (readback_timeline_ == VK_NULL_HANDLE || value == 0) {
            return std::unexpected("VkSplat readback timeline wait missing handle/value");
        }
        std::uint64_t current = 0;
        if (vkGetSemaphoreCounterValue(context_->device(), readback_timeline_, &current) ==
                VK_SUCCESS &&
            current >= value) {
            return {};
        }
        const auto wait_t0 = std::chrono::steady_clock::now();
        VkSemaphoreWaitInfo wait_info{};
        wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wait_info.semaphoreCount = 1;
        wait_info.pSemaphores = &readback_timeline_;
        wait_info.pValues = &value;
        lfs::rendering::WaitContext wait_ctx;
        wait_ctx.fingerprint = fingerprint;
        wait_ctx.owner_quarantine_flag = &gpu_wait_quarantined_;
        auto wait_outcome = lfs::rendering::wait_semaphores_bounded(
            context_->device(),
            wait_info,
            std::stop_token{},
            lfs::rendering::VulkanWaitPolicy{},
            wait_ctx);
        LOG_PERF("vksplat.readback.ticket_wait_us={} fingerprint={}",
                 std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - wait_t0)
                     .count(),
                 fingerprint);
        if (!wait_outcome.has_value() ||
            *wait_outcome != lfs::rendering::WaitOutcome::Ready) {
            // AMB-4: non-Ready keeps persistent error / quarantine; no manufactured Ready.
            return std::unexpected(std::format(
                "VkSplat readback timeline wait did not reach Ready "
                "(semaphore={:#x}, value={}): {}",
                lfs::rendering::vkHandleValue(readback_timeline_),
                value,
                formatWaitFailure(wait_outcome)));
        }
        return {};
    }

    std::expected<void, std::string> VksplatViewportRenderer::deliverReadbackTicket(
        const std::size_t cell) const {
        auto& meta = readback_ring_.cell(cell);
        auto& slot = readback_slots_[cell];
        if (meta.state != ReadbackTicketRing::State::Outstanding) {
            if (meta.state == ReadbackTicketRing::State::Failed) {
                return std::unexpected(meta.error.empty() ? "readback ticket failed" : meta.error);
            }
            return std::unexpected("readback ticket not outstanding for delivery");
        }
        const VkResult inv = vmaInvalidateAllocation(
            context_->allocator(),
            slot.staging_allocation,
            0,
            static_cast<VkDeviceSize>(meta.byte_count));
        if (inv != VK_SUCCESS) {
            readback_ring_.markFailed(cell, vkError("vmaInvalidateAllocation(readback)", inv));
            return std::unexpected(readback_ring_.cell(cell).error);
        }
        const auto* const src = static_cast<const std::uint8_t*>(slot.staging_info.pMappedData);
        if (src == nullptr) {
            readback_ring_.markFailed(cell, "readback staging mapped pointer is null");
            return std::unexpected(readback_ring_.cell(cell).error);
        }

        using DeliveryKind = ReadbackTicketRing::DeliveryKind;
        // Never copy into a cleared or abandoned destination.
        switch (meta.delivery) {
        case DeliveryKind::DepthSample: {
            if (meta.dest == nullptr || meta.byte_count < sizeof(float)) {
                readback_ring_.markFailed(cell, "depth sample delivery missing destination");
                return std::unexpected(readback_ring_.cell(cell).error);
            }
            assert(meta.dest != nullptr && "deliver must not write a cleared dest");
            std::memcpy(meta.dest, src, sizeof(float));
            break;
        }
        case DeliveryKind::DepthFloatPlane: {
            if (meta.dest == nullptr) {
                readback_ring_.markFailed(cell, "depth plane delivery missing destination");
                return std::unexpected(readback_ring_.cell(cell).error);
            }
            assert(meta.dest != nullptr && "deliver must not write a cleared dest");
            std::memcpy(meta.dest, src, static_cast<std::size_t>(meta.byte_count));
            break;
        }
        case DeliveryKind::ColorHwc: {
            if (meta.dest == nullptr) {
                readback_ring_.markFailed(cell, "color HWC delivery missing destination");
                return std::unexpected(readback_ring_.cell(cell).error);
            }
            assert(meta.dest != nullptr && "deliver must not write a cleared dest");
            const std::size_t src_row_pixels = static_cast<std::size_t>(meta.width);
            const std::size_t dst_row_pixels = static_cast<std::size_t>(meta.dest_width);
            const std::size_t dst_channels = static_cast<std::size_t>(meta.dest_channels);
            if (meta.dest_is_float) {
                auto* const dst = static_cast<float*>(meta.dest);
                for (int row = 0; row < meta.height; ++row) {
                    const auto* const src_row =
                        src + static_cast<std::size_t>(row) * src_row_pixels * 4u;
                    auto* const dst_row =
                        dst + ((static_cast<std::size_t>(meta.dest_y + row) * dst_row_pixels +
                                static_cast<std::size_t>(meta.dest_x)) *
                               dst_channels);
                    for (int col = 0; col < meta.width; ++col) {
                        const std::size_t s = static_cast<std::size_t>(col) * 4u;
                        const std::size_t d = static_cast<std::size_t>(col) * dst_channels;
                        dst_row[d] = static_cast<float>(src_row[s]) / 255.0f;
                        dst_row[d + 1u] = static_cast<float>(src_row[s + 1u]) / 255.0f;
                        dst_row[d + 2u] = static_cast<float>(src_row[s + 2u]) / 255.0f;
                        if (dst_channels == 4u) {
                            dst_row[d + 3u] = static_cast<float>(src_row[s + 3u]) / 255.0f;
                        }
                    }
                }
            } else {
                auto* const dst = static_cast<std::uint8_t*>(meta.dest);
                for (int row = 0; row < meta.height; ++row) {
                    const auto* const src_row =
                        src + static_cast<std::size_t>(row) * src_row_pixels * 4u;
                    auto* const dst_row =
                        dst + ((static_cast<std::size_t>(meta.dest_y + row) * dst_row_pixels +
                                static_cast<std::size_t>(meta.dest_x)) *
                               dst_channels);
                    if (dst_channels == 4u) {
                        std::memcpy(dst_row, src_row, src_row_pixels * 4u);
                        continue;
                    }
                    for (int col = 0; col < meta.width; ++col) {
                        const std::size_t s = static_cast<std::size_t>(col) * 4u;
                        const std::size_t d = static_cast<std::size_t>(col) * dst_channels;
                        dst_row[d] = src_row[s];
                        dst_row[d + 1u] = src_row[s + 1u];
                        dst_row[d + 2u] = src_row[s + 2u];
                    }
                }
            }
            break;
        }
        }
        readback_ring_.freeCell(cell);
        return {};
    }

    std::expected<VksplatViewportRenderer::ReadbackTicketStatus, std::string>
    VksplatViewportRenderer::pollReadbackTicketLocked(const std::uint64_t ticket) const {
        reclaimCompletedFailedReadbackCells();
        auto* meta = readback_ring_.findByTicket(ticket);
        if (meta == nullptr) {
            return ReadbackTicketStatus::Failed;
        }
        if (meta->state == ReadbackTicketRing::State::Failed) {
            return std::unexpected(meta->error.empty() ? "readback ticket failed" : meta->error);
        }
        if (meta->state != ReadbackTicketRing::State::Outstanding) {
            return ReadbackTicketStatus::Failed;
        }
        // Locate cell index (needed for markFailed on poll error and for deliver).
        std::size_t cell = ReadbackTicketRing::kRingSize;
        for (std::size_t i = 0; i < ReadbackTicketRing::kRingSize; ++i) {
            if (readback_ring_.cell(i).ticket_value == ticket) {
                cell = i;
                break;
            }
        }
        if (cell >= ReadbackTicketRing::kRingSize) {
            return std::unexpected("readback ticket cell lost");
        }
        std::uint64_t current = 0;
        if (vkGetSemaphoreCounterValue(context_->device(), readback_timeline_, &current) !=
            VK_SUCCESS) {
            // Do not leave an outstanding cell with a host destination that may be cleared.
            readback_ring_.markFailed(
                cell, "vkGetSemaphoreCounterValue(readback timeline) failed");
            return std::unexpected(readback_ring_.cell(cell).error);
        }
        if (current < ticket) {
            return ReadbackTicketStatus::NotReady;
        }
        if (const auto delivered = deliverReadbackTicket(cell); !delivered) {
            return std::unexpected(delivered.error());
        }
        return ReadbackTicketStatus::Ready;
    }

    std::expected<void, std::string> VksplatViewportRenderer::waitReadbackTicketLocked(
        const std::uint64_t ticket) const {
        auto* meta = readback_ring_.findByTicket(ticket);
        if (meta == nullptr) {
            return std::unexpected("unknown readback ticket");
        }
        if (meta->state == ReadbackTicketRing::State::Failed) {
            return std::unexpected(meta->error.empty() ? "readback ticket failed" : meta->error);
        }
        if (const auto waited =
                waitReadbackTimelineValue(ticket, "vksplat.readback.wait_ticket");
            !waited) {
            readback_ring_.markFailed(
                // find cell
                [&]() -> std::size_t {
                    for (std::size_t i = 0; i < ReadbackTicketRing::kRingSize; ++i) {
                        if (readback_ring_.cell(i).ticket_value == ticket) {
                            return i;
                        }
                    }
                    return 0;
                }(),
                waited.error());
            return std::unexpected(waited.error());
        }
        const auto polled = pollReadbackTicketLocked(ticket);
        if (!polled) {
            return std::unexpected(polled.error());
        }
        if (*polled != ReadbackTicketStatus::Ready) {
            return std::unexpected("readback ticket not Ready after timeline wait");
        }
        return {};
    }

    std::expected<VksplatViewportRenderer::ReadbackTicketStatus, std::string>
    VksplatViewportRenderer::pollReadbackTicket(const std::uint64_t ticket) const {
        std::lock_guard<std::mutex> lock(readback_mutex_);
        return pollReadbackTicketLocked(ticket);
    }

    std::expected<void, std::string> VksplatViewportRenderer::waitReadbackTicket(
        const std::uint64_t ticket) const {
        std::lock_guard<std::mutex> lock(readback_mutex_);
        return waitReadbackTicketLocked(ticket);
    }

    void VksplatViewportRenderer::abandonReadbackTicket(const std::uint64_t ticket) const {
        if (ticket == 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(readback_mutex_);
        auto* meta = readback_ring_.findByTicket(ticket);
        if (meta == nullptr) {
            return;
        }
        std::size_t cell = ReadbackTicketRing::kRingSize;
        for (std::size_t i = 0; i < ReadbackTicketRing::kRingSize; ++i) {
            if (readback_ring_.cell(i).ticket_value == ticket) {
                cell = i;
                break;
            }
        }
        if (cell >= ReadbackTicketRing::kRingSize) {
            return;
        }
        // Clear the destination under the ring lock before the host drops storage.
        meta->dest = nullptr;
        if (meta->state == ReadbackTicketRing::State::Outstanding) {
            readback_ring_.markFailed(cell, "readback ticket abandoned by host");
        }
        reclaimCompletedFailedReadbackCells();
    }

    std::size_t VksplatViewportRenderer::outstandingReadbackTickets() const {
        std::lock_guard<std::mutex> lock(readback_mutex_);
        return readback_ring_.outstandingCount();
    }

    std::uint64_t VksplatViewportRenderer::readbackRingFullWaitCount() const {
        std::lock_guard<std::mutex> lock(readback_mutex_);
        return readback_ring_.ringFullWaitCount();
    }

    std::uint64_t VksplatViewportRenderer::readbackCellPinWaitCount() const {
        std::lock_guard<std::mutex> lock(readback_mutex_);
        return readback_ring_.cellPinWaitCount();
    }

    lfs::Result<glm::ivec2> VksplatViewportRenderer::latestOutputImageSize(
        const OutputSlot output_slot) const {
        std::lock_guard<std::mutex> readback_lock(readback_mutex_);
        if (!context_) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = "VkSplat output size requested before renderer initialization",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        const auto& output = ring_.latestSlot(outputSlotIndex(output_slot));
        if (output.image.image == VK_NULL_HANDLE ||
            output.size.x <= 0 ||
            output.size.y <= 0) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::NotFound,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = "VkSplat output size requested for an empty output slot",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        if (output.image.format != VK_FORMAT_R8G8B8A8_UNORM) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Unsupported,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = "VkSplat output readback only supports RGBA8 output images",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        return output.size;
    }

    std::expected<std::shared_ptr<lfs::core::Tensor>, std::string>
    VksplatViewportRenderer::readOutputImage(VulkanContext& context, const OutputSlot output_slot) const {
        const auto size = latestOutputImageSize(output_slot);
        if (!size) {
            return std::unexpected(legacyErrorString(size.error()));
        }

        auto tensor = lfs::core::Tensor::empty(
            {static_cast<std::size_t>(size->y), static_cast<std::size_t>(size->x), std::size_t{3}},
            lfs::core::Device::CPU,
            lfs::core::DataType::Float32);
        if (!tensor.is_valid()) {
            return std::unexpected("VkSplat output readback failed to allocate CPU float RGB tensor");
        }

        auto ok = readOutputImageIntoCpuHwc(context, output_slot, tensor, 0, 0);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        return std::make_shared<lfs::core::Tensor>(std::move(tensor));
    }

    std::expected<std::shared_ptr<lfs::core::Tensor>, std::string>
    VksplatViewportRenderer::readOutputImageRgba(VulkanContext& context, const OutputSlot output_slot) const {
        const auto size = latestOutputImageSize(output_slot);
        if (!size) {
            return std::unexpected(legacyErrorString(size.error()));
        }

        auto tensor = lfs::core::Tensor::empty(
            {static_cast<std::size_t>(size->y), static_cast<std::size_t>(size->x), std::size_t{4}},
            lfs::core::Device::CPU,
            lfs::core::DataType::Float32);
        if (!tensor.is_valid()) {
            return std::unexpected("VkSplat output readback failed to allocate CPU float RGBA tensor");
        }

        auto ok = readOutputImageIntoCpuHwc(context, output_slot, tensor, 0, 0);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        return std::make_shared<lfs::core::Tensor>(std::move(tensor));
    }

    std::expected<std::shared_ptr<lfs::core::Tensor>, std::string>
    VksplatViewportRenderer::readOutputImageRgb8(VulkanContext& context, const OutputSlot output_slot) const {
        const auto size = latestOutputImageSize(output_slot);
        if (!size) {
            return std::unexpected(legacyErrorString(size.error()));
        }

        auto tensor = lfs::core::Tensor::empty(
            {static_cast<std::size_t>(size->y), static_cast<std::size_t>(size->x), std::size_t{3}},
            lfs::core::Device::CPU,
            lfs::core::DataType::UInt8);
        if (!tensor.is_valid()) {
            return std::unexpected("VkSplat output readback failed to allocate CPU uint8 RGB tensor");
        }

        auto ok = readOutputImageIntoCpuHwc(context, output_slot, tensor, 0, 0);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        return std::make_shared<lfs::core::Tensor>(std::move(tensor));
    }

    std::expected<std::shared_ptr<lfs::core::Tensor>, std::string>
    VksplatViewportRenderer::readOutputImageRgba8(VulkanContext& context, const OutputSlot output_slot) const {
        const auto size = latestOutputImageSize(output_slot);
        if (!size) {
            return std::unexpected(legacyErrorString(size.error()));
        }

        auto tensor = lfs::core::Tensor::empty(
            {static_cast<std::size_t>(size->y), static_cast<std::size_t>(size->x), std::size_t{4}},
            lfs::core::Device::CPU,
            lfs::core::DataType::UInt8);
        if (!tensor.is_valid()) {
            return std::unexpected("VkSplat output readback failed to allocate CPU uint8 RGBA tensor");
        }

        auto ok = readOutputImageIntoCpuHwc(context, output_slot, tensor, 0, 0);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        return std::make_shared<lfs::core::Tensor>(std::move(tensor));
    }

    std::expected<std::shared_ptr<lfs::core::Tensor>, std::string>
    VksplatViewportRenderer::readPreviewDepth(VulkanContext& context, const OutputSlot output_slot) const {
        const auto readback_t0 = std::chrono::steady_clock::now();
        const auto size = latestOutputImageSize(output_slot);
        if (!size) {
            return std::unexpected(legacyErrorString(size.error()));
        }

        std::lock_guard<std::mutex> readback_lock(readback_mutex_);
        if (!context_) {
            return std::unexpected("VkSplat depth readback requested before renderer initialization");
        }
        if (&context != context_) {
            return std::unexpected("VkSplat depth readback received a different Vulkan context");
        }
        // Produce ordering is the timeline wait on the readback submit.

        const auto& output = ring_.latestSlot(outputSlotIndex(output_slot));
        const std::uint64_t completion_value =
            std::max(output.completion_value, last_submitted_render_value_.load(std::memory_order_acquire));
        if (vulkan_render_complete_timeline_ == VK_NULL_HANDLE || completion_value == 0) {
            return std::unexpected(
                "VkSplat depth readback has no submitted render completion to wait on");
        }

        const auto& depth_buffer = buffers_.pixel_depth.deviceBuffer;
        const std::size_t pixel_count =
            static_cast<std::size_t>(size->x) * static_cast<std::size_t>(size->y);
        const VkDeviceSize byte_count = static_cast<VkDeviceSize>(pixel_count) * sizeof(float);
        if (depth_buffer.size < byte_count || !depth_buffer.containsRange(0, byte_count)) {
            return std::unexpected(std::format(
                "VkSplat depth readback requires a live pixel-depth buffer with a copy range inside its view and backing buffer (buffer={:#x}, backing_size={}, view_offset={}, view_capacity={}, view_size={}, required_bytes={}, image_size={}x{}, label='{}') ({}:{})",
                vkHandleValue(depth_buffer.buffer),
                depth_buffer.allocSize,
                depth_buffer.offset,
                depth_buffer.capacity,
                depth_buffer.size,
                byte_count,
                size->x,
                size->y,
                depth_buffer.label != nullptr ? depth_buffer.label : "<unnamed>",
                __FILE__,
                __LINE__));
        }

        if (const auto ready = ensureReadbackContext(); !ready) {
            return std::unexpected(ready.error());
        }
        const auto cell_or = acquireReadbackCell();
        if (!cell_or) {
            return std::unexpected(cell_or.error());
        }
        const std::size_t cell = *cell_or;
        if (const auto staging_ready = ensureReadbackSlotStaging(context, cell, byte_count);
            !staging_ready) {
            return std::unexpected(staging_ready.error());
        }

        // pixel_depth buffers are EXCLUSIVE on the graphics family — stay on graphics.
        auto& slot = readback_slots_[cell];
        const VkCommandBuffer command_buffer = slot.graphics_cmd;
        VkResult result = vkResetCommandBuffer(command_buffer, 0);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError("vkResetCommandBuffer(VkSplat depth readback)", result));
        }
        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        result = vkBeginCommandBuffer(command_buffer, &begin_info);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError("vkBeginCommandBuffer(VkSplat depth readback)", result));
        }

        VkBufferMemoryBarrier2 depth_barrier{};
        depth_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        depth_barrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        depth_barrier.srcAccessMask = VK_ACCESS_2_NONE;
        depth_barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        depth_barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        depth_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        depth_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        depth_barrier.buffer = depth_buffer.buffer;
        depth_barrier.offset = depth_buffer.offset;
        depth_barrier.size = byte_count;
        VkDependencyInfo depth_dependency{};
        depth_dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        depth_dependency.bufferMemoryBarrierCount = 1;
        depth_dependency.pBufferMemoryBarriers = &depth_barrier;
        vkCmdPipelineBarrier2(command_buffer, &depth_dependency);

        VkBufferCopy copy_region{};
        copy_region.srcOffset = depth_buffer.offset;
        copy_region.dstOffset = 0;
        copy_region.size = byte_count;
        vkCmdCopyBuffer(command_buffer, depth_buffer.buffer, slot.staging_buffer, 1, &copy_region);

        result = vkEndCommandBuffer(command_buffer);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError("vkEndCommandBuffer(VkSplat depth readback)", result));
        }

        auto tensor = lfs::core::Tensor::empty(
            {static_cast<std::size_t>(size->y), static_cast<std::size_t>(size->x)},
            lfs::core::Device::CPU,
            lfs::core::DataType::Float32);
        if (!tensor.is_valid()) {
            return std::unexpected("VkSplat depth readback failed to allocate CPU tensor");
        }
        auto* const dst = tensor.ptr<float>();
        if (dst == nullptr) {
            return std::unexpected("VkSplat depth readback has null destination");
        }

        ReadbackTicketRing::TicketMeta meta{};
        meta.ring_cell = ring_.latestRingSlot(outputSlotIndex(output_slot));
        meta.byte_count = byte_count;
        meta.width = size->x;
        meta.height = size->y;
        meta.delivery = ReadbackTicketRing::DeliveryKind::DepthFloatPlane;
        meta.dest = dst;

        const auto ticket = submitReadbackTicket(
            context,
            cell,
            command_buffer,
            context.graphicsQueue(),
            completion_value,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            std::move(meta),
            "VkSplat depth readback submit",
            "VkSplat depth readback");
        if (!ticket) {
            return std::unexpected(ticket.error());
        }
        if (const auto waited = waitReadbackTicketLocked(*ticket); !waited) {
            return std::unexpected(waited.error());
        }
        LOG_PERF("vksplat.readback.readPreviewDepth took_us={}",
                 std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - readback_t0)
                     .count());
        return std::make_shared<lfs::core::Tensor>(std::move(tensor));
    }

    std::expected<std::uint64_t, std::string>
    VksplatViewportRenderer::submitReadOutputDepthImageTicket(
        VulkanContext& context,
        const OutputSlot output_slot,
        lfs::core::Tensor& destination) const {
        std::lock_guard<std::mutex> readback_lock(readback_mutex_);
        if (!context_) {
            return std::unexpected("VkSplat output depth readback requested before renderer initialization");
        }
        if (&context != context_) {
            return std::unexpected("VkSplat output depth readback received a different Vulkan context");
        }
        // Produce ordering is the timeline wait on the readback submit.

        const auto& output = ring_.latestSlot(outputSlotIndex(output_slot));
        if (output.depth_image.image == VK_NULL_HANDLE ||
            output.size.x <= 0 ||
            output.size.y <= 0) {
            return std::unexpected("VkSplat output depth readback requested for an empty output slot");
        }
        if (output.depth_image.format != VK_FORMAT_R32_SFLOAT) {
            return std::unexpected("VkSplat output depth readback only supports R32F depth images");
        }
        if (vulkan_render_complete_timeline_ == VK_NULL_HANDLE || output.completion_value == 0) {
            return std::unexpected(
                "VkSplat output depth readback has no submitted image producer to wait on");
        }
        if (!destination.is_valid() ||
            destination.device() != lfs::core::Device::CPU ||
            destination.dtype() != lfs::core::DataType::Float32 ||
            destination.ndim() != 2 ||
            static_cast<int>(destination.size(0)) != output.size.y ||
            static_cast<int>(destination.size(1)) != output.size.x ||
            !destination.is_contiguous()) {
            return std::unexpected(
                "VkSplat output depth ticket destination must be a contiguous CPU [H,W] float32 matching the slot");
        }
        if (!waitForOutputImageConsumers(context, output_slot)) {
            return std::unexpected(context.lastError());
        }

        const std::size_t pixel_count =
            static_cast<std::size_t>(output.size.x) * static_cast<std::size_t>(output.size.y);
        const VkDeviceSize byte_count = static_cast<VkDeviceSize>(pixel_count * sizeof(float));
        if (byte_count == 0) {
            return std::unexpected("VkSplat output depth readback received an empty image");
        }

        if (const auto ready = ensureReadbackContext(); !ready) {
            return std::unexpected(ready.error());
        }
        const auto cell_or = acquireReadbackCell();
        if (!cell_or) {
            return std::unexpected(cell_or.error());
        }
        const std::size_t cell = *cell_or;
        if (const auto staging_ready = ensureReadbackSlotStaging(context, cell, byte_count);
            !staging_ready) {
            return std::unexpected(staging_ready.error());
        }

        // Preview image readbacks use the transfer queue when the image was created
        // with the transfer family in its concurrent list; Main/split stay on graphics.
        const bool use_transfer =
            output_slot == OutputSlot::Preview && context.hasDedicatedTransferQueue();
        auto& slot = readback_slots_[cell];
        const VkCommandBuffer command_buffer =
            use_transfer && slot.transfer_cmd != VK_NULL_HANDLE ? slot.transfer_cmd
                                                                : slot.graphics_cmd;
        const VkQueue submit_queue =
            use_transfer ? context.transferQueue() : context.graphicsQueue();

        VkResult result = vkResetCommandBuffer(command_buffer, 0);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError("vkResetCommandBuffer(VkSplat output depth readback)", result));
        }

        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        result = vkBeginCommandBuffer(command_buffer, &begin_info);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError("vkBeginCommandBuffer(VkSplat output depth readback)", result));
        }

        const VkImageLayout restore_layout =
            output.depth_layout != VK_IMAGE_LAYOUT_UNDEFINED
                ? output.depth_layout
                : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        acquireOutputImageForReadback(context,
                                      command_buffer,
                                      output.depth_image.image,
                                      output.image_generation);

        VkBufferImageCopy copy_region{};
        copy_region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy_region.imageSubresource.layerCount = 1;
        copy_region.imageExtent = {
            static_cast<std::uint32_t>(output.size.x),
            static_cast<std::uint32_t>(output.size.y),
            1,
        };
        vkCmdCopyImageToBuffer(command_buffer,
                               output.depth_image.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               slot.staging_buffer,
                               1,
                               &copy_region);

        restoreOutputImageAfterReadback(context,
                                        command_buffer,
                                        output.depth_image.image,
                                        output.image_generation,
                                        restore_layout,
                                        use_transfer);

        result = vkEndCommandBuffer(command_buffer);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError("vkEndCommandBuffer(VkSplat output depth readback)", result));
        }

        ReadbackTicketRing::TicketMeta meta{};
        meta.ring_cell = ring_.latestRingSlot(outputSlotIndex(output_slot));
        meta.source_depth_image = output.depth_image.image;
        meta.byte_count = byte_count;
        meta.width = output.size.x;
        meta.height = output.size.y;
        meta.delivery = ReadbackTicketRing::DeliveryKind::DepthFloatPlane;
        meta.dest = destination.data_ptr();

        return submitReadbackTicket(
            context,
            cell,
            command_buffer,
            submit_queue,
            output.completion_value,
            kOutputImageReadbackWaitStage,
            std::move(meta),
            "VkSplat output depth readback submit",
            "VkSplat output depth readback");
    }

    std::expected<std::uint64_t, std::string>
    VksplatViewportRenderer::submitReadOutputImageIntoCpuHwcTicket(
        VulkanContext& context,
        const OutputSlot output_slot,
        lfs::core::Tensor& destination,
        const int destination_x,
        const int destination_y,
        const int source_y,
        const int source_height) const {
        if (!destination.is_valid() ||
            destination.device() != lfs::core::Device::CPU ||
            destination.ndim() != 3 ||
            (destination.size(2) != 3 && destination.size(2) != 4) ||
            !destination.is_contiguous()) {
            return std::unexpected("VkSplat output readback destination must be a contiguous CPU HWC RGB/RGBA tensor");
        }
        if (destination.dtype() != lfs::core::DataType::Float32 &&
            destination.dtype() != lfs::core::DataType::UInt8) {
            return std::unexpected("VkSplat output readback destination must be float32 or uint8 RGB/RGBA");
        }
        if (destination_x < 0 || destination_y < 0) {
            return std::unexpected("VkSplat output readback destination offset is negative");
        }

        std::lock_guard<std::mutex> readback_lock(readback_mutex_);
        if (!context_) {
            return std::unexpected("VkSplat output readback requested before renderer initialization");
        }
        if (&context != context_) {
            return std::unexpected("VkSplat output readback received a different Vulkan context");
        }
        // Produce ordering is the timeline wait on the readback submit.

        const auto& output = ring_.latestSlot(outputSlotIndex(output_slot));
        if (output.image.image == VK_NULL_HANDLE ||
            output.size.x <= 0 ||
            output.size.y <= 0) {
            return std::unexpected("VkSplat output readback requested for an empty output slot");
        }
        if (output.image.format != VK_FORMAT_R8G8B8A8_UNORM) {
            return std::unexpected("VkSplat output readback only supports RGBA8 output images");
        }
        if (vulkan_render_complete_timeline_ == VK_NULL_HANDLE || output.completion_value == 0) {
            return std::unexpected(
                "VkSplat output readback has no submitted image producer to wait on");
        }
        if (source_y < 0 || source_y >= output.size.y || source_height < 0 ||
            source_height > output.size.y - source_y) {
            return std::unexpected("VkSplat output readback source rows are out of range");
        }
        const int readback_height = source_height > 0 ? source_height : output.size.y - source_y;
        const int destination_width = static_cast<int>(destination.size(1));
        const int destination_height = static_cast<int>(destination.size(0));
        if (destination_x > destination_width ||
            destination_y > destination_height ||
            output.size.x > destination_width - destination_x ||
            readback_height > destination_height - destination_y) {
            return std::unexpected("VkSplat output readback destination region is too small");
        }

        if (!waitForOutputImageConsumers(context, output_slot)) {
            return std::unexpected(context.lastError());
        }

        const VkDeviceSize byte_count =
            static_cast<VkDeviceSize>(output.size.x) *
            static_cast<VkDeviceSize>(readback_height) *
            static_cast<VkDeviceSize>(4);
        if (byte_count == 0) {
            return std::unexpected("VkSplat output readback has zero bytes");
        }

        if (const auto ready = ensureReadbackContext(); !ready) {
            return std::unexpected(ready.error());
        }
        const auto cell_or = acquireReadbackCell();
        if (!cell_or) {
            return std::unexpected(cell_or.error());
        }
        const std::size_t cell = *cell_or;
        if (const auto staging_ready = ensureReadbackSlotStaging(context, cell, byte_count);
            !staging_ready) {
            return std::unexpected(staging_ready.error());
        }

        // Preview → transfer when available; Main/SplitLeft/SplitRight stay on graphics
        // so same-queue ordering with GUI fragment sampling is preserved.
        const bool use_transfer =
            output_slot == OutputSlot::Preview && context.hasDedicatedTransferQueue();
        auto& slot = readback_slots_[cell];
        const VkCommandBuffer command_buffer =
            use_transfer && slot.transfer_cmd != VK_NULL_HANDLE ? slot.transfer_cmd
                                                                : slot.graphics_cmd;
        const VkQueue submit_queue =
            use_transfer ? context.transferQueue() : context.graphicsQueue();

        VkResult result = vkResetCommandBuffer(command_buffer, 0);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError("vkResetCommandBuffer(VkSplat readback)", result));
        }

        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        result = vkBeginCommandBuffer(command_buffer, &begin_info);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError("vkBeginCommandBuffer(VkSplat readback)", result));
        }

        const VkImageLayout restore_layout =
            output.layout != VK_IMAGE_LAYOUT_UNDEFINED
                ? output.layout
                : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        acquireOutputImageForReadback(context,
                                      command_buffer,
                                      output.image.image,
                                      output.image_generation);

        VkBufferImageCopy copy_region{};
        copy_region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy_region.imageSubresource.layerCount = 1;
        copy_region.imageOffset.y = source_y;
        copy_region.imageExtent = {
            static_cast<std::uint32_t>(output.size.x),
            static_cast<std::uint32_t>(readback_height),
            1};
        vkCmdCopyImageToBuffer(command_buffer,
                               output.image.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               slot.staging_buffer,
                               1,
                               &copy_region);

        restoreOutputImageAfterReadback(context,
                                        command_buffer,
                                        output.image.image,
                                        output.image_generation,
                                        restore_layout,
                                        use_transfer);

        result = vkEndCommandBuffer(command_buffer);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError("vkEndCommandBuffer(VkSplat readback)", result));
        }

        ReadbackTicketRing::TicketMeta meta{};
        meta.ring_cell = ring_.latestRingSlot(outputSlotIndex(output_slot));
        meta.source_image = output.image.image;
        meta.byte_count = byte_count;
        meta.width = output.size.x;
        meta.height = readback_height;
        meta.dest_x = destination_x;
        meta.dest_y = destination_y;
        meta.dest_width = destination_width;
        meta.dest_channels = static_cast<int>(destination.size(2));
        meta.dest_is_float = destination.dtype() == lfs::core::DataType::Float32;
        meta.delivery = ReadbackTicketRing::DeliveryKind::ColorHwc;
        meta.dest = destination.data_ptr();

        return submitReadbackTicket(
            context,
            cell,
            command_buffer,
            submit_queue,
            output.completion_value,
            kOutputImageReadbackWaitStage,
            std::move(meta),
            "VkSplat color readback submit",
            "VkSplat readback");
    }

    std::expected<void, std::string> VksplatViewportRenderer::readOutputImageIntoCpuHwc(
        VulkanContext& context,
        const OutputSlot output_slot,
        lfs::core::Tensor& destination,
        const int destination_x,
        const int destination_y) const {
        const auto readback_t0 = std::chrono::steady_clock::now();
        const auto ticket = submitReadOutputImageIntoCpuHwcTicket(
            context, output_slot, destination, destination_x, destination_y);
        if (!ticket) {
            return std::unexpected(ticket.error());
        }
        if (const auto waited = waitReadbackTicket(*ticket); !waited) {
            return std::unexpected(waited.error());
        }
        LOG_PERF("vksplat.readback.readOutputImageIntoCpuHwc took_us={}",
                 std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - readback_t0)
                     .count());
        return {};
    }

    std::expected<lfs::rendering::DepthSample, std::string> VksplatViewportRenderer::sampleDepth(
        VulkanContext& context,
        const DepthSampleRequest& request) const {
        const auto readback_t0 = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> readback_lock(readback_mutex_);
        if (!context_) {
            return std::unexpected("VkSplat depth sample requested before renderer initialization");
        }
        if (&context != context_) {
            return std::unexpected("VkSplat depth sample received a different Vulkan context");
        }
        // Produce ordering is the timeline wait on the readback submit.

        const auto& output = ring_.latestSlot(outputSlotIndex(request.output_slot));
        if (output.depth_image.image == VK_NULL_HANDLE ||
            output.size.x <= 0 ||
            output.size.y <= 0) {
            return std::unexpected("VkSplat depth sample requested for an empty output slot");
        }
        if (output.depth_image.format != VK_FORMAT_R32_SFLOAT) {
            return std::unexpected("VkSplat depth sample only supports R32F depth images");
        }
        if (vulkan_render_complete_timeline_ == VK_NULL_HANDLE || output.completion_value == 0) {
            return std::unexpected(
                "VkSplat depth sample has no submitted image producer to wait on");
        }
        const auto artifact_pixel = lfs::rendering::mapPixelCenterToArtifact(
            request.pixel, request.source_size, output.pixel_geometry);
        if (!artifact_pixel) {
            return lfs::rendering::DepthSample::unavailable();
        }
        const int x = artifact_pixel->x;
        const int y = artifact_pixel->y;
        if (request.require_exact_depth && !output.full_exact_depth)
            return lfs::rendering::DepthSample::pendingSample();
        // Wait until graphics submits that may still fragment-sample this depth
        // image have retired (serial watermark). Producer timeline below covers
        // the independent compute queue.
        if (!waitForOutputImageConsumers(context, request.output_slot)) {
            return std::unexpected(context.lastError());
        }

        constexpr VkDeviceSize byte_count = sizeof(float);
        if (const auto ready = ensureReadbackContext(); !ready) {
            return std::unexpected(ready.error());
        }
        const auto cell_or = acquireReadbackCell();
        if (!cell_or) {
            return std::unexpected(cell_or.error());
        }
        const std::size_t cell = *cell_or;
        if (const auto staging_ready = ensureReadbackSlotStaging(context, cell, byte_count);
            !staging_ready) {
            return std::unexpected(staging_ready.error());
        }

        const bool use_transfer =
            request.output_slot == OutputSlot::Preview && context.hasDedicatedTransferQueue();
        auto& slot = readback_slots_[cell];
        const VkCommandBuffer command_buffer =
            use_transfer && slot.transfer_cmd != VK_NULL_HANDLE ? slot.transfer_cmd
                                                                : slot.graphics_cmd;
        const VkQueue submit_queue =
            use_transfer ? context.transferQueue() : context.graphicsQueue();

        VkResult result = vkResetCommandBuffer(command_buffer, 0);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError("vkResetCommandBuffer(VkSplat depth sample)", result));
        }

        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        result = vkBeginCommandBuffer(command_buffer, &begin_info);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError("vkBeginCommandBuffer(VkSplat depth sample)", result));
        }

        const VkImageLayout restore_layout =
            output.depth_layout != VK_IMAGE_LAYOUT_UNDEFINED
                ? output.depth_layout
                : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        acquireOutputImageForReadback(context,
                                      command_buffer,
                                      output.depth_image.image,
                                      output.image_generation);

        VkBufferImageCopy copy_region{};
        copy_region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy_region.imageSubresource.layerCount = 1;
        copy_region.imageOffset = {x, y, 0};
        copy_region.imageExtent = {1, 1, 1};
        vkCmdCopyImageToBuffer(command_buffer,
                               output.depth_image.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               slot.staging_buffer,
                               1,
                               &copy_region);

        restoreOutputImageAfterReadback(context,
                                        command_buffer,
                                        output.depth_image.image,
                                        output.image_generation,
                                        restore_layout,
                                        use_transfer);

        result = vkEndCommandBuffer(command_buffer);
        if (result != VK_SUCCESS) {
            return std::unexpected(vkError("vkEndCommandBuffer(VkSplat depth sample)", result));
        }

        float depth = std::numeric_limits<float>::infinity();
        ReadbackTicketRing::TicketMeta meta{};
        meta.ring_cell = ring_.latestRingSlot(outputSlotIndex(request.output_slot));
        meta.source_depth_image = output.depth_image.image;
        meta.byte_count = byte_count;
        meta.width = 1;
        meta.height = 1;
        meta.delivery = ReadbackTicketRing::DeliveryKind::DepthSample;
        meta.dest = &depth;

        const auto ticket = submitReadbackTicket(
            context,
            cell,
            command_buffer,
            submit_queue,
            output.completion_value,
            kOutputImageReadbackWaitStage,
            std::move(meta),
            "VkSplat depth-sample submit",
            "VkSplat depth sample");
        if (!ticket) {
            return std::unexpected(ticket.error());
        }
        if (const auto waited = waitReadbackTicketLocked(*ticket); !waited) {
            return std::unexpected(waited.error());
        }
        LOG_PERF("vksplat.readback.sampleDepthAtPixel took_us={}",
                 std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - readback_t0)
                     .count());
        // An empty pixel holds the far sentinel. Orthographic depth keeps its sign.
        return lfs::rendering::DepthSample::fromViewDepth(depth, output.orthographic);
    }

    float VksplatViewportRenderer::orthographicEyeSetback(const lfs::rendering::FrameView& frame_view,
                                                          const lfs::core::SplatData& splat_data,
                                                          const lfs::rendering::GaussianSceneState& scene,
                                                          const bool content_changed) {
        if (!frame_view.orthographic) {
            return 0.0f;
        }
        const auto& means = splat_data.means_raw();
        auto& bounds = orthographic_bounds_;
        if (content_changed || !bounds.valid || bounds.means != means.data_ptr() ||
            bounds.count != splat_data.size() || bounds.deleted_version != splat_data.deleted_mask_version()) {
            bounds.has_bounds = lfs::core::compute_bounds(splat_data, bounds.min, bounds.max);
            bounds.means = means.data_ptr();
            bounds.count = splat_data.size();
            bounds.deleted_version = splat_data.deleted_mask_version();
            bounds.valid = true;
        }
        return bounds.has_bounds ? lfs::rendering::orthographicEyeSetback(frame_view, bounds.min, bounds.max,
                                                                          scene.model_transforms)
                                 : 0.0f;
    }

    std::expected<lfs::core::Tensor, std::string> VksplatViewportRenderer::buildSelectionMask(
        VulkanContext& context,
        const lfs::core::SplatData& splat_data,
        const SelectionMaskRequest& request,
        const bool force_input_upload) {
        LOG_TIMER("VksplatViewportRenderer::buildSelectionMask");
        stochastic_projection_cache_ = {};
        const glm::ivec2 size = request.frame_view.size;
        if (size.x <= 0 || size.y <= 0) {
            return std::unexpected("VkSplat selection query received an invalid viewport size");
        }
        if (request.equirectangular && !request.gut) {
            return std::unexpected("VkSplat equirectangular selection requires the 3DGUT backend");
        }
        const bool polygon_mode = (request.shape == SelectionMaskShape::Polygon);
        const bool ring_mode = (request.shape == SelectionMaskShape::Ring);
        if (ring_mode && request.picked_ring_id_out && request.primitives.size() != 1u) {
            return std::unexpected("VkSplat exact-ring id readback requires exactly one primitive");
        }
        if (request.picked_ring_id_out) {
            *request.picked_ring_id_out = kRingPickNoHit;
        }
        if (polygon_mode) {
            if (request.polygon_vertices.size() < 3) {
                return std::unexpected("VkSplat polygon selection requires at least 3 vertices");
            }
        } else {
            if (request.primitives.empty()) {
                return std::unexpected("VkSplat selection query requires at least one primitive");
            }
        }
        const std::size_t num_splats = static_cast<std::size_t>(splat_data.size());
        if (num_splats == 0) {
            return std::unexpected("VkSplat selection query cannot run on an empty model");
        }
        if (num_splats > std::numeric_limits<std::uint32_t>::max() ||
            request.primitives.size() > std::numeric_limits<std::uint32_t>::max() ||
            request.polygon_vertices.size() > std::numeric_limits<std::uint32_t>::max()) {
            return std::unexpected("VkSplat selection query exceeds shader dispatch limits");
        }
        const PolygonAabb polygon_aabb = polygon_mode
                                             ? computePolygonAabbClipped(request.polygon_vertices, size)
                                             : PolygonAabb{};
        if (polygon_mode && (polygon_aabb.w == 0 || polygon_aabb.h == 0)) {
            if (!render_stream_) {
                const cudaError_t status =
                    cudaStreamCreateWithFlags(&render_stream_, cudaStreamNonBlocking);
                if (status != cudaSuccess) {
                    return std::unexpected(std::format(
                        "VkSplat render stream creation failed: {} ({})",
                        cudaGetErrorName(status),
                        cudaGetErrorString(status)));
                }
            }
            auto empty_output = Tensor::empty({num_splats}, Device::CUDA, DataType::Bool);
            empty_output.set_stream(render_stream_);
            if (const cudaError_t status = cudaMemsetAsync(empty_output.ptr<bool>(),
                                                           0,
                                                           num_splats * sizeof(bool),
                                                           render_stream_);
                status != cudaSuccess) {
                return std::unexpected(std::format("VkSplat polygon empty-output clear failed: {} ({})",
                                                   cudaGetErrorName(status),
                                                   cudaGetErrorString(status)));
            }
            return empty_output;
        }
        if (!context.externalMemoryInteropEnabled()) {
            return std::unexpected("VkSplat selection query requires CUDA/Vulkan external-memory interop");
        }

        {
            LOG_TIMER_THRESHOLD("VksplatViewportRenderer::buildSelectionMask.ensure_initialized", 1.0);
            if (auto ok = ensureInitialized(context); !ok) {
                return std::unexpected(ok.error());
            }
        }
        const lfs::core::CUDAStreamGuard stream_guard(render_stream_);

        std::size_t ring_slot = 0;
        {
            LOG_TIMER_THRESHOLD("VksplatViewportRenderer::buildSelectionMask.wait_ring_slot", 1.0);
            ring_slot = acquireRingSlot();
            if (auto ok = waitForRingSlot(ring_slot, "selection query"); !ok) {
                return std::unexpected(legacyErrorString(ok.error()));
            }
        }

        auto input_binding = [&] {
            LOG_TIMER_THRESHOLD("VksplatViewportRenderer::buildSelectionMask.prepare_inputs", 1.0);
            return prepareInputs(context, splat_data, ring_slot, force_input_upload, 0);
        }();
        if (!input_binding) {
            return std::unexpected(input_binding.error());
        }
        // The borrowed Vulkan-external model storage stays resident across selection calls.
        // Stale data is detected via the model snapshot and its CUDA producer stream is ordered
        // into the Vulkan batch by the per-ring upload timeline.

        auto& slot = cuda_selection_query_;
        const bool transform_indices_enabled = hasExactTransformIndices(request.scene.transform_indices, num_splats);
        if (!transform_indices_enabled && requiresTransformIndices(request.scene)) {
            return std::unexpected(
                "VkSplat selection query requires valid transform indices for multi-node scene");
        }
        const bool node_visibility_enabled = !request.scene.node_visibility_mask.empty();
        const bool eligibility_enabled = request.eligibility_mask != nullptr;
        if (eligibility_enabled &&
            (!request.eligibility_mask->is_valid() || request.eligibility_mask->numel() != num_splats)) {
            return std::unexpected(std::format(
                "VkSplat selection eligibility mask has {} entries, expected {}",
                request.eligibility_mask->is_valid() ? request.eligibility_mask->numel() : 0u,
                num_splats));
        }

        const std::size_t output_tensor_region_bytes = alignUp(std::max<std::size_t>(num_splats, 1), 4);
        const std::size_t transform_region_bytes =
            std::max<std::size_t>(transform_indices_enabled ? num_splats * sizeof(std::int32_t)
                                                            : sizeof(std::int32_t),
                                  sizeof(std::int32_t));
        const std::size_t node_mask_prefix_bytes =
            alignUp(std::max<std::size_t>(request.scene.node_visibility_mask.size(), 1), 4);
        const std::size_t eligibility_offset_bytes = eligibility_enabled
                                                         ? node_mask_prefix_bytes
                                                         : std::numeric_limits<std::uint32_t>::max();
        const std::size_t node_mask_region_bytes =
            node_mask_prefix_bytes + (eligibility_enabled ? alignUp(num_splats, 4) : 0u);
        const std::size_t primitive_count = std::max<std::size_t>(request.primitives.size(), 1u);
        const std::size_t primitive_region_bytes = primitive_count * 4 * sizeof(float);
        const std::size_t model_transforms_region_bytes =
            (modelTransformCount(request.scene.model_transforms) * 16u + 20u) * sizeof(float);
        const std::size_t polygon_vertex_count =
            std::max<std::size_t>(polygon_mode ? request.polygon_vertices.size() : 0u, 1u);
        const std::size_t polygon_vertices_region_bytes = polygon_vertex_count * 2 * sizeof(float);
        const std::size_t polygon_mask_pixels =
            polygon_mode ? static_cast<std::size_t>(polygon_aabb.w) * static_cast<std::size_t>(polygon_aabb.h)
                         : std::size_t{0};
        const std::size_t polygon_mask_region_bytes =
            alignUp(std::max<std::size_t>(polygon_mask_pixels, 1u), 4u);
        const std::size_t ring_pick_region_bytes = primitive_count * 2u * sizeof(std::uint32_t);
        std::array<std::size_t, kSelectionQueryRegionCount> region_bytes{};
        region_bytes[SelectionQueryTransformIndices] = transform_region_bytes;
        region_bytes[SelectionQueryNodeMask] = node_mask_region_bytes;
        region_bytes[SelectionQueryPrimitives] = primitive_region_bytes;
        region_bytes[SelectionQueryModelTransforms] = model_transforms_region_bytes;
        region_bytes[SelectionQueryPolygonVertices] = polygon_vertices_region_bytes;
        region_bytes[SelectionQueryPolygonMask] = polygon_mask_region_bytes;
        region_bytes[SelectionQueryRingPick] = ring_pick_region_bytes;
        auto region_capacity_bytes = slot.region_capacity_bytes;
        const auto grow_fixed = [&](const std::size_t region) {
            region_capacity_bytes[region] =
                growRegionCapacity(region_capacity_bytes[region], region_bytes[region], region_bytes[region]);
        };
        const auto grow_dynamic = [&](const std::size_t region, const std::size_t minimum) {
            region_capacity_bytes[region] =
                growRegionCapacity(region_capacity_bytes[region], region_bytes[region], minimum);
        };
        grow_fixed(SelectionQueryTransformIndices);
        grow_fixed(SelectionQueryNodeMask);
        grow_dynamic(SelectionQueryPrimitives, 4u * 256u * sizeof(float));
        grow_fixed(SelectionQueryModelTransforms);
        grow_dynamic(SelectionQueryPolygonVertices, 8192u * 2u * sizeof(float));
        const std::size_t viewport_polygon_mask_bytes =
            alignUp(static_cast<std::size_t>(size.x) * static_cast<std::size_t>(size.y), 4u);
        grow_dynamic(SelectionQueryPolygonMask, viewport_polygon_mask_bytes);
        grow_dynamic(SelectionQueryRingPick, 256u * 2u * sizeof(std::uint32_t));
        std::array<std::size_t, kSelectionQueryRegionCount> region_offset{};
        const std::size_t total_bytes = layoutRegions(region_capacity_bytes, region_offset, kRegionAlignment);
        const bool query_buffer_reallocated =
            slot.buffer.buffer == VK_NULL_HANDLE || slot.buffer.size < total_bytes;
        const auto previous_region_offset = slot.region_offset;
        const auto previous_region_bytes = slot.region_bytes;

        {
            LOG_TIMER_THRESHOLD("VksplatViewportRenderer::buildSelectionMask.ensure_query_buffer", 1.0);
            if (query_buffer_reallocated) {
                LOG_PERF("VksplatViewportRenderer::buildSelectionMask.query_buffer_reallocate "
                         "required={} previous={}",
                         total_bytes,
                         static_cast<std::size_t>(slot.buffer.size));
            }
            if (auto ok = ensureCudaInteropBuffer(context,
                                                  slot.block,
                                                  slot.buffer,
                                                  total_bytes,
                                                  "vulkan.vksplat.selection_query",
                                                  "selection_query",
                                                  "selection query");
                !ok) {
                return std::unexpected(ok.error());
            }
        }
        slot.region_offset = region_offset;
        slot.region_bytes = region_bytes;
        slot.region_capacity_bytes = region_capacity_bytes;
        // Upload caches are only valid for the exact region they populated.
        // Brush/rectangle primitive counts can move later regions without reallocating.
        const auto region_storage_changed = [&](const std::size_t region) {
            return query_buffer_reallocated ||
                   previous_region_offset[region] != region_offset[region] ||
                   previous_region_bytes[region] != region_bytes[region];
        };
        if (region_storage_changed(SelectionQueryTransformIndices)) {
            slot.transform_indices_uploaded = false;
        }
        if (region_storage_changed(SelectionQueryNodeMask)) {
            slot.node_mask_uploaded = false;
            slot.eligibility_uploaded = false;
        }
        if (region_storage_changed(SelectionQueryModelTransforms)) {
            slot.model_transforms_uploaded = false;
        }
        if (region_storage_changed(SelectionQueryPolygonVertices)) {
            slot.polygon_vertices_uploaded = false;
        }

        {
            LOG_TIMER("VksplatViewportRenderer::buildSelectionMask.ensure_output_tensor");
            auto output_storage = vulkanExternalStorage(slot.output_tensor);
            if (!slot.output_tensor.is_valid() ||
                slot.output_tensor.dtype() != DataType::Bool ||
                slot.output_tensor.device() != Device::CUDA ||
                slot.output_tensor.numel() != num_splats ||
                !output_storage ||
                output_storage->bytes() < output_tensor_region_bytes) {
                auto output_tensor = makeVulkanExternalTensor(
                    context,
                    {num_splats},
                    DataType::Bool,
                    output_tensor_region_bytes,
                    "vksplat_selection_query_output");
                if (!output_tensor) {
                    return std::unexpected(output_tensor.error());
                }
                slot.output_tensor = std::move(*output_tensor);
            }
        }
        const auto output_storage = vulkanExternalStorage(slot.output_tensor);
        if (!output_storage) {
            return std::unexpected("VkSplat selection output tensor is not Vulkan external storage");
        }
        // The external tensor has no home stream by default. Stamp the stream
        // before dispatch so consumers can bridge from the Vulkan/CUDA query
        // work without synchronizing this stream on the host.
        slot.output_tensor.set_stream(render_stream_);
        const auto output_view = makeBorrowedBufferView(output_storage->vkBuffer(),
                                                        output_storage->vkBufferSize(),
                                                        output_storage->bytes(),
                                                        output_tensor_region_bytes,
                                                        output_storage->vkOffset());

        const float eye_setback =
            request.equirectangular
                ? 0.0f
                : orthographicEyeSetback(request.frame_view, splat_data, request.scene, force_input_upload);
        {
            LOG_TIMER("VksplatViewportRenderer::buildSelectionMask.staging");
            if (transform_indices_enabled) {
                auto transform_indices = prepareTransformIndicesTensor(request.scene.transform_indices, num_splats);
                if (!transform_indices) {
                    return std::unexpected(transform_indices.error());
                }
                const bool transform_indices_cache_hit =
                    slot.transform_indices_source.is_valid() &&
                    slot.cached_transform_indices_ptr == transform_indices->data_ptr() &&
                    slot.cached_transform_indices_bytes == transform_indices->bytes();
                slot.transform_indices_source = std::move(*transform_indices);
                if (!transform_indices_cache_hit) {
                    slot.cached_transform_indices_ptr = slot.transform_indices_source.data_ptr();
                    slot.cached_transform_indices_bytes = slot.transform_indices_source.bytes();
                    slot.transform_indices_uploaded = false;
                }
            } else {
                slot.transform_indices_source = {};
                slot.cached_transform_indices_ptr = nullptr;
                slot.cached_transform_indices_bytes = 0;
                slot.transform_indices_uploaded = true;
            }

            const bool node_mask_cache_hit =
                !slot.node_mask_upload_cpu.empty() &&
                slot.cached_node_visibility_mask == request.scene.node_visibility_mask;
            if (!node_mask_cache_hit) {
                stageNodeMaskCpu(slot.node_mask_upload_cpu,
                                 request.scene.node_visibility_mask,
                                 node_mask_prefix_bytes);
                slot.cached_node_visibility_mask = request.scene.node_visibility_mask;
                slot.node_mask_uploaded = false;
            }

            if (eligibility_enabled) {
                auto eligibility = prepareOverlayMaskTensor(
                    *request.eligibility_mask, num_splats, "selection eligibility");
                if (!eligibility) {
                    return std::unexpected(eligibility.error());
                }
                const bool eligibility_cache_hit =
                    slot.eligibility_source.is_valid() &&
                    slot.cached_eligibility_ptr == eligibility->data_ptr() &&
                    slot.cached_eligibility_bytes == eligibility->bytes();
                slot.eligibility_source = std::move(*eligibility);
                if (!eligibility_cache_hit) {
                    slot.cached_eligibility_ptr = slot.eligibility_source.data_ptr();
                    slot.cached_eligibility_bytes = slot.eligibility_source.bytes();
                    slot.eligibility_uploaded = false;
                }
            } else {
                slot.eligibility_source = {};
                slot.eligibility_copy_keep_alive = {};
                slot.cached_eligibility_ptr = nullptr;
                slot.cached_eligibility_bytes = 0;
                slot.eligibility_uploaded = true;
            }

            stageSelectionPrimitivesCpu(slot.primitive_upload_cpu, request.primitives);

            auto model_transforms_cpu =
                buildModelTransformsCpuFloats(request.scene.model_transforms);
            if (!model_transforms_cpu) {
                return std::unexpected(model_transforms_cpu.error());
            }
            const std::size_t volume_base = model_transforms_cpu->size();
            model_transforms_cpu->resize(volume_base + 20u, 0.0f);
            if (request.view_volume) {
                const auto& volume = *request.view_volume;
                for (int row = 0; row < 3; ++row) {
                    for (int column = 0; column < 4; ++column) {
                        (*model_transforms_cpu)[volume_base + static_cast<std::size_t>(row * 4 + column)] =
                            volume.transform[column][row];
                    }
                }
                for (int axis = 0; axis < 3; ++axis) {
                    (*model_transforms_cpu)[volume_base + 12u + static_cast<std::size_t>(axis)] =
                        volume.min[axis];
                    (*model_transforms_cpu)[volume_base + 16u + static_cast<std::size_t>(axis)] =
                        volume.max[axis];
                }
            }
            const float clip_near = lfs::rendering::effectiveNearPlane(
                request.frame_view.orthographic, request.frame_view.near_plane);
            const float clip_far = lfs::rendering::effectiveFarPlane(request.frame_view.far_plane);
            (*model_transforms_cpu)[volume_base + 15u] = clip_near + eye_setback;
            (*model_transforms_cpu)[volume_base + 19u] = clip_far + eye_setback;
            const bool model_transforms_cache_hit =
                slot.cached_model_transforms_cpu == *model_transforms_cpu;
            if (!model_transforms_cache_hit) {
                slot.cached_model_transforms_cpu = std::move(*model_transforms_cpu);
                slot.model_transforms_upload_cpu = slot.cached_model_transforms_cpu;
                slot.model_transforms_uploaded = false;
            }

            if (polygon_mode) {
                const bool polygon_vertices_cache_hit =
                    slot.cached_polygon_vertices.size() == request.polygon_vertices.size() &&
                    std::equal(slot.cached_polygon_vertices.begin(),
                               slot.cached_polygon_vertices.end(),
                               request.polygon_vertices.begin(),
                               [](const glm::vec2& a, const glm::vec2& b) {
                                   return a.x == b.x && a.y == b.y;
                               });
                if (!polygon_vertices_cache_hit) {
                    stageSelectionPolygonVerticesCpu(slot.polygon_vertices_upload_cpu, request.polygon_vertices);
                    slot.cached_polygon_vertices = request.polygon_vertices;
                    slot.polygon_vertices_uploaded = false;
                }
            }
        }

        const cudaStream_t selection_query_stream = render_stream_;
        {
            LOG_TIMER_THRESHOLD("VksplatViewportRenderer::buildSelectionMask.upload", 1.0);
            if (transform_indices_enabled && !slot.transform_indices_uploaded) {
                if (auto ok = copyTensorToBlockRegion(slot.block,
                                                      slot.copy_keep_alive,
                                                      slot.transform_indices_source,
                                                      slot.region_bytes[SelectionQueryTransformIndices],
                                                      slot.region_offset[SelectionQueryTransformIndices],
                                                      selection_query_stream,
                                                      "selection transform-index");
                    !ok) {
                    return std::unexpected(ok.error());
                }
                slot.transform_indices_uploaded = true;
            }
            if (!slot.node_mask_uploaded) {
                if (auto ok = copyHostBytesToInteropRegion(slot.block,
                                                           slot.node_mask_upload_cpu,
                                                           node_mask_prefix_bytes,
                                                           slot.region_offset[SelectionQueryNodeMask],
                                                           selection_query_stream,
                                                           "selection node mask");
                    !ok) {
                    return std::unexpected(ok.error());
                }
                slot.node_mask_uploaded = true;
            }
            if (eligibility_enabled && !slot.eligibility_uploaded) {
                if (auto ok = copyTensorToBlockRegion(
                        slot.block,
                        slot.eligibility_copy_keep_alive,
                        slot.eligibility_source,
                        num_splats,
                        slot.region_offset[SelectionQueryNodeMask] + eligibility_offset_bytes,
                        selection_query_stream,
                        "selection eligibility");
                    !ok) {
                    return std::unexpected(ok.error());
                }
                slot.eligibility_uploaded = true;
            }
            if (!slot.primitive_upload_cpu.empty()) {
                if (auto ok = copyHostFloatsToInteropRegion(slot.block,
                                                            slot.primitive_upload_cpu,
                                                            slot.region_bytes[SelectionQueryPrimitives],
                                                            slot.region_offset[SelectionQueryPrimitives],
                                                            selection_query_stream,
                                                            "selection primitive");
                    !ok) {
                    return std::unexpected(ok.error());
                }
            }
            if (!slot.model_transforms_uploaded) {
                if (auto ok = copyHostFloatsToInteropRegion(slot.block,
                                                            slot.model_transforms_upload_cpu,
                                                            slot.region_bytes[SelectionQueryModelTransforms],
                                                            slot.region_offset[SelectionQueryModelTransforms],
                                                            selection_query_stream,
                                                            "selection model transform");
                    !ok) {
                    return std::unexpected(ok.error());
                }
                slot.model_transforms_uploaded = true;
            }
            if (polygon_mode && !slot.polygon_vertices_uploaded) {
                if (!slot.polygon_vertices_upload_cpu.empty()) {
                    if (auto ok = copyHostFloatsToInteropRegion(slot.block,
                                                                slot.polygon_vertices_upload_cpu,
                                                                slot.region_bytes[SelectionQueryPolygonVertices],
                                                                slot.region_offset[SelectionQueryPolygonVertices],
                                                                selection_query_stream,
                                                                "polygon vertex");
                        !ok) {
                        return std::unexpected(ok.error());
                    }
                }
                slot.polygon_vertices_uploaded = true;
            }
            if (polygon_mode) {
                auto* const polygon_mask_ptr =
                    static_cast<std::uint8_t*>(exportableDevicePtr(slot.block)) +
                    slot.region_offset[SelectionQueryPolygonMask];
                if (const cudaError_t status =
                        cudaMemsetAsync(polygon_mask_ptr, 0, polygon_mask_region_bytes, selection_query_stream);
                    status != cudaSuccess) {
                    return std::unexpected(std::format("VkSplat polygon mask clear failed: {} ({})",
                                                       cudaGetErrorName(status),
                                                       cudaGetErrorString(status)));
                }
            }
            if (ring_mode) {
                auto* const ring_pick_ptr =
                    static_cast<std::uint8_t*>(exportableDevicePtr(slot.block)) +
                    slot.region_offset[SelectionQueryRingPick];
                if (const cudaError_t status =
                        cudaMemsetAsync(ring_pick_ptr,
                                        0xFF,
                                        slot.region_bytes[SelectionQueryRingPick],
                                        selection_query_stream);
                    status != cudaSuccess) {
                    return std::unexpected(std::format("VkSplat ring-pick clear failed: {} ({})",
                                                       cudaGetErrorName(status),
                                                       cudaGetErrorString(status)));
                }
            }
        }

        const auto view = [&](const std::size_t region) {
            return makeRegionView(slot.buffer, slot.region_offset[region], slot.region_capacity_bytes[region]);
        };

        VulkanGSRendererUniforms camera_uniforms{};
        populateVksplatCameraUniforms(camera_uniforms,
                                      request.frame_view,
                                      0,
                                      0,
                                      num_splats,
                                      num_splats,
                                      request.equirectangular,
                                      request.gut,
                                      request.mip_filter,
                                      eye_setback);
        VulkanGSSelectionMaskUniforms selection_uniforms{};
        selection_uniforms.num_splats = static_cast<std::uint32_t>(num_splats);
        selection_uniforms.primitive_count = static_cast<std::uint32_t>(request.primitives.size());
        selection_uniforms.mode = static_cast<std::uint32_t>(request.shape);
        selection_uniforms.transform_indices_enabled = transform_indices_enabled ? 1u : 0u;
        selection_uniforms.node_visibility_enabled = node_visibility_enabled ? 1u : 0u;
        selection_uniforms.node_visibility_count =
            static_cast<std::uint32_t>(request.scene.node_visibility_mask.size());
        selection_uniforms.num_model_transforms =
            static_cast<std::uint32_t>(modelTransformCount(request.scene.model_transforms));
        selection_uniforms.image_height = camera_uniforms.image_height;
        selection_uniforms.image_width = camera_uniforms.image_width;
        selection_uniforms.camera_model = camera_uniforms.camera_model;
        selection_uniforms.ring_width = request.ring_width;
        selection_uniforms.mip_filter = request.mip_filter ? 1u : 0u;
        selection_uniforms.ring_pick_phase = kRingPickPhaseNone;
        selection_uniforms.eligibility_offset_bytes = eligibility_enabled
                                                          ? static_cast<std::uint32_t>(eligibility_offset_bytes)
                                                          : std::numeric_limits<std::uint32_t>::max();
        selection_uniforms.fx = camera_uniforms.fx;
        selection_uniforms.fy = camera_uniforms.fy;
        selection_uniforms.cx = camera_uniforms.cx;
        selection_uniforms.cy = camera_uniforms.cy;
        for (std::size_t i = 0; i < 4; ++i) {
            selection_uniforms.dist_coeffs[i] = camera_uniforms.dist_coeffs[i];
        }
        for (std::size_t i = 0; i < 16; ++i) {
            selection_uniforms.world_view_transform[i] = camera_uniforms.world_view_transform[i];
        }
        selection_uniforms.aabb_x0 = polygon_aabb.x0;
        selection_uniforms.aabb_y0 = polygon_aabb.y0;
        selection_uniforms.aabb_w = polygon_aabb.w;
        selection_uniforms.aabb_h = polygon_aabb.h;
        selection_uniforms.view_volume_enabled = (request.view_volume ? 1u : 0u) | 2u;

        if (renderer_.isCommandBatchInProgress()) {
            return std::unexpected("VkSplat selection query cannot run inside an active command batch");
        }

        std::uint64_t selection_query_complete_value = 0;
        {
            LOG_TIMER("VksplatViewportRenderer::buildSelectionMask.upload_ready_signal");
            auto& timeline = selection_query_timeline_;
            const std::uint64_t upload_ready_value = ++timeline.value;
            if (!timeline.cuda_semaphore.cudaSignal(upload_ready_value, selection_query_stream)) {
                return std::unexpected(std::format("VkSplat selection query upload-ready signal failed: {}",
                                                   timeline.cuda_semaphore.lastError()));
            }
            renderer_.addTimelineWait(timeline.vk_semaphore.semaphore,
                                      upload_ready_value,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            selection_query_complete_value = ++timeline.value;
        }

        {
            LOG_TIMER("VksplatViewportRenderer::buildSelectionMask.dispatch");
            try {
                auto batch = DeviceGuard(&renderer_,
                                         false,
                                         selection_query_timeline_.vk_semaphore.semaphore,
                                         selection_query_complete_value);
                if (polygon_mode) {
                    LOG_TIMER("VksplatViewportRenderer::buildSelectionMask.dispatch.polygon_rasterize");
                    VulkanGSSelectionPolygonRasterizeUniforms rasterize_uniforms{};
                    rasterize_uniforms.vertex_count =
                        static_cast<std::uint32_t>(request.polygon_vertices.size());
                    rasterize_uniforms.aabb_x0 = polygon_aabb.x0;
                    rasterize_uniforms.aabb_y0 = polygon_aabb.y0;
                    rasterize_uniforms.aabb_w = polygon_aabb.w;
                    rasterize_uniforms.aabb_h = polygon_aabb.h;
                    renderer_.executeSelectionPolygonRasterize(rasterize_uniforms,
                                                               view(SelectionQueryPolygonVertices),
                                                               view(SelectionQueryPolygonMask));
                }
                {
                    LOG_TIMER("VksplatViewportRenderer::buildSelectionMask.dispatch.selection_mask");
                    auto dispatch_selection_mask = [&](const std::uint32_t ring_pick_phase) {
                        auto uniforms = selection_uniforms;
                        uniforms.ring_pick_phase = ring_pick_phase;
                        renderer_.executeSelectionMask(uniforms,
                                                       buffers_,
                                                       view(SelectionQueryTransformIndices),
                                                       view(SelectionQueryNodeMask),
                                                       view(SelectionQueryPrimitives),
                                                       view(SelectionQueryModelTransforms),
                                                       output_view,
                                                       view(SelectionQueryPolygonMask),
                                                       view(SelectionQueryRingPick));
                    };
                    if (ring_mode) {
                        dispatch_selection_mask(kRingPickPhaseFindMin);
                        dispatch_selection_mask(kRingPickPhaseWritePick);
                        if (!request.picked_ring_id_out) {
                            dispatch_selection_mask(kRingPickPhaseMarkWinners);
                        }
                    } else {
                        dispatch_selection_mask(kRingPickPhaseNone);
                    }
                }
            } catch (const std::exception& e) {
                if (context_)
                    context_->noteFailure(e);
                return std::unexpected(std::format("VkSplat selection query failed: {}", e.what()));
            }
        }

        {
            LOG_TIMER_THRESHOLD("VksplatViewportRenderer::buildSelectionMask.dispatch.cuda_wait", 1.0);
            if (!selection_query_timeline_.cuda_semaphore.cudaWait(selection_query_complete_value,
                                                                   selection_query_stream)) {
                return std::unexpected(std::format("VkSplat selection query completion wait failed: {}",
                                                   selection_query_timeline_.cuda_semaphore.lastError()));
            }
        }

        if (ring_mode && request.picked_ring_id_out) {
            LOG_TIMER_THRESHOLD("VksplatViewportRenderer::buildSelectionMask.ring_pick", 1.0);
            std::array<std::uint32_t, 2> ring_pick{kRingPickNoHit, kRingPickNoHit};
            const auto* const ring_pick_src =
                static_cast<const std::uint8_t*>(exportableDevicePtr(slot.block)) +
                slot.region_offset[SelectionQueryRingPick];
            if (const cudaError_t status = cudaMemcpyAsync(&ring_pick,
                                                           ring_pick_src,
                                                           sizeof(ring_pick),
                                                           cudaMemcpyDeviceToHost,
                                                           selection_query_stream);
                status != cudaSuccess) {
                return std::unexpected(std::format("VkSplat ring-pick readback failed: {} ({})",
                                                   cudaGetErrorName(status),
                                                   cudaGetErrorString(status)));
            }
            if (const cudaError_t status = cudaStreamSynchronize(selection_query_stream);
                status != cudaSuccess) {
                return std::unexpected(std::format("VkSplat ring-pick readback sync failed: {} ({})",
                                                   cudaGetErrorName(status),
                                                   cudaGetErrorString(status)));
            }

            auto* const output_bytes = static_cast<std::uint8_t*>(slot.output_tensor.data_ptr());
            if (const cudaError_t status =
                    cudaMemsetAsync(output_bytes, 0, output_tensor_region_bytes, selection_query_stream);
                status != cudaSuccess) {
                return std::unexpected(std::format("VkSplat ring-pick output clear failed: {} ({})",
                                                   cudaGetErrorName(status),
                                                   cudaGetErrorString(status)));
            }
            if (ring_pick[0] != kRingPickNoHit && ring_pick[1] != kRingPickNoHit) {
                const std::uint32_t picked_id = ring_pick[1];
                if (picked_id < num_splats) {
                    if (request.picked_ring_id_out) {
                        *request.picked_ring_id_out = picked_id;
                    }
                    const std::uint8_t selected = 1;
                    if (const cudaError_t status = cudaMemcpyAsync(output_bytes + picked_id,
                                                                   &selected,
                                                                   sizeof(selected),
                                                                   cudaMemcpyHostToDevice,
                                                                   selection_query_stream);
                        status != cudaSuccess) {
                        return std::unexpected(std::format("VkSplat ring-pick output write failed: {} ({})",
                                                           cudaGetErrorName(status),
                                                           cudaGetErrorString(status)));
                    }
                }
            }
        }

        {
            LOG_TIMER_THRESHOLD("VksplatViewportRenderer::buildSelectionMask.output_tensor", 1.0);
            if (!slot.output_tensor.is_valid() || slot.output_tensor.numel() != num_splats) {
                return std::unexpected("VkSplat selection output tensor became invalid after dispatch");
            }
        }

        return slot.output_tensor;
    }

    std::expected<VksplatViewportRenderer::RenderResult, std::string>
    VksplatViewportRenderer::rerenderSelectionOverlay(
        VulkanContext& context,
        const lfs::core::SplatData& splat_data,
        const lfs::rendering::ViewportRenderRequest& request,
        const OutputSlot output_slot,
        const bool synchronize_input_read) {
        stochastic_projection_cache_ = {};
        const glm::ivec2 size = request.frame_view.size;
        if (size.x <= 0 || size.y <= 0) {
            return std::unexpected("VkSplat selection overlay received an invalid viewport size");
        }
        if (request.equirectangular && !request.gut) {
            return std::unexpected("VkSplat equirectangular rendering requires the 3DGUT backend");
        }
        if (!context.externalMemoryInteropEnabled()) {
            return std::unexpected("VkSplat selection overlay requires CUDA/Vulkan external-memory interop");
        }
        if (!initialized_ || context_ != &context) {
            return std::unexpected("VkSplat selection overlay requested without reusable render state");
        }
        // See render(): clamp any retirement this pass extended past a value its
        // submit never signalled, on every exit path.
        struct RetirementReconcile {
            VksplatViewportRenderer* self;
            ~RetirementReconcile() { self->clampOrphanedInputRetirements(); }
        } retirement_reconcile{this};
        const lfs::core::CUDAStreamGuard stream_guard(render_stream_);

        const std::size_t ring_slot =
            synchronize_input_read ? acquireTrainingRingSlot() : acquireRingSlot();
        if (auto ok = waitForRingSlot(ring_slot, "selection overlay"); !ok) {
            return std::unexpected(legacyErrorString(ok.error()));
        }
        {
            LOG_TIMER("vksplat.selection_overlay.ensureOutputImages");
            if (auto ok = ensureOutputImages(context, size, output_slot, ring_slot); !ok) {
                return std::unexpected(legacyErrorString(ok.error()));
            }
        }

        const auto& output = ring_.slotAt(outputSlotIndex(output_slot), ring_slot);
        if (output.image.image == VK_NULL_HANDLE ||
            output.image.view == VK_NULL_HANDLE ||
            output.depth_image.image == VK_NULL_HANDLE ||
            output.depth_image.view == VK_NULL_HANDLE ||
            output.size != size) {
            return std::unexpected("VkSplat selection overlay requested for an empty or mismatched output slot");
        }

        const auto num_splats = static_cast<std::size_t>(splat_data.size());
        if (num_splats == 0 || buffers_.num_splats != num_splats) {
            return std::unexpected("VkSplat selection overlay cached model does not match the current model");
        }
        if (resident_depth_wave_armed_ == 0 ||
            resident_sort_bits_ <= 0 ||
            !hasDeviceBuffer(buffers_.depth_wave_dispatch) ||
            !hasDeviceBuffer(buffers_.wave_predicates) ||
            !hasDeviceBuffer(buffers_.sorted_gauss_idx()) ||
            !hasDeviceBuffer(buffers_.tile_ranges) ||
            !hasDeviceBuffer(buffers_.xy_vs) ||
            !hasDeviceBuffer(buffers_.inv_cov_vs_opacity) ||
            !hasDeviceBuffer(buffers_.rgb) ||
            !hasDeviceBuffer(buffers_.depths) ||
            !hasDeviceBuffer(buffers_.overlay_flags)) {
            return std::unexpected("VkSplat selection overlay cached raster state is unavailable");
        }
        if (request.gut &&
            (!hasDeviceBuffer(buffers_.xyz_ws) ||
             !hasDeviceBuffer(buffers_.rotations) ||
             !hasDeviceBuffer(buffers_.scaling_raw) ||
             !hasDeviceBuffer(buffers_.opacity_raw))) {
            return std::unexpected("VkSplat 3DGUT selection overlay cached model inputs are unavailable");
        }
        // A custom effect projection is drawn again in full: its hosts may be
        // gone, and the overlay pass carries no effect table.
        if (resident_projection_custom_) {
            return std::unexpected("VkSplat selection overlay cannot reuse a custom effect projection");
        }
        renderer_.disableCustomEffect();

        auto overlay_bindings = [&] {
            LOG_TIMER("vksplat.selection_overlay.uploadOverlayBindings");
            return uploadOverlayBindings(context, request, num_splats, ring_slot, output_slot);
        }();
        if (!overlay_bindings) {
            return std::unexpected(overlay_bindings.error());
        }

        VulkanGSRendererUniforms uniforms{};
        {
            LOG_TIMER("vksplat.selection_overlay.populateUniforms");
            const int active_sh_degree = effectiveRenderShDegree(splat_data, request.sh_degree, request.scene.node_active_sh_degrees);
            const int resident_sh_degree =
                current_input_sh_degree_ >= 0
                    ? std::min(active_sh_degree, current_input_sh_degree_)
                    : active_sh_degree;
            populateVksplatCameraUniforms(uniforms,
                                          request.frame_view,
                                          resident_sh_degree,
                                          renderShNLayoutSlots(resident_sh_degree, current_input_sh_degree_),
                                          buffers_.num_splats,
                                          buffers_.num_splats,
                                          request.equirectangular,
                                          request.gut,
                                          request.mip_filter,
                                          request.equirectangular
                                              ? 0.0f
                                              : orthographicEyeSetback(request.frame_view, splat_data, request.scene,
                                                                       false),
                                          // Reveal and custom effects run on the 3DGUT kernels.
                                          lfs::rendering::isRayQuadBackend(request.raster_backend) &&
                                              !request.reveal.has_value() && !request.custom_effect.has_value());
            uniforms.color_exposure = std::isfinite(request.color_exposure) ? std::clamp(request.color_exposure, 0.1f, 8.0f) : 1.0f;
            uniforms.color_tonemapping = static_cast<std::uint32_t>(std::clamp(request.color_tonemapping, 0, 6));
            uniforms.splat_render_profile = request.splat_render_profile == 1 ? 1u : 0u;
            uniforms.step = static_cast<std::uint32_t>(modelTransformCount(request.scene.model_transforms));
            uniforms.sort_capacity = static_cast<std::uint32_t>(
                resident_depth_wave_capacity_ > 0 ? resident_depth_wave_capacity_ : HIGS_DEPTH_WAVE_INSTANCES);
            if (request.depth_view || request.normal_view || request.require_exact_depth)
                uniforms.mip_filter |= 2u;
            if (request.fringe_depth_fallback && !request.frame_view.orthographic &&
                !request.depth_view && !request.normal_view && !depth_capture_expected_)
                uniforms.mip_filter |= 16u;
        }

        // This pass re-reads the resident sort buffers in shared arena scratch:
        // hold the arena frame across the submit so a training iteration cannot
        // reset the offset and overwrite them mid-batch.
        std::optional<RasterizerArenaRenderGuard> overlay_arena_guard;
        if (synchronize_input_read && last_render_used_shared_scratch_ && shared_scratch_.block) {
            try {
                renewArenaHandoff();
                overlay_arena_guard.emplace(&arena_handoff_token_, camera_navigating_);
            } catch (const std::exception& e) {
                if (context_)
                    context_->noteFailure(e);
                return std::unexpected(std::format(
                    "VkSplat selection overlay arena unavailable: {}", e.what()));
            }
        }

        lfs::Status compose_status;
        const auto completion_candidate = nextRenderCompletionValue("selection overlay pass");
        if (!completion_candidate) {
            return std::unexpected(legacyErrorString(completion_candidate.error()));
        }
        const std::uint64_t completion_value = *completion_candidate;
        // This pass re-reads the storages bound by the previous prepareInputs;
        // extend their retirement to cover this submit.
        if (!retired_input_storages_.empty()) {
            retired_input_storages_.back().first =
                std::max(retired_input_storages_.back().first, completion_value);
        }
        try {
            LOG_TIMER("vksplat.selection_overlay.batch_total");
            auto batch = DeviceGuard(&renderer_,
                                     /*use_fence=*/false,
                                     render_complete_timeline_,
                                     completion_value,
                                     vulkan_render_complete_timeline_,
                                     completion_value);
            {
                LOG_TIMER("vksplat.selection_overlay.record");
                {
                    LOG_TIMER("vksplat.selection_overlay.record.executeRasterizeForward");
                    if (last_render_used_macro_chain_) {
                        // The resident sort/range buffers hold the macro chain's
                        // layout; re-rasterize through the macro path.
                        renderer_.executeMacroDepthWaves(
                            uniforms,
                            buffers_,
                            resident_depth_wave_armed_,
                            resident_sort_bits_,
                            overlay_bindings->selection_mask,
                            overlay_bindings->preview_mask,
                            overlay_bindings->selection_colors,
                            overlay_bindings->overlay_params,
                            overlay_bindings->raster_overlays_active,
                            true, request.exact_depth_sample_mask);
                    } else {
                        renderer_.executeLegacyDepthWaves(
                            uniforms,
                            buffers_,
                            resident_depth_wave_armed_,
                            resident_sort_bits_,
                            overlay_bindings->selection_mask,
                            overlay_bindings->preview_mask,
                            overlay_bindings->selection_colors,
                            buffers_.overlay_flags.deviceBuffer,
                            overlay_bindings->overlay_params,
                            overlay_bindings->transform_indices,
                            overlay_bindings->model_transforms,
                            request.gut,
                            overlay_bindings->raster_overlays_active);
                    }
                }
                {
                    LOG_TIMER("vksplat.selection_overlay.record.composePixelState");
                    compose_status = composePixelState(
                        context,
                        renderer_.activeCommandBuffer(),
                        uniforms,
                        request.frame_view.background_color,
                        output_slot,
                        ring_slot,
                        request.transparent_background,
                        request.depth_view,
                        request.depth_view_min,
                        request.depth_view_max,
                        request.depth_visualization_mode, request.normal_view);
                }
            }
        } catch (const std::exception& e) {
            if (context_)
                context_->noteFailure(e);
            // Recording failures cancel without reserving a timeline value.
            // If post-submit bookkeeping threw, the pipeline's host-side record
            // proves that vkQueueSubmit accepted the signal; no completion wait
            // is needed on either path.
            if (renderer_.wasTimelineSignalSubmitted(render_complete_timeline_, completion_value)) {
                last_submitted_render_value_ = completion_value;
                if (overlay_arena_guard) {
                    overlay_arena_guard->awaitVulkanRelease(render_complete_cuda_.handle(), completion_value, render_stream_);
                }
            }
            return std::unexpected(std::format("VkSplat selection overlay pass failed: {}", e.what()));
        }
        if (!renderer_.wasTimelineSignalSubmitted(render_complete_timeline_, completion_value)) {
            return std::unexpected(std::format(
                "VkSplat selection overlay completed recording without submitting its timeline signal "
                "(timeline={:#x}, candidate_value={}, last_submitted_value={})",
                vkHandleValue(render_complete_timeline_),
                completion_value,
                last_submitted_render_value_.load(std::memory_order_acquire)));
        }
        last_submitted_render_value_.store(completion_value, std::memory_order_release);
        if (overlay_arena_guard) {
            overlay_arena_guard->awaitVulkanRelease(render_complete_cuda_.handle(), completion_value, render_stream_);
        }
        if (live_submit_callback_) {
            live_submit_callback_(completion_value);
        }
        if (!compose_status) {
            return std::unexpected(legacyErrorString(compose_status.error()));
        }

        ring_.publishCompletion(ring_slot, completion_value);
        if (context_ != nullptr && ring_slot < ring_graphics_consumer_serial_.size()) {
            ring_graphics_consumer_serial_[ring_slot] = context_->lastFrameSubmitSerial() + 1;
        }
        auto& updated_output = ring_.slotAt(outputSlotIndex(output_slot), ring_slot);
        updated_output.completion_value = completion_value;
        updated_output.full_exact_depth = (request.depth_view || request.normal_view || request.require_exact_depth) &&
                                          request.exact_depth_sample_mask.empty();
        updated_output.pixel_geometry = {
            .storage_size = size,
            .full_raster_size = request.frame_view.cameraSize(),
            .storage_origin = request.frame_view.subregion_origin,
        };
        updated_output.orthographic = request.frame_view.orthographic;
        return RenderResult{
            .image = updated_output.image.image,
            .image_view = updated_output.image.view,
            .image_layout = updated_output.layout,
            .generation = updated_output.generation,
            .depth_image = updated_output.depth_image.image,
            .depth_image_view = updated_output.depth_image.view,
            .depth_image_layout = updated_output.depth_layout,
            .depth_generation = updated_output.generation,
            .full_exact_depth = updated_output.full_exact_depth,
            .size = size,
            .alloc_size = updated_output.alloc_size,
            .flip_y = false,
            .completion_semaphore = render_complete_timeline_,
            .completion_value = completion_value,
        };
    }

    std::expected<VksplatViewportRenderer::RenderResult, std::string> VksplatViewportRenderer::render(
        VulkanContext& context,
        const lfs::core::SplatData& splat_data,
        const lfs::rendering::ViewportRenderRequest& request,
        const bool force_input_upload,
        const OutputSlot output_slot,
        const bool synchronize_input_upload) {
        std::optional<PreparedDraw> custom_prepared;
        if (request.custom_effect) {
            auto prepared = prepare(context, splat_data, request, output_slot, synchronize_input_upload);
            if (!prepared)
                return std::unexpected(prepared.error());
            custom_prepared = *prepared;
        }
        const glm::ivec2 size = request.frame_view.size;
        if (size.x <= 0 || size.y <= 0) {
            return std::unexpected("VkSplat received an invalid viewport size");
        }
        if (request.equirectangular && !request.gut) {
            return std::unexpected("VkSplat equirectangular rendering requires the 3DGUT backend");
        }
        if (!context.externalMemoryInteropEnabled()) {
            return std::unexpected("VkSplat forward path requires CUDA/Vulkan external-memory interop");
        }
        // Reconcile input-storage retirements on every exit (success, early
        // return, or exception) so a frame that never reached its submit can't
        // leave an entry keyed to a timeline value that never signals.
        struct RetirementReconcile {
            VksplatViewportRenderer* self;
            ~RetirementReconcile() { self->clampOrphanedInputRetirements(); }
        } retirement_reconcile{this};

        const int active_sh_degree = effectiveRenderShDegree(splat_data, request.sh_degree, request.scene.node_active_sh_degrees);
        if (auto ok = ensureInitialized(context); !ok) {
            return std::unexpected(ok.error());
        }
        const auto completion_candidate = nextRenderCompletionValue("forward pass");
        if (!completion_candidate) {
            return std::unexpected(legacyErrorString(completion_candidate.error()));
        }
        const std::uint64_t completion_value = *completion_candidate;
        const lfs::core::CUDAStreamGuard stream_guard(render_stream_);

        drainRetiredScratchBuffers(false);
        drainOutputImagePool(false);
        trimOutputImagePoolAged();

        const std::size_t ring_slot =
            synchronize_input_upload ? acquireTrainingRingSlot() : acquireRingSlot();
        if (auto ok = waitForRingSlot(ring_slot, "render"); !ok) {
            return std::unexpected(legacyErrorString(ok.error()));
        }
        // From this point onward a failed render may have partially rewritten the
        // shared sort/raster state. Publish it for overlay reuse only after submit.
        bool stochastic_committed = false;
        const auto stochastic_failure = ScopeExit([&] {
            if (!stochastic_committed) {
                stochastic_projection_cache_ = {};
                stochastic_histories_[static_cast<std::size_t>(output_slot)].valid = false;
            }
        });
        resident_depth_wave_armed_ = 0;
        resident_sort_bits_ = 0;
        if (const auto visibility_stats = renderer_.pollDeferredPrimitiveVisibilityStats()) {
            const double ratio = visibility_stats->num_splats == 0
                                     ? 0.0
                                     : static_cast<double>(visibility_stats->visible_count) /
                                           static_cast<double>(visibility_stats->num_splats);
            LOG_PERF("vksplat.render.visible_primitives count={} total={} ratio={:.4f}",
                     visibility_stats->visible_count,
                     visibility_stats->num_splats,
                     ratio);
        }
        const auto instance_stats = renderer_.pollDeferredTileInstanceStats();
        if (instance_stats) {
            if (instance_stats->count_overflow) {
                buffers_.num_indices = 0;
                return std::unexpected(
                    "VkSplat tile-instance prefix sum overflowed signed 32-bit capacity");
            }
            buffers_.num_indices = instance_stats->raw_count;
            if (instance_stats->waves_needed > instance_stats->waves_armed) {
                return std::unexpected(std::format(
                    "VkSplat depth-wave budget exceeded: frame required {} waves of {} armed "
                    "(K={} instances/wave)",
                    instance_stats->waves_needed,
                    instance_stats->waves_armed,
                    HIGS_DEPTH_WAVE_INSTANCES));
            }
        }
        bool lod_feedback_changed = false;
        const auto lod_stats = renderer_.pollDeferredLodSelectionStats();
        if (lod_stats) {
            // Start the next frame at the threshold that actually fit. The
            // gradual controller can refine it, but cannot undo same-frame repair.
            if (std::isfinite(lod_stats->threshold_scale) && lod_stats->threshold_scale > 1.0f) {
                gpu_lod_pixel_scale_feedback_ = std::min(
                    64.0f, gpu_lod_pixel_scale_feedback_ * lod_stats->threshold_scale);
            }
            gpu_lod_last_candidate_count_ = lod_stats->candidate_count;
            gpu_lod_last_overflow_count_ = lod_stats->overflow_count;
            const bool overflowed =
                lod_stats->overflow_count > 0 ||
                lod_stats->candidate_count > lod_stats->rendered_capacity;

            std::size_t miss_count = 0;
            if (!lod_stats->protected_chunks.empty() || !lod_stats->miss_candidates.empty()) {
                gpu_lod_protected_chunks_ = lod_stats->protected_chunks;
                gpu_lod_prefetch_requests_.clear();
                // GPU compaction order is nondeterministic; restore the
                // priority-descending order the pager's budget gate expects.
                auto miss_candidates = lod_stats->miss_candidates;
                std::sort(miss_candidates.begin(),
                          miss_candidates.end(),
                          [](const auto& a, const auto& b) { return a.second > b.second; });
                gpu_lod_prefetch_requests_.reserve(miss_candidates.size());
                for (const auto& [chunk, priority] : miss_candidates) {
                    gpu_lod_prefetch_requests_.push_back({.chunk = chunk, .priority = priority});
                }
                miss_count = miss_candidates.size();
                gpu_lod_prefetch_valid_ = true;
                if (lod_stats->protected_overflow > 0 || lod_stats->miss_overflow > 0) {
                    LOG_PERF("vksplat.lod_compact_overflow protected_dropped={} miss_dropped={}",
                             lod_stats->protected_overflow, lod_stats->miss_overflow);
                }
                static std::uint32_t gpu_lod_prefetch_log_counter = 0;
                const std::uint32_t prefetch_log_counter = ++gpu_lod_prefetch_log_counter;
                if (!miss_candidates.empty() &&
                    (prefetch_log_counter <= 5u || (prefetch_log_counter % 60u) == 0u)) {
                    LOG_PERF("vksplat.lod_gpu_prefetch protected={} candidates={}",
                             gpu_lod_protected_chunks_.size(),
                             miss_candidates.size());
                }
            }
            gpu_lod_last_miss_count_ = miss_count;

            // Pool utilization is the treelet gate metric: the
            // fraction of resident pool nodes the live cut actually renders.
            static std::uint32_t lod_utilization_log_counter = 0;
            if ((++lod_utilization_log_counter % 60u) == 0u && lod_page_cache_.configured()) {
                const auto& cache_snapshot = lod_page_cache_.snapshot();
                const std::size_t resident_pages =
                    std::min(cache_snapshot.resident_chunks, cache_snapshot.physical_pages);
                const std::size_t pool_nodes = resident_pages * LodPageCache::kChunkSplats;
                const std::size_t touched_pages =
                    gpu_lod_protected_chunks_.size() + gpu_lod_prefetch_requests_.size();
                if (pool_nodes > 0) {
                    LOG_PERF("vksplat.lod_utilization cut={} resident_pages={} pool_nodes={} "
                             "util={:.1f}% touched_pages={} cut_per_touched={}",
                             lod_stats->candidate_count,
                             resident_pages,
                             pool_nodes,
                             100.0 * static_cast<double>(lod_stats->candidate_count) /
                                 static_cast<double>(pool_nodes),
                             touched_pages,
                             touched_pages > 0 ? lod_stats->candidate_count / touched_pages : 0);
                }
            }

            // Damped threshold controller with a wide deadband; the per-frame
            // rate clamp keeps the limit (and with it the global transition
            // band and the touch set) stable at rest.
            const float previous_feedback = gpu_lod_pixel_scale_feedback_;
            // Admission freeze: wants deferred, zero admissions, nothing in
            // flight — every resident page is part of the live cut and can
            // never age out, so the deferred set is permanent at this
            // threshold. Budget-deferral cannot false-positive (it always
            // coexists with admissions or in-flight work).
            const bool admission_frozen =
                lod_page_cache_.deferredRequestCount() > 0 &&
                lod_page_cache_.admittedRequestCount() == 0 &&
                !lod_page_cache_.hasOutstandingWork();
            gpu_lod_frozen_frames_ = admission_frozen ? gpu_lod_frozen_frames_ + 1 : 0;
            if (lod_stats->rendered_capacity > 0) {
                const bool converging = miss_count > 0 || lod_page_cache_.hasOutstandingWork();
                const double fill_ratio =
                    static_cast<double>(lod_stats->candidate_count) /
                    static_cast<double>(lod_stats->rendered_capacity);
                float target = gpu_lod_pixel_scale_feedback_;
                if (overflowed) {
                    target *= static_cast<float>(
                        std::clamp(std::pow(std::max(fill_ratio / 0.97, 1.0), 0.85), 1.02, 1.15));
                } else if (fill_ratio < 0.85 &&
                           gpu_lod_frozen_frames_ < kLodAdmissionFrozenFrames) {
                    // While streaming converges, parents stand in for missing
                    // children and the candidate count runs low — recover
                    // GENTLY rather than freezing: a coarse cut always has
                    // misses in flight, so a freeze would let one transient
                    // overflow ratchet the limit up with no path back down.
                    // Do NOT coarsen toward "the touch set fits the pool":
                    // the cut uses only a sliver of each touched chunk, so
                    // that equilibrium is dozens of times coarser than the
                    // splat budget. Overcommit is the designed operating
                    // point — parents stand in for missing chunks and
                    // priority admission allocates pages toward the gaze.
                    // The one exception is a sustained admission freeze:
                    // descending further only grows a want set that can
                    // never be served (budget ≈ pool pathologies dig to the
                    // 0.05 floor and freeze whole level bands). Halt the
                    // descent there — one-sided, never force-coarsen.
                    const double floor_rate = converging ? 0.98 : 0.90;
                    target *= static_cast<float>(
                        std::clamp(std::pow(std::max(fill_ratio / 0.85, 0.05), 0.5), floor_rate, 1.0));
                }
                // The ceiling must accommodate tight budgets on km-scale
                // scenes: close-up views legitimately need the limit dozens of
                // times coarser to fit the cut, or capacity-clamp truncation
                // punches holes in the image. Recovery handles coming back.
                constexpr float kMaxRatePerFrame = 1.03f;
                gpu_lod_pixel_scale_feedback_ = std::clamp(
                    std::clamp(target,
                               gpu_lod_pixel_scale_feedback_ / kMaxRatePerFrame,
                               gpu_lod_pixel_scale_feedback_ * kMaxRatePerFrame),
                    0.05f,
                    64.0f);
            }
            // Keep refining an underfilled cut without waiting for camera input.
            // Same-frame budget repair already found a fitting cut; retrying its
            // damped refinement at rest can cycle across a discrete tree level.
            lod_feedback_changed = lod_stats->threshold_scale <= 1.0f &&
                                   gpu_lod_pixel_scale_feedback_ != previous_feedback;
            if (overflowed || std::abs(gpu_lod_pixel_scale_feedback_ - previous_feedback) > 0.01f) {
                LOG_PERF(
                    "vksplat.lod_gpu_selection candidates={} capacity={} overflow={} feedback={:.3f}",
                    lod_stats->candidate_count,
                    lod_stats->rendered_capacity,
                    lod_stats->overflow_count,
                    gpu_lod_pixel_scale_feedback_);
            }
        }

        const bool lod_indices_present = request.lod_count > 0 && request.lod_indices != nullptr;
        const bool gpu_lod_requested =
            request.lod_gpu_traversal.enabled &&
            request.lod_gpu_traversal.node_count > 0 &&
            request.lod_gpu_traversal.output_capacity > 0;
        const bool lod_request_active = lod_indices_present || gpu_lod_requested;
        const bool lod_logical_indices_present =
            lod_indices_present && request.lod_logical_indices != nullptr;
        const bool lod_levels_present =
            lod_indices_present && request.lod_debug_mode && request.lod_levels != nullptr;
        const bool lod_weights_present =
            lod_indices_present && request.lod_weights != nullptr;
        const bool rad_backed_lod_pages =
            lod_request_active &&
            splat_data.lod_tree &&
            splat_data.lod_tree->rad_source.valid();
        std::optional<RasterizerArenaRenderGuard> shared_arena_guard;
        std::vector<LodPageCache::PendingUpload> lod_page_uploads;
        std::vector<std::uint32_t> protected_lod_chunks;
        bool lod_page_inputs_active = false;
        bool partial_lod_page_inputs = false;
        bool queue_lod_prefetch_after_render = false;
        const bool gpu_lod_prefetch_source =
            gpu_lod_requested &&
            gpu_lod_prefetch_valid_;
        if (lod_request_active) {
            (void)ensureLodPageCacheSnapshot(splat_data);
            lod_page_inputs_active =
                rad_backed_lod_pages &&
                lod_page_cache_.configured();
            partial_lod_page_inputs =
                lod_page_inputs_active &&
                !lod_page_cache_.fullyResident();
            queue_lod_prefetch_after_render =
                partial_lod_page_inputs &&
                (gpu_lod_prefetch_source ||
                 (request.lod_touched_chunks != nullptr &&
                  request.lod_touched_chunk_count > 0));
            if (lod_page_inputs_active) {
                lod_page_cache_.beginFrame();
                if (queue_lod_prefetch_after_render) {
                    if (gpu_lod_prefetch_source) {
                        lod_page_cache_.submitTraversalPriority(
                            std::span<const LodPageCache::ChunkRequest>(gpu_lod_prefetch_requests_),
                            gpu_lod_protected_chunks_);
                    } else {
                        protected_lod_chunks =
                            collectProtectedLodChunks(request,
                                                      splat_data.lod_tree ? splat_data.lod_tree->chunk_count() : 0u);
                        lod_page_cache_.submitTraversalPriority(
                            std::span<const std::uint32_t>(
                                request.lod_touched_chunks,
                                request.lod_touched_chunk_count),
                            protected_lod_chunks);
                    }
                }
            }
        }

        std::expected<InputBindingResult, std::string> input_binding = InputBindingResult{};
        // Discard transient per-frame waits if preparation aborts before
        // DeviceGuard enters a command batch. Persistent LOD upload waits are
        // tracked separately in pending_lod_*_wait_value_ and re-attached on the
        // next batch until vkQueueSubmit actually consumes them.
        bool command_batch_entered = false;
        const auto pending_wait_cleanup = ScopeExit([&] {
            if (!command_batch_entered) {
                for (const auto& timeline : upload_timelines_) {
                    renderer_.discardPendingTimelineWaitsFor(timeline.vk_semaphore.semaphore);
                }
                renderer_.discardPendingTimelineWaitsFor(
                    overlay_upload_timelines_[ring_slot].vk_semaphore.semaphore);
                renderer_.discardPendingTimelineWaitsFor(lod_engine_timeline_.vk_semaphore.semaphore);
                if (vulkan_render_complete_timeline_ != VK_NULL_HANDLE) {
                    renderer_.discardPendingTimelineWaitsFor(vulkan_render_complete_timeline_);
                }
            }
        });
        if (lod_page_inputs_active) {
            if (auto ok = ensureLodPageInputStorage(context,
                                                    splat_data,
                                                    active_sh_degree);
                !ok) {
                return std::unexpected(ok.error());
            }
            // Engine-published pages: release reservations / flip residency
            // before the tree-storage pass so page maps reach the GPU the same
            // frame their data does (data lands first, maps never lead it).
            auto published = lod_upload_engine_.collectPublished();
            if (!published.empty()) {
                std::size_t published_pages = 0;
                for (const auto& upload : published) {
                    if (upload.error.empty()) {
                        ++published_pages;
                    } else {
                        LOG_ERROR("VkSplat LOD page upload failed (chunk {}): {}", upload.chunk, upload.error);
                    }
                }
                lod_page_cache_.completeUploads(published);
                if (published_pages > 0) {
                    pending_lod_engine_wait_value_ =
                        std::max(pending_lod_engine_wait_value_,
                                 lod_upload_engine_.lastPublishedSignalValue());
                    logLodUploadProgress(published_pages);
                }
            }
            // Remaining pending uploads are pinned-root/in-core pages served
            // from resident tensors; their tree metadata is expanded on the
            // render thread (engine pages carry their own).
            lod_page_uploads = lod_page_cache_.drainPendingUploads();
            lod_sync_meta_pages_.clear();
            for (const auto& upload : lod_page_uploads) {
                lod_sync_meta_pages_.push_back(upload.page);
            }
            if (auto ok = uploadLodPageInputs(splat_data, lod_page_uploads, ring_slot); !ok) {
                return std::unexpected(ok.error());
            }
        } else {
            input_binding = prepareInputs(context,
                                          splat_data,
                                          ring_slot,
                                          force_input_upload,
                                          active_sh_degree);
        }
        if (!input_binding) {
            return std::unexpected(input_binding.error());
        }
        if (lod_request_active) {
            if (auto ok = ensureGpuLodTreeStorage(splat_data); !ok) {
                static std::string last_gpu_lod_storage_error;
                if (last_gpu_lod_storage_error != ok.error()) {
                    last_gpu_lod_storage_error = ok.error();
                    LOG_WARN("{}", ok.error());
                }
            }
        }
        if (lod_page_inputs_active) {
            // After tree storage exists: (re)configure the engine with the
            // payload + metadata pool layouts and install the decode-worker
            // page sink for subsequent streaming.
            configureLodUploadEngine(splat_data);
        }
        const bool gpu_lod_index_map_active =
            lod_indices_present &&
            lod_logical_indices_present &&
            gpu_lod_tree_.valid &&
            gpu_lod_tree_.chunk_to_page.deviceBuffer.buffer != VK_NULL_HANDLE;
        const bool gpu_lod_select_active =
            request.lod_gpu_traversal.enabled &&
            request.lod_gpu_traversal.node_count > 0 &&
            request.lod_gpu_traversal.output_capacity > 0 &&
            gpu_lod_tree_.valid &&
            gpu_lod_tree_.node_bounds.deviceBuffer.buffer != VK_NULL_HANDLE &&
            gpu_lod_tree_.node_links.deviceBuffer.buffer != VK_NULL_HANDLE &&
            gpu_lod_tree_.chunk_to_page.deviceBuffer.buffer != VK_NULL_HANDLE;
        const std::size_t gpu_lod_select_capacity =
            gpu_lod_select_active
                ? std::min({request.lod_gpu_traversal.output_capacity,
                            buffers_.num_splats,
                            static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())})
                : 0u;
        const bool gpu_lod_select_dispatch_active = gpu_lod_select_capacity > 0;
        const std::size_t gpu_lod_render_capacity =
            gpu_lod_select_dispatch_active ? gpu_lod_select_capacity : 0u;
        const bool gpu_lod_render_active = gpu_lod_render_capacity > 0;
        gpu_lod_selection_active_ = gpu_lod_render_active;
        gpu_lod_render_capacity_last_ = gpu_lod_render_capacity;

        const std::size_t active_splat_count =
            gpu_lod_render_active
                ? gpu_lod_render_capacity
                : (lod_indices_present ? request.lod_count : buffers_.num_splats);
        // Stage LOD indices on host; actual GPU upload happens inside the
        // active command batch right before projection dispatch.
        if (gpu_lod_render_active) {
            buffers_.has_lod_indices = true;
            lod_indices_upload_pending_ = false;
        } else if (request.lod_count > 0 && request.lod_indices != nullptr) {
            auto& lod_buf = buffers_.lod_indices;
            const bool device_needs_resize =
                lod_buf.deviceBuffer.buffer == VK_NULL_HANDLE || lod_buf.deviceSize() < request.lod_count;
            const bool signature_changed =
                !uploaded_lod_indices_.valid ||
                uploaded_lod_indices_.model != &splat_data ||
                uploaded_lod_indices_.count != request.lod_count ||
                (request.lod_selection_hash != 0
                     ? uploaded_lod_indices_.hash != request.lod_selection_hash
                     : uploaded_lod_indices_.generation != request.lod_generation);
            const bool host_size_changed = lod_buf.size() != request.lod_count;
            if (device_needs_resize) {
                renderer_.resizeAndCopyDeviceBuffer(lod_buf, request.lod_count, false);
            }
            lod_indices_upload_pending_ =
                !gpu_lod_index_map_active &&
                (device_needs_resize || signature_changed || host_size_changed);
            if (lod_indices_upload_pending_) {
                lod_buf.resize(request.lod_count);
                std::memcpy(lod_buf.data(), request.lod_indices, request.lod_count * sizeof(uint32_t));
                uploaded_lod_indices_ = {.model = &splat_data,
                                         .count = request.lod_count,
                                         .hash = request.lod_selection_hash,
                                         .generation = request.lod_generation,
                                         .valid = true};
            } else if (gpu_lod_index_map_active && (device_needs_resize || signature_changed || host_size_changed)) {
                uploaded_lod_indices_ = {.model = &splat_data,
                                         .count = request.lod_count,
                                         .hash = request.lod_selection_hash,
                                         .generation = request.lod_generation,
                                         .valid = true};
            }
            buffers_.has_lod_indices = true;
        } else {
            buffers_.has_lod_indices = false;
            lod_indices_upload_pending_ = false;
        }
        if (gpu_lod_render_active) {
            buffers_.has_lod_logical_indices = true;
            lod_logical_indices_upload_pending_ = false;
        } else if (lod_logical_indices_present) {
            auto& lod_logical_buf = buffers_.lod_logical_indices;
            const bool device_needs_resize =
                lod_logical_buf.deviceBuffer.buffer == VK_NULL_HANDLE ||
                lod_logical_buf.deviceSize() < request.lod_count;
            const bool signature_changed =
                !uploaded_lod_logical_indices_.valid ||
                uploaded_lod_logical_indices_.model != &splat_data ||
                uploaded_lod_logical_indices_.count != request.lod_count ||
                (request.lod_selection_hash != 0
                     ? uploaded_lod_logical_indices_.hash != request.lod_selection_hash
                     : uploaded_lod_logical_indices_.generation != request.lod_generation);
            const bool host_size_changed = lod_logical_buf.size() != request.lod_count;
            if (device_needs_resize) {
                renderer_.resizeAndCopyDeviceBuffer(lod_logical_buf, request.lod_count, false);
            }
            lod_logical_indices_upload_pending_ = device_needs_resize || signature_changed || host_size_changed;
            if (lod_logical_indices_upload_pending_) {
                lod_logical_buf.resize(request.lod_count);
                std::memcpy(lod_logical_buf.data(), request.lod_logical_indices, request.lod_count * sizeof(uint32_t));
                uploaded_lod_logical_indices_ = {.model = &splat_data,
                                                 .count = request.lod_count,
                                                 .hash = request.lod_selection_hash,
                                                 .generation = request.lod_generation,
                                                 .valid = true};
            }
            buffers_.has_lod_logical_indices = true;
        } else {
            buffers_.has_lod_logical_indices = false;
            lod_logical_indices_upload_pending_ = false;
        }
        if (gpu_lod_render_active) {
            // Selector writes per-node levels alongside indices; nothing to upload.
            buffers_.has_lod_levels = request.lod_debug_mode;
            lod_levels_upload_pending_ = false;
        } else if (lod_levels_present) {
            auto& lod_levels_buf = buffers_.lod_levels;
            const bool device_needs_resize =
                lod_levels_buf.deviceBuffer.buffer == VK_NULL_HANDLE ||
                lod_levels_buf.deviceSize() < request.lod_count;
            const bool signature_changed =
                !uploaded_lod_levels_.valid ||
                uploaded_lod_levels_.model != &splat_data ||
                uploaded_lod_levels_.count != request.lod_count ||
                (request.lod_selection_hash != 0
                     ? uploaded_lod_levels_.hash != request.lod_selection_hash
                     : uploaded_lod_levels_.generation != request.lod_generation);
            const bool host_size_changed = lod_levels_buf.size() != request.lod_count;
            if (device_needs_resize) {
                renderer_.resizeAndCopyDeviceBuffer(lod_levels_buf, request.lod_count, false);
            }
            lod_levels_upload_pending_ = device_needs_resize || signature_changed || host_size_changed;
            if (lod_levels_upload_pending_) {
                lod_levels_buf.resize(request.lod_count);
                std::memcpy(lod_levels_buf.data(), request.lod_levels, request.lod_count * sizeof(uint32_t));
                uploaded_lod_levels_ = {.model = &splat_data,
                                        .count = request.lod_count,
                                        .hash = request.lod_selection_hash,
                                        .generation = request.lod_generation,
                                        .valid = true};
            }
            buffers_.has_lod_levels = true;
        } else {
            buffers_.has_lod_levels = false;
            lod_levels_upload_pending_ = false;
        }
        if (gpu_lod_render_active) {
            // Projection gates on the selector's appended count, so every
            // consumed entry of lod_gpu_weights was written this frame.
            buffers_.has_lod_weights = true;
            lod_weights_upload_pending_ = false;
        } else if (lod_weights_present) {
            auto& lod_weights_buf = buffers_.lod_weights;
            const bool device_needs_resize =
                lod_weights_buf.deviceBuffer.buffer == VK_NULL_HANDLE ||
                lod_weights_buf.deviceSize() < request.lod_count;
            const bool signature_changed =
                !uploaded_lod_weights_.valid ||
                uploaded_lod_weights_.model != &splat_data ||
                uploaded_lod_weights_.count != request.lod_count ||
                uploaded_lod_weights_.generation != request.lod_generation;
            const bool host_size_changed = lod_weights_buf.size() != request.lod_count;
            if (device_needs_resize) {
                renderer_.resizeAndCopyDeviceBuffer(lod_weights_buf, request.lod_count, false);
            }
            lod_weights_upload_pending_ = device_needs_resize || signature_changed || host_size_changed;
            if (lod_weights_upload_pending_) {
                lod_weights_buf.resize(request.lod_count);
                std::memcpy(lod_weights_buf.data(), request.lod_weights, request.lod_count * sizeof(float));
                uploaded_lod_weights_ = {.model = &splat_data,
                                         .count = request.lod_count,
                                         .hash = request.lod_selection_hash,
                                         .generation = request.lod_generation,
                                         .valid = true};
            }
            buffers_.has_lod_weights = true;
        } else {
            buffers_.has_lod_weights = false;
            lod_weights_upload_pending_ = false;
        }

        // lod_enabled bit flags:
        //   bit0 (1): LOD index indirection active
        //   bit1 (2): LOD-level debug coloring active
        //   bit2 (4): Spark LOD opacity encoding active
        //   bit3 (8): lod_logical_indices is bound for logical overlay/model ids
        //   bit4 (16): lod_weights is bound for transition opacity blending
        //   bit5 (32): GPU count gate — valid prefix length read from lod_counts[0]
        VulkanGSRendererUniforms uniforms{};
        {
            LOG_TIMER("vksplat.render.populateUniforms");
            populateVksplatCameraUniforms(uniforms,
                                          request.frame_view,
                                          active_sh_degree,
                                          renderShNLayoutSlots(active_sh_degree, current_input_sh_degree_),
                                          active_splat_count,
                                          buffers_.num_splats,
                                          request.equirectangular,
                                          request.gut,
                                          request.mip_filter,
                                          request.equirectangular
                                              ? 0.0f
                                              : orthographicEyeSetback(request.frame_view, splat_data, request.scene,
                                                                       force_input_upload),
                                          // Reveal and custom effects run on the 3DGUT kernels.
                                          lfs::rendering::isRayQuadBackend(request.raster_backend) &&
                                              !request.reveal.has_value() && !request.custom_effect.has_value());
            uniforms.color_exposure = std::isfinite(request.color_exposure) ? std::clamp(request.color_exposure, 0.1f, 8.0f) : 1.0f;
            uniforms.color_tonemapping = static_cast<std::uint32_t>(std::clamp(request.color_tonemapping, 0, 6));
            uniforms.splat_render_profile = request.splat_render_profile == 1 ? 1u : 0u;
            uniforms.step = static_cast<std::uint32_t>(modelTransformCount(request.scene.model_transforms));
            uniforms.lod_enabled = (lod_indices_present || gpu_lod_render_active) ? 1u : 0u;
            if (lod_logical_indices_present || gpu_lod_render_active) {
                uniforms.lod_enabled |= 8u;
            }
            if (buffers_.has_lod_weights) {
                uniforms.lod_enabled |= 16u;
            }
            uniforms.lod_count = (lod_indices_present || gpu_lod_render_active)
                                     ? static_cast<std::uint32_t>(active_splat_count)
                                     : 0u;
            if (gpu_lod_render_active) {
                uniforms.lod_enabled |= 32u;
            }
            if ((lod_indices_present || gpu_lod_render_active) &&
                splat_data.lod_tree &&
                splat_data.lod_tree->lod_opacity_encoded) {
                // Bit 2 (value 4): Spark LOD opacity encoding is active (opacity may exceed 1.0).
                uniforms.lod_enabled |= 4u;
            }
        }
        if ((uniforms.lod_enabled & 1u) != 0u && buffers_.has_lod_levels) {
            uniforms.lod_enabled |= 2u;
        }

        const auto prepared = custom_prepared ? *custom_prepared : prepareDecision(request, output_slot, synchronize_input_upload);
        if (prepare_custom) {
            auto ready = prepare_custom(prepared, request);
            if (!ready)
                return std::unexpected(std::string(ready.error().user_message()));
        }
        // Editing guides and deterministic captures retain their existing exact
        // alpha-blended behavior. This option changes transparency, not projection.
        const int requested_mode = static_cast<int>(request.transparency_mode);
        const bool stochastic_active = prepared.stochastic;
        uniforms.stochastic_mode = stochastic_active ? static_cast<std::uint32_t>(requested_mode) : 0u;
        // The setting is global: switching it off frees every view's history.
        if (requested_mode == 0) {
            for (std::size_t slot = 0; slot < kOutputSlotCount; ++slot)
                releaseUnusedStochasticBuffers(static_cast<OutputSlot>(slot), 0u);
        } else {
            releaseUnusedStochasticBuffers(output_slot, uniforms.stochastic_mode);
        }

        // Depth view and camera-frustum occlusion consume per-pixel median depth.
        // mip_filter bit 1
        // switches the macro compose to an exact per-pixel replay of the single
        // batch that crosses transmittance 0.5, so the map is smooth instead of
        // quantized to the crossing batch's leading splat. Bit 0 stays the mip
        // anti-aliasing flag; the raster reads them independently.
        if (request.depth_view || request.normal_view || request.require_exact_depth) {
            uniforms.mip_filter |= 2u;
        }
        if (request.fringe_depth_fallback && !request.frame_view.orthographic &&
            !request.depth_view && !request.normal_view && !depth_capture_expected_) {
            uniforms.mip_filter |= 16u;
        }
        const bool higs_warmup_frame = prepared.warmup;
        const bool higs_active = prepared.inputs.survivors;
        if (prepared.inputs.banded) {
            // Keep projection and coverage decisions in full-image coordinates.
            // HiGS also retains the full grid: repartitioning its depth waves
            // per band changes half-precision blending and median depth.
            uniforms.mip_filter |= 4u;
            if (higs_active) {
                uniforms.grid_width = _CEIL_DIV(uniforms.camera_width, TILE_WIDTH);
                uniforms.grid_height = _CEIL_DIV(uniforms.camera_height, TILE_HEIGHT);
            }
        }
        // The prepared chain is indivisible: an incomplete set draws built-ins.
        LFS_ASSERT_MSG(prepared.device_generation == renderer_.deviceGeneration() &&
                           prepared.inputs.quant_pool == buffers_.quant_pool && prepared.inputs.shN_q16 == buffers_.shN_q16 &&
                           prepared.inputs.shN_f16 == buffers_.shN_f16,
                       "Prepared shader inputs changed before dispatch");
        const auto custom = renderer_.setCustomEffect(request.custom_effect.has_value(), prepared.hosts);
        if (!custom.active)
            renderer_.setRevealEffect(request.reveal.has_value());
        // Capture forces the non-batched per-pixel rasterizer (full pixel_depth
        // coverage); the batched compose only writes a subset of pixels.
        renderer_.setDepthCapture(depth_capture_mode_ || request.normal_view);
        // Median vs. expected (alpha-weighted, hole-free) depth is a per-render
        // uniform the selected rasterizer reads — no backend-specific pipeline. The
        // far plane doubles as the expected-mode flag and bounds out junk far splats.
        // Surface normals need smooth alpha-weighted depth, rather than median
        // depth plateaus at individual splat centers.
        uniforms.expected_far = (depth_capture_expected_ || request.normal_view)
                                    ? lfs::rendering::effectiveFarPlane(request.frame_view.far_plane)
                                    : 0.0f;
        // Projection/compaction storage is exact for the active render domain;
        // tile-instance scratch is independently fixed at K and reused per wave.
        const std::size_t visible_capacity = active_splat_count;

        if (uniforms.lod_enabled != 0u) {
            static std::uint32_t lod_dispatch_log_counter = 0;
            const std::uint32_t log_counter = ++lod_dispatch_log_counter;
            const bool partial_lod_pages =
                lod_indices_present && lod_page_cache_.configured() && !lod_page_cache_.fullyResident();
            const bool log_this_frame =
                (uniforms.lod_count == 0u) ||
                ((log_counter % 120u) == 0u) ||
                (partial_lod_pages && (log_counter <= 10u || (log_counter % 30u) == 0u));
            if (log_this_frame) {
                const std::uint32_t lod_count = uniforms.lod_count;
                const std::uint32_t uniform_num_splats = uniforms.num_splats;
                const std::uint32_t lod_mode = uniforms.lod_enabled;
                const auto& page_snapshot = lod_page_cache_.snapshot();
                LOG_INFO(
                    "LOD dispatch: uniform_lod_count={} uniform_num_splats={} model_num_splats={} has_lod_indices={} has_lod_levels={} has_lod_weights={} lod_mode={} lod_pages={}/{} lod_page_generation={}",
                    lod_count,
                    uniform_num_splats,
                    buffers_.num_splats,
                    buffers_.has_lod_indices ? 1 : 0,
                    buffers_.has_lod_levels ? 1 : 0,
                    buffers_.has_lod_weights ? 1 : 0,
                    lod_mode,
                    page_snapshot.resident_chunks,
                    page_snapshot.physical_pages,
                    page_snapshot.generation);
            }
        }

        // Logical tile count for sort-bit width (dispatch/indexing). Pixel/tile
        // scratch capacity is bucketed inside estimate/bind, not here.
        const std::size_t num_tiles =
            static_cast<std::size_t>(uniforms.grid_width) *
            static_cast<std::size_t>(uniforms.grid_height);
        const std::size_t wave_capacity = depthWaveCapacity(
            active_splat_count, num_tiles, renderer_.supportsConditionalRendering());
        const std::size_t sort_region_elems = std::max(active_splat_count, wave_capacity);
        // Logical image extents for shared-scratch estimate/bind (bucketed inside).
        const std::size_t image_width = static_cast<std::size_t>(uniforms.image_width);
        const std::size_t image_height = static_cast<std::size_t>(uniforms.image_height);
        bool shared_scratch_bound = false;
        std::uint64_t shared_scratch_attempt_id = 0;
        const auto shared_scratch_context = [&]() {
            return std::format(
                "attempt_id={}, required={}MiB, capacity={}MiB, generation={}, wave_capacity={}, sort_region_elems={}, last_indices={}, splats={}, viewport={}x{}, grid={}x{}, ring={}, next_render_value={}",
                shared_scratch_attempt_id,
                estimateSharedScratchBytes(active_splat_count, visible_capacity, higs_active,
                                           wave_capacity, image_width, image_height) >>
                    20,
                shared_scratch_.bytes.load(std::memory_order_acquire) >> 20,
                shared_scratch_.generation.load(std::memory_order_acquire),
                wave_capacity,
                sort_region_elems,
                buffers_.num_indices,
                active_splat_count,
                static_cast<std::uint32_t>(uniforms.image_width),
                static_cast<std::uint32_t>(uniforms.image_height),
                static_cast<std::uint32_t>(uniforms.grid_width),
                static_cast<std::uint32_t>(uniforms.grid_height),
                ring_slot,
                completion_value);
        };

        const bool use_group_guard =
            synchronize_input_upload && shared_scratch_group_ && shared_scratch_group_->depth > 0;
        auto& active_shared_guard =
            use_group_guard ? shared_scratch_group_->guard : shared_arena_guard;
        const std::size_t required_shared_scratch =
            synchronize_input_upload
                ? estimateSharedScratchBytes(active_splat_count, visible_capacity, higs_active,
                                             wave_capacity, image_width, image_height)
                : 0u;
        if (synchronize_input_upload) {
            last_viewer_scratch_bytes_ = required_shared_scratch;
        }
        const bool group_holds_shared_guard =
            use_group_guard && shared_scratch_group_->guard.has_value();
        const bool use_shared_scratch =
            synchronize_input_upload &&
            (group_holds_shared_guard || !preferPrivateScratchDuringTraining(required_shared_scratch));
        if (use_shared_scratch) {
            // A busy training arena makes this frame fall back to the cached viewport.
            // Do not resize output images until this render is guaranteed to proceed.
            releasePrivateScratchBuffers();
            if (!use_group_guard) {
                pending_group_scratch_bytes_ = 0;
            }
            shared_scratch_attempt_id = ++shared_scratch_attempt_serial_;
            // Refresh an owned lease at the actual admission point. Frame
            // preparation can be variable, while the trainer pause remains
            // bounded if this retry is abandoned before reaching here.
            renewArenaHandoff();

            // Never attempt external backing growth while a split group already
            // holds the arena frame (growth waits for active_frames_ == 0 and
            // would self-stall). Remember the larger requirement and grow before
            // acquiring the grouped guard on the next attempt.
            if (use_group_guard && active_shared_guard) {
                if (!shared_scratch_.block || shared_scratch_.bytes < required_shared_scratch) {
                    pending_group_scratch_bytes_ =
                        std::max(pending_group_scratch_bytes_, required_shared_scratch);
                    return std::unexpected(std::format(
                        "{}; reason=VkSplat shared scratch training rasterizer arena is busy (deferred split growth to {}MiB)",
                        shared_scratch_context(),
                        (pending_group_scratch_bytes_ + (1u << 20) - 1u) >> 20));
                }
            } else {
                const std::size_t ensure_bytes =
                    use_group_guard
                        ? std::max(required_shared_scratch, pending_group_scratch_bytes_)
                        : required_shared_scratch;
                if (auto ok = ensureSharedScratchArena(context, ensure_bytes); !ok) {
                    return std::unexpected(std::format("{}; reason={}",
                                                       shared_scratch_context(),
                                                       ok.error()));
                }
                if (shared_scratch_.bytes >= pending_group_scratch_bytes_) {
                    pending_group_scratch_bytes_ = 0;
                }
            }

            // Group teardown exclusively owns releasing a grouped guard so an
            // activation error on a later split panel can never drop the arena
            // guard before awaitVulkanRelease() covers an already-submitted panel.
            const auto release_guard_on_activation_error = [&]() noexcept {
                if (!use_group_guard) {
                    active_shared_guard.reset();
                }
            };
            try {
                if (!active_shared_guard) {
                    active_shared_guard.emplace(&arena_handoff_token_, camera_navigating_);
                    if (use_group_guard) {
                        shared_scratch_group_->arena_generation = active_shared_guard->arenaGeneration();
                        shared_scratch_group_->turn_id = ++shared_scratch_turn_serial_;
                    }
                }
                // Pause can detach after ensureSharedScratchArena checked
                // installation but before this frame acquired ownership.
                // Never bind the retained block against an unrelated arena.
                if (!lfs::core::GlobalArenaManager::instance().get_arena().using_external_backing(
                        shared_scratch_.block->device_ptr)) {
                    shared_scratch_.installed_in_training_arena = false;
                    release_guard_on_activation_error();
                    return std::unexpected("VkSplat shared scratch training rasterizer arena is busy");
                }
                // Now that the render owns the arena frame (training is
                // excluded), it is safe to re-import the block if training grew
                // or shrank it since the last frame — the handle/size are stable.
                if (auto rok = reimportSharedScratchIfGrown(context); !rok) {
                    release_guard_on_activation_error();
                    return std::unexpected(rok.error());
                }
                const std::size_t committed_shared_scratch =
                    shared_scratch_.bytes.load(std::memory_order_acquire);
                if (committed_shared_scratch < required_shared_scratch) {
                    if (use_group_guard) {
                        pending_group_scratch_bytes_ =
                            std::max(pending_group_scratch_bytes_, required_shared_scratch);
                    }
                    release_guard_on_activation_error();
                    return std::unexpected(std::format(
                        "{}; reason=VkSplat shared scratch training rasterizer arena is busy (shrunk to {}MiB below required {}MiB)",
                        shared_scratch_context(),
                        committed_shared_scratch >> 20,
                        (required_shared_scratch + (1u << 20) - 1u) >> 20));
                }
                if (!bindSharedScratchBuffers(active_splat_count, visible_capacity, higs_active,
                                              wave_capacity, image_width, image_height)) {
                    release_guard_on_activation_error();
                    return std::unexpected(std::format(
                        "{}; reason=VkSplat shared scratch training rasterizer arena is busy (binding exceeded committed capacity)",
                        shared_scratch_context()));
                }
                shared_scratch_bound = true;
                // Order a second split-view panel strictly after the first
                // panel's compute work on the same shared scratch block.
                if (use_group_guard && shared_scratch_group_->last_submitted_value != 0 &&
                    vulkan_render_complete_timeline_ != VK_NULL_HANDLE) {
                    renderer_.addTimelineWait(vulkan_render_complete_timeline_,
                                              shared_scratch_group_->last_submitted_value,
                                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                }
                LOG_PERF("vksplat.memory.shared_scratch required={}MiB capacity={}MiB wave_capacity={} sort_region_elems={} splats={}",
                         required_shared_scratch >> 20,
                         shared_scratch_.bytes.load(std::memory_order_acquire) >> 20,
                         wave_capacity,
                         sort_region_elems,
                         active_splat_count);
            } catch (const std::exception& e) {
                if (context_)
                    context_->noteFailure(e);
                release_guard_on_activation_error();
                detachSharedScratchBuffers();
                return std::unexpected(std::format(
                    "VkSplat shared scratch activation failed: {}; reason={}",
                    shared_scratch_context(),
                    e.what()));
            }
        }

        auto shared_scratch_cleanup = ScopeExit([&]() {
            if (shared_scratch_bound) {
                detachSharedScratchBuffers();
            }
        });

        std::vector<float> custom_tail;
        if (custom.active) {
            auto tail = vksplat_overlay::buildCustomEffectTail(request, uniforms);
            if (!tail) {
                return std::unexpected(legacyErrorString(tail.error()));
            }
            custom_tail = std::move(*tail);
        }
        auto overlay_bindings = [&] {
            LOG_TIMER("vksplat.render.uploadOverlayBindings");
            return uploadOverlayBindings(
                context, request, static_cast<std::size_t>(splat_data.size()), ring_slot, output_slot, custom_tail);
        }();
        if (!overlay_bindings) {
            return std::unexpected(overlay_bindings.error());
        }
        {
            LOG_TIMER("vksplat.render.ensureOutputImages");
            if (auto ok = ensureOutputImages(context, size, output_slot, ring_slot); !ok) {
                return std::unexpected(legacyErrorString(ok.error()));
            }
        }

        lfs::Status compose_status;
        std::size_t armed_depth_waves = 0;
        int depth_wave_sort_bits = 0;
        const auto stochastic_frame = prepareStochasticFrame(
            uniforms, splat_data, output_slot, force_input_upload || synchronize_input_upload,
            custom.active ? StochasticEffect{renderer_.programSetSerial(), request.custom_effect} : StochasticEffect{});
        auto projection_cache = stochastic_projection_cache_;
        stochastic_projection_cache_ = {};
        const bool reuse_stochastic_projection = !shared_scratch_bound &&
                                                 canReuseStochasticProjection(stochastic_frame, output_slot, projection_cache);
        if (reuse_stochastic_projection && instance_stats)
            updateStochasticProjectionStats(projection_cache, *instance_stats);
        const bool reuse_stochastic_tiles = reuse_stochastic_projection && projection_cache.tiles.has_value();
        LOG_PERF("vksplat.stochastic.projection_reuse={} samples={} wave_count={}",
                 reuse_stochastic_projection, stochastic_frame.samples, projection_cache.wave_count);
        // Attach any outstanding LOD publication waits right before entering
        // the command batch; synchronize our watermark against the pipeline's
        // actually submitted wait values on every exit (including mid-batch
        // growth splits that submit before a later recording failure).
        const VkSemaphore buffer_retire_timeline = renderer_.bufferRetireTimeline();
        const std::uint64_t retire_signal_before_batch =
            renderer_.lastSubmittedTimelineSignalValue(buffer_retire_timeline);
        const std::uint64_t attached_lod_engine_wait =
            (lod_engine_timeline_.vk_semaphore.semaphore != VK_NULL_HANDLE &&
             pending_lod_engine_wait_value_ > submitted_lod_engine_wait_value_)
                ? pending_lod_engine_wait_value_
                : 0u;
        std::array<std::uint64_t, kInputRingSize> attached_lod_resident_waits{};
        for (std::size_t i = 0; i < kInputRingSize; ++i) {
            if (upload_timelines_[i].vk_semaphore.semaphore != VK_NULL_HANDLE &&
                pending_lod_resident_wait_values_[i] > submitted_lod_resident_wait_values_[i]) {
                attached_lod_resident_waits[i] = pending_lod_resident_wait_values_[i];
            }
        }
        const auto sync_submitted_lod_waits = [&]() noexcept {
            if (lod_engine_timeline_.vk_semaphore.semaphore != VK_NULL_HANDLE) {
                submitted_lod_engine_wait_value_ = std::max(
                    submitted_lod_engine_wait_value_,
                    renderer_.lastSubmittedTimelineWaitValue(lod_engine_timeline_.vk_semaphore.semaphore));
            }
            for (std::size_t i = 0; i < kInputRingSize; ++i) {
                if (upload_timelines_[i].vk_semaphore.semaphore != VK_NULL_HANDLE) {
                    submitted_lod_resident_wait_values_[i] = std::max(
                        submitted_lod_resident_wait_values_[i],
                        renderer_.lastSubmittedTimelineWaitValue(upload_timelines_[i].vk_semaphore.semaphore));
                }
            }
        };
        const auto retire_orphaned_growth_split_work = [&]() noexcept {
            const std::uint64_t retire_after =
                renderer_.lastSubmittedTimelineSignalValue(buffer_retire_timeline);
            if (retire_after <= retire_signal_before_batch) {
                return;
            }
            // Mid-batch buffer growth submitted an earlier half of this frame
            // on buffer_retire_timeline_ before recording aborted without
            // submitting render_complete_timeline_. Drain pending batches so
            // shared scratch cannot be handed back to CUDA while that GPU work
            // is still reading it. If draining fails (timeout/quarantine),
            // detach and retain the shared scratch block so CUDA allocates a
            // fresh private arena and never overwrites live Vulkan DMA pages.
            const auto abandon_shared_scratch = [&]() noexcept {
                if (!active_shared_guard || !shared_scratch_.block) {
                    return;
                }
                if (shared_scratch_bound) {
                    detachSharedScratchBuffers();
                    shared_scratch_bound = false;
                }
                active_shared_guard->abandonExternalBacking(shared_scratch_.block->device_ptr);
                shared_scratch_.installed_in_training_arena = false;
                if (use_group_guard) {
                    shared_scratch_group_->backing_abandoned = true;
                }
                std::lock_guard<std::mutex> scratch_lock(shared_scratch_.mutex);
                try {
                    quarantined_scratch_buffers_.emplace_back(
                        std::move(shared_scratch_.block),
                        shared_scratch_.imported_buffer);
                } catch (...) {
                    LOG_ERROR("VkSplat failed to record quarantined scratch block; leaving block detached");
                }
                shared_scratch_.block.reset();
                shared_scratch_.imported_buffer = {};
                shared_scratch_.bytes.store(0, std::memory_order_release);
                shared_scratch_.generation.fetch_add(1, std::memory_order_acq_rel);
            };
            try {
                renderer_.waitForPendingBatch();
            } catch (const std::exception& wait_err) {
                if (context_)
                    context_->noteFailure(wait_err);
                LOG_ERROR("VkSplat failed to retire orphaned mid-batch split work (detaching shared scratch): {}",
                          wait_err.what());
                abandon_shared_scratch();
            } catch (...) {
                LOG_ERROR("VkSplat failed to retire orphaned mid-batch split work with an unknown error (detaching shared scratch)");
                abandon_shared_scratch();
            }
        };
        const auto record_submitted_batch_timings = [&](const std::uint64_t submitted_render_val) noexcept {
            const std::uint64_t retire_after =
                renderer_.lastSubmittedTimelineSignalValue(buffer_retire_timeline);
            if (use_group_guard) {
                for (std::uint64_t r = retire_signal_before_batch + 1u; r <= retire_after; ++r) {
                    shared_scratch_group_->recordTimingSubmission(buffer_retire_timeline, r);
                }
                shared_scratch_group_->recordSubmission(render_complete_timeline_, submitted_render_val);
            } else if (active_shared_guard) {
                const std::uint64_t turn_id = ++shared_scratch_turn_serial_;
                const std::uint64_t arena_gen = active_shared_guard->arenaGeneration();
                for (std::uint64_t r = retire_signal_before_batch + 1u; r <= retire_after; ++r) {
                    recordSharedScratchTiming(buffer_retire_timeline, r, arena_gen, turn_id,
                                              /*is_turn_final=*/false);
                }
                recordSharedScratchTiming(render_complete_timeline_, submitted_render_val, arena_gen, turn_id,
                                          /*is_turn_final=*/true);
            }
        };
        try {
            if (uniforms.stochastic_mode == 2u)
                renderer_.prepareStochasticNoise();
            if (attached_lod_engine_wait != 0) {
                renderer_.addTimelineWait(lod_engine_timeline_.vk_semaphore.semaphore,
                                          attached_lod_engine_wait,
                                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            }
            for (std::size_t i = 0; i < kInputRingSize; ++i) {
                if (attached_lod_resident_waits[i] != 0) {
                    renderer_.addTimelineWait(upload_timelines_[i].vk_semaphore.semaphore,
                                              attached_lod_resident_waits[i],
                                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                }
            }
            // Timer/guard ordering trick: the LOG_TIMER for batch_total is
            // declared FIRST so it destructs LAST. The DeviceGuard `batch`
            // destructs first at try-block exit, triggering endCommandBatch().
            // When rendering a live training model, keep the caller's shared
            // render lock held until Vulkan has finished reading the zero-copy
            // tensors. Otherwise CUDA training can mutate scales/opacities for
            // the next iteration while this frame is still in flight.
            LOG_TIMER("vksplat.render.batch_total");
            // No CPU fence spin: live-model lifetime is covered by the storage
            // retire-list + the trainer's release-fence wait, and the LOD page
            // buffer self-hazard waits GPU-side on the imported timeline.
            auto batch = DeviceGuard(&renderer_,
                                     /*use_fence=*/false,
                                     render_complete_timeline_,
                                     completion_value,
                                     vulkan_render_complete_timeline_,
                                     completion_value);
            command_batch_entered = true;
            {
                LOG_TIMER("vksplat.render.record");
                PerfTimer::Timer<PerfTimer::ViewportFrame> gpu_frame_timer(&renderer_);
                if (!reuse_stochastic_projection) {
                    {
                        LOG_TIMER("vksplat.render.record.executeProjectionForward");
                        if (buffers_.has_lod_indices && lod_indices_upload_pending_ && !buffers_.lod_indices.empty()) {
                            recordUpdateBufferChunks(renderer_.activeCommandBuffer(),
                                                     buffers_.lod_indices.deviceBuffer,
                                                     buffers_.lod_indices.data(),
                                                     buffers_.lod_indices.size() * sizeof(std::uint32_t));
                        }
                        if (buffers_.has_lod_logical_indices &&
                            lod_logical_indices_upload_pending_ &&
                            !buffers_.lod_logical_indices.empty()) {
                            recordUpdateBufferChunks(renderer_.activeCommandBuffer(),
                                                     buffers_.lod_logical_indices.deviceBuffer,
                                                     buffers_.lod_logical_indices.data(),
                                                     buffers_.lod_logical_indices.size() * sizeof(std::uint32_t));
                        }
                        if (buffers_.has_lod_levels && lod_levels_upload_pending_ && !buffers_.lod_levels.empty()) {
                            recordUpdateBufferChunks(renderer_.activeCommandBuffer(),
                                                     buffers_.lod_levels.deviceBuffer,
                                                     buffers_.lod_levels.data(),
                                                     buffers_.lod_levels.size() * sizeof(std::uint32_t));
                        }
                        if (buffers_.has_lod_weights && lod_weights_upload_pending_ && !buffers_.lod_weights.empty()) {
                            recordUpdateBufferChunks(renderer_.activeCommandBuffer(),
                                                     buffers_.lod_weights.deviceBuffer,
                                                     buffers_.lod_weights.data(),
                                                     buffers_.lod_weights.size() * sizeof(float));
                        }
                        if (gpu_lod_select_dispatch_active) {
                            LOG_TIMER("vksplat.render.record.executeSelectLodThreshold");
                            auto gpu_lod_traversal = request.lod_gpu_traversal;
                            gpu_lod_traversal.pixel_scale_limit *= gpu_lod_pixel_scale_feedback_;
                            const VulkanGSLodSelectUniforms lod_select_uniforms =
                                makeGpuLodSelectUniforms(gpu_lod_traversal,
                                                         gpu_lod_select_capacity,
                                                         gpu_lod_tree_.physical_node_capacity,
                                                         gpu_lod_tree_.logical_chunks,
                                                         static_cast<std::uint32_t>(lod_page_cache_.frameIndex()),
                                                         partial_lod_page_inputs ? lod_fade_frames_ : 0u);
                            renderer_.executeSelectLodThreshold(
                                lod_select_uniforms,
                                buffers_,
                                gpu_lod_tree_.node_bounds.deviceBuffer,
                                gpu_lod_tree_.node_links.deviceBuffer,
                                gpu_lod_tree_.chunk_to_page.deviceBuffer,
                                gpu_lod_tree_.page_age.deviceBuffer,
                                buffers_.page_frames.deviceBuffer.buffer != VK_NULL_HANDLE
                                    ? buffers_.page_frames.deviceBuffer
                                    : gpu_lod_tree_.page_frames.deviceBuffer,
                                gpu_lod_tree_.page_to_chunk.deviceBuffer);
                            static std::uint32_t gpu_lod_select_log_counter = 0;
                            const std::uint32_t gpu_lod_log_counter = ++gpu_lod_select_log_counter;
                            if (gpu_lod_log_counter <= 5u || (gpu_lod_log_counter % 120u) == 0u) {
                                LOG_INFO(
                                    "LOD GPU selector: nodes={} capacity={} cpu_lod_count={} pixel_limit={:.3e}",
                                    lod_select_uniforms.node_count,
                                    lod_select_uniforms.output_capacity,
                                    request.lod_count,
                                    lod_select_uniforms.pixel_scale_limit);
                            }
                        }
                        if (!gpu_lod_render_active && gpu_lod_index_map_active) {
                            LOG_TIMER("vksplat.render.record.executeMapLodIndices");
                            renderer_.executeMapLodIndices(
                                uniforms.lod_count,
                                static_cast<std::uint32_t>(lfs::core::SplatLodTree::kChunkSplats),
                                lfs::core::SplatLodTree::kInvalidPage,
                                buffers_,
                                gpu_lod_tree_.chunk_to_page.deviceBuffer);
                        }
                        const _VulkanBuffer lod_indices_buffer =
                            buffers_.has_lod_indices
                                ? (gpu_lod_render_active
                                       ? buffers_.lod_gpu_indices.deviceBuffer
                                       : buffers_.lod_indices.deviceBuffer)
                                : _VulkanBuffer();
                        const _VulkanBuffer lod_logical_indices_buffer =
                            buffers_.has_lod_logical_indices
                                ? (gpu_lod_render_active
                                       ? buffers_.lod_gpu_logical_indices.deviceBuffer
                                       : buffers_.lod_logical_indices.deviceBuffer)
                                : _VulkanBuffer();
                        const _VulkanBuffer lod_levels_buffer =
                            buffers_.has_lod_levels
                                ? (gpu_lod_render_active
                                       ? buffers_.lod_gpu_levels.deviceBuffer
                                       : buffers_.lod_levels.deviceBuffer)
                                : _VulkanBuffer();
                        const _VulkanBuffer lod_weights_buffer =
                            buffers_.has_lod_weights
                                ? (gpu_lod_render_active
                                       ? buffers_.lod_gpu_weights.deviceBuffer
                                       : buffers_.lod_weights.deviceBuffer)
                                : _VulkanBuffer();
                        const _VulkanBuffer lod_counts_buffer =
                            gpu_lod_render_active
                                ? buffers_.lod_gpu_counts.deviceBuffer
                                : _VulkanBuffer();
                        if (higs_active) {
                            renderer_.executeCullSplats(uniforms,
                                                        buffers_,
                                                        overlay_bindings->transform_indices,
                                                        overlay_bindings->node_mask,
                                                        overlay_bindings->overlay_params,
                                                        overlay_bindings->model_transforms,
                                                        lod_indices_buffer,
                                                        lod_logical_indices_buffer,
                                                        lod_counts_buffer);
                            renderer_.executeProjectionForwardSurvivors(uniforms,
                                                                        buffers_,
                                                                        overlay_bindings->transform_indices,
                                                                        overlay_bindings->node_mask,
                                                                        overlay_bindings->overlay_params,
                                                                        overlay_bindings->model_transforms,
                                                                        visible_capacity,
                                                                        lod_indices_buffer,
                                                                        lod_logical_indices_buffer,
                                                                        lod_levels_buffer,
                                                                        lod_weights_buffer,
                                                                        lod_counts_buffer);
                        } else {
                            renderer_.executeProjectionForward(uniforms,
                                                               buffers_,
                                                               overlay_bindings->transform_indices,
                                                               overlay_bindings->node_mask,
                                                               overlay_bindings->overlay_params,
                                                               overlay_bindings->model_transforms,
                                                               0,
                                                               request.gut,
                                                               lod_indices_buffer,
                                                               lod_logical_indices_buffer,
                                                               lod_levels_buffer,
                                                               lod_weights_buffer,
                                                               lod_counts_buffer);
                        }
                    }
                    // Two-stage sort (Splatshop, matches gsplat_fwd reference):
                    //   1. Depth-sort N primitives by radial distance (full 32-bit key).
                    //   2. Reorder tiles_touched into depth-rank order so the cumsum
                    //      offsets match a depth-ordered emission walk.
                    //   3. Stable-sort tile instances by tile id only (no depth bits
                    //      packed in), which preserves depth order within each tile.
                    // The HiGS chain runs the same stages bounded by the GPU-resident
                    // visible count: the survivor projection already appended the
                    // depth-sort input at compact slots.
                    uniforms.sort_capacity = static_cast<std::uint32_t>(wave_capacity);
                    if (higs_active) {
                        {
                            LOG_TIMER("vksplat.render.record.executeSortPrimitivesByDepth");
                            renderer_.executeSortPrimitivesByDepthVisible(uniforms, buffers_, visible_capacity,
                                                                          request.deterministic_export || request.overlay.markers.show_object_outline);
                        }
                        {
                            LOG_TIMER("vksplat.render.record.executeMacroCoverage");
                            renderer_.executeMacroCoverage(uniforms, buffers_, visible_capacity);
                        }
                        {
                            LOG_TIMER("vksplat.render.record.executeCalculateIndexBufferOffset");
                            renderer_.executeCalculateIndexBufferOffsetVisible(
                                uniforms, buffers_, visible_capacity);
                        }
                    } else {
                        {
                            LOG_TIMER("vksplat.render.record.executeSortPrimitivesByDepth");
                            renderer_.executeSortPrimitivesByDepth(uniforms, buffers_, !stochastic_active);
                            stochastic_sort_indices_owned_ |= stochastic_active;
                        }
                        {
                            LOG_TIMER("vksplat.render.record.executeApplyDepthOrdering");
                            renderer_.executeApplyDepthOrdering(uniforms, buffers_);
                        }
                        {
                            LOG_TIMER("vksplat.render.record.executeCalculateIndexBufferOffset");
                            renderer_.executeCalculateIndexBufferOffset(uniforms, buffers_);
                        }
                    }
                }
                uniforms.sort_capacity = static_cast<std::uint32_t>(wave_capacity);
                // Stage-2 sort bits cover the tile-id sentinel as well as all
                // real ids. The same id count bounds one rank's emission.
                std::size_t id_count = num_tiles;
                if (higs_active) {
                    const std::size_t mgw =
                        (static_cast<std::size_t>(uniforms.grid_width) +
                         HIGS_MACRO_T16_W - 1u) /
                        HIGS_MACRO_T16_W;
                    const std::size_t mgh =
                        (static_cast<std::size_t>(uniforms.grid_height) +
                         HIGS_MACRO_T16_H - 1u) /
                        HIGS_MACRO_T16_H;
                    id_count = mgw * mgh;
                }
                for (std::size_t value = id_count; value != 0; value >>= 1u)
                    ++depth_wave_sort_bits;
                if (depth_wave_sort_bits == 0)
                    depth_wave_sort_bits = 1;

                const bool export_wave_batch = output_slot == OutputSlot::Preview || request.deterministic_export;
                if (export_wave_batch) {
                    const auto gate = renderer_.synchronizeTileInstanceGate(buffers_);
                    if (gate.count_overflow) {
                        throw std::runtime_error(
                            "export tile-instance prefix sum overflowed signed 32-bit capacity");
                    }
                    buffers_.num_indices = gate.raw_count;
                    if (id_count > wave_capacity / 2u) {
                        throw std::runtime_error(std::format(
                            "export requires subdivision: K={} is less than twice max_rank_emission={} (chain={})",
                            wave_capacity,
                            id_count,
                            higs_active ? "macro" : "legacy"));
                    }
                    armed_depth_waves = indirect::depthWaveRecordUpperBound(
                        gate.raw_count,
                        id_count,
                        wave_capacity);
                    if (armed_depth_waves == 0) {
                        throw std::runtime_error(
                            "export could not derive a non-zero depth-wave record bound");
                    }
                    LOG_PERF("vksplat.render.export_gate raw_instances={} wave_records={} K={} max_rank_emission={}",
                             gate.raw_count,
                             armed_depth_waves,
                             wave_capacity,
                             id_count);
                } else {
                    armed_depth_waves = reuse_stochastic_projection && projection_cache.wave_count != 0u
                                            ? projection_cache.wave_count
                                            : (renderer_.supportsConditionalRendering()
                                                   ? HIGS_DEPTH_MAX_WAVES
                                                   : HIGS_DEPTH_MAX_WAVES_FALLBACK);
                }

                if (!reuse_stochastic_tiles)
                    renderer_.executeWavePartition(
                        uniforms, buffers_, armed_depth_waves, higs_active);
                const auto& marker = request.overlay.markers;
                const auto bounded = [](const float value, const float low, const float high, const float fallback) {
                    return std::isfinite(value) ? std::clamp(value, low, high) : fallback;
                };
                const VulkanGSOutlineStyle outline_style{
                    bounded(marker.outline_color.r, 0.0f, 1.0f, 0.0f),
                    bounded(marker.outline_color.g, 0.0f, 1.0f, 0.604f),
                    bounded(marker.outline_color.b, 0.0f, 1.0f, 0.733f),
                    bounded(marker.outline_opacity, 0.0f, 1.0f, 1.0f),
                    bounded(marker.outline_width, 1.0f, 12.0f, 2.0f),
                    bounded(marker.outline_threshold, 0.05f, 0.95f, 0.5f),
                    marker.outline_holes ? 1u : 0u,
                };
                const bool single_node_outline = request.overlay.markers.show_object_outline &&
                                                 !overlay_bindings->raster_overlays_active &&
                                                 request.overlay.emphasis.emphasized_node_mask.size() == 1u &&
                                                 request.overlay.emphasis.emphasized_node_mask[0] &&
                                                 request.scene.node_visibility_mask.size() <= 1u &&
                                                 !request.filters.crop_region && !request.filters.ellipsoid_region &&
                                                 request.filters.crop_regions.empty() && request.filters.ellipsoid_regions.empty() &&
                                                 request.filters.crop_polygon_regions.empty() &&
                                                 !request.filters.view_volume;
                if (higs_active) {
                    renderer_.executeMacroDepthWaves(
                        uniforms,
                        buffers_,
                        armed_depth_waves,
                        depth_wave_sort_bits,
                        overlay_bindings->selection_mask,
                        overlay_bindings->preview_mask,
                        overlay_bindings->selection_colors,
                        overlay_bindings->overlay_params,
                        overlay_bindings->raster_overlays_active,
                        /*predicate_waves=*/!export_wave_batch,
                        request.exact_depth_sample_mask,
                        request.overlay.markers.show_object_outline ? &overlay_bindings->transform_indices : nullptr,
                        single_node_outline, outline_style);
                } else {
                    renderer_.executeLegacyDepthWaves(
                        uniforms,
                        buffers_,
                        armed_depth_waves,
                        depth_wave_sort_bits,
                        overlay_bindings->selection_mask,
                        overlay_bindings->preview_mask,
                        overlay_bindings->selection_colors,
                        buffers_.overlay_flags.deviceBuffer,
                        overlay_bindings->overlay_params,
                        overlay_bindings->transform_indices,
                        overlay_bindings->model_transforms,
                        request.gut,
                        overlay_bindings->raster_overlays_active,
                        /*predicate_waves=*/!export_wave_batch,
                        request.overlay.markers.show_object_outline,
                        single_node_outline, outline_style,
                        reuse_stochastic_tiles ? projection_cache.tiles : std::nullopt);
                }
                LOG_TIMER("vksplat.render.record.composePixelState");
                // Record compose into the rasterizer's batch so the entire frame
                // submits and waits exactly once instead of fence-blocking twice.
                const auto* stochastic_color = resolveStochasticFrame(
                    uniforms, stochastic_frame, output_slot, request.frame_view.background_color);
                compose_status = composePixelState(
                    context,
                    renderer_.activeCommandBuffer(),
                    uniforms,
                    request.frame_view.background_color,
                    output_slot,
                    ring_slot,
                    request.transparent_background,
                    request.depth_view,
                    request.depth_view_min,
                    request.depth_view_max,
                    request.depth_visualization_mode, request.normal_view,
                    stochastic_color);
            }
            // record/composePixelState timer scope ends here.
            // On try-block exit, `batch` submits and publishes its timeline signal before the
            // outer batch_total timer logs.
        } catch (const std::exception& e) {
            if (context_)
                context_->noteFailure(e);
            sync_submitted_lod_waits();
            // Recording failures cancel without reserving a value. A rare
            // post-submit bookkeeping failure is distinguished by the pipeline's
            // host-side submission record, so neither path waits on the GPU.
            if (renderer_.wasTimelineSignalSubmitted(render_complete_timeline_, completion_value)) {
                last_submitted_render_value_ = completion_value;
                if (active_shared_guard) {
                    if (use_group_guard) {
                        record_submitted_batch_timings(completion_value);
                    } else {
                        active_shared_guard->awaitVulkanRelease(render_complete_cuda_.handle(), completion_value, render_stream_);
                    }
                }
                if (live_submit_callback_) {
                    live_submit_callback_(completion_value);
                }
                if (active_shared_guard && !use_group_guard) {
                    record_submitted_batch_timings(completion_value);
                }
            } else {
                retire_orphaned_growth_split_work();
            }
            return std::unexpected(std::format("VkSplat forward pass failed: {}", e.what()));
        }
        sync_submitted_lod_waits();
        if (!renderer_.wasTimelineSignalSubmitted(render_complete_timeline_, completion_value)) {
            retire_orphaned_growth_split_work();
            return std::unexpected(std::format(
                "VkSplat forward pass completed recording without submitting its timeline signal "
                "(timeline={:#x}, candidate_value={}, last_submitted_value={})",
                vkHandleValue(render_complete_timeline_),
                completion_value,
                last_submitted_render_value_.load(std::memory_order_acquire)));
        }
        // The batch (and its timeline signal) is submitted; hand the release to
        // the arena and the trainer before optional timing bookkeeping or guard
        // teardown lets training reuse the scratch this batch still reads.
        last_submitted_render_value_.store(completion_value, std::memory_order_release);
        last_render_used_macro_chain_ = higs_active;
        last_render_used_shared_scratch_ = shared_scratch_bound;
        resident_depth_wave_armed_ = armed_depth_waves;
        resident_depth_wave_capacity_ = wave_capacity;
        resident_sort_bits_ = depth_wave_sort_bits;
        resident_projection_custom_ = custom.active;
        if (active_shared_guard) {
            if (use_group_guard) {
                record_submitted_batch_timings(completion_value);
            } else {
                active_shared_guard->awaitVulkanRelease(render_complete_cuda_.handle(), completion_value, render_stream_);
            }
        }
        if (live_submit_callback_) {
            live_submit_callback_(completion_value);
        }
        if (active_shared_guard && !use_group_guard) {
            record_submitted_batch_timings(completion_value);
        }
        logVramBreakdownIfChanged("render");
        if (!compose_status) {
            return std::unexpected(legacyErrorString(compose_status.error()));
        }

        commitStochasticFrame(stochastic_frame, output_slot);
        if (stochastic_frame.enabled && !synchronize_input_upload && !shared_scratch_bound) {
            if (!reuse_stochastic_projection) {
                projection_cache = {.frame = stochastic_frame,
                                    .slot = output_slot,
                                    .first_submission = completion_value};
            }
            projection_cache.last_submission = completion_value;
            // Multiple waves overwrite the same tile scratch. Only a complete
            // one-wave dispatch leaves all groups resident for the next sample.
            projection_cache.tiles = armed_depth_waves == 1u
                                         ? std::optional{VulkanGSRenderer::StochasticTileState{.is_unsorted_1 = buffers_.is_unsorted_1}}
                                         : std::nullopt;
            stochastic_projection_cache_ = projection_cache;
        }
        stochastic_committed = true;
        renderer_.tagDeferredVisibleCountReadback(render_complete_timeline_, completion_value);
        renderer_.tagDeferredLodSelectionReadback(render_complete_timeline_, completion_value);
        renderer_.tagDeferredInstanceCountReadback(render_complete_timeline_, completion_value);
        if (lod_page_inputs_active) {
            last_lod_page_borrow_value_ = completion_value;
        }
        if (higs_warmup_frame) {
            macro_chain_warmup_pending_ = false;
            releaseLegacyWarmupBuffers(completion_value);
        }
        ring_.publishCompletion(ring_slot, completion_value);
        if (context_ != nullptr && ring_slot < ring_graphics_consumer_serial_.size()) {
            ring_graphics_consumer_serial_[ring_slot] = context_->lastFrameSubmitSerial() + 1;
        }
        auto& output = ring_.slotAt(outputSlotIndex(output_slot), ring_slot);
        output.completion_value = completion_value;
        output.full_exact_depth = publishesFullExactDepth(request, depth_capture_mode_);
        output.pixel_geometry = {
            .storage_size = size,
            .full_raster_size = request.frame_view.cameraSize(),
            .storage_origin = request.frame_view.subregion_origin,
        };
        output.orthographic = request.frame_view.orthographic;
        const std::uint64_t lod_page_generation =
            lod_request_active && lod_page_cache_.configured()
                ? lod_page_cache_.snapshot().generation
                : 0u;
        if (lod_page_generation != gpu_lod_last_page_generation_) {
            gpu_lod_last_page_generation_ = lod_page_generation;
            gpu_lod_last_publish_frame_ = lod_page_cache_.frameIndex();
        }
        // Keep frames coming until fade-ins of freshly published pages finish,
        // not just until the decode queue drains.
        // Deferred wants count too: the dirty-driven loop must keep rendering
        // so priority decay can age out idle victims and admission can retry.
        // Otherwise the frame clock freezes with misses still wanted and the
        // region under the camera stays coarse until the next input event.
        // A long-frozen pool is the exception — nothing can progress until
        // the view changes, so sleeping is correct; input wakes the loop and
        // any admission resets the counter.
        const bool lod_fades_active =
            lod_fade_frames_ > 0 &&
            lod_page_cache_.frameIndex() < gpu_lod_last_publish_frame_ + lod_fade_frames_;
        const bool lod_streaming_active =
            lod_page_inputs_active &&
            (lod_page_cache_.hasOutstandingWork() ||
             (lod_page_cache_.deferredRequestCount() > 0 &&
              gpu_lod_frozen_frames_ < kLodAdmissionFrozenFrames) ||
             !lod_upload_engine_.idle() ||
             lod_fades_active);
        // The readback describes a previous submission. Keep rendering until
        // feedback for the current budget is available and its refinement ends.
        const bool lod_feedback_active =
            gpu_lod_select_dispatch_active &&
            (!lod_stats || lod_stats->rendered_capacity != gpu_lod_select_capacity ||
             lod_feedback_changed);
        return RenderResult{
            .image = output.image.image,
            .image_view = output.image.view,
            .image_layout = output.layout,
            .generation = output.generation,
            .depth_image = output.depth_image.image,
            .depth_image_view = output.depth_image.view,
            .depth_image_layout = output.depth_layout,
            .depth_generation = output.generation,
            .full_exact_depth = output.full_exact_depth,
            .size = size,
            .alloc_size = output.alloc_size,
            .flip_y = false,
            .completion_semaphore = render_complete_timeline_,
            .completion_value = completion_value,
            .lod_page_generation = lod_page_generation,
            .lod_streaming_active = lod_streaming_active || lod_feedback_active,
            .stochastic_accumulation_active = stochastic_active && !synchronize_input_upload &&
                                              stochastic_frame.samples + 1u < static_cast<std::uint32_t>(
                                                                                  std::clamp(request.stochastic_max_frames, 1, 1024)),
            .custom_active = custom.active,
            .custom_pending = request.custom_effect.has_value() && !custom.active,
        };
    }

    bool VksplatViewportRenderer::publishesFullExactDepth(
        const lfs::rendering::ViewportRenderRequest& request,
        const bool depth_capture_mode) {
        return (depth_capture_mode || request.depth_view || request.normal_view ||
                request.require_exact_depth) &&
               request.exact_depth_sample_mask.empty();
    }

    bool VksplatViewportRenderer::requiresTransformIndices(
        const lfs::rendering::GaussianSceneState& scene) {
        if (scene.model_transforms && scene.model_transforms->size() > 1) {
            const auto& first = scene.model_transforms->front();
            if (std::any_of(scene.model_transforms->begin() + 1, scene.model_transforms->end(),
                            [&first](const glm::mat4& transform) { return transform != first; })) {
                return true;
            }
        }
        if (scene.node_visibility_mask.size() > 1) {
            const bool first = scene.node_visibility_mask.front();
            if (std::any_of(scene.node_visibility_mask.begin() + 1, scene.node_visibility_mask.end(),
                            [first](const bool visible) { return visible != first; })) {
                return true;
            }
        }
        return false;
    }

    std::vector<float> vksplat_overlay::buildParams(const lfs::rendering::ViewportRenderRequest& request,
                                                    const bool selection_enabled,
                                                    const bool preview_enabled,
                                                    const bool transform_indices_enabled,
                                                    const std::size_t node_mask_count,
                                                    const bool node_visibility_cull) {
        return buildOverlayParamsCpuFloats(request, selection_enabled, preview_enabled, transform_indices_enabled,
                                           node_mask_count, node_visibility_cull)
            .value_or(std::vector<float>{});
    }

    lfs::Result<std::vector<float>> vksplat_overlay::buildCustomEffectTail(
        const lfs::rendering::ViewportRenderRequest& request, const VulkanGSRendererUniforms& camera) {
        using State = lfs::rendering::GaussianCustomEffectState;
        static_assert(State::kNone == LFS_VK_CUSTOM_NONE);
        const auto invalid = [](std::string message) {
            return lfs::make_error(lfs::ErrorInit{.code = lfs::ErrorCode::InvalidArgument,
                                                  .domain = lfs::ErrorDomain::Rendering,
                                                  .user_message = std::move(message),
                                                  .detection = LFS_SOURCE_SITE_CURRENT()});
        };
        if (!request.custom_effect) {
            return invalid("The draw has no custom effect");
        }
        const State& effect = *request.custom_effect;
        const std::size_t binding_count = effect.bindingData().size();
        const auto valid = [&](const std::uint32_t binding) {
            return binding == State::kNone || binding < binding_count;
        };
        if (!valid(effect.global_binding) || !valid(effect.reveal_binding) ||
            !std::ranges::all_of(effect.objects, valid, &State::Object::binding)) {
            return invalid(std::format("A custom effect binding is out of range ({} bindings)", binding_count));
        }
        const std::size_t parameters = LFS_VK_CUSTOM_HEADER_SLOTS;
        const std::size_t effects = parameters + binding_count * LFS_VK_CUSTOM_PARAMETER_SLOTS;
        const std::size_t objects = effects + (binding_count + 3) / 4;
        const std::size_t total = objects + effect.objects.size();
        if (ParamCount + total > std::numeric_limits<std::uint32_t>::max() / 4u) {
            return invalid(std::format("The custom effect table has too many slots ({})", total));
        }
        std::vector<float> tail(total * 4u, 0.0f);
        const auto put = [&](const std::size_t slot, const glm::vec4& value) { writeVec4(tail.data(), slot, value); };
        const auto put_bits = [&](const std::size_t slot, const std::size_t x, const std::size_t y,
                                  const std::size_t z, const std::size_t w) {
            put(slot, glm::vec4(std::bit_cast<float>(static_cast<std::uint32_t>(x)),
                                std::bit_cast<float>(static_cast<std::uint32_t>(y)),
                                std::bit_cast<float>(static_cast<std::uint32_t>(z)),
                                std::bit_cast<float>(static_cast<std::uint32_t>(w))));
        };
        put_bits(LFS_VK_CUSTOM_HEADER_SLOT, effect.objects.size(), binding_count, effect.global_binding,
                 effect.reveal_binding);
        glm::vec3 center = 0.5f * (effect.bounds_min + effect.bounds_max);
        float radius = 0.5f * glm::length(effect.bounds_max - effect.bounds_min);
        float progress = effect.reveal_progress;
        float softness = effect.reveal_softness;
        if (request.reveal) {
            center = {request.reveal->center_x, 0.0f, request.reveal->center_z};
            radius = request.reveal->radius;
            progress = std::clamp(request.reveal->progress, 0.0f, 1.0f);
            softness = std::clamp(request.reveal->softness, 0.001f, 1.0f);
        } else if (effect.reveal_binding != State::kNone) {
            center = glm::vec3(0.0f);
            radius = glm::length(glm::vec2(std::max(std::abs(effect.bounds_min.x), std::abs(effect.bounds_max.x)),
                                           std::max(std::abs(effect.bounds_min.z), std::abs(effect.bounds_max.z))));
        }
        put(LFS_VK_CUSTOM_TIMING_SLOT, glm::vec4(effect.time, progress, softness, radius));
        put(LFS_VK_CUSTOM_BOUNDS_MIN_SLOT, glm::vec4(effect.bounds_min, 0.0f));
        put(LFS_VK_CUSTOM_BOUNDS_MAX_SLOT, glm::vec4(effect.bounds_max, 0.0f));
        put(LFS_VK_CUSTOM_CENTER_SLOT, glm::vec4(center, 0.0f));
        put(LFS_VK_CUSTOM_CAMERA_POSITION_SLOT, glm::vec4(request.frame_view.translation, 0.0f));
        put(LFS_VK_CUSTOM_INTRINSICS_SLOT, glm::vec4(camera.fx, camera.fy, camera.cx, camera.cy));
        put(LFS_VK_CUSTOM_DISTORTION_SLOT,
            request.frame_view.orthographic
                ? glm::vec4(0.0f)
                : glm::vec4(camera.dist_coeffs[0], camera.dist_coeffs[1],
                            camera.dist_coeffs[2], camera.dist_coeffs[3]));
        // The camera model without the renderer's 3DGUT projection bit.
        put_bits(LFS_VK_CUSTOM_IMAGE_SLOT, camera.camera_width, camera.camera_height,
                 camera.camera_model & ((1u << kVkSplatProjectionModeShift) - 1u), 0u);
        // world_view_transform is column-major and includes the orthographic eye setback.
        for (std::size_t row = 0; row < 4; ++row) {
            const auto* column = camera.world_view_transform + row;
            put(LFS_VK_CUSTOM_WORLD_TO_VIEW_SLOT + row,
                glm::vec4(column[0], column[4], column[8], column[12] - (row == 2 ? camera.depth_offset : 0.0f)));
        }
        for (std::size_t i = 0; i < binding_count; ++i) {
            for (std::size_t slot = 0; slot < LFS_VK_CUSTOM_PARAMETER_SLOTS; ++slot) {
                put(parameters + i * LFS_VK_CUSTOM_PARAMETER_SLOTS + slot, effect.bindingData()[i].values[slot]);
            }
            tail[4 * effects + i] = std::bit_cast<float>(effect.bindingData()[i].effect);
        }
        for (std::size_t i = 0; i < effect.objects.size(); ++i) {
            put_bits(objects + i, effect.objects[i].binding, effect.objects[i].id, 0u, 0u);
        }
        return tail;
    }

} // namespace lfs::vis
