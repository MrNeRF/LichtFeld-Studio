/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include "core/error.hpp"
#include "core/exportable_storage.hpp"
#include "core/splat_data.hpp"
#include "dirty_flags.hpp"
#include "lod_page_cache.hpp"
#include "lod_pool_quant.hpp"
#include "lod_upload_engine.hpp"
#include "output_image_pool.hpp"
#include "output_slot_ring.hpp"
#include "readback_ticket_ring.hpp"
#include "rendering/cuda_vulkan_interop.hpp"
#include "rendering/rasterizer/vulkan/src/gs_renderer.h"
#include "rendering/rendering.hpp"
#include "vksplat_shared_scratch_install.hpp"
#include "window/vulkan_context.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <expected>
#include <glm/glm.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace lfs::vis::shaders {
    struct ShaderPrograms;
} // namespace lfs::vis::shaders

namespace lfs::vis {

    // Starts with file-only work: shader blobs are cached for the first
    // renderer initialization without touching Vulkan.
    LFS_VIS_API void preloadVkSplatSpirvFiles();

    class VksplatViewportRenderer {
        friend struct UserShaderTestAccess;
        friend struct VksplatScratchReleaseTestAccess;
        friend struct SplitOutputLifetimeTestAccess;
        friend struct HiGSExportTestAccess;
        friend struct StochasticHistoryTestAccess;

    public:
        struct RenderResult {
            VkImage image = VK_NULL_HANDLE;
            VkImageView image_view = VK_NULL_HANDLE;
            VkImageLayout image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            std::uint64_t generation = 0;
            VkImage depth_image = VK_NULL_HANDLE;
            VkImageView depth_image_view = VK_NULL_HANDLE;
            VkImageLayout depth_image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            std::uint64_t depth_generation = 0;
            bool full_exact_depth = false;
            glm::ivec2 size{0, 0};       // valid/logical extent (compose/readback)
            glm::ivec2 alloc_size{0, 0}; // bucketed VkImage extent (may exceed size)
            bool flip_y = false;
            VkSemaphore completion_semaphore = VK_NULL_HANDLE;
            std::uint64_t completion_value = 0;
            std::uint64_t lod_page_generation = 0;
            // True while page decodes/uploads are still in flight.
            bool lod_streaming_active = false;
            bool stochastic_accumulation_active = false;
            // The host a requested custom effect draw runs; it drew with the
            // built-in programs while no published program set holds it.
            bool custom_active = false;
            bool custom_pending = false;
        };

        struct ModelInputSnapshot {
            const lfs::core::SplatData* model = nullptr;
            std::size_t count = 0;
            int max_sh_degree = -1;
            // Active training degree is part of the input contract: 0→1 is the
            // first frame the viewer ever samples pad-dropped q16 rest (M4).
            int active_sh_degree = -1;
            const void* means = nullptr;
            const void* scaling = nullptr;
            const void* rotation = nullptr;
            const void* opacity = nullptr;
            const void* sh0 = nullptr;
            const void* shn = nullptr;
            const void* shn_bounds = nullptr;
            // The pointer/size catches mask allocation or removal; the version
            // catches in-place content edits so every input ring opacity copy is
            // refreshed without treating the edit as a full model change.
            const void* deleted = nullptr;
            std::uint64_t deleted_version = 0;
            std::uint64_t exportable_generation = 0;
            bool shn_q16 = false;
            std::size_t means_bytes = 0;
            std::size_t scaling_bytes = 0;
            std::size_t rotation_bytes = 0;
            std::size_t opacity_bytes = 0;
            std::size_t sh0_bytes = 0;
            std::size_t shn_bytes = 0;
            std::size_t shn_bounds_bytes = 0;
            std::size_t deleted_bytes = 0;

            [[nodiscard]] bool valid() const { return model != nullptr && count > 0; }
            [[nodiscard]] friend bool operator==(const ModelInputSnapshot& a,
                                                 const ModelInputSnapshot& b) = default;
        };

        enum class SelectionMaskShape : std::uint32_t {
            Brush = 0,
            Rectangle = 1,
            Polygon = 2,
            Ring = 3,
        };

        enum class OutputSlot : std::size_t {
            Main = 0,
            SplitLeft = 1,
            SplitRight = 2,
            Preview = 3,
            VrLeft = 4,
            VrRight = 5,
        };
        static_assert(OutputSlotRing::kOutputSlotCount == static_cast<std::size_t>(OutputSlot::VrRight) + 1);

        struct SelectionMaskRequest {
            lfs::rendering::FrameView frame_view;
            lfs::rendering::GaussianSceneState scene;
            SelectionMaskShape shape = SelectionMaskShape::Brush;
            std::vector<glm::vec4> primitives;
            std::vector<glm::vec2> polygon_vertices;
            bool gut = false;
            bool equirectangular = false;
            bool mip_filter = false;
            float ring_width = 0.01f;
            std::uint32_t* picked_ring_id_out = nullptr;
            // Optional one-byte-per-splat mask. When present, ineligible rows are
            // rejected before projection and exact-ring reduction.
            const lfs::core::Tensor* eligibility_mask = nullptr;
            // World -> box volume a center must lie in to be selectable (the depth filter).
            // Applied before the nearest-ring reduction, so a ring pick passes through
            // excluded rings to an eligible one behind them.
            std::optional<lfs::rendering::BoundingBox> view_volume;
        };

        struct DepthSampleRequest {
            glm::ivec2 pixel;
            glm::ivec2 source_size;
            OutputSlot output_slot;
            bool require_exact_depth;

            DepthSampleRequest(glm::ivec2 pixel_arg,
                               glm::ivec2 source_size_arg,
                               OutputSlot output_slot_arg = OutputSlot::Main,
                               bool require_exact_depth_arg = false)
                : pixel(pixel_arg),
                  source_size(source_size_arg),
                  output_slot(output_slot_arg),
                  require_exact_depth(require_exact_depth_arg) {}
        };

        LFS_VIS_API VksplatViewportRenderer();
        struct DeferRenderStream {};
        explicit VksplatViewportRenderer(DeferRenderStream);
        LFS_VIS_API ~VksplatViewportRenderer();

        VksplatViewportRenderer(const VksplatViewportRenderer&) = delete;
        VksplatViewportRenderer& operator=(const VksplatViewportRenderer&) = delete;

        [[nodiscard]] LFS_VIS_API std::expected<RenderResult, std::string> render(
            VulkanContext& context,
            const lfs::core::SplatData& splat_data,
            const lfs::rendering::ViewportRenderRequest& request,
            bool force_input_upload,
            OutputSlot output_slot = OutputSlot::Main,
            bool synchronize_input_upload = false);
        [[nodiscard]] LFS_VIS_API std::expected<RenderResult, std::string> rerenderSelectionOverlay(
            VulkanContext& context,
            const lfs::core::SplatData& splat_data,
            const lfs::rendering::ViewportRenderRequest& request,
            OutputSlot output_slot = OutputSlot::Main,
            bool synchronize_input_read = false);
        // Dedicated non-blocking CUDA stream for the render path (input
        // packing, overlay staging, selection queries). Producer tensors
        // bridge in with event edges; upload-timeline signals are enqueued on
        // it so Vulkan's waits cover the packing.
        [[nodiscard]] cudaStream_t renderStream() const { return render_stream_; }

        // Reverse edge of the trainer↔viewer handshake: the render-complete
        // timeline imported into CUDA, and the latest completion value covering
        // submits that bound live training storage. The trainer enqueues
        // "wait fence >= value" on its stream before in-place writes.
        [[nodiscard]] cudaExternalSemaphore_t renderCompleteFence() const {
            return render_complete_cuda_.handle();
        }
        [[nodiscard]] std::uint64_t renderCompleteValue() const {
            return last_submitted_render_value_.load(std::memory_order_acquire);
        }

        void startBackgroundPrewarm(VulkanContext& context);
        [[nodiscard]] bool prewarmOnly() const { return prewarm_started_ && !context_ && !initialized_; }

        // Eagerly create the render stream + completion fence so the trainer↔viewer
        // handshake can be installed before the first live frame submits (covers
        // training start, scene switch, and post-reset() frames).
        [[nodiscard]] std::expected<void, std::string> ensureHandshakeReady(VulkanContext& context) {
            return ensureInitialized(context);
        }
        [[nodiscard]] std::expected<void, std::string> ensureTrainingSharedScratchReady(
            VulkanContext& context,
            std::size_t num_splats,
            glm::ivec2 viewport_size);

        // Release viewer-owned scratch after an idle boundary. Shared training
        // scratch is released only when the caller explicitly permits it.
        void releaseScratchOnIdle(bool release_shared, bool allow_shared_reclaim = false);
        // Lets the trainer reclaim the viewer's shared prefix again without
        // releasing private scratch. The next viewer render clears it.
        void markSharedScratchReclaimEligible() noexcept;
        // Retain the next idle arena window after a bounded contention timeout.
        // The arena also expires the request, so an abandoned retry cannot stall
        // training indefinitely.
        void requestArenaHandoff();
        void cancelArenaHandoff();
        // Keeps a pending reservation alive and reports whether the next render
        // could claim the arena without waiting.
        [[nodiscard]] bool pollArenaHandoff();
        // Non-blocking admission preflight for both passive training previews
        // and explicit navigation/edit requests. Harvests completed GPU
        // timestamps, reserves/renews the handoff token, withdraws obsolete
        // owed turns when training is paused or idle past grace, and reports
        // whether the arena can be claimed immediately.
        [[nodiscard]] bool pollOrReserveArenaForRender(bool is_explicit_edit,
                                                       bool trainer_actively_running = true);
        // True when free VRAM headroom comfortably allows keeping private
        // viewer scratch buffers during live training so orbiting never stalls
        // behind the shared training rasterizer arena.
        [[nodiscard]] LFS_VIS_API bool preferPrivateScratchDuringTraining(
            std::size_t required_bytes = 0) const noexcept;
        void setForceSharedScratchForTesting(bool force) noexcept {
            force_shared_scratch_for_testing_ = force;
        }
        // Smoothed time a passive training preview waits for the arena, during
        // which training starts no new step.
        [[nodiscard]] double passiveHandoffWaitMs() const noexcept { return passive_handoff_wait_ms_; }
        // Coordinates a multi-panel split-view render during live training as a
        // single shared-scratch arena turn so the left panel cannot starve the
        // right panel behind its own GPU release event.
        class ScopedSharedScratchGroup {
        public:
            ScopedSharedScratchGroup() = default;
            explicit ScopedSharedScratchGroup(VksplatViewportRenderer* owner) noexcept;
            ~ScopedSharedScratchGroup();
            ScopedSharedScratchGroup(const ScopedSharedScratchGroup&) = delete;
            ScopedSharedScratchGroup& operator=(const ScopedSharedScratchGroup&) = delete;
            ScopedSharedScratchGroup(ScopedSharedScratchGroup&& other) noexcept;
            ScopedSharedScratchGroup& operator=(ScopedSharedScratchGroup&&) = delete;

        private:
            VksplatViewportRenderer* owner_ = nullptr;
        };
        [[nodiscard]] ScopedSharedScratchGroup scopedSharedScratchGroup() noexcept {
            return ScopedSharedScratchGroup(this);
        }
        // Opportunistically collects completed Vulkan GPU timestamp slots so
        // viewer GPU turn cost updates without waiting for the 13-slot ring wrap.
        void harvestCompletedGpuTimings();
        // Reserves the arena and waits, holding no lock, until the next render can
        // claim it or the timeout passes.
        [[nodiscard]] bool waitForArenaHandoff(std::chrono::milliseconds timeout);
        // While the camera moves during training, the viewer and training take
        // turns on the shared scratch (see kTrainingFramesPerNavigationRender).
        void setCameraNavigating(bool navigating);
        LFS_VIS_API void invalidateStochasticHistory(DirtyMask dirty_flags = DirtyFlag::ALL);

        // Invoked with the completion value immediately after each live-model
        // submit, BEFORE the shared arena frame is released — the trainer's
        // borrow wait must cover the in-flight Vulkan batch before the trainer
        // can reacquire the arena (publishing at frame-scope exit is too late
        // and lets training kernels overwrite scratch the batch still reads).
        void setLiveSubmitCallback(std::function<void(std::uint64_t)> callback) {
            live_submit_callback_ = std::move(callback);
        }

        [[nodiscard]] bool nextOutputImagesNeedResize(
            glm::ivec2 size,
            OutputSlot output_slot = OutputSlot::Main) const;
        [[nodiscard]] LFS_VIS_API std::expected<std::shared_ptr<lfs::core::Tensor>, std::string> readOutputImage(
            VulkanContext& context,
            OutputSlot output_slot = OutputSlot::Main) const;
        [[nodiscard]] LFS_VIS_API std::expected<std::shared_ptr<lfs::core::Tensor>, std::string> readOutputImageRgba(
            VulkanContext& context,
            OutputSlot output_slot = OutputSlot::Main) const;
        [[nodiscard]] LFS_VIS_API std::expected<std::shared_ptr<lfs::core::Tensor>, std::string> readOutputImageRgb8(
            VulkanContext& context,
            OutputSlot output_slot = OutputSlot::Main) const;
        [[nodiscard]] LFS_VIS_API std::expected<std::shared_ptr<lfs::core::Tensor>, std::string> readOutputImageRgba8(
            VulkanContext& context,
            OutputSlot output_slot = OutputSlot::Main) const;
        // Reads the most recent render's raw per-pixel linear depth (the
        // final_pixel_depth buffer every chain writes) into an [H,W] CPU float32
        // tensor. Valid only directly after a render into this slot, before the
        // next render reuses the pixel_depth scratch.
        [[nodiscard]] std::expected<std::shared_ptr<lfs::core::Tensor>, std::string> readPreviewDepth(
            VulkanContext& context,
            OutputSlot output_slot = OutputSlot::Preview) const;
        // Forces the non-batched per-pixel rasterizer chain (not the macro-tile
        // HiGS chain, whose depth is one median per macro-tile, nor the batched
        // compose, which covers only a subset of pixels) so readPreviewDepth gets
        // full per-pixel depth. When `expected` is set, that rasterizer writes
        // alpha-weighted (expected) depth instead of the median — hole-free in
        // low-opacity regions. Set only around a depth-capture render.
        void setDepthCaptureMode(bool on, bool expected = false) {
            depth_capture_mode_ = on;
            depth_capture_expected_ = on && expected;
        }
        [[nodiscard]] std::expected<void, std::string> readOutputImageIntoCpuHwc(
            VulkanContext& context,
            OutputSlot output_slot,
            lfs::core::Tensor& destination,
            int destination_x,
            int destination_y) const;
        // Status-carrying depth query: a signed orthographic depth (including -2, -1 and 0)
        // stays distinct from an empty pixel, a pending exact-depth image or no depth at all.
        [[nodiscard]] LFS_VIS_API std::expected<lfs::rendering::DepthSample, std::string> sampleDepth(
            VulkanContext& context,
            const DepthSampleRequest& request) const;

        // Async readback tickets (#1574). Destination buffers must remain valid until
        // the ticket is Ready (poll/wait delivers) or Failed.
        enum class ReadbackTicketStatus : std::uint8_t {
            NotReady = 0,
            Ready = 1,
            Failed = 2,
        };
        [[nodiscard]] std::expected<std::uint64_t, std::string> submitReadOutputImageIntoCpuHwcTicket(
            VulkanContext& context,
            OutputSlot output_slot,
            lfs::core::Tensor& destination,
            int destination_x,
            int destination_y,
            int source_y = 0,
            int source_height = 0) const;
        [[nodiscard]] std::expected<std::uint64_t, std::string> submitReadOutputDepthImageTicket(
            VulkanContext& context,
            OutputSlot output_slot,
            lfs::core::Tensor& destination) const;
        [[nodiscard]] std::expected<ReadbackTicketStatus, std::string> pollReadbackTicket(
            std::uint64_t ticket) const;
        [[nodiscard]] std::expected<void, std::string> waitReadbackTicket(
            std::uint64_t ticket) const;
        // Mark ticket Failed (if Outstanding) and clear meta.dest so the host may drop
        // its storage without UAF. Pins stay until the timeline completes and freeCell runs.
        void abandonReadbackTicket(std::uint64_t ticket) const;
        // Observability counters for LOG_PERF / GT compare cycles.
        [[nodiscard]] std::size_t outstandingReadbackTickets() const;
        [[nodiscard]] std::uint64_t readbackRingFullWaitCount() const;
        [[nodiscard]] std::uint64_t readbackCellPinWaitCount() const;

        [[nodiscard]] LFS_VIS_API std::expected<lfs::core::Tensor, std::string> buildSelectionMask(
            VulkanContext& context,
            const lfs::core::SplatData& splat_data,
            const SelectionMaskRequest& request,
            bool force_input_upload);
        [[nodiscard]] LFS_VIS_API static bool publishesFullExactDepth(
            const lfs::rendering::ViewportRenderRequest& request,
            bool depth_capture_mode);
        [[nodiscard]] LFS_VIS_API static bool requiresTransformIndices(
            const lfs::rendering::GaussianSceneState& scene);

        void releasePreviewResources();
        void releaseVrResources();
        void releaseSplitOutputResources();
        void retainPublishedSplitImages(VkImageView left, VkImageView right);
        void releaseSceneResources();
        void reset();

        auto initializePrograms(VulkanContext& context) { return ensureInitialized(context); }
        using ProgramSetHandle = VulkanGSRenderer::ProgramSetHandle;
        struct PreparedDraw {
            VulkanGSRenderer::HostInputs inputs;
            VulkanGSRenderer::HostPlan hosts;
            std::uint64_t device_generation = 0;
            bool stochastic = false, warmup = false;
        };
        [[nodiscard]] LFS_VIS_API std::expected<PreparedDraw, std::string> prepare(VulkanContext&, const core::SplatData&,
                                                                                   const rendering::ViewportRenderRequest&, OutputSlot, bool synchronize_input_upload = false, bool capture = false);
        [[nodiscard]] PreparedDraw prepareDecision(const rendering::ViewportRenderRequest&, OutputSlot, bool synchronize_input_upload, bool capture = false);
        [[nodiscard]] VulkanGSRenderer::HostPlan hostsFor(const VulkanGSRenderer::HostInputs& inputs) { return renderer_.hostsFor(inputs); }
        [[nodiscard]] lfs::Result<bool> preparePrograms(const std::shared_ptr<const shaders::ShaderPrograms>&,
                                                        ProgramSetHandle&, std::function<void()> finished, bool live = false);
        void usePrograms(const ProgramSetHandle& handle) {
            std::erase_if(program_sets_, [](const auto& entry) { return entry.second.first.expired(); });
            renderer_.useProgramSet(handle);
        }
        [[nodiscard]] std::uint64_t deviceGeneration() const { return renderer_.deviceGeneration(); }
        [[nodiscard]] std::uint64_t programSetSerial() const { return renderer_.programSetSerial(); }
        std::function<Status(const PreparedDraw&, const rendering::ViewportRenderRequest&)> prepare_custom;
        [[nodiscard]] std::optional<LodPageCache::Snapshot> ensureLodPageCacheSnapshot(
            const lfs::core::SplatData& splat_data);
        // VRAM page-pool budget in splats for RAD-backed LoD streaming; 0 = full residency.
        void setLodPagePoolBudget(std::size_t splats) {
            lod_pool_sizing_dirty_ = lod_pool_sizing_dirty_ || lod_page_pool_splats_ != splats;
            lod_page_pool_splats_ = splats;
        }
        // Fraction of free VRAM granted to the out-of-core page pool.
        void setLodPoolVramFraction(float fraction) {
            lod_pool_sizing_dirty_ = lod_pool_sizing_dirty_ || lod_pool_vram_fraction_ != fraction;
            lod_pool_vram_fraction_ = fraction;
        }
        // Frames a newly streamed page fades in over; 0 disables fading.
        void setLodFadeFrames(std::uint32_t frames) { lod_fade_frames_ = frames; }

        // Snapshot of the GPU LoD selector for stats overlays; counts are from
        // the deferred readback (one frame stale).
        struct GpuLodSelectionStatus {
            bool active = false;
            std::size_t selected = 0;
            std::size_t capacity = 0;
            std::size_t overflow = 0;
            float pixel_scale_feedback = 1.0f;
            std::size_t resident_chunks = 0;
            std::size_t chunk_count = 0;
            std::size_t touched_chunks = 0;
            std::size_t miss_chunks = 0;
            std::size_t deferred_requests = 0;
            bool admission_frozen = false;
            std::size_t pool_pages = 0;
            std::size_t streaming_jobs = 0;
        };
        [[nodiscard]] GpuLodSelectionStatus gpuLodSelectionStatus() const;

    private:
        struct ComposePipeline;
        struct InputBindingResult {
            bool model_snapshot_changed = false;
        };

        void finishBackgroundPrewarm(VulkanContext* destination);
        [[nodiscard]] std::expected<void, std::string> ensureInitialized(VulkanContext& context);
        // Returns the next candidate without mutating timeline state. The value
        // is committed only after VulkanGSPipeline confirms vkQueueSubmit
        // accepted its signal operation.
        [[nodiscard]] lfs::Result<std::uint64_t> nextRenderCompletionValue(
            std::string_view pass) const;
        [[nodiscard]] std::expected<InputBindingResult, std::string> prepareInputs(
            VulkanContext& context,
            const lfs::core::SplatData& splat_data,
            std::size_t ring_slot,
            bool force_upload,
            int upload_sh_degree);
        [[nodiscard]] std::expected<void, std::string> ensureLodPageInputStorage(
            VulkanContext& context,
            const lfs::core::SplatData& splat_data,
            int upload_sh_degree);
        [[nodiscard]] std::expected<void, std::string> ensureGpuLodTreeStorage(
            const lfs::core::SplatData& splat_data);
        [[nodiscard]] std::expected<void, std::string> uploadLodPageInputs(
            const lfs::core::SplatData& splat_data,
            std::span<const LodPageCache::PendingUpload> uploads,
            std::size_t ring_slot);
        void configureLodUploadEngine(const lfs::core::SplatData& splat_data);
        void stopLodStreaming(std::string_view reason);
        void discardLodEngineResults(std::vector<LodPageCache::PendingUpload>&& results,
                                     std::string_view reason);
        void logLodUploadProgress(std::size_t published_pages);
        struct OverlayBindingViews {
            _VulkanBuffer selection_mask{};
            _VulkanBuffer preview_mask{};
            _VulkanBuffer selection_colors{};
            _VulkanBuffer transform_indices{};
            _VulkanBuffer node_mask{};
            _VulkanBuffer overlay_params{};
            _VulkanBuffer model_transforms{};
            bool raster_overlays_active = true;
        };
        [[nodiscard]] std::expected<OverlayBindingViews, std::string> uploadOverlayBindings(
            VulkanContext& context,
            const lfs::rendering::ViewportRenderRequest& request,
            std::size_t num_splats,
            std::size_t ring_slot,
            OutputSlot output_slot,
            std::span<const float> custom_tail = {});
        [[nodiscard]] lfs::Status ensureOutputImages(
            VulkanContext& context,
            glm::ivec2 size,
            OutputSlot output_slot,
            std::size_t ring_slot);
        [[nodiscard]] std::expected<void, std::string> ensureComposePipeline(VulkanContext& context);
        [[nodiscard]] lfs::Status composePixelState(
            VulkanContext& context,
            VkCommandBuffer cmd,
            const VulkanGSRendererUniforms& uniforms,
            const glm::vec3& background,
            OutputSlot output_slot,
            std::size_t output_ring_slot,
            bool transparent_background,
            bool depth_view,
            float depth_min,
            float depth_max,
            lfs::rendering::DepthVisualizationMode depth_visualization_mode,
            bool normal_view = false,
            const _VulkanBuffer* color_override = nullptr);

        // The custom effect a stochastic frame projects with: the program set
        // and the effect's inputs. Default draws have none.
        struct StochasticEffect {
            std::uint64_t program_set = 0;
            std::optional<lfs::rendering::GaussianCustomEffectState> state;
            bool operator==(const StochasticEffect&) const = default;
        };
        struct StochasticHistory {
            VulkanGSStochasticBuffers buffers;
            VulkanGSRendererUniforms camera{};
            const lfs::core::SplatData* model = nullptr;
            StochasticEffect effect;
            std::uint64_t generation = 0;
            std::uint32_t samples = 0;
            std::size_t last_color = 0;
            bool valid = false;
        };
        struct StochasticFrame {
            VulkanGSRendererUniforms camera{};
            const lfs::core::SplatData* model = nullptr;
            StochasticEffect effect;
            std::uint64_t generation = 0;
            std::uint32_t samples = 0;
            std::size_t output_color = 0;
            bool history_valid = false;
            bool enabled = false;
        };
        // Projection scratch is shared by all views. Only the last submitted
        // projection can be reused, even when another view still has color history.
        struct StochasticProjectionCache {
            StochasticFrame frame;
            OutputSlot slot = OutputSlot::Main;
            std::uint64_t first_submission = 0;
            std::uint64_t last_submission = 0;
            std::size_t wave_count = 0;
            std::optional<VulkanGSRenderer::StochasticTileState> tiles;
        };
        [[nodiscard]] LFS_VIS_API static bool canReuseStochasticProjection(
            const StochasticFrame& frame, OutputSlot slot, const StochasticProjectionCache& cache);
        LFS_VIS_API static void updateStochasticProjectionStats(
            StochasticProjectionCache& cache, const VulkanGSRenderer::TileInstanceStats& stats);
        [[nodiscard]] LFS_VIS_API StochasticFrame prepareStochasticFrame(
            VulkanGSRendererUniforms& uniforms, const lfs::core::SplatData& model,
            OutputSlot slot, bool content_changed, StochasticEffect effect) const;
        [[nodiscard]] const _VulkanBuffer* resolveStochasticFrame(
            const VulkanGSRendererUniforms& uniforms, const StochasticFrame& frame,
            OutputSlot slot, const glm::vec3& background);
        LFS_VIS_API void commitStochasticFrame(const StochasticFrame& frame, OutputSlot slot);
        void retireStochasticBuffer(_VulkanBuffer& buffer, bool destroy_now);
        LFS_VIS_API void releaseUnusedStochasticBuffers(OutputSlot slot, std::uint32_t mode);
        void releaseStochasticBuffers();
        [[nodiscard]] lfs::Status waitForRingSlot(
            std::size_t ring_slot,
            std::string_view reason);
        [[nodiscard]] std::size_t acquireRingSlot();
        [[nodiscard]] std::size_t acquireTrainingRingSlot() noexcept {
            const std::size_t slot = training_ring_slot_;
            training_ring_slot_ = (training_ring_slot_ + 1u) % OutputSlotRing::kFrameRingSize;
            return slot;
        }
        [[nodiscard]] std::size_t latestOutputRingSlot(OutputSlot output_slot) const;

        static constexpr std::size_t kInputRegionCount = 7;
        static constexpr std::size_t kOverlayRegionCount = 7;
        static constexpr std::size_t kSelectionQueryRegionCount = 7;
        static constexpr std::size_t kRegionAlignment = 256; // VK minStorageBufferOffsetAlignment upper bound on common HW
        struct CudaDeletedMaskSlot {
            std::shared_ptr<lfs::core::ExportableBlock> block;
            VulkanContext::ExternalBuffer buffer{};
            std::size_t bytes = 0;
        };
        struct CudaOverlaySlot {
            std::shared_ptr<lfs::core::ExportableBlock> block;
            VulkanContext::ExternalBuffer buffer{};
            lfs::core::Tensor copy_keep_alive;
            std::array<std::size_t, kOverlayRegionCount> region_offset{};
            std::array<std::size_t, kOverlayRegionCount> region_bytes{};
            lfs::core::Tensor selection_source;
            lfs::core::Tensor preview_source;
            std::vector<float> color_table_upload_cpu;
            // Fingerprint of the palette currently staged in the interop buffer.
            // Hits on drag frames where the theme/palette is unchanged.
            std::array<glm::vec4, lfs::rendering::kSelectionColorTableCount> cached_color_palette{};
            bool color_table_uploaded = false;
            lfs::core::Tensor transform_indices_source;
            const void* cached_transform_indices_ptr = nullptr;
            std::size_t cached_transform_indices_bytes = 0;
            bool transform_indices_uploaded = false;
            std::vector<std::uint8_t> node_mask_upload_cpu;
            // Fingerprint of the emphasized and culling visibility masks currently
            // staged in the interop buffer.
            std::vector<bool> cached_emphasized_node_mask;
            std::vector<bool> cached_culling_node_mask;
            OutputSlot cached_node_mask_output_slot = OutputSlot::Main;
            bool node_mask_uploaded = false;
            std::vector<float> overlay_params_upload_cpu;
            // Output-byte fingerprint of the overlay-params table currently
            // staged in the interop buffer.
            std::vector<float> cached_overlay_params_cpu;
            bool overlay_params_uploaded = false;
            std::vector<float> model_transforms_upload_cpu;
            // Same output-byte fingerprint cache as overlay_params.
            std::vector<float> cached_model_transforms_cpu;
            bool model_transforms_uploaded = false;
        };
        struct CudaSelectionQuerySlot {
            std::shared_ptr<lfs::core::ExportableBlock> block;
            VulkanContext::ExternalBuffer buffer{};
            lfs::core::Tensor copy_keep_alive;
            lfs::core::Tensor eligibility_copy_keep_alive;
            std::array<std::size_t, kSelectionQueryRegionCount> region_offset{};
            std::array<std::size_t, kSelectionQueryRegionCount> region_bytes{};
            std::array<std::size_t, kSelectionQueryRegionCount> region_capacity_bytes{};
            lfs::core::Tensor transform_indices_source;
            lfs::core::Tensor eligibility_source;
            std::vector<std::uint8_t> node_mask_upload_cpu;
            std::vector<float> model_transforms_upload_cpu;
            std::vector<float> primitive_upload_cpu;
            std::vector<float> polygon_vertices_upload_cpu;
            lfs::core::Tensor output_tensor;
            const void* cached_transform_indices_ptr = nullptr;
            std::size_t cached_transform_indices_bytes = 0;
            bool transform_indices_uploaded = false;
            const void* cached_eligibility_ptr = nullptr;
            std::size_t cached_eligibility_bytes = 0;
            bool eligibility_uploaded = false;
            std::vector<bool> cached_node_visibility_mask;
            bool node_mask_uploaded = false;
            std::vector<float> cached_model_transforms_cpu;
            bool model_transforms_uploaded = false;
            std::vector<glm::vec2> cached_polygon_vertices;
            bool polygon_vertices_uploaded = false;
        };

        void detachManagedBuffers();
        void releaseDeletedMaskSlot(VulkanContext& context, std::size_t ring_slot);
        void logVramBreakdownIfChanged(std::string_view reason);
        [[nodiscard]] std::expected<void, std::string> ensureSharedScratchArena(
            VulkanContext& context,
            std::size_t required_bytes);
        // Re-imports the shared block if training grew it in place. Must be called
        // while the render owns the arena frame (training excluded) so the block is
        // stable, avoiding a cross-thread grow/re-import race.
        [[nodiscard]] std::expected<void, std::string> reimportSharedScratchIfGrown(VulkanContext& context);
        // image_width/height are logical (valid) extents. Pixel/tile region
        // capacities inside are bucketed to ceil64 (issue #1565).
        [[nodiscard]] std::size_t estimateSharedScratchBytes(std::size_t num_splats,
                                                             std::size_t visible_capacity,
                                                             bool macro_chain,
                                                             std::size_t sort_capacity,
                                                             std::size_t image_width,
                                                             std::size_t image_height) const;
        [[nodiscard]] bool bindSharedScratchBuffers(std::size_t num_splats,
                                                    std::size_t visible_capacity,
                                                    bool macro_chain,
                                                    std::size_t sort_capacity,
                                                    std::size_t image_width,
                                                    std::size_t image_height);
        LFS_VIS_API void releasePrivateScratchBuffers();
        void releaseLegacyWarmupBuffers(std::uint64_t retire_value);
        void releaseIdleReadbackStagingBuffersLocked();
        void releaseGpuLodTreeStorage();
        void renewArenaHandoff();
        void detachSharedScratchBuffers();
        void releaseSharedScratchImportOnly();
        void releaseSharedScratchArena();
        // Called by the training arena after its CUDA/Vulkan release timeline
        // has drained, before exportable VMM chunks are unmapped. Caller holds
        // shared_scratch_.mutex.
        bool prepareSharedScratchForArenaShrinkLocked(
            const std::shared_ptr<lfs::core::ExportableBlock>& block);
        // evict=true: pool entries destroy on drain instead of free-list reuse.
        void releaseOutputSlot(OutputSlot output_slot, bool evict = false);
        // Queues a no-longer-current shared-scratch import for destruction once
        // the GPU submission that last referenced it has retired. The old VkBuffer
        // may still be read by in-flight graphics/compute submissions (the resize
        // path only fences the graphics queue), so freeing it immediately is a
        // use-after-free that surfaces as VK_ERROR_DEVICE_LOST. The timeline value
        // the batch submit signals covers the async-compute work too.
        void retireSharedScratchBuffer(VulkanContext::ExternalBuffer&& old);
        // Destroys retired imports whose retirement timeline value has been
        // reached. force=true destroys all of them unconditionally and is only
        // safe after vkDeviceWaitIdle (reset/teardown).
        void drainRetiredScratchBuffers(bool force);
        // True when the render timeline has passed `value` (0 / no timeline =
        // trivially retired; a failed query holds the resource for retry).
        [[nodiscard]] bool renderTimelineValueRetired(std::uint64_t value);
        // Drain/trim the viewport output-image pool. Predicates mirror scratch
        // retirement (producer timeline) plus graphics-frame submit serials.
        // force=true only after device idle; never destroys live acquisitions.
        // When readback_mutex_held is true the caller already owns readback_mutex_
        // (release* paths); the pin predicate must not re-lock.
        void drainOutputImagePool(bool force, bool readback_mutex_held = false);
        // Free Failed ticket cells once the readback timeline reaches their ticket
        // (non-blocking). Caller must hold readback_mutex_.
        void reclaimCompletedFailedReadbackCells() const;
        void trimOutputImagePoolAged();
        void trimOutputImagePoolIdle();
        // Clamps input-storage retirements left keyed to a timeline value a
        // failed/early-exit frame never signalled (run on every render exit).
        void clampOrphanedInputRetirements();

        // 3-deep readback ticket ring (#1574): per-slot cmdbufs + staging, timeline
        // completion (replaces the single readback fence). Torn down in reset().
        [[nodiscard]] std::expected<void, std::string> ensureReadbackContext() const;
        [[nodiscard]] std::expected<void, std::string> ensureReadbackSlotStaging(
            VulkanContext& context,
            std::size_t cell,
            VkDeviceSize required_bytes) const;
        [[nodiscard]] std::expected<std::size_t, std::string> acquireReadbackCell() const;
        [[nodiscard]] std::expected<std::uint64_t, std::string> submitReadbackTicket(
            VulkanContext& context,
            std::size_t cell,
            VkCommandBuffer command_buffer,
            VkQueue submit_queue,
            std::uint64_t completion_value,
            VkPipelineStageFlags wait_stage,
            ReadbackTicketRing::TicketMeta meta,
            std::string_view validation_label,
            std::string_view operation_label,
            std::source_location location = std::source_location::current()) const;
        [[nodiscard]] std::expected<ReadbackTicketStatus, std::string> pollReadbackTicketLocked(
            std::uint64_t ticket) const;
        [[nodiscard]] std::expected<void, std::string> waitReadbackTicketLocked(
            std::uint64_t ticket) const;
        [[nodiscard]] std::expected<void, std::string> deliverReadbackTicket(
            std::size_t cell) const;
        [[nodiscard]] std::expected<void, std::string> waitReadbackTimelineValue(
            std::uint64_t value,
            std::string_view fingerprint) const;
        // Ring-cell pin: block OutputSlotRing reuse until readbacks sourcing the cell retire.
        [[nodiscard]] lfs::Status waitReadbackPinsForFrameRingCell(std::size_t ring_slot) const;
        [[nodiscard]] lfs::Result<glm::ivec2> latestOutputImageSize(OutputSlot output_slot) const;

        VulkanContext* context_ = nullptr;
        bool initialized_ = false;

        // Only the result crosses threads. The owner joins before device teardown.
        bool prewarm_started_ = false;
        VkDevice prewarm_device_ = VK_NULL_HANDLE;
        std::mutex prewarm_mutex_;
        VkPipelineCache prewarmed_cache_ = VK_NULL_HANDLE;
        std::jthread prewarm_thread_;

        // Readback ticket ring resources (#1574). Mutable because public readbacks are const.
        mutable std::mutex readback_mutex_;
        mutable ReadbackTicketRing readback_ring_{};
        mutable VkCommandPool readback_graphics_pool_ = VK_NULL_HANDLE;
        mutable VkCommandPool readback_transfer_pool_ = VK_NULL_HANDLE;
        struct ReadbackSlotResources {
            VkCommandBuffer graphics_cmd = VK_NULL_HANDLE;
            VkCommandBuffer transfer_cmd = VK_NULL_HANDLE;
            VkBuffer staging_buffer = VK_NULL_HANDLE;
            VmaAllocation staging_allocation = VK_NULL_HANDLE;
            VmaAllocationInfo staging_info{};
            VkDeviceSize staging_capacity = 0;
        };
        mutable std::array<ReadbackSlotResources, ReadbackTicketRing::kRingSize> readback_slots_{};
        mutable VkSemaphore readback_timeline_ = VK_NULL_HANDLE;
        mutable std::uint64_t next_readback_ticket_ = 0;
        struct PendingSharedScratchTiming {
            VkSemaphore signal_semaphore = VK_NULL_HANDLE;
            std::uint64_t completion_value = 0;
            std::uint64_t arena_generation = 0;
            std::uint64_t turn_id = 0;
            bool is_turn_final = true;
        };
        static constexpr std::size_t kPendingTimingCapacity = 32;
        // Allocation-free fixed ring declared before renderer_ so timer
        // callbacks fired during teardown see live storage and post-submit
        // recording is strictly noexcept.
        std::array<PendingSharedScratchTiming, kPendingTimingCapacity> pending_shared_scratch_timings_{};
        std::size_t pending_timing_head_ = 0;
        std::size_t pending_timing_count_ = 0;
        std::uint64_t shared_scratch_turn_serial_ = 0;
        std::uint64_t active_timing_turn_id_ = 0;
        double active_timing_turn_ms_ = 0.0;
        void recordSharedScratchTiming(VkSemaphore signal_semaphore,
                                       std::uint64_t completion_value,
                                       std::uint64_t arena_generation,
                                       std::uint64_t turn_id,
                                       bool is_turn_final) noexcept;
        void clearPendingSharedScratchTimings() noexcept {
            pending_timing_head_ = 0;
            pending_timing_count_ = 0;
            active_timing_turn_id_ = 0;
            active_timing_turn_ms_ = 0.0;
        }
        std::size_t pending_group_scratch_bytes_ = 0;
        struct SharedScratchGroupState;
        std::unique_ptr<SharedScratchGroupState> shared_scratch_group_;
        void beginSharedScratchGroup() noexcept;
        void endSharedScratchGroup() noexcept;
        VulkanGSRenderer renderer_;
        VulkanGSPipelineBuffers buffers_;
        struct LodUploadSignature {
            const lfs::core::SplatData* model = nullptr;
            std::size_t count = 0;
            std::uint64_t hash = 0;
            std::uint64_t generation = 0;
            bool valid = false;
        };
        LodUploadSignature uploaded_lod_indices_{};
        LodUploadSignature uploaded_lod_logical_indices_{};
        LodUploadSignature uploaded_lod_levels_{};
        LodUploadSignature uploaded_lod_weights_{};
        bool lod_indices_upload_pending_ = false;
        bool lod_logical_indices_upload_pending_ = false;
        bool lod_levels_upload_pending_ = false;
        bool lod_weights_upload_pending_ = false;
        float gpu_lod_pixel_scale_feedback_ = 1.0f;
        // Consecutive readback frames with deferred wants but zero
        // admissions and nothing in flight; gates the threshold descent and
        // the keep-rendering liveness once it crosses the frozen window.
        std::uint32_t gpu_lod_frozen_frames_ = 0;
        std::size_t gpu_lod_last_candidate_count_ = 0;
        std::size_t gpu_lod_last_overflow_count_ = 0;
        std::size_t gpu_lod_last_miss_count_ = 0;
        // GPU traversal misses from the deferred selector readback, sorted by
        // descending pixel-scale priority for LodPageCache decode scheduling.
        std::vector<LodPageCache::ChunkRequest> gpu_lod_prefetch_requests_;
        std::vector<std::uint32_t> gpu_lod_protected_chunks_;
        bool gpu_lod_prefetch_valid_ = false;
        bool gpu_lod_selection_active_ = false;
        std::size_t gpu_lod_render_capacity_last_ = 0;
        const lfs::core::SplatData* lod_page_cache_model_ = nullptr;
        LodPageCache lod_page_cache_;
        std::size_t lod_page_pool_splats_ = 0;
        float lod_pool_vram_fraction_ = 0.15f;
        bool lod_pool_sizing_dirty_ = false;
        std::uint32_t lod_fade_frames_ = 12;
        std::uint64_t gpu_lod_last_page_generation_ = 0;
        std::uint64_t gpu_lod_last_publish_frame_ = 0;
        struct GpuLodTreeStorage {
            // Quantized sidecar records per physical-page node: RadMetaBoundsQ
            // (2 words) and RadMetaLinksQ (3 words); the selector dequantizes
            // against per-page frames and derives logical from page_to_chunk.
            Buffer<float> node_bounds;
            Buffer<std::uint32_t> node_links;
            // Per-page dequant frames for the non-pool (in-core) path; pool
            // models bind the page-input InputPageFrames region instead.
            Buffer<float> page_frames;
            Buffer<std::uint32_t> page_to_chunk;
            Buffer<std::uint32_t> chunk_to_page;
            // Per-page publish frame stamps driving selector fade-in.
            Buffer<std::uint32_t> page_age;
            const lfs::core::SplatData* model = nullptr;
            std::size_t node_count = 0;
            std::size_t physical_node_capacity = 0;
            std::size_t logical_chunks = 0;
            std::size_t physical_pages = 0;
            std::uint64_t tree_signature = 0;
            std::uint64_t page_map_generation = 0;
            std::vector<std::uint32_t> parent_indices;
            std::vector<std::uint32_t> page_to_chunk_cpu;
            bool valid = false;
        };
        GpuLodTreeStorage gpu_lod_tree_;
        // CUDA-importable backing for node_bounds/node_links so the upload
        // engine writes expanded tree metadata with page payloads; the
        // Buffer shells above hold region views into it.
        struct LodTreeMetaStorage {
            std::shared_ptr<lfs::core::ExportableBlock> block;
            VulkanContext::ExternalBuffer buffer{};
            std::size_t bounds_offset = 0;
            std::size_t links_offset = 0;
            std::size_t capacity_nodes = 0;
        };
        LodTreeMetaStorage lod_tree_meta_;
        // Pages published through the synchronous tensor path this frame
        // (pinned roots / in-core); for view-backed trees only these need
        // render-thread metadata writes — engine pages carry their own.
        std::vector<std::uint32_t> lod_sync_meta_pages_;
        LodUploadEngine::DeviceLayout lod_engine_layout_{};
        const lfs::core::SplatData* lod_sink_model_ = nullptr;
        struct LodPageInputStorage {
            std::shared_ptr<lfs::core::ExportableBlock> block;
            VulkanContext::ExternalBuffer buffer{};
            std::array<std::size_t, kInputRegionCount> region_offset{};
            std::array<std::size_t, kInputRegionCount> region_bytes{};
            const lfs::core::SplatData* model = nullptr;
            std::size_t physical_pages = 0;
            std::size_t splat_capacity = 0;
            int input_sh_degree = -1;
        };
        LodPageInputStorage lod_page_inputs_;
        std::unique_ptr<ComposePipeline> compose_;
        static constexpr std::size_t kOutputSlotCount = OutputSlotRing::kOutputSlotCount;
        static constexpr std::size_t kFrameRingSize = OutputSlotRing::kFrameRingSize;
        std::array<StochasticHistory, kOutputSlotCount> stochastic_histories_;
        std::uint64_t stochastic_history_generation_ = 1;
        std::array<std::uint32_t, kOutputSlotCount> stochastic_sample_serials_{};
        StochasticProjectionCache stochastic_projection_cache_;
        // Stochastic frames keep depth keys alive, so the sort-index copy owns
        // its own allocation instead of aliasing them.
        bool stochastic_sort_indices_owned_ = false;
        OutputSlotRing ring_{};
        OutputImagePool output_pool_{};
        struct PublishedOutput {
            VkImageView view = VK_NULL_HANDLE;
            std::uint64_t serial = 0;
        };
        std::array<PublishedOutput, 2> published_split_outputs_{};
        // Vulkan-only completion counter for queue-to-queue dependencies. Keep
        // this separate from the externally shared CUDA payload below so Vulkan
        // readbacks never depend on external-payload tracking semantics.
        VkSemaphore vulkan_render_complete_timeline_ = VK_NULL_HANDLE;
        VkSemaphore render_complete_timeline_ = VK_NULL_HANDLE;
        // Last value whose signal operation was accepted by vkQueueSubmit.
        // Failed recording leaves it unchanged, so no consumer waits on an
        // unsignaled candidate.
        std::atomic<std::uint64_t> last_submitted_render_value_{0};
        std::array<std::uint64_t, OutputSlotRing::kFrameRingSize> ring_graphics_consumer_serial_{};
        // When set, render() takes the legacy per-pixel chain so the depth
        // readback captures per-pixel depth (see setDepthCaptureMode).
        bool depth_capture_mode_ = false;
        // When set, the capture rasterizer writes expected (alpha-weighted) depth.
        bool depth_capture_expected_ = false;
        // Phase 7C-P3: owner latch for bounded ring/readback waits. Quarantine
        // never zeros ring completion watermarks (would manufacture a free slot).
        // Injected into wait context; policy stays on the renderer (not the ring).
        mutable std::atomic<bool> gpu_wait_quarantined_{false};
        // Whether the last main render used the macro-tile chain; the
        // selection-overlay re-render reuses its sorted buffers and must match.
        bool last_render_used_macro_chain_ = false;
        std::size_t resident_depth_wave_armed_ = 0;
        std::size_t resident_depth_wave_capacity_ = HIGS_DEPTH_WAVE_INSTANCES;
        std::size_t training_ring_slot_ = 0;
        int resident_sort_bits_ = 0;
        bool resident_projection_custom_ = false;
        // Program sets of linked shader programs, reused while those programs live.
        std::unordered_map<const shaders::ShaderPrograms*, std::pair<std::weak_ptr<const shaders::ShaderPrograms>, ProgramSetHandle>> program_sets_;
        // The first frame after an input reset remains on the legacy chain;
        // it uses the same fixed-K wave machinery as every other legacy frame.
        bool macro_chain_warmup_pending_ = true;

        static constexpr std::size_t kInputRingSize = kFrameRingSize;
        std::array<CudaDeletedMaskSlot, kInputRingSize> cuda_deleted_mask_copies_{};
        std::array<CudaOverlaySlot, kInputRingSize> cuda_overlays_{};
        CudaSelectionQuerySlot cuda_selection_query_{};
        std::array<ModelInputSnapshot, kInputRingSize> ring_uploaded_{};
        int current_input_sh_degree_ = -1;
        std::size_t last_vram_report_signature_ = 0;

        struct ModelBounds {
            const void* means = nullptr;
            std::size_t count = 0;
            std::uint64_t deleted_version = 0;
            bool valid = false;
            bool has_bounds = false;
            glm::vec3 min{0.0f};
            glm::vec3 max{0.0f};
        };
        ModelBounds orthographic_bounds_;
        [[nodiscard]] float orthographicEyeSetback(const lfs::rendering::FrameView& frame_view,
                                                   const lfs::core::SplatData& splat_data,
                                                   const lfs::rendering::GaussianSceneState& scene,
                                                   bool content_changed);

        struct SharedScratchArena {
            mutable std::mutex mutex;
            std::shared_ptr<lfs::core::ExportableBlock> block;
            VulkanContext::ExternalBuffer imported_buffer{};
            std::atomic<std::size_t> bytes{0};
            // Viewer high-water is measured from offset zero. The trainer arena
            // deliberately reuses that same prefix during its exclusive epoch.
            std::atomic<std::size_t> viewer_high_water_bytes{0};
            // Set by the existing idle-release boundary. While set, the trainer
            // may reclaim the viewer-only prefix; the next viewer ensure clears it.
            std::atomic<bool> viewer_idle_reclaim_eligible{false};
            std::atomic<bool> bound{false};
            std::atomic<std::uint64_t> generation{0};
            bool installed_in_training_arena = false;
        };
        SharedScratchArena shared_scratch_{};
        std::uint64_t shared_scratch_attempt_serial_ = 0;
        // Last logged viewport scratch bucket (alloc extent); LOG_DEBUG only on change.
        std::uint32_t scratch_bucket_alloc_w_ = 0;
        std::uint32_t scratch_bucket_alloc_h_ = 0;

        // Old shared-scratch imports awaiting GPU retirement, keyed by the
        // render-complete timeline value at which they become safe to free.
        std::vector<std::pair<std::uint64_t, VulkanContext::ExternalBuffer>>
            retired_scratch_buffers_;
        // Shared-scratch blocks whose Vulkan drain failed (timeout/quarantine),
        // retained until process exit so orphaned GPU DMA never hits freed pages.
        std::vector<std::pair<std::shared_ptr<lfs::core::ExportableBlock>, VulkanContext::ExternalBuffer>>
            quarantined_scratch_buffers_;
        // Private VMA scratch buffers awaiting the same timeline retirement.
        std::vector<std::pair<std::uint64_t, _VulkanBuffer>> retired_private_scratch_buffers_;

        // Per-ring-slot timeline semaphore used to gate Vulkan compute on the
        // CUDA upload completing; eliminates the per-frame
        // cudaStreamSynchronize that previously blocked the CPU after every
        // upload (P15). Values are monotonic; on each upload we bump the slot's
        // counter, signal CUDA-side, and queue a Vulkan-side wait.
        struct CudaTimelineHandoff {
            VulkanContext::ExternalSemaphore vk_semaphore{};
            lfs::rendering::CudaTimelineSemaphore cuda_semaphore{};
            std::uint64_t value = 0;

            [[nodiscard]] std::expected<void, std::string> initialize(
                VulkanContext& context,
                std::string_view error_label,
                std::string_view debug_name);
            void reset(VulkanContext* context);
        };
        std::array<CudaTimelineHandoff, kInputRingSize> upload_timelines_{};
        std::array<CudaTimelineHandoff, kInputRingSize> overlay_upload_timelines_{};
        CudaTimelineHandoff selection_query_timeline_{};

        cudaStream_t render_stream_ = nullptr;
        std::uint64_t arena_handoff_token_ = 0;
        std::chrono::steady_clock::time_point handoff_wait_started_at_{};
        std::chrono::steady_clock::time_point passive_handoff_wait_started_at_{};
        double passive_handoff_wait_ms_ = 0.0;
        // The parked preview's wait is recorded; its render polls the arena once more.
        bool passive_handoff_wait_recorded_ = false;
        void resetPassiveHandoffWait() noexcept;
        void recordPassiveHandoffPoll(bool ready, std::chrono::steady_clock::time_point now) noexcept;
        bool camera_navigating_ = false;
        std::atomic<bool> camera_navigating_atomic_{false};
        bool last_render_used_shared_scratch_ = false;
        bool force_shared_scratch_for_testing_ = false;
        std::size_t last_viewer_scratch_bytes_ = 0;
        mutable std::chrono::steady_clock::time_point last_private_scratch_vram_check_{};
        mutable std::size_t last_private_scratch_free_bytes_ = 0;
        mutable bool last_private_scratch_vram_valid_ = false;

        std::function<void(std::uint64_t)> live_submit_callback_;

        // CUDA import of the render-complete timeline: the reverse edge of the
        // trainer↔viewer handshake. The trainer waits "render_complete >=
        // borrow value" GPU-side before its next in-place parameter writes.
        VulkanContext::ExternalSemaphore render_complete_external_{};
        lfs::rendering::CudaTimelineSemaphore render_complete_cuda_{};

        // The last completion value whose frame read the persistent (non-ring)
        // lod_page_inputs_ buffer; next-frame page uploads wait on it GPU-side.
        std::uint64_t last_lod_page_borrow_value_ = 0;

        // Zero-copy input storages bound to in-flight frames, keyed by the
        // completion value at which the GPU is done reading them. Keeps
        // VkBuffer + external memory + CUDA allocation alive across trainer
        // topology reallocations.
        std::vector<std::pair<std::uint64_t, std::vector<std::shared_ptr<void>>>>
            retired_input_storages_;

        // Async RAD page streaming: decoded pages are packed and copied on the
        // engine's own thread/stream; render frames only publish completions.
        CudaTimelineHandoff lod_engine_timeline_{};
        std::uint64_t pending_lod_engine_wait_value_ = 0;
        std::uint64_t submitted_lod_engine_wait_value_ = 0;
        std::array<std::uint64_t, kInputRingSize> pending_lod_resident_wait_values_{};
        std::array<std::uint64_t, kInputRingSize> submitted_lod_resident_wait_values_{};
        LodUploadEngine lod_upload_engine_;
        std::uint64_t lod_upload_log_batches_ = 0;
        bool lod_upload_log_converged_ = false;
    };

} // namespace lfs::vis
