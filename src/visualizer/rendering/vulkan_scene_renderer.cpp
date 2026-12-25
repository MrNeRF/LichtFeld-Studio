/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "point_cloud_vulkan_renderer.hpp"
#include "scene_custom_effects.hpp"
#include "scene_training_interop.hpp"
#include "vksplat_viewport_renderer.hpp"
#include "vulkan_scene_renderer_factory.hpp"
namespace lfs::vis {
    namespace {
        class VulkanTrainingInterop final : public SceneTrainingInterop {
            VulkanContext& context_;
            VksplatViewportRenderer& renderer_;

        public:
            VulkanTrainingInterop(VulkanContext& context, VksplatViewportRenderer& renderer) : context_(context), renderer_(renderer) {}
            bool hasLiveTrainerReleaseFence() const override { return renderer_.hasLiveTrainerReleaseFence(); }
            void* renderCompleteTimeline() const override { return renderer_.renderCompleteTimeline(); }
            uint64_t renderCompleteValue() const override { return renderer_.renderCompleteValue(); }
            std::expected<void, std::string> ensureHandshakeReady() override { return renderer_.ensureHandshakeReady(context_); }
            std::expected<void, std::string> ensureTrainingSharedScratchReady(size_t count, glm::ivec2 size) override { return renderer_.ensureTrainingSharedScratchReady(context_, count, size); }
            void releaseScratchOnIdle(bool shared, bool reclaim) override { renderer_.releaseScratchOnIdle(shared, reclaim); }
            void markSharedScratchReclaimEligible() override { renderer_.markSharedScratchReclaimEligible(); }
            void requestArenaHandoff() override { renderer_.requestArenaHandoff(); }
            void cancelArenaHandoff() override { renderer_.cancelArenaHandoff(); }
            bool pollArenaHandoff() override { return renderer_.pollArenaHandoff(); }
            bool pollOrReserveArenaForRender(bool explicit_edit, bool trainer_running) override { return renderer_.pollOrReserveArenaForRender(explicit_edit, trainer_running); }
            bool rendersWithPrivateScratch() const override { return renderer_.preferPrivateScratchDuringTraining(); }
            void harvestCompletedGpuTimings() override { renderer_.harvestCompletedGpuTimings(); }
            double passiveHandoffWaitMs() const override { return renderer_.passiveHandoffWaitMs(); }
            std::shared_ptr<void> scopedSharedScratchGroup() override {
                return std::make_shared<VksplatViewportRenderer::ScopedSharedScratchGroup>(renderer_.scopedSharedScratchGroup());
            }
            bool waitForArenaHandoff(std::chrono::milliseconds timeout) override { return renderer_.waitForArenaHandoff(timeout); }
            void setLiveSubmitCallback(std::function<void(uint64_t)> callback) override { renderer_.setLiveSubmitCallback(std::move(callback)); }
        };
        class VulkanCustomEffects final : public SceneCustomEffects {
            VulkanContext& context_;
            VksplatViewportRenderer& renderer_;

            static Error failure(std::string message) {
                return make_error(ErrorInit{.code = ErrorCode::Unavailable,
                                            .domain = ErrorDomain::Rendering,
                                            .user_message = std::move(message),
                                            .detection = LFS_SOURCE_SITE_CURRENT()});
            }
            static DrawPlan drawPlan(VksplatViewportRenderer& renderer, const VksplatViewportRenderer::PreparedDraw& prepared) {
                DrawPlan plan{.host = std::string(prepared.hosts.host)};
                // The first panel can finish warmup before the second panel submits.
                if (prepared.warmup) {
                    auto inputs = prepared.inputs;
                    inputs.survivors = true;
                    plan.warm_host = std::string(renderer.hostsFor(inputs).host);
                }
                return plan;
            }

        public:
            VulkanCustomEffects(VulkanContext& context, VksplatViewportRenderer& renderer) : context_(context), renderer_(renderer) {
                renderer_.prepare_custom = [this](const VksplatViewportRenderer::PreparedDraw& prepared,
                                                  const rendering::ViewportRenderRequest& request) -> Status {
                    return select_programs ? select_programs(prepared.hosts.host, request) : Status{};
                };
            }
            std::uint64_t deviceGeneration() const override { return renderer_.deviceGeneration(); }
            lfs::Result<void> initializePrograms() override {
                if (auto initialized = renderer_.initializePrograms(context_); !initialized)
                    return lfs::Result<void>::failure(failure(std::move(initialized.error())));
                return {};
            }
            lfs::Result<DrawPlan> plan(const core::SplatData& model, const rendering::ViewportRenderRequest& request,
                                       RenderTargetId target, bool synchronize, bool deterministic) override {
                auto prepared = renderer_.prepare(context_, model, request, target, synchronize, false, deterministic);
                if (!prepared)
                    return failure(std::move(prepared.error()));
                return drawPlan(renderer_, *prepared);
            }
            std::string planHost(const rendering::ViewportRenderRequest& request, RenderTargetId target, bool synchronize,
                                 bool capture, bool deterministic) override {
                return std::string(renderer_.prepareDecision(request, target, synchronize, capture, deterministic).hosts.host);
            }
            lfs::Result<bool> preparePrograms(const std::shared_ptr<const shaders::ShaderPrograms>& programs, rendering::ProgramSetHandle& handle,
                                              std::function<void()> finished, bool live) override {
                return renderer_.preparePrograms(programs, handle, std::move(finished), live);
            }
            void usePrograms(const rendering::ProgramSetHandle& handle) override { renderer_.usePrograms(handle); }
        };
        class VulkanSceneRenderer final : public SceneRenderer {
            VulkanContext& context_;
            VksplatViewportRenderer renderer_;
            VulkanTrainingInterop training_;
            VulkanCustomEffects custom_effects_;

        public:
            explicit VulkanSceneRenderer(VulkanContext& context) : context_(context), training_(context, renderer_), custom_effects_(context, renderer_) {}
            VksplatViewportRenderer& vksplat() noexcept { return renderer_; }
            void invalidateStochasticHistory(DirtyMask flags) override { renderer_.invalidateStochasticHistory(flags); }
            SceneTrainingInterop* trainingInterop() override { return &training_; }
            SceneCustomEffects* customEffects() override { return &custom_effects_; }
            std::expected<void, std::string> prepareDevice() override { return renderer_.prepareDevice(context_); }
            std::expected<RenderResult, std::string> render(const core::SplatData& model, const rendering::ViewportRenderRequest& request,
                                                            bool upload, RenderTargetId target, bool synchronize, bool deterministic) override {
                return renderer_.render(context_, model, request, upload, target, synchronize, deterministic);
            }
            std::expected<RenderResult, std::string> rerenderSelectionOverlay(const core::SplatData& model,
                                                                              const rendering::ViewportRenderRequest& request, RenderTargetId target, bool synchronize) override {
                return renderer_.rerenderSelectionOverlay(context_, model, request, target, synchronize);
            }
            std::shared_ptr<void> retainOutputImage(SceneImageViewHandle image) override { return renderer_.retainOutputImage(image.native<VkImageView>()); }
            bool nextOutputImagesNeedResize(glm::ivec2 size, RenderTargetId target) const override { return renderer_.nextOutputImagesNeedResize(size, target); }
            std::expected<std::shared_ptr<core::Tensor>, std::string> readColorImage(RenderTargetId target, OutputImageFormat format) const override {
                switch (format) {
                case OutputImageFormat::RgbFloat: return renderer_.readOutputImage(context_, target);
                case OutputImageFormat::RgbaFloat: return renderer_.readOutputImageRgba(context_, target);
                case OutputImageFormat::Rgb8: return renderer_.readOutputImageRgb8(context_, target);
                case OutputImageFormat::Rgba8: return renderer_.readOutputImageRgba8(context_, target);
                }
                return std::unexpected("Unsupported color output format");
            }
            Result<std::shared_ptr<core::Tensor>> readLinearColorImage(RenderTargetId target) const override {
                return renderer_.readLinearColorImage(context_, target);
            }
            std::expected<std::shared_ptr<core::Tensor>, std::string> readPreviewDepth(RenderTargetId target) const override { return renderer_.readPreviewDepth(context_, target); }
            void setDepthCaptureMode(bool enabled, bool expected) override { renderer_.setDepthCaptureMode(enabled, expected); }
            std::expected<void, std::string> readOutputImageIntoCpuHwc(RenderTargetId target, core::Tensor& destination, int x, int y) const override { return renderer_.readOutputImageIntoCpuHwc(context_, target, destination, x, y); }
            std::expected<rendering::DepthSample, std::string> sampleDepth(const DepthSampleRequest& request) const override { return renderer_.sampleDepth(context_, request); }
            std::expected<uint64_t, std::string> submitReadbackTicket(const ReadbackRequest& request) const override {
                if (request.kind == ReadbackRequest::Kind::Depth)
                    return renderer_.submitReadOutputDepthImageTicket(context_, request.target, request.destination);
                return renderer_.submitReadOutputImageIntoCpuHwcTicket(context_, request.target, request.destination, request.offset.x, request.offset.y,
                                                                       request.source_y, request.source_height);
            }
            std::expected<ReadbackTicketStatus, std::string> pollReadbackTicket(uint64_t ticket) const override { return renderer_.pollReadbackTicket(ticket); }
            std::expected<void, std::string> waitReadbackTicket(uint64_t ticket) const override { return renderer_.waitReadbackTicket(ticket); }
            void abandonReadbackTicket(uint64_t ticket) const override { renderer_.abandonReadbackTicket(ticket); }
            ReadbackStats readbackStats() const override { return renderer_.readbackStats(); }
            std::expected<core::Tensor, std::string> buildSelectionMask(const core::SplatData& model, const SelectionMaskRequest& request, bool synchronize) override { return renderer_.buildSelectionMask(context_, model, request, synchronize); }
            bool hasRenderTarget(RenderTargetId target) const override { return renderer_.hasRenderTarget(target); }
            bool releaseRenderTarget(RenderTargetId target) override { return renderer_.releaseRenderTarget(target); }
            void releaseSceneResources() override { renderer_.releaseSceneResources(); }
            void reset() override { renderer_.reset(); }
            void configureLod(const LodSettings& settings) override {
                renderer_.setLodPagePoolBudget(settings.page_pool_splats);
                renderer_.setLodPoolVramFraction(settings.pool_vram_fraction);
                renderer_.setLodFadeFrames(settings.fade_frames);
            }
            GpuLodSelectionStatus gpuLodSelectionStatus(RenderTargetId target) const override { return renderer_.gpuLodSelectionStatus(target); }
            std::optional<LodPageCache::Snapshot> ensureLodPageCacheSnapshot(const core::SplatData& model) override { return renderer_.ensureLodPageCacheSnapshot(model); }
            void setCameraNavigating(bool navigating) override { renderer_.setCameraNavigating(navigating); }
        };
        class VulkanPointSceneRenderer final : public PointSceneRenderer {
            VulkanContext& context_;
            PointCloudVulkanRenderer renderer_;

        public:
            explicit VulkanPointSceneRenderer(VulkanContext& context) : context_(context) {}
            std::expected<RenderResult, std::string> render(const RenderRequest& request, RenderTargetId target) override { return renderer_.render(context_, request, target); }
            std::expected<std::shared_ptr<core::Tensor>, std::string> readOutputImage(RenderTargetId target, bool rgba8) override { return renderer_.readOutputImage(context_, target, rgba8); }
            lfs::Result<rendering::DepthSample> sampleDepthAtPixel(const DepthSampleRequest& request) override { return renderer_.sampleDepthAtPixel(context_, request); }
            bool takeRefinementRequest() override { return renderer_.takeRefinementRequest(); }
            bool hasRenderTarget(RenderTargetId target) const override { return renderer_.hasRenderTarget(target); }
            bool releaseRenderTarget(RenderTargetId target) override { return renderer_.releaseRenderTarget(target); }
            void reset() override { renderer_.reset(); }
        };
    } // namespace
    std::unique_ptr<SceneRenderer> createVulkanSceneRenderer(VulkanContext& context) { return std::make_unique<VulkanSceneRenderer>(context); }
    std::unique_ptr<PointSceneRenderer> createVulkanPointSceneRenderer(VulkanContext& context) { return std::make_unique<VulkanPointSceneRenderer>(context); }
    VksplatViewportRenderer* vksplatRendererOf(SceneRenderer& renderer) noexcept {
        auto* vulkan = dynamic_cast<VulkanSceneRenderer*>(&renderer);
        return vulkan ? &vulkan->vksplat() : nullptr;
    }
} // namespace lfs::vis
