/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/exportable_storage.hpp"
#include "gpu_object_census.hpp"
#include "renderer_terminal_state.hpp"
#include "rendering/vulkan_result.hpp"
#include "rendering/vulkan_wait.hpp"
#include "vulkan_image_barrier_tracker.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <format>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>

#ifndef VMA_STATIC_VULKAN_FUNCTIONS
#define VMA_STATIC_VULKAN_FUNCTIONS 1
#endif
#ifndef VMA_DYNAMIC_VULKAN_FUNCTIONS
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 0
#endif
#include <vk_mem_alloc.h>

struct SDL_Window;

namespace lfs::vis {

    // Lets another API that must own the Vulkan objects (such as a headset
    // runtime) create the instance and device. Unset hooks use plain Vulkan.
    struct VulkanDeviceHooks {
        std::function<VkResult(const VkInstanceCreateInfo&, VkInstance&)> create_instance;
        // Init fails when the GPU chosen for rendering is not this device.
        std::function<VkPhysicalDevice(VkInstance)> required_physical_device;
        std::function<VkResult(VkPhysicalDevice, const VkDeviceCreateInfo&, VkDevice&)> create_device;
        // Extensions to enable as well wherever the driver has them: what such
        // an API asks of an instance and a device it joins once they exist.
        std::vector<std::string> wanted_instance_extensions;
        std::vector<std::string> wanted_device_extensions;
    };

    class VulkanContext {
        friend struct VulkanContextTestAccess;

    public:
        enum class ResizeIntent {
            Interactive,
            ManualInteractive,
            Exact,
        };

        VulkanContext() = default;
        LFS_VIS_API ~VulkanContext();

        VulkanContext(const VulkanContext&) = delete;
        VulkanContext& operator=(const VulkanContext&) = delete;

        LFS_VIS_API bool init(SDL_Window* window, int framebuffer_width, int framebuffer_height,
                              VulkanDeviceHooks hooks = {});
        // Runs an external API call that may submit to the shared graphics queue.
        template <class Operation>
        decltype(auto) withGraphicsQueue(Operation&& operation) {
            const std::shared_lock device_lock(device_queue_access_mutex_);
            const std::lock_guard queue_lock(graphics_queue_mutex_);
            return std::forward<Operation>(operation)();
        }
        void setSceneRuntimeOwnership(bool owns) { owns_scene_runtimes_ = owns; }
        LFS_VIS_API void shutdown();
        void prepareManualFramebufferResize();
        [[nodiscard]] bool manualFramebufferResizePreparationPending() const;
        void notifyFramebufferResized(int width, int height, ResizeIntent intent = ResizeIntent::Exact);
        [[nodiscard]] bool hasPendingSwapchainResize() const {
            if (rendererTerminalState() != RendererTerminalState::Running)
                return false;
            // A forced rebuild is pending work too, otherwise render-on-demand can idle for
            // half a second holding an out-of-date swapchain. Zero framebuffers are excluded:
            // beginFrame skips those without rebuilding, so they would never clear the flag.
            return framebuffer_resize_deferred_ || framebuffer_resize_exact_after_interactive_ ||
                   (framebuffer_resized_ && framebuffer_width_ > 0 && framebuffer_height_ > 0);
        }
        [[nodiscard]] bool pendingSwapchainResizeReady() const;
        [[nodiscard]] double secondsUntilPendingSwapchainResizeReady() const;

        [[nodiscard]] bool presentBootstrapFrame(float r, float g, float b, float a);
        [[nodiscard]] std::string lastError() const {
            const std::lock_guard lock(last_error_mutex_);
            return last_error_;
        }
        // Preserve terminal errors crossing a renderer's legacy string-result boundary.
        void noteFailure(const std::exception& exception);

        // Typed terminal-renderer state polled by the frame state machine. Acquire
        // loads of the two 7B cause latches; DeviceLost dominates a bare quarantine.
        // Additive: never parse lastError() for state.
        [[nodiscard]] RendererTerminalState rendererTerminalState() const noexcept {
            return renderer_terminal_state(gpu_device_lost_.load(std::memory_order_acquire),
                                           gpu_wait_quarantined_.load(std::memory_order_acquire));
        }

        struct Frame {
            uint32_t image_index = 0;
            std::size_t frame_slot = 0;
            VkCommandBuffer command_buffer = VK_NULL_HANDLE;
            VkImage swapchain_image = VK_NULL_HANDLE;
            VkImageView swapchain_image_view = VK_NULL_HANDLE;
            VkImageView depth_stencil_image_view = VK_NULL_HANDLE;
            VkImage depth_stencil_image = VK_NULL_HANDLE;
            VkImageView sampled_depth_view = VK_NULL_HANDLE;
            VkExtent2D extent{};
        };

        struct WindowCapture {
            int width = 0;
            int height = 0;
            std::vector<std::uint8_t> rgba;
        };

#ifdef _WIN32
        using ExternalNativeHandle = void*;
        static constexpr ExternalNativeHandle kInvalidExternalNativeHandle = nullptr;
#else
        using ExternalNativeHandle = int;
        static constexpr ExternalNativeHandle kInvalidExternalNativeHandle = -1;
#endif

        struct ExternalImage {
            VkImage image = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            VkImageView view = VK_NULL_HANDLE;
            VkExtent2D extent{};
            VkFormat format = VK_FORMAT_UNDEFINED;
            VkDeviceSize allocation_size = 0;
            std::string diagnostic_scope;
            std::string diagnostic_label;
            ExternalNativeHandle native_handle = kInvalidExternalNativeHandle;
            // #1488: true only after census onCreate; fail-path destroy must not onDestroy.
            bool census_counted = false;
        };

        struct ExternalBuffer {
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            std::vector<VkDeviceMemory> memories;
            std::size_t bound_chunks = 0;
            // Offsets already sparse-bound into this VkBuffer. grow() inserts
            // per-region tails in the middle of ExportableBlock::chunks, so a
            // prefix count is not a bound set.
            std::vector<std::size_t> bound_chunk_offsets;
            VkDeviceAddress device_address = 0;
            VkDeviceSize size = 0;
            VkDeviceSize allocation_size = 0;
            std::string diagnostic_scope;
            std::string diagnostic_label;
            ExternalNativeHandle native_handle = kInvalidExternalNativeHandle;
            bool census_counted = false;
            bool sparse = false;
        };

        struct ExternalSemaphore {
            VkSemaphore semaphore = VK_NULL_HANDLE;
            std::uint64_t initial_value = 0;
            std::string diagnostic_scope;
            ExternalNativeHandle native_handle = kInvalidExternalNativeHandle;
            bool census_counted = false;
        };

        struct TimelinePoint {
            TimelinePoint(VkSemaphore semaphore, std::uint64_t value) noexcept
                : semaphore(semaphore),
                  value(value) {}

            VkSemaphore semaphore;
            std::uint64_t value;
        };

        struct ImmediateTransitionOptions {
            VkImageAspectFlags aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
            std::optional<TimelinePoint> wait;
            VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            std::optional<TimelinePoint> signal;

            [[nodiscard]] static ImmediateTransitionOptions waitOn(
                TimelinePoint point,
                VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) noexcept {
                return {
                    .aspect_mask = aspect,
                    .wait = point,
                    .wait_stage = stage,
                    .signal = std::nullopt,
                };
            }

            [[nodiscard]] static ImmediateTransitionOptions signalAt(
                TimelinePoint point,
                VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) noexcept {
                return {
                    .aspect_mask = aspect,
                    .wait = std::nullopt,
                    .wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    .signal = point,
                };
            }
        };

        // One image transition for transitionImageLayoutsImmediate (batched submit).
        struct ImmediateLayoutTransition {
            VkImage image = VK_NULL_HANDLE;
            VkImageLayout old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImageLayout new_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            ImmediateTransitionOptions options{};
        };

        [[nodiscard]] VkInstance instance() const { return instance_; }
        [[nodiscard]] VkPhysicalDevice physicalDevice() const { return physical_device_; }
        // Whether the instance or the device was created with this extension.
        [[nodiscard]] bool instanceExtensionEnabled(std::string_view name) const;
        [[nodiscard]] bool deviceExtensionEnabled(std::string_view name) const;
        [[nodiscard]] VkDevice device() const { return device_; }
        [[nodiscard]] VkQueue graphicsQueue() const { return graphics_queue_; }
        [[nodiscard]] uint32_t graphicsQueueFamily() const { return graphics_queue_family_; }
        [[nodiscard]] VmaAllocator allocator() const { return allocator_; }
        [[nodiscard]] std::size_t queryVmaUsedBytes(
            std::size_t additional_block_bytes = 0,
            std::size_t additional_allocation_bytes = 0) const;
        [[nodiscard]] VkPipelineCache pipelineCache() const { return pipeline_cache_; }
        // Persist the live cache without destroying it. Calls are serialized
        // with shutdown and other cache serialization calls.
        void flushPipelineCache();
        [[nodiscard]] VkFormat swapchainFormat() const { return swapchain_format_; }
        [[nodiscard]] VkFormat depthStencilFormat() const { return depth_stencil_format_; }
        [[nodiscard]] VkImageAspectFlags depthStencilAspectMask() const;
        [[nodiscard]] VkExtent2D framebufferExtent() const;
        [[nodiscard]] std::size_t framesInFlight() const { return kFramesInFlight; }
        [[nodiscard]] std::size_t currentFrameSlot() const { return frame_index_; }
        [[nodiscard]] bool externalMemoryInteropEnabled() const { return external_memory_interop_enabled_; }
        [[nodiscard]] bool externalSemaphoreInteropEnabled() const { return external_semaphore_interop_enabled_; }
        [[nodiscard]] VulkanImageBarrierTracker& imageBarriers() { return image_barriers_; }
        [[nodiscard]] PFN_vkCmdPushDescriptorSetKHR vkCmdPushDescriptorSet() const { return vk_cmd_push_descriptor_set_; }
        [[nodiscard]] bool hasHostImageCopy() const { return has_host_image_copy_; }
        [[nodiscard]] bool hasConditionalRendering() const { return has_conditional_rendering_; }
        [[nodiscard]] PFN_vkCmdBeginConditionalRenderingEXT vkCmdBeginConditionalRendering() const {
            return vk_cmd_begin_conditional_rendering_;
        }
        [[nodiscard]] PFN_vkCmdEndConditionalRenderingEXT vkCmdEndConditionalRendering() const {
            return vk_cmd_end_conditional_rendering_;
        }
        [[nodiscard]] bool hasFillModeNonSolid() const { return has_fill_mode_non_solid_; }
        [[nodiscard]] bool hasWideLines() const { return has_wide_lines_; }
        [[nodiscard]] float minLineWidth() const { return line_width_range_[0]; }
        [[nodiscard]] float maxLineWidth() const { return line_width_range_[1]; }
        // Optional dedicated async-compute queue. When hasDedicatedComputeQueue() is
        // true, computeQueue() / computeQueueFamily() are distinct from graphicsQueue();
        // otherwise they alias the graphics queue and submitting on either is equivalent.
        [[nodiscard]] VkQueue computeQueue() const { return compute_queue_; }
        [[nodiscard]] uint32_t computeQueueFamily() const { return compute_queue_family_; }
        [[nodiscard]] bool hasDedicatedComputeQueue() const { return has_dedicated_compute_queue_; }
        // Optional dedicated transfer/DMA queue for async image readbacks (#1574).
        // Prefer pure TRANSFER, else TRANSFER|COMPUTE without GRAPHICS. When absent,
        // transferQueue() is VK_NULL_HANDLE and readbacks fall back to graphics.
        [[nodiscard]] VkQueue transferQueue() const { return transfer_queue_; }
        [[nodiscard]] uint32_t transferQueueFamily() const { return transfer_queue_family_; }
        [[nodiscard]] bool hasDedicatedTransferQueue() const { return has_dedicated_transfer_queue_; }
        [[nodiscard]] const std::array<std::uint8_t, VK_UUID_SIZE>& deviceUUID() const { return device_uuid_; }
        [[nodiscard]] bool externalMemoryDedicatedAllocationEnabled() const {
            return external_memory_dedicated_allocation_enabled_;
        }

        template <typename VkHandle>
        void setDebugObjectName(VkObjectType object_type, VkHandle object, std::string_view name) const {
            setDebugObjectName(object_type, vulkanObjectHandle(object), name);
        }
        template <typename VkHandle, typename... Args>
        void setDebugObjectNamef(VkObjectType object_type,
                                 VkHandle object,
                                 std::format_string<Args...> format,
                                 Args&&... args) const {
            if (!debugObjectNamingEnabled() || object == VK_NULL_HANDLE) {
                return;
            }
            setDebugObjectName(object_type,
                               vulkanObjectHandle(object),
                               std::format(format, std::forward<Args>(args)...));
        }
        void setDebugObjectName(VkObjectType object_type, std::uint64_t object_handle, std::string_view name) const;
        [[nodiscard]] bool debugObjectNamingEnabled() const noexcept {
            return debug_utils_enabled_ && debug_name_writer_.enabled();
        }

        [[nodiscard]] LFS_VIS_API bool beginFrame(const VkClearValue& clear_value, Frame& frame);
        [[nodiscard]] LFS_VIS_API bool beginOffscreenFrame(VkExtent2D extent, const VkClearValue& clear_value, Frame& frame);
        LFS_VIS_API void discardOffscreenFrame();
        [[nodiscard]] bool validateOffscreenCapture(bool require_depth) const;
        [[nodiscard]] bool fitsOffscreenCaptureAttachments(VkExtent2D extent, std::uint64_t effect_scratch_bytes) const;
        // Dynamic rendering must be closed while external-image layout barriers
        // are recorded. These helpers bracket that interop window.
        [[nodiscard]] LFS_VIS_API bool finishActiveRendering(VkCommandBuffer command_buffer);
        [[nodiscard]] LFS_VIS_API bool restartActiveRendering(VkCommandBuffer command_buffer,
                                                              const Frame& frame);
        [[nodiscard]] LFS_VIS_API bool endFrame();
        [[nodiscard]] bool hasActiveFrame() const noexcept { return frame_active_; }
        [[nodiscard]] bool recordingOffscreenFrame() const noexcept { return offscreen_frame_; }
        void requestSceneCapture() noexcept {
            scene_capture_requested_.store(true, std::memory_order_release);
        }
        void cancelSceneCaptureRequest() noexcept {
            scene_capture_requested_.store(false, std::memory_order_release);
        }
        [[nodiscard]] bool sceneCaptureRequested() const noexcept {
            return scene_capture_requested_.load(std::memory_order_acquire);
        }
        [[nodiscard]] VkImageView sceneDepthSampleView(const Frame& frame);
        void copyComposedSceneColor(const Frame& frame, VkRect2D rect, VkImage destination);
        void transitionSceneDepthForSampling(const Frame& frame, bool sampling);
        [[nodiscard]] LFS_VIS_API bool recordSceneCapture(VkCommandBuffer command_buffer,
                                                          const Frame& frame);
        [[nodiscard]] LFS_VIS_API std::expected<WindowCapture, std::string> captureAndEndActiveFrameRgba(
            bool scene_before_overlays = false, bool keep_offscreen_targets = false);
        [[nodiscard]] bool waitForNextFrameSlot();
        [[nodiscard]] bool waitForCurrentFrameSlot();
        [[nodiscard]] LFS_VIS_API bool waitForSubmittedFrames();
        // Serial of the most recent graphics frame submission attempt (pre-incremented
        // before vkQueueSubmit; advances even if the submit fails).
        [[nodiscard]] std::uint64_t lastFrameSubmitSerial() const;
        // Serial of the most recent *successful* graphics frame vkQueueSubmit.
        // Used by interop layout-commit rollback when endFrame submit fails.
        [[nodiscard]] LFS_VIS_API std::uint64_t lastSuccessfulFrameSubmitSerial() const;
        // Immediate vkQueueSubmit count for the current GUI frame (proof counter for #1575).
        // Accounting starts at resetImmediateSubmitsThisFrame (prepareFrame) and is logged
        // at endFrame; beginFrame must not clear it because prepare runs first.
        void resetImmediateSubmitsThisFrame() noexcept { immediate_submits_this_frame_ = 0; }
        // Highest serial S such that every graphics submit with serial <= S has
        // retired. Non-blocking (vkGetFenceStatus); serial-0 slots ignored.
        // device_ null returns frame_submit_serial_ (everything retired).
        [[nodiscard]] std::uint64_t retiredFrameSubmitSerial() const;
        // Non-blocking host read of a timeline semaphore counter (vkGetSemaphoreCounterValue).
        // Returns false if device/semaphore invalid or the Vulkan call fails.
        [[nodiscard]] bool getTimelineSemaphoreCounterValue(VkSemaphore semaphore,
                                                            std::uint64_t& out_value) const;
        // Host-wait until every graphics submit with serial <= |serial| has
        // retired. Returns immediately if serial == 0, no device, or already
        // retired. Waits only the in_flight_ fences whose frame_submit_serials_
        // are non-zero and <= serial (2s timeout, waitAll). Swapchain image
        // aliases are the same fence objects as in_flight_ (endFrame), so they
        // are not listed separately. Same threading assumptions as
        // waitForSubmittedFrames (no extra locking).
        [[nodiscard]] bool waitForRetiredFrameSubmitSerial(std::uint64_t serial);
        [[nodiscard]] bool waitForImmediateSubmits();
        [[nodiscard]] LFS_VIS_API bool deviceWaitIdle();
        // Returns false if the wait was rejected (frame inactive / invalid edge);
        // endFrame will refuse submit when any wait fails. A requested value that
        // is already covered by a queued or submitted wait on the same semaphore
        // is treated as already satisfied (success, no extra submit wait). Callers
        // that commit layout optimistically must not do so on false.
        [[nodiscard]] LFS_VIS_API bool addFrameTimelineWait(
            VkSemaphore semaphore,
            std::uint64_t value,
            VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);

        [[nodiscard]] bool createExternalImage(VkExtent2D extent,
                                               VkFormat format,
                                               ExternalImage& out,
                                               std::string_view diagnostic_scope = "vulkan.external.image",
                                               std::string_view diagnostic_label = {});
        void destroyExternalImage(ExternalImage& image);
        [[nodiscard]] ExternalNativeHandle releaseExternalImageNativeHandle(ExternalImage& image) const;
        void destroyExternalBuffer(ExternalBuffer& buffer);
        // Import a foreign-allocated external memory handle (e.g. from CUDA's
        // cuMemExportToShareableHandle) into Vulkan. The exporter retains ownership
        // of the handle; this method dup()'s on Linux and the imported VkDeviceMemory
        // is released by destroyExternalBuffer. The returned ExternalBuffer's
        // native_handle stays kInvalidExternalNativeHandle (we are not the owner).
        // buffer_size is the logical VkBuffer span; exported_allocation_size is the
        // exact physical payload size recorded alongside the foreign handle.
        [[nodiscard]] bool importExternalBuffer(ExternalNativeHandle handle,
                                                VkDeviceSize buffer_size,
                                                VkDeviceSize exported_allocation_size,
                                                VkBufferUsageFlags usage,
                                                ExternalBuffer& out,
                                                std::string_view diagnostic_scope = "vulkan.external.imported_buffer",
                                                std::string_view diagnostic_label = {});
        [[nodiscard]] bool importExportableBlock(const lfs::core::ExportableBlock& block,
                                                 VkBufferUsageFlags usage,
                                                 ExternalBuffer& out,
                                                 std::string_view diagnostic_scope = "vulkan.external.imported_block",
                                                 std::string_view diagnostic_label = {});
        [[nodiscard]] bool bindNewChunks(ExternalBuffer& imported,
                                         const lfs::core::ExportableBlock& block);
        [[nodiscard]] bool sparseBindingEnabled() const { return sparse_binding_enabled_; }
        [[nodiscard]] bool bufferDeviceAddressEnabled() const { return buffer_device_address_enabled_; }
        [[nodiscard]] bool geometryShaderEnabled() const { return geometry_shader_enabled_; }
        [[nodiscard]] bool multiDrawIndirectEnabled() const { return multi_draw_indirect_enabled_; }
        [[nodiscard]] bool drawIndirectCountEnabled() const { return draw_indirect_count_enabled_; }
        [[nodiscard]] bool createExternalTimelineSemaphore(
            std::uint64_t initial_value,
            ExternalSemaphore& out,
            std::string_view diagnostic_scope = "vulkan.external.semaphore");
        void destroyExternalSemaphore(ExternalSemaphore& semaphore);
        [[nodiscard]] ExternalNativeHandle releaseExternalSemaphoreNativeHandle(ExternalSemaphore& semaphore) const;
        [[nodiscard]] static bool externalNativeHandleValid(ExternalNativeHandle handle);
        void closeExternalNativeHandle(ExternalNativeHandle& handle) const;
        [[nodiscard]] bool transitionImageLayoutImmediate(VkImage image,
                                                          VkImageLayout old_layout,
                                                          VkImageLayout new_layout,
                                                          const ImmediateTransitionOptions& options);
        // Coalesce N layout transitions into one command buffer and one vkQueueSubmit.
        // Empty span is a no-op success. Reuses immediate machinery (frame_active_ refuse,
        // timeline mono checks, drain/backlog, pending_immediate_submits_ bookkeeping).
        [[nodiscard]] bool transitionImageLayoutsImmediate(
            std::span<const ImmediateLayoutTransition> transitions);

    private:
        bool fail(std::string message,
                  std::source_location location = std::source_location::current());
        bool setVkFailure(std::string message, VkResult result,
                          std::source_location location = std::source_location::current());

        // Phase 7B: shared WaitContext for the six UI-frame bounded waits.
        [[nodiscard]] lfs::rendering::WaitContext makeWaitContext(std::string_view fingerprint);
        // Map fence/semaphore WaitOutcome → bool + last_error_. Soft Cancelled/Shutdown
        // clear last_error_ and return false; Quarantined/DeviceLost/other fail().
        // When set_framebuffer_resized_on_hard_error is true (image-fence site), only
        // hard Error results set framebuffer_resized_ (never Quarantined/soft).
        [[nodiscard]] LFS_VIS_API bool mapWaitOutcome(lfs::Result<lfs::rendering::WaitOutcome> result,
                                                      std::string_view op,
                                                      bool set_framebuffer_resized_on_hard_error = false);
        // Validation timeline waits (sites 5–6): every non-Ready path fails with detail.
        [[nodiscard]] bool mapValidationWaitOutcome(lfs::Result<lfs::rendering::WaitOutcome> result,
                                                    std::string_view detail_on_fail);

        struct QueueFamilies {
            std::optional<uint32_t> graphics;
            std::optional<uint32_t> present;
            std::optional<uint32_t> async_compute; // optional dedicated compute family
            // Optional transfer family: pure TRANSFER preferred, else TRANSFER|COMPUTE
            // without GRAPHICS (#1574).
            std::optional<uint32_t> transfer;
            [[nodiscard]] bool complete() const { return graphics.has_value() && present.has_value(); }
        };

        struct SwapchainSupport {
            VkSurfaceCapabilitiesKHR capabilities{};
            std::vector<VkSurfaceFormatKHR> formats;
            std::vector<VkPresentModeKHR> present_modes;
        };

        struct FrameTimelineWait {
            VkSemaphore semaphore = VK_NULL_HANDLE;
            std::uint64_t value = 0;
            VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        };

        struct DepthStencilResource {
            VkImage image = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkImageView view = VK_NULL_HANDLE;
            VkImageView depth_sample_view = VK_NULL_HANDLE;
        };
        bool depth_sampling_supported_ = false;

        bool createInstance();
        bool createSurface(SDL_Window* window);
        bool pickPhysicalDevice();
        bool createDevice();
        bool createAllocator();
        bool createSwapchain(int framebuffer_width, int framebuffer_height,
                             VkSwapchainKHR old_swapchain = VK_NULL_HANDLE);
        bool createImageViews();
        bool createDepthStencilResources();
        bool prepareOffscreenTargets(VkExtent2D extent);
        void destroyOffscreenTargets();
        void beginFrameRendering(const Frame& frame, const VkClearValue* clear_value);
        bool createCommandPool();
        bool createCommandBuffers();
        bool createSyncObjects();
        void resetFrameTimelineWaits();
        bool replaceFrameFenceSignaled(std::size_t frame_slot);
        bool createDebugMessenger();
        bool createPipelineCache();
        bool recreateSwapchain();
        void deferSwapchainResizeRecreate(bool requires_recreate = true,
                                          std::optional<bool> allow_headroom = std::nullopt);
        void requireSwapchainRecreateAfterOutOfDate();
        [[nodiscard]] bool promoteDeferredSwapchainResizeIfSettled();
        [[nodiscard]] bool framebufferFitsSwapchainExtent() const;
        [[nodiscard]] bool framebufferResizeRequiresSwapchainRecreate() const;

        void destroyDebugMessenger();
        void destroyAllocator();
        void saveAndDestroyPipelineCache();
        void savePipelineCacheLocked(bool async);
        void destroySwapchain();
        [[nodiscard]] bool waitForFrameFences();

        template <typename VkHandle>
        [[nodiscard]] static std::uint64_t vulkanObjectHandle(VkHandle object) {
            if constexpr (std::is_pointer_v<VkHandle>) {
                return reinterpret_cast<std::uint64_t>(object);
            } else {
                return static_cast<std::uint64_t>(object);
            }
        }

        [[nodiscard]] QueueFamilies findQueueFamilies(VkPhysicalDevice device) const;
        [[nodiscard]] bool deviceSupportsSwapchain(VkPhysicalDevice device) const;
        [[nodiscard]] SwapchainSupport querySwapchainSupport(VkPhysicalDevice device) const;
        [[nodiscard]] VkSurfaceFormatKHR chooseSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& formats) const;
        [[nodiscard]] VkPresentModeKHR choosePresentMode(const std::vector<VkPresentModeKHR>& modes) const;
        [[nodiscard]] std::optional<VkSurfacePresentScalingCapabilitiesEXT>
        queryPresentScalingCapabilities(VkPresentModeKHR present_mode) const;
        struct SwapchainExtentChoice {
            VkExtent2D extent;
            bool present_scaling;
        };
        [[nodiscard]] SwapchainExtentChoice chooseResizeSwapchainExtent(const VkSurfaceCapabilitiesKHR& capabilities,
                                                                        VkPresentModeKHR present_mode,
                                                                        int width, int height,
                                                                        bool allow_headroom) const;
        [[nodiscard]] VkExtent2D chooseSwapchainExtent(const VkSurfaceCapabilitiesKHR& capabilities,
                                                       int framebuffer_width,
                                                       int framebuffer_height,
                                                       bool add_resize_headroom,
                                                       const VkSurfacePresentScalingCapabilitiesEXT* scaling_capabilities) const;
        [[nodiscard]] VkFormat chooseDepthStencilFormat() const;
        [[nodiscard]] uint32_t findMemoryType(uint32_t type_filter, VkMemoryPropertyFlags properties) const;
        [[nodiscard]] std::string makeAllocationDiagnosticLabel(std::string_view label);
        void setLastError(std::string message);
        void clearLastError();
        void destroyExternalBufferLocked(ExternalBuffer& buffer);
        [[nodiscard]] bool importExternalBufferLocked(ExternalNativeHandle handle,
                                                      VkDeviceSize buffer_size,
                                                      VkDeviceSize exported_allocation_size,
                                                      VkBufferUsageFlags usage,
                                                      ExternalBuffer& out,
                                                      std::string_view diagnostic_scope,
                                                      std::string_view diagnostic_label);
        [[nodiscard]] bool importExportableBlockLocked(const lfs::core::ExportableBlock& block,
                                                       VkBufferUsageFlags usage,
                                                       ExternalBuffer& out,
                                                       std::string_view diagnostic_scope,
                                                       std::string_view diagnostic_label);
        [[nodiscard]] bool bindNewChunksLocked(ExternalBuffer& imported,
                                               const lfs::core::ExportableBlock& block,
                                               bool* bind_in_flight = nullptr);
        VkInstance instance_ = VK_NULL_HANDLE;
        VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
        VkSurfaceKHR surface_ = VK_NULL_HANDLE;
        bool owns_scene_runtimes_ = true;
        bool transparent_surface_ = false;
        VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
        std::array<std::uint8_t, VK_UUID_SIZE> device_uuid_{};
        VkDevice device_ = VK_NULL_HANDLE;
        VmaAllocator allocator_ = VK_NULL_HANDLE;
        VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
        std::mutex pipeline_cache_mutex_;
        std::size_t saved_pipeline_cache_hash_ = 0;
        std::future<void> pipeline_cache_save_future_;
        VkQueue graphics_queue_ = VK_NULL_HANDLE;
        VkQueue present_queue_ = VK_NULL_HANDLE;
        uint32_t graphics_queue_family_ = 0;
        uint32_t present_queue_family_ = 0;
        VkQueue compute_queue_ = VK_NULL_HANDLE;
        uint32_t compute_queue_family_ = 0;
        bool has_dedicated_compute_queue_ = false;
        VkQueue transfer_queue_ = VK_NULL_HANDLE;
        uint32_t transfer_queue_family_ = 0;
        bool has_dedicated_transfer_queue_ = false;

        VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
        VkFormat swapchain_format_ = VK_FORMAT_UNDEFINED;
        bool has_hdr_ = false;
        VkExtent2D swapchain_extent_{};
        VkImageUsageFlags swapchain_image_usage_ = 0;
        uint32_t min_image_count_ = 2;
        std::vector<VkImage> swapchain_images_;
        std::vector<VkImageView> swapchain_image_views_;
        std::size_t swapchain_estimated_bytes_ = 0;
        // Bumped once per createSwapchain; keys swapchain + depth registrations and
        // their transitions against VulkanImageBarrierTracker (epic #1496 / #1478).
        std::uint64_t swapchain_epoch_ = 0;
        VulkanImageBarrierTracker image_barriers_;
        GpuObjectCensus gpu_object_census_;
        VkFormat depth_stencil_format_ = VK_FORMAT_UNDEFINED;
        std::vector<DepthStencilResource> depth_stencil_resources_;

        // Two frame slots keep resize/input processing from blocking on the
        // previous present's image-availability fence while remaining shallow
        // enough to avoid the latency of a deep render queue.
        static constexpr std::size_t kFramesInFlight = 2;
        std::array<VkCommandPool, kFramesInFlight> command_pools_{};
        std::array<VkCommandBuffer, kFramesInFlight> command_buffers_{};
        VkCommandPool immediate_command_pool_ = VK_NULL_HANDLE;
        // Async cleanup queue for transitionImageLayoutImmediate. The function
        // used to vkWaitForFences synchronously after submit (3-9ms/frame on
        // the CUDA→Vulkan handoff path because it also blocked CPU on the
        // CUDA-signaled semaphore via vkWaitSemaphores). Now we fire-and-
        // forget: submit, push (cmd, fence) here, drain on next call.
        struct PendingImmediateSubmit {
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            VkFence fence = VK_NULL_HANDLE;
        };
        std::vector<PendingImmediateSubmit> pending_immediate_submits_;
        [[nodiscard]] bool drainCompletedImmediateSubmits();
        std::vector<FrameTimelineWait> frame_timeline_waits_;
        bool frame_timeline_waits_valid_ = true;
        std::mutex timeline_value_tracker_mutex_;
        std::unordered_map<VkSemaphore, lfs::rendering::FrameTimelineWaitCursor>
            frame_timeline_wait_cursors_;
        std::unordered_map<VkSemaphore, std::uint64_t> last_immediate_timeline_wait_values_;
        std::unordered_map<VkSemaphore, std::uint64_t> last_immediate_timeline_signal_values_;
        // image_available_ is sized to swapchain image count (not framesInFlight). We must
        // pass a fresh semaphore to each vkAcquireNextImageKHR — reusing one before its
        // signal has been consumed by submit is undefined per spec. Rotation is independent
        // of frame slot (next_acquire_index_) and the index used for an acquire is stashed
        // in active_acquire_index_ so endFrame's submit waits on the same semaphore.
        std::vector<VkSemaphore> image_available_;
        std::size_t next_acquire_index_ = 0;
        std::size_t active_acquire_index_ = 0;
        // Presentation waits are owned per swapchain image. Frame-slot indexing can re-signal a
        // binary semaphore while an earlier vkQueuePresentKHR wait is still pending whenever the
        // swapchain has more images than frames in flight.
        std::vector<VkSemaphore> render_finished_;
        std::array<VkFence, kFramesInFlight> in_flight_{};
        std::array<std::uint64_t, kFramesInFlight> frame_submit_serials_{};
        std::uint64_t frame_submit_serial_ = 0;
        // Advanced only after a successful endFrame vkQueueSubmit (#1575 layout rollback).
        std::uint64_t last_successful_frame_submit_serial_ = 0;
        // Reset at interop prepareFrame start; incremented on each successful immediate submit.
        std::uint32_t immediate_submits_this_frame_ = 0;
        std::vector<VkFence> swapchain_images_in_flight_;

        bool framebuffer_resized_ = false;
        bool framebuffer_resize_deferred_ = false;
        bool framebuffer_resize_requires_recreate_ = false;
        bool framebuffer_resize_allow_headroom_ = false;
        bool framebuffer_resize_exact_after_interactive_ = false;
        bool swapchain_extent_fixed_to_surface_ = false;
        std::chrono::steady_clock::time_point manual_resize_prepare_until_{};
        std::chrono::steady_clock::time_point framebuffer_resize_last_change_{};
        std::chrono::steady_clock::time_point framebuffer_resize_last_recreate_{};
        bool frame_active_ = false;
        bool offscreen_frame_ = false;
        Frame offscreen_target_{};
        VmaAllocation offscreen_color_allocation_ = VK_NULL_HANDLE;
        VmaAllocation offscreen_depth_allocation_ = VK_NULL_HANDLE;
        std::uint64_t offscreen_last_submit_ = 0;
        bool frame_rendering_active_ = false;
        std::atomic_bool scene_capture_requested_{false};
        struct SceneCaptureStaging {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkExtent2D extent{};
            std::uint32_t image_index = 0;
        } scene_capture_staging_;
        void destroySceneCaptureStaging();
        std::array<SceneCaptureStaging, kFramesInFlight> capture_waiting_for_fence_{};
        void retireCaptureStaging(std::size_t frame_slot);
        bool frame_suboptimal_ = false;
        // Phase 7B: owner quarantine latch (10 s policy) shared by the six UI waits.
        std::atomic<bool> gpu_wait_quarantined_{false};
        // Phase 8 P3: second cause latch — set only at the three DeviceLost sites so
        // rendererTerminalState() distinguishes a lost device from a bare stall.
        std::atomic<bool> terminal_failure_reported_{false};
        std::atomic<bool> gpu_device_lost_{false};
        // Phase 7B AMB-B3: set at shutdown() entry so mid-teardown waits yield Shutdown.
        std::atomic<bool> context_shutdown_started_{false};
        bool debug_utils_enabled_ = false;
        bool validation_enabled_ = false;
        bool validation_errors_fatal_ = false;
        bool instance_external_memory_capabilities_enabled_ = false;
        bool instance_external_semaphore_capabilities_enabled_ = false;
        bool instance_surface_maintenance_enabled_ = false;
        bool external_memory_interop_enabled_ = false;
        bool external_semaphore_interop_enabled_ = false;
        bool external_memory_dedicated_allocation_enabled_ = false;
        bool sparse_binding_enabled_ = false;
        bool buffer_device_address_enabled_ = false;
        bool geometry_shader_enabled_ = false;
        bool multi_draw_indirect_enabled_ = false;
        bool draw_indirect_count_enabled_ = false;
        std::mutex graphics_queue_mutex_;
        std::shared_mutex device_queue_access_mutex_;
        mutable std::shared_mutex external_resource_mutex_;
        VulkanDeviceHooks device_hooks_;
        std::vector<std::string> instance_extensions_;
        std::vector<std::string> device_extensions_;
        bool swapchain_maintenance1_enabled_ = false;
        bool swapchain_present_scaling_enabled_ = false;
        bool memory_budget_enabled_ = false;
        bool has_push_descriptor_ = false;
        bool has_conditional_rendering_ = false;
        bool has_host_image_copy_ = false;
        bool has_fill_mode_non_solid_ = false;
        bool has_wide_lines_ = false;
        std::array<float, 2> line_width_range_{1.0f, 1.0f};
        mutable std::mutex debug_name_mutex_;
        lfs::rendering::VulkanDebugNameWriter debug_name_writer_;
        struct DeferredInFlightExternalBuffer {
            VkBuffer buffer = VK_NULL_HANDLE;
            std::vector<VkDeviceMemory> memories;
            VkFence fence = VK_NULL_HANDLE;
        };
        std::mutex deferred_external_buffers_mutex_;
        std::vector<DeferredInFlightExternalBuffer> deferred_external_buffers_;
        PFN_vkCmdPushDescriptorSetKHR vk_cmd_push_descriptor_set_ = nullptr;
        PFN_vkCmdBeginConditionalRenderingEXT vk_cmd_begin_conditional_rendering_ = nullptr;
        PFN_vkCmdEndConditionalRenderingEXT vk_cmd_end_conditional_rendering_ = nullptr;
        uint32_t active_image_index_ = 0;
        std::size_t frame_index_ = 0;
        std::size_t active_frame_index_ = 0;
        int framebuffer_width_ = 0;
        int framebuffer_height_ = 0;
        std::atomic<std::uint64_t> allocation_diagnostic_serial_{0};

        mutable std::mutex last_error_mutex_;
        std::string last_error_;
    };

} // namespace lfs::vis
