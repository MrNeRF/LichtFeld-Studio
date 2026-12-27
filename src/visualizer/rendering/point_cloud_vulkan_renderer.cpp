/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "point_cloud_vulkan_renderer.hpp"

#include "core/crop_polygon.hpp"
#include "core/cuda/point_cloud_prep.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "python/python_runtime.hpp"
#include "rendering/cuda_vulkan_interop.hpp"
#include "rendering/output_slot_ring.hpp"
#include "rendering/vulkan_wait.hpp"
#include "vulkan_external_tensor.hpp"
#include "window/vulkan_result.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <glm/gtc/type_ptr.hpp>
#include <mutex>
#include <source_location>
#include <stop_token>
#include <utility>
#include <vk_mem_alloc.h>

#include "viewport/point_cloud.frag.spv.h"
#include "viewport/point_cloud.vert.spv.h"
#include "viewport/point_cloud_cull.comp.spv.h"
#include "viewport/point_cloud_fast.frag.spv.h"

namespace lfs::vis {

    namespace {

        constexpr VkFormat kColorFormat = VK_FORMAT_R8G8B8A8_UNORM;
        constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;
        constexpr std::size_t kSlotCount = 3;
        constexpr std::size_t kPlaceholderSize = 16;
        constexpr std::uint32_t kBindingModelTransforms = 0;
        constexpr std::uint32_t kBindingTransformIndices = 1;
        constexpr std::uint32_t kBindingVisibility = 2;
        constexpr std::uint32_t kBindingSelectionMask = 3;
        constexpr std::uint32_t kBindingPreviewSelectionMask = 4;
        constexpr std::uint32_t kBindingSelectionColors = 5;
        constexpr std::uint32_t kBindingDeletedMask = 6;
        constexpr std::uint32_t kBindingCropPolygon = 7;
        constexpr std::uint32_t kBindingPointOrder = 8;
        constexpr std::uint32_t kBindingViewVolume = 9;
        constexpr std::uint32_t kDescriptorBindingCount = 10;

        constexpr std::uint32_t kCullBindingChunks = 0;
        constexpr std::uint32_t kCullBindingTransforms = 1;
        constexpr std::uint32_t kCullBindingVisibility = 2;
        constexpr std::uint32_t kCullBindingFastDraws = 3;
        constexpr std::uint32_t kCullBindingDiskDraws = 4;
        constexpr std::uint32_t kCullBindingDrawCounts = 5;
        constexpr std::uint32_t kCullBindingViewVolume = 6;
        constexpr std::uint32_t kCullBindingCount = 7;

        // Phase 7C-P2: point-cloud is the ResetPreWaitReplacement row only.
        constexpr lfs::rendering::SubmissionFencePolicy kPointCloudFencePolicy =
            lfs::rendering::SubmissionFencePolicy::ResetPreWaitReplacement;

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

        // Push constants exactly mirror the layout in point_cloud.vert.
        // Packed to 256 bytes (the Vulkan portable upper bound). Counts/flags
        // are bitpacked into a single ivec4 to save 16 bytes vs. an int-per-flag
        // layout that would push us to 272 bytes.
        enum FlagBits : int {
            kFlagHasCrop = 1 << 0,
            kFlagCropInverse = 1 << 1,
            kFlagCropDesaturate = 1 << 2,
            kFlagOrthographic = 1 << 3,
            kFlagHasIndices = 1 << 4,
            kFlagHasSelection = 1 << 5,
            kFlagHasPreviewSelection = 1 << 6,
            kFlagPreviewSelectionAdditive = 1 << 7,
            kFlagDepthViewGrayscale = 1 << 8,
            kFlagHasDeletedMask = 1 << 9,
            kFlagCropEllipsoid = 1 << 10,
            kFlagEquirectangular = 1 << 11,
            kFlagCropPolygon = 1 << 12,
            kFlagHasPointOrder = 1 << 13,
            kFlagDisableLod = 1 << 14,
            kFlagCompactIndirect = 1 << 15,
            kFlagViewVolume = 1 << 16,
            kFlagViewVolumeCull = 1 << 17,
        };
        struct PushConstants {
            float view_proj[16];        // 64
            float view[16];             // 64
            float crop_to_local[16];    // 64
            float crop_min[4];          // 16
            float crop_max[4];          // 16
            float voxel_focal_ortho[4]; // 16
            int counts[4]{};            // 16: x=n_transforms, y=n_visibility, z=flags, w=max_point_size
        };
        static_assert(sizeof(PushConstants) == 256,
                      "Push constants must fit Vulkan's portable upper bound");

        // The push constants are full, so the depth filter box lives in its own
        // storage buffer: six vec4 mirroring view_volume[] in point_cloud.vert
        // and point_cloud_cull.comp.
        struct ViewVolumeGpu {
            float to_local[16]; // world -> box, column-major
            float min[4];       // xyz = min, w unused
            float max[4];       // xyz = max, w unused
        };
        static_assert(sizeof(ViewVolumeGpu) == 6 * 4 * sizeof(float));

        [[nodiscard]] std::uint64_t nextManagedBufferGeneration() noexcept {
            static std::atomic<std::uint64_t> counter{1};
            return counter.fetch_add(1, std::memory_order_relaxed);
        }

        struct ManagedBuffer {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkDeviceSize size = 0;
            VkBufferUsageFlags usage = 0;
            std::uint64_t generation = 0;
            std::string vram_scope;
            std::string vram_label;

            ManagedBuffer() = default;
            ManagedBuffer(const ManagedBuffer&) = delete;
            ManagedBuffer& operator=(const ManagedBuffer&) = delete;
            ManagedBuffer(ManagedBuffer&& other) noexcept { *this = std::move(other); }
            ManagedBuffer& operator=(ManagedBuffer&& other) noexcept {
                if (this != &other) {
                    buffer = std::exchange(other.buffer, VK_NULL_HANDLE);
                    allocation = std::exchange(other.allocation, VK_NULL_HANDLE);
                    size = std::exchange(other.size, 0);
                    usage = std::exchange(other.usage, 0);
                    generation = std::exchange(other.generation, 0);
                    vram_scope = std::move(other.vram_scope);
                    vram_label = std::move(other.vram_label);
                }
                return *this;
            }
        };

        // A per-point input. `shared` is memory CUDA writes and Vulkan reads, so a
        // refresh is a device copy instead of a host round trip; `staged` is the
        // host-staged fallback. At most one of them is live.
        struct PointBuffer {
            lfs::core::Tensor shared;
            ManagedBuffer staged;
        };

        struct DescriptorBinding {
            VkDescriptorBufferInfo info{};
            std::uint64_t generation = 0;
        };

        [[nodiscard]] DescriptorBinding managedBinding(const ManagedBuffer& buf,
                                                       const VkDeviceSize range = VK_WHOLE_SIZE) {
            return {{buf.buffer, 0, range}, buf.generation};
        }

        [[nodiscard]] DescriptorBinding bindingWithGen(const PointBuffer& input) {
            if (input.shared.is_valid()) {
                const auto storage = std::static_pointer_cast<VulkanExternalTensorStorage>(
                    input.shared.external_storage_owner());
                return {{storage->vkBuffer(), storage->vkOffset(), storage->bytes()},
                        storage->vkBufferGeneration()};
            }
            return {{input.staged.buffer, 0, input.staged.size}, input.staged.generation};
        }

        [[nodiscard]] VkDescriptorBufferInfo binding(const PointBuffer& input) {
            return bindingWithGen(input).info;
        }

        void destroyBuffer(VmaAllocator allocator, ManagedBuffer& buf) {
            if (!buf.vram_scope.empty() && !buf.vram_label.empty()) {
                lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(buf.vram_scope, buf.vram_label, 0);
            }
            if (buf.buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator, buf.buffer, buf.allocation);
            }
            buf = {};
        }

        bool createDeviceBuffer(VmaAllocator allocator, VkDeviceSize size,
                                VkBufferUsageFlags usage, ManagedBuffer& out,
                                std::string_view vram_scope = "vulkan.point_cloud.buffer",
                                std::string_view vram_label = {}) {
            destroyBuffer(allocator, out);
            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = std::max<VkDeviceSize>(size, kPlaceholderSize);
            bi.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

            VmaAllocationInfo allocation_info{};
            const VkResult r = vmaCreateBuffer(allocator, &bi, &ai,
                                               &out.buffer, &out.allocation, &allocation_info);
            if (r != VK_SUCCESS) {
                LOG_ERROR("Vulkan: {}",
                          formatVkCheckFailure(
                              "vmaCreateBuffer(allocator, &bi, &ai, &out.buffer, &out.allocation, &allocation_info)",
                              r,
                              std::format("Point-cloud device-buffer allocation failed (allocator={:#x}, requested_size={}, allocated_size={}, usage={:#x}, label='{}')",
                                          reinterpret_cast<std::uintptr_t>(allocator),
                                          size,
                                          bi.size,
                                          static_cast<std::uint32_t>(bi.usage),
                                          vram_label),
                              __FILE__,
                              __LINE__));
                out = {};
                return false;
            }
            out.size = bi.size;
            out.usage = bi.usage;
            out.generation = nextManagedBufferGeneration();
            out.vram_scope = std::string(vram_scope);
            out.vram_label = vram_label.empty()
                                 ? std::format("buffer.{}B", static_cast<std::size_t>(bi.size))
                                 : std::string(vram_label);
            vmaSetAllocationName(allocator, out.allocation, out.vram_label.c_str());
            lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                out.vram_scope,
                out.vram_label,
                static_cast<std::size_t>(allocation_info.size));
            return true;
        }

        struct ScopedStagingBuffer {
            VmaAllocator allocator = VK_NULL_HANDLE;
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VmaAllocationInfo allocation_info{};
            std::string vram_scope;
            std::string vram_label;

            ScopedStagingBuffer() = default;
            ScopedStagingBuffer(const ScopedStagingBuffer&) = delete;
            ScopedStagingBuffer& operator=(const ScopedStagingBuffer&) = delete;
            ScopedStagingBuffer(ScopedStagingBuffer&&) = delete;
            ScopedStagingBuffer& operator=(ScopedStagingBuffer&&) = delete;

            ~ScopedStagingBuffer() {
                if (allocator != VK_NULL_HANDLE && buffer != VK_NULL_HANDLE) {
                    if (!vram_scope.empty() && !vram_label.empty()) {
                        lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                            vram_scope,
                            vram_label,
                            0);
                    }
                    vmaDestroyBuffer(allocator, buffer, allocation);
                }
            }
        };

        bool stageBufferUpload(VmaAllocator allocator,
                               VkCommandBuffer cb,
                               const void* src,
                               VkDeviceSize bytes,
                               ManagedBuffer& dst,
                               ManagedBuffer& staging_scratch) {
            if (allocator == VK_NULL_HANDLE || cb == VK_NULL_HANDLE || src == nullptr ||
                bytes == 0 || dst.buffer == VK_NULL_HANDLE || bytes > dst.size) {
                return logVkFailure(std::format(
                    "Point-cloud staging upload requires live handles and a copy range within the destination allocation (allocator={:#x}, command_buffer={:#x}, source={:#x}, copy_size={}, destination_buffer={:#x}, destination_size={}) ({}:{})",
                    reinterpret_cast<std::uintptr_t>(allocator),
                    vkHandleValue(cb),
                    reinterpret_cast<std::uintptr_t>(src),
                    bytes,
                    vkHandleValue(dst.buffer),
                    dst.size,
                    __FILE__,
                    __LINE__));
            }
            destroyBuffer(allocator, staging_scratch);
            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = bytes;
            bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                       VMA_ALLOCATION_CREATE_MAPPED_BIT;
            VmaAllocationInfo info{};
            const VkResult create_result =
                vmaCreateBuffer(allocator,
                                &bi,
                                &ai,
                                &staging_scratch.buffer,
                                &staging_scratch.allocation,
                                &info);
            if (create_result != VK_SUCCESS) {
                LOG_ERROR("Vulkan: {}",
                          formatVkCheckFailure(
                              "vmaCreateBuffer(allocator, &bi, &ai, &staging_scratch.buffer, &staging_scratch.allocation, &info)",
                              create_result,
                              std::format("Point-cloud staging-buffer allocation failed (allocator={:#x}, requested_size={}, destination_buffer={:#x}, destination_size={})",
                                          reinterpret_cast<std::uintptr_t>(allocator),
                                          bytes,
                                          vkHandleValue(dst.buffer),
                                          dst.size),
                              __FILE__,
                              __LINE__));
                staging_scratch = {};
                return false;
            }
            staging_scratch.size = bytes;
            staging_scratch.usage = bi.usage;
            if (info.pMappedData == nullptr) {
                LOG_ERROR("Point-cloud staging allocation is not mapped after requesting mapped memory (allocator={:#x}, allocation={:#x}, buffer={:#x}, requested_size={}, mapped={:#x}) ({}:{})",
                          reinterpret_cast<std::uintptr_t>(allocator),
                          reinterpret_cast<std::uintptr_t>(staging_scratch.allocation),
                          vkHandleValue(staging_scratch.buffer),
                          bytes,
                          reinterpret_cast<std::uintptr_t>(info.pMappedData),
                          __FILE__,
                          __LINE__);
                destroyBuffer(allocator, staging_scratch);
                return false;
            }
            std::memcpy(info.pMappedData, src, bytes);
            const VkResult flush_result =
                vmaFlushAllocation(allocator, staging_scratch.allocation, 0, bytes);
            if (flush_result != VK_SUCCESS) {
                LOG_ERROR("Vulkan: {}",
                          formatVkCheckFailure(
                              "vmaFlushAllocation(allocator, staging_scratch.allocation, 0, bytes)",
                              flush_result,
                              std::format("Point-cloud staging flush failed (allocator={:#x}, allocation={:#x}, buffer={:#x}, offset=0, flush_size={}, capacity={})",
                                          reinterpret_cast<std::uintptr_t>(allocator),
                                          reinterpret_cast<std::uintptr_t>(staging_scratch.allocation),
                                          vkHandleValue(staging_scratch.buffer),
                                          bytes,
                                          staging_scratch.size),
                              __FILE__,
                              __LINE__));
                destroyBuffer(allocator, staging_scratch);
                return false;
            }

            VkBufferCopy region{};
            region.size = bytes;
            vkCmdCopyBuffer(cb, staging_scratch.buffer, dst.buffer, 1, &region);
            return true;
        }

        void writePushConstants(PushConstants& pc, const PointCloudVulkanRenderer::RenderRequest& req,
                                int max_point_size, int n_transforms, int n_visibility,
                                bool has_transform_indices, bool has_selection,
                                bool has_preview_selection, bool has_deleted_mask, bool has_polygon,
                                bool has_point_order = false) {
            std::memcpy(pc.view_proj, glm::value_ptr(req.view_projection), sizeof(pc.view_proj));
            if (req.equirectangular) {
                // Panorama XY comes from angles in view space. Project radial
                // distance with the existing depth projection so readback keeps
                // the same depth encoding for both cold and cached samples.
                const glm::mat4 projection = req.view_projection * glm::inverse(req.view);
                std::memcpy(pc.view_proj, glm::value_ptr(projection), sizeof(pc.view_proj));
            }
            std::memcpy(pc.view, glm::value_ptr(req.view), sizeof(pc.view));

            // The polygon's vertices live in its storage buffer; crop_min carries (half depth, count).
            const bool crop_is_polygon = !req.crop && !req.crop_ellipsoid && has_polygon;
            const bool has_crop = req.crop.has_value() || req.crop_ellipsoid.has_value() || crop_is_polygon;
            const bool crop_is_ellipsoid = req.crop_ellipsoid.has_value();
            const glm::mat4 crop_to_local = crop_is_ellipsoid ? req.crop_ellipsoid->to_local
                                            : crop_is_polygon ? req.crop_polygon->to_local
                                                              : (req.crop ? req.crop->to_local : glm::mat4(1.0f));
            std::memcpy(pc.crop_to_local, glm::value_ptr(crop_to_local), sizeof(pc.crop_to_local));

            const glm::vec3 crop_min =
                crop_is_ellipsoid ? req.crop_ellipsoid->radii
                : crop_is_polygon ? glm::vec3(req.crop_polygon->half_depth,
                                              static_cast<float>(req.crop_polygon->vertices.size()), 0.0f)
                                  : (req.crop ? req.crop->min : glm::vec3(0.0f));
            const glm::vec3 crop_max = req.crop ? req.crop->max : glm::vec3(0.0f);
            pc.crop_min[0] = crop_min.x;
            pc.crop_min[1] = crop_min.y;
            pc.crop_min[2] = crop_min.z;
            pc.crop_min[3] = req.depth_view_min;
            pc.crop_max[0] = crop_max.x;
            pc.crop_max[1] = crop_max.y;
            pc.crop_max[2] = crop_max.z;
            pc.crop_max[3] = req.depth_view_max;

            const float voxel = req.voxel_size * req.scaling_modifier;
            // ortho_scale is already pixels per world unit, resolved like the projection.
            const float ortho_pixels_per_world = lfs::rendering::sanitizeRasterOrthoScale(req.ortho_scale);
            pc.voxel_focal_ortho[0] = voxel;
            pc.voxel_focal_ortho[1] = req.focal_y;
            pc.voxel_focal_ortho[2] = ortho_pixels_per_world;
            pc.voxel_focal_ortho[3] = req.depth_view ? 1.0f : 0.0f;

            int flags = 0;
            if (has_crop) {
                flags |= kFlagHasCrop;
                const bool inverse = crop_is_ellipsoid ? req.crop_ellipsoid->inverse
                                     : crop_is_polygon ? req.crop_polygon->inverse
                                                       : req.crop->inverse;
                const bool desaturate = crop_is_ellipsoid ? req.crop_ellipsoid->desaturate
                                        : crop_is_polygon ? req.crop_polygon->desaturate
                                                          : req.crop->desaturate;
                if (inverse)
                    flags |= kFlagCropInverse;
                if (desaturate)
                    flags |= kFlagCropDesaturate;
                if (crop_is_ellipsoid)
                    flags |= kFlagCropEllipsoid;
                if (crop_is_polygon)
                    flags |= kFlagCropPolygon;
            }
            if (req.orthographic) {
                flags |= kFlagOrthographic;
            }
            if (req.equirectangular) {
                flags |= kFlagEquirectangular;
            }
            if (has_transform_indices) {
                flags |= kFlagHasIndices;
            }
            if (has_selection) {
                flags |= kFlagHasSelection;
            }
            if (has_preview_selection) {
                flags |= kFlagHasPreviewSelection;
                if (req.preview_selection_additive) {
                    flags |= kFlagPreviewSelectionAdditive;
                }
            }
            if (has_deleted_mask) {
                flags |= kFlagHasDeletedMask;
            }
            if (req.depth_visualization_mode == lfs::rendering::DepthVisualizationMode::Grayscale) {
                flags |= kFlagDepthViewGrayscale;
            }
            if (has_point_order) {
                flags |= kFlagHasPointOrder;
            }
            if (req.disable_lod) {
                flags |= kFlagDisableLod;
            }
            if (req.view_volume) {
                flags |= kFlagViewVolume;
                if (req.view_volume->cull_outside) {
                    flags |= kFlagViewVolumeCull;
                }
            }
            pc.counts[0] = n_transforms;
            pc.counts[1] = n_visibility;
            pc.counts[2] = flags;
            pc.counts[3] = max_point_size;
        }

        // A drawable polygon crop: 3 to 64 outline vertices.
        [[nodiscard]] bool hasCropPolygon(const PointCloudVulkanRenderer::RenderRequest& req) {
            return req.crop_polygon && req.crop_polygon->vertices.size() >= lfs::core::crop_polygon::kMinVertices &&
                   req.crop_polygon->vertices.size() <= lfs::core::crop_polygon::kMaxVertices;
        }

        [[nodiscard]] ViewVolumeGpu makeViewVolumeGpu(const PointCloudVulkanRenderer::ViewVolume& volume) {
            ViewVolumeGpu gpu{};
            std::memcpy(gpu.to_local, glm::value_ptr(volume.to_local), sizeof(gpu.to_local));
            gpu.min[0] = volume.min.x;
            gpu.min[1] = volume.min.y;
            gpu.min[2] = volume.min.z;
            gpu.max[0] = volume.max.x;
            gpu.max[1] = volume.max.y;
            gpu.max[2] = volume.max.z;
            return gpu;
        }

        [[nodiscard]] bool hasPointMask(const lfs::core::Tensor* const mask,
                                        const std::size_t n_points) {
            return mask != nullptr && mask->is_valid() && mask->numel() == n_points;
        }

    } // namespace

    struct PointCloudVulkanRenderer::Impl {
        VulkanContext* context = nullptr;
        VkDevice device = VK_NULL_HANDLE;
        VmaAllocator allocator = VK_NULL_HANDLE;

        // Pipeline
        VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
        VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkPipeline pipeline_fast = VK_NULL_HANDLE;

        // Compute chunk-cull pipeline
        VkDescriptorSetLayout cull_descriptor_set_layout = VK_NULL_HANDLE;
        VkPipelineLayout cull_pipeline_layout = VK_NULL_HANDLE;
        VkPipeline cull_pipeline = VK_NULL_HANDLE;

        // Descriptor pool / sets
        VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
        VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
        VkDescriptorSet cull_descriptor_set = VK_NULL_HANDLE;
        std::array<DescriptorBinding, kDescriptorBindingCount> last_graphics_buffers{};
        std::array<DescriptorBinding, kCullBindingCount> last_cull_buffers{};
        bool graphics_descriptors_valid = false;
        bool cull_descriptors_valid = false;

        // Cached input buffers — point clouds rarely change, so we re-upload only
        // when the cache key (tensor pointer / size) changes.
        struct InputCache {
            PointBuffer positions;
            PointBuffer colors;
            ManagedBuffer transforms;
            PointBuffer transform_indices;
            ManagedBuffer visibility;
            PointBuffer deleted_mask;
            PointBuffer selection_mask;
            PointBuffer preview_selection_mask;
            ManagedBuffer selection_colors;
            ManagedBuffer crop_polygon;
            ManagedBuffer view_volume;

            // Spatial chunk acceleration buffers (active for large clouds).
            PointBuffer chunk_meta;
            PointBuffer point_order;
            ManagedBuffer indirect_fast;
            ManagedBuffer indirect_disk;
            ManagedBuffer indirect_counts;
            std::size_t cached_chunk_count = 0;
            bool cached_spatial_chunked = false;
            bool cached_has_point_order = false;
            bool cached_spatial_has_indices = false;
            bool streaming_linear_mode = false;
            std::chrono::steady_clock::time_point last_streaming_update{};

            const void* cached_positions_ptr = nullptr;
            std::size_t cached_positions_count = 0;
            std::uint64_t cached_positions_revision = 0;
            const void* cached_colors_ptr = nullptr;
            std::size_t cached_colors_count = 0;
            lfs::core::DataType cached_colors_dtype = lfs::core::DataType::Float32;
            std::uint64_t cached_colors_revision = 0;
            std::size_t cached_n_transforms = 0;
            std::size_t cached_n_visibility = 0;
            const void* cached_transform_indices_ptr = nullptr;
            lfs::core::DataType cached_transform_indices_dtype = lfs::core::DataType::Int32;
            std::size_t cached_transform_indices_count = 0;
            std::vector<glm::mat4> cached_transforms;
            std::vector<std::uint32_t> cached_visibility;

            const void* cached_deleted_mask_ptr = nullptr;
            std::size_t cached_deleted_mask_id = 0;
            std::size_t cached_deleted_mask_count = 0;
            std::uint64_t cached_deleted_mask_revision = 0;
            const void* cached_selection_mask_ptr = nullptr;
            std::size_t cached_selection_mask_id = 0;
            std::size_t cached_selection_mask_count = 0;
            std::uint64_t cached_selection_revision = 0;
            const void* cached_preview_selection_mask_ptr = nullptr;
            std::size_t cached_preview_selection_mask_id = 0;
            std::size_t cached_preview_selection_mask_count = 0;
            std::uint64_t cached_preview_selection_revision = 0;
            std::array<glm::vec4, lfs::rendering::kSelectionColorTableCount> cached_selection_colors{};
            bool cached_selection_colors_valid = false;
            std::vector<glm::vec2> cached_crop_polygon;
            ViewVolumeGpu cached_view_volume{};
            bool cached_view_volume_valid = false;
        };
        InputCache cache;

        // Placeholder bound to descriptors when an SSBO is unused — avoids
        // descriptor-indexing churn while keeping the bindings stable.
        ManagedBuffer placeholder;

        // One-time staging buffers, kept around so we don't reallocate per upload.
        std::vector<ManagedBuffer> pending_stagings;

        // Non-blocking stream for device copies so uploads never serialize
        // with training on the legacy default stream.
        lfs::rendering::CudaVulkanUploadStream upload_stream;
        bool device_copy_failed = false;

        // Output slots: each owns its own color + depth attachment.
        struct OutputSlotResources {
            VkImage color_image = VK_NULL_HANDLE;
            VmaAllocation color_alloc = VK_NULL_HANDLE;
            VkImageView color_view = VK_NULL_HANDLE;

            VkImage depth_image = VK_NULL_HANDLE;
            VmaAllocation depth_alloc = VK_NULL_HANDLE;
            VkImageView depth_view = VK_NULL_HANDLE;
            std::string color_vram_label;
            std::string depth_vram_label;

            glm::ivec2 size{0, 0};
            lfs::rendering::ArtifactPixelGeometry pixel_geometry;
            glm::mat4 clip_to_view{1.0f};
            bool orthographic = false;
            std::uint64_t depth_identity = 0;
            VkImageLayout color_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImageLayout depth_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            // Content identity (bumped after successful submit). Not a tracker key.
            std::uint64_t generation = 0;
            // Resource identity for VulkanImageBarrierTracker (#1478).
            std::uint64_t image_generation = 0;
        };
        std::array<OutputSlotResources, kSlotCount> slots{};

        // Only the most recent draw can use the shared input cache as its key.
        // A GUI-only change can reuse both attachments without resetting the
        // command buffer or waiting on its fence. The queue already orders the
        // original submission before subsequent sampling.
        static constexpr int kMaxPointSize = 64;
        RenderResult last_draw{};
        PushConstants last_push{};
        glm::vec4 last_clear{};

        [[nodiscard]] static bool cacheableDraw(const RenderRequest& req) {
            const auto present = [](const lfs::core::Tensor* mask) { return mask && mask->is_valid(); };
            return req.positions_revision && req.colors_revision && !req.view_volume && !req.crop_polygon &&
                   !present(req.selection_mask) && !present(req.preview_selection_mask) && !present(req.deleted_mask);
        }

        [[nodiscard]] bool canReuseDraw(const RenderRequest& req, const OutputSlotResources& slot,
                                        const glm::vec4& clear) const {
            if (last_draw.image == VK_NULL_HANDLE || last_draw.image != slot.color_image ||
                slot.size != req.size || clear != last_clear || req.force_full_upload ||
                gpu_wait_quarantined_.load() || !cacheableDraw(req) ||
                req.positions_revision != cache.cached_positions_revision ||
                req.colors_revision != cache.cached_colors_revision)
                return false;

            const auto n = cache.cached_positions_count;
            // Allow a settled stream to switch to Morton chunks on a real draw.
            if (!req.prefer_linear_streaming && !cache.cached_spatial_chunked &&
                n >= lfs::core::cuda::kPointCloudChunkThreshold &&
                !device_copy_failed && context->externalMemoryInteropEnabled() && context->multiDrawIndirectEnabled())
                return false;
            if (cache.cached_spatial_chunked &&
                (req.prefer_linear_streaming || (req.dirty_ranges && !req.dirty_ranges->empty())))
                return false;
            if (!req.positions || !req.colors || !req.positions->is_valid() || !req.colors->is_valid() ||
                req.positions->ndim() != 2 || req.colors->ndim() != 2 ||
                req.positions->size(1) != 3 || req.colors->size(1) != 3 ||
                req.positions->size(0) != n || req.colors->size(0) != n ||
                req.positions->ptr<float>() != cache.cached_positions_ptr ||
                req.colors->data_ptr() != cache.cached_colors_ptr || req.colors->dtype() != cache.cached_colors_dtype)
                return false;

            if (req.model_transforms ? *req.model_transforms != cache.cached_transforms
                                     : !cache.cached_transforms.empty())
                return false;
            if (req.node_visibility_mask) {
                if (!std::ranges::equal(*req.node_visibility_mask, cache.cached_visibility,
                                        [](bool visible, std::uint32_t cached) { return visible == (cached != 0); }))
                    return false;
            } else if (!cache.cached_visibility.empty()) {
                return false;
            }
            const bool indexed = cache.cached_n_transforms && req.transform_indices &&
                                 req.transform_indices->is_valid() && req.transform_indices->numel() == n;
            if (indexed != (cache.cached_transform_indices_count != 0) ||
                (indexed && (req.transform_indices->data_ptr() != cache.cached_transform_indices_ptr ||
                             req.transform_indices->dtype() != cache.cached_transform_indices_dtype)))
                return false;

            const auto& geometry = req.pixel_geometry;
            if (geometry.valid() ? (geometry.storage_size != slot.pixel_geometry.storage_size ||
                                    geometry.full_raster_size != slot.pixel_geometry.full_raster_size ||
                                    geometry.storage_origin != slot.pixel_geometry.storage_origin)
                                 : (slot.pixel_geometry.storage_size != slot.size ||
                                    slot.pixel_geometry.full_raster_size != slot.size ||
                                    slot.pixel_geometry.storage_origin != glm::ivec2(0)))
                return false;
            PushConstants push{};
            writePushConstants(push, req, kMaxPointSize, static_cast<int>(cache.cached_n_transforms),
                               static_cast<int>(cache.cached_n_visibility), indexed, false, false, false,
                               false, cache.cached_spatial_chunked && cache.cached_has_point_order);
            return std::memcmp(&push, &last_push, sizeof(push)) == 0;
        }

        // One reusable snapshot for interaction. GPU completion is polled;
        // completed snapshots remain valid across cursor/overlay-only redraws.
        struct DepthSnapshot {
            enum class State { Empty,
                               Pending,
                               Ready };
            State state = State::Empty;
            VkCommandPool pool = VK_NULL_HANDLE;
            VkCommandBuffer command = VK_NULL_HANDLE;
            VkFence fence = VK_NULL_HANDLE;
            ManagedBuffer staging;
            void* mapped = nullptr;
            bool redraw = false;
            OutputSlot target = OutputSlot::Main;
            std::uint64_t identity = 0;
            std::uint64_t resource = 0;
            glm::ivec2 size{0};
            lfs::rendering::ArtifactPixelGeometry pixel_geometry;
            glm::mat4 clip_to_view{1.0f};
            bool orthographic = false;

            bool matches(OutputSlot requested_target, const OutputSlotResources& slot) const {
                return state == State::Ready && target == requested_target &&
                       identity == slot.depth_identity && resource == slot.image_generation && size == slot.size;
            }

            lfs::rendering::DepthSample sample(const glm::ivec2 pixel,
                                               const glm::ivec2 source) const {
                const auto mapped_pixel = lfs::rendering::mapPixelCenterToArtifact(
                    pixel, source, pixel_geometry);
                if (!mapped_pixel)
                    return lfs::rendering::DepthSample::unavailable();
                const glm::ivec2 p = *mapped_pixel;
                const float ndc = static_cast<const float*>(mapped)[p.y * size.x + p.x];
                if (!std::isfinite(ndc) || ndc >= 1.0f)
                    return lfs::rendering::DepthSample::background();
                const float nx = 2.0f * (p.x + 0.5f) / size.x - 1.0f;
                const float ny = 2.0f * (p.y + 0.5f) / size.y - 1.0f;
                const glm::vec4 view = clip_to_view * glm::vec4(nx, ny, ndc, 1);
                const float depth = -view.z / view.w;
                return lfs::rendering::DepthSample::fromViewDepth(depth, orthographic);
            }
        } depth_snapshot;

        lfs::rendering::DepthSample requestDepthRetry() {
            depth_snapshot.redraw = true;
            // Retry at display cadence instead of waking the idle loop every millisecond.
            lfs::python::request_redraw_after(1.0 / 60.0);
            return lfs::rendering::DepthSample::pendingSample();
        }

        [[nodiscard]] static lfs::Error depthSampleError(std::string detail) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::Vulkan,
                .user_message = "Point-cloud depth sampling failed.",
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        lfs::Result<lfs::rendering::DepthSample> sampleDepthAsync(
            VulkanContext& context_arg,
            const PointCloudVulkanRenderer::DepthSampleRequest& request) {
            std::lock_guard lock(command_mutex);
            const auto slot_index = static_cast<std::size_t>(request.output_slot);
            if (!initialized || &context_arg != context || slot_index >= slots.size() ||
                slots[slot_index].depth_image == VK_NULL_HANDLE)
                return depthSampleError("No point-cloud output for asynchronous depth sampling");
            const auto& slot = slots[slot_index];
            const auto source = request.source_size;
            const auto pixel = request.pixel;
            if (source.x <= 0 || source.y <= 0 || pixel.x < 0 || pixel.y < 0 ||
                pixel.x >= source.x || pixel.y >= source.y)
                return lfs::rendering::DepthSample::unavailable();
            if (depth_snapshot.state == DepthSnapshot::State::Pending) {
                const auto status = vkGetFenceStatus(device, depth_snapshot.fence);
                if (status == VK_NOT_READY) {
                    return requestDepthRetry();
                }
                if (status != VK_SUCCESS)
                    return depthSampleError(vkError("vkGetFenceStatus(point-cloud depth)", status));
                depth_snapshot.state = DepthSnapshot::State::Empty;
                const auto result = vmaInvalidateAllocation(allocator, depth_snapshot.staging.allocation, 0, VK_WHOLE_SIZE);
                if (result != VK_SUCCESS)
                    return depthSampleError(vkError("vmaInvalidateAllocation(point-cloud depth)", result));
                depth_snapshot.state = DepthSnapshot::State::Ready;
                for (auto& retired : retired_depth_outputs)
                    destroySlot(retired);
                retired_depth_outputs.clear();
            }
            if (depth_snapshot.matches(request.output_slot, slot))
                return depth_snapshot.sample(pixel, source);
            depth_snapshot.state = DepthSnapshot::State::Empty;
            if (auto result = ensureDepthSnapshotResources(slot.size); !result)
                return result.error();
            if (auto result = submitDepthSnapshot(slot); !result)
                return result.error();
            depth_snapshot.state = DepthSnapshot::State::Pending;
            depth_snapshot.target = request.output_slot;
            depth_snapshot.identity = slot.depth_identity;
            depth_snapshot.resource = slot.image_generation;
            depth_snapshot.size = slot.size;
            depth_snapshot.pixel_geometry = slot.pixel_geometry;
            depth_snapshot.clip_to_view = slot.clip_to_view;
            depth_snapshot.orthographic = slot.orthographic;
            return requestDepthRetry();
        }

        lfs::Status ensureDepthSnapshotResources(glm::ivec2 size) {
            if (depth_snapshot.pool == VK_NULL_HANDLE || depth_snapshot.command == VK_NULL_HANDLE || depth_snapshot.fence == VK_NULL_HANDLE) {
                if (depth_snapshot.fence != VK_NULL_HANDLE)
                    vkDestroyFence(device, depth_snapshot.fence, nullptr);
                if (depth_snapshot.pool != VK_NULL_HANDLE)
                    vkDestroyCommandPool(device, depth_snapshot.pool, nullptr);
                depth_snapshot.pool = VK_NULL_HANDLE;
                depth_snapshot.command = VK_NULL_HANDLE;
                depth_snapshot.fence = VK_NULL_HANDLE;
                VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
                pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
                pool.queueFamilyIndex = context->graphicsQueueFamily();
                auto result = vkCreateCommandPool(device, &pool, nullptr, &depth_snapshot.pool);
                if (result != VK_SUCCESS)
                    return lfs::Status::failure(depthSampleError(vkError("vkCreateCommandPool(point-cloud depth)", result)));
                VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                allocate.commandPool = depth_snapshot.pool;
                allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                allocate.commandBufferCount = 1;
                result = vkAllocateCommandBuffers(device, &allocate, &depth_snapshot.command);
                if (result != VK_SUCCESS)
                    return lfs::Status::failure(depthSampleError(vkError("vkAllocateCommandBuffers(point-cloud depth)", result)));
                VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                result = vkCreateFence(device, &fence_info, nullptr, &depth_snapshot.fence);
                if (result != VK_SUCCESS)
                    return lfs::Status::failure(depthSampleError(vkError("vkCreateFence(point-cloud depth)", result)));
            }
            const VkDeviceSize bytes = VkDeviceSize(size.x) * size.y * sizeof(float);
            if (depth_snapshot.staging.size != bytes) {
                destroyBuffer(allocator, depth_snapshot.staging);
                VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                buffer.size = bytes;
                buffer.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                VmaAllocationCreateInfo allocation{};
                allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
                allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
                VmaAllocationInfo info{};
                const auto result = vmaCreateBuffer(allocator, &buffer, &allocation,
                                                    &depth_snapshot.staging.buffer, &depth_snapshot.staging.allocation, &info);
                if (result != VK_SUCCESS)
                    return lfs::Status::failure(depthSampleError(vkError("vmaCreateBuffer(point-cloud depth)", result)));
                depth_snapshot.staging.size = bytes;
                depth_snapshot.staging.vram_scope = "vulkan.point_cloud.depth_snapshot";
                depth_snapshot.staging.vram_label = "interaction";
                lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                    depth_snapshot.staging.vram_scope, depth_snapshot.staging.vram_label, info.size);
                depth_snapshot.mapped = info.pMappedData;
            }
            return {};
        }

        lfs::Status submitDepthSnapshot(const OutputSlotResources& slot) {
            auto result = vkResetCommandBuffer(depth_snapshot.command, 0);
            if (result != VK_SUCCESS)
                return lfs::Status::failure(depthSampleError(vkError("vkResetCommandBuffer(point-cloud depth)", result)));
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            result = vkBeginCommandBuffer(depth_snapshot.command, &begin);
            if (result != VK_SUCCESS)
                return lfs::Status::failure(depthSampleError(vkError("vkBeginCommandBuffer(point-cloud depth)", result)));
            context->imageBarriers().transitionImage(depth_snapshot.command, slot.depth_image, slot.image_generation,
                                                     VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            VkBufferImageCopy copy{};
            copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            copy.imageSubresource.layerCount = 1;
            copy.imageExtent = {uint32_t(slot.size.x), uint32_t(slot.size.y), 1};
            vkCmdCopyImageToBuffer(depth_snapshot.command, slot.depth_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   depth_snapshot.staging.buffer, 1, &copy);
            context->imageBarriers().transitionImage(depth_snapshot.command, slot.depth_image, slot.image_generation,
                                                     VK_IMAGE_ASPECT_DEPTH_BIT, slot.depth_layout);
            result = vkEndCommandBuffer(depth_snapshot.command);
            if (result != VK_SUCCESS)
                return lfs::Status::failure(depthSampleError(vkError("vkEndCommandBuffer(point-cloud depth)", result)));
            result = vkResetFences(device, 1, &depth_snapshot.fence);
            if (result != VK_SUCCESS)
                return lfs::Status::failure(depthSampleError(vkError("vkResetFences(point-cloud depth)", result)));
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &depth_snapshot.command;
            result = lfs::rendering::vk_queue_submit_synced(context->graphicsQueue(), 1, &submit, depth_snapshot.fence);
            if (result != VK_SUCCESS)
                return lfs::Status::failure(depthSampleError(vkError("vkQueueSubmit(point-cloud depth)", result)));
            return {};
        }

        std::vector<OutputSlotResources> retired_depth_outputs;

        // Transient command pool / fence reused across frames.
        VkCommandPool command_pool = VK_NULL_HANDLE;
        VkCommandBuffer command_buffer = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        std::mutex command_mutex;

        // Phase 7C-P2: closed SubmissionState table for reset-before-submit.
        lfs::rendering::SubmissionState submission_state_{};
        std::atomic<bool> gpu_wait_quarantined_{false};

        bool initialized = false;

        ~Impl() { destroy(); }

        [[nodiscard]] lfs::rendering::WaitContext makeWaitContext(
            const std::string_view fingerprint) noexcept {
            lfs::rendering::WaitContext wait_ctx;
            wait_ctx.fingerprint = fingerprint;
            wait_ctx.owner_quarantine_flag = &gpu_wait_quarantined_;
            return wait_ctx;
        }

        [[nodiscard]] std::string formatFenceWaitUnexpected(
            const std::string_view what,
            const lfs::Result<lfs::rendering::WaitOutcome>& outcome) const {
            return std::format(
                "Point-cloud {} did not reach Ready (device={:#x}, fence={:#x}): {}",
                what,
                vkHandleValue(device),
                vkHandleValue(fence),
                formatWaitFailure(outcome));
        }

        // T3 helper: only replace when the transition table authorizes it
        // (ResetPreWaitReplacement + fence_reset). Ruling-1 reset failures
        // call replaceFenceSignaled directly and never enter here.
        void rejectSubmissionAndMaybeReplace(const char* const failed_operation,
                                             const VkResult failed_result) {
            using lfs::rendering::apply_submission_transition;
            using lfs::rendering::SubmissionTransition;
            auto effects = apply_submission_transition(
                submission_state_,
                SubmissionTransition::SubmitRejected,
                kPointCloudFencePolicy);
            if (!effects) {
                LOG_ERROR(
                    "Point-cloud SubmissionState T3 SubmitRejected illegal "
                    "(detail={}, op={}, result={})",
                    effects.error().detail(),
                    failed_operation,
                    static_cast<int>(failed_result));
                return;
            }
            if (effects->replace_fence_signaled) {
                (void)replaceFenceSignaled(failed_operation, failed_result);
            }
        }

        [[nodiscard]] std::string vkError(
            const std::string_view what,
            const VkResult r,
            const std::string_view details = {},
            const std::source_location location = std::source_location::current()) const {
            const std::string observed = details.empty()
                                             ? std::format(
                                                   "Point-cloud Vulkan operation failed (device={:#x}, queue={:#x}, command_pool={:#x}, command_buffer={:#x}, fence={:#x})",
                                                   vkHandleValue(device),
                                                   context != nullptr ? vkHandleValue(context->graphicsQueue()) : 0,
                                                   vkHandleValue(command_pool),
                                                   vkHandleValue(command_buffer),
                                                   vkHandleValue(fence))
                                             : std::string(details);
            return formatVkCheckFailure(
                what, r, observed, location.file_name(), static_cast<int>(location.line()));
        }

        bool replaceFenceSignaled(const char* const failed_operation,
                                  const VkResult failed_result) {
            LOG_ERROR("Vulkan: {}",
                      vkError(failed_operation,
                              failed_result,
                              std::format("Point-cloud command lifecycle failed (device={:#x}, queue={:#x}, command_pool={:#x}, command_buffer={:#x}, fence={:#x})",
                                          vkHandleValue(device),
                                          context != nullptr ? vkHandleValue(context->graphicsQueue()) : 0,
                                          vkHandleValue(command_pool),
                                          vkHandleValue(command_buffer),
                                          vkHandleValue(fence))));
            VkFenceCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            VkFence replacement = VK_NULL_HANDLE;
            const VkResult replacement_result = vkCreateFence(device, &info, nullptr, &replacement);
            if (replacement_result != VK_SUCCESS) {
                LOG_ERROR("Vulkan: {}",
                          vkError("vkCreateFence(device, &info, nullptr, &replacement)",
                                  replacement_result,
                                  std::format("Point-cloud renderer failed to replace a poisoned fence (device={:#x}, old_fence={:#x}, command_buffer={:#x}, flags={:#x})",
                                              vkHandleValue(device),
                                              vkHandleValue(fence),
                                              vkHandleValue(command_buffer),
                                              static_cast<std::uint32_t>(info.flags))));
                return false;
            }
            if (fence != VK_NULL_HANDLE) {
                vkDestroyFence(device, fence, nullptr);
            }
            fence = replacement;
            context->setDebugObjectName(VK_OBJECT_TYPE_FENCE,
                                        fence,
                                        "point_cloud.render.fence");
            return true;
        }

        // Reuse an existing device-local buffer when it already fits `bytes`
        // with compatible usage; otherwise allocate a fresh buffer and stage
        // `bytes` from `src`. Safe because doRender() waits on `fence` before
        // recording uploads. Transient staging buffers are released after the
        // next fence-wait.
        std::expected<void, std::string> uploadInto(VkCommandBuffer cb,
                                                    VkBufferUsageFlags usage,
                                                    const void* src,
                                                    VkDeviceSize bytes,
                                                    ManagedBuffer& dst,
                                                    const char* what) {
            const VkBufferUsageFlags required_usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            const bool can_reuse =
                dst.buffer != VK_NULL_HANDLE &&
                dst.size >= bytes &&
                (dst.usage & required_usage) == required_usage;
            if (!can_reuse) {
                if (!createDeviceBuffer(allocator,
                                        bytes,
                                        usage,
                                        dst,
                                        "vulkan.point_cloud.buffer",
                                        what)) {
                    return std::unexpected<std::string>(std::format(
                        "Point-cloud input buffer allocation failed (label='{}', requested_size={}, usage={:#x}, allocator={:#x}) ({}:{})",
                        what,
                        bytes,
                        static_cast<std::uint32_t>(usage),
                        reinterpret_cast<std::uintptr_t>(allocator),
                        __FILE__,
                        __LINE__));
                }
                context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                             dst.buffer,
                                             "point_cloud.input.{}[{}]",
                                             what,
                                             dst.size);
            }
            ManagedBuffer staging{};
            if (!stageBufferUpload(allocator, cb, src, bytes, dst, staging)) {
                destroyBuffer(allocator, staging);
                return std::unexpected<std::string>(std::format(
                    "Point-cloud input staging upload failed (label='{}', command_buffer={:#x}, source={:#x}, copy_size={}, destination_buffer={:#x}, destination_size={}) ({}:{})",
                    what,
                    vkHandleValue(cb),
                    reinterpret_cast<std::uintptr_t>(src),
                    bytes,
                    vkHandleValue(dst.buffer),
                    dst.size,
                    __FILE__,
                    __LINE__));
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                         staging.buffer,
                                         "point_cloud.input.{}.upload.staging[{}]",
                                         what,
                                         staging.size);
            pending_stagings.push_back(std::move(staging));
            return {};
        }

        std::expected<void, std::string> ensureInitialized(VulkanContext& ctx) {
            if (initialized) {
                return {};
            }
            context = &ctx;
            device = ctx.device();
            allocator = ctx.allocator();
            if (device == VK_NULL_HANDLE || allocator == VK_NULL_HANDLE) {
                return std::unexpected<std::string>(std::format(
                    "Point-cloud renderer requires a live Vulkan device and allocator (device={:#x}, allocator={:#x}) ({}:{})",
                    vkHandleValue(device),
                    reinterpret_cast<std::uintptr_t>(allocator),
                    __FILE__,
                    __LINE__));
            }

            if (auto r = createPipeline(); !r) {
                return r;
            }
            if (auto r = createDescriptorPool(); !r) {
                return r;
            }
            if (auto r = createCommandResources(); !r) {
                return r;
            }
            if (!createDeviceBuffer(allocator,
                                    kPlaceholderSize,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                    placeholder,
                                    "vulkan.point_cloud.buffer",
                                    "placeholder")) {
                return std::unexpected<std::string>(std::format(
                    "Point-cloud placeholder buffer allocation failed (allocator={:#x}, requested_size={}, usage={:#x}) ({}:{})",
                    reinterpret_cast<std::uintptr_t>(allocator),
                    kPlaceholderSize,
                    static_cast<std::uint32_t>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
                    __FILE__,
                    __LINE__));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_BUFFER,
                                        placeholder.buffer,
                                        "point_cloud.input.placeholder");
            initialized = true;
            return {};
        }

        std::expected<void, std::string> createPipeline() {
            using namespace viewport_shaders;
            VkShaderModule vert = createShaderModule(device, kPointCloudVertSpv, "Point-cloud");
            VkShaderModule frag = createShaderModule(device, kPointCloudFragSpv, "Point-cloud");
            VkShaderModule frag_fast = createShaderModule(device, kPointCloudFastFragSpv, "Point-cloud fast");
            VkShaderModule cull_comp = createShaderModule(device, kPointCloudCullCompSpv, "Point-cloud cull");
            const auto destroy_modules = [&]() {
                if (vert)
                    vkDestroyShaderModule(device, vert, nullptr);
                if (frag)
                    vkDestroyShaderModule(device, frag, nullptr);
                if (frag_fast)
                    vkDestroyShaderModule(device, frag_fast, nullptr);
                if (cull_comp)
                    vkDestroyShaderModule(device, cull_comp, nullptr);
            };
            if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE ||
                frag_fast == VK_NULL_HANDLE || cull_comp == VK_NULL_HANDLE) {
                destroy_modules();
                return std::unexpected<std::string>("vkCreateShaderModule(point_cloud) failed");
            }

            std::array<VkDescriptorSetLayoutBinding, kDescriptorBindingCount> bindings{};
            for (std::uint32_t i = 0; i < bindings.size(); ++i) {
                bindings[i].binding = i;
                bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bindings[i].descriptorCount = 1;
                bindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
            }
            VkDescriptorSetLayoutCreateInfo dl{};
            dl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dl.bindingCount = static_cast<std::uint32_t>(bindings.size());
            dl.pBindings = bindings.data();
            VkResult r = vkCreateDescriptorSetLayout(device, &dl, nullptr, &descriptor_set_layout);
            if (r != VK_SUCCESS) {
                destroy_modules();
                return std::unexpected<std::string>(vkError(
                    "vkCreateDescriptorSetLayout(device, &dl, nullptr, &descriptor_set_layout)",
                    r,
                    std::format("Point-cloud descriptor-set layout creation failed (device={:#x}, binding_count={}, descriptor_type={})",
                                vkHandleValue(device),
                                dl.bindingCount,
                                static_cast<int>(bindings[0].descriptorType))));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                                        descriptor_set_layout,
                                        "point_cloud.descriptor.layout");

            VkPushConstantRange push{};
            push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            push.size = sizeof(PushConstants);

            VkPipelineLayoutCreateInfo pli{};
            pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pli.setLayoutCount = 1;
            pli.pSetLayouts = &descriptor_set_layout;
            pli.pushConstantRangeCount = 1;
            pli.pPushConstantRanges = &push;
            r = vkCreatePipelineLayout(device, &pli, nullptr, &pipeline_layout);
            if (r != VK_SUCCESS) {
                destroy_modules();
                return std::unexpected<std::string>(vkError(
                    "vkCreatePipelineLayout(device, &pli, nullptr, &pipeline_layout)",
                    r,
                    std::format("Point-cloud pipeline-layout creation failed (device={:#x}, descriptor_layout={:#x}, set_layout_count={}, push_constant_bytes={})",
                                vkHandleValue(device),
                                vkHandleValue(descriptor_set_layout),
                                pli.setLayoutCount,
                                push.size)));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT,
                                        pipeline_layout,
                                        "point_cloud.pipeline.layout");

            std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vert;
            stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = frag;
            stages[1].pName = "main";

            std::array<VkVertexInputBindingDescription, 2> input_bindings{};
            input_bindings[0].binding = 0;
            input_bindings[0].stride = sizeof(float) * 3;
            input_bindings[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
            input_bindings[1].binding = 1;
            input_bindings[1].stride = sizeof(std::uint32_t);
            input_bindings[1].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

            std::array<VkVertexInputAttributeDescription, 2> attrs{};
            attrs[0].location = 0;
            attrs[0].binding = 0;
            attrs[0].format = VK_FORMAT_R32G32B32_SFLOAT;
            attrs[0].offset = 0;
            attrs[1].location = 1;
            attrs[1].binding = 1;
            attrs[1].format = VK_FORMAT_R8G8B8A8_UNORM;
            attrs[1].offset = 0;

            VkPipelineVertexInputStateCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
            vi.vertexBindingDescriptionCount = static_cast<std::uint32_t>(input_bindings.size());
            vi.pVertexBindingDescriptions = input_bindings.data();
            vi.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attrs.size());
            vi.pVertexAttributeDescriptions = attrs.data();

            VkPipelineInputAssemblyStateCreateInfo ia{};
            ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
            ia.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;

            VkPipelineViewportStateCreateInfo vps{};
            vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
            vps.viewportCount = 1;
            vps.scissorCount = 1;

            VkPipelineRasterizationStateCreateInfo rs{};
            rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
            rs.polygonMode = VK_POLYGON_MODE_FILL;
            rs.cullMode = VK_CULL_MODE_NONE;
            rs.lineWidth = 1.0f;

            VkPipelineMultisampleStateCreateInfo ms{};
            ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

            VkPipelineDepthStencilStateCreateInfo ds{};
            ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
            ds.depthTestEnable = VK_TRUE;
            ds.depthWriteEnable = VK_TRUE;
            ds.depthCompareOp = VK_COMPARE_OP_LESS;

            VkPipelineColorBlendAttachmentState ba{};
            ba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            VkPipelineColorBlendStateCreateInfo bs{};
            bs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
            bs.attachmentCount = 1;
            bs.pAttachments = &ba;

            std::array<VkDynamicState, 2> dyn{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo dynamic{};
            dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
            dynamic.dynamicStateCount = static_cast<std::uint32_t>(dyn.size());
            dynamic.pDynamicStates = dyn.data();

            VkFormat color_format = kColorFormat;
            VkPipelineRenderingCreateInfo rendering{};
            rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
            rendering.colorAttachmentCount = 1;
            rendering.pColorAttachmentFormats = &color_format;
            rendering.depthAttachmentFormat = kDepthFormat;

            VkGraphicsPipelineCreateInfo pi{};
            pi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            pi.pNext = &rendering;
            pi.stageCount = static_cast<std::uint32_t>(stages.size());
            pi.pStages = stages.data();
            pi.pVertexInputState = &vi;
            pi.pInputAssemblyState = &ia;
            pi.pViewportState = &vps;
            pi.pRasterizationState = &rs;
            pi.pMultisampleState = &ms;
            pi.pDepthStencilState = &ds;
            pi.pColorBlendState = &bs;
            pi.pDynamicState = &dynamic;
            pi.layout = pipeline_layout;

            r = vkCreateGraphicsPipelines(device, context->pipelineCache(), 1, &pi,
                                          nullptr, &pipeline);
            if (r != VK_SUCCESS) {
                destroy_modules();
                return std::unexpected<std::string>(vkError(
                    "vkCreateGraphicsPipelines(device, context->pipelineCache(), 1, &pi, nullptr, &pipeline)",
                    r,
                    std::format("Point-cloud graphics-pipeline creation failed (device={:#x}, pipeline_cache={:#x}, pipeline_layout={:#x}, color_format={}, depth_format={})",
                                vkHandleValue(device),
                                vkHandleValue(context->pipelineCache()),
                                vkHandleValue(pipeline_layout),
                                static_cast<int>(color_format),
                                static_cast<int>(kDepthFormat))));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_PIPELINE,
                                        pipeline,
                                        "point_cloud.pipeline");

            // Early-Z fast pipeline (no discard) for small <= 2.25 px point chunks.
            stages[1].module = frag_fast;
            r = vkCreateGraphicsPipelines(device, context->pipelineCache(), 1, &pi,
                                          nullptr, &pipeline_fast);
            if (r != VK_SUCCESS) {
                destroy_modules();
                return std::unexpected<std::string>(vkError(
                    "vkCreateGraphicsPipelines(point_cloud_fast)",
                    r,
                    "Point-cloud fast graphics-pipeline creation failed"));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_PIPELINE,
                                        pipeline_fast,
                                        "point_cloud.pipeline.fast");

            // Compute chunk-cull pipeline.
            std::array<VkDescriptorSetLayoutBinding, kCullBindingCount> cull_bindings{};
            for (std::uint32_t i = 0; i < cull_bindings.size(); ++i) {
                cull_bindings[i].binding = i;
                cull_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                cull_bindings[i].descriptorCount = 1;
                cull_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo cdl{};
            cdl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            cdl.bindingCount = static_cast<std::uint32_t>(cull_bindings.size());
            cdl.pBindings = cull_bindings.data();
            r = vkCreateDescriptorSetLayout(device, &cdl, nullptr, &cull_descriptor_set_layout);
            if (r != VK_SUCCESS) {
                destroy_modules();
                return std::unexpected<std::string>(vkError("vkCreateDescriptorSetLayout(point_cloud_cull)", r));
            }
            VkPushConstantRange cull_push{};
            cull_push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            cull_push.size = sizeof(PushConstants);
            VkPipelineLayoutCreateInfo cpli{};
            cpli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            cpli.setLayoutCount = 1;
            cpli.pSetLayouts = &cull_descriptor_set_layout;
            cpli.pushConstantRangeCount = 1;
            cpli.pPushConstantRanges = &cull_push;
            r = vkCreatePipelineLayout(device, &cpli, nullptr, &cull_pipeline_layout);
            if (r != VK_SUCCESS) {
                destroy_modules();
                return std::unexpected<std::string>(vkError("vkCreatePipelineLayout(point_cloud_cull)", r));
            }
            VkComputePipelineCreateInfo cpi{};
            cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpi.stage.module = cull_comp;
            cpi.stage.pName = "main";
            cpi.layout = cull_pipeline_layout;
            r = vkCreateComputePipelines(device, context->pipelineCache(), 1, &cpi, nullptr, &cull_pipeline);
            destroy_modules();
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError("vkCreateComputePipelines(point_cloud_cull)", r));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_PIPELINE,
                                        cull_pipeline,
                                        "point_cloud.cull.pipeline");
            return {};
        }

        std::expected<void, std::string> createDescriptorPool() {
            VkDescriptorPoolSize ps{};
            ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ps.descriptorCount = kDescriptorBindingCount + kCullBindingCount;
            VkDescriptorPoolCreateInfo pi{};
            pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pi.maxSets = 2;
            pi.poolSizeCount = 1;
            pi.pPoolSizes = &ps;
            VkResult r = vkCreateDescriptorPool(device, &pi, nullptr, &descriptor_pool);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError(
                    "vkCreateDescriptorPool(device, &pi, nullptr, &descriptor_pool)",
                    r,
                    std::format("Point-cloud descriptor-pool creation failed (device={:#x}, max_sets={}, pool_size_count={}, descriptor_count={})",
                                vkHandleValue(device),
                                pi.maxSets,
                                pi.poolSizeCount,
                                ps.descriptorCount)));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL,
                                        descriptor_pool,
                                        "point_cloud.descriptor.pool");
            VkDescriptorSetAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool = descriptor_pool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &descriptor_set_layout;
            r = vkAllocateDescriptorSets(device, &ai, &descriptor_set);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError(
                    "vkAllocateDescriptorSets(device, &ai, &descriptor_set)",
                    r,
                    std::format("Point-cloud descriptor-set allocation failed (device={:#x}, descriptor_pool={:#x}, descriptor_layout={:#x}, requested_count={})",
                                vkHandleValue(device),
                                vkHandleValue(descriptor_pool),
                                vkHandleValue(descriptor_set_layout),
                                ai.descriptorSetCount)));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET,
                                        descriptor_set,
                                        "point_cloud.descriptor");
            ai.pSetLayouts = &cull_descriptor_set_layout;
            r = vkAllocateDescriptorSets(device, &ai, &cull_descriptor_set);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError("vkAllocateDescriptorSets(point_cloud_cull)", r));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET,
                                        cull_descriptor_set,
                                        "point_cloud.cull.descriptor");
            return {};
        }

        std::expected<void, std::string> createCommandResources() {
            VkCommandPoolCreateInfo pi{};
            pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pi.queueFamilyIndex = context->graphicsQueueFamily();
            VkResult r = vkCreateCommandPool(device, &pi, nullptr, &command_pool);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError(
                    "vkCreateCommandPool(device, &pi, nullptr, &command_pool)",
                    r,
                    std::format("Point-cloud command-pool creation failed (device={:#x}, queue_family={}, flags={:#x})",
                                vkHandleValue(device),
                                pi.queueFamilyIndex,
                                static_cast<std::uint32_t>(pi.flags))));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_COMMAND_POOL,
                                        command_pool,
                                        "point_cloud.render.pool");
            VkCommandBufferAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ai.commandPool = command_pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            r = vkAllocateCommandBuffers(device, &ai, &command_buffer);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError(
                    "vkAllocateCommandBuffers(device, &ai, &command_buffer)",
                    r,
                    std::format("Point-cloud command-buffer allocation failed (device={:#x}, command_pool={:#x}, requested_count={})",
                                vkHandleValue(device),
                                vkHandleValue(command_pool),
                                ai.commandBufferCount)));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_COMMAND_BUFFER,
                                        command_buffer,
                                        "point_cloud.render.command");
            VkFenceCreateInfo fi{};
            fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            r = vkCreateFence(device, &fi, nullptr, &fence);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError(
                    "vkCreateFence(device, &fi, nullptr, &fence)",
                    r,
                    std::format("Point-cloud render fence creation failed (device={:#x}, command_buffer={:#x}, flags={:#x})",
                                vkHandleValue(device),
                                vkHandleValue(command_buffer),
                                static_cast<std::uint32_t>(fi.flags))));
            }
            context->setDebugObjectName(VK_OBJECT_TYPE_FENCE,
                                        fence,
                                        "point_cloud.render.fence");
            return {};
        }

        std::expected<void, std::string> ensureOutputImages(OutputSlotResources& slot,
                                                            glm::ivec2 size) {
            const std::size_t slot_index = static_cast<std::size_t>(&slot - slots.data());
            if (slot_index >= slots.size() || size.x <= 0 || size.y <= 0) {
                return std::unexpected<std::string>(std::format(
                    "Point-cloud output image request requires an in-range slot and positive dimensions (slot_index={}, slot_count={}, observed_width={}, observed_height={}) ({}:{})",
                    slot_index,
                    slots.size(),
                    size.x,
                    size.y,
                    __FILE__,
                    __LINE__));
            }
            if (slot.color_image != VK_NULL_HANDLE && slot.depth_image != VK_NULL_HANDLE &&
                slot.size == size) {
                return {};
            }
            destroySlot(slot);

            const VkExtent3D extent{static_cast<std::uint32_t>(size.x),
                                    static_cast<std::uint32_t>(size.y), 1u};

            // Color: R8G8B8A8_UNORM, used as render target + sampled by scene blit.
            VkImageCreateInfo color_info{};
            color_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            color_info.imageType = VK_IMAGE_TYPE_2D;
            color_info.format = kColorFormat;
            color_info.extent = extent;
            color_info.mipLevels = 1;
            color_info.arrayLayers = 1;
            color_info.samples = VK_SAMPLE_COUNT_1_BIT;
            color_info.tiling = VK_IMAGE_TILING_OPTIMAL;
            color_info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_SAMPLED_BIT |
                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            color_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            VmaAllocationInfo color_allocation_info{};
            VkResult r = vmaCreateImage(allocator, &color_info, &ai, &slot.color_image,
                                        &slot.color_alloc, &color_allocation_info);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError(
                    "vmaCreateImage(allocator, &color_info, &ai, &slot.color_image, &slot.color_alloc, &color_allocation_info)",
                    r,
                    std::format("Point-cloud output color-image allocation failed (allocator={:#x}, slot_index={}, requested_extent={}x{}, format={}, usage={:#x})",
                                reinterpret_cast<std::uintptr_t>(allocator),
                                slot_index,
                                size.x,
                                size.y,
                                static_cast<int>(color_info.format),
                                static_cast<std::uint32_t>(color_info.usage))));
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_IMAGE,
                                         slot.color_image,
                                         "point_cloud.output[{}].color",
                                         slot_index);
            slot.color_vram_label = std::format("color.slot{}:{}x{}", slot_index, size.x, size.y);
            vmaSetAllocationName(allocator, slot.color_alloc, "Point-cloud color target");
            lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                "vulkan.point_cloud.output_image",
                slot.color_vram_label,
                static_cast<std::size_t>(color_allocation_info.size));
            VkImageViewCreateInfo cv{};
            cv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            cv.image = slot.color_image;
            cv.viewType = VK_IMAGE_VIEW_TYPE_2D;
            cv.format = kColorFormat;
            cv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            r = vkCreateImageView(device, &cv, nullptr, &slot.color_view);
            if (r != VK_SUCCESS) {
                const std::string error = vkError(
                    "vkCreateImageView(device, &cv, nullptr, &slot.color_view)",
                    r,
                    std::format("Point-cloud output color image-view creation failed (device={:#x}, slot_index={}, image={:#x}, extent={}x{}, format={}, aspect_mask={:#x})",
                                vkHandleValue(device),
                                slot_index,
                                vkHandleValue(cv.image),
                                size.x,
                                size.y,
                                static_cast<int>(cv.format),
                                static_cast<std::uint32_t>(cv.subresourceRange.aspectMask)));
                destroySlot(slot);
                return std::unexpected<std::string>(error);
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_IMAGE_VIEW,
                                         slot.color_view,
                                         "point_cloud.output[{}].color.view",
                                         slot_index);

            // Depth: D32_SFLOAT, used as depth attachment + sampled by depth-blit.
            VkImageCreateInfo depth_info = color_info;
            depth_info.format = kDepthFormat;
            depth_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_SAMPLED_BIT |
                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            VmaAllocationInfo depth_allocation_info{};
            r = vmaCreateImage(allocator, &depth_info, &ai, &slot.depth_image,
                               &slot.depth_alloc, &depth_allocation_info);
            if (r != VK_SUCCESS) {
                const std::string error = vkError(
                    "vmaCreateImage(allocator, &depth_info, &ai, &slot.depth_image, &slot.depth_alloc, &depth_allocation_info)",
                    r,
                    std::format("Point-cloud output depth-image allocation failed (allocator={:#x}, slot_index={}, requested_extent={}x{}, format={}, usage={:#x})",
                                reinterpret_cast<std::uintptr_t>(allocator),
                                slot_index,
                                size.x,
                                size.y,
                                static_cast<int>(depth_info.format),
                                static_cast<std::uint32_t>(depth_info.usage)));
                destroySlot(slot);
                return std::unexpected<std::string>(error);
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_IMAGE,
                                         slot.depth_image,
                                         "point_cloud.output[{}].depth",
                                         slot_index);
            slot.depth_vram_label = std::format("depth.slot{}:{}x{}", slot_index, size.x, size.y);
            vmaSetAllocationName(allocator, slot.depth_alloc, "Point-cloud depth target");
            lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                "vulkan.point_cloud.output_image",
                slot.depth_vram_label,
                static_cast<std::size_t>(depth_allocation_info.size));
            VkImageViewCreateInfo dv{};
            dv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            dv.image = slot.depth_image;
            dv.viewType = VK_IMAGE_VIEW_TYPE_2D;
            dv.format = kDepthFormat;
            dv.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            r = vkCreateImageView(device, &dv, nullptr, &slot.depth_view);
            if (r != VK_SUCCESS) {
                const std::string error = vkError(
                    "vkCreateImageView(device, &dv, nullptr, &slot.depth_view)",
                    r,
                    std::format("Point-cloud output depth image-view creation failed (device={:#x}, slot_index={}, image={:#x}, extent={}x{}, format={}, aspect_mask={:#x})",
                                vkHandleValue(device),
                                slot_index,
                                vkHandleValue(dv.image),
                                size.x,
                                size.y,
                                static_cast<int>(dv.format),
                                static_cast<std::uint32_t>(dv.subresourceRange.aspectMask)));
                destroySlot(slot);
                return std::unexpected<std::string>(error);
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_IMAGE_VIEW,
                                         slot.depth_view,
                                         "point_cloud.output[{}].depth.view",
                                         slot_index);

            ++slot.image_generation;
            context->imageBarriers().registerImage(slot.color_image,
                                                   slot.image_generation,
                                                   VK_IMAGE_ASPECT_COLOR_BIT,
                                                   VK_IMAGE_LAYOUT_UNDEFINED);
            context->imageBarriers().registerImage(slot.depth_image,
                                                   slot.image_generation,
                                                   VK_IMAGE_ASPECT_DEPTH_BIT,
                                                   VK_IMAGE_LAYOUT_UNDEFINED);

            slot.size = size;
            slot.color_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            slot.depth_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            return {};
        }

        void destroySlot(OutputSlotResources& slot) {
            if (depth_snapshot.state == DepthSnapshot::State::Pending &&
                vkGetFenceStatus(device, depth_snapshot.fence) != VK_SUCCESS) {
                retired_depth_outputs.push_back(slot);
                slot = {};
                return;
            }
            if (slot.color_image != VK_NULL_HANDLE) {
                if (!slot.color_vram_label.empty()) {
                    lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                        "vulkan.point_cloud.output_image",
                        slot.color_vram_label,
                        0);
                }
                context->imageBarriers().forgetImage(slot.color_image, slot.image_generation);
                if (slot.color_view != VK_NULL_HANDLE) {
                    vkDestroyImageView(device, slot.color_view, nullptr);
                }
                vmaDestroyImage(allocator, slot.color_image, slot.color_alloc);
            }
            if (slot.depth_image != VK_NULL_HANDLE) {
                if (!slot.depth_vram_label.empty()) {
                    lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                        "vulkan.point_cloud.output_image",
                        slot.depth_vram_label,
                        0);
                }
                context->imageBarriers().forgetImage(slot.depth_image, slot.image_generation);
                if (slot.depth_view != VK_NULL_HANDLE) {
                    vkDestroyImageView(device, slot.depth_view, nullptr);
                }
                vmaDestroyImage(allocator, slot.depth_image, slot.depth_alloc);
            }
            slot = {};
        }

        void destroy() {
            last_draw = {};
            if (device == VK_NULL_HANDLE) {
                return;
            }
            // Viewport scene descriptors sample these output views. Retire that
            // compositor work before vkDestroyImageView (VUID-01026).
            if (context != nullptr) {
                if (!context->waitForSubmittedFrames()) {
                    LOG_WARN("Point-cloud renderer teardown could not wait for submitted frames: {}",
                             context->lastError());
                    if (!context->deviceWaitIdle()) {
                        LOG_WARN("Point-cloud renderer teardown could not idle device: {}",
                                 context->lastError());
                    }
                }
            }
            // C3: bounded teardown drain. Non-Ready retains fence + command pool
            // (AMB-4 / AMB-C5 — quarantine never authorizes free of in-flight work).
            bool command_resources_ready = true;
            if (fence != VK_NULL_HANDLE) {
                auto wait_ctx = makeWaitContext("point_cloud.destroy.wait_fence");
                auto wait_outcome = lfs::rendering::wait_fence_bounded(
                    device,
                    fence,
                    std::stop_token{},
                    lfs::rendering::VulkanWaitPolicy{},
                    wait_ctx);
                const bool ready = wait_outcome.has_value() &&
                                   *wait_outcome == lfs::rendering::WaitOutcome::Ready;
                if (ready) {
                    vkDestroyFence(device, fence, nullptr);
                    fence = VK_NULL_HANDLE;
                } else {
                    command_resources_ready = false;
                    LOG_ERROR(
                        "Vulkan: Point-cloud renderer destruction fence did not retire "
                        "(device={:#x}, fence={:#x}, command_pool={:#x}, command_buffer={:#x}): "
                        "{} — retaining fence and command pool until process exit",
                        vkHandleValue(device),
                        vkHandleValue(fence),
                        vkHandleValue(command_pool),
                        vkHandleValue(command_buffer),
                        formatWaitFailure(wait_outcome));
                }
            }
            if (command_resources_ready && command_pool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, command_pool, nullptr);
                command_pool = VK_NULL_HANDLE;
                command_buffer = VK_NULL_HANDLE;
            }
            if (depth_snapshot.state == DepthSnapshot::State::Pending) {
                const auto outcome = lfs::rendering::wait_fence_bounded(
                    device, depth_snapshot.fence, {}, {}, makeWaitContext("point_cloud.destroy.depth"));
                if (!outcome || *outcome != lfs::rendering::WaitOutcome::Ready) {
                    LOG_ERROR("Point-cloud depth snapshot did not retire during teardown; retaining resources");
                    return;
                }
            }
            if (depth_snapshot.fence != VK_NULL_HANDLE)
                vkDestroyFence(device, depth_snapshot.fence, nullptr);
            if (depth_snapshot.pool != VK_NULL_HANDLE)
                vkDestroyCommandPool(device, depth_snapshot.pool, nullptr);
            depth_snapshot.fence = VK_NULL_HANDLE;
            depth_snapshot.pool = VK_NULL_HANDLE;
            depth_snapshot.command = VK_NULL_HANDLE;
            destroyBuffer(allocator, depth_snapshot.staging);
            depth_snapshot = {};
            for (auto& retired : retired_depth_outputs)
                destroySlot(retired);
            retired_depth_outputs.clear();
            for (auto& s : slots) {
                destroySlot(s);
            }
            for (PointBuffer* const input : {&cache.positions, &cache.colors, &cache.transform_indices,
                                             &cache.deleted_mask, &cache.selection_mask,
                                             &cache.preview_selection_mask, &cache.chunk_meta,
                                             &cache.point_order}) {
                input->shared = {};
                destroyBuffer(allocator, input->staged);
            }
            upload_stream.reset();
            device_copy_failed = false;
            destroyBuffer(allocator, cache.transforms);
            destroyBuffer(allocator, cache.visibility);
            destroyBuffer(allocator, cache.selection_colors);
            destroyBuffer(allocator, cache.crop_polygon);
            destroyBuffer(allocator, cache.view_volume);
            cache.cached_view_volume_valid = false;
            destroyBuffer(allocator, cache.indirect_fast);
            destroyBuffer(allocator, cache.indirect_disk);
            destroyBuffer(allocator, cache.indirect_counts);
            cache.cached_chunk_count = 0;
            cache.cached_spatial_chunked = false;
            cache.cached_has_point_order = false;
            cache.cached_spatial_has_indices = false;
            cache.streaming_linear_mode = false;
            cache.last_streaming_update = {};
            destroyBuffer(allocator, placeholder);
            for (auto& s : pending_stagings) {
                destroyBuffer(allocator, s);
            }
            pending_stagings.clear();
            last_graphics_buffers.fill({});
            last_cull_buffers.fill({});
            graphics_descriptors_valid = false;
            cull_descriptors_valid = false;
            if (descriptor_pool != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
                descriptor_pool = VK_NULL_HANDLE;
                descriptor_set = VK_NULL_HANDLE;
                cull_descriptor_set = VK_NULL_HANDLE;
            }
            if (pipeline_fast != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, pipeline_fast, nullptr);
                pipeline_fast = VK_NULL_HANDLE;
            }
            if (pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, pipeline, nullptr);
                pipeline = VK_NULL_HANDLE;
            }
            if (pipeline_layout != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
                pipeline_layout = VK_NULL_HANDLE;
            }
            if (descriptor_set_layout != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(device, descriptor_set_layout, nullptr);
                descriptor_set_layout = VK_NULL_HANDLE;
            }
            if (cull_pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(device, cull_pipeline, nullptr);
                cull_pipeline = VK_NULL_HANDLE;
            }
            if (cull_pipeline_layout != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device, cull_pipeline_layout, nullptr);
                cull_pipeline_layout = VK_NULL_HANDLE;
            }
            if (cull_descriptor_set_layout != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(device, cull_descriptor_set_layout, nullptr);
                cull_descriptor_set_layout = VK_NULL_HANDLE;
            }
            initialized = false;
            context = nullptr;
            device = VK_NULL_HANDLE;
            allocator = VK_NULL_HANDLE;
        }

        void waitUploadStreamOnTensor(const lfs::core::Tensor& src) {
            const cudaStream_t current = lfs::core::getCurrentCUDAStream();
            lfs::core::waitForCUDAStream(upload_stream.stream(), current);
            if (src.device() == lfs::core::Device::CUDA) {
                const cudaStream_t src_stream = src.stream();
                if (src_stream != current && src_stream != upload_stream.stream()) {
                    lfs::core::waitForCUDAStream(upload_stream.stream(), src_stream);
                }
            }
        }

        // Uploads `src` as `dtype`: a device copy into `dst.shared` when possible, else
        // host staging into `dst.staged`. When `defer_sync` is non-null, device copies leave
        // the synchronize to the caller and mark `*defer_sync = true` so multiple buffers
        // share a single stream synchronization.
        [[nodiscard]] lfs::Result<void> uploadPoints(
            VkCommandBuffer cb,
            const lfs::core::Tensor& src,
            const lfs::core::DataType dtype,
            const VkBufferUsageFlags usage,
            PointBuffer& dst,
            const char* const what,
            const std::vector<std::pair<std::size_t, std::size_t>>* const dirty_ranges,
            const bool growable,
            const bool incremental,
            const bool scale_u8_colors = false,
            bool* const defer_sync = nullptr) {
            const auto failure = [what](std::string detail) {
                return lfs::Result<void>::failure(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::Internal,
                    .domain = lfs::ErrorDomain::Vulkan,
                    .user_message = "Point-cloud upload failed.",
                    .detail = std::format("{}: {}", what, detail),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            };
            const auto convert_slice = [dtype, scale_u8_colors](const lfs::core::Tensor& t) {
                if (t.dtype() == dtype) {
                    return t;
                }
                if (scale_u8_colors && t.dtype() == lfs::core::DataType::UInt8 &&
                    dtype == lfs::core::DataType::Float32) {
                    return t.to(lfs::core::DataType::Float32) / 255.0f;
                }
                return t.to(dtype);
            };
            const std::size_t n_rows = src.size(0);
            const bool use_dirty = incremental && dirty_ranges && !dirty_ranges->empty();
            if (use_dirty) {
                for (const auto& [begin, count] : *dirty_ranges) {
                    if (count == 0 || begin > n_rows || count > n_rows - begin) {
                        return failure("Invalid point-cloud dirty range");
                    }
                }
            }
            bool copied = false;
            if (!device_copy_failed && context->externalMemoryInteropEnabled()) {
                try {
                    if (!upload_stream.valid() && !upload_stream.init()) {
                        throw std::runtime_error(upload_stream.lastError());
                    }
                    const bool shape_compatible =
                        dst.shared.is_valid() &&
                        dst.shared.dtype() == dtype &&
                        dst.shared.ndim() == src.ndim() &&
                        (src.ndim() < 2 || dst.shared.size(1) == src.size(1));
                    const bool can_patch_in_place =
                        use_dirty && shape_compatible && dst.shared.size(0) >= n_rows;
                    if (can_patch_in_place) {
                        waitUploadStreamOnTensor(src);
                        for (const auto& [begin, count] : *dirty_ranges) {
                            const auto src_slice = convert_slice(src.slice(0, begin, begin + count));
                            dst.shared.slice(0, begin, begin + count).copy_from(src_slice);
                        }
                        copied = true;
                    } else {
                        const bool exact_fit = shape_compatible && dst.shared.size(0) == n_rows;
                        const bool capacity_fit = growable && shape_compatible && dst.shared.size(0) >= n_rows;
                        if (!exact_fit && !capacity_fit) {
                            const std::size_t alloc_rows =
                                growable
                                    ? std::max<std::size_t>(
                                          n_rows,
                                          dst.shared.is_valid() ? dst.shared.size(0) * 2 : n_rows)
                                    : n_rows;
                            const lfs::core::TensorShape alloc_shape =
                                src.ndim() == 2
                                    ? lfs::core::TensorShape{alloc_rows, src.size(1)}
                                    : lfs::core::TensorShape{alloc_rows};
                            dst.shared = {};
                            auto tensor = makeVulkanExternalTensor(*context, alloc_shape, dtype, alloc_rows,
                                                                   std::format("point_cloud.{}", what).c_str(), usage);
                            if (!tensor) {
                                throw std::runtime_error(tensor.error());
                            }
                            tensor->set_stream(upload_stream.stream());
                            dst.shared = std::move(*tensor);
                        }
                        // The trainer read epoch is installed on the current (render) stream,
                        // while SLAM live display kernels may produce tensors on a non-default stream.
                        waitUploadStreamOnTensor(src);
                        const auto full_src = convert_slice(src);
                        if (dst.shared.size(0) == n_rows) {
                            dst.shared.copy_from(full_src);
                        } else if (n_rows > 0) {
                            dst.shared.slice(0, 0, n_rows).copy_from(full_src);
                        }
                        copied = true;
                    }
                } catch (const std::exception& e) {
                    LOG_WARN("Point-cloud {} device copy failed, using host staging: {}", what, e.what());
                    device_copy_failed = true;
                }
                if (copied && defer_sync) {
                    *defer_sync = true;
                } else if (upload_stream.valid() && !upload_stream.synchronize()) {
                    return failure(std::format("upload stream synchronize failed: {}", upload_stream.lastError()));
                }
            }
            if (copied) {
                destroyBuffer(allocator, dst.staged);
                return {};
            }
            dst.shared = {};
            const auto host = convert_slice(src).to(lfs::core::Device::CPU).contiguous();
            if (auto r = uploadInto(cb, usage, host.data_ptr(), host.bytes(), dst.staged, what); !r) {
                return failure(std::move(r.error()));
            }
            return {};
        }

        // Packs [N, 3] UInt8 or Float32 colors into 4-byte-per-point R8G8B8A8_UNORM.
        [[nodiscard]] lfs::Result<void> uploadColorsRgba8(
            VkCommandBuffer cb,
            const lfs::core::Tensor& src,
            PointBuffer& dst,
            const std::vector<std::pair<std::size_t, std::size_t>>* const dirty_ranges,
            const bool growable,
            const bool incremental,
            bool* const defer_sync = nullptr) {
            const auto failure = [](std::string detail) {
                return lfs::Result<void>::failure(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::Internal,
                    .domain = lfs::ErrorDomain::Vulkan,
                    .user_message = "Point-cloud color upload failed.",
                    .detail = std::format("colors: {}", detail),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            };
            const std::size_t n_rows = src.size(0);
            const bool use_dirty = incremental && dirty_ranges && !dirty_ranges->empty();
            if (use_dirty) {
                for (const auto& [begin, count] : *dirty_ranges) {
                    if (count == 0 || begin > n_rows || count > n_rows - begin) {
                        return failure("Invalid point-cloud color dirty range");
                    }
                }
            }
            constexpr VkBufferUsageFlags kUsage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
            bool copied = false;
            if (!device_copy_failed && context->externalMemoryInteropEnabled()) {
                try {
                    if (!upload_stream.valid() && !upload_stream.init()) {
                        throw std::runtime_error(upload_stream.lastError());
                    }
                    const bool shape_compatible =
                        dst.shared.is_valid() &&
                        dst.shared.dtype() == lfs::core::DataType::Int32 &&
                        dst.shared.ndim() == 1;
                    const bool can_patch =
                        use_dirty && shape_compatible && dst.shared.size(0) >= n_rows;
                    if (can_patch) {
                        waitUploadStreamOnTensor(src);
                        auto* const dst_ptr = reinterpret_cast<std::uint32_t*>(dst.shared.ptr<std::int32_t>());
                        for (const auto& [begin, count] : *dirty_ranges) {
                            lfs::core::cuda::pack_point_cloud_colors_rgba8_cuda(
                                src, dst_ptr + begin, begin, count, upload_stream.stream());
                        }
                        copied = true;
                    } else {
                        const bool exact_fit = shape_compatible && dst.shared.size(0) == n_rows;
                        const bool capacity_fit = growable && shape_compatible && dst.shared.size(0) >= n_rows;
                        if (!exact_fit && !capacity_fit) {
                            const std::size_t alloc_rows =
                                growable
                                    ? std::max<std::size_t>(
                                          n_rows,
                                          dst.shared.is_valid() ? dst.shared.size(0) * 2 : n_rows)
                                    : n_rows;
                            dst.shared = {};
                            auto tensor = makeVulkanExternalTensor(
                                *context,
                                lfs::core::TensorShape{std::max<std::size_t>(alloc_rows, 1)},
                                lfs::core::DataType::Int32,
                                std::max<std::size_t>(alloc_rows, 1),
                                "point_cloud.colors_rgba8",
                                kUsage);
                            if (!tensor) {
                                throw std::runtime_error(tensor.error());
                            }
                            tensor->set_stream(upload_stream.stream());
                            dst.shared = std::move(*tensor);
                        }
                        waitUploadStreamOnTensor(src);
                        auto* const dst_ptr = reinterpret_cast<std::uint32_t*>(dst.shared.ptr<std::int32_t>());
                        lfs::core::cuda::pack_point_cloud_colors_rgba8_cuda(
                            src, dst_ptr, 0, n_rows, upload_stream.stream());
                        copied = true;
                    }
                } catch (const std::exception& e) {
                    LOG_WARN("Point-cloud colors RGBA8 device pack failed, using host staging: {}", e.what());
                    device_copy_failed = true;
                }
                if (copied && defer_sync) {
                    *defer_sync = true;
                } else if (upload_stream.valid() && !upload_stream.synchronize()) {
                    return failure(std::format("upload stream synchronize failed: {}", upload_stream.lastError()));
                }
            }
            if (copied) {
                destroyBuffer(allocator, dst.staged);
                return {};
            }
            dst.shared = {};
            const lfs::core::Tensor cpu_src =
                src.device() == lfs::core::Device::CPU ? src : src.to(lfs::core::Device::CPU);
            std::vector<std::uint32_t> packed(std::max<std::size_t>(n_rows, 1), 0xFF000000u);
            lfs::core::cuda::pack_point_cloud_colors_rgba8_host(cpu_src, packed.data(), 0, n_rows);
            if (auto r = uploadInto(cb, kUsage, packed.data(), packed.size() * sizeof(std::uint32_t),
                                    dst.staged, "colors");
                !r) {
                return failure(std::move(r.error()));
            }
            return {};
        }

        // Uploads a per-point mask as packed UInt8 (1 byte/point, padded to 4-byte uint32 alignment).
        [[nodiscard]] lfs::Result<void> uploadMaskBytes(
            VkCommandBuffer cb,
            const lfs::core::Tensor& src,
            PointBuffer& dst,
            const char* const what) {
            const auto failure = [what](std::string detail) {
                return lfs::Result<void>::failure(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::Internal,
                    .domain = lfs::ErrorDomain::Vulkan,
                    .user_message = "Point-cloud mask upload failed.",
                    .detail = std::format("{}: {}", what, detail),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            };
            const lfs::core::Tensor flat = src.flatten();
            const std::size_t n_points = flat.numel();
            const std::size_t padded_bytes = ((n_points + 3u) & ~std::size_t{3u});
            const std::size_t alloc_bytes = std::max<std::size_t>(padded_bytes, 4u);
            const auto as_u8 = [&]() -> lfs::core::Tensor {
                if (flat.dtype() == lfs::core::DataType::UInt8) {
                    return flat;
                }
                return flat.to(lfs::core::DataType::UInt8);
            };

            bool copied = false;
            if (!device_copy_failed && context->externalMemoryInteropEnabled()) {
                try {
                    if (!upload_stream.valid() && !upload_stream.init()) {
                        throw std::runtime_error(upload_stream.lastError());
                    }
                    const bool exact_fit =
                        dst.shared.is_valid() &&
                        dst.shared.dtype() == lfs::core::DataType::UInt8 &&
                        dst.shared.ndim() == 1 &&
                        dst.shared.size(0) == alloc_bytes;
                    if (!exact_fit) {
                        dst.shared = {};
                        auto tensor = makeVulkanExternalTensor(
                            *context,
                            lfs::core::TensorShape{alloc_bytes},
                            lfs::core::DataType::UInt8,
                            alloc_bytes,
                            std::format("point_cloud.{}", what).c_str(),
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                        if (!tensor) {
                            throw std::runtime_error(tensor.error());
                        }
                        tensor->set_stream(upload_stream.stream());
                        dst.shared = std::move(*tensor);
                    }
                    lfs::core::waitForCUDAStream(upload_stream.stream(), lfs::core::getCurrentCUDAStream());
                    const lfs::core::Tensor u8_src = as_u8();
                    if (n_points > 0) {
                        dst.shared.slice(0, 0, n_points).copy_from(u8_src);
                    }
                    if (alloc_bytes > n_points) {
                        const cudaError_t err = cudaMemsetAsync(
                            dst.shared.ptr<std::uint8_t>() + n_points,
                            0,
                            alloc_bytes - n_points,
                            upload_stream.stream());
                        if (err != cudaSuccess) {
                            throw std::runtime_error(cudaGetErrorString(err));
                        }
                    }
                    copied = true;
                } catch (const std::exception& e) {
                    LOG_WARN("Point-cloud {} device copy failed, using host staging: {}", what, e.what());
                    device_copy_failed = true;
                }
                if (upload_stream.valid() && !upload_stream.synchronize()) {
                    return failure(std::format("upload stream synchronize failed: {}", upload_stream.lastError()));
                }
            }
            if (copied) {
                destroyBuffer(allocator, dst.staged);
                return {};
            }
            dst.shared = {};
            const lfs::core::Tensor host_u8 =
                (flat.device() == lfs::core::Device::CPU ? as_u8() : as_u8().to(lfs::core::Device::CPU))
                    .contiguous();
            std::vector<std::uint8_t> padded(alloc_bytes, 0);
            if (n_points > 0) {
                std::memcpy(padded.data(), host_u8.ptr<std::uint8_t>(), n_points);
            }
            if (auto r = uploadInto(cb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, padded.data(),
                                    padded.size(), dst.staged, what);
                !r) {
                return failure(std::move(r.error()));
            }
            return {};
        }

        void ensureIndirectBuffers(const std::size_t chunk_count) {
            const VkDeviceSize cmd_bytes =
                std::max<VkDeviceSize>(chunk_count * sizeof(VkDrawIndirectCommand), kPlaceholderSize);
            constexpr VkBufferUsageFlags kCmdUsage =
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
            if (cache.indirect_fast.buffer == VK_NULL_HANDLE || cache.indirect_fast.size < cmd_bytes) {
                if (!createDeviceBuffer(allocator, cmd_bytes, kCmdUsage, cache.indirect_fast,
                                        "vulkan.point_cloud.buffer", "indirect_fast")) {
                    throw std::runtime_error("Failed to allocate fast indirect draw buffer");
                }
            }
            if (cache.indirect_disk.buffer == VK_NULL_HANDLE || cache.indirect_disk.size < cmd_bytes) {
                if (!createDeviceBuffer(allocator, cmd_bytes, kCmdUsage, cache.indirect_disk,
                                        "vulkan.point_cloud.buffer", "indirect_disk")) {
                    throw std::runtime_error("Failed to allocate disk indirect draw buffer");
                }
            }
            if (cache.indirect_counts.buffer == VK_NULL_HANDLE) {
                if (!createDeviceBuffer(allocator, kPlaceholderSize, kCmdUsage, cache.indirect_counts,
                                        "vulkan.point_cloud.buffer", "indirect_counts")) {
                    throw std::runtime_error("Failed to allocate indirect draw-count buffer");
                }
            }
        }

        // Attempts GPU Morton spatial chunking for large point clouds.
        // Returns true on success, false to fall back cleanly to linear upload.
        bool tryUploadSpatialChunks(
            const RenderRequest& req,
            const std::size_t n_points,
            const bool has_indices,
            const bool need_point_order) {
            if (device_copy_failed || !context->externalMemoryInteropEnabled() ||
                !context->multiDrawIndirectEnabled() ||
                n_points < lfs::core::cuda::kPointCloudChunkThreshold ||
                n_points > std::numeric_limits<std::uint32_t>::max()) {
                return false;
            }
            const std::size_t chunk_count =
                (n_points + lfs::core::cuda::kPointCloudChunkSize - 1) /
                lfs::core::cuda::kPointCloudChunkSize;
            const auto reset_spatial_cache_for_linear_fallback = [&]() {
                cache.chunk_meta.shared = {};
                cache.point_order.shared = {};
                cache.cached_chunk_count = 0;
                cache.cached_spatial_chunked = false;
                cache.cached_has_point_order = false;
                cache.cached_spatial_has_indices = false;
                // Spatial buffers may have been reallocated or partially written in
                // Morton order before failing; force a clean full linear re-upload.
                cache.cached_positions_ptr = nullptr;
                cache.cached_positions_count = 0;
                cache.cached_colors_ptr = nullptr;
                cache.cached_colors_count = 0;
                cache.cached_transform_indices_ptr = nullptr;
                cache.cached_transform_indices_count = 0;
                graphics_descriptors_valid = false;
                cull_descriptors_valid = false;
            };

            try {
                if (!upload_stream.valid() && !upload_stream.init()) {
                    throw std::runtime_error(upload_stream.lastError());
                }

                const auto ensure_ext = [&](PointBuffer& dst, const lfs::core::TensorShape& shape,
                                            const lfs::core::DataType dtype,
                                            const VkBufferUsageFlags usage,
                                            const char* const label) {
                    const bool same =
                        dst.shared.is_valid() && dst.shared.dtype() == dtype &&
                        dst.shared.shape() == shape;
                    if (!same) {
                        dst.shared = {};
                        auto tensor = makeVulkanExternalTensor(
                            *context, shape, dtype, shape[0], label, usage);
                        if (!tensor) {
                            throw std::runtime_error(tensor.error());
                        }
                        tensor->set_stream(upload_stream.stream());
                        dst.shared = std::move(*tensor);
                    }
                    destroyBuffer(allocator, dst.staged);
                };

                ensure_ext(cache.positions, lfs::core::TensorShape{n_points, std::size_t{3}},
                           lfs::core::DataType::Float32, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                           "point_cloud.spatial.positions");
                ensure_ext(cache.colors, lfs::core::TensorShape{n_points},
                           lfs::core::DataType::Int32, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                           "point_cloud.spatial.colors_rgba8");
                ensure_ext(cache.chunk_meta, lfs::core::TensorShape{chunk_count * 8},
                           lfs::core::DataType::Int32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           "point_cloud.spatial.chunks");
                if (has_indices) {
                    ensure_ext(cache.transform_indices, lfs::core::TensorShape{n_points},
                               lfs::core::DataType::Int32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               "point_cloud.spatial.transform_indices");
                } else {
                    cache.transform_indices.shared = {};
                }
                if (need_point_order) {
                    ensure_ext(cache.point_order, lfs::core::TensorShape{n_points},
                               lfs::core::DataType::Int32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               "point_cloud.spatial.point_order");
                } else {
                    cache.point_order.shared = {};
                    destroyBuffer(allocator, cache.point_order.staged);
                }

                ensureIndirectBuffers(chunk_count);

                LOG_TIMER_THRESHOLD("point_cloud.render.spatial_build", 1.0);
                lfs::core::waitForCUDAStream(upload_stream.stream(), lfs::core::getCurrentCUDAStream());
                const bool built = lfs::core::cuda::build_spatial_point_chunks(
                    *req.positions,
                    *req.colors,
                    has_indices ? req.transform_indices : nullptr,
                    cache.positions.shared.ptr<float>(),
                    reinterpret_cast<std::uint32_t*>(cache.colors.shared.ptr<std::int32_t>()),
                    has_indices ? cache.transform_indices.shared.ptr<std::int32_t>() : nullptr,
                    need_point_order
                        ? reinterpret_cast<std::uint32_t*>(cache.point_order.shared.ptr<std::int32_t>())
                        : nullptr,
                    reinterpret_cast<lfs::core::cuda::PointCloudChunkMeta*>(
                        cache.chunk_meta.shared.ptr<std::int32_t>()),
                    n_points,
                    upload_stream.stream());
                if (!upload_stream.synchronize()) {
                    throw std::runtime_error(upload_stream.lastError());
                }
                if (!built) {
                    reset_spatial_cache_for_linear_fallback();
                    return false;
                }
                cache.cached_chunk_count = chunk_count;
                cache.cached_spatial_chunked = true;
                cache.cached_has_point_order = need_point_order;
                cache.cached_spatial_has_indices = has_indices;
                return true;
            } catch (const std::exception& e) {
                LOG_WARN("Point-cloud spatial chunk build failed, falling back to linear upload: {}", e.what());
                reset_spatial_cache_for_linear_fallback();
                return false;
            }
        }

        std::expected<void, std::string> uploadIfChanged(VkCommandBuffer cb,
                                                         const RenderRequest& req) {
            LOG_TIMER_THRESHOLD("point_cloud.render.upload_if_changed", 1.0);
            if (!req.positions || !req.colors) {
                return std::unexpected<std::string>("RenderRequest is missing positions/colors");
            }
            if (!req.positions->is_valid() || req.positions->ndim() != 2 ||
                req.positions->size(1) != 3) {
                return std::unexpected<std::string>("positions must be [N, 3] float");
            }
            if (!req.colors->is_valid() || req.colors->ndim() != 2 ||
                req.colors->size(1) != 3 ||
                req.colors->size(0) != req.positions->size(0)) {
                return std::unexpected<std::string>("colors must match positions [N, 3]");
            }

            const std::size_t n_points = static_cast<std::size_t>(req.positions->size(0));
            if (req.deleted_mask && req.deleted_mask->is_valid() &&
                req.deleted_mask->numel() != n_points) {
                return std::unexpected<std::string>("deleted mask must match positions");
            }

            // model_transforms (CPU vector of mat4)
            const std::vector<glm::mat4> empty_transforms;
            const auto& transforms = req.model_transforms ? *req.model_transforms : empty_transforms;
            const bool transforms_changed =
                cache.cached_n_transforms != transforms.size() ||
                cache.cached_transforms != transforms;
            if (transforms_changed || cache.transforms.buffer == VK_NULL_HANDLE) {
                if (!transforms.empty()) {
                    if (auto r = uploadInto(cb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            transforms.data(), transforms.size() * sizeof(glm::mat4),
                                            cache.transforms, "transforms");
                        !r) {
                        return r;
                    }
                } else if (cache.transforms.buffer == VK_NULL_HANDLE) {
                    if (!createDeviceBuffer(allocator,
                                            kPlaceholderSize,
                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            cache.transforms,
                                            "vulkan.point_cloud.buffer",
                                            "transforms.placeholder")) {
                        return std::unexpected<std::string>("Failed to allocate transforms placeholder");
                    }
                }
                cache.cached_transforms = transforms;
                cache.cached_n_transforms = transforms.size();
            }

            const std::size_t expected_indices_count =
                (cache.cached_n_transforms > 0 && req.transform_indices &&
                 req.transform_indices->is_valid() &&
                 req.transform_indices->numel() == n_points)
                    ? n_points
                    : 0;
            const bool has_indices = expected_indices_count > 0;
            const void* idx_key = has_indices ? req.transform_indices->data_ptr() : nullptr;
            const lfs::core::DataType idx_dtype =
                has_indices ? req.transform_indices->dtype() : lfs::core::DataType::Int32;
            const bool idx_same_identity =
                has_indices &&
                binding(cache.transform_indices).buffer != VK_NULL_HANDLE &&
                idx_key == cache.cached_transform_indices_ptr &&
                idx_dtype == cache.cached_transform_indices_dtype;
            const bool indices_changed =
                has_indices
                    ? (req.force_full_upload || !idx_same_identity || cache.cached_transform_indices_count != n_points)
                    : (cache.cached_transform_indices_count != 0);

            const void* pos_key = req.positions->ptr<float>();
            const void* col_key = req.colors->data_ptr();
            const lfs::core::DataType col_dtype = req.colors->dtype();
            const bool pos_same_identity =
                pos_key == cache.cached_positions_ptr && binding(cache.positions).buffer != VK_NULL_HANDLE;
            const bool col_same_identity =
                col_key == cache.cached_colors_ptr &&
                cache.cached_colors_dtype == col_dtype &&
                binding(cache.colors).buffer != VK_NULL_HANDLE;
            const bool pos_changed =
                !pos_same_identity || cache.cached_positions_count != n_points ||
                cache.cached_positions_revision != req.positions_revision;
            const bool col_changed =
                !col_same_identity || cache.cached_colors_count != n_points ||
                cache.cached_colors_revision != req.colors_revision;

            std::size_t dirty_total = 0;
            if (req.dirty_ranges) {
                for (const auto& [begin, count] : *req.dirty_ranges) {
                    dirty_total += count;
                }
            }
            const bool is_partial_dirty =
                !req.force_full_upload && req.dirty_ranges && !req.dirty_ranges->empty() &&
                dirty_total < n_points;
            const bool pos_incremental_ok =
                !pos_changed ||
                (cache.cached_positions_revision > 0 &&
                 req.positions_revision == cache.cached_positions_revision + 1);
            const bool col_incremental_ok =
                !col_changed ||
                (cache.cached_colors_revision > 0 &&
                 req.colors_revision == cache.cached_colors_revision + 1);
            const bool incremental =
                !cache.cached_spatial_chunked &&
                pos_same_identity && col_same_identity &&
                cache.cached_positions_count == cache.cached_colors_count &&
                cache.cached_positions_count <= n_points &&
                (pos_changed || col_changed) &&
                pos_incremental_ok && col_incremental_ok &&
                !req.force_full_upload && req.dirty_ranges && !req.dirty_ranges->empty();

            const auto now = std::chrono::steady_clock::now();
            constexpr auto kStreamingSpatialSettleDelay = std::chrono::milliseconds(1000);
            if (is_partial_dirty) {
                cache.streaming_linear_mode = true;
                cache.last_streaming_update = now;
            } else if (req.dirty_ranges == nullptr) {
                cache.streaming_linear_mode = false;
            } else if (cache.streaming_linear_mode) {
                if (pos_changed || col_changed || indices_changed) {
                    cache.last_streaming_update = now;
                } else if (now - cache.last_streaming_update >= kStreamingSpatialSettleDelay) {
                    cache.streaming_linear_mode = false;
                }
            }

            const bool need_point_order =
                hasPointMask(req.selection_mask, n_points) ||
                hasPointMask(req.deleted_mask, n_points) ||
                hasPointMask(req.preview_selection_mask, n_points);
            const bool can_spatial_chunk =
                !device_copy_failed && context->externalMemoryInteropEnabled() &&
                context->multiDrawIndirectEnabled() &&
                !req.prefer_linear_streaming &&
                !is_partial_dirty && !incremental && !cache.streaming_linear_mode &&
                n_points >= lfs::core::cuda::kPointCloudChunkThreshold;
            const bool spatial_needs_rebuild =
                can_spatial_chunk &&
                (pos_changed || col_changed || indices_changed ||
                 !cache.cached_spatial_chunked ||
                 (need_point_order && !cache.cached_has_point_order) ||
                 (has_indices != cache.cached_spatial_has_indices));

            LOG_PERF("point_cloud.render reuse=false points={} linear_hint={} forced={} pos_changed={} col_changed={} indices_changed={} incremental={} dirty_rows={} spatial_rebuild={}",
                     n_points, req.prefer_linear_streaming, req.force_full_upload, pos_changed, col_changed,
                     indices_changed, incremental, dirty_total, spatial_needs_rebuild);
            const bool was_spatial_chunked = cache.cached_spatial_chunked;
            bool uploaded_spatially = false;
            if (spatial_needs_rebuild) {
                uploaded_spatially = tryUploadSpatialChunks(req, n_points, has_indices, need_point_order);
                if (uploaded_spatially) {
                    cache.cached_positions_ptr = pos_key;
                    cache.cached_positions_count = n_points;
                    cache.cached_positions_revision = req.positions_revision;
                    cache.cached_colors_ptr = col_key;
                    cache.cached_colors_count = n_points;
                    cache.cached_colors_dtype = col_dtype;
                    cache.cached_colors_revision = req.colors_revision;
                    cache.cached_transform_indices_ptr = idx_key;
                    cache.cached_transform_indices_dtype = idx_dtype;
                    cache.cached_transform_indices_count = expected_indices_count;
                }
            }

            const bool spatial_fallback = spatial_needs_rebuild && !uploaded_spatially;
            const bool leave_spatial =
                !uploaded_spatially && was_spatial_chunked &&
                (spatial_fallback || pos_changed || col_changed || indices_changed || is_partial_dirty ||
                 n_points < lfs::core::cuda::kPointCloudChunkThreshold);
            if (leave_spatial) {
                cache.chunk_meta.shared = {};
                cache.point_order.shared = {};
                cache.cached_chunk_count = 0;
                cache.cached_spatial_chunked = false;
                cache.cached_has_point_order = false;
                cache.cached_spatial_has_indices = false;
                graphics_descriptors_valid = false;
                cull_descriptors_valid = false;
            }

            if (!uploaded_spatially && !cache.cached_spatial_chunked) {
                const bool need_pos_upload = pos_changed || leave_spatial || spatial_fallback;
                const bool need_col_upload = col_changed || leave_spatial || spatial_fallback;
                const bool need_idx_upload = has_indices && (indices_changed || leave_spatial || spatial_fallback);
                const bool linear_incremental = incremental && !leave_spatial && !spatial_fallback;
                // Full replacements can still be part of a live stream. Keep capacity
                // across resets even when there are no dirty ranges to patch.
                const bool growable = req.prefer_linear_streaming || req.dirty_ranges != nullptr;
                bool linear_needs_sync = false;

                if (need_pos_upload) {
                    if (auto r = uploadPoints(cb, *req.positions, lfs::core::DataType::Float32,
                                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, cache.positions, "positions",
                                              req.dirty_ranges, growable, linear_incremental, false, &linear_needs_sync);
                        !r) {
                        if (linear_needs_sync && upload_stream.valid())
                            (void)upload_stream.synchronize();
                        return std::unexpected(std::string(r.error().detail()));
                    }
                    cache.cached_positions_ptr = pos_key;
                    cache.cached_positions_count = n_points;
                    cache.cached_positions_revision = req.positions_revision;
                }

                // Pack [N, 3] UInt8 or Float32 colors into 4-byte R8G8B8A8_UNORM.
                if (need_col_upload) {
                    if (auto r = uploadColorsRgba8(cb, *req.colors, cache.colors,
                                                   req.dirty_ranges, growable, linear_incremental, &linear_needs_sync);
                        !r) {
                        if (linear_needs_sync && upload_stream.valid())
                            (void)upload_stream.synchronize();
                        return std::unexpected(std::string(r.error().detail()));
                    }
                    cache.cached_colors_ptr = col_key;
                    cache.cached_colors_count = n_points;
                    cache.cached_colors_dtype = col_dtype;
                    cache.cached_colors_revision = req.colors_revision;
                }

                if (need_idx_upload) {
                    const bool idx_incremental =
                        linear_incremental && idx_same_identity &&
                        cache.cached_transform_indices_count <= n_points;
                    if (auto r = uploadPoints(cb, req.transform_indices->flatten(),
                                              lfs::core::DataType::Int32,
                                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                              cache.transform_indices, "transform indices",
                                              req.dirty_ranges, growable, idx_incremental, false, &linear_needs_sync);
                        !r) {
                        if (linear_needs_sync && upload_stream.valid())
                            (void)upload_stream.synchronize();
                        return std::unexpected(std::string(r.error().detail()));
                    }
                    cache.cached_transform_indices_ptr = idx_key;
                    cache.cached_transform_indices_dtype = idx_dtype;
                    cache.cached_transform_indices_count = n_points;
                } else if (!has_indices) {
                    cache.cached_transform_indices_ptr = nullptr;
                    cache.cached_transform_indices_dtype = lfs::core::DataType::Int32;
                    cache.cached_transform_indices_count = 0;
                }

                if (linear_needs_sync && upload_stream.valid()) {
                    LOG_TIMER_THRESHOLD("point_cloud.render.linear_upload_sync", 1.0);
                    if (!upload_stream.synchronize())
                        return std::unexpected(
                            std::format("Point-cloud upload stream synchronize failed: {}", upload_stream.lastError()));
                }
            }

            // visibility_mask (vector<bool> -> uint32 SSBO)
            std::vector<std::uint32_t> vis_host;
            if (req.node_visibility_mask && !req.node_visibility_mask->empty()) {
                vis_host.reserve(req.node_visibility_mask->size());
                for (bool b : *req.node_visibility_mask) {
                    vis_host.push_back(b ? 1u : 0u);
                }
            }
            const bool visibility_changed = vis_host != cache.cached_visibility;
            if (visibility_changed || cache.visibility.buffer == VK_NULL_HANDLE) {
                if (!vis_host.empty()) {
                    if (auto r = uploadInto(cb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            vis_host.data(), vis_host.size() * sizeof(std::uint32_t),
                                            cache.visibility, "visibility");
                        !r) {
                        return r;
                    }
                } else if (cache.visibility.buffer == VK_NULL_HANDLE) {
                    if (!createDeviceBuffer(allocator,
                                            kPlaceholderSize,
                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            cache.visibility,
                                            "vulkan.point_cloud.buffer",
                                            "visibility.placeholder")) {
                        return std::unexpected<std::string>("Failed to allocate visibility placeholder");
                    }
                }
                cache.cached_visibility = std::move(vis_host);
                cache.cached_n_visibility = cache.cached_visibility.size();
            }

            const auto upload_mask_if_changed =
                [&](const lfs::core::Tensor* const mask,
                    PointBuffer& buffer,
                    const char* const what,
                    const void*& cached_ptr,
                    std::size_t& cached_id,
                    std::size_t& cached_count,
                    std::uint64_t* cached_revision,
                    const std::uint64_t revision = 0) -> std::expected<std::size_t, std::string> {
                if (!hasPointMask(mask, n_points)) {
                    cached_ptr = nullptr;
                    cached_id = 0;
                    cached_count = 0;
                    if (cached_revision) {
                        *cached_revision = 0;
                    }
                    return std::size_t{0};
                }

                const void* const mask_ptr = mask;
                const std::size_t mask_id = mask->debug_id();
                const bool changed =
                    binding(buffer).buffer == VK_NULL_HANDLE ||
                    cached_ptr != mask_ptr ||
                    cached_id != mask_id ||
                    cached_count != n_points ||
                    (cached_revision && *cached_revision != revision);
                if (changed) {
                    if (auto r = uploadMaskBytes(cb, *mask, buffer, what); !r) {
                        return std::unexpected(std::string(r.error().detail()));
                    }
                    cached_ptr = mask_ptr;
                    cached_id = mask_id;
                    cached_count = n_points;
                    if (cached_revision) {
                        *cached_revision = revision;
                    }
                }
                return n_points;
            };

            auto selection_count = upload_mask_if_changed(
                req.selection_mask,
                cache.selection_mask,
                "selection mask",
                cache.cached_selection_mask_ptr,
                cache.cached_selection_mask_id,
                cache.cached_selection_mask_count,
                &cache.cached_selection_revision,
                req.selection_revision);
            if (!selection_count) {
                return std::unexpected(selection_count.error());
            }
            auto deleted_count = upload_mask_if_changed(
                req.deleted_mask,
                cache.deleted_mask,
                "deleted mask",
                cache.cached_deleted_mask_ptr,
                cache.cached_deleted_mask_id,
                cache.cached_deleted_mask_count,
                &cache.cached_deleted_mask_revision,
                req.deleted_mask_revision);
            if (!deleted_count) {
                return std::unexpected(deleted_count.error());
            }
            auto preview_count = upload_mask_if_changed(
                req.preview_selection_mask,
                cache.preview_selection_mask,
                "preview selection mask",
                cache.cached_preview_selection_mask_ptr,
                cache.cached_preview_selection_mask_id,
                cache.cached_preview_selection_mask_count,
                &cache.cached_preview_selection_revision,
                req.preview_selection_revision);
            if (!preview_count) {
                return std::unexpected(preview_count.error());
            }

            const bool overlay_active = *selection_count > 0 || *preview_count > 0;
            if (overlay_active) {
                const auto default_colors = lfs::rendering::defaultSelectionColorTable();
                const auto& colors = req.selection_colors ? *req.selection_colors : default_colors;
                const bool colors_changed =
                    !cache.cached_selection_colors_valid ||
                    cache.selection_colors.buffer == VK_NULL_HANDLE ||
                    cache.cached_selection_colors != colors;
                if (colors_changed) {
                    static_assert(sizeof(glm::vec4) == sizeof(float) * 4);
                    if (auto r = uploadInto(cb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            colors.data(), colors.size() * sizeof(glm::vec4),
                                            cache.selection_colors, "selection colors");
                        !r) {
                        return r;
                    }
                    cache.cached_selection_colors = colors;
                    cache.cached_selection_colors_valid = true;
                }
            }

            // A few hundred bytes, uploaded only when the outline changes.
            if (hasCropPolygon(req) &&
                (cache.crop_polygon.buffer == VK_NULL_HANDLE ||
                 !std::ranges::equal(cache.cached_crop_polygon, req.crop_polygon->vertices))) {
                static_assert(sizeof(glm::vec2) == sizeof(float) * 2);
                if (auto r = uploadInto(cb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, req.crop_polygon->vertices.data(),
                                        req.crop_polygon->vertices.size_bytes(), cache.crop_polygon, "crop polygon");
                    !r) {
                    return r;
                }
                cache.cached_crop_polygon.assign(req.crop_polygon->vertices.begin(), req.crop_polygon->vertices.end());
            }

            // 96 bytes that follow the filter's camera, uploaded only when they change.
            if (req.view_volume) {
                const ViewVolumeGpu volume = makeViewVolumeGpu(*req.view_volume);
                if (cache.view_volume.buffer == VK_NULL_HANDLE || !cache.cached_view_volume_valid ||
                    std::memcmp(&cache.cached_view_volume, &volume, sizeof(volume)) != 0) {
                    cache.cached_view_volume_valid = false;
                    if (auto r = uploadInto(cb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &volume, sizeof(volume),
                                            cache.view_volume, "view volume");
                        !r) {
                        return r;
                    }
                    cache.cached_view_volume = volume;
                    cache.cached_view_volume_valid = true;
                }
            }

            return {};
        }

        void updateDescriptorSet(const bool has_polygon, const bool has_view_volume) {
            const DescriptorBinding unused = managedBinding(placeholder);
            const DescriptorBinding transforms_binding =
                (cache.cached_n_transforms > 0 && cache.transforms.buffer != VK_NULL_HANDLE)
                    ? managedBinding(cache.transforms)
                    : unused;
            const DescriptorBinding raw_indices = bindingWithGen(cache.transform_indices);
            const DescriptorBinding indices_binding =
                (cache.cached_transform_indices_count > 0 && raw_indices.info.buffer != VK_NULL_HANDLE)
                    ? raw_indices
                    : unused;
            const DescriptorBinding visibility_binding =
                (cache.cached_n_visibility > 0 && cache.visibility.buffer != VK_NULL_HANDLE)
                    ? managedBinding(cache.visibility)
                    : unused;
            const bool has_selection_colors =
                cache.cached_selection_colors_valid &&
                cache.selection_colors.buffer != VK_NULL_HANDLE;
            const DescriptorBinding selection_colors_binding =
                has_selection_colors ? managedBinding(cache.selection_colors) : unused;
            const DescriptorBinding crop_polygon_binding =
                (has_polygon && cache.crop_polygon.buffer != VK_NULL_HANDLE)
                    ? managedBinding(cache.crop_polygon)
                    : unused;
            const DescriptorBinding view_volume_binding =
                (has_view_volume && cache.view_volume.buffer != VK_NULL_HANDLE)
                    ? managedBinding(cache.view_volume)
                    : unused;
            const DescriptorBinding raw_point_order = bindingWithGen(cache.point_order);
            const DescriptorBinding point_order_binding =
                (cache.cached_spatial_chunked && cache.cached_has_point_order &&
                 raw_point_order.info.buffer != VK_NULL_HANDLE)
                    ? raw_point_order
                    : unused;

            std::array<DescriptorBinding, kDescriptorBindingCount> bindings{};
            bindings[kBindingModelTransforms] = transforms_binding;
            bindings[kBindingTransformIndices] = indices_binding;
            bindings[kBindingVisibility] = visibility_binding;
            bindings[kBindingSelectionMask] =
                cache.cached_selection_mask_count > 0 ? bindingWithGen(cache.selection_mask) : unused;
            bindings[kBindingPreviewSelectionMask] =
                cache.cached_preview_selection_mask_count > 0
                    ? bindingWithGen(cache.preview_selection_mask)
                    : unused;
            bindings[kBindingSelectionColors] = selection_colors_binding;
            bindings[kBindingDeletedMask] =
                cache.cached_deleted_mask_count > 0 ? bindingWithGen(cache.deleted_mask) : unused;
            bindings[kBindingCropPolygon] = crop_polygon_binding;
            bindings[kBindingPointOrder] = point_order_binding;
            bindings[kBindingViewVolume] = view_volume_binding;

            const auto same_binding = [](const DescriptorBinding& a, const DescriptorBinding& b) {
                return a.generation != 0 &&
                       a.generation == b.generation &&
                       a.info.buffer == b.info.buffer &&
                       a.info.offset == b.info.offset &&
                       a.info.range == b.info.range;
            };
            bool graphics_dirty = !graphics_descriptors_valid;
            for (std::size_t i = 0; !graphics_dirty && i < bindings.size(); ++i) {
                if (!same_binding(bindings[i], last_graphics_buffers[i])) {
                    graphics_dirty = true;
                }
            }
            if (graphics_dirty) {
                std::array<VkWriteDescriptorSet, kDescriptorBindingCount> writes{};
                for (std::uint32_t i = 0; i < writes.size(); ++i) {
                    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[i].dstSet = descriptor_set;
                    writes[i].dstBinding = i;
                    writes[i].descriptorCount = 1;
                    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[i].pBufferInfo = &bindings[i].info;
                }
                vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(writes.size()),
                                       writes.data(), 0, nullptr);
                last_graphics_buffers = bindings;
                graphics_descriptors_valid = true;
            }

            if (cache.cached_spatial_chunked && cache.cached_chunk_count > 0) {
                std::array<DescriptorBinding, kCullBindingCount> cull_bindings{};
                cull_bindings[kCullBindingChunks] = bindingWithGen(cache.chunk_meta);
                cull_bindings[kCullBindingTransforms] = transforms_binding;
                cull_bindings[kCullBindingVisibility] = visibility_binding;
                cull_bindings[kCullBindingFastDraws] = managedBinding(cache.indirect_fast);
                cull_bindings[kCullBindingDiskDraws] = managedBinding(cache.indirect_disk);
                cull_bindings[kCullBindingDrawCounts] = managedBinding(cache.indirect_counts);
                cull_bindings[kCullBindingViewVolume] = view_volume_binding;

                bool cull_dirty = !cull_descriptors_valid;
                for (std::size_t i = 0; !cull_dirty && i < cull_bindings.size(); ++i) {
                    if (!same_binding(cull_bindings[i], last_cull_buffers[i])) {
                        cull_dirty = true;
                    }
                }
                if (cull_dirty) {
                    std::array<VkWriteDescriptorSet, kCullBindingCount> cull_writes{};
                    for (std::uint32_t i = 0; i < cull_writes.size(); ++i) {
                        cull_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        cull_writes[i].dstSet = cull_descriptor_set;
                        cull_writes[i].dstBinding = i;
                        cull_writes[i].descriptorCount = 1;
                        cull_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        cull_writes[i].pBufferInfo = &cull_bindings[i].info;
                    }
                    vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(cull_writes.size()),
                                           cull_writes.data(), 0, nullptr);
                    last_cull_buffers = cull_bindings;
                    cull_descriptors_valid = true;
                }
            }
        }

        [[nodiscard]] bool hasCachedGeometryLocked() const {
            if (!initialized || cache.cached_positions_count == 0) {
                return false;
            }
            const auto pos = binding(cache.positions);
            const auto col = binding(cache.colors);
            return pos.buffer != VK_NULL_HANDLE && col.buffer != VK_NULL_HANDLE;
        }

        // Pure-Vulkan upload for dynamic view-side overlays used when reusing
        // cached point geometry without touching CUDA tensors or streams.
        [[nodiscard]] lfs::Result<void> uploadCachedOverlayBuffers(VkCommandBuffer cb,
                                                                   const RenderRequest& req) {
            const auto fail = [](std::string detail) {
                return lfs::Result<void>::failure(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::Internal,
                    .domain = lfs::ErrorDomain::Vulkan,
                    .user_message = "Point-cloud cached overlay upload failed.",
                    .detail = std::move(detail),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            };
            if (hasCropPolygon(req) &&
                (cache.crop_polygon.buffer == VK_NULL_HANDLE ||
                 !std::ranges::equal(cache.cached_crop_polygon, req.crop_polygon->vertices))) {
                static_assert(sizeof(glm::vec2) == sizeof(float) * 2);
                if (auto r = uploadInto(cb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, req.crop_polygon->vertices.data(),
                                        req.crop_polygon->vertices.size_bytes(), cache.crop_polygon, "crop polygon");
                    !r) {
                    return fail(std::move(r.error()));
                }
                cache.cached_crop_polygon.assign(req.crop_polygon->vertices.begin(), req.crop_polygon->vertices.end());
            }

            if (req.view_volume) {
                const ViewVolumeGpu volume = makeViewVolumeGpu(*req.view_volume);
                if (cache.view_volume.buffer == VK_NULL_HANDLE || !cache.cached_view_volume_valid ||
                    std::memcmp(&cache.cached_view_volume, &volume, sizeof(volume)) != 0) {
                    cache.cached_view_volume_valid = false;
                    if (auto r = uploadInto(cb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &volume, sizeof(volume),
                                            cache.view_volume, "view volume");
                        !r) {
                        return fail(std::move(r.error()));
                    }
                    cache.cached_view_volume = volume;
                    cache.cached_view_volume_valid = true;
                }
            }

            return {};
        }

        std::expected<RenderResult, std::string> doRender(const RenderRequest& req,
                                                          OutputSlot output_slot,
                                                          const bool reuse_cached_buffers = false,
                                                          const VulkanContext* const expected_context = nullptr) {
            std::lock_guard<std::mutex> command_lock(command_mutex);
            if (reuse_cached_buffers) {
                if (!initialized || context == nullptr ||
                    (expected_context != nullptr && context != expected_context) ||
                    !hasCachedGeometryLocked()) {
                    return std::unexpected<std::string>(
                        "Point-cloud cached render requested without uploaded geometry");
                }
            }
            const std::size_t slot_idx = static_cast<std::size_t>(output_slot);
            if (slot_idx >= kSlotCount) {
                return std::unexpected<std::string>(std::format(
                    "Point-cloud render output slot is out of range (output_slot={}, slot_count={}) ({}:{})",
                    slot_idx,
                    kSlotCount,
                    __FILE__,
                    __LINE__));
            }
            if (req.size.x <= 0 || req.size.y <= 0) {
                return std::unexpected<std::string>(std::format(
                    "Point-cloud render size must be positive (observed_width={}, observed_height={}, output_slot={}) ({}:{})",
                    req.size.x,
                    req.size.y,
                    slot_idx,
                    __FILE__,
                    __LINE__));
            }

            auto& slot = slots[slot_idx];
            const auto& bg = req.background_color;
            const glm::vec4 clear = req.transparent_background ? glm::vec4(0.0f) : glm::vec4(bg.r, bg.g, bg.b, 1.0f);
            if (canReuseDraw(req, slot, clear)) {
                LOG_PERF("point_cloud.render reuse=true points={}", cache.cached_positions_count);
                return last_draw;
            }
            // A failed attempt can partially change input bindings.
            last_draw = {};

            // Wait for the previous frame on this renderer to finish before
            // touching slot resources — the cb is shared across slots and a
            // size change would otherwise destroy images the in-flight submit
            // is still sampling. (C4: bounded prewait.)
            {
                LOG_TIMER_THRESHOLD("point_cloud.render.prewait", 1.0);
                auto wait_ctx = makeWaitContext("point_cloud.render.prewait");
                auto wait_outcome = lfs::rendering::wait_fence_bounded(
                    device,
                    fence,
                    std::stop_token{},
                    lfs::rendering::VulkanWaitPolicy{},
                    wait_ctx);
                if (!wait_outcome.has_value() ||
                    *wait_outcome != lfs::rendering::WaitOutcome::Ready) {
                    return std::unexpected<std::string>(
                        formatFenceWaitUnexpected("render prewait", wait_outcome));
                }
            }

            // Retire completed depth-snapshot transfers and ensure any pending
            // snapshot reading this slot finishes before we clear/overwrite it.
            if (depth_snapshot.state == DepthSnapshot::State::Pending) {
                VkResult depth_status = vkGetFenceStatus(device, depth_snapshot.fence);
                if (depth_status == VK_NOT_READY && depth_snapshot.target == output_slot) {
                    LOG_TIMER_THRESHOLD("point_cloud.render.depth_snapshot_prewait", 1.0);
                    auto depth_wait_ctx = makeWaitContext("point_cloud.render.depth_snapshot_prewait");
                    auto depth_outcome = lfs::rendering::wait_fence_bounded(
                        device,
                        depth_snapshot.fence,
                        std::stop_token{},
                        lfs::rendering::VulkanWaitPolicy{},
                        depth_wait_ctx);
                    if (!depth_outcome.has_value() ||
                        *depth_outcome != lfs::rendering::WaitOutcome::Ready) {
                        return std::unexpected<std::string>(
                            formatFenceWaitUnexpected("depth snapshot prewait", depth_outcome));
                    }
                    depth_status = VK_SUCCESS;
                }
                if (depth_status == VK_SUCCESS) {
                    depth_snapshot.state = DepthSnapshot::State::Empty;
                    if (depth_snapshot.staging.allocation != VK_NULL_HANDLE) {
                        const VkResult inv = vmaInvalidateAllocation(
                            allocator, depth_snapshot.staging.allocation, 0, VK_WHOLE_SIZE);
                        if (inv == VK_SUCCESS) {
                            depth_snapshot.state = DepthSnapshot::State::Ready;
                        }
                    }
                    for (auto& retired : retired_depth_outputs) {
                        destroySlot(retired);
                    }
                    retired_depth_outputs.clear();
                } else if (depth_status != VK_NOT_READY) {
                    return std::unexpected<std::string>(
                        vkError("vkGetFenceStatus(point-cloud depth)", depth_status));
                }
            }

            const bool will_recreate = slot.color_image == VK_NULL_HANDLE ||
                                       slot.depth_image == VK_NULL_HANDLE ||
                                       slot.size != req.size;
            if (will_recreate) {
                // pcFence covers this renderer's CB only; the context's frame CB also
                // samples slot.color_image and must finish before destroySlot frees it.
                if (!context->waitForSubmittedFrames()) {
                    return std::unexpected<std::string>(
                        std::format("waitForSubmittedFrames failed before slot recreate: {}",
                                    context->lastError()));
                }
            }
            if (auto ensure = ensureOutputImages(slot, req.size); !ensure) {
                return std::unexpected<std::string>(ensure.error());
            }
            for (auto& s : pending_stagings) {
                destroyBuffer(allocator, s);
            }
            pending_stagings.clear();
            VkResult r = vkResetCommandBuffer(command_buffer, 0);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError("vkResetCommandBuffer", r));
            }

            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            r = vkBeginCommandBuffer(command_buffer, &bi);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError("vkBeginCommandBuffer", r));
            }

            const std::size_t stagings_before = pending_stagings.size();
            std::string upload_error;
            if (reuse_cached_buffers) {
                if (auto u = uploadCachedOverlayBuffers(command_buffer, req); !u) {
                    upload_error = std::string(u.error().detail());
                }
            } else {
                if (auto u = uploadIfChanged(command_buffer, req); !u) {
                    upload_error = std::move(u.error());
                }
            }
            if (!upload_error.empty()) {
                const VkResult end_result = vkEndCommandBuffer(command_buffer);
                if (end_result != VK_SUCCESS) {
                    LOG_ERROR("Vulkan: {}",
                              formatVkCheckFailure(
                                  "vkEndCommandBuffer(command_buffer)",
                                  end_result,
                                  std::format("Point-cloud upload error cleanup could not end command-buffer recording (command_buffer={:#x}, upload_error={})",
                                              vkHandleValue(command_buffer),
                                              upload_error),
                                  __FILE__,
                                  __LINE__));
                }
                return std::unexpected<std::string>(std::move(upload_error));
            }
            const bool used_transfer_cb = pending_stagings.size() > stagings_before;

            // Make host-staged transfer copies visible to compute cull and vertex stages.
            if (used_transfer_cb) {
                VkMemoryBarrier2 xfer_to_shader{};
                xfer_to_shader.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                xfer_to_shader.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                xfer_to_shader.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                xfer_to_shader.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                              VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                                              VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
                xfer_to_shader.dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                                               VK_ACCESS_2_SHADER_READ_BIT;
                VkDependencyInfo xfer_dependency{};
                xfer_dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                xfer_dependency.memoryBarrierCount = 1;
                xfer_dependency.pMemoryBarriers = &xfer_to_shader;
                vkCmdPipelineBarrier2(command_buffer, &xfer_dependency);
            }

            updateDescriptorSet(hasCropPolygon(req), req.view_volume.has_value());

            const VkDescriptorBufferInfo positions = binding(cache.positions);
            const VkDescriptorBufferInfo colors = binding(cache.colors);
            VkDeviceSize vbuf_offsets[2] = {positions.offset, colors.offset};
            VkBuffer vbufs[2] = {positions.buffer, colors.buffer};
            if (vbufs[0] == VK_NULL_HANDLE || vbufs[1] == VK_NULL_HANDLE ||
                cache.cached_positions_count > std::numeric_limits<std::uint32_t>::max() ||
                positions.range < cache.cached_positions_count * sizeof(float) * 3u ||
                colors.range < cache.cached_positions_count * sizeof(std::uint32_t)) {
                const std::string error = std::format(
                    "Point-cloud draw requires non-null vertex buffers, a 32-bit vertex count, and allocations large enough for all vertices (positions_buffer={:#x}, positions_size={}, colors_buffer={:#x}, colors_size={}, vertex_count={}, maximum_vertex_count={}, required_positions_bytes={}, required_colors_bytes={}) ({}:{})",
                    vkHandleValue(vbufs[0]),
                    positions.range,
                    vkHandleValue(vbufs[1]),
                    colors.range,
                    cache.cached_positions_count,
                    std::numeric_limits<std::uint32_t>::max(),
                    cache.cached_positions_count * sizeof(float) * 3u,
                    cache.cached_positions_count * sizeof(std::uint32_t),
                    __FILE__,
                    __LINE__);
                const VkResult cleanup_result = vkEndCommandBuffer(command_buffer);
                if (cleanup_result != VK_SUCCESS) {
                    LOG_ERROR("Vulkan: {}",
                              vkError("vkEndCommandBuffer(command_buffer)",
                                      cleanup_result,
                                      std::format("Point-cloud invalid-draw cleanup could not end command-buffer recording (command_buffer={:#x})",
                                                  vkHandleValue(command_buffer))));
                }
                return std::unexpected<std::string>(error);
            }

            // 64 is the lower bound of Vulkan's guaranteed pointSizeRange; the
            // shader clamps gl_PointSize to this so very-near points don't
            // exceed device limits.
            PushConstants push{};
            writePushConstants(push, req,
                               kMaxPointSize,
                               static_cast<int>(cache.cached_n_transforms),
                               static_cast<int>(cache.cached_n_visibility),
                               cache.cached_transform_indices_count > 0,
                               cache.cached_selection_mask_count > 0,
                               cache.cached_preview_selection_mask_count > 0,
                               cache.cached_deleted_mask_count > 0,
                               hasCropPolygon(req),
                               cache.cached_spatial_chunked && cache.cached_has_point_order);
            // Hash the depth-affecting state, not the frame counter: UI-only
            // redraws can reuse the completed snapshot while the mouse moves.
            std::uint64_t identity = 1469598103934665603ull;
            const auto hash = [&](const void* data, std::size_t size) {
                const auto* bytes = static_cast<const unsigned char*>(data);
                for (std::size_t i = 0; i < size; ++i)
                    identity = (identity ^ bytes[i]) * 1099511628211ull;
            };
            hash(&push, sizeof(push));
            if (reuse_cached_buffers) {
                hash(&cache.cached_positions_ptr, sizeof(cache.cached_positions_ptr));
                hash(&cache.cached_positions_revision, sizeof(cache.cached_positions_revision));
                hash(&cache.cached_deleted_mask_revision, sizeof(cache.cached_deleted_mask_revision));
                hash(&cache.cached_selection_revision, sizeof(cache.cached_selection_revision));
                hash(&cache.cached_preview_selection_revision, sizeof(cache.cached_preview_selection_revision));
                if (!cache.cached_transforms.empty())
                    hash(cache.cached_transforms.data(), cache.cached_transforms.size() * sizeof(glm::mat4));
                if (!cache.cached_visibility.empty())
                    hash(cache.cached_visibility.data(), cache.cached_visibility.size() * sizeof(std::uint32_t));
            } else {
                hash(&req.positions, sizeof(req.positions));
                hash(&req.positions_revision, sizeof(req.positions_revision));
                hash(&req.deleted_mask_revision, sizeof(req.deleted_mask_revision));
                hash(&req.selection_revision, sizeof(req.selection_revision));
                hash(&req.preview_selection_revision, sizeof(req.preview_selection_revision));
                if (req.model_transforms)
                    hash(req.model_transforms->data(), req.model_transforms->size() * sizeof(glm::mat4));
                if (req.node_visibility_mask)
                    for (const bool visible : *req.node_visibility_mask)
                        hash(&visible, sizeof(visible));
            }
            if (hasCropPolygon(req))
                hash(req.crop_polygon->vertices.data(), req.crop_polygon->vertices.size_bytes());
            if (req.view_volume) {
                const ViewVolumeGpu volume = makeViewVolumeGpu(*req.view_volume);
                hash(&volume, sizeof(volume));
            }
            slot.depth_identity = identity;

            const bool use_spatial_cull =
                cache.cached_spatial_chunked && cache.cached_chunk_count > 0 &&
                cull_pipeline != VK_NULL_HANDLE;
            const bool use_compact_indirect =
                use_spatial_cull && context->drawIndirectCountEnabled();
            if (use_spatial_cull) {
                const auto chunk_count = static_cast<std::uint32_t>(cache.cached_chunk_count);
                if (use_compact_indirect) {
                    vkCmdFillBuffer(command_buffer, cache.indirect_counts.buffer, 0,
                                    sizeof(std::uint32_t) * 2u, 0u);
                    VkMemoryBarrier2 fill_to_cull{};
                    fill_to_cull.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                    fill_to_cull.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                    fill_to_cull.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    fill_to_cull.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    fill_to_cull.dstAccessMask =
                        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
                    VkDependencyInfo fill_dep{};
                    fill_dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                    fill_dep.memoryBarrierCount = 1;
                    fill_dep.pMemoryBarriers = &fill_to_cull;
                    vkCmdPipelineBarrier2(command_buffer, &fill_dep);
                }

                PushConstants cull_push = push;
                cull_push.counts[3] = static_cast<int>(chunk_count);
                if (use_compact_indirect) {
                    cull_push.counts[2] |= kFlagCompactIndirect;
                }
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        cull_pipeline_layout, 0, 1, &cull_descriptor_set, 0, nullptr);
                vkCmdPushConstants(command_buffer, cull_pipeline_layout,
                                   VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cull_push), &cull_push);
                vkCmdDispatch(command_buffer, (chunk_count + 63u) / 64u, 1u, 1u);

                VkMemoryBarrier2 cull_to_indirect{};
                cull_to_indirect.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                cull_to_indirect.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                cull_to_indirect.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
                cull_to_indirect.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
                cull_to_indirect.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
                VkDependencyInfo cull_dep{};
                cull_dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                cull_dep.memoryBarrierCount = 1;
                cull_dep.pMemoryBarriers = &cull_to_indirect;
                vkCmdPipelineBarrier2(command_buffer, &cull_dep);
            }

            // Transition output images for rendering.
            context->imageBarriers().transitionImage(command_buffer, slot.color_image,
                                                     slot.image_generation,
                                                     VK_IMAGE_ASPECT_COLOR_BIT,
                                                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            context->imageBarriers().transitionImage(command_buffer, slot.depth_image,
                                                     slot.image_generation,
                                                     VK_IMAGE_ASPECT_DEPTH_BIT,
                                                     VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);

            VkClearValue color_clear{};
            color_clear.color = VkClearColorValue{{clear.r, clear.g, clear.b, clear.a}};
            VkClearValue depth_clear{};
            depth_clear.depthStencil = {1.0f, 0};

            VkRenderingAttachmentInfo color_attach{};
            color_attach.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            color_attach.imageView = slot.color_view;
            color_attach.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color_attach.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            color_attach.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            color_attach.clearValue = color_clear;

            VkRenderingAttachmentInfo depth_attach{};
            depth_attach.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depth_attach.imageView = slot.depth_view;
            depth_attach.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth_attach.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depth_attach.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depth_attach.clearValue = depth_clear;

            VkRect2D area{};
            area.extent = {static_cast<std::uint32_t>(req.size.x),
                           static_cast<std::uint32_t>(req.size.y)};

            VkRenderingInfo rendering{};
            rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            rendering.renderArea = area;
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = 1;
            rendering.pColorAttachments = &color_attach;
            rendering.pDepthAttachment = &depth_attach;

            vkCmdBeginRendering(command_buffer, &rendering);

            VkViewport vp{};
            vp.x = 0.0f;
            vp.y = 0.0f;
            vp.width = static_cast<float>(req.size.x);
            vp.height = static_cast<float>(req.size.y);
            vp.minDepth = 0.0f;
            vp.maxDepth = 1.0f;
            vkCmdSetViewport(command_buffer, 0, 1, &vp);
            vkCmdSetScissor(command_buffer, 0, 1, &area);

            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);
            vkCmdBindVertexBuffers(command_buffer, 0, 2, vbufs, vbuf_offsets);
            vkCmdPushConstants(command_buffer, pipeline_layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(push), &push);

            if (use_spatial_cull) {
                const auto chunk_count = static_cast<std::uint32_t>(cache.cached_chunk_count);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_fast);
                if (use_compact_indirect) {
                    vkCmdDrawIndirectCount(command_buffer, cache.indirect_fast.buffer, 0,
                                           cache.indirect_counts.buffer, 0,
                                           chunk_count, sizeof(VkDrawIndirectCommand));
                } else {
                    vkCmdDrawIndirect(command_buffer, cache.indirect_fast.buffer, 0,
                                      chunk_count, sizeof(VkDrawIndirectCommand));
                }
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                if (use_compact_indirect) {
                    vkCmdDrawIndirectCount(command_buffer, cache.indirect_disk.buffer, 0,
                                           cache.indirect_counts.buffer, sizeof(std::uint32_t),
                                           chunk_count, sizeof(VkDrawIndirectCommand));
                } else {
                    vkCmdDrawIndirect(command_buffer, cache.indirect_disk.buffer, 0,
                                      chunk_count, sizeof(VkDrawIndirectCommand));
                }
            } else {
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                const std::uint32_t vertex_count =
                    static_cast<std::uint32_t>(cache.cached_positions_count);
                vkCmdDraw(command_buffer, vertex_count, 1, 0, 0);
            }

            vkCmdEndRendering(command_buffer);

            // Transition both outputs to SHADER_READ_ONLY for downstream sampling.
            context->imageBarriers().transitionImage(command_buffer, slot.color_image,
                                                     slot.image_generation,
                                                     VK_IMAGE_ASPECT_COLOR_BIT,
                                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            context->imageBarriers().transitionImage(command_buffer, slot.depth_image,
                                                     slot.image_generation,
                                                     VK_IMAGE_ASPECT_DEPTH_BIT,
                                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

            const VkImageLayout previous_color_layout = slot.color_layout;
            const VkImageLayout previous_depth_layout = slot.depth_layout;
            const auto restore_tracked_layouts = [&]() {
                context->imageBarriers().registerImage(slot.color_image,
                                                       slot.image_generation,
                                                       VK_IMAGE_ASPECT_COLOR_BIT,
                                                       previous_color_layout);
                context->imageBarriers().registerImage(slot.depth_image,
                                                       slot.image_generation,
                                                       VK_IMAGE_ASPECT_DEPTH_BIT,
                                                       previous_depth_layout);
            };

            r = vkEndCommandBuffer(command_buffer);
            if (r != VK_SUCCESS) {
                restore_tracked_layouts();
                return std::unexpected<std::string>(vkError("vkEndCommandBuffer", r));
            }

            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &command_buffer;

            // Phase 7C-P2 Appendix A.1: ResetPreWaitReplacement lifecycle.
            {
                using lfs::rendering::apply_submission_transition;
                using lfs::rendering::SubmissionTransition;
                auto begin = apply_submission_transition(
                    submission_state_,
                    SubmissionTransition::BeginLifecycle,
                    kPointCloudFencePolicy);
                if (!begin) {
                    restore_tracked_layouts();
                    return std::unexpected<std::string>(std::format(
                        "Point-cloud render SubmissionState T0 BeginLifecycle failed (detail={})",
                        begin.error().detail()));
                }
            }

            r = vkResetFences(device, 1, &fence);
            if (r != VK_SUCCESS) {
                // Binding Ruling 1: reset-failure replace is OUTSIDE SubmissionState
                // (no transition; lifecycle restarts at T0 with the fresh fence).
                restore_tracked_layouts();
                (void)replaceFenceSignaled("vkResetFences", r);
                return std::unexpected<std::string>(vkError("vkResetFences", r));
            }
            {
                using lfs::rendering::apply_submission_transition;
                using lfs::rendering::SubmissionTransition;
                auto fence_reset = apply_submission_transition(
                    submission_state_,
                    SubmissionTransition::FenceReset,
                    kPointCloudFencePolicy);
                if (!fence_reset) {
                    restore_tracked_layouts();
                    // Fence is unsignaled after successful reset but state machine
                    // rejected T1 — replace defensively so the next prewait sees
                    // a signaled fence (same recovery shape as a poisoned fence).
                    (void)replaceFenceSignaled("SubmissionState T1 FenceReset",
                                               VK_ERROR_INITIALIZATION_FAILED);
                    return std::unexpected<std::string>(std::format(
                        "Point-cloud render SubmissionState T1 FenceReset failed (detail={})",
                        fence_reset.error().detail()));
                }
            }
            const VkQueue submit_queue = context->graphicsQueue();
            if (submit_queue == VK_NULL_HANDLE || command_buffer == VK_NULL_HANDLE ||
                fence == VK_NULL_HANDLE || si.commandBufferCount != 1 ||
                si.pCommandBuffers == nullptr || si.pCommandBuffers[0] != command_buffer) {
                const std::string error = std::format(
                    "Point-cloud render submit requires a non-null queue, one expected command buffer, and a non-null fence (queue={:#x}, command_buffer={:#x}, fence={:#x}, command_buffer_count={}, command_buffer_array={:#x}, submitted_command_buffer={:#x}, wait_semaphore_count={}, signal_semaphore_count={}) ({}:{})",
                    vkHandleValue(submit_queue),
                    vkHandleValue(command_buffer),
                    vkHandleValue(fence),
                    si.commandBufferCount,
                    reinterpret_cast<std::uintptr_t>(si.pCommandBuffers),
                    si.pCommandBuffers != nullptr ? vkHandleValue(si.pCommandBuffers[0]) : 0,
                    si.waitSemaphoreCount,
                    si.signalSemaphoreCount,
                    __FILE__,
                    __LINE__);
                restore_tracked_layouts();
                rejectSubmissionAndMaybeReplace("point-cloud render submit integrity check",
                                                VK_ERROR_INITIALIZATION_FAILED);
                return std::unexpected<std::string>(error);
            }
            r = lfs::rendering::vk_queue_submit_synced(submit_queue, 1, &si, fence);
            if (r != VK_SUCCESS) {
                restore_tracked_layouts();
                rejectSubmissionAndMaybeReplace("vkQueueSubmit", r);
                return std::unexpected<std::string>(vkError("vkQueueSubmit", r));
            }
            {
                using lfs::rendering::apply_submission_transition;
                using lfs::rendering::SubmissionTransition;
                auto accepted = apply_submission_transition(
                    submission_state_,
                    SubmissionTransition::SubmitAccepted,
                    kPointCloudFencePolicy);
                if (!accepted) {
                    // Submit already queued — do not replace (would manufacture readiness).
                    LOG_ERROR(
                        "Point-cloud render SubmissionState T4 SubmitAccepted illegal after "
                        "successful vkQueueSubmit (detail={})",
                        accepted.error().detail());
                }
            }

            slot.color_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            slot.depth_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            slot.generation = nextOutputImageGeneration();
            slot.clip_to_view = req.view * glm::inverse(req.view_projection);
            slot.pixel_geometry = req.pixel_geometry.valid()
                                      ? req.pixel_geometry
                                      : lfs::rendering::ArtifactPixelGeometry{
                                            .storage_size = slot.size,
                                            .full_raster_size = slot.size,
                                            .storage_origin = {0, 0},
                                        };
            slot.orthographic = req.orthographic;

            RenderResult result{};
            result.image = slot.color_image;
            result.image_view = slot.color_view;
            result.image_layout = slot.color_layout;
            result.generation = slot.generation;
            result.depth_image = slot.depth_image;
            result.depth_image_view = slot.depth_view;
            result.depth_image_layout = slot.depth_layout;
            result.depth_generation = slot.generation;
            result.size = slot.size;
            result.flip_y = false;
            if (cacheableDraw(req)) {
                last_push = push;
                last_clear = clear;
                last_draw = result;
            }
            return result;
        }

        std::expected<std::shared_ptr<lfs::core::Tensor>, std::string> readOutputImage(
            VulkanContext& ctx,
            OutputSlot output_slot,
            const PointCloudVulkanRenderer::DepthSampleRequest* depth_request = nullptr,
            bool uint8_rgba = false,
            lfs::rendering::DepthSample* depth_sample_out = nullptr) {
            std::lock_guard<std::mutex> command_lock(command_mutex);
            if (!initialized || context == nullptr) {
                return std::unexpected<std::string>("Point-cloud output readback requested before renderer initialization");
            }
            if (&ctx != context) {
                return std::unexpected<std::string>("Point-cloud output readback received a different Vulkan context");
            }

            const std::size_t slot_idx = static_cast<std::size_t>(output_slot);
            if (slot_idx >= kSlotCount) {
                return std::unexpected<std::string>(std::format(
                    "Point-cloud readback output slot is out of range (output_slot={}, slot_count={}) ({}:{})",
                    slot_idx,
                    kSlotCount,
                    __FILE__,
                    __LINE__));
            }
            auto& slot = slots[slot_idx];
            if (slot.color_image == VK_NULL_HANDLE || slot.size.x <= 0 || slot.size.y <= 0) {
                return std::unexpected<std::string>("Point-cloud output readback requested for an empty output slot");
            }

            glm::ivec2 depth_pixel{0, 0};
            if (depth_request) {
                const auto mapped = lfs::rendering::mapPixelCenterToArtifact(
                    depth_request->pixel, depth_request->source_size, slot.pixel_geometry);
                if (!mapped) {
                    return std::unexpected("Point-cloud depth pixel is outside the viewport");
                }
                depth_pixel = *mapped;
            }
            const auto image = depth_request ? slot.depth_image : slot.color_image;
            const auto aspect = depth_request ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;

            if (!ctx.waitForSubmittedFrames()) {
                return std::unexpected<std::string>(ctx.lastError());
            }
            // C5: bounded readback prewait.
            {
                auto wait_ctx = makeWaitContext("point_cloud.readback.prewait");
                auto wait_outcome = lfs::rendering::wait_fence_bounded(
                    device,
                    fence,
                    std::stop_token{},
                    lfs::rendering::VulkanWaitPolicy{},
                    wait_ctx);
                if (!wait_outcome.has_value() ||
                    *wait_outcome != lfs::rendering::WaitOutcome::Ready) {
                    return std::unexpected<std::string>(
                        formatFenceWaitUnexpected("readback prewait", wait_outcome));
                }
            }
            for (auto& s : pending_stagings) {
                destroyBuffer(allocator, s);
            }
            pending_stagings.clear();

            const VkDeviceSize byte_count =
                static_cast<VkDeviceSize>(depth_request ? 1 : slot.size.x) *
                static_cast<VkDeviceSize>(depth_request ? 1 : slot.size.y) *
                static_cast<VkDeviceSize>(4);
            if (byte_count == 0) {
                return std::unexpected<std::string>("Point-cloud output readback has zero bytes");
            }

            ScopedStagingBuffer staging{};
            staging.allocator = allocator;
            VkBufferCreateInfo buffer_info{};
            buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            buffer_info.size = byte_count;
            buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VmaAllocationCreateInfo alloc_info{};
            alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            alloc_info.flags =
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                VMA_ALLOCATION_CREATE_MAPPED_BIT;
            VkResult r = vmaCreateBuffer(
                allocator,
                &buffer_info,
                &alloc_info,
                &staging.buffer,
                &staging.allocation,
                &staging.allocation_info);
            if (r != VK_SUCCESS || staging.buffer == VK_NULL_HANDLE) {
                return std::unexpected<std::string>(vkError("vmaCreateBuffer(point-cloud readback)", r));
            }
            context->setDebugObjectNamef(VK_OBJECT_TYPE_BUFFER,
                                         staging.buffer,
                                         "point_cloud.output[{}].readback[{}]",
                                         slot_idx,
                                         byte_count);
            staging.vram_scope = "vulkan.point_cloud.readback_buffer";
            staging.vram_label = std::format("rgba:{}x{}", slot.size.x, slot.size.y);
            lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
                staging.vram_scope,
                staging.vram_label,
                static_cast<std::size_t>(staging.allocation_info.size));
            if (staging.allocation_info.pMappedData == nullptr ||
                staging.allocation_info.size < byte_count) {
                return std::unexpected<std::string>(std::format(
                    "Point-cloud readback staging allocation must be mapped and cover the copy (slot_index={}, buffer={:#x}, allocation={:#x}, mapped={:#x}, allocation_size={}, copy_size={}) ({}:{})",
                    slot_idx,
                    vkHandleValue(staging.buffer),
                    reinterpret_cast<std::uintptr_t>(staging.allocation),
                    reinterpret_cast<std::uintptr_t>(staging.allocation_info.pMappedData),
                    staging.allocation_info.size,
                    byte_count,
                    __FILE__,
                    __LINE__));
            }

            r = vkResetCommandBuffer(command_buffer, 0);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError("vkResetCommandBuffer(point-cloud readback)", r));
            }

            VkCommandBufferBeginInfo begin_info{};
            begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            r = vkBeginCommandBuffer(command_buffer, &begin_info);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError("vkBeginCommandBuffer(point-cloud readback)", r));
            }

            const VkImageLayout restore_layout =
                (depth_request ? slot.depth_layout : slot.color_layout) != VK_IMAGE_LAYOUT_UNDEFINED
                    ? (depth_request ? slot.depth_layout : slot.color_layout)
                    : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            ctx.imageBarriers().transitionImage(command_buffer,
                                                image,
                                                slot.image_generation,
                                                aspect,
                                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

            VkBufferImageCopy copy_region{};
            copy_region.imageSubresource.aspectMask = aspect;
            copy_region.imageOffset = {depth_pixel.x, depth_pixel.y, 0};
            copy_region.imageSubresource.layerCount = 1;
            copy_region.imageExtent = {
                static_cast<std::uint32_t>(depth_request ? 1 : slot.size.x),
                static_cast<std::uint32_t>(depth_request ? 1 : slot.size.y),
                1};
            vkCmdCopyImageToBuffer(command_buffer,
                                   image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   staging.buffer,
                                   1,
                                   &copy_region);

            ctx.imageBarriers().transitionImage(command_buffer,
                                                image,
                                                slot.image_generation,
                                                aspect,
                                                restore_layout);
            (depth_request ? slot.depth_layout : slot.color_layout) = restore_layout;

            r = vkEndCommandBuffer(command_buffer);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError("vkEndCommandBuffer(point-cloud readback)", r));
            }

            // Phase 7C-P2 Appendix A.1: ResetPreWaitReplacement lifecycle (readback).
            {
                using lfs::rendering::apply_submission_transition;
                using lfs::rendering::SubmissionTransition;
                auto begin = apply_submission_transition(
                    submission_state_,
                    SubmissionTransition::BeginLifecycle,
                    kPointCloudFencePolicy);
                if (!begin) {
                    return std::unexpected<std::string>(std::format(
                        "Point-cloud readback SubmissionState T0 BeginLifecycle failed (detail={})",
                        begin.error().detail()));
                }
            }

            r = vkResetFences(device, 1, &fence);
            if (r != VK_SUCCESS) {
                // Binding Ruling 1: reset-failure replace is OUTSIDE SubmissionState.
                (void)replaceFenceSignaled("vkResetFences(point-cloud readback)", r);
                return std::unexpected<std::string>(vkError("vkResetFences(point-cloud readback)", r));
            }
            {
                using lfs::rendering::apply_submission_transition;
                using lfs::rendering::SubmissionTransition;
                auto fence_reset = apply_submission_transition(
                    submission_state_,
                    SubmissionTransition::FenceReset,
                    kPointCloudFencePolicy);
                if (!fence_reset) {
                    (void)replaceFenceSignaled("SubmissionState T1 FenceReset(point-cloud readback)",
                                               VK_ERROR_INITIALIZATION_FAILED);
                    return std::unexpected<std::string>(std::format(
                        "Point-cloud readback SubmissionState T1 FenceReset failed (detail={})",
                        fence_reset.error().detail()));
                }
            }
            VkSubmitInfo submit_info{};
            submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submit_info.commandBufferCount = 1;
            submit_info.pCommandBuffers = &command_buffer;
            const VkQueue submit_queue = ctx.graphicsQueue();
            if (submit_queue == VK_NULL_HANDLE || command_buffer == VK_NULL_HANDLE ||
                fence == VK_NULL_HANDLE || submit_info.commandBufferCount != 1 ||
                submit_info.pCommandBuffers == nullptr ||
                submit_info.pCommandBuffers[0] != command_buffer) {
                const std::string error = std::format(
                    "Point-cloud readback submit requires a non-null queue, one expected command buffer, and a non-null fence (slot_index={}, queue={:#x}, command_buffer={:#x}, fence={:#x}, command_buffer_count={}, command_buffer_array={:#x}, submitted_command_buffer={:#x}, wait_semaphore_count={}, signal_semaphore_count={}) ({}:{})",
                    slot_idx,
                    vkHandleValue(submit_queue),
                    vkHandleValue(command_buffer),
                    vkHandleValue(fence),
                    submit_info.commandBufferCount,
                    reinterpret_cast<std::uintptr_t>(submit_info.pCommandBuffers),
                    submit_info.pCommandBuffers != nullptr
                        ? vkHandleValue(submit_info.pCommandBuffers[0])
                        : 0,
                    submit_info.waitSemaphoreCount,
                    submit_info.signalSemaphoreCount,
                    __FILE__,
                    __LINE__);
                rejectSubmissionAndMaybeReplace("point-cloud readback submit integrity check",
                                                VK_ERROR_INITIALIZATION_FAILED);
                return std::unexpected<std::string>(error);
            }
            r = lfs::rendering::vk_queue_submit_synced(submit_queue, 1, &submit_info, fence);
            if (r != VK_SUCCESS) {
                rejectSubmissionAndMaybeReplace("lfs::rendering::vk_queue_submit_synced(point-cloud readback)", r);
                return std::unexpected<std::string>(vkError("lfs::rendering::vk_queue_submit_synced(point-cloud readback)", r));
            }
            {
                using lfs::rendering::apply_submission_transition;
                using lfs::rendering::SubmissionTransition;
                auto accepted = apply_submission_transition(
                    submission_state_,
                    SubmissionTransition::SubmitAccepted,
                    kPointCloudFencePolicy);
                if (!accepted) {
                    LOG_ERROR(
                        "Point-cloud readback SubmissionState T4 SubmitAccepted illegal after "
                        "successful vkQueueSubmit (detail={})",
                        accepted.error().detail());
                }
            }
            // C6: bounded post-submit wait.
            {
                auto wait_ctx = makeWaitContext("point_cloud.readback.wait_fence");
                auto wait_outcome = lfs::rendering::wait_fence_bounded(
                    device,
                    fence,
                    std::stop_token{},
                    lfs::rendering::VulkanWaitPolicy{},
                    wait_ctx);
                if (!wait_outcome.has_value() ||
                    *wait_outcome != lfs::rendering::WaitOutcome::Ready) {
                    return std::unexpected<std::string>(
                        formatFenceWaitUnexpected("readback wait_fence", wait_outcome));
                }
            }

            r = vmaInvalidateAllocation(allocator, staging.allocation, 0, byte_count);
            if (r != VK_SUCCESS) {
                return std::unexpected<std::string>(vkError("vmaInvalidateAllocation(point-cloud readback)", r));
            }

            if (depth_request) {
                const float ndc = *static_cast<const float*>(staging.allocation_info.pMappedData);
                auto sample = lfs::rendering::DepthSample::background();
                if (std::isfinite(ndc) && ndc < 1.0f) {
                    // Vulkan stores clip Z/W directly. Use the submitted projection,
                    // including orthographic mode, rather than current UI settings.
                    const float nx = 2.0f * (depth_pixel.x + 0.5f) / slot.size.x - 1.0f;
                    const float ny = 2.0f * (depth_pixel.y + 0.5f) / slot.size.y - 1.0f;
                    const glm::vec4 view = slot.clip_to_view * glm::vec4(nx, ny, ndc, 1);
                    const float depth = -view.z / view.w;
                    sample = lfs::rendering::DepthSample::fromViewDepth(depth, slot.orthographic);
                }
                if (depth_sample_out) {
                    *depth_sample_out = sample;
                    return std::shared_ptr<lfs::core::Tensor>{};
                }
                const float raw_depth =
                    sample.hit() ? sample.view_depth : lfs::rendering::EMPTY_VIEW_DEPTH;
                return std::make_shared<lfs::core::Tensor>(lfs::core::Tensor::from_vector(
                    std::vector<float>{raw_depth}, {std::size_t{1}}, lfs::core::Device::CPU));
            }

            const auto* const rgba = static_cast<const std::uint8_t*>(staging.allocation_info.pMappedData);
            const int width = slot.size.x;
            const int height = slot.size.y;
            const std::size_t pixel_count =
                static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
            if (uint8_rgba) {
                auto tensor = lfs::core::Tensor::empty(
                    {static_cast<std::size_t>(height), static_cast<std::size_t>(width), std::size_t{4}},
                    lfs::core::Device::CPU,
                    lfs::core::DataType::UInt8);
                if (!tensor.is_valid() || !tensor.is_contiguous()) {
                    return std::unexpected<std::string>("Point-cloud output readback failed to allocate the image");
                }
                std::memcpy(tensor.ptr<std::uint8_t>(), rgba, pixel_count * 4u);
                return std::make_shared<lfs::core::Tensor>(std::move(tensor));
            }
            std::vector<float> hwc(pixel_count * 3u);
            for (std::size_t i = 0; i < pixel_count; ++i) {
                const std::size_t src = i * 4u;
                const std::size_t dst = i * 3u;
                hwc[dst] = static_cast<float>(rgba[src]) / 255.0f;
                hwc[dst + 1u] = static_cast<float>(rgba[src + 1u]) / 255.0f;
                hwc[dst + 2u] = static_cast<float>(rgba[src + 2u]) / 255.0f;
            }

            auto tensor = lfs::core::Tensor::from_vector(
                hwc,
                {static_cast<std::size_t>(height), static_cast<std::size_t>(width), std::size_t{3}},
                lfs::core::Device::CPU);
            return std::make_shared<lfs::core::Tensor>(std::move(tensor));
        }
    };

    PointCloudVulkanRenderer::PointCloudVulkanRenderer()
        : impl_(std::make_unique<Impl>()) {}

    PointCloudVulkanRenderer::~PointCloudVulkanRenderer() = default;

    bool PointCloudVulkanRenderer::hasCachedGeometry() const {
        std::lock_guard<std::mutex> lock(impl_->command_mutex);
        return impl_->hasCachedGeometryLocked();
    }

    std::expected<PointCloudVulkanRenderer::RenderResult, std::string>
    PointCloudVulkanRenderer::render(VulkanContext& context, const RenderRequest& request,
                                     OutputSlot output_slot) {
        if (auto r = impl_->ensureInitialized(context); !r) {
            return std::unexpected<std::string>(r.error());
        }
        return impl_->doRender(request, output_slot);
    }

    lfs::Result<PointCloudVulkanRenderer::RenderResult>
    PointCloudVulkanRenderer::renderCached(VulkanContext& context, const RenderRequest& request,
                                           OutputSlot output_slot) {
        auto result = impl_->doRender(request, output_slot, /*reuse_cached_buffers=*/true, &context);
        if (!result) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Vulkan,
                .user_message = "Cached point-cloud render unavailable.",
                .detail = std::move(result.error()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        return std::move(*result);
    }

    std::expected<std::shared_ptr<lfs::core::Tensor>, std::string>
    PointCloudVulkanRenderer::readOutputImage(
        VulkanContext& context, OutputSlot output_slot, bool uint8_rgba) {
        return impl_->readOutputImage(context, output_slot, nullptr, uint8_rgba);
    }

    lfs::Result<lfs::rendering::DepthSample> PointCloudVulkanRenderer::sampleDepthAtPixel(
        VulkanContext& context, const DepthSampleRequest& request) {
        if (request.nonblocking)
            return impl_->sampleDepthAsync(context, request);
        if (request.source_size.x <= 0 || request.source_size.y <= 0 ||
            request.pixel.x < 0 || request.pixel.y < 0 ||
            request.pixel.x >= request.source_size.x || request.pixel.y >= request.source_size.y) {
            return lfs::rendering::DepthSample::unavailable();
        }
        auto sample = lfs::rendering::DepthSample::unavailable();
        auto result = impl_->readOutputImage(context, request.output_slot, &request, false, &sample);
        if (!result)
            return Impl::depthSampleError(std::move(result.error()));
        return sample;
    }

    bool PointCloudVulkanRenderer::takeRefinementRequest() {
        std::lock_guard lock(impl_->command_mutex);
        return std::exchange(impl_->depth_snapshot.redraw, false);
    }

    void PointCloudVulkanRenderer::reset() {
        impl_->destroy();
    }

} // namespace lfs::vis
