/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "point_cloud_vulkan_renderer.hpp"
#include "core/tensor_vulkan_interop.hpp"
#include "vulkan_scene_output.hpp"
#include <unordered_map>
#include <unordered_set>

#include "core/crop_polygon.hpp"
#include "core/logger.hpp"
#include "core/tensor_export.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "python/python_runtime.hpp"
#include "rendering/output_slot_ring.hpp"
#include "rendering/vulkan_buffer_copy.hpp"
#include "rendering/vulkan_wait.hpp"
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
        constexpr std::size_t kPlaceholderSize = 16;
        constexpr std::uint32_t kBindingModelTransforms = 0;
        constexpr std::uint32_t kBindingTransformIndices = 1;
        constexpr std::uint32_t kBindingVisibility = 2;
        constexpr std::uint32_t kBindingSelectionMask = 3;
        constexpr std::uint32_t kBindingPreviewSelectionMask = 4;
        constexpr std::uint32_t kBindingSelectionColors = 5;
        constexpr std::uint32_t kBindingDeletedMask = 6;
        constexpr std::uint32_t kBindingVertexAddresses = 7;
        constexpr std::uint32_t kBindingCropPolygon = 8;
        constexpr std::uint32_t kBindingPointOrder = 9;
        constexpr std::uint32_t kBindingViewVolume = 10;
        constexpr std::uint32_t kDescriptorBindingCount = 11;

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
            kFlagViewVolumeWindow = 1 << 18,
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

        // The push constants are full, so the depth filter lives in its own storage
        // buffer: six vec4 mirroring view_volume[] in point_cloud.vert and
        // point_cloud_cull.comp.
        struct ViewVolumeGpu {
            float to_local[16]; // world -> box, column-major; a window keeps (scale xy, NDC center xy) in the first four
            float min[4];       // xyz = min, w unused
            float max[4];       // xyz = max, w unused
        };
        static_assert(sizeof(ViewVolumeGpu) == 6 * 4 * sizeof(float));

        struct ManagedBuffer {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkDeviceSize size = 0;
            VkBufferUsageFlags usage = 0;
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
                    vram_scope = std::move(other.vram_scope);
                    vram_label = std::move(other.vram_label);
                }
                return *this;
            }
        };

        struct PointBuffer {
            lfs::core::Tensor shared;
            lfs::core::TensorVulkanBuffer descriptor;
            ManagedBuffer staged;
        };

        [[nodiscard]] VkDescriptorBufferInfo binding(const PointBuffer& input) {
            if (input.shared.is_valid())
                return {static_cast<VkBuffer>(input.descriptor.buffer), input.descriptor.offset, input.descriptor.bytes};
            return {input.staged.buffer, 0, input.staged.size};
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

            lfs::rendering::copy_buffer_in_pieces(cb, staging_scratch.buffer, dst.buffer, bytes);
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
                if (req.view_volume->window) {
                    flags |= kFlagViewVolumeWindow;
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
            if (const auto& window = volume.window) {
                // In NDC the rectangle spans `scale` to either side of its center.
                const std::array rectangle{window->scale_x, window->scale_y,
                                           window->offset_x * (1.0f - window->scale_x),
                                           window->offset_y * (1.0f - window->scale_y)};
                std::memcpy(gpu.to_local, rectangle.data(), sizeof(rectangle));
            } else {
                std::memcpy(gpu.to_local, glm::value_ptr(volume.to_local), sizeof(gpu.to_local));
            }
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

        // Large clouds are drawn as Morton-ordered chunks that a compute pass culls and thins out.
        // KEEP IN SYNC: CHUNK_SIZE and ChunkMeta in point_cloud_cull.comp.
        constexpr std::size_t kChunkSize = 4096;
        constexpr int kChunkSizeBits = 12;
        constexpr std::size_t kChunkThreshold = 131072;
        constexpr std::size_t kChunkMetaFloats = 8;
        // Rows are converted in blocks of whole chunks, so a large cloud needs no second full copy.
        constexpr std::size_t kUploadBlockRows = 1024 * kChunkSize;

        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::GpuBackend;
        using lfs::core::Tensor;

        [[nodiscard]] Tensor asType(const Tensor& source, const DataType dtype) {
            return source.dtype() == dtype ? source : source.to(dtype);
        }

        [[nodiscard]] Tensor onBackend(const Tensor& source, const GpuBackend backend) {
            const auto current = lfs::core::gpu_backend_of(source);
            if (current == backend)
                return source;
            const lfs::core::GpuBackendScope scope(backend);
            return (current ? source.to(Device::CPU) : source).to(Device::GPU);
        }

        // [N, 3] UInt8 or Float32 colors as [N, 4] UInt8 RGBA with alpha 255.
        [[nodiscard]] Tensor packColors(const Tensor& source) {
            Tensor rgb = source;
            if (source.dtype() != DataType::UInt8) {
                const Tensor values = asType(source, DataType::Float32);
                rgb = (Tensor::where(values.isfinite(), values, Tensor::zeros_like(values)).clamp(0.0f, 1.0f) * 255.0f + 0.5f)
                          .floor()
                          .to(DataType::UInt8);
            }
            return Tensor::cat({rgb, Tensor::full({rgb.size(0), std::size_t{1}}, 255.0f, rgb.device(), DataType::UInt8)}, 1);
        }

        // Source row of every drawn row. Any prefix of a full chunk covers the whole chunk evenly,
        // because its Morton order is read with reversed index bits; the last, partial chunk is
        // always drawn whole. Points of one node stay together, as a chunk is culled with one transform.
        [[nodiscard]] Tensor chunkOrder(const Tensor& positions, const Tensor& nodes) {
            const std::size_t count = positions.size(0);
            Tensor order = lfs::core::morton_sort_indices(positions).to(DataType::Int32);
            if (nodes.is_valid())
                order = order.index_select(0, nodes.index_select(0, order).sort(0).second.to(DataType::Int32));
            const std::size_t whole = count / kChunkSize * kChunkSize;
            if (whole == 0)
                return order.contiguous();
            std::vector<int> reversed(kChunkSize);
            for (std::size_t i = 0; i < kChunkSize; ++i)
                for (int bit = 0; bit < kChunkSizeBits; ++bit)
                    reversed[i] |= static_cast<int>((i >> bit) & 1u) << (kChunkSizeBits - 1 - bit);
            const Tensor drawn = order.slice(0, 0, whole)
                                     .reshape({static_cast<int>(whole / kChunkSize), static_cast<int>(kChunkSize)})
                                     .index_select(1, Tensor::from_vector(reversed, {kChunkSize}, Device::GPU))
                                     .reshape({static_cast<int>(whole)});
            return (whole == count ? drawn : Tensor::cat({drawn, order.slice(0, whole, count)}, 0)).contiguous();
        }

        // ChunkMeta rows for `positions` [N, 3] and `nodes` [N] (or none), whose first row starts a chunk:
        // bounds of the finite points, point count (0 without finite points), and the node all points
        // share, or -1. Counts and nodes are exact as Float32.
        [[nodiscard]] Tensor chunkMeta(const Tensor& positions, const Tensor& nodes) {
            const auto summarize = [&](const std::size_t begin, const std::size_t end, const std::size_t size) {
                const int groups = static_cast<int>((end - begin) / size);
                const Tensor points = positions.slice(0, begin, end).reshape({groups, static_cast<int>(size), 3});
                const Tensor finite = points.isfinite().all(2, true);
                constexpr float kLimit = std::numeric_limits<float>::max();
                const Tensor low = Tensor::where(finite, points, Tensor::full_like(points, kLimit)).min(1);
                const Tensor high = Tensor::where(finite, points, Tensor::full_like(points, -kLimit)).max(1);
                const Tensor count = finite.any(1).to(DataType::Float32) * static_cast<float>(size);
                Tensor node = Tensor::zeros_like(count);
                if (nodes.is_valid()) {
                    const Tensor ids = nodes.slice(0, begin, end).reshape({groups, static_cast<int>(size)}).to(DataType::Float32);
                    const Tensor first = ids.min(1, true), last = ids.max(1, true);
                    node = Tensor::where(first.eq(last), first.clamp(0.0f, kLimit), Tensor::full_like(first, -1.0f));
                }
                return Tensor::cat({low, count, high, node}, 1);
            };
            const std::size_t count = positions.size(0), whole = count / kChunkSize * kChunkSize;
            std::vector<Tensor> parts;
            if (whole)
                parts.push_back(summarize(0, whole, kChunkSize));
            if (whole < count)
                parts.push_back(summarize(whole, count, count - whole));
            return parts.size() == 1 ? parts.front() : Tensor::cat(parts, 0);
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

        // Cached input buffers — point clouds rarely change, so we re-upload only
        // when the cache key (tensor pointer / size) changes.
        // Positions, colors and transform indices are kept in memory the tensor backend writes and
        // Vulkan reads; host staging is the fallback.
        struct ResidentSources {
            // Held so that a new tensor cannot reuse the address that identifies the uploaded one.
            lfs::core::Tensor positions, colors, transform_indices;
            // Finished tensor writes; the next submission waits for them on the GPU.
            lfs::core::VulkanTimelinePoint ready;
        };
        struct InputCache {
            // Replaced once the previous submission's fence retired, independently of scene publication.
            std::shared_ptr<const ResidentSources> resident_sources;
            ManagedBuffer vertex_addresses;
            std::array<uint64_t, 2> cached_vertex_addresses{};
            // Cumulative over the renderer lifetime, including cache resets.
            uint64_t host_vertex_upload_bytes = 0;
            PointBuffer positions; // Float32 [N, 3]
            PointBuffer colors;    // UInt8 [N, 4] RGBA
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
            PointBuffer chunk_meta;  // Float32 [chunks, 8]
            PointBuffer point_order; // Int32 [N], drawn row -> source row
            ManagedBuffer indirect_fast;
            ManagedBuffer indirect_disk;
            ManagedBuffer indirect_counts;
            std::size_t cached_chunk_count = 0;
            bool cached_spatial_chunked = false;
            bool cached_has_point_order = false;
            bool cached_spatial_has_indices = false;
            // The current input does not fit as chunks; it stays linear until it changes.
            bool spatial_build_failed = false;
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
        std::unordered_map<RenderTargetId, OutputSlotResources, RenderTargetIdHash> slots;
        std::unordered_set<RenderTargetId, RenderTargetIdHash> released_targets;
        struct RetiredOutput {
            OutputSlotResources resources;
            std::uint64_t producer = 0;
            std::uint64_t consumer = 0;
        };
        std::vector<RetiredOutput> retired_outputs;
        std::uint64_t submitted = 0;
        std::uint64_t completed = 0;

        void retireOutput(OutputSlotResources& slot) {
            if (slot.color_image != VK_NULL_HANDLE || slot.depth_image != VK_NULL_HANDLE)
                retired_outputs.push_back({std::move(slot), submitted, context->lastFrameSubmitSerial() + (context->hasActiveFrame() ? 1 : 0)});
            slot = {};
        }
        void drainOutputs() {
            if (fence != VK_NULL_HANDLE && vkGetFenceStatus(device, fence) == VK_SUCCESS)
                completed = submitted;
            std::erase_if(retired_outputs, [this](auto& output) {
                if (output.producer > completed || output.consumer > context->retiredFrameSubmitSerial())
                    return false;
                destroySlot(output.resources);
                return true;
            });
        }
        bool releaseRenderTarget(RenderTargetId target) {
            std::unique_lock lock(command_mutex, std::try_to_lock);
            if (!lock || !target.valid() || released_targets.contains(target))
                return false;
            if (auto it = slots.find(target); it != slots.end()) {
                retireOutput(it->second);
                slots.erase(it);
            }
            released_targets.insert(target);
            if (initialized)
                drainOutputs();
            return true;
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
            RenderTargetId target;
            std::uint64_t identity = 0;
            std::uint64_t resource = 0;
            glm::ivec2 size{0};
            lfs::rendering::ArtifactPixelGeometry pixel_geometry;
            glm::mat4 clip_to_view{1.0f};
            bool orthographic = false;

            bool matches(RenderTargetId requested_target, const OutputSlotResources& slot) const {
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
            const auto found = slots.find(request.target);
            if (!initialized || &context_arg != context || found == slots.end() ||
                found->second.depth_image == VK_NULL_HANDLE)
                return depthSampleError("No point-cloud output for asynchronous depth sampling");
            const auto& slot = found->second;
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
            if (depth_snapshot.matches(request.target, slot))
                return depth_snapshot.sample(pixel, source);
            depth_snapshot.state = DepthSnapshot::State::Empty;
            if (auto result = ensureDepthSnapshotResources(slot.size); !result)
                return result.error();
            if (auto result = submitDepthSnapshot(slot); !result)
                return result.error();
            depth_snapshot.state = DepthSnapshot::State::Pending;
            depth_snapshot.target = request.target;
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

            // Positions/colors are pulled by address in the vertex shader.
            VkPipelineVertexInputStateCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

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
                                                            glm::ivec2 size, RenderTargetId target) {
            const auto slot_index = target.value;
            if (!target.valid() || size.x <= 0 || size.y <= 0) {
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
            retireOutput(slot);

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
            for (auto& [target, slot] : slots)
                destroySlot(slot);
            slots.clear();
            for (auto& output : retired_outputs)
                destroySlot(output.resources);
            retired_outputs.clear();
            submitted = completed = 0;
            cache.resident_sources.reset();
            destroyBuffer(allocator, cache.vertex_addresses);
            for (PointBuffer* const input : {&cache.positions, &cache.colors, &cache.transform_indices,
                                             &cache.deleted_mask, &cache.selection_mask,
                                             &cache.preview_selection_mask, &cache.chunk_meta,
                                             &cache.point_order}) {
                input->shared = {};
                input->descriptor = {};
                destroyBuffer(allocator, input->staged);
            }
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
            cache.spatial_build_failed = false;
            cache.streaming_linear_mode = false;
            cache.last_streaming_update = {};
            destroyBuffer(allocator, placeholder);
            for (auto& s : pending_stagings) {
                destroyBuffer(allocator, s);
            }
            pending_stagings.clear();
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

        using RowRanges = std::vector<std::pair<std::size_t, std::size_t>>;

        // Makes `dst.shared` a [rows, width] tensor ([rows] without a width) of `dtype` on `backend`,
        // keeping a matching one. A growable buffer keeps spare rows, so appending rarely reallocates.
        // False when Vulkan cannot share memory with that backend.
        [[nodiscard]] bool ensureRows(PointBuffer& dst, const std::size_t rows, const std::size_t width,
                                      const DataType dtype, const GpuBackend backend, const bool growable = false) {
            const auto& current = dst.shared;
            const bool same_kind = current.is_valid() && current.dtype() == dtype &&
                                   lfs::core::gpu_backend_of(current) == backend &&
                                   current.ndim() == (width ? 2u : 1u) && (!width || current.size(1) == width);
            if (!same_kind || (growable ? current.size(0) < rows : current.size(0) != rows)) {
                const std::size_t allocated = growable && same_kind ? std::max(rows, current.size(0) * 2) : rows;
                dst.shared = {};
                dst.descriptor = {};
                dst.shared = context->tensorInterop().empty(
                    width ? lfs::core::TensorShape{allocated, width} : lfs::core::TensorShape{allocated}, dtype, backend);
            }
            return dst.shared.is_valid();
        }

        // Call after writing `dst.shared`: a descriptor on a different graphics device snapshots the
        // current contents.
        [[nodiscard]] bool publishRows(PointBuffer& dst) {
            auto descriptor = context->tensorInterop().buffer(dst.shared);
            if (!descriptor) {
                dst.shared = {};
                dst.descriptor = {};
                return false;
            }
            dst.descriptor = std::move(*descriptor);
            destroyBuffer(allocator, dst.staged);
            return true;
        }

        // Copies convert(rows of `src`) into `dst` on `backend`: all rows, or only `ranges` when `dst`
        // already holds the others. `ranges` also marks a buffer that will keep growing.
        template <typename Convert>
        [[nodiscard]] bool copyRows(PointBuffer& dst, const Tensor& src, const std::size_t width, const DataType dtype,
                                    const GpuBackend backend, const RowRanges* const ranges, const bool incremental,
                                    Convert&& convert) {
            const std::size_t rows = src.size(0);
            if (!dst.shared.is_valid() && incremental)
                return false;
            if (!ensureRows(dst, rows, width, dtype, backend, ranges != nullptr))
                return false;
            const auto copy = [&](const std::size_t first, const std::size_t count) {
                for (std::size_t begin = first; begin < first + count; begin += kUploadBlockRows) {
                    const std::size_t end = std::min(begin + kUploadBlockRows, first + count);
                    dst.shared.slice(0, begin, end).copy_from(convert(onBackend(src.slice(0, begin, end), backend)));
                }
            };
            if (incremental) {
                for (const auto& [begin, count] : *ranges)
                    copy(begin, count);
            } else {
                copy(0, rows);
            }
            return publishRows(dst);
        }

        [[nodiscard]] static lfs::Status uploadError(std::string detail) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::Vulkan,
                .user_message = "Point-cloud upload failed.",
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }

        // Uploads a per-point mask as packed UInt8 (1 byte/point, zero-padded to whole uint32 words).
        [[nodiscard]] lfs::Status uploadMaskBytes(VkCommandBuffer cb, const Tensor& src,
                                                  PointBuffer& dst, const char* const what) {
            const Tensor flat = asType(src.flatten(), DataType::UInt8);
            const std::size_t count = flat.numel();
            const std::size_t padded = std::max<std::size_t>((count + 3u) & ~std::size_t{3u}, 4u);
            if (const auto backend = lfs::core::gpu_backend_of(flat); backend && ensureRows(dst, padded, 0, DataType::UInt8, *backend)) {
                dst.shared.slice(0, 0, count).copy_from(flat);
                if (count < padded)
                    dst.shared.slice(0, count, padded).zero_();
                if (publishRows(dst)) {
                    const Tensor* tensors[]{&dst.shared};
                    context->tensorInterop().ready(tensors).wait();
                    return {};
                }
            }
            dst.shared = {};
            dst.descriptor = {};
            const Tensor host = flat.to(Device::CPU).contiguous();
            std::vector<std::uint8_t> bytes(padded, 0);
            std::memcpy(bytes.data(), host.ptr<std::uint8_t>(), count);
            if (auto r = uploadInto(cb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, bytes.data(), bytes.size(), dst.staged, what); !r)
                return uploadError(std::move(r.error()));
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

        void leaveSpatialChunks() {
            for (PointBuffer* const buffer : {&cache.chunk_meta, &cache.point_order}) {
                buffer->shared = {};
                buffer->descriptor = {};
            }
            cache.cached_chunk_count = 0;
            cache.cached_spatial_chunked = false;
            cache.cached_has_point_order = false;
            cache.cached_spatial_has_indices = false;
        }

        // Rewrites the cloud as Morton-ordered chunks. False leaves unusable buffers behind, for example
        // when memory for the sort runs out; the caller then uploads the points in their own order.
        [[nodiscard]] bool uploadSpatialChunks(const RenderRequest& req, const GpuBackend backend,
                                               const bool has_indices, const bool need_point_order) {
            try {
                const lfs::core::GpuBackendScope scope(backend);
                const Tensor positions = onBackend(asType(*req.positions, DataType::Float32), backend).contiguous();
                const Tensor colors = onBackend(*req.colors, backend);
                const Tensor nodes = has_indices
                                         ? onBackend(asType(req.transform_indices->flatten(), DataType::Int32), backend)
                                         : Tensor{};
                const std::size_t count = positions.size(0);
                const std::size_t chunk_count = (count + kChunkSize - 1) / kChunkSize;
                const Tensor order = chunkOrder(positions, nodes);
                if (!ensureRows(cache.positions, count, 3, DataType::Float32, backend) ||
                    !ensureRows(cache.colors, count, 4, DataType::UInt8, backend) ||
                    !ensureRows(cache.chunk_meta, chunk_count, kChunkMetaFloats, DataType::Float32, backend) ||
                    (has_indices && !ensureRows(cache.transform_indices, count, 0, DataType::Int32, backend)) ||
                    (need_point_order && !ensureRows(cache.point_order, count, 0, DataType::Int32, backend)))
                    return false;
                ensureIndirectBuffers(chunk_count);

                for (std::size_t begin = 0; begin < count; begin += kUploadBlockRows) {
                    const std::size_t end = std::min(begin + kUploadBlockRows, count);
                    const Tensor rows = order.slice(0, begin, end);
                    const Tensor points = positions.index_select(0, rows);
                    Tensor point_nodes;
                    if (has_indices) {
                        point_nodes = nodes.index_select(0, rows);
                        cache.transform_indices.shared.slice(0, begin, end).copy_from(point_nodes);
                    }
                    cache.positions.shared.slice(0, begin, end).copy_from(points);
                    cache.colors.shared.slice(0, begin, end).copy_from(packColors(colors.index_select(0, rows)));
                    cache.chunk_meta.shared
                        .slice(0, begin / kChunkSize, (end + kChunkSize - 1) / kChunkSize)
                        .copy_from(chunkMeta(points, point_nodes));
                }
                if (need_point_order)
                    cache.point_order.shared.copy_from(order);
                if (!publishRows(cache.positions) || !publishRows(cache.colors) || !publishRows(cache.chunk_meta) ||
                    (has_indices && !publishRows(cache.transform_indices)) ||
                    (need_point_order && !publishRows(cache.point_order)))
                    return false;
                countHostUpload(*req.positions);
                countHostUpload(*req.colors);
                cache.cached_chunk_count = chunk_count;
                cache.cached_spatial_chunked = true;
                cache.cached_has_point_order = need_point_order;
                cache.cached_spatial_has_indices = has_indices;
                return true;
            } catch (const std::exception& e) {
                LOG_WARN("Point-cloud spatial chunk build failed, drawing the points in their own order: {}", e.what());
                return false;
            }
        }

        void countHostUpload(const Tensor& source, const RowRanges* const ranges = nullptr) {
            if (source.device() != Device::CPU)
                return;
            std::size_t rows = ranges ? 0 : source.size(0);
            if (ranges)
                for (const auto& [begin, count] : *ranges)
                    rows += count;
            cache.host_vertex_upload_bytes += rows * source.size(1) * lfs::core::dtype_size(source.dtype());
        }

        std::expected<void, std::string> uploadIfChanged(VkCommandBuffer cb,
                                                         const RenderRequest& req) {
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
            const RowRanges* const ranges = req.dirty_ranges;
            std::size_t dirty_total = 0;
            if (ranges) {
                for (const auto& [begin, count] : *ranges) {
                    if (count == 0 || begin > n_points || count > n_points - begin)
                        return std::unexpected<std::string>("Invalid point-cloud dirty range");
                    dirty_total += count;
                }
            }

            // Where the per-point buffers live. Host clouds move to the GPU backend when they are large
            // enough to be drawn as chunks, or keep growing and so profit from partial updates.
            const bool chunkable = n_points >= kChunkThreshold && context->multiDrawIndirectEnabled() &&
                                   n_points <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
            auto backend = lfs::core::gpu_backend_of(*req.positions);
            if (backend && backend != lfs::core::gpu_backend_of(*req.colors))
                backend.reset();
            if (n_points == 0)
                backend.reset();
            else if (!backend && (chunkable || ranges))
                backend = lfs::core::default_gpu_backend();

            const void* const idx_key = has_indices ? req.transform_indices->data_ptr() : nullptr;
            const DataType idx_dtype = has_indices ? req.transform_indices->dtype() : DataType::Int32;
            const bool idx_same_identity =
                has_indices && binding(cache.transform_indices).buffer != VK_NULL_HANDLE &&
                idx_key == cache.cached_transform_indices_ptr && idx_dtype == cache.cached_transform_indices_dtype;
            const bool indices_changed =
                has_indices ? (!idx_same_identity || cache.cached_transform_indices_count != n_points)
                            : cache.cached_transform_indices_count != 0;

            // Keyed on the source tensors: a converted temporary has a fresh address every frame.
            const void* const pos_key = req.positions->data_ptr();
            const void* const col_key = req.colors->data_ptr();
            const DataType col_dtype = req.colors->dtype();
            const bool pos_same_identity =
                pos_key == cache.cached_positions_ptr && binding(cache.positions).buffer != VK_NULL_HANDLE;
            const bool col_same_identity =
                col_key == cache.cached_colors_ptr && col_dtype == cache.cached_colors_dtype &&
                binding(cache.colors).buffer != VK_NULL_HANDLE;
            const bool pos_changed = !pos_same_identity || cache.cached_positions_count != n_points ||
                                     cache.cached_positions_revision != req.positions_revision;
            const bool col_changed = !col_same_identity || cache.cached_colors_count != n_points ||
                                     cache.cached_colors_revision != req.colors_revision;
            const bool changed = pos_changed || col_changed || indices_changed;
            if (changed)
                cache.spatial_build_failed = false;

            const bool has_ranges = !req.force_full_upload && ranges && !ranges->empty();
            const bool is_partial_dirty = has_ranges && dirty_total < n_points;
            // The ranges describe exactly the step from the uploaded revision to this one.
            const bool incremental =
                has_ranges && !cache.cached_spatial_chunked && pos_same_identity && col_same_identity &&
                cache.positions.shared.is_valid() && cache.colors.shared.is_valid() &&
                cache.positions.shared.size(0) >= n_points && cache.colors.shared.size(0) >= n_points &&
                cache.cached_positions_count == cache.cached_colors_count &&
                cache.cached_positions_count <= n_points &&
                cache.cached_positions_revision > 0 && cache.cached_colors_revision > 0 &&
                req.positions_revision == cache.cached_positions_revision + 1 &&
                req.colors_revision == cache.cached_colors_revision + 1;

            // A cloud that is still growing stays linear, where partial updates are cheap, and is
            // rebuilt as chunks once it has settled.
            const auto now = std::chrono::steady_clock::now();
            constexpr auto kStreamingSpatialSettleDelay = std::chrono::milliseconds(1000);
            if (is_partial_dirty) {
                cache.streaming_linear_mode = true;
                cache.last_streaming_update = now;
            } else if (ranges == nullptr) {
                cache.streaming_linear_mode = false;
            } else if (cache.streaming_linear_mode) {
                if (changed)
                    cache.last_streaming_update = now;
                else if (now - cache.last_streaming_update >= kStreamingSpatialSettleDelay)
                    cache.streaming_linear_mode = false;
            }

            const bool need_point_order =
                hasPointMask(req.selection_mask, n_points) ||
                hasPointMask(req.deleted_mask, n_points) ||
                hasPointMask(req.preview_selection_mask, n_points);
            const bool rebuild_chunks =
                chunkable && backend && !cache.spatial_build_failed &&
                !is_partial_dirty && !incremental && !cache.streaming_linear_mode &&
                (changed || !cache.cached_spatial_chunked ||
                 (need_point_order && !cache.cached_has_point_order) ||
                 has_indices != cache.cached_spatial_has_indices);

            bool uploaded = false;
            bool reload_all = false;
            if (rebuild_chunks) {
                uploaded = uploadSpatialChunks(req, *backend, has_indices, need_point_order);
                cache.spatial_build_failed = !uploaded;
                reload_all = !uploaded;
            } else {
                reload_all = cache.cached_spatial_chunked &&
                             (changed || is_partial_dirty || !chunkable || !backend);
            }
            if (reload_all)
                leaveSpatialChunks();

            if (!uploaded && !cache.cached_spatial_chunked && (changed || reload_all)) {
                const bool load_positions = pos_changed || reload_all;
                const bool load_colors = col_changed || reload_all;
                const bool load_indices = has_indices && (indices_changed || reload_all);
                const bool patch = incremental && !reload_all;
                const bool patch_indices = patch && idx_same_identity && cache.transform_indices.shared.is_valid() &&
                                           cache.transform_indices.shared.size(0) >= n_points;
                const auto to_type = [](const DataType dtype) {
                    return [dtype](const Tensor& rows) { return asType(rows, dtype); };
                };
                if (backend) {
                    const lfs::core::GpuBackendScope scope(*backend);
                    uploaded = (!load_positions || copyRows(cache.positions, *req.positions, 3, DataType::Float32, *backend,
                                                            ranges, patch, to_type(DataType::Float32))) &&
                               (!load_colors || copyRows(cache.colors, *req.colors, 4, DataType::UInt8, *backend,
                                                         ranges, patch, packColors)) &&
                               (!load_indices || copyRows(cache.transform_indices, req.transform_indices->flatten(), 0,
                                                          DataType::Int32, *backend, ranges, patch_indices,
                                                          to_type(DataType::Int32)));
                    if (uploaded) {
                        const RowRanges* const copied = patch ? ranges : nullptr;
                        if (load_positions)
                            countHostUpload(*req.positions, copied);
                        if (load_colors)
                            countHostUpload(*req.colors, copied);
                    }
                }
                if (!uploaded) {
                    const auto stage = [&](PointBuffer& dst, const Tensor& values,
                                           const char* const what) -> lfs::Status {
                        dst.shared = {};
                        dst.descriptor = {};
                        const VkBufferUsageFlags usage =
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                        if (n_points == 0) {
                            if (!createDeviceBuffer(allocator, kPlaceholderSize, usage, dst.staged,
                                                    "vulkan.point_cloud.buffer", what))
                                return uploadError("Failed to allocate an empty point buffer");
                            return {};
                        }
                        const Tensor host = values.to(Device::CPU).contiguous();
                        if (auto r = uploadInto(cb, usage, host.data_ptr(), host.bytes(), dst.staged, what); !r)
                            return uploadError(std::move(r.error()));
                        return {};
                    };
                    if (auto r = stage(cache.positions, asType(*req.positions, DataType::Float32), "positions"); !r)
                        return std::unexpected(std::string(r.error().detail()));
                    if (auto r = stage(cache.colors, n_points ? packColors(req.colors->to(Device::CPU)) : *req.colors, "colors"); !r)
                        return std::unexpected(std::string(r.error().detail()));
                    cache.host_vertex_upload_bytes += n_points * (3 * sizeof(float) + sizeof(std::uint32_t));
                    if (has_indices) {
                        if (auto r = stage(cache.transform_indices, asType(req.transform_indices->flatten(), DataType::Int32),
                                           "transform indices");
                            !r)
                            return std::unexpected(std::string(r.error().detail()));
                    }
                    uploaded = true;
                }
            }

            if (uploaded) {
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

                ResidentSources sources{.positions = *req.positions,
                                        .colors = *req.colors,
                                        .transform_indices = has_indices ? *req.transform_indices : Tensor{},
                                        .ready = {}};
                std::vector<const Tensor*> tensors;
                for (const PointBuffer* const buffer : {&cache.positions, &cache.colors, &cache.transform_indices,
                                                        &cache.chunk_meta, &cache.point_order})
                    if (buffer->shared.is_valid())
                        tensors.push_back(&buffer->shared);
                if (!tensors.empty())
                    sources.ready = context->tensorInterop().ready(tensors).timeline();
                cache.resident_sources = std::make_shared<const ResidentSources>(std::move(sources));
            }

            // The vertex shader reads positions and colors by address.
            const auto address = [&](const PointBuffer& input) -> std::uint64_t {
                if (input.shared.is_valid())
                    return input.descriptor.device_address;
                if (input.staged.buffer == VK_NULL_HANDLE)
                    return 0;
                VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
                info.buffer = input.staged.buffer;
                return vkGetBufferDeviceAddress(device, &info);
            };
            for (const PointBuffer* const input : {&cache.positions, &cache.colors})
                if (input->shared.is_valid() && input->descriptor.device != static_cast<void*>(device))
                    return std::unexpected<std::string>("Point-cloud tensor views do not match the renderer device");
            const std::array<std::uint64_t, 2> addresses{address(cache.positions), address(cache.colors)};
            if (addresses != cache.cached_vertex_addresses || cache.vertex_addresses.buffer == VK_NULL_HANDLE) {
                if (auto r = uploadInto(cb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, addresses.data(), sizeof(addresses),
                                        cache.vertex_addresses, "vertex_addresses");
                    !r)
                    return r;
                cache.cached_vertex_addresses = addresses;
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
                        return std::unexpected(std::format("Point-cloud {} upload failed: {}", what, r.error().detail()));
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

        // The previous submission's fence has retired, so both sets are free to be written.
        void updateDescriptorSets(const bool has_polygon, const bool has_view_volume) {
            const VkDescriptorBufferInfo unused{placeholder.buffer, 0, VK_WHOLE_SIZE};
            const auto when = [&](const bool used, const VkDescriptorBufferInfo& info) {
                return used && info.buffer != VK_NULL_HANDLE ? info : unused;
            };
            const auto whole = [](const ManagedBuffer& buffer) {
                return VkDescriptorBufferInfo{buffer.buffer, 0, VK_WHOLE_SIZE};
            };
            const auto transforms = when(cache.cached_n_transforms > 0, whole(cache.transforms));
            const auto visibility = when(cache.cached_n_visibility > 0, whole(cache.visibility));
            const auto view_volume = when(has_view_volume, whole(cache.view_volume));

            std::array<VkDescriptorBufferInfo, kDescriptorBindingCount> infos{};
            infos[kBindingModelTransforms] = transforms;
            infos[kBindingTransformIndices] =
                when(cache.cached_transform_indices_count > 0, binding(cache.transform_indices));
            infos[kBindingVisibility] = visibility;
            infos[kBindingSelectionMask] = when(cache.cached_selection_mask_count > 0, binding(cache.selection_mask));
            infos[kBindingPreviewSelectionMask] =
                when(cache.cached_preview_selection_mask_count > 0, binding(cache.preview_selection_mask));
            infos[kBindingSelectionColors] = when(cache.cached_selection_colors_valid, whole(cache.selection_colors));
            infos[kBindingDeletedMask] = when(cache.cached_deleted_mask_count > 0, binding(cache.deleted_mask));
            infos[kBindingVertexAddresses] = whole(cache.vertex_addresses);
            infos[kBindingCropPolygon] = when(has_polygon, whole(cache.crop_polygon));
            infos[kBindingPointOrder] =
                when(cache.cached_spatial_chunked && cache.cached_has_point_order, binding(cache.point_order));
            infos[kBindingViewVolume] = view_volume;

            std::array<VkDescriptorBufferInfo, kCullBindingCount> cull_infos{};
            cull_infos[kCullBindingChunks] = binding(cache.chunk_meta);
            cull_infos[kCullBindingTransforms] = transforms;
            cull_infos[kCullBindingVisibility] = visibility;
            cull_infos[kCullBindingFastDraws] = whole(cache.indirect_fast);
            cull_infos[kCullBindingDiskDraws] = whole(cache.indirect_disk);
            cull_infos[kCullBindingDrawCounts] = whole(cache.indirect_counts);
            cull_infos[kCullBindingViewVolume] = view_volume;

            std::array<VkWriteDescriptorSet, kDescriptorBindingCount + kCullBindingCount> writes{};
            std::uint32_t write_count = 0;
            const auto write = [&](const VkDescriptorSet set, const std::span<const VkDescriptorBufferInfo> buffers) {
                for (std::uint32_t i = 0; i < buffers.size(); ++i) {
                    auto& entry = writes[write_count++];
                    entry.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    entry.dstSet = set;
                    entry.dstBinding = i;
                    entry.descriptorCount = 1;
                    entry.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    entry.pBufferInfo = &buffers[i];
                }
            };
            write(descriptor_set, infos);
            if (cache.cached_spatial_chunked)
                write(cull_descriptor_set, cull_infos);
            vkUpdateDescriptorSets(device, write_count, writes.data(), 0, nullptr);
        }

        std::expected<RenderResult, std::string> doRender(const RenderRequest& req,
                                                          RenderTargetId target) {
            std::lock_guard<std::mutex> command_lock(command_mutex);
            const auto slot_idx = target.value;
            if (!target.valid() || released_targets.contains(target)) {
                return std::unexpected<std::string>(std::format(
                    "Point-cloud render output slot is out of range (target={}, slot_count={}) ({}:{})",
                    slot_idx,
                    slots.size(),
                    __FILE__,
                    __LINE__));
            }
            if (req.size.x <= 0 || req.size.y <= 0) {
                return std::unexpected<std::string>(std::format(
                    "Point-cloud render size must be positive (observed_width={}, observed_height={}, target={}) ({}:{})",
                    req.size.x,
                    req.size.y,
                    slot_idx,
                    __FILE__,
                    __LINE__));
            }

            // Wait for the previous frame on this renderer to finish before
            // touching slot resources — the cb is shared across slots and a
            // size change would otherwise destroy images the in-flight submit
            // is still sampling. (C4: bounded prewait.)
            {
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
                if (depth_status == VK_NOT_READY && depth_snapshot.target == target) {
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

            auto& slot = slots[target];
            completed = submitted;
            drainOutputs();
            if (auto ensure = ensureOutputImages(slot, req.size, target); !ensure)
                return std::unexpected<std::string>(ensure.error());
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
            if (auto u = uploadIfChanged(command_buffer, req); !u) {
                const VkResult end_result = vkEndCommandBuffer(command_buffer);
                if (end_result != VK_SUCCESS) {
                    LOG_ERROR("Vulkan: {}",
                              formatVkCheckFailure(
                                  "vkEndCommandBuffer(command_buffer)",
                                  end_result,
                                  std::format("Point-cloud upload error cleanup could not end command-buffer recording (command_buffer={:#x}, upload_error={})",
                                              vkHandleValue(command_buffer),
                                              u.error()),
                                  __FILE__,
                                  __LINE__));
                }
                return std::unexpected<std::string>(u.error());
            }
            const bool used_transfer_cb = pending_stagings.size() > stagings_before;

            // Make host-staged transfer copies visible to compute cull and vertex stages.
            if (used_transfer_cb) {
                VkMemoryBarrier2 xfer_to_shader{};
                xfer_to_shader.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                xfer_to_shader.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                xfer_to_shader.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                xfer_to_shader.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                              VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
                xfer_to_shader.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
                VkDependencyInfo xfer_dependency{};
                xfer_dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                xfer_dependency.memoryBarrierCount = 1;
                xfer_dependency.pMemoryBarriers = &xfer_to_shader;
                vkCmdPipelineBarrier2(command_buffer, &xfer_dependency);
            }

            updateDescriptorSets(hasCropPolygon(req), req.view_volume.has_value());

            const auto positions_bytes = binding(cache.positions).range;
            const auto colors_bytes = binding(cache.colors).range;
            if (!cache.cached_vertex_addresses[0] || !cache.cached_vertex_addresses[1] ||
                cache.cached_positions_count > std::numeric_limits<std::uint32_t>::max() ||
                positions_bytes < cache.cached_positions_count * sizeof(float) * 3u ||
                colors_bytes < cache.cached_positions_count * sizeof(std::uint32_t)) {
                const std::string error = std::format(
                    "Point-cloud draw requires non-null device addresses, a 32-bit vertex count, and allocations large enough for all vertices (positions_address={:#x}, positions_size={}, colors_address={:#x}, colors_size={}, vertex_count={}, maximum_vertex_count={}, required_positions_bytes={}, required_colors_bytes={}) ({}:{})",
                    cache.cached_vertex_addresses[0],
                    positions_bytes,
                    cache.cached_vertex_addresses[1],
                    colors_bytes,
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
            constexpr int kMaxPointSize = 64;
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
            hash(&req.positions, sizeof(req.positions));
            hash(&req.positions_revision, sizeof(req.positions_revision));
            hash(&req.deleted_mask_revision, sizeof(req.deleted_mask_revision));
            hash(&req.selection_revision, sizeof(req.selection_revision));
            hash(&req.preview_selection_revision, sizeof(req.preview_selection_revision));
            if (hasCropPolygon(req))
                hash(req.crop_polygon->vertices.data(), req.crop_polygon->vertices.size_bytes());
            if (req.view_volume) {
                const ViewVolumeGpu volume = makeViewVolumeGpu(*req.view_volume);
                hash(&volume, sizeof(volume));
            }
            if (req.model_transforms)
                hash(req.model_transforms->data(), req.model_transforms->size() * sizeof(glm::mat4));
            if (req.node_visibility_mask)
                for (const bool visible : *req.node_visibility_mask)
                    hash(&visible, sizeof(visible));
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
            color_clear.color = {{req.background_color.r, req.background_color.g,
                                  req.background_color.b,
                                  req.transparent_background ? 0.0f : 1.0f}};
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
            VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
            const auto& sources = cache.resident_sources;
            VkSemaphore upload_semaphore = sources ? static_cast<VkSemaphore>(sources->ready.semaphore) : VK_NULL_HANDLE;
            uint64_t upload_value = sources ? sources->ready.value : 0;
            VkPipelineStageFlags upload_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
            if (upload_semaphore) {
                timeline.waitSemaphoreValueCount = 1;
                timeline.pWaitSemaphoreValues = &upload_value;
                timeline.pNext = si.pNext;
                si.pNext = &timeline;
                si.waitSemaphoreCount = 1;
                si.pWaitSemaphores = &upload_semaphore;
                si.pWaitDstStageMask = &upload_stage;
            }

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

            ++submitted;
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
            result.image = sceneImageHandle(slot.color_image);
            result.image_view = sceneImageViewHandle(slot.color_view);
            result.image_layout = sceneImageLayout(slot.color_layout);
            result.generation = slot.generation;
            result.depth_image = sceneImageHandle(slot.depth_image);
            result.depth_image_view = sceneImageViewHandle(slot.depth_view);
            result.depth_image_layout = sceneImageLayout(slot.depth_layout);
            result.depth_generation = slot.generation;
            result.size = slot.size;
            result.flip_y = false;
            return result;
        }

        std::expected<std::shared_ptr<lfs::core::Tensor>, std::string> readOutputImage(
            VulkanContext& ctx,
            RenderTargetId target,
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

            const auto slot_idx = target.value;
            if (!target.valid() || released_targets.contains(target)) {
                return std::unexpected<std::string>(std::format(
                    "Point-cloud readback output slot is out of range (target={}, slot_count={}) ({}:{})",
                    slot_idx,
                    slots.size(),
                    __FILE__,
                    __LINE__));
            }
            auto& slot = slots[target];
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
            completed = submitted;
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

    std::expected<PointCloudVulkanRenderer::RenderResult, std::string>
    PointCloudVulkanRenderer::render(VulkanContext& context, const RenderRequest& request,
                                     RenderTargetId target) {
        if (auto r = impl_->ensureInitialized(context); !r) {
            return std::unexpected<std::string>(r.error());
        }
        return impl_->doRender(request, target);
    }

    std::expected<std::shared_ptr<lfs::core::Tensor>, std::string>
    PointCloudVulkanRenderer::readOutputImage(VulkanContext& context, RenderTargetId target, bool uint8_rgba) {
        return impl_->readOutputImage(context, target, nullptr, uint8_rgba);
    }

    bool PointCloudVulkanRenderer::hasRenderTarget(RenderTargetId target) const {
        std::lock_guard lock(impl_->command_mutex);
        return impl_->slots.contains(target);
    }

    bool PointCloudVulkanRenderer::releaseRenderTarget(RenderTargetId target) {
        return impl_->releaseRenderTarget(target);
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
        auto result = impl_->readOutputImage(context, request.target, &request, false, &sample);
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

    uint64_t PointCloudOutputOwnershipTestAccess::hostVertexUploadBytes(const PointCloudVulkanRenderer& renderer) {
        return renderer.impl_->cache.host_vertex_upload_bytes;
    }

    std::weak_ptr<const void> PointCloudOutputOwnershipTestAccess::residentStorage(const PointCloudVulkanRenderer& renderer) {
        return renderer.impl_->cache.resident_sources;
    }

    const void* PointCloudOutputOwnershipTestAccess::createEmptyOutput(PointCloudVulkanRenderer& renderer, RenderTargetId target) {
        if (!target.valid() || renderer.impl_->released_targets.contains(target))
            return nullptr;
        return &renderer.impl_->slots[target];
    }
    const void* PointCloudOutputOwnershipTestAccess::outputIdentity(const PointCloudVulkanRenderer& renderer, RenderTargetId target) {
        const auto it = renderer.impl_->slots.find(target);
        return it == renderer.impl_->slots.end() ? nullptr : &it->second;
    }

} // namespace lfs::vis
