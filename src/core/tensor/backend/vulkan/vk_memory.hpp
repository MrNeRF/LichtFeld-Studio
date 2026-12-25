/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/export.hpp"
#include "core/tensor/internal/private_access.hpp"

#include "../descriptors.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>
#ifdef __APPLE__
#include <vulkan/vulkan_metal.h>
#endif

namespace lfs::core {
    class MemoryInfo;
}

namespace lfs::core::internal {

    class VulkanContext;

    class VulkanMemory final {
    public:
        explicit VulkanMemory(VulkanContext& context);
        ~VulkanMemory();

        VulkanMemory(const VulkanMemory&) = delete;
        VulkanMemory& operator=(const VulkanMemory&) = delete;

        [[nodiscard]] LFS_CORE_API StorageRef allocate(size_t bytes, size_t alignment,
                                                       ExecContext context);
        // Host-visible, persistently mapped storage for results the host reads
        // right after they are produced (scalar reductions, counters): shaders
        // write it through its device address and read_readback waits for the
        // producer and copies from the mapping, so the staging ring and its
        // mutex stay out of the path. The block comes back zeroed.
        [[nodiscard]] LFS_CORE_API StorageRef allocate_readback(size_t bytes);
        void read_readback(StorageRef storage, void* destination, size_t bytes);
        LFS_CORE_API void deallocate(StorageRef storage) noexcept;
        LFS_CORE_API void copy_host_to_device(const CopyRequest& request);
        void copy_device_to_device(const CopyRequest& request);
        LFS_CORE_API void memset(const FillRequest& request);
        // A copy of the parameters of one command, readable through its address and as a uniform block: `set`, of
        // parameter_layout(), with the dynamic offset `offset`. Devices keep uniform blocks in fast constant storage,
        // so shaders with large parameters need far fewer registers than with loads through the address.
        struct ParameterBlock {
            VkDeviceAddress address = 0;
            VkDescriptorSet set = VK_NULL_HANDLE;
            uint32_t offset = 0;
        };
        // Binding 0 is a dynamic uniform buffer of kUniformRange bytes.
        [[nodiscard]] VkDescriptorSetLayout parameter_layout() const { return parameter_layout_; }
        // Records a command with a copy of `parameters`. The copy is written through a mapping, so it takes no
        // transfer, and stays until the command has completed.
        LFS_CORE_API uint64_t record_with_parameters(
            std::span<const std::byte> parameters, std::span<const StorageRef> reads,
            std::span<const StorageRef> writes,
            const std::function<void(VkCommandBuffer, const ParameterBlock&)>& command,
            VkPipelineStageFlags2 stage, std::shared_ptr<void> lifetime);
        [[nodiscard]] uint64_t copy_to_readback(StorageRef src, StorageRef dst, size_t bytes);
        // The caller has waited for writes and the host-read barrier.
        void copy_mapped(StorageRef storage, void* destination, size_t bytes);
        [[nodiscard]] std::byte* mapped_pointer(StorageRef storage) const;
        [[nodiscard]] uint64_t foreign_use(std::span<const StorageRef> reads,
                                           std::span<const StorageRef> writes,
                                           uint64_t current_value) const;
        void prepare_accesses(VkCommandBuffer command,
                              std::span<const StorageRef> reads,
                              std::span<const StorageRef> writes,
                              uint64_t timeline_value, VkPipelineStageFlags2 stage,
                              VkDeviceSize bytes);

        [[nodiscard]] LFS_CORE_API static VkBuffer buffer_for(StorageRef storage);
        [[nodiscard]] LFS_CORE_API static VkDeviceSize offset_for(StorageRef storage);

        void trim();
        // Nested holds keep freed buffers of the direct range for reuse instead
        // of returning them to the driver; the last release destroys them.
        void hold_freed(bool hold);
        [[nodiscard]] LFS_CORE_API MemoryInfo stats() const;
        [[nodiscard]] LFS_CORE_API size_t cached_bytes() const noexcept;
        [[nodiscard]] uint64_t live_object_count() const noexcept;
        [[nodiscard]] LFS_CORE_API bool owns_address(const void* pointer) const noexcept;
        // Borrow an existing allocation; the caller keeps its arena alive.
        [[nodiscard]] LFS_CORE_API StorageRef borrow_address(const void* pointer, size_t bytes) const;
        [[nodiscard]] bool exports_memory() const noexcept { return exports_memory_; }
        struct CudaBlockInfo {
            VkDeviceMemory memory = VK_NULL_HANDLE;
            VkDeviceSize allocation_offset = 0;
            VkDeviceSize block_size = 0;
            bool dedicated = false;
            bool host_visible = false;
            bool exportable = false;
        };
        [[nodiscard]] std::optional<CudaBlockInfo> cuda_block_info(StorageRef storage) const;
        void shutdown();
        [[nodiscard]] static uint64_t last_shutdown_live_allocations() noexcept;
        static void reset_last_shutdown_live_allocations() noexcept;

    private:
        struct AllocationRecord;
        struct StagingSlice;

        void create_pool();
        [[nodiscard]] StorageRef allocate_storage(size_t bytes, size_t alignment,
                                                  bool host_visible,
                                                  const ExecContext& context);
        // A mapped buffer that commands read once. Positions count up without end; the buffer holds the last
        // `size` bytes of them, and a use frees everything before its end when its command completes.
        struct StagingRing {
            struct Use {
                VkDeviceSize end = 0;
                uint64_t value = 0;
            };
            explicit StagingRing(VkDeviceSize initial) : initial_size(initial) {}

            const VkDeviceSize initial_size;
            mutable std::mutex mutex;
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            std::byte* mapped = nullptr;
            VkDeviceAddress address = 0;
            VkDeviceSize size = 0, head = 0, tail = 0;
            std::deque<Use> uses;
        };
        void ensure_staging(StagingRing& ring, size_t bytes);
        [[nodiscard]] StagingSlice acquire_staging(StagingRing& ring, size_t bytes, size_t alignment);
        // `value` completes the command that reads the slices acquired so far.
        static void retire_staging(StagingRing& ring, uint64_t value);
        void destroy_staging(StagingRing& ring);
        void create_parameter_set();
        void collect_retired_locked(uint64_t completed);
        [[nodiscard]] bool keep_spare_locked(std::unique_ptr<AllocationRecord>& record,
                                             std::vector<std::unique_ptr<AllocationRecord>>& released);
        void destroy_free_when_idle_locked();
        void destroy_free_locked();
        [[nodiscard]] AllocationRecord& allocation_for(StorageRef storage) const;

        VulkanContext& context_;
        VkExportMemoryAllocateInfo export_alloc_info_{};
#ifdef __APPLE__
        VkExportMetalObjectCreateInfoEXT metal_export_info_{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT};
#endif
        VmaPool device_pool_ = VK_NULL_HANDLE;
        VmaPool export_pool_ = VK_NULL_HANDLE;
#ifdef __APPLE__
        VmaPool host_pool_ = VK_NULL_HANDLE;
#endif
        bool exports_memory_ = false;
        mutable std::mutex allocations_mutex_;
        std::unordered_map<uint64_t, std::unique_ptr<AllocationRecord>> allocations_;
        std::vector<std::unique_ptr<AllocationRecord>> retired_;
        std::unordered_map<VkDeviceSize,
                           std::vector<std::unique_ptr<AllocationRecord>>>
            free_lists_;
        std::unordered_map<VkDeviceSize,
                           std::vector<std::unique_ptr<AllocationRecord>>>
            readback_free_lists_;
        std::multimap<VkDeviceSize, std::unique_ptr<AllocationRecord>> held_;
        uint32_t freed_memory_holds_ = 0;
        // The most bytes of completed direct buffers kept for the next request without a hold.
        VkDeviceSize spare_limit_ = 0;
        StagingRing uploads_;
        // Shader parameters have their own ring: an image upload on another thread must not hold up a dispatch.
        StagingRing parameters_;
        static constexpr VkDeviceSize kUniformRange = 4096;
        VkDescriptorSetLayout parameter_layout_ = VK_NULL_HANDLE;
        VkDescriptorPool parameter_pool_ = VK_NULL_HANDLE;
        VkDescriptorSet parameter_set_ = VK_NULL_HANDLE;
        VkDeviceSize parameter_alignment_ = 16;
        bool shutting_down_ = false;
        static std::atomic<uint64_t> g_last_shutdown_live_allocations;
    };

} // namespace lfs::core::internal
