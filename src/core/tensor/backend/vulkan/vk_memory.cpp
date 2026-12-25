/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "vk_memory.hpp"

#include "../../internal/tensor_impl.hpp"
#include "core/assert.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/pieces.hpp"
#include "vk_context.hpp"
#if LFS_HAS_CUDA
#include "vk_cuda_bridge.hpp"
#endif
#include "vk_recorder.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <map>
#include <type_traits>

namespace lfs::core::internal {
    namespace {
        constexpr VkDeviceSize kMib = 1024ull * 1024ull;
        constexpr VkDeviceSize kMaxExportSize = 64ull * kMib;
        constexpr VkDeviceSize kInitialStagingSize = 64ull * kMib;
        constexpr VkDeviceSize kInitialParameterSize = 1ull * kMib;
        constexpr size_t kTransferChunk = 8 * 1024 * 1024;
        static_assert(kInitialStagingSize >= 2 * kTransferChunk);
        constexpr VkDeviceSize kSlabLimit = 1ull * kMib;
        constexpr VkDeviceSize kDirectLimit = 16ull * kMib;
        // loadByte/storeByte and packed convert/gather RMW an aligned uint32.
        constexpr VkDeviceSize kByteWordBytes = 4;
        constexpr VkBufferUsageFlags kStorageUsage =
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        template <class Handle>
        uint64_t handle_value(const Handle handle) {
            if constexpr (std::is_pointer_v<Handle>) {
                return reinterpret_cast<uintptr_t>(handle);
            } else {
                return static_cast<uint64_t>(handle);
            }
        }

        template <class Handle>
        Handle handle_from_value(const uint64_t value) {
            if constexpr (std::is_pointer_v<Handle>) {
                return reinterpret_cast<Handle>(static_cast<uintptr_t>(value));
            } else {
                return static_cast<Handle>(value);
            }
        }

        VkDeviceSize align_up(const VkDeviceSize value, const VkDeviceSize alignment) {
            return (value + alignment - 1) & ~(alignment - 1);
        }

        VkDeviceSize allocation_size(const VkDeviceSize bytes) {
            if (bytes < kSlabLimit) {
                return align_up(bytes, 256);
            }
            if (bytes < kDirectLimit) {
                // Reuse nearby image/workspace sizes without rounding each
                // multi-megabyte buffer up to the next power of two.
                return align_up(bytes, 256 * 1024);
            }
            // Byte shaders RMW the aligned uint32 covering the last logical
            // byte; the VkBuffer must include that word.
            return align_up(bytes, kByteWordBytes);
        }

        [[noreturn]] void throw_storage_allocation_error(
            const size_t bytes, const size_t alignment, const ExecContext& context,
            const VkResult result) {
            throw MemoryAllocationError(AllocationFailure{
                .domain = MemoryDomain::VulkanDevice,
                .requested_bytes = bytes,
                .alignment = alignment,
                .device = 0,
                .stream = 0,
                .label = context.allocation_label,
                .operation = context.allocation_operation,
                .native_error = static_cast<long long>(result),
            });
        }

#if LFS_HAS_CUDA
        bool storage_buffer_exportable(const VkPhysicalDevice physical) {
            VkPhysicalDeviceExternalBufferInfo info{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
            info.usage = kStorageUsage;
            info.handleType = kVulkanExportMemoryHandleType;
            VkExternalBufferProperties properties{
                VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
            vkGetPhysicalDeviceExternalBufferProperties(physical, &info, &properties);
            const VkExternalMemoryProperties& external = properties.externalMemoryProperties;
            return (external.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) !=
                       0 &&
                   (external.compatibleHandleTypes & kVulkanExportMemoryHandleType) != 0;
        }
#endif
    } // namespace

    struct VulkanMemory::AllocationRecord {
        struct Access {
            VkPipelineStageFlags2 writer = 0;
            VkPipelineStageFlags2 readers = 0;
            VkPipelineStageFlags2 visible_to = 0;

            bool operator==(const Access&) const = default;
        };

#ifdef __APPLE__
        struct PrivatePool {
            VmaAllocator allocator;
            VmaPool pool = VK_NULL_HANDLE;
            ~PrivatePool() {
                if (pool != VK_NULL_HANDLE)
                    vmaDestroyPool(allocator, pool);
            }
        };
        std::unique_ptr<PrivatePool> private_pool;
#endif
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkDeviceSize requested_size = 0;
        VkDeviceSize allocated_size = 0;
        VkDeviceAddress address = 0;
        uint64_t last_use = 0;
        // Each key starts a byte range; state survives cache reuse of the VkBuffer.
        std::map<VkDeviceSize, Access> accesses{{0, {}}};
        bool cacheable = false;
        // A direct-range buffer that a freed-memory hold may keep.
        bool holdable = false;
        // Its block was handed to another API (a CUDA view or a Metal reader), whose work the tensor queue
        // does not order; until then only the tensor queue uses the buffer.
        bool shared_outside_queue = false;
        bool host_visible = false;
        std::byte* mapped = nullptr;
        StorageMeta descriptor_owner;
    };

    struct VulkanMemory::StagingSlice {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;
        std::byte* mapped = nullptr;
    };

    VulkanMemory::VulkanMemory(VulkanContext& context)
        : context_(context), uploads_(kInitialStagingSize), parameters_(kInitialParameterSize) {
#ifndef __APPLE__
        // Training steps request the same small direct buffer again and again. On Apple a buffer is freed only when the
        // queue is idle, and collect_retired_locked parks it until then.
        VkDeviceSize device_bytes = 0;
        const auto& properties = context_.memory_properties();
        for (const auto& heap : std::span(properties.memoryHeaps, properties.memoryHeapCount)) {
            if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0)
                device_bytes = std::max(device_bytes, heap.size);
        }
        spare_limit_ = std::min(device_bytes / 192, 32 * kMib);
#endif
        try {
            create_pool();
            create_parameter_set();
            // Availability probes also construct a context. Allocate the ring
            // on the first upload, when acquire_staging holds its mutex.
        } catch (...) {
            shutdown();
            throw;
        }
    }

    std::atomic<uint64_t> VulkanMemory::g_last_shutdown_live_allocations{0};

    uint64_t VulkanMemory::last_shutdown_live_allocations() noexcept {
        return g_last_shutdown_live_allocations.load(std::memory_order_acquire);
    }

    void VulkanMemory::reset_last_shutdown_live_allocations() noexcept {
        g_last_shutdown_live_allocations.store(0, std::memory_order_release);
    }

    VulkanMemory::~VulkanMemory() {
        shutdown();
    }

    void VulkanMemory::create_pool() {
#if LFS_HAS_CUDA
        VkExternalMemoryBufferCreateInfo external_buffer{
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        external_buffer.handleTypes = kVulkanExportMemoryHandleType;
#endif
        VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_info.size = 256;
        buffer_info.usage = kStorageUsage;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo allocation_info{};
        allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        allocation_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
#if LFS_HAS_CUDA
        const bool want_export = context_.external_memory_enabled() &&
                                 storage_buffer_exportable(context_.physical_device());
#else
        constexpr bool want_export = false;
#endif
        if (want_export) {
#if LFS_HAS_CUDA
            buffer_info.pNext = &external_buffer;
#endif
        }
        uint32_t memory_type = 0;
        VkResult find_result = vmaFindMemoryTypeIndexForBufferInfo(
            context_.allocator(), &buffer_info, &allocation_info, &memory_type);
        if (want_export && find_result != VK_SUCCESS) {
            buffer_info.pNext = nullptr;
            find_result = vmaFindMemoryTypeIndexForBufferInfo(
                context_.allocator(), &buffer_info, &allocation_info, &memory_type);
        }
        vk_check(&context_, find_result, "vmaFindMemoryTypeIndexForBufferInfo");
        VmaPoolCreateInfo pool_info{};
        pool_info.memoryTypeIndex = memory_type;
        pool_info.blockSize = kDirectLimit;
        if (want_export && buffer_info.pNext != nullptr) {
#if LFS_HAS_CUDA
            export_alloc_info_.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
            export_alloc_info_.pNext = nullptr;
            export_alloc_info_.handleTypes = kVulkanExportMemoryHandleType;
            pool_info.pMemoryAllocateNext = &export_alloc_info_;
            exports_memory_ = true;
#endif
        }
#ifdef __APPLE__
        if (context_.caps().metal_objects) {
            metal_export_info_.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_BUFFER_BIT_EXT;
            metal_export_info_.pNext = pool_info.pMemoryAllocateNext;
            pool_info.pMemoryAllocateNext = &metal_export_info_;
        }
#endif
        VkResult pool_result = vmaCreatePool(context_.allocator(), &pool_info, &device_pool_);
        if (exports_memory_ && pool_result != VK_SUCCESS) {
            LOG_WARN("Exportable Vulkan tensor pool failed (VkResult {}); using a non-exportable pool",
                     static_cast<int>(pool_result));
            pool_info.pMemoryAllocateNext = nullptr;
            exports_memory_ = false;
            pool_result = vmaCreatePool(context_.allocator(), &pool_info, &device_pool_);
        }
        vk_check(&context_, pool_result, "vmaCreatePool");
        if (exports_memory_) {
            // For dedicated allocations only, which a pool allows without a block size of its own.
            pool_info.blockSize = 0;
            vk_check(&context_, vmaCreatePool(context_.allocator(), &pool_info, &export_pool_), "vmaCreatePool(export)");
        }
#ifdef __APPLE__
        if (context_.caps().metal_objects) {
            VmaAllocationCreateInfo host_info{};
            host_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                              VMA_ALLOCATION_CREATE_MAPPED_BIT;
            host_info.usage = VMA_MEMORY_USAGE_AUTO;
            host_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            uint32_t host_type = 0;
            vk_check(&context_, vmaFindMemoryTypeIndexForBufferInfo(context_.allocator(), &buffer_info, &host_info, &host_type),
                     "Find exportable host pool memory type");
            VmaPoolCreateInfo host_pool_info{};
            host_pool_info.memoryTypeIndex = host_type;
            host_pool_info.blockSize = 0; // Let VMA size blocks for the requested host allocation.
            host_pool_info.pMemoryAllocateNext = &metal_export_info_;
            vk_check(&context_, vmaCreatePool(context_.allocator(), &host_pool_info, &host_pool_),
                     "Create exportable host-visible tensor pool");
        }
#endif
        if (exports_memory_) {
            LOG_INFO("Tensor Vulkan backend exports device-local memory for CUDA views");
        }
    }

    void VulkanMemory::destroy_staging(StagingRing& ring) {
        if (ring.buffer != VK_NULL_HANDLE)
            vmaDestroyBuffer(context_.allocator(), ring.buffer, ring.allocation);
        ring.buffer = VK_NULL_HANDLE;
        ring.allocation = VK_NULL_HANDLE;
        ring.mapped = nullptr;
        ring.address = 0;
        ring.size = ring.head = ring.tail = 0;
        ring.uses.clear();
    }

    void VulkanMemory::ensure_staging(StagingRing& ring, const size_t bytes) {
        if (ring.size >= bytes) {
            return;
        }
        if (ring.buffer != VK_NULL_HANDLE) {
            context_.recorders().wait_all();
            destroy_staging(ring);
        }
        const VkDeviceSize size = std::max<VkDeviceSize>(ring.initial_size, std::bit_ceil(bytes));
        VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        // The uniform block of the last slice may reach past it.
        buffer_info.size = size + (&ring == &parameters_ ? kUniformRange : 0);
        buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        // Upload workers write sequentially through the device mapping while
        // training runs. The queued copy then reads local device memory. A
        // dedicated allocation bounds this ring to its requested size.
        VmaAllocationCreateInfo allocation_info{};
        allocation_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                VMA_ALLOCATION_CREATE_MAPPED_BIT |
                                VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        allocation_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        uint32_t memory_type = 0;
        VkResult result = vmaFindMemoryTypeIndexForBufferInfo(
            context_.allocator(), &buffer_info, &allocation_info, &memory_type);
        VmaAllocationInfo info{};
        if (result == VK_SUCCESS) {
            result = vmaCreateBuffer(context_.allocator(), &buffer_info, &allocation_info,
                                     &ring.buffer, &ring.allocation, &info);
        }
        if (result == VK_ERROR_FEATURE_NOT_PRESENT || result == VK_ERROR_MEMORY_MAP_FAILED ||
            result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY) {
            // Preserve ordinary host staging on devices without a usable
            // coherent device mapping, including an exhausted mapping heap.
            allocation_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                                    VMA_ALLOCATION_CREATE_MAPPED_BIT;
            allocation_info.usage = VMA_MEMORY_USAGE_AUTO;
            allocation_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            result = vmaCreateBuffer(context_.allocator(), &buffer_info, &allocation_info,
                                     &ring.buffer, &ring.allocation, &info);
        }
        vk_check(&context_, result, "vmaCreateBuffer(staging)");
        ring.mapped = static_cast<std::byte*>(info.pMappedData);
        LFS_ASSERT_MSG(ring.mapped != nullptr,
                       "Vulkan staging allocation was not mapped");
        VkBufferDeviceAddressInfo address_info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        address_info.buffer = ring.buffer;
        ring.address = vkGetBufferDeviceAddress(context_.device(), &address_info);
        ring.size = size;
        if (&ring == &parameters_) {
            const VkDescriptorBufferInfo block{ring.buffer, 0, kUniformRange};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = parameter_set_;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
            write.pBufferInfo = &block;
            vkUpdateDescriptorSets(context_.device(), 1, &write, 0, nullptr);
        }
    }

    void VulkanMemory::create_parameter_set() {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(context_.physical_device(), &properties);
        parameter_alignment_ = std::max<VkDeviceSize>(16, properties.limits.minUniformBufferOffsetAlignment);
        const VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
                                                   VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layout.bindingCount = 1;
        layout.pBindings = &binding;
        vk_check(&context_, vkCreateDescriptorSetLayout(context_.device(), &layout, nullptr, &parameter_layout_),
                 "vkCreateDescriptorSetLayout(parameters)");
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = 1;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &size;
        vk_check(&context_, vkCreateDescriptorPool(context_.device(), &pool, nullptr, &parameter_pool_),
                 "vkCreateDescriptorPool(parameters)");
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = parameter_pool_;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &parameter_layout_;
        vk_check(&context_, vkAllocateDescriptorSets(context_.device(), &allocate, &parameter_set_),
                 "vkAllocateDescriptorSets(parameters)");
    }

    VulkanMemory::StagingSlice VulkanMemory::acquire_staging(
        StagingRing& ring, const size_t bytes, const size_t alignment) {
        ensure_staging(ring, bytes + alignment);
        VkDeviceSize start = align_up(ring.head, std::max<size_t>(alignment, 4));
        // A slice does not wrap around: skip the rest of the buffer instead.
        if (start / ring.size != (start + bytes - 1) / ring.size)
            start = align_up(start, ring.size);
        while (start + bytes - ring.tail > ring.size) {
            if (ring.uses.empty()) {
                ring.tail = start;
                break;
            }
            const auto [end, value] = ring.uses.front();
            if (context_.completed_timeline() < value) {
                context_.recorders().flush_through(value);
                context_.wait(value);
            }
            ring.tail = end;
            ring.uses.pop_front();
        }
        ring.head = start + bytes;
        const VkDeviceSize offset = start % ring.size;
        return StagingSlice{
            .buffer = ring.buffer,
            .offset = offset,
            .size = bytes,
            .mapped = ring.mapped + offset,
        };
    }

    void VulkanMemory::retire_staging(StagingRing& ring, const uint64_t value) {
        if (!ring.uses.empty() && ring.uses.back().value == value)
            ring.uses.back().end = ring.head;
        else
            ring.uses.push_back({ring.head, value});
    }

    uint64_t VulkanMemory::record_with_parameters(
        const std::span<const std::byte> parameters, const std::span<const StorageRef> reads,
        const std::span<const StorageRef> writes,
        const std::function<void(VkCommandBuffer, const ParameterBlock&)>& command,
        const VkPipelineStageFlags2 stage, std::shared_ptr<void> lifetime) {
        std::lock_guard lock(parameters_.mutex);
        const StagingSlice slice = acquire_staging(parameters_, parameters.size(), parameter_alignment_);
        std::memcpy(slice.mapped, parameters.data(), parameters.size());
        // Submission makes earlier host writes visible to the device, so the read needs no barrier.
        const ParameterBlock block{parameters_.address + slice.offset, parameter_set_, static_cast<uint32_t>(slice.offset)};
        const uint64_t value = context_.recorders().record(
            reads, writes, [&](const VkCommandBuffer buffer) { command(buffer, block); },
            stage, VK_WHOLE_SIZE, std::move(lifetime));
        retire_staging(parameters_, value);
        return value;
    }

    StorageRef VulkanMemory::allocate(const size_t bytes, const size_t alignment,
                                      const ExecContext context) {
        return allocate_storage(bytes, alignment, false, context);
    }

    StorageRef VulkanMemory::allocate_readback(const size_t bytes) {
        const StorageRef storage = allocate_storage(
            bytes, 16, true,
            ExecContext{.allocation_label = "tensor.readback",
                        .allocation_operation = "tensor.readback"});
        std::byte* mapped = nullptr;
        {
            std::lock_guard lock(allocations_mutex_);
            mapped = allocation_for(storage).mapped;
        }
        std::memset(mapped, 0, bytes);
        return storage;
    }

    void VulkanMemory::read_readback(const StorageRef storage, void* const destination,
                                     const size_t bytes) {
        // The producer's writes become host-visible through a HOST_READ barrier
        // recorded behind it; the wait covers both.
        const std::array writes{storage};
        const uint64_t value = context_.recorders().record(
            {}, writes, [&](const VkCommandBuffer command) {
                const VkMemoryBarrier2 host_read{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                    .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
                };
                const VkDependencyInfo dependency{
                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    .memoryBarrierCount = 1,
                    .pMemoryBarriers = &host_read,
                };
                vkCmdPipelineBarrier2(command, &dependency);
            });
        context_.recorders().flush_current();
        context_.wait(value);
        context_.check_fault_buffer();
        copy_mapped(storage, destination, bytes);
    }

    std::byte* VulkanMemory::mapped_pointer(const StorageRef storage) const {
        std::lock_guard lock(allocations_mutex_);
        const AllocationRecord& record = allocation_for(storage);
        LFS_ASSERT_MSG(record.host_visible && record.mapped != nullptr,
                       "mapped_pointer requires host-visible Vulkan storage");
        return record.mapped + storage.byte_offset;
    }

    void VulkanMemory::copy_mapped(StorageRef storage, void* destination, size_t bytes) {
        const std::byte* source = nullptr;
        {
            std::lock_guard lock(allocations_mutex_);
            const AllocationRecord& record = allocation_for(storage);
            LFS_ASSERT_MSG(record.host_visible && record.mapped != nullptr,
                           "read_readback requires host-visible Vulkan storage");
            source = record.mapped + storage.byte_offset;
        }
        std::memcpy(destination, source, bytes);
    }

    StorageRef VulkanMemory::allocate_storage(const size_t bytes, const size_t alignment,
                                              const bool host_visible,
                                              const ExecContext& context) {
        const bool direct_class = context.allocation_class == AllocationClass::Direct;
        LFS_ASSERT_MSG(bytes > 0, "Vulkan allocation requires a non-zero byte count");
        LFS_ASSERT_MSG(alignment == 0 || (alignment & (alignment - 1)) == 0,
                       "Vulkan allocation alignment must be zero or a power of two");
        if (MemoryPressureCoordinator::instance().probe_should_fail(MemoryDomain::VulkanDevice, bytes))
            throw_storage_allocation_error(bytes, alignment, context, VK_ERROR_OUT_OF_DEVICE_MEMORY);
        // Rounding a near-max direct-range size up to a uint32 word can wrap
        // VkDeviceSize; refuse before vmaCreateBuffer sees a truncated size.
        if (bytes >= kDirectLimit &&
            static_cast<VkDeviceSize>(bytes) >
                std::numeric_limits<VkDeviceSize>::max() - (kByteWordBytes - 1)) {
            throw_storage_allocation_error(
                bytes, alignment, context, VK_ERROR_OUT_OF_DEVICE_MEMORY);
        }
        const VkDeviceSize bucket_size = allocation_size(bytes);
        const bool direct = bucket_size >= kDirectLimit && !host_visible;
        // Freed buffers of kDirectLimit and above go back to the driver: a cached
        // one pins its whole pool block while it waits for a same-size request.
        const bool cacheable = host_visible || (!direct_class && !direct);
        const bool holdable = direct && !direct_class;
        const auto fits = [&](const VkDeviceSize size) {
            // Within an eighth of the request and of the same export class, so reuse wastes little and keeps interop.
            return size >= bucket_size && size <= bucket_size + (direct ? bucket_size / 8 : 0) &&
                   (size <= kMaxExportSize) == (bucket_size <= kMaxExportSize);
        };
        // The smallest freed buffer whose commands have not completed yet. It keeps last_use, so record() submits its
        // earlier users first, and its next use waits for every command before it on the queue.
        const auto take_in_flight = [&] {
            auto best = retired_.end();
            for (auto candidate = retired_.begin(); candidate != retired_.end(); ++candidate) {
                const auto& freed = **candidate;
                if (freed.holdable == holdable && freed.cacheable == cacheable && !freed.host_visible && !freed.shared_outside_queue &&
                    fits(freed.allocated_size) && (best == retired_.end() || freed.allocated_size < (*best)->allocated_size))
                    best = candidate;
            }
            if (best == retired_.end())
                return std::unique_ptr<AllocationRecord>{};
            auto taken = std::move(*best);
            retired_.erase(best);
            taken->accesses = {{0, AllocationRecord::Access{.writer = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT}}};
            return taken;
        };
        std::unique_ptr<AllocationRecord> record;
        if (cacheable) {
            std::lock_guard lock(allocations_mutex_);
            collect_retired_locked(context_.completed_timeline());
            auto& free_lists = host_visible ? readback_free_lists_ : free_lists_;
            auto free_iterator = free_lists.find(bucket_size);
            if (free_iterator != free_lists.end() && !free_iterator->second.empty()) {
                record = std::move(free_iterator->second.back());
                free_iterator->second.pop_back();
            } else if (!host_visible) {
                record = take_in_flight();
            }
        } else if (holdable) {
            std::lock_guard lock(allocations_mutex_);
            collect_retired_locked(context_.completed_timeline());
            // Held buffers may be in flight as well.
            const auto held = held_.lower_bound(bucket_size);
            if (held != held_.end() && fits(held->first)) {
                record = std::move(held->second);
                held_.erase(held);
            } else {
                record = take_in_flight();
            }
        }
        if (!record) {
            record = std::make_unique<AllocationRecord>();
            record->allocated_size = bucket_size;
            record->cacheable = cacheable;
            record->holdable = holdable;
            record->host_visible = host_visible;

#if LFS_HAS_CUDA
            VkExternalMemoryBufferCreateInfo external_buffer{
                VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            external_buffer.handleTypes = kVulkanExportMemoryHandleType;
#endif
            VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            buffer_info.size = record->allocated_size;
            buffer_info.usage = kStorageUsage;
            const auto& families = context_.sharing_queue_families();
            buffer_info.sharingMode = families.size() > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
            buffer_info.queueFamilyIndexCount = families.size() > 1 ? families.size() : 0;
            buffer_info.pQueueFamilyIndices = families.data();
            const bool pooled_export =
                exports_memory_ && !host_visible && record->allocated_size <= kMaxExportSize;
            if (pooled_export) {
#if LFS_HAS_CUDA
                buffer_info.pNext = &external_buffer;
#endif
            }
            VmaAllocationCreateInfo allocation_info{};
            VmaAllocationInfo mapping_info{};
            if (host_visible) {
                allocation_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                                        VMA_ALLOCATION_CREATE_MAPPED_BIT;
                allocation_info.usage = VMA_MEMORY_USAGE_AUTO;
#ifdef __APPLE__
                if (!direct)
                    allocation_info.pool = host_pool_;
#endif
                allocation_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            } else {
                allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
                allocation_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                if (!direct)
                    allocation_info.pool = device_pool_;
            }
            if (direct) {
                // Exportable memory that is not dedicated is compressible on NVIDIA. Reading or writing it all over a
                // few hundred MiB takes 5 to 12 times as long.
                allocation_info.pool = pooled_export ? export_pool_ : VK_NULL_HANDLE;
                allocation_info.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
            }
#ifdef __APPLE__
            // Private blocks must declare native export too; this includes large
            // scene attributes and host-visible scalar/readback allocations.
            if (direct && context_.caps().metal_objects) {
                // One block sized to the buffer's requirements, released with the allocation.
                const auto check_setup = [&](const VkResult result, const char* operation) {
                    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
                        result == VK_ERROR_OUT_OF_HOST_MEMORY ||
                        result == VK_ERROR_OUT_OF_POOL_MEMORY ||
                        result == VK_ERROR_FRAGMENTED_POOL)
                        throw_storage_allocation_error(bytes, alignment, context, result);
                    vk_check(&context_, result, operation);
                };
                allocation_info.flags &= ~VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
                VkBuffer probe = VK_NULL_HANDLE;
                check_setup(vkCreateBuffer(context_.device(), &buffer_info, nullptr, &probe),
                            "vkCreateBuffer(export requirements)");
                VkMemoryRequirements requirements{};
                vkGetBufferMemoryRequirements(context_.device(), probe, &requirements);
                vkDestroyBuffer(context_.device(), probe, nullptr);
                VmaPoolCreateInfo pool_info{};
                check_setup(vmaFindMemoryTypeIndexForBufferInfo(
                                context_.allocator(), &buffer_info, &allocation_info,
                                &pool_info.memoryTypeIndex),
                            "vmaFindMemoryTypeIndexForBufferInfo(export block)");
                pool_info.blockSize = align_up(requirements.size, std::max<VkDeviceSize>(requirements.alignment, 65536));
                pool_info.maxBlockCount = 1;
                pool_info.pMemoryAllocateNext = &metal_export_info_;
                record->private_pool = std::make_unique<AllocationRecord::PrivatePool>();
                record->private_pool->allocator = context_.allocator();
                check_setup(vmaCreatePool(context_.allocator(), &pool_info, &record->private_pool->pool),
                            "vmaCreatePool(export block)");
                allocation_info.pool = record->private_pool->pool;
            }
#endif
            VkResult result = vmaCreateBuffer(
                context_.allocator(), &buffer_info, &allocation_info,
                &record->buffer, &record->allocation, &mapping_info);
            if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
                result == VK_ERROR_OUT_OF_HOST_MEMORY ||
                result == VK_ERROR_OUT_OF_POOL_MEMORY ||
                result == VK_ERROR_FRAGMENTED_POOL) {
                context_.recorders().wait_all();
                {
                    std::lock_guard lock(allocations_mutex_);
                    collect_retired_locked(context_.completed_timeline());
                    destroy_free_when_idle_locked();
                }
                result = vmaCreateBuffer(
                    context_.allocator(), &buffer_info, &allocation_info,
                    &record->buffer, &record->allocation, &mapping_info);
            }
            if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
                result == VK_ERROR_OUT_OF_HOST_MEMORY ||
                result == VK_ERROR_OUT_OF_POOL_MEMORY ||
                result == VK_ERROR_FRAGMENTED_POOL) {
                // The same typed failure the CUDA services raise, so callers
                // that retry or report on MemoryAllocationError see one contract.
                throw_storage_allocation_error(bytes, alignment, context, result);
            }
            vk_check(&context_, result, "vmaCreateBuffer(storage)");
            if (host_visible) {
                record->mapped = static_cast<std::byte*>(mapping_info.pMappedData);
                LFS_ASSERT_MSG(record->mapped != nullptr,
                               "host-visible Vulkan storage was not mapped");
            }
            VkBufferDeviceAddressInfo address_info{
                VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            address_info.buffer = record->buffer;
            record->address =
                vkGetBufferDeviceAddress(context_.device(), &address_info);
            LFS_ASSERT_MSG(record->address != 0,
                           "vkGetBufferDeviceAddress returned zero for tensor storage");
        }
        record->requested_size = bytes;
        if (record->last_use <= context_.completed_timeline())
            record->last_use = 0;
        record->descriptor_owner.backend = GpuBackend::Vulkan;
        record->descriptor_owner.pending_recorder.store(0, std::memory_order_relaxed);
        record->descriptor_owner.pending_value.store(0, std::memory_order_relaxed);
        record->descriptor_owner.generation.store(0, std::memory_order_relaxed);
        record->descriptor_owner.gpu_descriptor = GpuStorageDescriptor{
            .native_buffer = handle_value(record->buffer),
            .native_allocation = handle_value(record->allocation),
            .native_context = context_.context_id(),
            .base_address = record->address,
            .byte_size = bytes,
            .accounting_kind = StorageAccountingKind::VulkanOwned,
        };
        StorageMeta* const descriptor = &record->descriptor_owner;
        const uint64_t key = handle_value(record->allocation);
        {
            std::lock_guard lock(allocations_mutex_);
            allocations_.emplace(key, std::move(record));
        }
        return StorageRef{
            .backend = GpuBackend::Vulkan,
            .data = reinterpret_cast<void*>(static_cast<uintptr_t>(
                descriptor->gpu_descriptor.base_address)),
            .byte_offset = 0,
            .dtype = DataType::UInt8,
            .meta = descriptor,
            .flags = allocation_flags(StorageAccountingKind::VulkanOwned, direct_class, true, true),
        };
    }

    VulkanMemory::AllocationRecord& VulkanMemory::allocation_for(
        const StorageRef storage) const {
        LFS_ASSERT_MSG(storage.meta != nullptr,
                       "Vulkan storage is missing its native descriptor");
        const uint64_t key = storage.meta->gpu_descriptor.native_allocation;
        const auto iterator = allocations_.find(key);
        LFS_ASSERT_MSG(iterator != allocations_.end(),
                       "Vulkan storage descriptor does not name a live allocation");
        return *iterator->second;
    }

    VkBuffer VulkanMemory::buffer_for(const StorageRef storage) {
        LFS_ASSERT_MSG(storage.meta != nullptr,
                       "Vulkan storage is missing its native buffer descriptor");
        return handle_from_value<VkBuffer>(storage.meta->gpu_descriptor.native_buffer);
    }

    VkDeviceSize VulkanMemory::offset_for(const StorageRef storage) {
        return storage.byte_offset;
    }

    std::optional<VulkanMemory::CudaBlockInfo>
    VulkanMemory::cuda_block_info(const StorageRef storage) const {
        std::lock_guard lock(allocations_mutex_);
        if (storage.meta == nullptr || storage.backend != GpuBackend::Vulkan) {
            return std::nullopt;
        }
        AllocationRecord& record = allocation_for(storage);
        VmaAllocationInfo2 info{};
        vmaGetAllocationInfo2(context_.allocator(), record.allocation, &info);
        if (info.allocationInfo.deviceMemory == VK_NULL_HANDLE || info.blockSize == 0) {
            return std::nullopt;
        }
        record.shared_outside_queue = true;
        return CudaBlockInfo{
            .memory = info.allocationInfo.deviceMemory,
            .allocation_offset = info.allocationInfo.offset,
            .block_size = info.blockSize,
            .dedicated = info.dedicatedMemory == VK_TRUE,
            .host_visible = record.host_visible,
            .exportable = exports_memory_ && !record.host_visible &&
                          record.allocated_size <= kMaxExportSize,
        };
    }

    uint64_t VulkanMemory::foreign_use(const std::span<const StorageRef> reads,
                                       const std::span<const StorageRef> writes,
                                       const uint64_t current_value) const {
        std::lock_guard lock(allocations_mutex_);
        uint64_t value = 0;
        const auto inspect = [&](const StorageRef storage) {
            if (storage.meta == nullptr || storage.backend != GpuBackend::Vulkan) {
                return;
            }
            const auto last_use = allocation_for(storage).last_use;
            if (last_use != current_value)
                value = std::max(value, last_use);
        };
        std::ranges::for_each(reads, inspect);
        std::ranges::for_each(writes, inspect);
        return value;
    }

    void VulkanMemory::prepare_accesses(const VkCommandBuffer command,
                                        const std::span<const StorageRef> reads,
                                        const std::span<const StorageRef> writes,
                                        const uint64_t timeline_value,
                                        const VkPipelineStageFlags2 stage,
                                        const VkDeviceSize bytes) {
        std::lock_guard lock(allocations_mutex_);
        std::vector<VkBufferMemoryBarrier2> barriers;
        const auto visit = [&](const StorageRef storage, const auto& operation) {
            if (storage.meta == nullptr || storage.backend != GpuBackend::Vulkan)
                return;
            auto& allocation = allocation_for(storage);
            const VkDeviceSize start = bytes == VK_WHOLE_SIZE ? 0 : storage.byte_offset;
            const VkDeviceSize end = bytes == VK_WHOLE_SIZE ? allocation.allocated_size : start + bytes;
            LFS_ASSERT_MSG(start < end && end <= allocation.allocated_size,
                           "Vulkan access exceeds its buffer");
            operation(allocation, start, end);
        };
        const auto dependency = [&](const StorageRef storage, const bool write) {
            visit(storage, [&](AllocationRecord& allocation, const VkDeviceSize start,
                               const VkDeviceSize end) {
                const auto& ranges = allocation.accesses;
                for (auto it = std::prev(ranges.upper_bound(start)); it != ranges.end() && it->first < end; ++it) {
                    const auto& access = it->second;
                    const bool raw = access.writer != 0 && (access.visible_to & stage) != stage;
                    if (!write && !raw)
                        continue;
                    const auto source = access.writer | (write ? access.readers : 0);
                    if (source == 0)
                        continue;
                    const auto next = std::next(it);
                    const VkDeviceSize range_start = std::max(start, it->first);
                    const VkDeviceSize range_end = next == ranges.end() ? end : std::min(end, next->first);
                    barriers.push_back(VkBufferMemoryBarrier2{
                        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                        .srcStageMask = source,
                        .srcAccessMask = access.writer != 0 ? VK_ACCESS_2_MEMORY_WRITE_BIT : 0,
                        .dstStageMask = stage,
                        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | (write ? VK_ACCESS_2_MEMORY_WRITE_BIT : 0),
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .buffer = allocation.buffer,
                        .offset = range_start,
                        .size = range_end - range_start,
                    });
                }
            });
        };
        for (const auto storage : reads)
            dependency(storage, false);
        for (const auto storage : writes)
            dependency(storage, true);
        if (!barriers.empty()) {
            const VkDependencyInfo info{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .bufferMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
                .pBufferMemoryBarriers = barriers.data(),
            };
            vkCmdPipelineBarrier2(command, &info);
        }
        const auto update = [&](const StorageRef storage, const bool write) {
            visit(storage, [&](AllocationRecord& allocation, const VkDeviceSize start,
                               const VkDeviceSize end) {
                auto& ranges = allocation.accesses;
                const auto split = [&](const VkDeviceSize offset) {
                    return ranges.try_emplace(offset, std::prev(ranges.upper_bound(offset))->second).first;
                };
                const auto first = split(start);
                const auto last = end == allocation.allocated_size ? ranges.end() : split(end);
                for (auto it = first; it != last; ++it) {
                    if (write) {
                        it->second = AllocationRecord::Access{.writer = stage};
                    } else {
                        it->second.readers |= stage;
                        it->second.visible_to |= stage;
                    }
                }
                for (auto it = ranges.begin(); it != ranges.end();) {
                    const auto next = std::next(it);
                    if (next != ranges.end() && next->second == it->second)
                        ranges.erase(next);
                    else
                        it = next;
                }
                allocation.last_use = std::max(allocation.last_use, timeline_value);
            });
        };
        for (const auto storage : reads)
            update(storage, false);
        for (const auto storage : writes)
            update(storage, true);
    }

    // Every upload goes through the staging ring, so the caller has its source back once the bytes are there. A
    // synchronous upload owes no more (CopyRequest::synchronous): later GPU work and host reads of the destination
    // come after the staged copy, so the host doesn't wait for it.
    void VulkanMemory::copy_host_to_device(const CopyRequest& request) {
        if (request.bytes == 0) {
            return;
        }
        std::lock_guard staging_lock(uploads_.mutex);
        const auto* source = static_cast<const std::byte*>(request.src.data) +
                             request.src.byte_offset;
        for (size_t offset = 0; offset < request.bytes; offset += kTransferChunk) {
            const StagingSlice slice = acquire_staging(uploads_, std::min(kTransferChunk, request.bytes - offset), 16);
            std::memcpy(slice.mapped, source + offset, slice.size);
            auto destination = request.dst;
            destination.byte_offset += offset;
            const std::array writes{destination};
            const uint64_t value = context_.recorders().record(
                {}, writes, [&](const VkCommandBuffer command) {
                    const VkBufferCopy region{
                        .srcOffset = slice.offset,
                        .dstOffset = offset_for(request.dst) + offset,
                        .size = slice.size,
                    };
                    vkCmdCopyBuffer(command, slice.buffer, buffer_for(request.dst), 1,
                                    &region);
                },
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, slice.size);
            retire_staging(uploads_, value);
            if (request.bytes > kTransferChunk)
                context_.recorders().flush_current();
        }
    }

    void VulkanMemory::copy_device_to_device(const CopyRequest& request) {
        if (request.bytes == 0) {
            return;
        }
        const std::array reads{request.src};
        const std::array writes{request.dst};
        // Device memory is only read after the recorder has ordered it behind this copy, so `synchronous` needs no wait.
        context_.recorders().record(
            reads, writes, [&](const VkCommandBuffer command) {
                const VkDeviceSize source = offset_for(request.src);
                const VkDeviceSize destination = offset_for(request.dst);
                const size_t head = ((source ^ destination) & 15u) == 0
                                        ? std::min<size_t>(request.bytes, (16u - (source & 15u)) & 15u)
                                        : request.bytes;
                const size_t bulk = (request.bytes - head) & ~size_t{15};
                // Copies and fills go in pieces of kPieceBytes, each with its own offsets. Through MoltenVK a
                // vkCmdCopyBuffer region past 4 GiB does not arrive whole: one of 2^32 + 1 bytes from an odd offset
                // moved 1 byte, one of 2^34 + 4 bytes from a 4-byte offset moved 4 bytes, and a 16-byte-aligned one of
                // 2^34 + 48 bytes arrived at its start but not from 2^34 - 8 KiB on. A 68.7 GB vkCmdFillBuffer is
                // refused at vkEndCommandBuffer. The pieces cost other drivers nothing and keep the bulk of a copy
                // 16-byte aligned and a fill 4-byte aligned.
                size_t offset = 0;
                for (const size_t bytes : {head, bulk, request.bytes - head - bulk}) {
                    for_each_piece(bytes, kPieceBytes, [&](const size_t first, const size_t count) {
                        const VkBufferCopy region{source + offset + first, destination + offset + first, count};
                        vkCmdCopyBuffer(command, buffer_for(request.src), buffer_for(request.dst), 1, &region);
                    });
                    offset += bytes;
                }
            },
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, request.bytes);
    }

    void VulkanMemory::memset(const FillRequest& request) {
        if (request.bytes == 0) {
            return;
        }
        // vkCmdFillBuffer requires a 4-byte-aligned dstOffset (VUID-vkCmdFillBuffer-dstOffset-00028),
        // so an odd-offset view (a UInt8/Bool/Float16 slice or append_zeros after an odd count) fills
        // only its 4-byte-aligned interior with the fill command and patches the unaligned head and
        // tail bytes through a staging copy.
        const VkDeviceSize dst_offset = offset_for(request.dst);
        const size_t head_bytes =
            std::min<size_t>(request.bytes, (4 - (static_cast<size_t>(dst_offset) & 3)) & 3);
        const size_t aligned_bytes = (request.bytes - head_bytes) & ~size_t{3};
        const size_t tail_bytes = request.bytes - head_bytes - aligned_bytes;
        const size_t edge_bytes = head_bytes + tail_bytes;
        std::unique_lock staging_lock(uploads_.mutex, std::defer_lock);
        StagingSlice edge{};
        if (edge_bytes != 0) {
            staging_lock.lock();
            edge = acquire_staging(uploads_, edge_bytes, 4);
            std::memset(edge.mapped, request.value, edge_bytes);
        }
        const std::array writes{request.dst};
        const uint64_t value = context_.recorders().record(
            {}, writes, [&](const VkCommandBuffer command) {
                // The aligned interior in pieces of kPieceBytes; one below that, as before.
                const uint32_t pattern = static_cast<uint32_t>(request.value) * 0x01010101u;
                for_each_piece(aligned_bytes, kPieceBytes, [&](const size_t first, const size_t count) {
                    vkCmdFillBuffer(command, buffer_for(request.dst), dst_offset + head_bytes + first, count, pattern);
                });
                std::array<VkBufferCopy, 2> regions{};
                uint32_t region_count = 0;
                if (head_bytes != 0) {
                    regions[region_count++] = VkBufferCopy{
                        .srcOffset = edge.offset,
                        .dstOffset = dst_offset,
                        .size = head_bytes,
                    };
                }
                if (tail_bytes != 0) {
                    regions[region_count++] = VkBufferCopy{
                        .srcOffset = edge.offset + head_bytes,
                        .dstOffset = dst_offset + head_bytes + aligned_bytes,
                        .size = tail_bytes,
                    };
                }
                if (region_count != 0) {
                    vkCmdCopyBuffer(command, edge.buffer, buffer_for(request.dst),
                                    region_count, regions.data());
                }
            },
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, request.bytes);
        if (edge_bytes != 0) {
            retire_staging(uploads_, value);
        }
    }

    void VulkanMemory::deallocate(const StorageRef storage) noexcept {
        try {
            if (storage.meta == nullptr) {
                return;
            }
            std::lock_guard lock(allocations_mutex_);
            if (shutting_down_) {
                return;
            }
            if (storage.meta->gpu_descriptor.native_context != context_.context_id()) {
                return;
            }
            const uint64_t key = storage.meta->gpu_descriptor.native_allocation;
            const auto iterator = allocations_.find(key);
            if (iterator == allocations_.end()) {
                return;
            }
            retired_.push_back(std::move(iterator->second));
            allocations_.erase(iterator);
            collect_retired_locked(context_.completed_timeline());
        } catch (const std::exception& error) {
            LOG_WARN("Vulkan storage release failed: {}", error.what());
        }
    }

    // Keeps a completed direct buffer in held_ while they all stay within the spare limit; the least recently used
    // ones make room.
    bool VulkanMemory::keep_spare_locked(std::unique_ptr<AllocationRecord>& record,
                                         std::vector<std::unique_ptr<AllocationRecord>>& released) {
        if (record->allocated_size > spare_limit_)
            return false;
        VkDeviceSize spare = record->allocated_size;
        for (const auto& [size, kept] : held_)
            spare += size;
        while (spare > spare_limit_) {
            const auto oldest = std::ranges::min_element(held_, {}, [](const auto& entry) { return entry.second->last_use; });
            spare -= oldest->first;
            released.push_back(std::move(oldest->second));
            held_.erase(oldest);
        }
        held_.emplace(record->allocated_size, std::move(record));
        return true;
    }

    void VulkanMemory::collect_retired_locked(const uint64_t completed) {
        std::vector<std::unique_ptr<AllocationRecord>> released;
        std::erase_if(retired_, [&](auto& record) {
            const bool done = record->last_use <= completed;
            if (record->holdable && freed_memory_holds_ != 0 && (done || !record->shared_outside_queue)) {
                held_.emplace(record->allocated_size, std::move(record));
                return true;
            }
            if (!done) {
                return false;
            }
            if (record->holdable && !record->shared_outside_queue && keep_spare_locked(record, released)) {
                return true;
            }
            if (!record->cacheable) {
                released.push_back(std::move(record));
            } else if (record->host_visible) {
                readback_free_lists_[record->allocated_size].push_back(std::move(record));
            } else {
                free_lists_[record->allocated_size].push_back(std::move(record));
            }
            return true;
        });
#ifdef __APPLE__
        // Without a freed-memory hold, held_ only parks buffers that waited for an idle queue.
        const bool release_parked = freed_memory_holds_ == 0 && !held_.empty();
#else
        constexpr bool release_parked = false;
#endif
        if (released.empty() && !release_parked) {
            return;
        }
        const auto destroy = [&] {
            for (auto& record : released) {
                vmaDestroyBuffer(context_.allocator(), record->buffer,
                                 record->allocation);
            }
            released.clear();
            if (release_parked) {
                for (auto& [size, record] : held_) {
                    (void)size;
                    vmaDestroyBuffer(context_.allocator(), record->buffer, record->allocation);
                }
                held_.clear();
            }
        };
#ifdef __APPLE__
        // See run_while_queue_idle: memory is freed only with nothing in flight.
        // A training queue can stay busy for many steps; park completed direct
        // buffers for same-size reuse instead of letting each step add new ones.
        if (!context_.run_while_queue_idle(destroy)) {
            for (auto& record : released) {
                if (record->holdable && !record->shared_outside_queue)
                    held_.emplace(record->allocated_size, std::move(record));
                else
                    retired_.push_back(std::move(record));
            }
        }
#else
        destroy();
#endif
    }

    void VulkanMemory::destroy_free_when_idle_locked() {
#ifdef __APPLE__
        // See run_while_queue_idle; pooled blocks stay cached when work is in flight.
        (void)context_.run_while_queue_idle([&] { destroy_free_locked(); });
#else
        destroy_free_locked();
#endif
    }

    void VulkanMemory::destroy_free_locked() {
        const uint64_t completed = context_.completed_timeline();
        for (auto& [size, record] : held_) {
            (void)size;
            if (shutting_down_ || record->last_use <= completed) {
                vmaDestroyBuffer(context_.allocator(), record->buffer, record->allocation);
            } else {
                // Still in flight: destroy it once its last use completes.
                record->holdable = false;
                retired_.push_back(std::move(record));
            }
        }
        held_.clear();
        for (auto* lists : {&free_lists_, &readback_free_lists_}) {
            for (auto& [size, records] : *lists) {
                (void)size;
                for (auto& record : records) {
                    vmaDestroyBuffer(context_.allocator(), record->buffer,
                                     record->allocation);
                }
            }
            lists->clear();
        }
    }

    uint64_t VulkanMemory::copy_to_readback(StorageRef src, StorageRef dst, size_t bytes) {
        const std::array reads{src};
        const std::array writes{dst};
        const uint64_t value = context_.recorders().record(
            reads, writes, [&](const VkCommandBuffer command) {
                // In pieces of kPieceBytes; one below that, as before.
                for_each_piece(bytes, kPieceBytes, [&](const size_t first, const size_t count) {
                    const VkBufferCopy region{offset_for(src) + first, offset_for(dst) + first, count};
                    vkCmdCopyBuffer(command, buffer_for(src), buffer_for(dst), 1, &region);
                });
                const VkMemoryBarrier2 host_read{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                    .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
                };
                const VkDependencyInfo dependency{
                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    .memoryBarrierCount = 1,
                    .pMemoryBarriers = &host_read,
                };
                vkCmdPipelineBarrier2(command, &dependency);
            },
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, bytes);
        context_.recorders().flush_current();
        return value;
    }

    void VulkanMemory::trim() {
        context_.recorders().flush_all();
#ifdef __APPLE__
        context_.wait(context_.submitted_timeline()); // see collect_retired_locked
#endif
        std::lock_guard lock(allocations_mutex_);
        collect_retired_locked(context_.completed_timeline());
        // A trim also discards buffers whose last GPU use is still pending.
        // Reclaim them after completion instead of repopulating the cache.
        for (auto& record : retired_) {
            record->cacheable = false;
            record->holdable = false;
        }
        destroy_free_when_idle_locked();
    }

    void VulkanMemory::hold_freed(const bool hold) {
        std::lock_guard lock(allocations_mutex_);
        if (hold) {
            ++freed_memory_holds_;
            return;
        }
        if (freed_memory_holds_ == 0 || --freed_memory_holds_ != 0)
            return;
        // Held buffers retire like any other freed direct buffer: destroyed once
        // their last use completes (and, on Apple, while the queue is idle).
        for (auto& [size, record] : held_) {
            (void)size;
            record->holdable = false;
            retired_.push_back(std::move(record));
        }
        held_.clear();
        collect_retired_locked(context_.completed_timeline());
    }

    MemoryInfo VulkanMemory::stats() const {
        MemoryInfo result;
        std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
        vmaGetHeapBudgets(context_.allocator(), budgets.data());
        for (uint32_t index = 0;
             index < context_.memory_properties().memoryHeapCount; ++index) {
            if ((context_.memory_properties().memoryHeaps[index].flags &
                 VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) {
                continue;
            }
            result.total_bytes += budgets[index].budget;
            result.allocated_bytes += budgets[index].usage;
        }
        result.free_bytes = result.total_bytes > result.allocated_bytes
                                ? result.total_bytes - result.allocated_bytes
                                : 0;
        result.device_id = static_cast<int>(context_.device_index());
        return result;
    }

    size_t VulkanMemory::cached_bytes() const noexcept {
        std::lock_guard lock(allocations_mutex_);
        size_t result = 0;
        for (const auto& [size, record] : held_) {
            (void)record;
            result += static_cast<size_t>(size);
        }
        for (const auto* lists : {&free_lists_, &readback_free_lists_}) {
            for (const auto& [size, records] : *lists) {
                result += static_cast<size_t>(size) * records.size();
            }
        }
        return result;
    }

    uint64_t VulkanMemory::live_object_count() const noexcept {
        std::lock_guard lock(allocations_mutex_);
        size_t free_count = 0;
        for (const auto* lists : {&free_lists_, &readback_free_lists_}) {
            for (const auto& [size, records] : *lists) {
                (void)size;
                free_count += records.size();
            }
        }
        return allocations_.size() + retired_.size() + held_.size() + free_count +
               (uploads_.buffer != VK_NULL_HANDLE ? 1 : 0) + (parameters_.buffer != VK_NULL_HANDLE ? 1 : 0);
    }

    bool VulkanMemory::owns_address(const void* const pointer) const noexcept {
        const uint64_t address = reinterpret_cast<uintptr_t>(pointer);
        std::lock_guard lock(allocations_mutex_);
        return std::ranges::any_of(allocations_, [address](const auto& entry) {
            const auto& record = entry.second;
            return address >= record->address &&
                   address < record->address + record->requested_size;
        });
    }

    StorageRef VulkanMemory::borrow_address(const void* pointer, const size_t bytes) const {
        const uint64_t address = reinterpret_cast<uintptr_t>(pointer);
        std::lock_guard lock(allocations_mutex_);
        for (const auto& [key, record] : allocations_) {
            if (address >= record->address && address - record->address <= record->requested_size &&
                bytes <= record->requested_size - (address - record->address)) {
                return {.backend = GpuBackend::Vulkan,
                        .data = reinterpret_cast<void*>(record->address),
                        .byte_offset = static_cast<size_t>(address - record->address),
                        .dtype = DataType::UInt8,
                        .meta = &record->descriptor_owner};
            }
        }
        throw std::invalid_argument("Vulkan tensor view is outside a live allocation");
    }

    void VulkanMemory::shutdown() {
        std::scoped_lock lock(allocations_mutex_, uploads_.mutex, parameters_.mutex);
        if (shutting_down_) {
            return;
        }
        shutting_down_ = true;
        // Client allocations still alive at shutdown are a leak unless a test keeps
        // them on purpose; the count is exposed so the G4 fixture can assert on it.
        g_last_shutdown_live_allocations.store(allocations_.size(), std::memory_order_release);
        for (auto& [key, record] : allocations_) {
            (void)key;
            vmaDestroyBuffer(context_.allocator(), record->buffer,
                             record->allocation);
        }
        allocations_.clear();
        for (auto& record : retired_) {
            vmaDestroyBuffer(context_.allocator(), record->buffer,
                             record->allocation);
        }
        retired_.clear();
        destroy_free_locked();
        destroy_staging(uploads_);
        destroy_staging(parameters_);
        if (parameter_pool_ != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(context_.device(), parameter_pool_, nullptr);
        if (parameter_layout_ != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(context_.device(), parameter_layout_, nullptr);
        parameter_pool_ = VK_NULL_HANDLE;
        parameter_layout_ = VK_NULL_HANDLE;
        parameter_set_ = VK_NULL_HANDLE;
#ifdef __APPLE__
        if (host_pool_ != VK_NULL_HANDLE) {
            vmaDestroyPool(context_.allocator(), host_pool_);
            host_pool_ = VK_NULL_HANDLE;
        }
#endif
        if (export_pool_ != VK_NULL_HANDLE) {
            vmaDestroyPool(context_.allocator(), export_pool_);
            export_pool_ = VK_NULL_HANDLE;
        }
        if (device_pool_ != VK_NULL_HANDLE) {
            vmaDestroyPool(context_.allocator(), device_pool_);
            device_pool_ = VK_NULL_HANDLE;
        }
    }

} // namespace lfs::core::internal
