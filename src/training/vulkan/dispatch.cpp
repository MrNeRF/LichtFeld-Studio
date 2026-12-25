/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "dispatch.hpp"
#include "core/logger.hpp"
#include "core/tensor/backend/vulkan/vk_recorder.hpp"
#include "fast_state.hpp"
#include "training_shader_table.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <ranges>
#include <set>
#include <stop_token>
#include <thread>
#include <tuple>
namespace lfs::training::vulkan {
    using namespace core::internal;
    namespace {
        struct Push {
            uint64_t parameters;
        };
        static_assert(sizeof(Push) == 8);
        struct ShaderModule {
            VkDevice device;
            VkShaderModule handle;
            ~ShaderModule() { vkDestroyShaderModule(device, handle, nullptr); }
        };
        struct Pipeline {
            std::shared_ptr<VulkanContext> context;
            VkPipelineLayout layout = VK_NULL_HANDLE;
            VkPipeline handle = VK_NULL_HANDLE;
            ~Pipeline() {
                if (!context || context->device() == VK_NULL_HANDLE)
                    return;
                if (handle != VK_NULL_HANDLE)
                    vkDestroyPipeline(context->device(), handle, nullptr);
                if (layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(context->device(), layout, nullptr);
            }
        };

        std::shared_ptr<Pipeline> create_pipeline(const std::shared_ptr<VulkanContext>& context, std::string_view name, uint32_t specialization) {
            const bool fast_step = name.starts_with("fast_fused") || name.starts_with("fast_rows");
            const bool fast = name == "fast_forward" || name == "fast_backward" || name == "fast_backward_atomic" || fast_step;
            const bool fast_raster = fast && !fast_step && (specialization & 15u) == (name == "fast_forward" ? 5u : 0u);
            const bool gsplat_raster = name == "gsplat_raster" ||
                                       ((name == "gsplat_backward" || name == "gsplat_backward_atomic") && (specialization & 15u) == 0);
            VkPhysicalDeviceSubgroupSizeControlProperties size_properties{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
            VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            properties.pNext = &size_properties;
            vkGetPhysicalDeviceProperties2(context->physical_device(), &properties);
            // Raster kernels with a 32-lane layout require wave32 wherever the
            // device lets a compute pipeline require it.
            const bool wave32 = context->caps().subgroup_size_control &&
                                context->caps().min_subgroup_size <= 32 && context->caps().max_subgroup_size >= 32 &&
                                (size_properties.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                                size_properties.maxComputeWorkgroupSubgroups >= 4;
            // Every Fast pipeline of a device drops a requested quadrant layout
            // together, so forward and backward always agree on it.
            if (fast && !wave32)
                specialization &= ~fast_quadrants;
            const bool quadrant = fast && (specialization & fast_quadrants) != 0;
            const std::string_view module_name = !fast_raster || !quadrant ? name
                                                 : name == "fast_forward"  ? "fast_blend"
                                                 : name == "fast_backward" ? "fast_walk"
                                                                           : "fast_walk_atomic";
            const auto modules = vulkan::embedded_training_shaders();
            const auto module = std::ranges::find(modules, module_name,
                                                  &vulkan::EmbeddedShader::name);
            LFS_ASSERT_MSG(module != modules.end(), "Vulkan training shader module is missing");
            VkShaderModuleCreateInfo shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            shader_info.codeSize = module->words.size_bytes();
            shader_info.pCode = module->words.data();
            VkShaderModule shader = VK_NULL_HANDLE;
            vk_check(context.get(), vkCreateShaderModule(context->device(), &shader_info, nullptr, &shader),
                     "vkCreateShaderModule(training.dispatch)");
            const ShaderModule shader_lifetime{context->device(), shader};
            auto pipeline = std::make_shared<Pipeline>();
            pipeline->context = context;
            VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
            VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            const VkDescriptorSetLayout parameter_layout = context->memory().parameter_layout();
            layout_info.setLayoutCount = 1;
            layout_info.pSetLayouts = &parameter_layout;
            layout_info.pushConstantRangeCount = 1;
            layout_info.pPushConstantRanges = &range;
            const VkResult layout_created = vkCreatePipelineLayout(context->device(), &layout_info, nullptr, &pipeline->layout);
            if (layout_created != VK_SUCCESS)
                pipeline->layout = VK_NULL_HANDLE; // Failed creation leaves the output undefined.
            vk_check(context.get(), layout_created, "vkCreatePipelineLayout(training.dispatch)");
            VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            stage.module = shader;
            stage.pName = "main";
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required_size{
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
            // gsplat keeps its shuffle path on default 64-lane devices only.
            if ((fast_raster && quadrant) || (gsplat_raster && wave32 && context->caps().subgroup_size == 64)) {
                required_size.requiredSubgroupSize = 32;
                stage.pNext = &required_size;
            }
            const VkSpecializationMapEntry entry{0, 0, sizeof(specialization)};
            const VkSpecializationInfo constants{1, &entry, sizeof(specialization), &specialization};
            if (specialization != UINT32_MAX)
                stage.pSpecializationInfo = &constants;
            VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            info.stage = stage;
            info.layout = pipeline->layout;
            const auto started = std::chrono::steady_clock::now();
            auto result = vkCreateComputePipelines(context->device(), context->pipeline_cache(), 1, &info, nullptr, &pipeline->handle);
            if (result != VK_SUCCESS && info.stage.pNext && !fast && result != VK_ERROR_DEVICE_LOST) {
                LOG_WARN("Vulkan training kernel {}: wave32 pipeline rejected (VkResult {}); falling back to the device default subgroup size",
                         name, static_cast<int>(result));
                if (pipeline->handle != VK_NULL_HANDLE) {
                    vkDestroyPipeline(context->device(), pipeline->handle, nullptr);
                    pipeline->handle = VK_NULL_HANDLE;
                }
                info.stage.pNext = nullptr;
                result = vkCreateComputePipelines(context->device(), context->pipeline_cache(), 1, &info, nullptr, &pipeline->handle);
            }
            vk_check(context.get(), result, "vkCreateComputePipelines(training.dispatch)");
            LOG_DEBUG("Vulkan training kernel {} stage {}: pipeline ready after {} ms", name, specialization,
                      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count());
            if (info.stage.pNext)
                LOG_DEBUG("Vulkan training kernel {} stage {} uses required subgroup size 32", name, specialization);
            if (info.stage.pNext && name == "fast_forward")
                LOG_INFO("Vulkan Fast raster forward: using subgroup size 32");
            return pipeline;
        }

        // The pipelines of every kernel variant. Compiling one takes 10 to 400 ms, so prepare() has a few threads
        // compile what later steps will ask for; get() waits for its own variant only.
        class PipelineCache {
        public:
            std::shared_ptr<Pipeline> get(const std::shared_ptr<VulkanContext>& context, const std::string_view name, const uint32_t specialization) {
                std::shared_ptr<Slot> slot;
                {
                    std::lock_guard lock(mutex_);
                    slot = find(*context, name, specialization).first;
                }
                return slot->get(context, name, specialization);
            }
            void prepare(const std::shared_ptr<VulkanContext>& context, const std::string_view name, const uint32_t specialization) {
                std::lock_guard lock(mutex_);
                const auto [slot, created] = find(*context, name, specialization);
                if (!created)
                    return;
                queue_.push_back({context, std::string(name), specialization, slot});
                if (workers_.size() < std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u) && workers_.size() < queue_.size() + busy_)
                    workers_.emplace_back([this](const std::stop_token stop) { work(stop); });
                wake_.notify_one();
            }

        private:
            struct Slot {
                std::mutex mutex;
                std::shared_ptr<Pipeline> pipeline;
                std::shared_ptr<Pipeline> get(const std::shared_ptr<VulkanContext>& context, const std::string_view name, const uint32_t specialization) {
                    std::lock_guard lock(mutex);
                    if (!pipeline)
                        pipeline = create_pipeline(context, name, specialization);
                    return pipeline;
                }
            };
            struct Request {
                std::shared_ptr<VulkanContext> context;
                std::string name;
                uint32_t specialization;
                std::shared_ptr<Slot> slot;
            };
            std::pair<std::shared_ptr<Slot>, bool> find(VulkanContext& context, const std::string_view name, const uint32_t specialization) {
                const uint64_t id = context.context_id();
                if (contexts_.insert(id).second)
                    context.on_shutdown([this, id] { release(id); });
                auto [entry, created] = slots_.try_emplace(std::tuple{id, std::string(name), specialization});
                if (created)
                    entry->second = std::make_shared<Slot>();
                return {entry->second, created};
            }
            void work(const std::stop_token stop) {
                std::unique_lock lock(mutex_);
                while (wake_.wait(lock, stop, [&] { return !queue_.empty(); })) {
                    const Request request = std::move(queue_.front());
                    queue_.pop_front();
                    ++busy_;
                    lock.unlock();
                    try {
                        (void)request.slot->get(request.context, request.name, request.specialization);
                    } catch (const std::exception& error) {
                        // The step that needs the kernel compiles it again and reports the failure.
                        LOG_DEBUG("Vulkan training kernel {} stage {} did not compile ahead: {}", request.name, request.specialization, error.what());
                    }
                    lock.lock();
                    --busy_;
                }
            }
            // Runs before the device goes away: no thread may still compile for it then.
            void release(const uint64_t id) {
                std::vector<std::jthread> workers;
                {
                    std::lock_guard lock(mutex_);
                    queue_.clear();
                    workers.swap(workers_);
                }
                workers.clear();
                std::lock_guard lock(mutex_);
                std::erase_if(slots_, [id](const auto& entry) { return std::get<0>(entry.first) == id; });
                contexts_.erase(id);
            }

            std::mutex mutex_;
            std::condition_variable_any wake_;
            std::map<std::tuple<uint64_t, std::string, uint32_t>, std::shared_ptr<Slot>> slots_;
            std::set<uint64_t> contexts_;
            std::deque<Request> queue_;
            size_t busy_ = 0;
            std::vector<std::jthread> workers_;
        };
        PipelineCache& pipelines() {
            static PipelineCache cache;
            return cache;
        }

    } // namespace
    StorageRef ref(const core::Tensor& tensor) {
        auto storage = storage_ref(tensor);
        LFS_ASSERT_MSG(storage.backend == core::GpuBackend::Vulkan,
                       "Vulkan training received storage from another backend");
        return storage;
    }
    uint64_t address(const core::Tensor& tensor) {
        return tensor.is_valid() && tensor.numel() ? vk::address(ref(tensor)) : 0;
    }
    void dispatch(std::string_view name, const void* parameters, size_t bytes,
                  std::span<const StorageRef> reads, std::span<const StorageRef> writes,
                  uint32_t group_count, uint32_t specialization, StorageRef indirect, VkDeviceSize indirect_offset) {
        if (!group_count && !indirect.meta)
            return;
        auto context = acquire_vulkan_context();
        auto pipeline = pipelines().get(context, name, specialization);
        std::vector<StorageRef> all_reads(reads.begin(), reads.end());
        if (indirect.meta)
            all_reads.push_back(indirect);
        const std::span block(static_cast<const std::byte*>(parameters), bytes);
        context->memory().record_with_parameters(block, all_reads, writes, [&](VkCommandBuffer command, const VulkanMemory::ParameterBlock& parameters) {
            const Push push{parameters.address};
            vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->handle);
            vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->layout, 0, 1, &parameters.set, 1, &parameters.offset);
            vkCmdPushConstants(command, pipeline->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            if (indirect.meta)
                vkCmdDispatchIndirect(command, VulkanMemory::buffer_for(indirect), VulkanMemory::offset_for(indirect) + indirect_offset);
            else vkCmdDispatch(command, group_count, 1, 1); }, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | (indirect.meta ? VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT : 0), pipeline);
    }
    void prepare(std::string_view name, uint32_t specialization) {
        pipelines().prepare(acquire_vulkan_context(), name, specialization);
    }
    uint32_t groups(size_t work) { return vk::dispatch_groups(*acquire_vulkan_context(), work); }
} // namespace lfs::training::vulkan
