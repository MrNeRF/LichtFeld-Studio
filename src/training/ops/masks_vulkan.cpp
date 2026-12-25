/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/masks_vulkan.hpp"

#include "core/assert.hpp"
#include "core/tensor/backend/vulkan/vk_context.hpp"
#include "core/tensor/backend/vulkan/vk_memory.hpp"
#include "core/tensor/backend/vulkan/vk_ops_common.hpp"
#include "core/tensor/backend/vulkan/vk_recorder.hpp"
#include "core/tensor/internal/tensor_impl.hpp"
#include "mesh_mask_camera.hpp"
#include "training_shader_table.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <ranges>
#include <string_view>
#include <tuple>
#include <vector>

namespace lfs::training {
    namespace {
        using namespace lfs::core::internal;
        using namespace lfs::gpu_ops;

        struct Push {
            uint64_t alpha, mask, roi, output, partials;
            uint64_t extra;
            uint32_t count, mask_bytes, has_roi, mode;
            float power, grad_scale, keep_min, segment_min;
            float bg_r, bg_g, bg_b;
            uint32_t flags;
            uint32_t width, height, radius, padding;
        };
        static_assert(sizeof(Push) == 112);
        static_assert(offsetof(Push, count) == 48);
        static_assert(offsetof(Push, power) == 64);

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

        struct MeshPush {
            uint64_t vertices, indices, samples, large_faces, counters, mask, camera;
            int32_t vertex_count, face_count;
            float z_near;
            int32_t padding;
        };
        static_assert(sizeof(MeshPush) == 72);

        std::shared_ptr<Pipeline> pipeline_for(const std::shared_ptr<VulkanContext>& context,
                                               const std::string_view module_name, const uint32_t push_size,
                                               const uint32_t operation) {
            static std::mutex mutex;
            static std::map<std::tuple<uint64_t, std::string_view, uint32_t>, std::shared_ptr<Pipeline>> cache;
            const auto key = std::tuple{context->context_id(), module_name, operation};
            std::lock_guard lock(mutex);
            if (const auto found = cache.find(key); found != cache.end())
                return found->second;

            const auto modules = vulkan::embedded_training_shaders();
            const auto module = std::ranges::find(modules, module_name, &vulkan::EmbeddedShader::name);
            LFS_ASSERT_MSG(module != modules.end(), "Vulkan mask shader module is missing");
            VkShaderModuleCreateInfo shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            shader_info.codeSize = module->words.size_bytes();
            shader_info.pCode = module->words.data();
            VkShaderModule shader = VK_NULL_HANDLE;
            vk_check(context.get(), vkCreateShaderModule(context->device(), &shader_info, nullptr, &shader),
                     "vkCreateShaderModule(training.masks)");

            auto pipeline = std::make_shared<Pipeline>();
            pipeline->context = context;
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(context->physical_device(), &properties);
            LFS_ASSERT_MSG(push_size <= properties.limits.maxPushConstantsSize,
                           "Vulkan mask parameters exceed device push-constant limit");
            VkPushConstantRange range{};
            range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            range.size = push_size;
            VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layout_info.pushConstantRangeCount = 1;
            layout_info.pPushConstantRanges = &range;
            vk_check(context.get(), vkCreatePipelineLayout(context->device(), &layout_info, nullptr, &pipeline->layout),
                     "vkCreatePipelineLayout(training.masks)");

            const VkSpecializationMapEntry entry{0, 0, sizeof(uint32_t)};
            VkSpecializationInfo specialization{};
            specialization.mapEntryCount = 1;
            specialization.pMapEntries = &entry;
            specialization.dataSize = sizeof(operation);
            specialization.pData = &operation;
            VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            stage.module = shader;
            stage.pName = "main";
            stage.pSpecializationInfo = &specialization;
            VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pipeline_info.stage = stage;
            pipeline_info.layout = pipeline->layout;
            vk_check(context.get(), vkCreateComputePipelines(context->device(), context->pipeline_cache(), 1, &pipeline_info, nullptr, &pipeline->handle),
                     "vkCreateComputePipelines(training.masks)");
            vkDestroyShaderModule(context->device(), shader, nullptr);
            cache.emplace(key, pipeline);
            vulkan::release_at_shutdown(*context, mutex, cache);
            return pipeline;
        }

        StorageRef ref(const Tensor& tensor) {
            const StorageRef storage = storage_ref(tensor);
            LFS_ASSERT_MSG(storage.backend == core::GpuBackend::Vulkan,
                           "Vulkan mask op received storage from another backend");
            return storage;
        }

        template <class Parameters>
        void launch(const std::shared_ptr<VulkanContext>& context, const Parameters& push, const uint32_t operation,
                    const std::vector<StorageRef>& reads, const std::vector<StorageRef>& writes,
                    const uint32_t group_count, const std::string_view module_name = "masks") {
            if (group_count == 0)
                return;
            const auto pipeline = pipeline_for(context, module_name, sizeof(Parameters), operation);
            context->recorders().record(reads, writes, [&](const VkCommandBuffer command) {
                vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->handle);
                vkCmdPushConstants(command, pipeline->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   sizeof(push), &push);
                vkCmdDispatch(command, group_count, 1, 1); }, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_WHOLE_SIZE, pipeline);
        }

        bool has_roi(In roi) { return roi.is_valid() && roi.numel() > 0; }
        bool byte_mask(In mask) {
            return mask.dtype() == core::DataType::UInt8 || mask.dtype() == core::DataType::Bool;
        }
        uint32_t pixel_count(In mask) {
            LFS_ASSERT_MSG(mask.ndim() == 2, "Vulkan mask ops expect a 2D mask");
            const size_t count = mask.shape()[0] * mask.shape()[1];
            LFS_ASSERT_MSG(count <= UINT32_MAX, "Vulkan mask op exceeds 32-bit indexing");
            return static_cast<uint32_t>(count);
        }
        void validate_mask(In mask) {
            LFS_ASSERT_MSG(byte_mask(mask) || mask.dtype() == core::DataType::Float32,
                           "Vulkan mask dtype must be Float32, UInt8 or Bool");
        }
        uint32_t reduce_groups(uint32_t count) { return std::min((count + 255u) / 256u, 1024u); }

        Push make_push(In alpha, In mask, In roi, Out output, Out partials,
                       uint32_t count, uint32_t mode) {
            validate_mask(mask);
            const StorageRef m = ref(mask), out = ref(output);
            const bool use_roi = has_roi(roi);
            const StorageRef roi_ref = use_roi ? ref(roi) : StorageRef{};
            const StorageRef alpha_ref = alpha.is_valid() ? ref(alpha) : StorageRef{};
            const StorageRef partial_ref = partials.is_valid() ? ref(partials) : StorageRef{};
            return {alpha.is_valid() ? vk::address(alpha_ref) : 0, vk::address(m),
                    use_roi ? vk::address(roi_ref) : 0, vk::address(out),
                    partials.is_valid() ? vk::address(partial_ref) : 0, 0,
                    count, byte_mask(mask) ? 1u : 0u, use_roi ? 1u : 0u, mode,
                    0.0f, 0.0f, kernels::kMaskKeepMin, kernels::kMaskSegmentMin,
                    0.0f, 0.0f, 0.0f, 0u, 0u, 0u, 0u, 0u};
        }

        std::vector<StorageRef> mask_reads(In mask, In roi) {
            std::vector<StorageRef> reads{ref(mask)};
            if (has_roi(roi))
                reads.push_back(ref(roi));
            return reads;
        }

        void photometric_weight(In mask, In roi, Out weight, MaskPhotoMode mode) {
            const uint32_t count = pixel_count(mask);
            if (count == 0)
                return;
            Tensor no_alpha, no_partials;
            const Push push = make_push(no_alpha, mask, roi, weight, no_partials, count, static_cast<uint32_t>(mode));
            const auto context = acquire_vulkan_context();
            launch(context, push, 0, mask_reads(mask, roi), {ref(weight)}, vk::dispatch_groups(*context, count));
        }

        void penalty(In alpha, In mask, In roi, Out grad_alpha, Out reduction_temp, Out loss,
                     const MaskOpacityMode mode, const float power, const float scale, const bool consistency) {
            const uint32_t count = pixel_count(mask);
            if (count == 0)
                return;
            const uint32_t groups = reduce_groups(count);
            const StorageRef grad = ref(grad_alpha), scratch = ref(reduction_temp), loss_ref = ref(loss);
            const auto context = acquire_vulkan_context();
            if (!consistency && scale == 0.0f) {
                Tensor no_alpha, no_roi, no_partials;
                Push push = make_push(no_alpha, mask, no_roi, grad_alpha, no_partials, count, 0);
                const StorageRef loss_address = loss_ref;
                push.alpha = vk::address(loss_address);
                launch(context, push, 4, {}, {grad, loss_ref}, vk::dispatch_groups(*context, count));
                return;
            }

            Push push = make_push(alpha, mask, roi, grad_alpha, reduction_temp, count,
                                  consistency ? 0u : static_cast<uint32_t>(mode));
            push.power = power;
            push.grad_scale = (consistency ? scale : scale) / static_cast<float>(count);
            std::vector<StorageRef> reads{ref(alpha), ref(mask)};
            if (has_roi(roi))
                reads.push_back(ref(roi));
            std::vector<StorageRef> writes{grad, scratch};
            launch(context, push, consistency ? 2u : 1u, reads, writes, groups);

            Push reduce{};
            reduce.output = vk::address(loss_ref);
            reduce.partials = vk::address(scratch);
            reduce.count = count;
            reduce.mode = groups;
            reduce.power = scale;
            launch(context, reduce, 3, {scratch}, {loss_ref}, 1);
        }

        void opacity_penalty(In alpha, In mask, In roi, Out grad_alpha, Out reduction_temp,
                             Out loss, MaskOpacityMode mode, float power, float scale) {
            penalty(alpha, mask, roi, grad_alpha, reduction_temp, loss, mode, power, scale, false);
        }
        void alpha_consistency(In alpha, In mask, In roi, Out grad_alpha, Out reduction_temp,
                               Out loss, float weight) {
            penalty(alpha, mask, roi, grad_alpha, reduction_temp, loss, MaskOpacityMode::BinaryGt0,
                    0.0f, weight, true);
        }

        Tensor mesh_coverage(In vertices, In indices, const MeshMaskCamera& camera, In samples,
                             const core::UndistortParams* distortion, const float z_near) {
            const Tensor* const sample_map = distortion ? &samples : nullptr;
            validate_mesh_coverage(vertices, indices, camera, sample_map, distortion, z_near);
            auto mask = Tensor::zeros({static_cast<size_t>(camera.height), static_cast<size_t>(camera.width)},
                                      core::Device::GPU, core::DataType::UInt8);
            const auto face_count = static_cast<uint32_t>(indices.shape()[0]);
            if (face_count == 0)
                return mask;
            const auto packed = pack_mesh_mask_camera(camera, sample_map, distortion);
            const auto camera_block =
                Tensor::from_blob(const_cast<MeshMaskCameraBlock*>(&packed), {sizeof(packed)},
                                  core::Device::CPU, core::DataType::UInt8)
                    .clone()
                    .to(core::Device::GPU);
            const auto input_vertices = vertices.contiguous();
            const auto input_indices = indices.contiguous();
            const auto input_samples = sample_map ? sample_map->contiguous() : Tensor{};
            auto large_faces = Tensor::empty({face_count}, core::Device::GPU, core::DataType::Int32);
            auto counters = Tensor::zeros({size_t{2}}, core::Device::GPU, core::DataType::Int32);

            const StorageRef vertex_ref = ref(input_vertices), index_ref = ref(input_indices),
                             camera_ref = ref(camera_block), large_ref = ref(large_faces),
                             counter_ref = ref(counters), mask_ref = ref(mask);
            const StorageRef sample_ref = sample_map ? ref(input_samples) : StorageRef{};
            const MeshPush push{vk::address(vertex_ref), vk::address(index_ref),
                                sample_map ? vk::address(sample_ref) : 0, vk::address(large_ref),
                                vk::address(counter_ref), vk::address(mask_ref), vk::address(camera_ref),
                                static_cast<int32_t>(input_vertices.shape()[0]), static_cast<int32_t>(face_count),
                                z_near, 0};
            std::vector<StorageRef> reads{vertex_ref, index_ref, camera_ref};
            if (sample_map)
                reads.push_back(sample_ref);
            const auto context = acquire_vulkan_context();
            const uint32_t prepare_groups =
                std::min(kMeshMaskMaxPrepareGroups,
                         (face_count + kMeshMaskThreads - 1) / kMeshMaskThreads);
            launch(context, push, 0, reads, {large_ref, counter_ref, mask_ref}, prepare_groups, "mesh_mask");
            reads.push_back(large_ref);
            launch(context, push, 1, reads, {counter_ref, mask_ref},
                   std::min(kMeshMaskMaxLargeGroups, face_count), "mesh_mask");
            return mask;
        }

        core::Tensor point_coverage(In means, const MeshMaskCamera& camera, int radius,
                                    const core::UndistortParams* distortion) {
            auto mask = Tensor::zeros({static_cast<size_t>(camera.height), static_cast<size_t>(camera.width)}, core::Device::GPU, core::DataType::UInt8);
            if (means.shape()[0] == 0)
                return mask;
            const auto packed = pack_mesh_mask_camera(camera, nullptr, distortion);
            const auto camera_block = Tensor::from_blob(const_cast<MeshMaskCameraBlock*>(&packed), {sizeof(packed)}, core::Device::CPU, core::DataType::UInt8).clone().to(core::Device::GPU);
            const auto points = means.contiguous();
            const auto points_ref = ref(points), camera_ref = ref(camera_block), mask_ref = ref(mask);
            const MeshPush push{.vertices = vk::address(points_ref), .mask = vk::address(mask_ref), .camera = vk::address(camera_ref), .vertex_count = static_cast<int32_t>(points.shape()[0]), .padding = radius};
            launch(acquire_vulkan_context(), push, 2, {points_ref, camera_ref}, {mask_ref},
                   std::min(kMeshMaskMaxPrepareGroups, (static_cast<uint32_t>(points.shape()[0]) + 255u) / 256u), "mesh_mask");
            return mask;
        }

        void zero_unweighted(Out values, In mask, MaskPhotoMode mode) {
            const uint32_t count = pixel_count(mask);
            if (count == 0)
                return;
            const Tensor mask_c = mask.contiguous();
            Tensor no_alpha, no_roi, no_partials;
            const Push push = make_push(no_alpha, mask_c, no_roi, values, no_partials, count, static_cast<uint32_t>(mode));
            const auto context = acquire_vulkan_context();
            launch(context, push, 5, {ref(mask_c)}, {ref(values)}, vk::dispatch_groups(*context, count));
        }

        void erode_ignore_halo(In weight, In mask, Out temp, Out out, const int radius, const MaskPhotoMode mode) {
            const uint32_t count = pixel_count(mask);
            if (count == 0 || radius <= 0)
                return;
            const Tensor mask_c = mask.contiguous();
            const Tensor weight_c = weight.contiguous();
            const Tensor no_roi;
            Push push = make_push(weight_c, mask_c, no_roi, out, temp, count, static_cast<uint32_t>(mode));
            push.height = static_cast<uint32_t>(mask.shape()[0]);
            push.width = static_cast<uint32_t>(mask.shape()[1]);
            push.radius = static_cast<uint32_t>(radius);
            const auto context = acquire_vulkan_context();
            const uint32_t groups = vk::dispatch_groups(*context, count);
            launch(context, push, 9, {ref(mask_c)}, {ref(temp)}, groups);
            launch(context, push, 10, {ref(temp), ref(weight_c)}, {ref(out)}, groups);
        }

        void censored_clipping_weight(In base_weight, In image, Out weight) {
            const size_t pixels = image.shape()[1] * image.shape()[2];
            if (pixels == 0)
                return;
            LFS_ASSERT_MSG(pixels <= UINT32_MAX, "Vulkan censored clipping exceeds 32-bit indexing");
            const auto count = static_cast<uint32_t>(pixels);
            const Tensor image_c = image.contiguous();
            const bool has_base = base_weight.is_valid() && base_weight.numel() > 0;
            const Tensor base_c = has_base ? base_weight.contiguous() : Tensor{};
            if (has_base)
                validate_mask(base_c);
            const StorageRef img_ref = ref(image_c), out_ref = ref(weight);
            const StorageRef base_ref = has_base ? ref(base_c) : StorageRef{};
            Push push{};
            push.mask = has_base ? vk::address(base_ref) : 0;
            push.output = vk::address(out_ref);
            push.extra = vk::address(img_ref);
            push.count = count;
            push.mask_bytes = (has_base && byte_mask(base_c)) ? 1u : 0u;
            push.flags = (image_c.dtype() == core::DataType::UInt8 ? 1u : 0u) | (has_base ? 8u : 0u);
            std::vector<StorageRef> reads{img_ref};
            if (has_base)
                reads.push_back(base_ref);
            const auto context = acquire_vulkan_context();
            launch(context, push, 6, reads, {out_ref}, vk::dispatch_groups(*context, count));
        }

        void censored_clipping_hinge(In corrected, In image, In base_weight, Out grad_corrected,
                                     Out reduction_temp, Out loss, float weight) {
            const size_t pixels = corrected.shape()[1] * corrected.shape()[2];
            if (pixels == 0 || weight <= 0.0f) {
                loss.zero_();
                return;
            }
            LFS_ASSERT_MSG(pixels <= UINT32_MAX / 3u, "Vulkan censored clipping hinge exceeds 32-bit indexing");
            const auto count = static_cast<uint32_t>(pixels);
            const uint32_t groups = reduce_groups(count);
            const Tensor corrected_c = corrected.contiguous();
            const Tensor image_c = image.contiguous();
            const bool has_base = base_weight.is_valid() && base_weight.numel() > 0;
            const Tensor base_c = has_base ? base_weight.contiguous() : Tensor{};
            if (has_base)
                validate_mask(base_c);
            const StorageRef corr_ref = ref(corrected_c), img_ref = ref(image_c),
                             grad_ref = ref(grad_corrected), scratch_ref = ref(reduction_temp),
                             loss_ref = ref(loss);
            const StorageRef base_ref = has_base ? ref(base_c) : StorageRef{};
            Push push{};
            push.alpha = vk::address(corr_ref);
            push.mask = has_base ? vk::address(base_ref) : 0;
            push.output = vk::address(grad_ref);
            push.partials = vk::address(scratch_ref);
            push.extra = vk::address(img_ref);
            push.count = count;
            push.mask_bytes = (has_base && byte_mask(base_c)) ? 1u : 0u;
            push.grad_scale = weight / static_cast<float>(3u * count);
            push.flags = (image_c.dtype() == core::DataType::UInt8 ? 1u : 0u) |
                         (corrected_c.dtype() == core::DataType::Float16 ? 2u : 0u) |
                         (has_base ? 8u : 0u);
            std::vector<StorageRef> reads{corr_ref, img_ref};
            if (has_base)
                reads.push_back(base_ref);
            const auto context = acquire_vulkan_context();
            launch(context, push, 7, reads, {grad_ref, scratch_ref}, groups);

            Push reduce{};
            reduce.output = vk::address(loss_ref);
            reduce.partials = vk::address(scratch_ref);
            reduce.count = 3u * count;
            reduce.mode = groups;
            reduce.power = weight;
            launch(context, reduce, 3, {scratch_ref}, {loss_ref}, 1);
        }

        void solid_color_transmittance_penalty(In image, In alpha, In support, Out grad_alpha,
                                               const std::array<float, 3> background, float weight, bool accumulate) {
            const size_t pixels = alpha.numel();
            if (pixels == 0 || !(weight > 0.0f) || !std::isfinite(weight))
                return;
            LFS_ASSERT_MSG(pixels <= UINT32_MAX, "Vulkan solid transmittance penalty exceeds 32-bit indexing");
            const auto count = static_cast<uint32_t>(pixels);
            const Tensor image_c = image.contiguous();
            const Tensor alpha_c = alpha.contiguous();
            const bool has_support = support.is_valid() && support.numel() > 0;
            const Tensor support_c = has_support ? support.contiguous() : Tensor{};
            const StorageRef img_ref = ref(image_c), alpha_ref = ref(alpha_c), grad_ref = ref(grad_alpha);
            const StorageRef sup_ref = has_support ? ref(support_c) : StorageRef{};
            Push push{};
            push.alpha = vk::address(alpha_ref);
            push.roi = has_support ? vk::address(sup_ref) : 0;
            push.output = vk::address(grad_ref);
            push.extra = vk::address(img_ref);
            push.count = count;
            push.has_roi = has_support ? 1u : 0u;
            push.power = weight;
            push.bg_r = background[0];
            push.bg_g = background[1];
            push.bg_b = background[2];
            push.flags = (image_c.dtype() == core::DataType::UInt8 ? 1u : 0u) | (accumulate ? 4u : 0u);
            std::vector<StorageRef> reads{img_ref, alpha_ref};
            if (has_support)
                reads.push_back(sup_ref);
            const auto context = acquire_vulkan_context();
            launch(context, push, 8, reads, {grad_ref}, vk::dispatch_groups(*context, count));
        }

        const MaskOps kVulkanMaskOps{
            .point_coverage = point_coverage,
            .photometric_weight = photometric_weight,
            .opacity_penalty = opacity_penalty,
            .alpha_consistency = alpha_consistency,
            .mesh_coverage = mesh_coverage,
            .zero_unweighted = zero_unweighted,
            .erode_ignore_halo = erode_ignore_halo,
            .censored_clipping_weight = censored_clipping_weight,
            .censored_clipping_hinge = censored_clipping_hinge,
            .solid_color_transmittance_penalty = solid_color_transmittance_penalty,
        };
    } // namespace

    const gpu_ops::MaskOps& vulkan_masks_ops() { return kVulkanMaskOps; }
} // namespace lfs::training
