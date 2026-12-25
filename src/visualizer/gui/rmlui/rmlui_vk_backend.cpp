/* Adapted from RmlUi 6.2 Backends/RmlUi_Renderer_VK.cpp.
 *
 * SPDX-License-Identifier: MIT */

#include "gui/rmlui/rmlui_vk_backend.hpp"
#include "core/distortion_model.hpp"
#include "core/error.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/stb_file.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "gui/rmlui/vulkan/rmlui_shaders_spv.hpp"
#include "internal/resource_paths.hpp"
#include "io/project_container.hpp"
#include "python/python_runtime.hpp"
#include <RmlUi/Core/Core.h>
#include <RmlUi/Core/FileInterface.h>
#include <RmlUi/Core/Log.h>
#include <RmlUi/Core/Math.h>
#include <RmlUi/Core/Profiling.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <stb_image.h>
#include <string.h>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>

// AlignUp(314, 256) = 512
template <typename T>
static T AlignUp(T val, T alignment) {
    return (val + alignment - (T)1) & ~(alignment - (T)1);
}

static bool SupportsHostImageCopyDestinationLayout(VkPhysicalDevice physical_device,
                                                   VkImageLayout layout) {
    VkFormatProperties3 format_properties3{};
    format_properties3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
    VkFormatProperties2 format_properties2{};
    format_properties2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
    format_properties2.pNext = &format_properties3;
    vkGetPhysicalDeviceFormatProperties2(physical_device, VK_FORMAT_R8G8B8A8_UNORM, &format_properties2);
    if ((format_properties3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT) == 0)
        return false;

    VkPhysicalDeviceHostImageCopyPropertiesEXT host_copy_properties{};
    host_copy_properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES_EXT;

    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &host_copy_properties;
    vkGetPhysicalDeviceProperties2(physical_device, &properties);

    std::vector<VkImageLayout> destination_layouts(host_copy_properties.copyDstLayoutCount);
    host_copy_properties.pCopyDstLayouts = destination_layouts.data();
    vkGetPhysicalDeviceProperties2(physical_device, &properties);
    destination_layouts.resize(host_copy_properties.copyDstLayoutCount);

    return std::find(destination_layouts.begin(), destination_layouts.end(), layout) !=
           destination_layouts.end();
}

#ifdef RMLUI_VK_DEBUG
static Rml::String FormatByteSize(VkDeviceSize size) noexcept {
    constexpr VkDeviceSize K = VkDeviceSize(1024);
    if (size < K)
        return Rml::CreateString("%zu B", size);
    else if (size < K * K)
        return Rml::CreateString("%g KB", double(size) / double(K));
    return Rml::CreateString("%g MB", double(size) / double(K * K));
}

static void InsertDebugUtilsLabel(VkDevice device, VkCommandBuffer command_buffer, const VkDebugUtilsLabelEXT& label) noexcept {
    auto* const fn = reinterpret_cast<PFN_vkCmdInsertDebugUtilsLabelEXT>(
        vkGetDeviceProcAddr(device, "vkCmdInsertDebugUtilsLabelEXT"));
    if (fn)
        fn(command_buffer, &label);
}

#endif

namespace {

    struct PreviewTextureRequest {
        std::filesystem::path path;
        std::string memory_key;
        int camera_uid = -1;
        int view_index = -1;
        bool undistort = false;
        int max_size = 0;
        int width = 0;
        int height = 0;
        bool embedded_project_preview = false;
        bool mask_overlay = false;
    };

    bool IsPreviewTextureSource(std::string_view source) {
        return source.rfind("preview://", 0) == 0;
    }

    void PremultiplyImagePixels(unsigned char* pixels, const std::size_t count, const bool grayscale_coverage) {
        for (std::size_t i = 0; i < count; ++i) {
            auto* pixel = pixels + i * 4;
            if (grayscale_coverage) {
                pixel[1] = pixel[2] = pixel[3] = pixel[0];
            } else {
                const unsigned int alpha = pixel[3];
                for (int c = 0; c < 3; ++c)
                    pixel[c] = static_cast<unsigned char>((pixel[c] * alpha + 127) / 255);
            }
        }
    }

    bool IsLfsVkTextureSource(std::string_view source) {
        return source.rfind("lfs-vk://", 0) == 0;
    }

    struct LfsVkTextureRequest {
        VkImageView image_view = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
        int width = 0;
        int height = 0;
    };

    std::optional<std::uintptr_t> ParseHexHandle(std::string_view value) {
        if (value.empty())
            return std::nullopt;
        std::uintptr_t parsed = 0;
        const auto* first = value.data();
        const auto* last = value.data() + value.size();
        const auto [ptr, ec] = std::from_chars(first, last, parsed, 16);
        if (ec != std::errc() || ptr != last)
            return std::nullopt;
        return parsed;
    }

    int ParseIntParam(std::string_view value) {
        int parsed = 0;
        const auto* first = value.data();
        const auto* last = value.data() + value.size();
        const auto [ptr, ec] = std::from_chars(first, last, parsed);
        if (ec != std::errc() || ptr != last)
            return 0;
        return std::max(parsed, 0);
    }

    std::optional<LfsVkTextureRequest> ParseLfsVkTextureRequest(std::string_view source) {
        if (!IsLfsVkTextureSource(source))
            return std::nullopt;
        source.remove_prefix(std::string_view("lfs-vk://").size());
        if (!source.empty() && source.front() == '?')
            source.remove_prefix(1);

        LfsVkTextureRequest request;
        while (!source.empty()) {
            const size_t sep = source.find('&');
            const std::string_view part = sep == std::string_view::npos ? source : source.substr(0, sep);
            if (const size_t eq = part.find('='); eq != std::string_view::npos) {
                const std::string_view key = part.substr(0, eq);
                const std::string_view value = part.substr(eq + 1);
                if (key == "v") {
                    if (const auto h = ParseHexHandle(value))
                        request.image_view = reinterpret_cast<VkImageView>(*h);
                } else if (key == "s") {
                    if (const auto h = ParseHexHandle(value))
                        request.sampler = reinterpret_cast<VkSampler>(*h);
                } else if (key == "w") {
                    request.width = ParseIntParam(value);
                } else if (key == "h") {
                    request.height = ParseIntParam(value);
                }
            }
            if (sep == std::string_view::npos)
                break;
            source.remove_prefix(sep + 1);
        }
        if (request.image_view == VK_NULL_HANDLE || request.sampler == VK_NULL_HANDLE ||
            request.width <= 0 || request.height <= 0)
            return std::nullopt;
        return request;
    }

    int HexValue(char c) {
        if (c >= '0' && c <= '9')
            return c - '0';
        if (c >= 'a' && c <= 'f')
            return 10 + c - 'a';
        if (c >= 'A' && c <= 'F')
            return 10 + c - 'A';
        return -1;
    }

    std::string PercentDecode(std::string_view value) {
        std::string decoded;
        decoded.reserve(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            if (value[i] == '%' && i + 2 < value.size()) {
                const int hi = HexValue(value[i + 1]);
                const int lo = HexValue(value[i + 2]);
                if (hi >= 0 && lo >= 0) {
                    decoded.push_back(static_cast<char>((hi << 4) | lo));
                    i += 2;
                    continue;
                }
            }
            decoded.push_back(value[i] == '+' ? ' ' : value[i]);
        }
        return decoded;
    }

    std::optional<PreviewTextureRequest> ParsePreviewTextureRequest(std::string_view source) {
        if (!IsPreviewTextureSource(source))
            return std::nullopt;

        source.remove_prefix(std::string_view("preview://").size());
        PreviewTextureRequest request;
        int thumb_size = 0;
        int preview_size = 0;
        int dataset_size = 0;

        while (!source.empty()) {
            const size_t sep = source.find('&');
            const std::string_view part = sep == std::string_view::npos ? source : source.substr(0, sep);
            if (const size_t eq = part.find('='); eq != std::string_view::npos) {
                const std::string_view key = part.substr(0, eq);
                const std::string_view value = part.substr(eq + 1);
                if (key == "path") {
                    request.path = lfs::core::utf8_to_path(PercentDecode(value));
                } else if (key == "memory") {
                    request.memory_key = PercentDecode(value);
                } else if (key == "cam") {
                    request.camera_uid = ParseIntParam(value);
                } else if (key == "face") {
                    request.view_index = ParseIntParam(value);
                } else if (key == "ud") {
                    request.undistort = ParseIntParam(value) != 0;
                } else if (key == "kind") {
                    request.embedded_project_preview = value == "licht";
                } else if (key == "mode") {
                    request.mask_overlay = value == "mask";
                } else if (key == "thumb") {
                    thumb_size = ParseIntParam(value);
                } else if (key == "pmw") {
                    preview_size = ParseIntParam(value);
                } else if (key == "mw") {
                    dataset_size = ParseIntParam(value);
                } else if (key == "w") {
                    request.width = ParseIntParam(value);
                } else if (key == "h") {
                    request.height = ParseIntParam(value);
                }
            }

            if (sep == std::string_view::npos)
                break;
            source.remove_prefix(sep + 1);
        }

        if (request.path.empty() == request.memory_key.empty())
            return std::nullopt;

        request.max_size = thumb_size > 0 ? thumb_size : (preview_size > 0 ? preview_size : dataset_size);
        if (!request.memory_key.empty() && (!request.mask_overlay || request.embedded_project_preview || request.max_size <= 0))
            return std::nullopt;
        return request;
    }

    void RecordRmlUiVram(std::string_view scope, std::string_view label, VkDeviceSize bytes) {
        lfs::diagnostics::VramProfiler::instance().recordCurrentBytes(
            scope,
            label,
            static_cast<std::size_t>(bytes));
    }

    std::string TextureVramLabel(std::string_view prefix,
                                 std::string_view name,
                                 int width,
                                 int height,
                                 const void* ptr) {
        if (name.empty()) {
            name = "unnamed";
        }
        return std::format("{}:{}:{}x{}@0x{:x}",
                           prefix,
                           name,
                           width,
                           height,
                           reinterpret_cast<std::uintptr_t>(ptr));
    }

} // namespace

RenderInterface_VK::RenderInterface_VK() : m_is_apply_to_regular_geometry_stencil{false},
                                           m_is_clip_mask_enabled{false},
                                           m_is_use_scissor_specified{false},
                                           m_is_use_stencil_pipeline{false},
                                           m_width{},
                                           m_height{},
                                           m_queue_index_graphics{},
                                           m_p_instance{},
                                           m_p_device{},
                                           m_p_physical_device{},
                                           m_p_pipeline_cache{},
                                           m_p_allocator{},
                                           m_p_current_command_buffer{},
                                           m_p_descriptor_set_layout_vertex_transform{},
                                           m_p_descriptor_set_layout_texture{},
                                           m_p_pipeline_layout{},
                                           m_p_pipeline_with_textures{},
                                           m_p_pipeline_without_textures{},
                                           m_p_pipeline_stencil_for_region_where_geometry_will_be_drawn{},
                                           m_p_pipeline_stencil_for_regular_geometry_that_applied_to_region_with_textures{},
                                           m_p_pipeline_stencil_for_regular_geometry_that_applied_to_region_without_textures{},
                                           m_p_descriptor_set{},
                                           m_p_sampler_linear{},
                                           m_p_sampler_nearest{},
                                           m_scissor{},
                                           m_scissor_requested{},
                                           m_scissor_original{},
                                           m_viewport{},
                                           m_p_queue_graphics{},
                                           m_swapchain_format{},
                                           m_depth_stencil_format{},
                                           m_pending_for_deletion_textures_by_frames{},
                                           m_live_textures{},
                                           m_render_layers{},
                                           m_external_swapchain_image{},
                                           m_external_swapchain_image_view{},
                                           m_external_depth_stencil_image_view{},
                                           m_external_swapchain_layout{VK_IMAGE_LAYOUT_UNDEFINED},
                                           m_active_render_target{active_render_target_t::None},
                                           m_active_layer{},
                                           m_render_layer_stack_size{} {
    m_context_transform = Rml::Matrix4f::Identity();
    m_rml_transform = Rml::Matrix4f::Identity();
}

RenderInterface_VK::~RenderInterface_VK() {
    StopPreviewWorkerPool();
}

std::string RenderInterface_VK::MakeExternalTextureSource(VkImageView image_view, VkSampler sampler,
                                                          int width, int height) {
    if (image_view == VK_NULL_HANDLE || sampler == VK_NULL_HANDLE || width <= 0 || height <= 0)
        return {};
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "lfs-vk://?v=%llx&s=%llx&w=%d&h=%d",
                  static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(image_view)),
                  static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(sampler)),
                  width, height);
    return std::string(buf);
}

void RenderInterface_VK::SetTextureDebugName(const Rml::TextureHandle texture_handle,
                                             const std::string_view debug_name) const {
    const auto* texture = reinterpret_cast<const texture_data_t*>(texture_handle);
    if (!texture || debug_name.empty())
        return;

    const std::string image_name = std::format("rmlui.cache[{}].image", debug_name);
    (void)m_debug_name_writer.set(VK_OBJECT_TYPE_IMAGE,
                                  (uint64_t)texture->m_p_vk_image,
                                  image_name.c_str());
    const std::string view_name = std::format("rmlui.cache[{}].view", debug_name);
    (void)m_debug_name_writer.set(VK_OBJECT_TYPE_IMAGE_VIEW,
                                  (uint64_t)texture->m_p_vk_image_view,
                                  view_name.c_str());
}

RenderInterface_VK::VmaStatistics RenderInterface_VK::QueryVmaStatistics() const {
    VmaStatistics result{};
    if (m_p_allocator == VK_NULL_HANDLE || m_p_physical_device == VK_NULL_HANDLE)
        return result;

    VkPhysicalDeviceMemoryProperties memory_properties{};
    vkGetPhysicalDeviceMemoryProperties(m_p_physical_device, &memory_properties);

    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(m_p_allocator, budgets.data());
    for (std::uint32_t i = 0; i < memory_properties.memoryHeapCount; ++i) {
        if ((memory_properties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0)
            continue;
        result.block_bytes += budgets[i].statistics.blockBytes;
        result.allocation_bytes += budgets[i].statistics.allocationBytes;
    }
    return result;
}

Rml::CompiledGeometryHandle RenderInterface_VK::CompileGeometry(Rml::Span<const Rml::Vertex> vertices, Rml::Span<const int> indices) {
    RMLUI_ZoneScopedN("Vulkan - CompileGeometry");

    VkDescriptorSet p_current_descriptor_set = nullptr;
    p_current_descriptor_set = m_p_descriptor_set;

    RMLUI_VK_ASSERTMSG(p_current_descriptor_set,
                       "you can't have here an invalid pointer of VkDescriptorSet. Two reason might be. 1. - you didn't allocate it "
                       "at all or 2. - Somehing is wrong with allocation and somehow it was corrupted by something.");

    auto geometry_handle = std::make_unique<geometry_handle_t>();
    auto* p_geometry_handle = geometry_handle.get();

    uint32_t* pCopyDataToBuffer = nullptr;
    const void* pData = reinterpret_cast<const void*>(vertices.data());

    bool status = m_memory_pool.Alloc_VertexBuffer((uint32_t)vertices.size(), sizeof(Rml::Vertex), reinterpret_cast<void**>(&pCopyDataToBuffer),
                                                   &p_geometry_handle->m_p_vertex, &p_geometry_handle->m_p_vertex_allocation);
    if (!status) {
        Rml::Log::Message(Rml::Log::LT_ERROR, "RmlUi vertex buffer allocation failed");
        return {};
    }

    memcpy(pCopyDataToBuffer, pData, sizeof(Rml::Vertex) * vertices.size());

    status = m_memory_pool.Alloc_IndexBuffer((uint32_t)indices.size(), sizeof(int), reinterpret_cast<void**>(&pCopyDataToBuffer),
                                             &p_geometry_handle->m_p_index, &p_geometry_handle->m_p_index_allocation);
    if (!status) {
        m_memory_pool.Free_Allocation(p_geometry_handle->m_p_vertex_allocation);
        Rml::Log::Message(Rml::Log::LT_ERROR, "RmlUi index buffer allocation failed");
        return {};
    }

    memcpy(pCopyDataToBuffer, indices.data(), sizeof(int) * indices.size());

    p_geometry_handle->m_num_indices = (int)indices.size();

    return Rml::CompiledGeometryHandle(geometry_handle.release());
}

void RenderInterface_VK::RenderGeometry(Rml::CompiledGeometryHandle geometry, Rml::Vector2f translation, Rml::TextureHandle texture) {
    RMLUI_ZoneScopedN("Vulkan - RenderCompiledGeometry");

    if (m_p_current_command_buffer == nullptr)
        return;

    RMLUI_VK_ASSERTMSG(m_p_current_command_buffer, "must be valid otherwise you can't render now!!! (can't be)");

    texture_data_t* p_texture = reinterpret_cast<texture_data_t*>(texture);
    if (p_texture && p_texture->m_is_async_preview)
        m_current_context_used_preview_texture = true;

    VkDescriptorImageInfo info_descriptor_image = {};
    if (p_texture && p_texture->m_p_vk_descriptor_set == nullptr) {
        VkDescriptorSet p_texture_set = nullptr;
        m_manager_descriptors.Alloc_Descriptor(m_p_device, &m_p_descriptor_set_layout_texture, &p_texture_set);

        info_descriptor_image.imageView = p_texture->m_p_vk_image_view;
        info_descriptor_image.sampler = p_texture->m_p_vk_sampler;
        info_descriptor_image.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkWriteDescriptorSet info_write = {};

        info_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        info_write.dstSet = p_texture_set;
        info_write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        info_write.dstBinding = 2;
        info_write.pImageInfo = &info_descriptor_image;
        info_write.descriptorCount = 1;

        vkUpdateDescriptorSets(m_p_device, 1, &info_write, 0, nullptr);
        p_texture->m_p_vk_descriptor_set = p_texture_set;
    }

    geometry_handle_t* p_casted_compiled_geometry = reinterpret_cast<geometry_handle_t*>(geometry);

    m_user_data_for_vertex_shader.m_translate = translation;

    VkDescriptorSet p_current_descriptor_set = nullptr;
    p_current_descriptor_set = m_p_descriptor_set;

    RMLUI_VK_ASSERTMSG(p_current_descriptor_set,
                       "you can't have here an invalid pointer of VkDescriptorSet. Two reason might be. 1. - you didn't allocate it "
                       "at all or 2. - Somehing is wrong with allocation and somehow it was corrupted by something.");

    shader_vertex_user_data_t* p_data = nullptr;
    VkDescriptorBufferInfo shader_buffer = {};
    pool_allocation_t shader_allocation = {};
    // Dynamic uniform offsets are consumed when the recorded command buffer executes, so keep
    // per-draw transform data alive until the owning frame slot's fence has completed.
    bool status = m_memory_pool.Alloc_GeneralBuffer(sizeof(m_user_data_for_vertex_shader), reinterpret_cast<void**>(&p_data),
                                                    &shader_buffer, &shader_allocation);
    if (!status) {
        Rml::Log::Message(Rml::Log::LT_ERROR, "RmlUi uniform buffer allocation failed; skipping draw");
        return;
    }
    // Each page keeps its own descriptor: previously recorded draws may still use
    // an older page, so neither its buffer nor descriptor may be replaced.
    auto& shader_pool = *shader_allocation.owner;
    if (!shader_pool.m_shader_descriptor_set) {
        if (!m_manager_descriptors.Alloc_Descriptor(m_p_device, &m_p_descriptor_set_layout_vertex_transform,
                                                    &shader_pool.m_shader_descriptor_set)) {
            m_memory_pool.Free_Allocation(shader_allocation);
            Rml::Log::Message(Rml::Log::LT_ERROR, "RmlUi uniform descriptor allocation failed; skipping draw");
            return;
        }
        shader_pool.SetDescriptorSet(1, sizeof(shader_vertex_user_data_t), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                                     shader_pool.m_shader_descriptor_set);
        m_overflow_shader_descriptor_sets.push_back(shader_pool.m_shader_descriptor_set);
    }
    p_current_descriptor_set = shader_pool.m_shader_descriptor_set;
    m_transient_shader_allocations_by_frame[ActiveResourceSlot()].push_back(shader_allocation);

    if (p_data) {
        p_data->m_transform = m_user_data_for_vertex_shader.m_transform;
        p_data->m_translate = m_user_data_for_vertex_shader.m_translate;
    } else {
        RMLUI_VK_ASSERTMSG(p_data, "you can't reach this zone, it means something bad");
    }

    const uint32_t pDescriptorOffsets = static_cast<uint32_t>(shader_buffer.offset);

    VkDescriptorSet p_texture_descriptor_set = nullptr;

    if (p_texture) {
        p_texture_descriptor_set = p_texture->m_p_vk_descriptor_set;
    }

    VkDescriptorSet p_sets[] = {p_current_descriptor_set, p_texture_descriptor_set};
    int real_size_of_sets = 2;

    if (p_texture == nullptr)
        real_size_of_sets = 1;

    vkCmdBindDescriptorSets(m_p_current_command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_p_pipeline_layout, 0, real_size_of_sets, p_sets, 1,
                            &pDescriptorOffsets);

    if (m_is_use_stencil_pipeline) {
        vkCmdBindPipeline(m_p_current_command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_p_pipeline_stencil_for_region_where_geometry_will_be_drawn);
    } else {
        if (p_texture) {
            if (m_is_apply_to_regular_geometry_stencil) {
                vkCmdBindPipeline(m_p_current_command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  m_p_pipeline_stencil_for_regular_geometry_that_applied_to_region_with_textures);
            } else {
                vkCmdBindPipeline(m_p_current_command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_p_pipeline_with_textures);
            }
        } else {
            if (m_is_apply_to_regular_geometry_stencil) {
                vkCmdBindPipeline(m_p_current_command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  m_p_pipeline_stencil_for_regular_geometry_that_applied_to_region_without_textures);
            } else {
                vkCmdBindPipeline(m_p_current_command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_p_pipeline_without_textures);
            }
        }
    }

    vkCmdBindVertexBuffers(m_p_current_command_buffer, 0, 1, &p_casted_compiled_geometry->m_p_vertex.buffer,
                           &p_casted_compiled_geometry->m_p_vertex.offset);

    vkCmdBindIndexBuffer(m_p_current_command_buffer, p_casted_compiled_geometry->m_p_index.buffer, p_casted_compiled_geometry->m_p_index.offset,
                         VK_INDEX_TYPE_UINT32);

    vkCmdDrawIndexed(m_p_current_command_buffer, p_casted_compiled_geometry->m_num_indices, 1, 0, 0, 0);
}

void RenderInterface_VK::ReleaseGeometry(Rml::CompiledGeometryHandle geometry) {
    RMLUI_ZoneScopedN("Vulkan - ReleaseCompiledGeometry");

    geometry_handle_t* p_casted_geometry = reinterpret_cast<geometry_handle_t*>(geometry);

    m_pending_for_deletion_geometries_by_frame[ActiveResourceSlot()].push_back(p_casted_geometry);
}

void RenderInterface_VK::EnableScissorRegion(bool enable) {
    if (m_p_current_command_buffer == nullptr)
        return;

    m_is_use_scissor_specified = enable;

    if (m_is_use_scissor_specified == false) {
        m_scissor = ClampToCacheCaptureArea(ContextClipScissor());
        vkCmdSetScissor(m_p_current_command_buffer, 0, 1, &m_scissor);
    }
}

void RenderInterface_VK::ComputeScissorForRegion(const Rml::Rectanglei region) {
    const float left_f = static_cast<float>(region.Left()) + m_context_offset.x;
    const float top_f = static_cast<float>(region.Top()) + m_context_offset.y;
    const float right_f = left_f + static_cast<float>(region.Width());
    const float bottom_f = top_f + static_cast<float>(region.Height());
    const int requested_left = static_cast<int>(std::floor(left_f));
    const int requested_top = static_cast<int>(std::floor(top_f));
    const int requested_right = static_cast<int>(std::ceil(right_f));
    const int requested_bottom = static_cast<int>(std::ceil(bottom_f));
    m_scissor_requested.offset = {requested_left, requested_top};
    m_scissor_requested.extent = {
        static_cast<uint32_t>(std::max(0, requested_right - requested_left)),
        static_cast<uint32_t>(std::max(0, requested_bottom - requested_top)),
    };

    // Enclose the translated rect; fractional panel offsets otherwise clip text edges.
    const int left = Rml::Math::Clamp(requested_left, 0, m_width);
    const int top = Rml::Math::Clamp(requested_top, 0, m_height);
    const int right = Rml::Math::Clamp(requested_right, 0, m_width);
    const int bottom = Rml::Math::Clamp(requested_bottom, 0, m_height);
    m_scissor.offset.x = left;
    m_scissor.offset.y = top;
    m_scissor.extent.width = static_cast<uint32_t>(std::max(0, right - left));
    m_scissor.extent.height = static_cast<uint32_t>(std::max(0, bottom - top));
    m_scissor = ClampToCacheCaptureArea(IntersectContextClip(m_scissor));
}

void RenderInterface_VK::SetScissorRegion(Rml::Rectanglei region) {
    m_scissor_region = region;
    if (m_is_use_scissor_specified) {
        ComputeScissorForRegion(region);

#ifdef RMLUI_VK_DEBUG
        VkDebugUtilsLabelEXT info{};
        info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
        info.color[0] = 1.0f;
        info.color[1] = 0.0f;
        info.color[2] = 0.0f;
        info.color[3] = 1.0f;
        info.pLabelName = "SetScissorRegion (offset)";

        InsertDebugUtilsLabel(m_p_device, m_p_current_command_buffer, info);
#endif

        vkCmdSetScissor(m_p_current_command_buffer, 0, 1, &m_scissor);
    }
}

void RenderInterface_VK::EnableClipMask(bool enable) {
    m_is_clip_mask_enabled = enable;
    m_is_apply_to_regular_geometry_stencil = m_is_clip_mask_enabled;
}

void RenderInterface_VK::RenderToClipMask(Rml::ClipMaskOperation operation, Rml::CompiledGeometryHandle geometry, Rml::Vector2f translation) {
    if (m_p_current_command_buffer == nullptr || !geometry)
        return;

    // The mask is the stencil shape. RmlUi does not reapply an unchanged mask, so this clear
    // uses the context clip. A 20px row scissor would otherwise hide every later row.
    // The effective content scissor (as in ResetDynamicRenderState) is restored for the
    // caller's own draw. m_scissor alone is stale while no scissor region is specified.
    const VkRect2D content_scissor = ClampToCacheCaptureArea(
        IntersectContextClip(m_is_use_scissor_specified ? m_scissor : ContextClipScissor()));
    const VkRect2D mask_scissor = ClampToCacheCaptureArea(ContextClipScissor());
    vkCmdSetScissor(m_p_current_command_buffer, 0, 1, &mask_scissor);

    VkClearDepthStencilValue clear_depth_stencil{};
    clear_depth_stencil.depth = 1.0f;
    clear_depth_stencil.stencil = operation == Rml::ClipMaskOperation::SetInverse ? 1 : 0;

    VkClearAttachment clear_attachment = {};
    clear_attachment.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    clear_attachment.clearValue.depthStencil = clear_depth_stencil;
    clear_attachment.colorAttachment = 1;

    VkClearRect clear_rect = {};
    clear_rect.layerCount = 1;
    clear_rect.rect = ClampToCacheCaptureArea(VkRect2D{
        {0, 0},
        {static_cast<uint32_t>(m_width), static_cast<uint32_t>(m_height)},
    });

    // Match RmlUi's legacy compatibility behavior for intersect until the Vulkan renderer has
    // stencil increment/decrement pipelines for true nested clip-mask intersections.
    vkCmdClearAttachments(m_p_current_command_buffer, 1, &clear_attachment, 1, &clear_rect);

    m_is_use_stencil_pipeline = true;
    if (operation == Rml::ClipMaskOperation::SetInverse)
        vkCmdSetStencilReference(m_p_current_command_buffer, VK_STENCIL_FACE_FRONT_AND_BACK, 0);
    else
        vkCmdSetStencilReference(m_p_current_command_buffer, VK_STENCIL_FACE_FRONT_AND_BACK, 1);

    RenderGeometry(geometry, translation, {});

    vkCmdSetStencilReference(m_p_current_command_buffer, VK_STENCIL_FACE_FRONT_AND_BACK, 1);
    m_is_use_stencil_pipeline = false;
    m_is_clip_mask_enabled = true;
    m_is_apply_to_regular_geometry_stencil = true;
    vkCmdSetScissor(m_p_current_command_buffer, 0, 1, &content_scissor);
}

Rml::LayerHandle RenderInterface_VK::PushLayer() {
    return PushLayerInFrame(true);
}

Rml::LayerHandle RenderInterface_VK::PushContextLayer() {
    return PushLayerInFrame(false);
}

Rml::LayerHandle RenderInterface_VK::PushLayerInFrame(const bool neutral_frame) {
    if (m_p_current_command_buffer == nullptr || m_width <= 0 || m_height <= 0)
        return {};

    const Rml::LayerHandle layer_handle = static_cast<Rml::LayerHandle>(m_render_layer_stack_size + 1);
    EnsureRenderLayer(layer_handle);
    if (render_layer_t* layer = GetRenderLayer(layer_handle))
        layer->saved_frame = CaptureFrameState();

    EndActiveRendering();
    if (neutral_frame)
        EnterLayerFrame();
    BeginLayerRendering(layer_handle, true);

    m_render_layer_stack_size += 1;
    m_active_layer = layer_handle;
    return layer_handle;
}

void RenderInterface_VK::CompositeLayers(Rml::LayerHandle source, Rml::LayerHandle destination, Rml::BlendMode blend_mode,
                                         Rml::Span<const Rml::CompiledFilterHandle> filters) {
    if (m_p_current_command_buffer == nullptr)
        return;

    static bool warned_unsupported_filters = false;
    if (!filters.empty() && !warned_unsupported_filters) {
        Rml::Log::Message(Rml::Log::LT_WARNING, "[Vulkan] RmlUi layer filters are not implemented yet; compositing unfiltered layer.");
        warned_unsupported_filters = true;
    }

    render_layer_t* source_layer = GetRenderLayer(source);
    if (!source_layer) {
        if (CopySwapchainToLayer(destination)) {
            const Rml::LayerHandle top_layer =
                m_render_layer_stack_size > 0 ? static_cast<Rml::LayerHandle>(m_render_layer_stack_size) : Rml::LayerHandle{};
            if (top_layer != 0 && destination != top_layer) {
                EndActiveRendering();
                BeginLayerRendering(top_layer, false);
            }
            return;
        }

        static bool warned_base_layer = false;
        if (!warned_base_layer) {
            Rml::Log::Message(Rml::Log::LT_WARNING, "[Vulkan] Cannot composite from the swapchain base layer yet.");
            warned_base_layer = true;
        }
        return;
    }

    // The source was drawn in the frame it was pushed from. Compose it with that frame's offset,
    // clip and scissor, then restore the current frame for the rest of the rendering.
    const frame_state_t current_frame = CaptureFrameState();
    const frame_state_t source_frame = source_layer->saved_frame;

    EndActiveRendering();
    TransitionImageLayout(source_layer->m_color.m_p_vk_image, source_layer->m_color.m_barrier_generation, VK_IMAGE_ASPECT_COLOR_BIT, source_layer->m_color_layout,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    source_layer->m_color_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    RestoreFrameState(source_frame);
    if (destination == 0)
        BeginSwapchainRendering(VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_LOAD);
    else
        BeginLayerRendering(destination, false);

    RenderFullscreenTexture(source_layer->m_color, blend_mode);
    RestoreFrameState(current_frame);

    const Rml::LayerHandle top_layer = m_render_layer_stack_size > 0 ? static_cast<Rml::LayerHandle>(m_render_layer_stack_size) : Rml::LayerHandle{};
    if (top_layer != 0 && destination != top_layer) {
        EndActiveRendering();
        BeginLayerRendering(top_layer, false);
    }
}

void RenderInterface_VK::PopLayer() {
    if (m_render_layer_stack_size <= 0)
        return;

    EndActiveRendering();
    if (render_layer_t* layer = GetRenderLayer(static_cast<Rml::LayerHandle>(m_render_layer_stack_size)))
        RestoreFrameState(layer->saved_frame);
    m_render_layer_stack_size -= 1;
    m_active_layer = {};

    if (m_render_layer_stack_size > 0) {
        const Rml::LayerHandle layer_handle = static_cast<Rml::LayerHandle>(m_render_layer_stack_size);
        BeginLayerRendering(layer_handle, false);
        m_active_layer = layer_handle;
    } else {
        BeginSwapchainRendering(VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_LOAD);
    }
}

Rml::TextureHandle RenderInterface_VK::SaveLayerAsTexture() {
    if (m_p_current_command_buffer == nullptr || m_render_layer_stack_size <= 0)
        return {};

    const render_layer_t* source_layer = GetRenderLayer(static_cast<Rml::LayerHandle>(m_render_layer_stack_size));
    if (!source_layer || source_layer->width <= 0 || source_layer->height <= 0)
        return {};

    const VkRect2D declared_bounds = m_is_use_scissor_specified
                                         ? m_scissor_requested
                                         : VkRect2D{{0, 0}, {static_cast<uint32_t>(source_layer->width), static_cast<uint32_t>(source_layer->height)}};
    return SaveLayerRegionAsTexture(declared_bounds, {});
}

Rml::TextureHandle RenderInterface_VK::SaveLayerRegionAsTexture(const VkRect2D region,
                                                                const Rml::TextureHandle reuse_texture) {
    if (m_p_current_command_buffer == nullptr || m_render_layer_stack_size <= 0)
        return {};

    render_layer_t* source_layer = GetRenderLayer(static_cast<Rml::LayerHandle>(m_render_layer_stack_size));
    if (!source_layer)
        return {};
    if (source_layer->width <= 0 || source_layer->height <= 0)
        return {};

    VkRect2D declared_bounds = region;
    const int declared_left = Rml::Math::Clamp(declared_bounds.offset.x, 0, source_layer->width);
    const int declared_top = Rml::Math::Clamp(declared_bounds.offset.y, 0, source_layer->height);
    const int declared_right = Rml::Math::Clamp(
        declared_bounds.offset.x + static_cast<int>(declared_bounds.extent.width), 0, source_layer->width);
    const int declared_bottom = Rml::Math::Clamp(
        declared_bounds.offset.y + static_cast<int>(declared_bounds.extent.height), 0, source_layer->height);
    declared_bounds.offset = {declared_left, declared_top};
    declared_bounds.extent = {
        static_cast<uint32_t>(std::max(0, declared_right - declared_left)),
        static_cast<uint32_t>(std::max(0, declared_bottom - declared_top)),
    };
    if (declared_bounds.extent.width == 0 || declared_bounds.extent.height == 0)
        return {};

    EndActiveRendering();

    VkRect2D capture_bounds = IntersectContextClip(declared_bounds);
    capture_bounds = ClampToCacheCaptureArea(capture_bounds);
    const bool capture_covers_declared =
        capture_bounds.offset.x == declared_bounds.offset.x &&
        capture_bounds.offset.y == declared_bounds.offset.y &&
        capture_bounds.extent.width == declared_bounds.extent.width &&
        capture_bounds.extent.height == declared_bounds.extent.height;

    const int declared_w = static_cast<int>(declared_bounds.extent.width);
    const int declared_h = static_cast<int>(declared_bounds.extent.height);
    const VkExtent3D extent{declared_bounds.extent.width, declared_bounds.extent.height, 1};

    texture_data_t* texture = nullptr;
    bool reusing = false;
    if (reuse_texture != 0) {
        auto* candidate = reinterpret_cast<texture_data_t*>(reuse_texture);
        if (candidate && candidate->m_p_vk_image != VK_NULL_HANDLE && candidate->m_p_vk_image_view != VK_NULL_HANDLE &&
            candidate->m_width == declared_w && candidate->m_height == declared_h) {
            texture = candidate;
            reusing = true;
        }
    }

    if (!reusing) {
        texture = new texture_data_t{};
        const VkFormat format = m_swapchain_format.format;

        VkImageCreateInfo image_info{};
        image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        image_info.imageType = VK_IMAGE_TYPE_2D;
        image_info.format = format;
        image_info.extent = extent;
        image_info.mipLevels = 1;
        image_info.arrayLayers = 1;
        image_info.samples = VK_SAMPLE_COUNT_1_BIT;
        image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo allocation_info{};
        allocation_info.usage = VMA_MEMORY_USAGE_GPU_ONLY;

        VmaAllocationInfo allocation_stats{};
        VkResult status = vmaCreateImage(m_p_allocator,
                                         &image_info,
                                         &allocation_info,
                                         &texture->m_p_vk_image,
                                         &texture->m_p_vma_allocation,
                                         &allocation_stats);
        RMLUI_VK_ASSERTMSG(status == VK_SUCCESS, "failed to create saved RmlUi layer texture");
        if (status != VK_SUCCESS) {
            delete texture;
            return {};
        }
        (void)m_debug_name_writer.set(VK_OBJECT_TYPE_IMAGE,
                                      (uint64_t)texture->m_p_vk_image,
                                      "rmlui.saved-layer.image");
        vmaSetAllocationName(m_p_allocator,
                             texture->m_p_vma_allocation,
                             "RmlUi saved layer texture");
        texture->m_barrier_generation = ++m_image_barrier_generation;
        texture->m_width = declared_w;
        texture->m_height = declared_h;
        texture->m_vram_scope = "vulkan.rmlui.saved_layer_texture";
        texture->m_vram_label = TextureVramLabel("saved_layer",
                                                 "clip",
                                                 declared_w,
                                                 declared_h,
                                                 texture);
        texture->m_vram_allocation_size = allocation_stats.size;
        RecordRmlUiVram(texture->m_vram_scope, texture->m_vram_label, texture->m_vram_allocation_size);

        VkImageViewCreateInfo view_info{};
        view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view_info.image = texture->m_p_vk_image;
        view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_info.format = format;
        view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        view_info.subresourceRange.baseMipLevel = 0;
        view_info.subresourceRange.levelCount = 1;
        view_info.subresourceRange.baseArrayLayer = 0;
        view_info.subresourceRange.layerCount = 1;
        status = vkCreateImageView(m_p_device, &view_info, nullptr, &texture->m_p_vk_image_view);
        RMLUI_VK_ASSERTMSG(status == VK_SUCCESS, "failed to create saved RmlUi layer texture view");
        if (status != VK_SUCCESS) {
            if (!texture->m_vram_scope.empty() && !texture->m_vram_label.empty())
                RecordRmlUiVram(texture->m_vram_scope, texture->m_vram_label, 0);
            vmaDestroyImage(m_p_allocator, texture->m_p_vk_image, texture->m_p_vma_allocation);
            delete texture;
            return {};
        }
        (void)m_debug_name_writer.set(VK_OBJECT_TYPE_IMAGE_VIEW,
                                      (uint64_t)texture->m_p_vk_image_view,
                                      "rmlui.saved-layer.view");
        texture->m_p_vk_sampler = m_p_sampler_linear;
    }

    if (capture_bounds.extent.width > 0 && capture_bounds.extent.height > 0) {
        TransitionImageLayout(source_layer->m_color.m_p_vk_image, source_layer->m_color.m_barrier_generation, VK_IMAGE_ASPECT_COLOR_BIT, source_layer->m_color_layout,
                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        source_layer->m_color_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }

    // Fresh images: UNDEFINED → TRANSFER_DST (discard). Reused cache textures were last in
    // SHADER_READ_ONLY after composite sampling; WAR against those fragment reads on this queue.
    const VkImageLayout dst_old_layout =
        reusing ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    TransitionImageLayout(texture->m_p_vk_image, texture->m_barrier_generation, VK_IMAGE_ASPECT_COLOR_BIT, dst_old_layout,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    if (!capture_covers_declared) {
        VkClearColorValue clear_color{};
        VkImageSubresourceRange clear_range{};
        clear_range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        clear_range.levelCount = 1;
        clear_range.layerCount = 1;
        vkCmdClearColorImage(m_p_current_command_buffer, texture->m_p_vk_image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear_color, 1, &clear_range);
    }

    if (capture_bounds.extent.width > 0 && capture_bounds.extent.height > 0) {
        VkImageCopy copy_region{};
        copy_region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy_region.srcSubresource.mipLevel = 0;
        copy_region.srcSubresource.baseArrayLayer = 0;
        copy_region.srcSubresource.layerCount = 1;
        copy_region.srcOffset = {capture_bounds.offset.x, capture_bounds.offset.y, 0};
        copy_region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy_region.dstSubresource.mipLevel = 0;
        copy_region.dstSubresource.baseArrayLayer = 0;
        copy_region.dstSubresource.layerCount = 1;
        copy_region.dstOffset = {capture_bounds.offset.x - declared_bounds.offset.x,
                                 capture_bounds.offset.y - declared_bounds.offset.y, 0};
        copy_region.extent = {capture_bounds.extent.width, capture_bounds.extent.height, 1};

        vkCmdCopyImage(m_p_current_command_buffer, source_layer->m_color.m_p_vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       texture->m_p_vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);
    }

    TransitionImageLayout(texture->m_p_vk_image, texture->m_barrier_generation, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    BeginLayerRendering(static_cast<Rml::LayerHandle>(m_render_layer_stack_size), false);

    if (!reusing)
        RegisterLiveTexture(texture);
    return reinterpret_cast<Rml::TextureHandle>(texture);
}

// Set to byte packing, or the compiler will expand our struct, which means it won't read correctly from file
#pragma pack(1)
struct TGAHeader {
    char idLength;
    char colourMapType;
    char dataType;
    short int colourMapOrigin;
    short int colourMapLength;
    char colourMapDepth;
    short int xOrigin;
    short int yOrigin;
    short int width;
    short int height;
    char bitsPerPixel;
    char imageDescriptor;
};
// Restore packing
#pragma pack()

Rml::TextureHandle RenderInterface_VK::LoadTexture(Rml::Vector2i& texture_dimensions, const Rml::String& source) {
    if (IsPreviewTextureSource(source))
        return LoadAsyncPreviewTexture(texture_dimensions, source);

    if (auto vk_request = ParseLfsVkTextureRequest(source)) {
        auto* texture = new texture_data_t{};
        texture->m_p_vk_image = VK_NULL_HANDLE;
        texture->m_p_vk_image_view = vk_request->image_view;
        texture->m_p_vk_sampler = vk_request->sampler;
        texture->m_p_vk_descriptor_set = VK_NULL_HANDLE;
        texture->m_p_vma_allocation = VK_NULL_HANDLE;
        texture_dimensions.x = vk_request->width;
        texture_dimensions.y = vk_request->height;
        RegisterLiveTexture(texture);
        return reinterpret_cast<Rml::TextureHandle>(texture);
    }

    auto load_with_stbi = [&](const std::string& path) -> Rml::TextureHandle {
        int width = 0;
        int height = 0;
        int channels = 0;
        unsigned char* data = lfs::core::stb_file::stb_load(lfs::core::utf8_to_path(path), &width, &height, &channels, 4);
        if (!data)
            return 0;

        texture_dimensions.x = width;
        texture_dimensions.y = height;

        // Probe the file's native channel count. Single-channel images are masks:
        // stbi expands them to (gray, gray, gray, 255) which renders as fully-opaque
        // gray over the underlying image — useless as an overlay. The mask branch
        // below instead drives the alpha from the gray value so an image-color CSS
        // tint paints only the foreground.
        int probe_w = 0, probe_h = 0, probe_channels = 0;
        const bool is_single_channel =
            lfs::core::stb_file::stb_info(lfs::core::utf8_to_path(path), &probe_w, &probe_h, &probe_channels) &&
            probe_channels == 1;

        PremultiplyImagePixels(data, static_cast<std::size_t>(width) * height, is_single_channel);

        const size_t image_size = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
        const Rml::TextureHandle handle = CreateTexture({data, image_size}, texture_dimensions, path);
        stbi_image_free(data);
        return handle;
    };

    if (const Rml::TextureHandle handle = load_with_stbi(source); handle)
        return handle;

    auto load_asset_fallback = [&](std::string asset_name) -> Rml::TextureHandle {
        while (asset_name.rfind("../", 0) == 0)
            asset_name.erase(0, 3);
        while (asset_name.rfind("./", 0) == 0)
            asset_name.erase(0, 2);
        if (asset_name.empty())
            return 0;

        try {
            const auto path = lfs::vis::getAssetPath(asset_name);
            if (lfs::core::native_fs::exists(path))
                return load_with_stbi(lfs::core::path_to_utf8(path));
        } catch (...) {
        }
        return 0;
    };

    if (const Rml::TextureHandle handle = load_asset_fallback(source); handle)
        return handle;

    const std::string_view source_view(source);
    constexpr std::string_view rmlui_icon_segment = "rmlui/icon/";
    if (const auto pos = source_view.find(rmlui_icon_segment); pos != std::string_view::npos) {
        if (const Rml::TextureHandle handle =
                load_asset_fallback("icon/" + std::string(source_view.substr(pos + rmlui_icon_segment.size())));
            handle)
            return handle;
    }
    constexpr std::string_view icon_segment = "/icon/";
    if (const auto pos = source_view.find(icon_segment); pos != std::string_view::npos) {
        if (const Rml::TextureHandle handle =
                load_asset_fallback("icon/" + std::string(source_view.substr(pos + icon_segment.size())));
            handle)
            return handle;
    }

#ifndef _WIN32
    if (!source.empty() && source[0] != '/' && source.find("://") == Rml::String::npos) {
        const std::string absolute_source = "/" + source;
        if (lfs::core::native_fs::exists(absolute_source)) {
            if (const Rml::TextureHandle handle = load_with_stbi(absolute_source); handle)
                return handle;
        }
    }
#endif

    Rml::FileInterface* file_interface = Rml::GetFileInterface();
    Rml::FileHandle file_handle = file_interface->Open(source);
    if (!file_handle) {
        return false;
    }

    file_interface->Seek(file_handle, 0, SEEK_END);
    size_t buffer_size = file_interface->Tell(file_handle);
    file_interface->Seek(file_handle, 0, SEEK_SET);

    if (buffer_size <= sizeof(TGAHeader)) {
        Rml::Log::Message(Rml::Log::LT_ERROR, "Texture file size is smaller than TGAHeader, file is not a valid TGA image.");
        file_interface->Close(file_handle);
        return false;
    }

    using Rml::byte;
    Rml::UniquePtr<byte[]> buffer(new byte[buffer_size]);
    file_interface->Read(buffer.get(), buffer_size, file_handle);
    file_interface->Close(file_handle);

    TGAHeader header;
    memcpy(&header, buffer.get(), sizeof(TGAHeader));

    int color_mode = header.bitsPerPixel / 8;
    const size_t image_size = header.width * header.height * 4; // We always make 32bit textures

    if (header.dataType != 2) {
        Rml::Log::Message(Rml::Log::LT_ERROR, "Only 24/32bit uncompressed TGAs are supported.");
        return false;
    }

    // Ensure we have at least 3 colors
    if (color_mode < 3) {
        Rml::Log::Message(Rml::Log::LT_ERROR, "Only 24 and 32bit textures are supported.");
        return false;
    }

    const byte* image_src = buffer.get() + sizeof(TGAHeader);
    Rml::UniquePtr<byte[]> image_dest_buffer(new byte[image_size]);
    byte* image_dest = image_dest_buffer.get();
    const bool top_to_bottom_order = ((header.imageDescriptor & 32) != 0);

    // Targa is BGR, swap to RGB, flip Y axis as necessary, and convert to premultiplied alpha.
    for (long y = 0; y < header.height; y++) {
        long read_index = y * header.width * color_mode;
        long write_index = top_to_bottom_order ? (y * header.width * 4) : (header.height - y - 1) * header.width * 4;
        for (long x = 0; x < header.width; x++) {
            image_dest[write_index] = image_src[read_index + 2];
            image_dest[write_index + 1] = image_src[read_index + 1];
            image_dest[write_index + 2] = image_src[read_index];
            if (color_mode == 4) {
                const byte alpha = image_src[read_index + 3];
                for (size_t j = 0; j < 3; j++)
                    image_dest[write_index + j] = byte((image_dest[write_index + j] * alpha) / 255);
                image_dest[write_index + 3] = alpha;
            } else
                image_dest[write_index + 3] = 255;

            write_index += 4;
            read_index += color_mode;
        }
    }

    texture_dimensions.x = header.width;
    texture_dimensions.y = header.height;

    return CreateTexture({image_dest, image_size}, texture_dimensions, source);
}

Rml::TextureHandle RenderInterface_VK::LoadAsyncPreviewTexture(Rml::Vector2i& texture_dimensions, const Rml::String& source) {
    const auto request = ParsePreviewTextureRequest(source);
    if (!request)
        return 0;

    std::optional<lfs::core::UndistortParams> undistort_params;
    if (!request->embedded_project_preview && request->memory_key.empty() &&
        request->camera_uid >= 0 && (request->undistort || request->view_index >= 0) &&
        m_preview_camera_undistort_resolver) {
        undistort_params = m_preview_camera_undistort_resolver(
            request->camera_uid, request->view_index, request->undistort);
    }

    static constexpr Rml::byte transparent_pixel[4] = {0, 0, 0, 0};
    const Rml::Vector2i placeholder_dimensions{1, 1};
    // RmlUi builds and caches cover/contain geometry from the dimensions returned
    // here. Report the decoded aspect ratio up front, while keeping the temporary
    // GPU allocation at one transparent pixel until the asynchronous upload lands.
    if (undistort_params && undistort_params->dst_width > 0 && undistort_params->dst_height > 0) {
        texture_dimensions = Rml::Vector2i{undistort_params->dst_width, undistort_params->dst_height};
    } else {
        texture_dimensions = request->width > 0 && request->height > 0
                                 ? Rml::Vector2i{request->width, request->height}
                                 : placeholder_dimensions;
    }
    const Rml::TextureHandle handle = CreateTexture(
        {transparent_pixel, sizeof(transparent_pixel)}, placeholder_dimensions, source);
    auto* texture = reinterpret_cast<texture_data_t*>(handle);
    if (!texture)
        return 0;
    texture->m_is_async_preview = true;
    texture->m_preview_source = source;
    texture->m_preview_status = PreviewTextureStatus::Pending;
    m_preview_textures_by_source[source] = texture;

    auto state = std::make_shared<async_preview_state_t>();
    state->texture = texture;
    state->source = source;
    m_async_preview_textures.push_back(state);

    try {
        const bool memory_preview = !request->memory_key.empty();
        const auto encoded = memory_preview && m_preview_memory_provider
                                 ? m_preview_memory_provider(request->memory_key)
                                 : std::weak_ptr<const std::vector<std::byte>>{};
        EnsurePreviewWorkerPool();
        EnqueuePreviewWork(preview_work_t{
            state, request->path, request->max_size, request->embedded_project_preview, request->mask_overlay,
            encoded, undistort_params});
    } catch (const std::exception& e) {
        LOG_WARN("Failed to queue async preview texture worker for '{}': {}",
                 lfs::core::path_to_utf8(request->path), e.what());
        DropAsyncPreviewTexture(texture);
        texture->m_preview_status = PreviewTextureStatus::Error;
    }

    return handle;
}

RenderInterface_VK::PreviewTextureStatus RenderInterface_VK::previewTextureStatus(const std::string& source) const {
    const auto it = m_preview_textures_by_source.find(source);
    return it == m_preview_textures_by_source.end() ? PreviewTextureStatus::Unknown : it->second->m_preview_status;
}

void RenderInterface_VK::EnsurePreviewWorkerPool() {
    std::lock_guard lock(m_preview_queue_mutex);
    if (!m_preview_workers.empty())
        return;
    m_preview_workers_stopping = false;
    constexpr std::size_t kWorkerCount = 3;
    for (std::size_t i = 0; i < kWorkerCount; ++i) {
        m_preview_workers.emplace_back([this] {
            for (;;) {
                preview_work_t work;
                {
                    std::unique_lock queue_lock(m_preview_queue_mutex);
                    m_preview_queue_cv.wait(queue_lock, [this] {
                        return m_preview_workers_stopping || !m_preview_queue.empty();
                    });
                    if (m_preview_workers_stopping && m_preview_queue.empty())
                        return;
                    work = std::move(m_preview_queue.front());
                    m_preview_queue.pop_front();
                }
                if (!work.state || work.state->cancelled.load(std::memory_order_acquire))
                    continue;
                const auto encoded = work.encoded.lock();
                auto result = DecodePreviewTexture(std::move(work.path), work.max_size, work.embedded_project_preview,
                                                   work.mask_overlay, encoded, work.undistort_params);
                if (work.state->cancelled.load(std::memory_order_acquire))
                    continue;
                {
                    std::lock_guard result_lock(work.state->mutex);
                    work.state->result = std::move(result);
                }
                work.state->ready.store(true, std::memory_order_release);
                lfs::python::request_redraw();
            }
        });
    }
}

void RenderInterface_VK::EnqueuePreviewWork(preview_work_t work) {
    {
        std::lock_guard lock(m_preview_queue_mutex);
        if (m_preview_workers_stopping)
            throw std::runtime_error("preview worker pool is stopping");
        m_preview_queue.emplace_back(std::move(work));
    }
    m_preview_queue_cv.notify_one();
}

void RenderInterface_VK::StopPreviewWorkerPool() noexcept {
    {
        std::lock_guard lock(m_preview_queue_mutex);
        m_preview_workers_stopping = true;
        m_preview_queue.clear();
    }
    m_preview_queue_cv.notify_all();
    for (auto& worker : m_preview_workers) {
        if (worker.joinable())
            worker.join();
    }
    m_preview_workers.clear();
}

RenderInterface_VK::async_preview_result_t RenderInterface_VK::DecodePreviewTexture(
    std::filesystem::path path,
    const int max_size,
    const bool embedded_project_preview,
    const bool mask_overlay,
    std::shared_ptr<const std::vector<std::byte>> encoded,
    const std::optional<lfs::core::UndistortParams> undistort_params) {
    async_preview_result_t result;
    // Memory-preview URLs have no file path. A revoked weak payload must not
    // fall through to a file decode or become a persistent decode error.
    if (path.empty() && mask_overlay && !encoded) {
        result.expired = true;
        return result;
    }
    unsigned char* data = nullptr;
    try {
        int width = 0;
        int height = 0;
        int channels = 0;
        bool premultiplied_alpha = false;
        unsigned char* pixels = nullptr;
        if (encoded) {
            std::tie(pixels, width, height, channels) = lfs::core::load_image_from_memory(
                reinterpret_cast<const std::uint8_t*>(encoded->data()), encoded->size());
            if (pixels && mask_overlay) {
                // The shared codec expands grayscale PNGs to RGB. Convert their
                // coverage to RGBA below, using the same sampling as file masks.
                premultiplied_alpha = true;
            }
        } else if (embedded_project_preview) {
            auto reader = lfs::io::project::ProjectReader::open(path);
            if (!reader) {
                // A catalog entry can outlive its file until the catalog marks it missing.
                if (reader.error().code() != lfs::ErrorCode::NotFound)
                    LOG_WARN("Failed to inspect embedded project preview '{}': {}",
                             lfs::core::path_to_utf8(path),
                             lfs::format_for_developer(reader.error()));
                return result;
            }
            auto preview = reader->read_preview();
            if (!preview) {
                LOG_WARN("Failed to read embedded project preview '{}': {}",
                         lfs::core::path_to_utf8(path),
                         lfs::format_for_developer(preview.error()));
                return result;
            }
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(preview->data());
            std::tie(pixels, width, height, channels) =
                lfs::core::load_image_from_memory(bytes, preview->size());
        } else if (mask_overlay) {
            int source_channels = 0;
            pixels = lfs::core::stb_file::stb_load(path, &width, &height, &source_channels, 4);
            channels = 4;
            if (pixels) {
                // Match ordinary mask textures and interpolate premultiplied
                // colors, so transparent pixels do not bleed when downscaled.
                PremultiplyImagePixels(pixels, static_cast<std::size_t>(width) * height, source_channels == 1);
                premultiplied_alpha = true;
            }
        } else {
            const int decode_max = (undistort_params && lfs::core::is_view(*undistort_params) && max_size > 0)
                                       ? std::min(max_size * 2, 2048)
                                       : max_size;
            std::tie(pixels, width, height, channels) =
                lfs::core::load_image_thumbnail(path, decode_max);
        }
        data = pixels;
        if (pixels && width > 0 && height > 0 && channels > 0) {
            std::optional<lfs::core::UndistortParams> scaled_undistort;
            if (undistort_params && undistort_params->src_width > 0 && undistort_params->src_height > 0 &&
                undistort_params->dst_width > 0 && undistort_params->dst_height > 0) {
                scaled_undistort = lfs::core::prepare_undistort_params(
                    *undistort_params, width, height, 1, max_size);
            }
            int output_width = scaled_undistort ? scaled_undistort->dst_width : width;
            int output_height = scaled_undistort ? scaled_undistort->dst_height : height;
            if (!scaled_undistort && (embedded_project_preview || mask_overlay) && max_size > 0 &&
                std::max(width, height) > max_size) {
                const double scale = static_cast<double>(max_size) /
                                     static_cast<double>(std::max(width, height));
                output_width = std::max(1, static_cast<int>(std::lround(width * scale)));
                output_height = std::max(1, static_cast<int>(std::lround(height * scale)));
            }
            const std::size_t pixel_count =
                static_cast<std::size_t>(output_width) *
                static_cast<std::size_t>(output_height);
            result.pixels.resize(pixel_count * 4u);
            const auto sample = [&](const double x, const double y, const int channel) {
                const double sx = std::clamp(x, 0.0, static_cast<double>(width - 1));
                const double sy = std::clamp(y, 0.0, static_cast<double>(height - 1));
                const int x0 = static_cast<int>(sx);
                const int y0 = static_cast<int>(sy);
                const int x1 = std::min(width - 1, x0 + 1);
                const int y1 = std::min(height - 1, y0 + 1);
                const double fx = sx - x0;
                const double fy = sy - y0;
                const auto at = [&](const int px, const int py) {
                    return static_cast<double>(pixels[(static_cast<std::size_t>(py) * width + px) * channels + channel]);
                };
                return (at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx) * (1.0 - fy) +
                       (at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx) * fy;
            };
            for (int y = 0; y < output_height; ++y) {
                for (int x = 0; x < output_width; ++x) {
                    double source_x = (x + 0.5) * width / output_width - 0.5;
                    double source_y = (y + 0.5) * height / output_height - 0.5;
                    bool in_bounds = true;
                    if (scaled_undistort) {
                        const auto& p = *scaled_undistort;
                        const float nx = (static_cast<float>(x) + 0.5f - p.dst_cx) / p.dst_fx;
                        const float ny = (static_cast<float>(y) + 0.5f - p.dst_cy) / p.dst_fy;
                        float dnx = 0.0f;
                        float dny = 0.0f;
                        if (lfs::core::is_view(p)) {
                            const auto* r = p.view_rotation;
                            const float rx = r[0] * nx + r[1] * ny + r[2];
                            const float ry = r[3] * nx + r[4] * ny + r[5];
                            const float rz = r[6] * nx + r[7] * ny + r[8];
                            if (p.model_type == lfs::core::CameraModelType::EQUIRECTANGULAR) {
                                dnx = std::atan2(rx, rz);
                                dny = std::atan2(ry, std::hypot(rx, rz));
                            } else {
                                lfs::core::detail::project_fisheye_ray(
                                    rx, ry, rz, p.model_type, p.distortion, p.num_distortion, dnx, dny);
                            }
                        } else {
                            lfs::core::detail::apply_distortion(
                                nx, ny, p.model_type, p.distortion, p.num_distortion, dnx, dny);
                        }
                        source_x = static_cast<double>(dnx * p.src_fx + p.src_cx - 0.5f);
                        source_y = static_cast<double>(dny * p.src_fy + p.src_cy - 0.5f);
                        in_bounds = std::isfinite(source_x) && std::isfinite(source_y) &&
                                    source_x >= 0.0 && source_x <= static_cast<double>(width - 1) &&
                                    source_y >= 0.0 && source_y <= static_cast<double>(height - 1);
                    }
                    Rml::byte* dst = result.pixels.data() +
                                     (static_cast<std::size_t>(y) *
                                          static_cast<std::size_t>(output_width) +
                                      static_cast<std::size_t>(x)) *
                                         4u;
                    if (!in_bounds) {
                        dst[0] = 0;
                        dst[1] = 0;
                        dst[2] = 0;
                        dst[3] = static_cast<Rml::byte>(mask_overlay ? 0 : 255);
                        continue;
                    }
                    const unsigned char r = static_cast<unsigned char>(std::lround(sample(source_x, source_y, 0)));
                    const unsigned char g = static_cast<unsigned char>(std::lround(sample(source_x, source_y, channels > 1 ? 1 : 0)));
                    const unsigned char b = static_cast<unsigned char>(std::lround(sample(source_x, source_y, channels > 2 ? 2 : 0)));
                    const unsigned char a = encoded && mask_overlay ? r : channels > 3 ? static_cast<unsigned char>(std::lround(sample(source_x, source_y, 3)))
                                                                                       : 255;
                    dst[0] = static_cast<Rml::byte>(
                        premultiplied_alpha ? r : (static_cast<unsigned int>(r) * a + 127u) / 255u);
                    dst[1] = static_cast<Rml::byte>(
                        premultiplied_alpha ? g : (static_cast<unsigned int>(g) * a + 127u) / 255u);
                    dst[2] = static_cast<Rml::byte>(
                        premultiplied_alpha ? b : (static_cast<unsigned int>(b) * a + 127u) / 255u);
                    dst[3] = static_cast<Rml::byte>(a);
                }
            }
            result.width = output_width;
            result.height = output_height;
        }
    } catch (const std::exception& e) {
        LOG_WARN("Failed to decode preview texture '{}': {}", lfs::core::path_to_utf8(path), e.what());
    }
    if (data)
        lfs::core::free_image(data);
    return result;
}

void RenderInterface_VK::QueueTextureForDeferredDeletion(texture_data_t* texture) {
    if (texture) {
        UnregisterLiveTexture(texture);
        m_pending_for_deletion_textures_by_frames[ActiveResourceSlot()].push_back(texture);
    }
}

void RenderInterface_VK::DropAsyncPreviewTexture(texture_data_t* texture) {
    if (!texture)
        return;
    m_async_preview_textures.erase(std::remove_if(m_async_preview_textures.begin(), m_async_preview_textures.end(),
                                                  [texture](const std::shared_ptr<async_preview_state_t>& state) {
                                                      if (state && state->texture == texture) {
                                                          state->cancelled.store(true, std::memory_order_release);
                                                          state->texture = nullptr;
                                                          return true;
                                                      }
                                                      return false;
                                                  }),
                                   m_async_preview_textures.end());
}

void RenderInterface_VK::ProcessAsyncPreviewUploads() {
    if (m_async_preview_textures.empty() || !m_p_device || !m_p_allocator)
        return;

    constexpr int kUploadBudgetPerFrame = 2;
    int uploads_remaining = kUploadBudgetPerFrame;
    bool uploaded_any = false;
    bool needs_followup_redraw = false;

    for (auto it = m_async_preview_textures.begin(); it != m_async_preview_textures.end();) {
        const std::shared_ptr<async_preview_state_t>& state = *it;
        if (!state || !state->texture) {
            it = m_async_preview_textures.erase(it);
            continue;
        }
        if (!state->ready.load(std::memory_order_acquire)) {
            ++it;
            continue;
        }
        if (uploads_remaining <= 0) {
            needs_followup_redraw = true;
            break;
        }

        async_preview_result_t result;
        {
            std::lock_guard lock(state->mutex);
            result = std::move(state->result);
        }

        if (result.expired) {
            state->texture->m_preview_status = PreviewTextureStatus::Unknown;
        } else if (!result.pixels.empty() && result.width > 0 && result.height > 0) {
            Rml::Vector2i dimensions{result.width, result.height};
            const Rml::TextureHandle replacement_handle = CreateTexture({result.pixels.data(), result.pixels.size()}, dimensions, state->source);
            auto* replacement = reinterpret_cast<texture_data_t*>(replacement_handle);
            if (replacement) {
                replacement->m_is_async_preview = true;
                replacement->m_preview_source = state->source;
                replacement->m_preview_status = PreviewTextureStatus::Ready;
                QueueTextureForDeferredDeletion(new texture_data_t(*state->texture));
                *state->texture = *replacement;
                UnregisterLiveTexture(replacement);
                delete replacement;
                --uploads_remaining;
                uploaded_any = true;
            } else {
                state->texture->m_preview_status = PreviewTextureStatus::Error;
            }
        } else {
            state->texture->m_preview_status = PreviewTextureStatus::Error;
        }

        it = m_async_preview_textures.erase(it);
    }

    if (uploaded_any)
        m_preview_texture_generation.fetch_add(1, std::memory_order_acq_rel);
    if (needs_followup_redraw)
        lfs::python::request_redraw();
}

Rml::TextureHandle RenderInterface_VK::GenerateTexture(Rml::Span<const Rml::byte> source_data, Rml::Vector2i source_dimensions) {
    Rml::String source_name = "generated-texture";
    return CreateTexture(source_data, source_dimensions, source_name, m_p_sampler_nearest);
}

Rml::TextureHandle RenderInterface_VK::CreateTexture(Rml::Span<const Rml::byte> source, Rml::Vector2i dimensions, const Rml::String& name,
                                                     VkSampler sampler) {
    RMLUI_ZoneScopedN("Vulkan - GenerateTexture");

    const int width = dimensions.x;
    const int height = dimensions.y;
    const VkSampler texture_sampler = sampler != VK_NULL_HANDLE ? sampler : m_p_sampler_linear;
    const bool size_overflows =
        width > 0 && height > 0 &&
        static_cast<std::size_t>(width) >
            std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(height) / 4u;
    const std::size_t expected_size =
        width > 0 && height > 0 && !size_overflows
            ? static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4u
            : 0u;
    if (m_p_device == VK_NULL_HANDLE || m_p_allocator == VK_NULL_HANDLE ||
        texture_sampler == VK_NULL_HANDLE || source.data() == nullptr || source.empty() ||
        width <= 0 || height <= 0 || size_overflows || source.size() != expected_size) {
        Rml::Log::Message(Rml::Log::LT_ERROR,
                          "[Vulkan] Refusing invalid RmlUi texture '%s' (%dx%d, %zu bytes).",
                          name.c_str(), width, height, source.size());
        return {};
    }

    const VkDeviceSize image_size = source.size();
    const VkFormat format = VkFormat::VK_FORMAT_R8G8B8A8_UNORM;

    const bool use_host_image_copy =
        m_pfn_copy_memory_to_image != nullptr && m_pfn_transition_image_layout != nullptr;

    VkExtent3D extent_image = {};
    extent_image.width = static_cast<uint32_t>(width);
    extent_image.height = static_cast<uint32_t>(height);
    extent_image.depth = 1;

    auto p_texture = std::make_unique<texture_data_t>();

    VkImageCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.pNext = nullptr;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = extent_image;
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                 (use_host_image_copy ? VkImageUsageFlags(VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT)
                                      : VkImageUsageFlags(VK_IMAGE_USAGE_TRANSFER_DST_BIT));

    VmaAllocationCreateInfo info_allocation = {};
    info_allocation.usage = VMA_MEMORY_USAGE_GPU_ONLY;

    VkImage p_image = VK_NULL_HANDLE;
    VmaAllocation p_allocation = VK_NULL_HANDLE;

    VmaAllocationInfo info_stats = {};
    VkResult status = vmaCreateImage(m_p_allocator, &info, &info_allocation, &p_image, &p_allocation, &info_stats);
    if (status != VK_SUCCESS || p_image == VK_NULL_HANDLE || p_allocation == VK_NULL_HANDLE) {
        Rml::Log::Message(Rml::Log::LT_ERROR,
                          "[Vulkan] Failed to allocate RmlUi texture '%s' (%d).",
                          name.c_str(), static_cast<int>(status));
        return {};
    }

#ifdef RMLUI_VK_DEBUG
    Rml::Log::Message(Rml::Log::LT_DEBUG, "Created texture '%s' [%dx%d, %s]", name.c_str(), dimensions.x, dimensions.y,
                      FormatByteSize(info_stats.size).c_str());
#endif

    p_texture->m_p_vk_image = p_image;
    p_texture->m_p_vma_allocation = p_allocation;
    p_texture->m_barrier_generation = ++m_image_barrier_generation;
    const std::string image_debug_name = std::format("rmlui.texture.image[{}]", name);
    (void)m_debug_name_writer.set(VK_OBJECT_TYPE_IMAGE,
                                  (uint64_t)p_texture->m_p_vk_image,
                                  image_debug_name.c_str());
    p_texture->m_vram_scope = "vulkan.rmlui.texture";
    p_texture->m_vram_label = TextureVramLabel("texture", name, width, height, p_texture.get());
    p_texture->m_vram_allocation_size = info_stats.size;
    RecordRmlUiVram(p_texture->m_vram_scope, p_texture->m_vram_label, p_texture->m_vram_allocation_size);

    const auto fail_texture = [&](const char* operation, const VkResult result) -> Rml::TextureHandle {
        Rml::Log::Message(Rml::Log::LT_ERROR,
                          "[Vulkan] Failed to %s for RmlUi texture '%s' (%d).",
                          operation, name.c_str(), static_cast<int>(result));
        if (p_texture->m_p_vk_image_view != VK_NULL_HANDLE) {
            vkDestroyImageView(m_p_device, p_texture->m_p_vk_image_view, nullptr);
            p_texture->m_p_vk_image_view = VK_NULL_HANDLE;
        }
        if (!p_texture->m_vram_scope.empty() && !p_texture->m_vram_label.empty()) {
            RecordRmlUiVram(p_texture->m_vram_scope, p_texture->m_vram_label, 0);
        }
        if (p_texture->m_p_vk_image != VK_NULL_HANDLE &&
            p_texture->m_p_vma_allocation != VK_NULL_HANDLE) {
            vmaDestroyImage(m_p_allocator,
                            p_texture->m_p_vk_image,
                            p_texture->m_p_vma_allocation);
            p_texture->m_p_vk_image = VK_NULL_HANDLE;
            p_texture->m_p_vma_allocation = VK_NULL_HANDLE;
        }
        return {};
    };

    vmaSetAllocationName(m_p_allocator, p_allocation, name.c_str());

    if (use_host_image_copy) {
        VkHostImageLayoutTransitionInfoEXT to_sampled{};
        to_sampled.sType = VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO_EXT;
        to_sampled.image = p_image;
        to_sampled.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        to_sampled.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_sampled.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        to_sampled.subresourceRange.baseMipLevel = 0;
        to_sampled.subresourceRange.levelCount = 1;
        to_sampled.subresourceRange.baseArrayLayer = 0;
        to_sampled.subresourceRange.layerCount = 1;
        status = m_pfn_transition_image_layout(m_p_device, 1, &to_sampled);
        if (status != VK_SUCCESS)
            return fail_texture("transition host image for shader reads", status);

        VkMemoryToImageCopyEXT region{};
        region.sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT;
        region.pHostPointer = source.data();
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = 0;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = extent_image;

        VkCopyMemoryToImageInfoEXT copy_info{};
        copy_info.sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT;
        copy_info.dstImage = p_image;
        copy_info.dstImageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        copy_info.regionCount = 1;
        copy_info.pRegions = &region;
        status = m_pfn_copy_memory_to_image(m_p_device, &copy_info);
        if (status != VK_SUCCESS)
            return fail_texture("copy host memory to image", status);
    } else {
        buffer_data_t cpu_buffer = CreateResource_StagingBuffer(image_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        if (cpu_buffer.m_p_vk_buffer == VK_NULL_HANDLE ||
            cpu_buffer.m_p_vma_allocation == VK_NULL_HANDLE) {
            return fail_texture("allocate texture staging buffer", VK_ERROR_OUT_OF_HOST_MEMORY);
        }
        void* data = nullptr;
        status = vmaMapMemory(m_p_allocator, cpu_buffer.m_p_vma_allocation, &data);
        if (status != VK_SUCCESS || data == nullptr) {
            DestroyResource_StagingBuffer(cpu_buffer);
            return fail_texture("map texture staging buffer", status);
        }
        memcpy(data, source.data(), static_cast<size_t>(image_size));
        status = vmaFlushAllocation(m_p_allocator,
                                    cpu_buffer.m_p_vma_allocation,
                                    0,
                                    image_size);
        vmaUnmapMemory(m_p_allocator, cpu_buffer.m_p_vma_allocation);
        if (status != VK_SUCCESS) {
            DestroyResource_StagingBuffer(cpu_buffer);
            return fail_texture("flush texture staging buffer", status);
        }

        const bool uploaded = m_upload_manager.UploadToGPU([p_image, extent_image, cpu_buffer](VkCommandBuffer p_cmd) {
            lfs::vis::VulkanImageBarrierTracker upload_barriers;
            constexpr std::uint64_t kUploadGeneration = 1;
            upload_barriers.registerImage(p_image, kUploadGeneration, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
            upload_barriers.transitionImage(p_cmd, p_image, kUploadGeneration, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

            VkBufferImageCopy region = {};
            region.bufferOffset = 0;
            region.bufferRowLength = 0;
            region.bufferImageHeight = 0;

            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.mipLevel = 0;
            region.imageSubresource.baseArrayLayer = 0;
            region.imageSubresource.layerCount = 1;
            region.imageExtent = extent_image;

            vkCmdCopyBufferToImage(p_cmd, cpu_buffer.m_p_vk_buffer, p_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            upload_barriers.transitionImage(p_cmd, p_image, kUploadGeneration, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        });

        DestroyResource_StagingBuffer(cpu_buffer);
        if (!uploaded)
            return fail_texture("submit texture staging upload", VK_ERROR_UNKNOWN);
    }

    VkImageViewCreateInfo info_image_view = {};
    info_image_view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    info_image_view.pNext = nullptr;
    info_image_view.image = p_texture->m_p_vk_image;
    info_image_view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    info_image_view.format = format;
    info_image_view.subresourceRange.baseMipLevel = 0;
    info_image_view.subresourceRange.levelCount = 1;
    info_image_view.subresourceRange.baseArrayLayer = 0;
    info_image_view.subresourceRange.layerCount = 1;
    info_image_view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;

    VkImageView p_image_view = VK_NULL_HANDLE;
    status = vkCreateImageView(m_p_device, &info_image_view, nullptr, &p_image_view);
    if (status != VK_SUCCESS || p_image_view == VK_NULL_HANDLE)
        return fail_texture("create image view", status);

    p_texture->m_p_vk_image_view = p_image_view;
    const std::string view_debug_name = std::format("rmlui.texture.view[{}]", name);
    (void)m_debug_name_writer.set(VK_OBJECT_TYPE_IMAGE_VIEW,
                                  (uint64_t)p_texture->m_p_vk_image_view,
                                  view_debug_name.c_str());
    p_texture->m_p_vk_sampler = texture_sampler;

    RegisterLiveTexture(p_texture.get());
    return reinterpret_cast<Rml::TextureHandle>(p_texture.release());
}

void RenderInterface_VK::ReleaseTexture(Rml::TextureHandle texture_handle) {
    texture_data_t* p_texture = reinterpret_cast<texture_data_t*>(texture_handle);

    if (p_texture) {
        DropAsyncPreviewTexture(p_texture);
        QueueTextureForDeferredDeletion(p_texture);
    }
}

void RenderInterface_VK::SetTransform(const Rml::Matrix4f* transform) {
    m_rml_transform = transform ? *transform : Rml::Matrix4f::Identity();
    ApplyTransformState();
}

void RenderInterface_VK::SetContextOffset(float offset_x, float offset_y) {
    offset_x = std::round(offset_x);
    offset_y = std::round(offset_y);
    m_context_offset = Rml::Vector2f(offset_x, offset_y);
    m_context_transform = Rml::Matrix4f::Translate(offset_x, offset_y, 0.0f);
    ApplyTransformState();
}

void RenderInterface_VK::BeginCacheCapture(const int x, const int y, const int width, const int height) {
    if (width <= 0 || height <= 0) {
        EndCacheCapture();
        return;
    }

    const int left = Rml::Math::Clamp(x, 0, m_width);
    const int top = Rml::Math::Clamp(y, 0, m_height);
    const int right = Rml::Math::Clamp(x + width, 0, m_width);
    const int bottom = Rml::Math::Clamp(y + height, 0, m_height);
    if (right <= left || bottom <= top) {
        EndCacheCapture();
        return;
    }

    m_cache_capture_active = true;
    m_cache_capture_render_area.offset.x = left;
    m_cache_capture_render_area.offset.y = top;
    m_cache_capture_render_area.extent.width = static_cast<uint32_t>(right - left);
    m_cache_capture_render_area.extent.height = static_cast<uint32_t>(bottom - top);
}

void RenderInterface_VK::EndCacheCapture() {
    m_cache_capture_active = false;
    m_cache_capture_render_area = {};
}

void RenderInterface_VK::SetContextClipRect(float x1, float y1, float x2, float y2) {
    if (x2 <= x1 || y2 <= y1) {
        m_context_clip_enabled = true;
        m_context_clip_scissor = {};
        if (m_p_current_command_buffer) {
            VkRect2D empty = ClampToCacheCaptureArea(m_context_clip_scissor);
            vkCmdSetScissor(m_p_current_command_buffer, 0, 1, &empty);
        }
        return;
    }

    const int left = Rml::Math::Clamp(static_cast<int>(std::floor(x1)), 0, m_width);
    const int top = Rml::Math::Clamp(static_cast<int>(std::floor(y1)), 0, m_height);
    const int right = Rml::Math::Clamp(static_cast<int>(std::ceil(x2)), 0, m_width);
    const int bottom = Rml::Math::Clamp(static_cast<int>(std::ceil(y2)), 0, m_height);

    m_context_clip_enabled = true;
    m_context_clip_scissor.offset.x = left;
    m_context_clip_scissor.offset.y = top;
    m_context_clip_scissor.extent.width = static_cast<uint32_t>(std::max(0, right - left));
    m_context_clip_scissor.extent.height = static_cast<uint32_t>(std::max(0, bottom - top));
    if (m_p_current_command_buffer) {
        VkRect2D scissor = ClampToCacheCaptureArea(m_context_clip_scissor);
        vkCmdSetScissor(m_p_current_command_buffer, 0, 1, &scissor);
    }
}

void RenderInterface_VK::ApplyTransformState() {
    m_user_data_for_vertex_shader.m_transform = m_projection * m_context_transform * m_rml_transform;
}

void RenderInterface_VK::RenderTextureQuad(Rml::TextureHandle texture, const float x, const float y,
                                           const float w, const float h) {
    if (m_p_current_command_buffer == nullptr || texture == 0 || w <= 0.0f || h <= 0.0f)
        return;

    if (!m_texture_quad_geometry) {
        Rml::Vertex vertices[4];
        vertices[0].position = {0.0f, 0.0f};
        vertices[0].tex_coord = {0.0f, 0.0f};
        vertices[1].position = {1.0f, 0.0f};
        vertices[1].tex_coord = {1.0f, 0.0f};
        vertices[2].position = {1.0f, 1.0f};
        vertices[2].tex_coord = {1.0f, 1.0f};
        vertices[3].position = {0.0f, 1.0f};
        vertices[3].tex_coord = {0.0f, 1.0f};
        for (Rml::Vertex& vertex : vertices)
            vertex.colour = Rml::ColourbPremultiplied(255, 255, 255, 255);

        static constexpr int indices[6] = {0, 1, 2, 0, 2, 3};
        m_texture_quad_geometry = CompileGeometry({vertices, 4}, {indices, 6});
    }

    const shader_vertex_user_data_t user_data = m_user_data_for_vertex_shader;
    const Rml::Matrix4f rml_transform = m_rml_transform;
    const Rml::Matrix4f context_transform = m_context_transform;
    const Rml::Vector2f context_offset = m_context_offset;
    const Rml::Matrix4f quad_transform =
        Rml::Matrix4f::Translate(x, y, 0.0f) * Rml::Matrix4f::Scale(w, h, 1.0f);
    SetTransform(&quad_transform);
    if (m_texture_quad_geometry) {
        RenderGeometry(m_texture_quad_geometry, {}, texture);
    }
    m_user_data_for_vertex_shader = user_data;
    m_rml_transform = rml_transform;
    m_context_transform = context_transform;
    m_context_offset = context_offset;
}

bool RenderInterface_VK::RenderFrostedGlass(
    const Rml::Span<const FrostedGlassRegion> regions) {
    if (!m_external_context || !m_p_current_command_buffer ||
        !m_external_swapchain_image || regions.size() == 0 ||
        m_active_render_target != active_render_target_t::Swapchain ||
        !EnsureFrostedGlassBackdrop()) {
        return false;
    }

    auto& backdrop = m_frosted_glass_backdrop;
    EndActiveRendering();

    TransitionImageLayout(m_external_swapchain_image,
                          m_external_swapchain_barrier_generation,
                          VK_IMAGE_ASPECT_COLOR_BIT,
                          m_external_swapchain_layout,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    m_external_swapchain_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    TransitionImageLayout(backdrop.primary.m_p_vk_image,
                          backdrop.primary.m_barrier_generation,
                          VK_IMAGE_ASPECT_COLOR_BIT,
                          backdrop.primary_layout,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    backdrop.primary_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    const auto blit = [this](const VkImage source,
                             const VkImageLayout source_layout,
                             const int source_width,
                             const int source_height,
                             const VkImage destination,
                             const VkImageLayout destination_layout,
                             const int destination_width,
                             const int destination_height) {
        VkImageBlit image_blit{};
        image_blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        image_blit.srcSubresource.mipLevel = 0;
        image_blit.srcSubresource.baseArrayLayer = 0;
        image_blit.srcSubresource.layerCount = 1;
        image_blit.srcOffsets[1] = {source_width, source_height, 1};
        image_blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        image_blit.dstSubresource.mipLevel = 0;
        image_blit.dstSubresource.baseArrayLayer = 0;
        image_blit.dstSubresource.layerCount = 1;
        image_blit.dstOffsets[1] = {destination_width, destination_height, 1};
        vkCmdBlitImage(m_p_current_command_buffer,
                       source, source_layout,
                       destination, destination_layout,
                       1, &image_blit, VK_FILTER_LINEAR);
    };

    blit(m_external_swapchain_image,
         m_external_swapchain_layout,
         m_width, m_height,
         backdrop.primary.m_p_vk_image,
         backdrop.primary_layout,
         backdrop.primary_width, backdrop.primary_height);

    TransitionImageLayout(backdrop.primary.m_p_vk_image,
                          backdrop.primary.m_barrier_generation,
                          VK_IMAGE_ASPECT_COLOR_BIT,
                          backdrop.primary_layout,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    backdrop.primary_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    TransitionImageLayout(backdrop.secondary.m_p_vk_image,
                          backdrop.secondary.m_barrier_generation,
                          VK_IMAGE_ASPECT_COLOR_BIT,
                          backdrop.secondary_layout,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    backdrop.secondary_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    blit(backdrop.primary.m_p_vk_image,
         backdrop.primary_layout,
         backdrop.primary_width, backdrop.primary_height,
         backdrop.secondary.m_p_vk_image,
         backdrop.secondary_layout,
         backdrop.secondary_width, backdrop.secondary_height);

    TransitionImageLayout(backdrop.secondary.m_p_vk_image,
                          backdrop.secondary.m_barrier_generation,
                          VK_IMAGE_ASPECT_COLOR_BIT,
                          backdrop.secondary_layout,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    backdrop.secondary_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    TransitionImageLayout(backdrop.primary.m_p_vk_image,
                          backdrop.primary.m_barrier_generation,
                          VK_IMAGE_ASPECT_COLOR_BIT,
                          backdrop.primary_layout,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    backdrop.primary_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    blit(backdrop.secondary.m_p_vk_image,
         backdrop.secondary_layout,
         backdrop.secondary_width, backdrop.secondary_height,
         backdrop.primary.m_p_vk_image,
         backdrop.primary_layout,
         backdrop.primary_width, backdrop.primary_height);

    TransitionImageLayout(backdrop.primary.m_p_vk_image,
                          backdrop.primary.m_barrier_generation,
                          VK_IMAGE_ASPECT_COLOR_BIT,
                          backdrop.primary_layout,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    backdrop.primary_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    TransitionImageLayout(m_external_swapchain_image,
                          m_external_swapchain_barrier_generation,
                          VK_IMAGE_ASPECT_COLOR_BIT,
                          m_external_swapchain_layout,
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    m_external_swapchain_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    BeginSwapchainRendering(VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_LOAD);
    ResetContextRenderState();

    const auto draw_backdrop = [this, &backdrop](const float x1,
                                                 const float y1,
                                                 const float x2,
                                                 const float y2) {
        if (x2 <= x1 || y2 <= y1)
            return;
        SetContextClipRect(x1, y1, x2, y2);
        RenderFrostedGlassQuad(backdrop.primary);
    };

    for (const FrostedGlassRegion& region : regions) {
        const float left = std::clamp(region.x, 0.0f, static_cast<float>(m_width));
        const float top = std::clamp(region.y, 0.0f, static_cast<float>(m_height));
        const float right = std::clamp(region.x + region.width,
                                       0.0f, static_cast<float>(m_width));
        const float bottom = std::clamp(region.y + region.height,
                                        0.0f, static_cast<float>(m_height));
        const float radius = std::clamp(region.radius,
                                        0.0f,
                                        0.5f * std::min(right - left, bottom - top));
        if (radius < 1.0f) {
            draw_backdrop(left, top, right, bottom);
            continue;
        }
        // Two intersecting rectangles approximate the rounded clip; the exact
        // anti-aliased radius and themed border are drawn by RmlUi above it.
        draw_backdrop(left + radius, top, right - radius, bottom);
        draw_backdrop(left, top + radius, right, bottom - radius);
    }
    ResetContextRenderState();
    return true;
}

void RenderInterface_VK::RenderFrostedGlassQuad(texture_data_t& texture) {
    if (!m_p_current_command_buffer || !texture.m_p_vk_image_view ||
        m_width <= 0 || m_height <= 0) {
        return;
    }

    // Slightly enlarge the sampled backdrop. The tiny refraction is visible on
    // high-contrast scene edges without introducing a second shader pipeline.
    constexpr float REFRACTION_INSET = 1.25f;
    if (!m_frosted_glass_quad_geometry ||
        m_frosted_glass_quad_width != m_width ||
        m_frosted_glass_quad_height != m_height) {
        if (m_frosted_glass_quad_geometry)
            ReleaseGeometry(m_frosted_glass_quad_geometry);

        const float x = -REFRACTION_INSET;
        const float y = -REFRACTION_INSET;
        const float width = static_cast<float>(m_width) + 2.0f * REFRACTION_INSET;
        const float height = static_cast<float>(m_height) + 2.0f * REFRACTION_INSET;
        Rml::Vertex vertices[4];
        vertices[0].position = {x, y};
        vertices[0].tex_coord = {0.0f, 0.0f};
        vertices[1].position = {x + width, y};
        vertices[1].tex_coord = {1.0f, 0.0f};
        vertices[2].position = {x + width, y + height};
        vertices[2].tex_coord = {1.0f, 1.0f};
        vertices[3].position = {x, y + height};
        vertices[3].tex_coord = {0.0f, 1.0f};
        for (Rml::Vertex& vertex : vertices)
            vertex.colour = Rml::ColourbPremultiplied(255, 255, 255, 255);
        static constexpr int indices[6] = {0, 1, 2, 0, 2, 3};
        m_frosted_glass_quad_geometry = CompileGeometry({vertices, 4}, {indices, 6});
        m_frosted_glass_quad_width = m_width;
        m_frosted_glass_quad_height = m_height;
    }

    const shader_vertex_user_data_t user_data = m_user_data_for_vertex_shader;
    const Rml::Matrix4f rml_transform = m_rml_transform;
    const Rml::Matrix4f context_transform = m_context_transform;
    const Rml::Vector2f context_offset = m_context_offset;
    SetTransform(nullptr);
    if (m_frosted_glass_quad_geometry) {
        RenderGeometry(m_frosted_glass_quad_geometry,
                       {}, reinterpret_cast<Rml::TextureHandle>(&texture));
    }
    m_user_data_for_vertex_shader = user_data;
    m_rml_transform = rml_transform;
    m_context_transform = context_transform;
    m_context_offset = context_offset;
}

VkRect2D RenderInterface_VK::ContextClipScissor() const noexcept {
    return m_context_clip_enabled ? m_context_clip_scissor : m_scissor_original;
}

VkRect2D RenderInterface_VK::IntersectContextClip(VkRect2D scissor) const noexcept {
    if (!m_context_clip_enabled)
        return scissor;

    const int left = std::max(scissor.offset.x, m_context_clip_scissor.offset.x);
    const int top = std::max(scissor.offset.y, m_context_clip_scissor.offset.y);
    const int right = std::min(scissor.offset.x + static_cast<int>(scissor.extent.width),
                               m_context_clip_scissor.offset.x + static_cast<int>(m_context_clip_scissor.extent.width));
    const int bottom = std::min(scissor.offset.y + static_cast<int>(scissor.extent.height),
                                m_context_clip_scissor.offset.y + static_cast<int>(m_context_clip_scissor.extent.height));

    scissor.offset.x = left;
    scissor.offset.y = top;
    scissor.extent.width = static_cast<uint32_t>(std::max(0, right - left));
    scissor.extent.height = static_cast<uint32_t>(std::max(0, bottom - top));
    return scissor;
}

VkRect2D RenderInterface_VK::ClampToCacheCaptureArea(VkRect2D rect) const noexcept {
    if (!m_cache_capture_active)
        return rect;

    const int left = std::max(rect.offset.x, m_cache_capture_render_area.offset.x);
    const int top = std::max(rect.offset.y, m_cache_capture_render_area.offset.y);
    const int right = std::min(rect.offset.x + static_cast<int>(rect.extent.width),
                               m_cache_capture_render_area.offset.x +
                                   static_cast<int>(m_cache_capture_render_area.extent.width));
    const int bottom = std::min(rect.offset.y + static_cast<int>(rect.extent.height),
                                m_cache_capture_render_area.offset.y +
                                    static_cast<int>(m_cache_capture_render_area.extent.height));

    rect.offset.x = left;
    rect.offset.y = top;
    rect.extent.width = static_cast<uint32_t>(std::max(0, right - left));
    rect.extent.height = static_cast<uint32_t>(std::max(0, bottom - top));
    return rect;
}

bool RenderInterface_VK::InitializeExternal(const ExternalContext& context) {
    RMLUI_ZoneScopedN("Vulkan - InitializeExternal");

    if (!context.instance || !context.physical_device || !context.device || !context.graphics_queue ||
        context.color_format == VK_FORMAT_UNDEFINED || context.depth_stencil_format == VK_FORMAT_UNDEFINED ||
        context.extent.width == 0 || context.extent.height == 0) {
        Rml::Log::Message(Rml::Log::LT_ERROR, "[Vulkan] Invalid external context for RmlUi renderer.");
        return false;
    }

    m_external_context = true;
    m_p_instance = context.instance;
    m_p_physical_device = context.physical_device;
    m_p_device = context.device;
    m_debug_name_writer.initialize(m_p_device);
    m_p_pipeline_cache = context.pipeline_cache;

    // On Vulkan 1.4 drivers these core-promoted entry points resolve even when
    // the hostImageCopy feature was not enabled on the device; calling them then
    // is UB. Only look them up when the owning context enabled the feature.
    if (context.host_image_copy &&
        SupportsHostImageCopyDestinationLayout(m_p_physical_device,
                                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)) {
        m_pfn_copy_memory_to_image = reinterpret_cast<PFN_vkCopyMemoryToImageEXT>(
            vkGetDeviceProcAddr(m_p_device, "vkCopyMemoryToImageEXT"));
        m_pfn_transition_image_layout = reinterpret_cast<PFN_vkTransitionImageLayoutEXT>(
            vkGetDeviceProcAddr(m_p_device, "vkTransitionImageLayoutEXT"));
    } else if (context.host_image_copy) {
        Rml::Log::Message(Rml::Log::LT_INFO,
                          "[Vulkan] Host image copies do not support the RmlUi shader-read layout; using staging uploads.");
    }
    m_p_queue_graphics = context.graphics_queue;
    m_queue_index_graphics = context.graphics_queue_family;
    m_swapchain_format.format = context.color_format;
    m_depth_stencil_format = context.depth_stencil_format;
    m_width = static_cast<int>(context.extent.width);
    m_height = static_cast<int>(context.extent.height);

    VkFormatProperties color_format_properties{};
    vkGetPhysicalDeviceFormatProperties(m_p_physical_device,
                                        m_swapchain_format.format,
                                        &color_format_properties);
    constexpr VkFormatFeatureFlags required_blit_features =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_BLIT_SRC_BIT |
        VK_FORMAT_FEATURE_BLIT_DST_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    m_frosted_glass_blit_supported =
        (color_format_properties.optimalTilingFeatures & required_blit_features) ==
        required_blit_features;

    VkPhysicalDeviceProperties physical_device_properties = {};
    vkGetPhysicalDeviceProperties(m_p_physical_device, &physical_device_properties);

    Initialize_Allocator();
    if (m_p_allocator == VK_NULL_HANDLE) {
        Rml::Log::Message(Rml::Log::LT_ERROR,
                          "[Vulkan] Failed to initialize the external RmlUi VMA allocator.");
        return false;
    }
    if (!Initialize_Resources(physical_device_properties)) {
        Rml::Log::Message(Rml::Log::LT_ERROR,
                          "[Vulkan] Failed to initialize external RmlUi Vulkan resources.");
        ShutdownExternal();
        return false;
    }
    UpdateViewportState(context.extent);
    if (!Create_Pipelines()) {
        Rml::Log::Message(Rml::Log::LT_ERROR,
                          "[Vulkan] Failed to create external RmlUi Vulkan graphics pipelines.");
        ShutdownExternal();
        return false;
    }
    return true;
}

void RenderInterface_VK::ShutdownExternal() {
    RMLUI_ZoneScopedN("Vulkan - ShutdownExternal");

    if (!m_external_context)
        return;

    if (m_p_device)
        lfs::rendering::vk_device_wait_idle_synced(m_p_device);

    StopPreviewWorkerPool();
    m_async_preview_textures.clear();
    DestroyFrostedGlassBackdrop(false);
    DestroyRenderLayers();
    Destroy_Pipelines();
    Destroy_Resources();
    Destroy_Allocator();

    m_debug_name_writer.reset();

    m_p_instance = VK_NULL_HANDLE;
    m_p_physical_device = VK_NULL_HANDLE;
    m_p_device = VK_NULL_HANDLE;
    m_p_queue_graphics = VK_NULL_HANDLE;
    m_external_swapchain_image = VK_NULL_HANDLE;
    m_external_swapchain_image_view = VK_NULL_HANDLE;
    m_external_depth_stencil_image_view = VK_NULL_HANDLE;
    m_external_swapchain_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    m_frosted_glass_blit_supported = false;
    m_external_context = false;
}

void RenderInterface_VK::BeginExternalFrame(const VkCommandBuffer command_buffer,
                                            const VkExtent2D extent,
                                            const VkImage swapchain_image,
                                            const VkImageView swapchain_image_view,
                                            const VkImageView depth_stencil_image_view,
                                            const std::size_t frame_slot) {
    if (!m_external_context || command_buffer == VK_NULL_HANDLE || swapchain_image_view == VK_NULL_HANDLE ||
        depth_stencil_image_view == VK_NULL_HANDLE)
        return;

    const bool viewport_resized =
        extent.width != static_cast<uint32_t>(m_width) ||
        extent.height != static_cast<uint32_t>(m_height);
    if (viewport_resized) {
        m_width = static_cast<int>(extent.width);
        m_height = static_cast<int>(extent.height);
        UpdateViewportState(extent);
    }

    m_resource_slot = static_cast<uint32_t>(frame_slot % kSwapchainBackBufferCount);
    m_reclaim_resource_slot = m_resource_slot;
    FreeTransientShaderAllocations(m_reclaim_resource_slot);
    Update_PendingForDeletion_Textures_By_Frame(m_reclaim_resource_slot);
    Update_PendingForDeletion_Geometries(m_reclaim_resource_slot);
    if (viewport_resized && !m_render_layers.empty()) {
        DestroyRenderLayers();
    }
    ProcessAsyncPreviewUploads();

    m_p_current_command_buffer = command_buffer;
    m_external_swapchain_image = swapchain_image;
    m_external_swapchain_image_view = swapchain_image_view;
    m_external_depth_stencil_image_view = depth_stencil_image_view;
    m_external_swapchain_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    m_external_swapchain_barrier_generation = ++m_image_barrier_generation;
    vkCmdSetViewport(m_p_current_command_buffer, 0, 1, &m_viewport);
    vkCmdSetScissor(m_p_current_command_buffer, 0, 1, &m_scissor_original);
    vkCmdSetStencilReference(m_p_current_command_buffer, VK_STENCIL_FACE_FRONT_AND_BACK, 1);
    m_active_render_target = active_render_target_t::Swapchain;
    m_active_layer = {};
    m_render_layer_stack_size = 0;
    m_is_clip_mask_enabled = false;
    m_is_use_scissor_specified = false;
    m_is_use_stencil_pipeline = false;
    m_is_apply_to_regular_geometry_stencil = false;
    SetContextOffset(0.0f, 0.0f);
    SetTransform(nullptr);
    m_context_clip_enabled = false;
    EndCacheCapture();
}

void RenderInterface_VK::EndExternalFrame() {
    if (!m_external_context)
        return;
    if (m_active_render_target != active_render_target_t::Swapchain) {
        EndActiveRendering();
        BeginSwapchainRendering(VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_LOAD);
    }
    m_external_swapchain_image = VK_NULL_HANDLE;
    m_external_swapchain_image_view = VK_NULL_HANDLE;
    m_external_depth_stencil_image_view = VK_NULL_HANDLE;
    m_external_swapchain_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    m_active_render_target = active_render_target_t::None;
    m_p_current_command_buffer = nullptr;
    EndCacheCapture();
}

void RenderInterface_VK::ResetContextRenderState() {
    if (m_p_current_command_buffer == nullptr)
        return;

    m_is_clip_mask_enabled = false;
    m_is_use_scissor_specified = false;
    m_is_use_stencil_pipeline = false;
    m_is_apply_to_regular_geometry_stencil = false;
    SetContextOffset(0.0f, 0.0f);
    SetTransform(nullptr);
    m_context_clip_enabled = false;
    // Do not clear cache-capture mode here: manager may call Reset between
    // BeginCacheCapture and PushLayer/Render.
    vkCmdSetViewport(m_p_current_command_buffer, 0, 1, &m_viewport);
    VkRect2D scissor = ClampToCacheCaptureArea(m_scissor_original);
    vkCmdSetScissor(m_p_current_command_buffer, 0, 1, &scissor);
    vkCmdSetStencilReference(m_p_current_command_buffer, VK_STENCIL_FACE_FRONT_AND_BACK, 1);
}

bool RenderInterface_VK::Initialize_Resources(const VkPhysicalDeviceProperties& physical_device_properties) noexcept {
    const VkDeviceSize min_buffer_alignment = physical_device_properties.limits.minUniformBufferOffsetAlignment;
    if (!m_memory_pool.Initialize(kVideoMemoryForAllocation, min_buffer_alignment, m_p_allocator, m_p_device)) {
        Rml::Log::Message(Rml::Log::LT_ERROR, "[Vulkan] Failed to initialize RmlUi memory pool.");
        return false;
    }

    m_upload_manager.Initialize(m_p_device, m_p_queue_graphics, m_queue_index_graphics);
    m_manager_descriptors.Initialize(m_p_device, 100, 100, 10, 10);

    return CreateShaders() &&
           CreateDescriptorSetLayout() &&
           CreatePipelineLayout() &&
           CreateSamplers() &&
           CreateDescriptorSets();
}

void RenderInterface_VK::Initialize_Allocator() noexcept {
    m_p_allocator = VK_NULL_HANDLE;
    if (m_p_device == VK_NULL_HANDLE || m_p_physical_device == VK_NULL_HANDLE ||
        m_p_instance == VK_NULL_HANDLE) {
        return;
    }

    VmaVulkanFunctions vulkanFunctions = {};
    vulkanFunctions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vulkanFunctions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo info = {};

    info.vulkanApiVersion = RMLUI_VK_API_VERSION;
    info.device = m_p_device;
    info.instance = m_p_instance;
    info.physicalDevice = m_p_physical_device;
    info.pVulkanFunctions = &vulkanFunctions;
    info.preferredLargeHeapBlockSize = VkDeviceSize{2} << 20;

    if (vmaCreateAllocator(&info, &m_p_allocator) != VK_SUCCESS)
        m_p_allocator = VK_NULL_HANDLE;
}

void RenderInterface_VK::Destroy_Resources() noexcept {
    m_upload_manager.Shutdown();

    if (m_p_descriptor_set) {
        m_manager_descriptors.Free_Descriptors(m_p_device, &m_p_descriptor_set);
    }

    for (auto& descriptor : m_overflow_shader_descriptor_sets)
        m_manager_descriptors.Free_Descriptors(m_p_device, &descriptor);
    m_overflow_shader_descriptor_sets.clear();

    vkDestroyDescriptorSetLayout(m_p_device, m_p_descriptor_set_layout_vertex_transform, nullptr);
    m_p_descriptor_set_layout_vertex_transform = VK_NULL_HANDLE;
    vkDestroyDescriptorSetLayout(m_p_device, m_p_descriptor_set_layout_texture, nullptr);
    m_p_descriptor_set_layout_texture = VK_NULL_HANDLE;

    vkDestroyPipelineLayout(m_p_device, m_p_pipeline_layout, nullptr);
    m_p_pipeline_layout = VK_NULL_HANDLE;

    for (const auto& p_module : m_shaders) {
        if (p_module != VK_NULL_HANDLE)
            vkDestroyShaderModule(m_p_device, p_module, nullptr);
    }
    m_shaders.clear();

    DestroySamplers();
    Destroy_Textures();
    Destroy_LiveTextures();
    Destroy_Geometries();

    m_manager_descriptors.Shutdown(m_p_device);
}

void RenderInterface_VK::Destroy_Allocator() noexcept {
    if (m_p_allocator != VK_NULL_HANDLE)
        vmaDestroyAllocator(m_p_allocator);
    m_p_allocator = VK_NULL_HANDLE;
}

bool RenderInterface_VK::CreateShaders() noexcept {
    RMLUI_VK_ASSERTMSG(m_p_device, "[Vulkan] you must initialize VkDevice before calling this method");
    if (!m_p_device)
        return false;

    struct shader_data_t {
        const uint32_t* m_data;
        size_t m_data_size;
        VkShaderStageFlagBits m_shader_type;
    };

    const Rml::Vector<shader_data_t> shaders = {
        {reinterpret_cast<const uint32_t*>(shader_vert), sizeof(shader_vert), VK_SHADER_STAGE_VERTEX_BIT},
        {reinterpret_cast<const uint32_t*>(shader_frag_color), sizeof(shader_frag_color), VK_SHADER_STAGE_FRAGMENT_BIT},
        {reinterpret_cast<const uint32_t*>(shader_frag_texture), sizeof(shader_frag_texture), VK_SHADER_STAGE_FRAGMENT_BIT},
    };

    for (const shader_data_t& shader_data : shaders) {
        VkShaderModuleCreateInfo info = {};
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.pCode = shader_data.m_data;
        info.codeSize = shader_data.m_data_size;

        VkShaderModule p_module = VK_NULL_HANDLE;
        VkResult status = vkCreateShaderModule(m_p_device, &info, nullptr, &p_module);

        RMLUI_VK_ASSERTMSG(status == VK_SUCCESS, "[Vulkan] failed to vkCreateShaderModule");
        if (status != VK_SUCCESS || p_module == VK_NULL_HANDLE) {
            Rml::Log::Message(Rml::Log::LT_ERROR, "[Vulkan] vkCreateShaderModule failed (%d).", static_cast<int>(status));
            return false;
        }

        m_shaders.push_back(p_module);
    }
    return true;
}

bool RenderInterface_VK::CreateDescriptorSetLayout() noexcept {
    RMLUI_VK_ASSERTMSG(m_p_device, "[Vulkan] you must initialize VkDevice before calling this method");
    RMLUI_VK_ASSERTMSG(!m_p_descriptor_set_layout_vertex_transform && !m_p_descriptor_set_layout_texture, "[Vulkan] Already initialized");
    if (!m_p_device)
        return false;

    {
        VkDescriptorSetLayoutBinding binding_for_vertex_transform = {};
        binding_for_vertex_transform.binding = 1;
        binding_for_vertex_transform.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        binding_for_vertex_transform.descriptorCount = 1;
        binding_for_vertex_transform.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

        VkDescriptorSetLayoutCreateInfo info = {};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.pBindings = &binding_for_vertex_transform;
        info.bindingCount = 1;

        VkResult status = vkCreateDescriptorSetLayout(m_p_device, &info, nullptr, &m_p_descriptor_set_layout_vertex_transform);
        RMLUI_VK_ASSERTMSG(status == VK_SUCCESS, "[Vulkan] failed to vkCreateDescriptorSetLayout");
        if (status != VK_SUCCESS || m_p_descriptor_set_layout_vertex_transform == VK_NULL_HANDLE)
            return false;
    }

    {
        VkDescriptorSetLayoutBinding binding_for_fragment_texture = {};
        binding_for_fragment_texture.binding = 2;
        binding_for_fragment_texture.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binding_for_fragment_texture.descriptorCount = 1;
        binding_for_fragment_texture.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo info = {};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.pBindings = &binding_for_fragment_texture;
        info.bindingCount = 1;

        VkResult status = vkCreateDescriptorSetLayout(m_p_device, &info, nullptr, &m_p_descriptor_set_layout_texture);
        RMLUI_VK_ASSERTMSG(status == VK_SUCCESS, "[Vulkan] failed to vkCreateDescriptorSetLayout");
        if (status != VK_SUCCESS || m_p_descriptor_set_layout_texture == VK_NULL_HANDLE)
            return false;
    }
    return true;
}

bool RenderInterface_VK::CreatePipelineLayout() noexcept {
    RMLUI_VK_ASSERTMSG(m_p_descriptor_set_layout_vertex_transform, "[Vulkan] You must initialize VkDescriptorSetLayout before calling this method");
    RMLUI_VK_ASSERTMSG(m_p_descriptor_set_layout_texture,
                       "[Vulkan] you must initialize VkDescriptorSetLayout for textures before calling this method!");
    RMLUI_VK_ASSERTMSG(m_p_device, "[Vulkan] you must initialize VkDevice before calling this method");
    if (!m_p_device || !m_p_descriptor_set_layout_vertex_transform || !m_p_descriptor_set_layout_texture)
        return false;

    VkDescriptorSetLayout p_layouts[] = {m_p_descriptor_set_layout_vertex_transform, m_p_descriptor_set_layout_texture};

    VkPipelineLayoutCreateInfo info = {};

    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.pNext = nullptr;
    info.pSetLayouts = p_layouts;
    info.setLayoutCount = 2;

    auto status = vkCreatePipelineLayout(m_p_device, &info, nullptr, &m_p_pipeline_layout);

    RMLUI_VK_ASSERTMSG(status == VK_SUCCESS, "[Vulkan] failed to vkCreatePipelineLayout");
    return status == VK_SUCCESS && m_p_pipeline_layout != VK_NULL_HANDLE;
}

bool RenderInterface_VK::CreateDescriptorSets() noexcept {
    RMLUI_VK_ASSERTMSG(m_p_device, "[Vulkan] you have to initialize your VkDevice before calling this method");
    RMLUI_VK_ASSERTMSG(m_p_descriptor_set_layout_vertex_transform,
                       "[Vulkan] you have to initialize your VkDescriptorSetLayout before calling this method");
    if (!m_p_device || !m_p_descriptor_set_layout_vertex_transform)
        return false;

    if (!m_manager_descriptors.Alloc_Descriptor(m_p_device, &m_p_descriptor_set_layout_vertex_transform, &m_p_descriptor_set))
        return false;
    m_memory_pool.SetDescriptorSet(1, sizeof(shader_vertex_user_data_t), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, m_p_descriptor_set);
    m_memory_pool.m_shader_descriptor_set = m_p_descriptor_set;
    return true;
}

bool RenderInterface_VK::CreateSamplers() noexcept {
    auto create_sampler = [this](VkFilter filter, VkSampler* sampler) {
        VkSamplerCreateInfo info = {};
        info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        info.pNext = nullptr;
        info.magFilter = filter;
        info.minFilter = filter;
        info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

        return vkCreateSampler(m_p_device, &info, nullptr, sampler) == VK_SUCCESS && *sampler != VK_NULL_HANDLE;
    };

    return create_sampler(VK_FILTER_LINEAR, &m_p_sampler_linear) &&
           create_sampler(VK_FILTER_NEAREST, &m_p_sampler_nearest);
}

bool RenderInterface_VK::Create_Pipelines() noexcept {
    RMLUI_VK_ASSERTMSG(m_p_pipeline_layout, "must be initialized");
    RMLUI_VK_ASSERTMSG(m_swapchain_format.format != VK_FORMAT_UNDEFINED, "must have a color format");
    RMLUI_VK_ASSERTMSG(m_depth_stencil_format != VK_FORMAT_UNDEFINED, "must have a depth/stencil format");
    if (!m_p_device || !m_p_pipeline_layout || m_shaders.size() < 3 ||
        m_swapchain_format.format == VK_FORMAT_UNDEFINED ||
        m_depth_stencil_format == VK_FORMAT_UNDEFINED)
        return false;

    VkPipelineInputAssemblyStateCreateInfo info_assembly_state = {};
    info_assembly_state.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    info_assembly_state.pNext = nullptr;
    info_assembly_state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    info_assembly_state.primitiveRestartEnable = VK_FALSE;
    info_assembly_state.flags = 0;

    VkPipelineRasterizationStateCreateInfo info_raster_state = {};
    info_raster_state.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    info_raster_state.pNext = nullptr;
    info_raster_state.polygonMode = VK_POLYGON_MODE_FILL;
    info_raster_state.cullMode = VK_CULL_MODE_NONE;
    info_raster_state.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    info_raster_state.rasterizerDiscardEnable = VK_FALSE;
    info_raster_state.depthBiasEnable = VK_FALSE;
    info_raster_state.lineWidth = 1.0f;

    VkPipelineColorBlendAttachmentState info_color_blend_att = {};
    info_color_blend_att.colorWriteMask = 0xf;
    info_color_blend_att.blendEnable = VK_TRUE;
    info_color_blend_att.srcColorBlendFactor = VkBlendFactor::VK_BLEND_FACTOR_ONE;
    info_color_blend_att.dstColorBlendFactor = VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    info_color_blend_att.colorBlendOp = VkBlendOp::VK_BLEND_OP_ADD;
    info_color_blend_att.srcAlphaBlendFactor = VkBlendFactor::VK_BLEND_FACTOR_ONE;
    info_color_blend_att.dstAlphaBlendFactor = VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    info_color_blend_att.alphaBlendOp = VkBlendOp::VK_BLEND_OP_ADD;

    VkPipelineColorBlendStateCreateInfo info_color_blend_state = {};
    info_color_blend_state.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    info_color_blend_state.pNext = nullptr;
    info_color_blend_state.attachmentCount = 1;
    info_color_blend_state.pAttachments = &info_color_blend_att;

    VkPipelineDepthStencilStateCreateInfo info_depth = {};
    info_depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    info_depth.pNext = nullptr;
    info_depth.depthTestEnable = VK_FALSE;
    info_depth.depthWriteEnable = VK_TRUE;
    info_depth.depthBoundsTestEnable = VK_FALSE;
    info_depth.maxDepthBounds = 1.0f;

    info_depth.depthCompareOp = VK_COMPARE_OP_ALWAYS;

    info_depth.stencilTestEnable = VK_TRUE;
    info_depth.back.compareOp = VK_COMPARE_OP_ALWAYS;
    info_depth.back.failOp = VK_STENCIL_OP_KEEP;
    info_depth.back.depthFailOp = VK_STENCIL_OP_KEEP;
    info_depth.back.passOp = VK_STENCIL_OP_KEEP;
    info_depth.back.compareMask = 1;
    info_depth.back.writeMask = 1;
    info_depth.back.reference = 1;
    info_depth.front = info_depth.back;

    VkPipelineViewportStateCreateInfo info_viewport = {};
    info_viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    info_viewport.pNext = nullptr;
    info_viewport.viewportCount = 1;
    info_viewport.scissorCount = 1;
    info_viewport.flags = 0;

    VkPipelineMultisampleStateCreateInfo info_multisample = {};
    info_multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    info_multisample.pNext = nullptr;
    info_multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    info_multisample.flags = 0;

    Rml::Array<VkDynamicState, 3> dynamicStateEnables = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    };

    VkPipelineDynamicStateCreateInfo info_dynamic_state = {};
    info_dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    info_dynamic_state.pNext = nullptr;
    info_dynamic_state.pDynamicStates = dynamicStateEnables.data();
    info_dynamic_state.dynamicStateCount = static_cast<uint32_t>(dynamicStateEnables.size());
    info_dynamic_state.flags = 0;

    Rml::Array<VkPipelineShaderStageCreateInfo, 2> shaders_that_will_be_used_in_pipeline;

    VkPipelineShaderStageCreateInfo info_shader = {};
    info_shader.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info_shader.pNext = nullptr;
    info_shader.pName = "main";
    info_shader.stage = VK_SHADER_STAGE_VERTEX_BIT;
    info_shader.module = m_shaders[static_cast<int>(shader_id_t::Vertex)];

    shaders_that_will_be_used_in_pipeline[0] = info_shader;

    info_shader.module = m_shaders[static_cast<int>(shader_id_t::Fragment_WithTextures)];
    info_shader.stage = VK_SHADER_STAGE_FRAGMENT_BIT;

    shaders_that_will_be_used_in_pipeline[1] = info_shader;

    VkPipelineVertexInputStateCreateInfo info_vertex = {};
    info_vertex.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    info_vertex.pNext = nullptr;
    info_vertex.flags = 0;

    Rml::Array<VkVertexInputAttributeDescription, 3> info_shader_vertex_attributes;
    // describe info about our vertex and what is used in vertex shader as "layout(location = X) in"

    VkVertexInputBindingDescription info_vertex_input_binding = {};
    info_vertex_input_binding.binding = 0;
    info_vertex_input_binding.stride = sizeof(Rml::Vertex);
    info_vertex_input_binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    info_shader_vertex_attributes[0].binding = 0;
    info_shader_vertex_attributes[0].location = 0;
    info_shader_vertex_attributes[0].format = VK_FORMAT_R32G32_SFLOAT;
    info_shader_vertex_attributes[0].offset = offsetof(Rml::Vertex, position);

    info_shader_vertex_attributes[1].binding = 0;
    info_shader_vertex_attributes[1].location = 1;
    info_shader_vertex_attributes[1].format = VK_FORMAT_R8G8B8A8_UNORM;
    info_shader_vertex_attributes[1].offset = offsetof(Rml::Vertex, colour);

    info_shader_vertex_attributes[2].binding = 0;
    info_shader_vertex_attributes[2].location = 2;
    info_shader_vertex_attributes[2].format = VK_FORMAT_R32G32_SFLOAT;
    info_shader_vertex_attributes[2].offset = offsetof(Rml::Vertex, tex_coord);

    info_vertex.pVertexAttributeDescriptions = info_shader_vertex_attributes.data();
    info_vertex.vertexAttributeDescriptionCount = static_cast<uint32_t>(info_shader_vertex_attributes.size());
    info_vertex.pVertexBindingDescriptions = &info_vertex_input_binding;
    info_vertex.vertexBindingDescriptionCount = 1;

    VkPipelineRenderingCreateInfo rendering_info{};
    rendering_info.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering_info.colorAttachmentCount = 1;
    rendering_info.pColorAttachmentFormats = &m_swapchain_format.format;
    rendering_info.depthAttachmentFormat = m_depth_stencil_format;
    rendering_info.stencilAttachmentFormat = (DepthStencilAspectMask() & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 ? m_depth_stencil_format : VK_FORMAT_UNDEFINED;

    VkGraphicsPipelineCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering_info;
    info.pInputAssemblyState = &info_assembly_state;
    info.pRasterizationState = &info_raster_state;
    info.pColorBlendState = &info_color_blend_state;
    info.pMultisampleState = &info_multisample;
    info.pViewportState = &info_viewport;
    info.pDepthStencilState = &info_depth;
    info.pDynamicState = &info_dynamic_state;
    info.stageCount = static_cast<uint32_t>(shaders_that_will_be_used_in_pipeline.size());
    info.pStages = shaders_that_will_be_used_in_pipeline.data();
    info.pVertexInputState = &info_vertex;
    info.layout = m_p_pipeline_layout;
    info.renderPass = VK_NULL_HANDLE;
    info.subpass = 0;

    auto status = vkCreateGraphicsPipelines(m_p_device, m_p_pipeline_cache, 1, &info, nullptr, &m_p_pipeline_with_textures);
    RMLUI_VK_ASSERTMSG(status == VkResult::VK_SUCCESS, "failed to vkCreateGraphicsPipelines");
    if (status != VkResult::VK_SUCCESS)
        return false;

    info_depth.back.passOp = VK_STENCIL_OP_KEEP;
    info_depth.back.failOp = VK_STENCIL_OP_KEEP;
    info_depth.back.depthFailOp = VK_STENCIL_OP_KEEP;
    info_depth.back.compareOp = VK_COMPARE_OP_EQUAL;
    info_depth.back.compareMask = 1;
    info_depth.back.writeMask = 1;
    info_depth.back.reference = 1;
    info_depth.front = info_depth.back;

    status = vkCreateGraphicsPipelines(m_p_device, m_p_pipeline_cache, 1, &info, nullptr,
                                       &m_p_pipeline_stencil_for_regular_geometry_that_applied_to_region_with_textures);
    RMLUI_VK_ASSERTMSG(status == VkResult::VK_SUCCESS, "failed to vkCreateGraphicsPipelines");
    if (status != VkResult::VK_SUCCESS)
        return false;

    info_shader.module = m_shaders[static_cast<int>(shader_id_t::Fragment_WithoutTextures)];
    shaders_that_will_be_used_in_pipeline[1] = info_shader;
    info_depth.back.compareOp = VK_COMPARE_OP_ALWAYS;
    info_depth.back.failOp = VK_STENCIL_OP_KEEP;
    info_depth.back.depthFailOp = VK_STENCIL_OP_KEEP;
    info_depth.back.passOp = VK_STENCIL_OP_KEEP;
    info_depth.back.compareMask = 1;
    info_depth.back.writeMask = 1;
    info_depth.back.reference = 1;
    info_depth.front = info_depth.back;

    status = vkCreateGraphicsPipelines(m_p_device, m_p_pipeline_cache, 1, &info, nullptr, &m_p_pipeline_without_textures);
    RMLUI_VK_ASSERTMSG(status == VkResult::VK_SUCCESS, "failed to vkCreateGraphicsPipelines");
    if (status != VkResult::VK_SUCCESS)
        return false;

    info_depth.back.passOp = VK_STENCIL_OP_KEEP;
    info_depth.back.failOp = VK_STENCIL_OP_KEEP;
    info_depth.back.depthFailOp = VK_STENCIL_OP_KEEP;
    info_depth.back.compareOp = VK_COMPARE_OP_EQUAL;
    info_depth.back.compareMask = 1;
    info_depth.back.writeMask = 1;
    info_depth.back.reference = 1;
    info_depth.front = info_depth.back;

    status = vkCreateGraphicsPipelines(m_p_device, m_p_pipeline_cache, 1, &info, nullptr,
                                       &m_p_pipeline_stencil_for_regular_geometry_that_applied_to_region_without_textures);
    RMLUI_VK_ASSERTMSG(status == VkResult::VK_SUCCESS, "failed to vkCreateGraphicsPipelines");
    if (status != VkResult::VK_SUCCESS)
        return false;

    info_color_blend_att.colorWriteMask = 0x0;
    info_depth.back.passOp = VK_STENCIL_OP_REPLACE;
    info_depth.back.failOp = VK_STENCIL_OP_KEEP;
    info_depth.back.depthFailOp = VK_STENCIL_OP_KEEP;
    info_depth.back.compareOp = VK_COMPARE_OP_ALWAYS;
    info_depth.back.compareMask = 1;
    info_depth.back.writeMask = 1;
    info_depth.back.reference = 1;
    info_depth.front = info_depth.back;

    status = vkCreateGraphicsPipelines(m_p_device, m_p_pipeline_cache, 1, &info, nullptr, &m_p_pipeline_stencil_for_region_where_geometry_will_be_drawn);
    RMLUI_VK_ASSERTMSG(status == VkResult::VK_SUCCESS, "failed to vkCreateGraphicsPipelines");
    if (status != VkResult::VK_SUCCESS)
        return false;

#ifdef RMLUI_VK_DEBUG
    (void)m_debug_name_writer.set(
        VK_OBJECT_TYPE_PIPELINE,
        (uint64_t)m_p_pipeline_stencil_for_region_where_geometry_will_be_drawn,
        "pipeline_stencil for region where geometry will be drawn");
    (void)m_debug_name_writer.set(
        VK_OBJECT_TYPE_PIPELINE,
        (uint64_t)m_p_pipeline_stencil_for_regular_geometry_that_applied_to_region_without_textures,
        "pipeline_stencil_for_regular_geometry_that_applied_to_region_without_textures");
    (void)m_debug_name_writer.set(VK_OBJECT_TYPE_PIPELINE,
                                  (uint64_t)m_p_pipeline_without_textures,
                                  "pipeline_without_textures");
    (void)m_debug_name_writer.set(
        VK_OBJECT_TYPE_PIPELINE,
        (uint64_t)m_p_pipeline_stencil_for_regular_geometry_that_applied_to_region_with_textures,
        "pipeline_stencil_for_regular_geometry_that_applied_to_region_with_textures");
    (void)m_debug_name_writer.set(VK_OBJECT_TYPE_PIPELINE,
                                  (uint64_t)m_p_pipeline_with_textures,
                                  "pipeline_with_textures");
#endif
    return true;
}

void RenderInterface_VK::UpdateViewportState(const VkExtent2D& real_render_image_size) noexcept {
    m_viewport.height = static_cast<float>(real_render_image_size.height);
    m_viewport.width = static_cast<float>(real_render_image_size.width);
    m_viewport.minDepth = 0.0f;
    m_viewport.maxDepth = 1.0f;
    m_viewport.x = 0.0f;
    m_viewport.y = 0.0f;

    m_scissor.extent.width = real_render_image_size.width;
    m_scissor.extent.height = real_render_image_size.height;
    m_scissor.offset.x = 0;
    m_scissor.offset.y = 0;

    m_scissor_original = m_scissor;

    m_projection = Rml::Matrix4f::ProjectOrtho(0.0f, static_cast<float>(m_width), static_cast<float>(m_height), 0.0f, -10000, 10000);

    // https://matthewwellings.com/blog/the-new-vulkan-coordinate-system/
    Rml::Matrix4f correction_matrix;
    correction_matrix.SetColumns(Rml::Vector4f(1.0f, 0.0f, 0.0f, 0.0f), Rml::Vector4f(0.0f, -1.0f, 0.0f, 0.0f), Rml::Vector4f(0.0f, 0.0f, 0.5f, 0.0f),
                                 Rml::Vector4f(0.0f, 0.0f, 0.5f, 1.0f));

    m_projection = correction_matrix * m_projection;

    SetTransform(nullptr);
}

RenderInterface_VK::buffer_data_t RenderInterface_VK::CreateResource_StagingBuffer(VkDeviceSize size, VkBufferUsageFlags flags) noexcept {
    VkBufferCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.pNext = nullptr;
    info.size = size;
    info.usage = flags;

    VmaAllocationCreateInfo info_allocation = {};
    info_allocation.usage = VMA_MEMORY_USAGE_CPU_ONLY;

    VkBuffer p_buffer = nullptr;
    VmaAllocation p_allocation = nullptr;
    VmaAllocationInfo info_stats = {};

    VkResult status = vmaCreateBuffer(m_p_allocator, &info, &info_allocation, &p_buffer, &p_allocation, &info_stats);
    RMLUI_VK_ASSERTMSG(status == VkResult::VK_SUCCESS, "failed to vmaCreateBuffer");
    if (status == VkResult::VK_SUCCESS && p_allocation != VK_NULL_HANDLE) {
        vmaSetAllocationName(m_p_allocator, p_allocation, "RmlUi staging buffer");
    }

#ifdef RMLUI_VK_DEBUG
    Rml::Log::Message(Rml::Log::LT_DEBUG, "Allocated buffer [%s]", FormatByteSize(info_stats.size).c_str());
#endif

    buffer_data_t result = {};
    result.m_p_vk_buffer = p_buffer;
    result.m_p_vma_allocation = p_allocation;

    return result;
}

void RenderInterface_VK::DestroyResource_StagingBuffer(const buffer_data_t& data) noexcept {
    if (m_p_allocator) {
        if (data.m_p_vk_buffer && data.m_p_vma_allocation) {
            vmaDestroyBuffer(m_p_allocator, data.m_p_vk_buffer, data.m_p_vma_allocation);
        }
    }
}

void RenderInterface_VK::Destroy_Textures() noexcept {
    for (auto& textures : m_pending_for_deletion_textures_by_frames) {
        for (texture_data_t* p_data : textures) {
            UnregisterLiveTexture(p_data);
            Destroy_Texture(*p_data);
            delete p_data;
        }

        textures.clear();
    }
}

void RenderInterface_VK::Destroy_LiveTextures() noexcept {
    auto live_textures = std::move(m_live_textures);
    m_live_textures.clear();
    m_preview_textures_by_source.clear();

    for (texture_data_t* texture : live_textures) {
        if (!texture)
            continue;
        Destroy_Texture(*texture);
        delete texture;
    }
}

void RenderInterface_VK::RegisterLiveTexture(texture_data_t* texture) {
    if (texture)
        m_live_textures.insert(texture);
}

void RenderInterface_VK::UnregisterLiveTexture(texture_data_t* texture) {
    if (texture) {
        const auto it = m_preview_textures_by_source.find(texture->m_preview_source);
        if (it != m_preview_textures_by_source.end() && it->second == texture)
            m_preview_textures_by_source.erase(it);
        m_live_textures.erase(texture);
    }
}

uint32_t RenderInterface_VK::ActiveResourceSlot() const noexcept {
    return m_resource_slot % kSwapchainBackBufferCount;
}

void RenderInterface_VK::FreeTransientShaderAllocations(const uint32_t resource_slot) noexcept {
    auto& allocations = m_transient_shader_allocations_by_frame[resource_slot % kSwapchainBackBufferCount];
    for (auto allocation : allocations)
        m_memory_pool.Free_Allocation(allocation);
    allocations.clear();
}

void RenderInterface_VK::FreeAllTransientShaderAllocations() noexcept {
    for (uint32_t slot = 0; slot < kSwapchainBackBufferCount; ++slot)
        FreeTransientShaderAllocations(slot);
}

void RenderInterface_VK::Destroy_Geometries() noexcept {
    if (m_frosted_glass_quad_geometry) {
        ReleaseGeometry(m_frosted_glass_quad_geometry);
        m_frosted_glass_quad_geometry = {};
    }
    if (m_texture_quad_geometry) {
        ReleaseGeometry(m_texture_quad_geometry);
        m_texture_quad_geometry = {};
    }
    FreeAllTransientShaderAllocations();
    for (uint32_t slot = 0; slot < kSwapchainBackBufferCount; ++slot)
        Update_PendingForDeletion_Geometries(slot);
    m_memory_pool.Shutdown();
}

void RenderInterface_VK::Destroy_Texture(const texture_data_t& texture) noexcept {
    RMLUI_VK_ASSERTMSG(m_p_allocator, "you must have initialized VmaAllocator");
    RMLUI_VK_ASSERTMSG(m_p_device, "you must have initialized VkDevice");

    if (VkDescriptorSet p_set = texture.m_p_vk_descriptor_set; p_set)
        m_manager_descriptors.Free_Descriptors(m_p_device, &p_set);

    if (texture.m_p_vma_allocation) {
        if (!texture.m_vram_scope.empty() && !texture.m_vram_label.empty())
            RecordRmlUiVram(texture.m_vram_scope, texture.m_vram_label, 0);
        m_image_barriers.forgetImage(texture.m_p_vk_image, texture.m_barrier_generation);
        if (texture.m_p_vk_image_view)
            vkDestroyImageView(m_p_device, texture.m_p_vk_image_view, nullptr);
        vmaDestroyImage(m_p_allocator, texture.m_p_vk_image, texture.m_p_vma_allocation);
    }
}

void RenderInterface_VK::Destroy_Pipelines() noexcept {
    RMLUI_VK_ASSERTMSG(m_p_device, "must exist here");

    vkDestroyPipeline(m_p_device, m_p_pipeline_with_textures, nullptr);
    vkDestroyPipeline(m_p_device, m_p_pipeline_without_textures, nullptr);
    vkDestroyPipeline(m_p_device, m_p_pipeline_stencil_for_region_where_geometry_will_be_drawn, nullptr);
    vkDestroyPipeline(m_p_device, m_p_pipeline_stencil_for_regular_geometry_that_applied_to_region_with_textures, nullptr);
    vkDestroyPipeline(m_p_device, m_p_pipeline_stencil_for_regular_geometry_that_applied_to_region_without_textures, nullptr);
}

void RenderInterface_VK::DestroySamplers() noexcept {
    RMLUI_VK_ASSERTMSG(m_p_device, "must exist here");
    if (m_p_sampler_linear != VK_NULL_HANDLE)
        vkDestroySampler(m_p_device, m_p_sampler_linear, nullptr);
    if (m_p_sampler_nearest != VK_NULL_HANDLE)
        vkDestroySampler(m_p_device, m_p_sampler_nearest, nullptr);
    m_p_sampler_linear = VK_NULL_HANDLE;
    m_p_sampler_nearest = VK_NULL_HANDLE;
}

VkImageAspectFlags RenderInterface_VK::DepthStencilAspectMask() const noexcept {
    switch (m_depth_stencil_format) {
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT: return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    default: return VK_IMAGE_ASPECT_DEPTH_BIT;
    }
}

bool RenderInterface_VK::CreateFrostedGlassTexture(texture_data_t& texture,
                                                   const int width,
                                                   const int height,
                                                   const std::string_view label) {
    if (!m_p_allocator || width <= 0 || height <= 0)
        return false;

    VkImageCreateInfo image_info{};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = m_swapchain_format.format;
    image_info.extent = {static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocation_info{};
    allocation_info.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    VmaAllocationInfo allocation_stats{};
    const VkResult image_status = vmaCreateImage(m_p_allocator,
                                                 &image_info,
                                                 &allocation_info,
                                                 &texture.m_p_vk_image,
                                                 &texture.m_p_vma_allocation,
                                                 &allocation_stats);
    if (image_status != VK_SUCCESS) {
        Rml::Log::Message(Rml::Log::LT_WARNING,
                          "[Vulkan] Failed to allocate frosted glass texture '%.*s' (%d).",
                          static_cast<int>(label.size()), label.data(), static_cast<int>(image_status));
        texture = {};
        return false;
    }

    texture.m_width = width;
    texture.m_height = height;
    texture.m_p_vk_sampler = m_p_sampler_linear;
    texture.m_barrier_generation = ++m_image_barrier_generation;
    texture.m_vram_scope = "vulkan.rmlui.frosted_glass";
    texture.m_vram_label = TextureVramLabel("backdrop", label, width, height, &texture);
    texture.m_vram_allocation_size = allocation_stats.size;
    RecordRmlUiVram(texture.m_vram_scope, texture.m_vram_label,
                    texture.m_vram_allocation_size);

    const std::string image_name = std::format("rmlui.frosted_glass.{}.image", label);
    (void)m_debug_name_writer.set(VK_OBJECT_TYPE_IMAGE,
                                  (uint64_t)texture.m_p_vk_image,
                                  image_name.c_str());
    vmaSetAllocationName(m_p_allocator, texture.m_p_vma_allocation, image_name.c_str());

    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = texture.m_p_vk_image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = m_swapchain_format.format;
    view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    view_info.subresourceRange.baseMipLevel = 0;
    view_info.subresourceRange.levelCount = 1;
    view_info.subresourceRange.baseArrayLayer = 0;
    view_info.subresourceRange.layerCount = 1;
    const VkResult view_status = vkCreateImageView(m_p_device,
                                                   &view_info,
                                                   nullptr,
                                                   &texture.m_p_vk_image_view);
    if (view_status != VK_SUCCESS) {
        Rml::Log::Message(Rml::Log::LT_WARNING,
                          "[Vulkan] Failed to create frosted glass texture view '%.*s' (%d).",
                          static_cast<int>(label.size()), label.data(), static_cast<int>(view_status));
        Destroy_Texture(texture);
        texture = {};
        return false;
    }
    const std::string view_name = std::format("rmlui.frosted_glass.{}.view", label);
    (void)m_debug_name_writer.set(VK_OBJECT_TYPE_IMAGE_VIEW,
                                  (uint64_t)texture.m_p_vk_image_view,
                                  view_name.c_str());
    return true;
}

void RenderInterface_VK::DestroyFrostedGlassBackdrop(const bool deferred) noexcept {
    const auto release = [this, deferred](texture_data_t& texture) {
        if (!texture.m_p_vk_image)
            return;
        if (deferred)
            QueueTextureForDeferredDeletion(new texture_data_t(texture));
        else
            Destroy_Texture(texture);
        texture = {};
    };
    release(m_frosted_glass_backdrop.primary);
    release(m_frosted_glass_backdrop.secondary);
    m_frosted_glass_backdrop = {};
}

bool RenderInterface_VK::EnsureFrostedGlassBackdrop() {
    if (!m_frosted_glass_blit_supported || m_width <= 0 || m_height <= 0)
        return false;

    const int primary_width = std::max(1, m_width / 4);
    const int primary_height = std::max(1, m_height / 4);
    const int secondary_width = std::max(1, m_width / 8);
    const int secondary_height = std::max(1, m_height / 8);
    const bool size_matches =
        m_frosted_glass_backdrop.primary.m_p_vk_image &&
        m_frosted_glass_backdrop.secondary.m_p_vk_image &&
        m_frosted_glass_backdrop.primary_width == primary_width &&
        m_frosted_glass_backdrop.primary_height == primary_height &&
        m_frosted_glass_backdrop.secondary_width == secondary_width &&
        m_frosted_glass_backdrop.secondary_height == secondary_height;
    if (size_matches)
        return true;

    DestroyFrostedGlassBackdrop(true);
    if (!CreateFrostedGlassTexture(m_frosted_glass_backdrop.primary,
                                   primary_width, primary_height, "primary") ||
        !CreateFrostedGlassTexture(m_frosted_glass_backdrop.secondary,
                                   secondary_width, secondary_height, "secondary")) {
        DestroyFrostedGlassBackdrop(true);
        m_frosted_glass_blit_supported = false;
        return false;
    }
    m_frosted_glass_backdrop.primary_width = primary_width;
    m_frosted_glass_backdrop.primary_height = primary_height;
    m_frosted_glass_backdrop.secondary_width = secondary_width;
    m_frosted_glass_backdrop.secondary_height = secondary_height;
    return true;
}

void RenderInterface_VK::EnsureRenderLayer(Rml::LayerHandle layer_handle) {
    if (layer_handle == 0)
        return;
    if (m_width <= 0 || m_height <= 0)
        return;

    const size_t index = static_cast<size_t>(layer_handle - 1);
    if (index >= m_render_layers.size())
        m_render_layers.resize(index + 1);

    render_layer_t& layer = m_render_layers[index];
    const bool has_color = layer.m_color.m_p_vk_image_view != VK_NULL_HANDLE;
    const bool has_depth_stencil = layer.m_depth_stencil.m_p_vk_image_view != VK_NULL_HANDLE;
    if ((has_color || has_depth_stencil) &&
        (!has_color || !has_depth_stencil || layer.width != m_width || layer.height != m_height))
        DestroyRenderLayer(layer);

    if (layer.m_color.m_p_vk_image_view && layer.m_depth_stencil.m_p_vk_image_view)
        return;

    VkExtent3D extent{};
    extent.width = static_cast<uint32_t>(m_width);
    extent.height = static_cast<uint32_t>(m_height);
    extent.depth = 1;

    VkImageCreateInfo color_info{};
    color_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    color_info.imageType = VK_IMAGE_TYPE_2D;
    color_info.format = m_swapchain_format.format;
    color_info.extent = extent;
    color_info.mipLevels = 1;
    color_info.arrayLayers = 1;
    color_info.samples = VK_SAMPLE_COUNT_1_BIT;
    color_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    color_info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    color_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocation_info{};
    allocation_info.usage = VMA_MEMORY_USAGE_GPU_ONLY;

    VmaAllocationInfo color_allocation_stats{};
    VkResult status = vmaCreateImage(m_p_allocator, &color_info, &allocation_info, &layer.m_color.m_p_vk_image,
                                     &layer.m_color.m_p_vma_allocation, &color_allocation_stats);
    RMLUI_VK_ASSERTMSG(status == VK_SUCCESS, "failed to create RmlUi Vulkan layer color image");
    const std::string color_image_name = std::format("rmlui.layer[{}].color.image", index);
    (void)m_debug_name_writer.set(VK_OBJECT_TYPE_IMAGE,
                                  (uint64_t)layer.m_color.m_p_vk_image,
                                  color_image_name.c_str());
    vmaSetAllocationName(m_p_allocator,
                         layer.m_color.m_p_vma_allocation,
                         color_image_name.c_str());
    layer.m_color.m_vram_scope = "vulkan.rmlui.render_layer";
    layer.m_color.m_vram_label = TextureVramLabel("layer_color", "rmlui", m_width, m_height, &layer.m_color);
    layer.m_color.m_vram_allocation_size = color_allocation_stats.size;
    RecordRmlUiVram(layer.m_color.m_vram_scope,
                    layer.m_color.m_vram_label,
                    layer.m_color.m_vram_allocation_size);

    VkImageViewCreateInfo color_view_info{};
    color_view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    color_view_info.image = layer.m_color.m_p_vk_image;
    color_view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    color_view_info.format = m_swapchain_format.format;
    color_view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    color_view_info.subresourceRange.baseMipLevel = 0;
    color_view_info.subresourceRange.levelCount = 1;
    color_view_info.subresourceRange.baseArrayLayer = 0;
    color_view_info.subresourceRange.layerCount = 1;
    status = vkCreateImageView(m_p_device, &color_view_info, nullptr, &layer.m_color.m_p_vk_image_view);
    RMLUI_VK_ASSERTMSG(status == VK_SUCCESS, "failed to create RmlUi Vulkan layer color image view");
    const std::string color_view_name = std::format("rmlui.layer[{}].color.view", index);
    (void)m_debug_name_writer.set(VK_OBJECT_TYPE_IMAGE_VIEW,
                                  (uint64_t)layer.m_color.m_p_vk_image_view,
                                  color_view_name.c_str());
    layer.m_color.m_p_vk_sampler = m_p_sampler_linear;
    layer.m_color_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    layer.m_color.m_barrier_generation = ++m_image_barrier_generation;

    VkImageCreateInfo depth_info{};
    depth_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    depth_info.imageType = VK_IMAGE_TYPE_2D;
    depth_info.format = m_depth_stencil_format;
    depth_info.extent = extent;
    depth_info.mipLevels = 1;
    depth_info.arrayLayers = 1;
    depth_info.samples = VK_SAMPLE_COUNT_1_BIT;
    depth_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    depth_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    depth_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationInfo depth_allocation_stats{};
    status = vmaCreateImage(m_p_allocator, &depth_info, &allocation_info, &layer.m_depth_stencil.m_p_vk_image,
                            &layer.m_depth_stencil.m_p_vma_allocation, &depth_allocation_stats);
    RMLUI_VK_ASSERTMSG(status == VK_SUCCESS, "failed to create RmlUi Vulkan layer depth/stencil image");
    const std::string depth_image_name = std::format("rmlui.layer[{}].depth-stencil.image", index);
    (void)m_debug_name_writer.set(VK_OBJECT_TYPE_IMAGE,
                                  (uint64_t)layer.m_depth_stencil.m_p_vk_image,
                                  depth_image_name.c_str());
    vmaSetAllocationName(m_p_allocator,
                         layer.m_depth_stencil.m_p_vma_allocation,
                         depth_image_name.c_str());
    layer.m_depth_stencil.m_vram_scope = "vulkan.rmlui.render_layer";
    layer.m_depth_stencil.m_vram_label = TextureVramLabel("layer_depth", "rmlui", m_width, m_height, &layer.m_depth_stencil);
    layer.m_depth_stencil.m_vram_allocation_size = depth_allocation_stats.size;
    RecordRmlUiVram(layer.m_depth_stencil.m_vram_scope,
                    layer.m_depth_stencil.m_vram_label,
                    layer.m_depth_stencil.m_vram_allocation_size);

    VkImageViewCreateInfo depth_view_info{};
    depth_view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    depth_view_info.image = layer.m_depth_stencil.m_p_vk_image;
    depth_view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    depth_view_info.format = m_depth_stencil_format;
    depth_view_info.subresourceRange.aspectMask = DepthStencilAspectMask();
    depth_view_info.subresourceRange.baseMipLevel = 0;
    depth_view_info.subresourceRange.levelCount = 1;
    depth_view_info.subresourceRange.baseArrayLayer = 0;
    depth_view_info.subresourceRange.layerCount = 1;
    status = vkCreateImageView(m_p_device, &depth_view_info, nullptr, &layer.m_depth_stencil.m_p_vk_image_view);
    RMLUI_VK_ASSERTMSG(status == VK_SUCCESS, "failed to create RmlUi Vulkan layer depth/stencil image view");
    const std::string depth_view_name = std::format("rmlui.layer[{}].depth-stencil.view", index);
    (void)m_debug_name_writer.set(VK_OBJECT_TYPE_IMAGE_VIEW,
                                  (uint64_t)layer.m_depth_stencil.m_p_vk_image_view,
                                  depth_view_name.c_str());
    layer.m_depth_stencil_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    layer.m_depth_stencil.m_barrier_generation = ++m_image_barrier_generation;
    layer.width = m_width;
    layer.height = m_height;
}

RenderInterface_VK::render_layer_t* RenderInterface_VK::GetRenderLayer(Rml::LayerHandle layer_handle) {
    if (layer_handle == 0)
        return nullptr;
    const size_t index = static_cast<size_t>(layer_handle - 1);
    return index < m_render_layers.size() ? &m_render_layers[index] : nullptr;
}

const RenderInterface_VK::render_layer_t* RenderInterface_VK::GetRenderLayer(Rml::LayerHandle layer_handle) const {
    if (layer_handle == 0)
        return nullptr;
    const size_t index = static_cast<size_t>(layer_handle - 1);
    return index < m_render_layers.size() ? &m_render_layers[index] : nullptr;
}

void RenderInterface_VK::TransitionImageLayout(VkImage image, std::uint64_t generation, VkImageAspectFlags aspect_mask, VkImageLayout old_layout, VkImageLayout new_layout) {
    if (!m_p_current_command_buffer || !image || old_layout == new_layout)
        return;

    m_image_barriers.registerImage(image, generation, aspect_mask, old_layout);
    m_image_barriers.transitionImage(m_p_current_command_buffer, image, generation, aspect_mask, new_layout);
}

RenderInterface_VK::frame_state_t RenderInterface_VK::CaptureFrameState() const {
    frame_state_t state;
    state.context_offset = m_context_offset;
    state.context_transform = m_context_transform;
    state.context_clip_enabled = m_context_clip_enabled;
    state.context_clip_scissor = m_context_clip_scissor;
    state.cache_capture_active = m_cache_capture_active;
    state.cache_capture_render_area = m_cache_capture_render_area;
    state.scissor_specified = m_is_use_scissor_specified;
    state.scissor_region = m_scissor_region;
    state.scissor = m_scissor;
    state.scissor_requested = m_scissor_requested;
    return state;
}

void RenderInterface_VK::RestoreFrameState(const frame_state_t& state) {
    m_context_offset = state.context_offset;
    m_context_transform = state.context_transform;
    m_context_clip_enabled = state.context_clip_enabled;
    m_context_clip_scissor = state.context_clip_scissor;
    m_cache_capture_active = state.cache_capture_active;
    m_cache_capture_render_area = state.cache_capture_render_area;
    m_is_use_scissor_specified = state.scissor_specified;
    m_scissor_region = state.scissor_region;
    m_scissor = state.scissor;
    m_scissor_requested = state.scissor_requested;
    ApplyTransformState();
}

void RenderInterface_VK::EnterLayerFrame() {
    m_context_offset = Rml::Vector2f(0.0f, 0.0f);
    m_context_transform = Rml::Matrix4f::Identity();
    m_context_clip_enabled = false;
    m_context_clip_scissor = {};
    m_cache_capture_active = false;
    m_cache_capture_render_area = {};
    if (m_is_use_scissor_specified)
        ComputeScissorForRegion(m_scissor_region);
    ApplyTransformState();
}

void RenderInterface_VK::ResetDynamicRenderState() {
    if (!m_p_current_command_buffer)
        return;
    vkCmdSetViewport(m_p_current_command_buffer, 0, 1, &m_viewport);
    VkRect2D scissor = m_is_use_scissor_specified ? m_scissor : ContextClipScissor();
    scissor = ClampToCacheCaptureArea(IntersectContextClip(scissor));
    vkCmdSetScissor(m_p_current_command_buffer, 0, 1, &scissor);
    vkCmdSetStencilReference(m_p_current_command_buffer, VK_STENCIL_FACE_FRONT_AND_BACK, 1);
}

void RenderInterface_VK::BeginLayerRendering(Rml::LayerHandle layer_handle, bool clear) {
    EnsureRenderLayer(layer_handle);

    render_layer_t* layer = GetRenderLayer(layer_handle);
    if (!layer || !layer->m_color.m_p_vk_image_view || !layer->m_depth_stencil.m_p_vk_image_view)
        return;
    if (layer->width <= 0 || layer->height <= 0)
        return;

    TransitionImageLayout(layer->m_color.m_p_vk_image, layer->m_color.m_barrier_generation, VK_IMAGE_ASPECT_COLOR_BIT, layer->m_color_layout,
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    layer->m_color_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    TransitionImageLayout(layer->m_depth_stencil.m_p_vk_image, layer->m_depth_stencil.m_barrier_generation, DepthStencilAspectMask(), layer->m_depth_stencil_layout,
                          VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    layer->m_depth_stencil_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkClearValue color_clear{};
    color_clear.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
    VkClearValue depth_clear{};
    depth_clear.depthStencil = {1.0f, 0};

    VkRenderingAttachmentInfo color_attachment{};
    color_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color_attachment.imageView = layer->m_color.m_p_vk_image_view;
    color_attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color_attachment.loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    color_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color_attachment.clearValue = color_clear;

    VkRenderingAttachmentInfo depth_attachment{};
    depth_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depth_attachment.imageView = layer->m_depth_stencil.m_p_vk_image_view;
    depth_attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depth_attachment.loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth_attachment.clearValue = depth_clear;

    // Full-layer default; during cache capture, restrict renderArea so loadOp CLEAR
    // only touches the panel region (scissors are clamped to the same rect).
    VkRect2D render_area{};
    render_area.offset = {0, 0};
    render_area.extent = {static_cast<uint32_t>(layer->width), static_cast<uint32_t>(layer->height)};
    if (m_cache_capture_active) {
        render_area = ClampToCacheCaptureArea(render_area);
        // Empty capture area would make begin-rendering illegal; fall back to full layer.
        if (render_area.extent.width == 0 || render_area.extent.height == 0) {
            render_area.offset = {0, 0};
            render_area.extent = {static_cast<uint32_t>(layer->width),
                                  static_cast<uint32_t>(layer->height)};
        }
    }

    VkRenderingInfo rendering_info{};
    rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering_info.renderArea = render_area;
    rendering_info.layerCount = 1;
    rendering_info.colorAttachmentCount = 1;
    rendering_info.pColorAttachments = &color_attachment;
    rendering_info.pDepthAttachment = &depth_attachment;
    rendering_info.pStencilAttachment = (DepthStencilAspectMask() & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 ? &depth_attachment : nullptr;
    vkCmdBeginRendering(m_p_current_command_buffer, &rendering_info);

    m_active_render_target = active_render_target_t::Layer;
    m_active_layer = layer_handle;
    ResetDynamicRenderState();
}

void RenderInterface_VK::BeginSwapchainRendering(VkAttachmentLoadOp color_load_op, VkAttachmentLoadOp depth_load_op) {
    if (!m_p_current_command_buffer)
        return;

    VkImageView color_view = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    if (m_external_context) {
        color_view = m_external_swapchain_image_view;
        depth_view = m_external_depth_stencil_image_view;
        if (m_external_swapchain_image != VK_NULL_HANDLE && m_external_swapchain_layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
            TransitionImageLayout(m_external_swapchain_image,
                                  m_external_swapchain_barrier_generation,
                                  VK_IMAGE_ASPECT_COLOR_BIT,
                                  m_external_swapchain_layout,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            m_external_swapchain_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
    }

    if (!color_view || !depth_view)
        return;

    VkClearValue color_clear{};
    color_clear.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkClearValue depth_clear{};
    depth_clear.depthStencil = {1.0f, 0};

    VkRenderingAttachmentInfo color_attachment{};
    color_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color_attachment.imageView = color_view;
    color_attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color_attachment.loadOp = color_load_op;
    color_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color_attachment.clearValue = color_clear;

    VkRenderingAttachmentInfo depth_attachment{};
    depth_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depth_attachment.imageView = depth_view;
    depth_attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depth_attachment.loadOp = depth_load_op;
    depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth_attachment.clearValue = depth_clear;

    VkRenderingInfo rendering_info{};
    rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering_info.renderArea.offset = {0, 0};
    rendering_info.renderArea.extent = {static_cast<uint32_t>(m_width), static_cast<uint32_t>(m_height)};
    rendering_info.layerCount = 1;
    rendering_info.colorAttachmentCount = 1;
    rendering_info.pColorAttachments = &color_attachment;
    rendering_info.pDepthAttachment = &depth_attachment;
    rendering_info.pStencilAttachment = (DepthStencilAspectMask() & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 ? &depth_attachment : nullptr;
    vkCmdBeginRendering(m_p_current_command_buffer, &rendering_info);

    m_active_render_target = active_render_target_t::Swapchain;
    m_active_layer = {};
    ResetDynamicRenderState();
}

void RenderInterface_VK::EndActiveRendering() {
    if (!m_p_current_command_buffer || m_active_render_target == active_render_target_t::None)
        return;
    vkCmdEndRendering(m_p_current_command_buffer);
    m_active_render_target = active_render_target_t::None;
    m_active_layer = {};
}

bool RenderInterface_VK::CopySwapchainToLayer(Rml::LayerHandle destination) {
    if (!m_external_context || !m_external_swapchain_image || destination == 0)
        return false;

    EnsureRenderLayer(destination);

    render_layer_t* destination_layer = GetRenderLayer(destination);
    if (!destination_layer || !destination_layer->m_color.m_p_vk_image)
        return false;
    if (destination_layer->width <= 0 || destination_layer->height <= 0)
        return false;

    EndActiveRendering();

    TransitionImageLayout(m_external_swapchain_image, m_external_swapchain_barrier_generation, VK_IMAGE_ASPECT_COLOR_BIT, m_external_swapchain_layout,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    m_external_swapchain_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    TransitionImageLayout(destination_layer->m_color.m_p_vk_image, destination_layer->m_color.m_barrier_generation, VK_IMAGE_ASPECT_COLOR_BIT, destination_layer->m_color_layout,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    destination_layer->m_color_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    VkImageCopy copy_region{};
    copy_region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    copy_region.srcSubresource.mipLevel = 0;
    copy_region.srcSubresource.baseArrayLayer = 0;
    copy_region.srcSubresource.layerCount = 1;
    copy_region.dstSubresource = copy_region.srcSubresource;
    copy_region.extent = {static_cast<uint32_t>(destination_layer->width),
                          static_cast<uint32_t>(destination_layer->height),
                          1};

    vkCmdCopyImage(m_p_current_command_buffer, m_external_swapchain_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   destination_layer->m_color.m_p_vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

    TransitionImageLayout(m_external_swapchain_image, m_external_swapchain_barrier_generation, VK_IMAGE_ASPECT_COLOR_BIT, m_external_swapchain_layout,
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    m_external_swapchain_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    TransitionImageLayout(destination_layer->m_color.m_p_vk_image, destination_layer->m_color.m_barrier_generation, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    destination_layer->m_color_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    BeginLayerRendering(destination, false);
    return true;
}

void RenderInterface_VK::RenderFullscreenTexture(texture_data_t& texture, Rml::BlendMode blend_mode) {
    (void)blend_mode;
    RenderTextureQuad(reinterpret_cast<Rml::TextureHandle>(&texture),
                      0.0f, 0.0f, static_cast<float>(m_width), static_cast<float>(m_height));
}

void RenderInterface_VK::DestroyRenderLayer(render_layer_t& layer) noexcept {
    if (layer.m_color.m_p_vma_allocation)
        QueueTextureForDeferredDeletion(new texture_data_t(layer.m_color));
    if (layer.m_depth_stencil.m_p_vma_allocation)
        QueueTextureForDeferredDeletion(new texture_data_t(layer.m_depth_stencil));
    layer = {};
}

void RenderInterface_VK::DestroyRenderLayers() noexcept {
    for (render_layer_t& layer : m_render_layers)
        DestroyRenderLayer(layer);
    m_render_layers.clear();
    m_render_layer_stack_size = 0;
    m_active_layer = {};
}

void RenderInterface_VK::Update_PendingForDeletion_Textures_By_Frame(const uint32_t resource_slot) noexcept {
    auto& textures_for_previous_frame = m_pending_for_deletion_textures_by_frames[resource_slot % kSwapchainBackBufferCount];

    for (texture_data_t* p_data : textures_for_previous_frame) {
        Destroy_Texture(*p_data);
        delete p_data;
    }

    textures_for_previous_frame.clear();
}

void RenderInterface_VK::Update_PendingForDeletion_Geometries(const uint32_t resource_slot) noexcept {
    auto& geometries = m_pending_for_deletion_geometries_by_frame[resource_slot % kSwapchainBackBufferCount];
    for (geometry_handle_t* p_geometry_handle : geometries) {
        m_memory_pool.Free_GeometryHandle(p_geometry_handle);
        delete p_geometry_handle;
    }

    geometries.clear();
}

RenderInterface_VK::MemoryPool::MemoryPool() : m_memory_total_size{},
                                               m_device_min_uniform_alignment{},
                                               m_p_data{},
                                               m_p_buffer{},
                                               m_p_buffer_alloc{},
                                               m_p_device{},
                                               m_p_vk_allocator{},
                                               m_p_block{} {}

RenderInterface_VK::MemoryPool::~MemoryPool() {}

bool RenderInterface_VK::MemoryPool::Initialize(VkDeviceSize byte_size, VkDeviceSize device_min_uniform_alignment, VmaAllocator p_allocator,
                                                VkDevice p_device) noexcept {
    RMLUI_VK_ASSERTMSG(byte_size > 0, "size must be valid");
    RMLUI_VK_ASSERTMSG(device_min_uniform_alignment > 0, "uniform alignment must be valid");
    RMLUI_VK_ASSERTMSG(p_device, "you must pass a valid VkDevice");
    RMLUI_VK_ASSERTMSG(p_allocator, "you must pass a valid VmaAllocator");

    m_p_device = p_device;
    m_p_vk_allocator = p_allocator;
    m_device_min_uniform_alignment = device_min_uniform_alignment;

#ifdef RMLUI_VK_DEBUG
    Rml::Log::Message(Rml::Log::LT_DEBUG, "[Vulkan][Debug] the alignment for uniform buffer is: %zu", m_device_min_uniform_alignment);
#endif

    m_memory_total_size = AlignUp<VkDeviceSize>(static_cast<VkDeviceSize>(byte_size), m_device_min_uniform_alignment);

    VkBufferCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    info.size = m_memory_total_size;

    VmaAllocationCreateInfo info_alloc = {};

    auto p_commentary = "our pool buffer that manages all memory in vulkan (dynamic)";

    info_alloc.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
    info_alloc.flags = VMA_ALLOCATION_CREATE_USER_DATA_COPY_STRING_BIT;
    info_alloc.pUserData = const_cast<char*>(p_commentary);

    VmaAllocationInfo info_stats = {};

    auto status = vmaCreateBuffer(m_p_vk_allocator, &info, &info_alloc, &m_p_buffer, &m_p_buffer_alloc, &info_stats);

    if (status != VK_SUCCESS)
        return false;
    if (m_p_buffer_alloc != VK_NULL_HANDLE) {
        vmaSetAllocationName(m_p_vk_allocator,
                             m_p_buffer_alloc,
                             "RmlUi geometry memory pool");
        RecordRmlUiVram("vulkan.rmlui.geometry_pool",
                        std::format("vertex_index_uniform@{}", static_cast<const void*>(this)),
                        info_stats.size);
    }

    VmaVirtualBlockCreateInfo info_virtual_block = {};
    info_virtual_block.size = m_memory_total_size;

    status = vmaCreateVirtualBlock(&info_virtual_block, &m_p_block);

    if (status != VK_SUCCESS) {
        Shutdown();
        return false;
    }

#ifdef RMLUI_VK_DEBUG
    Rml::Log::Message(Rml::Log::LT_DEBUG, "[Vulkan][Debug] Allocated memory pool [%s]", FormatByteSize(info_stats.size).c_str());
#endif

    status = vmaMapMemory(m_p_vk_allocator, m_p_buffer_alloc, (void**)&m_p_data);

    if (status != VK_SUCCESS) {
        Shutdown();
        return false;
    }
    return true;
}

void RenderInterface_VK::MemoryPool::Shutdown() noexcept {
    RMLUI_VK_ASSERTMSG(m_p_vk_allocator, "you must have a valid VmaAllocator");
    RMLUI_VK_ASSERTMSG(m_p_buffer, "you must allocate VkBuffer for deleting");
    RMLUI_VK_ASSERTMSG(m_p_buffer_alloc, "you must allocate VmaAllocation for deleting");

#ifdef RMLUI_VK_DEBUG
    Rml::Log::Message(Rml::Log::LT_DEBUG, "[Vulkan][Debug] Destroyed memory pool [%s]", FormatByteSize(m_memory_total_size).c_str());
#endif

    if (m_overflow) {
        m_overflow->Shutdown();
        m_overflow.reset();
    }
    if (m_p_data)
        vmaUnmapMemory(m_p_vk_allocator, m_p_buffer_alloc);
    if (m_p_block)
        vmaDestroyVirtualBlock(m_p_block);
    RecordRmlUiVram("vulkan.rmlui.geometry_pool", std::format("vertex_index_uniform@{}", static_cast<const void*>(this)), 0);
    if (m_p_buffer)
        vmaDestroyBuffer(m_p_vk_allocator, m_p_buffer, m_p_buffer_alloc);
    m_p_data = nullptr;
    m_p_block = VK_NULL_HANDLE;
    m_p_buffer = VK_NULL_HANDLE;
    m_p_buffer_alloc = VK_NULL_HANDLE;
    m_shader_descriptor_set = VK_NULL_HANDLE;
}

bool RenderInterface_VK::MemoryPool::Alloc_GeneralBuffer(VkDeviceSize size, void** p_data, VkDescriptorBufferInfo* p_out,
                                                         pool_allocation_t* p_alloc) noexcept {
    RMLUI_VK_ASSERTMSG(p_out, "you must pass a valid pointer");
    RMLUI_VK_ASSERTMSG(m_p_buffer, "you must have a valid VkBuffer");

    RMLUI_VK_ASSERTMSG(!*p_alloc,
                       "you can't pass a VALID object, because it is for initialization. So it means you passed the already allocated "
                       "VmaVirtualAllocation and it means you did something wrong, like you wanted to allocate into the same object...");

    size = AlignUp<VkDeviceSize>(static_cast<VkDeviceSize>(size), m_device_min_uniform_alignment);

    VkDeviceSize offset_memory{};

    VmaVirtualAllocationCreateInfo info = {};
    info.size = size;
    info.alignment = m_device_min_uniform_alignment;

    *p_data = nullptr;
    *p_out = {};
    VmaVirtualAllocation allocation{};
    const auto status = vmaVirtualAllocate(m_p_block, &info, &allocation, &offset_memory);
    if (status != VK_SUCCESS) {
        // Keep all live pages stable, including geometry referenced by frames in
        // flight. Reuse their free ranges before growing; never copy the pool.
        if (!m_overflow) {
            auto overflow = std::make_unique<MemoryPool>();
            if (!overflow->Initialize(std::max(m_memory_total_size, size), m_device_min_uniform_alignment,
                                      m_p_vk_allocator, m_p_device))
                return false;
            m_overflow = std::move(overflow);
        }
        return m_overflow->Alloc_GeneralBuffer(size, p_data, p_out, p_alloc);
    }
    *p_alloc = {this, allocation};

    *p_data = (void*)(m_p_data + offset_memory);

    p_out->buffer = m_p_buffer;
    p_out->offset = offset_memory;
    p_out->range = size;

    return true;
}

bool RenderInterface_VK::MemoryPool::Alloc_VertexBuffer(uint32_t number_of_elements, uint32_t stride_in_bytes, void** p_data,
                                                        VkDescriptorBufferInfo* p_out, pool_allocation_t* p_alloc) noexcept {
    return Alloc_GeneralBuffer(VkDeviceSize{number_of_elements} * stride_in_bytes, p_data, p_out, p_alloc);
}

bool RenderInterface_VK::MemoryPool::Alloc_IndexBuffer(uint32_t number_of_elements, uint32_t stride_in_bytes, void** p_data,
                                                       VkDescriptorBufferInfo* p_out, pool_allocation_t* p_alloc) noexcept {
    return Alloc_GeneralBuffer(VkDeviceSize{number_of_elements} * stride_in_bytes, p_data, p_out, p_alloc);
}

void RenderInterface_VK::MemoryPool::SetDescriptorSet(uint32_t binding_index, uint32_t size, VkDescriptorType descriptor_type,
                                                      VkDescriptorSet p_set) noexcept {
    RMLUI_VK_ASSERTMSG(m_p_device, "you must have a valid VkDevice here");
    RMLUI_VK_ASSERTMSG(p_set, "you must have a valid VkDescriptorSet here");
    RMLUI_VK_ASSERTMSG(m_p_buffer, "you must have a valid VkBuffer here");

    VkDescriptorBufferInfo info = {};

    info.buffer = m_p_buffer;
    info.offset = 0;
    info.range = size;

    VkWriteDescriptorSet info_write = {};

    info_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    info_write.pNext = nullptr;
    info_write.dstSet = p_set;
    info_write.descriptorCount = 1;
    info_write.descriptorType = descriptor_type;
    info_write.dstArrayElement = 0;
    info_write.dstBinding = binding_index;
    info_write.pBufferInfo = &info;

    vkUpdateDescriptorSets(m_p_device, 1, &info_write, 0, nullptr);
}

void RenderInterface_VK::MemoryPool::SetDescriptorSet(uint32_t binding_index, VkDescriptorBufferInfo* p_info, VkDescriptorType descriptor_type,
                                                      VkDescriptorSet p_set) noexcept {
    RMLUI_VK_ASSERTMSG(m_p_device, "you must have a valid VkDevice here");
    RMLUI_VK_ASSERTMSG(p_set, "you must have a valid VkDescriptorSet here");
    RMLUI_VK_ASSERTMSG(m_p_buffer, "you must have a valid VkBuffer here");
    RMLUI_VK_ASSERTMSG(p_info, "must be valid pointer");

    VkWriteDescriptorSet info_write = {};

    info_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    info_write.pNext = nullptr;
    info_write.dstSet = p_set;
    info_write.descriptorCount = 1;
    info_write.descriptorType = descriptor_type;
    info_write.dstArrayElement = 0;
    info_write.dstBinding = binding_index;
    info_write.pBufferInfo = p_info;

    vkUpdateDescriptorSets(m_p_device, 1, &info_write, 0, nullptr);
}

void RenderInterface_VK::MemoryPool::SetDescriptorSet(uint32_t binding_index, VkSampler p_sampler, VkImageLayout layout, VkImageView p_view,
                                                      VkDescriptorType descriptor_type, VkDescriptorSet p_set) noexcept {
    RMLUI_VK_ASSERTMSG(m_p_device, "you must have a valid VkDevice here");
    RMLUI_VK_ASSERTMSG(p_set, "you must have a valid VkDescriptorSet here");
    RMLUI_VK_ASSERTMSG(m_p_buffer, "you must have a valid VkBuffer here");
    RMLUI_VK_ASSERTMSG(p_view, "you must have a valid VkImageView");
    RMLUI_VK_ASSERTMSG(p_sampler, "you must have a valid VkSampler here");

    VkDescriptorImageInfo info = {};

    info.imageLayout = layout;
    info.imageView = p_view;
    info.sampler = p_sampler;

    VkWriteDescriptorSet info_write = {};

    info_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    info_write.pNext = nullptr;
    info_write.dstSet = p_set;
    info_write.descriptorCount = 1;
    info_write.descriptorType = descriptor_type;
    info_write.dstArrayElement = 0;
    info_write.dstBinding = binding_index;
    info_write.pImageInfo = &info;

    vkUpdateDescriptorSets(m_p_device, 1, &info_write, 0, nullptr);
}

void RenderInterface_VK::MemoryPool::Free_Allocation(pool_allocation_t allocation) noexcept {
    if (allocation)
        vmaVirtualFree(allocation.owner->m_p_block, allocation.handle);
}

void RenderInterface_VK::MemoryPool::Free_GeometryHandle(geometry_handle_t* p_valid_geometry_handle) noexcept {
    RMLUI_VK_ASSERTMSG(p_valid_geometry_handle,
                       "you must pass a VALID pointer to geometry_handle_t, otherwise something is wrong and debug your code");
    RMLUI_VK_ASSERTMSG(p_valid_geometry_handle->m_p_vertex_allocation, "you must have a VALID pointer of VmaAllocation for vertex buffer");
    RMLUI_VK_ASSERTMSG(p_valid_geometry_handle->m_p_index_allocation, "you must have a VALID pointer of VmaAllocation for index buffer");

    // TODO: The following assertion is disabled for now. The shader allocation pointer is only set once the geometry
    // handle is rendered with. However, currently the Vulkan renderer does not handle all draw calls from RmlUi, so
    // this pointer may never be set if the geometry was only used in a unsupported draw calls. This can then trigger
    // the following assertion. The free call below gracefully handles zero pointers so this should be safe regardless.
    // RMLUI_VK_ASSERTMSG(p_valid_geometry_handle->m_p_shader_allocation,
    //		"you must have a VALID pointer of VmaAllocation for shader operations (like uniforms and etc)");

    RMLUI_VK_ASSERTMSG(m_p_block, "you have to allocate the virtual block before do this operation...");

    Free_Allocation(p_valid_geometry_handle->m_p_vertex_allocation);
    Free_Allocation(p_valid_geometry_handle->m_p_index_allocation);
    Free_Allocation(p_valid_geometry_handle->m_p_shader_allocation);

    p_valid_geometry_handle->m_p_vertex_allocation = {};
    p_valid_geometry_handle->m_p_shader_allocation = {};
    p_valid_geometry_handle->m_p_index_allocation = {};
    p_valid_geometry_handle->m_num_indices = 0;
}

void RenderInterface_VK::MemoryPool::Free_GeometryHandle_ShaderDataOnly(geometry_handle_t* p_valid_geometry_handle) noexcept {
    RMLUI_VK_ASSERTMSG(p_valid_geometry_handle,
                       "you must pass a VALID pointer to geometry_handle_t, otherwise something is wrong and debug your code");
    RMLUI_VK_ASSERTMSG(p_valid_geometry_handle->m_p_vertex_allocation, "you must have a VALID pointer of VmaAllocation for vertex buffer");
    RMLUI_VK_ASSERTMSG(p_valid_geometry_handle->m_p_index_allocation, "you must have a VALID pointer of VmaAllocation for index buffer");
    RMLUI_VK_ASSERTMSG(p_valid_geometry_handle->m_p_shader_allocation,
                       "you must have a VALID pointer of VmaAllocation for shader operations (like uniforms and etc)");
    RMLUI_VK_ASSERTMSG(m_p_block, "you have to allocate the virtual block before do this operation...");

    Free_Allocation(p_valid_geometry_handle->m_p_shader_allocation);
    p_valid_geometry_handle->m_p_shader_allocation = {};
}

#include <vk_mem_alloc.h>
