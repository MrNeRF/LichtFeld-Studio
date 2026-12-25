/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>
#include <vulkan/vulkan.h>
#ifdef __APPLE__
#include <vulkan/vulkan_metal.h>
#endif

namespace lfs::core {
    // Named here: vulkan_metal.h declares it only under VK_USE_PLATFORM_METAL_EXT.
    inline constexpr const char* kVulkanMetalObjectsExtension = "VK_EXT_metal_objects";

    struct VulkanFeatureRequirements {
        bool viewer_shaders = false;
        bool window_renderer = false;
    };

    struct VulkanFeatureCheck {
        std::string missing;
        bool shader_float16 = false;
        bool shader_float64 = false;
        bool shader_atomic_float = false;
        [[nodiscard]] bool supported() const { return missing.empty(); }
    };

    struct VulkanDeviceFeatureEnableChain {
        VkPhysicalDeviceFeatures2 features{};
        VkPhysicalDeviceVulkan11Features features11{};
        VkPhysicalDeviceVulkan12Features features12{};
        VkPhysicalDeviceVulkan13Features features13{};

        VulkanDeviceFeatureEnableChain() {
            features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            features11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
            features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
            features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
            features.pNext = &features11;
            features11.pNext = &features12;
            features12.pNext = &features13;
            features.features.shaderInt64 = VK_TRUE;
            features.features.shaderInt16 = VK_TRUE;
            features11.storageBuffer16BitAccess = VK_TRUE;
            features12.storageBuffer8BitAccess = VK_TRUE;
            // The training shaders compute on uint8_t (SPIR-V Int8 capability).
            features12.shaderInt8 = VK_TRUE;
            features12.timelineSemaphore = VK_TRUE;
            features12.bufferDeviceAddress = VK_TRUE;
            // Shader parameters keep the layout of their C++ struct in a uniform block. Vulkan 1.2 requires it.
            features12.uniformBufferStandardLayout = VK_TRUE;
            features13.synchronization2 = VK_TRUE;
        }
    };

    struct VulkanPhysicalDeviceEnumeration {
        VkResult count_result = VK_SUCCESS;
        VkResult devices_result = VK_SUCCESS;
        uint32_t observed_count = 0;
        uint32_t destination_capacity = 0;
        std::vector<VkPhysicalDevice> devices;
    };

    inline VulkanPhysicalDeviceEnumeration enumerate_vulkan_physical_devices(VkInstance instance) {
        VulkanPhysicalDeviceEnumeration result;
        uint32_t count = 0;
        result.count_result = vkEnumeratePhysicalDevices(instance, &count, nullptr);
        result.observed_count = count;
        if (result.count_result != VK_SUCCESS || count == 0)
            return result;
        result.destination_capacity = count;
        result.devices.resize(count);
        result.devices_result = vkEnumeratePhysicalDevices(instance, &count, result.devices.data());
        result.observed_count = count;
        if (result.devices_result == VK_SUCCESS)
            result.devices.resize(count);
        else
            result.devices.clear();
        return result;
    }

    inline void enable_vulkan_device_portability(
        VkPhysicalDevice device, std::vector<const char*>& extensions);

    // Another API that must own the Vulkan objects (such as a headset runtime)
    // may create them from the finished create info; empty calls Vulkan directly.
    using VulkanInstanceCreator = std::function<VkResult(const VkInstanceCreateInfo&, VkInstance*)>;
    using VulkanDeviceCreator = std::function<VkResult(VkPhysicalDevice, const VkDeviceCreateInfo&, VkDevice*)>;

    inline VkResult create_vulkan_device(VkPhysicalDevice physical_device,
                                         const std::vector<VkDeviceQueueCreateInfo>& queues,
                                         const std::vector<const char*>& extensions,
                                         const void* feature_chain,
                                         const VkPhysicalDeviceFeatures* features,
                                         VkDevice* device,
                                         const VulkanDeviceCreator& create = {}) {
        std::vector<const char*> enabled_extensions = extensions;
        enable_vulkan_device_portability(physical_device, enabled_extensions);
        VkDeviceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        info.pNext = feature_chain;
        info.queueCreateInfoCount = static_cast<uint32_t>(queues.size());
        info.pQueueCreateInfos = queues.data();
        info.enabledExtensionCount = static_cast<uint32_t>(enabled_extensions.size());
        info.ppEnabledExtensionNames = enabled_extensions.data();
        info.pEnabledFeatures = features;
        return create ? create(physical_device, info, device) : vkCreateDevice(physical_device, &info, nullptr, device);
    }

    // The screened SH3 export assignment multiplies 16x16x16 FP16 tiles into an FP32
    // accumulator at subgroup scope in a compute shader.
    inline bool supports_sh3_cooperative_matrix(const VkInstance instance, const VkPhysicalDevice physical) {
        VkPhysicalDeviceCooperativeMatrixPropertiesKHR stages{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &stages};
        vkGetPhysicalDeviceProperties2(physical, &properties);
        if (!(stages.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT))
            return false;
        const auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        uint32_t count = 0;
        if (!query || query(physical, &count, nullptr) != VK_SUCCESS || count == 0)
            return false;
        std::vector<VkCooperativeMatrixPropertiesKHR> shapes(count, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
        if (query(physical, &count, shapes.data()) != VK_SUCCESS)
            return false;
        shapes.resize(count);
        return std::ranges::any_of(shapes, [](const VkCooperativeMatrixPropertiesKHR& p) {
            return p.MSize == 16 && p.NSize == 16 && p.KSize == 16 && p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                   p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                   p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && !p.saturatingAccumulation &&
                   p.scope == VK_SCOPE_SUBGROUP_KHR;
        });
    }

    inline uint32_t find_vulkan_memory_type(const VkPhysicalDeviceMemoryProperties& memory,
                                            uint32_t type_filter,
                                            VkMemoryPropertyFlags properties) {
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            if ((type_filter & (1u << i)) &&
                (memory.memoryTypes[i].propertyFlags & properties) == properties)
                return i;
        }
        return std::numeric_limits<uint32_t>::max();
    }

    // This feature list is shared by every Vulkan backend entry point.
    inline VulkanFeatureCheck check_vulkan_feature_requirements(
        VkPhysicalDevice device, VulkanFeatureRequirements requirements = {}) {
        VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 f{};
        f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f.pNext = &f11;
        f11.pNext = &f12;
        f12.pNext = &f13;
        vkGetPhysicalDeviceFeatures2(device, &f);

        VkPhysicalDeviceSubgroupSizeControlProperties size{};
        size.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        VkPhysicalDeviceSubgroupProperties subgroup{};
        subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceFloatControlsProperties floats{};
        floats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties.pNext = &subgroup;
        subgroup.pNext = &size;
        size.pNext = &floats;
        vkGetPhysicalDeviceProperties2(device, &properties);

        VulkanFeatureCheck result;
        const auto require = [&result](bool present, std::string_view name) {
            if (!present) {
                if (!result.missing.empty())
                    result.missing += ", ";
                result.missing += name;
            }
        };
        const auto api = properties.properties.apiVersion;
        require(VK_API_VERSION_MAJOR(api) > 1 ||
                    (VK_API_VERSION_MAJOR(api) == 1 && VK_API_VERSION_MINOR(api) >= 3),
                "Vulkan 1.3");
        require(f.features.shaderInt64, "shaderInt64");
        require(f.features.shaderInt16, "shaderInt16");
        require(f11.storageBuffer16BitAccess, "storageBuffer16BitAccess");
        require(f12.storageBuffer8BitAccess, "storageBuffer8BitAccess");
        require(f12.shaderInt8, "shaderInt8");
        require(f12.timelineSemaphore, "timelineSemaphore");
        require(f12.bufferDeviceAddress, "bufferDeviceAddress");
        require(f12.uniformBufferStandardLayout, "uniformBufferStandardLayout");
        require(f13.synchronization2, "synchronization2");
        require(floats.shaderSignedZeroInfNanPreserveFloat32,
                "shaderSignedZeroInfNanPreserveFloat32");
        const auto basic_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                               VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        require((subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                    (subgroup.supportedOperations & basic_ops) == basic_ops,
                "compute subgroups");
        if (requirements.window_renderer) {
            require(f13.dynamicRendering, "dynamicRendering");
        }
        if (requirements.viewer_shaders) {
            require(f12.shaderFloat16, "shaderFloat16 (macro staging)");
            require(f11.uniformAndStorageBuffer16BitAccess,
                    "uniformAndStorageBuffer16BitAccess (macro staging)");
            require(subgroup.supportedOperations & VK_SUBGROUP_FEATURE_VOTE_BIT, "subgroup VOTE");
            if (subgroup.subgroupSize != 32) {
                require(f13.subgroupSizeControl && size.minSubgroupSize <= 32 &&
                            size.maxSubgroupSize >= 32 &&
                            (size.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT),
                        "32-lane compute subgroups (subgroupSizeControl)");
            }
        }
        result.shader_float16 = f12.shaderFloat16 == VK_TRUE;
        result.shader_float64 = f.features.shaderFloat64 == VK_TRUE;
        return result;
    }

    inline bool vulkan_instance_extension_available(const char* name) {
        uint32_t count = 0;
        if (vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) != VK_SUCCESS)
            return false;
        std::vector<VkExtensionProperties> available(count);
        if (vkEnumerateInstanceExtensionProperties(nullptr, &count, available.data()) != VK_SUCCESS)
            return false;
        return std::ranges::any_of(available, [name](const auto& extension) {
            return std::string_view(extension.extensionName) == name;
        });
    }

    inline void enable_vulkan_device_portability(
        VkPhysicalDevice device, std::vector<const char*>& extensions) {
        uint32_t count = 0;
        if (vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr) != VK_SUCCESS)
            return;
        std::vector<VkExtensionProperties> available(count);
        if (vkEnumerateDeviceExtensionProperties(
                device, nullptr, &count, available.data()) != VK_SUCCESS)
            return;
        constexpr std::string_view portability_subset = "VK_KHR_portability_subset";
        if (std::ranges::any_of(available, [portability_subset](const auto& extension) {
                return std::string_view(extension.extensionName) == portability_subset;
            }) &&
            std::ranges::none_of(extensions, [portability_subset](const char* extension) {
                return std::string_view(extension) == portability_subset;
            })) {
            extensions.push_back(portability_subset.data());
        }
    }

    inline VkResult create_vulkan_instance(const VkApplicationInfo& application,
                                           const std::vector<const char*>& extensions,
                                           const std::vector<const char*>& layers,
                                           const void* next,
                                           VkInstanceCreateFlags flags,
                                           VkInstance* instance,
                                           const VulkanInstanceCreator& create = {}) {
        std::vector<const char*> enabled_extensions = extensions;
        if (vulkan_instance_extension_available(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) &&
            std::ranges::find_if(enabled_extensions, [](const char* extension) {
                return std::string_view(extension) == VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
            }) == enabled_extensions.end()) {
            enabled_extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
#ifdef __APPLE__
        VkExportMetalObjectCreateInfoEXT export_device{VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT};
        export_device.pNext = next;
        export_device.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_DEVICE_BIT_EXT;
        next = &export_device;
        // Since 1.4.1 MoltenVK places buffers in MTLHeaps, so buffers bound to
        // memory imported from Metal (VK_EXT_metal_objects) would not alias it.
        // Keep buffers on their memory's MTLBuffer, MoltenVK's earlier default.
        constexpr uint32_t heap_placement = 0;
        const VkLayerSettingEXT no_heaps{"MoltenVK", "MVK_CONFIG_USE_MTLHEAP", VK_LAYER_SETTING_TYPE_UINT32_EXT, 1,
                                         &heap_placement};
        VkLayerSettingsCreateInfoEXT settings{VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT};
        if (vulkan_instance_extension_available(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME)) {
            enabled_extensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
            settings.pNext = next;
            settings.settingCount = 1;
            settings.pSettings = &no_heaps;
            next = &settings;
        }
#endif
        VkInstanceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        info.pNext = next;
        info.flags = flags;
        info.pApplicationInfo = &application;
        info.enabledLayerCount = static_cast<uint32_t>(layers.size());
        info.ppEnabledLayerNames = layers.data();
        info.enabledExtensionCount = static_cast<uint32_t>(enabled_extensions.size());
        info.ppEnabledExtensionNames = enabled_extensions.data();
        return create ? create(info, instance) : vkCreateInstance(&info, nullptr, instance);
    }
} // namespace lfs::core
