/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "rendering/export_post_process.hpp"
#include "core/gpu_kernel_module.hpp"
#include "core/path_utils.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_completion.hpp"
#include "core/tensor_environment.hpp"
#include "environment_image.hpp"
#include "skybox_composite_program.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <format>
#include <limits>
#include <mutex>
#include <span>
#include <vector>

namespace lfs::rendering {

    namespace {

        struct EnvironmentMapCache {
            std::filesystem::path path;
            std::shared_ptr<const EnvironmentMap> map;
        };

        std::mutex environment_cache_mutex;
        std::array<EnvironmentMapCache, lfs::core::kGpuBackendCount> environment_cache;

        [[nodiscard]] ExportResult<void> validateBandU8Hwc(const lfs::core::Tensor& band, const char* const what) {
            if (!band.is_valid() || band.device() != lfs::core::Device::GPU ||
                band.dtype() != lfs::core::DataType::UInt8 || band.ndim() != 3 || !band.is_contiguous() ||
                (band.size(2) != 3 && band.size(2) != 4) || band.size(0) <= 0 || band.size(1) <= 0) {
                return std::unexpected(std::format("{} must be a contiguous GPU u8 HWC RGB/RGBA tensor", what));
            }
            return {};
        }

        [[nodiscard]] ExportResult<void> validateRgbChw(const lfs::core::Tensor& rgb, const char* const what) {
            if (!rgb.is_valid() || rgb.device() != lfs::core::Device::GPU ||
                rgb.dtype() != lfs::core::DataType::Float32 || rgb.ndim() != 3 || !rgb.is_contiguous() ||
                rgb.size(0) != 3 || rgb.size(1) <= 0 || rgb.size(2) <= 0) {
                return std::unexpected(std::format("{} must be a contiguous GPU float [3,H,W] tensor", what));
            }
            return {};
        }

        [[nodiscard]] bool isBandAlpha(const lfs::core::Tensor& alpha, const size_t num_pixels,
                                       const lfs::core::GpuBackend backend) {
            return alpha.is_valid() && alpha.device() == lfs::core::Device::GPU &&
                   alpha.dtype() == lfs::core::DataType::Float32 && alpha.is_contiguous() &&
                   alpha.numel() == num_pixels && lfs::core::gpu_backend_of(alpha) == backend;
        }

        [[nodiscard]] ExportResult<void> validateBandRegion(const EnvironmentCompositeBandParams& params,
                                                            const size_t height, const size_t width) {
            if (params.full_size.x != static_cast<int>(width) || params.y_offset < 0 || params.full_size.y <= 0 ||
                height == 0 || height > static_cast<size_t>(params.full_size.y) ||
                params.y_offset > params.full_size.y - static_cast<int>(height) ||
                height * width > static_cast<size_t>(std::numeric_limits<int>::max())) {
                return std::unexpected("composite band region does not match the full image size");
            }
            return {};
        }

        // Fields of skybox_composite.slang's Parameters.
        struct SkyboxCompositeParameters {
            uint64_t pointers[6]{};
            glm::vec4 rows[3]{};
            glm::vec4 residual_east{0.0f};
            glm::vec4 residual_north{0.0f};
            glm::vec4 residual_up{0.0f};
            glm::vec2 focal{0.0f};
            glm::vec2 center{0.0f};
            glm::uvec2 full_size{0};
            glm::uvec2 band_size{0};
            uint32_t band_offset = 0;
            uint32_t projection = 0;
            uint32_t degree = 0;
            uint32_t residual_width = 0;
            uint32_t residual_height = 0;
            uint32_t channels_last = 0;
            uint32_t flip_rows = 0;
            uint32_t padding = 0;
        };
        static_assert(sizeof(SkyboxCompositeParameters) == 208);
        static_assert(offsetof(SkyboxCompositeParameters, focal) == 144);

        struct SkyboxGpuResources {
            std::unique_ptr<lfs::core::GpuKernelModule> program;
            std::uint64_t revision = 0;
            std::uint64_t content_hash = 0;
            int width = 0;
            int height = 0;
            std::shared_ptr<const lfs::core::Tensor> residual;
        };

        std::mutex skybox_mutex;
        std::array<SkyboxGpuResources, lfs::core::kGpuBackendCount> skybox_resources;

        // Samples the residual map, so an edited map with an unchanged revision still uploads.
        [[nodiscard]] std::uint64_t hashSkyboxResidual(const lfs::core::SkyboxSHSnapshot& skybox) noexcept {
            std::uint64_t hash = 14695981039346656037ULL;
            const auto mix = [&](const std::uint64_t value) {
                hash ^= value;
                hash *= 1099511628211ULL;
            };
            const auto mix_float = [&](const float value) {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &value, sizeof(bits));
                mix(bits);
            };
            const size_t count = skybox.res_rgb.size();
            mix(static_cast<std::uint64_t>(skybox.res_width));
            mix(static_cast<std::uint64_t>(skybox.res_height));
            mix(static_cast<std::uint64_t>(count));
            const size_t step = std::max<size_t>(1u, count / 256u);
            for (size_t i = 0; i < count; i += step)
                mix_float(skybox.res_rgb[i]);
            if (count > 0)
                mix_float(skybox.res_rgb[count - 1]);
            return hash;
        }

        // The cached upload of the sky's residual map; null when it has none.
        [[nodiscard]] ExportResult<std::shared_ptr<const lfs::core::Tensor>> residualMapLocked(
            SkyboxGpuResources& resources, const lfs::core::SkyboxSHSnapshot& skybox) {
            if (!skybox.has_residual())
                return std::shared_ptr<const lfs::core::Tensor>{};
            const std::uint64_t hash = hashSkyboxResidual(skybox);
            if (resources.residual && resources.width == skybox.res_width && resources.height == skybox.res_height &&
                resources.content_hash == hash &&
                (skybox.revision == 0 || resources.revision == skybox.revision)) {
                return resources.residual;
            }
            auto uploaded = std::make_shared<lfs::core::Tensor>(lfs::core::Tensor::from_vector(
                skybox.res_rgb,
                {static_cast<size_t>(skybox.res_height), static_cast<size_t>(skybox.res_width), size_t{3}},
                lfs::core::Device::GPU));
            if (!uploaded->is_valid())
                return std::unexpected("failed to upload the skysphere residual map");
            // The cache becomes visible only after its upload completes.
            lfs::core::TensorCompletion completion;
            completion.include(*uploaded);
            completion.wait();
            uploaded->set_stream(nullptr);
            resources.revision = skybox.revision;
            resources.content_hash = hash;
            resources.width = skybox.res_width;
            resources.height = skybox.res_height;
            resources.residual = std::move(uploaded);
            return resources.residual;
        }

        // Runs `function` over a band of `band_size` pixels. The caller holds a scope for the source's backend.
        [[nodiscard]] ExportResult<void> dispatchSkyboxComposite(const char* const function,
                                                                 const lfs::core::SkyboxSHSnapshot& skybox,
                                                                 const EnvironmentCompositeBandParams& params,
                                                                 const glm::uvec2 band_size,
                                                                 const lfs::core::Tensor& source,
                                                                 const lfs::core::Tensor* const alpha,
                                                                 lfs::core::Tensor* const bytes,
                                                                 lfs::core::Tensor* const values,
                                                                 const bool channels_last,
                                                                 const bool flip_rows) {
            using Module = lfs::core::GpuKernelModule;
            const auto backend = *lfs::core::gpu_backend_of(source);
            std::lock_guard lock(skybox_mutex);
            auto& resources = skybox_resources[static_cast<size_t>(backend)];
            if (!resources.program) {
                auto loaded = Module::load(skybox_composite_program_entries(), backend);
                if (!loaded)
                    return std::unexpected(std::format("failed to load the skysphere composite: {}",
                                                       loaded.error().detail()));
                resources.program = std::move(*loaded);
            }
            const auto residual = residualMapLocked(resources, skybox);
            if (!residual)
                return std::unexpected(residual.error());
            const auto coefficients = lfs::core::Tensor::from_vector(
                std::vector<float>(skybox.coeffs.begin(), skybox.coeffs.end()),
                {skybox.coeffs.size()}, lfs::core::Device::GPU);

            const float angle = glm::radians(params.rotation_degrees);
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            const glm::mat3 environment_rotation(c, 0.0f, -s, 0.0f, 1.0f, 0.0f, s, 0.0f, c);
            const glm::mat3 camera_to_sky = params.skybox_world_to_data * environment_rotation * params.camera_rotation;
            SkyboxCompositeParameters parameters;
            for (int row = 0; row < 3; ++row)
                parameters.rows[row] = {camera_to_sky[0][row], camera_to_sky[1][row], camera_to_sky[2][row], 0.0f};
            const auto axis = [](const std::array<float, 3>& value, const float w) {
                return glm::vec4(value[0], value[1], value[2], w);
            };
            parameters.residual_east = axis(skybox.res_e1, skybox.res_el_min);
            parameters.residual_north = axis(skybox.res_e2, std::exp2(params.exposure));
            parameters.residual_up = axis(skybox.res_u, 0.0f);
            parameters.focal = {params.focal_x, params.focal_y};
            parameters.center = {params.center_x, params.center_y};
            parameters.full_size = glm::uvec2(params.full_size);
            parameters.band_size = band_size;
            parameters.band_offset = static_cast<uint32_t>(params.y_offset);
            parameters.projection = params.equirectangular_view ? 1u : params.orthographic ? 2u
                                                                                           : 0u;
            parameters.degree = static_cast<uint32_t>(std::clamp(skybox.degree, 0, lfs::core::kSkyboxShMaxDegree));
            if (*residual) {
                parameters.residual_width = static_cast<uint32_t>(skybox.res_width);
                parameters.residual_height = static_cast<uint32_t>(skybox.res_height);
            }
            parameters.channels_last = channels_last ? 1u : 0u;
            parameters.flip_rows = flip_rows ? 1u : 0u;

            const std::array bindings{
                Module::Binding{0, &source},
                Module::Binding{8, alpha},
                Module::Binding{16, &coefficients},
                Module::Binding{24, residual->get()},
                Module::Binding{32, bytes, Module::Access::ReadWrite},
                Module::Binding{40, values, Module::Access::ReadWrite}};
            const auto dispatched = resources.program->dispatch({
                .function = function,
                .arguments = {std::as_bytes(std::span(&parameters, 1)), bindings},
                .groups = {Module::groups_for(band_size.x, 64), band_size.y, 1},
            });
            if (!dispatched)
                return std::unexpected(std::format("skysphere composite failed: {}", dispatched.error().detail()));
            return {};
        }

    } // namespace

    ExportResult<std::shared_ptr<const EnvironmentMap>> getOrLoadEnvironmentMap(
        const std::filesystem::path& path, const lfs::core::GpuBackend backend) {
        auto image = loadEnvironmentImageShared(path);
        if (!image) {
            return std::unexpected(image.error());
        }
        std::lock_guard lock(environment_cache_mutex);
        auto& cache = environment_cache[static_cast<size_t>(backend)];
        if (cache.map && cache.path == (*image)->path) {
            return cache.map;
        }
        try {
            const lfs::core::GpuBackendScope scope(backend);
            auto map = std::make_shared<EnvironmentMap>();
            map->width = (*image)->width;
            map->height = (*image)->height;
            map->pixels = lfs::core::Tensor::from_blob(
                              const_cast<float*>((*image)->pixels.data()),
                              {static_cast<size_t>(map->height), static_cast<size_t>(map->width), 3},
                              lfs::core::Device::CPU, lfs::core::DataType::Float32)
                              .gpu();
            if (!map->pixels.is_valid()) {
                return std::unexpected("failed to allocate GPU environment map");
            }
            // The cache becomes visible only after its upload completes.
            lfs::core::TensorCompletion completion;
            completion.include(map->pixels);
            completion.wait();
            map->pixels.set_stream(nullptr);
            cache.path = (*image)->path;
            cache.map = std::move(map);
            return cache.map;
        } catch (const std::exception& error) {
            return std::unexpected(std::format("failed to upload environment map {}: {}",
                                               lfs::core::path_to_utf8((*image)->path), error.what()));
        }
    }

    void releaseEnvironmentMapCaches() {
        {
            std::lock_guard lock(environment_cache_mutex);
            for (auto& cache : environment_cache) {
                cache.map.reset();
                cache.path.clear();
            }
        }
        {
            std::lock_guard lock(skybox_mutex);
            for (auto& resources : skybox_resources)
                resources = {};
        }
        releaseEnvironmentImageCache();
    }

    ExportResult<void> unpackU8HwcBandToChwFloat(const lfs::core::Tensor& band_u8_hwc,
                                                 lfs::core::Tensor& rgb_chw_out,
                                                 lfs::core::Tensor* const alpha_out) {
        if (auto valid = validateBandU8Hwc(band_u8_hwc, "unpack source"); !valid) {
            return valid;
        }

        const auto height = band_u8_hwc.size(0);
        const auto width = band_u8_hwc.size(1);
        const int channels = static_cast<int>(band_u8_hwc.size(2));
        const auto backend = *lfs::core::gpu_backend_of(band_u8_hwc);
        const lfs::core::GpuBackendScope scope(backend);
        const lfs::core::Tensor chw =
            band_u8_hwc.to(lfs::core::DataType::Float32).mul(1.0f / 255.0f).permute({2, 0, 1});
        rgb_chw_out = chw.slice(0, 0, 3).contiguous();
        if (alpha_out != nullptr) {
            *alpha_out = lfs::core::Tensor{};
            if (channels == 4) {
                *alpha_out = chw.slice(0, 3, 4).contiguous().reshape(
                    {static_cast<int>(height), static_cast<int>(width)});
            }
        }
        return {};
    }

    ExportResult<void> packChwFloatBandToU8Hwc(const lfs::core::Tensor& rgb_chw,
                                               const lfs::core::Tensor* const alpha,
                                               lfs::core::Tensor& band_u8_hwc_out) {
        if (auto valid = validateRgbChw(rgb_chw, "pack source"); !valid) {
            return valid;
        }

        const auto backend = *lfs::core::gpu_backend_of(rgb_chw);
        const lfs::core::GpuBackendScope scope(backend);
        const auto height = rgb_chw.size(1);
        const auto width = rgb_chw.size(2);
        const size_t num_pixels = height * width;
        const bool has_alpha = alpha != nullptr && alpha->is_valid();
        if (has_alpha &&
            (alpha->device() != lfs::core::Device::GPU || alpha->dtype() != lfs::core::DataType::Float32 ||
             !alpha->is_contiguous() || alpha->numel() != num_pixels || lfs::core::gpu_backend_of(*alpha) != backend)) {
            return std::unexpected("pack alpha must be a contiguous GPU float tensor matching the band");
        }
        lfs::core::Tensor planes = rgb_chw;
        if (has_alpha) {
            planes = lfs::core::Tensor::empty({4, height, width}, rgb_chw.device(), rgb_chw.dtype());
            planes.slice(0, 0, 3).copy_from(rgb_chw);
            planes.slice(0, 3, 4).copy_from(alpha->reshape({1, static_cast<int>(height), static_cast<int>(width)}));
        }
        const lfs::core::Tensor bytes = planes
                                            .clamp(0.0f, 1.0f)
                                            .mul(255.0f)
                                            .add(0.5f)
                                            .to(lfs::core::DataType::UInt8);
        band_u8_hwc_out = bytes.permute({1, 2, 0}).contiguous();
        return {};
    }

    ExportResult<void> compositeEnvironmentBand(const EnvironmentMap& env,
                                                const EnvironmentCompositeBandParams& params,
                                                const lfs::core::Tensor& rgb_chw,
                                                const lfs::core::Tensor& alpha,
                                                lfs::core::Tensor& band_u8_hwc_out) {
        if (auto valid = validateRgbChw(rgb_chw, "composite source"); !valid) {
            return valid;
        }
        if (env.width <= 0 || env.height <= 0 || !env.pixels.is_valid() ||
            env.pixels.device() != lfs::core::Device::GPU ||
            env.pixels.dtype() != lfs::core::DataType::Float32 || !env.pixels.is_contiguous() ||
            env.pixels.shape() != lfs::core::TensorShape({static_cast<size_t>(env.height), static_cast<size_t>(env.width), 3}) ||
            lfs::core::gpu_backend_of(env.pixels) != lfs::core::gpu_backend_of(rgb_chw) ||
            static_cast<size_t>(env.width) * env.height > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return std::unexpected("composite environment map is not resident on the image backend");
        }

        const auto backend = *lfs::core::gpu_backend_of(rgb_chw);
        const lfs::core::GpuBackendScope scope(backend);
        const auto height = rgb_chw.size(1);
        const auto width = rgb_chw.size(2);
        if (!isBandAlpha(alpha, height * width, backend)) {
            return std::unexpected("composite alpha must be a contiguous GPU float tensor matching the band");
        }
        if (auto valid = validateBandRegion(params, height, width); !valid) {
            return valid;
        }

        lfs::core::EnvironmentCompositeParams device_params;
        static_assert(sizeof(device_params.rotation) == sizeof(params.camera_rotation));
        std::memcpy(device_params.rotation, &params.camera_rotation[0][0], sizeof(device_params.rotation));
        device_params.full_width = params.full_size.x;
        device_params.full_height = params.full_size.y;
        device_params.band_width = static_cast<int>(width);
        device_params.band_height = static_cast<int>(height);
        device_params.y_offset = params.y_offset;
        // Every orthographic ray looks straight ahead, as with an endless focal length.
        constexpr float kParallelFocal = 1.0e20f;
        device_params.focal_x = params.orthographic ? kParallelFocal : params.focal_x;
        device_params.focal_y = params.orthographic ? kParallelFocal : params.focal_y;
        device_params.center_x = params.center_x;
        device_params.center_y = params.center_y;
        device_params.equirect_view = params.equirectangular_view;
        device_params.exposure_factor = std::exp2(params.exposure);
        device_params.env_rotation_radians = glm::radians(params.rotation_degrees);
        device_params.env_width = env.width;
        device_params.env_height = env.height;

        band_u8_hwc_out = lfs::core::environment_composite(rgb_chw, alpha, env.pixels, device_params);
        return {};
    }

    ExportResult<void> compositeSkyboxBand(const lfs::core::SkyboxSHSnapshot& skybox,
                                           const EnvironmentCompositeBandParams& params,
                                           const lfs::core::Tensor& rgb_chw,
                                           const lfs::core::Tensor& alpha,
                                           lfs::core::Tensor& band_u8_hwc_out) {
        if (auto valid = validateRgbChw(rgb_chw, "composite source"); !valid) {
            return valid;
        }
        const auto backend = *lfs::core::gpu_backend_of(rgb_chw);
        const lfs::core::GpuBackendScope scope(backend);
        const auto height = rgb_chw.size(1);
        const auto width = rgb_chw.size(2);
        if (auto valid = validateBandRegion(params, height, width); !valid) {
            return valid;
        }
        if (!isBandAlpha(alpha, height * width, backend)) {
            return std::unexpected("composite alpha must be a contiguous GPU float tensor matching the band");
        }

        auto output = lfs::core::Tensor::empty({height, width, size_t{3}}, lfs::core::Device::GPU,
                                               lfs::core::DataType::UInt8);
        if (!output.is_valid()) {
            return std::unexpected("failed to allocate composited u8 band");
        }
        if (auto composited = dispatchSkyboxComposite("compositeSkyBytes", skybox, params, {width, height}, rgb_chw,
                                                      &alpha, &output, nullptr, false, false);
            !composited) {
            return composited;
        }
        band_u8_hwc_out = std::move(output);
        return {};
    }

    ExportResult<lfs::core::Tensor> compositeSkyboxOverRgbaFloat(const lfs::core::SkyboxSHSnapshot& skybox,
                                                                 const EnvironmentCompositeBandParams& params,
                                                                 const lfs::core::Tensor& rgba_float,
                                                                 const bool flip_y) {
        if (!rgba_float.is_valid() || rgba_float.ndim() != 3 ||
            rgba_float.dtype() != lfs::core::DataType::Float32) {
            return std::unexpected("skysphere composite requires a 3D float32 RGBA tensor");
        }
        const bool channels_last = rgba_float.size(2) == 4;
        if (!channels_last && rgba_float.size(0) != 4) {
            return std::unexpected("skysphere composite requires 4 RGBA channels");
        }
        const auto height = channels_last ? rgba_float.size(0) : rgba_float.size(1);
        const auto width = channels_last ? rgba_float.size(1) : rgba_float.size(2);
        auto full_params = params;
        full_params.full_size = {params.full_size.x > 0 ? params.full_size.x : static_cast<int>(width),
                                 params.full_size.y > 0 ? params.full_size.y : static_cast<int>(height)};
        if (auto valid = validateBandRegion(full_params, height, width); !valid) {
            return std::unexpected(valid.error());
        }

        const lfs::core::GpuBackendScope scope(
            lfs::core::gpu_backend_of(rgba_float).value_or(lfs::core::default_gpu_backend()));
        const auto source = rgba_float.gpu().contiguous();
        auto output = lfs::core::Tensor::empty(
            channels_last ? lfs::core::TensorShape{height, width, size_t{3}}
                          : lfs::core::TensorShape{size_t{3}, height, width},
            lfs::core::Device::GPU, lfs::core::DataType::Float32);
        if (!source.is_valid() || !output.is_valid()) {
            return std::unexpected("failed to allocate the skysphere composite");
        }
        if (auto composited = dispatchSkyboxComposite("compositeSkyValues", skybox, full_params, {width, height},
                                                      source, nullptr, nullptr, &output, channels_last, flip_y);
            !composited) {
            return std::unexpected(composited.error());
        }
        return output;
    }

} // namespace lfs::rendering
