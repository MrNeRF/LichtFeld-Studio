/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "rendering/export_post_process.hpp"
#include "core/path_utils.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "environment_image.hpp"
#include "export_post_process_kernels.cuh"
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <format>
#include <mutex>

namespace lfs::rendering {

    namespace {

        [[nodiscard]] cudaStream_t resolveExportStream(const cudaStream_t stream) {
            if (stream != nullptr) {
                return stream;
            }
            return lfs::core::getCurrentCUDAStream();
        }

        [[nodiscard]] ExportResult<void> launchStatus(const char* const kernel_name, const cudaError_t status) {
            if (status != cudaSuccess) {
                return std::unexpected(std::format("{}: {}", kernel_name, cudaGetErrorString(status)));
            }
            return {};
        }

        struct CudaEnvironmentMapCache {
            std::mutex mutex;
            std::filesystem::path path;
            std::shared_ptr<const CudaEnvironmentMap> map;
        };

        [[nodiscard]] CudaEnvironmentMapCache& cudaEnvironmentMapCache() {
            static CudaEnvironmentMapCache cache;
            return cache;
        }

        struct SkyboxResidualCudaCache {
            std::mutex mutex;
            std::uint64_t revision = 0;
            std::uint64_t content_hash = 0;
            int width = 0;
            int height = 0;
            std::shared_ptr<const lfs::core::Tensor> res_gpu;
        };

        [[nodiscard]] SkyboxResidualCudaCache& skyboxResidualCudaCache() {
            static SkyboxResidualCudaCache cache;
            return cache;
        }

        [[nodiscard]] std::uint64_t hashSkyboxResidual(const lfs::core::SkyboxSHSnapshot& skybox) noexcept {
            std::uint64_t h = 14695981039346656037ULL;
            auto mix = [&](const std::uint64_t v) {
                h ^= v;
                h *= 1099511628211ULL;
            };
            mix(static_cast<std::uint64_t>(skybox.res_width));
            mix(static_cast<std::uint64_t>(skybox.res_height));
            const size_t n = skybox.res_rgb.size();
            mix(static_cast<std::uint64_t>(n));
            const size_t step = std::max<size_t>(1u, n / 256u);
            for (size_t i = 0; i < n; i += step) {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &skybox.res_rgb[i], sizeof(bits));
                mix(bits);
            }
            if (n > 0) {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &skybox.res_rgb[n - 1], sizeof(bits));
                mix(bits);
            }
            return h;
        }

        [[nodiscard]] ExportResult<std::shared_ptr<const lfs::core::Tensor>> getOrUploadSkyboxResidual(
            const lfs::core::SkyboxSHSnapshot& skybox,
            const cudaStream_t execution_stream) {
            if (!skybox.has_residual()) {
                return std::shared_ptr<const lfs::core::Tensor>{};
            }
            const std::uint64_t hash = hashSkyboxResidual(skybox);
            auto& cache = skyboxResidualCudaCache();
            std::lock_guard lock(cache.mutex);
            if (cache.res_gpu && cache.res_gpu->is_valid() &&
                cache.width == skybox.res_width && cache.height == skybox.res_height &&
                cache.content_hash == hash &&
                (skybox.revision == 0 || cache.revision == skybox.revision)) {
                return cache.res_gpu;
            }
            auto uploaded = std::make_shared<lfs::core::Tensor>();
            {
                lfs::core::CUDAStreamGuard guard(execution_stream);
                *uploaded = lfs::core::Tensor::from_vector(
                    skybox.res_rgb,
                    {static_cast<size_t>(skybox.res_height), static_cast<size_t>(skybox.res_width), size_t{3}},
                    lfs::core::Device::CUDA);
            }
            if (!uploaded->is_valid()) {
                return std::unexpected("failed to upload skybox residual map to CUDA");
            }
            const cudaError_t sync_status = cudaStreamSynchronize(execution_stream);
            if (sync_status != cudaSuccess) {
                return std::unexpected(std::format("failed to synchronize skybox residual upload: {} ({})",
                                                   cudaGetErrorName(sync_status),
                                                   cudaGetErrorString(sync_status)));
            }
            cache.revision = skybox.revision;
            cache.content_hash = hash;
            cache.width = skybox.res_width;
            cache.height = skybox.res_height;
            cache.res_gpu = uploaded;
            return cache.res_gpu;
        }

        void populateSkyboxResidualParams(exportpp::SkyboxCompositeParams& device_params,
                                          const lfs::core::SkyboxSHSnapshot& skybox,
                                          const lfs::core::Tensor* const res_gpu) {
            if (res_gpu != nullptr && res_gpu->is_valid() && skybox.has_residual()) {
                device_params.res_rgb = res_gpu->ptr<float>();
                device_params.res_width = skybox.res_width;
                device_params.res_height = skybox.res_height;
                device_params.res_el_min = skybox.res_el_min;
                std::memcpy(device_params.res_e1, skybox.res_e1.data(), sizeof(device_params.res_e1));
                std::memcpy(device_params.res_e2, skybox.res_e2.data(), sizeof(device_params.res_e2));
                std::memcpy(device_params.res_u, skybox.res_u.data(), sizeof(device_params.res_u));
            }
        }

        [[nodiscard]] ExportResult<void> validateBandU8Hwc(const lfs::core::Tensor& band, const char* const what) {
            if (!band.is_valid() || band.device() != lfs::core::Device::CUDA ||
                band.dtype() != lfs::core::DataType::UInt8 || band.ndim() != 3 || !band.is_contiguous() ||
                (band.size(2) != 3 && band.size(2) != 4) || band.size(0) <= 0 || band.size(1) <= 0) {
                return std::unexpected(std::format("{} must be a contiguous CUDA u8 HWC RGB/RGBA tensor", what));
            }
            return {};
        }

        [[nodiscard]] ExportResult<void> validateRgbChw(const lfs::core::Tensor& rgb, const char* const what) {
            if (!rgb.is_valid() || rgb.device() != lfs::core::Device::CUDA ||
                rgb.dtype() != lfs::core::DataType::Float32 || rgb.ndim() != 3 || !rgb.is_contiguous() ||
                rgb.size(0) != 3 || rgb.size(1) <= 0 || rgb.size(2) <= 0) {
                return std::unexpected(std::format("{} must be a contiguous CUDA float [3,H,W] tensor", what));
            }
            return {};
        }

    } // namespace

    ExportResult<std::shared_ptr<const CudaEnvironmentMap>> getOrLoadCudaEnvironmentMap(
        const std::filesystem::path& path) {
        auto image = loadEnvironmentImageShared(path);
        if (!image) {
            return std::unexpected(image.error());
        }

        auto& cache = cudaEnvironmentMapCache();
        std::lock_guard lock(cache.mutex);
        if (cache.map && cache.path == (*image)->path) {
            return cache.map;
        }

        auto map = std::make_shared<CudaEnvironmentMap>();
        map->width = (*image)->width;
        map->height = (*image)->height;
        map->display_referred = (*image)->display_referred;
        cudaStream_t upload_stream = nullptr;
        cudaError_t status = cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking);
        if (status != cudaSuccess) {
            return std::unexpected(std::format("failed to create environment upload stream: {} ({})",
                                               cudaGetErrorName(status),
                                               cudaGetErrorString(status)));
        }
        {
            lfs::core::CUDAStreamGuard stream_guard(upload_stream);
            map->pixels = lfs::core::Tensor::empty(
                {static_cast<size_t>((*image)->height),
                 static_cast<size_t>((*image)->width),
                 size_t{3}},
                lfs::core::Device::CUDA,
                lfs::core::DataType::Float32);
        }
        if (!map->pixels.is_valid()) {
            lfs::core::CudaMemoryPool::instance().release_stream(upload_stream);
            (void)cudaStreamDestroy(upload_stream);
            return std::unexpected(std::format("failed to allocate CUDA environment map {}",
                                               lfs::core::path_to_utf8((*image)->path)));
        }

        if (status == cudaSuccess) {
            status = cudaMemcpyAsync(map->pixels.data_ptr(),
                                     (*image)->pixels.data(),
                                     map->pixels.bytes(),
                                     cudaMemcpyHostToDevice,
                                     upload_stream);
        }
        if (status == cudaSuccess) {
            status = cudaStreamSynchronize(upload_stream);
        }
        // The cached tensor was allocated on this temporary lane. Sever every
        // allocator reference before destroying the stream so a later cache
        // release never dereferences a dead cudaStream_t.
        lfs::core::CudaMemoryPool::instance().release_stream(upload_stream);
        const cudaError_t destroy_status = cudaStreamDestroy(upload_stream);
        if (status != cudaSuccess) {
            return std::unexpected(std::format("failed to upload environment map {} to CUDA: {} ({})",
                                               lfs::core::path_to_utf8((*image)->path),
                                               cudaGetErrorName(status),
                                               cudaGetErrorString(status)));
        }
        if (destroy_status != cudaSuccess) {
            return std::unexpected(std::format("failed to destroy environment upload stream: {} ({})",
                                               cudaGetErrorName(destroy_status),
                                               cudaGetErrorString(destroy_status)));
        }

        cache.path = (*image)->path;
        cache.map = map;
        return cache.map;
    }

    void releaseCudaEnvironmentMapCache() {
        {
            auto& cache = cudaEnvironmentMapCache();
            std::lock_guard lock(cache.mutex);
            cache.map.reset();
            cache.path.clear();
        }
        {
            auto& cache = skyboxResidualCudaCache();
            std::lock_guard lock(cache.mutex);
            cache.res_gpu.reset();
            cache.revision = 0;
            cache.content_hash = 0;
            cache.width = 0;
            cache.height = 0;
        }
    }

    void releaseEnvironmentMapCaches() {
        releaseCudaEnvironmentMapCache();
        releaseEnvironmentImageCache();
    }

    ExportResult<void> unpackU8HwcBandToChwFloat(const lfs::core::Tensor& band_u8_hwc,
                                                 lfs::core::Tensor& rgb_chw_out,
                                                 lfs::core::Tensor* const alpha_out,
                                                 const cudaStream_t stream) {
        if (auto valid = validateBandU8Hwc(band_u8_hwc, "unpack source"); !valid) {
            return valid;
        }

        const auto height = band_u8_hwc.size(0);
        const auto width = band_u8_hwc.size(1);
        const int channels = static_cast<int>(band_u8_hwc.size(2));
        const int num_pixels = static_cast<int>(height * width);

        rgb_chw_out = lfs::core::Tensor::empty(
            {size_t{3}, static_cast<size_t>(height), static_cast<size_t>(width)},
            lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        if (!rgb_chw_out.is_valid()) {
            return std::unexpected("failed to allocate unpacked RGB band");
        }

        float* alpha_ptr = nullptr;
        if (alpha_out != nullptr) {
            *alpha_out = lfs::core::Tensor{};
            if (channels == 4) {
                *alpha_out = lfs::core::Tensor::empty(
                    {static_cast<size_t>(height), static_cast<size_t>(width)},
                    lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                if (!alpha_out->is_valid()) {
                    return std::unexpected("failed to allocate unpacked alpha band");
                }
                alpha_ptr = alpha_out->ptr<float>();
            }
        }

        return launchStatus("unpack_u8_hwc_kernel",
                            exportpp::launchUnpackU8Hwc(band_u8_hwc.ptr<unsigned char>(), num_pixels, channels,
                                                        rgb_chw_out.ptr<float>(), alpha_ptr,
                                                        resolveExportStream(stream)));
    }

    ExportResult<void> packChwFloatBandToU8Hwc(const lfs::core::Tensor& rgb_chw,
                                               const lfs::core::Tensor* const alpha,
                                               lfs::core::Tensor& band_u8_hwc_out,
                                               const cudaStream_t stream) {
        if (auto valid = validateRgbChw(rgb_chw, "pack source"); !valid) {
            return valid;
        }

        const auto height = rgb_chw.size(1);
        const auto width = rgb_chw.size(2);
        const int num_pixels = static_cast<int>(height * width);
        const bool has_alpha = alpha != nullptr && alpha->is_valid();
        if (has_alpha &&
            (alpha->device() != lfs::core::Device::CUDA || alpha->dtype() != lfs::core::DataType::Float32 ||
             !alpha->is_contiguous() || alpha->numel() != static_cast<size_t>(num_pixels))) {
            return std::unexpected("pack alpha must be a contiguous CUDA float tensor matching the band");
        }
        const int channels = has_alpha ? 4 : 3;

        band_u8_hwc_out = lfs::core::Tensor::empty(
            {static_cast<size_t>(height), static_cast<size_t>(width), static_cast<size_t>(channels)},
            lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        if (!band_u8_hwc_out.is_valid()) {
            return std::unexpected("failed to allocate packed u8 band");
        }

        return launchStatus("pack_chw_u8_hwc_kernel",
                            exportpp::launchPackChwU8Hwc(rgb_chw.ptr<float>(),
                                                         has_alpha ? alpha->ptr<float>() : nullptr,
                                                         band_u8_hwc_out.ptr<unsigned char>(), num_pixels, channels,
                                                         resolveExportStream(stream)));
    }

    ExportResult<void> compositeEnvironmentBand(const CudaEnvironmentMap& env,
                                                const EnvironmentCompositeBandParams& params,
                                                const lfs::core::Tensor& rgb_chw,
                                                const lfs::core::Tensor& alpha,
                                                lfs::core::Tensor& band_u8_hwc_out,
                                                const cudaStream_t stream) {
        if (auto valid = validateRgbChw(rgb_chw, "composite source"); !valid) {
            return valid;
        }
        if (env.width <= 0 || env.height <= 0 || !env.pixels.is_valid() ||
            env.pixels.device() != lfs::core::Device::CUDA ||
            env.pixels.dtype() != lfs::core::DataType::Float32) {
            return std::unexpected("composite environment map is not resident on CUDA");
        }

        const auto height = rgb_chw.size(1);
        const auto width = rgb_chw.size(2);
        const int num_pixels = static_cast<int>(height * width);
        if (!alpha.is_valid() || alpha.device() != lfs::core::Device::CUDA ||
            alpha.dtype() != lfs::core::DataType::Float32 || !alpha.is_contiguous() ||
            alpha.numel() != static_cast<size_t>(num_pixels)) {
            return std::unexpected("composite alpha must be a contiguous CUDA float tensor matching the band");
        }
        if (params.full_size.x != static_cast<int>(width) || params.y_offset < 0 ||
            params.y_offset + static_cast<int>(height) > params.full_size.y) {
            return std::unexpected("composite band region does not match the full image size");
        }

        band_u8_hwc_out = lfs::core::Tensor::empty(
            {static_cast<size_t>(height), static_cast<size_t>(width), size_t{3}},
            lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        if (!band_u8_hwc_out.is_valid()) {
            return std::unexpected("failed to allocate composited u8 band");
        }

        exportpp::CompositeParams device_params;
        static_assert(sizeof(device_params.rotation) == sizeof(params.camera_rotation));
        std::memcpy(device_params.rotation, &params.camera_rotation[0][0], sizeof(device_params.rotation));
        device_params.full_width = params.full_size.x;
        device_params.full_height = params.full_size.y;
        device_params.band_width = static_cast<int>(width);
        device_params.band_height = static_cast<int>(height);
        device_params.y_offset = params.y_offset;
        device_params.focal_x = params.focal_x;
        device_params.focal_y = params.focal_y;
        device_params.center_x = params.center_x;
        device_params.center_y = params.center_y;
        device_params.equirect_view = params.equirectangular_view;
        device_params.orthographic = params.orthographic;
        const float env_rot_rad = glm::radians(params.rotation_degrees);
        device_params.exposure_factor = std::exp2(params.exposure);
        device_params.env_rot_cos = std::cos(env_rot_rad);
        device_params.env_rot_sin = std::sin(env_rot_rad);
        device_params.env_width = env.width;
        device_params.env_height = env.height;
        device_params.env_display_referred = env.display_referred;

        const cudaStream_t execution_stream = resolveExportStream(stream);
        // The environment upload is complete before it enters the cache, so
        // only lifetime tracking is needed here. The band inputs may still be
        // produced elsewhere and need explicit ordering onto this stream.
        env.pixels.record_stream(execution_stream);
        rgb_chw.sync_to_stream(execution_stream);
        alpha.sync_to_stream(execution_stream);
        band_u8_hwc_out.set_stream(execution_stream);
        return launchStatus(
            "composite_environment_band_kernel",
            exportpp::launchCompositeEnvironmentBand(device_params,
                                                     env.pixels.ptr<float>(),
                                                     rgb_chw.ptr<float>(),
                                                     alpha.ptr<float>(),
                                                     band_u8_hwc_out.ptr<unsigned char>(),
                                                     execution_stream));
    }

    ExportResult<void> compositeSkyboxBand(const lfs::core::SkyboxSHSnapshot& skybox,
                                           const EnvironmentCompositeBandParams& params,
                                           const lfs::core::Tensor& rgb_chw,
                                           const lfs::core::Tensor& alpha,
                                           lfs::core::Tensor& band_u8_hwc_out,
                                           const cudaStream_t stream) {
        if (auto valid = validateRgbChw(rgb_chw, "composite source"); !valid) {
            return valid;
        }
        const auto height = rgb_chw.size(1);
        const auto width = rgb_chw.size(2);
        const int num_pixels = static_cast<int>(height * width);
        if (!alpha.is_valid() || alpha.device() != lfs::core::Device::CUDA ||
            alpha.dtype() != lfs::core::DataType::Float32 || !alpha.is_contiguous() ||
            alpha.numel() != static_cast<size_t>(num_pixels)) {
            return std::unexpected("composite alpha must be a contiguous CUDA float tensor matching the band");
        }
        if (params.full_size.x != static_cast<int>(width) || params.y_offset < 0 ||
            params.y_offset + static_cast<int>(height) > params.full_size.y) {
            return std::unexpected("composite band region does not match the full image size");
        }

        band_u8_hwc_out = lfs::core::Tensor::empty(
            {static_cast<size_t>(height), static_cast<size_t>(width), size_t{3}},
            lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
        if (!band_u8_hwc_out.is_valid()) {
            return std::unexpected("failed to allocate composited u8 band");
        }

        exportpp::SkyboxCompositeParams device_params;
        static_assert(sizeof(device_params.rotation) == sizeof(params.camera_rotation));
        static_assert(sizeof(device_params.skybox_world_to_data) == sizeof(params.skybox_world_to_data));
        static_assert(sizeof(device_params.coeffs) == sizeof(skybox.coeffs));
        std::memcpy(device_params.rotation, &params.camera_rotation[0][0], sizeof(device_params.rotation));
        std::memcpy(device_params.skybox_world_to_data, &params.skybox_world_to_data[0][0],
                    sizeof(device_params.skybox_world_to_data));
        std::memcpy(device_params.coeffs, skybox.coeffs.data(), sizeof(device_params.coeffs));
        device_params.degree = skybox.degree;
        device_params.full_width = params.full_size.x;
        device_params.full_height = params.full_size.y;
        device_params.band_width = static_cast<int>(width);
        device_params.band_height = static_cast<int>(height);
        device_params.y_offset = params.y_offset;
        device_params.focal_x = params.focal_x;
        device_params.focal_y = params.focal_y;
        device_params.center_x = params.center_x;
        device_params.center_y = params.center_y;
        device_params.equirect_view = params.equirectangular_view;
        device_params.orthographic = params.orthographic;
        const float env_rot_rad = glm::radians(params.rotation_degrees);
        device_params.exposure_factor = std::exp2(params.exposure);
        device_params.env_rot_cos = std::cos(env_rot_rad);
        device_params.env_rot_sin = std::sin(env_rot_rad);

        const cudaStream_t execution_stream = resolveExportStream(stream);
        auto res_gpu = getOrUploadSkyboxResidual(skybox, execution_stream);
        if (!res_gpu) {
            return std::unexpected(res_gpu.error());
        }
        if (*res_gpu) {
            (*res_gpu)->record_stream(execution_stream);
        }
        populateSkyboxResidualParams(device_params, skybox, res_gpu->get());
        rgb_chw.sync_to_stream(execution_stream);
        alpha.sync_to_stream(execution_stream);
        band_u8_hwc_out.set_stream(execution_stream);
        return launchStatus(
            "composite_skybox_band_kernel",
            exportpp::launchCompositeSkyboxBand(device_params,
                                                rgb_chw.ptr<float>(),
                                                alpha.ptr<float>(),
                                                band_u8_hwc_out.ptr<unsigned char>(),
                                                execution_stream));
    }

    ExportResult<lfs::core::Tensor> compositeSkyboxOverRgbaFloat(
        const lfs::core::SkyboxSHSnapshot& skybox,
        const EnvironmentCompositeBandParams& params,
        const lfs::core::Tensor& rgba_float,
        const bool flip_y,
        const cudaStream_t stream) {
        if (!rgba_float.is_valid() || rgba_float.ndim() != 3 ||
            rgba_float.dtype() != lfs::core::DataType::Float32) {
            return std::unexpected("skysphere composite requires a 3D float32 RGBA tensor");
        }
        const bool is_hwc = rgba_float.size(2) == 4;
        const bool is_chw = !is_hwc && rgba_float.size(0) == 4;
        if (!is_hwc && !is_chw) {
            return std::unexpected("skysphere composite requires 4 RGBA channels");
        }
        const int height = static_cast<int>(is_hwc ? rgba_float.size(0) : rgba_float.size(1));
        const int width = static_cast<int>(is_hwc ? rgba_float.size(1) : rgba_float.size(2));
        if (width <= 0 || height <= 0) {
            return std::unexpected("skysphere composite requires positive image dimensions");
        }

        const auto src_cuda = (rgba_float.device() == lfs::core::Device::CUDA
                                   ? rgba_float
                                   : rgba_float.cuda())
                                  .contiguous();
        if (!src_cuda.is_valid()) {
            return std::unexpected("failed to upload RGBA tensor to CUDA for skysphere composite");
        }

        const lfs::core::TensorShape out_shape =
            is_hwc ? lfs::core::TensorShape{static_cast<size_t>(height), static_cast<size_t>(width), size_t{3}}
                   : lfs::core::TensorShape{size_t{3}, static_cast<size_t>(height), static_cast<size_t>(width)};
        auto rgb_out = lfs::core::Tensor::empty(out_shape, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        if (!rgb_out.is_valid()) {
            return std::unexpected("failed to allocate composited RGB tensor");
        }

        exportpp::SkyboxCompositeParams device_params;
        std::memcpy(device_params.rotation, &params.camera_rotation[0][0], sizeof(device_params.rotation));
        std::memcpy(device_params.skybox_world_to_data, &params.skybox_world_to_data[0][0],
                    sizeof(device_params.skybox_world_to_data));
        std::memcpy(device_params.coeffs, skybox.coeffs.data(), sizeof(device_params.coeffs));
        device_params.degree = skybox.degree;
        device_params.full_width = params.full_size.x > 0 ? params.full_size.x : width;
        device_params.full_height = params.full_size.y > 0 ? params.full_size.y : height;
        device_params.band_width = width;
        device_params.band_height = height;
        device_params.y_offset = params.y_offset;
        device_params.sample_stride = params.sample_stride;
        device_params.focal_x = params.focal_x;
        device_params.focal_y = params.focal_y;
        device_params.center_x = params.center_x;
        device_params.center_y = params.center_y;
        device_params.equirect_view = params.equirectangular_view;
        device_params.orthographic = params.orthographic;
        const float env_rot_rad = glm::radians(params.rotation_degrees);
        device_params.exposure_factor = std::exp2(params.exposure);
        device_params.env_rot_cos = std::cos(env_rot_rad);
        device_params.env_rot_sin = std::sin(env_rot_rad);

        const cudaStream_t execution_stream = resolveExportStream(stream);
        auto res_gpu = getOrUploadSkyboxResidual(skybox, execution_stream);
        if (!res_gpu) {
            return std::unexpected(res_gpu.error());
        }
        if (*res_gpu) {
            (*res_gpu)->record_stream(execution_stream);
        }
        populateSkyboxResidualParams(device_params, skybox, res_gpu->get());
        src_cuda.sync_to_stream(execution_stream);
        rgb_out.set_stream(execution_stream);
        if (auto status = launchStatus(
                "composite_skybox_rgba_float_kernel",
                exportpp::launchCompositeSkyboxRgbaFloat(device_params,
                                                         src_cuda.ptr<float>(),
                                                         rgb_out.ptr<float>(),
                                                         is_hwc,
                                                         flip_y,
                                                         execution_stream));
            !status) {
            return std::unexpected(status.error());
        }
        return rgb_out;
    }

} // namespace lfs::rendering
