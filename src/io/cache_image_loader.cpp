/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/cache_image_loader.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/mask_normalization.hpp"
#include "core/cuda/undistort/undistort.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/pinned_memory_allocator.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "cuda/masked_image_fill.hpp"
#include "io/cuda/image_format_kernels.cuh"
#include "io/nvcodec_image_loader.hpp"
#include "io/video/cube_lut.cuh"
#include <stb_image.h>

#include <algorithm>
#include <bit>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <tuple>
#include <type_traits>

#ifdef __linux__
#include <sys/sysinfo.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace lfs::io {

    std::size_t get_total_physical_memory() {
#ifdef __linux__
        struct sysinfo info;
        if (sysinfo(&info) == 0) {
            return info.totalram * info.mem_unit;
        }
#elif defined(_WIN32)
        MEMORYSTATUSEX mem_info;
        mem_info.dwLength = sizeof(MEMORYSTATUSEX);
        if (GlobalMemoryStatusEx(&mem_info)) {
            return mem_info.ullTotalPhys;
        }
#endif
        return DEFAULT_FALLBACK_MEMORY_GB * BYTES_PER_GB;
    }

    HostMemorySnapshot get_host_memory_snapshot() {
        HostMemorySnapshot snap;
#ifdef __linux__
        std::ifstream meminfo(lfs::core::native_fs::native_path("/proc/meminfo"));
        if (meminfo.is_open()) {
            bool got_total = false;
            bool got_avail = false;
            bool got_swap_total = false;
            bool got_swap_free = false;
            std::string line;
            while (std::getline(meminfo, line)) {
                auto parse_kb = [&](const char* prefix, std::size_t& out, bool& flag) {
                    const std::size_t len = std::strlen(prefix);
                    if (!flag && line.compare(0, len, prefix) == 0) {
                        std::istringstream iss(line.substr(len));
                        std::size_t value_kb = 0;
                        if (iss >> value_kb) {
                            out = value_kb * 1024;
                            flag = true;
                        }
                    }
                };
                parse_kb("MemTotal:", snap.total_ram, got_total);
                parse_kb("MemAvailable:", snap.available_ram, got_avail);
                parse_kb("SwapTotal:", snap.total_swap, got_swap_total);
                parse_kb("SwapFree:", snap.free_swap, got_swap_free);
                if (got_total && got_avail && got_swap_total && got_swap_free) {
                    break;
                }
            }
            if (got_total && got_avail) {
                return snap;
            }
        }
        struct sysinfo info;
        if (sysinfo(&info) == 0) {
            if (snap.total_ram == 0)
                snap.total_ram = info.totalram * info.mem_unit;
            if (snap.available_ram == 0)
                snap.available_ram = info.freeram * info.mem_unit;
            if (snap.total_swap == 0)
                snap.total_swap = info.totalswap * info.mem_unit;
            if (snap.free_swap == 0)
                snap.free_swap = info.freeswap * info.mem_unit;
            return snap;
        }
#elif defined(_WIN32)
        MEMORYSTATUSEX mem_info;
        mem_info.dwLength = sizeof(MEMORYSTATUSEX);
        if (GlobalMemoryStatusEx(&mem_info)) {
            snap.total_ram = static_cast<std::size_t>(mem_info.ullTotalPhys);
            snap.available_ram = static_cast<std::size_t>(mem_info.ullAvailPhys);
            if (mem_info.ullTotalPageFile > 0) {
                snap.total_swap = static_cast<std::size_t>(mem_info.ullTotalPageFile);
                snap.free_swap = static_cast<std::size_t>(mem_info.ullAvailPageFile);
            }
            return snap;
        }
#endif
        if (snap.total_ram == 0)
            snap.total_ram = DEFAULT_FALLBACK_MEMORY_GB * BYTES_PER_GB;
        if (snap.available_ram == 0)
            snap.available_ram = DEFAULT_FALLBACK_AVAILABLE_GB * BYTES_PER_GB;
        return snap;
    }

    std::size_t get_available_physical_memory() {
        return get_host_memory_snapshot().available_ram;
    }

    double get_memory_usage_ratio() {
        const std::size_t total = get_total_physical_memory();
        if (total == 0)
            return 1.0;
        const std::size_t available = get_available_physical_memory();
        return 1.0 - (static_cast<double>(available) / static_cast<double>(total));
    }

    void CacheLoader::update_cache_params(bool use_cpu_memory, int num_expected_images,
                                          float min_cpu_free_GB, float min_cpu_free_memory_ratio,
                                          bool print_cache_status, int print_status_freq_num) {
        use_cpu_memory_ = use_cpu_memory;
        num_expected_images_ = num_expected_images;
        min_cpu_free_GB_ = min_cpu_free_GB;
        min_cpu_free_memory_ratio_ = min_cpu_free_memory_ratio;
        print_cache_status_ = print_cache_status;
        print_status_freq_num_ = print_status_freq_num;
    }

    std::unique_ptr<CacheLoader> CacheLoader::instance_ = nullptr;
    std::once_flag CacheLoader::init_flag_;

    CacheLoader& CacheLoader::getInstance(bool use_cpu_memory) {
        std::call_once(init_flag_, [&]() {
            instance_.reset(new CacheLoader(use_cpu_memory));
        });
        return *instance_;
    }

    CacheLoader& CacheLoader::getInstance() {
        if (!instance_) {
            throw std::runtime_error("CacheLoader not initialized");
        }
        return *instance_;
    }

    CacheLoader::CacheLoader(bool use_cpu_memory)
        : use_cpu_memory_(use_cpu_memory) {
        min_cpu_free_memory_ratio_ = std::clamp(min_cpu_free_memory_ratio_, 0.0f, 1.0f);
    }

    void CacheLoader::reset_cache() {
        clear_cpu_cache();
        cache_mode_ = CacheMode::Undetermined;
        num_expected_images_ = 0;
        warned_8bit_input_lut_ = false;
    }

    void CacheLoader::clear_cpu_cache() {
        {
            std::lock_guard lock(cpu_cache_mutex_);
            cpu_cache_.clear();
        }
        {
            std::lock_guard lock(jpeg_blob_mutex_);
            jpeg_blob_cache_.clear();
        }
    }

    bool CacheLoader::has_sufficient_memory(std::size_t required_bytes) const {
        const std::size_t available = get_available_physical_memory();
        const std::size_t total = get_total_physical_memory();
        const std::size_t min_free_bytes = (std::max)(static_cast<std::size_t>(total * min_cpu_free_memory_ratio_),
                                                      static_cast<std::size_t>(min_cpu_free_GB_ * BYTES_PER_GB));
        return available > required_bytes + min_free_bytes;
    }

    void CacheLoader::evict_until_satisfied() {
        const std::size_t total = get_total_physical_memory();
        const std::size_t min_free_bytes = (std::max)(static_cast<std::size_t>(total * min_cpu_free_memory_ratio_),
                                                      static_cast<std::size_t>(min_cpu_free_GB_ * BYTES_PER_GB));

        while (get_available_physical_memory() <= min_free_bytes) {
            std::lock_guard lock(cpu_cache_mutex_);
            if (cpu_cache_.empty())
                break;

            auto oldest = std::min_element(cpu_cache_.begin(), cpu_cache_.end(),
                                           [](const auto& a, const auto& b) { return a.second.last_access < b.second.last_access; });
            cpu_cache_.erase(oldest);
        }
    }

    void CacheLoader::evict_if_needed(std::size_t required_bytes) {
        while (!cpu_cache_.empty() && !has_sufficient_memory(required_bytes)) {
            auto oldest = std::min_element(cpu_cache_.begin(), cpu_cache_.end(),
                                           [](const auto& a, const auto& b) { return a.second.last_access < b.second.last_access; });
            if (oldest == cpu_cache_.end())
                break;
            cpu_cache_.erase(oldest);
        }
    }

    std::size_t CacheLoader::get_cpu_cache_size() const {
        std::size_t total = 0;
        for (const auto& [key, data] : cpu_cache_) {
            total += data.size_bytes;
        }
        return total;
    }

    std::string CacheLoader::generate_cache_key(
        const std::filesystem::path& path,
        const LoadParams& params,
        const bool include_output_format) const {
        const std::string input_lut_suffix =
            params.input_lut
                ? std::format("_lut{:016x}_{}", params.input_lut->contentHash(),
                              params.output_uint8 ? "u8" : "f")
                : std::string{};
        const auto mask_suffix = [&]() -> std::string {
            if (!params.mask_grayscale)
                return {};
            std::string suffix = "_mask";
            std::error_code ec;
            const auto sz = lfs::core::native_fs::file_size(path, ec);
            if (!ec)
                suffix += "#" + std::to_string(sz);
            ec.clear();
            const auto mtime = lfs::core::native_fs::last_write_time(path, ec);
            if (!ec)
                suffix += "@" + std::to_string(mtime.time_since_epoch().count());
            return suffix;
        };
        if (params.undistort) {
            constexpr std::uint64_t offset = 14695981039346656037ULL;
            constexpr std::uint64_t prime = 1099511628211ULL;
            std::uint64_t hash = offset;
            const auto mix = [&](const std::uint64_t value) {
                for (int byte = 0; byte < 8; ++byte) {
                    hash ^= (value >> (byte * 8)) & 0xffULL;
                    hash *= prime;
                }
            };
            const auto mix_float = [&](const float value) {
                mix(std::bit_cast<std::uint32_t>(value));
            };
            const auto& undistort = *params.undistort;
            const auto grid = lfs::core::compute_undistort_grid(
                undistort, params.resize_factor, params.max_width);
            mix(4);
            mix(static_cast<std::uint64_t>(params.resize_factor));
            mix(static_cast<std::uint64_t>(params.max_width));
            mix(params.output_uint8 ? 8 : 16);
            mix(static_cast<std::uint64_t>(undistort.src_width));
            mix(static_cast<std::uint64_t>(undistort.src_height));
            mix(static_cast<std::uint64_t>(grid.width));
            mix(static_cast<std::uint64_t>(grid.height));
            mix(static_cast<std::uint64_t>(undistort.model_type));
            mix(static_cast<std::uint64_t>(undistort.num_distortion));
            mix_float(undistort.src_fx);
            mix_float(undistort.src_fy);
            mix_float(undistort.src_cx);
            mix_float(undistort.src_cy);
            mix_float(undistort.dst_fx * grid.scale_x);
            mix_float(undistort.dst_fy * grid.scale_y);
            mix_float(undistort.dst_cx * grid.scale_x);
            mix_float(undistort.dst_cy * grid.scale_y);
            for (int i = 0; i < undistort.num_distortion; ++i)
                mix_float(undistort.distortion[i]);
            if (is_view(undistort)) {
                for (const float value : undistort.view_rotation)
                    mix_float(value);
            }
            std::ostringstream key;
            key << lfs::core::path_to_utf8(path) << ":udr4_" << std::hex << hash;
            if (include_output_format)
                key << (params.output_uint8 ? "_u8" : "_f32");
            key << input_lut_suffix;
            return key.str() + mask_suffix();
        }
        auto key = std::format("{}:rf{}_mw{}", lfs::core::path_to_utf8(path), params.resize_factor, params.max_width);
        if (include_output_format)
            key += params.output_uint8 ? "_u8" : "_f32";
        key += input_lut_suffix;
        return key + mask_suffix();
    }

    namespace {

        lfs::core::Tensor quantize_rgb_to_u16_grid(
            const lfs::core::Tensor& tensor, const cudaStream_t stream) {
            const size_t channels = tensor.shape()[0];
            const size_t height = tensor.shape()[1];
            const size_t width = tensor.shape()[2];
            auto hwc = tensor.permute({1, 2, 0}).contiguous();
            auto quantized = lfs::core::Tensor::empty(
                {height, width, channels}, lfs::core::Device::CUDA,
                lfs::core::DataType::Float16);
            auto restored = lfs::core::Tensor::empty(
                {height, width, channels}, lfs::core::Device::CUDA,
                lfs::core::DataType::Float32);
            cuda::launch_float32_hwc_to_uint16_hwc(
                hwc.ptr<float>(), reinterpret_cast<uint16_t*>(quantized.data_ptr()),
                height, width, channels, stream);
            cuda::launch_uint16_hwc_to_float32_hwc(
                reinterpret_cast<const uint16_t*>(quantized.data_ptr()), restored.ptr<float>(),
                height, width, channels, stream);
            return restored.permute({2, 0, 1}).contiguous();
        }

        constexpr int LANCZOS_KERNEL_SIZE = 2;

        void synchronize_decode_stream(const cudaStream_t stream) {
            if (const auto status = cudaStreamSynchronize(stream); status != cudaSuccess)
                throw std::runtime_error(std::string("CPU-decoded image upload failed: ") + cudaGetErrorString(status));
        }

        // Float16 is only a 2-byte container for uint16 samples (no UInt16 dtype).
        template <typename T>
        lfs::core::Tensor upload_hwc(const T* data, const int width, const int height, const int channels,
                                     const cudaStream_t stream) {
            using namespace lfs::core;
            const TensorShape shape({static_cast<size_t>(height), static_cast<size_t>(width), static_cast<size_t>(channels)});
            const DataType dtype = std::is_same_v<T, float>      ? DataType::Float32
                                   : std::is_same_v<T, uint16_t> ? DataType::Float16
                                                                 : DataType::UInt8;
            const size_t bytes = shape.elements() * sizeof(T);
            // Stage pageable decoder buffers through pinned host memory so H2D stays
            // truly async on `stream` without stalling stream 0 or Vulkan interop.
            if (bytes > 0) {
                if (void* pinned = PinnedMemoryAllocator::instance().allocate(bytes)) {
                    std::memcpy(pinned, data, bytes);
                    const CUDAStreamGuard stream_guard(stream);
                    auto gpu = Tensor::empty(shape, Device::CUDA, dtype);
                    const cudaStream_t copy_stream = stream ? stream : gpu.stream();
                    gpu.set_stream(copy_stream);
                    const cudaError_t status = cudaMemcpyAsync(
                        gpu.data_ptr(), pinned, bytes, cudaMemcpyHostToDevice, copy_stream);
                    PinnedMemoryAllocator::instance().deallocate(pinned, copy_stream);
                    if (status == cudaSuccess) {
                        gpu.set_name("io.image.gpu_staging");
                        return gpu;
                    }
                    throw std::runtime_error(std::string("Pinned image upload failed: ") + cudaGetErrorString(status));
                }
            }
            const auto cpu = Tensor::from_blob(const_cast<T*>(data), shape, Device::CPU, dtype);
            auto gpu = cpu.to(Device::CUDA, stream);
            // Pageable fallback reads directly from `data`; wait before returning so
            // callers can free the host buffer without requiring hwc_to_chw to sync.
            synchronize_decode_stream(gpu.stream());
            gpu.set_name("io.image.gpu_staging");
            return gpu;
        }

        lfs::core::Tensor float_chw_to_uint8(const lfs::core::Tensor& image, const cudaStream_t stream) {
            using namespace lfs::core;
            auto output = Tensor::empty(image.shape(), Device::CUDA, DataType::UInt8);
            output.set_stream(stream);
            image.sync_to_stream(stream);
            cuda::launch_float32_chw_to_uint8_chw(
                image.ptr<float>(), output.ptr<uint8_t>(),
                image.shape()[1], image.shape()[2], image.shape()[0], stream);
            return output;
        }

        lfs::core::Tensor lanczos_to_chw(const lfs::core::Tensor& hwc, const int target_width, const int target_height,
                                         const cudaStream_t stream, const bool exact_mask_alpha = false) {
            hwc.sync_to_stream(stream);
            auto resized = lfs::core::lanczos_resize(hwc, target_height, target_width, LANCZOS_KERNEL_SIZE, stream, exact_mask_alpha);
            if (!resized.is_valid())
                throw std::runtime_error("GPU Lanczos resize failed for CPU-decoded image");
            return resized;
        }

        // Runs on `requested_stream` asynchronously when the caller supplies one
        // (pinned upload + pool-tracked staging stay stream-ordered with no host
        // stall). Synchronizes only when no explicit stream was requested.
        lfs::core::Tensor hwc_to_chw(const lfs::core::Tensor& hwc, const int resize_factor, const int max_width,
                                     const bool output_uint8, const cudaStream_t requested_stream, const bool exact_mask_alpha = false) {
            using namespace lfs::core;
            const size_t H = hwc.shape()[0];
            const size_t W = hwc.shape()[1];
            const size_t C = hwc.shape()[2];
            const bool sixteen_bit = hwc.dtype() == DataType::Float16;
            const auto [target_width, target_height] = resized_image_dimensions(
                static_cast<int>(W), static_cast<int>(H), resize_factor, max_width);
            const cudaStream_t stream = requested_stream ? requested_stream : hwc.stream();
            const cudaStream_t caller_stream = getCurrentCUDAStream();
            const CUDAStreamGuard stream_guard(stream);
            hwc.sync_to_stream(stream);
            Tensor output;
            if (static_cast<size_t>(target_width) != W || static_cast<size_t>(target_height) != H) {
                Tensor source = hwc;
                if (sixteen_bit) {
                    source = Tensor::empty(hwc.shape(), Device::CUDA, DataType::Float32);
                    source.set_stream(stream);
                    cuda::launch_uint16_hwc_to_float32_hwc(
                        static_cast<const uint16_t*>(hwc.data_ptr()), source.ptr<float>(), H, W, C, stream, exact_mask_alpha);
                }
                const auto resized = lanczos_to_chw(source, target_width, target_height, stream, exact_mask_alpha);
                output = output_uint8 ? float_chw_to_uint8(resized, stream) : resized;
            } else if (hwc.dtype() == DataType::Float32) {
                output = hwc.permute({2, 0, 1}).contiguous();
                if (output_uint8)
                    output = float_chw_to_uint8(output, stream);
            } else {
                output = Tensor::empty(TensorShape({C, H, W}), Device::CUDA,
                                       output_uint8 ? DataType::UInt8 : DataType::Float32);
                output.set_stream(stream);
                if (sixteen_bit && output_uint8) {
                    cuda::launch_uint16_hwc_to_uint8_chw(
                        static_cast<const uint16_t*>(hwc.data_ptr()), output.ptr<uint8_t>(), H, W, C, stream);
                } else if (sixteen_bit) {
                    cuda::launch_uint16_hwc_to_float32_chw(
                        static_cast<const uint16_t*>(hwc.data_ptr()), output.ptr<float>(), H, W, C, stream, exact_mask_alpha);
                } else if (output_uint8) {
                    cuda::launch_uint8_hwc_to_uint8_chw(hwc.ptr<uint8_t>(), output.ptr<uint8_t>(), H, W, C, stream);
                } else {
                    cuda::launch_uint8_hwc_to_float32_chw(hwc.ptr<uint8_t>(), output.ptr<float>(), H, W, C, stream, exact_mask_alpha);
                }
            }
            if (!requested_stream) {
                synchronize_decode_stream(stream);
                output.set_stream(caller_stream);
            }
            return output;
        }

        // Undistorts and applies the input LUT in floating point, then rounds to the requested format.
        // Every tensor here, the result included, lives on the caller's stream, which the kernels run on.
        lfs::core::Tensor finish_cached_rgb(lfs::core::Tensor tensor, const LoadParams& params) {
            using namespace lfs::core;
            const auto stream = static_cast<cudaStream_t>(params.cuda_stream);
            const CUDAStreamGuard guard(stream);
            if (tensor.dtype() == DataType::UInt8) {
                tensor = tensor.to(DataType::Float32) / 255.0f;
            }
            if (params.undistort) {
                // A LUT's input domain may reach beyond [0, 1].
                tensor = (params.input_lut ? tensor : tensor.clamp(0.0f, 1.0f)).contiguous();
                const auto scaled = lfs::core::prepare_undistort_params(
                    *params.undistort,
                    static_cast<int>(tensor.shape()[2]),
                    static_cast<int>(tensor.shape()[1]),
                    params.resize_factor,
                    params.max_width);
                tensor = lfs::core::undistort_image(tensor, scaled, stream);
            }
            if (params.input_lut) {
                tensor = tensor.contiguous();
                tensor.sync_to_stream(stream);
                tensor.set_stream(stream);
                video::applyCubeLutChwCuda(tensor.ptr<float>(), tensor.ptr<float>(), tensor.shape()[2],
                                           tensor.shape()[1], *params.input_lut, stream);
            }
            if (params.output_uint8) {
                auto uint8_tensor = Tensor::empty(tensor.shape(), Device::CUDA, DataType::UInt8);
                lfs::io::cuda::launch_float32_chw_to_uint8_chw(
                    tensor.ptr<float>(),
                    uint8_tensor.ptr<uint8_t>(),
                    tensor.shape()[1],
                    tensor.shape()[2],
                    tensor.shape()[0],
                    stream);
                tensor = std::move(uint8_tensor);
            } else {
                tensor = quantize_rgb_to_u16_grid(tensor, stream);
            }
            return tensor;
        }

        // [3,H,W] in floating point, where float files keep their range and 16-bit files every level.
        // Undistortion consumes source pixels at their original resolution.
        lfs::core::Tensor load_rgb_float_cpu_decoded(const std::filesystem::path& path, const LoadParams& params) {
            using namespace lfs::core;
            const auto stream = static_cast<cudaStream_t>(params.cuda_stream);
            const CUDAStreamGuard guard(stream);
            auto [data, width, height, channels] = load_image_float(path);
            const std::unique_ptr<float, decltype(&free_image_float)> pixels(data, &free_image_float);
            if (!pixels || width <= 0 || height <= 0 || channels <= 0)
                throw std::runtime_error("Failed to decode image: " + path_to_utf8(path));
            auto image = Tensor::from_blob(pixels.get(),
                                           TensorShape({static_cast<size_t>(height), static_cast<size_t>(width),
                                                        static_cast<size_t>(channels)}),
                                           Device::CPU, DataType::Float32)
                             .to(Device::CUDA, stream);
            synchronize_decode_stream(stream);
            if (channels < 3) {
                const auto gray = image.slice(2, 0, 1).contiguous();
                image = Tensor::cat({gray, gray, gray}, 2);
            } else if (channels > 3) {
                image = image.slice(2, 0, 3).contiguous();
            }
            if (params.masked_fill)
                fill_masked_image(image, *params.masked_fill, stream);
            const auto [target_width, target_height] = resized_image_dimensions(
                width, height, params.undistort ? 1 : params.resize_factor, params.undistort ? 0 : params.max_width);
            return target_width == width && target_height == height
                       ? image.permute({2, 0, 1}).contiguous()
                       : lanczos_to_chw(image, target_width, target_height, stream);
        }

    } // namespace

    void warn_about_8bit_input_lut(const std::filesystem::path& path, std::atomic<bool>& warned) {
        if (warned.load(std::memory_order_relaxed) || lfs::core::image_quantization_step(path) != 1.0f / 255.0f)
            return;
        if (!warned.exchange(true))
            LOG_WARN("The input LUT converts 8-bit images, which can show banding in the shadows. "
                     "Importing the 10-bit video with the same input color, or 16-bit images, avoids it.");
    }

    const char* masked_image_fill_error() {
        const auto& localization = lfs::event::LocalizationManager::getInstance();
        return localization.hasKey("io.mask_fill_failed") ? LOC("io.mask_fill_failed")
                                                          : "Unable to prepare this image for masked training.";
    }

    lfs::core::Tensor upload_rgb_image(const unsigned char* data, const int width, const int height, const int channels,
                                       const LoadParams& params) {
        assert(data && channels == 3);
        const auto stream = static_cast<cudaStream_t>(params.cuda_stream);
        auto staging = upload_hwc(data, width, height, channels, stream);
        if (params.masked_fill)
            fill_masked_image(staging, *params.masked_fill, staging.stream());
        return hwc_to_chw(staging, params.resize_factor, params.max_width, params.output_uint8, stream);
    }

    lfs::core::Tensor upload_rgb_image(const std::uint16_t* data, const int width, const int height, const int channels,
                                       const LoadParams& params) {
        assert(data && channels == 3);
        const auto stream = static_cast<cudaStream_t>(params.cuda_stream);
        auto staging = upload_hwc(data, width, height, channels, stream);
        if (params.masked_fill)
            fill_masked_image(staging, *params.masked_fill, staging.stream());
        return hwc_to_chw(staging, params.resize_factor, params.max_width, params.output_uint8, stream);
    }

    lfs::core::Tensor load_rgb_image_cpu_decoded(
        const std::filesystem::path& path, const LoadParams& params, const bool decode_16bit) {
        const auto require_rgb = [&](const void* data, const int channels) {
            if (!data || channels != 3)
                throw std::runtime_error("Failed to decode image: " + lfs::core::path_to_utf8(path));
        };
        if (params.input_lut)
            return finish_cached_rgb(load_rgb_float_cpu_decoded(path, params), params);
        if (params.undistort && !decode_16bit && lfs::core::image_quantization_step(path) == 1.0f / 255.0f) {
            // An 8-bit file decodes at 8 bits; the device widens it to the samples a 16-bit decode gives.
            auto [data, width, height, channels] = lfs::core::load_image(path, 1, 0);
            const std::unique_ptr<unsigned char, decltype(&lfs::core::free_image)> owned(data, &lfs::core::free_image);
            require_rgb(data, channels);
            const auto stream = static_cast<cudaStream_t>(params.cuda_stream);
            const auto bytes = upload_hwc(owned.get(), width, height, channels, stream);
            auto staging = lfs::core::Tensor::empty(bytes.shape(), lfs::core::Device::CUDA, lfs::core::DataType::Float16);
            staging.set_stream(bytes.stream());
            cuda::launch_uint8_to_uint16(bytes.ptr<uint8_t>(), static_cast<uint16_t*>(staging.data_ptr()),
                                         bytes.numel(), bytes.stream());
            if (params.masked_fill)
                fill_masked_image(staging, *params.masked_fill, staging.stream());
            return finish_cached_rgb(hwc_to_chw(staging, 1, 0, false, stream), params);
        }
        if (decode_16bit || params.undistort) {
            auto [data, width, height, channels] = lfs::core::load_image_u16(path, 1, 0);
            const std::unique_ptr<uint16_t, decltype(&lfs::core::free_image)> owned(data, &lfs::core::free_image);
            require_rgb(data, channels);
            if (params.undistort) {
                // The mapping consumes source pixels at their original resolution.
                auto raw = params;
                raw.resize_factor = 1;
                raw.max_width = 0;
                raw.output_uint8 = false;
                return finish_cached_rgb(upload_rgb_image(owned.get(), width, height, channels, raw), params);
            }
            return upload_rgb_image(owned.get(), width, height, channels, params);
        }
        auto [data, width, height, channels] = lfs::core::load_image(path, 1, 0);
        const std::unique_ptr<unsigned char, decltype(&lfs::core::free_image)> owned(data, &lfs::core::free_image);
        require_rgb(data, channels);
        return upload_rgb_image(owned.get(), width, height, channels, params);
    }

    lfs::core::Tensor load_mask_image_cpu_decoded(const std::filesystem::path& path, const LoadParams& params) {
        using namespace lfs::core;
        const auto stream = static_cast<cudaStream_t>(params.cuda_stream);
        const CUDAStreamGuard guard(stream);
        auto extension = lfs::core::path_to_utf8(path.extension());
        std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char ch) {
            return static_cast<char>(std::tolower(ch));
        });
        if (extension == ".tif" || extension == ".tiff") {
            // The pipeline, Camera and source-RGB fill all need the same UInt16
            // source values before resizing onto the existing byte cache grid.
            std::tuple<float*, int, int, int> decoded{nullptr, 0, 0, 0};
            try {
                decoded = load_image_float(path);
            } catch (...) {
                LOG_DEBUG("TIFF mask precision decode unavailable; retrying the regular decoder");
            }
            auto [data, width, height, channels] = decoded;
            const std::unique_ptr<float, decltype(&free_image_float)> pixels(data, &free_image_float);
            if (pixels && width > 0 && height > 0 && channels > 0) {
                const auto cpu = Tensor::from_blob(
                    pixels.get(), TensorShape({static_cast<size_t>(height), static_cast<size_t>(width), static_cast<size_t>(channels)}),
                    Device::CPU, DataType::Float32);
                const auto image = cpu.to(Device::CUDA, stream);
                synchronize_decode_stream(stream);
                const auto first = image.slice(2, 0, 1).squeeze(2);
                auto source = channels < 3
                                  ? first.contiguous()
                                  : (first * 77.0f + image.slice(2, 1, 2).squeeze(2) * 150.0f +
                                     image.slice(2, 2, 3).squeeze(2) * 29.0f) /
                                        256.0f;
                const auto [target_w, target_h] = resized_image_dimensions(width, height, params.resize_factor, params.max_width);
                if (target_w != width || target_h != height)
                    source = lanczos_resize_grayscale(source, target_h, target_w, 2, stream, true);
                synchronize_decode_stream(stream);
                source.set_stream(getCurrentCUDAStream());
                return source.unsqueeze(0);
            }
            // An unusual TIFF still gets the pre-existing byte-decoder fallback.
        }
        int width = 0, height = 0, channels = 0;
        const std::unique_ptr<std::FILE, decltype(&std::fclose)> file(lfs::core::open_file(path, "rb"), &std::fclose);
        const std::unique_ptr<unsigned char, decltype(&stbi_image_free)> gray(
            file ? stbi_load_from_file(file.get(), &width, &height, &channels, 1) : nullptr, &stbi_image_free);
        Tensor cpu;
        if (gray) {
            cpu = Tensor::empty({static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CPU, DataType::UInt8);
            std::memcpy(cpu.data_ptr(), gray.get(), cpu.bytes());
        } else {
            // Preserve codecs accepted by the regular image loader but not stb.
            auto [data, w, h, c] = load_image(path, 1, 0);
            const std::unique_ptr<unsigned char, decltype(&free_image)> rgb(data, &free_image);
            if (!data || c != 3)
                throw std::runtime_error(std::string(lfs::event::LocalizationManager::getInstance().hasKey("io.mask_decode_failed")
                                                         ? LOC("io.mask_decode_failed")
                                                         : "Failed to decode mask") +
                                         ": " + path_to_utf8(path));
            width = w;
            height = h;
            cpu = Tensor::empty({static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CPU, DataType::UInt8);
            auto* output = cpu.ptr<uint8_t>();
            for (size_t i = 0; i < cpu.numel(); ++i)
                output[i] = static_cast<uint8_t>((77 * data[i * 3] + 150 * data[i * 3 + 1] + 29 * data[i * 3 + 2]) >> 8);
        }
        const auto bytes = cpu.to(Device::CUDA, stream);
        const auto [target_w, target_h] = resized_image_dimensions(width, height, params.resize_factor, params.max_width);
        auto mask = target_w == width && target_h == height
                        ? lfs::core::cuda::normalize_mask_bytes(bytes)
                        : lanczos_resize_grayscale(bytes, target_h, target_w, 2, stream, true);
        synchronize_decode_stream(stream);
        mask.set_stream(getCurrentCUDAStream());
        return mask.unsqueeze(0);
    }

    lfs::core::Tensor load_rgba_image_cpu_decoded(
        const std::filesystem::path& path, const int resize_factor, const int max_width, void* const cuda_stream,
        const bool decode_16bit, const bool exact_mask_alpha, const MaskedImageFill* masked_fill,
        const lfs::core::MaskSampling mask_sampling, const bool invert_three_class_alpha, const bool decode_float) {
        using namespace lfs::core;
        const auto stream = static_cast<cudaStream_t>(cuda_stream);
        const auto finish = [&](const auto* data, const int width, const int height, const int channels) {
            if (!data || channels != 4)
                throw std::runtime_error("Failed to decode RGBA image: " + path_to_utf8(path));
            auto staging = upload_hwc(data, width, height, channels, stream);
            if (masked_fill)
                fill_masked_image(staging, *masked_fill, staging.stream());
            auto resized = hwc_to_chw(staging, resize_factor, max_width, false, stream, exact_mask_alpha);
            if (mask_sampling == MaskSampling::Continuous)
                return resized;

            const auto [target_width, target_height] =
                resized_image_dimensions(width, height, resize_factor, max_width);
            auto alpha = target_width == width && target_height == height
                             ? resized.slice(0, 3, 4).squeeze(0).contiguous()
                             : hwc_to_chw(
                                   staging.slice(2, 3, 4).contiguous(), 1, 0, false, stream, exact_mask_alpha)
                                   .squeeze(0);
            if (invert_three_class_alpha) {
                alpha.sync_to_stream(stream);
                cuda::launch_mask_invert(
                    alpha.template ptr<float>(), alpha.shape()[0], alpha.shape()[1], stream);
            }
            alpha = lanczos_resize_grayscale(
                alpha, target_height, target_width, 2, stream, false, mask_sampling);
            return Tensor::cat({resized.slice(0, 0, 3), alpha.unsqueeze(0)}, 0).contiguous();
        };
        if (decode_float) {
            auto [data, width, height, channels] = load_image_float(path);
            const std::unique_ptr<float, decltype(&free_image_float)> owned(data, &free_image_float);
            if (data && channels == 4) {
                const size_t samples = static_cast<size_t>(width) * height * 4;
                for (size_t i = 3; i < samples; i += 4)
                    data[i] = static_cast<float>(std::lround(std::clamp(data[i], 0.0f, 1.0f) * 65535.0f)) / 65535.0f;
            }
            return finish(owned.get(), width, height, channels);
        }
        if (decode_16bit) {
            auto [data, width, height, channels] = load_image_with_alpha_u16(path, 1, 0);
            const std::unique_ptr<uint16_t, decltype(&free_image)> owned(data, &free_image);
            return finish(owned.get(), width, height, channels);
        }
        auto [data, width, height, channels] = load_image_with_alpha(path, 1, 0);
        const std::unique_ptr<unsigned char, decltype(&free_image)> owned(data, &free_image);
        return finish(owned.get(), width, height, channels);
    }

    lfs::core::Tensor CacheLoader::load_cached_image_from_cpu(
        const std::filesystem::path& path, const LoadParams& params) {
        using namespace lfs::core;

        const std::string cache_key = generate_cache_key(path, params, true);

        // Check cache
        {
            std::lock_guard lock(cpu_cache_mutex_);
            if (auto it = cpu_cache_.find(cache_key); it != cpu_cache_.end()) {
                it->second.last_access = std::chrono::steady_clock::now();
                const auto& cached = *it->second.tensor;
                auto pinned = Tensor::empty(cached.shape(), Device::CPU, cached.dtype(), true);
                std::memcpy(pinned.data_ptr(), cached.data_ptr(), cached.bytes());
                return pinned;
            }
        }

        // Check if another thread is loading
        bool is_being_loaded = false;
        {
            std::lock_guard lock(cpu_cache_mutex_);
            is_being_loaded = image_being_loaded_cpu_.contains(cache_key);
            if (!is_being_loaded) {
                image_being_loaded_cpu_.insert(cache_key);
            }
        }

        // Concurrent load - skip caching
        if (is_being_loaded) {
            return (params.mask_grayscale ? load_mask_image_cpu_decoded(path, params) : load_rgb_image_cpu_decoded(path, params)).to(Device::CPU);
        }

        Tensor tensor;
        try {
            tensor = (params.mask_grayscale ? load_mask_image_cpu_decoded(path, params) : load_rgb_image_cpu_decoded(path, params)).to(Device::CPU);
        } catch (...) {
            std::lock_guard lock(cpu_cache_mutex_);
            image_being_loaded_cpu_.erase(cache_key);
            throw;
        }
        const int channels = static_cast<int>(tensor.shape()[0]);
        const int height = static_cast<int>(tensor.shape()[1]);
        const int width = static_cast<int>(tensor.shape()[2]);

        const std::size_t tensor_bytes = tensor.bytes();

        // Cache if memory available
        {
            std::lock_guard lock(cpu_cache_mutex_);
            if (!params.skip_blob_cache && has_sufficient_memory(tensor_bytes)) {
                evict_if_needed(tensor_bytes);
                auto unpinned = Tensor::empty_unpinned(tensor.shape(), tensor.dtype());
                std::memcpy(unpinned.data_ptr(), tensor.data_ptr(), tensor_bytes);

                cpu_cache_[cache_key] = CachedImageData{
                    .tensor = std::make_shared<Tensor>(std::move(unpinned)),
                    .width = width,
                    .height = height,
                    .channels = channels,
                    .size_bytes = tensor_bytes,
                    .last_access = std::chrono::steady_clock::now()};
            }
            image_being_loaded_cpu_.erase(cache_key);
        }

        evict_until_satisfied();
        return tensor;
    }

    void CacheLoader::determine_cache_mode(const std::filesystem::path& path, const LoadParams& params) {
        if (cache_mode_ != CacheMode::Undetermined)
            return;

        std::lock_guard lock(cache_mode_mutex_);
        if (cache_mode_ != CacheMode::Undetermined)
            return;

        if (!use_cpu_memory_) {
            cache_mode_ = CacheMode::NoCache;
            return;
        }

        if (num_expected_images_ <= 0) {
            LOG_ERROR("num_expected_images not set, disabling cache");
            cache_mode_ = CacheMode::NoCache;
            return;
        }

        clear_cpu_cache();
        auto [img_data, width, height, channels] = lfs::core::load_image(path, params.resize_factor, params.max_width);
        lfs::core::free_image(img_data);

        const std::size_t bytes_per_channel = params.output_uint8 ? sizeof(uint8_t) : sizeof(float);
        const std::size_t img_size = static_cast<std::size_t>(width) * height * channels * bytes_per_channel;
        const std::size_t required_bytes = img_size * num_expected_images_;

        if (use_cpu_memory_ && has_sufficient_memory(required_bytes)) {
            LOG_INFO("Cache mode: CPU memory");
            cache_mode_ = CacheMode::CPU_memory;
            return;
        }

        const double required_gb = static_cast<double>(required_bytes) / BYTES_PER_GB;
        const double available_gb = static_cast<double>(get_available_physical_memory()) / BYTES_PER_GB;
        LOG_DEBUG("Required {:.2f}GB, available {:.2f}GB", required_gb, available_gb);

        cache_mode_ = CacheMode::NoCache;
    }

    lfs::core::Tensor CacheLoader::load_cached_image(const std::filesystem::path& path, const LoadParams& params) {
        using namespace lfs::core;

        determine_nv_image_codec();
        if (params.input_lut)
            warn_about_8bit_input_lut(path, warned_8bit_input_lut_);

        if (nv_image_codec_available_ == NvImageCodecMode::Available && is_jpeg_format(path)) {
            return load_jpeg_with_hardware_decode(path, params);
        }

        determine_cache_mode(path, params);

        if (use_cpu_memory_ && cache_mode_ == CacheMode::CPU_memory) {
            print_cache_status();
            return load_cached_image_from_cpu(path, params);
        }

        return params.mask_grayscale ? load_mask_image_cpu_decoded(path, params) : load_rgb_image_cpu_decoded(path, params);
    }

    void CacheLoader::print_cache_status() const {
        if (!print_cache_status_)
            return;

        std::lock_guard lock(counter_mutex_);
        if (++load_counter_ <= print_status_freq_num_)
            return;

        load_counter_ = 0;
        const double total_gb = static_cast<double>(get_total_physical_memory()) / BYTES_PER_GB;
        const double cache_pct = 100.0 * get_cpu_cache_size() / get_total_physical_memory();
        const double jpeg_pct = 100.0 * get_jpeg_blob_cache_size() / get_total_physical_memory();

        LOG_TRACE("Cache: {} images, {} JPEG blobs | {:.1f}GB total | cache {:.1f}% | JPEG {:.1f}%",
                  cpu_cache_.size(), jpeg_blob_cache_.size(), total_gb, cache_pct, jpeg_pct);
    }

    bool CacheLoader::is_jpeg_format(const std::filesystem::path& path) const {
        std::string ext = lfs::core::path_to_utf8(path.extension());
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        return ext == ".jpg" || ext == ".jpeg" || ext == ".jp2";
    }

    std::size_t CacheLoader::get_jpeg_blob_cache_size() const {
        std::size_t total = 0;
        for (const auto& [key, data] : jpeg_blob_cache_) {
            total += data.size_bytes;
        }
        return total;
    }

    void CacheLoader::evict_jpeg_blobs_if_needed(std::size_t required_bytes) {
        while (!jpeg_blob_cache_.empty() && !has_sufficient_memory(required_bytes)) {
            auto oldest = std::min_element(jpeg_blob_cache_.begin(), jpeg_blob_cache_.end(),
                                           [](const auto& a, const auto& b) { return a.second.last_access < b.second.last_access; });
            if (oldest == jpeg_blob_cache_.end())
                break;
            jpeg_blob_cache_.erase(oldest);
        }
    }

    namespace {

        NvCodecImageLoader& get_nvcodec_loader() {
            static std::once_flag init_flag;
            // nvImageCodec can throw during process shutdown after CUDA/nvJPEG teardown.
            // Keep this singleton alive for process lifetime; pipeline loaders still own their normal instances.
            static NvCodecImageLoader* instance = nullptr;

            std::call_once(init_flag, [] {
                NvCodecImageLoader::Options opts;
                opts.device_id = 0;
                opts.decoder_pool_size = DEFAULT_DECODER_POOL_SIZE;
                opts.enable_fallback = true;
                instance = new NvCodecImageLoader(opts);
            });
            return *instance;
        }

        lfs::core::Tensor decode_with_cpu_fallback(const std::filesystem::path& path, const LoadParams& params) {
            return params.mask_grayscale ? load_mask_image_cpu_decoded(path, params) : load_rgb_image_cpu_decoded(path, params);
        }

    } // anonymous namespace

    namespace {
        constexpr int CACHE_JPEG_QUALITY = 100;
    }

    lfs::core::Tensor CacheLoader::load_jpeg_with_hardware_decode(
        const std::filesystem::path& path, const LoadParams& params) {
        using namespace lfs::core;

        const std::string cache_key = generate_cache_key(path, params, false);
        std::vector<uint8_t> jpeg_bytes;
        bool from_cache = false;

        {
            std::lock_guard lock(jpeg_blob_mutex_);
            if (auto it = jpeg_blob_cache_.find(cache_key); it != jpeg_blob_cache_.end()) {
                it->second.last_access = std::chrono::steady_clock::now();
                jpeg_bytes = it->second.compressed_data;
                from_cache = true;
            }
        }

        if (!from_cache) {
            std::ifstream file;
            if (!lfs::core::open_file_for_read(path, std::ios::binary | std::ios::ate, file)) {
                throw std::runtime_error("Failed to open: " + lfs::core::path_to_utf8(path));
            }
            const auto size = file.tellg();
            file.seekg(0, std::ios::beg);
            jpeg_bytes.resize(size);
            if (!file.read(reinterpret_cast<char*>(jpeg_bytes.data()), size)) {
                throw std::runtime_error("Failed to read: " + lfs::core::path_to_utf8(path));
            }
        }

        const bool is_jpeg = jpeg_bytes.size() >= 2 && jpeg_bytes[0] == 0xFF && jpeg_bytes[1] == 0xD8;
        const bool is_jpeg2k = jpeg_bytes.size() >= 2 && jpeg_bytes[0] == 0xFF && jpeg_bytes[1] == 0x4F;

        if (is_jpeg || is_jpeg2k) {
            try {
                auto& nvcodec = get_nvcodec_loader();

                if (params.mask_grayscale) {
                    auto mask = nvcodec.load_image_from_memory_gpu(
                        jpeg_bytes, params.resize_factor, params.max_width, params.cuda_stream, DecodeFormat::Mask);
                    if (!from_cache && !params.skip_blob_cache) {
                        std::lock_guard lock(jpeg_blob_mutex_);
                        if (has_sufficient_memory(jpeg_bytes.size())) {
                            evict_jpeg_blobs_if_needed(jpeg_bytes.size());
                            jpeg_blob_cache_[cache_key] = {
                                .compressed_data = jpeg_bytes,
                                .size_bytes = jpeg_bytes.size(),
                                .last_access = std::chrono::steady_clock::now()};
                        }
                    }
                    return mask.unsqueeze(0);
                }

                if (from_cache) {
                    if (is_jpeg2k) {
                        // An undistorted or LUT-converted image cached losslessly: the decode and the conversions all run on the
                        // caller's stream, which the result carries.
                        const CUDAStreamGuard guard(static_cast<cudaStream_t>(params.cuda_stream));
                        auto tensor = nvcodec.decode_jpeg2k_16bit_from_memory_gpu(
                            jpeg_bytes, params.cuda_stream);
                        tensor = tensor.permute({2, 0, 1}).contiguous();
                        if (params.output_uint8) {
                            auto uint8_tensor = Tensor::empty(
                                tensor.shape(), Device::CUDA, DataType::UInt8);
                            lfs::io::cuda::launch_float32_chw_to_uint8_chw(
                                tensor.ptr<float>(), uint8_tensor.ptr<uint8_t>(),
                                tensor.shape()[1], tensor.shape()[2], tensor.shape()[0],
                                static_cast<cudaStream_t>(params.cuda_stream));
                            return uint8_tensor;
                        }
                        return tensor;
                    }
                    return nvcodec.load_image_from_memory_gpu(
                        jpeg_bytes, 1, 0, params.cuda_stream, DecodeFormat::RGB, params.output_uint8);
                }

                const bool needs_resize = (params.resize_factor > 1 || params.max_width > 0);
                auto tensor = nvcodec.load_image_from_memory_gpu(
                    jpeg_bytes,
                    params.undistort ? 1 : params.resize_factor,
                    params.undistort ? 0 : params.max_width,
                    params.cuda_stream,
                    DecodeFormat::RGB, params.output_uint8 && !params.input_lut);

                if (params.undistort || params.input_lut)
                    tensor = finish_cached_rgb(std::move(tensor), params);

                if (!params.skip_blob_cache) {
                    bool should_cache = false;
                    {
                        std::lock_guard lock(jpeg_blob_mutex_);
                        should_cache = !jpeg_being_loaded_.contains(cache_key);
                        if (should_cache) {
                            jpeg_being_loaded_.insert(cache_key);
                        }
                    }

                    if (should_cache) {
                        std::vector<uint8_t> cache_bytes;
                        if (params.undistort || params.input_lut) {
                            try {
                                // The encoder reads its input on the caller's stream, where the conversion runs too.
                                const CUDAStreamGuard guard(static_cast<cudaStream_t>(params.cuda_stream));
                                if (tensor.dtype() == DataType::UInt8) {
                                    auto normalized = tensor.to(DataType::Float32);
                                    normalized.div_(255.0f);
                                    cache_bytes = nvcodec.encode_to_jpeg2k(
                                        normalized, RgbLayout::CHW, params.cuda_stream);
                                } else {
                                    cache_bytes = nvcodec.encode_to_jpeg2k(
                                        tensor, RgbLayout::CHW, params.cuda_stream);
                                }
                            } catch (const std::exception& enc_err) {
                                LOG_DEBUG("[CacheLoader] JPEG 2000 encode failed: {}", enc_err.what());
                            } catch (...) {
                                LOG_DEBUG("[CacheLoader] JPEG 2000 encode failed with unknown error");
                            }
                        } else if (needs_resize) {
                            try {
                                cache_bytes = nvcodec.encode_to_jpeg(
                                    tensor, CACHE_JPEG_QUALITY, params.cuda_stream);
                            } catch (const std::exception& enc_err) {
                                LOG_DEBUG("[CacheLoader] JPEG re-encode failed: {}, using original bytes", enc_err.what());
                                cache_bytes = jpeg_bytes;
                            } catch (...) {
                                LOG_DEBUG("[CacheLoader] JPEG re-encode failed with unknown error, using original bytes");
                                cache_bytes = jpeg_bytes;
                            }
                        } else {
                            cache_bytes = jpeg_bytes;
                        }

                        const std::size_t cache_size = cache_bytes.size();
                        std::lock_guard lock(jpeg_blob_mutex_);
                        if (cache_size > 0 && has_sufficient_memory(cache_size)) {
                            evict_jpeg_blobs_if_needed(cache_size);
                            jpeg_blob_cache_[cache_key] = CachedJpegBlob{
                                .compressed_data = std::move(cache_bytes),
                                .size_bytes = cache_size,
                                .last_access = std::chrono::steady_clock::now()};
                            // Only remove from tracking set after successful caching
                            jpeg_being_loaded_.erase(cache_key);
                        } else {
                            // Memory insufficient - remove from tracking to allow retry later
                            jpeg_being_loaded_.erase(cache_key);
                        }
                    }
                }
                return tensor;
            } catch (const std::exception& e) {
                LOG_WARN("[CacheLoader] GPU decode failed, using CPU: {}", e.what());
                return decode_with_cpu_fallback(path, params);
            }
        }

        return decode_with_cpu_fallback(path, params);
    }

    void CacheLoader::determine_nv_image_codec() {
        if (nv_image_codec_available_ != NvImageCodecMode::Undetermined)
            return;

        std::lock_guard lock(nvcodec_mutex_);
        if (nv_image_codec_available_ != NvImageCodecMode::Undetermined)
            return;

        LOG_INFO("[CacheLoader] Checking nvImageCodec availability...");

        // is_available() now runs comprehensive diagnostics and logs detailed info
        bool available = NvCodecImageLoader::is_available();
        nv_image_codec_available_ = available
                                        ? NvImageCodecMode::Available
                                        : NvImageCodecMode::UnAvailable;

        if (available) {
            LOG_INFO("[CacheLoader] nvImageCodec: AVAILABLE - GPU-accelerated JPEG decoding enabled");
        } else {
            LOG_WARN("[CacheLoader] nvImageCodec: UNAVAILABLE - will use CPU fallback for all images");
            LOG_WARN("[CacheLoader] Check diagnostic logs above for details on why nvImageCodec is unavailable");
        }
    }

} // namespace lfs::io
