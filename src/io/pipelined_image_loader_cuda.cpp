/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/mask_normalization.hpp"
#include "cuda/image_format_kernels.cuh"
#include "cuda/image_sharpen.hpp"
#include "cuda/masked_image_fill.hpp"
#include "io/video/cube_lut.cuh"
#include "pipelined_image_loader_detail.hpp"
#include "pipelined_image_loader_ring.hpp"

#include "core/cuda_error.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/shared_image_ops.hpp"
#include "core/stb_file.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "core/tensor_image.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "image_execution_cuda.hpp"
#include "io/cache_image_loader.hpp"
#include "io/nvcodec_image_loader.hpp"
#include "io/pipelined_image_loader.hpp"

#include <cuda_runtime.h>
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <semaphore>
#include <tuple>
#include <vector>

#ifndef _WIN32
#include <csignal>
#include <unistd.h>
#endif

namespace lfs::io {

    using namespace loader_detail;

    namespace {
        using core::stb_file::stb_load;

        constexpr std::array<uint8_t, 8> FLOAT_DEPTH_MAGIC{'L', 'F', 'D', 'E', 'P', 'T', 'H', 1};
        constexpr size_t FLOAT_DEPTH_HEADER_BYTES = 16;

        bool is_float_depth_cache(const std::vector<uint8_t>& bytes) {
            return bytes.size() >= FLOAT_DEPTH_HEADER_BYTES &&
                   std::memcmp(bytes.data(), FLOAT_DEPTH_MAGIC.data(), FLOAT_DEPTH_MAGIC.size()) == 0;
        }

        // Run-local cache payloads: a normal file's RGB samples [H,W,3] as read, before the prior
        // transform, raw. Float files keep float32; 8-bit files keep their bytes, since nvJPEG2000 can
        // hang decoding 8-bit RGB codestreams (a 37x53 noise image does), and 16-bit files use J2K.
        constexpr std::array<uint8_t, 8> FLOAT_NORMAL_MAGIC{'L', 'F', 'N', 'O', 'R', 'M', 'F', 1};
        constexpr std::array<uint8_t, 8> U8_NORMAL_MAGIC{'L', 'F', 'N', 'O', 'R', 'M', '8', 1};
        constexpr std::array<uint8_t, 8> FLOAT_CHW_MAGIC{'L', 'F', 'C', 'H', 'W', '3', 'F', 1};
        constexpr size_t RAW_IMAGE_HEADER_BYTES = 16;

        bool has_cache_magic(const std::vector<uint8_t>& bytes, const std::array<uint8_t, 8>& magic) {
            return bytes.size() >= RAW_IMAGE_HEADER_BYTES &&
                   std::memcmp(bytes.data(), magic.data(), magic.size()) == 0;
        }

        lfs::core::Tensor decode_raw_image(const std::vector<uint8_t>& bytes, const lfs::core::DataType dtype,
                                           cudaStream_t stream, bool chw = false) {
            const size_t sample_bytes = dtype == lfs::core::DataType::UInt8 ? 1 : sizeof(float);
            std::array<uint32_t, 2> dimensions{};
            std::memcpy(dimensions.data(), bytes.data() + U8_NORMAL_MAGIC.size(), sizeof(dimensions));
            const auto [height, width] = dimensions;
            const uint64_t samples = uint64_t(height) * width * 3;
            const size_t payload_bytes = bytes.size() - RAW_IMAGE_HEADER_BYTES;
            if (height == 0 || width == 0 || payload_bytes % sample_bytes != 0 || samples != payload_bytes / sample_bytes) {
                throw std::runtime_error("Invalid raw image cache dimensions");
            }
            const auto shape = chw ? lfs::core::TensorShape{3, size_t(height), size_t(width)} : lfs::core::TensorShape{size_t(height), size_t(width), 3};
            auto cpu = lfs::core::Tensor::empty(shape, lfs::core::Device::CPU, dtype);
            std::memcpy(cpu.data_ptr(), bytes.data() + RAW_IMAGE_HEADER_BYTES, cpu.bytes());
            return cpu.to(lfs::core::Device::GPU, stream);
        }

        // Exact Float32 CHW storage for unquantized decode_float derived RGB.
        std::vector<uint8_t> encode_float_chw(const lfs::core::Tensor& image) {
            using namespace lfs::core;
            if (image.ndim() != 3 || image.shape()[0] != 3 || image.dtype() != DataType::Float32)
                throw std::invalid_argument("Expected a float CHW image");
            const auto cpu = image.contiguous().cpu();
            std::vector<uint8_t> bytes(RAW_IMAGE_HEADER_BYTES + cpu.bytes());
            const std::array<uint32_t, 2> dimensions{uint32_t(image.shape()[1]), uint32_t(image.shape()[2])};
            std::memcpy(bytes.data(), FLOAT_CHW_MAGIC.data(), FLOAT_CHW_MAGIC.size());
            std::memcpy(bytes.data() + FLOAT_CHW_MAGIC.size(), dimensions.data(), sizeof(dimensions));
            std::memcpy(bytes.data() + RAW_IMAGE_HEADER_BYTES, cpu.data_ptr(), cpu.bytes());
            return bytes;
        }

        lfs::core::Tensor decode_float_chw(const std::vector<uint8_t>& bytes, cudaStream_t stream) {
            if (has_cache_magic(bytes, FLOAT_CHW_MAGIC))
                return decode_raw_image(bytes, lfs::core::DataType::Float32, stream, true);
            return {};
        }

        // Sample precision of a J2K codestream's first component, from its SIZ
        // marker (SOC, SIZ, Lsiz, Rsiz, eight 4-byte sizes and offsets, Csiz,
        // then Ssiz), or 0 for anything else.
        int jpeg2k_sample_bits(const std::vector<uint8_t>& bytes) {
            constexpr size_t SSIZ_OFFSET = 2 + 2 + 2 + 2 + 8 * 4 + 2;
            if (bytes.size() <= SSIZ_OFFSET || bytes[0] != 0xFF || bytes[1] != 0x4F ||
                bytes[2] != 0xFF || bytes[3] != 0x51) {
                return 0;
            }
            return (bytes[SSIZ_OFFSET] & 0x7F) + 1;
        }

        template <typename Item>
        lfs::gpu_ops::NormalPriorTransform normal_prior_transform(const Item& item) {
            lfs::gpu_ops::NormalPriorTransform transform;
            transform.srgb = item.normal_srgb;
            transform.flip_yz = item.normal_flip_yz;
            transform.world_to_camera = item.normal_transform_world_to_camera;
            std::copy(item.normal_world_to_camera.begin(), item.normal_world_to_camera.end(), transform.w2c);
            return transform;
        }

        void log_cuda_error_if_failed(const cudaError_t err, const char* const op) {
            if (err != cudaSuccess) {
                LOG_WARN("[PipelinedImageLoader] {} failed: {}", op, cudaGetErrorString(err));
            }
        }
        lfs::core::Tensor decode_float_depth_cache(const std::vector<uint8_t>& bytes, cudaStream_t stream) {
            std::array<uint32_t, 2> dimensions{};
            std::memcpy(dimensions.data(), bytes.data() + FLOAT_DEPTH_MAGIC.size(), sizeof(dimensions));
            const auto [height, width] = dimensions;
            const uint64_t pixels = uint64_t(height) * width;
            const size_t payload_bytes = bytes.size() - FLOAT_DEPTH_HEADER_BYTES;
            if (height == 0 || width == 0 || payload_bytes % sizeof(float) != 0 || pixels != payload_bytes / sizeof(float))
                throw std::runtime_error("Invalid float depth cache dimensions");
            auto cpu = lfs::core::Tensor::empty(
                {size_t(height), size_t(width)}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
            std::memcpy(cpu.data_ptr(), bytes.data() + FLOAT_DEPTH_HEADER_BYTES, cpu.bytes());
            return cpu.to(lfs::core::Device::GPU, stream);
        }

        constexpr int DEFAULT_DECODER_POOL_SIZE = 8;

        // Cold workers scale with sidecar decode demand, but their nvimagecodec
        // Cap concurrent GPU decodes so decode pressure stays
        // at pre-sidecar levels regardless of the cold pool size.
        std::counting_semaphore<>& nvcodec_decode_slots() {
            static std::counting_semaphore<> slots{2};
            return slots;
        }

        class NvcodecSlotGuard {
        public:
            NvcodecSlotGuard() { nvcodec_decode_slots().acquire(); }
            ~NvcodecSlotGuard() { nvcodec_decode_slots().release(); }
            NvcodecSlotGuard(const NvcodecSlotGuard&) = delete;
            NvcodecSlotGuard& operator=(const NvcodecSlotGuard&) = delete;
        };

        std::counting_semaphore<>& undistort_slots() {
            static std::counting_semaphore<> slots{1};
            return slots;
        }

        class UndistortSlotGuard {
        public:
            UndistortSlotGuard() { undistort_slots().acquire(); }
            ~UndistortSlotGuard() { undistort_slots().release(); }
            UndistortSlotGuard(const UndistortSlotGuard&) = delete;
            UndistortSlotGuard& operator=(const UndistortSlotGuard&) = delete;
        };

        [[nodiscard]] size_t tensor_reserved_bytes(const lfs::core::Tensor& tensor) {
            if (!tensor.is_valid()) {
                return 0;
            }

            if (tensor.capacity() == 0 || tensor.ndim() == 0) {
                return tensor.bytes();
            }

            size_t row_elems = 1;
            if (tensor.ndim() > 1) {
                for (size_t dim = 1; dim < tensor.ndim(); ++dim) {
                    row_elems *= tensor.shape()[dim];
                }
            }

            return tensor.capacity() * row_elems * lfs::core::dtype_size(tensor.dtype());
        }

        void subtract_clamped(std::atomic<size_t>& value, const size_t amount) {
            if (amount == 0) {
                return;
            }

            auto current = value.load(std::memory_order_relaxed);
            while (current > 0) {
                const size_t next = current > amount ? current - amount : 0;
                if (value.compare_exchange_weak(
                        current, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    return;
                }
            }
        }

        [[nodiscard]] std::string legacy_message_from(const lfs::Error& error) {
            return error.user_message().empty() ? std::string(error.detail())
                                                : std::string(error.user_message());
        }

        struct NvCodecLoaderCacheEntry {
            std::shared_ptr<NvCodecImageLoader> instance;
            size_t owner_count = 0;
        };

        [[nodiscard]] size_t normalize_nvcodec_pool_size(size_t decoder_pool_size) {
            return decoder_pool_size > 0 ? decoder_pool_size : DEFAULT_DECODER_POOL_SIZE;
        }

        std::filesystem::path get_temp_folder() {
#ifdef _WIN32
            const char* temp = std::getenv("TEMP");
            if (!temp)
                temp = std::getenv("TMP");
            return temp ? std::filesystem::path(temp) : std::filesystem::path("C:/Temp");
#else
            return std::filesystem::path("/tmp");
#endif
        }

        [[nodiscard]] std::uint64_t current_process_id() {
#ifdef _WIN32
            return static_cast<std::uint64_t>(GetCurrentProcessId());
#else
            return static_cast<std::uint64_t>(getpid());
#endif
        }

        [[nodiscard]] bool process_is_alive(const std::uint64_t pid) {
#ifdef _WIN32
            HANDLE handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
            if (!handle)
                return false;
            DWORD exit_code = 0;
            const bool alive = GetExitCodeProcess(handle, &exit_code) && exit_code == STILL_ACTIVE;
            CloseHandle(handle);
            return alive;
#else
            return kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
#endif
        }

        [[nodiscard]] std::filesystem::path run_spill_base() {
            return get_temp_folder() / "LichtFeld" / "pipeline_runs";
        }

        void remove_stale_run_spill_directories() {
            const auto base = run_spill_base();
            std::error_code ec;
            if (!lfs::core::native_fs::is_directory(base, ec) || ec)
                return;

            constexpr std::string_view prefix = "ppl_run_";
            for (const auto& entry : std::filesystem::directory_iterator(lfs::core::native_fs::traversal_path(base), ec)) {
                if (ec)
                    break;
                if (!entry.is_directory(ec) || ec) {
                    ec.clear();
                    continue;
                }
                const auto name = entry.path().filename().string();
                if (!name.starts_with(prefix))
                    continue;

                const auto pid_start = prefix.size();
                const auto pid_end = name.find('_', pid_start);
                std::uint64_t pid = 0;
                const auto parse_end = pid_end == std::string::npos ? name.size() : pid_end;
                const auto [ptr, parse_ec] = std::from_chars(
                    name.data() + pid_start, name.data() + parse_end, pid);
                const bool parsed = parse_ec == std::errc{} && ptr == name.data() + parse_end;
                if (parsed && process_is_alive(pid))
                    continue;

                std::error_code remove_ec;
                lfs::core::native_fs::remove_all(entry.path(), remove_ec);
                if (remove_ec) {
                    LOG_WARN("[PipelinedImageLoader] Failed to remove stale run spill {}: {}",
                             lfs::core::path_to_utf8(lfs::core::native_fs::entry_path(base, entry.path())),
                             remove_ec.message());
                }
            }
        }

        std::mutex& get_nvcodec_mutex() {
            static std::mutex mtx;
            return mtx;
        }

        std::unordered_map<size_t, NvCodecLoaderCacheEntry>& get_nvcodec_loader_cache() {
            static std::unordered_map<size_t, NvCodecLoaderCacheEntry> instances;
            return instances;
        }

        std::shared_ptr<NvCodecImageLoader> acquire_nvcodec_loader(size_t decoder_pool_size,
                                                                   const bool create_eagerly = false) {
            std::lock_guard<std::mutex> lock(get_nvcodec_mutex());
            auto& instances = get_nvcodec_loader_cache();
            const size_t requested_pool_size = normalize_nvcodec_pool_size(decoder_pool_size);

            if (auto it = instances.find(requested_pool_size);
                it != instances.end() && it->second.instance) {
                return it->second.instance;
            }

            auto instance = [&requested_pool_size, create_eagerly] {
                NvCodecImageLoader::Options opts;
                opts.device_id = lfs::core::selected_cuda_device();
                opts.decoder_pool_size = requested_pool_size;
                opts.enable_fallback = true;
                opts.create_eagerly = create_eagerly;
                return std::make_shared<NvCodecImageLoader>(opts);
            }();

            instances[requested_pool_size].instance = instance;
            return instance;
        }

        void retain_nvcodec_loader_cache(size_t decoder_pool_size) {
            std::lock_guard<std::mutex> lock(get_nvcodec_mutex());
            ++get_nvcodec_loader_cache()[normalize_nvcodec_pool_size(decoder_pool_size)].owner_count;
        }

        void release_nvcodec_loader_cache(size_t decoder_pool_size) {
            std::shared_ptr<NvCodecImageLoader> released_instance;

            {
                std::lock_guard<std::mutex> lock(get_nvcodec_mutex());
                auto& instances = get_nvcodec_loader_cache();
                const size_t requested_pool_size = normalize_nvcodec_pool_size(decoder_pool_size);
                const auto it = instances.find(requested_pool_size);
                if (it == instances.end() || it->second.owner_count == 0)
                    return;

                auto& entry = it->second;
                --entry.owner_count;
                if (entry.owner_count == 0) {
                    released_instance = std::move(entry.instance);
                    instances.erase(it);
                }
            }

            // Drop the cache's last reference outside the mutex so teardown does not block other callers.
            released_instance.reset();
        }

        bool is_nvcodec_available() {
            static std::once_flag flag;
            static bool available = false;
            std::call_once(flag, [] { available = NvCodecImageLoader::is_available(); });
            return available;
        }

        void convert_float_hwc_to_rgb(
            float*& data, const int width, const int height, int& channels) {
            if (channels == 3)
                return;
            if (channels < 1 || channels > 4)
                throw std::runtime_error("Unsupported image channel count");

            const size_t pixels = static_cast<size_t>(width) * height;
            auto* rgb = static_cast<float*>(std::malloc(pixels * 3 * sizeof(float)));
            if (!rgb) {
                lfs::core::free_image_float(data);
                data = nullptr;
                throw std::bad_alloc();
            }
            for (size_t pixel = 0; pixel < pixels; ++pixel) {
                const size_t source = pixel * channels;
                const float red = data[source];
                const float green = channels >= 3 ? data[source + 1] : red;
                const float blue = channels >= 3 ? data[source + 2] : red;
                rgb[pixel * 3] = red;
                rgb[pixel * 3 + 1] = green;
                rgb[pixel * 3 + 2] = blue;
            }
            lfs::core::free_image_float(data);
            data = rgb;
            channels = 3;
        }

        lfs::core::Tensor quantize_rgb_to_u16_grid(
            const lfs::core::Tensor& tensor, const cudaStream_t stream) {
            const lfs::core::CUDAStreamGuard execution_scope(stream);
            const size_t channels = tensor.shape()[0];
            const size_t height = tensor.shape()[1];
            const size_t width = tensor.shape()[2];
            auto hwc = tensor.permute({1, 2, 0}).contiguous();
            auto quantized = lfs::core::Tensor::empty(
                {height, width, channels}, lfs::core::Device::GPU,
                lfs::core::DataType::Float16);
            auto restored = lfs::core::Tensor::empty(
                {height, width, channels}, lfs::core::Device::GPU,
                lfs::core::DataType::Float32);
            const auto* image_ops = lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA);
            image_ops->convert(hwc, quantized, lfs::gpu_ops::ImageConversion::F32HWCToU16HWC,
                               height, width, channels, {});
            image_ops->convert(quantized, restored, lfs::gpu_ops::ImageConversion::U16HWCToF32HWC,
                               height, width, channels, {});
            return restored.permute({2, 0, 1}).contiguous();
        }

        // `keep_range` leaves values outside [0, 1] to the LUT that follows, whose input domain may be wider.
        void apply_requested_undistort(lfs::core::Tensor& tensor, const LoadParams& params, const bool keep_range) {
            if (!params.undistort)
                return;

            // The slot spans float staging to completion, so concurrent 8K loads never hold more
            // than one set of full-resolution warp buffers.
            const UndistortSlotGuard slot;
            const auto stream = image_execution_stream(params.cuda_stream);
            const lfs::core::CUDAStreamGuard stream_guard(stream);
            tensor.sync_to_stream(stream);
            const bool restore_uint8 = params.output_uint8;
            if (tensor.dtype() == lfs::core::DataType::UInt8) {
                tensor = tensor.to(lfs::core::DataType::Float32) / 255.0f;
            } else if (tensor.dtype() != lfs::core::DataType::Float32) {
                tensor = tensor.to(lfs::core::DataType::Float32);
            }
            tensor = (keep_range ? tensor : tensor.clamp(0.0f, 1.0f)).contiguous();

            const auto scaled = lfs::core::prepare_undistort_params(
                *params.undistort,
                static_cast<int>(tensor.shape()[2]),
                static_cast<int>(tensor.shape()[1]),
                params.resize_factor,
                params.max_width);
            tensor = lfs::core::undistort_image(tensor, scaled, stream);

            if (restore_uint8) {
                auto uint8_tensor = lfs::core::Tensor::empty(
                    tensor.shape(), lfs::core::Device::GPU, lfs::core::DataType::UInt8);
                const lfs::core::CUDAStreamGuard execution_scope(stream);
                lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(tensor, uint8_tensor, lfs::gpu_ops::ImageConversion::F32CHWToU8CHW, tensor.shape()[1], tensor.shape()[2], tensor.shape()[0], {});
                tensor = std::move(uint8_tensor);
            } else if (!params.decode_float) {
                tensor = quantize_rgb_to_u16_grid(tensor, stream);
            }
            const cudaError_t status = cudaStreamSynchronize(stream);
            if (status != cudaSuccess)
                throw std::runtime_error(std::string("undistortion failed: ") + cudaGetErrorString(status));
        }

        // Converts the float image and only then rounds it to the requested format.
        void apply_requested_input_lut(lfs::core::Tensor& tensor, const LoadParams& params) {
            if (!params.input_lut)
                return;
            const auto stream = image_execution_stream(params.cuda_stream);
            const lfs::core::CUDAStreamGuard stream_guard(stream);
            assert(tensor.dtype() == lfs::core::DataType::Float32);
            tensor = tensor.contiguous();
            tensor.sync_to_stream(stream);
            tensor.set_stream(stream);
            const size_t height = tensor.shape()[1];
            const size_t width = tensor.shape()[2];
            video::applyCubeLutChwCuda(tensor.ptr<float>(), tensor.ptr<float>(), width, height, *params.input_lut, stream);
            if (params.output_uint8) {
                auto uint8_tensor = lfs::core::Tensor::empty(
                    tensor.shape(), lfs::core::Device::GPU, lfs::core::DataType::UInt8);
                lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(tensor, uint8_tensor, lfs::gpu_ops::ImageConversion::F32CHWToU8CHW, height, width, 3, {});
                tensor = std::move(uint8_tensor);
            } else if (!params.decode_float) {
                tensor = quantize_rgb_to_u16_grid(tensor, stream);
            }
        }

        // Runs after resize, undistortion and masked fill, so caches store the sharpened image.
        void apply_requested_sharpen(lfs::core::Tensor& tensor, const LoadParams& params) {
            if (params.sharpen.enabled())
                tensor = sharpen_image(tensor, params.sharpen, !params.decode_float,
                                       image_execution_stream(params.cuda_stream));
        }

        // Brings an image decoded with decode_params_for(params) to its final form.
        void finish_image(lfs::core::Tensor& tensor, const LoadParams& params) {
            apply_requested_undistort(tensor, decode_params_for(params), params.input_lut != nullptr);
            apply_requested_input_lut(tensor, params);
            apply_requested_sharpen(tensor, params);
        }

        // Masks arrive here on their byte or 16-bit grid, already in [0, 1]. A cutoff yields UInt8 {0, 1}, as
        // Camera::read_mask_prior does; soft masks stay Float32.
        lfs::core::Tensor finish_mask(const lfs::core::Tensor& mask, const float threshold) {
            return threshold > 0.0f ? lfs::core::cuda::threshold_mask(mask, threshold) : mask.contiguous();
        }

        // `mask` is [H,W], in [0, 1] or in bytes.
        lfs::core::Tensor resize_mask(lfs::core::Tensor mask, const int height, const int width,
                                      const lfs::core::MaskSampling sampling, const cudaStream_t stream) {
            if (sampling == lfs::core::MaskSampling::ThreeClass)
                return lfs::core::resize_three_class_mask(mask, height, width, stream);
            if (mask.dtype() == lfs::core::DataType::UInt8)
                mask = lfs::core::cuda::normalize_mask_bytes(mask);
            return lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->resize(mask, height, width, lfs::gpu_ops::Resample::LanczosGray, 2);
        }

        [[nodiscard]] bool is_jpeg_file_signature(const std::filesystem::path& path) {
            std::ifstream file;
            if (!lfs::core::open_file_for_read(path, std::ios::binary, file))
                return false;

            std::array<uint8_t, 3> signature{};
            if (!file.read(reinterpret_cast<char*>(signature.data()),
                           static_cast<std::streamsize>(signature.size()))) {
                return false;
            }

            return signature[0] == 0xFF && signature[1] == 0xD8 && signature[2] == 0xFF;
        }

        [[nodiscard]] bool is_regular_file_no_throw(const std::filesystem::path& path) {
            if (path.empty()) {
                return false;
            }
            std::error_code ec;
            const bool exists = lfs::core::native_fs::exists(path, ec);
            if (ec || !exists) {
                return false;
            }
            const bool regular = lfs::core::native_fs::is_regular_file(path, ec);
            return !ec && regular;
        }

        [[nodiscard]] std::string describe_current_exception(const char* fallback) {
            try {
                throw;
            } catch (const std::exception& e) {
                // LFS-CENSUS-OK(empty-catch): the exception text is the reported failure detail.
                return e.what();
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): non-standard exceptions use the caller's fallback text.
                return fallback;
            }
        }

        [[nodiscard]] lfs::core::Tensor decode_cached_rgb_tensor(
            const std::shared_ptr<NvCodecImageLoader>& nvcodec,
            const std::shared_ptr<std::vector<uint8_t>>& jpeg_data,
            const LoadParams& params,
            const bool apply_processing) {
            const auto stream = image_execution_stream(params.cuda_stream);
            const lfs::core::CUDAStreamGuard execution_scope(stream);

            if (!apply_processing) {
                if (auto cached = decode_float_chw(*jpeg_data, stream); cached.is_valid())
                    return cached;
            }
            auto tensor = nvcodec->load_image_from_memory_gpu(
                *jpeg_data,
                apply_processing && !params.undistort ? params.resize_factor : 1,
                apply_processing && !params.undistort ? params.max_width : 0,
                params.cuda_stream,
                DecodeFormat::RGB,
                apply_processing ? decode_params_for(params).output_uint8 : params.output_uint8);
            if (!tensor.is_valid() || tensor.numel() == 0)
                return {};

            if (apply_processing)
                finish_image(tensor, params);

            return tensor;
        }

        void synchronize_async_upload_before_free(cudaStream_t stream, const char* context) {
            // A null stream means the legacy default stream. Synchronizing it
            // here would impose a device-wide barrier on unrelated callers.
            if (!stream) {
                return;
            }
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                throw std::runtime_error(
                    std::string(context) + " upload sync failed: " + cudaGetErrorString(err));
            }
        }

        [[nodiscard]] cudaStream_t queue_stream(const lfs::core::TensorWorkQueue& queue) {
            return static_cast<cudaStream_t>(queue.native_handle());
        }

    } // namespace

    // Announces a cache entry that is encoded after its image's delivery, until the encode has ended.
    class PipelinedImageLoader::CacheWriteGuard {
    public:
        CacheWriteGuard(PipelinedImageLoader& loader, const PrefetchedImage& item, const std::string& cache_key)
            : loader_(loader) {
            const std::lock_guard lock(loader_.cache_writes_mutex_);
            write_ = loader_.cache_writes_.insert(
                loader_.cache_writes_.end(),
                PendingCacheWrite{.key = cache_key,
                                  .sequence_id = item.sequence_id,
                                  .loader_generation = item.loader_generation});
        }
        ~CacheWriteGuard() {
            {
                const std::lock_guard lock(loader_.cache_writes_mutex_);
                loader_.cache_writes_.erase(write_);
            }
            loader_.cache_writes_cv_.notify_all();
        }
        CacheWriteGuard(const CacheWriteGuard&) = delete;
        CacheWriteGuard& operator=(const CacheWriteGuard&) = delete;

    private:
        PipelinedImageLoader& loader_;
        std::list<PendingCacheWrite>::iterator write_;
    };

    // Serializes GPU HWC staging copies for derived RGB and normal caches so at most one
    // full-resolution staging copy is resident across all cold and GPU-decode workers.
    class PipelinedImageLoader::DerivedCacheStageGuard {
    public:
        explicit DerivedCacheStageGuard(PipelinedImageLoader& loader) : loader_(loader) {
            std::unique_lock lock(loader_.derived_cache_stage_mutex_);
            loader_.derived_cache_stage_cv_.wait(lock, [&] {
                return !loader_.derived_cache_stage_busy_ ||
                       !loader_.running_.load(std::memory_order_acquire);
            });
            if (!loader_.derived_cache_stage_busy_ &&
                loader_.running_.load(std::memory_order_acquire)) {
                loader_.derived_cache_stage_busy_ = true;
                acquired_ = true;
            }
        }
        ~DerivedCacheStageGuard() {
            if (!acquired_)
                return;
            {
                const std::lock_guard lock(loader_.derived_cache_stage_mutex_);
                loader_.derived_cache_stage_busy_ = false;
            }
            loader_.derived_cache_stage_cv_.notify_one();
        }
        [[nodiscard]] bool acquired() const { return acquired_; }
        DerivedCacheStageGuard(const DerivedCacheStageGuard&) = delete;
        DerivedCacheStageGuard& operator=(const DerivedCacheStageGuard&) = delete;

    private:
        PipelinedImageLoader& loader_;
        bool acquired_ = false;
    };

    // Limits concurrent full-resolution GPU downscale uploads/decodes to at most
    // clamp(decoder_pool_size, 1, 2), matching tunePipelinedLoaderConfig()'s downscale budget.
    class PipelinedImageLoader::GpuDownscaleGuard {
    public:
        explicit GpuDownscaleGuard(const PipelinedImageLoader& loader) : loader_(loader) {
            const size_t limit = std::clamp<size_t>(loader_.config_.decoder_pool_size, 1, 2);
            std::unique_lock lock(loader_.gpu_downscale_mutex_);
            loader_.gpu_downscale_cv_.wait(lock, [&] {
                return loader_.gpu_downscale_active_ < limit;
            });
            ++loader_.gpu_downscale_active_;
        }
        ~GpuDownscaleGuard() {
            {
                const std::lock_guard lock(loader_.gpu_downscale_mutex_);
                --loader_.gpu_downscale_active_;
            }
            loader_.gpu_downscale_cv_.notify_one();
        }
        GpuDownscaleGuard(const GpuDownscaleGuard&) = delete;
        GpuDownscaleGuard& operator=(const GpuDownscaleGuard&) = delete;

    private:
        const PipelinedImageLoader& loader_;
    };

    // Two pinned slots the decode thread fills in turn, so that one frame can be copied into host memory
    // while the previous one uploads. Pageable uploads take over when pinned memory is unavailable.
    struct PipelinedImageLoader::PinnedUploadStaging {
        static constexpr size_t SLOTS = 2;
        static constexpr size_t MAX_SLOT_BYTES = size_t{64} << 20;
        static constexpr size_t ALLOC_GRANULARITY = size_t{1} << 20;

        struct Slot {
            void* ptr = nullptr;
            size_t capacity = 0;
            cudaEvent_t ready_event = nullptr;
        };

        PinnedUploadStaging() = default;
        ~PinnedUploadStaging() {
            for (auto& slot : slots)
                release(slot);
        }
        PinnedUploadStaging(const PinnedUploadStaging&) = delete;
        PinnedUploadStaging& operator=(const PinnedUploadStaging&) = delete;

        // The slot's memory, grown to `required_bytes`, or null when the frame needs a pageable upload.
        void* ensure(Slot& slot, const size_t required_bytes) {
            if (required_bytes > MAX_SLOT_BYTES || unavailable)
                return nullptr;
            if (slot.capacity < required_bytes) {
                release(slot);
                const size_t alloc_bytes =
                    (required_bytes + ALLOC_GRANULARITY - 1) / ALLOC_GRANULARITY * ALLOC_GRANULARITY;
                void* memory = nullptr;
                const cudaError_t alloc_err = cudaHostAlloc(&memory, alloc_bytes, cudaHostAllocDefault);
                if (alloc_err != cudaSuccess || !memory) {
                    (void)cudaGetLastError();
                    unavailable = true;
                    LOG_DEBUG("[PipelinedImageLoader] Pinned staging allocation ({:.1f} MiB) unavailable ({}); "
                              "falling back to pageable uploads",
                              static_cast<double>(alloc_bytes) / (1024.0 * 1024.0),
                              cudaGetErrorString(alloc_err));
                    return nullptr;
                }
                slot.ptr = memory;
                slot.capacity = alloc_bytes;
            }
            if (!slot.ready_event) {
                if (const cudaError_t err = cudaEventCreateWithFlags(&slot.ready_event, cudaEventDisableTiming);
                    err != cudaSuccess) {
                    log_cuda_error_if_failed(err, "cudaEventCreateWithFlags(pinned_staging)");
                    slot.ready_event = nullptr;
                }
            }
            return slot.ptr;
        }

        std::array<Slot, SLOTS> slots{};

    private:
        static void release(Slot& slot) {
            if (slot.ready_event)
                log_cuda_error_if_failed(cudaEventDestroy(slot.ready_event), "cudaEventDestroy(pinned_staging)");
            if (slot.ptr)
                log_cuda_error_if_failed(cudaFreeHost(slot.ptr), "cudaFreeHost(pinned_staging)");
            slot = {};
        }

        bool unavailable = false; // decode thread only
    };

    lfs::core::Tensor PipelinedImageLoader::load_image_cuda(
        const std::filesystem::path& path, const LoadParams& params) {
        if (config_.backend != lfs::core::GpuBackend::CUDA) {
            const lfs::core::GpuBackendScope backend(config_.backend);
            lfs::core::TensorUpload upload;
            return decode_portable_rgb(path, params, upload);
        }
        const auto stream = image_execution_stream(params.cuda_stream);
        const lfs::core::CUDAStreamGuard execution_scope(stream);

        const lfs::core::GpuBackendScope backend(lfs::core::GpuBackend::CUDA);
        const auto cache_key = make_cache_key(path, params);
        const bool is_original_jpeg = is_jpeg_file_signature(path);
        const bool needs_requested_processing = load_params_need_processing(params);
        if (params.input_lut)
            warn_about_8bit_input_lut(path, warned_8bit_input_lut_);
        auto decode_cached_hit = [&](const std::shared_ptr<std::vector<uint8_t>>& jpeg_data) -> lfs::core::Tensor {
            if (!nvcodec_hot_path_)
                return {};

            try {
                auto nvcodec = acquire_nvcodec_loader(config_.decoder_pool_size);
                auto tensor = decode_cached_rgb_tensor(nvcodec, jpeg_data, params, false);
                if (tensor.is_valid() && tensor.numel() > 0)
                    return tensor;
            } catch (...) { // LFS-CENSUS-OK(empty-catch): cached decode failures retry through the regular loader.
            }
            return {};
        };

        if (is_decoded_u8_cache_eligible(params)) {
            if (auto decoded_frame = load_cached_decoded_u8(cache_key, params)) {
                {
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.decoded_u8_cache_hits;
                }
                return upload_decoded_u8_frame(*decoded_frame, stream);
            }
        }

        if (auto jpeg_data = load_cached_jpeg_blob(cache_key, params)) {
            if (auto tensor = decode_cached_hit(jpeg_data);
                tensor.is_valid() && tensor.numel() > 0) {
                return tensor;
            }
        }

        lfs::core::Tensor decoded;

        if (is_original_jpeg) {
            if (nvcodec_hot_path_) {
                auto data = std::make_shared<std::vector<uint8_t>>(read_file(path));
                if (!needs_requested_processing && !params.skip_blob_cache) {
                    put_in_jpeg_cache(cache_key, data);
                }
                try {
                    auto nvcodec = acquire_nvcodec_loader(config_.decoder_pool_size);
                    auto tensor = decode_cached_rgb_tensor(nvcodec, data, params, needs_requested_processing);
                    if (tensor.is_valid() && tensor.numel() > 0)
                        return tensor;
                } catch (...) {
                    LOG_DEBUG("[PipelinedImageLoader] Immediate JPEG decode fallback for {}: {}",
                              lfs::core::path_to_utf8(path),
                              describe_current_exception("non-standard nvImageCodec exception"));
                }
            }
        } else if (!decodes_16bit(params) && !decodes_float(path, params) && !needs_requested_processing) {
            int w = 0, h = 0, ch = 0;
            unsigned char* img_data = stb_load(path, &w, &h, &ch, 3);
            const bool used_stbi = (img_data != nullptr);
            if (img_data) {
                ch = 3;
            } else {
                auto [decoded_data, ow, oh, oc] = lfs::core::load_image(path, 1, 0);
                if (!decoded_data)
                    throw std::runtime_error("Failed to decode image: " + lfs::core::path_to_utf8(path));
                img_data = decoded_data;
                w = ow;
                h = oh;
                ch = oc;
            }

            const size_t H = static_cast<size_t>(h);
            const size_t W = static_cast<size_t>(w);
            const size_t C = static_cast<size_t>(ch);

            auto cpu_tensor = lfs::core::Tensor::from_blob(
                img_data, lfs::core::TensorShape({H, W, C}),
                lfs::core::Device::CPU, lfs::core::DataType::UInt8);
            auto gpu_uint8 = cpu_tensor.to(lfs::core::Device::GPU);

            gpu_uint8.set_name("io.image.gpu_staging");
            if (used_stbi)
                stbi_image_free(img_data);
            else
                lfs::core::free_image(img_data);

            if (params.output_uint8) {
                decoded = lfs::core::Tensor::empty(
                    lfs::core::TensorShape({C, H, W}),
                    lfs::core::Device::GPU, lfs::core::DataType::UInt8);
                decoded.set_name("io.image.gpu_uint8");
                lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(gpu_uint8, decoded, lfs::gpu_ops::ImageConversion::U8HWCToU8CHW, H, W, C, {});
            } else {
                decoded = lfs::core::Tensor::empty(
                    lfs::core::TensorShape({C, H, W}),
                    lfs::core::Device::GPU, lfs::core::DataType::Float32);
                decoded.set_name("io.image.gpu_float");
                lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(gpu_uint8, decoded, lfs::gpu_ops::ImageConversion::U8HWCToF32CHW, H, W, C, {});
            }

            if (nvcodec_hot_path_ && !params.skip_blob_cache) {
                try {
                    auto nvcodec = acquire_nvcodec_loader(config_.decoder_pool_size);
                    auto jpeg_bytes = nvcodec->encode_to_jpeg(decoded, config_.cache_jpeg_quality, lfs::core::getCurrentCUDAStream());
                    auto jpeg_shared = std::make_shared<std::vector<uint8_t>>(std::move(jpeg_bytes));
                    put_in_jpeg_cache(cache_key, jpeg_shared);

                    if (needs_requested_processing) {
                        auto tensor = decode_cached_rgb_tensor(nvcodec, jpeg_shared, params, false);
                        if (tensor.is_valid() && tensor.numel() > 0)
                            return tensor;
                    }
                } catch (...) {
                    LOG_DEBUG("[PipelinedImageLoader] Immediate cache write skipped for {}: {}",
                              lfs::core::path_to_utf8(path),
                              describe_current_exception("non-standard nvImageCodec exception"));
                }
            }
        }

        if (!decoded.is_valid() || decoded.numel() == 0 || needs_requested_processing) {
            decoded = decode_file_on_cpu(path, decode_params_for(params));
        }

        finish_image(decoded, params);
        return decoded;
    }

    lfs::core::Tensor PipelinedImageLoader::decode_file_on_cpu(
        const std::filesystem::path& path,
        const LoadParams& params) const {
        const auto stream = image_execution_stream(params.cuda_stream);
        const lfs::core::CUDAStreamGuard execution_scope(stream);

        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;
        using lfs::core::TensorShape;

        {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            ++stats_.cpu_decode_calls;
        }

        Tensor decoded;
        Tensor gpu_staging;
        if (params.undistort || decodes_float(path, params)) {
            auto ahead = take_decoded_ahead(path, HostDecodeKind::Float32);
            auto [img_data, width, height, channels] = ahead
                                                           ? std::tuple{static_cast<float*>(ahead->data.release()), ahead->width, ahead->height, ahead->channels}
                                                           : lfs::core::load_image_float(path);
            if (!img_data)
                throw std::runtime_error("Failed to decode image: " + lfs::core::path_to_utf8(path));
            convert_float_hwc_to_rgb(img_data, width, height, channels);
            const size_t H = static_cast<size_t>(height);
            const size_t W = static_cast<size_t>(width);
            const size_t C = static_cast<size_t>(channels);
            const auto [target_width, target_height] =
                lfs::core::resized_image_dimensions(width, height, params.resize_factor, params.max_width);
            const bool gpu_downscale = !params.undistort && (target_width != width || target_height != height);
            std::optional<GpuDownscaleGuard> downscale_guard;
            if (gpu_downscale)
                downscale_guard.emplace(*this);
            auto cpu_tensor = Tensor::from_blob(
                img_data, TensorShape({H, W, C}), Device::CPU, DataType::Float32);
            gpu_staging = cpu_tensor.to(Device::GPU, stream);
            synchronize_async_upload_before_free(stream, "image");
            lfs::core::free_image_float(img_data);
            if (params.masked_fill)
                fill_masked_image(gpu_staging, *params.masked_fill, stream);
            decoded = !gpu_downscale
                          ? gpu_staging.permute({2, 0, 1}).contiguous()
                          : lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->resize(gpu_staging, target_height, target_width, lfs::gpu_ops::Resample::LanczosRGB, 2);
            gpu_staging = {};
            if (gpu_downscale)
                log_cuda_error_if_failed(cudaStreamSynchronize(stream), "cudaStreamSynchronize(downscale)");
        } else {
            auto decode_params = params;
            decode_params.cuda_stream = stream;
            const bool sixteen_bit = decodes_16bit(params);
            if (decode_params.input_lut) {
                const bool may_downscale = decode_params.resize_factor > 1 || decode_params.max_width > 0;
                std::optional<GpuDownscaleGuard> downscale_guard;
                if (may_downscale)
                    downscale_guard.emplace(*this);
                decoded = load_rgb_image_cpu_decoded(path, decode_params, sixteen_bit);
                if (may_downscale)
                    log_cuda_error_if_failed(cudaStreamSynchronize(stream), "cudaStreamSynchronize(downscale)");
            } else {
                const auto kind = sixteen_bit ? HostDecodeKind::UInt16 : HostDecodeKind::UInt8;
                auto host = take_decoded_ahead(path, kind);
                if (!host)
                    host = decode_on_host(path, kind);
                if (!host->data || host->channels != 3)
                    throw std::runtime_error("Failed to decode image: " + lfs::core::path_to_utf8(path));
                const auto [target_width, target_height] =
                    lfs::core::resized_image_dimensions(host->width, host->height,
                                                        decode_params.resize_factor, decode_params.max_width);
                const bool gpu_downscale = target_width != host->width || target_height != host->height;
                std::optional<GpuDownscaleGuard> downscale_guard;
                if (gpu_downscale)
                    downscale_guard.emplace(*this);
                const auto* const pixels = host->data.get();
                decoded = sixteen_bit ? upload_rgb_image(static_cast<const std::uint16_t*>(pixels), host->width,
                                                         host->height, host->channels, decode_params)
                                      : upload_rgb_image(static_cast<const unsigned char*>(pixels), host->width,
                                                         host->height, host->channels, decode_params);
                if (gpu_downscale)
                    log_cuda_error_if_failed(cudaStreamSynchronize(stream), "cudaStreamSynchronize(downscale)");
            }
        }

        return decoded;
    }

    bool PipelinedImageLoader::needs_derived_cache_gpu_stage(const lfs::core::Tensor& tensor,
                                                             const LoadParams& params) const {
        if (params.skip_blob_cache)
            return false;
        if (params.undistort && derived_budget_ == 0)
            return false;
        const bool raw_float = (params.undistort || params.input_lut) && params.decode_float &&
                               tensor.dtype() == lfs::core::DataType::Float32;
        if (raw_float)
            return false;
        if (caches_losslessly(params) && !jpeg2k_cache_available_.load(std::memory_order_relaxed))
            return false;
        return true;
    }

    lfs::core::Tensor PipelinedImageLoader::stage_derived_cache(const lfs::core::Tensor& tensor,
                                                                const std::string& cache_key,
                                                                const LoadParams& params) {
        if (params.skip_blob_cache)
            return {};
        if (params.undistort && derived_budget_ == 0)
            return {};
        const bool raw_float = (params.undistort || params.input_lut) && params.decode_float &&
                               tensor.dtype() == lfs::core::DataType::Float32;
        if (!raw_float && caches_losslessly(params) && !jpeg2k_cache_available_.load(std::memory_order_relaxed))
            return {};

        try {
            const lfs::core::CUDAStreamGuard guard(static_cast<cudaStream_t>(params.cuda_stream));
            if (raw_float) {
                // A plain download without an encoder; a device copy to defer it would cost 12 bytes per pixel.
                if (tensor.bytes() + 32 <= derived_budget_)
                    put_in_jpeg_cache(cache_key, std::make_shared<std::vector<uint8_t>>(encode_float_chw(tensor)));
                return {};
            }
            // The encoders read interleaved pixels and make this copy themselves for a planar input.
            return tensor.permute({1, 2, 0}).contiguous();
        } catch (...) {
            LOG_DEBUG("[PipelinedImageLoader] Derived cache write skipped for key {}: {}",
                      cache_key, describe_current_exception("non-standard cache staging exception"));
            return {};
        }
    }

    void PipelinedImageLoader::encode_derived_cache(NvCodecImageLoader& nvcodec,
                                                    const lfs::core::Tensor& staged,
                                                    const std::string& cache_key,
                                                    const LoadParams& params) {
        if (!staged.is_valid())
            return;
        const bool lossless = caches_losslessly(params);
        try {
            // The lossless cast runs on the encode stream too, like the encoders' staging.
            const lfs::core::CUDAStreamGuard stream_guard(static_cast<cudaStream_t>(params.cuda_stream));
            std::vector<uint8_t> bytes;
            if (lossless) {
                if (staged.dtype() == lfs::core::DataType::UInt8) {
                    auto normalized = staged.to(lfs::core::DataType::Float32);
                    normalized.div_(255.0f);
                    bytes = nvcodec.encode_to_jpeg2k(normalized, RgbLayout::HWC, params.cuda_stream);
                } else {
                    bytes = nvcodec.encode_to_jpeg2k(staged, RgbLayout::HWC, params.cuda_stream);
                }
            } else {
                bytes = nvcodec.encode_to_jpeg(staged, config_.cache_jpeg_quality, params.cuda_stream);
            }
            put_in_jpeg_cache(cache_key, std::make_shared<std::vector<uint8_t>>(std::move(bytes)));
        } catch (...) {
            const auto message = describe_current_exception("non-standard nvImageCodec exception");
            if (lossless && jpeg2k_cache_available_.exchange(false)) {
                LOG_ERROR("[PipelinedImageLoader] JPEG 2000 cache encode unavailable ({}); "
                          "lossless caching is disabled and source images will be decoded again. "
                          "Build with the nvJPEG2000 library to enable it.",
                          message);
            } else {
                LOG_DEBUG("[PipelinedImageLoader] Derived cache write skipped for key {}: {}",
                          cache_key, message);
            }
        }
    }

    void PipelinedImageLoader::write_sidecar_cache(NvCodecImageLoader& nvcodec,
                                                   const lfs::core::Tensor& tensor,
                                                   const PrefetchedImage& item,
                                                   const SidecarCacheFormat kind,
                                                   void* cuda_stream) {
        // Cache hits go to the hot queue, which only the GPU decode thread drains.
        if (item.params.skip_blob_cache || item.skip_sidecar_cache || !nvcodec_hot_path_)
            return;
        const bool raw = kind == SidecarCacheFormat::DepthFloat || kind == SidecarCacheFormat::NormalSamplesFloat ||
                         kind == SidecarCacheFormat::NormalSamples8;
        if (!raw && !jpeg2k_cache_available_.load(std::memory_order_relaxed)) {
            return;
        }

        try {
            std::vector<uint8_t> bytes;
            if (raw) {
                if (kind != SidecarCacheFormat::DepthFloat && (tensor.ndim() != 3 || tensor.shape()[2] != 3)) {
                    throw std::runtime_error("Normal sample cache expects [H,W,3] tensor");
                }
                // Copy via the caller's non-blocking stream rather than Tensor::cpu() (legacy stream 0),
                // so post-delivery cache writes never implicitly synchronize with the blocking training stream.
                const auto stream = static_cast<cudaStream_t>(cuda_stream);
                const auto cpu = stream ? tensor.to_pageable_host(stream) : tensor.cpu();
                const bool normal = kind != SidecarCacheFormat::DepthFloat;
                const size_t header = normal ? RAW_IMAGE_HEADER_BYTES : FLOAT_DEPTH_HEADER_BYTES;
                const auto& magic = kind == SidecarCacheFormat::NormalSamples8 ? U8_NORMAL_MAGIC
                                    : normal                                   ? FLOAT_NORMAL_MAGIC
                                                                               : FLOAT_DEPTH_MAGIC;
                bytes.resize(header + cpu.bytes());
                const std::array<uint32_t, 2> dimensions{
                    static_cast<uint32_t>(tensor.shape()[0]), static_cast<uint32_t>(tensor.shape()[1])};
                std::memcpy(bytes.data(), magic.data(), magic.size());
                std::memcpy(bytes.data() + magic.size(), dimensions.data(), sizeof(dimensions));
                std::memcpy(bytes.data() + header, cpu.data_ptr(), cpu.bytes());
            } else if (kind == SidecarCacheFormat::Depth) {
                bytes = nvcodec.encode_grayscale_to_jpeg2k(tensor, cuda_stream, true);
            } else if (kind == SidecarCacheFormat::Depth8) {
                bytes = nvcodec.encode_grayscale_to_jpeg2k(tensor, cuda_stream, true, true);
            } else if (kind == SidecarCacheFormat::NormalSamples16) {
                if (tensor.ndim() != 3 || tensor.shape()[2] != 3) {
                    throw std::runtime_error("Normal sample cache expects [H,W,3] tensor");
                }
                bytes = nvcodec.encode_to_jpeg2k(tensor, RgbLayout::HWC, cuda_stream, true);
            } else {
                if (tensor.dtype() != lfs::core::DataType::Float16 ||
                    tensor.ndim() != 3 || tensor.shape()[2] != 3) {
                    throw std::runtime_error("Normal sidecar cache expects pre-staged [H,W,3] uint16 tensor");
                }
                bytes = nvcodec.encode_to_jpeg2k(tensor, RgbLayout::HWC, cuda_stream, true);
            }
            put_in_jpeg_cache(item.cache_key, std::make_shared<std::vector<uint8_t>>(std::move(bytes)));
        } catch (...) {
            const auto message = describe_current_exception("non-standard nvImageCodec exception");
            if (raw) {
                LOG_DEBUG("[PipelinedImageLoader] Sidecar cache write skipped for {}: {}",
                          lfs::core::path_to_utf8(item.path), message);
            } else if (jpeg2k_cache_available_.exchange(false)) {
                LOG_ERROR("[PipelinedImageLoader] JPEG 2000 sidecar cache encode unavailable ({}); "
                          "depth/normal training continues without a sidecar cache.",
                          message);
            } else {
                LOG_DEBUG("[PipelinedImageLoader] Sidecar cache write skipped for {}: {}",
                          lfs::core::path_to_utf8(item.path),
                          message);
            }
        }
    }

    lfs::core::Tensor PipelinedImageLoader::decode_cached_sidecar(NvCodecImageLoader& nvcodec,
                                                                  const PrefetchedImage& item,
                                                                  void* cuda_stream) {
        if (!item.jpeg_data) {
            return {};
        }
        const auto stream = static_cast<cudaStream_t>(cuda_stream);
        const auto& bytes = *item.jpeg_data;
        if (item.is_depth && is_float_depth_cache(bytes))
            return finish_cached_sidecar(item, decode_float_depth_cache(bytes, stream), stream);
        if (item.is_normal && has_cache_magic(bytes, FLOAT_NORMAL_MAGIC))
            return finish_cached_sidecar(item, decode_raw_image(bytes, lfs::core::DataType::Float32, stream), stream);
        if (item.is_normal && has_cache_magic(bytes, U8_NORMAL_MAGIC))
            return finish_cached_sidecar(item, decode_raw_image(bytes, lfs::core::DataType::UInt8, stream), stream);
        // J2K: 8-bit depth decodes to UInt8, 16-bit samples to Float32 [0,1].
        auto sidecar = finish_cached_sidecar(
            item, nvcodec.decode_jpeg2k_16bit_from_memory_gpu(bytes, cuda_stream, false, true), stream);
        if (item.is_normal && !item.prior_own_size) {
            // Decoded on its own, a resized normal map passes a same-size prior resize, which
            // renormalizes it; the paired decode leaves it as decoded.
            const lfs::core::CUDAStreamGuard guard(stream);
            sidecar = lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->resize(sidecar, sidecar.shape()[1], sidecar.shape()[2], lfs::gpu_ops::Resample::NormalPrior, 2);
        }
        return sidecar;
    }

    lfs::core::Tensor PipelinedImageLoader::finish_cached_sidecar(const PrefetchedImage& item,
                                                                  lfs::core::Tensor decoded,
                                                                  void* queue) const {
        const auto stream = static_cast<cudaStream_t>(queue);
        const lfs::core::CUDAStreamGuard guard(stream);
        using lfs::core::DataType;
        if (item.is_depth) {
            if (!decoded.is_valid() || decoded.ndim() != 2) {
                throw std::runtime_error("Decoded depth sidecar cache is not [H,W]");
            }
            decoded.set_stream(stream);
            if (decoded.dtype() == DataType::UInt8) {
                // The depth file's 8-bit samples, scaled as on the first visit. Materialized here,
                // so the ready event recorded after this covers it.
                const lfs::core::CUDAStreamGuard stream_guard(stream);
                decoded = decoded.to(DataType::Float32).div(255.0f);
                (void)decoded.ptr<float>();
            }
            return decoded;
        }

        if (!decoded.is_valid() || decoded.ndim() != 3 || decoded.shape()[2] != 3) {
            throw std::runtime_error("Decoded normal sidecar cache is not [H,W,3]");
        }
        const size_t height = decoded.shape()[0];
        const size_t width = decoded.shape()[1];
        auto normal = lfs::core::Tensor::empty(
            lfs::core::TensorShape({size_t{3}, height, width}),
            lfs::core::Device::GPU,
            DataType::Float32);
        const auto conversion = !item.prior_own_size                 ? lfs::gpu_ops::ImageConversion::J2KHWCToNormalCHW
                                : decoded.dtype() == DataType::UInt8 ? lfs::gpu_ops::ImageConversion::NormalPriorU8
                                                                     : lfs::gpu_ops::ImageConversion::NormalPriorF32;
        lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(decoded, normal, conversion, height, width, 3, normal_prior_transform(item));
        normal.set_stream(stream);
        return normal;
    }

    std::optional<lfs::core::TensorFence> PipelinedImageLoader::record_sidecar_ready_event(void* stream) {
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        if (!cuda_stream) {
            return std::nullopt;
        }
        try {
            lfs::core::TensorFence fence(lfs::core::GpuBackend::CUDA);
            fence.record(cuda_stream);
            return fence;
        } catch (const std::exception& error) {
            LOG_WARN("[PipelinedImageLoader] sidecar fence record failed: {}", error.what());
            if (const cudaError_t sync = cudaStreamSynchronize(cuda_stream); sync != cudaSuccess) {
                LOG_WARN("[PipelinedImageLoader] sidecar stream sync failed: {}",
                         cudaGetErrorString(sync));
            }
            return std::nullopt;
        }
    }

    void PipelinedImageLoader::capture_decoded_u8_tensor(
        const std::string& cache_key,
        const LoadParams& params,
        const lfs::core::Tensor& tensor,
        void* const stream,
        const std::uint64_t expected_generation) {
        if (!tensor.is_valid() || tensor.device() != lfs::core::Device::GPU ||
            tensor.dtype() != lfs::core::DataType::UInt8 || tensor.ndim() != 3 ||
            tensor.shape()[0] != 3 || tensor.numel() == 0 || !tensor.is_contiguous()) {
            return;
        }
        const size_t frame_bytes = tensor.bytes();
        if (!admits_decoded_u8_frame(cache_key, params, frame_bytes, expected_generation))
            return;

        try {
            const std::shared_ptr<uint8_t[]> pixels(new uint8_t[frame_bytes]);
            // Returns when the copy into the pageable host buffer is complete.
            if (const cudaError_t err = cudaMemcpyAsync(pixels.get(), tensor.data_ptr(), frame_bytes,
                                                        cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream));
                err != cudaSuccess) {
                log_cuda_error_if_failed(err, "cudaMemcpyAsync(decoded_u8_d2h)");
                return;
            }
            put_in_decoded_u8_cache(cache_key,
                                    std::make_shared<DecodedU8Frame>(DecodedU8Frame{
                                        .height = tensor.shape()[1],
                                        .width = tensor.shape()[2],
                                        .pixels = pixels}),
                                    expected_generation);
        } catch (...) {
            LOG_DEBUG("[PipelinedImageLoader] Decoded uint8 cache capture skipped for {}: {}",
                      cache_key, describe_current_exception("non-standard capture exception"));
        }
    }

    void PipelinedImageLoader::copy_decoded_u8_frame(
        const DecodedU8Frame& frame, lfs::core::Tensor& output, void* const queue) {
        const auto stream = static_cast<cudaStream_t>(queue);
        cudaError_t err = cudaMemcpyAsync(
            output.data_ptr(), frame.pixels.get(), frame.bytes(), cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess)
            err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("Decoded uint8 H2D copy failed: ") + cudaGetErrorString(err));
        }
    }

    lfs::core::Tensor PipelinedImageLoader::upload_decoded_u8_frame(
        const DecodedU8Frame& frame, void* const queue) {
        const auto stream = static_cast<cudaStream_t>(queue);
        const lfs::core::CUDAStreamGuard stream_guard(stream);
        auto output = lfs::core::Tensor::empty_exact(frame.shape(), lfs::core::DataType::UInt8);
        if (stream)
            output.set_stream(stream);
        copy_decoded_u8_frame(frame, output, stream);
        return output;
    }

    void PipelinedImageLoader::gpu_batch_decode_thread_func() {
        const lfs::core::GpuBackendScope backend(lfs::core::GpuBackend::CUDA);
        LFS_VRAM_SCOPE("io.image_loader");
        // Tensor ops on this thread (decode targets, format conversion) home
        // onto the decode stream so they order with the explicit-stream kernels.
        const cudaStream_t decode_stream = queue_stream(*decode_queue_);
        const lfs::core::CUDAStreamGuard stream_guard(decode_stream);
        std::vector<PrefetchedImage> batch;
        batch.reserve(config_.jpeg_batch_size);

        while (running_) {
            batch.clear();
            const auto deadline = std::chrono::steady_clock::now() + config_.batch_collect_timeout;

            try {
                auto first = hot_queue_.try_pop_for(config_.output_wait_timeout);
                if (!first)
                    continue;
                batch.push_back(std::move(*first));
            } catch (const std::runtime_error&) {
                break;
            }

            const size_t batch_limit = std::clamp<size_t>(adaptive_prefetch_target(), 1, 12);
            while (batch.size() < std::min(config_.jpeg_batch_size, batch_limit)) {
                if (auto item = hot_queue_.try_pop()) {
                    batch.push_back(std::move(*item));
                    continue;
                }
                if (batch.size() >= 2)
                    break;
                const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - std::chrono::steady_clock::now());
                if (remaining.count() <= 0)
                    break;
                auto item = hot_queue_.try_pop_for(std::min(remaining, std::chrono::milliseconds{1}));
                if (!item)
                    break;
                batch.push_back(std::move(*item));
            }

            if (batch.empty())
                continue;

            // An image and its sidecars count once.
            std::set<size_t> batch_sequences;
            for (const auto& item : batch)
                batch_sequences.insert(item.sequence_id);
            std::chrono::steady_clock::duration ring_wait{};
            output_queue_wait = {};
            const auto decode_begin = std::chrono::steady_clock::now();
            // Waits for training to free a frame or take an image say nothing about decode speed.
            const auto record_batch_latency = [&] {
                const auto busy = std::chrono::steady_clock::now() - decode_begin - ring_wait - output_queue_wait;
                record_decode_latency(std::chrono::duration<double, std::milli>(busy).count() /
                                      static_cast<double>(batch_sequences.size()));
            };
            std::vector<bool> decoded_as_pair(batch.size(), false);
            bool used_nvcodec_batch = false;
            try {
                std::vector<size_t> decoded_u8_batch_indices;
                decoded_u8_batch_indices.reserve(batch.size());
                for (size_t i = 0; i < batch.size(); ++i) {
                    if (!batch[i].is_mask && !batch[i].is_depth && !batch[i].is_normal &&
                        !batch[i].needs_processing && batch[i].decoded_u8) {
                        decoded_u8_batch_indices.push_back(i);
                    }
                }

                if (!decoded_u8_batch_indices.empty()) {
                    const auto acquire_begin = std::chrono::steady_clock::now();
                    auto leases = decoded_frame_ring_->acquire_batch(decoded_u8_batch_indices.size());
                    ring_wait += std::chrono::steady_clock::now() - acquire_begin;
                    if (leases.empty()) {
                        if (decoded_frame_ring_->cancelled()) {
                            LOG_DEBUG("[PipelinedImageLoader] GPU batch decode cancelled during shutdown");
                            return;
                        }
                        throw std::runtime_error("decoded frame ring cancelled");
                    }
                    decoded_u8_batch_indices.resize(leases.size());

                    struct PendingPinnedUpload {
                        size_t batch_index = 0;
                        lfs::core::Tensor tensor;
                        std::shared_ptr<void> lease;
                        cudaEvent_t event = nullptr;
                        bool active = false;
                    };
                    std::array<PendingPinnedUpload, PinnedUploadStaging::SLOTS> pending{};

                    auto drain_slot = [&](PendingPinnedUpload& slot_state) {
                        if (!slot_state.active)
                            return;
                        const cudaError_t wait_err =
                            slot_state.event
                                ? cudaEventSynchronize(slot_state.event)
                                : cudaStreamSynchronize(decode_stream);
                        if (wait_err != cudaSuccess) {
                            throw std::runtime_error(
                                std::string("Decoded uint8 H2D sync failed: ") + cudaGetErrorString(wait_err));
                        }
                        const size_t done_idx = slot_state.batch_index;
                        auto done_tensor = std::move(slot_state.tensor);
                        auto done_lease = std::move(slot_state.lease);
                        slot_state.event = nullptr;
                        slot_state.active = false;
                        try_complete_pair(batch[done_idx].sequence_id, batch[done_idx].loader_generation,
                                          std::move(done_tensor), std::nullopt, std::nullopt, std::nullopt,
                                          std::nullopt, std::move(done_lease));
                        decoded_as_pair[done_idx] = true;
                    };

                    try {
                        for (size_t j = 0; j < decoded_u8_batch_indices.size(); ++j) {
                            const size_t slot_idx = j % PinnedUploadStaging::SLOTS;
                            drain_slot(pending[slot_idx]);

                            const size_t index = decoded_u8_batch_indices[j];
                            const DecodedU8Frame& frame = *batch[index].decoded_u8;
                            const lfs::core::TensorShape dst_shape = frame.shape();
                            lfs::core::Tensor gpu_tensor;
                            if (leases[j]->storage.is_valid() &&
                                leases[j]->storage.shape() == dst_shape &&
                                leases[j]->storage.device() == lfs::core::Device::GPU &&
                                leases[j]->storage.dtype() == lfs::core::DataType::UInt8) {
                                gpu_tensor = leases[j]->storage;
                            } else {
                                gpu_tensor = lfs::core::Tensor::empty_exact(dst_shape, lfs::core::DataType::UInt8);
                                leases[j]->storage = gpu_tensor;
                            }
                            gpu_tensor.set_stream(decode_stream);

                            auto& staging_slot = decode_staging_->slots[slot_idx];
                            void* const staging = decode_staging_->ensure(staging_slot, frame.bytes());
                            if (staging) {
                                std::memcpy(staging, frame.pixels.get(), frame.bytes());
                                const cudaError_t copy_err = cudaMemcpyAsync(
                                    gpu_tensor.data_ptr(), staging, frame.bytes(),
                                    cudaMemcpyHostToDevice, decode_stream);
                                if (copy_err != cudaSuccess) {
                                    throw std::runtime_error(
                                        std::string("Pinned H2D copy failed: ") + cudaGetErrorString(copy_err));
                                }
                                cudaEvent_t recorded_event = nullptr;
                                if (staging_slot.ready_event) {
                                    const cudaError_t rec_err =
                                        cudaEventRecord(staging_slot.ready_event, decode_stream);
                                    if (rec_err == cudaSuccess) {
                                        recorded_event = staging_slot.ready_event;
                                    } else {
                                        log_cuda_error_if_failed(rec_err, "cudaEventRecord(pinned_h2d)");
                                    }
                                }
                                pending[slot_idx] = PendingPinnedUpload{
                                    .batch_index = index,
                                    .tensor = std::move(gpu_tensor),
                                    .lease = leases[j],
                                    .event = recorded_event,
                                    .active = true};
                            } else {
                                copy_decoded_u8_frame(frame, gpu_tensor, decode_stream);
                                std::shared_ptr<void> lease = leases[j];
                                try_complete_pair(batch[index].sequence_id, batch[index].loader_generation,
                                                  std::move(gpu_tensor), std::nullopt, std::nullopt, std::nullopt,
                                                  std::nullopt, std::move(lease));
                                decoded_as_pair[index] = true;
                            }
                        }

                        const size_t total_uploaded = decoded_u8_batch_indices.size();
                        const size_t first_tail =
                            total_uploaded >= PinnedUploadStaging::SLOTS ? (total_uploaded - PinnedUploadStaging::SLOTS) : 0;
                        for (size_t j = first_tail; j < total_uploaded; ++j) {
                            drain_slot(pending[j % PinnedUploadStaging::SLOTS]);
                        }
                    } catch (...) {
                        // Ensure any in-flight pinned DMA completes before unwinding leases/tensors.
                        log_cuda_error_if_failed(
                            cudaStreamSynchronize(decode_stream),
                            "cudaStreamSynchronize(pinned_h2d_unwind)");
                        throw;
                    }
                }

                bool has_remaining_items = false;
                for (size_t i = 0; i < batch.size(); ++i) {
                    if (!decoded_as_pair[i]) {
                        has_remaining_items = true;
                        break;
                    }
                }
                auto nvcodec = (has_remaining_items && nvcodec_hot_path_)
                                   ? acquire_nvcodec_loader(config_.decoder_pool_size)
                                   : nullptr;

                const auto prepare_sidecar = [&](const PrefetchedImage& item,
                                                 lfs::core::Tensor decoded) {
                    return finish_cached_sidecar(item, std::move(decoded), decode_stream);
                };
                const auto complete_sidecar = [&](const PrefetchedImage& item,
                                                  lfs::core::Tensor sidecar) {
                    auto ready_event = record_sidecar_ready_event(decode_stream);
                    if (item.is_depth) {
                        try_complete_pair(
                            item.sequence_id,
                            item.loader_generation,
                            std::nullopt,
                            std::nullopt,
                            std::move(sidecar),
                            std::nullopt,
                            std::move(ready_event));
                    } else {
                        try_complete_pair(
                            item.sequence_id,
                            item.loader_generation,
                            std::nullopt,
                            std::nullopt,
                            std::nullopt,
                            std::move(sidecar),
                            std::move(ready_event));
                    }
                };

                std::vector<size_t> rgb_batch_indices;
                rgb_batch_indices.reserve(batch.size());
                std::vector<size_t> rgb_jpeg2k_batch_indices;
                rgb_jpeg2k_batch_indices.reserve(batch.size());
                bool rgb_dtype_initialized = false;
                bool rgb_output_uint8 = false;
                for (size_t i = 0; i < batch.size(); ++i) {
                    if (decoded_as_pair[i])
                        continue;
                    if (!batch[i].is_mask && !batch[i].is_depth && !batch[i].is_normal &&
                        !batch[i].needs_processing &&
                        batch[i].jpeg_data) {
                        const auto& bytes = *batch[i].jpeg_data;
                        const bool is_jpeg2k = bytes.size() >= 2 && bytes[0] == 0xff && bytes[1] == 0x4f;
                        if (is_jpeg2k) {
                            rgb_jpeg2k_batch_indices.push_back(i);
                            continue;
                        }
                        if (!is_jpeg_data(bytes))
                            continue;
                        if (!rgb_dtype_initialized) {
                            rgb_dtype_initialized = true;
                            rgb_output_uint8 = batch[i].params.output_uint8;
                        }
                        if (batch[i].params.output_uint8 != rgb_output_uint8)
                            continue;
                        rgb_batch_indices.push_back(i);
                    }
                }
                if (!rgb_batch_indices.empty()) {
                    used_nvcodec_batch = true;
                    const auto acquire_begin = std::chrono::steady_clock::now();
                    auto leases = decoded_frame_ring_->acquire_batch(rgb_batch_indices.size());
                    ring_wait += std::chrono::steady_clock::now() - acquire_begin;
                    if (leases.empty()) {
                        if (decoded_frame_ring_->cancelled()) {
                            LOG_DEBUG("[PipelinedImageLoader] GPU batch decode cancelled during shutdown");
                            return;
                        }
                        throw std::runtime_error("decoded frame ring cancelled");
                    }
                    rgb_batch_indices.resize(leases.size());
                    std::vector<std::pair<const uint8_t*, size_t>> spans;
                    spans.reserve(rgb_batch_indices.size());
                    std::vector<lfs::core::Tensor*> reusable_outputs;
                    std::vector<lfs::core::Tensor*> reusable_hwc;
                    reusable_outputs.reserve(rgb_batch_indices.size());
                    reusable_hwc.reserve(rgb_batch_indices.size());
                    assert(rgb_batch_indices.size() <= decode_hwc_workspace_.size());
                    for (size_t i = 0; i < rgb_batch_indices.size(); ++i) {
                        const size_t index = rgb_batch_indices[i];
                        spans.emplace_back(batch[index].jpeg_data->data(),
                                           batch[index].jpeg_data->size());
                        reusable_outputs.push_back(&leases[i]->storage);
                        reusable_hwc.push_back(&decode_hwc_workspace_[i]);
                    }
                    auto decoded = nvcodec->decode_jpeg_batch_from_spans(
                        spans, decode_stream, rgb_output_uint8, true,
                        &reusable_hwc, &reusable_outputs);
                    if (decoded.size() != rgb_batch_indices.size()) {
                        throw std::runtime_error("JPEG batch decode returned wrong size");
                    }
                    for (size_t j = 0; j < rgb_batch_indices.size(); ++j) {
                        const size_t index = rgb_batch_indices[j];
                        if (rgb_output_uint8) {
                            capture_decoded_u8_tensor(
                                batch[index].cache_key, batch[index].params, decoded[j],
                                decode_stream, batch[index].loader_generation);
                        }
                        std::shared_ptr<void> lease = leases[j];
                        try_complete_pair(batch[index].sequence_id, batch[index].loader_generation,
                                          std::move(decoded[j]), std::nullopt, std::nullopt,
                                          std::nullopt, std::nullopt, std::move(lease));
                        decoded_as_pair[index] = true;
                    }
                }

                if (!rgb_jpeg2k_batch_indices.empty()) {
                    used_nvcodec_batch = true;
                    std::vector<std::pair<const uint8_t*, size_t>> spans;
                    spans.reserve(rgb_jpeg2k_batch_indices.size());
                    for (const size_t index : rgb_jpeg2k_batch_indices) {
                        spans.emplace_back(batch[index].jpeg_data->data(), batch[index].jpeg_data->size());
                    }
                    auto decoded = nvcodec->decode_jpeg2k_16bit_batch_from_spans(
                        spans, decode_stream, false);
                    if (decoded.size() != rgb_jpeg2k_batch_indices.size()) {
                        throw std::runtime_error("JPEG2000 RGB batch decode returned wrong size");
                    }
                    for (size_t j = 0; j < rgb_jpeg2k_batch_indices.size(); ++j) {
                        const size_t index = rgb_jpeg2k_batch_indices[j];
                        auto& tensor = decoded[j];
                        if (!tensor.is_valid() || tensor.ndim() != 3 || tensor.shape()[2] != 3) {
                            throw std::runtime_error("Decoded RGB JPEG2000 cache is not [H,W,3]");
                        }
                        tensor = tensor.permute({2, 0, 1}).contiguous();
                        tensor.set_stream(decode_stream);
                        if (batch[index].params.output_uint8) {
                            auto uint8_tensor = lfs::core::Tensor::empty(
                                tensor.shape(), lfs::core::Device::GPU, lfs::core::DataType::UInt8);
                            uint8_tensor.set_stream(decode_stream);
                            lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(tensor, uint8_tensor, lfs::gpu_ops::ImageConversion::F32CHWToU8CHW, tensor.shape()[1], tensor.shape()[2], tensor.shape()[0], {});
                            tensor = std::move(uint8_tensor);
                            capture_decoded_u8_tensor(
                                batch[index].cache_key, batch[index].params, tensor,
                                decode_stream, batch[index].loader_generation);
                        }
                        try_complete_pair(batch[index].sequence_id, batch[index].loader_generation,
                                          std::move(tensor), std::nullopt);
                        decoded_as_pair[index] = true;
                    }
                }

                for (size_t i = 0; i < batch.size(); ++i) {
                    if (decoded_as_pair[i]) {
                        continue;
                    }
                    try {
                        batch[i].params.cuda_stream = decode_stream;
                        if (batch[i].is_depth || batch[i].is_normal) {
                            // A frame's depth and normals share one batched decode when both are
                            // 16-bit J2K; raw float and 8-bit entries decode on their own.
                            const auto pairable = [](const PrefetchedImage& item) {
                                return item.jpeg_data && jpeg2k_sample_bits(*item.jpeg_data) == 16;
                            };
                            size_t pair_index = batch.size();
                            for (size_t j = i + 1; pairable(batch[i]) && j < batch.size(); ++j) {
                                if (!decoded_as_pair[j] &&
                                    batch[j].sequence_id == batch[i].sequence_id &&
                                    batch[j].is_depth != batch[i].is_depth &&
                                    (batch[j].is_depth || batch[j].is_normal) &&
                                    pairable(batch[j])) {
                                    pair_index = j;
                                    break;
                                }
                            }

                            if (pair_index != batch.size()) {
                                const std::vector<std::pair<const uint8_t*, size_t>> spans{
                                    {batch[i].jpeg_data->data(), batch[i].jpeg_data->size()},
                                    {batch[pair_index].jpeg_data->data(), batch[pair_index].jpeg_data->size()}};
                                auto decoded = nvcodec->decode_jpeg2k_16bit_batch_from_spans(
                                    spans, decode_stream, false);
                                if (decoded.size() != 2) {
                                    throw std::runtime_error("JPEG2000 sidecar pair decode returned wrong size");
                                }
                                auto first = prepare_sidecar(batch[i], std::move(decoded[0]));
                                auto second = prepare_sidecar(batch[pair_index], std::move(decoded[1]));
                                complete_sidecar(batch[i], std::move(first));
                                complete_sidecar(batch[pair_index], std::move(second));
                                decoded_as_pair[i] = true;
                                decoded_as_pair[pair_index] = true;
                            } else {
                                auto sidecar = decode_cached_sidecar(*nvcodec, batch[i], decode_stream);
                                if (!sidecar.is_valid() || sidecar.numel() == 0) {
                                    LOG_WARN("[PipelinedImageLoader] GPU sidecar decode failed for {}",
                                             lfs::core::path_to_utf8(batch[i].path));
                                    throw std::runtime_error("Invalid sidecar tensor");
                                }
                                complete_sidecar(batch[i], std::move(sidecar));
                                decoded_as_pair[i] = true;
                            }
                        } else if (batch[i].is_mask) {
                            lfs::core::Tensor mask_tensor;
                            const auto& bytes = *batch[i].jpeg_data;
                            const bool is_jpeg2k = bytes.size() >= 2 && bytes[0] == 0xff && bytes[1] == 0x4f;
                            if (is_jpeg2k) {
                                auto raw = nvcodec->decode_jpeg2k_16bit_from_memory_gpu(
                                    bytes, decode_stream, false, true, !batch[i].alpha_is_transparency);
                                mask_tensor = raw;
                            } else {
                                mask_tensor = nvcodec->load_image_from_memory_gpu(
                                    bytes, 1, 0, decode_stream, DecodeFormat::Mask);
                            }

                            if (!mask_tensor.is_valid() || mask_tensor.numel() == 0) {
                                LOG_WARN("[PipelinedImageLoader] GPU mask decode failed for {}",
                                         lfs::core::path_to_utf8(batch[i].path));
                                throw std::runtime_error("Invalid mask tensor");
                            }

                            if (mask_tensor.dtype() == lfs::core::DataType::UInt8)
                                mask_tensor = lfs::core::cuda::normalize_mask_bytes(mask_tensor);
                            if (batch[i].mask_params.invert)
                                mask_tensor = mask_tensor * -1.0f + 1.0f;
                            mask_tensor = finish_mask(mask_tensor, batch[i].mask_params.threshold);
                            try_complete_pair(batch[i].sequence_id, batch[i].loader_generation,
                                              std::nullopt, std::move(mask_tensor));
                            decoded_as_pair[i] = true;

                        } else {
                            if (batch[i].decoded_u8) {
                                auto tensor = upload_decoded_u8_frame(*batch[i].decoded_u8, decode_stream);
                                try_complete_pair(batch[i].sequence_id, batch[i].loader_generation,
                                                  std::move(tensor), std::nullopt);
                                decoded_as_pair[i] = true;
                                continue;
                            }
                            if (!batch[i].jpeg_data) {
                                throw std::runtime_error("Missing cached image payload");
                            }
                            if (!batch[i].needs_processing) {
                                if (auto cached = decode_float_chw(*batch[i].jpeg_data, decode_stream); cached.is_valid()) {
                                    try_complete_pair(batch[i].sequence_id, batch[i].loader_generation, std::move(cached), std::nullopt);
                                    decoded_as_pair[i] = true;
                                    continue;
                                }
                            }
                            used_nvcodec_batch = true;
                            const bool decode_from_base_cache = batch[i].needs_processing;
                            const bool decode_full_resolution =
                                decode_from_base_cache && batch[i].params.undistort;
                            auto tensor = nvcodec->load_image_from_memory_gpu(
                                *batch[i].jpeg_data,
                                decode_from_base_cache && !decode_full_resolution
                                    ? batch[i].params.resize_factor
                                    : 1,
                                decode_from_base_cache && !decode_full_resolution
                                    ? batch[i].params.max_width
                                    : 0,
                                batch[i].params.cuda_stream,
                                DecodeFormat::RGB,
                                decode_from_base_cache ? decode_params_for(batch[i].params).output_uint8
                                                       : batch[i].params.output_uint8);

                            if (!tensor.is_valid() || tensor.numel() == 0) {
                                LOG_WARN("[PipelinedImageLoader] GPU decode failed for {}",
                                         lfs::core::path_to_utf8(batch[i].path));
                                throw std::runtime_error("Invalid tensor");
                            }

                            if (decode_from_base_cache) {
                                finish_image(tensor, batch[i].params);
                                if (needs_derived_cache_gpu_stage(tensor, batch[i].params)) {
                                    const DerivedCacheStageGuard cache_stage(*this);
                                    if (cache_stage.acquired()) {
                                        auto staged = stage_derived_cache(tensor, batch[i].cache_key, batch[i].params);
                                        encode_derived_cache(*nvcodec, staged, batch[i].cache_key, batch[i].params);
                                    }
                                } else {
                                    (void)stage_derived_cache(tensor, batch[i].cache_key, batch[i].params);
                                }
                            } else if (batch[i].params.output_uint8) {
                                capture_decoded_u8_tensor(
                                    batch[i].cache_key, batch[i].params, tensor,
                                    decode_stream, batch[i].loader_generation);
                            }

                            try_complete_pair(batch[i].sequence_id, batch[i].loader_generation,
                                              std::move(tensor), std::nullopt);
                            decoded_as_pair[i] = true;
                        }
                    } catch (...) {
                        auto& item = batch[i];
                        const auto message =
                            describe_current_exception("non-standard nvImageCodec exception");
                        if (item.is_cache_hit) {
                            const char* kind = item.is_depth    ? "depth sidecar"
                                               : item.is_normal ? "normal sidecar"
                                               : item.is_mask   ? "mask"
                                                                : "image";
                            LOG_WARN("[PipelinedImageLoader] Cached {} decode failed for {}; "
                                     "evicting cache entry and reprocessing: {}",
                                     kind,
                                     lfs::core::path_to_utf8(item.path),
                                     message);
                            invalidate_cache_entry(item.cache_key);
                        }
                        item.is_cache_hit = false;
                        item.needs_processing = true;
                        if (item.raw_bytes.empty()) {
                            try {
                                item.raw_bytes = read_file(item.path);
                            } catch (...) { // LFS-CENSUS-OK(empty-catch): report the read failure through the paired task result.
                                const auto failure_message = describe_current_exception(
                                    "failed to read sidecar for decoder fallback");
                                std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                                if (item.is_mask || item.is_depth || item.is_normal) {
                                    const auto kind = item.is_mask    ? SidecarKind::Mask
                                                      : item.is_depth ? SidecarKind::Depth
                                                                      : SidecarKind::Normal;
                                    fail_sidecar_locked(item.sequence_id, item.loader_generation,
                                                        kind, item.path,
                                                        failure_message, lock);
                                } else {
                                    lock.unlock();
                                    publish_image_failure(
                                        item.sequence_id,
                                        item.loader_generation,
                                        item.path,
                                        failure_message);
                                }
                                continue;
                            }
                        }
                        item.params.cuda_stream = nullptr; // the cold worker decodes on its own stream
                        cold_queue_.push(std::move(item));
                    }
                }

                std::lock_guard<std::mutex> lock(stats_mutex_);
                ++stats_.gpu_batch_decodes;
                if (used_nvcodec_batch)
                    ++stats_.gpu_jpeg_batch_decodes;
                stats_.total_decode_calls += batch.size();

                record_batch_latency();

            } catch (...) {
                LOG_ERROR("[PipelinedImageLoader] Batch decode error: {}",
                          describe_current_exception("non-standard nvImageCodec exception"));
                for (size_t i = 0; i < batch.size(); ++i) {
                    if (decoded_as_pair[i])
                        continue;
                    auto& item = batch[i];
                    if (item.decoded_u8) {
                        decoded_u8_cache_.erase(item.cache_key);
                        item.decoded_u8.reset();
                    }
                    item.is_cache_hit = false;
                    item.needs_processing = true;
                    if (item.raw_bytes.empty()) {
                        try {
                            item.raw_bytes = read_file(item.path);
                        } catch (...) { // LFS-CENSUS-OK(empty-catch): report the read failure through the paired task result.
                            const auto failure_message = describe_current_exception(
                                "failed to read sidecar for decoder fallback");
                            std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                            if (item.is_mask || item.is_depth || item.is_normal) {
                                const auto kind = item.is_mask    ? SidecarKind::Mask
                                                  : item.is_depth ? SidecarKind::Depth
                                                                  : SidecarKind::Normal;
                                fail_sidecar_locked(item.sequence_id, item.loader_generation,
                                                    kind, item.path,
                                                    failure_message, lock);
                            } else {
                                lock.unlock();
                                publish_image_failure(
                                    item.sequence_id,
                                    item.loader_generation,
                                    item.path,
                                    failure_message);
                            }
                            continue;
                        }
                    }
                    if (item.params.cuda_stream == decode_stream)
                        item.params.cuda_stream = nullptr;
                    cold_queue_.push(std::move(item));
                }
                record_batch_latency();
            }
        }
    }

    void PipelinedImageLoader::cold_process_thread_func(void* const stream) {
        const lfs::core::GpuBackendScope backend(lfs::core::GpuBackend::CUDA);
        LFS_VRAM_SCOPE("io.image_loader.cold");
        const auto sidecar_stream = static_cast<cudaStream_t>(stream);
        const lfs::core::CUDAStreamGuard execution_scope(sidecar_stream);
        while (running_) {
            PrefetchedImage item;
            try {
                item = cold_queue_.pop();
                item.params.cuda_stream = sidecar_stream;
            } catch (const std::runtime_error&) {
                break;
            }

            try {
                // Wait before acquiring a decoder: with one cold worker/decoder,
                // the sidecar queued ahead of this image must remain runnable.
                bool got_shared_mask = false;
                if (item.rgb_mask_source.valid()) {
                    try {
                        item.rgb_mask = item.rgb_mask_source.get();
                        got_shared_mask = true;
                    } catch (...) {
                        LOG_DEBUG("Source mask sharing unavailable; retrying the regular fill decode");
                    }
                }
                auto nvcodec = nvcodec_hot_path_ ? acquire_nvcodec_loader(config_.decoder_pool_size) : nullptr;
                if (item.params.input_lut && !item.is_mask && !item.is_depth && !item.is_normal)
                    warn_about_8bit_input_lut(item.path, warned_8bit_input_lut_);

                if (item.alpha_as_mask) {
                    const cudaStream_t alpha_stream = sidecar_stream;
                    const auto decode_params = decode_params_for(item.params);
                    const MaskedImageFill fill{
                        .mask = {},
                        .alpha = true,
                        .invert = item.alpha_mask_params.invert,
                        .threshold = item.alpha_mask_params.threshold,
                        .keep_high_band = item.mask_keep_high_band};
                    const bool rgba_downscale =
                        !item.undistort && (item.params.resize_factor > 1 || item.params.max_width > 0);
                    lfs::core::Tensor rgb;
                    lfs::core::Tensor alpha;
                    size_t H = 0;
                    size_t W = 0;
                    {
                        std::optional<GpuDownscaleGuard> downscale_guard;
                        if (rgba_downscale)
                            downscale_guard.emplace(*this);
                        auto rgba = load_rgba_image_cpu_decoded(
                            item.path,
                            item.undistort ? 1 : item.params.resize_factor,
                            item.undistort ? 0 : item.params.max_width,
                            alpha_stream,
                            decodes_16bit(decode_params), !item.alpha_is_transparency,
                            item.fill_masked_rgb ? &fill : nullptr,
                            item.undistort ? lfs::core::MaskSampling::Continuous : item.alpha_mask_params.sampling,
                            false, decodes_float(item.path, decode_params));
                        H = rgba.shape()[1];
                        W = rgba.shape()[2];
                        rgb = rgba.slice(0, 0, 3).clone();
                        alpha = rgba.slice(0, 3, 4).squeeze(0).clone();
                        rgba = {};
                        if (rgba_downscale && alpha_stream)
                            log_cuda_error_if_failed(cudaStreamSynchronize(alpha_stream),
                                                     "cudaStreamSynchronize(downscale)");
                    }
                    rgb.sync_to_stream(alpha_stream);
                    alpha.sync_to_stream(alpha_stream);
                    if (decode_params.output_uint8) {
                        auto rgb_uint8 = lfs::core::Tensor::empty(
                            rgb.shape(), lfs::core::Device::GPU, lfs::core::DataType::UInt8);
                        lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(rgb, rgb_uint8, lfs::gpu_ops::ImageConversion::F32CHWToU8CHW, H, W, 3, {});
                        rgb = std::move(rgb_uint8);
                    }

                    if (item.undistort) {
                        const auto scaled = lfs::core::prepare_undistort_params(
                            *item.undistort, static_cast<int>(W), static_cast<int>(H),
                            item.params.resize_factor,
                            item.params.max_width);
                        apply_requested_undistort(rgb, decode_params, item.params.input_lut != nullptr);
                        const UndistortSlotGuard slot;
                        alpha = lfs::core::undistort_mask_area(
                            alpha, scaled, alpha_stream, item.alpha_mask_params.sampling);
                    }
                    apply_requested_input_lut(rgb, item.params);
                    apply_requested_sharpen(rgb, item.params);

                    // Match the first load to the lossless alpha cache's 16-bit grid.
                    {
                        const size_t alpha_h = alpha.shape()[0];
                        const size_t alpha_w = alpha.shape()[1];
                        auto alpha_u16 = lfs::core::Tensor::empty(
                            alpha.shape(), lfs::core::Device::GPU, lfs::core::DataType::Float16);
                        lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(alpha, alpha_u16, lfs::gpu_ops::ImageConversion::F32HWCToU16HWC, alpha_h, alpha_w, 1, {});
                        if (item.alpha_is_transparency) {
                            lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(alpha_u16, alpha, lfs::gpu_ops::ImageConversion::U16HWCToF32HWC, alpha_h, alpha_w, 1, {});
                        } else {
                            lfs::core::cuda::normalize_mask_u16(
                                reinterpret_cast<const uint16_t*>(alpha_u16.data_ptr()), alpha.ptr<float>(),
                                alpha_h * alpha_w, alpha_stream);
                        }
                    }

                    // Copies for the caches come first, so that training gets the image before the slow encodes.
                    const auto alpha_key = alpha_cache_key(
                        item.path, item.params, item.alpha_mask_params.sampling, item.alpha_is_transparency);
                    const bool invert_alpha = item.alpha_mask_params.invert;
                    std::optional<DerivedCacheStageGuard> rgb_cache_stage;
                    lfs::core::Tensor rgb_cache_input;
                    lfs::core::Tensor alpha_cache_input;
                    std::optional<CacheWriteGuard> rgb_cache_write;
                    std::optional<CacheWriteGuard> alpha_cache_write;
                    if (!item.params.skip_blob_cache && nvcodec) {
                        if (needs_derived_cache_gpu_stage(rgb, item.params)) {
                            rgb_cache_stage.emplace(*this);
                            if (rgb_cache_stage->acquired())
                                rgb_cache_input = stage_derived_cache(rgb, item.cache_key, item.params);
                            if (!rgb_cache_input.is_valid())
                                rgb_cache_stage.reset();
                        } else {
                            (void)stage_derived_cache(rgb, item.cache_key, item.params);
                        }
                        if (rgb_cache_input.is_valid())
                            rgb_cache_write.emplace(*this, item, item.cache_key);
                        try {
                            // The cutoff writes a new tensor; an inversion or a soft mask delivers this one.
                            alpha_cache_input = invert_alpha || !(item.alpha_mask_params.threshold > 0.0f)
                                                    ? alpha.clone()
                                                    : alpha;
                            alpha_cache_write.emplace(*this, item, alpha_key);
                        } catch (...) {
                            alpha_cache_input = {};
                            LOG_DEBUG("[PipelinedImageLoader] Alpha cache copy skipped for {}: {}",
                                      lfs::core::path_to_utf8(item.path),
                                      describe_current_exception("non-standard cache staging exception"));
                        }
                    }

                    if (invert_alpha)
                        lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->mask(alpha, lfs::gpu_ops::MaskTransform::Invert, 0.f);
                    alpha = finish_mask(alpha, item.alpha_mask_params.threshold);
                    rgb.set_stream(alpha_stream);
                    alpha.set_stream(alpha_stream);
                    if (alpha_stream) {
                        log_cuda_error_if_failed(cudaStreamSynchronize(alpha_stream), "cudaStreamSynchronize(alpha)");
                    }

                    try_complete_pair(item.sequence_id, item.loader_generation,
                                      std::move(rgb), std::move(alpha));
                    if (rgb_cache_input.is_valid()) {
                        if (running_.load(std::memory_order_acquire))
                            encode_derived_cache(*nvcodec, rgb_cache_input, item.cache_key, item.params);
                        rgb_cache_input = {};
                        rgb_cache_stage.reset();
                        rgb_cache_write.reset();
                    }
                    if (alpha_cache_input.is_valid()) {
                        try {
                            auto alpha_jpeg = nvcodec->encode_grayscale_to_jpeg2k(alpha_cache_input, alpha_stream, true, false);
                            put_in_jpeg_cache(alpha_key,
                                              std::make_shared<std::vector<uint8_t>>(std::move(alpha_jpeg)));
                        } catch (...) {
                            LOG_DEBUG("[PipelinedImageLoader] Alpha cache encode skipped for {}: {}",
                                      lfs::core::path_to_utf8(item.path),
                                      describe_current_exception("non-standard nvImageCodec exception"));
                        }
                    }

                } else if (item.is_mask || item.is_depth) {
                    const cudaStream_t aux_stream = sidecar_stream;
                    const lfs::core::CUDAStreamGuard stream_guard(aux_stream);
                    lfs::core::Tensor aux_tensor;
                    bool used_gpu = false;
                    lfs::core::Tensor depth_samples_u8;
                    bool float_depth = false;
                    bool share_processed_mask_source = false;
                    const bool semantic_mask =
                        item.is_mask && item.mask_params.sampling == lfs::core::MaskSampling::ThreeClass;
                    auto extension = lfs::core::path_to_utf8(item.path.extension());
                    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char ch) {
                        return static_cast<char>(std::tolower(ch));
                    });
                    const bool explicit_tiff_mask = item.is_mask && (extension == ".tif" || extension == ".tiff");
                    // Depth sidecars keep their first-touch 16-bit PNG precision by
                    // decoding with stb before the processed tensor is transcoded.
                    if (nvcodec && !item.is_depth && !explicit_tiff_mask) {
                        if (!item.cpu_decode && !is_png_or_webp(item.raw_bytes)) {
                            try {
                                const NvcodecSlotGuard slot;
                                const int rf = item.undistort || item.mask_source_promise || semantic_mask ||
                                                       !item.extra_mask_paths.empty()
                                                   ? 1
                                                   : item.params.resize_factor;
                                const int mw = item.undistort || item.mask_source_promise || semantic_mask ||
                                                       !item.extra_mask_paths.empty()
                                                   ? 0
                                                   : item.params.max_width;
                                const auto fmt = item.is_mask ? DecodeFormat::Mask : DecodeFormat::Grayscale;
                                if (!item.raw_bytes.empty()) {
                                    aux_tensor = nvcodec->load_image_from_memory_gpu(
                                        item.raw_bytes, rf, mw, aux_stream, fmt);
                                } else {
                                    aux_tensor = nvcodec->load_image_gpu(item.path, rf, mw, aux_stream, fmt);
                                }
                                used_gpu = true;
                            } catch (const std::exception& e) {
                                // The CPU decoders below take over.
                                LOG_DEBUG("GPU decode of '{}' failed ({}); decoding it on the CPU",
                                          lfs::core::path_to_utf8(item.path), e.what());
                            }
                        }
                        std::vector<uint8_t>().swap(item.raw_bytes);
                    }

                    if (!used_gpu && item.is_mask) {
                        auto mask_params = item.params;
                        mask_params.cuda_stream = aux_stream;
                        mask_params.resize_factor = item.undistort || item.mask_source_promise || semantic_mask ||
                                                            !item.extra_mask_paths.empty()
                                                        ? 1
                                                        : item.params.resize_factor;
                        mask_params.max_width = item.undistort || item.mask_source_promise || semantic_mask ||
                                                        !item.extra_mask_paths.empty()
                                                    ? 0
                                                    : item.params.max_width;
                        aux_tensor = load_mask_image_cpu_decoded(item.path, mask_params).squeeze(0);
                        used_gpu = true;
                    }
                    if (item.is_mask && used_gpu && !item.extra_mask_paths.empty()) {
                        if (!aux_tensor.is_valid() || aux_tensor.ndim() != 2)
                            throw std::runtime_error("Mask preprocessing produced an invalid tensor");
                        if (aux_tensor.dtype() == lfs::core::DataType::UInt8)
                            aux_tensor = lfs::core::cuda::normalize_mask_bytes(aux_tensor);
                        else if (aux_tensor.dtype() != lfs::core::DataType::Float32)
                            aux_tensor = aux_tensor.to(lfs::core::DataType::Float32);
                        aux_tensor = combine_extra_masks(std::move(aux_tensor), item.extra_mask_paths, item.mask_params, aux_stream);
                    }
                    if ((item.mask_source_promise || semantic_mask || !item.extra_mask_paths.empty()) && used_gpu) {
                        if (!aux_tensor.is_valid() || aux_tensor.ndim() != 2)
                            throw std::runtime_error("Mask preprocessing produced an invalid tensor");
                        const int src_h = static_cast<int>(aux_tensor.shape()[0]);
                        const int src_w = static_cast<int>(aux_tensor.shape()[1]);
                        const auto [target_w, target_h] = sidecar_target_size(item, src_w, src_h);
                        // The undistortion warp classifies semantic source samples itself.
                        if (target_w != src_w || target_h != src_h || (semantic_mask && !item.undistort)) {
                            if (item.mask_source_promise)
                                item.mask_source_promise->set_value(aux_tensor);
                            aux_tensor = resize_mask(
                                aux_tensor, target_h, target_w, item.mask_params.sampling, aux_stream);
                        } else if (item.undistort) {
                            if (item.mask_source_promise)
                                item.mask_source_promise->set_value(aux_tensor);
                        } else if (item.mask_source_promise) {
                            // The source and processed grids coincide. Share the
                            // final grid after quantization instead of copying it.
                            share_processed_mask_source = true;
                        }
                    }
                    if (!used_gpu) {
                        // Only depth priors are left here: every mask was decoded above.
                        // nvImageCodec truncates to 8 bits; 16-bit depth must keep its precision.
                        const auto samples = load_prior_samples(item.path, 1);
                        const int src_w = samples.width;
                        const int src_h = samples.height;
                        const lfs::core::TensorShape shape(
                            {static_cast<size_t>(src_h), static_cast<size_t>(src_w)});
                        lfs::core::Tensor gpu_gray;
                        if (samples.type == PriorSamples::Type::UInt16) {
                            // Float16 is only a 2-byte container for the uint16 samples (no UInt16 dtype).
                            auto cpu_tensor = lfs::core::Tensor::from_blob(
                                samples.data.get(), shape, lfs::core::Device::CPU, lfs::core::DataType::Float16);
                            auto gpu_staging = cpu_tensor.to(lfs::core::Device::GPU, aux_stream);
                            synchronize_async_upload_before_free(gpu_staging.stream(), "depth");
                            gpu_gray = lfs::core::Tensor::empty(
                                shape, lfs::core::Device::GPU, lfs::core::DataType::Float32);
                            lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(gpu_staging, gpu_gray, lfs::gpu_ops::ImageConversion::U16HWCToF32HWC, static_cast<size_t>(src_h), static_cast<size_t>(src_w), 1, {});
                        } else if (samples.type == PriorSamples::Type::UInt8) {
                            auto cpu_tensor = lfs::core::Tensor::empty(
                                shape, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
                            std::memcpy(cpu_tensor.data_ptr(), samples.data.get(), cpu_tensor.bytes());
                            gpu_gray = cpu_tensor.to(lfs::core::Device::GPU, aux_stream);
                        } else {
                            float_depth = lfs::core::image_quantization_step(item.path) == 0.0f;
                            auto cpu_tensor = lfs::core::Tensor::from_blob(
                                samples.data.get(), shape, lfs::core::Device::CPU, lfs::core::DataType::Float32);
                            gpu_gray = cpu_tensor.to(lfs::core::Device::GPU, aux_stream);
                            synchronize_async_upload_before_free(gpu_gray.stream(), "depth");
                        }

                        const auto [target_w, target_h] = sidecar_target_size(item, src_w, src_h);

                        if (item.is_depth) {
                            if (gpu_gray.dtype() == lfs::core::DataType::UInt8) {
                                if (item.prior_own_size)
                                    depth_samples_u8 = gpu_gray;
                                gpu_gray = gpu_gray.to(lfs::core::DataType::Float32).div(255.0f);
                            }
                            if (item.prior_own_size) {
                                aux_tensor = std::move(gpu_gray);
                                (void)aux_tensor.ptr<float>(); // materialized before the ready event
                            } else {
                                aux_tensor = lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->resize(gpu_gray, target_h, target_w, lfs::gpu_ops::Resample::DepthPrior, 2);
                            }
                        } else if (target_w != src_w || target_h != src_h) {
                            aux_tensor = resize_mask(gpu_gray, target_h, target_w, item.mask_params.sampling, aux_stream);
                        } else if (gpu_gray.dtype() == lfs::core::DataType::Float32) {
                            aux_tensor = std::move(gpu_gray);
                        } else {
                            aux_tensor = lfs::core::cuda::normalize_mask_bytes(gpu_gray);
                        }
                    }

                    if (!aux_tensor.is_valid() || aux_tensor.ndim() != 2) {
                        throw std::runtime_error(
                            item.is_mask ? "Mask preprocessing produced an invalid tensor"
                                         : "Depth preprocessing produced an invalid tensor");
                    }
                    if (item.is_mask && aux_tensor.dtype() == lfs::core::DataType::UInt8) {
                        aux_tensor = lfs::core::cuda::normalize_mask_bytes(aux_tensor);
                    }
                    const size_t H = aux_tensor.shape()[0];
                    const size_t W = aux_tensor.shape()[1];

                    if (item.undistort) {
                        const auto scaled = lfs::core::prepare_undistort_params(
                            *item.undistort,
                            static_cast<int>(W), static_cast<int>(H),
                            item.params.resize_factor,
                            item.params.max_width);
                        const UndistortSlotGuard slot;
                        aux_tensor = item.is_depth
                                         ? lfs::core::undistort_depth_area(aux_tensor, scaled, aux_stream)
                                         : lfs::core::undistort_mask_area(
                                               aux_tensor, scaled, aux_stream, item.mask_params.sampling);
                    }

                    // The first visit must use the same bytes as every cache visit.
                    const bool cache_mask = item.is_mask && !item.params.skip_blob_cache && static_cast<bool>(nvcodec);
                    auto mask_bytes = item.is_mask ? lfs::core::cuda::quantize_mask_to_byte_grid(
                                                         aux_tensor, cache_mask || share_processed_mask_source)
                                                   : lfs::core::Tensor{};
                    if (share_processed_mask_source)
                        item.mask_source_promise->set_value(mask_bytes);

                    if (item.is_mask) {
                        if (item.mask_params.invert) {
                            lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->mask(aux_tensor, lfs::gpu_ops::MaskTransform::Invert, 0.f);
                        }
                        aux_tensor = finish_mask(aux_tensor, item.mask_params.threshold);
                        aux_tensor.set_stream(aux_stream);
                        if (aux_stream) {
                            log_cuda_error_if_failed(cudaStreamSynchronize(aux_stream), "cudaStreamSynchronize(aux)");
                        }
                    } else {
                        if (!item.prior_own_size && item.aux_target_width > 0 && item.aux_target_height > 0 &&
                            aux_tensor.ndim() == 2 &&
                            (static_cast<int>(aux_tensor.shape()[1]) != item.aux_target_width ||
                             static_cast<int>(aux_tensor.shape()[0]) != item.aux_target_height)) {
                            aux_tensor = lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->resize(aux_tensor, item.aux_target_height, item.aux_target_width, lfs::gpu_ops::Resample::DepthPrior, 2);
                        }
                        aux_tensor = aux_tensor.contiguous();
                    }
                    if (item.is_mask) {
                        // Training gets the mask first; the encoder reads mask_bytes, which is separate storage.
                        std::optional<CacheWriteGuard> cache_write;
                        if (cache_mask)
                            cache_write.emplace(*this, item, item.cache_key);
                        try_complete_pair(item.sequence_id, item.loader_generation,
                                          std::nullopt, std::move(aux_tensor));
                        if (cache_mask) {
                            try {
                                auto jpeg_bytes = nvcodec->encode_grayscale_to_jpeg2k(mask_bytes, aux_stream, true, true);
                                put_in_jpeg_cache(item.cache_key,
                                                  std::make_shared<std::vector<uint8_t>>(std::move(jpeg_bytes)));
                            } catch (...) {
                                LOG_DEBUG("[PipelinedImageLoader] Mask cache encode skipped for {}: {}",
                                          lfs::core::path_to_utf8(item.path),
                                          describe_current_exception("non-standard nvImageCodec exception"));
                            }
                        }
                    } else {
                        // Stage a separate cache copy before recording ready_event so training
                        // receives depth immediately without waiting on the J2K encode.
                        const bool can_cache_depth =
                            nvcodec && !item.params.skip_blob_cache && !item.skip_sidecar_cache && nvcodec_hot_path_;
                        const SidecarCacheFormat depth_cache_format =
                            depth_samples_u8.is_valid() ? SidecarCacheFormat::Depth8
                            : float_depth               ? SidecarCacheFormat::DepthFloat
                                                        : SidecarCacheFormat::Depth;
                        const bool depth_cache_raw = depth_cache_format == SidecarCacheFormat::DepthFloat;
                        lfs::core::Tensor depth_cache_staging;
                        std::optional<CacheWriteGuard> cache_write;
                        if (can_cache_depth &&
                            (depth_cache_raw || jpeg2k_cache_available_.load(std::memory_order_relaxed))) {
                            try {
                                if (depth_samples_u8.is_valid()) {
                                    depth_cache_staging = std::move(depth_samples_u8);
                                } else if (float_depth) {
                                    depth_cache_staging = aux_tensor.clone();
                                } else {
                                    depth_cache_staging = lfs::core::Tensor::empty(
                                        aux_tensor.shape(), lfs::core::Device::GPU, lfs::core::DataType::Float16);
                                    cuda::launch_float32_hwc_to_uint16_hwc(
                                        aux_tensor.ptr<float>(),
                                        reinterpret_cast<uint16_t*>(depth_cache_staging.data_ptr()),
                                        aux_tensor.shape()[0], aux_tensor.shape()[1], 1, sidecar_stream);
                                }
                                if (depth_cache_staging.is_valid()) {
                                    cache_write.emplace(*this, item, item.cache_key);
                                }
                            } catch (...) {
                                depth_cache_staging = {};
                                LOG_DEBUG("[PipelinedImageLoader] Depth cache staging skipped for {}: {}",
                                          lfs::core::path_to_utf8(item.path),
                                          describe_current_exception("non-standard depth staging exception"));
                            }
                        }
                        depth_samples_u8 = {};
                        auto ready_event = record_sidecar_ready_event(sidecar_stream);
                        try_complete_pair(
                            item.sequence_id,
                            item.loader_generation,
                            std::nullopt,
                            std::nullopt,
                            std::move(aux_tensor),
                            std::nullopt,
                            std::move(ready_event));
                        if (depth_cache_staging.is_valid() && running_.load(std::memory_order_acquire)) {
                            write_sidecar_cache(*nvcodec, depth_cache_staging, item,
                                                depth_cache_format, sidecar_stream);
                        }
                    }

                } else if (item.is_normal) {
                    const lfs::core::CUDAStreamGuard stream_guard(sidecar_stream);
                    // nvimagecodec truncates to 8 bits; 16-bit normal priors
                    // must keep their precision, so both paths decode on CPU.
                    // The v = n*0.5 + 0.5 file encoding (with the sRGB display
                    // transform when the startup probe detected it), Y/Z flip,
                    // and world->camera rotation are all inverted in one GPU
                    // kernel; the loss re-normalizes per pixel, so resampling
                    // shrinkage is fine.
                    const auto samples = load_prior_samples(item.path, 3);
                    const int src_w = samples.width;
                    const int src_h = samples.height;
                    const bool normal_16bit = samples.type == PriorSamples::Type::UInt16;
                    const bool normal_float = samples.type == PriorSamples::Type::Float32;
                    // Float16 is only a 2-byte container for the uint16 samples (no UInt16 dtype).
                    const auto cpu_tensor = lfs::core::Tensor::from_blob(
                        samples.data.get(),
                        lfs::core::TensorShape({static_cast<size_t>(src_h), static_cast<size_t>(src_w), 3}),
                        lfs::core::Device::CPU,
                        normal_float   ? lfs::core::DataType::Float32
                        : normal_16bit ? lfs::core::DataType::Float16
                                       : lfs::core::DataType::UInt8);
                    auto gpu_staging = cpu_tensor.to(lfs::core::Device::GPU, sidecar_stream);
                    synchronize_async_upload_before_free(gpu_staging.stream(), "normal");

                    const auto prior_transform = normal_prior_transform(item);

                    auto normal_tensor = lfs::core::Tensor::empty(
                        lfs::core::TensorShape(
                            {3, static_cast<size_t>(src_h), static_cast<size_t>(src_w)}),
                        lfs::core::Device::GPU, lfs::core::DataType::Float32);
                    if (normal_float) {
                        lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(gpu_staging, normal_tensor, lfs::gpu_ops::ImageConversion::NormalPriorF32, static_cast<size_t>(src_h), static_cast<size_t>(src_w), 3, prior_transform);
                    } else if (normal_16bit) {
                        lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(gpu_staging, normal_tensor, lfs::gpu_ops::ImageConversion::NormalPriorU16, static_cast<size_t>(src_h), static_cast<size_t>(src_w), 3, prior_transform);
                    } else {
                        lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->convert(gpu_staging, normal_tensor, lfs::gpu_ops::ImageConversion::NormalPriorU8, static_cast<size_t>(src_h), static_cast<size_t>(src_w), 3, prior_transform);
                    }

                    const auto [target_w, target_h] = sidecar_target_size(item, src_w, src_h);
                    if (!item.prior_own_size) {
                        // Release full-resolution upload staging before resize/undistort.
                        gpu_staging = {};
                        normal_tensor = lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->resize(normal_tensor, target_h, target_w, lfs::gpu_ops::Resample::NormalPrior, 2);
                    }

                    if (!normal_tensor.is_valid() || normal_tensor.ndim() != 3 || normal_tensor.shape()[0] != 3) {
                        throw std::runtime_error("Normal preprocessing produced an invalid tensor");
                    }
                    if (item.undistort) {
                        const auto scaled = lfs::core::prepare_undistort_params(
                            *item.undistort,
                            static_cast<int>(normal_tensor.shape()[2]),
                            static_cast<int>(normal_tensor.shape()[1]),
                            item.params.resize_factor,
                            item.params.max_width);
                        const UndistortSlotGuard slot;
                        normal_tensor = lfs::core::undistort_normal_area(normal_tensor, scaled, sidecar_stream);
                    }

                    if (!item.prior_own_size && item.aux_target_width > 0 && item.aux_target_height > 0 &&
                        normal_tensor.ndim() == 3 &&
                        (static_cast<int>(normal_tensor.shape()[2]) != item.aux_target_width ||
                         static_cast<int>(normal_tensor.shape()[1]) != item.aux_target_height)) {
                        normal_tensor = lfs::core::shared_image_ops(lfs::core::GpuBackend::CUDA)->resize(normal_tensor, item.aux_target_height, item.aux_target_width, lfs::gpu_ops::Resample::NormalPrior, 2);
                    }
                    normal_tensor = normal_tensor.contiguous();
                    if (!normal_tensor.is_valid() || normal_tensor.ndim() != 3 || normal_tensor.shape()[0] != 3) {
                        throw std::runtime_error("Normal preprocessing produced an invalid tensor");
                    }

                    // Stage a separate cache copy before recording ready_event so training
                    // receives the normal map immediately without waiting on the J2K encode.
                    const bool can_cache_normal =
                        nvcodec && !item.params.skip_blob_cache && !item.skip_sidecar_cache && nvcodec_hot_path_;
                    lfs::core::Tensor normal_cache_staging;
                    SidecarCacheFormat normal_cache_format = SidecarCacheFormat::Normal;
                    std::optional<CacheWriteGuard> cache_write;
                    if (can_cache_normal) {
                        try {
                            if (item.prior_own_size) {
                                normal_cache_format = normal_float   ? SidecarCacheFormat::NormalSamplesFloat
                                                      : normal_16bit ? SidecarCacheFormat::NormalSamples16
                                                                     : SidecarCacheFormat::NormalSamples8;
                                const bool raw_format =
                                    normal_cache_format == SidecarCacheFormat::NormalSamplesFloat ||
                                    normal_cache_format == SidecarCacheFormat::NormalSamples8;
                                if (raw_format || jpeg2k_cache_available_.load(std::memory_order_relaxed)) {
                                    normal_cache_staging = std::move(gpu_staging);
                                }
                            } else if (jpeg2k_cache_available_.load(std::memory_order_relaxed)) {
                                normal_cache_format = SidecarCacheFormat::Normal;
                                const size_t height = normal_tensor.shape()[1];
                                const size_t width = normal_tensor.shape()[2];
                                normal_cache_staging = lfs::core::Tensor::empty(
                                    lfs::core::TensorShape({height, width, size_t{3}}),
                                    lfs::core::Device::GPU,
                                    lfs::core::DataType::Float16);
                                cuda::launch_normal_chw_to_uint16_hwc(
                                    normal_tensor.ptr<float>(),
                                    reinterpret_cast<uint16_t*>(normal_cache_staging.data_ptr()),
                                    height, width, sidecar_stream);
                            }
                            if (normal_cache_staging.is_valid()) {
                                cache_write.emplace(*this, item, item.cache_key);
                            }
                        } catch (...) {
                            normal_cache_staging = {};
                            LOG_DEBUG("[PipelinedImageLoader] Normal cache staging skipped for {}: {}",
                                      lfs::core::path_to_utf8(item.path),
                                      describe_current_exception("non-standard normal staging exception"));
                        }
                    }
                    gpu_staging = {};
                    auto ready_event = record_sidecar_ready_event(sidecar_stream);

                    try_complete_pair(
                        item.sequence_id,
                        item.loader_generation,
                        std::nullopt,
                        std::nullopt,
                        std::nullopt,
                        std::move(normal_tensor),
                        std::move(ready_event));
                    if (normal_cache_staging.is_valid() && running_.load(std::memory_order_acquire)) {
                        write_sidecar_cache(*nvcodec, normal_cache_staging, item,
                                            normal_cache_format, sidecar_stream);
                    }
                } else {
                    const cudaStream_t rgb_stream = sidecar_stream;
                    if (!nvcodec && is_decoded_u8_cache_eligible(item.params)) {
                        if (auto cached_decoded = load_cached_decoded_u8(item.cache_key, item.params)) {
                            item.rgb_mask.reset();
                            item.rgb_mask_source = {};
                            {
                                std::lock_guard<std::mutex> lock(stats_mutex_);
                                ++stats_.decoded_u8_cache_hits;
                            }
                            auto decoded = upload_decoded_u8_frame(*cached_decoded, rgb_stream);
                            try_complete_pair(item.sequence_id, item.loader_generation,
                                              std::move(decoded), std::nullopt);
                            continue;
                        }
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.decoded_u8_cache_misses;
                    }
                    std::optional<MaskedImageFill> fill;
                    if (item.fill_masked_rgb && (item.rgb_mask_path || item.rgb_mask)) {
                        lfs::core::Tensor mask;
                        const bool tiff_sidecar = item.rgb_mask_path && is_tiff_mask_path(*item.rgb_mask_path);
                        const bool any_tiff_sidecar =
                            tiff_sidecar || std::ranges::any_of(item.extra_mask_paths, is_tiff_mask_path);
                        const bool from_sidecar = !item.rgb_mask || item.rgb_mask_source.valid();
                        if (item.rgb_mask)
                            mask = *item.rgb_mask;
                        else {
                            if (nvcodec && !tiff_sidecar) {
                                try {
                                    const NvcodecSlotGuard slot;
                                    mask = nvcodec->load_image_gpu(*item.rgb_mask_path, 1, 0, rgb_stream, DecodeFormat::Mask);
                                } catch (...) {
                                    LOG_DEBUG("Mask GPU decode unavailable for image fill; using CPU grayscale");
                                }
                            }
                            if (!mask.is_valid()) {
                                LoadParams cpu_mask_params;
                                cpu_mask_params.cuda_stream = rgb_stream;
                                mask = load_mask_image_cpu_decoded(*item.rgb_mask_path, cpu_mask_params).squeeze(0);
                            }
                        }
                        if (!got_shared_mask && !item.extra_mask_paths.empty()) {
                            if (mask.device() != lfs::core::Device::GPU)
                                mask = mask.to(lfs::core::Device::GPU, rgb_stream);
                            if (mask.ndim() == 3 && mask.shape()[0] == 1)
                                mask = mask.squeeze(0);
                            else if (mask.ndim() == 3 && mask.shape()[2] == 1)
                                mask = mask.squeeze(2);
                            if (mask.dtype() == lfs::core::DataType::UInt8)
                                mask = lfs::core::cuda::normalize_mask_bytes(mask);
                            else if (mask.dtype() != lfs::core::DataType::Float32)
                                mask = mask.to(lfs::core::DataType::Float32);
                            mask = combine_extra_masks(std::move(mask), item.extra_mask_paths, item.mask_params, rgb_stream);
                        }
                        if (from_sidecar && any_tiff_sidecar && mask.dtype() == lfs::core::DataType::Float32)
                            mask = lfs::core::cuda::mask_values_to_byte_grid(mask);
                        fill.emplace(MaskedImageFill{.mask = std::move(mask), .invert = item.mask_params.invert, .threshold = item.mask_params.threshold, .keep_high_band = item.mask_keep_high_band, .resize_factor = item.params.resize_factor, .max_width = item.params.max_width});
                        item.params.masked_fill = &*fill;
                    }
                    item.rgb_mask.reset();
                    item.rgb_mask_source = {};
                    const auto decode_params = decode_params_for(item.params);
                    lfs::core::Tensor decoded;
                    bool used_gpu = false;

                    if (nvcodec && item.is_original_jpeg) {
                        try {
                            const int rf = item.undistort ? 1 : item.params.resize_factor;
                            const int mw = item.undistort ? 0 : item.params.max_width;
                            const bool may_downscale = rf > 1 || mw > 0;
                            std::optional<GpuDownscaleGuard> downscale_guard;
                            if (may_downscale)
                                downscale_guard.emplace(*this);
                            const NvcodecSlotGuard slot;
                            if (!item.raw_bytes.empty() || (item.undistort && item.jpeg_data)) {
                                decoded = nvcodec->load_image_from_memory_gpu(
                                    item.raw_bytes.empty() ? *item.jpeg_data : item.raw_bytes, rf, mw, rgb_stream,
                                    DecodeFormat::RGB, decode_params.output_uint8, item.params.masked_fill);
                            } else if (item.undistort) {
                                decoded = nvcodec->load_image_from_memory_gpu(
                                    read_file(item.path), 1, 0, rgb_stream,
                                    DecodeFormat::RGB, decode_params.output_uint8, item.params.masked_fill);
                            } else {
                                decoded = nvcodec->load_image_gpu(
                                    item.path, rf, mw, rgb_stream,
                                    DecodeFormat::RGB, decode_params.output_uint8, item.params.masked_fill);
                            }
                            if (may_downscale && rgb_stream)
                                log_cuda_error_if_failed(cudaStreamSynchronize(rgb_stream), "cudaStreamSynchronize(downscale)");
                            used_gpu = true;
                        } catch (...) { // LFS-CENSUS-OK(empty-catch): failed accelerated JPEG decode falls back to the generic decoder.
                        }
                        std::vector<uint8_t>().swap(item.raw_bytes);
                    }

                    if (!used_gpu) {
                        decoded = decode_file_on_cpu(item.path, decode_params);
                    }
                    item.params.masked_fill = nullptr;
                    fill.reset();

                    finish_image(decoded, item.params);

                    // The encoder gets its own copy, so that training gets the image before the slow encode.
                    std::optional<DerivedCacheStageGuard> cache_stage;
                    lfs::core::Tensor cache_input;
                    std::optional<CacheWriteGuard> cache_write;
                    if (nvcodec) {
                        if (needs_derived_cache_gpu_stage(decoded, item.params)) {
                            cache_stage.emplace(*this);
                            if (cache_stage->acquired())
                                cache_input = stage_derived_cache(decoded, item.cache_key, item.params);
                            if (!cache_input.is_valid())
                                cache_stage.reset();
                        } else {
                            (void)stage_derived_cache(decoded, item.cache_key, item.params);
                        }
                        if (cache_input.is_valid())
                            cache_write.emplace(*this, item, item.cache_key);
                    }
                    decoded.set_stream(rgb_stream);
                    if (rgb_stream && (!item.undistort || item.params.input_lut || item.params.sharpen.enabled())) {
                        log_cuda_error_if_failed(cudaStreamSynchronize(rgb_stream), "cudaStreamSynchronize(rgb)");
                    }
                    if (!nvcodec && !(item.undistort && derived_budget_ == 0)) {
                        capture_decoded_u8_tensor(item.cache_key, item.params, decoded, rgb_stream,
                                                  item.loader_generation);
                    }

                    try_complete_pair(item.sequence_id, item.loader_generation,
                                      std::move(decoded), std::nullopt);
                    if (cache_input.is_valid()) {
                        if (running_.load(std::memory_order_acquire))
                            encode_derived_cache(*nvcodec, cache_input, item.cache_key, item.params);
                        cache_input = {};
                        cache_stage.reset();
                        cache_write.reset();
                    }
                }
            } catch (...) {
                const auto message = describe_current_exception("non-standard image loader exception");
                if (item.mask_source_promise) {
                    try {
                        item.mask_source_promise->set_exception(std::current_exception());
                    } catch (...) { // LFS-CENSUS-OK(empty-catch): preserve the original failure if the promise is already satisfied.
                    }
                }
                if (item.alpha_as_mask) {
                    LOG_WARN("[PipelinedImageLoader] Alpha-as-mask failed {}: {} - loading as RGB",
                             lfs::core::path_to_utf8(item.path), message);
                    try {
                        auto decoded = decode_file_on_cpu(item.path, decode_params_for(item.params));
                        finish_image(decoded, item.params);
                        {
                            std::lock_guard<std::mutex> lock(pending_pairs_mutex_);
                            if (auto it = pending_pairs_.find(item.sequence_id);
                                it != pending_pairs_.end() &&
                                it->second.loader_generation == item.loader_generation) {
                                it->second.mask_failed = true;
                                it->second.mask_expected = false;
                            }
                        }
                        try_complete_pair(item.sequence_id, item.loader_generation,
                                          std::move(decoded), std::nullopt);
                    } catch (...) {
                        const auto fallback_message =
                            describe_current_exception("non-standard RGB fallback exception");
                        LOG_ERROR("[PipelinedImageLoader] RGB fallback also failed {}: {}",
                                  lfs::core::path_to_utf8(item.path),
                                  fallback_message);
                        publish_image_failure(item.sequence_id, item.loader_generation,
                                              item.path, fallback_message);
                    }
                } else if (item.is_mask || item.is_depth || item.is_normal) {
                    LOG_WARN("[PipelinedImageLoader] Cold process {} error {}: {} - continuing without it",
                             item.is_mask ? "mask" : (item.is_depth ? "depth" : "normal"),
                             lfs::core::path_to_utf8(item.path), message);
                    std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                    const auto kind = item.is_mask    ? SidecarKind::Mask
                                      : item.is_depth ? SidecarKind::Depth
                                                      : SidecarKind::Normal;
                    fail_sidecar_locked(item.sequence_id, item.loader_generation,
                                        kind, item.path, message, lock);
                } else {
                    LOG_ERROR("[PipelinedImageLoader] Cold process error {}: {}",
                              lfs::core::path_to_utf8(item.path), message);
                    publish_image_failure(item.sequence_id, item.loader_generation,
                                          item.path, message);
                }
            }
        }
    }

    bool PipelinedImageLoader::decodes_on_gpu(const lfs::core::GpuBackend backend) {
        return backend == lfs::core::GpuBackend::CUDA && lfs::core::gpu_backend_available(lfs::core::GpuBackend::CUDA);
    }

    bool PipelinedImageLoader::supports_sharpening(const lfs::core::GpuBackend backend) {
        return backend == lfs::core::GpuBackend::CUDA;
    }

    std::string_view PipelinedImageLoader::jpeg_decoder(const lfs::core::GpuBackend backend) {
        return decodes_on_gpu(backend) ? NvCodecImageLoader::jpeg_decoder() : "CPU";
    }

    bool PipelinedImageLoader::attach_cuda_decode_stage() {
        if (config_.backend != lfs::core::GpuBackend::CUDA)
            return false;
        if (!lfs::core::gpu_backend_available(lfs::core::GpuBackend::CUDA))
            return false;

        decode_queue_ = std::make_unique<lfs::core::TensorWorkQueue>(lfs::core::GpuBackend::CUDA);
        sidecar_queues_.reserve(config_.cold_process_threads);
        for (size_t i = 0; i < config_.cold_process_threads; ++i)
            sidecar_queues_.push_back(std::make_unique<lfs::core::TensorWorkQueue>(lfs::core::GpuBackend::CUDA));

        // Without nvImageCodec the hot path still serves the decoded uint8 cache.
        nvcodec_hot_path_ = config_.use_gpu_jpeg_decode && is_nvcodec_available();
        current_ring_capacity_ = std::clamp<size_t>(adaptive_target_ + 2, 3, config_.decode_frame_ring_capacity);
        decoded_frame_ring_ = std::make_shared<DecodedFrameRing>(config_.decode_frame_ring_capacity, &running_);
        decoded_frame_ring_->set_capacity(current_ring_capacity_);
        if (nvcodec_hot_path_)
            decode_hwc_workspace_.resize(config_.jpeg_batch_size);
        decode_staging_ = std::make_shared<PinnedUploadStaging>();
        cuda_immediate_ = &PipelinedImageLoader::load_image_cuda;
        return true;
    }

    void PipelinedImageLoader::start_cuda_decode_workers() {
        if (nvcodec_hot_path_)
            retain_nvcodec_loader_cache(config_.decoder_pool_size);
        gpu_decode_thread_ = std::thread([this] { gpu_batch_decode_thread_func(); });
        for (const auto& queue : sidecar_queues_)
            cold_process_threads_.emplace_back([this, stream = queue->native_handle()] { cold_process_thread_func(stream); });
    }

    void PipelinedImageLoader::release_cuda_decode_stage() {
        if (nvcodec_hot_path_)
            release_nvcodec_loader_cache(config_.decoder_pool_size);
    }

    ImageDecoderWarmup::ImageDecoderWarmup(const size_t decoder_pool_size)
        : decoder_pool_size_(decoder_pool_size) {
        if (!is_nvcodec_available())
            return;
        retain_nvcodec_loader_cache(decoder_pool_size_);
        retained_ = true;
        try {
            acquire_nvcodec_loader(decoder_pool_size_, true);
        } catch (const std::exception& error) {
            LOG_WARN("[PipelinedImageLoader] Image decoder warm-up failed: {}", error.what());
        }
    }

    ImageDecoderWarmup::~ImageDecoderWarmup() {
        if (retained_)
            release_nvcodec_loader_cache(decoder_pool_size_);
    }

} // namespace lfs::io
