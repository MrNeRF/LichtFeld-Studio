/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/pipelined_image_loader.hpp"
#include "core/assert.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/mask_normalization.hpp"
#include "core/cuda/undistort/undistort.hpp"
#include "core/error_reporter.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/stb_file.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "cuda/image_format_kernels.cuh"
#include "cuda/image_sharpen.hpp"
#include "cuda/masked_image_fill.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "io/nvcodec_image_loader.hpp"
#include "io/video/cube_lut.cuh"

#include <cuda_runtime.h>
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <semaphore>
#include <set>
#include <span>
#include <sstream>
#include <string_view>
#include <tuple>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <csignal>
#include <unistd.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace lfs::io {

    namespace {
        using core::stb_file::stb_load;

        // Run-local cache payload: processed float32 depth, with no normalization.
        constexpr std::array<uint8_t, 8> FLOAT_DEPTH_MAGIC{'L', 'F', 'D', 'E', 'P', 'T', 'H', 1};
        constexpr size_t FLOAT_DEPTH_HEADER_BYTES = 16;

        bool is_float_depth_cache(const std::vector<uint8_t>& bytes) {
            return bytes.size() >= FLOAT_DEPTH_HEADER_BYTES &&
                   std::memcmp(bytes.data(), FLOAT_DEPTH_MAGIC.data(), FLOAT_DEPTH_MAGIC.size()) == 0;
        }

        lfs::core::Tensor decode_float_depth_cache(const std::vector<uint8_t>& bytes, cudaStream_t stream) {
            std::array<uint32_t, 2> dimensions{};
            std::memcpy(dimensions.data(), bytes.data() + FLOAT_DEPTH_MAGIC.size(), sizeof(dimensions));
            const auto [height, width] = dimensions;
            const uint64_t pixels = uint64_t(height) * width;
            const size_t payload_bytes = bytes.size() - FLOAT_DEPTH_HEADER_BYTES;
            if (height == 0 || width == 0 || payload_bytes % sizeof(float) != 0 || pixels != payload_bytes / sizeof(float)) {
                throw std::runtime_error("Invalid float depth cache dimensions");
            }
            auto cpu = lfs::core::Tensor::empty(
                {size_t(height), size_t(width)}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
            std::memcpy(cpu.data_ptr(), bytes.data() + FLOAT_DEPTH_HEADER_BYTES, cpu.bytes());
            return cpu.to(lfs::core::Device::CUDA, stream);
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
            return cpu.to(lfs::core::Device::CUDA, stream);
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
        cuda::NormalPriorTransform normal_prior_transform(const Item& item) {
            cuda::NormalPriorTransform transform;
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

        // Reserve at least 25% of host RAM and 35% of swap so Linux never swaps out
        // cached blobs or triggers earlyoom (default 10% MemAvailable + 10% SwapFree).
        // When run spilling is active, keep the anonymous RAM LRU compact (12.5% of RAM)
        // so spilled blobs sit in OS file page cache (reclaimable with zero swap I/O).
        constexpr double HOST_FREE_RAM_EVICTION_RATIO = 0.25;
        constexpr double HOST_FREE_RAM_RELIEF_HYSTERESIS_RATIO = 0.05;
        constexpr double HOST_FREE_SWAP_EVICTION_RATIO = 0.35;
        constexpr double AUTO_CACHE_RAM_RATIO_WITH_SPILL = 0.125;
        constexpr double AUTO_CACHE_RAM_RATIO_NO_SPILL = 0.50;
        constexpr std::chrono::milliseconds HOST_MEMORY_CHECK_INTERVAL{500};
        constexpr std::chrono::milliseconds PUT_RAM_SAMPLE_INTERVAL{250};
        constexpr size_t MIN_INCREMENTAL_SPILL_BYTES = size_t{128} << 20;
        constexpr size_t MAX_ASYNC_RELIEF_BURST_BYTES = size_t{512} << 20;
        constexpr size_t SWAP_PRESSURE_RELIEF_BYTES = size_t{256} << 20;
        constexpr size_t MAX_SPILL_QUEUE_BYTES = size_t{512} << 20;
        constexpr size_t SPACE_CHECK_BYTES_INTERVAL = size_t{256} << 20;
        constexpr std::chrono::seconds SPACE_CHECK_TIME_INTERVAL{2};
        constexpr size_t MALLOC_TRIM_BYTES_INTERVAL = size_t{64} << 20;
        constexpr size_t MALLOC_TRIM_DRAIN_MIN_BYTES = size_t{16} << 20;
        constexpr double DECODED_CACHE_AVAIL_RAM_RATIO = 0.25;
        constexpr size_t MAX_PINNED_STAGING_SLOT_BYTES = size_t{64} << 20;
        constexpr size_t PINNED_STAGING_ALLOC_GRANULARITY = size_t{1} << 20;

        // Host RAM that the caches must leave free.
        size_t reserved_host_ram(const size_t total_ram) {
            return static_cast<size_t>(static_cast<double>(total_ram) * HOST_FREE_RAM_EVICTION_RATIO);
        }

        bool under_swap_pressure(const HostMemorySnapshot& snap) {
            return snap.total_swap > 0 &&
                   snap.free_swap <
                       static_cast<size_t>(static_cast<double>(snap.total_swap) * HOST_FREE_SWAP_EVICTION_RATIO);
        }

        void return_freed_heap_to_os() {
#ifdef __GLIBC__
            malloc_trim(0);
#endif
        }
    } // namespace

    struct PipelinedImageLoader::DecodedFrameRing
        : std::enable_shared_from_this<PipelinedImageLoader::DecodedFrameRing> {
        struct Slot {
            lfs::core::Tensor storage;
            bool in_use = false;
        };

        struct Lease {
            lfs::core::Tensor storage;
            std::weak_ptr<DecodedFrameRing> owner;
            size_t index = 0;

            ~Lease() {
                if (auto ring = owner.lock()) {
                    ring->release(index, storage);
                }
            }
        };

        explicit DecodedFrameRing(const size_t capacity, const std::atomic<bool>* running)
            : slots_(std::max<size_t>(1, capacity)),
              capacity_limit_(slots_.size()),
              running_(running) {}

        void release(const size_t index, const lfs::core::Tensor& storage) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (index < slots_.size() && slots_[index].in_use) {
                if (index < capacity_limit_)
                    slots_[index].storage = storage;
                else
                    slots_[index].storage = lfs::core::Tensor();
                slots_[index].in_use = false;
                if (live_count_ > 0)
                    --live_count_;
                cv_.notify_one();
            }
        }

        std::vector<std::shared_ptr<Lease>> acquire_batch(const size_t requested) {
            return acquire_batch_impl(requested, std::nullopt);
        }

        std::vector<std::shared_ptr<Lease>> try_acquire_batch_for(
            const size_t requested, const std::chrono::milliseconds timeout) {
            return acquire_batch_impl(requested, std::chrono::steady_clock::now() + timeout);
        }

        void wake_waiters() {
            {
                std::lock_guard<std::mutex> lock(mutex_);
            }
            cv_.notify_all();
        }

        std::vector<std::shared_ptr<Lease>> acquire_batch_impl(
            const size_t requested,
            const std::optional<std::chrono::steady_clock::time_point> deadline) {
            std::unique_lock<std::mutex> lock(mutex_);
            while (running_ && running_->load(std::memory_order_acquire)) {
                const size_t count = std::min(requested, capacity_limit_);
                const size_t free_slots = static_cast<size_t>(std::count_if(
                    slots_.begin(), slots_.begin() + capacity_limit_,
                    [](const Slot& slot) { return !slot.in_use; }));
                if (count > 0 && free_slots >= count && live_count_ + count <= capacity_limit_) {
                    // Allocate lease objects before mutating slot state or setting owner so
                    // an allocation failure cannot trigger ~Lease() -> release() while mutex_ is held.
                    std::vector<std::shared_ptr<Lease>> leases;
                    leases.reserve(count);
                    for (size_t i = 0; i < count; ++i) {
                        leases.push_back(std::make_shared<Lease>());
                    }
                    const auto self = shared_from_this();
                    size_t slot_cursor = 0;
                    for (size_t i = 0; i < count; ++i) {
                        while (slot_cursor < capacity_limit_ && slots_[slot_cursor].in_use) {
                            ++slot_cursor;
                        }
                        slots_[slot_cursor].in_use = true;
                        ++live_count_;
                        leases[i]->storage = slots_[slot_cursor].storage;
                        leases[i]->index = slot_cursor;
                        leases[i]->owner = self;
                        ++slot_cursor;
                    }
                    return leases;
                }
                if (deadline) {
                    if (cv_.wait_until(lock, *deadline) == std::cv_status::timeout) {
                        return {};
                    }
                } else {
                    cv_.wait(lock);
                }
            }
            return {};
        }

        void set_capacity(const size_t capacity) {
            std::lock_guard<std::mutex> lock(mutex_);
            capacity_limit_ = std::clamp<size_t>(capacity, 1, slots_.size());
            for (size_t i = capacity_limit_; i < slots_.size(); ++i) {
                if (!slots_[i].in_use)
                    slots_[i].storage = lfs::core::Tensor();
            }
            cv_.notify_all();
        }

        void cancel() {
            {
                std::lock_guard<std::mutex> lock(mutex_);
            }
            cv_.notify_all();
        }

        [[nodiscard]] bool cancelled() const noexcept {
            return !running_ || !running_->load(std::memory_order_acquire);
        }

        void reclaim_idle() {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto& slot : slots_) {
                if (!slot.in_use)
                    slot.storage = lfs::core::Tensor();
            }
        }

        size_t storage_bytes() const {
            std::lock_guard<std::mutex> lock(mutex_);
            size_t total = 0;
            for (const auto& slot : slots_)
                total += slot.storage.bytes();
            return total;
        }

    private:
        std::vector<Slot> slots_;
        mutable std::mutex mutex_;
        std::condition_variable cv_;
        size_t live_count_ = 0;
        size_t capacity_limit_ = 1;
        const std::atomic<bool>* running_ = nullptr;
    };

    namespace {

        constexpr int DEFAULT_DECODER_POOL_SIZE = 8;

    } // namespace

    namespace {

        // Cold workers scale with sidecar decode demand, but their nvimagecodec
        // decodes run GPU work on the default stream, which serializes with the
        // blocking training stream. Cap concurrency so GPU decode pressure stays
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
            const char* temp = std::getenv("TMPDIR");
            return temp && *temp ? std::filesystem::path(temp) : std::filesystem::path("/tmp");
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
                const auto name = lfs::core::path_to_utf8(entry.path().filename());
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
                opts.device_id = 0;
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

        [[nodiscard]] bool load_params_need_processing(const LoadParams& params) {
            return params.resize_factor > 1 || params.max_width > 0 || params.undistort != nullptr ||
                   params.input_lut != nullptr || params.sharpen.enabled();
        }

        // What to decode for a request with an input LUT: the image ahead of the LUT, at full precision.
        [[nodiscard]] LoadParams decode_params_for(LoadParams params) {
            if (params.input_lut) {
                params.input_lut.reset();
                params.output_uint8 = false;
                params.decode_16bit = true;
                params.decode_float = true;
            }
            return params;
        }

        [[nodiscard]] bool decodes_float(const std::filesystem::path& path, const LoadParams& params) {
            return params.decode_float && lfs::core::image_quantization_step(path) == 0.0f;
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

        std::uint64_t undistort_cache_hash(
            const LoadParams& load_params, const bool use_16bit_color,
            const std::uint64_t domain) {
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
            mix(4);
            mix(domain);
            mix(static_cast<std::uint64_t>(load_params.resize_factor));
            mix(static_cast<std::uint64_t>(load_params.max_width));
            mix(load_params.output_uint8 ? 8 : 16);
            mix(use_16bit_color ? 1 : 0);
            const auto& params = *load_params.undistort;
            const auto grid = lfs::core::compute_undistort_grid(
                params, load_params.resize_factor, load_params.max_width);
            mix(static_cast<std::uint64_t>(params.src_width));
            mix(static_cast<std::uint64_t>(params.src_height));
            mix(static_cast<std::uint64_t>(grid.width));
            mix(static_cast<std::uint64_t>(grid.height));
            mix(static_cast<std::uint64_t>(params.model_type));
            mix(static_cast<std::uint64_t>(params.num_distortion));
            mix_float(params.src_fx);
            mix_float(params.src_fy);
            mix_float(params.src_cx);
            mix_float(params.src_cy);
            mix_float(params.dst_fx * grid.scale_x);
            mix_float(params.dst_fy * grid.scale_y);
            mix_float(params.dst_cx * grid.scale_x);
            mix_float(params.dst_cy * grid.scale_y);
            for (int i = 0; i < params.num_distortion; ++i)
                mix_float(params.distortion[i]);
            if (is_view(params)) {
                for (const float value : params.view_rotation)
                    mix_float(value);
            }
            return hash;
        }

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

        // `keep_range` leaves values outside [0, 1] to the LUT that follows, whose input domain may be wider.
        void apply_requested_undistort(lfs::core::Tensor& tensor, const LoadParams& params, const bool keep_range) {
            if (!params.undistort)
                return;

            // The slot spans float staging to completion, so concurrent 8K loads never hold more
            // than one set of full-resolution warp buffers.
            const UndistortSlotGuard slot;
            const auto stream = static_cast<cudaStream_t>(params.cuda_stream);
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
                    tensor.shape(), lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
                cuda::launch_float32_chw_to_uint8_chw(
                    tensor.ptr<float>(),
                    uint8_tensor.ptr<uint8_t>(),
                    tensor.shape()[1],
                    tensor.shape()[2],
                    tensor.shape()[0],
                    stream);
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
            const auto stream = static_cast<cudaStream_t>(params.cuda_stream);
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
                    tensor.shape(), lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
                cuda::launch_float32_chw_to_uint8_chw(
                    tensor.ptr<float>(), uint8_tensor.ptr<uint8_t>(), height, width, 3, stream);
                tensor = std::move(uint8_tensor);
            } else if (!params.decode_float) {
                tensor = quantize_rgb_to_u16_grid(tensor, stream);
            }
        }

        // Runs after resize and undistortion so caches store the sharpened image.
        void apply_requested_sharpen(lfs::core::Tensor& tensor, const LoadParams& params) {
            if (params.sharpen.enabled())
                tensor = sharpen_image(tensor, params.sharpen, !params.decode_float,
                                       static_cast<cudaStream_t>(params.cuda_stream));
        }

        // Brings an image decoded with decode_params_for(params) to its final form.
        void finish_image(lfs::core::Tensor& tensor, const LoadParams& params) {
            apply_requested_undistort(tensor, decode_params_for(params), params.input_lut != nullptr);
            apply_requested_input_lut(tensor, params);
            apply_requested_sharpen(tensor, params);
        }

        // Radius only changes the usm result.
        std::string sharpen_cache_suffix(const lfs::core::SharpenParams& sharpen) {
            if (!sharpen.enabled())
                return {};
            auto suffix = std::format("_sharpen_{}_a{}_t{}", lfs::core::sharpen_kernel_name(sharpen.kernel),
                                      sharpen.amount, sharpen.threshold);
            if (sharpen.kernel == lfs::core::SharpenKernel::Usm)
                suffix += std::format("_r{}", sharpen.radius);
            return suffix;
        }

        std::string processing_cache_suffix(const LoadParams& params) {
            return (params.input_lut
                        ? std::format("_lut{:016x}_{}", params.input_lut->contentHash(),
                                      params.output_uint8 ? "u8" : "f")
                        : std::string{}) +
                   sharpen_cache_suffix(params.sharpen);
        }

        // Masks arrive here on their byte or 16-bit grid, already in [0, 1]. A cutoff yields UInt8 {0, 1}, as
        // Camera::read_mask_prior does; soft masks stay Float32.
        lfs::core::Tensor finish_mask(const lfs::core::Tensor& mask, const float threshold) {
            return threshold > 0.0f ? lfs::core::cuda::threshold_mask(mask, threshold) : mask.contiguous();
        }

        // Size of an 8-bit three-component JPEG, from its frame header. Anything else, including grayscale,
        // lossless and arithmetic coding, returns nullopt and takes the processing path.
        [[nodiscard]] std::optional<std::pair<int, int>> jpeg_dimensions(const std::span<const uint8_t> bytes) {
            const auto u16 = [&](const size_t at) { return (int{bytes[at]} << 8) | bytes[at + 1]; };
            if (bytes.size() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8)
                return std::nullopt;
            for (size_t at = 2; at + 4 <= bytes.size();) {
                if (bytes[at] != 0xFF)
                    return std::nullopt;
                const uint8_t marker = bytes[at + 1];
                if (marker == 0xFF) { // fill byte
                    ++at;
                    continue;
                }
                if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) { // markers without a payload
                    at += 2;
                    continue;
                }
                const int length = u16(at + 2);
                if (marker >= 0xC0 && marker <= 0xC2) { // baseline, extended, progressive
                    if (length < 8 || at + 10 > bytes.size())
                        return std::nullopt;
                    const int height = u16(at + 5);
                    const int width = u16(at + 7);
                    const int components = bytes[at + 9];
                    if (bytes[at + 4] != 8 || height == 0 || width == 0 || components != 3)
                        return std::nullopt;
                    return std::pair{width, height};
                }
                const bool other_frame = marker >= 0xC3 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
                if (other_frame || marker == 0xD8 || marker == 0xD9 || marker == 0xDA || length < 2)
                    return std::nullopt;
                at += 2 + static_cast<size_t>(length);
            }
            return std::nullopt;
        }

        // Whether the requested processing leaves this JPEG as decoded: only a size limit it already meets.
        [[nodiscard]] bool jpeg_needs_only_decode(const std::span<const uint8_t> bytes, const LoadParams& params) {
            if (params.resize_factor > 1 || params.undistort || params.input_lut || params.sharpen.enabled())
                return false;
            const auto size = jpeg_dimensions(bytes);
            return size && lfs::core::resized_image_dimensions(size->first, size->second, 1, params.max_width) == *size;
        }

        // Mask formats the cold workers decode on the CPU, by content: a JPEG may carry a .png name.
        [[nodiscard]] bool is_png_or_webp(const std::span<const uint8_t> bytes) {
            const auto matches = [&](const size_t at, const std::string_view magic) {
                return bytes.size() >= at + magic.size() && std::memcmp(bytes.data() + at, magic.data(), magic.size()) == 0;
            };
            return matches(0, "\x89PNG") || (matches(0, "RIFF") && matches(8, "WEBP"));
        }

        [[nodiscard]] bool is_png_or_webp_file(const std::filesystem::path& path) {
            std::ifstream file;
            if (!lfs::core::open_file_for_read(path, std::ios::binary, file))
                return false;
            std::array<uint8_t, 12> signature{};
            return file.read(reinterpret_cast<char*>(signature.data()),
                             static_cast<std::streamsize>(signature.size())) &&
                   is_png_or_webp(signature);
        }

        // Time this thread has spent blocked on a full output queue, which is not decode time.
        thread_local std::chrono::steady_clock::duration output_queue_wait{};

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
                return e.what();
            } catch (...) {
                return fallback;
            }
        }

        [[nodiscard]] lfs::core::Tensor decode_cached_rgb_tensor(
            const std::shared_ptr<NvCodecImageLoader>& nvcodec,
            const std::shared_ptr<std::vector<uint8_t>>& jpeg_data,
            const LoadParams& params,
            const bool apply_processing) {
            if (!apply_processing) {
                if (auto cached = decode_float_chw(*jpeg_data, static_cast<cudaStream_t>(params.cuda_stream)); cached.is_valid())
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

        std::tuple<uint8_t*, int, int> load_grayscale_stb(const std::filesystem::path& path) {
            int w, h, c;
            uint8_t* const data = stb_load(path, &w, &h, &c, 1);
            return {data, w, h};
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

    } // namespace

    bool PipelinedImageLoader::use_nvcodec() const {
        return config_.use_gpu_jpeg_decode && is_nvcodec_available();
    }

    PipelinedImageLoader::PipelinedImageLoader(PipelinedLoaderConfig config)
        : config_(std::move(config)),
          output_queue_(std::max<size_t>(1, config_.output_queue_size)) {

        cleanup_stale_run_spill_directories();
        config_.jpeg_batch_size = std::clamp<size_t>(config_.jpeg_batch_size, 1, 12);
        if (config_.decode_frame_ring_capacity == 0) {
            config_.decode_frame_ring_capacity = DECODE_FRAME_RING_CAPACITY;
        }
        config_.decode_frame_ring_capacity = std::clamp<size_t>(
            config_.decode_frame_ring_capacity, 3, DECODE_FRAME_RING_CAPACITY);
        {
            const auto base = run_spill_base();
            std::error_code ec;
            lfs::core::native_fs::create_directories(base, ec);
            if (!ec) {
                run_spill_folder_ = base /
                                    ("ppl_run_" + std::to_string(current_process_id()) + "_" +
                                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
                lfs::core::native_fs::create_directories(run_spill_folder_, ec);
            }
            if (ec) {
                LOG_WARN("[PipelinedImageLoader] Run spill folder creation failed: {}", ec.message());
                run_spill_folder_.clear();
            }
        }
        const auto startup_mem = get_host_memory_snapshot();
        total_physical_ram_bytes_ =
            startup_mem.total_ram ? startup_mem.total_ram : get_total_physical_memory();
        const size_t total = total_physical_ram_bytes_;
        const size_t available = startup_mem.available_ram;
        const size_t min_free = reserved_host_ram(total);
        const size_t headroom = available > min_free ? (available - min_free) : 0;
        if (config_.max_cache_bytes == 0) {
            const bool spill_enabled = !run_spill_folder_.empty();
            const double cap_ratio = spill_enabled ? AUTO_CACHE_RAM_RATIO_WITH_SPILL
                                                   : AUTO_CACHE_RAM_RATIO_NO_SPILL;
            const size_t ratio_cap = static_cast<size_t>(static_cast<double>(total) * cap_ratio);
            config_.max_cache_bytes = std::max<size_t>(
                size_t{256} << 20,
                std::min(ratio_cap, headroom));
            LOG_INFO("[PipelinedImageLoader] Auto RAM cache cap: {:.2f} GiB (available {:.2f} GiB, reserve {:.2f} GiB, spill={})",
                     static_cast<double>(config_.max_cache_bytes) / double(1ull << 30),
                     static_cast<double>(available) / double(1ull << 30),
                     static_cast<double>(min_free) / double(1ull << 30),
                     spill_enabled ? "on" : "off");
        }
        decoded_u8_shares_ram_budget_ = (config_.max_decoded_cache_bytes == 0);
        if (!config_.enable_decoded_u8_cache) {
            max_decoded_u8_cache_bytes_ = 0;
        } else {
            const size_t avail_quarter = static_cast<size_t>(
                static_cast<double>(available) * DECODED_CACHE_AVAIL_RAM_RATIO);
            const size_t host_safety_cap =
                total > 0 ? std::min(avail_quarter, headroom / 2) : config_.max_decoded_cache_bytes;
            const size_t requested_cap = decoded_u8_shares_ram_budget_
                                             ? config_.max_cache_bytes
                                             : config_.max_decoded_cache_bytes;
            max_decoded_u8_cache_bytes_ = std::min(requested_cap, host_safety_cap);
            LOG_DEBUG("[PipelinedImageLoader] Decoded uint8 CHW host cache cap: {:.2f} GiB "
                      "(shared={}, available {:.2f} GiB, reserve {:.2f} GiB)",
                      static_cast<double>(max_decoded_u8_cache_bytes_) / double(1ull << 30),
                      decoded_u8_shares_ram_budget_ ? "yes" : "no",
                      static_cast<double>(available) / double(1ull << 30),
                      static_cast<double>(min_free) / double(1ull << 30));
        }
        // Bound derived undistort caching strictly by RAM cache capacity (excluding disk spill)
        // so oversized working sets keep compact source JPEGs in RAM instead of spilling.
        derived_budget_ = config_.max_cache_bytes - config_.max_cache_bytes / 4;
        if (config_.derived_working_set_bytes > derived_budget_)
            derived_budget_ = 0;

        {
            std::lock_guard<std::mutex> lock(adaptive_mutex_);
            // Keep two ring slots free for the frame in training and the queued handoff.
            const size_t ring_target_cap =
                config_.decode_frame_ring_capacity > 2 ? config_.decode_frame_ring_capacity - 2 : size_t{1};
            adaptive_max_target_ = std::min<size_t>(12, ring_target_cap);
            adaptive_target_ = std::clamp<size_t>(
                config_.prefetch_count, 1, adaptive_max_target_);
        }

        ledger_.reserve(std::max(config_.prefetch_count, config_.output_queue_size) * 2);

        const bool nvcodec_available = use_nvcodec();

        running_ = true;
        spill_writer_thread_ = std::thread([this] { spill_writer_thread_func(); });
        decoded_frame_ring_ = std::make_shared<DecodedFrameRing>(
            config_.decode_frame_ring_capacity, &running_);
        current_ring_capacity_ = std::clamp<size_t>(
            adaptive_target_ + 2, 3, config_.decode_frame_ring_capacity);
        decoded_frame_ring_->set_capacity(current_ring_capacity_);
        if (nvcodec_available) {
            decode_hwc_workspace_.resize(config_.jpeg_batch_size);
        }

        for (size_t i = 0; i < config_.io_threads; ++i) {
            io_threads_.emplace_back([this] { prefetch_thread_func(); });
        }

        if (nvcodec_available) {
            // On failure fall back to the default stream rather than a bad handle.
            if (const cudaError_t err = cudaStreamCreateWithFlags(&decode_stream_, cudaStreamNonBlocking); err != cudaSuccess) {
                LOG_WARN("[PipelinedImageLoader] cudaStreamCreateWithFlags failed ({}), GPU decode falls back to default stream", cudaGetErrorString(err));
                decode_stream_ = nullptr;
            }
            gpu_decode_thread_ = std::thread([this] { gpu_batch_decode_thread_func(); });
        }

        if (config_.cold_process_threads > 0) {
            // Every stream exists before the first worker starts.
            cold_streams_.assign(config_.cold_process_threads, nullptr);
            for (auto& stream : cold_streams_) {
                if (const cudaError_t err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
                    err != cudaSuccess) {
                    LOG_WARN("[PipelinedImageLoader] cold worker stream creation failed ({}), worker falls back to default stream",
                             cudaGetErrorString(err));
                    stream = nullptr;
                }
            }
            for (const cudaStream_t stream : cold_streams_) {
                cold_process_threads_.emplace_back([this, stream] { cold_process_thread_func(stream); });
            }
        }

        if (nvcodec_available) {
            retain_nvcodec_loader_cache(config_.decoder_pool_size);
            nvcodec_retained_ = true;
        }
    }

    PipelinedImageLoader::~PipelinedImageLoader() {
        shutdown();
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

    void PipelinedImageLoader::shutdown() {
        if (!running_.exchange(false))
            return;

        if (decoded_frame_ring_)
            decoded_frame_ring_->cancel();

        prefetch_queue_.signal_shutdown();
        hot_queue_.signal_shutdown();
        hot_sidecar_queue_.signal_shutdown();
        cold_queue_.signal_shutdown();
        output_queue_.signal_shutdown();
        {
            const std::lock_guard lock(derived_cache_stage_mutex_);
        }
        derived_cache_stage_cv_.notify_all();

        for (auto& t : io_threads_) {
            if (t.joinable())
                t.join();
        }
        if (gpu_decode_thread_.joinable()) {
            gpu_decode_thread_.join();
        }
        for (auto& t : cold_process_threads_) {
            if (t.joinable())
                t.join();
        }
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
            spill_writer_stop_ = true;
            spill_write_queue_.clear();
            inflight_spills_.clear();
            spill_queued_bytes_ = 0;
        }
        spill_writer_cv_.notify_all();
        if (spill_writer_thread_.joinable()) {
            spill_writer_thread_.join();
        }

        // Queue and pairing entries may own tensors homed on decode_stream_ or a
        // cold worker's stream. Retire them while those streams are still valid;
        // member destruction is too late because shutdown destroys the streams first.
        clear();

        log_cuda_error_if_failed(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        for (auto& slot : decode_pinned_staging_) {
            release_pinned_staging_slot(slot);
        }
        if (decode_stream_) {
            lfs::core::CudaMemoryPool::instance().release_stream(decode_stream_);
            log_cuda_error_if_failed(cudaStreamDestroy(decode_stream_), "cudaStreamDestroy(decode)");
            decode_stream_ = nullptr;
        }
        for (const cudaStream_t stream : cold_streams_) {
            if (!stream)
                continue;
            lfs::core::CudaMemoryPool::instance().release_stream(stream);
            log_cuda_error_if_failed(cudaStreamDestroy(stream), "cudaStreamDestroy(cold)");
        }
        cold_streams_.clear();
        if (nvcodec_retained_) {
            release_nvcodec_loader_cache(config_.decoder_pool_size);
            nvcodec_retained_ = false;
        }
        cleanup_run_spill_directory();
    }

    namespace {
        std::optional<std::string> mask_file_version_token(const std::filesystem::path& path) {
            if (path.empty() || !is_regular_file_no_throw(path))
                return std::nullopt;
            std::string token = lfs::core::path_to_utf8(path.lexically_normal());
            std::error_code ec;
            const auto sz = lfs::core::native_fs::file_size(path, ec);
            if (!ec)
                token += "#" + std::to_string(sz);
            ec.clear();
            const auto mtime = lfs::core::native_fs::last_write_time(path, ec);
            if (!ec)
                token += "@" + std::to_string(mtime.time_since_epoch().count());
            return token;
        }

        bool is_tiff_mask_path(const std::filesystem::path& path) {
            auto ext = lfs::core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) {
                return static_cast<char>(std::tolower(ch));
            });
            return ext == ".tif" || ext == ".tiff";
        }
    } // namespace

    lfs::core::Tensor PipelinedImageLoader::load_extra_mask_gpu(
        const std::filesystem::path& path, const cudaStream_t stream) {
        const auto version_token = mask_file_version_token(path);
        if (!version_token) {
            throw std::runtime_error(std::format(
                "Camera mask file does not exist or is not a regular file: '{}'",
                lfs::core::path_to_utf8(path)));
        }
        const auto gen = loader_generation_.load(std::memory_order_acquire);
        const std::string& key = *version_token;
        lfs::core::Tensor cached_cpu;
        {
            const std::lock_guard lock(extra_mask_cache_mutex_);
            if (const auto it = extra_mask_cpu_cache_.find(key); it != extra_mask_cpu_cache_.end())
                cached_cpu = it->second;
        }
        if (cached_cpu.is_valid()) {
            auto gpu = cached_cpu.to(lfs::core::Device::CUDA, stream);
            if (gpu.dtype() == lfs::core::DataType::UInt8)
                gpu = lfs::core::cuda::normalize_mask_bytes(gpu);
            return gpu;
        }

        LoadParams lp;
        lp.resize_factor = 1;
        lp.max_width = 0;
        lp.cuda_stream = stream;
        auto gpu = load_mask_image_cpu_decoded(path, lp).squeeze(0);
        if (!gpu.is_valid() || gpu.ndim() != 2)
            throw std::runtime_error("Extra camera mask produced an invalid tensor");
        if (gpu.dtype() == lfs::core::DataType::UInt8)
            gpu = lfs::core::cuda::normalize_mask_bytes(gpu);
        else if (gpu.dtype() != lfs::core::DataType::Float32)
            gpu = gpu.to(lfs::core::DataType::Float32);

        auto ext = lfs::core::path_to_utf8(path.extension());
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) {
            return static_cast<char>(std::tolower(ch));
        });
        const bool is_tiff = (ext == ".tif" || ext == ".tiff");
        // Keep the total extra-mask host cache strictly bounded (64 MiB total, UInt8 for 8-bit formats).
        constexpr size_t kMaxTotalExtraMaskCacheBytes = 64ULL * 1024 * 1024;
        const size_t entry_bytes = is_tiff ? gpu.bytes() : gpu.numel();
        if (entry_bytes <= kMaxTotalExtraMaskCacheBytes) {
            lfs::core::Tensor cpu_copy = is_tiff
                                             ? gpu.cpu().contiguous()
                                             : lfs::core::cuda::mask_values_to_byte_grid(gpu).cpu().contiguous();
            const std::lock_guard lock(extra_mask_cache_mutex_);
            if (loader_generation_.load(std::memory_order_acquire) == gen &&
                !extra_mask_cpu_cache_.contains(key) &&
                extra_mask_cache_bytes_ + cpu_copy.bytes() <= kMaxTotalExtraMaskCacheBytes) {
                extra_mask_cache_bytes_ += cpu_copy.bytes();
                extra_mask_cpu_cache_.emplace(std::move(key), std::move(cpu_copy));
            }
        }
        return gpu;
    }

    void PipelinedImageLoader::prefetch(const std::vector<ImageRequest>& requests) {
        for (const auto& request : requests) {
            if ((request.mask_path || request.rgb_mask || !request.extra_mask_paths.empty()) &&
                request.mask_params.sampling == lfs::core::MaskSampling::ThreeClass &&
                request.mask_params.invert) {
                throw std::invalid_argument(
                    "PipelinedImageLoader rejects ThreeClass inversion for sidecar and in-memory masks");
            }
            if (request.extract_alpha_as_mask &&
                request.alpha_mask_params.sampling == lfs::core::MaskSampling::ThreeClass &&
                request.alpha_mask_params.invert) {
                throw std::invalid_argument(
                    "PipelinedImageLoader rejects ThreeClass inversion for alpha masks");
            }
        }
        for (const auto& req : requests) {
            if (!running_.load(std::memory_order_acquire)) {
                return;
            }
            std::uint64_t accepted_generation = 0;
            {
                std::lock_guard<std::mutex> lock(pending_pairs_mutex_);
                if (!running_.load(std::memory_order_acquire)) {
                    return;
                }
                auto [it, inserted] = pending_pairs_.try_emplace(req.sequence_id);
                if (!inserted) {
                    continue;
                }
                it->second.primary_path = req.path;
                accepted_generation = loader_generation_.load(std::memory_order_relaxed);
                it->second.loader_generation = accepted_generation;
                it->second.mask_expected = req.mask_path.has_value() || req.extract_alpha_as_mask;
                it->second.depth_expected = req.depth_path.has_value();
                it->second.normal_expected = req.normal_path.has_value();
                it->second.prior_target_width = req.aux_target_width;
                it->second.prior_target_height = req.aux_target_height;
                it->second.depth_own_size = req.depth_own_size && !req.undistort;
                it->second.normal_own_size = req.normal_own_size && !req.undistort;
                accepted_sequences_.fetch_add(1, std::memory_order_relaxed);
                in_flight_.fetch_add(1, std::memory_order_acq_rel);
            }
            ImageRequest accepted_request = req;
            accepted_request.loader_generation = accepted_generation;
            (void)prefetch_queue_.push(std::move(accepted_request));
        }
    }

    void PipelinedImageLoader::prefetch(size_t sequence_id, const std::filesystem::path& path, const LoadParams& params) {
        if (!running_.load(std::memory_order_acquire)) {
            return;
        }
        ImageRequest request;
        request.sequence_id = sequence_id;
        request.loader_generation = loader_generation_.load(std::memory_order_relaxed);
        request.path = path;
        request.params = params;
        request.undistort = params.undistort;
        {
            std::lock_guard<std::mutex> lock(pending_pairs_mutex_);
            if (!running_.load(std::memory_order_acquire)) {
                return;
            }
            const auto [it, inserted] = pending_pairs_.try_emplace(sequence_id);
            if (!inserted) {
                return;
            }
            it->second.primary_path = path;
            it->second.loader_generation = request.loader_generation;
            accepted_sequences_.fetch_add(1, std::memory_order_relaxed);
            in_flight_.fetch_add(1, std::memory_order_acq_rel);
        }
        (void)prefetch_queue_.push(std::move(request));
    }

    void PipelinedImageLoader::canonicalize(const std::vector<ImageRequest>& requests) {
        constexpr size_t CHUNK_SIZE = 32;
        for (size_t offset = 0; offset < requests.size(); offset += CHUNK_SIZE) {
            const size_t count = std::min(CHUNK_SIZE, requests.size() - offset);
            std::vector<ImageRequest> chunk;
            chunk.reserve(count);
            chunk.insert(chunk.end(), requests.begin() + static_cast<std::ptrdiff_t>(offset),
                         requests.begin() + static_cast<std::ptrdiff_t>(offset + count));
            prefetch(chunk);

            for (size_t i = 0; i < count; ++i) {
                auto completion = get_completion();
                if (!completion) {
                    throw std::runtime_error(legacy_message_from(completion.error()));
                }
                if (!completion->outcome) {
                    throw std::runtime_error(legacy_message_from(completion->outcome.error()));
                }
                // Destroying the completion here releases decoded GPU payloads;
                // only the final encoded run-cache/spill representation remains.
            }
        }
    }

    ReadyImage PipelinedImageLoader::get() {
        auto completion = get_completion();
        if (!completion) {
            throw std::runtime_error(legacy_message_from(completion.error()));
        }
        if (!completion->outcome) {
            throw std::runtime_error(legacy_message_from(completion->outcome.error()));
        }
        return std::move(*completion->outcome);
    }

    std::optional<ReadyImage> PipelinedImageLoader::try_get() {
        auto completion = try_get_completion();
        if (!completion) {
            return std::nullopt;
        }
        if (!completion->outcome) {
            throw std::runtime_error(legacy_message_from(completion->outcome.error()));
        }
        return std::move(*completion->outcome);
    }

    std::optional<ReadyImage> PipelinedImageLoader::try_get_for(std::chrono::milliseconds timeout) {
        auto completion = try_get_completion_for(timeout);
        if (!completion) {
            return std::nullopt;
        }
        if (!completion->outcome) {
            throw std::runtime_error(legacy_message_from(completion->outcome.error()));
        }
        return std::move(*completion->outcome);
    }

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

    void PipelinedImageLoader::mark_cache_writes_delivered(
        const std::uint64_t sequence_id, const std::uint64_t loader_generation) {
        const std::lock_guard lock(cache_writes_mutex_);
        for (auto& write : cache_writes_) {
            if (write.sequence_id == sequence_id && write.loader_generation == loader_generation)
                write.delivered = true;
        }
    }

    void PipelinedImageLoader::wait_for_delivered_cache_writes(const std::string* const cache_key) const {
        std::unique_lock lock(cache_writes_mutex_);
        cache_writes_cv_.wait(lock, [&] {
            return std::ranges::none_of(cache_writes_, [&](const PendingCacheWrite& write) {
                return write.delivered && (!cache_key || write.key == *cache_key);
            });
        });
    }

    std::optional<LoaderCompletion> PipelinedImageLoader::take_completion(
        const std::uint64_t sequence_id) {
        std::lock_guard<std::mutex> lock(ledger_mutex_);
        const auto it = ledger_.find(sequence_id);
        if (it == ledger_.end()) {
            return std::nullopt;
        }
        LoaderCompletion completion = std::move(it->second);
        ledger_.erase(it);
        if (completion.outcome) {
            release_output_ready_bytes(*completion.outcome);
        }
        subtract_clamped(in_flight_, 1);
        mark_cache_writes_delivered(sequence_id, loader_generation_.load(std::memory_order_acquire));
        return completion;
    }

    lfs::Result<LoaderCompletion> PipelinedImageLoader::get_completion() {
        try {
            for (;;) {
                const auto sequence_id = output_queue_.pop();
                if (auto completion = take_completion(sequence_id)) {
                    return std::move(*completion);
                }
                // clear() wakes workers blocked on a full output queue; their
                // old-generation tokens land after the ledger was emptied. Skip them.
                if (loader_generation_.load(std::memory_order_acquire) > 0) {
                    continue;
                }
                break;
            }
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::IO,
                .detail = "PipelinedImageLoader completion token had no ledger entry",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        } catch (const std::runtime_error&) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Cancelled,
                .domain = lfs::ErrorDomain::IO,
                .severity = lfs::Severity::Warning,
                .detail = "PipelinedImageLoader shut down while waiting for a completion",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
    }

    std::optional<LoaderCompletion> PipelinedImageLoader::try_get_completion() {
        while (const auto sequence_id = output_queue_.try_pop()) {
            if (auto completion = take_completion(*sequence_id)) {
                return completion;
            }
        }
        return std::nullopt;
    }

    std::optional<LoaderCompletion> PipelinedImageLoader::try_get_completion_for(
        const std::chrono::milliseconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (const auto sequence_id = output_queue_.try_pop_for(
                   std::max(std::chrono::milliseconds(0),
                            std::chrono::duration_cast<std::chrono::milliseconds>(
                                deadline - std::chrono::steady_clock::now())))) {
            if (auto completion = take_completion(*sequence_id)) {
                return completion;
            }
        }
        return std::nullopt;
    }

    void PipelinedImageLoader::release_ready_image(ReadyImage& image) {
        if (image.depth_ready_event) {
            log_cuda_error_if_failed(cudaEventDestroy(image.depth_ready_event), "cudaEventDestroy");
            image.depth_ready_event = nullptr;
        }
        if (image.normal_ready_event) {
            log_cuda_error_if_failed(cudaEventDestroy(image.normal_ready_event), "cudaEventDestroy");
            image.normal_ready_event = nullptr;
        }
        image.tensor = lfs::core::Tensor();
        image.mask.reset();
        image.depth.reset();
        image.normal.reset();
        image.decoded_frame_leases.clear();
    }

    size_t PipelinedImageLoader::ready_count() const {
        return output_queue_.size();
    }

    size_t PipelinedImageLoader::in_flight_count() const {
        return in_flight_.load();
    }

    size_t PipelinedImageLoader::adaptive_prefetch_target() const {
        std::lock_guard<std::mutex> lock(adaptive_mutex_);
        return adaptive_target_;
    }

    void PipelinedImageLoader::record_decode_latency(const double decode_ms) {
        if (decode_ms <= 0.0)
            return;
        constexpr double alpha = 0.2;
        std::lock_guard<std::mutex> lock(adaptive_mutex_);
        decode_latency_ema_ms_ = decode_latency_ema_ms_ <= 0.0
                                     ? decode_ms
                                     : (1.0 - alpha) * decode_latency_ema_ms_ + alpha * decode_ms;
    }

    void PipelinedImageLoader::observe_training_iteration(const double train_ms,
                                                          const double dl_wait_ms,
                                                          const std::size_t iter,
                                                          const std::size_t outstanding) {
        if (train_ms <= 0.0)
            return;
        constexpr double alpha = 0.2;
        std::lock_guard<std::mutex> lock(adaptive_mutex_);
        const size_t active_outstanding =
            std::max(in_flight_.load(std::memory_order_relaxed), outstanding);
        const auto apply_safe_ring_capacity = [&](const size_t target) {
            if (!decoded_frame_ring_)
                return;
            const size_t safe_cap = std::clamp<size_t>(
                std::max(target, active_outstanding) + 2,
                3,
                config_.decode_frame_ring_capacity);
            if (safe_cap != current_ring_capacity_) {
                current_ring_capacity_ = safe_cap;
                decoded_frame_ring_->set_capacity(current_ring_capacity_);
            }
        };
        train_latency_ema_ms_ = train_latency_ema_ms_ <= 0.0
                                    ? train_ms
                                    : (1.0 - alpha) * train_latency_ema_ms_ + alpha * train_ms;
        adaptive_wait_sum_ms_ += std::max(0.0, dl_wait_ms);
        ++adaptive_wait_samples_;
        adaptive_occupancy_ = active_outstanding;
        if (iter % 64 != 0) {
            if (current_ring_capacity_ > adaptive_target_ + 2) {
                apply_safe_ring_capacity(adaptive_target_);
            }
            return;
        }

        const double window_dl_wait_ms = adaptive_wait_samples_ > 0
                                             ? adaptive_wait_sum_ms_ /
                                                   static_cast<double>(adaptive_wait_samples_)
                                             : 0.0;
        adaptive_wait_sum_ms_ = 0.0;
        adaptive_wait_samples_ = 0;

        const auto recommended = std::clamp<size_t>(
            static_cast<size_t>(std::ceil(decode_latency_ema_ms_ /
                                          std::max(0.01, train_latency_ema_ms_))) +
                2,
            1,
            adaptive_max_target_);
        size_t next = adaptive_target_;
        if (window_dl_wait_ms > 0.05) {
            next = std::min(adaptive_max_target_, std::max(next + 1, recommended));
            adaptive_low_recommendation_windows_ = 0;
            adaptive_growth_cooldown_windows_ = 4;
        } else {
            if (adaptive_growth_cooldown_windows_ > 0) {
                --adaptive_growth_cooldown_windows_;
                adaptive_low_recommendation_windows_ = 0;
            } else if (recommended < adaptive_target_) {
                ++adaptive_low_recommendation_windows_;
                if (adaptive_low_recommendation_windows_ >= 4) {
                    next = std::min(adaptive_max_target_, std::max<size_t>(2, recommended + 1));
                    adaptive_low_recommendation_windows_ = 0;
                }
            } else {
                adaptive_low_recommendation_windows_ = 0;
            }
        }
        if (next != adaptive_target_) {
            adaptive_target_ = next;
            apply_safe_ring_capacity(adaptive_target_);
            LOG_DEBUG("[PipelinedImageLoader] adaptive prefetch target={} occupancy={} decode_ema={:.3f}ms train_ema={:.3f}ms",
                      adaptive_target_,
                      adaptive_occupancy_,
                      decode_latency_ema_ms_,
                      train_latency_ema_ms_);
        } else if (current_ring_capacity_ > adaptive_target_ + 2) {
            apply_safe_ring_capacity(adaptive_target_);
        }
    }

    void PipelinedImageLoader::clear() {
        loader_generation_.fetch_add(1, std::memory_order_acq_rel);
        prefetch_queue_.clear();
        hot_queue_.clear();
        hot_sidecar_queue_.clear();
        cold_queue_.clear();
        reconcile_ledger_on_shutdown();
        reset_pipeline_gpu_bytes();
        in_flight_ = 0;
        {
            const std::lock_guard lock(extra_mask_cache_mutex_);
            extra_mask_cpu_cache_.clear();
            extra_mask_cache_bytes_ = 0;
        }
        trim_decoded_u8_cache_to_bytes(0, false);
    }

    void PipelinedImageLoader::reclaim_idle_decoded_frames() {
        if (decoded_frame_ring_)
            decoded_frame_ring_->reclaim_idle();
    }

    void PipelinedImageLoader::publish_loader_vram_gauges() const {
        const auto ring = decoded_frame_ring_;
        auto& profiler = lfs::diagnostics::VramProfiler::instance();
        if (!ring) {
            return;
        }
        profiler.setGauge("vram.audit.io.decoded_frame_ring.bytes",
                          static_cast<double>(ring->storage_bytes()));
    }

    PipelinedImageLoader::CacheStats PipelinedImageLoader::get_stats() const {
        wait_for_delivered_cache_writes();
        CacheStats s;
        {
            // Snapshot each independently protected domain without nesting locks.
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            s = stats_;
        }
        {
            std::lock_guard<std::mutex> cache_lock(jpeg_cache_mutex_);
            s.jpeg_cache_entries = jpeg_cache_.size();
            s.jpeg_cache_bytes = jpeg_cache_bytes_.load();
            s.spill_cache_entries = spill_cache_.size();
            s.spill_cache_bytes = spill_cache_bytes_;
        }
        {
            std::lock_guard<std::mutex> decoded_lock(decoded_u8_cache_mutex_);
            s.decoded_u8_cache_entries = decoded_u8_cache_.size();
            s.decoded_u8_cache_bytes = decoded_u8_cache_bytes_.load(std::memory_order_relaxed);
        }
        s.decoded_u8_cache_cap_bytes = max_decoded_u8_cache_bytes_;
        {
            std::lock_guard<std::mutex> pairs_lock(pending_pairs_mutex_);
            s.pending_pairs_count = pending_pairs_.size();
        }
        {
            std::lock_guard<std::mutex> tally_lock(sidecar_tally_mutex_);
            s.aggregate_sidecar_tally = sidecar_tally_;
        }
        s.accepted_sequences = accepted_sequences_.load(std::memory_order_relaxed);
        s.succeeded_sequences = succeeded_sequences_.load(std::memory_order_relaxed);
        s.failed_sequences = failed_sequences_.load(std::memory_order_relaxed);
        s.cancelled_sequences = cancelled_sequences_.load(std::memory_order_relaxed);
        s.prefetch_queue_size = prefetch_queue_.size();
        s.hot_queue_size = hot_queue_.size() + hot_sidecar_queue_.size();
        s.cold_queue_size = cold_queue_.size();
        s.output_queue_size = output_queue_.size();
        const auto gpu_stats = get_gpu_memory_stats();
        s.output_image_bytes = gpu_stats.output_image_bytes;
        s.output_mask_bytes = gpu_stats.output_mask_bytes;
        s.output_depth_bytes = gpu_stats.output_depth_bytes;
        s.output_normal_bytes = gpu_stats.output_normal_bytes;
        s.pending_image_bytes = gpu_stats.pending_image_bytes;
        s.pending_mask_bytes = gpu_stats.pending_mask_bytes;
        s.pending_depth_bytes = gpu_stats.pending_depth_bytes;
        s.pending_normal_bytes = gpu_stats.pending_normal_bytes;
        publish_loader_vram_gauges();
        return s;
    }

    std::filesystem::path PipelinedImageLoader::run_spill_directory() const {
        return run_spill_folder_;
    }

    PipelinedImageLoader::GpuMemoryStats PipelinedImageLoader::get_gpu_memory_stats() const {
        return {
            .output_image_bytes = output_image_bytes_.load(std::memory_order_acquire),
            .output_mask_bytes = output_mask_bytes_.load(std::memory_order_acquire),
            .output_depth_bytes = output_depth_bytes_.load(std::memory_order_acquire),
            .output_normal_bytes = output_normal_bytes_.load(std::memory_order_acquire),
            .pending_image_bytes = pending_image_bytes_.load(std::memory_order_acquire),
            .pending_mask_bytes = pending_mask_bytes_.load(std::memory_order_acquire),
            .pending_depth_bytes = pending_depth_bytes_.load(std::memory_order_acquire),
            .pending_normal_bytes = pending_normal_bytes_.load(std::memory_order_acquire),
        };
    }

    lfs::core::Tensor PipelinedImageLoader::load_image_immediate(
        const std::filesystem::path& path, const LoadParams& params) {
        const auto cache_key = make_cache_key(path, params);
        const bool is_original_jpeg = is_jpeg_file_signature(path);
        const bool needs_requested_processing = load_params_need_processing(params);
        if (params.input_lut)
            warn_about_8bit_input_lut(path, warned_8bit_input_lut_);
        auto decode_cached_hit = [&](const std::shared_ptr<std::vector<uint8_t>>& jpeg_data) -> lfs::core::Tensor {
            if (!use_nvcodec())
                return {};

            try {
                auto nvcodec = acquire_nvcodec_loader(config_.decoder_pool_size);
                auto tensor = decode_cached_rgb_tensor(nvcodec, jpeg_data, params, false);
                if (tensor.is_valid() && tensor.numel() > 0)
                    return tensor;
            } catch (...) {}
            return {};
        };

        if (is_decoded_u8_cache_eligible(params)) {
            if (auto decoded_frame = load_cached_decoded_u8(cache_key, params)) {
                {
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.decoded_u8_cache_hits;
                }
                const cudaStream_t stream = params.cuda_stream
                                                ? static_cast<cudaStream_t>(params.cuda_stream)
                                                : lfs::core::getCurrentCUDAStream();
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
            if (use_nvcodec()) {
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
            auto gpu_uint8 = cpu_tensor.to(lfs::core::Device::CUDA);
            gpu_uint8.set_name("io.image.gpu_staging");
            const cudaStream_t stream = gpu_uint8.stream();
            if (used_stbi)
                stbi_image_free(img_data);
            else
                lfs::core::free_image(img_data);

            if (params.output_uint8) {
                decoded = lfs::core::Tensor::empty(
                    lfs::core::TensorShape({C, H, W}),
                    lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
                decoded.set_name("io.image.gpu_uint8");
                cuda::launch_uint8_hwc_to_uint8_chw(
                    reinterpret_cast<const uint8_t*>(gpu_uint8.data_ptr()),
                    reinterpret_cast<uint8_t*>(decoded.data_ptr()),
                    H, W, C, stream);
            } else {
                decoded = lfs::core::Tensor::empty(
                    lfs::core::TensorShape({C, H, W}),
                    lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                decoded.set_name("io.image.gpu_float");
                cuda::launch_uint8_hwc_to_float32_chw(
                    reinterpret_cast<const uint8_t*>(gpu_uint8.data_ptr()),
                    reinterpret_cast<float*>(decoded.data_ptr()),
                    H, W, C, stream);
            }
            assert(decoded.stream() == stream);

            if (use_nvcodec() && !params.skip_blob_cache) {
                try {
                    auto nvcodec = acquire_nvcodec_loader(config_.decoder_pool_size);
                    auto jpeg_bytes = nvcodec->encode_to_jpeg(decoded, config_.cache_jpeg_quality, stream);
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

    void PipelinedImageLoader::decode_ahead(const std::filesystem::path& path, const LoadParams& params) {
        const auto kind = host_decode_kind(path, params);
        std::lock_guard lock(decode_ahead_mutex_);
        decode_ahead_.reset();
        if (!kind)
            return;
        decode_ahead_.emplace(DecodeAhead{
            .path = path,
            .kind = *kind,
            .pixels = std::async(std::launch::async, [path, kind = *kind] { return decode_on_host(path, kind); })});
    }

    std::optional<PipelinedImageLoader::HostDecodeKind> PipelinedImageLoader::host_decode_kind(
        const std::filesystem::path& path, const LoadParams& params) {
        if (!decodes_16bit(params) && !load_params_need_processing(params))
            return std::nullopt;
        if (is_jpeg_file_signature(path) || load_cached_jpeg_blob(make_cache_key(path, params), params))
            return std::nullopt;
        const auto decode_params = decode_params_for(params);
        if (params.undistort || decodes_float(path, decode_params))
            return HostDecodeKind::Float32;
        return decodes_16bit(decode_params) ? HostDecodeKind::UInt16 : HostDecodeKind::UInt8;
    }

    PipelinedImageLoader::HostPixels PipelinedImageLoader::decode_on_host(
        const std::filesystem::path& path, const HostDecodeKind kind) {
        switch (kind) {
        case HostDecodeKind::Float32: {
            auto [data, width, height, channels] = lfs::core::load_image_float(path);
            return {{data, [](void* pixels) { lfs::core::free_image_float(static_cast<float*>(pixels)); }},
                    width,
                    height,
                    channels};
        }
        case HostDecodeKind::UInt16: {
            auto [data, width, height, channels] = lfs::core::load_image_u16(path, 1, 0);
            return {{data, &lfs::core::free_image}, width, height, channels};
        }
        case HostDecodeKind::UInt8:
            break;
        }
        auto [data, width, height, channels] = lfs::core::load_image(path, 1, 0);
        return {{data, &lfs::core::free_image}, width, height, channels};
    }

    std::optional<PipelinedImageLoader::HostPixels> PipelinedImageLoader::take_decoded_ahead(
        const std::filesystem::path& path, const HostDecodeKind kind) const {
        std::optional<DecodeAhead> ahead;
        {
            std::lock_guard lock(decode_ahead_mutex_);
            if (!decode_ahead_ || decode_ahead_->path != path || decode_ahead_->kind != kind)
                return std::nullopt;
            ahead = std::move(decode_ahead_);
            decode_ahead_.reset();
        }
        return ahead->pixels.get();
    }

    std::string PipelinedImageLoader::make_cache_key(const std::filesystem::path& path, const LoadParams& params) const {
        if (params.undistort) {
            std::ostringstream key;
            key << lfs::core::path_to_utf8(path) << (params.output_uint8 ? ":udr5_u8_" : ":udr5_f_") << std::hex
                << undistort_cache_hash(params, decodes_16bit(params), 0x726762ULL);
            if (params.decode_float)
                key << "_f32";
            return key.str() + processing_cache_suffix(params);
        }
        auto key = lfs::core::path_to_utf8(path) + ":rf" + std::to_string(params.resize_factor) + "_mw" + std::to_string(params.max_width);
        if (decodes_16bit(params))
            key += "_16b";
        if (params.decode_float)
            key += "_f32";
        return key + processing_cache_suffix(params);
    }

    std::string PipelinedImageLoader::make_mask_cache_key(
        const std::filesystem::path& path,
        const LoadParams& params,
        const lfs::core::MaskSampling sampling) const {
        if (params.undistort) {
            std::ostringstream key;
            key << lfs::core::path_to_utf8(path) << ":udm4_" << std::hex
                << undistort_cache_hash(params, config_.use_16bit_color, 0x6d61736bULL);
            if (sampling == lfs::core::MaskSampling::ThreeClass)
                key << "_s" << static_cast<int>(sampling);
            return key.str();
        }
        auto key = lfs::core::path_to_utf8(path) +
                   ":mask_rf" + std::to_string(params.resize_factor) +
                   "_mw" + std::to_string(params.max_width);
        if (sampling == lfs::core::MaskSampling::ThreeClass)
            key += "_s" + std::to_string(static_cast<int>(sampling));
        return key;
    }

    bool PipelinedImageLoader::is_jpeg_data(const std::vector<uint8_t>& data) const {
        if (data.size() < 3)
            return false;
        return data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF;
    }

    std::vector<uint8_t> PipelinedImageLoader::read_file(const std::filesystem::path& path) const {
        std::ifstream file;
        if (!lfs::core::open_file_for_read(path, std::ios::binary | std::ios::ate, file))
            throw std::runtime_error("Failed to open: " + lfs::core::path_to_utf8(path));

        const auto size = file.tellg();
        file.seekg(0, std::ios::beg);

        std::vector<uint8_t> buffer(size);
        if (!file.read(reinterpret_cast<char*>(buffer.data()), size)) {
            throw std::runtime_error("Failed to read: " + lfs::core::path_to_utf8(path));
        }
        return buffer;
    }

    std::shared_ptr<std::vector<uint8_t>> PipelinedImageLoader::load_cached_jpeg_blob(
        const std::string& cache_key, const LoadParams& params) {
        relieve_host_memory_pressure();
        if (params.skip_blob_cache)
            return nullptr;
        // Waiting out an encode that is under way is cheaper than decoding and encoding the source again.
        wait_for_delivered_cache_writes(&cache_key);
        return get_from_jpeg_cache(cache_key);
    }

    lfs::core::Tensor PipelinedImageLoader::decode_file_on_cpu(
        const std::filesystem::path& path,
        const LoadParams& params) const {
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
        cudaStream_t stream = params.cuda_stream
                                  ? static_cast<cudaStream_t>(params.cuda_stream)
                                  : nullptr;
        if (!stream) {
            std::lock_guard stream_lock(decode_stream_mutex_);
            if (!decode_stream_) {
                if (const cudaError_t err =
                        cudaStreamCreateWithFlags(&decode_stream_, cudaStreamNonBlocking);
                    err != cudaSuccess) {
                    throw std::runtime_error(
                        std::string("Failed to create image decode stream: ") +
                        cudaGetErrorString(err));
                }
            }
            stream = decode_stream_;
        }
        if (params.undistort || decodes_float(path, params)) {
            auto ahead = take_decoded_ahead(path, HostDecodeKind::Float32);
            auto [img_data, width, height, channels] =
                ahead ? std::tuple{static_cast<float*>(ahead->data.release()), ahead->width, ahead->height,
                                   ahead->channels}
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
            gpu_staging = cpu_tensor.to(Device::CUDA, stream);
            synchronize_async_upload_before_free(stream, "image");
            lfs::core::free_image_float(img_data);
            if (params.masked_fill)
                fill_masked_image(gpu_staging, *params.masked_fill, stream);
            decoded = !gpu_downscale
                          ? gpu_staging.permute({2, 0, 1}).contiguous()
                          : lfs::core::lanczos_resize(gpu_staging, target_height, target_width, 2, stream);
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
                    put_in_jpeg_cache(cache_key, encode_float_chw(tensor));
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

    std::string PipelinedImageLoader::make_sidecar_key(
        const PrefetchedImage& item,
        const SidecarCacheFormat kind) const {
        std::ostringstream key;
        key << lfs::core::path_to_utf8(item.path)
            << (kind == SidecarCacheFormat::Depth ? ":depth" : ":normal")
            << ":rf" << item.params.resize_factor
            << ":mw" << item.params.max_width;
        // A prior resized to its target depends on that size; one at its own size does not.
        if (!item.prior_own_size)
            key << ":tw" << item.aux_target_width << ":th" << item.aux_target_height;
        if (item.undistort) {
            const auto& u = *item.undistort;
            key << ":ud5"
                << ":src" << u.src_width << "x" << u.src_height
                << ":dst" << u.dst_width << "x" << u.dst_height
                << ":model" << static_cast<int>(u.model_type)
                << std::setprecision(9)
                << ":fx" << u.src_fx << ":fy" << u.src_fy
                << ":cx" << u.src_cx << ":cy" << u.src_cy
                << ":dfx" << u.dst_fx << ":dfy" << u.dst_fy
                << ":dcx" << u.dst_cx << ":dcy" << u.dst_cy
                << ":nd" << u.num_distortion;
            for (int i = 0; i < u.num_distortion; ++i) {
                key << ":d" << i << "=" << u.distortion[i];
            }
            if (is_view(u)) {
                for (const float value : u.view_rotation)
                    key << ":" << value;
            }
        }
        if (kind == SidecarCacheFormat::Normal) {
            key << ":srgb" << item.normal_srgb
                << ":flip" << item.normal_flip_yz
                << ":w2c" << item.normal_transform_world_to_camera
                << std::setprecision(9);
            if (item.normal_transform_world_to_camera) {
                for (const float v : item.normal_world_to_camera) {
                    key << ":" << v;
                }
            }
        }
        return key.str();
    }

    void PipelinedImageLoader::write_sidecar_cache(NvCodecImageLoader& nvcodec,
                                                   const lfs::core::Tensor& tensor,
                                                   const PrefetchedImage& item,
                                                   const SidecarCacheFormat kind,
                                                   void* cuda_stream) {
        // Cache hits go to the hot queue, which only the GPU decode thread drains.
        if (item.params.skip_blob_cache || item.skip_sidecar_cache || !use_nvcodec())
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
            sidecar = lfs::core::resize_normal_prior(sidecar, static_cast<int>(sidecar.shape()[1]),
                                                     static_cast<int>(sidecar.shape()[2]), stream);
        }
        return sidecar;
    }

    lfs::core::Tensor PipelinedImageLoader::finish_cached_sidecar(const PrefetchedImage& item,
                                                                  lfs::core::Tensor decoded,
                                                                  const cudaStream_t stream) const {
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
            lfs::core::Device::CUDA,
            DataType::Float32);
        if (!item.prior_own_size) {
            // Resized normals are cached after their transform, as (n+1)/2.
            cuda::launch_jpeg2k_hwc_to_normal_chw(
                decoded.ptr<float>(), normal.ptr<float>(), height, width, stream);
        } else if (decoded.dtype() == DataType::UInt8) {
            cuda::launch_normal_prior_u8_hwc_to_float32_chw(
                decoded.ptr<uint8_t>(), normal.ptr<float>(), height, width,
                normal_prior_transform(item), stream);
        } else {
            // 16-bit samples decode to the first visit's u16 * (1/65535); float samples are raw.
            cuda::launch_normal_prior_f32_hwc_to_float32_chw(
                decoded.ptr<float>(), normal.ptr<float>(), height, width,
                normal_prior_transform(item), stream);
        }
        normal.set_stream(stream);
        return normal;
    }

    cudaEvent_t PipelinedImageLoader::record_sidecar_ready_event(cudaStream_t stream) {
        cudaEvent_t event = nullptr;
        if (const cudaError_t create_err = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
            create_err != cudaSuccess) {
            LOG_WARN("[PipelinedImageLoader] sidecar event creation failed: {}",
                     cudaGetErrorString(create_err));
            log_cuda_error_if_failed(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
            return nullptr;
        }
        if (const cudaError_t record_err = cudaEventRecord(event, stream);
            record_err != cudaSuccess) {
            LOG_WARN("[PipelinedImageLoader] sidecar event record failed: {}",
                     cudaGetErrorString(record_err));
            log_cuda_error_if_failed(cudaEventDestroy(event), "cudaEventDestroy");
            log_cuda_error_if_failed(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
            return nullptr;
        }
        return event;
    }

    std::pair<int, int> PipelinedImageLoader::sidecar_target_size(
        const PrefetchedImage& item,
        const int src_w,
        const int src_h) const {
        if (item.undistort)
            return {src_w, src_h};
        if (!item.is_mask && item.aux_target_width > 0 && item.aux_target_height > 0)
            return {item.aux_target_width, item.aux_target_height};
        // The RGB decoders size the image with the same rule.
        return lfs::core::resized_image_dimensions(
            src_w, src_h, item.params.resize_factor, item.params.max_width);
    }

    HostMemorySnapshot PipelinedImageLoader::sample_host_memory() const {
        HostMemorySnapshot snap = get_host_memory_snapshot();
        if (snap.total_ram == 0)
            snap.total_ram = total_physical_ram_bytes_;
        std::lock_guard<std::mutex> lock(host_mem_mutex_);
        cached_host_mem_ = snap;
        next_host_mem_sample_ = std::chrono::steady_clock::now() + PUT_RAM_SAMPLE_INTERVAL;
        return snap;
    }

    HostMemorySnapshot PipelinedImageLoader::sample_host_memory_cached() const {
        {
            std::lock_guard<std::mutex> lock(host_mem_mutex_);
            if (cached_host_mem_.available_ram != 0 && std::chrono::steady_clock::now() < next_host_mem_sample_)
                return cached_host_mem_;
        }
        return sample_host_memory();
    }

    bool PipelinedImageLoader::is_decoded_u8_cache_eligible(const LoadParams& params) const {
        return config_.enable_decoded_u8_cache &&
               max_decoded_u8_cache_bytes_ > 0 &&
               params.output_uint8 &&
               !params.skip_blob_cache &&
               !decodes_16bit(params) &&
               !params.decode_float;
    }

    size_t PipelinedImageLoader::current_decoded_u8_budget_bytes() const {
        size_t cap = max_decoded_u8_cache_bytes_;
        if (cap == 0)
            return 0;
        if (decoded_u8_shares_ram_budget_) {
            const size_t jpeg_bytes = jpeg_cache_bytes_.load(std::memory_order_relaxed);
            const size_t remaining =
                config_.max_cache_bytes > jpeg_bytes ? (config_.max_cache_bytes - jpeg_bytes) : 0;
            cap = std::min(cap, remaining);
        }
        return cap;
    }

    bool PipelinedImageLoader::has_decoded_u8_cache_entry(const std::string& cache_key) const {
        std::lock_guard<std::mutex> lock(decoded_u8_cache_mutex_);
        return decoded_u8_cache_.contains(cache_key);
    }

    std::shared_ptr<const PipelinedImageLoader::DecodedU8Frame>
    PipelinedImageLoader::get_from_decoded_u8_cache(const std::string& cache_key) {
        std::lock_guard<std::mutex> lock(decoded_u8_cache_mutex_);
        const auto it = decoded_u8_cache_.find(cache_key);
        if (it == decoded_u8_cache_.end())
            return nullptr;
        decoded_u8_lru_.splice(decoded_u8_lru_.begin(), decoded_u8_lru_, it->second.lru_it);
        return it->second.frame;
    }

    std::shared_ptr<const PipelinedImageLoader::DecodedU8Frame>
    PipelinedImageLoader::load_cached_decoded_u8(const std::string& cache_key, const LoadParams& params) {
        relieve_host_memory_pressure();
        if (!is_decoded_u8_cache_eligible(params))
            return nullptr;
        wait_for_delivered_cache_writes(&cache_key);
        return get_from_decoded_u8_cache(cache_key);
    }

    bool PipelinedImageLoader::has_room_for_decoded_u8_frame(const size_t frame_bytes) const {
        return decoded_u8_cache_bytes_.load(std::memory_order_relaxed) + frame_bytes <=
               current_decoded_u8_budget_bytes();
    }

    bool PipelinedImageLoader::put_in_decoded_u8_cache(
        const std::string& cache_key,
        std::shared_ptr<const DecodedU8Frame> frame,
        const std::uint64_t expected_generation) {
        const size_t entry_bytes = frame->bytes();
        std::lock_guard<std::mutex> lock(decoded_u8_cache_mutex_);
        if (loader_generation_.load(std::memory_order_acquire) != expected_generation ||
            host_cache_release_active_.load(std::memory_order_acquire) != 0 ||
            decoded_u8_cache_.contains(cache_key) || !has_room_for_decoded_u8_frame(entry_bytes)) {
            return false;
        }
        decoded_u8_lru_.push_front(cache_key);
        decoded_u8_cache_.emplace(
            cache_key, DecodedU8CacheEntry{std::move(frame), decoded_u8_lru_.begin(), entry_bytes});
        decoded_u8_cache_bytes_.fetch_add(entry_bytes, std::memory_order_relaxed);
        return true;
    }

    size_t PipelinedImageLoader::trim_decoded_u8_cache_to_bytes(
        const size_t target_bytes, const bool count_evictions) {
        std::vector<std::shared_ptr<const DecodedU8Frame>> dropped_frames;
        size_t freed_bytes = 0;
        size_t evicted_count = 0;
        {
            std::lock_guard<std::mutex> lock(decoded_u8_cache_mutex_);
            while (decoded_u8_cache_bytes_.load(std::memory_order_relaxed) > target_bytes &&
                   !decoded_u8_lru_.empty()) {
                const std::string oldest_key = std::move(decoded_u8_lru_.back());
                decoded_u8_lru_.pop_back();
                if (const auto it = decoded_u8_cache_.find(oldest_key); it != decoded_u8_cache_.end()) {
                    decoded_u8_cache_bytes_.fetch_sub(it->second.size_bytes, std::memory_order_relaxed);
                    freed_bytes += it->second.size_bytes;
                    dropped_frames.push_back(std::move(it->second.frame));
                    decoded_u8_cache_.erase(it);
                    ++evicted_count;
                }
            }
        }
        dropped_frames.clear();
        if (count_evictions && evicted_count > 0) {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            stats_.decoded_u8_cache_evictions += evicted_count;
        }
        if (freed_bytes > 0) {
            const size_t accum =
                decoded_u8_freed_since_trim_.fetch_add(freed_bytes, std::memory_order_relaxed) + freed_bytes;
            if (accum >= MALLOC_TRIM_DRAIN_MIN_BYTES) {
                decoded_u8_freed_since_trim_.store(0, std::memory_order_relaxed);
                return_freed_heap_to_os();
            }
        }
        return freed_bytes;
    }

    void PipelinedImageLoader::invalidate_decoded_u8_cache_entry(const std::string& cache_key) {
        std::shared_ptr<const DecodedU8Frame> dropped;
        {
            std::lock_guard<std::mutex> lock(decoded_u8_cache_mutex_);
            if (const auto it = decoded_u8_cache_.find(cache_key); it != decoded_u8_cache_.end()) {
                decoded_u8_cache_bytes_.fetch_sub(it->second.size_bytes, std::memory_order_relaxed);
                dropped = std::move(it->second.frame);
                decoded_u8_lru_.erase(it->second.lru_it);
                decoded_u8_cache_.erase(it);
            }
        }
        dropped.reset();
    }

    void* PipelinedImageLoader::ensure_pinned_staging_slot(
        PinnedStagingSlot& slot, const size_t required_bytes) {
        if (required_bytes > MAX_PINNED_STAGING_SLOT_BYTES ||
            pinned_staging_unavailable_.load(std::memory_order_relaxed)) {
            return nullptr;
        }
        if (slot.capacity < required_bytes) {
            release_pinned_staging_slot(slot);
            const size_t alloc_bytes =
                ((required_bytes + PINNED_STAGING_ALLOC_GRANULARITY - 1) /
                 PINNED_STAGING_ALLOC_GRANULARITY) *
                PINNED_STAGING_ALLOC_GRANULARITY;
            void* new_ptr = nullptr;
            const cudaError_t alloc_err = cudaHostAlloc(&new_ptr, alloc_bytes, cudaHostAllocDefault);
            if (alloc_err != cudaSuccess || !new_ptr) {
                (void)cudaGetLastError();
                if (!pinned_staging_unavailable_.exchange(true, std::memory_order_relaxed)) {
                    LOG_DEBUG("[PipelinedImageLoader] Pinned staging allocation ({:.1f} MiB) unavailable ({}); "
                              "falling back to pageable uploads",
                              static_cast<double>(alloc_bytes) / (1024.0 * 1024.0),
                              cudaGetErrorString(alloc_err));
                }
                return nullptr;
            }
            slot.ptr = new_ptr;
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

    void PipelinedImageLoader::release_pinned_staging_slot(PinnedStagingSlot& slot) {
        if (slot.ready_event) {
            log_cuda_error_if_failed(cudaEventDestroy(slot.ready_event), "cudaEventDestroy(pinned_staging)");
            slot.ready_event = nullptr;
        }
        if (slot.ptr) {
            log_cuda_error_if_failed(cudaFreeHost(slot.ptr), "cudaFreeHost(pinned_staging)");
            slot.ptr = nullptr;
            slot.capacity = 0;
        }
    }

    void PipelinedImageLoader::capture_decoded_u8_tensor(
        const std::string& cache_key,
        const LoadParams& params,
        const lfs::core::Tensor& tensor,
        const cudaStream_t stream,
        const std::uint64_t expected_generation) {
        if (!is_decoded_u8_cache_eligible(params))
            return;
        if (!tensor.is_valid() || tensor.device() != lfs::core::Device::CUDA ||
            tensor.dtype() != lfs::core::DataType::UInt8 || tensor.ndim() != 3 ||
            tensor.shape()[0] != 3 || tensor.numel() == 0 || !tensor.is_contiguous()) {
            return;
        }
        if (loader_generation_.load(std::memory_order_acquire) != expected_generation ||
            host_cache_release_active_.load(std::memory_order_acquire) != 0 ||
            has_decoded_u8_cache_entry(cache_key)) {
            return;
        }

        const size_t frame_bytes = tensor.bytes();
        const auto snap = sample_host_memory_cached();
        if (!has_room_for_decoded_u8_frame(frame_bytes) || under_swap_pressure(snap) ||
            snap.available_ram < reserved_host_ram(snap.total_ram) + frame_bytes) {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            ++stats_.decoded_u8_cache_bypasses;
            return;
        }

        try {
            auto frame = std::make_shared<DecodedU8Frame>(DecodedU8Frame{
                .height = tensor.shape()[1],
                .width = tensor.shape()[2],
                .pixels = std::make_unique_for_overwrite<uint8_t[]>(frame_bytes)});
            // Returns when the copy into the pageable host buffer is complete.
            if (const cudaError_t err = cudaMemcpyAsync(
                    frame->pixels.get(), tensor.data_ptr(), frame_bytes, cudaMemcpyDeviceToHost, stream);
                err != cudaSuccess) {
                log_cuda_error_if_failed(err, "cudaMemcpyAsync(decoded_u8_d2h)");
                return;
            }
            (void)put_in_decoded_u8_cache(cache_key, std::move(frame), expected_generation);
        } catch (...) {
            LOG_DEBUG("[PipelinedImageLoader] Decoded uint8 cache capture skipped for {}: {}",
                      cache_key, describe_current_exception("non-standard capture exception"));
        }
    }

    void PipelinedImageLoader::copy_decoded_u8_frame(
        const DecodedU8Frame& frame, lfs::core::Tensor& output, const cudaStream_t stream) {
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
        const DecodedU8Frame& frame, const cudaStream_t stream) {
        const lfs::core::CUDAStreamGuard stream_guard(stream);
        auto output = lfs::core::Tensor::empty_exact(frame.shape(), lfs::core::DataType::UInt8);
        if (stream) {
            output.set_stream(stream);
        }
        copy_decoded_u8_frame(frame, output, stream);
        return output;
    }

    std::shared_ptr<std::vector<uint8_t>> PipelinedImageLoader::get_from_jpeg_cache(const std::string& cache_key) {
        std::filesystem::path spill_path;
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
            if (const auto it = jpeg_cache_.find(cache_key); it != jpeg_cache_.end()) {
                jpeg_lru_.splice(jpeg_lru_.begin(), jpeg_lru_, it->second.lru_it);
                return it->second.data;
            }
            if (const auto it = inflight_spills_.find(cache_key); it != inflight_spills_.end()) {
                return it->second.data;
            }
            if (const auto it = spill_cache_.find(cache_key); it != spill_cache_.end()) {
                spill_lru_.splice(spill_lru_.begin(), spill_lru_, it->second.lru_it);
                spill_path = it->second.path;
            }
        }

        if (spill_path.empty())
            return nullptr;
        try {
            auto data = std::make_shared<std::vector<uint8_t>>(read_file(spill_path));
            const size_t entry_bytes = data->size();
            {
                std::lock_guard<std::mutex> lock(stats_mutex_);
                stats_.total_bytes_read += entry_bytes;
            }
            std::filesystem::path promoted_spill_path;
            if (entry_bytes > 0 && entry_bytes <= config_.max_cache_bytes &&
                host_cache_release_active_.load(std::memory_order_acquire) == 0) {
                const auto snap = sample_host_memory_cached();
                const size_t promotion_floor = static_cast<size_t>(
                    static_cast<double>(snap.total_ram) *
                    (HOST_FREE_RAM_EVICTION_RATIO + HOST_FREE_RAM_RELIEF_HYSTERESIS_RATIO));
                if (snap.available_ram >= promotion_floor + entry_bytes && !under_swap_pressure(snap)) {
                    std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
                    const auto it = spill_cache_.find(cache_key);
                    if (host_cache_release_active_.load(std::memory_order_acquire) == 0 &&
                        it != spill_cache_.end() && it->second.path == spill_path &&
                        !jpeg_cache_.contains(cache_key) &&
                        !inflight_spills_.contains(cache_key) &&
                        jpeg_cache_bytes_.load(std::memory_order_relaxed) + entry_bytes <= config_.max_cache_bytes) {
                        spill_cache_bytes_ -= it->second.size_bytes;
                        promoted_spill_path = std::move(it->second.path);
                        spill_lru_.erase(it->second.lru_it);
                        spill_cache_.erase(it);
                        jpeg_lru_.push_front(cache_key);
                        jpeg_cache_[cache_key] = JpegCacheEntry{data, jpeg_lru_.begin(), entry_bytes};
                        jpeg_cache_bytes_ += entry_bytes;
                    }
                }
            }
            if (!promoted_spill_path.empty()) {
                std::error_code ec;
                lfs::core::native_fs::remove(promoted_spill_path, ec);
            }
            return data;
        } catch (const std::exception& e) {
            LOG_WARN("[PipelinedImageLoader] Run spill read failed for {}: {}",
                     lfs::core::path_to_utf8(spill_path), e.what());
            std::filesystem::path remove_path;
            {
                std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
                if (const auto it = spill_cache_.find(cache_key);
                    it != spill_cache_.end() && it->second.path == spill_path) {
                    spill_cache_bytes_ -= it->second.size_bytes;
                    remove_path = std::move(it->second.path);
                    spill_lru_.erase(it->second.lru_it);
                    spill_cache_.erase(it);
                }
            }
            if (!remove_path.empty()) {
                std::error_code ec;
                lfs::core::native_fs::remove(remove_path, ec);
            }
            return nullptr;
        }
    }

    void PipelinedImageLoader::put_in_jpeg_cache(const std::string& cache_key, std::shared_ptr<std::vector<uint8_t>> data) {
        if (!data)
            return;
        if (data->capacity() > data->size() + 4096) {
            data->shrink_to_fit();
        }
        const size_t size = data->size();
        if (decoded_u8_shares_ram_budget_ &&
            decoded_u8_cache_bytes_.load(std::memory_order_relaxed) > 0) {
            const size_t projected_jpeg = jpeg_cache_bytes_.load(std::memory_order_relaxed) + size;
            const size_t target_decoded =
                config_.max_cache_bytes > projected_jpeg ? (config_.max_cache_bytes - projected_jpeg) : 0;
            if (decoded_u8_cache_bytes_.load(std::memory_order_relaxed) > target_decoded) {
                (void)trim_decoded_u8_cache_to_bytes(target_decoded, true);
            }
        }
        std::filesystem::path stale_spill_path;
        std::vector<std::shared_ptr<std::vector<uint8_t>>> dropped_buffers;
        bool wake_writer = false;
        bool need_sync_drain = false;
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
            if (const auto it = jpeg_cache_.find(cache_key); it != jpeg_cache_.end()) {
                jpeg_cache_bytes_ -= it->second.size_bytes;
                dropped_buffers.push_back(std::move(it->second.data));
                jpeg_lru_.erase(it->second.lru_it);
                jpeg_cache_.erase(it);
            }
            if (const auto it = inflight_spills_.find(cache_key); it != inflight_spills_.end()) {
                dropped_buffers.push_back(std::move(it->second.data));
                inflight_spills_.erase(it);
            }
            if (const auto it = spill_cache_.find(cache_key); it != spill_cache_.end()) {
                spill_cache_bytes_ -= it->second.size_bytes;
                stale_spill_path = std::move(it->second.path);
                spill_lru_.erase(it->second.lru_it);
                spill_cache_.erase(it);
            }
            const size_t queued_before = spill_write_queue_.size();
            evict_jpeg_cache_if_needed_locked(size);
            if (size > config_.max_cache_bytes) {
                const size_t before_oversized = spill_write_queue_.size();
                enqueue_spill_entry_locked(cache_key, std::move(data), false);
                need_sync_drain = spill_write_queue_.size() > before_oversized;
            } else {
                jpeg_lru_.push_front(cache_key);
                jpeg_cache_[cache_key] = JpegCacheEntry{std::move(data), jpeg_lru_.begin(), size};
                jpeg_cache_bytes_ += size;
            }
            wake_writer = spill_write_queue_.size() > queued_before;
        }
        dropped_buffers.clear();
        if (!stale_spill_path.empty()) {
            std::error_code ec;
            lfs::core::native_fs::remove(stale_spill_path, ec);
        }
        if (wake_writer) {
            spill_writer_cv_.notify_one();
        }
        if (need_sync_drain) {
            drain_spill_writer();
        }
    }

    void PipelinedImageLoader::put_in_jpeg_cache(const std::string& cache_key, std::vector<uint8_t>&& data) {
        put_in_jpeg_cache(cache_key, std::make_shared<std::vector<uint8_t>>(std::move(data)));
    }

    void PipelinedImageLoader::invalidate_cache_entry(const std::string& cache_key) {
        invalidate_decoded_u8_cache_entry(cache_key);
        std::filesystem::path stale_spill_path;
        std::vector<std::shared_ptr<std::vector<uint8_t>>> dropped_buffers;
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
            if (const auto it = jpeg_cache_.find(cache_key); it != jpeg_cache_.end()) {
                jpeg_cache_bytes_ -= it->second.size_bytes;
                dropped_buffers.push_back(std::move(it->second.data));
                jpeg_lru_.erase(it->second.lru_it);
                jpeg_cache_.erase(it);
            }
            if (const auto it = inflight_spills_.find(cache_key); it != inflight_spills_.end()) {
                dropped_buffers.push_back(std::move(it->second.data));
                inflight_spills_.erase(it);
            }
            if (const auto it = spill_cache_.find(cache_key); it != spill_cache_.end()) {
                spill_cache_bytes_ -= it->second.size_bytes;
                stale_spill_path = std::move(it->second.path);
                spill_lru_.erase(it->second.lru_it);
                spill_cache_.erase(it);
            }
        }
        dropped_buffers.clear();
        if (!stale_spill_path.empty()) {
            std::error_code ec;
            lfs::core::native_fs::remove(stale_spill_path, ec);
        }
    }

    void PipelinedImageLoader::evict_jpeg_cache_if_needed_locked(size_t required_bytes) {
        size_t target = config_.max_cache_bytes;
        const auto snap = sample_host_memory_cached();
        const size_t min_free = reserved_host_ram(snap.total_ram);
        const size_t available = snap.available_ram;

        const size_t cached = jpeg_cache_bytes_.load(std::memory_order_relaxed);
        const bool swap_pressure = under_swap_pressure(snap);
        if (cached > 0 && (available < min_free + required_bytes || swap_pressure)) {
            const size_t ram_deficit = available < min_free + required_bytes
                                           ? (min_free + required_bytes) - available
                                           : 0;
            const size_t desired_relief =
                swap_pressure ? std::max(ram_deficit + MIN_INCREMENTAL_SPILL_BYTES, SWAP_PRESSURE_RELIEF_BYTES)
                              : (ram_deficit + MIN_INCREMENTAL_SPILL_BYTES);
            const size_t relief = std::min(
                cached,
                std::clamp(desired_relief,
                           MIN_INCREMENTAL_SPILL_BYTES,
                           MAX_ASYNC_RELIEF_BURST_BYTES));
            target = std::min(target, cached > relief ? cached - relief : 0);
        }

        enqueue_lru_spills_locked(
            target > required_bytes ? target - required_bytes : 0,
            /*allow_drop_if_backlogged=*/true);
    }

    void PipelinedImageLoader::enqueue_spill_entry_locked(
        const std::string& cache_key,
        std::shared_ptr<std::vector<uint8_t>> data,
        const bool allow_drop_if_backlogged) {
        if (!data || run_spill_folder_.empty() || spill_writer_stop_)
            return;
        const size_t size = data->size();
        if (config_.max_spill_bytes > 0 && size > config_.max_spill_bytes)
            return;
        if (allow_drop_if_backlogged && spill_queued_bytes_ > 0 && spill_queued_bytes_ + size > MAX_SPILL_QUEUE_BYTES)
            return;
        const std::uint64_t gen = ++spill_generation_;
        inflight_spills_[cache_key] = PendingSpillEntry{data, gen, size};
        spill_write_queue_.push_back(SpillWriteTask{cache_key, std::move(data), gen});
        spill_queued_bytes_ += size;
    }

    size_t PipelinedImageLoader::enqueue_lru_spills_locked(
        const size_t cached_bytes_target,
        const bool allow_drop_if_backlogged) {
        size_t released = 0;
        while (jpeg_cache_bytes_ > cached_bytes_target && !jpeg_lru_.empty()) {
            const std::string key = std::move(jpeg_lru_.back());
            jpeg_lru_.pop_back();
            const auto it = jpeg_cache_.find(key);
            if (it == jpeg_cache_.end())
                continue;
            auto data = std::move(it->second.data);
            const size_t entry_bytes = it->second.size_bytes;
            jpeg_cache_bytes_ -= entry_bytes;
            released += entry_bytes;
            jpeg_cache_.erase(it);
            enqueue_spill_entry_locked(key, std::move(data), allow_drop_if_backlogged);
        }
        return released;
    }

    void PipelinedImageLoader::drain_spill_writer() {
        std::unique_lock<std::mutex> lock(jpeg_cache_mutex_);
        spill_drain_cv_.wait(lock, [this] {
            return spill_writer_stop_ || (spill_write_queue_.empty() && !spill_writer_active_);
        });
    }

    void PipelinedImageLoader::spill_writer_thread_func() {
        std::uintmax_t cached_free_bytes = 0;
        bool has_cached_free = false;
        size_t bytes_since_space_check = 0;
        auto next_space_check = std::chrono::steady_clock::time_point::min();
        size_t bytes_since_trim = 0;

        while (true) {
            SpillWriteTask task;
            std::filesystem::path spill_folder;
            std::uint64_t seq = 0;
            {
                std::unique_lock<std::mutex> lock(jpeg_cache_mutex_);
                spill_writer_cv_.wait(lock, [this] {
                    return spill_writer_stop_ || !spill_write_queue_.empty();
                });
                if (spill_writer_stop_) {
                    spill_writer_active_ = false;
                    spill_drain_cv_.notify_all();
                    return;
                }
                task = std::move(spill_write_queue_.front());
                spill_write_queue_.pop_front();
                spill_writer_active_ = true;
                spill_folder = run_spill_folder_;
                seq = ++spill_sequence_;
            }

            const size_t data_size = task.data ? task.data->size() : 0;
            bool wrote_file = false;
            std::filesystem::path written_path;

            if (task.data && !spill_folder.empty()) {
                const auto now = std::chrono::steady_clock::now();
                const bool near_floor =
                    !has_cached_free ||
                    cached_free_bytes < config_.min_spill_free_bytes ||
                    (cached_free_bytes - config_.min_spill_free_bytes) < (SPACE_CHECK_BYTES_INTERVAL + data_size);
                if (near_floor || bytes_since_space_check >= SPACE_CHECK_BYTES_INTERVAL || now >= next_space_check) {
                    std::error_code space_error;
                    const auto space = lfs::core::native_fs::space(spill_folder, space_error);
                    if (space_error) {
                        has_cached_free = false;
                        cached_free_bytes = 0;
                        if (!spill_floor_reported_) {
                            LOG_WARN("[PipelinedImageLoader] Run spill stopped in {} ({}); evicted images are decoded again",
                                     lfs::core::path_to_utf8(spill_folder), space_error.message());
                            spill_floor_reported_ = true;
                        }
                    } else {
                        cached_free_bytes = space.available;
                        has_cached_free = true;
                        bytes_since_space_check = 0;
                        next_space_check = now + SPACE_CHECK_TIME_INTERVAL;
                    }
                }

                if (has_cached_free &&
                    cached_free_bytes >= config_.min_spill_free_bytes &&
                    cached_free_bytes - config_.min_spill_free_bytes >= data_size) {
                    written_path = spill_folder / ("blob_" + std::to_string(seq) + ".bin");
                    std::ofstream file;
                    if (!lfs::core::open_file_for_write(written_path, std::ios::binary, file)) {
                        LOG_WARN("[PipelinedImageLoader] Failed to open run spill: {}",
                                 lfs::core::path_to_utf8(written_path));
                    } else {
                        file.write(reinterpret_cast<const char*>(task.data->data()),
                                   static_cast<std::streamsize>(data_size));
                        if (!file.good()) {
                            LOG_WARN("[PipelinedImageLoader] Failed to write run spill: {}",
                                     lfs::core::path_to_utf8(written_path));
                            file.close();
                            std::error_code ec;
                            lfs::core::native_fs::remove(written_path, ec);
                        } else {
                            wrote_file = true;
                            cached_free_bytes -= data_size;
                            bytes_since_space_check += data_size;
                        }
                    }
                } else if (has_cached_free && !spill_floor_reported_) {
                    LOG_WARN("[PipelinedImageLoader] Run spill stopped in {} ({:.1f} GiB free); evicted images are decoded again",
                             lfs::core::path_to_utf8(spill_folder),
                             static_cast<double>(cached_free_bytes) / double(1ull << 30));
                    spill_floor_reported_ = true;
                }
            }

            // Release the host RAM buffer BEFORE re-locking so the allocator can reuse it immediately.
            task.data.reset();
            bytes_since_trim += data_size;

            bool queue_drained = false;
            std::vector<std::filesystem::path> stale_files;
            std::shared_ptr<std::vector<uint8_t>> dropped_inflight;
            {
                std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
                spill_queued_bytes_ = spill_queued_bytes_ >= data_size ? (spill_queued_bytes_ - data_size) : 0;
                bool committed = false;
                if (const auto it = inflight_spills_.find(task.key);
                    it != inflight_spills_.end() && it->second.generation == task.generation) {
                    dropped_inflight = std::move(it->second.data);
                    inflight_spills_.erase(it);
                    if (wrote_file && !spill_writer_stop_) {
                        if (const auto old = spill_cache_.find(task.key); old != spill_cache_.end()) {
                            spill_cache_bytes_ -= old->second.size_bytes;
                            stale_files.push_back(std::move(old->second.path));
                            spill_lru_.erase(old->second.lru_it);
                            spill_cache_.erase(old);
                        }
                        spill_lru_.push_front(task.key);
                        spill_cache_[task.key] = SpillCacheEntry{std::move(written_path), spill_lru_.begin(), data_size};
                        spill_cache_bytes_ += data_size;
                        committed = true;
                    }
                }
                if (wrote_file && !committed) {
                    stale_files.push_back(std::move(written_path));
                }
                if (config_.max_spill_bytes > 0) {
                    while (spill_cache_bytes_ > config_.max_spill_bytes && !spill_lru_.empty()) {
                        const std::string oldest_key = std::move(spill_lru_.back());
                        spill_lru_.pop_back();
                        if (const auto old = spill_cache_.find(oldest_key); old != spill_cache_.end()) {
                            spill_cache_bytes_ -= old->second.size_bytes;
                            stale_files.push_back(std::move(old->second.path));
                            spill_cache_.erase(old);
                        }
                    }
                }
            }

            // Free the last host RAM reference and stale spill files outside the cache lock
            // BEFORE marking the writer idle so drain_spill_writer() only returns once RAM is reclaimed.
            dropped_inflight.reset();
            for (const auto& path : stale_files) {
                std::error_code ec;
                lfs::core::native_fs::remove(path, ec);
            }

            {
                std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
                if (spill_write_queue_.empty()) {
                    spill_writer_active_ = false;
                    queue_drained = true;
                    spill_drain_cv_.notify_all();
                }
            }

            if (bytes_since_trim >= MALLOC_TRIM_BYTES_INTERVAL ||
                (queue_drained && bytes_since_trim >= MALLOC_TRIM_DRAIN_MIN_BYTES)) {
                return_freed_heap_to_os();
                bytes_since_trim = 0;
            }
        }
    }

    size_t PipelinedImageLoader::release_host_cache(const size_t bytes) {
        wait_for_delivered_cache_writes();
        struct ReleaseGuard {
            std::atomic<uint32_t>& counter;
            explicit ReleaseGuard(std::atomic<uint32_t>& c) : counter(c) {
                counter.fetch_add(1, std::memory_order_acq_rel);
            }
            ~ReleaseGuard() { counter.fetch_sub(1, std::memory_order_acq_rel); }
        } release_guard(host_cache_release_active_);

        size_t freed_decoded = 0;
        if (bytes > 0) {
            freed_decoded = trim_decoded_u8_cache_to_bytes(0, true);
        }
        size_t released = 0;
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
            const size_t cached = jpeg_cache_bytes_.load();
            released = enqueue_lru_spills_locked(cached > bytes ? cached - bytes : 0, false);
        }
        if (released > 0) {
            spill_writer_cv_.notify_one();
            drain_spill_writer();
            return_freed_heap_to_os();
            {
                std::lock_guard<std::mutex> lock(host_mem_mutex_);
                next_host_mem_sample_ = std::chrono::steady_clock::time_point{};
            }
            LOG_INFO("[PipelinedImageLoader] Moved {:.1f} MiB of cached images from RAM to the run spill "
                     "to free host memory",
                     static_cast<double>(released) / (1024.0 * 1024.0));
        } else if (freed_decoded > 0) {
            return_freed_heap_to_os();
            {
                std::lock_guard<std::mutex> lock(host_mem_mutex_);
                next_host_mem_sample_ = std::chrono::steady_clock::time_point{};
            }
            LOG_INFO("[PipelinedImageLoader] Released {:.1f} MiB of decoded uint8 frames from RAM "
                     "to free host memory",
                     static_cast<double>(freed_decoded) / (1024.0 * 1024.0));
        }
        return released;
    }

    void PipelinedImageLoader::relieve_host_memory_pressure() {
        const std::int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count();
        std::int64_t due = next_host_memory_check_ns_.load(std::memory_order_relaxed);
        if (now < due ||
            !next_host_memory_check_ns_.compare_exchange_strong(
                due, now + std::chrono::nanoseconds(HOST_MEMORY_CHECK_INTERVAL).count(),
                std::memory_order_relaxed)) {
            return;
        }
        if (jpeg_cache_bytes_.load(std::memory_order_relaxed) == 0 &&
            decoded_u8_cache_bytes_.load(std::memory_order_relaxed) == 0) {
            return;
        }

        const auto snap = sample_host_memory();
        const size_t min_free = reserved_host_ram(snap.total_ram);
        const size_t available = snap.available_ram;
        const bool swap_pressure = under_swap_pressure(snap);
        if (available >= min_free && !swap_pressure)
            return;

        const size_t ram_deficit = available < min_free ? (min_free - available) : 0;
        const size_t base_relief =
            ram_deficit + static_cast<size_t>(snap.total_ram * HOST_FREE_RAM_RELIEF_HYSTERESIS_RATIO);
        const size_t relief = std::clamp(
            swap_pressure ? std::max(base_relief, SWAP_PRESSURE_RELIEF_BYTES) : base_relief,
            MIN_INCREMENTAL_SPILL_BYTES,
            MAX_ASYNC_RELIEF_BURST_BYTES);
        size_t remaining_relief = relief;
        const size_t decoded_cached = decoded_u8_cache_bytes_.load(std::memory_order_relaxed);
        if (decoded_cached > 0) {
            const size_t target_decoded =
                decoded_cached > remaining_relief ? (decoded_cached - remaining_relief) : 0;
            const size_t freed_decoded = trim_decoded_u8_cache_to_bytes(target_decoded, true);
            if (freed_decoded > 0) {
                return_freed_heap_to_os();
                LOG_DEBUG("[PipelinedImageLoader] Evicted {:.1f} MiB of decoded uint8 frames under host RAM pressure",
                          static_cast<double>(freed_decoded) / (1024.0 * 1024.0));
                remaining_relief =
                    remaining_relief > freed_decoded ? (remaining_relief - freed_decoded) : 0;
            }
        }
        if (remaining_relief == 0)
            return;
        size_t enqueued = 0;
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
            const size_t cached = jpeg_cache_bytes_.load();
            enqueued = enqueue_lru_spills_locked(cached > remaining_relief ? cached - remaining_relief : 0, true);
        }
        if (enqueued > 0) {
            spill_writer_cv_.notify_one();
            LOG_DEBUG("[PipelinedImageLoader] Queued {:.1f} MiB of cached images for async run spill",
                      static_cast<double>(enqueued) / (1024.0 * 1024.0));
        }
    }

    void PipelinedImageLoader::cleanup_run_spill_directory() {
        if (run_spill_folder_.empty())
            return;
        std::error_code ec;
        lfs::core::native_fs::remove_all(run_spill_folder_, ec);
        if (ec) {
            LOG_WARN("[PipelinedImageLoader] Failed to remove run spill {}: {}",
                     lfs::core::path_to_utf8(run_spill_folder_), ec.message());
        }
        run_spill_folder_.clear();
        std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
        spill_cache_.clear();
        spill_lru_.clear();
        inflight_spills_.clear();
        spill_write_queue_.clear();
        spill_queued_bytes_ = 0;
        spill_cache_bytes_ = 0;
    }

    void PipelinedImageLoader::cleanup_stale_run_spill_directories() {
        remove_stale_run_spill_directories();
    }

    void PipelinedImageLoader::add_output_ready_bytes(const ReadyImage& ready) {
        output_image_bytes_.fetch_add(tensor_reserved_bytes(ready.tensor), std::memory_order_acq_rel);
        if (ready.mask) {
            output_mask_bytes_.fetch_add(tensor_reserved_bytes(*ready.mask), std::memory_order_acq_rel);
        }
        if (ready.depth) {
            output_depth_bytes_.fetch_add(tensor_reserved_bytes(*ready.depth), std::memory_order_acq_rel);
        }
        if (ready.normal) {
            output_normal_bytes_.fetch_add(tensor_reserved_bytes(*ready.normal), std::memory_order_acq_rel);
        }
    }

    void PipelinedImageLoader::release_output_ready_bytes(const ReadyImage& ready) {
        subtract_clamped(output_image_bytes_, tensor_reserved_bytes(ready.tensor));
        if (ready.mask) {
            subtract_clamped(output_mask_bytes_, tensor_reserved_bytes(*ready.mask));
        }
        if (ready.depth) {
            subtract_clamped(output_depth_bytes_, tensor_reserved_bytes(*ready.depth));
        }
        if (ready.normal) {
            subtract_clamped(output_normal_bytes_, tensor_reserved_bytes(*ready.normal));
        }
    }

    void PipelinedImageLoader::publish_image_failure(
        const size_t sequence_id,
        const std::uint64_t loader_generation,
        const std::filesystem::path& path,
        std::string message,
        SidecarTally tally) {
        bool accepted = false;
        {
            std::lock_guard<std::mutex> lock(pending_pairs_mutex_);
            if (auto it = pending_pairs_.find(sequence_id);
                it != pending_pairs_.end() &&
                it->second.loader_generation == loader_generation) {
                erase_pending_pair_locked(it);
                accepted = true;
            }
        }
        if (!accepted) {
            return;
        }

        std::string full_message = "Failed to load training image '" +
                                   lfs::core::path_to_utf8(path) + "': " + std::move(message);
        lfs::Error error = lfs::make_error(lfs::ErrorInit{
            .code = lfs::ErrorCode::DataLoss,
            .domain = lfs::ErrorDomain::IO,
            .user_message = full_message,
            .detail = full_message,
            .detection = LFS_SOURCE_SITE_CURRENT(),
            .fields = lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(path)),
        });

        lfs::core::ErrorReporter::get().report(error, lfs::core::ReportChannel::OwnerLog);
        settle_completion(sequence_id, loader_generation,
                          lfs::Result<ReadyImage>(std::move(error)), tally);
    }

    void PipelinedImageLoader::fail_sidecar_locked(
        const size_t sequence_id,
        const std::uint64_t loader_generation,
        const SidecarKind kind,
        const std::filesystem::path& path,
        std::string message,
        std::unique_lock<std::mutex>& lock) {
        auto it = pending_pairs_.find(sequence_id);
        if (it == pending_pairs_.end() || it->second.loader_generation != loader_generation) {
            return;
        }

        const SidecarPolicy policy = kind == SidecarKind::Mask    ? config_.mask_policy
                                     : kind == SidecarKind::Depth ? config_.depth_policy
                                                                  : config_.normal_policy;
        auto& pair = it->second;
        if (policy == SidecarPolicy::Required) {
            const auto count = [](const bool requested, const bool delivered) {
                return SidecarCount{
                    .requested = requested ? 1u : 0u,
                    .delivered = requested && delivered ? 1u : 0u,
                    .failed = requested && !delivered ? 1u : 0u,
                };
            };
            const SidecarTally tally{
                .mask = count(pair.mask_expected || pair.mask_failed, pair.mask.has_value()),
                .depth = count(pair.depth_expected || pair.depth_failed, pair.depth.has_value()),
                .normal = count(pair.normal_expected || pair.normal_failed, pair.normal.has_value()),
            };
            const auto primary_path = pair.primary_path;
            lock.unlock();
            publish_image_failure(
                sequence_id, loader_generation, primary_path,
                "required sidecar '" + lfs::core::path_to_utf8(path) + "' failed: " +
                    std::move(message),
                tally);
            return;
        }

        switch (kind) {
        case SidecarKind::Mask:
            pair.mask_failed = true;
            pair.mask_expected = false;
            break;
        case SidecarKind::Depth:
            pair.depth_failed = true;
            pair.depth_expected = false;
            break;
        case SidecarKind::Normal:
            pair.normal_failed = true;
            pair.normal_expected = false;
            break;
        }
        try_push_ready_locked(sequence_id, it, lock);
    }

    void PipelinedImageLoader::settle_completion(
        const std::uint64_t sequence_id,
        const std::uint64_t loader_generation,
        lfs::Result<ReadyImage> outcome,
        const SidecarTally tally) {
        bool inserted = false;
        {
            std::lock_guard<std::mutex> lock(ledger_mutex_);
            if (loader_generation != loader_generation_.load(std::memory_order_acquire)) {
                if (outcome) {
                    destroy_sidecar_ready_event(outcome->depth_ready_event);
                    destroy_sidecar_ready_event(outcome->normal_ready_event);
                }
                return;
            }
            if (outcome) {
                add_output_ready_bytes(*outcome);
            }
            const auto [it, did_insert] = ledger_.emplace(
                sequence_id, LoaderCompletion{sequence_id, std::move(outcome), tally});
            inserted = did_insert;
            LFS_DEBUG_ASSERT_MSG(did_insert,
                                 "PipelinedImageLoader settled one sequence more than once");
            if (!did_insert) {
                return;
            }
            if (it->second.outcome) {
                succeeded_sequences_.fetch_add(1, std::memory_order_relaxed);
            } else if (it->second.outcome.error().code() == lfs::ErrorCode::Cancelled) {
                cancelled_sequences_.fetch_add(1, std::memory_order_relaxed);
            } else {
                failed_sequences_.fetch_add(1, std::memory_order_relaxed);
            }
            accumulate_sidecar_tally(tally);
        }
        if (inserted &&
            loader_generation == loader_generation_.load(std::memory_order_acquire)) {
            const auto push_begin = std::chrono::steady_clock::now();
            (void)output_queue_.push(sequence_id);
            output_queue_wait += std::chrono::steady_clock::now() - push_begin;
        }
        ledger_cv_.notify_all();
    }

    void PipelinedImageLoader::accumulate_sidecar_tally(const SidecarTally& tally) {
        const auto add = [](SidecarCount& total, const SidecarCount& delta) {
            total.requested += delta.requested;
            total.delivered += delta.delivered;
            total.failed += delta.failed;
        };
        std::lock_guard<std::mutex> lock(sidecar_tally_mutex_);
        add(sidecar_tally_.mask, tally.mask);
        add(sidecar_tally_.depth, tally.depth);
        add(sidecar_tally_.normal, tally.normal);
    }

    void PipelinedImageLoader::erase_pending_pair_locked(
        PendingPairIterator it) {
        if (it == pending_pairs_.end()) {
            return;
        }

        subtract_clamped(pending_image_bytes_, it->second.image_bytes);
        subtract_clamped(pending_mask_bytes_, it->second.mask_bytes);
        subtract_clamped(pending_depth_bytes_, it->second.depth_bytes);
        subtract_clamped(pending_normal_bytes_, it->second.normal_bytes);
        destroy_sidecar_ready_event(it->second.depth_ready_event);
        destroy_sidecar_ready_event(it->second.normal_ready_event);
        pending_pairs_.erase(it);
    }

    void PipelinedImageLoader::destroy_sidecar_ready_event(cudaEvent_t& event) {
        if (event) {
            log_cuda_error_if_failed(cudaEventDestroy(event), "cudaEventDestroy");
            event = nullptr;
        }
    }

    void PipelinedImageLoader::reconcile_ledger_on_shutdown() {
        {
            std::lock_guard<std::mutex> pairs_lock(pending_pairs_mutex_);
            std::lock_guard<std::mutex> ledger_lock(ledger_mutex_);
            while (!pending_pairs_.empty()) {
                auto it = pending_pairs_.begin();
                const auto sequence_id = it->first;
                if (!ledger_.contains(sequence_id)) {
                    lfs::Error cancelled = lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::Cancelled,
                        .domain = lfs::ErrorDomain::IO,
                        .severity = lfs::Severity::Warning,
                        .detail = "PipelinedImageLoader shut down before this request completed",
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    });
                    ledger_.emplace(
                        sequence_id,
                        LoaderCompletion{sequence_id,
                                         lfs::Result<ReadyImage>(std::move(cancelled)),
                                         {}});
                }
                erase_pending_pair_locked(it);
            }
        }

        {
            std::lock_guard<std::mutex> lock(ledger_mutex_);
            for (auto& [sequence_id, completion] : ledger_) {
                (void)sequence_id;
                if (completion.outcome) {
                    release_output_ready_bytes(*completion.outcome);
                    destroy_sidecar_ready_event(completion.outcome->depth_ready_event);
                    destroy_sidecar_ready_event(completion.outcome->normal_ready_event);
                }
            }
            ledger_.clear();
        }
        output_queue_.clear();

        const std::uint64_t accepted = accepted_sequences_.load(std::memory_order_relaxed);
        const std::uint64_t succeeded = succeeded_sequences_.load(std::memory_order_relaxed);
        const std::uint64_t failed = failed_sequences_.load(std::memory_order_relaxed);
        const std::uint64_t previously_cancelled =
            cancelled_sequences_.load(std::memory_order_relaxed);
        const std::uint64_t unresolved =
            accepted > succeeded + failed + previously_cancelled
                ? accepted - succeeded - failed - previously_cancelled
                : 0;
        if (unresolved > 0) {
            cancelled_sequences_.fetch_add(unresolved, std::memory_order_relaxed);
        }
        [[maybe_unused]] const std::uint64_t cancelled =
            cancelled_sequences_.load(std::memory_order_relaxed);
        LFS_DEBUG_ASSERT_MSG(accepted == succeeded + failed + cancelled,
                             "PipelinedImageLoader shutdown: accepted != succeeded+failed+cancelled");
    }

    void PipelinedImageLoader::reset_pipeline_gpu_bytes() {
        output_image_bytes_.store(0, std::memory_order_release);
        output_mask_bytes_.store(0, std::memory_order_release);
        output_depth_bytes_.store(0, std::memory_order_release);
        output_normal_bytes_.store(0, std::memory_order_release);
        pending_image_bytes_.store(0, std::memory_order_release);
        pending_mask_bytes_.store(0, std::memory_order_release);
        pending_depth_bytes_.store(0, std::memory_order_release);
        pending_normal_bytes_.store(0, std::memory_order_release);
    }

    void PipelinedImageLoader::try_push_ready_locked(
        const size_t sequence_id,
        PendingPairIterator it,
        std::unique_lock<std::mutex>& pending_lock) {
        auto& pair = it->second;
        const bool image_ready = pair.image.has_value();
        const bool mask_has_value = pair.mask.has_value();
        const bool depth_has_value = pair.depth.has_value();
        const bool normal_has_value = pair.normal.has_value();
        const bool mask_ready = !pair.mask_expected || mask_has_value;
        const bool depth_ready = !pair.depth_expected || depth_has_value;
        const bool normal_ready = !pair.normal_expected || normal_has_value;

        if (!image_ready || !mask_ready || !depth_ready || !normal_ready) {
            return;
        }

        ReadyImage ready{
            .sequence_id = sequence_id,
            .tensor = std::move(*pair.image),
            .mask = mask_has_value ? std::optional(std::move(*pair.mask)) : std::nullopt,
            .stream = pair.stream,
            .depth = depth_has_value ? std::optional(std::move(*pair.depth)) : std::nullopt,
            .normal = normal_has_value ? std::optional(std::move(*pair.normal)) : std::nullopt,
            .depth_ready_event = pair.depth_ready_event,
            .normal_ready_event = pair.normal_ready_event,
            .decoded_frame_leases = std::move(pair.decoded_frame_leases),
            .error = {},
            .prior_target_width = pair.prior_target_width,
            .prior_target_height = pair.prior_target_height,
            .depth_own_size = pair.depth_own_size,
            .normal_own_size = pair.normal_own_size,
            .depth_failed = pair.depth_failed,
            .normal_failed = pair.normal_failed,
        };
        pair.depth_ready_event = nullptr;
        pair.normal_ready_event = nullptr;
        const auto loader_generation = pair.loader_generation;
        const SidecarTally tally{
            .mask = {.requested = (pair.mask_expected || pair.mask_failed) ? 1u : 0u,
                     .delivered = mask_has_value ? 1u : 0u,
                     .failed = pair.mask_failed ? 1u : 0u},
            .depth = {.requested = (pair.depth_expected || pair.depth_failed) ? 1u : 0u,
                      .delivered = depth_has_value ? 1u : 0u,
                      .failed = pair.depth_failed ? 1u : 0u},
            .normal = {.requested = (pair.normal_expected || pair.normal_failed) ? 1u : 0u,
                       .delivered = normal_has_value ? 1u : 0u,
                       .failed = pair.normal_failed ? 1u : 0u},
        };
        erase_pending_pair_locked(it);
        pending_lock.unlock();

        const auto failed_sidecars = tally.mask.failed + tally.depth.failed + tally.normal.failed;
        if (failed_sidecars > 0) {
            const std::string detail =
                "PipelinedImageLoader optional sidecar degradation: mask_failed=" +
                std::to_string(tally.mask.failed) + " depth_failed=" +
                std::to_string(tally.depth.failed) + " normal_failed=" +
                std::to_string(tally.normal.failed);
            const lfs::Error degradation = lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::DataLoss,
                .domain = lfs::ErrorDomain::IO,
                .severity = lfs::Severity::Warning,
                .user_message = "Training image loaded without one or more optional sidecars",
                .detail = detail,
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = lfs::SmallFields{}.add(
                    "sequence", static_cast<std::uint64_t>(sequence_id)),
            });
            lfs::core::ErrorReporter::get().report(
                degradation, lfs::core::ReportChannel::OwnerLog);
        }

        // Counted before the image is handed out, so a consumer that has it reads it in the stats.
        {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            ++stats_.total_images_loaded;
            if (mask_has_value) {
                ++stats_.masks_loaded;
            }
            if (depth_has_value) {
                ++stats_.depths_loaded;
            }
            if (normal_has_value) {
                ++stats_.normals_loaded;
            }
        }

        settle_completion(sequence_id, loader_generation,
                          lfs::Result<ReadyImage>(std::move(ready)), tally);
    }

    void PipelinedImageLoader::try_complete_pair(
        size_t sequence_id,
        const std::uint64_t loader_generation,
        std::optional<lfs::core::Tensor> image,
        std::optional<lfs::core::Tensor> mask,
        cudaStream_t stream,
        std::optional<lfs::core::Tensor> depth,
        std::optional<lfs::core::Tensor> normal,
        cudaEvent_t sidecar_ready_event,
        std::shared_ptr<void> decoded_frame_lease) {

        std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
        auto it = pending_pairs_.find(sequence_id);
        if (it == pending_pairs_.end() || it->second.loader_generation != loader_generation) {
            destroy_sidecar_ready_event(sidecar_ready_event);
            return;
        }
        auto& pair = it->second;

        if (decoded_frame_lease) {
            pair.decoded_frame_leases.push_back(std::move(decoded_frame_lease));
        }

        if (image) {
            subtract_clamped(pending_image_bytes_, pair.image_bytes);
            pair.image = std::move(*image);
            pair.image_bytes = tensor_reserved_bytes(*pair.image);
            pending_image_bytes_.fetch_add(pair.image_bytes, std::memory_order_acq_rel);
        }
        if (mask) {
            subtract_clamped(pending_mask_bytes_, pair.mask_bytes);
            pair.mask = std::move(*mask);
            pair.mask_bytes = tensor_reserved_bytes(*pair.mask);
            pending_mask_bytes_.fetch_add(pair.mask_bytes, std::memory_order_acq_rel);
        }
        if (depth) {
            subtract_clamped(pending_depth_bytes_, pair.depth_bytes);
            pair.depth = std::move(*depth);
            pair.depth_bytes = tensor_reserved_bytes(*pair.depth);
            pending_depth_bytes_.fetch_add(pair.depth_bytes, std::memory_order_acq_rel);
        }
        if (normal) {
            subtract_clamped(pending_normal_bytes_, pair.normal_bytes);
            pair.normal = std::move(*normal);
            pair.normal_bytes = tensor_reserved_bytes(*pair.normal);
            pending_normal_bytes_.fetch_add(pair.normal_bytes, std::memory_order_acq_rel);
        }
        if (stream)
            pair.stream = stream;
        if (sidecar_ready_event) {
            CUevent_st*& slot = depth ? pair.depth_ready_event : pair.normal_ready_event;
            if (slot) {
                log_cuda_error_if_failed(cudaEventDestroy(slot), "cudaEventDestroy");
            }
            slot = sidecar_ready_event;
        }

        try_push_ready_locked(sequence_id, it, lock);
    }

    void PipelinedImageLoader::prefetch_thread_func() {
        while (running_) {
            ImageRequest request;
            try {
                request = prefetch_queue_.pop();
            } catch (const std::runtime_error&) {
                break;
            }

            auto fail_image_request = [&](std::string message) {
                publish_image_failure(request.sequence_id, request.loader_generation,
                                      request.path, std::move(message));
            };

            auto enqueue_depth_request = [&] {
                if (!request.depth_path) {
                    return;
                }
                PrefetchedImage depth_result;
                depth_result.sequence_id = request.sequence_id;
                depth_result.loader_generation = request.loader_generation;
                depth_result.path = *request.depth_path;
                depth_result.params = request.params;
                depth_result.is_depth = true;
                depth_result.needs_processing = true;
                depth_result.undistort = request.undistort;
                depth_result.aux_target_width = request.aux_target_width;
                depth_result.aux_target_height = request.aux_target_height;
                depth_result.prior_own_size = request.depth_own_size && !request.undistort;
                depth_result.skip_sidecar_cache = request.skip_sidecar_cache;
                depth_result.cache_key = make_sidecar_key(depth_result, SidecarCacheFormat::Depth);
                const bool gpu_decode = use_nvcodec();
                if (auto cached = (gpu_decode && !depth_result.skip_sidecar_cache)
                                      ? load_cached_jpeg_blob(depth_result.cache_key, depth_result.params)
                                      : nullptr) {
                    depth_result.jpeg_data = std::move(cached);
                    depth_result.is_cache_hit = true;
                    hot_sidecar_queue_.push(std::move(depth_result));
                    if (decoded_frame_ring_)
                        decoded_frame_ring_->wake_waiters();
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.hot_path_hits;
                    return;
                }
                if (!jpeg2k_cache_available_.load(std::memory_order_relaxed)) {
                    cold_queue_.push(std::move(depth_result));
                    return;
                }
                if (!is_regular_file_no_throw(*request.depth_path)) {
                    LOG_DEBUG("[PipelinedImageLoader] Skipping missing depth {}", lfs::core::path_to_utf8(*request.depth_path));
                    std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                    fail_sidecar_locked(request.sequence_id, request.loader_generation,
                                        SidecarKind::Depth,
                                        *request.depth_path, "file does not exist or is not a regular file", lock);
                    return;
                }
                cold_queue_.push(std::move(depth_result));
            };

            auto enqueue_normal_request = [&] {
                if (!request.normal_path) {
                    return;
                }
                PrefetchedImage normal_result;
                normal_result.sequence_id = request.sequence_id;
                normal_result.loader_generation = request.loader_generation;
                normal_result.path = *request.normal_path;
                normal_result.params = request.params;
                normal_result.is_normal = true;
                normal_result.normal_flip_yz = request.normal_flip_yz;
                normal_result.normal_srgb = request.normal_srgb;
                normal_result.normal_transform_world_to_camera = request.normal_transform_world_to_camera;
                normal_result.normal_world_to_camera = request.normal_world_to_camera;
                normal_result.needs_processing = true;
                normal_result.undistort = request.undistort;
                normal_result.aux_target_width = request.aux_target_width;
                normal_result.aux_target_height = request.aux_target_height;
                normal_result.prior_own_size = request.normal_own_size && !request.undistort;
                normal_result.skip_sidecar_cache = request.skip_sidecar_cache;
                normal_result.cache_key = make_sidecar_key(normal_result, SidecarCacheFormat::Normal);
                const bool gpu_decode = use_nvcodec();
                if (auto cached = (gpu_decode && !normal_result.skip_sidecar_cache)
                                      ? load_cached_jpeg_blob(normal_result.cache_key, normal_result.params)
                                      : nullptr) {
                    normal_result.jpeg_data = std::move(cached);
                    normal_result.is_cache_hit = true;
                    hot_sidecar_queue_.push(std::move(normal_result));
                    if (decoded_frame_ring_)
                        decoded_frame_ring_->wake_waiters();
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.hot_path_hits;
                    return;
                }
                if (!jpeg2k_cache_available_.load(std::memory_order_relaxed)) {
                    cold_queue_.push(std::move(normal_result));
                    return;
                }
                if (!is_regular_file_no_throw(*request.normal_path)) {
                    LOG_DEBUG("[PipelinedImageLoader] Skipping missing normal {}", lfs::core::path_to_utf8(*request.normal_path));
                    std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                    fail_sidecar_locked(request.sequence_id, request.loader_generation,
                                        SidecarKind::Normal,
                                        *request.normal_path, "file does not exist or is not a regular file", lock);
                    return;
                }
                cold_queue_.push(std::move(normal_result));
            };

            if (!is_regular_file_no_throw(request.path)) {
                LOG_DEBUG("[PipelinedImageLoader] Skipping missing image {}", lfs::core::path_to_utf8(request.path));
                fail_image_request("file does not exist or is not a regular file");
                continue;
            }

            auto rgb_key = make_cache_key(request.path, request.params);
            const std::filesystem::path* missing_rgb_extra = nullptr;
            std::optional<std::string> primary_mask_version;
            std::vector<std::string> extra_mask_versions;
            if (request.mask_path)
                primary_mask_version = mask_file_version_token(*request.mask_path);
            extra_mask_versions.reserve(request.extra_mask_paths.size());
            for (const auto& extra : request.extra_mask_paths) {
                if (auto tok = mask_file_version_token(extra)) {
                    extra_mask_versions.push_back(std::move(*tok));
                } else {
                    if (!missing_rgb_extra)
                        missing_rgb_extra = &extra;
                    extra_mask_versions.push_back(lfs::core::path_to_utf8(extra));
                }
            }
            if (request.fill_masked_rgb && (request.mask_path || request.rgb_mask || request.extract_alpha_as_mask)) {
                const auto& policy = request.extract_alpha_as_mask ? request.alpha_mask_params : request.mask_params;
                rgb_key += "_maskfill_" + std::to_string(std::bit_cast<uint32_t>(policy.threshold)) +
                           (policy.invert ? "_inv" : "_normal") + (request.mask_keep_high_band ? "_high" : "_weighted");
                if (policy.sampling == lfs::core::MaskSampling::ThreeClass)
                    rgb_key += "_s" + std::to_string(static_cast<int>(policy.sampling));
                if (request.extract_alpha_as_mask)
                    rgb_key += "_alpha";
                else if (request.rgb_mask)
                    rgb_key += "_memory_" + std::to_string(request.rgb_mask_revision) +
                               "_" + std::to_string(reinterpret_cast<std::uintptr_t>(request.rgb_mask->data_ptr()));
                else
                    rgb_key += "_sidecar_" + (primary_mask_version ? *primary_mask_version : lfs::core::path_to_utf8(*request.mask_path));
                for (const auto& tok : extra_mask_versions) {
                    rgb_key += "_extra_" + tok;
                }
            }
            if (request.fill_masked_rgb && missing_rgb_extra) {
                fail_image_request(std::format(
                    "Camera mask file does not exist or is not a regular file: '{}'",
                    lfs::core::path_to_utf8(*missing_rgb_extra)));
                continue;
            }
            if (request.extract_alpha_as_mask) {
                const auto alpha_key = make_mask_cache_key(
                                           request.path, request.params, request.alpha_mask_params.sampling) +
                                       (request.alpha_is_transparency ? "_transparency" : "");
                const bool gpu_decode = use_nvcodec();
                const bool decoded_eligible = gpu_decode && is_decoded_u8_cache_eligible(request.params);
                auto cached_decoded_rgb =
                    decoded_eligible ? load_cached_decoded_u8(rgb_key, request.params) : nullptr;
                auto cached_rgb =
                    (gpu_decode && !cached_decoded_rgb) ? load_cached_jpeg_blob(rgb_key, request.params) : nullptr;
                auto cached_alpha = gpu_decode ? load_cached_jpeg_blob(alpha_key, request.params) : nullptr;

                if ((cached_decoded_rgb || cached_rgb) && cached_alpha) {
                    const bool used_decoded_u8 = static_cast<bool>(cached_decoded_rgb);
                    PrefetchedImage img_item;
                    img_item.sequence_id = request.sequence_id;
                    img_item.loader_generation = request.loader_generation;
                    img_item.path = request.path;
                    img_item.params = request.params;
                    img_item.cache_key = rgb_key;
                    img_item.decoded_u8 = std::move(cached_decoded_rgb);
                    img_item.jpeg_data = std::move(cached_rgb);
                    img_item.is_cache_hit = true;
                    hot_queue_.push(std::move(img_item));

                    PrefetchedImage mask_item;
                    mask_item.sequence_id = request.sequence_id;
                    mask_item.loader_generation = request.loader_generation;
                    mask_item.path = request.path;
                    mask_item.params = request.params;
                    mask_item.cache_key = alpha_key;
                    mask_item.jpeg_data = cached_alpha;
                    mask_item.is_mask = true;
                    mask_item.is_embedded_alpha = true;
                    mask_item.mask_params = request.alpha_mask_params;
                    mask_item.alpha_mask_params = request.alpha_mask_params;
                    mask_item.alpha_is_transparency = request.alpha_is_transparency;
                    mask_item.undistort = request.undistort;
                    mask_item.is_cache_hit = true;
                    hot_sidecar_queue_.push(std::move(mask_item));
                    if (decoded_frame_ring_)
                        decoded_frame_ring_->wake_waiters();

                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.hot_path_hits;
                    if (used_decoded_u8) {
                        ++stats_.decoded_u8_cache_hits;
                    } else if (decoded_eligible) {
                        ++stats_.decoded_u8_cache_misses;
                    }
                } else {
                    PrefetchedImage result;
                    result.sequence_id = request.sequence_id;
                    result.loader_generation = request.loader_generation;
                    result.path = request.path;
                    result.params = request.params;
                    result.cache_key = rgb_key;
                    result.alpha_as_mask = true;
                    result.alpha_is_transparency = request.alpha_is_transparency;
                    result.alpha_mask_params = request.alpha_mask_params;
                    result.fill_masked_rgb = request.fill_masked_rgb;
                    result.mask_keep_high_band = request.mask_keep_high_band;
                    result.needs_processing = true;
                    result.undistort = request.undistort;

                    cold_queue_.push(std::move(result));
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.cold_path_misses;
                    if (decoded_eligible) {
                        ++stats_.decoded_u8_cache_misses;
                    }
                }
                enqueue_depth_request();
                enqueue_normal_request();
                continue;
            }

            PrefetchedImage result;
            result.sequence_id = request.sequence_id;
            result.loader_generation = request.loader_generation;
            result.path = request.path;
            result.params = request.params;
            result.cache_key = rgb_key;
            result.fill_masked_rgb = request.fill_masked_rgb;
            result.mask_keep_high_band = request.mask_keep_high_band;
            result.rgb_mask_path = request.mask_path && is_regular_file_no_throw(*request.mask_path)
                                       ? request.mask_path
                                       : std::nullopt;
            result.rgb_mask = request.rgb_mask;
            result.extra_mask_paths = request.extra_mask_paths;
            result.mask_params = request.mask_params;
            result.is_mask = false;
            result.undistort = request.undistort;

            std::optional<PrefetchedImage> cold_rgb;
            const bool gpu_decode = use_nvcodec();
            try {
                const bool needs_requested_processing = load_params_need_processing(request.params);
                // Only the GPU decode thread drains the hot queue; without it every image decodes on the CPU.
                const bool decoded_eligible = gpu_decode && is_decoded_u8_cache_eligible(request.params);
                auto cached_decoded =
                    decoded_eligible ? load_cached_decoded_u8(result.cache_key, request.params) : nullptr;
                if (cached_decoded) {
                    result.decoded_u8 = std::move(cached_decoded);
                    result.is_cache_hit = true;
                    result.needs_processing = false;
                    hot_queue_.push(std::move(result));
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.hot_path_hits;
                    ++stats_.decoded_u8_cache_hits;
                } else if (auto cached = gpu_decode ? load_cached_jpeg_blob(result.cache_key, result.params) : nullptr) {
                    result.jpeg_data = std::move(cached);
                    result.is_cache_hit = true;
                    result.needs_processing = false;
                    hot_queue_.push(std::move(result));
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.hot_path_hits;
                    if (decoded_eligible)
                        ++stats_.decoded_u8_cache_misses;
                } else if (!gpu_decode) {
                    result.is_cache_hit = false;
                    result.needs_processing = true;
                    if (result.fill_masked_rgb && result.rgb_mask_path && !result.rgb_mask)
                        cold_rgb = std::move(result);
                    else
                        cold_queue_.push(std::move(result));
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.cold_path_misses;
                } else {
                    if (decoded_eligible) {
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.decoded_u8_cache_misses;
                    }
                    // Keep the original encoded stream under one key across
                    // all views. Reuse the cold processing path for masked fills.
                    const bool use_source = request.params.undistort && !request.params.skip_blob_cache && derived_budget_ == 0;
                    const auto source_key = use_source ? lfs::core::path_to_utf8(request.path) + ":source" : std::string{};
                    if (use_source)
                        result.jpeg_data = get_from_jpeg_cache(source_key);
                    if (!result.jpeg_data)
                        result.raw_bytes = read_file(request.path);
                    result.is_original_jpeg = result.jpeg_data || is_jpeg_data(result.raw_bytes);
                    result.is_cache_hit = false;

                    {
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        stats_.total_bytes_read += result.raw_bytes.size();
                    }

                    if (use_source && result.is_original_jpeg && !result.jpeg_data) {
                        result.jpeg_data = std::make_shared<std::vector<uint8_t>>(std::move(result.raw_bytes));
                        put_in_jpeg_cache(source_key, result.jpeg_data);
                    }
                    // A masked fill changes pixels, so it always takes the cold path.
                    const bool fills_rgb = result.fill_masked_rgb && (result.rgb_mask_path || result.rgb_mask);
                    const bool unchanged = !needs_requested_processing ||
                                           (!decodes_16bit(request.params) &&
                                            jpeg_needs_only_decode(result.raw_bytes, request.params));
                    if (result.is_original_jpeg && !fills_rgb && unchanged) {
                        // An unchanged JPEG is already a usable encoded cache
                        // entry. Avoid a decode/re-encode and its quality loss.
                        auto data = std::make_shared<std::vector<uint8_t>>(std::move(result.raw_bytes));
                        if (!result.params.skip_blob_cache)
                            put_in_jpeg_cache(result.cache_key, data);
                        result.jpeg_data = std::move(data);
                        result.needs_processing = false;
                        result.is_cache_hit = !result.params.skip_blob_cache;
                        hot_queue_.push(std::move(result));
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.hot_path_hits;
                    } else {
                        if (!result.is_original_jpeg) {
                            // CPU decode reads directly from path; do not retain unused file bytes in cold_queue_.
                            std::vector<uint8_t>().swap(result.raw_bytes);
                        }
                        result.needs_processing = true;
                        if (result.fill_masked_rgb && result.rgb_mask_path && !result.rgb_mask)
                            cold_rgb = std::move(result);
                        else
                            cold_queue_.push(std::move(result));
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.cold_path_misses;
                    }
                }
            } catch (const std::exception& e) {
                LOG_ERROR("[PipelinedImageLoader] Prefetch error {}: {}", lfs::core::path_to_utf8(request.path), e.what());
                fail_image_request(e.what());
                continue; // Skip auxiliary image processing if image failed
            }

            if (request.mask_path) {
                PrefetchedImage mask_result;
                mask_result.sequence_id = request.sequence_id;
                mask_result.loader_generation = request.loader_generation;
                mask_result.path = *request.mask_path;
                mask_result.params = request.params;
                mask_result.cache_key = make_mask_cache_key(
                    *request.mask_path, request.params, request.mask_params.sampling);
                if (primary_mask_version)
                    mask_result.cache_key += "_v_" + *primary_mask_version;
                if (!request.extra_mask_paths.empty()) {
                    for (const auto& tok : extra_mask_versions) {
                        mask_result.cache_key += "_extra_" + tok;
                    }
                    if (request.mask_params.invert)
                        mask_result.cache_key += "_inv";
                }
                mask_result.is_mask = true;
                mask_result.mask_params = request.mask_params;
                mask_result.extra_mask_paths = request.extra_mask_paths;
                mask_result.undistort = request.undistort;

                try {
                    if (missing_rgb_extra) {
                        LOG_DEBUG("[PipelinedImageLoader] Skipping missing extra mask {}",
                                  lfs::core::path_to_utf8(*missing_rgb_extra));
                        std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                        fail_sidecar_locked(request.sequence_id, request.loader_generation,
                                            SidecarKind::Mask, *missing_rgb_extra,
                                            "file does not exist or is not a regular file", lock);
                    } else if (!primary_mask_version) {
                        LOG_DEBUG("[PipelinedImageLoader] Skipping missing mask {}", lfs::core::path_to_utf8(*request.mask_path));
                        std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                        fail_sidecar_locked(request.sequence_id, request.loader_generation,
                                            SidecarKind::Mask, *request.mask_path,
                                            "file does not exist or is not a regular file", lock);
                    } else if (auto cached = gpu_decode ? load_cached_jpeg_blob(mask_result.cache_key, mask_result.params) : nullptr) {
                        mask_result.jpeg_data = cached;
                        mask_result.is_cache_hit = true;
                        hot_sidecar_queue_.push(std::move(mask_result));
                        if (decoded_frame_ring_)
                            decoded_frame_ring_->wake_waiters();
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.mask_cache_hits;
                    } else {
                        if (gpu_decode) {
                            auto mask_ext = lfs::core::path_to_utf8(request.mask_path->extension());
                            std::transform(mask_ext.begin(), mask_ext.end(), mask_ext.begin(), [](unsigned char ch) {
                                return static_cast<char>(std::tolower(ch));
                            });
                            if (mask_ext != ".tif" && mask_ext != ".tiff") {
                                mask_result.cpu_decode = is_png_or_webp_file(*request.mask_path);
                            }
                            if (mask_ext != ".tif" && mask_ext != ".tiff" && !mask_result.cpu_decode) {
                                mask_result.raw_bytes = read_file(*request.mask_path);
                                mask_result.is_original_jpeg = is_jpeg_data(mask_result.raw_bytes);
                                std::lock_guard<std::mutex> lock(stats_mutex_);
                                stats_.total_bytes_read += mask_result.raw_bytes.size();
                            }
                        }
                        mask_result.is_cache_hit = false;

                        mask_result.needs_processing = true;
                        if (cold_rgb && cold_rgb->fill_masked_rgb && cold_rgb->rgb_mask_path) {
                            auto source = std::make_shared<std::promise<lfs::core::Tensor>>();
                            cold_rgb->rgb_mask_source = source->get_future().share();
                            mask_result.mask_source_promise = std::move(source);
                        }
                        cold_queue_.push(std::move(mask_result));
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.mask_cache_misses;
                    }
                } catch (const std::exception& e) {
                    LOG_WARN("[PipelinedImageLoader] Mask prefetch error {}: {} - continuing without mask",
                             lfs::core::path_to_utf8(*request.mask_path), e.what());
                    std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                    fail_sidecar_locked(request.sequence_id, request.loader_generation,
                                        SidecarKind::Mask, *request.mask_path, e.what(), lock);
                }
            }

            if (cold_rgb)
                cold_queue_.push(std::move(*cold_rgb));

            enqueue_depth_request();
            enqueue_normal_request();
        }
    }

    void PipelinedImageLoader::gpu_batch_decode_thread_func() {
        LFS_VRAM_SCOPE("io.image_loader");
        // Tensor ops on this thread (decode targets, format conversion) home
        // onto the decode stream so they order with the explicit-stream kernels.
        const lfs::core::CUDAStreamGuard stream_guard(decode_stream_);
        std::vector<PrefetchedImage> batch;
        batch.reserve(config_.jpeg_batch_size);

        auto decode_sidecar_item = [&](PrefetchedImage& item,
                                       std::shared_ptr<NvCodecImageLoader>& nvcodec_cache) {
            const auto route_to_cold_or_fail = [&](PrefetchedImage&& fallback_item,
                                                   const std::string& reason) {
                if (config_.cold_process_threads == 0) {
                    std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                    const auto kind = fallback_item.is_mask    ? SidecarKind::Mask
                                      : fallback_item.is_depth ? SidecarKind::Depth
                                                               : SidecarKind::Normal;
                    fail_sidecar_locked(fallback_item.sequence_id, fallback_item.loader_generation,
                                        kind, fallback_item.path, reason, lock);
                    return;
                }
                fallback_item.params.cuda_stream = nullptr;
                cold_queue_.push(std::move(fallback_item));
            };
            try {
                if (!nvcodec_cache && use_nvcodec()) {
                    nvcodec_cache = acquire_nvcodec_loader(config_.decoder_pool_size);
                }
                if (!nvcodec_cache) {
                    route_to_cold_or_fail(std::move(item), "GPU decoder unavailable for sidecar");
                    return;
                }
                item.params.cuda_stream = decode_stream_;
                if (item.is_depth || item.is_normal) {
                    auto sidecar = decode_cached_sidecar(*nvcodec_cache, item, decode_stream_);
                    if (!sidecar.is_valid() || sidecar.numel() == 0) {
                        LOG_WARN("[PipelinedImageLoader] GPU sidecar decode failed for {}",
                                 lfs::core::path_to_utf8(item.path));
                        throw std::runtime_error("Invalid sidecar tensor");
                    }
                    auto ready_event = record_sidecar_ready_event(decode_stream_);
                    if (item.is_depth) {
                        try_complete_pair(item.sequence_id, item.loader_generation,
                                          std::nullopt, std::nullopt, nullptr,
                                          std::move(sidecar), std::nullopt, ready_event);
                    } else {
                        try_complete_pair(item.sequence_id, item.loader_generation,
                                          std::nullopt, std::nullopt, nullptr,
                                          std::nullopt, std::move(sidecar), ready_event);
                    }
                } else if (item.is_mask) {
                    if (!item.jpeg_data) {
                        throw std::runtime_error("Missing cached mask payload");
                    }
                    lfs::core::Tensor mask_tensor;
                    const auto& bytes = *item.jpeg_data;
                    const bool is_jpeg2k = bytes.size() >= 2 && bytes[0] == 0xff && bytes[1] == 0x4f;
                    if (is_jpeg2k) {
                        mask_tensor = nvcodec_cache->decode_jpeg2k_16bit_from_memory_gpu(
                            bytes, decode_stream_, false, true, !item.alpha_is_transparency);
                    } else {
                        mask_tensor = nvcodec_cache->load_image_from_memory_gpu(
                            bytes, 1, 0, decode_stream_, DecodeFormat::Mask);
                    }
                    if (!mask_tensor.is_valid() || mask_tensor.numel() == 0) {
                        LOG_WARN("[PipelinedImageLoader] GPU mask decode failed for {}",
                                 lfs::core::path_to_utf8(item.path));
                        throw std::runtime_error("Invalid mask tensor");
                    }
                    if (mask_tensor.dtype() == lfs::core::DataType::UInt8)
                        mask_tensor = lfs::core::cuda::normalize_mask_bytes(mask_tensor);
                    if (item.mask_params.invert)
                        mask_tensor = mask_tensor * -1.0f + 1.0f;
                    mask_tensor = finish_mask(mask_tensor, item.mask_params.threshold);
                    try_complete_pair(item.sequence_id, item.loader_generation,
                                      std::nullopt, std::move(mask_tensor), nullptr);
                }
            } catch (...) {
                const auto message =
                    describe_current_exception("non-standard nvImageCodec exception");
                if (item.is_cache_hit) {
                    const char* kind = item.is_depth    ? "depth sidecar"
                                       : item.is_normal ? "normal sidecar"
                                                        : "mask";
                    LOG_WARN("[PipelinedImageLoader] Cached {} decode failed for {}; "
                             "evicting cache entry and reprocessing: {}",
                             kind,
                             lfs::core::path_to_utf8(item.path),
                             message);
                    invalidate_cache_entry(item.cache_key);
                }
                item.is_cache_hit = false;
                item.needs_processing = true;
                if (item.raw_bytes.empty() && !item.is_embedded_alpha) {
                    try {
                        item.raw_bytes = read_file(item.path);
                    } catch (...) {
                        const auto failure_message = describe_current_exception(
                            "failed to read sidecar for decoder fallback");
                        std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                        const auto kind = item.is_mask    ? SidecarKind::Mask
                                          : item.is_depth ? SidecarKind::Depth
                                                          : SidecarKind::Normal;
                        fail_sidecar_locked(item.sequence_id, item.loader_generation,
                                            kind, item.path, failure_message, lock);
                        return;
                    }
                }
                route_to_cold_or_fail(std::move(item), message);
            }
        };

        auto drain_hot_sidecars = [&]() -> bool {
            bool drained = false;
            std::shared_ptr<NvCodecImageLoader> nvcodec_cache;
            while (running_) {
                auto sidecar = hot_sidecar_queue_.try_pop();
                if (!sidecar)
                    break;
                drained = true;
                decode_sidecar_item(*sidecar, nvcodec_cache);
            }
            return drained;
        };

        auto acquire_ring_leases = [&](const size_t requested) {
            while (running_) {
                drain_hot_sidecars();
                auto leases = decoded_frame_ring_->try_acquire_batch_for(
                    requested, std::chrono::milliseconds{5});
                if (!leases.empty() || decoded_frame_ring_->cancelled()) {
                    return leases;
                }
            }
            return std::vector<std::shared_ptr<DecodedFrameRing::Lease>>{};
        };

        while (running_) {
            batch.clear();
            drain_hot_sidecars();
            const auto deadline = std::chrono::steady_clock::now() + config_.batch_collect_timeout;

            try {
                const auto wait_timeout = std::min(config_.output_wait_timeout, std::chrono::milliseconds{5});
                auto first = hot_queue_.try_pop_for(wait_timeout);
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
                    auto leases = acquire_ring_leases(decoded_u8_batch_indices.size());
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
                        CUevent_st* event = nullptr;
                        bool active = false;
                    };
                    std::array<PendingPinnedUpload, PINNED_STAGING_SLOTS> pending{};

                    auto drain_slot = [&](PendingPinnedUpload& slot_state) {
                        if (!slot_state.active)
                            return;
                        const cudaError_t wait_err =
                            slot_state.event
                                ? cudaEventSynchronize(slot_state.event)
                                : (decode_stream_ ? cudaStreamSynchronize(decode_stream_)
                                                  : cudaStreamSynchronize(nullptr));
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
                                          std::move(done_tensor), std::nullopt, nullptr, std::nullopt,
                                          std::nullopt, nullptr, std::move(done_lease));
                        decoded_as_pair[done_idx] = true;
                    };

                    try {
                        for (size_t j = 0; j < decoded_u8_batch_indices.size(); ++j) {
                            const size_t slot_idx = j % PINNED_STAGING_SLOTS;
                            drain_slot(pending[slot_idx]);

                            const size_t index = decoded_u8_batch_indices[j];
                            const DecodedU8Frame& frame = *batch[index].decoded_u8;
                            const lfs::core::TensorShape dst_shape = frame.shape();
                            lfs::core::Tensor gpu_tensor;
                            if (leases[j]->storage.is_valid() &&
                                leases[j]->storage.shape() == dst_shape &&
                                leases[j]->storage.device() == lfs::core::Device::CUDA &&
                                leases[j]->storage.dtype() == lfs::core::DataType::UInt8) {
                                gpu_tensor = leases[j]->storage;
                            } else {
                                gpu_tensor = lfs::core::Tensor::empty_exact(dst_shape, lfs::core::DataType::UInt8);
                                leases[j]->storage = gpu_tensor;
                            }
                            if (decode_stream_) {
                                gpu_tensor.set_stream(decode_stream_);
                            }

                            auto& staging_slot = decode_pinned_staging_[slot_idx];
                            void* const staging = ensure_pinned_staging_slot(staging_slot, frame.bytes());
                            if (staging) {
                                std::memcpy(staging, frame.pixels.get(), frame.bytes());
                                const cudaError_t copy_err = cudaMemcpyAsync(
                                    gpu_tensor.data_ptr(), staging, frame.bytes(),
                                    cudaMemcpyHostToDevice, decode_stream_);
                                if (copy_err != cudaSuccess) {
                                    throw std::runtime_error(
                                        std::string("Pinned H2D copy failed: ") + cudaGetErrorString(copy_err));
                                }
                                CUevent_st* recorded_event = nullptr;
                                if (staging_slot.ready_event) {
                                    const cudaError_t rec_err =
                                        cudaEventRecord(staging_slot.ready_event, decode_stream_);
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
                                copy_decoded_u8_frame(frame, gpu_tensor, decode_stream_);
                                std::shared_ptr<void> lease = leases[j];
                                try_complete_pair(batch[index].sequence_id, batch[index].loader_generation,
                                                  std::move(gpu_tensor), std::nullopt, nullptr, std::nullopt,
                                                  std::nullopt, nullptr, std::move(lease));
                                decoded_as_pair[index] = true;
                            }
                        }

                        const size_t total_uploaded = decoded_u8_batch_indices.size();
                        const size_t first_tail =
                            total_uploaded >= PINNED_STAGING_SLOTS ? (total_uploaded - PINNED_STAGING_SLOTS) : 0;
                        for (size_t j = first_tail; j < total_uploaded; ++j) {
                            drain_slot(pending[j % PINNED_STAGING_SLOTS]);
                        }
                    } catch (...) {
                        // Ensure any in-flight pinned DMA completes before unwinding leases/tensors.
                        log_cuda_error_if_failed(
                            decode_stream_ ? cudaStreamSynchronize(decode_stream_)
                                           : cudaStreamSynchronize(nullptr),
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
                auto nvcodec = (has_remaining_items && use_nvcodec())
                                   ? acquire_nvcodec_loader(config_.decoder_pool_size)
                                   : nullptr;

                const auto prepare_sidecar = [&](const PrefetchedImage& item,
                                                 lfs::core::Tensor decoded) {
                    return finish_cached_sidecar(item, std::move(decoded), decode_stream_);
                };

                const auto complete_sidecar = [&](const PrefetchedImage& item,
                                                  lfs::core::Tensor sidecar) {
                    auto ready_event = record_sidecar_ready_event(decode_stream_);
                    if (item.is_depth) {
                        try_complete_pair(
                            item.sequence_id,
                            item.loader_generation,
                            std::nullopt,
                            std::nullopt,
                            nullptr,
                            std::move(sidecar),
                            std::nullopt,
                            ready_event);
                    } else {
                        try_complete_pair(
                            item.sequence_id,
                            item.loader_generation,
                            std::nullopt,
                            std::nullopt,
                            nullptr,
                            std::nullopt,
                            std::move(sidecar),
                            ready_event);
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
                    auto leases = acquire_ring_leases(rgb_batch_indices.size());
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
                        spans, decode_stream_, rgb_output_uint8, true,
                        &reusable_hwc, &reusable_outputs);
                    if (decoded.size() != rgb_batch_indices.size()) {
                        throw std::runtime_error("JPEG batch decode returned wrong size");
                    }
                    for (size_t j = 0; j < rgb_batch_indices.size(); ++j) {
                        const size_t index = rgb_batch_indices[j];
                        if (rgb_output_uint8) {
                            capture_decoded_u8_tensor(
                                batch[index].cache_key, batch[index].params, decoded[j],
                                decode_stream_, batch[index].loader_generation);
                        }
                        std::shared_ptr<void> lease = leases[j];
                        try_complete_pair(batch[index].sequence_id, batch[index].loader_generation,
                                          std::move(decoded[j]), std::nullopt, nullptr, std::nullopt,
                                          std::nullopt, nullptr, std::move(lease));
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
                        spans, decode_stream_, false);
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
                        tensor.set_stream(decode_stream_);
                        if (batch[index].params.output_uint8) {
                            auto uint8_tensor = lfs::core::Tensor::empty(
                                tensor.shape(), lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
                            uint8_tensor.set_stream(decode_stream_);
                            cuda::launch_float32_chw_to_uint8_chw(
                                tensor.ptr<float>(), uint8_tensor.ptr<uint8_t>(),
                                tensor.shape()[1], tensor.shape()[2], tensor.shape()[0], decode_stream_);
                            tensor = std::move(uint8_tensor);
                            capture_decoded_u8_tensor(
                                batch[index].cache_key, batch[index].params, tensor,
                                decode_stream_, batch[index].loader_generation);
                        }
                        try_complete_pair(batch[index].sequence_id, batch[index].loader_generation,
                                          std::move(tensor), std::nullopt, nullptr, std::nullopt,
                                          std::nullopt, nullptr);
                        decoded_as_pair[index] = true;
                    }
                }

                for (size_t i = 0; i < batch.size(); ++i) {
                    if (decoded_as_pair[i]) {
                        continue;
                    }
                    try {
                        batch[i].params.cuda_stream = decode_stream_;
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
                                    spans, decode_stream_, false);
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
                                auto sidecar = decode_cached_sidecar(*nvcodec, batch[i], decode_stream_);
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
                                // UINT8 streams decode to raw bytes; UINT16 streams (16-bit alpha)
                                // decode to normalized Float32.
                                auto raw = nvcodec->decode_jpeg2k_16bit_from_memory_gpu(
                                    bytes, decode_stream_, false, true, !batch[i].alpha_is_transparency);
                                mask_tensor = raw;
                            } else {
                                mask_tensor = nvcodec->load_image_from_memory_gpu(
                                    bytes, 1, 0, decode_stream_, DecodeFormat::Mask);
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
                                              std::nullopt, std::move(mask_tensor), nullptr);
                            decoded_as_pair[i] = true;

                        } else {
                            if (batch[i].decoded_u8) {
                                auto tensor = upload_decoded_u8_frame(*batch[i].decoded_u8, decode_stream_);
                                try_complete_pair(batch[i].sequence_id, batch[i].loader_generation,
                                                  std::move(tensor), std::nullopt, nullptr);
                                decoded_as_pair[i] = true;
                                continue;
                            }
                            if (!batch[i].jpeg_data) {
                                throw std::runtime_error("Missing cached image payload");
                            }
                            if (!batch[i].needs_processing) {
                                if (auto cached = decode_float_chw(*batch[i].jpeg_data, decode_stream_); cached.is_valid()) {
                                    try_complete_pair(batch[i].sequence_id, batch[i].loader_generation, std::move(cached), std::nullopt, nullptr);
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
                                    decode_stream_, batch[i].loader_generation);
                            }

                            try_complete_pair(batch[i].sequence_id, batch[i].loader_generation,
                                              std::move(tensor), std::nullopt, nullptr);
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
                            } catch (...) {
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
                        invalidate_decoded_u8_cache_entry(item.cache_key);
                        item.decoded_u8.reset();
                    }
                    item.is_cache_hit = false;
                    item.needs_processing = true;
                    if (item.raw_bytes.empty()) {
                        try {
                            item.raw_bytes = read_file(item.path);
                        } catch (...) {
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
                    if (item.params.cuda_stream == decode_stream_)
                        item.params.cuda_stream = nullptr;
                    cold_queue_.push(std::move(item));
                }
                record_batch_latency();
            }
        }
    }

    void PipelinedImageLoader::cold_process_thread_func(const cudaStream_t sidecar_stream) {
        LFS_VRAM_SCOPE("io.image_loader.cold");
        while (running_) {
            PrefetchedImage item;
            try {
                item = cold_queue_.pop();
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
                auto nvcodec = use_nvcodec() ? acquire_nvcodec_loader(config_.decoder_pool_size) : nullptr;
                if (item.params.input_lut && !item.is_mask && !item.is_depth && !item.is_normal)
                    warn_about_8bit_input_lut(item.path, warned_8bit_input_lut_);

                if (item.alpha_as_mask) {
                    const cudaStream_t alpha_stream = sidecar_stream;
                    const lfs::core::CUDAStreamGuard stream_guard(alpha_stream);
                    item.params.cuda_stream = alpha_stream;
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
                            rgb.shape(), lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
                        cuda::launch_float32_chw_to_uint8_chw(
                            rgb.ptr<float>(), rgb_uint8.ptr<uint8_t>(), H, W, 3, alpha_stream);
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

                    // Later epochs read alpha back from its 16-bit cache: put the first load on the same grid.
                    {
                        const size_t alpha_h = alpha.shape()[0];
                        const size_t alpha_w = alpha.shape()[1];
                        auto alpha_u16 = lfs::core::Tensor::empty(
                            alpha.shape(), lfs::core::Device::CUDA, lfs::core::DataType::Float16);
                        cuda::launch_float32_hwc_to_uint16_hwc(
                            alpha.ptr<float>(), reinterpret_cast<uint16_t*>(alpha_u16.data_ptr()),
                            alpha_h, alpha_w, 1, alpha_stream);
                        if (item.alpha_is_transparency) {
                            cuda::launch_uint16_hwc_to_float32_hwc(
                                reinterpret_cast<const uint16_t*>(alpha_u16.data_ptr()), alpha.ptr<float>(),
                                alpha_h, alpha_w, 1, alpha_stream);
                        } else {
                            lfs::core::cuda::normalize_mask_u16(
                                reinterpret_cast<const uint16_t*>(alpha_u16.data_ptr()), alpha.ptr<float>(),
                                alpha_h * alpha_w, alpha_stream);
                        }
                    }

                    // Copies for the caches come first, so that training gets the image before the slow encodes.
                    const auto alpha_key = make_mask_cache_key(
                                               item.path, item.params, item.alpha_mask_params.sampling) +
                                           (item.alpha_is_transparency ? "_transparency" : "");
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
                        cuda::launch_mask_invert(alpha.ptr<float>(), alpha.shape()[0], alpha.shape()[1], alpha_stream);
                    alpha = finish_mask(alpha, item.alpha_mask_params.threshold);
                    rgb.set_stream(alpha_stream);
                    alpha.set_stream(alpha_stream);
                    if (alpha_stream) {
                        log_cuda_error_if_failed(cudaStreamSynchronize(alpha_stream), "cudaStreamSynchronize(alpha)");
                    }

                    try_complete_pair(item.sequence_id, item.loader_generation,
                                      std::move(rgb), std::move(alpha), alpha_stream);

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

                } else if (item.is_mask && item.is_embedded_alpha) {
                    // Fallback for a failed cached embedded-alpha sidecar: decode RGBA and
                    // extract channel 3 (never grayscale RGB luminance) and complete only the mask.
                    const cudaStream_t alpha_stream = sidecar_stream;
                    const lfs::core::CUDAStreamGuard stream_guard(alpha_stream);
                    item.params.cuda_stream = alpha_stream;
                    const auto decode_params = decode_params_for(item.params);
                    auto rgba = load_rgba_image_cpu_decoded(
                        item.path,
                        item.undistort ? 1 : item.params.resize_factor,
                        item.undistort ? 0 : item.params.max_width,
                        alpha_stream,
                        decodes_16bit(decode_params), !item.alpha_is_transparency,
                        nullptr,
                        item.undistort ? lfs::core::MaskSampling::Continuous : item.mask_params.sampling,
                        false, decodes_float(item.path, decode_params));
                    auto alpha = rgba.slice(0, 3, 4).squeeze(0).clone();
                    rgba = {};
                    alpha.sync_to_stream(alpha_stream);
                    if (item.undistort) {
                        const auto scaled = lfs::core::prepare_undistort_params(
                            *item.undistort,
                            static_cast<int>(alpha.shape()[1]), static_cast<int>(alpha.shape()[0]),
                            item.params.resize_factor, item.params.max_width);
                        const UndistortSlotGuard slot;
                        alpha = lfs::core::undistort_mask_area(
                            alpha, scaled, alpha_stream, item.mask_params.sampling);
                    }
                    if (item.mask_params.invert)
                        alpha = alpha * -1.0f + 1.0f;
                    alpha = finish_mask(alpha, item.mask_params.threshold);
                    auto ready_event = record_sidecar_ready_event(alpha_stream);
                    try_complete_pair(item.sequence_id, item.loader_generation,
                                      std::nullopt, std::move(alpha), nullptr,
                                      std::nullopt, std::nullopt, ready_event);
                } else if (item.is_mask || item.is_depth) {
                    const cudaStream_t aux_stream = sidecar_stream;
                    const lfs::core::CUDAStreamGuard stream_guard(aux_stream);
                    lfs::core::Tensor aux_tensor;
                    lfs::core::Tensor depth_samples_u8; // an 8-bit depth file's samples, for the cache
                    bool used_gpu = false;
                    bool float_depth = false;
                    bool share_processed_mask_source = false;
                    const bool semantic_mask =
                        item.is_mask && item.mask_params.sampling == lfs::core::MaskSampling::ThreeClass;
                    auto extension = lfs::core::path_to_utf8(item.path.extension());
                    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char ch) {
                        return static_cast<char>(std::tolower(ch));
                    });
                    const bool explicit_tiff_mask = item.is_mask && (extension == ".tif" || extension == ".tiff");
                    // nvimagecodec and the uint8 path truncate to 8 bits; 16-bit
                    // depth priors must keep their precision. Open once so the
                    // probe and decode read the same file handle.
                    std::optional<core::stb_file::StbFile> depth_file;
                    int depth_open_errno = 0;
                    bool depth_16bit = false;
                    if (item.is_depth) {
                        errno = 0;
                        depth_file.emplace(item.path);
                        if (depth_file->get()) {
                            depth_16bit = stbi_is_16_bit_from_file(depth_file->get()) != 0;
                            std::rewind(depth_file->get());
                        } else {
                            depth_open_errno = errno;
                        }
                    }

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
                            } catch (...) {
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
                        const bool combine_invert = item.mask_params.invert;
                        for (const auto& extra_path : item.extra_mask_paths) {
                            auto extra = load_extra_mask_gpu(extra_path, aux_stream);
                            if (extra.shape()[0] != aux_tensor.shape()[0] ||
                                extra.shape()[1] != aux_tensor.shape()[1]) {
                                extra = lfs::core::lanczos_resize_grayscale(
                                    extra, static_cast<int>(aux_tensor.shape()[0]),
                                    static_cast<int>(aux_tensor.shape()[1]),
                                    2, aux_stream, true, item.mask_params.sampling);
                            }
                            aux_tensor = combine_invert ? aux_tensor.maximum(extra) : aux_tensor.minimum(extra);
                        }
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
                            aux_tensor = lfs::core::lanczos_resize_grayscale(
                                aux_tensor, target_h, target_w, 2, aux_stream, true,
                                item.mask_params.sampling);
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
                        int src_w = 0;
                        int src_h = 0;
                        lfs::core::Tensor gpu_gray;
                        if (depth_16bit) {
                            int channels = 0;
                            stbi_us* const gray16 =
                                depth_file && depth_file->get()
                                    ? stbi_load_from_file_16(depth_file->get(), &src_w, &src_h, &channels, 1)
                                    : nullptr;
                            depth_file.reset();
                            if (gray16) {
                                const lfs::core::TensorShape shape(
                                    {static_cast<size_t>(src_h), static_cast<size_t>(src_w)});
                                // Float16 is only a 2-byte container for the uint16 samples (no UInt16 dtype).
                                auto cpu_tensor = lfs::core::Tensor::from_blob(
                                    gray16, shape, lfs::core::Device::CPU, lfs::core::DataType::Float16);
                                auto gpu_staging = cpu_tensor.to(lfs::core::Device::CUDA, aux_stream);
                                synchronize_async_upload_before_free(gpu_staging.stream(), "depth");
                                stbi_image_free(gray16);
                                gpu_gray = lfs::core::Tensor::empty(
                                    shape, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                                cuda::launch_uint16_hwc_to_float32_hwc(
                                    reinterpret_cast<const uint16_t*>(gpu_staging.data_ptr()),
                                    gpu_gray.ptr<float>(),
                                    static_cast<size_t>(src_h), static_cast<size_t>(src_w), 1,
                                    aux_stream);
                            } else {
                                const char* const stb_reason = stbi_failure_reason();
                                const std::string stb_detail =
                                    stb_reason && *stb_reason
                                        ? std::string(stb_reason)
                                        : (depth_open_errno != 0 ? std::strerror(depth_open_errno) : "unknown stb error");
                                float* fallback_gray = nullptr;
                                int fb_w = 0;
                                int fb_h = 0;
                                try {
                                    std::tie(fallback_gray, fb_w, fb_h) =
                                        lfs::core::load_image_gray_high_bitdepth(item.path);
                                } catch (const std::exception& e) {
                                    throw std::runtime_error(std::format(
                                        "Failed to decode 16-bit depth (stb: {}; codec: {})",
                                        stb_detail, e.what()));
                                }
                                const std::unique_ptr<float, decltype(&lfs::core::free_image_float)> owned(
                                    fallback_gray, &lfs::core::free_image_float);
                                if (!fallback_gray || fb_w <= 0 || fb_h <= 0) {
                                    throw std::runtime_error(std::format(
                                        "Failed to decode 16-bit depth (stb: {})", stb_detail));
                                }
                                src_w = fb_w;
                                src_h = fb_h;
                                float_depth = true;
                                auto cpu_tensor = lfs::core::Tensor::from_blob(
                                    fallback_gray,
                                    lfs::core::TensorShape(
                                        {static_cast<size_t>(src_h), static_cast<size_t>(src_w)}),
                                    lfs::core::Device::CPU,
                                    lfs::core::DataType::Float32);
                                gpu_gray = cpu_tensor.to(lfs::core::Device::CUDA, aux_stream);
                                synchronize_async_upload_before_free(gpu_gray.stream(), "depth");
                            }
                        } else {
                            depth_file.reset();
                            const auto [gray_data, w, h] = load_grayscale_stb(item.path);
                            if (gray_data) {
                                src_w = w;
                                src_h = h;
                                auto cpu_tensor = lfs::core::Tensor::empty(
                                    lfs::core::TensorShape({static_cast<size_t>(src_h), static_cast<size_t>(src_w)}),
                                    lfs::core::Device::CPU,
                                    lfs::core::DataType::UInt8);
                                std::memcpy(cpu_tensor.data_ptr(), gray_data, cpu_tensor.bytes());
                                gpu_gray = cpu_tensor.to(lfs::core::Device::CUDA, aux_stream);
                                stbi_image_free(gray_data);
                            } else if (item.is_depth) {
                                // TIFF depth is accepted and read for anchor alignment by
                                // image_io, but is not supported by stb. Keep its precision
                                // and the same integer normalization as the anchor reader.
                                const auto [data, width, height, channels] = lfs::core::load_image_float(item.path);
                                const std::unique_ptr<float, decltype(&lfs::core::free_image_float)> pixels(
                                    data, lfs::core::free_image_float);
                                if (pixels && channels == 1) {
                                    float_depth = lfs::core::image_quantization_step(item.path) == 0.0f;
                                    src_w = width;
                                    src_h = height;
                                    auto cpu_tensor = lfs::core::Tensor::empty(
                                        lfs::core::TensorShape({static_cast<size_t>(src_h), static_cast<size_t>(src_w)}),
                                        lfs::core::Device::CPU, lfs::core::DataType::Float32);
                                    std::memcpy(cpu_tensor.data_ptr(), pixels.get(), cpu_tensor.bytes());
                                    gpu_gray = cpu_tensor.to(lfs::core::Device::CUDA, aux_stream);
                                }
                            }
                            if (!gpu_gray.is_valid())
                                throw std::runtime_error(item.is_mask ? "Failed to decode mask" : "Failed to decode depth");
                        }

                        const auto [target_w, target_h] = sidecar_target_size(item, src_w, src_h);

                        if (item.is_depth) {
                            // At its own size, depth is cached as decoded, 8-bit samples as 8-bit, and
                            // the trainer fits it where the loss reads it.
                            if (item.prior_own_size && gpu_gray.dtype() == lfs::core::DataType::UInt8)
                                depth_samples_u8 = gpu_gray;
                            if (gpu_gray.dtype() == lfs::core::DataType::UInt8)
                                gpu_gray = gpu_gray.to(lfs::core::DataType::Float32).div(255.0f);
                            if (item.prior_own_size) {
                                aux_tensor = std::move(gpu_gray);
                                (void)aux_tensor.ptr<float>(); // materialized before the ready event
                            } else {
                                aux_tensor = lfs::core::resize_depth_prior(gpu_gray, target_h, target_w, aux_stream);
                            }
                        } else if (target_w != src_w || target_h != src_h) {
                            aux_tensor = lfs::core::lanczos_resize_grayscale(gpu_gray, target_h, target_w, 2, aux_stream, true);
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
                            cuda::launch_mask_invert(aux_tensor.ptr<float>(), aux_tensor.shape()[0],
                                                     aux_tensor.shape()[1], aux_stream);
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
                            aux_tensor = lfs::core::resize_depth_prior(
                                aux_tensor, item.aux_target_height, item.aux_target_width, aux_stream);
                        }
                        aux_tensor = aux_tensor.contiguous();
                    }
                    if (item.is_mask) {
                        // Training gets the mask first; the encoder reads mask_bytes, which is separate storage.
                        std::optional<CacheWriteGuard> cache_write;
                        if (cache_mask)
                            cache_write.emplace(*this, item, item.cache_key);
                        try_complete_pair(item.sequence_id, item.loader_generation,
                                          std::nullopt, std::move(aux_tensor), aux_stream);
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
                        // Cache staging is optional: OOM or staging errors skip caching without dropping depth.
                        const bool can_cache_depth =
                            nvcodec && !item.params.skip_blob_cache && !item.skip_sidecar_cache && use_nvcodec();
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
                                    // Stage compact [H,W] uint16 (2 B/px, Float16 container) directly on sidecar_stream.
                                    depth_cache_staging = lfs::core::Tensor::empty(
                                        aux_tensor.shape(), lfs::core::Device::CUDA, lfs::core::DataType::Float16);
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
                            nullptr,
                            std::move(aux_tensor),
                            std::nullopt,
                            ready_event);
                        if (depth_cache_staging.is_valid() && running_.load(std::memory_order_acquire)) {
                            write_sidecar_cache(*nvcodec, depth_cache_staging, item,
                                                depth_cache_format, sidecar_stream);
                        }
                    }

                } else if (item.is_normal) {
                    const lfs::core::CUDAStreamGuard stream_guard(sidecar_stream);
                    int src_w = 0;
                    int src_h = 0;
                    int channels = 0;
                    // nvimagecodec truncates to 8 bits; 16-bit normal priors
                    // must keep their precision, so 16-bit priors decode on CPU.
                    // 8-bit JPEG/PNG normal priors use libjpeg-turbo/libpng via
                    // load_image() for fast SIMD decoding directly into HWC uint8.
                    auto ext_lower = lfs::core::path_to_utf8(item.path.extension());
                    std::transform(ext_lower.begin(), ext_lower.end(), ext_lower.begin(),
                                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    const bool is_jpeg_normal = (ext_lower == ".jpg" || ext_lower == ".jpeg");
                    const bool is_tiff_normal = (ext_lower == ".tif" || ext_lower == ".tiff");

                    bool normal_16bit = false;
                    int normal_open_errno = 0;
                    if (!is_jpeg_normal && !is_tiff_normal) {
                        errno = 0;
                        core::stb_file::StbFile normal_file(item.path);
                        normal_open_errno = normal_file.get() ? 0 : errno;
                        if (normal_file.get()) {
                            normal_16bit = stbi_is_16_bit_from_file(normal_file.get()) != 0;
                        }
                    }
                    bool normal_float = false;
                    lfs::core::Tensor gpu_staging;
                    if (normal_16bit) {
                        // Prefer streaming libpng via load_image_u16() over stb_image for 16-bit PNGs,
                        // falling back to stb_image if the primary codec cannot decode the file.
                        uint16_t* codec_rgb16 = nullptr;
                        int codec_w = 0;
                        int codec_h = 0;
                        int codec_c = 0;
                        std::string codec_detail;
                        try {
                            std::tie(codec_rgb16, codec_w, codec_h, codec_c) =
                                lfs::core::load_image_u16(item.path, 1, 0);
                        } catch (const std::exception& e) {
                            // LFS-CENSUS-OK(empty-catch): falls back to stb_image and preserves codec_detail in the error path below
                            codec_detail = e.what();
                            codec_rgb16 = nullptr;
                        }
                        if (codec_rgb16 && codec_w > 0 && codec_h > 0 && codec_c == 3) {
                            const std::unique_ptr<uint16_t, decltype(&lfs::core::free_image)> owned(
                                codec_rgb16, &lfs::core::free_image);
                            src_w = codec_w;
                            src_h = codec_h;
                            // Float16 is only a 2-byte container for the uint16 samples (no UInt16 dtype).
                            auto cpu_tensor = lfs::core::Tensor::from_blob(
                                codec_rgb16,
                                lfs::core::TensorShape(
                                    {static_cast<size_t>(src_h), static_cast<size_t>(src_w), 3}),
                                lfs::core::Device::CPU, lfs::core::DataType::Float16);
                            gpu_staging = cpu_tensor.to(lfs::core::Device::CUDA, sidecar_stream);
                            synchronize_async_upload_before_free(gpu_staging.stream(), "normal");
                        } else {
                            if (codec_rgb16)
                                lfs::core::free_image(codec_rgb16);
                            errno = 0;
                            core::stb_file::StbFile fallback_file(item.path);
                            const int fallback_errno = fallback_file.get() ? 0 : errno;
                            const bool called_stb = fallback_file.get() != nullptr;
                            const std::unique_ptr<stbi_us, decltype(&stbi_image_free)> rgb16(
                                called_stb
                                    ? stbi_load_from_file_16(fallback_file.get(), &src_w, &src_h, &channels, 3)
                                    : nullptr,
                                &stbi_image_free);
                            if (!rgb16 || src_w <= 0 || src_h <= 0) {
                                const char* const stb_reason = called_stb ? stbi_failure_reason() : nullptr;
                                const std::string stb_detail =
                                    stb_reason && *stb_reason
                                        ? std::string(stb_reason)
                                        : (fallback_errno != 0
                                               ? std::strerror(fallback_errno)
                                               : (normal_open_errno != 0 ? std::strerror(normal_open_errno)
                                                                         : "unknown stb error"));
                                if (!codec_detail.empty()) {
                                    throw std::runtime_error(std::format(
                                        "Failed to decode 16-bit normal map (codec: {}; stb: {})",
                                        codec_detail, stb_detail));
                                }
                                throw std::runtime_error(std::format(
                                    "Failed to decode 16-bit normal map (stb: {})", stb_detail));
                            }
                            auto cpu_tensor = lfs::core::Tensor::from_blob(
                                rgb16.get(),
                                lfs::core::TensorShape(
                                    {static_cast<size_t>(src_h), static_cast<size_t>(src_w), 3}),
                                lfs::core::Device::CPU, lfs::core::DataType::Float16);
                            gpu_staging = cpu_tensor.to(lfs::core::Device::CUDA, sidecar_stream);
                            synchronize_async_upload_before_free(gpu_staging.stream(), "normal");
                        }
                    } else {
                        unsigned char* rgb8 = nullptr;
                        std::string decode_err;
                        if (!is_tiff_normal) {
                            try {
                                std::tie(rgb8, src_w, src_h, channels) = lfs::core::load_image(item.path, 1, 0);
                            } catch (const std::exception& e) {
                                decode_err = e.what();
                                LOG_DEBUG("[PipelinedImageLoader] Fast normal decode failed for {}, falling back to float decoder: {}",
                                          lfs::core::path_to_utf8(item.path), decode_err);
                                rgb8 = nullptr;
                            }
                        }
                        if (rgb8 && src_w > 0 && src_h > 0 && channels == 3) {
                            const std::unique_ptr<unsigned char, decltype(&lfs::core::free_image)> owned(
                                rgb8, &lfs::core::free_image);
                            auto cpu_tensor = lfs::core::Tensor::from_blob(
                                rgb8,
                                lfs::core::TensorShape(
                                    {static_cast<size_t>(src_h), static_cast<size_t>(src_w), 3}),
                                lfs::core::Device::CPU, lfs::core::DataType::UInt8);
                            gpu_staging = cpu_tensor.to(lfs::core::Device::CUDA, sidecar_stream);
                            synchronize_async_upload_before_free(gpu_staging.stream(), "normal");
                        } else {
                            if (rgb8)
                                lfs::core::free_image(rgb8);
                            // TIFF or non-3ch priors: keep native precision through load_image_float.
                            auto [pixels, width, height, count] = lfs::core::load_image_float(item.path);
                            const std::unique_ptr<float, decltype(&lfs::core::free_image_float)> owned(
                                pixels, &lfs::core::free_image_float);
                            if (!pixels || count != 3) {
                                throw std::runtime_error(std::format(
                                    "Failed to decode normal map ({})",
                                    decode_err.empty() ? "unsupported format" : decode_err));
                            }
                            src_w = width;
                            src_h = height;
                            normal_float = true;
                            auto cpu_tensor = lfs::core::Tensor::from_blob(
                                pixels,
                                lfs::core::TensorShape(
                                    {static_cast<size_t>(src_h), static_cast<size_t>(src_w), 3}),
                                lfs::core::Device::CPU, lfs::core::DataType::Float32);
                            gpu_staging = cpu_tensor.to(lfs::core::Device::CUDA, sidecar_stream);
                            synchronize_async_upload_before_free(gpu_staging.stream(), "normal");
                        }
                    }

                    const auto prior_transform = normal_prior_transform(item);

                    auto normal_tensor = lfs::core::Tensor::empty(
                        lfs::core::TensorShape(
                            {3, static_cast<size_t>(src_h), static_cast<size_t>(src_w)}),
                        lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                    if (normal_float) {
                        cuda::launch_normal_prior_f32_hwc_to_float32_chw(
                            gpu_staging.ptr<float>(), normal_tensor.ptr<float>(),
                            static_cast<size_t>(src_h), static_cast<size_t>(src_w),
                            prior_transform, sidecar_stream);
                    } else if (normal_16bit) {
                        cuda::launch_normal_prior_u16_hwc_to_float32_chw(
                            reinterpret_cast<const uint16_t*>(gpu_staging.data_ptr()),
                            normal_tensor.ptr<float>(),
                            static_cast<size_t>(src_h), static_cast<size_t>(src_w),
                            prior_transform, sidecar_stream);
                    } else {
                        cuda::launch_normal_prior_u8_hwc_to_float32_chw(
                            gpu_staging.ptr<uint8_t>(),
                            normal_tensor.ptr<float>(),
                            static_cast<size_t>(src_h), static_cast<size_t>(src_w),
                            prior_transform, sidecar_stream);
                    }

                    if (!item.prior_own_size) {
                        // Release full-resolution upload staging before resize/undistort.
                        gpu_staging = {};
                        const auto [target_w, target_h] = sidecar_target_size(item, src_w, src_h);
                        normal_tensor = lfs::core::resize_normal_prior(normal_tensor, target_h, target_w, sidecar_stream);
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
                        normal_tensor = lfs::core::undistort_normal_area(
                            normal_tensor, scaled, sidecar_stream);
                    }

                    if (!item.prior_own_size && item.aux_target_width > 0 && item.aux_target_height > 0 &&
                        normal_tensor.ndim() == 3 &&
                        (static_cast<int>(normal_tensor.shape()[2]) != item.aux_target_width ||
                         static_cast<int>(normal_tensor.shape()[1]) != item.aux_target_height)) {
                        normal_tensor = lfs::core::resize_normal_prior(
                            normal_tensor, item.aux_target_height, item.aux_target_width, sidecar_stream);
                    }
                    normal_tensor = normal_tensor.contiguous();
                    if (!normal_tensor.is_valid() || normal_tensor.ndim() != 3 || normal_tensor.shape()[0] != 3) {
                        throw std::runtime_error("Normal preprocessing produced an invalid tensor");
                    }

                    // Stage a separate cache copy before recording ready_event so training
                    // receives the normal map immediately without waiting on the J2K encode.
                    // At their own size, normals cache the file's samples (8-bit stays 8-bit);
                    // resized normals cache compact [H,W,3] uint16 (6 B/px) via HTJ2K.
                    // Cache staging is optional: OOM or staging errors skip caching without dropping normals.
                    const bool can_cache_normal =
                        nvcodec && !item.params.skip_blob_cache && !item.skip_sidecar_cache && use_nvcodec();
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
                                    lfs::core::Device::CUDA,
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
                        nullptr,
                        std::nullopt,
                        std::move(normal_tensor),
                        ready_event);

                    if (normal_cache_staging.is_valid() && running_.load(std::memory_order_acquire)) {
                        write_sidecar_cache(*nvcodec, normal_cache_staging, item,
                                            normal_cache_format, sidecar_stream);
                    }

                } else {
                    const cudaStream_t rgb_stream =
                        item.params.cuda_stream
                            ? static_cast<cudaStream_t>(item.params.cuda_stream)
                            : sidecar_stream;
                    const lfs::core::CUDAStreamGuard stream_guard(rgb_stream);
                    item.params.cuda_stream = rgb_stream;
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
                                              std::move(decoded), std::nullopt, rgb_stream);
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
                            if (mask.device() != lfs::core::Device::CUDA)
                                mask = mask.to(lfs::core::Device::CUDA, rgb_stream);
                            if (mask.ndim() == 3 && mask.shape()[0] == 1)
                                mask = mask.squeeze(0);
                            else if (mask.ndim() == 3 && mask.shape()[2] == 1)
                                mask = mask.squeeze(2);
                            if (mask.dtype() == lfs::core::DataType::UInt8)
                                mask = lfs::core::cuda::normalize_mask_bytes(mask);
                            else if (mask.dtype() != lfs::core::DataType::Float32)
                                mask = mask.to(lfs::core::DataType::Float32);
                            const bool combine_invert = item.mask_params.invert;
                            for (const auto& extra_path : item.extra_mask_paths) {
                                auto extra = load_extra_mask_gpu(extra_path, rgb_stream);
                                if (extra.shape()[0] != mask.shape()[0] ||
                                    extra.shape()[1] != mask.shape()[1]) {
                                    extra = lfs::core::lanczos_resize_grayscale(
                                        extra, static_cast<int>(mask.shape()[0]),
                                        static_cast<int>(mask.shape()[1]),
                                        2, rgb_stream, true, item.mask_params.sampling);
                                }
                                mask = combine_invert ? mask.maximum(extra) : mask.minimum(extra);
                            }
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
                        } catch (...) {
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
                                      std::move(decoded), std::nullopt, rgb_stream);
                    if (cache_input.is_valid()) {
                        if (running_.load(std::memory_order_acquire))
                            encode_derived_cache(*nvcodec, cache_input, item.cache_key, item.params);
                        cache_input = {};
                        cache_stage.reset();
                        cache_write.reset();
                    }
                }

            } catch (...) {
                if (item.mask_source_promise) {
                    try {
                        item.mask_source_promise->set_exception(std::current_exception());
                    } catch (const std::future_error&) {
                        // A later processing error cannot retract a source already shared with RGB.
                    }
                }
                const auto message = describe_current_exception("non-standard image loader exception");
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
                                          std::move(decoded), std::nullopt, nullptr);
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

} // namespace lfs::io
