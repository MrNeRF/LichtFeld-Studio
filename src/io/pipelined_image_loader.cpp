/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/pipelined_image_loader.hpp"
#include "core/assert.hpp"
#include "core/error_reporter.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/shared_image_ops.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_image.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "io/video/cube_lut.hpp"
#include "pipelined_image_loader_detail.hpp"
#include "pipelined_image_loader_ring.hpp"

#include <stb_image.h>

#include <algorithm>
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
#include <sstream>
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

    using namespace loader_detail;

    namespace {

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

    namespace {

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

        [[nodiscard]] bool is_png_or_webp_file(const std::filesystem::path& path) {
            std::ifstream file;
            if (!lfs::core::open_file_for_read(path, std::ios::binary, file))
                return false;
            std::array<uint8_t, 12> signature{};
            return file.read(reinterpret_cast<char*>(signature.data()),
                             static_cast<std::streamsize>(signature.size())) &&
                   is_png_or_webp(signature);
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
                token += "@" + std::to_string(static_cast<std::int64_t>(mtime.time_since_epoch().count()));
            return token;
        }

    } // namespace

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
        if (config_.derived_working_set_bytes > derived_budget_ && !config_.slow_source_decode)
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

        running_ = true;
        spill_writer_thread_ = std::thread([this] { spill_writer_thread_func(); });
        cuda_decode_stage_ = attach_cuda_decode_stage();
        if (config_.slow_source_decode && !nvcodec_hot_path_) {
            LOG_WARN("[PipelinedImageLoader] Camera RAW photos may be decoded again on every visit, which can take "
                     "several seconds per training step: the lossless image cache needs CUDA and a working nvImageCodec. "
                     "Exporting the photos as 16-bit TIFF or PNG first avoids the demosaic.");
        }
        for (size_t i = 0; i < config_.io_threads; ++i) {
            io_threads_.emplace_back([this] { prefetch_thread_func(); });
        }
        if (cuda_decode_stage_) {
            start_cuda_decode_workers();
        } else {
            for (size_t i = 0; i < config_.cold_process_threads; ++i) {
                cold_process_threads_.emplace_back([this] { portable_process_thread_func(); });
            }
        }
    }

    PipelinedImageLoader::~PipelinedImageLoader() {
        shutdown();
    }

    void PipelinedImageLoader::shutdown() {
        if (!running_.exchange(false))
            return;

        if (decoded_frame_ring_)
            decoded_frame_ring_->cancel();

        prefetch_queue_.signal_shutdown();
        hot_queue_.signal_shutdown();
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

        // Queue and pairing entries may own tensors homed on the decode queue or a
        // cold worker's stream. Retire them while those streams are still valid;
        // member destruction is too late because shutdown destroys the streams first.
        clear();

        if (decode_queue_)
            decode_queue_->wait();
        for (const auto& queue : sidecar_queues_)
            queue->wait();
        decode_staging_.reset();
        decode_queue_.reset();
        sidecar_queues_.clear();
        release_cuda_decode_stage();

        cleanup_run_spill_directory();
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
        image.image_ready.reset();
        image.mask_ready.reset();
        image.depth_ready.reset();
        image.normal_ready.reset();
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
            // The CUDA decode stage grows by one per waiting window. Host decoding measures its decode time per
            // image, and more samples in flight than that time asks for only hold more decoded images in memory:
            // a wait moves its target toward the recommendation, down at once and up by one sample per window,
            // since the first windows at startup wait while the steps are still short.
            next = cuda_decode_stage_ ? std::min(adaptive_max_target_, std::max(next + 1, recommended))
                                      : std::min(recommended, adaptive_target_ + 1);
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
        s.decoded_u8_cache_entries = decoded_u8_cache_.entries();
        s.decoded_u8_cache_bytes = decoded_u8_cache_.bytes();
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
        s.hot_queue_size = hot_queue_.size();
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

    bool PipelinedImageLoader::decodes_float(const std::filesystem::path& path, const LoadParams& params) const {
        return params.decode_float && lfs::core::image_quantization_step(path) == 0.0f;
    }

    lfs::core::Tensor PipelinedImageLoader::load_rgb_decoded_ahead(
        const std::filesystem::path& path, const LoadParams& params, const bool sixteen_bit) const {
        if (auto ahead = take_decoded_ahead(path, sixteen_bit ? HostDecodeKind::UInt16 : HostDecodeKind::UInt8)) {
            if (!ahead->data || ahead->channels != 3)
                throw std::runtime_error("Failed to decode image: " + lfs::core::path_to_utf8(path));
            return sixteen_bit
                       ? upload_rgb_image(static_cast<const std::uint16_t*>(ahead->data.get()), ahead->width, ahead->height, ahead->channels, params)
                       : upload_rgb_image(static_cast<const unsigned char*>(ahead->data.get()), ahead->width, ahead->height, ahead->channels, params);
        }
        return load_rgb_image_cpu_decoded(path, params, sixteen_bit);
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
        const auto decode_params = decode_params_for(params);
        if (config_.backend == lfs::core::GpuBackend::CUDA) {
            if (!decodes_16bit(params) && !decodes_float(path, params) && !load_params_need_processing(params))
                return std::nullopt;
            std::ifstream file(lfs::core::native_fs::native_path(path), std::ios::binary);
            unsigned char signature[2]{};
            file.read(reinterpret_cast<char*>(signature), sizeof(signature));
            if ((file.gcount() == 2 && signature[0] == 0xff && signature[1] == 0xd8) ||
                load_cached_jpeg_blob(make_cache_key(path, params), params))
                return std::nullopt;
        }
        if (config_.backend != lfs::core::GpuBackend::CUDA && uses_portable_prepared_cache(params) &&
            load_cached_jpeg_blob(make_cache_key(path, params), params))
            return std::nullopt;
        if (decodes_float(path, decode_params) || (params.undistort && decodes_16bit(decode_params)) ||
            (config_.backend == lfs::core::GpuBackend::CUDA && params.undistort))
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

    std::vector<uint8_t> PipelinedImageLoader::read_file(const std::filesystem::path& path,
                                                         const std::optional<size_t> expected_size) const {
        std::ifstream file;
        if (!lfs::core::open_file_for_read(path, std::ios::binary | std::ios::ate, file))
            throw std::runtime_error("Failed to open: " + lfs::core::path_to_utf8(path));

        const auto size = file.tellg();
        if (size < 0 || (expected_size && static_cast<uintmax_t>(size) != *expected_size))
            throw std::runtime_error("Unexpected file size: " + lfs::core::path_to_utf8(path));
        file.seekg(0, std::ios::beg);

        std::vector<uint8_t> buffer(size);
        if (!file.read(reinterpret_cast<char*>(buffer.data()), size)) {
            throw std::runtime_error("Failed to read: " + lfs::core::path_to_utf8(path));
        }
        if (expected_size && file.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Run spill grew while reading: " + lfs::core::path_to_utf8(path));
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

    std::string PipelinedImageLoader::alpha_cache_key(const std::filesystem::path& path, const LoadParams& params,
                                                      const lfs::core::MaskSampling sampling,
                                                      const bool alpha_is_transparency) const {
        return make_mask_cache_key(path, params, sampling) + (alpha_is_transparency ? "_transparency" : "");
    }

    lfs::core::Tensor PipelinedImageLoader::load_extra_mask(const std::filesystem::path& path, void* const stream) {
        using namespace lfs::core;
        const auto version_token = mask_file_version_token(path);
        if (!version_token) {
            throw std::runtime_error(std::format(
                "Camera mask file does not exist or is not a regular file: '{}'",
                path_to_utf8(path)));
        }
        const auto gen = loader_generation_.load(std::memory_order_acquire);
        Tensor cached_cpu;
        {
            const std::lock_guard lock(extra_mask_cache_mutex_);
            if (const auto it = extra_mask_cpu_cache_.find(*version_token); it != extra_mask_cpu_cache_.end())
                cached_cpu = it->second;
        }
        if (cached_cpu.is_valid()) {
            auto cached = config_.backend == GpuBackend::CUDA ? cached_cpu.to(Device::GPU, static_cast<cudaStream_t>(stream))
                                                              : cached_cpu.to(Device::GPU);
            if (cached.dtype() != DataType::UInt8)
                return cached;
            const size_t height = cached.shape()[0], width = cached.shape()[1];
            auto normalized = Tensor::empty(cached.shape(), Device::GPU, DataType::Float32);
            shared_image_ops(config_.backend)->convert(cached, normalized, lfs::gpu_ops::ImageConversion::MaskU8HWToF32HW, height, width, 1, {});
            return normalized;
        }

        LoadParams source_params;
        source_params.cuda_stream = stream;
        auto mask = load_mask_image_cpu_decoded(path, source_params).squeeze(0);
        if (!mask.is_valid() || mask.ndim() != 2)
            throw std::runtime_error("Extra camera mask produced an invalid tensor");

        // Keep the total extra-mask host cache strictly bounded (64 MiB total, UInt8 for 8-bit formats).
        constexpr size_t MAX_EXTRA_MASK_CACHE_BYTES = 64ULL * 1024 * 1024;
        const bool is_tiff = is_tiff_mask_path(path);
        if ((is_tiff ? mask.bytes() : mask.numel()) <= MAX_EXTRA_MASK_CACHE_BYTES) {
            const auto cpu_copy = (is_tiff ? mask : mask.mul(255.0f).add(0.5f).to(DataType::UInt8)).contiguous().cpu();
            const std::lock_guard lock(extra_mask_cache_mutex_);
            if (loader_generation_.load(std::memory_order_acquire) == gen &&
                extra_mask_cache_bytes_ + cpu_copy.bytes() <= MAX_EXTRA_MASK_CACHE_BYTES &&
                extra_mask_cpu_cache_.emplace(*version_token, cpu_copy).second) {
                extra_mask_cache_bytes_ += cpu_copy.bytes();
            }
        }
        return mask;
    }

    lfs::core::Tensor PipelinedImageLoader::combine_extra_masks(
        lfs::core::Tensor mask,
        const std::vector<std::filesystem::path>& extra_mask_paths,
        const MaskParams& mask_params,
        void* const stream) {
        const int height = static_cast<int>(mask.shape()[0]);
        const int width = static_cast<int>(mask.shape()[1]);
        for (const auto& path : extra_mask_paths) {
            auto extra = load_extra_mask(path, stream);
            if (extra.shape() != mask.shape()) {
                extra = mask_params.sampling == lfs::core::MaskSampling::ThreeClass
                            ? lfs::core::resize_three_class_mask(extra, height, width, stream)
                            : lfs::core::shared_image_ops(config_.backend)->resize(extra, height, width, lfs::gpu_ops::Resample::LanczosGray, 2);
            }
            mask = mask_params.invert ? mask.maximum(extra) : mask.minimum(extra);
        }
        return mask;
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
               !params.masked_fill &&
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

    std::shared_ptr<const PipelinedImageLoader::DecodedU8Frame>
    PipelinedImageLoader::DecodedU8Cache::find(const std::string& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = frames_.find(key);
        if (it == frames_.end())
            return nullptr;
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        return it->second.frame;
    }

    bool PipelinedImageLoader::DecodedU8Cache::contains(const std::string& key) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return frames_.contains(key);
    }

    size_t PipelinedImageLoader::DecodedU8Cache::entries() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return frames_.size();
    }

    bool PipelinedImageLoader::DecodedU8Cache::has_room(const size_t frame_bytes, const size_t budget_bytes) const {
        const size_t held = bytes();
        return held <= budget_bytes && frame_bytes <= budget_bytes - held;
    }

    bool PipelinedImageLoader::DecodedU8Cache::try_insert(
        const std::string& key, std::shared_ptr<const DecodedU8Frame> frame, const size_t budget_bytes) {
        const size_t frame_bytes = frame->bytes();
        std::lock_guard<std::mutex> lock(mutex_);
        if (frames_.contains(key) || !has_room(frame_bytes, budget_bytes))
            return false;
        lru_.push_front(key);
        frames_.emplace(key, Entry{std::move(frame), lru_.begin()});
        bytes_.fetch_add(frame_bytes, std::memory_order_relaxed);
        return true;
    }

    void PipelinedImageLoader::DecodedU8Cache::erase(const std::string& key) {
        std::shared_ptr<const DecodedU8Frame> dropped; // freed after the lock
        std::lock_guard<std::mutex> lock(mutex_);
        if (const auto it = frames_.find(key); it != frames_.end()) {
            dropped = std::move(it->second.frame);
            bytes_.fetch_sub(dropped->bytes(), std::memory_order_relaxed);
            lru_.erase(it->second.lru_it);
            frames_.erase(it);
        }
    }

    PipelinedImageLoader::DecodedU8Cache::Released
    PipelinedImageLoader::DecodedU8Cache::release(const size_t bytes) {
        std::vector<std::shared_ptr<const DecodedU8Frame>> dropped; // freed after the lock
        Released released;
        std::lock_guard<std::mutex> lock(mutex_);
        while (released.bytes < bytes && !lru_.empty()) {
            const auto it = frames_.find(lru_.back());
            lru_.pop_back();
            released.bytes += it->second.frame->bytes();
            ++released.frames;
            dropped.push_back(std::move(it->second.frame));
            frames_.erase(it);
        }
        bytes_.fetch_sub(released.bytes, std::memory_order_relaxed);
        return released;
    }

    std::shared_ptr<const PipelinedImageLoader::DecodedU8Frame>
    PipelinedImageLoader::load_cached_decoded_u8(const std::string& cache_key, const LoadParams& params) {
        relieve_host_memory_pressure();
        if (!is_decoded_u8_cache_eligible(params))
            return nullptr;
        wait_for_delivered_cache_writes(&cache_key);
        return decoded_u8_cache_.find(cache_key);
    }

    bool PipelinedImageLoader::admits_decoded_u8_frame(
        const std::string& cache_key,
        const LoadParams& params,
        const size_t frame_bytes,
        const std::uint64_t expected_generation) {
        if (!is_decoded_u8_cache_eligible(params) || frame_bytes == 0 ||
            loader_generation_.load(std::memory_order_acquire) != expected_generation ||
            host_cache_release_active_.load(std::memory_order_acquire) != 0 ||
            decoded_u8_cache_.contains(cache_key)) {
            return false;
        }
        const auto snap = sample_host_memory_cached();
        if (!decoded_u8_cache_.has_room(frame_bytes, current_decoded_u8_budget_bytes()) || under_swap_pressure(snap) ||
            snap.available_ram < reserved_host_ram(snap.total_ram) + frame_bytes) {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            ++stats_.decoded_u8_cache_bypasses;
            return false;
        }
        return true;
    }

    bool PipelinedImageLoader::put_in_decoded_u8_cache(
        const std::string& cache_key,
        std::shared_ptr<const DecodedU8Frame> frame,
        const std::uint64_t expected_generation) {
        const auto current = [&] {
            return loader_generation_.load(std::memory_order_acquire) == expected_generation &&
                   host_cache_release_active_.load(std::memory_order_acquire) == 0;
        };
        if (!current() ||
            !decoded_u8_cache_.try_insert(cache_key, std::move(frame), current_decoded_u8_budget_bytes())) {
            return false;
        }
        // clear() and release_host_cache() announce themselves before they empty the cache, so a frame
        // inserted behind them is seen here.
        if (!current()) {
            decoded_u8_cache_.erase(cache_key);
            return false;
        }
        return true;
    }

    size_t PipelinedImageLoader::trim_decoded_u8_cache_to_bytes(
        const size_t target_bytes, const bool count_evictions) {
        const size_t held = decoded_u8_cache_.bytes();
        if (held <= target_bytes)
            return 0;
        const auto released = decoded_u8_cache_.release(held - target_bytes);
        if (count_evictions && released.frames > 0) {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            stats_.decoded_u8_cache_evictions += released.frames;
        }
        if (released.bytes > 0) {
            const size_t accum =
                decoded_u8_freed_since_trim_.fetch_add(released.bytes, std::memory_order_relaxed) + released.bytes;
            if (accum >= MALLOC_TRIM_DRAIN_MIN_BYTES) {
                decoded_u8_freed_since_trim_.store(0, std::memory_order_relaxed);
                return_freed_heap_to_os();
            }
        }
        return released.bytes;
    }

    std::shared_ptr<std::vector<uint8_t>> PipelinedImageLoader::get_from_jpeg_cache(const std::string& cache_key) {
        std::filesystem::path spill_path;
        size_t spill_size = 0;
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
                spill_size = it->second.size_bytes;
            }
        }

        if (spill_path.empty())
            return nullptr;
        try {
            auto data = std::make_shared<std::vector<uint8_t>>(read_file(spill_path, spill_size));
            const size_t entry_bytes = data->capacity();
            {
                std::lock_guard<std::mutex> lock(stats_mutex_);
                stats_.total_bytes_read += data->size();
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
        // RAM holds the vector's allocation, not just its encoded payload.
        // Disk spill still writes and accounts only the actual payload bytes.
        const size_t size = data->capacity();
        if (decoded_u8_shares_ram_budget_ &&
            decoded_u8_cache_.bytes() > 0) {
            const size_t projected_jpeg = jpeg_cache_bytes_.load(std::memory_order_relaxed) + size;
            const size_t target_decoded =
                config_.max_cache_bytes > projected_jpeg ? (config_.max_cache_bytes - projected_jpeg) : 0;
            if (decoded_u8_cache_.bytes() > target_decoded) {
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

    void PipelinedImageLoader::invalidate_cache_entry(const std::string& cache_key) {
        decoded_u8_cache_.erase(cache_key);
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
            LOG_INFO("[PipelinedImageLoader] {} {:.1f} MiB of cached images {} to free host memory",
                     run_spill_folder_.empty() ? "Dropped" : "Moved", static_cast<double>(released) / (1024.0 * 1024.0),
                     run_spill_folder_.empty() ? "from RAM" : "from RAM to the run spill");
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
            decoded_u8_cache_.bytes() == 0) {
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
        const size_t decoded_cached = decoded_u8_cache_.bytes();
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
                    destroy_sidecar_ready_event(outcome->depth_ready);
                    destroy_sidecar_ready_event(outcome->normal_ready);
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
        destroy_sidecar_ready_event(it->second.depth_ready);
        destroy_sidecar_ready_event(it->second.normal_ready);
        pending_pairs_.erase(it);
    }

    void PipelinedImageLoader::destroy_sidecar_ready_event(
        std::optional<lfs::core::TensorFence>& fence) {
        fence.reset();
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
                    destroy_sidecar_ready_event(completion.outcome->depth_ready);
                    destroy_sidecar_ready_event(completion.outcome->normal_ready);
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
            .image_ready = std::move(pair.image_ready),
            .mask_ready = std::move(pair.mask_ready),
            .depth = depth_has_value ? std::optional(std::move(*pair.depth)) : std::nullopt,
            .normal = normal_has_value ? std::optional(std::move(*pair.normal)) : std::nullopt,
            .depth_ready = std::move(pair.depth_ready),
            .normal_ready = std::move(pair.normal_ready),
            .decoded_frame_leases = std::move(pair.decoded_frame_leases),
            .error = {},
            .prior_target_width = pair.prior_target_width,
            .prior_target_height = pair.prior_target_height,
            .depth_own_size = pair.depth_own_size,
            .normal_own_size = pair.normal_own_size,
            .depth_failed = pair.depth_failed,
            .normal_failed = pair.normal_failed,
        };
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

    void PipelinedImageLoader::try_complete_pair(
        size_t sequence_id,
        const std::uint64_t loader_generation,
        std::optional<lfs::core::Tensor> image,
        std::optional<lfs::core::Tensor> mask,
        std::optional<lfs::core::Tensor> depth,
        std::optional<lfs::core::Tensor> normal,
        std::optional<lfs::core::TensorFence> sidecar_ready,
        std::shared_ptr<void> decoded_frame_lease) {

        // Capture each producer before publishing. Waiting belongs to the consumer,
        // otherwise a slow mask stalls subsequent work on the shared decode queue.
        // VulkanRecorderRegistry submits foreign producers and tracks access barriers;
        // Metal serializes dispatches through its shared context encoder.
        std::optional<lfs::core::TensorFence> image_ready, mask_ready;
        const bool cuda_run = config_.backend == lfs::core::GpuBackend::CUDA;
        if (image && cuda_run) {
            image_ready.emplace(lfs::core::GpuBackend::CUDA);
            image_ready->record(image->stream());
        }
        if (mask && cuda_run) {
            mask_ready.emplace(lfs::core::GpuBackend::CUDA);
            mask_ready->record(mask->stream());
        }
        std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
        auto it = pending_pairs_.find(sequence_id);
        if (it == pending_pairs_.end() || it->second.loader_generation != loader_generation) {
            return;
        }
        auto& pair = it->second;

        if (decoded_frame_lease) {
            pair.decoded_frame_leases.push_back(std::move(decoded_frame_lease));
        }

        if (image) {
            subtract_clamped(pending_image_bytes_, pair.image_bytes);
            pair.image = std::move(*image);
            pair.image_ready = std::move(image_ready);
            pair.image_bytes = tensor_reserved_bytes(*pair.image);
            pending_image_bytes_.fetch_add(pair.image_bytes, std::memory_order_acq_rel);
        }
        if (mask) {
            subtract_clamped(pending_mask_bytes_, pair.mask_bytes);
            pair.mask = std::move(*mask);
            pair.mask_ready = std::move(mask_ready);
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
        if (sidecar_ready) {
            auto& slot = depth ? pair.depth_ready : pair.normal_ready;
            slot = std::move(sidecar_ready);
        }

        try_push_ready_locked(sequence_id, it, lock);
    }

    void PipelinedImageLoader::prefetch_thread_func() {
        const lfs::core::GpuBackendScope backend(config_.backend);
        const bool cuda_run = config_.backend == lfs::core::GpuBackend::CUDA;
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

            if (cuda_run && !decode_queue_) {
                fail_image_request("CUDA image processing is unavailable");
                continue;
            }

            // Only the GPU decode thread drains the hot queue; without it every CUDA image decodes on the CPU.
            const bool caches_priors = (!cuda_run || nvcodec_hot_path_) && !request.skip_sidecar_cache;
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
                if (auto cached = caches_priors
                                      ? load_cached_jpeg_blob(depth_result.cache_key, depth_result.params)
                                      : nullptr) {
                    depth_result.jpeg_data = std::move(cached);
                    depth_result.is_cache_hit = true;
                    (cuda_run ? hot_queue_ : cold_queue_).push(std::move(depth_result));
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.hot_path_hits;
                    return;
                }
                if (!cuda_run || !jpeg2k_cache_available_.load(std::memory_order_relaxed)) {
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
                if (auto cached = caches_priors
                                      ? load_cached_jpeg_blob(normal_result.cache_key, normal_result.params)
                                      : nullptr) {
                    normal_result.jpeg_data = std::move(cached);
                    normal_result.is_cache_hit = true;
                    (cuda_run ? hot_queue_ : cold_queue_).push(std::move(normal_result));
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.hot_path_hits;
                    return;
                }
                if (!cuda_run || !jpeg2k_cache_available_.load(std::memory_order_relaxed)) {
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
            const bool fills_rgb = request.fill_masked_rgb &&
                                   (request.mask_path || request.rgb_mask || request.extract_alpha_as_mask);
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
            if (fills_rgb) {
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

            if (!cuda_run) {
                // Derived warps are encoded/decoded by the portable worker using
                // this same blob cache. Never store original bytes under a derived key.
                PrefetchedImage result;
                result.sequence_id = request.sequence_id;
                result.loader_generation = request.loader_generation;
                result.path = request.path;
                result.params = request.params;
                result.needs_processing = true;
                result.alpha_as_mask = request.extract_alpha_as_mask;
                result.alpha_mask_params = request.alpha_mask_params;
                result.fill_masked_rgb = fills_rgb;
                result.undistort = request.undistort;
                result.cache_key = rgb_key;
                result.caches_filled_rgb = fills_rgb && caches_portable_filled_rgb(request.params);
                const auto load_alpha = [&] {
                    return load_cached_jpeg_blob(
                        alpha_cache_key(request.path, request.params, request.alpha_mask_params.sampling,
                                        request.alpha_is_transparency),
                        request.params);
                };
                // A decoded frame stands for the finished RGB. An alpha mask needs its cached alpha beside it.
                const bool decoded_eligible = (request.extract_alpha_as_mask ? result.caches_filled_rgb : true) &&
                                              request.params.undistort == request.undistort &&
                                              is_decoded_u8_cache_eligible(request.params);
                if (decoded_eligible) {
                    result.decoded_u8 = load_cached_decoded_u8(rgb_key, request.params);
                    if (result.decoded_u8 && result.alpha_as_mask) {
                        result.alpha_data = load_alpha();
                        if (!result.alpha_data)
                            result.decoded_u8.reset();
                    }
                    result.is_cache_hit = result.decoded_u8 != nullptr;
                    result.keeps_decoded_u8 = !result.is_cache_hit;
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++(result.is_cache_hit ? stats_.decoded_u8_cache_hits : stats_.decoded_u8_cache_misses);
                }
                std::shared_ptr<std::promise<lfs::core::Tensor>> mask_source;
                if (fills_rgb) {
                    // The worker fills the decoded source as the CUDA cold path does, then
                    // publishes the prepared RGB (and alpha) under the mask-keyed RGB key.
                    result.mask_keep_high_band = request.mask_keep_high_band;
                    result.alpha_is_transparency = request.alpha_is_transparency;
                    if (!request.extract_alpha_as_mask) {
                        result.rgb_mask_path = primary_mask_version ? request.mask_path : std::nullopt;
                        result.rgb_mask = request.rgb_mask;
                        result.extra_mask_paths = request.extra_mask_paths;
                        result.mask_params = request.mask_params;
                    }
                    if (result.caches_filled_rgb && !result.is_cache_hit) {
                        result.jpeg_data = load_cached_jpeg_blob(rgb_key, request.params);
                        if (result.jpeg_data && result.alpha_as_mask) {
                            result.alpha_data = load_alpha();
                            if (!result.alpha_data)
                                result.jpeg_data.reset();
                        }
                        result.is_cache_hit = result.jpeg_data != nullptr;
                    }
                    // A cold RGB refills its output grid with the sidecar's prepared mask,
                    // so the sidecar goes first for a single worker.
                    if (!result.is_cache_hit && result.rgb_mask_path && !result.rgb_mask) {
                        mask_source = std::make_shared<std::promise<lfs::core::Tensor>>();
                        result.rgb_mask_source = mask_source->get_future().share();
                    }
                } else if (!result.is_cache_hit && !request.extract_alpha_as_mask && !config_.use_16bit_color &&
                           !request.params.undistort && !request.undistort) {
                    try {
                        result.jpeg_data = load_cached_jpeg_blob(result.cache_key, request.params);
                        if (!result.jpeg_data) {
                            auto bytes = read_file(request.path);
                            {
                                std::lock_guard<std::mutex> lock(stats_mutex_);
                                stats_.total_bytes_read += bytes.size();
                            }
                            if (is_jpeg_data(bytes)) {
                                result.jpeg_data = std::make_shared<std::vector<uint8_t>>(std::move(bytes));
                                if (!request.params.skip_blob_cache)
                                    put_in_jpeg_cache(result.cache_key, result.jpeg_data);
                            }
                        }
                    } catch (const std::exception& e) {
                        LOG_ERROR("[PipelinedImageLoader] Prefetch error {}: {}", lfs::core::path_to_utf8(request.path),
                                  e.what());
                        fail_image_request(e.what());
                        continue;
                    }
                }
                {
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++(result.is_cache_hit ? stats_.hot_path_hits : stats_.cold_path_misses);
                }
                if (request.mask_path && !request.extract_alpha_as_mask) {
                    if (missing_rgb_extra || !primary_mask_version) {
                        std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                        fail_sidecar_locked(request.sequence_id, request.loader_generation,
                                            SidecarKind::Mask,
                                            missing_rgb_extra ? *missing_rgb_extra : *request.mask_path,
                                            "file does not exist or is not a regular file", lock);
                    } else {
                        PrefetchedImage mask_result;
                        mask_result.sequence_id = request.sequence_id;
                        mask_result.loader_generation = request.loader_generation;
                        mask_result.path = *request.mask_path;
                        mask_result.params = request.params;
                        mask_result.is_mask = true;
                        mask_result.needs_processing = true;
                        mask_result.mask_params = request.mask_params;
                        mask_result.extra_mask_paths = request.extra_mask_paths;
                        mask_result.undistort = request.undistort;
                        mask_result.mask_source_promise = std::move(mask_source);
                        cold_queue_.push(std::move(mask_result));
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.mask_cache_misses;
                    }
                }
                cold_queue_.push(std::move(result));
                enqueue_depth_request();
                enqueue_normal_request();
                continue;
            }

            if (request.extract_alpha_as_mask) {
                const auto alpha_key = alpha_cache_key(request.path, request.params, request.alpha_mask_params.sampling,
                                                       request.alpha_is_transparency);
                const bool decoded_eligible = nvcodec_hot_path_ && is_decoded_u8_cache_eligible(request.params);
                auto cached_decoded_rgb =
                    decoded_eligible ? load_cached_decoded_u8(rgb_key, request.params) : nullptr;
                auto cached_rgb =
                    (nvcodec_hot_path_ && !cached_decoded_rgb) ? load_cached_jpeg_blob(rgb_key, request.params) : nullptr;
                auto cached_alpha = nvcodec_hot_path_ ? load_cached_jpeg_blob(alpha_key, request.params) : nullptr;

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
                    mask_item.mask_params = request.alpha_mask_params;
                    mask_item.alpha_is_transparency = request.alpha_is_transparency;
                    mask_item.is_cache_hit = true;
                    hot_queue_.push(std::move(mask_item));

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
            result.rgb_mask_path = primary_mask_version ? request.mask_path : std::nullopt;
            result.rgb_mask = request.rgb_mask;
            result.extra_mask_paths = request.extra_mask_paths;
            result.mask_params = request.mask_params;
            result.is_mask = false;
            result.undistort = request.undistort;

            std::optional<PrefetchedImage> cold_rgb;
            try {
                const bool needs_requested_processing = load_params_need_processing(request.params);
                const bool decoded_eligible = nvcodec_hot_path_ && is_decoded_u8_cache_eligible(request.params);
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
                } else if (auto cached = nvcodec_hot_path_ ? load_cached_jpeg_blob(result.cache_key, result.params) : nullptr) {
                    result.jpeg_data = std::move(cached);
                    result.is_cache_hit = true;
                    result.needs_processing = false;
                    hot_queue_.push(std::move(result));
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.hot_path_hits;
                    if (decoded_eligible)
                        ++stats_.decoded_u8_cache_misses;
                } else if (!nvcodec_hot_path_) {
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
                    const bool fills_source = result.fill_masked_rgb && (result.rgb_mask_path || result.rgb_mask);
                    const bool unchanged = !needs_requested_processing ||
                                           (!decodes_16bit(request.params) &&
                                            jpeg_needs_only_decode(result.raw_bytes, request.params));
                    if (result.is_original_jpeg && !fills_source && unchanged) {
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
                    } else if (auto cached = nvcodec_hot_path_ ? load_cached_jpeg_blob(mask_result.cache_key, mask_result.params) : nullptr) {
                        mask_result.jpeg_data = cached;
                        mask_result.is_cache_hit = true;
                        hot_queue_.push(std::move(mask_result));
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.mask_cache_hits;
                    } else {
                        if (nvcodec_hot_path_) {
                            const bool tiff = is_tiff_mask_path(*request.mask_path);
                            mask_result.cpu_decode = !tiff && is_png_or_webp_file(*request.mask_path);
                            if (!tiff && !mask_result.cpu_decode) {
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

    lfs::core::Tensor PipelinedImageLoader::load_image_immediate(
        const std::filesystem::path& path, const LoadParams& params) {
        if (config_.backend != lfs::core::GpuBackend::CUDA) {
            const lfs::core::GpuBackendScope backend(config_.backend);
            lfs::core::TensorUpload upload;
            lfs::core::Tensor image;
            if (const auto frame = load_cached_decoded_u8(make_cache_key(path, params), params)) {
                {
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.decoded_u8_cache_hits;
                }
                image = upload_portable_decoded_u8(frame, upload);
            } else {
                image = decode_portable_rgb(path, params, upload);
            }
            upload.wait();
            return image;
        }
        if (cuda_immediate_ == nullptr)
            throw std::runtime_error("CUDA image decode is not part of this build");
        return (this->*cuda_immediate_)(path, params);
    }

} // namespace lfs::io
