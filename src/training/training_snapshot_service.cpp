/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "training_snapshot_service.hpp"
#include "core/native_fs.hpp"

#include "checkpoint.hpp"
#include "core/assert.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/cuda_error_typed.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/resource_messages.hpp"
#include "core/sh_value_quant.hpp"
#include "core/sh_value_quant_kernels.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor.hpp"
#include "core/tensor_serialization_sink.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "io/project_container.hpp"
#include "lfs/cuda_scratch.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "strategies/istrategy.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <format>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <ostream>
#include <ranges>
#include <set>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace lfs::training {

    namespace {

        using Clock = std::chrono::steady_clock;
        using Milliseconds =
            std::chrono::duration<double, std::milli>;

        constexpr std::uint64_t MAX_PINNED_RING_BYTES =
            512ull * 1024 * 1024;
        constexpr std::uint64_t MIN_HOST_MEMORY_RESERVE_BYTES =
            4ull * 1024 * 1024 * 1024;
        constexpr std::uint64_t HOST_MEMORY_GATE_HEADROOM_BYTES =
            768ull * 1024 * 1024;
        constexpr std::size_t DRAIN_COPY_PIECE_BYTES =
            16ull * 1024;

        void require_cuda(
            const cudaError_t status,
            const std::string_view operation) {
            if (status != cudaSuccess) {
                throw std::runtime_error(std::format(
                    "{}: {}", operation,
                    cudaGetErrorString(status)));
            }
        }

        class SnapshotReplanRequired final
            : public std::runtime_error {
        public:
            using std::runtime_error::runtime_error;
        };

        [[nodiscard]] lfs::Error snapshot_error(
            const lfs::ErrorCode code,
            std::string detail,
            const lfs::core::SourceSite source, lfs::Retryability retryability = lfs::Retryability::NotRetryable) {
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::Training,
                .retryability = retryability,
                .user_message =
                    "The training snapshot could not be captured.",
                .detail = std::move(detail),
                .detection = source,
            });
        }

        [[nodiscard]] std::string format_memory_size(
            const std::uint64_t bytes) {
            constexpr double BYTES_PER_MIB =
                1024.0 * 1024.0;
            constexpr double BYTES_PER_GIB =
                1024.0 * 1024.0 * 1024.0;
            if (bytes >=
                static_cast<std::uint64_t>(BYTES_PER_GIB)) {
                return std::format(
                    "{:.1f} GiB",
                    static_cast<double>(bytes) /
                        BYTES_PER_GIB);
            }
            return std::format(
                "{:.1f} MiB",
                static_cast<double>(bytes) /
                    BYTES_PER_MIB);
        }

        [[nodiscard]] lfs::Error snapshot_host_memory_error(
            const std::uint64_t checkpoint_bytes,
            const std::uint64_t reserve_bytes,
            const std::uint64_t available_bytes,
            std::string detail,
            const lfs::core::SourceSite source) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::ResourceExhausted,
                .domain = lfs::ErrorDomain::Training,
                .user_message = std::format(
                    "{}: the save copies the {} checkpoint into RAM and keeps {} free, {} of RAM is available.",
                    lfs::core::HOST_MEMORY_SAVE_ERROR_PREFIX,
                    format_memory_size(checkpoint_bytes),
                    format_memory_size(reserve_bytes),
                    format_memory_size(available_bytes)),
                .detail = std::move(detail),
                .detection = source,
                .fields = lfs::SmallFields{}.add(
                    "resource", "host_memory"),
            });
        }

        std::uint64_t read_rss_bytes() {
#if defined(__linux__)
            std::ifstream input(lfs::core::native_fs::native_path("/proc/self/status"));
            std::string line;
            while (std::getline(input, line)) {
                if (!line.starts_with("VmRSS:")) {
                    continue;
                }
                unsigned long long kib = 0;
                if (std::sscanf(
                        line.c_str(), "VmRSS: %llu",
                        &kib) == 1) {
                    return static_cast<std::uint64_t>(
                               kib) *
                           1024;
                }
                break;
            }
#endif
            return 0;
        }

        struct HostMemoryInfo {
            std::uint64_t total_bytes = 0;
            std::uint64_t available_bytes = 0;
        };

        HostMemoryInfo read_host_memory_info() {
            HostMemoryInfo result;
#if defined(_WIN32)
            MEMORYSTATUSEX status{};
            status.dwLength = sizeof(status);
            if (GlobalMemoryStatusEx(&status)) {
                result = {
                    .total_bytes = status.ullTotalPhys,
                    .available_bytes = status.ullAvailPhys,
                };
            }
#elif defined(__linux__)
            std::ifstream input(lfs::core::native_fs::native_path("/proc/meminfo"));
            std::string line;
            while (std::getline(input, line)) {
                unsigned long long kib = 0;
                if (std::sscanf(
                        line.c_str(), "MemTotal: %llu kB",
                        &kib) == 1) {
                    result.total_bytes =
                        static_cast<std::uint64_t>(kib) * 1024;
                } else if (std::sscanf(
                               line.c_str(),
                               "MemAvailable: %llu kB",
                               &kib) == 1) {
                    result.available_bytes =
                        static_cast<std::uint64_t>(kib) * 1024;
                }
            }
#endif
            const auto read_override = [](const char* name)
                -> std::optional<std::uint64_t> {
                const auto* value = std::getenv(name);
                if (!value) {
                    return std::nullopt;
                }
                unsigned long long bytes = 0;
                char trailing = '\0';
                if (std::sscanf(value, "%llu %c", &bytes, &trailing) != 1) {
                    return std::nullopt;
                }
                return static_cast<std::uint64_t>(bytes);
            };
            if (const auto total = read_override(
                    "LFS_TRAINING_SNAPSHOT_HOST_MEMORY_TOTAL_BYTES")) {
                result.total_bytes = *total;
            }
            if (const auto available = read_override(
                    "LFS_TRAINING_SNAPSHOT_HOST_MEMORY_AVAILABLE_BYTES")) {
                result.available_bytes = *available;
            }
            return result;
        }

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
        __attribute__((target("avx2")))
#endif
        void
        non_temporal_copy(
            void* destination,
            const void* source,
            std::size_t bytes) {
            auto* dst =
                static_cast<std::uint8_t*>(destination);
            const auto* src =
                static_cast<const std::uint8_t*>(source);
            while (bytes > 0 &&
                   (reinterpret_cast<std::uintptr_t>(dst) &
                    31u) != 0) {
                *dst++ = *src++;
                --bytes;
            }
            const auto vectors = bytes / 32;
            auto* vector_dst =
                reinterpret_cast<__m256i*>(dst);
            const auto* vector_src =
                reinterpret_cast<const __m256i*>(src);
            const bool source_aligned =
                (reinterpret_cast<std::uintptr_t>(src) &
                 31u) == 0;
            for (std::size_t index = 0;
                 index < vectors; ++index) {
                const __m256i value =
                    source_aligned
                        ? _mm256_load_si256(
                              vector_src + index)
                        : _mm256_loadu_si256(
                              vector_src + index);
                _mm256_stream_si256(
                    vector_dst + index, value);
            }
            dst += vectors * 32;
            src += vectors * 32;
            bytes -= vectors * 32;
            while (bytes-- > 0) {
                *dst++ = *src++;
            }
            _mm_sfence();
        }
#else
        void non_temporal_copy(
            void* destination,
            const void* source,
            const std::size_t bytes) {
            std::memcpy(destination, source, bytes);
        }
#endif

        struct TensorLayoutWitness {
            const void* source_pointer = nullptr;
            lfs::core::TensorShape source_shape;
            lfs::core::DataType source_dtype =
                lfs::core::DataType::Float32;
            lfs::core::Device source_device =
                lfs::core::Device::CPU;
            cudaStream_t source_stream = nullptr;
            std::uint64_t source_bytes = 0;
            const void* auxiliary_source_pointer = nullptr;
            lfs::core::TensorShape auxiliary_source_shape;
            lfs::core::DataType auxiliary_source_dtype =
                lfs::core::DataType::Float32;
            lfs::core::Device auxiliary_source_device =
                lfs::core::Device::CPU;
            cudaStream_t auxiliary_source_stream = nullptr;
            lfs::core::TensorSerializationDescriptor descriptor;
            std::uint64_t payload_offset = 0;
            std::uint64_t payload_bytes = 0;
        };

        class CountingStreamBuffer final
            : public std::streambuf {
        public:
            [[nodiscard]] std::uint64_t size() const noexcept {
                return high_water_;
            }

        protected:
            std::streamsize xsputn(
                const char*,
                const std::streamsize count) override {
                if (count < 0) {
                    return 0;
                }
                advance(static_cast<std::uint64_t>(count));
                return count;
            }

            int_type overflow(const int_type character) override {
                if (traits_type::eq_int_type(
                        character, traits_type::eof())) {
                    return traits_type::not_eof(character);
                }
                advance(1);
                return character;
            }

            pos_type seekoff(
                const off_type offset,
                const std::ios_base::seekdir direction,
                const std::ios_base::openmode mode) override {
                if ((mode & std::ios_base::out) == 0) {
                    return pos_type(off_type(-1));
                }
                std::int64_t base = 0;
                if (direction == std::ios_base::beg) {
                    base = 0;
                } else if (direction == std::ios_base::cur) {
                    base = static_cast<std::int64_t>(cursor_);
                } else if (direction == std::ios_base::end) {
                    base = static_cast<std::int64_t>(high_water_);
                }
                if (offset < -base) {
                    return pos_type(off_type(-1));
                }
                const auto next =
                    static_cast<std::uint64_t>(base + offset);
                cursor_ = next;
                high_water_ =
                    std::max(high_water_, cursor_);
                return pos_type(
                    static_cast<off_type>(cursor_));
            }

            pos_type seekpos(
                const pos_type position,
                const std::ios_base::openmode mode) override {
                return seekoff(
                    static_cast<off_type>(position),
                    std::ios_base::beg, mode);
            }

        private:
            void advance(const std::uint64_t bytes) {
                if (bytes >
                    std::numeric_limits<std::uint64_t>::max() -
                        cursor_) {
                    throw std::overflow_error(
                        "Checkpoint byte count overflows");
                }
                cursor_ += bytes;
                high_water_ =
                    std::max(high_water_, cursor_);
            }

            std::uint64_t cursor_ = 0;
            std::uint64_t high_water_ = 0;
        };

        class CountingTensorSink final
            : public lfs::core::TensorSerializationSink {
        public:
            explicit CountingTensorSink(
                std::vector<TensorLayoutWitness>& witnesses)
                : witnesses_(witnesses) {}

            void write_tensor_payload(
                std::ostream& destination,
                const lfs::core::Tensor& source,
                const lfs::core::Tensor* auxiliary_source,
                const lfs::core::TensorSerializationDescriptor&
                    descriptor) override {
                validate_tensor_source(
                    source, auxiliary_source, descriptor);
                const auto position = destination.tellp();
                if (position == std::streampos(-1)) {
                    throw std::runtime_error(
                        "Cannot locate serialized tensor payload");
                }
                const auto bytes = descriptor.payload_bytes();
                witnesses_.push_back(TensorLayoutWitness{
                    .source_pointer =
                        resolve_source_pointer(source),
                    .source_shape = source.shape(),
                    .source_dtype = source.dtype(),
                    .source_device = source.device(),
                    .source_stream = source.stream(),
                    .source_bytes = source.bytes(),
                    .auxiliary_source_pointer =
                        auxiliary_source
                            ? resolve_source_pointer(
                                  *auxiliary_source)
                            : nullptr,
                    .auxiliary_source_shape =
                        auxiliary_source
                            ? auxiliary_source->shape()
                            : lfs::core::TensorShape{},
                    .auxiliary_source_dtype =
                        auxiliary_source
                            ? auxiliary_source->dtype()
                            : lfs::core::DataType::Float32,
                    .auxiliary_source_device =
                        auxiliary_source
                            ? auxiliary_source->device()
                            : lfs::core::Device::CPU,
                    .auxiliary_source_stream =
                        auxiliary_source
                            ? auxiliary_source->stream()
                            : nullptr,
                    .descriptor = descriptor,
                    .payload_offset =
                        static_cast<std::uint64_t>(
                            static_cast<std::streamoff>(
                                position)),
                    .payload_bytes = bytes,
                });
                if (source.device() ==
                    lfs::core::Device::CUDA) {
                    if (bytes >
                        std::numeric_limits<std::uint64_t>::max() -
                            device_bytes_) {
                        throw std::overflow_error(
                            "Device snapshot byte count overflows");
                    }
                    device_bytes_ += bytes;
                }
                destination.seekp(
                    static_cast<std::streamoff>(bytes),
                    std::ios_base::cur);
            }

            [[nodiscard]] std::uint64_t
            device_bytes() const noexcept {
                return device_bytes_;
            }

            static void validate_tensor_source(
                const lfs::core::Tensor& source,
                const lfs::core::Tensor* auxiliary_source,
                const lfs::core::TensorSerializationDescriptor&
                    descriptor) {
                if (!source.is_valid()) {
                    throw std::runtime_error(
                        "Snapshot tensor source is invalid");
                }
                if (!source.is_contiguous()) {
                    throw std::runtime_error(
                        "Persistent snapshot tensors must be contiguous");
                }
                if (descriptor.encoding ==
                    lfs::core::TensorPayloadEncoding::
                        NativeContiguous) {
                    if (auxiliary_source ||
                        source.shape() !=
                            descriptor.serialized_shape ||
                        source.dtype() != descriptor.dtype ||
                        source.bytes() !=
                            descriptor.payload_bytes()) {
                        throw std::runtime_error(
                            "Native snapshot tensor dimensions do not match serialization");
                    }
                    return;
                }
                if (source.device() !=
                        lfs::core::Device::CUDA ||
                    source.ndim() != 1 ||
                    descriptor.dtype !=
                        lfs::core::DataType::Float32 ||
                    descriptor.serialized_shape.rank() != 3 ||
                    descriptor.serialized_shape[0] !=
                        descriptor.sh_primitives ||
                    descriptor.serialized_shape[1] !=
                        descriptor.sh_coefficients_rest ||
                    descriptor.serialized_shape[2] !=
                        lfs::core::kShChannels ||
                    descriptor.sh_layout_coefficients_rest <
                        descriptor.sh_coefficients_rest) {
                    throw std::runtime_error(
                        "Swizzled SH snapshot dimensions are inconsistent");
                }
                if (descriptor.encoding ==
                    lfs::core::TensorPayloadEncoding::
                        SwizzledShToCanonical) {
                    if (auxiliary_source ||
                        (source.dtype() !=
                             lfs::core::DataType::Float32 &&
                         source.dtype() !=
                             lfs::core::DataType::Float16) ||
                        source.numel() !=
                            lfs::core::sh_swizzled_float_count(
                                descriptor.sh_primitives,
                                descriptor
                                    .sh_layout_coefficients_rest)) {
                        throw std::runtime_error(
                            "Swizzled SH snapshot dimensions are inconsistent");
                    }
                    return;
                }
                if (descriptor.encoding !=
                        lfs::core::TensorPayloadEncoding::
                            QuantizedShToCanonical ||
                    source.dtype() !=
                        lfs::core::DataType::Float16 ||
                    source.numel() !=
                        lfs::core::sh_value_quant::
                            sh_value_u16_count(
                                descriptor.sh_primitives,
                                descriptor
                                    .sh_layout_coefficients_rest) ||
                    !auxiliary_source ||
                    !auxiliary_source->is_valid() ||
                    !auxiliary_source->is_contiguous() ||
                    auxiliary_source->device() !=
                        lfs::core::Device::CUDA ||
                    auxiliary_source->dtype() !=
                        lfs::core::DataType::Float32 ||
                    auxiliary_source->numel() <
                        lfs::core::sh_value_quant::
                                n_bounds_for_prims(
                                    descriptor.sh_primitives) *
                            2) {
                    throw std::runtime_error(
                        "Quantized SH snapshot dimensions are inconsistent");
                }
            }

            static const void* resolve_source_pointer(
                const lfs::core::Tensor& source) {
                // CPU payloads are copied synchronously from the capture-time tensor.
                if (source.device() == lfs::core::Device::CPU)
                    return nullptr;
                return lfs::core::resolve_exportable_device_ptr(
                    source);
            }

        private:
            std::vector<TensorLayoutWitness>& witnesses_;
            std::uint64_t device_bytes_ = 0;
        };

        struct PieceStamp {
            lfs::core::Uuid snapshot_uuid;
            std::uint64_t offset = 0;
            std::uint64_t bytes = 0;
            bool tensor = false;
        };

        std::mutex calibration_mutex;
        double process_pinned_d2h_bytes_per_second = 0.0;

        double percentile_95(std::vector<double> values) {
            if (values.empty()) {
                return 0.0;
            }
            std::ranges::sort(values);
            const double position =
                0.95 * static_cast<double>(
                           values.size() - 1);
            const auto lower =
                static_cast<std::size_t>(position);
            const auto upper =
                std::min(lower + 1, values.size() - 1);
            const double fraction =
                position - static_cast<double>(lower);
            return values[lower] * (1.0 - fraction) +
                   values[upper] * fraction;
        }

        constexpr std::size_t DEVICE_HOLD_ALIGNMENT = 256;
        // Bounds one copy or SH decode into the hold, as a band does for
        // the ring.
        constexpr std::size_t DEVICE_HOLD_PIECE_BYTES =
            256ull * 1024 * 1024;
        constexpr auto DEVICE_HOLD_RELIEF_WAIT =
            std::chrono::seconds(10);

        // Free VRAM a hold leaves to the arena and the next steps.
        [[nodiscard]] std::uint64_t device_hold_keep_bytes(
            const std::uint64_t total_bytes) {
            return std::max<std::uint64_t>(
                2 * lfs::core::MemoryPressureCoordinator::
                        instance()
                            .reserve_bytes(),
                total_bytes / 8);
        }

        // VRAM copy of the snapshot's device bands, taken inside the pause.
        class DeviceHold {
        public:
            DeviceHold() = default;
            DeviceHold(const DeviceHold&) = delete;
            DeviceHold& operator=(const DeviceHold&) = delete;
            DeviceHold(DeviceHold&& other) noexcept {
                *this = std::move(other);
            }
            DeviceHold& operator=(DeviceHold&& other) noexcept {
                if (this != &other) {
                    reset();
                    data_ = std::exchange(other.data_, nullptr);
                    capacity_ = std::exchange(other.capacity_, 0);
                    used_ = std::exchange(other.used_, 0);
                    closed_ = std::exchange(other.closed_, true);
                    stream_ = std::exchange(other.stream_, nullptr);
                }
                return *this;
            }
            ~DeviceHold() { reset(); }

            // No pressure relief: the hold is optional, so a failed
            // allocation only means the ring carries every band.
            [[nodiscard]] static DeviceHold try_allocate(
                const std::uint64_t bytes,
                const cudaStream_t stream) {
                DeviceHold hold;
                void* data = nullptr;
                if (bytes == 0 ||
                    cudaMallocAsync(&data, bytes, stream) !=
                        cudaSuccess) {
                    (void)cudaGetLastError();
                    return hold;
                }
                hold.data_ = static_cast<std::byte*>(data);
                hold.capacity_ = bytes;
                hold.closed_ = false;
                hold.stream_ = stream;
                return hold;
            }

            [[nodiscard]] std::size_t room() const noexcept {
                return closed_ ? 0 : capacity_ - used_;
            }
            [[nodiscard]] std::byte* claim(const std::size_t bytes) noexcept {
                auto* const destination = data_ + used_;
                used_ = std::min(
                    capacity_,
                    (used_ + bytes + DEVICE_HOLD_ALIGNMENT - 1) /
                        DEVICE_HOLD_ALIGNMENT *
                        DEVICE_HOLD_ALIGNMENT);
                return destination;
            }
            void close() noexcept { closed_ = true; }
            explicit operator bool() const noexcept {
                return data_ != nullptr;
            }
            [[nodiscard]] const std::byte* data() const noexcept {
                return data_;
            }
            [[nodiscard]] std::size_t used() const noexcept {
                return used_;
            }
            [[nodiscard]] std::size_t capacity() const noexcept {
                return capacity_;
            }

            void reset() noexcept {
                if (data_) {
                    LFS_CUDA_LOG_TEARDOWN(
                        cudaFreeAsync(data_, stream_), stream_,
                        "free training snapshot device hold");
                }
                data_ = nullptr;
                capacity_ = 0;
                used_ = 0;
                closed_ = true;
                stream_ = nullptr;
            }

        private:
            std::byte* data_ = nullptr;
            std::size_t capacity_ = 0;
            std::size_t used_ = 0;
            bool closed_ = true;
            cudaStream_t stream_ = nullptr;
        };

        struct HeldBand {
            std::size_t hold_offset = 0;
            std::uint64_t destination_offset = 0;
            std::size_t bytes = 0;
        };

        // Holds handed to the issuer. Pressure relief waits until they reach
        // the host; a hold still being filled in the pause is not counted.
        struct DeviceHoldsInFlight {
            std::mutex mutex;
            std::condition_variable drained;
            std::uint64_t bytes = 0;
        };

        DeviceHoldsInFlight& device_holds_in_flight() {
            static DeviceHoldsInFlight holds;
            static std::once_flag registered;
            std::call_once(registered, [] {
                lfs::core::MemoryPressureCoordinator::instance()
                    .register_client(lfs::core::PressureClient{
                        .name = "training-snapshot-device-hold",
                        .priority = 30,
                        .domain = lfs::core::MemoryDomain::CudaDevice,
                        .affinity = lfs::core::PressureAffinity::
                            ImmediateThreadSafe,
                        .estimate =
                            [](const lfs::core::PressureRequest&)
                            -> std::size_t {
                            std::scoped_lock lock(holds.mutex);
                            return holds.bytes;
                        },
                        .shrink =
                            [](const lfs::core::PressureRequest&) {
                                std::unique_lock lock(holds.mutex);
                                const auto held = holds.bytes;
                                const bool drained = holds.drained.wait_for(
                                    lock, DEVICE_HOLD_RELIEF_WAIT,
                                    [] { return holds.bytes == 0; });
                                return lfs::core::ReclaimResult{
                                    .logical_bytes_released =
                                        drained ? held : 0};
                            },
                    });
            });
            return holds;
        }

    } // namespace

    TrainingStepRegressionTracker::
        TrainingStepRegressionTracker(
            const std::size_t window_size)
        : window_size_(window_size) {
        if (window_size_ == 0) {
            throw std::invalid_argument(
                "Training step regression window must be non-zero");
        }
    }

    TrainingStepWindowMetrics
    TrainingStepRegressionTracker::summarize(
        const std::deque<Sample>& samples) const noexcept {
        TrainingStepWindowMetrics result;
        if (samples.empty()) {
            return result;
        }
        result.first_iteration =
            samples.front().iteration;
        result.last_iteration =
            samples.back().iteration;
        result.sample_count = samples.size();
        result.mean_ms =
            std::accumulate(
                samples.begin(), samples.end(), 0.0,
                [](const double sum,
                   const Sample& sample) {
                    return sum + sample.elapsed_ms;
                }) /
            static_cast<double>(samples.size());
        return result;
    }

    void TrainingStepRegressionTracker::observe(
        const int iteration,
        const double elapsed_ms,
        const bool topology_changed) {
        if (!(elapsed_ms >= 0.0) ||
            !std::isfinite(elapsed_ms)) {
            return;
        }
        if (topology_changed) {
            steady_run_.clear();
            if (armed_ &&
                iteration > snapshot_iteration_ &&
                !metrics_.gate_evaluated) {
                post_resume_run_.clear();
                metrics_.post_resume = {};
            }
            return;
        }

        steady_run_.push_back({
            .iteration = iteration,
            .elapsed_ms = elapsed_ms,
        });
        if (steady_run_.size() > window_size_) {
            steady_run_.pop_front();
        }
        if (steady_run_.size() == window_size_) {
            latest_steady_window_ =
                summarize(steady_run_);
        }

        if (!armed_ ||
            iteration <= snapshot_iteration_ ||
            metrics_.gate_evaluated) {
            return;
        }
        post_resume_run_.push_back({
            .iteration = iteration,
            .elapsed_ms = elapsed_ms,
        });
        metrics_.post_resume =
            summarize(post_resume_run_);
        if (post_resume_run_.size() != window_size_) {
            return;
        }
        if (metrics_.pre_snapshot.sample_count !=
                window_size_ ||
            !(metrics_.pre_snapshot.mean_ms > 0.0)) {
            return;
        }
        metrics_.regression_percent =
            (metrics_.post_resume.mean_ms /
                 metrics_.pre_snapshot.mean_ms -
             1.0) *
            100.0;
        metrics_.gate_evaluated = true;
        metrics_.within_gate =
            metrics_.regression_percent <= 10.0;
    }

    void TrainingStepRegressionTracker::arm_after_snapshot(
        const int snapshot_iteration) {
        snapshot_iteration_ = snapshot_iteration;
        post_resume_run_.clear();
        metrics_ = {};
        if (latest_steady_window_) {
            metrics_.pre_snapshot =
                *latest_steady_window_;
        }
        armed_ = true;
    }

    TrainingStepRegressionMetrics
    TrainingStepRegressionTracker::metrics() const noexcept {
        return metrics_;
    }

    void TrainingStepRegressionTracker::reset() noexcept {
        steady_run_.clear();
        latest_steady_window_.reset();
        post_resume_run_.clear();
        metrics_ = {};
        snapshot_iteration_ = 0;
        armed_ = false;
    }

    struct PreparedTrainingSnapshot::Impl {
        lfs::core::Uuid snapshot_uuid;
        int planned_iteration = 0;
        std::uint64_t baseline_rss_bytes = 0;
        std::uint64_t checkpoint_bytes = 0;
        std::uint64_t device_snapshot_bytes = 0;
        std::vector<TensorLayoutWitness> layout;
        std::shared_ptr<lfs::io::project::SegmentedPayload> staging;
        TrainingSnapshotPauseMetrics metrics;
    };

    struct PendingTrainingSnapshot::Impl {
        mutable std::mutex mutex;
        std::condition_variable drained_condition;
        std::shared_ptr<lfs::io::project::SegmentedPayload> staging;
        TrainingSnapshotPauseMetrics metrics;
        std::vector<PieceStamp> stamps;
        std::size_t outstanding_drains = 0;
        std::uint64_t baseline_rss_bytes = 0;
        bool issuing_complete = false;
        bool drained = false;
        bool completion_recorded = false;
        std::string error;
        Clock::time_point pause_end;
    };

    struct TrainingSnapshotService::Impl {
        struct DrainSegment {
            std::size_t pinned_offset = 0;
            std::uint64_t destination_offset = 0;
            std::size_t bytes = 0;
        };

        struct DrainTask {
            std::shared_ptr<PendingTrainingSnapshot::Impl>
                capture;
            std::vector<DrainSegment> segments;
        };

        struct RingSlot {
            void* pinned = nullptr;
            cudaEvent_t d2h_complete = nullptr;
            bool busy = false;
            std::optional<DrainTask> task;
        };

        explicit Impl(TrainingSnapshotServiceConfig value)
            : config(std::move(value)) {
            if (config.ring_slots == 0 ||
                config.band_bytes == 0 ||
                config.calibration_bytes == 0 ||
                config.calibration_iterations <= 0 ||
                config.ring_slots >
                    std::numeric_limits<std::uint64_t>::max() /
                        config.band_bytes ||
                config.ring_slots * config.band_bytes >
                    MAX_PINNED_RING_BYTES) {
                throw std::invalid_argument(
                    "Snapshot ring must be non-zero and no larger than 512 MiB");
            }
        }

        ~Impl() {
            shutdown();
        }

        void initialize_resources(
            const std::vector<TensorLayoutWitness>& layout,
            const std::span<const cudaStream_t>
                mutating_streams) {
            if (!d2h_stream) {
                require_cuda(
                    cudaStreamCreateWithFlags(
                        &d2h_stream,
                        cudaStreamNonBlocking),
                    "create snapshot D2H stream");
            }
            ensure_device_scratch();
            calibrate_once(layout, mutating_streams);
            device_scratch.reset();
            if (slots.empty()) {
                slots.resize(config.ring_slots);
                for (auto& slot : slots) {
                    require_cuda(
                        cudaHostAlloc(
                            &slot.pinned,
                            config.band_bytes,
                            cudaHostAllocPortable),
                        "allocate snapshot pinned ring");
                    std::memset(
                        slot.pinned, 0,
                        config.band_bytes);
                    require_cuda(
                        cudaEventCreateWithFlags(
                            &slot.d2h_complete,
                            cudaEventDisableTiming | cudaEventBlockingSync),
                        "create snapshot band event");
                }
                start_copy_workers();
                drain_thread = std::jthread(
                    [this](std::stop_token stop) {
                        drain_loop(stop);
                    });
            }
        }

        // Sized from free VRAM at the safe point, keeping room for the arena
        // and the next steps; any smaller fit is still taken.
        [[nodiscard]] DeviceHold allocate_device_hold(
            const PreparedTrainingSnapshot::Impl& prepared) {
            if (prepared.device_snapshot_bytes == 0 ||
                config.device_hold_max_bytes == 0) {
                return {};
            }
            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) !=
                cudaSuccess) {
                (void)cudaGetLastError();
                return {};
            }
            // Every piece may be padded up to the alignment.
            const std::uint64_t pieces =
                prepared.layout.size() +
                prepared.device_snapshot_bytes /
                    DEVICE_HOLD_PIECE_BYTES +
                1;
            const std::uint64_t wanted = std::min<std::uint64_t>(
                config.device_hold_max_bytes,
                prepared.device_snapshot_bytes +
                    DEVICE_HOLD_ALIGNMENT * pieces);
            const auto keep = device_hold_keep_bytes(total_bytes);
            const std::uint64_t budget =
                free_bytes > keep ? free_bytes - keep : 0;
            const auto bytes = std::min(wanted, budget);
            if (bytes <
                std::min<std::uint64_t>(wanted, config.band_bytes)) {
                return {};
            }
            return DeviceHold::try_allocate(bytes, d2h_stream);
        }

        void ensure_device_scratch() {
            if (device_scratch) {
                return;
            }
            device_scratch.allocate(
                config.band_bytes,
                d2h_stream,
                "training.snapshot.device_scratch");
        }

        void calibrate_once(
            const std::vector<TensorLayoutWitness>& layout,
            const std::span<const cudaStream_t>
                mutating_streams) {
            std::scoped_lock lock(calibration_mutex);
            if (process_pinned_d2h_bytes_per_second > 0.0) {
                measured_bandwidth =
                    process_pinned_d2h_bytes_per_second;
                return;
            }
            std::set<cudaStream_t> streams;
            for (const auto stream : mutating_streams) {
                if (stream) {
                    streams.insert(stream);
                }
            }
            for (const auto& witness : layout) {
                if (witness.source_device ==
                        lfs::core::Device::CUDA &&
                    witness.source_stream) {
                    streams.insert(witness.source_stream);
                }
                if (witness.auxiliary_source_device ==
                        lfs::core::Device::CUDA &&
                    witness.auxiliary_source_stream) {
                    streams.insert(
                        witness.auxiliary_source_stream);
                }
            }
            for (const auto stream : streams) {
                require_cuda(
                    cudaStreamSynchronize(stream),
                    "sync snapshot calibration mutating stream");
            }
            const auto source = std::ranges::max_element(
                layout, std::less{},
                [](const TensorLayoutWitness& witness) {
                    return witness.source_device ==
                                       lfs::core::Device::CUDA &&
                                   witness.source_pointer &&
                                   witness.payload_bytes > 0
                               ? source_raw_bytes(witness)
                               : std::uint64_t{0};
                });
            if (source == layout.end() ||
                source->source_device !=
                    lfs::core::Device::CUDA ||
                !source->source_pointer ||
                source->payload_bytes == 0) {
                measured_bandwidth =
                    std::numeric_limits<double>::infinity();
                return;
            }
            const auto bytes = static_cast<std::size_t>(
                std::min<std::uint64_t>(
                    std::min<std::uint64_t>(
                        config.calibration_bytes,
                        config.band_bytes),
                    source->source_device ==
                            lfs::core::Device::CUDA
                        ? source_raw_bytes(*source)
                        : 0));
            if (bytes == 0) {
                throw std::runtime_error(
                    "Snapshot calibration found no CUDA source bytes");
            }
            if (!device_scratch) {
                throw std::runtime_error(
                    "Snapshot calibration requires device scratch");
            }

            void* pinned = nullptr;
            cudaEvent_t begin = nullptr;
            cudaEvent_t end = nullptr;
            try {
                require_cuda(
                    cudaHostAlloc(
                        &pinned, bytes,
                        cudaHostAllocPortable),
                    "allocate D2H calibration pin");
                require_cuda(
                    cudaEventCreate(&begin),
                    "create D2H calibration begin event");
                require_cuda(
                    cudaEventCreate(&end),
                    "create D2H calibration end event");
                issue_device_to_pinned(
                    pinned, source->source_pointer, bytes);
                require_cuda(
                    cudaStreamSynchronize(d2h_stream),
                    "finish D2H calibration warmup");
                require_cuda(
                    cudaEventRecord(begin, d2h_stream),
                    "record D2H calibration begin");
                for (int iteration = 0;
                     iteration <
                     config.calibration_iterations;
                     ++iteration) {
                    issue_device_to_pinned(
                        pinned, source->source_pointer,
                        bytes);
                }
                require_cuda(
                    cudaEventRecord(end, d2h_stream),
                    "record D2H calibration end");
                require_cuda(
                    cudaEventSynchronize(end),
                    "wait D2H calibration");
                float elapsed_ms = 0.0f;
                require_cuda(
                    cudaEventElapsedTime(
                        &elapsed_ms, begin, end),
                    "read D2H calibration time");
                if (!(elapsed_ms > 0.0f)) {
                    throw std::runtime_error(
                        "Pinned D2H calibration duration is zero");
                }
                process_pinned_d2h_bytes_per_second =
                    static_cast<double>(bytes) *
                    config.calibration_iterations /
                    (static_cast<double>(elapsed_ms) /
                     1000.0);
                measured_bandwidth =
                    process_pinned_d2h_bytes_per_second;
            } catch (...) {
                if (end)
                    cudaEventDestroy(end);
                if (begin)
                    cudaEventDestroy(begin);
                if (pinned)
                    cudaFreeHost(pinned);
                throw;
            }
            require_cuda(
                cudaEventDestroy(end),
                "destroy D2H calibration end event");
            require_cuda(
                cudaEventDestroy(begin),
                "destroy D2H calibration begin event");
            require_cuda(
                cudaFreeHost(pinned),
                "free D2H calibration pin");
        }

        static std::uint64_t source_raw_bytes(
            const TensorLayoutWitness& witness) {
            return witness.source_bytes;
        }

        [[nodiscard]] std::size_t
        reserve_ring_slot() {
            std::unique_lock lock(ring_mutex);
            if (slots.empty()) {
                throw std::runtime_error(
                    "Snapshot ring is not initialized");
            }
            const auto slot_index =
                next_slot++ % slots.size();
            ring_condition.wait(
                lock, [&] {
                    return !slots[slot_index].busy;
                });
            auto& slot = slots[slot_index];
            if (slot.task) {
                throw std::runtime_error(
                    "Free snapshot ring slot retained a drain task");
            }
            slot.busy = true;
            return slot_index;
        }

        void issue_device_to_pinned(
            void* pinned_destination,
            const void* source,
            const std::size_t bytes) {
            if (!device_scratch || bytes > config.band_bytes) {
                throw std::runtime_error(
                    "Snapshot D2H scratch is missing or undersized");
            }
            require_cuda(
                cudaMemcpyAsync(
                    device_scratch.get(), source, bytes,
                    cudaMemcpyDeviceToDevice,
                    d2h_stream),
                "stage snapshot bytes through device scratch");
            require_cuda(
                cudaMemcpyAsync(
                    pinned_destination, device_scratch.get(), bytes,
                    cudaMemcpyDeviceToHost,
                    d2h_stream),
                "issue packed snapshot D2H");
        }

        void issue_native_to_slot(
            const std::size_t slot_index,
            const std::size_t pinned_offset,
            const void* source,
            const std::size_t bytes) {
            validate_slot_range(
                slot_index, pinned_offset, bytes);
            issue_device_to_pinned(
                static_cast<std::byte*>(
                    slots[slot_index].pinned) +
                    pinned_offset,
                source, bytes);
        }

        void issue_native_to_device(
            void* destination,
            const void* source,
            const std::size_t bytes) {
            require_cuda(
                cudaMemcpyAsync(
                    destination, source, bytes,
                    cudaMemcpyDeviceToDevice,
                    d2h_stream),
                "hold snapshot bytes in VRAM");
        }

        void issue_sh_to_slot(
            const std::size_t slot_index,
            const std::size_t pinned_offset,
            const TensorLayoutWitness& witness,
            const std::uint64_t tensor_byte_offset,
            const std::size_t bytes) {
            validate_slot_range(
                slot_index, pinned_offset, bytes);
            if (!device_scratch) {
                throw std::runtime_error(
                    "Snapshot D2H scratch is missing");
            }
            decode_sh_to_device(
                static_cast<float*>(device_scratch.get()),
                witness, tensor_byte_offset, bytes);
            require_cuda(
                cudaMemcpyAsync(
                    static_cast<std::byte*>(
                        slots[slot_index].pinned) +
                        pinned_offset,
                    device_scratch.get(), bytes,
                    cudaMemcpyDeviceToHost,
                    d2h_stream),
                "issue packed SH snapshot D2H");
        }

        void decode_sh_to_device(
            float* destination,
            const TensorLayoutWitness& witness,
            const std::uint64_t tensor_byte_offset,
            const std::size_t bytes) {
            if (tensor_byte_offset % sizeof(float) != 0 ||
                bytes % sizeof(float) != 0) {
                throw std::runtime_error(
                    "Bounded SH snapshot band is misaligned");
            }
            const auto encoding =
                witness.descriptor.encoding;
            if (encoding ==
                lfs::core::TensorPayloadEncoding::
                    QuantizedShToCanonical) {
                lfs::core::sh_value_quant::
                    decode_shN_u16_range_to_canonical(
                        static_cast<const std::uint16_t*>(
                            witness.source_pointer),
                        static_cast<const float*>(
                            witness
                                .auxiliary_source_pointer),
                        destination,
                        tensor_byte_offset /
                            sizeof(float),
                        bytes / sizeof(float),
                        witness.descriptor.sh_primitives,
                        witness.descriptor
                            .sh_coefficients_rest,
                        witness.descriptor
                            .sh_layout_coefficients_rest,
                        d2h_stream);
            } else if (encoding ==
                           lfs::core::
                               TensorPayloadEncoding::
                                   SwizzledShToCanonical &&
                       witness.source_dtype ==
                           lfs::core::DataType::Float16) {
                lfs::core::sh_value_quant::
                    decode_shN_f16_range_to_canonical(
                        static_cast<const std::uint16_t*>(
                            witness.source_pointer),
                        destination,
                        tensor_byte_offset /
                            sizeof(float),
                        bytes / sizeof(float),
                        witness.descriptor.sh_primitives,
                        witness.descriptor
                            .sh_coefficients_rest,
                        witness.descriptor
                            .sh_layout_coefficients_rest,
                        d2h_stream);
            } else if (encoding ==
                       lfs::core::TensorPayloadEncoding::
                           SwizzledShToCanonical) {
                lfs::core::
                    undo_reorder_sh_range_from_swizzled(
                        static_cast<const float*>(
                            witness.source_pointer),
                        destination,
                        tensor_byte_offset /
                            sizeof(float),
                        bytes / sizeof(float),
                        witness.descriptor.sh_primitives,
                        witness.descriptor
                            .sh_coefficients_rest,
                        witness.descriptor
                            .sh_layout_coefficients_rest,
                        d2h_stream);
            } else {
                throw std::runtime_error(
                    "Unsupported SH snapshot encoding");
            }
        }

        [[nodiscard]] cudaEvent_t submit_ring_slot(
            const std::size_t slot_index,
            const std::shared_ptr<
                PendingTrainingSnapshot::Impl>& capture,
            std::vector<DrainSegment> segments) {
            if (slot_index >= slots.size() ||
                segments.empty()) {
                throw std::invalid_argument(
                    "Packed snapshot band is empty or invalid");
            }
            std::size_t packed_bytes = 0;
            for (const auto& segment : segments) {
                if (segment.pinned_offset !=
                        packed_bytes ||
                    segment.destination_offset >
                        capture->staging->size() ||
                    segment.bytes >
                        capture->staging->size() -
                            segment
                                .destination_offset) {
                    throw std::invalid_argument(
                        "Packed snapshot band segments are inconsistent");
                }
                validate_slot_range(
                    slot_index,
                    segment.pinned_offset,
                    segment.bytes);
                packed_bytes += segment.bytes;
            }
            auto& slot = slots[slot_index];
            require_cuda(
                cudaEventRecord(
                    slot.d2h_complete, d2h_stream),
                "record packed snapshot D2H band");
            {
                std::scoped_lock lock(ring_mutex);
                if (!slot.busy || slot.task) {
                    throw std::runtime_error(
                        "Packed snapshot ring slot ownership changed");
                }
                slot.task = DrainTask{
                    .capture = capture,
                    .segments = std::move(segments),
                };
                {
                    std::scoped_lock capture_lock(
                        capture->mutex);
                    ++capture->outstanding_drains;
                }
                drain_queue.push_back(slot_index);
            }
            const auto event = slot.d2h_complete;
            ring_condition.notify_all();
            return event;
        }

        void cancel_ring_slot(
            const std::size_t slot_index) noexcept {
            if (slot_index >= slots.size()) {
                return;
            }
            LFS_CUDA_LOG_TEARDOWN(
                cudaStreamSynchronize(d2h_stream),
                d2h_stream,
                "cancel unsubmitted training snapshot ring slot");
            {
                std::scoped_lock lock(ring_mutex);
                auto& slot = slots[slot_index];
                if (!slot.task) {
                    slot.busy = false;
                }
            }
            ring_condition.notify_all();
        }

        void validate_slot_range(
            const std::size_t slot_index,
            const std::size_t pinned_offset,
            const std::size_t bytes) const {
            if (slot_index >= slots.size() ||
                bytes == 0 ||
                pinned_offset > config.band_bytes ||
                bytes > config.band_bytes -
                            pinned_offset) {
                throw std::invalid_argument(
                    "Packed snapshot D2H range is invalid");
            }
        }

        struct CopyPiece {
            std::byte* destination = nullptr;
            const std::byte* source = nullptr;
            std::size_t bytes = 0;
        };

        void start_copy_workers() {
            if (!copy_workers_.empty()) {
                return;
            }
            const std::size_t total_threads =
                std::clamp<std::size_t>(std::thread::hardware_concurrency() / 3, 1, 6);
            if (total_threads <= 1) {
                return;
            }
            copy_stop_ = false;
            const std::size_t helper_count = total_threads - 1;
            copy_workers_.reserve(helper_count);
            try {
                for (std::size_t i = 0; i < helper_count; ++i) {
                    copy_workers_.emplace_back([this] { copy_worker_loop(); });
                }
            } catch (const std::system_error&) {
                // Fewer persistent helpers only slow the copy.
            }
        }

        void stop_copy_workers() {
            if (copy_workers_.empty()) {
                return;
            }
            {
                std::scoped_lock lock(copy_mutex_);
                copy_stop_ = true;
            }
            copy_cv_.notify_all();
            copy_workers_.clear();
        }

        void copy_worker_loop() {
            std::uint64_t seen_generation = 0;
            while (true) {
                const std::vector<CopyPiece>* pieces = nullptr;
                {
                    std::unique_lock lock(copy_mutex_);
                    copy_cv_.wait(lock, [&] {
                        return copy_stop_ || copy_generation_ != seen_generation;
                    });
                    if (copy_stop_) {
                        return;
                    }
                    seen_generation = copy_generation_;
                    pieces = copy_pieces_;
                }
                if (pieces) {
                    const std::size_t count = pieces->size();
                    for (std::size_t index; (index = copy_next_index_.fetch_add(1, std::memory_order_relaxed)) < count;) {
                        const auto& piece = (*pieces)[index];
                        non_temporal_copy(piece.destination, piece.source, piece.bytes);
                    }
                }
                bool notify_done = false;
                {
                    std::scoped_lock lock(copy_mutex_);
                    if (copy_active_workers_ > 0) {
                        --copy_active_workers_;
                    }
                    notify_done = (copy_active_workers_ == 0);
                }
                if (notify_done) {
                    copy_done_cv_.notify_one();
                }
            }
        }

        // The staging is fresh memory, so one copying thread is bound by
        // first-touch page faults at about a sixth of memory bandwidth.
        // While the ring is full the safe point waits on this copy.
        void copy_band_to_staging(
            const DrainTask& task,
            const std::byte* pinned) {
            std::vector<CopyPiece> pieces;
            for (const auto& segment : task.segments) {
                for (std::size_t done = 0; done < segment.bytes;) {
                    const auto window = task.capture->staging->window(
                        segment.destination_offset + done);
                    const std::size_t bytes = std::min(
                        {window.size(), segment.bytes - done, DRAIN_COPY_PIECE_BYTES});
                    pieces.push_back({window.data(), pinned + segment.pinned_offset + done, bytes});
                    done += bytes;
                }
            }
            if (pieces.empty()) {
                return;
            }
            if (copy_workers_.empty() || pieces.size() <= 1) {
                for (const auto& piece : pieces) {
                    non_temporal_copy(piece.destination, piece.source, piece.bytes);
                }
                return;
            }
            {
                std::scoped_lock lock(copy_mutex_);
                copy_pieces_ = &pieces;
                copy_next_index_.store(0, std::memory_order_relaxed);
                copy_active_workers_ = copy_workers_.size();
                ++copy_generation_;
            }
            copy_cv_.notify_all();
            const std::size_t count = pieces.size();
            for (std::size_t index; (index = copy_next_index_.fetch_add(1, std::memory_order_relaxed)) < count;) {
                const auto& piece = pieces[index];
                non_temporal_copy(piece.destination, piece.source, piece.bytes);
            }
            {
                std::unique_lock lock(copy_mutex_);
                copy_done_cv_.wait(lock, [&] { return copy_active_workers_ == 0; });
                copy_pieces_ = nullptr;
            }
        }

        void drain_loop(const std::stop_token stop) {
            while (true) {
                std::size_t slot_index = 0;
                {
                    std::unique_lock lock(ring_mutex);
                    ring_condition.wait(
                        lock, [&] {
                            return !drain_queue.empty() ||
                                   stop.stop_requested();
                        });
                    if (drain_queue.empty() &&
                        stop.stop_requested()) {
                        return;
                    }
                    slot_index = drain_queue.front();
                    drain_queue.pop_front();
                }

                auto& slot = slots[slot_index];
                auto task = std::move(*slot.task);
                std::string error;
                const auto event_status =
                    cudaEventSynchronize(
                        slot.d2h_complete);
                if (event_status == cudaSuccess) {
                    copy_band_to_staging(
                        task, static_cast<const std::byte*>(slot.pinned));
                } else {
                    error = std::format(
                        "snapshot drain event: {}",
                        cudaGetErrorString(event_status));
                }

                bool finalize = false;
                {
                    std::scoped_lock lock(
                        task.capture->mutex);
                    if (!error.empty() &&
                        task.capture->error.empty()) {
                        task.capture->error =
                            std::move(error);
                    }
                    if (task.capture
                            ->outstanding_drains == 0) {
                        task.capture->error =
                            "Snapshot drain accounting underflow";
                    } else {
                        --task.capture
                              ->outstanding_drains;
                    }
                    finalize =
                        task.capture->issuing_complete &&
                        task.capture
                                ->outstanding_drains ==
                            0;
                }
                {
                    std::scoped_lock lock(ring_mutex);
                    slot.task.reset();
                    slot.busy = false;
                }
                ring_condition.notify_all();
                if (finalize) {
                    finalize_capture(task.capture);
                }
            }
        }

        // Moves the held bands through the ring once training has resumed.
        void issue_held_bands(
            const std::shared_ptr<
                PendingTrainingSnapshot::Impl>& capture,
            const DeviceHold& hold,
            const std::vector<HeldBand>& bands) {
            std::optional<std::size_t> slot;
            std::size_t slot_bytes = 0;
            std::vector<DrainSegment> segments;
            try {
                for (const auto& band : bands) {
                    std::size_t offset = 0;
                    while (offset < band.bytes) {
                        if (!slot) {
                            slot = reserve_ring_slot();
                            slot_bytes = 0;
                            segments.clear();
                        }
                        const auto count = std::min(
                            config.band_bytes - slot_bytes,
                            band.bytes - offset);
                        require_cuda(
                            cudaMemcpyAsync(
                                static_cast<std::byte*>(
                                    slots[*slot].pinned) +
                                    slot_bytes,
                                hold.data() + band.hold_offset +
                                    offset,
                                count, cudaMemcpyDeviceToHost,
                                d2h_stream),
                            "issue held snapshot D2H");
                        segments.push_back(DrainSegment{
                            .pinned_offset = slot_bytes,
                            .destination_offset =
                                band.destination_offset + offset,
                            .bytes = count,
                        });
                        slot_bytes += count;
                        offset += count;
                        if (slot_bytes == config.band_bytes) {
                            (void)submit_ring_slot(
                                *slot, capture,
                                std::move(segments));
                            slot.reset();
                        }
                    }
                }
                if (slot) {
                    (void)submit_ring_slot(
                        *slot, capture, std::move(segments));
                    slot.reset();
                }
            } catch (const std::exception& error) {
                // LFS-CENSUS-OK(empty-catch): the capture error fails the snapshot at finalize.
                if (slot) {
                    cancel_ring_slot(*slot);
                }
                std::scoped_lock lock(capture->mutex);
                if (capture->error.empty()) {
                    capture->error = std::format(
                        "Issue held training snapshot failed: {}",
                        error.what());
                }
            }
        }

        void finish_held_capture(
            const std::shared_ptr<
                PendingTrainingSnapshot::Impl>& capture,
            DeviceHold& hold,
            const std::vector<HeldBand>& bands,
            const std::uint64_t held_bytes) {
            issue_held_bands(capture, hold, bands);
            // Freed in stream order behind the D2H; the sync returns the
            // pages to the driver.
            hold.reset();
            LFS_CUDA_LOG_TEARDOWN(
                cudaStreamSynchronize(d2h_stream), d2h_stream,
                "release training snapshot device hold");
            auto& in_flight = device_holds_in_flight();
            {
                std::scoped_lock lock(in_flight.mutex);
                in_flight.bytes -= held_bytes;
            }
            in_flight.drained.notify_all();
            mark_issuing_complete(capture);
        }

        void start_hold_issuer(
            const std::shared_ptr<
                PendingTrainingSnapshot::Impl>& capture,
            DeviceHold hold,
            std::vector<HeldBand> bands) {
            if (hold_issuer.joinable()) {
                hold_issuer.join();
            }
            const std::uint64_t held_bytes = hold.capacity();
            auto& in_flight = device_holds_in_flight();
            {
                std::scoped_lock lock(in_flight.mutex);
                in_flight.bytes += held_bytes;
            }
            // Shared, so a failed thread start still owns both here.
            auto shared_hold =
                std::make_shared<DeviceHold>(std::move(hold));
            auto shared_bands =
                std::make_shared<std::vector<HeldBand>>(
                    std::move(bands));
            try {
                hold_issuer = std::jthread(
                    [this, capture, shared_hold, shared_bands,
                     held_bytes] {
                        finish_held_capture(
                            capture, *shared_hold, *shared_bands,
                            held_bytes);
                    });
            } catch (const std::system_error&) {
                // No thread: issue here, as the ring path would have.
                finish_held_capture(
                    capture, *shared_hold, *shared_bands,
                    held_bytes);
            }
        }

        void mark_issuing_complete(
            const std::shared_ptr<
                PendingTrainingSnapshot::Impl>& capture) {
            bool finalize = false;
            {
                std::scoped_lock lock(capture->mutex);
                capture->issuing_complete = true;
                finalize =
                    capture->outstanding_drains == 0;
            }
            if (finalize) {
                finalize_capture(capture);
            }
        }

        void finalize_capture(
            const std::shared_ptr<
                PendingTrainingSnapshot::Impl>& capture) {
            TrainingSnapshotPauseMetrics completed;
            bool record = false;
            {
                std::scoped_lock lock(capture->mutex);
                if (capture->completion_recorded) {
                    return;
                }
                capture->completion_recorded = true;
                // Held bands reach the staging after the pause, so its pages
                // are all touched only once the drain ends.
                const auto drained_rss = read_rss_bytes();
                if (drained_rss >= capture->baseline_rss_bytes) {
                    capture->metrics.host_rss_delta_bytes = std::max(
                        capture->metrics.host_rss_delta_bytes,
                        drained_rss - capture->baseline_rss_bytes);
                }
                capture->metrics.host_ram_within_gate =
                    capture->metrics.host_rss_delta_bytes <=
                    capture->metrics.checkpoint_bytes +
                        HOST_MEMORY_GATE_HEADROOM_BYTES;
                capture->metrics.final_drain_ms =
                    Milliseconds(
                        Clock::now() -
                        capture->pause_end)
                        .count();
                bool consistent =
                    capture->error.empty() &&
                    !capture->stamps.empty();
                std::size_t tensor_count = 0;
                std::size_t cpu_count = 0;
                for (const auto& stamp :
                     capture->stamps) {
                    consistent =
                        consistent &&
                        stamp.snapshot_uuid ==
                            capture->metrics
                                .snapshot_uuid &&
                        stamp.offset <=
                            capture->staging->size() &&
                        stamp.bytes <=
                            capture->staging->size() -
                                stamp.offset;
                    tensor_count += stamp.tensor ? 1 : 0;
                    cpu_count += stamp.tensor ? 0 : 1;
                }
                capture->metrics.tensor_piece_count =
                    tensor_count;
                capture->metrics.cpu_piece_count =
                    cpu_count;
                capture->metrics.consistency_proven =
                    consistent && tensor_count > 0 &&
                    cpu_count > 0;
                if (!capture->metrics
                         .consistency_proven &&
                    capture->error.empty()) {
                    capture->error =
                        "Snapshot UUID consistency proof failed";
                }
                capture->drained = true;
                completed = capture->metrics;
                record = capture->error.empty();
            }
            capture->drained_condition.notify_all();
            std::scoped_lock lock(metrics_mutex);
            active_capture = false;
            if (record) {
                ++aggregate.completed_snapshots;
                aggregate.last = completed;
                pause_samples.push_back(
                    completed.pause_ms);
                aggregate.pause_p95_ms =
                    percentile_95(
                        pause_samples);
                aggregate.p95_n =
                    pause_samples.size();
            }
        }

        void shutdown() {
            // The issuer needs the drain to free ring slots.
            if (hold_issuer.joinable()) {
                hold_issuer.join();
            }
            if (drain_thread.joinable()) {
                {
                    // Under the mutex, so the drain thread between its predicate check and
                    // its wait cannot miss the stop and sleep through the notify.
                    std::scoped_lock lock(ring_mutex);
                    drain_thread.request_stop();
                }
                ring_condition.notify_all();
                drain_thread.join();
            }
            stop_copy_workers();
            if (device_scratch && d2h_stream) {
                LFS_CUDA_LOG_TEARDOWN(
                    cudaStreamSynchronize(d2h_stream),
                    d2h_stream,
                    "training snapshot device scratch teardown sync");
            }
            device_scratch.reset();
            for (auto& slot : slots) {
                if (slot.d2h_complete) {
                    LFS_CUDA_LOG_TEARDOWN(
                        cudaEventDestroy(
                            slot.d2h_complete),
                        d2h_stream,
                        "training snapshot band event teardown");
                }
                if (slot.pinned) {
                    LFS_CUDA_LOG_TEARDOWN(
                        cudaFreeHost(slot.pinned),
                        d2h_stream,
                        "training snapshot pinned band teardown");
                }
            }
            slots.clear();
            if (d2h_stream) {
                LFS_CUDA_LOG_STREAM_DESTROY(d2h_stream, "training snapshot D2H stream teardown");
                d2h_stream = nullptr;
            }
        }

        TrainingSnapshotServiceConfig config;
        bool initialized = false;
        double initialization_ms = 0.0;
        cudaStream_t d2h_stream = nullptr;
        cuda_scratch::DeviceBuffer device_scratch;
        std::vector<RingSlot> slots;
        std::size_t next_slot = 0;
        std::mutex ring_mutex;
        std::condition_variable ring_condition;
        std::deque<std::size_t> drain_queue;
        std::jthread drain_thread;
        std::jthread hold_issuer;
        std::mutex copy_mutex_;
        std::condition_variable copy_cv_;
        std::condition_variable copy_done_cv_;
        std::vector<std::jthread> copy_workers_;
        const std::vector<CopyPiece>* copy_pieces_ = nullptr;
        std::atomic<std::size_t> copy_next_index_{0};
        std::size_t copy_active_workers_ = 0;
        std::uint64_t copy_generation_ = 0;
        bool copy_stop_ = false;
        double measured_bandwidth = 0.0;

        mutable std::mutex metrics_mutex;
        bool active_capture = false;
        TrainingSnapshotServiceMetrics aggregate;
        std::vector<double> pause_samples;
    };

    namespace {

        class MemoryStreamBuffer final
            : public std::streambuf {
        public:
            MemoryStreamBuffer(
                std::shared_ptr<
                    PendingTrainingSnapshot::Impl>
                    capture,
                const lfs::core::Uuid& snapshot_uuid)
                : capture_(std::move(capture)),
                  snapshot_uuid_(snapshot_uuid) {}

            [[nodiscard]] bool exceeded_capacity() const { return exceeded_capacity_; }

        protected:
            std::streamsize xsputn(
                const char* source,
                const std::streamsize count) override {
                if (count < 0)
                    return 0;
                if (static_cast<std::uint64_t>(count) > capture_->staging->size() - cursor_) {
                    exceeded_capacity_ = true;
                    return 0;
                }
                if (count > 0) {
                    for (std::size_t done = 0; done < static_cast<std::size_t>(count);) {
                        const auto window = capture_->staging->window(cursor_ + done);
                        const std::size_t bytes =
                            std::min(window.size(), static_cast<std::size_t>(count) - done);
                        std::memcpy(window.data(), source + done, bytes);
                        done += bytes;
                    }
                    add_stamp(
                        cursor_,
                        static_cast<std::uint64_t>(
                            count),
                        false);
                    cursor_ +=
                        static_cast<std::uint64_t>(
                            count);
                }
                return count;
            }

            int_type overflow(const int_type character) override {
                if (traits_type::eq_int_type(
                        character, traits_type::eof())) {
                    return traits_type::not_eof(character);
                }
                const char byte =
                    traits_type::to_char_type(character);
                return xsputn(&byte, 1) == 1
                           ? character
                           : traits_type::eof();
            }

            pos_type seekoff(
                const off_type offset,
                const std::ios_base::seekdir direction,
                const std::ios_base::openmode mode) override {
                if ((mode & std::ios_base::out) == 0) {
                    return pos_type(off_type(-1));
                }
                std::int64_t base = 0;
                if (direction == std::ios_base::beg) {
                    base = 0;
                } else if (direction == std::ios_base::cur) {
                    base = static_cast<std::int64_t>(
                        cursor_);
                } else if (direction == std::ios_base::end) {
                    base = static_cast<std::int64_t>(
                        capture_->staging->size());
                }
                if (offset < -base) {
                    return pos_type(off_type(-1));
                }
                const auto next =
                    static_cast<std::uint64_t>(
                        base + offset);
                if (next >
                    capture_->staging->size()) {
                    return pos_type(off_type(-1));
                }
                cursor_ = next;
                return pos_type(
                    static_cast<off_type>(cursor_));
            }

            pos_type seekpos(
                const pos_type position,
                const std::ios_base::openmode mode) override {
                return seekoff(
                    static_cast<off_type>(position),
                    std::ios_base::beg, mode);
            }

        private:
            void add_stamp(
                const std::uint64_t offset,
                const std::uint64_t bytes,
                const bool tensor) {
                std::scoped_lock lock(capture_->mutex);
                capture_->stamps.push_back(PieceStamp{
                    .snapshot_uuid = snapshot_uuid_,
                    .offset = offset,
                    .bytes = bytes,
                    .tensor = tensor,
                });
            }

            std::shared_ptr<
                PendingTrainingSnapshot::Impl>
                capture_;
            lfs::core::Uuid snapshot_uuid_;
            bool exceeded_capacity_ = false;
            std::uint64_t cursor_ = 0;
        };

        bool descriptors_equal(
            const lfs::core::TensorSerializationDescriptor& lhs,
            const lfs::core::TensorSerializationDescriptor& rhs) {
            return lhs.serialized_shape ==
                       rhs.serialized_shape &&
                   lhs.dtype == rhs.dtype &&
                   lhs.serialized_device ==
                       rhs.serialized_device &&
                   lhs.encoding == rhs.encoding &&
                   lhs.sh_primitives ==
                       rhs.sh_primitives &&
                   lhs.sh_coefficients_rest ==
                       rhs.sh_coefficients_rest &&
                   lhs.sh_layout_coefficients_rest ==
                       rhs.sh_layout_coefficients_rest;
        }

        class CaptureTensorSink final
            : public lfs::core::TensorSerializationSink {
        public:
            CaptureTensorSink(
                TrainingSnapshotService::Impl& service,
                const std::vector<TensorLayoutWitness>& layout,
                std::shared_ptr<
                    PendingTrainingSnapshot::Impl>
                    capture,
                const lfs::core::Uuid& snapshot_uuid,
                DeviceHold* hold)
                : service_(service),
                  layout_(layout),
                  capture_(std::move(capture)),
                  snapshot_uuid_(snapshot_uuid),
                  hold_(hold) {}

            [[nodiscard]] bool layout_changed() const { return layout_changed_; }

            ~CaptureTensorSink() override {
                if (active_slot_) {
                    service_.cancel_ring_slot(
                        *active_slot_);
                }
            }

            void write_tensor_payload(
                std::ostream& destination,
                const lfs::core::Tensor& source,
                const lfs::core::Tensor* auxiliary_source,
                const lfs::core::TensorSerializationDescriptor&
                    descriptor) override {
                if (index_ >= layout_.size()) {
                    layout_changed_ = true;
                    throw std::runtime_error(
                        "Snapshot layout gained a tensor");
                }
                CountingTensorSink::validate_tensor_source(
                    source, auxiliary_source, descriptor);
                const auto position = destination.tellp();
                if (position == std::streampos(-1)) {
                    throw std::runtime_error(
                        "Cannot locate captured tensor payload");
                }
                const auto& expected = layout_[index_++];
                const auto offset =
                    static_cast<std::uint64_t>(
                        static_cast<std::streamoff>(
                            position));
                const auto bytes =
                    descriptor.payload_bytes();
                const auto auxiliary_matches =
                    auxiliary_source
                        ? expected
                                      .auxiliary_source_pointer ==
                                  CountingTensorSink::
                                      resolve_source_pointer(
                                          *auxiliary_source) &&
                              expected
                                      .auxiliary_source_shape ==
                                  auxiliary_source->shape() &&
                              expected
                                      .auxiliary_source_dtype ==
                                  auxiliary_source->dtype() &&
                              expected
                                      .auxiliary_source_device ==
                                  auxiliary_source->device()
                        : expected
                                  .auxiliary_source_pointer ==
                              nullptr;
                if (CountingTensorSink::
                            resolve_source_pointer(source) !=
                        expected.source_pointer ||
                    source.shape() !=
                        expected.source_shape ||
                    source.dtype() !=
                        expected.source_dtype ||
                    source.device() !=
                        expected.source_device ||
                    source.bytes() !=
                        expected.source_bytes ||
                    !auxiliary_matches ||
                    !descriptors_equal(
                        descriptor,
                        expected.descriptor) ||
                    offset != expected.payload_offset ||
                    bytes != expected.payload_bytes) {
                    layout_changed_ = true;
                    throw std::runtime_error(
                        "Snapshot layout changed after preparation; request must be coalesced and replanned");
                }

                if (source.device() ==
                    lfs::core::Device::CPU) {
                    destination.write(
                        static_cast<const char*>(
                            source.data_ptr()),
                        static_cast<std::streamsize>(
                            bytes));
                } else {
                    append_device_tensor(
                        descriptor, expected,
                        offset, bytes);
                    destination.seekp(
                        static_cast<std::streamoff>(
                            bytes),
                        std::ios_base::cur);
                }
                {
                    std::scoped_lock lock(capture_->mutex);
                    capture_->stamps.push_back(PieceStamp{
                        .snapshot_uuid = snapshot_uuid_,
                        .offset = offset,
                        .bytes = bytes,
                        .tensor = true,
                    });
                }
            }

            void finish() {
                flush_active_slot();
            }

            [[nodiscard]] bool complete() const noexcept {
                return index_ == layout_.size();
            }

            [[nodiscard]] cudaEvent_t
            last_event() const noexcept {
                return last_event_;
            }

            [[nodiscard]] std::vector<HeldBand>
            take_held_bands() noexcept {
                return std::move(held_bands_);
            }

        private:
            void append_device_tensor(
                const lfs::core::
                    TensorSerializationDescriptor&
                        descriptor,
                const TensorLayoutWitness& witness,
                const std::uint64_t destination_offset,
                const std::uint64_t bytes) {
                std::uint64_t tensor_offset = 0;
                while (tensor_offset < bytes) {
                    // The hold fills first; once a band does not fit, the
                    // ring carries everything after it.
                    if (hold_ && hold_->room() > 0) {
                        const auto count = trim_to_encoding(
                            descriptor,
                            static_cast<std::size_t>(
                                std::min<std::uint64_t>(
                                    {hold_->room(),
                                     DEVICE_HOLD_PIECE_BYTES,
                                     bytes - tensor_offset})));
                        if (count == 0) {
                            hold_->close();
                            continue;
                        }
                        const auto hold_offset = hold_->used();
                        auto* const destination =
                            hold_->claim(count);
                        if (descriptor.encoding ==
                            lfs::core::TensorPayloadEncoding::
                                NativeContiguous) {
                            service_.issue_native_to_device(
                                destination,
                                static_cast<const std::byte*>(
                                    witness.source_pointer) +
                                    tensor_offset,
                                count);
                        } else {
                            service_.decode_sh_to_device(
                                reinterpret_cast<float*>(
                                    destination),
                                witness, tensor_offset, count);
                        }
                        held_bands_.push_back(HeldBand{
                            .hold_offset = hold_offset,
                            .destination_offset =
                                destination_offset +
                                tensor_offset,
                            .bytes = count,
                        });
                        tensor_offset += count;
                        continue;
                    }
                    if (!active_slot_) {
                        active_slot_ =
                            service_
                                .reserve_ring_slot();
                        active_slot_bytes_ = 0;
                        active_segments_.clear();
                    }
                    const auto available =
                        service_.config.band_bytes -
                        active_slot_bytes_;
                    const auto count = trim_to_encoding(
                        descriptor,
                        static_cast<std::size_t>(
                            std::min<std::uint64_t>(
                                available,
                                bytes - tensor_offset)));
                    if (count == 0) {
                        flush_active_slot();
                        continue;
                    }

                    if (descriptor.encoding ==
                        lfs::core::
                            TensorPayloadEncoding::
                                NativeContiguous) {
                        service_.issue_native_to_slot(
                            *active_slot_,
                            active_slot_bytes_,
                            static_cast<const std::byte*>(
                                witness.source_pointer) +
                                tensor_offset,
                            count);
                    } else {
                        service_.issue_sh_to_slot(
                            *active_slot_,
                            active_slot_bytes_,
                            witness, tensor_offset,
                            count);
                    }
                    active_segments_.push_back(
                        TrainingSnapshotService::Impl::
                            DrainSegment{
                                .pinned_offset =
                                    active_slot_bytes_,
                                .destination_offset =
                                    destination_offset +
                                    tensor_offset,
                                .bytes = count,
                            });
                    active_slot_bytes_ += count;
                    tensor_offset += count;
                    if (active_slot_bytes_ ==
                        service_.config.band_bytes) {
                        flush_active_slot();
                    }
                }
            }

            // SH bands end on whole quantization blocks (or rows when less
            // than a block remains) so the decode never splits one.
            [[nodiscard]] static std::size_t trim_to_encoding(
                const lfs::core::
                    TensorSerializationDescriptor& descriptor,
                std::size_t count) {
                if (descriptor.encoding ==
                    lfs::core::TensorPayloadEncoding::
                        NativeContiguous) {
                    return count;
                }
                const auto row_bytes =
                    static_cast<std::uint64_t>(
                        descriptor.sh_coefficients_rest) *
                    lfs::core::kShChannels * sizeof(float);
                const auto block_bytes =
                    row_bytes *
                    static_cast<std::uint64_t>(
                        lfs::training::sh_value::kBlockSize);
                if (block_bytes > 0 && count >= block_bytes) {
                    count -= count %
                             static_cast<std::size_t>(block_bytes);
                } else if (row_bytes > 0) {
                    count -= count %
                             static_cast<std::size_t>(row_bytes);
                } else {
                    count -= count % sizeof(float);
                }
                return count;
            }

            void flush_active_slot() {
                if (!active_slot_) {
                    return;
                }
                if (active_slot_bytes_ == 0 ||
                    active_segments_.empty()) {
                    service_.cancel_ring_slot(
                        *active_slot_);
                    active_slot_.reset();
                    throw std::runtime_error(
                        "Packed snapshot band made no progress");
                }
                last_event_ =
                    service_.submit_ring_slot(
                        *active_slot_, capture_,
                        std::move(active_segments_));
                active_slot_.reset();
                active_slot_bytes_ = 0;
                active_segments_.clear();
            }

            TrainingSnapshotService::Impl& service_;
            const std::vector<TensorLayoutWitness>& layout_;
            std::shared_ptr<
                PendingTrainingSnapshot::Impl>
                capture_;
            lfs::core::Uuid snapshot_uuid_;
            bool layout_changed_ = false;
            std::size_t index_ = 0;
            cudaEvent_t last_event_ = nullptr;
            std::optional<std::size_t> active_slot_;
            std::size_t active_slot_bytes_ = 0;
            std::vector<
                TrainingSnapshotService::Impl::
                    DrainSegment>
                active_segments_;
            DeviceHold* hold_ = nullptr;
            std::vector<HeldBand> held_bands_;
        };

    } // namespace

    PreparedTrainingSnapshot::PreparedTrainingSnapshot(
        std::unique_ptr<Impl> impl)
        : impl_(std::move(impl)) {}
    PreparedTrainingSnapshot::PreparedTrainingSnapshot(
        PreparedTrainingSnapshot&&) noexcept = default;
    PreparedTrainingSnapshot&
    PreparedTrainingSnapshot::operator=(
        PreparedTrainingSnapshot&&) noexcept = default;
    PreparedTrainingSnapshot::~PreparedTrainingSnapshot() =
        default;

    const lfs::core::Uuid&
    PreparedTrainingSnapshot::snapshot_uuid() const noexcept {
        return impl_->snapshot_uuid;
    }

    std::uint64_t
    PreparedTrainingSnapshot::checkpoint_bytes() const noexcept {
        return impl_->checkpoint_bytes;
    }

    PendingTrainingSnapshot::PendingTrainingSnapshot(
        std::shared_ptr<Impl> impl)
        : impl_(std::move(impl)) {}
    PendingTrainingSnapshot::PendingTrainingSnapshot(
        PendingTrainingSnapshot&&) noexcept = default;
    PendingTrainingSnapshot&
    PendingTrainingSnapshot::operator=(
        PendingTrainingSnapshot&&) noexcept = default;
    PendingTrainingSnapshot::~PendingTrainingSnapshot() =
        default;

    bool PendingTrainingSnapshot::ready() const {
        std::scoped_lock lock(impl_->mutex);
        return impl_->drained;
    }

    lfs::Result<CapturedTrainingSnapshot>
    PendingTrainingSnapshot::wait() {
        std::unique_lock lock(impl_->mutex);
        impl_->drained_condition.wait(
            lock, [&] { return impl_->drained; });
        if (!impl_->error.empty()) {
            return snapshot_error(
                lfs::ErrorCode::DataLoss,
                impl_->error,
                LFS_SOURCE_SITE_CURRENT());
        }
        return CapturedTrainingSnapshot{
            .snapshot_uuid =
                impl_->metrics.snapshot_uuid,
            .iteration = impl_->metrics.iteration,
            .checkpoint_bytes = impl_->staging,
            .metrics = impl_->metrics,
        };
    }

    TrainingSnapshotService::TrainingSnapshotService(
        TrainingSnapshotServiceConfig config)
        : impl_(std::make_unique<Impl>(
              std::move(config))) {}

    TrainingSnapshotService::~TrainingSnapshotService() =
        default;

    void TrainingSnapshotService::
        reset_process_pinned_d2h_calibration_for_testing() {
        std::scoped_lock lock(calibration_mutex);
        process_pinned_d2h_bytes_per_second = 0.0;
    }

    lfs::Result<void> TrainingSnapshotService::initialize(
        const TrainingSnapshotCaptureRequest& request) {
        if (impl_->initialized) {
            return {};
        }
        try {
            const auto begin = Clock::now();
            std::vector<TensorLayoutWitness> layout;
            CountingStreamBuffer buffer;
            std::ostream destination(&buffer);
            CountingTensorSink sink(layout);
            {
                lfs::core::TensorSerializationSinkScope
                    scope(sink);
                auto serialized = serialize_checkpoint(
                    destination, request.iteration,
                    request.strategy, request.params,
                    request.bilateral_grid, request.ppisp,
                    request.ppisp_controller_pool,
                    request.popspa_controller, request.popspa_optimizer,
                    request.calibration_correction, request.skybox, request.capture_range,
                    request.pose_shared_state);
                if (!serialized) {
                    return lfs::Status::failure(
                        std::move(serialized)
                            .error()
                            .with_context(
                                "initialize training snapshot layout",
                                LFS_SOURCE_SITE_CURRENT()));
                }
                if (!destination ||
                    buffer.size() !=
                        serialized->bytes ||
                    buffer.size() == 0) {
                    return lfs::Status::failure(
                        snapshot_error(
                            lfs::ErrorCode::DataLoss,
                            "Snapshot initialization produced an invalid checkpoint layout",
                            LFS_SOURCE_SITE_CURRENT()));
                }
            }
            impl_->initialize_resources(
                layout, request.mutating_streams);
            impl_->initialization_ms =
                Milliseconds(Clock::now() - begin)
                    .count();
            impl_->initialized = true;
            {
                std::scoped_lock lock(
                    impl_->metrics_mutex);
                impl_->aggregate.last
                    .service_initialization_ms =
                    impl_->initialization_ms;
                impl_->aggregate.last
                    .measured_pinned_d2h_bytes_per_second =
                    impl_->measured_bandwidth;
                impl_->aggregate.last
                    .pinned_peak_bytes =
                    impl_->config.ring_slots *
                    impl_->config.band_bytes;
            }
            return {};
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): normalize the exception into a typed snapshot error.
            return lfs::Status::failure(snapshot_error(
                lfs::ErrorCode::Internal,
                std::format(
                    "Initialize training snapshot service failed: {}",
                    error.what()),
                LFS_SOURCE_SITE_CURRENT()));
        }
    }

    lfs::Result<PreparedTrainingSnapshot>
    TrainingSnapshotService::prepare(
        const TrainingSnapshotCaptureRequest& request) {
        if (!impl_->initialized) {
            return snapshot_error(
                lfs::ErrorCode::FailedPrecondition,
                "Training snapshot service must be initialized before prepare",
                LFS_SOURCE_SITE_CURRENT());
        }
        try {
            const auto begin = Clock::now();
            auto prepared =
                std::make_unique<
                    PreparedTrainingSnapshot::Impl>();
            prepared->snapshot_uuid =
                request.snapshot_uuid.is_nil()
                    ? lfs::core::generate_uuid_v4()
                    : request.snapshot_uuid;
            prepared->planned_iteration =
                request.iteration;

            CountingStreamBuffer buffer;
            std::ostream destination(&buffer);
            CountingTensorSink sink(prepared->layout);
            lfs::core::TensorSerializationSinkScope
                scope(sink);
            auto serialized = serialize_checkpoint(
                destination, request.iteration,
                request.strategy, request.params,
                request.bilateral_grid, request.ppisp,
                request.ppisp_controller_pool,
                request.popspa_controller, request.popspa_optimizer,
                request.calibration_correction, request.skybox, request.capture_range,
                request.pose_shared_state);
            if (!serialized) {
                return std::move(serialized)
                    .error()
                    .with_context(
                        "prepare training snapshot checkpoint layout",
                        LFS_SOURCE_SITE_CURRENT());
            }
            if (!destination ||
                buffer.size() != serialized->bytes ||
                buffer.size() == 0 ||
                buffer.size() >
                    lfs::core::
                        MAX_CHECKPOINT_FILE_BYTES) {
                return snapshot_error(
                    lfs::ErrorCode::DataLoss,
                    "Prepared checkpoint size is invalid",
                    LFS_SOURCE_SITE_CURRENT());
            }
            prepared->checkpoint_bytes =
                buffer.size();
            prepared->device_snapshot_bytes =
                sink.device_bytes();

            prepared->baseline_rss_bytes =
                read_rss_bytes();
            if (prepared->checkpoint_bytes >
                std::numeric_limits<std::size_t>::max()) {
                return snapshot_error(
                    lfs::ErrorCode::ResourceExhausted,
                    "Checkpoint staging exceeds address space",
                    LFS_SOURCE_SITE_CURRENT());
            }
            auto host_memory =
                read_host_memory_info();
            const auto reserve_bytes =
                request.relaxed_host_memory_gate
                    ? HOST_MEMORY_GATE_HEADROOM_BYTES
                    : std::max<std::uint64_t>(
                          MIN_HOST_MEMORY_RESERVE_BYTES,
                          host_memory.total_bytes / 5);
            if (prepared->checkpoint_bytes >
                std::numeric_limits<std::uint64_t>::max() -
                    reserve_bytes) {
                return snapshot_error(
                    lfs::ErrorCode::ResourceExhausted,
                    "Snapshot host-memory requirement overflows",
                    LFS_SOURCE_SITE_CURRENT());
            }
            const auto required_host_memory =
                prepared->checkpoint_bytes + reserve_bytes;
            if (request.release_host_memory &&
                host_memory.available_bytes > 0 &&
                host_memory.available_bytes <
                    required_host_memory) {
                const auto short_available = host_memory.available_bytes;
                request.release_host_memory(
                    required_host_memory - short_available);
                host_memory = read_host_memory_info();
                LOG_INFO("Project save needs {} of RAM: released host memory, available {} -> {}",
                         format_memory_size(required_host_memory), format_memory_size(short_available),
                         format_memory_size(host_memory.available_bytes));
            }
            if (host_memory.available_bytes == 0 ||
                host_memory.available_bytes <
                    required_host_memory) {
                return snapshot_host_memory_error(
                    prepared->checkpoint_bytes,
                    reserve_bytes,
                    host_memory.available_bytes,
                    std::format(
                        "Training snapshot {}: {} bytes available, "
                        "{} required ({} snapshot + {} reserve)",
                        request.relaxed_host_memory_gate
                            ? "rejected"
                            : "deferred",
                        host_memory.available_bytes,
                        required_host_memory,
                        prepared->checkpoint_bytes,
                        reserve_bytes),
                    LFS_SOURCE_SITE_CURRENT());
            }
            // Segments stay uncommitted until the drain writes them, so this
            // does not touch the payload on the training thread.
            auto staging = lfs::io::project::SegmentedPayload::allocate(
                prepared->checkpoint_bytes);
            if (!staging) {
                return std::move(staging).error();
            }
            prepared->staging =
                std::make_shared<lfs::io::project::SegmentedPayload>(
                    std::move(*staging));
            const auto rss_after = read_rss_bytes();

            prepared->metrics.snapshot_uuid =
                prepared->snapshot_uuid;
            prepared->metrics.iteration =
                request.iteration;
            prepared->metrics.checkpoint_bytes =
                prepared->checkpoint_bytes;
            prepared->metrics.device_snapshot_bytes =
                prepared->device_snapshot_bytes;
            prepared->metrics.pinned_peak_bytes =
                impl_->config.ring_slots *
                impl_->config.band_bytes;
            prepared->metrics.host_staging_bytes =
                prepared->checkpoint_bytes;
            prepared->metrics.host_rss_delta_bytes =
                rss_after >=
                        prepared->baseline_rss_bytes
                    ? rss_after -
                          prepared->baseline_rss_bytes
                    : 0;
            prepared->metrics.host_memory_available_bytes =
                host_memory.available_bytes;
            prepared->metrics.host_memory_required_bytes =
                required_host_memory;
            prepared->metrics.host_memory_preflight_passed =
                true;
            prepared->metrics.host_ram_within_gate =
                prepared->metrics.host_rss_delta_bytes <=
                prepared->checkpoint_bytes +
                    HOST_MEMORY_GATE_HEADROOM_BYTES;
            prepared->metrics.service_initialization_ms =
                impl_->initialization_ms;
            prepared->metrics.prepare_stall_ms =
                Milliseconds(Clock::now() - begin)
                    .count();
            prepared->metrics.preparation_ms =
                prepared->metrics.prepare_stall_ms;
            prepared->metrics
                .measured_pinned_d2h_bytes_per_second =
                impl_->measured_bandwidth;
            prepared->metrics.rig_gate_ms =
                std::isfinite(
                    impl_->measured_bandwidth)
                    ? static_cast<double>(
                          prepared
                              ->checkpoint_bytes) /
                          impl_->measured_bandwidth *
                          1.12 * 1000.0
                    : 0.0;
            {
                std::scoped_lock lock(
                    impl_->metrics_mutex);
                prepared->metrics
                    .cold_first_snapshot =
                    impl_->aggregate
                        .completed_snapshots ==
                    0;
            }
            return PreparedTrainingSnapshot(
                std::move(prepared));
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): normalize the exception into a typed snapshot error.
            return snapshot_error(
                lfs::ErrorCode::Internal,
                std::format(
                    "Prepare training snapshot failed: {}",
                    error.what()),
                LFS_SOURCE_SITE_CURRENT());
        }
    }

    lfs::Result<PendingTrainingSnapshot>
    TrainingSnapshotService::capture(
        PreparedTrainingSnapshot prepared,
        const TrainingSnapshotCaptureRequest& request) {
        LFS_DEBUG_ASSERT_MSG(!request.strategy.get_optimizer().has_unsettled_rows(), "a snapshot requires a settled model");
        if (!prepared.impl_) {
            return snapshot_error(
                lfs::ErrorCode::FailedPrecondition,
                "Prepared snapshot is empty",
                LFS_SOURCE_SITE_CURRENT());
        }
        if (!request.snapshot_uuid.is_nil() &&
            request.snapshot_uuid !=
                prepared.impl_->snapshot_uuid) {
            return snapshot_error(
                lfs::ErrorCode::ContractViolation,
                "Prepared snapshot UUID does not match the capture request",
                LFS_SOURCE_SITE_CURRENT());
        }
        {
            std::scoped_lock lock(impl_->metrics_mutex);
            if (impl_->active_capture) {
                return snapshot_error(
                    lfs::ErrorCode::AlreadyExists,
                    "Snapshot already in flight; newer request must coalesce",
                    LFS_SOURCE_SITE_CURRENT());
            }
            impl_->active_capture = true;
        }

        auto pending =
            std::make_shared<
                PendingTrainingSnapshot::Impl>();
        pending->staging =
            std::move(prepared.impl_->staging);
        pending->metrics =
            prepared.impl_->metrics;
        pending->metrics.iteration =
            request.iteration;
        pending->metrics.snapshot_uuid =
            prepared.impl_->snapshot_uuid;
        pending->baseline_rss_bytes =
            prepared.impl_->baseline_rss_bytes;

        try {
            const auto capture_begin = Clock::now();
            const auto pause_begin =
                request.safe_point_entered_at.value_or(
                    capture_begin);
            if (pause_begin > capture_begin) {
                throw std::invalid_argument(
                    "Snapshot safe-point clock origin is in the future");
            }
            std::set<cudaStream_t> streams;
            streams.insert(impl_->d2h_stream);
            for (const auto stream :
                 request.mutating_streams) {
                if (stream) {
                    streams.insert(stream);
                }
            }
            for (const auto& witness :
                 prepared.impl_->layout) {
                if (witness.source_device ==
                        lfs::core::Device::CUDA &&
                    witness.source_stream) {
                    streams.insert(
                        witness.source_stream);
                }
                if (witness.auxiliary_source_device ==
                        lfs::core::Device::CUDA &&
                    witness.auxiliary_source_stream) {
                    streams.insert(
                        witness.auxiliary_source_stream);
                }
            }
            for (const auto stream : streams) {
                require_cuda(
                    cudaStreamSynchronize(stream),
                    "synchronize snapshot mutating stream");
            }
            const auto sync_end = Clock::now();
            impl_->ensure_device_scratch();
            DeviceHold hold =
                request.training_resumes
                    ? impl_->allocate_device_hold(*prepared.impl_)
                    : DeviceHold{};

            if (request.capture_additional_cpu_state) {
                auto captured =
                    request.capture_additional_cpu_state(
                        prepared.impl_->snapshot_uuid);
                if (!captured) {
                    throw std::runtime_error(
                        lfs::format_for_developer(
                            captured.error()));
                }
                pending->metrics.scng_ms =
                    captured->scng_ms;
                pending->metrics.selm_ms =
                    captured->selm_ms;
                pending->metrics.prms_ms =
                    captured->prms_ms;
                std::scoped_lock lock(pending->mutex);
                pending->stamps.push_back(PieceStamp{
                    .snapshot_uuid =
                        prepared.impl_->snapshot_uuid,
                    .offset = 0,
                    .bytes = 0,
                    .tensor = false,
                });
            }
            const auto cpu_state_end = Clock::now();

            MemoryStreamBuffer memory_buffer(
                pending,
                prepared.impl_->snapshot_uuid);
            std::ostream destination(&memory_buffer);
            CaptureTensorSink sink(
                *impl_, prepared.impl_->layout,
                pending,
                prepared.impl_->snapshot_uuid,
                hold ? &hold : nullptr);
            {
                lfs::core::
                    TensorSerializationSinkScope
                        scope(sink);
                auto serialized =
                    serialize_checkpoint(
                        destination,
                        request.iteration,
                        request.strategy,
                        request.params,
                        request.bilateral_grid,
                        request.ppisp,
                        request
                            .ppisp_controller_pool,
                        request.popspa_controller,
                        request.popspa_optimizer,
                        request.calibration_correction,
                        request.skybox, request.capture_range,
                        request.pose_shared_state);
                if (!serialized) {
                    const auto& error =
                        serialized.error();
                    // A growing trailing block can run past the prepared byte count
                    // before its next tensor reaches the sink.
                    if (sink.layout_changed() || memory_buffer.exceeded_capacity()) {
                        throw SnapshotReplanRequired(
                            std::string(error.detail()));
                    }
                    throw std::runtime_error(
                        lfs::format_for_developer(
                            error));
                }
                if (serialized->bytes !=
                        prepared.impl_
                            ->checkpoint_bytes ||
                    !sink.complete()) {
                    throw SnapshotReplanRequired(
                        "Checkpoint layout changed after preparation");
                }
                sink.finish();
            }
            const auto serialize_end = Clock::now();
            if (const auto last_event =
                    sink.last_event()) {
                require_cuda(
                    cudaEventSynchronize(last_event),
                    "wait for last snapshot D2H");
            }
            auto held_bands = sink.take_held_bands();
            if (!held_bands.empty()) {
                // Training may write the sources once the VRAM copies land.
                require_cuda(
                    cudaStreamSynchronize(impl_->d2h_stream),
                    "wait for snapshot VRAM hold");
            }
            pending->metrics.device_hold_bytes = hold.used();
            impl_->device_scratch.reset();
            const auto pause_end = Clock::now();
            const auto capture_rss = read_rss_bytes();
            if (capture_rss >=
                prepared.impl_->baseline_rss_bytes) {
                pending->metrics.host_rss_delta_bytes =
                    std::max(
                        pending->metrics
                            .host_rss_delta_bytes,
                        capture_rss -
                            prepared.impl_
                                ->baseline_rss_bytes);
            }
            pending->metrics.host_ram_within_gate =
                pending->metrics.host_rss_delta_bytes <=
                pending->metrics.checkpoint_bytes +
                    HOST_MEMORY_GATE_HEADROOM_BYTES;

            pending->metrics.safe_point_entry_ms =
                Milliseconds(
                    capture_begin - pause_begin)
                    .count();
            pending->metrics.stream_sync_ms =
                Milliseconds(
                    sync_end - capture_begin)
                    .count();
            pending->metrics
                .additional_cpu_state_ms =
                Milliseconds(
                    cpu_state_end - sync_end)
                    .count();
            pending->metrics
                .serialize_and_issue_ms =
                Milliseconds(
                    serialize_end - cpu_state_end)
                    .count();
            pending->metrics.last_d2h_wait_ms =
                Milliseconds(
                    pause_end - serialize_end)
                    .count();
            pending->metrics.pause_ms =
                Milliseconds(
                    pause_end - pause_begin)
                    .count();
            lfs::diagnostics::VramProfiler::instance().mark("training_snapshot", {}, pending->metrics.device_snapshot_bytes, pending->metrics.pause_ms);
            pending->metrics.cold_path_ms =
                pending->metrics.pause_ms +
                (pending->metrics.cold_first_snapshot
                     ? pending->metrics
                           .prepare_stall_ms
                     : 0.0);
            pending->metrics
                .pause_within_rig_gate =
                pending->metrics.pause_ms <=
                pending->metrics.rig_gate_ms;
            pending->metrics
                .cold_path_within_rig_gate =
                pending->metrics.cold_path_ms <=
                pending->metrics.rig_gate_ms;
            pending->pause_end = pause_end;
            constexpr std::size_t SNAPSHOT_TRIM_UNUSED_THRESHOLD = 64ULL << 20;
            lfs::core::Tensor::trim_memory_pool_if_reserved_unused_exceeds(
                SNAPSHOT_TRIM_UNUSED_THRESHOLD);

            if (held_bands.empty()) {
                hold.reset();
                impl_->mark_issuing_complete(pending);
            } else {
                impl_->start_hold_issuer(
                    pending, std::move(hold),
                    std::move(held_bands));
            }
            prepared.impl_.reset();
            return PendingTrainingSnapshot(
                std::move(pending));
        } catch (const std::exception& error) {
            LFS_CUDA_LOG_TEARDOWN(
                cudaStreamSynchronize(
                    impl_->d2h_stream),
                impl_->d2h_stream,
                "failed training snapshot capture drain");
            impl_->device_scratch.reset();
            pending->pause_end = Clock::now();
            {
                std::scoped_lock lock(pending->mutex);
                pending->error = std::format(
                    "Capture training snapshot failed: {}",
                    error.what());
            }
            impl_->mark_issuing_complete(pending);
            {
                std::unique_lock lock(pending->mutex);
                pending->drained_condition.wait(
                    lock,
                    [&] { return pending->drained; });
            }
            const bool requires_replan =
                dynamic_cast<
                    const SnapshotReplanRequired*>(
                    &error) != nullptr;
            return snapshot_error(
                requires_replan
                    ? lfs::ErrorCode::
                          FailedPrecondition
                    : lfs::ErrorCode::Internal,
                pending->error,
                LFS_SOURCE_SITE_CURRENT(), requires_replan ? lfs::Retryability::Retryable : lfs::Retryability::NotRetryable);
        }
    }

    TrainingSnapshotServiceMetrics
    TrainingSnapshotService::metrics() const {
        std::scoped_lock lock(impl_->metrics_mutex);
        return impl_->aggregate;
    }

    void TrainingSnapshotService::
        testing_advance_completed_snapshots(
            const std::uint64_t count) {
        std::scoped_lock lock(impl_->metrics_mutex);
        impl_->aggregate.completed_snapshots += count;
    }

} // namespace lfs::training
