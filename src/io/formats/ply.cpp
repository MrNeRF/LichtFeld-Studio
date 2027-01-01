/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "ply.hpp"
#include "core/assert.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/pinned_memory_allocator.hpp"
#include "core/provenance.hpp"
#include "core/sh_value_quant.hpp"
#include "core/sh_value_quant_kernels.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "io/atomic_output_path.hpp"
#include "io/cache_image_loader.hpp"
#include "io/error.hpp"
#include "io/ply_export_internal.hpp"
#include "io/temporal_ply.hpp"
#include "io/temporal_splat_payload.hpp"
#include "ply_property_order.hpp"
#include "tinyply.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

// TBB includes
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

// CUDA runtime for stream-aware batched H2D copies
#include <cuda_runtime.h>

// Platform-specific includes
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// SIMD includes (with fallback)
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace lfs::io {

    // Import types from lfs::core for convenience
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::SplatData;
    using lfs::core::Tensor;
    using lfs::core::TensorShape;

    namespace ply_constants {
        constexpr int MAX_DC_COMPONENTS = 48;
        constexpr int MAX_REST_COMPONENTS = 135;
        constexpr int COLOR_CHANNELS = 3;
        constexpr int POSITION_DIMS = 3;
        constexpr int SCALE_DIMS = 3;
        constexpr int QUATERNION_DIMS = 4;
        constexpr float IDENTITY_QUATERNION_W = 1.0f;
        constexpr int SH_DEGREE_3_REST_COEFFS = 15;
        constexpr int SH_DEGREE_OFFSET = 1;

        // Block sizes for parallel processing
        constexpr size_t BLOCK_SIZE_SMALL = 1024;
        constexpr size_t BLOCK_SIZE_LARGE = 2048;
        constexpr size_t PLY_MIN_SIZE = 10;
        constexpr size_t FILE_SIZE_THRESHOLD_MB = 50;
        constexpr size_t VALIDATION_CANCEL_INTERVAL = 65536;
        constexpr size_t MAX_HEADER_BYTES = 1024 * 1024;
        constexpr size_t MAX_PLY_VERTICES = 200'000'000;
        constexpr size_t PLY_STAGING_MEMORY_CHECK_THRESHOLD = size_t{12} << 30;
        constexpr float MIN_ROTATION_NORM_SQUARED = 1.0e-12f;
        constexpr float OPACITY_LOGIT_CLAMP = 20.0f;
        constexpr float LINEAR_OPACITY_EPS = 1.0e-5f;
        // Load decode + save pack: cap below full HW concurrency to leave headroom
        // for GPU driver / other workers, but allow more than the old 6-thread limit.
        constexpr int MAX_DECODE_THREADS = 16;
        constexpr size_t PLY_WRITE_IO_BUFFER_BYTES = 8 * 1024 * 1024;
        constexpr size_t PLY_WRITE_CHUNK_BYTES = size_t{64} * 1024 * 1024;
        constexpr size_t FINITE_SCAN_BLOCK_SIZE = 1 << 20;

        // SIMD constants
        constexpr int SIMD_WIDTH = 8;
        constexpr int SIMD_WIDTH_MINUS_1 = SIMD_WIDTH - 1;

        using namespace std::string_view_literals;
        constexpr auto VERTEX_ELEMENT = "vertex"sv;
        constexpr auto POS_X = "x"sv;
        constexpr auto POS_Y = "y"sv;
        constexpr auto POS_Z = "z"sv;
        constexpr auto OPACITY = "opacity"sv;
        constexpr auto OPACITY_LINEAR = "opacity_linear"sv;
        constexpr auto DC_PREFIX = "f_dc_"sv;
        constexpr auto REST_PREFIX = "f_rest_"sv;
        constexpr auto SCALE_PREFIX = "scale_"sv;
        constexpr auto ROT_PREFIX = "rot_"sv;
    } // namespace ply_constants

    namespace {

        Tensor pageable_host_copy(const Tensor& input) {
            LFS_ASSERT_MSG(input.is_valid(), "PLY pageable host copy requires a valid tensor");
            if (input.device() == Device::CPU && input.is_contiguous() &&
                !lfs::core::PinnedMemoryAllocator::instance().is_cuda_host_allocation(
                    input.data_ptr())) {
                return input;
            }

            const Tensor source = input.device() == Device::CUDA && !input.is_contiguous()
                                      ? input.contiguous()
                                      : input;
            Tensor result = Tensor::empty_pageable_host(source.shape(), source.dtype());
            if (source.numel() == 0) {
                return result;
            }

            {
                LOG_TIMER_DEBUG("PLY export: prefault");
                lfs::core::prefault_pageable_host_memory(result.data_ptr(), result.bytes());
            }

            if (source.device() == Device::CPU) {
                if (source.is_contiguous()) {
                    std::memcpy(result.data_ptr(), source.data_ptr(), source.bytes());
                } else {
                    const size_t element_bytes = lfs::core::dtype_size(source.dtype());
                    const auto shape = source.shape().dims();
                    const auto strides = source.strides();
                    const size_t elements = source.numel();
                    const auto* src = static_cast<const std::byte*>(source.data_ptr());
                    auto* dst = static_cast<std::byte*>(result.data_ptr());
                    tbb::parallel_for(
                        tbb::blocked_range<size_t>(0, elements, 1 << 14),
                        [&](const tbb::blocked_range<size_t>& range) {
                            std::vector<size_t> coordinates(shape.size(), 0);
                            for (size_t linear = range.begin(); linear != range.end(); ++linear) {
                                size_t remainder = linear;
                                size_t source_offset = 0;
                                for (size_t dim = shape.size(); dim-- > 0;) {
                                    coordinates[dim] = remainder % shape[dim];
                                    remainder /= shape[dim];
                                    source_offset += coordinates[dim] * strides[dim];
                                }
                                std::memcpy(dst + linear * element_bytes,
                                            src + source_offset * element_bytes,
                                            element_bytes);
                            }
                        });
                }
                return result;
            }

            const cudaStream_t transfer_stream = lfs::core::prepare_inputs_for_stream({&source});
            LFS_CUDA_CHECK_MSG_STREAM(
                cudaMemcpyAsync(result.data_ptr(), source.data_ptr(), source.bytes(),
                                cudaMemcpyDeviceToHost, transfer_stream),
                transfer_stream,
                "while copying PLY tensor to pageable host memory");
            LFS_CUDA_CHECK_MSG_STREAM(
                cudaStreamSynchronize(transfer_stream),
                transfer_stream,
                "while completing PLY tensor copy to pageable host memory");
            return result;
        }

        Tensor flatten_sh_to_pageable_host(const Tensor& input) {
            LFS_ASSERT_MSG(input.is_valid() && input.ndim() == 3,
                           "PLY SH flatten requires a valid rank-3 tensor");
            const Tensor source = pageable_host_copy(input);
            const size_t rows = static_cast<size_t>(source.size(0));
            const size_t bands = static_cast<size_t>(source.size(1));
            const size_t channels = static_cast<size_t>(source.size(2));
            Tensor result = Tensor::empty_pageable_host(
                {rows, bands * channels}, source.dtype());
            {
                LOG_TIMER_DEBUG("PLY export: prefault");
                lfs::core::prefault_pageable_host_memory(result.data_ptr(), result.bytes());
            }

            const size_t row_bytes = bands * channels * lfs::core::dtype_size(source.dtype());
            const auto* src = static_cast<const std::byte*>(source.data_ptr());
            auto* dst = static_cast<std::byte*>(result.data_ptr());
            const size_t element_bytes = lfs::core::dtype_size(source.dtype());
            tbb::parallel_for(
                tbb::blocked_range<size_t>(0, rows, 1024),
                [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t row = range.begin(); row != range.end(); ++row) {
                        const auto* src_row = src + row * row_bytes;
                        auto* dst_row = dst + row * row_bytes;
                        for (size_t band = 0; band != bands; ++band) {
                            for (size_t channel = 0; channel != channels; ++channel) {
                                std::memcpy(
                                    dst_row + (channel * bands + band) * element_bytes,
                                    src_row + (band * channels + channel) * element_bytes,
                                    element_bytes);
                            }
                        }
                    }
                });
            return result;
        }

        bool is_valid_ply_property_name_token(const std::string_view name) {
            if (name.empty()) {
                return false;
            }

            return std::ranges::all_of(name, [](const char ch) {
                const unsigned char uchar = static_cast<unsigned char>(ch);
                return !std::iscntrl(uchar) && !std::isspace(uchar);
            });
        }

        bool is_reserved_ply_vertex_property_name(const std::string_view name) {
            using namespace ply_constants;

            return name == POS_X || name == POS_Y || name == POS_Z || name == "nx" || name == "ny" || name == "nz" || name == "red" || name == "green" || name == "blue" || name == OPACITY || name.starts_with(DC_PREFIX) || name.starts_with(REST_PREFIX) || name.starts_with(SCALE_PREFIX) || name.starts_with(ROT_PREFIX);
        }

        [[nodiscard]] std::string_view trim_ascii_whitespace(std::string_view value) {
            while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front()))) {
                value.remove_prefix(1);
            }
            while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) {
                value.remove_suffix(1);
            }
            return value;
        }

        [[nodiscard]] bool parse_size_token(std::string_view token, size_t& value) {
            token = trim_ascii_whitespace(token);
            if (token.empty() || token.front() == '-') {
                return false;
            }

            size_t parsed = 0;
            const auto* const begin = token.data();
            const auto* const end = begin + token.size();
            const auto [ptr, ec] = std::from_chars(begin, end, parsed);
            if (ec != std::errc{} || ptr != end) {
                return false;
            }

            value = parsed;
            return true;
        }

        template <typename Visitor>
        [[nodiscard]] bool visit_bounded_ply_header(
            std::istream& file, Visitor&& visitor) {
            std::vector<char> buffer(ply_constants::MAX_HEADER_BYTES + 1);
            file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            const size_t bytes_read = static_cast<size_t>(file.gcount());
            const std::string_view contents(
                buffer.data(), std::min(bytes_read, ply_constants::MAX_HEADER_BYTES));

            size_t offset = 0;
            bool first_line = true;
            while (offset < contents.size()) {
                const size_t newline = contents.find('\n', offset);
                if (newline == std::string_view::npos)
                    return false;

                std::string_view line = contents.substr(offset, newline - offset);
                if (!line.empty() && line.back() == '\r')
                    line.remove_suffix(1);
                offset = newline + 1;

                if (first_line) {
                    first_line = false;
                    if (line != "ply")
                        return false;
                    continue;
                }
                if (line == "end_header")
                    return true;
                visitor(line);
            }
            return false;
        }

        template <typename Visitor>
        [[nodiscard]] bool visit_bounded_ply_header(const std::filesystem::path& path, Visitor&& visitor) {
            std::ifstream file;
            return lfs::core::open_file_for_read(path, std::ios::binary, file) &&
                   visit_bounded_ply_header(file, std::forward<Visitor>(visitor));
        }

        [[nodiscard]] bool parse_property_index(const std::string_view name,
                                                const std::string_view prefix,
                                                const int max_exclusive,
                                                int& index) {
            if (!name.starts_with(prefix) || name.size() == prefix.size()) {
                return false;
            }

            const std::string_view suffix = name.substr(prefix.size());
            if (suffix.front() == '-') {
                return false;
            }

            int parsed = 0;
            const auto* const begin = suffix.data();
            const auto* const end = begin + suffix.size();
            const auto [ptr, ec] = std::from_chars(begin, end, parsed);
            if (ec != std::errc{} || ptr != end || parsed < 0 || parsed >= max_exclusive) {
                return false;
            }

            index = parsed;
            return true;
        }

        [[nodiscard]] bool checked_mul_size(const size_t a, const size_t b, size_t& result) {
            if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
                return false;
            }
            result = a * b;
            return true;
        }

        // Builds and throws a typed lfs::Exception for one PLY load detection
        // site. `site` defaults to the call site via source_location semantics —
        // do not pass it explicitly at ordinary call sites. No `path` field here
        // by design: load_ply/load_ply_point_cloud attach `path` exactly once,
        // at their own single outer catch, via Error::with_context — inner
        // helpers below this point never see the filesystem path.
        [[noreturn]] void throw_ply_error(
            const lfs::ErrorCode code,
            std::string detail,
            lfs::SmallFields fields = {},
            std::optional<lfs::NativeError> native = std::nullopt,
            const lfs::core::SourceSite site = LFS_SOURCE_SITE_CURRENT()) {
            throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::IO,
                .detail = std::move(detail),
                .detection = site,
                .fields = std::move(fields),
                .native = std::move(native),
            }));
        }

        [[nodiscard]] bool ply_scalar_property_size(const std::string_view type, size_t& size) {
            if (type == "char" || type == "uchar" ||
                type == "int8" || type == "uint8") {
                size = 1;
                return true;
            }
            if (type == "short" || type == "ushort" ||
                type == "int16" || type == "uint16") {
                size = 2;
                return true;
            }
            if (type == "int" || type == "uint" ||
                type == "int32" || type == "uint32" ||
                type == "float" || type == "float32") {
                size = 4;
                return true;
            }
            if (type == "double" || type == "float64") {
                size = 8;
                return true;
            }
            return false;
        }

        [[nodiscard]] bool is_float32_ply_type(const std::string_view type) {
            return type == "float" || type == "float32";
        }

    } // namespace

    std::vector<std::string> make_ply_extra_attribute_names(const std::string_view base_name,
                                                            const size_t count) {
        std::vector<std::string> names;
        names.reserve(count);
        if (count == 1) {
            names.emplace_back(base_name);
            return names;
        }

        for (size_t i = 0; i < count; ++i) {
            names.emplace_back(std::format("{}_{}", base_name, i));
        }
        return names;
    }

    Result<void> validate_reserved_ply_extra_attribute_names(const std::span<const std::string> names,
                                                             const std::filesystem::path& output_path) {
        for (const auto& name : names) {
            if (is_reserved_ply_vertex_property_name(name)) {
                return make_error(
                    ErrorCode::INTERNAL_ERROR,
                    std::format(
                        "Extra PLY attribute name '{}' is reserved by the exporter; choose a different name",
                        name),
                    output_path);
            }
        }

        return {};
    }

    struct FastPropertyLayout {
        std::optional<core::TemporalSplatTimeRange> temporal_time_range;
        std::array<size_t, temporal_ply_property_names.size()> temporal_offsets;
        bool antialiased = false;
        size_t vertex_count = 0;
        size_t vertex_stride = 0;
        size_t vertex_property_count = 0;

        // Pre-computed offsets for zero-copy access
        size_t pos_x_offset = SIZE_MAX, pos_y_offset = SIZE_MAX, pos_z_offset = SIZE_MAX;
        size_t opacity_offset = SIZE_MAX;
        size_t opacity_linear_offset = SIZE_MAX;
        size_t scale_offsets[3] = {SIZE_MAX, SIZE_MAX, SIZE_MAX};
        size_t rot_offsets[4] = {SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX};
        size_t dc_offsets[ply_constants::MAX_DC_COMPONENTS];
        size_t rest_offsets[ply_constants::MAX_REST_COMPONENTS];
        int dc_count = 0, rest_count = 0;

        FastPropertyLayout() {
            temporal_offsets.fill(SIZE_MAX);
            std::fill(std::begin(dc_offsets), std::end(dc_offsets), SIZE_MAX);
            std::fill(std::begin(rest_offsets), std::end(rest_offsets), SIZE_MAX);
        }

        [[nodiscard]] bool has_positions() const {
            return pos_x_offset != SIZE_MAX &&
                   pos_y_offset != SIZE_MAX &&
                   pos_z_offset != SIZE_MAX;
        }
        [[nodiscard]] bool has_opacity() const {
            return opacity_linear_offset != SIZE_MAX || opacity_offset != SIZE_MAX;
        }
        [[nodiscard]] bool uses_linear_opacity() const { return opacity_linear_offset != SIZE_MAX; }
        [[nodiscard]] size_t effective_opacity_offset() const {
            return opacity_linear_offset != SIZE_MAX ? opacity_linear_offset : opacity_offset;
        }
        [[nodiscard]] bool has_any_scaling() const {
            return scale_offsets[0] != SIZE_MAX ||
                   scale_offsets[1] != SIZE_MAX ||
                   scale_offsets[2] != SIZE_MAX;
        }
        [[nodiscard]] bool has_scaling() const {
            return scale_offsets[0] != SIZE_MAX &&
                   scale_offsets[1] != SIZE_MAX &&
                   scale_offsets[2] != SIZE_MAX;
        }
        [[nodiscard]] bool has_any_rotation() const {
            return rot_offsets[0] != SIZE_MAX ||
                   rot_offsets[1] != SIZE_MAX ||
                   rot_offsets[2] != SIZE_MAX ||
                   rot_offsets[3] != SIZE_MAX;
        }
        [[nodiscard]] bool has_rotation() const {
            return rot_offsets[0] != SIZE_MAX &&
                   rot_offsets[1] != SIZE_MAX &&
                   rot_offsets[2] != SIZE_MAX &&
                   rot_offsets[3] != SIZE_MAX;
        }
    };

    struct PlyImportValidation {
        std::vector<size_t> valid_rows;
        size_t invalid_count = 0;
        size_t non_finite_value_count = 0;
        size_t zero_rotation_count = 0;
        size_t repaired_opacity_count = 0;

        [[nodiscard]] size_t output_count(const size_t vertex_count) const {
            return valid_rows.empty() ? vertex_count : valid_rows.size();
        }
    };

    struct MMappedFile {
        void* data = nullptr;
        size_t size = 0;

#ifdef _WIN32
        HANDLE file_handle = INVALID_HANDLE_VALUE;
        HANDLE mapping_handle = INVALID_HANDLE_VALUE;

        ~MMappedFile() {
            if (data)
                UnmapViewOfFile(data);
            if (mapping_handle != INVALID_HANDLE_VALUE)
                CloseHandle(mapping_handle);
            if (file_handle != INVALID_HANDLE_VALUE)
                CloseHandle(file_handle);
        }

        [[nodiscard]] bool map(const std::filesystem::path& filepath) {
            file_handle = CreateFileW(lfs::core::native_fs::native_path(filepath).c_str(), GENERIC_READ, FILE_SHARE_READ,
                                      nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (file_handle == INVALID_HANDLE_VALUE) {
                return false;
            }

            LARGE_INTEGER file_size_li;
            if (!GetFileSizeEx(file_handle, &file_size_li)) {
                return false;
            }
            size = static_cast<size_t>(file_size_li.QuadPart);

            mapping_handle = CreateFileMappingW(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (!mapping_handle) {
                return false;
            }

            data = MapViewOfFile(mapping_handle, FILE_MAP_READ, 0, 0, 0);
            if (!data) {
                return false;
            }

            // PrefetchVirtualMemory is Win8+; resolved dynamically so the binary
            // still loads on older Windows.
            if (size > ply_constants::FILE_SIZE_THRESHOLD_MB * 1024 * 1024) {
                struct PrefetchEntry {
                    PVOID VirtualAddress;
                    SIZE_T NumberOfBytes;
                };
                using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PrefetchEntry*, ULONG);
                static const PrefetchFn prefetch = []() -> PrefetchFn {
                    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
                    return k32 ? reinterpret_cast<PrefetchFn>(
                                     GetProcAddress(k32, "PrefetchVirtualMemory"))
                               : nullptr;
                }();
                if (prefetch) {
                    PrefetchEntry entry{data, size};
                    prefetch(GetCurrentProcess(), 1, &entry, 0);
                }
            }

            return true;
        }
#else
        int fd = -1;

        ~MMappedFile() {
            if (data && data != MAP_FAILED)
                munmap(data, size);
            if (fd >= 0)
                close(fd);
        }

        [[nodiscard]] bool map(const std::filesystem::path& filepath) {
            fd = open(filepath.c_str(), O_RDONLY);
            if (fd < 0) {
                return false;
            }

            struct stat st {};
            if (fstat(fd, &st) < 0) {
                return false;
            }
            size = st.st_size;

            data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (data == MAP_FAILED) {
                return false;
            }

            // Kick off readahead so disk I/O overlaps with header parse + allocations.
            if (size > ply_constants::FILE_SIZE_THRESHOLD_MB * 1024 * 1024) {
                madvise(data, size, MADV_SEQUENTIAL);
                madvise(data, size, MADV_WILLNEED);
                posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
            }

            return true;
        }
#endif

        [[nodiscard]] std::span<const char> as_span() const {
            return std::span{static_cast<const char*>(data), size};
        }
    };

    [[nodiscard]] std::expected<std::pair<size_t, FastPropertyLayout>, std::string>
    parse_header(const char* data, size_t file_size, bool read_playback = false) {
        LOG_TIMER_TRACE("PLY header parsing");

        LFS_ASSERT_MSG(data != nullptr,
                       std::format("PLY parser received a null buffer "
                                   "(data={}, file_size={})",
                                   static_cast<const void*>(data), file_size));

        // Check for PLY magic with both Unix and Windows line endings
        if (file_size < ply_constants::PLY_MIN_SIZE) {
            throw_ply_error(
                lfs::ErrorCode::DataLoss,
                "File too small to be valid PLY",
                lfs::SmallFields{}.add("available_bytes", static_cast<std::int64_t>(file_size)));
        }

        bool has_crlf = false;
        if (std::strncmp(data, "ply\r\n", 5) == 0) {
            has_crlf = true;
        } else if (std::strncmp(data, "ply\n", 4) != 0) {
            throw_ply_error(lfs::ErrorCode::InvalidArgument,
                            "Invalid PLY file - missing PLY header");
        }

        const char* ptr = data + (has_crlf ? 5 : 4);
        const size_t header_search_bytes = std::min(file_size, ply_constants::MAX_HEADER_BYTES);
        const char* end = data + header_search_bytes;

        FastPropertyLayout layout = {};
        bool is_binary = false;
        bool has_format = false;
        bool has_vertex_element = false;
        bool parsing_vertex = false;
        std::unordered_set<std::string> vertex_property_names;
        lfs::io::TemporalPlySignature temporal_signature;
        size_t lines_parsed = 0;
        constexpr size_t MAX_HEADER_LINES = 10000;

        while (ptr < end && lines_parsed < MAX_HEADER_LINES) {
            const char* line_start = ptr;
            const char* line_end = nullptr;

            // Handle both \n and \r\n line endings efficiently
            for (const char* p = ptr; p < end; ++p) {
                if (*p == '\n') {
                    line_end = p;
                    ptr = p + 1;
                    break;
                } else if (*p == '\r' && p + 1 < end && *(p + 1) == '\n') {
                    line_end = p;
                    ptr = p + 2;
                    break;
                }
            }

            if (!line_end)
                break;

            size_t line_len = line_end - line_start;
            lines_parsed++;

            // Skip empty lines and comments (# and spec PLY "comment" lines)
            if (line_len == 0 || line_start[0] == '#')
                continue;
            if (line_len >= 7 && std::strncmp(line_start, "comment", 7) == 0 &&
                (line_len == 7 || line_start[7] == ' ' || line_start[7] == '\t')) {
                const auto comment = trim_ascii_whitespace(std::string_view(line_start + 7, line_len - 7));
                const auto comment_end = comment.find_first_of(" \t");
                if (comment.substr(0, comment_end) == temporal_ply_range_comment) {
                    const auto values = trim_ascii_whitespace(comment.substr(temporal_ply_range_comment.size()));
                    const auto separator = values.find_first_of(" \t");
                    if (layout.temporal_time_range || separator == std::string_view::npos)
                        throw_ply_error(lfs::ErrorCode::InvalidArgument, "Invalid temporal PLY capture time range");

                    core::TemporalSplatTimeRange range{};
                    const auto start = values.substr(0, separator);
                    const auto finish = trim_ascii_whitespace(values.substr(separator));
                    const auto first = std::from_chars(start.data(), start.data() + start.size(), range.first_seconds);
                    const auto last = std::from_chars(finish.data(), finish.data() + finish.size(), range.last_seconds);
                    if (first.ec != std::errc{} || last.ec != std::errc{} ||
                        first.ptr != start.data() + start.size() || last.ptr != finish.data() + finish.size() || !range.valid()) {
                        throw_ply_error(lfs::ErrorCode::InvalidArgument, "Invalid temporal PLY capture time range");
                    }
                    layout.temporal_time_range = range;
                } else {
                    const auto iequals = [](const std::string_view a, const std::string_view b) noexcept {
                        if (a.size() != b.size())
                            return false;
                        for (size_t i = 0; i < a.size(); ++i) {
                            const unsigned char ca = static_cast<unsigned char>(a[i]);
                            const unsigned char cb = static_cast<unsigned char>(b[i]);
                            const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + ('a' - 'A')) : ca;
                            const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + ('a' - 'A')) : cb;
                            if (la != lb)
                                return false;
                        }
                        return true;
                    };
                    const auto colon = comment.find(':');
                    if (colon != std::string_view::npos) {
                        const auto key = trim_ascii_whitespace(comment.substr(0, colon));
                        const auto val = trim_ascii_whitespace(comment.substr(colon + 1));
                        if (iequals(key, "SplatRenderMode")) {
                            if (iequals(val, "mip")) {
                                layout.antialiased = true;
                            } else if (iequals(val, "default") || iequals(val, "2dgs")) {
                                layout.antialiased = false;
                            }
                        }
                    }
                }
                continue;
            }

            if (lines_parsed % 1000 == 0) {
                LOG_TRACE("Parsed {} header lines...", lines_parsed);
            }

            // Line parsing
            const std::string_view line(line_start, line_len);
            if (line.starts_with("format ")) {
                if (has_format) {
                    throw_ply_error(
                        lfs::ErrorCode::InvalidArgument,
                        std::format("PLY header must contain exactly one format line "
                                    "(duplicate_line={}, text='{}')",
                                    lines_parsed, line));
                }
                if (line != "format binary_little_endian 1.0") {
                    throw_ply_error(
                        lfs::ErrorCode::Unsupported,
                        std::format("only PLY format binary_little_endian 1.0 is supported "
                                    "(observed='{}', line={})",
                                    line, lines_parsed),
                        lfs::SmallFields{}.add("observed_format", std::string(line)));
                }
                is_binary = true;
                has_format = true;
            } else if (line.starts_with("element ")) {
                if (!has_format) {
                    throw_ply_error(
                        lfs::ErrorCode::InvalidArgument,
                        std::format("PLY format line must precede element declarations "
                                    "(format_seen=false, element_line={}, text='{}')",
                                    lines_parsed, line));
                }
                const std::string_view declaration = trim_ascii_whitespace(line.substr(8));
                const size_t name_end = declaration.find_first_of(" \t\r");
                if (name_end == std::string_view::npos)
                    throw_ply_error(lfs::ErrorCode::InvalidArgument,
                                    "Malformed PLY element declaration");
                const std::string_view element_name = declaration.substr(0, name_end);
                size_t element_count = 0;
                if (!is_valid_ply_property_name_token(element_name) ||
                    !parse_size_token(declaration.substr(name_end), element_count)) {
                    throw_ply_error(lfs::ErrorCode::InvalidArgument,
                                    "Malformed PLY element declaration");
                }

                if (element_name == ply_constants::VERTEX_ELEMENT) {
                    if (has_vertex_element) {
                        throw_ply_error(
                            lfs::ErrorCode::InvalidArgument,
                            std::format("PLY header must not declare the vertex element more than once "
                                        "(duplicate_line={}, text='{}')",
                                        lines_parsed, line));
                    }
                    if (element_count > ply_constants::MAX_PLY_VERTICES) {
                        throw_ply_error(
                            lfs::ErrorCode::ResourceExhausted,
                            std::format("PLY vertex count {} exceeds maximum supported limit {}",
                                        element_count, ply_constants::MAX_PLY_VERTICES));
                    }
                    layout.vertex_count = element_count;
                    layout.vertex_stride = 0;
                    has_vertex_element = true;
                    parsing_vertex = true;
                } else {
                    if (!has_vertex_element && element_count != 0) {
                        throw_ply_error(
                            lfs::ErrorCode::InvalidArgument,
                            std::format("PLY element '{}' with {} rows appears before vertex data",
                                        element_name, element_count),
                            lfs::SmallFields{}
                                .add("element", std::string(element_name))
                                .add("element_count", static_cast<std::int64_t>(element_count)));
                    }
                    parsing_vertex = false;
                }
            } else if (line_len >= 9 && std::strncmp(line_start, "property ", 9) == 0 && parsing_vertex) {
                std::string_view property_line(line_start + 9, line_len - 9);
                property_line = trim_ascii_whitespace(property_line);
                if (property_line.starts_with("list ")) {
                    throw_ply_error(lfs::ErrorCode::Unsupported,
                                    "PLY vertex list properties are not supported");
                }

                const size_t type_end = property_line.find_first_of(" \t\r");
                if (type_end == std::string_view::npos) {
                    throw_ply_error(lfs::ErrorCode::InvalidArgument,
                                    "Malformed PLY property line");
                }

                const std::string_view type = property_line.substr(0, type_end);
                std::string_view prop_name = trim_ascii_whitespace(property_line.substr(type_end));
                const size_t name_end = prop_name.find_first_of(" \t\r");
                if (name_end != std::string_view::npos) {
                    if (!trim_ascii_whitespace(prop_name.substr(name_end)).empty()) {
                        throw_ply_error(
                            lfs::ErrorCode::InvalidArgument,
                            std::format("PLY property declarations must contain exactly a type "
                                        "and name (header_line={}, property_type='{}', "
                                        "property_text='{}', trailing_text='{}')",
                                        lines_parsed, type, prop_name,
                                        trim_ascii_whitespace(prop_name.substr(name_end))));
                    }
                    prop_name = prop_name.substr(0, name_end);
                }
                if (prop_name.empty()) {
                    throw_ply_error(lfs::ErrorCode::InvalidArgument,
                                    "Malformed PLY property line");
                }
                if (!is_valid_ply_property_name_token(prop_name)) {
                    throw_ply_error(
                        lfs::ErrorCode::InvalidArgument,
                        std::format("PLY vertex property names must be non-empty tokens "
                                    "(header_line={}, property_type='{}', property_name='{}', "
                                    "property_name_length={})",
                                    lines_parsed, type, prop_name, prop_name.size()),
                        lfs::SmallFields{}.add("property_name", std::string(prop_name)));
                }
                if (!vertex_property_names.emplace(prop_name).second) {
                    throw_ply_error(
                        lfs::ErrorCode::InvalidArgument,
                        std::format("Duplicate PLY vertex property '{}'", prop_name),
                        lfs::SmallFields{}.add("property_name", std::string(prop_name)));
                }
                temporal_signature.observe(prop_name);
                ++layout.vertex_property_count;

                size_t property_size = 0;
                if (!ply_scalar_property_size(type, property_size)) {
                    throw_ply_error(
                        lfs::ErrorCode::Unsupported,
                        std::format("Unsupported PLY vertex property type '{}'", type),
                        lfs::SmallFields{}.add("property_type", std::string(type)));
                }

                if (read_playback) {
                    auto property = std::ranges::find(temporal_ply_property_names, prop_name);
                    if (property != temporal_ply_property_names.end() && is_float32_ply_type(type))
                        layout.temporal_offsets[property - temporal_ply_property_names.begin()] = layout.vertex_stride;
                }
                const bool gaussian_float_property =
                    prop_name == ply_constants::POS_X ||
                    prop_name == ply_constants::POS_Y ||
                    prop_name == ply_constants::POS_Z ||
                    prop_name == ply_constants::OPACITY ||
                    prop_name == ply_constants::OPACITY_LINEAR ||
                    prop_name.starts_with(ply_constants::DC_PREFIX) ||
                    prop_name.starts_with(ply_constants::REST_PREFIX) ||
                    prop_name.starts_with(ply_constants::SCALE_PREFIX) ||
                    prop_name.starts_with(ply_constants::ROT_PREFIX);
                if (gaussian_float_property && !is_float32_ply_type(type)) {
                    throw_ply_error(
                        lfs::ErrorCode::InvalidArgument,
                        std::format("PLY Gaussian property '{}' must be float32", prop_name),
                        lfs::SmallFields{}
                            .add("property_name", std::string(prop_name))
                            .add("property_type", std::string(type)));
                }

                if (is_float32_ply_type(type)) {
                    // Property recognition using first character + length
                    if (prop_name.size() == 1) {
                        switch (prop_name.front()) {
                        case 'x': layout.pos_x_offset = layout.vertex_stride; break;
                        case 'y': layout.pos_y_offset = layout.vertex_stride; break;
                        case 'z': layout.pos_z_offset = layout.vertex_stride; break;
                        default: break;
                        }
                    } else if (prop_name == ply_constants::OPACITY) {
                        layout.opacity_offset = layout.vertex_stride;
                    } else if (prop_name == ply_constants::OPACITY_LINEAR) {
                        layout.opacity_linear_offset = layout.vertex_stride;
                    } else if (prop_name.starts_with(ply_constants::DC_PREFIX)) {
                        int idx = 0;
                        if (!parse_property_index(prop_name, ply_constants::DC_PREFIX,
                                                  ply_constants::MAX_DC_COMPONENTS, idx)) {
                            throw_ply_error(
                                lfs::ErrorCode::InvalidArgument,
                                std::format("Invalid PLY DC coefficient property '{}'", prop_name),
                                lfs::SmallFields{}
                                    .add("property_name", std::string(prop_name))
                                    .add("max_exclusive", static_cast<std::int64_t>(
                                                              ply_constants::MAX_DC_COMPONENTS)));
                        }
                        layout.dc_offsets[idx] = layout.vertex_stride;
                        if (idx >= layout.dc_count)
                            layout.dc_count = idx + 1;
                    } else if (prop_name.starts_with(ply_constants::REST_PREFIX)) {
                        int idx = 0;
                        if (!parse_property_index(prop_name, ply_constants::REST_PREFIX,
                                                  ply_constants::MAX_REST_COMPONENTS, idx)) {
                            throw_ply_error(
                                lfs::ErrorCode::InvalidArgument,
                                std::format("Invalid PLY higher-order coefficient property '{}'", prop_name),
                                lfs::SmallFields{}
                                    .add("property_name", std::string(prop_name))
                                    .add("max_exclusive", static_cast<std::int64_t>(
                                                              ply_constants::MAX_REST_COMPONENTS)));
                        }
                        layout.rest_offsets[idx] = layout.vertex_stride;
                        if (idx >= layout.rest_count)
                            layout.rest_count = idx + 1;
                    } else if (prop_name.starts_with(ply_constants::SCALE_PREFIX)) {
                        int idx = 0;
                        if (!parse_property_index(prop_name, ply_constants::SCALE_PREFIX, 3, idx)) {
                            throw_ply_error(
                                lfs::ErrorCode::InvalidArgument,
                                std::format("Invalid PLY scale property '{}'", prop_name),
                                lfs::SmallFields{}.add("property_name", std::string(prop_name)));
                        }
                        layout.scale_offsets[idx] = layout.vertex_stride;
                    } else if (prop_name.starts_with(ply_constants::ROT_PREFIX)) {
                        int idx = 0;
                        if (!parse_property_index(prop_name, ply_constants::ROT_PREFIX, 4, idx)) {
                            throw_ply_error(
                                lfs::ErrorCode::InvalidArgument,
                                std::format("Invalid PLY rotation property '{}'", prop_name),
                                lfs::SmallFields{}.add("property_name", std::string(prop_name)));
                        }
                        layout.rot_offsets[idx] = layout.vertex_stride;
                    }
                }

                if (property_size > std::numeric_limits<size_t>::max() - layout.vertex_stride) {
                    throw_ply_error(lfs::ErrorCode::ResourceExhausted,
                                    "PLY vertex stride is too large");
                }
                layout.vertex_stride += property_size;
            } else if (line == "end_header") {
                if (read_playback && (temporal_signature.is_temporal() || layout.temporal_time_range) &&
                    (!layout.temporal_time_range || std::ranges::find(layout.temporal_offsets, SIZE_MAX) != layout.temporal_offsets.end()))
                    throw_ply_error(lfs::ErrorCode::DataLoss, "Temporal PLY requires a time range and all motion properties");
                if (!read_playback && (temporal_signature.is_temporal() || layout.temporal_time_range))
                    throw_ply_error(lfs::ErrorCode::Unsupported, "Temporal PLY playback requires a temporal splat reader");
                if (!has_format || !is_binary || !has_vertex_element) {
                    throw_ply_error(lfs::ErrorCode::Unsupported,
                                    "Only binary PLY with vertex element supported");
                }
                LOG_DEBUG("Header parsed: {} vertices, stride {} bytes, dc {}, rest {}",
                          layout.vertex_count, layout.vertex_stride, layout.dc_count, layout.rest_count);
                return std::make_pair(ptr - data, layout);
            }
        }

        if (lines_parsed >= MAX_HEADER_LINES) {
            std::string error_msg = std::format("Header too large - exceeded {} lines", MAX_HEADER_LINES);
            throw_ply_error(
                lfs::ErrorCode::InvalidArgument,
                std::move(error_msg),
                lfs::SmallFields{}.add("max_lines", static_cast<std::int64_t>(MAX_HEADER_LINES)));
        }

        if (file_size > ply_constants::MAX_HEADER_BYTES) {
            throw_ply_error(
                lfs::ErrorCode::InvalidArgument,
                "PLY header exceeds the 1 MiB byte budget",
                lfs::SmallFields{}.add(
                    "max_bytes", static_cast<std::int64_t>(ply_constants::MAX_HEADER_BYTES)));
        }
        throw_ply_error(lfs::ErrorCode::InvalidArgument,
                        "No end_header found in PLY file");
    }

    [[nodiscard]] float read_unaligned_float32(const char* ptr) {
        float value = 0.0f;
        std::memcpy(&value, ptr, sizeof(value));
        return value;
    }

    [[nodiscard]] float repair_infinite_opacity_logit(
        const float value,
        size_t* const repair_count) {
        if (std::isinf(value)) {
            if (repair_count != nullptr) {
                ++(*repair_count);
            }
            return std::copysign(ply_constants::OPACITY_LOGIT_CLAMP, value);
        }
        return value;
    }

    [[nodiscard]] float linear_opacity_to_logit(const float linear) {
        const float clamped = std::clamp(
            linear, ply_constants::LINEAR_OPACITY_EPS, 1.0f - ply_constants::LINEAR_OPACITY_EPS);
        return std::log(clamped / (1.0f - clamped));
    }

    [[nodiscard]] tbb::task_arena& ply_decode_arena() {
        static const int concurrency = std::max(
            1,
            std::min(ply_constants::MAX_DECODE_THREADS,
                     static_cast<int>(std::thread::hardware_concurrency())));
        static tbb::task_arena arena(concurrency);
        return arena;
    }

    template <typename Fn>
    void parallel_for_ply_rows(const size_t vertex_count,
                               const std::span<const size_t> rows,
                               const size_t block_size,
                               const Fn& fn) {
        ply_decode_arena().execute([&] {
            if (!rows.empty()) {
                tbb::parallel_for(tbb::blocked_range<size_t>(0, rows.size(), block_size),
                                  [&](const tbb::blocked_range<size_t>& range) {
                                      for (size_t output_row = range.begin(); output_row < range.end(); ++output_row) {
                                          fn(output_row, rows[output_row]);
                                      }
                                  });
                return;
            }

            tbb::parallel_for(tbb::blocked_range<size_t>(0, vertex_count, block_size),
                              [&](const tbb::blocked_range<size_t>& range) {
                                  for (size_t row = range.begin(); row < range.end(); ++row) {
                                      fn(row, row);
                                  }
                              });
        });
    }

    void validate_ply_layout_for_import(const FastPropertyLayout& layout) {
        if (layout.vertex_count == 0) {
            throw_ply_error(lfs::ErrorCode::InvalidArgument,
                            "PLY contains no vertices");
        }

        if (!layout.has_positions()) {
            throw_ply_error(lfs::ErrorCode::InvalidArgument,
                            "PLY vertex properties must include x, y, and z");
        }

        if (layout.has_any_scaling() && !layout.has_scaling()) {
            throw_ply_error(
                lfs::ErrorCode::InvalidArgument,
                "PLY scaling properties must include scale_0, scale_1, and scale_2",
                lfs::SmallFields{}.add(
                    "scale_properties_present",
                    static_cast<std::int64_t>((layout.scale_offsets[0] != SIZE_MAX) +
                                              (layout.scale_offsets[1] != SIZE_MAX) +
                                              (layout.scale_offsets[2] != SIZE_MAX))));
        }

        if (layout.has_any_rotation() && !layout.has_rotation()) {
            throw_ply_error(
                lfs::ErrorCode::InvalidArgument,
                "PLY rotation properties must include rot_0, rot_1, rot_2, and rot_3",
                lfs::SmallFields{}.add(
                    "rotation_properties_present",
                    static_cast<std::int64_t>((layout.rot_offsets[0] != SIZE_MAX) +
                                              (layout.rot_offsets[1] != SIZE_MAX) +
                                              (layout.rot_offsets[2] != SIZE_MAX) +
                                              (layout.rot_offsets[3] != SIZE_MAX))));
        }
        for (int i = 0; i < layout.dc_count; ++i) {
            if (layout.dc_offsets[i] == SIZE_MAX) {
                throw_ply_error(
                    lfs::ErrorCode::InvalidArgument,
                    std::format("PLY f_dc coefficient indices must be contiguous from zero "
                                "(missing_index={}, dc_count={})",
                                i, layout.dc_count),
                    lfs::SmallFields{}
                        .add("missing_index", static_cast<std::int64_t>(i))
                        .add("dc_count", static_cast<std::int64_t>(layout.dc_count)));
            }
        }
        for (int i = 0; i < layout.rest_count; ++i) {
            if (layout.rest_offsets[i] == SIZE_MAX) {
                throw_ply_error(
                    lfs::ErrorCode::InvalidArgument,
                    std::format("PLY f_rest coefficient indices must be contiguous from zero "
                                "(missing_index={}, rest_count={})",
                                i, layout.rest_count),
                    lfs::SmallFields{}
                        .add("missing_index", static_cast<std::int64_t>(i))
                        .add("rest_count", static_cast<std::int64_t>(layout.rest_count)));
            }
        }
        if (layout.dc_count != 0 && layout.dc_count % ply_constants::COLOR_CHANNELS != 0) {
            throw_ply_error(
                lfs::ErrorCode::InvalidArgument,
                std::format("PLY f_dc coefficient count must be divisible by three color channels "
                            "(dc_count={}, color_channels={})",
                            layout.dc_count, ply_constants::COLOR_CHANNELS),
                lfs::SmallFields{}.add("dc_count", static_cast<std::int64_t>(layout.dc_count)));
        }
        if (layout.rest_count != 0 && layout.rest_count % ply_constants::COLOR_CHANNELS != 0) {
            throw_ply_error(
                lfs::ErrorCode::InvalidArgument,
                std::format("PLY f_rest coefficient count must be divisible by three color channels "
                            "(rest_count={}, color_channels={})",
                            layout.rest_count, ply_constants::COLOR_CHANNELS),
                lfs::SmallFields{}.add("rest_count", static_cast<std::int64_t>(layout.rest_count)));
        }
        if (layout.rest_count > 0) {
            const int coefficients_per_channel =
                layout.rest_count / ply_constants::COLOR_CHANNELS;
            const int root = static_cast<int>(std::sqrt(coefficients_per_channel + 1));
            if (root * root != coefficients_per_channel + 1) {
                throw_ply_error(
                    lfs::ErrorCode::InvalidArgument,
                    std::format("PLY f_rest coefficient count does not describe a complete SH degree "
                                "(rest_count={}, coefficients_per_channel={}, candidate_root={})",
                                layout.rest_count, coefficients_per_channel, root),
                    lfs::SmallFields{}
                        .add("rest_count", static_cast<std::int64_t>(layout.rest_count))
                        .add("coefficients_per_channel",
                             static_cast<std::int64_t>(coefficients_per_channel))
                        .add("candidate_root", static_cast<std::int64_t>(root)));
            }
        }

        const auto assert_offset = [&](const size_t offset, const std::string_view property) {
            if (offset != SIZE_MAX) {
                LFS_ASSERT_MSG(offset <= layout.vertex_stride &&
                                   sizeof(float) <= layout.vertex_stride - offset,
                               std::format("PLY property '{}' extends past the vertex stride", property));
            }
        };
        assert_offset(layout.pos_x_offset, "x");
        assert_offset(layout.pos_y_offset, "y");
        assert_offset(layout.pos_z_offset, "z");
        assert_offset(layout.opacity_offset, "opacity");
        assert_offset(layout.opacity_linear_offset, "opacity_linear");
        for (const size_t offset : layout.scale_offsets)
            assert_offset(offset, "scale");
        for (const size_t offset : layout.rot_offsets)
            assert_offset(offset, "rotation");
        for (const size_t offset : layout.dc_offsets)
            assert_offset(offset, "f_dc");
        for (const size_t offset : layout.rest_offsets)
            assert_offset(offset, "f_rest");
    }

    [[nodiscard]] PlyImportValidation validate_ply_vertex_payload(const char* vertex_data,
                                                                  const FastPropertyLayout& layout,
                                                                  const LoadOptions& options) {
        LOG_TIMER_TRACE("PLY payload validation");

        PlyImportValidation validation;

        const auto read_field = [&](const char* row, const size_t offset, bool& invalid) {
            LFS_DEBUG_ASSERT_MSG(offset <= layout.vertex_stride &&
                                     sizeof(float) <= layout.vertex_stride - offset,
                                 std::format("PLY payload field must fit inside its vertex row "
                                             "(offset={}, field_size={}, vertex_stride={})",
                                             offset, sizeof(float), layout.vertex_stride));
            const float value = read_unaligned_float32(row + offset);
            if (!std::isfinite(value)) {
                invalid = true;
                ++validation.non_finite_value_count;
            }
            return value;
        };
        const auto read_opacity = [&](const char* row, const size_t offset, bool& invalid) {
            const float value = read_unaligned_float32(row + offset);
            if (layout.uses_linear_opacity()) {
                if (!std::isfinite(value)) {
                    invalid = true;
                    ++validation.non_finite_value_count;
                    return value;
                }
                return linear_opacity_to_logit(value);
            }
            if (std::isnan(value)) {
                invalid = true;
                ++validation.non_finite_value_count;
                return value;
            }
            return repair_infinite_opacity_logit(value, &validation.repaired_opacity_count);
        };

        for (size_t i = 0; i < layout.vertex_count; ++i) {
            if ((i % ply_constants::VALIDATION_CANCEL_INTERVAL) == 0) {
                throw_if_load_cancel_requested(options, "PLY validation cancelled");
            }

            const char* const row = vertex_data + i * layout.vertex_stride;
            bool invalid = false;

            (void)read_field(row, layout.pos_x_offset, invalid);
            (void)read_field(row, layout.pos_y_offset, invalid);
            (void)read_field(row, layout.pos_z_offset, invalid);

            if (layout.has_opacity()) {
                (void)read_opacity(row, layout.effective_opacity_offset(), invalid);
            }

            if (layout.has_scaling()) {
                (void)read_field(row, layout.scale_offsets[0], invalid);
                (void)read_field(row, layout.scale_offsets[1], invalid);
                (void)read_field(row, layout.scale_offsets[2], invalid);
            }

            if (layout.has_rotation()) {
                const float r0 = read_field(row, layout.rot_offsets[0], invalid);
                const float r1 = read_field(row, layout.rot_offsets[1], invalid);
                const float r2 = read_field(row, layout.rot_offsets[2], invalid);
                const float r3 = read_field(row, layout.rot_offsets[3], invalid);
                if (!invalid) {
                    const float norm_squared = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
                    if (!std::isfinite(norm_squared) ||
                        norm_squared <= ply_constants::MIN_ROTATION_NORM_SQUARED) {
                        invalid = true;
                        ++validation.zero_rotation_count;
                    }
                }
            }

            for (int coefficient = 0; coefficient < layout.dc_count; ++coefficient) {
                (void)read_field(row, layout.dc_offsets[coefficient], invalid);
            }
            for (int coefficient = 0; coefficient < layout.rest_count; ++coefficient) {
                (void)read_field(row, layout.rest_offsets[coefficient], invalid);
            }

            if (invalid) {
                if (validation.invalid_count == 0) {
                    validation.valid_rows.reserve(layout.vertex_count - 1);
                    for (size_t kept = 0; kept < i; ++kept) {
                        validation.valid_rows.push_back(kept);
                    }
                }
                ++validation.invalid_count;
            } else if (validation.invalid_count > 0) {
                validation.valid_rows.push_back(i);
            }
        }

        if (validation.invalid_count == 0) {
            return validation;
        }

        if (validation.invalid_count == layout.vertex_count) {
            throw_ply_error(
                lfs::ErrorCode::DataLoss,
                std::format(
                    "PLY contains no valid Gaussian splats after validation ({} invalid rows, {} non-finite values, {} zero-length rotations, {} repaired opacity values)",
                    validation.invalid_count,
                    validation.non_finite_value_count,
                    validation.zero_rotation_count,
                    validation.repaired_opacity_count),
                lfs::SmallFields{}
                    .add("invalid_rows", static_cast<std::int64_t>(validation.invalid_count))
                    .add("non_finite_values", static_cast<std::int64_t>(validation.non_finite_value_count))
                    .add("zero_rotations", static_cast<std::int64_t>(validation.zero_rotation_count))
                    .add("repaired_opacity_values", static_cast<std::int64_t>(validation.repaired_opacity_count))
                    .add("vertex_count", static_cast<std::int64_t>(layout.vertex_count)));
        }

        return validation;
    }

    void extract_positions_to_host(const char* vertex_data,
                                   const FastPropertyLayout& layout,
                                   const std::span<const size_t> rows,
                                   float* output) {
        if (!layout.has_positions())
            return;

        const size_t stride = layout.vertex_stride;
        if (!rows.empty()) {
            parallel_for_ply_rows(layout.vertex_count, rows, ply_constants::BLOCK_SIZE_LARGE, [&](const size_t output_row, const size_t source_row) {
                output[output_row * 3 + 0] = read_unaligned_float32(vertex_data + source_row * stride + layout.pos_x_offset);
                output[output_row * 3 + 1] = read_unaligned_float32(vertex_data + source_row * stride + layout.pos_y_offset);
                output[output_row * 3 + 2] = read_unaligned_float32(vertex_data + source_row * stride + layout.pos_z_offset);
            });
            return;
        }

        const size_t count = layout.vertex_count;
        LOG_DEBUG("Position extraction using TBB + SIMD for {} Gaussians", count);

#ifdef HAS_AVX2_SUPPORT
        static std::once_flag avx2_flag;
        static bool has_avx2 = false;

        std::call_once(avx2_flag, []() {
#ifdef _WIN32
            int cpuInfo[4];
            __cpuid(cpuInfo, 7);
            has_avx2 = (cpuInfo[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
            __builtin_cpu_init();
            has_avx2 = __builtin_cpu_supports("avx2");
#else
            has_avx2 = false;
#endif
        });

        if (has_avx2) {
            LOG_TRACE("Using AVX2 SIMD acceleration");

            tbb::parallel_for(tbb::blocked_range<size_t>(0, count, ply_constants::BLOCK_SIZE_LARGE),
                              [&](const tbb::blocked_range<size_t>& range) {
                                  size_t start = range.begin();
                                  size_t end = range.end();
                                  size_t range_size = end - start;
                                  size_t simd_end = start + (range_size & ~ply_constants::SIMD_WIDTH_MINUS_1);

                                  // C++23: [[assume]] for optimization
                                  [[assume(layout.pos_x_offset < stride)]];
                                  [[assume(layout.pos_y_offset < stride)]];
                                  [[assume(layout.pos_z_offset < stride)]];

                                  for (size_t i = start; i < simd_end; i += ply_constants::SIMD_WIDTH) {
#ifdef _MSC_VER
                                      _mm_prefetch((const char*)(vertex_data + (i + 16) * stride), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
                        __builtin_prefetch(vertex_data + (i + 16) * stride, 0, 1);
#endif

                                      __m256 x_vals = _mm256_set_ps(
                                          read_unaligned_float32(vertex_data + (i + 7) * stride + layout.pos_x_offset),
                                          read_unaligned_float32(vertex_data + (i + 6) * stride + layout.pos_x_offset),
                                          read_unaligned_float32(vertex_data + (i + 5) * stride + layout.pos_x_offset),
                                          read_unaligned_float32(vertex_data + (i + 4) * stride + layout.pos_x_offset),
                                          read_unaligned_float32(vertex_data + (i + 3) * stride + layout.pos_x_offset),
                                          read_unaligned_float32(vertex_data + (i + 2) * stride + layout.pos_x_offset),
                                          read_unaligned_float32(vertex_data + (i + 1) * stride + layout.pos_x_offset),
                                          read_unaligned_float32(vertex_data + i * stride + layout.pos_x_offset));

                                      __m256 y_vals = _mm256_set_ps(
                                          read_unaligned_float32(vertex_data + (i + 7) * stride + layout.pos_y_offset),
                                          read_unaligned_float32(vertex_data + (i + 6) * stride + layout.pos_y_offset),
                                          read_unaligned_float32(vertex_data + (i + 5) * stride + layout.pos_y_offset),
                                          read_unaligned_float32(vertex_data + (i + 4) * stride + layout.pos_y_offset),
                                          read_unaligned_float32(vertex_data + (i + 3) * stride + layout.pos_y_offset),
                                          read_unaligned_float32(vertex_data + (i + 2) * stride + layout.pos_y_offset),
                                          read_unaligned_float32(vertex_data + (i + 1) * stride + layout.pos_y_offset),
                                          read_unaligned_float32(vertex_data + i * stride + layout.pos_y_offset));

                                      __m256 z_vals = _mm256_set_ps(
                                          read_unaligned_float32(vertex_data + (i + 7) * stride + layout.pos_z_offset),
                                          read_unaligned_float32(vertex_data + (i + 6) * stride + layout.pos_z_offset),
                                          read_unaligned_float32(vertex_data + (i + 5) * stride + layout.pos_z_offset),
                                          read_unaligned_float32(vertex_data + (i + 4) * stride + layout.pos_z_offset),
                                          read_unaligned_float32(vertex_data + (i + 3) * stride + layout.pos_z_offset),
                                          read_unaligned_float32(vertex_data + (i + 2) * stride + layout.pos_z_offset),
                                          read_unaligned_float32(vertex_data + (i + 1) * stride + layout.pos_z_offset),
                                          read_unaligned_float32(vertex_data + i * stride + layout.pos_z_offset));

                                      alignas(32) float temp_x[8], temp_y[8], temp_z[8];
                                      _mm256_store_ps(temp_x, x_vals);
                                      _mm256_store_ps(temp_y, y_vals);
                                      _mm256_store_ps(temp_z, z_vals);

                                      for (int j = 0; j < ply_constants::SIMD_WIDTH; ++j) {
                                          const size_t idx = i + (7 - j);
                                          output[idx * 3 + 0] = temp_x[7 - j];
                                          output[idx * 3 + 1] = temp_y[7 - j];
                                          output[idx * 3 + 2] = temp_z[7 - j];
                                      }
                                  }

                                  for (size_t i = simd_end; i < end; ++i) {
                                      output[i * 3 + 0] = read_unaligned_float32(vertex_data + i * stride + layout.pos_x_offset);
                                      output[i * 3 + 1] = read_unaligned_float32(vertex_data + i * stride + layout.pos_y_offset);
                                      output[i * 3 + 2] = read_unaligned_float32(vertex_data + i * stride + layout.pos_z_offset);
                                  }
                              });
        } else
#endif
        {
            LOG_TRACE("Using optimized scalar processing");

            tbb::parallel_for(tbb::blocked_range<size_t>(0, count, ply_constants::BLOCK_SIZE_LARGE),
                              [&](const tbb::blocked_range<size_t>& range) {
                                  for (size_t i = range.begin(); i < range.end(); ++i) {
                                      output[i * 3 + 0] = read_unaligned_float32(vertex_data + i * stride + layout.pos_x_offset);
                                      output[i * 3 + 1] = read_unaligned_float32(vertex_data + i * stride + layout.pos_y_offset);
                                      output[i * 3 + 2] = read_unaligned_float32(vertex_data + i * stride + layout.pos_z_offset);
                                  }
                              });
        }
    }

    // SH coefficient extraction with per-coefficient offsets (handles arbitrary PLY property order)
    void extract_sh_coefficients_to_host(const char* __restrict__ vertex_data,
                                         const FastPropertyLayout& layout,
                                         const std::span<const size_t> rows,
                                         const size_t* __restrict__ coeff_offsets,
                                         const int coeff_count, const int channels,
                                         float* __restrict__ output) {
        if (coeff_count == 0)
            return;

        const size_t stride = layout.vertex_stride;
        const int B = coeff_count / channels;

        parallel_for_ply_rows(layout.vertex_count, rows, ply_constants::BLOCK_SIZE_SMALL, [=](const size_t output_row, const size_t source_row) {
            const size_t base = source_row * stride;
            const size_t out_base = output_row * B * channels;
            for (int j = 0; j < coeff_count; ++j) {
                const size_t offset = coeff_offsets[j];
                const float value = (offset != SIZE_MAX)
                                        ? read_unaligned_float32(vertex_data + base + offset)
                                        : 0.0f;
                const int channel = j / B;
                const int b = j % B;
                output[out_base + b * channels + channel] = value;
            }
        });
    }

    void extract_sh_coefficients_to_swizzled_host(const char* __restrict__ vertex_data,
                                                  const FastPropertyLayout& layout,
                                                  const std::span<const size_t> rows,
                                                  const size_t* __restrict__ coeff_offsets,
                                                  const int coeff_count,
                                                  const int channels,
                                                  const std::uint32_t layout_coeffs_rest,
                                                  float* __restrict__ output) {
        if (coeff_count == 0 || layout_coeffs_rest == 0)
            return;

        const size_t stride = layout.vertex_stride;
        const int B = coeff_count / channels;
        const auto max_component_count =
            static_cast<std::uint32_t>(layout_coeffs_rest * static_cast<std::uint32_t>(channels));

        const auto extract_row = [=](const size_t output_row, const size_t source_row) {
            const size_t base = source_row * stride;
            for (int j = 0; j < coeff_count; ++j) {
                const size_t offset = coeff_offsets[j];
                if (offset == SIZE_MAX) {
                    continue;
                }

                const int channel = j / B;
                const int b = j % B;
                const auto canonical_component =
                    static_cast<std::uint32_t>(b * channels + channel);
                if (canonical_component >= max_component_count) {
                    continue;
                }

                const auto slot = canonical_component / 4u;
                const auto component = canonical_component % 4u;
                const size_t dst_offset =
                    static_cast<size_t>(lfs::core::sh_swizzled_index(
                        static_cast<std::uint32_t>(output_row),
                        slot,
                        layout_coeffs_rest)) *
                        4u +
                    component;
                output[dst_offset] =
                    read_unaligned_float32(vertex_data + base + offset);
            }
        };

        parallel_for_ply_rows(layout.vertex_count, rows, ply_constants::BLOCK_SIZE_SMALL, extract_row);
    }

    [[nodiscard]] Tensor allocate_float_tensor(const std::span<const float> data,
                                               TensorShape shape,
                                               const LoadOptions& options,
                                               const std::string_view name,
                                               const size_t capacity = 0) {
        LFS_ASSERT_MSG(shape.elements() == data.size(),
                       std::format("PLY tensor shape must match its staging buffer "
                                   "(name='{}', shape_elements={}, staging_elements={})",
                                   name, shape.elements(), data.size()));
        Tensor tensor;
        if (data.empty()) {
            tensor = Tensor::zeros(std::move(shape), Device::CUDA, DataType::Float32);
        } else if (options.splat_tensor_allocator) {
            const size_t row_capacity = capacity != 0
                                            ? capacity
                                            : (shape.rank() > 0 ? shape[0] : 0);
            tensor = options.splat_tensor_allocator(
                shape, row_capacity, DataType::Float32, name);
        } else {
            tensor = Tensor::empty(shape, Device::CUDA, DataType::Float32);
        }
        tensor.set_name(std::string{name});
        return tensor;
    }

    class CudaUploadBatch {
    public:
        explicit CudaUploadBatch(const cudaStream_t stream) : stream_(stream) {}

        CudaUploadBatch(const CudaUploadBatch&) = delete;
        CudaUploadBatch& operator=(const CudaUploadBatch&) = delete;

        ~CudaUploadBatch() {
            if (!has_pending_cuda_work_) {
                return;
            }
            if (const cudaError_t status = cudaStreamSynchronize(stream_);
                status != cudaSuccess) {
                LOG_ERROR("PLY upload cleanup failed: {} ({})",
                          cudaGetErrorName(status), cudaGetErrorString(status));
            }
        }

        void enqueue(Tensor& tensor,
                     const std::span<const float> data,
                     const std::string_view name) {
            LFS_ASSERT_MSG(tensor.is_valid(),
                           std::format("PLY upload requires a valid destination tensor "
                                       "(name='{}', staging_elements={})",
                                       name, data.size()));
            if (data.empty()) {
                return;
            }

            if (tensor.device() == Device::CUDA) {
                const cudaError_t status = cudaMemcpyAsync(
                    tensor.data_ptr(),
                    data.data(),
                    data.size_bytes(),
                    cudaMemcpyHostToDevice,
                    stream_);
                if (status != cudaSuccess) {
                    throw_ply_error(
                        lfs::ErrorCode::ResourceExhausted,
                        std::format("CUDA upload failed for '{}': {} ({})", name,
                                    cudaGetErrorName(status), cudaGetErrorString(status)),
                        lfs::SmallFields{}.add("tensor_name", std::string(name)),
                        lfs::NativeError{
                            .domain = lfs::ErrorDomain::CUDA,
                            .code = static_cast<std::int64_t>(status),
                            .name = cudaGetErrorName(status)});
                }
                has_pending_cuda_work_ = true;
                tensor.record_stream(stream_);
            } else {
                std::memcpy(tensor.data_ptr(), data.data(), data.size_bytes());
            }
        }

        void wait() {
            if (!has_pending_cuda_work_) {
                return;
            }
            const cudaError_t status = cudaStreamSynchronize(stream_);
            has_pending_cuda_work_ = false;
            if (status != cudaSuccess) {
                throw_ply_error(
                    lfs::ErrorCode::ResourceExhausted,
                    std::format("CUDA upload batch failed: {} ({})",
                                cudaGetErrorName(status), cudaGetErrorString(status)),
                    {},
                    lfs::NativeError{
                        .domain = lfs::ErrorDomain::CUDA,
                        .code = static_cast<std::int64_t>(status),
                        .name = cudaGetErrorName(status)});
            }
        }

    private:
        cudaStream_t stream_ = nullptr;
        bool has_pending_cuda_work_ = false;
    };

    // Single property extraction to host memory
    void extract_property_to_host(const char* vertex_data, const FastPropertyLayout& layout,
                                  const std::span<const size_t> rows,
                                  size_t property_offset, float* output) {
        if (property_offset == SIZE_MAX)
            return;

        const size_t stride = layout.vertex_stride;
        parallel_for_ply_rows(layout.vertex_count, rows, ply_constants::BLOCK_SIZE_LARGE, [&](const size_t output_row, const size_t source_row) {
            output[output_row] = read_unaligned_float32(vertex_data + source_row * stride + property_offset);
        });
    }

    void extract_opacity_to_host(const char* vertex_data,
                                 const FastPropertyLayout& layout,
                                 const std::span<const size_t> rows,
                                 float* output,
                                 float* linear_output = nullptr) {
        if (!layout.has_opacity())
            return;

        const size_t stride = layout.vertex_stride;
        const size_t offset = layout.effective_opacity_offset();
        const bool is_linear = layout.uses_linear_opacity();
        parallel_for_ply_rows(layout.vertex_count, rows, ply_constants::BLOCK_SIZE_LARGE, [&](const size_t output_row, const size_t source_row) {
            const float value = read_unaligned_float32(vertex_data + source_row * stride + offset);
            if (is_linear && linear_output != nullptr) {
                linear_output[output_row] = std::isfinite(value) ? std::max(0.0f, value) : 0.0f;
            }
            output[output_row] = is_linear
                                     ? linear_opacity_to_logit(value)
                                     : repair_infinite_opacity_logit(value, nullptr);
        });
    }

    void extract_scaling_fused_to_host(const char* __restrict__ vertex_data,
                                       const FastPropertyLayout& layout,
                                       const std::span<const size_t> rows,
                                       float* __restrict__ output) {
        if (!layout.has_scaling())
            return;

        const size_t stride = layout.vertex_stride;
        const size_t s0 = layout.scale_offsets[0];
        const size_t s1 = layout.scale_offsets[1];
        const size_t s2 = layout.scale_offsets[2];

        parallel_for_ply_rows(layout.vertex_count, rows, ply_constants::BLOCK_SIZE_LARGE, [=](const size_t output_row, const size_t source_row) {
            const char* p = vertex_data + source_row * stride;
            output[output_row * 3 + 0] = read_unaligned_float32(p + s0);
            output[output_row * 3 + 1] = read_unaligned_float32(p + s1);
            output[output_row * 3 + 2] = read_unaligned_float32(p + s2);
        });
    }

    void extract_rotation_fused_to_host(const char* __restrict__ vertex_data,
                                        const FastPropertyLayout& layout,
                                        const std::span<const size_t> rows,
                                        float* __restrict__ output) {
        if (!layout.has_rotation())
            return;

        const size_t stride = layout.vertex_stride;
        const size_t r0 = layout.rot_offsets[0];
        const size_t r1 = layout.rot_offsets[1];
        const size_t r2 = layout.rot_offsets[2];
        const size_t r3 = layout.rot_offsets[3];

        parallel_for_ply_rows(layout.vertex_count, rows, ply_constants::BLOCK_SIZE_LARGE, [=](const size_t output_row, const size_t source_row) {
            const char* p = vertex_data + source_row * stride;
            output[output_row * 4 + 0] = read_unaligned_float32(p + r0);
            output[output_row * 4 + 1] = read_unaligned_float32(p + r1);
            output[output_row * 4 + 2] = read_unaligned_float32(p + r2);
            output[output_row * 4 + 3] = read_unaligned_float32(p + r3);
        });
    }

    // Pageable, not value-initialized. Pinning ~1.5 GB via cudaHostAlloc cost
    // ~700 ms on this path — far more than async H->D overlap could recoup.
    struct HostBuffer {
        float* ptr = nullptr;
        size_t count = 0;
        size_t requested_count = 0;
        bool alloc_failed = false;

        HostBuffer() = default;
        explicit HostBuffer(const size_t element_count, const bool zero_initialize = false)
            : count(element_count),
              requested_count(element_count) {
            if (count == 0)
                return;
            if (count > std::numeric_limits<size_t>::max() / sizeof(float)) {
                alloc_failed = true;
                count = 0;
                return;
            }
            ptr = static_cast<float*>(zero_initialize
                                          ? std::calloc(count, sizeof(float))
                                          : std::malloc(count * sizeof(float)));
            if (!ptr) {
                alloc_failed = true;
                count = 0;
            }
        }

        ~HostBuffer() {
            if (ptr)
                std::free(ptr);
        }

        HostBuffer(const HostBuffer&) = delete;
        HostBuffer& operator=(const HostBuffer&) = delete;

        HostBuffer(HostBuffer&& other) noexcept { swap(other); }
        HostBuffer& operator=(HostBuffer&& other) noexcept {
            if (this != &other) {
                if (ptr)
                    std::free(ptr);
                ptr = nullptr;
                count = 0;
                requested_count = 0;
                alloc_failed = false;
                swap(other);
            }
            return *this;
        }

    private:
        void swap(HostBuffer& other) noexcept {
            std::swap(ptr, other.ptr);
            std::swap(count, other.count);
            std::swap(requested_count, other.requested_count);
            std::swap(alloc_failed, other.alloc_failed);
        }
    };

    struct PlyHostStaging {
        HostBuffer means;
        HostBuffer sh0;
        HostBuffer shN_swizzled;
        HostBuffer opacity;
        HostBuffer opacity_linear;
        HostBuffer scaling;
        HostBuffer rotation;

        [[nodiscard]] bool valid() const {
            return !means.alloc_failed && !sh0.alloc_failed && !shN_swizzled.alloc_failed &&
                   !opacity.alloc_failed && !opacity_linear.alloc_failed &&
                   !scaling.alloc_failed && !rotation.alloc_failed;
        }
    };

    [[nodiscard]] PlyImportValidation extract_and_validate_ply_payload(
        const char* const vertex_data,
        const FastPropertyLayout& layout,
        const LoadOptions& options,
        const std::uint32_t layout_coeffs_rest,
        PlyHostStaging& host, std::span<core::TemporalSplatRow> motion) {
        LOG_TIMER_TRACE("PLY fused payload decode");

        const size_t stride = layout.vertex_stride;
        const int dc_coefficients_per_channel =
            layout.dc_count / ply_constants::COLOR_CHANNELS;
        const int rest_coefficients_per_channel =
            layout.rest_count / ply_constants::COLOR_CHANNELS;
        const auto max_rest_components = static_cast<std::uint32_t>(
            layout_coeffs_rest * ply_constants::COLOR_CHANNELS);

        std::atomic<size_t> invalid_rows{0};
        std::atomic<size_t> non_finite_values{0};
        std::atomic<size_t> zero_rotations{0};
        std::atomic<size_t> repaired_opacity{0};

        ply_decode_arena().execute([&] {
            tbb::parallel_for(
                tbb::blocked_range<size_t>(0, layout.vertex_count,
                                           ply_constants::BLOCK_SIZE_LARGE),
                [&](const tbb::blocked_range<size_t>& range) {
                    throw_if_load_cancel_requested(options, "PLY decode cancelled");

                    size_t local_invalid_rows = 0;
                    size_t local_non_finite_values = 0;
                    size_t local_zero_rotations = 0;
                    size_t local_repaired_opacity = 0;

                    for (size_t row_index = range.begin(); row_index < range.end(); ++row_index) {
                        const char* const row = vertex_data + row_index * stride;
                        bool invalid = false;
                        const auto read_field = [&](const size_t offset) {
                            LFS_DEBUG_ASSERT_MSG(
                                offset <= stride && sizeof(float) <= stride - offset,
                                std::format("PLY payload field must fit inside its vertex row "
                                            "(offset={}, field_size={}, vertex_stride={})",
                                            offset, sizeof(float), stride));
                            const float value = read_unaligned_float32(row + offset);
                            if (!std::isfinite(value)) {
                                invalid = true;
                                ++local_non_finite_values;
                            }
                            return value;
                        };
                        const auto read_opacity = [&] {
                            const float value =
                                read_unaligned_float32(row + layout.effective_opacity_offset());
                            if (layout.uses_linear_opacity()) {
                                if (!std::isfinite(value)) {
                                    invalid = true;
                                    ++local_non_finite_values;
                                    if (host.opacity_linear.ptr) {
                                        host.opacity_linear.ptr[row_index] = 0.0f;
                                    }
                                    return value;
                                }
                                if (host.opacity_linear.ptr) {
                                    host.opacity_linear.ptr[row_index] = std::max(0.0f, value);
                                }
                                return linear_opacity_to_logit(value);
                            }
                            if (std::isnan(value)) {
                                invalid = true;
                                ++local_non_finite_values;
                                return value;
                            }
                            return repair_infinite_opacity_logit(
                                value,
                                &local_repaired_opacity);
                        };

                        host.means.ptr[row_index * 3 + 0] = read_field(layout.pos_x_offset);
                        host.means.ptr[row_index * 3 + 1] = read_field(layout.pos_y_offset);
                        host.means.ptr[row_index * 3 + 2] = read_field(layout.pos_z_offset);

                        host.opacity.ptr[row_index] = layout.has_opacity()
                                                          ? read_opacity()
                                                          : 0.0f;

                        if (layout.has_scaling()) {
                            host.scaling.ptr[row_index * 3 + 0] = read_field(layout.scale_offsets[0]);
                            host.scaling.ptr[row_index * 3 + 1] = read_field(layout.scale_offsets[1]);
                            host.scaling.ptr[row_index * 3 + 2] = read_field(layout.scale_offsets[2]);
                        } else {
                            host.scaling.ptr[row_index * 3 + 0] = ply_constants::DEFAULT_LOG_SCALE;
                            host.scaling.ptr[row_index * 3 + 1] = ply_constants::DEFAULT_LOG_SCALE;
                            host.scaling.ptr[row_index * 3 + 2] = ply_constants::DEFAULT_LOG_SCALE;
                        }

                        if (layout.has_rotation()) {
                            const float r0 = read_field(layout.rot_offsets[0]);
                            const float r1 = read_field(layout.rot_offsets[1]);
                            const float r2 = read_field(layout.rot_offsets[2]);
                            const float r3 = read_field(layout.rot_offsets[3]);
                            host.rotation.ptr[row_index * 4 + 0] = r0;
                            host.rotation.ptr[row_index * 4 + 1] = r1;
                            host.rotation.ptr[row_index * 4 + 2] = r2;
                            host.rotation.ptr[row_index * 4 + 3] = r3;
                            if (!invalid) {
                                const float norm_squared = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
                                if (!std::isfinite(norm_squared) ||
                                    norm_squared <= ply_constants::MIN_ROTATION_NORM_SQUARED) {
                                    invalid = true;
                                    ++local_zero_rotations;
                                }
                            }
                        } else {
                            host.rotation.ptr[row_index * 4 + 0] =
                                ply_constants::IDENTITY_QUATERNION_W;
                            host.rotation.ptr[row_index * 4 + 1] = 0.0f;
                            host.rotation.ptr[row_index * 4 + 2] = 0.0f;
                            host.rotation.ptr[row_index * 4 + 3] = 0.0f;
                        }

                        if (layout.dc_count > 0) {
                            const size_t output_base = static_cast<size_t>(row_index) *
                                                       static_cast<size_t>(layout.dc_count);
                            for (int coefficient = 0; coefficient < layout.dc_count; ++coefficient) {
                                const int channel = coefficient / dc_coefficients_per_channel;
                                const int basis = coefficient % dc_coefficients_per_channel;
                                host.sh0.ptr[output_base +
                                             static_cast<size_t>(basis * ply_constants::COLOR_CHANNELS + channel)] =
                                    read_field(layout.dc_offsets[coefficient]);
                            }
                        } else {
                            host.sh0.ptr[row_index * 3 + 0] = 0.0f;
                            host.sh0.ptr[row_index * 3 + 1] = 0.0f;
                            host.sh0.ptr[row_index * 3 + 2] = 0.0f;
                        }

                        for (int coefficient = 0; coefficient < layout.rest_count; ++coefficient) {
                            const float value = read_field(layout.rest_offsets[coefficient]);
                            const int channel = coefficient / rest_coefficients_per_channel;
                            const int basis = coefficient % rest_coefficients_per_channel;
                            const auto canonical_component = static_cast<std::uint32_t>(
                                basis * ply_constants::COLOR_CHANNELS + channel);
                            if (canonical_component >= max_rest_components) {
                                continue;
                            }
                            const auto slot = canonical_component / 4u;
                            const auto component = canonical_component % 4u;
                            const size_t destination =
                                static_cast<size_t>(lfs::core::sh_swizzled_index(
                                    static_cast<std::uint32_t>(row_index), slot,
                                    layout_coeffs_rest)) *
                                    4u +
                                component;
                            host.shN_swizzled.ptr[destination] = value;
                        }

                        if (!motion.empty()) {
                            auto& values = motion[row_index];
                            for (size_t i = 0; i < values.size(); ++i)
                                values[i] = read_unaligned_float32(row + layout.temporal_offsets[i]);
                            invalid |= !core::valid_temporal_splat_row(values);
                        }
                        if (invalid) {
                            ++local_invalid_rows;
                        }
                    }

                    invalid_rows.fetch_add(local_invalid_rows, std::memory_order_relaxed);
                    non_finite_values.fetch_add(local_non_finite_values,
                                                std::memory_order_relaxed);
                    zero_rotations.fetch_add(local_zero_rotations, std::memory_order_relaxed);
                    repaired_opacity.fetch_add(local_repaired_opacity,
                                               std::memory_order_relaxed);
                });
        });

        return {
            .valid_rows = {},
            .invalid_count = invalid_rows.load(std::memory_order_relaxed),
            .non_finite_value_count = non_finite_values.load(std::memory_order_relaxed),
            .zero_rotation_count = zero_rotations.load(std::memory_order_relaxed),
            .repaired_opacity_count = repaired_opacity.load(std::memory_order_relaxed),
        };
    }

    namespace {
        constexpr std::size_t kDefaultPlyQ16BandPrims = std::size_t{1} << 20;
        std::atomic<std::size_t> g_ply_q16_band_prims{kDefaultPlyQ16BandPrims};

        [[nodiscard]] std::size_t ply_q16_band_prims() {
            return g_ply_q16_band_prims.load(std::memory_order_relaxed);
        }

        [[noreturn]] void throw_cuda_ply(const cudaError_t status, const std::string_view what) {
            throw_ply_error(
                lfs::ErrorCode::ResourceExhausted,
                std::format("PLY q16 encode failed ({}): {} ({})",
                            what, cudaGetErrorName(status), cudaGetErrorString(status)),
                {},
                lfs::NativeError{
                    .domain = lfs::ErrorDomain::CUDA,
                    .code = static_cast<std::int64_t>(status),
                    .name = cudaGetErrorName(status)});
        }

        struct CudaStreamOwner {
            cudaStream_t stream = nullptr;

            CudaStreamOwner() {
                const cudaError_t status =
                    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
                if (status != cudaSuccess) {
                    stream = nullptr;
                    throw_cuda_ply(status, "cudaStreamCreateWithFlags");
                }
            }

            ~CudaStreamOwner() noexcept {
                if (stream) {
                    lfs::core::CudaMemoryPool::instance().release_stream(stream);
                    (void)cudaStreamDestroy(stream);
                }
            }

            CudaStreamOwner(const CudaStreamOwner&) = delete;
            CudaStreamOwner& operator=(const CudaStreamOwner&) = delete;
        };

        void encode_host_shN_to_q16(const HostBuffer& host_shN,
                                    Tensor& codes,
                                    Tensor& bounds,
                                    const size_t n_prims,
                                    const std::uint32_t rest) {
            if (n_prims == 0 || rest == 0) {
                return;
            }

            const size_t band_prims = ply_q16_band_prims();
            LFS_ASSERT_MSG(band_prims >= 256 && (band_prims % 256u) == 0,
                           "PLY q16 band must be a multiple of 256");
            const size_t staging_prims = std::min(band_prims, n_prims);
            const size_t staging_floats =
                lfs::core::sh_swizzled_float_count(staging_prims, rest);
            CudaStreamOwner encode_stream;
            const cudaStream_t stream = encode_stream.stream;
            Tensor staging = Tensor::empty(
                TensorShape({staging_floats}), Device::CUDA, DataType::Float32, false);
            staging.set_name("ply.shN_q16_staging");
            // The staging block comes from the current stream's cache; the encode
            // stream waits for that stream's last users of it before overwriting it.
            staging.sync_to_stream(stream);

            auto* const codes_u16 = static_cast<std::uint16_t*>(
                lfs::core::resolve_exportable_device_ptr(codes));
            auto* const bounds_f = static_cast<float*>(
                lfs::core::resolve_exportable_device_ptr(bounds));
            if (!codes_u16 || !bounds_f || staging.ptr<float>() == nullptr) {
                throw_ply_error(lfs::ErrorCode::Internal,
                                "PLY q16 encode missing device pointers");
            }

            for (size_t p0 = 0; p0 < n_prims; p0 += band_prims) {
                const size_t n_band = std::min(band_prims, n_prims - p0);
                const size_t src_off = lfs::core::sh_swizzled_float_count(p0, rest);
                const size_t src_n = lfs::core::sh_swizzled_float_count(n_band, rest);
                LFS_ASSERT_MSG(src_off + src_n <= host_shN.count,
                               "PLY q16 band exceeds host shN staging");
                const cudaError_t copy_status = cudaMemcpyAsync(
                    staging.ptr<float>(),
                    host_shN.ptr + src_off,
                    src_n * sizeof(float),
                    cudaMemcpyHostToDevice,
                    stream);
                if (copy_status != cudaSuccess) {
                    throw_cuda_ply(copy_status, "cudaMemcpyAsync shN band");
                }
                lfs::core::sh_value_quant::encode_shN_float4_to_u16(
                    staging.ptr<float>(),
                    codes_u16 + lfs::core::sh_value_quant::sh_value_u16_count(p0, rest),
                    bounds_f + lfs::core::sh_value_quant::n_bounds_for_prims(p0) * 2,
                    n_band,
                    rest,
                    stream);
            }

            const cudaError_t sync_status = cudaStreamSynchronize(stream);
            if (sync_status != cudaSuccess) {
                throw_cuda_ply(sync_status, "cudaStreamSynchronize q16 encode");
            }
        }
    } // namespace

    void set_ply_q16_band_prims_for_tests(const std::size_t band_prims) {
        if (band_prims == 0) {
            g_ply_q16_band_prims.store(kDefaultPlyQ16BandPrims, std::memory_order_relaxed);
            return;
        }
        LFS_ASSERT_MSG((band_prims % 256u) == 0,
                       "PLY q16 test band must be a multiple of 256");
        g_ply_q16_band_prims.store(band_prims, std::memory_order_relaxed);
    }

    // Main function - returns SplatData
    [[nodiscard]] lfs::Result<LoadOutcome<SplatData>>
    load_ply(const std::filesystem::path& filepath, const LoadOptions& options, project::TemporalSplatPlayback* playback) {
        return detail::load_ply_with_staging_budget(filepath, options, playback,
                                                    ply_constants::PLY_STAGING_MEMORY_CHECK_THRESHOLD, get_available_physical_memory);
    }

    lfs::Result<LoadOutcome<SplatData>>
    detail::load_ply_with_staging_budget(const std::filesystem::path& filepath, const LoadOptions& options,
                                         project::TemporalSplatPlayback* playback, std::size_t check_threshold,
                                         const std::function<std::size_t()>& available_host_bytes) {
        try {
            LOG_TIMER("PLY File Loading");
            const auto start_time = std::chrono::steady_clock::now();

            if (!lfs::core::native_fs::exists(filepath)) {
                throw_ply_error(
                    lfs::ErrorCode::NotFound,
                    std::format("PLY file does not exist: {}", lfs::core::path_to_utf8(filepath)));
            }
            throw_if_load_cancel_requested(options, "PLY load cancelled");

            // Memory map
            MMappedFile mapped_file;
            if (!mapped_file.map(filepath)) {
                throw_ply_error(lfs::ErrorCode::Internal,
                                "Failed to memory map PLY file");
            }

            const char* data = static_cast<const char*>(mapped_file.data);
            const size_t file_size = mapped_file.size;

            // Ultra-fast header parsing
            auto parse_result = parse_header(data, file_size, playback != nullptr);
            auto [data_offset, layout] = parse_result.value();
            const char* vertex_data = data + data_offset;

            if (layout.vertex_stride == 0) {
                throw_ply_error(lfs::ErrorCode::InvalidArgument,
                                "PLY header declares no vertex properties");
            }

            const size_t body_bytes_available = file_size - data_offset;
            size_t body_bytes_required = 0;
            if (!checked_mul_size(layout.vertex_count, layout.vertex_stride, body_bytes_required)) {
                throw_ply_error(lfs::ErrorCode::ResourceExhausted,
                                "PLY header declares an impossibly large vertex body");
            }
            if (body_bytes_required > body_bytes_available) {
                const size_t missing = body_bytes_required - body_bytes_available;
                const size_t complete_vertices = body_bytes_available / layout.vertex_stride;
                std::string error_msg = std::format(
                    "PLY file is truncated: header declares {} vertices ({} bytes/vertex = {} bytes), "
                    "but file body has only {} bytes ({} complete vertices). Missing {} bytes (~{} MB). "
                    "Re-export or re-download the source file.",
                    layout.vertex_count, layout.vertex_stride, body_bytes_required,
                    body_bytes_available, complete_vertices, missing, missing / (1024 * 1024));
                throw_ply_error(
                    lfs::ErrorCode::DataLoss,
                    std::move(error_msg),
                    lfs::SmallFields{}
                        .add("declared_vertices", static_cast<std::int64_t>(layout.vertex_count))
                        .add("vertex_stride", static_cast<std::int64_t>(layout.vertex_stride))
                        .add("required_bytes", static_cast<std::int64_t>(body_bytes_required))
                        .add("available_bytes", static_cast<std::int64_t>(body_bytes_available))
                        .add("complete_vertices", static_cast<std::int64_t>(complete_vertices))
                        .add("missing_bytes", static_cast<std::int64_t>(missing)));
            }

            validate_ply_layout_for_import(layout);

            // Determine SH dimensions
            int sh0_dim1 = 1, sh0_dim2 = ply_constants::COLOR_CHANNELS;
            int shN_dim1 = 0;
            std::uint32_t layout_rest = 0;
            if (layout.dc_count > 0 && layout.dc_count % ply_constants::COLOR_CHANNELS == 0) {
                sh0_dim1 = layout.dc_count / ply_constants::COLOR_CHANNELS;
            }
            if (layout.rest_count > 0 && layout.rest_count % ply_constants::COLOR_CHANNELS == 0) {
                shN_dim1 = layout.rest_count / ply_constants::COLOR_CHANNELS;
                layout_rest =
                    lfs::core::sh_rest_coefficients_for_degree(
                        static_cast<int>(std::sqrt(shN_dim1 + ply_constants::SH_DEGREE_OFFSET)) -
                        ply_constants::SH_DEGREE_OFFSET);
            }

            auto checked_float_count = [](const size_t a,
                                          const size_t b,
                                          const std::string_view label) {
                size_t result = 0;
                if (!checked_mul_size(a, b, result)) {
                    throw_ply_error(
                        lfs::ErrorCode::ResourceExhausted,
                        std::format("PLY load size overflow while allocating {}", label),
                        lfs::SmallFields{}.add("component", std::string(label)));
                }
                return result;
            };

            const auto shN_count_for = [&](const size_t gaussian_count) {
                if (layout_rest == 0) {
                    return size_t{0};
                }
                const size_t block_count = lfs::core::sh_swizzled_block_count(gaussian_count);
                const size_t slot_floats =
                    static_cast<size_t>(lfs::core::sh_float4_slots_for_rest(layout_rest)) *
                    static_cast<size_t>(lfs::core::kShReorderSize) * 4u;
                return checked_float_count(block_count, slot_floats, "SplatData.shN");
            };

            const auto make_staging = [&](const size_t gaussian_count) {
                const size_t means_f = checked_float_count(gaussian_count, 3, "SplatData.means");
                const size_t sh0_f = checked_float_count(
                    checked_float_count(gaussian_count,
                                        static_cast<size_t>(sh0_dim1),
                                        "SplatData.sh0"),
                    static_cast<size_t>(sh0_dim2),
                    "SplatData.sh0");
                const size_t shN_f = shN_count_for(gaussian_count);
                const size_t opacity_f = gaussian_count;
                const size_t opacity_linear_f = layout.uses_linear_opacity() ? gaussian_count : 0;
                const size_t scaling_f = checked_float_count(gaussian_count, 3, "SplatData.scaling");
                const size_t rotation_f = checked_float_count(gaussian_count, 4, "SplatData.rotation");

                size_t total_floats = 0;
                for (const size_t part : {means_f, sh0_f, shN_f, opacity_f, opacity_linear_f, scaling_f, rotation_f}) {
                    if (part > std::numeric_limits<size_t>::max() - total_floats) {
                        throw_ply_error(lfs::ErrorCode::ResourceExhausted,
                                        "PLY staging buffer size overflow");
                    }
                    total_floats += part;
                }
                size_t total_bytes = 0;
                if (!checked_mul_size(total_floats, sizeof(float), total_bytes)) {
                    throw_ply_error(lfs::ErrorCode::ResourceExhausted,
                                    "PLY staging buffer size overflow");
                }
                // Keep the previous behavior up to 12 GiB. Above it, check available host RAM before allocation.
                if (total_bytes > check_threshold) {
                    const auto available = available_host_bytes();
                    if (total_bytes > available) {
                        throw_ply_error(
                            lfs::ErrorCode::ResourceExhausted,
                            std::format("PLY staging buffer ({} bytes) exceeds available host memory ({} bytes)",
                                        total_bytes, available),
                            lfs::SmallFields{}
                                .add("gaussian_count", static_cast<std::int64_t>(gaussian_count))
                                .add("requested_bytes", static_cast<std::int64_t>(total_bytes))
                                .add("available_host_bytes", static_cast<std::int64_t>(available)));
                    }
                }

                return PlyHostStaging{
                    .means = HostBuffer(means_f),
                    .sh0 = HostBuffer(sh0_f),
                    .shN_swizzled = HostBuffer(shN_f, true),
                    .opacity = HostBuffer(opacity_f),
                    .opacity_linear = HostBuffer(opacity_linear_f),
                    .scaling = HostBuffer(scaling_f),
                    .rotation = HostBuffer(rotation_f),
                };
            };

            const auto describe_staging_failure = [](const PlyHostStaging& staging) {
                lfs::SmallFields fields{};
                const auto note = [&](const HostBuffer& buffer, const std::string_view name) {
                    if (buffer.alloc_failed) {
                        fields.add(std::format("{}_requested_floats", name),
                                   static_cast<std::int64_t>(buffer.requested_count));
                    }
                };
                note(staging.means, "means");
                note(staging.sh0, "sh0");
                note(staging.shN_swizzled, "shN");
                note(staging.opacity, "opacity");
                note(staging.opacity_linear, "opacity_linear");
                note(staging.scaling, "scaling");
                note(staging.rotation, "rotation");
                return fields;
            };

            const auto header_ready_at = std::chrono::steady_clock::now();
            size_t N = layout.vertex_count;
            PlyHostStaging host = make_staging(N);
            if (!host.valid()) {
                throw_ply_error(
                    lfs::ErrorCode::ResourceExhausted,
                    "Failed to allocate host staging buffers for PLY load",
                    describe_staging_failure(host).add(
                        "gaussian_count", static_cast<std::int64_t>(N)));
            }

            std::vector<core::TemporalSplatRow> motion(layout.temporal_time_range ? layout.vertex_count : 0);
            PlyImportValidation validation = extract_and_validate_ply_payload(
                vertex_data, layout, options, layout_rest, host, motion);
            if (!motion.empty() && validation.invalid_count)
                throw_ply_error(lfs::ErrorCode::DataLoss, "Invalid temporal PLY geometry or motion row");

            // Clean PLYs take the fused one-pass path above. Invalid rows are rare;
            // preserve their established compaction semantics with the slower indexed
            // fallback rather than making every import pay for a row map.
            if (validation.invalid_count > 0) {
                const PlyImportValidation fused_validation = validation;
                validation = validate_ply_vertex_payload(vertex_data, layout, options);
                LFS_ASSERT_MSG(
                    validation.invalid_count == fused_validation.invalid_count &&
                        validation.non_finite_value_count == fused_validation.non_finite_value_count &&
                        validation.zero_rotation_count == fused_validation.zero_rotation_count &&
                        validation.repaired_opacity_count ==
                            fused_validation.repaired_opacity_count,
                    std::format("PLY fused validation must match compaction validation "
                                "(fused_invalid={}, compact_invalid={}, "
                                "fused_non_finite={}, compact_non_finite={}, "
                                "fused_zero_rotation={}, compact_zero_rotation={}, "
                                "fused_opacity_repairs={}, compact_opacity_repairs={})",
                                fused_validation.invalid_count, validation.invalid_count,
                                fused_validation.non_finite_value_count,
                                validation.non_finite_value_count,
                                fused_validation.zero_rotation_count,
                                validation.zero_rotation_count,
                                fused_validation.repaired_opacity_count,
                                validation.repaired_opacity_count));

                N = validation.output_count(layout.vertex_count);
                // Do not hold the full-size fused staging allocation while creating
                // the compact fallback buffers.
                host = {};
                host = make_staging(N);
                if (!host.valid()) {
                    throw_ply_error(
                        lfs::ErrorCode::ResourceExhausted,
                        "Failed to allocate compacted PLY staging buffers",
                        describe_staging_failure(host).add(
                            "gaussian_count", static_cast<std::int64_t>(N)));
                }
                const std::span<const size_t> rows_to_load(validation.valid_rows);
                extract_positions_to_host(vertex_data, layout, rows_to_load, host.means.ptr);

                if (layout.dc_count > 0) {
                    extract_sh_coefficients_to_host(vertex_data,
                                                    layout,
                                                    rows_to_load,
                                                    layout.dc_offsets,
                                                    layout.dc_count,
                                                    ply_constants::COLOR_CHANNELS,
                                                    host.sh0.ptr);
                } else {
                    std::fill(host.sh0.ptr, host.sh0.ptr + host.sh0.count, 0.0f);
                }

                if (host.shN_swizzled.count > 0) {
                    extract_sh_coefficients_to_swizzled_host(
                        vertex_data,
                        layout,
                        rows_to_load,
                        layout.rest_offsets,
                        layout.rest_count,
                        ply_constants::COLOR_CHANNELS,
                        layout_rest,
                        host.shN_swizzled.ptr);
                }

                if (layout.has_opacity()) {
                    extract_opacity_to_host(vertex_data, layout, rows_to_load,
                                            host.opacity.ptr,
                                            host.opacity_linear.ptr);
                } else {
                    std::fill(host.opacity.ptr, host.opacity.ptr + host.opacity.count, 0.0f);
                }

                if (layout.has_scaling()) {
                    extract_scaling_fused_to_host(vertex_data, layout, rows_to_load,
                                                  host.scaling.ptr);
                } else {
                    std::fill(host.scaling.ptr,
                              host.scaling.ptr + host.scaling.count,
                              ply_constants::DEFAULT_LOG_SCALE);
                }

                if (layout.has_rotation()) {
                    extract_rotation_fused_to_host(vertex_data, layout, rows_to_load,
                                                   host.rotation.ptr);
                } else {
                    ply_decode_arena().execute([&] {
                        tbb::parallel_for(
                            tbb::blocked_range<size_t>(0, N, ply_constants::BLOCK_SIZE_LARGE),
                            [&](const tbb::blocked_range<size_t>& range) {
                                for (size_t i = range.begin(); i < range.end(); ++i) {
                                    host.rotation.ptr[i * 4 + 0] =
                                        ply_constants::IDENTITY_QUATERNION_W;
                                    host.rotation.ptr[i * 4 + 1] = 0.0f;
                                    host.rotation.ptr[i * 4 + 2] = 0.0f;
                                    host.rotation.ptr[i * 4 + 3] = 0.0f;
                                }
                            });
                    });
                }
            }

            std::vector<Diagnostic> warnings;
            if (validation.invalid_count > 0) {
                warnings.push_back(Diagnostic{
                    .code = lfs::ErrorCode::DataLoss,
                    .message = std::format(
                        "PLY validation discarded {} invalid splat(s) before import "
                        "({} non-finite values, {} zero-length rotations)",
                        validation.invalid_count, validation.non_finite_value_count,
                        validation.zero_rotation_count),
                    .fields = lfs::SmallFields{}
                                  .add("invalid_rows", static_cast<std::int64_t>(validation.invalid_count))
                                  .add("non_finite_values", static_cast<std::int64_t>(validation.non_finite_value_count))
                                  .add("zero_rotations", static_cast<std::int64_t>(validation.zero_rotation_count)),
                });
            }
            if (validation.repaired_opacity_count > 0) {
                warnings.push_back(Diagnostic{
                    .code = lfs::ErrorCode::DataLoss,
                    .message = std::format(
                        "PLY validation repaired {} infinite opacity logit value(s) before import",
                        validation.repaired_opacity_count),
                    .fields = lfs::SmallFields{}
                                  .add("repaired_opacity_values", static_cast<std::int64_t>(validation.repaired_opacity_count)),
                });
                LOG_WARN(
                    "PLY validation repaired {} infinite opacity logit value(s) before import",
                    validation.repaired_opacity_count);
            }
            throw_if_load_cancel_requested(options, "PLY load cancelled");
            const auto decode_complete_at = std::chrono::steady_clock::now();
            LOG_INFO("Extracted {} Gaussians from PLY", N);

            const auto host_span = [](const HostBuffer& buffer) -> std::span<const float> {
                return {buffer.ptr, buffer.count};
            };

            LOG_DEBUG("Creating Tensor objects and uploading to CUDA");

            const bool encode_shN_q16 =
                options.shN_q16 &&
                static_cast<bool>(options.splat_tensor_allocator) &&
                layout_rest > 0 &&
                host.shN_swizzled.count > 0;

            Tensor means = allocate_float_tensor(
                host_span(host.means), {N, 3}, options, "SplatData.means");
            Tensor sh0 = allocate_float_tensor(
                host_span(host.sh0),
                {N, static_cast<size_t>(sh0_dim1), static_cast<size_t>(sh0_dim2)},
                options,
                "SplatData.sh0");
            Tensor shN;
            Tensor shN_bounds;
            if (encode_shN_q16) {
                const size_t cap = means.is_valid() ? std::max(means.capacity(), N) : N;
                const size_t cells =
                    lfs::core::sh_value_quant::sh_value_u16_count(cap, layout_rest);
                const size_t bounds_n =
                    lfs::core::sh_value_quant::n_bounds_for_prims(cap) * 2;
                shN = options.splat_tensor_allocator(
                    TensorShape({cells}), cells, DataType::Float16, "SplatData.shN");
                shN.set_name("SplatData.shN");
                shN_bounds = options.splat_tensor_allocator(
                    TensorShape({bounds_n}),
                    bounds_n,
                    DataType::Float32,
                    "SplatData.shN_value_bounds");
                shN_bounds.set_name("SplatData.shN_value_bounds");
            } else {
                shN = allocate_float_tensor(
                    host_span(host.shN_swizzled),
                    {host.shN_swizzled.count},
                    options,
                    "SplatData.shN",
                    host.shN_swizzled.count);
            }
            Tensor scaling = allocate_float_tensor(
                host_span(host.scaling), {N, 3}, options, "SplatData.scaling");
            Tensor rotation = allocate_float_tensor(
                host_span(host.rotation), {N, 4}, options, "SplatData.rotation");
            Tensor opacity = allocate_float_tensor(
                host_span(host.opacity), {N, 1}, options, "SplatData.opacity");
            Tensor opacity_linear;
            if (layout.uses_linear_opacity() && host.opacity_linear.count == N) {
                opacity_linear = Tensor::empty({N, 1}, Device::CUDA, DataType::Float32);
                opacity_linear.set_name("SplatData.opacity_linear");
            }

            CudaUploadBatch uploads(lfs::core::getCurrentCUDAStream());
            uploads.enqueue(means, host_span(host.means), "SplatData.means");
            uploads.enqueue(sh0, host_span(host.sh0), "SplatData.sh0");
            if (!encode_shN_q16) {
                uploads.enqueue(shN, host_span(host.shN_swizzled), "SplatData.shN");
            }
            uploads.enqueue(scaling, host_span(host.scaling), "SplatData.scaling");
            uploads.enqueue(rotation, host_span(host.rotation), "SplatData.rotation");
            uploads.enqueue(opacity, host_span(host.opacity), "SplatData.opacity");
            if (opacity_linear.is_valid()) {
                uploads.enqueue(opacity_linear, host_span(host.opacity_linear), "SplatData.opacity_linear");
            }
            uploads.wait();
            if (encode_shN_q16) {
                encode_host_shN_to_q16(
                    host.shN_swizzled, shN, shN_bounds, N, layout_rest);
            }
            const auto upload_complete_at = std::chrono::steady_clock::now();

            // Calculate SH degree
            int sh_degree = static_cast<int>(std::sqrt(shN_dim1 + ply_constants::SH_DEGREE_OFFSET)) - ply_constants::SH_DEGREE_OFFSET;

            // Create SplatData
            SplatData splat_data(
                sh_degree,
                std::move(means),
                std::move(sh0),
                std::move(shN),
                std::move(scaling),
                std::move(rotation),
                std::move(opacity),
                ply_constants::SCENE_SCALE_FACTOR,
                SplatData::ShNLayout::Swizzled);
            if (encode_shN_q16) {
                splat_data.set_active_sh_degree(sh_degree, std::move(shN_bounds));
            }
            if (opacity_linear.is_valid()) {
                splat_data.set_opacity_linear(std::move(opacity_linear));
            }
            splat_data.set_antialiased(layout.antialiased);

            splat_data.set_tensor_allocator(options.splat_tensor_allocator);

            // One-shot pool trim after the model is fully in SplatData / exportable
            // storage. q16 encode and H2D staging otherwise leave reserved_not_used
            // in the CUDA async pool (E2E: ~1.75 GiB after a 2.4 GB PLY).
            Tensor::trim_memory_pool();

            const auto end_time = std::chrono::steady_clock::now();
            const auto duration =
                std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

            LOG_DEBUG(
                "PLY phases: map+header {:.1f} ms, decode {:.1f} ms, allocate+upload {:.1f} ms",
                std::chrono::duration<double, std::milli>(header_ready_at - start_time).count(),
                std::chrono::duration<double, std::milli>(decode_complete_at - header_ready_at).count(),
                std::chrono::duration<double, std::milli>(upload_complete_at - decode_complete_at).count());

            LOG_INFO("PLY loaded: {} MB, {} Gaussians with SH degree {} in {}ms ({} discarded)",
                     file_size / (1024 * 1024), splat_data.size(), sh_degree, duration.count(),
                     validation.invalid_count);

            if (playback) {
                *playback = {};
                if (layout.temporal_time_range) {
                    playback->first_seconds = layout.temporal_time_range->first_seconds;
                    playback->last_seconds = layout.temporal_time_range->last_seconds;
                    playback->rows = std::move(motion);
                }
            }
            return LoadOutcome<SplatData>{std::move(splat_data), std::move(warnings)};

        } catch (const LoadCancelledError& e) {
            return lfs::make_error(lfs::ErrorInit{
                                       .code = lfs::ErrorCode::Cancelled,
                                       .domain = lfs::ErrorDomain::IO,
                                       .severity = lfs::Severity::Warning,
                                       .detail = e.what(),
                                       .detection = LFS_SOURCE_SITE_CURRENT(),
                                   })
                .with_context("load PLY", LFS_SOURCE_SITE_CURRENT(),
                              lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(filepath)));
        } catch (const lfs::Exception& e) {
            return lfs::Error(e.error())
                .with_context("load PLY", LFS_SOURCE_SITE_CURRENT(),
                              lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(filepath)));
        } catch (const std::exception& e) {
            return lfs::make_error(lfs::ErrorInit{
                                       .code = lfs::ErrorCode::Internal,
                                       .domain = lfs::ErrorDomain::IO,
                                       .detail = e.what(),
                                       .detection = LFS_SOURCE_SITE_CURRENT(),
                                   })
                .with_context("load PLY", LFS_SOURCE_SITE_CURRENT(),
                              lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(filepath)));
        }
    }

    // ============================================================================
    // PLY Save Implementation
    // ============================================================================

    namespace {

        std::mutex g_save_mutex;
        std::vector<std::future<void>> g_save_futures;
        using TensorWithNames = std::pair<Tensor, std::vector<std::string>>;

        struct NonFiniteFloatValue {
            size_t index = 0;
            float value = 0.0f;
        };

        struct FloatValidationTarget {
            const Tensor* values = nullptr;
            std::string_view label;
        };

        [[nodiscard]] std::optional<NonFiniteFloatValue> find_non_finite_float_value(
            const Tensor& values) {
            LFS_ASSERT_MSG(values.is_valid(),
                           std::format("PLY finite-value scan requires a valid tensor "
                                       "(tensor_state={}, valid={})",
                                       values.str(), values.is_valid()));
            LFS_ASSERT_MSG(values.dtype() == DataType::Float32,
                           std::format("PLY finite-value scan requires Float32 "
                                       "(dtype={}({}), shape={})",
                                       dtype_name(values.dtype()), static_cast<int>(values.dtype()),
                                       values.shape().str()));
            const Tensor cpu = pageable_host_copy(values);
            const float* const data = cpu.ptr<float>();
            for (size_t i = 0; i < cpu.numel(); ++i) {
                if (!std::isfinite(data[i])) {
                    return NonFiniteFloatValue{.index = i, .value = data[i]};
                }
            }
            return std::nullopt;
        }

        [[nodiscard]] std::optional<NonFiniteFloatValue> find_non_finite_float_value_parallel(
            const Tensor& values) {
            LFS_ASSERT_MSG(values.is_valid(),
                           std::format("PLY finite-value scan requires a valid tensor "
                                       "(tensor_state={}, valid={})",
                                       values.str(), values.is_valid()));
            LFS_ASSERT_MSG(values.dtype() == DataType::Float32,
                           std::format("PLY finite-value scan requires Float32 "
                                       "(dtype={}({}), shape={})",
                                       dtype_name(values.dtype()), static_cast<int>(values.dtype()),
                                       values.shape().str()));
            LFS_ASSERT_MSG(values.device() == Device::CPU && values.is_contiguous(),
                           std::format("PLY parallel finite-value scan requires a contiguous "
                                       "CPU tensor (device={}, contiguous={}, shape={})",
                                       device_name(values.device()), values.is_contiguous(),
                                       values.shape().str()));
            const float* const data = values.ptr<float>();
            const size_t value_count = values.numel();
            const size_t block_count =
                (value_count + ply_constants::FINITE_SCAN_BLOCK_SIZE - 1) /
                ply_constants::FINITE_SCAN_BLOCK_SIZE;
            std::vector<size_t> first_non_finite(block_count, value_count);

            tbb::parallel_for(
                tbb::blocked_range<size_t>(0, block_count, 1),
                [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t block = range.begin(); block < range.end(); ++block) {
                        const size_t begin = block * ply_constants::FINITE_SCAN_BLOCK_SIZE;
                        const size_t end = std::min(
                            value_count, begin + ply_constants::FINITE_SCAN_BLOCK_SIZE);
                        for (size_t i = begin; i < end; ++i) {
                            if (!std::isfinite(data[i])) {
                                first_non_finite[block] = i;
                                break;
                            }
                        }
                    }
                });

            const auto first = std::ranges::min_element(first_non_finite);
            if (first != first_non_finite.end() && *first != value_count) {
                return NonFiniteFloatValue{.index = *first, .value = data[*first]};
            }
            return std::nullopt;
        }

        Result<void> validate_float_export_tensor(Tensor& values,
                                                  const std::string_view label,
                                                  const size_t expected_rows,
                                                  const std::span<const int> allowed_ranks,
                                                  const std::optional<size_t> expected_columns,
                                                  const bool allow_empty_payload,
                                                  const std::filesystem::path& output_path) {
            if (!values.is_valid()) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  std::format("{} must be a valid Float32 tensor (valid=false)", label),
                                  output_path);
            }
            if (values.dtype() != DataType::Float32) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  std::format("{} must be Float32 (dtype={}({}), shape={})",
                                              label, dtype_name(values.dtype()),
                                              static_cast<int>(values.dtype()), values.shape().str()),
                                  output_path);
            }
            if (std::ranges::find(allowed_ranks, values.ndim()) == allowed_ranks.end()) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  std::format("{} has unsupported rank {}", label, values.ndim()),
                                  output_path);
            }
            if (static_cast<size_t>(values.size(0)) != expected_rows) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  std::format("{} row count {} does not match point count {}",
                                              label, values.size(0), expected_rows),
                                  output_path);
            }
            if (expected_columns &&
                (values.ndim() != 2 || static_cast<size_t>(values.size(1)) != *expected_columns)) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  std::format("{} must be shaped [N,{}] (shape={})",
                                              label, *expected_columns, values.shape().str()),
                                  output_path);
            }
            for (size_t dim = 1; dim < values.ndim(); ++dim) {
                if (values.size(dim) == 0 && !allow_empty_payload) {
                    return make_error(ErrorCode::INTERNAL_ERROR,
                                      std::format("{} dimensions must be non-empty "
                                                  "(shape={}, empty_dimension={})",
                                                  label, values.shape().str(), dim),
                                      output_path);
                }
            }
            return {};
        }

        Result<void> validate_float_export_tensors_parallel(
            const std::span<const FloatValidationTarget> targets,
            const size_t rows,
            const std::filesystem::path& output_path) {
            if (targets.empty() || rows == 0)
                return {};

            const size_t missing = std::numeric_limits<size_t>::max();
            struct ScanTarget {
                const Tensor* values = nullptr;
                const float* data = nullptr;
                size_t value_count = 0;
                std::string_view label;
            };
            std::vector<ScanTarget> scan_targets;
            scan_targets.reserve(targets.size());
            for (const auto& target : targets) {
                scan_targets.push_back({target.values,
                                        target.values->ptr<float>(),
                                        target.values->numel(),
                                        target.label});
            }

            struct ScanBlock {
                size_t target_index = 0;
                size_t begin = 0;
                size_t end = 0;
            };
            std::vector<ScanBlock> scan_blocks;
            for (size_t target_index = 0; target_index < scan_targets.size(); ++target_index) {
                const auto& target = scan_targets[target_index];
                for (size_t begin = 0; begin < target.value_count;
                     begin += ply_constants::FINITE_SCAN_BLOCK_SIZE) {
                    scan_blocks.push_back({target_index,
                                           begin,
                                           std::min(target.value_count,
                                                    begin + ply_constants::FINITE_SCAN_BLOCK_SIZE)});
                }
            }
            std::vector<size_t> first_non_finite(scan_blocks.size(), missing);

            // Scan raw contiguous host pointers in approximately one-million-float blocks.
            // Each block records only its first hit; the reduction below preserves the
            // smallest flat index for every tensor without per-element Tensor accessors.
            tbb::parallel_for(
                tbb::blocked_range<size_t>(0, scan_blocks.size(), 1),
                [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t block_index = range.begin(); block_index != range.end(); ++block_index) {
                        const auto& block = scan_blocks[block_index];
                        const auto& target = scan_targets[block.target_index];
                        for (size_t i = block.begin; i < block.end; ++i) {
                            if (!std::isfinite(target.data[i])) {
                                first_non_finite[block_index] = i;
                                break;
                            }
                        }
                    }
                });

            size_t block_offset = 0;
            for (const auto& target : scan_targets) {
                const size_t target_blocks =
                    (target.value_count + ply_constants::FINITE_SCAN_BLOCK_SIZE - 1) /
                    ply_constants::FINITE_SCAN_BLOCK_SIZE;
                const auto begin = first_non_finite.begin() +
                                   static_cast<std::ptrdiff_t>(block_offset);
                const auto end = begin + static_cast<std::ptrdiff_t>(target_blocks);
                const auto first = std::ranges::min_element(begin, end);
                if (first != end && *first != missing) {
                    return make_error(
                        ErrorCode::INTERNAL_ERROR,
                        std::format("{} contains a non-finite value "
                                    "(flat_index={}, value={}, shape={})",
                                    target.label, *first, target.data[*first],
                                    target.values->shape().str()),
                        output_path);
                }
                block_offset += target_blocks;
            }

            return {};
        }

        Result<void> validate_rotation_norms(const Tensor& rotation,
                                             const std::filesystem::path& output_path) {
            constexpr size_t kRowsPerBlock = 1u << 14;
            const size_t rows = static_cast<size_t>(rotation.size(0));
            const size_t block_count = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
            const size_t missing = std::numeric_limits<size_t>::max();
            std::vector<size_t> first_bad(block_count, missing);
            const float* const data = rotation.ptr<float>();

            tbb::parallel_for(
                tbb::blocked_range<size_t>(0, block_count, 1),
                [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t block = range.begin(); block != range.end(); ++block) {
                        const size_t begin = block * kRowsPerBlock;
                        const size_t end = std::min(rows, begin + kRowsPerBlock);
                        for (size_t row = begin; row < end; ++row) {
                            const float* const q = data + row * 4;
                            const float norm_squared = q[0] * q[0] + q[1] * q[1] +
                                                       q[2] * q[2] + q[3] * q[3];
                            if ((!std::isfinite(norm_squared) ||
                                 norm_squared <= ply_constants::MIN_ROTATION_NORM_SQUARED) &&
                                first_bad[block] == missing)
                                first_bad[block] = row;
                        }
                    }
                });

            const auto first = std::ranges::min_element(first_bad);
            if (first != first_bad.end() && *first != missing) {
                return make_error(
                    ErrorCode::INTERNAL_ERROR,
                    std::format("PointCloud.rotation row {} has a zero-length quaternion", *first),
                    output_path);
            }
            return {};
        }

        [[nodiscard]] std::optional<NonFiniteFloatValue> find_invalid_float_color_parallel(
            const Tensor& values) {
            const float* const data = values.ptr<float>();
            const size_t count = values.numel();
            const size_t block_count =
                (count + ply_constants::FINITE_SCAN_BLOCK_SIZE - 1) /
                ply_constants::FINITE_SCAN_BLOCK_SIZE;
            std::vector<size_t> first(block_count, count);
            tbb::parallel_for(
                tbb::blocked_range<size_t>(0, block_count, 1),
                [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t block = range.begin(); block != range.end(); ++block) {
                        const size_t begin = block * ply_constants::FINITE_SCAN_BLOCK_SIZE;
                        const size_t end = std::min(count, begin + ply_constants::FINITE_SCAN_BLOCK_SIZE);
                        for (size_t i = begin; i != end; ++i) {
                            if (!std::isfinite(data[i]) || data[i] < 0.0f || data[i] > 1.0f) {
                                first[block] = i;
                                break;
                            }
                        }
                    }
                });
            const auto first_invalid = std::ranges::min_element(first);
            if (first_invalid != first.end() && *first_invalid != count)
                return NonFiniteFloatValue{*first_invalid, data[*first_invalid]};
            return std::nullopt;
        }

        void repair_export_opacity(Tensor& opacity) {
            if (!opacity.is_valid() || opacity.numel() == 0)
                return;
            const float* const data = opacity.ptr<float>();
            if (std::none_of(data, data + opacity.numel(), [](const float v) { return std::isinf(v); }))
                return;

            // CPU export tensors may alias the live model. Repair a private
            // pageable host copy so repair adds no VRAM, using the same
            // finite endpoints as PLY import.
            Tensor repaired = Tensor::empty_pageable_host(opacity.shape(), DataType::Float32);
            float* const output = repaired.ptr<float>();
            tbb::parallel_for(tbb::blocked_range<size_t>(0, opacity.numel(), ply_constants::FINITE_SCAN_BLOCK_SIZE),
                              [&](const tbb::blocked_range<size_t>& range) {
                                  for (size_t i = range.begin(); i != range.end(); ++i)
                                      output[i] = repair_infinite_opacity_logit(data[i], nullptr);
                              });
            opacity = std::move(repaired);
        }

        Result<void> validate_point_cloud_for_ply_write(PointCloud& pc,
                                                        const std::filesystem::path& output_path) {
            if (!pc.means.is_valid()) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  "PointCloud.means must be a valid non-empty [N,3] tensor "
                                  "(valid=false)",
                                  output_path);
            }
            if (pc.means.ndim() != 2 || pc.means.size(1) != 3 || pc.means.size(0) <= 0) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  std::format("PointCloud.means must be non-empty [N,3] "
                                              "(shape={}, dtype={}, device={})",
                                              pc.means.shape().str(), dtype_name(pc.means.dtype()),
                                              device_name(pc.means.device())),
                                  output_path);
            }

            const size_t rows = static_cast<size_t>(pc.means.size(0));
            constexpr std::array rank1_or_2{1, 2};
            constexpr std::array rank2{2};
            constexpr std::array rank2_or_3{2, 3};
            if (auto result = validate_float_export_tensor(
                    pc.means, "PointCloud.means", rows, rank2, 3, false, output_path);
                !result) {
                return result;
            }

            const auto validate_optional = [&](Tensor& values,
                                               const std::string_view label,
                                               const std::span<const int> ranks,
                                               const std::optional<size_t> columns,
                                               const bool allow_empty_payload = false) -> Result<void> {
                if (!values.is_valid()) {
                    return {};
                }
                return validate_float_export_tensor(
                    values, label, rows, ranks, columns, allow_empty_payload, output_path);
            };

            if (auto result = validate_optional(pc.normals, "PointCloud.normals", rank2, 3); !result)
                return result;
            if (auto result = validate_optional(pc.reflectivity, "PointCloud.reflectivity", rank1_or_2, std::nullopt);
                !result)
                return result;
            if (pc.reflectivity.is_valid() && pc.reflectivity.ndim() == 2 && pc.reflectivity.size(1) != 1) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  std::format("PointCloud.reflectivity must be shaped [N] or [N,1] (shape={})",
                                              pc.reflectivity.shape().str()),
                                  output_path);
            }
            if (auto result = validate_optional(pc.sh0, "PointCloud.sh0", rank2_or_3, std::nullopt); !result)
                return result;
            if (auto result = validate_optional(
                    pc.shN, "PointCloud.shN", rank2_or_3, std::nullopt, true);
                !result)
                return result;
            if (auto result = validate_optional(pc.opacity, "PointCloud.opacity", rank2, 1); !result)
                return result;
            if (auto result = validate_optional(pc.scaling, "PointCloud.scaling", rank2, 3); !result)
                return result;
            if (auto result = validate_optional(pc.rotation, "PointCloud.rotation", rank2, 4); !result)
                return result;

            if (pc.colors.is_valid() &&
                (pc.colors.ndim() != 2 || static_cast<size_t>(pc.colors.size(0)) != rows ||
                 pc.colors.size(1) != 3 ||
                 (pc.colors.dtype() != DataType::UInt8 && pc.colors.dtype() != DataType::Float32))) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  std::format("PointCloud.colors must be [N,3] UInt8 or Float32 "
                                              "(shape={}, dtype={}({}), expected_rows={})",
                                              pc.colors.shape().str(), dtype_name(pc.colors.dtype()),
                                              static_cast<int>(pc.colors.dtype()), rows),
                                  output_path);
            }

            {
                LOG_TIMER_DEBUG("PLY validate: downloads");
                const auto download = [](Tensor& values) {
                    if (values.is_valid())
                        values = pageable_host_copy(values);
                };
                download(pc.means);
                download(pc.normals);
                download(pc.reflectivity);
                download(pc.sh0);
                download(pc.shN);
                download(pc.opacity);
                download(pc.scaling);
                download(pc.rotation);
                download(pc.colors);
            }

            repair_export_opacity(pc.opacity);

            std::vector<FloatValidationTarget> finite_targets;
            finite_targets.reserve(8);
            const auto add_finite_target = [&](const Tensor& values, const std::string_view label) {
                // An empty SH-rest tensor is the normal SH-degree-0 representation. It has
                // no payload to scan and, importantly, must not be handed to ptr()/numel()
                // as though it were an export column block.
                if (values.is_valid() && values.numel() > 0)
                    finite_targets.push_back({&values, label});
            };
            add_finite_target(pc.means, "PointCloud.means");
            add_finite_target(pc.normals, "PointCloud.normals");
            add_finite_target(pc.reflectivity, "PointCloud.reflectivity");
            add_finite_target(pc.sh0, "PointCloud.sh0");
            add_finite_target(pc.shN, "PointCloud.shN");
            add_finite_target(pc.opacity, "PointCloud.opacity");
            add_finite_target(pc.scaling, "PointCloud.scaling");
            add_finite_target(pc.rotation, "PointCloud.rotation");
            {
                LOG_TIMER_DEBUG("PLY validate: finite scan");
                size_t total_floats = 0;
                for (const auto& target : finite_targets)
                    total_floats += target.values->numel();
                LOG_DEBUG("PLY validate: finite scan total floats={}", total_floats);
                if (auto result = validate_float_export_tensors_parallel(
                        finite_targets, rows, output_path);
                    !result) {
                    return result;
                }
            }

            {
                LOG_TIMER_DEBUG("PLY validate: rotation norms");
                if (pc.rotation.is_valid()) {
                    if (auto result = validate_rotation_norms(pc.rotation, output_path); !result)
                        return result;
                }
            }

            {
                LOG_TIMER_DEBUG("PLY validate: colors");
                if (pc.colors.is_valid() && pc.colors.dtype() == DataType::Float32) {
                    if (const auto invalid = find_invalid_float_color_parallel(pc.colors)) {
                        return make_error(
                            ErrorCode::INTERNAL_ERROR,
                            std::format("PointCloud Float32 colors must be finite and in [0,1] "
                                        "(flat_index={}, value={}, shape={})",
                                        invalid->index, invalid->value, pc.colors.shape().str()),
                            output_path);
                    }
                }
            }

            return {};
        }

        void cleanup_finished_saves() {
            std::lock_guard lock(g_save_mutex);
            g_save_futures.erase(
                std::remove_if(g_save_futures.begin(), g_save_futures.end(),
                               [](const std::future<void>& f) {
                                   return !f.valid() || f.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
                               }),
                g_save_futures.end());
        }

        std::vector<std::string> make_indexed_names(const std::string& prefix, const size_t count) {
            std::vector<std::string> names;
            names.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                names.emplace_back(prefix + std::to_string(i));
            }
            return names;
        }

        Result<void> validate_extra_attribute_tensor(const Tensor& values,
                                                     const std::filesystem::path& output_path) {
            if (!values.is_valid()) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  "Extra PLY attribute tensor must be valid (valid=false)",
                                  output_path);
            }
            if (values.numel() == 0) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  std::format("Extra PLY attribute tensor must not be empty "
                                              "(shape={}, dtype={})",
                                              values.shape().str(), dtype_name(values.dtype())),
                                  output_path);
            }

            if (values.ndim() != 1 && values.ndim() != 2) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  "Extra PLY attribute tensors must be shaped [N] or [N,C]",
                                  output_path);
            }
            if (values.dtype() == DataType::Bool) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  "Extra PLY attribute tensors must have a numeric dtype",
                                  output_path);
            }

            return {};
        }

        Result<void> validate_vertex_property_schema(const std::span<const TensorWithNames> float_blocks,
                                                     const size_t extra_block_offset,
                                                     const bool has_colors,
                                                     const std::filesystem::path& output_path) {
            std::unordered_set<std::string> seen;

            auto register_name = [&](const std::string_view name, const bool is_extra_attribute) -> Result<void> {
                if (!is_valid_ply_property_name_token(name)) {
                    return make_error(
                        ErrorCode::INTERNAL_ERROR,
                        std::format(
                            "PLY property name '{}' is invalid; names must be non-empty tokens without whitespace or control characters",
                            name),
                        output_path);
                }

                if (is_extra_attribute && is_reserved_ply_vertex_property_name(name)) {
                    return make_error(
                        ErrorCode::INTERNAL_ERROR,
                        std::format(
                            "Extra PLY attribute name '{}' is reserved by the exporter; choose a different name",
                            name),
                        output_path);
                }

                if (!seen.emplace(name).second) {
                    return make_error(
                        ErrorCode::INTERNAL_ERROR,
                        std::format("Duplicate PLY property name '{}' in vertex schema", name),
                        output_path);
                }

                return {};
            };

            if (has_colors) {
                for (const auto color_name : {std::string_view{"red"}, std::string_view{"green"}, std::string_view{"blue"}}) {
                    if (auto result = register_name(color_name, false); !result) {
                        return result;
                    }
                }
            }

            for (size_t block_index = 0; block_index < float_blocks.size(); ++block_index) {
                const bool is_extra_attribute = block_index >= extra_block_offset;
                const auto& names = float_blocks[block_index].second;
                for (const auto& name : names) {
                    if (auto result = register_name(name, is_extra_attribute); !result) {
                        return result;
                    }
                }
            }

            return {};
        }

        Result<TensorWithNames> prepare_extra_attribute_block(const PlyAttributeBlock& block,
                                                              const size_t expected_rows,
                                                              const std::filesystem::path& output_path) {
            if (auto result = validate_extra_attribute_tensor(block.values, output_path); !result) {
                return std::unexpected(result.error());
            }

            if (static_cast<size_t>(block.values.size(0)) != expected_rows) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  std::format("Extra PLY attribute row count {} does not match point count {}",
                                              block.values.size(0), expected_rows),
                                  output_path);
            }

            Tensor prepared = block.values;
            size_t cols = 1;
            if (prepared.ndim() == 1) {
                prepared = prepared.unsqueeze(1);
            } else {
                cols = static_cast<size_t>(prepared.size(1));
            }

            if (cols == 0 || block.names.size() != cols) {
                return make_error(ErrorCode::INTERNAL_ERROR,
                                  std::format("Extra PLY attribute names count {} does not match tensor columns {}",
                                              block.names.size(), cols),
                                  output_path);
            }

            prepared = pageable_host_copy(prepared.to(DataType::Float32));
            {
                LOG_TIMER_DEBUG("PLY validate: finite scan");
                LOG_DEBUG("PLY validate: finite scan total floats={}", prepared.numel());
                if (const auto invalid = find_non_finite_float_value_parallel(prepared)) {
                    return make_error(
                        ErrorCode::INTERNAL_ERROR,
                        std::format("Extra PLY attribute tensor contains a non-finite value "
                                    "(flat_index={}, value={}, shape={})",
                                    invalid->index, invalid->value, prepared.shape().str()),
                        output_path);
                }
            }
            return TensorWithNames{std::move(prepared), block.names};
        }

        Result<std::vector<PlyAttributeBlock>> filter_extra_attributes_for_splat_export(
            const SplatData& splat_data,
            const std::vector<PlyAttributeBlock>& extra_attributes,
            const std::filesystem::path& output_path) {
            if (extra_attributes.empty() || !splat_data.has_deleted_mask()) {
                return extra_attributes;
            }

            const auto keep_mask = splat_data.deleted().logical_not();
            const auto raw_count = static_cast<size_t>(splat_data.size());
            const auto visible_count = static_cast<size_t>(splat_data.visible_count());

            std::vector<PlyAttributeBlock> filtered;
            filtered.reserve(extra_attributes.size());

            for (const auto& block : extra_attributes) {
                if (auto result = validate_extra_attribute_tensor(block.values, output_path); !result) {
                    return std::unexpected(result.error());
                }

                const auto rows = static_cast<size_t>(block.values.size(0));
                if (rows == visible_count) {
                    filtered.push_back(block);
                    continue;
                }

                if (rows != raw_count) {
                    return make_error(ErrorCode::INTERNAL_ERROR,
                                      std::format("Extra PLY attribute row count {} must match either raw point count {} or visible point count {}",
                                                  rows, raw_count, visible_count),
                                      output_path);
                }

                auto mask = keep_mask.device() == block.values.device() ? keep_mask : keep_mask.to(block.values.device());

                PlyAttributeBlock filtered_block;
                filtered_block.values = block.values.index_select(0, mask);
                filtered_block.names = block.names;
                filtered.push_back(std::move(filtered_block));
            }

            return filtered;
        }

        class ProgressReportingStreamBuf final : public std::streambuf {
        public:
            ProgressReportingStreamBuf(std::streambuf& target,
                                       ExportProgressCallback progress_callback,
                                       const size_t total_bytes)
                : target_(&target),
                  progress_callback_(std::move(progress_callback)),
                  total_bytes_(std::max<size_t>(total_bytes, 1)),
                  next_report_bytes_(kReportIntervalBytes) {}

            [[nodiscard]] bool cancelled() const { return cancelled_; }

            bool report_final() {
                bytes_written_ = std::max(bytes_written_, total_bytes_);
                return report(true);
            }

        protected:
            std::streamsize xsputn(const char* s, std::streamsize count) override {
                if (cancelled_ || !target_)
                    return 0;

                const auto written = target_->sputn(s, count);
                if (written > 0) {
                    bytes_written_ += static_cast<size_t>(written);
                    if (!report(false))
                        return 0;
                }
                return written;
            }

            int_type overflow(int_type ch) override {
                if (traits_type::eq_int_type(ch, traits_type::eof()))
                    return traits_type::not_eof(ch);
                if (cancelled_ || !target_)
                    return traits_type::eof();

                const auto result = target_->sputc(traits_type::to_char_type(ch));
                if (!traits_type::eq_int_type(result, traits_type::eof())) {
                    ++bytes_written_;
                    if (!report(false))
                        return traits_type::eof();
                }
                return result;
            }

            int sync() override {
                return target_ ? target_->pubsync() : -1;
            }

        private:
            static constexpr size_t kReportIntervalBytes = 16 * 1024 * 1024;

            bool report(const bool force) {
                if (!progress_callback_)
                    return true;
                if (!force && bytes_written_ < next_report_bytes_)
                    return true;

                next_report_bytes_ = bytes_written_ + kReportIntervalBytes;
                const auto ratio = static_cast<float>(
                    std::min<double>(1.0, static_cast<double>(bytes_written_) / static_cast<double>(total_bytes_)));
                if (!progress_callback_(ratio, "Writing PLY")) {
                    cancelled_ = true;
                    return false;
                }
                return true;
            }

            std::streambuf* target_ = nullptr;
            ExportProgressCallback progress_callback_;
            size_t total_bytes_ = 1;
            size_t bytes_written_ = 0;
            size_t next_report_bytes_ = 0;
            bool cancelled_ = false;
        };

        std::filesystem::path make_temp_output_path(const std::filesystem::path& output_path) {
            static std::atomic<uint64_t> counter{0};
            const auto now = std::chrono::steady_clock::now().time_since_epoch();
            const auto ticks = std::chrono::duration_cast<std::chrono::microseconds>(now).count();

            for (int attempt = 0; attempt < 128; ++attempt) {
                const auto candidate = make_atomic_temp_output_path_for_suffix(
                    output_path, std::format(".{}.{}.tmp", ticks, counter.fetch_add(1, std::memory_order_relaxed)));

                std::error_code ec;
                if (!lfs::core::native_fs::exists(candidate, ec))
                    return candidate;
            }

            return make_atomic_temp_output_path_for_suffix(
                output_path, std::format(".{}.tmp", counter.fetch_add(1, std::memory_order_relaxed)));
        }

        struct ScopedTempOutputFile {
            std::filesystem::path path;
            bool remove_on_destroy = true;

            ~ScopedTempOutputFile() {
                if (!remove_on_destroy || path.empty())
                    return;

                std::error_code ec;
                lfs::core::native_fs::remove(path, ec);
            }

            void dismiss() {
                remove_on_destroy = false;
            }
        };

        Result<void> replace_output_file(const std::filesystem::path& temp_path,
                                         const std::filesystem::path& output_path) {
#ifdef _WIN32
            if (!MoveFileExW(lfs::core::native_fs::native_path(temp_path).c_str(),
                             lfs::core::native_fs::native_path(output_path).c_str(),
                             MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                return make_error(ErrorCode::WRITE_FAILURE,
                                  std::format("Cannot replace output file: Windows error {}", GetLastError()),
                                  output_path);
            }
#else
            std::error_code ec;
            lfs::core::native_fs::rename(temp_path, output_path, ec);
            if (ec) {
                return make_error(ErrorCode::WRITE_FAILURE,
                                  std::format("Cannot replace output file: {}", ec.message()),
                                  output_path);
            }
#endif
            return {};
        }

#ifndef NDEBUG
        Result<void> validate_written_ply_file(const std::filesystem::path& path,
                                               const bool binary,
                                               const size_t expected_vertices,
                                               const size_t expected_properties,
                                               const size_t expected_binary_stride) {
            try {
                if (binary) {
                    MMappedFile mapped_file;
                    LFS_ASSERT_MSG(mapped_file.map(path),
                                   std::format("PLY writer verification must reopen the temporary "
                                               "binary output (mapped={}, path='{}')",
                                               mapped_file.data != nullptr,
                                               lfs::core::path_to_utf8(path)));
                    const auto parsed = parse_header(
                        static_cast<const char*>(mapped_file.data), mapped_file.size);
                    LFS_ASSERT_MSG(parsed.has_value(),
                                   std::format("PLY writer verification must parse the temporary "
                                               "binary header (parsed={}, file_bytes={}, path='{}')",
                                               parsed.has_value(), mapped_file.size,
                                               lfs::core::path_to_utf8(path)));
                    const auto& [body_offset, layout] = *parsed;
                    LFS_ASSERT_MSG(layout.vertex_count == expected_vertices,
                                   std::format("PLY writer round-trip must preserve the vertex count "
                                               "(observed_count={}, expected_count={}, path='{}')",
                                               layout.vertex_count, expected_vertices,
                                               lfs::core::path_to_utf8(path)));
                    LFS_ASSERT_MSG(layout.vertex_stride == expected_binary_stride,
                                   std::format("PLY writer round-trip must preserve the vertex stride "
                                               "(observed_bytes={}, expected_bytes={}, path='{}')",
                                               layout.vertex_stride, expected_binary_stride,
                                               lfs::core::path_to_utf8(path)));
                    LFS_ASSERT_MSG(layout.vertex_property_count == expected_properties,
                                   std::format("PLY writer round-trip must preserve the property count "
                                               "(observed_count={}, expected_count={}, path='{}')",
                                               layout.vertex_property_count, expected_properties,
                                               lfs::core::path_to_utf8(path)));
                    size_t body_size = 0;
                    LFS_ASSERT_MSG(checked_mul_size(expected_vertices, expected_binary_stride, body_size),
                                   std::format("PLY writer verification body size must fit in size_t "
                                               "(vertex_count={}, vertex_stride={}, size_t_max={}, path='{}')",
                                               expected_vertices, expected_binary_stride,
                                               std::numeric_limits<size_t>::max(),
                                               lfs::core::path_to_utf8(path)));
                    LFS_ASSERT_MSG(body_offset <= mapped_file.size &&
                                       body_size == mapped_file.size - body_offset,
                                   std::format("PLY writer body size must match its header "
                                               "(body_offset={}, file_bytes={}, observed_body_bytes={}, "
                                               "expected_body_bytes={}, path='{}')",
                                               body_offset, mapped_file.size,
                                               body_offset <= mapped_file.size
                                                   ? mapped_file.size - body_offset
                                                   : 0,
                                               body_size, lfs::core::path_to_utf8(path)));
                    return {};
                }

                std::ifstream stream(lfs::core::native_fs::native_path(path));
                LFS_ASSERT_MSG(stream.is_open(),
                               std::format("PLY writer verification must reopen the temporary ASCII "
                                           "output (is_open={}, path='{}')",
                                           stream.is_open(), lfs::core::path_to_utf8(path)));
                bool saw_magic = false;
                bool saw_format = false;
                bool saw_vertex = false;
                bool parsing_vertex = false;
                bool saw_end_header = false;
                size_t property_count = 0;
                size_t line_number = 0;
                std::string line;
                while (std::getline(stream, line)) {
                    ++line_number;
                    if (!line.empty() && line.back() == '\r')
                        line.pop_back();
                    if (!saw_magic) {
                        LFS_ASSERT_MSG(line == "ply",
                                       std::format("ASCII PLY output must begin with the 'ply' magic "
                                                   "(observed='{}', expected='ply', line_number={}, path='{}')",
                                                   line, line_number,
                                                   lfs::core::path_to_utf8(path)));
                        saw_magic = true;
                        continue;
                    }
                    if (line == "format ascii 1.0") {
                        LFS_ASSERT_MSG(!saw_format,
                                       std::format("ASCII PLY output must contain one format line "
                                                   "(duplicate_line={}, format_seen={}, path='{}')",
                                                   line_number, saw_format,
                                                   lfs::core::path_to_utf8(path)));
                        saw_format = true;
                    } else if (line.starts_with("element vertex ")) {
                        LFS_ASSERT_MSG(!saw_vertex,
                                       std::format("ASCII PLY output must contain one vertex element "
                                                   "(duplicate_line={}, vertex_seen={}, line='{}', path='{}')",
                                                   line_number, saw_vertex, line,
                                                   lfs::core::path_to_utf8(path)));
                        size_t count = 0;
                        LFS_ASSERT_MSG(parse_size_token(line.substr(15), count) &&
                                           count == expected_vertices,
                                       std::format("ASCII PLY writer round-trip must preserve the "
                                                   "vertex count (observed_count={}, expected_count={}, "
                                                   "line_number={}, line='{}', path='{}')",
                                                   count, expected_vertices, line_number, line,
                                                   lfs::core::path_to_utf8(path)));
                        saw_vertex = true;
                        parsing_vertex = true;
                    } else if (line.starts_with("element ")) {
                        parsing_vertex = false;
                    } else if (parsing_vertex && line.starts_with("property ")) {
                        ++property_count;
                    } else if (line == "end_header") {
                        saw_end_header = true;
                        break;
                    }
                }
                LFS_ASSERT_MSG(saw_magic && saw_format && saw_vertex && saw_end_header,
                               std::format("ASCII PLY output header must contain magic, format, vertex, "
                                           "and end_header records (saw_magic={}, saw_format={}, "
                                           "saw_vertex={}, saw_end_header={}, lines_read={}, path='{}')",
                                           saw_magic, saw_format, saw_vertex, saw_end_header,
                                           line_number, lfs::core::path_to_utf8(path)));
                LFS_ASSERT_MSG(property_count == expected_properties,
                               std::format("ASCII PLY writer round-trip must preserve the property count "
                                           "(observed_count={}, expected_count={}, path='{}')",
                                           property_count, expected_properties,
                                           lfs::core::path_to_utf8(path)));

                size_t rows = 0;
                while (std::getline(stream, line)) {
                    ++line_number;
                    if (trim_ascii_whitespace(line).empty())
                        continue;
                    size_t tokens = 0;
                    bool inside_token = false;
                    for (const char ch : line) {
                        if (std::isspace(static_cast<unsigned char>(ch))) {
                            inside_token = false;
                        } else if (!inside_token) {
                            inside_token = true;
                            ++tokens;
                        }
                    }
                    LFS_ASSERT_MSG(tokens == expected_properties,
                                   std::format("ASCII PLY writer rows must contain one token per property "
                                               "(row_index={}, line_number={}, observed_tokens={}, "
                                               "expected_tokens={}, line='{}', path='{}')",
                                               rows, line_number, tokens, expected_properties,
                                               line, lfs::core::path_to_utf8(path)));
                    ++rows;
                }
                LFS_ASSERT_MSG(rows == expected_vertices,
                               std::format("ASCII PLY writer row count must match its header "
                                           "(observed_rows={}, expected_rows={}, path='{}')",
                                           rows, expected_vertices,
                                           lfs::core::path_to_utf8(path)));
                return {};
            } catch (const std::exception& e) {
                return make_error(ErrorCode::WRITE_FAILURE,
                                  std::format("PLY writer round-trip verification failed: {}", e.what()),
                                  path);
            }
        }
#endif

        Result<void> write_ply_binary(const PointCloud& pc, const std::filesystem::path& output_path,
                                      bool binary = true,
                                      std::span<const PlyAttributeBlock> extra_attributes = {},
                                      ExportProgressCallback progress_callback = nullptr,
                                      const std::optional<core::ProvenanceStamp>& provenance = {},
                                      const std::optional<core::TemporalSplatTimeRange>& temporal_time_range = {},
                                      const bool antialiased = false) {
            // Write using tinyply
            tinyply::PlyFile ply;
            const size_t N = pc.means.size(0);

            std::vector<TensorWithNames> float_blocks;
            std::vector<unsigned char> zero_blocks;
            size_t extra_block_offset = 0;
            Tensor colors_u8;
            {
                LOG_TIMER_DEBUG("PLY export: block prep");
                float_blocks.reserve(8 + extra_attributes.size());
                zero_blocks.reserve(8 + extra_attributes.size());
                size_t attr_off = 0;

                auto append_builtin_block = [&](Tensor tensor,
                                                std::vector<std::string> fallback_names,
                                                const bool zero = false) {
                    const size_t cols = zero ? fallback_names.size()
                                             : static_cast<size_t>(tensor.size(1));
                    std::vector<std::string> attrs = std::move(fallback_names);
                    if (pc.attribute_names.size() >= attr_off + cols) {
                        attrs.assign(pc.attribute_names.begin() + static_cast<std::ptrdiff_t>(attr_off),
                                     pc.attribute_names.begin() + static_cast<std::ptrdiff_t>(attr_off + cols));
                    }
                    float_blocks.emplace_back(std::move(tensor), std::move(attrs));
                    zero_blocks.push_back(zero ? 1u : 0u);
                    attr_off += cols;
                };

                auto as_cpu_contiguous = [](const Tensor& tensor) -> Tensor {
                    return pageable_host_copy(tensor);
                };

                append_builtin_block(as_cpu_contiguous(pc.means), {"x", "y", "z"});

                if (pc.normals.is_valid()) {
                    append_builtin_block(as_cpu_contiguous(pc.normals), {"nx", "ny", "nz"});
                } else if (pc.emit_zero_normals) {
                    // Binary PLY writes can emit this constant column directly during
                    // AoS packing. ASCII retains the legacy materialized path.
                    Tensor zero_normals;
                    if (!binary) {
                        zero_normals = Tensor::empty_pageable_host({N, 3}, DataType::Float32);
                        zero_normals.zero_();
                    }
                    append_builtin_block(std::move(zero_normals), {"nx", "ny", "nz"}, binary);
                }

                auto process_sh = [&](const Tensor& sh) -> Tensor {
                    if (sh.ndim() == 3) {
                        return flatten_sh_to_pageable_host(sh);
                    }
                    return as_cpu_contiguous(sh);
                };

                if (pc.sh0.is_valid()) {
                    auto t = process_sh(pc.sh0);
                    const auto cols = static_cast<size_t>(t.size(1));
                    append_builtin_block(std::move(t), make_indexed_names("f_dc_", cols));
                }
                if (pc.shN.is_valid() && pc.shN.numel() > 0) {
                    auto t = process_sh(pc.shN);
                    const auto cols = static_cast<size_t>(t.size(1));
                    append_builtin_block(std::move(t), make_indexed_names("f_rest_", cols));
                }
                if (pc.opacity.is_valid())
                    append_builtin_block(as_cpu_contiguous(pc.opacity), {"opacity"});
                if (pc.scaling.is_valid()) {
                    auto t = as_cpu_contiguous(pc.scaling);
                    const auto cols = static_cast<size_t>(t.size(1));
                    append_builtin_block(std::move(t), make_indexed_names("scale_", cols));
                }
                if (pc.rotation.is_valid()) {
                    auto t = as_cpu_contiguous(pc.rotation);
                    const auto cols = static_cast<size_t>(t.size(1));
                    append_builtin_block(std::move(t), make_indexed_names("rot_", cols));
                }
                if (pc.reflectivity.is_valid() && pc.reflectivity.numel() > 0) {
                    auto t = as_cpu_contiguous(pc.reflectivity);
                    if (t.ndim() == 1)
                        t = t.unsqueeze(1);
                    append_builtin_block(std::move(t), {"intensity"});
                }
                extra_block_offset = float_blocks.size();
                for (const auto& extra_attribute : extra_attributes) {
                    auto prepared = prepare_extra_attribute_block(extra_attribute, N, output_path);
                    if (!prepared) {
                        return std::unexpected(prepared.error());
                    }
                    float_blocks.emplace_back(std::move(*prepared));
                    zero_blocks.push_back(0u);
                }

                // Optional colors: normalize to uchar red/green/blue before schema validation.
                if (pc.colors.is_valid() && pc.colors.numel() > 0) {
                    auto colors_cpu = pageable_host_copy(pc.colors);
                    if (colors_cpu.ndim() == 2 && static_cast<size_t>(colors_cpu.size(0)) == N && colors_cpu.size(1) == 3) {
                        if (colors_cpu.dtype() == DataType::UInt8) {
                            colors_u8 = colors_cpu;
                        } else if (colors_cpu.dtype() == DataType::Float32) {
                            // PLY convention: float colors are typically [0,1]
                            colors_u8 = pageable_host_copy(
                                (colors_cpu * 255.0f).clamp(0, 255).to(DataType::UInt8));
                        } else {
                            colors_u8 = colors_cpu.to(DataType::UInt8);
                        }
                    }
                }
            }

            if (auto result = validate_vertex_property_schema(float_blocks, extra_block_offset, colors_u8.is_valid(), output_path);
                !result) {
                return std::unexpected(result.error());
            }

            if (temporal_time_range && !std::ranges::all_of(temporal_ply_property_names, [&](const auto name) {
                    return std::ranges::any_of(extra_attributes, [&](const auto& block) {
                        return std::ranges::find(block.names, name) != block.names.end();
                    });
                })) {
                return make_error(ErrorCode::INVALID_DATASET,
                                  "Temporal PLY capture range requires all motion properties", output_path);
            }

            size_t estimated_write_bytes = 4096;

            if (colors_u8.is_valid()) {
                estimated_write_bytes += static_cast<size_t>(colors_u8.numel()) * sizeof(uint8_t);
                ply.add_properties_to_element(
                    "vertex", {"red", "green", "blue"}, tinyply::Type::UINT8, N,
                    const_cast<uint8_t*>(colors_u8.ptr<uint8_t>()),
                    tinyply::Type::INVALID, 0);
            }

            for (size_t block_index = 0; block_index < float_blocks.size(); ++block_index) {
                auto& [t, attrs] = float_blocks[block_index];
                const size_t block_cols = t.is_valid() ? static_cast<size_t>(t.size(1)) : attrs.size();
                const std::string block_shape = t.is_valid() ? t.shape().str() : "<zero block>";
                const char* const block_dtype = t.is_valid() ? dtype_name(t.dtype()) : "Float32";
                const int block_dtype_value = t.is_valid() ? static_cast<int>(t.dtype())
                                                           : static_cast<int>(DataType::Float32);
                LFS_ASSERT_MSG(attrs.size() == block_cols,
                               std::format("PLY property name count must match its tensor columns "
                                           "(block_index={}, property_name_count={}, tensor_columns={}, "
                                           "tensor_shape={}, tensor_dtype={}({}))",
                                           block_index, attrs.size(), block_cols,
                                           block_shape, block_dtype, block_dtype_value));

                const size_t block_rows = t.is_valid() ? static_cast<size_t>(t.size(0)) : N;
                estimated_write_bytes += block_rows * block_cols *
                                         sizeof(float);

                if (!zero_blocks[block_index]) {
                    ply.add_properties_to_element(
                        "vertex", attrs, tinyply::Type::FLOAT32, t.size(0),
                        reinterpret_cast<uint8_t*>(const_cast<float*>(t.ptr<float>())),
                        tinyply::Type::INVALID, 0);
                }
            }

            const size_t expected_properties =
                (colors_u8.is_valid() ? 3 : 0) +
                std::accumulate(float_blocks.begin(), float_blocks.end(), size_t{0},
                                [](const size_t total, const TensorWithNames& block) {
                                    return total + block.second.size();
                                });
            const size_t expected_binary_stride =
                (colors_u8.is_valid() ? 3 : 0) +
                (expected_properties - (colors_u8.is_valid() ? 3 : 0)) * sizeof(float);

            const auto temp_path = make_temp_output_path(output_path);
            ScopedTempOutputFile temp_file{temp_path};

            // Fast binary path: parallel SoA→AoS pack + large buffered fwrite.
            // tinyply is retained only for ASCII writes (!binary).
            if (binary) {
                struct FloatPackBlock {
                    const float* data = nullptr;
                    size_t cols = 0;
                    bool zero = false;
                };

                std::vector<FloatPackBlock> pack_blocks;
                pack_blocks.reserve(float_blocks.size());
                size_t floats_per_vertex = 0;
                for (size_t block_index = 0; block_index < float_blocks.size(); ++block_index) {
                    const auto& [t, attrs] = float_blocks[block_index];
                    (void)attrs;
                    const size_t cols = t.is_valid() ? static_cast<size_t>(t.size(1)) : attrs.size();
                    pack_blocks.push_back(FloatPackBlock{
                        t.is_valid() ? t.ptr<float>() : nullptr,
                        cols,
                        zero_blocks[block_index] != 0});
                    floats_per_vertex += cols;
                }

                const bool has_colors = colors_u8.is_valid();
                const uint8_t* const colors_ptr =
                    has_colors ? colors_u8.ptr<uint8_t>() : nullptr;
                const size_t color_bytes = has_colors ? 3 : 0;
                const size_t vertex_stride =
                    color_bytes + floats_per_vertex * sizeof(float);
                LFS_ASSERT_MSG(vertex_stride == expected_binary_stride,
                               std::format("PLY pack stride mismatch: packed={} expected={}",
                                           vertex_stride, expected_binary_stride));

                // Header must match prior tinyply property order (format unchanged).
                std::string header;
                header.reserve(512 + expected_properties * 32);
                header += "ply\nformat binary_little_endian 1.0\n";
                if (provenance) {
                    header += "comment lichtfeld_provenance ";
                    header += core::provenance_to_json(*provenance);
                    header += '\n';
                }
                if (temporal_time_range) {
                    header += std::format("comment {} {} {}\n", temporal_ply_range_comment,
                                          temporal_time_range->first_seconds, temporal_time_range->last_seconds);
                }
                if (antialiased) {
                    header += "comment SplatRenderMode: mip\n";
                }
                header += std::format("element vertex {}\n", N);
                if (has_colors) {
                    header += "property uchar red\n"
                              "property uchar green\n"
                              "property uchar blue\n";
                }
                for (const auto& [t, attrs] : float_blocks) {
                    (void)t;
                    for (const auto& name : attrs) {
                        header += "property float ";
                        header += name;
                        header += '\n';
                    }
                }
                header += "end_header\n";

                const size_t body_bytes = N * vertex_stride;
                const size_t pack_chunk_verts = std::max<size_t>(
                    1, ply_constants::PLY_WRITE_CHUNK_BYTES / std::max<size_t>(vertex_stride, 1));

                {
                    LOG_TIMER_DEBUG("PLY export: file write");
                    FILE* file = lfs::core::open_file(temp_path, "wb");
                    if (!file) {
                        return make_error(ErrorCode::WRITE_FAILURE,
                                          "Cannot open temporary file", temp_path);
                    }
                    // declare the stdio buffer BEFORE FileCloser so destruction order
                    // is fclose (via guard) first, then buffer free. Declaring the guard
                    // first made early cancel/error returns destroy the buffer while
                    // fclose still flushed through it (heap use-after-free).
                    std::vector<char> io_buffer;
                    double ring_setup_total_ms = 0.0;
                    const auto elapsed_ms = [](const auto start) {
                        return std::chrono::duration<double, std::milli>(
                                   std::chrono::high_resolution_clock::now() - start)
                            .count();
                    };
                    {
                        const auto ring_setup_start = std::chrono::high_resolution_clock::now();
                        io_buffer.resize(ply_constants::PLY_WRITE_IO_BUFFER_BYTES);
                        ring_setup_total_ms += elapsed_ms(ring_setup_start);
                    }
                    struct FileCloser {
                        FILE* f = nullptr;

                        int close() noexcept {
                            if (!f)
                                return 0;
                            FILE* const file = std::exchange(f, nullptr);
                            return std::fclose(file);
                        }

                        ~FileCloser() {
                            (void)close();
                        }
                    } file_guard{file};
                    std::setvbuf(file, io_buffer.data(), _IOFBF, io_buffer.size());

                    {
                        LOG_TIMER_DEBUG("PLY write: header");
                        if (std::fwrite(header.data(), 1, header.size(), file) != header.size()) {
                            return make_error(ErrorCode::WRITE_FAILURE, "Write failed", output_path);
                        }
                    }
                    size_t bytes_written = header.size();
                    size_t next_report_bytes = 16 * 1024 * 1024;
                    const auto report_progress = [&](const bool force) -> Result<void> {
                        if (!progress_callback)
                            return {};
                        if (!force && bytes_written < next_report_bytes)
                            return {};
                        next_report_bytes = bytes_written + 16 * 1024 * 1024;
                        const float ratio = force
                                                ? 1.0f
                                                : static_cast<float>(std::min(
                                                      1.0,
                                                      static_cast<double>(bytes_written) /
                                                          static_cast<double>(std::max<size_t>(estimated_write_bytes, 1))));
                        if (!progress_callback(ratio, "Writing PLY")) {
                            return make_error(ErrorCode::CANCELLED,
                                              "Export cancelled by user", output_path);
                        }
                        return {};
                    };

                    {
                        struct PackedChunk {
                            std::unique_ptr<uint8_t[]> data;
                            size_t bytes = 0;
                        };

                        class WriteRing {
                        public:
                            WriteRing(FILE* file, std::atomic<size_t>& bytes_written,
                                      std::atomic<uint64_t>& io_ns)
                                : file_(file), bytes_written_(bytes_written), io_ns_(io_ns) {
                                writer_ = std::thread([this] { run(); });
                            }

                            ~WriteRing() {
                                stop(true);
                                join();
                            }

                            bool push(PackedChunk chunk) {
                                std::unique_lock lock(mutex_);
                                not_full_.wait(lock, [&] {
                                    return queue_.size() < 3 || stopping_;
                                });
                                if (stopping_)
                                    return false;
                                queue_.push_back(std::move(chunk));
                                not_empty_.notify_one();
                                return true;
                            }

                            void stop(const bool cancel) {
                                {
                                    std::lock_guard lock(mutex_);
                                    if (cancel)
                                        stopping_ = true;
                                    producer_done_ = true;
                                }
                                not_empty_.notify_one();
                                not_full_.notify_all();
                            }

                            void join() {
                                if (writer_.joinable()) {
                                    writer_.join();
                                }
                            }

                            [[nodiscard]] bool failed() const {
                                std::lock_guard lock(mutex_);
                                return !error_.empty();
                            }

                            [[nodiscard]] std::string error() const {
                                std::lock_guard lock(mutex_);
                                return error_;
                            }

                        private:
                            void set_error(std::string message) {
                                std::lock_guard lock(mutex_);
                                if (error_.empty())
                                    error_ = std::move(message);
                                stopping_ = true;
                                not_empty_.notify_all();
                                not_full_.notify_all();
                            }

                            void run() {
                                for (;;) {
                                    PackedChunk chunk;
                                    {
                                        std::unique_lock lock(mutex_);
                                        not_empty_.wait(lock, [&] {
                                            return !queue_.empty() || producer_done_;
                                        });
                                        if (queue_.empty()) {
                                            if (producer_done_)
                                                return;
                                            continue;
                                        }
                                        chunk = std::move(queue_.front());
                                        queue_.pop_front();
                                        not_full_.notify_one();
                                        if (stopping_)
                                            continue;
                                    }

                                    const auto io_start = std::chrono::high_resolution_clock::now();
                                    size_t written = 0;
                                    written = std::fwrite(chunk.data.get(), 1, chunk.bytes, file_);
                                    io_ns_.fetch_add(static_cast<uint64_t>(
                                                         std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                             std::chrono::high_resolution_clock::now() - io_start)
                                                             .count()),
                                                     std::memory_order_relaxed);
                                    if (written != chunk.bytes) {
                                        set_error("Write failed");
                                        continue;
                                    }
                                    bytes_written_.fetch_add(chunk.bytes, std::memory_order_release);
                                }
                            }

                            FILE* file_ = nullptr;
                            std::atomic<size_t>& bytes_written_;
                            std::atomic<uint64_t>& io_ns_;
                            mutable std::mutex mutex_;
                            std::condition_variable not_empty_;
                            std::condition_variable not_full_;
                            std::deque<PackedChunk> queue_;
                            std::string error_;
                            bool producer_done_ = false;
                            bool stopping_ = false;
                            std::thread writer_;
                        };

                        std::atomic<size_t> body_bytes_written{0};
                        std::atomic<uint64_t> io_ns{0};
                        const auto ring_create_start = std::chrono::high_resolution_clock::now();
                        WriteRing ring(file, body_bytes_written, io_ns);
                        ring_setup_total_ms += elapsed_ms(ring_create_start);
                        const size_t chunk_count =
                            (N + pack_chunk_verts - 1) / pack_chunk_verts;
                        double pack_total_ms = 0.0;
                        double prefault_total_ms = 0.0;
                        bool cancelled = false;

                        const auto pack_chunk = [&](uint8_t* data,
                                                    const size_t begin,
                                                    const size_t end) {
                            ply_decode_arena().execute([&] {
                                tbb::parallel_for(
                                    tbb::blocked_range<size_t>(
                                        begin, end, std::max<size_t>(1, pack_chunk_verts / 8)),
                                    [&](const tbb::blocked_range<size_t>& range) {
                                        for (size_t i = range.begin(); i < range.end(); ++i) {
                                            uint8_t* dst = data + (i - begin) * vertex_stride;
                                            size_t off = 0;
                                            if (has_colors) {
                                                std::memcpy(dst + off, colors_ptr + i * 3, 3);
                                                off += 3;
                                            }
                                            for (const auto& blk : pack_blocks) {
                                                const size_t nbytes = blk.cols * sizeof(float);
                                                if (blk.zero)
                                                    std::memset(dst + off, 0, nbytes);
                                                else
                                                    std::memcpy(dst + off, blk.data + i * blk.cols,
                                                                nbytes);
                                                off += nbytes;
                                            }
                                        }
                                    });
                            });
                        };

                        const auto pack_total_start = std::chrono::high_resolution_clock::now();
                        for (size_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
                            if (ring.failed()) {
                                cancelled = true;
                                break;
                            }
                            const size_t begin = chunk_index * pack_chunk_verts;
                            const size_t end = std::min(N, begin + pack_chunk_verts);
                            PackedChunk chunk;
                            chunk.bytes = (end - begin) * vertex_stride;
                            chunk.data = std::make_unique_for_overwrite<uint8_t[]>(chunk.bytes);
#ifdef __linux__
                            (void)::madvise(chunk.data.get(), chunk.bytes, MADV_HUGEPAGE);
#endif
                            const auto prefault_start = std::chrono::high_resolution_clock::now();
                            lfs::core::prefault_pageable_host_memory(chunk.data.get(), chunk.bytes);
                            prefault_total_ms += std::chrono::duration<double, std::milli>(
                                                     std::chrono::high_resolution_clock::now() - prefault_start)
                                                     .count();
                            pack_chunk(chunk.data.get(), begin, end);
                            if (!ring.push(std::move(chunk))) {
                                cancelled = true;
                                break;
                            }
                            bytes_written = header.size() +
                                            body_bytes_written.load(std::memory_order_acquire);
                            if (auto r = report_progress(false); !r) {
                                cancelled = true;
                                ring.stop(true);
                                break;
                            }
                        }
                        pack_total_ms = elapsed_ms(pack_total_start);

                        const auto ring_join_start = std::chrono::high_resolution_clock::now();
                        ring.stop(cancelled);
                        ring.join();
                        ring_setup_total_ms += elapsed_ms(ring_join_start);
                        LOG_DEBUG("PLY write: pack total took {:.2f}ms", pack_total_ms);
                        LOG_DEBUG("PLY export: prefault took {:.2f}ms", prefault_total_ms);
                        LOG_DEBUG("PLY write: io total took {:.2f}ms",
                                  static_cast<double>(io_ns.load(std::memory_order_relaxed)) /
                                      1.0e6);
                        LOG_DEBUG("PLY write: ring setup total took {:.2f}ms",
                                  ring_setup_total_ms);
                        if (ring.failed()) {
                            return make_error(ErrorCode::WRITE_FAILURE, ring.error(), output_path);
                        }
                        if (cancelled)
                            return make_error(ErrorCode::CANCELLED,
                                              "Export cancelled by user", output_path);
                        bytes_written = header.size() +
                                        body_bytes_written.load(std::memory_order_acquire);
                    }

                    bool flush_failed = false;
                    bool close_failed = false;
                    {
                        LOG_TIMER_DEBUG("PLY write: close");
                        flush_failed = std::fflush(file) != 0;
                        if (!flush_failed)
                            close_failed = file_guard.close() != 0;
                    }
                    if (flush_failed) {
                        return make_error(ErrorCode::WRITE_FAILURE, "Write failed", output_path);
                    }
                    if (auto r = report_progress(true); !r)
                        return r;

                    if (close_failed) {
                        return make_error(ErrorCode::WRITE_FAILURE, "Write failed", output_path);
                    }
                }

#ifndef NDEBUG
                if (auto result = validate_written_ply_file(
                        temp_path, binary, N, expected_properties, expected_binary_stride);
                    !result) {
                    return result;
                }
#endif

                if (auto result = replace_output_file(temp_path, output_path); !result) {
                    return std::unexpected(result.error());
                }

                temp_file.dismiss();
                LOG_DEBUG("PLY fast write: {} verts, stride {} B, body {:.1f} MiB",
                          N, vertex_stride, body_bytes / (1024.0 * 1024.0));
                return {};
            }

            // ASCII path via tinyply (binary uses parallel-pack above).
            if (provenance) {
                ply.get_comments().push_back(
                    "lichtfeld_provenance " + core::provenance_to_json(*provenance));
            }
            if (antialiased) {
                ply.get_comments().push_back("SplatRenderMode: mip");
            }

            {
                LOG_TIMER_DEBUG("PLY export: file write");
                std::filebuf fb;
                // pubsetbuf before open — required for a portable large buffer.
                std::vector<char> legacy_io_buffer(ply_constants::PLY_WRITE_IO_BUFFER_BYTES);
                fb.pubsetbuf(legacy_io_buffer.data(),
                             static_cast<std::streamsize>(legacy_io_buffer.size()));
                fb.open(lfs::core::native_fs::native_path(temp_path), std::ios::out | std::ios::binary);
                if (!fb.is_open()) {
                    return make_error(ErrorCode::WRITE_FAILURE, "Cannot open temporary file", temp_path);
                }

                if (progress_callback) {
                    ProgressReportingStreamBuf progress_buf(fb, std::move(progress_callback), estimated_write_bytes);
                    std::ostream out_stream(&progress_buf);
                    ply.write(out_stream, binary);
                    out_stream.flush();
                    const bool close_ok = fb.close() != nullptr;

                    if (progress_buf.cancelled()) {
                        return make_error(ErrorCode::CANCELLED, "Export cancelled by user", output_path);
                    }
                    if (!out_stream.good() || !close_ok) {
                        return make_error(ErrorCode::WRITE_FAILURE, "Write failed", output_path);
                    }
                    if (!progress_buf.report_final()) {
                        return make_error(ErrorCode::CANCELLED, "Export cancelled by user", output_path);
                    }
                } else {
                    std::ostream out_stream(&fb);
                    ply.write(out_stream, binary);
                    out_stream.flush();
                    const bool close_ok = fb.close() != nullptr;

                    if (!out_stream.good() || !close_ok) {
                        return make_error(ErrorCode::WRITE_FAILURE, "Write failed", output_path);
                    }
                }
            }

#ifndef NDEBUG
            if (auto result = validate_written_ply_file(
                    temp_path, binary, N, expected_properties, expected_binary_stride);
                !result) {
                return result;
            }
#endif

            if (auto result = replace_output_file(temp_path, output_path); !result) {
                return std::unexpected(result.error());
            }

            temp_file.dismiss();
            return {};
        }

        Tensor normalize_rotation_cpu(Tensor rotation_cpu) {
            if (!rotation_cpu.is_valid() || rotation_cpu.dtype() != DataType::Float32 ||
                rotation_cpu.ndim() != 2 || rotation_cpu.size(1) != 4) {
                return rotation_cpu;
            }

            auto* const rotations = rotation_cpu.ptr<float>();
            const size_t rows = rotation_cpu.size(0);
            for (size_t row = 0; row < rows; ++row) {
                float* const quat = rotations + row * 4;
                const float norm = std::sqrt(
                    quat[0] * quat[0] +
                    quat[1] * quat[1] +
                    quat[2] * quat[2] +
                    quat[3] * quat[3]);
                const float inv_norm = 1.0f / std::max(norm, 1e-12f);
                quat[0] *= inv_norm;
                quat[1] *= inv_norm;
                quat[2] *= inv_norm;
                quat[3] *= inv_norm;
            }
            return rotation_cpu;
        }

        bool report_export_progress(const ExportProgressCallback& progress_callback,
                                    const float progress,
                                    const std::string& stage) {
            if (!progress_callback)
                return true;
            return progress_callback(std::clamp(progress, 0.0f, 1.0f), stage);
        }

        ExportProgressCallback scale_export_progress(const ExportProgressCallback& progress_callback,
                                                     const float start,
                                                     const float end) {
            if (!progress_callback)
                return nullptr;
            return [progress_callback, start, end](const float progress, const std::string& stage) {
                const float clamped = std::clamp(progress, 0.0f, 1.0f);
                return progress_callback(start + (end - start) * clamped, stage);
            };
        }

        Result<PointCloud> to_point_cloud_with_progress(const SplatData& splat_data,
                                                        const ExportProgressCallback& progress_callback,
                                                        const std::filesystem::path& output_path) {
            PointCloud pc;

            if (!report_export_progress(progress_callback, 0.0f, "Preparing splats"))
                return make_error(ErrorCode::CANCELLED, "Export cancelled by user", output_path);

            // Filter out deleted splats if deletion mask exists
            Tensor means, sh0, shN, opacity, scaling, rotation;

            Tensor shN_ply_rest_cpu;
            {
                LOG_TIMER_DEBUG("PLY export: shN canonical host unpack");
                shN_ply_rest_cpu = splat_data.shN_ply_rest_cpu();
            }

            {
                LOG_TIMER_DEBUG("PLY export: deleted-mask filter");
                if (splat_data.has_deleted_mask()) {
                    // Create keep mask (inverse of deleted mask)
                    const auto keep_mask = splat_data.deleted().logical_not();
                    const auto keep_mask_cpu = pageable_host_copy(keep_mask);

                    // Filter all tensors by keep mask
                    means = splat_data.means().index_select(0, keep_mask);
                    if (splat_data.sh0().is_valid())
                        sh0 = splat_data.sh0().index_select(0, keep_mask);
                    if (shN_ply_rest_cpu.is_valid() && shN_ply_rest_cpu.numel() > 0)
                        shN = shN_ply_rest_cpu.index_select(0, keep_mask_cpu);
                    if (splat_data.opacity_raw().is_valid())
                        opacity = splat_data.opacity_raw().index_select(0, keep_mask);
                    if (splat_data.scaling_raw().is_valid())
                        scaling = splat_data.scaling_raw().index_select(0, keep_mask);
                    if (splat_data.rotation_raw().is_valid())
                        rotation = splat_data.rotation_raw().index_select(0, keep_mask);
                } else {
                    means = splat_data.means();
                    sh0 = splat_data.sh0();
                    if (shN_ply_rest_cpu.is_valid() && shN_ply_rest_cpu.numel() > 0)
                        shN = shN_ply_rest_cpu;
                    opacity = splat_data.opacity_raw();
                    scaling = splat_data.scaling_raw();
                    rotation = splat_data.rotation_raw();
                }
            }

            {
                LOG_TIMER_DEBUG("PLY export: host copies");
                if (!report_export_progress(progress_callback, 0.10f, "Copying positions"))
                    return make_error(ErrorCode::CANCELLED, "Export cancelled by user", output_path);
                pc.means = pageable_host_copy(means);
                {
                    LOG_TIMER_DEBUG("PLY export: normals zero-fill");
                    pc.emit_zero_normals = true;
                }

                auto process_sh = [](const Tensor& sh) -> Tensor {
                    return sh.ndim() == 3 ? flatten_sh_to_pageable_host(sh)
                                          : pageable_host_copy(sh);
                };

                if (!report_export_progress(progress_callback, 0.25f, "Copying SH DC"))
                    return make_error(ErrorCode::CANCELLED, "Export cancelled by user", output_path);
                if (sh0.is_valid())
                    pc.sh0 = process_sh(sh0);

                if (!report_export_progress(progress_callback, 0.40f, "Copying SH coefficients"))
                    return make_error(ErrorCode::CANCELLED, "Export cancelled by user", output_path);
                if (shN.is_valid())
                    pc.shN = shN;

                if (!report_export_progress(progress_callback, 0.65f, "Copying opacity"))
                    return make_error(ErrorCode::CANCELLED, "Export cancelled by user", output_path);
                if (opacity.is_valid())
                    pc.opacity = pageable_host_copy(opacity);

                if (!report_export_progress(progress_callback, 0.72f, "Copying scales"))
                    return make_error(ErrorCode::CANCELLED, "Export cancelled by user", output_path);
                if (scaling.is_valid())
                    pc.scaling = pageable_host_copy(scaling);

                if (!report_export_progress(progress_callback, 0.82f, "Copying rotations"))
                    return make_error(ErrorCode::CANCELLED, "Export cancelled by user", output_path);
                if (rotation.is_valid()) {
                    pc.rotation = normalize_rotation_cpu(pageable_host_copy(rotation));
                }
            }
            pc.attribute_names = get_ply_attribute_names(splat_data);

            if (!report_export_progress(progress_callback, 1.0f, "PLY data prepared"))
                return make_error(ErrorCode::CANCELLED, "Export cancelled by user", output_path);
            return pc;
        }

    } // anonymous namespace

    std::vector<std::string> get_ply_attribute_names(const SplatData& splat_data) {
        std::vector<std::string> attrs{"x", "y", "z", "nx", "ny", "nz"};

        auto add_indexed_attrs = [&attrs](const std::string& prefix, const size_t count) {
            for (size_t i = 0; i < count; ++i) {
                attrs.emplace_back(prefix + std::to_string(i));
            }
        };

        auto get_feature_count = [](const Tensor& t) -> size_t {
            if (t.ndim() == 3)
                return t.shape()[1] * t.shape()[2];
            if (t.ndim() == 2)
                return t.shape()[1];
            return 0;
        };

        if (splat_data.sh0().is_valid())
            add_indexed_attrs("f_dc_", get_feature_count(splat_data.sh0()));
        // shN is stored swizzled at max SH degree; export all resident coefficients.
        const size_t layout_rest = splat_data.max_sh_coeffs_rest();
        if (layout_rest > 0)
            add_indexed_attrs("f_rest_", layout_rest * 3);

        attrs.emplace_back("opacity");

        if (splat_data.scaling_raw().is_valid())
            add_indexed_attrs("scale_", splat_data.scaling_raw().shape()[1]);
        if (splat_data.rotation_raw().is_valid())
            add_indexed_attrs("rot_", splat_data.rotation_raw().shape()[1]);

        return attrs;
    }

    Result<void> save_ply(const SplatData& splat_data, const PlySaveOptions& options_in) {
        PlySaveOptions options = options_in;
        if (const auto& timeline = splat_data.playback_timeline;
            timeline && timeline->requires_clip_playback())
            return make_error(ErrorCode::UNSUPPORTED_FORMAT, "Temporal PLY cannot represent clip visibility or opacity remapping. Export a TRiGS file or sample a PLY sequence.", options.output_path);
        if (splat_data.temporal_time_range && !splat_data.has_temporal_motion() && !options.temporal_time_range)
            return make_error(ErrorCode::UNSUPPORTED_FORMAT, "Export temporal motion through the trainer while it owns the motion rows", options.output_path);
        if (splat_data.has_temporal_motion() && !options.temporal_time_range) {
            const auto deleted = splat_data.has_deleted_mask() ? splat_data.deleted().cpu().contiguous() : core::Tensor{};
            const auto* const mask = deleted.is_valid() ? deleted.ptr<bool>() : nullptr;
            const core::TemporalSplatRow discarded{};
            auto attributes = temporal_ply_attributes(splat_data.size(), [&](size_t i) -> const core::TemporalSplatRow& {
                // Raw-count attributes are filtered below with the same deletion mask.
                return mask && mask[i] ? discarded : (*splat_data.temporal_rows)[i];
            });
            if (!attributes)
                return std::unexpected(from_lfs_error(attributes.error()));
            options.extra_attributes.push_back(std::move(*attributes));
            options.temporal_time_range = splat_data.temporal_time_range;
        }
        if (!options.provenance) {
            options.provenance = core::make_minimal_provenance_stamp();
        }
        if (!options.antialiased) {
            options.antialiased = splat_data.is_antialiased();
        }

        if (!report_export_progress(options.progress_callback, 0.0f, "Preparing PLY"))
            return make_error(ErrorCode::CANCELLED, "Export cancelled by user", options.output_path);

        Result<std::vector<PlyAttributeBlock>> filtered_extra_attributes;
        {
            LOG_TIMER_DEBUG("PLY export: extra attribute filter");
            filtered_extra_attributes = filter_extra_attributes_for_splat_export(
                splat_data, options.extra_attributes, options.output_path);
        }
        if (!filtered_extra_attributes) {
            return std::unexpected(filtered_extra_attributes.error());
        }

        Result<PointCloud> pc;
        {
            LOG_TIMER_DEBUG("PLY export: point cloud build total");
            pc = to_point_cloud_with_progress(
                splat_data,
                scale_export_progress(options.progress_callback, 0.05f, 0.80f),
                options.output_path);
        }
        if (!pc)
            return std::unexpected(pc.error());

        auto filtered_options = options;
        filtered_options.extra_attributes = std::move(*filtered_extra_attributes);
        filtered_options.progress_callback = scale_export_progress(options.progress_callback, 0.80f, 1.0f);
        return save_ply(*pc, filtered_options);
    }

    Result<void> save_ply(const PointCloud& point_cloud, const PlySaveOptions& options_in) {
        PlySaveOptions options = options_in;
        if (!options.provenance) {
            options.provenance = core::make_minimal_provenance_stamp();
        }

        if (options.temporal_time_range && (!options.binary || !options.temporal_time_range->valid())) {
            return make_error(ErrorCode::INVALID_DATASET,
                              "Temporal PLY export requires a valid capture time range and binary encoding",
                              options.output_path);
        }

        // Validation canonicalizes every attribute to one contiguous CPU tensor. Keep this
        // prepared copy alive through packing so direct GPU PointCloud exports do not download
        // the same attributes a second time in the writer.
        PointCloud prepared_point_cloud = point_cloud;
        {
            LOG_TIMER_DEBUG("PLY export: validation");
            if (auto result = validate_point_cloud_for_ply_write(
                    prepared_point_cloud, options.output_path);
                !result) {
                return result;
            }
        }

        size_t estimated_size = 0;
        {
            LOG_TIMER_DEBUG("PLY export: file size estimate");
            // Calculate estimated file size for disk space check
            // PLY binary: header (~500 bytes) + vertex_count * stride (floats)
            const size_t vertex_count = prepared_point_cloud.means.size(0);
            size_t floats_per_vertex = 3; // positions

            if (prepared_point_cloud.normals.is_valid() || prepared_point_cloud.emit_zero_normals)
                floats_per_vertex += 3;
            if (prepared_point_cloud.sh0.is_valid()) {
                floats_per_vertex += prepared_point_cloud.sh0.ndim() == 3
                                         ? prepared_point_cloud.sh0.size(1) * prepared_point_cloud.sh0.size(2)
                                         : prepared_point_cloud.sh0.size(1);
            }
            if (prepared_point_cloud.shN.is_valid()) {
                floats_per_vertex += prepared_point_cloud.shN.ndim() == 3
                                         ? prepared_point_cloud.shN.size(1) * prepared_point_cloud.shN.size(2)
                                         : prepared_point_cloud.shN.size(1);
            }
            if (prepared_point_cloud.opacity.is_valid())
                floats_per_vertex += 1;
            if (prepared_point_cloud.scaling.is_valid())
                floats_per_vertex += 3;
            if (prepared_point_cloud.rotation.is_valid())
                floats_per_vertex += 4;
            if (prepared_point_cloud.reflectivity.is_valid() && prepared_point_cloud.reflectivity.numel() > 0)
                floats_per_vertex += 1;
            for (const auto& extra_attribute : options.extra_attributes) {
                if (!extra_attribute.values.is_valid() || extra_attribute.values.numel() == 0)
                    continue;
                if (extra_attribute.values.ndim() == 1) {
                    floats_per_vertex += 1;
                } else if (extra_attribute.values.ndim() == 2) {
                    floats_per_vertex += static_cast<size_t>(extra_attribute.values.size(1));
                }
            }

            estimated_size = 1024 + vertex_count * floats_per_vertex * sizeof(float);
            if (prepared_point_cloud.colors.is_valid() && prepared_point_cloud.colors.numel() > 0) {
                estimated_size += vertex_count * 3; // uchar RGB
            }
        }

        {
            LOG_TIMER_DEBUG("PLY export: disk/space checks");
            // Check disk space with 10% margin
            if (auto space_check = check_disk_space(options.output_path, estimated_size, 1.1f); !space_check) {
                return std::unexpected(space_check.error());
            }

            // Verify path is writable
            if (auto writable_check = verify_writable(options.output_path); !writable_check) {
                return std::unexpected(writable_check.error());
            }

            // Create parent directories
            const auto parent = options.output_path.parent_path();
            std::error_code ec;
            if (!parent.empty()) {
                lfs::core::native_fs::create_directories(parent, ec);
            }
            if (ec) {
                return make_error(ErrorCode::PERMISSION_DENIED,
                                  std::format("Cannot create directory: {}", ec.message()),
                                  parent);
            }
        }

        if (!report_export_progress(options.progress_callback, 0.1f, "Preparing PLY data"))
            return make_error(ErrorCode::CANCELLED, "Export cancelled by user", options.output_path);

        if (options.async) {
            cleanup_finished_saves();
            const std::lock_guard lock(g_save_mutex);
            g_save_futures.emplace_back(
                std::async(std::launch::async, [pc = prepared_point_cloud, opts = options]() {
                    LOG_TIMER_DEBUG("PLY export: write total");
                    auto write_progress_callback = scale_export_progress(opts.progress_callback, 0.5f, 1.0f);
                    if (const auto result = write_ply_binary(
                            pc, opts.output_path, opts.binary, opts.extra_attributes,
                            write_progress_callback, opts.provenance, opts.temporal_time_range,
                            opts.antialiased.value_or(false));
                        !result) {
                        LOG_ERROR("PLY save failed: {}", result.error().format());
                    }
                }));
        } else {
            if (!report_export_progress(options.progress_callback, 0.5f, "Writing PLY"))
                return make_error(ErrorCode::CANCELLED, "Export cancelled by user", options.output_path);

            auto write_progress_callback = scale_export_progress(options.progress_callback, 0.5f, 1.0f);
            {
                LOG_TIMER_DEBUG("PLY export: write total");
                if (const auto result = write_ply_binary(
                        prepared_point_cloud, options.output_path, options.binary, options.extra_attributes,
                        write_progress_callback, options.provenance, options.temporal_time_range,
                        options.antialiased.value_or(false));
                    !result) {
                    return std::unexpected(result.error());
                }
            }

            if (!report_export_progress(options.progress_callback, 1.0f, "Done"))
                return make_error(ErrorCode::CANCELLED, "Export cancelled by user", options.output_path);
        }
        return {};
    }

    bool ply_has_faces(const std::filesystem::path& filepath) {
        if (!lfs::core::native_fs::exists(filepath))
            return false;

        bool has_faces = false;
        const bool complete_header = visit_bounded_ply_header(filepath, [&](const std::string_view line) {
            if (!line.starts_with("element face "))
                return;
            size_t count = 0;
            if (parse_size_token(line.substr(13), count) && count > 0)
                has_faces = true;
        });
        return complete_header && has_faces;
    }

    std::optional<bool> encoded_ply_is_temporal(std::istream& stream) {
        TemporalPlySignature signature;
        bool vertex = false;
        bool range = false;
        if (!visit_bounded_ply_header(stream, [&](std::string_view line) {
                line = trim_ascii_whitespace(line);
                if (line.starts_with("element ")) {
                    vertex = line.starts_with("element vertex ");
                } else if (line.starts_with("comment ")) {
                    auto comment = trim_ascii_whitespace(line.substr(8));
                    range |= comment.substr(0, comment.find_first_of(" \t")) == temporal_ply_range_comment;
                } else if (vertex && line.starts_with("property ")) {
                    signature.observe(line.substr(line.find_last_of(" \t") + 1));
                }
            }))
            return std::nullopt;
        return range || signature.is_temporal();
    }

    bool is_gaussian_splat_ply(const std::filesystem::path& filepath) {
        if (!lfs::core::native_fs::exists(filepath))
            return false;

        bool has_opacity = false, has_scale = false, has_rotation = false;
        const bool complete_header = visit_bounded_ply_header(filepath, [&](const std::string_view line) {
            const std::string_view property = trim_ascii_whitespace(line);
            if (!property.starts_with("property "))
                return;
            const size_t name_start = property.find_last_of(" \t");
            if (name_start == std::string_view::npos)
                return;
            const std::string_view name = property.substr(name_start + 1);
            has_opacity |= (name == ply_constants::OPACITY || name == ply_constants::OPACITY_LINEAR);
            has_scale |= name == "scale_0";
            has_rotation |= name == "rot_0";
        });
        return complete_header && has_opacity && has_scale && has_rotation;
    }

    namespace {
        enum class PointCloudScalarType : uint8_t {
            None = 0,
            UInt8,
            Float32,
            Float64,
            Other,
        };

        [[nodiscard]] PointCloudScalarType classify_pc_scalar_type(const std::string_view type) {
            if (is_float32_ply_type(type))
                return PointCloudScalarType::Float32;
            if (type == "double" || type == "float64")
                return PointCloudScalarType::Float64;
            if (type == "uchar" || type == "uint8")
                return PointCloudScalarType::UInt8;
            return PointCloudScalarType::Other;
        }

        // Fast memory-mapped + parallel TBB reader for binary_little_endian PLY point clouds.
        // Returns std::nullopt when the file uses ASCII, big-endian, list properties, or an
        // unsupported/exotic header layout so the caller falls back to tinyply.
        [[nodiscard]] std::optional<lfs::Result<lfs::core::PointCloud>>
        try_load_binary_ply_point_cloud_fast(const std::filesystem::path& filepath,
                                             const LoadOptions& options) {
            constexpr uint8_t DEFAULT_COLOR = 255;
            const auto failure = [](const lfs::ErrorCode code, std::string message) -> lfs::Result<lfs::core::PointCloud> {
                return lfs::make_error({
                    .code = code,
                    .domain = lfs::ErrorDomain::IO,
                    .user_message = std::move(message),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            };

            MMappedFile mapped;
            if (!mapped.map(filepath)) {
                return std::nullopt;
            }
            const char* const base = static_cast<const char*>(mapped.data);
            const size_t file_size = mapped.size;
            if (file_size < ply_constants::PLY_MIN_SIZE) {
                return std::nullopt;
            }

            size_t pos = 0;
            if (std::strncmp(base, "ply\r\n", 5) == 0) {
                pos = 5;
            } else if (std::strncmp(base, "ply\n", 4) == 0) {
                pos = 4;
            } else {
                return std::nullopt;
            }

            const size_t header_limit = std::min(file_size, ply_constants::MAX_HEADER_BYTES);
            bool has_format = false;
            bool has_vertex = false;
            bool in_vertex = false;
            bool found_end_header = false;
            size_t vertex_count = 0;
            size_t vertex_stride = 0;
            size_t data_offset = 0;

            size_t pos_off[3] = {SIZE_MAX, SIZE_MAX, SIZE_MAX};
            PointCloudScalarType pos_type[3] = {};
            size_t col_off[3] = {SIZE_MAX, SIZE_MAX, SIZE_MAX};
            PointCloudScalarType col_type[3] = {};
            size_t nrm_off[3] = {SIZE_MAX, SIZE_MAX, SIZE_MAX};
            PointCloudScalarType nrm_type[3] = {};
            size_t int_off = SIZE_MAX;
            PointCloudScalarType int_type = PointCloudScalarType::None;
            bool int_is_primary = false;

            std::unordered_set<std::string_view> prop_names;
            size_t lines = 0;
            constexpr size_t MAX_HEADER_LINES = 10000;

            while (pos < header_limit && lines < MAX_HEADER_LINES) {
                const size_t line_start = pos;
                size_t line_end = pos;
                bool found_nl = false;
                while (pos < header_limit) {
                    if (base[pos] == '\n') {
                        line_end = pos;
                        ++pos;
                        found_nl = true;
                        break;
                    }
                    if (base[pos] == '\r' && pos + 1 < header_limit && base[pos + 1] == '\n') {
                        line_end = pos;
                        pos += 2;
                        found_nl = true;
                        break;
                    }
                    ++pos;
                }
                if (!found_nl) {
                    return std::nullopt;
                }
                ++lines;
                const std::string_view line = trim_ascii_whitespace(
                    std::string_view(base + line_start, line_end - line_start));
                if (line.empty() || line[0] == '#' || line.starts_with("comment")) {
                    continue;
                }
                if (line == "end_header") {
                    found_end_header = true;
                    data_offset = pos;
                    break;
                }
                if (line.starts_with("format ")) {
                    if (has_format || line != "format binary_little_endian 1.0") {
                        return std::nullopt;
                    }
                    has_format = true;
                } else if (line.starts_with("element ")) {
                    if (!has_format) {
                        return std::nullopt;
                    }
                    const std::string_view decl = trim_ascii_whitespace(line.substr(8));
                    const size_t sep = decl.find_first_of(" \t");
                    if (sep == std::string_view::npos) {
                        return std::nullopt;
                    }
                    const std::string_view elem_name = decl.substr(0, sep);
                    size_t elem_count = 0;
                    if (!parse_size_token(decl.substr(sep), elem_count)) {
                        return std::nullopt;
                    }
                    if (elem_name == "vertex") {
                        if (has_vertex) {
                            return std::nullopt;
                        }
                        has_vertex = true;
                        in_vertex = true;
                        vertex_count = elem_count;
                        vertex_stride = 0;
                    } else {
                        if (!has_vertex && elem_count != 0) {
                            return std::nullopt;
                        }
                        in_vertex = false;
                    }
                } else if (line.starts_with("property ") && in_vertex) {
                    const std::string_view p = trim_ascii_whitespace(line.substr(9));
                    if (p.starts_with("list ")) {
                        return std::nullopt;
                    }
                    const size_t sep = p.find_first_of(" \t");
                    if (sep == std::string_view::npos) {
                        return std::nullopt;
                    }
                    const std::string_view ptype = p.substr(0, sep);
                    const std::string_view pname = trim_ascii_whitespace(p.substr(sep));
                    if (pname.empty() || pname.find_first_of(" \t") != std::string_view::npos) {
                        return std::nullopt;
                    }
                    if (!prop_names.emplace(pname).second) {
                        return std::nullopt;
                    }
                    size_t psize = 0;
                    if (!ply_scalar_property_size(ptype, psize)) {
                        return std::nullopt;
                    }
                    const auto stype = classify_pc_scalar_type(ptype);
                    if (pname == "x") {
                        pos_off[0] = vertex_stride;
                        pos_type[0] = stype;
                    } else if (pname == "y") {
                        pos_off[1] = vertex_stride;
                        pos_type[1] = stype;
                    } else if (pname == "z") {
                        pos_off[2] = vertex_stride;
                        pos_type[2] = stype;
                    } else if (pname == "red") {
                        col_off[0] = vertex_stride;
                        col_type[0] = stype;
                    } else if (pname == "green") {
                        col_off[1] = vertex_stride;
                        col_type[1] = stype;
                    } else if (pname == "blue") {
                        col_off[2] = vertex_stride;
                        col_type[2] = stype;
                    } else if (pname == "nx") {
                        nrm_off[0] = vertex_stride;
                        nrm_type[0] = stype;
                    } else if (pname == "ny") {
                        nrm_off[1] = vertex_stride;
                        nrm_type[1] = stype;
                    } else if (pname == "nz") {
                        nrm_off[2] = vertex_stride;
                        nrm_type[2] = stype;
                    } else if (pname == "intensity") {
                        int_off = vertex_stride;
                        int_type = stype;
                        int_is_primary = true;
                    } else if (pname == "reflectivity" && !int_is_primary) {
                        int_off = vertex_stride;
                        int_type = stype;
                    }
                    if (vertex_stride > std::numeric_limits<size_t>::max() - psize) {
                        return std::nullopt;
                    }
                    vertex_stride += psize;
                }
            }

            if (!found_end_header || !has_format || !has_vertex) {
                return std::nullopt;
            }
            if (pos_off[0] == SIZE_MAX || pos_off[1] == SIZE_MAX || pos_off[2] == SIZE_MAX) {
                return std::nullopt;
            }
            if (pos_type[0] != pos_type[1] || pos_type[0] != pos_type[2]) {
                return std::nullopt;
            }
            if (pos_type[0] != PointCloudScalarType::Float32 &&
                pos_type[0] != PointCloudScalarType::Float64) {
                return std::nullopt;
            }

            const bool has_colors =
                col_off[0] != SIZE_MAX && col_off[1] != SIZE_MAX && col_off[2] != SIZE_MAX;
            if (has_colors && (col_type[0] != col_type[1] || col_type[0] != col_type[2])) {
                return std::nullopt;
            }
            const PointCloudScalarType effective_col_type =
                has_colors ? col_type[0] : PointCloudScalarType::None;

            const bool has_normals =
                nrm_off[0] != SIZE_MAX && nrm_off[1] != SIZE_MAX && nrm_off[2] != SIZE_MAX;
            if (has_normals && (nrm_type[0] != nrm_type[1] || nrm_type[0] != nrm_type[2])) {
                return std::nullopt;
            }
            const PointCloudScalarType effective_nrm_type =
                has_normals ? nrm_type[0] : PointCloudScalarType::None;

            const size_t N = vertex_count;
            if (N == 0) {
                return failure(lfs::ErrorCode::DataLoss, std::format(
                                                             "PLY point cloud must contain at least one vertex (vertex_count={})", N));
            }
            if (N > ply_constants::MAX_PLY_VERTICES) {
                return failure(lfs::ErrorCode::ResourceExhausted,
                               std::format("PLY vertex count {} exceeds maximum supported limit {}",
                                           N, ply_constants::MAX_PLY_VERTICES));
            }

            const size_t remaining_bytes = file_size >= data_offset ? (file_size - data_offset) : 0;
            if (vertex_stride == 0 || N > remaining_bytes / vertex_stride) {
                const size_t available_rows = vertex_stride > 0 ? remaining_bytes / vertex_stride : 0;
                return failure(lfs::ErrorCode::DataLoss, std::format(
                                                             "PLY binary vertex payload is truncated: file holds {} of {} rows",
                                                             available_rows, N));
            }

            throw_if_load_cancel_requested(options, "PLY read cancelled");

            using namespace lfs::core;
            Tensor positions = Tensor::empty({N, 3}, Device::CPU, DataType::Float32);
            float* const pos_dst = positions.ptr<float>();

            const bool decode_u8_colors = effective_col_type == PointCloudScalarType::UInt8;
            const bool decode_f32_colors = effective_col_type == PointCloudScalarType::Float32;
            Tensor color_tensor = (decode_u8_colors || decode_f32_colors)
                                      ? Tensor::empty({N, 3}, Device::CPU, DataType::UInt8)
                                      : Tensor::full({N, 3}, DEFAULT_COLOR, Device::CPU, DataType::UInt8);
            uint8_t* const col_dst =
                (decode_u8_colors || decode_f32_colors) ? color_tensor.ptr<uint8_t>() : nullptr;

            const bool decode_f32_normals = effective_nrm_type == PointCloudScalarType::Float32;
            const bool decode_f64_normals = effective_nrm_type == PointCloudScalarType::Float64;
            Tensor normal_tensor = (decode_f32_normals || decode_f64_normals)
                                       ? Tensor::empty({N, 3}, Device::CPU, DataType::Float32)
                                       : Tensor();
            float* const nrm_dst = normal_tensor.is_valid() ? normal_tensor.ptr<float>() : nullptr;

            const bool decode_f32_intensity = int_off != SIZE_MAX && int_type == PointCloudScalarType::Float32;
            const bool decode_f64_intensity = int_off != SIZE_MAX && int_type == PointCloudScalarType::Float64;
            const bool decode_u8_intensity = int_off != SIZE_MAX && int_type == PointCloudScalarType::UInt8;
            Tensor reflectivity_tensor = (decode_f32_intensity || decode_f64_intensity || decode_u8_intensity)
                                             ? Tensor::empty({N}, Device::CPU, DataType::Float32)
                                             : Tensor();
            float* const int_dst = reflectivity_tensor.is_valid() ? reflectivity_tensor.ptr<float>() : nullptr;

            const char* const payload = base + data_offset;
            const bool pos_is_f32 = pos_type[0] == PointCloudScalarType::Float32;
            const bool fast_xyz_rgb_u8 =
                pos_is_f32 && decode_u8_colors && !nrm_dst && !int_dst &&
                pos_off[0] == 0 && pos_off[1] == 4 && pos_off[2] == 8 &&
                col_off[0] == 12 && col_off[1] == 13 && col_off[2] == 14;

            std::atomic<bool> cancelled{false};
            std::atomic<size_t> bad_pos_idx{SIZE_MAX};
            std::atomic<size_t> bad_col_idx{SIZE_MAX};
            std::atomic<size_t> bad_nrm_idx{SIZE_MAX};
            std::atomic<size_t> bad_int_idx{SIZE_MAX};
            std::mutex bad_val_mutex;
            float bad_pos_val = 0.0f;
            float bad_col_val = 0.0f;
            float bad_nrm_val = 0.0f;
            float bad_int_val = 0.0f;

            const auto record_bad = [&](std::atomic<size_t>& slot, float& out_val,
                                        const size_t flat_idx, const float val) {
                size_t prev = slot.load(std::memory_order_relaxed);
                while (flat_idx < prev && !slot.compare_exchange_weak(
                                              prev, flat_idx, std::memory_order_relaxed)) {}
                if (flat_idx < prev) {
                    std::lock_guard lock(bad_val_mutex);
                    if (slot.load(std::memory_order_relaxed) == flat_idx) {
                        out_val = val;
                    }
                }
            };

            const auto read_f32 = [](const char* p) -> float {
                float v;
                std::memcpy(&v, p, sizeof(float));
                return v;
            };
            const auto read_f64_as_f32 = [](const char* p) -> float {
                double v;
                std::memcpy(&v, p, sizeof(double));
                return static_cast<float>(v);
            };

            constexpr size_t kGrain = 16384;
            tbb::parallel_for(
                tbb::blocked_range<size_t>(0, N, kGrain),
                [&](const tbb::blocked_range<size_t>& range) {
                    if (cancelled.load(std::memory_order_relaxed)) {
                        return;
                    }
                    if (is_load_cancel_requested(options)) {
                        cancelled.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const size_t begin = range.begin();
                    const size_t end = range.end();
                    if (fast_xyz_rgb_u8) {
                        const char* src = payload + begin * vertex_stride;
                        float* p_out = pos_dst + begin * 3;
                        uint8_t* c_out = col_dst + begin * 3;
                        for (size_t i = begin; i < end; ++i, src += vertex_stride, p_out += 3, c_out += 3) {
                            float x, y, z;
                            std::memcpy(&x, src, 4);
                            std::memcpy(&y, src + 4, 4);
                            std::memcpy(&z, src + 8, 4);
                            p_out[0] = x;
                            p_out[1] = y;
                            p_out[2] = z;
                            if (!std::isfinite(x)) {
                                record_bad(bad_pos_idx, bad_pos_val, i * 3 + 0, x);
                            } else if (!std::isfinite(y)) {
                                record_bad(bad_pos_idx, bad_pos_val, i * 3 + 1, y);
                            } else if (!std::isfinite(z)) {
                                record_bad(bad_pos_idx, bad_pos_val, i * 3 + 2, z);
                            }
                            c_out[0] = static_cast<uint8_t>(src[12]);
                            c_out[1] = static_cast<uint8_t>(src[13]);
                            c_out[2] = static_cast<uint8_t>(src[14]);
                        }
                        return;
                    }

                    for (size_t i = begin; i < end; ++i) {
                        const char* const row = payload + i * vertex_stride;
                        float* const p_out = pos_dst + i * 3;
                        for (int a = 0; a < 3; ++a) {
                            const float v = pos_is_f32 ? read_f32(row + pos_off[a])
                                                       : read_f64_as_f32(row + pos_off[a]);
                            p_out[a] = v;
                            if (!std::isfinite(v)) {
                                record_bad(bad_pos_idx, bad_pos_val, i * 3 + static_cast<size_t>(a), v);
                            }
                        }
                        if (decode_u8_colors) {
                            uint8_t* const c_out = col_dst + i * 3;
                            c_out[0] = static_cast<uint8_t>(row[col_off[0]]);
                            c_out[1] = static_cast<uint8_t>(row[col_off[1]]);
                            c_out[2] = static_cast<uint8_t>(row[col_off[2]]);
                        } else if (decode_f32_colors) {
                            uint8_t* const c_out = col_dst + i * 3;
                            for (int a = 0; a < 3; ++a) {
                                const float cf = read_f32(row + col_off[a]);
                                if (!std::isfinite(cf)) {
                                    record_bad(bad_col_idx, bad_col_val, i * 3 + static_cast<size_t>(a), cf);
                                    c_out[a] = 0;
                                } else {
                                    c_out[a] = static_cast<uint8_t>(std::clamp(cf * 255.0f, 0.0f, 255.0f));
                                }
                            }
                        }
                        if (nrm_dst) {
                            float* const n_out = nrm_dst + i * 3;
                            for (int a = 0; a < 3; ++a) {
                                const float nv = decode_f32_normals
                                                     ? read_f32(row + nrm_off[a])
                                                     : read_f64_as_f32(row + nrm_off[a]);
                                n_out[a] = nv;
                                if (!std::isfinite(nv)) {
                                    record_bad(bad_nrm_idx, bad_nrm_val, i * 3 + static_cast<size_t>(a), nv);
                                }
                            }
                        }
                        if (int_dst) {
                            float iv = 0.0f;
                            if (decode_f32_intensity) {
                                iv = read_f32(row + int_off);
                            } else if (decode_f64_intensity) {
                                iv = read_f64_as_f32(row + int_off);
                            } else {
                                iv = static_cast<float>(static_cast<uint8_t>(row[int_off])) * (1.0f / 255.0f);
                            }
                            int_dst[i] = iv;
                            if (!std::isfinite(iv)) {
                                record_bad(bad_int_idx, bad_int_val, i, iv);
                            }
                        }
                    }
                });

            if (cancelled.load(std::memory_order_relaxed) || is_load_cancel_requested(options)) {
                return failure(lfs::ErrorCode::Cancelled, "PLY read cancelled");
            }
            if (const size_t idx = bad_pos_idx.load(std::memory_order_relaxed); idx != SIZE_MAX) {
                return failure(lfs::ErrorCode::DataLoss, std::format(
                                                             "PLY point positions must be finite (flat_index={}, value={}, shape={})",
                                                             idx, bad_pos_val, positions.shape().str()));
            }
            if (const size_t idx = bad_col_idx.load(std::memory_order_relaxed); idx != SIZE_MAX) {
                return failure(lfs::ErrorCode::DataLoss, std::format(
                                                             "PLY Float32 colors must be finite (flat_index={}, value={}, shape={})",
                                                             idx, bad_col_val, color_tensor.shape().str()));
            }
            if (const size_t idx = bad_nrm_idx.load(std::memory_order_relaxed); idx != SIZE_MAX) {
                return failure(lfs::ErrorCode::DataLoss, std::format(
                                                             "PLY normals must be finite (flat_index={}, value={}, shape={})",
                                                             idx, bad_nrm_val, normal_tensor.shape().str()));
            }
            if (const size_t idx = bad_int_idx.load(std::memory_order_relaxed); idx != SIZE_MAX) {
                return failure(lfs::ErrorCode::DataLoss, std::format(
                                                             "PLY intensity values must be finite (flat_index={}, value={}, shape={})",
                                                             idx, bad_int_val, reflectivity_tensor.shape().str()));
            }

            PointCloud point_cloud(std::move(positions), std::move(color_tensor));
            point_cloud.normals = std::move(normal_tensor);
            point_cloud.reflectivity = std::move(reflectivity_tensor);
            point_cloud.render_cache_revision = 1;
            return lfs::Result<lfs::core::PointCloud>{std::move(point_cloud)};
        }
    } // namespace

    std::expected<lfs::core::PointCloud, std::string> load_ply_point_cloud(const std::filesystem::path& filepath,
                                                                           const LoadOptions& options) {
        constexpr uint8_t DEFAULT_COLOR = 255;

        if (!lfs::core::native_fs::exists(filepath)) {
            return std::unexpected(std::format("File not found: {}", lfs::core::path_to_utf8(filepath)));
        }

        if (is_load_cancel_requested(options)) {
            return std::unexpected("Load cancelled");
        }

        try {
            if (!visit_bounded_ply_header(filepath, [](const std::string_view) {}))
                return std::unexpected("PLY header is missing, malformed, or exceeds the 1 MiB byte budget");

            if (auto fast = try_load_binary_ply_point_cloud_fast(filepath, options)) {
                auto& result = fast.value();
                if (!result)
                    return std::unexpected(std::string(result.error().user_message()));
                return std::move(result).value();
            }

            std::ifstream file;
            if (!lfs::core::open_file_for_read(filepath, std::ios::binary, file)) {
                return std::unexpected(std::format("Cannot open: {}", lfs::core::path_to_utf8(filepath)));
            }

            tinyply::PlyFile ply;
            ply.parse_header(file);

            // Pre-check tinyply header element counts against remaining file bytes and MAX_PLY_VERTICES
            // before tinyply allocates element storage in ply.read(file).
            {
                const std::streampos header_end = file.tellg();
                std::error_code fsz_ec;
                const uint64_t file_bytes = lfs::core::native_fs::file_size(filepath, fsz_ec);
                const uint64_t remaining_bytes =
                    (!fsz_ec && header_end >= 0 && static_cast<uint64_t>(header_end) <= file_bytes)
                        ? (file_bytes - static_cast<uint64_t>(header_end))
                        : 0;
                const bool is_binary = ply.is_binary_file();
                for (const auto& elem : ply.get_elements()) {
                    if (elem.size > ply_constants::MAX_PLY_VERTICES) {
                        return std::unexpected(std::format(
                            "PLY element '{}' count ({}) exceeds maximum supported limit ({})",
                            elem.name, elem.size, ply_constants::MAX_PLY_VERTICES));
                    }
                    if (elem.size == 0)
                        continue;
                    uint64_t min_row_bytes = 0;
                    if (is_binary) {
                        for (const auto& prop : elem.properties) {
                            if (prop.isList) {
                                min_row_bytes += tinyply::PropertyTable.at(prop.listType).stride;
                            } else {
                                min_row_bytes += tinyply::PropertyTable.at(prop.propertyType).stride;
                            }
                        }
                    } else {
                        min_row_bytes = 2; // At least one character + newline per ASCII element row.
                    }
                    if (min_row_bytes > 0 && elem.size > remaining_bytes / min_row_bytes) {
                        return std::unexpected(std::format(
                            "PLY element '{}' declares {} entries requiring at least {} bytes, "
                            "exceeding {} remaining bytes in file",
                            elem.name, elem.size,
                            static_cast<uint64_t>(elem.size) * min_row_bytes, remaining_bytes));
                    }
                }
            }

            std::shared_ptr<tinyply::PlyData> vertices;
            try {
                vertices = ply.request_properties_from_element("vertex", {"x", "y", "z"});
            } catch (const std::exception& e) {
                return std::unexpected(std::format("Missing vertices: {}", e.what()));
            }

            std::shared_ptr<tinyply::PlyData> colors;
            bool has_colors = false;
            try {
                colors = ply.request_properties_from_element("vertex", {"red", "green", "blue"});
                has_colors = true;
            } catch (...) {}

            std::shared_ptr<tinyply::PlyData> normals;
            bool has_normals = false;
            try {
                normals = ply.request_properties_from_element("vertex", {"nx", "ny", "nz"});
                has_normals = true;
            } catch (...) {}

            std::string intensity_prop_name;
            for (const auto& elem : ply.get_elements()) {
                if (elem.name != "vertex")
                    continue;
                for (const auto& prop : elem.properties) {
                    if (prop.isList)
                        continue;
                    if (prop.name == "intensity") {
                        intensity_prop_name = "intensity";
                        break;
                    }
                    if (prop.name == "reflectivity" && intensity_prop_name.empty()) {
                        intensity_prop_name = "reflectivity";
                    }
                }
                break;
            }
            std::shared_ptr<tinyply::PlyData> intensity_data;
            if (!intensity_prop_name.empty()) {
                intensity_data = ply.request_properties_from_element("vertex", {intensity_prop_name});
            }

            throw_if_load_cancel_requested(options, "PLY read cancelled");
            ply.read(file);
            throw_if_load_cancel_requested(options, "PLY read cancelled");

            detail::order_ply_vertex_properties(ply, *vertices, {"x", "y", "z"}, options);
            if (has_colors && colors)
                detail::order_ply_vertex_properties(ply, *colors, {"red", "green", "blue"}, options);
            if (has_normals && normals)
                detail::order_ply_vertex_properties(ply, *normals, {"nx", "ny", "nz"}, options);

            const size_t N = vertices->count;
            if (N == 0) {
                return std::unexpected(std::format("PLY point cloud must contain at least one vertex "
                                                   "(vertex_count={})",
                                                   N));
            }
            LOG_DEBUG("Point cloud: {} points", N);

            using namespace lfs::core;
            Tensor positions = Tensor::zeros({N, 3}, Device::CPU, DataType::Float32);
            float* const pos_ptr = positions.ptr<float>();

            if (vertices->t == tinyply::Type::FLOAT32) {
                LFS_ASSERT_MSG(vertices->buffer.size_bytes() == N * 3 * sizeof(float),
                               std::format("PLY Float32 vertex buffer size must match its count "
                                           "(buffer_bytes={}, vertex_count={}, expected_bytes={})",
                                           vertices->buffer.size_bytes(), N, N * 3 * sizeof(float)));
                std::memcpy(pos_ptr, vertices->buffer.get(), N * 3 * sizeof(float));
            } else if (vertices->t == tinyply::Type::FLOAT64) {
                LFS_ASSERT_MSG(vertices->buffer.size_bytes() == N * 3 * sizeof(double),
                               std::format("PLY Float64 vertex buffer size must match its count "
                                           "(buffer_bytes={}, vertex_count={}, expected_bytes={})",
                                           vertices->buffer.size_bytes(), N, N * 3 * sizeof(double)));
                const auto* src = reinterpret_cast<const double*>(vertices->buffer.get());
                for (size_t i = 0; i < N * 3; ++i) {
                    if ((i % 4096) == 0) {
                        throw_if_load_cancel_requested(options, "PLY vertex conversion cancelled");
                    }
                    pos_ptr[i] = static_cast<float>(src[i]);
                }
            } else {
                return std::unexpected("Unsupported vertex type");
            }
            if (const auto invalid = find_non_finite_float_value(positions)) {
                return std::unexpected(std::format("PLY point positions must be finite "
                                                   "(flat_index={}, value={}, shape={})",
                                                   invalid->index, invalid->value,
                                                   positions.shape().str()));
            }

            Tensor color_tensor;
            if (has_colors && colors) {
                LFS_ASSERT_MSG(colors->count == N,
                               std::format("PLY color count must match the vertex count "
                                           "(color_count={}, vertex_count={})",
                                           colors->count, N));
                if (colors->t == tinyply::Type::UINT8) {
                    LFS_ASSERT_MSG(colors->buffer.size_bytes() == N * 3,
                                   std::format("PLY UInt8 color buffer size must match its count "
                                               "(buffer_bytes={}, color_count={}, expected_bytes={})",
                                               colors->buffer.size_bytes(), N, N * 3));
                    color_tensor = Tensor::zeros({N, 3}, Device::CPU, DataType::UInt8);
                    std::memcpy(color_tensor.ptr<uint8_t>(), colors->buffer.get(), N * 3);
                } else if (colors->t == tinyply::Type::FLOAT32) {
                    LFS_ASSERT_MSG(colors->buffer.size_bytes() == N * 3 * sizeof(float),
                                   std::format("PLY Float32 color buffer size must match its count "
                                               "(buffer_bytes={}, color_count={}, expected_bytes={})",
                                               colors->buffer.size_bytes(), N, N * 3 * sizeof(float)));
                    Tensor float_colors = Tensor::zeros({N, 3}, Device::CPU, DataType::Float32);
                    std::memcpy(float_colors.ptr<float>(), colors->buffer.get(), N * 3 * sizeof(float));
                    if (const auto invalid = find_non_finite_float_value(float_colors)) {
                        return std::unexpected(std::format("PLY Float32 colors must be finite "
                                                           "(flat_index={}, value={}, shape={})",
                                                           invalid->index, invalid->value,
                                                           float_colors.shape().str()));
                    }
                    color_tensor = (float_colors * 255.0f).clamp(0, 255).to(DataType::UInt8);
                } else {
                    color_tensor = Tensor::full({N, 3}, DEFAULT_COLOR, Device::CPU, DataType::UInt8);
                }
            } else {
                color_tensor = Tensor::full({N, 3}, DEFAULT_COLOR, Device::CPU, DataType::UInt8);
            }

            Tensor normal_tensor;
            if (has_normals && normals) {
                LFS_ASSERT_MSG(normals->count == N,
                               "PLY normal count must match the vertex count");
                normal_tensor = Tensor::zeros({N, 3}, Device::CPU, DataType::Float32);
                float* const normal_ptr = normal_tensor.ptr<float>();
                if (normals->t == tinyply::Type::FLOAT32) {
                    LFS_ASSERT_MSG(normals->buffer.size_bytes() == N * 3 * sizeof(float),
                                   "PLY normal buffer size is inconsistent with its count");
                    std::memcpy(normal_ptr, normals->buffer.get(), N * 3 * sizeof(float));
                } else if (normals->t == tinyply::Type::FLOAT64) {
                    LFS_ASSERT_MSG(normals->buffer.size_bytes() == N * 3 * sizeof(double),
                                   "PLY normal buffer size is inconsistent with its count");
                    const auto* src = reinterpret_cast<const double*>(normals->buffer.get());
                    for (size_t i = 0; i < N * 3; ++i) {
                        if ((i % 4096) == 0) {
                            throw_if_load_cancel_requested(options, "PLY normal conversion cancelled");
                        }
                        normal_ptr[i] = static_cast<float>(src[i]);
                    }
                } else {
                    normal_tensor = Tensor();
                }
                if (normal_tensor.is_valid()) {
                    if (const auto invalid = find_non_finite_float_value(normal_tensor)) {
                        return std::unexpected(std::format("PLY normals must be finite "
                                                           "(flat_index={}, value={}, shape={})",
                                                           invalid->index, invalid->value,
                                                           normal_tensor.shape().str()));
                    }
                }
            }

            Tensor reflectivity_tensor;
            if (intensity_data && intensity_data->count == N) {
                reflectivity_tensor = Tensor::zeros({N}, Device::CPU, DataType::Float32);
                float* const refl_ptr = reflectivity_tensor.ptr<float>();
                if (intensity_data->t == tinyply::Type::FLOAT32 &&
                    intensity_data->buffer.size_bytes() == N * sizeof(float)) {
                    std::memcpy(refl_ptr, intensity_data->buffer.get(), N * sizeof(float));
                } else if (intensity_data->t == tinyply::Type::FLOAT64 &&
                           intensity_data->buffer.size_bytes() == N * sizeof(double)) {
                    const auto* src = reinterpret_cast<const double*>(intensity_data->buffer.get());
                    for (size_t i = 0; i < N; ++i)
                        refl_ptr[i] = static_cast<float>(src[i]);
                } else if (intensity_data->t == tinyply::Type::UINT8 &&
                           intensity_data->buffer.size_bytes() == N) {
                    const auto* src = reinterpret_cast<const uint8_t*>(intensity_data->buffer.get());
                    for (size_t i = 0; i < N; ++i)
                        refl_ptr[i] = static_cast<float>(src[i]) * (1.0f / 255.0f);
                } else {
                    reflectivity_tensor = Tensor();
                }
                if (reflectivity_tensor.is_valid()) {
                    if (const auto invalid = find_non_finite_float_value(reflectivity_tensor)) {
                        return std::unexpected(std::format("PLY intensity values must be finite "
                                                           "(flat_index={}, value={}, shape={})",
                                                           invalid->index, invalid->value,
                                                           reflectivity_tensor.shape().str()));
                    }
                }
            }

            throw_if_load_cancel_requested(options, "PLY point cloud load cancelled");
            PointCloud point_cloud(std::move(positions), std::move(color_tensor));
            point_cloud.normals = std::move(normal_tensor);
            point_cloud.reflectivity = std::move(reflectivity_tensor);
            point_cloud.render_cache_revision = 1;
            return point_cloud;
        } catch (const LoadCancelledError& e) {
            return std::unexpected(std::string(e.what()));
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Load failed: {}", e.what()));
        }
    }

} // namespace lfs::io
