/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda/undistort/undistort.hpp"
#include "core/export.hpp"
#include "core/image_sharpen.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <set>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lfs::core {
    class Tensor;
} // namespace lfs::core

namespace lfs::io::video {
    class CubeLut;
} // namespace lfs::io::video

namespace lfs::io {
    struct MaskedImageFill;

    // Memory info
    struct HostMemorySnapshot {
        std::size_t total_ram = 0;
        std::size_t available_ram = 0;
        std::size_t total_swap = 0;
        std::size_t free_swap = 0;
    };

    std::size_t get_total_physical_memory();
    std::size_t get_available_physical_memory();
    HostMemorySnapshot get_host_memory_snapshot();
    double get_memory_usage_ratio();

    // Constants
    inline constexpr std::size_t BYTES_PER_GB = 1024ULL * 1024 * 1024;
    inline constexpr std::size_t DEFAULT_FALLBACK_MEMORY_GB = 16;
    inline constexpr std::size_t DEFAULT_FALLBACK_AVAILABLE_GB = 1;
    inline constexpr float DEFAULT_MIN_FREE_MEMORY_RATIO = 0.1f;
    inline constexpr float DEFAULT_MIN_FREE_GB = 1.0f;
    inline constexpr int DEFAULT_PRINT_STATUS_FREQ = 500;
    inline constexpr int DEFAULT_DECODER_POOL_SIZE = 8;

    struct LoadParams {
        int resize_factor = 1;
        int max_width = 0;
        void* cuda_stream = nullptr;
        const lfs::core::UndistortParams* undistort = nullptr;
        bool output_uint8 = false;
        bool skip_blob_cache = false;
        // Keeps 16-bit samples for this request even when the loader decodes 8-bit by default.
        bool decode_16bit = false;
        // Keeps floating-point files (EXR, float TIFF) at float precision instead of an integer decode.
        bool decode_float = false;
        bool mask_grayscale = false;
        // Color conversion of RGB images, applied in floating point after resize and undistortion and before the
        // result is rounded to the requested format.
        std::shared_ptr<const video::CubeLut> input_lut;
        // Applied by the pipelined loader after resize, undistortion and the input LUT, before caching.
        lfs::core::SharpenParams sharpen;
        // Cold staging only; never stored in queued requests or cache entries.
        const MaskedImageFill* masked_fill = nullptr;
    };

    // Tells the user once per `warned` that converting 8-bit images can band. Other images leave it unset.
    LFS_IO_API void warn_about_8bit_input_lut(const std::filesystem::path& path, std::atomic<bool>& warned);

    // CPU decode at native resolution, then the same GPU Lanczos downscale the nvImageCodec
    // path uses. Returns [3, H, W] in the requested dtype; decode_16bit keeps 16-bit samples
    // until the GPU conversion.
    LFS_IO_API lfs::core::Tensor load_rgb_image_cpu_decoded(
        const std::filesystem::path& path, const LoadParams& params, bool decode_16bit = false);
    // Standard mask luminance uses bytes; TIFF keeps source precision until the
    // same downstream byte-grid step used by Camera and the training pipeline.
    // Returns Float32 [1,H,W].
    LFS_IO_API lfs::core::Tensor load_mask_image_cpu_decoded(
        const std::filesystem::path& path, const LoadParams& params);
    // The upload and resize half of load_rgb_image_cpu_decoded, for RGB pixels already decoded on the host by
    // lfs::core::load_image (8-bit) or lfs::core::load_image_u16 (16-bit).
    LFS_IO_API lfs::core::Tensor upload_rgb_image(const unsigned char* data, int width, int height, int channels,
                                                  const LoadParams& params);
    LFS_IO_API lfs::core::Tensor upload_rgb_image(const std::uint16_t* data, int width, int height, int channels,
                                                  const LoadParams& params);
    // Same for RGBA sources; returns float32 [4, H, W] with alpha in [0, 1]. decode_float keeps the colors of
    // float files unclamped, while alpha follows the 16-bit decode.
    LFS_IO_API lfs::core::Tensor load_rgba_image_cpu_decoded(
        const std::filesystem::path& path, int resize_factor, int max_width, void* cuda_stream = nullptr,
        bool decode_16bit = false, bool exact_mask_alpha = false, const MaskedImageFill* masked_fill = nullptr,
        lfs::core::MaskSampling mask_sampling = lfs::core::MaskSampling::Continuous,
        bool invert_three_class_alpha = false, bool decode_float = false);

    struct CachedImageData {
        std::shared_ptr<lfs::core::Tensor> tensor;
        int width = 0;
        int height = 0;
        int channels = 0;
        std::size_t size_bytes = 0;
        std::chrono::steady_clock::time_point last_access;
    };

    struct CachedJpegBlob {
        std::vector<uint8_t> compressed_data;
        int original_width = 0;
        int original_height = 0;
        std::size_t size_bytes = 0;
        std::chrono::steady_clock::time_point last_access;
    };

    class LFS_IO_API CacheLoader {
    public:
        enum class CacheMode { Undetermined,
                               NoCache,
                               CPU_memory };
        enum class NvImageCodecMode { Undetermined,
                                      Available,
                                      UnAvailable };

        CacheLoader(const CacheLoader&) = delete;
        CacheLoader& operator=(const CacheLoader&) = delete;

        static CacheLoader& getInstance(bool use_cpu_memory);
        static CacheLoader& getInstance();
        static bool hasInstance() { return instance_ != nullptr; }

        [[nodiscard]] lfs::core::Tensor load_cached_image(const std::filesystem::path& path, const LoadParams& params);

        void reset_cache();
        void clear_cpu_cache();

        void update_cache_params(bool use_cpu_memory, int num_expected_images,
                                 float min_cpu_free_GB, float min_cpu_free_memory_ratio,
                                 bool print_cache_status, int print_status_freq_num);

        [[nodiscard]] CacheMode get_cache_mode() const { return cache_mode_; }

    private:
        explicit CacheLoader(bool use_cpu_memory);

        [[nodiscard]] lfs::core::Tensor load_cached_image_from_cpu(const std::filesystem::path& path, const LoadParams& params);
        [[nodiscard]] lfs::core::Tensor load_jpeg_with_hardware_decode(const std::filesystem::path& path, const LoadParams& params);

        [[nodiscard]] std::string generate_cache_key(
            const std::filesystem::path& path,
            const LoadParams& params,
            bool include_output_format) const;
        [[nodiscard]] bool has_sufficient_memory(std::size_t required_bytes) const;
        [[nodiscard]] std::size_t get_cpu_cache_size() const;
        [[nodiscard]] std::size_t get_jpeg_blob_cache_size() const;
        [[nodiscard]] bool is_jpeg_format(const std::filesystem::path& path) const;

        void evict_if_needed(std::size_t required_bytes);
        void evict_until_satisfied();
        void evict_jpeg_blobs_if_needed(std::size_t required_bytes);
        void print_cache_status() const;
        void determine_cache_mode(const std::filesystem::path& path, const LoadParams& params);
        void determine_nv_image_codec();

        // Singleton
        static std::unique_ptr<CacheLoader> instance_;
        static std::once_flag init_flag_;

        // CPU cache
        bool use_cpu_memory_;
        float min_cpu_free_memory_ratio_ = DEFAULT_MIN_FREE_MEMORY_RATIO;
        float min_cpu_free_GB_ = DEFAULT_MIN_FREE_GB;
        std::unordered_map<std::string, CachedImageData> cpu_cache_;
        std::mutex cpu_cache_mutex_;
        std::set<std::string> image_being_loaded_cpu_;

        std::atomic<bool> warned_8bit_input_lut_ = false;

        // JPEG blob cache
        std::unordered_map<std::string, CachedJpegBlob> jpeg_blob_cache_;
        std::mutex jpeg_blob_mutex_;
        std::set<std::string> jpeg_being_loaded_;

        // Status
        mutable std::mutex counter_mutex_;
        bool print_cache_status_ = true;
        mutable int load_counter_ = 0;
        int print_status_freq_num_ = DEFAULT_PRINT_STATUS_FREQ;

        CacheMode cache_mode_ = CacheMode::Undetermined;
        std::mutex cache_mode_mutex_;
        int num_expected_images_ = 0;
        NvImageCodecMode nv_image_codec_available_ = NvImageCodecMode::Undetermined;
        std::mutex nvcodec_mutex_;
    };

} // namespace lfs::io
