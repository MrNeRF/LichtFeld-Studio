/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace lfs::core {

    LFS_CORE_API std::tuple<int, int, int>
    get_image_info(std::filesystem::path p);
    // Diagnostic count of full pixel decodes triggered by get_image_info's fallback.
    LFS_CORE_API std::uint64_t image_info_full_decode_count_for_testing() noexcept;
    // Advisory content sniff; reads at most 4096 bytes and never decodes pixels.
    LFS_CORE_API bool probe_image_header_bounded(const std::filesystem::path& p, std::string& error);
    // Header-only validation; unlike get_image_info, never falls back to pixel decoding.
    LFS_CORE_API std::tuple<int, int, int>
    probe_image_info(const std::filesystem::path& p);
    // Target size for the resize_factor/max_width rules shared by every image loader.
    LFS_CORE_API std::pair<int, int>
    resized_image_dimensions(int source_width, int source_height, int resize_factor, int max_width);
    LFS_CORE_API std::tuple<unsigned char*, int, int, int>
    load_image_with_alpha(std::filesystem::path p, int res_div = -1, int max_width = 0);
    LFS_CORE_API std::tuple<uint16_t*, int, int, int>
    load_image_with_alpha_u16(std::filesystem::path p, int res_div = -1, int max_width = 0);
    LFS_CORE_API std::tuple<unsigned char*, int, int, int>
    load_image_from_memory(const uint8_t* data, size_t size);

    LFS_CORE_API std::tuple<unsigned char*, int, int>
    load_image_grayscale_from_memory(const uint8_t* data, size_t size);

    LFS_CORE_API bool
    encode_jpeg_memory(const uint8_t* data, int width, int height, int channels,
                       int quality, std::vector<uint8_t>& out);

    LFS_CORE_API std::tuple<unsigned char*, int, int, int>
    load_image(std::filesystem::path p, int res_div = -1, int max_width = 0);

    // Loads an RGB thumbnail. JPEG input uses an embedded EXIF thumbnail when
    // its larger side is at least max_width, otherwise libjpeg DCT scaling
    // before the final resample; other formats retain their full-decode path.
    LFS_CORE_API std::tuple<unsigned char*, int, int, int>
    load_image_thumbnail(std::filesystem::path p, int max_width,
                         bool* used_exif_thumbnail = nullptr);

    // Full-resolution pixels each preview pixel reads, as inclusive [first, last] ranges per preview column and row:
    // the bilinear taps of the final resample, widened to the whole JPEG blocks a DCT-scaled decode reads.
    struct PreviewFootprint {
        int source_width = 0;
        int source_height = 0;
        std::vector<std::array<int, 2>> columns;
        std::vector<std::array<int, 2>> rows;

        bool operator==(const PreviewFootprint&) const = default;
    };

    // Loads an RGB preview downscaled to max_width using libjpeg DCT scaling on
    // the full image (never an EXIF thumbnail, so framing matches camera rays).
    LFS_CORE_API std::tuple<unsigned char*, int, int, int>
    load_image_dct_preview(std::filesystem::path p, int max_width, PreviewFootprint* footprint = nullptr);

    // Same libjpeg DCT-scaled RGB preview directly from an in-memory JPEG/image buffer.
    LFS_CORE_API std::tuple<unsigned char*, int, int, int>
    load_image_dct_preview_from_memory(const uint8_t* data, size_t size, int max_width);

    LFS_CORE_API std::tuple<uint16_t*, int, int, int>
    load_image_u16(std::filesystem::path p, int res_div = -1, int max_width = 0);

    // Native resolution and native channel count (1-4). Integer formats normalized
    // to [0,1], float formats passed through. No gamma conversion. nullptr on failure.
    LFS_CORE_API std::tuple<float*, int, int, int> load_image_float(const std::filesystem::path& p);
    LFS_CORE_API void resample_bilinear_f32(const float* src, int sw, int sh, int channels,
                                            float* dst, int dw, int dh);
    // bit_depth 8 or 16; data is native-endian u8/u16 interleaved.
    LFS_CORE_API bool save_png(const std::filesystem::path& p, const void* data, int w, int h,
                               int channels, int bit_depth, int compression_level);
    LFS_CORE_API bool save_jpeg(const std::filesystem::path& p, const uint8_t* data, int w, int h,
                                int channels, int quality = 95, bool full_chroma = false);

    LFS_CORE_API void save_image(const std::filesystem::path& path, Tensor image,
                                 const std::optional<std::string>& metadata_comment = {});
    LFS_CORE_API void save_image_u8(const std::filesystem::path& path, Tensor image, int jpeg_quality = 95,
                                    const std::optional<std::string>& metadata_comment = {});
    // JPEG only. Supply the complete APP1 segment including FF E1 and its length.
    LFS_CORE_API void save_image_u8(const std::filesystem::path& path, Tensor image, int jpeg_quality,
                                    const std::optional<std::string>& metadata_comment,
                                    std::span<const std::uint8_t> exif_app1);
    LFS_CORE_API void save_image(const std::filesystem::path& path,
                                 const std::vector<Tensor>& images,
                                 bool horizontal = true,
                                 int separator_width = 2,
                                 const std::optional<std::string>& metadata_comment = {});

    LFS_CORE_API bool save_img_data(const std::filesystem::path& p, const std::tuple<unsigned char*, int, int, int>& image_data);

    LFS_CORE_API void free_image(void* image);

    // Loads channel 0 of a >8-bit image (16-bit PNG, float TIFF/EXR) at native
    // resolution as float32; integer formats are normalized to [0,1].
    // Returns {nullptr, 0, 0} for 8-bit files so callers use the uint8 path.
    LFS_CORE_API std::tuple<float*, int, int>
    load_image_gray_high_bitdepth(std::filesystem::path p);

    // Loads the first three channels of a >8-bit image at native resolution as
    // interleaved HWC float32; integer formats are normalized to [0,1].
    // Returns {nullptr, 0, 0} for 8-bit or <3-channel files.
    LFS_CORE_API std::tuple<float*, int, int>
    load_image_rgb_high_bitdepth(std::filesystem::path p);
    LFS_CORE_API void free_image_float(float* image);

    // Quantization step of the file's pixel encoding in normalized [0,1] units:
    // 1/255 for 8-bit, 1/65535 for 16-bit, 0 for float formats or on failure.
    // Header-only probe, does not decode pixels.
    LFS_CORE_API float image_quantization_step(const std::filesystem::path& p);

    // Converts a decoded normal-map prior (n in [-1,1]) between the OpenGL
    // camera convention (y up, z toward the viewer) and the OpenCV one used by
    // the rasterizer (y down, z forward) by flipping y and z in place.
    LFS_CORE_API void flip_normal_prior_yz_hwc(float* data, size_t pixel_count);
    LFS_CORE_API void flip_normal_prior_yz_chw(float* data, size_t pixel_count);
    LFS_CORE_API void transform_normal_prior_world_to_camera_hwc(
        float* data, size_t pixel_count, const std::array<float, 9>& w2c);
    LFS_CORE_API void transform_normal_prior_world_to_camera_chw(
        float* data, size_t pixel_count, const std::array<float, 9>& w2c);

    // Inverse of the sRGB display transform for [0,1] encodings. Renderers
    // (e.g. Blender's default view transform) often save normal passes through
    // it; decoding those linearly skews every normal by tens of degrees.
    LFS_CORE_API float srgb_encoding_to_linear(float v);
    // Neutral [0,1] normal encoding (~0.5, 0.5, 0.5) represents "no normal" (sky/holes).
    // Checking linear |2*rgb - 1|^2 < 0.01 rejects neutral pixels before sRGB decoding can
    // map 0.5 -> 0.214 and fabricate a unit-length vector (~(-0.57, -0.57, -0.57)).
    [[nodiscard]] inline bool is_neutral_normal_prior(const float r, const float g, const float b) noexcept {
        const float lx = r * 2.0f - 1.0f;
        const float ly = g * 2.0f - 1.0f;
        const float lz = b * 2.0f - 1.0f;
        return (lx * lx + ly * ly + lz * lz) < 0.01f;
    }
    // In-place sRGB->linear on already-decoded normals (n in [-1,1]).
    LFS_CORE_API void srgb_normal_prior_to_linear_chw(float* data, size_t value_count);

    struct NormalPriorSample {
        float u = 0.0f; // normalized pixel-center image coordinates in [0,1]
        float v = 0.0f;
        float r = 0.0f; // raw file-encoded channel values in [0,1]
        float g = 0.0f;
        float b = 0.0f;
    };

    // Stride-sampled pixels of a normal-map file with raw [0,1] encodings and
    // normalized coordinates; empty on failure. Dataset-level convention
    // probing decodes these under multiple gamma/frame hypotheses.
    LFS_CORE_API std::vector<NormalPriorSample> sample_normal_prior_pixels(
        const std::filesystem::path& p, size_t max_samples);

} // namespace lfs::core

// Batch image saving functionality
namespace lfs::core::image_io {

    class LFS_CORE_API BatchImageSaver {
    public:
        static BatchImageSaver& instance();
        static BatchImageSaver* try_instance();
        static void wait_all_if_initialized();
        static size_t pending_count_if_initialized();

        // Delete copy/move constructors
        BatchImageSaver(const BatchImageSaver&) = delete;
        BatchImageSaver& operator=(const BatchImageSaver&) = delete;
        BatchImageSaver(BatchImageSaver&&) = delete;
        BatchImageSaver& operator=(BatchImageSaver&&) = delete;

        // Queue image for asynchronous saving
        void queue_save(const std::filesystem::path& path, lfs::core::Tensor image,
                        const std::optional<std::string>& metadata_comment = {});

        // Queue multiple images for side-by-side saving
        void queue_save_multiple(const std::filesystem::path& path,
                                 const std::vector<lfs::core::Tensor>& images,
                                 bool horizontal = true,
                                 int separator_width = 2,
                                 const std::optional<std::string>& metadata_comment = {});

        // Wait for all pending saves to complete
        void wait_all();

        // Flush all pending saves and stop threads (called automatically on destruction)
        void shutdown();

        // Get number of pending saves
        size_t pending_count() const;

        // Enable/disable batch saving (useful for debugging)
        void set_enabled(bool enabled) { enabled_ = enabled; }
        bool is_enabled() const { return enabled_; }

    private:
        BatchImageSaver(size_t num_workers = 4);
        ~BatchImageSaver();

        struct SaveTask {
            std::filesystem::path path;
            std::vector<lfs::core::Tensor> images;
            bool horizontal = true;
            int separator_width = 2;
            std::optional<std::string> metadata_comment;
        };

        void worker_thread();
        void process_task(const SaveTask& task);
        void enqueue_task(SaveTask task);

        std::vector<std::thread> workers_;
        std::queue<SaveTask> task_queue_;
        mutable std::mutex queue_mutex_;
        std::condition_variable cv_;
        std::condition_variable cv_space_;
        std::condition_variable cv_finished_;
        std::atomic<bool> stop_{false};
        std::atomic<size_t> active_tasks_{0};
        std::atomic<bool> enabled_{true};
        size_t num_workers_;
        size_t max_pending_tasks_;
    };

    // Convenience functions that use the singleton
    inline void save_image_async(const std::filesystem::path& path, lfs::core::Tensor image,
                                 const std::optional<std::string>& metadata_comment = {}) {
        BatchImageSaver::instance().queue_save(path, image, metadata_comment);
    }

    inline void save_images_async(const std::filesystem::path& path,
                                  const std::vector<lfs::core::Tensor>& images,
                                  bool horizontal = true,
                                  int separator_width = 2,
                                  const std::optional<std::string>& metadata_comment = {}) {
        BatchImageSaver::instance().queue_save_multiple(path, images, horizontal, separator_width,
                                                        metadata_comment);
    }

    inline void wait_for_pending_saves() {
        BatchImageSaver::wait_all_if_initialized();
    }

} // namespace lfs::core::image_io
