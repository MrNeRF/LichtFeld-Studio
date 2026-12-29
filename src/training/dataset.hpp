/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/alloc_counter.hpp"
#include "core/camera.hpp"
#include "core/checked_arithmetic.hpp"
#include "core/image_loader.hpp"
#include "core/image_sharpen.hpp"
#include "core/logger.hpp"
#include "core/normal_prior_rotation.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/tensor.hpp"
#include "io/pipelined_image_loader.hpp"
#include "training/mask_policy.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::training {

    /// A basic locked, blocking MPMC queue.
    /// Every push/pop is guarded by a mutex. Condition variable is used
    /// to communicate insertion of new elements for waiting threads.
    template <typename T>
    class ThreadSafeQueue {
    public:
        /// Push a new value to the back and notify one waiting thread
        void push(T value) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                queue_.push(std::move(value));
            }
            cv_.notify_one();
        }

        /// Pop front element, blocking until available or timeout
        /// Returns nullopt on timeout
        std::optional<T> pop(std::optional<std::chrono::milliseconds> timeout = std::nullopt) {
            std::unique_lock<std::mutex> lock(mutex_);
            if (timeout) {
                if (!cv_.wait_for(lock, *timeout, [this] { return !queue_.empty(); })) {
                    return std::nullopt; // Timeout
                }
            } else {
                cv_.wait(lock, [this] { return !queue_.empty(); });
            }

            T value = std::move(queue_.front());
            queue_.pop();
            return value;
        }

        /// Empty the queue and return number of elements cleared
        size_t clear() {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto size = queue_.size();
            while (!queue_.empty()) {
                queue_.pop();
            }
            return size;
        }

        /// Check if empty (not thread-safe by itself, just a snapshot)
        bool empty() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return queue_.empty();
        }

    private:
        std::queue<T> queue_;
        mutable std::mutex mutex_;
        std::condition_variable cv_;
    };

    /// Random sampler that shuffles indices once and iterates through them
    class RandomSampler {
    public:
        explicit RandomSampler(size_t size, std::optional<std::uint64_t> seed = std::nullopt)
            : size_(size),
              index_(0),
              seed_(seed) {
            reset();
        }

        /// Reset and shuffle indices
        void reset(std::optional<size_t> new_size = std::nullopt) {
            if (new_size) {
                size_ = *new_size;
            }

            // Generate indices 0...size-1
            indices_.resize(size_);
            for (size_t i = 0; i < size_; ++i) {
                indices_[i] = i;
            }

            // Training can recreate a loader when resuming.  An optional seed
            // makes that recreation produce the same camera order; callers
            // that omit it retain the historical random-device behavior.
            std::mt19937_64 gen;
            if (seed_) {
                std::uint64_t z = *seed_ + epoch_ * 0x9e3779b97f4a7c15ULL;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z ^= (z >> 31);
                gen.seed(z);
            } else {
                std::random_device rd;
                const std::uint64_t hi = static_cast<std::uint64_t>(rd());
                const std::uint64_t lo = static_cast<std::uint64_t>(rd());
                gen.seed((hi << 32) ^ lo);
            }
            // Explicit unbiased Fisher-Yates shuffle so a given seed produces
            // the exact same camera order across standard library builds.
            for (size_t i = size_; i > 1; --i) {
                const std::uint64_t bound = static_cast<std::uint64_t>(i);
                const std::uint64_t limit = (std::numeric_limits<std::uint64_t>::max() / bound) * bound;
                std::uint64_t r = gen();
                while (r >= limit) {
                    r = gen();
                }
                std::swap(indices_[i - 1], indices_[static_cast<size_t>(r % bound)]);
            }

            index_ = 0;
            ++epoch_;
        }

        /// Get next batch of indices
        std::optional<std::vector<size_t>> next(size_t batch_size) {
            if (index_ >= size_) {
                return std::nullopt;
            }

            const size_t end = std::min(index_ + batch_size, size_);
            std::vector<size_t> batch(indices_.begin() + index_, indices_.begin() + end);
            index_ = end;

            return batch;
        }

        size_t size() const { return size_; }
        bool grouped() const { return false; }

    protected:
        size_t current_index() const { return index_; }
        void set_current_index(size_t index) { index_ = index; }

    private:
        size_t size_;
        size_t index_;
        std::vector<size_t> indices_;
        std::optional<std::uint64_t> seed_;
        std::uint64_t epoch_ = 0;
    };

    // Allocate a partial pass by systematic resampling. Keep a uniform
    // floor and cap extreme residuals at twice the RMS loss. Permute before
    // rounding so neighboring cameras do not always share a rounding error.
    inline std::vector<size_t> residual_draws(const std::vector<float>& losses, size_t count, uint64_t seed) {
        if (!count || count >= losses.size())
            return {};
        const auto energy = [](double loss) {
            return std::isfinite(loss) && loss > 0 ? loss * loss : 0.0;
        };
        double mean = 0;
        for (float loss : losses)
            mean += energy(loss);
        if (mean == 0)
            return {};
        mean /= losses.size();
        const auto weight = [&](size_t i) { return 1.0 + std::min(4.0, energy(losses[i]) / mean); };
        const auto order = RandomSampler(losses.size(), seed).next(losses.size());
        double total = 0;
        for (size_t i : *order)
            total += weight(i);
        std::vector<size_t> draws;
        draws.reserve(count);
        double cumulative = 0;
        for (size_t i : *order) {
            cumulative += weight(i);
            while (draws.size() < count && (draws.size() + 0.5) * total <= cumulative * count)
                draws.push_back(i);
        }
        return draws;
    }

    /// Infinite random sampler - automatically resets when exhausted
    class InfiniteRandomSampler : public RandomSampler {
    public:
        explicit InfiniteRandomSampler(size_t size,
                                       std::optional<std::uint64_t> seed = std::nullopt,
                                       size_t start_offset = 0)
            : RandomSampler(size, seed) {
            skip(start_offset);
        }

        explicit InfiniteRandomSampler(std::shared_ptr<const std::vector<std::vector<size_t>>> groups,
                                       std::optional<std::uint64_t> seed,
                                       size_t start_offset)
            : InfiniteRandomSampler(groups->size(), seed, start_offset) {
            groups_ = std::move(groups);
        }

        explicit InfiniteRandomSampler(std::vector<size_t> mapping, std::optional<std::uint64_t> seed, size_t start_offset)
            : InfiniteRandomSampler(mapping.size(), seed, start_offset) {
            mapping_ = std::move(mapping);
        }

        bool grouped() const { return static_cast<bool>(groups_); }

        std::optional<std::vector<size_t>> next(size_t batch_size) {
            auto batch = RandomSampler::next(batch_size);
            if (!batch) {
                reset();
                batch = RandomSampler::next(batch_size);
            }
            if (groups_ && batch)
                return (*groups_)[batch->front()];
            if (batch && !mapping_.empty())
                for (auto& index : *batch)
                    index = mapping_[index];
            return batch;
        }

        void skip(size_t count) {
            while (count > 0 && size() > 0) {
                const size_t remaining = size() - current_index();
                if (count < remaining) {
                    set_current_index(current_index() + count);
                    return;
                }
                count -= remaining;
                reset();
            }
        }

    private:
        std::vector<size_t> mapping_;
        std::shared_ptr<const std::vector<std::vector<size_t>>> groups_;
    };

    /// Camera with loaded image
    struct CameraWithImage {
        lfs::core::Camera* camera;
        lfs::core::Tensor image;
    };

    /// Dataset example type
    struct CameraExample {
        CameraWithImage data;
        size_t camera_batch_size = 1;
        lfs::core::Tensor target;                     // Empty tensor, not used
        std::optional<lfs::core::Tensor> mask = {};   // Optional mask [H,W]: uint8 {0,1} when binarized, else float32
        std::uint64_t mask_revision = 0;              // Camera::global_mask_revision() snapshot before mask prefetch
        std::optional<lfs::core::Tensor> depth = {};  // Optional depth [H,W], float32
        std::optional<lfs::core::Tensor> normal = {}; // Optional normals [3,H,W], float32 in [-1,1]
        CUevent_st* depth_ready_event = nullptr;
        CUevent_st* normal_ready_event = nullptr;
        // Ring-backed tensors must never outlive this keepalive handle.
        std::shared_ptr<void> decoded_frame_keepalive = {};
        // Pipelined depth or normals that travelled at their own size; the loss fits them to
        // this size, the camera's when they were requested (0: the render's).
        int prior_target_width = 0;
        int prior_target_height = 0;
        bool depth_own_size = false;
        bool normal_own_size = false;
        bool normal_failed = false;
        // When sidecar prefetching is strided, tags whether this example was
        // selected as a prior step so Trainer stays aligned even when decode
        // completions arrive out of order.
        std::optional<bool> prior_step_hint = std::nullopt;
    };

    /// Camera dataset configuration
    struct DatasetConfig {
        int resize_factor = 1;
        int max_width = 0;
        int test_every = 8;
        lfs::core::SharpenParams sharpen;
        std::shared_ptr<const lfs::io::video::CubeLut> input_lut;
    };

    /// Sort cameras into a canonical, loader-independent order so the same
    /// dataloader seed visits corresponding cameras in the exact same order
    /// across repeated trainings and across different frames of a capture.
    inline void sort_cameras_for_deterministic_sampling(
        std::vector<std::shared_ptr<lfs::core::Camera>>& cameras) {
        auto normalize_name = [](const std::string& name) {
            std::string normalized = name;
            std::replace(normalized.begin(), normalized.end(), '\\', '/');
            return normalized;
        };
        std::stable_sort(
            cameras.begin(), cameras.end(),
            [&](const std::shared_ptr<lfs::core::Camera>& lhs,
                const std::shared_ptr<lfs::core::Camera>& rhs) {
                if (!lhs || !rhs)
                    return static_cast<bool>(lhs) < static_cast<bool>(rhs);
                const auto lhs_name = normalize_name(lhs->image_name());
                const auto rhs_name = normalize_name(rhs->image_name());
                if (lhs_name != rhs_name)
                    return lhs_name < rhs_name;
                return lhs->uid() < rhs->uid();
            });
    }

    /// Camera dataset - loads images from cameras
    /// Fraction of cameras whose image is not a JPEG (0.0 = all JPEG, 1.0 = none).
    [[nodiscard]] inline float non_jpeg_ratio(const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras) {
        if (cameras.empty())
            return 0.0f;
        const auto count = std::count_if(cameras.begin(), cameras.end(), [](const auto& cam) {
            auto ext = lfs::core::path_to_utf8(cam->image_path().extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            return ext != ".jpg" && ext != ".jpeg";
        });
        return static_cast<float>(count) / static_cast<float>(cameras.size());
    }

    class CameraDataset {
    public:
        enum class Split {
            TRAIN,
            VAL,
            ALL
        };

        CameraDataset(std::vector<std::shared_ptr<lfs::core::Camera>> cameras,
                      const DatasetConfig& config,
                      Split split = Split::ALL,
                      std::optional<std::vector<std::string>> included_images = std::nullopt)
            : cameras_(std::move(cameras)),
              config_(config),
              split_(split) {

            // Create indices based on split
            indices_.clear();
            if (included_images.has_value()) {
                for (size_t i = 0; i < cameras_.size(); ++i) {
                    if (!cameras_[i]->has_image()) {
                        continue;
                    }
                    // Simple filename matching without extension
                    auto img_name = cameras_[i]->image_name();
                    // Remove extension
                    auto dot_pos = img_name.find_last_of('.');
                    if (dot_pos != std::string::npos) {
                        img_name = img_name.substr(0, dot_pos);
                    }

                    if (std::find(included_images->begin(), included_images->end(), img_name) !=
                        included_images->end()) {
                        indices_.push_back(i);
                    }
                }
            } else {
                for (size_t i = 0; i < cameras_.size(); ++i) {
                    if (!cameras_[i]->has_image()) {
                        continue;
                    }
                    const bool is_test = (i % config.test_every) == 0;

                    if (split_ == Split::ALL || (split_ == Split::TRAIN && !is_test) ||
                        (split_ == Split::VAL && is_test)) {
                        indices_.push_back(i);
                    }
                }
            }
        }

        lfs::core::Camera* get_camera(size_t index) const {
            assert(index < indices_.size());
            return cameras_[indices_[index]].get();
        }

        size_t local_to_source(size_t index) const {
            assert(index < indices_.size());
            return indices_[index];
        }

        /// Get single example by index
        CameraExample get(size_t index) const {
            if (index >= indices_.size()) {
                throw std::out_of_range("Dataset index out of range");
            }

            const size_t camera_idx = indices_[index];
            auto& cam = cameras_[camera_idx];

            // Load image using the new LibTorch-free Camera
            lfs::core::Tensor image = cam->load_and_get_image(
                config_.resize_factor, config_.max_width, true, true,
                [this](lfs::core::ImageLoadParams params) {
                    params.input_lut = config_.input_lut;
                    return lfs::core::load_image_cached(params);
                });

            return CameraExample{
                .data = {cam.get(), std::move(image)},
                .target = lfs::core::Tensor(),
            };
        }

        /// Get batch of examples by indices
        std::vector<CameraExample> get_batch(const std::vector<size_t>& indices) const {
            std::vector<CameraExample> batch;
            batch.reserve(indices.size());
            for (size_t idx : indices) {
                batch.push_back(get(idx));
            }
            return batch;
        }

        size_t size() const { return indices_.size(); }

        const std::vector<std::shared_ptr<lfs::core::Camera>>& get_cameras() const { return cameras_; }

        Split get_split() const { return split_; }

        size_t get_num_bytes() const {
            if (cameras_.empty()) {
                return 0;
            }
            size_t total_bytes = 0;
            for (const auto& cam : cameras_) {
                if (!cam->has_image()) {
                    continue;
                }
                total_bytes +=
                    cam->get_num_bytes_from_file(config_.resize_factor, config_.max_width);
            }
            return total_bytes;
        }

        [[nodiscard]] std::optional<lfs::core::Camera*> get_camera_by_filename(
            const std::string& filename) const {
            for (const auto& cam : cameras_) {
                if (cam->image_name() == filename) {
                    return cam.get();
                }
            }
            return std::nullopt;
        }

        void set_resize_factor(int resize_factor) { config_.resize_factor = resize_factor; }
        void set_max_width(int max_width) { config_.max_width = max_width; }

        int get_resize_factor() const { return config_.resize_factor; }
        int get_max_width() const { return config_.max_width; }
        const lfs::core::SharpenParams& get_sharpen() const { return config_.sharpen; }
        const std::shared_ptr<const lfs::io::video::CubeLut>& get_input_lut() const { return config_.input_lut; }

        /// Returns fraction of non-JPEG images (0.0 = all JPEG, 1.0 = none)
        [[nodiscard]] float get_non_jpeg_ratio() const { return non_jpeg_ratio(cameras_); }

    private:
        std::vector<std::shared_ptr<lfs::core::Camera>> cameras_;
        DatasetConfig config_;
        Split split_;
        std::vector<size_t> indices_;
    };

    /// Configuration for optional mask/depth/normal loading in PipelinedDataLoader
    struct PipelinedAuxiliaryImageConfig {
        bool load_masks = false;         // Whether to load masks alongside images
        bool load_depths = false;        // Whether to load depth maps alongside images
        bool load_normals = false;       // Whether to load normal maps alongside images
        bool normal_flip_yz = false;     // Convert OpenGL-convention normal priors to OpenCV
        bool normal_world_space = false; // Convert world-space normal priors to camera space
        bool normal_srgb = false;        // Normal priors are sRGB-encoded (invert before decode)
        // Prior-world -> reconstruction-world rotation (row-major), identity unless resolved otherwise
        std::array<float, 9> normal_world_rotation{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
        std::vector<std::optional<std::array<float, 9>>> normal_rotation_by_source;
        bool invert_masks = false;   // Invert mask values (1.0 - mask)
        float mask_threshold = 0.0f; // If > 0, values >= threshold become 1.0
        lfs::core::param::MaskMode mask_mode = lfs::core::param::MaskMode::None;
        bool alpha_is_transparency = false;
        bool use_alpha_as_mask = false; // Extract alpha channel from RGBA as mask
        bool fill_masked_rgb = false;
        bool mask_keep_high_band = false;
        // Optional iteration-aligned sidecar prefetch throttling (defaults keep every step enabled).
        size_t prior_initial_iter = 0;
        size_t depth_stride = 1;
        size_t depth_end_iter = 0; // 0 = unbounded
        size_t normal_stride = 1;
        size_t normal_start_iter = 0;
        size_t normal_end_iter = 0; // 0 = unbounded
        bool skip_sidecar_cache = false;
    };

    // A depth or normal prior travels at its own size only when that size is known, the camera is not
    // undistorted and the prior holds no more pixels than the target it would be resized to; every
    // other prior is resized to the target by the pipelined loader.
    [[nodiscard]] inline bool prior_keeps_own_size(const lfs::core::Camera& cam,
                                                   const lfs::core::Camera::PriorSize prior,
                                                   const int target_width, const int target_height) {
        return !cam.is_undistort_prepared() && prior.width > 0 && prior.height > 0 &&
               target_width > 0 && target_height > 0 &&
               static_cast<int64_t>(prior.width) * prior.height <= static_cast<int64_t>(target_width) * target_height;
    }

    // Pixels the pipelined loader's slot holds for a depth or normal prior of `cam`
    // at the given target image dimensions (after resize_factor, max_width, or undistort).
    [[nodiscard]] inline size_t pipelined_prior_pixels(const lfs::core::Camera& cam,
                                                       const lfs::core::Camera::PriorSize prior,
                                                       const int target_width,
                                                       const int target_height) {
        const int width = std::max(target_width, 0);
        const int height = std::max(target_height, 0);
        return prior_keeps_own_size(cam, prior, width, height)
                   ? static_cast<size_t>(prior.width) * static_cast<size_t>(prior.height)
                   : static_cast<size_t>(width) * static_cast<size_t>(height);
    }

    // Pixels the pipelined loader's slot holds for a depth or normal prior of `cam`.
    [[nodiscard]] inline size_t pipelined_prior_pixels(const lfs::core::Camera& cam,
                                                       const lfs::core::Camera::PriorSize prior) {
        return pipelined_prior_pixels(cam, prior, cam.image_width(), cam.image_height());
    }

    // Transient GPU peak while decoding a full-resolution prior before downscaling
    // to the target dimensions. Returns 0 when the prior is not downscaled.
    [[nodiscard]] inline size_t pipelined_prior_downscale_decode_bytes(
        const lfs::core::Camera& cam,
        const lfs::core::Camera::PriorSize prior,
        const int target_width,
        const int target_height,
        const bool is_normal,
        const bool is_float_source = false) {
        if (prior_keeps_own_size(cam, prior, target_width, target_height)) {
            return 0;
        }
        const size_t out_pixels = pipelined_prior_pixels(cam, prior, target_width, target_height);
        size_t src_pixels = 0;
        if (prior.width > 0 && prior.height > 0) {
            src_pixels = lfs::core::saturating_multiply(
                static_cast<size_t>(prior.width), static_cast<size_t>(prior.height));
        } else {
            const size_t src_w = cam.is_undistort_prepared()
                                     ? static_cast<size_t>(std::max({cam.undistort_params().src_width,
                                                                     cam.camera_width(), cam.image_width()}))
                                     : static_cast<size_t>(std::max(cam.camera_width(), cam.image_width()));
            const size_t src_h = cam.is_undistort_prepared()
                                     ? static_cast<size_t>(std::max({cam.undistort_params().src_height,
                                                                     cam.camera_height(), cam.image_height()}))
                                     : static_cast<size_t>(std::max(cam.camera_height(), cam.image_height()));
            src_pixels = lfs::core::saturating_multiply(src_w, src_h);
        }
        if (src_pixels <= out_pixels) {
            return 0;
        }
        if (is_normal) {
            // Cold normal downscale holds full-res upload staging (up to 6 B/px for 16-bit,
            // 12 B/px for float TIFF) beside full-res float32 CHW (12 B/px), then full-res
            // CHW beside resized float32 CHW (12 B/out-px).
            const size_t convert_bpp = size_t{12} + (is_float_source ? size_t{12} : size_t{6});
            return std::max(
                lfs::core::saturating_multiply(src_pixels, convert_bpp),
                lfs::core::saturating_add(
                    lfs::core::saturating_multiply(src_pixels, size_t{12}),
                    lfs::core::saturating_multiply(out_pixels, size_t{12})));
        }
        // Cold depth downscale holds full-res uint16 staging + float32 (6 B/src-px)
        // or full-res float32 beside resized float32 output (4 B/src-px + 4 B/out-px).
        return std::max(
            lfs::core::saturating_multiply(src_pixels, size_t{6}),
            lfs::core::saturating_add(
                lfs::core::saturating_multiply(src_pixels, sizeof(float)),
                lfs::core::saturating_multiply(out_pixels, sizeof(float))));
    }

    // Compact 8-bit JPEG datasets decode fast enough on CPU threads without
    // holding the ~45 MiB GPU nvImageCodec decoder context and ring buffers.
    // Keep GPU decode for high-res (>2.5 MP) source files, 16-bit color,
    // sidecar-cached runs, sharpened or LUT-converted runs, or cameras requiring
    // undistortion (the CPU path bypasses the processed-image blob cache, so
    // that work would otherwise re-run on every visit).
    inline constexpr size_t GPU_JPEG_DECODE_MIN_PIXELS = 2'500'000;

    [[nodiscard]] inline bool dataset_wants_gpu_jpeg_decode(
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
        const bool use_16bit_color,
        const bool uses_sidecars,
        const bool undistort = false,
        const bool filtered = false) {
        if (use_16bit_color || uses_sidecars || filtered || cameras.empty()) {
            return true;
        }
        size_t max_pixels = 0;
        for (const auto& cam : cameras) {
            if (!cam) {
                continue;
            }
            if (cam->is_undistort_prepared() || (undistort && cam->has_distortion())) {
                return true;
            }
            // Prefer calibration/source dimensions over image_width()/image_height(),
            // which are overwritten with resized output dimensions during training and
            // persisted in project files.
            const int w = cam->camera_width() > 0 ? cam->camera_width() : cam->image_width();
            const int h = cam->camera_height() > 0 ? cam->camera_height() : cam->image_height();
            if (w > 0 && h > 0) {
                max_pixels = std::max(
                    max_pixels,
                    lfs::core::saturating_multiply(static_cast<size_t>(w), static_cast<size_t>(h)));
            }
        }
        return max_pixels == 0 || max_pixels > GPU_JPEG_DECODE_MIN_PIXELS;
    }

    // Pipelined DataLoader with GPU batch JPEG decoding
    template <typename Sampler>
    class PipelinedDataLoader {
    public:
        using BatchType = std::vector<CameraExample>;

        PipelinedDataLoader(std::shared_ptr<CameraDataset> dataset,
                            Sampler sampler,
                            lfs::io::PipelinedLoaderConfig config = {},
                            PipelinedAuxiliaryImageConfig aux_config = {})
            : dataset_(dataset),
              sampler_(std::move(sampler)),
              config_(config),
              aux_config_(aux_config),
              shutdown_(false) {

            // Estimate compressed derived working set from calibrated grids without opening any images:
            // ~0.5 B/px for 8-bit JPEG RGB, ~2 B/px for 16-bit lossless J2K RGB and normals.
            for (const auto& cam : dataset_->get_cameras()) {
                if (!cam || !cam->is_undistort_prepared())
                    continue;
                const auto grid = lfs::core::compute_undistort_grid(cam->undistort_params(), dataset_->get_resize_factor(), dataset_->get_max_width());
                const size_t pixels = size_t(grid.width) * grid.height;
                const size_t rgb_bytes = config_.use_16bit_color ? pixels * 2 : (pixels + 1) / 2;
                const size_t normal_bytes = aux_config_.load_normals ? pixels * 2 : 0;
                config_.derived_working_set_bytes += rgb_bytes + normal_bytes + 64;
            }
            loader_ = std::make_shared<lfs::io::PipelinedImageLoader>(config_);
            // Start with the bounded prefetch window. The loader prepares and
            // caches each image on first use; scanning the entire dataset here
            // delays the first training step in proportion to dataset size.
            prefetch_next_batch();
        }

        ~PipelinedDataLoader() {
            shutdown();
        }

        PipelinedDataLoader(const PipelinedDataLoader&) = delete;
        PipelinedDataLoader& operator=(const PipelinedDataLoader&) = delete;

        std::optional<CameraExample> next() {
            if (shutdown_)
                return std::nullopt;
            if (deferred_prefetch_error_)
                std::rethrow_exception(std::exchange(deferred_prefetch_error_, nullptr));
            prefetch_next_batch();

            try {
                // Decode workers complete asynchronously and may finish out of
                // sequence_id order. Hold early arrivals in reorder_buffer_ so
                // training always observes the exact seeded sampler sequence.
                lfs::io::ReadyImage ready;
                while (true) {
                    if (auto buf_it = reorder_buffer_.find(next_expected_sequence_id_);
                        buf_it != reorder_buffer_.end()) {
                        ready = std::move(buf_it->second);
                        reorder_buffer_.erase(buf_it);
                        break;
                    }
                    if (sequence_to_camera_.empty()) {
                        return std::nullopt;
                    }
                    auto arrived = loader_->get();
                    if (arrived.sequence_id == next_expected_sequence_id_) {
                        ready = std::move(arrived);
                        break;
                    }
                    if (!sequence_to_camera_.contains(arrived.sequence_id)) {
                        lfs::io::PipelinedImageLoader::release_ready_image(arrived);
                        LOG_ERROR("[PipelinedDataLoader] Unknown sequence_id: {}", arrived.sequence_id);
                        return std::nullopt;
                    }
                    reorder_buffer_.emplace(arrived.sequence_id, std::move(arrived));
                }
                ++next_expected_sequence_id_;

                const auto it = sequence_to_camera_.find(ready.sequence_id);
                if (it == sequence_to_camera_.end()) {
                    lfs::io::PipelinedImageLoader::release_ready_image(ready);
                    LOG_ERROR("[PipelinedDataLoader] Unknown sequence_id: {}", ready.sequence_id);
                    return std::nullopt;
                }
                const PendingRequestMeta pending_meta = it->second;
                const size_t camera_idx = pending_meta.camera_idx;
                sequence_to_camera_.erase(it);

                auto& cam = dataset_->get_cameras()[camera_idx];
                const auto shape = ready.tensor.shape();
                cam->set_image_dimensions(static_cast<int>(shape[2]), static_cast<int>(shape[1]));

                CameraExample example{
                    .data = {cam.get(), std::move(ready.tensor)},
                    .camera_batch_size = pending_meta.camera_batch_size,
                    .target = lfs::core::Tensor(),
                    .depth_ready_event = ready.depth_ready_event,
                    .normal_ready_event = ready.normal_ready_event,
                };
                example.decoded_frame_keepalive = std::make_shared<
                    std::vector<std::shared_ptr<void>>>(std::move(ready.decoded_frame_leases));
                example.prior_target_width = ready.prior_target_width;
                example.prior_target_height = ready.prior_target_height;
                example.prior_step_hint = pending_meta.prior_step_hint;
                ready.depth_ready_event = nullptr;
                ready.normal_ready_event = nullptr;

                // Attach mask if present
                if (ready.mask && ready.mask->is_valid()) {
                    example.mask = std::move(*ready.mask);
                    example.mask_revision = pending_meta.mask_revision;
                } else if (aux_config_.load_masks && cam->has_in_memory_mask()) {
                    // Direct-scene plugins attach masks as in-memory tensors
                    // via Camera::set_mask_tensor. Keep only the raw source on the camera.
                    const std::uint64_t sync_mask_rev = lfs::core::Camera::global_mask_revision();
                    const bool binarize = binarizes_mask(aux_config_.mask_mode, aux_config_.mask_threshold);
                    auto m = cam->read_mask_prior(
                        dataset_->get_resize_factor(),
                        dataset_->get_max_width(),
                        training_inverts_masks(aux_config_.mask_mode, aux_config_.invert_masks),
                        aux_config_.mask_threshold,
                        binarize,
                        true,
                        mask_sampling_for(aux_config_.mask_mode));
                    if (m.is_valid()) {
                        example.mask = std::move(m);
                        example.mask_revision = sync_mask_rev;
                    }
                }
                if (ready.depth && ready.depth->is_valid()) {
                    example.depth = std::move(*ready.depth);
                    example.depth_own_size = ready.depth_own_size;
                } else if (!ready.depth_failed && pending_meta.requested_depth && aux_config_.load_depths &&
                           cam->has_depth()) {
                    auto depth = cam->read_depth_prior(
                        dataset_->get_resize_factor(),
                        dataset_->get_max_width());
                    if (depth.is_valid()) {
                        example.depth = std::move(depth);
                    }
                }
                example.normal_failed = ready.normal_failed;
                if (ready.normal && ready.normal->is_valid()) {
                    example.normal = std::move(*ready.normal);
                    example.normal_own_size = ready.normal_own_size;
                }

                // Refill the freed position now, so the next image loads while this one trains.
                // A request that fails here is reported by the next call; this example is complete.
                try {
                    prefetch_next_batch();
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): deferred to next() via std::rethrow_exception
                    deferred_prefetch_error_ = std::current_exception();
                }
                return example;
            } catch (const std::exception& e) {
                LOG_ERROR("[PipelinedDataLoader] Error: {}", e.what());
                return std::nullopt;
            }
        }

        void reset() {
            deferred_prefetch_error_ = nullptr;
            clear_reorder_buffer();
            loader_->clear();
            sampler_.reset();
            sequence_to_camera_.clear();
            prefetch_group_.clear();
            prefetch_group_index_ = 0;
            next_sequence_id_ = 0;
            next_expected_sequence_id_ = 0;
            total_prefetched_ = 0;
            prefetch_next_batch();
        }

        // Restarts sampling from `sampler`. Queued requests are dropped, but the
        // loader and its decoded image cache stay warm.
        void restart(Sampler sampler) {
            deferred_prefetch_error_ = nullptr;
            clear_reorder_buffer();
            loader_->clear();
            sampler_ = std::move(sampler);
            sequence_to_camera_.clear();
            prefetch_group_.clear();
            prefetch_group_index_ = 0;
            next_expected_sequence_id_ = next_sequence_id_;
            prefetch_next_batch();
        }

        void shutdown() {
            if (shutdown_)
                return;
            shutdown_ = true;
            clear_reorder_buffer();
            sequence_to_camera_.clear();
            loader_->shutdown();
        }

        auto get_stats() const { return loader_->get_stats(); }

        void observe_training_iteration(const double train_ms,
                                        const double dl_wait_ms,
                                        const std::size_t iter) {
            loader_->observe_training_iteration(
                train_ms, dl_wait_ms, iter, sequence_to_camera_.size());
        }

        lfs::io::PipelinedImageLoader* get_loader() const { return loader_.get(); }
        std::shared_ptr<lfs::io::PipelinedImageLoader> get_loader_shared() const { return loader_; }

    private:
        lfs::io::ImageRequest make_request(const size_t camera_idx,
                                           const size_t seq_id,
                                           const size_t approx_iter,
                                           std::optional<bool>& prior_step_hint_out) const {
            auto& cam = dataset_->get_cameras()[camera_idx];
            lfs::io::ImageRequest request;
            request.sequence_id = seq_id;
            request.path = cam->image_path();
            request.params.resize_factor = dataset_->get_resize_factor();
            request.params.max_width = dataset_->get_max_width();
            request.params.output_uint8 = !config_.use_16bit_color;
            request.params.sharpen = dataset_->get_sharpen();
            request.params.input_lut = dataset_->get_input_lut();
            if (!cam->image_size_loaded() ||
                (dataset_->get_max_width() > 0 &&
                 (cam->image_height() > dataset_->get_max_width() ||
                  cam->image_width() > dataset_->get_max_width()))) {
                cam->load_image_size(dataset_->get_resize_factor(), dataset_->get_max_width());
            }
            request.aux_target_width = cam->image_width();
            request.aux_target_height = cam->image_height();
            if (cam->is_undistort_prepared()) {
                request.undistort = &cam->undistort_params();
                request.params.undistort = request.undistort;
            }

            request.fill_masked_rgb = aux_config_.fill_masked_rgb;
            request.mask_keep_high_band = aux_config_.mask_keep_high_band;
            const bool binarize = binarizes_mask(aux_config_.mask_mode, aux_config_.mask_threshold);
            const auto mask_sampling = mask_sampling_for(aux_config_.mask_mode);
            const bool invert_masks =
                training_inverts_masks(aux_config_.mask_mode, aux_config_.invert_masks);
            const float mask_threshold = binarize ? aux_config_.mask_threshold : 0.0f;
            if (aux_config_.load_masks && cam->has_in_memory_mask()) {
                request.rgb_mask = cam->raw_mask_tensor();
                request.rgb_mask_revision = cam->mask_revision();
                request.extra_mask_paths = cam->extra_mask_paths();
                request.mask_params = {
                    .invert = invert_masks,
                    .threshold = mask_threshold,
                    .sampling = mask_sampling,
                };
            } else if (aux_config_.load_masks && cam->has_mask()) {
                const auto all_masks = cam->all_mask_paths();
                if (!all_masks.empty()) {
                    request.mask_path = all_masks.front();
                    if (all_masks.size() > 1)
                        request.extra_mask_paths.assign(all_masks.begin() + 1, all_masks.end());
                    request.mask_params.invert = invert_masks;
                    request.mask_params.threshold = mask_threshold;
                    request.mask_params.sampling = mask_sampling;
                }
            } else if (aux_config_.use_alpha_as_mask && cam->has_alpha()) {
                request.extract_alpha_as_mask = true;
                request.alpha_is_transparency = aux_config_.alpha_is_transparency;
                request.alpha_mask_params.invert = invert_masks;
                request.alpha_mask_params.threshold = mask_threshold;
                request.alpha_mask_params.sampling = mask_sampling;
            }
            const size_t prior_stride = std::max(aux_config_.depth_stride, aux_config_.normal_stride);
            const bool prior_step_selected =
                (prior_stride <= 1) || ((approx_iter % prior_stride) == 0);
            prior_step_hint_out =
                (prior_stride > 1) ? std::optional<bool>(prior_step_selected) : std::nullopt;
            const bool want_depth_this_step =
                aux_config_.load_depths && prior_step_selected &&
                (aux_config_.depth_end_iter == 0 || approx_iter < aux_config_.depth_end_iter);
            const bool want_normal_this_step =
                aux_config_.load_normals && prior_step_selected &&
                approx_iter >= aux_config_.normal_start_iter &&
                (aux_config_.normal_end_iter == 0 || approx_iter < aux_config_.normal_end_iter);
            if (want_depth_this_step && cam->has_depth()) {
                request.depth_path = cam->depth_path();
                request.depth_own_size = prior_keeps_own_size(*cam, cam->depth_prior_size(),
                                                              request.aux_target_width, request.aux_target_height);
                request.skip_sidecar_cache = aux_config_.skip_sidecar_cache;
            }
            if (want_normal_this_step && cam->has_normal()) {
                request.normal_path = cam->normal_path();
                request.normal_own_size = prior_keeps_own_size(*cam, cam->normal_prior_size(),
                                                               request.aux_target_width, request.aux_target_height);
                request.skip_sidecar_cache = aux_config_.skip_sidecar_cache;
                request.normal_flip_yz = aux_config_.normal_flip_yz;
                request.normal_srgb = aux_config_.normal_srgb;
                const auto rotation = camera_idx < aux_config_.normal_rotation_by_source.size()
                                          ? aux_config_.normal_rotation_by_source[camera_idx]
                                          : normal_prior_rotation(*cam, aux_config_.normal_world_space,
                                                                  aux_config_.normal_world_rotation);
                if (rotation) {
                    request.normal_transform_world_to_camera = true;
                    request.normal_world_to_camera = *rotation;
                }
            }
            return request;
        }

        void clear_reorder_buffer() {
            for (auto& [seq_id, ready] : reorder_buffer_) {
                (void)seq_id;
                lfs::io::PipelinedImageLoader::release_ready_image(ready);
            }
            reorder_buffer_.clear();
        }

        void prefetch_next_batch() {
            // Bound total outstanding requests (in-loader + reorder_buffer_) to
            // adaptive_prefetch_target() so decoded frame ring leases stay bounded.
            while (sequence_to_camera_.size() < loader_->adaptive_prefetch_target()) {
                if (prefetch_group_index_ == prefetch_group_.size()) {
                    // Keep each synchronized group isolated while respecting the slot budget.
                    if (sampler_.grouped() && !sequence_to_camera_.empty())
                        break;
                    auto indices = sampler_.next(1);
                    if (!indices || indices->empty())
                        break;
                    prefetch_group_ = std::move(*indices);
                    prefetch_group_index_ = 0;
                }

                const size_t local_idx = prefetch_group_[prefetch_group_index_++];
                const size_t camera_idx = dataset_->local_to_source(local_idx);
                const size_t seq_id = next_sequence_id_++;
                const size_t approx_iter = aux_config_.prior_initial_iter + (++total_prefetched_);
                const std::uint64_t req_mask_revision = lfs::core::Camera::global_mask_revision();
                std::optional<bool> prior_step_hint;
                auto request = make_request(camera_idx, seq_id, approx_iter, prior_step_hint);
                sequence_to_camera_[seq_id] = PendingRequestMeta{
                    .camera_idx = camera_idx,
                    .camera_batch_size = prefetch_group_.size(),
                    .requested_depth = request.depth_path.has_value(),
                    .prior_step_hint = prior_step_hint,
                    .mask_revision = req_mask_revision,
                };
                loader_->prefetch({request});
            }
        }

        struct PendingRequestMeta {
            size_t camera_idx = 0;
            size_t camera_batch_size = 1;
            bool requested_depth = false;
            std::optional<bool> prior_step_hint = std::nullopt;
            std::uint64_t mask_revision = 0;
        };

        std::shared_ptr<CameraDataset> dataset_;
        Sampler sampler_;
        std::vector<size_t> prefetch_group_;
        size_t prefetch_group_index_ = 0;
        lfs::io::PipelinedLoaderConfig config_;
        PipelinedAuxiliaryImageConfig aux_config_;
        std::shared_ptr<lfs::io::PipelinedImageLoader> loader_;

        std::unordered_map<size_t, PendingRequestMeta> sequence_to_camera_;
        std::unordered_map<size_t, lfs::io::ReadyImage> reorder_buffer_;
        size_t next_sequence_id_ = 0;
        size_t next_expected_sequence_id_ = 0;
        size_t total_prefetched_ = 0;
        std::exception_ptr deferred_prefetch_error_;

        bool shutdown_ = false;
    };

    // For each drawn dataset index (every index when `drawn` is empty), how many of the drawn views
    // show the same photograph: 1 unless the photograph is split into several views.
    inline std::vector<size_t> photograph_view_counts(const CameraDataset& dataset, std::span<const size_t> drawn = {}) {
        const size_t n = drawn.empty() ? dataset.size() : drawn.size();
        const auto split_view = [&](const size_t k) -> const lfs::core::Camera* {
            const auto* c = dataset.get_camera(drawn.empty() ? k : drawn[k]);
            return c->is_undistort_prepared() && is_view(c->undistort_params()) ? c : nullptr;
        };
        std::unordered_map<int, size_t> per_photograph;
        for (size_t k = 0; k < n; ++k) {
            if (const auto* view = split_view(k))
                ++per_photograph[view->photograph_uid()];
        }
        std::vector<size_t> counts(n, 1);
        for (size_t k = 0; k < n; ++k) {
            if (const auto* view = split_view(k))
                counts[k] = per_photograph.at(view->photograph_uid());
        }
        return counts;
    }

    // Preserve order when all photographs have equal view counts. In a mixed
    // epoch, give every photograph the same number of draws and each
    // chart of that photograph an equal share of its draws. A non-empty
    // `drawn` lists the only dataset indices to draw, and the charts of a
    // photograph share its draws among those.
    inline InfiniteRandomSampler photograph_sampler(const CameraDataset& dataset, std::optional<uint64_t> seed, size_t offset,
                                                    std::span<const size_t> drawn = {}) {
        std::vector<size_t> every;
        if (drawn.empty()) {
            every.resize(dataset.size());
            std::iota(every.begin(), every.end(), size_t{0});
            drawn = every;
        }
        const bool all = drawn.size() == dataset.size();
        const auto counts = photograph_view_counts(dataset, drawn);
        size_t draws = 1;
        bool mixed = false;
        for (const size_t count : counts) {
            mixed |= count != counts.front();
            draws = std::lcm(draws, count);
        }
        if (!mixed && all)
            return InfiniteRandomSampler(dataset.size(), seed, offset);
        std::vector<size_t> mapping;
        for (size_t k = 0; k < drawn.size(); ++k)
            mapping.insert(mapping.end(), draws / counts[k], drawn[k]);
        return InfiniteRandomSampler(std::move(mapping), seed, offset);
    }

    inline auto create_infinite_pipelined_dataloader(std::shared_ptr<CameraDataset> dataset,
                                                     lfs::io::PipelinedLoaderConfig config = {},
                                                     PipelinedAuxiliaryImageConfig aux_config = {},
                                                     std::optional<std::uint64_t> sampler_seed = std::nullopt,
                                                     size_t sampler_offset = 0,
                                                     std::shared_ptr<const std::vector<std::vector<size_t>>> groups = {},
                                                     std::span<const size_t> drawn = {}) {
        return std::make_unique<PipelinedDataLoader<InfiniteRandomSampler>>(
            dataset,
            groups ? InfiniteRandomSampler(std::move(groups), sampler_seed, sampler_offset)
                   : photograph_sampler(*dataset, sampler_seed, sampler_offset, drawn),
            config,
            aux_config);
    }

} // namespace lfs::training
