/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/tensor.hpp"
#include "core/tensor_upload.hpp"
#include "io/cache_image_loader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::io {

    class NvCodecImageLoader;

    namespace config {
        constexpr size_t DEFAULT_BATCH_SIZE = 8;
        constexpr size_t DEFAULT_PREFETCH_COUNT = 8;
        constexpr size_t DEFAULT_OUTPUT_QUEUE_SIZE = 4;
        constexpr size_t DEFAULT_IO_THREADS = 2;
        constexpr size_t DEFAULT_COLD_THREADS = 2;
        constexpr size_t DEFAULT_MAX_CACHE_BYTES = 0;
        constexpr size_t DEFAULT_MAX_DECODED_CACHE_BYTES = 0;
        constexpr int DEFAULT_JPEG_QUALITY = 95;
        constexpr size_t DEFAULT_MAX_SPILL_BYTES = size_t{16} << 30;
        constexpr std::uintmax_t DEFAULT_MIN_SPILL_FREE_BYTES = std::uintmax_t{20} << 30;
        constexpr int DEFAULT_BATCH_TIMEOUT_MS = 3;
        constexpr int DEFAULT_OUTPUT_TIMEOUT_MS = 50;
    } // namespace config

    // Sidecar completion policy and tallying — see .codex_tmp/error-architecture-analysis.md
    // Section 7.3 (frozen) and .codex_tmp/phase-4b-loader-ledger-spec.md Section 0 for the
    // reasoning behind every choice not shown in that pseudocode.
    enum class SidecarPolicy : std::uint8_t { Required,
                                              WarnAndContinue };
    enum class SidecarKind : std::uint8_t { Mask,
                                            Depth,
                                            Normal };

    struct SidecarCount {
        std::uint64_t requested = 0;
        std::uint64_t delivered = 0;
        std::uint64_t failed = 0;
    };

    struct SidecarTally {
        SidecarCount mask;
        SidecarCount depth;
        SidecarCount normal;
    };

    constexpr size_t DECODE_FRAME_RING_CAPACITY = 14;

    struct PipelinedLoaderConfig {
        // Tensor backend of the run, fixed for the loader's lifetime. Only CUDA
        // uses nvImageCodec and CUDA queues; other backends decode on the host
        // and convert with general tensor operations.
        lfs::core::GpuBackend backend = lfs::core::GpuBackend::CUDA;
        size_t jpeg_batch_size = config::DEFAULT_BATCH_SIZE;
        size_t prefetch_count = config::DEFAULT_PREFETCH_COUNT;
        size_t output_queue_size = config::DEFAULT_OUTPUT_QUEUE_SIZE;
        // Maximum number of reusable decoded RGB frame slots. Zero keeps the
        // historical 14-slot limit; training normally narrows this to the
        // tuned prefetch target plus headroom. The adaptive target may grow
        // into all but two slots (one held by training and one in handoff).
        size_t decode_frame_ring_capacity = DECODE_FRAME_RING_CAPACITY;
        size_t decoder_pool_size = config::DEFAULT_BATCH_SIZE;
        size_t io_threads = config::DEFAULT_IO_THREADS;
        size_t cold_process_threads = config::DEFAULT_COLD_THREADS;
        size_t max_cache_bytes = config::DEFAULT_MAX_CACHE_BYTES;
        // Estimated bytes for all derived RGB and normal tensors in this run.
        size_t derived_working_set_bytes = 0;
        // Sources too slow to decode on every visit (camera RAW): keep processed images cached,
        // spilling to disk, even when they exceed the RAM budget.
        bool slow_source_decode = false;
        int cache_jpeg_quality = config::DEFAULT_JPEG_QUALITY;
        // Maximum total size of on-disk run-spill blobs (0 = unbounded, still bounded by min_spill_free_bytes).
        size_t max_spill_bytes = config::DEFAULT_MAX_SPILL_BYTES;
        // A run spill never takes its volume below this much free space; an image it cannot spill is decoded again.
        std::uintmax_t min_spill_free_bytes = config::DEFAULT_MIN_SPILL_FREE_BYTES;
        std::chrono::milliseconds batch_collect_timeout{config::DEFAULT_BATCH_TIMEOUT_MS};
        std::chrono::milliseconds output_wait_timeout{config::DEFAULT_OUTPUT_TIMEOUT_MS};
        bool use_16bit_color = false;
        // Disable nvImageCodec GPU decode on compact <=2.5MP datasets where CPU
        // libjpeg-turbo outpaces training and avoids ~40 MiB GPU codec VRAM.
        bool use_gpu_jpeg_decode = true;

        // Default preserves today's unconditional "skip and continue" behavior
        // for every optional sidecar. Required fails the whole camera
        // completion instead of delivering a degraded ReadyImage.
        SidecarPolicy mask_policy = SidecarPolicy::WarnAndContinue;
        SidecarPolicy depth_policy = SidecarPolicy::WarnAndContinue;
        SidecarPolicy normal_policy = SidecarPolicy::WarnAndContinue;

        // Maximum host RAM for decoded uint8 CHW frames (0 = auto-sized within the host
        // RAM cache budget and earlyoom-safe headroom). Set > 0 to enforce an explicit cap.
        size_t max_decoded_cache_bytes = config::DEFAULT_MAX_DECODED_CACHE_BYTES;
        // Keep decoded uint8 CHW frames in host RAM, up to the cap, so that later epochs
        // upload them instead of decoding again.
        bool enable_decoded_u8_cache = true;
    };

    /**
     * @brief Parameters for mask processing
     */
    struct MaskParams {
        bool invert = false;    // Invert mask values (1.0 - mask)
        float threshold = 0.0f; // Binary threshold: >= threshold → 1.0, else → 0.0
        lfs::core::MaskSampling sampling = lfs::core::MaskSampling::Continuous;
    };

    struct ImageRequest {
        size_t sequence_id;
        std::uint64_t loader_generation = 0; // internal reset-generation tag
        std::filesystem::path path;
        LoadParams params;
        // Optional mask to load alongside the image
        std::optional<std::filesystem::path> mask_path;
        // Optional static per-camera masks combined additively (pixel-wise min) with mask_path / rgb_mask.
        std::vector<std::filesystem::path> extra_mask_paths;
        // Optional depth map to load alongside the image
        std::optional<std::filesystem::path> depth_path;
        // Optional normal map to load alongside the image
        std::optional<std::filesystem::path> normal_path;
        // Convert the normal prior from OpenGL to OpenCV camera convention
        // (dataset-level decision made by the trainer's startup probe)
        bool normal_flip_yz = false;
        // Invert the sRGB display transform before the v = n*0.5+0.5 decode
        bool normal_srgb = false;
        bool normal_transform_world_to_camera = false;
        std::array<float, 9> normal_world_to_camera{};
        int aux_target_width = 0;
        int aux_target_height = 0;
        // The depth or normal prior travels at its file's size and the consumer
        // fits it to aux_target_* (lfs::core::fit_depth_prior / fit_normal_prior);
        // otherwise the loader resizes it to aux_target_*. Undistorted requests
        // always resize.
        bool depth_own_size = false;
        bool normal_own_size = false;
        // Skip encoding/caching depth and normal sidecars when expected visits per view are <= 1.
        bool skip_sidecar_cache = false;
        MaskParams mask_params;
        bool extract_alpha_as_mask = false;
        bool alpha_is_transparency = false;
        MaskParams alpha_mask_params;
        bool fill_masked_rgb = true;
        bool mask_keep_high_band = false;
        std::optional<lfs::core::Tensor> rgb_mask;
        std::uint64_t rgb_mask_revision = 0;
        const lfs::core::UndistortParams* undistort = nullptr;
    };

    struct ReadyImage {
        size_t sequence_id;
        lfs::core::Tensor tensor; // Image tensor [C,H,W], float32
        // Optional mask [H,W], float32; the CUDA decoder delivers uint8 {0,1} when a threshold is set.
        std::optional<lfs::core::Tensor> mask;
        std::optional<lfs::core::TensorFence> image_ready = {};
        std::optional<lfs::core::TensorFence> mask_ready = {};
        // Depth and normals arrive at the request's aux_target_* size, or at their
        // file's size when depth_own_size / normal_own_size below is set.
        std::optional<lfs::core::Tensor> depth;  // Optional depth [H,W], float32
        std::optional<lfs::core::Tensor> normal; // Optional normals [3,H,W], float32 in [-1,1]
        // Depth and normal record readiness on different worker queues, so
        // each carries its own fence; consumers must wait on both.
        std::optional<lfs::core::TensorFence> depth_ready = {};
        std::optional<lfs::core::TensorFence> normal_ready = {};
        std::vector<std::shared_ptr<void>> decoded_frame_leases;
        std::string error; // Non-empty for a failed primary image request
        // The request's aux_target_* (0 when unset), which own-size priors are fitted to.
        int prior_target_width = 0;
        int prior_target_height = 0;
        bool depth_own_size = false;
        bool normal_own_size = false;
        bool depth_failed = false;
        bool normal_failed = false;
    };

    // Terminal, exactly-once outcome for one accepted prefetch() sequence.
    // `outcome` owns the real ReadyImage on success and this sequence's typed
    // failure (including shutdown cancellation) otherwise.
    struct LoaderCompletion {
        std::uint64_t sequence;
        lfs::Result<ReadyImage> outcome;
        SidecarTally sidecars;
    };

    /// Holds the GPU image decoders that loaders with this decoder pool size share, created up front so
    /// the first loader's first batch does not wait for decoder setup.
    class LFS_IO_API ImageDecoderWarmup {
    public:
        explicit ImageDecoderWarmup(size_t decoder_pool_size);
        ~ImageDecoderWarmup();

        ImageDecoderWarmup(const ImageDecoderWarmup&) = delete;
        ImageDecoderWarmup& operator=(const ImageDecoderWarmup&) = delete;

    private:
        size_t decoder_pool_size_ = 0;
        bool retained_ = false;
    };

    class LFS_IO_API PipelinedImageLoader {
    public:
        struct GpuMemoryStats {
            size_t output_image_bytes = 0;
            size_t output_mask_bytes = 0;
            size_t output_depth_bytes = 0;
            size_t output_normal_bytes = 0;
            size_t pending_image_bytes = 0;
            size_t pending_mask_bytes = 0;
            size_t pending_depth_bytes = 0;
            size_t pending_normal_bytes = 0;

            [[nodiscard]] size_t total_bytes() const {
                return output_image_bytes + output_mask_bytes + output_depth_bytes + output_normal_bytes +
                       pending_image_bytes + pending_mask_bytes + pending_depth_bytes + pending_normal_bytes;
            }
        };

        struct CacheStats {
            // Legacy names for the shared compressed-blob tier, including
            // JPEG, JPEG 2000 and EXR. RAM bytes count vector capacity;
            // spill bytes count the encoded payload stored on disk.
            size_t jpeg_cache_entries = 0;
            size_t jpeg_cache_bytes = 0;
            size_t spill_cache_entries = 0;
            size_t spill_cache_bytes = 0;
            size_t hot_path_hits = 0;
            size_t cold_path_misses = 0;
            size_t gpu_batch_decodes = 0;
            size_t total_images_loaded = 0;
            double file_read_time_ms = 0;
            double cache_lookup_time_ms = 0;
            double gpu_decode_time_ms = 0;
            double cold_process_time_ms = 0;
            size_t total_bytes_read = 0;
            size_t total_decode_calls = 0;
            size_t cpu_decode_calls = 0;
            // Mask loading stats
            size_t masks_loaded = 0;
            size_t mask_cache_hits = 0;
            size_t mask_cache_misses = 0;
            size_t depths_loaded = 0;
            size_t normals_loaded = 0;
            // Pending pairs (for leak detection)
            size_t pending_pairs_count = 0;
            // Queue sizes (for monitoring pipeline state)
            size_t prefetch_queue_size = 0;
            size_t hot_queue_size = 0;
            size_t cold_queue_size = 0;
            size_t output_queue_size = 0;
            size_t output_image_bytes = 0;
            size_t output_mask_bytes = 0;
            size_t output_depth_bytes = 0;
            size_t output_normal_bytes = 0;
            size_t pending_image_bytes = 0;
            size_t pending_mask_bytes = 0;
            size_t pending_depth_bytes = 0;
            size_t pending_normal_bytes = 0;
            SidecarTally aggregate_sidecar_tally;
            std::uint64_t accepted_sequences = 0;
            std::uint64_t succeeded_sequences = 0;
            std::uint64_t cancelled_sequences = 0;
            std::uint64_t failed_sequences = 0;
            // Decoded uint8 CHW host-RAM cache stats
            size_t decoded_u8_cache_entries = 0;
            size_t decoded_u8_cache_bytes = 0;
            size_t decoded_u8_cache_hits = 0;
            size_t decoded_u8_cache_misses = 0;
            size_t decoded_u8_cache_evictions = 0;
            size_t decoded_u8_cache_bypasses = 0;
            size_t decoded_u8_cache_cap_bytes = 0;
            size_t gpu_jpeg_batch_decodes = 0;
        };

        explicit PipelinedImageLoader(PipelinedLoaderConfig config = {});
        ~PipelinedImageLoader();

        PipelinedImageLoader(const PipelinedImageLoader&) = delete;
        PipelinedImageLoader& operator=(const PipelinedImageLoader&) = delete;

        void prefetch(const std::vector<ImageRequest>& requests);
        void prefetch(size_t sequence_id, const std::filesystem::path& path, const LoadParams& params);

        ReadyImage get();
        std::optional<ReadyImage> try_get_for(std::chrono::milliseconds timeout);

        [[nodiscard]] lfs::Result<LoaderCompletion> get_completion();
        [[nodiscard]] std::optional<LoaderCompletion> try_get_completion_for(
            std::chrono::milliseconds timeout);

        // True when images for `backend` decode on the GPU (nvImageCodec) rather
        // than on CPU worker threads.
        [[nodiscard]] static bool decodes_on_gpu(lfs::core::GpuBackend backend);

        // True when the loader for `backend` can sharpen training images (LoadParams::sharpen).
        // Only the CUDA loader has the sharpening kernels.
        [[nodiscard]] static bool supports_sharpening(lfs::core::GpuBackend backend);

        // The JPEG decoder images for `backend` use, for run records.
        [[nodiscard]] static std::string_view jpeg_decoder(lfs::core::GpuBackend backend);

        lfs::core::Tensor load_image_immediate(
            const std::filesystem::path& path, const LoadParams& params);
        // Decodes `path` on a CPU thread for the next load_image_immediate with these parameters, so that call only
        // uploads it. One image waits in host memory; nothing is allocated on the device ahead of that call.
        void decode_ahead(const std::filesystem::path& path, const LoadParams& params);

        static void release_ready_image(ReadyImage& image);

        size_t ready_count() const;
        size_t in_flight_count() const;
        void observe_training_iteration(double train_ms,
                                        double dl_wait_ms,
                                        std::size_t iter,
                                        std::size_t outstanding = 0);
        void record_decode_latency(double decode_ms);
        [[nodiscard]] size_t adaptive_prefetch_target() const;
        void clear();
        void reclaim_idle_decoded_frames();
        // Moves least recently used cached images from RAM to the run spill until at
        // least `bytes` are released or none remain; returns the bytes released.
        size_t release_host_cache(size_t bytes);
        void shutdown();
        bool is_running() const { return running_.load(); }
        CacheStats get_stats() const;
        GpuMemoryStats get_gpu_memory_stats() const;
        [[nodiscard]] std::filesystem::path run_spill_directory() const;

    private:
        friend struct PipelinedImageLoaderTestAccess;
        friend struct PipelinedPreparedCacheTestAccess;

        // An RGB image in [3, height, width] layout.
        struct DecodedU8Frame {
            size_t height = 0;
            size_t width = 0;
            std::shared_ptr<const uint8_t[]> pixels;

            [[nodiscard]] size_t bytes() const { return 3 * height * width; }
            [[nodiscard]] lfs::core::TensorShape shape() const { return {3, height, width}; }
        };

        // Decoded frames in host memory, which later epochs upload instead of decoding again.
        // A full cache keeps the frames it holds. Every view comes up once per epoch, so making room for one frame
        // by dropping another cannot raise the hit rate, but would cost a copy and an allocation on every miss.
        // Frames leave through release() and erase() only.
        class DecodedU8Cache {
        public:
            struct Released {
                size_t bytes = 0;
                size_t frames = 0;
            };

            [[nodiscard]] std::shared_ptr<const DecodedU8Frame> find(const std::string& key);
            [[nodiscard]] bool contains(const std::string& key) const;
            [[nodiscard]] bool has_room(size_t frame_bytes, size_t budget_bytes) const;
            // Declines a frame that exceeds the remaining budget and a key that is already present.
            bool try_insert(const std::string& key, std::shared_ptr<const DecodedU8Frame> frame, size_t budget_bytes);
            void erase(const std::string& key);
            // Drops the least recently used frames until at least `bytes` are released or none remain.
            Released release(size_t bytes);
            [[nodiscard]] size_t bytes() const { return bytes_.load(std::memory_order_relaxed); }
            [[nodiscard]] size_t entries() const;

        private:
            struct Entry {
                std::shared_ptr<const DecodedU8Frame> frame;
                std::list<std::string>::iterator lru_it;
            };
            mutable std::mutex mutex_;
            std::list<std::string> lru_;
            std::unordered_map<std::string, Entry> frames_;
            std::atomic<size_t> bytes_{0};
        };

        struct PrefetchedImage {
            size_t sequence_id;
            std::uint64_t loader_generation = 0;
            std::filesystem::path path;
            LoadParams params;
            std::string cache_key;
            std::shared_ptr<std::vector<uint8_t>> jpeg_data;
            std::shared_ptr<const DecodedU8Frame> decoded_u8;
            std::vector<uint8_t> raw_bytes;
            bool is_cache_hit = false;
            bool is_original_jpeg = false;
            bool needs_processing = false;
            bool cpu_decode = false; // PNG or WebP mask: decoded from its path, raw_bytes stays empty
            // Optional auxiliary image fields
            bool is_mask = false;        // True if this item is a mask (not an image)
            bool is_depth = false;       // True if this item is a depth map (not an image)
            bool is_normal = false;      // True if this item is a normal map (not an image)
            bool normal_flip_yz = false; // OpenGL -> OpenCV convention flip (only used if is_normal)
            bool normal_srgb = false;    // Invert sRGB encoding before decode (only used if is_normal)
            bool normal_transform_world_to_camera = false;
            std::array<float, 9> normal_world_to_camera{};
            int aux_target_width = 0;
            int aux_target_height = 0;
            bool prior_own_size = false; // depth or normal travels at its file's size
            MaskParams mask_params;      // Invert/threshold params (only used if is_mask)
            bool alpha_as_mask = false;
            bool alpha_is_transparency = false;
            MaskParams alpha_mask_params;
            bool fill_masked_rgb = true;
            bool mask_keep_high_band = false;
            bool skip_sidecar_cache = false;
            std::optional<std::filesystem::path> rgb_mask_path;
            std::optional<lfs::core::Tensor> rgb_mask;
            std::vector<std::filesystem::path> extra_mask_paths;
            // Cold RGB and its sidecar share the decoded source mask. The sidecar
            // is queued first so a single cold worker can satisfy the future.
            std::shared_ptr<std::promise<lfs::core::Tensor>> mask_source_promise;
            std::shared_future<lfs::core::Tensor> rgb_mask_source;
            // Portable masked RGB: the prepared image, and an alpha mask's alpha, are
            // cached under cache_key. On a hit, jpeg_data and alpha_data hold them.
            bool caches_filled_rgb = false;
            // Portable: copy the finished uint8 RGB into the decoded cache under cache_key.
            bool keeps_decoded_u8 = false;
            std::shared_ptr<std::vector<uint8_t>> alpha_data;
            const lfs::core::UndistortParams* undistort = nullptr;
        };

        // Pairing buffer: wait for the image and requested auxiliary images before output
        struct PendingPair {
            std::uint64_t loader_generation = 0;
            std::filesystem::path primary_path;
            std::optional<lfs::core::Tensor> image;
            std::optional<lfs::core::Tensor> mask;
            std::optional<lfs::core::Tensor> depth;
            std::optional<lfs::core::Tensor> normal;
            std::optional<lfs::core::TensorFence> image_ready = {};
            std::optional<lfs::core::TensorFence> mask_ready = {};
            std::optional<lfs::core::TensorFence> depth_ready = {};
            std::optional<lfs::core::TensorFence> normal_ready = {};
            bool mask_expected = false; // True if a mask was requested for this sequence_id
            bool depth_expected = false;
            bool normal_expected = false;
            bool mask_failed = false;
            bool depth_failed = false;
            bool normal_failed = false;
            std::vector<std::shared_ptr<void>> decoded_frame_leases;
            size_t image_bytes = 0;
            size_t mask_bytes = 0;
            size_t depth_bytes = 0;
            size_t normal_bytes = 0;
            int prior_target_width = 0;
            int prior_target_height = 0;
            bool depth_own_size = false;
            bool normal_own_size = false;
        };

        using PendingPairMap = std::unordered_map<size_t, PendingPair>;
        using PendingPairIterator = PendingPairMap::iterator;

        template <typename T>
        class ThreadSafeQueue {
        public:
            explicit ThreadSafeQueue(size_t capacity = 0)
                : capacity_(capacity) {}

            bool push(T value) {
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    not_full_cv_.wait(lock, [this] {
                        return shutdown_ || capacity_ == 0 || queue_.size() < capacity_;
                    });
                    if (shutdown_)
                        return false;
                    queue_.push(std::move(value));
                }
                cv_.notify_one();
                return true;
            }

            template <typename OnDrop>
            bool push(T value, OnDrop&& on_drop) {
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    not_full_cv_.wait(lock, [this] {
                        return shutdown_ || capacity_ == 0 || queue_.size() < capacity_;
                    });
                    if (shutdown_) {
                        on_drop(value);
                        return false;
                    }
                    queue_.push(std::move(value));
                }
                cv_.notify_one();
                return true;
            }

            T pop() {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return !queue_.empty() || shutdown_; });
                if (shutdown_ && queue_.empty())
                    throw std::runtime_error("Queue shutdown");
                T value = std::move(queue_.front());
                queue_.pop();
                not_full_cv_.notify_one();
                return value;
            }

            std::optional<T> try_pop() {
                std::lock_guard<std::mutex> lock(mutex_);
                if (queue_.empty())
                    return std::nullopt;
                T value = std::move(queue_.front());
                queue_.pop();
                not_full_cv_.notify_one();
                return value;
            }

            std::optional<T> try_pop_for(std::chrono::milliseconds timeout) {
                std::unique_lock<std::mutex> lock(mutex_);
                if (!cv_.wait_for(lock, timeout, [this] { return !queue_.empty() || shutdown_; })) {
                    return std::nullopt;
                }
                if (queue_.empty())
                    return std::nullopt;
                T value = std::move(queue_.front());
                queue_.pop();
                not_full_cv_.notify_one();
                return value;
            }

            size_t size() const {
                std::lock_guard<std::mutex> lock(mutex_);
                return queue_.size();
            }

            void clear() {
                std::lock_guard<std::mutex> lock(mutex_);
                while (!queue_.empty())
                    queue_.pop();
                not_full_cv_.notify_all();
            }

            void signal_shutdown() {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    shutdown_ = true;
                }
                cv_.notify_all();
                not_full_cv_.notify_all();
            }

        private:
            mutable std::mutex mutex_;
            std::condition_variable cv_;
            std::condition_variable not_full_cv_;
            std::queue<T> queue_;
            size_t capacity_ = 0;
            bool shutdown_ = false;
        };

        void prefetch_thread_func();
        void gpu_batch_decode_thread_func();
        void cold_process_thread_func(void* stream);
        void portable_process_thread_func();
        // Decodes `encoded` (the file's bytes) when given, else reads `path`.
        lfs::core::Tensor decode_portable_rgb(const std::filesystem::path& path,
                                              const LoadParams& params,
                                              lfs::core::TensorUpload& upload,
                                              const std::vector<uint8_t>* encoded = nullptr);
        static constexpr size_t PORTABLE_CACHE_MAX_BYTES = 64u << 20;
        static constexpr size_t PORTABLE_PNG_CACHE_MAX_BYTES = PORTABLE_CACHE_MAX_BYTES + PORTABLE_CACHE_MAX_BYTES / 4;
        void cache_portable_prepared_image(const std::string& key, const lfs::core::Tensor& image,
                                           size_t max_output_bytes = PORTABLE_CACHE_MAX_BYTES, bool lossless = false);
        void warn_portable_cache_failure(std::string_view message);
        bool uses_portable_prepared_cache(const LoadParams& params) const;
        // Masked RGB filled on the host, and the alpha that selected its kept pixels.
        bool caches_portable_filled_rgb(const LoadParams& params) const;
        std::string alpha_cache_key(const std::filesystem::path& path, const LoadParams& params,
                                    lfs::core::MaskSampling sampling, bool alpha_is_transparency) const;
        void cache_portable_filled_rgb(const std::string& key, const lfs::core::Tensor& image, const LoadParams& params);
        lfs::core::Tensor decode_portable_filled_rgb(const std::vector<uint8_t>& bytes, const LoadParams& params,
                                                     lfs::core::TensorUpload& upload);
        lfs::core::Tensor decode_portable_alpha(const std::vector<uint8_t>& bytes, size_t width, size_t height,
                                                lfs::core::TensorUpload& upload);
        lfs::core::Tensor load_portable_mask(const PrefetchedImage& item, const LoadParams& params);
        lfs::core::Tensor load_portable_fill_mask(const PrefetchedImage& item, lfs::core::TensorUpload& upload);
        static lfs::core::Tensor upload_portable_decoded_u8(const std::shared_ptr<const DecodedU8Frame>& frame,
                                                            lfs::core::TensorUpload& upload);
        void capture_portable_decoded_u8(const PrefetchedImage& item, const lfs::core::Tensor& image);

        std::string make_cache_key(const std::filesystem::path& path, const LoadParams& params) const;
        bool decodes_16bit(const LoadParams& params) const { return config_.use_16bit_color || params.decode_16bit; }
        bool decodes_float(const std::filesystem::path& path, const LoadParams& params) const;
        bool is_jpeg_data(const std::vector<uint8_t>& data) const;
        std::vector<uint8_t> read_file(const std::filesystem::path& path,
                                       std::optional<size_t> expected_size = std::nullopt) const;
        std::shared_ptr<std::vector<uint8_t>> load_cached_jpeg_blob(
            const std::string& cache_key, const LoadParams& params);
        lfs::core::Tensor decode_file_on_cpu(const std::filesystem::path& path,
                                             const LoadParams& params) const;

        enum class HostDecodeKind : uint8_t {
            UInt8,
            UInt16,
            Float32
        };
        struct HostPixels {
            std::unique_ptr<void, void (*)(void*)> data{nullptr, nullptr};
            int width = 0;
            int height = 0;
            int channels = 0;
        };
        struct DecodeAhead {
            std::filesystem::path path;
            HostDecodeKind kind = HostDecodeKind::UInt8;
            std::future<HostPixels> pixels;
        };
        lfs::core::Tensor load_rgb_decoded_ahead(const std::filesystem::path&, const LoadParams&, bool) const;

        // The host decode load_image_immediate would run for these parameters, if any.
        std::optional<HostDecodeKind> host_decode_kind(const std::filesystem::path& path, const LoadParams& params);
        static HostPixels decode_on_host(const std::filesystem::path& path, HostDecodeKind kind);
        std::optional<HostPixels> take_decoded_ahead(const std::filesystem::path& path, HostDecodeKind kind) const;
        // Whether stage_derived_cache will allocate a GPU HWC copy for nvImageCodec.
        [[nodiscard]] bool needs_derived_cache_gpu_stage(const lfs::core::Tensor& tensor,
                                                         const LoadParams& params) const;
        // Copies a finished RGB image for its cache entry, on params.cuda_stream, so the image can be
        // delivered before encode_derived_cache runs. Unquantized float entries are stored right here.
        // Returns an invalid tensor when nothing is left to encode.
        lfs::core::Tensor stage_derived_cache(const lfs::core::Tensor& tensor,
                                              const std::string& cache_key,
                                              const LoadParams& params);
        // Encodes and stores a staged [H,W,3] copy. A failure only leaves the image uncached.
        void encode_derived_cache(NvCodecImageLoader& nvcodec,
                                  const lfs::core::Tensor& staged,
                                  const std::string& cache_key,
                                  const LoadParams& params);
        [[nodiscard]] bool caches_losslessly(const LoadParams& params) const {
            // A LUT magnifies JPEG losses, and later epochs must train on the pixels of the first.
            return decodes_16bit(params) || params.input_lut;
        }

        // A cache entry that is encoded after its image was delivered. Whoever has received the image
        // finds the entry: cache lookups and statistics wait for the encode to finish.
        struct PendingCacheWrite {
            std::string key;
            size_t sequence_id = 0;
            std::uint64_t loader_generation = 0;
            bool delivered = false;
        };
        class CacheWriteGuard;
        class DerivedCacheStageGuard;
        class GpuDownscaleGuard;
        void mark_cache_writes_delivered(std::uint64_t sequence_id, std::uint64_t loader_generation);
        // Only delivered images are waited for, so a worker blocked on a full output queue never is.
        void wait_for_delivered_cache_writes(const std::string* cache_key = nullptr) const;

        // Priors resized to the request's target are cached at that size after their
        // transform and undistortion (Depth, DepthFloat, Normal). Priors at their own
        // size keep the file's samples (Depth8, NormalSamples*, before the normal
        // transform, which every cached visit runs again), 16-bit and float depth
        // as Depth and DepthFloat.
        enum class SidecarCacheFormat : uint8_t {
            Depth,              // lossless 16-bit J2K of [0,1] depth
            DepthFloat,         // raw float32 depth
            Normal,             // lossless 16-bit J2K of normals as (n+1)/2
            Depth8,             // lossless 8-bit J2K of the depth file's samples
            NormalSamples8,     // raw RGB bytes of an 8-bit normal file (nvJPEG2000 can hang on 8-bit RGB)
            NormalSamples16,    // lossless 16-bit J2K of the normal file's RGB samples
            NormalSamplesFloat, // raw float32 RGB samples of the normal file
        };

        std::string make_sidecar_key(const PrefetchedImage& item, SidecarCacheFormat kind) const;
        void write_sidecar_cache(NvCodecImageLoader& nvcodec,
                                 const lfs::core::Tensor& tensor,
                                 const PrefetchedImage& item,
                                 SidecarCacheFormat kind,
                                 void* cuda_stream);
        lfs::core::Tensor finish_cached_sidecar(const PrefetchedImage& item, lfs::core::Tensor decoded, void* queue) const;
        lfs::core::Tensor decode_cached_sidecar(NvCodecImageLoader& nvcodec,
                                                const PrefetchedImage& item,
                                                void* cuda_stream);
        std::optional<lfs::core::TensorFence> record_sidecar_ready_event(void* stream);
        std::pair<int, int> sidecar_target_size(const PrefetchedImage& item, int src_w, int src_h) const;

        [[nodiscard]] HostMemorySnapshot sample_host_memory() const;
        [[nodiscard]] HostMemorySnapshot sample_host_memory_cached() const;
        [[nodiscard]] bool is_decoded_u8_cache_eligible(const LoadParams& params) const;
        [[nodiscard]] size_t current_decoded_u8_budget_bytes() const;
        std::shared_ptr<const DecodedU8Frame> load_cached_decoded_u8(const std::string& cache_key,
                                                                     const LoadParams& params);
        // Whether a decoded frame of this size may be copied to the host now; counts the frames that find no room.
        bool admits_decoded_u8_frame(const std::string& cache_key,
                                     const LoadParams& params,
                                     size_t frame_bytes,
                                     std::uint64_t expected_generation);
        bool put_in_decoded_u8_cache(const std::string& cache_key,
                                     std::shared_ptr<const DecodedU8Frame> frame,
                                     std::uint64_t expected_generation);
        size_t trim_decoded_u8_cache_to_bytes(size_t target_bytes, bool count_evictions);
        // CUDA capture and upload of cached frames.
        void capture_decoded_u8_tensor(const std::string& cache_key,
                                       const LoadParams& params,
                                       const lfs::core::Tensor& tensor,
                                       void* stream,
                                       std::uint64_t expected_generation);
        static void copy_decoded_u8_frame(const DecodedU8Frame& frame, lfs::core::Tensor& output, void* stream);
        static lfs::core::Tensor upload_decoded_u8_frame(const DecodedU8Frame& frame, void* stream);
        std::shared_ptr<std::vector<uint8_t>> get_from_jpeg_cache(const std::string& cache_key);
        void put_in_jpeg_cache(const std::string& cache_key, std::shared_ptr<std::vector<uint8_t>> data);
        void invalidate_cache_entry(const std::string& cache_key);
        void evict_jpeg_cache_if_needed_locked(size_t required_bytes);
        size_t enqueue_lru_spills_locked(size_t cached_bytes_target, bool allow_drop_if_backlogged);
        void enqueue_spill_entry_locked(const std::string& cache_key,
                                        std::shared_ptr<std::vector<uint8_t>> data,
                                        bool allow_drop_if_backlogged);
        void drain_spill_writer();
        void spill_writer_thread_func();
        void relieve_host_memory_pressure();
        void cleanup_run_spill_directory();
        static void cleanup_stale_run_spill_directories();

        // Auxiliary image pairing helpers
        std::string make_mask_cache_key(
            const std::filesystem::path& path,
            const LoadParams& params,
            lfs::core::MaskSampling sampling) const;
        void try_complete_pair(
            size_t sequence_id,
            std::uint64_t loader_generation,
            std::optional<lfs::core::Tensor> image,
            std::optional<lfs::core::Tensor> mask,
            std::optional<lfs::core::Tensor> depth = std::nullopt,
            std::optional<lfs::core::Tensor> normal = std::nullopt,
            std::optional<lfs::core::TensorFence> sidecar_ready = std::nullopt,
            std::shared_ptr<void> decoded_frame_lease = nullptr);
        void try_push_ready_locked(size_t sequence_id,
                                   PendingPairIterator it,
                                   std::unique_lock<std::mutex>& pending_lock);
        void add_output_ready_bytes(const ReadyImage& ready);
        void release_output_ready_bytes(const ReadyImage& ready);
        void publish_image_failure(size_t sequence_id,
                                   std::uint64_t loader_generation,
                                   const std::filesystem::path& path,
                                   std::string message,
                                   SidecarTally tally = {});
        void fail_sidecar_locked(size_t sequence_id,
                                 std::uint64_t loader_generation,
                                 SidecarKind kind,
                                 const std::filesystem::path& path,
                                 std::string message,
                                 std::unique_lock<std::mutex>& lock);
        void settle_completion(std::uint64_t sequence_id,
                               std::uint64_t loader_generation,
                               lfs::Result<ReadyImage> outcome,
                               SidecarTally tally);
        void accumulate_sidecar_tally(const SidecarTally& tally);
        void reconcile_ledger_on_shutdown();
        [[nodiscard]] std::optional<LoaderCompletion> take_completion(std::uint64_t sequence_id);
        void erase_pending_pair_locked(PendingPairIterator it);
        void destroy_sidecar_ready_event(std::optional<lfs::core::TensorFence>& fence);
        bool attach_cuda_decode_stage();
        void start_cuda_decode_workers();
        void release_cuda_decode_stage();
        lfs::core::Tensor load_image_cuda(const std::filesystem::path& path, const LoadParams& params);
        void reset_pipeline_gpu_bytes();

        void publish_loader_vram_gauges() const;

        PipelinedLoaderConfig config_;
        size_t derived_budget_ = 0;
        std::atomic<bool> running_{false};
        std::vector<std::thread> io_threads_;
        std::thread gpu_decode_thread_;
        std::vector<std::thread> cold_process_threads_;

        // Non-blocking stream for the hot GPU decode path, so image decode and
        // H2D work overlap training instead of serializing on the legacy stream.
        // Images are still stream-synced before handoff (materialized on arrival).
        std::unique_ptr<lfs::core::TensorWorkQueue> decode_queue_;
        std::vector<std::unique_ptr<lfs::core::TensorWorkQueue>> sidecar_queues_;
        // nvImageCodec is available and this run uses it: the GPU decode thread drains the hot queue.
        bool nvcodec_hot_path_ = false;
        lfs::core::Tensor (PipelinedImageLoader::*cuda_immediate_)(
            const std::filesystem::path&, const LoadParams&) = nullptr;
        mutable std::mutex decode_ahead_mutex_;
        mutable std::optional<DecodeAhead> decode_ahead_;

        ThreadSafeQueue<ImageRequest> prefetch_queue_;
        ThreadSafeQueue<PrefetchedImage> hot_queue_;
        ThreadSafeQueue<PrefetchedImage> cold_queue_;
        ThreadSafeQueue<std::uint64_t> output_queue_;

        struct JpegCacheEntry {
            std::shared_ptr<std::vector<uint8_t>> data;
            std::list<std::string>::iterator lru_it;
            size_t size_bytes;
        };
        std::list<std::string> jpeg_lru_;
        std::unordered_map<std::string, JpegCacheEntry> jpeg_cache_;
        mutable std::mutex jpeg_cache_mutex_;
        std::atomic<size_t> jpeg_cache_bytes_{0};

        DecodedU8Cache decoded_u8_cache_;
        size_t max_decoded_u8_cache_bytes_ = 0;
        bool decoded_u8_shares_ram_budget_ = true;
        std::atomic<size_t> decoded_u8_freed_since_trim_{0};
        // Pinned slots through which the CUDA decode thread uploads cached frames.
        struct PinnedUploadStaging;
        std::shared_ptr<PinnedUploadStaging> decode_staging_;

        std::atomic<std::int64_t> next_host_memory_check_ns_{0};
        size_t total_physical_ram_bytes_ = 0;
        mutable std::mutex host_mem_mutex_;
        mutable HostMemorySnapshot cached_host_mem_{};
        mutable std::chrono::steady_clock::time_point next_host_mem_sample_{};
        std::atomic<uint32_t> host_cache_release_active_{0};

        struct SpillCacheEntry {
            std::filesystem::path path;
            std::list<std::string>::iterator lru_it;
            size_t size_bytes = 0;
        };
        struct PendingSpillEntry {
            std::shared_ptr<std::vector<uint8_t>> data;
            std::uint64_t generation = 0;
            size_t size_bytes = 0;
        };
        struct SpillWriteTask {
            std::string key;
            std::shared_ptr<std::vector<uint8_t>> data;
            std::uint64_t generation = 0;
        };
        std::list<std::string> spill_lru_;
        std::unordered_map<std::string, SpillCacheEntry> spill_cache_;
        std::unordered_map<std::string, PendingSpillEntry> inflight_spills_;
        std::deque<SpillWriteTask> spill_write_queue_;
        std::condition_variable spill_writer_cv_;
        std::condition_variable spill_drain_cv_;
        std::thread spill_writer_thread_;
        bool spill_writer_stop_ = false;
        bool spill_writer_active_ = false;
        size_t spill_queued_bytes_ = 0;
        std::uint64_t spill_generation_ = 0;
        std::filesystem::path run_spill_folder_;
        std::atomic<bool> warned_8bit_input_lut_{false};
        size_t spill_cache_bytes_ = 0;
        std::uint64_t spill_sequence_ = 0;
        bool spill_floor_reported_ = false;

        struct DecodedFrameRing;
        std::shared_ptr<DecodedFrameRing> decoded_frame_ring_;
        std::vector<lfs::core::Tensor> decode_hwc_workspace_;

        // Cleared on the first failed JPEG 2000 encode (e.g. nvjpeg2k extension not
        // built) so 16-bit runs degrade to uncached decoding with a single error.
        std::atomic<bool> jpeg2k_cache_available_{true};

        // Portable undistortion warps run one at a time (see decode_portable_rgb).
        mutable std::mutex portable_warp_mutex_;
        std::atomic<bool> portable_cache_warning_logged_{false};

        mutable std::mutex cache_writes_mutex_;
        mutable std::condition_variable cache_writes_cv_;
        std::list<PendingCacheWrite> cache_writes_;

        // Caps concurrent GPU HWC staging copies for derived RGB and normal caches to one,
        // matching the serialized encoder without inflating peak VRAM across cold workers.
        std::mutex derived_cache_stage_mutex_;
        std::condition_variable derived_cache_stage_cv_;
        bool derived_cache_stage_busy_ = false;

        // Caps concurrent full-resolution GPU downscale uploads/decodes to match the
        // tuned decoder concurrency budget (1 or 2) across both GPU and CPU-decoded sources.
        mutable std::mutex gpu_downscale_mutex_;
        mutable std::condition_variable gpu_downscale_cv_;
        mutable size_t gpu_downscale_active_ = 0;

        mutable std::mutex stats_mutex_;
        mutable CacheStats stats_;
        mutable std::mutex adaptive_mutex_;
        double decode_latency_ema_ms_ = 0.0;
        double train_latency_ema_ms_ = 0.0;
        double adaptive_wait_sum_ms_ = 0.0;
        size_t adaptive_wait_samples_ = 0;
        size_t adaptive_target_ = config::DEFAULT_PREFETCH_COUNT;
        size_t adaptive_max_target_ = 12;
        size_t current_ring_capacity_ = DECODE_FRAME_RING_CAPACITY;
        size_t adaptive_low_recommendation_windows_ = 0;
        size_t adaptive_growth_cooldown_windows_ = 0;
        size_t adaptive_occupancy_ = 0;
        std::atomic<size_t> host_image_decodes_{0};
        // The CUDA decode stage is attached: the decode workers run on the device, not the host.
        bool cuda_decode_stage_ = false;
        std::atomic<size_t> in_flight_{0};
        std::atomic<size_t> output_image_bytes_{0};
        std::atomic<size_t> output_mask_bytes_{0};
        std::atomic<size_t> output_depth_bytes_{0};
        std::atomic<size_t> output_normal_bytes_{0};
        std::atomic<size_t> pending_image_bytes_{0};
        std::atomic<size_t> pending_mask_bytes_{0};
        std::atomic<size_t> pending_depth_bytes_{0};
        std::atomic<size_t> pending_normal_bytes_{0};

        // Pairing buffer for image and auxiliary image delivery
        PendingPairMap pending_pairs_;
        mutable std::mutex pending_pairs_mutex_;

        // Sequence-keyed terminal ledger. The ledger is the sole owner of
        // settled ReadyImage payloads; output_queue_ carries only bounded
        // delivery-order tokens and therefore remains the VRAM backpressure
        // edge without being able to erase terminal metadata on shutdown.
        std::unordered_map<std::uint64_t, LoaderCompletion> ledger_;
        mutable std::mutex ledger_mutex_;
        std::condition_variable ledger_cv_;

        SidecarTally sidecar_tally_;
        mutable std::mutex sidecar_tally_mutex_;

        std::atomic<std::uint64_t> accepted_sequences_{0};
        std::atomic<std::uint64_t> succeeded_sequences_{0};
        std::atomic<std::uint64_t> failed_sequences_{0};
        std::atomic<std::uint64_t> cancelled_sequences_{0};
        std::atomic<std::uint64_t> loader_generation_{0};
        mutable std::mutex extra_mask_cache_mutex_;
        std::unordered_map<std::string, lfs::core::Tensor> extra_mask_cpu_cache_;
        size_t extra_mask_cache_bytes_ = 0;
        [[nodiscard]] lfs::core::Tensor load_extra_mask(const std::filesystem::path& path, void* stream);
        // Combines the camera's extra masks with a Float32 [H,W] mask, before the request's inversion.
        [[nodiscard]] lfs::core::Tensor combine_extra_masks(lfs::core::Tensor mask,
                                                            const std::vector<std::filesystem::path>& extra_mask_paths,
                                                            const MaskParams& mask_params,
                                                            void* stream);
    };

} // namespace lfs::io
