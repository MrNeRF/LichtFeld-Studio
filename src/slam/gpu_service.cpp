/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "gpu_service.hpp"

#include "cuda/sift_preprocess.cuh"
#include "physical_observation.hpp"

#include <core/crash_handler.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/nn/models/anycalib.hpp>
#include <core/nn/models/anycalib_default.hpp>
#include <core/nn/models/da3.hpp>
#include <core/nn/models/da3_default.hpp>
#include <core/path_utils.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <core/tensor/internal/memory_pool.hpp>
#include <cuda_runtime.h>
#include <popsift/features.h>
#include <popsift/popsift.h>
#include <popsift/sift_extremum.h>
#include <preprocessing/preprocess.hpp>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <format>
#include <mutex>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>

namespace lfs::slam {
    namespace {
        constexpr size_t kMaxSiftBatch = 8;
        constexpr size_t kMaxDepthBatch = 4;

        void checkedCuda(const cudaError_t status) {
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
        }

        bool extractConfigEqual(const TrackingExtractConfig& a, const TrackingExtractConfig& b) {
            return a.feature_extract_width == b.feature_extract_width &&
                   a.sift_octaves == b.sift_octaves &&
                   a.sift_levels == b.sift_levels &&
                   a.sift_filter_max_extrema == b.sift_filter_max_extrema &&
                   a.sift_filter_grid_size == b.sift_filter_grid_size &&
                   a.sift_dog_threshold == b.sift_dog_threshold &&
                   a.sift_pipeline_overlap == b.sift_pipeline_overlap &&
                   a.tracker_cpu_affinity == b.tracker_cpu_affinity;
        }

        struct PendingExtract {
            core::Tensor gray;
            std::unique_ptr<SiftJob> job;
            cudaEvent_t ready = nullptr;
            int source_width = 0;
            int source_height = 0;
            int extract_width = 0;
            int extract_height = 0;
            double preprocess_seconds = 0.0;

            PendingExtract() { checkedCuda(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming)); }
            ~PendingExtract() {
                if (ready && !core::gpu_process_teardown_started())
                    (void)cudaEventDestroy(ready);
            }
            PendingExtract(const PendingExtract&) = delete;
            PendingExtract& operator=(const PendingExtract&) = delete;
            PendingExtract(PendingExtract&& other) noexcept
                : gray(std::move(other.gray)),
                  job(std::move(other.job)),
                  ready(other.ready),
                  source_width(other.source_width),
                  source_height(other.source_height),
                  extract_width(other.extract_width),
                  extract_height(other.extract_height),
                  preprocess_seconds(other.preprocess_seconds) {
                other.ready = nullptr;
            }
            PendingExtract& operator=(PendingExtract&& other) noexcept {
                if (this == &other)
                    return *this;
                if (ready && !core::gpu_process_teardown_started())
                    (void)cudaEventDestroy(ready);
                gray = std::move(other.gray);
                job = std::move(other.job);
                ready = other.ready;
                source_width = other.source_width;
                source_height = other.source_height;
                extract_width = other.extract_width;
                extract_height = other.extract_height;
                preprocess_seconds = other.preprocess_seconds;
                other.ready = nullptr;
                return *this;
            }
        };

        void buildHostFeatures(popsift::FeaturesHost& features,
                               const int source_width,
                               const int source_height,
                               const int extract_width,
                               const int extract_height,
                               std::vector<Keypoint>& points,
                               DescriptorMatrix& descriptors,
                               const bool canonical_order,
                               SiftFingerprint* fingerprint,
                               const bool skip_physical_groups = false) {
            if (features.getDroppedExtremaCount() != 0) {
                LOG_WARN("SIFT detector capacity exceeded ({} extrema dropped); continuing with extracted features",
                         features.getDroppedExtremaCount());
            }
            points.clear();
            std::vector<const popsift::Descriptor*> rows;
            size_t extrema = 0;
            const float scale_x = extract_width > 0 ? float(source_width) / float(extract_width) : 1.f;
            const float scale_y = extract_height > 0 ? float(source_height) / float(extract_height) : 1.f;
            for (const auto& f : features) {
                if (f.num_ori < 0 || f.num_ori > ORIENTATION_MAX_COUNT || !std::isfinite(f.xpos) ||
                    !std::isfinite(f.ypos) || !std::isfinite(f.sigma) || f.sigma <= 0)
                    throw std::runtime_error("Invalid SIFT feature");
                const float x = (f.xbase + f.xfrac + 0.5f) * scale_x - 0.5f;
                const float y = (f.ybase + f.yfrac + 0.5f) * scale_y - 0.5f;
                const float sigma = f.sigma * scale_x;
                const int level = std::clamp(int(std::lround(3 * std::log2(sigma / 1.6f))), 0, 11);
                if (f.num_ori)
                    ++extrema;
                for (int o = 0; o < f.num_ori; ++o) {
                    if (!f.desc[o] || !std::isfinite(f.orientation[o]))
                        throw std::runtime_error("Invalid SIFT descriptor orientation");
                    float angle = f.orientation[o] * static_cast<float>(180.0 / std::numbers::pi);
                    if (angle < 0.0f)
                        angle += 360.0f;
                    points.emplace_back(x, y, 2 * sigma, angle, 0.0f, level);
                    rows.push_back(f.desc[o]);
                }
            }

            const bool compute_hashes = fingerprint && fingerprint->compute_hashes;
            if (!compute_hashes) {
                std::vector<uint8_t> qbytes(rows.size() * kRootSiftDim);
                for (size_t r = 0; r < rows.size(); ++r) {
                    const float* src = rows[r]->features;
                    uint8_t* dst = qbytes.data() + r * kRootSiftDim;
                    float norm = 0.0f;
                    for (size_t j = 0; j < kRootSiftDim; ++j) {
                        const float v = src[j];
                        if (!std::isfinite(v) || v < 0.0f)
                            throw std::runtime_error("Invalid RootSIFT descriptor");
                        norm += v * v;
                        const int scaled = static_cast<int>(v * static_cast<float>(kRootSiftQuantScale) + 0.5f);
                        dst[j] = static_cast<uint8_t>(scaled > 255 ? 255 : scaled);
                    }
                    if (std::abs(norm - 1.0f) > 0.02f)
                        throw std::runtime_error("RootSIFT descriptor is not normalized");
                }
                if (canonical_order && points.size() > 1) {
                    std::vector<size_t> order(points.size());
                    std::iota(order.begin(), order.end(), 0);
                    const auto key = [&](size_t index) {
                        const auto& p = points[index];
                        return std::tuple(p.pt.x, p.pt.y, p.size, p.octave, p.angle);
                    };
                    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                        const auto ka = key(a);
                        const auto kb = key(b);
                        if (ka != kb)
                            return ka < kb;
                        return std::memcmp(qbytes.data() + a * kRootSiftDim,
                                           qbytes.data() + b * kRootSiftDim,
                                           kRootSiftDim) < 0;
                    });
                    std::vector<Keypoint> sorted;
                    sorted.reserve(points.size());
                    std::vector<uint8_t> reordered_bytes(qbytes.size());
                    for (size_t i = 0; i < order.size(); ++i) {
                        sorted.push_back(points[order[i]]);
                        std::memcpy(reordered_bytes.data() + i * kRootSiftDim,
                                    qbytes.data() + order[i] * kRootSiftDim,
                                    kRootSiftDim);
                    }
                    points = std::move(sorted);
                    qbytes = std::move(reordered_bytes);
                }
                descriptors.setQuantizedOnly(points.size(), std::move(qbytes));
                if (fingerprint) {
                    fingerprint->features = points.size();
                    fingerprint->extrema = extrema;
                    fingerprint->extract_width = extract_width;
                    fingerprint->extract_height = extract_height;
                }
            } else {
                descriptors = DescriptorMatrix(rows.size(), kRootSiftDim);
                float* descriptor_data = descriptors.floatData();
                for (size_t r = 0; r < rows.size(); ++r) {
                    float* destination = descriptor_data + r * kRootSiftDim;
                    float norm = 0.0f;
                    for (size_t j = 0; j < kRootSiftDim; ++j) {
                        const float v = rows[r]->features[j];
                        if (!std::isfinite(v) || v < 0.0f)
                            throw std::runtime_error("Invalid RootSIFT descriptor");
                        destination[j] = v;
                        norm += v * v;
                    }
                    if (std::abs(norm - 1.0f) > 0.02f)
                        throw std::runtime_error("RootSIFT descriptor is not normalized");
                }
                std::vector<size_t> order(points.size());
                std::iota(order.begin(), order.end(), 0);
                const auto key = [&](size_t index) {
                    const auto& p = points[index];
                    return std::tuple(p.pt.x, p.pt.y, p.size, p.octave, p.angle);
                };
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    if (key(a) != key(b))
                        return key(a) < key(b);
                    return std::lexicographical_compare(descriptor_data + a * kRootSiftDim,
                                                        descriptor_data + (a + 1) * kRootSiftDim,
                                                        descriptor_data + b * kRootSiftDim,
                                                        descriptor_data + (b + 1) * kRootSiftDim);
                });
                const auto mix = [](uint64_t& hash, const void* data, size_t bytes) {
                    const auto* p = static_cast<const unsigned char*>(data);
                    for (size_t i = 0; i < bytes; ++i) {
                        hash ^= p[i];
                        hash *= 1099511628211ULL;
                    }
                };
                std::vector<uint64_t> hashes(points.size());
                for (size_t i = 0; i < points.size(); ++i) {
                    uint64_t hash = 14695981039346656037ULL;
                    const auto& p = points[i];
                    for (float f : {p.pt.x, p.pt.y, p.size, p.angle})
                        mix(hash, &f, sizeof(f));
                    mix(hash, &p.octave, sizeof(p.octave));
                    mix(hash, descriptor_data + i * kRootSiftDim, kRootSiftDim * sizeof(float));
                    hashes[i] = hash;
                }
                fingerprint->sequence = 14695981039346656037ULL;
                fingerprint->canonical = fingerprint->sequence;
                for (size_t i = 0; i < hashes.size(); ++i) {
                    mix(fingerprint->sequence, &hashes[i], sizeof(uint64_t));
                    mix(fingerprint->canonical, &hashes[order[i]], sizeof(uint64_t));
                }
                fingerprint->features = points.size();
                fingerprint->extrema = extrema;
                fingerprint->extract_width = extract_width;
                fingerprint->extract_height = extract_height;
                if (canonical_order) {
                    DescriptorMatrix reordered(points.size(), kRootSiftDim);
                    float* reordered_data = reordered.floatData();
                    std::vector<Keypoint> sorted;
                    sorted.reserve(points.size());
                    for (size_t i = 0; i < order.size(); ++i) {
                        sorted.push_back(points[order[i]]);
                        std::copy_n(descriptor_data + order[i] * kRootSiftDim, kRootSiftDim,
                                    reordered_data + i * kRootSiftDim);
                    }
                    points = std::move(sorted);
                    descriptors = std::move(reordered);
                }
                descriptors.compactToQuantized();
            }

            if (!skip_physical_groups) {
                std::vector<PhysicalObservationPixel> pixels;
                pixels.reserve(points.size());
                for (size_t i = 0; i < points.size(); ++i)
                    pixels.push_back({uint32_t(i), 0, points[i].pt.x, points[i].pt.y});
                const auto groups = physicalObservationGroups(pixels);
                for (size_t i = 0; i < points.size(); ++i)
                    points[i].class_id = int(groups[i]);
            }
        }

        std::filesystem::path canonicalWeightsPath(const std::filesystem::path& weights) {
            if (weights.empty())
                return core::nn::models::defaultDa3WeightsPath().lexically_normal();
            return weights.lexically_normal();
        }
    } // namespace

    struct SlamGpuService::Impl {
        struct SiftJobItem {
            SiftExtractRequest req;
            std::promise<SiftExtractResult> promise;
        };
        struct DepthJobItem {
            enum class Kind { Infer,
                              PlaceDescriptor,
                              CalibProbe,
                              Ensure,
                              Release,
                              ReleaseIfIdle };
            Kind kind = Kind::Infer;
            DepthInferRequest req;
            NeuralPlaceRequest place_req;
            CalibProbeRequest calib_req;
            std::promise<DepthInferResult> infer_promise;
            std::promise<NeuralPlaceResult> place_promise;
            std::promise<CalibProbeResult> calib_promise;
            std::promise<bool> ensure_promise;
            std::promise<void> release_promise;
        };

        // Shared SIFT worker state.
        mutable std::mutex sift_mutex;
        std::condition_variable sift_cv;
        std::deque<SiftJobItem> sift_queue;
        bool sift_release_requested = false;
        bool sift_force_release_requested = false;
        bool sift_stop = false;
        std::jthread sift_thread;
        std::unique_ptr<PopSift> popsift;
        TrackingExtractConfig loaded_sift_config{};
        std::array<cudaStream_t, 2> sift_streams{nullptr, nullptr};
        int sift_device = 0;
        size_t active_sift_leases = 0;
        size_t sift_instances_allocated = 0;
        size_t sift_requests_served = 0;
        size_t sift_batches_served = 0;
        std::atomic_bool sift_loaded{false};

        // Shared DA3METRIC-LARGE (+ transient AnyCalib startup) worker state.
        mutable std::mutex depth_mutex;
        std::condition_variable depth_cv;
        std::deque<DepthJobItem> depth_queue;
        bool depth_release_requested = false;
        bool depth_stop = false;
        std::jthread depth_thread;
        std::optional<core::nn::models::Da3Metric> depth_model;
        std::filesystem::path loaded_depth_weights;
        cudaStream_t depth_stream = nullptr;
        int depth_device = 0;
        size_t active_depth_leases = 0;
        size_t depth_instances_allocated = 0;
        size_t depth_requests_served = 0;
        size_t depth_batches_served = 0;
        std::atomic_bool depth_loaded{false};

        std::atomic_bool shutting_down{false};

        void ensureSiftWorkerLocked() {
            if (sift_thread.joinable() || shutting_down.load(std::memory_order_acquire))
                return;
            sift_stop = false;
            sift_thread = std::jthread([this] { siftLoop(); });
        }

        void ensureDepthWorkerLocked() {
            if (depth_thread.joinable() || shutting_down.load(std::memory_order_acquire))
                return;
            depth_stop = false;
            depth_thread = std::jthread([this] { depthLoop(); });
        }

        void destroySiftGpuLocked() noexcept {
            if (!core::gpu_process_teardown_started()) {
                for (cudaStream_t stream : sift_streams) {
                    if (stream)
                        (void)cudaStreamSynchronize(stream);
                }
            }
            popsift.reset();
            sift_loaded.store(false, std::memory_order_release);
            if (!core::gpu_process_teardown_started()) {
                for (cudaStream_t& stream : sift_streams) {
                    if (stream) {
                        try {
                            core::CudaMemoryPool::instance().release_stream(stream);
                        } catch (...) {
                            // LFS-CENSUS-OK(empty-catch): noexcept CUDA stream teardown
                        }
                        (void)cudaStreamDestroy(stream);
                        stream = nullptr;
                    }
                }
            } else {
                sift_streams = {nullptr, nullptr};
            }
        }

        void ensureSiftContext(const TrackingExtractConfig& cfg) {
            if (popsift && extractConfigEqual(loaded_sift_config, cfg))
                return;
            if (popsift) {
                if (!core::gpu_process_teardown_started()) {
                    for (cudaStream_t stream : sift_streams) {
                        if (stream)
                            (void)cudaStreamSynchronize(stream);
                    }
                }
                popsift.reset();
                sift_loaded.store(false, std::memory_order_release);
            }
            checkedCuda(cudaGetDevice(&sift_device));
            checkedCuda(cudaSetDevice(sift_device));
            if (!sift_streams[0]) {
                int least_priority = 0;
                int greatest_priority = 0;
                const bool has_priority =
                    cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority) == cudaSuccess;
                for (cudaStream_t& stream : sift_streams) {
                    if (!has_priority ||
                        cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest_priority) != cudaSuccess) {
                        checkedCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
                    }
                }
            }
            popsift::Config c;
            c.setMode(popsift::Config::PopSift);
            c.setGaussMode(popsift::Config::VLFeat_Compute);
            c.setDescMode(popsift::Config::Loop);
            c.setNormMode(popsift::Config::RootSift);
            c.setNormalizationMultiplier(0);
            c.setOctaves(cfg.sift_octaves);
            c.setLevels(cfg.sift_levels);
            c.setDownsampling(0);
            c.setThreshold(cfg.sift_dog_threshold);
            c.setEdgeLimit(10);
            c.setMaxOrientations(2);
            c.setMaxExtrema(cfg.sift_filter_max_extrema > 4000 ? 400000 : 200000);
            c.setFilterMaxExtrema(cfg.sift_filter_max_extrema);
            c.setFilterGridSize(cfg.sift_filter_grid_size);
            c.setFilterSorting(popsift::Config::StrongestResponseFirst);
            popsift = std::make_unique<PopSift>(c, popsift::Config::ExtractingMode, PopSift::FloatImages, sift_device);
            loaded_sift_config = cfg;
            sift_loaded.store(true, std::memory_order_release);
            std::lock_guard lock(sift_mutex);
            ++sift_instances_allocated;
        }

        PendingExtract beginSift(const core::Tensor& rgb, const TrackingExtractConfig& cfg, unsigned stream_index) {
            if (!rgb.is_valid())
                throw std::invalid_argument("SIFT input tensor is invalid");
            const size_t rank = rgb.ndim();
            if (rank != 2 && rank != 3)
                throw std::invalid_argument("SIFT input tensor must be 2D grayscale or 3D HWC image");
            if (rank == 2 && rgb.dtype() != core::DataType::UInt8)
                throw std::invalid_argument("2D SIFT grayscale input must be uint8");
            if (rank == 3 && rgb.shape()[2] != 1 && rgb.shape()[2] != 3)
                throw std::invalid_argument("3D SIFT input must have 1 or 3 trailing channels (HWC)");
            const auto preprocess_start = std::chrono::steady_clock::now();
            const cudaStream_t dedicated = sift_streams[stream_index % sift_streams.size()];
            const cudaStream_t stream = dedicated ? dedicated : rgb.stream();
            core::CUDAStreamGuard stream_guard(stream);
            if (dedicated && rgb.device() == core::Device::CUDA)
                rgb.sync_to_stream(stream);
            const auto gpu_rgb = (rgb.device() == core::Device::CUDA ? rgb : rgb.to(core::Device::CUDA, stream));
            const int source_height = int(gpu_rgb.shape()[0]);
            const int source_width = int(gpu_rgb.shape()[1]);
            if (source_height <= 0 || source_width <= 0)
                throw std::invalid_argument("SIFT input image must have positive dimensions");
            int extract_width = source_width;
            int extract_height = source_height;
            if (cfg.feature_extract_width > 0 && cfg.feature_extract_width < source_width) {
                extract_width = cfg.feature_extract_width & ~1;
                extract_height = std::max(2, (source_height * extract_width / source_width) & ~1);
            }
            core::Tensor gray;
            if (rank == 2) {
                const auto gpu_gray = gpu_rgb.is_contiguous() ? gpu_rgb : gpu_rgb.contiguous();
                auto chw1 = gpu_gray.unsqueeze(0);
                if (extract_width != source_width || extract_height != source_height)
                    gray = sfm::cuda::lanczos3_resize_chw_grayscale(chw1, extract_height, extract_width, stream);
                else
                    gray = sfm::cuda::grayscale_from_chw(chw1, stream);
            } else if (gpu_rgb.shape()[2] == 3 &&
                       gpu_rgb.dtype() == core::DataType::UInt8 && gpu_rgb.is_contiguous()) {
                if (extract_width != source_width || extract_height != source_height)
                    gray = sfm::cuda::lanczos3_resize_hwc_grayscale(gpu_rgb, extract_height, extract_width, stream);
                else
                    gray = sfm::cuda::grayscale_from_hwc(gpu_rgb, stream);
            } else {
                auto image = gpu_rgb.permute({2, 0, 1}).contiguous();
                if (extract_width != source_width || extract_height != source_height)
                    gray = sfm::cuda::lanczos3_resize_chw_grayscale(image, extract_height, extract_width, stream);
                else
                    gray = sfm::cuda::grayscale_from_chw(image, stream);
            }
            PendingExtract pending;
            pending.source_width = source_width;
            pending.source_height = source_height;
            pending.extract_width = extract_width;
            pending.extract_height = extract_height;
            pending.gray = std::move(gray);
            checkedCuda(cudaEventRecord(pending.ready, pending.gray.stream() ? pending.gray.stream() : stream));
            pending.job.reset(popsift->enqueueDevice(extract_width, extract_height, pending.gray.ptr<float>(),
                                                     extract_width * sizeof(float), pending.ready));
            if (!pending.job)
                throw std::runtime_error("SIFT rejected the image dimensions");
            pending.preprocess_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - preprocess_start).count();
            return pending;
        }

        std::unique_ptr<popsift::FeaturesHost> fetchSiftHost(PendingExtract& pending, double& detect_seconds) {
            const auto detect_start = std::chrono::steady_clock::now();
            std::unique_ptr<popsift::FeaturesHost> features(pending.job->getHost());
            pending.job.reset();
            detect_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - detect_start).count();
            if (!features)
                throw std::runtime_error("SIFT returned no feature result");
            return features;
        }

        void boostLowTextureSift(PendingExtract& pending,
                                 std::unique_ptr<popsift::FeaturesHost>& features,
                                 const TrackingExtractConfig& cfg,
                                 double& detect_seconds) {
            const auto boost_start = std::chrono::steady_clock::now();
            struct PeakThresholdRestore {
                PopSift& sift;
                float original;
                ~PeakThresholdRestore() { sift.setPeakThreshold(original); }
            } restore_threshold{*popsift, cfg.sift_dog_threshold};
            popsift->setPeakThreshold(0.003f);
            std::unique_ptr<SiftJob> boost_job(
                popsift->enqueueDevice(pending.extract_width, pending.extract_height,
                                       pending.gray.ptr<float>(),
                                       pending.extract_width * sizeof(float), pending.ready));
            if (boost_job) {
                std::unique_ptr<popsift::FeaturesHost> boosted(boost_job->getHost());
                if (boosted && boosted->getDroppedExtremaCount() == 0 &&
                    boosted->getFeatureCount() > features->getFeatureCount()) {
                    features = std::move(boosted);
                }
            }
            detect_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - boost_start).count();
        }

        SiftExtractResult finalizeSiftResult(popsift::FeaturesHost& features,
                                             const PendingExtract& pending,
                                             const SiftExtractRequest& req,
                                             const double detect_seconds) {
            SiftExtractResult out;
            out.fingerprint.compute_hashes = req.compute_hashes;
            buildHostFeatures(features, pending.source_width, pending.source_height, pending.extract_width,
                              pending.extract_height, out.keypoints, out.descriptors, req.canonical_order,
                              &out.fingerprint, req.skip_physical_groups);
            out.fingerprint.preprocess_seconds = pending.preprocess_seconds;
            out.fingerprint.detect_seconds = detect_seconds;
            return out;
        }

        SiftExtractResult completeSift(PendingExtract&& pending,
                                       const SiftExtractRequest& req,
                                       const TrackingExtractConfig& cfg) {
            double detect_seconds = 0.0;
            auto features = fetchSiftHost(pending, detect_seconds);
            if (req.allow_low_texture_boost && features->getFeatureCount() < 260 &&
                cfg.sift_dog_threshold > 0.0035f) {
                boostLowTextureSift(pending, features, cfg, detect_seconds);
            }
            return finalizeSiftResult(*features, pending, req, detect_seconds);
        }

        void siftLoop() {
            for (;;) {
                std::vector<SiftJobItem> batch;
                TrackingExtractConfig cfg{};
                bool do_release = false;
                {
                    std::unique_lock lock(sift_mutex);
                    sift_cv.wait(lock, [&] {
                        return sift_stop || sift_release_requested || sift_force_release_requested || !sift_queue.empty();
                    });
                    if (sift_queue.empty()) {
                        if (sift_force_release_requested || sift_release_requested) {
                            do_release = sift_force_release_requested || (active_sift_leases == 0);
                            sift_release_requested = false;
                            sift_force_release_requested = false;
                        } else if (sift_stop) {
                            break;
                        }
                    } else {
                        const TrackingExtractConfig default_cfg = trackingExtractConfig();
                        const TrackingExtractConfig first_cfg =
                            sift_queue.front().req.config_override.value_or(default_cfg);
                        cfg = first_cfg;
                        const size_t limit = std::min(sift_queue.size(), kMaxSiftBatch);
                        batch.reserve(limit);
                        for (size_t i = 0; i < limit; ++i) {
                            const TrackingExtractConfig item_cfg =
                                sift_queue.front().req.config_override.value_or(default_cfg);
                            if (i > 0 && !extractConfigEqual(item_cfg, first_cfg))
                                break;
                            batch.push_back(std::move(sift_queue.front()));
                            sift_queue.pop_front();
                        }
                    }
                }
                if (do_release) {
                    destroySiftGpuLocked();
                    continue;
                }
                if (batch.empty())
                    continue;

                const bool overlap = cfg.sift_pipeline_overlap || batch.size() > 1;
                std::vector<std::optional<PendingExtract>> pending(batch.size());
                std::vector<std::exception_ptr> errors(batch.size());

                try {
                    ensureSiftContext(cfg);
                } catch (...) {
                    LOG_ERROR("SlamGpuService: failed to initialize shared PopSIFT context");
                    const auto ep = std::current_exception();
                    for (auto& item : batch)
                        item.promise.set_exception(ep);
                    continue;
                }

                for (size_t i = 0; i < batch.size(); ++i) {
                    try {
                        pending[i] = beginSift(batch[i].req.rgb, cfg, static_cast<unsigned>(i));
                        if (!overlap) {
                            auto res = completeSift(std::move(*pending[i]), batch[i].req, cfg);
                            pending[i].reset();
                            batch[i].promise.set_value(std::move(res));
                        }
                    } catch (...) {
                        LOG_DEBUG("SlamGpuService: forwarding SIFT preprocess/extract exception to caller");
                        pending[i].reset();
                        if (!overlap)
                            batch[i].promise.set_exception(std::current_exception());
                        else
                            errors[i] = std::current_exception();
                    }
                }
                if (overlap) {
                    // Drain ALL in-flight PopSIFT jobs before any low-texture threshold boost so
                    // mutating PopSIFT peak threshold never races with sibling queued batch items.
                    std::vector<std::unique_ptr<popsift::FeaturesHost>> hosts(batch.size());
                    std::vector<double> detect_secs(batch.size(), 0.0);
                    for (size_t i = 0; i < batch.size(); ++i) {
                        if (errors[i] || !pending[i])
                            continue;
                        try {
                            hosts[i] = fetchSiftHost(*pending[i], detect_secs[i]);
                        } catch (...) {
                            LOG_DEBUG("SlamGpuService: forwarding SIFT host-fetch exception to caller");
                            errors[i] = std::current_exception();
                            pending[i].reset();
                        }
                    }
                    // Run any rare low-texture GPU boosts sequentially on the PopSIFT context,
                    // then pack host keypoints & descriptors across the batch in parallel.
                    for (size_t i = 0; i < batch.size(); ++i) {
                        if (errors[i] || !pending[i] || !hosts[i])
                            continue;
                        try {
                            if (batch[i].req.allow_low_texture_boost && hosts[i]->getFeatureCount() < 260 &&
                                cfg.sift_dog_threshold > 0.0035f) {
                                boostLowTextureSift(*pending[i], hosts[i], cfg, detect_secs[i]);
                            }
                        } catch (...) {
                            LOG_DEBUG("SlamGpuService: forwarding SIFT low-texture boost exception to caller");
                            pending[i].reset();
                            errors[i] = std::current_exception();
                        }
                    }
                    tbb::parallel_for(size_t(0), batch.size(), [&](size_t i) {
                        if (errors[i]) {
                            batch[i].promise.set_exception(errors[i]);
                            return;
                        }
                        if (!pending[i] || !hosts[i])
                            return;
                        try {
                            auto res = finalizeSiftResult(*hosts[i], *pending[i], batch[i].req, detect_secs[i]);
                            pending[i].reset();
                            batch[i].promise.set_value(std::move(res));
                        } catch (...) {
                            LOG_DEBUG("SlamGpuService: forwarding SIFT completion exception to caller");
                            pending[i].reset();
                            batch[i].promise.set_exception(std::current_exception());
                        }
                    });
                }
                {
                    std::lock_guard lock(sift_mutex);
                    sift_requests_served += batch.size();
                    ++sift_batches_served;
                }
            }
            destroySiftGpuLocked();
        }

        void destroyDepthGpu() noexcept {
            if (depth_stream && !core::gpu_process_teardown_started())
                (void)cudaStreamSynchronize(depth_stream);
            depth_model.reset();
            loaded_depth_weights.clear();
            depth_loaded.store(false, std::memory_order_release);
            if (depth_stream) {
                if (!core::gpu_process_teardown_started()) {
                    try {
                        core::CudaMemoryPool::instance().release_stream(depth_stream);
                    } catch (...) {
                        // LFS-CENSUS-OK(empty-catch): noexcept CUDA stream teardown
                    }
                    (void)cudaStreamDestroy(depth_stream);
                }
                depth_stream = nullptr;
            }
        }

        void ensureDepthStream() {
            if (depth_stream)
                return;
            checkedCuda(cudaGetDevice(&depth_device));
            checkedCuda(cudaSetDevice(depth_device));
            int least_priority = 0;
            int greatest_priority = 0;
            const bool has_priority =
                cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority) == cudaSuccess;
            auto status = has_priority
                              ? cudaStreamCreateWithPriority(&depth_stream, cudaStreamNonBlocking, least_priority)
                              : cudaStreamCreateWithFlags(&depth_stream, cudaStreamNonBlocking);
            if (has_priority && status != cudaSuccess)
                status = cudaStreamCreateWithFlags(&depth_stream, cudaStreamNonBlocking);
            checkedCuda(status);
        }

        bool ensureDepthLoadedOnWorker(const std::filesystem::path& requested_weights,
                                       const std::stop_token stop,
                                       const std::function<void(std::string)>& report_status,
                                       const bool allow_download = true) {
            const auto normalized = canonicalWeightsPath(requested_weights);
            if (depth_model && loaded_depth_weights == normalized)
                return true;

            ensureDepthStream();
            core::CUDAStreamGuard stream_guard(depth_stream);

            const auto default_weights = core::nn::models::defaultDa3WeightsPath();
            const bool uses_default_cache =
                requested_weights.empty() ||
                (!default_weights.empty() && normalized == default_weights.lexically_normal());

            if (uses_default_cache) {
                auto prepared = preprocessing::ensure_da3_weights(
                    allow_download,
                    [stop] { return stop.stop_requested(); },
                    [&](const preprocessing::ModelPreparationPhase phase,
                        const std::uintmax_t done, const std::uintmax_t total) {
                        if (!report_status)
                            return;
                        switch (phase) {
                        case preprocessing::ModelPreparationPhase::Waiting:
                            report_status("Waiting for DA3 weights");
                            break;
                        case preprocessing::ModelPreparationPhase::Downloading:
                            if (total > 0) {
                                const auto pct = static_cast<unsigned>(
                                    std::min<std::uintmax_t>(100, (done * 100) / total));
                                report_status(std::format("Downloading DA3 ({}%)", pct));
                            } else {
                                report_status("Downloading DA3");
                            }
                            break;
                        case preprocessing::ModelPreparationPhase::Verifying:
                            report_status("Verifying DA3 weights");
                            break;
                        }
                    });
                if (!prepared) {
                    if (stop.stop_requested() || prepared.error().code() == lfs::ErrorCode::Cancelled)
                        return false;
                    throw std::runtime_error(std::string(prepared.error().detail()));
                }
                if (report_status)
                    report_status("Loading DA3METRIC-LARGE");
                if (depth_model) {
                    (void)cudaStreamSynchronize(depth_stream);
                    depth_model.reset();
                    depth_loaded.store(false, std::memory_order_release);
                }
                auto loaded = core::nn::models::Da3Metric::load(*prepared, core::Device::CUDA);
                if (!loaded)
                    throw std::runtime_error(std::string(loaded.error().detail()));
                depth_model = std::move(*loaded);
                loaded_depth_weights = normalized;
                depth_loaded.store(true, std::memory_order_release);
                std::lock_guard lock(depth_mutex);
                ++depth_instances_allocated;
                return true;
            }
            if (!core::native_fs::is_regular_file(requested_weights))
                throw std::runtime_error("DA3METRIC-LARGE native weights are missing: " +
                                         core::path_to_utf8(requested_weights));
            if (report_status)
                report_status("Loading DA3METRIC-LARGE");
            if (depth_model) {
                (void)cudaStreamSynchronize(depth_stream);
                depth_model.reset();
                depth_loaded.store(false, std::memory_order_release);
            }
            auto loaded = core::nn::models::Da3Metric::load(requested_weights, core::Device::CUDA);
            if (!loaded)
                throw std::runtime_error(std::string(loaded.error().detail()));
            depth_model = std::move(*loaded);
            loaded_depth_weights = normalized;
            depth_loaded.store(true, std::memory_order_release);
            std::lock_guard lock(depth_mutex);
            ++depth_instances_allocated;
            return true;
        }

        CalibProbeResult runCalibProbeOnWorker(const CalibProbeRequest& req) {
            CalibProbeResult res;
            if (req.stop.stop_requested() || req.rgb_frames.empty())
                return res;

            const auto default_weights = core::nn::models::defaultAnyCalibWeightsPath();
            std::filesystem::path weights_path = req.weights;
            const bool uses_default_cache =
                weights_path.empty() ||
                (!default_weights.empty() &&
                 weights_path.lexically_normal() == default_weights.lexically_normal());
            if (weights_path.empty())
                weights_path = default_weights;
            std::error_code wec;
            if (weights_path.empty() || !core::native_fs::is_regular_file(weights_path, wec))
                return res;

            ensureDepthStream();
            core::CUDAStreamGuard stream_guard(depth_stream);
            if (req.report_status)
                req.report_status("Estimating camera intrinsics (AnyCalib)");

            std::optional<core::nn::models::AnyCalib> loaded;
            if (uses_default_cache) {
                auto prepared = preprocessing::ensure_anycalib_weights(
                    /*allow_download=*/false,
                    [stop = req.stop] { return stop.stop_requested(); });
                if (!prepared)
                    return res;
                auto res_load = core::nn::models::AnyCalib::load(*prepared, core::Device::CUDA);
                if (!res_load)
                    return res;
                loaded.emplace(std::move(*res_load));
            } else {
                auto res_load = core::nn::models::AnyCalib::load(weights_path, core::Device::CUDA);
                if (!res_load)
                    return res;
                loaded.emplace(std::move(*res_load));
            }

            std::vector<double> sp_focal_ratios, sp_hfovs, sp_vfovs, sp_rms_errs;
            std::vector<double> sr_focal_ratios, sr_k1s, sr_hfovs, sr_vfovs, sr_rms_errs;
            sp_focal_ratios.reserve(req.rgb_frames.size());
            sr_focal_ratios.reserve(req.rgb_frames.size());

            core::nn::models::AnyCalibFitOptions fit_sp;
            fit_sp.model = core::nn::models::AnyCalibCameraModel::SimplePinhole;
            fit_sp.fix_principal_point = true;
            std::vector<core::nn::models::AnyCalibOutputs> views;
            std::vector<double> dx, dy;
            auto median_of = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
            };

            core::nn::models::AnyCalibFitOptions fit_sr1;
            fit_sr1.model = core::nn::models::AnyCalibCameraModel::SimpleRadial;
            fit_sr1.num_radial_coeffs = 1;
            fit_sr1.fix_principal_point = true;

            for (const auto& frame : req.rgb_frames) {
                if (req.stop.stop_requested() || !frame.is_valid())
                    break;
                core::Tensor gpu_in = frame;
                if (gpu_in.device() == core::Device::CUDA) {
                    gpu_in.sync_to_stream(depth_stream);
                } else {
                    gpu_in = gpu_in.to(core::Device::CUDA, depth_stream);
                }
                if (gpu_in.ndim() != 3 || gpu_in.shape()[0] != 3)
                    continue;
                if (gpu_in.dtype() != core::DataType::Float32)
                    gpu_in = gpu_in.to(core::DataType::Float32);
                const int h = static_cast<int>(gpu_in.shape()[1]);
                const int w = static_cast<int>(gpu_in.shape()[2]);
                auto out = loaded->forward(gpu_in.unsqueeze(0), fit_sp);
                if (!out || !out->intrinsics.valid)
                    continue;
                if (!req.fix_principal_point) {
                    auto free_center = fit_sp;
                    free_center.fix_principal_point = false;
                    const auto fit = core::nn::models::AnyCalib::fit_camera(
                        out->rays, w, h, out->scale_x, out->scale_y, out->shift_x, out->shift_y, free_center);
                    if (fit && fit->valid && std::isfinite(fit->cx) && std::isfinite(fit->cy)) {
                        dx.push_back(fit->cx / w - 0.5);
                        dy.push_back(fit->cy / h - 0.5);
                    }
                }
                views.push_back(std::move(*out));
            }

            // Robust shared optical center with a zero-offset prior. Shrink
            // uncertain estimates according to the between-view dispersion.
            if (dx.size() >= 3 && dx.size() * 2 > views.size()) {
                const double mx = median_of(dx), my = median_of(dy);
                std::vector<double> deviations;
                for (size_t i = 0; i < dx.size(); ++i)
                    deviations.push_back(std::hypot(dx[i] - mx, dy[i] - my));
                const double scatter = median_of(deviations);
                const double variance = scatter * scatter / dx.size();
                constexpr double prior_sigma = 0.02;
                const double weight = 1.0 / (1.0 + variance / (prior_sigma * prior_sigma));
                std::vector<double> resolution;
                for (const auto& view : views) {
                    const auto& fit = view.intrinsics;
                    const double angular_error = fit.rms_angular_error_deg * std::numbers::pi / 180.0;
                    resolution.push_back(angular_error * 0.5 * (fit.fx / view.orig_width + fit.fy / view.orig_height));
                }
                // Do not move the center by less than the bearing field's own uncertainty.
                if (weight * std::hypot(mx, my) > std::max(median_of(resolution), 2 * std::sqrt(variance)) &&
                    std::hypot(mx, my) < 3 * prior_sigma) {
                    std::vector<core::nn::models::AnyCalibIntrinsics> fits;
                    size_t improved = 0;
                    for (const auto& view : views) {
                        const int w = view.orig_width, h = view.orig_height;
                        fit_sp.fixed_cxcy = {(0.5 + weight * mx) * w, (0.5 + weight * my) * h};
                        auto fit = core::nn::models::AnyCalib::fit_camera(
                            view.rays, w, h, view.scale_x, view.scale_y, view.shift_x, view.shift_y, fit_sp);
                        if (!fit || !fit->valid)
                            break;
                        improved += fit->rms_angular_error_deg < view.intrinsics.rms_angular_error_deg;
                        fits.push_back(*fit);
                    }
                    if (fits.size() == views.size() && improved * 4 >= views.size() * 3) {
                        res.offset_x = weight * mx;
                        res.offset_y = weight * my;
                        for (size_t i = 0; i < views.size(); ++i)
                            views[i].intrinsics = fits[i];
                    }
                }
            }
            for (const auto& view : views) {
                const auto* out = &view;
                const int w = view.orig_width, h = view.orig_height;
                fit_sr1.fixed_cxcy = {(0.5 + res.offset_x) * w, (0.5 + res.offset_y) * h};
                const double diag = std::hypot(static_cast<double>(w), static_cast<double>(h));
                if (!(diag > 1.0))
                    continue;
                const double f_sp = 0.5 * (out->intrinsics.fx + out->intrinsics.fy);
                const double ratio_sp = f_sp / diag;
                if (std::isfinite(ratio_sp) && ratio_sp >= 0.25 && ratio_sp <= 2.5) {
                    sp_focal_ratios.push_back(ratio_sp);
                    sp_hfovs.push_back(out->intrinsics.hfov_deg);
                    sp_vfovs.push_back(out->intrinsics.vfov_deg);
                    sp_rms_errs.push_back(out->intrinsics.rms_angular_error_deg);
                }
                auto radial_fit = core::nn::models::AnyCalib::fit_camera(
                    out->rays, w, h, out->scale_x, out->scale_y, out->shift_x, out->shift_y, fit_sr1);
                if (radial_fit && radial_fit->valid) {
                    const double f_sr = 0.5 * (radial_fit->fx + radial_fit->fy);
                    const double ratio_sr = f_sr / diag;
                    const double k1 = radial_fit->distortion[0];
                    if (std::isfinite(ratio_sr) && ratio_sr >= 0.25 && ratio_sr <= 2.5 &&
                        std::isfinite(k1) && std::abs(k1) <= 0.65) {
                        sr_focal_ratios.push_back(ratio_sr);
                        sr_k1s.push_back(k1);
                        sr_hfovs.push_back(radial_fit->hfov_deg);
                        sr_vfovs.push_back(radial_fit->vfov_deg);
                        sr_rms_errs.push_back(radial_fit->rms_angular_error_deg);
                    }
                }
            }

            (void)cudaStreamSynchronize(depth_stream);
            // AnyCalib goes out of scope immediately here so zero VRAM is retained during SLAM.
            if (!sp_focal_ratios.empty()) {
                const double med_sp_rms = median_of(sp_rms_errs);
                bool prefer_radial = false;
                double med_sr_rms = med_sp_rms;
                double med_sr_k1 = 0.0;
                if (sr_focal_ratios.size() >= 3 && sr_focal_ratios.size() == views.size() &&
                    sr_focal_ratios.size() == sp_focal_ratios.size()) {
                    med_sr_rms = median_of(sr_rms_errs);
                    med_sr_k1 = median_of(sr_k1s);
                    // Only adopt radial distortion prior when SimpleRadial dramatically cuts
                    // bearing-field angular error over pure pinhole (genuine wide/distorted optics).
                    size_t consistent = 0;
                    for (size_t i = 0; i < sr_k1s.size(); ++i) {
                        if (std::abs(sr_k1s[i] - med_sr_k1) < 0.5 * std::abs(med_sr_k1) &&
                            sr_rms_errs[i] < sp_rms_errs[i])
                            ++consistent;
                    }
                    prefer_radial = (consistent * 4 >= views.size() * 3 && med_sr_rms < 0.65 * med_sp_rms &&
                                     std::abs(med_sr_k1) >= 0.05 && std::abs(med_sr_k1) <= 0.45);
                }
                if (prefer_radial) {
                    res.focal_over_diag = median_of(sr_focal_ratios);
                    res.radial_k1 = med_sr_k1;
                    res.has_radial_prior = true;
                    res.hfov_deg = median_of(sr_hfovs);
                    res.vfov_deg = median_of(sr_vfovs);
                    res.rms_angular_error_deg = med_sr_rms;
                    res.views_used = static_cast<int>(sr_focal_ratios.size());
                } else {
                    res.focal_over_diag = median_of(sp_focal_ratios);
                    res.hfov_deg = median_of(sp_hfovs);
                    res.vfov_deg = median_of(sp_vfovs);
                    res.rms_angular_error_deg = med_sp_rms;
                    res.views_used = static_cast<int>(sp_focal_ratios.size());
                }
                res.valid = true;
            }
            return res;
        }

        void depthLoop() {
            for (;;) {
                std::vector<DepthJobItem> batch;
                bool do_release = false;
                {
                    std::unique_lock lock(depth_mutex);
                    depth_cv.wait(lock, [&] {
                        return depth_stop || depth_release_requested || !depth_queue.empty();
                    });
                    if (depth_queue.empty()) {
                        if (depth_release_requested) {
                            do_release = (active_depth_leases == 0);
                            depth_release_requested = false;
                        } else if (depth_stop) {
                            break;
                        }
                    } else {
                        const size_t take = std::min(depth_queue.size(), kMaxDepthBatch);
                        batch.reserve(take);
                        for (size_t i = 0; i < take; ++i) {
                            batch.push_back(std::move(depth_queue.front()));
                            depth_queue.pop_front();
                        }
                    }
                }
                if (do_release) {
                    destroyDepthGpu();
                    continue;
                }
                if (batch.empty())
                    continue;

                size_t infer_count = 0;
                for (auto& job : batch) {
                    if (job.kind == DepthJobItem::Kind::Release ||
                        job.kind == DepthJobItem::Kind::ReleaseIfIdle) {
                        bool allow_release = (job.kind == DepthJobItem::Kind::Release);
                        if (!allow_release) {
                            std::lock_guard lock(depth_mutex);
                            allow_release = (active_depth_leases == 0);
                        }
                        if (allow_release)
                            destroyDepthGpu();
                        job.release_promise.set_value();
                        continue;
                    }
                    if (job.kind == DepthJobItem::Kind::Ensure) {
                        try {
                            const bool ok =
                                ensureDepthLoadedOnWorker(job.req.weights, job.req.stop, job.req.report_status);
                            job.ensure_promise.set_value(ok);
                        } catch (...) {
                            LOG_DEBUG("SlamGpuService: forwarding DA3 ensure exception to caller");
                            job.ensure_promise.set_exception(std::current_exception());
                        }
                        continue;
                    }
                    if (job.kind == DepthJobItem::Kind::CalibProbe) {
                        try {
                            auto res = runCalibProbeOnWorker(job.calib_req);
                            job.calib_promise.set_value(std::move(res));
                        } catch (...) {
                            LOG_DEBUG("SlamGpuService: AnyCalib probe failed");
                            job.calib_promise.set_value(CalibProbeResult{});
                        }
                        continue;
                    }
                    if (job.kind == DepthJobItem::Kind::PlaceDescriptor) {
                        try {
                            NeuralPlaceResult res;
                            if (!job.place_req.stop.stop_requested() &&
                                job.place_req.rgb.is_valid() &&
                                ensureDepthLoadedOnWorker(job.place_req.weights, job.place_req.stop, {})) {
                                core::CUDAStreamGuard stream_guard(depth_stream);
                                core::Tensor gpu_in = job.place_req.rgb;
                                if (gpu_in.device() == core::Device::CUDA) {
                                    gpu_in.sync_to_stream(depth_stream);
                                } else {
                                    gpu_in = gpu_in.to(core::Device::CUDA, depth_stream);
                                }
                                core::Tensor chw_f32;
                                if (gpu_in.ndim() == 3 && gpu_in.shape()[2] == 3 &&
                                    gpu_in.dtype() == core::DataType::UInt8) {
                                    chw_f32 = gpu_in.to(core::DataType::Float32)
                                                  .div(255.0f)
                                                  .permute({2, 0, 1})
                                                  .contiguous();
                                } else if (gpu_in.ndim() == 3 && gpu_in.shape()[0] == 3) {
                                    chw_f32 = gpu_in.dtype() == core::DataType::Float32
                                                  ? gpu_in.contiguous()
                                                  : gpu_in.to(core::DataType::Float32).contiguous();
                                }
                                if (chw_f32.is_valid()) {
                                    auto fill_place_desc = [&](const core::Tensor& enc_gpu) {
                                        if (!enc_gpu.is_valid() || enc_gpu.ndim() != 2 ||
                                            enc_gpu.shape()[0] != 2 ||
                                            enc_gpu.shape()[1] != kNeuralPlaceDescriptorDim)
                                            return;
                                        auto cpu_enc = enc_gpu.contiguous().to(core::Device::CPU, depth_stream);
                                        checkedCuda(cudaStreamSynchronize(depth_stream));
                                        const float* cls = cpu_enc.ptr<float>();
                                        const float* pmean = cls + kNeuralPlaceDescriptorDim;
                                        double cls_n2 = 0.0, mean_n2 = 0.0;
                                        for (size_t d = 0; d < kNeuralPlaceDescriptorDim; ++d) {
                                            cls_n2 += double(cls[d]) * double(cls[d]);
                                            mean_n2 += double(pmean[d]) * double(pmean[d]);
                                        }
                                        if (cls_n2 > 1e-12 && mean_n2 > 1e-12) {
                                            const double inv_cls = 1.0 / std::sqrt(cls_n2);
                                            const double inv_mean = 1.0 / std::sqrt(mean_n2);
                                            double comb_n2 = 0.0;
                                            for (size_t d = 0; d < kNeuralPlaceDescriptorDim; ++d) {
                                                const double v = 0.40 * (double(cls[d]) * inv_cls) +
                                                                 0.60 * (double(pmean[d]) * inv_mean);
                                                res.descriptor[d] = static_cast<float>(v);
                                                comb_n2 += v * v;
                                            }
                                            if (comb_n2 > 1e-12) {
                                                const float inv_c = static_cast<float>(1.0 / std::sqrt(comb_n2));
                                                for (float& v : res.descriptor)
                                                    v *= inv_c;
                                                res.valid = true;
                                            }
                                        }
                                    };
                                    core::Tensor nchw = chw_f32.unsqueeze(0);
                                    if (job.place_req.extract_depth) {
                                        const int orig_h = static_cast<int>(nchw.shape()[2]);
                                        const int orig_w = static_cast<int>(nchw.shape()[3]);
                                        int dh = orig_h;
                                        int dw = orig_w;
                                        constexpr double kMaxDepthPixels = 320.0 * 240.0;
                                        if (double(dh) * double(dw) > kMaxDepthPixels) {
                                            const double sc = std::sqrt(kMaxDepthPixels / (double(dh) * double(dw)));
                                            dh = std::max(64, int(std::lround(double(dh) * sc)));
                                            dw = std::max(64, int(std::lround(double(dw) * sc)));
                                            nchw = core::nn::resize2d_bilinear_antialiased(nchw, dh, dw);
                                        }
                                        core::nn::models::Da3ForwardOptions opts;
                                        opts.num_tokens = std::max(64, job.place_req.tokens);
                                        opts.compute_normal = false;
                                        if (job.place_req.fx > 0.0f && job.place_req.fy > 0.0f &&
                                            orig_w > 0 && orig_h > 0) {
                                            const float sx = static_cast<float>(dw) / static_cast<float>(orig_w);
                                            const float sy = static_cast<float>(dh) / static_cast<float>(orig_h);
                                            opts.intrinsics.fx = job.place_req.fx * sx;
                                            opts.intrinsics.fy = job.place_req.fy * sy;
                                            opts.intrinsics.cx = job.place_req.cx * sx;
                                            opts.intrinsics.cy = job.place_req.cy * sy;
                                        } else {
                                            const float df = 0.85f * std::hypot(float(dw), float(dh));
                                            opts.intrinsics = {df, df, 0.5f * float(dw), 0.5f * float(dh)};
                                        }
                                        auto output = depth_model->forward(nchw, opts);
                                        if (output) {
                                            fill_place_desc(output->global_desc);
                                            auto d_cpu = output->depth.contiguous().to(core::Device::CPU, depth_stream);
                                            auto m_cpu = output->mask.contiguous().to(core::Device::CPU, depth_stream);
                                            checkedCuda(cudaStreamSynchronize(depth_stream));
                                            const size_t npix = size_t(dw) * size_t(dh);
                                            if (d_cpu.is_valid() && m_cpu.is_valid() &&
                                                d_cpu.numel() == npix && m_cpu.numel() == npix) {
                                                const float* dp = d_cpu.ptr<float>();
                                                const float* mp = m_cpu.ptr<float>();
                                                std::vector<float> raw_z(npix, 0.0f);
                                                for (size_t i = 0; i < npix; ++i) {
                                                    if (!(mp[i] > 0.50f))
                                                        continue;
                                                    const float zm = dp[i];
                                                    if (std::isfinite(zm) && zm >= 0.20f && zm <= 120.0f)
                                                        raw_z[i] = zm;
                                                }
                                                // Suppress depth-discontinuity edges so foreground/background
                                                // boundaries never inject corrupted depth priors.
                                                std::vector<float> clean_z(npix, 0.0f);
                                                for (int y = 1; y + 1 < dh; ++y) {
                                                    for (int x = 1; x + 1 < dw; ++x) {
                                                        const size_t idx = size_t(y) * size_t(dw) + size_t(x);
                                                        const float zc = raw_z[idx];
                                                        if (!(zc > 0.0f))
                                                            continue;
                                                        const float zl = raw_z[idx - 1];
                                                        const float zr = raw_z[idx + 1];
                                                        const float zu = raw_z[idx - size_t(dw)];
                                                        const float zd = raw_z[idx + size_t(dw)];
                                                        if (!(zl > 0.0f && zr > 0.0f && zu > 0.0f && zd > 0.0f))
                                                            continue;
                                                        const float max_rel = std::max(
                                                                                  {std::abs(zl - zc), std::abs(zr - zc),
                                                                                   std::abs(zu - zc), std::abs(zd - zc)}) /
                                                                              zc;
                                                        if (max_rel < 0.12f)
                                                            clean_z[idx] = zc;
                                                    }
                                                }
                                                res.depth_w = dw;
                                                res.depth_h = dh;
                                                res.canonical_to_metric = output->canonical_to_metric_scale;
                                                res.encoder_width = output->enc_w;
                                                res.encoder_height = output->enc_h;
                                                res.depth_m = std::move(clean_z);
                                            }
                                        }
                                    } else {
                                        auto enc = depth_model->encode_global_descriptor(
                                            nchw, std::max(64, job.place_req.tokens));
                                        if (enc)
                                            fill_place_desc(*enc);
                                    }
                                }
                            }
                            ++infer_count;
                            job.place_promise.set_value(std::move(res));
                        } catch (...) {
                            LOG_DEBUG("SlamGpuService: place descriptor extraction failed");
                            job.place_promise.set_value(NeuralPlaceResult{});
                        }
                        continue;
                    }
                    try {
                        if (job.req.stop.stop_requested() ||
                            !ensureDepthLoadedOnWorker(job.req.weights, job.req.stop, job.req.report_status,
                                                       job.req.allow_download)) {
                            throw std::runtime_error("DA3METRIC-LARGE inference cancelled");
                        }
                        core::CUDAStreamGuard stream_guard(depth_stream);
                        core::Tensor gpu_input = job.req.input_chw_f32;
                        if (gpu_input.device() == core::Device::CUDA) {
                            gpu_input.sync_to_stream(depth_stream);
                        } else {
                            gpu_input = gpu_input.to(core::Device::CUDA, depth_stream);
                        }
                        core::nn::models::Da3ForwardOptions opts;
                        opts.num_tokens = job.req.depth_tokens;
                        opts.compute_normal = job.req.compute_normal;
                        opts.suppress_depth_edges = true;
                        if (job.req.fx > 0.0f && job.req.fy > 0.0f) {
                            opts.intrinsics = {job.req.fx, job.req.fy, job.req.cx, job.req.cy};
                        }
                        auto output = depth_model->forward(gpu_input.unsqueeze(0), opts);
                        if (!output)
                            throw std::runtime_error(std::string(output.error().detail()));
                        DepthInferResult res;
                        res.depth_cpu = output->depth.contiguous().to(core::Device::CPU, depth_stream);
                        res.mask_cpu = output->mask.contiguous().to(core::Device::CPU, depth_stream);
                        if (output->sky.is_valid())
                            res.sky_cpu = output->sky.contiguous().to(core::Device::CPU, depth_stream);
                        if (output->normal.is_valid())
                            res.normal_cpu = output->normal.contiguous().to(core::Device::CPU, depth_stream);
                        res.metric_scale = output->canonical_to_metric_scale;
                        res.sky_threshold = depth_model->config().sky_threshold;
                        checkedCuda(cudaStreamSynchronize(depth_stream));
                        ++infer_count;
                        job.infer_promise.set_value(std::move(res));
                    } catch (...) {
                        LOG_DEBUG("SlamGpuService: forwarding DA3 inference exception to caller");
                        job.infer_promise.set_exception(std::current_exception());
                    }
                }
                if (infer_count > 0) {
                    std::lock_guard lock(depth_mutex);
                    depth_requests_served += infer_count;
                    ++depth_batches_served;
                }
            }
            destroyDepthGpu();
        }
    };

    SlamGpuService::SiftLease::~SiftLease() {
        if (owner_)
            owner_->releaseSiftLease();
    }
    SlamGpuService::SiftLease::SiftLease(SiftLease&& other) noexcept : owner_(other.owner_) {
        other.owner_ = nullptr;
    }
    SlamGpuService::SiftLease& SlamGpuService::SiftLease::operator=(SiftLease&& other) noexcept {
        if (this == &other)
            return *this;
        if (owner_)
            owner_->releaseSiftLease();
        owner_ = other.owner_;
        other.owner_ = nullptr;
        return *this;
    }

    SlamGpuService::DepthModelLease::~DepthModelLease() {
        if (owner_)
            owner_->releaseDepthLease();
    }
    SlamGpuService::DepthModelLease::DepthModelLease(DepthModelLease&& other) noexcept : owner_(other.owner_) {
        other.owner_ = nullptr;
    }
    SlamGpuService::DepthModelLease& SlamGpuService::DepthModelLease::operator=(DepthModelLease&& other) noexcept {
        if (this == &other)
            return *this;
        if (owner_)
            owner_->releaseDepthLease();
        owner_ = other.owner_;
        other.owner_ = nullptr;
        return *this;
    }

    SlamGpuService::SlamGpuService() : impl_(std::make_unique<Impl>()) {
        core::register_gpu_pre_shutdown_hook([]() noexcept { SlamGpuService::instance().shutdown(); });
    }

    SlamGpuService::~SlamGpuService() {
        shutdown();
    }

    SlamGpuService& SlamGpuService::instance() {
        static SlamGpuService service;
        return service;
    }

    SlamGpuService::SiftLease SlamGpuService::acquireSiftLease() {
        {
            std::lock_guard lock(impl_->sift_mutex);
            ++impl_->active_sift_leases;
            impl_->ensureSiftWorkerLocked();
        }
        return SiftLease(this);
    }

    SlamGpuService::DepthModelLease SlamGpuService::acquireDepthLease() {
        {
            std::lock_guard lock(impl_->depth_mutex);
            ++impl_->active_depth_leases;
            impl_->ensureDepthWorkerLocked();
        }
        return DepthModelLease(this);
    }

    void SlamGpuService::releaseSiftLease() noexcept {
        if (impl_->shutting_down.load(std::memory_order_acquire) || core::gpu_process_teardown_started())
            return;
        bool should_release = false;
        {
            std::lock_guard lock(impl_->sift_mutex);
            if (impl_->active_sift_leases > 0)
                --impl_->active_sift_leases;
            if (impl_->active_sift_leases == 0 && impl_->sift_loaded.load(std::memory_order_acquire)) {
                impl_->sift_release_requested = true;
                should_release = true;
            }
        }
        if (should_release)
            impl_->sift_cv.notify_one();
    }

    void SlamGpuService::releaseDepthLease() noexcept {
        if (impl_->shutting_down.load(std::memory_order_acquire) || core::gpu_process_teardown_started())
            return;
        bool should_release = false;
        {
            std::lock_guard lock(impl_->depth_mutex);
            if (impl_->active_depth_leases > 0)
                --impl_->active_depth_leases;
            if (impl_->active_depth_leases == 0 && impl_->depth_loaded.load(std::memory_order_acquire)) {
                impl_->depth_release_requested = true;
                should_release = true;
            }
        }
        if (should_release)
            impl_->depth_cv.notify_one();
    }

    std::future<SiftExtractResult> SlamGpuService::submitSift(SiftExtractRequest request) {
        std::promise<SiftExtractResult> promise;
        auto future = promise.get_future();
        {
            std::lock_guard lock(impl_->sift_mutex);
            if (impl_->shutting_down.load(std::memory_order_acquire))
                throw std::runtime_error("SLAM GPU service is shutting down");
            impl_->ensureSiftWorkerLocked();
            impl_->sift_release_requested = false;
            impl_->sift_force_release_requested = false;
            impl_->sift_queue.push_back({std::move(request), std::move(promise)});
        }
        impl_->sift_cv.notify_one();
        return future;
    }

    SiftExtractResult SlamGpuService::extractSift(SiftExtractRequest request) {
        return submitSift(std::move(request)).get();
    }

    std::vector<SiftExtractResult> SlamGpuService::extractSiftBatch(std::vector<SiftExtractRequest> requests) {
        std::vector<std::future<SiftExtractResult>> futures;
        futures.reserve(requests.size());
        {
            std::lock_guard lock(impl_->sift_mutex);
            if (impl_->shutting_down.load(std::memory_order_acquire))
                throw std::runtime_error("SLAM GPU service is shutting down");
            impl_->ensureSiftWorkerLocked();
            impl_->sift_release_requested = false;
            impl_->sift_force_release_requested = false;
            for (auto& req : requests) {
                std::promise<SiftExtractResult> promise;
                futures.push_back(promise.get_future());
                impl_->sift_queue.push_back({std::move(req), std::move(promise)});
            }
        }
        impl_->sift_cv.notify_one();
        std::vector<SiftExtractResult> results;
        results.reserve(futures.size());
        for (auto& f : futures)
            results.push_back(f.get());
        return results;
    }

    bool SlamGpuService::ensureDepthModel(const std::filesystem::path& weights,
                                          const std::stop_token stop,
                                          const std::function<void(std::string)>& report_status) {
        std::promise<bool> promise;
        auto future = promise.get_future();
        {
            std::lock_guard lock(impl_->depth_mutex);
            if (impl_->shutting_down.load(std::memory_order_acquire))
                return false;
            impl_->ensureDepthWorkerLocked();
            impl_->depth_release_requested = false;
            Impl::DepthJobItem job;
            job.kind = Impl::DepthJobItem::Kind::Ensure;
            job.req.weights = weights;
            job.req.stop = stop;
            job.req.report_status = report_status;
            job.ensure_promise = std::move(promise);
            impl_->depth_queue.push_back(std::move(job));
        }
        impl_->depth_cv.notify_one();
        return future.get();
    }

    std::future<DepthInferResult> SlamGpuService::submitDepth(DepthInferRequest request) {
        std::promise<DepthInferResult> promise;
        auto future = promise.get_future();
        {
            std::lock_guard lock(impl_->depth_mutex);
            if (impl_->shutting_down.load(std::memory_order_acquire))
                throw std::runtime_error("SLAM GPU service is shutting down");
            impl_->ensureDepthWorkerLocked();
            impl_->depth_release_requested = false;
            Impl::DepthJobItem job;
            job.kind = Impl::DepthJobItem::Kind::Infer;
            const bool urgent = request.high_priority;
            job.req = std::move(request);
            job.infer_promise = std::move(promise);
            if (urgent) {
                auto insert_at = impl_->depth_queue.begin();
                while (insert_at != impl_->depth_queue.end() &&
                       insert_at->kind == Impl::DepthJobItem::Kind::Infer &&
                       insert_at->req.high_priority) {
                    ++insert_at;
                }
                impl_->depth_queue.insert(insert_at, std::move(job));
            } else {
                impl_->depth_queue.push_back(std::move(job));
            }
        }
        impl_->depth_cv.notify_one();
        return future;
    }

    DepthInferResult SlamGpuService::inferDepth(DepthInferRequest request) {
        return submitDepth(std::move(request)).get();
    }

    std::future<NeuralPlaceResult> SlamGpuService::submitPlaceDescriptor(NeuralPlaceRequest request) {
        std::promise<NeuralPlaceResult> promise;
        auto future = promise.get_future();
        {
            std::lock_guard lock(impl_->depth_mutex);
            if (impl_->shutting_down.load(std::memory_order_acquire)) {
                promise.set_value(NeuralPlaceResult{});
                return future;
            }
            impl_->ensureDepthWorkerLocked();
            impl_->depth_release_requested = false;
            Impl::DepthJobItem job;
            job.kind = Impl::DepthJobItem::Kind::PlaceDescriptor;
            job.place_req = std::move(request);
            job.place_promise = std::move(promise);
            impl_->depth_queue.push_back(std::move(job));
        }
        impl_->depth_cv.notify_one();
        return future;
    }

    NeuralPlaceResult SlamGpuService::extractPlaceDescriptor(NeuralPlaceRequest request) {
        return submitPlaceDescriptor(std::move(request)).get();
    }

    std::future<CalibProbeResult> SlamGpuService::submitCalibProbe(CalibProbeRequest request) {
        std::promise<CalibProbeResult> promise;
        auto future = promise.get_future();
        {
            std::lock_guard lock(impl_->depth_mutex);
            if (impl_->shutting_down.load(std::memory_order_acquire)) {
                promise.set_value(CalibProbeResult{});
                return future;
            }
            impl_->ensureDepthWorkerLocked();
            impl_->depth_release_requested = false;
            Impl::DepthJobItem job;
            job.kind = Impl::DepthJobItem::Kind::CalibProbe;
            job.calib_req = std::move(request);
            job.calib_promise = std::move(promise);
            impl_->depth_queue.push_back(std::move(job));
        }
        impl_->depth_cv.notify_one();
        return future;
    }

    CalibProbeResult SlamGpuService::estimateCalibration(CalibProbeRequest request) {
        return submitCalibProbe(std::move(request)).get();
    }

    void SlamGpuService::releaseSift() {
        {
            std::lock_guard lock(impl_->sift_mutex);
            if (impl_->shutting_down.load(std::memory_order_acquire) || impl_->sift_stop ||
                !impl_->sift_thread.joinable())
                return;
            impl_->sift_force_release_requested = true;
        }
        impl_->sift_cv.notify_one();
    }

    void SlamGpuService::releaseDepthModel() {
        std::future<void> done;
        {
            std::lock_guard lock(impl_->depth_mutex);
            if (impl_->shutting_down.load(std::memory_order_acquire) || impl_->depth_stop ||
                !impl_->depth_thread.joinable())
                return;
            Impl::DepthJobItem job;
            job.kind = Impl::DepthJobItem::Kind::Release;
            done = job.release_promise.get_future();
            impl_->depth_queue.push_back(std::move(job));
        }
        impl_->depth_cv.notify_one();
        done.wait();
    }

    void SlamGpuService::releaseIdleResources() {
        bool rel_sift = false;
        std::future<void> depth_done;
        {
            std::lock_guard lock(impl_->sift_mutex);
            if (!impl_->shutting_down.load(std::memory_order_acquire) && !impl_->sift_stop &&
                impl_->sift_thread.joinable() && impl_->active_sift_leases == 0 &&
                impl_->sift_loaded.load(std::memory_order_acquire)) {
                impl_->sift_release_requested = true;
                rel_sift = true;
            }
        }
        if (rel_sift)
            impl_->sift_cv.notify_one();
        {
            std::lock_guard lock(impl_->depth_mutex);
            if (!impl_->shutting_down.load(std::memory_order_acquire) && !impl_->depth_stop &&
                impl_->depth_thread.joinable() && impl_->active_depth_leases == 0 &&
                impl_->depth_loaded.load(std::memory_order_acquire)) {
                Impl::DepthJobItem job;
                job.kind = Impl::DepthJobItem::Kind::ReleaseIfIdle;
                depth_done = job.release_promise.get_future();
                impl_->depth_queue.push_back(std::move(job));
            }
        }
        if (depth_done.valid()) {
            impl_->depth_cv.notify_one();
            depth_done.wait();
        }
    }

    SlamGpuServiceStats SlamGpuService::stats() const {
        SlamGpuServiceStats out;
        {
            std::lock_guard lock(impl_->sift_mutex);
            out.active_sift_leases = impl_->active_sift_leases;
            out.sift_instances_allocated = impl_->sift_instances_allocated;
            out.sift_requests_served = impl_->sift_requests_served;
            out.sift_batches_served = impl_->sift_batches_served;
            out.sift_loaded = impl_->sift_loaded.load(std::memory_order_acquire);
        }
        {
            std::lock_guard lock(impl_->depth_mutex);
            out.active_depth_leases = impl_->active_depth_leases;
            out.depth_instances_allocated = impl_->depth_instances_allocated;
            out.depth_requests_served = impl_->depth_requests_served;
            out.depth_batches_served = impl_->depth_batches_served;
            out.depth_loaded = impl_->depth_loaded.load(std::memory_order_acquire);
        }
        return out;
    }

    void SlamGpuService::shutdown() noexcept {
        if (impl_->shutting_down.exchange(true, std::memory_order_acq_rel))
            return;
        {
            std::lock_guard lock(impl_->sift_mutex);
            impl_->sift_stop = true;
        }
        impl_->sift_cv.notify_all();
        if (impl_->sift_thread.joinable())
            impl_->sift_thread.join();

        {
            std::lock_guard lock(impl_->depth_mutex);
            impl_->depth_stop = true;
        }
        impl_->depth_cv.notify_all();
        if (impl_->depth_thread.joinable())
            impl_->depth_thread.join();
    }

} // namespace lfs::slam
