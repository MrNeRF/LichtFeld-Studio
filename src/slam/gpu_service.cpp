/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "gpu_service.hpp"

#include "cuda/sift_preprocess.cuh"
#include "physical_observation.hpp"

#include <core/crash_handler.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/nn/models/moge.hpp>
#include <core/nn/models/moge_default.hpp>
#include <core/path_utils.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <core/tensor/internal/memory_pool.hpp>
#include <cuda_runtime.h>
#include <popsift/features.h>
#include <popsift/popsift.h>
#include <popsift/sift_extremum.h>
#include <preprocessing/preprocess.hpp>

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
        constexpr size_t kMaxSiftBatch = 4;
        constexpr size_t kMaxMogeBatch = 4;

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
                               SiftFingerprint* fingerprint) {
            if (features.getDroppedExtremaCount() != 0)
                throw std::runtime_error("SIFT detector capacity exceeded");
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

            std::vector<PhysicalObservationPixel> pixels;
            pixels.reserve(points.size());
            for (size_t i = 0; i < points.size(); ++i)
                pixels.push_back({uint32_t(i), 0, points[i].pt.x, points[i].pt.y});
            const auto groups = physicalObservationGroups(pixels);
            for (size_t i = 0; i < points.size(); ++i)
                points[i].class_id = int(groups[i]);
        }

        std::filesystem::path canonicalWeightsPath(const std::filesystem::path& weights) {
            if (weights.empty())
                return core::nn::models::defaultMogeWeightsPath().lexically_normal();
            return weights.lexically_normal();
        }
    } // namespace

    struct SlamGpuService::Impl {
        struct SiftJobItem {
            SiftExtractRequest req;
            std::promise<SiftExtractResult> promise;
        };
        struct MogeJobItem {
            enum class Kind { Infer,
                              Ensure,
                              Release,
                              ReleaseIfIdle };
            Kind kind = Kind::Infer;
            MogeInferRequest req;
            std::promise<MogeInferResult> infer_promise;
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

        // Shared MoGe-3 worker state.
        mutable std::mutex moge_mutex;
        std::condition_variable moge_cv;
        std::deque<MogeJobItem> moge_queue;
        bool moge_release_requested = false;
        bool moge_stop = false;
        std::jthread moge_thread;
        std::optional<core::nn::models::Moge> moge_model;
        std::filesystem::path loaded_moge_weights;
        cudaStream_t moge_stream = nullptr;
        int moge_device = 0;
        size_t active_moge_leases = 0;
        size_t moge_instances_allocated = 0;
        size_t moge_requests_served = 0;
        size_t moge_batches_served = 0;
        std::atomic_bool moge_loaded{false};

        std::atomic_bool shutting_down{false};

        void ensureSiftWorkerLocked() {
            if (sift_thread.joinable() || shutting_down.load(std::memory_order_acquire))
                return;
            sift_stop = false;
            sift_thread = std::jthread([this] { siftLoop(); });
        }

        void ensureMogeWorkerLocked() {
            if (moge_thread.joinable() || shutting_down.load(std::memory_order_acquire))
                return;
            moge_stop = false;
            moge_thread = std::jthread([this] { mogeLoop(); });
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
            c.setMaxExtrema(200000);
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
            const auto preprocess_start = std::chrono::steady_clock::now();
            const cudaStream_t dedicated = sift_streams[stream_index % sift_streams.size()];
            const cudaStream_t stream = dedicated ? dedicated : rgb.stream();
            core::CUDAStreamGuard stream_guard(stream);
            if (dedicated && rgb.device() == core::Device::CUDA)
                rgb.sync_to_stream(stream);
            const auto gpu_rgb = (rgb.device() == core::Device::CUDA ? rgb : rgb.to(core::Device::CUDA, stream));
            const bool direct_hwc_u8 =
                gpu_rgb.ndim() == 3 && gpu_rgb.shape()[2] == 3 &&
                gpu_rgb.dtype() == core::DataType::UInt8 && gpu_rgb.is_contiguous();
            const int source_height = int(gpu_rgb.shape()[0]);
            const int source_width = int(gpu_rgb.shape()[1]);
            int extract_width = source_width;
            int extract_height = source_height;
            if (cfg.feature_extract_width > 0 && cfg.feature_extract_width < source_width) {
                extract_width = cfg.feature_extract_width & ~1;
                extract_height = std::max(2, (source_height * extract_width / source_width) & ~1);
            }
            core::Tensor gray;
            if (direct_hwc_u8) {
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
                              &out.fingerprint);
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
                        const size_t take = std::min(sift_queue.size(), kMaxSiftBatch);
                        batch.reserve(take);
                        for (size_t i = 0; i < take; ++i) {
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

                const TrackingExtractConfig cfg = trackingExtractConfig();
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
                    for (size_t i = 0; i < batch.size(); ++i) {
                        if (errors[i]) {
                            batch[i].promise.set_exception(errors[i]);
                            continue;
                        }
                        if (!pending[i] || !hosts[i])
                            continue;
                        try {
                            if (batch[i].req.allow_low_texture_boost && hosts[i]->getFeatureCount() < 260 &&
                                cfg.sift_dog_threshold > 0.0035f) {
                                boostLowTextureSift(*pending[i], hosts[i], cfg, detect_secs[i]);
                            }
                            auto res = finalizeSiftResult(*hosts[i], *pending[i], batch[i].req, detect_secs[i]);
                            pending[i].reset();
                            batch[i].promise.set_value(std::move(res));
                        } catch (...) {
                            LOG_DEBUG("SlamGpuService: forwarding SIFT completion exception to caller");
                            pending[i].reset();
                            batch[i].promise.set_exception(std::current_exception());
                        }
                    }
                }
                {
                    std::lock_guard lock(sift_mutex);
                    sift_requests_served += batch.size();
                    ++sift_batches_served;
                }
            }
            destroySiftGpuLocked();
        }

        void destroyMogeGpu() noexcept {
            if (moge_stream && !core::gpu_process_teardown_started())
                (void)cudaStreamSynchronize(moge_stream);
            moge_model.reset();
            loaded_moge_weights.clear();
            moge_loaded.store(false, std::memory_order_release);
            if (moge_stream) {
                if (!core::gpu_process_teardown_started()) {
                    try {
                        core::CudaMemoryPool::instance().release_stream(moge_stream);
                    } catch (...) {
                        // LFS-CENSUS-OK(empty-catch): noexcept CUDA stream teardown
                    }
                    (void)cudaStreamDestroy(moge_stream);
                }
                moge_stream = nullptr;
            }
        }

        void ensureMogeStream() {
            if (moge_stream)
                return;
            checkedCuda(cudaGetDevice(&moge_device));
            checkedCuda(cudaSetDevice(moge_device));
            int least_priority = 0;
            int greatest_priority = 0;
            const bool has_priority =
                cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority) == cudaSuccess;
            auto status = has_priority
                              ? cudaStreamCreateWithPriority(&moge_stream, cudaStreamNonBlocking, least_priority)
                              : cudaStreamCreateWithFlags(&moge_stream, cudaStreamNonBlocking);
            if (has_priority && status != cudaSuccess)
                status = cudaStreamCreateWithFlags(&moge_stream, cudaStreamNonBlocking);
            checkedCuda(status);
        }

        bool ensureMogeLoadedOnWorker(const std::filesystem::path& requested_weights,
                                      const std::stop_token stop,
                                      const std::function<void(std::string)>& report_status) {
            const auto normalized = canonicalWeightsPath(requested_weights);
            if (moge_model && loaded_moge_weights == normalized)
                return true;

            ensureMogeStream();
            core::CUDAStreamGuard stream_guard(moge_stream);

            const auto default_weights = core::nn::models::defaultMogeWeightsPath();
            const bool uses_default_cache =
                requested_weights.empty() ||
                (!default_weights.empty() && normalized == default_weights.lexically_normal());

            if (uses_default_cache) {
                auto prepared = preprocessing::ensure_moge_weights(
                    true,
                    [stop] { return stop.stop_requested(); },
                    [&](const preprocessing::ModelPreparationPhase phase,
                        const std::uintmax_t done, const std::uintmax_t total) {
                        if (!report_status)
                            return;
                        switch (phase) {
                        case preprocessing::ModelPreparationPhase::Waiting:
                            report_status("Waiting for MoGe-3 weights");
                            break;
                        case preprocessing::ModelPreparationPhase::Downloading:
                            if (total > 0) {
                                const auto pct = static_cast<unsigned>(
                                    std::min<std::uintmax_t>(100, (done * 100) / total));
                                report_status(std::format("Downloading MoGe-3 ({}%)", pct));
                            } else {
                                report_status("Downloading MoGe-3");
                            }
                            break;
                        case preprocessing::ModelPreparationPhase::Verifying:
                            report_status("Verifying MoGe-3 weights");
                            break;
                        }
                    });
                if (!prepared) {
                    if (stop.stop_requested() || prepared.error().code() == lfs::ErrorCode::Cancelled)
                        return false;
                    throw std::runtime_error(std::string(prepared.error().detail()));
                }
                if (report_status)
                    report_status("Loading MoGe-3");
                if (moge_model) {
                    (void)cudaStreamSynchronize(moge_stream);
                    moge_model.reset();
                    moge_loaded.store(false, std::memory_order_release);
                }
                auto loaded = core::nn::models::Moge::load(*prepared, core::Device::CUDA);
                if (!loaded)
                    throw std::runtime_error(std::string(loaded.error().detail()));
                moge_model = std::move(*loaded);
                loaded_moge_weights = normalized;
                moge_loaded.store(true, std::memory_order_release);
                std::lock_guard lock(moge_mutex);
                ++moge_instances_allocated;
                return true;
            }
            if (!core::native_fs::is_regular_file(requested_weights))
                throw std::runtime_error("MoGe-3 native weights are missing: " +
                                         core::path_to_utf8(requested_weights));
            if (report_status)
                report_status("Loading MoGe-3");
            if (moge_model) {
                (void)cudaStreamSynchronize(moge_stream);
                moge_model.reset();
                moge_loaded.store(false, std::memory_order_release);
            }
            auto loaded = core::nn::models::Moge::load(requested_weights, core::Device::CUDA);
            if (!loaded)
                throw std::runtime_error(std::string(loaded.error().detail()));
            moge_model = std::move(*loaded);
            loaded_moge_weights = normalized;
            moge_loaded.store(true, std::memory_order_release);
            std::lock_guard lock(moge_mutex);
            ++moge_instances_allocated;
            return true;
        }

        void mogeLoop() {
            for (;;) {
                std::vector<MogeJobItem> batch;
                bool do_release = false;
                {
                    std::unique_lock lock(moge_mutex);
                    moge_cv.wait(lock, [&] {
                        return moge_stop || moge_release_requested || !moge_queue.empty();
                    });
                    if (moge_queue.empty()) {
                        if (moge_release_requested) {
                            do_release = (active_moge_leases == 0);
                            moge_release_requested = false;
                        } else if (moge_stop) {
                            break;
                        }
                    } else {
                        const size_t take = std::min(moge_queue.size(), kMaxMogeBatch);
                        batch.reserve(take);
                        for (size_t i = 0; i < take; ++i) {
                            batch.push_back(std::move(moge_queue.front()));
                            moge_queue.pop_front();
                        }
                    }
                }
                if (do_release) {
                    destroyMogeGpu();
                    continue;
                }
                if (batch.empty())
                    continue;

                size_t infer_count = 0;
                for (auto& job : batch) {
                    if (job.kind == MogeJobItem::Kind::Release ||
                        job.kind == MogeJobItem::Kind::ReleaseIfIdle) {
                        bool allow_release = (job.kind == MogeJobItem::Kind::Release);
                        if (!allow_release) {
                            std::lock_guard lock(moge_mutex);
                            allow_release = (active_moge_leases == 0);
                        }
                        if (allow_release)
                            destroyMogeGpu();
                        job.release_promise.set_value();
                        continue;
                    }
                    if (job.kind == MogeJobItem::Kind::Ensure) {
                        try {
                            const bool ok =
                                ensureMogeLoadedOnWorker(job.req.weights, job.req.stop, job.req.report_status);
                            job.ensure_promise.set_value(ok);
                        } catch (...) {
                            LOG_DEBUG("SlamGpuService: forwarding MoGe ensure exception to caller");
                            job.ensure_promise.set_exception(std::current_exception());
                        }
                        continue;
                    }
                    try {
                        if (job.req.stop.stop_requested() ||
                            !ensureMogeLoadedOnWorker(job.req.weights, job.req.stop, job.req.report_status)) {
                            throw std::runtime_error("MoGe-3 inference cancelled");
                        }
                        core::CUDAStreamGuard stream_guard(moge_stream);
                        core::Tensor gpu_input = job.req.input_chw_f32;
                        if (gpu_input.device() == core::Device::CUDA) {
                            gpu_input.sync_to_stream(moge_stream);
                        } else {
                            gpu_input = gpu_input.to(core::Device::CUDA, moge_stream);
                        }
                        auto output = moge_model->forward(gpu_input.unsqueeze(0), job.req.depth_tokens);
                        if (!output)
                            throw std::runtime_error(std::string(output.error().detail()));
                        MogeInferResult res;
                        res.points_cpu = output->points.contiguous().to(core::Device::CPU, moge_stream);
                        res.mask_cpu = output->mask.contiguous().to(core::Device::CPU, moge_stream);
                        res.normal_cpu = output->normal.contiguous().to(core::Device::CPU, moge_stream);
                        auto scale_cpu = output->metric_scale.contiguous().to(core::Device::CPU, moge_stream);
                        checkedCuda(cudaStreamSynchronize(moge_stream));
                        res.metric_scale = scale_cpu.ptr<float>()[0];
                        ++infer_count;
                        job.infer_promise.set_value(std::move(res));
                    } catch (...) {
                        LOG_DEBUG("SlamGpuService: forwarding MoGe inference exception to caller");
                        job.infer_promise.set_exception(std::current_exception());
                    }
                }
                if (infer_count > 0) {
                    std::lock_guard lock(moge_mutex);
                    moge_requests_served += infer_count;
                    ++moge_batches_served;
                }
            }
            destroyMogeGpu();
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

    SlamGpuService::MogeLease::~MogeLease() {
        if (owner_)
            owner_->releaseMogeLease();
    }
    SlamGpuService::MogeLease::MogeLease(MogeLease&& other) noexcept : owner_(other.owner_) {
        other.owner_ = nullptr;
    }
    SlamGpuService::MogeLease& SlamGpuService::MogeLease::operator=(MogeLease&& other) noexcept {
        if (this == &other)
            return *this;
        if (owner_)
            owner_->releaseMogeLease();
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

    SlamGpuService::MogeLease SlamGpuService::acquireMogeLease() {
        {
            std::lock_guard lock(impl_->moge_mutex);
            ++impl_->active_moge_leases;
            impl_->ensureMogeWorkerLocked();
        }
        return MogeLease(this);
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

    void SlamGpuService::releaseMogeLease() noexcept {
        if (impl_->shutting_down.load(std::memory_order_acquire) || core::gpu_process_teardown_started())
            return;
        bool should_release = false;
        {
            std::lock_guard lock(impl_->moge_mutex);
            if (impl_->active_moge_leases > 0)
                --impl_->active_moge_leases;
            if (impl_->active_moge_leases == 0 && impl_->moge_loaded.load(std::memory_order_acquire)) {
                impl_->moge_release_requested = true;
                should_release = true;
            }
        }
        if (should_release)
            impl_->moge_cv.notify_one();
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

    bool SlamGpuService::ensureMoge(const std::filesystem::path& weights,
                                    const std::stop_token stop,
                                    const std::function<void(std::string)>& report_status) {
        std::promise<bool> promise;
        auto future = promise.get_future();
        {
            std::lock_guard lock(impl_->moge_mutex);
            if (impl_->shutting_down.load(std::memory_order_acquire))
                return false;
            impl_->ensureMogeWorkerLocked();
            impl_->moge_release_requested = false;
            Impl::MogeJobItem job;
            job.kind = Impl::MogeJobItem::Kind::Ensure;
            job.req.weights = weights;
            job.req.stop = stop;
            job.req.report_status = report_status;
            job.ensure_promise = std::move(promise);
            impl_->moge_queue.push_back(std::move(job));
        }
        impl_->moge_cv.notify_one();
        return future.get();
    }

    std::future<MogeInferResult> SlamGpuService::submitMoge(MogeInferRequest request) {
        std::promise<MogeInferResult> promise;
        auto future = promise.get_future();
        {
            std::lock_guard lock(impl_->moge_mutex);
            if (impl_->shutting_down.load(std::memory_order_acquire))
                throw std::runtime_error("SLAM GPU service is shutting down");
            impl_->ensureMogeWorkerLocked();
            impl_->moge_release_requested = false;
            Impl::MogeJobItem job;
            job.kind = Impl::MogeJobItem::Kind::Infer;
            job.req = std::move(request);
            job.infer_promise = std::move(promise);
            impl_->moge_queue.push_back(std::move(job));
        }
        impl_->moge_cv.notify_one();
        return future;
    }

    MogeInferResult SlamGpuService::inferMoge(MogeInferRequest request) {
        return submitMoge(std::move(request)).get();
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

    void SlamGpuService::releaseMoge() {
        std::future<void> done;
        {
            std::lock_guard lock(impl_->moge_mutex);
            if (impl_->shutting_down.load(std::memory_order_acquire) || impl_->moge_stop ||
                !impl_->moge_thread.joinable())
                return;
            Impl::MogeJobItem job;
            job.kind = Impl::MogeJobItem::Kind::Release;
            done = job.release_promise.get_future();
            impl_->moge_queue.push_back(std::move(job));
        }
        impl_->moge_cv.notify_one();
        done.wait();
    }

    void SlamGpuService::releaseIdleResources() {
        bool rel_sift = false;
        std::future<void> moge_done;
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
            std::lock_guard lock(impl_->moge_mutex);
            if (!impl_->shutting_down.load(std::memory_order_acquire) && !impl_->moge_stop &&
                impl_->moge_thread.joinable() && impl_->active_moge_leases == 0 &&
                impl_->moge_loaded.load(std::memory_order_acquire)) {
                Impl::MogeJobItem job;
                job.kind = Impl::MogeJobItem::Kind::ReleaseIfIdle;
                moge_done = job.release_promise.get_future();
                impl_->moge_queue.push_back(std::move(job));
            }
        }
        if (moge_done.valid()) {
            impl_->moge_cv.notify_one();
            moge_done.wait();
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
            std::lock_guard lock(impl_->moge_mutex);
            out.active_moge_leases = impl_->active_moge_leases;
            out.moge_instances_allocated = impl_->moge_instances_allocated;
            out.moge_requests_served = impl_->moge_requests_served;
            out.moge_batches_served = impl_->moge_batches_served;
            out.moge_loaded = impl_->moge_loaded.load(std::memory_order_acquire);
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
            std::lock_guard lock(impl_->moge_mutex);
            impl_->moge_stop = true;
        }
        impl_->moge_cv.notify_all();
        if (impl_->moge_thread.joinable())
            impl_->moge_thread.join();
    }

} // namespace lfs::slam
