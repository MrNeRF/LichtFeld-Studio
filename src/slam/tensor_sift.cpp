/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "tensor_sift.hpp"
#include "cuda/sift_preprocess.cuh"
#include "physical_observation.hpp"
#include "video.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <core/crash_handler.hpp>
#include <core/tensor.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <cuda_runtime.h>
#include <mutex>
#include <numeric>
#include <optional>
#include <popsift/features.h>
#include <popsift/popsift.h>
#include <popsift/sift_extremum.h>
#include <slam/session.hpp>
#include <stdexcept>
#include <tuple>
namespace lfs::slam {
    namespace {
        std::mutex sift_mutex;
        std::mutex extract_config_mutex;
        TrackingExtractConfig g_extract_config;
        std::mutex g_preprocess_streams_mutex;
        cudaStream_t g_preprocess_streams[2] = {};
        void checked(cudaError_t status) {
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
        }

        void teardownPreprocessStreams() noexcept {
            std::lock_guard lock(g_preprocess_streams_mutex);
            for (cudaStream_t& stream : g_preprocess_streams) {
                if (stream) {
                    if (!core::gpu_process_teardown_started()) {
                        (void)cudaStreamSynchronize(stream);
                        (void)cudaStreamDestroy(stream);
                    }
                    stream = nullptr;
                }
            }
        }

        const bool g_preprocess_streams_teardown_registered = [] {
            core::register_gpu_pre_shutdown_hook(teardownPreprocessStreams);
            return true;
        }();

        void ensurePreprocessStreams() {
            (void)g_preprocess_streams_teardown_registered;
            std::lock_guard lock(g_preprocess_streams_mutex);
            if (g_preprocess_streams[0])
                return;
            int least_priority = 0;
            int greatest_priority = 0;
            const bool has_priority = cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority) == cudaSuccess;
            for (cudaStream_t& stream : g_preprocess_streams) {
                if (!has_priority || cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest_priority) != cudaSuccess)
                    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            }
        }

        struct PendingExtract {
            core::Tensor gray;
            std::unique_ptr<SiftJob> job;
            cudaEvent_t ready = nullptr;
            int source_width = 0, source_height = 0, extract_width = 0, extract_height = 0;
            double preprocess_seconds = 0;
            PendingExtract() { checked(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming)); }
            ~PendingExtract() {
                if (ready && !core::gpu_process_teardown_started())
                    (void)cudaEventDestroy(ready);
            }
            PendingExtract(const PendingExtract&) = delete;
            PendingExtract& operator=(const PendingExtract&) = delete;
            PendingExtract(PendingExtract&& other) noexcept
                : gray(std::move(other.gray)), job(std::move(other.job)), ready(other.ready), source_width(other.source_width), source_height(other.source_height), extract_width(other.extract_width), extract_height(other.extract_height), preprocess_seconds(other.preprocess_seconds) {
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

        void hostFeatures(popsift::FeaturesHost& features, int source_width, int source_height,
                          int extract_width, int extract_height, std::vector<Keypoint>& points,
                          DescriptorMatrix& descriptors, bool canonical_order,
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
                int level = std::clamp(int(std::lround(3 * std::log2(sigma / 1.6f))), 0, 11);
                if (f.num_ori)
                    ++extrema;
                for (int o = 0; o < f.num_ori; ++o) {
                    if (!f.desc[o] || !std::isfinite(f.orientation[o]))
                        throw std::runtime_error("Invalid SIFT descriptor orientation");
                    float angle = f.orientation[o] * float(180 / M_PI);
                    if (angle < 0)
                        angle += 360;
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
                    float norm = 0;
                    for (size_t j = 0; j < kRootSiftDim; ++j) {
                        float v = rows[r]->features[j];
                        if (!std::isfinite(v) || v < 0)
                            throw std::runtime_error("Invalid RootSIFT descriptor");
                        destination[j] = v;
                        norm += v * v;
                    }
                    if (std::abs(norm - 1) > 0.02f)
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
                descriptors.quantize();
            }
            std::vector<PhysicalObservationPixel> pixels;
            pixels.reserve(points.size());
            for (size_t i = 0; i < points.size(); ++i)
                pixels.push_back({uint32_t(i), 0, points[i].pt.x, points[i].pt.y});
            const auto groups = physicalObservationGroups(pixels);
            for (size_t i = 0; i < points.size(); ++i)
                points[i].class_id = int(groups[i]);
        }
    } // namespace
    void setTrackingExtractConfig(const TrackingExtractConfig& config) {
        std::lock_guard lock(extract_config_mutex);
        g_extract_config = config;
    }
    void applyTrackingExtractOptions(int feature_extract_width, int sift_octaves, int sift_filter_max_extrema,
                                     bool sift_pipeline_overlap, bool tracker_cpu_affinity) {
        TrackingExtractConfig config;
        config.feature_extract_width = feature_extract_width;
        config.sift_octaves = sift_octaves;
        config.sift_filter_max_extrema = sift_filter_max_extrema;
        config.sift_pipeline_overlap = sift_pipeline_overlap;
        config.tracker_cpu_affinity = tracker_cpu_affinity;
        setTrackingExtractConfig(config);
    }
    TrackingExtractConfig trackingExtractConfig() {
        std::lock_guard lock(extract_config_mutex);
        return g_extract_config;
    }
    void applyTrackingBudget(const Options& options) {
        if (options.feature_extract_width < 0 ||
            (options.feature_extract_width > 0 &&
             (options.feature_extract_width < 640 || options.feature_extract_width > options.processing_width)))
            throw std::invalid_argument("feature_extract_width must be 0 or in [640, processing width]");
        if (options.sift_octaves < 1 || options.sift_octaves > 6)
            throw std::invalid_argument("sift_octaves must be between 1 and 6");
        if (options.sift_filter_max_extrema < 500 || options.sift_filter_max_extrema > 10000)
            throw std::invalid_argument("sift_filter_max_extrema must be between 500 and 10000");
        applyTrackingExtractOptions(options.feature_extract_width, options.sift_octaves,
                                    options.sift_filter_max_extrema, options.sift_pipeline_overlap,
                                    options.tracker_cpu_affinity);
        setVideoWorkerAffinity(options.tracker_cpu_affinity);
    }
    void applyTrackingSessionOptions(Options& options) {
        if (options.depth_method == DepthMethod::None)
            options.no_dense = true;
        if (options.no_dense) {
            options.depth_method = DepthMethod::None;
            options.depth_weights.clear();
            options.progressive_depth = false;
        }
        if (options.no_dense && !options.save_camera_images)
            options.camera_image_directory.clear();
        applyTrackingBudget(options);
    }
    struct TensorSift::Impl {
        std::unique_lock<std::mutex> lease{sift_mutex, std::try_to_lock};
        TrackingExtractConfig config;
        std::unique_ptr<PopSift> extractor;
        cudaStream_t preprocess[2] = {};
        Impl() {
            if (!lease.owns_lock())
                throw std::runtime_error("Another GPU SIFT tracking session is active");
            config = trackingExtractConfig();
            popsift::Config c;
            c.setMode(popsift::Config::PopSift);
            c.setGaussMode(popsift::Config::VLFeat_Compute);
            c.setDescMode(popsift::Config::Loop);
            c.setNormMode(popsift::Config::RootSift);
            c.setNormalizationMultiplier(0);
            c.setOctaves(config.sift_octaves);
            c.setLevels(config.sift_levels);
            c.setDownsampling(0);
            c.setThreshold(config.sift_dog_threshold);
            c.setEdgeLimit(10);
            c.setMaxOrientations(2);
            c.setMaxExtrema(200000);
            c.setFilterMaxExtrema(config.sift_filter_max_extrema);
            c.setFilterGridSize(config.sift_filter_grid_size);
            c.setFilterSorting(popsift::Config::StrongestResponseFirst);
            int device = 0;
            checked(cudaGetDevice(&device));
            extractor = std::make_unique<PopSift>(c, popsift::Config::ExtractingMode, PopSift::FloatImages, device);
            ensurePreprocessStreams();
            {
                std::lock_guard lock(g_preprocess_streams_mutex);
                preprocess[0] = g_preprocess_streams[0];
                preprocess[1] = g_preprocess_streams[1];
            }
        }
        ~Impl() {
            if (!core::gpu_process_teardown_started()) {
                for (cudaStream_t stream : preprocess) {
                    if (stream)
                        (void)cudaStreamSynchronize(stream);
                }
            }
            extractor.reset();
        }
        PendingExtract begin(const core::Tensor& rgb, unsigned stream_index = 0) {
            const auto preprocess_start = std::chrono::steady_clock::now();
            const cudaStream_t dedicated = stream_index < 2 ? preprocess[stream_index] : nullptr;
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
            if (config.feature_extract_width > 0 && config.feature_extract_width < source_width) {
                extract_width = config.feature_extract_width & ~1;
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
            checked(cudaEventRecord(pending.ready, pending.gray.stream() ? pending.gray.stream() : stream));
            pending.job.reset(extractor->enqueueDevice(extract_width, extract_height, pending.gray.ptr<float>(),
                                                       extract_width * sizeof(float), pending.ready));
            if (!pending.job)
                throw std::runtime_error("SIFT rejected the image dimensions");
            pending.preprocess_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - preprocess_start).count();
            return pending;
        }
        void complete(PendingExtract&& pending, std::vector<Keypoint>& points,
                      DescriptorMatrix& descriptors, bool canonical_order, SiftFingerprint* fingerprint,
                      bool allow_low_texture_boost = false) {
            const auto detect_start = std::chrono::steady_clock::now();
            std::unique_ptr<popsift::FeaturesHost> features(pending.job->getHost());
            if (!features)
                throw std::runtime_error("SIFT returned no feature result");
            // Adaptive low-texture boost: on blank indoor walls/doors where the default
            // DoG threshold yields very few corners, re-extract once on the resident GPU
            // grayscale buffer with a lower peak threshold, then immediately restore default.
            if (allow_low_texture_boost && features->getFeatureCount() < 260 &&
                config.sift_dog_threshold > 0.0035f) {
                struct PeakThresholdRestore {
                    PopSift& sift;
                    float original;
                    ~PeakThresholdRestore() { sift.setPeakThreshold(original); }
                } restore_threshold{*extractor, config.sift_dog_threshold};
                extractor->setPeakThreshold(0.003f);
                std::unique_ptr<SiftJob> boost_job(
                    extractor->enqueueDevice(pending.extract_width, pending.extract_height,
                                             pending.gray.ptr<float>(),
                                             pending.extract_width * sizeof(float), pending.ready));
                if (boost_job) {
                    std::unique_ptr<popsift::FeaturesHost> boosted(boost_job->getHost());
                    if (boosted && boosted->getDroppedExtremaCount() == 0 &&
                        boosted->getFeatureCount() > features->getFeatureCount()) {
                        features = std::move(boosted);
                    }
                }
            }
            const double detect_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - detect_start).count();
            hostFeatures(*features, pending.source_width, pending.source_height, pending.extract_width,
                         pending.extract_height, points, descriptors, canonical_order, fingerprint);
            if (fingerprint) {
                fingerprint->preprocess_seconds = pending.preprocess_seconds;
                fingerprint->detect_seconds = detect_seconds;
            }
        }
    };
    TensorSift::TensorSift() : impl_(std::make_unique<Impl>()) {}
    TensorSift::~TensorSift() = default;
    void TensorSift::extract(const core::Tensor& rgb, std::vector<Keypoint>& points,
                             DescriptorMatrix& descriptors, bool canonical_order,
                             SiftFingerprint* fingerprint) {
        impl_->complete(impl_->begin(rgb), points, descriptors, canonical_order, fingerprint, true);
    }
    void TensorSift::extractPair(const std::array<const core::Tensor*, 2>& images,
                                 std::array<std::vector<Keypoint>, 2>& points,
                                 std::array<DescriptorMatrix, 2>& descriptors, bool canonical_order,
                                 std::array<SiftFingerprint, 2>* fingerprints) {
        const bool overlap = impl_->config.sift_pipeline_overlap;
        std::array<std::optional<PendingExtract>, 2> pending;
        for (unsigned i = 0; i < 2; ++i) {
            if (!images[i])
                continue;
            pending[i] = impl_->begin(*images[i], i);
            if (!overlap) {
                impl_->complete(std::move(*pending[i]), points[i], descriptors[i], canonical_order,
                                fingerprints ? &(*fingerprints)[i] : nullptr);
                pending[i].reset();
            }
        }
        if (!overlap)
            return;
        for (unsigned i = 0; i < 2; ++i) {
            if (!pending[i])
                continue;
            impl_->complete(std::move(*pending[i]), points[i], descriptors[i], canonical_order,
                            fingerprints ? &(*fingerprints)[i] : nullptr, true);
        }
    }
} // namespace lfs::slam
