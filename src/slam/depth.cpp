/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "depth.hpp"
#include "cuda/depth_fusion.cuh"
#include "cuda/learned_depth_refine.cuh"
#include "depth_orientation.hpp"
#include "depth_sparse_check.hpp"
#include "gpu_service.hpp"
#include "rig_depth_schedule.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <compare>
#include <core/cuda/undistort/undistort.hpp>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/nn/models/da3.hpp>
#include <core/path_utils.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <core/tensor_spatial_ops.hpp>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <mutex>
#include <preprocessing/preprocess.hpp>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include <thread>
#include <zstd.h>
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define LFS_NVTX_PUSH(name) nvtxRangePushA(name)
#define LFS_NVTX_POP()      nvtxRangePop()
#else
#define LFS_NVTX_PUSH(name) ((void)0)
#define LFS_NVTX_POP()      ((void)0)
#endif
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <system_error>
#include <training/kernels/depth_loss.hpp>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace lfs::slam {
    struct NvtxRange {
        explicit NvtxRange(const char* name) { LFS_NVTX_PUSH(name); }
        ~NvtxRange() { LFS_NVTX_POP(); }
        NvtxRange(const NvtxRange&) = delete;
        NvtxRange& operator=(const NvtxRange&) = delete;
    };

    // Deliberately private to this translation unit.  A live witness lets an
    // already-returned immutable certificate fail closed after the worker revises
    // a private input, without exposing cache state to Session.
    struct DepthSurfaceDependencyValidity {};
    struct DepthSurfaceCalibration {
        int image_width = 0, image_height = 0;
        double fx = 0, fy = 0, cx = 0, cy = 0;
        bool fisheye = false;
        std::array<double, 4> radial{};
        std::array<double, 2> tangential{};
        unsigned quarter_turns = 0;
    };
    struct DepthSurfaceDependency {
        uint32_t id = 0;
        CameraSample camera;
        DepthSurfaceCalibration calibration;
        uint64_t input_revision = 0;
        std::vector<uint32_t> neighbor_ids;
        bool support_only = false;
        uint64_t image_rgb_hash = 0, physical_rgb_hash = 0;
    };
    struct DepthSurfaceDependencyCertificate {
        uint64_t producing_map_version = 0;
        std::vector<DepthSurfaceDependency> dependencies;
        std::weak_ptr<const DepthSurfaceDependencyValidity> validity;
        core::Tensor output_points, output_colors, output_normals;
        std::array<size_t, 2> output_points_shape{}, output_colors_shape{}, output_normals_shape{};
        core::DataType output_points_dtype = core::DataType::Float32;
        core::DataType output_colors_dtype = core::DataType::Float32;
        core::DataType output_normals_dtype = core::DataType::Float32;
        bool complete = false;
    };

    DepthScaleFit fitDepthScaleFromSamples(std::span<const float2> pairs, size_t min_samples) {
        DepthScaleFit fit;
        std::vector<double> logs;
        logs.reserve(pairs.size());
        double sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
        for (const auto& pair : pairs) {
            if (!(pair.x > 0 && pair.y > 0 && std::isfinite(pair.x) && std::isfinite(pair.y)))
                continue;
            logs.push_back(std::log(double(pair.y)) - std::log(double(pair.x)));
            sx += pair.x;
            sy += pair.y;
            sxx += double(pair.x) * pair.x;
            sxy += double(pair.x) * pair.y;
            syy += double(pair.y) * pair.y;
        }
        if (logs.size() < min_samples || logs.size() < 2)
            return fit;
        std::vector<double> sorted = logs;
        const size_t mid = sorted.size() / 2;
        std::nth_element(sorted.begin(), sorted.begin() + mid, sorted.end());
        double c = sorted[mid];
        for (int iteration = 0; iteration < kDepthScaleFitIrlsIterations; ++iteration) {
            double sw = 0, sc = 0;
            for (const double log_ratio : logs) {
                const double residual = log_ratio - c;
                const double normalized = residual / kDepthScaleLogCauchyWidth;
                const double weight = 1.0 / (1.0 + normalized * normalized);
                sw += weight;
                sc += weight * log_ratio;
            }
            if (!(sw > 0))
                break;
            c = sc / sw;
        }
        const double scale = std::exp(c);
        const double varx = sxx - sx * sx / double(logs.size());
        const double vary = syy - sy * sy / double(logs.size());
        const double cov = sxy - sx * sy / double(logs.size());
        fit.corr = float(cov / std::sqrt(std::max(1e-30, varx * vary)));
        fit.scale = float(scale);
        fit.shift = 0;
        fit.samples = int(logs.size());
        fit.valid = std::isfinite(fit.scale) && fit.scale > 0 && std::isfinite(fit.corr);
        return fit;
    }

    bool depthViewGateAccepts(std::string_view gate, const DepthScaleFit& fit, size_t holdout_samples,
                              float median_error, float p90_error, bool scale_only) {
        if (gate != "strict" && gate != "median" && gate != "permissive")
            return false;
        if (!fit.valid || !(fit.scale > 0) || !std::isfinite(fit.scale) || holdout_samples < 16)
            return false;
        if (gate == "permissive") {
            if (scale_only)
                return (median_error < 0.12f && p90_error < 0.30f) ||
                       (fit.corr >= 0.75f && median_error < 0.18f && p90_error < 0.45f);
            return (fit.corr >= 0.75f && median_error < kDepthPermissiveHoldoutMedianLimit) ||
                   (fit.corr >= 0.45f && median_error < 0.12f && p90_error < 0.30f);
        }
        if (!(fit.corr >= 0.75f))
            return false;
        if (gate == "median")
            return median_error < 0.12f;
        return median_error < 0.12f && p90_error < 0.3f;
    }

    namespace {
        using core::DataType;
        using core::Device;
        using core::Tensor;
        constexpr auto inf = std::numeric_limits<double>::infinity();

        // Bound concurrent full-resolution CPU planes during graph preparation,
        // correction and overlap scoring, including on high-core-count hosts.
        template <typename Function>
        void parallel_planes(size_t count, const Function& process) {
            tbb::task_arena arena(std::clamp<int>(int(std::thread::hardware_concurrency()) / 2, 1, 8));
            arena.execute([&] { tbb::parallel_for(size_t{0}, count, process); });
        }

        class CompressedDepthPlanes {
        public:
            struct Metadata {
                int width = 0, height = 0;
                size_t depth_bytes = 0, normal_bytes = 0, mask_bytes = 0;
            };
            struct Decoded {
                std::vector<float> depth, normal, mask;
                float* depth_data() { return depth.data(); }
                float* normal_data() { return normal.data(); }
                float* mask_data() { return mask.data(); }
                const std::vector<float>& depth_vector() const { return depth; }
                const std::vector<float>& mask_vector() const { return mask; }
                std::span<const float> depth_values() const { return depth; }
                std::span<const float> normal_values() const { return normal; }
                std::span<const float> mask_values() const { return mask; }
            };
            struct Lease {
                std::shared_ptr<Decoded> owner;
                explicit operator bool() const { return bool(owner); }
                std::span<const float> depth_values() const { return owner ? owner->depth_values() : std::span<const float>{}; }
                std::span<const float> normal_values() const { return owner ? owner->normal_values() : std::span<const float>{}; }
                std::span<const float> mask_values() const { return owner ? owner->mask_values() : std::span<const float>{}; }
            };

            static std::shared_ptr<const CompressedDepthPlanes> try_create(
                int width, int height, std::span<const float> depth, std::span<const float> normal,
                std::span<const float> mask = {}) {
                if (width <= 0 || height <= 0)
                    return {};
                const size_t pixels = size_t(width) * size_t(height);
                if (depth.size() != pixels || normal.size() != pixels * 3 || (!mask.empty() && mask.size() != pixels))
                    return {};
                auto payload = std::make_shared<CompressedDepthPlanes>();
                payload->meta_ = {width, height, depth.size_bytes(), normal.size_bytes(), mask.size_bytes()};
                payload->depth_blob_ = compress_blob(depth);
                payload->normal_blob_ = compress_blob(normal);
                payload->mask_blob_ = compress_blob(mask);
                if (!payload->depth_blob_ || !payload->normal_blob_ || (!mask.empty() && !payload->mask_blob_))
                    return {};
                return payload;
            }

            // Calibration and refinement replace optical Z only. The prediction's
            // normal and validity planes are immutable for the life of the view.
            std::shared_ptr<const CompressedDepthPlanes> with_depth(std::span<const float> depth) const {
                if (depth.size_bytes() != meta_.depth_bytes)
                    return {};
                auto payload = std::make_shared<CompressedDepthPlanes>();
                payload->meta_ = meta_;
                payload->depth_blob_ = compress_blob(depth);
                if (!payload->depth_blob_)
                    return {};
                payload->normal_blob_ = normal_blob_;
                payload->mask_blob_ = mask_blob_;
                return payload;
            }

            enum class Planes : unsigned {
                Depth = 1,
                Normal = 2,
                Mask = 4,
                DepthNormal = Depth | Normal,
                DepthMask = Depth | Mask,
                All = Depth | Normal | Mask
            };
            Lease acquire(Planes planes = Planes::All) const {
                std::lock_guard lock(mutex_);
                if (auto cached = hot_.lock(); cached && (unsigned(hot_planes_) & unsigned(planes)) == unsigned(planes))
                    return {std::move(cached)};
                auto decode = [](const std::shared_ptr<const std::vector<uint8_t>>& blob, size_t expected_bytes,
                                 std::vector<float>& out) -> bool {
                    if (!expected_bytes) {
                        out.clear();
                        return true;
                    }
                    if (!blob || (expected_bytes % sizeof(float)) != 0)
                        return false;
                    out.resize(expected_bytes / sizeof(float));
                    const size_t written = ZSTD_decompress(out.data(), expected_bytes, blob->data(), blob->size());
                    return !ZSTD_isError(written) && written == expected_bytes;
                };
                auto decoded = std::make_shared<Decoded>();
                const auto needs = [planes](Planes plane) { return (unsigned(planes) & unsigned(plane)) != 0; };
                if ((needs(Planes::Depth) && !decode(depth_blob_, meta_.depth_bytes, decoded->depth)) ||
                    (needs(Planes::Normal) && !decode(normal_blob_, meta_.normal_bytes, decoded->normal)) ||
                    (needs(Planes::Mask) && !decode(mask_blob_, meta_.mask_bytes, decoded->mask)))
                    return {};
                hot_planes_ = planes;
                hot_ = decoded;
                return {std::move(decoded)};
            }

            std::shared_ptr<std::vector<float>> acquireDepth() const {
                auto lease = acquire(Planes::Depth);
                if (!lease)
                    return {};
                auto* depth = &lease.owner->depth;
                return std::shared_ptr<std::vector<float>>(std::move(lease.owner), depth);
            }

            const Metadata& metadata() const { return meta_; }
            size_t compressed_bytes() const {
                return (depth_blob_ ? depth_blob_->size() : 0) +
                       (normal_blob_ ? normal_blob_->size() : 0) +
                       (mask_blob_ ? mask_blob_->size() : 0);
            }
            size_t compressed_bytes_excluding(const CompressedDepthPlanes& other) const {
                size_t total = depth_blob_ && depth_blob_ != other.depth_blob_ ? depth_blob_->size() : 0;
                if (normal_blob_ && normal_blob_ != other.normal_blob_)
                    total += normal_blob_->size();
                if (mask_blob_ && mask_blob_ != other.mask_blob_)
                    total += mask_blob_->size();
                return total;
            }

        private:
            Metadata meta_;
            std::shared_ptr<const std::vector<uint8_t>> depth_blob_, normal_blob_, mask_blob_;
            static std::shared_ptr<const std::vector<uint8_t>> compress_blob(std::span<const float> values) {
                if (values.empty())
                    return {};
                std::vector<uint8_t> encoded(ZSTD_compressBound(values.size_bytes()));
                const size_t written = ZSTD_compress(encoded.data(), encoded.size(), values.data(), values.size_bytes(), 1);
                if (ZSTD_isError(written) || !written)
                    return {};
                // resize alone retains compressBound bytes even for nearly empty masks.
                return std::make_shared<const std::vector<uint8_t>>(encoded.begin(), encoded.begin() + written);
            }

            mutable std::mutex mutex_;
            mutable std::weak_ptr<Decoded> hot_;
            mutable Planes hot_planes_ = Planes::All;
        };

        float quantile(std::vector<float> values, double fraction) {
            if (values.empty())
                return std::numeric_limits<float>::infinity();
            const size_t i = std::min(values.size() - 1, size_t(fraction * (values.size() - 1)));
            std::nth_element(values.begin(), values.begin() + i, values.end());
            return values[i];
        }
        uint64_t mix64(uint64_t x) {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            x ^= x >> 31;
            return x;
        }
        bool physical_observation_held_out(const DepthAnchorObservations& measured, size_t index) {
            if (measured.physical_observation_ids.size() != measured.observation_ids.size() ||
                index >= measured.physical_observation_ids.size() || !measured.physical_observation_ids[index])
                throw std::runtime_error("Depth validation requires complete physical observation identities");
            return mix64(measured.physical_observation_ids[index]) % 5 == 0;
        }
        std::vector<size_t> independent_depth_anchor_indices(const CameraSample& camera) {
            const auto& anchors = camera.depth_anchors;
            if (!anchors.is_valid())
                return {};
            if (anchors.ndim() != 2 || anchors.shape()[1] != 3)
                throw std::runtime_error("Depth fitting requires an Nx3 anchor array");
            const size_t count = anchors.shape()[0];
            std::vector<size_t> indices;
            if (!camera.depth_rectified) {
                indices.resize(count);
                std::iota(indices.begin(), indices.end(), 0);
                return indices;
            }
            const auto& measured = camera.depthObservations();
            if (anchors.device() != Device::CPU || anchors.dtype() != DataType::Float32 || !anchors.is_contiguous() ||
                anchors.ndim() != 2 || anchors.shape()[1] != 3 || measured.observed_bearings.size() != count ||
                measured.physical_observation_ids.size() != count || measured.observation_ids.size() != count)
                throw std::runtime_error("Depth fitting requires complete physical anchor observations");
            using Rank = std::tuple<double, float, float, float, uint64_t>;
            std::map<uint64_t, std::pair<Rank, size_t>> representatives;
            const auto* xyz = anchors.ptr<float>();
            for (size_t i = 0; i < count; ++i) {
                const auto& ray = measured.observed_bearings[i];
                const auto* point = xyz + 3 * i;
                if (!std::isfinite(ray.x) || !std::isfinite(ray.y) || !std::isfinite(ray.z) || !(ray.z > 0) ||
                    !std::isfinite(point[0]) || !std::isfinite(point[1]) || !std::isfinite(point[2]) || !(point[2] > 0))
                    continue;
                const double dx = camera.fx * (double(point[0]) / point[2] - ray.x / ray.z);
                const double dy = camera.fy * (double(point[1]) / point[2] - ray.y / ray.z);
                const Rank rank{dx * dx + dy * dy, point[2], point[1], point[0], measured.observation_ids[i]};
                const auto identity = measured.physical_observation_ids[i];
                if (!identity)
                    throw std::runtime_error("Depth fitting requires nonzero physical observation identities");
                const auto [entry, inserted] = representatives.try_emplace(identity, rank, i);
                if (!inserted && rank < entry->second.first)
                    entry->second = {rank, i};
            }
            indices.reserve(representatives.size());
            for (const auto& [identity, entry] : representatives)
                indices.push_back(entry.second);
            return indices;
        }
        uint64_t bits64(double d) {
            uint64_t u;
            std::memcpy(&u, &d, sizeof(u));
            return u;
        }
        uint64_t bytes_hash(const void* data, size_t bytes) {
            const auto* p = static_cast<const uint8_t*>(data);
            uint64_t h = 1469598103934665603ULL;
            for (size_t i = 0; i < bytes; ++i)
                h = (h ^ p[i]) * 1099511628211ULL;
            return h ? h : 1;
        }
        uint64_t file_path_identity_hash(const std::filesystem::path& path, int width, int height) {
            const std::string key = path.generic_string();
            uint64_t h = 14695981039346656037ull;
            const auto mix = [&](const void* data, size_t bytes) {
                const auto* p = static_cast<const uint8_t*>(data);
                for (size_t i = 0; i < bytes; ++i)
                    h = (h ^ p[i]) * 1099511628211ull;
            };
            constexpr uint64_t kTag = 0x46494C4552474231ull;
            mix(&kTag, sizeof(kTag));
            mix(&width, sizeof(width));
            mix(&height, sizeof(height));
            mix(key.data(), key.size());
            return h ? h : 1;
        }
        uint64_t tensor_content_hash(const Tensor& tensor) {
            if (!tensor.is_valid())
                return 0;
            const auto cpu = tensor.as_device(Device::CPU);
            const auto dense = cpu.contiguous();
            uint64_t h = 14695981039346656037ull;
            const auto update = [&](const void* data, size_t bytes) {
                const auto* p = static_cast<const uint8_t*>(data);
                for (size_t i = 0; i < bytes; ++i)
                    h = (h ^ p[i]) * 1099511628211ull;
            };
            const auto shape = dense.shape();
            update(shape.dims().data(), shape.dims().size() * sizeof(size_t));
            const auto dtype = dense.dtype();
            update(&dtype, sizeof(dtype));
            update(dense.data_ptr(), dense.bytes());
            return h;
        }
        // Owner-retaining content-hash slot. A hit requires a valid contiguous tensor
        // with the same data_ptr, shape, and dtype as when the hash was stored. Holding
        // `owner` keeps that allocation alive, so a later allocator reuse cannot present
        // different bytes at the cached pointer. CameraSample::image_rgb and
        // depth_valid_mask are the documented immutable snapshot contract; other tensors
        // are hashed with tensor_content_hash and are not claimed immutable in place.
        struct RefinementContentHash {
            Tensor owner;
            const void* data = nullptr;
            core::TensorShape shape;
            DataType dtype = DataType::UInt8;
            uint64_t hash = 0;
        };
        struct RefinementCameraContent {
            RefinementContentHash image;
            RefinementContentHash view_rgb;
            RefinementContentHash mask;
        };
        bool refinement_content_hash_hit(const Tensor& tensor, const RefinementContentHash& cached) {
            return cached.owner.is_valid() && tensor.is_valid() &&
                   tensor.device() == cached.owner.device() && tensor.is_contiguous() &&
                   tensor.data_ptr() == cached.data && tensor.shape() == cached.shape &&
                   tensor.dtype() == cached.dtype;
        }
        uint64_t hash_resident_tensor(const Tensor& tensor, RefinementContentHash& cached) {
            if (!tensor.is_valid()) {
                cached = {};
                return 0;
            }
            if (!tensor.is_contiguous() || (tensor.device() == Device::CUDA && !tensor.owns_memory())) {
                cached = {};
                return tensor_content_hash(tensor);
            }
            if (refinement_content_hash_hit(tensor, cached))
                return cached.hash;
            const uint64_t hash = tensor_content_hash(tensor);
            // Form the complete entry before replacing a previously valid hash.
            cached = {tensor, tensor.data_ptr(), tensor.shape(), tensor.dtype(), hash};
            return hash;
        }
        void attach_refinement_exposure_mask(LearnedDepthRefineSource& source, const Tensor& mask, int width, int height,
                                             RefinementContentHash* cache = nullptr,
                                             bool allow_resize = false, bool materialize_mask = true) {
            if (!mask.is_valid()) {
                if (cache)
                    *cache = {};
                return;
            }
            if (mask.device() != Device::CPU || mask.dtype() != DataType::UInt8 || !mask.is_contiguous() ||
                mask.ndim() != 2 || mask.shape()[0] == 0 || mask.shape()[1] == 0 || width <= 0 || height <= 0)
                throw std::runtime_error("Refinement exposure mask does not match its calibrated perspective image");
            const int mh = int(mask.shape()[0]);
            const int mw = int(mask.shape()[1]);
            if (mh == height && mw == width) {
                source.mask_hash = cache ? hash_resident_tensor(mask, *cache) : tensor_content_hash(mask);
                if (materialize_mask)
                    source.valid_mask = mask;
                return;
            }
            if (!allow_resize)
                throw std::runtime_error("Refinement exposure mask does not match its calibrated perspective image");
            source.mask_hash = mix64((cache ? hash_resident_tensor(mask, *cache) : tensor_content_hash(mask)) ^
                                     (uint64_t(uint32_t(width)) << 32 | uint32_t(height)));
            if (materialize_mask) {
                auto resized = Tensor::empty_unpinned({size_t(height), size_t(width)}, DataType::UInt8);
                const auto* src_m = mask.ptr<uint8_t>();
                auto* dst_m = resized.ptr<uint8_t>();
                for (int y = 0; y < height; ++y) {
                    const int sy = std::clamp(int((double(y) + 0.5) * double(mh) / double(height)), 0, mh - 1);
                    for (int x = 0; x < width; ++x) {
                        const int sx = std::clamp(int((double(x) + 0.5) * double(mw) / double(width)), 0, mw - 1);
                        dst_m[size_t(y) * size_t(width) + size_t(x)] = src_m[size_t(sy) * size_t(mw) + size_t(sx)];
                    }
                }
                source.valid_mask = std::move(resized);
            }
        }
        uint64_t tensor_revision(const Tensor& tensor) {
            if (!tensor.is_valid() || tensor.numel() == 0)
                return 0;
            const auto cpu = tensor.as_device(Device::CPU);
            const auto dense = cpu.contiguous();
            return mix64(bytes_hash(dense.data_ptr(), dense.bytes()) ^ mix64(dense.numel()) ^
                         mix64(static_cast<uint64_t>(dense.dtype())));
        }
        bool tensors_equal_exact(const Tensor& a, const Tensor& b) {
            if (a.is_valid() != b.is_valid() || a.numel() != b.numel() || a.dtype() != b.dtype() || a.shape() != b.shape())
                return false;
            if (!a.is_valid() || a.numel() == 0)
                return true;
            if (a.device() == b.device() && a.is_contiguous() && b.is_contiguous() && a.data_ptr() == b.data_ptr())
                return true;
            const auto ac = a.as_device(Device::CPU);
            const auto bc = b.as_device(Device::CPU);
            const auto ad = ac.contiguous(), bd = bc.contiguous();
            return ad.bytes() == bd.bytes() && std::memcmp(ad.data_ptr(), bd.data_ptr(), ad.bytes()) == 0;
        }
        uint64_t pose_revision(const CameraSample& c) {
            uint64_t h = mix64(c.id);
            for (int i = 0; i < 3; ++i) {
                h = mix64(h ^ bits64(c.center[i]));
                for (int j = 0; j < 3; ++j)
                    h = mix64(h ^ bits64(c.rotation[i][j]));
            }
            return h ? h : 1;
        }
        uint64_t anchors_revision(const Tensor& t) {
            return tensor_revision(t);
        }
        uint64_t anchor_geometry_revision(const CameraSample& camera) {
            uint64_t h = anchors_revision(camera.depth_anchors);
            const auto& observations = camera.depthObservations();
            h ^= mix64(observations.observation_ids.size());
            for (const auto id : observations.observation_ids)
                h = mix64(h ^ mix64(id));
            h ^= mix64(observations.physical_observation_ids.size());
            for (const auto id : observations.physical_observation_ids)
                h = mix64(h ^ mix64(id));
            h ^= mix64(observations.landmark_ids.size());
            for (const auto id : observations.landmark_ids)
                h = mix64(h ^ mix64(id));
            for (const auto& bearing : observations.observed_bearings)
                for (int axis = 0; axis < 3; ++axis)
                    h = mix64(h ^ bits64(bearing[axis]));
            h = mix64(h ^ (camera.projected_depth_anchors ? camera.projected_depth_anchors->size() : 0));
            if (camera.projected_depth_anchors)
                for (const auto& anchor : *camera.projected_depth_anchors) {
                    h = mix64(h ^ anchor.landmark_id);
                    h = mix64(h ^ anchor.source_physical_observation_id);
                    for (int axis = 0; axis < 3; ++axis)
                        h = mix64(h ^ bits64(anchor.world[axis]));
                }
            return h ? h : 1;
        }
        uint64_t fallback_map_version(const Snapshot& state) {
            uint64_t h = mix64(state.loop_closures) ^ mix64(state.local_ba_runs) ^ mix64(state.keyframes);
            for (const auto& c : depthCameraSamples(state)) {
                if (c.id == UINT32_MAX)
                    continue;
                h ^= pose_revision(c) ^ mix64(anchor_geometry_revision(c));
            }
            return h ? h : 1;
        }
        bool pose_equal_exact(const CameraSample& a, const CameraSample& b) {
            if (a.id != b.id || bits64(a.timestamp) != bits64(b.timestamp) || a.starts_segment != b.starts_segment)
                return false;
            for (int i = 0; i < 3; ++i) {
                if (bits64(a.center[i]) != bits64(b.center[i]))
                    return false;
                for (int j = 0; j < 3; ++j)
                    if (bits64(a.rotation[i][j]) != bits64(b.rotation[i][j]))
                        return false;
            }
            return true;
        }
        bool anchor_observations_equal_exact(const CameraSample& a, const CameraSample& b) {
            if (a.depth_observations == b.depth_observations)
                return true;
            const auto& am = a.depthObservations();
            const auto& bm = b.depthObservations();
            if (am.observation_ids != bm.observation_ids || am.landmark_ids != bm.landmark_ids ||
                am.physical_observation_ids != bm.physical_observation_ids ||
                am.keypoint_indices != bm.keypoint_indices || am.observed_bearings.size() != bm.observed_bearings.size())
                return false;
            for (size_t i = 0; i < am.observed_bearings.size(); ++i)
                for (int j = 0; j < 3; ++j)
                    if (bits64(am.observed_bearings[i][j]) != bits64(bm.observed_bearings[i][j]))
                        return false;
            return true;
        }
        bool anchors_equal_exact(const CameraSample& a, const CameraSample& b) {
            if (a.projected_depth_anchors != b.projected_depth_anchors) {
                const size_t count = a.projected_depth_anchors ? a.projected_depth_anchors->size() : 0;
                if (count != (b.projected_depth_anchors ? b.projected_depth_anchors->size() : 0))
                    return false;
                for (size_t i = 0; i < count; ++i) {
                    const auto& x = a.projected_depth_anchors->at(i);
                    const auto& y = b.projected_depth_anchors->at(i);
                    if (x.landmark_id != y.landmark_id || x.source_physical_observation_id != y.source_physical_observation_id)
                        return false;
                    for (int axis = 0; axis < 3; ++axis)
                        if (bits64(x.world[axis]) != bits64(y.world[axis]))
                            return false;
                }
            }
            return anchor_observations_equal_exact(a, b) && tensors_equal_exact(a.depth_anchors, b.depth_anchors);
        }
        bool depth_projection_equal(const CameraSample& a, const CameraSample& b) {
            return a.depth_rectified == b.depth_rectified && a.depth_view_index == b.depth_view_index &&
                   a.depth_image_quarter_turns == b.depth_image_quarter_turns &&
                   (!a.depth_rectified || (a.lens_index == b.lens_index && bits64(a.fx) == bits64(b.fx) && bits64(a.fy) == bits64(b.fy) &&
                                           bits64(a.cx) == bits64(b.cx) && bits64(a.cy) == bits64(b.cy)));
        }

        // Certificate validation runs from Session's snapshot path. Do not make a
        // hidden CUDA transfer there: a non-CPU source fails closed and the worker
        // will publish a newer certificate after it has materialized the inputs.
        bool tensor_equal_cpu_exact(const Tensor& a, const Tensor& b) {
            if (a.is_valid() != b.is_valid() || a.numel() != b.numel() || a.dtype() != b.dtype() || a.shape() != b.shape())
                return false;
            if (!a.is_valid() || a.numel() == 0)
                return true;
            if (a.device() != Device::CPU || b.device() != Device::CPU)
                return false;
            const auto ad = a.contiguous(), bd = b.contiguous();
            return ad.bytes() == bd.bytes() && std::memcmp(ad.data_ptr(), bd.data_ptr(), ad.bytes()) == 0;
        }
        bool anchors_equal_cpu_exact(const CameraSample& a, const CameraSample& b) {
            // Reject a non-host measured tensor before the shared anchor comparison.
            return tensor_equal_cpu_exact(a.depth_anchors, b.depth_anchors) && anchors_equal_exact(a, b);
        }
        bool source_camera_equal_cpu_exact(const CameraSample& a, const CameraSample& b) {
            return pose_equal_exact(a, b) && anchors_equal_cpu_exact(a, b) &&
                   a.image_path == b.image_path && a.depth_image_path == b.depth_image_path && a.image_width == b.image_width && a.image_height == b.image_height &&
                   depth_projection_equal(a, b) && tensor_equal_cpu_exact(a.depth_valid_mask, b.depth_valid_mask) &&
                   tensor_equal_cpu_exact(a.image_rgb, b.image_rgb) && tensor_equal_cpu_exact(a.physical_rgb, b.physical_rgb);
        }
        bool camera_source_fields_equal(const CameraSample& a, const CameraSample& b) {
            return a.id == b.id && bits64(a.timestamp) == bits64(b.timestamp) && a.starts_segment == b.starts_segment &&
                   a.image_path == b.image_path && a.depth_image_path == b.depth_image_path && a.image_width == b.image_width && a.image_height == b.image_height &&
                   depth_projection_equal(a, b) && tensors_equal_exact(a.depth_valid_mask, b.depth_valid_mask);
        }
        unsigned resolved_depth_quarter_turns(const Snapshot& state, const CameraSample& camera) {
            if (camera.depth_image_quarter_turns != 0)
                return camera.depth_image_quarter_turns;
            if (!camera.depth_rectified && camera.source_display_rotation >= 0)
                return depthQuarterTurnsForDisplayRotation(camera.source_display_rotation);
            if (!camera.depth_rectified && state.display_rotation != 0)
                return depthQuarterTurnsForDisplayRotation(state.display_rotation);
            return 0;
        }
        struct DepthCalibrationSignature {
            int image_width = 0, image_height = 0;
            double fx = 0, fy = 0, cx = 0, cy = 0;
            bool fisheye = false;
            std::array<double, 4> radial{};
            std::array<double, 2> tangential{};
            unsigned quarter_turns = 0;
            friend bool operator==(const DepthCalibrationSignature& a, const DepthCalibrationSignature& b) {
                return a.image_width == b.image_width && a.image_height == b.image_height &&
                       bits64(a.fx) == bits64(b.fx) && bits64(a.fy) == bits64(b.fy) && bits64(a.cx) == bits64(b.cx) && bits64(a.cy) == bits64(b.cy) &&
                       a.fisheye == b.fisheye && a.radial == b.radial && a.tangential == b.tangential &&
                       a.quarter_turns == b.quarter_turns;
            }
        };
        DepthSurfaceCalibration public_calibration(const DepthCalibrationSignature& c) {
            return {c.image_width, c.image_height, c.fx, c.fy, c.cx, c.cy, c.fisheye, c.radial, c.tangential, c.quarter_turns};
        }
        bool calibration_equal_exact(const DepthSurfaceCalibration& a, const DepthCalibrationSignature& b) {
            return a.image_width == b.image_width && a.image_height == b.image_height &&
                   bits64(a.fx) == bits64(b.fx) && bits64(a.fy) == bits64(b.fy) &&
                   bits64(a.cx) == bits64(b.cx) && bits64(a.cy) == bits64(b.cy) && a.fisheye == b.fisheye &&
                   a.radial == b.radial && a.tangential == b.tangential && a.quarter_turns == b.quarter_turns;
        }
        DepthCalibrationSignature calibration_signature(const Snapshot& state, const CameraSample& camera) {
            const unsigned quarter = resolved_depth_quarter_turns(state, camera);
            if (camera.depth_rectified)
                return {camera.image_width, camera.image_height, camera.fx, camera.fy, camera.cx, camera.cy, false, {}, {}, quarter};
            if (camera.image_width > 0 && camera.image_height > 0 && camera.fx > 0.0 && camera.fy > 0.0) {
                bool fisheye = state.fisheye;
                std::array<double, 4> radial = state.radial_distortion;
                std::array<double, 2> tangential = state.tangential_distortion;
                if (camera.colmap_model_id == 5 && camera.colmap_params.size() >= 8) {
                    fisheye = true;
                    radial = {camera.colmap_params[4], camera.colmap_params[5],
                              camera.colmap_params[6], camera.colmap_params[7]};
                    tangential = {};
                } else if (camera.colmap_model_id == 4 && camera.colmap_params.size() >= 8) {
                    fisheye = false;
                    radial = {camera.colmap_params[4], camera.colmap_params[5], 0.0, 0.0};
                    tangential = {camera.colmap_params[6], camera.colmap_params[7]};
                } else if (camera.colmap_model_id == 6 && camera.colmap_params.size() >= 9) {
                    fisheye = false;
                    radial = {camera.colmap_params[4], camera.colmap_params[5], camera.colmap_params[8], 0.0};
                    tangential = {camera.colmap_params[6], camera.colmap_params[7]};
                } else if (camera.colmap_model_id == 1) {
                    fisheye = false;
                    radial = {};
                    tangential = {};
                }
                return {camera.image_width, camera.image_height, camera.fx, camera.fy, camera.cx, camera.cy,
                        fisheye, radial, tangential, quarter};
            }
            return {state.image_width, state.image_height, state.fx, state.fy, state.cx, state.cy, state.fisheye,
                    state.radial_distortion, state.tangential_distortion, quarter};
        }
        bool validation_lattice(uint32_t a, uint32_t b, int x, int y) {
            const uint32_t lo = std::min(a, b), hi = std::max(a, b);
            uint64_t h = mix64((uint64_t(lo) << 32) ^ hi);
            h = mix64(h ^ (uint64_t(uint32_t(x)) << 32) ^ uint32_t(y));
            return h % 5 == 0;
        }
        bool project(int width, int height, double fx, double fy, double cx, double cy, const glm::dvec3& p, int& x, int& y) {
            if (!(p.z > 0))
                return false;
            x = int(std::lround(fx * p.x / p.z + cx));
            y = int(std::lround(fy * p.y / p.z + cy));
            return x >= 2 && y >= 2 && x < width - 2 && y < height - 2;
        }

        enum class ScaleLossKind : uint8_t { Quadratic,
                                             Huber,
                                             Cauchy };

        struct DepthAnchorFactor {
            int var = 0;
            double target = 0.0;
            double info = 1.0;
            ScaleLossKind loss = ScaleLossKind::Quadratic;
            double delta = 1.0;
        };

        struct DepthOverlapFactor {
            int var_i = 0;
            int var_j = 0;
            Eigen::Vector3d measurement = Eigen::Vector3d::Zero();
            double info = 1.0;
            ScaleLossKind loss = ScaleLossKind::Huber;
            double delta_norm = 1.0;
        };

        void robustKernelEval(ScaleLossKind kind, double e2, double delta, double& rho, double& weight) {
            if (kind == ScaleLossKind::Quadratic || !(delta > 0.0)) {
                rho = e2;
                weight = 1.0;
                return;
            }
            const double d2 = delta * delta;
            if (kind == ScaleLossKind::Huber) {
                if (e2 <= d2) {
                    rho = e2;
                    weight = 1.0;
                } else {
                    const double sq = std::sqrt(e2);
                    rho = 2.0 * delta * sq - d2;
                    weight = delta / sq;
                }
                return;
            }
            // Cauchy
            const double aux = d2;
            const double inv_aux = 1.0 / aux;
            rho = aux * std::log(1.0 + e2 * inv_aux);
            weight = 1.0 / (1.0 + e2 * inv_aux);
        }

        void optimizeDepthScaleGraph(std::vector<double>& x,
                                     const std::vector<DepthAnchorFactor>& anchors,
                                     const std::vector<DepthOverlapFactor>& overlaps,
                                     double overlap_delta_scale,
                                     int max_iters,
                                     double log_min = -std::numeric_limits<double>::infinity(),
                                     double log_max = std::numeric_limits<double>::infinity()) {
            const int n = static_cast<int>(x.size());
            if (n <= 0)
                return;
            const bool bounded = std::isfinite(log_min) && std::isfinite(log_max) && log_min < log_max;
            if (bounded) {
                for (double& xi : x)
                    xi = std::clamp(xi, log_min, log_max);
            }
            auto eval_cost = [&](const std::vector<double>& state) {
                double total = 0.0;
                for (const auto& a : anchors) {
                    const double r = state[a.var] - a.target;
                    const double e2 = a.info * r * r;
                    double rho = 0.0, w = 1.0;
                    robustKernelEval(a.loss, e2, a.delta, rho, w);
                    total += rho;
                }
                for (const auto& o : overlaps) {
                    const double z = o.measurement[0] * std::exp(state[o.var_i]) + o.measurement[1];
                    const double r = std::log(std::max(z, 1e-6) / o.measurement[2]) - state[o.var_j];
                    const double e2 = o.info * r * r;
                    double rho = 0.0, w = 1.0;
                    robustKernelEval(o.loss, e2, overlap_delta_scale * o.delta_norm, rho, w);
                    total += rho;
                }
                return total;
            };

            double current_cost = eval_cost(x);
            double lambda = 1e-3;
            const bool use_dense = (n <= 96);
            for (int iter = 0; iter < max_iters; ++iter) {
                Eigen::VectorXd g = Eigen::VectorXd::Zero(n);
                Eigen::MatrixXd H_dense;
                std::vector<Eigen::Triplet<double>> triplets;
                if (use_dense) {
                    H_dense = Eigen::MatrixXd::Zero(n, n);
                } else {
                    triplets.reserve(anchors.size() + overlaps.size() * 4);
                }
                auto add_h = [&](int r, int c, double v) {
                    if (use_dense)
                        H_dense(r, c) += v;
                    else
                        triplets.emplace_back(r, c, v);
                };
                for (const auto& a : anchors) {
                    const double r = x[a.var] - a.target;
                    const double e2 = a.info * r * r;
                    double rho = 0.0, w = 1.0;
                    robustKernelEval(a.loss, e2, a.delta, rho, w);
                    const double wi = w * a.info;
                    add_h(a.var, a.var, wi);
                    g[a.var] += wi * r;
                }
                for (const auto& o : overlaps) {
                    const double z = o.measurement[0] * std::exp(x[o.var_i]) + o.measurement[1];
                    const double r = std::log(std::max(z, 1e-6) / o.measurement[2]) - x[o.var_j];
                    const double ji = z > 1e-6 ? (z - o.measurement[1]) / z : 0.0;
                    const double jj = -1.0;
                    const double e2 = o.info * r * r;
                    double rho = 0.0, w = 1.0;
                    robustKernelEval(o.loss, e2, overlap_delta_scale * o.delta_norm, rho, w);
                    const double wi = w * o.info;
                    add_h(o.var_i, o.var_i, wi * ji * ji);
                    add_h(o.var_j, o.var_j, wi * jj * jj);
                    add_h(o.var_i, o.var_j, wi * ji * jj);
                    add_h(o.var_j, o.var_i, wi * ji * jj);
                    g[o.var_i] += wi * ji * r;
                    g[o.var_j] += wi * jj * r;
                }
                Eigen::SparseMatrix<double> H_sparse;
                if (!use_dense) {
                    H_sparse.resize(n, n);
                    H_sparse.setFromTriplets(triplets.begin(), triplets.end());
                }

                bool accepted = false;
                for (int trial = 0; trial < 8; ++trial) {
                    Eigen::VectorXd delta;
                    if (use_dense) {
                        Eigen::MatrixXd A = H_dense;
                        for (int i = 0; i < n; ++i)
                            A(i, i) += lambda * std::max(1.0, H_dense(i, i));
                        Eigen::LDLT<Eigen::MatrixXd> ldlt(A);
                        if (ldlt.info() != Eigen::Success) {
                            lambda *= 5.0;
                            continue;
                        }
                        delta = ldlt.solve(-g);
                    } else {
                        Eigen::SparseMatrix<double> A = H_sparse;
                        for (int i = 0; i < n; ++i)
                            A.coeffRef(i, i) += lambda * std::max(1.0, H_sparse.coeff(i, i));
                        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
                        ldlt.compute(A);
                        if (ldlt.info() != Eigen::Success) {
                            lambda *= 5.0;
                            continue;
                        }
                        delta = ldlt.solve(-g);
                    }
                    if (!delta.allFinite()) {
                        lambda *= 5.0;
                        continue;
                    }
                    std::vector<double> cand = x;
                    for (int i = 0; i < n; ++i) {
                        double next = cand[i] + delta[i];
                        if (bounded)
                            next = std::clamp(next, log_min, log_max);
                        cand[i] = next;
                    }
                    const double cand_cost = eval_cost(cand);
                    if (std::isfinite(cand_cost) && cand_cost <= current_cost) {
                        bool moved = false;
                        for (int i = 0; i < n; ++i) {
                            if (std::abs(cand[i] - x[i]) > 1e-12) {
                                moved = true;
                                break;
                            }
                        }
                        x = std::move(cand);
                        current_cost = cand_cost;
                        lambda = std::max(1e-9, lambda * 0.35);
                        accepted = true;
                        if (!moved)
                            iter = max_iters;
                        break;
                    }
                    lambda = std::min(1e9, lambda * 4.0);
                }
                if (!accepted)
                    break;
            }
        }

        void apply_depth_calibration_mask(std::span<const float> raw_depth, std::span<const float> raw_mask,
                                          int width, int height, float scale, float shift,
                                          float min_depth, float max_depth, float far_mask_depth,
                                          std::vector<float>& out_depth) {
            const size_t count = raw_depth.size();
            out_depth.assign(count, 0.f);
            const bool have_dims = width > 0 && height > 0 && count == size_t(width) * size_t(height);
            const bool coarse_grid = have_dims && std::max(width, height) <= 720;
            const size_t stride = have_dims ? size_t(width) : 0;
            for (size_t i = 0; i < count; ++i) {
                const float z = scale * raw_depth[i] + shift;
                if (!std::isfinite(z) || !(z > min_depth) || !(z < max_depth))
                    continue;
                const bool is_far = far_mask_depth > 0.f && z > far_mask_depth;
                const float min_center_mask = is_far ? kDepthFarFieldMinMask : 0.5f;
                if (raw_mask[i] < min_center_mask)
                    continue;
                if (have_dims) {
                    const int y = int(i / stride);
                    const int x = int(i - size_t(y) * stride);
                    if (is_far && (x < 2 || x >= width - 2 || y < 2 || y >= height - 2))
                        continue;
                    // Erode around sky/invalid boundaries at all depths so flying depth-interpolated
                    // sky halos along tree branches and rooflines never seed points; keep angular erosion
                    // consistent on <=720px working grids so thin distant structures remain intact.
                    const float n1_min = is_far ? kDepthFarFieldNeighbor1MinMask : 0.50f;
                    const float n2_min = is_far ? kDepthFarFieldNeighbor2MinMask : 0.30f;
                    const bool near_invalid_1 =
                        (x > 0 && raw_mask[i - 1] < n1_min) ||
                        (x + 1 < width && raw_mask[i + 1] < n1_min) ||
                        (y > 0 && raw_mask[i - stride] < n1_min) ||
                        (y + 1 < height && raw_mask[i + stride] < n1_min);
                    if (near_invalid_1)
                        continue;
                    const bool near_invalid_diag =
                        (x > 0 && y > 0 && raw_mask[i - stride - 1] < n2_min) ||
                        (x + 1 < width && y > 0 && raw_mask[i - stride + 1] < n2_min) ||
                        (x > 0 && y + 1 < height && raw_mask[i + stride - 1] < n2_min) ||
                        (x + 1 < width && y + 1 < height && raw_mask[i + stride + 1] < n2_min);
                    const bool near_invalid_2 =
                        near_invalid_diag ||
                        (!coarse_grid &&
                         ((x > 1 && raw_mask[i - 2] < n2_min) ||
                          (x + 2 < width && raw_mask[i + 2] < n2_min) ||
                          (y > 1 && raw_mask[i - 2 * stride] < n2_min) ||
                          (y + 2 < height && raw_mask[i + 2 * stride] < n2_min)));
                    if (near_invalid_2)
                        continue;
                }
                out_depth[i] = z;
            }
            // Reject steep foreground/background occlusion cliffs (flying depth veils between
            // foreground silhouettes and background road/sky) while leaving fine 3-px surface checks
            // to fuse_kernel so thin frame tubes and foliage are never double-eroded.
            if (have_dims && width >= 5 && height >= 5) {
                const float kDepthJumpRejectRel = coarse_grid ? 0.14f : 0.10f;
                const float kDepthJumpDilateRel = coarse_grid ? 0.22f : 0.16f;
                std::vector<uint8_t> edge_flag(count, 0);
                for (int y = 1; y < height - 1; ++y) {
                    const size_t row = size_t(y) * stride;
                    for (int x = 1; x < width - 1; ++x) {
                        const size_t i = row + size_t(x);
                        const float z = out_depth[i];
                        if (!(z > 0.f))
                            continue;
                        const float zl = out_depth[i - 1];
                        const float zr = out_depth[i + 1];
                        const float zu = out_depth[i - stride];
                        const float zd = out_depth[i + stride];
                        float max_rel = 0.f;
                        const auto check_nbr = [&](float zn) {
                            if (zn > 0.f) {
                                const float rel = std::abs(z - zn) / std::min(z, zn);
                                if (rel > max_rel)
                                    max_rel = rel;
                            }
                        };
                        check_nbr(zl);
                        check_nbr(zr);
                        check_nbr(zu);
                        check_nbr(zd);
                        // Also catch 2-pixel smooth interpolation ramps spanning a depth cliff.
                        if (zl > 0.f && zr > 0.f) {
                            const float span_rel = std::abs(zr - zl) / std::min(zl, zr);
                            if (span_rel > 2.0f * kDepthJumpRejectRel)
                                max_rel = std::max(max_rel, 0.5f * span_rel);
                        }
                        if (zu > 0.f && zd > 0.f) {
                            const float span_rel = std::abs(zd - zu) / std::min(zu, zd);
                            if (span_rel > 2.0f * kDepthJumpRejectRel)
                                max_rel = std::max(max_rel, 0.5f * span_rel);
                        }
                        if (max_rel > kDepthJumpDilateRel)
                            edge_flag[i] = 2;
                        else if (max_rel > kDepthJumpRejectRel)
                            edge_flag[i] = 1;
                    }
                }
                for (int y = 1; y < height - 1; ++y) {
                    const size_t row = size_t(y) * stride;
                    for (int x = 1; x < width - 1; ++x) {
                        const size_t i = row + size_t(x);
                        if (!(out_depth[i] > 0.f))
                            continue;
                        if (edge_flag[i] > 0 || edge_flag[i - 1] == 2 || edge_flag[i + 1] == 2 ||
                            edge_flag[i - stride] == 2 || edge_flag[i + stride] == 2) {
                            out_depth[i] = 0.f;
                        }
                    }
                }
            }
        }
        struct CachedView {
            uint32_t id = 0;
            double timestamp = 0;
            uint64_t pose_rev = 0, anchors_rev = 0, map_version = 0;
            CameraSample camera;
            int width = 0, height = 0;
            double fx = 0, fy = 0, cx = 0, cy = 0;
            std::vector<float> raw_depth, mask;
            std::shared_ptr<const std::vector<uint8_t>> sky_mask;
            mutable std::vector<float> affine_depth;
            std::vector<float> accepted_depth;
            std::shared_ptr<const CompressedDepthPlanes> learned_raw_payload;
            std::shared_ptr<const CompressedDepthPlanes> accepted_payload;
            core::TensorShape accepted_normal_shape;
            std::vector<float> learned_refinement_seed;
            std::vector<float> learned_refinement_revision_depth;
            uint64_t learned_refinement_seed_revision = 0;
            uint64_t learned_refinement_validation_revision = 0, rgb_revision = 0;
            const void* rgb_identity = nullptr;
            uint64_t rgb_hash = 0;
            LearnedDepthRefineSource learned_refinement_reference;
            std::vector<LearnedDepthRefineSource> learned_refinement_sources;
            std::vector<CameraSample> learned_refinement_dependencies;
            LearnedDepthRefineSelectionCache learned_refinement_selection_cache;
            LearnedDepthRefinementDiagnostics learned_refinement_selection;
            std::vector<LearnedDepthRefinementWitness> learned_refinement_witnesses;
            std::map<uint32_t, size_t> learned_refinement_reference_counts;
            std::vector<LearnedDepthRefineSource> learned_refinement_seen_sources;
            std::vector<uint32_t> learned_refinement_pending_sources;
            bool learned_refinement_seed_valid = false, learned_refinement_attempted = false;
            bool learned_refinement_restore = false;
            bool learned_refinement_initial_done = false;
            size_t learned_refinement_extra_calls = 0;
            double learned_refinement_scale = 0, learned_refinement_shift = 0, learned_refinement_graph_scale = 0;
            size_t learned_refinement_checks = 0, learned_refinement_attempts = 0;
            std::string learned_refinement_seed_reason;
            Tensor learned_refinement_confidence, learned_refinement_depth;
            double depth_metric_scale = 1.0;
            Tensor normal, rgb;
            Tensor source_rgb;
            uint64_t source_rgb_hash = 0;
            mutable Tensor fusion_depth_cpu;
            mutable uint64_t fusion_depth_revision = 0;
            struct FusionCoverage {
                uint64_t input_revision = 0;
                bool valid = false;
                std::vector<glm::vec3> camera_points;
                std::vector<glm::vec3> camera_normals;
            };
            mutable FusionCoverage fusion_coverage;
            // Strong immutable content identity for contribution reuse. Camera and
            // ordered supporting-view geometry are checked separately by fusion.
            mutable std::shared_ptr<const void> fusion_input_identity;
            mutable uint64_t fusion_identity_revision = 0;
            std::vector<float2> fit_pairs, held_out;
            size_t anchor_supply_own = 0, anchor_supply_deduplicated = 0;
            size_t anchor_supply_projected_out = 0, anchor_supply_missing_prediction = 0;
            size_t anchor_supply_neighbour = 0, anchor_supply_capped_out = 0;
            size_t measured_fit_samples = 0, measured_holdout_samples = 0;
            double projected_training_weight_min = 1, projected_training_weight_mean = 1;
            bool initial_fit_valid = false;
            int initial_fit_inliers = 0;
            // pair.x is already affine-mapped. Independent of affine_valid.
            bool anchor_pairs_aligned = false;
            // Sparse refits repeatedly sample the same immutable observed pixels.
            // Cache only those values; retain every cold plane losslessly as before.
            mutable std::unordered_map<size_t, float> observed_predictions;
            float observed_prediction(size_t index, CompressedDepthPlanes::Lease& lease) const {
                if (const auto found = observed_predictions.find(index); found != observed_predictions.end())
                    return found->second;
                if (learned_raw_payload && !lease) {
                    lease = learned_raw_payload->acquire(CompressedDepthPlanes::Planes::DepthMask);
                    if (!lease)
                        throw std::runtime_error("Depth calibration payload decode failed");
                }
                const auto depths = learned_raw_payload ? lease.depth_values() : std::span<const float>(raw_depth);
                const auto valid = learned_raw_payload ? lease.mask_values() : std::span<const float>(mask);
                const float prediction = !(valid[index] < 0.5f) && std::isfinite(depths[index]) && depths[index] > 0 ? depths[index] : 0.f;
                observed_predictions.emplace(index, prediction);
                return prediction;
            }
            std::vector<float> anchor_z;
            bool affine_valid = false;
            float affine_scale = 0, affine_shift = 0, affine_corr = 0;
            float affine_min_depth = 0, affine_max_depth = 0, affine_far_mask_depth = 0;
            std::string depth_calibration = "scale";
            std::string depth_view_gate = "permissive";
            // Per-image depth calibration persists across online landmark retirement;
            // a saved calibration still requires consistency against surviving anchors.
            bool calibration_saved = false, calibration_reused = false;
            uint64_t calibration_map_version = 0;
            size_t calibration_fit_samples = 0, calibration_holdout_samples = 0;
            uint32_t sibling_retry_seen = 0;
            uint64_t affine_revision = 0, learned_refinement_seed_affine_revision = UINT64_MAX;
            std::string calibration_reason;
            double inference_seconds = 0, affine_seconds = 0;
            bool fused = false;
            uint64_t fused_pose_rev = 0, fused_anchors_rev = 0, fused_input_revision = 0, fused_map_version = 0;
            double fused_scale = 1;
            CameraSample fused_camera;
            uint64_t input_revision = 0;
            bool host_bounded = false;
            bool host_evicted = false;
            std::shared_ptr<const std::vector<uint8_t>> rgb_compressed;
            int rgb_compressed_width = 0, rgb_compressed_height = 0;
            size_t rgb_uncompressed_bytes = 0;
            bool needs_inference = false;
            DepthCalibrationSignature calibration;

            size_t refinement_capture_bytes() const {
                size_t bytes = (learned_refinement_seed.capacity() + learned_refinement_revision_depth.capacity()) * sizeof(float);
                bytes += learned_refinement_depth.is_valid() ? learned_refinement_depth.bytes() : 0;
                bytes += learned_refinement_confidence.is_valid() ? learned_refinement_confidence.bytes() : 0;
                bytes += learned_refinement_witnesses.capacity() * sizeof(LearnedDepthRefinementWitness);
                bytes += learned_refinement_reference_counts.size() * sizeof(std::pair<const uint32_t, size_t>);
                return bytes;
            }
            void release_diagnostic_refinement_witnesses() {
                std::vector<LearnedDepthRefinementWitness>().swap(learned_refinement_witnesses);
                learned_refinement_reference_counts.clear();
                learned_refinement_reference = {};
            }
            void release_refinement_captures() {
                std::vector<float>().swap(learned_refinement_seed);
                std::vector<float>().swap(learned_refinement_revision_depth);
                learned_refinement_depth = {};
                learned_refinement_confidence = {};
                std::vector<LearnedDepthRefinementWitness>().swap(learned_refinement_witnesses);
                learned_refinement_reference_counts.clear();
                learned_refinement_sources.clear();
                learned_refinement_dependencies.clear();
                learned_refinement_seen_sources.clear();
                learned_refinement_pending_sources.clear();
                learned_refinement_reference = {};
                learned_refinement_selection_cache = {};
                learned_refinement_seed_valid = false;
                learned_refinement_attempted = false;
                learned_refinement_restore = false;
                learned_refinement_initial_done = false;
            }

            size_t accepted_size() const {
                return accepted_payload ? accepted_payload->metadata().depth_bytes / sizeof(float)
                                        : accepted_depth.size();
            }
            bool has_raw_planes() const {
                if (width <= 0 || height <= 0)
                    return false;
                const size_t pixels = size_t(width) * height;
                if (learned_raw_payload) {
                    const auto meta = learned_raw_payload->metadata();
                    return meta.width == width && meta.height == height && meta.depth_bytes == pixels * sizeof(float) &&
                           meta.normal_bytes == pixels * 3 * sizeof(float) && meta.mask_bytes == pixels * sizeof(float);
                }
                return raw_depth.size() == pixels && mask.size() == pixels && normal.is_valid() &&
                       normal.numel() == pixels * 3 && normal.dtype() == DataType::Float32;
            }
            void restore_evicted_affine_depth() const {
                if (!host_evicted || !affine_valid || !affine_depth.empty())
                    return;
                if (!learned_raw_payload)
                    throw std::runtime_error("Evicted learned depth view has no raw payload");
                const auto lease = learned_raw_payload->acquire(CompressedDepthPlanes::Planes::DepthMask);
                if (!lease)
                    throw std::runtime_error("Evicted learned depth payload decode failed");
                const auto raw = lease.depth_values(), valid = lease.mask_values();
                const size_t count = raw.size();
                assert(valid.size() == count);
                assert(width <= 0 || count == size_t(width) * height);
                if (valid.size() != count || count != size_t(width) * height ||
                    !(affine_max_depth > affine_min_depth))
                    throw std::runtime_error("Evicted learned depth calibration cannot be restored");
                apply_depth_calibration_mask(raw, valid, width, height, affine_scale, affine_shift,
                                             affine_min_depth, affine_max_depth, affine_far_mask_depth, affine_depth);
            }
            void freeze_raw_planes() {
                if (!learned_raw_payload && has_raw_planes()) {
                    const auto raw_normal = normal.as_device(Device::CPU).contiguous();
                    auto compressed = CompressedDepthPlanes::try_create(width, height, raw_depth,
                                                                        std::span<const float>(raw_normal.ptr<float>(), raw_normal.numel()), mask);
                    if (compressed) {
                        learned_raw_payload = std::move(compressed);
                        std::vector<float>().swap(raw_depth);
                        std::vector<float>().swap(mask);
                        // Payload leases retain every normal bit; drop the eager tensor only after publication.
                        normal = {};
                    }
                }
            }
        };

        Tensor read_normal(const CachedView& view) {
            const auto& payload = view.accepted_payload ? view.accepted_payload : view.learned_raw_payload;
            if (!payload)
                return view.normal;
            auto lease = payload->acquire(CompressedDepthPlanes::Planes::Normal);
            if (!lease)
                throw std::runtime_error("Depth normal decode failed");
            return Tensor::from_external_owner(lease.owner->normal_data(),
                                               {size_t(view.height), size_t(view.width), 3}, Device::CPU, DataType::Float32,
                                               std::static_pointer_cast<void>(lease.owner));
        }

        bool refinement_geometry_identical(const LearnedDepthRefineSource& a, const LearnedDepthRefineSource& b) {
            if (a.width != b.width || a.height != b.height || a.fx != b.fx || a.fy != b.fy || a.cx != b.cx || a.cy != b.cy)
                return false;
            for (int column = 0; column < 3; ++column) {
                if (a.center[column] != b.center[column])
                    return false;
                for (int row = 0; row < 3; ++row)
                    if (a.rotation[column][row] != b.rotation[column][row])
                        return false;
            }
            return true;
        }

        std::map<uint32_t, size_t> refinement_reference_counts(std::span<const LearnedDepthRefinementWitness> witnesses) {
            std::vector<std::pair<uint32_t, size_t>> flat;
            flat.reserve(16);
            auto bump = [&](uint32_t id) {
                for (auto& entry : flat) {
                    if (entry.first == id) {
                        ++entry.second;
                        return;
                    }
                }
                flat.emplace_back(id, size_t(1));
            };
            for (const auto& witness : witnesses) {
                if (witness.first != UINT32_MAX) {
                    bump(witness.first);
                    bump(witness.second);
                }
            }
            std::map<uint32_t, size_t> counts;
            for (const auto& [id, count] : flat)
                counts.emplace(id, count);
            return counts;
        }

        size_t invalidate_refinement_pixels(CachedView& view, const std::unordered_set<uint32_t>& invalid_sources) {
            auto witnesses = view.learned_refinement_witnesses;
            std::vector<float> depth = view.accepted_depth;
            if (depth.size() != witnesses.size() && view.accepted_payload) {
                if (const auto saved = view.accepted_payload->acquireDepth(); saved && saved->size() == witnesses.size())
                    depth = *saved;
            }
            if (depth.size() != witnesses.size())
                return 0;
            auto counts = refinement_reference_counts(witnesses);
            size_t invalidated = 0;
            for (size_t pixel = 0; pixel < witnesses.size(); ++pixel) {
                auto& witness = witnesses[pixel];
                if (witness.first == UINT32_MAX ||
                    (!invalid_sources.contains(witness.first) && !invalid_sources.contains(witness.second)))
                    continue;
                for (uint32_t id : {witness.first, witness.second})
                    if (--counts.at(id) == 0)
                        counts.erase(id);
                witness = {};
                depth.at(pixel) = view.learned_refinement_seed.at(pixel);
                ++invalidated;
            }
            if (!invalidated)
                return 0;
            auto confidence = Tensor::zeros({size_t(view.height), size_t(view.width)}, Device::CPU);
            for (size_t pixel = 0; pixel < witnesses.size(); ++pixel)
                confidence.ptr<float>()[pixel] = witnesses[pixel].first == UINT32_MAX ? 0.f : 1.f;
            auto field = Tensor::from_vector(depth, {size_t(view.height), size_t(view.width)}, Device::CPU);
            auto sources = view.learned_refinement_sources;
            auto dependencies = view.learned_refinement_dependencies;
            std::erase_if(sources, [&](const auto& source) { return !counts.contains(source.keyframe_id); });
            std::erase_if(dependencies, [&](const auto& camera) { return !counts.contains(camera.id); });
            std::swap(view.accepted_depth, depth);
            std::swap(view.learned_refinement_witnesses, witnesses);
            std::swap(view.learned_refinement_reference_counts, counts);
            std::swap(view.learned_refinement_confidence, confidence);
            std::swap(view.learned_refinement_depth, field);
            std::swap(view.learned_refinement_sources, sources);
            std::swap(view.learned_refinement_dependencies, dependencies);
            return invalidated;
        }

        struct RetainedLearnedPlanes {
            std::vector<CompressedDepthPlanes::Lease> leases;
            size_t bytes = 0;
        };

        RetainedLearnedPlanes retain_learned_planes(std::span<CachedView* const> work,
                                                    std::span<CachedView* const> accepted, size_t budget) {
            RetainedLearnedPlanes retained;
            std::unordered_set<const CompressedDepthPlanes*> seen;
            const auto retain = [&](const CachedView* view, bool required) {
                const auto& payload = view->learned_raw_payload;
                if (!payload || seen.contains(payload.get()))
                    return;
                const auto& metadata = payload->metadata();
                const size_t bytes = metadata.depth_bytes + metadata.normal_bytes + metadata.mask_bytes;
                if (!required && (retained.bytes > budget || bytes > budget - retained.bytes))
                    return;
                retained.leases.push_back(payload->acquire());
                retained.bytes += bytes;
                seen.insert(payload.get());
            };
            // Keep the existing working-neighborhood ownership guarantee. An unusually
            // large active neighborhood can exceed the retention budget until its work
            // completes. Extra accepted views must fit; every cold view stays available.
            for (const auto* view : work)
                retain(view, true);
            for (const auto* view : accepted)
                retain(view, false);
            return retained;
        }

        struct LearnedReadView {
            CompressedDepthPlanes::Lease lease;
            Tensor eager_normal;
            std::span<const float> depth, normal, mask;
        };

        LearnedReadView read_raw_planes(const CachedView& view) {
            LearnedReadView result;
            if (view.learned_raw_payload) {
                result.lease = view.learned_raw_payload->acquire();
                result.depth = result.lease.depth_values();
                result.normal = result.lease.normal_values();
                result.mask = result.lease.mask_values();
            } else {
                result.depth = view.raw_depth;
                result.mask = view.mask;
                if (view.normal.is_valid() && view.normal.dtype() == DataType::Float32) {
                    result.eager_normal = view.normal.as_device(Device::CPU).contiguous();
                    result.normal = {result.eager_normal.ptr<float>(), result.eager_normal.numel()};
                }
            }
            return result;
        }

        using FusionDependency = DepthSurfaceDependency;

        struct GraphView {
            uint32_t id = 0;
            CameraSample camera;
            int width = 0, height = 0;
            double fx = 0, fy = 0, cx = 0, cy = 0;
            const std::vector<float>* affine = nullptr;
            struct Sample {
                int x, y;
                float mask;
            };
            std::vector<Sample> samples;
            Tensor normal;
            std::vector<float2> fit_pairs, held_out;
        };

        struct PairClass {
            DepthObservationClass edge_class = DepthObservationClass::Unknown;
            DepthEdgeProvenance provenance = DepthEdgeProvenance::TemporalIndexProxy;
        };

        struct FrozenPixel {
            size_t i = 0, j = 0;
            int x = 0, y = 0;
        };

        struct ClassAgg {
            std::unordered_set<uint64_t> observations;
            std::unordered_set<uint64_t> tracks;
            double weight2_sum = 0;
            size_t weight_count = 0;
            float conf_min = std::numeric_limits<float>::infinity();
            float conf_max = 0.f;
            void add(uint64_t observation, uint64_t chain_a, uint64_t chain_b, float weight) {
                if (observations.insert(observation).second) {
                    const double w = double(weight);
                    weight2_sum += w * w;
                    ++weight_count;
                    conf_min = std::min(conf_min, weight);
                    conf_max = std::max(conf_max, weight);
                }
                if (chain_a)
                    tracks.insert(chain_a);
                if (chain_b)
                    tracks.insert(chain_b); // Loop keeps both immutable endpoint chain IDs.
            }
            bool empty() const { return observations.empty(); }
            double mean_information() const {
                if (weight_count == 0)
                    return 0;
                return std::clamp(weight2_sum / double(weight_count),
                                  double(kDepthFrontendInformationMin), double(kDepthFrontendInformationMax));
            }
        };

        struct PairProven {
            ClassAgg sequential, loop, local_geometry;
        };

        struct ScaleGraphResult {
            bool attempted = false;
            bool accepted = false;
            std::string reason = "skipped_no_graph";
            std::vector<double> scales;
            DepthAcceptanceMetrics metrics;
            size_t temporal_proxy_pairs = 0, speculative_revisit_pairs = 0, proven_sequential_pairs = 0, proven_loop_pairs = 0;
            size_t residuals = 0;
            double graph_seconds = 0, validation_seconds = 0;
            DepthProvenanceStats provenance;
            std::vector<uint64_t> sequential_observation_ids, sequential_track_ids;
            std::vector<uint64_t> loop_observation_ids, loop_track_ids;
            std::vector<uint64_t> local_observation_ids, local_track_ids;
        };

        uint64_t unordered_pair_key(uint32_t a, uint32_t b) {
            const uint32_t lo = std::min(a, b), hi = std::max(a, b);
            return (uint64_t(lo) << 32) | uint64_t(hi);
        }
        std::vector<uint64_t> sorted_ids(const std::unordered_set<uint64_t>& ids) {
            std::vector<uint64_t> out(ids.begin(), ids.end());
            std::sort(out.begin(), out.end());
            return out;
        }
        uint64_t mix_ids(uint64_t h, const std::vector<uint64_t>& ids) {
            h = mix64(h ^ mix64(ids.size()));
            for (uint64_t id : ids)
                h = mix64(h ^ id);
            return h;
        }
        void fold_confidence(float& lo, float& hi, float value) {
            if (!std::isfinite(value) || value <= 0.f)
                return;
            lo = std::min(lo, value);
            hi = std::max(hi, value);
        }
        enum class ProvenBucket : uint8_t { None,
                                            Sequential,
                                            Loop,
                                            LocalGeometry };
        ProvenBucket proven_bucket(const DepthPairProvenance& rec) {
            if (rec.edge_class == DepthObservationClass::ProvenLoop)
                return ProvenBucket::Loop;
            if (rec.edge_class == DepthObservationClass::ProvenSequential)
                return ProvenBucket::Sequential;
            if (rec.provenance == DepthEdgeProvenance::RootLoopObservation)
                return ProvenBucket::Loop;
            if (rec.provenance == DepthEdgeProvenance::RootSequentialTrack)
                return ProvenBucket::Sequential;
            if (rec.edge_class == DepthObservationClass::LocalGeometry || rec.provenance == DepthEdgeProvenance::RootLocalGeometry)
                return ProvenBucket::LocalGeometry;
            return ProvenBucket::None;
        }
        PairClass proxy_pair(size_t ia, size_t ib, double span, const glm::dvec3& ca, const glm::dvec3& cb,
                             const glm::dmat3& Ra, const glm::dmat3& Rb, bool& skip) {
            skip = false;
            const bool sequential = (ia > ib ? ia - ib : ib - ia) <= 4;
            if (!sequential) {
                if (glm::length(ca - cb) > span * 0.25 || glm::dot(Ra[2], Rb[2]) < 0.35) {
                    skip = true;
                    return {};
                }
                return {DepthObservationClass::SpeculativeRevisit, DepthEdgeProvenance::SpatialOverlapProxy};
            }
            return {DepthObservationClass::SequentialTemporal, DepthEdgeProvenance::TemporalIndexProxy};
        }
        bool huber_loss(DepthObservationClass c) {
            return c == DepthObservationClass::SequentialTemporal || c == DepthObservationClass::ProvenSequential;
        }

        struct ProvenIndex {
            std::unordered_map<uint64_t, PairProven> pairs;
            DepthProvenanceStats stats;
        };
        ProvenIndex index_pair_provenance(const std::vector<GraphView>& views,
                                          const std::vector<DepthPairProvenance>& supplied) {
            ProvenIndex index;
            index.stats.supplied_records = supplied.size();
            std::unordered_set<uint32_t> in_graph;
            in_graph.reserve(views.size());
            for (const auto& view : views)
                in_graph.insert(view.id);
            std::unordered_set<uint64_t> seen_observation;
            seen_observation.reserve(supplied.size());
            for (const auto& rec : supplied) {
                if (rec.observation_id == 0) {
                    ++index.stats.excluded_missing_observation_id;
                    ++index.stats.excluded_records;
                    continue;
                }
                if (!std::isfinite(rec.empirical_weight) || !(rec.empirical_weight > 0.f)) {
                    ++index.stats.excluded_invalid_confidence;
                    ++index.stats.excluded_records;
                    continue;
                }
                const auto bucket = proven_bucket(rec);
                if (bucket == ProvenBucket::None) {
                    ++index.stats.excluded_untrusted_class;
                    ++index.stats.excluded_records;
                    continue;
                }
                if (rec.keyframe_a == rec.keyframe_b || !in_graph.contains(rec.keyframe_a) || !in_graph.contains(rec.keyframe_b)) {
                    ++index.stats.excluded_outside_working_graph;
                    ++index.stats.excluded_records;
                    continue;
                }
                if (!seen_observation.insert(rec.observation_id).second) {
                    ++index.stats.excluded_duplicate_observation;
                    ++index.stats.excluded_records;
                    continue;
                }
                auto& pair = index.pairs[unordered_pair_key(rec.keyframe_a, rec.keyframe_b)];
                auto& group = bucket == ProvenBucket::Sequential ? pair.sequential : (bucket == ProvenBucket::Loop ? pair.loop : pair.local_geometry);
                group.add(rec.observation_id, rec.chain_id_a, rec.chain_id_b, rec.empirical_weight);
            }
            return index;
        }

        bool reproject_abs_log(const GraphView& src, const GraphView& dst, int x, int y, double s_src, double s_dst, double& abs_log);

        struct PairGeometry {
            std::vector<Eigen::Vector3d> constraints;
            std::vector<float> mask_confidence;
            std::vector<FrozenPixel> frozen;
        };
        PairGeometry pair_geometry(const std::vector<GraphView>& views, size_t i, size_t j) {
            PairGeometry out;
            const auto& view = views[i];
            const auto& other = views[j];
            if (!view.normal.is_valid() || !other.normal.is_valid())
                return out;
            const auto* normals = view.normal.ptr<float>();
            const auto* other_normals = other.normal.ptr<float>();
            const auto rotation = glm::transpose(other.camera.rotation) * view.camera.rotation;
            const auto translation = glm::transpose(other.camera.rotation) * (view.camera.center - other.camera.center);
            for (const auto& [x, y, mask] : view.samples) {
                const size_t index = size_t(y) * view.width + x;
                const double z = (*view.affine)[index];
                const auto rotated = rotation * glm::dvec3((x - view.cx) * z / view.fx, (y - view.cy) * z / view.fy, z);
                const auto q = rotated + translation;
                int u, v;
                if (!project(other.width, other.height, other.fx, other.fy, other.cx, other.cy, q, u, v))
                    continue;
                const size_t k = size_t(v) * other.width + u;
                if (!other.affine || k >= other.affine->size())
                    continue;
                const double d = (*other.affine)[k];
                if (!(d > 0) || std::abs(std::log(q.z / d)) > std::log(1.3))
                    continue;
                const auto n = rotation * glm::dvec3(normals[3 * index], normals[3 * index + 1], normals[3 * index + 2]);
                const glm::dvec3 n2(other_normals[3 * k], other_normals[3 * k + 1], other_normals[3 * k + 2]);
                if (std::abs(glm::dot(n, n2)) < 0.8)
                    continue;
                if (validation_lattice(view.id, other.id, x, y)) {
                    double dummy = 0;
                    if (reproject_abs_log(views[i], views[j], x, y, 1, 1, dummy))
                        out.frozen.push_back({i, j, x, y});
                    continue;
                }
                out.constraints.emplace_back(rotated.z, translation.z, d);
                out.mask_confidence.push_back(mask);
            }
            return out;
        }

        bool reproject_abs_log(const GraphView& src, const GraphView& dst, int x, int y, double s_src, double s_dst, double& abs_log) {
            const size_t index = size_t(y) * src.width + x;
            if (!src.affine || index >= src.affine->size())
                return false;
            const double z = s_src * (*src.affine)[index];
            if (!(z > 0) || !std::isfinite(z))
                return false;
            const auto rotation = glm::transpose(dst.camera.rotation) * src.camera.rotation;
            const auto translation = glm::transpose(dst.camera.rotation) * (src.camera.center - dst.camera.center);
            const auto q = rotation * glm::dvec3((x - src.cx) * z / src.fx, (y - src.cy) * z / src.fy, z) + translation;
            int u, v;
            if (!project(dst.width, dst.height, dst.fx, dst.fy, dst.cx, dst.cy, q, u, v))
                return false;
            const size_t k = size_t(v) * dst.width + u;
            if (!dst.affine || k >= dst.affine->size())
                return false;
            const double d = s_dst * (*dst.affine)[k];
            if (!(d > 0) || !std::isfinite(d) || !(q.z > 0))
                return false;
            abs_log = std::abs(std::log(std::max(q.z, 1e-6) / std::max(d, 1e-6)));
            return true;
        }

        void finish_provenance_ids(ScaleGraphResult& out) {
            auto& p = out.provenance;
            p.sequential.unique_observations = out.sequential_observation_ids.size();
            p.sequential.unique_tracks = out.sequential_track_ids.size();
            p.loop.unique_observations = out.loop_observation_ids.size();
            p.loop.unique_tracks = out.loop_track_ids.size();
            p.local_geometry.unique_observations = out.local_observation_ids.size();
            p.local_geometry.unique_tracks = out.local_track_ids.size();
        }

        ScaleGraphResult refineDepthScales(std::vector<GraphView>& views, double scene_span,
                                           const std::vector<DepthPairProvenance>& supplied, const std::stop_token stop,
                                           const bool uniform_overlap_loss = false) {
            ScaleGraphResult out;
            out.scales.assign(views.size(), 1.0);
            auto index = index_pair_provenance(views, supplied);
            out.provenance = index.stats;
            out.provenance.residual_weighting = "uncalibrated_frontend_mean_w2_x_depth_mask_not_covariance";
            uint64_t identity = mix64(0xD3B07E11ULL ^ mix64(views.size()));
            for (const auto& view : views)
                identity = mix64(identity ^ mix64(view.id));
            const auto stamp_identity = [&] {
                out.provenance.identity_hash = identity ? identity : 1;
                finish_provenance_ids(out);
            };
            const auto began = std::chrono::steady_clock::now();
            if (views.size() < 2) {
                out.reason = "skipped_single_view";
                stamp_identity();
                return out;
            }
            std::vector<double> scales(views.size(), 0.0);
            std::vector<DepthAnchorFactor> anchor_factors;
            for (size_t i = 0; i < views.size(); ++i) {
                const auto& pairs = views[i].fit_pairs;
                const double inv_n = 1.0 / double(std::max(size_t(1), pairs.size()));
                const double delta_anchor = 1.0 / std::sqrt(double(std::max(size_t(1), pairs.size())));
                for (const auto& pair : pairs) {
                    if (pair.x <= 0 || pair.y <= 0)
                        continue;
                    anchor_factors.push_back({int(i), std::log(pair.y / pair.x), inv_n / (0.05 * 0.05), ScaleLossKind::Huber, delta_anchor});
                }
                anchor_factors.push_back({int(i), 0.0, 25.0, ScaleLossKind::Quadratic, 0.0});
            }
            std::vector<DepthOverlapFactor> overlap_factors;
            std::vector<FrozenPixel> frozen;
            size_t fit_pairs = 0;
            std::unordered_set<uint64_t> consumed_seq_obs, consumed_seq_trk, consumed_loop_obs, consumed_loop_trk, consumed_local_obs, consumed_local_trk;
            auto add_group = [&](size_t i, size_t j, DepthObservationClass cls, double class_info, double partition, const PairGeometry& geo) {
                const double info_scale = class_info * partition;
                const double denom = 0.08 * 0.08 * double(geo.constraints.size());
                const double delta_norm = 1.0 / std::sqrt(double(geo.constraints.size()));
                const ScaleLossKind loss_kind = (uniform_overlap_loss || huber_loss(cls))
                                                    ? ScaleLossKind::Huber
                                                    : ScaleLossKind::Cauchy;
                for (size_t e = 0; e < geo.constraints.size(); ++e) {
                    const double combined = info_scale * double(geo.mask_confidence[e]);
                    double information = std::max(combined, 0.0) / denom;
                    if (!std::isfinite(information) || !(information > 0))
                        information = 1e-12; // numerical floor, not invented confidence
                    overlap_factors.push_back({int(i), int(j), geo.constraints[e], information, loss_kind, delta_norm});
                }
                switch (cls) {
                case DepthObservationClass::SequentialTemporal:
                    ++out.temporal_proxy_pairs;
                    ++out.provenance.proxy_groups;
                    break;
                case DepthObservationClass::SpeculativeRevisit:
                    ++out.speculative_revisit_pairs;
                    ++out.provenance.proxy_groups;
                    break;
                case DepthObservationClass::ProvenSequential:
                    ++out.proven_sequential_pairs;
                    ++out.provenance.sequential_groups;
                    ++out.provenance.sequential.pairs;
                    ++out.provenance.sequential.groups;
                    out.provenance.sequential.residuals += geo.constraints.size();
                    break;
                case DepthObservationClass::LocalGeometry:
                    ++out.provenance.local_geometry_groups;
                    ++out.provenance.local_geometry.pairs;
                    ++out.provenance.local_geometry.groups;
                    out.provenance.local_geometry.residuals += geo.constraints.size();
                    break;
                case DepthObservationClass::ProvenLoop:
                    ++out.proven_loop_pairs;
                    ++out.provenance.loop_groups;
                    ++out.provenance.loop.pairs;
                    ++out.provenance.loop.groups;
                    out.provenance.loop.residuals += geo.constraints.size();
                    break;
                default:
                    ++out.speculative_revisit_pairs;
                    ++out.provenance.proxy_groups;
                    break;
                }
            };
            for (size_t i = 0; i < views.size(); ++i) {
                if (stop.stop_requested())
                    break;
                const auto& view = views[i];
                struct ProxyCand {
                    size_t j = 0;
                    double dist = 0.0;
                    double dt = 0.0;
                    PairClass cls{};
                };
                std::vector<ProxyCand> spatial_proxies;
                std::vector<std::pair<size_t, PairClass>> selected_pairs;
                for (size_t j = i + 1; j < views.size(); ++j) {
                    const auto& other = views[j];
                    const uint64_t key = unordered_pair_key(view.id, other.id);
                    const auto found = index.pairs.find(key);
                    const PairProven* proven = found == index.pairs.end() ? nullptr : &found->second;
                    const bool has_seq = proven && !proven->sequential.empty();
                    const bool has_loop = proven && !proven->loop.empty();
                    const bool has_local = proven && !proven->local_geometry.empty();
                    if (has_seq || has_loop || has_local) {
                        selected_pairs.emplace_back(j, PairClass{});
                        continue;
                    }
                    bool skip = false;
                    const PairClass proxy = proxy_pair(i, j, scene_span, view.camera.center, other.camera.center,
                                                       view.camera.rotation, other.camera.rotation, skip);
                    if (skip)
                        continue;
                    if (proxy.edge_class == DepthObservationClass::SequentialTemporal) {
                        selected_pairs.emplace_back(j, proxy);
                    } else {
                        const double dist = glm::length(view.camera.center - other.camera.center);
                        const double dt = (std::isfinite(view.camera.timestamp) && std::isfinite(other.camera.timestamp))
                                              ? std::abs(view.camera.timestamp - other.camera.timestamp)
                                              : 0.0;
                        spatial_proxies.push_back({j, dist, dt, proxy});
                    }
                }
                if (!spatial_proxies.empty()) {
                    // Keep the closest spatial neighbors PLUS cross-pass / loop-closure revisits
                    // so global scale graphs stay O(N) while bridging loops and multi-video revisits.
                    std::sort(spatial_proxies.begin(), spatial_proxies.end(),
                              [](const ProxyCand& a, const ProxyCand& b) {
                                  return a.dist != b.dist ? a.dist < b.dist : a.j < b.j;
                              });
                    std::unordered_set<size_t> picked;
                    size_t added_near = 0;
                    for (const auto& cand : spatial_proxies) {
                        if (added_near >= 6)
                            break;
                        selected_pairs.emplace_back(cand.j, cand.cls);
                        picked.insert(cand.j);
                        ++added_near;
                    }
                    size_t added_revisit = 0;
                    for (const auto& cand : spatial_proxies) {
                        if (added_revisit >= 4)
                            break;
                        if (cand.dt >= kDepthRevisitGapSeconds && !picked.contains(cand.j)) {
                            selected_pairs.emplace_back(cand.j, cand.cls);
                            picked.insert(cand.j);
                            ++added_revisit;
                        }
                    }
                    std::sort(selected_pairs.begin(), selected_pairs.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
                }
                for (const auto& [j, proxy] : selected_pairs) {
                    const auto& other = views[j];
                    const uint64_t key = unordered_pair_key(view.id, other.id);
                    const auto found = index.pairs.find(key);
                    const PairProven* proven = found == index.pairs.end() ? nullptr : &found->second;
                    const bool has_seq = proven && !proven->sequential.empty();
                    const bool has_loop = proven && !proven->loop.empty();
                    const bool has_local = proven && !proven->local_geometry.empty();
                    const auto geo = pair_geometry(views, i, j);
                    if (geo.constraints.size() < 24)
                        continue;
                    frozen.insert(frozen.end(), geo.frozen.begin(), geo.frozen.end());
                    fit_pairs += geo.constraints.size();
                    ++out.provenance.admitted_pairs;
                    if (!geo.frozen.empty())
                        ++out.provenance.validation_pairs;
                    identity = mix64(identity ^ key);
                    if (has_seq || has_loop || has_local) {
                        const double n_seq = has_seq ? double(proven->sequential.observations.size()) : 0.0;
                        const double n_loop = has_loop ? double(proven->loop.observations.size()) : 0.0;
                        const double n_local = has_local ? double(proven->local_geometry.observations.size()) : 0.0;
                        const double n_support = n_seq + n_loop + n_local;
                        const double frac_seq = n_support > 0.0 ? n_seq / n_support : 0.0;
                        const double frac_loop = n_support > 0.0 ? n_loop / n_support : 0.0;
                        if (has_seq) {
                            const double partition = frac_seq;
                            add_group(i, j, DepthObservationClass::ProvenSequential,
                                      proven->sequential.mean_information(), partition, geo);
                            consumed_seq_obs.insert(proven->sequential.observations.begin(), proven->sequential.observations.end());
                            consumed_seq_trk.insert(proven->sequential.tracks.begin(), proven->sequential.tracks.end());
                            fold_confidence(out.provenance.sequential.confidence_min, out.provenance.sequential.confidence_max,
                                            proven->sequential.conf_min);
                            fold_confidence(out.provenance.sequential.confidence_min, out.provenance.sequential.confidence_max,
                                            proven->sequential.conf_max);
                            fold_confidence(out.provenance.confidence_min, out.provenance.confidence_max, proven->sequential.conf_min);
                            fold_confidence(out.provenance.confidence_min, out.provenance.confidence_max, proven->sequential.conf_max);
                            identity = mix64(identity ^ 1);
                            identity = mix_ids(identity, sorted_ids(proven->sequential.observations));
                            identity = mix_ids(identity, sorted_ids(proven->sequential.tracks));
                        }
                        if (has_loop) {
                            const double partition = frac_loop;
                            add_group(i, j, DepthObservationClass::ProvenLoop,
                                      proven->loop.mean_information(), partition, geo);
                            consumed_loop_obs.insert(proven->loop.observations.begin(), proven->loop.observations.end());
                            consumed_loop_trk.insert(proven->loop.tracks.begin(), proven->loop.tracks.end());
                            fold_confidence(out.provenance.loop.confidence_min, out.provenance.loop.confidence_max,
                                            proven->loop.conf_min);
                            fold_confidence(out.provenance.loop.confidence_min, out.provenance.loop.confidence_max,
                                            proven->loop.conf_max);
                            fold_confidence(out.provenance.confidence_min, out.provenance.confidence_max, proven->loop.conf_min);
                            fold_confidence(out.provenance.confidence_min, out.provenance.confidence_max, proven->loop.conf_max);
                            identity = mix64(identity ^ 2);
                            identity = mix_ids(identity, sorted_ids(proven->loop.observations));
                            identity = mix_ids(identity, sorted_ids(proven->loop.tracks));
                        }
                        if (has_local) {
                            const auto& group = proven->local_geometry;
                            const double partition = n_local / n_support;
                            add_group(i, j, DepthObservationClass::LocalGeometry, group.mean_information(), partition, geo);
                            consumed_local_obs.insert(group.observations.begin(), group.observations.end());
                            consumed_local_trk.insert(group.tracks.begin(), group.tracks.end());
                            fold_confidence(out.provenance.local_geometry.confidence_min, out.provenance.local_geometry.confidence_max, group.conf_min);
                            fold_confidence(out.provenance.local_geometry.confidence_min, out.provenance.local_geometry.confidence_max, group.conf_max);
                            fold_confidence(out.provenance.confidence_min, out.provenance.confidence_max, group.conf_min);
                            fold_confidence(out.provenance.confidence_min, out.provenance.confidence_max, group.conf_max);
                            identity = mix64(identity ^ 4);
                            identity = mix_ids(identity, sorted_ids(group.observations));
                            identity = mix_ids(identity, sorted_ids(group.tracks));
                        }
                    } else {
                        add_group(i, j, proxy.edge_class, 1.0, 1.0, geo);
                        identity = mix64(identity ^ 3 ^ uint64_t(proxy.edge_class));
                    }
                }
            }
            // The solver and frozen validation only reproject affine depth.
            for (auto& view : views)
                view.normal = {};
            out.sequential_observation_ids = sorted_ids(consumed_seq_obs);
            out.sequential_track_ids = sorted_ids(consumed_seq_trk);
            out.loop_observation_ids = sorted_ids(consumed_loop_obs);
            out.loop_track_ids = sorted_ids(consumed_loop_trk);
            out.local_observation_ids = sorted_ids(consumed_local_obs);
            out.local_track_ids = sorted_ids(consumed_local_trk);
            uint64_t vhash = mix64(frozen.size());
            for (const auto& p : frozen) {
                vhash = mix64(vhash ^ unordered_pair_key(views[p.i].id, views[p.j].id));
                vhash = mix64(vhash ^ (uint64_t(uint32_t(p.x)) << 32 | uint32_t(p.y)));
            }
            out.provenance.validation_frozen_pixels = frozen.size();
            out.provenance.validation_population_hash = vhash ? vhash : 1;
            stamp_identity();
            out.attempted = true;
            out.residuals = anchor_factors.size() + overlap_factors.size();
            if (stop.stop_requested()) {
                out.reason = "rejected_stop_requested";
                out.graph_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                return out;
            }
            if (fit_pairs == 0) {
                out.reason = "skipped_no_overlap_constraints";
                out.graph_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                return out;
            }
            const double log_min = std::log(1.0 - kDepthScaleGraphBound + 1e-4);
            const double log_max = std::log(1.0 + kDepthScaleGraphBound - 1e-4);
            for (double delta : {1.5, 1.0, 0.5}) {
                if (stop.stop_requested())
                    break;
                optimizeDepthScaleGraph(scales, anchor_factors, overlap_factors, delta, 5, log_min, log_max);
            }
            const auto graph_done = std::chrono::steady_clock::now();
            out.graph_seconds = std::chrono::duration<double>(graph_done - began).count();
            if (stop.stop_requested()) {
                out.reason = "rejected_stop_requested";
                return out;
            }

            auto& m = out.metrics;
            m.scales_positive_finite = true;
            m.scales_within_bound = true;
            for (size_t i = 0; i < views.size(); ++i) {
                const double scale = std::exp(scales[i]);
                out.scales[i] = scale;
                m.max_relative_scale_change = std::max(m.max_relative_scale_change, std::abs(scale - 1));
                if (!std::isfinite(scale) || !(scale > 0))
                    m.scales_positive_finite = false;
                if (!(scale > 1.0 - kDepthScaleGraphBound && scale < 1.0 + kDepthScaleGraphBound))
                    m.scales_within_bound = false;
            }

            std::vector<float> dense_before, dense_after;
            size_t dense_invalid = 0;
            for (const auto& p : frozen) {
                double before = inf, after = inf;
                const bool ok_before = reproject_abs_log(views[p.i], views[p.j], p.x, p.y, 1, 1, before);
                const bool ok_after = reproject_abs_log(views[p.i], views[p.j], p.x, p.y, out.scales[p.i], out.scales[p.j], after);
                if (ok_before) {
                    dense_before.push_back(float(before));
                    ++m.dense_support_before;
                }
                if (ok_after) {
                    dense_after.push_back(float(after));
                    ++m.dense_support_after;
                } else {
                    dense_after.push_back(std::numeric_limits<float>::infinity());
                    ++dense_invalid;
                }
            }
            m.dense_invalid_after = dense_invalid;
            m.dense_log_median_before = quantile(dense_before, 0.5);
            m.dense_log_median_after = quantile(dense_after, 0.5);
            m.dense_log_p90_before = quantile(dense_before, 0.9);
            m.dense_log_p90_after = quantile(dense_after, 0.9);

            const bool strong_dense_gain =
                std::isfinite(m.dense_log_median_before) && std::isfinite(m.dense_log_median_after) &&
                (m.dense_log_median_after <= m.dense_log_median_before * 0.85 ||
                 (std::isfinite(m.dense_log_p90_before) && std::isfinite(m.dense_log_p90_after) &&
                  m.dense_log_median_after <= m.dense_log_median_before * 0.90 &&
                  m.dense_log_p90_after <= m.dense_log_p90_before * 0.85));
            const bool very_strong_dense_gain = std::isfinite(m.dense_log_median_before) && std::isfinite(m.dense_log_median_after) &&
                                                m.dense_log_median_after <= m.dense_log_median_before * 0.75;
            std::vector<float> sparse_before, sparse_after;
            bool per_view_catastrophic = false;
            size_t adequate_views = 0;
            size_t soft_failed_views = 0;
            const double pv_med_add = very_strong_dense_gain ? 0.14 : 0.06;
            const double pv_med_mul = very_strong_dense_gain ? 2.20 : 1.60;
            const double pv_p90_add = very_strong_dense_gain ? 0.20 : 0.12;
            const double pv_p90_mul = very_strong_dense_gain ? 2.00 : 1.60;
            for (size_t i = 0; i < views.size(); ++i) {
                std::vector<float> vb, va;
                for (const auto& p : views[i].held_out) {
                    if (!(p.x > 0) || !(p.y > 0))
                        continue;
                    const float b = std::abs(p.x - p.y) / p.y;
                    const double scaled = out.scales[i] * p.x;
                    if (!std::isfinite(scaled) || !(scaled > 0)) {
                        per_view_catastrophic = true;
                        continue;
                    }
                    const float a = float(std::abs(scaled - p.y) / p.y);
                    vb.push_back(b);
                    va.push_back(a);
                    sparse_before.push_back(b);
                    sparse_after.push_back(a);
                }
                DepthSparseHoldout hold;
                hold.keyframe_id = views[i].id;
                hold.samples = vb.size();
                hold.adequate = hold.samples >= 16;
                const double med_b = quantile(vb, 0.5), p90_b = quantile(vb, 0.9);
                const double med_a = quantile(va, 0.5), p90_a = quantile(va, 0.9);
                hold.median_relative = med_a;
                hold.p90_relative = p90_a;
                // Guard against catastrophic per-view scale blowup while permitting bounded
                // single-view sparse shift when multi-view scale reconciliation aligns loops.
                hold.passed = !hold.adequate ||
                              (med_a <= std::max(med_b + pv_med_add, med_b * pv_med_mul) &&
                               p90_a <= std::max(p90_b + pv_p90_add, p90_b * pv_p90_mul));
                if (hold.adequate) {
                    ++adequate_views;
                    if (!hold.passed)
                        ++soft_failed_views;
                    if (!std::isfinite(med_a) || med_a > std::max(0.35, med_b * 2.5))
                        per_view_catastrophic = true;
                }
                m.per_view_sparse.push_back(hold);
            }
            m.sparse_support = sparse_before.size();
            m.sparse_median_before = quantile(sparse_before, 0.5);
            m.sparse_median_after = quantile(sparse_after, 0.5);
            m.sparse_p90_before = quantile(sparse_before, 0.9);
            m.sparse_p90_after = quantile(sparse_after, 0.9);
            out.validation_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - graph_done).count();

            auto reason_with_metrics = [&](const char* token) {
                return std::format("{} sparse_median {:.7f}->{:.7f} sparse_p90 {:.7f}->{:.7f} dense_log_median {:.7f}->{:.7f} "
                                   "dense_log_p90 {:.7f}->{:.7f} dense_support {}->{} dense_invalid {} max_scale_change {:.6f}",
                                   token, m.sparse_median_before, m.sparse_median_after, m.sparse_p90_before, m.sparse_p90_after,
                                   m.dense_log_median_before, m.dense_log_median_after, m.dense_log_p90_before, m.dense_log_p90_after,
                                   m.dense_support_before, m.dense_support_after, m.dense_invalid_after, m.max_relative_scale_change);
            };

            if (!m.scales_positive_finite) {
                out.reason = reason_with_metrics("rejected_scale_not_positive_finite");
                return out;
            }
            if (!m.scales_within_bound) {
                out.reason = reason_with_metrics("rejected_scale_exceeds_20pct");
                return out;
            }
            if (frozen.size() < 24 || m.dense_support_before < 24) {
                out.reason = reason_with_metrics("rejected_insufficient_cross_view_validation");
                return out;
            }
            if (m.dense_support_before != frozen.size() || dense_after.size() != frozen.size()) {
                out.reason = reason_with_metrics("rejected_validation_support_changed");
                return out;
            }
            if (!(std::isfinite(m.dense_log_median_before) && std::isfinite(m.dense_log_median_after)) ||
                m.dense_log_median_after > m.dense_log_median_before * (1.0 - kDepthScaleGraphMinLogMedianImprovement)) {
                out.reason = reason_with_metrics("rejected_dense_log_median_improvement_below_1.5pct");
                return out;
            }
            if (!(std::isfinite(m.dense_log_p90_before) && std::isfinite(m.dense_log_p90_after)) ||
                m.dense_log_p90_after > m.dense_log_p90_before * 1.01) {
                out.reason = reason_with_metrics("rejected_dense_log_p90_degraded");
                return out;
            }
            if (m.sparse_support == 0) {
                out.reason = reason_with_metrics("rejected_insufficient_sparse_holdout");
                return out;
            }
            if (!preservesSparseHoldout(m.sparse_median_before, m.sparse_median_after,
                                        m.sparse_p90_before, m.sparse_p90_after)) {
                out.reason = reason_with_metrics("rejected_sparse_holdout_degraded");
                return out;
            }
            const size_t max_soft_failed =
                adequate_views >= 20 ? std::max<size_t>(1, (adequate_views * (very_strong_dense_gain ? 12 : 5)) / 100)
                                     : (strong_dense_gain ? size_t(1) : size_t(0));
            if (per_view_catastrophic || soft_failed_views > max_soft_failed) {
                out.reason = reason_with_metrics("rejected_per_view_sparse_holdout");
                return out;
            }
            out.accepted = true;
            out.reason = reason_with_metrics("accepted_independent_validation");
            return out;
        }

        bool eligible_camera(const CameraSample& c, const DepthStepRequest& req) {
            if (!depthCameraHasAdmissionAnchors(c)) {
                // The native calibrated provider has already materialized this view;
                // its optical-Z map does not require sparse anchors for fusion.
                if (req.max_new_inferences != 0)
                    return false;
            }
            if (depthCameraHasAdmissionImage(c))
                return true;
            for (const auto& im : req.images)
                if (im.keyframe_id == c.id && im.rgb.is_valid())
                    return true;
            return false;
        }
        double view_gap(const Snapshot& state, const DepthStepRequest& request) {
            const double base = depthAdmissionGap(state.duration, request.processed_capture_span);
            if (state.lens_count == 2)
                return base;
            const double span = request.processed_capture_span.value_or(state.duration);
            if (std::isfinite(span) && span > 0.0)
                return std::max(0.25, span / 64.0);
            return base;
        }

        Tensor load_rgb_path(const std::filesystem::path& path, int& width, int& height) {
            if (path.empty())
                throw std::runtime_error("Cannot load keyframe image for depth: no source path");
            auto [pixels, w, h, channels] = core::load_image(path);
            std::unique_ptr<unsigned char, decltype(&core::free_image)> owner(pixels, core::free_image);
            if (!pixels || channels != 3)
                throw std::runtime_error("Cannot load keyframe image for depth");
            width = w;
            height = h;
            auto raw = Tensor::empty({size_t(h), size_t(w), 3}, Device::CPU, DataType::UInt8);
            std::memcpy(raw.ptr<uint8_t>(), pixels, raw.numel());
            return raw;
        }
        Tensor rgb_for(const CameraSample& camera, const DepthStepRequest& req, int& width, int& height) {
            for (const auto& im : req.images) {
                if (im.keyframe_id != camera.id || !im.rgb.is_valid())
                    continue;
                auto rgb = im.rgb;
                if (rgb.ndim() != 3 || rgb.shape()[2] != 3)
                    throw std::runtime_error("Live depth image must be HWC uint8 RGB");
                if (rgb.dtype() != DataType::UInt8)
                    throw std::runtime_error("Live depth image must be uint8");
                width = int(rgb.shape()[1]);
                height = int(rgb.shape()[0]);
                return rgb.contiguous();
            }
            return load_rgb_path(camera.depth_image_path.empty() ? camera.image_path : camera.depth_image_path, width, height);
        }
        const Tensor* requested_rgb(const CameraSample& camera, const DepthStepRequest& req) {
            for (const auto& image : req.images)
                if (image.keyframe_id == camera.id && image.rgb.is_valid())
                    return &image.rgb;
            return nullptr;
        }
        Tensor copy_to_pageable_host(const Tensor& input) {
            const auto source = input.as_device(Device::CPU).contiguous();
            auto result = Tensor::empty_unpinned(source.shape(), source.dtype());
            if (source.bytes())
                std::memcpy(result.data_ptr(), source.data_ptr(), source.bytes());
            return result;
        }
        CameraSample freeze_camera(const CameraSample& camera, bool image) {
            auto frozen = camera;
            if (frozen.depth_anchors.is_valid())
                frozen.depth_anchors = copy_to_pageable_host(frozen.depth_anchors);
            if (frozen.depth_valid_mask.is_valid())
                frozen.depth_valid_mask = copy_to_pageable_host(frozen.depth_valid_mask);
            if (!image)
                frozen.image_rgb = {};
            else if (frozen.image_rgb.is_valid())
                frozen.image_rgb = copy_to_pageable_host(frozen.image_rgb);
            return frozen;
        }

        DepthFusionInput make_fusion_input(const CachedView& v) {
            DepthFusionInput in;
            in.input_revision = v.input_revision;
            if (v.sky_mask && v.sky_mask->size() == size_t(v.width) * size_t(v.height)) {
                const auto sky_mask = v.sky_mask;
                const int width = v.width, height = v.height;
                in.materialize_sky_mask = [sky_mask, width, height] {
                    auto* data = const_cast<uint8_t*>(sky_mask->data());
                    return Tensor::from_external_owner(data, {size_t(height), size_t(width)}, Device::CPU,
                                                       DataType::UInt8, std::shared_ptr<void>(sky_mask, data));
                };
            }
            if (v.input_revision) {
                if (!v.fusion_input_identity || v.fusion_identity_revision != v.input_revision) {
                    v.fusion_input_identity = std::make_shared<const uint64_t>(v.input_revision);
                    v.fusion_identity_revision = v.input_revision;
                }
                in.contribution_identity = v.fusion_input_identity;
            }
            if (v.accepted_payload) {
                const auto payload = v.accepted_payload;
                const int width = v.width, height = v.height;
                if (!v.accepted_normal_shape.rank() ||
                    v.accepted_normal_shape.elements() != size_t(height) * width * 3)
                    throw std::runtime_error("Accepted depth payload has no valid normal shape");
                const auto normal_shape = v.accepted_normal_shape;
                in.materialize_depth = [payload, width, height] {
                    auto depth_vec = payload->acquireDepth();
                    if (!depth_vec || depth_vec->size() != size_t(height) * size_t(width))
                        throw std::runtime_error("accepted depth payload decode failed");
                    float* data = depth_vec->data();
                    return Tensor::from_external_owner(data, {size_t(height), size_t(width)}, Device::CPU,
                                                       DataType::Float32, std::static_pointer_cast<void>(depth_vec));
                };
                in.materialize_depth_normal = [payload, width, height, normal_shape] {
                    auto lease = payload->acquire(CompressedDepthPlanes::Planes::DepthNormal);
                    if (!lease.owner)
                        throw std::runtime_error("accepted depth payload decode failed");
                    auto owner = std::move(lease.owner);
                    const auto owner_void = std::static_pointer_cast<void>(owner);
                    auto depth = Tensor::from_external_owner(owner->depth_data(),
                                                             {size_t(height), size_t(width)}, Device::CPU, DataType::Float32, owner_void);
                    auto normal = Tensor::from_external_owner(owner->normal_data(),
                                                              normal_shape, Device::CPU, DataType::Float32, owner_void);
                    return std::pair<Tensor, Tensor>{std::move(depth), std::move(normal)};
                };
            } else {
                if (!v.fusion_depth_cpu.is_valid() || v.fusion_depth_revision != v.input_revision) {
                    const size_t pixels = (v.width > 0 && v.height > 0) ? size_t(v.height) * size_t(v.width) : 0;
                    if (pixels == 0 || v.accepted_depth.size() != pixels)
                        throw std::runtime_error("Accepted depth view has no materialized depth buffer for fusion");
                    v.fusion_depth_cpu = Tensor::empty_unpinned({size_t(v.height), size_t(v.width)});
                    std::copy(v.accepted_depth.begin(), v.accepted_depth.end(), v.fusion_depth_cpu.ptr<float>());
                    v.fusion_depth_revision = v.input_revision;
                }
                if (v.normal.is_valid() && v.fusion_depth_cpu.is_valid()) {
                    in.depth = v.fusion_depth_cpu;
                    in.normal = v.normal;
                } else if (v.learned_raw_payload) {
                    // Retain decoded normals only for the active fusion upload. The
                    // callback and external owner keep both arrays alive through CUDA.
                    const auto payload = v.learned_raw_payload;
                    const auto depth = v.fusion_depth_cpu;
                    const int width = v.width, height = v.height;
                    in.materialize_depth = [depth] { return depth; };
                    in.materialize_depth_normal = [payload, depth, width, height] {
                        auto lease = payload->acquire(CompressedDepthPlanes::Planes::Normal);
                        if (!lease.owner)
                            throw std::runtime_error("learned raw normal payload decode failed");
                        auto normal = Tensor::from_external_owner(lease.owner->normal_data(),
                                                                  {size_t(height), size_t(width), 3}, Device::CPU, DataType::Float32,
                                                                  std::static_pointer_cast<void>(lease.owner));
                        return std::pair<Tensor, Tensor>{depth, std::move(normal)};
                    };
                } else {
                    in.depth = v.fusion_depth_cpu;
                    in.normal = v.normal;
                }
            }
            in.rgb = v.rgb;
            const auto fusion_rgb_path = !v.camera.depth_fusion_image_path.empty() ? v.camera.depth_fusion_image_path : v.camera.depth_image_path;
            if (!fusion_rgb_path.empty()) {
                const auto path = fusion_rgb_path;
                const int width = v.width, height = v.height;
                in.materialize_rgb = [path, width, height] {
                    int loaded_width = 0, loaded_height = 0;
                    auto rgb = load_rgb_path(path, loaded_width, loaded_height);
                    if (loaded_width != width || loaded_height != height)
                        throw std::runtime_error("Materialized RGB dimensions differ from depth view");
                    return rgb;
                };
            } else if (!in.rgb.is_valid() && v.rgb_compressed && v.rgb_uncompressed_bytes &&
                       v.rgb_compressed_width == v.width && v.rgb_compressed_height == v.height) {
                const auto blob = v.rgb_compressed;
                const int width = v.width, height = v.height;
                const size_t expected = v.rgb_uncompressed_bytes;
                in.materialize_rgb = [blob, width, height, expected] {
                    auto rgb = Tensor::empty_unpinned({size_t(height), size_t(width), 3}, DataType::UInt8);
                    const size_t written = ZSTD_decompress(rgb.data_ptr(), expected, blob->data(), blob->size());
                    if (ZSTD_isError(written) || written != expected)
                        throw std::runtime_error("accepted rgb payload decode failed");
                    return rgb;
                };
            }
            in.confidence = v.learned_refinement_confidence;
            in.width = v.width;
            in.height = v.height;
            in.fx = float(v.fx);
            in.fy = float(v.fy);
            in.cx = float(v.cx);
            in.cy = float(v.cy);
            in.rotation = glm::mat3(v.camera.rotation);
            in.center = glm::vec3(v.camera.center);
            in.keyframe_id = v.id;
            in.timestamp = v.camera.timestamp;
            in.lens_index = v.camera.lens_index;
            in.monocular = !v.camera.depth_rectified;
            return in;
        }

        // Fit a plane-preserving inverse-depth affine correction (1/z' = p/z + q) with an
        // optional strictly gated smooth residual field on unrefined learned depth pixels.
        // Anchors and validation are spatially stratified across the image, and candidates are
        // rejected if they worsen any spatial stratum, increase planar curvature, or introduce
        // discontinuities against untouched MVS-triangulated pixels. Installed lazily so large
        // captures retain bounded host memory instead of dense per-view copies.
        bool correct_learned_depth(DepthFusionInput& input, const CachedView& view) {
            const auto report = applyValidatedLearnedDepthCorrection(
                input, view.camera, view.learned_refinement_seed,
                view.learned_refinement_initial_done);
            if (report.accepted || (!input.monocular && input.confidence.is_valid() && view.learned_refinement_initial_done))
                view.fusion_coverage.valid = false;
            return report.accepted;
        }

        double typical_positive_depth(const CachedView& view) {
            const auto sample = [](std::span<const float> depth) {
                size_t counted = 0;
                double sum = 0;
                const size_t stride = std::max<size_t>(1, depth.size() / 64);
                for (size_t i = 0; i < depth.size(); i += stride) {
                    const float z = depth[i];
                    if (std::isfinite(z) && z > 0) {
                        sum += double(z);
                        ++counted;
                    }
                }
                return counted ? sum / double(counted) : 0.0;
            };
            if (!view.accepted_depth.empty())
                return sample(view.accepted_depth);
            if (view.accepted_payload) {
                if (const auto depth = view.accepted_payload->acquireDepth())
                    return sample(*depth);
            }
            if (view.fusion_coverage.valid && !view.fusion_coverage.camera_points.empty()) {
                size_t counted = 0;
                double sum = 0;
                for (const auto& p : view.fusion_coverage.camera_points) {
                    if (std::isfinite(p.z) && p.z > 0) {
                        sum += double(p.z);
                        ++counted;
                    }
                }
                if (counted)
                    return sum / double(counted);
            }
            return 0;
        }
        double camera_pose_delta_voxels(const CameraSample& fused, const CameraSample& live, double voxel, double typical) {
            if (!(voxel > 0) || !std::isfinite(voxel))
                return 0;
            const double center = glm::length(live.center - fused.center);
            const glm::dmat3 delta = glm::transpose(fused.rotation) * live.rotation;
            const double trace = std::clamp((delta[0][0] + delta[1][1] + delta[2][2] - 1.0) * 0.5, -1.0, 1.0);
            const double angle = std::acos(trace);
            const double depth = std::isfinite(typical) && typical > 0 ? typical : 0;
            return std::max(center, depth * angle) / voxel;
        }
        double fused_pose_delta_voxels(const CachedView& view, double voxel, double span) {
            double typical = typical_positive_depth(view);
            if (!(typical > 0) && std::isfinite(span) && span > 0)
                typical = 0.1 * span;
            return camera_pose_delta_voxels(view.fused_camera, view.camera, voxel, typical);
        }

        // A negative vote requires a masked pixel AND matching optical depth.
        // Conservatively mark the world cells intersecting each masked tile so
        // only possible negative votes need SparseDepthCheck's exact CPU pass.
        struct ContradictionGrid {
            static constexpr int side = 128;
            std::vector<uint8_t> cells = std::vector<uint8_t>(side * side * side);
            glm::vec3 origin;
            float scale;
            std::mutex mutex;
            size_t recorded = 0;
            bool valid = true;

            ContradictionGrid(const glm::dvec3& center, double span)
                : origin(center), scale(float(32.0 / span)) {}

            void record(const SparseCheckView& view, const Tensor& original, const Tensor& masked) {
                std::lock_guard lock(mutex);
                if (!valid || !original.is_valid() || !masked.is_valid() ||
                    original.device() != Device::CPU || !original.is_contiguous() ||
                    original.dtype() != DataType::Float32 || original.numel() != size_t(view.width) * view.height ||
                    masked.device() != Device::CPU || !masked.is_contiguous() || masked.dtype() != DataType::Float32 ||
                    masked.numel() != original.numel() || !(scale > 0) || !std::isfinite(scale)) {
                    valid = false;
                    return;
                }
                const float* z = original.ptr<float>();
                const float* kept = masked.ptr<float>();
                const auto to_world = glm::inverse(glm::transpose(view.rotation));
                constexpr int tile = 8;
                for (int y = 0; y < view.height; y += tile) {
                    for (int x = 0; x < view.width; x += tile) {
                        double near_z = std::numeric_limits<double>::infinity(), far_z = 0;
                        for (int v = y; v < std::min(view.height, y + tile); ++v)
                            for (int u = x; u < std::min(view.width, x + tile); ++u) {
                                const size_t pixel = size_t(v) * view.width + u;
                                const double d = z[pixel];
                                if (kept[pixel] == 0 && d > 0 && std::isfinite(d)) {
                                    near_z = std::min(near_z, d);
                                    far_z = std::max(far_z, d);
                                }
                            }
                        if (far_z == 0)
                            continue;
                        // Include pixel rounding, the checker's +/-0.08 log-depth
                        // window and one guard cell for Float32 query arithmetic.
                        glm::ivec3 lo(side - 1), hi(0);
                        for (double d : {near_z * 0.90, far_z * 1.10})
                            for (double v : {y - 0.5, y + tile - 0.5})
                                for (double u : {x - 0.5, x + tile - 0.5}) {
                                    const glm::dvec3 ray((u - view.cx) / view.fx, (v - view.cy) / view.fy, 1);
                                    const auto world = view.center + to_world * (ray * d);
                                    const auto cell = (world - glm::dvec3(origin)) * double(scale) + double(side / 2);
                                    for (int k = 0; k < 3; ++k) {
                                        if (!std::isfinite(cell[k])) {
                                            valid = false;
                                            return;
                                        }
                                        const int bin = int(std::clamp(cell[k], 0.0, double(side - 1)));
                                        lo[k] = std::min(lo[k], std::max(0, bin - 1));
                                        hi[k] = std::max(hi[k], std::min(side - 1, bin + 1));
                                    }
                                }
                        for (int k = lo.z; k <= hi.z; ++k)
                            for (int j = lo.y; j <= hi.y; ++j)
                                std::fill_n(cells.data() + (k * side + j) * side + lo.x, hi.x - lo.x + 1, uint8_t{1});
                    }
                }
                ++recorded;
            }

            Tensor candidates(const Tensor& xyz, size_t expected) {
                std::lock_guard lock(mutex);
                if (!valid || recorded != expected || xyz.device() != Device::CUDA)
                    return {};
                const auto base = Tensor::from_vector({origin.x, origin.y, origin.z}, {1, 3}, Device::CUDA);
                const auto bins = xyz.sub(base).mul(scale).add(float(side / 2)).clamp(0.f, float(side - 1)).floor();
                const auto strides = Tensor::from_vector({1.f, float(side), float(side * side)}, {1, 3}, Device::CUDA);
                const auto linear = bins.mul(strides).sum(1);
                const auto keys = Tensor::where(linear.isfinite(), linear, Tensor::zeros({1}))
                                      .as_dtype(DataType::Int32);
                const auto table = Tensor::from_blob(cells.data(), {cells.size()}, Device::CPU, DataType::UInt8)
                                       .as_device(Device::CUDA);
                return table.index_select(0, keys).as_dtype(DataType::Bool);
            }
        };

        void fill_fusion_coverage_camera(const DepthFusionInput& input, CachedView::FusionCoverage& grid) {
            auto fields = std::pair{input.depth, input.normal};
            if ((!fields.first.is_valid() || !fields.second.is_valid()) && input.materialize_depth_normal)
                fields = input.materialize_depth_normal();
            auto depth = fields.first;
            auto normal = fields.second;
            if (!depth.is_valid() || input.width <= 0 || input.height <= 0 ||
                depth.numel() != size_t(input.width) * input.height ||
                !normal.is_valid() || normal.numel() != depth.numel() * 3)
                throw std::runtime_error("Fusion overlap selection requires complete accepted optical-Z fields");
            depth = depth.as_device(Device::CPU).contiguous();
            normal = normal.as_device(Device::CPU).contiguous();
            grid.camera_points.clear();
            grid.camera_normals.clear();
            const auto* z = depth.ptr<float>();
            const auto* n = normal.ptr<float>();
            for (int gy = 0; gy < 32; ++gy)
                for (int gx = 0; gx < 32; ++gx) {
                    const int x = std::min(input.width - 1, (2 * gx + 1) * input.width / 64);
                    const int y = std::min(input.height - 1, (2 * gy + 1) * input.height / 64);
                    const float value = z[size_t(y) * input.width + x];
                    const size_t pixel = size_t(y) * input.width + x;
                    glm::vec3 direction(n[3 * pixel], n[3 * pixel + 1], n[3 * pixel + 2]);
                    const float norm2 = glm::dot(direction, direction);
                    if (std::isfinite(value) && value > 0 && std::isfinite(norm2) && norm2 >= 1e-12f) {
                        grid.camera_normals.push_back(direction / std::sqrt(norm2));
                        grid.camera_points.push_back(glm::vec3((x - input.cx) / input.fx * value,
                                                               (y - input.cy) / input.fy * value, value));
                    }
                }
            grid.input_revision = input.input_revision;
            grid.valid = true;
        }

        void ensure_fusion_coverage(const CachedView& view, const DepthFusionInput& input) {
            if (view.fusion_coverage.valid && view.fusion_coverage.input_revision == view.input_revision)
                return;
            fill_fusion_coverage_camera(input, view.fusion_coverage);
            view.fusion_coverage.input_revision = view.input_revision;
        }

        std::vector<std::vector<int>> fusion_support_lists(const std::vector<DepthFusionInput>& fusion, float span,
                                                           const std::vector<const CachedView*>* views = nullptr,
                                                           const std::vector<char>* source_mask = nullptr) {
            if (views && views->size() != fusion.size())
                throw std::logic_error("Fusion overlap inventory does not match cached views");
            if (source_mask && source_mask->size() != fusion.size())
                throw std::logic_error("Fusion source mask does not match cached views");
            struct Coverage {
                std::vector<glm::vec3> world;
                std::vector<glm::vec3> normal;
            };
            std::vector<std::vector<int>> result(fusion.size());
            std::vector<size_t> targets;
            for (size_t i = 0; i < fusion.size(); ++i)
                if (!source_mask || (*source_mask)[i])
                    targets.push_back(i);
            if (targets.empty())
                return result;

            std::vector<Coverage> coverage(targets.size());
            parallel_planes(targets.size(), [&](const size_t row) {
                CachedView::FusionCoverage ephemeral;
                const size_t i = targets[row];
                const CachedView::FusionCoverage* grid = nullptr;
                if (views) {
                    ensure_fusion_coverage(*(*views)[i], fusion[i]);
                    grid = &(*views)[i]->fusion_coverage;
                } else {
                    fill_fusion_coverage_camera(fusion[i], ephemeral);
                    grid = &ephemeral;
                }
                const auto& input = fusion[i];
                auto& world = coverage[row];
                world.world.reserve(grid->camera_points.size());
                world.normal.reserve(grid->camera_normals.size());
                for (size_t k = 0; k < grid->camera_points.size(); ++k) {
                    world.normal.push_back(input.rotation * grid->camera_normals[k]);
                    world.world.push_back(input.rotation * grid->camera_points[k] + input.center);
                }
            });
            const float minimum_baseline = std::isfinite(span) && span > 0 ? span * 0.002f : 1e-6f;
            const float far_baseline_gate = std::isfinite(span) && span > 0 ? span * 0.03f : 1e-4f;
            struct Score {
                uint16_t agreement = 0, overlap = 0; // At most 32 x 32 coverage samples.
            };
            std::vector<std::vector<Score>> scores(targets.size(), std::vector<Score>(fusion.size()));
            // Each worker owns one source and writes a distinct score column.
            // Rank candidates in the original order after all scores are ready.
            parallel_planes(fusion.size(), [&](const size_t j) {
                const auto& source = fusion[j];
                Tensor depth, normal;
                const float* z = nullptr;
                const float* n = nullptr;
                const auto rotation = glm::transpose(source.rotation);
                for (size_t row = 0; row < targets.size(); ++row) {
                    const size_t i = targets[row];
                    const auto& target = fusion[i];
                    const float pair_baseline = glm::length(source.center - target.center);
                    if (j == i || (source.lens_index == target.lens_index && std::abs(source.timestamp - target.timestamp) <= 1e-7) ||
                        pair_baseline <= minimum_baseline)
                        continue;
                    const float max_parallax_cos = pair_baseline >= far_baseline_gate ? 0.9999756f : 0.9993908f; // cos(0.4 deg) vs cos(2.0 deg)
                    auto& score = scores[row][j];
                    for (size_t k = 0; k < coverage[row].world.size(); ++k) {
                        const glm::vec3 from_target = coverage[row].world[k] - target.center;
                        const glm::vec3 from_source = coverage[row].world[k] - source.center;
                        const float denom = glm::dot(from_target, from_target) * glm::dot(from_source, from_source);
                        if (!(denom > 1e-12f) || !std::isfinite(denom))
                            continue;
                        const float parallax_cos = glm::dot(from_target, from_source) / std::sqrt(denom);
                        if (!std::isfinite(parallax_cos) || parallax_cos > max_parallax_cos)
                            continue;
                        const auto pc = rotation * from_source;
                        if (!(pc.z > 0))
                            continue;
                        const float u = source.fx * pc.x / pc.z + source.cx, v = source.fy * pc.y / pc.z + source.cy;
                        if (!std::isfinite(u) || !std::isfinite(v))
                            continue;
                        const int x = int(std::nearbyint(u)), y = int(std::nearbyint(v));
                        if (x < 2 || y < 2 || x >= source.width - 2 || y >= source.height - 2)
                            continue;
                        const size_t pixel = size_t(y) * source.width + x;
                        // Cold sources outside every target frustum need no decompression.
                        if (!z) {
                            auto fields = std::pair{source.depth, source.normal};
                            if ((!fields.first.is_valid() || !fields.second.is_valid()) && source.materialize_depth_normal)
                                fields = source.materialize_depth_normal();
                            if (!fields.first.is_valid() || !fields.second.is_valid())
                                throw std::runtime_error("Missing fusion support planes");
                            depth = fields.first.as_device(Device::CPU).contiguous();
                            normal = fields.second.as_device(Device::CPU).contiguous();
                            if (depth.numel() != size_t(source.width) * source.height || normal.numel() != depth.numel() * 3)
                                throw std::runtime_error("Incomplete fusion support planes");
                            z = depth.ptr<float>();
                            n = normal.ptr<float>();
                        }
                        const float d = z[pixel];
                        if (!(d > 0) || !std::isfinite(d))
                            continue;
                        ++score.overlap;
                        if (pc.z > d * 1.06f || d > pc.z * 1.06f)
                            continue;
                        const glm::vec3 direction(n[3 * pixel], n[3 * pixel + 1], n[3 * pixel + 2]);
                        const float norm2 = glm::dot(direction, direction);
                        if (!std::isfinite(norm2) || norm2 < 1e-12f)
                            continue;
                        if (std::abs(glm::dot(coverage[row].normal[k], source.rotation * (direction / std::sqrt(norm2)))) > .8f)
                            ++score.agreement;
                    }
                }
            });
            for (size_t row = 0; row < targets.size(); ++row) {
                const size_t i = targets[row];
                struct Candidate {
                    int index = 0;
                    size_t agreement = 0, overlap = 0;
                    double dt = 0;
                    float baseline = 0;
                    unsigned lens = 0;
                };
                std::map<std::pair<double, unsigned>, Candidate> images;
                const auto& target = fusion[i];
                for (size_t j = 0; j < fusion.size(); ++j) {
                    const auto& source = fusion[j];
                    const float pair_baseline = glm::length(source.center - target.center);
                    if (j == i || (source.lens_index == target.lens_index && std::abs(source.timestamp - target.timestamp) <= 1e-7) ||
                        pair_baseline <= minimum_baseline)
                        continue;
                    const auto score = scores[row][j];
                    if (!score.overlap)
                        continue;
                    const Candidate candidate{int(j), score.agreement, score.overlap, std::abs(source.timestamp - target.timestamp), pair_baseline, source.lens_index};
                    const auto [found, inserted] = images.try_emplace(std::pair{source.timestamp, source.lens_index}, candidate);
                    if (!inserted && (std::pair{candidate.agreement, candidate.overlap} > std::pair{found->second.agreement, found->second.overlap} ||
                                      (std::pair{candidate.agreement, candidate.overlap} == std::pair{found->second.agreement, found->second.overlap} && source.keyframe_id < fusion[found->second.index].keyframe_id)))
                        found->second = candidate;
                }
                std::map<unsigned, size_t> selected_by_lens;
                std::vector<float> local_baselines;
                size_t best_agreement = 0;
                while (!images.empty() && result[i].size() < 8) {
                    const unsigned preferred_lens = unsigned((target.keyframe_id / 12 + result[i].size()) % 2);
                    const auto better = [&](const Candidate& a, const Candidate& b) {
                        if (a.agreement != b.agreement)
                            return a.agreement > b.agreement;
                        if (a.overlap != b.overlap)
                            return a.overlap > b.overlap;
                        if (a.lens != b.lens && selected_by_lens[a.lens] != selected_by_lens[b.lens])
                            return selected_by_lens[a.lens] < selected_by_lens[b.lens];
                        if (a.dt != b.dt)
                            return a.dt < b.dt;
                        if (a.lens != b.lens)
                            return a.lens == preferred_lens;
                        return fusion[a.index].keyframe_id < fusion[b.index].keyframe_id;
                    };
                    auto best = images.end();
                    // Slots 3..6 reserve up to 4 diverse wide-baseline or cross-pass revisit neighbors
                    // so fusion both kills drifted multi-layer wall copies and catches fake foreground
                    // discs from oblique viewpoints while still keeping 3 tight local views.
                    if (result[i].size() >= 3 && result[i].size() < 7 && !local_baselines.empty()) {
                        auto b_copy = local_baselines;
                        const size_t mid = b_copy.size() / 2;
                        std::nth_element(b_copy.begin(), b_copy.begin() + mid, b_copy.end());
                        const float wide_threshold = std::max(b_copy[mid] * 1.5f, far_baseline_gate);
                        const size_t min_diverse_agree = std::max<size_t>(4, best_agreement / 10);
                        for (auto it = images.begin(); it != images.end(); ++it) {
                            const auto& c = it->second;
                            const bool is_diverse = (c.dt >= kDepthRevisitGapSeconds || c.baseline >= wide_threshold);
                            if (!is_diverse || c.agreement < min_diverse_agree)
                                continue;
                            // Spread wide-baseline picks spatially so they don't all cluster at one pose.
                            float min_sep = std::numeric_limits<float>::infinity();
                            for (int prev_idx : result[i]) {
                                const float sep = glm::length(fusion[c.index].center - fusion[size_t(prev_idx)].center);
                                if (sep < min_sep)
                                    min_sep = sep;
                            }
                            if (min_sep < 0.25f * wide_threshold)
                                continue;
                            if (best == images.end() ||
                                c.agreement > best->second.agreement ||
                                (c.agreement == best->second.agreement && c.baseline > best->second.baseline) ||
                                (c.agreement == best->second.agreement && c.baseline == best->second.baseline &&
                                 fusion[c.index].keyframe_id < fusion[best->second.index].keyframe_id)) {
                                best = it;
                            }
                        }
                    }
                    if (best == images.end()) {
                        best = images.begin();
                        for (auto it = std::next(images.begin()); it != images.end(); ++it)
                            if (better(it->second, best->second))
                                best = it;
                    }
                    if (result[i].empty())
                        best_agreement = best->second.agreement;
                    if (result[i].size() < 4)
                        local_baselines.push_back(best->second.baseline);
                    result[i].push_back(best->second.index);
                    ++selected_by_lens[best->second.lens];
                    images.erase(best);
                }
            }
            return result;
        }

        void assign_fusion_neighbors(std::vector<DepthFusionInput>& fusion, const std::vector<const CachedView*>& views, float span,
                                     const std::vector<char>* source_mask = nullptr) {
            if (views.size() != fusion.size())
                throw std::logic_error("Fusion overlap inventory does not match cached views");
            const auto lists = fusion_support_lists(fusion, span, &views, source_mask);
            for (size_t i = 0; i < fusion.size(); ++i) {
                fusion[i].neighbor_count = int(lists[i].size());
                std::copy(lists[i].begin(), lists[i].end(), fusion[i].neighbor_indices);
            }
        }
        std::vector<std::vector<int>> neighbor_lists(const std::vector<CachedView*>& views, float span,
                                                     const std::vector<char>* source_mask = nullptr) {
            std::vector<DepthFusionInput> inputs;
            inputs.reserve(views.size());
            for (const auto* view : views)
                inputs.push_back(make_fusion_input(*view));
            std::vector<const CachedView*> ptrs(views.begin(), views.end());
            return fusion_support_lists(inputs, span, &ptrs, source_mask);
        }

    } // namespace

    DepthAnchorSplit depthAnchorSplit(const CameraSample& camera) {
        DepthAnchorSplit split;
        const bool have_projected = camera.projected_depth_anchors && !camera.projected_depth_anchors->empty();
        if (!camera.depth_anchors.is_valid() && !have_projected)
            return split;
        const int width = camera.image_width;
        const int height = camera.image_height;
        const double fx = camera.fx, fy = camera.fy, cx = camera.cx, cy = camera.cy;
        if (camera.depth_rectified && (width <= 4 || height <= 4 || !(fx > 0) || !(fy > 0)))
            return split;

        const auto* anchors = camera.depth_anchors.is_valid() ? camera.depth_anchors.ptr<float>() : nullptr;
        const auto& measured = camera.depthObservations();
        const auto independent = independent_depth_anchor_indices(camera);
        constexpr size_t anchor_limit = 512;
        std::unordered_set<uint32_t> landmarks;
        std::unordered_set<uint64_t> physical_ids;
        landmarks.reserve(independent.size() + (have_projected ? camera.projected_depth_anchors->size() : 0));
        physical_ids.reserve(independent.size() + (have_projected ? camera.projected_depth_anchors->size() : 0));

        for (const size_t i : independent) {
            const glm::dvec3 pc(anchors[3 * i], anchors[3 * i + 1], anchors[3 * i + 2]);
            if (camera.depth_rectified &&
                (i >= measured.observed_bearings.size() || i >= measured.landmark_ids.size() ||
                 i >= measured.physical_observation_ids.size()))
                continue;
            if (camera.depth_rectified) {
                const auto landmark = measured.landmark_ids[i];
                const auto physical = measured.physical_observation_ids[i];
                if (landmarks.contains(landmark) || physical_ids.contains(physical))
                    continue;
                landmarks.insert(landmark);
                physical_ids.insert(physical);
            }
            const auto& sample_ray = camera.depth_rectified ? measured.observed_bearings[i] : pc;
            int x = 0, y = 0;
            if (!(pc.z > 0) || !std::isfinite(pc.z) ||
                (camera.depth_rectified && !project(width, height, fx, fy, cx, cy, sample_ray, x, y)))
                continue;
            if (split.fit + split.holdout >= anchor_limit)
                continue;
            const bool holdout =
                (i < measured.physical_observation_ids.size() && measured.physical_observation_ids[i])
                    ? (mix64(measured.physical_observation_ids[i]) % 5 == 0)
                    : (mix64(uint64_t(i) + 1) % 5 == 0);
            if (holdout)
                ++split.holdout;
            else
                ++split.fit;
        }
        landmarks.insert(measured.landmark_ids.begin(), measured.landmark_ids.end());
        physical_ids.insert(measured.physical_observation_ids.begin(), measured.physical_observation_ids.end());

        if (have_projected && camera.depth_rectified) {
            const glm::dmat3 Rt = glm::transpose(camera.rotation);
            const bool has_mask = camera.depth_valid_mask.is_valid() && camera.depth_valid_mask.ndim() == 2 &&
                                  camera.depth_valid_mask.shape()[0] == size_t(height) &&
                                  camera.depth_valid_mask.shape()[1] == size_t(width);
            const uint8_t* mask_ptr = has_mask ? camera.depth_valid_mask.ptr<uint8_t>() : nullptr;
            for (const auto& anchor : *camera.projected_depth_anchors) {
                if (!anchor.source_physical_observation_id)
                    continue;
                if (landmarks.contains(anchor.landmark_id) ||
                    physical_ids.contains(anchor.source_physical_observation_id))
                    continue;
                landmarks.insert(anchor.landmark_id);
                physical_ids.insert(anchor.source_physical_observation_id);
                const auto pc = Rt * (anchor.world - camera.center);
                const double u = fx * pc.x / pc.z + cx;
                const double v = fy * pc.y / pc.z + cy;
                int x = 0, y = 0;
                if (!(pc.z > 0) || !std::isfinite(pc.z) || !std::isfinite(u) || !std::isfinite(v) ||
                    u < 2 || v < 2 || u >= width - 2 || v >= height - 2 ||
                    !project(width, height, fx, fy, cx, cy, pc, x, y))
                    continue;
                if (mask_ptr && !mask_ptr[size_t(y) * width + x])
                    continue;
                if (split.fit + split.holdout >= anchor_limit)
                    continue;
                if (mix64(anchor.source_physical_observation_id) % 5 == 0)
                    ++split.holdout;
                else
                    ++split.fit;
            }
        }
        return split;
    }

    bool depth_surface_dependencies_match_snapshot(
        const Snapshot& latest, const DepthSurfaceDependencyCertificate& certificate) {
        // A certificate is deliberately stronger than an epoch tag. Incomplete
        // or empty dependency sets cannot authorize publishing a stale surface.
        if (!certificate.complete || certificate.producing_map_version == 0 || certificate.dependencies.empty() ||
            certificate.validity.expired())
            return false;
        std::unordered_set<uint32_t> dependency_ids;
        dependency_ids.reserve(certificate.dependencies.size());
        for (const auto& dependency : certificate.dependencies) {
            if (dependency.id == UINT32_MAX || dependency.input_revision == 0 ||
                !dependency_ids.insert(dependency.id).second)
                return false;
            const bool calibrated = dependency.camera.depth_rectified &&
                                    dependency.camera.image_width > 0 && dependency.camera.image_height > 0 &&
                                    std::isfinite(dependency.camera.fx) && std::isfinite(dependency.camera.fy) &&
                                    dependency.camera.fx > 0 && dependency.camera.fy > 0;
            if ((!dependency.camera.depth_anchors.is_valid() && !calibrated) ||
                (dependency.camera.depth_anchors.is_valid() && dependency.camera.depth_anchors.device() != Device::CPU))
                return false;
            if (!dependency.image_rgb_hash)
                return false;
        }
        const auto find_unique = [&](uint32_t id) -> const CameraSample* {
            const CameraSample* found = nullptr;
            for (const auto& camera : depthCameraSamples(latest))
                if (camera.id == id) {
                    if (found)
                        return nullptr; // Ambiguous source identity: fail closed.
                    found = &camera;
                }
            return found;
        };
        for (const auto& dependency : certificate.dependencies) {
            const auto* current = find_unique(dependency.id);
            if (!current)
                return false;
            auto dependency_camera = dependency.camera;
            dependency_camera.image_rgb = {};
            dependency_camera.physical_rgb = {};
            auto current_camera = *current;
            current_camera.image_rgb = {};
            current_camera.physical_rgb = {};
            if (!source_camera_equal_cpu_exact(dependency_camera, current_camera) ||
                dependency.image_rgb_hash != tensor_content_hash(current->image_rgb) ||
                dependency.physical_rgb_hash != tensor_content_hash(current->physical_rgb) ||
                (!dependency.support_only &&
                 !calibration_equal_exact(dependency.calibration, calibration_signature(latest, *current))))
                return false;
            for (const auto neighbor : dependency.neighbor_ids) {
                if (neighbor == UINT32_MAX || !dependency_ids.contains(neighbor) || !find_unique(neighbor))
                    return false;
            }
        }
        return true;
    }

    bool depthSurfaceDependenciesMatch(const Snapshot& candidate, const Snapshot& latest,
                                       const DepthSurfaceDependencyCertificate& certificate) {
        if (candidate.depth_map_version != certificate.producing_map_version ||
            candidate.depth_points.ndim() != 2 || candidate.depth_colors.ndim() != 2 || candidate.depth_normals.ndim() != 2 ||
            candidate.depth_points.dtype() != certificate.output_points_dtype ||
            candidate.depth_colors.dtype() != certificate.output_colors_dtype ||
            candidate.depth_normals.dtype() != certificate.output_normals_dtype)
            return false;
        if (!depth_surface_dependencies_match_snapshot(latest, certificate))
            return false;
        const auto same_tensor_identity = [](const Tensor& a, const Tensor& b) {
            return a.is_valid() && b.is_valid() && a.numel() > 0 && b.numel() > 0 &&
                   a.device() == b.device() && a.dtype() == b.dtype() && a.shape() == b.shape() &&
                   a.data_ptr() == b.data_ptr();
        };
        if (!same_tensor_identity(candidate.depth_points, certificate.output_points) ||
            !same_tensor_identity(candidate.depth_colors, certificate.output_colors) ||
            !same_tensor_identity(candidate.depth_normals, certificate.output_normals) ||
            certificate.output_points_shape != std::array<size_t, 2>{candidate.depth_points.shape()[0], candidate.depth_points.shape()[1]} ||
            certificate.output_colors_shape != std::array<size_t, 2>{candidate.depth_colors.shape()[0], candidate.depth_colors.shape()[1]} ||
            certificate.output_normals_shape != std::array<size_t, 2>{candidate.depth_normals.shape()[0], candidate.depth_normals.shape()[1]} ||
            candidate.depth_point_count != certificate.output_points.shape()[0])
            return false;
        // Also prove that the certificate belongs to the worker result supplied
        // by the caller. This catches accidental publication of a certificate
        // from a different queued result before latest-source revalidation.
        std::unordered_set<uint32_t> candidate_ids;
        candidate_ids.reserve(depthCameraSamples(candidate).size());
        for (const auto& camera : depthCameraSamples(candidate))
            if (camera.id != UINT32_MAX && !candidate_ids.insert(camera.id).second)
                return false;
        for (const auto& dependency : certificate.dependencies) {
            const CameraSample* found = nullptr;
            for (const auto& camera : depthCameraSamples(candidate))
                if (camera.id == dependency.id) {
                    if (found)
                        return false;
                    found = &camera;
                }
            if (!found || !source_camera_equal_cpu_exact(dependency.camera, *found) ||
                (!dependency.support_only &&
                 !calibration_equal_exact(dependency.calibration, calibration_signature(candidate, *found))))
                return false;
            for (const auto neighbor : dependency.neighbor_ids)
                if (neighbor == UINT32_MAX || !candidate_ids.contains(neighbor))
                    return false;
        }
        return true;
    }

    struct DepthProcessor::Impl {
        SurfaceConsolidationMode surface_consolidation = SurfaceConsolidationMode::On;
        std::filesystem::path weights;
        std::string depth_calibration = "scale";
        std::string depth_view_gate = "permissive";
        SlamGpuService::DepthModelLease depth_lease;
        bool model_ready = false;
        std::unordered_map<uint32_t, CachedView> cache;
        std::unordered_map<uint32_t, std::pair<int, int>> camera_dims_cache;
        std::unordered_map<uint32_t, RefinementCameraContent> refinement_content_hashes;
        struct DecodedRgbLruEntry {
            std::filesystem::path path;
            Tensor rgb;
            int width = 0;
            int height = 0;
            uint64_t last_use = 0;
        };
        static constexpr size_t kMaxDecodedRgbLruEntries = 32;
        std::unordered_map<uint32_t, DecodedRgbLruEntry> decoded_rgb_lru;
        uint64_t decoded_rgb_lru_clock = 0;
        uint64_t decoded_rgb_misses = 0;
        Tensor load_cached_rgb_path(uint32_t id, const std::filesystem::path& path, int& width, int& height) {
            if (auto it = decoded_rgb_lru.find(id);
                it != decoded_rgb_lru.end() && it->second.path == path && it->second.rgb.is_valid()) {
                it->second.last_use = ++decoded_rgb_lru_clock;
                width = it->second.width;
                height = it->second.height;
                return it->second.rgb;
            }
            ++decoded_rgb_misses;
            Tensor rgb = load_rgb_path(path, width, height);
            if (!rgb.is_valid())
                return rgb;
            if (decoded_rgb_lru.size() >= kMaxDecodedRgbLruEntries && !decoded_rgb_lru.contains(id)) {
                auto victim = std::min_element(decoded_rgb_lru.begin(), decoded_rgb_lru.end(),
                                               [](const auto& a, const auto& b) { return a.second.last_use < b.second.last_use; });
                if (victim != decoded_rgb_lru.end())
                    decoded_rgb_lru.erase(victim);
            }
            decoded_rgb_lru[id] = {path, rgb, width, height, ++decoded_rgb_lru_clock};
            return rgb;
        }
        // Keep the graph neighborhood and accepted maps within a fixed decoded
        // budget across steps. Cold predictions remain compressed and available.
        std::vector<CompressedDepthPlanes::Lease> hot_learned_planes;
        DepthFusionConsistency fusion_consistency;
        DepthFusionAccumulator volume;
        std::string fatal_error;
        Tensor surface_points, surface_colors, surface_normals;
        float surface_voxel = 0;
        uint64_t surface_map_version = 0;
        uint64_t surface_warp_epoch = 0;
        bool surface_consolidated = false;
        std::vector<DepthSurfaceView> surface_views;
        bool have_surface = false;
        DepthAcceptanceMetrics applied;
        std::string applied_reason = "no_graph_applied";
        DepthStepDiagnostics last;
        double total_seconds = 0;
        size_t views_since_rebuild = 0;
        std::chrono::steady_clock::time_point last_full_rebuild{};
        std::vector<FusionDependency> surface_dependencies;
        bool surface_dependency_complete = false;
        std::shared_ptr<const DepthSurfaceDependencyCertificate> surface_dependency_certificate;
        std::shared_ptr<const DepthSurfaceDependencyValidity> surface_dependency_validity;
        size_t dependency_version_matches = 0, dependency_version_failures = 0;
        // Cached inference and effective depth buffers are private to this worker.
        // Every production write below advances this processor-wide generation,
        // including reinference after eviction. Frozen source images, calibration,
        // poses and complete anchor arrays are checked independently and exactly.
        uint64_t next_input_revision = 0;

        void invalidate_surface_certificate() {
            // Expire the witness before dropping our payload pointer. Previously
            // returned immutable certificates then fail closed as well.
            surface_dependency_validity.reset();
            surface_dependency_certificate.reset();
        }

        void record_fusion_failure(const std::exception& error, Snapshot& state, DepthStepDiagnostics& diag) {
            diag.fusion_failure = error.what();
            if (depthFusionInvariantFailure(error)) {
                fatal_error = error.what();
                state.depth_error = fatal_error;
                diag.fusion_fatal = true;
                last = diag;
                throw DepthFatalError(fatal_error);
            }
        }

        void revise_input(CachedView& view) {
            view.input_revision = ++next_input_revision;
            view.fused = false;
            view.accepted_payload.reset();
            // A scale/inference/affine write can invalidate a published surface
            // even when the public camera pose is unchanged. Do not let a later
            // source-only check authorize that private stale result.
            if (have_surface && surface_dependency_complete && depends_on_surface(view.id))
                invalidate_surface_certificate();
        }

        bool source_image_matches(const CachedView& view, const CameraSample& camera, const DepthStepRequest& request) const {
            const auto* rgb = requested_rgb(camera, request);
            if (!rgb && camera.image_rgb.is_valid())
                rgb = &camera.image_rgb;
            if (rgb) {
                // Live requests share the immutable snapshot image. Reuse its
                // retained hash only for the exact same storage and layout.
                const auto cached = refinement_content_hashes.find(camera.id);
                if (cached != refinement_content_hashes.end() && refinement_content_hash_hit(*rgb, cached->second.image))
                    return cached->second.image.hash == view.source_rgb_hash;
                return tensor_content_hash(*rgb) == view.source_rgb_hash;
            }
            // File-backed inputs are immutable run inputs. The live worker supplies
            // image_rgb, so it takes the exact-content path above.
            return view.camera.image_path == camera.image_path && view.camera.depth_image_path == camera.depth_image_path &&
                   view.camera.image_width == camera.image_width && view.camera.image_height == camera.image_height;
        }
        bool cache_input_matches(const CachedView& view, const CameraSample& camera, const Snapshot& state,
                                 const DepthStepRequest& request) const {
            return !view.needs_inference && camera_source_fields_equal(view.camera, camera) && source_image_matches(view, camera, request) &&
                   calibration_signature(state, camera) == view.calibration;
        }
        bool dependency_matches() const {
            if (!surface_dependency_complete || surface_dependencies.empty())
                return false;
            for (const auto& dependency : surface_dependencies) {
                if (dependency.support_only)
                    continue;
                const auto it = cache.find(dependency.id);
                if (it == cache.end())
                    return false;
                const auto& view = it->second;
                if (!view.affine_valid || !dependency_camera_matches(dependency, view) ||
                    !calibration_equal_exact(dependency.calibration, view.calibration) ||
                    dependency.input_revision != view.input_revision)
                    return false;
                for (const auto neighbor : dependency.neighbor_ids)
                    if (!cache.contains(neighbor))
                        return false;
            }
            return true;
        }
        bool dependency_camera_matches(const FusionDependency& dependency, const CachedView& view) const {
            return pose_equal_exact(dependency.camera, view.camera) &&
                   anchors_equal_exact(dependency.camera, view.camera) &&
                   dependency.camera.image_path == view.camera.image_path &&
                   dependency.camera.depth_image_path == view.camera.depth_image_path &&
                   dependency.camera.image_width == view.camera.image_width &&
                   dependency.camera.image_height == view.camera.image_height &&
                   dependency.image_rgb_hash == view.source_rgb_hash &&
                   dependency.physical_rgb_hash == tensor_content_hash(view.camera.physical_rgb);
        }
        bool depends_on_surface(uint32_t id) const {
            if (!surface_dependency_complete)
                return true;
            return std::any_of(surface_dependencies.begin(), surface_dependencies.end(),
                               [&](const auto& dependency) { return dependency.id == id; });
        }
        std::vector<FusionDependency> make_dependencies(const std::vector<const CachedView*>& views,
                                                        const std::vector<DepthFusionInput>& fusion) const {
            if (views.size() != fusion.size())
                throw std::logic_error("Fusion dependency input count mismatch");
            std::vector<FusionDependency> out;
            std::unordered_set<uint32_t> dependency_ids;
            out.reserve(views.size());
            for (size_t i = 0; i < views.size(); ++i) {
                FusionDependency dependency;
                dependency.id = views[i]->id;
                dependency_ids.insert(dependency.id);
                // The source RGB is the exact image consumed by inference/fusion;
                // it may come from request.images even when CameraSample does not
                // retain a thumbnail. Keep it in the frozen camera certificate.
                dependency.camera = freeze_camera(views[i]->camera, false);
                dependency.image_rgb_hash = views[i]->source_rgb_hash;
                dependency.physical_rgb_hash = tensor_content_hash(views[i]->camera.physical_rgb);
                dependency.camera.image_rgb = {};
                dependency.camera.physical_rgb = {};
                dependency.calibration = public_calibration(views[i]->calibration);
                dependency.input_revision = views[i]->input_revision;
                // Preserve the neighbor indices actually passed to CUDA, including
                // the remapped incremental subset, instead of recomputing a graph.
                for (int n = 0; n < fusion[i].neighbor_count; ++n) {
                    const auto index = fusion[i].neighbor_indices[n];
                    if (index >= 0 && size_t(index) < views.size())
                        dependency.neighbor_ids.push_back(views[size_t(index)]->id);
                }
                out.push_back(std::move(dependency));
            }
            // Image-refined learned maps also depend on the images and poses used
            // for their geometry. Keep these witnesses in the immutable surface
            // certificate even though they are not independently fused views.
            for (const auto* view : views) {
                for (const auto& source : view->learned_refinement_dependencies) {
                    if (source.id == UINT32_MAX || dependency_ids.contains(source.id))
                        continue;
                    FusionDependency dependency;
                    dependency.id = source.id;
                    dependency.camera = freeze_camera(source, false);
                    dependency.image_rgb_hash = tensor_content_hash(source.image_rgb);
                    dependency.physical_rgb_hash = tensor_content_hash(source.physical_rgb);
                    dependency.camera.image_rgb = {};
                    dependency.camera.physical_rgb = {};
                    dependency.input_revision = 1;
                    dependency.support_only = true;
                    dependency_ids.insert(dependency.id);
                    out.push_back(std::move(dependency));
                }
            }
            return out;
        }

        bool ensure_model(const std::stop_token stop,
                          const std::function<void(std::string)>& report_status) {
            if (model_ready)
                return true;
            if (!depth_lease_held) {
                depth_lease = SlamGpuService::instance().acquireDepthLease();
                depth_lease_held = true;
            }
            const bool ok = SlamGpuService::instance().ensureDepthModel(weights, stop, report_status);
            model_ready = ok;
            return ok;
        }
        void release_model() {
            model_ready = false;
            depth_lease = {};
            depth_lease_held = false;
            SlamGpuService::instance().releaseIdleResources();
        }
        bool depth_lease_held = false;
        void retain_surface(Snapshot& state, DepthStepDiagnostics& diag, bool stale, const std::function<void()>& publish, std::string message) {
            const bool warp_mismatch = have_surface && surface_warp_epoch != state.map_warp_epoch;
            diag.previous_surface_retained = have_surface;
            diag.surface_views = surface_views;
            diag.surface_stale_for_map_version = stale || warp_mismatch || diag.surface_stale_for_map_version;
            diag.surface_map_version_compatible = have_surface && !warp_mismatch && !diag.surface_stale_for_map_version &&
                                                  (surface_map_version == diag.map_version || diag.surface_dependency_version_match);
            diag.surface_compatible_map_version = diag.surface_map_version_compatible ? diag.map_version : 0;
            // A stale/stop path must never export the old certificate.  A
            // compatible older surface reaches this branch with stale=false only
            // after the private dependency proof above has succeeded.
            diag.surface_dependency_certificate = !diag.surface_stale_for_map_version ? surface_dependency_certificate : nullptr;
            if (!have_surface) {
                state.depth_message = std::move(message);
                if (publish)
                    publish();
                return;
            }
            state.depth_points = surface_points;
            state.depth_colors = surface_colors;
            state.depth_normals = surface_normals;
            state.depth_point_count = surface_points.shape()[0];
            state.depth_map_version = surface_map_version;
            state.depth_warp_epoch = surface_warp_epoch;
            state.depth_surface_map_version_compatible = diag.surface_map_version_compatible;
            state.depth_surface_compatible_map_version = diag.surface_compatible_map_version;
            state.depth_surface_stale = diag.surface_stale_for_map_version;
            state.depth_message = std::move(message);
            if (publish)
                publish();
        }
        void store_surface(Snapshot& state, DepthStepDiagnostics& diag, DepthFusionResult& result, uint64_t map_version,
                           uint64_t warp_epoch,
                           bool rebuilt, bool incremental, std::vector<FusionDependency> dependencies,
                           const std::function<void()>& publish, const std::string& message) {
            if (!result.points.is_valid() || result.points.numel() == 0)
                return;
            surface_points = std::move(result.points);
            surface_colors = std::move(result.colors);
            surface_normals = std::move(result.normals);
            surface_consolidated = result.surface_consolidation.enabled;
            surface_voxel = result.voxel_size;
            surface_map_version = map_version;
            surface_warp_epoch = warp_epoch;
            surface_dependencies = std::move(dependencies);
            surface_dependency_complete = !surface_dependencies.empty() && std::all_of(
                                                                               surface_dependencies.begin(), surface_dependencies.end(), [](const auto& dependency) {
                                                                                   return dependency.id != UINT32_MAX && dependency.input_revision != 0 &&
                                                                                          ((!dependency.camera.depth_anchors.is_valid() && dependency.camera.depth_rectified) ||
                                                                                           (dependency.camera.depth_anchors.is_valid() && dependency.camera.depth_anchors.device() == Device::CPU)) &&
                                                                                          dependency.image_rgb_hash != 0;
                                                                               });
            if (surface_dependency_complete) {
                std::unordered_set<uint32_t> dependency_ids;
                for (const auto& dependency : surface_dependencies)
                    if (!dependency_ids.insert(dependency.id).second)
                        surface_dependency_complete = false;
                if (surface_dependency_complete)
                    for (const auto& dependency : surface_dependencies)
                        for (const auto neighbor : dependency.neighbor_ids)
                            if (neighbor == UINT32_MAX || !dependency_ids.contains(neighbor))
                                surface_dependency_complete = false;
            }
            if (surface_dependency_complete) {
                auto certificate = std::make_shared<DepthSurfaceDependencyCertificate>();
                certificate->producing_map_version = surface_map_version;
                certificate->dependencies = surface_dependencies;
                certificate->output_points = surface_points;
                certificate->output_colors = surface_colors;
                certificate->output_normals = surface_normals;
                if (surface_points.ndim() == 2 && surface_colors.ndim() == 2 && surface_normals.ndim() == 2 &&
                    surface_points.shape()[0] == surface_colors.shape()[0] &&
                    surface_points.shape()[0] == surface_normals.shape()[0]) {
                    certificate->output_points_shape = {surface_points.shape()[0], surface_points.shape()[1]};
                    certificate->output_colors_shape = {surface_colors.shape()[0], surface_colors.shape()[1]};
                    certificate->output_normals_shape = {surface_normals.shape()[0], surface_normals.shape()[1]};
                    certificate->output_points_dtype = surface_points.dtype();
                    certificate->output_colors_dtype = surface_colors.dtype();
                    certificate->output_normals_dtype = surface_normals.dtype();
                } else {
                    surface_dependency_complete = false;
                    invalidate_surface_certificate();
                    diag.surface_dependency_certificate = nullptr;
                }
                if (surface_dependency_complete) {
                    certificate->complete = true;
                    surface_dependency_validity = std::make_shared<DepthSurfaceDependencyValidity>();
                    certificate->validity = surface_dependency_validity;
                    surface_dependency_certificate = std::move(certificate);
                }
            } else {
                invalidate_surface_certificate();
            }
            diag.surface_dependency_certificate = surface_dependency_certificate;
            std::vector<DepthSurfaceView> contributed;
            for (const auto& [id, count] : result.supported_pixels_by_keyframe) {
                double timestamp = 0;
                if (const auto it = cache.find(id); it != cache.end())
                    timestamp = it->second.timestamp;
                else if (const auto previous = std::find_if(surface_views.begin(), surface_views.end(),
                                                            [&](const auto& v) { return v.keyframe_id == id; });
                         previous != surface_views.end())
                    timestamp = previous->source_timestamp;
                contributed.push_back({id, timestamp, count});
            }
            surface_views = std::move(contributed);
            diag.surface_views = surface_views;
            have_surface = true;
            state.depth_points = surface_points;
            state.depth_colors = surface_colors;
            state.depth_normals = surface_normals;
            state.depth_point_count = surface_points.shape()[0];
            state.depth_map_version = surface_map_version;
            state.depth_warp_epoch = surface_warp_epoch;
            state.depth_surface_map_version_compatible = true;
            state.depth_surface_compatible_map_version = map_version;
            state.depth_surface_stale = false;
            state.depth_message = message;
            diag.previous_surface_retained = false;
            diag.surface_map_version_compatible = true;
            diag.surface_compatible_map_version = map_version;
            diag.surface_stale_for_map_version = false;
            diag.fusion_rebuilt = rebuilt;
            diag.fusion_incremental = incremental;
            state.fusion_rebuilt = rebuilt;
            state.fusion_rebuild_seconds = diag.fusion_rebuild_seconds;
            diag.fusion_voxel_size = surface_voxel;
            diag.fusion_views = result.fused_views;
            diag.fusion_reused_source_views = result.reused_source_views;
            diag.fusion_recomputed_source_views = result.recomputed_source_views;
            diag.fusion_cached_source_views = result.cached_source_views;
            diag.fusion_cached_contribution_bytes = result.cached_contribution_bytes;
            diag.fusion_allocation_attempts = result.allocation_attempts;
            diag.fusion_output_count = result.output_count;
            diag.fusion_output_target = result.output_target;
            diag.fusion_pixels_with_zero_support = result.pixels_with_zero_support;
            diag.fusion_pixels_with_one_support = result.pixels_with_one_support;
            diag.fusion_pixels_with_two_or_more_supports = result.pixels_with_two_or_more_supports;
            diag.fusion_single_support_deposited = result.single_support_deposited;
            diag.fusion_pixels_dropped_single_support = result.pixels_dropped_single_support;
            diag.fusion_pixels_dropped_three_percent = result.pixels_dropped_three_percent;
            diag.fusion_anchor_deposits = result.anchor_deposits;
            diag.fusion_consensus_displacement_median = result.consensus_displacement_median;
            diag.fusion_consensus_displacement_p95 = result.consensus_displacement_p95;
            state.surface_consolidation = result.surface_consolidation.enabled;
            state.surface_consolidation_points_moved = result.surface_consolidation.points_moved;
            state.surface_consolidation_coherent_points = result.surface_consolidation.coherent_points;
            state.surface_consolidation_bimodal_points = result.surface_consolidation.bimodal_points;
            state.surface_consolidation_clamped_radii = result.surface_consolidation.clamped_radii;
            state.surface_consolidation_minor_mode_removed = result.surface_consolidation.minor_mode_removed;
            state.surface_consolidation_free_space_removed = result.surface_consolidation.free_space_removed;
            state.surface_carving_see_through_removed = result.surface_consolidation.carving_see_through_removed;
            state.surface_carving_tube_removed = result.surface_consolidation.carving_tube_removed;
            state.surface_carving_seconds = result.surface_consolidation.carving_seconds;
            state.surface_carving_peak_extra_bytes = result.surface_consolidation.carving_peak_extra_bytes;
            state.surface_carving_tube_radius = result.surface_consolidation.carving_tube_radius;
            state.surface_carving_height = result.surface_consolidation.carving_height;
            state.surface_carving_height_valid = result.surface_consolidation.carving_height_valid;
            state.surface_carving_clearance = result.surface_consolidation.carving_clearance;
            state.surface_carving_views = result.surface_consolidation.carving_views;
            state.surface_carving_up_source = result.surface_consolidation.carving_up_source;
            state.surface_carving_tube_radius_source = result.surface_consolidation.carving_tube_radius_source;
            state.surface_consolidation_peak_extra_bytes = result.surface_consolidation.peak_extra_bytes;
            state.surface_consolidation_median_radius = result.surface_consolidation.median_radius;
            state.surface_consolidation_radius_percentile = result.surface_consolidation.radius_percentile;
            state.surface_consolidation_cell_side = result.surface_consolidation.cell_side;
            state.surface_consolidation_seconds = result.surface_consolidation.seconds;
            if (publish)
                publish();
        }
        bool affine_align(CachedView& view, const CameraSample& camera, bool geometry_refit = false) {
            (void)geometry_refit;
            const auto began = std::chrono::steady_clock::now();
            view.depth_calibration = depth_calibration;
            view.depth_view_gate = depth_view_gate;
            const bool scale_only = depth_calibration == "scale";
            CompressedDepthPlanes::Lease raw_lease;
            const auto prev_accepted_payload = view.accepted_payload;
            view.restore_evicted_affine_depth();
            revise_input(view);
            view.fit_pairs.clear();
            view.held_out.clear();
            view.anchor_z.clear();
            view.affine_valid = false;
            view.anchor_supply_own = view.anchor_supply_deduplicated = 0;
            view.anchor_supply_projected_out = view.anchor_supply_missing_prediction = 0;
            view.anchor_supply_neighbour = view.anchor_supply_capped_out = 0;
            view.measured_fit_samples = view.measured_holdout_samples = 0;
            view.projected_training_weight_min = view.projected_training_weight_mean = 1;
            view.initial_fit_valid = false;
            view.initial_fit_inliers = 0;
            view.anchor_pairs_aligned = false;
            view.calibration_reused = false;
            view.calibration_reason = "insufficient_initial_calibration";
            const bool have_projected = camera.projected_depth_anchors && !camera.projected_depth_anchors->empty();
            if ((!camera.depth_anchors.is_valid() && !have_projected) || (view.raw_depth.empty() && !view.learned_raw_payload)) {
                view.calibration_saved = false;
                view.calibration_reason = "missing_depth_or_live_observations";
                view.affine_depth.clear();
                view.accepted_depth.clear();
                view.fused = false;
                return false;
            }
            const auto* anchors = camera.depth_anchors.is_valid() ? camera.depth_anchors.ptr<float>() : nullptr;
            const auto& measured = camera.depthObservations();
            const auto independent = independent_depth_anchor_indices(camera);
            view.anchor_supply_own = anchors ? camera.depth_anchors.shape()[0] : 0;
            if (camera.depth_rectified) {
                for (size_t i = 0; i < view.anchor_supply_own; ++i) {
                    const auto& ray = measured.observed_bearings[i];
                    const auto* point = anchors + 3 * i;
                    if (!std::isfinite(ray.x) || !std::isfinite(ray.y) || !std::isfinite(ray.z) || !(ray.z > 0) ||
                        !std::isfinite(point[0]) || !std::isfinite(point[1]) || !std::isfinite(point[2]) || !(point[2] > 0))
                        ++view.anchor_supply_projected_out;
                }
                view.anchor_supply_deduplicated = view.anchor_supply_own - view.anchor_supply_projected_out - independent.size();
            }
            constexpr size_t anchor_limit = 512;
            std::unordered_set<uint32_t> landmarks;
            std::unordered_set<uint64_t> physical_ids;
            for (const size_t i : independent) {
                const glm::dvec3 pc(anchors[3 * i], anchors[3 * i + 1], anchors[3 * i + 2]);
                int x, y;
                if (camera.depth_rectified && i >= measured.observed_bearings.size())
                    continue;
                if (camera.depth_rectified) {
                    const auto landmark = measured.landmark_ids.at(i);
                    const auto physical = measured.physical_observation_ids.at(i);
                    if (landmarks.contains(landmark) || physical_ids.contains(physical)) {
                        ++view.anchor_supply_deduplicated;
                        continue;
                    }
                    landmarks.insert(landmark);
                    physical_ids.insert(physical);
                }
                const auto& sample_ray = camera.depth_rectified ? measured.observed_bearings[i] : pc;
                if (pc.z <= 0 || !project(view.width, view.height, view.fx, view.fy, view.cx, view.cy, sample_ray, x, y)) {
                    ++view.anchor_supply_projected_out;
                    continue;
                }
                const size_t index = size_t(y) * view.width + x;
                const float prediction = view.observed_prediction(index, raw_lease);
                if (prediction <= 0) {
                    ++view.anchor_supply_missing_prediction;
                    continue;
                }
                if (view.fit_pairs.size() + view.held_out.size() >= anchor_limit) {
                    ++view.anchor_supply_capped_out;
                    continue;
                }
                // All descriptor aliases of one physical pixel share a split,
                // retained through virtual views, landmark replacement and erasure.
                const bool holdout = physical_observation_held_out(measured, i);
                (holdout ? view.held_out : view.fit_pairs).push_back({prediction, float(pc.z)});
                view.anchor_z.push_back(pc.z);
            }
            view.measured_fit_samples = view.fit_pairs.size();
            view.measured_holdout_samples = view.held_out.size();
            // Preserve every measured endpoint's identity even when its prediction
            // is unavailable. A neighbour projection cannot become a second sample
            // of that landmark or of one of its descriptor aliases.
            landmarks.insert(measured.landmark_ids.begin(), measured.landmark_ids.end());
            physical_ids.insert(measured.physical_observation_ids.begin(), measured.physical_observation_ids.end());
            if (have_projected) {
                view.anchor_supply_neighbour = camera.projected_depth_anchors->size();
                for (const auto& anchor : *camera.projected_depth_anchors) {
                    if (!anchor.source_physical_observation_id)
                        throw std::runtime_error("Projected depth anchors require source physical identities");
                    if (landmarks.contains(anchor.landmark_id) || physical_ids.contains(anchor.source_physical_observation_id)) {
                        ++view.anchor_supply_deduplicated;
                        continue;
                    }
                    landmarks.insert(anchor.landmark_id);
                    physical_ids.insert(anchor.source_physical_observation_id);
                    const auto pc = glm::transpose(camera.rotation) * (anchor.world - camera.center);
                    const double u = view.fx * pc.x / pc.z + view.cx, v = view.fy * pc.y / pc.z + view.cy;
                    int x = 0, y = 0;
                    if (!(pc.z > 0) || !std::isfinite(pc.z) || !std::isfinite(u) || !std::isfinite(v) ||
                        u < 2 || v < 2 || u >= view.width - 2 || v >= view.height - 2 ||
                        !project(view.width, view.height, view.fx, view.fy, view.cx, view.cy, pc, x, y)) {
                        ++view.anchor_supply_projected_out;
                        continue;
                    }
                    const size_t index = size_t(y) * view.width + x;
                    if (camera.depth_valid_mask.is_valid() && camera.depth_valid_mask.ndim() == 2 &&
                        camera.depth_valid_mask.shape()[0] == size_t(view.height) &&
                        camera.depth_valid_mask.shape()[1] == size_t(view.width) &&
                        !camera.depth_valid_mask.ptr<uint8_t>()[index]) {
                        ++view.anchor_supply_projected_out;
                        continue;
                    }
                    const float prediction = view.observed_prediction(index, raw_lease);
                    if (!(prediction > 0)) {
                        ++view.anchor_supply_missing_prediction;
                        continue;
                    }
                    if (view.fit_pairs.size() + view.held_out.size() >= anchor_limit) {
                        ++view.anchor_supply_capped_out;
                        continue;
                    }
                    const bool holdout = mix64(anchor.source_physical_observation_id) % 5 == 0;
                    (holdout ? view.held_out : view.fit_pairs).push_back({prediction, float(pc.z)});
                    view.anchor_z.push_back(float(pc.z));
                }
            }
            const bool enough_for_refit = view.fit_pairs.size() >= 64 && view.held_out.size() >= 16;
            bool saved_contradicted = false;
            if (camera.depth_rectified && !enough_for_refit && view.calibration_saved) {
                // Do not fit a new transform from too few samples, or restore
                // rejected landmarks. Check the saved transform against every
                // remaining measurement. Fusion will independently recheck depth
                // and normal agreement with neighboring images at current poses.
                std::vector<float> errors;
                for (const auto* pairs : {&view.fit_pairs, &view.held_out})
                    for (const auto& pair : *pairs)
                        errors.push_back(std::abs(view.affine_scale * pair.x + view.affine_shift - pair.y) / pair.y);
                const float saved_median = quantile(errors, 0.5), saved_p90 = quantile(errors, 0.9);
                view.affine_valid = !errors.empty() &&
                                    (depth_view_gate == "median" ? saved_median < 0.12f
                                     : depth_view_gate == "permissive"
                                         ? (scale_only ? (saved_median < 0.18f && saved_p90 < 0.45f)
                                                       : saved_median < kDepthPermissiveHoldoutMedianLimit)
                                         : saved_median < 0.12f && saved_p90 < 0.3f);
                view.calibration_reused = view.affine_valid;
                view.calibration_reason = view.affine_valid ? "saved_calibration_checked_against_surviving_observations"
                                                            : "saved_calibration_contradicted_or_unverifiable";
                if (view.affine_valid) {
                    const size_t expected_pixels =
                        (view.width > 0 && view.height > 0) ? size_t(view.width) * size_t(view.height) : 0;
                    if (expected_pixels > 0 && view.accepted_depth.size() != expected_pixels) {
                        if (prev_accepted_payload) {
                            if (const auto depth = prev_accepted_payload->acquireDepth(); depth && depth->size() == expected_pixels)
                                view.accepted_depth = *depth;
                        }
                        if (view.accepted_depth.size() != expected_pixels) {
                            view.restore_evicted_affine_depth();
                            if (view.affine_depth.size() == expected_pixels) {
                                view.accepted_depth = view.affine_depth;
                                if (std::isfinite(view.fused_scale) && view.fused_scale > 0 && view.fused_scale != 1.0) {
                                    for (auto& z : view.accepted_depth)
                                        if (z > 0)
                                            z = float(z * view.fused_scale);
                                }
                            }
                        }
                    }
                    if (expected_pixels == 0 || view.accepted_depth.size() == expected_pixels) {
                        for (auto* pairs : {&view.fit_pairs, &view.held_out})
                            for (auto& pair : *pairs)
                                pair.x = view.affine_scale * pair.x + view.affine_shift;
                        view.anchor_pairs_aligned = true;
                        view.fused = false;
                        view.affine_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                        return true;
                    }
                    view.affine_valid = false;
                }
                view.calibration_saved = false;
                view.affine_depth.clear();
                view.accepted_depth.clear();
                if (!scale_only) {
                    view.affine_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                    return false;
                }
                saved_contradicted = true;
            }
            auto fit = training::kernels::fit_depth_anchor_from_samples(view.fit_pairs, 64).depth;
            if (scale_only) {
                const auto scale_fit = fitDepthScaleFromSamples(view.fit_pairs, 64);
                fit.valid = scale_fit.valid;
                fit.scale = scale_fit.scale;
                fit.shift = 0;
                fit.corr = scale_fit.corr;
                fit.samples = scale_fit.samples;
            }
            view.initial_fit_valid = fit.valid;
            view.initial_fit_inliers = fit.samples;
            if (fit.valid && fit.scale > 0 && view.fit_pairs.size() > view.measured_fit_samples) {
                // A map projection may be behind the visible surface. Its own
                // Depth residual is a strictly positive Cauchy weight in training,
                // never a visibility gate and never a holdout weight.
                const auto projected_weight = [](const float2& pair, double scale, double shift) {
                    const double residual = (scale * pair.x + shift - pair.y) / pair.y;
                    return 1.0 / (1.0 + (residual / kDepthScaleLogCauchyWidth) * (residual / kDepthScaleLogCauchyWidth));
                };
                for (unsigned iteration = 0; iteration < kDepthScaleFitIrlsIterations; ++iteration) {
                    double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
                    if (scale_only) {
                        double sc = 0;
                        for (size_t i = 0; i < view.fit_pairs.size(); ++i) {
                            const auto& pair = view.fit_pairs[i];
                            if (!(pair.x > 0 && pair.y > 0 && std::isfinite(pair.x) && std::isfinite(pair.y)))
                                continue;
                            const double scale = fit.scale;
                            const double weight = i < view.measured_fit_samples ? 1.0 : projected_weight(pair, scale, 0);
                            sw += weight;
                            sc += weight * (std::log(double(pair.y)) - std::log(double(pair.x)));
                        }
                        if (!(sw > 0))
                            break;
                        fit.scale = float(std::exp(sc / sw));
                        fit.shift = 0;
                        if (!(fit.scale > 0) || !std::isfinite(fit.scale))
                            break;
                    } else {
                        for (size_t i = 0; i < view.fit_pairs.size(); ++i) {
                            const auto& pair = view.fit_pairs[i];
                            const double weight = i < view.measured_fit_samples ? 1.0 : projected_weight(pair, fit.scale, fit.shift);
                            sw += weight;
                            sx += weight * pair.x;
                            sy += weight * pair.y;
                            sxx += weight * double(pair.x) * pair.x;
                            sxy += weight * double(pair.x) * pair.y;
                        }
                        const double variance = sxx - sx * sx / sw;
                        if (!(variance > std::numeric_limits<double>::epsilon() * std::max(1.0, sxx)))
                            break;
                        const double scale = (sxy - sx * sy / sw) / variance;
                        const double shift = (sy - scale * sx) / sw;
                        if (!(scale > 0) || !std::isfinite(scale) || !std::isfinite(shift))
                            break;
                        fit.scale = float(scale);
                        fit.shift = float(shift);
                    }
                }
                double weight_sum = 0;
                for (size_t i = view.measured_fit_samples; i < view.fit_pairs.size(); ++i) {
                    const double weight = projected_weight(view.fit_pairs[i], fit.scale, fit.shift);
                    view.projected_training_weight_min = std::min(view.projected_training_weight_min, weight);
                    weight_sum += weight;
                }
                view.projected_training_weight_mean = weight_sum / (view.fit_pairs.size() - view.measured_fit_samples);
            }
            std::vector<float> residuals;
            for (const auto& pair : view.held_out)
                residuals.push_back(std::abs(fit.scale * pair.x + fit.shift - pair.y) / pair.y);
            const float median_error = quantile(residuals, 0.5), p90_error = quantile(residuals, 0.9);
            view.affine_scale = fit.scale;
            view.affine_shift = fit.shift;
            view.affine_corr = fit.corr;
            const DepthScaleFit gate_fit{fit.valid, fit.scale, fit.shift, fit.corr, fit.samples};
            view.affine_valid = depthViewGateAccepts(depth_view_gate, gate_fit, view.held_out.size(), median_error,
                                                     p90_error, scale_only);
            if (view.affine_valid) {
                assert(view.fit_pairs.size() >= 64);
                assert(view.held_out.size() >= 16);
                assert(std::isfinite(fit.scale) && fit.scale > 0);
                // Reject extreme log-scale outliers relative to nearby independently calibrated peers
                // so a degenerate face cannot inject blown-up sheets into fusion.
                if (camera.depth_rectified && scale_only) {
                    std::vector<float> nearby_log_scales;
                    for (const auto& [peer_id, peer] : cache) {
                        if (peer_id == view.id || !peer.affine_valid)
                            continue;
                        if (peer.calibration_reason != "fitted_with_independent_holdout")
                            continue;
                        if (std::abs(peer.timestamp - view.timestamp) > 8.0)
                            continue;
                        if (std::isfinite(peer.affine_scale) && peer.affine_scale > 0)
                            nearby_log_scales.push_back(std::log(peer.affine_scale));
                    }
                    if (nearby_log_scales.size() >= 4) {
                        const float med_log = quantile(nearby_log_scales, 0.5);
                        std::vector<float> abs_dev;
                        abs_dev.reserve(nearby_log_scales.size());
                        for (const float ls : nearby_log_scales)
                            abs_dev.push_back(std::abs(ls - med_log));
                        const float mad = quantile(abs_dev, 0.5);
                        const float max_dev = std::clamp(3.0f * 1.4826f * mad, std::log(1.35f), std::log(1.60f));
                        if (std::isfinite(med_log) && std::abs(std::log(fit.scale) - med_log) > max_dev) {
                            view.affine_valid = false;
                        }
                    }
                }
                if (view.affine_valid)
                    view.calibration_reason = "fitted_with_independent_holdout";
            }
            const size_t total_sparse_pairs = view.fit_pairs.size() + view.held_out.size();
            const size_t min_sparse_total = camera.depth_rectified ? kDepthRigSparseMinTotal : 16;
            if (!view.affine_valid && scale_only && total_sparse_pairs >= min_sparse_total) {
                // Sparse view (< 64/16 anchors): fit THIS view's own depth scale robustly
                // (never blindly copy a sibling face's independent metric head), then require
                // BOTH tight internal/holdout agreement AND consistency with nearby peer scales.
                std::vector<float> same_pair_logs;
                std::vector<float> peer_logs;
                std::vector<float> wide_peer_logs;
                const uint32_t my_pair = view.id / 12;
                for (const auto& [peer_id, peer] : cache) {
                    if (peer_id == view.id || !peer.affine_valid)
                        continue;
                    if (peer.camera.depth_rectified != camera.depth_rectified)
                        continue;
                    if (peer.calibration_reason != "fitted_with_independent_holdout")
                        continue;
                    if (!(std::isfinite(peer.affine_scale) && peer.affine_scale > 0))
                        continue;
                    const float ls = std::log(peer.affine_scale);
                    if (camera.depth_rectified && peer_id / 12 == my_pair)
                        same_pair_logs.push_back(ls);
                    const double dt = std::abs(peer.timestamp - view.timestamp);
                    if (dt <= kDepthRigSparsePeerWindowSeconds)
                        peer_logs.push_back(ls);
                    else if (dt <= 30.0 && peer.camera.source_video_index == camera.source_video_index)
                        wide_peer_logs.push_back(ls);
                }
                const size_t min_peers = camera.depth_rectified ? kDepthRigSparseMinPeers : 2;
                const bool use_wide_peers = same_pair_logs.empty() && peer_logs.size() < min_peers &&
                                            (peer_logs.size() + wide_peer_logs.size()) >= min_peers;
                if (use_wide_peers)
                    peer_logs.insert(peer_logs.end(), wide_peer_logs.begin(), wide_peer_logs.end());
                const auto& ref_logs = !same_pair_logs.empty() ? same_pair_logs : peer_logs;
                if (!same_pair_logs.empty() || peer_logs.size() >= min_peers) {
                    const float ref_med_log = quantile(ref_logs, 0.5);
                    const bool use_split_holdout = view.fit_pairs.size() >= 6 && view.held_out.size() >= 3;
                    std::vector<float2> combined_pairs;
                    std::span<const float2> fit_span;
                    const size_t measured_prefix = view.measured_fit_samples;
                    if (use_split_holdout) {
                        fit_span = view.fit_pairs;
                    } else {
                        combined_pairs.reserve(total_sparse_pairs);
                        combined_pairs.insert(combined_pairs.end(), view.fit_pairs.begin(), view.fit_pairs.end());
                        combined_pairs.insert(combined_pairs.end(), view.held_out.begin(), view.held_out.end());
                        fit_span = combined_pairs;
                    }
                    auto sparse_fit = fitDepthScaleFromSamples(fit_span, use_split_holdout ? 6 : min_sparse_total);
                    if (sparse_fit.valid && sparse_fit.scale > 0 && std::isfinite(sparse_fit.scale) &&
                        std::isfinite(ref_med_log)) {
                        double s_cur = sparse_fit.scale;
                        if (fit_span.size() > measured_prefix) {
                            for (unsigned iter = 0; iter < kDepthScaleFitIrlsIterations; ++iter) {
                                double sw = 0.0, sc = 0.0;
                                for (size_t i = 0; i < fit_span.size(); ++i) {
                                    const auto& pair = fit_span[i];
                                    if (!(pair.x > 0 && pair.y > 0 && std::isfinite(pair.x) && std::isfinite(pair.y)))
                                        continue;
                                    double w = 1.0;
                                    if (i >= measured_prefix) {
                                        const double r = (s_cur * pair.x - pair.y) / pair.y;
                                        w = 1.0 / (1.0 + (r / kDepthScaleLogCauchyWidth) * (r / kDepthScaleLogCauchyWidth));
                                    }
                                    sw += w;
                                    sc += w * (std::log(double(pair.y)) - std::log(double(pair.x)));
                                }
                                if (!(sw > 0))
                                    break;
                                const double next_s = std::exp(sc / sw);
                                if (!(next_s > 0) || !std::isfinite(next_s))
                                    break;
                                s_cur = next_s;
                            }
                        }
                        const float cand_scale = float(s_cur);
                        float max_peer_ratio =
                            use_split_holdout
                                ? (view.fit_pairs.size() >= 20 ? 1.42f : (view.fit_pairs.size() >= 10 ? 1.34f : 1.28f))
                                : (total_sparse_pairs >= 16 ? 1.34f : (total_sparse_pairs >= 8 ? 1.28f : 1.22f));
                        if (use_wide_peers)
                            max_peer_ratio = std::min(max_peer_ratio, 1.25f);
                        if (std::abs(std::log(cand_scale) - ref_med_log) <= std::log(max_peer_ratio)) {
                            bool residual_ok = false;
                            if (use_split_holdout) {
                                std::vector<float> hold_errs;
                                hold_errs.reserve(view.held_out.size());
                                for (const auto& p : view.held_out)
                                    if (p.x > 0 && p.y > 0 && std::isfinite(p.x) && std::isfinite(p.y))
                                        hold_errs.push_back(std::abs(cand_scale * p.x - p.y) / p.y);
                                if (hold_errs.size() >= 3 && quantile(hold_errs, 0.5) < 0.15f) {
                                    residual_ok = quantile(hold_errs, 0.75) < 0.30f;
                                }
                            } else {
                                std::vector<float> all_errs;
                                all_errs.reserve(combined_pairs.size());
                                size_t inliers = 0;
                                for (const auto& p : combined_pairs) {
                                    if (p.x > 0 && p.y > 0 && std::isfinite(p.x) && std::isfinite(p.y)) {
                                        const float e = std::abs(cand_scale * p.x - p.y) / p.y;
                                        all_errs.push_back(e);
                                        if (e < 0.18f)
                                            ++inliers;
                                    }
                                }
                                if (all_errs.size() >= min_sparse_total && inliers >= 3 &&
                                    quantile(all_errs, 0.5) < 0.14f &&
                                    float(inliers) >= 0.65f * float(all_errs.size())) {
                                    residual_ok = true;
                                }
                            }
                            if (residual_ok) {
                                fit.scale = cand_scale;
                                fit.shift = 0;
                                fit.corr = sparse_fit.corr;
                                view.affine_scale = cand_scale;
                                view.affine_shift = 0;
                                view.affine_corr = sparse_fit.corr;
                                view.affine_valid = true;
                                view.calibration_reason = camera.depth_rectified
                                                              ? "rig_sparse_self_fit_peer_verified"
                                                              : "mono_sparse_self_fit_peer_verified";
                            }
                        }
                    }
                }
            }
            if (!view.affine_valid)
                view.calibration_reason = saved_contradicted ? "saved_calibration_contradicted_or_unverifiable"
                                                             : "fit_or_holdout_rejected";
            view.calibration_saved = view.affine_valid;
            if (view.affine_valid) {
                assert(std::isfinite(fit.scale) && fit.scale > 0);
                view.calibration_map_version = view.map_version;
                view.calibration_fit_samples = view.fit_pairs.size();
                view.calibration_holdout_samples = view.held_out.size();
            }
            view.affine_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            if (!view.affine_valid) {
                view.affine_depth.clear();
                view.accepted_depth.clear();
                return false;
            }
            for (auto& pair : view.fit_pairs)
                pair.x = fit.scale * pair.x + fit.shift;
            for (auto& pair : view.held_out)
                pair.x = fit.scale * pair.x + fit.shift;
            view.anchor_pairs_aligned = true;
            // Derive depth clip bounds from measured own-view anchors when available.
            // Allow solid far-field background structures (trees, buildings, hills) up to
            // a wide horizon cap while gating far depths behind higher depth mask confidence
            // so sky and low-confidence far halos stay excluded.
            const bool has_shift = std::abs(fit.shift) > 1e-6f;
            const size_t measured_anchors =
                std::min(view.anchor_z.size(), view.measured_fit_samples + view.measured_holdout_samples);
            if (measured_anchors >= 12) {
                std::vector<float> measured_z(view.anchor_z.begin(), view.anchor_z.begin() + measured_anchors);
                const float m_p95 = quantile(measured_z, 0.95);
                const float m_p50 = quantile(measured_z, 0.5);
                view.affine_far_mask_depth = std::max(m_p95 * 1.65f, m_p50 * 3.5f);
                view.affine_max_depth = has_shift
                                            ? std::min(std::max(m_p95 * 4.5f, m_p50 * 12.0f), m_p50 * 24.0f)
                                            : std::min(std::max(m_p95 * 5.0f, m_p50 * 14.0f), m_p50 * 28.0f);
                view.affine_min_depth = m_p50 * 0.05f;
            } else {
                const float a_p90 = quantile(view.anchor_z, 0.90);
                const float a_p50 = quantile(view.anchor_z, 0.5);
                view.affine_far_mask_depth = std::max(a_p90 * 1.55f, a_p50 * 3.0f);
                view.affine_max_depth = has_shift
                                            ? std::min(std::max(a_p90 * 3.5f, a_p50 * 10.0f), a_p50 * 20.0f)
                                            : std::min(std::max(a_p90 * 4.0f, a_p50 * 12.0f), a_p50 * 24.0f);
                view.affine_min_depth = a_p50 * 0.05f;
            }
            if (view.learned_raw_payload && !raw_lease) {
                raw_lease = view.learned_raw_payload->acquire(CompressedDepthPlanes::Planes::DepthMask);
                if (!raw_lease)
                    throw std::runtime_error("Depth calibration payload decode failed");
            }
            const auto raw_depth = view.learned_raw_payload ? raw_lease.depth_values() : std::span<const float>(view.raw_depth);
            const auto raw_mask = view.learned_raw_payload ? raw_lease.mask_values() : std::span<const float>(view.mask);
            const size_t count = raw_depth.size();
            assert(raw_mask.size() == count);
            assert(view.width <= 0 || count == size_t(view.width) * size_t(view.height));
            apply_depth_calibration_mask(raw_depth, raw_mask, view.width, view.height, fit.scale, fit.shift,
                                         view.affine_min_depth, view.affine_max_depth, view.affine_far_mask_depth,
                                         view.affine_depth);
            view.accepted_payload.reset();
            view.accepted_depth = view.affine_depth;
            ++view.affine_revision;
            view.learned_refinement_restore = true;
            view.fused = false;
            view.fused_scale = 1;
            view.affine_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            return true;
        }
        Tensor rotate_hwc_for_depth(const Tensor& tensor, int width, int height, unsigned quarter) {
            if (!quarter)
                return tensor;
            if (quarter > 3 || width <= 0 || height <= 0 || tensor.device() != Device::CPU || !tensor.is_contiguous() ||
                tensor.ndim() != 3 || tensor.shape()[0] != size_t(height) || tensor.shape()[1] != size_t(width) ||
                tensor.shape()[2] != 3 || (tensor.dtype() != DataType::UInt8 && tensor.dtype() != DataType::Float32))
                throw std::runtime_error("Upright depth input requires a contiguous HWC RGB view");
            const auto rot_size = depthRotatedSize(width, height, quarter);
            auto rotated = Tensor::empty_unpinned({size_t(rot_size.y), size_t(rot_size.x), size_t{3}}, tensor.dtype());
            const size_t bytes = size_t{3} * (tensor.dtype() == DataType::Float32 ? sizeof(float) : size_t{1});
            const auto* source = static_cast<const uint8_t*>(tensor.data_ptr());
            auto* target = static_cast<uint8_t*>(rotated.data_ptr());
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x)
                    std::memcpy(target + depthRotatedPixel(x, y, width, height, quarter) * bytes,
                                source + (size_t(y) * size_t(width) + size_t(x)) * bytes, bytes);
            return rotated;
        }
        Tensor restore_depth_head(const Tensor& tensor, int orig_width, int orig_height, unsigned quarter,
                                  bool vectors = false) {
            if (!quarter)
                return tensor;
            if (quarter > 3 || orig_width <= 0 || orig_height <= 0 || tensor.device() != Device::CPU ||
                !tensor.is_contiguous())
                throw std::runtime_error("Depth orientation requires a contiguous host head");
            const auto rot_size = depthRotatedSize(orig_width, orig_height, quarter);
            const size_t pixels = size_t(orig_width) * size_t(orig_height);
            const size_t channels = pixels ? tensor.numel() / pixels : 0;
            if (tensor.numel() != pixels * channels || !channels ||
                (tensor.dtype() != DataType::Float32 && tensor.dtype() != DataType::UInt8) ||
                (vectors && (channels != 3 || tensor.dtype() != DataType::Float32)))
                throw std::runtime_error("Unexpected depth orientation head");
            std::vector<size_t> dims;
            dims.reserve(tensor.ndim());
            for (size_t d = 0; d < tensor.ndim(); ++d)
                dims.push_back(tensor.shape()[d]);
            size_t h_dim = 0, w_dim = 1;
            if (dims.size() >= 3 && dims[0] == 1 && dims[1] == size_t(rot_size.y) && dims[2] == size_t(rot_size.x)) {
                h_dim = 1;
                w_dim = 2;
            } else if (dims.size() >= 2 && dims[0] == size_t(rot_size.y) && dims[1] == size_t(rot_size.x)) {
                h_dim = 0;
                w_dim = 1;
            } else {
                throw std::runtime_error("Unexpected depth orientation head shape");
            }
            dims[h_dim] = size_t(orig_height);
            dims[w_dim] = size_t(orig_width);
            auto restored = Tensor::empty_unpinned(core::TensorShape(dims), tensor.dtype());
            const size_t bytes = channels * (tensor.dtype() == DataType::Float32 ? sizeof(float) : size_t{1});
            const auto* source = static_cast<const uint8_t*>(tensor.data_ptr());
            auto* destination = static_cast<uint8_t*>(restored.data_ptr());
            for (int y = 0; y < orig_height; ++y)
                for (int x = 0; x < orig_width; ++x) {
                    const size_t original = size_t(y) * size_t(orig_width) + size_t(x);
                    const size_t rotated = depthRotatedPixel(x, y, orig_width, orig_height, quarter);
                    std::memcpy(destination + original * bytes, source + rotated * bytes, bytes);
                    if (vectors) {
                        auto* value = restored.ptr<float>() + 3 * original;
                        depthOriginalVectorBasis(value[0], value[1], quarter);
                    }
                }
            return restored;
        }
        static Tensor downscale_rgb_area_u8(const Tensor& src_in, int dst_w, int dst_h) {
            const Tensor src = src_in.as_device(Device::CPU).contiguous();
            const int src_h = int(src.shape()[0]);
            const int src_w = int(src.shape()[1]);
            auto dst = Tensor::empty({size_t(dst_h), size_t(dst_w), size_t{3}}, Device::CPU, DataType::UInt8);
            const auto* sp = src.ptr<uint8_t>();
            auto* dp = dst.ptr<uint8_t>();
            for (int y = 0; y < dst_h; ++y) {
                const int y0 = (y * src_h) / dst_h;
                const int y1 = std::min(src_h, std::max(y0 + 1, ((y + 1) * src_h) / dst_h));
                for (int x = 0; x < dst_w; ++x) {
                    const int x0 = (x * src_w) / dst_w;
                    const int x1 = std::min(src_w, std::max(x0 + 1, ((x + 1) * src_w) / dst_w));
                    uint32_t r = 0, g = 0, b = 0, n = 0;
                    for (int sy = y0; sy < y1; ++sy) {
                        const uint8_t* row = sp + (size_t(sy) * size_t(src_w) + size_t(x0)) * 3;
                        for (int sx = x0; sx < x1; ++sx, row += 3) {
                            r += row[0];
                            g += row[1];
                            b += row[2];
                            ++n;
                        }
                    }
                    uint8_t* out = dp + (size_t(y) * size_t(dst_w) + size_t(x)) * 3;
                    const uint32_t half = n >> 1;
                    out[0] = uint8_t((r + half) / n);
                    out[1] = uint8_t((g + half) / n);
                    out[2] = uint8_t((b + half) / n);
                }
            }
            return dst;
        }
        void infer_into(CachedView& view, const CameraSample& camera, const Snapshot& state, const DepthStepRequest& req) {
            const auto began = std::chrono::steady_clock::now();
            revise_input(view);
            view.affine_valid = false;
            view.needs_inference = false;
            view.learned_raw_payload.reset();
            view.observed_predictions.clear();
            view.fusion_depth_cpu = {};
            view.fusion_depth_revision = 0;
            view.rgb_compressed.reset();
            view.rgb_compressed_width = 0;
            view.rgb_compressed_height = 0;
            view.rgb_uncompressed_bytes = 0;
            int width = 0, height = 0;
            auto raw = rgb_for(camera, req, width, height);
            view.source_rgb = raw.contiguous();
            view.source_rgb_hash = tensor_content_hash(view.source_rgb);
            // Monocular views evicted to full-resolution JPEGs on disk would otherwise run DA3 upsampling,
            // undistortion, MVS NCC, and voxel fusion at 9x native pixel count. Keep every monocular depth
            // view at uniform <=640px working resolution (matching live preview thumbnails) while keeping
            // calibrated rig/LiDAR paths untouched.
            if (!camera.depth_rectified && std::max(width, height) > 640) {
                constexpr int kMonoDepthMaxDim = 640;
                const int dst_w = width >= height ? kMonoDepthMaxDim : std::max(2, (width * kMonoDepthMaxDim) / height);
                const int dst_h = width >= height ? std::max(2, (height * kMonoDepthMaxDim) / width) : kMonoDepthMaxDim;
                view.source_rgb = downscale_rgb_area_u8(view.source_rgb, dst_w, dst_h);
                width = dst_w;
                height = dst_h;
            }
            view.calibration = calibration_signature(state, camera);
            const auto& calibration = view.calibration;
            const unsigned quarter = calibration.quarter_turns;
            if (quarter > 3)
                throw std::runtime_error("Invalid depth orientation quarter turn");
            const auto stream = core::getCurrentCUDAStream();
            const double sx = double(width) / calibration.image_width, sy = double(height) / calibration.image_height;
            view.width = width;
            view.height = height;
            view.fx = calibration.fx * sx;
            view.fy = calibration.fy * sy;
            view.cx = (calibration.cx + 0.5) * sx - 0.5;
            view.cy = (calibration.cy + 0.5) * sy - 0.5;
            const size_t radial_count = calibration.fisheye
                                            ? calibration.radial.size()
                                            : std::min<size_t>(3, calibration.radial.size());
            bool distorted = calibration.fisheye;
            for (size_t i = 0; i < radial_count; ++i)
                distorted = distorted || calibration.radial[i] != 0;
            for (double value : calibration.tangential)
                distorted = distorted || value != 0;
            Tensor model_input;
            Tensor oriented_host;
            if (distorted) {
                auto input = view.source_rgb.to(Device::CUDA, stream).to(DataType::Float32).div(255.f).permute({2, 0, 1}).contiguous();
                const auto params = core::compute_undistort_params(
                    float(view.fx), float(view.fy), float(view.cx), float(view.cy), width, height,
                    Tensor::from_vector(
                        std::vector<float>(calibration.radial.begin(), calibration.radial.begin() + std::ptrdiff_t(radial_count)),
                        {radial_count}, Device::CPU),
                    Tensor::from_vector(std::vector<float>(calibration.tangential.begin(), calibration.tangential.end()), {2}, Device::CPU),
                    calibration.fisheye ? core::CameraModelType::FISHEYE : core::CameraModelType::PINHOLE, 0.f);
                if (params.crop_solve_failed)
                    throw std::runtime_error("Distortion rectification failed for depth inference");
                input = core::undistort_image(input, params, input.stream()).clamp(0.f, 1.f);
                view.width = params.dst_width;
                view.height = params.dst_height;
                view.fx = params.dst_fx;
                view.fy = params.dst_fy;
                view.cx = params.dst_cx;
                view.cy = params.dst_cy;
                view.rgb = input.mul(255.f).add(0.5f).clamp(0.f, 255.f).to(DataType::UInt8).permute({1, 2, 0}).contiguous().to(Device::CPU, stream);
                if (quarter) {
                    auto input_hwc = input.permute({1, 2, 0}).contiguous().to(Device::CPU, stream);
                    const auto sync_status = cudaStreamSynchronize(stream);
                    if (sync_status != cudaSuccess)
                        throw std::runtime_error(cudaGetErrorString(sync_status));
                    oriented_host = rotate_hwc_for_depth(input_hwc, view.width, view.height, quarter);
                    model_input = oriented_host.to(Device::CUDA, stream).permute({2, 0, 1}).contiguous();
                } else {
                    model_input = std::move(input);
                }
            } else {
                if (quarter)
                    oriented_host = rotate_hwc_for_depth(view.source_rgb, width, height, quarter);
                const auto& oriented_raw = quarter ? oriented_host : view.source_rgb;
                model_input = oriented_raw.to(Device::CUDA, stream).to(DataType::Float32).div(255.f).permute({2, 0, 1}).contiguous();
                view.rgb = view.source_rgb;
            }
            const int effective_tokens =
                req.depth_tokens > 0 ? req.depth_tokens : core::nn::models::kDa3ProductionTokens;
            const auto rot_k = depthRotatedIntrinsics(view.fx, view.fy, view.cx, view.cy,
                                                      view.width, view.height, quarter);
            auto depth_res = SlamGpuService::instance().inferDepth(
                DepthInferRequest{weights, std::move(model_input), effective_tokens, rot_k.fx, rot_k.fy, rot_k.cx, rot_k.cy, /*compute_normal=*/true, {}, {}});
            auto depth_head = std::move(depth_res.depth_cpu);
            auto mask = std::move(depth_res.mask_cpu);
            auto sky_head = std::move(depth_res.sky_cpu);
            view.normal = std::move(depth_res.normal_cpu);
            const size_t count = size_t(view.width) * view.height;
            view.raw_depth.resize(count);
            view.mask.resize(count);
            const uint8_t* domain = nullptr;
            std::vector<uint8_t> mono_domain_resized;
            if (camera.depth_valid_mask.is_valid()) {
                if (camera.depth_valid_mask.device() != Device::CPU ||
                    camera.depth_valid_mask.dtype() != DataType::UInt8 ||
                    camera.depth_valid_mask.ndim() != 2)
                    throw std::runtime_error("Depth validity mask must be a 2D CPU uint8 tensor");
                if (camera.depth_rectified) {
                    if (camera.depth_valid_mask.shape()[0] != size_t(view.height) ||
                        camera.depth_valid_mask.shape()[1] != size_t(view.width))
                        throw std::runtime_error("Depth validity mask does not match its calibrated perspective image");
                    domain = camera.depth_valid_mask.ptr<uint8_t>();
                } else if (!distorted && camera.depth_valid_mask.shape()[0] > 0 && camera.depth_valid_mask.shape()[1] > 0) {
                    const int mh = int(camera.depth_valid_mask.shape()[0]);
                    const int mw = int(camera.depth_valid_mask.shape()[1]);
                    if (mh == view.height && mw == view.width) {
                        domain = camera.depth_valid_mask.ptr<uint8_t>();
                    } else {
                        mono_domain_resized.resize(count, 255);
                        const auto* src_m = camera.depth_valid_mask.ptr<uint8_t>();
                        for (int y = 0; y < view.height; ++y) {
                            const int sy = std::clamp(int((double(y) + 0.5) * double(mh) / double(view.height)), 0, mh - 1);
                            for (int x = 0; x < view.width; ++x) {
                                const int sx = std::clamp(int((double(x) + 0.5) * double(mw) / double(view.width)), 0, mw - 1);
                                mono_domain_resized[size_t(y) * size_t(view.width) + size_t(x)] = src_m[size_t(sy) * size_t(mw) + size_t(sx)];
                            }
                        }
                        domain = mono_domain_resized.data();
                    }
                }
            }
            view.depth_metric_scale = depth_res.metric_scale;
            if (quarter) {
                depth_head = restore_depth_head(depth_head, view.width, view.height, quarter, false);
                mask = restore_depth_head(mask, view.width, view.height, quarter, false);
                if (sky_head.is_valid())
                    sky_head = restore_depth_head(sky_head, view.width, view.height, quarter, false);
                view.normal = restore_depth_head(view.normal, view.width, view.height, quarter, true);
            }
            const auto* depth_ptr = depth_head.ptr<float>();
            const auto* valid = mask.ptr<float>();
            for (size_t i = 0; i < count; ++i)
                view.mask[i] = domain && !domain[i] ? 0.f : valid[i];
            if (camera.depth_rectified) {
                // Inference transfers have completed. Keep long-lived predictions
                // in ordinary host storage; later uploads own their source tensors.
                view.normal = copy_to_pageable_host(view.normal);
                view.rgb = copy_to_pageable_host(view.rgb);
                if (!camera.depth_image_path.empty()) {
                    const bool same = view.rgb.shape() == view.source_rgb.shape() && view.rgb.bytes() == view.source_rgb.bytes() &&
                                      std::memcmp(view.rgb.data_ptr(), view.source_rgb.data_ptr(), view.rgb.bytes()) == 0;
                    view.camera.depth_fusion_image_path = camera.depth_image_path;
                    if (!same) {
                        view.camera.depth_fusion_image_path = camera.depth_image_path.string() + ".fusion.jpg";
                        core::save_image_u8(view.camera.depth_fusion_image_path, view.rgb, 88);
                    }
                }
            }
            view.source_rgb = {};
            // DA3METRIC-LARGE outputs metric depth directly in camera Z (zero affine shift).
            // Alignment to the tracker still estimates the map-unit conversion from observations.
            for (size_t i = 0; i < count; ++i) {
                const float z = depth_ptr[i];
                view.raw_depth[i] = std::isfinite(z) && z > 0.0f ? z : 0.0f;
                if (!view.raw_depth[i])
                    view.mask[i] = 0.0f;
            }
            view.sky_mask.reset();
            if (sky_head.is_valid() && sky_head.dtype() == DataType::Float32 && sky_head.numel() == count &&
                (!camera.depth_valid_mask.is_valid() || domain != nullptr)) {
                view.sky_mask = buildConfirmedSkyMask(
                    sky_head.ptr<float>(), view.raw_depth.data(), domain,
                    view.width, view.height, depth_res.sky_threshold);
            }
            view.inference_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        }
        std::vector<CachedView*> accepted_views() {
            std::vector<CachedView*> out;
            for (auto& [id, view] : cache)
                if (view.affine_valid)
                    out.push_back(&view);
            std::sort(out.begin(), out.end(), [](const CachedView* a, const CachedView* b) { return a->id < b->id; });
            return out;
        }
        size_t retained_refinement_capture_bytes() const {
            size_t bytes = 0;
            for (const auto& [id, view] : cache)
                bytes += view.refinement_capture_bytes();
            return bytes;
        }
        void release_diagnostic_refinement_witnesses() {
            for (auto& [id, view] : cache)
                view.release_diagnostic_refinement_witnesses();
        }
        void release_refinement_captures() {
            decoded_rgb_lru.clear();
            for (auto& [id, view] : cache)
                view.release_refinement_captures();
        }
        size_t memory_evictions = 0;
        bool memory_pressure_seen = false;
        bool memory_pressure_active = false;
        bool release_fused_host_storage(size_t total_bytes, bool finishing_drain) {
            const bool crossed_high_water = total_bytes > kDepthHostMemoryHighWaterBytes;
            if (crossed_high_water) {
                memory_pressure_seen = true;
                memory_pressure_active = true;
            }
            if (memory_pressure_active && total_bytes <= kDepthHostMemoryLowWaterBytes)
                memory_pressure_active = false;
            if (!memory_pressure_active && !(finishing_drain && memory_pressure_seen && total_bytes > kDepthHostMemoryLowWaterBytes))
                return false;
            bool released = false;
            if (!decoded_rgb_lru.empty()) {
                decoded_rgb_lru.clear();
                released = true;
                total_bytes = memory_accounting().total_bytes;
                if (total_bytes <= kDepthHostMemoryLowWaterBytes) {
                    memory_pressure_active = false;
                    return true;
                }
            }
            std::vector<CachedView*> candidates;
            candidates.reserve(cache.size());
            for (auto& [id, view] : cache)
                if (view.host_bounded && view.fused)
                    candidates.push_back(&view);
            std::sort(candidates.begin(), candidates.end(), [](const CachedView* a, const CachedView* b) {
                return a->timestamp != b->timestamp ? a->timestamp < b->timestamp : a->id < b->id;
            });
            for (auto* candidate : candidates) {
                if (total_bytes <= kDepthHostMemoryLowWaterBytes)
                    break;
                auto& view = *candidate;
                if (!view.accepted_payload && !view.accepted_depth.empty()) {
                    if (view.learned_raw_payload) {
                        view.accepted_payload = view.learned_raw_payload->with_depth(view.accepted_depth);
                        if (view.accepted_payload)
                            view.accepted_normal_shape = core::TensorShape{size_t(view.height), size_t(view.width), 3};
                    } else if (view.normal.is_valid()) {
                        const auto normal = view.normal.as_device(Device::CPU).contiguous();
                        view.accepted_payload = CompressedDepthPlanes::try_create(
                            view.width, view.height, view.accepted_depth, {normal.ptr<float>(), normal.numel()}, view.mask);
                        if (view.accepted_payload)
                            view.accepted_normal_shape = normal.shape();
                    }
                }
                if (!view.learned_raw_payload && !view.raw_depth.empty() && view.accepted_payload)
                    view.learned_raw_payload = view.accepted_payload->with_depth(view.raw_depth);
                bool dropped = false;
                if (view.accepted_payload) {
                    dropped = dropped || !view.accepted_depth.empty() || !view.affine_depth.empty() || view.fusion_depth_cpu.is_valid();
                    std::vector<float>().swap(view.accepted_depth);
                    std::vector<float>().swap(view.affine_depth);
                    view.fusion_depth_cpu = {};
                    view.fusion_depth_revision = 0;
                }
                if (view.learned_raw_payload) {
                    dropped = dropped || !view.raw_depth.empty() || !view.mask.empty() || view.normal.is_valid();
                    std::vector<float>().swap(view.raw_depth);
                    std::vector<float>().swap(view.mask);
                    view.normal = {};
                }
                if (view.rgb.is_valid()) {
                    if (!view.camera.depth_image_path.empty() || !view.camera.depth_fusion_image_path.empty()) {
                        dropped = true;
                        view.rgb = {};
                    } else if (!view.rgb_compressed && view.rgb.dtype() == DataType::UInt8 && view.rgb.ndim() == 3 &&
                               view.rgb.shape()[2] == 3) {
                        const auto cpu = view.rgb.as_device(Device::CPU).contiguous();
                        if (view.rgb_hash == 0)
                            view.rgb_hash = tensor_content_hash(cpu);
                        const size_t bytes = cpu.bytes();
                        const size_t bound = ZSTD_compressBound(bytes);
                        if (bytes && bound && bound <= std::vector<uint8_t>().max_size()) {
                            std::vector<uint8_t> compressed(bound);
                            const size_t written = ZSTD_compress(compressed.data(), compressed.size(), cpu.data_ptr(), bytes, 1);
                            if (!ZSTD_isError(written) && written) {
                                view.rgb_compressed = std::make_shared<const std::vector<uint8_t>>(
                                    compressed.begin(), compressed.begin() + written);
                                view.rgb_compressed_width = int(cpu.shape()[1]);
                                view.rgb_compressed_height = int(cpu.shape()[0]);
                                view.rgb_uncompressed_bytes = bytes;
                                view.rgb = {};
                                dropped = true;
                            }
                        }
                    }
                }
                view.camera.image_rgb = {};
                if (!view.camera.depth_image_path.empty() || !view.camera.depth_fusion_image_path.empty() ||
                    !view.camera.image_path.empty()) {
                    if (view.source_rgb.is_valid()) {
                        view.source_rgb = {};
                        dropped = true;
                    }
                }
                if (view.refinement_capture_bytes() > 0) {
                    view.release_refinement_captures();
                    dropped = true;
                }
                if (!view.fusion_coverage.camera_points.empty() || !view.fusion_coverage.camera_normals.empty()) {
                    std::vector<glm::vec3>().swap(view.fusion_coverage.camera_points);
                    std::vector<glm::vec3>().swap(view.fusion_coverage.camera_normals);
                    view.fusion_coverage.valid = false;
                    dropped = true;
                }
                view.rgb_identity = nullptr;
                if (auto found = refinement_content_hashes.find(view.id); found != refinement_content_hashes.end()) {
                    found->second.view_rgb = {};
                    if (!found->second.image.owner.is_valid() && !found->second.mask.owner.is_valid())
                        refinement_content_hashes.erase(found);
                }
                if (dropped && !view.host_evicted) {
                    view.host_evicted = true;
                    ++memory_evictions;
                }
                if (dropped) {
                    released = true;
                    if ((memory_evictions & 7u) == 0u)
                        total_bytes = memory_accounting().total_bytes;
                }
            }
            if (released)
                total_bytes = memory_accounting().total_bytes;
            if (total_bytes <= kDepthHostMemoryLowWaterBytes)
                memory_pressure_active = false;
            return released;
        }
        DepthMemoryAccounting memory_accounting() const {
            DepthMemoryAccounting result;
            std::unordered_set<const void*> rgb_owners;
            std::unordered_set<const CompressedDepthPlanes*> payload_owners;
            const auto add_payload = [&](const std::shared_ptr<const CompressedDepthPlanes>& payload) {
                if (payload && payload_owners.insert(payload.get()).second)
                    return payload->compressed_bytes();
                return size_t(0);
            };
            const auto add_view_payloads = [&](const CachedView& view) {
                size_t bytes = add_payload(view.learned_raw_payload);
                if (view.accepted_payload && payload_owners.insert(view.accepted_payload.get()).second) {
                    if (view.learned_raw_payload)
                        bytes += view.accepted_payload->compressed_bytes_excluding(*view.learned_raw_payload);
                    else
                        bytes += view.accepted_payload->compressed_bytes();
                }
                return bytes;
            };
            for (const auto& [id, view] : cache) {
                ++result.cached_views;
                result.raw_depth_bytes += (view.raw_depth.capacity() + view.mask.capacity()) * sizeof(float);
                if (view.sky_mask)
                    result.raw_depth_bytes += view.sky_mask->capacity();
                result.accepted_depth_bytes += (view.affine_depth.capacity() + view.accepted_depth.capacity()) * sizeof(float);
                result.accepted_depth_bytes += view.normal.is_valid() ? view.normal.bytes() : 0;
                result.accepted_depth_bytes += view.fusion_depth_cpu.is_valid() ? view.fusion_depth_cpu.bytes() : 0;
                result.refinement_seed_witness_bytes += view.refinement_capture_bytes();
                result.learned_payload_bytes += add_view_payloads(view);
                for (const auto* tensor : {&view.rgb, &view.source_rgb, &view.camera.image_rgb, &view.camera.physical_rgb})
                    if (tensor->is_valid() && rgb_owners.insert(tensor->data_ptr()).second)
                        result.rectified_rgb_bytes += tensor->bytes();
                if (view.rgb_compressed)
                    result.rectified_rgb_bytes += view.rgb_compressed->size();
            }
            for (const auto& [id, entry] : decoded_rgb_lru)
                if (entry.rgb.is_valid() && rgb_owners.insert(entry.rgb.data_ptr()).second)
                    result.rectified_rgb_bytes += entry.rgb.bytes();
            std::unordered_set<const void*> decoded_owners;
            for (const auto& lease : hot_learned_planes)
                if (lease.owner && decoded_owners.insert(lease.owner.get()).second)
                    result.learned_payload_bytes += (lease.owner->depth_values().size() + lease.owner->normal_values().size() +
                                                     lease.owner->mask_values().size()) *
                                                    sizeof(float);
            result.fusion_contribution_cache_bytes = volume.cachedContributionBytes();
            result.evicted_views = memory_evictions;
            result.total_bytes = result.rectified_rgb_bytes + result.raw_depth_bytes + result.accepted_depth_bytes +
                                 result.learned_payload_bytes + result.refinement_seed_witness_bytes +
                                 result.fusion_contribution_cache_bytes + result.keyframe_preview_bytes;
            return result;
        }
        void prune_refinement_content_hashes(const Snapshot& state) {
            std::unordered_set<uint32_t> live;
            std::unordered_map<uint32_t, const CameraSample*> cameras;
            for (const auto& camera : depthCameraSamples(state)) {
                if (camera.id == UINT32_MAX)
                    continue;
                live.insert(camera.id);
                cameras.emplace(camera.id, &camera);
            }
            for (auto it = refinement_content_hashes.begin(); it != refinement_content_hashes.end();) {
                if (!live.contains(it->first)) {
                    it = refinement_content_hashes.erase(it);
                    continue;
                }
                auto& entry = it->second;
                const CameraSample* camera = cameras[it->first];
                const auto view = cache.find(it->first);
                if (!camera->image_rgb.is_valid() || !refinement_content_hash_hit(camera->image_rgb, entry.image))
                    entry.image = {};
                if (view == cache.end() || !view->second.rgb.is_valid() ||
                    !refinement_content_hash_hit(view->second.rgb, entry.view_rgb))
                    entry.view_rgb = {};
                const Tensor* mask = nullptr;
                if (camera->depth_valid_mask.is_valid())
                    mask = &camera->depth_valid_mask;
                else if (view != cache.end() && view->second.camera.depth_valid_mask.is_valid())
                    mask = &view->second.camera.depth_valid_mask;
                if (!mask || !refinement_content_hash_hit(*mask, entry.mask))
                    entry.mask = {};
                if (!entry.image.owner.is_valid() && !entry.view_rgb.owner.is_valid() && !entry.mask.owner.is_valid())
                    it = refinement_content_hashes.erase(it);
                else
                    ++it;
            }
        }
        void refine_learned_depth(std::vector<CachedView*>& accepted, Snapshot& state, const DepthStepRequest& request,
                                  DepthStepDiagnostics& diag, bool finishing_drain, double source_time, std::stop_token stop,
                                  const std::function<void()>& ping = {}) {
            using Clock = std::chrono::steady_clock;
            const auto pass_began = Clock::now();
            const bool large_final = finishing_drain && accepted.size() >= 250;
            const auto final_deadline = pass_began + std::chrono::seconds(12);
            const auto initial_lookups = decoded_rgb_lru_clock;
            const auto initial_misses = decoded_rgb_misses;
            double selection_seconds = 0, rgb_seconds = 0, merge_seconds = 0;
            size_t budget_skips = 0, source_hits = 0, source_loads = 0;
            if (!refinement_content_hashes.empty() && (finishing_drain || request.drain || (diag.map_version & 7u) == 0u))
                prune_refinement_content_hashes(state);
            const auto view_rgb_path = [](const CachedView& view) -> std::filesystem::path {
                if (!view.camera.depth_fusion_image_path.empty())
                    return view.camera.depth_fusion_image_path;
                if (view.camera.depth_rectified)
                    return view.camera.depth_image_path;
                return {};
            };
            const auto view_has_refinable_rgb = [&view_rgb_path](const CachedView& view) -> bool {
                if (view.width <= 0 || view.height <= 0 || !(view.fx > 0) || !(view.fy > 0) ||
                    !std::isfinite(view.fx) || !std::isfinite(view.fy) ||
                    !std::isfinite(view.cx) || !std::isfinite(view.cy))
                    return false;
                if (view.rgb.is_valid())
                    return true;
                if (!view_rgb_path(view).empty())
                    return true;
                return view.rgb_compressed && view.rgb_uncompressed_bytes &&
                       view.rgb_compressed_width == view.width && view.rgb_compressed_height == view.height;
            };
            const auto view_compressed_hash = [](const CachedView& view) -> uint64_t {
                if (view.rgb_hash != 0)
                    return view.rgb_hash;
                if (view.rgb_compressed)
                    return mix64(bytes_hash(view.rgb_compressed->data(), view.rgb_compressed->size()) ^
                                 mix64(view.rgb_uncompressed_bytes));
                return 0;
            };
            const auto source_for = [this, &view_rgb_path, &view_compressed_hash](const CachedView& view) {
                auto rgb = view.rgb;
                const bool resident = rgb.is_valid();
                const auto path = view_rgb_path(view);
                bool from_compressed = false;
                if (!rgb.is_valid() && !path.empty()) {
                    int width = 0, height = 0;
                    rgb = load_cached_rgb_path(view.id, path, width, height);
                    if (width != view.width || height != view.height)
                        throw std::runtime_error("Refinement RGB dimensions differ from depth view");
                } else if (!rgb.is_valid() && view.rgb_compressed && view.rgb_uncompressed_bytes &&
                           view.rgb_compressed_width == view.width && view.rgb_compressed_height == view.height) {
                    rgb = Tensor::empty_unpinned({size_t(view.height), size_t(view.width), 3}, DataType::UInt8);
                    const size_t written = ZSTD_decompress(rgb.data_ptr(), view.rgb_uncompressed_bytes,
                                                           view.rgb_compressed->data(), view.rgb_compressed->size());
                    if (ZSTD_isError(written) || written != view.rgb_uncompressed_bytes)
                        throw std::runtime_error("Refinement compressed RGB decode failed");
                    from_compressed = true;
                }
                auto& content = refinement_content_hashes[view.id];
                if (!resident)
                    content.view_rgb = {};
                const uint64_t hash = resident
                                          ? hash_resident_tensor(view.rgb, content.view_rgb)
                                          : (!path.empty() && rgb.is_valid()
                                                 ? file_path_identity_hash(path, view.width, view.height)
                                                 : (from_compressed
                                                        ? view_compressed_hash(view)
                                                        : (rgb.is_valid() ? tensor_content_hash(rgb) : uint64_t(0))));
                LearnedDepthRefineSource source{std::move(rgb), view.width, view.height, float(view.fx), float(view.fy),
                                                float(view.cx), float(view.cy), glm::mat3(view.camera.rotation), glm::vec3(view.camera.center),
                                                view.id, view.camera.timestamp, view.camera.lens_index, view.rgb_revision, hash};
                attach_refinement_exposure_mask(source, view.camera.depth_valid_mask, view.width, view.height, &content.mask,
                                                !view.camera.depth_rectified, true);
                return source;
            };
            const auto source_for_camera = [this](const CameraSample& camera) {
                auto rgb = camera.image_rgb;
                const bool resident = rgb.is_valid();
                const auto& disk_path = !camera.depth_image_path.empty() ? camera.depth_image_path : camera.image_path;
                if (!rgb.is_valid() && !disk_path.empty()) {
                    int width = 0, height = 0;
                    rgb = load_cached_rgb_path(camera.id, disk_path, width, height);
                }
                if (!rgb.is_valid() || rgb.ndim() != 3)
                    return LearnedDepthRefineSource{};
                const int width = int(rgb.shape()[1]), height = int(rgb.shape()[0]);
                auto& content = refinement_content_hashes[camera.id];
                if (!resident)
                    content.image = {};
                const uint64_t hash = resident
                                          ? hash_resident_tensor(camera.image_rgb, content.image)
                                          : (!disk_path.empty()
                                                 ? file_path_identity_hash(disk_path, width, height)
                                                 : tensor_content_hash(rgb));
                LearnedDepthRefineSource source{std::move(rgb), width, height,
                                                float(camera.fx), float(camera.fy), float(camera.cx), float(camera.cy),
                                                glm::mat3(camera.rotation), glm::vec3(camera.center), camera.id, camera.timestamp,
                                                camera.lens_index, 0, hash};
                attach_refinement_exposure_mask(source, camera.depth_valid_mask, width, height, &content.mask);
                return source;
            };
            const auto usable_cpu_rgb = [](const Tensor& rgb) {
                return rgb.is_valid() && rgb.device() == Device::CPU && rgb.dtype() == DataType::UInt8 &&
                       rgb.is_contiguous() && rgb.ndim() == 3 && rgb.shape()[2] == 3 && rgb.shape()[0] > 0 &&
                       rgb.shape()[1] > 0;
            };
            const auto usable_source_rgb = [&](const LearnedDepthRefineSource& source) {
                return usable_cpu_rgb(source.rgb) && int(source.rgb.shape()[1]) == source.width &&
                       int(source.rgb.shape()[0]) == source.height && source.width > 0 && source.height > 0;
            };
            const auto geometry_dims_for_camera = [&](const CameraSample& camera, int& width, int& height) {
                if (camera.image_rgb.is_valid()) {
                    if (!usable_cpu_rgb(camera.image_rgb))
                        return false;
                    width = int(camera.image_rgb.shape()[1]);
                    height = int(camera.image_rgb.shape()[0]);
                    return true;
                }
                const auto& disk_path = !camera.depth_image_path.empty() ? camera.depth_image_path : camera.image_path;
                if (disk_path.empty())
                    return false;
                if (camera.image_width > 0 && camera.image_height > 0) {
                    width = camera.image_width;
                    height = camera.image_height;
                    return true;
                }
                if (const auto cached = camera_dims_cache.find(camera.id); cached != camera_dims_cache.end()) {
                    width = cached->second.first;
                    height = cached->second.second;
                    return true;
                }
                const auto info = core::get_image_info(disk_path);
                const int file_width = std::get<0>(info), file_height = std::get<1>(info);
                if (file_width <= 0 || file_height <= 0)
                    return false;
                camera_dims_cache[camera.id] = {file_width, file_height};
                width = file_width;
                height = file_height;
                return true;
            };
            const auto geometry_for_camera = [this](const CameraSample& camera, int width, int height) {
                auto& content = refinement_content_hashes[camera.id];
                const auto& disk_path = !camera.depth_image_path.empty() ? camera.depth_image_path : camera.image_path;
                const uint64_t rgb_hash = camera.image_rgb.is_valid()
                                              ? hash_resident_tensor(camera.image_rgb, content.image)
                                              : (!disk_path.empty()
                                                     ? file_path_identity_hash(disk_path, width, height)
                                                     : uint64_t(0));
                LearnedDepthRefineSource source{{},
                                                width,
                                                height,
                                                float(camera.fx),
                                                float(camera.fy),
                                                float(camera.cx),
                                                float(camera.cy),
                                                glm::mat3(camera.rotation),
                                                glm::vec3(camera.center),
                                                camera.id,
                                                camera.timestamp,
                                                camera.lens_index,
                                                0,
                                                rgb_hash};
                attach_refinement_exposure_mask(source, camera.depth_valid_mask, width, height, &content.mask);
                source.valid_mask = {};
                return source;
            };
            const auto geometry_for_view = [this, &view_rgb_path, &view_compressed_hash](const CachedView& view) {
                auto& content = refinement_content_hashes[view.id];
                const auto path = view_rgb_path(view);
                const uint64_t rgb_hash = view.rgb.is_valid()
                                              ? hash_resident_tensor(view.rgb, content.view_rgb)
                                              : (!path.empty()
                                                     ? file_path_identity_hash(path, view.width, view.height)
                                                     : view_compressed_hash(view));
                LearnedDepthRefineSource source{{},
                                                view.width,
                                                view.height,
                                                float(view.fx),
                                                float(view.fy),
                                                float(view.cx),
                                                float(view.cy),
                                                glm::mat3(view.camera.rotation),
                                                glm::vec3(view.camera.center),
                                                view.id,
                                                view.camera.timestamp,
                                                view.camera.lens_index,
                                                view.rgb_revision,
                                                rgb_hash};
                attach_refinement_exposure_mask(source, view.camera.depth_valid_mask, view.width, view.height, &content.mask,
                                                !view.camera.depth_rectified, false);
                source.valid_mask = {};
                return source;
            };
            std::unordered_map<uint32_t, CameraSample> pool_cameras;
            std::unordered_map<uint32_t, const CachedView*> mono_pool_views;
            std::unordered_map<uint32_t, LearnedDepthRefineSource> camera_sources;
            std::vector<uint32_t> catalog_ids;
            std::unordered_set<uint32_t> camera_rgb_ready;
            std::vector<uint32_t> source_rgb_lru;
            std::unordered_set<uint32_t> camera_unusable;
            std::unordered_set<uint32_t> required_sources;
            for (const auto& [id, view] : cache) {
                if (!view.learned_refinement_initial_done || view.learned_refinement_attempted)
                    for (const auto& source : view.learned_refinement_dependencies)
                        required_sources.insert(source.id);
                for (const auto& source : view.learned_refinement_sources)
                    required_sources.insert(source.keyframe_id);
                if (view.learned_refinement_reference.keyframe_id != UINT32_MAX)
                    required_sources.insert(view.learned_refinement_reference.keyframe_id);
                for (uint32_t pending : view.learned_refinement_pending_sources)
                    required_sources.insert(pending);
            }
            const double refine_span = scene_span_of(accepted);
            const double spatial_revisit_radius =
                (std::isfinite(refine_span) && refine_span > 0.0) ? std::max(refine_span * 0.35, 1.0) : 0.0;
            std::vector<double> accepted_reference_times;
            accepted_reference_times.reserve(accepted.size());
            for (const auto* view : accepted) {
                if (!view)
                    continue;
                const double reference_time = std::isfinite(view->camera.timestamp) ? view->camera.timestamp : view->timestamp;
                if (std::isfinite(reference_time))
                    accepted_reference_times.push_back(reference_time);
            }
            const auto in_probe_union = [&](const CameraSample& camera) {
                if (required_sources.contains(camera.id))
                    return true;
                if (!std::isfinite(camera.timestamp))
                    return false;
                if (camera.timestamp >= source_time - 30.0)
                    return true;
                for (double reference_time : accepted_reference_times)
                    if (std::abs(camera.timestamp - reference_time) <= 30.0)
                        return true;
                if ((finishing_drain || request.drain) && spatial_revisit_radius > 0.0) {
                    for (const auto* view : accepted) {
                        if (!view)
                            continue;
                        if (glm::length(camera.center - view->camera.center) <= spatial_revisit_radius &&
                            glm::dot(camera.rotation[2], view->camera.rotation[2]) >= 0.25)
                            return true;
                    }
                }
                return false;
            };
            bool catalog_built = false;
            const auto ensure_catalog = [&] {
                if (catalog_built)
                    return;
                catalog_built = true;
                for (const auto& camera : depthCameraSamples(state)) {
                    if (camera.id == UINT32_MAX || !std::isfinite(camera.timestamp))
                        continue;
                    if (!camera.depth_rectified ||
                        ((!camera.image_rgb.is_valid() && camera.depth_image_path.empty() && camera.image_path.empty()) || !(camera.fx > 0) || !(camera.fy > 0) ||
                         !std::isfinite(camera.fx) || !std::isfinite(camera.fy) || !std::isfinite(camera.cx) || !std::isfinite(camera.cy)))
                        continue;
                    bool valid_pose = std::abs(glm::determinant(camera.rotation) - 1) <= 1e-3;
                    for (int column = 0; column < 3; ++column) {
                        valid_pose = valid_pose && std::isfinite(camera.center[column]);
                        for (int row = 0; row < 3; ++row)
                            valid_pose = valid_pose && std::isfinite(camera.rotation[column][row]);
                    }
                    if (!valid_pose)
                        continue;
                    pool_cameras.emplace(camera.id, camera);
                    if (!in_probe_union(camera))
                        continue;
                    int width = 0, height = 0;
                    if (!geometry_dims_for_camera(camera, width, height))
                        continue;
                    camera_sources.emplace(camera.id, geometry_for_camera(camera, width, height));
                    catalog_ids.push_back(camera.id);
                }
                if (finishing_drain || request.drain) {
                    for (const auto* view : accepted) {
                        if (!view || view->camera.depth_rectified || view->id == UINT32_MAX ||
                            pool_cameras.contains(view->id) || !view_has_refinable_rgb(*view))
                            continue;
                        bool valid_pose = std::abs(glm::determinant(view->camera.rotation) - 1) <= 1e-3;
                        for (int column = 0; column < 3; ++column) {
                            valid_pose = valid_pose && std::isfinite(view->camera.center[column]);
                            for (int row = 0; row < 3; ++row)
                                valid_pose = valid_pose && std::isfinite(view->camera.rotation[column][row]);
                        }
                        if (!valid_pose)
                            continue;
                        pool_cameras.emplace(view->id, view->camera);
                        mono_pool_views.emplace(view->id, view);
                        camera_sources.emplace(view->id, geometry_for_view(*view));
                        catalog_ids.push_back(view->id);
                    }
                }
            };
            const auto materialize_camera = [&](uint32_t id) {
                ensure_catalog();
                if (camera_unusable.contains(id))
                    return false;
                if (camera_rgb_ready.contains(id)) {
                    ++source_hits;
                    std::erase(source_rgb_lru, id);
                    source_rgb_lru.push_back(id);
                    return true;
                }
                ++source_loads;
                LearnedDepthRefineSource loaded;
                if (const auto mono_it = mono_pool_views.find(id); mono_it != mono_pool_views.end()) {
                    loaded = source_for(*mono_it->second);
                } else {
                    const auto camera = pool_cameras.find(id);
                    if (camera == pool_cameras.end()) {
                        camera_unusable.insert(id);
                        return false;
                    }
                    loaded = source_for_camera(camera->second);
                }
                if (!usable_source_rgb(loaded)) {
                    camera_unusable.insert(id);
                    return false;
                }
                if (const auto geometry = camera_sources.find(id); geometry != camera_sources.end() &&
                                                                   (loaded.width != geometry->second.width || loaded.height != geometry->second.height)) {
                    camera_unusable.insert(id);
                    return false;
                }
                camera_sources[id] = std::move(loaded);
                camera_rgb_ready.insert(id);
                // Bound decoded rig faces too. Keep geometry and image identity
                // in the catalog so eviction cannot change candidate selection.
                source_rgb_lru.push_back(id);
                constexpr size_t kMaxMaterializedSources = 24;
                if (source_rgb_lru.size() > kMaxMaterializedSources) {
                    const auto oldest = source_rgb_lru.front();
                    source_rgb_lru.erase(source_rgb_lru.begin());
                    auto& source = camera_sources.at(oldest);
                    source.rgb = {};
                    source.valid_mask = {};
                    camera_rgb_ready.erase(oldest);
                }
                return true;
            };
            const auto in_candidate_window = [&](const CameraSample& camera, const LearnedDepthRefineSource& ref_geom) {
                if (required_sources.contains(camera.id))
                    return true;
                if (std::isfinite(camera.timestamp) && camera.timestamp >= source_time - 30.0)
                    return true;
                if (std::isfinite(camera.timestamp) && std::isfinite(ref_geom.timestamp) &&
                    std::abs(camera.timestamp - ref_geom.timestamp) <= 30.0)
                    return true;
                if ((finishing_drain || request.drain) && spatial_revisit_radius > 0.0 &&
                    glm::length(glm::vec3(camera.center) - ref_geom.center) <= float(spatial_revisit_radius) &&
                    glm::dot(glm::vec3(camera.rotation[2]), ref_geom.rotation[2]) >= 0.25f)
                    return true;
                if ((finishing_drain || request.drain) && !camera.depth_rectified &&
                    glm::dot(glm::vec3(camera.rotation[2]), ref_geom.rotation[2]) >= 0.20f)
                    return true;
                return false;
            };
            const auto build_windowed_pool = [&](const LearnedDepthRefineSource& ref_geom) {
                ensure_catalog();
                std::vector<LearnedDepthRefineSource> pool;
                pool.reserve(catalog_ids.size());
                for (uint32_t id : catalog_ids) {
                    if (camera_unusable.contains(id))
                        continue;
                    const auto camera = pool_cameras.find(id);
                    if (camera == pool_cameras.end() || !in_candidate_window(camera->second, ref_geom))
                        continue;
                    const auto& source = camera_sources.at(id);
                    if (source.width == ref_geom.width && source.height == ref_geom.height)
                        pool.push_back(source);
                }
                return pool;
            };
            for (auto& [id, view] : cache) {
                const void* identity = view.rgb.is_valid() ? view.rgb.data_ptr() : nullptr;
                auto& content = refinement_content_hashes[id];
                const bool rgb_changed = identity != view.rgb_identity;
                if (rgb_changed) {
                    view.rgb_identity = identity;
                    ++view.rgb_revision;
                }
                if (request.learned_depth_refinement && (view.camera.depth_rectified || finishing_drain || request.drain) &&
                    view.rgb.is_valid() && (finishing_drain || request.drain || rgb_changed || view.rgb_hash == 0))
                    view.rgb_hash = hash_resident_tensor(view.rgb, content.view_rgb);
            }
            const auto refine_began = std::chrono::steady_clock::now();
            bool extra_call_issued = false;
            size_t live_refined_this_step = 0;
            std::vector<CachedView*> order(accepted.begin(), accepted.end());
            if (large_final) {
                // Spend the final pass on unrefined views first. Rank by median
                // relative anchor error after graph scaling, with unsupported
                // views first and stable camera order for equal errors.
                std::unordered_map<const CachedView*, float> errors;
                errors.reserve(order.size());
                for (const auto* view : order) {
                    const auto& pairs = view->held_out.empty() ? view->fit_pairs : view->held_out;
                    std::vector<float> residuals;
                    residuals.reserve(pairs.size());
                    for (const auto& pair : pairs) {
                        const double z = pair.x * view->fused_scale;
                        if (z > 0 && std::isfinite(z) && pair.y > 0 && std::isfinite(pair.y))
                            residuals.push_back(float(std::abs(z - pair.y) / pair.y));
                    }
                    errors.emplace(view, quantile(std::move(residuals), 0.5));
                }
                std::ranges::stable_sort(order, {}, [&](const CachedView* v) {
                    return std::pair{v->learned_refinement_depth.is_valid(), -errors.at(v)};
                });
            } else if (finishing_drain || request.drain) {
                std::ranges::stable_sort(order, {}, [](const CachedView* v) {
                    return v->learned_refinement_depth.is_valid();
                });
            }
            size_t mvs_pass_index = 0;
            for (auto* view : order) {
                ++mvs_pass_index;
                if (stop.stop_requested())
                    return;
                // Each reference is visited once in the final pass. Fusion still
                // needs the seed, confidence and camera dependencies, but never
                // revisits the per-pixel witnesses or the previous revision.
                struct ReleaseFinalScratch {
                    CachedView* view;
                    ~ReleaseFinalScratch() {
                        if (!view)
                            return;
                        view->release_diagnostic_refinement_witnesses();
                        std::vector<float>().swap(view->learned_refinement_revision_depth);
                        view->learned_refinement_depth = {};
                        view->learned_refinement_selection_cache = {};
                    }
                } release{finishing_drain ? view : nullptr};
                LearnedDepthRefinementDiagnostics record;
                record.keyframe_id = view->id;
                record.source_time = source_time;
                record.map_version = diag.map_version;
                const bool mono_drain_refinable = !view->camera.depth_rectified && (finishing_drain || request.drain);
                if ((!view->camera.depth_rectified && !mono_drain_refinable) || !view_has_refinable_rgb(*view)) {
                    record.reason = (view->camera.depth_rectified || mono_drain_refinable) ? "missing_rgb" : "not_rectified";
                    diag.learned_depth_refinement.push_back(std::move(record));
                    continue;
                }
                if (!finishing_drain && !request.drain && view->learned_refinement_initial_done &&
                    view->learned_refinement_seed_affine_revision == view->affine_revision &&
                    std::abs(view->learned_refinement_graph_scale - view->fused_scale) <=
                        1e-4 * std::max(1.0, std::abs(view->fused_scale))) {
                    if (view->learned_refinement_restore && view->learned_refinement_depth.is_valid()) {
                        revise_input(*view);
                        view->accepted_depth.assign(view->learned_refinement_depth.ptr<float>(),
                                                    view->learned_refinement_depth.ptr<float>() +
                                                        view->learned_refinement_depth.numel());
                        view->learned_refinement_restore = false;
                    }
                    record.validation_revision = view->learned_refinement_validation_revision;
                    record.reason = "live_extra_deferred_to_drain";
                    ++diag.learned_depth_refinement_skipped;
                    diag.learned_depth_refinement.push_back(std::move(record));
                    continue;
                }
                if (!finishing_drain && !request.drain && !view->learned_refinement_initial_done &&
                    std::isfinite(source_time) && std::isfinite(view->timestamp) &&
                    source_time - view->timestamp < 4.0) {
                    record.reason = "awaiting_bracketing_sources";
                    ++diag.learned_depth_refinement_skipped;
                    diag.learned_depth_refinement.push_back(std::move(record));
                    continue;
                }
                if (!finishing_drain && !request.drain && live_refined_this_step >= 1 &&
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - refine_began).count() > 0.35) {
                    record.validation_revision = view->learned_refinement_validation_revision;
                    record.reason = "live_refinement_budget_reached";
                    ++diag.learned_depth_refinement_skipped;
                    diag.learned_depth_refinement.push_back(std::move(record));
                    continue;
                }
                view->restore_evicted_affine_depth();
                const double scale = view->affine_scale * view->fused_scale, shift = view->affine_shift * view->fused_scale;
                auto aligned = view->affine_depth;
                for (auto& z : aligned)
                    if (z > 0)
                        z = float(z * view->fused_scale);
                const auto change = learnedDepthRefineSeedChange(view->learned_refinement_revision_depth, view->learned_refinement_seed,
                                                                 aligned, view->width, view->height);
                const auto ref_geom = geometry_for_view(*view);
                const bool rescale_in_place =
                    !finishing_drain && !request.drain && view->learned_refinement_seed_valid &&
                    view->learned_refinement_initial_done && view->learned_refinement_depth.is_valid() &&
                    change.changed && change.pure_scale &&
                    view->learned_refinement_scale > 0 && std::isfinite(scale) && scale > 0 &&
                    std::abs(scale / view->learned_refinement_scale - 1.0) < 0.05;
                if (rescale_in_place) {
                    const float ratio = float(scale / view->learned_refinement_scale);
                    view->learned_refinement_seed = aligned;
                    view->learned_refinement_revision_depth = aligned;
                    view->learned_refinement_seed_affine_revision = view->affine_revision;
                    auto* refined_ptr = view->learned_refinement_depth.ptr<float>();
                    const size_t refined_n = view->learned_refinement_depth.numel();
                    for (size_t px = 0; px < refined_n; ++px)
                        if (std::isfinite(refined_ptr[px]) && refined_ptr[px] > 0)
                            refined_ptr[px] *= ratio;
                    view->accepted_depth.assign(refined_ptr, refined_ptr + refined_n);
                    view->learned_refinement_scale = scale;
                    view->learned_refinement_shift = shift;
                    view->learned_refinement_graph_scale = view->fused_scale;
                    view->learned_refinement_restore = false;
                    record.rescaled = true;
                    ++diag.learned_depth_refinement_rescales;
                }
                // Multi-view refined depth in supported pixels depends on camera poses and images,
                // not on the seed affine. When the reference geometry is unchanged and only the
                // affine/graph seed updated, re-seat in O(pixels) instead of wiping refined pixels.
                const float ref_median = std::max(0.5f, view->learned_refinement_selection_cache.median);
                const bool reseat_in_place =
                    !rescale_in_place && view->learned_refinement_seed_valid &&
                    view->learned_refinement_initial_done && view->learned_refinement_depth.is_valid() &&
                    (change.revise || change.changed) &&
                    view->learned_refinement_witnesses.size() == aligned.size() &&
                    view->learned_refinement_depth.numel() == aligned.size() &&
                    view->learned_refinement_confidence.is_valid() &&
                    view->learned_refinement_confidence.numel() == aligned.size() &&
                    learnedDepthRefineCameraMatches(view->learned_refinement_reference, ref_geom, ref_median);
                if (reseat_in_place) {
                    view->learned_refinement_seed = aligned;
                    view->learned_refinement_revision_depth = aligned;
                    view->learned_refinement_seed_affine_revision = view->affine_revision;
                    view->learned_refinement_scale = scale;
                    view->learned_refinement_shift = shift;
                    view->learned_refinement_graph_scale = view->fused_scale;
                    auto* refined_ptr = view->learned_refinement_depth.ptr<float>();
                    auto* conf_ptr = view->learned_refinement_confidence.ptr<float>();
                    const size_t pixels = aligned.size();
                    if (view->accepted_depth.size() != pixels)
                        view->accepted_depth = aligned;
                    bool field_changed = false;
                    bool witness_dropped = false;
                    const float reseat_lo = 0.72f;
                    const float reseat_hi = 1.38f;
                    for (size_t px = 0; px < pixels; ++px) {
                        const float z_seed = aligned[px];
                        auto& w = view->learned_refinement_witnesses[px];
                        if (w.first != UINT32_MAX) {
                            const float z_ref = refined_ptr[px];
                            if (std::isfinite(z_seed) && z_seed > 0.f && std::isfinite(z_ref) && z_ref > 0.f &&
                                z_ref >= reseat_lo * z_seed && z_ref <= reseat_hi * z_seed) {
                                if (view->accepted_depth[px] != z_ref) {
                                    view->accepted_depth[px] = z_ref;
                                    field_changed = true;
                                }
                                continue;
                            }
                            w = {};
                            conf_ptr[px] = 0.f;
                            witness_dropped = true;
                        }
                        if (refined_ptr[px] != z_seed || view->accepted_depth[px] != z_seed) {
                            refined_ptr[px] = z_seed;
                            view->accepted_depth[px] = z_seed;
                            field_changed = true;
                        }
                    }
                    if (witness_dropped) {
                        view->learned_refinement_reference_counts =
                            refinement_reference_counts(view->learned_refinement_witnesses);
                        std::erase_if(view->learned_refinement_sources, [&](const auto& src) {
                            return !view->learned_refinement_reference_counts.contains(src.keyframe_id);
                        });
                        std::erase_if(view->learned_refinement_dependencies, [&](const auto& dep) {
                            return !view->learned_refinement_reference_counts.contains(dep.id);
                        });
                    }
                    if (field_changed)
                        revise_input(*view);
                    view->learned_refinement_restore = false;
                    record.rescaled = true;
                    ++diag.learned_depth_refinement_rescales;
                }
                // Keep the normal owner alive across any accepted-payload reset.
                // Once out of time, only seed and witness maintenance remain.
                const bool past_deadline = large_final && Clock::now() >= final_deadline;
                const auto seed_normal = past_deadline ? Tensor{} : read_normal(*view);
                const bool replace_seed =
                    !rescale_in_place && !reseat_in_place && (!view->learned_refinement_seed_valid || change.revise || change.changed);
                if (replace_seed) {
                    view->learned_refinement_seed_reason = !view->learned_refinement_seed_valid ? "initial_seed" : change.revise   ? "accepted_field_or_domain_change"
                                                                                                               : change.pure_scale ? "seed_scale_requires_image_revalidation"
                                                                                                                                   : "nonproportional_field_change";
                    if (view->learned_refinement_seed_valid && change.revise)
                        ++diag.learned_depth_refinement_seed_changes;
                    if (!view->learned_refinement_seed_valid || change.revise) {
                        ++view->learned_refinement_seed_revision;
                        if (!finishing_drain)
                            view->learned_refinement_revision_depth = aligned;
                    } else {
                        record.revision_suppressed = true;
                        ++diag.learned_depth_refinement_suppressed_revisions;
                    }
                    ++view->learned_refinement_validation_revision;
                    view->learned_refinement_seed = aligned;
                    view->learned_refinement_seed_affine_revision = view->affine_revision;
                    view->accepted_depth = aligned;
                    view->learned_refinement_scale = scale;
                    view->learned_refinement_shift = shift;
                    view->learned_refinement_graph_scale = view->fused_scale;
                    view->learned_refinement_seed_valid = true;
                    view->learned_refinement_attempted = false;
                    view->learned_refinement_initial_done = false;
                    view->learned_refinement_checks = 0;
                    view->learned_refinement_depth = {};
                    view->learned_refinement_confidence = Tensor::zeros({size_t(view->height), size_t(view->width)}, Device::CPU);
                    revise_input(*view);
                    view->learned_refinement_sources.clear();
                    view->learned_refinement_dependencies.clear();
                    view->learned_refinement_selection_cache = {};
                    view->learned_refinement_witnesses.clear();
                    view->learned_refinement_reference_counts.clear();
                    view->learned_refinement_seen_sources.clear();
                    view->learned_refinement_pending_sources.clear();
                    view->learned_refinement_restore = false;
                }
                record.seed_revision = view->learned_refinement_seed_revision;
                record.seed_reason = view->learned_refinement_seed_reason;
                if (!past_deadline &&
                    (!seed_normal.is_valid() || seed_normal.device() != Device::CPU ||
                     seed_normal.dtype() != DataType::Float32 || seed_normal.numel() != view->learned_refinement_seed.size() * 3)) {
                    record.reason = "missing_seed_normal";
                    diag.learned_depth_refinement.push_back(std::move(record));
                    continue;
                }
                if (view->learned_refinement_restore && view->learned_refinement_depth.is_valid()) {
                    revise_input(*view);
                    view->accepted_depth.assign(view->learned_refinement_depth.ptr<float>(),
                                                view->learned_refinement_depth.ptr<float>() + view->learned_refinement_depth.numel());
                    view->learned_refinement_restore = false;
                }
                if (view->learned_refinement_initial_done && !finishing_drain && !request.drain) {
                    record.validation_revision = view->learned_refinement_validation_revision;
                    record.reason = "live_extra_deferred_to_drain";
                    ++diag.learned_depth_refinement_skipped;
                    diag.learned_depth_refinement.push_back(std::move(record));
                    continue;
                }
                const double refine_elapsed =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - refine_began).count();
                if (!finishing_drain && !request.drain && live_refined_this_step >= 1 && refine_elapsed > 0.35) {
                    record.validation_revision = view->learned_refinement_validation_revision;
                    record.reason = "live_refinement_budget_reached";
                    ++diag.learned_depth_refinement_skipped;
                    diag.learned_depth_refinement.push_back(std::move(record));
                    continue;
                }
                const double drain_refine_budget =
                    view->learned_refinement_initial_done ? 12.0 : 45.0;
                if (!large_final && (finishing_drain || request.drain) && refine_elapsed > drain_refine_budget) {
                    record.validation_revision = view->learned_refinement_validation_revision;
                    record.reason = "drain_refinement_budget_reached";
                    ++diag.learned_depth_refinement_skipped;
                    diag.learned_depth_refinement.push_back(std::move(record));
                    continue;
                }
                if (!view->learned_refinement_sources.empty() && (finishing_drain || request.drain)) {
                    // Check witness geometry and O(1) image identity hashes BEFORE decoding any JPEGs.
                    ensure_catalog();
                    const float median = view->learned_refinement_selection_cache.median;
                    bool poses_match = learnedDepthRefineCameraMatches(view->learned_refinement_reference, ref_geom, median) &&
                                       refinement_geometry_identical(view->learned_refinement_reference, ref_geom);
                    bool images_match = learnedDepthRefineImageMatches(view->learned_refinement_reference, ref_geom);
                    std::unordered_set<uint32_t> invalid_sources;
                    const bool reference_matches = poses_match && images_match;
                    for (const auto& witness : view->learned_refinement_sources) {
                        const LearnedDepthRefineSource* current = nullptr;
                        if (const auto it = camera_sources.find(witness.keyframe_id);
                            it != camera_sources.end() && !camera_unusable.contains(witness.keyframe_id))
                            current = &it->second;
                        const bool pose_matches = current && refinement_geometry_identical(witness, *current) &&
                                                  learnedDepthRefineCameraMatches(witness, *current, median) &&
                                                  learnedDepthRefineRelativeCameraMatches(view->learned_refinement_reference, witness, ref_geom, *current, median);
                        const bool image_matches = current && learnedDepthRefineImageMatches(witness, *current);
                        if (!reference_matches || !pose_matches || !image_matches)
                            invalid_sources.insert(witness.keyframe_id);
                        poses_match = poses_match && pose_matches;
                        images_match = images_match && image_matches;
                    }
                    if (!invalid_sources.empty()) {
                        std::unordered_set<uint32_t> pending(view->learned_refinement_pending_sources.begin(),
                                                             view->learned_refinement_pending_sources.end());
                        for (const auto& source : view->learned_refinement_sources)
                            pending.insert(source.keyframe_id);
                        for (const auto& seen : view->learned_refinement_seen_sources)
                            pending.insert(seen.keyframe_id);
                        std::vector<uint32_t> staged_pending(pending.begin(), pending.end());
                        if (invalidate_refinement_pixels(*view, invalid_sources))
                            revise_input(*view);
                        std::swap(view->learned_refinement_pending_sources, staged_pending);
                        view->learned_refinement_attempted = false;
                        view->learned_refinement_initial_done = false;
                        ++view->learned_refinement_validation_revision;
                        ++diag.learned_depth_refinement_witness_changes;
                        record.witness_invalidated = true;
                        record.seed_reason = poses_match ? "image_witness_changed" : "camera_witness_changed";
                    }
                }
                record.validation_revision = view->learned_refinement_validation_revision;
                const auto same_physical = [](const LearnedDepthRefineSource& a, const LearnedDepthRefineSource& b) {
                    return a.keyframe_id == b.keyframe_id || (std::isfinite(a.timestamp) && std::isfinite(b.timestamp) &&
                                                              a.timestamp == b.timestamp && a.lens_index == b.lens_index);
                };
                const auto seen_source = [&](const LearnedDepthRefineSource& source) {
                    return std::any_of(view->learned_refinement_seen_sources.begin(), view->learned_refinement_seen_sources.end(),
                                       [&](const auto& seen) { return same_physical(source, seen); });
                };
                const float weakest = view->learned_refinement_selection.sources.empty()
                                          ? -std::numeric_limits<float>::infinity()
                                          : std::min_element(view->learned_refinement_selection.sources.begin(), view->learned_refinement_selection.sources.end(),
                                                             [](const auto& a, const auto& b) { return a.score < b.score; })
                                                ->score;
                const bool within_horizon = source_time >= view->timestamp && source_time - view->timestamp <= 4.0;
                std::vector<LearnedDepthRefineSelection> selection;
                std::vector<LearnedDepthRefineSource> pool;
                std::vector<LearnedDepthRefineSource> sources;
                bool skip_view = false;
                for (;;) {
                    // Always validate retained witnesses above. Bound new
                    // searches, including retries after an unusable source.
                    if (large_final && Clock::now() >= final_deadline) {
                        record.reason = "drain_refinement_budget_reached";
                        ++budget_skips;
                        ++diag.learned_depth_refinement_skipped;
                        diag.learned_depth_refinement.push_back(std::move(record));
                        skip_view = true;
                        break;
                    }
                    const auto selection_began = Clock::now();
                    pool = build_windowed_pool(ref_geom);
                    // The optional physical-image diagnostics scan the pool
                    // quadratically. Only the selected sources are consumed here.
                    const int refine_max_sources = request.learned_depth_refinement_sources;
                    selection = selectLearnedDepthSources(ref_geom, view->learned_refinement_seed, pool, nullptr,
                                                          &view->learned_refinement_selection_cache, refine_max_sources,
                                                          request.learned_depth_refinement_diverse);
                    selection_seconds += std::chrono::duration<double>(Clock::now() - selection_began).count();
                    sources.clear();
                    record.sources.clear();
                    for (const auto& candidate : selection) {
                        const auto& source = pool[candidate.source_index];
                        sources.push_back(source);
                        record.sources.push_back({source.keyframe_id, source.timestamp, source.lens_index, candidate.baseline,
                                                  candidate.baseline_fraction, candidate.overlap, candidate.score});
                    }
                    record.source_count = sources.size();
                    const bool allow_drain_refresh = finishing_drain && view->learned_refinement_extra_calls == 0;
                    const bool new_better_source = view->learned_refinement_initial_done && (within_horizon || allow_drain_refresh) &&
                                                   std::any_of(selection.begin(), selection.end(), [&](const auto& candidate) {
                                                       const auto& src = pool[candidate.source_index];
                                                       const bool cross_pass = allow_drain_refresh &&
                                                                               std::isfinite(src.timestamp) && std::isfinite(ref_geom.timestamp) &&
                                                                               std::abs(src.timestamp - ref_geom.timestamp) > 8.0;
                                                       return (candidate.score > weakest || cross_pass) && !seen_source(src);
                                                   });
                    const bool witness_refresh = record.witness_invalidated;
                    const bool extra_trigger = new_better_source || witness_refresh;
                    if (sources.size() < 2) {
                        record.reason = "fewer_than_two_scored_sources";
                        diag.learned_depth_refinement.push_back(std::move(record));
                        skip_view = true;
                        break;
                    }
                    if (view->learned_refinement_initial_done && !extra_trigger) {
                        record.reason = "no_new_better_source";
                        ++diag.learned_depth_refinement_skipped;
                        diag.learned_depth_refinement.push_back(std::move(record));
                        skip_view = true;
                        break;
                    }
                    if (view->learned_refinement_initial_done && extra_trigger && extra_call_issued && !finishing_drain) {
                        record.reason = "coalesced_source_arrival";
                        ++diag.learned_depth_refinement_skipped;
                        diag.learned_depth_refinement.push_back(std::move(record));
                        skip_view = true;
                        break;
                    }
                    if (view->learned_refinement_initial_done && view->learned_refinement_extra_calls >= 2) {
                        record.reason = "lifetime_extra_call_cap";
                        ++diag.learned_depth_refinement_skipped;
                        diag.learned_depth_refinement.push_back(std::move(record));
                        skip_view = true;
                        break;
                    }
                    if (view->learned_refinement_initial_done && !within_horizon && !allow_drain_refresh) {
                        record.reason = "source_arrival_horizon_expired";
                        ++diag.learned_depth_refinement_skipped;
                        diag.learned_depth_refinement.push_back(std::move(record));
                        skip_view = true;
                        break;
                    }
                    bool unusable_selected = false;
                    const auto rgb_began = Clock::now();
                    for (const auto& candidate : selection) {
                        if (!materialize_camera(pool[candidate.source_index].keyframe_id))
                            unusable_selected = true;
                    }
                    rgb_seconds += std::chrono::duration<double>(Clock::now() - rgb_began).count();
                    if (unusable_selected)
                        continue;
                    for (auto& source : sources)
                        source = camera_sources[source.keyframe_id];
                    break;
                }
                if (skip_view)
                    continue;
                const auto reference_began = Clock::now();
                const auto reference = source_for(*view);
                rgb_seconds += std::chrono::duration<double>(Clock::now() - reference_began).count();
                if (!finishing_drain && !request.drain)
                    ++live_refined_this_step;
                if (view->learned_refinement_checks++)
                    ++diag.learned_depth_refinement_retries;
                const bool is_extra_call = view->learned_refinement_initial_done;
                record.attempt = ++view->learned_refinement_attempts;
                ++diag.learned_depth_refinement_attempts;
                if (sources.size() == 2)
                    ++diag.learned_depth_refinement_k2_runs;
                if (is_extra_call)
                    ++view->learned_refinement_extra_calls;
                if (is_extra_call)
                    extra_call_issued = true;
                const auto began = std::chrono::steady_clock::now();
                if ((finishing_drain || request.drain) && ping) {
                    state.depth_message = std::format("Stage 2/3 · Refining depth (MVS) {} / {}",
                                                      std::min(mvs_pass_index, order.size()), order.size());
                    ping();
                }
                try {
                    LearnedDepthRefineOptions refine_options;
                    if (!view->camera.depth_rectified) {
                        // Monocular depth views (<=640px) run single-pass NCC over 33 log-spaced
                        // levels [-28%, +38%] (~2.0% step, parabolic refined) across up to 5 wide-baseline
                        // sources with 3.5% inter-source agreement so even strongly biased sky-bounded
                        // structures lock onto true multi-view geometry while foreground ghosts fail cleanly.
                        refine_options.pyramid = false;
                        refine_options.candidate_count = 33;
                        refine_options.depth_band_min = 0.72f;
                        refine_options.depth_band_max = 1.38f;
                        refine_options.agreement_ratio = 1.035f;
                        refine_options.cost_gate = 0.56f;
                    } else {
                        // Wide-band coarse-to-fine pyramid MVS corrects 10-35% DA3 radial bowl warp
                        // on 100-deg cube faces (floors, ceilings, walls) before fine sub-percent lock.
                        refine_options.pyramid = request.learned_depth_refinement_pyramid;
                        refine_options.depth_band_min = 0.72f;
                        refine_options.depth_band_max = 1.38f;
                        refine_options.agreement_ratio = 1.032f;
                        refine_options.cost_gate = 0.55f;
                    }
                    const auto result = refineLearnedDepth(reference, view->learned_refinement_seed,
                                                           {seed_normal.ptr<float>(), seed_normal.numel()},
                                                           sources, refine_options, core::getCurrentCUDAStream());
                    record.seconds = result.seconds;
                    if (stop.stop_requested())
                        return;
                    const auto merge_began = Clock::now();
                    // Stage per-result state before any live publication. Host
                    // allocations after a valid GPU result must not leave partial
                    // planes, witnesses, or dependencies committed.
                    auto staged_seen = view->learned_refinement_seen_sources;
                    for (const auto& source : sources)
                        if (!std::any_of(staged_seen.begin(), staged_seen.end(),
                                         [&](const auto& seen) { return same_physical(source, seen); })) {
                            auto seen = source;
                            seen.rgb = {};
                            seen.valid_mask = {};
                            staged_seen.push_back(std::move(seen));
                        }
                    const size_t pixels = view->learned_refinement_seed.size();
                    auto staged_witnesses = view->learned_refinement_witnesses;
                    if (staged_witnesses.size() != pixels)
                        staged_witnesses.assign(pixels, {});
                    std::vector<float> staged_accepted = view->accepted_depth;
                    if (staged_accepted.size() != pixels && view->accepted_payload) {
                        if (const auto saved = view->accepted_payload->acquireDepth(); saved && saved->size() == pixels)
                            staged_accepted = *saved;
                    }
                    if (staged_accepted.size() != pixels)
                        staged_accepted = view->learned_refinement_seed;
                    const auto* candidate_depth = result.depth.ptr<float>();
                    const auto* candidate_confidence = result.confidence.ptr<float>();
                    const bool keep_reference_witness = !view->learned_refinement_sources.empty();
                    bool field_changed = false;
                    auto merged_confidence = Tensor::empty({size_t(view->height), size_t(view->width)}, Device::CPU);
                    auto* confidence = merged_confidence.ptr<float>();
                    const uint32_t source_mask = (1u << sources.size()) - 1u;
                    size_t merged_supported = 0, positive = 0;
                    for (size_t pixel = 0; pixel < pixels; ++pixel) {
                        const float seed = view->learned_refinement_seed[pixel];
                        positive += std::isfinite(seed) && seed > 0;
                        const uint32_t bits = pixel < result.witness_pairs.size() ? result.witness_pairs[pixel] & source_mask : 0;
                        const float cost = pixel < result.summed_costs.size() ? result.summed_costs[pixel] : std::numeric_limits<float>::infinity();
                        auto& incumbent = staged_witnesses[pixel];
                        if (candidate_confidence[pixel] == 1.f && std::popcount(bits) == 2 && std::isfinite(cost)) {
                            const auto first = sources[std::countr_zero(bits)].keyframe_id;
                            const auto second = sources[std::countr_zero(bits & (bits - 1u))].keyframe_id;
                            // Costs are comparable only for the same pair of photographs.
                            const bool same_objective = (incumbent.first == first && incumbent.second == second) ||
                                                        (incumbent.second == first && incumbent.first == second);
                            if (incumbent.first == UINT32_MAX || (same_objective && cost < incumbent.cost - 1e-6f)) {
                                field_changed |= staged_accepted[pixel] != candidate_depth[pixel];
                                staged_accepted[pixel] = candidate_depth[pixel];
                                incumbent = {first, second, cost};
                            }
                        }
                        if (incumbent.first != UINT32_MAX) {
                            confidence[pixel] = 1.f;
                            ++merged_supported;
                        } else {
                            confidence[pixel] = candidate_confidence[pixel] < 0.f ? -1.f : 0.f;
                            if (staged_accepted[pixel] != seed) {
                                staged_accepted[pixel] = seed;
                                field_changed = true;
                            }
                        }
                    }
                    if (!view->learned_refinement_confidence.is_valid() ||
                        std::memcmp(view->learned_refinement_confidence.data_ptr(), merged_confidence.data_ptr(), merged_confidence.bytes()) != 0)
                        field_changed = true;
                    Tensor staged_depth;
                    if (!finishing_drain)
                        staged_depth = Tensor::from_vector(staged_accepted,
                                                           {size_t(view->height), size_t(view->width)}, Device::CPU);
                    auto staged_reference = keep_reference_witness ? view->learned_refinement_reference : reference;
                    staged_reference.rgb = {};
                    staged_reference.valid_mask = {};
                    auto staged_reference_counts = refinement_reference_counts(staged_witnesses);
                    const auto& required_sources = staged_reference_counts;
                    // Retained pixels may still depend on earlier source images.
                    // Preserve those immutable witnesses while pruning unused ones.
                    auto staged_sources = view->learned_refinement_sources;
                    std::erase_if(staged_sources, [&](const auto& source) {
                        return !required_sources.contains(source.keyframe_id);
                    });
                    for (const auto& source : sources)
                        if (required_sources.contains(source.keyframe_id) &&
                            std::none_of(staged_sources.begin(), staged_sources.end(),
                                         [&](const auto& saved) { return saved.keyframe_id == source.keyframe_id; }))
                            staged_sources.push_back(source);
                    std::vector<CameraSample> staged_dependencies;
                    staged_dependencies.reserve(staged_sources.size());
                    for (const auto& source : staged_sources) {
                        const auto camera = pool_cameras.find(source.keyframe_id);
                        if (camera == pool_cameras.end())
                            throw std::runtime_error("Retained depth witness has no camera dependency");
                        const auto retained = std::find_if(view->learned_refinement_dependencies.begin(),
                                                           view->learned_refinement_dependencies.end(), [&](const auto& saved) { return saved.id == source.keyframe_id; });
                        staged_dependencies.push_back(retained != view->learned_refinement_dependencies.end() ? *retained : camera->second);
                    }
                    for (auto& source : staged_sources) {
                        source.rgb = {};
                        source.valid_mask = {};
                    }
                    auto staged_selection = record;
                    record.refined = true;
                    record.supported_fraction = positive ? double(merged_supported) / positive : 0.;
                    record.reason = "refined";
                    if (stop.stop_requested())
                        return;
                    std::swap(view->accepted_depth, staged_accepted);
                    std::swap(view->learned_refinement_witnesses, staged_witnesses);
                    std::swap(view->learned_refinement_reference_counts, staged_reference_counts);
                    std::swap(view->learned_refinement_seen_sources, staged_seen);
                    std::swap(view->learned_refinement_sources, staged_sources);
                    std::swap(view->learned_refinement_dependencies, staged_dependencies);
                    std::swap(view->learned_refinement_confidence, merged_confidence);
                    std::swap(view->learned_refinement_depth, staged_depth);
                    std::swap(view->learned_refinement_reference, staged_reference);
                    std::swap(view->learned_refinement_selection, staged_selection);
                    if (field_changed)
                        revise_input(*view);
                    view->learned_refinement_restore = false;
                    view->learned_refinement_pending_sources.clear();
                    view->learned_refinement_attempted = true;
                    view->learned_refinement_initial_done = true;
                    merge_seconds += std::chrono::duration<double>(Clock::now() - merge_began).count();
                } catch (const std::exception& error) {
                    LOG_WARN("Learned depth refinement failed: {}", error.what());
                    record.reason = std::format("refinement_failed: {}", error.what());
                    record.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                }
                diag.learned_depth_refinement_seconds += record.seconds;
                diag.learned_depth_refinement.push_back(std::move(record));
            }
            if (large_final)
                LOG_INFO("Final MVS: selection={:.3f}s, rgb={:.3f}s, refine_call={:.3f}s, merge={:.3f}s, "
                         "source_hits={}, source_loads={}, disk_decodes={}/{}, budget_skips={}",
                         selection_seconds, rgb_seconds, diag.learned_depth_refinement_seconds, merge_seconds,
                         source_hits, source_loads, decoded_rgb_misses - initial_misses,
                         decoded_rgb_lru_clock - initial_lookups, budget_skips);
        }
        double scene_span_of(const std::vector<CachedView*>& views) const {
            if (views.empty())
                return 0;
            glm::dvec3 lower(std::numeric_limits<double>::infinity()), upper(-std::numeric_limits<double>::infinity());
            for (const auto* v : views) {
                lower = glm::min(lower, v->camera.center);
                upper = glm::max(upper, v->camera.center);
            }
            return glm::length(upper - lower);
        }
        std::vector<CachedView*> neighborhood(const std::vector<CachedView*>& accepted, double focus, size_t cap,
                                              const std::vector<DepthPairProvenance>& provenance) const {
            if (accepted.size() <= cap)
                return accepted;
            std::vector<CachedView*> nearest = accepted;
            const unsigned preferred_lens = unsigned(std::llround(std::max(0.0, focus) * 1000)) % 2;
            std::sort(nearest.begin(), nearest.end(), [&](const CachedView* a, const CachedView* b) {
                const auto da = std::abs(a->timestamp - focus), db = std::abs(b->timestamp - focus);
                if (da != db)
                    return da < db;
                if (a->camera.lens_index != b->camera.lens_index)
                    return a->camera.lens_index == preferred_lens;
                return a->id < b->id;
            });
            std::unordered_map<uint32_t, CachedView*> by_id;
            for (auto* view : accepted)
                by_id[view->id] = view;
            std::vector<RigNeighborhoodView> accepted_ids;
            accepted_ids.reserve(accepted.size());
            for (const auto* view : accepted)
                accepted_ids.push_back({view->id, view->timestamp});
            std::vector<RigNeighborhoodLink> links;
            links.reserve(provenance.size());
            for (const auto& record : provenance) {
                const auto bucket = proven_bucket(record);
                links.push_back({record.keyframe_a, record.keyframe_b,
                                 bucket == ProvenBucket::Sequential, bucket == ProvenBucket::Loop,
                                 record.empirical_weight, record.observation_id});
            }
            const auto reserved = rigReserveProvenanceNeighborhood(accepted_ids, links, focus);
            std::vector<CachedView*> out;
            const auto push = [&](uint32_t id) {
                const auto found = by_id.find(id);
                if (found == by_id.end())
                    return;
                if (std::find(out.begin(), out.end(), found->second) == out.end())
                    out.push_back(found->second);
            };
            const auto push_pair = [&](uint32_t a, uint32_t b) {
                const auto missing = [&](uint32_t id) {
                    const auto found = by_id.find(id);
                    return found != by_id.end() && std::find(out.begin(), out.end(), found->second) == out.end();
                };
                if (out.size() + size_t(missing(a)) + size_t(missing(b)) <= cap) {
                    push(a);
                    push(b);
                }
            };
            if (reserved.have_loop)
                push_pair(reserved.loop_a, reserved.loop_b);
            if (reserved.have_sequential)
                push_pair(reserved.sequential_a, reserved.sequential_b);
            // Reserve a geometrically eligible image from each lens in the current
            // source horizon after preserving the exact provenance endpoints.
            const auto* focus_view = nearest.front();
            const auto focus_depth = focus_view->accepted_payload ? focus_view->accepted_payload->acquireDepth() : nullptr;
            if (focus_view->accepted_payload && !focus_depth)
                throw std::runtime_error("Accepted depth payload decode failed");
            const auto& focus_values = focus_depth ? *focus_depth : focus_view->accepted_depth;
            const size_t focus_pixels =
                (focus_view->width > 0 && focus_view->height > 0) ? size_t(focus_view->width) * size_t(focus_view->height) : 0;
            std::vector<float> positive;
            if (focus_values.size() == focus_pixels) {
                for (const auto z : focus_values)
                    if (std::isfinite(z) && z > 0)
                        positive.push_back(z);
            }
            const float median_depth = positive.empty() ? 0.f : quantile(std::move(positive), 0.5);
            if (focus_pixels > 0 && focus_values.size() == focus_pixels && std::isfinite(median_depth) && median_depth > 0.f) {
                for (unsigned lens = 0; lens < 2 && out.size() < cap; ++lens) {
                    if (std::any_of(out.begin(), out.end(), [=](const auto* view) { return view->camera.lens_index == lens; }))
                        continue;
                    for (auto* view : nearest) {
                        if (view->camera.lens_index != lens || std::abs(view->timestamp - focus) > 4.0)
                            continue;
                        const double baseline = glm::length(view->camera.center - focus_view->camera.center) / median_depth;
                        if (view != focus_view && (!(baseline >= 0.05) || !(baseline <= 0.45)))
                            continue;
                        size_t valid = 0, overlap = 0;
                        for (int y = 8; y < focus_view->height; y += 16)
                            for (int x = 8; x < focus_view->width; x += 16) {
                                const float z = focus_values[size_t(y) * focus_view->width + x];
                                if (!(z > 0) || !std::isfinite(z))
                                    continue;
                                ++valid;
                                const auto world = focus_view->camera.rotation * glm::dvec3(
                                                                                     (x - focus_view->cx) / focus_view->fx * z, (y - focus_view->cy) / focus_view->fy * z, z) +
                                                   focus_view->camera.center;
                                const auto pc = glm::transpose(view->camera.rotation) * (world - view->camera.center);
                                int u, v;
                                if (project(view->width, view->height, view->fx, view->fy, view->cx, view->cy, pc, u, v) &&
                                    (!view->camera.depth_valid_mask.is_valid() || view->camera.depth_valid_mask.ndim() != 2 ||
                                     view->camera.depth_valid_mask.shape()[0] != size_t(view->height) ||
                                     view->camera.depth_valid_mask.shape()[1] != size_t(view->width) ||
                                     view->camera.depth_valid_mask.ptr<uint8_t>()[size_t(v) * view->width + u]))
                                    ++overlap;
                            }
                        if (valid && double(overlap) / valid >= 0.10) {
                            push(view->id);
                            break;
                        }
                    }
                }
            }
            for (auto* view : nearest) {
                if (out.size() >= cap)
                    break;
                if (std::find(out.begin(), out.end(), view) == out.end())
                    out.push_back(view);
            }
            std::sort(out.begin(), out.end(), [](const CachedView* a, const CachedView* b) { return a->id < b->id; });
            return out;
        }
    };

    double depthAdmissionGap(double recording_duration, const std::optional<double>& processed_capture_span) {
        const double span = processed_capture_span.value_or(recording_duration);
        if (!std::isfinite(span) || span < 0)
            throw std::invalid_argument("Invalid depth admission capture span");
        return kDepthAdmissionGapSeconds;
    }

    bool depthFusionInvariantFailure(const std::exception& error) {
        const std::string_view message(error.what());
        if (dynamic_cast<const std::logic_error*>(&error) || dynamic_cast<const DepthFatalError*>(&error))
            return true;
        for (const auto prefix : {"Invalid depth fusion", "Depth fusion range", "Invalid materialized",
                                  "Geometric depth fusion requires", "Depth hash exceeds addressable",
                                  "Depth hash growth exceeds addressable"})
            if (message.starts_with(prefix))
                return true;
        for (const auto code : {cudaErrorInvalidValue, cudaErrorInvalidDevice, cudaErrorInvalidResourceHandle,
                                cudaErrorIllegalAddress, cudaErrorLaunchFailure, cudaErrorAssert,
                                cudaErrorLaunchTimeout, cudaErrorContextIsDestroyed, cudaErrorMisalignedAddress})
            if (message == cudaGetErrorString(code))
                return true;
        return false;
    }

    const std::string& DepthProcessor::fatalError() const {
        return impl_->fatal_error;
    }

    DepthProcessor::DepthProcessor(std::filesystem::path weights, std::string surface_policy,
                                   SurfaceConsolidationMode surface_consolidation) : impl_(std::make_unique<Impl>()) {
        impl_->weights = std::move(weights);
        impl_->fusion_consistency.surface_policy = surfacePolicyFromString(surface_policy);
        impl_->surface_consolidation = surface_consolidation;
        impl_->volume = DepthFusionAccumulator(impl_->fusion_consistency);
    }
    DepthProcessor::~DepthProcessor() = default;
    DepthProcessor::DepthProcessor(DepthProcessor&&) noexcept = default;
    DepthProcessor& DepthProcessor::operator=(DepthProcessor&&) noexcept = default;
    const DepthStepDiagnostics& DepthProcessor::last() const { return impl_->last; }
    size_t DepthProcessor::retainedRefinementCaptureBytes() const { return impl_->retained_refinement_capture_bytes(); }
    DepthMemoryAccounting DepthProcessor::memoryAccounting() const { return impl_->memory_accounting(); }
    bool DepthProcessor::model_loaded() const { return impl_ && impl_->model_ready; }

    DepthStepDiagnostics DepthProcessor::process(Snapshot& state, const DepthStepRequest& request_in,
                                                 std::stop_token stop, const std::function<void()>& publish) {
        NvtxRange step_range("depth.step");
        const auto step_began = std::chrono::steady_clock::now();
        const auto elapsed = [](std::chrono::steady_clock::time_point start) {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        };
        auto& p = *impl_;
        if (!fatalError().empty()) {
            state.depth_error = fatalError();
            throw DepthFatalError(state.depth_error);
        }
        p.volume.beginStepDiagnostics();
        DepthStepRequest request = request_in;
        if (request.depth_tokens <= 0 || request.depth_tokens > 20000)
            throw std::invalid_argument("depth_tokens must be between 1 and 20000");
        if (!request.depth_calibration.empty())
            p.depth_calibration = request.depth_calibration;
        if (!request.depth_view_gate.empty())
            p.depth_view_gate = request.depth_view_gate;
        DepthStepDiagnostics diag;
        diag.snapshot_revision = state.revision;
        diag.map_version_is_pose_proxy = request.map_version == 0;
        diag.map_version = request.map_version ? request.map_version : fallback_map_version(state);
        // The live worker owns admission. Limit each batch independently of
        // the number of admitted views, including cache misses after refits.
        constexpr size_t kLiveInferencesPerStep = 6;
        const size_t step_inference_cap = (request.defer_fusion || request.drain)
                                              ? kDepthDrainInferencesPerStep
                                              : kLiveInferencesPerStep;
        const size_t infer_cap = std::min(request.max_new_inferences, step_inference_cap);
        const size_t neighbor_cap = std::max<size_t>(2, std::min(request.working_neighborhood, kDepthWorkingNeighborhood));
        auto last_ping = std::chrono::steady_clock::time_point{};
        bool ping_pending = false;
        const auto ping = [&] {
            if (!publish)
                return;
            const auto now = std::chrono::steady_clock::now();
            if (last_ping.time_since_epoch().count() != 0 &&
                std::chrono::duration<double>(now - last_ping).count() < kDepthStatusPublishIntervalSeconds) {
                ping_pending = true;
                return;
            }
            NvtxRange publish_range("depth.publish_status");
            publish();
            last_ping = now;
            ping_pending = false;
        };
        const auto flush_ping = [&] {
            if (!publish || !ping_pending)
                return;
            NvtxRange publish_range("depth.publish_status");
            publish();
            last_ping = std::chrono::steady_clock::now();
            ping_pending = false;
        };
        state.depth_error.clear();
        if (request.max_new_inferences > 0) {
            const auto report_model_status = [&](std::string message) {
                state.depth_message = std::move(message);
                ping();
            };
            if (!p.model_ready)
                report_model_status("Loading DA3METRIC-LARGE");
            if (!p.ensure_model(stop, report_model_status)) {
                state.depth_message = "Depth stopped";
                flush_ping();
                return diag;
            }
        }

        std::unordered_set<uint32_t> present;
        std::vector<const CameraSample*> eligible, need_infer;
        for (const auto& c : depthCameraSamples(state)) {
            if (c.id == UINT32_MAX || !std::isfinite(c.timestamp) ||
                (request.inference_view_ids && !request.inference_view_ids->contains(c.id)))
                continue;
            present.insert(c.id);
            if (eligible_camera(c, request))
                eligible.push_back(&c);
        }
        for (auto it = p.cache.begin(); it != p.cache.end();) {
            if (!present.contains(it->first)) {
                if (p.have_surface && p.surface_dependency_complete && p.depends_on_surface(it->first))
                    p.invalidate_surface_certificate();
                ++diag.views_superseded;
                it = p.cache.erase(it);
            } else
                ++it;
        }

        // Submaps attach in seam order, including chunks of the same video.
        // Space views on each clip's timeline without reordering the snapshot
        // or changing the live worker's preselected inference queue.
        if (!request.views_preselected) {
            const auto by_clip_time = [](const CameraSample* a, const CameraSample* b) {
                if (a->source_video_index != b->source_video_index)
                    return a->source_video_index < b->source_video_index;
                return std::weak_order(a->timestamp, b->timestamp) < 0;
            };
            if (!std::is_sorted(eligible.begin(), eligible.end(), by_clip_time))
                std::stable_sort(eligible.begin(), eligible.end(), by_clip_time);
        }
        const double gap = view_gap(state, request);
        const CameraSample* last = nullptr;
        for (const auto* c : eligible) {
            auto cached = p.cache.find(c->id);
            if (cached != p.cache.end()) {
                if (!p.cache_input_matches(cached->second, *c, state, request)) {
                    if (p.have_surface && p.surface_dependency_complete && p.depends_on_surface(c->id))
                        p.invalidate_surface_certificate();
                    p.cache.erase(cached);
                    ++diag.views_superseded;
                    need_infer.push_back(c);
                }
            } else if (!request.views_preselected && last && last->source_video_index == c->source_video_index &&
                       c->timestamp - last->timestamp < gap) {
                ++diag.views_deferred;
                continue;
            } else {
                need_infer.push_back(c);
            }
            last = c;
        }
        diag.eligible_keyframes = eligible.size();
        state.depth_total = eligible.size();

        double focus_time = state.timestamp;
        size_t inferred = 0;
        bool affine_work = false;
        std::unordered_set<uint32_t> inferred_ids;
        // First update map_version across all existing cached views so rig shared-scale
        // peer lookups see every up-to-date peer at diag.map_version in the refit pass.
        for (const auto& c : depthCameraSamples(state)) {
            if (c.id == UINT32_MAX)
                continue;
            auto it = p.cache.find(c.id);
            if (it != p.cache.end())
                it->second.map_version = diag.map_version;
        }
        double live_span = 0.0;
        double live_voxel = p.volume.voxel_size() > 0 ? double(p.volume.voxel_size()) : 0.0;
        {
            glm::dvec3 lower(std::numeric_limits<double>::infinity()), upper(-std::numeric_limits<double>::infinity());
            bool any_cam = false;
            for (const auto& camera : depthCameraSamples(state)) {
                if (camera.id == UINT32_MAX)
                    continue;
                lower = glm::min(lower, camera.center);
                upper = glm::max(upper, camera.center);
                any_cam = true;
            }
            if (any_cam) {
                live_span = glm::length(upper - lower);
                if (std::isfinite(live_span) && live_span > 0)
                    live_voxel = std::max(live_voxel, live_span / 700.0);
            }
        }
        const auto anchor_count_of = [](const CameraSample& sample) -> size_t {
            const size_t own = (sample.depth_anchors.is_valid() && sample.depth_anchors.ndim() == 2 &&
                                sample.depth_anchors.shape()[1] == 3)
                                   ? sample.depth_anchors.shape()[0]
                                   : 0;
            const size_t proj = sample.projected_depth_anchors ? sample.projected_depth_anchors->size() : 0;
            return own + proj;
        };
        std::vector<std::pair<CachedView*, const CameraSample*>> rig_refit_retry;
        for (const auto& c : depthCameraSamples(state)) {
            if (c.id == UINT32_MAX)
                continue;
            auto it = p.cache.find(c.id);
            if (it == p.cache.end())
                continue;
            auto& view = it->second;
            const auto pose = pose_revision(c);
            const auto anchors = anchor_geometry_revision(c);
            const bool pose_changed = !pose_equal_exact(view.camera, c);
            const bool anchors_changed = !anchors_equal_exact(view.camera, c);
            const bool surface_dependency = p.depends_on_surface(c.id);
            double pose_voxels = 0;
            if (pose_changed || anchors_changed) {
                double typical = typical_positive_depth(view);
                if (!(typical > 0) && std::isfinite(live_span) && live_span > 0)
                    typical = 0.1 * live_span;
                pose_voxels = camera_pose_delta_voxels(view.camera, c, live_voxel, typical);
            }
            const size_t prev_anchors = anchor_count_of(view.camera);
            const size_t curr_anchors = anchor_count_of(c);
            const bool anchor_count_jumped =
                (prev_anchors == 0 && curr_anchors > 0) ||
                (prev_anchors > 0 && std::abs(int64_t(curr_anchors) - int64_t(prev_anchors)) * 20 > int64_t(prev_anchors) * 3);
            const double live_pose_bound = (state.lens_count == 2 && !request.drain) ? 8.0 : kDepthFusionPoseVoxelBound;
            const bool live_rig_stable = state.lens_count == 2 && !request.drain && view.affine_valid &&
                                         pose_voxels <= live_pose_bound && !anchor_count_jumped;
            const bool geometry_refit = (pose_changed || anchors_changed) && !live_rig_stable;
            const bool keep_fused = !request.drain && view.fused && view.fused_map_version != 0 &&
                                    pose_voxels <= live_pose_bound;
            if (!live_rig_stable) {
                view.camera = c;
                view.timestamp = c.timestamp;
                view.pose_rev = pose;
                view.anchors_rev = anchors;
                view.map_version = diag.map_version;
            } else {
                view.map_version = diag.map_version;
            }
            ++diag.inference_cache_hits;
            if (!geometry_refit)
                continue;
            if (surface_dependency && (pose_changed || anchors_changed))
                p.invalidate_surface_certificate();
            if (view.raw_depth.empty() && !view.learned_raw_payload) {
                if (view.host_bounded) {
                    view.affine_valid = false;
                    view.fused = false;
                    view.needs_inference = true;
                }
                continue;
            }
            bool ok = false;
            {
                NvtxRange affine_range("depth.affine");
                ok = p.affine_align(view, c, geometry_refit);
            }
            view.fusion_depth_cpu = {};
            view.fusion_depth_revision = 0;
            view.fusion_coverage.valid = false;
            if (ok && keep_fused)
                view.fused = true;
            if (!ok) {
                view.sibling_retry_seen = 0;
                rig_refit_retry.emplace_back(&view, &c);
            }
            affine_work = true;
            DepthViewDiagnostics vd;
            vd.keyframe_id = view.id;
            vd.source_timestamp = view.timestamp;
            vd.lens_index = view.camera.lens_index;
            vd.face = view.camera.depth_view_index % 6;
            vd.pose_revision = view.pose_rev;
            vd.map_version = view.map_version;
            vd.inference_cache_hit = true;
            vd.affine_recomputed = true;
            vd.affine_accepted = ok;
            vd.calibrated_with_holdout = ok && view.calibration_reason == "fitted_with_independent_holdout";
            vd.affine_seconds = view.affine_seconds;
            vd.decision = ok ? DepthDecision::Pending : DepthDecision::Rejected;
            vd.reason = ok ? "affine_recomputed_after_pose_or_anchor_revision" : "affine_rejected_after_revision";
            diag.views.push_back(vd);
            diag.affine_seconds += view.affine_seconds;
            if (ok)
                ++diag.views_affine_accepted;
            else
                ++diag.views_affine_rejected;
            if (surface_dependency && (pose_changed || anchors_changed))
                diag.surface_stale_for_map_version = true;
        }
        // Second pass for rig views that failed primary holdout fit before later peers refitted.
        for (const auto& [view_ptr, cam_ptr] : rig_refit_retry) {
            if (stop.stop_requested() || view_ptr->affine_valid)
                continue;
            const bool ok = p.affine_align(*view_ptr, *cam_ptr, true);
            if (ok) {
                ++diag.views_affine_accepted;
                if (diag.views_affine_rejected > 0)
                    --diag.views_affine_rejected;
                DepthViewDiagnostics vd;
                vd.keyframe_id = view_ptr->id;
                vd.source_timestamp = view_ptr->timestamp;
                vd.lens_index = view_ptr->camera.lens_index;
                vd.face = view_ptr->camera.depth_view_index % 6;
                vd.pose_revision = view_ptr->pose_rev;
                vd.map_version = view_ptr->map_version;
                vd.inference_cache_hit = true;
                vd.affine_recomputed = true;
                vd.affine_accepted = true;
                vd.calibrated_with_holdout = view_ptr->calibration_reason == "fitted_with_independent_holdout";
                vd.affine_seconds = view_ptr->affine_seconds;
                vd.decision = DepthDecision::Accepted;
                vd.reason = "rig_refit_retry";
                diag.views.push_back(std::move(vd));
            }
        }

        for (const auto* camera : need_infer) {
            if (stop.stop_requested())
                break;
            if (inferred >= infer_cap) {
                ++diag.views_deferred;
                DepthViewDiagnostics vd;
                vd.keyframe_id = camera->id;
                vd.source_timestamp = camera->timestamp;
                vd.lens_index = camera->lens_index;
                vd.face = camera->depth_view_index % 6;
                vd.decision = DepthDecision::Deferred;
                vd.reason = "step_inference_cap";
                diag.views.push_back(std::move(vd));
                continue;
            }
            const size_t est_total = std::max(state.depth_total, p.cache.size() + 1);
            state.depth_message = std::format("Stage 1/3 · Estimating depth {} / {}",
                                              std::min(p.cache.size() + 1, est_total), est_total);
            ping();
            CachedView view;
            view.id = camera->id;
            view.timestamp = camera->timestamp;
            view.camera = *camera;
            view.pose_rev = pose_revision(*camera);
            view.anchors_rev = anchor_geometry_revision(*camera);
            view.map_version = diag.map_version;
            {
                NvtxRange infer_range("depth.infer");
                p.infer_into(view, *camera, state, request);
            }
            view.host_bounded = true;
            bool ok = false;
            {
                NvtxRange affine_range("depth.affine");
                ok = p.affine_align(view, *camera, false);
            }
            DepthViewDiagnostics vd;
            vd.keyframe_id = view.id;
            vd.source_timestamp = view.timestamp;
            vd.lens_index = view.camera.lens_index;
            vd.face = view.camera.depth_view_index % 6;
            vd.pose_revision = view.pose_rev;
            vd.map_version = view.map_version;
            vd.inference_cache_hit = false;
            vd.affine_recomputed = true;
            vd.affine_accepted = ok;
            vd.calibrated_with_holdout = ok && view.calibration_reason == "fitted_with_independent_holdout";
            vd.inference_seconds = view.inference_seconds;
            vd.affine_seconds = view.affine_seconds;
            vd.decision = ok ? DepthDecision::Accepted : DepthDecision::Rejected;
            vd.reason = ok ? "affine_accepted" : "affine_rejected";
            diag.views.push_back(vd);
            diag.inference_seconds += view.inference_seconds;
            diag.affine_seconds += view.affine_seconds;
            ++inferred;
            ++diag.inferences_this_step;
            if (ok)
                ++diag.views_affine_accepted;
            else
                ++diag.views_affine_rejected;
            focus_time = view.timestamp;
            inferred_ids.insert(view.id);
            affine_work = true;
            p.cache[view.id] = std::move(view);
        }
        // The inference cap bounds this batch. Keep inference and peer calibration
        // ordered, then compress independent predictions before the retry pass.
        std::vector<CachedView*> pending_compression;
        for (const auto id : inferred_ids) {
            auto& view = p.cache.at(id);
            if (view.camera.depth_rectified)
                pending_compression.push_back(&view);
        }
        if (pending_compression.size() == 1)
            pending_compression.front()->freeze_raw_planes();
        else if (!pending_compression.empty())
            parallel_planes(pending_compression.size(), [&](size_t i) { pending_compression[i]->freeze_raw_planes(); });

        // CPU-only retry for previously rejected views once a sibling face on the same exposure
        // or nearby independently calibrated peers within 12 s gain a holdout calibration.
        {
            std::unordered_map<uint32_t, uint32_t> calibrated_siblings;
            std::vector<double> rig_calibrated_times;
            std::vector<double> mono_calibrated_times;
            for (const auto& [id, v] : p.cache) {
                if (v.affine_valid && v.calibration_reason == "fitted_with_independent_holdout") {
                    if (v.camera.depth_rectified) {
                        ++calibrated_siblings[id / 12];
                        rig_calibrated_times.push_back(v.timestamp);
                    } else {
                        mono_calibrated_times.push_back(v.timestamp);
                    }
                }
            }
            if (!rig_calibrated_times.empty() || !mono_calibrated_times.empty()) {
                std::sort(rig_calibrated_times.begin(), rig_calibrated_times.end());
                std::sort(mono_calibrated_times.begin(), mono_calibrated_times.end());
                std::unordered_map<uint32_t, const CameraSample*> current_cameras;
                current_cameras.reserve(depthCameraSamples(state).size());
                for (const auto& cam : depthCameraSamples(state))
                    current_cameras[cam.id] = &cam;
                for (auto& [id, v] : p.cache) {
                    const size_t total_pairs = v.fit_pairs.size() + v.held_out.size();
                    const size_t min_total = v.camera.depth_rectified ? kDepthRigSparseMinTotal : 16;
                    if (stop.stop_requested() || v.affine_valid || total_pairs < min_total ||
                        (v.raw_depth.empty() && !v.learned_raw_payload))
                        continue;
                    const uint32_t same_pair = v.camera.depth_rectified
                                                   ? (calibrated_siblings.contains(id / 12) ? calibrated_siblings[id / 12] : 0u)
                                                   : 0u;
                    const auto& times = v.camera.depth_rectified ? rig_calibrated_times : mono_calibrated_times;
                    const auto lo = std::lower_bound(times.begin(), times.end(), v.timestamp - 30.0);
                    const auto hi = std::upper_bound(times.begin(), times.end(), v.timestamp + 30.0);
                    const uint32_t nearby = static_cast<uint32_t>(hi - lo);
                    const uint32_t min_nearby = v.camera.depth_rectified ? uint32_t(kDepthRigSparseMinPeers) : 2u;
                    if (same_pair == 0 && nearby < min_nearby)
                        continue;
                    const uint32_t evidence = (same_pair << 16) | std::min<uint32_t>(nearby, 0xFFFFu);
                    if (evidence <= v.sibling_retry_seen)
                        continue;
                    v.sibling_retry_seen = evidence;
                    const auto cam_it = current_cameras.find(id);
                    if (cam_it == current_cameras.end())
                        continue;
                    if (p.affine_align(v, *cam_it->second, true)) {
                        ++diag.views_affine_accepted;
                        if (diag.views_affine_rejected > 0)
                            --diag.views_affine_rejected;
                        affine_work = true;
                        DepthViewDiagnostics vd;
                        vd.keyframe_id = v.id;
                        vd.source_timestamp = v.timestamp;
                        vd.lens_index = v.camera.lens_index;
                        vd.face = v.camera.depth_view_index % 6;
                        vd.pose_revision = v.pose_rev;
                        vd.map_version = v.map_version;
                        vd.inference_cache_hit = true;
                        vd.affine_recomputed = true;
                        vd.affine_accepted = true;
                        vd.calibrated_with_holdout = v.calibration_reason == "fitted_with_independent_holdout";
                        vd.affine_seconds = v.affine_seconds;
                        vd.decision = DepthDecision::Accepted;
                        vd.reason = v.camera.depth_rectified ? "rig_sibling_scale_retry" : "mono_peer_scale_retry";
                        diag.views.push_back(std::move(vd));
                    }
                }
            }
        }

        auto accepted = p.accepted_views();
        diag.cached_validated_views = accepted.size();
        state.depth_accepted = accepted.size();
        state.depth_views = p.cache.size();
        const double span = p.scene_span_of(accepted);
        const bool remaining_infer = need_infer.size() > inferred && !stop.stop_requested();
        const bool global = request.drain && !remaining_infer;
        auto work = p.neighborhood(accepted, focus_time, neighbor_cap, request.pair_provenance);
        if (request.defer_fusion || global) {
            // No live rebuild needs the preview cache during the drain.
            p.hot_learned_planes.clear();
        } else {
            // Fusion revisits accepted normals outside the scale-graph neighborhood.
            // Retain their exact decoded owners when the fixed host budget allows,
            // instead of decompressing all planes again on every full fusion.
            constexpr size_t budget = 512 * 1024 * 1024;
            auto hot = retain_learned_planes(work, accepted, budget);
            p.hot_learned_planes = std::move(hot.leases);
        }
        diag.working_neighborhood = work.size();
        diag.working_view_ids.reserve(work.size());
        for (const auto* v : work)
            diag.working_view_ids.push_back(v->id);

        const auto graph_began = std::chrono::steady_clock::now();
        bool ran_graph = false;
        if (work.size() >= 2 && std::isfinite(span) && span > 0 &&
            !request.defer_fusion && !stop.stop_requested() && (affine_work || global)) {
            state.depth_message = "Refining depth agreement";
            ping();
            NvtxRange graph_range("depth.graph");
            std::vector<std::vector<CachedView*>> graph_windows;
            if (global && accepted.size() >= 2) {
                constexpr size_t kJointGlobalGraphCap = 1024;
                if (accepted.size() <= kJointGlobalGraphCap) {
                    // Solve one joint global scale graph across all accepted views so loop closures,
                    // multi-video revisits, and rig faces align coherently without window seams.
                    graph_windows.push_back(accepted);
                } else {
                    auto by_time = accepted;
                    std::ranges::sort(by_time, {}, &CachedView::timestamp);
                    constexpr size_t kLargeWindow = 768;
                    constexpr size_t kLargeStride = 512;
                    for (size_t first = 0; first < by_time.size(); first += kLargeStride) {
                        const size_t last = std::min(first + kLargeWindow, by_time.size());
                        std::vector<CachedView*> win(by_time.begin() + std::ptrdiff_t(first),
                                                     by_time.begin() + std::ptrdiff_t(last));
                        if (win.size() >= 2)
                            graph_windows.push_back(std::move(win));
                        if (last == by_time.size())
                            break;
                    }
                    // Also solve one evenly-strided global backbone window across the full sequence
                    // so long-range loops / revisits spanning >768 views reconcile their scales.
                    std::vector<CachedView*> backbone;
                    backbone.reserve(kLargeWindow);
                    for (size_t k = 0; k < kLargeWindow; ++k) {
                        const size_t idx = std::min(by_time.size() - 1,
                                                    (k * by_time.size()) / kLargeWindow);
                        if (backbone.empty() || backbone.back() != by_time[idx])
                            backbone.push_back(by_time[idx]);
                    }
                    if (backbone.size() >= 2)
                        graph_windows.push_back(std::move(backbone));
                }
            }
            if (graph_windows.empty())
                graph_windows.push_back(work);

            const double graph_voxel = p.volume.voxel_size() > 0
                                           ? double(p.volume.voxel_size())
                                           : (std::isfinite(span) && span > 0 ? span / 700.0 : 0);
            const double graph_bound = kDepthFusionPoseVoxelBound *
                                       std::max(graph_voxel, std::isfinite(span) && span > 0 ? span / 700.0 : 0);
            for (auto& win : graph_windows) {
                if (stop.stop_requested())
                    break;
                std::vector<CachedView*> valid_win;
                valid_win.reserve(win.size());
                std::vector<GraphView> graph(win.size());
                // Each window contains distinct views. Prepare in parallel and
                // retain only the source mask samples visited by pair_geometry.
                parallel_planes(win.size(), [&](const size_t i) {
                    if (stop.stop_requested())
                        return;
                    const auto* v = win[i];
                    v->restore_evicted_affine_depth();
                    if (v->width <= 0 || v->height <= 0 ||
                        v->affine_depth.size() != size_t(v->width) * size_t(v->height))
                        return;
                    const auto& payload = v->accepted_payload ? v->accepted_payload : v->learned_raw_payload;
                    const auto lease = payload ? payload->acquire(CompressedDepthPlanes::Planes::Mask)
                                               : CompressedDepthPlanes::Lease{};
                    if (payload && !lease)
                        throw std::runtime_error("Depth mask decode failed");
                    const auto mask = lease ? lease.mask_values() : std::span<const float>(v->mask);
                    if (mask.size() != v->affine_depth.size())
                        return;
                    auto& g = graph[i];
                    g.id = v->id;
                    g.camera = v->camera;
                    g.width = v->width;
                    g.height = v->height;
                    g.fx = v->fx;
                    g.fy = v->fy;
                    g.cx = v->cx;
                    g.cy = v->cy;
                    g.affine = &v->affine_depth;
                    for (int y = 8; y < g.height - 8; y += 16)
                        for (int x = 8; x < g.width - 8; x += 16) {
                            const size_t pixel = size_t(y) * g.width + x;
                            if ((*g.affine)[pixel] > 0) {
                                const float m = mask[pixel];
                                g.samples.push_back({x, y, std::isfinite(m) && m > 0.f ? m : 0.f});
                            }
                        }
                    g.normal = read_normal(*v);
                    g.fit_pairs = v->fit_pairs;
                    g.held_out = v->held_out;
                });
                for (size_t i = 0; i < win.size(); ++i)
                    if (graph[i].affine)
                        valid_win.push_back(win[i]);
                std::erase_if(graph, [](const GraphView& g) { return !g.affine; });
                if (graph.size() < 2)
                    continue;
                auto result = refineDepthScales(graph, span, request.pair_provenance, stop);
                ran_graph = true;
                diag.graph_seconds += result.graph_seconds;
                diag.validation_seconds += result.validation_seconds;
                diag.temporal_proxy_pairs = result.temporal_proxy_pairs;
                diag.speculative_revisit_pairs = result.speculative_revisit_pairs;
                diag.proven_sequential_pairs = result.proven_sequential_pairs;
                diag.proven_loop_pairs = result.proven_loop_pairs;
                diag.graph_residuals = result.residuals;
                diag.candidate = result.metrics;
                diag.graph_reason = result.reason;
                diag.graph_decision = result.accepted ? DepthDecision::Accepted : DepthDecision::Rejected;
                diag.provenance = result.provenance;
                diag.residual_weighting = result.provenance.residual_weighting;
                if (result.accepted) {
                    for (size_t i = 0; i < valid_win.size(); ++i) {
                        auto* v = valid_win[i];
                        const double s = result.scales[i];
                        double typical = std::isfinite(span) && span > 0 ? 0.1 * span : 0;
                        size_t counted = 0;
                        double depth_sum = 0;
                        const size_t stride = std::max<size_t>(1, v->affine_depth.size() / 64);
                        for (size_t z = 0; z < v->affine_depth.size(); z += stride) {
                            const float value = v->affine_depth[z];
                            if (std::isfinite(value) && value > 0) {
                                depth_sum += double(value);
                                ++counted;
                            }
                        }
                        if (counted)
                            typical = depth_sum / double(counted);
                        const bool scale_moved = graph_bound > 0 && typical * std::abs(s - v->fused_scale) > graph_bound;
                        const bool scale_changed = std::abs(s - v->fused_scale) > 1e-6;
                        if ((request.drain && scale_changed) || scale_moved)
                            v->fused = false;
                        v->learned_refinement_restore = true;
                        v->accepted_payload.reset();
                        v->accepted_depth = v->affine_depth;
                        for (auto& z : v->accepted_depth)
                            if (z > 0)
                                z = float(z * s);
                        v->fused_scale = s;
                        v->fusion_depth_cpu = {};
                        v->fusion_depth_revision = 0;
                        v->fusion_coverage.valid = false;
                        if ((request.drain && scale_changed) || scale_moved)
                            p.revise_input(*v);
                    }
                    p.applied = result.metrics;
                    p.applied_reason = result.reason;
                }
            }
        } else if (work.size() < 2) {
            diag.graph_decision = DepthDecision::Deferred;
            diag.graph_reason = "skipped_single_view";
        }

        const double graph_wall = elapsed(graph_began);
        if (request.learned_depth_refinement && !request.defer_fusion && !stop.stop_requested()) {
            const auto began = std::chrono::steady_clock::now();
            NvtxRange refine_range("depth.refine_learned");
            p.refine_learned_depth(accepted, state, request, diag, global, state.timestamp, stop, ping);
            diag.learned_depth_refinement_cpu_seconds = std::max(0., std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count() - diag.learned_depth_refinement_seconds);
        }

        diag.applied = p.applied;
        if (diag.graph_reason.empty())
            diag.graph_reason = p.applied_reason;

        const bool warp_mismatch = p.have_surface && p.surface_warp_epoch != state.map_warp_epoch;
        const bool map_mismatch = p.have_surface && (p.surface_map_version != diag.map_version || warp_mismatch);
        if (map_mismatch) {
            if (!warp_mismatch && !diag.map_version_is_pose_proxy && p.dependency_matches()) {
                diag.surface_dependency_version_match = true;
                diag.surface_map_version_compatible = true;
                ++p.dependency_version_matches;
            } else {
                diag.surface_dependency_version_failure = true;
                ++p.dependency_version_failures;
                diag.surface_stale_for_map_version = true;
            }
        }
        bool dirty_refit = false;
        size_t dirty_refit_views = 0;
        std::vector<CachedView*> unfused;
        std::vector<double> pose_deltas_voxels;
        const bool rig_fusion = state.lens_count == 2;
        const double fusion_voxel = std::max(p.volume.voxel_size() > 0 ? double(p.volume.voxel_size()) : 0.0,
                                             std::isfinite(span) && span > 0 ? span / 700.0 : 0.0);
        for (auto* v : accepted) {
            if (!v->fused) {
                unfused.push_back(v);
                if (v->fused_map_version != 0) {
                    dirty_refit = true;
                    ++dirty_refit_views;
                }
                continue;
            }
            double pose_voxels = fused_pose_delta_voxels(*v, fusion_voxel, span);
            pose_deltas_voxels.push_back(pose_voxels);
            const bool content_changed = v->fused_input_revision != v->input_revision;
            const bool anchors_changed = v->fused_anchors_rev != v->anchors_rev ||
                                         !anchors_equal_exact(v->fused_camera, v->camera);
            const double live_pose_bound = (rig_fusion && !request.drain) ? 8.0 : kDepthFusionPoseVoxelBound;
            const bool pose_moved = request.drain ? (!pose_equal_exact(v->fused_camera, v->camera) ||
                                                     v->fused_pose_rev != v->pose_rev)
                                                  : pose_voxels > live_pose_bound;
            const bool map_moved = request.drain && v->fused_map_version != diag.map_version &&
                                   !diag.surface_dependency_version_match;
            const bool rebuild_this = request.drain ? (content_changed || anchors_changed || pose_moved || map_moved)
                                                    : (content_changed || pose_moved);
            if (p.depends_on_surface(v->id) && rebuild_this) {
                v->fused = false;
                unfused.push_back(v);
                dirty_refit = true;
                ++dirty_refit_views;
            }
        }
        if (!pose_deltas_voxels.empty()) {
            diag.fusion_moved_views = dirty_refit_views;
            diag.fusion_pose_delta_max_voxels = *std::max_element(pose_deltas_voxels.begin(), pose_deltas_voxels.end());
            auto ordered = pose_deltas_voxels;
            const size_t mid = ordered.size() / 2;
            std::nth_element(ordered.begin(), ordered.begin() + mid, ordered.end());
            diag.fusion_pose_delta_median_voxels = ordered[mid];
        }
        const bool finishing_drain = request.drain && !remaining_infer;
        const bool bounded_dirty_refit = dirty_refit_views > 0 && dirty_refit_views <= kDepthFullRefusionViewCadence;
        // A refusion permission or repeated EOF request is not an input change.
        // Rebuild once for new/revised maps or an incrementally extended volume,
        // then preserve the exact published buffers on an unchanged revisit.
        const bool rebuild_inputs_changed = dirty_refit || !unfused.empty() || p.views_since_rebuild > 0;
        const bool final_surface_consolidation =
            finishing_drain && p.surface_consolidation != SurfaceConsolidationMode::Off;
        const auto rebuild_age = std::chrono::duration<double>(std::chrono::steady_clock::now() - p.last_full_rebuild).count();
        const bool rebuild_interval_ok = p.last_full_rebuild.time_since_epoch().count() == 0 ||
                                         rebuild_age >= kDepthFusionRebuildMinIntervalSeconds;
        size_t new_unfused = 0;
        for (const auto* v : unfused)
            if (v->fused_map_version == 0)
                ++new_unfused;
        const bool need_volume_for_work = !p.have_surface || new_unfused > 0;
        const bool mono_final_rebuild =
            finishing_drain && !rig_fusion && final_surface_consolidation && !p.surface_consolidated;
        const bool want_rebuild = !request.defer_fusion &&
                                  (warp_mismatch ||
                                   (need_volume_for_work && p.volume.empty()) ||
                                   mono_final_rebuild ||
                                   (rebuild_inputs_changed && (finishing_drain || request.allow_full_refusion)) ||
                                   (dirty_refit && bounded_dirty_refit) ||
                                   (dirty_refit && !bounded_dirty_refit && rebuild_interval_ok));
        const bool consolidate_existing_surface = final_surface_consolidation && !want_rebuild && p.have_surface &&
                                                  !p.surface_consolidated;
        const auto fuse_progress = [&](size_t done) {
            const auto started = std::chrono::steady_clock::now();
            const size_t fuse_total = std::max<size_t>(1, accepted.size());
            state.depth_message = std::format("Stage 3/3 · Fusing surfaces {} / {}",
                                              std::min(done, fuse_total), fuse_total);
            ping();
            diag.fusion_progress_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        };

        // The preview volume accumulates atomically. After canonical TSDF surface
        // consolidation, derive leveling from the consolidated normals instead.
        const auto update_visual_gravity = [&](const DepthFusionResult& result) {
            if (state.gravity_alignment.source != GravitySource::Gps &&
                (state.gravity_alignment.source != GravitySource::Imu || state.gravity_alignment.stabilized_imu) &&
                result.normals.is_valid() && result.normals.ndim() == 2 &&
                result.normals.shape()[0] >= 500 && result.normals.shape()[1] == 3) {
                // Slice before transfer. Keep at least 5k samples on large clouds
                // so strong architectural support can still lock live leveling.
                const size_t rows = result.normals.shape()[0];
                const size_t stride = std::max<size_t>(1, rows / 5461);
                const auto normals_cpu = result.normals.slice(0, 0, rows, stride).contiguous().as_device(Device::CPU);
                const auto visual = estimateVisualGravityFromPoses(
                    state.trajectorySamples(), normals_cpu.ptr<float>(), normals_cpu.shape()[0], state.display_rotation);
                if (visual.available && visual.source == GravitySource::VisualNormals)
                    state.gravity_alignment = visual;
            }
        };

        double correction_seconds = 0, evidence_seconds = 0, neighbor_seconds = 0;
        double consolidation_seconds = 0, vote_seconds = 0;
        size_t vote_candidates = 0;
        // Explicitly exclude authoritative LiDAR-supported depths from dense/learned contradiction rejection.
        const bool lidar_authoritative_session =
            state.lidar_rmse_m > 0.0 ||
            state.depth_reflectivity.is_valid() ||
            state.visual_points.is_valid() ||
            state.rig_telemetry.lidar_time_sync_seen ||
            !state.rig_telemetry.lidar_model.empty();
        std::optional<SparseDepthCheck> sparse_check;
        std::shared_ptr<ContradictionGrid> contradiction_grid;
        // Drops the depth that the landmarks contradict before it can form a second surface.
        const auto mask_contradicted_depth = [&](std::vector<DepthFusionInput>& fusion,
                                                 const std::vector<const CachedView*>& sources,
                                                 const std::vector<uint8_t>& depth_corrected) {
            if (lidar_authoritative_session)
                return;
            std::unordered_map<uint32_t, glm::dvec3> landmarks;
            std::vector<SparseCheckView> views;
            views.reserve(fusion.size());
            for (size_t i = 0; i < fusion.size(); ++i) {
                const auto& input = fusion[i];
                const auto& camera = sources[i]->camera;
                std::function<Tensor()> learned_depth;
                const bool use_raw_seed =
                    (i >= depth_corrected.size() || !depth_corrected[i]) &&
                    input.confidence.is_valid() &&
                    sources[i]->learned_refinement_seed.size() == size_t(input.width) * size_t(input.height);
                if (use_raw_seed) {
                    const auto* seed_vec = &sources[i]->learned_refinement_seed;
                    const int w = input.width, h = input.height;
                    learned_depth = [seed_vec, w, h]() {
                        auto t = Tensor::empty_unpinned({size_t(h), size_t(w)});
                        std::copy(seed_vec->begin(), seed_vec->end(), t.ptr<float>());
                        return t;
                    };
                }
                std::function<Tensor()> view_rgb;
                if (input.materialize_rgb) {
                    view_rgb = [fn = input.materialize_rgb]() {
                        auto t = fn();
                        return (t.is_valid() && t.device() != Device::CPU) ? t.as_device(Device::CPU).contiguous() : t;
                    };
                } else if (input.rgb.is_valid()) {
                    view_rgb = [rgb = input.rgb]() {
                        return rgb.device() != Device::CPU ? rgb.as_device(Device::CPU).contiguous() : rgb;
                    };
                }
                Tensor valid_mask;
                if (camera.depth_valid_mask.is_valid() && camera.depth_valid_mask.ndim() == 2 &&
                    camera.depth_valid_mask.shape()[0] == size_t(input.height) &&
                    camera.depth_valid_mask.shape()[1] == size_t(input.width)) {
                    valid_mask = camera.depth_valid_mask.device() != Device::CPU
                                     ? camera.depth_valid_mask.as_device(Device::CPU).contiguous()
                                     : camera.depth_valid_mask;
                }
                views.push_back({.width = input.width,
                                 .height = input.height,
                                 .fx = input.fx,
                                 .fy = input.fy,
                                 .cx = input.cx,
                                 .cy = input.cy,
                                 .rotation = camera.rotation,
                                 .center = camera.center,
                                 .depth = input.materialize_depth ? input.materialize_depth
                                                                  : [depth = input.depth] { return depth; },
                                 .learned_depth = std::move(learned_depth),
                                 .confidence = input.confidence,
                                 .rgb = std::move(view_rgb),
                                 .valid_mask = std::move(valid_mask),
                                 .timestamp = camera.timestamp,
                                 .observer_group = camera.lens_index,
                                 .authoritative_lidar = lidar_authoritative_session});
                if (camera.projected_depth_anchors)
                    for (const auto& anchor : *camera.projected_depth_anchors)
                        landmarks.try_emplace(anchor.landmark_id, anchor.world);
                const auto& ids = camera.depthObservations().landmark_ids;
                if (!camera.depth_anchors.is_valid() || camera.depth_anchors.device() != Device::CPU)
                    continue;
                const auto* xyz = camera.depth_anchors.ptr<float>();
                for (size_t k = 0; k < std::min(ids.size(), camera.depth_anchors.shape()[0]); ++k)
                    landmarks.insert_or_assign(
                        ids[k], camera.rotation * glm::dvec3(xyz[3 * k], xyz[3 * k + 1], xyz[3 * k + 2]) + camera.center);
            }
            std::vector<glm::dvec3> positions;
            positions.reserve(landmarks.size());
            for (const auto& [id, world] : landmarks)
                positions.push_back(world);

            sparse_check.emplace(views, positions, stop);
            if (sparse_check->contradictedViews())
                contradiction_grid = std::make_shared<ContradictionGrid>(views.front().center, span);
            for (size_t i = 0; i < fusion.size(); ++i) {
                if (!sparse_check->contradicted(i))
                    continue;
                auto& input = fusion[i];
                // Materializers can run concurrently and repeatedly. Collect the
                // bounds once per view without retaining the decoded planes.
                auto& view = views[i];
                view.depth = {};
                view.learned_depth = {};
                view.confidence = {};
                view.rgb = {};
                view.valid_mask = {};
                const auto mask = [check = &*sparse_check, i, view, grid = contradiction_grid,
                                   once = std::make_shared<std::once_flag>()](const Tensor& depth) {
                    auto masked = check->maskDepth(i, depth);
                    std::call_once(*once, [&] { grid->record(view, depth, masked); });
                    return masked;
                };
                input.contribution_identity.reset();
                if (input.materialize_depth_normal)
                    input.materialize_depth_normal = [mask, base = input.materialize_depth_normal] {
                        auto planes = base();
                        planes.first = mask(planes.first);
                        return planes;
                    };
                if (input.materialize_depth)
                    input.materialize_depth = [mask, base = input.materialize_depth] { return mask(base()); };
                if (input.depth.is_valid())
                    input.depth = mask(input.depth);
            }
            LOG_INFO("Learned depth disagrees with the landmarks in parts of {} of {} views",
                     sparse_check->contradictedViews(), fusion.size());
        };
        const auto remove_contradicted_points = [&](DepthFusionResult& result) {
            if (lidar_authoritative_session || !sparse_check || !sparse_check->contradictedViews() ||
                stop.stop_requested() || !result.points.is_valid())
                return;
            const size_t count = result.points.shape()[0];
            const auto candidates = contradiction_grid->candidates(result.points, sparse_check->contradictedViews());
            auto flags = [&] {
                const auto subset = candidates.is_valid() ? core::compact_rows_by_mask(result.points, candidates)
                                                          : result.points;
                if (!subset.numel())
                    return std::vector<uint8_t>{};
                const auto xyz = subset.as_device(Device::CPU).contiguous();
                vote_candidates = xyz.numel() / 3;
                const auto began = std::chrono::steady_clock::now();
                auto votes = sparse_check->contradictedPoints({xyz.ptr<float>(), xyz.numel()}, stop);
                vote_seconds = elapsed(began);
                return votes;
            }();
            if (stop.stop_requested() || flags.empty())
                return;
            const size_t kept = count - std::count(flags.begin(), flags.end(), uint8_t{1});
            if (kept == count)
                return;
            if (kept * 4 < count) {
                LOG_WARN("Kept the dense surface although the landmarks contradict {} of its {} points",
                         count - kept, count);
                return;
            }
            auto rejected = Tensor::from_blob(flags.data(), {flags.size()}, Device::CPU, DataType::UInt8)
                                .as_device(result.points.device())
                                .as_dtype(DataType::Bool);
            if (candidates.is_valid() && flags.size() != count) {
                // CUB selection is stable. Map each candidate back to its compact
                // vote without downloading or uploading an index array.
                const auto ranks = candidates.as_dtype(DataType::Int32).cumsum().sub(1).maximum(0);
                rejected = candidates.logical_and(rejected.index_select(0, ranks));
            }
            const auto keep = rejected.logical_not();
            const std::array planes{result.points, result.colors, result.normals};
            auto compact = core::compact_rows_multi_by_mask(planes, keep);
            result.points = std::move(compact[0]);
            result.colors = std::move(compact[1]);
            result.normals = std::move(compact[2]);
            result.output_count = int(kept);
            LOG_INFO("Removed {} of {} dense points that the landmarks contradict", count - kept, count);
        };

        const auto calibrate_learned_fusion_inputs = [&](std::vector<DepthFusionInput>& fusion,
                                                         const std::vector<const CachedView*>& sources) {
            if (lidar_authoritative_session ||
                p.surface_consolidation != SurfaceConsolidationMode::On ||
                p.fusion_consistency.surface_policy != SurfacePolicy::Balanced || fusion.size() < 3)
                return;
            const auto began = std::chrono::steady_clock::now();
            std::atomic<size_t> corrected{0};
            std::vector<uint8_t> corrected_flags(sources.size(), 0);
            parallel_planes(sources.size(), [&](const size_t i) {
                if (stop.stop_requested())
                    return;
                if (correct_learned_depth(fusion[i], *sources[i])) {
                    corrected_flags[i] = 1;
                    corrected.fetch_add(1, std::memory_order_relaxed);
                }
            });
            correction_seconds = elapsed(began);
            LOG_INFO("Validated depth-aware corrections on {} of {} views", corrected.load(), sources.size());
            if (!stop.stop_requested()) {
                const auto evidence_began = std::chrono::steady_clock::now();
                mask_contradicted_depth(fusion, sources, corrected_flags);
                evidence_seconds = elapsed(evidence_began);
            }
        };

        const auto configure_consolidation_parameters = [&](SurfaceConsolidationParameters& parameters) {
            parameters.remove_outliers = p.surface_consolidation == SurfaceConsolidationMode::On;
            if (parameters.remove_outliers) {
                parameters.carve_support_band = 0.030f;
                parameters.carve_see_through_margin = 0.052f;
                parameters.carve_support_band_safety = 1.55f;
            }
        };

        diag.fusion_new_views = new_unfused;
        diag.fusion_dirty_refit = want_rebuild && dirty_refit && bounded_dirty_refit;
        diag.fusion_deferred = request.defer_fusion;

        if (stop.stop_requested()) {
            p.retain_surface(state, diag, diag.surface_stale_for_map_version, publish, "Depth stopped");
        } else if (request.defer_fusion) {
            if (p.have_surface)
                p.retain_surface(state, diag, diag.surface_stale_for_map_version, publish,
                                 std::format("{} depth points retained ({} leftover views inferred; fusion deferred)",
                                             state.depth_point_count, accepted.size()));
            else {
                state.depth_message = std::format("Estimated leftover depth views ({}); fusion deferred", accepted.size());
                ping();
            }
        } else if (accepted.size() < 2 || !std::isfinite(span) || span <= 0) {
            if (finishing_drain)
                throw std::runtime_error("Too few depth views agreed with the tracked map");
            p.retain_surface(state, diag, diag.surface_stale_for_map_version, publish,
                             p.have_surface ? std::format("{} depth points retained ({} checked views, waiting for overlap)",
                                                          state.depth_point_count, accepted.size())
                                            : "Waiting for overlapping depth views");
        } else {
            const auto fuse_began = std::chrono::steady_clock::now();
            bool fused_ok = false;
            std::vector<DepthFusionInput> calibrated_final_fusion;
            try {
                if (want_rebuild) {
                    if (dirty_refit)
                        diag.fusion_stale_views_rebuilt = dirty_refit_views;
                    state.depth_message = "Fusing depth and normals on the GPU";
                    ping();
                    std::vector<const CachedView*> fusion_views(accepted.begin(), accepted.end());
                    std::vector<DepthFusionInput> fusion;
                    fusion.reserve(fusion_views.size());
                    {
                        NvtxRange input_range("depth.fusion_input");
                        for (const auto* v : fusion_views)
                            fusion.push_back(make_fusion_input(*v));
                        if (finishing_drain)
                            calibrate_learned_fusion_inputs(fusion, fusion_views);
                        const auto neighbor_began = std::chrono::steady_clock::now();
                        assign_fusion_neighbors(fusion, fusion_views, float(span));
                        neighbor_seconds = elapsed(neighbor_began);
                    }
                    diag.fusion_input_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fuse_began).count();
                    // The accumulator counts both tables during growth and checks
                    // free memory separately. Leave room for gather and consolidation.
                    if (p.volume.hashMemoryBudgetBytes() == 0) {
                        size_t available = 0, total = 0;
                        if (cudaMemGetInfo(&available, &total) != cudaSuccess)
                            throw std::runtime_error("Cannot query GPU memory for depth fusion");
                        p.volume.setHashMemoryBudgetBytes(total / 2);
                    }
                    auto candidate_volume = p.volume.forkForUpdate();
                    candidate_volume.map_version = diag.map_version;
                    if (state.gravity_alignment.available && gravityDirectionValid(state.gravity_alignment.down_map)) {
                        const glm::dvec3 up = -state.gravity_alignment.down_map;
                        candidate_volume.setUpHint(glm::vec3(float(up.x), float(up.y), float(up.z)));
                    }
                    const bool released_old_gpu =
                        p.volume.hashCapacity() > 0 || (finishing_drain && p.model_ready);
                    if (finishing_drain && p.model_ready)
                        p.release_model();
                    p.volume.releaseHashStorage();
                    if (finishing_drain)
                        p.volume.clearContributionCache();
                    if (released_old_gpu)
                        core::Tensor::trim_memory_pool();
                    DepthFusionResult result;
                    {
                        NvtxRange rebuild_range("depth.fusion_rebuild");
                        result = candidate_volume.rebuild(fusion, float(span), stop, fuse_progress);
                    }
                    diag.fusion_rebuild_seconds = result.seconds;
                    diag.fusion_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fuse_began).count();
                    if (!stop.stop_requested() && result.points.is_valid()) {
                        p.volume = std::move(candidate_volume);
                        p.store_surface(state, diag, result, diag.map_version, state.map_warp_epoch, true, false,
                                        p.make_dependencies(fusion_views, fusion), publish,
                                        std::format("{} depth points from {} checked views", result.points.shape()[0], accepted.size()));
                        fused_ok = true;
                        p.views_since_rebuild = 0;
                        p.last_full_rebuild = std::chrono::steady_clock::now();
                        p.volume.map_version = diag.map_version;
                        for (auto* v : accepted) {
                            v->fused = true;
                            v->fused_pose_rev = v->pose_rev;
                            v->fused_anchors_rev = v->anchors_rev;
                            v->fused_camera = freeze_camera(v->camera, false);
                            v->fused_input_revision = v->input_revision;
                            v->fused_map_version = diag.map_version;
                        }
                        if (final_surface_consolidation)
                            calibrated_final_fusion = std::move(fusion);
                    }
                } else if (consolidate_existing_surface) {
                    NvtxRange consolidation_range("depth.consolidation");
                    const auto consolidation_began = std::chrono::steady_clock::now();
                    if (finishing_drain) {
                        const bool released_gpu = p.model_ready || p.volume.hashCapacity() > 0 ||
                                                  p.volume.cachedContributionBytes() > 0;
                        if (p.model_ready)
                            p.release_model();
                        p.volume.releaseHashStorage();
                        p.volume.clearContributionCache();
                        if (released_gpu)
                            core::Tensor::trim_memory_pool();
                    }
                    DepthFusionResult result;
                    result.points = p.surface_points;
                    result.colors = p.surface_colors;
                    result.normals = p.surface_normals;
                    result.scene_span = float(span);
                    result.voxel_size = p.surface_voxel;
                    result.output_count = int(result.points.shape()[0]);
                    result.fused_views = accepted.size();
                    for (const auto& view : p.surface_views)
                        result.supported_pixels_by_keyframe.emplace_back(view.keyframe_id, view.supported_pixels);
                    std::vector<glm::vec3> camera_centers;
                    camera_centers.reserve(accepted.size());
                    std::vector<DepthFusionInput> fusion;
                    fusion.reserve(accepted.size());
                    for (const auto* view : accepted) {
                        camera_centers.emplace_back(view->camera.center);
                        fusion.push_back(make_fusion_input(*view));
                    }
                    SurfaceConsolidationParameters consolidation_parameters;
                    configure_consolidation_parameters(consolidation_parameters);
                    if (finishing_drain) {
                        const std::vector<const CachedView*> sources(accepted.begin(), accepted.end());
                        calibrate_learned_fusion_inputs(fusion, sources);
                    }
                    update_visual_gravity(result);
                    if (state.gravity_alignment.available && gravityDirectionValid(state.gravity_alignment.down_map)) {
                        const glm::dvec3 up = -state.gravity_alignment.down_map;
                        consolidation_parameters.up_hint = glm::vec3(float(up.x), float(up.y), float(up.z));
                    }
                    state.depth_message = "Carving & consolidating surface...";
                    ping();
                    consolidateDepthSurface(result, camera_centers, float(span), stop, consolidation_parameters, fusion);
                    consolidation_seconds = result.surface_consolidation.seconds;
                    remove_contradicted_points(result);
                    if (!stop.stop_requested())
                        update_visual_gravity(result);
                    diag.fusion_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - consolidation_began).count();
                    if (!stop.stop_requested() && result.points.is_valid()) {
                        const auto producing_map_version = p.surface_map_version;
                        p.store_surface(state, diag, result, producing_map_version, p.surface_warp_epoch, false, false, p.surface_dependencies, publish,
                                        std::format("{} depth points consolidated from {} checked views", result.points.shape()[0], accepted.size()));
                        fused_ok = true;
                    }
                } else if (new_unfused > 0) {
                    if (dirty_refit)
                        diag.surface_stale_for_map_version = true;
                    std::vector<char> new_sources(accepted.size(), 0);
                    for (size_t i = 0; i < accepted.size(); ++i)
                        if (!accepted[i]->fused && accepted[i]->fused_map_version == 0)
                            new_sources[i] = 1;
                    std::vector<int> remap(accepted.size(), -1);
                    std::vector<size_t> subset;
                    std::vector<size_t> add_index;
                    std::vector<DepthFusionInput> fusion;
                    std::vector<const CachedView*> fusion_views;
                    {
                        NvtxRange input_range("depth.fusion_input");
                        const auto neighbors = neighbor_lists(accepted, float(span), &new_sources);
                        auto take = [&](size_t i) {
                            if (remap[i] >= 0)
                                return remap[i];
                            remap[i] = int(subset.size());
                            subset.push_back(i);
                            return remap[i];
                        };
                        for (size_t i = 0; i < accepted.size(); ++i) {
                            if (accepted[i]->fused || accepted[i]->fused_map_version != 0)
                                continue;
                            add_index.push_back(i);
                            take(i);
                            for (int j : neighbors[i])
                                take(size_t(j));
                        }
                        fusion.reserve(subset.size());
                        for (size_t i : subset) {
                            fusion_views.push_back(accepted[i]);
                            auto in = make_fusion_input(*accepted[i]);
                            const auto& nb = neighbors[i];
                            in.neighbor_count = 0;
                            for (const int neighbor : nb) {
                                const int mapped = remap.at(size_t(neighbor));
                                // A supporting map is read by a new source, but its
                                // own neighbors need not be in this incremental
                                // batch. Only the new sources require complete lists.
                                if (mapped < 0) {
                                    if (!accepted[i]->fused && accepted[i]->fused_map_version == 0)
                                        throw std::logic_error("Incremental fusion source is missing its support map");
                                    continue;
                                }
                                if (in.neighbor_count < 8)
                                    in.neighbor_indices[in.neighbor_count++] = mapped;
                            }
                            fusion.push_back(std::move(in));
                        }
                    }
                    bool incremental = true;
                    {
                        NvtxRange integrate_range("depth.fusion_integrate");
                        for (size_t k = 0; k < add_index.size() && incremental; ++k) {
                            incremental = p.volume.integrate(fusion, size_t(remap[add_index[k]]), 1, float(span), stop, fuse_progress);
                            if (incremental && !stop.stop_requested())
                                p.volume.map_version = diag.map_version;
                        }
                    }
                    diag.fusion_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fuse_began).count();
                    if (incremental && !stop.stop_requested()) {
                        NvtxRange gather_range("depth.fusion_gather");
                        auto result = p.volume.gather(stop);
                        result.incremental = true;
                        result.rebuilt = false;
                        if (result.points.is_valid()) {
                            // Upgrade visual upright alignment live from dense architectural surface normals
                            // once enough fused surface exists (never overrides calibrated IMU gravity, and
                            // avoids copying 1M+ normals back to CPU once already firmly locked).
                            const bool normals_locked =
                                state.gravity_alignment.source == GravitySource::VisualNormals &&
                                state.gravity_alignment.samples >= 5000;
                            if (!normals_locked && result.normals.is_valid() && result.normals.ndim() == 2 &&
                                result.normals.shape()[0] >= 1500)
                                update_visual_gravity(result);
                            auto dependencies = p.surface_dependencies;
                            for (auto& dependency : p.make_dependencies(fusion_views, fusion)) {
                                const auto it = std::find_if(dependencies.begin(), dependencies.end(),
                                                             [&](const auto& existing) { return existing.id == dependency.id; });
                                if (it == dependencies.end())
                                    dependencies.push_back(std::move(dependency));
                            }
                            p.store_surface(state, diag, result, diag.map_version, state.map_warp_epoch, false, true, std::move(dependencies), publish,
                                            std::format("{} depth points from {} checked views", result.points.shape()[0], accepted.size()));
                            fused_ok = true;
                            p.views_since_rebuild += add_index.size();
                            for (auto* v : accepted)
                                if (!v->fused && v->fused_map_version == 0) {
                                    v->fused = true;
                                    v->fused_pose_rev = v->pose_rev;
                                    v->fused_anchors_rev = v->anchors_rev;
                                    v->fused_camera = freeze_camera(v->camera, false);
                                    v->fused_input_revision = v->input_revision;
                                    v->fused_map_version = diag.map_version;
                                }
                        }
                    } else {
                        diag.surface_stale_for_map_version = true;
                        p.retain_surface(state, diag, true, publish,
                                         std::format("{} depth points retained (incremental fusion overflow or stop)",
                                                     p.have_surface ? p.surface_points.shape()[0] : 0));
                    }
                } else if (dirty_refit) {
                    diag.surface_stale_for_map_version = true;
                    p.retain_surface(state, diag, true, publish,
                                     std::format("{} depth points retained (map/pose revision pending bounded refusion)",
                                                 p.have_surface ? state.depth_point_count : 0));
                } else if (p.have_surface) {
                    const bool stale = diag.surface_stale_for_map_version;
                    p.retain_surface(state, diag, stale, publish,
                                     std::format("{} depth points from {} checked views{}", p.surface_points.shape()[0], accepted.size(),
                                                 stale ? " (stale map version; last accepted surface retained)" : ""));
                    fused_ok = true;
                }

                if (final_surface_consolidation && p.have_surface && !p.surface_consolidated && !stop.stop_requested()) {
                    NvtxRange consolidation_range("depth.consolidation");
                    const auto consolidation_began = std::chrono::steady_clock::now();
                    if (finishing_drain) {
                        const bool released_gpu = p.model_ready || p.volume.hashCapacity() > 0 ||
                                                  p.volume.cachedContributionBytes() > 0;
                        if (p.model_ready)
                            p.release_model();
                        p.volume.releaseHashStorage();
                        p.volume.clearContributionCache();
                        if (released_gpu)
                            core::Tensor::trim_memory_pool();
                    }
                    DepthFusionResult result;
                    result.points = p.surface_points;
                    result.colors = p.surface_colors;
                    result.normals = p.surface_normals;
                    result.scene_span = float(span);
                    result.voxel_size = p.surface_voxel;
                    result.output_count = int(result.points.shape()[0]);
                    result.fused_views = accepted.size();
                    for (const auto& view : p.surface_views)
                        result.supported_pixels_by_keyframe.emplace_back(view.keyframe_id, view.supported_pixels);
                    std::vector<glm::vec3> camera_centers;
                    camera_centers.reserve(accepted.size());
                    for (const auto* view : accepted)
                        camera_centers.emplace_back(view->camera.center);
                    SurfaceConsolidationParameters consolidation_parameters;
                    configure_consolidation_parameters(consolidation_parameters);
                    std::vector<DepthFusionInput> fusion;
                    if (calibrated_final_fusion.size() == accepted.size()) {
                        fusion = std::move(calibrated_final_fusion);
                    } else {
                        fusion.reserve(accepted.size());
                        for (const auto* view : accepted)
                            fusion.push_back(make_fusion_input(*view));
                        if (finishing_drain) {
                            const std::vector<const CachedView*> sources(accepted.begin(), accepted.end());
                            calibrate_learned_fusion_inputs(fusion, sources);
                        }
                    }
                    update_visual_gravity(result);
                    if (state.gravity_alignment.available && gravityDirectionValid(state.gravity_alignment.down_map)) {
                        const glm::dvec3 up = -state.gravity_alignment.down_map;
                        consolidation_parameters.up_hint = glm::vec3(float(up.x), float(up.y), float(up.z));
                    }
                    state.depth_message = "Carving & consolidating surface...";
                    ping();
                    consolidateDepthSurface(result, camera_centers, float(span), stop, consolidation_parameters, fusion);
                    consolidation_seconds = result.surface_consolidation.seconds;
                    remove_contradicted_points(result);
                    if (!stop.stop_requested())
                        update_visual_gravity(result);
                    diag.fusion_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - consolidation_began).count();
                    double refine_sup_sum = 0.0;
                    size_t refine_sup_n = 0;
                    for (const auto& rec : diag.learned_depth_refinement) {
                        if (rec.refined) {
                            refine_sup_sum += rec.supported_fraction;
                            ++refine_sup_n;
                        }
                    }
                    const double refine_sup_pct = refine_sup_n > 0 ? (100.0 * refine_sup_sum / double(refine_sup_n)) : 0.0;
                    const std::string_view graph_reason_sv = diag.graph_reason;
                    const std::string_view graph_status = [&]() -> std::string_view {
                        if (graph_reason_sv.empty())
                            return "none";
                        const auto sp = graph_reason_sv.find(' ');
                        return sp == std::string_view::npos ? graph_reason_sv : graph_reason_sv.substr(0, sp);
                    }();
                    const double total_depth_seconds =
                        diag.inference_seconds + diag.affine_seconds + diag.graph_seconds +
                        diag.validation_seconds + diag.learned_depth_refinement_seconds +
                        diag.fusion_rebuild_seconds + result.surface_consolidation.seconds;
                    const size_t carved_removed =
                        result.surface_consolidation.carving_see_through_removed +
                        result.surface_consolidation.carving_tube_removed +
                        result.surface_consolidation.minor_mode_removed;
                    LOG_INFO("Final depth consolidation: {} pts from {} views in {:.2f}s "
                             "(graph={}, carved={}, free_space_rm={})",
                             result.points.is_valid() ? result.points.shape()[0] : size_t(0),
                             accepted.size(),
                             total_depth_seconds,
                             graph_status,
                             carved_removed,
                             result.surface_consolidation.free_space_removed);
                    LOG_DEBUG("Final depth consolidation details: graph='{}', refine_attempts={} [mean_sup={:.1f}%], "
                              "anchor_dep={}, see_through_rm={}, tube_rm={}, minor_rm={}, free_rm={}, "
                              "tube_r={:.4f} [{}], clearance={:.4f}, t_infer={:.2f}s, t_affine={:.2f}s, "
                              "t_graph={:.2f}s, t_mvs={:.2f}s, t_rebuild={:.2f}s, t_cons={:.2f}s",
                              diag.graph_reason.empty() ? "none" : diag.graph_reason,
                              diag.learned_depth_refinement_attempts,
                              refine_sup_pct,
                              diag.fusion_anchor_deposits,
                              result.surface_consolidation.carving_see_through_removed,
                              result.surface_consolidation.carving_tube_removed,
                              result.surface_consolidation.minor_mode_removed,
                              result.surface_consolidation.free_space_removed,
                              result.surface_consolidation.carving_tube_radius,
                              result.surface_consolidation.carving_tube_radius_source,
                              result.surface_consolidation.carving_clearance,
                              diag.inference_seconds,
                              diag.affine_seconds,
                              diag.graph_seconds + diag.validation_seconds,
                              diag.learned_depth_refinement_seconds,
                              diag.fusion_rebuild_seconds,
                              result.surface_consolidation.seconds);
                    if (!stop.stop_requested() && result.points.is_valid()) {
                        // store_surface clears rebuild and support counters; preserve them across consolidation.
                        const bool fusion_rebuilt = diag.fusion_rebuilt;
                        const double fusion_rebuild_seconds = diag.fusion_rebuild_seconds;
                        const auto zero_sup = diag.fusion_pixels_with_zero_support;
                        const auto one_sup = diag.fusion_pixels_with_one_support;
                        const auto two_sup = diag.fusion_pixels_with_two_or_more_supports;
                        const auto single_dep = diag.fusion_single_support_deposited;
                        const auto drop_single = diag.fusion_pixels_dropped_single_support;
                        const auto drop_3pct = diag.fusion_pixels_dropped_three_percent;
                        const auto anchor_dep = diag.fusion_anchor_deposits;
                        p.store_surface(state, diag, result, p.surface_map_version, p.surface_warp_epoch, false, false, p.surface_dependencies, publish,
                                        std::format("{} depth points consolidated from {} checked views", result.points.shape()[0], accepted.size()));
                        diag.fusion_rebuilt = fusion_rebuilt;
                        diag.fusion_rebuild_seconds = fusion_rebuild_seconds;
                        diag.fusion_pixels_with_zero_support = zero_sup;
                        diag.fusion_pixels_with_one_support = one_sup;
                        diag.fusion_pixels_with_two_or_more_supports = two_sup;
                        diag.fusion_single_support_deposited = single_dep;
                        diag.fusion_pixels_dropped_single_support = drop_single;
                        diag.fusion_pixels_dropped_three_percent = drop_3pct;
                        diag.fusion_anchor_deposits = anchor_dep;
                        state.fusion_rebuilt = fusion_rebuilt;
                        state.fusion_rebuild_seconds = fusion_rebuild_seconds;
                        fused_ok = true;
                    }
                }
            } catch (const std::exception& error) {
                diag.fusion_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fuse_began).count();
                diag.fusion_failure = error.what();
                p.record_fusion_failure(error, state, diag);
                if (finishing_drain)
                    throw;
                diag.surface_stale_for_map_version = true;
                p.retain_surface(state, diag, true, publish,
                                 std::format("Depth fusion deferred ({}); last accepted surface retained", error.what()));
            }
            if (!fused_ok && p.have_surface && !diag.previous_surface_retained)
                p.retain_surface(state, diag, diag.surface_stale_for_map_version, publish, "Depth retained previous surface");
        }

        if (stop.stop_requested())
            p.retain_surface(state, diag, diag.surface_stale_for_map_version, publish, "Depth stopped");
        diag.idle = !remaining_infer && !stop.stop_requested();
        diag.step_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - step_began).count();
        p.total_seconds += diag.step_seconds;
        state.depth_seconds = p.total_seconds;
        state.depth_accepted = p.accepted_views().size();
        if (diag.graph_decision == DepthDecision::Rejected && p.have_surface && state.depth_message.find("retained") == std::string::npos)
            state.depth_message = std::format("{} · graph {}", state.depth_message, diag.graph_reason);
        const auto cleanup_began = std::chrono::steady_clock::now();
        if (finishing_drain)
            p.release_refinement_captures();
        else
            p.release_diagnostic_refinement_witnesses();
        diag.learned_refinement_capture_bytes = p.retained_refinement_capture_bytes();
        diag.memory = p.memory_accounting();
        if (p.release_fused_host_storage(diag.memory.total_bytes, finishing_drain))
            diag.memory = p.memory_accounting();
        if (diag.memory.total_bytes > kDepthHostMemoryLimitBytes)
            throw DepthFatalError(std::format(
                "Depth host cache is {} bytes for {} views after compressing fused planes (limit {} bytes). "
                "Stop the capture; a longer clip needs a higher bound or a spilled archive.",
                diag.memory.total_bytes, diag.memory.cached_views, kDepthHostMemoryLimitBytes));
        state.depth_memory_rectified_rgb_bytes = diag.memory.rectified_rgb_bytes;
        state.depth_memory_raw_depth_bytes = diag.memory.raw_depth_bytes;
        state.depth_memory_accepted_depth_bytes = diag.memory.accepted_depth_bytes;
        state.depth_memory_learned_payload_bytes = diag.memory.learned_payload_bytes;
        state.depth_memory_refinement_bytes = diag.memory.refinement_seed_witness_bytes;
        state.depth_memory_fusion_bytes = diag.memory.fusion_contribution_cache_bytes;
        state.depth_memory_total_bytes = diag.memory.total_bytes + state.depth_memory_keyframe_preview_bytes;
        state.depth_memory_cached_views = diag.memory.cached_views;
        state.depth_memory_evicted_views = diag.memory.evicted_views;
        flush_ping();
        if (request.defer_fusion) {
            LOG_DEBUG("Deferred depth batch: {} inferred, {} cached, wall={:.3f}s, inference={:.3f}s, cleanup={:.3f}s",
                      inferred, p.cache.size(), elapsed(step_began), diag.inference_seconds, elapsed(cleanup_began));
        } else if (finishing_drain) {
            LOG_INFO("Final depth step: wall={:.3f}s, pre_graph={:.3f}s, graph={:.3f}s, mvs={:.3f}s ({} attempts), "
                     "correction={:.3f}s, evidence={:.3f}s, neighbors={:.3f}s, rebuild={:.3f}s, "
                     "consolidation={:.3f}s, point_votes={:.3f}s ({} candidates), cleanup={:.3f}s",
                     elapsed(step_began), std::chrono::duration<double>(graph_began - step_began).count(), graph_wall,
                     diag.learned_depth_refinement_seconds + diag.learned_depth_refinement_cpu_seconds,
                     diag.learned_depth_refinement_attempts, correction_seconds, evidence_seconds, neighbor_seconds,
                     diag.fusion_rebuild_seconds, consolidation_seconds, vote_seconds, vote_candidates, elapsed(cleanup_began));
        }
        p.last = diag;
        return diag;
    }

    std::shared_ptr<std::vector<uint8_t>> buildConfirmedSkyMask(
        const float* sky_prob,
        const float* raw_depth,
        const uint8_t* domain_mask,
        const int width,
        const int height,
        const float sky_threshold,
        const float edge_rel_lo) {
        if (!sky_prob || !raw_depth || width <= 0 || height <= 0 ||
            !std::isfinite(sky_threshold) || sky_threshold <= 0.0f ||
            !std::isfinite(edge_rel_lo) || edge_rel_lo < 0.0f) {
            return {};
        }
        // Match Da3Metric non-sky transition [sky_threshold - 0.05, sky_threshold + 0.05] -> [1, 0]:
        // confirmed sky corresponds to non-sky <= 0.05 (sky >= sky_threshold + 0.045), restricted
        // strictly to valid non-excluded camera pixels that are NOT depth-edge-suppressed
        // (matching suppress_depth_edges 4-neighbor relative jump gate rel_lo = 0.06f).
        const float sky_cutoff = sky_threshold + 0.045f;
        const size_t w = static_cast<size_t>(width);
        const size_t h = static_cast<size_t>(height);
        const size_t count = w * h;
        auto sky_buf = std::make_shared<std::vector<uint8_t>>(count, uint8_t{0});
        size_t sky_pixels = 0;
        for (size_t y = 0; y < h; ++y) {
            const size_t row = y * w;
            for (size_t x = 0; x < w; ++x) {
                const size_t i = row + x;
                if (domain_mask && domain_mask[i] == 0)
                    continue;
                const float zc = raw_depth[i];
                if (!std::isfinite(zc) || !(zc > 0.0f))
                    continue;
                const float s = sky_prob[i];
                if (!std::isfinite(s) || s < sky_cutoff)
                    continue;
                float max_rel = 0.0f;
                const auto check_nbr = [&](const size_t nidx) {
                    const float zn = raw_depth[nidx];
                    if (std::isfinite(zn) && zn > 0.0f) {
                        const float denom = std::max(std::min(zc, zn), 1e-6f);
                        max_rel = std::max(max_rel, std::abs(zn - zc) / denom);
                    }
                };
                if (x > 0)
                    check_nbr(i - 1);
                if (x + 1 < w)
                    check_nbr(i + 1);
                if (y > 0)
                    check_nbr(i - w);
                if (y + 1 < h)
                    check_nbr(i + w);
                if (max_rel > edge_rel_lo)
                    continue;
                (*sky_buf)[i] = 1u;
                ++sky_pixels;
            }
        }
        return sky_pixels > 0 ? std::move(sky_buf) : std::shared_ptr<std::vector<uint8_t>>{};
    }

    namespace {
        Tensor recomputeDepthNormalsCpu(const Tensor& depth, const Tensor& orig_normal,
                                        const int w, const int h,
                                        const float fx, const float fy, const float cx, const float cy) {
            const size_t pixels = size_t(w) * size_t(h);
            const float* z = depth.ptr<float>();
            const bool have_orig = orig_normal.is_valid() && orig_normal.device() == Device::CPU &&
                                   orig_normal.is_contiguous() && orig_normal.dtype() == DataType::Float32 &&
                                   orig_normal.numel() == pixels * 3;
            const float* on = have_orig ? orig_normal.ptr<float>() : nullptr;
            auto out = Tensor::empty_unpinned({size_t(h), size_t(w), size_t(3)});
            float* dst = out.ptr<float>();
            if (have_orig)
                std::memcpy(dst, on, pixels * 3 * sizeof(float));
            else
                std::memset(dst, 0, pixels * 3 * sizeof(float));
            const float inv_fx = 1.0f / fx;
            const float inv_fy = 1.0f / fy;
            // Fusion uploads materialize one view at a time. Rows read only
            // the immutable depth plane and write disjoint normal triples.
            tbb::parallel_for(1, h - 1, [&](const int y) {
                for (int x = 1; x < w - 1; ++x) {
                    const size_t i = size_t(y) * size_t(w) + size_t(x);
                    const float zc = z[i];
                    if (!(zc > 0.f && std::isfinite(zc)))
                        continue;
                    auto try_span = [&](const int step, const float max_rel, glm::vec3& n_out) -> bool {
                        const float zl = z[i - size_t(step)];
                        const float zr = z[i + size_t(step)];
                        const float zu = z[i - size_t(step) * size_t(w)];
                        const float zd = z[i + size_t(step) * size_t(w)];
                        if (!(zl > 0.f && zr > 0.f && zu > 0.f && zd > 0.f))
                            return false;
                        const float jump = std::max({std::abs(zl - zc), std::abs(zr - zc),
                                                     std::abs(zu - zc), std::abs(zd - zc)});
                        if (jump > max_rel * zc)
                            return false;
                        const float dx = (float(x) - cx) * inv_fx;
                        const float dy = (float(y) - cy) * inv_fy;
                        const float dx_l = (float(x - step) - cx) * inv_fx;
                        const float dx_r = (float(x + step) - cx) * inv_fx;
                        const float dy_u = (float(y - step) - cy) * inv_fy;
                        const float dy_d = (float(y + step) - cy) * inv_fy;
                        const glm::vec3 tx(dx_r * zr - dx_l * zl, dy * (zr - zl), zr - zl);
                        const glm::vec3 ty(dx * (zd - zu), dy_d * zd - dy_u * zu, zd - zu);
                        glm::vec3 n = glm::cross(ty, tx);
                        const float l2 = glm::dot(n, n);
                        if (!(l2 > 1e-12f && std::isfinite(l2)))
                            return false;
                        n *= 1.0f / std::sqrt(l2);
                        const glm::vec3 pc(dx * zc, dy * zc, zc);
                        if (glm::dot(n, pc) > 0.f)
                            n = -n;
                        n_out = n;
                        return true;
                    };
                    glm::vec3 n_new;
                    const bool can_span2 = (x >= 2 && x < w - 2 && y >= 2 && y < h - 2);
                    if ((can_span2 && try_span(2, 0.045f, n_new)) || try_span(1, 0.045f, n_new)) {
                        dst[3 * i + 0] = n_new.x;
                        dst[3 * i + 1] = n_new.y;
                        dst[3 * i + 2] = n_new.z;
                    }
                }
            });
            return out;
        }

        struct CompactDepthCorrection {
            static constexpr int kCols = 9;
            static constexpr int kRows = 7;
            static constexpr int kDepthBins = 4;
            enum class Mode : uint8_t { NormalsOnly,
                                        InvAffine,
                                        Field };
            Mode mode = Mode::NormalsOnly;
            int width = 0, height = 0;
            float fx = 0.f, fy = 0.f, cx = 0.f, cy = 0.f;
            double p_eff = 1.0;
            double q_eff = 0.0;
            double lz_lo = 0.0;
            double sz = 0.0;
            std::vector<double> field; // Empty unless mode == Mode::Field (~2 KiB).

            [[nodiscard]] double evalStage1(const double z) const noexcept {
                const double inv_z = p_eff / z + q_eff;
                if (!(inv_z > 1e-9 && std::isfinite(inv_z)))
                    return z * std::exp(0.35);
                const double z_out = 1.0 / inv_z;
                // Keep exact projective planarity across the entire scene depth span while
                // smoothly clamping only out-of-range horizon/sky pixels.
                const double lo = z * std::exp(-0.35);
                const double hi = z * std::exp(0.35);
                return std::clamp(z_out, lo, hi);
            }

            [[nodiscard]] double evalField(const int x, const int y, const double z) const noexcept {
                const double z1 = evalStage1(z);
                if (field.size() != size_t(kCols * kRows * kDepthBins))
                    return z1;
                const double u = double(kCols - 1) * double(x) / double(width);
                const double v = double(kRows - 1) * double(y) / double(height);
                const int ix = std::clamp(int(u), 0, kCols - 2);
                const int iy = std::clamp(int(v), 0, kRows - 2);
                const double wz_raw = (std::log(z) - lz_lo) * sz;
                const int iz = std::clamp(int(std::floor(wz_raw)), 0, kDepthBins - 2);
                const double fx_i = std::clamp(u - ix, 0.0, 1.0);
                const double fy_i = std::clamp(v - iy, 0.0, 1.0);
                const double fz_i = std::clamp(wz_raw - iz, 0.0, 1.0);
                const auto slice = [&](const int bin) {
                    const int i = (bin * kRows + iy) * kCols + ix;
                    return std::lerp(std::lerp(field[size_t(i)], field[size_t(i + 1)], fx_i),
                                     std::lerp(field[size_t(i + kCols)], field[size_t(i + kCols + 1)], fx_i), fy_i);
                };
                const double rem = std::clamp(std::lerp(slice(iz), slice(iz + 1), fz_i), -0.20, 0.20);
                const double z_out = z1 * std::exp(rem);
                const double ratio = std::clamp(z_out / z, std::exp(-0.30), std::exp(0.30));
                return z * ratio;
            }

            [[nodiscard]] Tensor applyDepth(const Tensor& raw_depth, const Tensor& conf_t) const {
                if (mode == Mode::NormalsOnly)
                    return raw_depth;
                const size_t pixels = size_t(width) * size_t(height);
                const float* z = raw_depth.ptr<float>();
                const float* conf =
                    (conf_t.is_valid() && conf_t.device() == Device::CPU && conf_t.is_contiguous() &&
                     conf_t.dtype() == DataType::Float32 && conf_t.numel() == pixels)
                        ? conf_t.ptr<float>()
                        : nullptr;
                auto corrected = Tensor::empty_unpinned({size_t(height), size_t(width)});
                float* out = corrected.ptr<float>();
                for (int y = 0; y < height; ++y) {
                    const size_t row = size_t(y) * size_t(width);
                    for (int x = 0; x < width; ++x) {
                        const size_t i = row + size_t(x);
                        const float zi = z[i];
                        if ((conf != nullptr && conf[i] > 0.f) || !(zi > 0.f && std::isfinite(zi))) {
                            out[i] = zi;
                        } else if (mode == Mode::Field) {
                            out[i] = float(evalField(x, y, double(zi)));
                        } else {
                            out[i] = float(evalStage1(double(zi)));
                        }
                    }
                }
                return corrected;
            }
        };
    } // namespace

    LearnedDepthCorrectionReport applyValidatedLearnedDepthCorrection(
        DepthFusionInput& input,
        const CameraSample& camera,
        const std::span<const float> seed_depth,
        const bool refresh_mvs_normals_when_rejected) {
        LearnedDepthCorrectionReport report;
        if (input.width <= 0 || input.height <= 0 || !(input.fx > 0.f && input.fy > 0.f))
            return report;
        const size_t pixels = size_t(input.width) * size_t(input.height);
        Tensor depth_t;
        if (input.materialize_depth) {
            depth_t = input.materialize_depth();
        } else if (input.materialize_depth_normal) {
            depth_t = input.materialize_depth_normal().first;
        } else {
            depth_t = input.depth;
        }
        if (!depth_t.is_valid() || depth_t.device() != Device::CPU || !depth_t.is_contiguous() ||
            depth_t.dtype() != DataType::Float32 || depth_t.numel() != pixels)
            return report;

        const float* z = depth_t.ptr<float>();
        const bool have_conf = input.confidence.is_valid() && input.confidence.device() == Device::CPU &&
                               input.confidence.is_contiguous() && input.confidence.dtype() == DataType::Float32 &&
                               input.confidence.numel() == pixels;
        const float* conf = have_conf ? input.confidence.ptr<float>() : nullptr;
        const bool have_seed = seed_depth.size() == pixels;
        const float* seed_z = have_seed ? seed_depth.data() : z;
        const uint8_t* valid_mask =
            (camera.depth_valid_mask.is_valid() && camera.depth_valid_mask.device() == Device::CPU &&
             camera.depth_valid_mask.dtype() == DataType::UInt8 && camera.depth_valid_mask.ndim() == 2 &&
             camera.depth_valid_mask.shape()[0] == size_t(input.height) &&
             camera.depth_valid_mask.shape()[1] == size_t(input.width))
                ? camera.depth_valid_mask.ptr<uint8_t>()
                : nullptr;

        auto install_lazy = [&](std::shared_ptr<const CompactDepthCorrection> model) {
            auto base_dn = std::move(input.materialize_depth_normal);
            auto base_d = std::move(input.materialize_depth);
            auto eager_d = std::move(input.depth);
            auto eager_n = std::move(input.normal);
            auto conf_copy = input.confidence;
            input.contribution_identity.reset();
            input.depth = {};
            input.normal = {};
            input.materialize_depth = [model, base_dn, base_d, eager_d, conf_copy]() -> Tensor {
                Tensor raw_d = base_d ? base_d() : (base_dn ? base_dn().first : eager_d);
                if (!raw_d.is_valid())
                    return {};
                if (raw_d.device() != Device::CPU)
                    raw_d = raw_d.to(Device::CPU);
                if (!raw_d.is_contiguous())
                    raw_d = raw_d.contiguous();
                return model->applyDepth(raw_d, conf_copy);
            };
            input.materialize_depth_normal = [model, base_dn, base_d, eager_d, eager_n, conf_copy]() -> std::pair<Tensor, Tensor> {
                auto planes = base_dn ? base_dn() : std::pair{base_d ? base_d() : eager_d, eager_n};
                Tensor raw_d = std::move(planes.first);
                Tensor raw_n = std::move(planes.second);
                if (!raw_d.is_valid())
                    return {};
                if (raw_d.device() != Device::CPU)
                    raw_d = raw_d.to(Device::CPU);
                if (!raw_d.is_contiguous())
                    raw_d = raw_d.contiguous();
                Tensor out_d = model->applyDepth(raw_d, conf_copy);
                if (raw_n.is_valid()) {
                    if (raw_n.device() != Device::CPU)
                        raw_n = raw_n.to(Device::CPU);
                    if (!raw_n.is_contiguous())
                        raw_n = raw_n.contiguous();
                }
                Tensor out_n = recomputeDepthNormalsCpu(
                    out_d, raw_n, model->width, model->height, model->fx, model->fy, model->cx, model->cy);
                return {std::move(out_d), std::move(out_n)};
            };
        };

        auto finish_rejected = [&]() -> LearnedDepthCorrectionReport {
            if (!input.monocular && conf != nullptr && refresh_mvs_normals_when_rejected) {
                auto model = std::make_shared<CompactDepthCorrection>();
                model->mode = CompactDepthCorrection::Mode::NormalsOnly;
                model->width = input.width;
                model->height = input.height;
                model->fx = input.fx;
                model->fy = input.fy;
                model->cx = input.cx;
                model->cy = input.cy;
                install_lazy(std::move(model));
            }
            return report;
        };

        struct Sample {
            int x, y;
            double u, v, pred_z, ref_z, log_z, residual;
        };
        std::vector<Sample> train, validation;
        constexpr int cols = CompactDepthCorrection::kCols;
        constexpr int rows = CompactDepthCorrection::kRows;
        constexpr int depth_bins = CompactDepthCorrection::kDepthBins;
        const double sx = double(cols - 1) / double(input.width);
        const double sy = double(rows - 1) / double(input.height);

        std::unordered_set<uint64_t> seen_phys, seen_lm;
        if (camera.depth_anchors.is_valid() && camera.depth_anchors.shape()[0] > 0) {
            const auto& obs = camera.depthObservations();
            const auto* xyz = camera.depth_anchors.ptr<float>();
            for (size_t i = 0; i < camera.depth_anchors.shape()[0]; ++i) {
                if (i >= obs.physical_observation_ids.size() || !seen_phys.insert(obs.physical_observation_ids[i]).second)
                    continue;
                if (i < obs.landmark_ids.size())
                    seen_lm.insert(obs.landmark_ids[i]);
                const glm::dvec3 pc(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]);
                const glm::dvec3 sample_ray =
                    (camera.depth_rectified && i < obs.observed_bearings.size()) ? obs.observed_bearings[i] : pc;
                int x, y;
                if (!(pc.z > 0 && std::isfinite(pc.z)) ||
                    !project(input.width, input.height, input.fx, input.fy, input.cx, input.cy, sample_ray, x, y))
                    continue;
                const size_t idx = size_t(y) * size_t(input.width) + size_t(x);
                if (valid_mask && !valid_mask[idx])
                    continue;
                const double pred = seed_z[idx];
                if (!(pred > 0 && std::isfinite(pred)))
                    continue;
                auto& set = physical_observation_held_out(obs, i) ? validation : train;
                set.push_back({x, y, sx * x, sy * y, pred, pc.z, std::log(pred), std::log(pc.z / pred)});
            }
        }
        if (camera.projected_depth_anchors && !camera.projected_depth_anchors->empty()) {
            for (const auto& anchor : *camera.projected_depth_anchors) {
                if (!anchor.source_physical_observation_id ||
                    seen_lm.contains(anchor.landmark_id) ||
                    seen_phys.contains(anchor.source_physical_observation_id))
                    continue;
                seen_lm.insert(anchor.landmark_id);
                seen_phys.insert(anchor.source_physical_observation_id);
                const auto pc = glm::transpose(camera.rotation) * (anchor.world - camera.center);
                int x = 0, y = 0;
                if (!(pc.z > 0 && std::isfinite(pc.z)) ||
                    !project(input.width, input.height, input.fx, input.fy, input.cx, input.cy, pc, x, y))
                    continue;
                const size_t idx = size_t(y) * size_t(input.width) + size_t(x);
                if (valid_mask && !valid_mask[idx])
                    continue;
                const double pred = seed_z[idx];
                if (!(pred > 0 && std::isfinite(pred)))
                    continue;
                const bool holdout = mix64(anchor.source_physical_observation_id) % 5 == 0;
                (holdout ? validation : train).push_back({x, y, sx * x, sy * y, pred, pc.z, std::log(pred), std::log(pc.z / pred)});
            }
        }

        // Spatially stratified MVS anchor sampling over a 16x12 grid so upper-half dense regions
        // never exhaust the sample budget before lower-half floor/wall regions are represented,
        // and sparse MVS pixels inside a cell are never skipped by a blind grid stride.
        if (conf != nullptr && have_seed) {
            constexpr int kGridCols = 16;
            constexpr int kGridRows = 12;
            const size_t max_mvs = input.monocular ? 512 : 1024;
            const size_t cell_quota = std::max<size_t>(4, (max_mvs + kGridCols * kGridRows - 1) / (kGridCols * kGridRows));
            std::vector<std::pair<int, int>> cell_candidates;
            for (int cy = 0; cy < kGridRows; ++cy) {
                const int y0 = (cy * input.height) / kGridRows;
                const int y1 = ((cy + 1) * input.height) / kGridRows;
                if (y1 <= y0)
                    continue;
                for (int cx = 0; cx < kGridCols; ++cx) {
                    const int x0 = (cx * input.width) / kGridCols;
                    const int x1 = ((cx + 1) * input.width) / kGridCols;
                    if (x1 <= x0)
                        continue;
                    cell_candidates.clear();
                    for (int y = y0; y < y1; ++y) {
                        const size_t row = size_t(y) * size_t(input.width);
                        for (int x = x0; x < x1; ++x) {
                            const size_t idx = row + size_t(x);
                            if (conf[idx] != 1.f || (valid_mask && !valid_mask[idx]))
                                continue;
                            const double sz_val = seed_z[idx];
                            const double mz_val = z[idx];
                            if (!(sz_val > 0 && std::isfinite(sz_val) && mz_val > 0 && std::isfinite(mz_val)))
                                continue;
                            cell_candidates.emplace_back(x, y);
                        }
                    }
                    if (cell_candidates.empty())
                        continue;
                    const size_t take = std::min(cell_quota, cell_candidates.size());
                    for (size_t k = 0; k < take; ++k) {
                        const size_t pick = (take == cell_candidates.size())
                                                ? k
                                                : ((k * cell_candidates.size()) / take);
                        const auto [x, y] = cell_candidates[pick];
                        const size_t idx = size_t(y) * size_t(input.width) + size_t(x);
                        const double sz_val = seed_z[idx];
                        const double mz_val = z[idx];
                        const bool holdout = (k % 5) == 0;
                        (holdout ? validation : train)
                            .push_back({x, y, sx * x, sy * y, sz_val, mz_val, std::log(sz_val), std::log(mz_val / sz_val)});
                        if (y >= input.height / 2)
                            ++report.lower_half_mvs_samples;
                    }
                }
            }
        }

        report.train_samples = train.size();
        report.validation_samples = validation.size();
        if (train.size() < 64 || validation.size() < 16)
            return finish_rejected();

        // Scan valid unrefined depth range so Stage 1 can shrink linearly into bounds without
        // per-pixel clamping kinks (preserving 100% projective planarity across all surfaces).
        double z_min = std::numeric_limits<double>::infinity();
        double z_max = 0.0;
        for (size_t i = 0; i < pixels; ++i) {
            if (conf != nullptr && conf[i] > 0.f)
                continue;
            const double zi = z[i];
            if (zi > 0.0 && std::isfinite(zi)) {
                z_min = std::min(z_min, zi);
                z_max = std::max(z_max, zi);
            }
        }
        if (!(z_max > 0.0) || !std::isfinite(z_min))
            return finish_rejected();

        std::vector<double> train_lz;
        train_lz.reserve(train.size());
        for (const auto& s : train)
            train_lz.push_back(s.log_z);
        std::sort(train_lz.begin(), train_lz.end());
        const double lz_lo = train_lz[train_lz.size() / 10];
        const double lz_hi = train_lz[(train_lz.size() * 9) / 10];
        const double lz_mid = train_lz[train_lz.size() / 2];
        const double lz_span = std::max(0.25, lz_hi - lz_lo);
        const double d_mid = std::exp(-lz_mid);

        // Stage 1: Plane-preserving inverse-depth affine calibration: 1/z' = p * (1/z) + q.
        // Because inverse depth of any 3D plane is affine in image coordinates (u, v),
        // an unclipped affine map on 1/z preserves every floor, ceiling, and wall exactly.
        double dp = 0.0, q = 0.0;
        for (int iter = 0; iter < 6; ++iter) {
            double h00 = 1.0;
            double h01 = 0.0;
            double h11 = 1.0 / std::max(1e-6, d_mid * d_mid);
            double b0 = 0.0, b1 = 0.0;
            for (const auto& s : train) {
                const double x0 = s.ref_z / s.pred_z; // d_pred / d_ref
                const double x1 = s.ref_z;            // 1 / d_ref
                const double target = 1.0 - x0;
                const double pred = dp * x0 + q * x1;
                const double r = pred - target;
                const double w = 1.0 / (1.0 + 100.0 * r * r);
                h00 += w * x0 * x0;
                h01 += w * x0 * x1;
                h11 += w * x1 * x1;
                b0 += w * x0 * target;
                b1 += w * x1 * target;
            }
            const double det = h00 * h11 - h01 * h01;
            if (!(det > 1e-12))
                break;
            dp = (h11 * b0 - h01 * b1) / det;
            q = (-h01 * b0 + h00 * b1) / det;
        }
        // Linearly shrink (dp, q) toward (0, 0) until the supported scene depth range
        // [z_bound_lo, z_bound_hi] stays strictly within [exp(-0.28), exp(+0.28)] without per-pixel
        // clamping kinks on real surfaces. Using the anchor depth envelope rather than the single
        // farthest horizon/sky pixel prevents oblique aerial horizons from shrinking q to zero.
        const double z_bound_lo = std::max(z_min, std::exp(lz_lo - 0.35));
        const double z_bound_hi = std::min(z_max, std::exp(lz_hi + 0.35));
        double shrink = 1.0;
        const auto bound_delta = [&](const double delta, const double lo_d, const double hi_d) {
            if (delta > hi_d && delta > 1e-12)
                shrink = std::min(shrink, hi_d / delta);
            else if (delta < lo_d && delta < -1e-12)
                shrink = std::min(shrink, lo_d / delta);
        };
        const double ratio_lo = std::exp(-0.28) - 1.0;
        const double ratio_hi = std::exp(0.28) - 1.0;
        bound_delta(dp, -0.25, 0.35);
        bound_delta(dp + q * z_bound_lo, ratio_lo, ratio_hi);
        bound_delta(dp + q * z_bound_hi, ratio_lo, ratio_hi);
        shrink = std::clamp(shrink, 0.0, 1.0);
        const double p_eff = 1.0 + shrink * dp;
        const double q_eff = shrink * q;
        report.inv_depth_scale = p_eff;
        report.inv_depth_shift = q_eff;

        CompactDepthCorrection stage1_model;
        stage1_model.mode = CompactDepthCorrection::Mode::InvAffine;
        stage1_model.width = input.width;
        stage1_model.height = input.height;
        stage1_model.fx = input.fx;
        stage1_model.fy = input.fy;
        stage1_model.cx = input.cx;
        stage1_model.cy = input.cy;
        stage1_model.p_eff = p_eff;
        stage1_model.q_eff = q_eff;

        // Stage 2: Smooth 3D residual grid over Stage 1 residuals (strictly gated below).
        const double sz = double(depth_bins - 1) / lz_span;
        CompactDepthCorrection stage2_model = stage1_model;
        stage2_model.mode = CompactDepthCorrection::Mode::Field;
        stage2_model.lz_lo = lz_lo;
        stage2_model.sz = sz;
        stage2_model.field.assign(size_t(cols * rows * depth_bins), 0.0);
        for (int d = 0; d < depth_bins; ++d) {
            const double node_lz = lz_lo + (double(d) / double(depth_bins - 1)) * lz_span;
            for (int y = 0; y < rows; ++y) {
                for (int x = 0; x < cols; ++x) {
                    double sum = 0.0, mass = 2.0;
                    for (const auto& s : train) {
                        const double z1 = stage1_model.evalStage1(s.pred_z);
                        const double rem = std::log(s.ref_z / z1);
                        const double dx = s.u - x, dy = s.v - y;
                        const double dz = (s.log_z - node_lz) / std::max(0.35, 0.45 * lz_span);
                        const double w =
                            std::exp(-(dx * dx + dy * dy + dz * dz)) / (1.0 + 100.0 * rem * rem);
                        mass += w;
                        sum += w * rem;
                    }
                    stage2_model.field[size_t((d * rows + y) * cols + x)] = std::clamp(sum / mass, -0.20, 0.20);
                }
            }
        }

        // Gate 1: Global + spatially stratified 2x2 quadrant validation.
        double before = 0.0, after_lin = 0.0, after_full = 0.0;
        std::array<double, 4> q_before{}, q_lin{}, q_full{};
        std::array<size_t, 4> q_count{};
        const int half_w = std::max(1, input.width / 2);
        const int half_h = std::max(1, input.height / 2);
        for (const auto& a : validation) {
            const size_t qi = size_t((a.y >= half_h ? 2 : 0) + (a.x >= half_w ? 1 : 0));
            const double eb = std::min(0.35, std::abs(a.residual));
            const double e1 = std::min(0.35, std::abs(std::log(a.ref_z / stage1_model.evalStage1(a.pred_z))));
            const double e2 = std::min(0.35, std::abs(std::log(a.ref_z / stage2_model.evalField(a.x, a.y, a.pred_z))));
            before += eb;
            after_lin += e1;
            after_full += e2;
            q_before[qi] += eb;
            q_lin[qi] += e1;
            q_full[qi] += e2;
            ++q_count[qi];
        }
        report.val_error_before = before / double(validation.size());

        const auto quadrants_non_degrading = [&](const std::array<double, 4>& cand,
                                                 const std::array<double, 4>& baseline) -> bool {
            for (size_t qi = 0; qi < 4; ++qi) {
                if (q_count[qi] < 4)
                    continue;
                const double mb = baseline[qi] / double(q_count[qi]);
                const double mc = cand[qi] / double(q_count[qi]);
                if (mc > mb * 1.02 + 1e-3)
                    return false;
            }
            return true;
        };

        // Gate 2: Planar curvature & mixed-twist preservation on anti-aliased unrefined stencils.
        // For any 3D plane, inverse depth d = 1/z is affine in (x, y), so every directional second
        // difference (horizontal, vertical, diagonal, anti-diagonal) and 2x2 mixed-twist residual
        // |d00 - d01 - d10 + d11| vanishes at both local and macro scales. Stage 1 (InvAffine)
        // preserves this algebraically; Stage 2 (nonlinear Field) must fail closed unless verified
        // across sufficient multi-quadrant planar coverage.
        struct PlanarStats {
            double mean = 0.0;
            double p90 = 0.0;
            size_t count = 0;
            std::array<size_t, 4> quad_counts{};
            std::array<double, 4> quad_means{};
        };
        const int min_dim = std::min(input.width, input.height);
        const int local_span = std::max(4, (min_dim / 48) | 1);
        const int macro_span = std::max(local_span * 2 + 1, (min_dim / 8) | 1);
        struct Stencil {
            int x[4];
            int y[4];
            double z[4];
            size_t quad = 0;
            bool is_twist = false;
        };
        std::vector<Stencil> stencils;
        const auto is_valid_unrefined = [&](const int px, const int py, double& out_z) -> bool {
            if (px < 0 || py < 0 || px >= input.width || py >= input.height)
                return false;
            const size_t idx = size_t(py) * size_t(input.width) + size_t(px);
            if (conf != nullptr && conf[idx] > 0.f)
                return false;
            if (valid_mask && !valid_mask[idx])
                return false;
            const double zv = z[idx];
            if (!(zv > 0.0 && std::isfinite(zv)))
                return false;
            out_z = zv;
            return true;
        };
        const auto try_add_triplet = [&](const int ax, const int ay, const int bx, const int by,
                                         const int cx_i, const int cy_i) -> bool {
            double za = 0.0, zb = 0.0, zc = 0.0;
            if (!is_valid_unrefined(ax, ay, za) || !is_valid_unrefined(bx, by, zb) ||
                !is_valid_unrefined(cx_i, cy_i, zc))
                return false;
            if (std::abs(za - zb) > 0.20 * zb || std::abs(zc - zb) > 0.20 * zb)
                return false;
            const double da = 1.0 / za, db = 1.0 / zb, dc = 1.0 / zc;
            const double curv = std::abs(da - 2.0 * db + dc) / db;
            if (curv >= 0.015)
                return false;
            const size_t qi = size_t((by >= half_h ? 2 : 0) + (bx >= half_w ? 1 : 0));
            stencils.push_back({{ax, bx, cx_i, 0}, {ay, by, cy_i, 0}, {za, zb, zc, 0.0}, qi, false});
            return true;
        };
        const auto try_add_twist = [&](const int x0, const int y0, const int h) -> bool {
            double z00 = 0.0, z10 = 0.0, z01 = 0.0, z11 = 0.0;
            if (!is_valid_unrefined(x0, y0, z00) || !is_valid_unrefined(x0 + h, y0, z10) ||
                !is_valid_unrefined(x0, y0 + h, z01) || !is_valid_unrefined(x0 + h, y0 + h, z11))
                return false;
            const double z_mid = 0.25 * (z00 + z10 + z01 + z11);
            if (std::abs(z00 - z_mid) > 0.20 * z_mid || std::abs(z10 - z_mid) > 0.20 * z_mid ||
                std::abs(z01 - z_mid) > 0.20 * z_mid || std::abs(z11 - z_mid) > 0.20 * z_mid)
                return false;
            const double d00 = 1.0 / z00, d10 = 1.0 / z10, d01 = 1.0 / z01, d11 = 1.0 / z11;
            const double d_mid = 0.25 * (d00 + d10 + d01 + d11);
            const double twist = std::abs(d00 - d10 - d01 + d11) / d_mid;
            if (twist >= 0.015)
                return false;
            const int mid_x = x0 + h / 2, mid_y = y0 + h / 2;
            const size_t qi = size_t((mid_y >= half_h ? 2 : 0) + (mid_x >= half_w ? 1 : 0));
            stencils.push_back({{x0, x0 + h, x0, x0 + h},
                                {y0, y0, y0 + h, y0 + h},
                                {z00, z10, z01, z11},
                                qi,
                                true});
            return true;
        };

        // Anti-aliased cell sampling across local and macro spans so periodic MVS grids cannot
        // alias stencils to zero.
        constexpr int kStencilGrid = 20;
        const std::array<int, 2> spans{local_span, macro_span};
        for (const int span : spans) {
            if (2 * span + 2 >= min_dim)
                continue;
            const int x_lo = span;
            const int x_hi = input.width - span;
            const int y_lo = span;
            const int y_hi = input.height - span;
            for (int gy = 0; gy < kStencilGrid; ++gy) {
                const int cy0 = y_lo + ((gy * (y_hi - y_lo)) / kStencilGrid);
                const int cy1 = std::max(cy0 + 1, y_lo + (((gy + 1) * (y_hi - y_lo)) / kStencilGrid));
                for (int gx = 0; gx < kStencilGrid; ++gx) {
                    const int cx0 = x_lo + ((gx * (x_hi - x_lo)) / kStencilGrid);
                    const int cx1 = std::max(cx0 + 1, x_lo + (((gx + 1) * (x_hi - x_lo)) / kStencilGrid));
                    bool cell_found = false;
                    for (int oy = 0; oy < std::min(4, cy1 - cy0) && !cell_found; ++oy) {
                        const int py = cy0 + oy;
                        for (int ox = 0; ox < std::min(4, cx1 - cx0) && !cell_found; ++ox) {
                            const int px = cx0 + ox;
                            bool added = false;
                            added |= try_add_triplet(px - span, py, px, py, px + span, py);
                            added |= try_add_triplet(px, py - span, px, py, px, py + span);
                            added |= try_add_triplet(px - span, py - span, px, py, px + span, py + span);
                            added |= try_add_triplet(px - span, py + span, px, py, px + span, py - span);
                            added |= try_add_twist(px - span / 2, py - span / 2, span);
                            if (added)
                                cell_found = true;
                        }
                    }
                }
            }
        }
        const auto eval_planar = [&](const CompactDepthCorrection* model) -> PlanarStats {
            PlanarStats st;
            if (stencils.empty())
                return st;
            std::vector<double> vals;
            vals.reserve(stencils.size());
            double sum = 0.0;
            const auto eval_z = [&](const int px, const int py, const double zv) -> double {
                if (!model)
                    return zv;
                return model->mode == CompactDepthCorrection::Mode::Field
                           ? model->evalField(px, py, zv)
                           : model->evalStage1(zv);
            };
            for (const auto& s : stencils) {
                double res = 0.0;
                if (s.is_twist) {
                    const double d00 = 1.0 / eval_z(s.x[0], s.y[0], s.z[0]);
                    const double d10 = 1.0 / eval_z(s.x[1], s.y[1], s.z[1]);
                    const double d01 = 1.0 / eval_z(s.x[2], s.y[2], s.z[2]);
                    const double d11 = 1.0 / eval_z(s.x[3], s.y[3], s.z[3]);
                    const double d_mid = 0.25 * (d00 + d10 + d01 + d11);
                    res = std::abs(d00 - d10 - d01 + d11) / d_mid;
                } else {
                    const double da = 1.0 / eval_z(s.x[0], s.y[0], s.z[0]);
                    const double db = 1.0 / eval_z(s.x[1], s.y[1], s.z[1]);
                    const double dc = 1.0 / eval_z(s.x[2], s.y[2], s.z[2]);
                    res = std::abs(da - 2.0 * db + dc) / db;
                }
                vals.push_back(res);
                sum += res;
                ++st.quad_counts[s.quad];
                st.quad_means[s.quad] += res;
            }
            for (size_t qi = 0; qi < 4; ++qi) {
                if (st.quad_counts[qi] > 0)
                    st.quad_means[qi] /= double(st.quad_counts[qi]);
            }
            const size_t p90_idx = std::min(vals.size() - 1, (vals.size() * 9) / 10);
            std::nth_element(vals.begin(), vals.begin() + std::ptrdiff_t(p90_idx), vals.end());
            st.mean = sum / double(vals.size());
            st.p90 = vals[p90_idx];
            st.count = vals.size();
            return st;
        };
        const PlanarStats planar_before = eval_planar(nullptr);
        report.planar_residual_before = planar_before.mean;
        report.planar_residual_after = planar_before.mean;
        size_t covered_planar_quads = 0;
        for (size_t qi = 0; qi < 4; ++qi) {
            if (planar_before.quad_counts[qi] >= 8)
                ++covered_planar_quads;
        }
        const bool has_adequate_planar_coverage =
            planar_before.count >= 64 && covered_planar_quads >= 3;

        // Gate 3: Triangulated-boundary discontinuity check against untouched MVS pixels.
        struct BoundaryPair {
            int ux, uy;
            double z_tri, z_unref;
        };
        std::vector<BoundaryPair> boundary_pairs;
        if (conf != nullptr) {
            constexpr int dx4[4] = {-1, 1, 0, 0};
            constexpr int dy4[4] = {0, 0, -1, 1};
            for (int y = 0; y < input.height; ++y) {
                const size_t row = size_t(y) * size_t(input.width);
                for (int x = 0; x < input.width; ++x) {
                    const size_t ia = row + size_t(x);
                    if (!(conf[ia] > 0.f) || (valid_mask && !valid_mask[ia]))
                        continue;
                    const double zt = z[ia];
                    if (!(zt > 0.0 && std::isfinite(zt)))
                        continue;
                    for (int k = 0; k < 4; ++k) {
                        const int bx = x + dx4[k], by = y + dy4[k];
                        if (bx < 0 || by < 0 || bx >= input.width || by >= input.height)
                            continue;
                        const size_t ib = size_t(by) * size_t(input.width) + size_t(bx);
                        if (conf[ib] > 0.f || (valid_mask && !valid_mask[ib]))
                            continue;
                        const double zu = z[ib];
                        if (!(zu > 0.0 && std::isfinite(zu)))
                            continue;
                        if (std::abs(zu - zt) < 0.15 * zt)
                            boundary_pairs.push_back({bx, by, zt, zu});
                    }
                }
            }
        }
        const auto eval_boundary = [&](const CompactDepthCorrection* model) -> PlanarStats {
            PlanarStats st;
            if (boundary_pairs.empty())
                return st;
            std::vector<double> vals;
            vals.reserve(boundary_pairs.size());
            double sum = 0.0;
            for (const auto& bp : boundary_pairs) {
                const double zc = model ? (model->mode == CompactDepthCorrection::Mode::Field
                                               ? model->evalField(bp.ux, bp.uy, bp.z_unref)
                                               : model->evalStage1(bp.z_unref))
                                        : bp.z_unref;
                const double jump = std::abs(zc - bp.z_tri) / bp.z_tri;
                vals.push_back(jump);
                sum += jump;
            }
            const size_t p90_idx = std::min(vals.size() - 1, (vals.size() * 9) / 10);
            std::nth_element(vals.begin(), vals.begin() + std::ptrdiff_t(p90_idx), vals.end());
            st.mean = sum / double(vals.size());
            st.p90 = vals[p90_idx];
            st.count = vals.size();
            return st;
        };
        const PlanarStats boundary_before = eval_boundary(nullptr);
        report.boundary_jump_before = boundary_before.mean;
        report.boundary_jump_after = boundary_before.mean;

        const auto passes_geometry_gates = [&](const CompactDepthCorrection& cand,
                                               const bool require_planar_coverage,
                                               PlanarStats& out_planar,
                                               PlanarStats& out_boundary) -> bool {
            out_planar = eval_planar(&cand);
            if (require_planar_coverage && !has_adequate_planar_coverage)
                return false;
            if (planar_before.count >= 16) {
                if (out_planar.mean > planar_before.mean * 1.05 + 1.5e-4 ||
                    out_planar.p90 > planar_before.p90 * 1.08 + 3e-4)
                    return false;
                for (size_t qi = 0; qi < 4; ++qi) {
                    if (planar_before.quad_counts[qi] < 8)
                        continue;
                    if (out_planar.quad_means[qi] > planar_before.quad_means[qi] * 1.05 + 2e-4)
                        return false;
                }
            }
            out_boundary = eval_boundary(&cand);
            if (boundary_before.count >= 16 &&
                (out_boundary.mean > boundary_before.mean * 1.05 + 0.002 ||
                 out_boundary.p90 > boundary_before.p90 * 1.08 + 0.005))
                return false;
            return true;
        };

        PlanarStats p2{}, b2{}, p1{}, b1{};
        const double stage2_abs_gain = (after_lin - after_full) / double(validation.size());
        const bool stage2_ok =
            after_full < 0.98 * before &&
            after_full < 0.90 * after_lin &&
            stage2_abs_gain >= 0.004 &&
            quadrants_non_degrading(q_full, q_before) &&
            quadrants_non_degrading(q_full, q_lin) &&
            passes_geometry_gates(stage2_model, /*require_planar_coverage=*/true, p2, b2);
        const bool stage1_ok =
            !stage2_ok &&
            after_lin < 0.98 * before &&
            quadrants_non_degrading(q_lin, q_before) &&
            passes_geometry_gates(stage1_model, /*require_planar_coverage=*/false, p1, b1);

        if (!stage2_ok && !stage1_ok)
            return finish_rejected();

        auto chosen = std::make_shared<CompactDepthCorrection>(
            stage2_ok ? std::move(stage2_model) : std::move(stage1_model));
        install_lazy(std::move(chosen));

        report.accepted = true;
        report.used_field = stage2_ok;
        report.val_error_after = (stage2_ok ? after_full : after_lin) / double(validation.size());
        report.planar_residual_after = stage2_ok ? p2.mean : p1.mean;
        report.boundary_jump_after = stage2_ok ? b2.mean : b1.mean;
        return report;
    }

    void addDepthDetail(Snapshot& state, const std::filesystem::path& weights,
                        const std::stop_token stop, const std::function<void()>& publish,
                        const int depth_tokens) {
        DepthProcessor processor(weights);
        DepthStepRequest req;
        req.depth_tokens = depth_tokens;
        req.drain = true;
        req.max_new_inferences = kDepthMaxInferencesPerStep;
        req.working_neighborhood = kDepthWorkingNeighborhood;
        req.allow_full_refusion = true;
        for (const auto& c : depthCameraSamples(state))
            if (c.image_rgb.is_valid())
                req.images.push_back({c.id, c.image_rgb});
        for (;;) {
            if (stop.stop_requested()) {
                state.depth_message = "Depth stopped";
                return;
            }
            auto diag = processor.process(state, req, stop, publish);
            if (diag.idle)
                break;
        }
    }
} // namespace lfs::slam
