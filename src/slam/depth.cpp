/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "depth.hpp"
#include "cuda/depth_fusion.cuh"
#include "cuda/learned_depth_refine.cuh"
#include "moge_depth.hpp"
#include "moge_orientation.hpp"
#include "rig_depth_schedule.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <core/cuda/undistort/undistort.hpp>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/nn/models/moge.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <mutex>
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
#include <nlohmann/json.hpp>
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
    struct FusionHostCapture;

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
                std::span<const float> mask = {}, const CompressedDepthPlanes* share_from = nullptr) {
                if (width <= 0 || height <= 0)
                    return {};
                const size_t pixels = size_t(width) * size_t(height);
                if (depth.size() != pixels || normal.size() != pixels * 3 || (!mask.empty() && mask.size() != pixels))
                    return {};
                auto compress_blob = [](std::span<const float> values, const std::shared_ptr<const std::vector<uint8_t>>& shared,
                                        uint64_t shared_hash, size_t shared_bytes, uint64_t& out_hash) -> std::shared_ptr<const std::vector<uint8_t>> {
                    if (values.empty()) {
                        out_hash = 0;
                        return {};
                    }
                    const size_t raw_bytes = values.size_bytes();
                    const auto* p = reinterpret_cast<const uint8_t*>(values.data());
                    uint64_t h = 1469598103934665603ULL;
                    for (size_t i = 0; i < raw_bytes; ++i)
                        h = (h ^ p[i]) * 1099511628211ULL;
                    out_hash = h ? h : 1;
                    if (shared && shared_bytes == raw_bytes && shared_hash == out_hash)
                        return shared;
                    const size_t bound = ZSTD_compressBound(raw_bytes);
                    if (!bound)
                        return {};
                    std::vector<uint8_t> encoded(bound);
                    const size_t written = ZSTD_compress(encoded.data(), encoded.size(), values.data(), raw_bytes, 1);
                    if (ZSTD_isError(written) || !written)
                        return {};
                    encoded.resize(written);
                    return std::make_shared<const std::vector<uint8_t>>(std::move(encoded));
                };
                auto payload = std::make_shared<CompressedDepthPlanes>();
                payload->meta_ = {width, height, depth.size_bytes(), normal.size_bytes(), mask.size_bytes()};
                payload->depth_blob_ = compress_blob(depth, {}, 0, 0, payload->depth_hash_);
                payload->normal_blob_ = compress_blob(normal,
                                                      share_from ? share_from->normal_blob_ : nullptr,
                                                      share_from ? share_from->normal_hash_ : 0,
                                                      share_from ? share_from->meta_.normal_bytes : 0,
                                                      payload->normal_hash_);
                if (!mask.empty()) {
                    payload->mask_blob_ = compress_blob(mask,
                                                        share_from ? share_from->mask_blob_ : nullptr,
                                                        share_from ? share_from->mask_hash_ : 0,
                                                        share_from ? share_from->meta_.mask_bytes : 0,
                                                        payload->mask_hash_);
                    if (!payload->mask_blob_)
                        return {};
                }
                if (!payload->depth_blob_ || !payload->normal_blob_)
                    return {};
                return payload;
            }

            Lease acquire() const {
                std::lock_guard lock(mutex_);
                if (auto cached = hot_.lock())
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
                if (!decode(depth_blob_, meta_.depth_bytes, decoded->depth) ||
                    !decode(normal_blob_, meta_.normal_bytes, decoded->normal) ||
                    !decode(mask_blob_, meta_.mask_bytes, decoded->mask))
                    return {};
                hot_ = decoded;
                return {std::move(decoded)};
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
            uint64_t depth_hash_ = 0, normal_hash_ = 0, mask_hash_ = 0;
            mutable std::mutex mutex_;
            mutable std::weak_ptr<Decoded> hot_;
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
            const auto cpu = tensor.device() == Device::CPU ? tensor : tensor.to(Device::CPU);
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
        // Owner-retaining content-hash slot. A hit requires a valid contiguous CPU tensor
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
                   tensor.device() == Device::CPU && tensor.is_contiguous() &&
                   tensor.data_ptr() == cached.data && tensor.shape() == cached.shape &&
                   tensor.dtype() == cached.dtype;
        }
        uint64_t hash_resident_cpu_tensor(const Tensor& tensor, RefinementContentHash& cached) {
            if (!tensor.is_valid()) {
                cached = {};
                return 0;
            }
            if (tensor.device() != Device::CPU || !tensor.is_contiguous()) {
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
                                             RefinementContentHash* cache = nullptr) {
            if (!mask.is_valid()) {
                if (cache)
                    *cache = {};
                return;
            }
            if (mask.device() != Device::CPU || mask.dtype() != DataType::UInt8 || !mask.is_contiguous() ||
                mask.ndim() != 2 || int(mask.shape()[0]) != height || int(mask.shape()[1]) != width)
                throw std::runtime_error("Refinement exposure mask does not match its calibrated perspective image");
            source.valid_mask = mask;
            source.mask_hash = cache ? hash_resident_cpu_tensor(mask, *cache) : tensor_content_hash(mask);
        }
        uint64_t tensor_revision(const Tensor& tensor) {
            if (!tensor.is_valid() || tensor.numel() == 0)
                return 0;
            const auto cpu = tensor.device() == Device::CPU ? tensor : tensor.to(Device::CPU);
            const auto dense = cpu.contiguous();
            return mix64(bytes_hash(dense.data_ptr(), dense.bytes()) ^ mix64(dense.numel()) ^
                         mix64(static_cast<uint64_t>(dense.dtype())));
        }
        bool tensors_equal_exact(const Tensor& a, const Tensor& b) {
            if (a.is_valid() != b.is_valid() || a.numel() != b.numel() || a.dtype() != b.dtype() || a.shape() != b.shape())
                return false;
            if (!a.is_valid() || a.numel() == 0)
                return true;
            const auto ac = a.device() == Device::CPU ? a : a.to(Device::CPU);
            const auto bc = b.device() == Device::CPU ? b : b.to(Device::CPU);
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
        struct DepthCalibrationSignature {
            int image_width = 0, image_height = 0;
            double fx = 0, fy = 0, cx = 0, cy = 0;
            bool fisheye = false;
            std::array<double, 4> radial{};
            std::array<double, 2> tangential{};
            friend bool operator==(const DepthCalibrationSignature& a, const DepthCalibrationSignature& b) {
                return a.image_width == b.image_width && a.image_height == b.image_height &&
                       bits64(a.fx) == bits64(b.fx) && bits64(a.fy) == bits64(b.fy) && bits64(a.cx) == bits64(b.cx) && bits64(a.cy) == bits64(b.cy) &&
                       a.fisheye == b.fisheye && a.radial == b.radial && a.tangential == b.tangential;
            }
        };
        DepthSurfaceCalibration public_calibration(const DepthCalibrationSignature& c) {
            return {c.image_width, c.image_height, c.fx, c.fy, c.cx, c.cy, c.fisheye, c.radial, c.tangential};
        }
        bool calibration_equal_exact(const DepthSurfaceCalibration& a, const DepthCalibrationSignature& b) {
            return a.image_width == b.image_width && a.image_height == b.image_height &&
                   bits64(a.fx) == bits64(b.fx) && bits64(a.fy) == bits64(b.fy) &&
                   bits64(a.cx) == bits64(b.cx) && bits64(a.cy) == bits64(b.cy) && a.fisheye == b.fisheye &&
                   a.radial == b.radial && a.tangential == b.tangential;
        }
        DepthCalibrationSignature calibration_signature(const Snapshot& state, const CameraSample& camera) {
            if (camera.depth_rectified)
                return {camera.image_width, camera.image_height, camera.fx, camera.fy, camera.cx, camera.cy, false, {}, {}};
            return {state.image_width, state.image_height, state.fx, state.fy, state.cx, state.cy, state.fisheye,
                    state.radial_distortion, state.tangential_distortion};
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
                                     int max_iters) {
            const int n = static_cast<int>(x.size());
            if (n <= 0)
                return;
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
                    for (int i = 0; i < n; ++i)
                        cand[i] += delta[i];
                    const double cand_cost = eval_cost(cand);
                    if (std::isfinite(cand_cost) && cand_cost <= current_cost) {
                        x = std::move(cand);
                        current_cost = cand_cost;
                        lambda = std::max(1e-9, lambda * 0.35);
                        accepted = true;
                        break;
                    }
                    lambda = std::min(1e9, lambda * 4.0);
                }
                if (!accepted)
                    break;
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
            mutable std::vector<float> affine_depth;
            std::vector<float> accepted_depth;
            std::shared_ptr<const CompressedDepthPlanes> learned_raw_payload;
            std::shared_ptr<const CompressedDepthPlanes> accepted_payload;
            core::TensorShape accepted_normal_shape;
            std::vector<float> learned_refinement_seed, learned_refinement_seed_normal;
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
            double moge_metric_scale = 0;
            MogeDepthCalibration moge_calibration;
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
            std::vector<float2> diagnostic_fit_pairs, diagnostic_holdout_pairs;
            struct AdmissionSample {
                float prediction_raw = 0, landmark_z = 0;
                int u = 0, v = 0;
                uint32_t observations = 0;
                float parallax_deg = 0;
                bool holdout = false, projected = false;
            };
            std::vector<AdmissionSample> diagnostic_admission_samples;
            bool capture_anchor_quality = false;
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
                if (learned_raw_payload && !lease)
                    lease = learned_raw_payload->acquire();
                const auto depths = learned_raw_payload ? lease.depth_values() : std::span<const float>(raw_depth);
                const auto valid = learned_raw_payload ? lease.mask_values() : std::span<const float>(mask);
                const float prediction = !(valid[index] < 0.5f) && std::isfinite(depths[index]) && depths[index] > 0 ? depths[index] : 0.f;
                observed_predictions.emplace(index, prediction);
                return prediction;
            }
            std::vector<float> anchor_z;
            bool affine_valid = false;
            float affine_scale = 0, affine_shift = 0, affine_corr = 0;
            float affine_min_depth = 0, affine_max_depth = 0;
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
                size_t bytes = (learned_refinement_seed.capacity() + learned_refinement_seed_normal.capacity() +
                                learned_refinement_revision_depth.capacity()) *
                               sizeof(float);
                bytes += learned_refinement_depth.is_valid() ? learned_refinement_depth.bytes() : 0;
                bytes += learned_refinement_confidence.is_valid() ? learned_refinement_confidence.bytes() : 0;
                bytes += learned_refinement_witnesses.capacity() * sizeof(LearnedDepthRefinementWitness);
                bytes += learned_refinement_reference_counts.size() * sizeof(std::pair<const uint32_t, size_t>);
                return bytes;
            }
            void release_diagnostic_refinement_witnesses() {
                std::vector<LearnedDepthRefinementWitness>().swap(learned_refinement_witnesses);
                learned_refinement_reference_counts.clear();
                std::vector<float>().swap(learned_refinement_seed_normal);
                learned_refinement_reference = {};
            }
            void release_refinement_captures() {
                std::vector<float>().swap(learned_refinement_seed);
                std::vector<float>().swap(learned_refinement_seed_normal);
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
                const auto lease = learned_raw_payload->acquire();
                if (!lease)
                    throw std::runtime_error("Evicted learned depth payload decode failed");
                const auto raw = lease.depth_values(), valid = lease.mask_values();
                const size_t count = raw.size();
                assert(valid.size() == count);
                assert(width <= 0 || count == size_t(width) * height);
                if (valid.size() != count || count != size_t(width) * height ||
                    !(affine_max_depth > affine_min_depth))
                    throw std::runtime_error("Evicted learned depth calibration cannot be restored");
                affine_depth.assign(count, 0);
                for (size_t i = 0; i < count; ++i) {
                    const float z = affine_scale * raw[i] + affine_shift;
                    if (valid[i] >= .5f && std::isfinite(z) && z > affine_min_depth && z < affine_max_depth)
                        affine_depth[i] = z;
                }
            }
            void freeze_raw_planes() {
                if (!learned_raw_payload && has_raw_planes()) {
                    const auto raw_normal = normal.cpu().contiguous();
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

        struct NativeReadView {
            CompressedDepthPlanes::Lease lease;
            const std::vector<float>* depth = nullptr;
            const std::vector<float>* mask = nullptr;
            Tensor normal;
            const std::vector<float>& values() const {
                if (!depth)
                    throw std::runtime_error("depth read lease is empty");
                return *depth;
            }
        };

        NativeReadView read_view(const CachedView& view) {
            view.restore_evicted_affine_depth();
            NativeReadView result;
            result.mask = &view.mask;
            if (view.accepted_payload) {
                result.lease = view.accepted_payload->acquire();
                if (!result.lease.owner)
                    throw std::runtime_error("accepted depth payload decode failed");
                result.depth = &result.lease.owner->depth_vector();
                result.mask = &result.lease.owner->mask_vector();
                result.normal = Tensor::from_external_owner(result.lease.owner->normal_data(),
                                                            {size_t(view.height), size_t(view.width), 3}, Device::CPU, DataType::Float32,
                                                            std::static_pointer_cast<void>(result.lease.owner));
            } else {
                result.depth = &view.accepted_depth;
                if (view.learned_raw_payload) {
                    result.lease = view.learned_raw_payload->acquire();
                    result.mask = &result.lease.owner->mask_vector();
                    result.normal = Tensor::from_external_owner(result.lease.owner->normal_data(),
                                                                {size_t(view.height), size_t(view.width), 3}, Device::CPU, DataType::Float32,
                                                                std::static_pointer_cast<void>(result.lease.owner));
                } else
                    result.normal = view.normal;
            }
            return result;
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
            auto depth = view.accepted_depth;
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

        nlohmann::json refinement_source_metadata(const LearnedDepthRefineSource& source) {
            nlohmann::json rotation = nlohmann::json::array();
            for (int row = 0; row < 3; ++row)
                rotation.push_back({source.rotation[0][row], source.rotation[1][row], source.rotation[2][row]});
            return {{"id", source.keyframe_id}, {"timestamp", source.timestamp}, {"lens", source.lens_index}, {"width", source.width}, {"height", source.height}, {"intrinsics", {source.fx, source.fy, source.cx, source.cy}}, {"world_from_view_rotation", rotation}, {"center", {source.center.x, source.center.y, source.center.z}}, {"rgb_revision", source.rgb_revision}, {"rgb_hash", source.rgb_hash}, {"mask_hash", source.mask_hash}};
        }

        void write_final_refinement_capture(const std::filesystem::path& root, const std::vector<CachedView*>& views,
                                            uint64_t map_version) {
            if (root.empty())
                return;
            const auto directory = root / "final_refinement.pending";
            lfs::core::native_fs::remove_all(directory);
            lfs::core::native_fs::create_directories(directory);
            nlohmann::json manifest = {{"version", 1}, {"map_version", map_version}, {"packet_encoding", "zstd_concatenated_frames"}, {"views", nlohmann::json::array()}};
            for (const auto* view : views) {
                const auto planes = read_view(*view);
                const auto depth = planes.values();
                const size_t pixels = depth.size();
                auto witnesses = view->learned_refinement_witnesses;
                if (witnesses.empty())
                    witnesses.assign(pixels, {});
                if (witnesses.size() != pixels || !planes.normal.is_valid() || planes.normal.numel() != pixels * 3)
                    throw std::runtime_error("Invalid final refinement packet layout");
                const auto counts = refinement_reference_counts(witnesses);
                auto reference = view->learned_refinement_reference;
                if (counts.empty()) {
                    reference = {{}, view->width, view->height, float(view->fx), float(view->fy), float(view->cx), float(view->cy), glm::mat3(view->camera.rotation), glm::vec3(view->camera.center), view->id, view->timestamp, view->camera.lens_index, view->rgb_revision, view->source_rgb_hash};
                    reference.mask_hash = tensor_content_hash(view->camera.depth_valid_mask);
                }
                const auto prefix = directory / std::to_string(view->id);
                auto current = prefix;
                current += ".bin.zst";
                std::ofstream packet(lfs::core::native_fs::native_path(current), std::ios::binary);
                nlohmann::json metadata = {{"id", view->id}, {"input_revision", view->input_revision}, {"pose_revision", view->pose_rev}, {"anchor_revision", view->anchors_rev}, {"map_version", map_version}, {"width", view->width}, {"height", view->height}, {"seed_revision", view->learned_refinement_seed_revision}, {"validation_revision", view->learned_refinement_validation_revision}, {"attempts", view->learned_refinement_attempts}, {"lifetime_extra_calls", view->learned_refinement_extra_calls}, {"required_pending", !view->learned_refinement_initial_done}, {"pending_sources", view->learned_refinement_pending_sources}, {"reference", refinement_source_metadata(reference)}, {"reference_used_for_witnesses", !counts.empty()}, {"sources", nlohmann::json::array()}, {"fields", nlohmann::json::object()}};
                size_t uncompressed_offset = 0;
                const auto write = [&](const char* name, const void* data, size_t bytes, const char* type) {
                    std::vector<char> encoded(ZSTD_compressBound(bytes));
                    const size_t encoded_bytes = ZSTD_compress(encoded.data(), encoded.size(), data, bytes, 1);
                    if (ZSTD_isError(encoded_bytes))
                        throw std::runtime_error("Cannot encode final refinement packet");
                    const auto encoded_offset = packet.tellp();
                    packet.write(encoded.data(), std::streamsize(encoded_bytes));
                    metadata["fields"][name] = {{"offset", uncompressed_offset}, {"bytes", bytes}, {"type", type}, {"fnv1a64", bytes_hash(data, bytes)}, {"encoded_offset", std::streamoff(encoded_offset)}, {"encoded_bytes", encoded_bytes}};
                    uncompressed_offset += bytes;
                };
                const auto& seed = view->learned_refinement_seed;
                write("seed", seed.size() == pixels ? seed.data() : depth.data(), pixels * sizeof(float), "f32");
                write("depth", depth.data(), pixels * sizeof(float), "f32");
                const auto normal = planes.normal.cpu().contiguous();
                write("normal", normal.ptr<float>(), pixels * 3 * sizeof(float), "f32");
                std::vector<uint32_t> pairs(pixels * 2, UINT32_MAX);
                std::vector<float> costs(pixels, std::numeric_limits<float>::infinity()), confidence(pixels, 0.f);
                size_t supported = 0;
                for (size_t pixel = 0; pixel < pixels; ++pixel) {
                    const auto& witness = witnesses[pixel];
                    pairs[pixel * 2] = witness.first;
                    pairs[pixel * 2 + 1] = witness.second;
                    costs[pixel] = witness.cost;
                    if (witness.first != UINT32_MAX) {
                        if (!view->learned_refinement_confidence.is_valid() ||
                            view->learned_refinement_confidence.ptr<float>()[pixel] != 1.f || !std::isfinite(witness.cost))
                            throw std::runtime_error("Incoherent final refinement witness");
                        confidence[pixel] = 1.f;
                        ++supported;
                    } else if (view->learned_refinement_confidence.is_valid() && view->learned_refinement_confidence.ptr<float>()[pixel] != 0.f) {
                        throw std::runtime_error("Final refinement confidence has no witness");
                    }
                }
                write("confidence", confidence.data(), pixels * sizeof(float), "f32");
                write("pairs", pairs.data(), pixels * 2 * sizeof(uint32_t), "u32");
                write("cost", costs.data(), pixels * sizeof(float), "f32");
                packet.close();
                if (!packet)
                    throw std::runtime_error("Cannot write final refinement packet");
                const auto retained = root / "final_refinement" / (std::to_string(view->id) + ".bin.zst");
                if (lfs::core::native_fs::is_regular_file(retained) && lfs::core::native_fs::file_size(retained) == lfs::core::native_fs::file_size(current)) {
                    std::ifstream old_packet(lfs::core::native_fs::native_path(retained), std::ios::binary);
                    std::ifstream new_packet(lfs::core::native_fs::native_path(current), std::ios::binary);
                    if (old_packet && new_packet && std::equal(std::istreambuf_iterator<char>(old_packet), {}, std::istreambuf_iterator<char>(new_packet), {})) {
                        old_packet.close();
                        new_packet.close();
                        lfs::core::native_fs::remove(current);
                        lfs::core::native_fs::create_hard_link(retained, current);
                    }
                }
                for (const auto& [id, count] : counts) {
                    const auto source = std::find_if(view->learned_refinement_sources.begin(), view->learned_refinement_sources.end(),
                                                     [&](const auto& candidate) { return candidate.keyframe_id == id; });
                    if (source == view->learned_refinement_sources.end())
                        throw std::runtime_error("Final refinement witness has no source generation");
                    auto record = refinement_source_metadata(*source);
                    record["pixel_references"] = count;
                    metadata["sources"].push_back(std::move(record));
                }
                metadata["supported"] = supported;
                metadata["positive_seed"] = std::count_if(seed.size() == pixels ? seed.data() : depth.data(),
                                                          (seed.size() == pixels ? seed.data() : depth.data()) + pixels, [](float value) { return std::isfinite(value) && value > 0; });
                auto description_path = prefix;
                description_path += ".json";
                std::ofstream description(lfs::core::native_fs::native_path(description_path));
                description << metadata.dump(2) << '\n';
                description.close();
                if (!description)
                    throw std::runtime_error("Cannot write final refinement metadata");
                manifest["views"].push_back({{"id", view->id}, {"packet", std::to_string(view->id) + ".bin.zst"}, {"metadata", std::to_string(view->id) + ".json"}, {"supported", supported}});
            }
            std::ofstream index(lfs::core::native_fs::native_path(directory / "manifest.json"));
            index << manifest.dump(2) << '\n';
            index.close();
            if (!index)
                throw std::runtime_error("Cannot write final refinement manifest");
            const auto final = root / "final_refinement", previous = root / "final_refinement.previous";
            lfs::core::native_fs::remove_all(previous);
            if (lfs::core::native_fs::exists(final))
                lfs::core::native_fs::rename(final, previous);
            lfs::core::native_fs::rename(directory, final);
            lfs::core::native_fs::remove_all(previous);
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
                    result.eager_normal = view.normal.cpu().contiguous();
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
            const std::vector<float>* mask = nullptr;
            const Tensor* normal = nullptr;
            const Tensor* confidence = nullptr;
            uint64_t input_revision = 0;
            std::vector<int> fusion_neighbors;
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
            nlohmann::json admitted_pairs = nlohmann::json::array();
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
                if (glm::length(ca - cb) > span * 0.15 || glm::dot(Ra[2], Rb[2]) < 0.5) {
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
            if (!view.normal || !other.normal)
                return out;
            const auto* normals = view.normal->ptr<float>();
            const auto* other_normals = other.normal->ptr<float>();
            const auto rotation = glm::transpose(other.camera.rotation) * view.camera.rotation;
            const auto translation = glm::transpose(other.camera.rotation) * (view.camera.center - other.camera.center);
            for (int y = 8; y < view.height - 8; y += 16)
                for (int x = 8; x < view.width - 8; x += 16) {
                    const size_t index = size_t(y) * view.width + x;
                    if (!view.affine || index >= view.affine->size())
                        continue;
                    const double z = (*view.affine)[index];
                    if (!(z > 0))
                        continue;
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
                    float mask_c = 1.f;
                    if (view.mask && index < view.mask->size()) {
                        const float m = (*view.mask)[index];
                        mask_c = (std::isfinite(m) && m > 0.f) ? m : 0.f;
                    }
                    out.constraints.emplace_back(rotated.z, translation.z, d);
                    out.mask_confidence.push_back(mask_c);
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

        nlohmann::json metrics_json(const DepthAcceptanceMetrics& m) {
            auto finite = [](double v) -> nlohmann::json { return std::isfinite(v) ? nlohmann::json(v) : nlohmann::json(nullptr); };
            nlohmann::json per = nlohmann::json::array();
            for (const auto& p : m.per_view_sparse)
                per.push_back({{"keyframe", p.keyframe_id}, {"samples", p.samples}, {"adequate", p.adequate}, {"passed", p.passed}, {"median_relative", finite(p.median_relative)}, {"p90_relative", finite(p.p90_relative)}});
            return {{"dense_log_median_before", finite(m.dense_log_median_before)}, {"dense_log_median_after", finite(m.dense_log_median_after)}, {"dense_log_p90_before", finite(m.dense_log_p90_before)}, {"dense_log_p90_after", finite(m.dense_log_p90_after)}, {"dense_support_before", m.dense_support_before}, {"dense_support_after", m.dense_support_after}, {"dense_invalid_after", m.dense_invalid_after}, {"sparse_median_before", finite(m.sparse_median_before)}, {"sparse_median_after", finite(m.sparse_median_after)}, {"sparse_p90_before", finite(m.sparse_p90_before)}, {"sparse_p90_after", finite(m.sparse_p90_after)}, {"sparse_support", m.sparse_support}, {"max_relative_scale_change", m.max_relative_scale_change}, {"scales_positive_finite", m.scales_positive_finite}, {"scales_within_15pct", m.scales_within_15pct}, {"per_view_sparse", std::move(per)}};
        }
        nlohmann::json metrics_json_summary(const DepthAcceptanceMetrics& m) {
            auto finite = [](double v) -> nlohmann::json { return std::isfinite(v) ? nlohmann::json(v) : nlohmann::json(nullptr); };
            return {{"dense_log_median_before", finite(m.dense_log_median_before)}, {"dense_log_median_after", finite(m.dense_log_median_after)}, {"dense_log_p90_before", finite(m.dense_log_p90_before)}, {"dense_log_p90_after", finite(m.dense_log_p90_after)}, {"dense_support_before", m.dense_support_before}, {"dense_support_after", m.dense_support_after}, {"dense_invalid_after", m.dense_invalid_after}, {"sparse_median_before", finite(m.sparse_median_before)}, {"sparse_median_after", finite(m.sparse_median_after)}, {"sparse_p90_before", finite(m.sparse_p90_before)}, {"sparse_p90_after", finite(m.sparse_p90_after)}, {"sparse_support", m.sparse_support}, {"max_relative_scale_change", m.max_relative_scale_change}, {"scales_positive_finite", m.scales_positive_finite}, {"scales_within_15pct", m.scales_within_15pct}, {"per_view_sparse_count", m.per_view_sparse.size()}};
        }
        const char* decision_name(DepthDecision d) {
            switch (d) {
            case DepthDecision::Accepted: return "accepted";
            case DepthDecision::Rejected: return "rejected";
            case DepthDecision::Superseded: return "superseded";
            case DepthDecision::Deferred: return "deferred";
            case DepthDecision::Pending: return "pending";
            case DepthDecision::Unchanged: return "unchanged";
            }
            return "unknown";
        }
        nlohmann::json finite_or_null(float v) {
            return std::isfinite(v) ? nlohmann::json(v) : nlohmann::json(nullptr);
        }
        nlohmann::json class_stats_json(const DepthProvenanceClassStats& s) {
            return {{"pairs", s.pairs}, {"groups", s.groups}, {"unique_observations", s.unique_observations}, {"unique_tracks", s.unique_tracks}, {"residuals", s.residuals}, {"confidence_min", finite_or_null(s.confidence_min)}, {"confidence_max", finite_or_null(s.confidence_max)}};
        }
        nlohmann::json provenance_summary_json(const DepthProvenanceStats& p) {
            return {{"supplied_records", p.supplied_records}, {"excluded_records", p.excluded_records}, {"excluded_missing_observation_id", p.excluded_missing_observation_id}, {"excluded_invalid_confidence", p.excluded_invalid_confidence}, {"excluded_duplicate_observation", p.excluded_duplicate_observation}, {"excluded_outside_working_graph", p.excluded_outside_working_graph}, {"excluded_untrusted_class", p.excluded_untrusted_class}, {"sequential_groups", p.sequential_groups}, {"loop_groups", p.loop_groups}, {"local_geometry_groups", p.local_geometry_groups}, {"proxy_groups", p.proxy_groups}, {"admitted_pairs", p.admitted_pairs}, {"validation_pairs", p.validation_pairs}, {"validation_frozen_pixels", p.validation_frozen_pixels}, {"identity_hash", p.identity_hash}, {"validation_population_hash", p.validation_population_hash}, {"id_lists_stored", p.id_lists_stored}, {"id_lists_bytes", p.id_lists_bytes}, {"confidence_min", finite_or_null(p.confidence_min)}, {"confidence_max", finite_or_null(p.confidence_max)}, {"sequential", class_stats_json(p.sequential)}, {"loop", class_stats_json(p.loop)}, {"local_geometry", class_stats_json(p.local_geometry)}, {"residual_weighting", p.residual_weighting}};
        }

        void finish_provenance_ids(ScaleGraphResult& out) {
            auto& p = out.provenance;
            p.sequential.unique_observations = out.sequential_observation_ids.size();
            p.sequential.unique_tracks = out.sequential_track_ids.size();
            p.loop.unique_observations = out.loop_observation_ids.size();
            p.loop.unique_tracks = out.loop_track_ids.size();
            p.local_geometry.unique_observations = out.local_observation_ids.size();
            p.local_geometry.unique_tracks = out.local_track_ids.size();
            nlohmann::json ids = {
                {"sequential_observation_ids", out.sequential_observation_ids},
                {"sequential_track_ids", out.sequential_track_ids},
                {"loop_observation_ids", out.loop_observation_ids},
                {"loop_track_ids", out.loop_track_ids},
                {"local_geometry_observation_ids", out.local_observation_ids},
                {"local_geometry_chain_ids", out.local_track_ids}};
            p.id_lists_bytes = ids.dump().size();
            if (p.id_lists_bytes > kDepthProvenanceMetadataCapBytes) {
                p.id_lists_stored = false;
                out.sequential_observation_ids.clear();
                out.sequential_track_ids.clear();
                out.loop_observation_ids.clear();
                out.loop_track_ids.clear();
                out.local_observation_ids.clear();
                out.local_track_ids.clear();
            } else
                p.id_lists_stored = true;
        }

        ScaleGraphResult refineDepthScales(std::vector<GraphView>& views, double scene_span,
                                           const std::vector<DepthPairProvenance>& supplied, const std::stop_token stop,
                                           const bool uniform_overlap_loss = false) {
            ScaleGraphResult out;
            out.scales.assign(views.size(), 1.0);
            auto index = index_pair_provenance(views, supplied);
            out.provenance = index.stats;
            out.provenance.residual_weighting = "uncalibrated_frontend_mean_w2_x_moge_mask_not_covariance";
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
                anchor_factors.push_back({int(i), 0.0, 100.0, ScaleLossKind::Quadratic, 0.0});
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
                for (size_t j = i + 1; j < views.size(); ++j) {
                    const auto& other = views[j];
                    const uint64_t key = unordered_pair_key(view.id, other.id);
                    const auto found = index.pairs.find(key);
                    const PairProven* proven = found == index.pairs.end() ? nullptr : &found->second;
                    const bool has_seq = proven && !proven->sequential.empty();
                    const bool has_loop = proven && !proven->loop.empty();
                    const bool has_local = proven && !proven->local_geometry.empty();
                    PairClass proxy{};
                    if (!has_seq && !has_loop && !has_local) {
                        bool skip = false;
                        proxy = proxy_pair(i, j, scene_span, view.camera.center, other.camera.center,
                                           view.camera.rotation, other.camera.rotation, skip);
                        if (skip)
                            continue;
                    }
                    const auto geo = pair_geometry(views, i, j);
                    if (geo.constraints.size() < 24)
                        continue;
                    frozen.insert(frozen.end(), geo.frozen.begin(), geo.frozen.end());
                    fit_pairs += geo.constraints.size();
                    ++out.provenance.admitted_pairs;
                    if (!geo.frozen.empty())
                        ++out.provenance.validation_pairs;
                    identity = mix64(identity ^ key);
                    nlohmann::json pair_json = {
                        {"keyframe_a", std::min(view.id, other.id)},
                        {"keyframe_b", std::max(view.id, other.id)},
                        {"fit_constraints", geo.constraints.size()},
                        {"frozen_pixels", geo.frozen.size()},
                        {"classes", nlohmann::json::array()}};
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
                            pair_json["classes"].push_back("proven_sequential");
                            pair_json["sequential_observations"] = proven->sequential.observations.size();
                            pair_json["sequential_tracks"] = proven->sequential.tracks.size();
                            pair_json["sequential_mean_w2"] = proven->sequential.mean_information();
                            pair_json["sequential_support_fraction"] = partition;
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
                            pair_json["classes"].push_back("proven_loop");
                            pair_json["loop_observations"] = proven->loop.observations.size();
                            pair_json["loop_tracks"] = proven->loop.tracks.size();
                            pair_json["loop_mean_w2"] = proven->loop.mean_information();
                            pair_json["loop_support_fraction"] = partition;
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
                            pair_json["classes"].push_back("local_geometry");
                            pair_json["local_geometry_observations"] = group.observations.size();
                            pair_json["local_geometry_chains"] = group.tracks.size();
                            pair_json["local_geometry_mean_w2"] = group.mean_information();
                            pair_json["local_geometry_support_fraction"] = partition;
                        }
                    } else {
                        add_group(i, j, proxy.edge_class, 1.0, 1.0, geo);
                        identity = mix64(identity ^ 3 ^ uint64_t(proxy.edge_class));
                        pair_json["classes"].push_back(proxy.edge_class == DepthObservationClass::SequentialTemporal
                                                           ? "temporal_index_proxy"
                                                           : "spatial_overlap_proxy");
                    }
                    out.admitted_pairs.push_back(std::move(pair_json));
                }
            }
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
            for (double delta : {1.5, 1.0, 0.5}) {
                if (stop.stop_requested())
                    break;
                optimizeDepthScaleGraph(scales, anchor_factors, overlap_factors, delta, 5);
            }
            const auto graph_done = std::chrono::steady_clock::now();
            out.graph_seconds = std::chrono::duration<double>(graph_done - began).count();
            if (stop.stop_requested()) {
                out.reason = "rejected_stop_requested";
                return out;
            }

            auto& m = out.metrics;
            m.scales_positive_finite = true;
            m.scales_within_15pct = true;
            for (size_t i = 0; i < views.size(); ++i) {
                const double scale = std::exp(scales[i]);
                out.scales[i] = scale;
                m.max_relative_scale_change = std::max(m.max_relative_scale_change, std::abs(scale - 1));
                if (!std::isfinite(scale) || !(scale > 0))
                    m.scales_positive_finite = false;
                if (!(scale > 1.0 - kDepthScaleBound && scale < 1.0 + kDepthScaleBound))
                    m.scales_within_15pct = false;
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

            std::vector<float> sparse_before, sparse_after;
            bool per_view_ok = true;
            for (size_t i = 0; i < views.size(); ++i) {
                std::vector<float> vb, va;
                for (const auto& p : views[i].held_out) {
                    if (!(p.x > 0) || !(p.y > 0))
                        continue;
                    const float b = std::abs(p.x - p.y) / p.y;
                    const double scaled = out.scales[i] * p.x;
                    if (!std::isfinite(scaled) || !(scaled > 0)) {
                        per_view_ok = false;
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
                hold.passed = !hold.adequate || (med_a <= med_b + kDepthSparseHoldoutEpsilon && p90_a <= p90_b + kDepthSparseHoldoutEpsilon);
                if (!hold.passed)
                    per_view_ok = false;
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
            if (!m.scales_within_15pct) {
                out.reason = reason_with_metrics("rejected_scale_exceeds_15pct");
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
                m.dense_log_median_after > m.dense_log_median_before * (1.0 - kDepthMinLogMedianImprovement)) {
                out.reason = reason_with_metrics("rejected_dense_log_median_improvement_below_2pct");
                return out;
            }
            if (!(std::isfinite(m.dense_log_p90_before) && std::isfinite(m.dense_log_p90_after)) ||
                m.dense_log_p90_after > m.dense_log_p90_before) {
                out.reason = reason_with_metrics("rejected_dense_log_p90_degraded");
                return out;
            }
            if (m.sparse_support == 0) {
                out.reason = reason_with_metrics("rejected_insufficient_sparse_holdout");
                return out;
            }
            if (!(m.sparse_median_after <= m.sparse_median_before + kDepthSparseHoldoutEpsilon) ||
                !(m.sparse_p90_after <= m.sparse_p90_before + kDepthSparseHoldoutEpsilon)) {
                out.reason = reason_with_metrics("rejected_sparse_holdout_degraded");
                return out;
            }
            if (!per_view_ok) {
                out.reason = reason_with_metrics("rejected_per_view_sparse_holdout");
                return out;
            }
            out.accepted = true;
            out.reason = reason_with_metrics("accepted_independent_validation");
            return out;
        }

        bool eligible_camera(const CameraSample& c, const DepthStepRequest& req) {
            if (c.id == UINT32_MAX)
                return false;
            if (req.inference_view_ids && !req.inference_view_ids->contains(c.id))
                return false;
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
            return depthAdmissionGap(state.duration, request.processed_capture_span);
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
            const auto source = input.cpu().contiguous();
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
            if (v.accepted_payload || v.learned_raw_payload) {
                const auto payload = v.accepted_payload ? v.accepted_payload : v.learned_raw_payload;
                const int width = v.width, height = v.height;
                in.materialize_mask = [payload, width, height] {
                    auto lease = payload->acquire();
                    if (!lease.owner)
                        throw std::runtime_error("accepted depth mask decode failed");
                    return Tensor::from_external_owner(lease.owner->mask_data(),
                                                       {size_t(height), size_t(width)}, Device::CPU, DataType::Float32,
                                                       std::static_pointer_cast<void>(lease.owner));
                };
            } else if (!v.mask.empty()) {
                const auto* mask = &v.mask;
                const int width = v.width, height = v.height;
                in.materialize_mask = [mask, width, height] {
                    return Tensor::from_vector(*mask, {size_t(height), size_t(width)}, Device::CPU);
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
                in.materialize_depth_normal = [payload, width, height, normal_shape] {
                    auto lease = payload->acquire();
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
                    in.materialize_depth_normal = [payload, depth, width, height] {
                        auto lease = payload->acquire();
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
            return in;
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
                const auto lease = view.accepted_payload->acquire();
                if (lease)
                    return sample(lease.depth_values());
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
            depth = depth.cpu().contiguous();
            normal = normal.cpu().contiguous();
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
            std::vector<Coverage> coverage(fusion.size());
            std::vector<CachedView::FusionCoverage> ephemeral(views ? 0 : fusion.size());
            for (size_t i = 0; i < fusion.size(); ++i) {
                const CachedView::FusionCoverage* grid = nullptr;
                if (views) {
                    ensure_fusion_coverage(*(*views)[i], fusion[i]);
                    grid = &(*views)[i]->fusion_coverage;
                } else {
                    fill_fusion_coverage_camera(fusion[i], ephemeral[i]);
                    grid = &ephemeral[i];
                }
                const auto& input = fusion[i];
                auto& world = coverage[i];
                world.world.reserve(grid->camera_points.size());
                world.normal.reserve(grid->camera_normals.size());
                for (size_t k = 0; k < grid->camera_points.size(); ++k) {
                    world.normal.push_back(input.rotation * grid->camera_normals[k]);
                    world.world.push_back(input.rotation * grid->camera_points[k] + input.center);
                }
            }
            const float minimum_baseline = std::isfinite(span) && span > 0 ? span * 0.002f : 1e-6f;
            struct Score {
                size_t agreement = 0, overlap = 0;
            };
            std::vector<std::vector<Score>> scores(fusion.size(), std::vector<Score>(fusion.size()));
            // Decode one source at a time. Selection uses the same optical-Z and normal
            // checks as admission, while every accepted image remains a candidate.
            for (size_t j = 0; j < fusion.size(); ++j) {
                const auto& source = fusion[j];
                auto fields = std::pair{source.depth, source.normal};
                if ((!fields.first.is_valid() || !fields.second.is_valid()) && source.materialize_depth_normal)
                    fields = source.materialize_depth_normal();
                const auto depth = fields.first.cpu().contiguous();
                const auto normal = fields.second.cpu().contiguous();
                const auto* z = depth.ptr<float>();
                const auto* n = normal.ptr<float>();
                const auto rotation = glm::transpose(source.rotation);
                for (size_t i = 0; i < fusion.size(); ++i) {
                    if (source_mask && !(*source_mask)[i])
                        continue;
                    const auto& target = fusion[i];
                    if (j == i || (source.lens_index == target.lens_index && std::abs(source.timestamp - target.timestamp) <= 1e-7) ||
                        glm::length(source.center - target.center) <= minimum_baseline)
                        continue;
                    auto& score = scores[i][j];
                    for (size_t k = 0; k < coverage[i].world.size(); ++k) {
                        const glm::vec3 from_target = coverage[i].world[k] - target.center;
                        const glm::vec3 from_source = coverage[i].world[k] - source.center;
                        const float denom = glm::dot(from_target, from_target) * glm::dot(from_source, from_source);
                        if (!(denom > 1e-12f) || !std::isfinite(denom))
                            continue;
                        const float parallax_cos = glm::dot(from_target, from_source) / std::sqrt(denom);
                        if (!std::isfinite(parallax_cos) || parallax_cos > 0.9993908f) // cos(2.0 deg)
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
                        if (std::abs(glm::dot(coverage[i].normal[k], source.rotation * (direction / std::sqrt(norm2)))) > .8f)
                            ++score.agreement;
                    }
                }
            }
            std::vector<std::vector<int>> result(fusion.size());
            for (size_t i = 0; i < fusion.size(); ++i) {
                if (source_mask && !(*source_mask)[i])
                    continue;
                struct Candidate {
                    int index = 0;
                    size_t agreement = 0, overlap = 0;
                    double dt = 0;
                    unsigned lens = 0;
                };
                std::map<std::pair<double, unsigned>, Candidate> images;
                const auto& target = fusion[i];
                for (size_t j = 0; j < fusion.size(); ++j) {
                    const auto& source = fusion[j];
                    if (j == i || (source.lens_index == target.lens_index && std::abs(source.timestamp - target.timestamp) <= 1e-7) ||
                        glm::length(source.center - target.center) <= minimum_baseline)
                        continue;
                    const auto score = scores[i][j];
                    if (!score.overlap)
                        continue;
                    const Candidate candidate{int(j), score.agreement, score.overlap, std::abs(source.timestamp - target.timestamp), source.lens_index};
                    const auto [found, inserted] = images.try_emplace(std::pair{source.timestamp, source.lens_index}, candidate);
                    if (!inserted && (std::pair{candidate.agreement, candidate.overlap} > std::pair{found->second.agreement, found->second.overlap} ||
                                      (std::pair{candidate.agreement, candidate.overlap} == std::pair{found->second.agreement, found->second.overlap} && source.keyframe_id < fusion[found->second.index].keyframe_id)))
                        found->second = candidate;
                }
                std::map<unsigned, size_t> selected_by_lens;
                while (!images.empty() && result[i].size() < 8) {
                    auto best = images.begin();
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
                    for (auto it = std::next(images.begin()); it != images.end(); ++it)
                        if (better(it->second, best->second))
                            best = it;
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

        nlohmann::json view_alignment_json(const CachedView& v, bool cache_hit, const std::string& reason) {
            auto finite = [](double x) -> nlohmann::json { return std::isfinite(x) ? nlohmann::json(x) : nlohmann::json(nullptr); };
            std::vector<float> residuals, measured_residuals, projected_residuals;
            for (size_t i = 0; i < v.held_out.size(); ++i) {
                const auto& p = v.held_out[i];
                if (!(p.y > 0))
                    continue;
                // pair.x is already affine-mapped when the representation flag is set.
                const float prediction = v.anchor_pairs_aligned ? p.x : v.affine_scale * p.x + v.affine_shift;
                const float residual = std::abs(prediction - p.y) / p.y;
                residuals.push_back(residual);
                (i < v.measured_holdout_samples ? measured_residuals : projected_residuals).push_back(residual);
            }
            nlohmann::json result = {{"keyframe", v.id}, {"time", v.timestamp}, {"pose_revision", v.pose_rev}, {"map_version", v.map_version}, {"inference_cache_hit", cache_hit}, {"fit_samples", v.fit_pairs.size()}, {"holdout_samples", v.held_out.size()}, {"lens", v.camera.lens_index}, {"face", v.camera.depth_view_index % 6}, {"depth_calibration", v.depth_calibration}, {"depth_view_gate", v.depth_view_gate}, {"anchor_supply", {{"own", v.anchor_supply_own}, {"neighbour", v.anchor_supply_neighbour}, {"projected_out", v.anchor_supply_projected_out}, {"deduplicated", v.anchor_supply_deduplicated}, {"missing_prediction", v.anchor_supply_missing_prediction}, {"capped_out", v.anchor_supply_capped_out}, {"scope", "measured own observations plus separate live neighbour projections"}}}, {"correlation", v.affine_corr}, {"scale", v.affine_scale}, {"shift", v.affine_shift}, {"moge_metric_scale", v.moge_metric_scale}, {"moge_z_shift", v.moge_calibration.shift}, {"moge_calibration_valid", v.moge_calibration.valid}, {"moge_projection_rmse", finite(v.moge_calibration.projection_rmse)}, {"moge_projection_samples", v.moge_calibration.samples}, {"calibration_reused", v.calibration_reused}, {"calibration_reason", v.calibration_reason}, {"calibration_map_version", v.calibration_map_version}, {"calibration_fit_samples", v.calibration_fit_samples}, {"calibration_holdout_samples", v.calibration_holdout_samples}, {"holdout_median_relative_error", finite(quantile(residuals, 0.5))}, {"holdout_p90_relative_error", finite(quantile(residuals, 0.9))}, {"accepted", v.affine_valid}, {"seconds", v.inference_seconds + v.affine_seconds}, {"reason", reason}};
            const auto encode_pairs = [](const std::vector<float2>& pairs) {
                nlohmann::json rows = nlohmann::json::array();
                for (const auto& p : pairs)
                    rows.push_back({p.x, p.y});
                return rows;
            };
            result["admission_samples"] = {{"fit_raw", encode_pairs(v.diagnostic_fit_pairs)},
                                           {"holdout_raw", encode_pairs(v.diagnostic_holdout_pairs)},
                                           {"measured_fit_count", v.measured_fit_samples},
                                           {"measured_holdout_count", v.measured_holdout_samples},
                                           {"projected_fit_count", v.fit_pairs.size() - v.measured_fit_samples},
                                           {"projected_holdout_count", v.held_out.size() - v.measured_holdout_samples},
                                           {"evidence_order", "measured observations first, remaining rows are map-projection evidence"}};
            if (v.capture_anchor_quality) {
                nlohmann::json rows = nlohmann::json::array();
                for (const auto& row : v.diagnostic_admission_samples)
                    rows.push_back({row.prediction_raw, row.landmark_z, row.u, row.v, row.observations,
                                    row.parallax_deg, row.holdout, row.projected});
                result["admission_samples"]["rows"] = std::move(rows);
            }
            result["validation_population"] = "measured plus qualified projected rows; channels remain labelled";
            result["holdout_evidence"] = {{"measured_count", measured_residuals.size()},
                                          {"map_projection_count", projected_residuals.size()},
                                          {"measured_median_relative_error", finite(quantile(measured_residuals, 0.5))},
                                          {"measured_p90_relative_error", finite(quantile(measured_residuals, 0.9))},
                                          {"map_projection_median_relative_error", finite(quantile(projected_residuals, 0.5))},
                                          {"map_projection_p90_relative_error", finite(quantile(projected_residuals, 0.9))},
                                          {"weighting", "none"}};
            result["projected_training_weight"] = {{"minimum", v.projected_training_weight_min},
                                                   {"mean", v.projected_training_weight_mean},
                                                   {"model", "Cauchy relative residual, scale 0.12, four iterations"}};
            result["initial_fit_valid"] = v.initial_fit_valid;
            result["initial_fit_inliers"] = v.initial_fit_inliers;
            result["reaches_64_16"] = v.fit_pairs.size() >= 64 && v.held_out.size() >= 16;
            const bool scale_only_gate = v.depth_calibration == "scale" && v.depth_view_gate == "permissive";
            result["admission_stage"] =
                v.affine_valid ? (v.calibration_reused ? "saved_calibration" : "accepted")
                : v.fit_pairs.size() < 64
                    ? (v.anchor_supply_missing_prediction ? "fit_floor_after_missing_prediction" : "fit_sample_floor")
                : v.held_out.size() < 16                    ? "holdout_sample_floor"
                : !v.initial_fit_valid                      ? "robust_fit_unresolved"
                : !(v.affine_scale > 0)                     ? "nonpositive_scale"
                : !scale_only_gate && v.affine_corr < 0.75f ? "correlation"
                : quantile(residuals, 0.5) >= 0.12f         ? "holdout_median"
                : quantile(residuals, 0.9) >= 0.30f         ? "holdout_p90"
                                                            : "scale_outlier_or_sibling_unverified";
            return result;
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

    struct FusionHostCapture {
        std::filesystem::path directory;
        std::shared_ptr<uint64_t> next_generation = std::make_shared<uint64_t>(0);
        std::shared_ptr<uint64_t> next_installation = std::make_shared<uint64_t>(0);
        bool failed = false;
        nlohmann::json pending;
        std::map<uint32_t, nlohmann::json> active;
        std::map<std::pair<uint32_t, uint64_t>, std::array<uint64_t, 4>> payload_hashes;

        void prepare(std::vector<DepthFusionInput>& inputs, const std::vector<const CachedView*>& views,
                     uint64_t map_version, size_t begin, size_t count, bool rebuild) {
            lfs::core::native_fs::create_directories(directory);
            pending = {{"version", 1}, {"generation", ++*next_generation}, {"map_version", map_version}, {"operation", rebuild ? "rebuild" : "apply"}, {"source_begin", begin}, {"source_count", count}, {"views", nlohmann::json::array()}, {"removed", nlohmann::json::array()}};
            if (rebuild) {
                // Rebuild replaces the installed volume. Host storage release may
                // recompress the same input_revision, so identity hashes restart.
                payload_hashes.clear();
                for (const auto& [id, generation] : active)
                    pending["removed"].push_back({{"id", id}, {"generation", generation}});
            }
            for (size_t i = 0; i < inputs.size(); ++i) {
                auto& input = inputs[i];
                uint64_t depth_hash = tensor_content_hash(input.depth), normal_hash = tensor_content_hash(input.normal);
                uint64_t rgb_hash = tensor_content_hash(input.rgb);
                if (input.materialize_depth_normal) {
                    const auto materialize = input.materialize_depth_normal;
                    const auto planes = materialize();
                    depth_hash = tensor_content_hash(planes.first);
                    normal_hash = tensor_content_hash(planes.second);
                    input.materialize_depth_normal = [materialize, depth_hash, normal_hash] {
                        auto decoded = materialize();
                        if (tensor_content_hash(decoded.first) != depth_hash || tensor_content_hash(decoded.second) != normal_hash)
                            throw DepthFatalError("Fusion input payload changed within its installed generation");
                        return decoded;
                    };
                }
                if (input.materialize_rgb) {
                    const auto materialize = input.materialize_rgb;
                    rgb_hash = tensor_content_hash(materialize());
                    input.materialize_rgb = [materialize, rgb_hash] {
                        auto decoded = materialize();
                        if (tensor_content_hash(decoded) != rgb_hash)
                            throw DepthFatalError("Fusion RGB changed within its installed generation");
                        return decoded;
                    };
                }
                const std::array<uint64_t, 4> hashes{depth_hash, normal_hash, rgb_hash, tensor_content_hash(input.confidence)};
                const auto [previous, inserted] = payload_hashes.emplace(std::pair{input.keyframe_id, input.input_revision}, hashes);
                if (!inserted && previous->second != hashes)
                    throw DepthFatalError("Fusion input revision refers to different payloads");
                nlohmann::json rotation = nlohmann::json::array();
                for (int row = 0; row < 3; ++row)
                    rotation.push_back({input.rotation[0][row], input.rotation[1][row], input.rotation[2][row]});
                const auto* view = views.at(i);
                pending["views"].push_back({{"id", input.keyframe_id}, {"input_revision", input.input_revision}, {"pose_revision", view->pose_rev}, {"anchor_revision", view->anchors_rev}, {"camera_map_version", view->camera.map_version}, {"face", view->camera.depth_view_index}, {"timestamp", input.timestamp}, {"lens", input.lens_index}, {"width", input.width}, {"height", input.height}, {"intrinsics", {input.fx, input.fy, input.cx, input.cy}}, {"world_from_view_rotation", rotation}, {"center", {input.center.x, input.center.y, input.center.z}}, {"depth_hash", hashes[0]}, {"normal_hash", hashes[1]}, {"rgb_hash", hashes[2]}, {"confidence_hash", hashes[3]}, {"neighbors", std::vector<int>(input.neighbor_indices, input.neighbor_indices + std::clamp(input.neighbor_count, 0, 8))}});
            }
        }
        void finish(bool committed, uint64_t kernel_generation = 0, const DepthFusionAccumulator* volume = nullptr) {
            if (pending.is_null())
                return;
            pending["committed"] = committed;
            pending["kernel_generation"] = kernel_generation;
            if (volume) {
                pending["voxel_size"] = volume->voxel_size();
                pending["hash_capacity"] = volume->hashCapacity();
                pending["supported_pixels"] = volume->supported_pixels_by_keyframe();
                const auto& origin = volume->firstVolumeOrigin();
                pending["first_volume"] = {{"known", origin.known}, {"scene_span", origin.scene_span}, {"extrema", nlohmann::json::array()}};
                for (size_t i = 0; i < origin.extrema_ids.size(); ++i) {
                    const auto& center = origin.extrema_centers[i];
                    pending["first_volume"]["extrema"].push_back({{"id", origin.extrema_ids[i]}, {"center", {center.x, center.y, center.z}}});
                }
            }
            const uint64_t generation = pending.at("generation");
            const auto path = directory / (std::to_string(generation) + ".json");
            auto pending_path = path;
            pending_path += ".pending";
            std::ofstream output(lfs::core::native_fs::native_path(pending_path));
            output << pending.dump(2) << '\n';
            output.close();
            if (!output)
                throw std::runtime_error("Cannot write fusion input generation");
            lfs::core::native_fs::rename(pending_path, path);
            if (committed) {
                if (pending.at("operation") == "rebuild")
                    active.clear();
                const size_t begin = pending.at("source_begin"), count = pending.at("source_count");
                for (size_t i = begin; i < begin + count; ++i)
                    active[pending["views"].at(i).at("id").get<uint32_t>()] =
                        {{"generation", generation}, {"source_index", i}, {"kernel_generation", kernel_generation}};
            }
            pending = nullptr;
        }
        void installed(uint64_t map_version) const {
            const uint64_t installation = ++*next_installation;
            nlohmann::json manifest = {{"installation", installation}, {"map_version", map_version}, {"active", nlohmann::json::array()}};
            for (const auto& [id, generation] : active)
                manifest["active"].push_back({{"id", id}, {"input", generation}});
            for (const auto& name : {"installed_" + std::to_string(installation) + ".json", std::string("installed.json")}) {
                const auto path = directory / name;
                auto pending_path = path;
                pending_path += ".pending";
                std::ofstream output(lfs::core::native_fs::native_path(pending_path));
                output << manifest.dump(2) << '\n';
                output.close();
                if (!output)
                    throw std::runtime_error("Cannot write installed fusion generations");
                lfs::core::native_fs::rename(pending_path, path);
            }
        }
    };

    struct DepthProcessor::Impl {
        bool diagnostic_temporal_capture_history = false;
        bool diagnostic_capture_fusion_evidence = false;
        SurfaceConsolidationMode surface_consolidation = SurfaceConsolidationMode::On;
        bool diagnostic_surface_carving = true;
        std::filesystem::path weights;
        std::string depth_calibration = "scale";
        std::string depth_view_gate = "permissive";
        std::optional<core::nn::models::Moge> model;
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
        Tensor load_cached_rgb_path(uint32_t id, const std::filesystem::path& path, int& width, int& height) {
            if (auto it = decoded_rgb_lru.find(id);
                it != decoded_rgb_lru.end() && it->second.path == path && it->second.rgb.is_valid()) {
                it->second.last_use = ++decoded_rgb_lru_clock;
                width = it->second.width;
                height = it->second.height;
                return it->second.rgb;
            }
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
        std::shared_ptr<FusionHostCapture> fusion_capture;
        Tensor surface_points, surface_colors, surface_normals;
        float surface_voxel = 0;
        uint64_t surface_map_version = 0;
        bool surface_consolidated = false;
        std::vector<DepthSurfaceView> surface_views;
        bool have_surface = false;
        DepthAcceptanceMetrics applied;
        std::string applied_reason = "no_graph_applied";
        DepthStepDiagnostics last;
        double total_seconds = 0;
        size_t views_since_rebuild = 0;
        std::chrono::steady_clock::time_point last_full_rebuild{};
        nlohmann::json last_graph = nlohmann::json::object();
        std::map<uint32_t, nlohmann::json> learned_refinement_records, learned_refinement_results;
        std::map<uint32_t, size_t> learned_refinement_counts;
        size_t learned_refinement_attempts = 0, learned_refinement_retries = 0, learned_refinement_k2_runs = 0;
        size_t learned_refinement_seed_changes = 0, learned_refinement_skips = 0;
        size_t learned_refinement_suppressed_revisions = 0, learned_refinement_rescales = 0;
        double learned_refinement_seconds = 0;
        size_t learned_refinement_witness_changes = 0;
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
            if (const auto* requested = requested_rgb(camera, request))
                return tensor_content_hash(*requested) == view.source_rgb_hash;
            if (camera.image_rgb.is_valid())
                return tensor_content_hash(camera.image_rgb) == view.source_rgb_hash;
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

        void ensure_model() {
            if (model)
                return;
            if (!lfs::core::native_fs::is_regular_file(weights))
                throw std::runtime_error("MoGe-3 native weights are missing: " + weights.string());
            auto loaded = core::nn::models::Moge::load(weights, Device::CUDA);
            if (!loaded)
                throw std::runtime_error(std::string(loaded.error().detail()));
            model = std::move(*loaded);
        }
        void retain_surface(Snapshot& state, DepthStepDiagnostics& diag, bool stale, const std::function<void()>& publish, std::string message) {
            diag.previous_surface_retained = have_surface;
            diag.surface_views = surface_views;
            diag.surface_stale_for_map_version = stale || diag.surface_stale_for_map_version;
            diag.surface_map_version_compatible = have_surface && !diag.surface_stale_for_map_version &&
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
            state.depth_surface_map_version_compatible = diag.surface_map_version_compatible;
            state.depth_surface_compatible_map_version = diag.surface_compatible_map_version;
            state.depth_surface_stale = diag.surface_stale_for_map_version;
            state.depth_message = std::move(message);
            if (publish)
                publish();
        }
        void store_surface(Snapshot& state, DepthStepDiagnostics& diag, DepthFusionResult& result, uint64_t map_version,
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
            state.surface_carving_spared_grazing = result.surface_consolidation.carving_spared_grazing;
            state.surface_carving_spared_depth_smooth = result.surface_consolidation.carving_spared_depth_smooth;
            state.surface_carving_spared_incidence_margin = result.surface_consolidation.carving_spared_incidence_margin;
            state.surface_carving_spared_dense = result.surface_consolidation.carving_spared_dense;
            state.surface_carving_spared_floor = result.surface_consolidation.carving_spared_floor;
            state.surface_carving_spared_ceiling = result.surface_consolidation.carving_spared_ceiling;
            state.surface_carving_spared_wall = result.surface_consolidation.carving_spared_wall;
            state.surface_carving_spared_clutter = result.surface_consolidation.carving_spared_clutter;
            state.surface_carving_spared_grazing_floor = result.surface_consolidation.carving_spared_grazing_floor;
            state.surface_carving_spared_grazing_ceiling = result.surface_consolidation.carving_spared_grazing_ceiling;
            state.surface_carving_spared_grazing_wall = result.surface_consolidation.carving_spared_grazing_wall;
            state.surface_carving_spared_grazing_clutter = result.surface_consolidation.carving_spared_grazing_clutter;
            state.surface_carving_spared_depth_smooth_floor = result.surface_consolidation.carving_spared_depth_smooth_floor;
            state.surface_carving_spared_depth_smooth_ceiling = result.surface_consolidation.carving_spared_depth_smooth_ceiling;
            state.surface_carving_spared_depth_smooth_wall = result.surface_consolidation.carving_spared_depth_smooth_wall;
            state.surface_carving_spared_depth_smooth_clutter = result.surface_consolidation.carving_spared_depth_smooth_clutter;
            state.surface_carving_spared_incidence_margin_floor = result.surface_consolidation.carving_spared_incidence_margin_floor;
            state.surface_carving_spared_incidence_margin_ceiling = result.surface_consolidation.carving_spared_incidence_margin_ceiling;
            state.surface_carving_spared_incidence_margin_wall = result.surface_consolidation.carving_spared_incidence_margin_wall;
            state.surface_carving_spared_incidence_margin_clutter = result.surface_consolidation.carving_spared_incidence_margin_clutter;
            state.surface_carving_spared_dense_floor = result.surface_consolidation.carving_spared_dense_floor;
            state.surface_carving_spared_dense_ceiling = result.surface_consolidation.carving_spared_dense_ceiling;
            state.surface_carving_spared_dense_wall = result.surface_consolidation.carving_spared_dense_wall;
            state.surface_carving_spared_dense_clutter = result.surface_consolidation.carving_spared_dense_clutter;
            state.surface_consolidation_peak_extra_bytes = result.surface_consolidation.peak_extra_bytes;
            state.surface_consolidation_median_radius = result.surface_consolidation.median_radius;
            state.surface_consolidation_radius_percentile = result.surface_consolidation.radius_percentile;
            state.surface_consolidation_cell_side = result.surface_consolidation.cell_side;
            state.surface_consolidation_seconds = result.surface_consolidation.seconds;
            if (publish)
                publish();
        }
        bool affine_align(CachedView& view, const CameraSample& camera,
                          bool diagnostics_enabled = false, bool geometry_refit = false) {
            (void)geometry_refit;
            const auto began = std::chrono::steady_clock::now();
            view.depth_calibration = depth_calibration;
            view.depth_view_gate = depth_view_gate;
            const bool scale_only = depth_calibration == "scale";
            CompressedDepthPlanes::Lease raw_lease;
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
            view.diagnostic_fit_pairs.clear();
            view.diagnostic_holdout_pairs.clear();
            view.diagnostic_admission_samples.clear();
            view.capture_anchor_quality = diagnostics_enabled;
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
                if (diagnostics_enabled) {
                    const uint32_t observations = i < measured.observation_counts.size() ? measured.observation_counts[i] : 0;
                    const float parallax = i < measured.parallax_degrees.size() ? measured.parallax_degrees[i] : 0;
                    view.diagnostic_admission_samples.push_back({prediction, float(pc.z), x, y, observations, parallax, holdout, false});
                }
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
                    if (diagnostics_enabled)
                        view.diagnostic_admission_samples.push_back({prediction, float(pc.z), x, y, anchor.observation_count,
                                                                     anchor.parallax_deg, holdout, true});
                    view.anchor_z.push_back(float(pc.z));
                }
            }
            view.diagnostic_fit_pairs = view.fit_pairs;
            view.diagnostic_holdout_pairs = view.held_out;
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
                    for (auto* pairs : {&view.fit_pairs, &view.held_out})
                        for (auto& pair : *pairs)
                            pair.x = view.affine_scale * pair.x + view.affine_shift;
                    view.anchor_pairs_aligned = true;
                    view.fused = false;
                    view.affine_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                    return true;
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
                // MoGe residual is a strictly positive Cauchy weight in training,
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
            if (!view.affine_valid && camera.depth_rectified && scale_only &&
                view.fit_pairs.size() >= 20 && view.held_out.size() >= 10) {
                // Sparse rectified face (< 64/16 anchors): fit THIS face's own MoGe scale robustly
                // (never blindly copy a sibling face's independent MoGe metric head), then require
                // BOTH strict independent holdout agreement AND consistency with nearby peer scales.
                std::vector<float> same_pair_logs;
                std::vector<float> peer_logs;
                const uint32_t my_pair = view.id / 12;
                for (const auto& [peer_id, peer] : cache) {
                    if (peer_id == view.id || !peer.affine_valid)
                        continue;
                    if (peer.calibration_reason != "fitted_with_independent_holdout")
                        continue;
                    if (!(std::isfinite(peer.affine_scale) && peer.affine_scale > 0))
                        continue;
                    const float ls = std::log(peer.affine_scale);
                    if (peer_id / 12 == my_pair)
                        same_pair_logs.push_back(ls);
                    if (std::abs(peer.timestamp - view.timestamp) <= 6.0)
                        peer_logs.push_back(ls);
                }
                const auto& ref_logs = !same_pair_logs.empty() ? same_pair_logs : peer_logs;
                if (!same_pair_logs.empty() || peer_logs.size() >= 3) {
                    const float ref_med_log = quantile(ref_logs, 0.5);
                    auto sparse_fit = fitDepthScaleFromSamples(view.fit_pairs, 20);
                    if (sparse_fit.valid && sparse_fit.scale > 0 && std::isfinite(sparse_fit.scale) &&
                        std::isfinite(ref_med_log)) {
                        double s_cur = sparse_fit.scale;
                        if (view.fit_pairs.size() > view.measured_fit_samples) {
                            for (unsigned iter = 0; iter < kDepthScaleFitIrlsIterations; ++iter) {
                                double sw = 0.0, sc = 0.0;
                                for (size_t i = 0; i < view.fit_pairs.size(); ++i) {
                                    const auto& pair = view.fit_pairs[i];
                                    if (!(pair.x > 0 && pair.y > 0 && std::isfinite(pair.x) && std::isfinite(pair.y)))
                                        continue;
                                    double w = 1.0;
                                    if (i >= view.measured_fit_samples) {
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
                        if (std::abs(std::log(cand_scale) - ref_med_log) <= std::log(1.45f)) {
                            std::vector<float> hold_errs;
                            hold_errs.reserve(view.held_out.size());
                            for (const auto& p : view.held_out)
                                if (p.x > 0 && p.y > 0 && std::isfinite(p.x) && std::isfinite(p.y))
                                    hold_errs.push_back(std::abs(cand_scale * p.x - p.y) / p.y);
                            if (hold_errs.size() >= 10 &&
                                quantile(hold_errs, 0.5) < 0.12f && quantile(hold_errs, 0.9) < 0.30f) {
                                fit.scale = cand_scale;
                                fit.shift = 0;
                                fit.corr = sparse_fit.corr;
                                view.affine_scale = cand_scale;
                                view.affine_shift = 0;
                                view.affine_corr = sparse_fit.corr;
                                view.affine_valid = true;
                                view.calibration_reason = "rig_sparse_self_fit_peer_verified";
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
            // Derive depth clip bounds from measured own-view anchors when available so unoccluded
            // neighbour-projected background landmarks cannot inflate the far clip into sky or far sheets.
            const size_t measured_anchors =
                std::min(view.anchor_z.size(), view.measured_fit_samples + view.measured_holdout_samples);
            if (measured_anchors >= 12) {
                std::vector<float> measured_z(view.anchor_z.begin(), view.anchor_z.begin() + measured_anchors);
                const float m_p95 = quantile(measured_z, 0.95);
                const float m_p50 = quantile(measured_z, 0.5);
                view.affine_max_depth = std::min(m_p95 * 1.45f, m_p50 * 6.0f);
                view.affine_min_depth = m_p50 * 0.05f;
            } else {
                view.affine_max_depth = quantile(view.anchor_z, 0.90) * 1.40f;
                view.affine_min_depth = quantile(view.anchor_z, 0.5) * 0.05f;
            }
            if (view.learned_raw_payload && !raw_lease)
                raw_lease = view.learned_raw_payload->acquire();
            const auto raw_depth = view.learned_raw_payload ? raw_lease.depth_values() : std::span<const float>(view.raw_depth);
            const auto raw_mask = view.learned_raw_payload ? raw_lease.mask_values() : std::span<const float>(view.mask);
            const size_t count = raw_depth.size();
            assert(raw_mask.size() == count);
            assert(view.width <= 0 || count == size_t(view.width) * size_t(view.height));
            view.affine_depth.assign(count, 0);
            for (size_t i = 0; i < count; ++i) {
                const float z = fit.scale * raw_depth[i] + fit.shift;
                if (raw_mask[i] >= 0.5f && std::isfinite(z) && z > view.affine_min_depth && z < view.affine_max_depth)
                    view.affine_depth[i] = z;
            }
            view.accepted_payload.reset();
            view.accepted_depth = view.affine_depth;
            ++view.affine_revision;
            view.learned_refinement_restore = true;
            view.fused = false;
            view.fused_scale = 1;
            view.affine_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            return true;
        }
        Tensor restore_moge_head(const Tensor& tensor, int extent, unsigned quarter, bool vectors = false) {
            if (!quarter)
                return tensor;
            if (tensor.device() != Device::CPU || !tensor.is_contiguous())
                throw std::runtime_error("MoGe orientation requires a contiguous host head");
            const size_t pixels = size_t(extent) * extent, channels = tensor.numel() / pixels;
            if (tensor.numel() != pixels * channels || !channels ||
                (tensor.dtype() != DataType::Float32 && tensor.dtype() != DataType::UInt8) ||
                (vectors && (channels != 3 || tensor.dtype() != DataType::Float32)))
                throw std::runtime_error("Unexpected MoGe orientation head");
            auto restored = Tensor::empty_unpinned(tensor.shape(), tensor.dtype());
            const size_t bytes = channels * (tensor.dtype() == DataType::Float32 ? sizeof(float) : 1);
            const auto* source = static_cast<const uint8_t*>(tensor.data_ptr());
            auto* destination = static_cast<uint8_t*>(restored.data_ptr());
            for (int y = 0; y < extent; ++y)
                for (int x = 0; x < extent; ++x) {
                    const size_t original = size_t(y) * extent + x, rotated = mogeRotatedPixel(x, y, extent, quarter);
                    std::memcpy(destination + original * bytes, source + rotated * bytes, bytes);
                    if (vectors) {
                        auto* value = restored.ptr<float>() + 3 * original;
                        mogeOriginalVectorBasis(value[0], value[1], quarter);
                    }
                }
            return restored;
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
            int width = 0, height = 0;
            auto raw = rgb_for(camera, req, width, height);
            view.source_rgb = raw.contiguous();
            view.source_rgb_hash = tensor_content_hash(view.source_rgb);
            const unsigned quarter = camera.depth_image_quarter_turns;
            if (quarter) {
                if (!camera.depth_rectified || quarter > 3 || width != height || raw.device() != Device::CPU ||
                    raw.dtype() != DataType::UInt8 || raw.numel() != size_t(width) * height * 3)
                    throw std::runtime_error("Upright MoGe input requires a calibrated square RGB view");
                auto rotated = Tensor::empty_unpinned(raw.shape(), raw.dtype());
                const auto* source = view.source_rgb.ptr<uint8_t>();
                auto* target = rotated.ptr<uint8_t>();
                for (int y = 0; y < height; ++y)
                    for (int x = 0; x < width; ++x)
                        std::memcpy(target + 3 * mogeRotatedPixel(x, y, width, quarter), source + 3 * (size_t(y) * width + x), 3);
                raw = std::move(rotated);
            }
            view.calibration = calibration_signature(state, camera);
            const auto& calibration = view.calibration;
            const auto stream = core::getCurrentCUDAStream();
            auto input = raw.to(Device::CUDA, stream).to(DataType::Float32).div(255.f).permute({2, 0, 1}).contiguous();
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
            if (distorted) {
                const auto params = core::compute_undistort_params(
                    float(view.fx), float(view.fy), float(view.cx), float(view.cy), width, height,
                    Tensor::from_vector(
                        std::vector<float>(calibration.radial.begin(), calibration.radial.begin() + std::ptrdiff_t(radial_count)),
                        {radial_count}, Device::CPU),
                    Tensor::from_vector(std::vector<float>(calibration.tangential.begin(), calibration.tangential.end()), {2}, Device::CPU),
                    calibration.fisheye ? core::CameraModelType::FISHEYE : core::CameraModelType::PINHOLE, 0.f);
                if (params.crop_solve_failed)
                    throw std::runtime_error("Distortion rectification failed for depth inference");
                input = core::undistort_image(input, params, input.stream());
                view.width = params.dst_width;
                view.height = params.dst_height;
                view.fx = params.dst_fx;
                view.fy = params.dst_fy;
                view.cx = params.dst_cx;
                view.cy = params.dst_cy;
            }
            auto output = model->forward(input.unsqueeze(0), req.depth_tokens);
            if (!output)
                throw std::runtime_error(std::string(output.error().detail()));
            auto point_head = output->points.contiguous().to(Device::CPU, stream);
            auto mask = output->mask.contiguous().to(Device::CPU, stream);
            auto metric_scale = output->metric_scale.contiguous().to(Device::CPU, stream);
            view.normal = output->normal.contiguous().to(Device::CPU, stream);
            view.rgb = input.mul(255.f).to(DataType::UInt8).permute({1, 2, 0}).contiguous().to(Device::CPU, stream);
            const auto status = cudaStreamSynchronize(stream);
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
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
            view.moge_metric_scale = metric_scale.ptr<float>()[0];
            view.moge_calibration = recoverUprightMogeDepthShift(
                {point_head.ptr<float>(), count * 3}, {mask.ptr<float>(), count},
                domain ? std::span<const uint8_t>(domain, count) : std::span<const uint8_t>{},
                view.width, view.height, view.fx, view.fy, view.cx, view.cy, quarter);
            if (quarter) {
                point_head = restore_moge_head(point_head, width, quarter, true);
                mask = restore_moge_head(mask, width, quarter);
                view.normal = restore_moge_head(view.normal, width, quarter, true);
                view.rgb = restore_moge_head(view.rgb, width, quarter);
            }
            const auto* p = point_head.ptr<float>();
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
            const bool calibrated = view.moge_calibration.valid && std::isfinite(view.moge_metric_scale) && view.moge_metric_scale > 0;
            // Complete upstream MoGe inference: shift the affine point map to the
            // optical camera, then apply the model's metric-scale head. Alignment
            // to the tracker still estimates the map-unit conversion from observations.
            for (size_t i = 0; i < count; ++i) {
                const double z = (p[3 * i + 2] + view.moge_calibration.shift) * view.moge_metric_scale;
                // Empty/invalid model support rejects this view; it must not stop
                // the whole capture or erase an already published surface.
                view.raw_depth[i] = calibrated && std::isfinite(z) && z > 0 ? float(z) : 0;
                if (!view.raw_depth[i])
                    view.mask[i] = 0;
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
                    const auto planes = read_view(view);
                    const auto normal = planes.normal.cpu().contiguous();
                    const auto mask = planes.lease ? planes.lease.mask_values() : std::span<const float>(view.mask);
                    if (normal.is_valid()) {
                        view.accepted_normal_shape = normal.shape();
                        view.accepted_payload = CompressedDepthPlanes::try_create(view.width, view.height,
                                                                                  view.accepted_depth, std::span<const float>(normal.ptr<float>(), normal.numel()), mask,
                                                                                  view.learned_raw_payload.get());
                        if (!view.accepted_payload)
                            view.accepted_normal_shape = {};
                    }
                }
                if (!view.learned_raw_payload && !view.raw_depth.empty() && view.accepted_payload) {
                    const auto lease = view.accepted_payload->acquire();
                    if (lease)
                        view.learned_raw_payload = CompressedDepthPlanes::try_create(
                            view.width, view.height, view.raw_depth, lease.normal_values(),
                            view.mask.empty() ? lease.mask_values() : std::span<const float>(view.mask),
                            view.accepted_payload.get());
                }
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
                        const auto cpu = view.rgb.cpu().contiguous();
                        const size_t bytes = cpu.bytes();
                        const size_t bound = ZSTD_compressBound(bytes);
                        if (bytes && bound && bound <= std::vector<uint8_t>().max_size()) {
                            std::vector<uint8_t> compressed(bound);
                            const size_t written = ZSTD_compress(compressed.data(), compressed.size(), cpu.data_ptr(), bytes, 1);
                            if (!ZSTD_isError(written) && written) {
                                compressed.resize(written);
                                view.rgb_compressed = std::make_shared<const std::vector<uint8_t>>(std::move(compressed));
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
                if (!view.camera.depth_image_path.empty() || !view.camera.depth_fusion_image_path.empty()) {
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
        void refine_learned_depth(std::vector<CachedView*>& accepted, const Snapshot& state, const DepthStepRequest& request,
                                  DepthStepDiagnostics& diag, bool finishing_drain, double source_time, std::stop_token stop) {
            if (!refinement_content_hashes.empty() && (finishing_drain || request.drain || (diag.map_version & 7u) == 0u))
                prune_refinement_content_hashes(state);
            const auto view_rgb_path = [](const CachedView& view) -> std::filesystem::path {
                if (!view.camera.depth_fusion_image_path.empty())
                    return view.camera.depth_fusion_image_path;
                if (view.camera.depth_rectified)
                    return view.camera.depth_image_path;
                return {};
            };
            const auto source_for = [this, &view_rgb_path](const CachedView& view) {
                auto rgb = view.rgb;
                const bool resident = rgb.is_valid();
                const auto path = view_rgb_path(view);
                if (!rgb.is_valid() && !path.empty()) {
                    int width = 0, height = 0;
                    rgb = load_cached_rgb_path(view.id, path, width, height);
                    if (width != view.width || height != view.height)
                        throw std::runtime_error("Refinement RGB dimensions differ from depth view");
                }
                auto& content = refinement_content_hashes[view.id];
                if (!resident)
                    content.view_rgb = {};
                const uint64_t hash = resident
                                          ? hash_resident_cpu_tensor(view.rgb, content.view_rgb)
                                          : (!path.empty() && rgb.is_valid()
                                                 ? file_path_identity_hash(path, view.width, view.height)
                                                 : (rgb.is_valid() ? tensor_content_hash(rgb) : uint64_t(0)));
                LearnedDepthRefineSource source{std::move(rgb), view.width, view.height, float(view.fx), float(view.fy),
                                                float(view.cx), float(view.cy), glm::mat3(view.camera.rotation), glm::vec3(view.camera.center),
                                                view.id, view.camera.timestamp, view.camera.lens_index, view.rgb_revision, hash};
                attach_refinement_exposure_mask(source, view.camera.depth_valid_mask, view.width, view.height, &content.mask);
                return source;
            };
            const auto source_for_camera = [this](const CameraSample& camera) {
                auto rgb = camera.image_rgb;
                const bool resident = rgb.is_valid();
                if (!rgb.is_valid() && !camera.depth_image_path.empty()) {
                    int width = 0, height = 0;
                    rgb = load_cached_rgb_path(camera.id, camera.depth_image_path, width, height);
                }
                if (!rgb.is_valid() || rgb.ndim() != 3)
                    return LearnedDepthRefineSource{};
                const int width = int(rgb.shape()[1]), height = int(rgb.shape()[0]);
                auto& content = refinement_content_hashes[camera.id];
                if (!resident)
                    content.image = {};
                const uint64_t hash = resident
                                          ? hash_resident_cpu_tensor(camera.image_rgb, content.image)
                                          : (!camera.depth_image_path.empty()
                                                 ? file_path_identity_hash(camera.depth_image_path, width, height)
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
                if (camera.depth_image_path.empty())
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
                const auto info = core::get_image_info(camera.depth_image_path);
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
                const uint64_t rgb_hash = camera.image_rgb.is_valid()
                                              ? hash_resident_cpu_tensor(camera.image_rgb, content.image)
                                              : (!camera.depth_image_path.empty()
                                                     ? file_path_identity_hash(camera.depth_image_path, width, height)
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
            const auto geometry_for_view = [this, &view_rgb_path](const CachedView& view) {
                auto& content = refinement_content_hashes[view.id];
                const auto path = view_rgb_path(view);
                const uint64_t rgb_hash = view.rgb.is_valid()
                                              ? hash_resident_cpu_tensor(view.rgb, content.view_rgb)
                                              : (!path.empty()
                                                     ? file_path_identity_hash(path, view.width, view.height)
                                                     : uint64_t(0));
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
                attach_refinement_exposure_mask(source, view.camera.depth_valid_mask, view.width, view.height, &content.mask);
                source.valid_mask = {};
                return source;
            };
            std::unordered_map<uint32_t, CameraSample> pool_cameras;
            std::unordered_map<uint32_t, LearnedDepthRefineSource> camera_sources;
            std::vector<uint32_t> catalog_ids;
            std::unordered_set<uint32_t> camera_rgb_ready;
            std::unordered_set<uint32_t> camera_unusable;
            std::unordered_map<uint32_t, LearnedDepthRefineSource> view_sources;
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
                        ((!camera.image_rgb.is_valid() && camera.depth_image_path.empty()) || !(camera.fx > 0) || !(camera.fy > 0) ||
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
            };
            const auto materialize_camera = [&](uint32_t id) {
                ensure_catalog();
                if (camera_unusable.contains(id))
                    return false;
                if (camera_rgb_ready.contains(id))
                    return true;
                const auto camera = pool_cameras.find(id);
                if (camera == pool_cameras.end()) {
                    camera_unusable.insert(id);
                    return false;
                }
                LearnedDepthRefineSource loaded = source_for_camera(camera->second);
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
                return true;
            };
            const auto materialize_view = [&](const CachedView& view) -> const LearnedDepthRefineSource& {
                if (const auto cached = view_sources.find(view.id); cached != view_sources.end())
                    return cached->second;
                return view_sources.emplace(view.id, source_for(view)).first->second;
            };
            const auto in_candidate_window = [&](const CameraSample& camera, double reference_time) {
                if (required_sources.contains(camera.id))
                    return true;
                if (std::isfinite(camera.timestamp) && camera.timestamp >= source_time - 30.0)
                    return true;
                if (std::isfinite(camera.timestamp) && std::isfinite(reference_time) &&
                    std::abs(camera.timestamp - reference_time) <= 30.0)
                    return true;
                return false;
            };
            const auto build_windowed_pool = [&](double reference_time) {
                ensure_catalog();
                std::vector<LearnedDepthRefineSource> pool;
                for (uint32_t id : catalog_ids) {
                    if (camera_unusable.contains(id))
                        continue;
                    const auto camera = pool_cameras.find(id);
                    if (camera == pool_cameras.end() || !in_candidate_window(camera->second, reference_time))
                        continue;
                    pool.push_back(camera_sources[id]);
                }
                return pool;
            };
            std::vector<LearnedDepthRefineSource> accepted_pool;
            for (auto& [id, view] : cache) {
                const void* identity = view.rgb.is_valid() ? view.rgb.data_ptr() : nullptr;
                auto& content = refinement_content_hashes[id];
                const bool rgb_changed = identity != view.rgb_identity;
                if (rgb_changed) {
                    view.rgb_identity = identity;
                    ++view.rgb_revision;
                }
                if (request.learned_depth_refinement &&
                    view.camera.depth_rectified &&
                    (finishing_drain || request.drain || rgb_changed || view.rgb_hash == 0))
                    view.rgb_hash = hash_resident_cpu_tensor(view.rgb, content.view_rgb);
                if (request.diagnostics_directory.empty())
                    continue;
                if (view.map_version != diag.map_version ||
                    !view.camera.depth_rectified ||
                    (!view.rgb.is_valid() && view.camera.depth_image_path.empty()) ||
                    (view.rgb.is_valid() && (view.rgb.dtype() != DataType::UInt8 || !view.rgb.is_contiguous() || view.rgb.ndim() != 3 ||
                                             view.rgb.shape()[0] != size_t(view.height) || view.rgb.shape()[1] != size_t(view.width) || view.rgb.shape()[2] != 3)) ||
                    !(view.fx > 0) || !(view.fy > 0) || !std::isfinite(view.fx) || !std::isfinite(view.fy) ||
                    !std::isfinite(view.cx) || !std::isfinite(view.cy) || !std::isfinite(view.timestamp))
                    continue;
                bool valid = true;
                for (int column = 0; column < 3; ++column) {
                    valid = valid && std::isfinite(view.camera.center[column]);
                    for (int row = 0; row < 3; ++row)
                        valid = valid && std::isfinite(view.camera.rotation[column][row]);
                }
                if (!valid || std::abs(glm::determinant(view.camera.rotation) - 1) > 1e-3)
                    continue;
                if (view.affine_valid)
                    accepted_pool.push_back(geometry_for_view(view));
            }
            const auto refine_began = std::chrono::steady_clock::now();
            bool extra_call_issued = false;
            size_t live_refined_this_step = 0;
            std::vector<CachedView*> order(accepted.begin(), accepted.end());
            if (finishing_drain || request.drain) {
                std::ranges::stable_sort(order, {}, [](const CachedView* v) {
                    return v->learned_refinement_depth.is_valid();
                });
            }
            for (auto* view : order) {
                if (stop.stop_requested())
                    return;
                LearnedDepthRefinementDiagnostics record;
                record.keyframe_id = view->id;
                record.source_time = source_time;
                record.map_version = diag.map_version;
                if (!view->camera.depth_rectified ||
                    (!view->rgb.is_valid() && view->camera.depth_image_path.empty())) {
                    record.reason = "not_rectified";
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
                    for (size_t px = 0; px < pixels; ++px) {
                        const float z_seed = aligned[px];
                        auto& w = view->learned_refinement_witnesses[px];
                        if (w.first != UINT32_MAX) {
                            const float z_ref = refined_ptr[px];
                            if (std::isfinite(z_seed) && z_seed > 0.f && std::isfinite(z_ref) && z_ref > 0.f &&
                                z_ref >= 0.80f * z_seed && z_ref <= 1.25f * z_seed) {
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
                const bool replace_seed =
                    !rescale_in_place && !reseat_in_place && (!view->learned_refinement_seed_valid || change.revise || change.changed);
                if (replace_seed) {
                    const auto planes = read_view(*view);
                    const bool normal_valid = planes.normal.is_valid() && planes.normal.device() == Device::CPU &&
                                              planes.normal.dtype() == DataType::Float32 && planes.normal.numel() == aligned.size() * 3;
                    view->learned_refinement_seed_reason = !view->learned_refinement_seed_valid ? "initial_seed" : change.revise   ? "accepted_field_or_domain_change"
                                                                                                               : change.pure_scale ? "seed_scale_requires_image_revalidation"
                                                                                                                                   : "nonproportional_field_change";
                    if (view->learned_refinement_seed_valid && change.revise)
                        ++diag.learned_depth_refinement_seed_changes;
                    if (!view->learned_refinement_seed_valid || change.revise) {
                        ++view->learned_refinement_seed_revision;
                        view->learned_refinement_revision_depth = aligned;
                    } else {
                        record.revision_suppressed = true;
                        ++diag.learned_depth_refinement_suppressed_revisions;
                    }
                    ++view->learned_refinement_validation_revision;
                    view->learned_refinement_seed = aligned;
                    view->learned_refinement_seed_affine_revision = view->affine_revision;
                    view->accepted_depth = aligned;
                    view->learned_refinement_seed_normal.clear();
                    if (normal_valid)
                        view->learned_refinement_seed_normal.assign(planes.normal.ptr<float>(), planes.normal.ptr<float>() + planes.normal.numel());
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
                if (view->learned_refinement_seed_normal.empty()) {
                    const auto planes = read_view(*view);
                    if (!planes.normal.is_valid() || planes.normal.device() != Device::CPU || planes.normal.dtype() != DataType::Float32 ||
                        planes.normal.numel() != view->learned_refinement_seed.size() * 3) {
                        record.reason = "missing_seed_normal";
                        diag.learned_depth_refinement.push_back(std::move(record));
                        continue;
                    }
                    view->learned_refinement_seed_normal.assign(planes.normal.ptr<float>(), planes.normal.ptr<float>() + planes.normal.numel());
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
                if ((finishing_drain || request.drain) &&
                    refine_elapsed > (view->learned_refinement_initial_done ? 5.0 : 12.0)) {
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
                LearnedDepthRefineSelectionStats before, after;
                std::vector<LearnedDepthRefineSelection> selection;
                std::vector<LearnedDepthRefineSource> pool;
                std::vector<LearnedDepthRefineSource> sources;
                bool recorded_diagnostic_before = false;
                bool skip_view = false;
                for (;;) {
                    pool = build_windowed_pool(ref_geom.timestamp);
                    after = {};
                    selection = selectLearnedDepthSources(ref_geom, view->learned_refinement_seed, pool, &after,
                                                          &view->learned_refinement_selection_cache, request.learned_depth_refinement_sources,
                                                          request.learned_depth_refinement_diverse);
                    if (!request.diagnostics_directory.empty()) {
                        if (!recorded_diagnostic_before) {
                            selectLearnedDepthSources(ref_geom, view->learned_refinement_seed, accepted_pool, &before,
                                                      &view->learned_refinement_selection_cache);
                            record.candidates_before = before.candidates;
                            record.physical_candidates_before = before.physical_candidates;
                            record.eligible_before = before.eligible;
                            record.eligible_round2 = before.eligible_legacy_baseline;
                            recorded_diagnostic_before = true;
                        }
                        record.candidates_after = after.candidates;
                        record.physical_candidates_after = after.physical_candidates;
                        record.eligible_after = after.eligible;
                        record.median_seed_depth = after.median_seed_depth;
                        record.stereo_baseline = after.stereo_baseline;
                        record.pool_faces = after.pool_faces;
                        record.pool_physical_images = after.pool_physical_images;
                        record.pool_rgb_resident = after.pool_rgb_resident;
                        record.rejected_same_physical = after.rejected_same_physical;
                        record.rejected_baseline_small = after.rejected_baseline_small;
                        record.rejected_baseline_large = after.rejected_baseline_large;
                        record.rejected_overlap = after.rejected_overlap;
                    }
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
                                                       return candidate.score > weakest && !seen_source(pool[candidate.source_index]);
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
                    for (const auto& candidate : selection) {
                        if (!materialize_camera(pool[candidate.source_index].keyframe_id))
                            unusable_selected = true;
                    }
                    if (unusable_selected)
                        continue;
                    for (auto& source : sources)
                        source = camera_sources[source.keyframe_id];
                    if (!request.diagnostics_directory.empty()) {
                        record.pool_rgb_resident = 0;
                        for (const auto& source : pool) {
                            const auto live = camera_sources.find(source.keyframe_id);
                            if (live == camera_sources.end() || live->second.width != ref_geom.width ||
                                live->second.height != ref_geom.height || !live->second.rgb.is_valid())
                                continue;
                            ++record.pool_rgb_resident;
                        }
                    }
                    break;
                }
                if (skip_view)
                    continue;
                const auto& reference = materialize_view(*view);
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
                try {
                    LearnedDepthRefineOptions refine_options;
                    refine_options.collect_diagnostics = !request.diagnostics_directory.empty();
                    refine_options.pyramid = request.learned_depth_refinement_pyramid;
                    const auto result = refineLearnedDepth(reference, view->learned_refinement_seed,
                                                           view->learned_refinement_seed_normal, sources, refine_options, core::getCurrentCUDAStream());
                    record.seconds = result.seconds;
                    if (stop.stop_requested())
                        return;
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
                    auto staged_accepted = view->accepted_depth;
                    const auto* candidate_depth = result.depth.ptr<float>();
                    const auto* candidate_confidence = result.confidence.ptr<float>();
                    const bool keep_reference_witness = !view->learned_refinement_sources.empty();
                    bool field_changed = false;
                    size_t merged_supported = 0;
                    for (size_t pixel = 0; pixel < pixels; ++pixel) {
                        const uint32_t bits = pixel < result.witness_pairs.size() ? result.witness_pairs[pixel] : 0;
                        const float cost = pixel < result.summed_costs.size() ? result.summed_costs[pixel] : std::numeric_limits<float>::infinity();
                        int first = -1, second = -1, pop = 0;
                        for (int source = 0; source < int(sources.size()); ++source)
                            if (bits & (1u << source)) {
                                ++pop;
                                if (first < 0)
                                    first = source;
                                else if (second < 0)
                                    second = source;
                            }
                        const bool supported = candidate_confidence[pixel] == 1.f && first >= 0 && second >= 0 && pop == 2 &&
                                               std::isfinite(cost);
                        auto& incumbent = staged_witnesses[pixel];
                        const bool same_objective = supported &&
                                                    ((incumbent.first == sources[size_t(first)].keyframe_id && incumbent.second == sources[size_t(second)].keyframe_id) ||
                                                     (incumbent.second == sources[size_t(first)].keyframe_id && incumbent.first == sources[size_t(second)].keyframe_id));
                        // Costs from different photographs are different objectives.
                        // Keep validated incumbents until a comparable improvement exists.
                        const bool replace = supported && (incumbent.first == UINT32_MAX ||
                                                           (same_objective && cost < incumbent.cost - 1e-6f));
                        if (replace) {
                            const float old_depth = staged_accepted[pixel];
                            const float old_confidence = view->learned_refinement_confidence.is_valid()
                                                             ? view->learned_refinement_confidence.ptr<float>()[pixel]
                                                             : 0.f;
                            staged_accepted[pixel] = candidate_depth[pixel];
                            incumbent = {sources[size_t(first)].keyframe_id, sources[size_t(second)].keyframe_id, cost};
                            if (old_depth != staged_accepted[pixel] || old_confidence != 1.f)
                                field_changed = true;
                        }
                        if (incumbent.first != UINT32_MAX) {
                            ++merged_supported;
                        } else if (staged_accepted[pixel] != view->learned_refinement_seed[pixel]) {
                            staged_accepted[pixel] = view->learned_refinement_seed[pixel];
                            field_changed = true;
                        }
                    }
                    auto merged_confidence = Tensor::zeros({size_t(view->height), size_t(view->width)}, Device::CPU);
                    for (size_t pixel = 0; pixel < pixels; ++pixel)
                        merged_confidence.ptr<float>()[pixel] = staged_witnesses[pixel].first == UINT32_MAX ? 0.f : 1.f;
                    if (!view->learned_refinement_confidence.is_valid() ||
                        std::memcmp(view->learned_refinement_confidence.data_ptr(), merged_confidence.data_ptr(), merged_confidence.bytes()) != 0)
                        field_changed = true;
                    auto staged_depth = Tensor::from_vector(staged_accepted,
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
                    for (size_t index = 0; index < result.source_gates.size() && index < record.sources.size(); ++index) {
                        record.sources[index].finite_patch = result.source_gates[index].finite_patch;
                        record.sources[index].ncc_below_gate = result.source_gates[index].ncc_below_gate;
                        record.sources[index].curve_margin = result.source_gates[index].curve_margin;
                        record.sources[index].agreeing_group = result.source_gates[index].agreeing_group;
                    }
                    auto staged_selection = record;
                    record.refined = true;
                    const auto positive = std::count_if(view->learned_refinement_seed.begin(), view->learned_refinement_seed.end(),
                                                        [](float z) { return std::isfinite(z) && z > 0; });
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
                    if (!request.diagnostics_directory.empty()) {
                        try {
                            const auto directory = request.diagnostics_directory / "learned_refinement";
                            lfs::core::native_fs::create_directories(directory);
                            const auto prefix = directory / std::to_string(view->id);
                            const auto save = [&](const char* suffix, const float* data, size_t count) {
                                auto field_path = prefix;
                                field_path += suffix;
                                std::ofstream output(lfs::core::native_fs::native_path(field_path), std::ios::binary);
                                output.write(reinterpret_cast<const char*>(data), std::streamsize(count * sizeof(float)));
                                if (!output)
                                    throw std::runtime_error("Cannot write learned refinement field");
                            };
                            save(".seed.f32", view->learned_refinement_seed.data(), view->learned_refinement_seed.size());
                            save(".depth.f32", view->learned_refinement_depth.ptr<float>(), pixels);
                            save(".confidence.f32", view->learned_refinement_confidence.ptr<float>(), pixels);
                            nlohmann::json rotation = nlohmann::json::array();
                            for (int row = 0; row < 3; ++row)
                                rotation.push_back({view->camera.rotation[0][row], view->camera.rotation[1][row], view->camera.rotation[2][row]});
                            nlohmann::json metadata = {{"id", view->id}, {"timestamp", view->timestamp}, {"lens", view->camera.lens_index}, {"width", view->width}, {"height", view->height}, {"intrinsics", {view->fx, view->fy, view->cx, view->cy}}, {"world_from_view_rotation", rotation}, {"center", {view->camera.center.x, view->camera.center.y, view->camera.center.z}}, {"seed_revision", record.seed_revision}, {"map_version", diag.map_version}, {"source_count", sources.size()}, {"seed_scale", view->learned_refinement_scale}, {"seed_shift", view->learned_refinement_shift}, {"supported", result.supported}, {"positive_seed", positive}};
                            metadata["supported"] = merged_supported;
                            metadata["proposal_supported"] = result.supported;
                            metadata["attempt"] = record.attempt;
                            metadata["seconds"] = record.seconds;
                            metadata["source_time"] = source_time;
                            metadata["extra_call"] = is_extra_call;
                            metadata["lifetime_extra_calls"] = view->learned_refinement_extra_calls;
                            metadata["witness_invalidated"] = record.witness_invalidated;
                            metadata["sources"] = nlohmann::json::array();
                            for (const auto& source : record.sources)
                                metadata["sources"].push_back({{"id", source.keyframe_id}, {"timestamp", source.timestamp}, {"lens", source.lens_index}, {"score", source.score}});
                            auto metadata_path = prefix;
                            metadata_path += ".json";
                            std::ofstream output(lfs::core::native_fs::native_path(metadata_path));
                            output << metadata.dump(2) << '\n';
                            if (!output)
                                throw std::runtime_error("Cannot write learned refinement camera");
                            if (diagnostic_temporal_capture_history) {
                                const auto history = request.diagnostics_directory / "temporal_history" /
                                                     std::format("{}_{}", view->id, record.attempt);
                                for (const bool merged : {false, true}) {
                                    const auto fields = history / (merged ? "merged" : "proposal") / "learned_refinement";
                                    lfs::core::native_fs::create_directories(fields);
                                    const auto capture = fields / std::to_string(view->id);
                                    const auto write_field = [&](const char* suffix, const float* data) {
                                        auto capture_path = capture;
                                        capture_path += suffix;
                                        std::ofstream field(lfs::core::native_fs::native_path(capture_path), std::ios::binary);
                                        field.write(reinterpret_cast<const char*>(data), std::streamsize(pixels * sizeof(float)));
                                        if (!field)
                                            throw std::runtime_error("Cannot write temporal refinement field");
                                    };
                                    write_field(".seed.f32", view->learned_refinement_seed.data());
                                    write_field(".depth.f32", merged ? view->learned_refinement_depth.ptr<float>() : result.depth.ptr<float>());
                                    write_field(".confidence.f32", merged ? view->learned_refinement_confidence.ptr<float>() : result.confidence.ptr<float>());
                                    auto camera = metadata;
                                    camera["field"] = merged ? "merged" : "proposal";
                                    camera["supported"] = merged ? merged_supported : result.supported;
                                    auto description_path = capture;
                                    description_path += ".json";
                                    std::ofstream description(lfs::core::native_fs::native_path(description_path));
                                    description << camera.dump(2) << '\n';
                                    if (!description)
                                        throw std::runtime_error("Cannot write temporal refinement metadata");
                                }
                            }
                        } catch (const std::exception& error) {
                            LOG_WARN("Learned depth refinement diagnostic write failed: {}", error.what());
                            record.diagnostic_error = error.what();
                        }
                    }
                } catch (const std::exception& error) {
                    LOG_WARN("Learned depth refinement failed: {}", error.what());
                    record.reason = std::format("refinement_failed: {}", error.what());
                    record.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                }
                diag.learned_depth_refinement_seconds += record.seconds;
                diag.learned_depth_refinement.push_back(std::move(record));
            }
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
            const auto focus_read = read_view(*focus_view);
            std::vector<float> positive;
            for (const auto z : focus_read.values())
                if (std::isfinite(z) && z > 0)
                    positive.push_back(z);
            const float median_depth = quantile(std::move(positive), 0.5);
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
                            const float z = focus_read.values()[size_t(y) * focus_view->width + x];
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
            for (auto* view : nearest) {
                if (out.size() >= cap)
                    break;
                if (std::find(out.begin(), out.end(), view) == out.end())
                    out.push_back(view);
            }
            std::sort(out.begin(), out.end(), [](const CachedView* a, const CachedView* b) { return a->id < b->id; });
            return out;
        }
        std::set<uint32_t> admission_cohort;
        std::string admission_cohort_rule;
        void configure_admission_cohort(const std::filesystem::path& selection) {
            if (selection.empty())
                return;
            std::ifstream stream(lfs::core::native_fs::native_path(selection));
            if (!stream)
                throw std::runtime_error("Admission cohort selection is unavailable");
            const auto input = nlohmann::json::parse(stream);
            if (input.at("views").size() > 60)
                throw std::runtime_error("Admission cohort exceeds 60 original views");
            for (const auto& row : input.at("views"))
                if (!admission_cohort.insert(row.at("id").get<uint32_t>()).second)
                    throw std::runtime_error("Admission cohort repeats an original view identity");
            admission_cohort_rule = input.at("rule").get<std::string>();
        }
        void write_admission_cohort(const std::filesystem::path& directory, const CachedView& view) const {
            if (directory.empty() || !admission_cohort.contains(view.id))
                return;
            const auto destination = directory / "admission_cohort" / std::to_string(view.id);
            lfs::core::native_fs::create_directories(destination);
            const auto raw = read_raw_planes(view);
            if (raw.depth.empty() || raw.normal.empty() || raw.mask.empty())
                throw std::runtime_error("Selected admission cohort original prediction is unavailable");
            auto rgb = view.source_rgb;
            if (!rgb.is_valid() && view.camera.image_rgb.is_valid())
                rgb = view.camera.image_rgb;
            if (!rgb.is_valid()) {
                int width = 0, height = 0;
                rgb = load_rgb_path(view.camera.depth_image_path.empty() ? view.camera.image_path : view.camera.depth_image_path, width, height);
                if (width != view.width || height != view.height)
                    throw std::runtime_error("Selected admission cohort original RGB dimensions changed");
            }
            rgb = rgb.cpu().contiguous();
            nlohmann::json fields = nlohmann::json::object();
            const auto field = [&](const char* name, const void* data, size_t bytes) {
                if (!data || !bytes)
                    throw std::runtime_error("Selected admission cohort input is unavailable");
                const uint64_t hash = bytes_hash(data, bytes);
                const auto filename = std::string(name) + "." + std::to_string(hash) + ".zst";
                const auto path = destination / filename;
                fields[name] = {{"file", filename}, {"bytes", bytes}, {"hash", hash}, {"encoding", "zstd"}};
                if (lfs::core::native_fs::exists(path))
                    return;
                std::vector<char> encoded(ZSTD_compressBound(bytes));
                const size_t count = ZSTD_compress(encoded.data(), encoded.size(), data, bytes, 3);
                if (ZSTD_isError(count))
                    throw std::runtime_error("Cannot compress admission cohort input");
                std::ofstream output(lfs::core::native_fs::native_path(path), std::ios::binary);
                output.write(encoded.data(), std::streamsize(count));
                if (!output)
                    throw std::runtime_error("Cannot write admission cohort input");
            };
            field("rgb", rgb.data_ptr(), rgb.bytes());
            field("optical_z", raw.depth.data(), raw.depth.size_bytes());
            field("normal", raw.normal.data(), raw.normal.size_bytes());
            field("mask", raw.mask.data(), raw.mask.size_bytes());
            if (view.camera.depth_valid_mask.is_valid())
                field("physical_mask", view.camera.depth_valid_mask.data_ptr(), view.camera.depth_valid_mask.bytes());
            const auto& camera = view.camera;
            const auto& own = camera.depthObservations();
            nlohmann::json measured = nlohmann::json::array(), projected = nlohmann::json::array();
            const auto* xyz = camera.depth_anchors.is_valid() ? camera.depth_anchors.ptr<float>() : nullptr;
            if (!own.landmark_ids.empty() && (!xyz || camera.depth_anchors.numel() != own.landmark_ids.size() * 3))
                throw std::runtime_error("Selected admission cohort measured geometry is unavailable");
            for (size_t i = 0; i < own.landmark_ids.size(); ++i) {
                const auto& ray = own.observed_bearings.at(i);
                measured.push_back({{"landmark_id", own.landmark_ids[i]}, {"observation_id", own.observation_ids.at(i)}, {"physical_observation_id", own.physical_observation_ids.at(i)}, {"keypoint_index", own.keypoint_indices.at(i)}, {"bearing", {ray.x, ray.y, ray.z}}, {"optical", {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]}}, {"heldout", physical_observation_held_out(own, i)}});
            }
            if (camera.projected_depth_anchors)
                for (const auto& anchor : *camera.projected_depth_anchors)
                    projected.push_back({{"landmark_id", anchor.landmark_id},
                                         {"source_physical_observation_id", anchor.source_physical_observation_id},
                                         {"world", {anchor.world.x, anchor.world.y, anchor.world.z}},
                                         {"heldout", mix64(anchor.source_physical_observation_id) % 5 == 0}});
            nlohmann::json rotation = nlohmann::json::array();
            for (int row = 0; row < 3; ++row)
                rotation.push_back({camera.rotation[0][row], camera.rotation[1][row], camera.rotation[2][row]});
            const nlohmann::json metadata = {{"format", "lichtfeld-admission-cohort-v1"}, {"id", view.id}, {"selection_rule", admission_cohort_rule}, {"map_version", view.map_version}, {"lens", camera.lens_index}, {"face", camera.depth_view_index % 6}, {"timestamp", camera.timestamp}, {"physical_pair", uint64_t(camera.id / 12)}, {"width", view.width}, {"height", view.height}, {"intrinsics", {view.fx, view.fy, view.cx, view.cy}}, {"center", {camera.center.x, camera.center.y, camera.center.z}}, {"world_from_view_rotation", rotation}, {"quarter_turn_ccw", camera.depth_image_quarter_turns}, {"image_up_available", camera.depth_image_up_available}, {"image_up_reason", camera.depth_image_up_reason}, {"image_up", {camera.depth_image_up.x, camera.depth_image_up.y, camera.depth_image_up.z}}, {"fields", fields}, {"measured", measured}, {"projected", projected}, {"alignment", view_alignment_json(view, true, "cohort_original_fields")}};
            std::ofstream output(lfs::core::native_fs::native_path(destination / "metadata.json"));
            output << metadata.dump() << '\n';
            if (!output)
                throw std::runtime_error("Cannot write admission cohort metadata");
        }
        void write_diagnostics(const std::filesystem::path& directory, const DepthStepDiagnostics& diag,
                               const bool write_summary_files = true) {
            if (directory.empty())
                return;
            std::error_code ec;
            if (!lfs::core::native_fs::exists(directory, ec))
                return;
            nlohmann::json learned_refinement = nlohmann::json::array();
            for (const auto& view : diag.learned_depth_refinement) {
                nlohmann::json sources = nlohmann::json::array();
                for (const auto& source : view.sources)
                    sources.push_back({{"id", source.keyframe_id}, {"timestamp", source.timestamp}, {"lens", source.lens_index}, {"baseline", source.baseline}, {"baseline_fraction", source.baseline_fraction}, {"overlap", source.overlap}, {"score", source.score}, {"finite_patch", source.finite_patch}, {"ncc_below_gate", source.ncc_below_gate}, {"curve_margin", source.curve_margin}, {"agreeing_group", source.agreeing_group}});
                learned_refinement.push_back({{"id", view.keyframe_id}, {"source_time", view.source_time}, {"map_version", view.map_version}, {"refined", view.refined}, {"seed_revision", view.seed_revision}, {"seed_reason", view.seed_reason}, {"attempt", view.attempt}, {"source_count", view.source_count}, {"diagnostic_error", view.diagnostic_error}, {"supported_fraction", view.supported_fraction}, {"seconds", view.seconds}, {"reason", view.reason}, {"sources", std::move(sources)}});
                learned_refinement.back()["source_pool"] = {{"faces_before", view.candidates_before}, {"faces_after", view.candidates_after}, {"physical_before", view.physical_candidates_before}, {"physical_after", view.physical_candidates_after}, {"pool_faces", view.pool_faces}, {"pool_physical_images", view.pool_physical_images}, {"pool_rgb_resident", view.pool_rgb_resident}, {"rejected_same_physical", view.rejected_same_physical}, {"rejected_baseline_small", view.rejected_baseline_small}, {"rejected_baseline_large", view.rejected_baseline_large}, {"rejected_overlap", view.rejected_overlap}, {"eligible_before", view.eligible_before}, {"eligible_after", view.eligible_after}, {"eligible_round2", view.eligible_round2}, {"median_seed_depth", view.median_seed_depth}, {"stereo_baseline", view.stereo_baseline}};
                learned_refinement.back()["revision_suppressed"] = view.revision_suppressed;
                learned_refinement.back()["validation_revision"] = view.validation_revision;
                learned_refinement.back()["witness_invalidated"] = view.witness_invalidated;
                learned_refinement.back()["rescaled"] = view.rescaled;
                learned_refinement_records[view.keyframe_id] = learned_refinement.back();
                if (view.refined) {
                    learned_refinement_results[view.keyframe_id] = learned_refinement.back();
                    ++learned_refinement_counts[view.keyframe_id];
                }
            }
            learned_refinement_attempts += diag.learned_depth_refinement_attempts;
            learned_refinement_retries += diag.learned_depth_refinement_retries;
            learned_refinement_k2_runs += diag.learned_depth_refinement_k2_runs;
            learned_refinement_seed_changes += diag.learned_depth_refinement_seed_changes;
            learned_refinement_suppressed_revisions += diag.learned_depth_refinement_suppressed_revisions;
            learned_refinement_rescales += diag.learned_depth_refinement_rescales;
            learned_refinement_skips += diag.learned_depth_refinement_skipped;
            learned_refinement_seconds += diag.learned_depth_refinement_seconds;
            learned_refinement_witness_changes += diag.learned_depth_refinement_witness_changes;
            if (write_summary_files) {
                nlohmann::json refinement_summary = {{"refined_views", learned_refinement_results.size()},
                                                     {"attempts", learned_refinement_attempts},
                                                     {"retries", learned_refinement_retries},
                                                     {"k2_runs", learned_refinement_k2_runs},
                                                     {"accepted_scale_changes", learned_refinement_seed_changes},
                                                     {"suppressed_revisions", learned_refinement_suppressed_revisions},
                                                     {"pure_scale_updates", learned_refinement_rescales},
                                                     {"skipped", learned_refinement_skips},
                                                     {"total_refine_seconds", learned_refinement_seconds},
                                                     {"witness_changes", learned_refinement_witness_changes},
                                                     {"views", nlohmann::json::array()}};
                double support_sum = 0;
                size_t refined_accepted = 0, final_accepted = 0, positive_support = 0;
                for (const auto& [id, result] : learned_refinement_results) {
                    const auto found = cache.find(id);
                    if (found != cache.end() && found->second.affine_valid)
                        ++refined_accepted;
                }
                for (const auto& [id, view] : cache) {
                    if (!view.affine_valid)
                        continue;
                    ++final_accepted;
                    double support = 0;
                    if (view.learned_refinement_depth.is_valid() && view.learned_refinement_confidence.is_valid()) {
                        support = double(std::count_if(view.learned_refinement_confidence.ptr<float>(),
                                                       view.learned_refinement_confidence.ptr<float>() + view.learned_refinement_confidence.numel(),
                                                       [](float value) { return value == 1.f; }));
                        size_t positive = std::count_if(view.learned_refinement_seed.begin(), view.learned_refinement_seed.end(),
                                                        [](float value) { return std::isfinite(value) && value > 0; });
                        support = positive ? support / positive : 0;
                    }
                    support_sum += support;
                    if (support > 0)
                        ++positive_support;
                }
                refinement_summary["mean_supported_fraction"] = final_accepted ? support_sum / final_accepted : 0.;
                refinement_summary["final_accepted_targets"] = final_accepted;
                refinement_summary["positive_support_targets"] = positive_support;
                refinement_summary["positive_support_reach"] = final_accepted ? double(positive_support) / final_accepted : 0.;
                refinement_summary["refined_accepted_views"] = refined_accepted;
                size_t current_refined = 0;
                for (const auto& [id, record] : learned_refinement_records) {
                    nlohmann::json view = {{"id", id}, {"last_record", record}, {"refine_count", learned_refinement_counts[id]}};
                    if (learned_refinement_results.contains(id))
                        view["last_refinement"] = learned_refinement_results.at(id);
                    const auto found = cache.find(id);
                    const bool accepted = found != cache.end() && found->second.affine_valid;
                    const bool refined = accepted && found->second.learned_refinement_depth.is_valid() && !found->second.learned_refinement_sources.empty();
                    view["accepted"] = accepted;
                    view["current_refined"] = refined;
                    view["current_seed_revision"] = found == cache.end() ? 0 : found->second.learned_refinement_seed_revision;
                    if (refined)
                        ++current_refined;
                    refinement_summary["views"].push_back(std::move(view));
                }
                refinement_summary["current_refined_accepted_views"] = current_refined;
                std::vector<const CachedView*> listed;
                listed.reserve(cache.size());
                for (const auto& [id, view] : cache)
                    listed.push_back(&view);
                std::sort(listed.begin(), listed.end(), [](const CachedView* a, const CachedView* b) { return a->id < b->id; });
                {
                    std::ofstream align_out(lfs::core::native_fs::native_path(directory / "depth_alignment.json"));
                    align_out << "[\n";
                    for (size_t i = 0; i < listed.size(); ++i) {
                        if (i > 0)
                            align_out << ",\n";
                        align_out << view_alignment_json(*listed[i], true,
                                                         listed[i]->affine_valid ? "affine_accepted" : "affine_rejected")
                                         .dump();
                    }
                    align_out << "\n]\n";
                }
                if (!admission_cohort.empty()) {
                    nlohmann::json inventory = nlohmann::json::array();
                    for (const auto id : admission_cohort) {
                        const auto found = cache.find(id);
                        inventory.push_back({{"id", id}, {"available", found != cache.end()}, {"reason", found != cache.end() ? "original_prediction_retained" : "view_not_inferred"}});
                        if (found != cache.end())
                            write_admission_cohort(directory, found->second);
                    }
                    lfs::core::native_fs::create_directories(directory / "admission_cohort");
                    std::ofstream(lfs::core::native_fs::native_path(directory / "admission_cohort" / "manifest.json")) << nlohmann::json{{"rule", admission_cohort_rule}, {"views", inventory}}.dump(2) << '\n';
                }
                nlohmann::json refinement = last_graph;
                refinement["method"] = "Log-depth scales with fixed tracker poses";
                refinement["accepted"] = diag.graph_decision == DepthDecision::Accepted;
                refinement["decision"] = decision_name(diag.graph_decision);
                refinement["reason"] = diag.graph_reason;
                refinement["temporal_proxy_pairs"] = diag.temporal_proxy_pairs;
                refinement["speculative_revisit_pairs"] = diag.speculative_revisit_pairs;
                refinement["proven_sequential_pairs"] = diag.proven_sequential_pairs;
                refinement["proven_loop_pairs"] = diag.proven_loop_pairs;
                refinement["residuals"] = diag.graph_residuals;
                refinement["holdout_median_before"] = std::isfinite(diag.candidate.sparse_median_before) ? nlohmann::json(diag.candidate.sparse_median_before) : nlohmann::json(nullptr);
                refinement["holdout_median_after"] = std::isfinite(diag.candidate.sparse_median_after) ? nlohmann::json(diag.candidate.sparse_median_after) : nlohmann::json(nullptr);
                refinement["holdout_p90_before"] = std::isfinite(diag.candidate.sparse_p90_before) ? nlohmann::json(diag.candidate.sparse_p90_before) : nlohmann::json(nullptr);
                refinement["holdout_p90_after"] = std::isfinite(diag.candidate.sparse_p90_after) ? nlohmann::json(diag.candidate.sparse_p90_after) : nlohmann::json(nullptr);
                refinement["max_relative_scale_change"] = diag.candidate.max_relative_scale_change;
                refinement["seconds"] = diag.graph_seconds;
                refinement["learned_depth_refinement_skipped"] = diag.learned_depth_refinement_skipped;
                refinement["learned_depth_refinement_seconds"] = diag.learned_depth_refinement_seconds;
                refinement["learned_depth_refinement_cpu_seconds"] = diag.learned_depth_refinement_cpu_seconds;
                refinement["learned_depth_refinement_witness_changes"] = diag.learned_depth_refinement_witness_changes;
                refinement["learned_refinement_capture_bytes"] = diag.learned_refinement_capture_bytes;
                refinement["learned_depth_refinement"] = learned_refinement;
                refinement["learned_depth_refinement_summary"] = refinement_summary;
                refinement["memory"] = {{"rectified_rgb_bytes", diag.memory.rectified_rgb_bytes},
                                        {"raw_depth_bytes", diag.memory.raw_depth_bytes},
                                        {"accepted_depth_bytes", diag.memory.accepted_depth_bytes},
                                        {"learned_payload_bytes", diag.memory.learned_payload_bytes},
                                        {"refinement_seed_witness_bytes", diag.memory.refinement_seed_witness_bytes},
                                        {"fusion_contribution_cache_bytes", diag.memory.fusion_contribution_cache_bytes},
                                        {"keyframe_preview_bytes", diag.memory.keyframe_preview_bytes},
                                        {"cached_views", diag.memory.cached_views},
                                        {"evicted_views", diag.memory.evicted_views},
                                        {"total_bytes", diag.memory.total_bytes}};
                refinement["fusion_input_seconds"] = diag.fusion_input_seconds;
                refinement["fusion_rebuild_seconds"] = diag.fusion_rebuild_seconds;
                refinement["fusion_reused_source_views"] = diag.fusion_reused_source_views;
                refinement["fusion_recomputed_source_views"] = diag.fusion_recomputed_source_views;
                refinement["fusion_cached_source_views"] = diag.fusion_cached_source_views;
                refinement["fusion_cached_contribution_bytes"] = diag.fusion_cached_contribution_bytes;
                refinement["fusion_progress_seconds"] = diag.fusion_progress_seconds;
                refinement["candidate"] = metrics_json(diag.candidate);
                refinement["applied"] = metrics_json(diag.applied);
                refinement["applied_reason"] = applied_reason;
                refinement["residual_weighting"] = diag.residual_weighting;
                refinement["working_view_ids"] = diag.working_view_ids;
                refinement["provenance"] = provenance_summary_json(diag.provenance);
                refinement["provenance_note"] =
                    "Near-in-index pairs are a temporal-neighborhood proxy, not proven SLAM sequential tracks. "
                    "Spatial-overlap pairs are speculative revisits, not proven loop observations. "
                    "ProvenSequential/ProvenLoop consume every valid root pair_provenance record for that unordered pair "
                    "and origin; sequential Huber and loop/local-geometry Cauchy stay separate. Observation and chain id 0 "
                    "are absent. Loop groups consume both endpoint chain IDs. Invalid/nonfinite/nonpositive empirical_weight is excluded, not replaced. "
                    "Mean of empirical_weight^2 is an uncalibrated frontend information proxy, clamped, and combined with "
                    "a separate MoGe mask confidence. Neither MoGe masks nor finite-difference lens proxies are calibrated "
                    "covariance. Frozen dense holdout pixels come only from pairs that admitted a fit edge.";
                refinement["map_version"] = diag.map_version;
                refinement["map_version_is_pose_proxy"] = diag.map_version_is_pose_proxy;
                refinement["surface_stale_for_map_version"] = diag.surface_stale_for_map_version;
                refinement["surface_map_version_compatible"] = diag.surface_map_version_compatible;
                refinement["surface_compatible_map_version"] = diag.surface_compatible_map_version;
                refinement["surface_dependency_version_match"] = diag.surface_dependency_version_match;
                refinement["surface_dependency_version_failure"] = diag.surface_dependency_version_failure;
                refinement["fusion_failure"] = diag.fusion_failure;
                refinement["fusion_fatal"] = diag.fusion_fatal;
                refinement["fusion_voxel_size"] = volume.voxel_size();
                refinement["scene_span"] = volume.scene_span();
                refinement["fusion_hash_capacity"] = volume.hashCapacity();
                refinement["fusion_contribution_generation"] = volume.evidenceGeneration();
                refinement["fusion_allocation_attempts"] = diag.fusion_allocation_attempts;
                refinement["fusion_output_count"] = diag.fusion_output_count;
                refinement["fusion_output_target"] = diag.fusion_output_target;
                refinement["overflow_voxels"] = volume.overflowVoxels();
                refinement["degenerate_normals"] = volume.degenerateNormals();
                refinement["fusion_pixels_with_zero_support"] = diag.fusion_pixels_with_zero_support;
                refinement["fusion_pixels_with_one_support"] = diag.fusion_pixels_with_one_support;
                refinement["fusion_pixels_with_two_or_more_supports"] = diag.fusion_pixels_with_two_or_more_supports;
                refinement["fusion_single_support_deposited"] = diag.fusion_single_support_deposited;
                refinement["fusion_pixels_dropped_single_support"] = diag.fusion_pixels_dropped_single_support;
                refinement["fusion_pixels_dropped_three_percent"] = diag.fusion_pixels_dropped_three_percent;
                refinement["fusion_anchor_deposits"] = diag.fusion_anchor_deposits;
                refinement["fusion_consensus_displacement_median"] = diag.fusion_consensus_displacement_median;
                refinement["fusion_consensus_displacement_p95"] = diag.fusion_consensus_displacement_p95;
                refinement["fusion_stale_views_rebuilt"] = diag.fusion_stale_views_rebuilt;
                refinement["fusion_supported_pixels_by_keyframe"] = nlohmann::json::array();
                for (const auto& view : diag.surface_views)
                    refinement["fusion_supported_pixels_by_keyframe"].push_back({view.keyframe_id, view.supported_pixels});
                std::ofstream(lfs::core::native_fs::native_path(directory / "depth_refinement.json")) << refinement.dump(2) << '\n';
            }
            nlohmann::json event = {
                {"map_version", diag.map_version},
                {"map_version_is_pose_proxy", diag.map_version_is_pose_proxy},
                {"snapshot_revision", diag.snapshot_revision},
                {"view_ids", diag.working_view_ids},
                {"decision", decision_name(diag.graph_decision)},
                {"reason", diag.graph_reason},
                {"accepted", diag.graph_decision == DepthDecision::Accepted},
                {"graph_seconds", diag.graph_seconds},
                {"validation_seconds", diag.validation_seconds},
                {"residuals", diag.graph_residuals},
                {"temporal_proxy_pairs", diag.temporal_proxy_pairs},
                {"speculative_revisit_pairs", diag.speculative_revisit_pairs},
                {"proven_sequential_pairs", diag.proven_sequential_pairs},
                {"proven_loop_pairs", diag.proven_loop_pairs},
                {"candidate", metrics_json_summary(diag.candidate)},
                {"applied", metrics_json_summary(diag.applied)},
                {"applied_reason", applied_reason},
                {"previous_surface_retained", diag.previous_surface_retained},
                {"surface_stale_for_map_version", diag.surface_stale_for_map_version},
                {"surface_map_version_compatible", diag.surface_map_version_compatible},
                {"surface_compatible_map_version", diag.surface_compatible_map_version},
                {"surface_dependency_version_match", diag.surface_dependency_version_match},
                {"surface_dependency_version_failure", diag.surface_dependency_version_failure},
                {"surface_dependency_certificate", bool(diag.surface_dependency_certificate)},
                {"surface_dependency_certificate_map_version", diag.surface_dependency_certificate ? diag.surface_dependency_certificate->producing_map_version : 0},
                {"surface_dependency_certificate_views", diag.surface_dependency_certificate ? diag.surface_dependency_certificate->dependencies.size() : 0},
                {"residual_weighting", diag.residual_weighting},
                {"provenance", provenance_summary_json(diag.provenance)}};
            event["learned_depth_refinement"] = learned_refinement;
            event["learned_depth_refinement_attempts"] = diag.learned_depth_refinement_attempts;
            event["learned_depth_refinement_retries"] = diag.learned_depth_refinement_retries;
            event["learned_depth_refinement_k2_runs"] = diag.learned_depth_refinement_k2_runs;
            event["learned_depth_refinement_seed_changes"] = diag.learned_depth_refinement_seed_changes;
            event["learned_depth_refinement_suppressed_revisions"] = diag.learned_depth_refinement_suppressed_revisions;
            event["learned_depth_refinement_rescales"] = diag.learned_depth_refinement_rescales;
            std::ofstream(lfs::core::native_fs::native_path(directory / "depth_refinement_events.jsonl"), std::ios::app) << event.dump() << '\n';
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
        static const std::string capture_failure = "Cannot publish installed fusion generations";
        return impl_->fatal_error.empty() && impl_->fusion_capture && impl_->fusion_capture->failed
                   ? capture_failure
                   : impl_->fatal_error;
    }

    DepthProcessor::DepthProcessor(std::filesystem::path weights, bool legacy_fusion, std::string surface_policy, const Options& diagnostics) : impl_(std::make_unique<Impl>()) {
        impl_->weights = std::move(weights);
        impl_->fusion_consistency.legacy_admission = legacy_fusion;
        impl_->fusion_consistency.surface_policy = surfacePolicyFromString(surface_policy);
        impl_->surface_consolidation = diagnostics.surface_consolidation;
        impl_->diagnostic_surface_carving = diagnostics.diagnostic_surface_carving;
        impl_->diagnostic_temporal_capture_history = diagnostics.diagnostic_temporal_capture_history;
        impl_->diagnostic_capture_fusion_evidence = diagnostics.diagnostic_capture_fusion_evidence;
        impl_->configure_admission_cohort(diagnostics.diagnostic_admission_cohort);
        if (diagnostics.diagnostic_fusion_local_plane && diagnostics.diagnostic_fusion_directory.empty())
            throw std::invalid_argument("diagnostic_fusion_local_plane requires diagnostic_fusion_directory");
        if (!diagnostics.diagnostic_fusion_directory.empty()) {
            impl_->fusion_consistency.local_plane.enabled = diagnostics.diagnostic_fusion_local_plane;
            impl_->fusion_consistency.evidence = makeDepthFusionEvidenceWriter(diagnostics.diagnostic_fusion_directory);
        }
        impl_->volume = DepthFusionAccumulator(impl_->fusion_consistency);
    }
    DepthProcessor::~DepthProcessor() = default;
    DepthProcessor::DepthProcessor(DepthProcessor&&) noexcept = default;
    DepthProcessor& DepthProcessor::operator=(DepthProcessor&&) noexcept = default;
    const DepthStepDiagnostics& DepthProcessor::last() const { return impl_->last; }
    size_t DepthProcessor::retainedRefinementCaptureBytes() const { return impl_->retained_refinement_capture_bytes(); }
    DepthMemoryAccounting DepthProcessor::memoryAccounting() const { return impl_->memory_accounting(); }
    bool DepthProcessor::model_loaded() const { return impl_ && impl_->model.has_value(); }

    DepthStepDiagnostics DepthProcessor::process(Snapshot& state, const DepthStepRequest& request_in,
                                                 std::stop_token stop, const std::function<void()>& publish) {
        NvtxRange step_range("depth.step");
        const auto step_began = std::chrono::steady_clock::now();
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
        const size_t step_inference_cap =
            (request.defer_fusion || request.drain || request.max_new_inferences > kDepthMaxInferencesPerStep)
                ? kDepthDrainInferencesPerStep
                : kDepthMaxInferencesPerStep;
        size_t infer_cap = std::min(request.max_new_inferences, step_inference_cap);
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
        if (!p.model && request.max_new_inferences > 0) {
            state.depth_message = "Loading MoGe-3";
            ping();
        }
        if (request.max_new_inferences > 0)
            p.ensure_model();

        std::unordered_set<uint32_t> present;
        for (const auto& c : depthCameraSamples(state))
            if (c.id != UINT32_MAX && (!request.inference_view_ids || request.inference_view_ids->contains(c.id)))
                present.insert(c.id);
        for (auto it = p.cache.begin(); it != p.cache.end();) {
            if (!present.contains(it->first)) {
                if (p.have_surface && p.surface_dependency_complete && p.depends_on_surface(it->first))
                    p.invalidate_surface_certificate();
                ++diag.views_superseded;
                it = p.cache.erase(it);
            } else
                ++it;
        }

        std::vector<const CameraSample*> eligible, need_infer;
        const double gap = view_gap(state, request);
        double last_time = -1;
        for (const auto& c : depthCameraSamples(state)) {
            if (!eligible_camera(c, request))
                continue;
            eligible.push_back(&c);
            auto cached = p.cache.find(c.id);
            if (cached != p.cache.end()) {
                if (!p.cache_input_matches(cached->second, c, state, request)) {
                    if (p.have_surface && p.surface_dependency_complete && p.depends_on_surface(c.id))
                        p.invalidate_surface_certificate();
                    p.cache.erase(cached);
                    ++diag.views_superseded;
                    need_infer.push_back(&c);
                    last_time = c.timestamp;
                    continue;
                }
                last_time = c.timestamp;
                continue;
            }
            if (!request.views_preselected && last_time >= 0 && c.timestamp - last_time < gap) {
                ++diag.views_deferred;
                continue;
            }
            need_infer.push_back(&c);
            last_time = c.timestamp;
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
            const bool keep_fused = (!request.drain || state.lens_count != 2) && view.fused && view.fused_map_version != 0 &&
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
                ok = p.affine_align(view, c, request.diagnostic_anchor_quality, geometry_refit);
            }
            view.fusion_depth_cpu = {};
            view.fusion_depth_revision = 0;
            view.fusion_coverage.valid = false;
            if (ok && keep_fused)
                view.fused = true;
            if (!ok && c.depth_rectified) {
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
            const bool ok = p.affine_align(*view_ptr, *cam_ptr, request.diagnostic_anchor_quality, true);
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
            state.depth_message = std::format("Estimating depth {} / {}", p.cache.size() + 1, state.depth_total);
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
                ok = p.affine_align(view, *camera, request.diagnostic_anchor_quality, false);
            }
            // Every prediction remains available for future pose/anchor refits.
            if (camera->depth_rectified)
                view.freeze_raw_planes();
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

        // CPU-only retry for previously rejected rig faces once a sibling face on the same exposure
        // or >= 3 nearby peers within 5 s gain an independent holdout calibration.
        {
            std::unordered_map<uint32_t, uint32_t> calibrated_siblings;
            std::vector<double> calibrated_times;
            for (const auto& [id, v] : p.cache) {
                if (v.affine_valid && v.camera.depth_rectified &&
                    v.calibration_reason == "fitted_with_independent_holdout") {
                    ++calibrated_siblings[id / 12];
                    calibrated_times.push_back(v.timestamp);
                }
            }
            if (!calibrated_times.empty()) {
                std::sort(calibrated_times.begin(), calibrated_times.end());
                std::unordered_map<uint32_t, const CameraSample*> current_cameras;
                current_cameras.reserve(depthCameraSamples(state).size());
                for (const auto& cam : depthCameraSamples(state))
                    current_cameras[cam.id] = &cam;
                for (auto& [id, v] : p.cache) {
                    if (stop.stop_requested() || v.affine_valid || !v.camera.depth_rectified ||
                        v.fit_pairs.size() < 20 || v.held_out.size() < 10 ||
                        (v.raw_depth.empty() && !v.learned_raw_payload))
                        continue;
                    const auto sib_it = calibrated_siblings.find(id / 12);
                    const uint32_t same_pair = sib_it == calibrated_siblings.end() ? 0u : sib_it->second;
                    const auto lo = std::lower_bound(calibrated_times.begin(), calibrated_times.end(), v.timestamp - 5.0);
                    const auto hi = std::upper_bound(calibrated_times.begin(), calibrated_times.end(), v.timestamp + 5.0);
                    const uint32_t nearby = static_cast<uint32_t>(hi - lo);
                    if (same_pair == 0 && nearby < 3)
                        continue;
                    const uint32_t evidence = (same_pair << 16) | std::min<uint32_t>(nearby, 0xFFFFu);
                    if (evidence <= v.sibling_retry_seen)
                        continue;
                    v.sibling_retry_seen = evidence;
                    const auto cam_it = current_cameras.find(id);
                    if (cam_it == current_cameras.end())
                        continue;
                    if (p.affine_align(v, *cam_it->second, request.diagnostic_anchor_quality, true)) {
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
                        vd.reason = "rig_sibling_scale_retry";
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
        {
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

        bool ran_graph = false;
        if (work.size() >= 2 && std::isfinite(span) && span > 0 &&
            !request.defer_fusion && !stop.stop_requested() && (affine_work || global)) {
            state.depth_message = "Refining depth agreement";
            ping();
            NvtxRange graph_range("depth.graph");
            std::vector<std::vector<CachedView*>> graph_windows;
            if (global && state.lens_count == 2 && accepted.size() > neighbor_cap) {
                auto by_time = accepted;
                std::ranges::sort(by_time, {}, &CachedView::timestamp);
                const size_t stride = std::max<size_t>(1, neighbor_cap / 2);
                for (size_t first = 0; first < by_time.size(); first += stride) {
                    const size_t pivot = std::min(first + stride / 2, by_time.size() - 1);
                    auto win = p.neighborhood(accepted, by_time[pivot]->timestamp, neighbor_cap, request.pair_provenance);
                    if (win.size() >= 2)
                        graph_windows.push_back(std::move(win));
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
                std::vector<GraphView> graph;
                graph.reserve(win.size());
                std::vector<NativeReadView> reads;
                reads.reserve(win.size());
                for (auto* v : win) {
                    v->restore_evicted_affine_depth();
                    if (v->width <= 0 || v->height <= 0 ||
                        v->affine_depth.size() != size_t(v->width) * size_t(v->height))
                        continue;
                    reads.push_back(read_view(*v));
                    const auto& read = reads.back();
                    if (!read.mask || read.mask->size() != v->affine_depth.size()) {
                        reads.pop_back();
                        continue;
                    }
                    valid_win.push_back(v);
                    GraphView g;
                    g.id = v->id;
                    g.camera = v->camera;
                    g.width = v->width;
                    g.height = v->height;
                    g.fx = v->fx;
                    g.fy = v->fy;
                    g.cx = v->cx;
                    g.cy = v->cy;
                    g.affine = &v->affine_depth;
                    g.mask = read.mask;
                    g.normal = &read.normal;
                    g.fit_pairs = v->fit_pairs;
                    g.held_out = v->held_out;
                    graph.push_back(std::move(g));
                }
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
                p.last_graph = {{"attempted", result.attempted}, {"reason", result.reason}, {"scales", result.scales}, {"admitted_pairs", result.admitted_pairs}, {"sequential_observation_ids", result.sequential_observation_ids}, {"sequential_track_ids", result.sequential_track_ids}, {"loop_observation_ids", result.loop_observation_ids}, {"loop_track_ids", result.loop_track_ids}, {"local_geometry_observation_ids", result.local_observation_ids}, {"local_geometry_chain_ids", result.local_track_ids}, {"id_lists_stored", result.provenance.id_lists_stored}, {"id_lists_bytes", result.provenance.id_lists_bytes}};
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
                        if ((state.lens_count == 2 && request.drain) || scale_moved)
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
                        if ((state.lens_count == 2 && request.drain) || scale_moved)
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
        if (!ran_graph) {
            p.last_graph = {{"attempted", false},
                            {"reason", diag.graph_reason.empty() ? "skipped_no_graph" : diag.graph_reason},
                            {"admitted_pairs", nlohmann::json::array()},
                            {"sequential_observation_ids", nlohmann::json::array()},
                            {"sequential_track_ids", nlohmann::json::array()},
                            {"loop_observation_ids", nlohmann::json::array()},
                            {"loop_track_ids", nlohmann::json::array()},
                            {"id_lists_stored", false},
                            {"id_lists_bytes", 0}};
        }

        if (request.learned_depth_refinement && !request.defer_fusion && !stop.stop_requested()) {
            const auto began = std::chrono::steady_clock::now();
            NvtxRange refine_range("depth.refine_learned");
            p.refine_learned_depth(accepted, state, request, diag, global, state.timestamp, stop);
            diag.learned_depth_refinement_cpu_seconds = std::max(0., std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count() - diag.learned_depth_refinement_seconds);
        }

        diag.applied = p.applied;
        if (diag.graph_reason.empty())
            diag.graph_reason = p.applied_reason;

        const bool map_mismatch = p.have_surface && p.surface_map_version != diag.map_version;
        if (map_mismatch) {
            if (!diag.map_version_is_pose_proxy && p.dependency_matches()) {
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
            const bool pose_moved = (rig_fusion && request.drain) ? (!pose_equal_exact(v->fused_camera, v->camera) ||
                                                                     v->fused_pose_rev != v->pose_rev)
                                                                  : pose_voxels > live_pose_bound;
            const bool map_moved = rig_fusion && request.drain && v->fused_map_version != diag.map_version &&
                                   !diag.surface_dependency_version_match;
            const bool rebuild_this = (rig_fusion && request.drain) ? (content_changed || anchors_changed || pose_moved || map_moved)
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
        const bool starting_fusion_capture = !request.diagnostics_directory.empty() && !p.fusion_capture;
        if (starting_fusion_capture) {
            p.fusion_capture = std::make_shared<FusionHostCapture>();
            p.fusion_capture->directory = request.diagnostics_directory / "fusion_inputs";
        }
        const bool capture_contributions = finishing_drain && !p.fusion_consistency.evidence &&
                                           !request.diagnostics_directory.empty() && p.diagnostic_capture_fusion_evidence;
        if (capture_contributions) {
            p.fusion_consistency.evidence = makeDepthFusionEvidenceWriter(request.diagnostics_directory / "fusion_evidence");
            p.volume = p.volume.voxel_size() > 0 ? DepthFusionAccumulator(p.volume.voxel_size(), p.fusion_consistency)
                                                 : DepthFusionAccumulator(p.fusion_consistency);
        }
        const bool final_surface_consolidation =
            finishing_drain && p.surface_consolidation != SurfaceConsolidationMode::Off;
        const auto rebuild_age = std::chrono::duration<double>(std::chrono::steady_clock::now() - p.last_full_rebuild).count();
        const bool rebuild_interval_ok = p.last_full_rebuild.time_since_epoch().count() == 0 ||
                                         rebuild_age >= kDepthFusionRebuildMinIntervalSeconds;
        const bool want_rebuild = !request.defer_fusion &&
                                  (p.volume.empty() || starting_fusion_capture ||
                                   (rebuild_inputs_changed && (p.fusion_consistency.local_plane.enabled || bool(p.fusion_consistency.evidence))) ||
                                   (rebuild_inputs_changed && (finishing_drain || request.allow_full_refusion)) ||
                                   (dirty_refit && bounded_dirty_refit) ||
                                   (dirty_refit && !bounded_dirty_refit && rebuild_interval_ok));
        const bool consolidate_existing_surface = final_surface_consolidation && !want_rebuild && p.have_surface &&
                                                  !p.surface_consolidated;
        const auto fuse_progress = [&](size_t done) {
            const auto started = std::chrono::steady_clock::now();
            state.depth_message = std::format("Fusing surfaces {} / {}", done, accepted.size());
            ping();
            diag.fusion_progress_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        };

        size_t new_unfused = 0;
        for (const auto* v : unfused)
            if (v->fused_map_version == 0)
                ++new_unfused;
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
                        assign_fusion_neighbors(fusion, fusion_views, float(span));
                    }
                    diag.fusion_input_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fuse_began).count();
                    if (p.fusion_capture)
                        p.fusion_capture->prepare(fusion, fusion_views, diag.map_version, 0, fusion.size(), true);
                    auto candidate_volume = p.volume.forkForUpdate();
                    candidate_volume.map_version = diag.map_version;
                    DepthFusionResult result;
                    {
                        NvtxRange rebuild_range("depth.fusion_rebuild");
                        result = candidate_volume.rebuild(fusion, float(span), stop, fuse_progress);
                    }
                    if (p.fusion_capture)
                        p.fusion_capture->finish(!stop.stop_requested() && result.points.is_valid(), result.evidence_generation, &candidate_volume);
                    diag.fusion_rebuild_seconds = result.seconds;
                    diag.fusion_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fuse_began).count();
                    if (!stop.stop_requested() && result.points.is_valid()) {
                        p.volume = std::move(candidate_volume);
                        p.store_surface(state, diag, result, diag.map_version, true, false,
                                        p.make_dependencies(fusion_views, fusion), publish,
                                        std::format("{} depth points from {} checked views", result.points.shape()[0], accepted.size()));
                        fused_ok = true;
                        if (p.fusion_capture)
                            p.fusion_capture->installed(diag.map_version);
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
                    }
                } else if (consolidate_existing_surface) {
                    NvtxRange consolidation_range("depth.consolidation");
                    const auto consolidation_began = std::chrono::steady_clock::now();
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
                    consolidation_parameters.remove_outliers = p.surface_consolidation == SurfaceConsolidationMode::On;
                    if (consolidation_parameters.remove_outliers && !p.diagnostic_surface_carving) {
                        consolidation_parameters.carve_visibility = false;
                        consolidation_parameters.tube_height_fraction = 0;
                    }
                    if (state.gravity_alignment.source != GravitySource::Imu &&
                        result.normals.is_valid() && result.normals.ndim() == 2 &&
                        result.normals.shape()[0] >= 500 && result.normals.shape()[1] == 3) {
                        const auto normals_cpu = result.normals.cpu().contiguous();
                        const auto visual = estimateVisualGravityFromPoses(
                            state.trajectorySamples(), normals_cpu.ptr<float>(), normals_cpu.shape()[0]);
                        if (visual.available && visual.source == GravitySource::VisualNormals)
                            state.gravity_alignment = visual;
                    }
                    if (state.gravity_alignment.available && gravityDirectionValid(state.gravity_alignment.down_map)) {
                        const glm::dvec3 up = -state.gravity_alignment.down_map;
                        consolidation_parameters.up_hint = glm::vec3(float(up.x), float(up.y), float(up.z));
                    }
                    consolidateDepthSurface(result, camera_centers, float(span), stop, consolidation_parameters, fusion);
                    diag.fusion_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - consolidation_began).count();
                    if (!stop.stop_requested() && result.points.is_valid()) {
                        const auto producing_map_version = p.surface_map_version;
                        p.store_surface(state, diag, result, producing_map_version, false, false, p.surface_dependencies, publish,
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
                            if (p.fusion_capture)
                                p.fusion_capture->prepare(fusion, fusion_views, diag.map_version, size_t(remap[add_index[k]]), 1, false);
                            incremental = p.volume.integrate(fusion, size_t(remap[add_index[k]]), 1, float(span), stop, fuse_progress);
                            if (incremental && !stop.stop_requested())
                                p.volume.map_version = diag.map_version;
                            if (p.fusion_capture)
                                p.fusion_capture->finish(incremental && !stop.stop_requested(), p.volume.evidenceGeneration(), &p.volume);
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
                            if (!normals_locked && state.gravity_alignment.source != GravitySource::Imu &&
                                result.normals.is_valid() && result.normals.ndim() == 2 &&
                                result.normals.shape()[0] >= 1500 && result.normals.shape()[1] == 3) {
                                const auto normals_cpu = result.normals.cpu().contiguous();
                                const auto visual = estimateVisualGravityFromPoses(
                                    state.trajectorySamples(), normals_cpu.ptr<float>(), normals_cpu.shape()[0]);
                                if (visual.available && visual.source == GravitySource::VisualNormals)
                                    state.gravity_alignment = visual;
                            }
                            auto dependencies = p.surface_dependencies;
                            for (auto& dependency : p.make_dependencies(fusion_views, fusion)) {
                                const auto it = std::find_if(dependencies.begin(), dependencies.end(),
                                                             [&](const auto& existing) { return existing.id == dependency.id; });
                                if (it == dependencies.end())
                                    dependencies.push_back(std::move(dependency));
                            }
                            p.store_surface(state, diag, result, diag.map_version, false, true, std::move(dependencies), publish,
                                            std::format("{} depth points from {} checked views", result.points.shape()[0], accepted.size()));
                            if (p.fusion_capture)
                                p.fusion_capture->installed(diag.map_version);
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
                    consolidation_parameters.remove_outliers = p.surface_consolidation == SurfaceConsolidationMode::On;
                    if (consolidation_parameters.remove_outliers && !p.diagnostic_surface_carving) {
                        consolidation_parameters.carve_visibility = false;
                        consolidation_parameters.tube_height_fraction = 0;
                    }
                    if (state.gravity_alignment.source != GravitySource::Imu &&
                        result.normals.is_valid() && result.normals.ndim() == 2 &&
                        result.normals.shape()[0] >= 500 && result.normals.shape()[1] == 3) {
                        const auto normals_cpu = result.normals.cpu().contiguous();
                        const auto visual = estimateVisualGravityFromPoses(
                            state.trajectorySamples(), normals_cpu.ptr<float>(), normals_cpu.shape()[0]);
                        if (visual.available && visual.source == GravitySource::VisualNormals)
                            state.gravity_alignment = visual;
                    }
                    if (state.gravity_alignment.available && gravityDirectionValid(state.gravity_alignment.down_map)) {
                        const glm::dvec3 up = -state.gravity_alignment.down_map;
                        consolidation_parameters.up_hint = glm::vec3(float(up.x), float(up.y), float(up.z));
                    }
                    consolidateDepthSurface(result, camera_centers, float(span), stop, consolidation_parameters, fusion);
                    diag.fusion_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - consolidation_began).count();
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
                        p.store_surface(state, diag, result, p.surface_map_version, false, false, p.surface_dependencies, publish,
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
                if (p.fusion_capture)
                    p.fusion_capture->finish(false);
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

        if (finishing_drain && !stop.stop_requested())
            write_final_refinement_capture(request.diagnostics_directory, accepted, diag.map_version);
        if (stop.stop_requested())
            p.retain_surface(state, diag, diag.surface_stale_for_map_version, publish, "Depth stopped");
        diag.idle = !remaining_infer && !stop.stop_requested();
        diag.step_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - step_began).count();
        p.total_seconds += diag.step_seconds;
        state.depth_seconds = p.total_seconds;
        state.depth_accepted = p.accepted_views().size();
        if (diag.graph_decision == DepthDecision::Rejected && p.have_surface && state.depth_message.find("retained") == std::string::npos)
            state.depth_message = std::format("{} · graph {}", state.depth_message, diag.graph_reason);
        if (request.diagnostics_directory.empty()) {
            if (finishing_drain)
                p.release_refinement_captures();
            else
                p.release_diagnostic_refinement_witnesses();
        }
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
        p.write_diagnostics(request.diagnostics_directory, diag, finishing_drain);
        flush_ping();
        p.last = diag;
        return diag;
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
        for (const auto& c : depthCameraSamples(state)) {
            if (!c.image_path.empty()) {
                req.diagnostics_directory = c.image_path.parent_path();
                break;
            }
        }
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
