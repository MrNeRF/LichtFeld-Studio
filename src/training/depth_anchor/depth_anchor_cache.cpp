/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "depth_anchor_cache.hpp"
#include "core/native_fs.hpp"

#include "core/camera.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/mask_normalization.hpp"
#include "core/cuda/undistort/undistort.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_lens.hpp"
#include "core/tensor.hpp"
#include "core/tensor_spatial_ops.hpp"
#include "io/atomic_output.hpp"
#include "io/cache_image_loader.hpp"
#include "training/mask_policy.hpp"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace lfs::training {
    namespace {

        constexpr int kSchemaVersion = 6;

        [[nodiscard]] std::array<double, 4> rot3x3_to_unit_quat(const float* m4x4) noexcept {
            const double m00 = m4x4[0], m01 = m4x4[1], m02 = m4x4[2];
            const double m10 = m4x4[4], m11 = m4x4[5], m12 = m4x4[6];
            const double m20 = m4x4[8], m21 = m4x4[9], m22 = m4x4[10];
            const double tr = m00 + m11 + m22;
            double w, x, y, z;
            if (tr > 0.0) {
                const double s = std::sqrt(tr + 1.0) * 2.0;
                w = 0.25 * s;
                x = (m21 - m12) / s;
                y = (m02 - m20) / s;
                z = (m10 - m01) / s;
            } else if (m00 > m11 && m00 > m22) {
                const double s = std::sqrt(std::max(1.0 + m00 - m11 - m22, 1e-18)) * 2.0;
                w = (m21 - m12) / s;
                x = 0.25 * s;
                y = (m01 + m10) / s;
                z = (m02 + m20) / s;
            } else if (m11 > m22) {
                const double s = std::sqrt(std::max(1.0 + m11 - m00 - m22, 1e-18)) * 2.0;
                w = (m02 - m20) / s;
                x = (m01 + m10) / s;
                y = 0.25 * s;
                z = (m12 + m21) / s;
            } else {
                const double s = std::sqrt(std::max(1.0 + m22 - m00 - m11, 1e-18)) * 2.0;
                w = (m10 - m01) / s;
                x = (m02 + m20) / s;
                y = (m12 + m21) / s;
                z = 0.25 * s;
            }
            const double n = std::sqrt(w * w + x * x + y * y + z * z);
            if (!(n > 1e-12))
                return {1.0, 0.0, 0.0, 0.0};
            return {w / n, x / n, y / n, z / n};
        }

        [[nodiscard]] std::array<double, 9> unit_quat_to_rot3x3(const std::array<double, 4>& q) noexcept {
            const double w = q[0], x = q[1], y = q[2], z = q[3];
            return {
                1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
                2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
                2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)};
        }

        [[nodiscard]] float rolling_shutter_alpha(
            const lfs::core::ShutterType type,
            const float u,
            const float v,
            const int cam_w,
            const int cam_h) noexcept {
            switch (type) {
            case lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM:
                return std::clamp(v / static_cast<float>(std::max(1, cam_h)), 0.0f, 1.0f);
            case lfs::core::ShutterType::ROLLING_BOTTOM_TO_TOP:
                return std::clamp(1.0f - v / static_cast<float>(std::max(1, cam_h)), 0.0f, 1.0f);
            case lfs::core::ShutterType::ROLLING_LEFT_TO_RIGHT:
                return std::clamp(u / static_cast<float>(std::max(1, cam_w)), 0.0f, 1.0f);
            case lfs::core::ShutterType::ROLLING_RIGHT_TO_LEFT:
                return std::clamp(1.0f - u / static_cast<float>(std::max(1, cam_w)), 0.0f, 1.0f);
            case lfs::core::ShutterType::GLOBAL:
            default:
                return 0.5f;
            }
        }

        [[nodiscard]] bool mask_policy_filters_depth(const DepthAnchorMaskPolicy& policy) noexcept {
            return policy.mode == lfs::core::param::MaskMode::Ignore ||
                   policy.mode == lfs::core::param::MaskMode::Segment ||
                   policy.mode == lfs::core::param::MaskMode::SegmentAndIgnore;
        }

        [[nodiscard]] float mask_policy_sanitized_threshold(const DepthAnchorMaskPolicy& policy) noexcept {
            return (std::isfinite(policy.mask_threshold) && policy.mask_threshold > 0.0f)
                       ? policy.mask_threshold
                       : 0.0f;
        }

        [[nodiscard]] float mask_policy_keep_threshold(const DepthAnchorMaskPolicy& policy) noexcept {
            if (policy.mode == lfs::core::param::MaskMode::SegmentAndIgnore)
                return lfs::core::kMaskSegmentKeepThreshold;
            const float thresh = mask_policy_sanitized_threshold(policy);
            if (policy.mode == lfs::core::param::MaskMode::Ignore)
                return ignored_below(policy.mode, thresh);
            return thresh > 0.0f ? thresh : 0.5f;
        }

        [[nodiscard]] std::pair<int, int> effective_depth_dimensions(
            const lfs::core::Camera& cam,
            const int resize_factor,
            const int max_width) {
            if (cam.is_undistort_prepared()) {
                const auto grid = lfs::core::compute_undistort_grid(
                    cam.undistort_params(), resize_factor, max_width);
                return {grid.width, grid.height};
            }
            int w = cam.camera_width();
            int h = cam.camera_height();
            if (resize_factor > 0) {
                w /= resize_factor;
                h /= resize_factor;
            }
            if (max_width > 0 && (w > max_width || h > max_width)) {
                if (w > h) {
                    h = (h * max_width) / std::max(w, 1);
                    w = max_width;
                } else {
                    w = (w * max_width) / std::max(h, 1);
                    h = max_width;
                }
            }
            return {w, h};
        }

        void hash_bytes(std::uint64_t& hash, const void* data, const std::size_t size) {
            const auto* bytes = static_cast<const unsigned char*>(data);
            for (std::size_t i = 0; i < size; ++i) {
                hash ^= bytes[i];
                hash *= 0x100000001b3ull;
            }
        }

        template <typename T>
        void hash_scalar(std::uint64_t& hash, const T& value) {
            hash_bytes(hash, &value, sizeof(T));
        }

        nlohmann::json candidate_to_json(const kernels::DepthAnchorCandidate& c) {
            return {{"valid", c.valid}, {"scale", c.scale}, {"shift", c.shift}, {"corr", c.corr}, {"samples", c.samples}};
        }

        kernels::DepthAnchorCandidate candidate_from_json(const nlohmann::json& j) {
            kernels::DepthAnchorCandidate c;
            c.valid = j.value("valid", false);
            c.scale = j.value("scale", 0.0f);
            c.shift = j.value("shift", 0.0f);
            c.corr = j.value("corr", 0.0f);
            c.samples = j.value("samples", 0);
            return c;
        }

        nlohmann::json anchor_to_json(const kernels::DepthAnchor& a) {
            nlohmann::json j;
            j["valid"] = a.valid;
            j["model"] = a.model;
            j["scale"] = a.scale;
            j["shift"] = a.shift;
            j["floor"] = a.floor;
            j["corr"] = a.corr;
            j["samples"] = a.samples;
            j["disparity"] = candidate_to_json(a.disparity);
            j["depth"] = candidate_to_json(a.depth);
            return j;
        }

        kernels::DepthAnchor anchor_from_json(const nlohmann::json& j) {
            kernels::DepthAnchor a;
            a.valid = j.value("valid", false);
            a.model = j.value("model", 0);
            a.scale = j.value("scale", 0.0f);
            a.shift = j.value("shift", 0.0f);
            a.floor = j.value("floor", 0.0f);
            a.corr = j.value("corr", 0.0f);
            a.samples = j.value("samples", 0);
            if (j.contains("disparity")) {
                a.disparity = candidate_from_json(j["disparity"]);
            }
            if (j.contains("depth")) {
                a.depth = candidate_from_json(j["depth"]);
            }
            return a;
        }

    } // namespace

    kernels::DepthCameraProjection photograph_projection(const lfs::core::Camera& cam) {
        kernels::DepthCameraProjection p;
        p.model = static_cast<int>(cam.camera_model_type());
        auto copy = [](const lfs::core::Tensor& tensor, float* out, size_t count) {
            if (!tensor.is_valid() || !tensor.numel())
                return;
            const auto host = tensor.cpu().contiguous();
            std::copy_n(host.ptr<float>(), std::min(count, host.numel()), out);
        };
        copy(cam.radial_distortion(), p.radial, 6);
        if (cam.camera_model_type() == lfs::core::CameraModelType::THIN_PRISM_FISHEYE)
            copy(cam.tangential_distortion(), p.thin_prism, 4);
        else
            copy(cam.tangential_distortion(), p.tangential, 2);
        return p;
    }

    core::NativeLens kernels::resolve_depth_lens(const core::Camera& camera) {
        const auto lens = core::resolve_native_lens(camera);
        if (!lens)
            throw std::invalid_argument(std::string(lens.error()));
        return *lens;
    }

    kernels::DepthCameraProjection depth_camera_projection(const lfs::core::Camera& cam, const bool native) {
        if (cam.is_undistort_prepared())
            return {.pinhole_ray_distance = lfs::core::keeps_ray_distance(cam.undistort_params())};
        auto projection = photograph_projection(cam);
        // Standalone preprocessing also handles photographs outside the FastGS lens set.
        if (native)
            projection.native = core::resolve_native_lens(cam).value_or(core::NativeLens{});
        return projection;
    }

    std::optional<kernels::DepthRayGrid> depth_prior_ray_grid(
        const lfs::core::Camera& cam, const int tile_x, const int tile_y) {
        if (!cam.is_undistort_prepared() || !lfs::core::keeps_ray_distance(cam.undistort_params()))
            return std::nullopt;
        const auto [fx, fy, cx, cy] = cam.get_intrinsics();
        return kernels::DepthRayGrid{fx, fy, cx - tile_x, cy - tile_y};
    }

    std::string depthAnchorCameraKey(const lfs::core::Camera& camera) {
        if (const auto seconds = camera.capture_seconds())
            return std::format("{}:{}", *seconds, camera.image_name());
        return camera.image_name();
    }

    lfs::core::Tensor loadFreshCameraMaskForPrior(
        const lfs::core::Camera& cam,
        const int resize_factor,
        const int max_width,
        const bool invert_mask,
        const float mask_threshold,
        const bool binarize_mask,
        const bool apply_undistortion,
        const lfs::core::MaskSampling sampling,
        const bool use_alpha_as_mask) {
        const auto declared_mask_paths = cam.all_mask_paths();
        const bool has_explicit_mask = cam.has_mask() || !declared_mask_paths.empty();
        const bool uses_alpha_mask = !has_explicit_mask && use_alpha_as_mask && cam.has_alpha();
        if (!has_explicit_mask && !uses_alpha_mask)
            return {};

        const bool undistort = apply_undistortion && cam.is_undistort_prepared();
        const bool three_class = sampling == lfs::core::MaskSampling::ThreeClass;
        const float final_thresh = (mask_threshold > 0.0f && mask_threshold <= 1.0f) ? mask_threshold : 0.5f;

        if (has_explicit_mask) {
            const bool has_mem_mask = cam.has_in_memory_mask();
            const auto disk_mask_paths = has_mem_mask ? cam.extra_mask_paths() : declared_mask_paths;
            for (const auto& mp : disk_mask_paths) {
                std::error_code ec;
                if (mp.empty() || !std::filesystem::is_regular_file(mp, ec) || ec)
                    return {};
            }
            if (!has_mem_mask && disk_mask_paths.empty())
                return {};

            try {
                const auto decode_disk_mask = [&](const std::filesystem::path& mp) -> lfs::core::Tensor {
                    lfs::io::LoadParams lp{};
                    lp.resize_factor = 1;
                    lp.max_width = 0;
                    auto m = lfs::io::load_mask_image_cpu_decoded(mp, lp);
                    if (m.is_valid() && m.ndim() == 3 && m.shape()[0] == 1)
                        m = m.squeeze(0);
                    return m.contiguous();
                };
                const auto combine_mask = [&](lfs::core::Tensor base, lfs::core::Tensor rhs) -> lfs::core::Tensor {
                    if (rhs.ndim() == 2 && base.ndim() == 2 &&
                        (rhs.shape()[0] != base.shape()[0] || rhs.shape()[1] != base.shape()[1])) {
                        rhs = lfs::core::lanczos_resize_grayscale(
                            rhs, static_cast<int>(base.shape()[0]), static_cast<int>(base.shape()[1]),
                            2, nullptr, false, sampling);
                    }
                    return invert_mask ? base.maximum(rhs) : base.minimum(rhs);
                };

                lfs::core::Tensor mask;
                size_t next_disk = 0;
                if (has_mem_mask) {
                    mask = cam.raw_mask_tensor();
                    if (!mask.is_valid())
                        return {};
                    if (mask.device() != lfs::core::Device::CUDA)
                        mask = mask.to(lfs::core::Device::CUDA);
                    if (mask.dtype() == lfs::core::DataType::UInt8) {
                        mask = lfs::core::cuda::normalize_mask_bytes(mask);
                    } else if (mask.dtype() != lfs::core::DataType::Float32) {
                        mask = mask.to(lfs::core::DataType::Float32);
                    }
                    if (mask.ndim() == 3 && mask.shape()[0] == 1) {
                        mask = mask.squeeze(0);
                    } else if (mask.ndim() == 3 && mask.shape()[2] == 1) {
                        mask = mask.squeeze(2);
                    }
                    if (mask.ndim() != 2)
                        return {};
                    mask = mask.contiguous();
                } else {
                    mask = decode_disk_mask(disk_mask_paths.front());
                    next_disk = 1;
                }
                if (!mask.is_valid() || mask.ndim() != 2)
                    return {};

                for (size_t di = next_disk; di < disk_mask_paths.size(); ++di) {
                    auto extra = decode_disk_mask(disk_mask_paths[di]);
                    if (!extra.is_valid() || extra.ndim() != 2)
                        return {};
                    mask = combine_mask(std::move(mask), std::move(extra));
                }

                if (three_class && invert_mask)
                    mask = mask * (-1.0f) + 1.0f;

                if (has_mem_mask) {
                    // Match Camera::mask_prior (camera.cpp:1501-1535) + finish_mask (camera.cpp:1295-1315):
                    // preserve already-resized injected masks and invert Continuous before undistortion.
                    bool semantic_resampled = false;
                    if (!undistort && (resize_factor > 1 || max_width > 0)) {
                        int source_w = cam.image_width();
                        int source_h = cam.image_height();
                        if (source_w <= 0 || source_h <= 0) {
                            source_w = cam.camera_width();
                            source_h = cam.camera_height();
                            if (!cam.image_path().empty()) {
                                std::error_code ec;
                                if (lfs::core::native_fs::exists(cam.image_path(), ec) && !ec) {
                                    try {
                                        const auto [w, h, ch] = lfs::core::get_image_info(cam.image_path());
                                        if (w > 0 && h > 0) {
                                            source_w = w;
                                            source_h = h;
                                        }
                                    } catch (const std::exception&) {
                                    }
                                }
                            }
                        }
                        if (source_w > 0 && source_h > 0 &&
                            mask.shape()[0] == static_cast<size_t>(source_h) &&
                            mask.shape()[1] == static_cast<size_t>(source_w)) {
                            const auto [target_w, target_h] =
                                lfs::core::resized_image_dimensions(source_w, source_h, resize_factor, max_width);
                            if (target_w != source_w || target_h != source_h) {
                                mask = lfs::core::lanczos_resize_grayscale(
                                    mask, target_h, target_w, 2, nullptr, false, sampling);
                                semantic_resampled = three_class;
                            }
                        }
                    }
                    if (!undistort && three_class && !semantic_resampled) {
                        mask = lfs::core::lanczos_resize_grayscale(
                            mask, static_cast<int>(mask.shape()[0]), static_cast<int>(mask.shape()[1]),
                            2, nullptr, false, sampling);
                    }
                    if (invert_mask && !three_class)
                        mask = mask * (-1.0f) + 1.0f;
                    if (undistort) {
                        const auto scaled = lfs::core::prepare_undistort_params(
                            cam.undistort_params(),
                            static_cast<int>(mask.shape()[1]), static_cast<int>(mask.shape()[0]),
                            resize_factor, max_width);
                        mask = lfs::core::undistort_mask_area(mask, scaled, nullptr, sampling);
                    }
                } else {
                    // Match Camera::read_mask_image / mask_prior disk path (camera.cpp:1278-1315, 1562-1580):
                    // undistort/resize -> byte-grid quantization -> Continuous inversion -> binarize.
                    if (undistort) {
                        const auto scaled = lfs::core::prepare_undistort_params(
                            cam.undistort_params(),
                            static_cast<int>(mask.shape()[1]), static_cast<int>(mask.shape()[0]),
                            resize_factor, max_width);
                        mask = lfs::core::undistort_mask_area(mask, scaled, nullptr, sampling);
                    } else {
                        const int src_h = static_cast<int>(mask.shape()[0]);
                        const int src_w = static_cast<int>(mask.shape()[1]);
                        const auto [target_w, target_h] =
                            lfs::core::resized_image_dimensions(src_w, src_h, resize_factor, max_width);
                        if (target_w != src_w || target_h != src_h || three_class) {
                            mask = lfs::core::lanczos_resize_grayscale(
                                mask, target_h, target_w, 2, nullptr, false, sampling);
                        }
                    }
                    lfs::core::cuda::quantize_mask_to_byte_grid(mask, false);
                    if (invert_mask && !three_class)
                        mask = mask * (-1.0f) + 1.0f;
                }
                if (binarize_mask)
                    mask = mask.ge(final_thresh).to(lfs::core::DataType::Float32);
                return mask.contiguous();
            } catch (const std::exception&) {
                return {};
            }
        }

        // Alpha-as-mask fallback: decode RGBA directly from disk (bypassing CacheLoader).
        std::error_code iec;
        if (cam.image_path().empty() || !std::filesystem::is_regular_file(cam.image_path(), iec) || iec)
            return {};
        try {
            const auto rgba = lfs::io::load_rgba_image_cpu_decoded(
                cam.image_path(),
                undistort ? 1 : resize_factor,
                undistort ? 0 : max_width,
                nullptr, false, true, nullptr, sampling, three_class && invert_mask);
            if (!rgba.is_valid() || rgba.ndim() != 3 || rgba.shape()[0] < 4)
                return {};
            auto mask = rgba.slice(0, 3, 4).squeeze(0).contiguous();
            if (undistort) {
                const auto scaled = lfs::core::prepare_undistort_params(
                    cam.undistort_params(),
                    static_cast<int>(mask.shape()[1]), static_cast<int>(mask.shape()[0]),
                    resize_factor, max_width);
                mask = lfs::core::undistort_mask_area(mask, scaled, nullptr, sampling);
            }
            if (invert_mask && !three_class)
                mask = mask * (-1.0f) + 1.0f;
            if (binarize_mask && !three_class && mask_threshold > 0.0f)
                mask = mask.ge(mask_threshold).to(lfs::core::DataType::Float32);
            return mask.contiguous();
        } catch (const std::exception&) {
            return {};
        }
    }

    RawDepthAnchorMap computeRawDepthAnchors(
        const lfs::core::Tensor& means_in,
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
        const int resize_factor,
        const int max_width,
        const DepthAnchorProgress& progress,
        const bool native,
        const DepthAnchorMaskPolicy& mask_policy) {

        RawDepthAnchorMap anchors;
        if (!means_in.is_valid() || means_in.ndim() != 2 || means_in.shape()[0] == 0) {
            return anchors;
        }
        const auto means = means_in.as_device(lfs::core::Device::CUDA);
        const auto num_points = static_cast<std::size_t>(means.shape()[0]);

        // Robust world-space bounds of the anchor cloud: sparse reconstructions
        // carry extreme outliers that poison the per-camera fits.
        float aabb_lo[3] = {-std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()};
        float aabb_hi[3] = {std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::infinity()};
        {
            const auto bounds = lfs::core::compute_sampled_xyz_bounds(means, 100000, 0.02f, 0.98f);
            if (bounds.valid && bounds.valid_count >= 100) {
                for (int k = 0; k < 3; ++k) {
                    const float lo = bounds.q_low[k];
                    const float hi = bounds.q_high[k];
                    const float margin = 0.5f * std::max(hi - lo, 1e-3f);
                    aabb_lo[k] = lo - margin;
                    aabb_hi[k] = hi + margin;
                }
            }
        }

        // The per-camera GPU projection (collect) runs serially on this thread to
        // keep all CUDA on one thread; the expensive robust affine fits are pure
        // host work, so they drain on a worker pool in parallel and overlap the
        // next camera's depth decode.
        struct AnchorJob {
            std::string image_name;
            std::vector<float2> samples;
        };

        std::mutex queue_mutex;
        std::condition_variable queue_cv;
        std::deque<AnchorJob> job_queue;
        bool producing = true;

        std::mutex results_mutex;
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const std::size_t worker_count = std::clamp<std::size_t>(
            hw > 1 ? hw - 1 : 1, 1, std::max<std::size_t>(cameras.size(), 1));
        const std::size_t queue_capacity = std::max<std::size_t>(worker_count * 2, 2);

        const auto worker = [&]() {
            while (true) {
                AnchorJob job;
                {
                    std::unique_lock<std::mutex> lock(queue_mutex);
                    queue_cv.wait(lock, [&] { return !job_queue.empty() || !producing; });
                    if (job_queue.empty()) {
                        return;
                    }
                    job = std::move(job_queue.front());
                    job_queue.pop_front();
                }
                queue_cv.notify_all();

                const auto anchor = lfs::training::kernels::fit_depth_anchor_from_samples(job.samples);
                if (anchor.disparity.valid || anchor.depth.valid) {
                    std::lock_guard<std::mutex> lock(results_mutex);
                    anchors[job.image_name] = anchor;
                }
            }
        };

        std::vector<std::thread> workers;
        // Producer failures (including depth decoding and partial pool startup)
        // must wake and join the workers before the exception reaches the caller.
        struct WorkerJoiner {
            std::vector<std::thread>& workers;
            std::mutex& mutex;
            std::condition_variable& cv;
            bool& producing;

            void join() {
                if (!producing) {
                    return;
                }
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    producing = false;
                }
                cv.notify_all();
                for (auto& thread : workers) {
                    thread.join();
                }
            }

            ~WorkerJoiner() { join(); }
        } joiner{workers, queue_mutex, queue_cv, producing};
        workers.reserve(worker_count);
        for (std::size_t i = 0; i < worker_count; ++i) {
            workers.emplace_back(worker);
        }

        std::size_t total_depth_cameras = 0;
        for (const auto& cam : cameras) {
            if (cam && cam->has_depth()) {
                ++total_depth_cameras;
            }
        }
        std::size_t processed_depth_cameras = 0;

        for (const auto& cam : cameras) {
            if (!cam || !cam->has_depth()) {
                continue;
            }
            if (progress) {
                progress(++processed_depth_cameras, total_depth_cameras);
            }
            auto prior = cam->load_and_get_depth(resize_factor, max_width);
            if (!prior.is_valid() || prior.numel() == 0) {
                continue;
            }
            if (prior.ndim() == 3 && prior.shape()[0] == 1) {
                prior = prior.squeeze(0);
            }
            if (!prior.is_contiguous()) {
                prior = prior.contiguous();
            }
            if (prior.ndim() != 2) {
                cam->release_depth_cache();
                continue;
            }

            const int prior_w = static_cast<int>(prior.shape()[1]);
            const int prior_h = static_cast<int>(prior.shape()[0]);
            const float sx = static_cast<float>(prior_w) / static_cast<float>(cam->camera_width());
            const float sy = static_cast<float>(prior_h) / static_cast<float>(cam->camera_height());

            // Exclude masked aperture / operator pixels before collecting anchor samples,
            // following training's exact mask_policy.hpp semantics.
            // Never fail open when mask filtering is active: check all declared mask paths directly
            // (not just has_mask(), which silently drops vanished primary masks) and skip any camera
            // whose required mask is missing/unreadable.
            lfs::core::Tensor sampled_prior = prior;
            const auto declared_mask_paths = cam->all_mask_paths();
            const bool has_explicit_mask = cam->has_mask() || !declared_mask_paths.empty();
            const bool uses_alpha_mask =
                !has_explicit_mask && mask_policy.use_alpha_as_mask && cam->has_alpha();
            const bool expects_mask =
                mask_policy_filters_depth(mask_policy) && (has_explicit_mask || uses_alpha_mask);
            if (expects_mask) {
                const float read_threshold = mask_policy_sanitized_threshold(mask_policy);
                const bool invert_mask = training_inverts_masks(mask_policy.mode, mask_policy.invert_masks);
                const bool binarize_mask = binarizes_mask(mask_policy.mode, read_threshold);
                const auto sampling = mask_sampling_for(mask_policy.mode);
                const float keep_threshold = mask_policy_keep_threshold(mask_policy);
                lfs::core::Tensor mask = loadFreshCameraMaskForPrior(
                    *cam, resize_factor, max_width, invert_mask, read_threshold, binarize_mask,
                    /*apply_undistortion=*/cam->is_undistort_prepared(), sampling,
                    mask_policy.use_alpha_as_mask);
                if (mask.is_valid() && mask.ndim() == 2 &&
                    (static_cast<int>(mask.shape()[0]) != prior_h ||
                     static_cast<int>(mask.shape()[1]) != prior_w)) {
                    auto resized_mask = loadFreshCameraMaskForPrior(
                        *cam, /*resize_factor=*/-1, /*max_width=*/std::max(prior_w, prior_h),
                        invert_mask, read_threshold, binarize_mask,
                        /*apply_undistortion=*/cam->is_undistort_prepared(), sampling,
                        mask_policy.use_alpha_as_mask);
                    if (resized_mask.is_valid() && resized_mask.ndim() == 2)
                        mask = std::move(resized_mask);
                }
                if (!mask.is_valid() || mask.numel() == 0 || mask.ndim() != 2) {
                    cam->release_depth_cache();
                    continue;
                }
                const int mh = static_cast<int>(mask.shape()[0]);
                const int mw = static_cast<int>(mask.shape()[1]);
                if (mh != prior_h || mw != prior_w) {
                    // Explicitly resample mask to exact prior grid via nearest-neighbor (never fail open).
                    auto m_cpu = mask.cpu().to(lfs::core::DataType::Float32).contiguous();
                    const float* src_p = m_cpu.ptr<float>();
                    std::vector<float> dst(static_cast<std::size_t>(prior_h) * prior_w, 0.0f);
                    for (int y = 0; y < prior_h; ++y) {
                        const int sy = std::min(mh - 1, static_cast<int>((static_cast<int64_t>(y) * mh) / prior_h));
                        for (int x = 0; x < prior_w; ++x) {
                            const int sx = std::min(mw - 1, static_cast<int>((static_cast<int64_t>(x) * mw) / prior_w));
                            dst[static_cast<std::size_t>(y) * prior_w + x] =
                                src_p[static_cast<std::size_t>(sy) * mw + sx];
                        }
                    }
                    mask = lfs::core::Tensor::from_vector(
                        dst,
                        lfs::core::TensorShape({static_cast<std::size_t>(prior_h), static_cast<std::size_t>(prior_w)}),
                        prior.device());
                }
                if (mask.device() != prior.device())
                    mask = mask.to(prior.device());
                if (!mask.is_contiguous())
                    mask = mask.contiguous();
                mask.sync_to_stream(prior.stream());
                sampled_prior = prior.masked_fill(mask < keep_threshold, 0.0f);
                if (!sampled_prior.is_contiguous())
                    sampled_prior = sampled_prior.contiguous();
            }

            // Prefer the camera's own guaranteed-visible SfM observations first. A 2-DoF affine
            // depth anchor fit requires far fewer verified tracks (kDepthAnchorMinObservedSamples)
            // than an unverified full-cloud projection, and supplementing sparse observations with
            // thousands of weakly occluded projected cloud points swamps the real tracks.
            const auto& observations = cam->sfm_observations();
            const cudaStream_t stream = sampled_prior.stream();
            const auto proj = depth_camera_projection(*cam, native);
            const auto collect_from = [&](const lfs::core::Tensor& pts, const size_t count,
                                          const kernels::DepthAnchorCollectOptions opts) {
                pts.sync_to_stream(stream);
                return lfs::training::kernels::collect_depth_anchor_samples(
                    pts.ptr<float>(),
                    count,
                    cam->world_view_transform_ptr(),
                    cam->focal_x() * sx,
                    cam->focal_y() * sy,
                    cam->center_x() * sx,
                    cam->center_y() * sy,
                    sampled_prior.ptr<float>(),
                    prior_w,
                    prior_h,
                    0.01f,
                    aabb_lo,
                    aabb_hi,
                    stream,
                    proj,
                    opts);
            };

            std::vector<float2> obs_samples;
            if (!observations.empty()) {
                bool any_measured_uv = false;
                if (!cam->is_undistort_prepared()) {
                    for (const auto& obs : observations) {
                        if (std::isfinite(obs.u) && std::isfinite(obs.v) && (obs.u > 0.0f || obs.v > 0.0f)) {
                            any_measured_uv = true;
                            break;
                        }
                    }
                }
                if (any_measured_uv) {
                    const auto w2c_mid_t = cam->world_view_transform().cpu().to(lfs::core::DataType::Float32).contiguous();
                    const bool use_rs =
                        cam->has_rolling_shutter() &&
                        cam->sfm_observation_convention() !=
                            lfs::core::Camera::SfmObservationConvention::FrameCenterCompensated &&
                        cam->world_view_transform_start().is_valid() &&
                        cam->world_view_transform_end().is_valid();
                    lfs::core::Tensor w2c_s_t, w2c_e_t;
                    std::array<double, 4> q_start{1.0, 0.0, 0.0, 0.0};
                    std::array<double, 4> q_end{1.0, 0.0, 0.0, 0.0};
                    const float* ws_ptr = nullptr;
                    const float* we_ptr = nullptr;
                    if (use_rs) {
                        w2c_s_t = cam->world_view_transform_start().cpu().to(lfs::core::DataType::Float32).contiguous();
                        w2c_e_t = cam->world_view_transform_end().cpu().to(lfs::core::DataType::Float32).contiguous();
                        if (w2c_s_t.numel() >= 16 && w2c_e_t.numel() >= 16) {
                            ws_ptr = w2c_s_t.ptr<float>();
                            we_ptr = w2c_e_t.ptr<float>();
                            q_start = rot3x3_to_unit_quat(ws_ptr);
                            q_end = rot3x3_to_unit_quat(we_ptr);
                            const double dot = q_start[0] * q_end[0] + q_start[1] * q_end[1] +
                                               q_start[2] * q_end[2] + q_start[3] * q_end[3];
                            if (dot < 0.0) {
                                for (double& c : q_end)
                                    c = -c;
                            }
                        }
                    }
                    const float* wm_ptr = w2c_mid_t.numel() >= 16 ? w2c_mid_t.ptr<float>() : nullptr;
                    const bool pinhole_z =
                        proj.model == static_cast<int>(lfs::core::CameraModelType::PINHOLE) && !proj.pinhole_ray_distance;
                    const int cam_w = cam->camera_width();
                    const int cam_h = cam->camera_height();

                    std::vector<int32_t> pix_indices;
                    std::vector<float> obs_depths;
                    pix_indices.reserve(observations.size());
                    obs_depths.reserve(observations.size());
                    if (wm_ptr != nullptr) {
                        for (const auto& obs : observations) {
                            if (!std::isfinite(obs.x) || !std::isfinite(obs.y) || !std::isfinite(obs.z) ||
                                !std::isfinite(obs.u) || !std::isfinite(obs.v))
                                continue;
                            if (obs.x < aabb_lo[0] || obs.x > aabb_hi[0] ||
                                obs.y < aabb_lo[1] || obs.y > aabb_hi[1] ||
                                obs.z < aabb_lo[2] || obs.z > aabb_hi[2])
                                continue;
                            const int u = static_cast<int>(std::floor(obs.u * sx));
                            const int v = static_cast<int>(std::floor(obs.v * sy));
                            if (u < 0 || u >= prior_w || v < 0 || v >= prior_h)
                                continue;
                            double xc, yc, zc;
                            if (ws_ptr != nullptr && we_ptr != nullptr) {
                                const double a = static_cast<double>(
                                    rolling_shutter_alpha(cam->shutter_type(), obs.u, obs.v, cam_w, cam_h));
                                std::array<double, 4> q{
                                    (1.0 - a) * q_start[0] + a * q_end[0],
                                    (1.0 - a) * q_start[1] + a * q_end[1],
                                    (1.0 - a) * q_start[2] + a * q_end[2],
                                    (1.0 - a) * q_start[3] + a * q_end[3]};
                                const double qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
                                if (qn > 1e-12) {
                                    for (double& c : q)
                                        c /= qn;
                                }
                                const auto R = unit_quat_to_rot3x3(q);
                                const double tx = (1.0 - a) * ws_ptr[3] + a * we_ptr[3];
                                const double ty = (1.0 - a) * ws_ptr[7] + a * we_ptr[7];
                                const double tz = (1.0 - a) * ws_ptr[11] + a * we_ptr[11];
                                xc = R[0] * obs.x + R[1] * obs.y + R[2] * obs.z + tx;
                                yc = R[3] * obs.x + R[4] * obs.y + R[5] * obs.z + ty;
                                zc = R[6] * obs.x + R[7] * obs.y + R[8] * obs.z + tz;
                            } else {
                                xc = static_cast<double>(wm_ptr[0]) * obs.x + static_cast<double>(wm_ptr[1]) * obs.y +
                                     static_cast<double>(wm_ptr[2]) * obs.z + static_cast<double>(wm_ptr[3]);
                                yc = static_cast<double>(wm_ptr[4]) * obs.x + static_cast<double>(wm_ptr[5]) * obs.y +
                                     static_cast<double>(wm_ptr[6]) * obs.z + static_cast<double>(wm_ptr[7]);
                                zc = static_cast<double>(wm_ptr[8]) * obs.x + static_cast<double>(wm_ptr[9]) * obs.y +
                                     static_cast<double>(wm_ptr[10]) * obs.z + static_cast<double>(wm_ptr[11]);
                            }
                            if (proj.pinhole_ray_distance && !(zc > 0.01))
                                continue;
                            const float depth = static_cast<float>(
                                pinhole_z ? zc : std::sqrt(xc * xc + yc * yc + zc * zc));
                            if (!(depth > 0.01f) || !std::isfinite(depth))
                                continue;
                            pix_indices.push_back(v * prior_w + u);
                            obs_depths.push_back(depth);
                        }
                    }
                    if (!pix_indices.empty()) {
                        auto idx_t = lfs::core::Tensor::from_vector(
                            pix_indices, {pix_indices.size()}, sampled_prior.device());
                        if (sampled_prior.device() == lfs::core::Device::CUDA)
                            idx_t.sync_to_stream(sampled_prior.stream());
                        auto flat_prior = sampled_prior.reshape({static_cast<int>(
                            static_cast<size_t>(prior_h) * static_cast<size_t>(prior_w))});
                        auto gathered = flat_prior.index_select(0, idx_t).cpu().contiguous();
                        const float* pvals = gathered.ptr<float>();
                        obs_samples.reserve(pix_indices.size());
                        for (size_t i = 0; i < pix_indices.size(); ++i) {
                            const float t = pvals[i];
                            if (t > 0.0f && std::isfinite(t))
                                obs_samples.push_back(make_float2(t, obs_depths[i]));
                        }
                    }
                } else {
                    std::vector<float> xyz;
                    xyz.reserve(observations.size() * 3);
                    for (const auto& observation : observations) {
                        xyz.insert(xyz.end(), {observation.x, observation.y, observation.z});
                    }
                    const auto observed_points = lfs::core::Tensor::from_vector(
                        xyz, lfs::core::TensorShape({observations.size(), std::size_t{3}}), lfs::core::Device::CUDA);
                    obs_samples = collect_from(
                        observed_points, observations.size(),
                        {.visibility = false, .min_samples = 1});
                }
            }

            if (obs_samples.size() >= static_cast<size_t>(kernels::kDepthAnchorMinObservedSamples)) {
                const auto obs_anchor = lfs::training::kernels::fit_depth_anchor_from_samples(
                    obs_samples, static_cast<size_t>(kernels::kDepthAnchorMinObservedSamples));
                if (obs_anchor.valid) {
                    cam->release_depth_cache();
                    std::lock_guard<std::mutex> lock(results_mutex);
                    anchors[depthAnchorCameraKey(*cam)] = obs_anchor;
                    continue;
                }
            }

            // Only fall back to visibility-filtered full-cloud projection when the camera lacks a
            // valid observation-only anchor (e.g. PLY-only captures without per-camera SfM tracks).
            auto samples = collect_from(
                means, num_points,
                {.visibility = true, .min_samples = 1});
            cam->release_depth_cache();

            if (samples.size() < static_cast<size_t>(kernels::kDepthAnchorMinSamples)) {
                continue;
            }
            {
                std::unique_lock<std::mutex> lock(queue_mutex);
                queue_cv.wait(lock, [&] { return job_queue.size() < queue_capacity; });
                job_queue.push_back({depthAnchorCameraKey(*cam), std::move(samples)});
            }
            queue_cv.notify_one();
        }

        joiner.join();

        return anchors;
    }

    std::uint64_t computeAnchorSeedFingerprint(const lfs::core::Tensor& means) {
        std::uint64_t hash = 0xcbf29ce484222325ull;
        // These domain values are part of depth_anchor_seed_v1, frozen at
        // the legacy sidecar values. Sidecar schema changes must not change them.
        constexpr std::int32_t seed_v1_domain = 3;
        constexpr std::uint64_t seed_v1_revision = 1;
        hash_scalar(hash, seed_v1_domain);
        hash_scalar(hash, seed_v1_revision);
        const std::uint64_t point_values = means.is_valid() ? means.numel() : 0;
        hash_scalar(hash, point_values);
        if (point_values) {
            const auto host = means.cpu().contiguous();
            hash_bytes(hash, host.ptr<float>(), point_values * sizeof(float));
        }

        return hash;
    }

    DepthAnchorFingerprint computeAnchorFingerprint(
        std::uint64_t hash,
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
        const int resize_factor,
        const int max_width,
        const DepthAnchorProgress& progress,
        const bool native,
        const DepthAnchorMaskPolicy& mask_policy) {
        DepthAnchorFingerprint fingerprint;
        fingerprint.version = kSchemaVersion;

        std::vector<const lfs::core::Camera*> depth_cameras;
        depth_cameras.reserve(cameras.size());
        for (const auto& cam : cameras) {
            if (cam && cam->has_depth()) {
                depth_cameras.push_back(cam.get());
            }
        }
        std::sort(depth_cameras.begin(), depth_cameras.end(),
                  [](const lfs::core::Camera* a, const lfs::core::Camera* b) {
                      if (a->capture_seconds() != b->capture_seconds())
                          return a->capture_seconds() < b->capture_seconds();
                      return a->image_name() < b->image_name();
                  });

        const bool policy_filters_masks = mask_policy_filters_depth(mask_policy);
        bool any_effective_mask = false;
        if (policy_filters_masks) {
            for (const auto* cam : depth_cameras) {
                const bool has_explicit_mask =
                    cam->has_in_memory_mask() || !cam->all_mask_paths().empty();
                const bool uses_alpha_mask =
                    !has_explicit_mask && mask_policy.use_alpha_as_mask && cam->has_alpha();
                if (has_explicit_mask || uses_alpha_mask) {
                    any_effective_mask = true;
                    break;
                }
            }
        }
        const bool filter_masks = policy_filters_masks && any_effective_mask;
        hash_scalar(hash, filter_masks);
        if (filter_masks) {
            hash_scalar(hash, static_cast<std::uint8_t>(mask_policy.mode));
            const float read_threshold = mask_policy_sanitized_threshold(mask_policy);
            hash_scalar(hash, training_inverts_masks(mask_policy.mode, mask_policy.invert_masks));
            hash_scalar(hash, binarizes_mask(mask_policy.mode, read_threshold));
            hash_scalar(hash, static_cast<std::uint8_t>(mask_sampling_for(mask_policy.mode)));
            hash_scalar(hash, read_threshold);
            hash_scalar(hash, mask_policy_keep_threshold(mask_policy));
            hash_scalar(hash, mask_policy.use_alpha_as_mask);
        }

        std::size_t checked = 0;
        for (const auto* cam : depth_cameras) {
            if (progress)
                progress(++checked, depth_cameras.size());
            const std::string name = depthAnchorCameraKey(*cam);
            hash_bytes(hash, name.data(), name.size());
            hash_scalar(hash, cam->focal_x());
            hash_scalar(hash, cam->focal_y());
            hash_scalar(hash, cam->center_x());
            hash_scalar(hash, cam->center_y());
            hash_scalar(hash, cam->camera_width());
            hash_scalar(hash, cam->camera_height());
            const auto [eff_w, eff_h] = effective_depth_dimensions(*cam, resize_factor, max_width);
            hash_scalar(hash, eff_w);
            hash_scalar(hash, eff_h);
            const auto projection = depth_camera_projection(*cam, native);
            hash_scalar(hash, projection.model);
            if (projection.native.kind != core::ProjectionKind::Pinhole) {
                hash_scalar(hash, projection.native.domain_limit);
                for (float v : projection.native.distortion)
                    hash_scalar(hash, v);
            }
            if (projection.pinhole_ray_distance) {
                hash_scalar(hash, projection.pinhole_ray_distance);
                const auto& params = cam->undistort_params();
                for (const float v : params.view_rotation)
                    hash_scalar(hash, v);
            }
            if (cam->is_undistort_prepared()) {
                const auto orig = photograph_projection(*cam);
                hash_scalar(hash, orig.model);
                for (const float v : orig.radial)
                    hash_scalar(hash, v);
                for (const float v : orig.tangential)
                    hash_scalar(hash, v);
                for (const float v : orig.thin_prism)
                    hash_scalar(hash, v);
                const auto& up = cam->undistort_params();
                hash_scalar(hash, up.dst_fx);
                hash_scalar(hash, up.dst_fy);
                hash_scalar(hash, up.dst_cx);
                hash_scalar(hash, up.dst_cy);
                hash_scalar(hash, up.dst_width);
                hash_scalar(hash, up.dst_height);
            }
            for (float v : projection.radial)
                hash_scalar(hash, v);
            for (float v : projection.tangential)
                hash_scalar(hash, v);
            for (float v : projection.thin_prism)
                hash_scalar(hash, v);

            const auto pose = cam->world_view_transform().cpu().contiguous();
            if (pose.is_valid() && pose.numel() >= 16) {
                const float* p = pose.ptr<float>();
                for (int i = 0; i < 16; ++i) {
                    hash_scalar(hash, p[i]);
                }
            }

            const auto& observations = cam->sfm_observations();
            hash_scalar(hash, static_cast<std::uint8_t>(cam->sfm_observation_convention()));
            const auto& rs = cam->rolling_shutter();
            hash_scalar(hash, static_cast<std::uint8_t>(rs.type));
            if (rs.type != lfs::core::ShutterType::GLOBAL) {
                hash_scalar(hash, rs.readout_seconds);
                for (const float v : rs.start_rel)
                    hash_scalar(hash, v);
                for (const float v : rs.end_rel)
                    hash_scalar(hash, v);
            }
            hash_scalar(hash, static_cast<std::uint64_t>(observations.size()));
            for (const auto& observation : observations) {
                hash_scalar(hash, observation.u);
                hash_scalar(hash, observation.v);
                hash_scalar(hash, observation.x);
                hash_scalar(hash, observation.y);
                hash_scalar(hash, observation.z);
            }

            auto hash_file_contents = [&](const std::filesystem::path& file_path) -> bool {
                const std::string utf8 = lfs::core::path_to_utf8(file_path);
                hash_bytes(hash, utf8.data(), utf8.size());
                std::error_code fec;
                const auto fsize = lfs::core::native_fs::file_size(file_path, fec);
                hash_scalar(hash, fec ? std::uint64_t{0} : static_cast<std::uint64_t>(fsize));
                fec.clear();
                const auto fmtime = lfs::core::native_fs::last_write_time(file_path, fec);
                const long long fticks = fec ? 0 : static_cast<long long>(fmtime.time_since_epoch().count());
                hash_scalar(hash, fticks);
                std::ifstream in(lfs::core::native_fs::native_path(file_path), std::ios::binary);
                std::array<char, 64 * 1024> buf;
                while (in.read(buf.data(), buf.size()) || in.gcount() > 0) {
                    hash_bytes(hash, buf.data(), static_cast<std::size_t>(in.gcount()));
                }
                return in.eof() && !in.bad();
            };

            if (filter_masks) {
                const bool has_mem_mask = cam->has_in_memory_mask();
                const auto mask_paths = has_mem_mask ? cam->extra_mask_paths() : cam->all_mask_paths();
                hash_scalar(hash, static_cast<std::uint64_t>(mask_paths.size()));
                for (const auto& mp : mask_paths) {
                    if (!hash_file_contents(mp)) {
                        LOG_WARN("Depth anchors: unable to read mask {}", lfs::core::path_to_utf8(mp));
                        return {};
                    }
                }
                hash_scalar(hash, has_mem_mask);
                if (has_mem_mask) {
                    const auto raw_orig = cam->raw_mask_tensor();
                    hash_scalar(hash, static_cast<std::uint8_t>(raw_orig.dtype()));
                    const auto raw_mask = raw_orig.to(lfs::core::DataType::Float32).cpu().contiguous();
                    hash_scalar(hash, static_cast<std::uint64_t>(raw_mask.ndim()));
                    for (std::size_t d = 0; d < raw_mask.ndim(); ++d)
                        hash_scalar(hash, static_cast<std::uint64_t>(raw_mask.shape()[d]));
                    if (raw_mask.numel() > 0)
                        hash_bytes(hash, raw_mask.ptr<float>(), raw_mask.numel() * sizeof(float));
                }
                const bool uses_alpha_mask =
                    mask_paths.empty() && !has_mem_mask && mask_policy.use_alpha_as_mask && cam->has_alpha();
                hash_scalar(hash, uses_alpha_mask);
                if (uses_alpha_mask) {
                    if (!hash_file_contents(cam->image_path())) {
                        LOG_WARN("Depth anchors: unable to read alpha image {}",
                                 lfs::core::path_to_utf8(cam->image_path()));
                        return {};
                    }
                }
            }

            std::error_code ec;
            const auto size = lfs::core::native_fs::file_size(cam->depth_path(), ec);
            hash_scalar(hash, ec ? std::uint64_t{0} : static_cast<std::uint64_t>(size));
            ec.clear();
            const auto mtime = lfs::core::native_fs::last_write_time(cam->depth_path(), ec);
            const long long ticks = ec ? 0 : static_cast<long long>(mtime.time_since_epoch().count());
            hash_scalar(hash, ticks);

            std::ifstream depth(lfs::core::native_fs::native_path(cam->depth_path()), std::ios::binary);
            std::array<char, 64 * 1024> buffer;
            while (depth.read(buffer.data(), buffer.size()) || depth.gcount() > 0) {
                hash_bytes(hash, buffer.data(), static_cast<std::size_t>(depth.gcount()));
            }
            if (!depth.eof() || depth.bad()) {
                LOG_WARN("Depth anchors: unable to read {}", lfs::core::path_to_utf8(cam->depth_path()));
                // An incomplete fingerprint must neither reuse nor publish a cache.
                return {};
            }
        }

        fingerprint.hash = hash;
        return fingerprint;
    }

    std::filesystem::path depthAnchorSidecarPath(
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras) {
        for (const auto& cam : cameras) {
            if (cam && cam->has_depth()) {
                return cam->depth_path().parent_path() /
                       (cam->capture_seconds() ? "temporal_depth_anchors.json" : "depth_anchors.json");
            }
        }
        return {};
    }

    bool writeDepthAnchorSidecar(
        const std::filesystem::path& path,
        const RawDepthAnchorMap& anchors,
        const DepthAnchorFingerprint& fingerprint) {
        if (path.empty() || fingerprint.version != kSchemaVersion) {
            return false;
        }

        nlohmann::json root;
        root["schema_version"] = fingerprint.version;
        root["fingerprint"] = std::format("{:016x}", fingerprint.hash);
        nlohmann::json entries = nlohmann::json::object();
        for (const auto& [name, anchor] : anchors) {
            entries[name] = anchor_to_json(anchor);
        }
        root["anchors"] = std::move(entries);
        const std::string text = root.dump(2);

        if (!lfs::io::ensure_output_parent_directory(path)) {
            return false;
        }
        lfs::io::ScopedAtomicOutputFile output(path);
        {
            std::ofstream file(lfs::core::native_fs::native_path(output.temp_path()), std::ios::binary | std::ios::trunc);
            if (!file) {
                return false;
            }
            file.write(text.data(), static_cast<std::streamsize>(text.size()));
            if (!file) {
                return false;
            }
        }
        return output.commit().has_value();
    }

    std::expected<RawDepthAnchorMap, std::string_view> readDepthAnchorSidecar(
        const std::filesystem::path& path,
        const DepthAnchorFingerprint& expected) {
        if (expected.version != kSchemaVersion)
            return std::unexpected("failed to fingerprint the depth inputs");
        std::error_code ec;
        const bool exists = !path.empty() && lfs::core::native_fs::exists(path, ec);
        if (ec)
            return std::unexpected("failed to inspect the sidecar");
        if (!exists)
            return std::unexpected("no sidecar found");
        std::ifstream file(lfs::core::native_fs::native_path(path), std::ios::binary);
        if (!file)
            return std::unexpected("failed to open the sidecar");
        try {
            const nlohmann::json root = nlohmann::json::parse(file);
            if (root.value("schema_version", -1) != expected.version) {
                return std::unexpected("sidecar schema version differs");
            }
            if (root.value("fingerprint", std::string{}) != std::format("{:016x}", expected.hash)) {
                return std::unexpected("sidecar fingerprint differs from the current anchor inputs");
            }
            const auto& entries = root.at("anchors");
            if (!entries.is_object())
                return std::unexpected("sidecar anchors are malformed");
            RawDepthAnchorMap anchors;
            for (const auto& [name, value] : entries.items()) {
                anchors[name] = anchor_from_json(value);
            }
            return anchors;
        } catch (const std::exception&) {
            return std::unexpected("sidecar data is malformed");
        }
    }

} // namespace lfs::training
