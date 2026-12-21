/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "depth_anchor_cache.hpp"
#include "core/native_fs.hpp"

#include "core/camera.hpp"
#include "core/logger.hpp"
#include "core/native_lens.hpp"
#include "core/tensor.hpp"
#include "io/atomic_output.hpp"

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

        constexpr int kSchemaVersion = 4;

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

    RawDepthAnchorMap computeRawDepthAnchors(
        const lfs::core::Tensor& means_in,
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
        const int resize_factor,
        const int max_width,
        const DepthAnchorProgress& progress, const bool native) {

        RawDepthAnchorMap anchors;
        if (!means_in.is_valid() || means_in.ndim() != 2 || means_in.shape()[0] == 0) {
            return anchors;
        }
        const auto means = means_in.device() == lfs::core::Device::CUDA
                               ? means_in
                               : means_in.to(lfs::core::Device::CUDA);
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
            const std::size_t bbox_stride = std::max<std::size_t>(1, num_points / 100000);
            const auto means_cpu = means.cpu().contiguous();
            const float* mp = means_cpu.ptr<float>();
            std::array<std::vector<float>, 3> axis_vals;
            for (auto& v : axis_vals) {
                v.reserve(num_points / bbox_stride + 1);
            }
            for (std::size_t i = 0; i < num_points; i += bbox_stride) {
                for (int k = 0; k < 3; ++k) {
                    const float val = mp[i * 3 + k];
                    if (std::isfinite(val)) {
                        axis_vals[k].push_back(val);
                    }
                }
            }
            for (int k = 0; k < 3; ++k) {
                auto& v = axis_vals[k];
                if (v.size() < 100) {
                    continue;
                }
                const std::size_t lo_idx = v.size() / 50;
                const std::size_t hi_idx = v.size() - 1 - v.size() / 50;
                std::nth_element(v.begin(), v.begin() + lo_idx, v.end());
                const float lo = v[lo_idx];
                std::nth_element(v.begin(), v.begin() + hi_idx, v.end());
                const float hi = v[hi_idx];
                const float margin = 0.5f * std::max(hi - lo, 1e-3f);
                aabb_lo[k] = lo - margin;
                aabb_hi[k] = hi + margin;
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

            // Prefer the camera's own SfM observations (guaranteed visible). If a camera has fewer
            // than kDepthAnchorMinSamples observed samples (0 < n < 256), supplement with a
            // visibility-filtered projection of the full cloud instead of dropping supervision.
            const auto& observations = cam->sfm_observations();
            const cudaStream_t stream = prior.stream();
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
                    prior.ptr<float>(),
                    prior_w,
                    prior_h,
                    0.01f,
                    aabb_lo,
                    aabb_hi,
                    stream,
                    proj,
                    opts);
            };

            std::vector<float2> samples;
            if (!observations.empty()) {
                std::vector<float> xyz;
                xyz.reserve(observations.size() * 3);
                for (const auto& observation : observations) {
                    xyz.insert(xyz.end(), {observation.x, observation.y, observation.z});
                }
                const auto observed_points = lfs::core::Tensor::from_vector(
                    xyz, lfs::core::TensorShape({observations.size(), std::size_t{3}}), lfs::core::Device::CUDA);
                samples = collect_from(
                    observed_points, observations.size(),
                    {.visibility = false, .min_samples = 1});
            }
            if (samples.size() < static_cast<size_t>(kernels::kDepthAnchorMinSamples)) {
                auto cloud_samples = collect_from(
                    means, num_points,
                    {.visibility = true, .min_samples = 1});
                samples.insert(samples.end(), cloud_samples.begin(), cloud_samples.end());
                // Deduplicate points present in both camera observations and the full cloud so
                // overlapping samples cannot double-count toward kDepthAnchorMinSamples.
                std::sort(samples.begin(), samples.end(), [](const float2& a, const float2& b) {
                    return a.x != b.x ? (a.x < b.x) : (a.y < b.y);
                });
                samples.erase(
                    std::unique(samples.begin(), samples.end(), [](const float2& a, const float2& b) {
                        return std::abs(a.x - b.x) < 1.0e-4f && std::abs(a.y - b.y) < 1.0e-4f;
                    }),
                    samples.end());
            }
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
        const DepthAnchorProgress& progress, const bool native) {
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
            hash_scalar(hash, static_cast<std::uint64_t>(observations.size()));
            for (const auto& observation : observations) {
                hash_scalar(hash, observation.x);
                hash_scalar(hash, observation.y);
                hash_scalar(hash, observation.z);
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
