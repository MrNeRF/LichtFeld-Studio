/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "scene/slam_scene_publisher.hpp"

#include "core/camera.hpp"
#include "core/camera_lens_geometry.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor_spatial_ops.hpp"
#include "gui/status_bar_slam.hpp"
#include "io/loaders/loader_utils.hpp"
#include "ipc/view_context.hpp"
#include "python/python_runtime.hpp"
#include "rendering/camera_frustum_style.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "scene/slam_viewport_overlay.hpp"
#include "visualizer/app_store.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <deque>
#include <format>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <slam/session.hpp>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace lfs::vis {

    namespace {

        int64_t steadyClockNs() {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        }

        double steadyClockSec() {
            return std::chrono::duration<double>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        }

        bool sameBuffer(const core::Tensor& a, const core::Tensor& b) {
            return a.is_valid() && b.is_valid() && a.data_ptr() == b.data_ptr() &&
                   a.shape() == b.shape() && a.dtype() == b.dtype();
        }

        bool sameOptionalBuffer(const core::Tensor& a, const core::Tensor& b) {
            return (!a.is_valid() && !b.is_valid()) || sameBuffer(a, b);
        }

        float finiteSpan(const core::Tensor& points) {
            const auto mm = core::compute_finite_xyz_minmax(points);
            if (!mm.valid || mm.valid_count < 2)
                return 0.0f;
            const glm::vec3 lo(mm.min[0], mm.min[1], mm.min[2]);
            const glm::vec3 hi(mm.max[0], mm.max[1], mm.max[2]);
            return glm::length(hi - lo);
        }

        AppStore::SlamStatusPhase toSlamStatusPhase(const slam::SlamPhase phase, const bool running) noexcept {
            switch (phase) {
            case slam::SlamPhase::Opening:
                return AppStore::SlamStatusPhase::Opening;
            case slam::SlamPhase::Initializing:
                return AppStore::SlamStatusPhase::Initializing;
            case slam::SlamPhase::Tracking:
                return AppStore::SlamStatusPhase::Tracking;
            case slam::SlamPhase::LoopClosure:
                return AppStore::SlamStatusPhase::LoopClosure;
            case slam::SlamPhase::Refining:
                return AppStore::SlamStatusPhase::Refining;
            case slam::SlamPhase::Colorizing:
                return AppStore::SlamStatusPhase::Colorizing;
            case slam::SlamPhase::Finished:
                return AppStore::SlamStatusPhase::Finished;
            case slam::SlamPhase::Stopped:
                return AppStore::SlamStatusPhase::Stopped;
            case slam::SlamPhase::Error:
                return AppStore::SlamStatusPhase::Error;
            case slam::SlamPhase::Idle:
            default:
                return running ? AppStore::SlamStatusPhase::Opening : AppStore::SlamStatusPhase::Idle;
            }
        }

        uint64_t nextSlamStatusSessionId() noexcept {
            static std::atomic<uint64_t> counter{1};
            return counter.fetch_add(1, std::memory_order_relaxed);
        }

        struct ResolvedSlamLens {
            core::CameraModelType model_type = core::CameraModelType::PINHOLE;
            core::CameraLensSpec spec{};
            std::vector<float> radial;
            std::vector<float> tangential;
            std::optional<std::array<float, 4>> colmap_intrinsics;
            int colmap_width = 0;
            int colmap_height = 0;
        };

        [[nodiscard]] std::array<float, 4> resolveSlamCameraIntrinsics(
            const ResolvedSlamLens& resolved,
            const slam::CameraSample& pose,
            const slam::Snapshot& snap,
            const int width,
            const int height,
            const int base_w,
            const int base_h) {
            if (resolved.colmap_intrinsics) {
                auto intrinsics = *resolved.colmap_intrinsics;
                if (resolved.colmap_width > 0 && resolved.colmap_height > 0 &&
                    (width != resolved.colmap_width || height != resolved.colmap_height)) {
                    const double sx = static_cast<double>(width) / static_cast<double>(resolved.colmap_width);
                    const double sy = static_cast<double>(height) / static_cast<double>(resolved.colmap_height);
                    intrinsics[0] = static_cast<float>(static_cast<double>(intrinsics[0]) * sx);
                    intrinsics[1] = static_cast<float>(static_cast<double>(intrinsics[1]) * sy);
                    intrinsics[2] = static_cast<float>(static_cast<double>(intrinsics[2]) * sx);
                    intrinsics[3] = static_cast<float>(static_cast<double>(intrinsics[3]) * sy);
                }
                return intrinsics;
            }
            const bool per_lens = pose.fx > 0 && pose.fy > 0;
            const double sx = static_cast<double>(width) / static_cast<double>(std::max(base_w, 1));
            const double sy = static_cast<double>(height) / static_cast<double>(std::max(base_h, 1));
            return {
                static_cast<float>(per_lens ? pose.fx : snap.fx * sx),
                static_cast<float>(per_lens ? pose.fy : snap.fy * sy),
                static_cast<float>(per_lens ? pose.cx : (snap.cx + 0.5) * sx - 0.5),
                static_cast<float>(per_lens ? pose.cy : (snap.cy + 0.5) * sy - 0.5),
            };
        }

        [[nodiscard]] ResolvedSlamLens resolveSlamSampleLens(
            const slam::CameraSample* const sample,
            const slam::Snapshot* const latest) {
            ResolvedSlamLens out{};
            const bool fallback_fisheye = latest && latest->fisheye;
            const int colmap_id = sample ? sample->colmap_model_id : 0;
            out.model_type = colmap_id > 0
                                 ? core::cameraModelTypeFromColmapId(colmap_id, false)
                                 : (fallback_fisheye ? core::CameraModelType::FISHEYE : core::CameraModelType::PINHOLE);

            int width = (sample && sample->image_width > 0)
                            ? sample->image_width
                            : (latest ? latest->image_width : 0);
            int height = (sample && sample->image_height > 0)
                             ? sample->image_height
                             : (latest ? latest->image_height : 0);
            float fx = (sample && sample->fx > 1.0)
                           ? static_cast<float>(sample->fx)
                           : (latest && latest->fx > 1.0 ? static_cast<float>(latest->fx) : 0.0f);
            float fy = (sample && sample->fy > 1.0)
                           ? static_cast<float>(sample->fy)
                           : (latest && latest->fy > 1.0 ? static_cast<float>(latest->fy) : 0.0f);
            float cx = (sample && sample->fx > 1.0)
                           ? static_cast<float>(sample->cx)
                           : (latest ? static_cast<float>(latest->cx) : 0.0f);
            float cy = (sample && sample->fy > 1.0)
                           ? static_cast<float>(sample->cy)
                           : (latest ? static_cast<float>(latest->cy) : 0.0f);

            std::array<float, 12> dist{};
            int num_dist = 0;

            auto keep_if_nonzero = [](std::vector<float> values) -> std::vector<float> {
                const bool nonzero = std::ranges::any_of(values, [](const float v) { return v != 0.0f; });
                if (!nonzero)
                    values.clear();
                return values;
            };

            if (sample && sample->colmap_model_id > 0 && !sample->colmap_params.empty()) {
                if (sample->colmap_width > 0 && sample->colmap_height > 0) {
                    width = sample->colmap_width;
                    height = sample->colmap_height;
                }
                const auto& p = sample->colmap_params;
                bool parsed_colmap_intrinsics = false;
                if ((sample->colmap_model_id == 1 || sample->colmap_model_id == 4 ||
                     sample->colmap_model_id == 5 || sample->colmap_model_id == 6 ||
                     sample->colmap_model_id == 10) &&
                    p.size() >= 4) {
                    fx = static_cast<float>(p[0]);
                    fy = static_cast<float>(p[1]);
                    cx = static_cast<float>(p[2]);
                    cy = static_cast<float>(p[3]);
                    parsed_colmap_intrinsics = true;
                } else if ((sample->colmap_model_id == 2 || sample->colmap_model_id == 3 ||
                            sample->colmap_model_id == 8 || sample->colmap_model_id == 9) &&
                           p.size() >= 3) {
                    fx = static_cast<float>(p[0]);
                    fy = static_cast<float>(p[0]);
                    cx = static_cast<float>(p[1]);
                    cy = static_cast<float>(p[2]);
                    parsed_colmap_intrinsics = true;
                }
                if (parsed_colmap_intrinsics &&
                    std::isfinite(fx) && fx > 0.0f &&
                    std::isfinite(fy) && fy > 0.0f &&
                    std::isfinite(cx) && std::isfinite(cy)) {
                    out.colmap_intrinsics = {fx, fy, cx, cy};
                    out.colmap_width = width;
                    out.colmap_height = height;
                }
                num_dist = core::packColmapCameraDistortion(
                    sample->colmap_model_id,
                    std::span<const double>(p.data(), p.size()),
                    dist);

                if (out.colmap_intrinsics) {
                    if (sample->colmap_model_id == 2 && p.size() >= 4) {
                        out.radial = keep_if_nonzero({static_cast<float>(p[3])});
                    } else if (sample->colmap_model_id == 3 && p.size() >= 5) {
                        out.radial = keep_if_nonzero({static_cast<float>(p[3]), static_cast<float>(p[4])});
                    } else if (sample->colmap_model_id == 4 && p.size() >= 8) {
                        out.radial = keep_if_nonzero({static_cast<float>(p[4]), static_cast<float>(p[5])});
                        out.tangential = keep_if_nonzero({static_cast<float>(p[6]), static_cast<float>(p[7])});
                    } else if (sample->colmap_model_id == 6 && p.size() >= 12) {
                        out.radial = keep_if_nonzero({static_cast<float>(p[4]), static_cast<float>(p[5]),
                                                      static_cast<float>(p[8]), static_cast<float>(p[9]),
                                                      static_cast<float>(p[10]), static_cast<float>(p[11])});
                        out.tangential = keep_if_nonzero({static_cast<float>(p[6]), static_cast<float>(p[7])});
                    } else if (sample->colmap_model_id == 5 && p.size() >= 8) {
                        out.radial = {
                            static_cast<float>(p[4]), static_cast<float>(p[5]),
                            static_cast<float>(p[6]), static_cast<float>(p[7])};
                    } else if (sample->colmap_model_id == 10 && p.size() >= 12) {
                        out.radial = {
                            static_cast<float>(p[4]), static_cast<float>(p[5]),
                            static_cast<float>(p[8]), static_cast<float>(p[9])};
                        out.tangential = {
                            static_cast<float>(p[6]), static_cast<float>(p[7]),
                            static_cast<float>(p[10]), static_cast<float>(p[11])};
                    } else if (sample->colmap_model_id == 8 && p.size() >= 4) {
                        out.radial = {static_cast<float>(p[3])};
                    } else if (sample->colmap_model_id == 9 && p.size() >= 5) {
                        out.radial = {static_cast<float>(p[3]), static_cast<float>(p[4])};
                    }
                }
            } else if (latest) {
                const std::size_t max_radial =
                    out.model_type == core::CameraModelType::PINHOLE
                        ? std::min<std::size_t>(latest->radial_distortion.size(), 3)
                        : latest->radial_distortion.size();
                out.radial.assign(latest->radial_distortion.begin(),
                                  latest->radial_distortion.begin() + static_cast<std::ptrdiff_t>(max_radial));
                out.tangential.assign(latest->tangential_distortion.begin(), latest->tangential_distortion.end());
                if (out.model_type == core::CameraModelType::PINHOLE) {
                    out.radial = keep_if_nonzero(std::move(out.radial));
                    out.tangential = keep_if_nonzero(std::move(out.tangential));
                } else if (out.model_type == core::CameraModelType::FISHEYE) {
                    out.tangential = keep_if_nonzero(std::move(out.tangential));
                }
                num_dist = core::packCameraDistortion(
                    out.model_type,
                    std::span<const float>(out.radial),
                    std::span<const float>(out.tangential),
                    std::span<float, 12>(dist));
            }

            const float explicit_theta_max =
                (sample && sample->theta_max_rad > 0.0) ? static_cast<float>(sample->theta_max_rad) : 0.0f;
            out.spec = core::computeCameraLensSpec(
                out.model_type,
                width,
                height,
                fx,
                fy,
                cx,
                cy,
                dist.data(),
                num_dist,
                0.0f,
                0.0f,
                explicit_theta_max);
            return out;
        }

        // Self-calibration can refine the lens with every snapshot, so the solved calibrations stay bounded.
        void adoptSlamUndistortion(core::Camera& camera) {
            constexpr std::size_t kMaxCalibrations = 64;
            static std::mutex mutex;
            static lfs::io::UndistortionCache undistortions;
            const std::lock_guard lock(mutex);
            if (undistortions.size() >= kMaxCalibrations)
                undistortions.clear();
            undistortions.adopt(camera);
        }

        bool exactPoseEqual(const auto& a, const slam::CameraSample& b) {
            return a.id == b.id && a.timestamp == b.timestamp &&
                   a.source_video_index == b.source_video_index &&
                   a.starts_segment == b.starts_segment && a.rotation == b.rotation &&
                   a.center == b.center;
        }

        uint64_t packDenseCellKey(int64_t ix, int64_t iy, int64_t iz) {
            constexpr uint64_t kMask = (uint64_t{1} << 21) - 1;
            return ((static_cast<uint64_t>(ix) & kMask) << 42) |
                   ((static_cast<uint64_t>(iy) & kMask) << 21) |
                   (static_cast<uint64_t>(iz) & kMask);
        }

        core::Tensor residentPrefix(const core::Tensor& storage, size_t count, const char* tag) {
            auto owner = std::make_shared<core::Tensor>(storage);
            const size_t capacity =
                std::max(storage.capacity(), storage.shape().rank() > 0 ? storage.shape()[0] : size_t{0});
            return core::Tensor::from_external_owner(owner->data_ptr(), {count, 3},
                                                     storage.device(), storage.dtype(), owner, capacity,
                                                     storage.stream(), tag);
        }

        glm::vec3 gravityUpInMap(const glm::dmat3& alignment) {
            // Gravity-aligned physical elevation UP = -(R_align * p).y (dataset +Y points down;
            // GLM dmat3 is column-major so alignment[col][1] is row 1 = down_map).
            glm::vec3 up(static_cast<float>(-alignment[0][1]),
                         static_cast<float>(-alignment[1][1]),
                         static_cast<float>(-alignment[2][1]));
            const float len = glm::length(up);
            return len > 1e-5f ? (up / len) : glm::vec3(0.0f, -1.0f, 0.0f);
        }

        glm::vec3 keyLightDirInMap(const glm::dmat3& alignment) {
            // Directional studio key light (0.35 right, +0.85 up, 0.40 back/fwd) mapped from aligned world into map space.
            // In gravity-aligned dataset coords: +X right, -Y up, +Z forward.
            const glm::dvec3 light_aligned = glm::normalize(glm::dvec3(0.35, -0.85, -0.40));
            const glm::dvec3 light_map = glm::transpose(alignment) * light_aligned;
            glm::vec3 d(static_cast<float>(light_map.x),
                        static_cast<float>(light_map.y),
                        static_cast<float>(light_map.z));
            const float len = glm::length(d);
            return len > 1e-5f ? (d / len) : glm::vec3(0.35f, -0.85f, -0.40f);
        }

        [[nodiscard]] size_t safeFloat32Vec3Rows(const core::Tensor& t) noexcept {
            return (t.is_valid() && t.dtype() == core::DataType::Float32 &&
                    t.ndim() == 2 && t.shape()[1] == 3)
                       ? t.shape()[0]
                       : size_t{0};
        }

        [[nodiscard]] bool isValidFloat32Vec3(const core::Tensor& t, const size_t min_rows) noexcept {
            return safeFloat32Vec3Rows(t) >= min_rows;
        }

        [[nodiscard]] bool hasExactFloat32Vec3(const core::Tensor& t, const size_t rows) noexcept {
            return rows > 0 && safeFloat32Vec3Rows(t) == rows;
        }

        [[nodiscard]] double finitePositive(const double v) noexcept {
            return (std::isfinite(v) && v > 0.0) ? v : 0.0;
        }

        void ensureVec3Capacity(core::Tensor& storage, size_t count, size_t copy_prefix,
                                cudaStream_t stream = nullptr) {
            const size_t old_cap = storage.is_valid() ? storage.shape()[0] : 0;
            if (old_cap >= count)
                return;
            size_t next_cap = std::max<size_t>(65536, old_cap ? old_cap * 2 : 65536);
            while (next_cap < count)
                next_cap *= 2;
            core::CUDAStreamGuard guard(stream);
            auto grown = core::Tensor::empty({next_cap, 3}, core::Device::CUDA, core::DataType::Float32);
            if (copy_prefix > 0 && storage.is_valid() && old_cap >= copy_prefix) {
                grown.slice(0, 0, copy_prefix).copy_from(storage.slice(0, 0, copy_prefix));
            }
            storage = std::move(grown);
        }

        void ensureScalarCapacity(core::Tensor& storage, size_t count, size_t copy_prefix,
                                  cudaStream_t stream = nullptr) {
            const size_t old_cap = storage.is_valid() ? storage.shape()[0] : 0;
            if (old_cap >= count)
                return;
            size_t next_cap = std::max<size_t>(65536, old_cap ? old_cap * 2 : 65536);
            while (next_cap < count)
                next_cap *= 2;
            core::CUDAStreamGuard guard(stream);
            auto grown = core::Tensor::empty({next_cap}, core::Device::CUDA, core::DataType::Float32);
            if (copy_prefix > 0 && storage.is_valid() && old_cap >= copy_prefix) {
                grown.slice(0, 0, copy_prefix).copy_from(storage.slice(0, 0, copy_prefix));
            }
            storage = std::move(grown);
        }

        void computeLidarBounds(const core::Tensor& means,
                                const glm::dmat3& alignment,
                                const std::vector<slam::CameraSample>& trajectory,
                                float& h_lo, float& h_hi) {
            if (!means.is_valid() || means.ndim() != 2 || means.shape()[1] != 3 || means.shape()[0] == 0)
                return;
            const glm::vec3 up = gravityUpInMap(alignment);
            const std::array<float, 2> lidar_qs{0.03f, 0.96f};
            const auto q = core::compute_projected_quantiles(
                means, {up.x, up.y, up.z}, 4096, lidar_qs);
            if (!q.valid || q.valid_count < 16 || q.values.size() < 2)
                return;
            const float p03 = q.values[0];
            const float p96 = std::max(p03 + 1e-3f, q.values[1]);
            h_lo = p03;
            h_hi = p96;
            if (!trajectory.empty()) {
                float traj_lo = std::numeric_limits<float>::max();
                float traj_hi = std::numeric_limits<float>::lowest();
                for (const auto& pose : trajectory) {
                    const float th = up.x * static_cast<float>(pose.center.x) +
                                     up.y * static_cast<float>(pose.center.y) +
                                     up.z * static_cast<float>(pose.center.z);
                    if (std::isfinite(th)) {
                        traj_lo = std::min(traj_lo, th);
                        traj_hi = std::max(traj_hi, th);
                    }
                }
                if (traj_lo <= traj_hi) {
                    const float ref_span = std::max(traj_hi - traj_lo, p96 - p03);
                    const float anchor_lo = std::max(p03, traj_lo - std::max(2.0f, 0.45f * ref_span));
                    const float anchor_hi = std::min(p96, traj_hi + std::max(4.0f, 0.65f * ref_span));
                    if (anchor_hi > anchor_lo + 1e-2f) {
                        h_lo = anchor_lo;
                        h_hi = anchor_hi;
                    }
                }
            }
        }

        core::Tensor buildLidarHeightColors(const core::Tensor& means,
                                            const glm::dmat3& alignment,
                                            const std::vector<slam::CameraSample>& trajectory,
                                            float& h_lo, float& h_hi,
                                            bool update_bounds) {
            if (!means.is_valid() || means.ndim() != 2 || means.shape()[1] != 3 || means.shape()[0] == 0)
                return {};
            if (update_bounds)
                computeLidarBounds(means, alignment, trajectory, h_lo, h_hi);
            const glm::vec3 up = gravityUpInMap(alignment);
            const auto gpu_means =
                (means.device() == core::Device::CUDA ? means : means.to(core::Device::CUDA)).contiguous();
            const auto up_vec = core::Tensor::from_vector({up.x, up.y, up.z}, {3, 1}, core::Device::CUDA);
            const auto h = gpu_means.matmul(up_vec).squeeze(1);
            const float inv_span = 1.0f / std::max(1e-3f, h_hi - h_lo);
            const auto t = ((h - h_lo) * inv_span).clamp(0.0f, 1.0f);
            const auto r = (((((t * 59.28637943f - 152.94239396f) * t + 132.13108234f) * t - 42.66032258f) * t +
                             4.61539260f) *
                                t +
                            0.13572138f)
                               .clamp(0.0f, 1.0f);
            const auto g = (((((t * 2.82956604f + 4.27729857f) * t - 14.18503333f) * t + 4.84296658f) * t +
                             2.19418839f) *
                                t +
                            0.09140261f)
                               .clamp(0.0f, 1.0f);
            const auto b = (((((t * 27.34824973f - 89.90310912f) * t + 110.36276771f) * t - 60.58204836f) * t +
                             12.64194608f) *
                                t +
                            0.10667330f)
                               .clamp(0.0f, 1.0f);
            return core::Tensor::stack({r, g, b}, 1).contiguous();
        }

        uint32_t sampleCeilingAnchors(const std::vector<slam::CameraSample>& trajectory,
                                      const glm::vec3& up,
                                      std::array<std::array<float, 4>, kSlamMaxCeilingAnchors>& anchors) {
            if (trajectory.empty())
                return 0;
            const size_t n = trajectory.size();
            const size_t count = std::min(n, kSlamMaxCeilingAnchors);
            uint32_t out = 0;
            for (size_t i = 0; i < count; ++i) {
                const size_t idx = count == 1 ? (n - 1) : (i * (n - 1)) / (count - 1);
                const auto& c = trajectory[idx].center;
                if (!std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z))
                    continue;
                const float x = static_cast<float>(c.x);
                const float y = static_cast<float>(c.y);
                const float z = static_cast<float>(c.z);
                anchors[out++] = {x, y, z, x * up.x + y * up.y + z * up.z};
            }
            return out;
        }

        struct CeilingAnalysis {
            bool detected = false;
            float h_cam = 1.2f;
            float cut_dh = 0.55f;
            float soft_dh = 0.38f;
        };

        CeilingAnalysis analyzeIndoorCeiling(
            const core::Tensor& means,
            const core::Tensor& normals,
            const glm::vec3& up,
            const std::array<std::array<float, 4>, kSlamMaxCeilingAnchors>& anchors,
            uint32_t anchor_count,
            bool currently_active) {
            LOG_TIMER_THRESHOLD("slam.publish.ceiling_analysis", 2.0);
            CeilingAnalysis res;
            if (anchor_count == 0 || !means.is_valid() || means.ndim() != 2 || means.shape()[1] != 3 ||
                means.shape()[0] < 256) {
                return res;
            }
            const size_t n = means.shape()[0];
            const bool has_normals = normals.is_valid() && normals.ndim() == 2 && normals.shape()[1] == 3 &&
                                     normals.shape()[0] == n;

            const size_t step = std::max<size_t>(1, n / 4096);
            const auto pts_cpu = means.slice(0, 0, n, step).cpu().contiguous();
            const core::Tensor nrm_cpu = has_normals ? normals.slice(0, 0, n, step).cpu().contiguous() : core::Tensor{};
            const size_t sn = has_normals ? std::min(pts_cpu.shape()[0], nrm_cpu.shape()[0]) : pts_cpu.shape()[0];
            const float* p = pts_cpu.ptr<float>();
            const float* nm = has_normals ? nrm_cpu.ptr<float>() : nullptr;

            std::vector<float> below_dh;
            below_dh.reserve(sn);
            struct OverheadSample {
                float dh = 0.0f;
                float n_up = 0.0f;
                float horiz_d2 = 0.0f;
            };
            std::vector<OverheadSample> samples;
            samples.reserve(sn);

            for (size_t i = 0; i < sn; ++i) {
                const float x = p[3 * i + 0];
                const float y = p[3 * i + 1];
                const float z = p[3 * i + 2];
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                    continue;
                float best_d2 = std::numeric_limits<float>::max();
                float local_h = anchors[0][3];
                for (uint32_t a = 0; a < anchor_count; ++a) {
                    const float dx = x - anchors[a][0];
                    const float dy = y - anchors[a][1];
                    const float dz = z - anchors[a][2];
                    const float d_up = dx * up.x + dy * up.y + dz * up.z;
                    const float d2 = std::max(0.0f, (dx * dx + dy * dy + dz * dz) - d_up * d_up);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        local_h = anchors[a][3];
                    }
                }
                const float dh = (x * up.x + y * up.y + z * up.z) - local_h;
                if (dh < -1e-3f)
                    below_dh.push_back(dh);
                if (!has_normals)
                    continue;
                const float nx = nm[3 * i + 0];
                const float ny = nm[3 * i + 1];
                const float nz = nm[3 * i + 2];
                const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (!std::isfinite(nlen) || nlen < 1e-4f)
                    continue;
                const float n_up = (nx * up.x + ny * up.y + nz * up.z) / nlen;
                samples.push_back({dh, n_up, best_d2});
            }

            if (below_dh.size() >= 16) {
                const size_t i06 = static_cast<size_t>(0.06 * static_cast<double>(below_dh.size() - 1));
                std::nth_element(below_dh.begin(), below_dh.begin() + static_cast<std::ptrdiff_t>(i06), below_dh.end());
                res.h_cam = std::clamp(-below_dh[i06], 0.12f, 30.0f);
            }

            if (!has_normals || samples.size() < 64)
                return res;

            // Require an actual flat/cohesive indoor ceiling slab directly overhead rather than
            // scattered outdoor tree canopy or distant roof overhangs.
            const float max_horiz_d2 = (2.8f * res.h_cam) * (2.8f * res.h_cam);
            std::vector<float> overhead_down;
            overhead_down.reserve(samples.size() / 4);
            for (const auto& s : samples) {
                if (s.horiz_d2 <= max_horiz_d2 &&
                    s.dh > 0.16f * res.h_cam && s.dh < 2.6f * res.h_cam &&
                    s.n_up < -0.72f) {
                    overhead_down.push_back(s.dh);
                }
            }
            const float frac = static_cast<float>(overhead_down.size()) / static_cast<float>(samples.size());
            const float activate_thresh = currently_active ? 0.032f : 0.055f;
            if (frac >= activate_thresh && overhead_down.size() >= 28) {
                std::sort(overhead_down.begin(), overhead_down.end());
                const auto at_q = [&](double q) {
                    return overhead_down[static_cast<size_t>(q * static_cast<double>(overhead_down.size() - 1))];
                };
                const float iqr = at_q(0.75) - at_q(0.25);
                const float span70 = at_q(0.85) - at_q(0.15);
                if (iqr <= 0.35f * res.h_cam && span70 <= 0.65f * res.h_cam) {
                    const float ceil_under = at_q(0.12);
                    res.detected = true;
                    // Slice cleanly just below hanging ceiling fixtures/pipes while keeping walls, bikes, and pillars intact.
                    res.cut_dh = std::clamp(ceil_under - 0.14f * res.h_cam, 0.16f * res.h_cam, 1.15f * res.h_cam);
                    res.soft_dh = std::max(0.08f * res.h_cam, res.cut_dh - 0.14f * res.h_cam);
                }
            }
            return res;
        }

        std::array<float, 3> trajectoryGradientColor(float s) {
            s = std::clamp(s, 0.0f, 1.0f);
            return {
                std::clamp(0.10f + 0.14f * s, 0.0f, 1.0f),
                std::clamp(0.68f + 0.22f * s, 0.0f, 1.0f),
                std::clamp(0.88f + 0.10f * s, 0.0f, 1.0f),
            };
        }

        uint64_t poseKey(const slam::CameraSample& pose) noexcept {
            if (pose.source_frame_uid != UINT64_MAX)
                return pose.source_frame_uid;
            return (static_cast<uint64_t>(pose.source_video_index) << 32) | static_cast<uint64_t>(pose.id);
        }

        uint64_t quantizeSpatialKey(const glm::vec3& p, const float cell_size) noexcept {
            const float inv = 1.0f / std::max(cell_size, 1e-3f);
            const auto qx = static_cast<int64_t>(std::floor(p.x * inv));
            const auto qy = static_cast<int64_t>(std::floor(p.y * inv));
            const auto qz = static_cast<int64_t>(std::floor(p.z * inv));
            return packDenseCellKey(qx, qy, qz);
        }

        template <typename PosFn>
        std::optional<glm::vec3> resolveTrajectoryPointAtTime(
            const std::vector<slam::CameraSample>& poses,
            const std::vector<std::pair<double, size_t>>* sorted_time_index,
            const PosFn& pos_at,
            const std::vector<slam::CameraSample>* fallback_cameras,
            const double target_time) {
            if (!std::isfinite(target_time))
                return std::nullopt;
            constexpr double kMaxTimeToleranceSec = 2.5;
            const auto finite_pos = [](const glm::vec3& v) {
                return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
            };

            double best_bracket_span = std::numeric_limits<double>::infinity();
            std::optional<glm::vec3> bracket_pos;
            double best_dt = kMaxTimeToleranceSec;
            std::optional<glm::vec3> nearest_pos;

            const auto try_segment = [&](const size_t i) {
                if (i == 0 || i >= poses.size())
                    return;
                if (poses[i].starts_segment || poses[i].source_video_index != poses[i - 1].source_video_index)
                    return;
                const double t0 = poses[i - 1].timestamp;
                const double t1 = poses[i].timestamp;
                const double lo = std::min(t0, t1);
                const double hi = std::max(t0, t1);
                if (target_time >= lo - 1e-6 && target_time <= hi + 1e-6) {
                    const double span = hi - lo;
                    if (span <= kMaxTimeToleranceSec * 2.0 && span < best_bracket_span) {
                        const glm::vec3 p0 = pos_at(i - 1);
                        const glm::vec3 p1 = pos_at(i);
                        if (finite_pos(p0) && finite_pos(p1)) {
                            const float u =
                                span > 1e-6 ? static_cast<float>(std::clamp((target_time - t0) / (t1 - t0), 0.0, 1.0)) : 0.0f;
                            bracket_pos = glm::mix(p0, p1, u);
                            best_bracket_span = span;
                        }
                    }
                }
            };

            const auto try_sample = [&](const size_t i) {
                if (i >= poses.size())
                    return;
                const double dt = std::abs(poses[i].timestamp - target_time);
                if (dt <= best_dt) {
                    const glm::vec3 p = pos_at(i);
                    if (finite_pos(p)) {
                        best_dt = dt;
                        nearest_pos = p;
                    }
                }
            };

            // 1. O(log N) indexed lookup using timestamp-sorted pose index when available.
            if (sorted_time_index && sorted_time_index->size() == poses.size() && !poses.empty()) {
                const auto it = std::lower_bound(
                    sorted_time_index->begin(), sorted_time_index->end(), target_time,
                    [](const std::pair<double, size_t>& entry, const double t) { return entry.first < t; });
                const size_t center = static_cast<size_t>(std::distance(sorted_time_index->begin(), it));
                constexpr size_t kWindow = 12;
                const size_t lo_idx = center > kWindow ? center - kWindow : 0;
                const size_t hi_idx = std::min(sorted_time_index->size(), center + kWindow);
                for (size_t k = lo_idx; k < hi_idx; ++k) {
                    const size_t idx = (*sorted_time_index)[k].second;
                    try_segment(idx);
                    try_segment(idx + 1);
                    try_sample(idx);
                }
                if (bracket_pos)
                    return bracket_pos;
                if (nearest_pos)
                    return nearest_pos;
            } else {
                for (size_t i = 1; i < poses.size(); ++i)
                    try_segment(i);
                if (bracket_pos)
                    return bracket_pos;
                for (size_t i = 0; i < poses.size(); ++i)
                    try_sample(i);
                if (nearest_pos)
                    return nearest_pos;
            }

            // 2. Fall back to snapshot cameras when trajectory history is unavailable.
            if (fallback_cameras) {
                for (const auto& cam : *fallback_cameras) {
                    const double dt = std::abs(cam.timestamp - target_time);
                    if (dt <= best_dt) {
                        const glm::vec3 p(cam.center);
                        if (finite_pos(p)) {
                            best_dt = dt;
                            nearest_pos = p;
                        }
                    }
                }
            }
            return nearest_pos;
        }

        glm::vec3 clipGroupPaletteColor(const size_t index) {
            static constexpr std::array<glm::vec3, 10> kPalette{{
                {0.220f, 0.741f, 0.973f}, // #38BDF8
                {0.961f, 0.620f, 0.043f}, // #F59E0B
                {0.204f, 0.827f, 0.600f}, // #34D399
                {0.957f, 0.447f, 0.714f}, // #F472B6
                {0.655f, 0.545f, 0.980f}, // #A78BFA
                {0.984f, 0.443f, 0.522f}, // #FB7185
                {0.980f, 0.800f, 0.082f}, // #FACC15
                {0.176f, 0.831f, 0.749f}, // #2DD4BF
                {0.984f, 0.573f, 0.235f}, // #FB923C
                {0.506f, 0.549f, 0.973f}, // #818CF8
            }};
            return kPalette[index % kPalette.size()];
        }

        // Dedicated neutral slate color for ungrouped clips in ByGroup mode (never collides with Group 0..9).
        constexpr glm::vec3 kUngroupedClipColor{0.580f, 0.620f, 0.678f}; // #949EAD

        // Interpolated vertices belong to the incoming pose. Keep the exact bounds
        // and vertex count through each pose so a correction can also shrink either.
        struct TrajectoryPrefix {
            size_t vertices = 0;
            glm::dvec3 lo{std::numeric_limits<double>::max()};
            glm::dvec3 hi{std::numeric_limits<double>::lowest()};
        };

        void appendPosePositions(std::span<const slam::CameraSample> poses,
                                 size_t begin, const slam::CameraSample* previous,
                                 std::vector<float>& positions, std::vector<float>& colors,
                                 std::vector<TrajectoryPrefix>& prefixes) {
            prefixes.resize(begin);
            auto prefix = begin ? prefixes.back() : TrajectoryPrefix{};
            const size_t base = prefix.vertices;
            if (poses.empty())
                return;
            positions.reserve(poses.size() * 3 * 5);
            colors.reserve(poses.size() * 3 * 5);
            const float inv_total = 1.0f / static_cast<float>(std::max<size_t>(1, begin + poses.size() - 1));
            for (const auto& pose : poses) {
                const float s = static_cast<float>(begin++) * inv_total;
                const auto col = trajectoryGradientColor(s);
                if (previous && !pose.starts_segment) {
                    const glm::dvec3 a = previous->center;
                    const glm::dvec3 b = pose.center;
                    const double dist = glm::length(b - a);
                    if (std::isfinite(dist) && dist > 1e-4 && dist < 5.0) {
                        const int subs = std::clamp(static_cast<int>(std::ceil(dist / 0.015)), 1, 6);
                        for (int k = 1; k < subs; ++k) {
                            const double u = static_cast<double>(k) / static_cast<double>(subs);
                            const glm::dvec3 pt = a + u * (b - a);
                            positions.push_back(static_cast<float>(pt.x));
                            positions.push_back(static_cast<float>(pt.y));
                            positions.push_back(static_cast<float>(pt.z));
                            colors.insert(colors.end(), {col[0], col[1], col[2]});
                        }
                    }
                }
                for (int axis = 0; axis < 3; ++axis)
                    positions.push_back(static_cast<float>(pose.center[axis]));
                colors.insert(colors.end(), {col[0], col[1], col[2]});
                prefix.vertices = base + positions.size() / 3;
                prefix.lo = glm::min(prefix.lo, pose.center);
                prefix.hi = glm::max(prefix.hi, pose.center);
                prefixes.push_back(prefix);
                previous = &pose;
            }
        }

    } // namespace

    float slamLandmarkSupportScore(const int32_t track_length, const float parallax_deg) noexcept {
        const float track_u = std::clamp((static_cast<float>(track_length) - 2.0f) / 5.0f, 0.0f, 1.0f);
        const float para_u = std::isfinite(parallax_deg)
                                 ? std::clamp((parallax_deg - 1.0f) / 6.0f, 0.0f, 1.0f)
                                 : 0.5f;
        return std::clamp(0.60f * track_u + 0.40f * para_u, 0.0f, 1.0f);
    }

    float slamSparseSupportFactor(const int32_t track_length, const float parallax_deg) noexcept {
        return 0.42f + 0.58f * slamLandmarkSupportScore(track_length, parallax_deg);
    }

    std::vector<size_t> decimateSlamTrajectoryIndices(
        const std::vector<glm::vec3>& points,
        const std::vector<uint8_t>& forced_keep,
        const size_t budget) {
        const size_t n = points.size();
        if (n == 0 || budget == 0)
            return {};
        if (n <= budget) {
            std::vector<size_t> all(n);
            std::iota(all.begin(), all.end(), 0);
            return all;
        }
        if (budget == 1)
            return {0};

        std::vector<uint8_t> keep(n, 0);
        keep[0] = 1;
        keep[n - 1] = 1;
        for (size_t i = 0; i < std::min(n, forced_keep.size()); ++i) {
            if (forced_keep[i] != 0)
                keep[i] = 1;
        }

        std::vector<size_t> forced_indices;
        forced_indices.reserve(std::min(n, budget));
        for (size_t i = 0; i < n; ++i) {
            if (keep[i])
                forced_indices.push_back(i);
        }
        if (forced_indices.size() >= budget) {
            std::vector<size_t> out;
            out.reserve(budget);
            for (size_t k = 0; k < budget; ++k) {
                const size_t pos = (k * (forced_indices.size() - 1)) / (budget - 1);
                out.push_back(forced_indices[pos]);
            }
            return out;
        }

        const auto is_finite_pt = [](const glm::vec3& p) noexcept -> bool {
            return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
        };

        // Stage 1: Reserve up to 25% of remaining budget as spatial coverage anchors.
        // Stepping by net displacement >= eps filters small stationary jitter clusters
        // while helping preserve baseline coverage along smooth arcs.
        const size_t rem = budget - forced_indices.size();
        const size_t anchor_budget = rem / 4;
        if (anchor_budget > 0) {
            glm::dvec3 bmin(std::numeric_limits<double>::infinity());
            glm::dvec3 bmax(-std::numeric_limits<double>::infinity());
            bool has_finite = false;
            for (const glm::vec3& p : points) {
                if (!is_finite_pt(p))
                    continue;
                const glm::dvec3 dp(p);
                bmin = glm::min(bmin, dp);
                bmax = glm::max(bmax, dp);
                has_finite = true;
            }
            const double bbox_diag = has_finite ? glm::length(bmax - bmin) : 0.0;
            if (std::isfinite(bbox_diag) && bbox_diag > 1e-6) {
                const double eps = bbox_diag * 0.004;
                const double eps_sq = eps * eps;
                std::vector<size_t> spatial_steps;
                spatial_steps.reserve(std::min(n, anchor_budget * 8));
                for (size_t s = 0; s + 1 < forced_indices.size(); ++s) {
                    const size_t lo = forced_indices[s];
                    const size_t hi = forced_indices[s + 1];
                    if (hi <= lo + 1)
                        continue;
                    bool has_ref = is_finite_pt(points[lo]);
                    glm::dvec3 ref_pt = has_ref ? glm::dvec3(points[lo]) : glm::dvec3(0.0);
                    for (size_t i = lo + 1; i < hi; ++i) {
                        if (keep[i] || !is_finite_pt(points[i]))
                            continue;
                        const glm::dvec3 cur(points[i]);
                        if (!has_ref) {
                            ref_pt = cur;
                            has_ref = true;
                            continue;
                        }
                        const glm::dvec3 delta = cur - ref_pt;
                        if (glm::dot(delta, delta) >= eps_sq) {
                            spatial_steps.push_back(i);
                            ref_pt = cur;
                        }
                    }
                }
                if (!spatial_steps.empty()) {
                    if (spatial_steps.size() <= anchor_budget) {
                        for (const size_t idx : spatial_steps)
                            keep[idx] = 1;
                    } else {
                        for (size_t k = 0; k < anchor_budget; ++k) {
                            const size_t pos = ((2 * k + 1) * spatial_steps.size()) / (2 * anchor_budget);
                            keep[spatial_steps[pos]] = 1;
                        }
                    }
                }
            }
        }

        // Stage 2: O(N log N) Visvalingam-Whyatt polyline simplification on remaining collapsible vertices
        // using an in-place indexed binary min-heap (strict O(N) storage, zero stale duplicates).
        // Uses finite-segment distance h and quadratic metric h * (chord + h) whose ranking is scale-invariant
        // in exact arithmetic:
        // - Equally spaced smooth arcs grow as O(dtheta^3) per halving, resisting starvation into chords.
        // - 180-degree out-and-back turnarounds (chord ~ 0) retain h^2 rather than collapsing to zero area.
        // - Small stationary jitter has small h and chord, so jitter vertices collapse early.
        const auto point_to_segment_dist = [](const glm::dvec3& p,
                                              const glm::dvec3& a,
                                              const glm::dvec3& b) noexcept -> double {
            const glm::dvec3 ab = b - a;
            const glm::dvec3 ap = p - a;
            const double ab2 = glm::dot(ab, ab);
            double t = 0.0;
            if (ab2 > 1e-18)
                t = std::clamp(glm::dot(ap, ab) / ab2, 0.0, 1.0);
            const glm::dvec3 diff = p - (a + t * ab);
            const double d2 = glm::dot(diff, diff);
            return (std::isfinite(d2) && d2 > 0.0) ? std::sqrt(d2) : 0.0;
        };

        const auto vertex_importance = [&](const size_t i, const size_t p, const size_t q) noexcept
            -> std::pair<double, double> {
            if (!is_finite_pt(points[i]) || !is_finite_pt(points[p]) || !is_finite_pt(points[q]))
                return {0.0, 0.0};
            const glm::dvec3 pi(points[i]);
            const glm::dvec3 pp(points[p]);
            const glm::dvec3 pq(points[q]);
            const double h = point_to_segment_dist(pi, pp, pq);
            const double chord = glm::length(pq - pp);
            const double l0 = glm::length(pi - pp);
            const double l1 = glm::length(pq - pi);
            const double safe_chord = std::isfinite(chord) ? chord : 0.0;
            const double span = (std::isfinite(l0) ? l0 : 0.0) + (std::isfinite(l1) ? l1 : 0.0);
            const double metric = h * (safe_chord + h);
            return {std::isfinite(metric) ? metric : 0.0, std::isfinite(span) ? span : 0.0};
        };

        std::vector<size_t> prev(n);
        std::vector<size_t> next(n);
        std::vector<uint8_t> alive(n, 1);
        std::vector<double> metrics(n, 0.0);
        std::vector<double> spans(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            prev[i] = i > 0 ? i - 1 : 0;
            next[i] = i + 1 < n ? i + 1 : n - 1;
        }

        constexpr size_t kNotInHeap = std::numeric_limits<size_t>::max();
        std::vector<size_t> heap_pos(n, kNotInHeap);
        std::vector<size_t> heap;
        heap.reserve(n);

        for (size_t i = 1; i + 1 < n; ++i) {
            if (keep[i])
                continue;
            const auto [metric, span] = vertex_importance(i, prev[i], next[i]);
            metrics[i] = metric;
            spans[i] = span;
            heap_pos[i] = heap.size();
            heap.push_back(i);
        }

        const auto less_important = [&](const size_t a, const size_t b) noexcept -> bool {
            if (metrics[a] != metrics[b])
                return metrics[a] < metrics[b];
            if (spans[a] != spans[b])
                return spans[a] < spans[b];
            return a < b;
        };

        const auto swap_heap = [&](const size_t pos_a, const size_t pos_b) noexcept {
            std::swap(heap[pos_a], heap[pos_b]);
            heap_pos[heap[pos_a]] = pos_a;
            heap_pos[heap[pos_b]] = pos_b;
        };

        const auto sift_up = [&](size_t pos) noexcept {
            while (pos > 0) {
                const size_t parent = (pos - 1) >> 1;
                if (!less_important(heap[pos], heap[parent]))
                    break;
                swap_heap(pos, parent);
                pos = parent;
            }
        };

        const auto sift_down = [&](size_t pos) noexcept {
            const size_t sz = heap.size();
            while (true) {
                const size_t left = (pos << 1) + 1;
                if (left >= sz)
                    break;
                size_t best = left;
                const size_t right = left + 1;
                if (right < sz && less_important(heap[right], heap[left]))
                    best = right;
                if (!less_important(heap[best], heap[pos]))
                    break;
                swap_heap(pos, best);
                pos = best;
            }
        };

        // O(N) Floyd bottom-up heap build.
        for (size_t pos = heap.size() / 2; pos-- > 0;)
            sift_down(pos);

        size_t alive_count = n;
        while (alive_count > budget && !heap.empty()) {
            const size_t idx = heap[0];
            const size_t last = heap.back();
            heap[0] = last;
            heap_pos[last] = 0;
            heap.pop_back();
            heap_pos[idx] = kNotInHeap;
            if (!heap.empty())
                sift_down(0);

            if (!alive[idx] || keep[idx])
                continue;

            alive[idx] = 0;
            --alive_count;

            const size_t p = prev[idx];
            const size_t q = next[idx];
            next[p] = q;
            prev[q] = p;

            if (heap_pos[p] != kNotInHeap) {
                const auto [metric, span] = vertex_importance(p, prev[p], next[p]);
                metrics[p] = metric;
                spans[p] = span;
                sift_up(heap_pos[p]);
                sift_down(heap_pos[p]);
            }
            if (heap_pos[q] != kNotInHeap) {
                const auto [metric, span] = vertex_importance(q, prev[q], next[q]);
                metrics[q] = metric;
                spans[q] = span;
                sift_up(heap_pos[q]);
                sift_down(heap_pos[q]);
            }
        }

        std::vector<size_t> out;
        out.reserve(std::min(alive_count, budget));
        for (size_t i = 0; i < n; ++i) {
            if (alive[i])
                out.push_back(i);
        }
        return out;
    }

    std::array<std::array<float, 3>, 2> slamPointBounds(const core::Tensor& tensor) {
        if (!tensor.is_valid() || tensor.dtype() != core::DataType::Float32 ||
            tensor.shape().rank() != 2 || tensor.shape()[1] != 3 || tensor.shape()[0] == 0) {
            throw std::invalid_argument("point_bounds needs a nonempty float32 [N, 3] tensor");
        }
        assert(tensor.shape().rank() == 2 && tensor.shape()[1] == 3);
        const size_t count = tensor.shape()[0];
        if (count >= 100) {
            const auto sampled = core::compute_sampled_xyz_bounds(tensor, 16384, 0.05f, 0.95f);
            if (sampled.valid && sampled.valid_count >= 100) {
                return {sampled.q_low, sampled.q_high};
            }
        }
        const auto mm = core::compute_finite_xyz_minmax(tensor);
        if (mm.valid) {
            return {mm.min, mm.max};
        }
        const auto minimum = tensor.min(0).as_device(core::Device::CPU);
        const auto maximum = tensor.max(0).as_device(core::Device::CPU);
        std::array<std::array<float, 3>, 2> result{};
        for (size_t i = 0; i < 3; ++i) {
            result[0][i] = minimum.ptr<float>()[i];
            result[1][i] = maximum.ptr<float>()[i];
        }
        return result;
    }

    struct SlamScenePublisher::Impl {
        struct TrajectoryDelta {
            enum class Kind { Unchanged,
                              Append,
                              Reset };
            Kind kind = Kind::Reset;
            uint64_t sequence = 0;
            uint64_t generation = 0;
            size_t begin = 0;
        };

        struct TrajectoryPublication {
            uint64_t sequence = 0;
            uint64_t generation = 0;
            size_t point_count = 0;
            size_t dirty_begin = 0;
            core::Tensor points;
            core::Tensor colors;

            TrajectoryDelta since(uint64_t last_sequence = 0, uint64_t last_generation = 0,
                                  size_t last_count = 0) const {
                TrajectoryDelta result;
                result.sequence = sequence;
                result.generation = generation;
                if (last_sequence == sequence && last_generation == generation && last_count == point_count) {
                    result.kind = TrajectoryDelta::Kind::Unchanged;
                    return result;
                }
                const bool append = last_sequence > 0 && last_sequence + 1 == sequence &&
                                    last_generation == generation && dirty_begin <= last_count;
                result.kind = append ? TrajectoryDelta::Kind::Append : TrajectoryDelta::Kind::Reset;
                result.begin = append ? dirty_begin : 0;
                return result;
            }
        };

        struct Publication {
            uint64_t consumed_ns = 0;
            uint64_t map_version = 0;
            uint64_t surface_revision = 0;
            size_t camera_frame = 0;
            size_t surface_points = 0;
            bool surface_visible = false;
            std::shared_ptr<python::ViewportPresentationReceipt> presentation;
        };

        uint64_t depth_sequence_ = 0;
        uint64_t depth_generation_ = 0;
        uint64_t depth_append_publications_ = 0;
        uint64_t depth_reset_publications_ = 0;
        size_t depth_update_points_ = 0;
        size_t depth_upload_bytes_ = 0;
        uint64_t revision_ = UINT64_MAX;
        uint64_t dense_attempt_revision_ = UINT64_MAX;
        uint64_t bulk_revision_ = UINT64_MAX;
        core::Scene* scene_ = nullptr;
        core::Uuid root_, points_, cameras_, depth_, trajectory_;
        glm::dmat3 published_alignment_{1.0};
        glm::vec3 display_down_camera_{0, 1, 0};
        TrajectoryPublication trajectory_publication_;
        core::Tensor trajectory_points_storage_;
        core::Tensor trajectory_colors_storage_;
        std::vector<slam::CameraSample> trajectory_poses_;
        uint64_t trajectory_cursor_sequence_ = 0;
        uint64_t trajectory_cursor_generation_ = 0;
        size_t trajectory_cursor_count_ = 0;
        uint64_t trajectory_append_publications_ = 0;
        uint64_t trajectory_reset_publications_ = 0;
        size_t trajectory_update_points_ = 0;
        size_t trajectory_upload_bytes_ = 0;
        size_t trajectory_upload_bytes_total_ = 0;
        int next_camera_uid_ = 0;
        double camera_span_ = 1.0;
        glm::dvec3 path_min_{0.0};
        glm::dvec3 path_max_{0.0};
        bool has_path_bounds_ = false;
        size_t trajectory_points_ = 0;
        std::vector<TrajectoryPrefix> trajectory_prefixes_;

        SlamColorMode color_mode_ = SlamColorMode::LiveRgb;
        SlamCutawayMode cutaway_mode_ = SlamCutawayMode::Auto;
        SlamCameraColorMode camera_color_mode_ = SlamCameraColorMode::Default;
        SlamVisualOptions visual_options_{};
        bool transient_ = false;
        bool display_visuals_applied_ = false;
        bool lidar_bounds_valid_ = false;
        bool sparse_auto_hidden_ = false;
        bool depth_auto_hidden_ = false;
        float lidar_h_lo_ = 0.0f;
        float lidar_h_hi_ = 1.0f;
        double last_lidar_bounds_sec_ = -10.0;
        size_t lidar_bounds_point_count_ = 0;

        // Auto indoor ceiling cutaway & scene scale state.
        bool ceiling_cut_active_ = false;
        float scene_h_cam_ = 1.2f;
        float ceiling_cut_dh_ = 0.55f;
        float ceiling_soft_dh_ = 0.38f;
        uint32_t ceiling_anchor_count_ = 0;
        std::array<std::array<float, 4>, kSlamMaxCeilingAnchors> ceiling_anchors_{};
        double last_ceiling_analysis_sec_ = -10.0;

        // Scan wavefront animation state (resident GPU buffers).
        double start_sec_ = steadyClockSec();
        static constexpr size_t kMaxWaveAnimatedPoints = 65536;
        double wave_active_until_sec_ = -10.0;
        double last_wave_tick_sec_ = -10.0;
        size_t wave_active_begin_ = 0;
        bool wave_needs_settle_pass_ = false;
        bool wave_needs_settle_on_show_ = false;
        float wave_peak_intensity_ = 0.58f;
        uint64_t next_depth_cloud_revision_ = 1;
        bool overlay_transition_was_active_ = false;
        std::deque<std::pair<size_t, double>> wave_cohorts_;

        // One-shot calm desaturated dim state during active loop-closure map warp.
        bool depth_loop_dimmed_ = false;
        uint64_t depth_loop_dimmed_epoch_ = UINT64_MAX;
        std::optional<float> displayed_depth_span_;

        void advanceSettledWaveCohorts(const double now_s, const size_t total_points) noexcept {
            while (!wave_cohorts_.empty() && now_s > wave_cohorts_.front().second) {
                wave_active_begin_ = std::max(wave_active_begin_, std::min(wave_cohorts_.front().first, total_points));
                wave_cohorts_.pop_front();
            }
            if (wave_cohorts_.empty()) {
                wave_active_begin_ = total_points;
                wave_needs_settle_pass_ = false;
            }
        }

        // Loop-closure endpoint cues, trajectory heal glide, per-worker trouble memory,
        // cached decimated trajectory overlay, and O(log N) timestamp index.
        size_t last_loop_closures_ = 0;
        size_t last_loop_arc_count_ = 0;
        std::vector<SlamLiveOverlayData::LoopClosureCue> loop_cues_;
        std::vector<glm::vec3> trajectory_glide_from_;
        double trajectory_glide_start_sec_ = -10.0;
        double trajectory_glide_dur_sec_ = 0.65;
        bool trajectory_glide_active_ = false;
        std::unordered_map<int, std::unordered_map<uint64_t, uint8_t>> worker_pose_trouble_flags_;
        uint64_t pose_trouble_revision_ = 0;
        std::vector<std::pair<double, size_t>> trajectory_time_index_;
        bool trajectory_time_ordered_ = true;
        bool trajectory_time_by_pose_ = true;
        uint64_t trajectory_decimation_builds_ = 0;
        struct TrajectoryOverlayCache {
            bool valid = false;
            uint64_t trajectory_generation = UINT64_MAX;
            size_t trajectory_pose_count = 0;
            SlamCameraColorMode color_mode = SlamCameraColorMode::Default;
            bool merge_color_active = false;
            uint64_t trouble_revision = UINT64_MAX;
            int frame_id = -1;
            uint64_t group_hash = 0;
            struct SegmentSpec {
                std::vector<size_t> pose_indices;
                std::vector<uint8_t> vertex_trouble;
                std::vector<uint8_t> edge_trouble;
                int color_bucket = -1;
                bool is_gap_bridge = false;
            };
            std::vector<SegmentSpec> segments;
            size_t total_vertices = 0;
            bool built_while_running = false;
            void invalidate() {
                valid = false;
                segments.clear();
                total_vertices = 0;
                built_while_running = false;
            }
        };
        TrajectoryOverlayCache trajectory_overlay_cache_;
        std::optional<double> timeline_hover_time_;
        std::optional<std::pair<double, double>> hovered_loop_arc_;
        std::optional<int> hovered_legend_bucket_;

        // Parallel submap frame tracking, camera pose easing, transition fade, and merge reveal.
        bool has_published_frame_id_ = false;
        bool last_parallel_submap_active_ = false;
        int last_published_frame_id_ = -1;
        double submap_transition_start_sec_ = -10.0;
        double submap_transition_dur_sec_ = 0.20;
        double merge_reveal_start_sec_ = -10.0;
        double merge_reveal_dur_sec_ = 2.4;
        struct LivePoseEase {
            glm::vec3 from_pos{0.0f};
            glm::quat from_rot{1.0f, 0.0f, 0.0f, 0.0f};
            glm::vec3 to_pos{0.0f};
            glm::quat to_rot{1.0f, 0.0f, 0.0f, 0.0f};
            double start_sec = 0.0;
            double duration_sec = 0.34;
            double last_update_sec = 0.0;
            bool initialized = false;
            bool committed_final = false;
        };
        std::map<uint32_t, LivePoseEase> live_pose_ease_;

        glm::vec3 live_cam_pos_map_{0.0f};
        glm::vec3 live_cam_fwd_map_{0.0f, 0.0f, 1.0f};
        bool has_live_cam_map_ = false;
        std::vector<glm::vec3> cached_sparse_map_pts_;
        std::vector<float> cached_sparse_support_;
        std::optional<float> cached_sparse_span_;
        core::Tensor sparse_outlier_keep_;
        size_t sparse_centroid_count_ = 0;
        core::Tensor cached_sparse_source_;
        core::Tensor cached_sparse_tracks_source_;
        core::Tensor cached_sparse_parallax_source_;
        core::Tensor sparse_points_gpu_cache_;
        const void* sparse_points_gpu_key_ = nullptr;
        size_t sparse_points_gpu_count_ = 0;
        core::Tensor sparse_colors_gpu_cache_;
        const void* sparse_colors_gpu_key_ = nullptr;
        size_t sparse_colors_gpu_count_ = 0;
        std::unordered_set<uint64_t> prev_selected_landmark_keys_;
        std::unordered_set<uint64_t> prev_selected_ray_keys_;

        // Immutable snapshot sources matching currently published dense surface.
        core::Tensor depth_source_;
        core::Tensor depth_colors_source_;
        core::Tensor depth_normals_source_;
        // Cached CUDA mirrors for CPU-backed dense snapshots so wavefront ticks avoid re-uploading.
        core::Tensor depth_source_gpu_cache_;
        const void* depth_source_gpu_key_ = nullptr;
        size_t depth_source_gpu_count_ = 0;
        core::Tensor depth_colors_gpu_cache_;
        const void* depth_colors_gpu_key_ = nullptr;
        size_t depth_colors_gpu_count_ = 0;
        core::Tensor depth_normals_gpu_cache_;
        const void* depth_normals_gpu_key_ = nullptr;
        size_t depth_normals_gpu_count_ = 0;

        const core::Tensor& cachedGpuTensor(const core::Tensor& src,
                                            core::Tensor& cache,
                                            const void*& cached_key,
                                            size_t& cached_count) {
            if (!src.is_valid() || src.device() == core::Device::CUDA) {
                return src;
            }
            const void* const key = src.data_ptr();
            const size_t count = src.numel();
            if (!cache.is_valid() || cached_key != key || cached_count != count) {
                cache = src.to(core::Device::CUDA);
                cached_key = key;
                cached_count = count;
            }
            return cache;
        }

        core::Tensor point_source_;
        core::Tensor point_colors_source_;
        core::Tensor sparse_filtered_colors_source_;

        // Resident GPU display storage (lossless; never modifies depth_source_).
        core::Tensor depth_display_points_storage_;
        core::Tensor depth_display_colors_storage_;
        core::Tensor depth_birth_times_storage_;

        core::TensorVoxelOccupancy dense_occupancy_;
        bool dense_has_points_ = false;
        bool dense_occupancy_dirty_ = false;
        float dense_cell_inv_ = 0.0f;
        uint64_t dense_cells_revision_ = 0;
        uint64_t sparse_dense_cells_revision_ = UINT64_MAX;
        uint64_t next_sparse_cloud_revision_ = 1;
        size_t dense_grid_point_count_ = 0;
        // Shared immutable history lets live snapshots extend the cached trajectory in place.
        std::weak_ptr<const slam::RevisionedBuffer<slam::TrackedCameraPose>> last_traj_history_;
        size_t last_traj_history_size_ = 0;
        size_t last_traj_tail_size_ = 0;
        uint64_t last_traj_tail_pose_rev_ = UINT64_MAX;
        int last_traj_frame_id_ = std::numeric_limits<int>::min();
        bool trouble_prefix_known_ = false;
        std::shared_ptr<const slam::Snapshot> displayed_bulk_;
        uint64_t held_bulk_updates_ = 0;
        uint64_t displayed_map_version_ = 0;
        uint64_t displayed_surface_revision_ = 0;
        uint64_t displayed_surface_map_version_ = 0;
        uint64_t displayed_surface_warp_epoch_ = 0;
        uint64_t displayed_surface_completed_ns_ = 0;
        bool record_presentations_ = false;
        Publication publication_;
        std::vector<Publication> publications_;
        std::map<uint32_t, core::Uuid> camera_nodes_;
        std::map<uint32_t, core::Uuid> proposed_camera_nodes_;
        std::map<uint32_t, uint32_t> proposed_camera_clip_indices_;
        uint64_t proposed_cameras_snapshot_rev_ = UINT64_MAX;
        bool proposed_cameras_all_materialized_ = false;
        bool proposed_cameras_deferred_ = false;
        bool deferred_proposed_from_session_ = false;
        std::shared_ptr<const slam::Snapshot> deferred_proposed_snapshot_;
        std::optional<std::vector<uint32_t>> deferred_proposed_selected_ids_;
        bool started_ = false;
        bool finalized_ = false;
        std::string name_;
        uint64_t status_session_id_ = 0;
        uint64_t status_published_revision_ = UINT64_MAX;
        bool status_published_ = false;
        bool status_root_published_ = false;
        bool status_was_running_unpaused_ = false;
        int64_t status_last_wall_ns_ = 0;
        float status_elapsed_s_ = 0.0f;
        float status_progress_max_ = 0.0f;
        bool status_tracking_started_ = false;
        float status_tracking_start_elapsed_s_ = 0.0f;
        float status_tracking_start_ratio_ = 0.0f;

        explicit Impl(bool record_presentations) : record_presentations_(record_presentations) {}

        ~Impl() {
            clearSlamLiveOverlayData(this);
            clearSlamProgressState(this);
        }

        void publishStatusBarProgress(const slam::Snapshot& latest, const core::Scene* scene) {
            if (started_ && (!scene || scene != scene_ || !scene->getNodeByUuid(root_))) {
                clearSlamProgressState(this);
                return;
            }

            const auto phase = toSlamStatusPhase(latest.phase, latest.running);
            if (!status_published_ && !latest.running && phase == AppStore::SlamStatusPhase::Idle)
                return;

            const bool has_root = started_ && !root_.is_nil();
            if (status_published_ && latest.revision == status_published_revision_ &&
                has_root == status_root_published_) {
                return;
            }

            if (status_session_id_ == 0)
                status_session_id_ = nextSlamStatusSessionId();

            const int64_t now_ns = steadyClockNs();
            if (status_was_running_unpaused_ && status_last_wall_ns_ > 0 && now_ns > status_last_wall_ns_) {
                status_elapsed_s_ += static_cast<float>(now_ns - status_last_wall_ns_) * 1e-9f;
            }
            status_last_wall_ns_ = now_ns;
            status_was_running_unpaused_ = latest.running && !latest.paused;

            const auto est = gui::computeSlamProgress(
                phase, latest.startup_progress, latest.timestamp, latest.duration,
                latest.progress_start_time, latest.progress_end_time,
                latest.frames, latest.depth_views, latest.depth_total,
                status_progress_max_);
            status_progress_max_ = est.progress;

            if (phase == AppStore::SlamStatusPhase::Tracking && latest.frames > 0 && !status_tracking_started_) {
                status_tracking_started_ = true;
                status_tracking_start_elapsed_s_ = status_elapsed_s_;
                status_tracking_start_ratio_ = est.track_ratio;
            }

            const float eta_s = gui::computeSlamEtaSeconds(
                phase, latest.running, est.track_ratio, status_elapsed_s_,
                status_tracking_start_elapsed_s_, status_tracking_start_ratio_);

            AppStore::SlamProgressState state;
            state.active = true;
            state.running = latest.running;
            state.paused = latest.paused;
            state.phase = phase;
            state.state_label = latest.state;
            state.root_uuid = has_root ? root_.to_string() : std::string{};
            state.progress = est.progress;
            state.frames = latest.frames;
            state.tracked_frames = latest.tracked_frames;
            state.keyframes = latest.keyframes;
            state.map_points = std::max(latest.depth_point_count, latest.map_points);
            state.loop_closures = latest.loop_closures;
            state.active_video_index = latest.active_video_index;
            state.video_count = std::max<size_t>(1, latest.video_count);
            state.timestamp = latest.timestamp;
            state.duration = latest.duration;
            state.reprojection_median_px = latest.reprojection_median_px;
            state.lidar_rmse_m = latest.lidar_rmse_m;
            state.elapsed_seconds = status_elapsed_s_;
            state.estimated_remaining_seconds = eta_s;
            state.slam_fps = static_cast<float>(latest.throughput.fps);
            state.slam_realtime_factor = static_cast<float>(latest.throughput.realtime_factor);
            state.slam_avg_realtime_factor = static_cast<float>(latest.throughput.avg_realtime_factor);
            state.slam_elapsed_sec = static_cast<float>(latest.throughput.active_elapsed_sec);
            state.slam_stage_eta_sec = static_cast<float>(latest.throughput.stage_eta_sec);
            state.updated_at_ns = now_ns;
            state.session_id = status_session_id_;

            status_published_ = true;
            status_published_revision_ = latest.revision;
            status_root_published_ = has_root;
            setSlamProgressState(this, std::move(state));
        }

        float elapsedSec() const {
            return static_cast<float>(steadyClockSec() - start_sec_);
        }

        bool usesProcessedDisplayBuffer() const {
            return color_mode_ != SlamColorMode::RawRgb || ceiling_cut_active_ || depth_loop_dimmed_;
        }

        SlamSurfaceDisplayParams makeDisplayParams(size_t begin, size_t end, float now_sec,
                                                   bool allow_scan_wave = true,
                                                   float surface_dim = 0.0f,
                                                   bool write_positions = true) const {
            const glm::vec3 up = gravityUpInMap(published_alignment_);
            const glm::vec3 light = keyLightDirInMap(published_alignment_);
            SlamSurfaceDisplayParams params{};
            params.begin = begin;
            params.end = end;
            params.up_vec = {up.x, up.y, up.z};
            params.light_dir = {light.x, light.y, light.z};
            params.now_sec = now_sec;
            params.wave_duration_sec = 1.55f;
            params.wave_peak_intensity = wave_peak_intensity_;
            params.surface_dim = surface_dim;
            params.write_positions = write_positions;
            params.scan_wave_enabled =
                allow_scan_wave && surface_dim <= 1e-4f &&
                (color_mode_ == SlamColorMode::LiveRgb) && visual_options_.scan_wavefront;
            params.ceiling_cut_enabled = write_positions && ceiling_cut_active_;
            params.ceiling_cut_dh = ceiling_cut_dh_;
            params.ceiling_soft_dh = ceiling_soft_dh_;
            params.ceiling_normal_cos = -0.50f;
            params.color_mode = color_mode_;
            params.lidar_h_lo = lidar_h_lo_;
            params.lidar_h_hi = lidar_h_hi_;
            params.anchor_count = write_positions ? ceiling_anchor_count_ : 0u;
            params.anchors = ceiling_anchors_;
            return params;
        }

        bool runSurfaceDisplayKernel(const core::Tensor& src_pts_gpu,
                                     const core::Tensor& src_cols_gpu,
                                     const core::Tensor& src_nrms_gpu,
                                     size_t begin, size_t end, float now_sec,
                                     bool allow_scan_wave = true,
                                     float surface_dim = 0.0f,
                                     bool write_positions = true) {
            if (end <= begin)
                return true;
            if (!isValidFloat32Vec3(src_cols_gpu, end) ||
                !isValidFloat32Vec3(depth_display_colors_storage_, end)) {
                LOG_ERROR("SlamScenePublisher: invalid dense color buffer for display kernel (end={})", end);
                return false;
            }
            const bool need_pts = write_positions || (color_mode_ == SlamColorMode::LidarHeight);
            if (need_pts && !isValidFloat32Vec3(src_pts_gpu, end)) {
                LOG_ERROR("SlamScenePublisher: invalid dense position buffer for display kernel (end={})", end);
                return false;
            }
            if (write_positions && !isValidFloat32Vec3(depth_display_points_storage_, end)) {
                LOG_ERROR("SlamScenePublisher: invalid display position storage (end={})", end);
                return false;
            }
            const auto pts_c = need_pts ? src_pts_gpu.contiguous() : core::Tensor{};
            const auto cols_c = src_cols_gpu.contiguous();
            const bool valid_nrms = isValidFloat32Vec3(src_nrms_gpu, end);
            const auto nrms_c = valid_nrms ? src_nrms_gpu.contiguous() : core::Tensor{};
            const float* birth_ptr =
                (allow_scan_wave && surface_dim <= 1e-4f && depth_birth_times_storage_.is_valid() &&
                 depth_birth_times_storage_.dtype() == core::DataType::Float32 &&
                 depth_birth_times_storage_.shape()[0] >= end)
                    ? depth_birth_times_storage_.ptr<float>()
                    : nullptr;
            const auto params = makeDisplayParams(begin, end, now_sec, allow_scan_wave, surface_dim, write_positions);
            const cudaStream_t stream = need_pts ? pts_c.stream() : cols_c.stream();
            if (write_positions) {
                depth_display_points_storage_.sync_to_stream(stream);
                depth_display_points_storage_.record_stream(stream);
                depth_display_points_storage_.set_stream(stream);
            }
            depth_display_colors_storage_.sync_to_stream(stream);
            depth_display_colors_storage_.record_stream(stream);
            depth_display_colors_storage_.set_stream(stream);
            const cudaError_t err = launchSlamLiveSurfaceDisplay(
                need_pts ? pts_c.ptr<float>() : nullptr,
                cols_c.ptr<float>(),
                valid_nrms ? nrms_c.ptr<float>() : nullptr,
                birth_ptr,
                write_positions ? depth_display_points_storage_.ptr<float>() : nullptr,
                depth_display_colors_storage_.ptr<float>(),
                params,
                stream);
            if (err != cudaSuccess) {
                LOG_ERROR("SlamScenePublisher: launchSlamLiveSurfaceDisplay failed: {}", cudaGetErrorString(err));
                return false;
            }
            return true;
        }

        void applyLiveCloudColors(const bool reevaluate_cutaway = true) {
            auto* app_scene = python::get_application_scene();
            auto* scene = app_scene ? app_scene : scene_;
            if (!started_ || !scene || scene != scene_)
                return;
            bool mutated = false;
            auto* depth_node = scene->getNodeByUuid(depth_);
            auto* pts_node = scene->getNodeByUuid(points_);

            if (color_mode_ == SlamColorMode::LidarHeight) {
                lidar_bounds_valid_ = false;
            }

            const size_t depth_n = safeFloat32Vec3Rows(depth_source_);
            if (depth_node && depth_node->point_cloud && depth_n > 0 &&
                hasExactFloat32Vec3(depth_colors_source_, depth_n)) {
                const size_t n = depth_n;
                const auto& src_pts_gpu = cachedGpuTensor(
                    depth_source_, depth_source_gpu_cache_, depth_source_gpu_key_, depth_source_gpu_count_);
                const auto& src_cols_gpu = cachedGpuTensor(
                    depth_colors_source_, depth_colors_gpu_cache_, depth_colors_gpu_key_, depth_colors_gpu_count_);
                const core::Tensor src_nrms_gpu =
                    hasExactFloat32Vec3(depth_normals_source_, n)
                        ? cachedGpuTensor(depth_normals_source_, depth_normals_gpu_cache_,
                                          depth_normals_gpu_key_, depth_normals_gpu_count_)
                        : core::Tensor{};

                const bool prev_ceiling_cut = ceiling_cut_active_;
                if (cutaway_mode_ == SlamCutawayMode::Off ||
                    (cutaway_mode_ == SlamCutawayMode::Auto && finalized_)) {
                    ceiling_cut_active_ = false;
                } else if (reevaluate_cutaway) {
                    const glm::vec3 up = gravityUpInMap(published_alignment_);
                    ceiling_anchor_count_ = sampleCeilingAnchors(trajectory_poses_, up, ceiling_anchors_);
                    const auto analysis = analyzeIndoorCeiling(
                        src_pts_gpu, src_nrms_gpu, up, ceiling_anchors_, ceiling_anchor_count_, ceiling_cut_active_);
                    if (analysis.h_cam > 0.0f)
                        scene_h_cam_ = analysis.h_cam;
                    if (cutaway_mode_ == SlamCutawayMode::On) {
                        ceiling_cut_active_ = ceiling_anchor_count_ > 0;
                        if (analysis.detected) {
                            ceiling_cut_dh_ = analysis.cut_dh;
                            ceiling_soft_dh_ = analysis.soft_dh;
                        } else {
                            ceiling_cut_dh_ = 0.55f * scene_h_cam_;
                            ceiling_soft_dh_ = 0.38f * scene_h_cam_;
                        }
                    } else {
                        ceiling_cut_active_ = analysis.detected;
                        if (analysis.detected) {
                            ceiling_cut_dh_ = analysis.cut_dh;
                            ceiling_soft_dh_ = analysis.soft_dh;
                        }
                    }
                }
                const bool cutaway_toggled = prev_ceiling_cut != ceiling_cut_active_;

                if (color_mode_ == SlamColorMode::LidarHeight) {
                    computeLidarBounds(src_pts_gpu, published_alignment_, trajectory_poses_, lidar_h_lo_, lidar_h_hi_);
                    lidar_bounds_valid_ = true;
                    last_lidar_bounds_sec_ = steadyClockSec();
                    lidar_bounds_point_count_ = n;
                }

                bool depth_updated = false;
                bool positions_rewritten = true;
                if (usesProcessedDisplayBuffer()) {
                    const cudaStream_t stream = src_pts_gpu.stream();
                    const bool reuse_existing_positions =
                        !cutaway_toggled && !reevaluate_cutaway &&
                        isValidFloat32Vec3(depth_display_points_storage_, n) &&
                        depth_node->point_cloud->means.is_valid() &&
                        depth_node->point_cloud->means.data_ptr() == depth_display_points_storage_.data_ptr() &&
                        depth_node->point_cloud->means.shape()[0] == n;
                    positions_rewritten = !reuse_existing_positions;
                    if (positions_rewritten)
                        ensureVec3Capacity(depth_display_points_storage_, n, 0, stream);
                    ensureVec3Capacity(depth_display_colors_storage_, n, 0, stream);
                    if (color_mode_ == SlamColorMode::LiveRgb) {
                        // Ensure birth times are settled (-1000s) when re-entering LiveRgb so points
                        // grown under LidarHeight/RawRgb never read uninitialized GPU memory.
                        ensureScalarCapacity(depth_birth_times_storage_, n, 0, stream);
                        depth_birth_times_storage_.slice(0, 0, n).fill_(-1000.0f);
                        wave_cohorts_.clear();
                        wave_active_begin_ = n;
                        wave_active_until_sec_ = 0.0;
                        wave_needs_settle_pass_ = false;
                        wave_needs_settle_on_show_ = false;
                    }
                    if (runSurfaceDisplayKernel(src_pts_gpu, src_cols_gpu, src_nrms_gpu, 0, n, elapsedSec(),
                                                !finalized_ && !depth_loop_dimmed_,
                                                depth_loop_dimmed_ ? 0.55f : 0.0f,
                                                positions_rewritten)) {
                        if (positions_rewritten) {
                            depth_node->point_cloud->means =
                                residentPrefix(depth_display_points_storage_, n, "slam.display_points");
                        }
                        depth_node->point_cloud->colors =
                            residentPrefix(depth_display_colors_storage_, n, "slam.display_colors");
                        depth_updated = true;
                    }
                } else {
                    depth_node->point_cloud->means = src_pts_gpu;
                    depth_node->point_cloud->colors = src_cols_gpu;
                    depth_updated = true;
                }
                if (depth_updated) {
                    if (positions_rewritten) {
                        depth_node->point_cloud->recordRenderDirtyRange(
                            depth_node->point_cloud->render_cache_revision + 1, 0);
                    } else {
                        depth_node->point_cloud->recordRenderColorDirtyRange(
                            depth_node->point_cloud->render_cache_revision + 1, 0);
                    }
                    depth_node->payload_diverged = true;
                    mutated = true;
                    if (cutaway_toggled) {
                        sparse_dense_cells_revision_ = UINT64_MAX;
                        point_source_ = core::Tensor{};
                    }
                }
            }

            if (pts_node && pts_node->point_cloud && pts_node->point_cloud->means.is_valid() &&
                pts_node->point_cloud->means.shape()[0] > 0) {
                if (color_mode_ == SlamColorMode::LidarHeight) {
                    pts_node->point_cloud->colors = buildLidarHeightColors(
                        pts_node->point_cloud->means, published_alignment_, trajectory_poses_,
                        lidar_h_lo_, lidar_h_hi_, !lidar_bounds_valid_);
                    lidar_bounds_valid_ = true;
                    pts_node->point_cloud->recordRenderDirtyRange(
                        pts_node->point_cloud->render_cache_revision + 1, 0);
                    pts_node->payload_diverged = true;
                    mutated = true;
                } else {
                    const auto& sparse_rgb = sparse_filtered_colors_source_.is_valid()
                                                 ? sparse_filtered_colors_source_
                                                 : point_colors_source_;
                    if (sparse_rgb.is_valid() &&
                        sparse_rgb.shape()[0] == pts_node->point_cloud->means.shape()[0]) {
                        pts_node->point_cloud->colors =
                            sparse_rgb.device() == core::Device::CUDA
                                ? sparse_rgb
                                : sparse_rgb.to(core::Device::CUDA);
                        pts_node->point_cloud->recordRenderDirtyRange(
                            pts_node->point_cloud->render_cache_revision + 1, 0);
                        pts_node->payload_diverged = true;
                        mutated = true;
                    } else {
                        point_source_ = core::Tensor{};
                    }
                }
            }

            display_visuals_applied_ = true;
            if (mutated) {
                scene->setPointCloudModified(true);
                scene->notifyMutation(core::Scene::MutationType::MODEL_CHANGED, true);
                if (reevaluate_cutaway && sparse_dense_cells_revision_ == UINT64_MAX && displayed_bulk_) {
                    revision_ = UINT64_MAX;
                    publishSnapshot(displayed_bulk_, scene, false);
                }
                if (app_scene)
                    python::request_redraw();
            }
        }

        // Returns -1 for Default (no override), -2 for reserved Ungrouped color in ByGroup mode,
        // or >= 0 for a palette index.
        [[nodiscard]] int colorBucketForClip(const uint32_t clip_index, const slam::Snapshot* latest) const {
            if (camera_color_mode_ == SlamCameraColorMode::Default)
                return -1;
            if (camera_color_mode_ == SlamCameraColorMode::ByGroup) {
                if (latest && clip_index < latest->clip_take_group_indices.size() &&
                    latest->clip_take_group_indices[clip_index] >= 0) {
                    return latest->clip_take_group_indices[clip_index];
                }
                return -2;
            }
            return static_cast<int>(clip_index);
        }

        [[nodiscard]] static std::optional<glm::vec3> colorForBucket(const int bucket) {
            if (bucket == -1)
                return std::nullopt;
            if (bucket == -2)
                return kUngroupedClipColor;
            return clipGroupPaletteColor(static_cast<size_t>(bucket));
        }

        void applyProposedCameraStyles(core::Scene* scene, const slam::Snapshot* latest) {
            if (!scene || proposed_camera_nodes_.empty())
                return;
            for (const auto& [cam_id, cam_uuid] : proposed_camera_nodes_) {
                auto* cam_node = scene->getNodeByUuid(cam_uuid);
                if (!cam_node || !cam_node->camera)
                    continue;
                const auto cit = proposed_camera_clip_indices_.find(cam_id);
                const uint32_t clip_idx = cit != proposed_camera_clip_indices_.end() ? cit->second : 0u;
                const int bucket = colorBucketForClip(clip_idx, latest);
                const auto col = colorForBucket(bucket);
                if (col) {
                    float scale = 1.0f;
                    float alpha = 1.0f;
                    if (hovered_legend_bucket_.has_value()) {
                        if (bucket == *hovered_legend_bucket_) {
                            scale = 1.25f;
                            alpha = 1.0f;
                        } else {
                            scale = 0.85f;
                            alpha = 0.22f;
                        }
                    }
                    setCameraFrustumStyle(
                        cam_node->camera,
                        {.scale = scale, .color = glm::vec4(*col, alpha), .always_visible = false});
                } else {
                    setCameraFrustumStyle(cam_node->camera, {});
                }
            }
        }

        [[nodiscard]] float trajectoryGlideEase(const double now_s) const noexcept {
            if (!trajectory_glide_active_ || trajectory_glide_from_.empty() || trajectory_glide_dur_sec_ <= 1e-4)
                return 1.0f;
            const float u = static_cast<float>(
                std::clamp((now_s - trajectory_glide_start_sec_) / trajectory_glide_dur_sec_, 0.0, 1.0));
            return 1.0f - (1.0f - u) * (1.0f - u) * (1.0f - u);
        }

        [[nodiscard]] glm::vec3 evalTrajectoryPosePosition(const size_t idx, const float glide_ease) const noexcept {
            const glm::vec3 dst(trajectory_poses_[idx].center);
            if (glide_ease < 0.9999f && idx < trajectory_glide_from_.size())
                return glm::mix(trajectory_glide_from_[idx], dst, glide_ease);
            return dst;
        }

        void computeCurrentTrajectoryPositions(const double now_s, std::vector<glm::vec3>& out) const {
            out.resize(trajectory_poses_.size());
            const float ease = trajectoryGlideEase(now_s);
            for (size_t i = 0; i < trajectory_poses_.size(); ++i)
                out[i] = evalTrajectoryPosePosition(i, ease);
        }

        void updateTrajectoryTimeIndex(size_t begin) {
            // After sorting clip-local timestamps, index offsets may no longer be pose offsets.
            if (begin < trajectory_time_index_.size() && !trajectory_time_by_pose_)
                begin = 0;
            trajectory_time_index_.resize(begin);
            if (begin == 0) {
                trajectory_time_ordered_ = true;
                trajectory_time_by_pose_ = true;
            }
            for (size_t i = begin; i < trajectory_poses_.size(); ++i) {
                const double timestamp = trajectory_poses_[i].timestamp;
                if (!trajectory_time_index_.empty() && timestamp < trajectory_time_index_.back().first)
                    trajectory_time_ordered_ = false;
                trajectory_time_index_.emplace_back(timestamp, i);
            }
        }

        const auto* sortedTrajectoryTimeIndex() {
            // Clip-local times can restart. Defer sorting until a hover or loop cue needs it.
            if (!trajectory_time_ordered_) {
                trajectory_time_by_pose_ = false;
                std::stable_sort(trajectory_time_index_.begin(), trajectory_time_index_.end(),
                                 [](const auto& a, const auto& b) { return a.first < b.first; });
                trajectory_time_ordered_ = true;
            }
            return &trajectory_time_index_;
        }

        [[nodiscard]] static uint64_t hashClipGroups(const slam::Snapshot* latest) noexcept {
            if (!latest || latest->clip_take_group_indices.empty())
                return 0;
            uint64_t h = 14695981039346656037ULL;
            for (const int g : latest->clip_take_group_indices) {
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(g));
                h *= 1099511628211ULL;
            }
            return h;
        }

        void rewindTrajectoryOverlay(const size_t first_diff) {
            auto& cache = trajectory_overlay_cache_;
            if (!cache.valid || first_diff >= cache.trajectory_pose_count)
                return;
            // A dropped singleton or trailing stationary sample may have folded
            // trouble into the previous edge. Reconstruct that edge in a full pass.
            if (cache.segments.empty() || cache.segments.back().is_gap_bridge ||
                cache.segments.back().pose_indices.empty() ||
                cache.segments.back().pose_indices.back() + 1 != cache.trajectory_pose_count) {
                cache.invalidate();
                return;
            }
            auto& tail = cache.segments.back();
            const auto cut = std::lower_bound(tail.pose_indices.begin(), tail.pose_indices.end(), first_diff);
            const size_t kept = static_cast<size_t>(cut - tail.pose_indices.begin());
            if (kept == 0) {
                cache.invalidate();
                return;
            }
            cache.total_vertices -= tail.pose_indices.size() - kept;
            tail.pose_indices.resize(kept);
            tail.vertex_trouble.resize(kept);
            tail.edge_trouble.resize(kept - 1);
            // The anchor may carry a flag folded in from a now-replaced duplicate.
            if (tail.vertex_trouble.back()) {
                const auto worker = worker_pose_trouble_flags_.find(cache.frame_id);
                tail.vertex_trouble.back() = 0;
                if (worker != worker_pose_trouble_flags_.end()) {
                    const auto flag = worker->second.find(poseKey(trajectory_poses_[tail.pose_indices.back()]));
                    if (flag != worker->second.end())
                        tail.vertex_trouble.back() = flag->second;
                }
            }
            // Replay skipped samples after the anchor as well, including their trouble flags.
            cache.trajectory_pose_count = tail.pose_indices.back() + 1;
        }

        void ensureTrajectoryOverlayCache(const slam::Snapshot* latest, const bool merge_color_active) {
            const int frame_id = (latest && latest->parallel_submap_active) ? latest->followed_submap_index : -1;
            const uint64_t group_hash = hashClipGroups(latest);
            const bool is_running = latest && latest->running;
            auto& cache = trajectory_overlay_cache_;
            const bool metadata_matches =
                cache.valid &&
                cache.trajectory_generation == trajectory_publication_.generation &&
                cache.color_mode == camera_color_mode_ &&
                cache.merge_color_active == merge_color_active &&
                cache.trouble_revision == pose_trouble_revision_ &&
                cache.frame_id == frame_id &&
                cache.group_hash == group_hash;
            if (metadata_matches &&
                cache.trajectory_pose_count == trajectory_poses_.size() &&
                !(cache.built_while_running && !is_running)) {
                return;
            }

            constexpr size_t kTrajectoryBudget = 900;
            constexpr size_t kLiveDecimateBudget = 704;

            // O(1) incremental live-tail append onto the existing ribbon while headroom remains
            // under kTrajectoryBudget, avoiding 30 Hz O(N) global decimation on long recordings.
            if (is_running && metadata_matches && cache.built_while_running &&
                !cache.segments.empty() && !cache.segments.back().is_gap_bridge &&
                !cache.segments.back().pose_indices.empty() &&
                cache.segments.back().pose_indices.back() + 1 == cache.trajectory_pose_count &&
                trajectory_poses_.size() > cache.trajectory_pose_count) {
                const size_t prev_count = cache.trajectory_pose_count;
                const size_t new_count = trajectory_poses_.size() - prev_count;
                if (cache.total_vertices + new_count <= kTrajectoryBudget) {
                    auto& tail_seg = cache.segments.back();
                    const auto& last_pose = trajectory_poses_[tail_seg.pose_indices.back()];
                    bool can_append = true;
                    for (size_t i = prev_count; i < trajectory_poses_.size(); ++i) {
                        const auto& p = trajectory_poses_[i];
                        const glm::vec3 v(p.center);
                        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z) ||
                            p.starts_segment || p.source_video_index != last_pose.source_video_index) {
                            can_append = false;
                            break;
                        }
                        const int b = merge_color_active
                                          ? static_cast<int>(p.source_video_index)
                                          : colorBucketForClip(p.source_video_index, latest);
                        if (b != tail_seg.color_bucket) {
                            can_append = false;
                            break;
                        }
                    }
                    if (can_append) {
                        const auto trouble_it = worker_pose_trouble_flags_.find(frame_id);
                        const auto* trouble_map =
                            trouble_it != worker_pose_trouble_flags_.end() ? &trouble_it->second : nullptr;
                        for (size_t i = prev_count; i < trajectory_poses_.size(); ++i) {
                            const auto& p = trajectory_poses_[i];
                            const glm::vec3 v(p.center);
                            uint8_t tr = 0;
                            if (trouble_map) {
                                const auto tit = trouble_map->find(poseKey(p));
                                if (tit != trouble_map->end())
                                    tr = tit->second;
                            }
                            const glm::vec3 prev_v(trajectory_poses_[tail_seg.pose_indices.back()].center);
                            if (glm::length(v - prev_v) > 1e-4f) {
                                const uint8_t edge_tr =
                                    (tail_seg.vertex_trouble.back() != 0 || tr != 0) ? 1u : 0u;
                                tail_seg.pose_indices.push_back(i);
                                tail_seg.vertex_trouble.push_back(tr);
                                tail_seg.edge_trouble.push_back(edge_tr);
                                ++cache.total_vertices;
                            } else if (tr != 0) {
                                // A folded trouble flag belongs to the outgoing edge unless
                                // it trails the segment. Resolve that case in the full pass.
                                can_append = false;
                                break;
                            }
                        }
                        if (can_append && tail_seg.pose_indices.size() >= 2) {
                            cache.trajectory_pose_count = trajectory_poses_.size();
                            return;
                        }
                    }
                }
            }

            cache.segments.clear();
            cache.total_vertices = 0;
            cache.built_while_running = is_running;
            cache.valid = true;
            cache.trajectory_generation = trajectory_publication_.generation;
            cache.trajectory_pose_count = trajectory_poses_.size();
            cache.color_mode = camera_color_mode_;
            cache.merge_color_active = merge_color_active;
            cache.trouble_revision = pose_trouble_revision_;
            cache.frame_id = frame_id;
            cache.group_hash = group_hash;
            ++trajectory_decimation_builds_;

            if (trajectory_poses_.size() < 2)
                return;

            const auto trouble_it = worker_pose_trouble_flags_.find(frame_id);
            const auto* trouble_map = trouble_it != worker_pose_trouble_flags_.end() ? &trouble_it->second : nullptr;

            const size_t total = trajectory_poses_.size();
            std::vector<glm::vec3> valid_pts;
            std::vector<size_t> valid_orig;
            std::vector<int> valid_buckets;
            std::vector<uint8_t> valid_trouble;
            std::vector<uint8_t> valid_starts_seg;
            valid_pts.reserve(total);
            valid_orig.reserve(total);
            valid_buckets.reserve(total);
            valid_trouble.reserve(total);
            valid_starts_seg.reserve(total);

            bool pending_starts_seg = false;
            for (size_t i = 0; i < total; ++i) {
                const glm::vec3 v(trajectory_poses_[i].center);
                if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
                    if (trajectory_poses_[i].starts_segment)
                        pending_starts_seg = true;
                    continue;
                }
                valid_pts.push_back(v);
                valid_orig.push_back(i);
                const int b = merge_color_active
                                  ? static_cast<int>(trajectory_poses_[i].source_video_index)
                                  : colorBucketForClip(trajectory_poses_[i].source_video_index, latest);
                valid_buckets.push_back(b);
                uint8_t tr = 0;
                if (trouble_map) {
                    const auto tit = trouble_map->find(poseKey(trajectory_poses_[i]));
                    if (tit != trouble_map->end())
                        tr = tit->second;
                }
                valid_trouble.push_back(tr);
                valid_starts_seg.push_back((trajectory_poses_[i].starts_segment || pending_starts_seg) ? 1u : 0u);
                pending_starts_seg = false;
            }

            if (valid_pts.size() < 2)
                return;

            constexpr size_t kMinGeometryReserve = 225;                          // Guarantee >= 25% for geometry before any soft pins.
            constexpr size_t kHardOverflowGeoReserve = 100;                      // Even under >400 segments, preserve >= 100 geometry verts.
            constexpr size_t kMaxTroubleTransitionPins = kTrajectoryBudget / 16; // <= 56 transitions (<= 112 pins).

            // Partition into contiguous logical segments strictly at hard structural breaks first.
            // Segment identity is preserved independently of decimated indices so gaps can never be fused.
            struct RawSegment {
                size_t lo = 0; // inclusive index into valid_*
                size_t hi = 0; // inclusive index into valid_*
                int bucket = -1;
                bool preceded_by_gap = false;
                size_t gap_prev_orig = 0;
                double span_length = 0.0;
            };

            const size_t vn = valid_pts.size();
            std::vector<RawSegment> raw_segments;
            raw_segments.reserve(32);
            size_t seg_lo = 0;
            bool seg_preceded_by_gap = false;
            size_t seg_gap_prev_orig = 0;
            auto finalize_raw_seg = [&](const size_t lo, const size_t hi, const bool preceded_gap, const size_t gap_prev) {
                glm::dvec3 bmin(valid_pts[lo]);
                glm::dvec3 bmax(valid_pts[lo]);
                for (size_t j = lo + 1; j <= hi; ++j) {
                    const glm::dvec3 dp(valid_pts[j]);
                    bmin = glm::min(bmin, dp);
                    bmax = glm::max(bmax, dp);
                }
                raw_segments.push_back(RawSegment{
                    .lo = lo,
                    .hi = hi,
                    .bucket = valid_buckets[lo],
                    .preceded_by_gap = preceded_gap,
                    .gap_prev_orig = gap_prev,
                    .span_length = glm::length(bmax - bmin),
                });
            };

            for (size_t i = 1; i < vn; ++i) {
                const auto& cur_pose = trajectory_poses_[valid_orig[i]];
                const auto& prev_pose = trajectory_poses_[valid_orig[i - 1]];
                const bool clip_changed = cur_pose.source_video_index != prev_pose.source_video_index;
                const bool bucket_changed = valid_buckets[i] != valid_buckets[i - 1];
                const bool starts_seg = valid_starts_seg[i] != 0;
                if (starts_seg || clip_changed || bucket_changed) {
                    finalize_raw_seg(seg_lo, i - 1, seg_preceded_by_gap, seg_gap_prev_orig);
                    seg_lo = i;
                    seg_preceded_by_gap = starts_seg && !clip_changed;
                    seg_gap_prev_orig = valid_orig[i - 1];
                }
            }
            finalize_raw_seg(seg_lo, vn - 1, seg_preceded_by_gap, seg_gap_prev_orig);

            const auto pins_for_segment = [](const RawSegment& s) noexcept -> size_t {
                return (s.hi > s.lo) ? 2u : 1u;
            };

            size_t total_hard_pins = 0;
            for (const auto& s : raw_segments)
                total_hard_pins += pins_for_segment(s);

            // Decide which complete segments are retained. Only degrade by complete segments when hard
            // structural pins alone leave less than kHardOverflowGeoReserve for geometry.
            std::vector<uint8_t> seg_selected(raw_segments.size(), 1);
            size_t selected_hard_pins = total_hard_pins;
            constexpr size_t kMaxHardPinCap = kTrajectoryBudget - kHardOverflowGeoReserve;
            if (total_hard_pins > kMaxHardPinCap && raw_segments.size() > 2) {
                seg_selected.assign(raw_segments.size(), 0);
                selected_hard_pins = 0;

                auto try_select = [&](const size_t s_idx) {
                    if (seg_selected[s_idx])
                        return;
                    const size_t need = pins_for_segment(raw_segments[s_idx]);
                    if (selected_hard_pins + need <= kMaxHardPinCap) {
                        seg_selected[s_idx] = 1;
                        selected_hard_pins += need;
                    }
                };
                try_select(0);
                try_select(raw_segments.size() - 1);

                std::vector<size_t> order;
                order.reserve(raw_segments.size());
                for (size_t s = 0; s < raw_segments.size(); ++s) {
                    if (!seg_selected[s])
                        order.push_back(s);
                }
                std::stable_sort(order.begin(), order.end(), [&](const size_t a, const size_t b) {
                    const auto& sa = raw_segments[a];
                    const auto& sb = raw_segments[b];
                    const size_t ca = sa.hi - sa.lo + 1;
                    const size_t cb = sb.hi - sb.lo + 1;
                    if (sa.span_length != sb.span_length)
                        return sa.span_length > sb.span_length;
                    return ca > cb;
                });
                for (const size_t s : order)
                    try_select(s);
            }

            // Build the compacted vertex list strictly from selected segments, pinning every segment's endpoints.
            std::vector<glm::vec3> sub_pts;
            std::vector<size_t> sub_to_valid;
            std::vector<size_t> sub_seg_id;
            std::vector<uint8_t> sub_forced;
            sub_pts.reserve(vn);
            sub_to_valid.reserve(vn);
            sub_seg_id.reserve(vn);
            sub_forced.reserve(vn);

            for (size_t s = 0; s < raw_segments.size(); ++s) {
                if (!seg_selected[s])
                    continue;
                const auto& rs = raw_segments[s];
                for (size_t vi = rs.lo; vi <= rs.hi; ++vi) {
                    sub_pts.push_back(valid_pts[vi]);
                    sub_to_valid.push_back(vi);
                    sub_seg_id.push_back(s);
                    sub_forced.push_back((vi == rs.lo || vi == rs.hi) ? 1u : 0u);
                }
            }

            if (sub_pts.size() < 2)
                return;

            // Allocate soft trouble transition pins strictly from surplus headroom above kMinGeometryReserve,
            // so trouble transitions can never displace structural boundaries or starve smooth arcs.
            const size_t rem_after_hard =
                (kTrajectoryBudget > selected_hard_pins) ? (kTrajectoryBudget - selected_hard_pins) : 0u;
            const size_t soft_transition_cap =
                (rem_after_hard > kMinGeometryReserve)
                    ? std::min(kMaxTroubleTransitionPins, (rem_after_hard - kMinGeometryReserve) / 4)
                    : 0u;

            if (soft_transition_cap > 0) {
                std::vector<size_t> trouble_transitions;
                for (size_t si = 1; si < sub_pts.size(); ++si) {
                    if (sub_seg_id[si] != sub_seg_id[si - 1])
                        continue;
                    if (valid_trouble[sub_to_valid[si]] != valid_trouble[sub_to_valid[si - 1]])
                        trouble_transitions.push_back(si);
                }
                if (trouble_transitions.size() <= soft_transition_cap) {
                    for (const size_t si : trouble_transitions) {
                        sub_forced[si - 1] = 1;
                        sub_forced[si] = 1;
                    }
                } else {
                    for (size_t k = 0; k < soft_transition_cap; ++k) {
                        const size_t pos = ((2 * k + 1) * trouble_transitions.size()) / (2 * soft_transition_cap);
                        const size_t si = trouble_transitions[pos];
                        sub_forced[si - 1] = 1;
                        sub_forced[si] = 1;
                    }
                }
            }

            const size_t decimate_budget =
                (is_running && sub_pts.size() > kLiveDecimateBudget) ? kLiveDecimateBudget : kTrajectoryBudget;
            const auto kept_sub = decimateSlamTrajectoryIndices(sub_pts, sub_forced, decimate_budget);

            TrajectoryOverlayCache::SegmentSpec seg;
            uint8_t trailing_dup_trouble = 0;
            auto flush_seg = [&]() {
                if (trailing_dup_trouble != 0 && !seg.edge_trouble.empty())
                    seg.edge_trouble.back() = 1;
                trailing_dup_trouble = 0;
                if (seg.pose_indices.size() >= 2) {
                    cache.total_vertices += seg.pose_indices.size();
                    cache.segments.push_back(std::move(seg));
                }
                seg = TrajectoryOverlayCache::SegmentSpec{};
            };

            constexpr size_t kNoSeg = std::numeric_limits<size_t>::max();
            size_t cur_seg_id = kNoSeg;
            size_t prev_emitted_seg_id = kNoSeg;
            size_t last_emitted_vi = 0;
            size_t last_scanned_vi = 0;

            for (const size_t sub_i : kept_sub) {
                const size_t seg_id = sub_seg_id[sub_i];
                const size_t vi = sub_to_valid[sub_i];
                const size_t orig_idx = valid_orig[vi];

                if (seg_id != cur_seg_id) {
                    if (cur_seg_id != kNoSeg) {
                        flush_seg();
                        prev_emitted_seg_id = cur_seg_id;
                    }
                    cur_seg_id = seg_id;
                    const auto& rs = raw_segments[seg_id];
                    // Emit a gap bridge strictly between immediately consecutive retained segments.
                    if (prev_emitted_seg_id != kNoSeg &&
                        seg_id == prev_emitted_seg_id + 1 &&
                        rs.preceded_by_gap) {
                        TrajectoryOverlayCache::SegmentSpec gap;
                        gap.pose_indices = {rs.gap_prev_orig, valid_orig[rs.lo]};
                        gap.vertex_trouble = {0u, 0u};
                        gap.edge_trouble = {0u};
                        gap.color_bucket = rs.bucket;
                        gap.is_gap_bridge = true;
                        cache.total_vertices += gap.pose_indices.size();
                        cache.segments.push_back(std::move(gap));
                    }
                    seg.color_bucket = rs.bucket;
                    seg.pose_indices.push_back(orig_idx);
                    seg.vertex_trouble.push_back(valid_trouble[vi]);
                    last_emitted_vi = vi;
                    last_scanned_vi = vi;
                    trailing_dup_trouble = 0;
                    continue;
                }

                // Scan only newly traversed original indices (last_scanned_vi, vi] so total work stays O(N).
                uint8_t new_trouble = valid_trouble[vi];
                if (new_trouble == 0 && vi > last_scanned_vi + 1) {
                    for (size_t mid = last_scanned_vi + 1; mid < vi; ++mid) {
                        if (valid_trouble[mid] != 0) {
                            new_trouble = 1;
                            break;
                        }
                    }
                }
                last_scanned_vi = vi;

                if (glm::length(valid_pts[vi] - glm::vec3(trajectory_poses_[seg.pose_indices.back()].center)) > 1e-4f) {
                    // Edge covers the exact inclusive interval [last_emitted_vi, vi], including any
                    // stationary duplicates folded onto last_emitted_vi (captured in trailing_dup_trouble).
                    const uint8_t edge_troubled =
                        (valid_trouble[last_emitted_vi] != 0 || trailing_dup_trouble != 0 || new_trouble != 0) ? 1u : 0u;
                    seg.pose_indices.push_back(orig_idx);
                    seg.vertex_trouble.push_back(valid_trouble[vi]);
                    seg.edge_trouble.push_back(edge_troubled);
                    last_emitted_vi = vi;
                    trailing_dup_trouble = 0;
                } else if (new_trouble != 0) {
                    // Stationary duplicate at the current emitted vertex: preserve vertex trouble and
                    // defer edge attribution to the outgoing interval [last_emitted_vi, next_vi]
                    // (or to the final edge in flush_seg() if this duplicate trails the segment).
                    seg.vertex_trouble.back() = 1;
                    trailing_dup_trouble = 1;
                }
            }
            flush_seg();
        }

        static glm::mat4 poseMat4FromPosQuat(const glm::vec3& pos, const glm::quat& rot) {
            glm::mat4 world(glm::mat3_cast(glm::normalize(rot)));
            world[3] = glm::vec4(pos, 1.0f);
            return world;
        }

        void evaluatePoseEase(const LivePoseEase& ease, const double now_s, glm::vec3& out_pos, glm::quat& out_rot) const {
            if (!ease.initialized || ease.duration_sec <= 1e-4) {
                out_pos = ease.to_pos;
                out_rot = ease.to_rot;
                return;
            }
            const float u = static_cast<float>(std::clamp((now_s - ease.start_sec) / ease.duration_sec, 0.0, 1.0));
            const float t = 1.0f - (1.0f - u) * (1.0f - u);
            out_pos = glm::mix(ease.from_pos, ease.to_pos, t);
            glm::quat target = ease.to_rot;
            if (glm::dot(ease.from_rot, target) < 0.0f)
                target = -target;
            out_rot = glm::normalize(glm::slerp(ease.from_rot, target, t));
        }

        void publishOverlaySnapshot(core::Scene* scene, const slam::Snapshot* latest) {
            LOG_TIMER_THRESHOLD("slam.publish.overlay", 2.0);
            const auto* root = started_ && scene && scene == scene_ ? scene->getNodeByUuid(root_) : nullptr;
            if (!root || !visual_options_.show_overlays) {
                clearSlamLiveOverlayData(this);
                return;
            }

            const double now_s = steadyClockSec();
            const auto root_world = rendering::dataWorldTransformToVisualizerWorld(scene->getWorldTransform(root->id));
            const float world_scale = slamOverlayWorldScale(root_world);

            SlamLiveOverlayData overlay;
            overlay.active = true;
            overlay.running = latest ? latest->running : false;
            overlay.has_lidar = latest && latest->calibration_source.find("LiDAR") != std::string::npos;
            const bool effective_lost =
                latest && (latest->parallel_submap_active
                               ? (latest->followed_submap_state == "Lost" || latest->live_camera_is_ghost)
                               : (latest->state == "Lost" || latest->live_camera_is_ghost));
            overlay.tracking_lost = effective_lost;
            overlay.live_camera_ghost = latest && latest->live_camera_is_ghost;
            if (submap_transition_dur_sec_ > 1e-4 && now_s < submap_transition_start_sec_ + submap_transition_dur_sec_) {
                const float u = static_cast<float>(
                    std::clamp((now_s - submap_transition_start_sec_) / submap_transition_dur_sec_, 0.0, 1.0));
                overlay.transition_alpha = u * u * (3.0f - 2.0f * u);
            } else {
                overlay.transition_alpha = 1.0f;
            }
            overlay.root_uuid = root_;
            overlay.map_scale_unit = scene_h_cam_;
            overlay.scale_unit = std::max(0.15f, scene_h_cam_ * world_scale);
            overlay.options = visual_options_;
            overlay.hovered_legend_bucket = hovered_legend_bucket_;

            // 1. Live camera representations in visualizer world space (lens-accurate per lens).
            const bool need_frustums = visual_options_.show_camera_frustum || visual_options_.show_scan_beam ||
                                       visual_options_.show_active_landmarks || visual_options_.show_sighting_rays;
            const auto find_live_sample = [&](const uint32_t cam_id) -> const slam::CameraSample* {
                if (!latest)
                    return nullptr;
                for (auto it = latest->cameras.rbegin(); it != latest->cameras.rend(); ++it) {
                    if (it->id == cam_id)
                        return &(*it);
                }
                return nullptr;
            };
            std::array<bool, 2> lens_visible{};
            const auto push_live_frustum = [&](const uint32_t cam_id, const unsigned lens_index) {
                const auto* sample = find_live_sample(cam_id);
                if (!sample)
                    return;
                auto it = camera_nodes_.find(cam_id);
                if (it == camera_nodes_.end())
                    return;
                SlamLiveOverlayData::LiveFrustum fr;
                fr.camera_uuid = it->second;
                lens_visible[lens_index] = resolveSlamFrustumPose(*scene, fr);
                const auto resolved = resolveSlamSampleLens(sample, latest);
                fr.lens_index = lens_index;
                fr.model_type = resolved.model_type;
                if (resolved.spec.shape == core::CameraLensShape::Fisheye) {
                    fr.theta_x_rad = resolved.spec.theta_x;
                    fr.theta_y_rad = resolved.spec.theta_y;
                    fr.half_w_ratio = std::clamp(std::tan(std::min(fr.theta_x_rad, 1.25f)), 0.35f, 3.0f);
                    fr.half_h_ratio = std::clamp(std::tan(std::min(fr.theta_y_rad, 1.25f)), 0.25f, 3.0f);
                } else {
                    fr.half_w_ratio = std::clamp(resolved.spec.half_width, 0.25f, 1.6f);
                    fr.half_h_ratio = std::clamp(resolved.spec.half_height, 0.20f, 1.2f);
                }
                overlay.live_frustums.push_back(fr);
            };
            if (need_frustums) {
                push_live_frustum(UINT32_MAX, 0);
                push_live_frustum(UINT32_MAX - 1, 1);
            }

            const float glide_ease = trajectoryGlideEase(now_s);
            const auto pos_eval = [&](const size_t i) -> glm::vec3 {
                return evalTrajectoryPosePosition(i, glide_ease);
            };

            // 2. Cached endpoint- and corner-preserving trajectory ribbons (strictly <= 900 vertices),
            //    with trouble memory, tracking-gap dotted bridges, and smooth merge color reveal.
            float merge_color_blend = 0.0f;
            if (camera_color_mode_ == SlamCameraColorMode::Default && merge_reveal_dur_sec_ > 1e-4 &&
                now_s >= merge_reveal_start_sec_ && now_s < merge_reveal_start_sec_ + merge_reveal_dur_sec_) {
                const double elapsed = now_s - merge_reveal_start_sec_;
                const double hold_s = 0.9;
                if (elapsed <= hold_s) {
                    merge_color_blend = 1.0f;
                } else {
                    const float u = static_cast<float>(
                        std::clamp((elapsed - hold_s) / std::max(0.1, merge_reveal_dur_sec_ - hold_s), 0.0, 1.0));
                    merge_color_blend = 1.0f - (u * u * (3.0f - 2.0f * u));
                }
            }

            if (visual_options_.show_trajectory_ribbon && trajectory_poses_.size() >= 2) {
                const bool merge_color_active = merge_color_blend > 1e-3f;
                ensureTrajectoryOverlayCache(latest, merge_color_active);
                const float blend = merge_color_active ? merge_color_blend : 1.0f;
                overlay.trajectory_segments.reserve(trajectory_overlay_cache_.segments.size());
                overlay.trajectory_segment_colors.reserve(trajectory_overlay_cache_.segments.size());
                overlay.trajectory_segment_meta.reserve(trajectory_overlay_cache_.segments.size());
                overlay.trajectory_vertex_trouble.reserve(trajectory_overlay_cache_.segments.size());
                overlay.trajectory_edge_trouble.reserve(trajectory_overlay_cache_.segments.size());

                for (const auto& spec : trajectory_overlay_cache_.segments) {
                    if (spec.pose_indices.size() < 2)
                        continue;
                    if (spec.is_gap_bridge) {
                        const glm::vec3 p0 = pos_eval(spec.pose_indices.front());
                        const glm::vec3 p1 = pos_eval(spec.pose_indices.back());
                        if (glm::length(p1 - p0) <= 1e-4f)
                            continue;
                        const auto col = colorForBucket(spec.color_bucket);
                        overlay.trajectory_segments.push_back({p0, p1});
                        overlay.trajectory_segment_colors.push_back(col);
                        overlay.trajectory_segment_meta.push_back({
                            .color = col,
                            .color_bucket = spec.color_bucket,
                            .color_blend = blend,
                            .is_gap_bridge = true,
                        });
                        overlay.trajectory_vertex_trouble.push_back({0u, 0u});
                        overlay.trajectory_edge_trouble.push_back({0u});
                        continue;
                    }
                    std::vector<glm::vec3> pts;
                    pts.reserve(spec.pose_indices.size());
                    for (const size_t idx : spec.pose_indices)
                        pts.push_back(pos_eval(idx));
                    const auto col = colorForBucket(spec.color_bucket);
                    overlay.trajectory_segments.push_back(std::move(pts));
                    overlay.trajectory_segment_colors.push_back(col);
                    overlay.trajectory_segment_meta.push_back({
                        .color = col,
                        .color_bucket = spec.color_bucket,
                        .color_blend = blend,
                        .is_gap_bridge = false,
                    });
                    overlay.trajectory_vertex_trouble.push_back(spec.vertex_trouble);
                    overlay.trajectory_edge_trouble.push_back(spec.edge_trouble);
                }
            }

            // Timeline hover 3D marker ring along the active trajectory (O(log N) indexed lookup).
            if (timeline_hover_time_.has_value()) {
                overlay.timeline_hover_point = resolveTrajectoryPointAtTime(
                    trajectory_poses_,
                    sortedTrajectoryTimeIndex(),
                    pos_eval,
                    latest ? &latest->cameras : nullptr,
                    *timeline_hover_time_);
            }

            // 3. Truthful evidence-driven 3D landmarks + spatially distributed, temporally stable sighting rays.
            if ((visual_options_.show_active_landmarks || visual_options_.show_sighting_rays) &&
                overlay.running && !overlay.tracking_lost && !overlay.live_camera_ghost &&
                !overlay.live_frustums.empty()) {
                constexpr size_t kMaxActiveLandmarks = 120;
                constexpr size_t kMaxTrackedSightingRays = 10;
                constexpr size_t kMaxFallbackSightingRays = 24;
                constexpr int kSectorCount = 12;

                const float max_d = std::clamp(overlay.scale_unit * 8.5f, 2.5f, 45.0f);
                const float min_d = std::max(0.08f, overlay.scale_unit * 0.14f);
                const float max_d2 = max_d * max_d;
                const float min_d2 = min_d * min_d;

                struct CandidateLandmark {
                    glm::vec3 point{0.0f};
                    unsigned lens_index = 0;
                    float support = 0.75f;
                    uint64_t stable_key = 0;
                    int sector = 0;
                    bool tracked_association = false;
                    float score = 0.0f;
                };
                std::vector<CandidateLandmark> candidates;

                const auto find_frustum = [&](const unsigned lens_index) -> const SlamLiveOverlayData::LiveFrustum* {
                    for (const auto& fr : overlay.live_frustums) {
                        if (fr.lens_index == lens_index && lens_index < lens_visible.size() && lens_visible[lens_index])
                            return &fr;
                    }
                    return nullptr;
                };

                const auto sector_for_point = [&](const glm::vec3& pw, const SlamLiveOverlayData::LiveFrustum& fr) -> int {
                    const glm::vec3 d = pw - fr.center;
                    const float x = glm::dot(d, fr.right);
                    const float y = -glm::dot(d, fr.down);
                    const float ang = std::atan2(y, x); // [-pi, pi]
                    const int sec = static_cast<int>(std::floor(((ang + glm::pi<float>()) / (2.0f * glm::pi<float>())) * kSectorCount));
                    return std::clamp(sec, 0, kSectorCount - 1);
                };

                const auto point_in_frustum_fov = [&](const glm::vec3& pw, const SlamLiveOverlayData::LiveFrustum& fr,
                                                      float& out_fwd_cos) -> bool {
                    const glm::vec3 d = pw - fr.center;
                    const float d2 = glm::dot(d, d);
                    if (d2 < min_d2 || d2 > max_d2)
                        return false;
                    const float inv_len = 1.0f / std::sqrt(d2);
                    out_fwd_cos = glm::dot(d, fr.forward) * inv_len;
                    const auto shape = core::cameraLensShapeForModel(fr.model_type);
                    if (shape == core::CameraLensShape::Equirectangular)
                        return true;
                    if (shape == core::CameraLensShape::Fisheye) {
                        const float x = glm::dot(d, fr.right) * inv_len;
                        const float y = -glm::dot(d, fr.down) * inv_len;
                        const float theta = std::acos(std::clamp(out_fwd_cos, -1.0f, 1.0f));
                        const float phi = std::atan2(y, x);
                        const float tx = fr.theta_x_rad > 0.0f ? fr.theta_x_rad : 1.05f;
                        const float ty = fr.theta_y_rad > 0.0f ? fr.theta_y_rad : 1.05f;
                        const float limit = std::min(core::fisheyeRimTheta(phi, tx, ty) * 1.15f,
                                                     core::kFisheyeMaxHalfAngleRad);
                        return theta <= limit;
                    }
                    const float z = glm::dot(d, fr.forward);
                    if (z < min_d)
                        return false;
                    const float x = glm::dot(d, fr.right);
                    const float y = glm::dot(d, fr.down);
                    return std::abs(x) <= z * (fr.half_w_ratio * 1.45f) &&
                           std::abs(y) <= z * (fr.half_h_ratio * 1.35f);
                };

                bool used_tracked_associations = false;
                if (latest && !latest->active_tracked_landmarks.empty()) {
                    candidates.reserve(latest->active_tracked_landmarks.size());
                    for (const auto& lm : latest->active_tracked_landmarks) {
                        const auto* fr = find_frustum(lm.lens_index);
                        if (!fr)
                            continue;
                        const glm::vec3 pt(lm.position[0], lm.position[1], lm.position[2]);
                        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                            continue;
                        const glm::vec3 pw = glm::vec3(root_world * glm::vec4(pt, 1.0f));
                        float fwd_cos = 0.0f;
                        if (!point_in_frustum_fov(pw, *fr, fwd_cos))
                            continue;
                        const float sup = slamLandmarkSupportScore(lm.track_length, lm.parallax_deg);
                        const uint64_t key = (uint64_t{1} << 63) | static_cast<uint64_t>(lm.id);
                        const float stick = prev_selected_landmark_keys_.contains(key) ? 0.35f : 0.0f;
                        candidates.push_back({
                            .point = pt,
                            .lens_index = lm.lens_index,
                            .support = sup,
                            .stable_key = key,
                            .sector = sector_for_point(pw, *fr),
                            .tracked_association = true,
                            .score = sup + stick,
                        });
                    }
                    used_tracked_associations = !candidates.empty();
                }
                if (candidates.empty() && !cached_sparse_map_pts_.empty()) {
                    const float quant_cell = std::max(0.05f, scene_h_cam_ * 0.18f);

                    candidates.reserve(256);
                    const size_t n_sp = cached_sparse_map_pts_.size();
                    const size_t stride = std::max<size_t>(1, n_sp / 6000);
                    for (size_t i = 0; i < n_sp; i += stride) {
                        const glm::vec3& pm = cached_sparse_map_pts_[i];
                        const glm::vec3 pw = glm::vec3(root_world * glm::vec4(pm, 1.0f));
                        const SlamLiveOverlayData::LiveFrustum* best_fr = nullptr;
                        float best_cos = -2.0f;
                        for (const auto& fr : overlay.live_frustums) {
                            if (fr.lens_index >= lens_visible.size() || !lens_visible[fr.lens_index])
                                continue;
                            float fwd_cos = -2.0f;
                            if (point_in_frustum_fov(pw, fr, fwd_cos) && fwd_cos > best_cos) {
                                best_cos = fwd_cos;
                                best_fr = &fr;
                            }
                        }
                        if (best_fr) {
                            const float sup = i < cached_sparse_support_.size() ? cached_sparse_support_[i] : 0.75f;
                            const uint64_t key = quantizeSpatialKey(pm, quant_cell);
                            const float stick = prev_selected_landmark_keys_.contains(key) ? 0.30f : 0.0f;
                            candidates.push_back({
                                .point = pm,
                                .lens_index = best_fr->lens_index,
                                .support = sup,
                                .stable_key = key,
                                .sector = sector_for_point(pw, *best_fr),
                                .tracked_association = false,
                                .score = sup + stick,
                            });
                        }
                    }
                }

                // Spatially distributed round-robin selection interleaving lenses across angular sectors,
                // ranking by support + temporal hysteresis so both lenses stay balanced and calm.
                constexpr int kNumBuckets = 2 * kSectorCount;
                std::array<std::vector<size_t>, kNumBuckets> buckets;
                for (size_t i = 0; i < candidates.size(); ++i) {
                    const int b = static_cast<int>(candidates[i].lens_index % 2u) * kSectorCount + candidates[i].sector;
                    buckets[b].push_back(i);
                }
                for (auto& bucket : buckets) {
                    std::sort(bucket.begin(), bucket.end(), [&](const size_t a, const size_t b) {
                        if (candidates[a].score != candidates[b].score)
                            return candidates[a].score > candidates[b].score;
                        return candidates[a].stable_key < candidates[b].stable_key;
                    });
                }

                std::vector<const CandidateLandmark*> selected;
                selected.reserve(std::min(candidates.size(), kMaxActiveLandmarks));
                std::array<size_t, kNumBuckets> cursors{};
                bool progressed = true;
                while (selected.size() < kMaxActiveLandmarks && progressed) {
                    progressed = false;
                    for (int sec = 0; sec < kSectorCount && selected.size() < kMaxActiveLandmarks; ++sec) {
                        for (int lens = 0; lens < 2 && selected.size() < kMaxActiveLandmarks; ++lens) {
                            const int b = lens * kSectorCount + sec;
                            if (cursors[b] < buckets[b].size()) {
                                selected.push_back(&candidates[buckets[b][cursors[b]++]]);
                                progressed = true;
                            }
                        }
                    }
                }

                prev_selected_landmark_keys_.clear();
                overlay.active_landmarks.reserve(selected.size());
                for (const auto* item : selected) {
                    prev_selected_landmark_keys_.insert(item->stable_key);
                    overlay.active_landmarks.push_back({item->point, item->support});
                }

                const size_t kMaxSightingRays =
                    used_tracked_associations ? kMaxTrackedSightingRays : kMaxFallbackSightingRays;
                if (visual_options_.show_sighting_rays && !selected.empty()) {
                    std::array<std::vector<const CandidateLandmark*>, kNumBuckets> ray_buckets;
                    for (const auto* item : selected) {
                        const int b = static_cast<int>(item->lens_index % 2u) * kSectorCount + item->sector;
                        ray_buckets[b].push_back(item);
                    }
                    for (auto& rb : ray_buckets) {
                        std::sort(rb.begin(), rb.end(), [&](const CandidateLandmark* a, const CandidateLandmark* b) {
                            const float sa = a->support + (prev_selected_ray_keys_.contains(a->stable_key) ? 0.45f : 0.0f);
                            const float sb = b->support + (prev_selected_ray_keys_.contains(b->stable_key) ? 0.45f : 0.0f);
                            if (sa != sb)
                                return sa > sb;
                            return a->stable_key < b->stable_key;
                        });
                    }
                    std::unordered_set<uint64_t> next_ray_keys;
                    std::array<size_t, kNumBuckets> rcur{};
                    bool rprog = true;
                    while (overlay.sighting_rays.size() < kMaxSightingRays && rprog) {
                        rprog = false;
                        for (int sec = 0; sec < kSectorCount && overlay.sighting_rays.size() < kMaxSightingRays; ++sec) {
                            for (int lens = 0; lens < 2 && overlay.sighting_rays.size() < kMaxSightingRays; ++lens) {
                                const int b = lens * kSectorCount + sec;
                                if (rcur[b] < ray_buckets[b].size()) {
                                    const auto* item = ray_buckets[b][rcur[b]++];
                                    next_ray_keys.insert(item->stable_key);
                                    overlay.sighting_rays.push_back({
                                        .target = item->point,
                                        .lens_index = item->lens_index,
                                        .origin = glm::vec3(0.0f),
                                        .support = item->support,
                                        .tracked_association = item->tracked_association,
                                    });
                                    rprog = true;
                                }
                            }
                        }
                    }
                    prev_selected_ray_keys_ = std::move(next_ray_keys);
                } else {
                    prev_selected_ray_keys_.clear();
                }

                if (!visual_options_.show_active_landmarks)
                    overlay.active_landmarks.clear();
            } else {
                prev_selected_landmark_keys_.clear();
                prev_selected_ray_keys_.clear();
            }

            // 4. Paired emerald loop-closure endpoint cues (live + timeline hover replay).
            std::erase_if(loop_cues_, [&](const auto& cue) {
                return !cue.persistent_hover && (now_s - cue.start_sec) > static_cast<double>(cue.duration_sec);
            });
            if (visual_options_.show_loop_rings) {
                overlay.loop_cues = loop_cues_;
                if (hovered_loop_arc_.has_value()) {
                    const double t0 = std::min(hovered_loop_arc_->first, hovered_loop_arc_->second);
                    const double t1 = std::max(hovered_loop_arc_->first, hovered_loop_arc_->second);
                    const auto p0 = resolveTrajectoryPointAtTime(
                        trajectory_poses_,
                        sortedTrajectoryTimeIndex(),
                        pos_eval,
                        latest ? &latest->cameras : nullptr, t0);
                    const auto p1 = resolveTrajectoryPointAtTime(
                        trajectory_poses_,
                        sortedTrajectoryTimeIndex(),
                        pos_eval,
                        latest ? &latest->cameras : nullptr, t1);
                    if (p0 && p1) {
                        overlay.loop_cues.push_back({
                            .earlier_pos = *p0,
                            .current_pos = *p1,
                            .has_paired_endpoints = true,
                            .start_sec = now_s,
                            .duration_sec = 1.05f,
                            .persistent_hover = true,
                        });
                    } else if (p1 || p0) {
                        const glm::vec3 pt = p1 ? *p1 : *p0;
                        overlay.loop_cues.push_back({
                            .earlier_pos = pt,
                            .current_pos = pt,
                            .has_paired_endpoints = false,
                            .start_sec = now_s,
                            .duration_sec = 1.05f,
                            .persistent_hover = true,
                        });
                    }
                }
            }

            setSlamLiveOverlayData(this, std::move(overlay));
        }

        bool tickVisuals() {
            auto* app_scene = python::get_application_scene();
            auto* scene = app_scene ? app_scene : scene_;
            if (!started_ || !scene || scene != scene_)
                return false;

            const double now_s = steadyClockSec();
            bool active = false;

            // 1. Prune expired loop-closure cues.
            std::erase_if(loop_cues_, [&](const auto& cue) {
                return !cue.persistent_hover && (now_s - cue.start_sec) > static_cast<double>(cue.duration_sec);
            });
            if (visual_options_.show_overlays && visual_options_.show_loop_rings && !loop_cues_.empty())
                active = true;

            // 2. Trajectory pose glide after loop-closure / BA optimization.
            if (trajectory_glide_active_) {
                if (now_s >= trajectory_glide_start_sec_ + trajectory_glide_dur_sec_) {
                    trajectory_glide_active_ = false;
                    trajectory_glide_from_.clear();
                }
                active = true;
            }

            // 3. Brief submap switch fade-in & merge clip-color settle (always commit one final settled frame).
            const bool transition_active =
                (now_s < submap_transition_start_sec_ + submap_transition_dur_sec_) ||
                (camera_color_mode_ == SlamCameraColorMode::Default &&
                 now_s >= merge_reveal_start_sec_ && now_s < merge_reveal_start_sec_ + merge_reveal_dur_sec_);
            bool transition_settled_now = false;
            if (transition_active) {
                active = true;
                overlay_transition_was_active_ = true;
            } else if (overlay_transition_was_active_) {
                overlay_transition_was_active_ = false;
                transition_settled_now = true;
            }

            // 4. Smooth live camera pose easing between parallel submap preview updates.
            //    Explicitly commit the exact target transform on the first tick at/after expiry
            //    so delayed frames never leave the camera short of its target.
            bool camera_eased = false;
            for (auto& [cam_id, ease] : live_pose_ease_) {
                if (!ease.initialized || ease.committed_final)
                    continue;
                if (const auto cit = camera_nodes_.find(cam_id); cit != camera_nodes_.end()) {
                    if (const auto* cam_node = scene->getNodeByUuid(cit->second)) {
                        const bool reached_end =
                            ease.duration_sec <= 1e-4 || now_s >= (ease.start_sec + ease.duration_sec);
                        if (reached_end) {
                            scene->setNodeTransform(cam_node->id, poseMat4FromPosQuat(ease.to_pos, ease.to_rot));
                            ease.committed_final = true;
                            camera_eased = true;
                        } else {
                            glm::vec3 pos{};
                            glm::quat rot{};
                            evaluatePoseEase(ease, now_s, pos, rot);
                            scene->setNodeTransform(cam_node->id, poseMat4FromPosQuat(pos, rot));
                            camera_eased = true;
                            active = true;
                        }
                    }
                }
            }
            if (camera_eased)
                scene->notifyMutation(core::Scene::MutationType::TRANSFORM_CHANGED, true);

            // 5. Color-only bounded scan-wavefront fade (never touches positions/cutaway; suspends
            //    with zero idle redraws when depth is hidden and settles once when visibility returns).
            const bool wave_animating =
                !depth_loop_dimmed_ &&
                visual_options_.scan_wavefront &&
                (color_mode_ == SlamColorMode::LiveRgb) &&
                (now_s <= wave_active_until_sec_ || wave_needs_settle_pass_);
            const size_t wave_depth_n = safeFloat32Vec3Rows(depth_source_);
            if ((wave_animating || wave_needs_settle_on_show_) &&
                wave_depth_n > 0 && hasExactFloat32Vec3(depth_colors_source_, wave_depth_n)) {
                auto* depth_node = scene->getNodeByUuid(depth_);
                const size_t n = wave_depth_n;
                const bool depth_visible =
                    depth_node && scene->isNodeEffectivelyVisible(depth_node->id) && !depth_auto_hidden_;
                const bool display_ready =
                    depth_node && depth_node->point_cloud && n > 0 &&
                    isValidFloat32Vec3(depth_display_colors_storage_, n);
                if (!depth_visible) {
                    if (wave_animating) {
                        wave_needs_settle_on_show_ = true;
                        wave_cohorts_.clear();
                        wave_active_until_sec_ = 0.0;
                        wave_needs_settle_pass_ = false;
                    }
                } else if (wave_needs_settle_on_show_ && display_ready) {
                    const size_t begin = std::min(wave_active_begin_, n);
                    bool settled_ok = true;
                    if (begin < n) {
                        const auto& src_pts_gpu = cachedGpuTensor(
                            depth_source_, depth_source_gpu_cache_, depth_source_gpu_key_, depth_source_gpu_count_);
                        const auto& src_cols_gpu = cachedGpuTensor(
                            depth_colors_source_, depth_colors_gpu_cache_, depth_colors_gpu_key_, depth_colors_gpu_count_);
                        const core::Tensor src_nrms_gpu =
                            hasExactFloat32Vec3(depth_normals_source_, n)
                                ? cachedGpuTensor(depth_normals_source_, depth_normals_gpu_cache_,
                                                  depth_normals_gpu_key_, depth_normals_gpu_count_)
                                : core::Tensor{};
                        settled_ok = runSurfaceDisplayKernel(src_pts_gpu, src_cols_gpu, src_nrms_gpu, begin, n,
                                                             elapsedSec(), /*allow_scan_wave=*/false,
                                                             /*surface_dim=*/0.0f, /*write_positions=*/false);
                        if (settled_ok) {
                            const uint64_t next_rev =
                                std::max(depth_node->point_cloud->render_cache_revision + 1, ++next_depth_cloud_revision_);
                            depth_node->point_cloud->recordRenderColorDirtyRange(next_rev, begin);
                            depth_node->payload_diverged = true;
                            scene->setPointCloudModified(true);
                            scene->notifyMutation(core::Scene::MutationType::MODEL_CHANGED, true);
                        }
                    }
                    if (settled_ok) {
                        wave_needs_settle_on_show_ = false;
                        wave_cohorts_.clear();
                        wave_active_begin_ = n;
                        wave_active_until_sec_ = 0.0;
                        wave_needs_settle_pass_ = false;
                    }
                } else if (wave_animating && display_ready) {
                    const double min_interval = 0.033;
                    if ((now_s - last_wave_tick_sec_) >= min_interval) {
                        const size_t begin = std::min(wave_active_begin_, n);
                        bool tick_ok = true;
                        if (begin < n) {
                            const auto& src_pts_gpu = cachedGpuTensor(
                                depth_source_, depth_source_gpu_cache_, depth_source_gpu_key_, depth_source_gpu_count_);
                            const auto& src_cols_gpu = cachedGpuTensor(
                                depth_colors_source_, depth_colors_gpu_cache_, depth_colors_gpu_key_, depth_colors_gpu_count_);
                            const core::Tensor src_nrms_gpu =
                                hasExactFloat32Vec3(depth_normals_source_, n)
                                    ? cachedGpuTensor(depth_normals_source_, depth_normals_gpu_cache_,
                                                      depth_normals_gpu_key_, depth_normals_gpu_count_)
                                    : core::Tensor{};
                            tick_ok = runSurfaceDisplayKernel(src_pts_gpu, src_cols_gpu, src_nrms_gpu, begin, n,
                                                              elapsedSec(), /*allow_scan_wave=*/true,
                                                              /*surface_dim=*/0.0f, /*write_positions=*/false);
                            if (tick_ok) {
                                const uint64_t next_rev = std::max(
                                    depth_node->point_cloud->render_cache_revision + 1, ++next_depth_cloud_revision_);
                                depth_node->point_cloud->recordRenderColorDirtyRange(next_rev, begin);
                                depth_node->payload_diverged = true;
                                scene->setPointCloudModified(true);
                                scene->notifyMutation(core::Scene::MutationType::MODEL_CHANGED, true);
                            }
                        }
                        if (tick_ok) {
                            last_wave_tick_sec_ = now_s;
                            advanceSettledWaveCohorts(now_s, n);
                            if (now_s > wave_active_until_sec_) {
                                wave_cohorts_.clear();
                                wave_active_begin_ = n;
                                wave_needs_settle_pass_ = false;
                            }
                        }
                    }
                    if (now_s <= wave_active_until_sec_ || wave_needs_settle_pass_)
                        active = true;
                }
            }

            if (active || camera_eased || transition_settled_now) {
                publishOverlaySnapshot(scene, displayed_bulk_.get());
                if (app_scene)
                    python::request_redraw();
            }
            return active;
        }

        struct TrajectorySyncState {
            bool changed = false;
            bool append = false;
            size_t begin_vertex = 0;
            size_t count = 0;
            glm::dvec3 path_min{0.0};
            glm::dvec3 path_max{0.0};
        };

        TrajectorySyncState updateTrajectoryState(const slam::Snapshot& snapshot, core::Scene* scene,
                                                  const bool allow_pose_glide = true,
                                                  const int frame_id = -1,
                                                  const bool frame_switched = false) {
            LOG_TIMER_THRESHOLD("slam.publish.trajectory", 2.0);
            TrajectorySyncState sync{};
            const auto* hist_ptr = snapshot.trajectory_history.get();
            const size_t hist_size = snapshot.trajectory_history ? snapshot.trajectory_history->size() : 0;
            const size_t tail_size = snapshot.trajectory.size();
            const uint64_t tail_rev = tail_size > 0 ? snapshot.trajectory.back().pose_revision : 0;
            const size_t prev_pose_count = trajectory_poses_.size();
            const size_t prev_tail_size = last_traj_tail_size_;
            const bool same_frame = !frame_switched && frame_id == last_traj_frame_id_;
            const bool shared_history = same_frame && hist_ptr && hist_ptr == last_traj_history_.lock().get() &&
                                        hist_size == last_traj_history_size_ &&
                                        prev_pose_count == hist_size + prev_tail_size;
            const bool frontier_matches = shared_history && tail_size >= prev_tail_size &&
                                          (prev_tail_size == 0 ||
                                           (snapshot.trajectory[prev_tail_size - 1].pose_revision == last_traj_tail_pose_rev_ &&
                                            exactPoseEqual(snapshot.trajectory[prev_tail_size - 1], trajectory_poses_.back()) &&
                                            poseKey(snapshot.trajectory[prev_tail_size - 1]) == poseKey(trajectory_poses_.back())));
            if (frontier_matches && tail_size == prev_tail_size) {
                trajectory_update_points_ = 0;
                trajectory_upload_bytes_ = 0;
                return sync;
            }
            // A correction at the old frontier needs a prefix comparison.
            const bool tail_append = frontier_matches && tail_size > prev_tail_size &&
                                     (prev_pose_count == 0 || trouble_prefix_known_);
            last_traj_history_ = snapshot.trajectory_history;
            last_traj_history_size_ = hist_size;
            last_traj_tail_size_ = tail_size;
            last_traj_tail_pose_rev_ = tail_rev;
            last_traj_frame_id_ = frame_id;
            trouble_prefix_known_ = same_frame && trouble_prefix_known_;
            const size_t new_count = hist_size + tail_size;
            size_t first_diff = prev_pose_count;
            uint64_t first_history_key = 0;
            if (!tail_append) {
                first_diff = 0;
                if (hist_ptr) {
                    // Iterating RevisionedBuffer via begin() materializes the entire tree.
                    // Visit rows in key order instead, ignoring tombstones.
                    bool matched = true;
                    hist_ptr->from(0, [&](uint64_t key, const slam::TrackedCameraPose* pose, uint64_t) {
                        if (!matched || !pose)
                            return;
                        if (first_diff < prev_pose_count && exactPoseEqual(*pose, trajectory_poses_[first_diff]) &&
                            trajectory_poses_[first_diff].source_frame_uid == UINT64_MAX) {
                            ++first_diff;
                        } else {
                            first_history_key = key;
                            matched = false;
                        }
                    });
                }
                while (first_diff >= hist_size && first_diff < std::min(prev_pose_count, new_count)) {
                    const auto& pose = snapshot.trajectory[first_diff - hist_size];
                    const auto& old = trajectory_poses_[first_diff];
                    if (!exactPoseEqual(pose, old) || poseKey(pose) != poseKey(old))
                        break;
                    ++first_diff;
                }
                if (first_diff == prev_pose_count && new_count == prev_pose_count) {
                    trajectory_update_points_ = 0;
                    trajectory_upload_bytes_ = 0;
                    return sync;
                }
            }
            const bool append = same_frame && first_diff > 0 && new_count >= prev_pose_count &&
                                prev_pose_count - first_diff <= std::max<size_t>(512, prev_pose_count / 4);
            const size_t begin_pose = append ? first_diff : 0;
            std::vector<slam::CameraSample> history_updates;
            std::span<const slam::CameraSample> poses(snapshot.trajectory);
            if (begin_pose < hist_size) {
                history_updates.reserve(new_count - begin_pose);
                // Only these fields of a tracked pose feed the trajectory renderer.
                hist_ptr->from(begin_pose ? first_history_key : 0,
                               [&](uint64_t, const slam::TrackedCameraPose* pose, uint64_t) {
                                   if (!pose)
                                       return;
                                   auto& sample = history_updates.emplace_back();
                                   sample.id = pose->id;
                                   sample.timestamp = pose->timestamp;
                                   sample.rotation = pose->rotation;
                                   sample.center = pose->center;
                                   sample.starts_segment = pose->starts_segment;
                                   sample.source_video_index = pose->source_video_index;
                               });
                history_updates.insert(history_updates.end(), poses.begin(), poses.end());
                poses = history_updates;
            } else {
                poses = poses.subspan(begin_pose - hist_size);
            }
            if (!append) {
                if (allow_pose_glide && snapshot.running && trajectory_poses_.size() >= 2 && poses.size() >= 2) {
                    const double now_s = steadyClockSec();
                    std::vector<glm::vec3> prev_displayed;
                    computeCurrentTrajectoryPositions(now_s, prev_displayed);
                    std::unordered_map<uint64_t, glm::vec3> prev_by_key;
                    prev_by_key.reserve(trajectory_poses_.size());
                    for (size_t i = 0; i < trajectory_poses_.size(); ++i) {
                        const glm::vec3& p = prev_displayed[i];
                        if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))
                            prev_by_key[poseKey(trajectory_poses_[i])] = p;
                    }
                    std::vector<glm::vec3> from_pts(poses.size());
                    size_t matched = 0;
                    float max_disp = 0.0f;
                    glm::vec3 old_lo(std::numeric_limits<float>::infinity()), old_hi(-std::numeric_limits<float>::infinity());
                    glm::vec3 new_lo(std::numeric_limits<float>::infinity()), new_hi(-std::numeric_limits<float>::infinity());
                    for (size_t i = 0; i < poses.size(); ++i) {
                        const glm::vec3 dst(poses[i].center);
                        const auto it = prev_by_key.find(poseKey(poses[i]));
                        if (it != prev_by_key.end() && std::isfinite(dst.x) && std::isfinite(dst.y) && std::isfinite(dst.z)) {
                            from_pts[i] = it->second;
                            ++matched;
                            max_disp = std::max(max_disp, glm::length(dst - it->second));
                            old_lo = glm::min(old_lo, it->second);
                            old_hi = glm::max(old_hi, it->second);
                            new_lo = glm::min(new_lo, dst);
                            new_hi = glm::max(new_hi, dst);
                        } else {
                            from_pts[i] = dst;
                        }
                    }
                    const float old_span = matched >= 2 ? glm::length(old_hi - old_lo) : 0.0f;
                    const float new_span = matched >= 2 ? glm::length(new_hi - new_lo) : 0.0f;
                    const bool scale_ok = (old_span < 1e-3f || new_span < 1e-3f) ||
                                          (new_span / old_span >= 0.45f && new_span / old_span <= 2.2f);
                    if (matched >= 2 && max_disp > 1e-3f && scale_ok) {
                        trajectory_glide_from_ = std::move(from_pts);
                        trajectory_glide_start_sec_ = now_s;
                        trajectory_glide_dur_sec_ = 0.65;
                        trajectory_glide_active_ = true;
                    } else {
                        trajectory_glide_active_ = false;
                        trajectory_glide_from_.clear();
                    }
                } else {
                    trajectory_glide_active_ = false;
                    trajectory_glide_from_.clear();
                }
                ++trajectory_publication_.generation;
                ++trajectory_reset_publications_;
            }

            const auto updates = poses;
            // Record fit-error trouble memory per worker on newly tracked frontier poses only
            // (never paint unseen historical poses amber when switching to a worker during a lost frame).
            const bool effective_lost =
                snapshot.parallel_submap_active
                    ? (snapshot.followed_submap_state == "Lost" || snapshot.live_camera_is_ghost)
                    : (snapshot.state == "Lost" || snapshot.live_camera_is_ghost);
            const double lidar_m = finitePositive(snapshot.lidar_rmse_m);
            const double reproj_px = finitePositive(snapshot.reprojection_median_px);
            const double rmse_px = finitePositive(snapshot.rmse);
            const double visual_px = reproj_px > 0.0 ? reproj_px : rmse_px;
            const bool current_stretch_trouble =
                (lidar_m > 0.15) || (lidar_m <= 0.0 && visual_px > 2.0) || effective_lost;
            auto& trouble_map = worker_pose_trouble_flags_[frame_id];
            bool trouble_changed = false;
            if (append && !trouble_prefix_known_) {
                // An identical trajectory on a worker switch may have skipped flag recording.
                for (size_t i = 0; i < prev_pose_count; ++i)
                    trouble_map.try_emplace(poseKey(trajectory_poses_[i]), uint8_t{0});
            }
            for (size_t i = append ? prev_pose_count - begin_pose : 0; i < updates.size(); ++i) {
                const bool is_frontier = !frame_switched && snapshot.running &&
                                         (append || (prev_pose_count > 0 && i + 1 == updates.size()));
                const uint8_t flag = (is_frontier && current_stretch_trouble) ? uint8_t{1} : uint8_t{0};
                if (trouble_map.try_emplace(poseKey(updates[i]), flag).second && flag != 0)
                    trouble_changed = true;
            }
            trouble_prefix_known_ = true;
            if (trouble_changed) {
                // Newly recorded flags only affect the added frontier.
                if (append && trajectory_overlay_cache_.trouble_revision == pose_trouble_revision_)
                    ++trajectory_overlay_cache_.trouble_revision;
                ++pose_trouble_revision_;
            }

            const size_t begin_vert = begin_pose ? trajectory_prefixes_[begin_pose - 1].vertices : 0;
            std::vector<float> positions;
            std::vector<float> colors;
            appendPosePositions(updates, begin_pose, begin_pose ? &trajectory_poses_[begin_pose - 1] : nullptr,
                                positions, colors, trajectory_prefixes_);
            const size_t added_verts = positions.size() / 3;
            const size_t count = begin_vert + added_verts;
            trajectory_update_points_ = added_verts;
            trajectory_upload_bytes_ = positions.size() * sizeof(float) + colors.size() * sizeof(float);
            trajectory_upload_bytes_total_ += trajectory_upload_bytes_;
            if (append)
                ++trajectory_append_publications_;
            const auto upload = [&](core::Tensor& storage, std::vector<float>& values) {
                const size_t capacity = storage.is_valid() ? storage.shape()[0] : 0;
                if (!append || capacity < count) {
                    const size_t grown = append ? std::max(count, capacity * 2) : count * 2;
                    auto next = core::Tensor::empty({std::max<size_t>(256, grown), 3}, core::Device::CUDA);
                    if (begin_vert)
                        next.slice(0, 0, begin_vert).copy_from(storage.slice(0, 0, begin_vert));
                    storage = std::move(next);
                }
                if (added_verts) {
                    // copy_from stages host data on the destination stream. Avoid a
                    // temporary device allocation and second copy for each live tick.
                    auto host = core::Tensor::from_blob(values.data(), {added_verts, 3},
                                                        core::Device::CPU, core::DataType::Float32);
                    storage.slice(0, begin_vert, count).copy_from(host);
                }
            };
            upload(trajectory_points_storage_, positions);
            upload(trajectory_colors_storage_, colors);
            trajectory_publication_.points = residentPrefix(trajectory_points_storage_, count, "slam.trajectory");
            trajectory_publication_.colors = residentPrefix(trajectory_colors_storage_, count, "slam.trajectory");
            ++trajectory_publication_.sequence;
            trajectory_publication_.point_count = count;
            trajectory_publication_.dirty_begin = begin_vert;
            if (new_count > trajectory_poses_.capacity())
                trajectory_poses_.reserve(std::max(new_count, trajectory_poses_.capacity() * 2));
            trajectory_poses_.resize(new_count);
            std::copy(updates.begin(), updates.end(), trajectory_poses_.begin() + begin_pose);
            updateTrajectoryTimeIndex(begin_pose);
            if (!append)
                trajectory_overlay_cache_.invalidate();
            else if (begin_pose < prev_pose_count)
                rewindTrajectoryOverlay(begin_pose);

            if (!scene->getNodeByUuid(trajectory_)) {
                trajectory_cursor_sequence_ = 0;
                trajectory_cursor_generation_ = 0;
                trajectory_cursor_count_ = 0;
            }
            const auto delta = trajectory_publication_.since(
                trajectory_cursor_sequence_, trajectory_cursor_generation_, trajectory_cursor_count_);
            if (delta.kind == TrajectoryDelta::Kind::Unchanged)
                return sync;
            trajectory_cursor_sequence_ = delta.sequence;
            trajectory_cursor_generation_ = delta.generation;
            trajectory_cursor_count_ = count;

            const auto bounds = count ? trajectory_prefixes_.back() : TrajectoryPrefix{};
            const auto& path_min = bounds.lo;
            const auto& path_max = bounds.hi;
            has_path_bounds_ = count != 0;
            trajectory_points_ = trajectory_poses_.size();
            if (count) {
                path_min_ = path_min;
                path_max_ = path_max;
                camera_span_ = std::max(glm::length(path_max - path_min), 1.0);
            }
            sync.changed = true;
            sync.append = (delta.kind == TrajectoryDelta::Kind::Append);
            sync.begin_vertex = delta.begin;
            sync.count = count;
            sync.path_min = path_min;
            sync.path_max = path_max;
            return sync;
        }

        void syncTrajectoryNode(const slam::Snapshot& snapshot,
                                const TrajectorySyncState& sync,
                                core::Scene* scene,
                                bool& geometry_changed) {
            if (!sync.changed || sync.count == 0)
                return;
            auto* path = scene->getNodeByUuid(trajectory_);
            auto cloud = path && path->point_cloud ? path->point_cloud : std::make_shared<core::PointCloud>();
            cloud->prefer_linear_streaming = snapshot.running;
            cloud->means = trajectory_publication_.points;
            cloud->colors = trajectory_publication_.colors;
            if (path && path->point_cloud && sync.append && cloud->render_cache_revision) {
                cloud->recordRenderDirtyRange(cloud->render_cache_revision + 1, sync.begin_vertex);
            } else if (!path || !path->point_cloud || cloud->render_cache_revision) {
                const uint64_t next_rev = std::max(cloud->render_cache_revision + 1, snapshot.bulk_revision + 1);
                cloud->recordRenderDirtyRange(next_rev, 0);
            }
            if (!path) {
                const auto* root_node = scene->getNodeByUuid(root_);
                if (!root_node)
                    return;
                const auto id = scene->addPointCloud(name_ + " Trajectory", std::move(cloud),
                                                     root_node->id);
                path = scene->getNodeById(id);
                if (!path)
                    return;
                if (transient_)
                    path->transient = true;
                trajectory_ = path->uuid;
                // Continuous anti-aliased cyan-to-amber trajectory ribbon renders cleanly in the Vulkan overlay.
                scene->setNodeVisibility(path->name, false);
                geometry_changed = true;
            } else {
                path->point_cloud = std::move(cloud);
            }
            path->gaussian_count = sync.count;
            path->centroid = glm::vec3((sync.path_min + sync.path_max) * 0.5);
            path->payload_diverged = true;
            scene->setPointCloudModified(true);
        }

        bool publish(const slam::Session& session, bool publish_dense) {
            auto* manager = python::get_scene_manager();
            auto* scene = python::get_application_scene();
            if (!manager || !scene)
                return false;
            const auto latest = session.snapshot();
            const bool created = publishImpl(latest, &session, manager, scene, publish_dense);
            if (latest)
                publishStatusBarProgress(*latest, scene);
            return created;
        }

        bool publishSnapshot(const std::shared_ptr<const slam::Snapshot>& latest, core::Scene* scene,
                             bool publish_dense) {
            if (!latest || !scene)
                return false;
            return publishImpl(latest, nullptr, nullptr, scene, publish_dense);
        }

        bool publishImpl(const std::shared_ptr<const slam::Snapshot>& latest,
                         const slam::Session* session,
                         SceneManager* manager,
                         core::Scene* scene,
                         bool publish_dense) {
            const auto publish_started_ns = steadyClockNs();
            if (!latest || !scene)
                return false;
            const auto is_live = [&](uint32_t id) {
                return id == UINT32_MAX || (latest->lens_count == 2 && id == UINT32_MAX - 1);
            };
            if (started_ && (scene != scene_ || !scene->getNodeByUuid(root_)))
                return false;
            if (revision_ == latest->revision &&
                (!publish_dense || dense_attempt_revision_ == latest->revision)) {
                return false;
            }
            revision_ = latest->revision;
            if (publish_dense)
                dense_attempt_revision_ = latest->revision;

            const auto s = latest;
            if (!latest->points.is_valid() || latest->map_points == 0) {
                // If geometry was already published (e.g. a followed parallel submap) and an empty
                // replacement snapshot arrives (fallback / reset), clear stale clouds & overlays.
                if (started_ && scene == scene_) {
                    std::optional<core::Scene::Transaction> clear_tx;
                    if (transient_)
                        clear_tx.emplace(*scene, true);
                    if (auto* pts_node = scene->getNodeByUuid(points_); pts_node && pts_node->point_cloud) {
                        pts_node->point_cloud->means = core::Tensor::empty({0, 3}, core::Device::CUDA);
                        pts_node->point_cloud->colors = core::Tensor::empty({0, 3}, core::Device::CUDA);
                        ++pts_node->point_cloud->render_cache_revision;
                        pts_node->payload_diverged = true;
                    }
                    if (auto* traj_node = scene->getNodeByUuid(trajectory_); traj_node && traj_node->point_cloud) {
                        traj_node->point_cloud->means = core::Tensor::empty({0, 3}, core::Device::CUDA);
                        traj_node->point_cloud->colors = core::Tensor::empty({0, 3}, core::Device::CUDA);
                        ++traj_node->point_cloud->render_cache_revision;
                        traj_node->payload_diverged = true;
                    }
                    if (auto* depth_node = scene->getNodeByUuid(depth_); depth_node && depth_node->point_cloud) {
                        depth_node->point_cloud->means = core::Tensor::empty({0, 3}, core::Device::CUDA);
                        depth_node->point_cloud->colors = core::Tensor::empty({0, 3}, core::Device::CUDA);
                        depth_node->point_cloud->recordRenderDirtyRange(
                            depth_node->point_cloud->render_cache_revision + 1, 0);
                        depth_node->gaussian_count = 0;
                        depth_node->payload_diverged = true;
                        if (depth_node->visible) {
                            scene->setNodeVisibility(depth_node->name, false);
                            depth_auto_hidden_ = true;
                        }
                    }
                    depth_source_ = core::Tensor{};
                    depth_colors_source_ = core::Tensor{};
                    depth_normals_source_ = core::Tensor{};
                    depth_source_gpu_cache_ = core::Tensor{};
                    depth_source_gpu_key_ = nullptr;
                    depth_source_gpu_count_ = 0;
                    depth_colors_gpu_cache_ = core::Tensor{};
                    depth_colors_gpu_key_ = nullptr;
                    depth_colors_gpu_count_ = 0;
                    depth_normals_gpu_cache_ = core::Tensor{};
                    depth_normals_gpu_key_ = nullptr;
                    depth_normals_gpu_count_ = 0;
                    dense_occupancy_.clear();
                    dense_has_points_ = false;
                    dense_occupancy_dirty_ = false;
                    dense_cell_inv_ = 0.0f;
                    dense_grid_point_count_ = 0;
                    ++dense_cells_revision_;
                    sparse_dense_cells_revision_ = UINT64_MAX;
                    last_traj_history_.reset();
                    last_traj_history_size_ = 0;
                    last_traj_tail_size_ = 0;
                    last_traj_tail_pose_rev_ = UINT64_MAX;
                    last_traj_frame_id_ = std::numeric_limits<int>::min();
                    trouble_prefix_known_ = false;
                    displayed_surface_revision_ = 0;
                    displayed_surface_map_version_ = 0;
                    displayed_surface_warp_epoch_ = 0;
                    displayed_depth_span_.reset();
                    display_visuals_applied_ = false;
                    depth_loop_dimmed_ = false;
                    depth_loop_dimmed_epoch_ = UINT64_MAX;
                    wave_cohorts_.clear();
                    wave_active_begin_ = 0;
                    wave_active_until_sec_ = 0.0;
                    wave_needs_settle_pass_ = false;
                    wave_needs_settle_on_show_ = false;
                    std::vector<core::NodeId> stale_cameras;
                    stale_cameras.reserve(camera_nodes_.size() + proposed_camera_nodes_.size());
                    for (const auto* nodes : {&camera_nodes_, &proposed_camera_nodes_}) {
                        for (const auto& [cid, cuuid] : *nodes) {
                            (void)cid;
                            if (const auto* cn = scene->getNodeByUuid(cuuid))
                                stale_cameras.push_back(cn->id);
                        }
                    }
                    scene->removeNodesById(stale_cameras);
                    camera_nodes_.clear();
                    proposed_camera_nodes_.clear();
                    proposed_camera_clip_indices_.clear();
                    proposed_cameras_snapshot_rev_ = UINT64_MAX;
                    proposed_cameras_all_materialized_ = false;
                    proposed_cameras_deferred_ = false;
                    deferred_proposed_from_session_ = false;
                    deferred_proposed_snapshot_.reset();
                    deferred_proposed_selected_ids_.reset();
                    cached_sparse_map_pts_.clear();
                    cached_sparse_support_.clear();
                    cached_sparse_span_.reset();
                    sparse_outlier_keep_ = {};
                    sparse_centroid_count_ = 0;
                    cached_sparse_source_ = core::Tensor{};
                    cached_sparse_tracks_source_ = core::Tensor{};
                    cached_sparse_parallax_source_ = core::Tensor{};
                    sparse_points_gpu_cache_ = core::Tensor{};
                    sparse_points_gpu_key_ = nullptr;
                    sparse_points_gpu_count_ = 0;
                    sparse_colors_gpu_cache_ = core::Tensor{};
                    sparse_colors_gpu_key_ = nullptr;
                    sparse_colors_gpu_count_ = 0;
                    prev_selected_landmark_keys_.clear();
                    prev_selected_ray_keys_.clear();
                    live_pose_ease_.clear();
                    trajectory_glide_active_ = false;
                    trajectory_glide_from_.clear();
                    loop_cues_.clear();
                    worker_pose_trouble_flags_.clear();
                    ++pose_trouble_revision_;
                    trajectory_time_index_.clear();
                    trajectory_time_ordered_ = true;
                    trajectory_overlay_cache_.invalidate();
                    timeline_hover_time_.reset();
                    hovered_loop_arc_.reset();
                    hovered_legend_bucket_.reset();
                    point_source_ = core::Tensor{};
                    point_colors_source_ = core::Tensor{};
                    trajectory_poses_.clear();
                    trajectory_points_ = 0;
                    trajectory_prefixes_.clear();
                    has_path_bounds_ = false;
                    displayed_bulk_.reset();
                    clearSlamLiveOverlayData(this);
                    scene->setPointCloudModified(true);
                    scene->notifyMutation(core::Scene::MutationType::MODEL_CHANGED, true);
                    return true;
                }
                return false;
            }

            std::optional<core::Scene::Transaction> transient_tx;
            if (transient_)
                transient_tx.emplace(*scene, true);

            bool created = false;
            if (!started_) {
                scene_ = scene;
                const auto is_transient_subtree = [&](const core::NodeId root_id) {
                    std::vector<core::NodeId> stack{root_id};
                    while (!stack.empty()) {
                        const core::NodeId current_id = stack.back();
                        stack.pop_back();
                        const auto* current = scene->getNodeById(current_id);
                        if (!current)
                            continue;
                        if (!current->transient || current->isExternalPreview())
                            return false;
                        stack.insert(stack.end(), current->children.begin(), current->children.end());
                    }
                    return true;
                };
                const auto companion_specs = [](const std::string& base) {
                    return std::array<std::pair<std::string, core::NodeType>, 5>{{
                        {base, core::NodeType::GROUP},
                        {base + " Depth", core::NodeType::POINTCLOUD},
                        {base + " Points", core::NodeType::POINTCLOUD},
                        {base + " Trajectory", core::NodeType::POINTCLOUD},
                        {base + " Cameras", core::NodeType::CAMERA_GROUP},
                    }};
                };
                if (transient_) {
                    // Never delete persistent or unrelated nodes during transient publication.
                    // Clean up only verified transient publisher-owned nodes; if a persistent
                    // node occupies a companion name, pick a non-colliding transient name.
                    auto can_use_base = [&](const std::string& candidate) {
                        for (const auto& [node_name, expected_type] : companion_specs(candidate)) {
                            const auto* existing = scene->getNode(node_name);
                            if (!existing)
                                continue;
                            if (existing->type != expected_type || !is_transient_subtree(existing->id))
                                return false;
                        }
                        return true;
                    };
                    std::string chosen = "Camera Tracking";
                    if (!can_use_base(chosen)) {
                        chosen = "Camera Tracking (Preview)";
                        for (size_t suffix = 2; !can_use_base(chosen); ++suffix)
                            chosen = std::format("Camera Tracking (Preview {})", suffix);
                    }
                    name_ = std::move(chosen);
                    for (const auto& [stale_name, expected_type] : companion_specs(name_)) {
                        const auto* existing = scene->getNode(stale_name);
                        if (existing && existing->type == expected_type && is_transient_subtree(existing->id))
                            scene->removeNodeById(existing->id);
                    }
                } else {
                    name_ = "Camera Tracking";
                    for (const auto& [stale_name, expected_type] : companion_specs(name_)) {
                        (void)expected_type;
                        if (scene->getNode(stale_name) != nullptr)
                            scene->removeNode(stale_name);
                    }
                }
                const auto root_id = scene->addGroup(name_);
                auto* root_node = scene->getNodeById(root_id);
                if (!root_node)
                    return false;
                if (transient_)
                    root_node->transient = true;
                root_ = root_node->uuid;
                auto cloud = std::make_shared<core::PointCloud>(
                    s->points.to(core::Device::CUDA), s->colors.to(core::Device::CUDA));
                cloud->render_cache_revision = 1;
                const auto point_id = scene->addPointCloud(name_ + " Points", std::move(cloud), root_id);
                auto* point_node = scene->getNodeById(point_id);
                if (!point_node)
                    return false;
                if (transient_)
                    point_node->transient = true;
                points_ = point_node->uuid;
                const auto camera_id = scene->addCameraGroup(name_ + " Cameras", root_id, 0);
                auto* camera_group = scene->getNodeById(camera_id);
                if (!camera_group)
                    return false;
                if (transient_)
                    camera_group->transient = true;
                cameras_ = camera_group->uuid;
                if (manager && manager->getContentType() == SceneManager::ContentType::Empty)
                    manager->changeContentType(SceneManager::ContentType::SplatFiles);
                if (const auto all_cameras = scene->getAllCamerasCached()) {
                    for (const auto& camera : *all_cameras)
                        next_camera_uid_ = std::max(next_camera_uid_, camera->uid() + 1);
                }
                started_ = true;
                created = true;
            }
            auto* node = scene->getNodeByUuid(points_);
            auto* group = scene->getNodeByUuid(cameras_);
            if (!node || !group)
                return created;

            // The sparse cloud can be the only visible input before depth arrives.
            if (node->point_cloud)
                node->point_cloud->prefer_linear_streaming = s->running;

            using LiveUpdates = decltype(session->takeViewportPoses(latest->frames));
            const auto live_updates = session ? session->takeViewportPoses(latest->frames) : LiveUpdates{};
            bool geometry_changed = created;
            display_down_camera_ = glm::vec3(slam::DisplayOrientation(s->display_rotation).displayDownInCamera());
            const auto alignment = s->outputAlignment();
            bool alignment_changed = false;
            if (alignment != published_alignment_) {
                if (auto* root = scene->getNodeByUuid(root_)) {
                    const auto delta = glm::mat4(glm::dmat4(glm::transpose(published_alignment_) * alignment));
                    scene->setNodeTransform(root->id, scene->getNodeTransform(root->id) * delta);
                    published_alignment_ = alignment;
                    alignment_changed = true;
                    lidar_bounds_valid_ = false;
                    geometry_changed = true;
                }
            }

            const double publish_now_s = steadyClockSec();
            const int cur_frame_id = latest->parallel_submap_active ? latest->followed_submap_index : -1;
            const bool frame_switched =
                has_published_frame_id_ &&
                (cur_frame_id != last_published_frame_id_ ||
                 latest->parallel_submap_active != last_parallel_submap_active_);
            const bool merged_global_arrived =
                has_published_frame_id_ && last_parallel_submap_active_ && !latest->parallel_submap_active;
            if (frame_switched) {
                live_pose_ease_.clear();
                trajectory_glide_active_ = false;
                trajectory_glide_from_.clear();
                loop_cues_.clear();
                prev_selected_landmark_keys_.clear();
                prev_selected_ray_keys_.clear();
                timeline_hover_time_.reset();
                hovered_loop_arc_.reset();
                trajectory_overlay_cache_.invalidate();
                last_loop_closures_ = latest->parallel_submap_active ? latest->followed_submap_loop_closures
                                                                     : latest->loop_closures;
                last_loop_arc_count_ = latest->parallel_submap_active ? latest->followed_submap_loop_arcs.size()
                                                                      : latest->loop_arcs.size();
                submap_transition_start_sec_ = publish_now_s;
                if (merged_global_arrived) {
                    merge_reveal_start_sec_ = publish_now_s;
                    auto& merged_trouble = worker_pose_trouble_flags_[-1];
                    bool migrated = false;
                    for (const auto& [wid, tmap] : worker_pose_trouble_flags_) {
                        if (wid < 0)
                            continue;
                        for (const auto& [pkey, flag] : tmap) {
                            if (flag != 0 && merged_trouble[pkey] == 0) {
                                merged_trouble[pkey] = flag;
                                migrated = true;
                            }
                        }
                    }
                    if (migrated)
                        ++pose_trouble_revision_;
                }
            }
            has_published_frame_id_ = true;
            last_parallel_submap_active_ = latest->parallel_submap_active;
            last_published_frame_id_ = cur_frame_id;

            // Update trajectory state BEFORE dense surface so ceiling anchors & local camera height are fresh;
            // sync the hidden Trajectory scene node AFTER Depth so Depth sits ahead of Trajectory in merge order.
            const auto trajectory_sync =
                updateTrajectoryState(*latest, scene, /*allow_pose_glide=*/!frame_switched, cur_frame_id, frame_switched);

            // Capture current live camera pose in map coordinates for spatial wavefront ripple.
            for (const auto& pose : latest->cameras) {
                if (pose.id == UINT32_MAX) {
                    live_cam_pos_map_ = glm::vec3(static_cast<float>(pose.center.x),
                                                  static_cast<float>(pose.center.y),
                                                  static_cast<float>(pose.center.z));
                    live_cam_fwd_map_ = glm::normalize(glm::vec3(static_cast<float>(pose.rotation[2][0]),
                                                                 static_cast<float>(pose.rotation[2][1]),
                                                                 static_cast<float>(pose.rotation[2][2])));
                    has_live_cam_map_ = true;
                    break;
                }
            }

            // Optional support arrays may be absent throughout a session. Pose-only
            // snapshots must not resample the sparse map in that case.
            const bool sparse_points_changed = !sameBuffer(cached_sparse_source_, s->points);
            const bool support_changed =
                !sameOptionalBuffer(cached_sparse_tracks_source_, s->point_track_lengths) ||
                !sameOptionalBuffer(cached_sparse_parallax_source_, s->point_parallax_deg);
            if (sparse_points_changed) {
                cached_sparse_span_.reset();
                sparse_outlier_keep_ = {};
                sparse_centroid_count_ = 0;
            }
            if ((sparse_points_changed || support_changed) &&
                s->points.is_valid() && s->points.ndim() == 2 && s->points.shape()[1] == 3) {
                LOG_TIMER_THRESHOLD("slam.publish.sparse_sample", 2.0);
                const size_t n_sp = s->points.shape()[0];
                const size_t stride = std::max<size_t>(1, n_sp / 6000);
                const auto sampled_pts = (stride > 1 ? s->points.slice(0, 0, n_sp, stride) : s->points)
                                             .as_device(core::Device::CPU)
                                             .contiguous();
                const size_t sample_n = sampled_pts.shape()[0];
                const bool have_tracks = s->point_track_lengths.is_valid() &&
                                         s->point_track_lengths.ndim() == 1 &&
                                         s->point_track_lengths.shape()[0] == n_sp &&
                                         s->point_track_lengths.dtype() == core::DataType::Int32;
                const bool have_parallax = s->point_parallax_deg.is_valid() &&
                                           s->point_parallax_deg.ndim() == 1 &&
                                           s->point_parallax_deg.shape()[0] == n_sp &&
                                           s->point_parallax_deg.dtype() == core::DataType::Float32;
                const core::Tensor trk_cpu =
                    have_tracks
                        ? (stride > 1 ? s->point_track_lengths.slice(0, 0, n_sp, stride) : s->point_track_lengths)
                              .as_device(core::Device::CPU)
                              .contiguous()
                        : core::Tensor{};
                const core::Tensor par_cpu =
                    have_parallax
                        ? (stride > 1 ? s->point_parallax_deg.slice(0, 0, n_sp, stride) : s->point_parallax_deg)
                              .as_device(core::Device::CPU)
                              .contiguous()
                        : core::Tensor{};
                const int32_t* trk_ptr = have_tracks ? trk_cpu.ptr<int32_t>() : nullptr;
                const float* par_ptr = have_parallax ? par_cpu.ptr<float>() : nullptr;
                const float* p = sampled_pts.ptr<float>();
                cached_sparse_map_pts_.clear();
                cached_sparse_support_.clear();
                cached_sparse_map_pts_.reserve(sample_n);
                cached_sparse_support_.reserve(sample_n);
                for (size_t i = 0; i < sample_n; ++i) {
                    const float x = p[3 * i + 0], y = p[3 * i + 1], z = p[3 * i + 2];
                    if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                        cached_sparse_map_pts_.emplace_back(x, y, z);
                        if (trk_ptr || par_ptr) {
                            const int32_t trk = trk_ptr ? trk_ptr[i] : 4;
                            const float par = par_ptr ? par_ptr[i] : std::numeric_limits<float>::quiet_NaN();
                            cached_sparse_support_.push_back(slamLandmarkSupportScore(trk, par));
                        } else {
                            cached_sparse_support_.push_back(0.75f);
                        }
                    }
                }
                cached_sparse_source_ = s->points;
                cached_sparse_tracks_source_ = s->point_track_lengths;
                cached_sparse_parallax_source_ = s->point_parallax_deg;
            }

            bool visibility_changed = false;
            const auto update_dense_occupancy = [&](const core::Tensor& dense_means, size_t prev_count, bool append) {
                if (!dense_means.is_valid() || dense_means.ndim() != 2 || dense_means.shape()[1] != 3 ||
                    dense_means.shape()[0] == 0) {
                    if (dense_has_points_ || !dense_occupancy_.empty() || dense_cell_inv_ > 0.0f) {
                        dense_occupancy_.clear();
                        dense_has_points_ = false;
                        dense_occupancy_dirty_ = false;
                        dense_cell_inv_ = 0.0f;
                        dense_grid_point_count_ = 0;
                        ++dense_cells_revision_;
                    }
                    return;
                }
                const size_t total = dense_means.shape()[0];
                dense_has_points_ = true;
                const bool incremental = append && dense_cell_inv_ > 0.0f && prev_count < total &&
                                         !dense_occupancy_dirty_ &&
                                         total <= std::max<size_t>(dense_grid_point_count_ * 2, 2048);
                if (!visual_options_.sparse_gap_fill) {
                    // No occupancy grid consumes the span. Defer its GPU reduction
                    // until a warp needs a scale check or gap fill is enabled.
                    displayed_depth_span_.reset();
                    dense_cell_inv_ = 0.0f;
                    dense_grid_point_count_ = 0;
                    dense_occupancy_.clear();
                    dense_occupancy_dirty_ = true;
                    ++dense_cells_revision_;
                    return;
                }
                if (incremental && !dense_occupancy_.empty()) {
                    const auto delta = dense_means.slice(0, prev_count, total);
                    dense_occupancy_.insert_points(delta, delta.stream());
                    if (dense_occupancy_.had_overflow()) {
                        LOG_WARN("Dense voxel occupancy table saturated during incremental append at {} points "
                                 "(capacity {}); disabling sparse occupancy filter for this revision",
                                 total, dense_occupancy_.capacity());
                        dense_occupancy_.clear();
                    }
                    ++dense_cells_revision_;
                    return;
                }
                LOG_TIMER_THRESHOLD("slam.publish.occupancy_rebuild", 2.0);
                const float span = finiteSpan(dense_means);
                displayed_depth_span_ = span;
                if (!(span > 1e-4f) || !std::isfinite(span)) {
                    dense_occupancy_.clear();
                    dense_occupancy_dirty_ = false;
                    dense_cell_inv_ = 0.0f;
                    dense_grid_point_count_ = 0;
                    ++dense_cells_revision_;
                    return;
                }
                dense_cell_inv_ = 300.0f / span;
                dense_occupancy_.reset(std::min<size_t>(total, 4000000), dense_cell_inv_,
                                       dense_means.device(), dense_means.stream());
                dense_occupancy_.insert_points(dense_means, dense_means.stream());
                if (dense_occupancy_.had_overflow()) {
                    LOG_WARN("Dense voxel occupancy table saturated at {} points (capacity {}); "
                             "disabling sparse occupancy filter for this revision",
                             total, dense_occupancy_.capacity());
                    dense_occupancy_.clear();
                }
                dense_occupancy_dirty_ = false;
                dense_grid_point_count_ = total;
                ++dense_cells_revision_;
            };
            const auto upload_sparse = [&](bool force_recolor) {
                LOG_TIMER_THRESHOLD("slam.publish.sparse_filter", 2.0);
                if (!force_recolor && !support_changed &&
                    sameBuffer(point_source_, s->points) && sameBuffer(point_colors_source_, s->colors) &&
                    sparse_dense_cells_revision_ == dense_cells_revision_ &&
                    (color_mode_ != SlamColorMode::LidarHeight || (!alignment_changed && display_visuals_applied_))) {
                    return;
                }
                auto* sparse_node = scene->getNodeByUuid(points_);
                if (!sparse_node || !sparse_node->point_cloud ||
                    !s->points.is_valid() || !s->colors.is_valid() ||
                    s->points.shape().rank() != 2 || s->points.shape()[1] != 3 ||
                    s->colors.shape().rank() != 2 || s->colors.shape()[1] != 3) {
                    return;
                }
                if (!visual_options_.sparse_gap_fill && dense_has_points_) {
                    if (sparse_node->visible) {
                        scene->setNodeVisibility(sparse_node->name, false);
                        sparse_auto_hidden_ = true;
                        visibility_changed = true;
                    }
                    point_source_ = s->points;
                    point_colors_source_ = s->colors;
                    sparse_dense_cells_revision_ = dense_cells_revision_;
                    return;
                }
                if (visual_options_.sparse_gap_fill && dense_has_points_ && dense_occupancy_dirty_ &&
                    depth_source_.is_valid() && depth_source_.shape()[0] > 0) {
                    const auto& occ_pts = cachedGpuTensor(
                        depth_source_, depth_source_gpu_cache_, depth_source_gpu_key_, depth_source_gpu_count_);
                    update_dense_occupancy(occ_pts, 0, false);
                }
                const size_t point_count = std::min(s->points.shape()[0], s->colors.shape()[0]);
                if (point_count == 0) {
                    point_source_ = s->points;
                    point_colors_source_ = s->colors;
                    sparse_dense_cells_revision_ = dense_cells_revision_;
                    return;
                }
                const auto& pts_gpu_full = cachedGpuTensor(
                    s->points, sparse_points_gpu_cache_, sparse_points_gpu_key_, sparse_points_gpu_count_);
                const auto& cols_gpu_full = cachedGpuTensor(
                    s->colors, sparse_colors_gpu_cache_, sparse_colors_gpu_key_, sparse_colors_gpu_count_);
                const core::Tensor pts_gpu =
                    (pts_gpu_full.shape()[0] == point_count ? pts_gpu_full : pts_gpu_full.slice(0, 0, point_count))
                        .as_dtype(core::DataType::Float32)
                        .contiguous();
                const core::Tensor cols_gpu =
                    (cols_gpu_full.shape()[0] == point_count ? cols_gpu_full : cols_gpu_full.slice(0, 0, point_count))
                        .as_dtype(core::DataType::Float32)
                        .contiguous();
                const bool have_tracks = s->point_track_lengths.is_valid() &&
                                         s->point_track_lengths.ndim() == 1 &&
                                         s->point_track_lengths.shape()[0] == point_count &&
                                         s->point_track_lengths.dtype() == core::DataType::Int32;
                const bool have_parallax = s->point_parallax_deg.is_valid() &&
                                           s->point_parallax_deg.ndim() == 1 &&
                                           s->point_parallax_deg.shape()[0] == point_count &&
                                           s->point_parallax_deg.dtype() == core::DataType::Float32;

                // Occupancy can change independently of the immutable sparse positions.
                if (sparse_centroid_count_ != point_count) {
                    const auto mean_cpu = pts_gpu.mean(0).as_device(core::Device::CPU).contiguous();
                    const float* mptr = mean_cpu.ptr<float>();
                    sparse_node->centroid = glm::vec3(mptr[0], mptr[1], mptr[2]);
                    sparse_centroid_count_ = point_count;
                }

                core::Tensor mod_cols_gpu = cols_gpu;
                if (have_tracks || have_parallax) {
                    const core::Tensor track_u =
                        have_tracks
                            ? s->point_track_lengths.as_device(core::Device::CUDA)
                                  .as_dtype(core::DataType::Float32)
                                  .sub(2.0f)
                                  .div(5.0f)
                                  .clamp(0.0f, 1.0f)
                            : core::Tensor::full({point_count}, 0.4f, core::Device::CUDA, core::DataType::Float32);
                    core::Tensor para_u;
                    if (have_parallax) {
                        const auto par_g = s->point_parallax_deg.as_device(core::Device::CUDA)
                                               .as_dtype(core::DataType::Float32)
                                               .contiguous();
                        para_u = core::Tensor::where(
                            par_g.isfinite(),
                            par_g.sub(1.0f).div(6.0f).clamp(0.0f, 1.0f),
                            core::Tensor::full({1}, 0.5f, core::Device::CUDA, core::DataType::Float32));
                    } else {
                        para_u = core::Tensor::full({point_count}, 0.5f, core::Device::CUDA, core::DataType::Float32);
                    }
                    const auto sf =
                        track_u.mul(0.60f).add(para_u.mul(0.40f)).clamp(0.0f, 1.0f).mul(0.58f).add(0.42f);
                    mod_cols_gpu = cols_gpu.mul(sf.unsqueeze(1)).clamp(0.0f, 1.0f);
                }

                core::Tensor upload_pts;
                core::Tensor upload_rgb_gpu;
                size_t kept_count = point_count;
                const bool filter_dense = !dense_occupancy_.empty() && dense_cell_inv_ > 0.0f;
                const bool filter_far_outliers = point_count >= 200;
                if (filter_dense || filter_far_outliers) {
                    const bool reuse_outliers = sparse_outlier_keep_.is_valid() &&
                                                sparse_outlier_keep_.numel() == point_count;
                    core::Tensor keep_mask = reuse_outliers ? sparse_outlier_keep_ : pts_gpu.isfinite().all(1);
                    if (filter_far_outliers && !reuse_outliers) {
                        const auto q = core::compute_sampled_xyz_bounds(pts_gpu, 4096, 0.02f, 0.98f);
                        if (q.valid && q.valid_count >= 32) {
                            std::vector<float> lo_v(3), hi_v(3);
                            for (int a = 0; a < 3; ++a) {
                                const float pad = std::max(1.5f * (q.q_high[a] - q.q_low[a]), 0.1f);
                                lo_v[a] = q.q_low[a] - pad;
                                hi_v[a] = q.q_high[a] + pad;
                            }
                            const auto lo_t = core::Tensor::from_vector(lo_v, {1, 3}, core::Device::CUDA);
                            const auto hi_t = core::Tensor::from_vector(hi_v, {1, 3}, core::Device::CUDA);
                            keep_mask = keep_mask.logical_and(
                                pts_gpu.ge(lo_t).logical_and(pts_gpu.le(hi_t)).all(1));
                        }
                        // Ceiling and dense occupancy remain dynamic and are applied below.
                        sparse_outlier_keep_ = keep_mask;
                    }
                    if (ceiling_cut_active_ && ceiling_anchor_count_ > 0) {
                        const glm::vec3 up_map = gravityUpInMap(published_alignment_);
                        const auto up_col = core::Tensor::from_vector(
                            {up_map.x, up_map.y, up_map.z}, {3, 1}, core::Device::CUDA);
                        const auto up_row = up_col.reshape({1, 3});
                        const size_t n_anc = static_cast<size_t>(ceiling_anchor_count_);
                        std::vector<float> anc_xyz(n_anc * 3), anc_h(n_anc);
                        for (size_t a = 0; a < n_anc; ++a) {
                            anc_xyz[3 * a + 0] = ceiling_anchors_[a][0];
                            anc_xyz[3 * a + 1] = ceiling_anchors_[a][1];
                            anc_xyz[3 * a + 2] = ceiling_anchors_[a][2];
                            anc_h[a] = ceiling_anchors_[a][3];
                        }
                        const auto anc_t = core::Tensor::from_vector(anc_xyz, {n_anc, 3}, core::Device::CUDA);
                        const auto anc_h_t = core::Tensor::from_vector(anc_h, {n_anc}, core::Device::CUDA);
                        const auto anc_up = anc_t.matmul(up_col);
                        const auto anc_horiz = anc_t.sub(anc_up.matmul(up_row));
                        const auto anc_horiz_sq =
                            anc_horiz.mul(anc_horiz).sum(1).reshape({1, static_cast<int>(n_anc)});
                        const auto anc_horiz_t = anc_horiz.transpose(0, 1).contiguous();
                        const std::array<int, 1> axis1{1};
                        constexpr size_t kTile = 65536;
                        auto ceil_keep = core::Tensor::empty({point_count}, core::Device::CUDA, core::DataType::Bool);
                        for (size_t off = 0; off < point_count; off += kTile) {
                            const size_t end = std::min(point_count, off + kTile);
                            const auto tile_pts = pts_gpu.slice(0, off, end);
                            const auto tile_h = tile_pts.matmul(up_col);
                            const auto tile_horiz = tile_pts.sub(tile_h.matmul(up_row));
                            const auto tile_sq = tile_horiz.mul(tile_horiz).sum(1, true);
                            const auto d2 = tile_sq.add(anc_horiz_sq).sub(tile_horiz.matmul(anc_horiz_t).mul(2.0f));
                            const auto best_idx = d2.argmin(axis1).as_dtype(core::DataType::Int32);
                            const auto local_h = anc_h_t.index_select(0, best_idx);
                            const auto ok = tile_h.squeeze(1).sub(local_h).le(ceiling_cut_dh_);
                            ceil_keep.slice(0, off, end).copy_from(ok);
                        }
                        keep_mask = keep_mask.logical_and(ceil_keep);
                    }
                    if (filter_dense) {
                        const auto occ_mask = dense_occupancy_.query_occupied(pts_gpu, 1);
                        if (occ_mask.is_valid() && occ_mask.numel() == point_count) {
                            keep_mask = keep_mask.logical_and(occ_mask.logical_not());
                        }
                    }
                    const auto clamped_cols = (have_tracks || have_parallax) ? mod_cols_gpu : mod_cols_gpu.clamp(0.0f, 1.0f);
                    const std::array<core::Tensor, 2> planes{pts_gpu, clamped_cols};
                    auto compacted = core::compact_rows_multi_by_mask(planes, keep_mask);
                    upload_pts = std::move(compacted[0]);
                    upload_rgb_gpu = std::move(compacted[1]);
                    kept_count = upload_pts.is_valid() ? upload_pts.shape()[0] : 0;
                    if (kept_count == 0) {
                        if (sparse_node->visible) {
                            scene->setNodeVisibility(sparse_node->name, false);
                            sparse_auto_hidden_ = true;
                            visibility_changed = true;
                        }
                        point_source_ = s->points;
                        point_colors_source_ = s->colors;
                        sparse_dense_cells_revision_ = dense_cells_revision_;
                        return;
                    }
                } else {
                    upload_pts = pts_gpu;
                    upload_rgb_gpu = mod_cols_gpu;
                }
                if (sparse_auto_hidden_) {
                    sparse_auto_hidden_ = false;
                    if (!sparse_node->visible) {
                        scene->setNodeVisibility(sparse_node->name, true);
                        visibility_changed = true;
                    }
                }
                sparse_node->point_cloud->means = std::move(upload_pts);
                if (color_mode_ == SlamColorMode::LidarHeight) {
                    const bool compute_bounds = !lidar_bounds_valid_;
                    sparse_node->point_cloud->colors = buildLidarHeightColors(
                        sparse_node->point_cloud->means, published_alignment_, trajectory_poses_,
                        lidar_h_lo_, lidar_h_hi_, compute_bounds);
                    if (compute_bounds)
                        lidar_bounds_valid_ = true;
                } else {
                    sparse_node->point_cloud->colors = upload_rgb_gpu;
                }
                sparse_node->gaussian_count = kept_count;
                sparse_node->payload_diverged = true;
                point_source_ = s->points;
                point_colors_source_ = s->colors;
                sparse_filtered_colors_source_ = std::move(upload_rgb_gpu);
                sparse_dense_cells_revision_ = dense_cells_revision_;
                // Always assign a non-zero monotonic revision so SceneManager does not treat
                // revision == 0 as permanently dirty and re-copy the entire cloud every frame.
                sparse_node->point_cloud->recordRenderDirtyRange(++next_sparse_cloud_revision_, 0);
                scene->setPointCloudModified(true);
            };
            const bool have_displayed_surface = scene->getNodeByUuid(depth_) != nullptr;
            const size_t raw_depth_rows = safeFloat32Vec3Rows(s->depth_points);
            const bool snapshot_depth_tensors_valid =
                raw_depth_rows > 0 && hasExactFloat32Vec3(s->depth_colors, raw_depth_rows);
            const size_t snapshot_depth_count = snapshot_depth_tensors_valid ? raw_depth_rows : size_t{0};
            if (s->depth_points.is_valid() && s->depth_points.numel() > 0 && !snapshot_depth_tensors_valid) {
                LOG_WARN("SlamScenePublisher: skipping dense surface with mismatched/invalid position or color tensor");
            }
            const bool snapshot_depth_mismatched =
                (snapshot_depth_count > 0 && s->map_warp_epoch != s->depth_warp_epoch) ||
                (s->depth_surface_stale && !s->running);
            const bool displayed_depth_mismatched =
                snapshot_depth_mismatched ||
                (have_displayed_surface && snapshot_depth_count == 0 &&
                 displayed_surface_warp_epoch_ != s->map_warp_epoch);
            if (displayed_depth_mismatched) {
                const auto scale_compatible = [&] {
                    if (!displayed_depth_span_)
                        displayed_depth_span_ = finiteSpan(depth_source_);
                    if (!cached_sparse_span_)
                        cached_sparse_span_ = finiteSpan(s->points);
                    const float depth_span = *displayed_depth_span_;
                    const float sparse_span = *cached_sparse_span_;
                    return !(depth_span > 1e-3f && sparse_span > 1e-3f) ||
                           (sparse_span / depth_span >= 0.45f && sparse_span / depth_span <= 2.2f);
                };
                const size_t existing_depth_n = safeFloat32Vec3Rows(depth_source_);
                const bool dim_instead_of_hide =
                    s->running && !frame_switched && have_displayed_surface && snapshot_depth_count > 0 &&
                    s->map_warp_epoch != s->depth_warp_epoch && existing_depth_n > 0 &&
                    hasExactFloat32Vec3(depth_colors_source_, existing_depth_n) && scale_compatible();
                if (dim_instead_of_hide) {
                    // Loop-closure map warp while running: keep dense cloud anchored and apply ONE single
                    // color-only desaturated dim pass per warp epoch instead of hiding the map like a dropout.
                    if (!depth_loop_dimmed_ || depth_loop_dimmed_epoch_ != s->map_warp_epoch) {
                        depth_loop_dimmed_ = true;
                        depth_loop_dimmed_epoch_ = s->map_warp_epoch;
                        wave_cohorts_.clear();
                        wave_active_until_sec_ = 0.0;
                        wave_needs_settle_pass_ = false;
                        wave_needs_settle_on_show_ = false;
                        if (auto* depth_node = scene->getNodeByUuid(depth_); depth_node && depth_node->point_cloud) {
                            const size_t n = existing_depth_n;
                            const auto& src_pts_gpu = cachedGpuTensor(
                                depth_source_, depth_source_gpu_cache_, depth_source_gpu_key_, depth_source_gpu_count_);
                            const auto& src_cols_gpu = cachedGpuTensor(
                                depth_colors_source_, depth_colors_gpu_cache_, depth_colors_gpu_key_, depth_colors_gpu_count_);
                            const core::Tensor src_nrms_gpu =
                                hasExactFloat32Vec3(depth_normals_source_, n)
                                    ? cachedGpuTensor(depth_normals_source_, depth_normals_gpu_cache_,
                                                      depth_normals_gpu_key_, depth_normals_gpu_count_)
                                    : core::Tensor{};
                            const cudaStream_t stream = src_pts_gpu.stream();
                            const bool reuse_display_pts =
                                isValidFloat32Vec3(depth_display_points_storage_, n) &&
                                depth_node->point_cloud->means.is_valid() &&
                                depth_node->point_cloud->means.data_ptr() == depth_display_points_storage_.data_ptr() &&
                                depth_node->point_cloud->means.shape()[0] == n;
                            const bool write_pts = !reuse_display_pts;
                            if (write_pts)
                                ensureVec3Capacity(depth_display_points_storage_, n, 0, stream);
                            ensureVec3Capacity(depth_display_colors_storage_, n, 0, stream);
                            if (runSurfaceDisplayKernel(src_pts_gpu, src_cols_gpu, src_nrms_gpu, 0, n, elapsedSec(),
                                                        /*allow_scan_wave=*/false, /*surface_dim=*/0.55f,
                                                        /*write_positions=*/write_pts)) {
                                if (write_pts) {
                                    depth_node->point_cloud->means =
                                        residentPrefix(depth_display_points_storage_, n, "slam.display_points");
                                }
                                depth_node->point_cloud->colors =
                                    residentPrefix(depth_display_colors_storage_, n, "slam.display_colors");
                                if (write_pts) {
                                    depth_node->point_cloud->recordRenderDirtyRange(
                                        depth_node->point_cloud->render_cache_revision + 1, 0);
                                } else {
                                    depth_node->point_cloud->recordRenderColorDirtyRange(
                                        depth_node->point_cloud->render_cache_revision + 1, 0);
                                }
                                depth_node->payload_diverged = true;
                                scene->setPointCloudModified(true);
                                geometry_changed = true;
                            }
                        }
                    }
                } else {
                    depth_loop_dimmed_ = false;
                    depth_loop_dimmed_epoch_ = UINT64_MAX;
                    if (auto* depth_node = scene->getNodeByUuid(depth_); depth_node && depth_node->visible) {
                        scene->setNodeVisibility(depth_node->name, false);
                        depth_auto_hidden_ = true;
                        visibility_changed = true;
                    }
                    if (dense_has_points_ || !dense_occupancy_.empty() || dense_cell_inv_ > 0.0f) {
                        dense_occupancy_.clear();
                        dense_has_points_ = false;
                        dense_occupancy_dirty_ = false;
                        dense_cell_inv_ = 0.0f;
                        dense_grid_point_count_ = 0;
                        ++dense_cells_revision_;
                    }
                }
            }
            const auto sparse_finished_ns = steadyClockNs();

            const bool newer_depth_surface =
                !have_displayed_surface || s->depth_revision != displayed_surface_revision_ ||
                (s->depth_points.device() == core::Device::CUDA && s->depth_updates != depth_sequence_);
            const bool need_restore_hidden_depth =
                !snapshot_depth_mismatched && (depth_auto_hidden_ || depth_loop_dimmed_) &&
                have_displayed_surface && snapshot_depth_count > 0;
            if (publish_dense && !snapshot_depth_mismatched && snapshot_depth_tensors_valid && snapshot_depth_count > 0 &&
                (!s->depth_surface_stale || newer_depth_surface) &&
                (!sameBuffer(depth_source_, s->depth_points) ||
                 (s->depth_points.device() == core::Device::CUDA && s->depth_updates != depth_sequence_) ||
                 alignment_changed || !display_visuals_applied_ || need_restore_hidden_depth)) {
                LOG_TIMER_THRESHOLD("slam.publish.depth", 2.0);
                const bool was_loop_dimmed = depth_loop_dimmed_;
                depth_loop_dimmed_ = false;
                depth_loop_dimmed_epoch_ = UINT64_MAX;
                wave_needs_settle_on_show_ = false;
                const bool native = s->depth_points.external_storage_kind() == "slam.native_dense";
                const size_t prev_count = safeFloat32Vec3Rows(depth_source_);
                const auto src_pts_gpu = s->depth_points.device() == core::Device::CUDA
                                             ? s->depth_points
                                             : s->depth_points.to(core::Device::CUDA);
                const auto src_cols_gpu = s->depth_colors.device() == core::Device::CUDA
                                              ? s->depth_colors
                                              : s->depth_colors.to(core::Device::CUDA);
                const auto src_nrms_gpu =
                    hasExactFloat32Vec3(s->depth_normals, snapshot_depth_count)
                        ? (s->depth_normals.device() == core::Device::CUDA
                               ? s->depth_normals
                               : s->depth_normals.to(core::Device::CUDA))
                        : core::Tensor{};

                // Periodically refresh scale-invariant auto indoor ceiling detection (~every 1.5s or on reset).
                // On finalization (!s->running), disable live-only auto ceiling NaN culling so saved .licht
                // projects and downstream training never receive NaN-punched geometry.
                const double now_s = steadyClockSec();
                bool ceiling_params_changed = false;
                if (cutaway_mode_ == SlamCutawayMode::Off ||
                    (cutaway_mode_ == SlamCutawayMode::Auto && !s->running)) {
                    if (ceiling_cut_active_) {
                        ceiling_cut_active_ = false;
                        ceiling_params_changed = true;
                    }
                } else if (!trajectory_poses_.empty() &&
                           (!have_displayed_surface || alignment_changed ||
                            (cutaway_mode_ == SlamCutawayMode::On && !ceiling_cut_active_) ||
                            (now_s - last_ceiling_analysis_sec_) >= 1.5)) {
                    const glm::vec3 up = gravityUpInMap(published_alignment_);
                    ceiling_anchor_count_ = sampleCeilingAnchors(trajectory_poses_, up, ceiling_anchors_);
                    const auto analysis = analyzeIndoorCeiling(
                        src_pts_gpu, src_nrms_gpu, up, ceiling_anchors_, ceiling_anchor_count_, ceiling_cut_active_);
                    last_ceiling_analysis_sec_ = now_s;
                    if (analysis.h_cam > 0.0f)
                        scene_h_cam_ = analysis.h_cam;
                    const bool want_active =
                        cutaway_mode_ == SlamCutawayMode::On ? (ceiling_anchor_count_ > 0) : analysis.detected;
                    const float target_cut = analysis.detected ? analysis.cut_dh : (0.55f * scene_h_cam_);
                    const float target_soft = analysis.detected ? analysis.soft_dh : (0.38f * scene_h_cam_);
                    if (want_active != ceiling_cut_active_ ||
                        (want_active && std::abs(target_cut - ceiling_cut_dh_) > 0.06f * scene_h_cam_)) {
                        ceiling_cut_active_ = want_active;
                        if (want_active) {
                            ceiling_cut_dh_ = target_cut;
                            ceiling_soft_dh_ = target_soft;
                        }
                        ceiling_params_changed = true;
                    }
                }

                bool lidar_bounds_shifted = false;
                if (color_mode_ == SlamColorMode::LidarHeight && lidar_bounds_valid_ &&
                    (now_s - last_lidar_bounds_sec_) >= 2.0) {
                    float cand_lo = lidar_h_lo_;
                    float cand_hi = lidar_h_hi_;
                    computeLidarBounds(src_pts_gpu, published_alignment_, trajectory_poses_, cand_lo, cand_hi);
                    last_lidar_bounds_sec_ = now_s;
                    lidar_bounds_point_count_ = snapshot_depth_count;
                    const float span = std::max(1e-2f, lidar_h_hi_ - lidar_h_lo_);
                    if (std::abs(cand_lo - lidar_h_lo_) > 0.06f * span ||
                        std::abs(cand_hi - lidar_h_hi_) > 0.06f * span) {
                        lidar_h_lo_ = cand_lo;
                        lidar_h_hi_ = cand_hi;
                        lidar_bounds_shifted = true;
                    }
                }

                const bool processed = usesProcessedDisplayBuffer();
                const bool can_append =
                    native && !was_loop_dimmed && depth_source_.is_valid() && depth_generation_ == s->depth_revision &&
                    depth_sequence_ < s->depth_updates && prev_count <= snapshot_depth_count &&
                    !alignment_changed && display_visuals_applied_ && !ceiling_params_changed &&
                    !lidar_bounds_shifted &&
                    (!processed || (depth_display_points_storage_.is_valid() &&
                                    depth_display_colors_storage_.is_valid() &&
                                    depth_display_points_storage_.shape()[0] >= prev_count &&
                                    depth_display_colors_storage_.shape()[0] >= prev_count)) &&
                    (color_mode_ != SlamColorMode::LidarHeight || lidar_bounds_valid_);

                const size_t pending_depth_update_points = snapshot_depth_count - (can_append ? prev_count : 0);
                // Automatically attenuate wavefront peak tint on very large publication batches so
                // true photographic RGB stays clean without washing out the room.
                const float batch_u = std::clamp(
                    (static_cast<float>(pending_depth_update_points) - 25000.0f) / 125000.0f, 0.0f, 1.0f);
                wave_peak_intensity_ = 0.58f - 0.14f * batch_u;
                const size_t pending_depth_upload_bytes =
                    s->depth_points.device() == core::Device::CUDA ? 0 : snapshot_depth_count * 6 * sizeof(float);

                auto* depth_node = scene->getNodeByUuid(depth_);
                auto cloud = can_append && depth_node && depth_node->point_cloud
                                 ? depth_node->point_cloud
                                 : std::make_shared<core::PointCloud>();

                const size_t new_count = snapshot_depth_count;
                const float now_el = elapsedSec();

                size_t render_dirty_begin = 0;
                size_t overflow_settled_begin = std::numeric_limits<size_t>::max();
                bool surface_kernel_ok = true;
                if (processed) {
                    if (color_mode_ == SlamColorMode::LidarHeight &&
                        (!lidar_bounds_valid_ || (!can_append && !lidar_bounds_shifted))) {
                        computeLidarBounds(src_pts_gpu, published_alignment_, trajectory_poses_,
                                           lidar_h_lo_, lidar_h_hi_);
                        lidar_bounds_valid_ = true;
                        last_lidar_bounds_sec_ = now_s;
                        lidar_bounds_point_count_ = new_count;
                    }
                    if (ceiling_cut_active_ && !trajectory_poses_.empty()) {
                        ceiling_anchor_count_ =
                            sampleCeilingAnchors(trajectory_poses_, gravityUpInMap(published_alignment_), ceiling_anchors_);
                    }

                    const size_t keep_prefix = can_append ? prev_count : 0;
                    const cudaStream_t depth_stream = src_pts_gpu.stream();
                    ensureVec3Capacity(depth_display_points_storage_, new_count, keep_prefix, depth_stream);
                    ensureVec3Capacity(depth_display_colors_storage_, new_count, keep_prefix, depth_stream);

                    // Non-incremental full replacements without slam.native_dense compute settled display
                    // buffers ONCE synchronously (never starting a 1.88 s 30 Hz full-cloud animation loop).
                    bool allow_scan_wave = visual_options_.scan_wavefront && s->running && (can_append || native);
                    if (allow_scan_wave && color_mode_ == SlamColorMode::LiveRgb) {
                        ensureScalarCapacity(depth_birth_times_storage_, new_count, keep_prefix, depth_stream);
                    } else if (depth_birth_times_storage_.is_valid() && !s->running) {
                        depth_birth_times_storage_ = core::Tensor{};
                    }
                    const bool had_active_wave = wave_needs_settle_pass_ || now_s <= wave_active_until_sec_;
                    const size_t dirty_wave_begin =
                        had_active_wave ? std::min(wave_active_begin_, prev_count) : prev_count;
                    if (!allow_scan_wave) {
                        wave_cohorts_.clear();
                        wave_active_begin_ = new_count;
                        wave_active_until_sec_ = 0.0;
                        wave_needs_settle_pass_ = false;
                        wave_needs_settle_on_show_ = false;
                    } else if (color_mode_ == SlamColorMode::LiveRgb) {
                        SlamWavefrontInitParams wave{};
                        wave.cam_pos = {live_cam_pos_map_.x, live_cam_pos_map_.y, live_cam_pos_map_.z};
                        wave.cam_fwd = {live_cam_fwd_map_.x, live_cam_fwd_map_.y, live_cam_fwd_map_.z};
                        wave.now_sec = now_el;
                        wave.max_wave_dist = std::clamp(scene_h_cam_ * 2.8f, 1.0f, 16.0f);
                        wave.max_ripple_delay_sec = 0.24f;
                        const size_t wave_tail_floor =
                            new_count > kMaxWaveAnimatedPoints ? (new_count - kMaxWaveAnimatedPoints) : size_t{0};
                        if (can_append && new_count > prev_count) {
                            const size_t wave_init_begin = std::max(prev_count, wave_tail_floor);
                            if (wave_init_begin > prev_count)
                                depth_birth_times_storage_.slice(0, prev_count, wave_init_begin).fill_(-1000.0f);
                            wave.begin = wave_init_begin;
                            wave.end = new_count;
                            wave.only_forward_cone = false;
                            const auto pts_c = src_pts_gpu.contiguous();
                            const cudaError_t werr = launchSlamInitBirthTimes(
                                pts_c.ptr<float>(), depth_birth_times_storage_.ptr<float>(), wave, depth_stream);
                            if (werr != cudaSuccess) {
                                LOG_ERROR("SlamScenePublisher: launchSlamInitBirthTimes failed: {}",
                                          cudaGetErrorString(werr));
                                depth_birth_times_storage_.slice(0, prev_count, new_count).fill_(-1000.0f);
                                allow_scan_wave = false;
                                wave_cohorts_.clear();
                                wave_active_begin_ = new_count;
                                wave_active_until_sec_ = 0.0;
                                wave_needs_settle_pass_ = false;
                            } else {
                                // Cap animated wavefront window to kMaxWaveAnimatedPoints; settle any overflow once
                                // and preserve its earliest offset in the published dirty range.
                                if (had_active_wave && wave_active_begin_ < wave_tail_floor && wave_tail_floor > 0) {
                                    const size_t settle_end = std::min(wave_tail_floor, prev_count);
                                    if (settle_end > wave_active_begin_) {
                                        overflow_settled_begin = std::min(overflow_settled_begin, wave_active_begin_);
                                        depth_birth_times_storage_.slice(0, wave_active_begin_, settle_end).fill_(-1000.0f);
                                        surface_kernel_ok =
                                            runSurfaceDisplayKernel(src_pts_gpu, src_cols_gpu, src_nrms_gpu,
                                                                    wave_active_begin_, settle_end, now_el,
                                                                    /*allow_scan_wave=*/false, /*surface_dim=*/0.0f,
                                                                    /*write_positions=*/false) &&
                                            surface_kernel_ok;
                                    }
                                    while (!wave_cohorts_.empty() && wave_cohorts_.front().first <= wave_tail_floor)
                                        wave_cohorts_.pop_front();
                                    wave_active_begin_ = wave_tail_floor;
                                }
                                wave_cohorts_.emplace_back(new_count, now_s + 1.88);
                                wave_active_begin_ = std::max(wave_tail_floor, std::min(wave_active_begin_, wave_init_begin));
                                wave_active_until_sec_ = now_s + 1.88;
                                wave_needs_settle_pass_ = true;
                            }
                        } else if (!can_append) {
                            const size_t wave_init_begin = wave_tail_floor;
                            if (wave_init_begin > 0)
                                depth_birth_times_storage_.slice(0, 0, wave_init_begin).fill_(-1000.0f);
                            wave.begin = wave_init_begin;
                            wave.end = new_count;
                            // On first reveal, shimmer the initial view; on later full rebuilds, shimmer only
                            // the live forward cone so already-reconstructed rooms never flash solid cyan.
                            wave.only_forward_cone = (prev_count > 0 && has_live_cam_map_);
                            const auto pts_c = src_pts_gpu.contiguous();
                            const cudaError_t werr = launchSlamInitBirthTimes(
                                pts_c.ptr<float>(), depth_birth_times_storage_.ptr<float>(), wave, depth_stream);
                            if (werr != cudaSuccess) {
                                LOG_ERROR("SlamScenePublisher: launchSlamInitBirthTimes failed: {}",
                                          cudaGetErrorString(werr));
                                depth_birth_times_storage_.slice(0, 0, new_count).fill_(-1000.0f);
                                allow_scan_wave = false;
                                wave_cohorts_.clear();
                                wave_active_begin_ = new_count;
                                wave_active_until_sec_ = 0.0;
                                wave_needs_settle_pass_ = false;
                            } else {
                                wave_cohorts_.clear();
                                wave_cohorts_.emplace_back(new_count, now_s + 1.88);
                                wave_active_begin_ = wave_init_begin;
                                wave_active_until_sec_ = now_s + 1.88;
                                wave_needs_settle_pass_ = true;
                            }
                        }
                    }

                    if (can_append) {
                        const size_t color_prefix_begin =
                            allow_scan_wave
                                ? (color_mode_ == SlamColorMode::LiveRgb ? std::min(wave_active_begin_, prev_count)
                                                                         : prev_count)
                                : dirty_wave_begin;
                        render_dirty_begin = std::min({color_prefix_begin, prev_count, overflow_settled_begin});
                        // Update existing animated prefix colors WITHOUT re-running cutaway or touching positions.
                        if (color_prefix_begin < prev_count) {
                            surface_kernel_ok =
                                runSurfaceDisplayKernel(src_pts_gpu, src_cols_gpu, src_nrms_gpu,
                                                        color_prefix_begin, prev_count, now_el, allow_scan_wave,
                                                        /*surface_dim=*/0.0f, /*write_positions=*/false) &&
                                surface_kernel_ok;
                        }
                        // Compute geometry + cutaway + colors ONLY for the newly appended points [prev_count, new_count).
                        if (new_count > prev_count) {
                            surface_kernel_ok =
                                runSurfaceDisplayKernel(src_pts_gpu, src_cols_gpu, src_nrms_gpu,
                                                        prev_count, new_count, now_el, allow_scan_wave,
                                                        /*surface_dim=*/0.0f, /*write_positions=*/true) &&
                                surface_kernel_ok;
                        }
                        if (allow_scan_wave && color_mode_ == SlamColorMode::LiveRgb)
                            advanceSettledWaveCohorts(now_s, new_count);
                    } else {
                        render_dirty_begin = 0;
                        surface_kernel_ok = runSurfaceDisplayKernel(
                            src_pts_gpu, src_cols_gpu, src_nrms_gpu, 0, new_count, now_el, allow_scan_wave,
                            /*surface_dim=*/0.0f, /*write_positions=*/true);
                    }

                    if (surface_kernel_ok) {
                        // The publication already shaded the active wave at now_s.
                        if (allow_scan_wave && color_mode_ == SlamColorMode::LiveRgb)
                            last_wave_tick_sec_ = now_s;
                        cloud->means = residentPrefix(depth_display_points_storage_, new_count, "slam.display_points");
                        cloud->colors = residentPrefix(depth_display_colors_storage_, new_count, "slam.display_colors");
                    }
                } else {
                    render_dirty_begin = can_append ? prev_count : 0;
                    cloud->means = src_pts_gpu;
                    cloud->colors = src_cols_gpu;
                }

                if (surface_kernel_ok) {
                    depth_update_points_ = pending_depth_update_points;
                    depth_upload_bytes_ = pending_depth_upload_bytes;
                    if (can_append)
                        ++depth_append_publications_;
                    else
                        ++depth_reset_publications_;
                    depth_sequence_ = s->depth_updates;
                    depth_generation_ = s->depth_revision;
                    // Keep actively streaming live SLAM clouds in linear mode until finalized so
                    // color-only updates never trigger spatial re-chunking or full position uploads.
                    cloud->prefer_linear_streaming = s->running;
                    if (src_nrms_gpu.is_valid())
                        cloud->normals = src_nrms_gpu;
                    const uint64_t mono_rev = std::max({
                        cloud->render_cache_revision + 1,
                        ++next_depth_cloud_revision_,
                        (native ? s->depth_updates : s->depth_revision) + 1,
                    });
                    next_depth_cloud_revision_ = mono_rev;
                    if (can_append && cloud->render_cache_revision != 0) {
                        if (new_count > prev_count) {
                            cloud->recordRenderDirtyRange(mono_rev, render_dirty_begin);
                        } else {
                            cloud->recordRenderColorDirtyRange(mono_rev, render_dirty_begin);
                        }
                    } else {
                        cloud->recordRenderDirtyRange(mono_rev, 0);
                    }
                    if (!depth_node) {
                        const auto* root_node = scene->getNodeByUuid(root_);
                        if (root_node) {
                            const auto id =
                                scene->addPointCloud(name_ + " Depth", std::move(cloud), root_node->id);
                            depth_node = scene->getNodeById(id);
                        }
                        if (depth_node) {
                            if (transient_)
                                depth_node->transient = true;
                            depth_ = depth_node->uuid;
                            geometry_changed = true;
                        }
                    } else {
                        depth_node->point_cloud = std::move(cloud);
                        if (!can_append)
                            geometry_changed = true;
                    }
                    if (depth_node) {
                        depth_node->gaussian_count = new_count;
                        depth_node->payload_diverged = true;
                        if (auto* sparse_node = scene->getNodeByUuid(points_))
                            depth_node->centroid = sparse_node->centroid;
                        if (depth_auto_hidden_) {
                            depth_auto_hidden_ = false;
                            if (!depth_node->visible) {
                                scene->setNodeVisibility(depth_node->name, true);
                                visibility_changed = true;
                            }
                        }
                    }
                    // The final exact snapshot replaces the live cloud's growable storage.
                    if (s->phase == slam::SlamPhase::Finished) {
                        depth_source_ = {};
                        depth_colors_source_ = {};
                        depth_normals_source_ = {};
                    }
                    depth_source_ = s->depth_points;
                    depth_colors_source_ = s->depth_colors;
                    depth_normals_source_ = s->depth_normals;
                    displayed_surface_revision_ = s->depth_revision;
                    displayed_surface_map_version_ = s->depth_map_version;
                    displayed_surface_warp_epoch_ = s->depth_warp_epoch;
                    displayed_surface_completed_ns_ = s->depth_completed_ns;
                    display_visuals_applied_ = true;
                    // Always index occupancy against immutable un-culled depth_source_ so indoor ceiling cutaway
                    // never leaks sparse ceiling landmarks back into view!
                    update_dense_occupancy(src_pts_gpu, prev_count, can_append);
                    scene->setPointCloudModified(true);
                    if (session)
                        session->recordSurfaceConsumption(s->depth_revision);
                }
            }
            upload_sparse(false);
            syncTrajectoryNode(*latest, trajectory_sync, scene, geometry_changed);
            const auto surface_finished_ns = steadyClockNs();

            std::vector<const slam::CameraSample*> poses;
            std::unordered_set<uint32_t> active_live_ids;
            for (const auto& pose : latest->cameras) {
                if (is_live(pose.id)) {
                    poses.push_back(&pose);
                    active_live_ids.insert(pose.id);
                }
            }
            // Remove obsolete live camera nodes when a snapshot no longer carries a live pose
            // (for example transitioning from a followed local submap to the unified merged map).
            for (auto it = camera_nodes_.begin(); it != camera_nodes_.end();) {
                if (!active_live_ids.contains(it->first)) {
                    if (const auto* stale_node = scene->getNodeByUuid(it->second)) {
                        scene->removeNodeById(stale_node->id);
                        geometry_changed = true;
                    }
                    it = camera_nodes_.erase(it);
                } else {
                    ++it;
                }
            }
            if (active_live_ids.empty())
                has_live_cam_map_ = false;
            for (const auto* sample : poses) {
                const auto& pose = *sample;
                core::SceneNode* camera_node = nullptr;
                if (auto it = camera_nodes_.find(pose.id); it != camera_nodes_.end())
                    camera_node = scene->getNodeByUuid(it->second);
                if (!camera_node) {
                    const std::string camera_name =
                        "Live camera lens " + std::to_string(pose.lens_index + 1);
                    auto r = core::Tensor::zeros({3, 3}, core::Device::CPU);
                    auto t = core::Tensor::zeros({3}, core::Device::CPU);
                    for (int i = 0; i < 3; ++i)
                        r.ptr<float>()[i * 3 + i] = 1.0f;
                    while (scene->getCameraByUid(next_camera_uid_))
                        ++next_camera_uid_;
                    const int uid = next_camera_uid_++;
                    const int width = pose.image_width ? pose.image_width : s->image_width;
                    const int height = pose.image_height ? pose.image_height : s->image_height;
                    const std::string image_name =
                        "zz_live_lens" + std::to_string(pose.lens_index + 1) + ".jpg";
                    const auto resolved = resolveSlamSampleLens(&pose, s.get());
                    const auto [cam_fx, cam_fy, cam_cx, cam_cy] = resolveSlamCameraIntrinsics(
                        resolved, pose, *s, width, height, s->image_width, s->image_height);
                    core::Tensor radial_tensor =
                        resolved.radial.empty()
                            ? core::Tensor::empty({0}, core::Device::CPU, core::DataType::Float32)
                            : core::Tensor::from_vector(resolved.radial, {resolved.radial.size()}, core::Device::CPU);
                    core::Tensor tangential_tensor =
                        resolved.tangential.empty()
                            ? core::Tensor::empty({0}, core::Device::CPU, core::DataType::Float32)
                            : core::Tensor::from_vector(
                                  resolved.tangential, {resolved.tangential.size()}, core::Device::CPU);
                    auto camera = std::make_shared<core::Camera>(
                        std::move(r), std::move(t),
                        cam_fx, cam_fy, cam_cx, cam_cy,
                        std::move(radial_tensor),
                        std::move(tangential_tensor),
                        resolved.model_type,
                        image_name, pose.image_path, std::filesystem::path{}, width, height, uid);
                    camera->set_has_image(!pose.image_path.empty());
                    adoptSlamUndistortion(*camera);
                    const auto id = scene->addCamera(
                        camera_name, group->id, std::move(camera), false);
                    camera_node = scene->getNodeById(id);
                    if (!camera_node)
                        continue;
                    if (transient_)
                        camera_node->transient = true;
                    camera_nodes_[pose.id] = camera_node->uuid;
                    const auto color = pose.lens_index == 0 ? glm::vec4(1.0f, 0.78f, 0.22f, 1.0f)
                                                            : glm::vec4(0.14f, 0.90f, 1.0f, 1.0f);
                    // Live SLAM frustum + translucent scanning cone are rendered cleanly by the SLAM live overlay.
                    setCameraFrustumStyle(camera_node->camera,
                                          {.scale = 0.0f, .color = color, .always_visible = false});
                }
                if (camera_node->camera->image_path() != pose.image_path)
                    scene->setCameraImageSource(camera_node->id, pose.image_path);
                glm::mat4 world(1.0f);
                for (int j = 0; j < 3; ++j) {
                    world[3][j] = static_cast<float>(pose.center[j]);
                    for (int i = 0; i < 3; ++i)
                        world[i][j] = static_cast<float>(pose.rotation[i][j]);
                }
                if (pose.id == UINT32_MAX && !live_updates.empty()) {
                    live_pose_ease_.erase(pose.id);
                    for (const auto& update : live_updates) {
                        glm::mat4 live_world(1.0f);
                        for (int j = 0; j < 3; ++j) {
                            live_world[3][j] = static_cast<float>(update.center[j]);
                            for (int i = 0; i < 3; ++i)
                                live_world[i][j] = static_cast<float>(update.rotation[i][j]);
                        }
                        scene->setNodeTransform(camera_node->id, live_world);
                        if (session) {
                            session->recordViewportConsumption(update.frame, live_updates.size(), publish_started_ns,
                                                               sparse_finished_ns, surface_finished_ns);
                        }
                    }
                } else if (latest->parallel_submap_active && latest->running) {
                    const glm::vec3 target_pos(world[3]);
                    const glm::quat target_rot = glm::normalize(glm::quat_cast(glm::mat3(world)));
                    auto& ease = live_pose_ease_[pose.id];
                    if (frame_switched || !ease.initialized) {
                        ease.from_pos = target_pos;
                        ease.from_rot = target_rot;
                        ease.to_pos = target_pos;
                        ease.to_rot = target_rot;
                        ease.start_sec = publish_now_s;
                        ease.duration_sec = 0.0;
                        ease.last_update_sec = publish_now_s;
                        ease.initialized = true;
                        ease.committed_final = true;
                        scene->setNodeTransform(camera_node->id, world);
                    } else {
                        glm::vec3 cur_pos{};
                        glm::quat cur_rot{};
                        evaluatePoseEase(ease, publish_now_s, cur_pos, cur_rot);
                        const double dt_interval = publish_now_s - ease.last_update_sec;
                        ease.from_pos = cur_pos;
                        ease.from_rot = cur_rot;
                        ease.to_pos = target_pos;
                        ease.to_rot = target_rot;
                        ease.start_sec = publish_now_s;
                        ease.duration_sec = std::clamp(dt_interval > 0.02 ? dt_interval * 0.92 : 0.34, 0.18, 0.48);
                        ease.last_update_sec = publish_now_s;
                        ease.committed_final = false;
                        scene->setNodeTransform(camera_node->id, poseMat4FromPosQuat(cur_pos, cur_rot));
                    }
                } else {
                    live_pose_ease_.erase(pose.id);
                    scene->setNodeTransform(camera_node->id, world);
                }
            }
            group = scene->getNodeByUuid(cameras_);
            if (group && proposed_camera_nodes_.empty() && !proposed_cameras_deferred_)
                group->gaussian_count = camera_nodes_.size();

            // Trigger paired emerald endpoint loop-closure cues from verified loop arcs (coalescing bursts).
            const size_t effective_loops =
                latest->parallel_submap_active ? latest->followed_submap_loop_closures : latest->loop_closures;
            const auto& effective_arcs =
                latest->parallel_submap_active ? latest->followed_submap_loop_arcs : latest->loop_arcs;

            auto push_coalesced_cue = [&](const SlamLiveOverlayData::LoopClosureCue& cue) {
                constexpr size_t kMaxActiveLoopCues = 3;
                const float merge_dist = std::max(0.25f, scene_h_cam_ * 0.55f);
                for (auto& existing : loop_cues_) {
                    if (existing.persistent_hover)
                        continue;
                    if (std::abs(cue.start_sec - existing.start_sec) <= 0.35 &&
                        glm::length(cue.current_pos - existing.current_pos) <= merge_dist) {
                        existing = cue;
                        return;
                    }
                }
                if (loop_cues_.size() >= kMaxActiveLoopCues)
                    loop_cues_.erase(loop_cues_.begin());
                loop_cues_.push_back(cue);
            };

            if (!frame_switched) {
                bool emitted_from_arcs = false;
                if (effective_arcs.size() > last_loop_arc_count_) {
                    // Pre-coalesce burst arcs in timestamp space BEFORE resolving trajectory positions
                    // so even a burst of hundreds of arcs runs at most 3 O(log N) lookups.
                    constexpr size_t kMaxActiveLoopCues = 3;
                    std::vector<std::pair<double, double>> selected_arcs;
                    selected_arcs.reserve(kMaxActiveLoopCues);
                    for (size_t idx = effective_arcs.size(); idx > last_loop_arc_count_; --idx) {
                        const auto& raw_arc = effective_arcs[idx - 1];
                        const double t0 = std::min(raw_arc.first, raw_arc.second);
                        const double t1 = std::max(raw_arc.first, raw_arc.second);
                        bool coalesced = false;
                        for (const auto& kept_arc : selected_arcs) {
                            if (std::abs(t1 - kept_arc.second) <= 0.35 && std::abs(t0 - kept_arc.first) <= 0.75) {
                                coalesced = true;
                                break;
                            }
                        }
                        if (!coalesced) {
                            selected_arcs.emplace_back(t0, t1);
                            if (selected_arcs.size() >= kMaxActiveLoopCues)
                                break;
                        }
                    }
                    std::reverse(selected_arcs.begin(), selected_arcs.end());
                    const auto direct_pos = [&](const size_t i) -> glm::vec3 {
                        return glm::vec3(trajectory_poses_[i].center);
                    };
                    for (const auto& [t0, t1] : selected_arcs) {
                        const auto p0 = resolveTrajectoryPointAtTime(
                            trajectory_poses_, sortedTrajectoryTimeIndex(), direct_pos, &latest->cameras, t0);
                        const auto p1 = resolveTrajectoryPointAtTime(
                            trajectory_poses_, sortedTrajectoryTimeIndex(), direct_pos, &latest->cameras, t1);
                        if (p0 && p1) {
                            push_coalesced_cue({
                                .earlier_pos = *p0,
                                .current_pos = *p1,
                                .has_paired_endpoints = true,
                                .start_sec = publish_now_s,
                                .duration_sec = 1.05f,
                                .persistent_hover = false,
                            });
                            emitted_from_arcs = true;
                        } else if (p1 || p0) {
                            const glm::vec3 pt = p1 ? *p1 : *p0;
                            push_coalesced_cue({
                                .earlier_pos = pt,
                                .current_pos = pt,
                                .has_paired_endpoints = false,
                                .start_sec = publish_now_s,
                                .duration_sec = 1.0f,
                                .persistent_hover = false,
                            });
                            emitted_from_arcs = true;
                        }
                    }
                    last_loop_arc_count_ = effective_arcs.size();
                } else if (effective_arcs.size() < last_loop_arc_count_) {
                    last_loop_arc_count_ = effective_arcs.size();
                }

                if (effective_loops > last_loop_closures_) {
                    last_loop_closures_ = effective_loops;
                    if (!emitted_from_arcs) {
                        // Safe fallback when loop count incremented without resolvable arc endpoints.
                        if (has_live_cam_map_) {
                            push_coalesced_cue({
                                .earlier_pos = live_cam_pos_map_,
                                .current_pos = live_cam_pos_map_,
                                .has_paired_endpoints = false,
                                .start_sec = publish_now_s,
                                .duration_sec = 1.0f,
                                .persistent_hover = false,
                            });
                        }
                    }
                } else if (effective_loops < last_loop_closures_) {
                    last_loop_closures_ = effective_loops;
                }
            }

            bulk_revision_ = s->bulk_revision;
            displayed_bulk_ = latest;
            displayed_map_version_ = latest->map_version;

            publishOverlaySnapshot(scene, latest.get());

            if (geometry_changed)
                scene->notifyMutation(core::Scene::MutationType::MODEL_CHANGED, true);
            else if (visibility_changed)
                scene->notifyMutation(core::Scene::MutationType::VISIBILITY_CHANGED, true);
            else
                scene->notifyMutation(core::Scene::MutationType::TRANSFORM_CHANGED, true);

            if (publication_.presentation)
                publication_.presentation->pending = false;
            const auto* depth_node = scene->getNodeByUuid(depth_);
            publication_ = {static_cast<uint64_t>(steadyClockNs()),
                            displayed_map_version_,
                            displayed_surface_revision_,
                            live_updates.empty() ? size_t{0} : live_updates.back().frame,
                            safeFloat32Vec3Rows(depth_source_),
                            depth_node && scene->isNodeEffectivelyVisible(depth_node->id),
                            {}};
            if (scene->isNodeEffectivelyVisible(scene->getNodeByUuid(root_)->id))
                publication_.presentation = python::request_viewport_presentation();
            if (record_presentations_)
                publications_.push_back(publication_);
            if (!latest->running && !finalized_) {
                finalized_ = true;
                const bool settle_cutaway = ceiling_cut_active_ && cutaway_mode_ != SlamCutawayMode::On;
                const bool settle_dim = depth_loop_dimmed_;
                const bool had_live_effects = settle_cutaway || settle_dim || wave_needs_settle_pass_ ||
                                              wave_needs_settle_on_show_ ||
                                              steadyClockSec() <= wave_active_until_sec_;
                if (settle_cutaway)
                    ceiling_cut_active_ = false;
                depth_loop_dimmed_ = false;
                depth_loop_dimmed_epoch_ = UINT64_MAX;
                live_pose_ease_.clear();
                trajectory_glide_active_ = false;
                trajectory_glide_from_.clear();
                wave_cohorts_.clear();
                wave_needs_settle_pass_ = false;
                wave_needs_settle_on_show_ = false;
                wave_active_until_sec_ = 0.0;
                if (auto* path = scene->getNodeByUuid(trajectory_); path && path->point_cloud)
                    path->point_cloud->prefer_linear_streaming = false;
                if (auto* final_depth = scene->getNodeByUuid(depth_); final_depth && final_depth->point_cloud) {
                    final_depth->point_cloud->prefer_linear_streaming = false;
                    const size_t n = safeFloat32Vec3Rows(depth_source_);
                    if (had_live_effects && n > 0 && hasExactFloat32Vec3(depth_colors_source_, n)) {
                        const auto& src_pts_gpu = cachedGpuTensor(
                            depth_source_, depth_source_gpu_cache_, depth_source_gpu_key_, depth_source_gpu_count_);
                        const auto& src_cols_gpu = cachedGpuTensor(
                            depth_colors_source_, depth_colors_gpu_cache_, depth_colors_gpu_key_, depth_colors_gpu_count_);
                        const core::Tensor src_nrms_gpu =
                            hasExactFloat32Vec3(depth_normals_source_, n)
                                ? cachedGpuTensor(depth_normals_source_, depth_normals_gpu_cache_,
                                                  depth_normals_gpu_key_, depth_normals_gpu_count_)
                                : core::Tensor{};
                        bool settled_ok = true;
                        if (usesProcessedDisplayBuffer()) {
                            ensureVec3Capacity(depth_display_points_storage_, n, 0, src_pts_gpu.stream());
                            ensureVec3Capacity(depth_display_colors_storage_, n, 0, src_pts_gpu.stream());
                            settled_ok = runSurfaceDisplayKernel(
                                src_pts_gpu, src_cols_gpu, src_nrms_gpu, 0, n, elapsedSec(), false, 0.0f, true);
                            if (settled_ok) {
                                final_depth->point_cloud->means =
                                    residentPrefix(depth_display_points_storage_, n, "slam.display_points");
                                final_depth->point_cloud->colors =
                                    residentPrefix(depth_display_colors_storage_, n, "slam.display_colors");
                            }
                        } else {
                            final_depth->point_cloud->means = src_pts_gpu;
                            final_depth->point_cloud->colors = src_cols_gpu;
                        }
                        if (settled_ok) {
                            if (final_depth->point_cloud->render_cache_revision)
                                final_depth->point_cloud->recordRenderDirtyRange(
                                    final_depth->point_cloud->render_cache_revision + 1, 0);
                            final_depth->payload_diverged = true;
                            scene->setPointCloudModified(true);
                            scene->notifyMutation(core::Scene::MutationType::MODEL_CHANGED, true);
                        }
                    }
                }
            }
            python::request_redraw();
            return created;
        }

        [[nodiscard]] bool proposedCameraDisplayEnabled(const bool check_render_settings) const {
            if (check_render_settings) {
                if (const auto* rendering = python::get_rendering_manager()) {
                    return rendering->getSettings().show_camera_frustums;
                }
            }
            return visual_options_.show_overlays && visual_options_.show_camera_frustum;
        }

        size_t syncProposedCameras(const std::shared_ptr<const slam::Snapshot>& latest,
                                   const slam::Session* session,
                                   core::Scene* scene,
                                   const std::optional<std::vector<uint32_t>>& selected_ids,
                                   const bool check_render_settings) {
            LOG_TIMER_THRESHOLD("slam.publish.proposed_cameras", 2.0);
            if (!started_ || !latest || !scene || scene != scene_)
                return 0;
            auto* group = scene->getNodeByUuid(cameras_);
            if (!group)
                return 0;

            core::Scene::Transaction tx(*scene, transient_);

            const auto is_live = [&](const uint32_t id) {
                return id == UINT32_MAX || (latest->lens_count == 2 && id == UINT32_MAX - 1);
            };

            std::unordered_set<uint32_t> selected_set;
            if (selected_ids.has_value()) {
                selected_set.reserve(selected_ids->size());
                for (const uint32_t id : *selected_ids) {
                    if (!is_live(id))
                        selected_set.insert(id);
                }
            }

            bool geometry_changed = false;
            bool visibility_changed = false;

            // Hide the live head camera nodes once dataset proposal frustums take over.
            for (const auto& [live_id, live_uuid] : camera_nodes_) {
                (void)live_id;
                if (auto* live_node = scene->getNodeByUuid(live_uuid); live_node && live_node->visible) {
                    scene->setNodeVisibility(live_node->id, false);
                    visibility_changed = true;
                }
            }

            const auto load_candidates = [&]() -> std::vector<slam::CameraSample> {
                if (session)
                    return session->datasetCandidateCameras(true);
                return latest->displayCameras();
            };

            if (!proposedCameraDisplayEnabled(check_render_settings)) {
                proposed_cameras_deferred_ = true;
                deferred_proposed_from_session_ = (session != nullptr);
                deferred_proposed_snapshot_ = latest;
                deferred_proposed_selected_ids_ = selected_ids;

                std::vector<core::Scene::CameraTrainingFlag> training_flags;
                for (const auto& [cam_id, cam_uuid] : proposed_camera_nodes_) {
                    auto* cam_node = scene->getNodeByUuid(cam_uuid);
                    if (!cam_node)
                        continue;
                    const bool selected = !selected_ids.has_value() || selected_set.contains(cam_id);
                    if (cam_node->training_enabled != selected) {
                        training_flags.push_back({.camera_id = cam_node->id, .enabled = selected});
                        visibility_changed = true;
                    }
                    if (cam_node->visible != selected) {
                        scene->setNodeVisibility(cam_node->id, selected);
                        visibility_changed = true;
                    }
                }
                if (!training_flags.empty())
                    static_cast<void>(scene->setCameraTrainingFlags(training_flags));

                size_t proposed_count = 0;
                if (selected_ids.has_value() && session != nullptr) {
                    proposed_count = selected_set.size();
                } else {
                    const auto candidates = load_candidates();
                    for (const auto& pose : candidates) {
                        if (is_live(pose.id))
                            continue;
                        if (!selected_ids.has_value() || selected_set.contains(pose.id))
                            ++proposed_count;
                    }
                }

                if (auto* updated_group = scene->getNodeByUuid(cameras_))
                    updated_group->gaussian_count = proposed_count;

                if (visibility_changed) {
                    scene->notifyMutation(core::Scene::MutationType::VISIBILITY_CHANGED, true);
                    publishOverlaySnapshot(scene, latest.get());
                    python::request_redraw();
                }
                return proposed_count;
            }

            proposed_cameras_deferred_ = false;
            deferred_proposed_from_session_ = false;
            deferred_proposed_snapshot_.reset();
            deferred_proposed_selected_ids_.reset();

            const bool snapshot_changed = (proposed_cameras_snapshot_rev_ != latest->revision);
            bool needs_materialization = snapshot_changed;
            if (!needs_materialization) {
                if (!selected_ids.has_value()) {
                    needs_materialization = !proposed_cameras_all_materialized_;
                } else {
                    for (const uint32_t id : selected_set) {
                        const auto it = proposed_camera_nodes_.find(id);
                        if (it == proposed_camera_nodes_.end() || !scene->getNodeByUuid(it->second)) {
                            needs_materialization = true;
                            break;
                        }
                    }
                }
            }

            bool overlay_dirty = false;
            if (needs_materialization) {
                const auto candidates = load_candidates();

                if (snapshot_changed && !proposed_camera_nodes_.empty()) {
                    std::unordered_set<uint32_t> valid_ids;
                    valid_ids.reserve(candidates.size());
                    for (const auto& pose : candidates) {
                        if (!is_live(pose.id))
                            valid_ids.insert(pose.id);
                    }
                    std::vector<core::NodeId> stale_cameras;
                    for (auto it = proposed_camera_nodes_.begin(); it != proposed_camera_nodes_.end();) {
                        if (!valid_ids.contains(it->first)) {
                            if (const auto* stale = scene->getNodeByUuid(it->second)) {
                                stale_cameras.push_back(stale->id);
                                geometry_changed = true;
                            }
                            proposed_camera_clip_indices_.erase(it->first);
                            it = proposed_camera_nodes_.erase(it);
                        } else {
                            ++it;
                        }
                    }
                    scene->removeNodesById(stale_cameras);
                    proposed_cameras_all_materialized_ = false;
                }

                // Build existing camera UID set once (O(N)) instead of O(N^2) linear lookups per candidate.
                std::unordered_set<int> used_camera_uids;
                {
                    const auto existing_cams = scene->getAllCameras();
                    used_camera_uids.reserve(existing_cams.size() + candidates.size());
                    for (const auto& existing : existing_cams) {
                        if (existing)
                            used_camera_uids.insert(existing->uid());
                    }
                }
                const int base_w = std::max(1, latest->image_width);
                const int base_h = std::max(1, latest->image_height);
                bool styles_dirty = snapshot_changed;

                for (const auto& pose : candidates) {
                    if (is_live(pose.id))
                        continue;
                    const bool selected = !selected_ids.has_value() || selected_set.contains(pose.id);

                    core::SceneNode* cam_node = nullptr;
                    if (const auto it = proposed_camera_nodes_.find(pose.id); it != proposed_camera_nodes_.end())
                        cam_node = scene->getNodeByUuid(it->second);
                    const auto img_path = !pose.source_image_path.empty() ? pose.source_image_path : pose.image_path;
                    if (!cam_node) {
                        if (!selected)
                            continue;
                        const std::string camera_name =
                            std::format("Dataset camera {:06} lens {}", pose.id, pose.lens_index + 1);
                        auto r = core::Tensor::zeros({3, 3}, core::Device::CPU);
                        auto t = core::Tensor::zeros({3}, core::Device::CPU);
                        for (int i = 0; i < 3; ++i)
                            r.ptr<float>()[i * 3 + i] = 1.0f;
                        while (used_camera_uids.contains(next_camera_uid_))
                            ++next_camera_uid_;
                        const int uid = next_camera_uid_++;
                        used_camera_uids.insert(uid);
                        const int width = pose.image_width > 0 ? pose.image_width : base_w;
                        const int height = pose.image_height > 0 ? pose.image_height : base_h;
                        const auto resolved = resolveSlamSampleLens(&pose, latest.get());
                        const auto [cam_fx, cam_fy, cam_cx, cam_cy] = resolveSlamCameraIntrinsics(
                            resolved, pose, *latest, width, height, base_w, base_h);
                        core::Tensor radial_tensor =
                            resolved.radial.empty()
                                ? core::Tensor::empty({0}, core::Device::CPU, core::DataType::Float32)
                                : core::Tensor::from_vector(resolved.radial, {resolved.radial.size()},
                                                            core::Device::CPU);
                        core::Tensor tangential_tensor =
                            resolved.tangential.empty()
                                ? core::Tensor::empty({0}, core::Device::CPU, core::DataType::Float32)
                                : core::Tensor::from_vector(resolved.tangential, {resolved.tangential.size()},
                                                            core::Device::CPU);
                        const std::string image_name =
                            img_path.empty() ? std::format("cam_{:06}_l{}.jpg", pose.id, pose.lens_index + 1)
                                             : core::path_to_utf8(img_path.filename());
                        auto camera = std::make_shared<core::Camera>(
                            std::move(r), std::move(t),
                            cam_fx, cam_fy, cam_cx, cam_cy,
                            std::move(radial_tensor),
                            std::move(tangential_tensor),
                            resolved.model_type,
                            image_name, img_path, std::filesystem::path{}, width, height, uid);
                        camera->set_has_image(!img_path.empty());
                        adoptSlamUndistortion(*camera);
                        // Re-fetch group because addCamera can reallocate node storage.
                        group = scene->getNodeByUuid(cameras_);
                        if (!group)
                            return 0;
                        const auto id = scene->addCamera(
                            camera_name, group->id, std::move(camera), selected);
                        cam_node = scene->getNodeById(id);
                        if (!cam_node)
                            continue;
                        if (transient_)
                            cam_node->transient = true;
                        proposed_camera_nodes_[pose.id] = cam_node->uuid;
                        proposed_camera_clip_indices_[pose.id] = pose.source_video_index;
                        geometry_changed = true;
                        styles_dirty = true;
                    } else if (!snapshot_changed) {
                        continue;
                    } else {
                        proposed_camera_clip_indices_[pose.id] = pose.source_video_index;
                        if (cam_node->camera && cam_node->camera->image_path() != img_path) {
                            scene->setCameraImageSource(cam_node->id, img_path);
                        }
                    }
                    glm::mat4 world(1.0f);
                    for (int j = 0; j < 3; ++j) {
                        world[3][j] = static_cast<float>(pose.center[j]);
                        for (int i = 0; i < 3; ++i)
                            world[i][j] = static_cast<float>(pose.rotation[i][j]);
                    }
                    scene->setNodeTransform(cam_node->id, world);
                }
                if (styles_dirty)
                    applyProposedCameraStyles(scene, latest.get());
                if (!selected_ids.has_value())
                    proposed_cameras_all_materialized_ = true;
                proposed_cameras_snapshot_rev_ = latest->revision;
                overlay_dirty = true;
            }

            size_t visible_count = 0;
            std::vector<core::Scene::CameraTrainingFlag> training_flags;
            for (const auto& [cam_id, cam_uuid] : proposed_camera_nodes_) {
                auto* cam_node = scene->getNodeByUuid(cam_uuid);
                if (!cam_node)
                    continue;
                const bool selected = !selected_ids.has_value() || selected_set.contains(cam_id);
                if (cam_node->training_enabled != selected) {
                    training_flags.push_back({.camera_id = cam_node->id, .enabled = selected});
                    visibility_changed = true;
                }
                if (cam_node->visible != selected) {
                    scene->setNodeVisibility(cam_node->id, selected);
                    visibility_changed = true;
                }
                if (selected)
                    ++visible_count;
            }
            if (!training_flags.empty())
                static_cast<void>(scene->setCameraTrainingFlags(training_flags));

            if (auto* updated_group = scene->getNodeByUuid(cameras_))
                updated_group->gaussian_count = visible_count;

            if (geometry_changed)
                scene->notifyMutation(core::Scene::MutationType::MODEL_CHANGED, true);
            else if (visibility_changed)
                scene->notifyMutation(core::Scene::MutationType::VISIBILITY_CHANGED, true);

            if (overlay_dirty)
                publishOverlaySnapshot(scene, latest.get());

            if (geometry_changed || visibility_changed)
                python::request_redraw();
            return visible_count;
        }
    };

    SlamScenePublisher::SlamScenePublisher(bool record_presentations)
        : impl_(std::make_unique<Impl>(record_presentations)) {}

    SlamScenePublisher::~SlamScenePublisher() = default;
    SlamScenePublisher::SlamScenePublisher(SlamScenePublisher&&) noexcept = default;
    SlamScenePublisher& SlamScenePublisher::operator=(SlamScenePublisher&&) noexcept = default;

    bool SlamScenePublisher::publish(const slam::Session& session, bool publish_dense) {
        return impl_->publish(session, publish_dense);
    }

    bool SlamScenePublisher::publishSnapshot(const std::shared_ptr<const slam::Snapshot>& snapshot, core::Scene& scene,
                                             bool publish_dense) {
        return impl_->publishSnapshot(snapshot, &scene, publish_dense);
    }

    size_t SlamScenePublisher::syncProposedCameras(const slam::Session& session,
                                                   const std::optional<std::vector<uint32_t>>& selected_ids) {
        auto* scene = python::get_application_scene();
        if (!scene)
            return 0;
        const auto latest = session.snapshot();
        if (!latest)
            return 0;
        return impl_->syncProposedCameras(latest, &session, scene, selected_ids, /*check_render_settings=*/true);
    }

    size_t SlamScenePublisher::syncProposedCameras(const std::shared_ptr<const slam::Snapshot>& snapshot,
                                                   core::Scene& scene,
                                                   const std::optional<std::vector<uint32_t>>& selected_ids) {
        if (!snapshot)
            return 0;
        return impl_->syncProposedCameras(snapshot, nullptr, &scene, selected_ids, /*check_render_settings=*/false);
    }

    bool SlamScenePublisher::tickVisuals() {
        return impl_->tickVisuals();
    }

    std::string SlamScenePublisher::name() const { return impl_->name_; }

    bool SlamScenePublisher::lidarColor() const { return impl_->color_mode_ == SlamColorMode::LidarHeight; }

    void SlamScenePublisher::setLidarColor(bool enabled) {
        setColorMode(enabled ? SlamColorMode::LidarHeight : SlamColorMode::LiveRgb);
    }

    bool SlamScenePublisher::transient() const { return impl_->transient_; }

    void SlamScenePublisher::setTransient(bool enabled) {
        impl_->transient_ = enabled;
        if (!impl_->started_ || !impl_->scene_)
            return;
        bool changed = false;
        auto mark = [&](const core::Uuid& uuid) {
            if (!uuid.is_nil()) {
                if (auto* node = impl_->scene_->getNodeByUuid(uuid)) {
                    if (node->transient != enabled) {
                        node->transient = enabled;
                        changed = true;
                    }
                }
            }
        };
        mark(impl_->root_);
        mark(impl_->points_);
        mark(impl_->cameras_);
        mark(impl_->depth_);
        mark(impl_->trajectory_);
        for (const auto& [id, uuid] : impl_->camera_nodes_) {
            (void)id;
            mark(uuid);
        }
        for (const auto& [id, uuid] : impl_->proposed_camera_nodes_) {
            (void)id;
            mark(uuid);
        }
        if (changed) {
            impl_->scene_->notifyMutation(
                enabled ? core::Scene::MutationType::NODE_REMOVED
                        : core::Scene::MutationType::NODE_ADDED,
                /*transient=*/false);
        }
    }

    SlamColorMode SlamScenePublisher::colorMode() const { return impl_->color_mode_; }

    void SlamScenePublisher::setColorMode(SlamColorMode mode) {
        if (impl_->color_mode_ == mode)
            return;
        impl_->color_mode_ = mode;
        impl_->display_visuals_applied_ = false;
        impl_->applyLiveCloudColors(/*reevaluate_cutaway=*/false);
    }

    SlamCutawayMode SlamScenePublisher::cutawayMode() const { return impl_->cutaway_mode_; }

    void SlamScenePublisher::setCutawayMode(SlamCutawayMode mode) {
        if (impl_->cutaway_mode_ == mode)
            return;
        impl_->cutaway_mode_ = mode;
        impl_->display_visuals_applied_ = false;
        impl_->applyLiveCloudColors(/*reevaluate_cutaway=*/true);
    }

    bool SlamScenePublisher::ceilingCutawayActive() const { return impl_->ceiling_cut_active_; }

    SlamVisualOptions SlamScenePublisher::visualOptions() const { return impl_->visual_options_; }

    SlamCameraColorMode SlamScenePublisher::cameraColorMode() const { return impl_->camera_color_mode_; }

    void SlamScenePublisher::setCameraColorMode(SlamCameraColorMode mode) {
        if (impl_->camera_color_mode_ == mode)
            return;
        impl_->camera_color_mode_ = mode;
        impl_->hovered_legend_bucket_.reset();
        auto* app_scene = python::get_application_scene();
        auto* scene = app_scene ? app_scene : impl_->scene_;
        if (impl_->started_ && scene && scene == impl_->scene_) {
            impl_->applyProposedCameraStyles(scene, impl_->displayed_bulk_.get());
            impl_->publishOverlaySnapshot(scene, impl_->displayed_bulk_.get());
            scene->notifyMutation(core::Scene::MutationType::VISIBILITY_CHANGED, true);
            if (app_scene)
                python::request_redraw();
        }
    }

    void SlamScenePublisher::setTimelineHoverTime(const std::optional<double> timestamp) {
        if (impl_->timeline_hover_time_ == timestamp)
            return;
        impl_->timeline_hover_time_ = timestamp;
        auto* app_scene = python::get_application_scene();
        auto* scene = app_scene ? app_scene : impl_->scene_;
        if (impl_->started_ && scene && scene == impl_->scene_) {
            impl_->publishOverlaySnapshot(scene, impl_->displayed_bulk_.get());
            if (app_scene)
                python::request_redraw();
        }
    }

    void SlamScenePublisher::setHoveredLoopArc(const std::optional<std::pair<double, double>> arc) {
        if (impl_->hovered_loop_arc_ == arc)
            return;
        impl_->hovered_loop_arc_ = arc;
        auto* app_scene = python::get_application_scene();
        auto* scene = app_scene ? app_scene : impl_->scene_;
        if (impl_->started_ && scene && scene == impl_->scene_) {
            impl_->publishOverlaySnapshot(scene, impl_->displayed_bulk_.get());
            if (app_scene)
                python::request_redraw();
        }
    }

    void SlamScenePublisher::setHoveredLegendBucket(const std::optional<int> bucket) {
        if (impl_->hovered_legend_bucket_ == bucket)
            return;
        impl_->hovered_legend_bucket_ = bucket;
        auto* app_scene = python::get_application_scene();
        auto* scene = app_scene ? app_scene : impl_->scene_;
        if (impl_->started_ && scene && scene == impl_->scene_) {
            impl_->applyProposedCameraStyles(scene, impl_->displayed_bulk_.get());
            impl_->publishOverlaySnapshot(scene, impl_->displayed_bulk_.get());
            scene->notifyMutation(core::Scene::MutationType::VISIBILITY_CHANGED, true);
            if (app_scene)
                python::request_redraw();
        }
    }

    void SlamScenePublisher::setVisualOptions(const SlamVisualOptions& options) {
        const auto prev = impl_->visual_options_;
        if (prev == options)
            return;
        impl_->visual_options_ = options;

        auto* app_scene = python::get_application_scene();
        auto* scene = app_scene ? app_scene : impl_->scene_;

        if (prev.scan_wavefront != options.scan_wavefront) {
            impl_->display_visuals_applied_ = false;
            impl_->applyLiveCloudColors(/*reevaluate_cutaway=*/false);
        }
        if (prev.sparse_gap_fill != options.sparse_gap_fill && impl_->started_ && scene && scene == impl_->scene_) {
            impl_->sparse_dense_cells_revision_ = UINT64_MAX;
            impl_->point_source_ = core::Tensor{};
            if (impl_->displayed_bulk_) {
                impl_->revision_ = UINT64_MAX;
                impl_->publishSnapshot(impl_->displayed_bulk_, scene, false);
            } else if (!options.sparse_gap_fill && impl_->dense_has_points_) {
                if (auto* sparse_node = scene->getNodeByUuid(impl_->points_); sparse_node && sparse_node->visible) {
                    std::optional<core::Scene::Transaction> transient_tx;
                    if (impl_->transient_)
                        transient_tx.emplace(*scene, true);
                    scene->setNodeVisibility(sparse_node->name, false);
                    impl_->sparse_auto_hidden_ = true;
                    scene->notifyMutation(core::Scene::MutationType::VISIBILITY_CHANGED, true);
                }
            }
        }
        const bool was_proposed_visible = prev.show_overlays && prev.show_camera_frustum;
        const bool is_proposed_visible = options.show_overlays && options.show_camera_frustum;
        if (!was_proposed_visible && is_proposed_visible &&
            impl_->proposed_cameras_deferred_ &&
            !impl_->deferred_proposed_from_session_ &&
            impl_->deferred_proposed_snapshot_ &&
            impl_->started_ && scene && scene == impl_->scene_) {
            const auto snapshot = impl_->deferred_proposed_snapshot_;
            const auto selected_ids = impl_->deferred_proposed_selected_ids_;
            static_cast<void>(impl_->syncProposedCameras(
                snapshot, nullptr, scene, selected_ids, /*check_render_settings=*/false));
        }
        if (impl_->started_ && scene && scene == impl_->scene_) {
            impl_->publishOverlaySnapshot(scene, impl_->displayed_bulk_.get());
            if (app_scene)
                python::request_redraw();
        } else if (!options.show_overlays) {
            clearSlamLiveOverlayData(impl_.get());
        }
    }

    void SlamScenePublisher::releaseGpuResources() {
        if (!impl_)
            return;
        impl_->depth_source_ = core::Tensor{};
        impl_->depth_colors_source_ = core::Tensor{};
        impl_->depth_normals_source_ = core::Tensor{};
        impl_->depth_source_gpu_cache_ = core::Tensor{};
        impl_->depth_source_gpu_key_ = nullptr;
        impl_->depth_source_gpu_count_ = 0;
        impl_->depth_colors_gpu_cache_ = core::Tensor{};
        impl_->depth_colors_gpu_key_ = nullptr;
        impl_->depth_colors_gpu_count_ = 0;
        impl_->depth_normals_gpu_cache_ = core::Tensor{};
        impl_->depth_normals_gpu_key_ = nullptr;
        impl_->depth_normals_gpu_count_ = 0;
        impl_->point_source_ = core::Tensor{};
        impl_->point_colors_source_ = core::Tensor{};
        impl_->sparse_filtered_colors_source_ = core::Tensor{};
        impl_->sparse_points_gpu_cache_ = core::Tensor{};
        impl_->sparse_points_gpu_key_ = nullptr;
        impl_->sparse_points_gpu_count_ = 0;
        impl_->sparse_colors_gpu_cache_ = core::Tensor{};
        impl_->sparse_colors_gpu_key_ = nullptr;
        impl_->sparse_colors_gpu_count_ = 0;
        impl_->cached_sparse_map_pts_.clear();
        impl_->cached_sparse_map_pts_.shrink_to_fit();
        impl_->cached_sparse_support_.clear();
        impl_->cached_sparse_support_.shrink_to_fit();
        impl_->cached_sparse_span_.reset();
        impl_->sparse_outlier_keep_ = {};
        impl_->sparse_centroid_count_ = 0;
        impl_->cached_sparse_source_ = core::Tensor{};
        impl_->cached_sparse_tracks_source_ = core::Tensor{};
        impl_->cached_sparse_parallax_source_ = core::Tensor{};
        impl_->trajectory_poses_.clear();
        impl_->trajectory_poses_.shrink_to_fit();
        impl_->trajectory_prefixes_.clear();
        impl_->trajectory_prefixes_.shrink_to_fit();
        impl_->trajectory_time_index_.clear();
        impl_->trajectory_time_index_.shrink_to_fit();
        impl_->trajectory_overlay_cache_.invalidate();
        impl_->depth_display_points_storage_ = core::Tensor{};
        impl_->depth_display_colors_storage_ = core::Tensor{};
        impl_->depth_birth_times_storage_ = core::Tensor{};
        impl_->trajectory_points_storage_ = core::Tensor{};
        impl_->trajectory_colors_storage_ = core::Tensor{};
        impl_->trajectory_publication_.points = core::Tensor{};
        impl_->trajectory_publication_.colors = core::Tensor{};
        impl_->dense_occupancy_.clear();
        impl_->dense_has_points_ = false;
        impl_->dense_occupancy_dirty_ = false;
        impl_->displayed_bulk_.reset();
        impl_->wave_cohorts_.clear();
        impl_->wave_needs_settle_pass_ = false;
        impl_->wave_active_until_sec_ = -10.0;
    }

    std::vector<SlamPresentationReceipt> SlamScenePublisher::presentationReceipts() const {
        std::vector<SlamPresentationReceipt> result;
        result.reserve(impl_->publications_.size());
        for (const auto& pub : impl_->publications_) {
            result.push_back({
                .consumed_ns = pub.consumed_ns,
                .presented_ns =
                    pub.presentation ? pub.presentation->presented_ns.load(std::memory_order_acquire) : uint64_t{0},
                .camera_frame = pub.camera_frame,
                .map_version = pub.map_version,
                .surface_revision = pub.surface_revision,
                .surface_points = pub.surface_points,
                .surface_visible = pub.surface_visible,
            });
        }
        return result;
    }

    SlamRenderCacheStats SlamScenePublisher::renderCacheStats() const {
        SlamRenderCacheStats result;
        if (const auto* manager = python::get_scene_manager()) {
            const auto stats = manager->pointCloudRenderCacheStats();
            result.has_manager_stats = true;
            result.merge_builds = stats.merge_builds;
            result.cache_hits = stats.cache_hits;
            result.merge_build_seconds = stats.merge_build_seconds;
            result.device_bytes_moved = stats.device_bytes_moved;
            result.append_device_bytes = stats.append_device_bytes;
            result.pose_device_bytes = stats.pose_device_bytes;
            result.visibility_device_bytes = stats.visibility_device_bytes;
            result.deletion_rebuild_bytes = stats.deletion_rebuild_bytes;
        }
        result.depth_sequence = impl_->depth_sequence_;
        result.depth_generation = impl_->depth_generation_;
        result.depth_append_publications = impl_->depth_append_publications_;
        result.depth_reset_publications = impl_->depth_reset_publications_;
        result.depth_update_points = impl_->depth_update_points_;
        result.depth_upload_bytes = impl_->depth_upload_bytes_;
        result.held_bulk_updates = impl_->held_bulk_updates_;
        result.displayed_map_version = impl_->displayed_map_version_;
        result.displayed_surface_revision = impl_->displayed_surface_revision_;
        result.displayed_surface_map_version = impl_->displayed_surface_map_version_;
        result.displayed_surface_completed_ns = impl_->displayed_surface_completed_ns_;
        result.camera_nodes = impl_->camera_nodes_.size();
        result.trajectory_points = impl_->trajectory_points_;
        result.trajectory_sequence = impl_->trajectory_publication_.sequence;
        result.trajectory_generation = impl_->trajectory_publication_.generation;
        result.trajectory_append_publications = impl_->trajectory_append_publications_;
        result.trajectory_reset_publications = impl_->trajectory_reset_publications_;
        result.trajectory_decimation_builds = impl_->trajectory_decimation_builds_;
        result.trajectory_update_points = impl_->trajectory_update_points_;
        result.trajectory_upload_bytes = impl_->trajectory_upload_bytes_;
        result.trajectory_upload_bytes_total = impl_->trajectory_upload_bytes_total_;
        result.trajectory_uuid = impl_->trajectory_.to_string();
        result.root_uuid = impl_->root_.to_string();
        result.surface_uuid = impl_->depth_.to_string();
        result.publication_consumed_ns = impl_->publication_.consumed_ns;
        result.publication_presented_ns =
            impl_->publication_.presentation
                ? impl_->publication_.presentation->presented_ns.load(std::memory_order_acquire)
                : uint64_t{0};
        result.displayed_surface_points = safeFloat32Vec3Rows(impl_->depth_source_);
        const auto* current = python::get_application_scene();
        const auto* depth_node = current && current == impl_->scene_ ? current->getNodeByUuid(impl_->depth_) : nullptr;
        result.surface_node_present = depth_node && bool(depth_node->point_cloud);
        result.surface_shares_snapshot_storage =
            depth_node && depth_node->point_cloud && impl_->depth_source_.is_valid() && impl_->displayed_bulk_ &&
            depth_node->point_cloud->means.data_ptr() == impl_->depth_source_.data_ptr() &&
            depth_node->point_cloud->means.shape() == impl_->depth_source_.shape() &&
            depth_node->point_cloud->colors.data_ptr() == impl_->displayed_bulk_->depth_colors.data_ptr() &&
            depth_node->point_cloud->colors.shape() == impl_->displayed_bulk_->depth_colors.shape();
        result.surface_node_visible = depth_node && current->isNodeEffectivelyVisible(depth_node->id);
        return result;
    }

    std::optional<std::array<double, 16>> SlamScenePublisher::datasetOutputTransform(const core::Scene& scene) const {
        if (&scene != impl_->scene_)
            return std::nullopt;
        const auto* root = scene.getNodeByUuid(impl_->root_);
        if (!root)
            return std::nullopt;
        // The root already includes the last published gravity alignment. Remove
        // that alignment so the dataset builder can apply its own snapshot alignment once.
        const glm::dmat4 placement = glm::dmat4(scene.getWorldTransform(root->id)) *
                                     glm::dmat4(glm::transpose(impl_->published_alignment_));
        std::array<double, 16> result{};
        bool identity = true;
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                const double value = placement[c][r];
                result[4 * c + r] = value;
                identity = identity && std::abs(value - (c == r ? 1.0 : 0.0)) < 1e-6;
            }
        }
        return identity ? std::nullopt : std::optional{result};
    }

    std::optional<SlamViewportState> SlamScenePublisher::viewportState() const {
        const auto* scene = python::get_application_scene();
        if (!scene || scene != impl_->scene_ || !scene->getNodeByUuid(impl_->root_))
            return std::nullopt;
        const auto first = impl_->camera_nodes_.find(UINT32_MAX);
        if (first == impl_->camera_nodes_.end())
            return std::nullopt;
        const auto* camera = scene->getNodeByUuid(first->second);
        if (!camera || !scene->isNodeEffectivelyVisible(camera->id))
            return std::nullopt;

        const auto world = rendering::dataWorldTransformToVisualizerWorld(scene->getWorldTransform(camera->id));
        glm::vec3 center(world[3]);
        if (const auto second = impl_->camera_nodes_.find(UINT32_MAX - 1); second != impl_->camera_nodes_.end()) {
            if (const auto* node = scene->getNodeByUuid(second->second)) {
                center = (center + glm::vec3(rendering::dataWorldTransformToVisualizerWorld(
                                       scene->getWorldTransform(node->id))[3])) *
                         0.5f;
            }
        }
        const auto to_array = [](const glm::vec3& v) { return std::array<float, 3>{v.x, v.y, v.z}; };
        const float world_scale = slamOverlayWorldScale(world);
        SlamViewportState result;
        result.center = to_array(center);
        result.forward = to_array(glm::normalize(glm::vec3(world[2])));
        result.up = to_array(-glm::normalize(glm::mat3(world) * impl_->display_down_camera_));
        result.camera_span = impl_->camera_span_ * static_cast<double>(world_scale);
        result.scene_scale_unit = std::max(0.15f, impl_->scene_h_cam_ * world_scale);
        result.ceiling_cutaway_active = impl_->ceiling_cut_active_;
        result.loop_closures = impl_->last_loop_closures_;
        if (impl_->has_path_bounds_) {
            const auto* root = scene->getNodeByUuid(impl_->root_);
            const auto root_world = rendering::dataWorldTransformToVisualizerWorld(
                root ? scene->getWorldTransform(root->id) : glm::mat4(1.0f));
            glm::vec3 bmin(std::numeric_limits<float>::max());
            glm::vec3 bmax(std::numeric_limits<float>::lowest());
            for (int mask = 0; mask < 8; ++mask) {
                const glm::vec4 corner(
                    static_cast<float>((mask & 1) ? impl_->path_max_.x : impl_->path_min_.x),
                    static_cast<float>((mask & 2) ? impl_->path_max_.y : impl_->path_min_.y),
                    static_cast<float>((mask & 4) ? impl_->path_max_.z : impl_->path_min_.z),
                    1.0f);
                const glm::vec3 w(root_world * corner);
                bmin = glm::min(bmin, w);
                bmax = glm::max(bmax, w);
            }
            result.has_path_bounds = true;
            result.map_center = to_array((bmin + bmax) * 0.5f);
            result.map_min = to_array(bmin);
            result.map_max = to_array(bmax);
        }
        if (const auto view = get_current_view_info(); view && view->height > 0) {
            const float aspect = std::min(static_cast<float>(view->width) / static_cast<float>(view->height), 1.0f);
            result.fit_fov = glm::degrees(2.0f * std::atan(std::tan(glm::radians(view->fov) * 0.5f) * aspect));
        }
        result.root_uuid = impl_->root_.to_string();
        return result;
    }

} // namespace lfs::vis
