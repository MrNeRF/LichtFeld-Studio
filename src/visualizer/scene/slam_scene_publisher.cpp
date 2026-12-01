/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "scene/slam_scene_publisher.hpp"

#include "core/camera.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "ipc/view_context.hpp"
#include "python/python_runtime.hpp"
#include "rendering/camera_frustum_style.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "scene/scene_manager.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <slam/session.hpp>
#include <stdexcept>
#include <unordered_set>

namespace lfs::vis {

    namespace {

        int64_t steadyClockNs() {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        }

        bool sameBuffer(const core::Tensor& a, const core::Tensor& b) {
            return a.is_valid() && b.is_valid() && a.data_ptr() == b.data_ptr() &&
                   a.shape() == b.shape() && a.dtype() == b.dtype();
        }

        bool exactPoseEqual(const slam::CameraSample& a, const slam::CameraSample& b) {
            return a.id == b.id && a.timestamp == b.timestamp &&
                   a.starts_segment == b.starts_segment && a.rotation == b.rotation &&
                   a.center == b.center;
        }

        uint64_t packDenseCellKey(int64_t ix, int64_t iy, int64_t iz) {
            constexpr uint64_t kMask = (uint64_t{1} << 21) - 1;
            return ((static_cast<uint64_t>(ix) & kMask) << 42) |
                   ((static_cast<uint64_t>(iy) & kMask) << 21) |
                   (static_cast<uint64_t>(iz) & kMask);
        }

        bool denseCellCovered(const std::unordered_set<uint64_t>& cells, float inv, float x, float y, float z) {
            if (cells.empty() || !(inv > 0.0f) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                return false;
            const float sx = x * inv;
            const float sy = y * inv;
            const float sz = z * inv;
            if (std::abs(sx) > 1000000.0f || std::abs(sy) > 1000000.0f || std::abs(sz) > 1000000.0f)
                return false;
            const int64_t cx = static_cast<int64_t>(std::floor(sx));
            const int64_t cy = static_cast<int64_t>(std::floor(sy));
            const int64_t cz = static_cast<int64_t>(std::floor(sz));
            for (int64_t dz = -1; dz <= 1; ++dz)
                for (int64_t dy = -1; dy <= 1; ++dy)
                    for (int64_t dx = -1; dx <= 1; ++dx)
                        if (cells.contains(packDenseCellKey(cx + dx, cy + dy, cz + dz)))
                            return true;
            return false;
        }

        core::Tensor residentPrefix(const core::Tensor& storage, size_t count, const char* tag) {
            auto owner = std::make_shared<core::Tensor>(storage);
            const size_t capacity =
                std::max(storage.capacity(), storage.shape().rank() > 0 ? storage.shape()[0] : size_t{0});
            return core::Tensor::from_external_owner(owner->data_ptr(), {count, 3},
                                                     storage.device(), storage.dtype(), owner, capacity,
                                                     storage.stream(), tag);
        }

        core::Tensor buildLidarHeightColors(const core::Tensor& means,
                                            const glm::dmat3& alignment,
                                            const std::vector<slam::CameraSample>& trajectory,
                                            float& h_lo, float& h_hi,
                                            bool update_bounds) {
            if (!means.is_valid() || means.ndim() != 2 || means.shape()[1] != 3 || means.shape()[0] == 0)
                return {};
            const size_t n = means.shape()[0];
            // Gravity-aligned physical elevation UP = -(R_align * p).y (dataset +Y points down;
            // GLM dmat3 is column-major so alignment[col][1] is row 1 = down_map).
            const float ay0 = static_cast<float>(-alignment[0][1]);
            const float ay1 = static_cast<float>(-alignment[1][1]);
            const float ay2 = static_cast<float>(-alignment[2][1]);

            // Pure GPU elevation projection: zero full-cloud D2H / H2D round-trips.
            const auto gpu_means =
                (means.device() == core::Device::CUDA ? means : means.to(core::Device::CUDA)).contiguous();
            const auto up_vec = core::Tensor::from_vector({ay0, ay1, ay2}, {3, 1}, core::Device::CUDA);
            const auto h = gpu_means.matmul(up_vec).squeeze(1);

            if (update_bounds) {
                // Sample at most 4096 strided scalar heights (<= 16 KB D2H) for robust percentile bounds,
                // anchored around the trajectory elevation range so outlier spray never squashes Turbo.
                const size_t step = std::max<size_t>(1, n / 4096);
                const auto sample_cpu = h.slice(0, 0, n, step).cpu().contiguous();
                const float* sptr = sample_cpu.ptr<float>();
                const size_t sn = sample_cpu.numel();
                std::vector<float> hs;
                hs.reserve(sn);
                for (size_t i = 0; i < sn; ++i) {
                    if (std::isfinite(sptr[i]))
                        hs.push_back(sptr[i]);
                }
                if (hs.size() >= 16) {
                    const size_t i03 = static_cast<size_t>(0.03 * static_cast<double>(hs.size() - 1));
                    const size_t i96 = static_cast<size_t>(0.96 * static_cast<double>(hs.size() - 1));
                    std::nth_element(hs.begin(), hs.begin() + static_cast<std::ptrdiff_t>(i03), hs.end());
                    const float p03 = hs[i03];
                    std::nth_element(hs.begin() + static_cast<std::ptrdiff_t>(i03),
                                     hs.begin() + static_cast<std::ptrdiff_t>(i96), hs.end());
                    const float p96 = std::max(p03 + 1e-3f, hs[i96]);
                    h_lo = p03;
                    h_hi = p96;
                    if (!trajectory.empty()) {
                        float traj_lo = std::numeric_limits<float>::max();
                        float traj_hi = std::numeric_limits<float>::lowest();
                        for (const auto& pose : trajectory) {
                            const float th = ay0 * static_cast<float>(pose.center.x) +
                                             ay1 * static_cast<float>(pose.center.y) +
                                             ay2 * static_cast<float>(pose.center.z);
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
            }

            // Google Turbo colormap smooth 5th-order polynomial (Anton Mikhailov 2019, Apache-2.0),
            // matching the 256-entry Turbo LUT to < 1/255 across [0, 1].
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

        void appendPosePositions(const std::vector<slam::CameraSample>& poses,
                                 size_t begin, std::vector<float>& positions,
                                 std::vector<float>& colors) {
            positions.reserve((poses.size() - begin) * 3 * 5);
            colors.reserve((poses.size() - begin) * 3 * 5);
            for (size_t i = begin; i < poses.size(); ++i) {
                // Interpolate crisp continuous bright white polyline along connected trajectory segments.
                if (i > 0 && !poses[i].starts_segment) {
                    const glm::dvec3 a = poses[i - 1].center;
                    const glm::dvec3 b = poses[i].center;
                    const double dist = glm::length(b - a);
                    if (std::isfinite(dist) && dist > 1e-4 && dist < 5.0) {
                        const int subs = std::clamp(static_cast<int>(std::ceil(dist / 0.015)), 1, 6);
                        for (int s = 1; s < subs; ++s) {
                            const double u = static_cast<double>(s) / static_cast<double>(subs);
                            const glm::dvec3 pt = a + u * (b - a);
                            positions.push_back(static_cast<float>(pt.x));
                            positions.push_back(static_cast<float>(pt.y));
                            positions.push_back(static_cast<float>(pt.z));
                            colors.insert(colors.end(), {0.95f, 0.97f, 1.0f});
                        }
                    }
                }
                for (int axis = 0; axis < 3; ++axis)
                    positions.push_back(static_cast<float>(poses[i].center[axis]));
                colors.insert(colors.end(), {0.96f, 0.98f, 1.0f});
            }
        }

        void storeDepthLidarPrefix(core::Tensor& storage, const core::Tensor& full_colors) {
            if (!full_colors.is_valid() || full_colors.shape().rank() != 2 || full_colors.shape()[1] != 3)
                return;
            const size_t count = full_colors.shape()[0];
            if (count == 0)
                return;
            const size_t cap = std::max<size_t>(count, 65536);
            if (!storage.is_valid() || storage.shape()[0] < cap) {
                size_t next_cap = 65536;
                while (next_cap < cap)
                    next_cap *= 2;
                storage = core::Tensor::empty({next_cap, 3}, core::Device::CUDA, core::DataType::Float32);
            }
            storage.slice(0, 0, count).copy_from(full_colors.contiguous());
        }

    } // namespace

    std::array<std::array<float, 3>, 2> slamPointBounds(const core::Tensor& tensor) {
        if (!tensor.is_valid() || tensor.dtype() != core::DataType::Float32 ||
            tensor.shape().rank() != 2 || tensor.shape()[1] != 3 || tensor.shape()[0] == 0) {
            throw std::invalid_argument("point_bounds needs a nonempty float32 [N, 3] tensor");
        }
        assert(tensor.shape().rank() == 2 && tensor.shape()[1] == 3);
        const size_t count = tensor.shape()[0];
        if (count >= 100) {
            const auto host = tensor.contiguous().cpu();
            const float* data = host.ptr<float>();
            const size_t step = std::max<size_t>(1, count / 16384);
            std::array<std::vector<float>, 3> axes;
            const size_t reserve_n = (count + step - 1) / step;
            for (auto& axis : axes)
                axis.reserve(reserve_n);
            for (size_t idx = 0; idx < count; idx += step) {
                const float x = data[idx * 3 + 0];
                const float y = data[idx * 3 + 1];
                const float z = data[idx * 3 + 2];
                if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                    axes[0].push_back(x);
                    axes[1].push_back(y);
                    axes[2].push_back(z);
                }
            }
            if (axes[0].size() >= 100) {
                std::array<std::array<float, 3>, 2> result{};
                const size_t n = axes[0].size();
                const size_t lo_idx = n / 20;
                const size_t hi_idx = std::min(n - 1, (n * 19) / 20);
                for (size_t i = 0; i < 3; ++i) {
                    auto& v = axes[i];
                    std::nth_element(v.begin(), v.begin() + lo_idx, v.end());
                    result[0][i] = v[lo_idx];
                    std::nth_element(v.begin() + lo_idx, v.begin() + hi_idx, v.end());
                    result[1][i] = v[hi_idx];
                }
                return result;
            }
        }
        const auto minimum = tensor.min(0).cpu();
        const auto maximum = tensor.max(0).cpu();
        std::array<std::array<float, 3>, 2> result{};
        for (size_t i = 0; i < 3; ++i) {
            result[0][i] = minimum.ptr<float>()[i];
            result[1][i] = maximum.ptr<float>()[i];
        }
        return result;
    }

    struct SlamScenePublisher::Impl {
        // Same resident-prefix protocol as F6's NativeDensePublication. Keep the
        // consumer cursor explicit, including the zero-cursor full-rebuild rule.
        struct TrajectoryDelta {
            enum class Kind { Unchanged,
                              Append,
                              Reset };
            Kind kind = Kind::Reset;
            uint64_t sequence = 0;
            uint64_t generation = 0;
            size_t begin = 0;
            core::Tensor positions;
            core::Tensor colors;
        };

        struct TrajectoryPublication {
            uint64_t sequence = 0;
            uint64_t generation = 0;
            size_t point_count = 0;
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
                const bool append = last_sequence > 0 && last_sequence < sequence &&
                                    last_generation == generation && last_count <= point_count;
                result.kind = append ? TrajectoryDelta::Kind::Append : TrajectoryDelta::Kind::Reset;
                result.begin = append ? last_count : 0;
                if (result.begin < point_count) {
                    result.positions = points.slice(0, result.begin, point_count);
                    result.colors = colors.slice(0, result.begin, point_count);
                }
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
        size_t trajectory_vertices_ = 0;
        bool lidar_color_ = false;
        bool lidar_color_applied_ = false;
        bool lidar_bounds_valid_ = false;
        bool sparse_auto_hidden_ = false;
        float lidar_h_lo_ = 0.0f;
        float lidar_h_hi_ = 1.0f;
        core::Tensor depth_source_;
        core::Tensor depth_colors_source_;
        core::Tensor point_source_;
        core::Tensor point_colors_source_;
        core::Tensor sparse_filtered_colors_source_;
        core::Tensor depth_lidar_colors_storage_;
        std::unordered_set<uint64_t> dense_cells_;
        float dense_cell_inv_ = 0.0f;
        uint64_t dense_cells_revision_ = 0;
        uint64_t sparse_dense_cells_revision_ = UINT64_MAX;
        size_t dense_grid_point_count_ = 0;
        std::shared_ptr<const slam::Snapshot> displayed_bulk_;
        uint64_t held_bulk_updates_ = 0;
        uint64_t displayed_map_version_ = 0;
        uint64_t displayed_surface_revision_ = 0;
        uint64_t displayed_surface_map_version_ = 0;
        uint64_t displayed_surface_completed_ns_ = 0;
        bool record_presentations_ = false;
        Publication publication_;
        std::vector<Publication> publications_;
        std::map<uint32_t, core::Uuid> camera_nodes_;
        bool started_ = false;
        bool finalized_ = false;
        std::string name_;

        explicit Impl(bool record_presentations) : record_presentations_(record_presentations) {}

        void applyLiveCloudColors() {
            auto* app_scene = python::get_application_scene();
            auto* scene = app_scene ? app_scene : scene_;
            if (!started_ || !scene || scene != scene_)
                return;
            bool mutated = false;
            auto* depth_node = scene->getNodeByUuid(depth_);
            auto* pts_node = scene->getNodeByUuid(points_);
            if (lidar_color_) {
                lidar_bounds_valid_ = false;
                if (depth_node && depth_node->point_cloud && depth_node->point_cloud->means.is_valid() &&
                    depth_node->point_cloud->means.shape()[0] > 0) {
                    const size_t n = depth_node->point_cloud->means.shape()[0];
                    const auto full_colors = buildLidarHeightColors(
                        depth_node->point_cloud->means, published_alignment_, trajectory_poses_,
                        lidar_h_lo_, lidar_h_hi_, true);
                    lidar_bounds_valid_ = true;
                    storeDepthLidarPrefix(depth_lidar_colors_storage_, full_colors);
                    depth_node->point_cloud->colors =
                        residentPrefix(depth_lidar_colors_storage_, n, "slam.lidar_colors");
                    if (depth_node->point_cloud->render_cache_revision)
                        ++depth_node->point_cloud->render_cache_revision;
                    depth_node->payload_diverged = true;
                    mutated = true;
                }
                if (pts_node && pts_node->point_cloud && pts_node->point_cloud->means.is_valid() &&
                    pts_node->point_cloud->means.shape()[0] > 0) {
                    pts_node->point_cloud->colors = buildLidarHeightColors(
                        pts_node->point_cloud->means, published_alignment_, trajectory_poses_,
                        lidar_h_lo_, lidar_h_hi_, !lidar_bounds_valid_);
                    lidar_bounds_valid_ = true;
                    if (pts_node->point_cloud->render_cache_revision)
                        ++pts_node->point_cloud->render_cache_revision;
                    pts_node->payload_diverged = true;
                    mutated = true;
                }
            } else {
                bool rgb_incomplete = false;
                if (depth_node && depth_node->point_cloud && depth_node->point_cloud->means.is_valid()) {
                    if (depth_colors_source_.is_valid() &&
                        depth_colors_source_.shape()[0] == depth_node->point_cloud->means.shape()[0]) {
                        depth_node->point_cloud->colors =
                            depth_colors_source_.device() == core::Device::CUDA
                                ? depth_colors_source_
                                : depth_colors_source_.to(core::Device::CUDA);
                        if (depth_node->point_cloud->render_cache_revision)
                            ++depth_node->point_cloud->render_cache_revision;
                        depth_node->payload_diverged = true;
                        mutated = true;
                    } else {
                        depth_source_ = core::Tensor{};
                        rgb_incomplete = true;
                    }
                }
                if (pts_node && pts_node->point_cloud && pts_node->point_cloud->means.is_valid()) {
                    const auto& sparse_rgb = sparse_filtered_colors_source_.is_valid()
                                                 ? sparse_filtered_colors_source_
                                                 : point_colors_source_;
                    if (sparse_rgb.is_valid() &&
                        sparse_rgb.shape()[0] == pts_node->point_cloud->means.shape()[0]) {
                        pts_node->point_cloud->colors =
                            sparse_rgb.device() == core::Device::CUDA
                                ? sparse_rgb
                                : sparse_rgb.to(core::Device::CUDA);
                        if (pts_node->point_cloud->render_cache_revision)
                            ++pts_node->point_cloud->render_cache_revision;
                        pts_node->payload_diverged = true;
                        mutated = true;
                    } else {
                        point_source_ = core::Tensor{};
                        rgb_incomplete = true;
                    }
                }
                lidar_color_applied_ = !rgb_incomplete;
                if (mutated) {
                    scene->setPointCloudModified(true);
                    scene->notifyMutation(core::Scene::MutationType::MODEL_CHANGED, true);
                    if (app_scene)
                        python::request_redraw();
                }
                return;
            }
            lidar_color_applied_ = true;
            if (mutated) {
                scene->setPointCloudModified(true);
                scene->notifyMutation(core::Scene::MutationType::MODEL_CHANGED, true);
                if (app_scene)
                    python::request_redraw();
            }
        }

        bool updateTrajectory(const slam::Snapshot& snapshot, core::Scene* scene, bool& geometry_changed) {
            const auto poses = snapshot.trajectorySamples();
            bool same = poses.size() == trajectory_poses_.size();
            for (size_t i = 0; same && i < poses.size(); ++i)
                same = exactPoseEqual(poses[i], trajectory_poses_[i]);
            bool append = !same && !trajectory_poses_.empty() && poses.size() > trajectory_poses_.size();
            for (size_t i = 0; append && i < trajectory_poses_.size(); ++i)
                append = exactPoseEqual(poses[i], trajectory_poses_[i]);
            if (!same && !append) {
                ++trajectory_publication_.generation;
                ++trajectory_reset_publications_;
            } else if (same) {
                trajectory_update_points_ = 0;
                trajectory_upload_bytes_ = 0;
                return false;
            }

            const size_t begin_pose = append ? trajectory_poses_.size() : 0;
            const size_t begin_vert = append ? trajectory_vertices_ : 0;
            std::vector<float> positions;
            std::vector<float> colors;
            appendPosePositions(poses, begin_pose, positions, colors);
            const size_t added_verts = positions.size() / 3;
            const size_t count = begin_vert + added_verts;
            trajectory_update_points_ = added_verts;
            trajectory_upload_bytes_ = positions.size() * sizeof(float) + colors.size() * sizeof(float);
            trajectory_upload_bytes_total_ += trajectory_upload_bytes_;
            if (append) {
                ++trajectory_append_publications_;
                auto position_delta = core::Tensor::from_vector(positions, {added_verts, 3}, core::Device::CUDA);
                auto color_delta = core::Tensor::from_vector(colors, {added_verts, 3}, core::Device::CUDA);
                const size_t capacity =
                    trajectory_points_storage_.is_valid() ? trajectory_points_storage_.shape()[0] : 0;
                if (!trajectory_points_storage_.is_valid() || !trajectory_colors_storage_.is_valid() ||
                    capacity < count) {
                    const size_t grown = std::max(count, std::max(size_t{256}, capacity * 2));
                    auto storage = core::Tensor::empty({grown, 3}, core::Device::CUDA);
                    auto color_storage = core::Tensor::empty({grown, 3}, core::Device::CUDA);
                    if (begin_vert) {
                        storage.slice(0, 0, begin_vert).copy_(trajectory_points_storage_.slice(0, 0, begin_vert));
                        color_storage.slice(0, 0, begin_vert)
                            .copy_(trajectory_colors_storage_.slice(0, 0, begin_vert));
                    }
                    trajectory_points_storage_ = std::move(storage);
                    trajectory_colors_storage_ = std::move(color_storage);
                }
                if (count > begin_vert) {
                    trajectory_points_storage_.slice(0, begin_vert, count).copy_(position_delta);
                    trajectory_colors_storage_.slice(0, begin_vert, count).copy_(color_delta);
                }
                trajectory_publication_.points = residentPrefix(trajectory_points_storage_, count, "slam.trajectory");
                trajectory_publication_.colors = residentPrefix(trajectory_colors_storage_, count, "slam.trajectory");
            } else {
                const size_t capacity = std::max(size_t{256}, count * 2);
                auto position_storage = core::Tensor::empty({capacity, 3}, core::Device::CUDA);
                auto color_storage = core::Tensor::empty({capacity, 3}, core::Device::CUDA);
                if (count) {
                    auto position_upload = core::Tensor::from_vector(positions, {count, 3}, core::Device::CUDA);
                    auto color_upload = core::Tensor::from_vector(colors, {count, 3}, core::Device::CUDA);
                    position_storage.slice(0, 0, count).copy_(position_upload);
                    color_storage.slice(0, 0, count).copy_(color_upload);
                }
                trajectory_points_storage_ = std::move(position_storage);
                trajectory_colors_storage_ = std::move(color_storage);
                trajectory_publication_.points = residentPrefix(trajectory_points_storage_, count, "slam.trajectory");
                trajectory_publication_.colors = residentPrefix(trajectory_colors_storage_, count, "slam.trajectory");
            }
            ++trajectory_publication_.sequence;
            trajectory_publication_.point_count = count;
            trajectory_vertices_ = count;
            trajectory_poses_ = poses;

            if (!scene->getNodeByUuid(trajectory_)) {
                trajectory_cursor_sequence_ = 0;
                trajectory_cursor_generation_ = 0;
                trajectory_cursor_count_ = 0;
            }
            const auto delta = trajectory_publication_.since(
                trajectory_cursor_sequence_, trajectory_cursor_generation_, trajectory_cursor_count_);
            if (delta.kind == TrajectoryDelta::Kind::Unchanged)
                return false;
            trajectory_cursor_sequence_ = delta.sequence;
            trajectory_cursor_generation_ = delta.generation;
            trajectory_cursor_count_ = count;

            glm::dvec3 path_min(std::numeric_limits<double>::max());
            glm::dvec3 path_max(std::numeric_limits<double>::lowest());
            for (const auto& pose : poses) {
                path_min = glm::min(path_min, pose.center);
                path_max = glm::max(path_max, pose.center);
            }
            trajectory_points_ = poses.size();
            if (count) {
                path_min_ = path_min;
                path_max_ = path_max;
                has_path_bounds_ = true;
                camera_span_ = std::max(glm::length(path_max - path_min), 1.0);
            }
            auto* path = scene->getNodeByUuid(trajectory_);
            if (count) {
                auto cloud = path && path->point_cloud ? path->point_cloud : std::make_shared<core::PointCloud>();
                cloud->means = trajectory_publication_.points;
                cloud->colors = trajectory_publication_.colors;
                if (!path || !path->point_cloud || cloud->render_cache_revision)
                    cloud->render_cache_revision = snapshot.bulk_revision + 1;
                if (!path) {
                    const auto id = scene->addPointCloud(name_ + " Trajectory", std::move(cloud),
                                                         scene->getNodeByUuid(root_)->id);
                    path = scene->getNodeById(id);
                    trajectory_ = path->uuid;
                    geometry_changed = true;
                } else {
                    path->point_cloud = std::move(cloud);
                }
                path->gaussian_count = count;
                path->centroid = glm::vec3((path_min + path_max) * 0.5);
                path->payload_diverged = true;
                scene->setPointCloudModified(true);
            }
            return true;
        }

        bool publish(const slam::Session& session, bool publish_dense) {
            auto* manager = python::get_scene_manager();
            auto* scene = python::get_application_scene();
            if (!manager || !scene)
                return false;
            return publishImpl(session.snapshot(), &session, manager, scene, publish_dense);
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
            if (!latest->points.is_valid() || latest->map_points == 0)
                return false;

            bool created = false;
            if (!started_) {
                scene_ = scene;
                name_ = "Camera Tracking";
                // Reuse/replace any previous live Camera Tracking root instead of cluttering the
                // Scene Graph with "Camera Tracking 2", "Camera Tracking 3", ... duplicates.
                if (scene->getNode(name_) != nullptr)
                    scene->removeNode(name_);
                const auto root_id = scene->addGroup(name_);
                root_ = scene->getNodeById(root_id)->uuid;
                auto cloud = std::make_shared<core::PointCloud>(
                    s->points.to(core::Device::CUDA), s->colors.to(core::Device::CUDA));
                cloud->render_cache_revision = 1;
                const auto point_id = scene->addPointCloud(name_ + " Points", std::move(cloud), root_id);
                points_ = scene->getNodeById(point_id)->uuid;
                const auto camera_id = scene->addCameraGroup(name_ + " Cameras", root_id, 0);
                cameras_ = scene->getNodeById(camera_id)->uuid;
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

            using LiveUpdates = decltype(session->takeViewportPoses(latest->frames));
            const auto live_updates = session ? session->takeViewportPoses(latest->frames) : LiveUpdates{};
            bool geometry_changed = created;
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

            bool visibility_changed = false;
            const auto update_dense_occupancy = [&](const core::Tensor& dense_means, size_t prev_count, bool append) {
                if (!dense_means.is_valid() || dense_means.ndim() != 2 || dense_means.shape()[1] != 3 ||
                    dense_means.shape()[0] == 0) {
                    if (!dense_cells_.empty() || dense_cell_inv_ > 0.0f) {
                        dense_cells_.clear();
                        dense_cell_inv_ = 0.0f;
                        dense_grid_point_count_ = 0;
                        ++dense_cells_revision_;
                    }
                    return;
                }
                const size_t total = dense_means.shape()[0];
                const bool incremental = append && dense_cell_inv_ > 0.0f && prev_count < total &&
                                         total <= std::max<size_t>(dense_grid_point_count_ * 2, 2048);
                if (incremental) {
                    const auto delta = dense_means.slice(0, prev_count, total).cpu().contiguous();
                    const float* p = delta.ptr<float>();
                    const size_t before = dense_cells_.size();
                    const size_t n = delta.shape()[0];
                    for (size_t i = 0; i < n; ++i) {
                        const float x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
                        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                            continue;
                        const float sx = x * dense_cell_inv_, sy = y * dense_cell_inv_, sz = z * dense_cell_inv_;
                        if (std::abs(sx) > 1000000.0f || std::abs(sy) > 1000000.0f || std::abs(sz) > 1000000.0f)
                            continue;
                        dense_cells_.insert(packDenseCellKey(static_cast<int64_t>(std::floor(sx)),
                                                             static_cast<int64_t>(std::floor(sy)),
                                                             static_cast<int64_t>(std::floor(sz))));
                    }
                    if (dense_cells_.size() != before)
                        ++dense_cells_revision_;
                    return;
                }
                const auto dense = dense_means.cpu().contiguous();
                const float* p = dense.ptr<float>();
                glm::vec3 lo(std::numeric_limits<float>::infinity());
                glm::vec3 hi(-std::numeric_limits<float>::infinity());
                bool any_finite = false;
                for (size_t i = 0; i < total; ++i) {
                    const float x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
                    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                        continue;
                    lo.x = std::min(lo.x, x);
                    lo.y = std::min(lo.y, y);
                    lo.z = std::min(lo.z, z);
                    hi.x = std::max(hi.x, x);
                    hi.y = std::max(hi.y, y);
                    hi.z = std::max(hi.z, z);
                    any_finite = true;
                }
                const float span = any_finite ? glm::length(hi - lo) : 0.0f;
                dense_cells_.clear();
                if (!(span > 1e-4f) || !std::isfinite(span)) {
                    dense_cell_inv_ = 0.0f;
                    dense_grid_point_count_ = 0;
                    ++dense_cells_revision_;
                    return;
                }
                dense_cell_inv_ = 120.0f / span;
                dense_cells_.reserve(std::min<size_t>(total, 262144));
                for (size_t i = 0; i < total; ++i) {
                    const float x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
                    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                        continue;
                    const float sx = x * dense_cell_inv_, sy = y * dense_cell_inv_, sz = z * dense_cell_inv_;
                    if (std::abs(sx) > 1000000.0f || std::abs(sy) > 1000000.0f || std::abs(sz) > 1000000.0f)
                        continue;
                    dense_cells_.insert(packDenseCellKey(static_cast<int64_t>(std::floor(sx)),
                                                         static_cast<int64_t>(std::floor(sy)),
                                                         static_cast<int64_t>(std::floor(sz))));
                }
                dense_grid_point_count_ = total;
                ++dense_cells_revision_;
            };
            const auto upload_sparse = [&](bool force_recolor) {
                if (!force_recolor &&
                    sameBuffer(point_source_, s->points) && sameBuffer(point_colors_source_, s->colors) &&
                    sparse_dense_cells_revision_ == dense_cells_revision_ &&
                    (!lidar_color_ || (!alignment_changed && lidar_color_applied_))) {
                    return;
                }
                auto* sparse_node = scene->getNodeByUuid(points_);
                if (!sparse_node || !sparse_node->point_cloud ||
                    !s->points.is_valid() || !s->colors.is_valid() ||
                    s->points.shape().rank() != 2 || s->points.shape()[1] != 3 ||
                    s->colors.shape().rank() != 2 || s->colors.shape()[1] != 3) {
                    return;
                }
                const auto pts_cpu = (s->points.device() == core::Device::CPU && s->points.is_contiguous())
                                         ? s->points
                                         : s->points.cpu().contiguous();
                const auto cols_cpu = (s->colors.device() == core::Device::CPU && s->colors.is_contiguous())
                                          ? s->colors
                                          : s->colors.cpu().contiguous();
                const size_t point_count = std::min(pts_cpu.shape()[0], cols_cpu.shape()[0]);
                if (point_count == 0) {
                    point_source_ = s->points;
                    point_colors_source_ = s->colors;
                    sparse_dense_cells_revision_ = dense_cells_revision_;
                    return;
                }
                const auto* p = pts_cpu.ptr<float>();
                glm::dvec3 centroid(0.0);
                for (size_t i = 0; i < point_count; ++i)
                    centroid += glm::dvec3(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
                sparse_node->centroid = glm::vec3(centroid / static_cast<double>(point_count));

                core::Tensor upload_pts;
                core::Tensor upload_rgb_cpu;
                size_t kept_count = point_count;
                const bool filter_dense = !dense_cells_.empty() && dense_cell_inv_ > 0.0f;
                const bool filter_far_outliers = point_count >= 200;
                if (filter_dense || filter_far_outliers) {
                    glm::vec3 clip_lo(-std::numeric_limits<float>::infinity());
                    glm::vec3 clip_hi(std::numeric_limits<float>::infinity());
                    if (filter_far_outliers) {
                        std::array<std::vector<float>, 3> axes;
                        const size_t stride = std::max<size_t>(1, point_count / 4096);
                        for (int a = 0; a < 3; ++a)
                            axes[a].reserve(point_count / stride + 1);
                        for (size_t i = 0; i < point_count; i += stride) {
                            const float x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
                            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                                continue;
                            axes[0].push_back(x);
                            axes[1].push_back(y);
                            axes[2].push_back(z);
                        }
                        if (axes[0].size() >= 32) {
                            for (int a = 0; a < 3; ++a) {
                                auto& v = axes[a];
                                const size_t i_lo = (v.size() * 2) / 100;
                                const size_t i_hi = (v.size() * 98) / 100;
                                std::nth_element(v.begin(), v.begin() + i_lo, v.end());
                                const float q_lo = v[i_lo];
                                std::nth_element(v.begin(), v.begin() + i_hi, v.end());
                                const float q_hi = v[i_hi];
                                const float pad = std::max(0.35f * (q_hi - q_lo), 0.1f);
                                clip_lo[a] = q_lo - pad;
                                clip_hi[a] = q_hi + pad;
                            }
                        }
                    }
                    const auto* c = cols_cpu.ptr<float>();
                    std::vector<float> filtered_pts;
                    std::vector<float> filtered_cols;
                    filtered_pts.reserve(point_count * 3);
                    filtered_cols.reserve(point_count * 3);
                    for (size_t i = 0; i < point_count; ++i) {
                        const float x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
                        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                            continue;
                        if (filter_far_outliers &&
                            (x < clip_lo.x || x > clip_hi.x || y < clip_lo.y || y > clip_hi.y ||
                             z < clip_lo.z || z > clip_hi.z))
                            continue;
                        if (filter_dense && denseCellCovered(dense_cells_, dense_cell_inv_, x, y, z))
                            continue;
                        filtered_pts.push_back(x);
                        filtered_pts.push_back(y);
                        filtered_pts.push_back(z);
                        filtered_cols.push_back(c[3 * i]);
                        filtered_cols.push_back(c[3 * i + 1]);
                        filtered_cols.push_back(c[3 * i + 2]);
                    }
                    kept_count = filtered_pts.size() / 3;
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
                    upload_pts = core::Tensor::from_vector(filtered_pts, {kept_count, 3}, core::Device::CUDA);
                    upload_rgb_cpu = core::Tensor::from_vector(filtered_cols, {kept_count, 3}, core::Device::CPU);
                } else {
                    upload_pts = (pts_cpu.shape()[0] == point_count ? s->points : pts_cpu.slice(0, 0, point_count))
                                     .to(core::Device::CUDA);
                    upload_rgb_cpu = cols_cpu.shape()[0] == point_count ? s->colors : cols_cpu.slice(0, 0, point_count);
                }
                if (sparse_auto_hidden_) {
                    sparse_auto_hidden_ = false;
                    if (!sparse_node->visible) {
                        scene->setNodeVisibility(sparse_node->name, true);
                        visibility_changed = true;
                    }
                }
                sparse_node->point_cloud->means = std::move(upload_pts);
                if (lidar_color_) {
                    const bool compute_bounds = !lidar_bounds_valid_;
                    sparse_node->point_cloud->colors = buildLidarHeightColors(
                        sparse_node->point_cloud->means, published_alignment_, trajectory_poses_,
                        lidar_h_lo_, lidar_h_hi_, compute_bounds);
                    if (compute_bounds)
                        lidar_bounds_valid_ = true;
                } else {
                    sparse_node->point_cloud->colors = upload_rgb_cpu.to(core::Device::CUDA);
                }
                sparse_node->gaussian_count = kept_count;
                sparse_node->payload_diverged = true;
                point_source_ = s->points;
                point_colors_source_ = s->colors;
                sparse_filtered_colors_source_ = std::move(upload_rgb_cpu);
                sparse_dense_cells_revision_ = dense_cells_revision_;
                if (sparse_node->point_cloud->render_cache_revision)
                    ++sparse_node->point_cloud->render_cache_revision;
                scene->setPointCloudModified(true);
            };
            const bool have_displayed_surface = scene->getNodeByUuid(depth_) != nullptr;
            upload_sparse(false);
            const auto sparse_finished_ns = steadyClockNs();

            const bool newer_depth_surface =
                !have_displayed_surface || s->depth_revision != displayed_surface_revision_ ||
                (s->depth_points.device() == core::Device::CUDA && s->depth_updates != depth_sequence_);
            const size_t snapshot_depth_count = s->depth_points.is_valid() ? s->depth_points.shape()[0] : size_t{0};
            if (publish_dense && s->depth_points.is_valid() && snapshot_depth_count > 0 &&
                (!s->depth_surface_stale || newer_depth_surface) &&
                (!sameBuffer(depth_source_, s->depth_points) ||
                 (s->depth_points.device() == core::Device::CUDA && s->depth_updates != depth_sequence_) ||
                 (lidar_color_ && (alignment_changed || !lidar_color_applied_)))) {
                const bool native = s->depth_points.external_storage_kind() == "slam.native_dense";
                const size_t prev_count = depth_source_.is_valid() ? depth_source_.shape()[0] : 0;
                const bool append =
                    native && depth_source_.is_valid() && depth_generation_ == s->depth_revision &&
                    depth_sequence_ < s->depth_updates && prev_count <= snapshot_depth_count &&
                    (!lidar_color_ || (!alignment_changed && lidar_color_applied_ && lidar_bounds_valid_ &&
                                       depth_lidar_colors_storage_.is_valid() &&
                                       depth_lidar_colors_storage_.shape()[0] >= prev_count));
                depth_update_points_ = snapshot_depth_count - (append ? prev_count : 0);
                depth_upload_bytes_ =
                    s->depth_points.device() == core::Device::CUDA ? 0 : snapshot_depth_count * 6 * sizeof(float);
                if (append)
                    ++depth_append_publications_;
                else
                    ++depth_reset_publications_;
                depth_sequence_ = s->depth_updates;
                depth_generation_ = s->depth_revision;
                auto* depth_node = scene->getNodeByUuid(depth_);
                auto cloud = append && depth_node && depth_node->point_cloud
                                 ? depth_node->point_cloud
                                 : std::make_shared<core::PointCloud>();
                cloud->means = s->depth_points.device() == core::Device::CUDA
                                   ? s->depth_points
                                   : s->depth_points.to(core::Device::CUDA);
                const size_t new_count = cloud->means.shape()[0];
                if (lidar_color_) {
                    if (append && new_count > prev_count) {
                        const size_t old_cap =
                            depth_lidar_colors_storage_.is_valid() ? depth_lidar_colors_storage_.shape()[0] : 0;
                        if (old_cap < new_count) {
                            size_t next_cap = std::max<size_t>(65536, old_cap ? old_cap * 2 : 65536);
                            while (next_cap < new_count)
                                next_cap *= 2;
                            auto grown =
                                core::Tensor::empty({next_cap, 3}, core::Device::CUDA, core::DataType::Float32);
                            if (prev_count > 0) {
                                grown.slice(0, 0, prev_count)
                                    .copy_from(depth_lidar_colors_storage_.slice(0, 0, prev_count));
                            }
                            depth_lidar_colors_storage_ = std::move(grown);
                        }
                        const auto delta_colors = buildLidarHeightColors(
                            cloud->means.slice(0, prev_count, new_count),
                            published_alignment_, trajectory_poses_, lidar_h_lo_, lidar_h_hi_, false);
                        depth_lidar_colors_storage_.slice(0, prev_count, new_count).copy_from(delta_colors);
                        cloud->colors = residentPrefix(depth_lidar_colors_storage_, new_count, "slam.lidar_colors");
                    } else if (append && new_count == prev_count) {
                        cloud->colors = residentPrefix(depth_lidar_colors_storage_, new_count, "slam.lidar_colors");
                    } else {
                        const bool compute_bounds = !lidar_bounds_valid_;
                        const auto full_colors = buildLidarHeightColors(
                            cloud->means, published_alignment_, trajectory_poses_,
                            lidar_h_lo_, lidar_h_hi_, compute_bounds);
                        if (compute_bounds)
                            lidar_bounds_valid_ = true;
                        storeDepthLidarPrefix(depth_lidar_colors_storage_, full_colors);
                        cloud->colors = residentPrefix(depth_lidar_colors_storage_, new_count, "slam.lidar_colors");
                    }
                } else {
                    cloud->colors = s->depth_colors.device() == core::Device::CUDA
                                        ? s->depth_colors
                                        : s->depth_colors.to(core::Device::CUDA);
                }
                if (s->depth_normals.is_valid())
                    cloud->normals = s->depth_normals.to(core::Device::CUDA);
                if (!append || cloud->render_cache_revision)
                    cloud->render_cache_revision = (native ? s->depth_updates : s->depth_revision) + 1;
                if (!depth_node) {
                    const auto id =
                        scene->addPointCloud(name_ + " Depth", std::move(cloud), scene->getNodeByUuid(root_)->id);
                    depth_node = scene->getNodeById(id);
                    depth_ = depth_node->uuid;
                    geometry_changed = true;
                } else {
                    depth_node->point_cloud = std::move(cloud);
                    if (!append)
                        geometry_changed = true;
                }
                depth_node->gaussian_count = new_count;
                depth_node->payload_diverged = true;
                if (auto* sparse_node = scene->getNodeByUuid(points_))
                    depth_node->centroid = sparse_node->centroid;
                depth_source_ = s->depth_points;
                depth_colors_source_ = s->depth_colors;
                displayed_surface_revision_ = s->depth_revision;
                displayed_surface_map_version_ = s->depth_map_version;
                displayed_surface_completed_ns_ = s->depth_completed_ns;
                update_dense_occupancy(depth_node->point_cloud->means, prev_count, append);
                upload_sparse(false);
                scene->setPointCloudModified(true);
                if (session)
                    session->recordSurfaceConsumption(s->depth_revision);
            }
            if (lidar_color_)
                lidar_color_applied_ = true;
            const auto surface_finished_ns = steadyClockNs();

            updateTrajectory(*latest, scene, geometry_changed);

            // Keep the Scene Graph clean and fast: publish only the live camera frustum(s)
            // instead of adding hundreds of individual Keyframe camera nodes during live tracking.
            std::vector<const slam::CameraSample*> poses;
            for (const auto& pose : latest->cameras) {
                if (is_live(pose.id))
                    poses.push_back(&pose);
            }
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
                    const double sx = static_cast<double>(width) / static_cast<double>(s->image_width);
                    const double sy = static_cast<double>(height) / static_cast<double>(s->image_height);
                    const std::string image_name =
                        "zz_live_lens" + std::to_string(pose.lens_index + 1) + ".jpg";
                    const bool per_lens = pose.fx > 0 && pose.fy > 0;
                    auto camera = std::make_shared<core::Camera>(
                        std::move(r), std::move(t),
                        static_cast<float>(per_lens ? pose.fx : s->fx * sx),
                        static_cast<float>(per_lens ? pose.fy : s->fy * sy),
                        static_cast<float>(per_lens ? pose.cx : (s->cx + 0.5) * sx - 0.5),
                        static_cast<float>(per_lens ? pose.cy : (s->cy + 0.5) * sy - 0.5),
                        core::Tensor::from_vector(
                            std::vector<float>(s->radial_distortion.begin(), s->radial_distortion.end()),
                            {4}, core::Device::CPU),
                        core::Tensor::from_vector(
                            std::vector<float>(s->tangential_distortion.begin(), s->tangential_distortion.end()),
                            {2}, core::Device::CPU),
                        s->fisheye ? core::CameraModelType::FISHEYE : core::CameraModelType::PINHOLE,
                        image_name, pose.image_path, std::filesystem::path{}, width, height, uid);
                    camera->set_has_image(!pose.image_path.empty());
                    const auto id = scene->addCamera(camera_name, group->id, std::move(camera));
                    camera_node = scene->getNodeById(id);
                    camera_node->training_enabled = false;
                    camera_nodes_[pose.id] = camera_node->uuid;
                    const auto color = pose.lens_index == 0 ? glm::vec4(1.0f, 0.65f, 0.12f, 1.0f)
                                                            : glm::vec4(0.1f, 0.85f, 1.0f, 1.0f);
                    setCameraFrustumStyle(camera_node->camera,
                                          {.scale = 1.8f, .color = color, .always_visible = true});
                }
                if (camera_node->camera->image_path() != pose.image_path) {
                    camera_node->camera->set_image_path(pose.image_path);
                    camera_node->camera->set_has_image(!pose.image_path.empty());
                    camera_node->image_path = core::path_to_utf8(pose.image_path);
                }
                glm::mat4 world(1.0f);
                for (int j = 0; j < 3; ++j) {
                    world[3][j] = static_cast<float>(pose.center[j]);
                    for (int i = 0; i < 3; ++i)
                        world[i][j] = static_cast<float>(pose.rotation[i][j]);
                }
                if (pose.id == UINT32_MAX && !live_updates.empty()) {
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
                } else {
                    scene->setNodeTransform(camera_node->id, world);
                }
            }
            group = scene->getNodeByUuid(cameras_);
            if (group)
                group->gaussian_count = camera_nodes_.size();
            bulk_revision_ = s->bulk_revision;
            displayed_bulk_ = latest;
            displayed_map_version_ = latest->map_version;

            // Use transient scene mutations for live SLAM updates so incremental trajectory/depth
            // appends do not trigger full Scene Graph / collision-mesh / selection-mask rebuilds every tick.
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
                            depth_source_.is_valid() ? depth_source_.shape()[0] : size_t{0},
                            depth_node && scene->isNodeEffectivelyVisible(depth_node->id),
                            {}};
            if (scene->isNodeEffectivelyVisible(scene->getNodeByUuid(root_)->id))
                publication_.presentation = python::request_viewport_presentation();
            if (record_presentations_)
                publications_.push_back(publication_);
            if (!latest->running && !finalized_) {
                // Skip deep-cloning multi-million-point SLAM clouds into undo history.
                finalized_ = true;
            }
            python::request_redraw();
            return created;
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

    std::string SlamScenePublisher::name() const { return impl_->name_; }

    bool SlamScenePublisher::lidarColor() const { return impl_->lidar_color_; }

    void SlamScenePublisher::setLidarColor(bool enabled) {
        if (impl_->lidar_color_ == enabled)
            return;
        impl_->lidar_color_ = enabled;
        impl_->lidar_color_applied_ = false;
        impl_->applyLiveCloudColors();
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
        result.displayed_surface_points = impl_->depth_source_.is_valid() ? impl_->depth_source_.shape()[0] : size_t{0};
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
        SlamViewportState result;
        result.center = to_array(center);
        result.forward = to_array(glm::normalize(glm::vec3(world[2])));
        result.up = to_array(-glm::normalize(glm::vec3(world[1])));
        result.camera_span = impl_->camera_span_ * static_cast<double>(glm::length(glm::vec3(world[0])));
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
