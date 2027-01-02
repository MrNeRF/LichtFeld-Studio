/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "rig_session.hpp"
#include "colmap_export.hpp"
#include "cuda/rig_visibility_cuda.hpp"
#include "depth.hpp"
#include "depth_orientation.hpp"
#include "engine/camera_model.hpp"
#include "engine/map.hpp"
#include "gravity_estimator.hpp"
#include "operator_mask.hpp"
#include "preview.hpp"
#include "recording_calibration.hpp"
#include "rig_depth.hpp"
#include "rig_depth_schedule.hpp"
#include "rig_observation_provenance.hpp"
#include "rig_self_calibration.hpp"
#include "slam/capture_source.hpp"
#include "sparse_point_buffer.hpp"
#include "tracker.hpp"
#include "vi_mcap.hpp"
#include "vi_metric_align.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <compare>
#include <condition_variable>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <cstring>
#include <deque>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <span>
#include <stdexcept>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace lfs::slam {
    bool rigProjectedAnchorInPhysicalDomain(const CameraSample& view, const rig::RigFrontendCamera& lens,
                                            glm::dvec3 world) {
        const auto optical = glm::transpose(view.rotation) * (world - view.center);
        const Eigen::Vector3d sensor = rigDepthFaceRotation(view.depth_view_index % 6) *
                                       Eigen::Vector3d(optical.x, optical.y, optical.z);
        return rig::project(lens.calibration, sensor, lens.image, true, lens.inverse_branch).has_value();
    }

    RigDepthProjectionVisibility rigDepthProjectionVisibility(const CameraSample& view,
                                                              std::span<const rig::MapPoint> points) {
        RigDepthProjectionVisibility visibility;
        visibility.camera = view;
        const int w = view.image_width;
        const int h = view.image_height;
        const size_t pixels = size_t(w) * size_t(h);
        visibility.nearest_depth.assign(pixels, std::numeric_limits<float>::infinity());
        visibility.nearest_landmark.assign(pixels, UINT32_MAX);
        // Hoist R^T (GLM dmat3 is column-major: rotation[col][row], so row r of R^T is column r of rotation).
        const double r00 = view.rotation[0][0], r01 = view.rotation[0][1], r02 = view.rotation[0][2];
        const double r10 = view.rotation[1][0], r11 = view.rotation[1][1], r12 = view.rotation[1][2];
        const double r20 = view.rotation[2][0], r21 = view.rotation[2][1], r22 = view.rotation[2][2];
        const double cx_w = view.center.x, cy_w = view.center.y, cz_w = view.center.z;
        const double fx = view.fx, fy = view.fy, cx = view.cx, cy = view.cy;
        const double max_u = double(w - 1);
        const double max_v = double(h - 1);
        float* nearest_depth = visibility.nearest_depth.data();
        uint32_t* nearest_landmark = visibility.nearest_landmark.data();
        for (const auto& point : points) {
            if (point.id > UINT32_MAX)
                continue;
            const double dx = double(point.position.x()) - cx_w;
            const double dy = double(point.position.y()) - cy_w;
            const double dz = double(point.position.z()) - cz_w;
            const double pz = r20 * dx + r21 * dy + r22 * dz;
            if (!(pz > 0.0) || !std::isfinite(pz))
                continue;
            const double inv_z = 1.0 / pz;
            const double px = r00 * dx + r01 * dy + r02 * dz;
            const double py = r10 * dx + r11 * dy + r12 * dz;
            const double u = fx * (px * inv_z) + cx;
            const double v = fy * (py * inv_z) + cy;
            if (!(u >= 0.0) || !(v >= 0.0) || u >= max_u || v >= max_v)
                continue;
            const size_t pixel = size_t(std::lround(v)) * size_t(w) + size_t(std::lround(u));
            const float zf = float(pz);
            if (zf < nearest_depth[pixel] ||
                (zf == nearest_depth[pixel] && point.id < nearest_landmark[pixel])) {
                nearest_depth[pixel] = zf;
                nearest_landmark[pixel] = uint32_t(point.id);
            }
        }
        return visibility;
    }

    std::optional<uint32_t> RigDepthProjectionVisibility::occluder(glm::dvec3 world) const {
        const auto pc = glm::transpose(camera.rotation) * (world - camera.center);
        if (!(pc.z > 0) || !std::isfinite(pc.z))
            return std::nullopt;
        const double u = camera.fx * pc.x / pc.z + camera.cx, v = camera.fy * pc.y / pc.z + camera.cy;
        if (!std::isfinite(u) || !std::isfinite(v) || u < 2 || v < 2 ||
            u >= camera.image_width - 2 || v >= camera.image_height - 2)
            return std::nullopt;
        const size_t pixel = size_t(std::lround(v)) * camera.image_width + size_t(std::lround(u));
        // Only structure on this sampled face ray can veto the projection.
        // Nearby sparse points on another pixel do not certify occlusion.
        if (nearest_depth[pixel] < float(pc.z * 0.9))
            return nearest_landmark[pixel];
        return std::nullopt;
    }

    namespace {
        using Clock = std::chrono::steady_clock;
        double elapsed(Clock::time_point begin) { return std::chrono::duration<double>(Clock::now() - begin).count(); }
        uint64_t now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(); }
        CameraSample cameraSample(const rig::FramePose& pose, const rig::RigFrontendCamera& lens, unsigned index, uint32_t id) {
            CameraSample sample;
            sample.id = id;
            sample.timestamp = pose.timestamp;
            sample.lens_index = index;
            const Eigen::Matrix3d rotation = pose.rotation.transpose() * lens.R_sr.transpose();
            const Eigen::Vector3d center = pose.center - rotation * lens.t_sr;
            for (int row = 0; row < 3; ++row) {
                sample.center[row] = center[row];
                for (int col = 0; col < 3; ++col)
                    sample.rotation[col][row] = rotation(row, col);
            }
            sample.pair_index = pose.pair_index;
            sample.image_width = lens.image.output_width;
            sample.image_height = lens.image.output_height;
            sample.fx = lens.calibration.camera_matrix(0, 0) * lens.image.scale_x;
            sample.fy = lens.calibration.camera_matrix(1, 1) * lens.image.scale_y;
            const auto principal = lens.image.forward(lens.calibration.camera_matrix.block<2, 1>(0, 2));
            sample.cx = principal.x();
            sample.cy = principal.y();
            sample.theta_max_rad = lens.calibration.theta_max;
            if (pose.has_omega_rig && pose.omega_rig.allFinite()) {
                const Eigen::Vector3d omega_s = lens.R_sr * pose.omega_rig;
                if (omega_s.allFinite()) {
                    sample.omega_camera = {omega_s.x(), omega_s.y(), omega_s.z()};
                    sample.has_omega_camera = true;
                    sample.omega_from_gyro = pose.omega_from_gyro;
                }
            }
            if (pose.has_velocity_world && pose.velocity_world.allFinite()) {
                const Eigen::Matrix3d R_cw_s = lens.R_sr * pose.rotation;
                Eigen::Vector3d vel_s = R_cw_s * pose.velocity_world;
                if (sample.has_omega_camera) {
                    const Eigen::Vector3d omega_s(sample.omega_camera.x, sample.omega_camera.y, sample.omega_camera.z);
                    vel_s -= omega_s.cross(lens.t_sr);
                }
                if (vel_s.allFinite()) {
                    sample.velocity_camera = {vel_s.x(), vel_s.y(), vel_s.z()};
                    sample.has_velocity_camera = true;
                }
            }
            return sample;
        }
        glm::dmat2 glmCovariance(const Eigen::Matrix2d& m) {
            return glm::dmat2(m(0, 0), m(1, 0), m(0, 1), m(1, 1));
        }
        ObservationLink observationLink(const rig::MapObservationLink& rec) {
            if (RigDepthProjector::tryViewId(rec.pair_index_a, rec.lens_a, rec.face_a) != rec.depth_view_a ||
                RigDepthProjector::tryViewId(rec.pair_index_b, rec.lens_b, rec.face_b) != rec.depth_view_b)
                throw std::logic_error("Rig observation provenance depth-view identity is inconsistent");
            if (!rec.physical_observation_id_a || !rec.physical_observation_id_b)
                throw std::logic_error("Rig observation provenance is missing physical endpoint identity");
            ObservationLink link;
            link.observation_id = rec.observation_id;
            link.track_id = rec.track_id;
            link.chain_id_a = rec.chain_id_a;
            link.chain_id_b = rec.chain_id_b;
            link.keyframe_a = rec.depth_view_a;
            link.keyframe_b = rec.depth_view_b;
            link.keypoint_a = rec.keypoint_a;
            link.keypoint_b = rec.keypoint_b;
            if (rec.origin == 0)
                link.origin = ObservationOrigin::Sequential;
            else if (rec.origin == 1)
                link.origin = ObservationOrigin::Loop;
            else if (rec.origin == 3)
                link.origin = ObservationOrigin::LocalGeometry;
            else
                throw std::logic_error("Rig observation provenance forwarded an unlabeled origin");
            link.empirical_weight = rec.empirical_weight;
            link.image_sigma_px = rec.image_sigma_px;
            link.quality_flags = rec.quality_flags;
            link.endpoint_covariance_a = glmCovariance(rec.endpoint_covariance_a);
            link.endpoint_covariance_b = glmCovariance(rec.endpoint_covariance_b);
            link.rectified_covariance = glmCovariance(rec.rectified_covariance);
            return link;
        }
        struct ViewEndpointKey {
            uint32_t keypoint = 0;
            uint64_t physical = 0;
            auto operator<=>(const ViewEndpointKey&) const = default;
        };
        struct ViewEndpointHash {
            size_t operator()(const ViewEndpointKey& key) const noexcept {
                size_t h = std::hash<uint64_t>{}(key.physical);
                h ^= std::hash<uint32_t>{}(key.keypoint) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                return h;
            }
        };

        struct DepthRefreshIndex {
            using Binding = std::pair<ViewEndpointKey, uint64_t>;
            std::unordered_map<uint64_t, std::vector<uint64_t>> sources;
            std::unordered_map<uint64_t, std::vector<const rig::DepthObservation*>> delayed_by_pair;
            std::unordered_map<uint64_t, std::vector<Binding>> bindings;

            DepthRefreshIndex(const rig::MapSnapshot& map, const std::map<uint32_t, CameraSample>& views,
                              const std::vector<std::pair<uint32_t, CameraSample*>>& refresh, bool force) {
                if (refresh.empty())
                    return;

                // rigMap emits contiguous rows per keyframe. Index runs first so temporal
                // fallback considers only pairs with observations, including outside the window.
                const std::span<const rig::DepthObservation> rows = map.keyframe_depth_observations;
                std::vector<std::span<const rig::DepthObservation>> runs;
                std::unordered_set<uint64_t> observed;
                for (size_t first = 0; first < rows.size();) {
                    const uint64_t pair = rows[first].pair_index;
                    size_t end = first + 1;
                    while (end < rows.size() && rows[end].pair_index == pair)
                        ++end;
                    runs.push_back(rows.subspan(first, end - first));
                    observed.insert(pair);
                    first = end;
                }
                std::unordered_map<uint64_t, double> pair_time;
                pair_time.reserve(observed.size());
                for (const auto& [id, view] : views) {
                    if (observed.contains(id / 12))
                        pair_time.try_emplace(id / 12, view.timestamp);
                }
                std::unordered_set<uint64_t> needed_pairs;
                for (const auto& [id, view] : refresh) {
                    const uint64_t pair = id / 12;
                    auto [it, inserted] = sources.try_emplace(pair);
                    if (!inserted)
                        continue;
                    auto& pairs = it->second;
                    constexpr size_t limit = 11;
                    pairs.reserve(limit);
                    pairs.push_back(pair);
                    const auto unseen = [&](uint64_t other) {
                        return std::find(pairs.begin(), pairs.end(), other) == pairs.end();
                    };
                    if (const auto neighbours = map.depth_covisibility_neighbour_pairs.find(pair);
                        neighbours != map.depth_covisibility_neighbour_pairs.end()) {
                        for (const auto other : neighbours->second) {
                            if (unseen(other))
                                pairs.push_back(other);
                            if (pairs.size() == limit)
                                break;
                        }
                    }
                    if (pairs.size() < limit) {
                        std::vector<std::pair<double, uint64_t>> temporal;
                        temporal.reserve(pair_time.size());
                        for (const auto& [other, timestamp] : pair_time) {
                            if (std::isfinite(timestamp) && unseen(other))
                                temporal.emplace_back(std::abs(timestamp - view->timestamp), other);
                        }
                        const size_t count = std::min(limit - pairs.size(), temporal.size());
                        std::partial_sort(temporal.begin(), temporal.begin() + count, temporal.end());
                        for (size_t i = 0; i < count; ++i)
                            pairs.push_back(temporal[i].second);
                    }
                    needed_pairs.insert(pairs.begin(), pairs.end());
                }
                delayed_by_pair.reserve(needed_pairs.size());
                for (const auto run : runs) {
                    const uint64_t pair = run.front().pair_index;
                    if (!needed_pairs.contains(pair))
                        continue;
                    auto& delayed = delayed_by_pair[pair];
                    delayed.reserve(delayed.size() + run.size());
                    for (const auto& row : run)
                        delayed.push_back(&row);
                }

                // An empty live keyframe retires every old association. A culled
                // keyframe or periodic exposure has no authoritative bindings.
                bindings.reserve(sources.size());
                std::vector<uint64_t> live;
                for (const auto pair : map.provenance_handoff.live_keyframe_pair_indices) {
                    if (sources.contains(pair) && bindings.try_emplace(pair).second)
                        live.push_back(pair);
                }
                const auto index_pair = [&](size_t i) {
                    const auto pair = live[i];
                    const auto delayed = delayed_by_pair.find(pair);
                    if (delayed == delayed_by_pair.end())
                        return;
                    auto& entries = bindings.at(pair);
                    entries.reserve(delayed->second.size());
                    for (const auto* row : delayed->second) {
                        const auto physical = rigPhysicalObservationId(pair, row->lens, row->physical_keypoint_index);
                        entries.emplace_back(ViewEndpointKey{row->keypoint_index, physical}, row->landmark_id);
                    }
                    const auto by_endpoint = [](const Binding& a, const Binding& b) { return a.first < b.first; };
                    if (!std::is_sorted(entries.begin(), entries.end(), by_endpoint))
                        std::stable_sort(entries.begin(), entries.end(), by_endpoint);
                };
                if (force && live.size() > 1) {
                    tbb::parallel_for(size_t{0}, live.size(), index_pair);
                } else {
                    for (size_t i = 0; i < live.size(); ++i)
                        index_pair(i);
                }
            }
        };

        struct NativeColmapCamera {
            int model_id = 0; // 5 = OPENCV_FISHEYE, 10 = THIN_PRISM_FISHEYE
            int width = 0;
            int height = 0;
            std::vector<double> params;
            double rms_error_px = 0.0;
            double max_error_px = 0.0;
            double radial_limit_deg = 0.0;
        };

        rig::ImageAffine makeNativeAffine(const rig::LensCalibration& cal, int native_w, int native_h) {
            rig::ImageAffine aff;
            aff.scale_x = double(native_w) / double(std::max(1, cal.width));
            aff.scale_y = double(native_h) / double(std::max(1, cal.height));
            aff.offset_x = 0.5 * aff.scale_x - 0.5;
            aff.offset_y = 0.5 * aff.scale_y - 0.5;
            aff.output_width = native_w;
            aff.output_height = native_h;
            return aff;
        }

        double radialSlopeLimit(double k1, double k2, double k3, double k4) {
            const auto slope = [&](double th) {
                const double s = th * th;
                return 1.0 + s * (3.0 * k1 + s * (5.0 * k2 + s * (7.0 * k3 + s * 9.0 * k4)));
            };
            constexpr int steps = 2048;
            for (int i = 1; i <= steps; ++i) {
                double hi = std::numbers::pi * double(i) / double(steps);
                if (slope(hi) > 0.0)
                    continue;
                double lo = std::numbers::pi * double(i - 1) / double(steps);
                for (int j = 0; j < 40; ++j) {
                    const double mid = 0.5 * (lo + hi);
                    (slope(mid) > 0.0 ? lo : hi) = mid;
                }
                return lo;
            }
            return std::numbers::pi;
        }

        NativeColmapCamera rigLensToNativeColmapCamera(const rig::RigFrontendCamera& lens,
                                                       int native_w, int native_h) {
            NativeColmapCamera out;
            if (native_w <= 0 || native_h <= 0)
                return out;
            out.width = native_w;
            out.height = native_h;
            const auto& cal = lens.calibration;
            const auto native_affine = makeNativeAffine(cal, native_w, native_h);
            const double fx0 = cal.camera_matrix(0, 0) * native_affine.scale_x;
            const double fy0 = cal.camera_matrix(1, 1) * native_affine.scale_y;
            const Eigen::Vector2d p0 = native_affine.forward(cal.camera_matrix.block<2, 1>(0, 2));
            const double cx0 = p0.x();
            const double cy0 = p0.y();
            if (!(fx0 > 0.0) || !(fy0 > 0.0) || !std::isfinite(cx0) || !std::isfinite(cy0))
                return out;

            if (cal.model == rig::LensModel::ThetaPolynomial4) {
                out.model_id = 5; // OPENCV_FISHEYE
                out.params = {fx0, fy0, cx0 + 0.5, cy0 + 0.5,
                              cal.theta_polynomial[0], cal.theta_polynomial[1],
                              cal.theta_polynomial[2], cal.theta_polynomial[3]};
                out.rms_error_px = 0.0;
                out.max_error_px = 0.0;
                out.radial_limit_deg =
                    radialSlopeLimit(cal.theta_polynomial[0], cal.theta_polynomial[1],
                                     cal.theta_polynomial[2], cal.theta_polynomial[3]) *
                    (180.0 / std::numbers::pi);
                return out;
            }

            // Fit OPENCV_FISHEYE (5) or THIN_PRISM_FISHEYE (10) directly against rig::project
            // across the full valid native-resolution ray domain using exact linear least squares.
            struct RaySample {
                double uu = 0.0;
                double vv = 0.0;
                double theta = 0.0;
                double target_dx = 0.0;
                double target_dy = 0.0;
            };
            std::vector<RaySample> samples;
            samples.reserve(96 * 48);
            const double theta_scan_max =
                cal.model == rig::LensModel::ThetaPolynomial5Tangential
                    ? std::min(cal.theta_max, std::numbers::pi - 0.05)
                    : 2.35;
            double max_valid_theta = 0.0;
            for (int ti = 1; ti <= 96; ++ti) {
                const double theta = theta_scan_max * double(ti) / 96.0;
                const double st = std::sin(theta);
                const double ct = std::cos(theta);
                for (int pi_idx = 0; pi_idx < 48; ++pi_idx) {
                    const double phi = (2.0 * std::numbers::pi * double(pi_idx)) / 48.0;
                    const double cp = std::cos(phi);
                    const double sp = std::sin(phi);
                    const Eigen::Vector3d ray(st * cp, st * sp, ct);
                    const auto proj = rig::project(cal, ray, native_affine, true, lens.inverse_branch);
                    if (!proj)
                        continue;
                    if (proj->x() < 0.0 || proj->y() < 0.0 ||
                        proj->x() > double(native_w - 1) || proj->y() > double(native_h - 1))
                        continue;
                    samples.push_back({theta * cp, theta * sp, theta,
                                       (proj->x() - cx0) / fx0, (proj->y() - cy0) / fy0});
                    max_valid_theta = std::max(max_valid_theta, theta);
                }
            }
            if (samples.size() < 64)
                return out;

            bool use_thin_prism = false;
            if (cal.model == rig::LensModel::ThetaPolynomial5Tangential) {
                use_thin_prism = std::abs(cal.theta_tangential[0]) > 1e-8 ||
                                 std::abs(cal.theta_tangential[1]) > 1e-8;
            } else if (cal.model == rig::LensModel::Insta360Unified) {
                use_thin_prism = std::abs(cal.insta360_distortion[3]) > 1e-8 ||
                                 std::abs(cal.insta360_distortion[4]) > 1e-8;
            }

            const int num_vars = use_thin_prism ? 9 : 5;
            Eigen::MatrixXd H_base = Eigen::MatrixXd::Zero(num_vars, num_vars);
            Eigen::VectorXd b_base = Eigen::VectorXd::Zero(num_vars);
            Eigen::VectorXd row_x(num_vars);
            Eigen::VectorXd row_y(num_vars);

            for (const auto& smp : samples) {
                const double r2 = smp.theta * smp.theta;
                const double r4 = r2 * r2;
                const double r6 = r4 * r2;
                const double r8 = r4 * r4;
                row_x.setZero();
                row_y.setZero();
                row_x(0) = smp.uu;
                row_x(1) = smp.uu * r2;
                row_x(2) = smp.uu * r4;
                row_x(3) = smp.uu * r6;
                row_x(4) = smp.uu * r8;
                row_y(0) = smp.vv;
                row_y(1) = smp.vv * r2;
                row_y(2) = smp.vv * r4;
                row_y(3) = smp.vv * r6;
                row_y(4) = smp.vv * r8;
                if (use_thin_prism) {
                    const double u2 = smp.uu * smp.uu;
                    const double uv = smp.uu * smp.vv;
                    const double v2 = smp.vv * smp.vv;
                    row_x(5) = 2.0 * uv;
                    row_x(6) = r2 + 2.0 * u2;
                    row_x(7) = r2;
                    row_y(5) = r2 + 2.0 * v2;
                    row_y(6) = 2.0 * uv;
                    row_y(8) = r2;
                }
                H_base.noalias() += row_x * row_x.transpose() + row_y * row_y.transpose();
                b_base.noalias() += row_x * smp.target_dx + row_y * smp.target_dy;
            }

            constexpr std::array<double, 7> ridges = {0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0};
            double best_rms = std::numeric_limits<double>::infinity();
            for (const double ridge : ridges) {
                Eigen::MatrixXd H = H_base;
                for (int d = 3; d < num_vars; ++d)
                    H(d, d) += ridge * double(samples.size());
                const Eigen::VectorXd sol = H.ldlt().solve(b_base);
                if (!sol.allFinite() || !(sol(0) > 0.05))
                    continue;
                const double s = sol(0);
                const double k1 = sol(1) / s;
                const double k2 = sol(2) / s;
                const double k3 = sol(3) / s;
                const double k4 = sol(4) / s;
                const double p1 = use_thin_prism ? sol(5) / s : 0.0;
                const double p2 = use_thin_prism ? sol(6) / s : 0.0;
                const double sx1 = use_thin_prism ? sol(7) / s : 0.0;
                const double sy1 = use_thin_prism ? sol(8) / s : 0.0;
                const double limit = radialSlopeLimit(k1, k2, k3, k4);
                const bool mono_ok = limit >= max_valid_theta * 0.995;

                double sum_sq = 0.0;
                double max_err = 0.0;
                const double fx_fit = fx0 * s;
                const double fy_fit = fy0 * s;
                for (const auto& smp : samples) {
                    const double r2 = smp.theta * smp.theta;
                    const double r4 = r2 * r2;
                    const double r6 = r4 * r2;
                    const double r8 = r4 * r4;
                    const double rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6 + k4 * r8;
                    double dx = smp.uu * rad;
                    double dy = smp.vv * rad;
                    if (use_thin_prism) {
                        const double u2 = smp.uu * smp.uu;
                        const double uv = smp.uu * smp.vv;
                        const double v2 = smp.vv * smp.vv;
                        dx += 2.0 * p1 * uv + p2 * (r2 + 2.0 * u2) + sx1 * r2;
                        dy += 2.0 * p2 * uv + p1 * (r2 + 2.0 * v2) + sy1 * r2;
                    }
                    const double ex = fx_fit * dx - fx0 * smp.target_dx;
                    const double ey = fy_fit * dy - fy0 * smp.target_dy;
                    const double e2 = ex * ex + ey * ey;
                    sum_sq += e2;
                    max_err = std::max(max_err, std::sqrt(e2));
                }
                const double rms = std::sqrt(sum_sq / double(samples.size()));
                if (mono_ok || rms < best_rms) {
                    best_rms = rms;
                    out.rms_error_px = rms;
                    out.max_error_px = max_err;
                    out.radial_limit_deg = limit * (180.0 / std::numbers::pi);
                    if (use_thin_prism) {
                        out.model_id = 10; // THIN_PRISM_FISHEYE: fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1
                        out.params = {fx_fit, fy_fit, cx0 + 0.5, cy0 + 0.5,
                                      k1, k2, p1, p2, k3, k4, sx1, sy1};
                    } else {
                        out.model_id = 5; // OPENCV_FISHEYE: fx, fy, cx, cy, k1, k2, k3, k4
                        out.params = {fx_fit, fy_fit, cx0 + 0.5, cy0 + 0.5, k1, k2, k3, k4};
                    }
                    if (mono_ok)
                        break;
                }
            }
            return out;
        }

        core::Tensor buildNativeLensValidMask(const rig::RigFrontendCamera& lens,
                                              int native_w, int native_h,
                                              const core::Tensor& sample_rgb_tracking,
                                              const CaptureMaskSpec* capture_masks = nullptr,
                                              const size_t lens_idx = 0) {
            if (native_w <= 0 || native_h <= 0)
                return {};
            const auto& cal = lens.calibration;
            const auto native_affine = makeNativeAffine(cal, native_w, native_h);
            const Eigen::Vector2d p0 = native_affine.forward(cal.camera_matrix.block<2, 1>(0, 2));
            const double cx_native = p0.x();
            const double cy_native = p0.y();

            // Evaluate exact rig::unproject domain on a coarse grid (up to 512x512) so full 4K masks build in < 10ms.
            const int gw = std::min(native_w, 512);
            const int gh = std::min(native_h, 512);
            std::vector<uint8_t> coarse(size_t(gw) * size_t(gh), 0);
            for (int gy = 0; gy < gh; ++gy) {
                const double py = (double(gy) + 0.5) * double(native_h) / double(gh) - 0.5;
                for (int gx = 0; gx < gw; ++gx) {
                    const double px = (double(gx) + 0.5) * double(native_w) / double(gw) - 0.5;
                    const auto ray = rig::unproject(cal, Eigen::Vector2d(px, py), native_affine, lens.inverse_branch);
                    if (!ray)
                        continue;
                    const auto back = rig::project(cal, *ray, native_affine, true, lens.inverse_branch);
                    if (back && (*back - Eigen::Vector2d(px, py)).norm() <= 3.0)
                        coarse[size_t(gy) * size_t(gw) + size_t(gx)] = 255;
                }
            }

            // Detect circular fisheye aperture edge from tracking RGB when all 4 corners are dark.
            const bool allow_circle = !capture_masks || capture_masks->enable_lens_circle;
            bool clip_circle = false;
            double circle_r_sq = 0.0;
            // Compute calibrated 90-degree equatorial radius independently of photometric caps.
            const double native_min = double(std::min(native_w, native_h));
            double r_90_max = 0.0;
            bool equator_verified = false;
            {
                constexpr int kEqAzimuths = 32;
                int r_90_valid = 0;
                for (int ai = 0; ai < kEqAzimuths; ++ai) {
                    const double phi = (2.0 * std::numbers::pi * double(ai)) / double(kEqAzimuths);
                    // Retain lens-domain validation without output-bounds clipping so wide/eccentric
                    // fisheyes still establish their full calibrated equatorial radius.
                    const auto proj90 = rig::project(
                        cal, Eigen::Vector3d(std::cos(phi), std::sin(phi), 0.0), native_affine, false,
                        lens.inverse_branch);
                    if (proj90 && std::isfinite(proj90->x()) && std::isfinite(proj90->y())) {
                        const double dist = std::hypot(proj90->x() - cx_native, proj90->y() - cy_native);
                        if (dist > 32.0) {
                            r_90_max = std::max(r_90_max, dist);
                            ++r_90_valid;
                        }
                    }
                }
                equator_verified = (r_90_valid == kEqAzimuths);
            }
            // Account for export-side 9x9 square erosion (diagonal reach ~5.66 output px) plus
            // downsampling/resampling slack so calibrated 90-degree equatorial support survives export.
            const double erosion_margin = std::max(8.0, 0.008 * native_min);
            const double r_90_floor = equator_verified ? (r_90_max + erosion_margin) : 0.0;
            if (allow_circle && equator_verified && r_90_floor <= 0.495 * native_min &&
                sample_rgb_tracking.is_valid() && sample_rgb_tracking.ndim() == 3 &&
                sample_rgb_tracking.shape()[2] == 3 && sample_rgb_tracking.dtype() == core::DataType::UInt8) {
                const auto cpu = sample_rgb_tracking.cpu().contiguous();
                const int tw = int(cpu.shape()[1]);
                const int th = int(cpu.shape()[0]);
                const double cx_trk = cx_native * double(tw) / double(native_w);
                const double cy_trk = cy_native * double(th) / double(native_h);
                if (const auto r_trk = detectPhotometricFisheyeApertureRadius(
                        cpu.ptr<uint8_t>(), tw, th, cx_trk, cy_trk, /*inset_fraction=*/0.015)) {
                    const double scale = 0.5 * (double(native_w) / double(tw) + double(native_h) / double(th));
                    double r_nat = std::min(*r_trk * scale, 0.495 * native_min);
                    r_nat = std::max(r_nat, r_90_floor);
                    if (r_nat > 32.0) {
                        clip_circle = true;
                        circle_r_sq = r_nat * r_nat;
                    }
                }
            }
            if (capture_masks && capture_masks->enable_lens_circle) {
                const double frac = capture_masks->effectiveCircleRadiusFraction(lens_idx, 0.0);
                // Distinguish explicit user customizations from the default 0.455 UI fallback, and never
                // let a default fallback defeat calibrated 90-degree equatorial overlap or unverified geometry.
                const bool is_default_fallback = std::abs(frac - 0.455) <= 1e-6;
                const bool allow_fallback_clip =
                    !is_default_fallback || (!clip_circle && equator_verified && r_90_floor <= 0.495 * native_min);
                if (frac > 0.0 && frac < 0.5 && allow_fallback_clip) {
                    double r_cfg = frac * native_min;
                    if (is_default_fallback)
                        r_cfg = std::max(r_cfg, r_90_floor);
                    if (r_cfg > 32.0) {
                        const double r_cfg_sq = r_cfg * r_cfg;
                        circle_r_sq = clip_circle ? std::min(circle_r_sq, r_cfg_sq) : r_cfg_sq;
                        clip_circle = true;
                    }
                }
            }

            auto mask = core::Tensor::empty_unpinned({size_t(native_h), size_t(native_w)}, core::DataType::UInt8);
            uint8_t* dst = mask.ptr<uint8_t>();
            const double gx_scale = double(gw) / double(native_w);
            const double gy_scale = double(gh) / double(native_h);
            bool any_invalid = false;
            for (int y = 0; y < native_h; ++y) {
                const double dy = double(y) - cy_native;
                const double gy_f = (double(y) + 0.5) * gy_scale - 0.5;
                const int gy0 = std::clamp(int(std::floor(gy_f)), 0, gh - 1);
                const int gy1 = std::clamp(gy0 + 1, 0, gh - 1);
                const uint8_t* row0 = coarse.data() + size_t(gy0) * size_t(gw);
                const uint8_t* row1 = coarse.data() + size_t(gy1) * size_t(gw);
                uint8_t* out_row = dst + size_t(y) * size_t(native_w);
                for (int x = 0; x < native_w; ++x) {
                    const double dx = double(x) - cx_native;
                    bool valid = !clip_circle || (dx * dx + dy * dy <= circle_r_sq);
                    if (valid) {
                        const double gx_f = (double(x) + 0.5) * gx_scale - 0.5;
                        const int gx0 = std::clamp(int(std::floor(gx_f)), 0, gw - 1);
                        const int gx1 = std::clamp(gx0 + 1, 0, gw - 1);
                        valid = row0[gx0] && row0[gx1] && row1[gx0] && row1[gx1];
                    }
                    out_row[x] = valid ? 255 : 0;
                    if (!valid)
                        any_invalid = true;
                }
            }
            if (!any_invalid)
                return {};
            return mask;
        }

        uint64_t rigClipBodyKey(const RecordingMetadata& meta,
                                const std::array<int, 2>& widths,
                                const std::array<int, 2>& heights) {
            uint64_t h = 14695981039346656037ULL;
            auto mix_byte = [&](const uint8_t b) {
                h ^= b;
                h *= 1099511628211ULL;
            };
            auto mix_u64 = [&](const uint64_t v) {
                for (unsigned shift = 0; shift < 64; shift += 8)
                    mix_byte(static_cast<uint8_t>((v >> shift) & 0xffu));
            };
            auto mix_str = [&](const std::string_view s) {
                mix_u64(s.size());
                for (const char c : s)
                    mix_byte(static_cast<uint8_t>(c));
            };
            mix_u64(static_cast<uint64_t>(std::max(0, widths[0])));
            mix_u64(static_cast<uint64_t>(std::max(0, heights[0])));
            mix_u64(static_cast<uint64_t>(std::max(0, widths[1])));
            mix_u64(static_cast<uint64_t>(std::max(0, heights[1])));
            if (meta.insta360 && meta.insta360->maker && meta.insta360->maker->body_fingerprint) {
                mix_u64(1u);
                mix_u64(*meta.insta360->maker->body_fingerprint);
            } else if (meta.dji_identity && !meta.dji_identity->serial.empty()) {
                mix_u64(2u);
                mix_str(meta.dji_identity->serial);
            } else if (!meta.dji_osmo.empty()) {
                mix_u64(3u);
                for (const auto& osmo : meta.dji_osmo) {
                    mix_str(osmo.product);
                    mix_str(osmo.serial);
                    for (const auto& prof : osmo.dewarp_profiles) {
                        mix_u64(prof.schema_slot);
                        mix_str(prof.kind);
                        mix_u64(static_cast<uint64_t>(std::llround(double(prof.fx) * 1e4)));
                        mix_u64(static_cast<uint64_t>(std::llround(double(prof.fy) * 1e4)));
                        mix_u64(static_cast<uint64_t>(std::llround(double(prof.cx) * 1e4)));
                        mix_u64(static_cast<uint64_t>(std::llround(double(prof.cy) * 1e4)));
                    }
                }
            } else {
                mix_u64(0u);
            }
            return h;
        }
    } // namespace
    struct RigTrackingPipeline::Impl {
        struct RigBodyState {
            uint64_t body_key = 0;
            rig::RigFrontendOptions cameras;
            RigSelfCalibrationReport self_calib_report;
            RigCalibrationPolicy calibration_policy;
            std::string calibration_source;
            std::unique_ptr<rig::RigFrontend> frontend;
            std::unique_ptr<RigDepthProjector> depth_projector;
            std::array<int, 2> source_width{0, 0};
            std::array<int, 2> source_height{0, 0};
            std::array<NativeColmapCamera, 2> native_colmap;
            std::array<core::Tensor, 2> native_valid_masks;
            std::array<core::Tensor, 2> native_mask_sample_rgb;
            std::array<bool, 2> native_valid_masks_built{false, false};
            std::array<core::Tensor, 2> tracking_aperture_masks;
            std::array<bool, 2> tracking_aperture_masks_built{false, false};
            std::array<int, 2> tracking_aperture_mask_probes{0, 0};
            std::array<std::vector<double>, 2> tracking_aperture_r_votes;
            std::vector<size_t> clip_indices;

            unsigned primaryLens() const { return cameras.single_lens >= 0 ? unsigned(cameras.single_lens) : 0u; }
        };
        Options options;
        GravityEstimator gravity;
        std::stop_token stop;
        std::vector<RigBodyState> bodies;
        uint8_t active_body_index = 0;
        std::unordered_map<uint64_t, uint8_t> pair_body_index;
        std::unique_ptr<RigVideo> video;
        std::unique_ptr<ViMcapRigReader> vi_mcap_reader;
        std::shared_ptr<const ViMcapMetadata> primary_vi_mcap;
        std::unique_ptr<Tracker> tracker;
        bool live_depth_enabled = false;
        std::filesystem::path depth_rgb_directory;
        std::map<uint32_t, CameraSample> depth_views;
        RigVideoFrame frame;
        rig::RigTrackingState tracked;
        std::map<uint64_t, std::array<CameraSample, 2>> keyframes;
        std::unordered_set<uint64_t> captured_depth_pairs, captured_keyframe_depth_pairs, captured_periodic_depth_pairs;
        size_t depth_exposures_periodic = 0, depth_exposures_slam_keyframe = 0, depth_exposures_coincident = 0;
        size_t depth_exposures_skipped_duplicate = 0, display_skipped_duplicate = 0;
        double next_time = 0, duration = 0, last_keyframe_time = -1, last_depth_time = -1, source_frame_rate = 0;
        size_t prepared_pairs = 0;
        size_t depth_anchor_replacements = 0, depth_anchor_removals = 0;
        std::array<size_t, 6> depth_anchor_erasure_reasons{};
        size_t depth_anchor_duplicates = 0;
        size_t delayed_anchor_imported = 0, delayed_anchor_rejected_mask = 0, delayed_anchor_rejected_duplicate = 0,
               delayed_anchor_rejected_erased = 0, delayed_anchor_rejected_wrong_view = 0;
        size_t delayed_anchor_imported_total = 0, delayed_anchor_rejected_geometry = 0;
        size_t depth_anchor_retired_associations = 0;
        Clock::time_point last_bulk{};
        Clock::time_point last_sparse_publish{};
        Clock::time_point last_depth_sync{};
        Clock::time_point last_gravity_estimate{};
        size_t last_gravity_loops = 0;
        std::unordered_set<uint64_t> pending_depth_pose_pairs;
        double last_bulk_duration_s = 0.0;
        uint64_t last_bulk_pair = 0;
        size_t last_depth_sync_loops = 0;
        uint64_t last_depth_sync_warp_epoch = 0;
        std::string calibration_source;
        AutoDynamicMasker auto_masker;
        OperatorMaskStatus operator_status = OperatorMaskStatus::Off;
        bool operator_mask_computed_internally = false;
        std::atomic<size_t> camera_images_written{0};
        std::atomic<size_t> jpeg_failures{0};
        Clock::time_point last_preview{};
        struct DepthPersistJob {
            rig::FramePose pose;
            uint8_t body_index = 0;
            bool periodic = false;
            uint64_t map_version = 0;
            std::vector<rig::DepthObservation> observations;
            std::array<core::Tensor, 2> rgb;
            std::array<core::Tensor, 2> mask;
        };
        std::mutex inventory_mutex;
        std::mutex persist_mutex;
        std::condition_variable_any persist_cv;
        std::deque<DepthPersistJob> persist_queue;
        std::jthread persist_worker;
        bool persist_stop = false;
        struct JpegJob {
            std::filesystem::path path;
            core::Tensor image;
            std::vector<uint8_t> exif_app1;
        };
        std::mutex jpeg_mutex;
        std::condition_variable jpeg_cv;
        std::deque<JpegJob> jpeg_queue;
        std::jthread jpeg_worker;
        bool jpeg_stop = false;
        bool jpeg_busy = false;
        struct TimingSummary {
            std::vector<double> sorted;
            double sum = 0;
            void add(double value) {
                sorted.insert(std::upper_bound(sorted.begin(), sorted.end(), value), value);
                sum += value;
            }
            void publish(size_t& count, double& median, double& mean, double& p95) const {
                count = sorted.size();
                median = count ? sorted[count / 2] : 0;
                mean = count ? sum / double(count) : 0;
                p95 = count ? sorted[size_t(0.95 * (count - 1))] : 0;
            }
        };
        TimingSummary jpeg_encode_ms, jpeg_copy_ms;
        std::unordered_set<uint64_t> slam_keyframe_pairs;
        std::shared_ptr<const RevisionedBuffer<CovisibilityRow>> covisibility =
            std::make_shared<const RevisionedBuffer<CovisibilityRow>>();
        std::map<double, uint64_t> covisibility_times;
        std::unordered_set<uint64_t> changed_display_pairs;
        rig::SparsePointBuffer sparse_points;
        struct ClipEntry {
            std::filesystem::path path;
            double start_offset = 0.0;
            double duration = 0.0;
            size_t start_frame = 0;
            size_t frame_count = 0;
            double fps = 30.0;
            std::array<std::filesystem::path, 2> track_paths;
            std::array<int, 2> stream_indices{0, 1};
            std::array<size_t, 2> track_indices{0, 1};
            std::array<int, 2> track_width{0, 0};
            std::array<int, 2> track_height{0, 0};
            uint8_t body_index = 0;
            std::shared_ptr<const RecordingMetadata> metadata;
            std::array<bool, 2> persistent_operator_confirmed{false, false};
        };
        std::vector<ClipEntry> clip_entries;
        size_t decode_clip_index = 0;
        size_t tracker_clip_index = 0;
        uint64_t pair_index_base = 0;
        uint64_t last_emitted_pair_index = 0;
        double active_clip_offset = 0.0;
        RigClipSelectionState clip_selection;
        RigVideoOptions base_reader_options;
        VideoCounterTotals completed_video_counters;
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_video_colors;
        std::vector<RigClipTimelineInfo> clipTimelineInfos() const {
            std::vector<RigClipTimelineInfo> infos;
            infos.reserve(clip_entries.size());
            for (const auto& entry : clip_entries) {
                infos.push_back(RigClipTimelineInfo{
                    .start_offset = entry.start_offset,
                    .start_frame = entry.start_frame,
                    .duration = entry.duration,
                    .fps = entry.fps,
                    .frame_count = entry.frame_count,
                    .skip_mask_probe = static_cast<bool>(entry.metadata->vi_mcap),
                });
            }
            return infos;
        }
        Clock::time_point source_epoch{};
        bool has_source_epoch = false;
        std::unordered_set<uint64_t> clip_start_pair_indices;
        static constexpr size_t jpeg_queue_limit = 16;
        static constexpr double preview_retention_seconds = 4.0;
        static constexpr double preview_publish_interval = 0.016;
        static constexpr size_t tracking_only_preview_ring = 8;
        RigVideoOptions clipReaderOptions(const ClipEntry& entry) const {
            RigVideoOptions reader = base_reader_options;
            if (entry.metadata->packed_fisheye) {
                reader.packed_layout = entry.metadata->packed_fisheye->layout;
                reader.reverse_packed_lenses = entry.metadata->packed_fisheye->reverse_lenses;
            }
            configureRecordingRigInputs(reader, *entry.metadata, entry.path, entry.track_indices);
            return reader;
        }
        // Adds the operator to the capture masks before calibration, depth or export reads them.
        void maskOperator(const double begin, const double total_duration,
                          const SelfCalibProgressCallback& startup_progress,
                          const double progress_begin, const double progress_end) {
            if (options.capture_masks && options.capture_masks->hasAutomaticMasks()) {
                operator_status = options.capture_masks->automatic_masks_partial
                                      ? OperatorMaskStatus::Partial
                                      : OperatorMaskStatus::Masked;
                operator_mask_computed_internally = false;
                return;
            }
            if (options.realtime) {
                operator_status = OperatorMaskStatus::Off;
                return;
            }
            const std::array<bool, 2> lenses{true, true};
            const double target_fps =
                (std::isfinite(options.target_fps) && options.target_fps > 0.0) ? options.target_fps : 30.0;
            const bool use_source_times =
                options.capture_source &&
                options.capture_source->kind() != CaptureSourceKind::ImageFolder &&
                !options.capture_source->frameTimes(0).empty();
            const std::vector<double>* src_times =
                use_source_times ? &options.capture_source->frameTimes(0) : nullptr;
            auto timeline_infos = clipTimelineInfos();
            for (size_t i = 0; i < clip_entries.size() && !stop.stop_requested(); ++i) {
                if (!clip_entries[i].metadata->vi_mcap && clip_entries[i].duration > 0.0)
                    timeline_infos[i].frame_times = readRigPresentationTimes(clipReaderOptions(clip_entries[i]), stop);
            }
            const auto planned_spans = planOperatorMaskSpans(
                timeline_infos, options.range, total_duration, begin,
                target_fps, options.maximum_frames, src_times);

            size_t total_active_clips = 0;
            for (size_t i = 0; i < clip_entries.size(); ++i) {
                if (!clip_entries[i].metadata->vi_mcap && clip_entries[i].duration > 0.0 &&
                    !planned_spans[i].eligible_frames.empty()) {
                    ++total_active_clips;
                }
            }

            std::array<std::vector<CaptureMaskSpec::AutomaticMask>, 2> collected;
            size_t masked_clips = 0;
            size_t partial_clips = 0;
            size_t failed_clips = 0;
            size_t missing_clips = 0;
            size_t attempted_clips = 0;
            bool any_cancelled = false;
            for (size_t i = 0; i < clip_entries.size() && !stop.stop_requested(); ++i) {
                const auto& entry = clip_entries[i];
                const auto& span = planned_spans[i];
                if (entry.metadata->vi_mcap || entry.duration <= 0.0 || span.eligible_frames.empty())
                    continue;
                const double src_fps = entry.fps > 0.0 ? entry.fps : target_fps;
                const size_t active_idx = attempted_clips;
                ++attempted_clips;
                auto found = findOperatorMasks(
                    clipReaderOptions(entry), {entry.start_frame, src_fps}, span, lenses, stop,
                    [&](const OperatorMaskProgress& update) {
                        if (!startup_progress)
                            return;
                        const double denom = double(std::max<size_t>(1, total_active_clips));
                        const double overall = std::clamp((double(active_idx) + update.fraction) / denom, 0.0, 1.0);
                        const double mapped_progress = std::clamp(
                            progress_begin + overall * std::max(0.0, progress_end - progress_begin),
                            0.0, 1.0);
                        const std::string prefix =
                            total_active_clips > 1
                                ? std::format("Clip {}/{} · ", active_idx + 1, total_active_clips)
                                : std::string{};
                        std::string state_text = "Masking operator";
                        std::string msg;
                        if (update.phase == OperatorMaskPhase::LoadingWeights) {
                            state_text = "Loading operator detector";
                            msg = prefix + "Loading detector weights…";
                        } else if (update.phase == OperatorMaskPhase::Locating) {
                            state_text = "Finding operator";
                            msg = update.total > 0
                                      ? std::format("{}Scanning frames · {} / {}", prefix, update.completed, update.total)
                                      : prefix + "Scanning frames…";
                        } else {
                            const int pct = int(std::lround(100.0 * overall));
                            msg = update.total > 0
                                      ? std::format("{}Masking operator · Lens {} · {} / {} ({}%)",
                                                    prefix, update.lens + 1, update.completed, update.total, pct)
                                      : std::format("{}Masking operator ({}%)", prefix, pct);
                        }
                        startup_progress(SelfCalibProgress{
                            .state = std::move(state_text),
                            .message = std::move(msg),
                            .progress = mapped_progress,
                            .preview_left = update.preview_left.is_valid()
                                                ? renderOperatorPreviewWithTint(update.preview_left, update.preview_mask_left)
                                                : core::Tensor{},
                            .preview_right = update.preview_right.is_valid()
                                                 ? renderOperatorPreviewWithTint(update.preview_right, update.preview_mask_right)
                                                 : core::Tensor{},
                        });
                    });
                if (found.status == OperatorMaskStatus::Masked || found.status == OperatorMaskStatus::Partial) {
                    ++masked_clips;
                    if (found.status == OperatorMaskStatus::Partial)
                        ++partial_clips;
                    clip_entries[i].persistent_operator_confirmed =
                        found.persistent_operator_confirmed_per_lens;
                    for (size_t lens = 0; lens < 2; ++lens)
                        std::ranges::move(found.lenses[lens], std::back_inserter(collected[lens]));
                } else if (found.status == OperatorMaskStatus::Cancelled) {
                    any_cancelled = true;
                } else if (found.status == OperatorMaskStatus::MissingWeights) {
                    ++missing_clips;
                    break;
                } else if (found.status == OperatorMaskStatus::Failed) {
                    ++failed_clips;
                }
            }
            if (stop.stop_requested() || any_cancelled) {
                operator_status = OperatorMaskStatus::Cancelled;
                return;
            }
            if (masked_clips > 0) {
                // options.capture_masks is already a frozen immutable snapshot; shallow-copy
                // its tensor handles and append automatic masks without redundant deep clones.
                auto masks = options.capture_masks
                                 ? std::make_shared<CaptureMaskSpec>(*options.capture_masks)
                                 : std::make_shared<CaptureMaskSpec>();
                if (!options.capture_masks)
                    masks->lens_circle_radius_fraction = 0.0; // Keep the measured image circle, as without a spec.
                masks->ensureLensCount(2);
                for (size_t lens = 0; lens < 2; ++lens) {
                    std::ranges::move(collected[lens], std::back_inserter(masks->automatic_masks[lens]));
                    std::ranges::stable_sort(masks->automatic_masks[lens], {}, &CaptureMaskSpec::AutomaticMask::frame);
                }
                masks->automatic_masks_in_calibrated_order = true;
                masks->automatic_masks_partial = (failed_clips > 0 || missing_clips > 0 || partial_clips > 0);
                masks->markFrozen();
                options.capture_masks = std::move(masks);
                operator_mask_computed_internally = true;
            }
            if (masked_clips > 0 && (failed_clips > 0 || missing_clips > 0 || partial_clips > 0))
                operator_status = OperatorMaskStatus::Partial;
            else if (failed_clips > 0)
                operator_status = OperatorMaskStatus::Failed;
            else if (masked_clips > 0)
                operator_status = OperatorMaskStatus::Masked;
            else if (missing_clips > 0)
                operator_status = OperatorMaskStatus::MissingWeights;
            else if (attempted_clips > 0)
                operator_status = OperatorMaskStatus::NotFound;
        }
        void openClipReader(size_t clip_idx, double time_offset) {
            if (video) {
                const auto prev_diag = video->diagnostics();
                for (unsigned lens = 0; lens < 2; ++lens)
                    completed_video_counters.absorb(prev_diag.cameras[lens]);
            }
            const auto& entry = clip_entries.at(clip_idx);
            if (entry.metadata && entry.metadata->vi_mcap) {
                video.reset();
                vi_mcap_reader = std::make_unique<ViMcapRigReader>(
                    entry.metadata->vi_mcap, base_reader_options.processing_width_per_camera, stop);
                active_clip_offset = time_offset;
                return;
            }
            vi_mcap_reader.reset();
            video = std::make_unique<RigVideo>(clipReaderOptions(entry), stop);
            const auto opened_diag = video->diagnostics();
            const size_t opened_lenses = options.packed_fisheye ? 1 : 2;
            for (size_t lens = 0; lens < opened_lenses; ++lens) {
                const auto& lens_path = entry.track_paths[lens].empty() ? entry.path : entry.track_paths[lens];
                recordResolvedVideoStream(
                    resolved_video_colors, lens_path,
                    opened_diag.cameras[lens].video_stream_index,
                    opened_diag.cameras[lens].resolved_color);
            }
            base_reader_options.decoding.resolved_colors = resolved_video_colors;
            active_clip_offset = time_offset;
            if (has_source_epoch) {
                const auto offset_dur = std::chrono::duration_cast<Clock::duration>(
                    std::chrono::duration<double>(active_clip_offset));
                const auto now_tp = Clock::now();
                if (source_epoch + offset_dur > now_tp)
                    source_epoch = now_tp - offset_dur;
                video->setSourceEpoch(source_epoch + offset_dur);
            }
        }
        bool nextReaderPair(RigVideoFrame& out, double min_local_t) {
            if (vi_mcap_reader)
                return vi_mcap_reader->next(out, min_local_t);
            if (video)
                return video->next(out, min_local_t);
            return false;
        }
        void seekReader(double local_t) {
            if (vi_mcap_reader)
                vi_mcap_reader->seek(local_t);
            else if (video)
                video->seek(local_t);
        }
        static void appendA1GravitySamples(GravityEstimator& gravity,
                                           const RecordingMetadata& meta,
                                           double time_offset) {
            if (meta.insta360 && meta.insta360->maker &&
                meta.insta360->maker->camera_type == "Antigravity A1" &&
                meta.insta360->maker->is_raw_gyro == true &&
                meta.insta360->maker->first_frame_timestamp_raw &&
                meta.insta360->imu.timestamp_units_verified_by_public_parser &&
                meta.insta360->imu.scale_units_verified_by_public_parser &&
                meta.insta360->imu.accelerometer_range_g) {
                const double origin = *meta.insta360->maker->first_frame_timestamp_raw * 1e-6;
                for (const auto& sample : meta.insta360->imu.samples) {
                    const auto& a = sample.accelerometer_g;
                    // Production lens0 mapping; primary lens may have a nonidentity extrinsic.
                    const Eigen::Vector3d down0(-a[0], -a[2], a[1]);
                    gravity.down_camera.emplace(
                        sample.timestamp_seconds - origin + time_offset,
                        glm::dvec3(down0.x(), down0.y(), down0.z()));
                }
                gravity.source = "A1 raw negative specific force; lens0=[X,Z,-Y]";
            } else if (meta.vi_mcap && meta.vi_mcap->cameras[0].has_extrinsics && !meta.vi_mcap->imu.empty()) {
                const auto& vi = *meta.vi_mcap;
                Eigen::Matrix3d R_c0_i;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        R_c0_i(r, c) = vi.cameras[0].R_cam_imu[size_t(3 * r + c)];
                const double origin_s = double(vi.start_time_ns) * 1e-9;
                const size_t stride = std::max<size_t>(1, vi.imu.size() / 20000);
                for (size_t i = 0; i < vi.imu.size(); i += stride) {
                    const auto& s = vi.imu[i];
                    const Eigen::Vector3d a_imu(s.accel_mps2[0], s.accel_mps2[1], s.accel_mps2[2]);
                    const Eigen::Vector3d down_c0 = -(R_c0_i * a_imu);
                    gravity.down_camera.emplace(
                        double(s.timestamp_ns) * 1e-9 - origin_s + time_offset,
                        glm::dvec3(down_c0.x(), down_c0.y(), down_c0.z()));
                }
                gravity.source = "Visual-inertial MCAP calibrated accelerometer";
            }
        }
        static void appendOsmoGravitySamples(GravityEstimator& gravity,
                                             const RecordingMetadata& meta,
                                             const rig::RigFrontendOptions& rig,
                                             const double time_offset) {
            if (!meta.dji_osmo_telemetry || !meta.dji_osmo_telemetry->usableImu())
                return;
            const auto& tel = *meta.dji_osmo_telemetry;
            const auto flat = osmo::calibrated_stream0_from_imu(tel);
            Eigen::Matrix3d R_s0_imu;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R_s0_imu(r, c) = flat[size_t(3 * r + c)];
            size_t stream0_cam = 0;
            if (rig.cameras[0].video_stream_index >= 0 &&
                rig.cameras[1].video_stream_index >= 0 &&
                rig.cameras[1].video_stream_index < rig.cameras[0].video_stream_index) {
                stream0_cam = 1;
            }
            const Eigen::Matrix3d R_c0_i =
                rig.cameras[0].R_sr * rig.cameras[stream0_cam].R_sr.transpose() * R_s0_imu;
            const size_t stride = std::max<size_t>(1, tel.imu.size() / 20000);
            for (size_t i = 0; i < tel.imu.size(); i += stride) {
                const auto& s = tel.imu[i];
                const Eigen::Vector3d a_imu(s.accel_mps2[0], s.accel_mps2[1], s.accel_mps2[2]);
                const Eigen::Vector3d down_c0 = -(R_c0_i * a_imu);
                if (down_c0.allFinite()) {
                    gravity.down_camera.emplace(
                        s.time_s + time_offset,
                        glm::dvec3(down_c0.x(), down_c0.y(), down_c0.z()));
                }
            }
            if (!gravity.down_camera.empty())
                gravity.source = "DJI Osmo 360 calibrated accelerometer";
        }
        Impl(const Options& o, const RecordingMetadata& metadata, std::stop_token token,
             const SelfCalibProgressCallback& startup_progress = {}) : options(o), stop(token) {
            if (options.capture_masks && !options.capture_masks->isFrozen())
                options.capture_masks = options.capture_masks->snapshot();
            if (options.capture_masks && options.capture_masks->hasAutomaticMasks()) {
                operator_status = options.capture_masks->automatic_masks_partial
                                      ? OperatorMaskStatus::Partial
                                      : OperatorMaskStatus::Masked;
            }
            const std::vector<std::filesystem::path> clip_paths =
                !options.videos.empty() ? options.videos : std::vector<std::filesystem::path>{options.video};
            const auto shared_timeline = resolveClipTimeline(metadata.report, clip_paths, 30.0);
            const double initial_seek_time =
                options.start_timestamp > 0.0 ? options.start_timestamp : std::max(0.0, options.range.in_time);
            const bool multi_clip = clip_paths.size() > 1;
            gravity.source = "No supported A1 raw accelerometer data";

            double total_duration = 0.0;
            size_t total_frames = 0;
            clip_entries.reserve(clip_paths.size());
            for (size_t i = 0; i < clip_paths.size(); ++i) {
                auto clip_meta = !multi_clip
                                     ? std::make_shared<const RecordingMetadata>(metadata)
                                     : std::make_shared<const RecordingMetadata>(
                                           readRecordingMetadata(clip_paths[i], options.camera_vendor, stop));
                const auto& tracks = clip_meta->report.at("video_tracks");
                if (tracks.size() != 2) {
                    throw std::runtime_error("Multi-video rig SLAM requires 2 video streams per recording ('" +
                                             clip_paths[i].filename().string() + "')");
                }
                ClipEntry entry;
                entry.path = clip_paths[i];
                entry.start_offset = total_duration;
                entry.start_frame = total_frames;
                entry.metadata = std::move(clip_meta);
                for (unsigned lens = 0; lens < 2; ++lens) {
                    entry.track_paths[lens] = recordingTrackPath(tracks[lens], entry.path);
                    entry.stream_indices[lens] = tracks[lens].at("stream_index").get<int>();
                    entry.track_width[lens] = tracks[lens].value("width", 0);
                    entry.track_height[lens] = tracks[lens].value("height", 0);
                }
                const auto& tl = shared_timeline[i];
                entry.frame_count = tl.frame_count;
                const std::string input_kind = entry.metadata->report.value("input_kind", std::string{});
                if (input_kind == "dual_image_sequence" || input_kind == "image_sequence") {
                    entry.fps = (std::isfinite(options.target_fps) && options.target_fps > 0.0)
                                    ? options.target_fps
                                    : 30.0;
                    entry.duration = double(entry.frame_count) / entry.fps;
                } else {
                    entry.duration = tl.duration;
                    entry.fps = tl.fps;
                }
                if (i == 0)
                    source_frame_rate = entry.fps;
                appendA1GravitySamples(gravity, *entry.metadata, entry.start_offset);
                total_duration += entry.duration;
                total_frames += entry.frame_count;
                clip_entries.push_back(std::move(entry));
            }
            decode_clip_index = 0;
            while (decode_clip_index + 1 < clip_entries.size() &&
                   clip_entries[decode_clip_index + 1].start_offset > clip_entries[decode_clip_index].start_offset &&
                   initial_seek_time >= clip_entries[decode_clip_index + 1].start_offset) {
                ++decode_clip_index;
            }
            options.video = clip_paths[decode_clip_index];

            io::video::VideoStreamSourceColors rig_stream_formats;
            for (const auto& entry : clip_entries) {
                if (!entry.metadata)
                    continue;
                for (const auto& [key, fmt] : entry.metadata->stream_hdr_formats)
                    rig_stream_formats.insert_or_assign(key, fmt);
            }
            base_reader_options.processing_width_per_camera = options.processing_width;
            base_reader_options.decoding.decoder = options.decoder == "software" ? VideoDecoder::Software : options.decoder == "nvdec" ? VideoDecoder::NVDEC
                                                                                                                                       : VideoDecoder::Auto;
            base_reader_options.decoding.allow_cpu_fallback = options.decoder != "nvdec";
            base_reader_options.decoding.causal_replay = options.realtime;
            base_reader_options.decoding.sequence_fps = options.target_fps;
            base_reader_options.decoding.color = options.color;
            resolved_video_colors = std::make_shared<const io::video::VideoStreamColorTable>(
                io::video::buildVideoStreamColorTable(rig_stream_formats, options.color));
            base_reader_options.decoding.resolved_colors = resolved_video_colors;
            base_reader_options.decoding.color_matrix = options.color_matrix == "bt709" ? VideoColorMatrix::BT709 : options.color_matrix == "bt601" ? VideoColorMatrix::BT601
                                                                                                                                                    : VideoColorMatrix::SoftwareDefault;

            const auto& primary_meta = clip_entries[decode_clip_index].metadata;
            {
                std::string device_label = "Dual-fisheye rig";
                if (primary_meta && !primary_meta->dji_osmo.empty() && !primary_meta->dji_osmo.front().product.empty()) {
                    device_label = primary_meta->dji_osmo.front().product;
                } else if (primary_meta && primary_meta->insta360 && primary_meta->insta360->maker &&
                           !primary_meta->insta360->maker->camera_type.empty()) {
                    device_label = primary_meta->insta360->maker->camera_type;
                } else if (primary_meta && primary_meta->vi_mcap) {
                    device_label = "Visual-Inertial MCAP rig";
                }

                std::string color_desc;
                for (const auto& [_, src_color] : rig_stream_formats) {
                    if (!src_color.log_profile.empty()) {
                        color_desc = src_color.log_profile;
                        if (options.color.mode != io::video::VideoColorMode::Original)
                            color_desc += " [LUT]";
                        break;
                    }
                    if (src_color.hdr_format != io::HdrFormat::SDR && src_color.hdr_format != io::HdrFormat::UNKNOWN) {
                        color_desc = std::string(io::hdrFormatLabel(src_color.hdr_format));
                        break;
                    }
                }

                bool has_imu = false;
                double imu_rate_hz = 0.0;
                size_t exposure_samples = 0;
                double readout_s = 0.0;
                for (const auto& entry : clip_entries) {
                    if (!entry.metadata)
                        continue;
                    if (entry.metadata->dji_osmo_telemetry) {
                        const auto& tel = *entry.metadata->dji_osmo_telemetry;
                        if (tel.usableImu()) {
                            has_imu = true;
                            if (tel.imu_rate_hz > imu_rate_hz)
                                imu_rate_hz = tel.imu_rate_hz;
                        }
                        if (tel.usableExposure())
                            exposure_samples += tel.exposure.size();
                        if (!(readout_s > 0.0) && std::isfinite(tel.sensor_readout_seconds) &&
                            tel.sensor_readout_seconds > 1e-4 && tel.sensor_readout_seconds <= 0.10) {
                            readout_s = tel.sensor_readout_seconds;
                        }
                    }
                    for (const auto& om : entry.metadata->dji_osmo) {
                        if (!(readout_s > 0.0) && om.has_sensor_readout_seconds &&
                            std::isfinite(om.sensor_readout_seconds) &&
                            om.sensor_readout_seconds > 1e-4 && om.sensor_readout_seconds <= 0.10) {
                            readout_s = om.sensor_readout_seconds;
                        }
                    }
                    if (entry.metadata->insta360 && !entry.metadata->insta360->imu.samples.empty())
                        has_imu = true;
                    if (entry.metadata->vi_mcap && !entry.metadata->vi_mcap->imu.empty())
                        has_imu = true;
                }

                std::string meta_parts;
                if (!color_desc.empty())
                    meta_parts += std::format(", color={}", color_desc);
                if (has_imu) {
                    meta_parts += imu_rate_hz > 1.0
                                      ? std::format(", IMU={:.0f}Hz", imu_rate_hz)
                                      : ", IMU=yes";
                }
                if (exposure_samples > 0)
                    meta_parts += std::format(", EXIF={} frames", exposure_samples);
                if (readout_s > 0.0)
                    meta_parts += std::format(", readout={:.2f}ms", readout_s * 1000.0);

                const auto& first_clip = clip_entries[decode_clip_index];
                LOG_INFO("Rig capture: {} ({} clip{}, 2 lenses {}x{} @ {:.2f} fps, {:.1f}s{})",
                         device_label,
                         clip_entries.size(),
                         clip_entries.size() == 1 ? "" : "s",
                         first_clip.track_width[0], first_clip.track_height[0],
                         source_frame_rate,
                         total_duration,
                         meta_parts);
            }
            const auto calibration_path = options.calibration.empty() ? recordingRigSidecar(options.video) : options.calibration;
            std::error_code cal_ec;
            const bool has_rig_file = !calibration_path.empty() &&
                                      lfs::core::native_fs::is_regular_file(calibration_path, cal_ec);
            const bool can_self_calibrate = primary_meta->report.value("self_calibration_supported", false);
            primary_vi_mcap = primary_meta->vi_mcap;
            const bool vi_mcap_fully_calibrated =
                primary_vi_mcap &&
                primary_vi_mcap->cameras[0].has_intrinsics && primary_vi_mcap->cameras[1].has_intrinsics &&
                primary_vi_mcap->cameras[0].has_extrinsics && primary_vi_mcap->cameras[1].has_extrinsics;
            const bool self_calibrate_mode = !vi_mcap_fully_calibrated && !has_rig_file &&
                                             options.calibration.empty() && can_self_calibrate;

            const bool run_internal_self_calib_operator_mask =
                self_calibrate_mode && !options.realtime && options.operator_mask &&
                !(options.capture_masks && options.capture_masks->hasAutomaticMasks());
            if (self_calibrate_mode && !options.realtime && options.operator_mask)
                maskOperator(initial_seek_time, total_duration, startup_progress, 0.03, 0.45);

            if (self_calibrate_mode) {
                std::unordered_map<uint64_t, uint8_t> key_to_body;
                for (size_t i = 0; i < clip_entries.size(); ++i) {
                    auto& entry = clip_entries[i];
                    const uint64_t key = rigClipBodyKey(*entry.metadata, entry.track_width, entry.track_height);
                    auto [it, inserted] = key_to_body.emplace(key, static_cast<uint8_t>(bodies.size()));
                    if (inserted) {
                        if (bodies.size() >= 127) {
                            throw std::runtime_error(
                                "Multi-body dual-fisheye rig SLAM supports at most 127 distinct camera bodies");
                        }
                        RigBodyState body;
                        body.body_key = key;
                        bodies.push_back(std::move(body));
                    }
                    entry.body_index = it->second;
                    bodies[entry.body_index].clip_indices.push_back(i);
                }
                if (bodies.size() > 1) {
                    LOG_INFO("Multi-body dual-fisheye SLAM: grouped {} clips into {} distinct physical camera bodies",
                             clip_entries.size(), bodies.size());
                }
                std::vector<size_t> calibrated_bodies;
                std::vector<size_t> pending_fallback_bodies;
                for (size_t b = 0; b < bodies.size(); ++b) {
                    auto& body = bodies[b];
                    std::vector<size_t> candidates = body.clip_indices;
                    if (bodies.size() == 1) {
                        auto it = std::find(candidates.begin(), candidates.end(), decode_clip_index);
                        if (it != candidates.end() && it != candidates.begin())
                            std::iter_swap(candidates.begin(), it);
                    } else {
                        std::stable_sort(candidates.begin(), candidates.end(), [&](const size_t a, const size_t c) {
                            return clip_entries[a].duration > clip_entries[c].duration;
                        });
                    }
                    SelfCalibProgressCallback body_progress;
                    if (startup_progress) {
                        const double calib_start = run_internal_self_calib_operator_mask ? 0.45 : 0.02;
                        const double span = (0.92 - calib_start) / double(bodies.size());
                        const double base = calib_start + double(b) * span;
                        body_progress = [&, b, base, span](SelfCalibProgress p) {
                            p.progress = std::clamp(base + p.progress * span, 0.0, 0.92);
                            if (bodies.size() > 1) {
                                p.message = std::format("Body {}/{}: {}", b + 1, bodies.size(), p.message);
                            }
                            startup_progress(p);
                        };
                    }
                    bool ok = false;
                    std::string last_error;
                    for (const size_t cidx : candidates) {
                        if (stop.stop_requested())
                            throw std::runtime_error("Self-calibration cancelled");
                        auto calibration_options = options;
                        calibration_options.video = clip_entries[cidx].path;
                        calibration_options.videos = {clip_entries[cidx].path};
                        // Track from the requested range, but use the full selected clip
                        // for calibration when tracking starts in a later clip or calibrating
                        // multiple physical bodies.
                        if (decode_clip_index > 0 || cidx != decode_clip_index || bodies.size() > 1) {
                            calibration_options.start_timestamp = 0.0;
                            calibration_options.range = {};
                        }
                        try {
                            auto self_cal = selfCalibrateDualFisheyeRig(
                                calibration_options, *clip_entries[cidx].metadata,
                                {clip_entries[cidx].start_frame, clip_entries[cidx].fps}, stop, body_progress);
                            body.cameras = std::move(self_cal.cameras);
                            body.self_calib_report = std::move(self_cal.report);
                            body.calibration_source =
                                "Self-calibrated dual-fisheye rig (" + body.self_calib_report.mode + ")";
                            ok = true;
                            break;
                        } catch (const std::exception& err) {
                            last_error = err.what();
                            if (stop.stop_requested())
                                throw;
                            if (candidates.size() > 1 || bodies.size() > 1) {
                                LOG_WARN("Self-calibration failed on clip {} for rig body {}: {}",
                                         cidx + 1, b, err.what());
                            }
                        }
                    }
                    if (ok) {
                        calibrated_bodies.push_back(b);
                    } else if (bodies.size() > 1) {
                        pending_fallback_bodies.push_back(b);
                    } else {
                        throw std::runtime_error(last_error.empty() ? "Dual-fisheye self-calibration failed" : last_error);
                    }
                }
                for (const size_t b : pending_fallback_bodies) {
                    auto& body = bodies[b];
                    const auto& target_clip = clip_entries[body.clip_indices.front()];
                    auto clip_camera_type = [](const ClipEntry& e) -> std::string {
                        if (e.metadata && e.metadata->insta360 && e.metadata->insta360->maker)
                            return e.metadata->insta360->maker->camera_type;
                        if (e.metadata && !e.metadata->dji_osmo.empty())
                            return e.metadata->dji_osmo.front().product;
                        return {};
                    };
                    const std::string target_type = clip_camera_type(target_clip);
                    bool matched_donor = false;
                    for (const size_t donor_idx : calibrated_bodies) {
                        const auto& donor = bodies[donor_idx];
                        const auto& donor_clip = clip_entries[donor.clip_indices.front()];
                        const std::string donor_type = clip_camera_type(donor_clip);
                        if (donor_clip.track_width == target_clip.track_width &&
                            donor_clip.track_height == target_clip.track_height &&
                            (target_type.empty() || donor_type.empty() || target_type == donor_type)) {
                            body.cameras = donor.cameras;
                            body.self_calib_report = donor.self_calib_report;
                            body.self_calib_report.written_rig_json.clear();
                            body.calibration_source =
                                "Shared bootstrap + per-body post-SLAM dual-fisheye calibration";
                            LOG_WARN("Falling back to body {} bootstrap calibration for body {} (post-SLAM map polish will refine body {} independently)",
                                     donor_idx, b, b);
                            matched_donor = true;
                            break;
                        }
                    }
                    if (!matched_donor) {
                        throw std::runtime_error(
                            std::format("Dual-fisheye self-calibration failed for camera body {}", b));
                    }
                }
                calibration_source =
                    bodies.size() > 1
                        ? std::format("Per-body self-calibrated dual-fisheye rigs ({} bodies)", bodies.size())
                        : bodies[0].calibration_source;
            } else {
                RigBodyState body;
                if (vi_mcap_fully_calibrated && !has_rig_file && options.calibration.empty()) {
                    body.cameras = loadRecordingRigConfiguration(*primary_meta, {}, options.processing_width);
                    body.calibration_source = "Embedded visual-inertial MCAP dual-fisheye calibration";
                } else {
                    if (startup_progress) {
                        startup_progress(SelfCalibProgress{
                            .state = "Opening rig",
                            .message = "Loading both lenses and rig calibration",
                            .progress = 0.25,
                        });
                    }
                    body.cameras = loadRecordingRigConfiguration(*primary_meta, calibration_path, options.processing_width);
                    body.calibration_source =
                        primary_meta->packed_fisheye
                            ? core::path_to_utf8(calibration_path.filename())
                            : "Embedded per-lens intrinsics; fixed rig file: " + calibration_path.filename().string();
                }
                std::unordered_set<uint64_t> distinct_keys;
                for (size_t i = 0; i < clip_entries.size(); ++i) {
                    clip_entries[i].body_index = 0;
                    body.clip_indices.push_back(i);
                    distinct_keys.insert(
                        rigClipBodyKey(*clip_entries[i].metadata, clip_entries[i].track_width, clip_entries[i].track_height));
                }
                if (distinct_keys.size() > 1) {
                    LOG_WARN("Fixed rig calibration applied to {} clips across {} distinct physical camera bodies; "
                             "omit explicit rig calibration to enable per-body self-calibration",
                             clip_entries.size(), distinct_keys.size());
                }
                calibration_source = body.calibration_source;
                bodies.push_back(std::move(body));
            }

            for (size_t i = 0; i < clip_entries.size(); ++i) {
                auto& entry = clip_entries[i];
                auto& body = bodies[entry.body_index];
                const auto& tracks = entry.metadata->report.at("video_tracks");
                entry.track_indices = recordingRigTrackIndices(
                    *entry.metadata, {body.cameras.cameras[0].video_stream_index,
                                      body.cameras.cameras[1].video_stream_index});
                for (unsigned lens = 0; lens < 2; ++lens) {
                    const auto* matched = &tracks.at(entry.track_indices[lens]);
                    entry.stream_indices[lens] = matched->at("stream_index").get<int>();
                    entry.track_paths[lens] = recordingTrackPath(*matched, entry.path);
                    if (body.source_width[lens] == 0 || body.source_height[lens] == 0) {
                        body.source_width[lens] = body.cameras.cameras[lens].calibration.width;
                        body.source_height[lens] = body.cameras.cameras[lens].calibration.height;
                        if (matched->contains("width") && matched->contains("height")) {
                            const int tw = matched->at("width").get<int>();
                            const int th = matched->at("height").get<int>();
                            if (tw > 0 && th > 0) {
                                body.source_width[lens] = tw;
                                body.source_height[lens] = th;
                            }
                        }
                    } else if (matched->contains("width") && matched->contains("height")) {
                        const int tw = matched->at("width").get<int>();
                        const int th = matched->at("height").get<int>();
                        if (tw > 0 && th > 0 &&
                            (tw != body.source_width[lens] || th != body.source_height[lens])) {
                            throw std::runtime_error(std::format(
                                "Multi-video dual-fisheye rig SLAM requires matching lens resolution across clips "
                                "('{}' lens {} is {}x{}, expected {}x{})",
                                entry.path.filename().string(), lens + 1, tw, th,
                                body.source_width[lens], body.source_height[lens]));
                        }
                    }
                }
            }

            std::vector<CaptureMaskSpec::LensSwapSpan> swapped_spans;
            for (const auto& entry : clip_entries) {
                if (entry.track_indices == std::array<size_t, 2>{1, 0}) {
                    swapped_spans.push_back({entry.start_frame, entry.start_frame + entry.frame_count});
                }
            }
            if (!swapped_spans.empty() && options.capture_masks) {
                auto remapped = std::make_shared<CaptureMaskSpec>(*options.capture_masks);
                remapped->swapped_dual_lens_spans = std::move(swapped_spans);
                remapped->markFrozen();
                options.capture_masks = std::move(remapped);
            }

            for (const auto& entry : clip_entries) {
                if (entry.metadata && entry.metadata->dji_osmo_telemetry &&
                    entry.body_index < bodies.size()) {
                    appendOsmoGravitySamples(gravity, *entry.metadata, bodies[entry.body_index].cameras,
                                             entry.start_offset);
                }
            }

            if (!self_calibrate_mode && !options.realtime && options.operator_mask)
                maskOperator(initial_seek_time, total_duration, startup_progress, 0.25, 0.90);

            // Configure Astra-3 P4 gravity-gated + per-clip/per-lens persistent-operator-gated nadir fallback.
            // Strictly requires:
            //   1. Supported handheld dual-fisheye 360 capture (Insta360 INSV or DJI Osmo 360) — NEVER LiDAR,
            //      VI-MCAP, mounted rigs, vehicles, drones, or unsupported capture types.
            //   2. Per-clip AND per-lens persistent operator detection (>= 2 detected non-empty masks and >= 25%
            //      of evaluated frames on THAT lens within THAT clip).
            //   3. Coherent calibrated gravity (>= 10 samples, coherence >= 0.85).
            auto has_lidar_marker = [](const std::string& s) {
                std::string lo = s;
                for (char& ch : lo) {
                    if (ch >= 'A' && ch <= 'Z')
                        ch = static_cast<char>(ch - 'A' + 'a');
                }
                return lo.find("lidar") != std::string::npos ||
                       lo.find("tersus") != std::string::npos ||
                       lo.find("mvp_s1") != std::string::npos ||
                       lo.find("mvp-s1") != std::string::npos ||
                       lo.find("share_c1") != std::string::npos ||
                       lo.find("share c1") != std::string::npos;
            };
            const bool session_has_lidar =
                primary_vi_mcap != nullptr ||
                std::ranges::any_of(clip_entries, [&](const ClipEntry& entry) {
                    return entry.metadata &&
                           (entry.metadata->vi_mcap || entry.metadata->report.value("has_lidar", false));
                }) ||
                std::ranges::any_of(bodies, [&](const RigBodyState& b) {
                    return has_lidar_marker(b.cameras.cameras[0].provenance) ||
                           has_lidar_marker(b.cameras.cameras[1].provenance);
                });
            const bool operator_masks_available =
                !session_has_lidar &&
                options.capture_masks &&
                options.capture_masks->hasAutomaticMasks() &&
                (operator_status == OperatorMaskStatus::Masked ||
                 operator_status == OperatorMaskStatus::Partial);
            if (operator_masks_available && !bodies.empty() && gravity.down_camera.size() >= 10) {
                glm::dvec3 down_sum(0.0);
                size_t valid_g = 0;
                for (const auto& [_, g] : gravity.down_camera) {
                    const double n = glm::length(g);
                    if (std::isfinite(n) && n > 1e-4) {
                        down_sum += g / n;
                        ++valid_g;
                    }
                }
                const double coherence = valid_g >= 10 ? (glm::length(down_sum) / double(valid_g)) : 0.0;
                if (valid_g >= 10 && coherence >= 0.85) {
                    const Eigen::Vector3d down_c0 =
                        Eigen::Vector3d(down_sum.x, down_sum.y, down_sum.z).normalized();
                    auto updated = std::make_shared<CaptureMaskSpec>(*options.capture_masks);
                    updated->ensureLensCount(2);
                    bool any_nadir_configured = false;

                    // When automatic masks were pre-supplied externally, compute per-clip/per-lens
                    // persistence directly from the masks instead of trusting a single global flag.
                    auto clip_lens_has_persistent_masks = [&](const ClipEntry& entry, const size_t target_lens) -> bool {
                        if (operator_mask_computed_internally) {
                            const size_t cal_lens = updated->automatic_masks_in_calibrated_order
                                                        ? target_lens
                                                        : updated->automaticLensFor(target_lens, entry.start_frame);
                            return cal_lens < 2 && entry.persistent_operator_confirmed[cal_lens];
                        }
                        if (target_lens >= updated->automatic_masks.size())
                            return false;
                        const uint64_t clip_first = entry.start_frame;
                        const uint64_t clip_stop =
                            entry.frame_count > 0 ? (entry.start_frame + entry.frame_count)
                                                  : std::numeric_limits<uint64_t>::max();
                        size_t evaluated = 0;
                        size_t detected_nonempty = 0;
                        for (const auto& m : updated->automatic_masks[target_lens]) {
                            if (m.frame < clip_first || m.frame >= clip_stop)
                                continue;
                            ++evaluated;
                            if (m.state == CaptureMaskSpec::AutomaticMaskState::Detected &&
                                std::ranges::any_of(m.masked, [](uint64_t w) { return w != 0; })) {
                                ++detected_nonempty;
                            }
                        }
                        return detected_nonempty >= 2 && detected_nonempty * 4 >= evaluated;
                    };

                    for (size_t b = 0; b < bodies.size(); ++b) {
                        const auto& body = bodies[b];
                        const Eigen::Matrix3d R0_T = body.cameras.cameras[0].R_sr.transpose();
                        for (unsigned lens = 0; lens < 2; ++lens) {
                            if (!body.cameras.uses_camera(lens))
                                continue;
                            const auto& cam_s = body.cameras.cameras[lens];
                            const auto& cal = cam_s.calibration;
                            if (!cal.valid() || cal.width <= 0 || cal.height <= 0)
                                continue;
                            std::vector<CaptureMaskSpec::AutomaticNadirFallback::ClipSpan> confirmed_spans;
                            size_t target_lens = size_t(lens);
                            for (const size_t ci : body.clip_indices) {
                                if (ci >= clip_entries.size())
                                    continue;
                                const auto& entry = clip_entries[ci];
                                const bool supported_handheld_360 =
                                    entry.metadata &&
                                    !entry.metadata->vi_mcap &&
                                    !entry.metadata->report.value("has_lidar", false) &&
                                    entry.metadata->flight_tracks.empty() &&
                                    (entry.metadata->insta360 != nullptr || !entry.metadata->dji_osmo.empty());
                                if (!supported_handheld_360)
                                    continue;
                                target_lens = updated->automatic_masks_in_calibrated_order
                                                  ? size_t(lens)
                                                  : updated->sourceLensFor(lens, entry.start_frame);
                                if (!clip_lens_has_persistent_masks(entry, target_lens))
                                    continue;
                                const uint64_t clip_stop =
                                    entry.frame_count > 0 ? (entry.start_frame + entry.frame_count)
                                                          : std::numeric_limits<uint64_t>::max();
                                confirmed_spans.push_back({entry.start_frame, clip_stop});
                            }
                            if (confirmed_spans.empty())
                                continue;
                            if (target_lens < updated->automatic_nadir_fallback.size() &&
                                updated->automatic_nadir_fallback[target_lens].enabled) {
                                continue;
                            }
                            const Eigen::Vector3d down_s = (cam_s.R_sr * R0_T * down_c0).normalized();
                            const double cx_norm = cal.camera_matrix(0, 2) / double(cal.width);
                            const double cy_norm = cal.camera_matrix(1, 2) / double(cal.height);
                            const double rad_norm = updated->effectiveCircleRadiusFraction(lens, 0.455);
                            updated->configureAutomaticNadirFallbackWithUnproject(
                                target_lens,
                                /*valid_gravity=*/true,
                                /*persistent_operator_confirmed=*/true,
                                {down_s.x(), down_s.y(), down_s.z()},
                                [&cal, branch = cam_s.inverse_branch](const double u_norm, const double v_norm,
                                                                      std::array<double, 3>& ray_out) -> bool {
                                    const Eigen::Vector2d px(u_norm * double(cal.width),
                                                             v_norm * double(cal.height));
                                    const auto ray = rig::unproject(cal, px, {}, branch);
                                    if (!ray || !ray->allFinite())
                                        return false;
                                    ray_out = {ray->x(), ray->y(), ray->z()};
                                    return true;
                                },
                                cx_norm, cy_norm, rad_norm > 0.0 ? rad_norm : 0.455,
                                /*inner_exclude_deg=*/10.0, /*temporal_union_deg=*/20.0,
                                confirmed_spans);
                            any_nadir_configured = true;
                        }
                    }
                    if (any_nadir_configured) {
                        updated->markFrozen();
                        options.capture_masks = std::move(updated);
                    }
                }
            }

            live_depth_enabled = liveDepthInventoryEnabled(options);
            std::vector<rig::RigFrontendOptions> all_body_cams;
            all_body_cams.reserve(bodies.size());
            for (size_t b = 0; b < bodies.size(); ++b) {
                auto& body = bodies[b];
                body.cameras.canonical_features = true;
                // Populate explicit calibration provenance & permitted DOFs once before tracking
                // (replaces mode-string branching and preserves original calibrated priors across
                // repeated post-SLAM polish passes — Astra-3 P2).
                RigCalibrationPolicy pol;
                pol.reference_prior = body.cameras;
                auto has_lidar_tag = [](const std::string& s) {
                    std::string lo = s;
                    for (char& ch : lo) {
                        if (ch >= 'A' && ch <= 'Z')
                            ch = static_cast<char>(ch - 'A' + 'a');
                    }
                    return lo.find("lidar") != std::string::npos ||
                           lo.find("tersus") != std::string::npos ||
                           lo.find("mvp_s1") != std::string::npos ||
                           lo.find("mvp-s1") != std::string::npos ||
                           lo.find("share_c1") != std::string::npos ||
                           lo.find("share c1") != std::string::npos;
                };
                const bool has_lidar_sensor =
                    has_lidar_tag(body.cameras.cameras[0].provenance) ||
                    has_lidar_tag(body.cameras.cameras[1].provenance) ||
                    std::ranges::any_of(body.clip_indices, [&](size_t ci) {
                        return ci < clip_entries.size() && clip_entries[ci].metadata &&
                               clip_entries[ci].metadata->report.value("has_lidar", false);
                    });
                const bool both_theta4 =
                    body.cameras.single_lens < 0 &&
                    body.cameras.cameras[0].calibration.model == rig::LensModel::ThetaPolynomial4 &&
                    body.cameras.cameras[1].calibration.model == rig::LensModel::ThetaPolynomial4;
                const bool both_theta5 =
                    body.cameras.single_lens < 0 &&
                    body.cameras.cameras[0].calibration.model == rig::LensModel::ThetaPolynomial5Tangential &&
                    body.cameras.cameras[1].calibration.model == rig::LensModel::ThetaPolynomial5Tangential;
                const bool is_osmo_body =
                    both_theta5 &&
                    std::ranges::any_of(body.clip_indices, [&](size_t ci) {
                        return ci < clip_entries.size() && clip_entries[ci].metadata &&
                               !clip_entries[ci].metadata->dji_osmo.empty();
                    });
                if (has_lidar_sensor) {
                    pol.provenance = RigCalibrationProvenance::LidarCalibrated;
                    pol.allow_intrinsics = false;
                    pol.allow_extrinsic_rotation = false;
                    pol.allow_extrinsic_translation = false;
                    pol.use_factory_priors = true;
                } else if (primary_vi_mcap != nullptr && both_theta4) {
                    pol.provenance = RigCalibrationProvenance::FactoryVisualInertial;
                    pol.allow_intrinsics = true;
                    pol.allow_extrinsic_rotation = true;
                    pol.allow_extrinsic_translation = false;
                    pol.use_factory_priors = !body.self_calib_report.performed;
                } else if (is_osmo_body && body.self_calib_report.performed) {
                    pol.provenance = RigCalibrationProvenance::OsmoDualFisheye;
                    pol.allow_intrinsics = true;
                    pol.allow_extrinsic_rotation = true;
                    pol.allow_extrinsic_translation = true;
                    pol.use_factory_priors = false;
                } else if (body.self_calib_report.performed) {
                    pol.provenance = RigCalibrationProvenance::SelfCalibratedVisual;
                    pol.allow_intrinsics = both_theta4 || both_theta5;
                    pol.allow_extrinsic_rotation = true;
                    pol.allow_extrinsic_translation = true;
                    pol.use_factory_priors = false;
                } else {
                    pol.provenance = RigCalibrationProvenance::FixedExternalRig;
                    pol.allow_intrinsics = false;
                    pol.allow_extrinsic_rotation = false;
                    pol.allow_extrinsic_translation = false;
                    pol.use_factory_priors = true;
                }
                body.calibration_policy = std::move(pol);
                for (unsigned lens = 0; lens < 2; ++lens) {
                    if (body.cameras.uses_camera(lens)) {
                        body.native_colmap[lens] = rigLensToNativeColmapCamera(
                            body.cameras.cameras[lens], body.source_width[lens], body.source_height[lens]);
                        LOG_INFO("Rig body {} lens {} native COLMAP model: id={} {}x{} fit_rms={:.3f}px max={:.3f}px limit={:.1f}deg",
                                 b, lens, body.native_colmap[lens].model_id, body.native_colmap[lens].width,
                                 body.native_colmap[lens].height, body.native_colmap[lens].rms_error_px,
                                 body.native_colmap[lens].max_error_px, body.native_colmap[lens].radial_limit_deg);
                    }
                }
                all_body_cams.push_back(body.cameras);
            }
            duration = total_duration;
            if (!std::isfinite(duration) || duration <= 0.0 || options.start_timestamp >= duration)
                throw std::invalid_argument("Rig start time must precede the end of both video streams");

            clip_selection.reset(
                clipTimelineInfos(), options.range, total_duration, initial_seek_time,
                options.target_fps, options.realtime, options.maximum_frames);
            decode_clip_index = clip_selection.clip_index;
            tracker_clip_index = decode_clip_index;
            active_body_index = clip_entries[decode_clip_index].body_index;
            openClipReader(decode_clip_index, clip_selection.active_clip_offset);
            if (clip_selection.local_next_time > 0.0 && !options.realtime)
                seekReader(clip_selection.local_next_time);
            next_time = initial_seek_time;
            if (startup_progress) {
                startup_progress(SelfCalibProgress{
                    .state = "Opening rig",
                    .message = "Preparing GPU feature extractor and visual tracker",
                    .progress = 0.94,
                });
            }
            for (auto& body : bodies)
                body.frontend = std::make_unique<rig::RigFrontend>(body.cameras);
            tracker = std::make_unique<Tracker>(
                all_body_cams, active_body_index, options, stop, *clip_entries[decode_clip_index].metadata);
            if (decode_clip_index > 0) {
                tracker->beginNewClip(static_cast<uint32_t>(decode_clip_index), nullptr,
                                      clip_entries[decode_clip_index].start_offset,
                                      clip_entries[decode_clip_index].metadata.get(),
                                      active_body_index);
            }
            if (live_depth_enabled) {
                for (auto& body : bodies)
                    body.depth_projector = std::make_unique<RigDepthProjector>(body.cameras, options.rig_face_size);
                depth_rgb_directory = options.work_directory.empty()
                                          ? lfs::core::native_fs::temp_directory_path() /
                                                std::format("lfs_slam_depth_rgb_{:x}", reinterpret_cast<uintptr_t>(this))
                                          : options.work_directory / "depth_rgb";
                lfs::core::native_fs::create_directories(depth_rgb_directory);
                persist_worker = std::jthread([this] { persistLoop(); });
            }
            if (!options.camera_image_directory.empty()) {
                lfs::core::native_fs::create_directories(options.camera_image_directory);
                jpeg_worker = std::jthread([this] { jpegLoop(); });
            }
        }
        uint8_t bodyIndexForPair(const uint64_t pair_index) const {
            if (bodies.size() <= 1)
                return 0;
            if (const auto it = pair_body_index.find(pair_index); it != pair_body_index.end())
                return it->second;
            return active_body_index;
        }
        RigBodyState& activeBody() { return bodies[active_body_index]; }
        const RigBodyState& activeBody() const { return bodies[active_body_index]; }
        const RigBodyState& bodyForPair(const uint64_t pair_index) const {
            return bodies[bodyIndexForPair(pair_index)];
        }
        unsigned primaryLens() const { return activeBody().primaryLens(); }
        void refreshNativeCalibration() {
            for (size_t b = 0; b < bodies.size(); ++b) {
                auto& body = bodies[b];
                for (unsigned lens = 0; lens < 2; ++lens) {
                    if (!body.cameras.uses_camera(lens))
                        continue;
                    body.native_colmap[lens] = rigLensToNativeColmapCamera(
                        body.cameras.cameras[lens], body.source_width[lens], body.source_height[lens]);
                    LOG_INFO("Refined rig body {} lens {} native COLMAP model: id={} {}x{} fit_rms={:.3f}px max={:.3f}px limit={:.1f}deg",
                             b, lens, body.native_colmap[lens].model_id, body.native_colmap[lens].width,
                             body.native_colmap[lens].height, body.native_colmap[lens].rms_error_px,
                             body.native_colmap[lens].max_error_px, body.native_colmap[lens].radial_limit_deg);
                    if (body.native_valid_masks_built[lens]) {
                        body.native_valid_masks[lens] = buildNativeLensValidMask(
                            body.cameras.cameras[lens], body.source_width[lens], body.source_height[lens],
                            body.native_mask_sample_rgb[lens], options.capture_masks.get(), lens);
                    }
                }
            }
            for (auto& [pair_index, pair] : keyframes) {
                const auto& body = bodyForPair(pair_index);
                for (unsigned lens = 0; lens < 2; ++lens) {
                    if (!body.cameras.uses_camera(lens))
                        continue;
                    const auto updated = cameraSample({}, body.cameras.cameras[lens], lens, pair[lens].id);
                    pair[lens].fx = updated.fx;
                    pair[lens].fy = updated.fy;
                    pair[lens].cx = updated.cx;
                    pair[lens].cy = updated.cy;
                    if (body.native_colmap[lens].model_id > 0 && !body.native_colmap[lens].params.empty()) {
                        pair[lens].colmap_model_id = body.native_colmap[lens].model_id;
                        pair[lens].colmap_params = body.native_colmap[lens].params;
                        pair[lens].colmap_width = body.native_colmap[lens].width;
                        pair[lens].colmap_height = body.native_colmap[lens].height;
                    }
                    if (pair[lens].source_mask_path.empty() && body.native_valid_masks_built[lens])
                        pair[lens].native_valid_mask = body.native_valid_masks[lens];
                }
                changed_display_pairs.insert(pair_index);
            }
        }
        void saveImage(CameraSample& camera, const core::Tensor& image, const std::string& name, double& jpeg_ms) {
            assert(image.ndim() == 3 && image.shape()[2] == 3);
            assert(image.dtype() == core::DataType::UInt8);
            const auto began = Clock::now();
            // Retained camera pixels use unpinned CPU storage.
            auto owned_rgb = core::Tensor::empty_unpinned(image.shape(), image.dtype());
            owned_rgb.copy_from(image);
            const double copy_ms = elapsed(began) * 1000;
            const double sx = double(image.shape()[1]) / camera.image_width, sy = double(image.shape()[0]) / camera.image_height;
            camera.fx *= sx;
            camera.fy *= sy;
            camera.cx = (camera.cx + 0.5) * sx - 0.5;
            camera.cy = (camera.cy + 0.5) * sy - 0.5;
            camera.image_width = image.shape()[1];
            camera.image_height = image.shape()[0];
            if (!options.camera_image_directory.empty()) {
                camera.image_path = options.camera_image_directory / name;
                jpeg_copy_ms.add(copy_ms);
                std::vector<uint8_t> exif_app1;
                if (camera.source_video_index < clip_entries.size()) {
                    const auto& clip_meta = clip_entries[camera.source_video_index].metadata;
                    if (clip_meta && clip_meta->dji_osmo_telemetry &&
                        clip_meta->dji_osmo_telemetry->usableExposure()) {
                        const double ts = camera.source_local_timestamp >= 0.0
                                              ? camera.source_local_timestamp
                                              : camera.timestamp;
                        if (const auto exp = osmo::lookup_exposure(
                                clip_meta->dji_osmo_telemetry->exposure, ts, camera.source_pts)) {
                            exif_app1 = osmo::build_exif_app1_segment(*exp, int(camera.lens_index));
                        }
                    }
                }
                // Hand ownership to the JPEG writer and evict raw full-res RGB from keyframe RAM immediately.
                camera.image_rgb = {};
                enqueueJpeg(camera.image_path, std::move(owned_rgb), std::move(exif_app1));
                jpeg_ms += elapsed(began) * 1000;
            } else {
                camera.image_rgb = std::move(owned_rgb);
            }
        }
        void enqueueJpeg(std::filesystem::path path, core::Tensor image,
                         std::vector<uint8_t> exif_app1 = {}) {
            {
                std::unique_lock lock(jpeg_mutex);
                jpeg_cv.wait(lock, [&] { return jpeg_queue.size() < jpeg_queue_limit; });
                jpeg_queue.push_back({std::move(path), std::move(image), std::move(exif_app1)});
            }
            jpeg_cv.notify_all();
        }
        void jpegLoop() {
            for (;;) {
                JpegJob job;
                {
                    std::unique_lock lock(jpeg_mutex);
                    jpeg_cv.wait(lock, [&] { return jpeg_stop || !jpeg_queue.empty(); });
                    if (jpeg_queue.empty())
                        break;
                    job = std::move(jpeg_queue.front());
                    jpeg_queue.pop_front();
                    jpeg_busy = true;
                }
                jpeg_cv.notify_all();
                const auto began = Clock::now();
                try {
                    core::save_image_u8(job.path, job.image);
                    if (!job.exif_app1.empty())
                        (void)osmo::inject_jpeg_exif_app1(job.path, job.exif_app1);
                    ++camera_images_written;
                } catch (const std::exception& error) {
                    if (jpeg_failures.fetch_add(1) == 0)
                        LOG_ERROR("Cannot save camera image {}: {}", job.path.string(), error.what());
                }
                const double ms = elapsed(began) * 1000;
                {
                    std::lock_guard lock(jpeg_mutex);
                    jpeg_encode_ms.add(ms);
                    jpeg_busy = false;
                }
                jpeg_cv.notify_all();
            }
        }
        void drainJpeg() {
            if (!jpeg_worker.joinable())
                return;
            {
                std::unique_lock lock(jpeg_mutex);
                jpeg_cv.wait(lock, [&] { return jpeg_queue.empty() && !jpeg_busy; });
                jpeg_stop = true;
            }
            jpeg_cv.notify_all();
            jpeg_worker = {};
        }
        void updateJpegStats(Snapshot& state) {
            std::lock_guard lock(jpeg_mutex);
            state.camera_images_written = camera_images_written.load();
            state.jpeg_failures = jpeg_failures.load();
            jpeg_encode_ms.publish(state.jpeg_encodes, state.jpeg_ms_median, state.jpeg_ms_mean, state.jpeg_ms_p95);
            jpeg_copy_ms.publish(state.jpeg_copies, state.jpeg_copy_ms_median, state.jpeg_copy_ms_mean, state.jpeg_copy_ms_p95);
        }
        size_t retainedPreviewCount() const {
            size_t count = 0;
            size_t visited = 0;
            for (auto it = keyframes.rbegin(); it != keyframes.rend(); ++it) {
                if (options.no_dense && visited++ == tracking_only_preview_ring)
                    break;
                for (const auto& camera : it->second)
                    if (camera.image_rgb.is_valid())
                        ++count;
            }
            return count;
        }
        void evictOldKeyframePreviews() {
            if (keyframes.size() > tracking_only_preview_ring) {
                auto evicted = keyframes.rbegin();
                std::advance(evicted, tracking_only_preview_ring);
                bool any_evicted = false;
                for (auto& camera : evicted->second) {
                    if (camera.image_rgb.is_valid()) {
                        camera.image_rgb = {};
                        any_evicted = true;
                    }
                }
                if (any_evicted)
                    changed_display_pairs.insert(evicted->first);
            }
            if (options.no_dense || last_keyframe_time < preview_retention_seconds)
                return;
            const auto cutoff = last_keyframe_time - preview_retention_seconds;
            for (auto& [pair_index, pair] : keyframes) {
                const auto& body = bodyForPair(pair_index);
                for (unsigned lens = 0; lens < 2; ++lens) {
                    auto& camera = pair[lens];
                    if (!body.cameras.uses_camera(lens) || camera.timestamp >= cutoff || !camera.image_rgb.is_valid())
                        continue;
                    camera.image_rgb = {};
                    changed_display_pairs.insert(pair_index);
                }
            }
        }
        void stopPersist() {
            {
                std::lock_guard lock(persist_mutex);
                persist_stop = true;
            }
            persist_cv.notify_all();
            persist_worker = {};
            drainJpeg();
        }
        void persistLoop() {
            for (;;) {
                DepthPersistJob job;
                {
                    std::unique_lock lock(persist_mutex);
                    persist_cv.wait(lock, stop, [&] { return persist_stop || !persist_queue.empty(); });
                    if (stop.stop_requested() || persist_queue.empty())
                        break;
                    job = std::move(persist_queue.front());
                    persist_queue.pop_front();
                }
                persist_cv.notify_all();
                try {
                    captureDepthExposureBody(job, nullptr);
                } catch (const std::exception& e) {
                    LOG_ERROR("Rig depth exposure persistence failed: {}", e.what());
                } catch (...) {
                    LOG_ERROR("Rig depth exposure persistence failed with unknown error");
                }
            }
        }
        void captureDepthExposureBody(const DepthPersistJob& job, Snapshot* jpeg_state) {
            if (job.body_index >= bodies.size())
                return;
            const auto& body = bodies[job.body_index];
            if (!body.depth_projector)
                return;
            const auto& pose = job.pose;
            const auto& observations = job.observations;
            const bool periodic_sample = job.periodic;
            const auto image_up = tracker->rigImageUp(pose.timestamp);
            const Eigen::Vector3d world_up = image_up ? Eigen::Vector3d(pose.rotation.transpose() * *image_up) : Eigen::Vector3d::Zero();
            std::array<core::Tensor, 2> cpu_rgb;
            std::vector<std::pair<unsigned, unsigned>> tasks;
            tasks.reserve(12);
            for (unsigned lens = 0; lens < 2; ++lens) {
                if (!body.cameras.uses_camera(lens) || !job.rgb[lens].is_valid())
                    continue;
                cpu_rgb[lens] = job.rgb[lens].as_device(core::Device::CPU).contiguous();
                for (unsigned face = 0; face < 6; ++face) {
                    if (body.depth_projector->usable(lens, face))
                        tasks.emplace_back(lens, face);
                }
            }
            if (tasks.empty())
                return;
            std::vector<CameraSample> views(tasks.size());
            std::vector<double> task_jpeg_ms(tasks.size(), 0.0);
            tbb::task_arena arena(std::min<int>(6, int(tasks.size())));
            arena.execute([&] {
                tbb::parallel_for(tbb::blocked_range<size_t>(0, tasks.size(), 1), [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t idx = range.begin(); idx < range.end(); ++idx) {
                        const auto [lens, face] = tasks[idx];
                        const auto& rectification_rgb = cpu_rgb[lens];
                        auto view = body.depth_projector->observe(pose, lens, face, observations);
                        view.periodic_depth_sample = periodic_sample;
                        body.depth_projector->rectify(view, rectification_rgb, job.mask[lens]);
                        view.depth_image_up_available = bool(image_up);
                        view.depth_image_up_reason = image_up ? "causal_imu" : "causal_imu_unavailable";
                        if (image_up)
                            view.depth_image_up = glm::transpose(view.rotation) * glm::dvec3(world_up.x(), world_up.y(), world_up.z());
                        if (image_up)
                            view.depth_image_quarter_turns = depthUprightQuarterTurn(
                                glm::transpose(view.rotation) * glm::dvec3(world_up.x(), world_up.y(), world_up.z()));
                        view.map_version = job.map_version;
                        // Keep rectified cubemap faces strictly internal to depth inference;
                        // COLMAP 3DGS export uses the native full-resolution lens frames directly.
                        view.depth_image_path = depth_rgb_directory /
                                                std::format("rig_depth_{:012}_lens{}_face{}.jpg", pose.pair_index, lens + 1, face);
                        const auto began = Clock::now();
                        core::save_image_u8(view.depth_image_path, view.image_rgb, 85);
                        task_jpeg_ms[idx] = elapsed(began) * 1000;
                        // Retain the shared immutable depth_valid_mask (~256 KB per face
                        // across the entire recording) for depth inference, anchor projection,
                        // and learned depth refinement; release per-frame RGB pixels once persisted.
                        view.image_rgb = {};
                        view.physical_rgb = {};
                        views[idx] = std::move(view);
                    }
                });
            });
            if (jpeg_state) {
                for (const double ms : task_jpeg_ms)
                    jpeg_state->jpeg_ms += ms;
            }
            std::lock_guard lock(inventory_mutex);
            for (auto& view : views)
                depth_views.emplace(view.id, std::move(view));
        }
        void captureDepthExposure(const rig::FramePose& pose, const rig::MapSnapshot& map, Snapshot& state,
                                  bool periodic_sample) {
            const auto& body = activeBody();
            if (!body.depth_projector)
                return;
            DepthPersistJob job;
            job.pose = pose;
            job.body_index = active_body_index;
            job.periodic = periodic_sample;
            job.map_version = state.map_version;
            job.observations = map.depth_observations;
            for (unsigned lens = 0; lens < 2; ++lens)
                if (body.cameras.uses_camera(lens)) {
                    job.rgb[lens] = frame.cameras[lens].rgb;
                    if (frame.cameras[lens].mask.is_valid())
                        job.mask[lens] = frame.cameras[lens].mask;
                }
            if (persist_worker.joinable()) {
                {
                    std::unique_lock lock(persist_mutex);
                    persist_cv.wait(lock, stop, [&] { return persist_stop || persist_queue.size() < 6; });
                    if (persist_stop || stop.stop_requested())
                        return;
                    persist_queue.push_back(std::move(job));
                }
                persist_cv.notify_one();
                return;
            }
            captureDepthExposureBody(job, &state);
        }
        bool publishMap(Snapshot& state, bool force = false, FrameTiming* timing = nullptr) {
            const auto publish_started = Clock::now();
            const auto capture_plan = rigPlanDepthCapture(
                {tracked.initialized, tracked.lost, tracked.last_frame_was_keyframe, frame.timestamp,
                 frame.pair_index, last_keyframe_time, last_depth_time, captured_depth_pairs.contains(frame.pair_index),
                 keyframes.contains(frame.pair_index), live_depth_enabled, tracked.pose_valid},
                options.rig_display_interval_s);
            const double adaptive_bulk_interval = std::min(3.0, 2.0 * last_bulk_duration_s);
            const double effective_bulk_interval = std::max(options.bulk_publish_interval, adaptive_bulk_interval);
            const bool bulk = force || !state.points.is_valid() ||
                              (sparseMapPublishDue(false, state.points.is_valid(), elapsed(last_bulk),
                                                   effective_bulk_interval) &&
                               frame.pair_index >= last_bulk_pair + 6);
            const bool loop_changed = state.loop_closures != last_depth_sync_loops;
            bool warp_pending = state.map_warp_epoch != last_depth_sync_warp_epoch;
            if (bulk && !force && loop_changed && !options.no_dense && live_depth_enabled) {
                // The published state still carries the preceding bulk snapshot's epoch.
                const auto& current = tracker->map();
                std::lock_guard lock(current.mutex);
                warp_pending = current.warp_epoch != last_depth_sync_warp_epoch;
            }
            const bool depth_sync_due =
                force || (bulk && !options.no_dense && live_depth_enabled &&
                          (last_depth_sync == Clock::time_point{} || warp_pending || elapsed(last_depth_sync) >= 5.0));
            const bool snapshot_due = force || options.sparse_publish_interval == 0 ||
                                      last_sparse_publish == Clock::time_point{} ||
                                      elapsed(last_sparse_publish) >= options.sparse_publish_interval;
            const bool semantic_work_due = bulk || capture_plan.display_interval_consumed ||
                                           capture_plan.capture_depth_exposure;
            if (!snapshot_due && !semantic_work_due)
                return false;
            auto phase_begin = Clock::now();
            std::unordered_set<uint64_t> depth_view_pairs;
            std::unordered_set<uint64_t> refresh_depth_pairs;
            const bool selective_depth_sync = bulk && depth_sync_due && !force;
            if (selective_depth_sync) {
                std::lock_guard lock(inventory_mutex);
                depth_view_pairs.reserve(depth_views.size() / 6 + 2);
                refresh_depth_pairs.reserve(depth_views.size() / 6 + 2);
                for (const auto& [id, view] : depth_views) {
                    const uint64_t view_pair = id / 12;
                    depth_view_pairs.insert(view_pair);
                    const bool in_active_window = view_pair + 150 >= frame.pair_index;
                    if (warp_pending || !view.projected_depth_anchors || in_active_window ||
                        pending_depth_pose_pairs.contains(view_pair)) {
                        refresh_depth_pairs.insert(view_pair);
                    }
                }
                if (capture_plan.capture_depth_exposure)
                    depth_view_pairs.insert(frame.pair_index);
            }
            std::unordered_set<uint64_t> display_obs_pairs;
            if (force && !keyframes.empty()) {
                display_obs_pairs.reserve(keyframes.size());
                for (const auto& [pair_idx, _] : keyframes)
                    display_obs_pairs.insert(pair_idx);
            }
            const auto map = tracker->rigMap(
                bulk, depth_sync_due, !force,
                selective_depth_sync ? &depth_view_pairs : nullptr,
                selective_depth_sync ? &refresh_depth_pairs : nullptr,
                !display_obs_pairs.empty() ? &display_obs_pairs : nullptr);
            state.rolling_shutter_readout_s = map.rolling_shutter_readout_s;
            state.rolling_shutter_residual_reduction = map.rolling_shutter_residual_reduction;
            if (timing) {
                timing->rig_snapshot_ms = map.map_export_ms;
                timing->rig_map_lock_wait_ms = map.map_lock_wait_ms;
                timing->rig_covisibility_ms = map.covisibility_ms;
                timing->rig_provenance_ms = map.provenance_ms;
            }
            phase_begin = Clock::now();
            const auto& recent = map.poses;
            const bool track_depth_dirty_poses = bulk && !options.no_dense && live_depth_enabled;
            if (track_depth_dirty_poses && !force)
                pending_depth_pose_pairs.reserve(pending_depth_pose_pairs.size() + recent.size());
            for (const auto& pose : recent) {
                if (track_depth_dirty_poses && !force)
                    pending_depth_pose_pairs.insert(pose.pair_index);
                if (pose.pair_index == frame.pair_index) {
                    tracked.rotation = pose.rotation;
                    tracked.center = pose.center;
                }
            }
            std::unique_lock inventory_lock(inventory_mutex, std::defer_lock);
            const bool update_inventory_poses = live_depth_enabled && bulk;
            if (update_inventory_poses)
                inventory_lock.lock();
            const bool incremental_poses = bulk && !map.poses_complete;
            bool pruned_keyframes = false;
            std::vector<uint64_t> pruned_keyframe_pairs;
            if (bulk && map.poses_complete && !recent.empty()) {
                std::unordered_set<uint64_t> authoritative_pairs;
                authoritative_pairs.reserve(recent.size() * 2 + 8);
                for (const auto& pose : recent)
                    authoritative_pairs.insert(pose.pair_index);
                for (auto it = keyframes.begin(); it != keyframes.end();) {
                    if (!authoritative_pairs.contains(it->first)) {
                        changed_display_pairs.erase(it->first);
                        pruned_keyframe_pairs.push_back(it->first);
                        it = keyframes.erase(it);
                        pruned_keyframes = true;
                    } else {
                        ++it;
                    }
                }
                if (update_inventory_poses) {
                    std::erase_if(depth_views, [&](const auto& entry) {
                        return !authoritative_pairs.contains(uint64_t(entry.first / 12));
                    });
                }
                if (bodies.size() > 1) {
                    std::erase_if(pair_body_index, [&](const auto& entry) {
                        return !authoritative_pairs.contains(entry.first);
                    });
                }
            }
            std::shared_ptr<RevisionedBuffer<TrackedCameraPose>> history;
            if (bulk) {
                history = incremental_poses && state.trajectory_history
                              ? std::make_shared<RevisionedBuffer<TrackedCameraPose>>(*state.trajectory_history)
                              : std::make_shared<RevisionedBuffer<TrackedCameraPose>>();
            }
            for (const auto& pose : recent) {
                const auto& pose_body = bodyForPair(pose.pair_index);
                const unsigned pose_primary_lens = pose_body.primaryLens();
                auto primary = cameraSample(pose, pose_body.cameras.cameras[pose_primary_lens], pose_primary_lens, static_cast<uint32_t>(pose.pair_index));
                if (history) {
                    const auto* old = history->find(primary.id);
                    primary.starts_segment = old ? old->starts_segment
                                                 : primary.id == 0 || !history->find(primary.id - 1) ||
                                                       clip_start_pair_indices.contains(pose.pair_index);
                    TrackedCameraPose tcp;
                    tcp.id = primary.id;
                    tcp.timestamp = primary.timestamp;
                    tcp.rotation = primary.rotation;
                    tcp.center = primary.center;
                    tcp.starts_segment = primary.starts_segment;
                    tcp.omega_camera = primary.omega_camera;
                    tcp.velocity_camera = primary.velocity_camera;
                    tcp.has_omega_camera = primary.has_omega_camera;
                    tcp.has_velocity_camera = primary.has_velocity_camera;
                    tcp.omega_from_gyro = primary.omega_from_gyro;
                    history->upsert(primary.id, std::move(tcp), state.bulk_revision + 1);
                } else {
                    const bool has_history = state.trajectory_history && !state.trajectory_history->empty();
                    const bool has_previous = !state.trajectory.empty() || has_history;
                    const uint32_t previous_id = !state.trajectory.empty()
                                                     ? state.trajectory.back().id
                                                     : (has_history ? state.trajectory_history->back().id : 0);
                    primary.starts_segment = !has_previous || previous_id + 1 != pose.pair_index ||
                                             clip_start_pair_indices.contains(pose.pair_index);
                    const auto found = std::lower_bound(state.trajectory.begin(), state.trajectory.end(), primary.id,
                                                        [](const CameraSample& camera, uint32_t id) { return camera.id < id; });
                    if (found == state.trajectory.end() || found->id != primary.id)
                        state.trajectory.insert(found, primary);
                    else
                        *found = primary;
                }
                if (const auto it = keyframes.find(pose.pair_index); it != keyframes.end()) {
                    for (unsigned lens = 0; lens < 2; ++lens) {
                        if (!pose_body.cameras.uses_camera(lens))
                            continue;
                        const auto corrected = cameraSample(pose, pose_body.cameras.cameras[lens], lens, it->second[lens].id);
                        if (it->second[lens].rotation != corrected.rotation ||
                            it->second[lens].center != corrected.center ||
                            it->second[lens].has_omega_camera != corrected.has_omega_camera ||
                            it->second[lens].omega_camera != corrected.omega_camera ||
                            it->second[lens].has_velocity_camera != corrected.has_velocity_camera ||
                            it->second[lens].velocity_camera != corrected.velocity_camera ||
                            it->second[lens].omega_from_gyro != corrected.omega_from_gyro) {
                            changed_display_pairs.insert(pose.pair_index);
                        }
                        it->second[lens].rotation = corrected.rotation;
                        it->second[lens].center = corrected.center;
                        it->second[lens].pair_index = pose.pair_index;
                        it->second[lens].omega_camera = corrected.omega_camera;
                        it->second[lens].velocity_camera = corrected.velocity_camera;
                        it->second[lens].has_omega_camera = corrected.has_omega_camera;
                        it->second[lens].has_velocity_camera = corrected.has_velocity_camera;
                        it->second[lens].omega_from_gyro = corrected.omega_from_gyro;
                    }
                }
                if (update_inventory_poses && pose_body.depth_projector) {
                    auto depth_view = depth_views.lower_bound(uint32_t(pose.pair_index * 12));
                    while (depth_view != depth_views.end() && depth_view->first / 12 == pose.pair_index) {
                        pose_body.depth_projector->updatePose(depth_view->second, pose);
                        ++depth_view;
                    }
                }
            }
            if (inventory_lock.owns_lock())
                inventory_lock.unlock();
            if (bulk) {
                state.trajectory.clear();
                state.trajectory_history = std::move(history);
                state.tracked_frames = state.trajectory_history ? state.trajectory_history->size() : 0;
                const bool gravity_due =
                    force || state.loop_closures != last_gravity_loops || map.poses_complete ||
                    last_gravity_estimate == Clock::time_point{} ||
                    (!state.gravity_alignment.available && elapsed(last_gravity_estimate) >= 1.0) ||
                    elapsed(last_gravity_estimate) >= 3.0;
                if (gravity_due) {
                    last_gravity_estimate = Clock::now();
                    last_gravity_loops = state.loop_closures;
                    const auto traj = state.trajectorySamples();
                    const auto imu_est = gravity.estimate(traj);
                    if (imu_est.available) {
                        state.gravity_alignment = imu_est;
                    } else if (state.gravity_alignment.source != GravitySource::VisualNormals) {
                        const auto visual = estimateVisualGravityFromPoses(traj);
                        if (visual.available) {
                            const bool accept_visual =
                                !state.gravity_alignment.available ||
                                (visual.samples >= state.gravity_alignment.samples &&
                                 glm::dot(visual.down_map, state.gravity_alignment.down_map) > 0.85);
                            if (accept_visual)
                                state.gravity_alignment = visual;
                        }
                        // Never overwrite an already-valid visual upright estimate with identity when
                        // the camera climbs stairs or turns off-plane!
                    }
                }
            }
            if (timing)
                timing->rig_pose_publication_ms = elapsed(phase_begin) * 1000;
            if (bulk) {
                phase_begin = Clock::now();
                if (sparse_points.apply(map.points, map.removed_point_ids, map.points_complete))
                    sparse_points.publish(state.points, state.colors, &state.point_normals,
                                          &state.point_track_lengths, &state.point_parallax_deg, &state.point_ids);
                const auto& points = sparse_points.points();
                state.map_points = points.size();
                // On authoritative forced publication, clear stale sparse_observations across ALL
                // display samples before rebuilding (Astra SLAM P0.5: prevents culled keyframes or
                // emptied lenses from retaining stale landmark associations).
                if (force) {
                    for (auto& [pair_idx, pair] : keyframes) {
                        for (unsigned lens = 0; lens < 2; ++lens) {
                            if (pair[lens].sparse_observations) {
                                pair[lens].sparse_observations.reset();
                                changed_display_pairs.insert(pair_idx);
                            }
                        }
                    }
                }
                if (!map.keyframe_depth_observations.empty() || !map.trajectory_sparse_observations.empty()) {
                    std::unordered_map<uint64_t, std::array<std::vector<SparseFeatureObservation>, 2>> by_pair;
                    std::unordered_map<uint64_t, std::array<std::unordered_set<uint32_t>, 2>> seen_lms;
                    by_pair.reserve(keyframes.size() + 8);
                    seen_lms.reserve(keyframes.size() + 8);
                    auto add_sparse_obs = [&](const uint64_t pair_idx, const uint32_t landmark_id,
                                              const unsigned lens, const Eigen::Vector2d& px) {
                        if (landmark_id == 0 || lens >= 2 || !px.allFinite())
                            return;
                        if (keyframes.find(pair_idx) == keyframes.end())
                            return;
                        if (!seen_lms[pair_idx][lens].insert(landmark_id).second)
                            return;
                        const auto& obs_body = bodyForPair(pair_idx);
                        const auto& cam_cfg = obs_body.cameras.cameras[lens];
                        const Eigen::Vector2d nat_px =
                            cam_cfg.image.valid() ? cam_cfg.image.inverse(px) : px;
                        if (!nat_px.allFinite())
                            return;
                        by_pair[pair_idx][lens].push_back(SparseFeatureObservation{
                            .x = nat_px.x(),
                            .y = nat_px.y(),
                            .landmark_id = landmark_id,
                        });
                    };
                    for (const auto& obs : map.keyframe_depth_observations) {
                        add_sparse_obs(obs.pair_index, obs.landmark_id, obs.lens, obs.pixel);
                    }
                    for (const auto& obs : map.trajectory_sparse_observations) {
                        add_sparse_obs(obs.pair_index, obs.landmark_id, obs.lens, obs.pixel);
                    }
                    for (auto& [pair_idx, lens_obs] : by_pair) {
                        const auto kit = keyframes.find(pair_idx);
                        if (kit == keyframes.end())
                            continue;
                        const auto& obs_body = bodyForPair(pair_idx);
                        for (unsigned lens = 0; lens < 2; ++lens) {
                            if (lens_obs[lens].empty())
                                continue;
                            auto sfo = std::make_shared<SparseFeatureObservations>();
                            const auto& cal = obs_body.cameras.cameras[lens].calibration;
                            sfo->width = cal.width > 0 ? cal.width : kit->second[lens].image_width;
                            sfo->height = cal.height > 0 ? cal.height : kit->second[lens].image_height;
                            sfo->observations = std::move(lens_obs[lens]);
                            kit->second[lens].sparse_observations = std::move(sfo);
                            changed_display_pairs.insert(pair_idx);
                        }
                    }
                }
                if (timing)
                    timing->rig_point_publication_ms = elapsed(phase_begin) * 1000;
                phase_begin = Clock::now();
                delayed_anchor_imported = delayed_anchor_rejected_mask = delayed_anchor_rejected_duplicate =
                    delayed_anchor_rejected_erased = delayed_anchor_rejected_wrong_view = 0;
                delayed_anchor_rejected_geometry = 0;
                if (!options.no_dense && live_depth_enabled && depth_sync_due) {
                    std::lock_guard lock(inventory_mutex);
                    if (!depth_views.empty()) {
                        const bool warped = map.warp_epoch != last_depth_sync_warp_epoch;
                        std::vector<std::pair<uint32_t, CameraSample*>> views_to_refresh;
                        for (auto& [id, view] : depth_views) {
                            const uint64_t view_pair = id / 12;
                            const bool in_active_window = view_pair + 150 >= frame.pair_index;
                            if (!force && !warped && view.projected_depth_anchors &&
                                !in_active_window && !pending_depth_pose_pairs.contains(view_pair))
                                continue;
                            views_to_refresh.emplace_back(id, &view);
                        }
                        const DepthRefreshIndex index(map, depth_views, views_to_refresh, force);
                        const auto& delayed_by_pair = index.delayed_by_pair;
                        std::vector<std::pair<uint32_t, CameraSample*>> views_to_project;
                        for (const auto& [id, camera] : views_to_refresh) {
                            auto& view = *camera;
                            const auto bindings = index.bindings.find(id / 12);
                            const auto& measured = view.depthObservations();
                            std::vector<float> anchors;
                            std::vector<uint32_t> landmark_ids, retained_indices;
                            std::unordered_set<uint32_t> used_landmarks;
                            anchors.reserve(measured.landmark_ids.size() * 3);
                            landmark_ids.reserve(measured.landmark_ids.size());
                            retained_indices.reserve(measured.landmark_ids.size());
                            for (size_t i = 0; i < measured.landmark_ids.size(); ++i) {
                                auto landmark_id = measured.landmark_ids[i];
                                if (const auto replacement = map.landmark_replacements.find(landmark_id);
                                    replacement != map.landmark_replacements.end()) {
                                    landmark_id = replacement->second;
                                    ++depth_anchor_replacements;
                                }
                                // A rejected KF measurement can disappear while
                                // its landmark survives in other cameras. Retire
                                // that association, not just erased landmarks.
                                // Periodic-only/culled-KF views have no authoritative
                                // current bindings and keep their original rays.
                                if (bindings != index.bindings.end()) {
                                    const ViewEndpointKey key{measured.keypoint_indices.at(i),
                                                              measured.physical_observation_ids.at(i)};
                                    const auto& entries = bindings->second;
                                    const auto current = std::lower_bound(
                                        entries.begin(), entries.end(), key,
                                        [](const auto& entry, const auto& endpoint) { return entry.first < endpoint; });
                                    if (current == entries.end() || current->first != key || current->second != landmark_id) {
                                        ++depth_anchor_retired_associations;
                                        ++depth_anchor_removals;
                                        continue;
                                    }
                                }
                                const auto* found = sparse_points.find(landmark_id);
                                // Follow SLAM landmark merges while retaining the
                                // original measured ray. Truly culled points cannot
                                // support depth; merged duplicates count only once.
                                if (!found) {
                                    const auto reason = map.landmark_erasures.find(landmark_id);
                                    ++depth_anchor_erasure_reasons[reason == map.landmark_erasures.end() ? 5 : reason->second];
                                    ++depth_anchor_removals;
                                    continue;
                                }
                                if (!used_landmarks.insert(landmark_id).second) {
                                    ++depth_anchor_duplicates;
                                    ++depth_anchor_removals;
                                    continue;
                                }
                                const auto& world = found->position;
                                const glm::dvec3 optical = glm::transpose(view.rotation) *
                                                           (glm::dvec3(world.x(), world.y(), world.z()) - view.center);
                                for (int axis = 0; axis < 3; ++axis)
                                    anchors.push_back(float(optical[axis]));
                                landmark_ids.push_back(landmark_id);
                                retained_indices.push_back(static_cast<uint32_t>(i));
                            }
                            if (!view.depth_anchors.is_valid() || view.depth_anchors.numel() != anchors.size() ||
                                std::memcmp(view.depth_anchors.ptr<float>(), anchors.data(), anchors.size() * sizeof(float))) {
                                view.depth_anchors = core::Tensor::empty_unpinned({anchors.size() / 3, 3});
                                if (!anchors.empty())
                                    std::copy(anchors.begin(), anchors.end(), view.depth_anchors.ptr<float>());
                            }
                            // Pose-only updates change optical XYZ, not measured
                            // rays or detection identities. Preserve their shared
                            // allocation until a landmark is removed or replaced.
                            if (landmark_ids != measured.landmark_ids) {
                                auto updated = std::make_shared<DepthAnchorObservations>();
                                updated->landmark_ids = std::move(landmark_ids);
                                updated->keypoint_indices.reserve(retained_indices.size());
                                updated->observation_ids.reserve(retained_indices.size());
                                updated->physical_observation_ids.reserve(retained_indices.size());
                                updated->observed_bearings.reserve(retained_indices.size());
                                for (const auto i : retained_indices) {
                                    updated->keypoint_indices.push_back(measured.keypoint_indices[i]);
                                    updated->observation_ids.push_back(measured.observation_ids[i]);
                                    updated->physical_observation_ids.push_back(measured.physical_observation_ids.at(i));
                                    updated->observed_bearings.push_back(measured.observed_bearings[i]);
                                }
                                view.depth_observations = std::move(updated);
                            }
                            const uint64_t pair = uint64_t(id / 12);
                            if (const auto delayed = delayed_by_pair.find(pair); delayed != delayed_by_pair.end()) {
                                const auto& current = view.depthObservations();
                                const bool rows_aligned =
                                    current.landmark_ids.size() == current.keypoint_indices.size() &&
                                    current.landmark_ids.size() == current.observation_ids.size() &&
                                    current.landmark_ids.size() == current.physical_observation_ids.size() &&
                                    current.landmark_ids.size() == current.observed_bearings.size();
                                const bool anchors_aligned =
                                    (!current.landmark_ids.empty() && view.depth_anchors.is_valid() &&
                                     view.depth_anchors.device() == core::Device::CPU &&
                                     view.depth_anchors.dtype() == core::DataType::Float32 &&
                                     view.depth_anchors.ndim() == 2 && view.depth_anchors.shape()[1] == 3 &&
                                     view.depth_anchors.shape()[0] == current.landmark_ids.size()) ||
                                    (current.landmark_ids.empty() &&
                                     (!view.depth_anchors.is_valid() || view.depth_anchors.numel() == 0));
                                const int face_extent = (view.image_width > 0 && view.image_width == view.image_height)
                                                            ? view.image_width
                                                            : kRigDepthFaceExtent;
                                const bool have_mask =
                                    rows_aligned && anchors_aligned && view.depth_valid_mask.is_valid() &&
                                    view.depth_valid_mask.device() == core::Device::CPU &&
                                    view.depth_valid_mask.dtype() == core::DataType::UInt8 &&
                                    view.depth_valid_mask.numel() ==
                                        size_t(face_extent) * size_t(face_extent);
                                if (have_mask) {
                                    std::unordered_set<uint32_t> used(current.landmark_ids.begin(),
                                                                      current.landmark_ids.end());
                                    std::unordered_set<ViewEndpointKey, ViewEndpointHash> held;
                                    held.reserve(current.keypoint_indices.size());
                                    for (size_t i = 0; i < current.keypoint_indices.size(); ++i)
                                        held.insert({current.keypoint_indices[i], current.physical_observation_ids[i]});
                                    const uint8_t* mask = view.depth_valid_mask.ptr<uint8_t>();
                                    const Eigen::Matrix3d face_rotation =
                                        rigDepthFaceRotation(view.depth_view_index % 6);
                                    std::shared_ptr<DepthAnchorObservations> imported;
                                    std::vector<float> imported_anchors;
                                    for (const auto* observation : delayed->second) {
                                        if (observation->pair_index != pair) {
                                            ++delayed_anchor_rejected_wrong_view;
                                            continue;
                                        }
                                        if (observation->lens != view.lens_index)
                                            continue;
                                        if (observation->physical_keypoint_index == UINT32_MAX ||
                                            observation->landmark_id > UINT32_MAX ||
                                            !rigDelayedAnchorMatchesView(observation->pair_index, observation->lens,
                                                                         observation->bearing, id))
                                            continue;
                                        auto landmark_id = static_cast<uint32_t>(observation->landmark_id);
                                        if (const auto replacement = map.landmark_replacements.find(landmark_id);
                                            replacement != map.landmark_replacements.end())
                                            landmark_id = replacement->second;
                                        const auto* found = sparse_points.find(landmark_id);
                                        if (!found) {
                                            ++delayed_anchor_rejected_erased;
                                            continue;
                                        }
                                        const uint64_t physical = rigPhysicalObservationId(
                                            pair, observation->lens, observation->physical_keypoint_index);
                                        const ViewEndpointKey endpoint{observation->keypoint_index, physical};
                                        const bool landmark_new = used.insert(landmark_id).second;
                                        const bool endpoint_new = held.insert(endpoint).second;
                                        if (!landmark_new || !endpoint_new) {
                                            if (landmark_new)
                                                used.erase(landmark_id);
                                            if (endpoint_new)
                                                held.erase(endpoint);
                                            ++delayed_anchor_rejected_duplicate;
                                            continue;
                                        }
                                        const Eigen::Vector3d view_bearing = face_rotation.transpose() * observation->bearing;
                                        if (!rigDelayedAnchorPassesExposureMask(
                                                view_bearing,
                                                std::span<const uint8_t>(mask, size_t(face_extent) *
                                                                                   size_t(face_extent)),
                                                face_extent)) {
                                            used.erase(landmark_id);
                                            held.erase(endpoint);
                                            ++delayed_anchor_rejected_mask;
                                            continue;
                                        }
                                        const glm::dvec3 world(found->position.x(), found->position.y(), found->position.z());
                                        const auto optical =
                                            glm::transpose(view.rotation) * (world - view.center);
                                        if (!(optical.z > 0) || !std::isfinite(float(optical.x)) ||
                                            !std::isfinite(float(optical.y)) || !std::isfinite(float(optical.z))) {
                                            used.erase(landmark_id);
                                            held.erase(endpoint);
                                            ++delayed_anchor_rejected_geometry;
                                            continue;
                                        }
                                        if (!imported) {
                                            imported = std::make_shared<DepthAnchorObservations>();
                                            imported->landmark_ids = current.landmark_ids;
                                            imported->keypoint_indices = current.keypoint_indices;
                                            imported->observation_ids = current.observation_ids;
                                            imported->physical_observation_ids = current.physical_observation_ids;
                                            imported->observed_bearings = current.observed_bearings;
                                        }
                                        imported->landmark_ids.push_back(landmark_id);
                                        imported->keypoint_indices.push_back(observation->keypoint_index);
                                        imported->observation_ids.push_back(
                                            ((pair * 2 + observation->lens) << 32) |
                                            (uint64_t(observation->keypoint_index) + 1));
                                        imported->physical_observation_ids.push_back(physical);
                                        imported->observed_bearings.push_back(
                                            {view_bearing.x(), view_bearing.y(), view_bearing.z()});
                                        imported_anchors.push_back(float(optical.x));
                                        imported_anchors.push_back(float(optical.y));
                                        imported_anchors.push_back(float(optical.z));
                                        ++delayed_anchor_imported;
                                        ++delayed_anchor_imported_total;
                                    }
                                    if (imported) {
                                        std::vector<float> combined;
                                        if (view.depth_anchors.is_valid() &&
                                            view.depth_anchors.device() == core::Device::CPU &&
                                            view.depth_anchors.ndim() == 2 && view.depth_anchors.shape()[1] == 3)
                                            combined.assign(view.depth_anchors.ptr<float>(),
                                                            view.depth_anchors.ptr<float>() + view.depth_anchors.numel());
                                        combined.insert(combined.end(), imported_anchors.begin(), imported_anchors.end());
                                        view.depth_anchors = core::Tensor::empty_unpinned({combined.size() / 3, 3});
                                        if (!combined.empty())
                                            std::copy(combined.begin(), combined.end(), view.depth_anchors.ptr<float>());
                                        view.depth_observations = std::move(imported);
                                    }
                                }
                            }
                            // Projected landmarks are calibration evidence, never
                            // detections or endpoints in the measured image graph.
                            const auto& own = view.depthObservations();
                            std::unordered_set<uint32_t> supplied_landmarks(own.landmark_ids.begin(), own.landmark_ids.end());
                            std::unordered_set<uint64_t> supplied_physical(own.physical_observation_ids.begin(), own.physical_observation_ids.end());
                            const size_t own_count = supplied_landmarks.size();
                            const size_t supplied =
                                own_count + (view.projected_depth_anchors ? view.projected_depth_anchors->size() : 0);
                            // At EOF, measured anchors alone can satisfy the target even without a cache.
                            constexpr size_t eof_anchor_target = 160;
                            if (force && !view.projected_depth_anchors && supplied >= eof_anchor_target) {
                                view.projected_depth_anchors = std::make_shared<std::vector<ProjectedDepthAnchor>>();
                                view.map_version = map.geometry_version;
                                continue;
                            }
                            const bool compute_neighbour_projections =
                                !view.projected_depth_anchors ||
                                (view.map_version != map.geometry_version && supplied < (force ? eof_anchor_target : 80));
                            if (!compute_neighbour_projections) {
                                auto updated = std::make_shared<std::vector<ProjectedDepthAnchor>>();
                                updated->reserve(view.projected_depth_anchors->size());
                                bool changed = false;
                                for (const auto& anchor : *view.projected_depth_anchors) {
                                    auto landmark_id = anchor.landmark_id;
                                    if (const auto replacement = map.landmark_replacements.find(landmark_id);
                                        replacement != map.landmark_replacements.end())
                                        landmark_id = replacement->second;
                                    if (supplied_landmarks.contains(landmark_id) ||
                                        supplied_physical.contains(anchor.source_physical_observation_id)) {
                                        changed = true;
                                        continue;
                                    }
                                    const auto* found = sparse_points.find(landmark_id);
                                    if (!found) {
                                        changed = true;
                                        continue;
                                    }
                                    const glm::dvec3 world(found->position.x(), found->position.y(), found->position.z());
                                    if (landmark_id != anchor.landmark_id || world != anchor.world)
                                        changed = true;
                                    supplied_landmarks.insert(landmark_id);
                                    supplied_physical.insert(anchor.source_physical_observation_id);
                                    updated->push_back({landmark_id, anchor.source_physical_observation_id, world});
                                }
                                if (changed)
                                    view.projected_depth_anchors = std::move(updated);
                                view.map_version = map.geometry_version;
                                continue;
                            }
                            views_to_project.emplace_back(id, &view);
                        }
                        if (!views_to_project.empty()) {
                            struct CandidateAnchor {
                                uint32_t landmark_id = 0;
                                uint64_t physical = 0;
                                glm::dvec3 world{0.0};
                                uint32_t pixel = 0;
                                float z_threshold = 0.0f;
                            };
                            struct ViewProjectionWork {
                                size_t capacity = 0;
                                std::unordered_set<uint32_t> supplied_landmarks;
                                std::unordered_set<uint64_t> supplied_physical;
                                std::vector<CandidateAnchor> candidates;
                            };
                            std::vector<ViewProjectionWork> work(views_to_project.size());
                            const auto gather_view = [&](size_t idx) {
                                const uint32_t id = views_to_project[idx].first;
                                CameraSample& view = *views_to_project[idx].second;
                                auto& w = work[idx];
                                const uint64_t pair = uint64_t(id / 12);
                                constexpr size_t anchor_limit = 512;
                                const auto& own = view.depthObservations();
                                w.supplied_landmarks.insert(own.landmark_ids.begin(), own.landmark_ids.end());
                                w.supplied_physical.insert(own.physical_observation_ids.begin(), own.physical_observation_ids.end());
                                const size_t own_count = w.supplied_landmarks.size();
                                w.capacity = anchor_limit - std::min(anchor_limit, own_count);
                                if (w.capacity == 0)
                                    return;
                                const auto& source_pairs = index.sources.at(pair);
                                using CandidateKey = std::pair<uint32_t, uint64_t>;
                                auto hash_candidate = [](const CandidateKey& key) {
                                    return ViewEndpointHash{}({key.first, key.second});
                                };
                                std::unordered_set<CandidateKey, decltype(hash_candidate)> aliases(0, hash_candidate);
                                std::unordered_set<uint32_t> covered;
                                std::unordered_set<uint64_t> candidate_physical;
                                covered.reserve(w.capacity * 2);
                                candidate_physical.reserve(w.capacity * 2);
                                const size_t candidate_limit = options.deterministic_ordered_mapping
                                                                   ? std::numeric_limits<size_t>::max()
                                                                   : w.capacity * 6;
                                const glm::dmat3 view_Rt = glm::transpose(view.rotation);
                                const auto& view_body = bodyForPair(pair);
                                const auto& view_lens = view_body.cameras.cameras[view.lens_index];
                                for (const uint64_t source_pair : source_pairs) {
                                    if (const auto source = delayed_by_pair.find(source_pair); source != delayed_by_pair.end()) {
                                        for (const auto* observation : source->second) {
                                            if (source_pair == pair && observation->lens == view.lens_index)
                                                continue;
                                            if (observation->landmark_id > UINT32_MAX)
                                                continue;
                                            const auto landmark_id = uint32_t(observation->landmark_id);
                                            if (w.supplied_landmarks.contains(landmark_id) || covered.contains(landmark_id))
                                                continue;
                                            const uint64_t physical = rigPhysicalObservationId(source_pair, observation->lens,
                                                                                               observation->physical_keypoint_index);
                                            if (w.supplied_physical.contains(physical))
                                                continue;
                                            const auto* found = sparse_points.find(landmark_id);
                                            if (!found)
                                                continue;
                                            const auto& position = found->position;
                                            const glm::dvec3 world(position.x(), position.y(), position.z());
                                            const auto optical = view_Rt * (world - view.center);
                                            const double x = view.fx * optical.x / optical.z + view.cx;
                                            const double y = view.fy * optical.y / optical.z + view.cy;
                                            if (!(optical.z > 0) || !std::isfinite(optical.z) || !std::isfinite(x) || !std::isfinite(y) ||
                                                x < 2 || y < 2 || x >= view.image_width - 2 || y >= view.image_height - 2)
                                                continue;
                                            const int pixel_x = int(std::lround(x)), pixel_y = int(std::lround(y));
                                            if (pixel_x < 2 || pixel_y < 2 || pixel_x >= view.image_width - 2 || pixel_y >= view.image_height - 2)
                                                continue;
                                            if (view.depth_valid_mask.is_valid() &&
                                                !view.depth_valid_mask.ptr<uint8_t>()[size_t(pixel_y) * view.image_width + pixel_x])
                                                continue;
                                            if (!rigProjectedAnchorInPhysicalDomain(view, view_lens, world))
                                                continue;
                                            const uint32_t pixel = uint32_t(size_t(pixel_y) * size_t(view.image_width) + size_t(pixel_x));
                                            // All sources for a landmark have identical visibility. Keep alternate
                                            // sources only while an earlier candidate might claim this physical ray.
                                            if (candidate_physical.insert(physical).second)
                                                covered.insert(landmark_id);
                                            else if (!aliases.emplace(landmark_id, physical).second)
                                                continue;
                                            w.candidates.push_back({landmark_id, physical, world, pixel, float(optical.z * 0.9)});
                                            if (w.candidates.size() >= candidate_limit)
                                                return;
                                        }
                                    }
                                }
                            };
                            if (views_to_project.size() > 1) {
                                tbb::parallel_for(tbb::blocked_range<size_t>(0, views_to_project.size()),
                                                  [&](const tbb::blocked_range<size_t>& r) {
                                                      for (size_t i = r.begin(); i < r.end(); ++i)
                                                          gather_view(i);
                                                  });
                            } else {
                                gather_view(0);
                            }

                            std::vector<size_t> view_query_offsets(views_to_project.size() + 1, 0);
                            for (size_t i = 0; i < views_to_project.size(); ++i)
                                view_query_offsets[i + 1] = view_query_offsets[i] + work[i].candidates.size();
                            const size_t total_queries = view_query_offsets.back();

                            std::vector<uint8_t> occluded;
                            bool used_gpu_occlusion = false;
                            if (total_queries > 0 && !points.empty() &&
                                (views_to_project.size() >= 2 || points.size() >= 2048)) {
                                std::vector<double> point_xyz_d;
                                std::vector<uint32_t> point_ids;
                                point_xyz_d.reserve(points.size() * 3u);
                                point_ids.reserve(points.size());
                                for (const auto& pt : points) {
                                    if (pt.id > UINT32_MAX)
                                        continue;
                                    point_xyz_d.push_back(double(pt.position.x()));
                                    point_xyz_d.push_back(double(pt.position.y()));
                                    point_xyz_d.push_back(double(pt.position.z()));
                                    point_ids.push_back(uint32_t(pt.id));
                                }
                                std::vector<RigVisibilityViewParam> gpu_views;
                                gpu_views.reserve(views_to_project.size());
                                std::vector<RigOcclusionQuery> gpu_queries;
                                gpu_queries.reserve(total_queries);
                                for (size_t i = 0; i < views_to_project.size(); ++i) {
                                    const CameraSample& v = *views_to_project[i].second;
                                    gpu_views.push_back({v.rotation[0][0], v.rotation[0][1], v.rotation[0][2],
                                                         v.rotation[1][0], v.rotation[1][1], v.rotation[1][2],
                                                         v.rotation[2][0], v.rotation[2][1], v.rotation[2][2],
                                                         v.center.x, v.center.y, v.center.z,
                                                         v.fx, v.fy, v.cx, v.cy,
                                                         v.image_width, v.image_height});
                                    for (const auto& c : work[i].candidates)
                                        gpu_queries.push_back({uint32_t(i), c.pixel, c.z_threshold});
                                }
                                used_gpu_occlusion = evaluateRigOcclusionBatchCuda(
                                    point_xyz_d, point_ids, gpu_views, gpu_queries, occluded);
                            }

                            const auto finalize_view = [&](size_t idx) {
                                CameraSample& view = *views_to_project[idx].second;
                                auto& w = work[idx];
                                auto projected = std::make_shared<std::vector<ProjectedDepthAnchor>>();
                                if (w.capacity == 0) {
                                    if (!view.projected_depth_anchors || !view.projected_depth_anchors->empty())
                                        view.projected_depth_anchors = std::move(projected);
                                    view.map_version = map.geometry_version;
                                    return;
                                }
                                projected->reserve(w.capacity);
                                std::optional<RigDepthProjectionVisibility> visibility;
                                const size_t q_base = view_query_offsets[idx];
                                for (size_t ci = 0; ci < w.candidates.size(); ++ci) {
                                    if (projected->size() >= w.capacity)
                                        break;
                                    const auto& cand = w.candidates[ci];
                                    if (w.supplied_landmarks.contains(cand.landmark_id) ||
                                        w.supplied_physical.contains(cand.physical))
                                        continue;
                                    if (used_gpu_occlusion) {
                                        if (occluded[q_base + ci])
                                            continue;
                                    } else {
                                        if (!visibility)
                                            visibility.emplace(rigDepthProjectionVisibility(view, points));
                                        if (visibility->occluder(cand.world))
                                            continue;
                                    }
                                    w.supplied_landmarks.insert(cand.landmark_id);
                                    w.supplied_physical.insert(cand.physical);
                                    projected->push_back({cand.landmark_id, cand.physical, cand.world});
                                }
                                bool unchanged = view.projected_depth_anchors && view.projected_depth_anchors->size() == projected->size();
                                for (size_t i = 0; unchanged && i < projected->size(); ++i) {
                                    const auto& a = view.projected_depth_anchors->at(i);
                                    const auto& b = projected->at(i);
                                    unchanged = a.landmark_id == b.landmark_id &&
                                                a.source_physical_observation_id == b.source_physical_observation_id && a.world == b.world;
                                }
                                if (!unchanged)
                                    view.projected_depth_anchors = std::move(projected);
                                view.map_version = map.geometry_version;
                            };
                            if (views_to_project.size() > 1 && !used_gpu_occlusion) {
                                tbb::parallel_for(tbb::blocked_range<size_t>(0, views_to_project.size()),
                                                  [&](const tbb::blocked_range<size_t>& r) {
                                                      for (size_t i = r.begin(); i < r.end(); ++i)
                                                          finalize_view(i);
                                                  });
                            } else {
                                for (size_t i = 0; i < views_to_project.size(); ++i)
                                    finalize_view(i);
                            }
                        }
                        state.depth_views_refreshed += views_to_refresh.size();
                    }
                    pending_depth_pose_pairs.clear();
                    last_depth_sync = Clock::now();
                    last_depth_sync_loops = state.loop_closures;
                    last_depth_sync_warp_epoch = map.warp_epoch;
                }
                if (timing)
                    timing->rig_anchor_refresh_ms = elapsed(phase_begin) * 1000;
                phase_begin = Clock::now();
                last_bulk = Clock::now();
                last_bulk_pair = frame.pair_index;
                ++state.bulk_revision;
                state.map_version = map.geometry_version;
                state.map_warp_epoch = map.warp_epoch;
                if (map.covisibility_changed) {
                    const auto mark_nearby = [&](double timestamp) {
                        const auto right = covisibility_times.lower_bound(timestamp);
                        const double lower = right == covisibility_times.begin() ? -std::numeric_limits<double>::infinity()
                                                                                 : std::prev(right)->first;
                        auto upper_it = right;
                        if (upper_it != covisibility_times.end() && upper_it->first == timestamp)
                            ++upper_it;
                        const double upper = upper_it == covisibility_times.end() ? std::numeric_limits<double>::infinity()
                                                                                  : upper_it->first;
                        // Display pairs and source timestamps have the same order.
                        auto first = lower == -std::numeric_limits<double>::infinity() ? keyframes.begin()
                                                                                       : keyframes.lower_bound(covisibility_times.at(lower));
                        for (; first != keyframes.end() && first->second[bodyForPair(first->first).primaryLens()].timestamp <= upper; ++first)
                            changed_display_pairs.insert(first->first);
                    };
                    std::vector<uint64_t> removed = map.removed_graph_pairs;
                    if (map.graph_complete) {
                        std::unordered_set<uint64_t> present_pairs;
                        present_pairs.reserve(map.graph_changes.size() * 2 + 8);
                        for (const auto& change : map.graph_changes)
                            present_pairs.insert(change.pair_index);
                        covisibility->from(0, [&](uint64_t pair, const CovisibilityRow* row, uint64_t) {
                            if (row && !present_pairs.contains(pair))
                                removed.push_back(pair);
                        });
                    }
                    for (const auto pair : removed) {
                        if (const auto* old = covisibility->find(pair)) {
                            mark_nearby(old->timestamp);
                            covisibility_times.erase(old->timestamp);
                        }
                        slam_keyframe_pairs.erase(pair);
                    }
                    for (const auto& row : map.graph_changes) {
                        if (!slam_keyframe_pairs.contains(row.pair_index)) {
                            mark_nearby(row.timestamp);
                            covisibility_times.emplace(row.timestamp, row.pair_index);
                            slam_keyframe_pairs.insert(row.pair_index);
                        }
                    }
                    if (map.graph_complete) {
                        auto rows = map.graph_changes;
                        for (auto& row : rows)
                            row.complete = true;
                        patchCovisibilityEdges(state, rows, removed);
                    } else {
                        patchCovisibilityEdges(state, map.graph_changes, removed);
                    }
                    if (state.covisibility)
                        covisibility = state.covisibility;
                }
                if (timing)
                    timing->rig_sparse_publication_ms = elapsed(phase_begin) * 1000;
            }
            state.covisibility = covisibility;
            phase_begin = Clock::now();
            if (capture_plan.capture_depth_exposure || capture_plan.update_display) {
                const rig::FramePose pose{frame.pair_index, frame.timestamp, tracked.rotation, tracked.center};
                const bool capture_depth = capture_plan.capture_depth_exposure && !options.no_dense;
                if (capture_depth) {
                    captureDepthExposure(pose, map, state, capture_plan.display_interval_consumed);
                    last_depth_time = frame.timestamp;
                    captured_depth_pairs.insert(frame.pair_index);
                    if (capture_plan.coincident_periodic_and_keyframe) {
                        captured_periodic_depth_pairs.insert(frame.pair_index);
                        captured_keyframe_depth_pairs.insert(frame.pair_index);
                        ++depth_exposures_coincident;
                    } else if (tracked.last_frame_was_keyframe) {
                        captured_keyframe_depth_pairs.insert(frame.pair_index);
                        ++depth_exposures_slam_keyframe;
                    } else {
                        captured_periodic_depth_pairs.insert(frame.pair_index);
                        ++depth_exposures_periodic;
                    }
                } else if (capture_plan.skipped_duplicate_depth) {
                    ++depth_exposures_skipped_duplicate;
                }
                if (capture_plan.update_display) {
                    auto& body = activeBody();
                    std::array<CameraSample, 2> pair;
                    for (unsigned lens = 0; lens < 2; ++lens) {
                        if (!body.cameras.uses_camera(lens))
                            continue;
                        pair[lens] = cameraSample(pose, body.cameras.cameras[lens], lens, static_cast<uint32_t>(frame.pair_index * 2 + lens));
                        pair[lens].source_pts = frame.cameras[lens].source_pts;
                        pair[lens].source_video_index = frame.source_video_index;
                        pair[lens].source_frame_index = frame.source_frame_index;
                        pair[lens].source_video_path = frame.source_video_index < clip_entries.size()
                                                           ? clip_entries[frame.source_video_index].track_paths[lens]
                                                           : frame.source_video_path;
                        pair[lens].source_local_timestamp = frame.source_local_timestamp;
                        pair[lens].source_image_width = body.source_width[lens];
                        pair[lens].source_image_height = body.source_height[lens];
                        const auto& active_clip_streams =
                            frame.source_video_index < clip_entries.size()
                                ? clip_entries[frame.source_video_index].stream_indices
                                : std::array<int, 2>{body.cameras.cameras[0].video_stream_index, body.cameras.cameras[1].video_stream_index};
                        pair[lens].video_stream_index = active_clip_streams[lens];
                        pair[lens].source_image_path = frame.cameras[lens].source_image_path;
                        pair[lens].source_mask_path = frame.cameras[lens].source_mask_path;
                        if (body.native_colmap[lens].model_id > 0 && !body.native_colmap[lens].params.empty()) {
                            pair[lens].colmap_model_id = body.native_colmap[lens].model_id;
                            pair[lens].colmap_params = body.native_colmap[lens].params;
                            pair[lens].colmap_width = body.native_colmap[lens].width;
                            pair[lens].colmap_height = body.native_colmap[lens].height;
                        }
                        if (pair[lens].source_mask_path.empty()) {
                            if (!body.native_valid_masks_built[lens] && frame.cameras[lens].rgb.is_valid()) {
                                body.native_mask_sample_rgb[lens] = frame.cameras[lens].rgb.cpu().contiguous();
                                body.native_valid_masks[lens] = buildNativeLensValidMask(
                                    body.cameras.cameras[lens], body.source_width[lens], body.source_height[lens],
                                    body.native_mask_sample_rgb[lens], options.capture_masks.get(), lens);
                                body.native_valid_masks_built[lens] = true;
                            }
                            pair[lens].native_valid_mask = body.native_valid_masks[lens];
                        }
                        if (options.capture_masks && options.capture_masks->hasExternalMasksForLens(lens))
                            pair[lens].capture_masks = options.capture_masks;
                        if (frame.cameras[lens].auto_dynamic_mask.is_valid())
                            pair[lens].depth_valid_mask = frame.cameras[lens].auto_dynamic_mask;
                        {
                            // Compute working/native-resolution sharpness inline on GPU or CPU with zero
                            // image D2H copy so Stage 5 curation and COLMAP export never re-decode the video.
                            const auto& sharp_src = frame.cameras[lens].rgb;
                            if (sharp_src.is_valid() && sharp_src.ndim() == 3 && sharp_src.shape()[2] == 3 &&
                                sharp_src.dtype() == core::DataType::UInt8 &&
                                sharp_src.shape()[1] >= 3 && sharp_src.shape()[0] >= 3) {
                                const float score = computeOpticalSharpness(sharp_src);
                                if (std::isfinite(score) && score >= 0.0f)
                                    pair[lens].sharpness = score;
                            }
                        }
                        const bool already_native_video =
                            pair[lens].source_image_path.empty() &&
                            frame.cameras[lens].rgb.is_valid() &&
                            int(frame.cameras[lens].rgb.shape()[1]) >= body.source_width[lens] &&
                            int(frame.cameras[lens].rgb.shape()[0]) >= body.source_height[lens];
                        if (!options.camera_image_directory.empty() && already_native_video) {
                            const std::string fname =
                                clip_entries.size() > 1
                                    ? std::format("clip{:02}_rig_{:012}_lens{}.jpg",
                                                  frame.source_video_index, frame.pair_index, lens + 1)
                                    : std::format("rig_{:012}_lens{}.jpg", frame.pair_index, lens + 1);
                            saveImage(pair[lens], frame.cameras[lens].rgb, fname, state.jpeg_ms);
                        } else {
                            const auto& preview = frame.cameras[lens].preview_rgb.is_valid()
                                                      ? frame.cameras[lens].preview_rgb
                                                      : frame.cameras[lens].rgb;
                            if (preview.is_valid()) {
                                pair[lens].image_rgb = core::Tensor::empty_unpinned(preview.shape(), preview.dtype());
                                pair[lens].image_rgb.copy_from(preview);
                            }
                            if (!pair[lens].source_image_path.empty()) {
                                pair[lens].image_path = pair[lens].source_image_path;
                            }
                        }
                    }
                    keyframes.emplace(frame.pair_index, std::move(pair));
                    changed_display_pairs.insert(frame.pair_index);
                } else if (capture_plan.skipped_duplicate_display) {
                    ++display_skipped_duplicate;
                }
                if (capture_plan.display_interval_consumed) {
                    last_keyframe_time = frame.timestamp;
                    evictOldKeyframePreviews();
                }
                ++state.bulk_revision;
            } else {
                if (capture_plan.skipped_duplicate_depth)
                    ++depth_exposures_skipped_duplicate;
                if (capture_plan.skipped_duplicate_display)
                    ++display_skipped_duplicate;
                if (capture_plan.display_interval_consumed)
                    last_keyframe_time = frame.timestamp;
            }
            if (timing)
                timing->rig_image_preparation_ms = elapsed(phase_begin) * 1000;
            phase_begin = Clock::now();
            if (bulk) {
                state.provenance_dropped = map.provenance_dropped;
                state.provenance_schema = map.provenance_schema;
                state.sequential_identity_hash = map.sequential_identity_hash;
                state.loop_identity_hash = map.loop_identity_hash;
                state.local_geometry_identity_hash = map.local_geometry_identity_hash;
                state.sequential_records = map.sequential_records;
                state.loop_records = map.loop_records;
                state.local_geometry_records = map.local_geometry_records;
                state.sequential_chains = map.sequential_chains;
            }
            const bool publish_depth_inventory = depth_sync_due;
            if (bulk && publish_depth_inventory) {
                std::lock_guard lock(inventory_mutex);
                state.observation_links.clear();
                state.observation_links.reserve(map.observation_links.size());
                std::unordered_map<uint32_t, std::vector<ViewEndpointKey>> held_endpoints;
                held_endpoints.reserve(depth_views.size());
                std::vector<std::pair<uint32_t, const DepthAnchorObservations*>> measurements;
                measurements.reserve(depth_views.size());
                for (const auto& [id, view] : depth_views) {
                    held_endpoints.try_emplace(id);
                    measurements.emplace_back(id, &view.depthObservations());
                }
                const auto collect_endpoints = [&](size_t idx) {
                    const auto& [id, measured] = measurements[idx];
                    if (measured->keypoint_indices.size() != measured->physical_observation_ids.size())
                        return;
                    auto& held = held_endpoints.at(id);
                    held.reserve(measured->keypoint_indices.size());
                    for (size_t i = 0; i < measured->keypoint_indices.size(); ++i)
                        held.push_back({measured->keypoint_indices[i], measured->physical_observation_ids[i]});
                    std::sort(held.begin(), held.end());
                };
                if (depth_views.size() > 64) {
                    tbb::parallel_for(size_t{0}, measurements.size(), collect_endpoints);
                } else {
                    for (size_t i = 0; i < measurements.size(); ++i)
                        collect_endpoints(i);
                }
                size_t absent_depth_view = 0, missing_endpoint = 0;
                for (const auto& rec : map.observation_links) {
                    if (rec.depth_view_a == rec.depth_view_b) {
                        ++absent_depth_view;
                        continue;
                    }
                    const auto va = held_endpoints.find(rec.depth_view_a);
                    const auto vb = held_endpoints.find(rec.depth_view_b);
                    if (va == held_endpoints.end() || vb == held_endpoints.end()) {
                        ++absent_depth_view;
                        continue;
                    }
                    if (!std::binary_search(va->second.begin(), va->second.end(),
                                            ViewEndpointKey{rec.keypoint_a, rec.physical_observation_id_a}) ||
                        !std::binary_search(vb->second.begin(), vb->second.end(),
                                            ViewEndpointKey{rec.keypoint_b, rec.physical_observation_id_b})) {
                        ++missing_endpoint;
                        continue;
                    }
                    state.observation_links.push_back(observationLink(rec));
                }
                state.depth_cameras.clear();
                state.depth_cameras.reserve(depth_views.size());
                for (const auto& [id, view] : depth_views)
                    state.depth_cameras.push_back(view);
            }
            if (pruned_keyframes || !changed_display_pairs.empty() || !state.keyframe_samples) {
                const auto annotate = [&](CameraSample& sample) {
                    sample.is_slam_keyframe = slam_keyframe_pairs.contains(sample.pair_index);
                    sample.nearest_slam_pair_index.reset();
                    if (covisibility_times.empty())
                        return;
                    auto nearest = covisibility_times.lower_bound(sample.timestamp);
                    if (nearest == covisibility_times.end() ||
                        (nearest != covisibility_times.begin() &&
                         sample.timestamp - std::prev(nearest)->first <= nearest->first - sample.timestamp))
                        --nearest;
                    sample.nearest_slam_pair_index = nearest->second;
                };
                if (pruned_keyframes && state.keyframe_samples && !pruned_keyframe_pairs.empty()) {
                    auto next = std::make_shared<KeyframeSampleSnapshot>(*state.keyframe_samples);
                    const uint64_t erase_rev = next->revision + 1;
                    bool erased_any = false;
                    for (const uint64_t pair : pruned_keyframe_pairs) {
                        for (unsigned lens = 0; lens < 2; ++lens) {
                            const uint64_t key = pair * 2 + lens;
                            if (next->samples.find(key)) {
                                next->samples.erase(key, erase_rev);
                                erased_any = true;
                            }
                        }
                    }
                    if (erased_any) {
                        next->revision = erase_rev;
                        state.keyframe_samples = std::move(next);
                    }
                }
                std::vector<CameraSample> samples;
                const bool rebuild = pruned_keyframes || !state.keyframe_samples;
                if (rebuild) {
                    samples.reserve(keyframes.size() * 2);
                    for (const auto& [id, pair] : keyframes) {
                        const auto& body = bodyForPair(id);
                        for (unsigned lens = 0; lens < 2; ++lens)
                            if (body.cameras.uses_camera(lens)) {
                                auto sample = pair[lens];
                                sample.pair_index = id;
                                annotate(sample);
                                samples.push_back(std::move(sample));
                            }
                    }
                    updateKeyframeSamples(state, std::move(samples));
                } else {
                    samples.reserve(changed_display_pairs.size() * 2);
                    for (const auto id : changed_display_pairs) {
                        const auto found = keyframes.find(id);
                        if (found == keyframes.end())
                            continue;
                        const auto& body = bodyForPair(id);
                        for (unsigned lens = 0; lens < 2; ++lens)
                            if (body.cameras.uses_camera(lens)) {
                                auto sample = found->second[lens];
                                sample.pair_index = id;
                                annotate(sample);
                                samples.push_back(std::move(sample));
                            }
                    }
                    patchKeyframeSamples(state, std::move(samples));
                }
                state.separate_camera_history = true;
                state.cameras.clear();
                state.preview_ring_retained = retainedPreviewCount();
                std::unordered_set<const void*> preview_owners;
                state.depth_memory_keyframe_preview_bytes = 0;
                size_t visited = 0;
                for (auto it = keyframes.rbegin(); it != keyframes.rend(); ++it) {
                    if (options.no_dense && visited++ == tracking_only_preview_ring)
                        break;
                    for (const auto& camera : it->second)
                        if (camera.image_rgb.is_valid() && preview_owners.insert(camera.image_rgb.data_ptr()).second)
                            state.depth_memory_keyframe_preview_bytes += camera.image_rgb.bytes();
                }
            } else {
                // Historical camera samples live in the shared persistent keyframe_samples buffer.
                // Replace just the live lens camera tail in state.cameras.
                state.separate_camera_history = true;
                state.cameras.clear();
            }
            if (tracked.initialized && tracked.pose_valid) {
                const auto& body = activeBody();
                const rig::FramePose pose{frame.pair_index, frame.timestamp, tracked.rotation, tracked.center};
                // The primary lens remains last for the existing viewport pose queue.
                for (int lens = 1; lens >= 0; --lens) {
                    if (!body.cameras.uses_camera(lens))
                        continue;
                    auto camera = cameraSample(pose, body.cameras.cameras[lens], lens, UINT32_MAX - lens);
                    if (body.native_colmap[lens].model_id > 0 && !body.native_colmap[lens].params.empty()) {
                        camera.colmap_model_id = body.native_colmap[lens].model_id;
                        camera.colmap_params = body.native_colmap[lens].params;
                        camera.colmap_width = body.native_colmap[lens].width;
                        camera.colmap_height = body.native_colmap[lens].height;
                    }
                    camera.image_rgb = frame.cameras[lens].preview_rgb;
                    state.cameras.push_back(std::move(camera));
                }
            }
            state.keyframes = keyframes.size();
            if (bulk) {
                last_bulk = Clock::now();
                last_bulk_duration_s = elapsed(publish_started);
            }
            if (timing)
                timing->rig_view_publication_ms = elapsed(phase_begin) * 1000;
            if (snapshot_due) {
                last_sparse_publish = Clock::now();
                changed_display_pairs.clear();
            }
            return snapshot_due;
        }
    };
    RigTrackingPipeline::RigTrackingPipeline(const Options& o, const RecordingMetadata& metadata, std::stop_token stop,
                                             const SelfCalibProgressCallback& startup_progress)
        : impl_(std::make_unique<Impl>(o, metadata, stop, startup_progress)) {}
    RigTrackingPipeline::~RigTrackingPipeline() {
        if (impl_)
            impl_->stopPersist();
        if (impl_ && !impl_->depth_rgb_directory.empty()) {
            std::error_code error;
            lfs::core::native_fs::remove_all(impl_->depth_rgb_directory, error);
        }
    }
    std::filesystem::path RigTrackingPipeline::detachDepthRgbDirectory() {
        return std::exchange(impl_->depth_rgb_directory, {});
    }
    void RigTrackingPipeline::setSourceEpoch(Clock::time_point epoch) {
        impl_->source_epoch = epoch;
        impl_->has_source_epoch = true;
        if (impl_->video) {
            impl_->video->setSourceEpoch(
                epoch + std::chrono::duration_cast<Clock::duration>(
                            std::chrono::duration<double>(impl_->active_clip_offset)));
        }
    }
    void RigTrackingPipeline::shiftSourceEpoch(Clock::duration delta) {
        if (impl_->has_source_epoch)
            impl_->source_epoch += delta;
        if (impl_->video)
            impl_->video->shiftSourceEpoch(delta);
    }
    bool RigTrackingPipeline::decodeNext(PreparedRigFrame& prepared) {
        auto& p = *impl_;
        if (p.clip_selection.reachedLimit())
            return false;
        while (true) {
            if (!p.nextReaderPair(prepared.frame, p.clip_selection.local_next_time)) {
                if (!p.clip_selection.advanceToNextClip())
                    return false;
                p.decode_clip_index = p.clip_selection.clip_index;
                p.openClipReader(p.decode_clip_index, p.clip_selection.active_clip_offset);
                p.pair_index_base = p.clip_selection.has_emitted ? (p.last_emitted_pair_index + 1) : 0;
                continue;
            }
            const auto& entry = p.clip_entries[p.decode_clip_index];
            const double local_t = prepared.frame.timestamp;
            const auto step = p.clip_selection.evaluateFrame(local_t);
            if (step.decision == RigFrameDecision::Stop)
                return false;
            if (step.decision == RigFrameDecision::JumpClip) {
                p.decode_clip_index = step.target_clip;
                p.openClipReader(p.decode_clip_index, step.target_clip_offset);
                if (step.seek_local_time > 0.0)
                    p.seekReader(step.seek_local_time);
                p.pair_index_base = p.clip_selection.has_emitted ? (p.last_emitted_pair_index + 1) : 0;
                continue;
            }
            if (step.decision == RigFrameDecision::SeekLocal) {
                p.seekReader(step.seek_local_time);
                continue;
            }
            if (step.decision == RigFrameDecision::Skip)
                continue;

            prepared.frame.source_video_index = static_cast<uint32_t>(p.decode_clip_index);
            prepared.frame.source_frame_index =
                prepared.frame.reader_source_frame_index
                    ? entry.start_frame + *prepared.frame.reader_source_frame_index
                    : SourceFrameClock{entry.start_frame, entry.fps}.at(local_t);
            prepared.frame.source_video_path = entry.path;
            prepared.frame.source_local_timestamp = local_t;
            prepared.frame.timestamp = step.global_time;
            prepared.frame.pair_index = p.pair_index_base + prepared.frame.pair_index;
            p.next_time = prepared.frame.timestamp + 1.0 / p.clip_selection.target_fps - 0.001;
            prepared.starts_new_clip = (p.decode_clip_index != p.tracker_clip_index);
            if (prepared.starts_new_clip) {
                p.tracker_clip_index = p.decode_clip_index;
                p.auto_masker.reset();
            }
            prepared.clip_id = static_cast<uint32_t>(p.decode_clip_index);
            prepared.rig_body_index = entry.body_index;
            prepared.clip_time_offset = p.active_clip_offset;
            prepared.clip_metadata = entry.metadata;
            prepared.completed_counters = p.completed_video_counters;
            prepared.resolved_video_colors = p.resolved_video_colors;
            p.last_emitted_pair_index = prepared.frame.pair_index;
            break;
        }
        // Detect circular fisheye aperture edge across the first several frames per body/lens so a single
        // dark or flared frame 0 never locks an undersized or missing mask for the entire session.
        auto& decode_body = p.bodies[prepared.rig_body_index];
        for (unsigned lens = 0; lens < 2; ++lens) {
            auto& cam = prepared.frame.cameras[lens];
            if (!cam.rgb.is_valid() || cam.rgb.ndim() != 3 || cam.rgb.shape()[2] != 3 ||
                cam.rgb.dtype() != core::DataType::UInt8)
                continue;
            const int mh = static_cast<int>(cam.rgb.shape()[0]);
            const int mw = static_cast<int>(cam.rgb.shape()[1]);
            if (!decode_body.tracking_aperture_masks_built[lens]) {
                constexpr int kMaxApertureProbes = 5;
                ++decode_body.tracking_aperture_mask_probes[lens];
                const auto cpu = cam.rgb.device() == core::Device::CPU ? cam.rgb.contiguous() : cam.rgb.cpu().contiguous();
                const uint8_t* ptr = cpu.ptr<uint8_t>();
                const auto& lcam = decode_body.cameras.cameras[lens];
                const Eigen::Vector2d p0 = lcam.image.forward(lcam.calibration.camera_matrix.block<2, 1>(0, 2));
                const double cx = p0.x();
                const double cy = p0.y();
                if (const auto r_keep = detectPhotometricFisheyeApertureRadius(
                        ptr, mw, mh, cx, cy, /*inset_fraction=*/0.015)) {
                    decode_body.tracking_aperture_r_votes[lens].push_back(*r_keep);
                }
                const auto& votes = decode_body.tracking_aperture_r_votes[lens];
                const bool finalize = (decode_body.tracking_aperture_mask_probes[lens] >= kMaxApertureProbes) ||
                                      votes.size() >= 3;
                if (!votes.empty()) {
                    auto sorted_votes = votes;
                    std::sort(sorted_votes.begin(), sorted_votes.end());
                    // True upper-quartile / upper-median index (for 2 votes picks index 1, not index 0).
                    double r_keep = sorted_votes[std::min(sorted_votes.size() - 1, (sorted_votes.size() * 3u) / 4u)];
                    // Enforce calibrated 90-degree equatorial overlap floor in tracking space too.
                    double r_90_trk = 0.0;
                    int r_90_valid = 0;
                    for (int ai = 0; ai < 32; ++ai) {
                        const double phi = (2.0 * std::numbers::pi * double(ai)) / 32.0;
                        const auto proj90 = rig::project(
                            lcam.calibration, Eigen::Vector3d(std::cos(phi), std::sin(phi), 0.0), lcam.image, false,
                            lcam.inverse_branch);
                        if (proj90 && std::isfinite(proj90->x()) && std::isfinite(proj90->y())) {
                            const double dist = std::hypot(proj90->x() - cx, proj90->y() - cy);
                            if (dist > 16.0) {
                                r_90_trk = std::max(r_90_trk, dist);
                                ++r_90_valid;
                            }
                        }
                    }
                    const double trk_min = double(std::min(mw, mh));
                    const bool skip_unverified = (r_90_valid != 32);
                    if (!skip_unverified) {
                        if (r_90_trk + 2.0 <= 0.495 * trk_min) {
                            r_keep = std::max(r_keep, r_90_trk + 2.0);
                        } else {
                            // Lens equatorial ring exceeds inscribed auto-cap: preserve full equatorial coverage.
                            r_keep = r_90_trk + 2.0;
                        }
                    } else {
                        r_keep = std::hypot(double(mw), double(mh));
                    }
                    const double r2 = r_keep * r_keep;
                    auto mask = core::Tensor::empty_unpinned({size_t(mh), size_t(mw)}, core::DataType::UInt8);
                    uint8_t* dst = mask.ptr<uint8_t>();
                    for (int y = 0; y < mh; ++y) {
                        const double dy = double(y) - cy;
                        uint8_t* row = dst + size_t(y) * size_t(mw);
                        for (int x = 0; x < mw; ++x) {
                            const double dx = double(x) - cx;
                            row[x] = (dx * dx + dy * dy <= r2) ? 255 : 0;
                        }
                    }
                    decode_body.tracking_aperture_masks[lens] = std::move(mask);
                    if (finalize) {
                        LOG_INFO("Rig body {} lens {} tracking aperture mask active ({} votes): center=({:.1f},{:.1f}) r={:.1f}px",
                                 unsigned(prepared.rig_body_index), lens, votes.size(), cx, cy, r_keep);
                    }
                }
                if (finalize) {
                    decode_body.tracking_aperture_masks_built[lens] = true;
                    decode_body.tracking_aperture_r_votes[lens].clear();
                }
            }
            if (decode_body.tracking_aperture_masks[lens].is_valid())
                cam.mask = decode_body.tracking_aperture_masks[lens];
        }
        if ((p.options.capture_masks && p.options.capture_masks->hasExternalMasks()) ||
            p.options.auto_dynamic_mask) {
            for (unsigned lens = 0; lens < 2; ++lens) {
                auto& cam = prepared.frame.cameras[lens];
                if (!cam.rgb.is_valid() || cam.rgb.ndim() < 2)
                    continue;
                const int mh = static_cast<int>(cam.rgb.shape()[0]);
                const int mw = static_cast<int>(cam.rgb.shape()[1]);
                if (p.options.capture_masks && p.options.capture_masks->hasExternalMasksForLens(lens)) {
                    cam.mask = p.options.capture_masks->composeNativeValidMask(
                        lens, prepared.frame.source_frame_index, mw, mh, cam.mask);
                }
                if (p.options.auto_dynamic_mask) {
                    core::Tensor auto_only;
                    cam.mask = p.auto_masker.processFrame(lens, cam.rgb, cam.mask, &auto_only);
                    if (auto_only.is_valid() && auto_only.device() == core::Device::CPU &&
                        auto_only.dtype() == core::DataType::UInt8) {
                        const auto span = std::span<const uint8_t>(auto_only.ptr<uint8_t>(), auto_only.numel());
                        if (std::ranges::find(span, uint8_t{0}) != span.end())
                            cam.auto_dynamic_mask = std::move(auto_only);
                    }
                }
            }
        }
        prepared.timing.decoded_ns = now_ns();
        ++p.prepared_pairs;
        return true;
    }
    namespace {
        template <typename BodyT>
        void extractRigFeaturesAndStereo(const BodyT& body,
                                         const RigVideoFrame& src_frame,
                                         const std::stop_token& stop,
                                         const bool defer_stereo_while_tracking,
                                         PreparedRigFrame& prepared,
                                         FrameTiming& timing,
                                         const bool on_decode_worker) {
            timing.feature_started_ns = now_ns();
            prepared.features = body.frontend->extract(src_frame, stop);
            // Cross-lens stereo matching is only physically meaningful when the two lenses
            // have a non-zero calibrated baseline; concentric rigs reject all stereo pairs.
            // While confidently tracking, skip frontend stereo matching on non-keyframes;
            // SlamEngine computes exact stereo matches lazily inside insertKeyframe().
            const Eigen::Vector3d origin0 = -body.cameras.cameras[0].R_sr.transpose() * body.cameras.cameras[0].t_sr;
            const Eigen::Vector3d origin1 = -body.cameras.cameras[1].R_sr.transpose() * body.cameras.cameras[1].t_sr;
            if (!defer_stereo_while_tracking && body.cameras.single_lens < 0 && (origin0 - origin1).norm() >= 0.10) {
                const auto match_begin = Clock::now();
                prepared.cross_lens_matches = matchRigCrossLensSift(prepared.features);
                timing.cross_lens_match_ms = elapsed(match_begin) * 1000;
                prepared.cross_lens_matches_ready = true;
            } else {
                prepared.cross_lens_matches = {};
                prepared.cross_lens_matches_ready = false;
                timing.cross_lens_match_ms = 0;
            }
            timing.features_ready_ns = now_ns();
            timing.feature_on_decode_worker = on_decode_worker;
            prepared.features_prepared = true;
        }
    } // namespace

    void RigTrackingPipeline::extractFeatures(PreparedRigFrame& prepared) {
        auto& p = *impl_;
        const auto& body = p.bodies[prepared.rig_body_index];
        const bool defer_stereo =
            !prepared.starts_new_clip && p.tracker && p.tracker->isTrackingConfidently();
        extractRigFeaturesAndStereo(body, prepared.frame, p.stop, defer_stereo,
                                    prepared, prepared.timing, /*on_decode_worker=*/true);
    }
    bool RigTrackingPipeline::canSkipEagerFeatures() const noexcept {
        return impl_ && impl_->tracker && impl_->tracker->shouldSkipEagerPrepare();
    }
    void RigTrackingPipeline::releaseDecodeResources() {
        if (!impl_)
            return;
        impl_->stopPersist();
        impl_->video.reset();
        impl_->vi_mcap_reader.reset();
        // Release heavy decoded pixel tensors while preserving final frame metadata
        // (pair_index, timestamp, provenance) for finish()'s forced publishMap().
        for (auto& cam : impl_->frame.cameras) {
            cam.rgb = {};
            cam.mask = {};
            cam.auto_dynamic_mask = {};
            cam.preview_rgb = {};
            cam.highres_luma = {};
        }
        for (auto& body : impl_->bodies)
            body.frontend.reset();
    }
    double RigTrackingPipeline::sourceFrameRate() const noexcept {
        return impl_ ? impl_->source_frame_rate : 0.0;
    }
    double RigTrackingPipeline::durationSeconds() const noexcept {
        return impl_ ? impl_->duration : 0.0;
    }
    bool RigTrackingPipeline::prepareNext(PreparedRigFrame& prepared) {
        if (!decodeNext(prepared))
            return false;
        if (impl_->options.feature_overlap)
            extractFeatures(prepared);
        return true;
    }
    bool RigTrackingPipeline::process(PreparedRigFrame&& prepared, Snapshot& state, FrameTiming& timing) {
        auto& p = *impl_;
        p.frame = std::move(prepared.frame);
        p.active_body_index = prepared.rig_body_index;
        if (p.bodies.size() > 1)
            p.pair_body_index[p.frame.pair_index] = prepared.rig_body_index;
        if (prepared.starts_new_clip) {
            p.tracker->beginNewClip(prepared.clip_id, nullptr, prepared.clip_time_offset,
                                    prepared.clip_metadata.get(), prepared.rig_body_index);
            p.clip_start_pair_indices.insert(p.frame.pair_index);
            p.last_keyframe_time = -1.0;
            p.last_depth_time = -1.0;
        }
        const auto& body = p.activeBody();
        timing = prepared.timing;
        state.lens_count = 2;
        state.packed_fisheye = p.options.packed_fisheye;
        state.duration = p.duration;
        state.timestamp = p.frame.timestamp;
        state.active_video_index = p.frame.source_video_index;
        state.video_count = p.clip_entries.size();
        if (state.source_video_paths.size() != p.clip_entries.size()) {
            state.source_video_paths.clear();
            state.source_video_paths.reserve(p.clip_entries.size());
            for (const auto& entry : p.clip_entries)
                state.source_video_paths.push_back(entry.path);
        }
        state.calibration_source = p.calibration_source;
        state.operator_mask_status = p.operator_status;
        state.jpeg_ms = 0;
        if (p.options.depth_weights.empty())
            state.depth_message = "Surface reconstruction disabled";
        state.image_width = body.cameras.processing_width_per_camera;
        state.image_height = body.cameras.processing_height_per_camera;
        state.source_video_path = !p.frame.source_video_path.empty() ? p.frame.source_video_path : p.options.video;
        state.source_color_matrix = p.options.color_matrix;
        const unsigned primary_lens = body.primaryLens();
        state.source_image_width = body.source_width[primary_lens];
        state.source_image_height = body.source_height[primary_lens];
        state.fisheye = true;
        const auto primary = cameraSample({}, body.cameras.cameras[primary_lens], primary_lens, 0);
        state.fx = primary.fx;
        state.fy = primary.fy;
        state.cx = primary.cx;
        state.cy = primary.cy;
        const auto& primary_native = body.native_colmap[primary_lens];
        if (primary_native.model_id == 5 && primary_native.params.size() >= 8) {
            state.radial_distortion = {
                primary_native.params[4], primary_native.params[5],
                primary_native.params[6], primary_native.params[7]};
            state.tangential_distortion = {0.0, 0.0};
        } else if (primary_native.model_id == 10 && primary_native.params.size() >= 10) {
            state.radial_distortion = {
                primary_native.params[4], primary_native.params[5],
                primary_native.params[8], primary_native.params[9]};
            state.tangential_distortion = {primary_native.params[6], primary_native.params[7]};
        } else if (body.cameras.cameras[primary_lens].calibration.model == rig::LensModel::ThetaPolynomial4) {
            state.radial_distortion = body.cameras.cameras[primary_lens].calibration.theta_polynomial;
            state.tangential_distortion = {0.0, 0.0};
        }
        const auto processing_begin = Clock::now();
        const std::array<core::Tensor, 2> klt_lens_rgb{
            p.frame.cameras[0].rgb,
            p.frame.cameras[1].rgb,
        };
        const std::array<core::Tensor, 2> klt_lens_masks{
            p.frame.cameras[0].mask,
            p.frame.cameras[1].mask,
        };
        double klt_ms = 0.0;
        bool used_klt = false;
        if (!prepared.features_prepared && !prepared.starts_new_clip && p.tracker) {
            timing.tracking_started_ns = now_ns();
            used_klt = p.tracker->tryProcessRigKlt(
                p.frame.pair_index, p.frame.timestamp, klt_lens_rgb, klt_lens_masks,
                state, p.tracked, &klt_ms);
        }
        if (!used_klt) {
            if (!prepared.features_prepared) {
                const bool defer_stereo =
                    !prepared.starts_new_clip && p.tracker && p.tracker->isTrackingConfidently();
                extractRigFeaturesAndStereo(body, p.frame, p.stop, defer_stereo,
                                            prepared, timing, /*on_decode_worker=*/false);
            }
            const auto& features = prepared.features;
            const auto tracking_begin = Clock::now();
            timing.tracking_started_ns = now_ns();
            const std::array<core::Tensor, 2> sky_lens_rgb{
                p.frame.cameras[0].preview_rgb.is_valid() ? p.frame.cameras[0].preview_rgb : p.frame.cameras[0].rgb,
                p.frame.cameras[1].preview_rgb.is_valid() ? p.frame.cameras[1].preview_rgb : p.frame.cameras[1].rgb,
            };
            p.tracked = p.tracker->process(
                features, state, prepared.cross_lens_matches_ready ? &prepared.cross_lens_matches : nullptr,
                &sky_lens_rgb, &klt_lens_rgb);
            state.tracking_ms = elapsed(tracking_begin) * 1000;
            state.feature_ms = features.total_seconds * 1000 + timing.cross_lens_match_ms + klt_ms;
            state.features = features.lenses[0].keypoints.size() + features.lenses[1].keypoints.size();
            state.masked_keypoints_rejected +=
                features.lenses[0].masked_keypoints_rejected + features.lenses[1].masked_keypoints_rejected;
        } else {
            state.features = state.local_landmarks_considered;
        }
        const auto& features = prepared.features;
        ++state.frames;
        state.inliers = p.tracked.inliers;
        state.state = !p.tracked.initialized ? "Initializing rig" : p.tracked.lost ? "Lost"
                                                                                   : "Tracking";
        state.message = p.clip_entries.size() > 1
                            ? std::format("Video {}/{}: {}", p.frame.source_video_index + 1,
                                          p.clip_entries.size(), p.tracked.reason)
                            : p.tracked.reason;
        if (p.tracked.initialized && !p.tracked.lost)
            ++state.tracked_frames;
        else if (p.tracked.initialized)
            ++state.lost_frames;
        const auto publish_begin = Clock::now();
        const bool publish_snapshot = p.publishMap(state, false, &timing);
        state.publish_ms = elapsed(publish_begin) * 1000;
        state.decode_ms = state.conversion_ms = 0;
        VideoCounterTotals total_counters = prepared.completed_counters;
        state.hardware_decode = true;
        state.decoder_fallback = false;
        if (prepared.resolved_video_colors)
            state.resolved_video_colors = prepared.resolved_video_colors;
        const bool encode_preview = p.options.render_live_preview && publish_snapshot &&
                                    (p.last_preview == Clock::time_point{} || elapsed(p.last_preview) >= Impl::preview_publish_interval);
        const auto preview_begin = Clock::now();
        for (unsigned lens = 0; lens < 2; ++lens) {
            const auto& frame = p.frame.cameras[lens];
            state.source_pts[lens] = frame.source_pts;
            state.decode_ms += frame.decode_seconds * 1000;
            state.conversion_ms += frame.convert_seconds * 1000;
            total_counters.absorb(frame.counters);
            state.hardware_decode = state.hardware_decode && frame.counters.hardware_active;
            state.decoder_fallback = state.decoder_fallback || frame.counters.cpu_fallback;
            if (p.options.render_live_preview && p.tracker && frame.preview_rgb.is_valid())
                p.tracker->cacheRigPreview(state.timestamp, lens, frame.preview_rgb);
            if (!encode_preview)
                continue;
            std::vector<DisplayPoint> display;
            const auto match_input = p.tracker ? p.tracker->matchPreviewInput(lens) : MatchPreviewInput{};
            if (!features.lenses[lens].observations.empty()) {
                for (const auto& observation : features.lenses[lens].observations)
                    if (observation.calibration_valid)
                        display.push_back({{observation.pixel.x(), observation.pixel.y()}, false});
            } else {
                display.reserve(match_input.matches.size());
                for (const auto& m : match_input.matches)
                    display.push_back({m.curr_pixel, true});
            }
            if (state.lens_features.size() < 2)
                state.lens_features.assign(2, 0);
            state.lens_features[lens] = display.size();
            core::Tensor auto_overlay;
            if (p.operator_mask_computed_internally && p.options.capture_masks &&
                frame.preview_rgb.is_valid() && frame.preview_rgb.ndim() == 3) {
                auto_overlay = p.options.capture_masks->renderAutomaticMask(
                    lens, p.frame.source_frame_index,
                    int(frame.preview_rgb.shape()[1]), int(frame.preview_rgb.shape()[0]));
            }
            auto preview = renderLiveFlowPreview(
                frame.preview_rgb, display, match_input, state,
                auto_overlay.is_valid() ? &auto_overlay : nullptr);
            auto ref_preview = match_input.ref_rgb.is_valid()
                                   ? renderRefPreview(match_input.ref_rgb, state)
                                   : renderRefPreview(frame.preview_rgb, state);
            const uint8_t src_lens =
                prepared.clip_id < p.clip_entries.size()
                    ? static_cast<uint8_t>(p.clip_entries[prepared.clip_id].track_indices[lens])
                    : static_cast<uint8_t>(lens);
            if (lens == 0) {
                state.preview = std::move(preview);
                if (state.preview.is_valid()) {
                    ++state.preview_revision_left;
                    state.preview_source_frame_left = p.frame.source_frame_index;
                    state.has_preview_source_frame_left = true;
                    state.preview_source_lens_left = src_lens;
                }
                state.preview_ref = std::move(ref_preview);
                if (state.preview_ref.is_valid())
                    ++state.preview_ref_revision_left;
            } else {
                state.preview_right = std::move(preview);
                if (state.preview_right.is_valid()) {
                    ++state.preview_revision_right;
                    state.preview_source_frame_right = p.frame.source_frame_index;
                    state.has_preview_source_frame_right = true;
                    state.preview_source_lens_right = src_lens;
                }
                state.preview_ref_right = std::move(ref_preview);
                if (state.preview_ref_right.is_valid())
                    ++state.preview_ref_revision_right;
            }
        }
        state.decoded_source_frames = total_counters.decoded_frames;
        state.hardware_frames = total_counters.hardware_frames;
        state.software_frames = total_counters.cpu_frames;
        state.color_converted_frames = total_counters.color_converted_frames;
        state.hw_to_cpu_transfers = total_counters.hw_to_cpu_transfers;
        state.hdr_tonemap_init_seconds = total_counters.hdr_tonemap_init_seconds;
        state.hdr_tonemap_seconds = total_counters.hdr_tonemap_seconds;
        state.hdr_tonemap_readback_seconds = total_counters.hdr_tonemap_readback_seconds;
        state.color_conversion_backend = total_counters.color_conversion_backend;
        const double preview_ms = encode_preview ? elapsed(preview_begin) * 1000 : 0;
        if (encode_preview)
            p.last_preview = Clock::now();
        const auto jpeg_stats_begin = Clock::now();
        if (publish_snapshot)
            p.updateJpegStats(state);
        timing.rig_jpeg_stats_ms = elapsed(jpeg_stats_begin) * 1000;
        state.pair_skew_ns = p.frame.pair_skew_ns;
        timing.foreground_ms = elapsed(processing_begin) * 1000;
        state.processing_ms = timing.foreground_ms + (timing.feature_on_decode_worker ? state.feature_ms : 0);
        timing.frame = state.frames;
        timing.source_timestamp = state.timestamp;
        timing.decode_ms = state.decode_ms;
        timing.conversion_ms = state.conversion_ms;
        timing.decoded_source_frames = state.decoded_source_frames;
        timing.video_preview_ms = (p.frame.cameras[0].preview_seconds + p.frame.cameras[1].preview_seconds) * 1000;
        timing.feature_ms = state.feature_ms;
        timing.tracking_ms = state.tracking_ms;
        timing.map_lock_wait_ms = state.map_lock_wait_ms;
        timing.track_lock_hold_ms = state.track_lock_hold_ms;
        timing.motion_track_ms = state.motion_track_ms;
        timing.inertial_recovery_ms = state.inertial_recovery_ms;
        timing.relocalization_ms = state.relocalization_ms;
        timing.inertial_recovery_interval = state.inertial_recovery_interval;
        timing.inertial_recovery_attempted = state.inertial_recovery_attempted;
        timing.inertial_recovery_succeeded = state.inertial_recovery_succeeded;
        timing.relocalization_candidates = state.relocalization_candidates;
        timing.bow_track_ms = state.bow_track_ms;
        timing.robust_track_ms = state.robust_track_ms;
        timing.local_map_search_ms = state.local_map_search_ms;
        timing.pose_optimize_ms = state.pose_optimize_ms;
        timing.update_last_frame_ms = state.update_last_frame_ms;
        timing.backend_inliers = state.backend_inliers;
        timing.local_landmarks_considered = state.local_landmarks_considered;
        timing.bounded_visible_landmarks = state.bounded_visible_landmarks;
        timing.full_visible_landmarks = state.full_visible_landmarks;
        timing.bounded_support_ratio = state.bounded_support_ratio;
        timing.bounded_spatial_ratio = state.bounded_spatial_ratio;
        timing.bounded_association_used = state.bounded_association_used;
        timing.association_fell_back = state.association_fell_back;
        timing.publish_ms = state.publish_ms;
        timing.jpeg_ms = state.jpeg_ms;
        timing.preview_ms = preview_ms;
        timing.processing_ms = state.processing_ms;
        timing.features = state.features;
        timing.inliers = state.inliers;
        timing.hardware = state.hardware_decode;
        timing.tracked = p.tracked.initialized && !p.tracked.lost;
        timing.map_version = state.map_version;
        return publish_snapshot;
    }
    void RigTrackingPipeline::refreshMap(Snapshot& state) {
        impl_->publishMap(state, true);
    }
    void RigTrackingPipeline::finish(Snapshot& state, const std::function<void()>& publish) {
        impl_->stopPersist();
        std::vector<rig::RigFrontendOptions> committed_cameras_backup;
        committed_cameras_backup.reserve(impl_->bodies.size());
        for (const auto& body : impl_->bodies)
            committed_cameras_backup.push_back(body.cameras);
        auto rig_options_equal = [](const rig::RigFrontendOptions& a, const rig::RigFrontendOptions& b) -> bool {
            for (unsigned s = 0; s < 2; ++s) {
                const auto& ca = a.cameras[s];
                const auto& cb = b.cameras[s];
                if (ca.calibration.camera_matrix != cb.calibration.camera_matrix ||
                    ca.calibration.theta_polynomial != cb.calibration.theta_polynomial ||
                    ca.calibration.theta_polynomial5 != cb.calibration.theta_polynomial5 ||
                    ca.calibration.theta_tangential != cb.calibration.theta_tangential ||
                    ca.calibration.theta_max != cb.calibration.theta_max ||
                    ca.R_sr != cb.R_sr ||
                    ca.t_sr != cb.t_sr) {
                    return false;
                }
            }
            return true;
        };

        // Stage candidate calibrations and reports without mutating live body.cameras or
        // body.self_calib_report until tracker->finish() commits atomically (Astra P1.7c).
        std::vector<std::vector<std::pair<rig::RigFrontendOptions, RigSelfCalibrationReport>>> staged_history(
            impl_->bodies.size());

        const auto refine_cb = [&](engine::SlamMap& map, engine::CameraModel& cam) -> bool {
            bool any_changed = false;
            std::vector<rig::RigFrontendOptions> candidate_cams;
            candidate_cams.reserve(impl_->bodies.size());
            std::vector<RigSelfCalibrationReport> candidate_reports;
            candidate_reports.reserve(impl_->bodies.size());
            for (size_t b = 0; b < impl_->bodies.size(); ++b) {
                const auto& body = impl_->bodies[b];
                const auto& pol = body.calibration_policy;
                rig::RigFrontendOptions working_cams =
                    (b < cam.rigBodyCount()) ? cam.rigBodyOptions(b) : body.cameras;
                RigSelfCalibrationReport working_report = body.self_calib_report;
                if (pol.provenance == RigCalibrationProvenance::LidarCalibrated ||
                    (!pol.allow_intrinsics && !pol.allow_extrinsic_rotation && !pol.allow_extrinsic_translation)) {
                    candidate_cams.push_back(std::move(working_cams));
                    candidate_reports.push_back(std::move(working_report));
                    continue;
                }
                if (!refineRigCalibrationFromSlamMap(map, working_cams, pol.allow_intrinsics,
                                                     &working_report, impl_->stop,
                                                     pol.use_factory_priors, static_cast<uint8_t>(b), &pol)) {
                    candidate_cams.push_back(std::move(working_cams));
                    candidate_reports.push_back(std::move(working_report));
                    continue;
                }
                any_changed = true;
                candidate_cams.push_back(std::move(working_cams));
                candidate_reports.push_back(std::move(working_report));
            }
            if (!any_changed)
                return false;
            for (size_t b = 0; b < impl_->bodies.size(); ++b)
                staged_history[b].emplace_back(candidate_cams[b], candidate_reports[b]);
            cam = engine::CameraModel::fromRigBodies(candidate_cams);
            return true;
        };
        impl_->tracker->finish(
            state,
            [&] {
                if (publish)
                    publish();
            },
            refine_cb);
        // Atomically publish ONLY the camera model committed by engine->finish() (matching full
        // intrinsics + extrinsics), eliminating any partial intrinsic-only leakage or stale rig state
        // when transactional settling BA rolls back a candidate calibration.
        const auto committed_engine_cam = impl_->tracker->cameraModel();
        for (size_t b = 0; b < impl_->bodies.size(); ++b) {
            auto& body = impl_->bodies[b];
            if (committed_engine_cam.isRig() && b < committed_engine_cam.rigBodyCount()) {
                const auto& committed_body = committed_engine_cam.rigBodyOptions(b);
                body.cameras = committed_body;
                for (auto it = staged_history[b].rbegin(); it != staged_history[b].rend(); ++it) {
                    if (rig_options_equal(committed_body, it->first)) {
                        body.self_calib_report = it->second;
                        break;
                    }
                }
            }
        }
        // Commit depth projector, native COLMAP calibration, and refined rig JSON only after
        // tracker->finish() transactional settling BA completes cleanly.
        for (size_t b = 0; b < impl_->bodies.size(); ++b) {
            auto& body = impl_->bodies[b];
            const bool changed =
                b < committed_cameras_backup.size() && !rig_options_equal(body.cameras, committed_cameras_backup[b]);
            if (!changed)
                continue;
            if (body.depth_projector) {
                body.depth_projector =
                    std::make_unique<RigDepthProjector>(body.cameras, impl_->options.rig_face_size);
            }
            if (!body.self_calib_report.written_rig_json.empty()) {
                try {
                    writeSelfCalibratedRigJson(body.self_calib_report.written_rig_json,
                                               body.cameras, body.self_calib_report);
                } catch (const std::exception& e) {
                    LOG_WARN("Failed to update refined self-calibrated rig JSON: {}", e.what());
                }
            }
        }
        impl_->refreshNativeCalibration();
        if (state.frames)
            impl_->publishMap(state, true);
        if (impl_->primary_vi_mcap && !impl_->options.trajectory_output_dir.empty()) {
            const auto& vi = *impl_->primary_vi_mcap;
            std::vector<ViKeyframePose> kfs;
            auto append_slam_pose = [&](const Tracker::SlamKeyframePose& sp) {
                uint64_t ts_ns = vi.start_time_ns + uint64_t(std::max<long long>(0LL, std::llround(sp.timestamp * 1e9)));
                if (sp.pair_index < vi.pairs.size())
                    ts_ns = vi.pairs[sp.pair_index].cam0_ts_ns;
                const Eigen::Matrix3d R_wc = sp.R_cw.transpose();
                const Eigen::Vector3d p_wc = -(R_wc * sp.t_cw);
                ViKeyframePose kf;
                kf.timestamp_ns = ts_ns;
                kf.p_w_c0 = {p_wc.x(), p_wc.y(), p_wc.z()};
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c)
                        kf.R_w_c0[size_t(3 * r + c)] = R_wc(r, c);
                }
                kfs.push_back(kf);
            };
            // Read ALL Global-BA-optimized active SLAM keyframes directly from the SLAM map
            // (never throttled by display-keyframe decimation and free of stale periodic frames).
            const auto active_kfs = impl_->tracker->slamKeyframePoses();
            const auto tracked_traj = impl_->tracker->trackedTrajectoryPoses();
            kfs.reserve(active_kfs.size() + 8);
            for (const auto& sp : active_kfs)
                append_slam_pose(sp);
            if (!tracked_traj.empty()) {
                if (kfs.size() < 10) {
                    kfs.clear();
                    for (const auto& sp : tracked_traj)
                        append_slam_pose(sp);
                } else {
                    const double first_kf_t = active_kfs.front().timestamp;
                    const double last_kf_t = active_kfs.back().timestamp;
                    if (tracked_traj.front().timestamp < first_kf_t - 0.05)
                        append_slam_pose(tracked_traj.front());
                    double last_tail_t = last_kf_t;
                    for (const auto& sp : tracked_traj) {
                        if (sp.timestamp > last_tail_t + 0.25) {
                            append_slam_pose(sp);
                            last_tail_t = sp.timestamp;
                        }
                    }
                    if (tracked_traj.back().timestamp > last_tail_t + 0.05)
                        append_slam_pose(tracked_traj.back());
                }
            }
            std::sort(kfs.begin(), kfs.end(),
                      [](const ViKeyframePose& a, const ViKeyframePose& b) { return a.timestamp_ns < b.timestamp_ns; });
            kfs.erase(std::unique(kfs.begin(), kfs.end(),
                                  [](const ViKeyframePose& a, const ViKeyframePose& b) {
                                      return a.timestamp_ns == b.timestamp_ns;
                                  }),
                      kfs.end());

            if (kfs.size() >= 10 && !vi.imu.empty() && vi.cameras[0].has_extrinsics) {
                ViMetricAlignOptions align_opts;
                align_opts.refine_timeshift = true;
                const auto vi_align = alignVisualInertialMetric(
                    kfs, vi.imu, vi.cameras[0].R_cam_imu, vi.cameras[0].t_cam_imu, align_opts);
                if (vi_align.valid) {
                    const auto slam_poses = bridgeTrajectoryImu(
                        kfs, vi_align, vi.imu, vi.cameras[0].R_cam_imu, vi.cameras[0].t_cam_imu,
                        vi.all_cam0_timestamps_ns);
                    const auto traj_path = impl_->options.trajectory_output_dir / "trajectory.txt";
                    writeTumTrajectory(traj_path, slam_poses);
                    LOG_INFO("VI metric alignment: scale={:.6f} m/unit, shift={:+.3f} ms, gyro_med={:.3f} deg, "
                             "pos_rms={:.3f} m, vel_rms={:.3f} m/s, ba=[{:.4f},{:.4f},{:.4f}], trajectory={} poses",
                             vi_align.metres_per_unit, vi_align.timeshift_cam_imu_s * 1e3,
                             vi_align.gyro_median_error_deg, vi_align.pos_residual_rms_m,
                             vi_align.vel_residual_rms_mps, vi_align.accel_bias_mps2[0],
                             vi_align.accel_bias_mps2[1], vi_align.accel_bias_mps2[2], slam_poses.size());

                    if (!impl_->options.floorplan_path.empty() && vi.floorplan_init_pose.has_value()) {
                        const auto& pts = impl_->sparse_points.points();
                        std::vector<std::array<double, 3>> lms_zup;
                        std::vector<std::array<double, 2>> lm_view_dirs_zup;
                        std::vector<int> lm_tracks;
                        lms_zup.reserve(pts.size());
                        lm_view_dirs_zup.reserve(pts.size());
                        lm_tracks.reserve(pts.size());
                        const auto& Rz = vi_align.R_zup_world;
                        const double sc = vi_align.metres_per_unit;
                        for (const auto& pt : pts) {
                            const double px = sc * pt.position.x();
                            const double py = sc * pt.position.y();
                            const double pz = sc * pt.position.z();
                            lms_zup.push_back({
                                Rz[0] * px + Rz[1] * py + Rz[2] * pz,
                                Rz[3] * px + Rz[4] * py + Rz[5] * pz,
                                Rz[6] * px + Rz[7] * py + Rz[8] * pz,
                            });
                            const double nx = double(pt.normal[0]);
                            const double ny = double(pt.normal[1]);
                            const double nz = double(pt.normal[2]);
                            lm_view_dirs_zup.push_back({
                                Rz[0] * nx + Rz[1] * ny + Rz[2] * nz,
                                Rz[3] * nx + Rz[4] * ny + Rz[5] * nz,
                            });
                            lm_tracks.push_back(int(pt.track_length));
                        }
                        FloorplanLocalizationOptions fp_opts;
                        fp_opts.resolution_m_per_px = impl_->options.floorplan_resolution;
                        const auto fp_res = localizeToFloorplan(
                            impl_->options.floorplan_path, slam_poses, lms_zup, lm_tracks,
                            *vi.floorplan_init_pose, fp_opts, lm_view_dirs_zup);
                        if (fp_res.valid) {
                            writeTumTrajectory(impl_->options.trajectory_output_dir / "trajectory_floorplan.txt",
                                               fp_res.localized_poses);
                            LOG_INFO("Floorplan localization: {} wall cells ({} surfels), wall_med {:.3f} -> {:.3f} m, "
                                     "init_shift={:.3f} m, scale={:.5f}, standoff={:.3f} m, poses={}",
                                     fp_res.wall_cells_used, fp_res.surfels_used, fp_res.initial_wall_median_m,
                                     fp_res.final_wall_median_m, fp_res.init_pose_shift_m,
                                     fp_res.scale, fp_res.wall_standoff_m, fp_res.localized_poses.size());
                        }
                    }
                } else {
                    LOG_WARN("VI metric alignment failed ({} keyframes, {} IMU samples)", kfs.size(), vi.imu.size());
                }
            }
        }
        impl_->updateJpegStats(state);
        if (publish)
            publish();
    }
} // namespace lfs::slam
