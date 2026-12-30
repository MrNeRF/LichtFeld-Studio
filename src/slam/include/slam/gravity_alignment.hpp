/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <numbers>
#include <slam/display_orientation.hpp>
#include <string>
#include <vector>

namespace lfs::slam {
    enum class GravitySource : uint8_t {
        None = 0,
        Imu = 1,
        VisualTrajectory = 2,
        VisualNormals = 3,
        Gps = 4,
        FlightHeight = 5,
    };
    inline const char* gravitySourceName(GravitySource source) {
        switch (source) {
        case GravitySource::None: return "none";
        case GravitySource::Imu: return "imu";
        case GravitySource::VisualTrajectory: return "visual_trajectory";
        case GravitySource::VisualNormals: return "visual_normals";
        case GravitySource::Gps: return "gps";
        case GravitySource::FlightHeight: return "flight_height";
        }
        return "none";
    }
    struct GravityAlignment {
        glm::dmat3 rotation{1}; // Raw map -> leveled dataset. Never a viewer conversion.
        glm::dvec3 down_map{0};
        size_t samples = 0;
        double median_degrees = 0, p95_degrees = 0;
        bool available = false;
        bool stabilized_imu = false;
        GravitySource source = GravitySource::None;
        std::string status = "No usable gravity samples";
    };
    inline bool gravityDirectionValid(const glm::dvec3& v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) &&
               std::isfinite(glm::length(v)) && glm::length(v) > 0;
    }
    // atan2 avoids loss of precision near both parallel and antiparallel directions.
    inline glm::dmat3 gravityShortestArc(glm::dvec3 down) {
        if (!gravityDirectionValid(down))
            return glm::dmat3(1);
        down = glm::normalize(down);
        const glm::dvec3 target(0, 1, 0);
        const auto axis = glm::cross(down, target);
        const double sine = glm::length(axis), cosine = glm::dot(down, target);
        if (sine > 0)
            return glm::mat3_cast(glm::angleAxis(std::atan2(sine, cosine), axis / sine));
        // Exactly antipodal: heading is undefined. Choose the deterministic X axis.
        return cosine < 0 ? glm::mat3_cast(glm::angleAxis(std::numbers::pi, glm::dvec3(1, 0, 0))) : glm::dmat3(1);
    }
    inline double gravityQuantile(std::vector<double> values, double fraction) {
        std::sort(values.begin(), values.end());
        const double index = fraction * double(values.size() - 1);
        const size_t lo = size_t(index), hi = std::min(lo + 1, values.size() - 1);
        return values[lo] + (index - double(lo)) * (values[hi] - values[lo]);
    }
    inline GravityAlignment estimateGravity(const std::vector<glm::dvec3>& directions) {
        GravityAlignment result;
        std::vector<glm::dvec3> unit;
        std::vector<double> components[3];
        for (const auto& direction : directions) {
            if (!gravityDirectionValid(direction))
                continue;
            const auto v = glm::normalize(direction);
            unit.push_back(v);
            for (int j = 0; j < 3; ++j)
                components[j].push_back(v[j]);
        }
        result.samples = unit.size();
        if (unit.empty())
            return result;
        glm::dvec3 median;
        for (int j = 0; j < 3; ++j)
            median[j] = gravityQuantile(std::move(components[j]), .5);
        if (!gravityDirectionValid(median)) {
            result.status = "Gravity directions cancel; alignment unavailable";
            return result;
        }
        result.down_map = glm::normalize(median);
        std::vector<double> angles;
        for (const auto& v : unit)
            angles.push_back(std::atan2(glm::length(glm::cross(v, result.down_map)), glm::dot(v, result.down_map)) * 180 / std::numbers::pi);
        result.median_degrees = gravityQuantile(angles, .5);
        result.p95_degrees = gravityQuantile(std::move(angles), .95);
        result.rotation = gravityShortestArc(result.down_map);
        result.available = true;
        result.source = GravitySource::Imu;
        result.status = "Gravity estimate available";
        return result;
    }

    namespace detail {
        inline glm::dvec3 displayDownForPose(const auto& pose, int display_rotation) {
            if constexpr (requires { pose.source_display_rotation; }) {
                if (pose.source_display_rotation >= 0)
                    display_rotation = pose.source_display_rotation;
            }
            return DisplayOrientation(display_rotation).displayDownInCamera();
        }

        // Exact 3x3 symmetric Jacobi eigensolver returning eigenvalues sorted ascending
        // and corresponding unit eigenvectors in columns of V.
        inline void symmetricEigen3x3(double A[3][3], double evals[3], double evecs[3][3]) {
            double M[3][3];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    M[r][c] = A[r][c];
                    evecs[r][c] = (r == c) ? 1.0 : 0.0;
                }
            for (int sweep = 0; sweep < 24; ++sweep) {
                int p = 0, q = 1;
                double max_off = std::abs(M[0][1]);
                if (std::abs(M[0][2]) > max_off) {
                    max_off = std::abs(M[0][2]);
                    p = 0;
                    q = 2;
                }
                if (std::abs(M[1][2]) > max_off) {
                    max_off = std::abs(M[1][2]);
                    p = 1;
                    q = 2;
                }
                if (max_off < 1e-14)
                    break;
                const double diff = M[q][q] - M[p][p];
                const double mpq = M[p][q];
                double t = 0.0;
                if (std::abs(mpq) < 1e-30 * std::abs(diff)) {
                    t = mpq / diff;
                } else {
                    const double phi = 0.5 * diff / mpq;
                    t = 1.0 / (std::abs(phi) + std::sqrt(phi * phi + 1.0));
                    if (phi < 0.0)
                        t = -t;
                }
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                const double tau = s / (1.0 + c);
                M[p][p] -= t * mpq;
                M[q][q] += t * mpq;
                M[p][q] = M[q][p] = 0.0;
                for (int k = 0; k < 3; ++k) {
                    if (k == p || k == q)
                        continue;
                    const double mkp = M[k][p];
                    const double mkq = M[k][q];
                    M[k][p] = M[p][k] = mkp - s * (mkq + tau * mkp);
                    M[k][q] = M[q][k] = mkq + s * (mkp - tau * mkq);
                }
                for (int k = 0; k < 3; ++k) {
                    const double vkp = evecs[k][p];
                    const double vkq = evecs[k][q];
                    evecs[k][p] = vkp - s * (vkq + tau * vkp);
                    evecs[k][q] = vkq + s * (vkp - tau * vkq);
                }
            }
            std::array<int, 3> order{0, 1, 2};
            std::sort(order.begin(), order.end(), [&](int a, int b) { return M[a][a] < M[b][b]; });
            double sorted_v[3][3];
            for (int i = 0; i < 3; ++i) {
                evals[i] = M[order[i]][order[i]];
                for (int r = 0; r < 3; ++r)
                    sorted_v[r][i] = evecs[r][order[i]];
            }
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    evecs[r][c] = sorted_v[r][c];
        }
    } // namespace detail

    // General visual upright leveling fallback for captures without verified IMU accelerometer data.
    // Estimates physical down (+Y target in OpenCV/COLMAP dataset coordinates) from dense surface
    // normals (horizontal floors/ground/ceilings + orthogonal vertical walls) with trajectory-plane
    // and camera-down sign disambiguation. Never overrides a verified IMU gravity estimate.
    inline GravityAlignment estimateVisualGravity(const std::vector<glm::dvec3>& camera_centers,
                                                  const std::vector<glm::dvec3>& camera_downs,
                                                  const float* surface_normals = nullptr,
                                                  size_t normal_count = 0) {
        GravityAlignment result;

        // 1. Camera-down hemisphere cue (mean unit +Y camera axis in raw map coordinates).
        glm::dvec3 cam_down_sum(0.0);
        std::vector<glm::dvec3> valid_downs;
        valid_downs.reserve(camera_downs.size());
        for (const auto& d : camera_downs) {
            if (!gravityDirectionValid(d))
                continue;
            const auto u = glm::normalize(d);
            cam_down_sum += u;
            valid_downs.push_back(u);
        }
        const bool have_cam_down = gravityDirectionValid(cam_down_sum) && !valid_downs.empty();
        const glm::dvec3 cam_down_prior = have_cam_down ? glm::normalize(cam_down_sum) : glm::dvec3(0.0, 1.0, 0.0);

        // 2. Trajectory plane normal cue (smallest principal axis when trajectory is predominantly planar).
        bool have_traj_plane = false;
        glm::dvec3 traj_down(0.0);
        if (camera_centers.size() >= 10) {
            glm::dvec3 mean(0.0);
            size_t valid_c = 0;
            for (const auto& c : camera_centers) {
                if (std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z)) {
                    mean += c;
                    ++valid_c;
                }
            }
            if (valid_c >= 10) {
                mean /= double(valid_c);
                double cov[3][3] = {};
                for (const auto& c : camera_centers) {
                    if (!std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z))
                        continue;
                    const glm::dvec3 d = c - mean;
                    for (int r = 0; r < 3; ++r)
                        for (int k = 0; k < 3; ++k)
                            cov[r][k] += d[r] * d[k];
                }
                double evals[3]{}, evecs[3][3]{};
                detail::symmetricEigen3x3(cov, evals, evecs);
                if (evals[1] > 1e-4 && evals[0] >= 0.0 && evals[0] / evals[1] < 0.15) {
                    glm::dvec3 v0(evecs[0][0], evecs[1][0], evecs[2][0]);
                    if (gravityDirectionValid(v0)) {
                        v0 = glm::normalize(v0);
                        if (glm::dot(v0, cam_down_prior) < 0.0)
                            v0 = -v0;
                        // Only trust trajectory plane when consistent with camera-down hemisphere (< 65 deg).
                        if (!have_cam_down || glm::dot(v0, cam_down_prior) >= 0.42) {
                            traj_down = v0;
                            have_traj_plane = true;
                        }
                    }
                }
            }
        }

        // 3. Dense surface normal architectural vertical estimation (floors/ceilings || +-g, walls _|_ g).
        if (surface_normals && normal_count >= 500) {
            constexpr size_t kMaxSamples = 16384;
            const size_t stride = std::max<size_t>(1, normal_count / kMaxSamples);
            std::vector<glm::dvec3> normals;
            normals.reserve(std::min(normal_count, kMaxSamples));
            for (size_t i = 0; i < normal_count; i += stride) {
                const glm::dvec3 n(surface_normals[3 * i], surface_normals[3 * i + 1], surface_normals[3 * i + 2]);
                const double len = glm::length(n);
                if (std::isfinite(len) && len > 0.1)
                    normals.push_back(n / len);
            }

            if (normals.size() >= 300) {
                // Coarse Fibonacci hemisphere search within 75 deg of camera-down prior (avoids wall-axis confusion).
                constexpr int kFibonacciTotal = 2048;
                const double golden_angle = std::numbers::pi * (3.0 - std::sqrt(5.0));
                constexpr double kSinHCoarse = 0.20791169; // sin(12 deg)
                constexpr double kSinVCoarse = 0.17364818; // sin(10 deg)
                constexpr double kInvH2 = 1.0 / (kSinHCoarse * kSinHCoarse);
                constexpr double kInvV2 = 1.0 / (kSinVCoarse * kSinVCoarse);

                double best_score = -1.0;
                glm::dvec3 best_u = cam_down_prior;
                for (int k = 0; k < kFibonacciTotal; ++k) {
                    const double y = 1.0 - (2.0 * double(k) + 1.0) / double(kFibonacciTotal);
                    const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
                    const double phi = golden_angle * double(k);
                    const glm::dvec3 u(std::cos(phi) * r, y, std::sin(phi) * r);
                    const double dp = glm::dot(u, cam_down_prior);
                    if (have_cam_down && dp < 0.25)
                        continue;

                    double score = 0.0;
                    for (const auto& n : normals) {
                        const double c = glm::dot(n, u);
                        const double c2 = c * c;
                        const double s2 = std::max(0.0, 1.0 - c2);
                        if (s2 < kSinHCoarse * kSinHCoarse) {
                            const double t = 1.0 - s2 * kInvH2;
                            score += 2.0 * t * t;
                        } else if (c2 < kSinVCoarse * kSinVCoarse) {
                            const double t = 1.0 - c2 * kInvV2;
                            score += t * t;
                        }
                    }
                    score /= double(normals.size());
                    // Gentle tie-breaker only (never overrides real architectural surfaces).
                    if (have_cam_down)
                        score += 0.015 * dp;
                    if (have_traj_plane)
                        score += 0.025 * std::abs(glm::dot(u, traj_down));
                    if (score > best_score) {
                        best_score = score;
                        best_u = u;
                    }
                }

                // Fine IRLS tensor polish: principal eigenvector of sum[2*w_h*(n n^T) + w_v*(I - n n^T)].
                glm::dvec3 u = glm::normalize(best_u);
                for (int iter = 0; iter < 10; ++iter) {
                    const double deg = (iter < 4) ? 10.0 : 5.5;
                    const double s_lim = std::sin(deg * std::numbers::pi / 180.0);
                    const double s_lim2 = s_lim * s_lim;
                    const double inv_s2 = 1.0 / s_lim2;
                    double A[3][3] = {};
                    double w_sum = 0.0;
                    for (const auto& n : normals) {
                        const double c = glm::dot(n, u);
                        const double c2 = c * c;
                        const double s2 = std::max(0.0, 1.0 - c2);
                        if (s2 < s_lim2) {
                            const double t = 1.0 - s2 * inv_s2;
                            const double w = 2.0 * t * t;
                            w_sum += w;
                            for (int r = 0; r < 3; ++r)
                                for (int col = 0; col < 3; ++col)
                                    A[r][col] += w * n[r] * n[col];
                        } else if (c2 < s_lim2) {
                            const double t = 1.0 - c2 * inv_s2;
                            const double w = t * t;
                            w_sum += w;
                            for (int r = 0; r < 3; ++r)
                                for (int col = 0; col < 3; ++col)
                                    A[r][col] += w * ((r == col ? 1.0 : 0.0) - n[r] * n[col]);
                        }
                    }
                    if (!(w_sum > 10.0))
                        break;
                    double evals[3]{}, evecs[3][3]{};
                    detail::symmetricEigen3x3(A, evals, evecs);
                    glm::dvec3 next_u(evecs[0][2], evecs[1][2], evecs[2][2]);
                    if (!gravityDirectionValid(next_u))
                        break;
                    next_u = glm::normalize(next_u);
                    if (glm::dot(next_u, u) < 0.0)
                        next_u = -next_u;
                    const double delta = glm::length(next_u - u);
                    u = next_u;
                    if (delta < 1e-6)
                        break;
                }
                if (have_cam_down && glm::dot(u, cam_down_prior) < 0.0)
                    u = -u;

                // Measure architectural normal support around converged axis u.
                std::vector<double> deviations;
                deviations.reserve(normals.size());
                size_t horiz_cnt = 0, vert_cnt = 0;
                for (const auto& n : normals) {
                    const double c = std::clamp(std::abs(glm::dot(n, u)), 0.0, 1.0);
                    const double ang_from_vert = std::acos(c) * 180.0 / std::numbers::pi;
                    const double ang_from_horiz = std::abs(90.0 - ang_from_vert);
                    if (ang_from_vert <= 12.0) {
                        ++horiz_cnt;
                        deviations.push_back(ang_from_vert);
                    } else if (ang_from_horiz <= 10.0) {
                        ++vert_cnt;
                        deviations.push_back(ang_from_horiz);
                    }
                }
                const double support_frac = double(horiz_cnt + vert_cnt) / double(normals.size());
                if (support_frac >= 0.15 && (horiz_cnt >= 30 || vert_cnt >= 50)) {
                    result.down_map = u;
                    result.rotation = gravityShortestArc(u);
                    result.samples = horiz_cnt + vert_cnt;
                    result.median_degrees = gravityQuantile(deviations, 0.5);
                    result.p95_degrees = gravityQuantile(std::move(deviations), 0.95);
                    result.available = true;
                    result.source = GravitySource::VisualNormals;
                    result.status = "Visual upright estimate from dense surface normals";
                    return result;
                }
            }
        }

        // 4. Fallback: planar trajectory normal (when dense surface normals are unavailable).
        if (have_traj_plane) {
            result.down_map = traj_down;
            result.rotation = gravityShortestArc(traj_down);
            result.samples = camera_centers.size();
            result.available = true;
            result.source = GravitySource::VisualTrajectory;
            result.status = "Visual upright estimate from trajectory plane";
            return result;
        }

        // 5. Fallback: mean camera-down orientation when cameras are reasonably level.
        if (have_cam_down && valid_downs.size() >= 10) {
            std::vector<double> angles;
            angles.reserve(valid_downs.size());
            for (const auto& v : valid_downs)
                angles.push_back(std::atan2(glm::length(glm::cross(v, cam_down_prior)),
                                            glm::dot(v, cam_down_prior)) *
                                 180.0 / std::numbers::pi);
            const double med = gravityQuantile(angles, 0.5);
            if (med < 35.0) {
                result.down_map = cam_down_prior;
                result.rotation = gravityShortestArc(cam_down_prior);
                result.samples = valid_downs.size();
                result.median_degrees = med;
                result.p95_degrees = gravityQuantile(std::move(angles), 0.95);
                result.available = true;
                result.source = GravitySource::VisualTrajectory;
                result.status = "Visual upright estimate from camera orientation";
                return result;
            }
        }
        return result;
    }

    template <typename Poses>
    inline GravityAlignment estimateVisualGravityFromPoses(const Poses& poses,
                                                           const float* surface_normals = nullptr,
                                                           size_t normal_count = 0, int display_rotation = 0) {
        std::vector<glm::dvec3> centers;
        std::vector<glm::dvec3> downs;
        centers.reserve(poses.size());
        downs.reserve(poses.size());
        for (const auto& pose : poses) {
            centers.push_back(pose.center);
            downs.push_back(pose.rotation * detail::displayDownForPose(pose, display_rotation));
        }
        return estimateVisualGravity(centers, downs, surface_normals, normal_count);
    }

    // When pitch varies widely, a stabilized camera can still keep its display
    // horizontal axis level across many headings. Fit a plane through the origin.
    template <typename Poses>
    inline GravityAlignment estimateGravityFromLevelHorizons(
        const Poses& poses, int display_rotation, const GravityAlignment& current = {}) {
        if (current.available && current.source != GravitySource::VisualNormals)
            return {};
        if (poses.size() < 10)
            return {};
        const auto display_axes = [display_rotation](const auto& pose) {
            const auto down = detail::displayDownForPose(pose, display_rotation);
            return std::array{pose.rotation * glm::dvec3(down.y, -down.x, 0.0), pose.rotation * down};
        };
        double scatter[3][3]{};
        glm::dvec3 down_sum(0.0), right_sum(0.0);
        for (const auto& pose : poses) {
            const auto [r, d] = display_axes(pose);
            if (!gravityDirectionValid(r) || !gravityDirectionValid(d))
                return {};
            down_sum += d;
            right_sum += r;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    scatter[i][j] += r[i] * r[j];
        }

        double values[3]{}, axes[3][3]{};
        detail::symmetricEigen3x3(scatter, values, axes);
        // Reject narrow heading coverage, substantial roll and ambiguous nadir views.
        const double count = static_cast<double>(poses.size());
        // Two distinct headings always fit a plane, even with bank. Subtract the
        // mean's squared length to lower-bound the second centered eigenvalue.
        const double spread = values[1] / count - glm::dot(right_sum, right_sum) / (count * count);
        // A banked partial pan can mimic a tilted horizon. Require the RMS
        // out-of-plane component to be below 10% of the supported spread.
        if (spread < 0.1 || values[0] >= 0.01 * spread * count)
            return {};
        glm::dvec3 vertical(axes[0][0], axes[1][0], axes[2][0]);
        if (glm::dot(vertical, down_sum) < 0)
            vertical = -vertical;
        if (glm::dot(vertical, down_sum) < 0.4 * count)
            return {};

        // Dense normals can select a wall instead of the floor. Keep the surface
        // estimate unless it is nearly orthogonal and inverts many cameras.
        if (current.available && std::abs(glm::dot(vertical, current.down_map)) > 0.17364818) // sin(10 degrees)
            return {};
        size_t inverted = 0;
        std::vector<double> errors;
        errors.reserve(poses.size());
        for (const auto& pose : poses) {
            const auto [r, d] = display_axes(pose);
            if (glm::dot(vertical, d) < -0.1)
                return {};
            // Within about half a degree of orthogonal, noise can flip the sign.
            if (current.available && glm::dot(current.down_map, d) < -0.01)
                ++inverted;
            const double tilt = glm::dot(vertical, r);
            errors.push_back(glm::degrees(std::asin(std::min(1.0, std::abs(tilt)))));
        }
        if (current.available && inverted * 3 < poses.size())
            return {};
        GravityAlignment result;
        result.down_map = vertical;
        result.rotation = gravityShortestArc(vertical);
        result.samples = errors.size();
        result.median_degrees = gravityQuantile(errors, 0.5);
        result.p95_degrees = gravityQuantile(std::move(errors), 0.95);
        result.available = true;
        result.source = GravitySource::VisualTrajectory;
        result.status = "Visual upright estimate from camera orientation";
        return result;
    }

    // Builds a right-handed map -> COLMAP-ENU (+X East, +Y Down / -Y Up, +Z North)
    // world alignment from a verified SO(3) R_map_from_enu matrix whose columns are
    // East, North, and Up unit vectors expressed in raw map coordinates.
    inline GravityAlignment makeGpsEnuAlignment(const glm::dmat3& R_map_from_enu,
                                                size_t samples, double median_err_m) {
        GravityAlignment result;
        const glm::dvec3 east_map = R_map_from_enu[0];
        const glm::dvec3 north_map = R_map_from_enu[1];
        const glm::dvec3 up_map = R_map_from_enu[2];
        if (!gravityDirectionValid(east_map) || !gravityDirectionValid(north_map) || !gravityDirectionValid(up_map))
            return result;
        const glm::dvec3 e = glm::normalize(east_map);
        const glm::dvec3 u = glm::normalize(up_map);
        const glm::dvec3 d = -u;
        // Re-orthonormalize so R * e = (1,0,0), R * d = (0,1,0), R * n = (0,0,1), det(R) = +1.
        const glm::dvec3 n = glm::normalize(glm::cross(e, d));
        const glm::dvec3 e_orth = glm::normalize(glm::cross(d, n));
        glm::dmat3 R_out(1.0);
        // GLM matrices are column-major: R_out[col][row]. Row 0 = e_orth, Row 1 = d, Row 2 = n.
        for (int c = 0; c < 3; ++c) {
            R_out[c][0] = e_orth[c];
            R_out[c][1] = d[c];
            R_out[c][2] = n[c];
        }
        result.rotation = R_out;
        result.down_map = d;
        result.samples = samples;
        result.median_degrees = 0.0;
        result.p95_degrees = 0.0;
        result.available = true;
        result.source = GravitySource::Gps;
        result.status = "GPS ENU metric world alignment (med=" +
                        std::to_string(std::round(median_err_m * 100.0) / 100.0) + "m)";
        return result;
    }

    // The control belongs at the output boundary. Estimation and tracker publication
    // perform identical work in both arms, and disabled output retains useful diagnostics.
    inline glm::dmat3 gravityOutputRotation(const GravityAlignment& gravity, bool enabled) {
        return enabled ? gravity.rotation : glm::dmat3(1);
    }
} // namespace lfs::slam
