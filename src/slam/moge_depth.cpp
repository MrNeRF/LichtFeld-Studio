/* SPDX-FileCopyrightText: Microsoft Corporation
 * SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: MIT
 *
 * Port of MoGe solve_optimal_shift and recover_focal_shift's known-focal path:
 * https://github.com/microsoft/MoGe/tree/74fbce054ebed49800de42d0ad0e83495065719a
 * moge/utils/geometry_numpy.py, moge/utils/geometry_torch.py.
 * Uses a self-contained scalar Levenberg-Marquardt solver followed by exact
 * root-bracketing bisection; the projection objective and 64x64 sampling are
 * unchanged. The calibrated principal point and separate fx/fy are explicit here.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#include "moge_depth.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace lfs::slam {

    MogeDepthCalibration recoverUprightMogeDepthShift(std::span<const float> points,
                                                      std::span<const float> mask, std::span<const uint8_t> original_support,
                                                      int width, int height, double fx, double fy, double cx, double cy, unsigned quarter_turns) {
        if (width <= 0 || height <= 0 || quarter_turns > 3 ||
            mask.size() != size_t(width) * height || points.size() != mask.size() * 3 ||
            (!original_support.empty() && original_support.size() != mask.size()))
            return {};
        std::vector<float> upright_mask(mask.begin(), mask.end());
        if (!original_support.empty())
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) {
                    int u = x, v = y, w = width, h = height;
                    for (unsigned turn = 0; turn < quarter_turns; ++turn) {
                        const int old_u = u;
                        u = v;
                        v = w - 1 - old_u;
                        std::swap(w, h);
                    }
                    if (!original_support[size_t(y) * width + x])
                        upright_mask[size_t(v) * w + u] = 0;
                }
        for (unsigned turn = 0; turn < quarter_turns; ++turn) {
            const double old_cx = cx;
            cx = cy;
            cy = width - 1 - old_cx;
            std::swap(fx, fy);
            std::swap(width, height);
        }
        return recoverMogeDepthShift(points, upright_mask, width, height, fx, fy, cx, cy);
    }

    namespace {
        struct ShiftSample {
            Eigen::Vector3d point;
            Eigen::Vector2d measurement;
        };
    } // namespace

    MogeDepthCalibration recoverMogeDepthShift(std::span<const float> points,
                                               std::span<const float> mask, int width, int height,
                                               double fx, double fy, double cx, double cy) {
        MogeDepthCalibration result;
        if (width <= 0 || height <= 0 || points.size() != size_t(width) * height * 3 ||
            mask.size() != size_t(width) * height || !(fx > 0) || !(fy > 0) ||
            !std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy))
            return result;

        std::vector<ShiftSample> samples;
        samples.reserve(64 * 64);
        const double diagonal = std::hypot(width, height);
        double minimum_z = std::numeric_limits<double>::infinity(), maximum_z = 0;
        for (int v = 0; v < 64; ++v)
            for (int u = 0; u < 64; ++u) {
                const int x = u * width / 64, y = v * height / 64;
                const size_t pixel = size_t(y) * width + x;
                const Eigen::Vector3d point(points[3 * pixel], points[3 * pixel + 1], points[3 * pixel + 2]);
                if (!(mask[pixel] > 0.5f) || !point.allFinite() || !(point.z() > 0))
                    continue;
                minimum_z = std::min(minimum_z, point.z());
                maximum_z = std::max(maximum_z, point.z());
                samples.push_back({
                    {2.0 * fx / diagonal * point.x(), 2.0 * fy / diagonal * point.y(), point.z()},
                    {2.0 * (x - cx) / diagonal, 2.0 * (y - cy) / diagonal},
                });
            }
        result.samples = samples.size();
        result.status = MogeDepthCalibrationStatus::InsufficientSamples;
        if (result.samples < 2)
            return result;

        const auto eval_cost = [&](double s) {
            double cost = 0.0;
            for (const auto& sample : samples) {
                const double z = sample.point.z() + s;
                if (!(z > 0.0))
                    return std::numeric_limits<double>::infinity();
                const Eigen::Vector2d err = sample.point.head<2>() / z - sample.measurement;
                cost += err.squaredNorm();
            }
            return cost;
        };

        // Self-contained scalar Levenberg-Marquardt for shift s.
        double s = 0.0;
        double error = eval_cost(s);
        const double initial_error = error;
        double lambda = 1e-3;
        int iterations = 0;
        for (int iter = 0; iter < 50; ++iter) {
            double H = 0.0, g = 0.0;
            for (const auto& sample : samples) {
                const double z = sample.point.z() + s;
                const Eigen::Vector2d e = sample.point.head<2>() / z - sample.measurement;
                const Eigen::Vector2d J = -sample.point.head<2>() / (z * z);
                H += J.squaredNorm();
                g += J.dot(e);
            }
            if (!std::isfinite(H) || !std::isfinite(g))
                break;
            bool accepted = false;
            for (int trial = 0; trial < 10; ++trial) {
                const double denom = H + lambda * std::max(1.0, H);
                if (!(denom > 0.0))
                    break;
                const double ds = -g / denom;
                const double candidate = s + ds;
                const double cand_err = eval_cost(candidate);
                if (std::isfinite(cand_err) && cand_err <= error) {
                    s = candidate;
                    const double improvement = error - cand_err;
                    error = cand_err;
                    lambda = std::max(1e-12, lambda * 0.3);
                    accepted = true;
                    ++iterations;
                    if (std::abs(ds) < 1e-12 && improvement < 1e-15)
                        iter = 50;
                    break;
                }
                lambda = std::min(1e12, lambda * 4.0);
            }
            if (!accepted)
                break;
        }

        result.shift = s;
        result.projection_rmse = std::sqrt(error / (2 * result.samples));
        result.positive_margin = std::numeric_limits<float>::epsilon() * maximum_z;
        result.minimum_shifted_depth = minimum_z + result.shift;
        result.status = MogeDepthCalibrationStatus::NonFinite;
        if (!std::isfinite(result.shift) || !std::isfinite(error))
            return result;
        result.status = MogeDepthCalibrationStatus::DomainViolation;
        if (!(result.minimum_shifted_depth > result.positive_margin))
            return result;
        result.status = MogeDepthCalibrationStatus::NoImprovement;
        if (iterations <= 0 || error > initial_error + 1e-12)
            return result;

        // A decreasing loss at infinite depth has no finite optical-camera fit.
        // Find the upper side of a minimum without imposing a scene-scale cap.
        const auto derivative_at = [&](double value) {
            double derivative = 0.0;
            for (const auto& sample : samples) {
                const double z = sample.point.z() + value;
                const Eigen::Vector2d projected = sample.point.head<2>() / z;
                derivative += projected.dot(sample.measurement - projected) / z;
            }
            return derivative;
        };
        bool bracketed = false;
        double upper = result.shift;
        double step = std::max(maximum_z, std::abs(result.shift));
        for (int expansion = 0; expansion < 64 && !bracketed; ++expansion, step *= 2) {
            upper = result.shift + step;
            const double derivative = derivative_at(upper);
            bracketed = std::isfinite(derivative) && derivative > 0;
        }
        result.status = MogeDepthCalibrationStatus::NoFiniteMinimum;
        if (!bracketed)
            return result;
        double lower = std::nextafter(-minimum_z + result.positive_margin,
                                      std::numeric_limits<double>::infinity());
        result.status = MogeDepthCalibrationStatus::DomainViolation;
        if (!(derivative_at(lower) < 0))
            return result;
        for (int iteration = 0; iteration < 96; ++iteration) {
            const double middle = std::midpoint(lower, upper);
            if (middle == lower || middle == upper)
                break;
            if (derivative_at(middle) > 0)
                upper = middle;
            else
                lower = middle;
        }
        result.shift = std::midpoint(lower, upper);
        error = eval_cost(result.shift);
        result.projection_rmse = std::sqrt(error / (2 * result.samples));
        result.minimum_shifted_depth = minimum_z + result.shift;
        result.status = MogeDepthCalibrationStatus::NonFinite;
        if (!std::isfinite(error))
            return result;
        result.status = MogeDepthCalibrationStatus::DomainViolation;
        if (!(result.minimum_shifted_depth > result.positive_margin))
            return result;
        result.status = MogeDepthCalibrationStatus::NoImprovement;
        if (error > initial_error + 1e-12)
            return result;
        result.valid = true;
        result.status = MogeDepthCalibrationStatus::Converged;
        return result;
    }

} // namespace lfs::slam
