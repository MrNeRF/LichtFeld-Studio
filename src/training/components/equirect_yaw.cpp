/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "equirect_yaw.hpp"

#include "kernels/background_equirect_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace lfs::training {
    namespace {

        namespace eqr = lfs::training::background_equirect;
        constexpr float kDegToRad = eqr::envmath::kPi / 180.0f;

        // A frame's rays at yaw 0 and its photo luminance standardized to zero mean and unit variance.
        struct PreparedFrame {
            std::vector<float> u0;
            std::vector<float> v;
            std::vector<float> photo;
        };

        [[nodiscard]] std::optional<PreparedFrame> prepare(const EquirectYawFrame& frame) {
            const size_t n = frame.luminance.size();
            if (n < 64 || frame.directions.size() != 3 * n)
                return std::nullopt;
            PreparedFrame out;
            out.u0.resize(n);
            out.v.resize(n);
            out.photo.resize(n);
            double sum = 0.0, sum2 = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const auto uv = eqr::uv_for_data_direction(frame.directions[3 * i], frame.directions[3 * i + 1],
                                                           frame.directions[3 * i + 2], 1.0f, 0.0f);
                out.u0[i] = uv.u;
                out.v[i] = uv.v;
                sum += frame.luminance[i];
                sum2 += static_cast<double>(frame.luminance[i]) * frame.luminance[i];
            }
            const double mean = sum / static_cast<double>(n);
            const double var = sum2 / static_cast<double>(n) - mean * mean;
            if (!(var > 1e-8))
                return std::nullopt; // a flat photo region says nothing about the yaw
            const double inv_std = 1.0 / std::sqrt(var);
            for (size_t i = 0; i < n; ++i)
                out.photo[i] = static_cast<float>((frame.luminance[i] - mean) * inv_std);
            return out;
        }

        // Correlation of the panorama luminance with the standardized photo at one yaw.
        [[nodiscard]] float correlation(const EquirectPanoramaView& pano, const PreparedFrame& frame,
                                        const float yaw_degrees) {
            const float yaw = yaw_degrees * kDegToRad;
            const size_t n = frame.photo.size();
            double sum = 0.0, sum2 = 0.0, cross = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const auto rgb = eqr::sample_chw(pano.chw, pano.width, pano.height,
                                                 eqr::shift_u_for_yaw(frame.u0[i], yaw), frame.v[i]);
                const double s = (static_cast<double>(rgb.x) + rgb.y + rgb.z) / 3.0;
                sum += s;
                sum2 += s * s;
                cross += s * frame.photo[i];
            }
            const double nn = static_cast<double>(n);
            const double var = sum2 / nn - (sum / nn) * (sum / nn);
            if (!(var > 1e-12))
                return 0.0f;
            // photo has zero mean, so sum(s * photo) needs no mean correction.
            return static_cast<float>(cross / nn / std::sqrt(var));
        }

        [[nodiscard]] float mean_correlation(const EquirectPanoramaView& pano,
                                             const std::vector<PreparedFrame>& frames, const float yaw_degrees) {
            double total = 0.0;
            for (const auto& frame : frames)
                total += correlation(pano, frame, yaw_degrees);
            return static_cast<float>(total / static_cast<double>(frames.size()));
        }

        [[nodiscard]] float wrap_degrees(float degrees) {
            degrees = std::fmod(degrees, 360.0f);
            if (degrees <= -180.0f)
                degrees += 360.0f;
            else if (degrees > 180.0f)
                degrees -= 360.0f;
            return degrees;
        }

        [[nodiscard]] float angular_distance(const float a, const float b) {
            return std::fabs(wrap_degrees(a - b));
        }

    } // namespace

    std::optional<EquirectYawEstimate> estimate_equirect_yaw(const EquirectPanoramaView& panorama,
                                                             const std::span<const EquirectYawFrame> frames,
                                                             const EquirectYawOptions& options) {
        if (!panorama.chw || panorama.width <= 1 || panorama.height <= 1 || !(options.coarse_step_degrees > 0.0f) ||
            !(options.fine_step_degrees > 0.0f))
            return std::nullopt;
        std::vector<PreparedFrame> prepared;
        prepared.reserve(frames.size());
        for (const auto& frame : frames) {
            if (auto p = prepare(frame))
                prepared.push_back(std::move(*p));
        }
        if (prepared.empty())
            return std::nullopt;

        const int coarse_count = std::max(1, static_cast<int>(std::lround(360.0f / options.coarse_step_degrees)));
        std::vector<float> coarse_yaw(coarse_count), coarse_score(coarse_count);
        int best = 0;
        for (int i = 0; i < coarse_count; ++i) {
            coarse_yaw[i] = wrap_degrees(-180.0f + options.coarse_step_degrees * static_cast<float>(i + 1));
            coarse_score[i] = mean_correlation(panorama, prepared, coarse_yaw[i]);
            if (coarse_score[i] > coarse_score[best])
                best = i;
        }

        EquirectYawEstimate estimate{.degrees = coarse_yaw[best],
                                     .score = coarse_score[best],
                                     .frames = static_cast<int>(prepared.size())};
        const float half = options.coarse_step_degrees;
        for (float offset = -half; offset <= half + 1e-4f; offset += options.fine_step_degrees) {
            const float yaw = wrap_degrees(coarse_yaw[best] + offset);
            const float score = mean_correlation(panorama, prepared, yaw);
            if (score > estimate.score) {
                estimate.score = score;
                estimate.degrees = yaw;
            }
        }

        estimate.runner_up = -1.0f;
        for (int i = 0; i < coarse_count; ++i) {
            if (angular_distance(coarse_yaw[i], estimate.degrees) >= options.separation_degrees)
                estimate.runner_up = std::max(estimate.runner_up, coarse_score[i]);
        }

        estimate.confident =
            estimate.score >= options.min_score && estimate.score - estimate.runner_up >= options.min_margin;
        return estimate;
    }

} // namespace lfs::training
