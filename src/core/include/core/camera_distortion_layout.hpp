/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"
#include <algorithm>
#include <array>
#include <span>

namespace lfs::core {

    // Callers validate or truncate inputs to the supported lengths for their API.
    template <typename T>
    inline int packCameraDistortion(CameraModelType model, std::span<const float> radial,
                                    std::span<const float> tangential, std::span<T, 12> output) {
        std::fill(output.begin(), output.end(), T{0});
        if (model != CameraModelType::PINHOLE && model != CameraModelType::FISHEYE && model != CameraModelType::THIN_PRISM_FISHEYE)
            return 0;
        const bool rational = model == CameraModelType::PINHOLE && radial.size() == 6 &&
                              (radial[3] != 0.0f || radial[4] != 0.0f || radial[5] != 0.0f);
        const auto radial_count = model == CameraModelType::PINHOLE && !rational
                                      ? std::min<std::size_t>(radial.size(), 3)
                                      : radial.size();
        std::copy_n(radial.begin(), radial_count, output.begin());
        int count = static_cast<int>(radial_count);
        // COLMAP supplies p1, p2, sx1, sy1, sx2, sy2.
        constexpr std::array<int, 6> prism_slots = {4, 5, 6, 8, 7, 9};
        if (model != CameraModelType::FISHEYE) {
            for (std::size_t i = 0; i < tangential.size(); ++i) {
                const int slot = model == CameraModelType::PINHOLE ? (rational ? 6 : 3) + static_cast<int>(i) : prism_slots[i];
                output[slot] = tangential[i];
                count = std::max(count, slot + 1);
            }
        }
        return count;
    }

    // Why undistortion cannot take a lens's coefficient vectors, or nullptr when it can: an OpenCV pinhole has k1 k2 k3
    // or k1..k6 and none or both of p1 p2, a fisheye at most k1..k4 and no tangential terms, a thin-prism fisheye at
    // most four radial and six tangential or prism terms, any other model none.
    inline const char* undistortion_layout_error(const CameraModelType model, const std::span<const float> radial,
                                                 const std::span<const float> tangential) {
        switch (model) {
        case CameraModelType::PINHOLE:
            if (radial.size() > 3 && radial.size() != 6)
                return "Pinhole distortion requires at most three polynomial radial coefficients or six rational "
                       "radial coefficients";
            if (!tangential.empty() && tangential.size() != 2)
                return "Pinhole distortion supports exactly two tangential coefficients";
            return nullptr;
        case CameraModelType::FISHEYE:
            if (radial.size() > 4)
                return "Fisheye distortion supports at most four radial coefficients";
            if (std::any_of(tangential.begin(), tangential.end(), [](const float value) { return value != 0.0f; }))
                return "Fisheye distortion does not support tangential coefficients";
            return nullptr;
        case CameraModelType::THIN_PRISM_FISHEYE:
            if (radial.size() > 4 || tangential.size() > 6)
                return "Thin prism fisheye distortion supports four radial and six tangential or prism coefficients";
            return nullptr;
        default:
            return radial.empty() && tangential.empty() ? nullptr
                                                        : "Distortion coefficients are unsupported by this camera model";
        }
    }

} // namespace lfs::core
