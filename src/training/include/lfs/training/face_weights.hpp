/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "core/tensor_image.hpp"

#include <algorithm>
#include <array>

// The pinhole faces that one wide photograph is split into.
namespace lfs::training {

    struct FaceWeights {
        core::Tensor validity, measure, uv;
        bool periodic = false;
        float retained_scale = 1;
    };
    struct FaceImage {
        core::UndistortParams lens;
        core::Tensor rgb, raw, alpha, depth, normal, coverage;
    };
    struct SourceImage {
        core::Tensor rgb, raw, alpha, depth, normal, validity, coverage;
        double pairs = 0, raw_error = 0, corrected_error = 0, valid_rays = 0, covered = 0, rejected_rays = 0;
        double masked_pairs = 0;
        std::array<double, 3> masked_raw_error{};
        std::array<double, 3> masked_corrected_error{};
    };

    // Keep negligible or empty support from amplifying isolated samples.
    inline float retained_scale(float total, float retained) {
        return total / std::max(retained, .01f * total);
    }
    inline core::Tensor owned_error_mean(const core::Tensor& weighted_error, const core::Tensor& support) {
        return weighted_error.sum() / support.sum().clamp_min(1.e-6f);
    }

} // namespace lfs::training
