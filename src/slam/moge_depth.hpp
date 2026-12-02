/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <core/nn/models/moge_default.hpp>
#include <cstdint>
#include <span>

namespace lfs::slam {
    inline constexpr int kMogeDepthProductionTokens = core::nn::models::kMogeProductionTokens;
    inline constexpr int kMogeDepthParityTokens = 1296;
    enum class MogeDepthCalibrationStatus {
        InvalidInput,
        InsufficientSamples,
        NonFinite,
        DomainViolation,
        NoFiniteMinimum,
        NoImprovement,
        Converged
    };
    struct MogeDepthCalibration {
        double shift = 0;
        double projection_rmse = 0;
        unsigned samples = 0;
        bool valid = false;
        MogeDepthCalibrationStatus status = MogeDepthCalibrationStatus::InvalidInput;
        double minimum_shifted_depth = 0;
        double positive_margin = 0;
    };

    // MoGe's known-intrinsics inference postprocess. This estimates the point
    // map's optical Z offset; the model's metric scale is applied after this step.
    MogeDepthCalibration recoverMogeDepthShift(std::span<const float> points,
                                               std::span<const float> mask, int width, int height,
                                               double fx, double fy, double cx, double cy);

    // Heads are still in the network's upright frame. The optional calibrated
    // support and intrinsics describe the original image, before the quarter turn.
    MogeDepthCalibration recoverUprightMogeDepthShift(std::span<const float> points,
                                                      std::span<const float> mask, std::span<const uint8_t> original_support,
                                                      int width, int height, double fx, double fy, double cx, double cy, unsigned quarter_turns);
} // namespace lfs::slam
