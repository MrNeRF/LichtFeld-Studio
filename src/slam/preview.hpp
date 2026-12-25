/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <core/tensor.hpp>
#include <cstdint>
#include <glm/glm.hpp>
#include <slam/session.hpp>
#include <vector>

namespace lfs::slam {
    struct DisplayPoint {
        glm::vec2 pixel;
        bool mapped;
    };

    struct DisplayMatchPair {
        glm::vec2 ref_pixel;
        glm::vec2 curr_pixel;
        uint8_t sensor = 0;
        bool inlier = true;
        float depth = 0.0f;
    };

    struct MatchPreviewInput {
        core::Tensor ref_rgb;
        int ref_width = 0;
        int ref_height = 0;
        uint32_t ref_keyframe_id = 0;
        std::vector<DisplayMatchPair> matches;
    };

    core::Tensor orientPlaybackPreview(const core::Tensor& rgb, int rotation);

    core::Tensor renderPreview(const core::Tensor& rgb, const std::vector<DisplayPoint>& features,
                               const std::vector<glm::dvec3>& points, const Snapshot& snapshot);

    // Renders a crisp side-by-side live feature-matching canvas:
    //   [ Reference Keyframe  |  Current Frame ]
    // with anti-aliased connecting lines across matched inliers and keypoint dots.
    core::Tensor renderSideBySideMatchPreview(
        const core::Tensor& curr_rgb,
        const std::vector<DisplayPoint>& curr_features,
        const MatchPreviewInput& match_input,
        const Snapshot& snapshot);

    // Renders a single live frame with depth-colored optical-flow trails (ref -> curr, tail-clipped
    // on wide baselines) and quiet slate candidate dots for the stacked Capture Timeline tiles.
    // Optional overlay_valid_mask (CPU uint8 [H, W], 0 = masked) tints masked regions before trails.
    core::Tensor renderLiveFlowPreview(
        const core::Tensor& curr_rgb,
        const std::vector<DisplayPoint>& curr_features,
        const MatchPreviewInput& match_input,
        const Snapshot& snapshot,
        const core::Tensor* overlay_valid_mask = nullptr);

    // Renders the clean Reference Keyframe at matching tile dimensions for hold-R blink comparison.
    core::Tensor renderRefPreview(const core::Tensor& ref_rgb, const Snapshot& snapshot);
} // namespace lfs::slam
