/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <optional>
#include <span>
#include <vector>

namespace lfs::training {

    // A host [3, height, width] panorama.
    struct EquirectPanoramaView {
        const float* chw = nullptr;
        int width = 0;
        int height = 0;
    };

    // Background pixels of one photo: unit data-world ray directions (x, y, z per pixel) and the photo's luminance
    // there.
    struct EquirectYawFrame {
        std::vector<float> directions;
        std::vector<float> luminance;
    };

    struct EquirectYawEstimate {
        float degrees = 0.0f;   // viewport environment rotation convention, in (-180, 180]
        float score = 0.0f;     // mean per-frame correlation at the best yaw
        float runner_up = 0.0f; // best coarse correlation at least separation_degrees away
        int frames = 0;
        bool confident = false; // score >= min_score and clearly above the runner-up
    };

    struct EquirectYawOptions {
        float coarse_step_degrees = 2.0f;
        float fine_step_degrees = 0.1f;
        float min_score = 0.15f;  // reject weaker peaks
        float min_margin = 0.05f; // reject peaks not clearly above the runner-up
        float separation_degrees = 10.0f;
    };

    // Finds the yaw at which the panorama, sampled along the frames' rays, correlates best with the photos. Each
    // frame is correlated on its own (normalized cross-correlation), so exposure differences between photos and the
    // panorama do not matter. Returns nothing when no frame is usable; check confident before using the yaw.
    [[nodiscard]] std::optional<EquirectYawEstimate> estimate_equirect_yaw(
        const EquirectPanoramaView& panorama,
        std::span<const EquirectYawFrame> frames,
        const EquirectYawOptions& options = {});

} // namespace lfs::training
