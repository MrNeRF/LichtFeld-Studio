/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace lfs::core {
    class SplatData;
    class Tensor;
} // namespace lfs::core

namespace lfs::gpu_ops {
    struct LidarShell;
    struct ShapeClamp;
} // namespace lfs::gpu_ops

namespace lfs::training {
    class AdamOptimizer;

    /**
     * @brief Compute the minimum allowed shortest / middle axis ratio for non-planar splats.
     *
     * - Planarity-gated LiDAR runs keep the configured flatness ratio, at most 0.5.
     * - Runs that flatten every splat have no floor.
     * - Un-gated SfM runs use the gentle non-degenerate floor 1 / (2.5 * max_elongation_ratio)
     *   (0.016 at the SfM default R = 25.0).
     */
    [[nodiscard]] inline float nonplanar_min_thickness_ratio(
        const float max_elongation_ratio,
        const float max_flatness_ratio,
        const bool planarity_gated_flatness) {
        if (!std::isfinite(max_elongation_ratio) || !(max_elongation_ratio > 1.0f)) {
            return 0.0f;
        }
        if (!planarity_gated_flatness &&
            std::isfinite(max_flatness_ratio) && max_flatness_ratio > 0.0f && max_flatness_ratio < 1.0f) {
            return 0.0f;
        }
        if (planarity_gated_flatness &&
            std::isfinite(max_flatness_ratio) && max_flatness_ratio > 0.0f && max_flatness_ratio < 1.0f) {
            return std::clamp(max_flatness_ratio, 0.0f, 0.5f);
        }
        constexpr float kWaferRatioMultiplier = 2.5f;
        return std::clamp(1.0f / (kWaferRatioMultiplier * max_elongation_ratio), 0.0f, 0.5f);
    }

    // Caps the shortest axis of the model's splats at the middle one times `max_flatness_ratio`. With a Bool [N]
    // `flat_class_mask` only the rows it marks; `require_mask` leaves the model alone without one.
    void enforce_model_flatness(core::SplatData& model, float max_flatness_ratio,
                                const core::Tensor* flat_class_mask = nullptr, bool require_mask = false);

    // Caps the longest axis at the middle one times `max_elongation_ratio` (above 1) and raises the shortest to it
    // times `min_thickness_ratio` (in (0, 1)), except for the rows `flat_class_mask` marks; `require_flat_mask` drops
    // the second limit without one. Scaling moments of `optimizer` that point past a limit are cleared.
    void enforce_model_elongation(core::SplatData& model, AdamOptimizer* optimizer, float max_elongation_ratio,
                                  float min_thickness_ratio = 0.0f, const core::Tensor* flat_class_mask = nullptr,
                                  bool require_flat_mask = false);

    // enforce_model_elongation for FastRasterOps::backward to apply after its scaling update. Disabled where the
    // backend or the moments of `optimizer` need the separate pass.
    [[nodiscard]] gpu_ops::ShapeClamp prepare_fused_elongation_clamp(
        const core::SplatData& model, const AdamOptimizer& optimizer, float max_elongation_ratio,
        float min_thickness_ratio, const core::Tensor* flat_class_mask, bool require_flat_mask);

    // Repairs degenerate rotations of live splats and renormalizes those far from unit length. Deleted rows keep the
    // zero rotation that hides them.
    void sanitize_model_live_rotations(core::SplatData& model);

    // The packed moments of one group for LidarOps::enforce_shell; not bound when they are stored differently.
    void bind_lidar_moments(AdamOptimizer& optimizer, std::size_t rows, gpu_ops::LidarShell& shell);

} // namespace lfs::training
