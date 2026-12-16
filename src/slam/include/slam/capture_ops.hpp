/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <core/tensor.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace lfs::slam {

    struct CaptureMaskCoverage {
        double rim = 0.0;
        double paint = 0.0;
        double sam = 0.0;
        double masked = 0.0;
    };

    struct CaptureMaskWellStyle {
        float alpha = 0.55f;
        std::array<float, 3> error_rgb{235.0f, 82.0f, 72.0f};
        std::array<float, 3> warning_rgb{240.0f, 178.0f, 64.0f};
        bool show_overlay = true;
        bool show_training_view = true;
    };

    struct CaptureMaskCursor {
        float u = 0.0f;
        float v = 0.0f;
        float radius_px = 0.0f;
        bool dashed = false;
    };

    // Returns true if a CPU/GPU mask tensor contains any nonzero byte.
    [[nodiscard]] bool maskAnyNonzeroU8(const core::Tensor& mask);

    // Converts a SAM preview overlay tensor (u8 or float, 1..4 channels) to uint8 [out_h, out_w] (255=masked).
    [[nodiscard]] core::Tensor overlayToMaskedU8(const core::Tensor& overlay, int out_h, int out_w);

    // Inverts a valid-pixel mask (255=valid, 0=masked) into a masked-pixel tensor (255=masked).
    [[nodiscard]] core::Tensor validToMaskedU8(const core::Tensor& valid_mask, int out_h, int out_w);

    // Paints (value=true -> 255) or erases (value=false -> 0) a continuous circular brush stroke in-place.
    void stampPanoramaBrushSegment(core::Tensor& mask, int lens, double u0, double v0,
                                   double u1, double v1, double radius, bool value);

    void stampBrushSegment(core::Tensor& mask,
                           double x0,
                           double y0,
                           double x1,
                           double y1,
                           double radius_px,
                           bool value,
                           const core::Tensor& clip_valid = {});

    // Combines masked layers (255=masked) into a valid-pixel mask (255=valid, 0=masked).
    [[nodiscard]] core::Tensor combineMasksToValidU8(int h,
                                                     int w,
                                                     const core::Tensor& static_masked,
                                                     const core::Tensor& frame_add,
                                                     const core::Tensor& frame_erase,
                                                     const core::Tensor& sam_masked);

    // Combines static paint + frame add - frame erase into a masked-pixel tensor (255=masked), or invalid if empty.
    [[nodiscard]] core::Tensor combinePaintMaskedU8(int h,
                                                    int w,
                                                    const core::Tensor& static_masked,
                                                    const core::Tensor& frame_add,
                                                    const core::Tensor& frame_erase);

    // Computes per-layer masked fraction inside the valid lens area.
    [[nodiscard]] CaptureMaskCoverage computeMaskCoverage(int h,
                                                          int w,
                                                          const core::Tensor& circle_valid,
                                                          const core::Tensor& occluder_masked,
                                                          const core::Tensor& sam_masked,
                                                          const core::Tensor& paint_masked);

    // Composes a side-by-side [Frame + mask | Training view] CPU uint8 RGB tensor.
    [[nodiscard]] core::Tensor composeMaskWell(
        const core::Tensor& frame_rgb,
        const core::Tensor& circle_valid,
        const core::Tensor& occluder_masked,
        const core::Tensor& sam_masked,
        const core::Tensor& paint_masked,
        const core::Tensor& static_masked,
        const CaptureMaskWellStyle& style,
        const std::vector<std::tuple<float, float, bool>>& points = {},
        const std::optional<std::array<float, 4>>& box = std::nullopt,
        const std::optional<CaptureMaskCursor>& cursor = std::nullopt);

    // Renders a filmstrip timeline lane CPU uint8 RGBA [h, w, 4] tensor from preview frame tiles.
    [[nodiscard]] core::Tensor renderFilmstripLane(
        const std::vector<core::Tensor>& tiles,
        int w,
        int h,
        bool is_fisheye,
        const std::array<int, 3>& bg_rgb,
        const std::vector<uint8_t>& dim_cols = {},
        float dim_amount = 0.68f);

    // Native high-speed Capture Timeline SLAM telemetry lane renderers (CPU uint8 RGBA [h, w, 4]).
    [[nodiscard]] core::Tensor renderSlamLoopsLane(
        int w,
        int h,
        double duration,
        double ts,
        const std::vector<double>& kf_times,
        const std::vector<std::pair<double, double>>& loop_arcs,
        const std::vector<double>& loop_marks,
        float dp_scale = 1.0f);

    [[nodiscard]] core::Tensor renderSlamMotionLane(
        int w,
        int h,
        double duration,
        double ts,
        const std::vector<double>& times_s,
        const std::vector<double>& speeds_mps,
        const std::vector<std::pair<double, double>>& at_rest_spans,
        double vmax,
        float dp_scale = 1.0f);

    [[nodiscard]] core::Tensor renderSlamFitLane(
        int w,
        int h,
        double duration,
        double ts,
        const std::vector<double>& trace_times,
        const std::vector<double>& trace_values,
        double ymax,
        double thresh,
        float dp_scale = 1.0f);

    // Computes robust percentile 3D bounds of a finite [N, 3] point cloud tensor.
    [[nodiscard]] std::optional<std::pair<std::array<double, 3>, std::array<double, 3>>>
    computePointCloudBounds(const core::Tensor& means, double lo_pct = 2.0, double hi_pct = 98.0);

    // Returns a desaturated copy of a [N, 3] uint8 RGB tensor.
    [[nodiscard]] core::Tensor desaturateRgbU8(const core::Tensor& rgb, double saturation = 0.78);

    // Densifies a 3D trajectory polyline into float32 [M, 3] positions and uint8 [M, 3] RGB colors.
    [[nodiscard]] std::optional<std::pair<core::Tensor, core::Tensor>>
    buildPathRibbon(const std::vector<std::array<double, 3>>& positions,
                    const std::array<int, 3>& rgb,
                    size_t max_points = 40000);

} // namespace lfs::slam
