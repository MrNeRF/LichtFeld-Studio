/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor_execution.hpp"
#include "core/tensor_fwd.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace lfs::vis {

    enum class SlamColorMode : uint8_t {
        LiveRgb = 0,
        RawRgb = 1,
        LidarHeight = 2,
    };

    enum class SlamCutawayMode : uint8_t {
        Auto = 0,
        Off = 1,
        On = 2,
    };

    inline constexpr size_t kSlamMaxCeilingAnchors = 64;

    struct SlamSurfaceDisplayParams {
        size_t begin = 0;
        size_t end = 0;
        std::array<float, 3> up_vec{0.0f, -1.0f, 0.0f};
        std::array<float, 3> light_dir{0.35f, -0.85f, 0.40f};
        float now_sec = 0.0f;
        float wave_duration_sec = 2.6f;
        bool scan_wave_enabled = true;
        bool ceiling_cut_enabled = false;
        float ceiling_cut_dh = 0.45f;
        float ceiling_soft_dh = 0.30f;
        float ceiling_normal_cos = -0.50f;
        SlamColorMode color_mode = SlamColorMode::LiveRgb;
        float lidar_h_lo = 0.0f;
        float lidar_h_hi = 1.0f;
        // Sampled camera centers (x, y, z) and precomputed dot(center, up_vec) for local height dh.
        uint32_t anchor_count = 0;
        std::array<std::array<float, 4>, kSlamMaxCeilingAnchors> anchors{};
    };

    struct SlamWavefrontInitParams {
        size_t begin = 0;
        size_t end = 0;
        std::array<float, 3> cam_pos{0.0f, 0.0f, 0.0f};
        std::array<float, 3> cam_fwd{0.0f, 0.0f, 1.0f};
        float now_sec = 0.0f;
        float max_wave_dist = 4.0f;
        float max_ripple_delay_sec = 0.32f;
        bool only_forward_cone = false;
    };

    // Kernels behind the live SLAM cloud. Pointers are GPU storage on `queue`,
    // which the work is enqueued on without waiting. slamLiveVisualsSupported()
    // is false for storage the kernels cannot read, and in builds without them
    // (slam_live_visuals_unsupported.cpp), where a launch throws.
    [[nodiscard]] bool slamLiveVisualsSupported(const core::Tensor& points) noexcept;

    void launchSlamLiveSurfaceDisplay(
        const float* src_points,
        const float* src_colors,
        const float* src_normals,
        const float* birth_times,
        float* dst_points,
        float* dst_colors,
        const SlamSurfaceDisplayParams& params,
        core::TensorExecutionTarget queue);

    void launchSlamInitBirthTimes(
        const float* src_points,
        float* birth_times,
        const SlamWavefrontInitParams& params,
        core::TensorExecutionTarget queue);

} // namespace lfs::vis
