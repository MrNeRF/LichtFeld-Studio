/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace lfs::slam {

    struct RigVisibilityViewParam {
        double r00 = 1.0, r01 = 0.0, r02 = 0.0;
        double r10 = 0.0, r11 = 1.0, r12 = 0.0;
        double r20 = 0.0, r21 = 0.0, r22 = 1.0;
        double cx_w = 0.0, cy_w = 0.0, cz_w = 0.0;
        double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
        int width = 0;
        int height = 0;
    };

    struct RigOcclusionQuery {
        uint32_t view_idx = 0;
        uint32_t pixel = 0;
        float z_threshold = 0.0f;
    };

    // Evaluates sparse-landmark Z-buffer occlusion across a batch of rectified depth views
    // on CUDA (backed by lfs::core::Tensor device allocations) using exact FP64 projection
    // matching rigDepthProjectionVisibility() + RigDepthProjectionVisibility::occluder().
    // Returns false if CUDA is unavailable or device memory is insufficient so callers can
    // fall back transparently to the CPU path.
    bool evaluateRigOcclusionBatchCuda(
        std::span<const double> point_xyz_d, // [3 * num_points] world XYZ in FP64
        std::span<const uint32_t> point_ids, // [num_points] landmark IDs
        std::span<const RigVisibilityViewParam> views,
        std::span<const RigOcclusionQuery> queries,
        std::vector<uint8_t>& out_occluded);

} // namespace lfs::slam
