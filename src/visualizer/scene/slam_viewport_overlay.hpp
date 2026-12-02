/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"
#include "core/export.hpp"

#include <glm/glm.hpp>
#include <string>
#include <vector>

namespace lfs::vis {

    struct SlamVisualOptions {
        bool scan_wavefront = true;
        bool show_overlays = true;
        bool show_trajectory_ribbon = true;
        bool show_camera_frustum = true;
        bool show_scan_beam = true;
        bool show_active_landmarks = true;
        bool show_sighting_rays = true;
        bool show_loop_rings = true;
        bool sparse_gap_fill = true;

        bool operator==(const SlamVisualOptions&) const = default;
    };

    struct SlamLiveOverlayData {
        bool active = false;
        bool running = false;
        bool has_lidar = false;
        bool tracking_lost = false;
        std::string root_uuid;
        float scale_unit = 1.0f;
        SlamVisualOptions options{};

        struct LiveFrustum {
            glm::vec3 center{0.0f};
            glm::vec3 right{1.0f, 0.0f, 0.0f};
            glm::vec3 down{0.0f, -1.0f, 0.0f};
            glm::vec3 forward{0.0f, 0.0f, -1.0f};
            float half_w_ratio = 0.78f;
            float half_h_ratio = 0.45f;
            unsigned lens_index = 0;
            core::CameraModelType model_type = core::CameraModelType::PINHOLE;
            float theta_x_rad = 0.0f;
            float theta_y_rad = 0.0f;
        };
        std::vector<LiveFrustum> live_frustums;

        // Connected trajectory ribbons in visualizer world coordinates.
        std::vector<std::vector<glm::vec3>> trajectory_segments;

        // Active tracked 3D sparse SLAM landmarks in front of the live camera (visualizer world).
        std::vector<glm::vec3> active_landmarks;
        std::vector<glm::vec3> sighting_ray_targets;
        std::vector<glm::vec3> sighting_ray_origins;
        glm::vec3 sighting_origin{0.0f};
        bool has_sighting_origin = false;

        struct LoopRing {
            glm::vec3 center{0.0f};
            glm::vec3 up{0.0f, 1.0f, 0.0f};
            double start_sec = 0.0;
            float max_radius = 3.0f;
        };
        std::vector<LoopRing> loop_rings;
    };

    LFS_VIS_API void setSlamLiveOverlayData(const void* owner, SlamLiveOverlayData data);
    LFS_VIS_API void clearSlamLiveOverlayData(const void* owner);
    LFS_VIS_API SlamLiveOverlayData getSlamLiveOverlayData();

} // namespace lfs::vis
