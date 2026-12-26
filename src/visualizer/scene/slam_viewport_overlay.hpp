/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"
#include "core/export.hpp"
#include "core/uuid.hpp"

#include <glm/glm.hpp>
#include <optional>
#include <vector>

namespace lfs::core {
    class Scene;
}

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
        core::Uuid root_uuid;
        float map_scale_unit = 1.0f;
        float scale_unit = 1.0f;
        SlamVisualOptions options{};

        struct LiveFrustum {
            core::Uuid camera_uuid;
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

        // Stored in map coordinates, resolved to visualizer world coordinates when read.
        std::vector<std::vector<glm::vec3>> trajectory_segments;
        // Optional per-segment RGB override (aligned with trajectory_segments) for clip/group coloring.
        std::vector<std::optional<glm::vec3>> trajectory_segment_colors;

        // Landmark positions and ray targets are stored in map coordinates.
        std::vector<glm::vec3> active_landmarks;
        struct SightingRay {
            glm::vec3 target;
            unsigned lens_index;
            glm::vec3 origin{0.0f};
        };
        std::vector<SightingRay> sighting_rays;

        struct LoopRing {
            glm::vec3 center{0.0f};
            double start_sec = 0.0;
            float max_radius = 3.0f;
        };
        std::vector<LoopRing> loop_rings;
    };

    LFS_VIS_API void setSlamLiveOverlayData(const void* owner, SlamLiveOverlayData data);
    LFS_VIS_API void clearSlamLiveOverlayData(const void* owner);
    float slamOverlayWorldScale(const glm::mat4& world);
    bool resolveSlamFrustumPose(const core::Scene& scene, SlamLiveOverlayData::LiveFrustum& frustum);
    LFS_VIS_API SlamLiveOverlayData getSlamLiveOverlayData(const core::Scene& scene);

} // namespace lfs::vis
