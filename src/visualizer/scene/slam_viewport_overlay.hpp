/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"
#include "core/export.hpp"
#include "core/uuid.hpp"

#include <cstdint>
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
        bool live_camera_ghost = false;
        float transition_alpha = 1.0f;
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
        struct TrajectorySegmentMeta {
            std::optional<glm::vec3> color;
            int color_bucket = -1;
            float color_blend = 1.0f;
            bool is_gap_bridge = false;
        };
        std::vector<TrajectorySegmentMeta> trajectory_segment_meta;
        // Per-vertex trouble flags (aligned with trajectory_segments): 1 = high fit error / weak stretch.
        std::vector<std::vector<uint8_t>> trajectory_vertex_trouble;
        // Per-edge trouble flags (aligned with trajectory_segments, size = segment.size() - 1):
        // 1 iff any original pose in the edge's index interval [prev_kept, cur_kept] was troubled.
        std::vector<std::vector<uint8_t>> trajectory_edge_trouble;
        std::optional<int> hovered_legend_bucket;
        std::optional<glm::vec3> timeline_hover_point;

        // Landmark positions and ray targets are stored in map coordinates.
        struct ActiveLandmark {
            glm::vec3 position{0.0f};
            float support = 1.0f;
        };
        std::vector<ActiveLandmark> active_landmarks;
        struct SightingRay {
            glm::vec3 target{0.0f};
            unsigned lens_index = 0;
            glm::vec3 origin{0.0f};
            float support = 1.0f;
            bool tracked_association = false;
        };
        std::vector<SightingRay> sighting_rays;

        struct LoopClosureCue {
            glm::vec3 earlier_pos{0.0f};
            glm::vec3 current_pos{0.0f};
            bool has_paired_endpoints = false;
            double start_sec = 0.0;
            float duration_sec = 1.05f;
            bool persistent_hover = false;
        };
        std::vector<LoopClosureCue> loop_cues;
    };

    LFS_VIS_API void setSlamLiveOverlayData(const void* owner, SlamLiveOverlayData data);
    LFS_VIS_API void clearSlamLiveOverlayData(const void* owner);
    float slamOverlayWorldScale(const glm::mat4& world);
    bool resolveSlamFrustumPose(const core::Scene& scene, SlamLiveOverlayData::LiveFrustum& frustum);
    LFS_VIS_API SlamLiveOverlayData getSlamLiveOverlayData(const core::Scene& scene);

} // namespace lfs::vis
