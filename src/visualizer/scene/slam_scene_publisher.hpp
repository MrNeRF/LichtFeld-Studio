/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"
#include "slam_live_visuals_cuda.hpp"
#include "slam_viewport_overlay.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace lfs::core {
    class Scene;
}

namespace lfs::slam {
    class Session;
    struct Snapshot;
} // namespace lfs::slam

namespace lfs::vis {

    struct SlamPresentationReceipt {
        uint64_t consumed_ns = 0;
        uint64_t presented_ns = 0;
        size_t camera_frame = 0;
        uint64_t map_version = 0;
        uint64_t surface_revision = 0;
        size_t surface_points = 0;
        bool surface_visible = false;
    };

    struct SlamRenderCacheStats {
        bool has_manager_stats = false;
        uint64_t merge_builds = 0;
        uint64_t cache_hits = 0;
        double merge_build_seconds = 0.0;
        uint64_t device_bytes_moved = 0;
        uint64_t append_device_bytes = 0;
        uint64_t pose_device_bytes = 0;
        uint64_t visibility_device_bytes = 0;
        uint64_t deletion_rebuild_bytes = 0;

        uint64_t depth_sequence = 0;
        uint64_t depth_generation = 0;
        uint64_t depth_append_publications = 0;
        uint64_t depth_reset_publications = 0;
        size_t depth_update_points = 0;
        size_t depth_upload_bytes = 0;
        uint64_t held_bulk_updates = 0;
        uint64_t displayed_map_version = 0;
        uint64_t displayed_surface_revision = 0;
        uint64_t displayed_surface_map_version = 0;
        uint64_t displayed_surface_completed_ns = 0;
        size_t camera_nodes = 0;
        size_t trajectory_points = 0;
        uint64_t trajectory_sequence = 0;
        uint64_t trajectory_generation = 0;
        uint64_t trajectory_append_publications = 0;
        uint64_t trajectory_reset_publications = 0;
        uint64_t trajectory_decimation_builds = 0;
        size_t trajectory_update_points = 0;
        size_t trajectory_upload_bytes = 0;
        size_t trajectory_upload_bytes_total = 0;
        std::string trajectory_uuid;
        std::string root_uuid;
        std::string surface_uuid;
        uint64_t publication_consumed_ns = 0;
        uint64_t publication_presented_ns = 0;
        size_t displayed_surface_points = 0;
        bool surface_node_present = false;
        bool surface_shares_snapshot_storage = false;
        bool surface_node_visible = false;
    };

    struct SlamViewportState {
        std::array<float, 3> center{0.0f, 0.0f, 0.0f};
        std::array<float, 3> forward{0.0f, 0.0f, 1.0f};
        std::array<float, 3> up{0.0f, 1.0f, 0.0f};
        double camera_span = 1.0;
        float scene_scale_unit = 1.0f;
        bool ceiling_cutaway_active = false;
        size_t loop_closures = 0;
        bool has_path_bounds = false;
        std::array<float, 3> map_center{0.0f, 0.0f, 0.0f};
        std::array<float, 3> map_min{0.0f, 0.0f, 0.0f};
        std::array<float, 3> map_max{0.0f, 0.0f, 0.0f};
        std::optional<float> fit_fov;
        std::string root_uuid;
    };

    enum class SlamCameraColorMode : uint8_t {
        Default = 0,
        ByClip = 1,
        ByGroup = 2,
    };

    LFS_VIS_API std::array<std::array<float, 3>, 2> slamPointBounds(const core::Tensor& points);
    // O(N log N) curvature-preserving trajectory decimation (spatial anchors + Visvalingam-Whyatt)
    // keeping <= budget vertices.
    LFS_VIS_API std::vector<size_t> decimateSlamTrajectoryIndices(
        const std::vector<glm::vec3>& points,
        const std::vector<uint8_t>& forced_keep,
        size_t budget = 900);
    // Monotonic [0.42, 1.0] sparse point brightness modulation from track length & parallax.
    LFS_VIS_API float slamSparseSupportFactor(int32_t track_length, float parallax_deg) noexcept;
    // Normalized [0.0, 1.0] landmark support score from track length & parallax.
    LFS_VIS_API float slamLandmarkSupportScore(int32_t track_length, float parallax_deg) noexcept;

    // GUI-thread publisher bridging immutable SLAM worker snapshots into the visualizer Scene.
    class LFS_VIS_API SlamScenePublisher {
    public:
        explicit SlamScenePublisher(bool record_presentations = false);
        ~SlamScenePublisher();

        SlamScenePublisher(SlamScenePublisher&&) noexcept;
        SlamScenePublisher& operator=(SlamScenePublisher&&) noexcept;
        SlamScenePublisher(const SlamScenePublisher&) = delete;
        SlamScenePublisher& operator=(const SlamScenePublisher&) = delete;

        bool publish(const slam::Session& session, bool publish_dense = true);
        bool publishSnapshot(const std::shared_ptr<const slam::Snapshot>& snapshot, core::Scene& scene,
                             bool publish_dense = true);

        // Synchronize proposed Step-5 dataset cameras as standard COLMAP frustum nodes in the viewport.
        // Pass std::nullopt for selected_ids to show all eligible candidate cameras.
        size_t syncProposedCameras(const slam::Session& session,
                                   const std::optional<std::vector<uint32_t>>& selected_ids = std::nullopt);
        size_t syncProposedCameras(const std::shared_ptr<const slam::Snapshot>& snapshot,
                                   core::Scene& scene,
                                   const std::optional<std::vector<uint32_t>>& selected_ids = std::nullopt);

        // Advance time-dependent GPU visual effects (cyan scan-wavefront fade, loop-closure rings).
        // Returns true while any visual animation remains active.
        bool tickVisuals();

        // GUI-thread snapshot of user placement relative to the published gravity alignment.
        // Column-major matrix, or nullopt when there is no placed SLAM root.
        [[nodiscard]] std::optional<std::array<double, 16>> datasetOutputTransform(const core::Scene& scene) const;
        [[nodiscard]] std::string name() const;
        [[nodiscard]] bool lidarColor() const;
        void setLidarColor(bool enabled);

        [[nodiscard]] bool transient() const;
        void setTransient(bool enabled);

        [[nodiscard]] SlamColorMode colorMode() const;
        void setColorMode(SlamColorMode mode);

        [[nodiscard]] SlamCutawayMode cutawayMode() const;
        void setCutawayMode(SlamCutawayMode mode);
        [[nodiscard]] bool ceilingCutawayActive() const;

        [[nodiscard]] SlamVisualOptions visualOptions() const;
        void setVisualOptions(const SlamVisualOptions& options);

        [[nodiscard]] SlamCameraColorMode cameraColorMode() const;
        void setCameraColorMode(SlamCameraColorMode mode);

        void setTimelineHoverTime(std::optional<double> timestamp);
        void setHoveredLoopArc(std::optional<std::pair<double, double>> arc);
        void setHoveredLegendBucket(std::optional<int> bucket);

        // Release resident GPU/host caches held by the publisher (e.g. after trainer handoff).
        void releaseGpuResources();

        [[nodiscard]] std::vector<SlamPresentationReceipt> presentationReceipts() const;
        [[nodiscard]] SlamRenderCacheStats renderCacheStats() const;
        [[nodiscard]] std::optional<SlamViewportState> viewportState() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::vis
