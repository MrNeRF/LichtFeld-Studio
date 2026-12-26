/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "engine/camera_model.hpp"
#include "engine/geometry.hpp"
#include "engine/map.hpp"

#include <optional>
#include <utility>
#include <vector>

namespace lfs::slam::engine {

    enum class InitStatus : uint8_t {
        None = 0,
        WaitingForFeatures,
        RefPromotedSharper,
        WaitingForMotion,
        WaitingForSharperCommit,
        Initialized,
    };

    struct InitResult {
        bool initialized = false;
        bool metric_scale = false;
        InitStatus status = InitStatus::None;
        uint32_t sharp_promotions = 0;
        FrameData ref_frame;
        SE3 curr_pose_cw; // relative to ref_frame at Identity
        struct InitialPoint {
            uint32_t ref_obs_idx = 0;
            uint32_t curr_obs_idx = 0;
            Eigen::Vector3d world_pos = Eigen::Vector3d::Zero();
            int32_t ref_partner_idx = -1;
            int32_t curr_partner_idx = -1;
        };
        std::vector<InitialPoint> points;
        std::vector<std::pair<int, int>> raw_matches; // (ref_obs, curr_obs) for live match preview
        double median_parallax_deg = 0.0;
        int frames_spanned = 0;
    };

    class Initializer {
    public:
        explicit Initializer(const CameraModel& camera);

        void reset();
        [[nodiscard]] bool hasReference() const { return has_ref_; }
        [[nodiscard]] const FrameData& referenceFrame() const { return ref_frame_; }

        // Attempt to initialize map from incoming frame; returns initialized=true once
        // sufficient parallax & geometrically verified triangulated landmarks exist.
        [[nodiscard]] InitResult tryInitialize(const FrameData& curr_frame);

    private:
        CameraModel camera_;
        bool has_ref_ = false;
        FrameData ref_frame_;
        size_t frames_since_ref_ = 0;
        size_t low_parallax_wait_frames_ = 0;
        size_t sharp_commit_wait_frames_ = 0;
        uint32_t ref_sharp_promotions_ = 0;
    };

} // namespace lfs::slam::engine
