/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace lfs::training {

    // Green to red camera colors over the 5th to 95th percentile of the losses, so one bad photo cannot squeeze all
    // others into the same green. Entries with a non-zero `outlier_flags[i]` turn magenta and leave the range alone.
    void compute_robust_camera_loss_colors(
        std::span<const float> losses,
        std::vector<std::array<float, 3>>& out_colors,
        std::vector<std::uint8_t>& out_valid,
        std::span<const std::uint8_t> outlier_flags = {});

    struct CameraPoseMeta {
        int uid = -1;
        int photograph_uid = -1; // views of one photograph are never each other's neighbors
        std::array<float, 3> position{0.0f, 0.0f, 0.0f};
        std::array<float, 3> forward{0.0f, 0.0f, 1.0f};
        int capture_day_bucket = -1;
        std::string image_name; // names the view in the summary; its uid does when empty
    };

    // One record of gpu_ops::CameraLossUpdate, as TrainingImageOps::camera_loss writes it.
    struct CameraLossRecord {
        float latest = -1.0f;
        float ema = -1.0f;
        float trend_fast = -1.0f;
        float trend_slow = -1.0f;
        std::uint32_t visits = 0u;
    };

    // The loss trend of one view: a fast and a slow running mean over its visits.
    struct CameraLossSample {
        float ema_fast = -1.0f;
        float ema_slow = -1.0f;
        std::uint32_t visit_count = 0u;
    };

    // Finds training photos that do not fit the rest of the capture: blurred, occluded or damaged ones. A view is
    // flagged when its loss stands out from its pose neighbors or stopped falling while the other hard views still
    // improve, in two checks in a row. For display and the log only: nothing here changes how a view is trained.
    class CameraOutlierDetector {
    public:
        explicit CameraOutlierDetector(std::span<const CameraPoseMeta> cameras);
        // Logs the summary of a run that ended early.
        ~CameraOutlierDetector();
        CameraOutlierDetector(const CameraOutlierDetector&) = delete;
        CameraOutlierDetector& operator=(const CameraOutlierDetector&) = delete;

        [[nodiscard]] std::size_t camera_count() const noexcept { return neighbors_.size(); }
        // About one new visit per view passes between two checks.
        [[nodiscard]] bool check_due(const std::size_t iter) const noexcept { return iter >= next_check_iter_; }

        // `samples` holds one entry per camera, in constructor order, as of step `iter`. Ignored when no check is due.
        void evaluate(std::span<const CameraLossSample> samples, std::size_t iter);

        // Forgets every loss trend and flag, for a change of training resolution at step `iter`.
        void reset_baseline(std::size_t iter);

        [[nodiscard]] std::span<const std::uint8_t> confirmed_outlier_flags() const noexcept { return confirmed_; }

        // One line with the views flagged at any point of the run, also when there are none.
        void log_outlier_summary() noexcept;

    private:
        struct Neighbors {
            std::vector<std::size_t> cameras;
            float confidence = 0.0f; // 0 for a view too far from the others to be compared with them
        };

        void build_pose_neighbors(std::span<const CameraPoseMeta> cameras);

        std::size_t check_interval_ = 0;
        std::size_t next_check_iter_ = 0;
        std::vector<Neighbors> neighbors_;
        std::vector<std::string> names_;

        std::vector<float> previous_z_; // NaN before a view's first check
        std::vector<int> streak_;
        std::vector<std::uint8_t> confirmed_;
        std::vector<std::uint8_t> ever_confirmed_;
        std::size_t checks_ = 0;
        bool summary_logged_ = false;
    };

} // namespace lfs::training
