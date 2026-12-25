/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "components/capture_sessions.hpp"
#include "core/error.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "metrics/metrics.hpp"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <unordered_map>
#include <vector>

namespace lfs::training {
    class Trainer;

    // After a run over two or more capture days, each day's colors are trained again on that day's photos alone,
    // with the geometry of the final splat fixed, and written as sessions/<day>.ply beside the main export where they
    // beat the main model on the day's own held-out views at 97.5 % confidence (SessionGate).
    struct SessionColors {
        lfs::core::param::TrainingParameters params;
        std::filesystem::path folder;
        // Host copy of the rows the main export writes.
        lfs::core::SplatData final_model;
        std::vector<SessionRefit> refits;
        // The main model's PSNR on each held-out view at the run's last step, by image name.
        std::unordered_map<std::string, float> main_view_psnr;
    };

    // A day's colors against the main model over the day's held-out views that both scored: the mean PSNR gain and
    // its one-sided 97.5 % Student t lower bound. A day ships only where that bound is above 0.
    struct SessionGate {
        int views = 0;
        double mean_gain = 0.0;
        double lower_bound = -std::numeric_limits<double>::infinity();

        [[nodiscard]] bool ships() const { return views >= kSessionGateViews && lower_bound > 0.0; }
    };

    [[nodiscard]] SessionGate gate_session(std::span<const ViewMetrics> day_views,
                                           const std::unordered_map<std::string, float>& main_view_psnr);

    // Before the main trainer shuts down. Nothing when session colors are off, the photos span fewer than two capture
    // days, no day has held-out photos, the run has no evaluation at its last step, or the run refined camera poses
    // (a child loads the photos' own poses). `export_params` names the folder the main export went to.
    [[nodiscard]] lfs::Result<std::optional<SessionColors>> prepare_session_colors(
        const Trainer& trainer, const lfs::core::param::TrainingParameters& export_params);

    // A child keeps what decides the photos, the cameras and the training; it writes no file and changes no row.
    [[nodiscard]] lfs::core::param::TrainingParameters session_child_parameters(
        const lfs::core::param::TrainingParameters& main, const SessionRefit& refit, int64_t rows);

    // Upper bound on one session file, from the rows and attributes the PLY writer exports.
    [[nodiscard]] uint64_t session_file_bytes(const lfs::core::SplatData& model);

    // Called before each day's child with the day's 1-based position among `days`.
    using SessionDayStarted = std::function<void(const SessionRefit& refit, size_t day, size_t days)>;

    // After the main trainer has left the device. Checks free space for every file before the first is written,
    // then trains the days neediest first and writes each one its SessionGate ships. Each
    // child runs in a DetachedScope: the application sees only `on_day`, and reaches the day through CommandCenter's
    // session colors control. A stop ends the phase; files already written stay whole. `free_bytes` overrides the
    // free space the folder reports.
    [[nodiscard]] lfs::Status run_session_colors(const SessionColors& session_colors, std::stop_token stop = {},
                                                 const SessionDayStarted& on_day = {},
                                                 std::optional<uint64_t> free_bytes = std::nullopt);

    // For a caller that keeps the main trainer, as the GUI does so the finished run can still be saved and resumed:
    // its Adam moments wait on the host through the days and come back on every exit, so the days get the device the
    // main run had.
    [[nodiscard]] lfs::Status run_session_colors_beside(Trainer& main, const SessionColors& session_colors,
                                                        std::stop_token stop = {},
                                                        const SessionDayStarted& on_day = {});
} // namespace lfs::training
