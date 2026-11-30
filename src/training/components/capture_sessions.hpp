/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/camera.hpp"
#include "core/error.hpp"
#include "core/exif.hpp"
#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace lfs::training {
    // The EXIF of the photograph a camera shows; the views of one photograph read their photograph's.
    [[nodiscard]] lfs::core::PhotoExif read_photograph_exif(const lfs::core::Camera& camera,
                                                            const std::filesystem::path& data_path);
    // One read per camera, spread over the hardware threads.
    [[nodiscard]] std::vector<lfs::core::PhotoExif> read_photograph_exif(
        std::span<const std::shared_ptr<lfs::core::Camera>> cameras, const std::filesystem::path& data_path);

    [[nodiscard]] std::optional<std::chrono::local_days> capture_day(const lfs::core::PhotoExif& exif);
    // YYYY-MM-DD, as --capture-day takes it.
    [[nodiscard]] std::string format_capture_day(std::chrono::local_days day);

    struct SessionImage {
        std::chrono::local_days day;
        bool training = false;
        std::optional<float> latest_loss;
    };

    struct CaptureSession {
        std::chrono::local_days day;
        int training_images = 0;
        int held_out_images = 0;
        std::optional<double> mean_loss;
        // The session's mean training loss over the median of all sessions' means.
        std::optional<double> need;
    };

    // Neediest first; sessions without a training loss follow in day order.
    [[nodiscard]] std::vector<CaptureSession> rank_capture_sessions(std::span<const SessionImage> images);

    // Takes rank_capture_sessions' order; writes nothing for fewer than two sessions.
    [[nodiscard]] lfs::Status write_capture_sessions(const std::filesystem::path& path,
                                                     std::span<const CaptureSession> sessions);

    // Color refit steps per training image of a day. It is a plateau: on two public captures, half, these and twice
    // the steps gained +2.29 / +2.38 / +2.36 dB a day (brandenburg_gate) and +2.68 / +2.93 / +2.55 dB
    // (trevi_fountain) on each day's held-out views.
    inline constexpr int kSessionRefitVisitsPerImage = 19;
    // The color rate (sh0; ShN takes a twentieth of it), held to the end. The main run's own rate and late anneal
    // (0.0029, 0.3) gained less at 19 visits: +1.84 against +2.38 dB (brandenburg_gate) and +1.38 against +2.93 dB
    // (trevi_fountain).
    inline constexpr float kSessionRefitShRate = 0.01f;
    inline constexpr float kSessionRefitLateAnneal = 1.0f;

    // The fewest held-out images a day's colors are tested on: the t bound on their gains over the main model
    // takes two.
    inline constexpr int kSessionGateViews = 2;

    struct SessionRefit {
        std::chrono::local_days day;
        int steps = 0;
        int held_out_images = 0;
    };

    // Takes rank_capture_sessions' order: every day with training images and kSessionGateViews held-out images,
    // neediest first, at visits x its training images. A day with fewer held-out images stays on the main model, as
    // nothing could show its colors beat it. Fewer than two sessions refit nothing.
    [[nodiscard]] std::vector<SessionRefit> plan_session_refits(std::span<const CaptureSession> sessions,
                                                                int visits_per_training_image);
} // namespace lfs::training
