/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "recording_metadata.hpp"

#include <slam/session.hpp>

#include <chrono>
#include <filesystem>
#include <functional>
#include <stop_token>

namespace lfs::slam {

    // Runs a live LiDAR-Inertial-Visual SLAM session from a Tersus MVP-S1 MCAP capture.
    // Streams IMU, LiDAR, and stereo fisheye images, publishes live metric colorized point
    // clouds and camera frustums into Snapshot, optimizes revisiting submap loop closures,
    // runs optional LiDAR-anchored visual refinement, and populates calibrated camera views
    // for downstream COLMAP / 3DGS export.
    //
    // If options.camera_image_directory is empty and camera frames are staged, a unique
    // per-run temporary directory is created and returned via owned_temp_dir (caller owns
    // cleanup after any export completes). Never writes into the input capture directory.
    void runLidarInertialSession(
        const Options& options,
        const RecordingMetadata& metadata,
        Snapshot& state,
        std::stop_token stop,
        std::chrono::steady_clock::time_point started,
        const std::function<void(Snapshot&)>& publish,
        const std::function<void(std::stop_token)>& wait_if_paused,
        std::filesystem::path* owned_temp_dir = nullptr);

} // namespace lfs::slam
