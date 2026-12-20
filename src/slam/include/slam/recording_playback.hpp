/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <array>
#include <core/tensor.hpp>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <io/video/video_color.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <slam/recording.hpp>
#include <string>

namespace lfs::slam {

    struct RecordingPlaybackSnapshot {
        uint64_t revision = 0;
        bool running = false;
        bool loading = false;
        bool paused = true;
        bool finished = false;
        size_t lens_count = 0;
        double timestamp = 0.0;
        double duration = 0.0;
        std::array<core::Tensor, 2> preview{};
        std::array<int64_t, 2> source_pts{std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min()};
        std::array<int, 2> stream_indices{-1, -1};
        std::array<int32_t, 2> source_time_base_num{};
        std::array<int32_t, 2> source_time_base_den{1, 1};
        int64_t pair_skew_ns = 0;
        std::string error;
    };

    class RecordingPlayback {
    public:
        explicit RecordingPlayback(std::function<void()> on_update = {});
        ~RecordingPlayback();
        RecordingPlayback(const RecordingPlayback&) = delete;
        RecordingPlayback& operator=(const RecordingPlayback&) = delete;

        void open(const std::filesystem::path& video, CameraVendor vendor = CameraVendor::Auto, int width = 640, bool allow_proxy = false);
        void open(const std::filesystem::path& video, CameraVendor vendor, int width, bool allow_proxy,
                  std::optional<PackedFisheyeSource> packed, bool assume_equirectangular = false,
                  io::video::VideoColorOptions color = io::video::VideoColorOptions::hdrToSdr(),
                  std::shared_ptr<const io::video::VideoStreamColorTable> resolved_colors = nullptr,
                  bool exact_video_times = false);
        void play();
        void pause();
        void seek(double timestamp, bool approximate = false);
        void stop();
        void close();
        [[nodiscard]] bool hasPendingSeek(uint64_t displayed_revision) const;
        [[nodiscard]] std::shared_ptr<const RecordingPlaybackSnapshot> snapshot() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::slam
