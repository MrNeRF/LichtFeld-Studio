/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "io/video/video_color.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace lfs::io {

    class LFS_MEDIA_API VideoPlayer {
    public:
        VideoPlayer();
        ~VideoPlayer();

        VideoPlayer(const VideoPlayer&) = delete;
        VideoPlayer& operator=(const VideoPlayer&) = delete;

        bool open(const std::filesystem::path& path);
        void close();
        bool isOpen() const;

        void togglePlayPause();
        bool isPlaying() const;

        void seek(double seconds);
        void seekPreview(double seconds, bool approximate);
        [[nodiscard]] bool hasPendingPreviewUpdate() const;
        bool rerenderCurrentFrame();
        void stepForward();
        void stepBackward();

        // Update playback, returns true if frame changed
        bool update(double delta_seconds);

        // Get current frame as RGB or RGBA data (call after update returns true).
        const uint8_t* currentFrameData() const;
        int currentFrameChannels() const;
        bool currentFrameHasGpuRotation() const;
        int width() const;
        int height() const;
        int sourceWidth() const;
        int sourceHeight() const;

        double currentTime() const;
        double duration() const;
        double fps() const;

        // Detected rotation from video metadata (0, 90, 180, 270)
        int rotation() const;

        // HDR detection
        bool isHdr() const;
        bool isHdrConversionSupported();
        std::string hdrInfo() const;
        // The HDR format and built-in Log profile the open video declares.
        [[nodiscard]] video::VideoSourceColor sourceColor() const;
        void setHdrToSdr(bool enabled);
        // Replaces setHdrToSdr() for callers that also need Log conversions and .cube LUTs.
        void setColorOptions(const video::VideoColorOptions& options);
        void setPreviewRotation(int degrees);
        std::string takeError();

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::io
