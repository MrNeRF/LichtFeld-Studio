/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "media/hdr_tonemap.hpp"

#include <cstdint>
#include <filesystem>
#include <string>

struct AVCodecParameters;
struct AVFormatContext;
struct AVFrame;

namespace lfs::io::video {

    struct VideoMetadata {
        int stream_index = -1;
        int rotation = 0;
        double fps = 30.0;
        double duration = 0.0;
        int64_t total_frames = 0;
        bool untimed_stream = false;
        bool is_hdr = false;
        bool has_dolby_vision = false;
        bool dolby_vision_single_layer = false;
        HdrFormat hdr_format = HdrFormat::SDR;
        std::string log_profile; // built-in Log profile, filled by probeVideoFileMetadata() only
    };

    LFS_MEDIA_API void readVideoHdrMetadata(const AVCodecParameters* parameters, VideoMetadata& metadata);
    LFS_MEDIA_API void inheritHdrStreamColorimetry(AVFrame* frame, const AVCodecParameters* parameters,
                                                   HdrFormat format);

    // Reads stream-level metadata from an already opened demuxer. It does not configure a
    // decoder, create a CUDA context, or decode a preview frame.
    [[nodiscard]] LFS_MEDIA_API bool probeVideoMetadata(AVFormatContext* context, VideoMetadata& metadata,
                                                        std::string& error);

    // Opens and closes a demuxer around probeVideoMetadata().
    [[nodiscard]] LFS_MEDIA_API bool probeVideoFileMetadata(const std::filesystem::path& path,
                                                            VideoMetadata& metadata, std::string& error);

} // namespace lfs::io::video
