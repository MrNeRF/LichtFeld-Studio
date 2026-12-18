/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "visualizer/gui/video_encoder_factory.hpp"

namespace lfs::gui {

    static VideoEncoderFactory g_video_encoder_factory;

    void setVideoEncoderFactory(VideoEncoderFactory factory) {
        g_video_encoder_factory = std::move(factory);
    }

    std::unique_ptr<io::video::IVideoEncoder> createVideoEncoder() {
        return g_video_encoder_factory ? g_video_encoder_factory() : nullptr;
    }

} // namespace lfs::gui
