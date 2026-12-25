/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "sequencer/sequencer_controller.hpp"
#include <optional>

namespace lfs::vis {
    struct PlySourceTransport {
        core::Uuid uuid;
        size_t requested_frame = 0;
        size_t frame_count = 0;
        float fps = DEFAULT_SEQUENCE_FPS;
        bool playing = false;
        LoopMode loop = LoopMode::ONCE;
        bool reverse = false;
        bool numbered_sequence = false;
        bool operator==(const PlySourceTransport&) const = default;
    };

    struct PlySourceTransportCommand {
        std::optional<size_t> frame;
        std::optional<float> fps;
        std::optional<LoopMode> loop;
        std::optional<bool> reverse;
        bool toggle = false;
        std::optional<bool> playing;
    };
} // namespace lfs::vis
