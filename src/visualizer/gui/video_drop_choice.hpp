/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/event_bridge/localization_manager.hpp"
#include "core/modal_request.hpp"

#include <string>
#include <vector>

namespace lfs::vis::gui {

    struct VideoDropChoice {
        std::string extract_label;
        std::string capture_label;
        std::vector<core::ModalButtonSpec> buttons;
    };

    // The first button is also the one Enter presses.
    [[nodiscard]] inline VideoDropChoice makeVideoDropChoice() {
        VideoDropChoice choice{
            .extract_label = LOC("video_extractor.title"),
            .capture_label = LOC("capture.panel_title"),
            .buttons = {},
        };
        choice.buttons = {{choice.capture_label, "primary"}, {choice.extract_label, "secondary"}, {LOC("common.cancel"), "secondary"}};
        return choice;
    }

} // namespace lfs::vis::gui
