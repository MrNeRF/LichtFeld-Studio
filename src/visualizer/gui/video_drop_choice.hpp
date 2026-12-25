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

    // The first button is also the one Enter presses. Capture leads, unless the
    // separate Video Frame Extractor and Camera Tracking windows are preferred.
    [[nodiscard]] inline VideoDropChoice makeVideoDropChoice(const bool legacy_windows) {
        VideoDropChoice choice{
            .extract_label = LOC("video_extractor.title"),
            .capture_label = legacy_windows ? LOC("slam.panel_title") : LOC("capture.panel_title"),
            .buttons = {},
        };
        const auto& first = legacy_windows ? choice.extract_label : choice.capture_label;
        const auto& second = legacy_windows ? choice.capture_label : choice.extract_label;
        choice.buttons = {{first, "primary"}, {second, "secondary"}, {LOC("common.cancel"), "secondary"}};
        return choice;
    }

} // namespace lfs::vis::gui
