/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mcp/mcp_protocol.hpp"

namespace lfs::vis {
    class Visualizer;
}

namespace lfs::app {

    [[nodiscard]] inline lfs::mcp::McpToolInputSchema
    camera_selection_start_input_schema() {
        using json = nlohmann::json;
        return {
            .type = "object",
            .properties = json{
                {"operation", {{"type", "string"}, {"enum", json::array({"enable_all", "disable_all", "invert", "random", "every_n", "distinct", "cropbox_visibility", "blurry"})}}},
                {"camera_group", {{"type", "string"}}},
                {"percentage", {{"type", "number"}, {"minimum", 0}, {"maximum", 100}}},
                {"every_n", {{"type", "integer"}, {"minimum", 1}, {"maximum", 1'000'000}}},
                {"overlap", {{"type", "number"}, {"minimum", 0}, {"maximum", 100}}},
                {"coverage", {{"type", "number"}, {"minimum", 0}, {"maximum", 100}}},
                {"cropbox", {{"type", "string"}}},
                {"sharpness_threshold", {{"type", "number"}, {"minimum", 0}, {"maximum", 100}}},
            },
            .required = {"operation", "camera_group"},
        };
    }

    void register_gui_scene_tools(lfs::vis::Visualizer* viewer);
    void register_gui_scene_resources(lfs::vis::Visualizer* viewer);

} // namespace lfs::app
