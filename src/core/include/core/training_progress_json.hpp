/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/events.hpp"
#include <nlohmann/json.hpp>

namespace lfs::core::events::state {

    inline void to_json(nlohmann::json& out, const TrainingProgress& event) {
        out = {{"iteration", event.iteration}, {"loss", event.loss},
               {"num_gaussians", event.num_gaussians}, {"is_refining", event.is_refining}};
        if (const auto& sample = event.temporal)
            out["temporal"] = {{"frame_index", sample->frame_index}, {"frame_count", sample->frame_count},
                               {"capture_seconds", sample->capture_seconds}};
    }

} // namespace lfs::core::events::state
