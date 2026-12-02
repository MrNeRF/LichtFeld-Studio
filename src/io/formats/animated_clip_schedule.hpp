/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/temporal_playback.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace lfs::io::animated {
    using nlohmann::json;

    inline int64_t integer(const json& value) {
        if (!value.is_number_integer() || (value.is_number_unsigned() && value.get<uint64_t>() > INT32_MAX))
            throw std::runtime_error("Invalid animated splat timeline or row count");
        const auto v = value.get<int64_t>();
        if (v < INT32_MIN)
            throw std::runtime_error("Invalid animated splat timeline index");
        return v;
    }

    inline core::TemporalPlaybackClip clip_schedule(const json& clip, int64_t frames) {
        const auto& g = clip.at("global");
        const auto& l = clip.at("local");
        const auto& r = clip.at("render");
        const auto curve = r.value("fadeCurve", std::string("smoothstep"));
        if (curve != "linear" && curve != "smoothstep")
            throw std::runtime_error("Unsupported animated splat clip fade curve");
        core::TemporalPlaybackClip c{
            .active_start = static_cast<double>(integer(g.at("activeFrameStart"))),
            .active_end = static_cast<double>(integer(g.at("activeFrameEndExclusive"))),
            .core_start = static_cast<double>(integer(g.at("coreFrameStart"))),
            .core_end = static_cast<double>(integer(g.at("coreFrameEndExclusive"))),
            .local_origin = integer(g.at("frameStart")) - integer(l.at("frameStart")),
            .fade_in = integer(r.at("fadeInFrames")),
            .fade_out = integer(r.at("fadeOutFrames")),
            .smooth_fade = curve == "smoothstep"};
        if (!c.valid(frames))
            throw std::runtime_error("Invalid animated splat clip interval");
        const auto transition = r.value("transitionMode", c.fade_in || c.fade_out ? std::string("opacity_fade") : std::string("hard_cut"));
        if (r.value("blendMode", std::string("weighted_opacity")) != "weighted_opacity" ||
            (transition != "opacity_fade" && transition != "hard_cut") ||
            (transition == "hard_cut" && (c.fade_in || c.fade_out)))
            throw std::runtime_error("Unsupported animated splat clip compositing or transition");
        return c;
    }

} // namespace lfs::io::animated
