/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <glm/glm.hpp>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace lfs::vis::gui {

    // CPU side of the font atlas used for text drawn over the viewport. Glyphs are
    // rasterized the first time a text needs them, so any script covered by the font
    // chain works without baking whole Unicode blocks up front. Holds no GPU state:
    // the owner uploads what takeUploads() returns.
    class LFS_VIS_API OverlayFontAtlas {
    public:
        struct Glyph {
            glm::ivec2 pos_px{0}; // top-left inside the atlas
            glm::ivec2 size_px{0};
            glm::vec2 bearing_px{0.0f}; // x = bitmap_left, y = bitmap_top (positive up)
            float advance_px = 0.0f;
            bool substitute = false; // no font has the character; shows a replacement
            bool unplaced = false;   // the atlas was full; only the metrics are valid
        };

        struct GlyphUpload {
            glm::ivec2 pos_px{0};
            glm::ivec2 size_px{0};
            std::vector<std::uint8_t> rgba;
        };

        struct Uploads {
            bool clear_texture = false; // zero the whole texture before copying the glyphs
            std::vector<GlyphUpload> glyphs;
        };

        OverlayFontAtlas();
        ~OverlayFontAtlas();
        OverlayFontAtlas(const OverlayFontAtlas&) = delete;
        OverlayFontAtlas& operator=(const OverlayFontAtlas&) = delete;

        // The first font must load. Later ones are fallbacks, tried in order and only
        // read from disk once a character is missing from every font before them.
        // texture_size 0 picks a size that suits pixel_size.
        [[nodiscard]] bool load(std::span<const std::filesystem::path> fonts, float pixel_size,
                                int texture_size = 0);
        void unload();

        [[nodiscard]] bool valid() const;
        [[nodiscard]] float pixelSize() const;
        [[nodiscard]] int textureSize() const;

        [[nodiscard]] glm::vec2 measure(std::string_view text, float size_px);

        // Makes room for every glyph in texts. Call once per frame before forEachGlyph:
        // a full atlas is restarted here, which invalidates earlier glyph positions.
        void prepare(std::span<const std::string_view> texts);
        [[nodiscard]] Uploads takeUploads();
        // Forces the next takeUploads() to start over, e.g. after a failed upload.
        void restart();

        void forEachGlyph(std::string_view text, const std::function<void(const Glyph&)>& visit);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::vis::gui
