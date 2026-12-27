/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/overlay_font_atlas.hpp"

#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <RmlUi/Core/StringUtilities.h>
#include <algorithm>
#include <cstddef>
#include <fstream>
#include <ft2build.h>
#include <tuple>
#include <unordered_map>
#include <utility>
#include FT_FREETYPE_H

namespace lfs::vis::gui {

    namespace {
        constexpr int kPad = 1;
        constexpr char32_t kReplacement = 0xFFFD;

        // Characters that never have ink of their own: controls, zero-width marks,
        // variation selectors and the byte order mark.
        [[nodiscard]] bool isInvisible(const char32_t code) {
            return code < 0x20 || (code >= 0x7F && code < 0xA0) || code == 0xAD ||
                   (code >= 0x200B && code <= 0x200F) || (code >= 0x202A && code <= 0x202E) ||
                   (code >= 0x2060 && code <= 0x2064) || (code >= 0xFE00 && code <= 0xFE0F) ||
                   code == 0xFEFF;
        }

        [[nodiscard]] std::vector<std::byte> readFile(const std::filesystem::path& path) {
            std::vector<std::byte> bytes;
            std::ifstream file(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
            if (!file)
                return bytes;
            const auto size = file.tellg();
            if (size <= 0)
                return bytes;
            file.seekg(0, std::ios::beg);
            bytes.resize(static_cast<std::size_t>(size));
            if (!file.read(reinterpret_cast<char*>(bytes.data()), size))
                bytes.clear();
            return bytes;
        }
    } // namespace

    struct OverlayFontAtlas::Impl {
        struct Font {
            std::filesystem::path path;
            std::vector<std::byte> bytes; // FreeType reads from here for the life of the face
            FT_Face face = nullptr;
            bool attempted = false;
        };

        FT_Library library = nullptr;
        std::vector<Font> fonts;
        std::unordered_map<char32_t, Glyph> glyphs;
        Uploads uploads;
        FT_UInt pixel_size = 0;
        int texture_size = 0;
        glm::ivec2 pen{kPad};
        int row_height = 0;

        ~Impl() {
            for (auto& font : fonts) {
                if (font.face)
                    FT_Done_Face(font.face);
            }
            if (library)
                FT_Done_FreeType(library);
        }

        [[nodiscard]] FT_Face face(Font& font) {
            if (font.attempted)
                return font.face;
            font.attempted = true;
            font.bytes = readFile(font.path);
            if (font.bytes.empty() ||
                FT_New_Memory_Face(library, reinterpret_cast<const FT_Byte*>(font.bytes.data()),
                                   static_cast<FT_Long>(font.bytes.size()), 0, &font.face) != 0) {
                LOG_WARN("Overlay font atlas: could not load {}", lfs::core::path_to_utf8(font.path));
                font.face = nullptr;
                font.bytes = {};
                return nullptr;
            }
            FT_Set_Pixel_Sizes(font.face, 0, pixel_size);
            return font.face;
        }

        [[nodiscard]] std::pair<FT_Face, FT_UInt> find(const char32_t code) {
            for (auto& font : fonts) {
                FT_Face const candidate = face(font);
                if (!candidate)
                    continue;
                if (const FT_UInt index = FT_Get_Char_Index(candidate, code); index != 0)
                    return {candidate, index};
            }
            return {nullptr, 0};
        }

        const Glyph& glyph(const char32_t code) {
            if (const auto it = glyphs.find(code); it != glyphs.end())
                return it->second;

            auto [source, index] = find(code);
            Glyph out;
            if (!source) {
                out.substitute = true;
                std::tie(source, index) = find(kReplacement);
                if (!source) // glyph 0 is the font's own "missing" box
                    source = face(fonts.front());
            }
            if (source && FT_Load_Glyph(source, index, FT_LOAD_RENDER) == 0)
                place(*source->glyph, out);
            return glyphs.emplace(code, out).first->second;
        }

        void place(const FT_GlyphSlotRec& slot, Glyph& out) {
            const glm::ivec2 size(static_cast<int>(slot.bitmap.width), static_cast<int>(slot.bitmap.rows));
            out.size_px = size;
            out.bearing_px = {static_cast<float>(slot.bitmap_left), static_cast<float>(slot.bitmap_top)};
            out.advance_px = static_cast<float>(slot.advance.x) / 64.0f;
            if (size.x == 0 || size.y == 0)
                return;

            if (pen.x + size.x + kPad > texture_size) {
                pen = {kPad, pen.y + row_height + kPad};
                row_height = 0;
            }
            if (pen.x + size.x + kPad > texture_size || pen.y + size.y + kPad > texture_size) {
                out.unplaced = true;
                return;
            }

            GlyphUpload upload{.pos_px = pen, .size_px = size, .rgba = {}};
            upload.rgba.resize(static_cast<std::size_t>(size.x) * static_cast<std::size_t>(size.y) * 4u, 255);
            for (int y = 0; y < size.y; ++y) {
                const std::uint8_t* const src = slot.bitmap.buffer + y * slot.bitmap.pitch;
                for (int x = 0; x < size.x; ++x)
                    upload.rgba[static_cast<std::size_t>(y * size.x + x) * 4u + 3u] = src[x];
            }
            uploads.glyphs.push_back(std::move(upload));

            out.pos_px = pen;
            pen.x += size.x + kPad;
            row_height = std::max(row_height, size.y);
        }

        void restart() {
            glyphs.clear();
            uploads = {.clear_texture = true, .glyphs = {}};
            pen = glm::ivec2(kPad);
            row_height = 0;
        }

        template <typename Visit>
        void visit(const std::string_view text, Visit&& on_glyph) {
            const char* const begin = text.data();
            for (Rml::StringIteratorU8 it(begin, begin, begin + text.size()); it; ++it) {
                auto code = static_cast<char32_t>(*it);
                if (code == 0 && *it.get() != '\0')
                    code = kReplacement; // malformed UTF-8
                if (!isInvisible(code))
                    on_glyph(glyph(code));
            }
        }
    };

    OverlayFontAtlas::OverlayFontAtlas() = default;
    OverlayFontAtlas::~OverlayFontAtlas() = default;

    bool OverlayFontAtlas::load(const std::span<const std::filesystem::path> fonts, const float pixel_size,
                                const int texture_size) {
        impl_.reset();
        if (fonts.empty())
            return false;

        auto impl = std::make_unique<Impl>();
        if (FT_Init_FreeType(&impl->library) != 0) {
            impl->library = nullptr;
            LOG_WARN("Overlay font atlas: FT_Init_FreeType failed");
            return false;
        }
        impl->pixel_size = static_cast<FT_UInt>(std::max(8.0f, pixel_size));
        // Room for well over a thousand full-width CJK glyphs at common UI scales.
        impl->texture_size = texture_size > 0 ? texture_size : (impl->pixel_size <= 28 ? 1024 : 2048);
        for (const auto& path : fonts)
            impl->fonts.push_back({.path = path, .bytes = {}, .face = nullptr, .attempted = false});
        if (!impl->face(impl->fonts.front()))
            return false;

        impl->restart();
        for (char32_t code = 0x20; code < 0x7F; ++code)
            impl->glyph(code);
        impl_ = std::move(impl);
        return true;
    }

    void OverlayFontAtlas::unload() { impl_.reset(); }

    bool OverlayFontAtlas::valid() const { return impl_ != nullptr; }

    float OverlayFontAtlas::pixelSize() const { return impl_ ? static_cast<float>(impl_->pixel_size) : 0.0f; }

    int OverlayFontAtlas::textureSize() const { return impl_ ? impl_->texture_size : 0; }

    glm::vec2 OverlayFontAtlas::measure(const std::string_view text, const float size_px) {
        if (!impl_ || text.empty() || size_px <= 0.0f)
            return {0.0f, 0.0f};
        float width = 0.0f;
        impl_->visit(text, [&](const Glyph& glyph) { width += glyph.advance_px; });
        return {width * size_px / pixelSize(), size_px};
    }

    void OverlayFontAtlas::prepare(const std::span<const std::string_view> texts) {
        if (!impl_)
            return;
        const auto place_all = [&] {
            bool placed = true;
            for (const auto text : texts)
                impl_->visit(text, [&](const Glyph& glyph) { placed = placed && !glyph.unplaced; });
            return placed;
        };
        if (!place_all()) {
            impl_->restart();
            place_all();
        }
    }

    OverlayFontAtlas::Uploads OverlayFontAtlas::takeUploads() {
        return impl_ ? std::exchange(impl_->uploads, {}) : Uploads{};
    }

    void OverlayFontAtlas::restart() {
        if (impl_)
            impl_->restart();
    }

    void OverlayFontAtlas::forEachGlyph(const std::string_view text,
                                        const std::function<void(const Glyph&)>& visit) {
        if (impl_)
            impl_->visit(text, visit);
    }

} // namespace lfs::vis::gui
