/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/overlay_font_atlas.hpp"
#include "tools/point_pick_overlay.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace {

    using lfs::vis::gui::OverlayFontAtlas;

    const std::filesystem::path kGui = std::filesystem::path(PROJECT_ROOT_PATH) / "src/visualizer/gui";
    const std::array kFonts{kGui / "assets/fonts/Inter-Regular.ttf",
                            kGui / "assets/fonts/NotoSansJP-Regular.ttf",
                            kGui / "assets/fonts/NotoSansKR-Regular.ttf"};

    std::vector<OverlayFontAtlas::Glyph> glyphs(OverlayFontAtlas& atlas, const std::string_view text) {
        std::vector<OverlayFontAtlas::Glyph> out;
        atlas.forEachGlyph(text, [&](const auto& glyph) { out.push_back(glyph); });
        return out;
    }

    void collectStrings(const nlohmann::json& node, std::vector<std::string>& out) {
        if (node.is_string())
            out.push_back(node.get<std::string>());
        else if (node.is_structured())
            for (const auto& child : node)
                collectStrings(child, out);
    }

    std::vector<std::string> localeStrings(const std::filesystem::path& path, const char* const section) {
        std::ifstream file(path);
        const auto json = nlohmann::json::parse(file);
        std::vector<std::string> out;
        collectStrings(section ? json.at(section) : json, out);
        return out;
    }

    void prepare(OverlayFontAtlas& atlas, const std::vector<std::string>& texts) {
        const std::vector<std::string_view> views(texts.begin(), texts.end());
        atlas.prepare(views);
    }

} // namespace

TEST(OverlayFontAtlas, KeepsEveryTurkishLetterOfTheAlignHint) {
    OverlayFontAtlas atlas;
    ASSERT_TRUE(atlas.load(kFonts, 16.0f));
    const auto turkish = glyphs(atlas, "T\u0131kla\u015f\u011f\u00fc\u0130\u00e7");
    ASSERT_EQ(turkish.size(), 10u);
    for (const auto& glyph : turkish) {
        EXPECT_FALSE(glyph.substitute);
        EXPECT_GT(glyph.size_px.x, 0);
        EXPECT_GT(glyph.advance_px, 0.0f);
    }
    EXPECT_GT(atlas.measure("T\u0131kla", 16.0f).x, atlas.measure("Tkla", 16.0f).x);
}

TEST(OverlayFontAtlas, CoversEveryShippedLanguage) {
    int languages = 0;
    for (const auto& entry : std::filesystem::directory_iterator(kGui / "resources/locales")) {
        if (entry.path().extension() != ".json")
            continue;
        SCOPED_TRACE(entry.path().filename().string());
        ++languages;
        OverlayFontAtlas atlas;
        ASSERT_TRUE(atlas.load(kFonts, 16.0f));
        for (const auto& text : localeStrings(entry.path(), nullptr)) {
            for (const auto& glyph : glyphs(atlas, text))
                ASSERT_FALSE(glyph.substitute) << text;
        }
    }
    EXPECT_GE(languages, 11);
}

// All align hints of one language fit at every UI scale, inside the texture and without overlap.
TEST(OverlayFontAtlas, PlacesAllAlignHintsOfALanguageTogether) {
    for (const char* const language : {"en", "tr", "pl", "ja", "ko", "zh"}) {
        for (const float pixel_size : {16.0f, 32.0f, 64.0f}) {
            SCOPED_TRACE(std::string(language) + " " + std::to_string(pixel_size));
            OverlayFontAtlas atlas;
            ASSERT_TRUE(atlas.load(kFonts, pixel_size));
            const auto texts = localeStrings(kGui / "resources/locales" / (std::string(language) + ".json"), "align");
            prepare(atlas, texts);
            const auto uploads = atlas.takeUploads();
            EXPECT_TRUE(uploads.clear_texture);

            const auto side = static_cast<std::size_t>(atlas.textureSize());
            std::vector<bool> used(side * side);
            for (const auto& glyph : uploads.glyphs) {
                ASSERT_EQ(glyph.rgba.size(), static_cast<std::size_t>(glyph.size_px.x * glyph.size_px.y * 4));
                ASSERT_LE(glyph.pos_px.x + glyph.size_px.x, atlas.textureSize());
                ASSERT_LE(glyph.pos_px.y + glyph.size_px.y, atlas.textureSize());
                for (int y = glyph.pos_px.y; y < glyph.pos_px.y + glyph.size_px.y; ++y) {
                    for (int x = glyph.pos_px.x; x < glyph.pos_px.x + glyph.size_px.x; ++x) {
                        const auto at = static_cast<std::size_t>(y) * side + static_cast<std::size_t>(x);
                        ASSERT_FALSE(used[at]);
                        used[at] = true;
                    }
                }
            }
            for (const auto& text : texts) {
                for (const auto& glyph : glyphs(atlas, text))
                    ASSERT_FALSE(glyph.unplaced);
            }
            // Drawing prepared text needs nothing new.
            EXPECT_TRUE(atlas.takeUploads().glyphs.empty());
        }
    }
}

TEST(OverlayFontAtlas, RestartsWhenFullAndKeepsTheCurrentFrameComplete) {
    OverlayFontAtlas atlas;
    ASSERT_TRUE(atlas.load(kFonts, 16.0f, 160));
    (void)atlas.takeUploads();
    bool restarted = false;
    for (char32_t first = 0x4E00; first < 0x4E00 + 200; first += 10) {
        std::string text;
        for (char32_t code = first; code < first + 10; ++code) {
            text += static_cast<char>(0xE0 | (code >> 12));
            text += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
            text += static_cast<char>(0x80 | (code & 0x3F));
        }
        prepare(atlas, {text});
        restarted |= atlas.takeUploads().clear_texture;
        for (const auto& glyph : glyphs(atlas, text))
            EXPECT_FALSE(glyph.unplaced);
    }
    EXPECT_TRUE(restarted);
}

TEST(OverlayFontAtlas, ShowsAReplacementInsteadOfDroppingUnknownOrMalformedText) {
    OverlayFontAtlas atlas;
    ASSERT_TRUE(atlas.load(kFonts, 16.0f));
    const auto unknown = glyphs(atlas, "a\U0001F600b");
    ASSERT_EQ(unknown.size(), 3u);
    EXPECT_TRUE(unknown[1].substitute);
    EXPECT_GT(unknown[1].size_px.x, 0);
    // Truncated two and three byte sequences and a stray lead byte.
    for (const std::string_view text : {"a\xC4", "a\xE2\x82", "a\xFF"})
        EXPECT_EQ(glyphs(atlas, text).size(), 2u);
    // Line breaks and zero-width characters take no space.
    EXPECT_EQ(glyphs(atlas, "a\n\u200Bb").size(), 2u);
    EXPECT_EQ(atlas.measure("", 16.0f).x, 0.0f);
}

TEST(OverlayFontAtlas, NeedsOnlyThePrimaryFont) {
    OverlayFontAtlas atlas;
    EXPECT_FALSE(atlas.load(std::array{kGui / "missing.ttf"}, 16.0f));
    EXPECT_FALSE(atlas.valid());
    ASSERT_TRUE(atlas.load(std::array{kFonts[0], kGui / "missing.ttf"}, 16.0f));
    EXPECT_TRUE(glyphs(atlas, "\u3042").front().substitute);
}

TEST(OverlayHintWrap, KeepsWordsWholeAndLosesNoText) {
    OverlayFontAtlas atlas;
    ASSERT_TRUE(atlas.load(kFonts, 16.0f));
    lfs::rendering::ScreenOverlayRenderer overlay;
    overlay.setTextMeasureFn([&](const std::string_view text, const float size) { return atlas.measure(text, size); });
    const auto without_spaces = [](std::string text) {
        std::erase(text, ' ');
        return text;
    };
    for (const char* const language : {"en", "tr", "ja", "ko", "zh"}) {
        for (const auto& text : localeStrings(kGui / "resources/locales" / (std::string(language) + ".json"), "align")) {
            SCOPED_TRACE(text);
            const auto lines = lfs::vis::tools::wrapHint(overlay, text, 14.0f, 200.0f);
            std::string joined;
            for (std::size_t i = 0; i < lines.size(); ++i) {
                EXPECT_LE(atlas.measure(lines[i], 14.0f).x, 200.0f);
                joined += lines[i];
                if (i == 0 || lines[i].empty() || lines[i - 1].empty())
                    continue;
                // A line may only end between two Latin letters where the text has a space.
                const auto letter = [](const char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
                if (letter(lines[i - 1].back()) && letter(lines[i].front()))
                    EXPECT_EQ(text.find(lines[i - 1].substr(lines[i - 1].size() - 1) + lines[i]), std::string::npos);
            }
            EXPECT_EQ(without_spaces(joined), without_spaces(text));
        }
    }
}
