/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include <input/input_bindings.hpp>

#include <input/generated_keymap_defaults.hpp>
#include <visualizer/gui/panel_registry.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <nlohmann/json.hpp>
#include <sstream>

namespace {

    using namespace lfs::vis::gui;

    class MockBottomDockPanel final : public IPanel {
    public:
        int suspend_count = 0;
        int visibility_false_count = 0;

        void draw(const PanelDrawContext&) override {}
        void suspendInput() override { ++suspend_count; }
        void on_visibility_changed(const bool visible) override {
            if (!visible)
                ++visibility_false_count;
        }
    };

    TEST(BottomDockFocusTest, HidingATimelinePanelSuspendsItsInput) {
        auto& reg = PanelRegistry::instance();
        const std::string panel_id = "test.capture.mock_timeline";
        const auto panel = std::make_shared<MockBottomDockPanel>();
        PanelInfo info;
        info.id = panel_id;
        info.label = "Mock Timeline";
        info.space = PanelSpace::BottomArea;
        info.order = 50;
        info.panel = panel;
        info.enabled = true;
        ASSERT_TRUE(reg.register_panel(info));

        // An editor area that no longer shows the panel suspends it by its root id.
        reg.suspend_input(PanelSpace::BottomArea, "test.capture.other");
        EXPECT_EQ(panel->suspend_count, 0);
        reg.suspend_input(PanelSpace::BottomArea, panel_id);
        EXPECT_EQ(panel->suspend_count, 1);

        reg.set_panel_enabled(panel_id, false);
        EXPECT_GE(panel->visibility_false_count, 1);

        reg.unregister_panel(panel_id);
    }

    TEST(BottomDockFocusTest, CaptureKeymapDefaultsAndRecordedDigestContract) {
        using namespace lfs::vis::input;
        const bool prev_persist = InputBindings::isPersistenceEnabled();
        InputBindings::setPersistenceEnabled(false);

        InputBindings bindings;
        EXPECT_EQ(bindings.getActionForKey(ToolMode::CAPTURE, KEY_T, MODIFIER_NONE),
                  Action::CAPTURE_TOGGLE_TIMELINE);
        EXPECT_EQ(bindings.getActionForKey(ToolMode::CAPTURE, KEY_M, MODIFIER_NONE),
                  Action::CAPTURE_TOGGLE_MASK_OVERLAY);
        EXPECT_EQ(bindings.getActionForKey(ToolMode::CAPTURE, KEY_B, MODIFIER_NONE),
                  Action::CAPTURE_MASK_BRUSH);
        EXPECT_EQ(bindings.getActionForKey(ToolMode::CAPTURE, KEY_E, MODIFIER_NONE),
                  Action::CAPTURE_MASK_ERASE);
        EXPECT_EQ(bindings.getActionForKey(ToolMode::CAPTURE, KEY_X, MODIFIER_NONE),
                  Action::CAPTURE_EXCLUDE_SPAN);

        // The saved bindings must match the digest recorded for the current profile version.
        const auto tmp = std::filesystem::temp_directory_path() / "lfs_capture_keymap_v42_check.json";
        ASSERT_TRUE(bindings.saveProfileToFile(tmp));
        const auto saved = nlohmann::json::parse(std::ifstream(tmp));
        std::filesystem::remove(tmp);

        const int ver = saved.at("version").get<int>();
        EXPECT_EQ(ver, kLatestHistoricalProfileVersion + 1);
        std::uint64_t digest = 14695981039346656037ull;
        for (const unsigned char b : saved.at("bindings").dump())
            digest = (digest ^ b) * 1099511628211ull;
        std::ostringstream oss;
        oss << std::hex << std::setfill('0') << std::setw(16) << digest;

        const auto baseline = std::filesystem::path(PROJECT_ROOT_PATH) /
                              "tests/data/keymap_contract" /
                              ("current_v" + std::to_string(ver) + ".digest");
        ASSERT_TRUE(std::filesystem::exists(baseline));
        std::ifstream df(baseline);
        std::string v_lbl, d_lbl, rec_digest;
        int rec_ver = -1;
        df >> v_lbl >> rec_ver >> d_lbl >> rec_digest;
        EXPECT_EQ(v_lbl, "version");
        EXPECT_EQ(rec_ver, ver);
        EXPECT_EQ(d_lbl, "fnv1a64");
        EXPECT_EQ(oss.str(), rec_digest);

        // Profiles saved by either branch before Capture had bindings gain them on load.
        const auto& history = historicalKeymapDefaults();
        for (const std::string name : {"v41", "v41_master"}) {
            SCOPED_TRACE(name);
            nlohmann::json v41_profile;
            for (const auto& snap : history.at("profiles")) {
                if (snap.at("name").get_ref<const std::string&>() == name) {
                    auto v41_bindings = history.at("data").at(snap.at("data").get<size_t>()).at("bindings");
                    for (auto& b : v41_bindings)
                        b.erase("action_symbol");
                    v41_profile = {{"name", "Default"}, {"version", 41}, {"bindings", std::move(v41_bindings)}};
                    break;
                }
            }
            ASSERT_FALSE(v41_profile.is_null());
            {
                std::ofstream out(tmp, std::ios::binary);
                out << v41_profile.dump(2);
            }
            InputBindings upgraded;
            ASSERT_TRUE(upgraded.loadProfileFromFile(tmp));
            std::filesystem::remove(tmp);
            EXPECT_EQ(upgraded.getActionForKey(ToolMode::CAPTURE, KEY_T, MODIFIER_NONE),
                      Action::CAPTURE_TOGGLE_TIMELINE);
            EXPECT_EQ(upgraded.getActionForKey(ToolMode::CAPTURE, KEY_B, MODIFIER_NONE),
                      Action::CAPTURE_MASK_BRUSH);
        }

        InputBindings::setPersistenceEnabled(prev_persist);
    }

} // namespace
