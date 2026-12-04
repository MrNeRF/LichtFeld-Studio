/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include <input/input_bindings.hpp>

#include <input/generated_keymap_defaults.hpp>
#include <visualizer/gui/gui_focus_state.hpp>
#include <visualizer/gui/panel_layout.hpp>
#include <visualizer/gui/panel_registry.hpp>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <nlohmann/json.hpp>
#include <sstream>
#include <thread>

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

    TEST(BottomDockFocusTest, CollapseSuspendsBottomDockPanelsAndClearsKeyboardFocus) {
        auto& reg = PanelRegistry::instance();
        const std::string panel_id = "test.capture_studio.mock_bottom_dock";
        auto panel = std::make_shared<MockBottomDockPanel>();
        PanelInfo info;
        info.id = panel_id;
        info.label = "Mock Bottom Dock";
        info.space = PanelSpace::BottomDock;
        info.order = 50;
        info.panel = panel;
        info.enabled = true;
        reg.register_panel(info);

        PanelLayoutManager layout;
        guiFocusState().want_capture_keyboard = true;
        guiFocusState().want_text_input = true;

        layout.setSideDockCollapsed(lfs::core::SideDock::Bottom, true);
        EXPECT_TRUE(layout.isBottomDockCollapsed());
        EXPECT_GE(panel->suspend_count, 1);
        EXPECT_FALSE(guiFocusState().want_capture_keyboard);
        EXPECT_FALSE(guiFocusState().want_text_input);

        // Re-enabling/disabling panel via registry also suspends input
        const int before_disable = panel->suspend_count;
        reg.set_panel_enabled(panel_id, false);
        EXPECT_GT(panel->suspend_count, before_disable);
        EXPECT_GE(panel->visibility_false_count, 1);

        reg.unregister_panel(panel_id);
    }

    TEST(BottomDockFocusTest, SetBottomDockHeightInstantAndAnimated) {
        PanelLayoutManager layout;
        layout.setBottomDockHeight(320.0f, 0);
        EXPECT_FALSE(layout.isBottomDockAnimating());
        EXPECT_NEAR(layout.getBottomDockHeight(), 320.0f, 0.5f);

        layout.setBottomDockHeight(240.0f, 30);
        EXPECT_TRUE(layout.isBottomDockAnimating());
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        EXPECT_TRUE(layout.tickBottomDockAnimation());
        EXPECT_FALSE(layout.isBottomDockAnimating());
        EXPECT_NEAR(layout.getBottomDockHeight(), 240.0f, 0.5f);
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

        // Verify exact FNV1a-64 digest matches tests/data/keymap_contract/current_v42.digest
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

        // Verify upgrading v41 historical profile adds Capture defaults cleanly
        const auto& history = historicalKeymapDefaults();
        nlohmann::json v41_profile;
        for (const auto& snap : history.at("profiles")) {
            if (snap.at("name").get_ref<const std::string&>() == "v41") {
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

        InputBindings::setPersistenceEnabled(prev_persist);
    }

} // namespace
