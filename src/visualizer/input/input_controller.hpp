/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "core/collision.hpp"

#include "core/events.hpp"
#include "core/export.hpp"
#include "core/services.hpp"
#include "input/camera_browse_repeat.hpp"
#include "input/gamepad_navigation.hpp"
#include "input/input_bindings.hpp"
#include "internal/viewport.hpp"
#include "rendering/rendering_types.hpp"
#include <array>
#include <chrono>
#include <cstddef>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct SDL_Window;
struct SDL_Cursor;

namespace lfs::core {
    class Scene;
    class SceneNode;
} // namespace lfs::core

namespace lfs::vis {

    namespace input {
        class InputRouter;
    }

    // Forward declarations
    namespace tools {
        class AlignTool;
        class ScaleDistanceTool;
        class SelectionTool;
    } // namespace tools
    class ToolContext;
    class Visualizer;

    class LFS_VIS_API InputController {
    public:
        enum class CameraNavigationMode {
            Orbit,
            Trackball,
            FPV,
            Drone,
            Walk
        };

        // Single source of truth for the mode <-> name mapping used by the
        // GUI toolbar and the Python API; fromName also accepts the aliases
        // "turntable" and "fly".
        [[nodiscard]] static const char* cameraNavigationModeName(CameraNavigationMode mode);
        [[nodiscard]] static std::optional<CameraNavigationMode>
        cameraNavigationModeFromName(std::string_view name);

        InputController(SDL_Window* window, Viewport& viewport);
        ~InputController();

        void initialize();
        // While viewing in VR only movement and VR key actions apply.
        void setVrViewing(bool enabled);
        // Held movement keys as axes: +x right, +y up, +z back.
        [[nodiscard]] glm::vec3 vrMovement() const;

        // Set align tool
        void setAlignTool(std::shared_ptr<tools::AlignTool> tool) {
            align_tool_ = tool;
        }

        // Set scale distance tool
        void setScaleDistanceTool(std::shared_ptr<tools::ScaleDistanceTool> tool) {
            scale_distance_tool_ = tool;
        }

        // Set selection tool
        void setSelectionTool(std::shared_ptr<tools::SelectionTool> tool) {
            selection_tool_ = tool;
        }

        // Set tool context for gizmo
        void setToolContext(ToolContext* context) {
            tool_context_ = context;
        }

        void setViewer(Visualizer* viewer) { viewer_ = viewer; }

        // Called every frame by GUI manager to update viewport bounds
        void updateViewportBounds(float x, float y, float w, float h) {
            viewport_bounds_ = {x, y, w, h};
            cached_split_divider_screen_x_.reset();
        }

        void setFocusedSplitPanel(const SplitViewPanelId panel) {
            focusSplitPanel(panel);
        }
        void applySplitterCursorOverride() const;

        void toggleIndependentSplitView();

        // A UI value drag hides and locks the pointer, so dragging never stops at a
        // screen edge; the pointer returns to where the drag started.
        bool beginValueDrag();
        // Horizontal pointer motion in window points since the previous call; motion
        // from before a left-button release stays readable after the drag ends.
        float takeValueDragDelta();
        void endValueDrag();
        [[nodiscard]] bool isValueDragActive() const;
        // Escape, the right button or focus loss ended the last drag; the UI restores the value.
        [[nodiscard]] bool isValueDragCancelled() const { return value_drag_cancelled_; }
        // Grab point in window points for each frame of a value drag, including the
        // frame of its release, so the UI sees a still pointer.
        std::optional<glm::vec2> takeValueDragPin();
        [[nodiscard]] std::optional<glm::vec2> valueDragAnchor() const { return value_drag_restore_; }

        // Set special input modes
        void setPointCloudMode(bool enabled) {
            point_cloud_mode_ = enabled;
        }

        // Input bindings (customizable hotkeys/mouse)
        input::InputBindings& getBindings() { return bindings_; }
        const input::InputBindings& getBindings() const { return bindings_; }
        [[nodiscard]] input::Action dragActionForPointer(input::MouseButton button, int modifiers) const;
        [[nodiscard]] input::Action scrollActionForPointer(int modifiers) const;
        void loadInputProfile(const std::string& name) { bindings_.loadProfile(name); }
        [[nodiscard]] CameraNavigationMode cameraNavigationMode() const { return camera_navigation_mode_; }
        bool setCameraNavigationMode(CameraNavigationMode mode);
        core::WalkSettings walk_settings;
        void setWalkSettings(core::WalkSettings settings);
        [[nodiscard]] float movementSpeed() const;
        [[nodiscard]] bool movementUsesSecondaryViewport() const;
        void setMovementSpeed(float speed);
        std::string walk_error;
        void applyNavigationSpeedPreferences(float zoom_speed, float navigation_speed);
        NavigationUpAxis navigationUpAxis() const { return viewport_.camera.navigationUpAxis(); }
        void setNavigationUpAxis(NavigationUpAxis axis, bool align_grid = false);
        void applyNewProjectNavigationDefaults();
        [[nodiscard]] bool cameraViewSnapEnabled() const { return camera_view_snap_enabled_; }
        void setCameraViewSnapEnabled(bool enabled) { camera_view_snap_enabled_ = enabled; }
        void restoreProjectNavigation(
            CameraNavigationMode mode,
            bool view_snap_enabled,
            NavigationUpAxis up_axis = NavigationUpAxis::LegacyY) {
            setNavigationUpAxis(up_axis);
            setCameraNavigationMode(mode == CameraNavigationMode::Walk ? CameraNavigationMode::Orbit : mode);
            camera_view_snap_enabled_ =
                view_snap_enabled;
            viewport_.camera.clearTransientMotion();
            clearViewportDragState();
            clearWasdMomentumViewport();
            depth_range_initialized_ = true;
        }
        [[nodiscard]] static InputController* instance() { return instance_; }

        // Update function for continuous input (WASD movement and inertia)
        void update(float delta_time);
        bool configureGamepadNavigation(input::GamepadNavigationSettings settings, SDL_JoystickID device);
        [[nodiscard]] const std::string& gamepadConfigurationError() const { return gamepad_configuration_error_; }
        void suspendGamepadNavigation();
        bool configureGamepadProfiles(const std::string& serialized, bool disable = false, const std::string& expected = {});
        [[nodiscard]] const input::GamepadNavigationSettings& gamepadNavigationSettings() const { return gamepad_settings_; }
        [[nodiscard]] const char* gamepadNavigationStatus() const { return gamepad_settings_.enabled ? gamepad_session_.status() : "disabled"; }
        [[nodiscard]] bool gamepadNavigationNeedsNeutral() const { return gamepad_settings_.enabled && gamepad_session_.needsNeutral(); }
        [[nodiscard]] SDL_JoystickID gamepadNavigationDevice() const;
        [[nodiscard]] SplitViewPanelId gamepadNavigationPanel() const;

        // Check if continuous input is active (WASD keys or camera drag)
        [[nodiscard]] bool isContinuousInputActive() const {
            return isCameraDragging() || needsCameraAnimationFrame();
        }
        [[nodiscard]] bool isCameraDragging() const {
            return drag_mode_ == DragMode::Orbit || drag_mode_ == DragMode::Pan ||
                   drag_mode_ == DragMode::Rotate;
        }
        [[nodiscard]] bool hasActivePointerDrag() const {
            return drag_mode_ != DragMode::None || isValueDragActive() || isNodeRectDragging();
        }
        // A held pointer gesture only changes the camera when motion arrives.
        // Stored drag velocity is not an animation until the button is released.
        [[nodiscard]] bool needsCameraAnimationFrame() const {
            const bool movement_active = keys_movement_[0] || keys_movement_[1] || keys_movement_[2] ||
                                         keys_movement_[3] || keys_movement_[4] || keys_movement_[5];
            auto& keyboard_camera = activeKeyboardViewport().camera;
            const bool orbit_coasting =
                drag_mode_ != DragMode::Orbit && orbit_coast_viewport_ &&
                orbit_coast_viewport_->camera.hasOrbitMomentum();
            const bool pan_coasting =
                drag_mode_ != DragMode::Pan && pan_coast_viewport_ &&
                pan_coast_viewport_->camera.hasPanMomentum();
            const bool wasd_coasting =
                (wasd_momentum_viewport_ && wasd_momentum_viewport_->camera.hasWasdMomentum()) ||
                keyboard_camera.hasWasdMomentum();
            const bool drone_settling =
                (wasd_momentum_viewport_ && wasd_momentum_viewport_->camera.hasDroneMotion()) ||
                keyboard_camera.hasDroneMotion();
            return gamepad_frame_demand_ || camera_browse_repeat_.active() || movement_active || orbit_coasting || pan_coasting ||
                   keyboard_camera.isGliding() || wasd_coasting || drone_settling;
        }
        [[nodiscard]] bool isCameraNavigating() const {
            return camera_is_moving_ || isContinuousInputActive();
        }
        [[nodiscard]] bool hasViewportKeyboardFocus() const;
        [[nodiscard]] bool isViewportPoint(double x, double y) const { return isInViewport(x, y); }
        [[nodiscard]] int currentModifierKeys() const { return getModifierKeys(); }
        [[nodiscard]] std::optional<input::SelectionOp> selectionDragOperation() const;
        [[nodiscard]] bool hasViewportCursorOverride() const;
        void setInputRouter(input::InputRouter* router) { input_router_ = router; }

        // Node rectangle selection state (for rendering)
        [[nodiscard]] bool isNodeRectDragging() const { return is_node_rect_dragging_; }
        [[nodiscard]] glm::vec2 getNodeRectStart() const { return node_rect_start_; }
        [[nodiscard]] glm::vec2 getNodeRectEnd() const { return node_rect_end_; }

        // Event handlers (called by WindowManager)
        void handleMouseButton(int button, int action, double x, double y);
        // `motion` is the pointer's relative movement. Mouse look follows it, so
        // it keeps turning while the locked pointer rests at the window edge.
        void handleMouseMove(double x, double y, std::optional<glm::dvec2> motion = std::nullopt);
        void handleScroll(double xoff, double yoff);
        void handleKey(int key, int action, int mods);
        void handleKey(int physical_key, int logical_key, int scancode, int action, int mods, bool owned_release = false, bool gui_consumed = false);
        void handleFileDrop(const std::vector<std::string>& paths);
        void onWindowFocusLost();
        bool focusSelection();
        // Lets a toolbar action hand the keys back, so that the shortcuts of the tool it started work at once.
        void focusViewportKeyboard();
        [[nodiscard]] bool beginFocusPick();
        [[nodiscard]] bool focusPickPending() const { return focus_pick_pending_; }
        bool frameVisibleNode(Viewport& viewport, const core::Scene& scene, const core::SceneNode& node,
                              const glm::mat4& preview_transform = glm::mat4(1.0f));
        // Moves the active viewport to its home.
        void goHome();
        // Makes the active viewport's current view its home.
        void setHome();
        // Restores the default home of the active viewport and moves there.
        void resetHome();

    private:
        void handleVrKey(int physical_key, int logical_key, int action, int mods, bool gui_owned);
        bool vr_viewing_ = false;
        bool setCameraNavigationModeImpl(CameraNavigationMode mode, bool report_failure, Viewport* target = nullptr);
        void pauseGamepadNavigation();
        Viewport& gamepadViewport() const;
        bool updateGamepadNavigation(float delta_time);
        void stopGamepadMotion();
        input::GamepadNavigationSettings gamepad_settings_;
        std::string gamepad_configuration_error_;
        input::GamepadNavigationSession gamepad_session_;
        uint64_t gamepad_click_epoch_ = 0;
        uint64_t gamepad_dialog_epoch_ = 0;
        SDL_JoystickID gamepad_profile_device_ = 0;
        uint64_t gamepad_profile_generation_ = 0;
        SplitViewPanelId gamepad_panel_ = SplitViewPanelId::Left;
        Viewport* gamepad_motion_viewport_ = nullptr; // same lifetime as the existing WASD/coast viewport references
        bool gamepad_owned_ = false;
        bool gamepad_frame_demand_ = false;
        bool gamepad_click_candidate_ = false;
        glm::dvec2 gamepad_press_pos_{0};
        core::WalkState walk_state_;
        Viewport* walk_viewport_ = nullptr;
        void ensureWalkViewport(Viewport& target);
        core::CapsuleQuery walkQuery() const;
        struct PanelInteractionState {
            SplitViewPanelId panel = SplitViewPanelId::Left;
            Viewport* viewport = nullptr;
            float local_x = 0.0f;
            float local_y = 0.0f;
            float width = 0.0f;
            float height = 0.0f;

            [[nodiscard]] bool valid() const { return viewport != nullptr && width > 0.0f && height > 0.0f; }
        };

        void handleGoToCamView(const lfs::core::events::cmd::GoToCamView& event);
        void exitCameraMatchedViewForNavigation();
        bool handleFocusSelection(Viewport& target_viewport);
        bool computeWholeSceneBounds(glm::vec3& out_min, glm::vec3& out_max,
                                     bool use_percentile = false) const;
        float sceneExtent();
        void maybeInitializeDepthViewRange();

        // WASD processing with proper frame timing
        void processWASDMovement();

        // Helpers
        bool isInViewport(double x, double y) const;
        bool isPointerOverBlockingUi(double x, double y) const;
        bool isPointerOverUiHover(double x, double y) const;
        bool shouldCameraHandleInput() const;
        // A physical movement key whose printed character is a different shortcut
        // is movement for as long as the camera is accepting movement. Checked
        // on key events only, against the cached movement bindings.
        [[nodiscard]] bool physicalMovementConsumesLogicalKey(int physical_key, int logical_key, int mods) const;
        void armPhysicalMovementKey(int physical_key, bool pressed);
        void selectCameraByUid(int uid, bool toggle_selection);
        void updateCameraSpeed(bool increase);
        void updateZoomSpeed(bool increase);
        void publishCameraMove(Viewport* target_viewport = nullptr);
        void setFocusPickPending(bool pending);
        static void publishFocusDisplayChange();
        void updateLockedFocusDisplay();
        bool isNearSplitter(double x, double y) const;
        void refreshSplitDividerCache() const;
        int getModifierKeys() const;
        bool isKeyPressed(int app_key) const;
        bool isMouseButtonPressed(int app_button) const;
        [[nodiscard]] bool isIndependentSplitViewActive() const;
        [[nodiscard]] SplitViewPanelId splitPanelForScreenX(double x) const;
        [[nodiscard]] std::optional<PanelInteractionState> resolvePanelInteraction(double x, double y);
        void focusSplitPanel(SplitViewPanelId panel);
        void resetSplitPanelFocus();
        [[nodiscard]] Viewport& activeKeyboardViewport();
        [[nodiscard]] const Viewport& activeKeyboardViewport() const;
        glm::vec3 unprojectScreenPoint(double x, double y, float fallback_distance = 5.0f,
                                       bool use_visible_depth = false) const;
        std::pair<glm::vec3, glm::vec3> computePickRay(double x, double y) const;
        input::ToolMode getCurrentToolMode() const;
        void clearViewportDragState();
        // Mouse look in fly and drone mode hides and locks the pointer, so it
        // never stops at a screen edge; the pointer returns to where it started.
        void lockLookPointer(double x, double y);
        void syncLookPointerLock(bool restore_position = true);
        void cancelValueDrag(bool restore_pointer);
        void releaseValueDrag(bool restore_pointer);
        void clearWasdMomentumViewport();
        void clearSelectedCameraContextMenuGesture();
        void beginPanDrag(const PanelInteractionState& interaction, int button, double x, double y);
        [[nodiscard]] bool canOpenSelectedCameraContextMenu(int hovered_camera_uid) const;
        void openSelectedCameraContextMenu(int hovered_camera_uid, float screen_x, float screen_y);
        void applyCameraTrainingStateToSelection(const std::vector<std::string>& selected_names, bool enabled);
        bool snapViewportToNearestAxis(Viewport& target_viewport, SplitViewPanelId panel);

        // Camera motion tracking (flag + idle timeout; does not pause training)
        void onCameraMovementStart();
        void onCameraMovementEnd();
        void checkCameraMovementTimeout();

        // Core state
        SDL_Window* window_;
        Viewport& viewport_;
        mutable std::optional<float> cached_split_divider_screen_x_;

        // Input bindings for customizable hotkeys
        input::InputBindings bindings_;

        // Tool support
        std::shared_ptr<tools::AlignTool> align_tool_;
        std::shared_ptr<tools::ScaleDistanceTool> scale_distance_tool_;
        std::shared_ptr<tools::SelectionTool> selection_tool_;
        ToolContext* tool_context_ = nullptr;
        Visualizer* viewer_ = nullptr;

        bool focus_pick_pending_ = false;
        glm::mat4 last_focus_view_{1.0f};
        bool focus_pick_consumed_press_ = false;

        // Viewport bounds for focus detection
        struct {
            float x, y, width, height;
        } viewport_bounds_{0, 0, 1920, 1080};

        // Camera state
        enum class DragMode {
            None,
            Pan,
            Rotate,
            Orbit,
            Gizmo,
            Splitter
        };
        DragMode drag_mode_ = DragMode::None;
        CameraNavigationMode camera_navigation_mode_ = CameraNavigationMode::Orbit;
        bool camera_view_snap_enabled_ = false;
        int drag_button_ = -1;
        glm::dvec2 last_mouse_pos_{0, 0};
        glm::dvec2 look_pos_{0, 0};
        std::optional<glm::vec2> look_pointer_restore_;
        std::optional<glm::vec2> value_drag_restore_;
        std::optional<glm::vec2> value_drag_pin_;
        float value_drag_dx_ = 0.0f;
        bool value_drag_cancelled_ = false;
        float splitter_start_pos_ = 0.5f;
        double splitter_start_x_ = 0.0;
        Viewport* drag_viewport_ = nullptr;
        Viewport* orbit_coast_viewport_ = nullptr;
        std::chrono::steady_clock::time_point drag_momentum_updated_at_ = std::chrono::steady_clock::now();
        void decayHeldDragMomentum();
        Viewport* pan_coast_viewport_ = nullptr;
        Viewport* wasd_momentum_viewport_ = nullptr;

        // Cached whole-scene radius (half the bounds diagonal) that caps analog pan
        // distance by splat size; 0 means "recompute" (after scene load/clear).
        float scene_extent_ = 0.0f;
        // One-shot guard: the depth-view range is seeded from the trimmed scene
        // radius the first frame the extent is known after a load, then left to
        // the user. Reset on scene load/clear.
        bool depth_range_initialized_ = false;
        SplitViewPanelId drag_split_panel_ = SplitViewPanelId::Left;
        SplitViewPanelId node_rect_panel_ = SplitViewPanelId::Left;
        int node_rect_button_ = -1;
        int node_rect_modifiers_ = input::MODIFIER_NONE;
        bool node_point_pick_enabled_ = false;
        bool node_rect_select_enabled_ = false;
        struct PendingClickDragGesture {
            bool active = false;
            int button = -1;
            int mods = input::MODIFIER_NONE;
            input::Action click_action = input::Action::NONE;
            input::Action drag_action = input::Action::NONE;
            glm::dvec2 press_pos{0.0, 0.0};
        };
        PendingClickDragGesture pending_click_drag_;
        input::Action forced_mouse_press_action_ = input::Action::NONE;
        int text_input_viewport_click_button_ = -1;
        struct PendingCameraContextMenuGesture {
            bool active = false;
            bool released = false;
            int camera_uid = -1;
            glm::dvec2 press_pos{0.0, 0.0};
            glm::dvec2 release_pos{0.0, 0.0};
            std::chrono::steady_clock::time_point release_time{};
            PanelInteractionState interaction{};
        } pending_camera_context_menu_;

        // Key states
        input::CameraBrowseRepeat camera_browse_repeat_;
        int camera_browse_repeat_modifiers_ = 0;
        bool advanceCameraView(int delta);
        void updateCameraBrowseRepeat();

        bool key_ctrl_pressed_ = false;
        bool key_alt_pressed_ = false;
        // Non-modifier keys currently held in press order (logical keycodes).
        // Used to resolve chord-bound scroll/drag triggers, e.g. R+Scroll for
        // Camera Roll. Newest held key wins when multiple chords are possible.
        std::vector<int> held_keys_;
        std::optional<input::SelectionOp> selection_drag_op_;
        bool keys_movement_[6] = {false, false, false, false, false, false}; // fwd, left, back, right, up, down

        // Cached movement key bindings, indexed by ToolMode. Refreshed on
        // binding change; read site picks the cache for the current tool mode
        // so a key rebound only in GLOBAL doesn't leak into tool-local modes.
        struct MovementKeys {
            int forward = -1, backward = -1, left = -1, right = -1, up = -1, down = -1;
        };
        std::array<MovementKeys, input::kToolModeCount> movement_keys_per_mode_{};
        [[nodiscard]] const MovementKeys& currentMovementKeys() const;
        void refreshMovementKeyCache();

        // Special modes
        bool point_cloud_mode_ = false;

        // Throttling for camera events
        std::chrono::steady_clock::time_point last_camera_publish_;
        static constexpr auto camera_publish_interval_ = std::chrono::milliseconds(16);

        // Camera movement tracking (motion flag + idle timeout; does not pause training)
        bool camera_is_moving_ = false;
        std::chrono::steady_clock::time_point last_camera_movement_time_;
        static constexpr auto camera_movement_timeout_ = std::chrono::milliseconds(500);

        // Frame timing for WASD movement
        std::chrono::high_resolution_clock::time_point last_frame_time_;

        // Cursor state tracking
        enum class CursorType {
            Default,
            Resize,
            Hand
        };
        CursorType current_cursor_ = CursorType::Default;
        SDL_Cursor* resize_cursor_ = nullptr;
        SDL_Cursor* hand_cursor_ = nullptr;

        // Double-click detection
        static constexpr double DOUBLE_CLICK_TIME = 0.3;
        static constexpr double DOUBLE_CLICK_DISTANCE = 5.0;

        // Camera frustum interaction
        int last_camview_ = -1;
        int hovered_camera_id_ = -1;
        int last_clicked_camera_id_ = -1;
        int pressed_camera_frustum_id_ = -1;
        int pressed_camera_frustum_modifiers_ = input::MODIFIER_NONE;
        bool press_selected_camera_frustum_ = false;
        std::chrono::steady_clock::time_point last_click_time_;
        glm::dvec2 last_click_pos_{0, 0};
        glm::dvec2 pressed_camera_frustum_pos_{0, 0};

        // General double-click tracking
        std::chrono::steady_clock::time_point last_general_click_time_;
        glm::dvec2 last_general_click_pos_{0, 0};
        int last_general_click_button_ = -1;

        // Rectangle selection for nodes (when no tool is active)
        bool is_node_rect_dragging_ = false;
        glm::vec2 node_rect_start_{0.0f};
        glm::vec2 node_rect_end_{0.0f};

        // Event bridge subscriptions
        std::size_t go_to_cam_view_handler_id_ = 0;
        std::size_t reset_camera_handler_id_ = 0;
        std::size_t dataset_load_completed_handler_id_ = 0;
        std::size_t window_focus_lost_handler_id_ = 0;
        std::size_t split_toggle_handler_id_ = 0;
        std::size_t independent_split_toggle_handler_id_ = 0;
        std::size_t gt_comparison_toggle_handler_id_ = 0;
        std::size_t scene_cleared_handler_id_ = 0;
        std::size_t scene_loaded_handler_id_ = 0;

        input::InputRouter* input_router_ = nullptr;
        static InputController* instance_;
    };

} // namespace lfs::vis
