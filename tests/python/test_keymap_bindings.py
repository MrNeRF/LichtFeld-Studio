# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the Preferences key-binding editor."""

from enum import IntEnum
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest


TOOL_MODE_NAMES = (
    "EDITOR",
    "IMAGE_PREVIEW",
    "CAPTURE",
    "GLOBAL",
    "SELECTION",
    "TRANSLATE",
    "ROTATE",
    "SCALE",
    "ALIGN",
    "CROP_BOX",
    "WALK",
    "VR",
)

ACTION_NAMES = (
    "EDITOR_TOGGLE_KIND",
    "EDITOR_RUN",
    "EDITOR_STOP",
    "IMAGE_PREVIEW_DELETE",
    "IMAGE_PREVIEW_GENERATE",
    "IMAGE_PREVIEW_REMOVE_POINT",
    "CAPTURE_TOGGLE_TIMELINE",
    "CAPTURE_TOGGLE_MASK_OVERLAY",
    "CAPTURE_MASK_BRUSH",
    "CAPTURE_MASK_ERASE",
    "CAPTURE_EXCLUDE_SPAN",
    "TOGGLE_LEFT_DOCK",
    "TOGGLE_RIGHT_DOCK",
    "TOGGLE_BOTTOM_DOCK",
    "EXIT_WALK",
    "NONE",
    "CAMERA_ORBIT",
    "CAMERA_PAN",
    "CAMERA_ZOOM",
    "CAMERA_ROLL",
    "CAMERA_MOVE_FORWARD",
    "CAMERA_MOVE_BACKWARD",
    "CAMERA_MOVE_LEFT",
    "CAMERA_MOVE_RIGHT",
    "CAMERA_MOVE_UP",
    "CAMERA_MOVE_DOWN",
    "CAMERA_RESET_HOME",
    "CAMERA_SET_HOME",
    "CAMERA_FOCUS_SELECTION",
    "CAMERA_SET_PIVOT",
    "CAMERA_NEXT_VIEW",
    "CAMERA_PREV_VIEW",
    "CAMERA_SPEED_UP",
    "CAMERA_SPEED_DOWN",
    "ZOOM_SPEED_UP",
    "ZOOM_SPEED_DOWN",
    "TOGGLE_SPLIT_VIEW",
    "TOGGLE_SPLIT_VIEWPORT",
    "TOGGLE_GT_COMPARISON",
    "TOGGLE_DEPTH_MODE",
    "CYCLE_PLY",
    "DELETE_SELECTED",
    "DELETE_NODE",
    "UNDO",
    "REDO",
    "INVERT_SELECTION",
    "DESELECT_ALL",
    "SELECT_ALL",
    "COPY_SELECTION",
    "PASTE_SELECTION",
    "DEPTH_ADJUST_FAR",
    "DEPTH_ADJUST_SIDE",
    "TOGGLE_SELECTION_DEPTH_FILTER",
    "TOGGLE_SELECTION_CROP_FILTER",
    "BRUSH_RESIZE",
    "CONFIRM_POLYGON",
    "CANCEL_POLYGON",
    "UNDO_POLYGON_VERTEX",
    "CYCLE_SELECTION_VIS",
    "SELECTION_REPLACE",
    "SELECTION_ADD",
    "SELECTION_REMOVE",
    "SELECT_MODE_CENTERS",
    "SELECT_MODE_RECTANGLE",
    "SELECT_MODE_POLYGON",
    "SELECT_MODE_LASSO",
    "SELECT_MODE_RINGS",
    "SELECT_MODE_COLOR",
    "APPLY_CROP_BOX",
    "NODE_PICK",
    "NODE_RECT_SELECT",
    "TOGGLE_UI",
    "TOGGLE_FULLSCREEN",
    "SEQUENCER_ADD_KEYFRAME",
    "SEQUENCER_UPDATE_KEYFRAME",
    "SEQUENCER_PLAY_PAUSE",
    "TOOL_SELECT",
    "TOOL_TRANSLATE",
    "TOOL_ROTATE",
    "TOOL_SCALE",
    "TOOL_MIRROR",
    "TOOL_ALIGN",
    "PIE_MENU",
    "DEPTH_ADJUST_NEAR",
    "HISTOGRAM_ZOOM_MARKED",
    "TOGGLE_CAMERA_FRUSTUMS",
    "SELECTION_INTERSECT",
    "SELECT_MODE_BOX",
    "SELECT_MODE_SPHERE",
    "CUT_SELECTION",
    "TOGGLE_PERFORMANCE_HUD",
    "OPEN_PREFERENCES",
    "TOGGLE_MCP_SERVER",
    "TOGGLE_MCP_BINDING",
    "TOGGLE_GRID",
    "SELECT_ALL_SCENE_NODES",
    "TOGGLE_SCENE_SELECTION_VISIBILITY",
    "TOGGLE_SCENE_SELECTION_TRAINING",
    "DEPTH_ADJUST_SIZE",
    "GROUP_SELECTED_SCENE_NODES",
    "UNGROUP_SELECTED_SCENE_NODE",
    "ASSET_GALLERY_PRIMARY",
    "ASSET_GALLERY_COPY_LINK",
    "ASSET_REFRESH",
    "VIEW_AXIS_TOP",
    "VIEW_AXIS_BOTTOM",
    "VIEW_AXIS_FRONT",
    "VIEW_AXIS_BACK",
    "VIEW_AXIS_RIGHT",
    "VIEW_AXIS_LEFT",
    "VIEW_TOGGLE_PERSPECTIVE",
    "VIEW_FRAME_ALL",
    "TOGGLE_QUAD_VIEW",
    "TOGGLE_MAXIMIZE_AREA",
    "TOGGLE_NODE_EDITOR",
    "DEPTH_WINDOW_DRAG",
    "TOGGLE_PYTHON_CONSOLE",
    "CAMERA_RESTORE_HOME",
    "NEXT_SIDEBAR_CATEGORY",
    "PREVIOUS_SIDEBAR_CATEGORY",
    "REMOVE_LAST_POINT",
    "APPLY_ALIGNMENT",
    "ALIGN_PREVIOUS_PAIR",
    "ALIGN_NEXT_PAIR",
    "INSERT_CROP_POLYGON_VERTEX",
    "REMOVE_CROP_POLYGON_VERTEX",
    "TOOL_SCALE_DISTANCE",
    "VR_SNAP_TURN_LEFT",
    "VR_SNAP_TURN_RIGHT",
    "VR_RECENTER",
    "EXIT_VR",
)


def _install_lf_stub(monkeypatch):
    panel_space = SimpleNamespace(
        SIDE_PANEL="SIDE_PANEL",
        FLOATING="FLOATING",
        VIEWPORT_OVERLAY="VIEWPORT_OVERLAY",
        MAIN_PANEL_TAB="MAIN_PANEL_TAB",
        SCENE_HEADER="SCENE_HEADER",
        BOTTOM_DOCK="BOTTOM_DOCK",
        STATUS_BAR="STATUS_BAR",
    )
    panel_height_mode = SimpleNamespace(FILL="fill", CONTENT="content")
    panel_option = SimpleNamespace(DEFAULT_CLOSED="DEFAULT_CLOSED", HIDE_HEADER="HIDE_HEADER")
    tool_mode = IntEnum("ToolMode", {name: index for index, name in enumerate(TOOL_MODE_NAMES)})
    action = IntEnum("Action", {name: index for index, name in enumerate(ACTION_NAMES)})

    state = SimpleNamespace(
        language=["en"],
        profiles=["Default", "Studio"],
        current_profile=["Default"],
        capturing=[False],
        waiting_double=[False],
        conflict=[None],
        captured=[],
        altgr_rejected=[False],
        triggers={},
        cleared=[],
        set_triggers=[],
        started=[],
        cancelled=0,
        section_request="",
        splat_drag_preferences={"format": "ply", "sh_degree": 3, "up_axis": -2},
        mcp_preferences={
            "enabled": True,
            "expose_network": False,
            "port": 45677,
            "request_logging": False,
            "safe_mode": False,
        },
        mcp_status={
            "enabled": True,
            "running": True,
            "phase": "running",
            "expose_network": False,
            "port": 45677,
            "request_count": 0,
            "success_count": 0,
            "error_count": 0,
            "request_logging": False,
            "endpoints": [],
            "log_file": "",
            "error": "",
            "error_kind": "none",
            "error_address": "",
            "error_port": 0,
            "safe_mode": False,
        },
        viewer_backend="auto",
        render_settings=SimpleNamespace(
            scene_upscaler="native",
            scene_upscaler_preset="native",
        ),
        scene_reconstruction_presets={"native": "native", "spatial": "quality"},
    )

    def get_captured_trigger():
        if not state.captured:
            return None
        state.capturing[0] = False
        return state.captured.pop(0)

    def set_trigger_binding(mode, action_value, trigger):
        state.set_triggers.append((mode, action_value, trigger))
        state.triggers[(mode, action_value)] = trigger
        return True

    def start_capture(mode, action_value):
        state.started.append((mode, action_value))
        state.capturing[0] = True

    def cancel_capture():
        state.cancelled += 1
        state.capturing[0] = False

    def take_altgr_capture_rejection():
        rejected, state.altgr_rejected[0] = state.altgr_rejected[0], False
        return rejected

    def get_allowed_trigger_kinds(action_value):
        if action_value in (action.CAMERA_ORBIT, action.CAMERA_PAN):
            return ["mouse_button", "mouse_drag"]
        if action_value in (action.CAMERA_ZOOM, action.CAMERA_ROLL, action.BRUSH_RESIZE):
            return ["mouse_scroll"]
        if action_value in (action.SELECTION_REPLACE, action.SELECTION_ADD, action.SELECTION_REMOVE):
            return ["mouse_button", "mouse_drag"]
        if action_value in (action.NODE_PICK, action.IMAGE_PREVIEW_REMOVE_POINT):
            return ["mouse_button"]
        if action_value == action.NODE_RECT_SELECT:
            return ["mouse_drag"]
        return ["key"]

    translations = {
        "input_settings.conflict_message":
            "{trigger} conflicts with {action} in {mode}",
        "input_settings.conflict_inline":
            "{binding} :: also {action}",
    }

    def tr(key):
        return translations.get(key, key)

    def set_scene_reconstruction(backend, preset):
        state.render_settings.scene_upscaler = str(backend)
        state.render_settings.scene_upscaler_preset = str(preset)
        state.scene_reconstruction_presets[str(backend)] = str(preset)
        return True

    def reset_scene_reconstruction_preferences():
        state.scene_reconstruction_presets = {"native": "native", "spatial": "quality"}

    keymap = SimpleNamespace(
        ToolMode=tool_mode,
        Action=action,
        bindings_revision=lambda: 0,
        get_available_profiles=lambda: list(state.profiles),
        get_current_profile=lambda: state.current_profile[0],
        get_tool_mode_name=lambda mode: f"Mode {mode.name}",
        get_action_name=lambda value: f"Action {value.name}",
        get_trigger_description=lambda value, mode: f"{mode.name}:{value.name}",
        get_trigger=lambda action_value, mode: state.triggers.get((mode, action_value)),
        set_trigger_binding=set_trigger_binding,
        find_conflict_for_action=lambda _mode, _action: state.conflict[0],
        get_allowed_trigger_kinds=get_allowed_trigger_kinds,
        is_capturing=lambda: state.capturing[0],
        is_waiting_for_double_click=lambda: state.waiting_double[0],
        take_altgr_capture_rejection=take_altgr_capture_rejection,
        load_profile=lambda name: state.current_profile.__setitem__(0, name),
        save_profile=lambda _name: None,
        reset_to_default=lambda: None,
        export_profile=lambda _path: None,
        import_profile=lambda _path: None,
        start_capture=start_capture,
        cancel_capture=cancel_capture,
        clear_binding=lambda mode, action_value: state.cleared.append((mode, action_value)),
        get_captured_trigger=get_captured_trigger,
    )

    lf_stub = ModuleType("lichtfeld")
    lf_stub.keymap = keymap
    lf_stub.get_camera_navigation_mode = lambda: "orbit"
    lf_stub.project_auto_save_on_close_enabled = lambda: True
    lf_stub.project_set_auto_save_on_close = lambda _enabled: None
    lf_stub.get_new_project_navigation_up_axis = lambda: "legacy_y"
    lf_stub.get_new_project_align_grid = lambda: True
    lf_stub.get_camera_view_snap_enabled = lambda: False
    lf_stub.get_zoom_toward_cursor_enabled = lambda: True
    lf_stub.set_zoom_toward_cursor_enabled = lambda _enabled: None
    lf_stub.ui = SimpleNamespace(
        get_camera_browse_repeat=lambda: True,
        set_camera_browse_repeat=lambda _enabled: None,
        get_camera_browse_repeat_rate=lambda: 5.0,
        set_camera_browse_repeat_rate=lambda _rate, persist=True: None,
        get_vr_preferences=lambda: {"enabled": False, "resolution_scale": 0.7,
                                    "scene_units_per_meter": 1.0, "move_speed": 1.5, "show_hands": True},
        get_vr_runtimes=lambda: {"active": "", "selected": "", "installed": []},
        get_vr_state=lambda: {"available": False, "active": False, "status": ""},
        PanelSpace=panel_space,
        PanelHeightMode=panel_height_mode,
        PanelOption=panel_option,
        get_panel=lambda _panel_id: SimpleNamespace(space=panel_space.BOTTOM_DOCK),
        screen=SimpleNamespace(
            areas=lambda: [],
            open_editor=lambda _editor: 0,
            close_editor=lambda _editor: False,
        ),
        set_sequencer_visible=lambda _visible: None,
        is_sequencer_visible=lambda: False,
        set_panel_enabled=lambda _panel_id, _enabled: None,
        tr=tr,
        get_current_language=lambda: state.language[0],
        get_viewer_backend_preference=lambda: state.viewer_backend,
        set_viewer_backend_preference=lambda value="auto": setattr(state, "viewer_backend", value),
        request_redraw=lambda: None,
        get_mcp_preferences=lambda: dict(state.mcp_preferences),
        get_mcp_port_override=lambda: None,
        get_project_location=lambda: "/home/tester/.lichtfeld/projects",
        get_project_location_preference=lambda: "",
        get_default_project_location=lambda: "/home/tester/.lichtfeld/projects",
        set_project_location=lambda path: "",
        clear_project_location=lambda: None,
        open_folder_dialog=lambda title, start: "",
        get_mcp_status=lambda: dict(state.mcp_status),
        take_preferences_section_request=lambda: "",
        get_vulkan_hardware=lambda: [],
        get_cuda_hardware=lambda: [],
        get_graphics_backend=lambda: "vulkan",
        get_gpu_runtime_status=lambda: dict(
            restart_required=False, tensor_backend="CUDA", tensor_gpu="Test GPU", rendering_gpu="Test GPU"),
        get_tensor_backend_preferences=lambda: dict(
            backend="auto", cuda_device="", vulkan_device="", rendering_vulkan_device="",
            cuda_available=True, vulkan_available=True, metal_available=False,
            vulkan_validation=0, force_fp32_half=False, force_no_atomic_float=False),
        themes=lambda: [],
        get_languages=lambda: [("en", "English")],
        get_theme=lambda: "dark",
        get_theme_family=lambda: "lichtfeld",
        get_theme_mode=lambda: "dark",
        get_ui_scale_preference=lambda: 0.0,
        get_native_floating_windows=lambda: getattr(state, "native_floating_windows", False),
        set_native_floating_windows=lambda enabled: setattr(state, "native_floating_windows", enabled),
        get_zoom_speed_preference=lambda: 0.0,
        set_zoom_speed_preference=lambda _speed: None,
        get_navigation_speed_preference=lambda: 0.0,
        set_navigation_speed_preference=lambda _speed: None,
        get_trackpad_preferences=lambda: {
            "device": "mouse", "swipe_pans": False, "swipe_speed": 50.0, "zoom_speed": 50.0,
        },
        set_trackpad_preferences=lambda *_args: None,
        remember_camera_navigation=lambda: False,
        remember_camera_view_snap=lambda: False,
        scene_graph_selection_markers=lambda: False,
        set_scene_graph_selection_markers=lambda _enabled: None,
        get_splat_drag_preferences=lambda: dict(state.splat_drag_preferences),
        set_splat_drag_preferences=lambda values: state.splat_drag_preferences.update(values),
        get_progress_bar_style=lambda: "classic",
        set_progress_bar_style=lambda _style: None,
        get_viewport_chrome_style=lambda: "translucent",
        set_viewport_chrome_style=lambda _style: None,
        get_viewport_toolbar_position=lambda: "centered",
        set_viewport_toolbar_position=lambda _position: None,
        get_scene_reconstruction_options=lambda: [
            {
                "id": "native",
                "label_key": "preferences.scene_reconstruction_off",
                "presets": [
                    {
                        "id": "native",
                        "label_key": "preferences.scene_reconstruction_off",
                        "input_scale": 1.0,
                    }
                ],
            },
            {
                "id": "spatial",
                "label_key": "preferences.scene_reconstruction_spatial",
                "presets": [
                    {
                        "id": "quality",
                        "label_key": "preferences.scene_reconstruction_quality",
                        "input_scale": 0.75,
                    },
                    {
                        "id": "balanced",
                        "label_key": "preferences.scene_reconstruction_balanced",
                        "input_scale": 0.67,
                    },
                    {
                        "id": "performance",
                        "label_key": "preferences.scene_reconstruction_performance",
                        "input_scale": 0.5,
                    },
                ],
            },
        ],
        get_scene_reconstruction_preset_preference=lambda backend: (
            state.scene_reconstruction_presets[backend]
        ),
        set_scene_reconstruction=set_scene_reconstruction,
        reset_scene_reconstruction_preferences=reset_scene_reconstruction_preferences,
    )
    lf_stub.get_render_settings = lambda: state.render_settings
    monkeypatch.setitem(sys.modules, "lichtfeld", lf_stub)
    return state


@pytest.fixture
def keymap_bindings_module(monkeypatch):
    project_root = Path(__file__).parent.parent.parent
    source_python = project_root / "src" / "python"
    if str(source_python) not in sys.path:
        sys.path.insert(0, str(source_python))

    for name in (
        "lfs_plugins.keymap_bindings",
        "lfs_plugins.preferences_panel",
        "lfs_plugins",
    ):
        sys.modules.pop(name, None)
    state = _install_lf_stub(monkeypatch)
    prefs = import_module("lfs_plugins.preferences_panel")
    return prefs, state


class _HandleStub:
    def __init__(self):
        self.records = {}
        self.dirty_fields = []
        self.dirty_all_calls = 0
        self.request_update_count = 0

    def update_record_list(self, name, rows):
        self.records[name] = rows

    def dirty(self, name):
        self.dirty_fields.append(name)

    def dirty_all(self):
        self.dirty_all_calls += 1

    def request_update(self):
        self.request_update_count += 1


class _ModelStub:
    def __init__(self):
        self.funcs = {}
        self.binds = {}
        self.events = {}
        self.record_lists = []
        self.handle = _HandleStub()

    def bind_func(self, name, getter):
        self.funcs[name] = getter

    def bind(self, name, getter, setter):
        self.binds[name] = (getter, setter)

    def bind_event(self, name, callback):
        self.events[name] = callback

    def bind_record_list(self, name):
        self.record_lists.append(name)

    def get_handle(self):
        return self.handle


class _ElementStub:
    def __init__(self):
        self.classes = {}
        self.text = ""
        self.listeners = []
        self.attributes = {}

    def set_class(self, name, value):
        self.classes[name] = value

    def set_text(self, value):
        self.text = value

    def add_event_listener(self, event_name, callback):
        self.listeners.append((event_name, callback))

    def get_attribute(self, name):
        return self.attributes.get(name)

    def parent(self):
        return None


class _DocStub:
    def __init__(self, with_conflict_overlay=False, with_bindings_table=False):
        self.elements = {}
        self.attributes = {}
        self.listeners = []
        if with_conflict_overlay:
            self.elements["binding-conflict-overlay"] = _ElementStub()
            self.elements["binding-conflict-message"] = _ElementStub()
        if with_bindings_table:
            self.elements["bindings-table"] = _ElementStub()

    def has_attribute(self, name):
        return name in self.attributes

    def set_attribute(self, name, value):
        self.attributes[name] = value

    def add_event_listener(self, name, callback):
        self.listeners.append((name, callback))

    def get_element_by_id(self, element_id):
        return self.elements.get(element_id)

    def query_selector_all(self, _selector):
        return []


class _EventStub:
    def __init__(self, target):
        self._target = target

    def target(self):
        return self._target


def _bind_panel(prefs):
    panel = prefs.PreferencesPanel()
    model = _ModelStub()
    ctx = SimpleNamespace(create_data_model=lambda name: model if name == "preferences" else None)
    panel.on_bind_model(ctx)
    return panel, model


def test_keymap_section_is_wired_through_preferences(keymap_bindings_module):
    prefs, _state = keymap_bindings_module
    assert "key_bindings" in prefs.PreferencesPanel.EXPANDABLE_SECTIONS

    panel, model = _bind_panel(prefs)
    section = panel._keymap

    assert section._handle is model.handle
    assert panel._handle is model.handle
    assert "panel_label" in model.funcs
    assert model.funcs["panel_label"]() == "preferences.title"
    assert "profile_idx" in model.binds
    assert "mode_idx" in model.binds
    assert "is_capturing" in model.funcs
    assert "bindings_hint" in model.funcs
    for event_name in (
        "save_profile",
        "reset_default",
        "export_profile",
        "import_profile",
        "replace_conflict",
        "cancel_conflict",
    ):
        assert event_name in model.events
    for list_name in ("profiles", "tool_modes", "binding_rows"):
        assert list_name in model.record_lists

    doc = _DocStub(with_conflict_overlay=True, with_bindings_table=True)
    panel.on_mount(doc)
    assert doc.elements["bindings-table"].listeners == [("click", section._on_table_click)]
    assert doc.elements["binding-conflict-overlay"].classes["hidden"] is True
    reset = panel._rendering_defaults._default_reset
    reset_listeners = [("dblclick", reset._on_double_click), ("mouseover", reset._on_hover)]
    assert all(doc.listeners.count(listener) == 1 for listener in reset_listeners)
    # The reset controller must coexist with scrubbing and keymap listeners.
    before_remount = list(doc.listeners)
    panel._rendering_defaults.mount(doc)
    assert doc.listeners == before_remount
    assert doc.elements["bindings-table"].listeners == [("click", section._on_table_click)]


def test_keymap_altgr_rejection_keeps_capture(keymap_bindings_module):
    prefs, state = keymap_bindings_module
    panel, model = _bind_panel(prefs)
    state.capturing[0] = state.altgr_rejected[0] = True
    panel.on_update(_DocStub())
    assert state.capturing[0] and model.funcs["bindings_hint"]() == "input_settings.altgr_capture_unsupported"


def test_keymap_builds_profile_and_mode_records(keymap_bindings_module):
    prefs, _state = keymap_bindings_module
    panel, _model = _bind_panel(prefs)
    section = panel._keymap

    section._rebuild_profile_records()
    section._rebuild_mode_records()

    assert section._handle.records["profiles"] == [
        {"index": "0", "label": "Default"},
        {"index": "1", "label": "Studio"},
    ]
    assert section._handle.records["tool_modes"] == [
        {"index": "0", "label": "Mode GLOBAL"},
        {"index": "1", "label": "Mode SELECTION"},
        {"index": "2", "label": "Mode TRANSLATE"},
        {"index": "3", "label": "Mode ROTATE"},
        {"index": "4", "label": "Mode SCALE"},
        {"index": "5", "label": "Mode ALIGN"},
        {"index": "6", "label": "Mode CROP_BOX"},
        {"index": "7", "label": "Mode WALK"},
        {"index": "8", "label": "Mode VR"},
        {"index": "9", "label": "Mode EDITOR"},
        {"index": "10", "label": "Mode IMAGE_PREVIEW"},
        {"index": "11", "label": "Mode CAPTURE"},
    ]


def test_keymap_selecting_the_active_profile_does_not_reload_it(keymap_bindings_module):
    # Catches the profile select reloading the active profile from disk when it binds.
    prefs, state = keymap_bindings_module
    panel, _model = _bind_panel(prefs)
    section = panel._keymap
    loads = []
    sys.modules["lichtfeld"].keymap.load_profile = lambda name: (loads.append(name), state.current_profile.__setitem__(0, name))

    section._set_profile_idx("0")
    assert loads == []

    section._set_profile_idx("1")
    assert loads == ["Studio"]


def test_keymap_builds_binding_rows_with_capture_state(keymap_bindings_module):
    prefs, state = keymap_bindings_module
    panel, _model = _bind_panel(prefs)
    section = panel._keymap
    state.capturing[0] = True
    section._rebinding_action = prefs.lf.keymap.Action.CAMERA_ORBIT
    section._rebinding_mode = prefs.lf.keymap.ToolMode.GLOBAL

    section._rebuild_binding_rows(prefs.lf.keymap.ToolMode.GLOBAL)

    rows = section._handle.records["binding_rows"]
    assert rows[0] == {
        "is_section": True,
        "section_title": "input_settings.section.navigation",
    }

    orbit_row = next(
        row for row in rows
        if not row["is_section"]
        and row["action_id"] == str(prefs.lf.keymap.Action.CAMERA_ORBIT.value)
    )
    assert orbit_row["desc_text"] == "input_settings.click_or_drag_mouse"
    assert orbit_row["desc_class"] == "preferences-binding-desc preferences-capturing"
    assert orbit_row["button_action"] == "cancel"
    assert orbit_row["button_label"] == "input_settings.cancel"
    assert orbit_row["button_class"] == "btn--error"

    pan_row = next(
        row for row in rows
        if not row["is_section"]
        and row["action_id"] == str(prefs.lf.keymap.Action.CAMERA_PAN.value)
    )
    assert pan_row["desc_text"] == "GLOBAL:CAMERA_PAN"
    assert pan_row["button_action"] == "rebind"
    assert pan_row["button_label"] == "input_settings.rebind"
    assert pan_row["button_class"] == "btn--primary"


def test_keymap_ensure_rows_does_not_rebuild_on_first_update(keymap_bindings_module):
    prefs, _state = keymap_bindings_module
    _panel, model = _bind_panel(prefs)
    section = _panel._keymap
    binding_rows_calls = []
    original_update_record_list = model.handle.update_record_list

    def update_record_list(name, rows):
        if name == "binding_rows":
            binding_rows_calls.append(rows)
        original_update_record_list(name, rows)

    model.handle.update_record_list = update_record_list

    section.ensure_binding_rows()
    section.on_update(_DocStub())

    assert len(binding_rows_calls) == 1


def test_keymap_marks_conflicting_binding_rows(keymap_bindings_module):
    prefs, state = keymap_bindings_module
    panel, _model = _bind_panel(prefs)
    section = panel._keymap
    state.conflict[0] = {
        "other_action": prefs.lf.keymap.Action.CAMERA_ZOOM,
        "other_mode": prefs.lf.keymap.ToolMode.GLOBAL,
    }

    section._rebuild_binding_rows(prefs.lf.keymap.ToolMode.GLOBAL)

    rows = section._handle.records["binding_rows"]
    orbit_row = next(
        row for row in rows
        if not row["is_section"]
        and row["action_id"] == str(prefs.lf.keymap.Action.CAMERA_ORBIT.value)
    )
    assert orbit_row["desc_text"] == "GLOBAL:CAMERA_ORBIT :: also Action CAMERA_ZOOM"
    assert orbit_row["desc_class"] == "preferences-binding-desc preferences-conflict"


def test_keymap_pending_capture_polls_until_the_key_arrives(keymap_bindings_module):
    # Catches a dirty-policy panel that never notices the native capture finishing.
    prefs, state = keymap_bindings_module
    panel, model = _bind_panel(prefs)
    section = panel._keymap
    doc = _DocStub(with_conflict_overlay=True)
    section.ensure_binding_rows()
    section._rebinding_action = prefs.lf.keymap.Action.CAMERA_ORBIT
    section._rebinding_mode = prefs.lf.keymap.ToolMode.GLOBAL
    section._previous_trigger = None
    state.capturing[0] = True

    panel.on_update(doc)
    assert model.handle.request_update_count == 1

    state.capturing[0] = False
    state.captured.append({"type": "key", "key": 85, "modifiers": 0})
    panel.on_update(doc)
    requests_after_capture = model.handle.request_update_count
    panel.on_update(doc)

    assert section._rebinding_action is None
    assert model.handle.request_update_count == requests_after_capture


def test_keymap_capture_conflict_prompts_to_replace(keymap_bindings_module):
    prefs, state = keymap_bindings_module
    panel, _model = _bind_panel(prefs)
    section = panel._keymap
    doc = _DocStub(with_conflict_overlay=True)
    section.ensure_binding_rows()

    old_trigger = {"type": "drag", "button": 2, "modifiers": 0}
    state.triggers[(prefs.lf.keymap.ToolMode.GLOBAL, prefs.lf.keymap.Action.CAMERA_ORBIT)] = old_trigger
    state.capturing[0] = False
    state.captured.append({"type": "drag", "button": 1, "modifiers": 0})
    state.conflict[0] = {
        "other_action": prefs.lf.keymap.Action.CAMERA_PAN,
        "other_mode": prefs.lf.keymap.ToolMode.GLOBAL,
    }
    section._rebinding_action = prefs.lf.keymap.Action.CAMERA_ORBIT
    section._rebinding_mode = prefs.lf.keymap.ToolMode.GLOBAL
    section._previous_trigger = old_trigger

    panel.on_update(doc)

    assert section._pending_conflict["action"] == prefs.lf.keymap.Action.CAMERA_ORBIT
    assert section._pending_conflict["other_action"] == prefs.lf.keymap.Action.CAMERA_PAN
    assert doc.elements["binding-conflict-overlay"].classes["hidden"] is False
    assert doc.elements["binding-conflict-message"].text == (
        "GLOBAL:CAMERA_ORBIT conflicts with Action CAMERA_PAN in Mode GLOBAL"
    )

    section._on_replace_conflict(None, None, None)

    assert state.cleared == [
        (prefs.lf.keymap.ToolMode.GLOBAL, prefs.lf.keymap.Action.CAMERA_PAN)
    ]
    assert section._pending_conflict is None
    assert doc.elements["binding-conflict-overlay"].classes["hidden"] is True


def test_keymap_capture_conflict_cancel_restores_previous_trigger(keymap_bindings_module):
    prefs, state = keymap_bindings_module
    panel, _model = _bind_panel(prefs)
    section = panel._keymap
    doc = _DocStub(with_conflict_overlay=True)

    old_trigger = {"type": "drag", "button": 2, "modifiers": 0}
    section._doc = doc
    section._pending_conflict = {
        "mode": prefs.lf.keymap.ToolMode.GLOBAL,
        "action": prefs.lf.keymap.Action.CAMERA_ORBIT,
        "other_mode": prefs.lf.keymap.ToolMode.GLOBAL,
        "other_action": prefs.lf.keymap.Action.CAMERA_PAN,
        "previous_trigger": old_trigger,
    }

    section._on_cancel_conflict(None, None, None)

    assert state.cleared == [
        (prefs.lf.keymap.ToolMode.GLOBAL, prefs.lf.keymap.Action.CAMERA_ORBIT)
    ]
    assert state.set_triggers == [
        (prefs.lf.keymap.ToolMode.GLOBAL, prefs.lf.keymap.Action.CAMERA_ORBIT, old_trigger)
    ]
    assert section._pending_conflict is None
    assert doc.elements["binding-conflict-overlay"].classes["hidden"] is True


def test_keymap_language_change_rebuilds_and_dirties_all(keymap_bindings_module):
    prefs, state = keymap_bindings_module
    panel, _model = _bind_panel(prefs)
    section = panel._keymap
    section.ensure_binding_rows()
    section._last_profiles = list(state.profiles)
    section._last_lang = "en"
    section._last_current_profile = "Default"
    section._last_capturing = False
    section._last_state_key = (
        section._selected_mode_idx,
        None,
        False,
        "Default",
        "en",
    )

    state.language[0] = "de"

    # Check the section's invalidation independently of the parent panel refresh.
    section.on_update(_DocStub())

    assert section._last_lang == "de"
    assert section._handle.dirty_all_calls == 1
    assert section._handle.records["profiles"][0]["label"] == "Default"
    assert section._handle.records["tool_modes"][0]["label"] == "Mode GLOBAL"
    assert section._handle.records["binding_rows"][0]["is_section"] is True


def test_keymap_selection_mode_shows_only_streamlined_depth_actions(keymap_bindings_module):
    prefs, _state = keymap_bindings_module
    panel, _model = _bind_panel(prefs)
    section = panel._keymap

    section._rebuild_binding_rows(prefs.lf.keymap.ToolMode.SELECTION)

    action_ids = {
        row["action_id"]
        for row in section._handle.records["binding_rows"]
        if not row["is_section"]
    }
    section_titles = {
        row["section_title"]
        for row in section._handle.records["binding_rows"]
        if row["is_section"]
    }

    assert str(prefs.lf.keymap.Action.TOGGLE_SELECTION_DEPTH_FILTER.value) in action_ids
    assert str(prefs.lf.keymap.Action.DEPTH_ADJUST_FAR.value) in action_ids
    assert str(prefs.lf.keymap.Action.CONFIRM_POLYGON.value) in action_ids
    assert str(prefs.lf.keymap.Action.CANCEL_POLYGON.value) in action_ids
    assert str(prefs.lf.keymap.Action.UNDO_POLYGON_VERTEX.value) in action_ids
    assert str(prefs.lf.keymap.Action.DELETE_SELECTED.value) in action_ids
    assert "input_settings.section.depth" in section_titles
    assert str(prefs.lf.keymap.Action.TOGGLE_DEPTH_MODE.value) not in action_ids
    assert str(prefs.lf.keymap.Action.DEPTH_ADJUST_NEAR.value) not in action_ids
    assert str(prefs.lf.keymap.Action.DEPTH_ADJUST_SIDE.value) not in action_ids


def test_keymap_transform_mode_exposes_node_picking(keymap_bindings_module):
    prefs, _state = keymap_bindings_module
    panel, _model = _bind_panel(prefs)
    section = panel._keymap

    section._rebuild_binding_rows(prefs.lf.keymap.ToolMode.TRANSLATE)

    action_ids = {
        row["action_id"]
        for row in section._handle.records["binding_rows"]
        if not row["is_section"]
    }
    section_titles = {
        row["section_title"]
        for row in section._handle.records["binding_rows"]
        if row["is_section"]
    }

    assert "input_settings.section.node_picking" in section_titles
    assert str(prefs.lf.keymap.Action.NODE_PICK.value) in action_ids
    assert str(prefs.lf.keymap.Action.NODE_RECT_SELECT.value) in action_ids
    assert str(prefs.lf.keymap.Action.DELETE_NODE.value) in action_ids
    assert str(prefs.lf.keymap.Action.CAMERA_ORBIT.value) not in action_ids
    assert str(prefs.lf.keymap.Action.CAMERA_PAN.value) not in action_ids
    assert str(prefs.lf.keymap.Action.UNDO.value) not in action_ids
    assert "input_settings.section.editing" not in section_titles


def test_keymap_global_mode_exposes_system_sections(keymap_bindings_module):
    prefs, _state = keymap_bindings_module
    panel, _model = _bind_panel(prefs)
    section = panel._keymap

    section._rebuild_binding_rows(prefs.lf.keymap.ToolMode.GLOBAL)

    action_ids = {
        row["action_id"]
        for row in section._handle.records["binding_rows"]
        if not row["is_section"]
    }

    assert str(prefs.lf.keymap.Action.TOOL_TRANSLATE.value) in action_ids
    assert str(prefs.lf.keymap.Action.TOGGLE_UI.value) in action_ids
    assert str(prefs.lf.keymap.Action.OPEN_PREFERENCES.value) in action_ids
    assert str(prefs.lf.keymap.Action.HISTOGRAM_ZOOM_MARKED.value) in action_ids
    assert str(prefs.lf.keymap.Action.TOGGLE_CAMERA_FRUSTUMS.value) in action_ids
    assert str(prefs.lf.keymap.Action.TOGGLE_GRID.value) in action_ids
    assert str(prefs.lf.keymap.Action.SEQUENCER_PLAY_PAUSE.value) in action_ids
    assert str(prefs.lf.keymap.Action.TOGGLE_MCP_SERVER.value) in action_ids
    assert str(prefs.lf.keymap.Action.TOGGLE_MCP_BINDING.value) in action_ids


def test_keymap_section_delegates_rebind_and_cancel_clicks(keymap_bindings_module):
    prefs, state = keymap_bindings_module
    panel, _model = _bind_panel(prefs)
    section = panel._keymap

    action = prefs.lf.keymap.Action.CAMERA_ORBIT
    mode = prefs.lf.keymap.ToolMode.GLOBAL
    old_trigger = {"type": "drag", "button": 2, "modifiers": 0}
    state.triggers[(mode, action)] = old_trigger

    button = _ElementStub()
    button.attributes = {
        "data-btn-action": "rebind",
        "data-action-id": str(action.value),
        "data-mode-id": str(mode.value),
    }
    section._on_table_click(_EventStub(button))

    assert section._rebinding_action == action
    assert section._rebinding_mode == mode
    assert section._previous_trigger == old_trigger
    assert state.started == [(mode, action)]
    assert state.capturing[0] is True
    assert "is_capturing" in section._handle.dirty_fields

    button.attributes["data-btn-action"] = "cancel"
    section._on_table_click(_EventStub(button))

    assert state.cancelled == 1
    assert section._rebinding_action is None
    assert section._rebinding_mode is None
    assert section._previous_trigger is None
    assert state.capturing[0] is False


def test_image_preview_scope_exposes_all_controls_in_preferences(keymap_bindings_module):
    prefs, _state = keymap_bindings_module
    panel, model = _bind_panel(prefs)
    section = panel._keymap
    mode = prefs.lf.keymap.ToolMode.IMAGE_PREVIEW
    assert mode in section.TOOL_MODES
    section._rebuild_binding_rows(mode)
    rows = [row for row in model.handle.records["binding_rows"] if not row["is_section"]]
    assert {row["action_id"] for row in rows} == {
        str(action.value) for action in (prefs.lf.keymap.Action.IMAGE_PREVIEW_DELETE,
                                        prefs.lf.keymap.Action.IMAGE_PREVIEW_GENERATE,
                                        prefs.lf.keymap.Action.IMAGE_PREVIEW_REMOVE_POINT)}
    assert all(row["mode_id"] == str(mode.value) for row in rows)
    assert section._capture_prompt(prefs.lf.keymap.Action.IMAGE_PREVIEW_REMOVE_POINT) == "input_settings.click_mouse"
