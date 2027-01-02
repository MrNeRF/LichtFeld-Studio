# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for hook-driven viewport toolbar updates."""

import inspect
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock
import json
import sys

import pytest

from rcss_test_support import rule_body


def _install_stub_modules(monkeypatch):
    hook_calls = []
    remove_calls = []

    lf_stub = ModuleType("lichtfeld")
    lf_stub.get_collision_state = lambda: {"has_collision": False}
    lf_stub.get_render_mode_controls_open = lambda: False
    lf_stub.set_render_mode_controls_open = lambda _open: None
    lf_stub.ui = SimpleNamespace(
        get_model_alignment_state=lambda: SimpleNamespace(active=False),
        ModelAlignmentDisplayMode=SimpleNamespace(SEPARATE="separate", OVERLAY_LEFT="overlay_left",
                                                  OVERLAY_RIGHT="overlay_right", WIPE="wipe"),
        PanelSpace=SimpleNamespace(FLOATING="FLOATING", BOTTOM_DOCK="BOTTOM_DOCK"),
        add_hook=lambda panel, section, callback, position="append": hook_calls.append(
            (panel, section, callback, position)
        ),
        remove_hook=lambda panel, section, callback: remove_calls.append(
            (panel, section, callback)
        ),
        get_active_tool=lambda: "",
        get_active_submode=lambda: "",
        get_panel=lambda _panel_id: SimpleNamespace(space="BOTTOM_DOCK"),
        get_bottom_dock_active_tab=lambda: "",
        set_bottom_dock_active_tab=lambda _panel_id: None,
        set_sequencer_visible=lambda _visible: None,
        is_sequencer_visible=lambda: False,
        set_panel_enabled=lambda _panel_id, _enabled: None,
        rml=SimpleNamespace(get_document=lambda _name: None),
    )
    monkeypatch.setitem(sys.modules, "lichtfeld", lf_stub)

    tools_mod = ModuleType("lfs_plugins.tools")

    class _ToolRegistryStub:
        @staticmethod
        def get_all():
            return []

        @staticmethod
        def get(_tool_id):
            return None

        @staticmethod
        def clear_active():
            return None

        @staticmethod
        def set_active(_tool_id):
            return None

        @staticmethod
        def sync_native_active():
            return None

    tools_mod.ToolRegistry = _ToolRegistryStub
    monkeypatch.setitem(sys.modules, "lfs_plugins.tools", tools_mod)

    op_context_mod = ModuleType("lfs_plugins.op_context")
    op_context_mod.get_context = lambda: SimpleNamespace()
    monkeypatch.setitem(sys.modules, "lfs_plugins.op_context", op_context_mod)

    ui_pkg = ModuleType("lfs_plugins.ui")
    ui_pkg.__path__ = []
    ui_pkg.RuntimeState = SimpleNamespace(
        trainer_state=SimpleNamespace(value="idle"),
        language_generation=SimpleNamespace(value=0),
    )
    ui_pkg.native_value = lambda _field, fallback: fallback
    monkeypatch.setitem(sys.modules, "lfs_plugins.ui", ui_pkg)

    return hook_calls, remove_calls


class _DataModelHandleStub:
    def __init__(self):
        self.dirty_all_calls = 0
        self.dirty_calls = []
        self.request_update_calls = 0
        self.record_updates = {}

    def dirty_all(self):
        self.dirty_all_calls += 1

    def dirty(self, name):
        self.dirty_calls.append(name)

    def request_update(self):
        self.request_update_calls += 1

    def update_record_list(self, name, records):
        self.record_updates[name] = records


class _DataModelStub:
    def __init__(self):
        self.bound_binds = {}
        self.bound_funcs = {}
        self.bound_events = {}
        self.bound_record_lists = []
        self.handle = _DataModelHandleStub()

    def bind(self, name, getter, setter):
        self.bound_binds[name] = (getter, setter)

    def bind_func(self, name, getter):
        self.bound_funcs[name] = getter

    def bind_event(self, name, callback):
        self.bound_events[name] = callback

    def bind_record_list(self, name):
        self.bound_record_lists.append(name)

    def get_handle(self):
        return self.handle


class _ElementStub:
    def __init__(self, element_id):
        self.element_id = element_id
        self.classes = {"hidden"}
        self.attributes = {}
        self.properties = {}
        self.text = ""
        self.animations = []
        self.listeners = {}

    def set_class(self, name, enabled):
        if enabled:
            self.classes.add(name)
        else:
            self.classes.discard(name)

    def set_text(self, text):
        self.text = text

    def get_attribute(self, name, fallback=""):
        return self.attributes.get(name, fallback)

    def set_attribute(self, name, value):
        self.attributes[name] = value

    def set_property(self, name, value):
        self.properties[name] = value
        return True

    def remove_property(self, name):
        self.properties.pop(name, None)

    def animate(
        self,
        property_name,
        target_value,
        duration,
        tween="quadratic-out",
        start_value=None,
        remove_on_complete=False,
    ):
        self.animations.append(
            (
                property_name,
                target_value,
                duration,
                tween,
                start_value,
                remove_on_complete,
            )
        )
        return True

    def add_event_listener(self, event_name, callback):
        self.listeners.setdefault(event_name, []).append(callback)


class _DocumentStub:
    def __init__(self):
        self.elements = {
            element_id: _ElementStub(element_id)
            for element_id in (
                "overlay-body",
                "dm-root",
                "depth-view-block",
                "gt-compare-mode-block",
                "viewport-export-block",
                "viewport-export-status",
                "selection-block",
                "transform-block",
            )
        }

    def get_element_by_id(self, element_id):
        return self.elements.get(element_id)

    def add_event_listener(self, event_name, callback):
        pass

    def query_selector_all(self, selector):
        return []


def _install_timer_stub(module, monkeypatch):
    timers = []

    class _TimerStub:
        def __init__(self, delay, callback):
            self.delay = delay
            self.callback = callback
            self.daemon = False
            self.cancelled = False
            self.started = False

        def start(self):
            self.started = True
            timers.append(self)

        def cancel(self):
            self.cancelled = True

    monkeypatch.setattr(module.threading, "Timer", _TimerStub)
    return timers


@pytest.fixture
def toolbar_module(monkeypatch):
    project_root = Path(__file__).parent.parent.parent
    source_python = project_root / "src" / "python"
    if str(source_python) in sys.path:
        sys.path.remove(str(source_python))
    sys.path.insert(0, str(source_python))

    sys.modules.pop("lfs_plugins", None)
    sys.modules.pop("lfs_plugins.toolbar", None)
    sys.modules.pop("lfs_plugins.depth_view_controls", None)
    sys.modules.pop("lfs_plugins.selection_controls", None)
    sys.modules.pop("lfs_plugins.transform_controls", None)
    sys.modules.pop("lfs_plugins.viewport_export_controls", None)
    hook_calls, remove_calls = _install_stub_modules(monkeypatch)
    module = import_module("lfs_plugins.toolbar")
    return module, hook_calls, remove_calls


def test_toolbar_binds_overlay_model_fields(toolbar_module):
    module, _hook_calls, _remove_calls = toolbar_module
    model = _DataModelStub()

    module.reset_overlay_state()
    module.bind_overlay_model(model)

    assert "camera_flyout_open" not in model.bound_funcs
    assert "render_flyout_open" not in model.bound_funcs
    assert "selection_flyout_open" not in model.bound_funcs
    assert "transform_flyout_open" not in model.bound_funcs
    assert "selection_group_buttons" in model.bound_record_lists
    assert "selection_mode_buttons" in model.bound_record_lists
    assert "selection_volume_gizmo_buttons" in model.bound_record_lists
    assert "transform_group_buttons" in model.bound_record_lists
    assert "transform_tool_buttons" in model.bound_record_lists
    assert "mirror_group_buttons" in model.bound_record_lists
    assert "crop_group_buttons" in model.bound_record_lists
    assert "crop_enable_buttons" in model.bound_record_lists
    assert "crop_settings_buttons" in model.bound_record_lists
    assert "crop_object_buttons" in model.bound_record_lists
    assert "crop_transform_buttons" in model.bound_record_lists
    assert "crop_action_buttons" in model.bound_record_lists
    assert "align_action_buttons" in model.bound_record_lists
    assert "utility_primary_buttons" in model.bound_record_lists
    assert "camera_mode_buttons" in model.bound_record_lists
    assert "show_transform_space_controls" in model.bound_funcs
    assert "show_transform_pivot_controls" in model.bound_funcs
    assert "show_align_toolbar" in model.bound_funcs
    assert "show_scale_distance_toolbar" in model.bound_funcs
    assert "scale_distance_can_apply" in model.bound_funcs
    assert "scale_distance_can_reset" in model.bound_funcs
    assert "scale_distance_measured_str" in model.bound_funcs
    assert "scale_distance_target_str" in model.bound_binds
    assert "show_crop_toolbar" in model.bound_funcs
    assert "show_crop_edit_controls" in model.bound_funcs
    assert "show_crop_enable_separator" in model.bound_funcs
    assert "crop_roi_settings_open" in model.bound_funcs
    assert "crop_roi_params_available" in model.bound_funcs
    assert "label_crop_roi_settings" in model.bound_funcs
    assert "label_cropbox_lr_scale" in model.bound_funcs
    assert "label_cropbox_loss_weight" in model.bound_funcs
    assert "cropbox_lr_scale" in model.bound_binds
    assert "cropbox_loss_weight" in model.bound_binds
    assert "label_cropbox_growth_inside" in model.bound_funcs
    assert "cropbox_growth_inside_percent" in model.bound_funcs
    assert "cropbox_growth_inside" in model.bound_binds
    assert "label_crop_to_cropbox" in model.bound_funcs
    assert "crop_to_cropbox" in model.bound_binds
    assert "show_selection_volume_gizmos" in model.bound_funcs
    assert "toolbar_action" in model.bound_events
    assert "selection_tool_label" not in model.bound_funcs
    assert "selection_mode_label" not in model.bound_funcs
    assert "selection_depth_mode_active" in model.bound_funcs
    assert "selection_can_delete" in model.bound_funcs
    assert "selection_can_undo" in model.bound_funcs
    assert "selection_can_redo" in model.bound_funcs
    assert "selection_depth_near_str" in model.bound_binds
    assert "selection_depth_far_str" in model.bound_binds
    assert "selection_depth_near_slider_min" in model.bound_funcs
    assert "selection_depth_near_slider_max" in model.bound_funcs
    assert "selection_depth_far_slider_min" in model.bound_funcs
    assert "selection_depth_far_slider_max" in model.bound_funcs
    assert "selection_action" in model.bound_events
    assert "gt_compare_mode_value" in model.bound_binds
    assert "gt_compare_depth_mode_value" in model.bound_funcs
    assert "transform_show_translate" in model.bound_funcs
    assert "transform_show_rotate" in model.bound_funcs
    assert "transform_show_scale" in model.bound_funcs
    assert "transform_bake_label" in model.bound_funcs
    assert "transform_show_actions" in model.bound_funcs
    assert "transform_pos_x_str" in model.bound_binds
    assert "transform_num_step" in model.bound_events
    assert "viewport_export_tool_label" in model.bound_funcs
    assert "viewport_export_format_value" in model.bound_binds
    assert "viewport_export_resolution_value" in model.bound_binds
    assert "viewport_export_transparency" in model.bound_binds
    assert "viewport_export_custom_width_str" in model.bound_binds
    assert "viewport_export_custom_height_str" in model.bound_binds
    assert "viewport_export_can_export" in model.bound_funcs
    assert "viewport_export_action" in model.bound_events


@pytest.mark.parametrize("explicit_activation", [False, True])
def test_bottom_dock_toolbar_selection_and_dispatch_rules(toolbar_module, monkeypatch, explicit_activation):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    spaces = {
        module._SEQUENCER_PANEL_ID: lf_stub.ui.PanelSpace.BOTTOM_DOCK,
        module._HISTOGRAM_PANEL_ID: lf_stub.ui.PanelSpace.BOTTOM_DOCK,
    }
    visible = {module._SEQUENCER_PANEL_ID: False, module._HISTOGRAM_PANEL_ID: False}
    active = [""]
    monkeypatch.setattr(
        lf_stub.ui,
        "get_panel",
        lambda panel_id: SimpleNamespace(space=spaces[panel_id]),
        raising=False,
    )
    monkeypatch.setattr(lf_stub.ui, "get_bottom_dock_active_tab", lambda: active[0], raising=False)

    assert not module._bottom_dock_panel_selected(module._HISTOGRAM_PANEL_ID, False)
    visible[module._HISTOGRAM_PANEL_ID] = True
    assert not module._bottom_dock_panel_selected(module._HISTOGRAM_PANEL_ID, True)
    active[0] = module._HISTOGRAM_PANEL_ID
    assert module._bottom_dock_panel_selected(module._HISTOGRAM_PANEL_ID, True)

    calls = []
    set_visible = lambda value: calls.append(("visible", value))
    set_active = lambda panel_id: (calls.append(("active", panel_id)), active.__setitem__(0, panel_id))
    collapsed = [False]
    if explicit_activation:
        monkeypatch.setattr(lf_stub.ui, "activate_bottom_dock_tab", set_active, raising=False)
        monkeypatch.setattr(lf_stub.ui, "is_bottom_dock_collapsed", lambda: collapsed[0], raising=False)
        monkeypatch.setattr(
            lf_stub.ui, "set_bottom_dock_active_tab", lambda _: pytest.fail("passive setter called")
        )
    else:
        monkeypatch.setattr(lf_stub.ui, "set_bottom_dock_active_tab", set_active, raising=False)

    active[0] = ""
    module._toggle_bottom_dock_panel(module._HISTOGRAM_PANEL_ID, False, set_visible)
    assert calls[-2:] == [("visible", True), ("active", module._HISTOGRAM_PANEL_ID)]

    calls.clear()
    active[0] = module._SEQUENCER_PANEL_ID
    module._toggle_bottom_dock_panel(module._HISTOGRAM_PANEL_ID, True, set_visible)
    assert calls == [("active", module._HISTOGRAM_PANEL_ID)]

    calls.clear()
    active[0] = module._HISTOGRAM_PANEL_ID
    module._toggle_bottom_dock_panel(module._HISTOGRAM_PANEL_ID, True, set_visible)
    assert calls == [("visible", False)]

    if explicit_activation:
        collapsed[0] = True
        calls.clear()
        assert not module._bottom_dock_panel_selected(module._HISTOGRAM_PANEL_ID, True)
        module._toggle_bottom_dock_panel(module._HISTOGRAM_PANEL_ID, True, set_visible)
        assert calls == [("active", module._HISTOGRAM_PANEL_ID)]

    spaces[module._HISTOGRAM_PANEL_ID] = lf_stub.ui.PanelSpace.FLOATING
    calls.clear()
    module._toggle_bottom_dock_panel(module._HISTOGRAM_PANEL_ID, True, set_visible)
    assert calls == [("visible", False)]

    calls.clear()
    module._toggle_bottom_dock_panel(module._HISTOGRAM_PANEL_ID, False, set_visible)
    assert calls == [("visible", True)]


def test_toolbar_attach_handle_marks_model_dirty(toolbar_module):
    module, _hook_calls, _remove_calls = toolbar_module
    handle = _DataModelHandleStub()

    module.reset_overlay_state()
    module.attach_overlay_model_handle(handle)

    assert handle.dirty_all_calls == 1


def test_gt_compare_controls_track_depth_visualization_mode(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    monkeypatch.setattr(lf_stub.ui, "get_split_view_mode", lambda: "gt_comparison", raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_gt_comparison_mode", lambda: "depth", raising=False)
    monkeypatch.setattr(lf_stub, "get_depth_view_mode", lambda: "gray", raising=False)

    model = _DataModelStub()
    doc = _DocumentStub()
    controller = module.GTCompareControlsController()
    controller.bind_model(model)
    controller.mount(doc)

    assert controller.update(doc) == "visibility,mode"
    assert model.bound_funcs["gt_compare_depth_mode_value"]() == "gray"
    assert "gt_compare_depth_mode_value" in model.handle.dirty_calls
    assert "hidden" not in doc.elements["gt-compare-mode-block"].classes


def test_gt_compare_controls_select_loss_and_follow_external_mode_changes(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    state = {"mode": "rgb", "depth": "palette"}
    monkeypatch.setattr(lf_stub.ui, "get_split_view_mode", lambda: "gt_comparison", raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_gt_comparison_mode", lambda: state["mode"], raising=False)
    monkeypatch.setattr(lf_stub.ui, "set_gt_comparison_mode", lambda mode: state.update(mode=mode), raising=False)
    monkeypatch.setattr(lf_stub, "get_depth_view_mode", lambda: state["depth"], raising=False)
    model = _DataModelStub()
    doc = _DocumentStub()
    controller = module.GTCompareControlsController()
    controller.bind_model(model)
    controller.mount(doc)
    controller.update(doc)
    controller._set_mode(" LOSS ")
    assert state["mode"] == "loss"
    assert controller._mode == "loss"
    state.update(mode="depth", depth="gray")
    assert controller.update(doc) == "mode"
    assert model.bound_funcs["gt_compare_depth_mode_value"]() == "gray"
    assert controller.update(doc) is None


def test_button_record_resolves_toolbar_tooltip(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]

    monkeypatch.setattr(lf_stub.ui, "tr", lambda key: {"toolbar.home": "Home"}.get(key, key), raising=False)

    localized = module._button_record(
        "util-home",
        "home",
        "",
        "../icon/home.png",
        tooltip_key="toolbar.home",
        tooltip_text="Fallback Home",
    )
    fallback = module._button_record(
        "util-custom",
        "noop",
        "",
        "../icon/custom.png",
        tooltip_key="toolbar.missing",
        tooltip_text="Custom Tool",
    )

    assert localized["tooltip_text"] == "Home"
    assert fallback["tooltip_text"] == "Custom Tool"


def test_shortcut_buttons_declare_actions_without_cached_text(toolbar_module):
    module, _hook_calls, _remove_calls = toolbar_module
    button = module._button_record(
        "util-home", "home", "", "../icon/home.png", action_id="CAMERA_RESET_HOME"
    )
    assert button["action_id"] == "CAMERA_RESET_HOME"
    assert "shortcut_text" not in button

    resources = Path(__file__).resolve().parents[2] / "src" / "visualizer" / "gui" / "rmlui" / "resources"
    overlay = (resources / "viewport_overlay.rml").read_text(encoding="utf-8")
    assert "data-attr-data-shortcut" not in overlay
    assert 'data-attr-data-action="button.action_id"' in overlay
    assert 'data-action="delete_selected"' in overlay
    assert 'data-keymap-mode="selection"' in overlay
    projects = (resources / "asset_manager.rml").read_text(encoding="utf-8")
    assert 'data-keymap-action="asset_refresh"' in projects
    assert 'data-keymap-action="asset_gallery_primary"' in projects
    assert 'data-keymap-action="asset_gallery_copy_link"' in projects
    scene = (resources / "scene_tree.rml").read_text(encoding="utf-8")
    assert 'data-keymap-action="toggle_scene_selection_training"' in scene
    assert 'data-keymap-action="toggle_grid"' in (resources / "rendering.rml").read_text(encoding="utf-8")
    assert 'data-keymap-action="toggle_camera_frustums"' in (resources / "rendering.rml").read_text(encoding="utf-8")
    assert 'data-keymap-action="toggle_ui"' in (resources / "menubar.rml").read_text(encoding="utf-8")


def test_selection_tool_uses_centered_modes(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    state = SimpleNamespace(active_tool="", active_submode="")
    lf_stub.keymap = SimpleNamespace(
        Action=SimpleNamespace(TOOL_SELECT="tool-select", SELECT_MODE_CENTERS="select-mode-centers"),
        ToolMode=SimpleNamespace(GLOBAL="global"),
        is_bound=lambda action, mode: True,
        get_trigger_description=lambda action, mode: {
            ("tool-select", "global"): "Alt+8",
            ("select-mode-centers", "global"): "Ctrl+9",
        }.get((action, mode), ""),
    )
    select_tool = SimpleNamespace(
        id="builtin.select",
        icon="selection",
        label="Select",
        shortcut="1",
        submodes=(
            SimpleNamespace(id="centers", label="Centers", icon="circle-dot", shortcut=""),
            SimpleNamespace(id="rectangle", label="Rectangle", icon="rectangle", shortcut=""),
            SimpleNamespace(id="lasso", label="Lasso", icon="lasso", shortcut=""),
        ),
        pivot_modes=(),
        selected=None,
        can_activate=lambda _context: True,
    )

    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: state.active_tool, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_submode", lambda: state.active_submode, raising=False)
    monkeypatch.setattr(lf_stub.ui, "set_selection_mode", lambda mode, mark_session_dirty=True: setattr(state, "active_submode", mode), raising=False)
    monkeypatch.setattr(module.ToolRegistry, "get_all", staticmethod(lambda: [select_tool]), raising=False)
    monkeypatch.setattr(
        module.ToolRegistry,
        "get",
        staticmethod(lambda tool_id: select_tool if tool_id == "builtin.select" else None),
        raising=False,
    )
    monkeypatch.setattr(
        module.ToolRegistry,
        "set_active",
        staticmethod(lambda tool_id: setattr(state, "active_tool", tool_id)),
        raising=False,
    )
    monkeypatch.setattr(
        module.ToolRegistry,
        "clear_active",
        staticmethod(lambda: setattr(state, "active_tool", "")),
        raising=False,
    )

    controller = module._GizmoToolbarController()
    snapshot = controller.snapshot()

    assert snapshot["show_transform_toolbar"] is False
    assert snapshot["show_mirror_toolbar"] is False
    assert snapshot["show_transform_space_controls"] is False
    assert snapshot["show_transform_pivot_controls"] is False
    assert snapshot["selection_group_buttons"][0]["button_id"] == "group-selection"
    assert snapshot["selection_group_buttons"][0]["action"] == "tool"
    assert snapshot["selection_group_buttons"][0]["value"] == "builtin.select"
    assert snapshot["selection_group_buttons"][0]["icon_src"] == "../icon/selection.png"
    assert snapshot["selection_group_buttons"][0]["tooltip_text"] == "Select"
    assert snapshot["selection_group_buttons"][0]["action_id"] == "TOOL_SELECT"
    assert snapshot["selection_mode_buttons"][0]["action_id"] == "SELECT_MODE_CENTERS"
    assert all("shortcut_text" not in button for button in snapshot["selection_group_buttons"] + snapshot["selection_mode_buttons"])
    assert [button["action"] for button in snapshot["selection_mode_buttons"]] == [
        "selection_mode",
        "selection_mode",
        "selection_mode",
    ]

    controller.dispatch("selection_mode", "lasso")

    snapshot = controller.snapshot()
    assert state.active_tool == "builtin.select"
    assert state.active_submode == "lasso"
    assert snapshot["selection_group_buttons"][0]["selected"] is True
    assert snapshot["selection_group_buttons"][0]["icon_src"] == "../icon/selection.png"
    assert next(button for button in snapshot["selection_mode_buttons"] if button["value"] == "lasso")["selected"] is True

    controller.dispatch("tool", "builtin.select")
    snapshot = controller.snapshot()

    assert state.active_tool == ""
    assert snapshot["selection_group_buttons"][0]["selected"] is False


def test_histogram_toolbar_entry_is_a_selection_mode_not_a_utility(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    select_tool = SimpleNamespace(
        id="builtin.select",
        icon="selection",
        label="Select",
        submodes=(SimpleNamespace(id="centers", label="Centers", icon="circle-dot"),),
        can_activate=lambda _context: True,
    )
    monkeypatch.setattr(module, "histogram_mode_available", lambda _context: True)
    monkeypatch.setattr(lf_stub.ui, "get_active_submode", lambda: "centers", raising=False)
    monkeypatch.setattr(lf_stub.ui, "is_panel_enabled", lambda _panel_id: False, raising=False)

    _groups, modes = module._GizmoToolbarController()._build_selection_records(
        select_tool, "builtin.select", SimpleNamespace()
    )
    utility_source = inspect.getsource(module._UtilityToolbarController.snapshot)

    histogram = next(button for button in modes if button["button_id"] == "selection-histogram")
    assert histogram["action"] == "toggle_histogram"
    assert histogram["tooltip_text"] == "Histogram"
    assert "util-histogram" not in utility_source


def test_toolbar_default_submodes_do_not_mark_session_dirty(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    calls = []
    monkeypatch.setattr(
        lf_stub.ui,
        "set_selection_mode",
        lambda mode, mark_session_dirty=True: calls.append((mode, mark_session_dirty)),
        raising=False,
    )
    monkeypatch.setattr(lf_stub.ui, "get_transform_space", lambda: 0, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_submode", lambda: "", raising=False)
    select_tool = SimpleNamespace(
        id="builtin.select",
        icon="selection",
        label="Select",
        can_activate=lambda _context: True,
        submodes=(SimpleNamespace(id="centers", label="Centers", icon="circle-dot"),),
    )
    crop_tool = SimpleNamespace(
        id="builtin.cropbox",
        submodes=(SimpleNamespace(id="translate", label="Translate", icon="move"),),
    )

    module._GizmoToolbarController()._build_selection_records(
        select_tool, "builtin.select", SimpleNamespace()
    )
    module._GizmoToolbarController()._build_submode_records(
        "builtin.cropbox", crop_tool
    )

    assert calls == [("centers", False), ("translate", False)]

def test_transform_and_mirror_tools_use_centered_subtool_rows(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    state = SimpleNamespace(active_tool="", transform_space=1, multi_transform_mode=0, pivot_mode=0, mirror_calls=[])

    transform_submodes = (
        SimpleNamespace(id="local", label="Local", icon="local", shortcut=""),
        SimpleNamespace(id="world", label="World", icon="world", shortcut=""),
    )
    transform_pivots = (
        SimpleNamespace(id="origin", label="Origin", icon="circle-dot"),
        SimpleNamespace(id="bounds", label="Bounds", icon="box"),
    )
    mirror_submodes = (
        SimpleNamespace(id="x", label="X Axis", icon="mirror-x", shortcut=""),
        SimpleNamespace(id="y", label="Y Axis", icon="mirror-y", shortcut=""),
        SimpleNamespace(id="z", label="Z Axis", icon="mirror-z", shortcut=""),
    )

    def _tool(tool_id, label, icon, shortcut, submodes=(), pivot_modes=()):
        return SimpleNamespace(
            id=tool_id,
            icon=icon,
            label=label,
            shortcut=shortcut,
            group="transform",
            submodes=submodes,
            pivot_modes=pivot_modes,
            selected=None,
            can_activate=lambda _context: True,
        )

    translate_tool = _tool(
        "builtin.translate",
        "Move",
        "translation",
        "2",
        submodes=transform_submodes,
        pivot_modes=transform_pivots,
    )
    rotate_tool = _tool("builtin.rotate", "Rotate", "rotation", "3")
    scale_tool = _tool("builtin.scale", "Scale", "scaling", "4")
    mirror_tool = _tool("builtin.mirror", "Mirror", "mirror", "5", submodes=mirror_submodes)
    align_tool = SimpleNamespace(
        id="builtin.align",
        icon="align",
        label="Align",
        shortcut="6",
        group="utility",
        submodes=(),
        pivot_modes=(),
        selected=None,
        can_activate=lambda _context: True,
    )
    tools = [translate_tool, rotate_tool, scale_tool, mirror_tool, align_tool]
    by_id = {tool.id: tool for tool in tools}

    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: state.active_tool, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_submode", lambda: "", raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_transform_space", lambda: state.transform_space, raising=False)
    monkeypatch.setattr(lf_stub.ui, "set_transform_space", lambda value: setattr(state, "transform_space", value), raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_multi_transform_mode", lambda: state.multi_transform_mode, raising=False)
    monkeypatch.setattr(lf_stub.ui, "set_multi_transform_mode", lambda value: setattr(state, "multi_transform_mode", value), raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_pivot_mode", lambda: state.pivot_mode, raising=False)
    monkeypatch.setattr(lf_stub.ui, "set_pivot_mode", lambda value: setattr(state, "pivot_mode", value), raising=False)
    monkeypatch.setattr(lf_stub.ui, "execute_mirror", lambda axis: state.mirror_calls.append(axis), raising=False)
    monkeypatch.setattr(module.ToolRegistry, "get_all", staticmethod(lambda: tools), raising=False)
    monkeypatch.setattr(module.ToolRegistry, "get", staticmethod(lambda tool_id: by_id.get(tool_id)), raising=False)
    monkeypatch.setattr(
        module.ToolRegistry,
        "set_active",
        staticmethod(lambda tool_id: setattr(state, "active_tool", tool_id)),
        raising=False,
    )
    monkeypatch.setattr(
        module.ToolRegistry,
        "clear_active",
        staticmethod(lambda: setattr(state, "active_tool", "")),
        raising=False,
    )

    controller = module._GizmoToolbarController()
    snapshot = controller.snapshot()

    assert snapshot["show_transform_toolbar"] is False
    assert snapshot["show_mirror_toolbar"] is False
    assert snapshot["show_transform_space_controls"] is False
    assert snapshot["show_transform_pivot_controls"] is False
    assert snapshot["transform_group_buttons"][0]["button_id"] == "group-transform"
    assert snapshot["transform_group_buttons"][0]["action"] == "tool"
    assert snapshot["transform_group_buttons"][0]["value"] == "builtin.translate"
    assert snapshot["transform_group_buttons"][0]["icon_src"] == "../icon/translation.png"
    assert [button["value"] for button in snapshot["transform_tool_buttons"]] == [
        "builtin.translate",
        "builtin.rotate",
        "builtin.scale",
    ]
    assert snapshot["mirror_group_buttons"][0]["value"] == "builtin.mirror"
    assert [button["value"] for button in snapshot["gizmo_buttons"]] == ["builtin.align"]

    controller.dispatch("tool", "builtin.translate")
    snapshot = controller.snapshot()

    assert state.active_tool == "builtin.translate"
    assert snapshot["transform_group_buttons"][0]["selected"] is True
    assert snapshot["transform_group_buttons"][0]["icon_src"] == "../icon/translation.png"
    assert next(button for button in snapshot["transform_tool_buttons"] if button["value"] == "builtin.translate")["selected"] is True
    assert snapshot["show_transform_toolbar"] is True
    assert snapshot["show_transform_space_controls"] is True
    assert snapshot["show_transform_pivot_controls"] is True
    assert next(button for button in snapshot["submode_buttons"] if button["value"] == "world")["selected"] is True
    assert next(button for button in snapshot["pivot_buttons"] if button["value"] == "origin")["selected"] is True

    monkeypatch.setattr(lf_stub, "get_selected_node_names", lambda: ["target"], raising=False)
    snapshot = controller.snapshot()
    assert snapshot["show_transform_toolbar"] is False
    assert next(button for button in snapshot["transform_tool_buttons"] if button["value"] == "builtin.translate")["selected"] is True
    assert [button["value"] for button in snapshot["submode_buttons"]] == ["local", "world"]

    controller.dispatch("submode", "local")
    controller.dispatch("pivot", "bounds")
    snapshot = controller.snapshot()

    assert state.transform_space == 0
    assert state.pivot_mode == 1
    assert next(button for button in snapshot["submode_buttons"] if button["value"] == "local")["selected"] is True
    assert next(button for button in snapshot["pivot_buttons"] if button["value"] == "bounds")["selected"] is True

    monkeypatch.setattr(lf_stub, "get_selected_node_names", lambda: ["left", "right"], raising=False)
    snapshot = controller.snapshot()

    assert snapshot["show_transform_space_controls"] is True
    assert [button["value"] for button in snapshot["submode_buttons"]] == ["selection", "individual"]
    assert next(button for button in snapshot["submode_buttons"] if button["value"] == "selection")["selected"] is True
    assert next(button for button in snapshot["submode_buttons"] if button["value"] == "selection")["tooltip_key"] == "toolbar.selection_transform"
    assert next(button for button in snapshot["submode_buttons"] if button["value"] == "individual")["tooltip_key"] == "toolbar.individual_transform"

    controller.dispatch("submode", "individual")
    snapshot = controller.snapshot()

    assert state.multi_transform_mode == 1
    assert next(button for button in snapshot["submode_buttons"] if button["value"] == "individual")["selected"] is True

    monkeypatch.setattr(lf_stub, "get_selected_node_names", lambda: ["target"], raising=False)
    snapshot = controller.snapshot()
    assert [button["value"] for button in snapshot["submode_buttons"]] == ["local", "world"]

    controller.dispatch("tool", "builtin.translate")
    snapshot = controller.snapshot()

    assert state.active_tool == ""
    assert snapshot["transform_group_buttons"][0]["selected"] is False

    controller.dispatch("tool", "builtin.mirror")
    snapshot = controller.snapshot()

    assert state.active_tool == "builtin.mirror"
    assert snapshot["transform_group_buttons"][0]["selected"] is False
    assert snapshot["mirror_group_buttons"][0]["selected"] is True
    assert snapshot["show_mirror_toolbar"] is True
    assert snapshot["show_transform_space_controls"] is False
    assert snapshot["show_transform_pivot_controls"] is False
    assert [button["value"] for button in snapshot["submode_buttons"]] == ["x", "y", "z"]

    controller.dispatch("submode", "y")

    assert state.mirror_calls == ["y"]

    controller.dispatch("tool", "builtin.translate")
    controller.dispatch("tool", "builtin.translate")
    snapshot = controller.snapshot()

    assert state.active_tool == ""
    assert snapshot["transform_group_buttons"][0]["selected"] is False


def test_crop_tool_uses_centered_object_and_transform_rows(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    state = SimpleNamespace(
        active_tool="builtin.cropbox",
        gizmo_type="rotate",
        calls=[],
        crop_shape="box",
    )
    crop_tool = SimpleNamespace(
        id="builtin.cropbox",
        icon="cropbox",
        label="Crop",
        shortcut="",
        group="utility",
        submodes=(),
        pivot_modes=(),
        selected=None,
        can_activate=lambda _context: True,
    )

    def set_active_operator(tool_id, gizmo_type=""):
        state.calls.append(("set_active_operator", tool_id, gizmo_type))
        state.active_tool = tool_id
        state.gizmo_type = gizmo_type

    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: state.active_tool, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_gizmo_type", lambda: state.gizmo_type, raising=False)
    monkeypatch.setattr(lf_stub.ui, "set_active_operator", set_active_operator, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_crop_tool_shape", lambda: state.crop_shape, raising=False)
    monkeypatch.setattr(
        lf_stub.ui,
        "set_crop_tool_shape",
        lambda shape: (state.calls.append(("set_crop_tool_shape", shape)), setattr(state, "crop_shape", shape)),
        raising=False,
    )
    monkeypatch.setattr(
        lf_stub.ui,
        "fit_crop_tool",
        lambda use_percentile=False: state.calls.append(("fit_crop_tool", use_percentile)),
        raising=False,
    )
    monkeypatch.setattr(lf_stub.ui, "apply_crop_tool", lambda: state.calls.append(("apply_crop_tool",)), raising=False)
    monkeypatch.setattr(lf_stub.ui, "reset_crop_tool", lambda: state.calls.append(("reset_crop_tool",)), raising=False)
    monkeypatch.setattr(lf_stub.ui, "delete_crop_tool_volume", lambda: state.calls.append(("delete_crop_tool_volume",)), raising=False)
    state.crop_inverse = False

    def toggle_crop_tool_inverse():
        state.calls.append(("toggle_crop_tool_inverse",))
        state.crop_inverse = not state.crop_inverse

    monkeypatch.setattr(lf_stub.ui, "get_crop_tool_inverse", lambda: state.crop_inverse, raising=False)
    monkeypatch.setattr(lf_stub.ui, "toggle_crop_tool_inverse", toggle_crop_tool_inverse, raising=False)
    monkeypatch.setattr(module.ToolRegistry, "get_all", staticmethod(lambda: [crop_tool]), raising=False)
    monkeypatch.setattr(
        module.ToolRegistry,
        "get",
        staticmethod(lambda tool_id: crop_tool if tool_id == "builtin.cropbox" else None),
        raising=False,
    )

    controller = module._GizmoToolbarController()
    snapshot = controller.snapshot()

    assert snapshot["show_crop_toolbar"] is True
    assert snapshot["crop_group_buttons"][0]["selected"] is True
    assert [button["value"] for button in snapshot["crop_object_buttons"]] == ["box", "ellipsoid", "polygon"]
    assert [button["value"] for button in snapshot["crop_transform_buttons"]] == ["translate", "rotate", "scale"]
    assert [button["action"] for button in snapshot["crop_action_buttons"]] == [
        "crop_fit",
        "crop_trim",
        "crop_reset",
        "crop_toggle_inverse",
        "crop_apply",
        "crop_delete",
    ]
    assert next(button for button in snapshot["crop_object_buttons"] if button["value"] == "ellipsoid")["icon_src"] == "../icon/sphere.png"
    assert [button["icon_src"] for button in snapshot["crop_action_buttons"]] == [
        "../icon/arrows-maximize.png",
        "../icon/arrows-minimize.png",
        "../icon/reset.png",
        "../icon/select-invert.png",
        "../icon/check.png",
        "../icon/scene/trash.png",
    ]
    assert [button["tooltip_key"] for button in snapshot["crop_action_buttons"]] == [
        "scene.fit_to_scene",
        "scene.fit_to_scene_trimmed",
        "scene.reset_crop",
        "toolbar.invert_crop",
        "common.apply",
        "scene.delete",
    ]
    assert snapshot["crop_action_buttons"][-1]["separator_before"] is True
    assert next(button for button in snapshot["crop_object_buttons"] if button["value"] == "box")["selected"] is True
    assert next(button for button in snapshot["crop_transform_buttons"] if button["value"] == "rotate")["selected"] is True

    controller.dispatch("crop_object", "ellipsoid")

    assert ("set_crop_tool_shape", "ellipsoid") in state.calls
    assert ("set_active_operator", "builtin.cropbox", "rotate") in state.calls
    snapshot = controller.snapshot()
    assert next(button for button in snapshot["crop_object_buttons"] if button["value"] == "ellipsoid")["selected"] is True

    controller.dispatch("crop_transform", "scale")

    assert state.gizmo_type == "scale"
    assert state.calls[-1] == ("set_active_operator", "builtin.cropbox", "scale")

    controller.dispatch("crop_fit", "")

    assert state.calls[-1] == ("fit_crop_tool", False)

    controller.dispatch("crop_trim", "")

    assert state.calls[-1] == ("fit_crop_tool", True)

    controller.dispatch("crop_reset", "")

    assert state.calls[-1] == ("reset_crop_tool",)

    controller.dispatch("crop_apply", "")

    assert state.calls[-1] == ("apply_crop_tool",)

    controller.dispatch("crop_delete", "")

    assert state.calls[-1] == ("delete_crop_tool_volume",)

    # Invert shows the crop volume's state and toggles it like the pie menu's Invert.
    invert = next(button for button in controller.snapshot()["crop_action_buttons"] if button["action"] == "crop_toggle_inverse")
    assert invert["enabled"] is True
    assert invert["selected"] is False
    controller.dispatch("crop_toggle_inverse", "")
    assert state.calls[-1] == ("toggle_crop_tool_inverse",)
    invert = next(button for button in controller.snapshot()["crop_action_buttons"] if button["action"] == "crop_toggle_inverse")
    assert invert["selected"] is True
    # Without a crop volume to invert, the button is disabled.
    state.crop_inverse = None
    invert = next(button for button in controller.snapshot()["crop_action_buttons"] if button["action"] == "crop_toggle_inverse")
    assert invert["enabled"] is False


def test_crop_polygon_button_starts_drawing_and_enables_fit_and_reset(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    state = SimpleNamespace(active_tool="builtin.cropbox", gizmo_type="translate", calls=[], crop_shape="box")
    crop_tool = SimpleNamespace(
        id="builtin.cropbox",
        icon="cropbox",
        label="Crop",
        shortcut="",
        group="utility",
        submodes=(),
        pivot_modes=(),
        selected=None,
        can_activate=lambda _context: True,
    )
    splat = SimpleNamespace(id=1, name="Model", type=SimpleNamespace(name="SPLAT"), children=())
    scene = SimpleNamespace(
        get_node=lambda name: splat if name == splat.name else None,
        get_node_by_id=lambda node_id: splat if node_id == splat.id else None,
    )

    def set_active_operator(tool_id, gizmo_type=""):
        state.calls.append(("set_active_operator", tool_id, gizmo_type))
        state.active_tool = tool_id
        state.gizmo_type = gizmo_type

    monkeypatch.setattr(lf_stub, "get_scene", lambda: scene, raising=False)
    monkeypatch.setattr(lf_stub, "get_selected_node_names", lambda: [splat.name], raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: state.active_tool, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_gizmo_type", lambda: state.gizmo_type, raising=False)
    monkeypatch.setattr(lf_stub.ui, "set_active_operator", set_active_operator, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_crop_tool_shape", lambda: state.crop_shape, raising=False)
    monkeypatch.setattr(
        lf_stub.ui,
        "set_crop_tool_shape",
        lambda shape: (state.calls.append(("set_crop_tool_shape", shape)), setattr(state, "crop_shape", shape)),
        raising=False,
    )
    monkeypatch.setattr(lf_stub.ui, "start_crop_polygon", lambda: state.calls.append(("start_crop_polygon",)), raising=False)
    monkeypatch.setattr(lf_stub.ui, "add_cropbox", lambda name: state.calls.append(("add_cropbox", name)), raising=False)
    monkeypatch.setattr(lf_stub.ui, "apply_crop_tool", lambda: state.calls.append(("apply_crop_tool",)), raising=False)
    monkeypatch.setattr(
        lf_stub.ui, "fit_crop_tool", lambda trimmed: state.calls.append(("fit_crop_tool", trimmed)), raising=False
    )
    monkeypatch.setattr(lf_stub.ui, "get_crop_tool_inverse", lambda: False, raising=False)
    monkeypatch.setattr(lf_stub.ui, "reset_crop_tool", lambda: state.calls.append(("reset_crop_tool",)), raising=False)
    monkeypatch.setattr(lf_stub.ui, "delete_crop_tool_volume", lambda: state.calls.append(("delete_crop_tool_volume",)), raising=False)
    monkeypatch.setattr(module.ToolRegistry, "get_all", staticmethod(lambda: [crop_tool]), raising=False)
    monkeypatch.setattr(
        module.ToolRegistry,
        "get",
        staticmethod(lambda tool_id: crop_tool if tool_id == "builtin.cropbox" else None),
        raising=False,
    )

    controller = module._GizmoToolbarController()
    polygon_button = next(button for button in controller.snapshot()["crop_object_buttons"] if button["value"] == "polygon")
    # The selection tool's polygon icon is reused; the label is localized.
    assert polygon_button["icon_src"] == "../icon/polygon.png"
    assert polygon_button["tooltip_key"] == "toolbar.crop_polygon"
    assert polygon_button["enabled"] is True
    assert polygon_button["selected"] is False

    controller.dispatch("crop_object", "polygon")

    assert state.calls == [
        ("set_crop_tool_shape", "polygon"),
        ("start_crop_polygon",),
        ("set_active_operator", "builtin.cropbox", "translate"),
    ]
    snapshot = controller.snapshot()
    assert next(button for button in snapshot["crop_object_buttons"] if button["value"] == "polygon")["selected"] is True
    actions = {button["action"]: button["enabled"] for button in snapshot["crop_action_buttons"]}
    assert actions == {
        "crop_fit": True,
        "crop_trim": True,
        "crop_reset": True,
        "crop_toggle_inverse": True,
        "crop_apply": True,
        "crop_delete": True,
    }

    controller.dispatch("crop_fit", "")
    controller.dispatch("crop_trim", "")
    controller.dispatch("crop_reset", "")
    controller.dispatch("crop_apply", "")
    controller.dispatch("crop_delete", "")
    assert state.calls[-5:] == [
        ("fit_crop_tool", False),
        ("fit_crop_tool", True),
        ("reset_crop_tool",),
        ("apply_crop_tool",),
        ("delete_crop_tool_volume",),
    ]

    # A selected polygon node reopens the tool on the polygon shape.
    polygon_node = SimpleNamespace(id=2, name="Model_crop_polygon", type=SimpleNamespace(name="CROP_POLYGON"), children=())
    splat.children = (polygon_node.id,)
    scene.get_node_by_id = lambda node_id: {1: splat, 2: polygon_node}.get(node_id)
    state.crop_shape = "box"
    state.calls.clear()
    state.active_tool = ""
    controller.dispatch("tool", "builtin.cropbox")
    assert ("set_crop_tool_shape", "polygon") in state.calls
    assert ("start_crop_polygon",) in state.calls
    assert ("add_cropbox", "Model") not in state.calls


def test_crop_enable_toggle_tracks_dataset_stages_and_uses_cropbox_operator(
    toolbar_module, monkeypatch
):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    state = SimpleNamespace(
        active_tool="builtin.cropbox",
        content_type="dataset",
        operator_calls=[],
    )
    cropbox = SimpleNamespace(enabled=True)
    crop_node = SimpleNamespace(
        id=7,
        name="bicycle_cropbox",
        type=SimpleNamespace(name="CROPBOX"),
        children=(),
        cropbox=lambda: cropbox,
    )
    scene = SimpleNamespace(
        get_node=lambda name: crop_node if name == crop_node.name else None,
        get_node_by_id=lambda node_id: crop_node if node_id == crop_node.id else None,
    )
    crop_tool = SimpleNamespace(
        id="builtin.cropbox",
        icon="cropbox",
        label="Crop",
        shortcut="",
        group="utility",
        submodes=(),
        pivot_modes=(),
        selected=None,
        can_activate=lambda _context: True,
    )

    def invoke(operator_id, **kwargs):
        state.operator_calls.append((operator_id, kwargs))
        cropbox.enabled = kwargs["enabled"]

    monkeypatch.setattr(lf_stub, "get_scene", lambda: scene, raising=False)
    monkeypatch.setattr(
        lf_stub, "get_selected_node_names", lambda: [crop_node.name], raising=False
    )
    monkeypatch.setattr(
        lf_stub.ui, "get_content_type", lambda: state.content_type, raising=False
    )
    monkeypatch.setattr(
        lf_stub.ui, "get_active_tool", lambda: state.active_tool, raising=False
    )
    monkeypatch.setattr(lf_stub.ui, "get_crop_tool_shape", lambda: "box", raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_gizmo_type", lambda: "translate", raising=False)
    monkeypatch.setattr(lf_stub.ui, "ops", SimpleNamespace(invoke=invoke), raising=False)
    monkeypatch.setattr(
        module.ToolRegistry, "get_all", staticmethod(lambda: [crop_tool]), raising=False
    )
    monkeypatch.setattr(
        module.ToolRegistry,
        "get",
        staticmethod(
            lambda tool_id: crop_tool if tool_id == "builtin.cropbox" else None
        ),
        raising=False,
    )
    monkeypatch.setattr(
        module.ToolRegistry,
        "clear_active",
        staticmethod(lambda: setattr(state, "active_tool", "")),
        raising=False,
    )

    controller = module._GizmoToolbarController()
    snapshot = controller.snapshot()

    assert snapshot["show_crop_toolbar"] is False
    assert snapshot["show_crop_numeric_controls"] is True
    assert snapshot["show_crop_edit_controls"] is False
    assert snapshot["show_crop_enable_separator"] is False
    fallback = controller.snapshot(numeric_overlay_available=False)
    assert fallback["show_crop_toolbar"] is True
    assert fallback["show_crop_edit_controls"] is True
    assert fallback["show_crop_numeric_controls"] is False
    # Parent selection still needs the ordinary crop toolbar; numeric inputs
    # only take its place when a matching crop volume itself is selected.
    crop_node.type = SimpleNamespace(name="POINTCLOUD")
    parent_snapshot = controller.snapshot()
    assert parent_snapshot["show_crop_edit_controls"] is True
    crop_node.type = SimpleNamespace(name="CROPBOX")
    assert snapshot["crop_enable_buttons"] == [
        {
            "button_id": "crop-enabled",
            "action": "crop_toggle_enabled",
            "value": "",
            "icon_src": "../icon/scene/visible.png",
            "label": "",
            "tooltip_key": "toolbar.enable_crop_box",
            "tooltip_text": "Enable Crop Box",
            "action_id": "",
            "selected": True,
            "enabled": True,
            "opacity": "1",
            "separator_before": False,
        }
    ]
    assert snapshot["crop_settings_buttons"] == [
        {
            "button_id": "crop-roi-settings",
            "action": "toggle_crop_roi_settings",
            "value": "",
            "icon_src": "../icon/settings.png",
            "label": "",
            "tooltip_key": "toolbar.crop_roi_settings",
            "tooltip_text": "ROI Settings",
            "action_id": "",
            "selected": False,
            "enabled": True,
            "opacity": "1",
            "separator_before": False,
        }
    ]

    controller.dispatch("crop_toggle_enabled", "")

    assert state.operator_calls == [
        (
            "crop_box.set",
            {"node": "bicycle_cropbox", "enabled": False},
        )
    ]
    assert controller.snapshot()["crop_enable_buttons"][0]["selected"] is False

    assert "preparing" in module._TOOLBAR_HIDDEN_STATES
    for trainer_state in module._TOOLBAR_HIDDEN_STATES:
        module.RuntimeState.trainer_state.value = trainer_state
        snapshot = controller.snapshot()

        assert snapshot["show_crop_toolbar"] is True
        assert snapshot["show_crop_edit_controls"] is False
        assert snapshot["show_crop_enable_separator"] is False
        assert snapshot["crop_enable_buttons"][0]["selected"] is False
        assert snapshot["crop_settings_buttons"][0]["selected"] is False
        assert snapshot["crop_object_buttons"] == []
        assert snapshot["crop_transform_buttons"] == []
        assert snapshot["crop_action_buttons"] == []

    module.RuntimeState.trainer_state.value = "idle"
    state.content_type = "splat_files"
    snapshot = controller.snapshot()

    assert snapshot["show_crop_toolbar"] is False
    assert snapshot["crop_enable_buttons"] == []
    assert snapshot["crop_settings_buttons"] == []


def test_crop_roi_settings_write_live_params_and_track_external_values(
    toolbar_module, monkeypatch
):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    set_calls = []

    class Params:
        cropbox_lr_scale = 0.1
        cropbox_loss_weight = 0.1
        cropbox_growth_inside = 0.8
        crop_to_cropbox = False

        @staticmethod
        def has_params():
            return True

        def get(self, name):
            return getattr(self, name)

        def set(self, name, value):
            set_calls.append((name, value))
            setattr(self, name, value)

    params = Params()
    cropbox = SimpleNamespace(enabled=True)
    crop_node = SimpleNamespace(
        id=7,
        name="bicycle_cropbox",
        type=SimpleNamespace(name="CROPBOX"),
        children=(),
        cropbox=lambda: cropbox,
    )
    scene = SimpleNamespace(
        get_node=lambda name: crop_node if name == crop_node.name else None,
        get_node_by_id=lambda node_id: crop_node if node_id == crop_node.id else None,
    )

    monkeypatch.setattr(lf_stub, "optimization_params", lambda: params, raising=False)
    monkeypatch.setattr(lf_stub, "get_scene", lambda: scene, raising=False)
    monkeypatch.setattr(
        lf_stub, "get_selected_node_names", lambda: [crop_node.name], raising=False
    )
    monkeypatch.setattr(
        lf_stub.ui, "get_content_type", lambda: "dataset", raising=False
    )

    controller = module._ViewportToolbarController()
    model = _DataModelStub()
    controller.bind_model(model)
    controller.attach_handle(model.handle)

    lr_getter, lr_setter = model.bound_binds["cropbox_lr_scale"]
    loss_getter, loss_setter = model.bound_binds["cropbox_loss_weight"]
    growth_getter, growth_setter = model.bound_binds["cropbox_growth_inside"]
    growth_percent = model.bound_funcs["cropbox_growth_inside_percent"]
    lr_percent = model.bound_funcs["cropbox_lr_scale_percent"]
    loss_percent = model.bound_funcs["cropbox_loss_weight_percent"]

    assert controller._gizmo.cropbox_toolbar_signature() == (
        "bicycle_cropbox",
        True,
        True,
        0.1,
        0.1,
        0.8,
        False,
    )
    assert controller._gizmo._build_crop_settings_records(True)[0]["selected"] is True

    model.handle.dirty_calls.clear()
    # Exact quarter values are common float32 slider stops. The percentage
    # BindFuncs must refresh immediately, even if polling sees no mismatch.
    lr_setter("0.25")
    loss_setter("0.75")
    growth_setter("0.5")

    assert set_calls == [
        ("cropbox_lr_scale", 0.25),
        ("cropbox_loss_weight", 0.75),
        ("cropbox_growth_inside", 0.5),
    ]
    assert all(name in model.handle.dirty_calls for name in (
        "cropbox_lr_scale_percent",
        "cropbox_loss_weight_percent",
        "cropbox_growth_inside_percent",
    ))
    assert lr_getter() == "0.250"
    assert loss_getter() == "0.750"
    assert growth_getter() == "0.50"
    assert lr_percent() == "25%"
    assert loss_percent() == "75%"
    assert growth_percent() == "50%"
    assert model.handle.request_update_calls == 3

    crop_getter, crop_setter = model.bound_binds["crop_to_cropbox"]
    crop_setter(True)
    assert set_calls[-1] == ("crop_to_cropbox", True)
    assert crop_getter() is True
    assert model.handle.request_update_calls == 4

    params.cropbox_lr_scale = 0.42
    params.cropbox_loss_weight = 0.73
    params.cropbox_growth_inside = 1.0
    params.crop_to_cropbox = False
    signature = controller._gizmo.cropbox_toolbar_signature()
    assert signature[3:] == (0.42, 0.73, 1.0, False)

    controller._sync_crop_roi_params(signature)

    assert lr_getter() == "0.420"
    assert loss_getter() == "0.730"
    assert growth_percent() == "100%"
    assert lr_percent() == "42%"
    assert loss_percent() == "73%"
    assert "cropbox_lr_scale" in model.handle.dirty_calls
    assert "cropbox_loss_weight" in model.handle.dirty_calls
    assert "cropbox_lr_scale_percent" in model.handle.dirty_calls
    assert "cropbox_loss_weight_percent" in model.handle.dirty_calls
    assert "cropbox_growth_inside_percent" in model.handle.dirty_calls
    assert crop_getter() is False
    assert "crop_to_cropbox" in model.handle.dirty_calls

    # 0 is Auto: growth follows the error, no fixed share.
    params.cropbox_growth_inside = 0.0
    controller._sync_crop_roi_params(controller._gizmo.cropbox_toolbar_signature())
    assert growth_percent() == "Auto"


def test_crop_roi_controls_and_enable_toggle_serve_a_crop_polygon(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    operator_calls = []
    polygon = SimpleNamespace(enabled=True)
    polygon_node = SimpleNamespace(
        id=8,
        name="Model_crop_polygon",
        type=SimpleNamespace(name="CROP_POLYGON"),
        children=(),
        crop_polygon=lambda: polygon,
    )
    model_node = SimpleNamespace(id=7, name="Model", type=SimpleNamespace(name="SPLAT"), children=(8,))
    nodes = {7: model_node, 8: polygon_node}
    scene = SimpleNamespace(
        get_node=lambda name: next((node for node in nodes.values() if node.name == name), None),
        get_node_by_id=nodes.get,
    )
    params = SimpleNamespace(
        cropbox_lr_scale=0.2,
        cropbox_loss_weight=0.3,
        cropbox_growth_inside=0.5,
        has_params=lambda: True,
        get=lambda name: False,
    )

    def invoke(operator_id, **kwargs):
        operator_calls.append((operator_id, kwargs))
        polygon.enabled = kwargs["enabled"]

    monkeypatch.setattr(lf_stub, "optimization_params", lambda: params, raising=False)
    monkeypatch.setattr(lf_stub, "get_scene", lambda: scene, raising=False)
    monkeypatch.setattr(lf_stub, "get_selected_node_names", lambda: ["Model"], raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_content_type", lambda: "dataset", raising=False)
    monkeypatch.setattr(lf_stub.ui, "ops", SimpleNamespace(invoke=invoke), raising=False)

    controller = module._GizmoToolbarController()
    # The selected training model's polygon is its region of interest, like a crop box.
    assert controller.cropbox_toolbar_signature() == ("Model_crop_polygon", True, True, 0.2, 0.3, 0.5, False)
    assert controller._build_crop_settings_records(False)[0]["button_id"] == "crop-roi-settings"
    enable = controller._build_crop_enable_records()[0]
    assert (enable["tooltip_key"], enable["tooltip_text"], enable["selected"]) == (
        "toolbar.enable_crop_polygon",
        "Enable Crop Polygon",
        True,
    )

    controller.dispatch("crop_toggle_enabled", "")

    assert operator_calls == [("crop_polygon.set", {"node": "Model_crop_polygon", "enabled": False})]
    assert controller._build_crop_enable_records()[0]["selected"] is False


@pytest.mark.parametrize("signature", [None, ("crop", True, False, 0.1, 0.1, 0.8, False)])
def test_crop_roi_unavailable_state_preserves_last_display_values(toolbar_module, signature):
    module, *_ = toolbar_module
    controller = module._ViewportToolbarController()
    controller._sync_crop_roi_params(("crop", True, True, 0.0, 0.37, 0.6, True))

    controller._sync_crop_roi_params(signature)

    assert not controller._crop_roi_params_available
    assert controller._cropbox_lr_scale == 0.0
    assert controller._cropbox_loss_weight == 0.37
    assert controller._cropbox_growth_inside == 0.6
    assert controller._crop_to_cropbox is True


@pytest.mark.parametrize("signature", [None, ("crop", True, False, 0.1, 0.1, 0.8, False)])
def test_crop_roi_stale_slider_events_do_not_write_live_params(
    toolbar_module, monkeypatch, signature
):
    module, *_ = toolbar_module
    writes = []
    params = SimpleNamespace(has_params=lambda: True, set=lambda *args: writes.append(args))
    monkeypatch.setattr(sys.modules["lichtfeld"], "optimization_params", lambda: params, raising=False)
    controller = module._ViewportToolbarController()
    # Selection can disappear before the next toolbar poll updates its cached flag.
    controller._crop_roi_params_available = True
    monkeypatch.setattr(controller._gizmo, "cropbox_toolbar_signature", lambda roi_only=False: signature)

    controller._set_crop_roi_param("cropbox_lr_scale", "0.1")
    controller._set_crop_roi_param("cropbox_loss_weight", "0.1")
    controller._set_crop_to_cropbox(True)

    assert writes == []


def test_crop_tool_activation_creates_explicitly_but_snapshot_is_passive(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    state = SimpleNamespace(
        active_tool="",
        gizmo_type="",
        crop_shape="box",
        calls=[],
    )
    crop_tool = SimpleNamespace(
        id="builtin.cropbox",
        icon="cropbox",
        label="Crop",
        shortcut="",
        group="utility",
        submodes=(),
        pivot_modes=(),
        selected=None,
        can_activate=lambda _context: True,
    )

    def set_active_operator(tool_id, gizmo_type=""):
        state.calls.append(("set_active_operator", tool_id, gizmo_type))
        state.active_tool = tool_id
        state.gizmo_type = gizmo_type

    monkeypatch.setattr(lf_stub, "get_selected_node_names", lambda: ["target"], raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: state.active_tool, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_gizmo_type", lambda: state.gizmo_type, raising=False)
    monkeypatch.setattr(lf_stub.ui, "set_active_operator", set_active_operator, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_crop_tool_shape", lambda: state.crop_shape, raising=False)
    monkeypatch.setattr(
        lf_stub.ui,
        "set_crop_tool_shape",
        lambda shape: (state.calls.append(("set_crop_tool_shape", shape)), setattr(state, "crop_shape", shape)),
        raising=False,
    )
    monkeypatch.setattr(lf_stub.ui, "add_cropbox", lambda name: state.calls.append(("add_cropbox", name)), raising=False)
    monkeypatch.setattr(lf_stub.ui, "add_ellipsoid", lambda name: state.calls.append(("add_ellipsoid", name)), raising=False)
    monkeypatch.setattr(module.ToolRegistry, "get_all", staticmethod(lambda: [crop_tool]), raising=False)
    monkeypatch.setattr(
        module.ToolRegistry,
        "get",
        staticmethod(lambda tool_id: crop_tool if tool_id == "builtin.cropbox" else None),
        raising=False,
    )

    controller = module._GizmoToolbarController()

    controller.snapshot()
    assert state.calls == []

    controller.dispatch("tool", "builtin.cropbox")
    assert ("add_cropbox", "target") in state.calls
    assert ("set_active_operator", "builtin.cropbox", "translate") in state.calls
    add_call_count = len([call for call in state.calls if call[0].startswith("add_")])

    controller.snapshot()
    assert len([call for call in state.calls if call[0].startswith("add_")]) == add_call_count

    controller.dispatch("crop_object", "ellipsoid")
    assert ("set_crop_tool_shape", "ellipsoid") in state.calls
    assert ("add_ellipsoid", "target") in state.calls


def test_crop_tool_activation_infers_selected_ellipsoid(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    state = SimpleNamespace(
        active_tool="",
        gizmo_type="",
        crop_shape="box",
        calls=[],
    )
    crop_tool = SimpleNamespace(
        id="builtin.cropbox",
        icon="cropbox",
        label="Crop",
        shortcut="",
        group="utility",
        submodes=(),
        pivot_modes=(),
        selected=None,
        can_activate=lambda _context: True,
    )
    ellipsoid_node = SimpleNamespace(type=SimpleNamespace(name="ELLIPSOID"), children=[])
    scene = SimpleNamespace(
        get_node=lambda name: ellipsoid_node if name == "Model_ellipsoid" else None,
        get_node_by_id=lambda _node_id: None,
    )

    def set_active_operator(tool_id, gizmo_type=""):
        state.calls.append(("set_active_operator", tool_id, gizmo_type))
        state.active_tool = tool_id
        state.gizmo_type = gizmo_type

    monkeypatch.setattr(lf_stub, "get_scene", lambda: scene, raising=False)
    monkeypatch.setattr(lf_stub, "get_selected_node_names", lambda: ["Model_ellipsoid"], raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: state.active_tool, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_gizmo_type", lambda: state.gizmo_type, raising=False)
    monkeypatch.setattr(lf_stub.ui, "set_active_operator", set_active_operator, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_crop_tool_shape", lambda: state.crop_shape, raising=False)
    monkeypatch.setattr(
        lf_stub.ui,
        "set_crop_tool_shape",
        lambda shape: (state.calls.append(("set_crop_tool_shape", shape)), setattr(state, "crop_shape", shape)),
        raising=False,
    )
    monkeypatch.setattr(lf_stub.ui, "add_cropbox", lambda name: state.calls.append(("add_cropbox", name)), raising=False)
    monkeypatch.setattr(lf_stub.ui, "add_ellipsoid", lambda name: state.calls.append(("add_ellipsoid", name)), raising=False)
    monkeypatch.setattr(module.ToolRegistry, "get_all", staticmethod(lambda: [crop_tool]), raising=False)
    monkeypatch.setattr(
        module.ToolRegistry,
        "get",
        staticmethod(lambda tool_id: crop_tool if tool_id == "builtin.cropbox" else None),
        raising=False,
    )

    controller = module._GizmoToolbarController()
    controller.dispatch("tool", "builtin.cropbox")

    assert ("set_crop_tool_shape", "ellipsoid") in state.calls
    assert ("add_ellipsoid", "Model_ellipsoid") in state.calls
    assert ("add_cropbox", "Model_ellipsoid") not in state.calls
    assert state.crop_shape == "ellipsoid"


def test_crop_tool_activation_infers_existing_target_ellipsoid(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    state = SimpleNamespace(
        active_tool="",
        gizmo_type="",
        crop_shape="box",
        calls=[],
    )
    crop_tool = SimpleNamespace(
        id="builtin.cropbox",
        icon="cropbox",
        label="Crop",
        shortcut="",
        group="utility",
        submodes=(),
        pivot_modes=(),
        selected=None,
        can_activate=lambda _context: True,
    )
    model_node = SimpleNamespace(type=SimpleNamespace(name="SPLAT"), children=[7])
    ellipsoid_node = SimpleNamespace(type=SimpleNamespace(name="ELLIPSOID"), children=[])
    scene = SimpleNamespace(
        get_node=lambda name: model_node if name == "Model" else None,
        get_node_by_id=lambda node_id: ellipsoid_node if node_id == 7 else None,
    )

    def set_active_operator(tool_id, gizmo_type=""):
        state.calls.append(("set_active_operator", tool_id, gizmo_type))
        state.active_tool = tool_id
        state.gizmo_type = gizmo_type

    monkeypatch.setattr(lf_stub, "get_scene", lambda: scene, raising=False)
    monkeypatch.setattr(lf_stub, "get_selected_node_names", lambda: ["Model"], raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: state.active_tool, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_gizmo_type", lambda: state.gizmo_type, raising=False)
    monkeypatch.setattr(lf_stub.ui, "set_active_operator", set_active_operator, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_crop_tool_shape", lambda: state.crop_shape, raising=False)
    monkeypatch.setattr(
        lf_stub.ui,
        "set_crop_tool_shape",
        lambda shape: (state.calls.append(("set_crop_tool_shape", shape)), setattr(state, "crop_shape", shape)),
        raising=False,
    )
    monkeypatch.setattr(lf_stub.ui, "add_cropbox", lambda name: state.calls.append(("add_cropbox", name)), raising=False)
    monkeypatch.setattr(lf_stub.ui, "add_ellipsoid", lambda name: state.calls.append(("add_ellipsoid", name)), raising=False)
    monkeypatch.setattr(module.ToolRegistry, "get_all", staticmethod(lambda: [crop_tool]), raising=False)
    monkeypatch.setattr(
        module.ToolRegistry,
        "get",
        staticmethod(lambda tool_id: crop_tool if tool_id == "builtin.cropbox" else None),
        raising=False,
    )

    controller = module._GizmoToolbarController()
    controller.dispatch("tool", "builtin.cropbox")

    assert ("set_crop_tool_shape", "ellipsoid") in state.calls
    assert ("add_ellipsoid", "Model") in state.calls
    assert ("add_cropbox", "Model") not in state.calls
    assert state.crop_shape == "ellipsoid"
def test_selection_volume_modes_show_inline_gizmo_controls(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    state = SimpleNamespace(
        active_tool="builtin.select",
        active_submode="box",
        crop_operation="rotate",
        calls=[],
    )
    select_tool = SimpleNamespace(
        id="builtin.select",
        icon="selection",
        label="Select",
        shortcut="1",
        submodes=(
            SimpleNamespace(id="centers", label="Centers", icon="circle-dot", shortcut=""),
            SimpleNamespace(id="color", label="Color", icon="color-picker", shortcut=""),
            SimpleNamespace(id="box", label="Box", icon="box", shortcut=""),
            SimpleNamespace(id="sphere", label="Sphere", icon="sphere", shortcut=""),
        ),
        pivot_modes=(),
        selected=None,
        can_activate=lambda _context: True,
    )

    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: state.active_tool, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_submode", lambda: state.active_submode, raising=False)
    monkeypatch.setattr(lf_stub.ui, "set_selection_mode", lambda mode, mark_session_dirty=True: setattr(state, "active_submode", mode), raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_crop_tool_operation", lambda: state.crop_operation, raising=False)
    monkeypatch.setattr(
        lf_stub.ui,
        "set_crop_tool_operation",
        lambda operation: (
            state.calls.append(("set_crop_tool_operation", operation)),
            setattr(state, "crop_operation", operation),
        ),
        raising=False,
    )
    monkeypatch.setattr(module.ToolRegistry, "get_all", staticmethod(lambda: [select_tool]), raising=False)
    monkeypatch.setattr(
        module.ToolRegistry,
        "get",
        staticmethod(lambda tool_id: select_tool if tool_id == "builtin.select" else None),
        raising=False,
    )

    controller = module._GizmoToolbarController()
    snapshot = controller.snapshot()

    assert snapshot["show_crop_toolbar"] is False
    assert snapshot["show_selection_volume_gizmos"] is True
    assert snapshot["crop_object_buttons"] == []
    assert snapshot["crop_transform_buttons"] == []
    assert snapshot["crop_action_buttons"] == []
    assert [button["value"] for button in snapshot["selection_volume_gizmo_buttons"]] == [
        "translate",
        "rotate",
        "scale",
    ]
    assert next(button for button in snapshot["selection_volume_gizmo_buttons"] if button["value"] == "rotate")["selected"] is True

    controller.dispatch("crop_transform", "translate")

    assert state.calls[-1] == ("set_crop_tool_operation", "translate")
    snapshot = controller.snapshot()
    assert next(button for button in snapshot["selection_volume_gizmo_buttons"] if button["value"] == "translate")["selected"] is True

    state.active_submode = "color"
    snapshot = controller.snapshot()
    assert snapshot["show_selection_volume_gizmos"] is False
    assert snapshot["selection_volume_gizmo_buttons"] == []


def test_viewport_overlay_template_moves_tools_left_and_transform_numbers_centered():
    project_root = Path(__file__).parent.parent.parent
    rml_path = (
        project_root
        / "src"
        / "visualizer"
        / "gui"
        / "rmlui"
        / "resources"
        / "viewport_overlay.rml"
    )
    rcss_path = rml_path.with_suffix(".rcss")
    rml = rml_path.read_text(encoding="utf-8")
    rcss = rcss_path.read_text(encoding="utf-8")
    rendering_rml = (
        project_root
        / "src"
        / "visualizer"
        / "gui"
        / "rmlui"
        / "resources"
        / "rendering.rml"
    ).read_text(encoding="utf-8")
    locale_dir = project_root / "src" / "visualizer" / "gui" / "resources" / "locales"
    transform_tooltip_keys = (
        "transform_panel",
        "transform_bake",
        "transform_reset",
        "transform_position",
        "transform_position_axis",
        "transform_rotation",
        "transform_rotation_axis",
        "transform_scale",
        "transform_scale_axis",
        "transform_scale_uniform",
    )
    # Product uses toolbar.local_space / toolbar.world_space; no tooltip.transform_* keys.
    transform_dynamic_tooltip_keys = ()
    transform_toolbar_tooltip_keys = (
        "local_space",
        "world_space",
        "selection_transform",
        "individual_transform",
        "origin_pivot",
        "bounds_center_pivot",
    )
    utility_toolbar_tooltip_keys = ("asset_manager",)
    selection_tooltip_keys = (
        "selection_panel",
        "selection_depth_range",
        "selection_depth_near",
        "selection_depth_far",
        "selection_depth_mode",
        "selection_delete",
        "selection_undo",
        "selection_redo",
        "selection_invert",
        "selection_select_all",
        "selection_unselect",
    )

    assert "primary-gizmo-toolbar" not in rml
    assert "secondary-gizmo-toolbar" not in rml
    assert "primary-submode-toolbar" not in rml
    assert "secondary-submode-toolbar" not in rml
    assert "primary-pivot-toolbar" not in rml
    assert "secondary-pivot-toolbar" not in rml
    assert "toolbar-context-stack" not in rml
    assert rml.count('data-for="button : gizmo_buttons"') == 2
    assert rml.count('data-for="button : camera_mode_buttons"') == 0
    assert rml.count('data-for="button : utility_primary_buttons"') == 2
    assert rml.count('data-for="button : submode_buttons"') == 3
    assert rml.count('data-for="button : pivot_buttons"') == 1
    assert rml.count('data-for="button : mirror_group_buttons"') == 2
    assert rml.count('data-for="button : crop_group_buttons"') == 2
    assert rml.count('data-for="button : crop_enable_buttons"') == 3
    assert rml.count('data-for="button : crop_settings_buttons"') == 3
    assert rml.count('data-for="button : crop_object_buttons"') == 3
    assert rml.count('data-for="button : crop_transform_buttons"') == 3
    assert rml.count('data-for="button : crop_action_buttons"') == 3
    assert rml.count('data-for="button : align_action_buttons"') == 2
    assert rml.count('data-for="button : selection_volume_gizmo_buttons"') == 1
    assert 'class="toolbar-flyout-divider hidden"' not in rml
    assert "toolbar-flyout" not in rml
    assert rml.count('data-for="button : selection_group_buttons"') == 2
    assert rml.count('data-class-hidden="!button.separator_before"') == 2
    assert 'class="toolbar-separator hidden"' in rml
    assert rml.count('class="viewport-gizmo-controls"') == 2
    assert rml.count('class="viewport-gizmo-control-row"') == 2
    assert 'id="primary-viewport-gizmo-controls" class="viewport-gizmo-controls"' in rml
    assert 'id="secondary-viewport-gizmo-controls" class="viewport-gizmo-controls"' in rml
    assert "viewport-nav-toolbar" not in rml
    assert "viewport-nav-separator" not in rml
    primary_left = rml[
        rml.index('id="primary-utility-toolbar"') : rml.index('id="primary-viewport-gizmo-controls"')
    ]
    secondary_left = rml[
        rml.index('id="secondary-utility-toolbar"') : rml.index('id="secondary-viewport-gizmo-controls"')
    ]
    for toolbar_markup in (primary_left, secondary_left):
        assert 'data-for="button : camera_mode_buttons"' not in toolbar_markup
        assert 'data-for="button : utility_primary_buttons"' not in toolbar_markup
    assert 'data-attr-data-shortcut="button.shortcut_text"' not in rml
    assert rml.count('data-attr-data-action="button.action_id"') >= 31
    assert "data-attr-data-tooltip" not in rml
    assert 'data-attr-title="button.tooltip_text"' in rml
    assert rml.count('data-for="button : selection_mode_buttons"') == 1
    assert 'data-class-hidden="!show_selection_volume_gizmos"' in rml
    assert rml.count('data-for="button : transform_group_buttons"') == 2
    assert rml.count('data-for="button : transform_tool_buttons"') == 3
    assert 'id="selection-block"' in rml
    assert 'class="viewport-selection-overlay hidden"' in rml
    assert 'class="viewport-selection-row"' in rml
    assert 'class="viewport-selection-tool-group"' in rml
    assert "{{selection_tool_label}}" not in rml
    assert "{{selection_mode_label}}" not in rml
    assert 'data-if="selection_depth_mode_active"' in rml
    assert 'data-event-click="selection_action(\'toggle_depth\')"' in rml
    assert 'data-event-click="selection_action(\'delete\')"' in rml
    assert 'data-event-click="selection_action(\'undo\')"' in rml
    assert 'data-event-click="selection_action(\'redo\')"' in rml
    assert 'data-event-click="selection_action(\'invert\')"' in rml
    assert 'data-event-click="selection_action(\'select_all\')"' in rml
    assert 'data-event-click="selection_action(\'unselect\')"' in rml
    assert 'data-value="selection_depth_near_value"' in rml
    assert 'data-value="selection_depth_far_value"' in rml
    assert 'data-attr-min="selection_depth_near_slider_min"' in rml
    assert 'data-attr-max="selection_depth_far_slider_max"' in rml
    assert "../icon/depth-map.png" in rml
    assert "../icon/select-invert.png" in rml
    assert "../icon/scene/trash.png" in rml
    assert "../icon/scene/x.png" in rml
    assert rml.count('class="crop-roi-popover hidden"') == 2
    assert rml.count('data-class-hidden="!crop_roi_settings_open"') == 2
    assert rml.count('data-value="cropbox_lr_scale"') == 2
    assert rml.count('data-value="cropbox_loss_weight"') == 2
    assert rml.count('min="0"') >= 4
    assert rml.count('max="1"') >= 4
    assert rml.count('step="0.01"') >= 4
    assert 'data-tooltip="tooltip.cropbox_lr_scale"' in rml
    assert 'data-tooltip="tooltip.cropbox_loss_weight"' in rml
    assert 'id="transform-block"' in rml
    assert 'class="viewport-transform-overlay hidden"' in rml
    assert 'class="viewport-transform-row"' in rml
    assert 'class="viewport-transform-context"' in rml
    assert 'data-class-hidden="!show_transform_space_controls"' in rml
    assert 'data-class-hidden="!show_transform_pivot_controls"' in rml
    assert 'class="viewport-transform-actions"' in rml
    assert 'data-if="transform_show_actions"' in rml
    assert 'data-event-click="transform_action(\'bake\')"' in rml
    assert 'data-event-click="transform_action(\'reset\')"' in rml
    assert "../icon/check.png" in rml
    assert "../icon/reset.png" in rml
    for key in selection_tooltip_keys:
        assert f'data-tooltip="tooltip.{key}"' in rml
    for key in transform_tooltip_keys:
        assert f'data-tooltip="tooltip.{key}"' in rml
    for locale_path in sorted(locale_dir.glob("*.json")):
        data = json.loads(locale_path.read_text(encoding="utf-8"))
        toolbar_labels_without_hardcoded_shortcuts = (
            "selection",
            "translate",
            "rotate",
            "scale",
            "mirror",
            "align_3point",
            "crop_box",
            "enable_crop_box",
            "crop_roi_settings",
            "rejected_splat_lr_scale",
            "outside_roi_loss_weight",
            "ellipsoid",
            "brush_selection",
            "rect_selection",
            "polygon_selection",
            "lasso_selection",
            "ring_selection",
            "color_selection",
            "home",
            "fullscreen",
            "toggle_ui",
            "asset_manager",
        )
        forbidden_shortcut_fragments = (
            "(1)",
            "(2)",
            "(3)",
            "(4)",
            "(5)",
            "(6)",
            "(7)",
            "(H)",
            "(F11)",
            "(F12)",
            "(Ctrl+1)",
            "(Ctrl+2)",
            "(Ctrl+3)",
            "(Ctrl+4)",
            "(Ctrl+5)",
            "(Ctrl+6)",
            "(Strg+1)",
            "(Strg+2)",
            "(Strg+3)",
            "(Strg+4)",
            "(Strg+5)",
            "(Strg+6)",
            "（H）",
            "（F11）",
            "（F12）",
            "（Ctrl+1）",
            "（Ctrl+2）",
            "（Ctrl+3）",
            "（Ctrl+4）",
            "（Ctrl+5）",
            "（Ctrl+6）",
        )
        for key in toolbar_labels_without_hardcoded_shortcuts:
            value = data.get("toolbar", {}).get(key, "")
            if value:
                assert not any(fragment in value for fragment in forbidden_shortcut_fragments), (
                    f"{locale_path.name} toolbar.{key} still contains a hardcoded shortcut: {value}"
                )
        assert data.get("toolbar", {}).get(
            "enable_crop_box"
        ), f"{locale_path.name} missing toolbar.enable_crop_box"
        for key in (
            "crop_roi_settings",
            "rejected_splat_lr_scale",
            "outside_roi_loss_weight",
        ):
            assert data.get("toolbar", {}).get(
                key
            ), f"{locale_path.name} missing toolbar.{key}"
        for key in ("cropbox_lr_scale", "cropbox_loss_weight"):
            assert data.get("tooltip", {}).get(
                key
            ), f"{locale_path.name} missing tooltip.{key}"
        for key in selection_tooltip_keys:
            assert data.get("tooltip", {}).get(key), f"{locale_path.name} missing tooltip.{key}"
        for key in (*transform_tooltip_keys, *transform_dynamic_tooltip_keys):
            assert data.get("tooltip", {}).get(key), f"{locale_path.name} missing tooltip.{key}"
        for key in transform_toolbar_tooltip_keys:
            assert data.get("toolbar", {}).get(key), f"{locale_path.name} missing toolbar.{key}"
        for key in utility_toolbar_tooltip_keys:
            assert data.get(f"toolbar.{key}"), f"{locale_path.name} missing toolbar.{key}"
    assert "Space: {{transform_space_label}}" not in rml
    assert "Pivot: {{transform_pivot_label}}" not in rml
    assert 'id="transform-block"' not in rendering_rml
    assert "toolbar-flyout-anchor" not in rml
    assert '<span class="flyout-corner-marker"></span>' not in rml
    assert "dropdown-arrow.png" not in rml
    assert "flyout_open" not in rml
    assert 'data-for="button : render_mode_buttons"' not in rml
    assert 'data-class-selected="button.selected"' in rml
    assert "toolbar-flyout" not in rcss
    assert "toolbar-group-container" not in rcss
    assert "toolbar-context-stack" not in rcss
    assert "toolbar-flyout-divider" not in rcss
    assert "viewport-transform-context" in rcss
    assert "viewport-transform-option" in rcss
    assert "viewport-transform-actions" in rcss
    assert "viewport-transform-action" in rcss
    assert "max-width: 100%;" in rcss
    assert "flex-direction: column;" in rcss
    assert "height: 22dp;" in rcss
    assert "line-height: 16dp;" in rcss
    assert "line-height: 20dp;" in rcss
    assert "width: 64dp;" in rcss
    assert "width: 24dp;" in rcss
    assert ".toolbar-vertical .icon-btn {\n    position: relative;\n    display: flex;" in rcss
    assert ".viewport-gizmo-controls {\n    position: absolute;\n    top: 117dp;\n    right: 3.5dp;" in rcss
    assert "flex-direction: column;\n    align-items: center;\n    width: 117dp;" in rcss
    assert ".viewport-gizmo-control-row {\n    display: flex;\n    flex-direction: row;" in rcss
    assert "justify-content: center;\n    width: 117dp;\n    gap: 3dp;" in rcss
    assert ".viewport-gizmo-controls .icon-btn {\n    position: relative;\n    display: flex;" in rcss
    gizmo_button_start = rcss.index(".viewport-gizmo-controls .icon-btn {")
    gizmo_button_end = rcss.index(".viewport-gizmo-controls .icon-btn:hover")
    gizmo_button_rcss = rcss[gizmo_button_start:gizmo_button_end]
    assert "width: 27dp;\n    height: 27dp;\n    min-width: 27dp;\n    min-height: 27dp;" in gizmo_button_rcss
    assert ".viewport-gizmo-controls .icon-btn img {\n    width: 18dp;\n    height: 18dp;" in rcss
    assert "viewport-nav-toolbar" not in rcss
    assert "viewport-nav-row" not in rcss
    assert "viewport-nav-separator" not in rcss
    assert "width: 30dp;\n    height: 30dp;\n    min-width: 30dp;\n    min-height: 30dp;" in rcss
    assert ".toolbar-hcenter .toolbar-container {\n    align-items: center;\n    padding: 5dp 6dp;" in rcss
    assert ".toolbar-hcenter .icon-btn {\n    display: flex;" in rcss
    assert "width: 30dp;\n    height: 30dp;\n    min-width: 30dp;\n    min-height: 30dp;" in rcss
    assert ".toolbar-hcenter .icon-btn img {\n    width: 20dp;\n    height: 20dp;" in rcss
    assert "margin: 8dp 0 7dp;" in rcss
    assert ".viewport-transform-overlay {\n    position: absolute;\n    top: 5dp;" in rcss
    assert ".viewport-selection-overlay {\n    position: absolute;\n    top: 5dp;" in rcss
    assert "#depth-view-block .viewport-depth-panel {\n    padding: 5dp 6dp;" in rcss
    assert "#depth-view-block .viewport-depth-mode-select {\n    height: 22dp;" in rcss
    assert "#depth-view-block .viewport-depth-axis {\n    height: 22dp;" in rcss
    assert "#depth-view-block .viewport-depth-axis > .scrub-field {\n    width: 112dp;\n    min-width: 112dp;\n    height: 22dp;" in rcss
    assert ".toolbar-flyout-trigger.hidden" not in rcss
    assert ".viewport-transform-overlay" in rcss
    assert ".viewport-selection-overlay" in rcss
    assert ".viewport-selection-panel" in rcss
    assert ".viewport-selection-depth-fields" in rcss
    assert ".viewport-selection-slider" in rcss
    assert ".viewport-transform-panel" in rcss
    assert 'class="viewport-depth-overlay viewport-export-overlay hidden"' in rml
    assert 'id="viewport-export-status"' in rml
    panel_start = rml.index('class="viewport-transform-panel viewport-export-panel"')
    panel_end = rml.index('<span id="viewport-export-status"')
    assert "viewport-export-status" not in rml[panel_start:panel_end]


def test_viewport_toolbar_uses_theme_glass_without_backdrop_filter():
    project_root = Path(__file__).parent.parent.parent
    resources = project_root / "src/visualizer/gui/rmlui/resources"
    rcss = (resources / "viewport_overlay.rcss").read_text(encoding="utf-8")
    theme_rcss = (resources / "viewport_overlay.theme.rcss").read_text(
        encoding="utf-8"
    )
    resolver = (
        project_root / "src/visualizer/gui/rmlui/rml_theme.cpp"
    ).read_text(encoding="utf-8")
    viewport_overlay = (
        project_root / "src/visualizer/gui/rml_viewport_overlay.cpp"
    ).read_text(encoding="utf-8")

    toolbar_start = rcss.index(".toolbar-vertical {")
    toolbar_end = rcss.index("\n}", toolbar_start)
    toolbar_rule = rcss[toolbar_start:toolbar_end]
    for declaration in (
        "position: relative;",
        "width: 38dp;",
        "height: auto;",
        "padding: 5dp 3dp;",
        "overflow: hidden;",
    ):
        assert declaration in toolbar_rule
    assert "bottom:" not in toolbar_rule
    assert "top:" not in toolbar_rule
    assert "transform:" not in toolbar_rule

    toolbar_root_start = rcss.index(".panel-toolbar-root {")
    toolbar_root_end = rcss.index("\n}", toolbar_root_start)
    toolbar_root_rule = rcss[toolbar_root_start:toolbar_root_end]
    assert "display: flex;" in toolbar_root_rule
    assert "align-items: center;" in toolbar_root_rule
    assert "#secondary-utility-toolbar" not in rcss
    assert "left: -20dp;" not in rcss

    for token in (
        "viewport.toolbar_glass_decor",
        "viewport.toolbar_shadow",
        "viewport.toolbar_text",
        "viewport.toolbar_selected_decor",
        "viewport.toolbar_selected_icon",
        "viewport.gizmo_decor",
        "viewport.gizmo_hover_decor",
        "viewport.gizmo_selected_decor",
        "viewport.gizmo_selected_hover_decor",
    ):
        assert f"@{{{token}}}" in theme_rcss
        assert f'{{"{token}"' in resolver

    centered_toolbar_rule = rule_body(theme_rcss, ".toolbar-hcenter .toolbar-container")
    assert "@{viewport.toolbar_glass_decor};" in centered_toolbar_rule
    assert "border-color: @{border};" in centered_toolbar_rule
    assert "box-shadow: @{viewport.toolbar_shadow};" in centered_toolbar_rule

    tool_panel_rule = rule_body(theme_rcss, ".viewport-transform-panel")
    assert "@{viewport.toolbar_glass_decor};" in tool_panel_rule
    assert "color: @{viewport.toolbar_text};" in tool_panel_rule
    assert "border-color: @{border};" in tool_panel_rule
    assert "box-shadow: @{viewport.toolbar_shadow};" in tool_panel_rule

    centered_selected_rule = rule_body(theme_rcss, ".toolbar-hcenter .icon-btn.selected")
    assert "@{viewport.toolbar_selected_decor};" in centered_selected_rule
    assert ".toolbar-hcenter .icon-btn.selected img" in theme_rcss
    assert ".viewport-transform-panel .icon-btn.selected img" in theme_rcss

    assert "backdrop-filter" not in theme_rcss
    assert "filter:" not in theme_rcss
    assert "effectiveViewportChromeStyle()" in resolver
    assert "setFrostedGlassAvailable(rendered)" in viewport_overlay
    assert "markRenderNeeded(RenderReason::ThemePresentation)" in viewport_overlay

    for unused_token in (
        "layered_shadow.1",
        "panel.body_bg",
        "panel.body_bg_or_transparent",
    ):
        assert f'{{"{unused_token}"' not in resolver


def test_viewport_toolbar_position_modes_keep_drag_explicit_and_persisted():
    project_root = Path(__file__).parent.parent.parent
    resources = project_root / "src/visualizer/gui/rmlui/resources"
    rml = (resources / "viewport_overlay.rml").read_text(encoding="utf-8")
    rcss = (resources / "viewport_overlay.rcss").read_text(encoding="utf-8")
    overlay = (
        project_root / "src/visualizer/gui/rml_viewport_overlay.cpp"
    ).read_text(encoding="utf-8")
    preferences = (project_root / "src/visualizer/preferences.cpp").read_text(
        encoding="utf-8"
    )

    assert rml.count('class="toolbar-drag-handle"') == 2
    assert rml.count('title="@tr:preferences.viewport_toolbar_drag"') == 2
    assert ".panel-toolbar-root.toolbar-position-top" in rcss
    assert ".panel-toolbar-root.toolbar-position-free" in rcss
    assert ".toolbar-position-free .toolbar-drag-handle" in rcss
    assert "drag: drag;" in rcss
    assert 'SetClass("toolbar-position-centered"' in overlay
    assert "toolbarFreeTravel" in overlay
    assert "saveViewportToolbarFreeYPreference(viewport_toolbar_free_y_)" in overlay
    assert 'position == "top" || position == "centered" || position == "free"' in preferences


def test_python_theme_mutations_are_marshaled_to_viewer_thread():
    project_root = Path(__file__).parent.parent.parent
    py_ui = (project_root / "src/python/lfs/py_ui.cpp").read_text(encoding="utf-8")
    py_ui_theme = (
        project_root / "src/python/lfs/py_ui_theme.cpp"
    ).read_text(encoding="utf-8")
    ui_stub = (
        project_root / "src/python/stubs/lichtfeld/ui/__init__.pyi"
    ).read_text(encoding="utf-8")

    for source in (py_ui, py_ui_theme):
        assert "viewer->isOnViewerThread()" in source
        assert "nb::gil_scoped_release release;" in source
        assert "vis::post_work_and_wait(" in source

    for source, binding, helper in (
        (py_ui, "set_theme", "invoke_on_viewer("),
        (py_ui, "set_theme_family", "invoke_on_viewer("),
        (py_ui_theme, "set_viewport_chrome_style", "invoke_on_viewer_thread("),
        (py_ui_theme, "set_viewport_toolbar_position", "invoke_on_viewer_thread("),
    ):
        start = source.index(f'"{binding}",')
        end = source.index("nb::arg", start)
        assert helper in source[start:end]

    assert "def get_viewport_chrome_style() -> str:" in ui_stub
    assert "def set_viewport_chrome_style(style: str) -> None:" in ui_stub
    assert "def get_viewport_toolbar_position() -> str:" in ui_stub
    assert "def set_viewport_toolbar_position(position: str) -> None:" in ui_stub


def test_empty_viewport_rejects_independent_split_activation_and_hides_orphan_ui():
    project_root = Path(__file__).parent.parent.parent
    input_header = (
        project_root / "src/visualizer/input/input_controller.hpp"
    ).read_text(encoding="utf-8")
    input_source = (
        project_root / "src/visualizer/input/input_controller.cpp"
    ).read_text(encoding="utf-8")
    gui_manager = (
        project_root / "src/visualizer/gui/gui_manager.cpp"
    ).read_text(encoding="utf-8")

    assert "void toggleIndependentSplitView();" in input_header

    toggle_start = input_source.index(
        "void InputController::toggleIndependentSplitView()"
    )
    toggle_end = input_source.index(
        "SplitViewPanelId InputController::splitPanelForScreenX", toggle_start
    )
    toggle_block = input_source[toggle_start:toggle_end]

    assert "if (!isIndependentSplitViewActive())" in toggle_block
    assert "services().sceneOrNull()" in toggle_block
    assert "!scene_manager || scene_manager->isEmpty()" in toggle_block
    assert "ToggleIndependentSplitView{.viewport = &viewport_}.emit();" in toggle_block

    key_action_start = input_source.index(
        "case input::Action::TOGGLE_INDEPENDENT_SPLIT_VIEW:"
    )
    key_action_end = input_source.index("return;", key_action_start)
    key_action_block = input_source[key_action_start:key_action_end]
    assert "toggleIndependentSplitView();" in key_action_block
    assert "ToggleIndependentSplitView" not in key_action_block

    toolbar_start = gui_manager.index("bool show_secondary_toolbar = false;")
    toolbar_end = gui_manager.index(
        "rml_viewport_overlay_.setToolbarPanels(", toolbar_start
    )
    toolbar_block = gui_manager[toolbar_start:toolbar_end]

    assert "rendering->isIndependentSplitViewActive() && !editor_ctx.isEmpty()" in toolbar_block
    assert "show_secondary_toolbar = secondary_panel->valid();" in toolbar_block

    divider_start = gui_manager.index(
        "RmlViewportOverlay::SplitDividerOverlayState split_divider_state;"
    )
    divider_end = gui_manager.index(
        "rml_viewport_overlay_.setSplitDividerOverlay(split_divider_state);",
        divider_start,
    )
    divider_block = gui_manager[divider_start:divider_end]
    assert "rendering && rendering->isSplitViewActive()" in divider_block
    assert "rendering->getSplitDividerScreenX" in divider_block
    assert "rendering->getContentBounds" in divider_block



def test_right_panel_tabs_keep_stable_boundaries_without_transparent_shell():
    project_root = Path(__file__).parent.parent.parent
    resources = project_root / "src/visualizer/gui/rmlui/resources"
    right_panel_rcss = (resources / "right_panel.rcss").read_text(encoding="utf-8")
    panel_tabs_theme = (resources / "panel_tabs.theme.rcss").read_text(
        encoding="utf-8"
    )
    right_panel_theme = (resources / "right_panel.theme.rcss").read_text(encoding="utf-8")
    right_panel_rml = (resources / "right_panel.rml").read_text(encoding="utf-8")
    right_panel_cpp = (
        project_root / "src/visualizer/gui/rml_right_panel.cpp"
    ).read_text(encoding="utf-8")
    shell_theme = (resources / "shell.theme.rcss").read_text(encoding="utf-8")
    panel_host_theme = (resources / "panel_host.theme.rcss").read_text(encoding="utf-8")
    scene_tree_rcss = (resources / "scene_tree.rcss").read_text(encoding="utf-8")
    scene_tree_theme = (resources / "scene_tree.theme.rcss").read_text(encoding="utf-8")
    resolver = (
        project_root / "src/visualizer/gui/rmlui/rml_theme.cpp"
    ).read_text(encoding="utf-8")

    tab_start = right_panel_rcss.index(".tab {")
    tab_end = right_panel_rcss.index("\n}", tab_start)
    tab_rule = right_panel_rcss[tab_start:tab_end]
    assert "box-sizing: border-box;" in tab_rule
    assert "border-width: 1dp;" in tab_rule
    assert "width: 25dp;" in tab_rule
    assert "margin: 0 0 0 3dp;" in tab_rule
    assert "0.15s" not in tab_rule

    assert 'href="panel_tabs.rcss"' not in right_panel_rml
    assert 'loadBaseRCSS("rmlui/panel_tabs.rcss")' not in right_panel_cpp
    active_geometry_start = right_panel_rcss.index(".tab.active {")
    active_geometry_end = right_panel_rcss.index("\n}", active_geometry_start)
    active_geometry = right_panel_rcss[active_geometry_start:active_geometry_end]
    assert "width: 28dp;" in active_geometry
    assert "margin-left: 0;" in active_geometry
    assert "border-right-width: 0;" in active_geometry

    assert "border-color: @{border};" in rule_body(right_panel_theme, ".tab")
    assert "border-color: @{primary};" in rule_body(right_panel_theme, ".tab:focus-visible")

    bottom_tabs_rcss = (resources / "panel_tabs.rcss").read_text(encoding="utf-8")
    assert "flex-direction: row;" in rule_body(bottom_tabs_rcss, "#tab-strip-viewport")
    assert "border-bottom-width: 0;" in rule_body(bottom_tabs_rcss, ".tab.active")
    assert "border-color: @{border};" in rule_body(panel_tabs_theme, ".tab")
    assert "@{dock.tab_hover_decor};" in rule_body(panel_tabs_theme, ".tab:hover")
    assert "border-color: @{primary};" in rule_body(panel_tabs_theme, ".tab:focus-visible")
    assert "background-color: transparent;" in rule_body(panel_tabs_theme, ".tab.active")
    assert "border-color: @{primary};" in rule_body(panel_tabs_theme, ".tab.active")
    assert "border-right-color: @{primary};" in rule_body(right_panel_theme, ".tab-edge")
    assert "background-color: @{primary};" in rule_body(panel_tabs_theme, ".tab-edge")

    hover_rule = rule_body(right_panel_theme, ".tab:hover")
    assert "border-color:" not in hover_rule
    assert "border-bottom-color:" not in hover_rule

    active_rule = rule_body(right_panel_theme, ".tab.active")
    assert "background-color: transparent;" in active_rule
    assert "border-color: @{primary};" in active_rule

    assert "@{panel.body_decor};" in shell_theme
    assert "@{panel.host_body_decor};" in panel_host_theme
    assert '{"panel.host_body_decor"' in resolver

    scene_body_start = scene_tree_rcss.index("body {")
    scene_body_end = scene_tree_rcss.index("\n}", scene_body_start)
    scene_body_rule = scene_tree_rcss[scene_body_start:scene_body_end]
    assert "box-sizing: border-box;" in scene_body_rule
    assert "border-width: 1dp;" in scene_body_rule
    assert "border-radius:" not in scene_body_rule
    assert "overflow: hidden;" in scene_body_rule
    assert "border-radius: 5dp;" in rule_body(scene_tree_theme, "body")
    assert "border-color: @{border};" in rule_body(scene_tree_theme, "body")


@pytest.mark.parametrize("prop,walk,start,quarter,limit", [
    ("primary_move_speed", False, 10.0, 31.6, 100),
    ("secondary_move_speed", True, 0.1, 0.177828, 1000),
])
def test_speed_drag_tracks_field_and_ends_off_overlay(toolbar_module, monkeypatch, prop, walk, start, quarter, limit):
    module, *_ = toolbar_module
    ui = sys.modules["lichtfeld"].ui
    state = [start, walk, prop == "secondary_move_speed"]
    monkeypatch.setattr(ui, "_viewport_movement_speed", lambda: tuple(state), raising=False)
    monkeypatch.setattr(ui, "_set_viewport_movement_speed",
                        lambda value, walk, secondary: state.__setitem__(0, value), raising=False)
    controller = module._ViewportToolbarController()
    model = _DataModelStub()
    controller.bind_model(model)
    controller.attach_handle(model.handle)
    fields = controller._speed_fields
    doc = MagicMock()
    source = MagicMock()
    doc.query_selector_all.return_value = [source]
    source.get_attribute.return_value = prop
    fields.mount(doc)
    controller._sync_speed()
    field = fields._fields[prop]
    field.field.absolute_width = 100
    field.field.absolute_left = 20
    listeners = dict(call.args for call in field.field.add_event_listener.call_args_list)

    def mouse(x, cancelled=False, button=0):
        params = {"button": str(button), "mouse_x": str(x)}
        return SimpleNamespace(
            get_parameter=lambda k, default="": params.get(k, default),
            get_bool_parameter=lambda k, default=False: cancelled if k == "cancelled" else default,
            stop_propagation=MagicMock())

    listeners["mousedown"](mouse(70))
    listeners["drag"](mouse(95))
    assert state[0] == pytest.approx(quarter, rel=0.001)
    listeners["dragend"](mouse(95, cancelled=True))
    assert state[0] == pytest.approx(start)
    listeners["mousedown"](mouse(70))
    listeners["drag"](mouse(95))
    from lfs_plugins.rml_keys import KI_ESCAPE
    fields._on_keydown(SimpleNamespace(get_parameter=lambda *_: KI_ESCAPE, stop_propagation=MagicMock()))
    listeners["drag"](mouse(130))
    listeners["dragend"](mouse(95))
    assert state[0] == pytest.approx(start)
    listeners["mousedown"](mouse(70))
    listeners["mouseup"](mouse(70, button=1))
    listeners["drag"](mouse(500))
    if not walk:
        listeners["drag"](mouse(140))
    assert state[0] == pytest.approx(limit)
    listeners["dragend"](mouse(140))
    assert not field.dragging and not field.editing
    listeners["drag"](mouse(30))
    assert state[0] == pytest.approx(limit)
    listeners["mousedown"](mouse(70))
    listeners["mouseout"](mouse(70, cancelled=True))
    assert fields._active_prop is None and not field.editing
    listeners["mousedown"](mouse(70))
    listeners["dragend"](mouse(70))
    assert not field.editing
    listeners["mousedown"](mouse(70))
    listeners["mouseup"](mouse(70))
    listeners["dragend"](mouse(70))
    assert field.editing


def test_movement_scrub_follows_mode_rejects_stale_panel_and_resets_range(toolbar_module, monkeypatch):
    module, *_ = toolbar_module
    ui = sys.modules["lichtfeld"].ui
    state = [1.2, False, False]
    writes = []

    def set_speed(value, walk, secondary):
        writes.append((value, walk, secondary))
        if [walk, secondary] == state[1:]:
            state[0] = value

    monkeypatch.setattr(ui, "_viewport_movement_speed", lambda: tuple(state), raising=False)
    monkeypatch.setattr(ui, "_set_viewport_movement_speed", set_speed, raising=False)
    controller = module._ViewportToolbarController()
    model = _DataModelStub()
    controller.bind_model(model)
    controller.attach_handle(model.handle)
    assert controller._sync_speed()
    primary, edit_primary = model.bound_binds["primary_move_speed"]
    secondary, edit_secondary = model.bound_binds["secondary_move_speed"]
    assert primary() == 1.2
    state[0] = 1.44
    assert controller._sync_speed() and primary() == 1.44
    state[:] = [0.75, True, True]
    assert controller._sync_speed()
    assert model.bound_funcs["speed_walk"]() and model.bound_funcs["speed_secondary"]()
    edit_primary(9.0)
    assert secondary() == 0.75
    edit_secondary(0.35)
    assert writes[-1] == (0.35, True, True)
    assert secondary() == 0.35
    assert not controller._sync_speed()
    fields = controller._speed_fields
    for prop in controller._SPEED_FIELDS:
        assert fields._snap_value(fields._specs[prop], 0.6) == 0.6
    controller.reset()
    for prop in controller._SPEED_FIELDS:
        assert fields._specs[prop] == controller._MOVE_SPEED


def test_viewport_toolbar_update_syncs_utility_records(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    model = _DataModelStub()
    lf_stub = sys.modules["lichtfeld"]
    panel_enabled = {
        "lfs.asset_manager": True,
        "lfs.plugin_marketplace": True,
    }

    lf_stub.RenderMode = SimpleNamespace(
        SPLATS="splats",
        POINTS="points",
        RINGS="rings",
        CENTERS="centers",
    )
    lf_stub.get_camera_navigation_mode = lambda: "orbit"
    lf_stub.get_camera_view_snap_enabled = lambda: False
    lf_stub.get_render_mode = lambda: lf_stub.RenderMode.SPLATS
    lf_stub.is_fullscreen = lambda: False
    lf_stub.is_orthographic = lambda: False
    lf_stub.get_render_mode_controls_open = lambda: False
    lf_stub.get_selected_node_names = lambda: []
    monkeypatch.setattr(lf_stub.ui, "context", lambda: SimpleNamespace(), raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: "", raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_transform_space", lambda: 1, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_multi_transform_mode", lambda: 0, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_pivot_mode", lambda: 0, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_split_view_mode", lambda: "single", raising=False)
    monkeypatch.setattr(lf_stub.ui, "is_sequencer_visible", lambda: False, raising=False)
    monkeypatch.setattr(
        lf_stub.ui,
        "tr",
        lambda key: {
            "toolbar.focus_selection": "Focus Selection",
            "toolbar.reset_home": "Reset Home",
            "input_settings.action.camera_set_home": "Set Home",
            "toolbar.asset_manager": "Projects",
            "menu.tools.plugin_marketplace": "Plugins",
            "toolbar.viewport_export": "Export",
        }.get(key, key),
        raising=False,
    )
    monkeypatch.setattr(
        lf_stub.ui,
        "is_panel_enabled",
        lambda panel_id: panel_enabled.get(panel_id, False),
        raising=False,
    )
    monkeypatch.setattr(
        lf_stub.ui,
        "set_panel_enabled",
        lambda panel_id, enabled: panel_enabled.__setitem__(panel_id, enabled),
        raising=False,
    )
    monkeypatch.setattr(module, "histogram_mode_available", lambda _context: False)

    module.reset_overlay_state()
    module.bind_overlay_model(model)
    module.attach_overlay_model_handle(model.handle)
    model.handle.record_updates.clear()

    module.update_overlay(SimpleNamespace())

    camera_buttons = model.handle.record_updates["camera_mode_buttons"]
    primary_buttons = model.handle.record_updates["utility_primary_buttons"]
    extra_buttons = model.handle.record_updates["utility_extra_buttons"]
    assert len(camera_buttons) == 5
    assert [button["value"] for button in camera_buttons] == [
        "orbit",
        "trackball",
        "fpv",
        "drone", "walk",
    ]
    assert camera_buttons[3]["icon_src"] == "../icon/drone.png"
    assert not camera_buttons[4]["enabled"]
    lf_stub.get_collision_state = lambda: {"has_collision": True}
    assert module._UtilityToolbarController().snapshot()["camera_mode_buttons"][4]["enabled"]
    assert [button["action"] for button in primary_buttons] == [
        "home",
        "focus_selection",
        "set_home",
        "reset_home",
    ]
    assert primary_buttons[1]["icon_src"] == "../icon/focus-selection.png"
    assert primary_buttons[1]["tooltip_text"] == "Focus Selection"
    assert primary_buttons[2]["icon_src"] == "../icon/home-check.png"
    assert primary_buttons[2]["action_id"] == "CAMERA_SET_HOME"
    assert primary_buttons[3]["icon_src"] == "../icon/home-reset.png"
    assert primary_buttons[3]["tooltip_text"] == "Reset Home"
    reset_home_calls = []
    monkeypatch.setattr(lf_stub, "reset_home", lambda: reset_home_calls.append(True), raising=False)
    module._UtilityToolbarController().dispatch("reset_home", "")
    assert reset_home_calls == [True]
    assert primary_buttons[3]["action_id"] == "CAMERA_RESTORE_HOME"
    # Shift-click on Home sets the home and Ctrl-click restores the default, as Shift+H and Ctrl+H.
    home_calls = []
    for name in ("go_home", "set_home", "reset_home"):
        monkeypatch.setattr(lf_stub, name, lambda name=name: home_calls.append(name), raising=False)
    controller = module._toolbar_controller
    for modifiers in ({}, {"shift_key": True}, {"ctrl_key": True}):
        event = SimpleNamespace(get_bool_parameter=lambda key, default=False, held=modifiers: held.get(key, default))
        controller._on_toolbar_action(None, event, ["home", ""])
    assert home_calls == ["go_home", "set_home", "reset_home"]
    assert [button["button_id"] for button in extra_buttons] == [
        "util-asset-manager",
        "util-viewport-export",
        "util-sequencer",
        "util-plugin-marketplace",
    ]
    extra_by_id = {button["button_id"]: button for button in extra_buttons}
    assert extra_by_id["util-viewport-export"]["action"] == "toggle_viewport_export"
    assert extra_by_id["util-viewport-export"]["icon_src"] == "../icon/viewport-export.png"
    assert extra_by_id["util-viewport-export"]["tooltip_text"] == "Export"
    assert extra_by_id["util-viewport-export"]["selected"] is False
    assert extra_by_id["util-asset-manager"]["action"] == "toggle_panel"
    assert extra_by_id["util-asset-manager"]["value"] == "lfs.asset_manager"
    assert extra_by_id["util-asset-manager"]["icon_src"] == "../icon/archive.png"
    assert extra_by_id["util-asset-manager"]["tooltip_text"] == "Projects"
    assert extra_by_id["util-asset-manager"]["selected"] is True
    assert extra_by_id["util-plugin-marketplace"]["action"] == "toggle_panel"
    assert extra_by_id["util-plugin-marketplace"]["value"] == "lfs.plugin_marketplace"
    assert extra_by_id["util-plugin-marketplace"]["icon_src"] == "../icon/puzzle.png"
    assert extra_by_id["util-plugin-marketplace"]["tooltip_text"] == "Plugins"
    assert extra_by_id["util-plugin-marketplace"]["selected"] is True

    model.handle.record_updates.clear()
    model.bound_events["toolbar_action"](None, None, ["toggle_panel", "lfs.asset_manager"])

    assert panel_enabled["lfs.asset_manager"] is False
    extra_buttons = model.handle.record_updates["utility_extra_buttons"]
    extra_by_id = {button["button_id"]: button for button in extra_buttons}
    assert extra_by_id["util-asset-manager"]["selected"] is False

    model.handle.record_updates.clear()
    model.bound_events["toolbar_action"](None, None, ["toggle_panel", "lfs.plugin_marketplace"])

    assert panel_enabled["lfs.plugin_marketplace"] is False
    extra_buttons = model.handle.record_updates["utility_extra_buttons"]
    extra_by_id = {button["button_id"]: button for button in extra_buttons}
    assert extra_by_id["util-plugin-marketplace"]["selected"] is False

    model.handle.record_updates.clear()
    model.bound_events["toolbar_action"](None, None, ["toggle_viewport_export", ""])

    extra_buttons = model.handle.record_updates["utility_extra_buttons"]
    extra_by_id = {button["button_id"]: button for button in extra_buttons}
    assert extra_by_id["util-viewport-export"]["selected"] is True

    # Overlay availability changes must invalidate cached crop toolbar records.
    normal_signature = controller._toolbar_signature(None)
    monkeypatch.setattr(lf_stub, "get_render_mode_controls_open", lambda: True)
    assert controller._toolbar_signature(None) != normal_signature
    monkeypatch.setattr(lf_stub, "get_render_mode_controls_open", lambda: False)
    monkeypatch.setattr(lf_stub.ui, "get_split_view_mode", lambda: "gt_comparison")
    assert controller._toolbar_signature(None) != normal_signature


def test_viewport_export_toolbar_action_shows_overlay_immediately(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    model = _DataModelStub()
    doc = _DocumentStub()
    lf_stub = sys.modules["lichtfeld"]
    redraw_calls = []

    lf_stub.RenderMode = SimpleNamespace(
        SPLATS="splats",
        POINTS="points",
        RINGS="rings",
        CENTERS="centers",
    )
    lf_stub.get_camera_navigation_mode = lambda: "orbit"
    lf_stub.get_camera_view_snap_enabled = lambda: False
    lf_stub.get_render_mode = lambda: lf_stub.RenderMode.SPLATS
    lf_stub.is_fullscreen = lambda: False
    lf_stub.is_orthographic = lambda: False
    lf_stub.get_render_mode_controls_open = lambda: False
    lf_stub.get_selected_node_names = lambda: []
    monkeypatch.setattr(lf_stub.ui, "context", lambda: SimpleNamespace(has_scene=True), raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: "", raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_transform_space", lambda: 1, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_pivot_mode", lambda: 0, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_split_view_mode", lambda: "single", raising=False)
    monkeypatch.setattr(lf_stub.ui, "is_sequencer_visible", lambda: False, raising=False)
    monkeypatch.setattr(lf_stub.ui, "is_panel_enabled", lambda _panel_id: False, raising=False)
    monkeypatch.setattr(lf_stub.ui, "request_redraw", lambda: redraw_calls.append(True), raising=False)
    monkeypatch.setattr(module, "histogram_mode_available", lambda _context: False)

    module.reset_overlay_state()
    module.bind_overlay_model(model)
    module.attach_overlay_model_handle(model.handle)
    module._toolbar_controller._current_doc = doc

    assert "hidden" in doc.elements["viewport-export-block"].classes

    model.bound_events["toolbar_action"](None, None, ["toggle_viewport_export", ""])

    assert "hidden" not in doc.elements["viewport-export-block"].classes
    assert "hidden" in doc.elements["depth-view-block"].classes
    assert "hidden" in doc.elements["selection-block"].classes
    assert "hidden" in doc.elements["transform-block"].classes
    assert redraw_calls


def test_viewport_export_close_action_hides_overlay_immediately(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    model = _DataModelStub()
    doc = _DocumentStub()
    lf_stub = sys.modules["lichtfeld"]
    redraw_calls = []

    lf_stub.RenderMode = SimpleNamespace(
        SPLATS="splats",
        POINTS="points",
        RINGS="rings",
        CENTERS="centers",
    )
    lf_stub.get_camera_navigation_mode = lambda: "orbit"
    lf_stub.get_camera_view_snap_enabled = lambda: False
    lf_stub.get_render_mode = lambda: lf_stub.RenderMode.SPLATS
    lf_stub.is_fullscreen = lambda: False
    lf_stub.is_orthographic = lambda: False
    lf_stub.get_render_mode_controls_open = lambda: False
    lf_stub.get_selected_node_names = lambda: []
    monkeypatch.setattr(lf_stub.ui, "context", lambda: SimpleNamespace(has_scene=True), raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: "", raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_transform_space", lambda: 1, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_pivot_mode", lambda: 0, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_split_view_mode", lambda: "single", raising=False)
    monkeypatch.setattr(lf_stub.ui, "is_sequencer_visible", lambda: False, raising=False)
    monkeypatch.setattr(lf_stub.ui, "is_panel_enabled", lambda _panel_id: False, raising=False)
    monkeypatch.setattr(lf_stub.ui, "request_redraw", lambda: redraw_calls.append(True), raising=False)
    monkeypatch.setattr(module, "histogram_mode_available", lambda _context: False)

    module.reset_overlay_state()
    module.bind_overlay_model(model)
    module.attach_overlay_model_handle(model.handle)
    module._toolbar_controller._current_doc = doc

    model.bound_events["toolbar_action"](None, None, ["toggle_viewport_export", ""])
    assert "hidden" not in doc.elements["viewport-export-block"].classes

    redraw_calls.clear()
    model.handle.record_updates.clear()
    model.bound_events["viewport_export_action"](None, None, ["close"])

    assert "hidden" in doc.elements["viewport-export-block"].classes
    extra_buttons = model.handle.record_updates["utility_extra_buttons"]
    extra_by_id = {button["button_id"]: button for button in extra_buttons}
    assert extra_by_id["util-viewport-export"]["selected"] is False
    assert redraw_calls


def test_viewport_export_status_animates_then_hides(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    export_module = sys.modules["lfs_plugins.viewport_export_controls"]
    timers = _install_timer_stub(export_module, monkeypatch)
    model = _DataModelStub()
    doc = _DocumentStub()

    module.reset_overlay_state()
    module.bind_overlay_model(model)
    module.attach_overlay_model_handle(model.handle)
    controller = module._toolbar_controller._viewport_export_controls
    controller.mount(doc)

    controller._set_status("Saved 9215 x 6480")

    toast = doc.elements["viewport-export-status"]
    assert "hidden" not in toast.classes
    assert toast.text == "Saved 9215 x 6480"
    assert toast.properties["opacity"] == "1"
    assert toast.animations[-1] == ("opacity", "0", 1.95, "quadratic-out", "1", False)
    assert len(timers) == 1
    assert timers[-1].started
    assert timers[-1].daemon is True

    toast.listeners["animationend"][-1](SimpleNamespace())

    assert "hidden" in toast.classes
    assert "opacity" not in toast.properties
    assert timers[-1].cancelled
    assert "viewport_export_status_text" in model.handle.dirty_calls


def test_viewport_export_status_expires_without_animation_event(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    export_module = sys.modules["lfs_plugins.viewport_export_controls"]
    timers = _install_timer_stub(export_module, monkeypatch)
    now = [100.0]
    monkeypatch.setattr(export_module.time, "monotonic", lambda: now[0])
    model = _DataModelStub()
    doc = _DocumentStub()

    module.reset_overlay_state()
    module.bind_overlay_model(model)
    module.attach_overlay_model_handle(model.handle)
    controller = module._toolbar_controller._viewport_export_controls
    controller.mount(doc)

    controller._set_status("Saved 9215 x 6480")

    toast = doc.elements["viewport-export-status"]
    assert "hidden" not in toast.classes
    assert timers[-1].delay == pytest.approx(2.0)

    now[0] += 2.0
    dirty = controller.update(doc)

    assert "status-expired" in dirty
    assert "hidden" in toast.classes
    assert "opacity" not in toast.properties
    assert timers[-1].cancelled


def test_toolbar_tool_action_refreshes_button_records_immediately(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    model = _DataModelStub()
    lf_stub = sys.modules["lichtfeld"]
    state = SimpleNamespace(active_tool="")

    def _tool(tool_id, label, icon, shortcut):
        return SimpleNamespace(
            id=tool_id,
            icon=icon,
            label=label,
            shortcut=shortcut,
            group="transform",
            submodes=(),
            pivot_modes=(),
            selected=None,
            can_activate=lambda _context: True,
        )

    tools = [
        _tool("builtin.translate", "Move", "translation", "2"),
        _tool("builtin.rotate", "Rotate", "rotation", "3"),
    ]
    by_id = {tool.id: tool for tool in tools}

    lf_stub.RenderMode = SimpleNamespace(
        SPLATS="splats",
        POINTS="points",
        RINGS="rings",
        CENTERS="centers",
    )
    lf_stub.get_camera_navigation_mode = lambda: "orbit"
    lf_stub.get_camera_view_snap_enabled = lambda: False
    lf_stub.get_render_mode = lambda: lf_stub.RenderMode.SPLATS
    lf_stub.is_fullscreen = lambda: False
    lf_stub.is_orthographic = lambda: False
    lf_stub.get_render_mode_controls_open = lambda: False
    monkeypatch.setattr(lf_stub.ui, "context", lambda: SimpleNamespace(), raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: state.active_tool, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_submode", lambda: "", raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_transform_space", lambda: 1, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_pivot_mode", lambda: 0, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_split_view_mode", lambda: "single", raising=False)
    monkeypatch.setattr(lf_stub.ui, "is_sequencer_visible", lambda: False, raising=False)
    monkeypatch.setattr(lf_stub.ui, "is_panel_enabled", lambda _panel_id: False, raising=False)
    monkeypatch.setattr(module, "histogram_mode_available", lambda _context: False)
    monkeypatch.setattr(module.ToolRegistry, "get_all", staticmethod(lambda: tools), raising=False)
    monkeypatch.setattr(module.ToolRegistry, "get", staticmethod(lambda tool_id: by_id.get(tool_id)), raising=False)
    monkeypatch.setattr(
        module.ToolRegistry,
        "set_active",
        staticmethod(lambda tool_id: setattr(state, "active_tool", tool_id)),
        raising=False,
    )
    monkeypatch.setattr(
        module.ToolRegistry,
        "clear_active",
        staticmethod(lambda: setattr(state, "active_tool", "")),
        raising=False,
    )

    module.reset_overlay_state()
    module.bind_overlay_model(model)
    module.attach_overlay_model_handle(model.handle)
    module.update_overlay(SimpleNamespace())
    model.handle.record_updates.clear()

    model.bound_events["toolbar_action"](None, None, ["tool", "builtin.translate"])

    assert state.active_tool == "builtin.translate"
    transform_group = model.handle.record_updates["transform_group_buttons"][0]
    assert transform_group["selected"] is True
    assert transform_group["value"] == "builtin.translate"
    assert transform_group["icon_src"] == "../icon/translation.png"
    translate_button = next(
        button
        for button in model.handle.record_updates["transform_tool_buttons"]
        if button["value"] == "builtin.translate"
    )
    assert translate_button["selected"] is True

    model.handle.record_updates.clear()
    model.bound_events["toolbar_action"](None, None, ["tool", "builtin.rotate"])

    assert state.active_tool == "builtin.rotate"
    transform_group = model.handle.record_updates["transform_group_buttons"][0]
    assert transform_group["selected"] is True
    assert transform_group["value"] == "builtin.rotate"
    assert transform_group["icon_src"] == "../icon/rotation.png"
    rotate_button = next(
        button
        for button in model.handle.record_updates["transform_tool_buttons"]
        if button["value"] == "builtin.rotate"
    )
    assert rotate_button["selected"] is True


@pytest.mark.parametrize("tool_id", [
    "builtin.select", "builtin.cropbox",
])
@pytest.mark.parametrize("already_active", [False, True])
def test_tool_click_replaces_render_selector_with_tool_controls(toolbar_module, monkeypatch, tool_id, already_active):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    state = SimpleNamespace(active_tool=tool_id if already_active else "", selector_open=True)
    controller = module._ViewportToolbarController()
    doc = _DocumentStub()
    controller._current_doc = doc
    doc.elements["depth-view-block"].set_class("hidden", False)

    lf_stub.get_render_mode_controls_open = lambda: state.selector_open
    lf_stub.set_render_mode_controls_open = lambda value: setattr(state, "selector_open", value)
    lf_stub.get_viewport_display_mode = lambda: "normal"
    lf_stub.get_num_gaussians = lambda: 1
    lf_stub.set_viewport_display_mode = lambda _mode: pytest.fail("Tool selection must preserve the render mode")
    lf_stub.ui.get_active_tool = lambda: state.active_tool
    monkeypatch.setattr(module.ToolRegistry, "get", lambda _id: SimpleNamespace(can_activate=lambda _ctx: True))
    monkeypatch.setattr(module.ToolRegistry, "set_active", lambda value: setattr(state, "active_tool", value))
    monkeypatch.setattr(module.ToolRegistry, "clear_active", lambda: setattr(state, "active_tool", ""))
    monkeypatch.setattr(controller._gizmo, "_activate_crop_tool", lambda _operation: setattr(state, "active_tool", tool_id))
    monkeypatch.setattr(controller, "_sync_toolbar_state", lambda: None)
    monkeypatch.setattr(controller._gt_compare_controls, "update", lambda _doc: None)
    monkeypatch.setattr(controller._viewport_export_controls, "update", lambda _doc: None)
    selection_update = MagicMock()
    transform_update = MagicMock()
    monkeypatch.setattr(controller._selection_controls, "update", selection_update)
    monkeypatch.setattr(controller._transform_controls, "update", transform_update)

    controller._on_toolbar_action(None, None, ["tool", tool_id])

    assert state.selector_open is False
    assert state.active_tool == tool_id
    assert "hidden" in doc.elements["depth-view-block"].classes
    selection_update.assert_called_once_with(doc)
    transform_update.assert_called_once_with(doc)


def test_selection_mode_click_closes_render_selector(toolbar_module, monkeypatch):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    state = SimpleNamespace(selector_open=True, submode="centers")
    lf_stub.ui.get_active_tool = lambda: "builtin.select"
    lf_stub.ui.set_selection_mode = lambda value: setattr(state, "submode", value)
    lf_stub.set_render_mode_controls_open = lambda value: setattr(state, "selector_open", value)
    monkeypatch.setattr(module.ToolRegistry, "get", lambda _id: SimpleNamespace(can_activate=lambda _ctx: True))

    module._GizmoToolbarController().dispatch("selection_mode", "lasso")

    assert state.selector_open is False
    assert state.submode == "lasso"


def test_align_toolbar_signature_tracks_can_apply(toolbar_module):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    controller = module._ViewportToolbarController()

    lf_stub.ui.get_active_tool = lambda: "builtin.align"
    split_mode = {"value": "none"}
    lf_stub.ui.get_split_view_mode = lambda: split_mode["value"]
    can_apply = {"value": False}
    lf_stub.ui.can_apply_align = lambda: can_apply["value"]
    lf_stub.ui.get_align_axis_snap = lambda: True
    lf_stub.ui.get_align_edge_to_axis = lambda: False
    preview = {"value": False}
    lf_stub.ui.get_align_preview = lambda: preview["value"]
    auto_level = {"active": False, "possible": True}
    lf_stub.ui.get_auto_level_active = lambda: auto_level["active"]
    lf_stub.ui.can_auto_level = lambda: auto_level["possible"]

    signature_disabled = controller._toolbar_signature(None)
    can_apply["value"] = True
    signature_enabled = controller._toolbar_signature(None)
    assert signature_disabled != signature_enabled
    assert signature_disabled[-4:-1] == (False, True, False)
    assert signature_enabled[-4:-1] == (True, True, False)

    split_mode["value"] = "ply_comparison"
    assert controller._toolbar_signature(None) != signature_enabled
    split_mode["value"] = "none"

    for key in auto_level:
        auto_level[key] = not auto_level[key]
        assert controller._toolbar_signature(None) != signature_enabled
        auto_level[key] = not auto_level[key]

    preview["value"] = True
    assert controller._toolbar_signature(None) != signature_enabled

    lf_stub.ui.get_active_tool = lambda: "builtin.select"
    signature_other_tool = controller._toolbar_signature(None)
    assert signature_other_tool[-4:-1] == (False, True, False)


def test_align_toolbar_actions_route_to_gizmo_dispatch(toolbar_module):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    controller = module._ViewportToolbarController()

    calls = []
    lf_stub.ui.get_active_tool = lambda: "builtin.align"
    lf_stub.ui.get_align_axis_snap = lambda: True
    lf_stub.ui.set_align_axis_snap = lambda enabled: calls.append(("snap", enabled))
    lf_stub.ui.get_align_edge_to_axis = lambda: False
    lf_stub.ui.get_align_preview = lambda: False
    lf_stub.ui.set_align_edge_to_axis = lambda enabled: calls.append(("edge", enabled))
    lf_stub.ui.toggle_align_preview = lambda: calls.append(("preview", None))
    lf_stub.ui.apply_align = lambda: calls.append(("apply", None))
    lf_stub.ui.clear_align_points = lambda: calls.append(("clear", None))
    lf_stub.ui.auto_level = lambda: calls.append(("auto_level", None))
    lf_stub.ui.get_auto_level_active = lambda: True
    lf_stub.focus_selection = lambda: calls.append(("focus", None))

    for action in ("align_toggle_snap", "align_toggle_edge_to_axis"):
        controller._on_toolbar_action(None, None, [action, ""])
    assert calls == []
    level_active = {"value": True}
    lf_stub.ui.get_auto_level_active = lambda: level_active["value"]
    controller._on_toolbar_action(None, None, ["align_auto_level", ""])
    level_active["value"] = False

    for action in ("align_toggle_preview", "align_toggle_snap", "align_toggle_edge_to_axis", "align_apply", "align_clear"):
        controller._on_toolbar_action(None, None, [action, ""])

    assert calls == [("auto_level", None), ("focus", None), ("preview", None), ("snap", False), ("edge", True), ("apply", None), ("clear", None)]


def test_auto_level_offers_the_next_direction_and_locks_point_options(toolbar_module):
    module, _hook_calls, _remove_calls = toolbar_module
    ui = sys.modules["lichtfeld"].ui
    state = {"active": False, "preview": False}
    ui.can_apply_align = lambda: state["active"]
    ui.can_auto_level = lambda: True
    ui.get_auto_level_active = lambda: state["active"]
    ui.get_align_preview = lambda: state["preview"]
    ui.get_align_axis_snap = lambda: True
    ui.get_align_edge_to_axis = lambda: False
    gizmo = module._ViewportToolbarController()._gizmo

    def records():
        return {record["button_id"]: record for record in gizmo._build_align_action_records("builtin.align")}

    idle = records()
    assert idle["align-auto-level"]["enabled"] and not idle["align-auto-level"]["selected"]
    assert idle["align-auto-level"]["tooltip_key"] == "align.auto_level"
    assert idle["align-snap"]["enabled"] and not idle["align-apply"]["enabled"]

    state.update(active=True, preview=True)
    found = records()
    assert found["align-auto-level"]["tooltip_key"] == "align.auto_level_next"
    assert found["align-apply"]["enabled"]
    assert not found["align-snap"]["enabled"] and not found["align-edge-to-axis"]["enabled"]

    state["preview"] = False
    assert records()["align-auto-level"]["tooltip_key"] == "align.auto_level"


def test_model_alignment_replaces_active_tool_controls_and_refreshes_on_preview(toolbar_module):
    module, *_ = toolbar_module
    lf = sys.modules["lichtfeld"]
    lf.ui.get_active_tool = lambda: "builtin.scale_distance"
    lf.ui.get_split_view_mode = lambda: "independent_dual"
    lf.ui.can_apply_align = lambda: False
    lf.ui.get_align_preview = lambda: False
    lf.ui.get_align_edge_to_axis = lambda: False
    calls = []
    lf.ui.toggle_model_alignment_preview = lambda: calls.append("preview")
    lf.ui.apply_model_alignment = lambda: calls.append("apply")
    lf.ui.clear_model_alignment_points = lambda: calls.append("clear")

    def state(linked=False, mode="separate", swap=True, delete=False, undo=False, auto=False):
        return SimpleNamespace(active=True, preview=lf.ui.get_align_preview(), can_apply=lf.ui.can_apply_align(),
                               linked=linked, display_mode=mode, can_swap_roles=swap,
                               can_delete_pair=delete, can_undo=undo, has_pairs=delete, auto_running=auto)

    lf.ui.get_model_alignment_state = lambda: state()
    lf.ui.set_model_alignment_display = lambda mode: calls.append(mode)
    lf.ui.cancel_model_alignment = lambda: calls.append("cancel")
    controller = module._ViewportToolbarController()
    snapshot = controller._gizmo.snapshot()
    assert snapshot["show_model_alignment_toolbar"]
    assert not snapshot["show_scale_distance_toolbar"]
    assert not snapshot["show_crop_toolbar"]
    assert not snapshot["selection_group_buttons"]
    assert not snapshot["transform_group_buttons"]
    assert not snapshot["gizmo_buttons"]
    picking = {record["button_id"]: record for record in snapshot["align_action_buttons"]}
    assert picking["model-alignment-swap"]["enabled"]
    assert not picking["model-alignment-swap"]["selected"]
    assert "model-alignment-link" not in picking
    assert "model-alignment-separate" not in picking
    assert "model-alignment-wipe" not in picking
    assert "align-apply" not in picking
    assert not picking["model-alignment-delete"]["enabled"]
    assert [record["button_id"] for record in snapshot["align_action_buttons"]
            if record["separator_before"]] == ["align-pairs", "model-alignment-cancel"]
    selection_signature = controller._toolbar_signature(None)
    lf.ui.get_model_alignment_state = lambda: state(delete=True, undo=True)
    assert controller._toolbar_signature(None) != selection_signature
    selected = {record["button_id"]: record for record in controller._gizmo.snapshot()["align_action_buttons"]}
    assert selected["model-alignment-delete"]["enabled"]
    assert not picking["align-pairs"]["enabled"]
    assert selected["align-pairs"]["enabled"]
    lf.ui.tr = lambda key: {
        "align.pair_menu_complete": "Pair {0} complete",
        "align.pair_menu_unmatched": "Pair {0} needs a match",
    }.get(key, key)
    lf.ui.toggle_auto_model_alignment = lambda: calls.append("auto")
    assert selected["align-auto"]["tooltip_key"] == "align.auto"
    assert not selected["align-auto"]["selected"]
    idle_signature = controller._toolbar_signature(None)
    lf.ui.get_model_alignment_state = lambda: state(delete=True, undo=True, auto=True)
    assert controller._toolbar_signature(None) != idle_signature
    searching = {record["button_id"]: record for record in controller._gizmo.snapshot()["align_action_buttons"]}
    assert searching["align-auto"]["selected"]
    assert searching["align-auto"]["tooltip_key"] == "align.auto_stop"
    controller._on_toolbar_action(None, None, ["model_alignment_auto", ""])
    assert calls.pop() == "auto"
    lf.ui.get_model_alignment_pairs = lambda: [(1, True), (7, False)]
    lf.ui.get_mouse_screen_pos = lambda: (100, 200)
    lf.ui.select_model_alignment_pair = lambda number: calls.append(number)

    def choose_unmatched(items, x, y, callback):
        assert (x, y) == (100, 200)
        assert [item["label"] for item in items] == ["Pair 1 complete", "Pair 7 needs a match"]
        callback(items[1]["action"])

    lf.ui.show_context_menu = choose_unmatched
    controller._on_toolbar_action(None, None, ["model_alignment_pairs", ""])
    assert calls.pop() == 7
    lf.ui.get_model_alignment_state = lambda: state()
    signature = controller._toolbar_signature(None)

    lf.ui.can_apply_align = lambda: True
    lf.ui.get_align_preview = lambda: True
    lf.ui.get_model_alignment_state = lambda: state(True, "overlay_left", False, False, True)
    assert controller._toolbar_signature(None) != signature
    records = controller._gizmo.snapshot()["align_action_buttons"]
    by_value = {record["value"]: record for record in records if record["action"] == "model_alignment_control"}
    assert by_value["left"]["selected"]
    assert by_value["link"]["selected"]
    assert "swap" not in by_value
    assert not by_value["separate"]["selected"]
    preview = {record["button_id"]: record for record in records}
    assert preview["align-preview"]["tooltip_key"] == "align.edit_points"
    assert preview["align-apply"]["enabled"]
    assert preview["align-apply"]["tooltip_key"] == "align.apply_preview"
    assert "align-clear" not in preview
    assert all(not record["label"] and record["icon_src"] for record in records)
    assert by_value["left"]["icon_src"] != by_value["right"]["icon_src"]
    assert by_value["link"]["tooltip_key"] == "align.unlink_cameras"
    assert [record["value"] for record in records if record["separator_before"]] == ["separate", "link", "cancel"]
    lf.ui.get_model_alignment_state = lambda: state(swap=False)
    separate = controller._gizmo.snapshot()["align_action_buttons"]
    assert [record["value"] for record in separate
            if record["action"] == "model_alignment_control" and record["selected"]] == ["separate"]
    lf.ui.get_model_alignment_state = lambda: state(mode="wipe", swap=False)
    wipe = {record["value"]: record for record in controller._gizmo.snapshot()["align_action_buttons"]}
    assert wipe["wipe"]["selected"] and wipe["wipe"]["icon_src"]
    assert not wipe["separate"]["selected"]
    assert not wipe["link"]["enabled"]
    assert wipe["link"]["tooltip_key"] == "align.wipe_camera"
    for action in ("right", "wipe", "separate", "cancel"):
        controller._on_toolbar_action(None, None, ["model_alignment_control", action])
    assert calls == ["overlay_right", "wipe", "separate", "cancel"]
    for action in ("model_alignment_preview", "model_alignment_apply", "model_alignment_clear"):
        controller._on_toolbar_action(None, None, [action, ""])
    assert calls[-3:] == ["preview", "apply", "clear"]


def test_align_toolbar_buttons_follow_native_state(toolbar_module):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    ready = {"value": False}
    lf_stub.ui.get_split_view_mode = lambda: "none"
    lf_stub.ui.can_apply_align = lambda: ready["value"]
    lf_stub.ui.get_align_axis_snap = lambda: True
    lf_stub.ui.get_align_edge_to_axis = lambda: False
    lf_stub.ui.get_align_preview = lambda: False
    lf_stub.ui.get_auto_level_active = lambda: False
    lf_stub.ui.can_auto_level = lambda: True
    controller = module._GizmoToolbarController()

    auto_level, *buttons = controller._build_align_action_records("builtin.align")
    assert auto_level["action"] == "align_auto_level"
    assert [button["action"] for button in buttons] == [
        "align_toggle_preview", "align_apply", "align_clear", "align_toggle_snap", "align_toggle_edge_to_axis"
    ]
    assert buttons[0]["enabled"] is False
    assert buttons[0]["selected"] is False
    assert buttons[1]["enabled"] is False
    assert buttons[2]["enabled"] is True
    assert buttons[3]["selected"] is True
    assert buttons[4]["selected"] is False

    ready["value"] = True
    lf_stub.ui.get_align_axis_snap = lambda: False
    lf_stub.ui.get_align_edge_to_axis = lambda: True
    lf_stub.ui.get_align_preview = lambda: True
    auto_level, *buttons = controller._build_align_action_records("builtin.align")
    assert buttons[0]["enabled"] is True
    assert buttons[0]["selected"] is True
    assert buttons[1]["enabled"] is True
    assert buttons[3]["selected"] is False
    assert buttons[4]["selected"] is True

    lf_stub.ui.get_split_view_mode = lambda: "ply_comparison"
    assert controller._build_align_action_records("builtin.align") == [auto_level, *buttons]


@pytest.mark.parametrize("mode,error,handled", [("walk", "No Walk support below the camera", True),
                                               ("orbit", "No Walk support below the camera", False),
                                               ("walk", "", False)])
def test_walk_entry_rejection_is_already_surfaced_and_other_errors_propagate(toolbar_module, monkeypatch, mode, error, handled):
    module, *_ = toolbar_module
    lf = sys.modules["lichtfeld"]
    monkeypatch.setattr(lf, "set_camera_navigation_mode", MagicMock(side_effect=RuntimeError("rejected")), raising=False)
    monkeypatch.setattr(lf, "get_collision_state", lambda: {"walk_error": error})
    controller = module._UtilityToolbarController()
    if handled:
        controller.dispatch("set_camera_navigation_mode", mode)
    else:
        with pytest.raises(RuntimeError):
            controller.dispatch("set_camera_navigation_mode", mode)
    lf.set_camera_navigation_mode.assert_called_once_with(mode)


@pytest.mark.parametrize("accepted", [True, False])
def test_scale_distance_toolbar_actions_and_snapshot(toolbar_module, monkeypatch, accepted):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    applied_targets = []
    cleared = {"count": 0}
    points = [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]

    def apply(target):
        applied_targets.append(target)
        if accepted:
            points.clear()
        return accepted

    def clear():
        cleared["count"] += 1
        points.clear()

    lf_stub.ui.can_apply_scale_distance = lambda: len(points) == 2
    lf_stub.ui.get_scale_distance_measured = lambda: 2.5 if len(points) == 2 else 0.0
    lf_stub.ui.get_scale_distance_points = lambda: points
    lf_stub.ui.apply_scale_distance = apply
    lf_stub.ui.clear_scale_distance = clear

    controller = module._ViewportToolbarController()
    model = _DataModelStub()
    controller.bind_model(model)
    snapshot = controller._gizmo.snapshot()
    assert snapshot["show_scale_distance_toolbar"] is False

    tool_def = SimpleNamespace(
        id="builtin.scale_distance",
        icon="bounds",
        label="Scale Distance",
        submodes=(),
        pivot_modes=(),
        can_activate=lambda _context: True,
    )
    monkeypatch.setattr(module.ToolRegistry, "get", lambda tool_id: tool_def if tool_id == "builtin.scale_distance" else None)
    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: "builtin.scale_distance")

    snapshot = controller._gizmo.snapshot()
    assert snapshot["show_scale_distance_toolbar"] is True

    controller._sync_scale_distance()
    get_target, set_target = model.bound_binds["scale_distance_target_str"]
    assert get_target() == "2.5000"
    assert model.bound_funcs["scale_distance_measured_str"]() == "2.5000"
    assert model.bound_funcs["scale_distance_can_apply"]() is True

    set_target("3.0")
    model.bound_events["toolbar_action"](None, None, ["scale_distance_apply", ""])
    assert applied_targets == [3.0]
    assert get_target() == ("" if accepted else "3.0")
    controller._sync_scale_distance()
    assert get_target() == ("" if accepted else "3.0")
    assert model.bound_funcs["scale_distance_can_apply"]() is (not accepted)

    points[:] = [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]
    controller._sync_scale_distance()
    set_target("4.0")

    model.bound_events["toolbar_action"](None, None, ["scale_distance_reset", ""])
    assert cleared["count"] == 1
    assert get_target() == ""
    controller._sync_scale_distance()
    assert model.bound_funcs["scale_distance_can_apply"]() is False
    assert model.bound_funcs["scale_distance_can_reset"]() is False


@pytest.mark.parametrize(("text", "target", "applied"), [
    ("2.5", 2.5, True), ("2.5", 2.5, False), ("0", 0.0, False),
    ("bad", 0.0, False), ("-2", -2.0, False),
])
def test_scale_distance_apply_closes_tool_only_on_success(toolbar_module, monkeypatch, text, target, applied):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    apply_calls = []
    clear_calls = []

    def apply_scale_distance(target):
        apply_calls.append(target)
        return applied

    monkeypatch.setattr(lf_stub.ui, "apply_scale_distance", apply_scale_distance, raising=False)
    monkeypatch.setattr(lf_stub.ui, "get_active_tool", lambda: "builtin.scale_distance", raising=False)
    monkeypatch.setattr(module, "_native_store_value", lambda _key, default: default)
    monkeypatch.setattr(module.ToolRegistry, "clear_active", lambda: clear_calls.append(True))

    controller = module._ViewportToolbarController()
    controller._scale_distance_points = 2
    controller._scale_distance_target_str = text

    controller._apply_scale_distance()

    assert apply_calls == [target]
    assert bool(clear_calls) is applied
    if not applied:
        assert controller._scale_distance_target_str == text
        assert controller._scale_distance_points == 2


@pytest.mark.parametrize("render_selector_open", [False, True])
def test_gt_comparison_keeps_the_selection_bar(toolbar_module, monkeypatch, render_selector_open):
    module, _hook_calls, _remove_calls = toolbar_module
    lf_stub = sys.modules["lichtfeld"]
    controller = module._ViewportToolbarController()
    doc = _DocumentStub()
    controller._current_doc = doc
    lf_stub.get_render_mode_controls_open = lambda: render_selector_open
    lf_stub.ui.get_active_tool = lambda: "builtin.select"
    monkeypatch.setattr(lf_stub.ui, "get_split_view_mode", lambda: "gt_comparison", raising=False)
    monkeypatch.setattr(controller._viewport_export_controls, "update", lambda _doc: None)
    monkeypatch.setattr(controller._depth_view_controls, "_refresh_state", lambda: None)

    controller._selection_controls._slider_drag = "far"
    controller._sync_tool_overlays_now()

    assert controller._gt_compare_controls.visible
    assert ("hidden" in doc.elements["selection-block"].classes) is render_selector_open
    # Hiding the bar in the middle of a drag ends the drag.
    assert (controller._selection_controls._slider_drag is None) is render_selector_open


@pytest.mark.parametrize("layout", ["primary", "secondary"])
def test_scale_distance_wheel_requires_explicit_apply(toolbar_module, monkeypatch, layout):
    module, _, _ = toolbar_module
    apply_calls = []
    monkeypatch.setattr(
        sys.modules["lichtfeld"].ui, "apply_scale_distance", apply_calls.append, raising=False
    )
    controller = module._ViewportToolbarController()
    doc = _DocumentStub()
    field_id = f"{layout}-scale-distance-target"
    doc.elements[field_id] = field = _ElementStub(field_id)
    controller._mount_scale_distance(doc)
    (on_change,) = field.listeners["change"]

    controller._set_scale_distance_target("2.51")
    parameters = {"linebreak": True, "numeric_step": True}
    event = SimpleNamespace(type=lambda: "change", get_bool_parameter=parameters.get,
                            stop_propagation=lambda: None)
    on_change(event)
    assert apply_calls == []

    parameters.pop("numeric_step")
    on_change(event)
    assert apply_calls == [2.51]
