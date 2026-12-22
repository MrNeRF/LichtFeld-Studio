# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for viewport selection controls."""

from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
import struct
import sys

import pytest


def _install_lf_stub(monkeypatch):
    state = SimpleNamespace(
        active_tool="builtin.select",
        active_submode="rectangle",
        has_scene=True,
        has_selection=True,
        depth_enabled=False,
        depth_near=0.25,
        depth_far=7.5,
        depth_ref_distance=8.544091,
        depth_read_error=False,
        depth_width=1.35,
        depth_calls=[],
        stage_calls=[],
        command_calls=[],
        undo_available=True,
        redo_available=True,
        undo_calls=0,
        redo_calls=0,
    )

    class _SceneStub:
        def has_selection(self):
            return state.has_selection

    class _StageStub:
        def __init__(self, name):
            self._name = name

        def execute(self):
            state.stage_calls.append(self._name)
            return {"ok": True, "error": ""}

    lf_stub = ModuleType("lichtfeld")
    lf_stub.ui = SimpleNamespace(
        get_active_tool=lambda: state.active_tool,
        get_active_submode=lambda: state.active_submode,
        message_dialog=lambda *_args, **_kwargs: None,
        select_all_gaussians=lambda: state.command_calls.append("select_all"),
        invert_gaussian_selection=lambda: state.command_calls.append("invert"),
        deselect_all_gaussians=lambda: state.command_calls.append("deselect_all"),
    )
    lf_stub.has_scene = lambda: state.has_scene
    lf_stub.get_scene = lambda: _SceneStub() if state.has_scene else None

    def _set_depth_filter_range(enabled, near, far, width):
        state.depth_enabled = bool(enabled)
        state.depth_near = float(near)
        state.depth_far = float(far)
        state.depth_width = float(width)
        state.depth_calls.append((state.depth_enabled, state.depth_near, state.depth_far, state.depth_width))

    def _get_depth_filter_range():
        if state.depth_read_error:
            raise RuntimeError("depth state unavailable")
        return (
            state.depth_enabled,
            state.depth_near,
            state.depth_far,
            state.depth_width,
        )

    lf_stub.selection = SimpleNamespace(
        get_depth_filter_range=_get_depth_filter_range,
        set_depth_filter_range=_set_depth_filter_range,
        get_depth_filter_reference_distance=lambda: state.depth_ref_distance,
    )
    lf_stub.pipeline = SimpleNamespace(
        edit=SimpleNamespace(delete_=lambda: _StageStub("edit.delete")),
    )
    lf_stub.undo = SimpleNamespace(
        can_undo=lambda: state.undo_available,
        can_redo=lambda: state.redo_available,
        undo=lambda: setattr(state, "undo_calls", state.undo_calls + 1) or True,
        redo=lambda: setattr(state, "redo_calls", state.redo_calls + 1) or True,
    )

    monkeypatch.setitem(sys.modules, "lichtfeld", lf_stub)
    return state


class _DataModelHandleStub:
    def __init__(self):
        self.dirty_calls = []

    def dirty(self, name):
        self.dirty_calls.append(name)


class _DataModelStub:
    def __init__(self):
        self.bound_binds = {}
        self.bound_funcs = {}
        self.bound_events = {}
        self.handle = _DataModelHandleStub()

    def bind(self, name, getter, setter):
        self.bound_binds[name] = (getter, setter)

    def bind_func(self, name, getter):
        self.bound_funcs[name] = getter

    def bind_event(self, name, callback):
        self.bound_events[name] = callback

    def get_handle(self):
        return self.handle


class _ElementStub:
    def __init__(self):
        self.classes = set()
        self.attributes = {}
        self.listeners = []
        self.select_calls = 0

    def set_class(self, name, active):
        if active:
            self.classes.add(name)
        else:
            self.classes.discard(name)

    def add_event_listener(self, name, callback):
        self.listeners.append((name, callback))

    def get_attribute(self, name, default=""):
        return self.attributes.get(name, default)

    def set_attribute(self, name, value):
        self.attributes[name] = value

    def parent(self):
        return self

    def select(self):
        self.select_calls += 1
        return True

    def emit(self, name, event=None):
        event = event or _InputEventStub()
        for event_name, callback in list(self.listeners):
            if event_name == name:
                callback(event)


class _InputEventStub:
    def __init__(self, *, linebreak=False, cancelled=False, button=0, key_identifier=0):
        self._flags = {"linebreak": linebreak, "cancelled": cancelled}
        self._params = {"button": str(button), "key_identifier": str(key_identifier)}
        self.propagation_stopped = False

    def get_bool_parameter(self, name, default=False):
        return self._flags.get(name, default)

    def get_parameter(self, name, default=""):
        return self._params.get(name, default)

    def stop_propagation(self):
        self.propagation_stopped = True


class _DocumentStub:
    def __init__(self):
        self.wrap = _ElementStub()
        self.near = _ElementStub()
        self.far = _ElementStub()
        self.body = _ElementStub()
        self.sliders = {"near": _ElementStub(), "far": _ElementStub()}

    def get_element_by_id(self, element_id):
        if element_id == "overlay-body":
            return self.body
        for key, slider in self.sliders.items():
            if element_id == f"selection-depth-{key}-slider":
                return slider
        if element_id == "selection-block":
            return self.wrap
        if element_id == "selection-depth-near":
            return self.near
        if element_id == "selection-depth-far":
            return self.far
        return None


@pytest.fixture
def selection_controls_module(monkeypatch):
    project_root = Path(__file__).parent.parent.parent
    source_python = project_root / "src" / "python"
    if str(source_python) not in sys.path:
        sys.path.insert(0, str(source_python))

    sys.modules.pop("lfs_plugins.selection_controls", None)
    sys.modules.pop("lfs_plugins", None)
    state = _install_lf_stub(monkeypatch)
    module = import_module("lfs_plugins.selection_controls")
    return module, state


def _mounted_panel(module):
    panel = module.SelectionControlsController()
    model = _DataModelStub()
    doc = _DocumentStub()
    panel.bind_model(model)
    panel.mount(doc)
    panel.update(doc)
    return panel, model, doc


def _slider(model, key):
    return tuple(
        int(model.bound_funcs[f"selection_depth_{key}_slider_{part}"]()) for part in ("min", "max", "step")
    )


def _tick_for(module, panel, depth):
    return str(module._depth_to_tick(depth, panel._slider_curve))


def test_selection_controls_show_for_selection_modes(selection_controls_module):
    module, state = selection_controls_module
    panel = module.SelectionControlsController()
    model = _DataModelStub()
    doc = _DocumentStub()

    panel.bind_model(model)
    panel.mount(doc)
    panel.update(doc)

    assert "hidden" not in doc.wrap.classes
    assert "selection_mode_label" not in model.bound_funcs
    assert model.bound_funcs["selection_has_scene"]() is True
    assert model.bound_funcs["selection_has_selection"]() is True
    assert model.bound_funcs["selection_can_undo"]() is True
    assert model.bound_binds["selection_depth_near_str"][0]() == "0.25"
    assert model.bound_binds["selection_depth_far_str"][0]() == "7.50"
    assert _slider(model, "near") == (0, 1000, 1)
    assert _slider(model, "far") == (0, 1000, 1)

    state.active_submode = "lasso"
    panel.update(doc)

    assert "selection_mode_label" not in model.handle.dirty_calls


def test_selection_depth_fallback_far_defaults_to_6(selection_controls_module):
    module, state = selection_controls_module
    panel = module.SelectionControlsController()
    model = _DataModelStub()

    state.depth_read_error = True
    panel.bind_model(model)
    panel.update(_DocumentStub())

    assert model.bound_binds["selection_depth_near_str"][0]() == "0.00"
    assert model.bound_binds["selection_depth_far_str"][0]() == "6.00"
    assert _slider(model, "far") == (0, 1000, 1)


def test_selection_depth_toggle_and_sliders_use_selection_api(selection_controls_module):
    module, state = selection_controls_module
    panel, model, _doc = _mounted_panel(module)

    model.bound_events["selection_action"](None, None, ["toggle_depth"])
    assert state.depth_calls[-1] == (True, 0.25, 7.5, 1.35)

    model.bound_binds["selection_depth_near_value"][1](_tick_for(module, panel, 1.5))
    assert state.depth_calls[-1][0] is True
    assert state.depth_calls[-1][1] == pytest.approx(1.5, abs=0.05)
    assert state.depth_calls[-1][2] == 7.5
    assert state.depth_calls[-1][3] == 1.35

    model.bound_binds["selection_depth_far_value"][1](_tick_for(module, panel, 2.5))
    assert state.depth_calls[-1][0] is True
    assert state.depth_calls[-1][2] == pytest.approx(2.5, abs=0.05)


def test_selection_depth_toggle_prefers_enabled_setter(selection_controls_module, monkeypatch):
    module, state = selection_controls_module
    lf_stub = sys.modules["lichtfeld"]
    toggle_calls = []

    def _set_enabled(enabled):
        toggle_calls.append(bool(enabled))
        state.depth_enabled = bool(enabled)
        if enabled:
            state.depth_near = 0.0
            state.depth_far = 3.1

    monkeypatch.setattr(lf_stub.selection, "set_depth_filter_enabled", _set_enabled, raising=False)
    _panel, model, _doc = _mounted_panel(module)

    model.bound_events["selection_action"](None, None, ["toggle_depth"])
    assert toggle_calls == [True]
    assert state.depth_calls == []
    assert model.bound_binds["selection_depth_far_str"][0]() == "3.10"


def test_selection_depth_panel_keeps_the_whole_viewport_range(selection_controls_module):
    module, state = selection_controls_module
    state.depth_width = 0.0
    panel, model, doc = _mounted_panel(module)

    # 0 is the range across the whole viewport; the panel never narrows it to a box.
    model.bound_events["selection_action"](None, None, ["toggle_depth"])
    assert state.depth_calls[-1] == (True, 0.25, 7.5, 0.0)
    model.bound_binds["selection_depth_far_value"][1](_tick_for(module, panel, 3.0))
    assert state.depth_calls[-1][3] == 0.0

    # A negative or unreadable width from the API is the whole viewport as well.
    state.depth_width = -4.0
    panel.update(doc)
    model.bound_binds["selection_depth_far_value"][1](_tick_for(module, panel, 4.0))
    assert state.depth_calls[-1][3] == 0.0


def test_selection_depth_panel_prefers_panel_range_setter(selection_controls_module, monkeypatch):
    module, state = selection_controls_module
    lf_stub = sys.modules["lichtfeld"]
    panel_calls = []

    def _set_panel_range(enabled, near, far):
        state.depth_enabled = bool(enabled)
        state.depth_near = float(near)
        state.depth_far = float(far)
        panel_calls.append((state.depth_enabled, state.depth_near, state.depth_far))

    monkeypatch.setattr(lf_stub.selection, "set_depth_filter_panel_range", _set_panel_range, raising=False)
    panel, model, _doc = _mounted_panel(module)

    model.bound_events["selection_action"](None, None, ["toggle_depth"])
    assert panel_calls[-1] == (True, 0.25, 7.5)
    assert state.depth_calls == []


def test_selection_depth_near_is_signed_only_in_orthographic(selection_controls_module, monkeypatch):
    module, state = selection_controls_module
    lf_stub = sys.modules["lichtfeld"]
    orthographic = {"value": False}
    monkeypatch.setattr(lf_stub, "is_orthographic", lambda: orthographic["value"], raising=False)
    panel, model, doc = _mounted_panel(module)

    # Perspective depth starts at the eye.
    assert _slider(model, "near") == (0, 1000, 1)
    panel._mark_depth_user_edit("near")
    model.bound_binds["selection_depth_near_value"][1]("-200")
    assert state.depth_calls[-1][1] == 0.0

    # An orthographic view also shows what lies behind the camera position symmetrically.
    orthographic["value"] = True
    state.depth_near = -2.0
    panel.update(doc)
    assert float(model.bound_binds["selection_depth_near_str"][0]()) == -2.0
    assert _slider(model, "near") == (-1000, 1000, 1)
    assert _slider(model, "far") == (-1000, 1000, 1)
    assert int(model.bound_binds["selection_depth_near_value"][0]()) < 0
    panel._mark_depth_user_edit("near")
    model.bound_binds["selection_depth_near_value"][1](_tick_for(module, panel, -3.5))
    assert state.depth_calls[-1][1] == pytest.approx(-3.5, abs=0.05)
    assert state.depth_calls[-1][2] == 7.5


def test_selection_depth_user_edit_mark_expires(selection_controls_module, monkeypatch):
    module, state = selection_controls_module
    panel, model, _doc = _mounted_panel(module)
    panel._depth_echo_holdoff = 1
    panel._mark_depth_user_edit("near")
    marked_at = module.time.monotonic()
    monkeypatch.setattr(
        module.time,
        "monotonic",
        lambda: marked_at + module._DEPTH_USER_EDIT_MARK_TTL + 0.01,
    )

    model.bound_binds["selection_depth_near_value"][1]("250")

    assert state.depth_calls == []
    assert "near" not in panel._depth_user_edit_pending


def test_selection_depth_text_fields_commit_like_panel_inputs(selection_controls_module):
    module, state = selection_controls_module
    state.depth_enabled = True
    _panel, model, doc = _mounted_panel(module)

    near_getter, near_setter = model.bound_binds["selection_depth_near_str"]
    far_getter, far_setter = model.bound_binds["selection_depth_far_str"]

    doc.near.emit("focus")
    near_setter("1")

    assert doc.near.select_calls == 1
    assert near_getter() == "1"
    assert state.depth_calls == []

    doc.near.emit("change", _InputEventStub(linebreak=True))

    assert state.depth_calls[-1] == (True, 1.0, 7.5, 1.35)
    assert near_getter() == "1.00"

    far_setter("9")
    assert far_getter() == "9"

    doc.far.emit("blur")

    assert state.depth_calls[-1] == (True, 1.0, 9.0, 1.35)
    assert far_getter() == "9.00"


def test_selection_depth_text_commit_keeps_the_curve_stable(selection_controls_module):
    module, state = selection_controls_module
    state.depth_enabled = True
    state.depth_near, state.depth_far = 2.0, 7.0
    panel, model, doc = _mounted_panel(module)
    initial_curve = panel._slider_curve
    far_tick_before = model.bound_binds["selection_depth_far_value"][0]()

    # Editing Near within the scene curve never shifts the curve or Far thumb.
    model.bound_binds["selection_depth_near_str"][1]("3")
    doc.near.emit("change", _InputEventStub(linebreak=True))
    panel.update(doc)

    assert state.depth_near == 3.0
    assert state.depth_far == 7.0
    assert panel._slider_curve == initial_curve
    assert model.bound_binds["selection_depth_far_value"][0]() == far_tick_before

    # Typing past the scene curve expands scale_max cleanly, then keeps it stable on subsequent edits.
    model.bound_binds["selection_depth_far_str"][1]("250")
    doc.far.emit("change", _InputEventStub(linebreak=True))
    panel.update(doc)
    assert state.depth_far == 250.0
    assert panel._slider_curve.scale_max >= 250.0
    expanded_curve = panel._slider_curve

    model.bound_binds["selection_depth_far_str"][1]("7")
    doc.far.emit("change", _InputEventStub(linebreak=True))
    panel.update(doc)
    assert panel._slider_curve == expanded_curve


def test_selection_depth_text_escape_reverts_pending_edit(selection_controls_module):
    module, state = selection_controls_module
    _panel, model, doc = _mounted_panel(module)

    near_getter, near_setter = model.bound_binds["selection_depth_near_str"]
    event = _InputEventStub()

    doc.near.emit("focus")
    near_setter("4")
    doc.near.emit("escapecancel", event)

    assert near_getter() == "0.25"
    assert state.depth_calls == []
    assert event.propagation_stopped


def test_selection_depth_text_invalid_commit_reverts(selection_controls_module):
    module, state = selection_controls_module
    _panel, model, doc = _mounted_panel(module)

    near_getter, near_setter = model.bound_binds["selection_depth_near_str"]

    doc.near.emit("focus")
    near_setter("not-a-number")
    doc.near.emit("blur")

    assert near_getter() == "0.25"
    assert state.depth_calls == []


# Catches toolbar buttons that bypass the Select menu commands, which honor group locks and filters.
def test_selection_actions_use_the_select_menu_commands_and_history(selection_controls_module):
    module, state = selection_controls_module
    panel = module.SelectionControlsController()
    model = _DataModelStub()

    panel.bind_model(model)

    model.bound_events["selection_action"](None, None, ["delete"])
    model.bound_events["selection_action"](None, None, ["select_all"])
    model.bound_events["selection_action"](None, None, ["invert"])
    model.bound_events["selection_action"](None, None, ["unselect"])
    model.bound_events["selection_action"](None, None, ["undo"])
    model.bound_events["selection_action"](None, None, ["redo"])

    assert state.stage_calls == ["edit.delete"]
    assert state.command_calls == ["select_all", "invert", "deselect_all"]
    assert state.undo_calls == 1
    assert state.redo_calls == 1


def test_selection_controls_hide_when_selection_tool_is_inactive(selection_controls_module):
    module, state = selection_controls_module
    panel = module.SelectionControlsController()
    doc = _DocumentStub()

    state.active_tool = "builtin.translate"
    panel.mount(doc)
    doc.wrap.classes.discard("hidden")

    panel.update(doc)

    assert "hidden" in doc.wrap.classes


@pytest.mark.parametrize(
    "ref_dist,near,far",
    [
        (0.15, 0.0, 0.18),   # macro
        (2.5, 0.0, 2.8),     # indoor room
        (8.54, 0.25, 7.5),   # default viewport
        (25.0, 2.0, 30.0),   # outdoor street
        (100.0, 10.0, 125.0),  # aerial
    ],
)
def test_selection_depth_symlog_curve_centers_subject_and_is_smooth(selection_controls_module, ref_dist, near, far):
    module, state = selection_controls_module
    state.depth_ref_distance = ref_dist
    state.depth_near, state.depth_far = near, far
    panel, model, _doc = _mounted_panel(module)

    assert _slider(model, "near") == (0, 1000, 1)
    assert _slider(model, "far") == (0, 1000, 1)

    # The scene reference distance sits comfortably in the middle sweet spot of the slider (~35-60%).
    ref_tick = module._depth_to_tick(ref_dist, panel._slider_curve)
    assert 350 <= ref_tick <= 600

    # Mapping is strictly monotonic and smooth across the entire 0..1000 tick track.
    prev = -1.0
    for tick in range(0, 1001, 10):
        d = module._round_drag_depth(module._tick_to_depth(tick, panel._slider_curve), tick, panel._slider_curve)
        assert d >= prev
        prev = d
    assert prev == pytest.approx(panel._slider_curve.scale_max)


def test_selection_depth_alt_scroll_never_jumps_near_slider_within_scene_span(selection_controls_module):
    module, state = selection_controls_module
    state.depth_enabled = True
    state.depth_ref_distance = 3.0
    state.depth_near, state.depth_far = 1.0, 4.0
    panel, model, doc = _mounted_panel(module)

    curve_before = panel._slider_curve
    near_tick_before = model.bound_binds["selection_depth_near_value"][0]()

    # Wide Alt+scroll sweeps inside the 45 m room span never rescale or dirty the Near slider.
    for scrolled_far in (2.0, 6.15, 14.0, 35.0, 4.5, 22.0, 2.85):
        state.depth_far = scrolled_far
        model.handle.dirty_calls.clear()
        panel.update(doc)
        assert panel._slider_curve == curve_before
        assert model.bound_binds["selection_depth_near_value"][0]() == near_tick_before
        assert "selection_depth_near_value" not in model.handle.dirty_calls
        assert "selection_depth_near_slider_max" not in model.handle.dirty_calls
        assert "selection_depth_far_value" in model.handle.dirty_calls


def test_selection_depth_slider_drag_is_smooth_and_never_jumps_on_release(selection_controls_module):
    module, state = selection_controls_module
    state.depth_enabled = True
    state.depth_ref_distance = 3.0
    state.depth_near, state.depth_far = 0.0, 3.0
    panel, model, doc = _mounted_panel(module)
    set_far = model.bound_binds["selection_depth_far_value"][1]
    curve = panel._slider_curve
    assert curve.scale_max == pytest.approx(45.0)

    # Dragging all the way to the right edge reaches 45 m in one continuous drag and stays put on release.
    doc.sliders["far"].emit("mousedown")
    last_depth = 0.0
    for tick in (200, 450, 700, 900, 1000):
        set_far(str(tick))
        panel.update(doc)
        assert panel._slider_curve == curve
        assert state.depth_far > last_depth
        last_depth = state.depth_far
    assert state.depth_far == pytest.approx(45.0)

    doc.sliders["far"].emit("dragend")
    panel.update(doc)
    assert panel._slider_curve == curve
    assert model.bound_binds["selection_depth_far_value"][0]() == "1000"


def test_selection_depth_orthographic_curve_is_odd_symmetric(selection_controls_module, monkeypatch):
    module, state = selection_controls_module
    lf_stub = sys.modules["lichtfeld"]
    monkeypatch.setattr(lf_stub, "is_orthographic", lambda: True, raising=False)
    state.depth_enabled = True
    state.depth_ref_distance = 10.0
    state.depth_near, state.depth_far = -20.0, 20.0
    panel, model, doc = _mounted_panel(module)

    assert _slider(model, "near") == (-1000, 1000, 1)
    assert _slider(model, "far") == (-1000, 1000, 1)
    curve = panel._slider_curve
    assert module._tick_to_depth(0, curve) == 0.0
    for tick in (50, 250, 500, 850, 1000):
        assert module._tick_to_depth(-tick, curve) == pytest.approx(-module._tick_to_depth(tick, curve))

    # Dragging Far from negative through 0 into positive stays smooth and monotonic.
    set_far = model.bound_binds["selection_depth_far_value"][1]
    doc.sliders["far"].emit("mousedown")
    set_far("-300")
    assert state.depth_far < 0.0
    set_far("0")
    assert state.depth_far == 0.0
    set_far("300")
    assert state.depth_far > 0.0
    doc.sliders["far"].emit("dragend")
    panel.update(doc)


def test_selection_depth_owner_projection_overrides_global_orthographic(selection_controls_module, monkeypatch):
    module, state = selection_controls_module
    lf_stub = sys.modules["lichtfeld"]
    monkeypatch.setattr(lf_stub, "is_orthographic", lambda: True, raising=False)
    monkeypatch.setattr(lf_stub.selection, "is_depth_filter_orthographic", lambda: False, raising=False)
    state.depth_enabled = True
    state.depth_near, state.depth_far = 0.5, 10.0
    _panel, model, _doc = _mounted_panel(module)
    assert _slider(model, "near")[0] == 0
    assert _slider(model, "far")[0] == 0


def test_selection_depth_crossing_clamp_preserves_opposite_bound_and_ignores_echo(selection_controls_module):
    module, state = selection_controls_module
    state.depth_enabled = True
    state.depth_ref_distance = 10.0
    state.depth_near, state.depth_far = 2.0, 15.0
    panel, model, doc = _mounted_panel(module)

    set_near = model.bound_binds["selection_depth_near_value"][1]
    doc.sliders["near"].emit("mousedown")
    set_near("950")
    assert state.depth_near == pytest.approx(14.99)
    assert state.depth_far == 15.0
    # Echo of the clamped tick must not perturb Near or Far.
    clamped_tick = _tick_for(module, panel, 14.99)
    set_near(clamped_tick)
    assert state.depth_near == pytest.approx(14.99)
    # Dragging back down moves Near immediately.
    set_near(_tick_for(module, panel, 5.0))
    assert state.depth_near == pytest.approx(5.0, abs=0.1)
    doc.sliders["near"].emit("dragend")

    state.depth_near, state.depth_far = 5.0, 15.0
    panel.update(doc)
    set_far = model.bound_binds["selection_depth_far_value"][1]
    doc.sliders["far"].emit("mousedown")
    set_far("100")
    assert state.depth_far == pytest.approx(5.01)
    assert state.depth_near == 5.0
    set_far(_tick_for(module, panel, 5.01))
    assert state.depth_far == pytest.approx(5.01)
    set_far(_tick_for(module, panel, 12.0))
    assert state.depth_far == pytest.approx(12.0, abs=0.2)
    doc.sliders["far"].emit("dragend")


def test_selection_depth_slider_press_always_ends(selection_controls_module):
    module, state = selection_controls_module
    panel, _model, doc = _mounted_panel(module)
    far = doc.sliders["far"]

    far.emit("mousedown", _InputEventStub(button=1))
    assert panel._slider_drag is None

    def leave_the_tool():
        state.active_tool = "builtin.translate"
        panel.update(doc)

    def disable_depth_mode():
        state.depth_enabled = False
        panel.update(doc)

    for release in (
        lambda: doc.body.emit("mouseup"),
        lambda: far.emit("mouseout", _InputEventStub(cancelled=True)),
        leave_the_tool,
        disable_depth_mode,
    ):
        state.active_tool = "builtin.select"
        state.depth_enabled = True
        panel.update(doc)
        far.emit("mousedown")
        far.emit("mouseout")
        doc.body.emit("mouseup", _InputEventStub(button=2))
        assert panel._slider_drag == "far"
        release()
        assert panel._slider_drag is None


def test_selection_depth_slider_echoes_do_not_change_a_typed_depth(selection_controls_module):
    module, state = selection_controls_module
    state.depth_enabled = True
    panel, model, doc = _mounted_panel(module)
    set_far = model.bound_binds["selection_depth_far_value"][1]

    model.bound_binds["selection_depth_far_str"][1]("123.45")
    doc.far.emit("change", _InputEventStub(linebreak=True))
    assert state.depth_far == 123.45

    calls = len(state.depth_calls)
    tick = _tick_for(module, panel, 123.45)
    for echo in ("0", "1000", tick):
        set_far(echo)
    for _ in range(4):
        panel.update(doc)
        set_far(tick)
    assert len(state.depth_calls) == calls
    assert state.depth_far == 123.45


def test_selection_depth_keyboard_arrows_step_smoothly(selection_controls_module):
    module, state = selection_controls_module
    f32 = lambda v: struct.unpack("f", struct.pack("f", float(v)))[0]
    lf_sel = sys.modules["lichtfeld"].selection
    orig_set = lf_sel.set_depth_filter_range
    lf_sel.set_depth_filter_range = lambda en, n, f, w=0.0: orig_set(en, f32(n), f32(f), f32(w))

    state.depth_enabled = True
    state.depth_ref_distance = 3.0
    state.depth_near = f32(0.25)
    state.depth_far = f32(3.0)
    panel, model, doc = _mounted_panel(module)
    set_far = model.bound_binds["selection_depth_far_value"][1]

    # Non-editing keys never defeat echo protection.
    doc.sliders["far"].emit("focus")
    published_tick = model.bound_binds["selection_depth_far_value"][0]()
    for non_edit_key in (1, 86, 87, 88, 89, 91, 93):
        doc.sliders["far"].emit("keydown", _InputEventStub(key_identifier=non_edit_key))
        set_far(published_tick)
        assert state.depth_far == pytest.approx(3.0, abs=1e-5)

    # Repeated Right and Left arrow steps advance strictly monotonically without stalling.
    prev = state.depth_far
    for _ in range(4):
        tick = int(model.bound_binds["selection_depth_far_value"][0]())
        doc.sliders["far"].emit("keydown", _InputEventStub(key_identifier=92))  # KI_RIGHT
        set_far(str(tick + 1))
        assert state.depth_far > prev
        prev = state.depth_far

    for _ in range(4):
        tick = int(model.bound_binds["selection_depth_far_value"][0]())
        doc.sliders["far"].emit("keydown", _InputEventStub(key_identifier=90))  # KI_LEFT
        set_far(str(tick - 1))
        assert state.depth_far < prev
        prev = state.depth_far


def test_selection_depth_text_leaves_an_untouched_or_scrolled_depth_alone(selection_controls_module):
    module, state = selection_controls_module
    state.depth_enabled = True
    state.depth_far = 6.12345
    panel, model, doc = _mounted_panel(module)

    doc.far.emit("focus")
    doc.far.emit("blur")
    assert state.depth_calls == []

    # Alt+scroll while the field has focus.
    doc.far.emit("focus")
    state.depth_far = 6.6
    panel.update(doc)
    assert model.bound_binds["selection_depth_far_str"][0]() == "6.60"
    doc.far.emit("blur")
    assert state.depth_calls == []


def test_selection_depth_typed_far_moves_near_instead_of_being_refused(selection_controls_module):
    module, state = selection_controls_module
    state.depth_near, state.depth_far = 47.0, 150.0
    _panel, model, doc = _mounted_panel(module)

    model.bound_binds["selection_depth_far_str"][1]("5")
    doc.far.emit("change", _InputEventStub(linebreak=True))
    assert state.depth_far == 5.0
    assert state.depth_near == pytest.approx(4.99)

    model.bound_binds["selection_depth_far_str"][1]("0.125")
    doc.far.emit("change", _InputEventStub(linebreak=True))
    assert model.bound_binds["selection_depth_far_str"][0]() == "0.125"


def test_selection_depth_reanchors_curve_on_scene_scale_change(selection_controls_module):
    module, state = selection_controls_module
    state.depth_enabled = True
    state.depth_ref_distance = 0.2
    state.depth_near, state.depth_far = 0.0, 0.25
    panel, _model, doc = _mounted_panel(module)
    assert panel._slider_curve.scale_max == pytest.approx(3.0)

    # Switching to an outdoor scene re-anchors the curve automatically.
    state.depth_ref_distance = 20.0
    state.depth_near, state.depth_far = 0.0, 25.0
    panel.update(doc)
    assert panel._slider_curve.scale_max == pytest.approx(300.0)


@pytest.mark.parametrize("ref_distance", [0.02, 0.06732, 0.6732, 3.1, 6.732, 15.4, 30.3])
def test_selection_depth_float32_readback_at_max_tick_never_jumps_on_release(selection_controls_module, ref_distance):
    module, state = selection_controls_module
    f32 = lambda v: struct.unpack("<f", struct.pack("<f", float(v)))[0]
    lf_sel = sys.modules["lichtfeld"].selection
    orig_set = lf_sel.set_depth_filter_range
    lf_sel.set_depth_filter_range = lambda en, n, f, w=0.0: orig_set(en, f32(n), f32(f), f32(w))

    state.depth_enabled = True
    state.depth_ref_distance = f32(ref_distance)
    state.depth_near, state.depth_far = 0.0, f32(ref_distance)
    panel, model, doc = _mounted_panel(module)
    initial_max = panel._slider_curve.scale_max
    assert 0.35 <= int(model.bound_binds["selection_depth_far_value"][0]()) / 1000.0 <= 0.50

    set_far = model.bound_binds["selection_depth_far_value"][1]
    # Tick 999 must stay <= scale_max and never expand the curve on release.
    doc.sliders["far"].emit("mousedown")
    set_far("999")
    depth_999 = state.depth_far
    assert depth_999 <= initial_max
    doc.sliders["far"].emit("dragend")
    panel.update(doc)
    assert panel._slider_curve.scale_max == initial_max

    # Tick 1000 must stay >= tick 999 and never jump on release.
    doc.sliders["far"].emit("mousedown")
    set_far("1000")
    assert state.depth_far >= depth_999
    doc.sliders["far"].emit("dragend")
    panel.update(doc)
    assert panel._slider_curve.scale_max == initial_max
    assert model.bound_binds["selection_depth_far_value"][0]() == "1000"


def test_selection_depth_crossing_clamp_protects_post_float32_tick(selection_controls_module):
    module, state = selection_controls_module
    f32 = lambda v: struct.unpack("<f", struct.pack("<f", float(v)))[0]
    lf_sel = sys.modules["lichtfeld"].selection
    orig_set = lf_sel.set_depth_filter_range
    lf_sel.set_depth_filter_range = lambda en, n, f, w=0.0: orig_set(en, f32(n), f32(f), f32(w))

    state.depth_enabled = True
    state.depth_ref_distance = 10.0
    state.depth_near, state.depth_far = 0.0, f32(4.060298919677734)
    panel, model, doc = _mounted_panel(module)

    set_near = model.bound_binds["selection_depth_near_value"][1]
    doc.sliders["near"].emit("mousedown")
    set_near("500")
    clamped_near = state.depth_near
    assert clamped_near == pytest.approx(state.depth_far - 0.01, abs=1e-5)
    # Refresh as the next frame does, then echo the published post-float32 tick.
    panel.update(doc)
    published_tick = model.bound_binds["selection_depth_near_value"][0]()
    set_near(published_tick)
    assert state.depth_near == clamped_near
    doc.sliders["near"].emit("dragend")


def test_selection_depth_macro_external_updates_dirty_slider_ticks(selection_controls_module):
    module, state = selection_controls_module
    state.depth_enabled = True
    state.depth_ref_distance = 0.02
    state.depth_near, state.depth_far = 0.0001, 0.0101
    panel, model, doc = _mounted_panel(module)
    tick_near_before = int(model.bound_binds["selection_depth_near_value"][0]())
    tick_far_before = int(model.bound_binds["selection_depth_far_value"][0]())

    model.handle.dirty_calls.clear()
    state.depth_near, state.depth_far = 0.0004, 0.0104
    reason = panel.update(doc)
    assert reason is not None
    assert "selection_depth_near_value" in model.handle.dirty_calls
    assert "selection_depth_far_value" in model.handle.dirty_calls
    assert int(model.bound_binds["selection_depth_near_value"][0]()) > tick_near_before
    assert int(model.bound_binds["selection_depth_far_value"][0]()) > tick_far_before


@pytest.mark.parametrize(("ref_distance", "drag_tick"), [(7.39, 500), (10.0, 914), (8.544091, 999)])
def test_selection_depth_ordinary_drag_echo_never_perturbs_rounded_depth(
    selection_controls_module, ref_distance, drag_tick
):
    module, state = selection_controls_module
    f32 = lambda v: struct.unpack("<f", struct.pack("<f", float(v)))[0]
    lf_sel = sys.modules["lichtfeld"].selection
    orig_set = lf_sel.set_depth_filter_range
    lf_sel.set_depth_filter_range = lambda en, n, f, w=0.0: orig_set(en, f32(n), f32(f), f32(w))

    state.depth_enabled = True
    state.depth_ref_distance = f32(ref_distance)
    state.depth_near, state.depth_far = 0.0, f32(ref_distance)
    panel, model, doc = _mounted_panel(module)

    set_far = model.bound_binds["selection_depth_far_value"][1]
    doc.sliders["far"].emit("mousedown")
    set_far(str(drag_tick))
    applied_far = state.depth_far
    panel.update(doc)
    published_tick = model.bound_binds["selection_depth_far_value"][0]()
    set_far(published_tick)
    assert state.depth_far == applied_far
    doc.sliders["far"].emit("dragend")


def test_selection_depth_macro_left_arrow_never_increases_near(selection_controls_module):
    module, state = selection_controls_module
    state.depth_enabled = True
    state.depth_ref_distance = 0.02
    state.depth_near, state.depth_far = 0.0009, 0.02
    panel, model, doc = _mounted_panel(module)

    set_near = model.bound_binds["selection_depth_near_value"][1]
    doc.sliders["near"].emit("focus")
    tick = int(model.bound_binds["selection_depth_near_value"][0]())
    doc.sliders["near"].emit("keydown", _InputEventStub(key_identifier=90))  # KI_LEFT
    set_near(str(tick - 1))
    assert state.depth_near < 0.0009
    assert state.depth_near == 0.0


@pytest.mark.parametrize(
    ("ref_distance", "orthographic", "key", "initial_near", "initial_far", "key_id"),
    [
        (40.0, False, "far", 0.0, 600.05, 92),      # KI_RIGHT past scale_max=600
        (10.0, False, "far", 0.0, 150.01, 92),      # KI_RIGHT past scale_max=150
        (40.0, True, "near", -600.05, 10.0, 90),    # KI_LEFT past -scale_max=-600
    ],
)
def test_selection_depth_boundary_arrows_never_move_backwards(
    selection_controls_module, monkeypatch, ref_distance, orthographic, key, initial_near, initial_far, key_id
):
    module, state = selection_controls_module
    f32 = lambda v: struct.unpack("<f", struct.pack("<f", float(v)))[0]
    lf_stub = sys.modules["lichtfeld"]
    monkeypatch.setattr(lf_stub.selection, "is_depth_filter_orthographic", lambda: orthographic, raising=False)
    orig_set = lf_stub.selection.set_depth_filter_range
    lf_stub.selection.set_depth_filter_range = lambda en, n, f, w=0.0: orig_set(en, f32(n), f32(f), f32(w))

    state.depth_enabled = True
    state.depth_ref_distance = f32(ref_distance)
    state.depth_near, state.depth_far = f32(initial_near), f32(initial_far)
    panel, model, doc = _mounted_panel(module)

    binding = f"selection_depth_{key}_value"
    setter = model.bound_binds[binding][1]
    tick = model.bound_binds[binding][0]()
    doc.sliders[key].emit("focus")
    doc.sliders[key].emit("keydown", _InputEventStub(key_identifier=key_id))
    setter(tick)
    if key == "far":
        assert state.depth_far == f32(initial_far)
    else:
        assert state.depth_near == f32(initial_near)


def test_selection_depth_shortcut_and_toolbar_enable_produce_identical_macro_curve(selection_controls_module):
    module, state = selection_controls_module
    state.depth_ref_distance = 0.15
    state.depth_enabled = False
    state.depth_near, state.depth_far = 0.0, 6.0  # Placeholder disabled default
    panel, _model, doc = _mounted_panel(module)

    # Simulate native keyboard shortcut enabling Depth Mode with focus-aware Far (0.19 m).
    state.depth_enabled = True
    state.depth_near, state.depth_far = 0.0, 0.19
    panel.update(doc)
    shortcut_curve = panel._slider_curve

    # Compare against toolbar activation from the exact same starting state.
    state.depth_enabled = False
    state.depth_near, state.depth_far = 0.0, 6.0
    panel2, model2, doc2 = _mounted_panel(module)
    lf_sel = sys.modules["lichtfeld"].selection

    def enable_like_native(enabled):
        state.depth_enabled = bool(enabled)
        if enabled:
            state.depth_near, state.depth_far = 0.0, 0.19

    lf_sel.set_depth_filter_enabled = enable_like_native
    model2.bound_events["selection_action"](None, None, ["toggle_depth"])
    panel2.update(doc2)
    toolbar_curve = panel2._slider_curve

    assert shortcut_curve == toolbar_curve
    assert shortcut_curve.scale_max == pytest.approx(2.25)
