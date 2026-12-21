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
    assert model.bound_funcs["selection_depth_near_slider_min"]() == "0.000"
    assert model.bound_funcs["selection_depth_near_slider_max"]() == "7.490"
    assert model.bound_funcs["selection_depth_far_slider_min"]() == "0.260"
    assert model.bound_funcs["selection_depth_far_slider_max"]() == "27.500"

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
    assert model.bound_funcs["selection_depth_far_slider_max"]() == "26.000"


def test_selection_depth_toggle_and_sliders_use_selection_api(selection_controls_module):
    module, state = selection_controls_module
    panel = module.SelectionControlsController()
    model = _DataModelStub()

    panel.bind_model(model)
    panel.update(_DocumentStub())

    model.bound_events["selection_action"](None, None, ["toggle_depth"])
    assert state.depth_calls[-1] == (True, 0.25, 7.5, 1.35)

    model.bound_binds["selection_depth_near_value"][1]("1.5")
    assert state.depth_calls[-1] == (True, 1.5, 7.5, 1.35)

    model.bound_binds["selection_depth_far_value"][1]("2.0")
    assert state.depth_calls[-1] == (True, 1.5, 2.0, 1.35)


def test_selection_depth_panel_keeps_the_whole_viewport_range(selection_controls_module):
    module, state = selection_controls_module
    state.depth_width = 0.0
    panel = module.SelectionControlsController()
    model = _DataModelStub()

    panel.bind_model(model)
    panel.update(_DocumentStub())

    # 0 is the range across the whole viewport; the panel never narrows it to a box.
    model.bound_events["selection_action"](None, None, ["toggle_depth"])
    assert state.depth_calls[-1] == (True, 0.25, 7.5, 0.0)
    model.bound_binds["selection_depth_far_value"][1]("3.0")
    assert state.depth_calls[-1] == (True, 0.25, 3.0, 0.0)

    # A negative or unreadable width from the API is the whole viewport as well.
    state.depth_width = -4.0
    panel.update(_DocumentStub())
    model.bound_binds["selection_depth_far_value"][1]("4.0")
    assert state.depth_calls[-1] == (True, 0.25, 4.0, 0.0)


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
    panel = module.SelectionControlsController()
    model = _DataModelStub()

    panel.bind_model(model)
    panel.update(_DocumentStub())

    model.bound_events["selection_action"](None, None, ["toggle_depth"])
    assert panel_calls[-1] == (True, 0.25, 7.5)
    assert state.depth_calls == []


def test_selection_depth_near_is_signed_only_in_orthographic(selection_controls_module, monkeypatch):
    module, state = selection_controls_module
    lf_stub = sys.modules["lichtfeld"]
    orthographic = {"value": False}
    monkeypatch.setattr(lf_stub, "is_orthographic", lambda: orthographic["value"], raising=False)
    panel = module.SelectionControlsController()
    model = _DataModelStub()

    panel.bind_model(model)
    panel.update(_DocumentStub())

    # Perspective depth starts at the eye.
    assert model.bound_funcs["selection_depth_near_slider_min"]() == "0.000"
    panel._mark_depth_user_edit("near")
    model.bound_binds["selection_depth_near_value"][1]("-2.0")
    assert state.depth_calls[-1][1] == 0.0

    # An orthographic view also shows what lies behind the camera position.
    orthographic["value"] = True
    state.depth_near = -2.0
    panel.update(_DocumentStub())
    assert float(model.bound_binds["selection_depth_near_str"][0]()) == -2.0
    assert float(model.bound_funcs["selection_depth_near_slider_min"]()) < 0.0
    panel._mark_depth_user_edit("near")
    model.bound_binds["selection_depth_near_value"][1]("-3.5")
    assert state.depth_calls[-1][1] == -3.5
    assert state.depth_calls[-1][2] == 7.5


def test_selection_depth_user_edit_mark_expires(selection_controls_module, monkeypatch):
    module, state = selection_controls_module
    panel = module.SelectionControlsController()
    model = _DataModelStub()

    panel.bind_model(model)
    panel.update(_DocumentStub())
    panel._depth_echo_holdoff = 1
    panel._mark_depth_user_edit("near")
    marked_at = module.time.monotonic()
    monkeypatch.setattr(
        module.time,
        "monotonic",
        lambda: marked_at + module._DEPTH_USER_EDIT_MARK_TTL + 0.01,
    )

    model.bound_binds["selection_depth_near_value"][1]("1.5")

    assert state.depth_calls == []
    assert "near" not in panel._depth_user_edit_pending


def test_selection_depth_text_fields_commit_like_panel_inputs(selection_controls_module):
    module, state = selection_controls_module
    panel = module.SelectionControlsController()
    model = _DataModelStub()
    doc = _DocumentStub()

    state.depth_enabled = True
    panel.bind_model(model)
    panel.mount(doc)
    panel.update(doc)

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


def test_selection_depth_text_escape_reverts_pending_edit(selection_controls_module):
    module, state = selection_controls_module
    panel = module.SelectionControlsController()
    model = _DataModelStub()
    doc = _DocumentStub()

    panel.bind_model(model)
    panel.mount(doc)
    panel.update(doc)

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
    panel = module.SelectionControlsController()
    model = _DataModelStub()
    doc = _DocumentStub()

    panel.bind_model(model)
    panel.mount(doc)
    panel.update(doc)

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
        float(model.bound_funcs[f"selection_depth_{key}_slider_{part}"]()) for part in ("min", "max", "step")
    )


@pytest.mark.parametrize("near,far", [(0.0, 0.1), (0.25, 7.5), (47.0, 150.0), (0.0, 1000.0)])
def test_selection_depth_sliders_fit_the_scale_of_the_range(selection_controls_module, near, far):
    module, state = selection_controls_module
    state.depth_near, state.depth_far = near, far
    _panel, model, _doc = _mounted_panel(module)

    near_min, near_max, _step = _slider(model, "near")
    far_min, far_max, step = _slider(model, "far")

    # The whole way to the eye and to the other plane is reachable in one drag, at any scale.
    assert near_min == 0.0
    assert near_max == pytest.approx(far - 0.01, abs=1e-3)
    assert far_min == pytest.approx(near + 0.01, abs=1e-3)
    assert far < far_max <= max(10.0 * far, 1.0) or far == far_max == 1000.0
    assert step <= max(0.02 * far, 0.001)


# Catches the thumb running away from the pointer because the range recentered under it.
def test_selection_depth_slider_range_holds_still_during_a_drag(selection_controls_module):
    module, state = selection_controls_module
    state.depth_enabled = True
    panel, model, doc = _mounted_panel(module)
    set_far = model.bound_binds["selection_depth_far_value"][1]
    pressed_range = _slider(model, "far")

    doc.sliders["far"].emit("mousedown")
    for value in ("9.01", "15.01", "27.5"):
        set_far(value)
        panel.update(doc)
        assert _slider(model, "far") == pressed_range
    assert state.depth_far == pytest.approx(27.5)

    doc.sliders["far"].emit("dragend")
    panel.update(doc)
    assert _slider(model, "far")[1] > 27.5


# Catches ranges that stay frozen because the press never ended for the controller.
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


# Catches RmlUi's rounded or clamped copy of a typed depth being written back over it.
def test_selection_depth_slider_echoes_do_not_change_a_typed_depth(selection_controls_module):
    module, state = selection_controls_module
    state.depth_enabled = True
    panel, model, doc = _mounted_panel(module)
    set_far = model.bound_binds["selection_depth_far_value"][1]
    old_max = _slider(model, "far")[1]

    model.bound_binds["selection_depth_far_str"][1]("123.4")
    doc.far.emit("change", _InputEventStub(linebreak=True))
    assert state.depth_far == 123.4

    calls = len(state.depth_calls)
    low, _high, step = _slider(model, "far")
    rounded = low + round((123.4 - low) / step) * step
    for echo in (old_max, low, rounded):
        set_far(str(echo))
    for _ in range(4):
        panel.update(doc)
        set_far(str(rounded))
    assert len(state.depth_calls) == calls
    assert state.depth_far == 123.4


# RmlUi snaps in float32: 0.75 on a 0.1 grid comes back a hair more than half a step away.
@pytest.mark.parametrize("typed", [True, False])
def test_selection_depth_survives_the_float32_slider_echo(selection_controls_module, typed):
    module, state = selection_controls_module
    state.depth_far = 30.0
    if not typed:
        state.depth_near = 0.75
    panel, model, doc = _mounted_panel(module)
    if typed:
        model.bound_binds["selection_depth_near_str"][1]("0.75")
        doc.near.emit("change", _InputEventStub(linebreak=True))
    assert _slider(model, "near")[2] == 0.1

    set_near = model.bound_binds["selection_depth_near_value"][1]
    for _ in range(5):
        set_near("0.800000011920929")
        panel.update(doc)
    assert state.depth_near == 0.75

    # Non-editing keys (including keys horizontal RmlUi sliders ignore) must not defeat echo protection.
    doc.sliders["near"].emit("focus")
    for non_edit_key in (1, 86, 87, 88, 89, 91, 93):
        doc.sliders["near"].emit("keydown", _InputEventStub(key_identifier=non_edit_key))
        set_near("0.800000011920929")
        assert state.depth_near == 0.75

    # Horizontal arrow keys move cleanly one grid step at a time from a typed value.
    doc.sliders["near"].emit("keydown", _InputEventStub(key_identifier=90))  # KI_LEFT
    set_near("0.699999988079071")
    assert state.depth_near == pytest.approx(0.7)

    doc.sliders["near"].emit("keydown", _InputEventStub(key_identifier=92))  # KI_RIGHT
    set_near("0.800000011920929")
    assert state.depth_near == pytest.approx(0.8)


def test_selection_depth_far_slider_arrow_moves_across_offset_grid(selection_controls_module):
    module, state = selection_controls_module
    f32 = lambda v: struct.unpack("f", struct.pack("f", float(v)))[0]
    lf_sel = sys.modules["lichtfeld"].selection
    orig_set = lf_sel.set_depth_filter_range

    def _set_f32(enabled, near, far, width=0.0):
        orig_set(enabled, f32(near), f32(far), f32(width))

    lf_sel.set_depth_filter_range = _set_f32

    state.depth_enabled = True
    state.depth_near = f32(0.24)
    state.depth_far = f32(7.5)
    _panel, model, doc = _mounted_panel(module)
    set_far = model.bound_binds["selection_depth_far_value"][1]
    assert _slider(model, "far")[0] == pytest.approx(0.25)
    assert _slider(model, "far")[2] == 0.1

    # On a 0.25-based 0.1 grid with native float32 readback, repeated Left and Right steps
    # must advance one grid tick at a time without stalling or skipping.
    doc.sliders["far"].emit("focus")
    for raw, expected in (
        ("7.450000286102295", 7.4),
        ("7.350000381469727", 7.3),
        ("7.25", 7.2),
    ):
        doc.sliders["far"].emit("keydown", _InputEventStub(key_identifier=90))  # KI_LEFT
        set_far(raw)
        assert state.depth_far == pytest.approx(expected, abs=1e-5)

    state.depth_far = f32(7.5)
    for raw, expected in (
        ("7.650000095367432", 7.6),
        ("7.75", 7.7),
        ("7.849999904632568", 7.8),
        ("7.949999809265137", 7.9),
        ("8.050000190734863", 8.0),
    ):
        doc.sliders["far"].emit("keydown", _InputEventStub(key_identifier=92))  # KI_RIGHT
        set_far(raw)
        assert state.depth_far == pytest.approx(expected, abs=1e-5)

    # High-depth narrow span (step=0.002, grid_pos ~500k) must still move one tick per arrow press.
    state.depth_near = f32(999.241)
    state.depth_far = f32(999.5)
    _panel.update(doc)
    assert _slider(model, "far")[2] == pytest.approx(0.002)
    for expected in (999.498, 999.496):
        doc.sliders["far"].emit("keydown", _InputEventStub(key_identifier=90))  # KI_LEFT
        set_far(str(f32(expected)))
        assert state.depth_far == pytest.approx(expected, abs=1e-4)

    state.depth_far = f32(999.5)
    for expected in (999.502, 999.504):
        doc.sliders["far"].emit("keydown", _InputEventStub(key_identifier=92))  # KI_RIGHT
        set_far(str(f32(expected)))
        assert state.depth_far == pytest.approx(expected, abs=1e-4)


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
