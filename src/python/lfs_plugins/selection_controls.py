# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Selection controls controller for the viewport selection overlay."""

import math
import struct
import time
from typing import NamedTuple

import lichtfeld as lf

from . import rml_widgets as w
from .ui import RuntimeState

try:
    from .ui import native_value as _native_store_value
except Exception:
    def _native_store_value(_field, fallback):
        return fallback


_SELECTION_TOOL_ID = "builtin.select"
_DEPTH_MIN = 0.0
_DEPTH_MAX = 1000.0
_DEPTH_GAP = 0.01
_DEPTH_SLIDER_MIN_STEP = 0.001
_DEPTH_SLIDER_TICKS = 1000
_DEPTH_SLIDER_ARROW_TICKS = 10
_DEPTH_SLIDER_ECHO_UPDATES = 2
_DEPTH_SLIDER_KNEE_RATIO = 0.15
_DEPTH_SLIDER_MAX_RATIO = 15.0
_DEPTH_SLIDER_MIN_KNEE = 0.001
_DEPTH_SLIDER_MAX_KNEE = 150.0
_DEPTH_SLIDER_MIN_SPAN = 0.25
_DEFAULT_DEPTH_REF_DISTANCE = 8.544091
_DEPTH_USER_EDIT_MARK_TTL = 0.75
# The installed RmlUi horizontal slider (WidgetSlider.cpp) handles only Left and Right.
_SLIDER_KEY_DIRECTIONS = {
    90: -1,  # KI_LEFT
    92: 1,   # KI_RIGHT
}
_DEFAULT_DEPTH_NEAR = 0.0
_DEFAULT_DEPTH_FAR = 6.0
_MISSING = object()


def _ui_label(key: str, fallback: str) -> str:
    tr = getattr(lf.ui, "tr", None)
    if not callable(tr):
        return fallback
    try:
        value = tr(key)
    except Exception:
        return fallback
    if value and value != key:
        return value
    return fallback


def _parse_float(value, fallback):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(parsed):
        return fallback
    return parsed


def _clamp(value, lower, upper):
    return min(max(value, lower), upper)


def _depth_near_floor():
    # Perspective depth starts at the eye. An orthographic view also shows what lies
    # behind the camera position, so its near distance may be negative. Prefer the
    # effective depth-filter owner projection (e.g. a perspective GT comparison camera
    # while global orthographic mode is enabled).
    selection = getattr(lf, "selection", None)
    owner_ortho = getattr(selection, "is_depth_filter_orthographic", None) if selection is not None else None
    if callable(owner_ortho):
        try:
            return -_DEPTH_MAX if bool(owner_ortho()) else _DEPTH_MIN
        except Exception:
            pass
    is_orthographic = getattr(lf, "is_orthographic", None)
    try:
        orthographic = callable(is_orthographic) and bool(is_orthographic())
    except Exception:
        orthographic = False
    return -_DEPTH_MAX if orthographic else _DEPTH_MIN


def _depth_reference_distance():
    selection = getattr(lf, "selection", None)
    getter = getattr(selection, "get_depth_filter_reference_distance", None) if selection is not None else None
    if callable(getter):
        try:
            value = _parse_float(getter(), _DEFAULT_DEPTH_REF_DISTANCE)
            if value > 1e-4:
                return _clamp(value, 0.02, 500.0)
        except Exception:
            pass
    return _DEFAULT_DEPTH_REF_DISTANCE


class _SliderCurve(NamedTuple):
    low_tick: int
    high_tick: int
    step_tick: int
    knee: float
    scale_max: float
    signed: bool


def _quantize_f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _nice_scale_ceiling(value):
    """Round an out-of-range track ceiling up to two clean significant digits."""
    target = _clamp(float(value), _DEPTH_SLIDER_MIN_SPAN, _DEPTH_MAX)
    exponent = math.floor(math.log10(target))
    step = 10.0 ** (exponent - 1.0)
    rounded = math.ceil(target / step - 1e-9) * step
    return min(_quantize_f32(round(rounded, 6)), _DEPTH_MAX)


def _build_slider_curve(ref_distance, *, signed, required_max=0.0, existing_max=None):
    """Fixed-track smooth nonlinear curve anchored to the scene's reference distance."""
    safe_ref = _clamp(_parse_float(ref_distance, _DEFAULT_DEPTH_REF_DISTANCE), 0.02, 500.0)
    knee = _clamp(safe_ref * _DEPTH_SLIDER_KNEE_RATIO, _DEPTH_SLIDER_MIN_KNEE, _DEPTH_SLIDER_MAX_KNEE)
    base_max = _quantize_f32(_clamp(safe_ref * _DEPTH_SLIDER_MAX_RATIO, _DEPTH_SLIDER_MIN_SPAN, _DEPTH_MAX))
    scale_max = max(base_max, existing_max) if existing_max is not None else base_max
    overflow_tol = max(1e-4, scale_max * 1e-4)
    if required_max > scale_max + overflow_tol:
        scale_max = max(scale_max, _nice_scale_ceiling(required_max * 1.15))
    scale_max = min(_quantize_f32(scale_max), _DEPTH_MAX)
    low_tick = -_DEPTH_SLIDER_TICKS if signed else 0
    return _SliderCurve(low_tick, _DEPTH_SLIDER_TICKS, 1, knee, scale_max, signed)


def _tick_to_depth(tick, curve):
    t = _clamp(float(tick), float(curve.low_tick), float(curve.high_tick))
    if t == 0.0:
        return 0.0
    if t >= float(curve.high_tick):
        return curve.scale_max
    if curve.signed and t <= float(curve.low_tick):
        return -curve.scale_max
    u = t / float(_DEPTH_SLIDER_TICKS)
    if curve.signed:
        return curve.knee * math.sinh(u * math.asinh(curve.scale_max / curve.knee))
    return curve.knee * math.expm1(u * math.log1p(curve.scale_max / curve.knee))


def _depth_to_tick(depth, curve):
    value = float(depth)
    if curve.signed:
        if value >= curve.scale_max:
            return curve.high_tick
        if value <= -curve.scale_max:
            return curve.low_tick
        u = math.asinh(value / curve.knee) / math.asinh(curve.scale_max / curve.knee)
        return int(round(_clamp(u, -1.0, 1.0) * _DEPTH_SLIDER_TICKS))
    if value <= 0.0:
        return 0
    if value >= curve.scale_max:
        return curve.high_tick
    u = math.log1p(value / curve.knee) / math.log1p(curve.scale_max / curve.knee)
    return int(round(_clamp(u, 0.0, 1.0) * _DEPTH_SLIDER_TICKS))


def _round_drag_depth(depth, tick, curve):
    if tick == 0:
        return 0.0
    if tick >= curve.high_tick:
        return curve.scale_max
    if curve.signed and tick <= curve.low_tick:
        return -curve.scale_max
    abs_d = abs(depth)
    if abs_d < 1.0:
        rounded = round(depth, 3)
    elif abs_d < 10.0:
        rounded = round(depth, 2)
    elif abs_d < 100.0:
        rounded = round(depth, 1)
    else:
        rounded = round(depth, 0)
    low_bound = -curve.scale_max if curve.signed else 0.0
    return _clamp(rounded, low_bound, curve.scale_max)


def _format_depth(depth):
    text = f"{depth:.3f}"
    return text if abs(depth) < 10.0 and not text.endswith("0") else f"{depth:.2f}"


def _execute_stage(stage):
    result = stage.execute()
    result_get = getattr(result, "get", None)
    if result_get is None:
        return _ui_label("selection.operation_failed_generic", "Operation failed.")
    if bool(result_get("ok", False)):
        return None
    error = str(result_get("error", "") or "").strip()
    return error or "Operation failed."


class SelectionControlsController:
    _DIRTY_FIELDS = (
        "selection_depth_mode_active",
        "selection_has_scene",
        "selection_has_selection",
        "selection_can_delete",
        "selection_can_undo",
        "selection_can_redo",
        "selection_depth_near_str",
        "selection_depth_near_value",
        "selection_depth_near_slider_min",
        "selection_depth_near_slider_max",
        "selection_depth_near_slider_step",
        "selection_depth_far_str",
        "selection_depth_far_value",
        "selection_depth_far_slider_min",
        "selection_depth_far_slider_max",
        "selection_depth_far_slider_step",
        "selection_depth_toggle_label",
        "selection_delete_label",
        "selection_undo_label",
        "selection_redo_label",
        "selection_invert_label",
        "selection_select_all_label",
        "selection_unselect_label",
    )

    def __init__(self):
        self._handle = None
        self._visible = False
        self._active_tool = ""
        self._active_mode = ""
        self._has_scene = False
        self._has_selection = False
        self._can_undo = False
        self._can_redo = False
        self._depth_enabled = False
        self._depth_near = _DEFAULT_DEPTH_NEAR
        self._depth_far = _DEFAULT_DEPTH_FAR
        self._depth_near_floor = _DEPTH_MIN
        self._depth_ref_distance = _DEFAULT_DEPTH_REF_DISTANCE
        # 0: the range spans the whole viewport, which is all this panel sets up. A
        # positive value is a finite box an API caller asked for; range edits keep it.
        self._depth_box_half_width = 0.0
        self._last_state_key = None
        self._last_state_items = None
        self._depth_echo_holdoff = 0
        self._depth_user_edit_pending = {}
        self._depth_text_bufs = {
            "selection_depth_near_str": None,
            "selection_depth_far_str": None,
        }
        self._typed_depth_text = set()
        self._slider_drag = None
        self._slider_keyboard_edit = {}
        self._drag_echo_ticks = {}
        self._sliders_follow_text = False
        self._slider_ref_distance = None
        self._slider_scale_max = None
        self._slider_curve = self._current_slider_curve()
        self._previous_slider_curve = self._slider_curve
        self._slider_settle = 0
        self._escape_revert = w.EscapeRevertController()

    def bind_model(self, model):
        model.bind_func("selection_depth_mode_active", lambda: self._depth_enabled)
        model.bind_func("selection_has_scene", lambda: self._has_scene)
        model.bind_func("selection_has_selection", lambda: self._has_selection)
        model.bind_func("selection_can_delete", lambda: self._has_selection)
        model.bind_func("selection_can_undo", lambda: self._can_undo)
        model.bind_func("selection_can_redo", lambda: self._can_redo)
        model.bind_func(
            "selection_depth_toggle_label",
            lambda: _ui_label("toolbar.depth_mode_disable", "Disable Depth Mode")
            if self._depth_enabled
            else _ui_label("toolbar.depth_mode_enable", "Enable Depth Mode"),
        )
        model.bind_func("selection_delete_label", lambda: _ui_label("toolbar.delete_selection", "Delete Selection"))
        model.bind_func("selection_undo_label", lambda: _ui_label("toolbar.undo", "Undo"))
        model.bind_func("selection_redo_label", lambda: _ui_label("toolbar.redo", "Redo"))
        model.bind_func("selection_invert_label", lambda: _ui_label("toolbar.invert_selection", "Invert Selection"))
        model.bind_func("selection_select_all_label", lambda: _ui_label("toolbar.select_all", "Select All"))
        model.bind_func("selection_unselect_label", lambda: _ui_label("toolbar.unselect", "Unselect"))

        model.bind(
            "selection_depth_near_str",
            lambda: self._depth_text_value("selection_depth_near_str"),
            lambda value: self._set_depth_text_value("selection_depth_near_str", value),
        )
        model.bind(
            "selection_depth_near_value",
            lambda: str(_depth_to_tick(self._depth_near, self._slider_curve)),
            lambda value: self._set_depth_from_slider("near", value),
        )
        model.bind_func("selection_depth_near_slider_min", lambda: str(self._slider_curve.low_tick))
        model.bind_func("selection_depth_near_slider_max", lambda: str(self._slider_curve.high_tick))
        model.bind_func("selection_depth_near_slider_step", lambda: str(self._slider_curve.step_tick))
        model.bind(
            "selection_depth_far_str",
            lambda: self._depth_text_value("selection_depth_far_str"),
            lambda value: self._set_depth_text_value("selection_depth_far_str", value),
        )
        model.bind(
            "selection_depth_far_value",
            lambda: str(_depth_to_tick(self._depth_far, self._slider_curve)),
            lambda value: self._set_depth_from_slider("far", value),
        )
        model.bind_func("selection_depth_far_slider_min", lambda: str(self._slider_curve.low_tick))
        model.bind_func("selection_depth_far_slider_max", lambda: str(self._slider_curve.high_tick))
        model.bind_func("selection_depth_far_slider_step", lambda: str(self._slider_curve.step_tick))
        model.bind_event("selection_action", self._on_action)

        self._handle = model.get_handle()

    def mount(self, doc):
        self._visible = False
        self._last_state_key = None
        self._last_state_items = None

        wrap = doc.get_element_by_id("selection-block")
        if wrap:
            wrap.set_class("hidden", True)

        self._mount_depth_text_input(doc, "selection-depth-near", "selection_depth_near_str")
        self._mount_depth_text_input(doc, "selection-depth-far", "selection_depth_far_str")
        for element_id, key in (
            ("selection-depth-near-slider", "near"),
            ("selection-depth-far-slider", "far"),
        ):
            slider = doc.get_element_by_id(element_id)
            if slider is not None:
                slider.add_event_listener("mousedown", lambda event, k=key: self._on_slider_mousedown(k, event))
                slider.add_event_listener("dragend", lambda _event: self.end_slider_drag())
                slider.add_event_listener("mouseout", self._on_slider_mouseout)
                slider.add_event_listener("focus", lambda _event, k=key: self._on_slider_focus(k))
                slider.add_event_listener("keydown", lambda event, k=key: self._on_slider_keydown(k, event))
        body = doc.get_element_by_id("overlay-body")
        if body is not None:
            body.add_event_listener("mouseup", self._on_mouseup)

    def update(self, doc):
        dirty = False
        dirty_reasons = []
        self._active_tool = self._get_active_tool()
        visible = self._active_tool == _SELECTION_TOOL_ID
        wrap = doc.get_element_by_id("selection-block")
        if wrap:
            wrap.set_class("hidden", not visible)

        if visible != self._visible:
            self._visible = visible
            dirty = True
            dirty_reasons.append("visibility")

        if not visible:
            self.end_slider_drag()
            self._slider_ref_distance = None
            self._slider_scale_max = None
            self._last_state_key = None
            self._last_state_items = None
            return ",".join(dirty_reasons) if dirty else None

        previous_depth = (self._depth_near, self._depth_far)
        was_depth_enabled = self._depth_enabled
        self._refresh_state()
        # RmlUi range inputs echo stale values when attributes update in the same frame.
        if (self._depth_near, self._depth_far) != previous_depth:
            self._depth_echo_holdoff = 2
        else:
            self._depth_echo_holdoff = max(0, self._depth_echo_holdoff - 1)
        self._refresh_slider_curve(
            force_fit=self._last_state_key is None or (self._depth_enabled and not was_depth_enabled)
        )
        if self._slider_settle:
            self._slider_settle -= 1
            if not self._slider_settle:
                # A thumb clamped to its old range while the attributes changed catches up here.
                self._dirty_sliders()
                dirty = True
                dirty_reasons.append("slider_settle")
        self._sync_depth_text_bufs()
        state_items = self._state_items()
        state_key = self._state_key(state_items)
        if state_key != self._last_state_key:
            changed_fields = self._changed_state_fields(state_items)
            self._last_state_key = state_key
            self._last_state_items = state_items
            self._dirty_changed_fields(changed_fields)
            dirty = True
            dirty_reasons.append(f"state:{'+'.join(changed_fields)}")
        return ",".join(dirty_reasons) if dirty else None

    def unmount(self):
        self._handle = None
        self._visible = False
        self._last_state_key = None
        self._last_state_items = None
        self._depth_echo_holdoff = 0
        self._depth_user_edit_pending.clear()
        self._typed_depth_text.clear()
        self._slider_keyboard_edit.clear()
        self._drag_echo_ticks.clear()
        self.end_slider_drag()
        self._slider_ref_distance = None
        self._slider_scale_max = None
        self._escape_revert.clear()

    def _get_active_tool(self):
        value = _native_store_value("active_tool", _MISSING)
        if value is not _MISSING:
            return value or ""
        getter = getattr(lf.ui, "get_active_tool", None)
        if not callable(getter):
            return ""
        try:
            return getter() or ""
        except Exception:
            return ""

    def _get_active_mode(self):
        value = _native_store_value("active_submode", _MISSING)
        if value is not _MISSING:
            return value or ""
        getter = getattr(lf.ui, "get_active_submode", None)
        if not callable(getter):
            return ""
        try:
            return getter() or ""
        except Exception:
            return ""

    def _refresh_state(self):
        self._active_mode = self._get_active_mode()
        self._has_scene = self._scene_available()
        self._has_selection = self._scene_has_selection()
        self._can_undo = self._undo_available()
        self._can_redo = self._redo_available()
        self._refresh_depth_state()

    def _refresh_depth_state(self):
        try:
            enabled, near, far, width = lf.selection.get_depth_filter_range()
        except Exception:
            enabled = self._depth_enabled
            near = self._depth_near
            far = self._depth_far
            width = self._depth_box_half_width

        was_enabled = self._depth_enabled
        self._depth_enabled = bool(enabled)
        if was_enabled and not self._depth_enabled:
            self.end_slider_drag()
            self._slider_keyboard_edit.clear()
            self._drag_echo_ticks.clear()
            self._slider_ref_distance = None
            self._slider_scale_max = None
        self._depth_near_floor = _depth_near_floor()
        self._depth_ref_distance = _depth_reference_distance()
        self._depth_near = _clamp(
            _parse_float(near, _DEFAULT_DEPTH_NEAR), self._depth_near_floor, _DEPTH_MAX - _DEPTH_GAP
        )
        self._depth_far = _clamp(
            _parse_float(far, _DEFAULT_DEPTH_FAR),
            self._depth_near + _DEPTH_GAP,
            _DEPTH_MAX,
        )
        self._depth_box_half_width = max(_parse_float(width, 0.0), 0.0)

    def _state_items(self):
        return (
            ("language_generation", RuntimeState.language_generation.value),
            ("active_tool", self._active_tool),
            ("active_mode", self._active_mode),
            ("has_scene", self._has_scene),
            ("has_selection", self._has_selection),
            ("can_undo", self._can_undo),
            ("can_redo", self._can_redo),
            ("depth_enabled", self._depth_enabled),
            ("depth_near", (_depth_to_tick(self._depth_near, self._slider_curve), _format_depth(self._depth_near))),
            ("depth_far", (_depth_to_tick(self._depth_far, self._slider_curve), _format_depth(self._depth_far))),
            ("slider_curve", self._slider_curve),
        )

    def _state_key(self, state_items=None):
        if state_items is None:
            state_items = self._state_items()
        return tuple(value for _name, value in state_items)

    def _changed_state_fields(self, state_items):
        if self._last_state_items is None:
            return ["initial"]
        previous = dict(self._last_state_items)
        return [name for name, value in state_items if previous.get(name) != value]

    def _current_slider_curve(self, *, force_fit=False):
        """Both sliders share one fixed smooth symlog curve anchored to scene scale."""
        signed = self._depth_near_floor < 0.0
        ref = self._depth_ref_distance
        ref_changed = (
            self._slider_ref_distance is None
            or abs(ref - self._slider_ref_distance) > max(1e-3, 0.05 * self._slider_ref_distance)
        )
        required_max = max(abs(self._depth_near), abs(self._depth_far)) if self._depth_enabled else 0.0
        existing_max = None if (force_fit or ref_changed) else self._slider_scale_max
        curve = _build_slider_curve(
            ref,
            signed=signed,
            required_max=required_max,
            existing_max=existing_max,
        )
        self._slider_ref_distance = ref
        self._slider_scale_max = curve.scale_max
        return curve

    def _refresh_slider_curve(self, *, force_fit=False):
        """Hold the curve completely still during drags; re-anchor only on scene/projection/overflow."""
        if self._slider_drag is not None and not force_fit:
            return
        curve = self._current_slider_curve(force_fit=force_fit)
        if curve != self._slider_curve:
            attrs_changed = (
                (curve.low_tick, curve.high_tick, curve.step_tick)
                != (self._slider_curve.low_tick, self._slider_curve.high_tick, self._slider_curve.step_tick)
            )
            self._previous_slider_curve = self._slider_curve
            self._slider_curve = curve
            if attrs_changed:
                self._slider_settle = _DEPTH_SLIDER_ECHO_UPDATES

    def _on_slider_focus(self, key):
        self._sliders_follow_text = False
        self._mark_depth_user_edit(key)

    def _on_slider_keydown(self, key, event):
        key_id = int(event.get_parameter("key_identifier", "0"))
        direction = _SLIDER_KEY_DIRECTIONS.get(key_id)
        if direction is None:
            return
        self._sliders_follow_text = False
        self._slider_keyboard_edit[key] = (time.monotonic(), direction)
        self._mark_depth_user_edit(key)

    def _on_slider_mousedown(self, key, event):
        if int(event.get_parameter("button", "0")) == 0:
            self._sliders_follow_text = False
            self._slider_drag = key

    def _on_mouseup(self, event):
        if int(event.get_parameter("button", "0")) == 0:
            self.end_slider_drag()

    def _on_slider_mouseout(self, event):
        # A cancelled press sends no mouseup, and a dragend only once the thumb has moved.
        if event.get_bool_parameter("cancelled", False):
            self.end_slider_drag()

    def end_slider_drag(self):
        dragged_key = self._slider_drag
        self._slider_drag = None
        self._drag_echo_ticks.clear()
        if dragged_key is not None:
            self._refresh_slider_curve()

    def _is_slider_echo(self, key, incoming_tick, keyboard_edit=False):
        """Ignore RmlUi change echoes that mirror the already-published integer tick."""
        if self._slider_drag == key or keyboard_edit:
            return False
        if self._sliders_follow_text:
            return True
        current = self._depth_near if key == "near" else self._depth_far
        tick = int(round(incoming_tick))
        if tick == _depth_to_tick(current, self._slider_curve):
            return True
        if self._slider_settle:
            prev = self._previous_slider_curve
            if tick == _depth_to_tick(current, prev) or tick in (
                self._slider_curve.low_tick,
                self._slider_curve.high_tick,
                prev.low_tick,
                prev.high_tick,
            ):
                return True
        return False

    def _scene_available(self):
        getter = getattr(lf, "has_scene", None)
        if callable(getter):
            try:
                return bool(getter())
            except Exception:
                pass
        scene_getter = getattr(lf, "get_scene", None)
        if callable(scene_getter):
            try:
                return scene_getter() is not None
            except Exception:
                return False
        return False

    def _scene_has_selection(self):
        scene_getter = getattr(lf, "get_scene", None)
        if not callable(scene_getter):
            return False
        try:
            scene = scene_getter()
        except Exception:
            return False
        if scene is None:
            return False
        has_selection = getattr(scene, "has_selection", None)
        if callable(has_selection):
            try:
                return bool(has_selection())
            except Exception:
                return False
        return getattr(scene, "selection_mask", None) is not None

    def _undo_available(self):
        try:
            return bool(lf.undo.can_undo())
        except Exception:
            return False

    def _redo_available(self):
        try:
            return bool(lf.undo.can_redo())
        except Exception:
            return False

    def _set_depth_from_slider(self, key, value):
        if not self._depth_setter_allowed(key):
            return
        kb = self._slider_keyboard_edit.pop(key, None)
        kb_dir = kb[1] if (kb is not None and time.monotonic() - kb[0] <= _DEPTH_USER_EDIT_MARK_TTL) else None
        self._refresh_depth_state()
        incoming_tick = _parse_float(value, None)
        if incoming_tick is None or self._is_slider_echo(key, incoming_tick, keyboard_edit=kb_dir is not None):
            return
        current = self._depth_near if key == "near" else self._depth_far
        curve = self._slider_curve
        echo_ticks = self._drag_echo_ticks.pop(key, None)
        if echo_ticks is not None and kb_dir is None and int(round(incoming_tick)) in echo_ticks:
            return
        if kb_dir:
            current_tick = _depth_to_tick(current, curve)
            endpoint_tick = curve.high_tick if kb_dir > 0 else curve.low_tick
            endpoint_depth = _tick_to_depth(endpoint_tick, curve)
            target_tick = int(_clamp(current_tick + kb_dir * _DEPTH_SLIDER_ARROW_TICKS, curve.low_tick, curve.high_tick))
            depth = _round_drag_depth(_tick_to_depth(target_tick, curve), target_tick, curve)
            if (depth - current) * kb_dir < _DEPTH_SLIDER_MIN_STEP:
                if (endpoint_depth - current) * kb_dir <= 0.0:
                    depth = current
                elif abs(endpoint_depth - current) < _DEPTH_SLIDER_MIN_STEP:
                    depth = endpoint_depth
                else:
                    step_tick = target_tick
                    depth = endpoint_depth
                    while step_tick != endpoint_tick:
                        step_tick += kb_dir
                        candidate = _round_drag_depth(_tick_to_depth(step_tick, curve), step_tick, curve)
                        if (candidate - current) * kb_dir >= _DEPTH_SLIDER_MIN_STEP:
                            depth = candidate
                            break
        else:
            target_tick = int(_clamp(round(incoming_tick), curve.low_tick, curve.high_tick))
            depth = _round_drag_depth(_tick_to_depth(target_tick, curve), target_tick, curve)
        if key == "near":
            limit = self._depth_far - _DEPTH_GAP
            clamped = min(depth, limit)
            did_clamp = depth > limit
            pre_tick = _depth_to_tick(clamped, curve) if did_clamp else None
            self._set_depth_near(clamped)
            if kb_dir is None:
                self._refresh_depth_state()
                post_tick = _depth_to_tick(self._depth_near, self._slider_curve)
                if did_clamp:
                    self._drag_echo_ticks["near"] = {pre_tick, post_tick}
                elif post_tick != target_tick:
                    self._drag_echo_ticks["near"] = {post_tick}
        else:
            limit = self._depth_near + _DEPTH_GAP
            clamped = max(depth, limit)
            did_clamp = depth < limit
            pre_tick = _depth_to_tick(clamped, curve) if did_clamp else None
            self._set_depth_far(clamped)
            if kb_dir is None:
                self._refresh_depth_state()
                post_tick = _depth_to_tick(self._depth_far, self._slider_curve)
                if did_clamp:
                    self._drag_echo_ticks["far"] = {pre_tick, post_tick}
                elif post_tick != target_tick:
                    self._drag_echo_ticks["far"] = {post_tick}

    # A typed bound is honored as is; the opposite plane moves along when the two would cross.
    def _set_depth_near(self, near):
        near = _clamp(near, self._depth_near_floor, _DEPTH_MAX - _DEPTH_GAP)
        self._apply_depth_range(self._depth_enabled, near, max(self._depth_far, near + _DEPTH_GAP))

    def _set_depth_far(self, far):
        far = _clamp(far, self._depth_near_floor + _DEPTH_GAP, _DEPTH_MAX)
        self._apply_depth_range(self._depth_enabled, min(self._depth_near, far - _DEPTH_GAP), far)

    def _mark_depth_user_edit(self, key):
        self._depth_user_edit_pending[key] = time.monotonic()

    def _depth_setter_allowed(self, key):
        if not self._visible or self._last_state_key is None:
            return False
        if self._slider_drag == key:
            return True
        marked_at = self._depth_user_edit_pending.pop(key, None)
        user_edit = (
            marked_at is not None
            and time.monotonic() - marked_at <= _DEPTH_USER_EDIT_MARK_TTL
        )
        return self._depth_echo_holdoff == 0 or user_edit

    def _apply_depth_range(self, enabled, near, far):
        was_enabled = self._depth_enabled
        self._depth_enabled = bool(enabled)
        if was_enabled and not self._depth_enabled:
            self.end_slider_drag()
            self._slider_keyboard_edit.clear()
            self._drag_echo_ticks.clear()
            self._slider_ref_distance = None
            self._slider_scale_max = None
        self._depth_near = _clamp(near, self._depth_near_floor, _DEPTH_MAX - _DEPTH_GAP)
        self._depth_far = _clamp(far, self._depth_near + _DEPTH_GAP, _DEPTH_MAX)

        try:
            panel_setter = getattr(lf.selection, "set_depth_filter_panel_range", None)
            if callable(panel_setter):
                panel_setter(self._depth_enabled, self._depth_near, self._depth_far)
            else:
                lf.selection.set_depth_filter_range(
                    self._depth_enabled,
                    self._depth_near,
                    self._depth_far,
                    self._depth_box_half_width,
                )
        except Exception as exc:
            self._report_error(
                str(exc).strip()
                or _ui_label("selection.update_depth_failed", "Could not update selection depth filter.")
            )

        self._sync_depth_text_bufs()
        self._dirty_all()

    def _mount_depth_text_input(self, doc, input_id, key):
        w.bind_committed_text_input(
            doc.get_element_by_id(input_id),
            key,
            escape_revert=self._escape_revert,
            capture=lambda k=key: self._capture_depth_text_snapshot(k),
            restore=lambda snapshot, k=key: self._restore_depth_text_snapshot(k, snapshot),
            commit=self._commit_depth_text_key,
        )

    def _depth_text_value(self, key):
        value = self._depth_text_bufs.get(key)
        if value is not None:
            return value
        return self._canonical_depth_text_value(key)

    def _set_depth_text_value(self, key, value):
        text = str(value)
        if text != self._depth_text_value(key):
            self._depth_text_bufs[key] = text
            self._typed_depth_text.add(key)

    def _capture_depth_text_snapshot(self, key):
        return self._canonical_depth_text_value(key)

    def _restore_depth_text_snapshot(self, key, snapshot):
        self._typed_depth_text.discard(key)
        self._depth_text_bufs[key] = str(snapshot or "")
        if self._handle:
            self._handle.dirty(key)

    def _commit_depth_text_key(self, key):
        # Leaving an untouched field must not write its rounded text back over the depth.
        if key in self._typed_depth_text:
            self._typed_depth_text.discard(key)
            parsed = _parse_float(self._depth_text_bufs.get(key), None)
            if parsed is not None:
                self._sliders_follow_text = True
                self._refresh_depth_state()
                if key == "selection_depth_near_str":
                    self._set_depth_near(parsed)
                else:
                    self._set_depth_far(parsed)
                self._refresh_slider_curve()
        self._sync_depth_text_bufs(force=True)
        self._escape_revert.rebase([key])

    def _sync_depth_text_bufs(self, force=False):
        for key in self._depth_text_bufs:
            if not force and key in self._typed_depth_text:
                continue
            canonical = self._canonical_depth_text_value(key)
            if self._depth_text_bufs.get(key) == canonical:
                continue
            self._depth_text_bufs[key] = canonical
            if self._handle:
                self._handle.dirty(key)

    def _canonical_depth_text_value(self, key):
        if key == "selection_depth_near_str":
            return _format_depth(self._depth_near)
        if key == "selection_depth_far_str":
            return _format_depth(self._depth_far)
        return ""

    def _on_action(self, handle, event, args):
        del handle, event
        if not args:
            return

        action = str(args[0])
        if action == "toggle_depth":
            self._depth_echo_holdoff = 0
            self._refresh_depth_state()
            enable_setter = getattr(lf.selection, "set_depth_filter_enabled", None)
            if callable(enable_setter):
                try:
                    enable_setter(not self._depth_enabled)
                except Exception as exc:
                    self._report_error(
                        str(exc).strip()
                        or _ui_label("selection.update_depth_failed", "Could not update selection depth filter.")
                    )
                self._refresh_depth_state()
                self._refresh_slider_curve(force_fit=True)
                self._sync_depth_text_bufs(force=True)
            else:
                self._apply_depth_range(not self._depth_enabled, self._depth_near, self._depth_far)
        elif action == "delete":
            self._execute_selection_stage(lambda: lf.pipeline.edit.delete_())
        elif action == "select_all":
            self._run_selection_command(lf.ui.select_all_gaussians)
        elif action == "unselect":
            self._run_selection_command(lf.ui.deselect_all_gaussians)
        elif action == "undo":
            try:
                if lf.undo.can_undo():
                    lf.undo.undo()
            except Exception as exc:
                self._report_error(str(exc).strip() or _ui_label("selection.undo_failed", "Undo failed."))
        elif action == "redo":
            try:
                if lf.undo.can_redo():
                    lf.undo.redo()
            except Exception as exc:
                self._report_error(str(exc).strip() or _ui_label("selection.redo_failed", "Redo failed."))
        elif action == "invert":
            self._run_selection_command(lf.ui.invert_gaussian_selection)

        self._refresh_state()
        self._dirty_all()

    def _execute_selection_stage(self, factory):
        try:
            error = _execute_stage(factory())
        except Exception as exc:
            error = str(exc).strip() or _ui_label("selection.operation_failed_generic", "Operation failed.")
        if error:
            self._report_error(error)

    def _run_selection_command(self, command):
        """The toolbar buttons run the same commands as the Select menu and their shortcuts."""
        try:
            command()
        except Exception as exc:
            self._report_error(str(exc).strip() or _ui_label("selection.operation_failed_generic", "Operation failed."))

    def _report_error(self, message):
        dialog = getattr(lf.ui, "message_dialog", None)
        if callable(dialog):
            try:
                dialog(_ui_label("selection.operation_failed", "Selection Operation Failed"), message, style="error")
            except Exception:
                pass

    def _dirty_all(self):
        if not self._handle:
            return
        for field in self._DIRTY_FIELDS:
            self._handle.dirty(field)

    def _dirty_sliders(self):
        if not self._handle:
            return
        for key in ("near", "far"):
            for suffix in ("slider_min", "slider_max", "slider_step", "value"):
                self._handle.dirty(f"selection_depth_{key}_{suffix}")

    def _dirty_changed_fields(self, changed_fields):
        if not self._handle:
            return

        field_map = {
            "has_scene": (
                "selection_has_scene",
                "selection_depth_near_str",
                "selection_depth_near_value",
                "selection_depth_far_str",
                "selection_depth_far_value",
            ),
            "has_selection": (
                "selection_has_selection",
                "selection_can_delete",
            ),
            "can_undo": ("selection_can_undo",),
            "can_redo": ("selection_can_redo",),
            "depth_enabled": (
                "selection_depth_mode_active",
                "selection_depth_toggle_label",
            ),
            "depth_near": ("selection_depth_near_str", "selection_depth_near_value"),
            "depth_far": ("selection_depth_far_str", "selection_depth_far_value"),
        }

        if "initial" in changed_fields:
            self._dirty_all()
            return
        if not changed_fields:
            return

        dirty_fields = []
        if "slider_curve" in changed_fields:
            self._dirty_sliders()
        for changed in changed_fields:
            if changed in {"active_tool", "language_generation"}:
                self._dirty_all()
                return
            dirty_fields.extend(field_map.get(changed, ()))

        for field in dict.fromkeys(dirty_fields):
            self._handle.dirty(field)
