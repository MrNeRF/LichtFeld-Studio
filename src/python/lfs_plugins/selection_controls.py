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
_DEPTH_SLIDER_STEPS = 260
_DEPTH_SLIDER_ECHO_UPDATES = 2
_DEPTH_SLIDER_CEILINGS = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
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


class _SliderRange(NamedTuple):
    low: float
    high: float
    step: float


def _next_slider_ceiling(depth):
    """Smallest discrete ruler ceiling that comfortably holds a depth."""
    target = max(float(depth), _DEPTH_SLIDER_CEILINGS[0])
    for ceiling in _DEPTH_SLIDER_CEILINGS:
        if ceiling >= target - 1e-9:
            return ceiling
    return _DEPTH_MAX


def _f32(value):
    return struct.unpack("f", struct.pack("f", float(value)))[0]


def _rmlui_quantized_slider_value(published_value, slider_range):
    """Matches RmlUi WidgetSlider float32 quantization of a published 3-decimal value."""
    low = _f32(slider_range.low)
    high = _f32(slider_range.high)
    step = _f32(slider_range.step)
    val = _f32(float(f"{float(published_value):.3f}"))
    if step <= 0.0:
        return _clamp(val, low, high)
    quot = _f32(_f32(val - low) / step)
    steps = _f32(math.floor(_f32(quot + _f32(0.5))))
    return _clamp(_f32(low + _f32(steps * step)), low, high)


def _slider_range(low, high):
    high = max(high, low)
    target = max((high - low) / _DEPTH_SLIDER_STEPS, _DEPTH_SLIDER_MIN_STEP)
    decade = 10.0 ** math.floor(math.log10(target) + 1e-9)
    step = next(m * decade for m in (5.0, 2.0, 1.0) if m * decade <= target * (1.0 + 1e-9))
    return _SliderRange(low, high, step)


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
        self._crossing_clamp_echo = {}
        self._sliders_follow_text = False
        self._slider_scale_low = None
        self._slider_scale_high = None
        self._slider_ranges = self._current_slider_ranges()
        self._previous_slider_ranges = self._slider_ranges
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
            lambda: f"{self._depth_near:.3f}",
            lambda value: self._set_depth_from_slider("near", value),
        )
        model.bind_func("selection_depth_near_slider_min", lambda: f"{self._slider_ranges['near'].low:.3f}")
        model.bind_func("selection_depth_near_slider_max", lambda: f"{self._slider_ranges['near'].high:.3f}")
        model.bind_func("selection_depth_near_slider_step", lambda: f"{self._slider_ranges['near'].step:g}")
        model.bind(
            "selection_depth_far_str",
            lambda: self._depth_text_value("selection_depth_far_str"),
            lambda value: self._set_depth_text_value("selection_depth_far_str", value),
        )
        model.bind(
            "selection_depth_far_value",
            lambda: f"{self._depth_far:.3f}",
            lambda value: self._set_depth_from_slider("far", value),
        )
        model.bind_func("selection_depth_far_slider_min", lambda: f"{self._slider_ranges['far'].low:.3f}")
        model.bind_func("selection_depth_far_slider_max", lambda: f"{self._slider_ranges['far'].high:.3f}")
        model.bind_func("selection_depth_far_slider_step", lambda: f"{self._slider_ranges['far'].step:g}")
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
            self.end_slider_drag(expand_edge=False)
            self._slider_scale_low = None
            self._slider_scale_high = None
            self._last_state_key = None
            self._last_state_items = None
            return ",".join(dirty_reasons) if dirty else None

        previous_depth = (self._depth_near, self._depth_far)
        self._refresh_state()
        # RmlUi range inputs echo stale values when attributes update in the same frame.
        if (self._depth_near, self._depth_far) != previous_depth:
            self._depth_echo_holdoff = 2
        else:
            self._depth_echo_holdoff = max(0, self._depth_echo_holdoff - 1)
        self._refresh_slider_ranges(force_fit=self._last_state_key is None)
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
        self._crossing_clamp_echo.clear()
        self.end_slider_drag(expand_edge=False)
        self._slider_scale_low = None
        self._slider_scale_high = None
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
            self.end_slider_drag(expand_edge=False)
            self._slider_keyboard_edit.clear()
            self._crossing_clamp_echo.clear()
            self._slider_scale_low = None
            self._slider_scale_high = None
        self._depth_near_floor = _depth_near_floor()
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
            ("depth_near", round(self._depth_near, 3)),
            ("depth_far", round(self._depth_far, 3)),
            ("slider_ranges", tuple(self._slider_ranges.values())),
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

    def _current_slider_ranges(self, *, force_fit=False, expand_key=None):
        """Both sliders share one stable discrete ruler so editing Near or Far (including
        Alt+scroll) never moves the opposite slider's thumb."""
        near, far = self._depth_near, self._depth_far
        near_floor = self._depth_near_floor
        prev_step = self._slider_ranges["far"].step if hasattr(self, "_slider_ranges") else 0.0

        high = self._slider_scale_high
        ortho_pos_floor = abs(near) * 0.5 if near_floor < 0.0 else 0.0
        min_high_target = max(far * 1.33, ortho_pos_floor, _DEPTH_SLIDER_CEILINGS[0])
        if force_fit or high is None:
            high = _next_slider_ceiling(min_high_target)
        elif far > high:
            high = _next_slider_ceiling(far * 1.33)
        elif expand_key == "far" and far >= high - prev_step - 1e-6 and high < _DEPTH_MAX:
            high = _next_slider_ceiling(high * 1.5)
        elif high > _DEPTH_SLIDER_CEILINGS[0] and max(far, ortho_pos_floor) < 0.05 * high:
            high = _next_slider_ceiling(min_high_target)
        if near_floor < 0.0:
            required_ortho_high = _next_slider_ceiling(max(ortho_pos_floor, _DEPTH_SLIDER_CEILINGS[0]))
            if high < required_ortho_high:
                high = required_ortho_high
        high = min(high, _DEPTH_MAX)

        if near_floor >= 0.0:
            low = 0.0
        else:
            low = self._slider_scale_low
            min_neg_span = max(abs(near) * 1.33, high)
            if force_fit or low is None or low >= 0.0:
                low = -_next_slider_ceiling(min_neg_span)
            elif near < low:
                low = -_next_slider_ceiling(abs(near) * 1.33)
            elif expand_key == "near" and near <= low + prev_step + 1e-6 and low > near_floor:
                low = -_next_slider_ceiling(abs(low) * 1.5)
            elif abs(low) > max(high, _DEPTH_SLIDER_CEILINGS[0]) and abs(near) < 0.05 * abs(low):
                low = -_next_slider_ceiling(min_neg_span)
            low = max(low, near_floor)

        self._slider_scale_low = low
        self._slider_scale_high = high
        shared = _slider_range(low, high)
        return {"near": shared, "far": shared}

    def _refresh_slider_ranges(self, *, force_fit=False, expand_key=None):
        """Ranges follow the depths on discrete boundaries, and never move under a dragged thumb."""
        if self._slider_drag is not None and not force_fit:
            return
        ranges = self._current_slider_ranges(force_fit=force_fit, expand_key=expand_key)
        if ranges != self._slider_ranges:
            self._previous_slider_ranges = self._slider_ranges
            self._slider_ranges = ranges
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

    def end_slider_drag(self, *, expand_edge=True):
        dragged_key = self._slider_drag
        self._slider_drag = None
        self._crossing_clamp_echo.clear()
        if dragged_key is not None and expand_edge:
            self._refresh_slider_ranges(expand_key=dragged_key)

    def _is_slider_echo(self, key, value, keyboard_edit=False):
        """RmlUi reports its own rounding and clamping of a published value as a change."""
        if self._slider_drag == key or keyboard_edit:
            return False
        if self._sliders_follow_text:
            return True
        ranges = [self._slider_ranges[key]]
        if self._slider_settle:
            ranges.append(self._previous_slider_ranges[key])
            if any(abs(value - edge) <= _DEPTH_SLIDER_MIN_STEP for r in ranges for edge in (r.low, r.high)):
                return True
        # The slider gets three decimals and rounds them to a step in float32.
        published = round(self._depth_near if key == "near" else self._depth_far, 3)
        return abs(value - published) <= 0.501 * max(r.step for r in ranges) + 1e-6 * abs(value)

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

    def _record_crossing_clamp_echo(self, key, clamped, slider_range):
        pre_snapped = _rmlui_quantized_slider_value(clamped, slider_range)
        self._crossing_clamp_echo[key] = (slider_range, pre_snapped)

    def _set_depth_from_slider(self, key, value):
        if not self._depth_setter_allowed(key):
            return
        kb = self._slider_keyboard_edit.pop(key, None)
        kb_dir = kb[1] if (kb is not None and time.monotonic() - kb[0] <= _DEPTH_USER_EDIT_MARK_TTL) else None
        self._refresh_depth_state()
        value = _parse_float(value, None)
        if value is None or self._is_slider_echo(key, value, keyboard_edit=kb_dir is not None):
            return
        current = self._depth_near if key == "near" else self._depth_far
        clamp_record = self._crossing_clamp_echo.pop(key, None)
        if clamp_record is not None:
            clamp_range, pre_snapped = clamp_record
            post_snapped = _rmlui_quantized_slider_value(current, clamp_range)
            if any(
                abs(snapped - current) > 1e-5 and abs(value - snapped) <= max(1e-4, 1e-5 * abs(snapped))
                for snapped in (pre_snapped, post_snapped)
            ):
                return
        # Steps count from the range minimum, so the raw values are off the round numbers.
        slider_range = self._slider_ranges[key]
        step = slider_range.step
        if kb_dir:
            # Native storage is float32; snap values within bounded ULP tolerance of a grid tick.
            grid_pos = current / step
            tol = min(0.2, max(1e-4, abs(grid_pos) * 5e-7))
            nearest = round(grid_pos)
            if abs(grid_pos - nearest) <= tol:
                target_tick = nearest + kb_dir
            elif kb_dir > 0:
                target_tick = math.ceil(grid_pos)
            else:
                target_tick = math.floor(grid_pos)
            value = round(target_tick * step, 6)
        else:
            value = round(value / step) * step
        if key == "near":
            limit = self._depth_far - _DEPTH_GAP
            clamped = min(value, limit)
            if value > limit:
                self._record_crossing_clamp_echo("near", clamped, slider_range)
            self._set_depth_near(clamped)
        else:
            limit = self._depth_near + _DEPTH_GAP
            clamped = max(value, limit)
            if value < limit:
                self._record_crossing_clamp_echo("far", clamped, slider_range)
            self._set_depth_far(clamped)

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
            self.end_slider_drag(expand_edge=False)
            self._slider_keyboard_edit.clear()
            self._crossing_clamp_echo.clear()
            self._slider_scale_low = None
            self._slider_scale_high = None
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
                self._refresh_slider_ranges(force_fit=True)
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
        if "slider_ranges" in changed_fields:
            self._dirty_sliders()
        for changed in changed_fields:
            if changed in {"active_tool", "language_generation"}:
                self._dirty_all()
                return
            dirty_fields.extend(field_map.get(changed, ()))

        for field in dict.fromkeys(dirty_fields):
            self._handle.dirty(field)
