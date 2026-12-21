# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Selection controls controller for the viewport selection overlay."""

import math
import time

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
_DEPTH_SLIDER_HALF_WINDOW = 20.0
_DEPTH_SLIDER_MIN_SPAN = 1.0
_DEPTH_USER_EDIT_MARK_TTL = 0.75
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
    # behind the camera position, so its near distance may be negative.
    is_orthographic = getattr(lf, "is_orthographic", None)
    try:
        orthographic = callable(is_orthographic) and bool(is_orthographic())
    except Exception:
        orthographic = False
    return -_DEPTH_MAX if orthographic else _DEPTH_MIN


def _slider_bounds(center, lower, upper):
    lower = min(lower, upper)
    center = _clamp(center, lower, upper)
    available = upper - lower
    if available <= 0:
        return lower, upper

    min_span = min(_DEPTH_SLIDER_MIN_SPAN, available)
    low = max(lower, center - _DEPTH_SLIDER_HALF_WINDOW)
    high = min(upper, center + _DEPTH_SLIDER_HALF_WINDOW)
    if high - low < min_span:
        deficit = min_span - (high - low)
        low = max(lower, low - deficit * 0.5)
        high = min(upper, high + deficit * 0.5)
    if high - low < min_span:
        if low <= lower:
            high = min(upper, lower + min_span)
        else:
            low = max(lower, upper - min_span)
    return low, high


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
        "selection_depth_far_str",
        "selection_depth_far_value",
        "selection_depth_far_slider_min",
        "selection_depth_far_slider_max",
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
        self._editing_depth_text = set()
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
            self._set_depth_near,
        )
        model.bind_func("selection_depth_near_slider_min", lambda: f"{self._near_slider_bounds()[0]:.3f}")
        model.bind_func("selection_depth_near_slider_max", lambda: f"{self._near_slider_bounds()[1]:.3f}")
        model.bind(
            "selection_depth_far_str",
            lambda: self._depth_text_value("selection_depth_far_str"),
            lambda value: self._set_depth_text_value("selection_depth_far_str", value),
        )
        model.bind(
            "selection_depth_far_value",
            lambda: f"{self._depth_far:.3f}",
            self._set_depth_far,
        )
        model.bind_func("selection_depth_far_slider_min", lambda: f"{self._far_slider_bounds()[0]:.3f}")
        model.bind_func("selection_depth_far_slider_max", lambda: f"{self._far_slider_bounds()[1]:.3f}")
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
                slider.add_event_listener(
                    "mousedown", lambda _event, k=key: self._mark_depth_user_edit(k)
                )
                slider.add_event_listener(
                    "focus", lambda _event, k=key: self._mark_depth_user_edit(k)
                )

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
        self._editing_depth_text.clear()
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

        self._depth_enabled = bool(enabled)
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
            ("depth_near_floor", self._depth_near_floor),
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

    def _near_slider_bounds(self):
        return _slider_bounds(self._depth_near, self._depth_near_floor, self._depth_far - _DEPTH_GAP)

    def _far_slider_bounds(self):
        return _slider_bounds(self._depth_far, self._depth_near + _DEPTH_GAP, _DEPTH_MAX)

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

    def _set_depth_near(self, value):
        if not self._depth_setter_allowed("near"):
            return
        self._refresh_depth_state()
        near = _clamp(_parse_float(value, self._depth_near), self._depth_near_floor, _DEPTH_MAX - _DEPTH_GAP)
        far = max(self._depth_far, near + _DEPTH_GAP)
        self._apply_depth_range(self._depth_enabled, near, far)

    def _set_depth_far(self, value):
        if not self._depth_setter_allowed("far"):
            return
        self._refresh_depth_state()
        far = _clamp(_parse_float(value, self._depth_far), self._depth_near + _DEPTH_GAP, _DEPTH_MAX)
        self._apply_depth_range(self._depth_enabled, self._depth_near, far)

    def _mark_depth_user_edit(self, key):
        self._depth_user_edit_pending[key] = time.monotonic()

    def _depth_setter_allowed(self, key):
        if not self._visible or self._last_state_key is None:
            return False
        marked_at = self._depth_user_edit_pending.pop(key, None)
        user_edit = (
            marked_at is not None
            and time.monotonic() - marked_at <= _DEPTH_USER_EDIT_MARK_TTL
        )
        return self._depth_echo_holdoff == 0 or user_edit

    def _apply_depth_range(self, enabled, near, far):
        self._depth_enabled = bool(enabled)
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
            on_focus=self._begin_depth_text_edit,
            on_blur=self._end_depth_text_edit,
        )

    def _depth_text_value(self, key):
        value = self._depth_text_bufs.get(key)
        if value is not None:
            return value
        return self._canonical_depth_text_value(key)

    def _set_depth_text_value(self, key, value):
        self._depth_text_bufs[key] = str(value)

    def _begin_depth_text_edit(self, key):
        self._editing_depth_text.add(key)
        if key == "selection_depth_near_str":
            self._mark_depth_user_edit("near")
        elif key == "selection_depth_far_str":
            self._mark_depth_user_edit("far")

    def _end_depth_text_edit(self, key):
        self._editing_depth_text.discard(key)

    def _capture_depth_text_snapshot(self, key):
        return self._canonical_depth_text_value(key)

    def _restore_depth_text_snapshot(self, key, snapshot):
        self._depth_text_bufs[key] = str(snapshot or "")
        if self._handle:
            self._handle.dirty(key)

    def _commit_depth_text_key(self, key):
        value = self._depth_text_bufs.get(key)
        if value is not None and value.strip():
            parsed = _parse_float(value, None)
            if parsed is None:
                self._sync_depth_text_bufs(force=True)
                return
            if key == "selection_depth_near_str":
                self._mark_depth_user_edit("near")
                self._set_depth_near(parsed)
            elif key == "selection_depth_far_str":
                self._mark_depth_user_edit("far")
                self._set_depth_far(parsed)

        self._sync_depth_text_bufs(force=True)

    def _sync_depth_text_bufs(self, force=False):
        for key in self._depth_text_bufs:
            if not force and key in self._editing_depth_text:
                continue
            canonical = self._canonical_depth_text_value(key)
            if self._depth_text_bufs.get(key) == canonical:
                continue
            self._depth_text_bufs[key] = canonical
            if self._handle:
                self._handle.dirty(key)

    def _canonical_depth_text_value(self, key):
        if key == "selection_depth_near_str":
            return f"{self._depth_near:.2f}"
        if key == "selection_depth_far_str":
            return f"{self._depth_far:.2f}"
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

    def _dirty_changed_fields(self, changed_fields):
        if not self._handle:
            return

        field_map = {
            "has_scene": (
                "selection_has_scene",
                "selection_depth_near_str",
                "selection_depth_near_value",
                "selection_depth_near_slider_min",
                "selection_depth_near_slider_max",
                "selection_depth_far_str",
                "selection_depth_far_value",
                "selection_depth_far_slider_min",
                "selection_depth_far_slider_max",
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
            "depth_near": (
                "selection_depth_near_str",
                "selection_depth_near_value",
                "selection_depth_near_slider_min",
                "selection_depth_near_slider_max",
                "selection_depth_far_slider_min",
            ),
            "depth_far": (
                "selection_depth_far_str",
                "selection_depth_far_value",
                "selection_depth_far_slider_min",
                "selection_depth_far_slider_max",
                "selection_depth_near_slider_max",
            ),
            "depth_near_floor": (
                "selection_depth_near_slider_min",
                "selection_depth_near_slider_max",
            ),
        }

        if "initial" in changed_fields:
            self._dirty_all()
            return
        if not changed_fields:
            return

        dirty_fields = []
        for changed in changed_fields:
            if changed in {"active_tool", "language_generation"}:
                self._dirty_all()
                return
            dirty_fields.extend(field_map.get(changed, ()))

        for field in dict.fromkeys(dirty_fields):
            self._handle.dirty(field)
