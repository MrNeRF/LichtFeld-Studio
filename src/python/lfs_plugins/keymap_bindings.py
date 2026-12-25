# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Key-binding editor hosted by the Preferences Input section."""

import lichtfeld as lf

from .rml_widgets import request_model_update


class KeymapBindingsSection:
    """Retained key-binding editor bound onto the Preferences data model."""

    TOOL_MODES = [
        lf.keymap.ToolMode.GLOBAL,
        lf.keymap.ToolMode.SELECTION,
        lf.keymap.ToolMode.TRANSLATE,
        lf.keymap.ToolMode.ROTATE,
        lf.keymap.ToolMode.SCALE,
        lf.keymap.ToolMode.ALIGN,
        lf.keymap.ToolMode.CROP_BOX,
        lf.keymap.ToolMode.WALK,
        lf.keymap.ToolMode.VR,
        lf.keymap.ToolMode.EDITOR,
        lf.keymap.ToolMode.IMAGE_PREVIEW,
        lf.keymap.ToolMode.CAPTURE,
    ]

    BINDING_SECTIONS = {
        "capture": [
            lf.keymap.Action.CAPTURE_TOGGLE_TIMELINE,
            lf.keymap.Action.CAPTURE_TOGGLE_MASK_OVERLAY,
            lf.keymap.Action.CAPTURE_MASK_BRUSH,
            lf.keymap.Action.CAPTURE_MASK_ERASE,
            lf.keymap.Action.CAPTURE_EXCLUDE_SPAN,
        ],
        "image_preview": [lf.keymap.Action.IMAGE_PREVIEW_DELETE, lf.keymap.Action.IMAGE_PREVIEW_GENERATE,
                          lf.keymap.Action.IMAGE_PREVIEW_REMOVE_POINT],
        "editor": [lf.keymap.Action.EDITOR_TOGGLE_KIND, lf.keymap.Action.EDITOR_RUN, lf.keymap.Action.EDITOR_STOP],
        "walk": [lf.keymap.Action.EXIT_WALK],
        "vr": [
            lf.keymap.Action.VR_SNAP_TURN_LEFT,
            lf.keymap.Action.VR_SNAP_TURN_RIGHT,
            lf.keymap.Action.VR_RECENTER,
            lf.keymap.Action.EXIT_VR,
        ],
        "navigation": [
            lf.keymap.Action.CAMERA_ORBIT,
            lf.keymap.Action.CAMERA_PAN,
            lf.keymap.Action.CAMERA_ZOOM,
            lf.keymap.Action.CAMERA_ROLL,
            lf.keymap.Action.CAMERA_SET_PIVOT,
            lf.keymap.Action.CAMERA_MOVE_FORWARD,
            lf.keymap.Action.CAMERA_MOVE_BACKWARD,
            lf.keymap.Action.CAMERA_MOVE_LEFT,
            lf.keymap.Action.CAMERA_MOVE_RIGHT,
            lf.keymap.Action.CAMERA_MOVE_UP,
            lf.keymap.Action.CAMERA_MOVE_DOWN,
            lf.keymap.Action.CAMERA_SPEED_UP,
            lf.keymap.Action.CAMERA_SPEED_DOWN,
            lf.keymap.Action.ZOOM_SPEED_UP,
            lf.keymap.Action.ZOOM_SPEED_DOWN,
        ],
        "navigation_global": [
            lf.keymap.Action.CAMERA_RESET_HOME,
            lf.keymap.Action.CAMERA_SET_HOME,
            lf.keymap.Action.CAMERA_RESTORE_HOME,
            lf.keymap.Action.CAMERA_FOCUS_SELECTION,
            lf.keymap.Action.CAMERA_NEXT_VIEW,
            lf.keymap.Action.CAMERA_PREV_VIEW,
            lf.keymap.Action.VIEW_AXIS_TOP,
            lf.keymap.Action.VIEW_AXIS_BOTTOM,
            lf.keymap.Action.VIEW_AXIS_FRONT,
            lf.keymap.Action.VIEW_AXIS_BACK,
            lf.keymap.Action.VIEW_AXIS_RIGHT,
            lf.keymap.Action.VIEW_AXIS_LEFT,
            lf.keymap.Action.VIEW_TOGGLE_PERSPECTIVE,
            lf.keymap.Action.VIEW_FRAME_ALL,
        ],
        "selection": [
            lf.keymap.Action.SELECTION_REPLACE,
            lf.keymap.Action.SELECTION_ADD,
            lf.keymap.Action.SELECTION_REMOVE,
            lf.keymap.Action.SELECTION_INTERSECT,
            lf.keymap.Action.CONFIRM_POLYGON,
            lf.keymap.Action.CANCEL_POLYGON,
            lf.keymap.Action.UNDO_POLYGON_VERTEX,
            lf.keymap.Action.DELETE_SELECTED,
            lf.keymap.Action.BRUSH_RESIZE,
        ],
        "selection_global": [
            lf.keymap.Action.SELECT_MODE_CENTERS,
            lf.keymap.Action.SELECT_MODE_RECTANGLE,
            lf.keymap.Action.SELECT_MODE_POLYGON,
            lf.keymap.Action.SELECT_MODE_LASSO,
            lf.keymap.Action.SELECT_MODE_RINGS,
            lf.keymap.Action.SELECT_MODE_COLOR,
            lf.keymap.Action.SELECT_MODE_BOX,
            lf.keymap.Action.SELECT_MODE_SPHERE,
        ],
        "depth": [
            lf.keymap.Action.TOGGLE_SELECTION_DEPTH_FILTER,
            lf.keymap.Action.TOGGLE_SELECTION_CROP_FILTER,
            lf.keymap.Action.DEPTH_ADJUST_FAR,
            lf.keymap.Action.DEPTH_ADJUST_SIZE,
            lf.keymap.Action.DEPTH_WINDOW_DRAG,
        ],
        "crop_box": [
            lf.keymap.Action.APPLY_CROP_BOX,
            lf.keymap.Action.INSERT_CROP_POLYGON_VERTEX,
            lf.keymap.Action.REMOVE_CROP_POLYGON_VERTEX,
        ],
        "align": [
            lf.keymap.Action.APPLY_ALIGNMENT,
            lf.keymap.Action.REMOVE_LAST_POINT,
            lf.keymap.Action.ALIGN_PREVIOUS_PAIR,
            lf.keymap.Action.ALIGN_NEXT_PAIR,
        ],
        "node_picking": [
            lf.keymap.Action.NODE_PICK,
            lf.keymap.Action.NODE_RECT_SELECT,
            lf.keymap.Action.DELETE_NODE,
        ],
        "editing": [
            lf.keymap.Action.UNDO,
            lf.keymap.Action.REDO,
            lf.keymap.Action.SELECT_ALL,
            lf.keymap.Action.COPY_SELECTION,
            lf.keymap.Action.CUT_SELECTION,
            lf.keymap.Action.PASTE_SELECTION,
            lf.keymap.Action.INVERT_SELECTION,
            lf.keymap.Action.DESELECT_ALL,
        ],
        "view_global": [
            lf.keymap.Action.TOGGLE_SPLIT_VIEW,
            lf.keymap.Action.TOGGLE_SPLIT_VIEWPORT,
            lf.keymap.Action.TOGGLE_QUAD_VIEW,
            lf.keymap.Action.TOGGLE_MAXIMIZE_AREA,
            lf.keymap.Action.TOGGLE_GT_COMPARISON,
            lf.keymap.Action.TOGGLE_CAMERA_FRUSTUMS,
            lf.keymap.Action.TOGGLE_GRID,
            lf.keymap.Action.CYCLE_PLY,
            lf.keymap.Action.CYCLE_SELECTION_VIS,
        ],
        "tools_global": [
            lf.keymap.Action.TOOL_SELECT,
            lf.keymap.Action.TOOL_TRANSLATE,
            lf.keymap.Action.TOOL_ROTATE,
            lf.keymap.Action.TOOL_SCALE,
            lf.keymap.Action.TOOL_MIRROR,
            lf.keymap.Action.TOOL_ALIGN,
            lf.keymap.Action.TOOL_SCALE_DISTANCE,
            lf.keymap.Action.PIE_MENU,
        ],
        "ui_global": [
            lf.keymap.Action.NEXT_SIDEBAR_CATEGORY,
            lf.keymap.Action.PREVIOUS_SIDEBAR_CATEGORY,
            lf.keymap.Action.TOGGLE_UI,
            lf.keymap.Action.TOGGLE_LEFT_DOCK,
            lf.keymap.Action.TOGGLE_RIGHT_DOCK,
            lf.keymap.Action.TOGGLE_BOTTOM_DOCK,
            lf.keymap.Action.TOGGLE_FULLSCREEN,
            lf.keymap.Action.OPEN_PREFERENCES,
            lf.keymap.Action.SELECT_ALL_SCENE_NODES,
            lf.keymap.Action.TOGGLE_SCENE_SELECTION_VISIBILITY,
            lf.keymap.Action.TOGGLE_SCENE_SELECTION_TRAINING,
            lf.keymap.Action.GROUP_SELECTED_SCENE_NODES,
            lf.keymap.Action.UNGROUP_SELECTED_SCENE_NODE,
            lf.keymap.Action.TOGGLE_MCP_SERVER,
            lf.keymap.Action.TOGGLE_MCP_BINDING,
            lf.keymap.Action.ASSET_GALLERY_PRIMARY,
            lf.keymap.Action.ASSET_GALLERY_COPY_LINK,
            lf.keymap.Action.ASSET_REFRESH,
            lf.keymap.Action.HISTOGRAM_ZOOM_MARKED,
            lf.keymap.Action.TOGGLE_PERFORMANCE_HUD,
            lf.keymap.Action.TOGGLE_PYTHON_CONSOLE,
        ],
        "sequencer_global": [
            lf.keymap.Action.SEQUENCER_ADD_KEYFRAME,
            lf.keymap.Action.SEQUENCER_UPDATE_KEYFRAME,
            lf.keymap.Action.SEQUENCER_PLAY_PAUSE,
        ],
    }
    SCENE_NODE_MODES = (
        lf.keymap.ToolMode.GLOBAL,
        lf.keymap.ToolMode.TRANSLATE,
        lf.keymap.ToolMode.ROTATE,
        lf.keymap.ToolMode.SCALE,
    )
    GAUSSIAN_SELECTION_MODES = (
        lf.keymap.ToolMode.SELECTION,
        lf.keymap.ToolMode.ALIGN,
        lf.keymap.ToolMode.CROP_BOX,
    )

    def __init__(self):
        self._selected_mode_idx = 0
        self._rebinding_action = None
        self._rebinding_mode = None
        self._previous_trigger = None
        self._pending_conflict = None
        self._handle = None
        self._doc = None
        self._last_profiles = []
        self._last_state_key = None
        self._last_lang = ""
        self._last_current_profile = ""
        self._last_capturing = None
        self._rows_built = False
        self._altgr_capture_rejected = False
        self._search = ""
        self._search_empty = False

    # ── Data model ────────────────────────────────────────────

    def bind(self, model):
        model.bind_func("bindings_hint", self._get_bindings_hint)
        model.bind_func("is_capturing", lambda: lf.keymap.is_capturing())
        model.bind("binding_search", lambda: self._search, self._set_search)
        model.bind_func("binding_search_empty", lambda: self._search_empty)
        model.bind_event("clear_binding_search", lambda *_: self._set_search(""))

        model.bind(
            "profile_idx",
            lambda: str(self._get_profile_idx()),
            self._set_profile_idx,
        )
        model.bind(
            "mode_idx",
            lambda: str(self._selected_mode_idx),
            self._set_mode_idx,
        )

        model.bind_event("save_profile", self._on_save_profile)
        model.bind_event("reset_default", self._on_reset_default)
        model.bind_event("export_profile", self._on_export_profile)
        model.bind_event("import_profile", self._on_import_profile)
        model.bind_event("replace_conflict", self._on_replace_conflict)
        model.bind_event("cancel_conflict", self._on_cancel_conflict)
        model.bind_record_list("profiles")
        model.bind_record_list("tool_modes")
        model.bind_record_list("binding_rows")

        self._handle = model.get_handle()

    def _get_profile_idx(self):
        profiles = lf.keymap.get_available_profiles()
        current = lf.keymap.get_current_profile()
        return profiles.index(current) if current in profiles else 0

    def _set_search(self, value):
        if lf.keymap.is_capturing():
            return
        value = str(value)
        if value == self._search:
            return
        self._search = value
        self._last_state_key = None
        if self._rows_built:
            self._rebuild_binding_rows(self.TOOL_MODES[self._selected_mode_idx])
        if self._handle:
            self._handle.dirty("binding_search")

    @staticmethod
    def _filter_rows(rows, query):
        terms = query.casefold().split()
        if not terms:
            return rows
        result, heading, emitted = [], None, False
        for row in rows:
            if row["is_section"]:
                heading, emitted = row, False
                continue
            text = " ".join((heading["section_title"] if heading else "",
                             row.get("action_name", ""), row.get("desc_text", ""))).casefold()
            if all(term in text for term in terms):
                if heading is not None and not emitted:
                    result.append(heading)
                    emitted = True
                result.append(row)
        return result

    def _set_profile_idx(self, v):
        try:
            idx = int(v)
        except (ValueError, TypeError):
            return
        profiles = lf.keymap.get_available_profiles()
        if 0 <= idx < len(profiles) and profiles[idx] != lf.keymap.get_current_profile():
            self._clear_pending_conflict()
            lf.keymap.load_profile(profiles[idx])
            self._last_state_key = None
            self._dirty_owned()

    def _set_mode_idx(self, v):
        try:
            idx = int(v)
        except (ValueError, TypeError):
            return
        if 0 <= idx < len(self.TOOL_MODES) and idx != self._selected_mode_idx:
            self._selected_mode_idx = idx
            self._last_state_key = None
            self._dirty_owned()

    # ── Events ────────────────────────────────────────────────

    def _on_save_profile(self, _handle, _ev, _args):
        lf.keymap.save_profile(lf.keymap.get_current_profile())

    def _on_reset_default(self, _handle, _ev, _args):
        label = lf.ui.tr("input_settings.reset_to_default")
        lf.ui.confirm_dialog(label, lf.ui.tr("input_settings.reset_scope"),
                             [lf.ui.tr("common.cancel"), label],
                             lambda button: self.reset_to_default() if button == label else None)

    def reset_to_default(self):
        self._clear_pending_conflict()
        lf.keymap.reset_to_default()
        self._last_state_key = None
        self._dirty_owned()

    def _on_export_profile(self, _handle, _ev, _args):
        path = lf.ui.save_json_file_dialog(lf.keymap.get_current_profile() + ".json")
        if path:
            lf.keymap.export_profile(path)

    def _on_import_profile(self, _handle, _ev, _args):
        path = lf.ui.open_json_file_dialog()
        if path:
            self._clear_pending_conflict()
            lf.keymap.import_profile(path)
            self._last_state_key = None
            self._dirty_owned()

    def _on_replace_conflict(self, _handle, _ev, _args):
        if not self._pending_conflict:
            return
        other_mode = self._pending_conflict["other_mode"]
        other_action = self._pending_conflict["other_action"]
        lf.keymap.clear_binding(other_mode, other_action)
        self._clear_pending_conflict()
        self._last_state_key = None
        self._rebuild_binding_rows(self.TOOL_MODES[self._selected_mode_idx])
        self._dirty_owned()

    def _on_cancel_conflict(self, _handle, _ev, _args):
        if not self._restore_pending_conflict():
            return
        self._last_state_key = None
        self._rebuild_binding_rows(self.TOOL_MODES[self._selected_mode_idx])
        self._dirty_owned()

    # ── Lifecycle ─────────────────────────────────────────────

    def on_mount(self, doc):
        self._doc = doc
        self._last_lang = lf.ui.get_current_language()
        self._last_current_profile = lf.keymap.get_current_profile()
        self._rows_built = False
        self._last_state_key = None
        self._altgr_capture_rejected = False

        self._rebuild_profile_records()
        self._rebuild_mode_records()

        table_el = doc.get_element_by_id("bindings-table")
        if table_el:
            table_el.add_event_listener("click", self._on_table_click)
        self._hide_conflict_overlay()

    def on_unmount(self):
        self._restore_pending_conflict()
        self._doc = None
        self._handle = None
        self._rows_built = False
        self._last_state_key = None

    def on_update(self, doc):
        self._doc = doc

        current_lang = lf.ui.get_current_language()
        profiles = lf.keymap.get_available_profiles()
        if profiles != self._last_profiles:
            self._last_profiles = list(profiles)
            self._rebuild_profile_records()
            self._dirty_model("profile_idx")

        if current_lang != self._last_lang:
            self._last_lang = current_lang
            self._rebuild_mode_records()
            self._rebuild_profile_records()
            self._dirty_model()

        is_capturing = lf.keymap.is_capturing()
        if lf.keymap.take_altgr_capture_rejection():
            self._altgr_capture_rejected = True
            self._dirty_model("bindings_hint")
        elif not is_capturing:
            self._altgr_capture_rejected = False
        current_profile = lf.keymap.get_current_profile()
        if self._rows_built:
            mode = self.TOOL_MODES[self._selected_mode_idx]

            if self._rebinding_action is not None:
                trigger = lf.keymap.get_captured_trigger()
                if trigger is not None:
                    action = self._rebinding_action
                    mode = self._rebinding_mode
                    previous_trigger = self._previous_trigger
                    self._rebinding_action = None
                    self._rebinding_mode = None
                    self._previous_trigger = None
                    conflict = lf.keymap.find_conflict_for_action(mode, action)
                    if conflict is not None:
                        self._pending_conflict = {
                            "mode": mode,
                            "action": action,
                            "other_mode": lf.keymap.ToolMode(conflict["other_mode"]),
                            "other_action": lf.keymap.Action(conflict["other_action"]),
                            "previous_trigger": previous_trigger,
                        }
                        self._show_conflict_overlay(doc)
                    else:
                        self._hide_conflict_overlay()
                    is_capturing = lf.keymap.is_capturing()
                elif not is_capturing:
                    self._rebinding_action = None
                    self._rebinding_mode = None
                    self._previous_trigger = None

            state_key = self._current_state_key(
                is_capturing, current_profile, current_lang, mode
            )
            if state_key != self._last_state_key:
                self._last_state_key = state_key
                self._rebuild_binding_rows(mode)
                self._dirty_model("bindings_hint")

        if current_profile != self._last_current_profile:
            self._last_current_profile = current_profile
            self._dirty_model("profile_idx")

        if is_capturing != self._last_capturing:
            self._last_capturing = is_capturing
            self._dirty_model("is_capturing")

        # The native capture ends without notifying dirty-policy panels, so keep polling until it does.
        if self._rebinding_action is not None and self._handle:
            request_model_update(self._handle)

    # ── Retained model updates ────────────────────────────────

    def _dirty_model(self, *fields):
        if not self._handle:
            return
        if not fields:
            self._handle.dirty_all()
            return
        for field in fields:
            self._handle.dirty(field)

    def _dirty_owned(self):
        self._dirty_model("profile_idx", "mode_idx", "is_capturing", "bindings_hint")

    def _clear_pending_conflict(self):
        self._pending_conflict = None
        self._previous_trigger = None
        self._hide_conflict_overlay()

    def _restore_pending_conflict(self):
        if not self._pending_conflict:
            return False
        mode = self._pending_conflict["mode"]
        action = self._pending_conflict["action"]
        previous_trigger = self._pending_conflict.get("previous_trigger")
        lf.keymap.clear_binding(mode, action)
        if previous_trigger is not None:
            lf.keymap.set_trigger_binding(mode, action, previous_trigger)
        self._clear_pending_conflict()
        return True

    def _hide_conflict_overlay(self):
        if not self._doc:
            return
        overlay = self._doc.get_element_by_id("binding-conflict-overlay")
        if overlay:
            overlay.set_class("hidden", True)

    def _show_conflict_overlay(self, doc):
        if not doc or not self._pending_conflict:
            return
        action = self._pending_conflict["action"]
        mode = self._pending_conflict["mode"]
        other_action = self._pending_conflict["other_action"]
        other_mode = self._pending_conflict["other_mode"]

        trigger_desc = lf.keymap.get_trigger_description(action, mode)
        message = lf.ui.tr("input_settings.conflict_message").format(
            trigger=trigger_desc,
            action=lf.keymap.get_action_name(other_action),
            mode=lf.keymap.get_tool_mode_name(other_mode),
        )

        msg_el = doc.get_element_by_id("binding-conflict-message")
        if msg_el:
            msg_el.set_text(message)
        overlay = doc.get_element_by_id("binding-conflict-overlay")
        if overlay:
            overlay.set_class("hidden", False)

    def _get_bindings_hint(self):
        tr = lf.ui.tr
        if self._altgr_capture_rejected:
            return tr("input_settings.altgr_capture_unsupported")
        mode = self.TOOL_MODES[self._selected_mode_idx]
        if mode == lf.keymap.ToolMode.GLOBAL:
            return tr("input_settings.global_bindings_hint")
        return tr("input_settings.tool_bindings_hint")

    def _rebuild_profile_records(self):
        if not self._handle:
            return
        profiles = lf.keymap.get_available_profiles()
        self._last_profiles = list(profiles)
        self._handle.update_record_list(
            "profiles",
            [{"index": str(i), "label": name} for i, name in enumerate(profiles)],
        )

    def _rebuild_mode_records(self):
        if not self._handle:
            return
        self._handle.update_record_list(
            "tool_modes",
            [
                {"index": str(i), "label": lf.keymap.get_tool_mode_name(mode)}
                for i, mode in enumerate(self.TOOL_MODES)
            ],
        )

    def _append_binding_section(self, rows, title, actions, mode):
        rows.append({
            "is_section": True,
            "section_title": title,
        })
        for action in actions:
            rows.append(self._binding_row_record(action, mode))

    def _current_state_key(self, is_capturing, current_profile, current_lang, mode):
        return (
            self.TOOL_MODES.index(mode),
            self._rebinding_action,
            is_capturing,
            current_profile,
            current_lang,
            lf.keymap.bindings_revision(),
        )

    def ensure_binding_rows(self):
        if self._rows_built or not self._handle:
            return
        mode = self.TOOL_MODES[self._selected_mode_idx]
        is_capturing = lf.keymap.is_capturing()
        current_profile = lf.keymap.get_current_profile()
        current_lang = lf.ui.get_current_language()
        self._last_state_key = self._current_state_key(
            is_capturing, current_profile, current_lang, mode
        )
        self._rows_built = True
        self._rebuild_binding_rows(mode)

    def _rebuild_binding_rows(self, mode):
        if not self._handle:
            return

        tr = lf.ui.tr
        rows = []

        if mode == lf.keymap.ToolMode.CAPTURE:
            self._append_binding_section(rows, tr("input_settings.mode.capture"), self.BINDING_SECTIONS["capture"], mode)
        if mode == lf.keymap.ToolMode.IMAGE_PREVIEW:
            self._append_binding_section(rows, tr("input_settings.mode.image_preview"), self.BINDING_SECTIONS["image_preview"], mode)
        if mode == lf.keymap.ToolMode.EDITOR:
            self._append_binding_section(rows, tr("input_settings.mode.editor"), self.BINDING_SECTIONS["editor"], mode)
        if mode == lf.keymap.ToolMode.WALK:
            self._append_binding_section(rows, tr("collision.walk"), self.BINDING_SECTIONS["walk"], mode)
        if mode == lf.keymap.ToolMode.VR:
            self._append_binding_section(rows, tr("input_settings.mode.vr"), self.BINDING_SECTIONS["vr"], mode)
        if mode == lf.keymap.ToolMode.GLOBAL:
            self._append_binding_section(
                rows, tr("input_settings.section.navigation"),
                self.BINDING_SECTIONS["navigation"], mode)

            for action in self.BINDING_SECTIONS["navigation_global"]:
                rows.append(self._binding_row_record(action, mode))

        if mode == lf.keymap.ToolMode.SELECTION:
            self._append_binding_section(
                rows, tr("input_settings.section.selection"),
                self.BINDING_SECTIONS["selection"], mode)

            self._append_binding_section(
                rows, tr("input_settings.section.depth"),
                self.BINDING_SECTIONS["depth"], mode)

        if mode == lf.keymap.ToolMode.GLOBAL:
            self._append_binding_section(
                rows, tr("input_settings.section.selection"),
                self.BINDING_SECTIONS["selection_global"], mode)

        if mode == lf.keymap.ToolMode.CROP_BOX:
            self._append_binding_section(
                rows, tr("input_settings.section.crop_box"),
                self.BINDING_SECTIONS["crop_box"], mode)

        if mode == lf.keymap.ToolMode.ALIGN:
            self._append_binding_section(
                rows, tr("input_settings.section.align"),
                self.BINDING_SECTIONS["align"], mode)

        if mode in self.SCENE_NODE_MODES:
            self._append_binding_section(
                rows, tr("input_settings.section.node_picking"),
                self.BINDING_SECTIONS["node_picking"], mode)

        editing_rows = []
        if mode == lf.keymap.ToolMode.GLOBAL:
            for action in self.BINDING_SECTIONS["editing"]:
                editing_rows.append(self._binding_row_record(action, mode))
        elif mode in self.GAUSSIAN_SELECTION_MODES and mode not in (
                lf.keymap.ToolMode.SELECTION,):
            self._append_binding_section(
                rows, tr("input_settings.section.selection"),
                [lf.keymap.Action.DELETE_SELECTED], mode)

        if editing_rows:
            rows.append({
                "is_section": True,
                "section_title": tr("input_settings.section.editing"),
            })
            rows.extend(editing_rows)

        if mode == lf.keymap.ToolMode.GLOBAL:
            self._append_binding_section(
                rows, tr("input_settings.section.view"),
                self.BINDING_SECTIONS["view_global"], mode)
            self._append_binding_section(
                rows, tr("input_settings.section.tools"),
                self.BINDING_SECTIONS["tools_global"], mode)
            self._append_binding_section(
                rows, tr("input_settings.section.ui"),
                self.BINDING_SECTIONS["ui_global"], mode)
            self._append_binding_section(
                rows, tr("input_settings.section.sequencer"),
                self.BINDING_SECTIONS["sequencer_global"], mode)

        if mode == lf.keymap.ToolMode.GLOBAL:
            from .gallery_shortcuts import SHORTCUTS
            actions = [getattr(lf.keymap.Action, name) for name, *_ in SHORTCUTS if hasattr(lf.keymap.Action, name)]
            if actions:
                self._append_binding_section(rows, tr("preferences.gallery.shortcuts"), actions, mode)
        rows = self._filter_rows(rows, self._search)
        search_empty = not any(not row["is_section"] for row in rows)
        if search_empty != self._search_empty:
            self._search_empty = search_empty
            self._handle.dirty("binding_search_empty")
        self._handle.update_record_list("binding_rows", rows)

    def _binding_row_record(self, action, mode):
        tr = lf.ui.tr
        is_rebinding = (lf.keymap.is_capturing() and
                        self._rebinding_action == action and
                        self._rebinding_mode == mode)

        action_name = lf.keymap.get_action_name(action)
        action_val = str(action.value)
        mode_val = str(mode.value)

        if is_rebinding:
            if lf.keymap.is_waiting_for_double_click():
                desc_text = tr("input_settings.click_again_double")
            else:
                desc_text = self._capture_prompt(action)
            desc_class = "preferences-binding-desc preferences-capturing"
            button_action = "cancel"
            button_label = tr("input_settings.cancel")
            button_class = "btn--error"
        else:
            desc_text = lf.keymap.get_trigger_description(action, mode)
            desc_class = "preferences-binding-desc"
            conflict = lf.keymap.find_conflict_for_action(mode, action)
            if conflict is not None:
                other_name = lf.keymap.get_action_name(conflict["other_action"])
                desc_text = tr("input_settings.conflict_inline").format(
                    binding=desc_text,
                    action=other_name,
                )
                desc_class = "preferences-binding-desc preferences-conflict"
            button_action = "rebind"
            button_label = tr("input_settings.rebind")
            button_class = "btn--primary"

        return {
            "is_section": False,
            "section_title": "",
            "action_name": action_name,
            "desc_text": desc_text,
            "desc_class": desc_class,
            "button_action": button_action,
            "button_label": button_label,
            "button_class": button_class,
            "show_clear": (not lf.keymap.is_capturing() and
                           lf.keymap.get_trigger(action, mode) is not None),
            "clear_label": tr("input_settings.clear_binding"),
            "action_id": action_val,
            "mode_id": mode_val,
        }

    def _capture_prompt(self, action):
        tr = lf.ui.tr
        kinds = self._allowed_trigger_kinds(action)
        has_key = "key" in kinds
        has_button = "mouse_button" in kinds
        has_drag = "mouse_drag" in kinds
        has_scroll = "mouse_scroll" in kinds
        has_mouse = has_button or has_drag or has_scroll

        if has_key and not has_mouse:
            return tr("input_settings.press_key")
        if has_scroll and not has_key and not has_button and not has_drag:
            return tr("input_settings.scroll_wheel")
        if has_drag and has_button and not has_key and not has_scroll:
            return tr("input_settings.click_or_drag_mouse")
        if has_drag and not has_key and not has_button and not has_scroll:
            return tr("input_settings.drag_mouse")
        if has_button and not has_key and not has_drag and not has_scroll:
            return tr("input_settings.click_mouse")
        if has_key and has_mouse:
            return tr("input_settings.press_key_or_use_mouse")
        return tr("input_settings.press_key_or_click")

    def _allowed_trigger_kinds(self, action):
        try:
            return set(lf.keymap.get_allowed_trigger_kinds(action))
        except (AttributeError, TypeError, RuntimeError):
            return {"key", "mouse_button", "mouse_scroll", "mouse_drag"}

    # ── Event delegation ──────────────────────────────────────

    def _on_table_click(self, ev):
        target = ev.target()
        if target is None:
            return

        btn_action, action_id, mode_id = self._find_btn_action(target)
        if not btn_action:
            return

        try:
            action = lf.keymap.Action(action_id)
            mode = lf.keymap.ToolMode(mode_id)
        except (ValueError, KeyError):
            return

        if btn_action == "rebind":
            self._rebinding_action = action
            self._rebinding_mode = mode
            self._previous_trigger = lf.keymap.get_trigger(action, mode)
            lf.keymap.start_capture(mode, action)
            self._last_state_key = None
            self._dirty_owned()
        elif btn_action == "cancel":
            lf.keymap.cancel_capture()
            self._rebinding_action = None
            self._rebinding_mode = None
            self._previous_trigger = None
            self._last_state_key = None
            self._dirty_owned()
        elif btn_action == "clear":
            self._clear_pending_conflict()
            lf.keymap.clear_binding(mode, action)
            self._last_state_key = None
            self._rebuild_binding_rows(self.TOOL_MODES[self._selected_mode_idx])
            self._dirty_owned()

    def _find_btn_action(self, element):
        while element is not None:
            action = element.get_attribute("data-btn-action")
            if action:
                aid_str = element.get_attribute("data-action-id")
                mid_str = element.get_attribute("data-mode-id")
                if not aid_str or not mid_str:
                    return None, None, None
                try:
                    return action, int(aid_str), int(mid_str)
                except (ValueError, TypeError):
                    return None, None, None
            element = element.parent()
        return None, None, None
