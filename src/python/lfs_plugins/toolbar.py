# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport toolbars rendered from a retained RmlUI data model."""

import math
from _lfs_path_io import Path
from urllib.parse import quote

from .depth_view_controls import DepthViewControlsController
from .gt_compare_controls import GTCompareControlsController
from .histogram_support import histogram_mode_available
from .scrub_fields import ScrubFieldController, ScrubFieldSpec
from .selection_controls import SelectionControlsController
from .tools import ToolRegistry
from .transform_controls import TransformControlsController
from .ui import RuntimeState
from .viewport_export_controls import ViewportExportControlsController

try:
    from .ui import native_value as _native_store_value
except Exception:
    def _native_store_value(_field, fallback):
        return fallback


_TOOLBAR_HIDDEN_STATES = ("preparing", "starting", "running", "paused", "stopping", "completed", "finished", "stopped")
_RML_PATH_SAFE_CHARS = "/:._-~"
_OVERLAY_DOC_KEY_ATTR = "data-viewport-toolbar-doc-key"

_toolbar_controller = None
_MISSING = object()
_CROP_ROI_DEFAULT = 0.1
_CROP_ROI_GROWTH_DEFAULT = 0.0
_SEQUENCER_PANEL_ID = "native.sequencer"
_HISTOGRAM_PANEL_ID = "lfs.histogram"


def __lfs_after_reload__(runtime):
    from . import overlays

    if overlays._document_controller is not None:
        overlays._document_controller.reset()
    runtime.ui.request_redraw()


def _icon_src(icon_name):
    """Build icon src path relative to the RML document in assets/rmlui/."""
    if "." in icon_name:
        return f"../icon/{icon_name}"
    return f"../icon/{icon_name}.png"


def _tool_icon_src(tool_def):
    """Resolve builtin toolbar icons or plugin-provided toolbar icons."""
    plugin_path = getattr(tool_def, "plugin_path", "") or ""
    if plugin_path:
        candidate = Path(plugin_path) / "icons" / f"{tool_def.icon}.png"
        if candidate.exists():
            return quote(candidate.as_posix(), safe=_RML_PATH_SAFE_CHARS)
    return _icon_src(tool_def.icon)


def _tool_selected(tool_def, active_tool_id, context):
    selected_fn = getattr(tool_def, "selected", None)
    if callable(selected_fn):
        try:
            return bool(selected_fn(context))
        except Exception:
            return False
    return active_tool_id == tool_def.id


def _ui_label(key, fallback=""):
    if not key:
        return fallback or ""
    try:
        import lichtfeld as lf

        tr = getattr(lf.ui, "tr", None)
        if not callable(tr):
            return fallback or ""
        value = tr(key)
    except Exception:
        return fallback or ""
    if value and value != key:
        return value
    return fallback or ""


def _current_selected_node_types() -> tuple[str, ...]:
    try:
        import lichtfeld as lf

        get_scene = getattr(lf, "get_scene", None)
        scene = get_scene() if callable(get_scene) else None
        if scene is None:
            return ()
        selected_names = lf.get_selected_node_names() or []
        node_types: list[str] = []
        for name in selected_names:
            node = scene.get_node(name)
            node_type = getattr(getattr(node, "type", None), "name", "")
            if node_type:
                node_types.append(node_type)
        return tuple(node_types)
    except Exception:
        return ()


def _panel_enabled(panel_id):
    try:
        import lichtfeld as lf

        getter = getattr(getattr(lf, "ui", None), "is_panel_enabled", None)
        if callable(getter):
            return bool(getter(panel_id))
    except Exception:
        pass
    return False


def _bottom_dock_panel_space(panel_id):
    try:
        import lichtfeld as lf

        getter = getattr(getattr(lf, "ui", None), "get_panel", None)
        info = getter(panel_id) if callable(getter) else None
        return getattr(info, "space", None)
    except Exception:
        return None


def _bottom_dock_panel_selected(panel_id, visible):
    if not visible:
        return False
    try:
        import lichtfeld as lf

        panel_space = getattr(lf.ui, "PanelSpace", None)
        floating = getattr(panel_space, "FLOATING", None)
        active_getter = getattr(lf.ui, "get_bottom_dock_active_tab", None)
        active = active_getter() if callable(active_getter) else ""
        collapsed = getattr(lf.ui, "is_bottom_dock_collapsed", None)
        return (floating is not None and _bottom_dock_panel_space(panel_id) == floating) or (
            panel_id == active and not (callable(collapsed) and collapsed())
        )
    except Exception:
        return False


def _toggle_bottom_dock_panel(panel_id, visible, set_visible):
    import lichtfeld as lf

    activate = getattr(lf.ui, "activate_bottom_dock_tab", None)
    if not callable(activate):
        activate = getattr(lf.ui, "set_bottom_dock_active_tab", None)
    floating = getattr(getattr(lf.ui, "PanelSpace", None), "FLOATING", None)
    if _bottom_dock_panel_selected(panel_id, visible):
        set_visible(False)
        return
    if not visible:
        set_visible(True)
    if callable(activate) and (floating is None or _bottom_dock_panel_space(panel_id) != floating):
        activate(panel_id)


def _point_cloud_forced():
    import lichtfeld as lf

    getter = getattr(lf.ui, "is_point_cloud_forced", None)
    try:
        return bool(getter()) if callable(getter) else False
    except Exception:
        return False


def _crop_roi_param_state():
    """Return (available, LR scale, loss weight, growth inside, crop at end) from the live parameter owner."""
    try:
        import lichtfeld as lf

        getter = getattr(lf, "optimization_params", None)
        params = getter() if callable(getter) else None
        unavailable = (False, _CROP_ROI_DEFAULT, _CROP_ROI_DEFAULT, _CROP_ROI_GROWTH_DEFAULT, False)
        if params is None:
            return unavailable
        has_params = getattr(params, "has_params", None)
        if callable(has_params) and not has_params():
            return unavailable

        lr_scale = float(params.cropbox_lr_scale)
        loss_weight = float(params.cropbox_loss_weight)
        growth_inside = float(params.cropbox_growth_inside)
        crop_at_end = bool(params.get("crop_to_cropbox"))
        if not all(math.isfinite(value) for value in (lr_scale, loss_weight, growth_inside)):
            return unavailable
        return True, lr_scale, loss_weight, growth_inside, crop_at_end
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return False, _CROP_ROI_DEFAULT, _CROP_ROI_DEFAULT, _CROP_ROI_GROWTH_DEFAULT, False


def _button_record(button_id, action, value, icon_src, *,
                   tooltip_key="", tooltip_text="", action_id="",
                   selected=False, enabled=True,
                   separator_before=False, label=""):
    enabled = bool(enabled)
    record = {
        "button_id": button_id,
        "action": action,
        "value": value,
        "icon_src": icon_src,
        "label": label,
        "tooltip_key": tooltip_key,
        "tooltip_text": _ui_label(tooltip_key, tooltip_text),
        "action_id": action_id,
        "selected": selected,
        "enabled": enabled,
        "opacity": "1" if enabled else "0.25",
        "separator_before": bool(separator_before),
    }
    return record

class _GizmoToolbarController:
    _TOOL_LOCALE_KEYS = {
        "builtin.select": "toolbar.selection",
        "builtin.translate": "toolbar.translate",
        "builtin.rotate": "toolbar.rotate",
        "builtin.scale": "toolbar.scale",
        "builtin.mirror": "toolbar.mirror",
        "builtin.cropbox": "toolbar.crop_box",
        "builtin.roi": "tool_defs.roi",
        "builtin.crop": "tool_defs.crop",
        "builtin.align": "toolbar.align_3point",
        "builtin.scale_distance": "toolbar.scale_distance",
    }

    _TOOL_ACTIONS = {
        "builtin.select": "TOOL_SELECT",
        "builtin.translate": "TOOL_TRANSLATE",
        "builtin.rotate": "TOOL_ROTATE",
        "builtin.scale": "TOOL_SCALE",
        "builtin.mirror": "TOOL_MIRROR",
        "builtin.align": "TOOL_ALIGN",
        "builtin.scale_distance": "TOOL_SCALE_DISTANCE",
    }

    _SUBMODE_LOCALE_KEYS = {
        "builtin.select:centers": "toolbar.brush_selection",
        "builtin.select:rectangle": "toolbar.rect_selection",
        "builtin.select:polygon": "toolbar.polygon_selection",
        "builtin.select:lasso": "toolbar.lasso_selection",
        "builtin.select:rings": "toolbar.ring_selection",
        "builtin.select:color": "toolbar.color_selection",
        "builtin.select:box": "toolbar.box_selection",
        "builtin.select:sphere": "toolbar.sphere_selection",
        "builtin.translate:local": "toolbar.local_space",
        "builtin.translate:world": "toolbar.world_space",
        "builtin.translate:selection": "toolbar.selection_transform",
        "builtin.translate:individual": "toolbar.individual_transform",
        "builtin.rotate:local": "toolbar.local_space",
        "builtin.rotate:world": "toolbar.world_space",
        "builtin.rotate:selection": "toolbar.selection_transform",
        "builtin.rotate:individual": "toolbar.individual_transform",
        "builtin.scale:local": "toolbar.local_space",
        "builtin.scale:world": "toolbar.world_space",
        "builtin.scale:selection": "toolbar.selection_transform",
        "builtin.scale:individual": "toolbar.individual_transform",
        "builtin.mirror:x": "toolbar.mirror_x",
        "builtin.mirror:y": "toolbar.mirror_y",
        "builtin.mirror:z": "toolbar.mirror_z",
    }

    _SELECTION_MODE_ACTIONS = {
        "centers": "SELECT_MODE_CENTERS",
        "rectangle": "SELECT_MODE_RECTANGLE",
        "polygon": "SELECT_MODE_POLYGON",
        "lasso": "SELECT_MODE_LASSO",
        "rings": "SELECT_MODE_RINGS",
        "color": "SELECT_MODE_COLOR",
        "box": "SELECT_MODE_BOX",
        "sphere": "SELECT_MODE_SPHERE",
    }

    _PIVOT_LOCALE_KEYS = {
        "origin": "toolbar.origin_pivot",
        "bounds": "toolbar.bounds_center_pivot",
    }

    _TRANSFORM_TOOL_IDS = {"builtin.translate", "builtin.rotate", "builtin.scale"}
    _MIRROR_TOOL_ID = "builtin.mirror"
    _ALIGN_TOOL_ID = "builtin.align"
    _SCALE_DISTANCE_TOOL_ID = "builtin.scale_distance"
    _CROP_TOOL_ID = "builtin.cropbox"
    # Before training, the dataset point cloud has an ROI tool (builtin.cropbox resolves to it) and a Crop tool.
    _ROI_TOOL_ID = "builtin.roi"
    _POINT_CROP_TOOL_ID = "builtin.crop"
    _CROP_TOOL_IDS = {_CROP_TOOL_ID, _ROI_TOOL_ID, _POINT_CROP_TOOL_ID}
    _HORIZONTAL_TOOL_IDS = {"builtin.select", _MIRROR_TOOL_ID, _ALIGN_TOOL_ID, _SCALE_DISTANCE_TOOL_ID, *_CROP_TOOL_IDS, *_TRANSFORM_TOOL_IDS}
    _TRANSFORM_SPACE_IDS = {"local": 0, "world": 1}
    _MULTI_TRANSFORM_MODE_IDS = {"selection": 0, "individual": 1}
    _PIVOT_IDS = {"origin": 0, "bounds": 1}
    _CROP_OBJECT_SHAPES = ("box", "ellipsoid", "polygon")
    _CROP_SHAPE_NODE_TYPES = {"box": "CROPBOX", "ellipsoid": "ELLIPSOID", "polygon": "CROP_POLYGON"}
    _CROP_ROI_ACCESSORS = {"CROPBOX": "cropbox", "CROP_POLYGON": "crop_polygon"}
    _CROP_TRANSFORM_GIZMOS = ("translate", "rotate", "scale")
    _SELECTION_VOLUME_MODES = {"box", "sphere"}

    def __init__(self):
        self.reset()

    def reset(self):
        self._was_hidden = False
        self._was_empty = False

    def _active_selection_submode(self):
        import lichtfeld as lf

        active_submode = _native_store_value("active_submode", _MISSING)
        if active_submode is _MISSING:
            get_active_submode = getattr(lf.ui, "get_active_submode", None)
            active_submode = get_active_submode() if callable(get_active_submode) else ""
        return active_submode or ""

    def _selection_volume_active(self, active_tool_id):
        return (
            active_tool_id == "builtin.select"
            and self._active_selection_submode() in self._SELECTION_VOLUME_MODES
        )

    def snapshot(self, crop_roi_settings_open=False, numeric_overlay_available=True):
        import lichtfeld as lf
        from .op_context import get_context

        restore_guard_getter = getattr(
            lf.ui, "consume_tool_restore_guard", None
        )
        restore_guard = (
            restore_guard_getter() if callable(restore_guard_getter) else False
        )
        ToolRegistry.sync_native_active()
        crop_enable_buttons = self._build_crop_enable_records()
        crop_settings_buttons = self._build_crop_settings_records(
            crop_roi_settings_open
        )
        hidden = RuntimeState.trainer_state.value in _TOOLBAR_HIDDEN_STATES
        if hidden:
            if not self._was_hidden and not restore_guard:
                ToolRegistry.clear_active()
            self._was_hidden = True
            return {
                "show_transform_toolbar": False,
                "show_mirror_toolbar": False,
                "show_align_toolbar": False,
                "show_scale_distance_toolbar": False,
                "show_crop_numeric_controls": False,
                "show_crop_toolbar": bool(crop_enable_buttons),
                "show_crop_edit_controls": False,
                "show_crop_enable_separator": False,
                "show_selection_volume_gizmos": False,
                "show_transform_space_controls": False,
                "show_transform_pivot_controls": False,
                "selection_group_buttons": [],
                "selection_mode_buttons": [],
                "selection_volume_gizmo_buttons": [],
                "transform_group_buttons": [],
                "transform_tool_buttons": [],
                "mirror_group_buttons": [],
                "crop_group_buttons": [],
                "crop_enable_buttons": crop_enable_buttons,
                "crop_settings_buttons": crop_settings_buttons,
                "crop_object_buttons": [],
                "crop_transform_buttons": [],
                "crop_action_buttons": [],
                "align_action_buttons": [],
                "gizmo_buttons": [],
                "submode_buttons": [],
                "pivot_buttons": [],
            }

        self._was_hidden = False

        # When the scene is empty (New Project), clear any lingering active
        # tool so the toolbar doesn't show a tool as selected that can't
        # actually be used on an empty scene.
        get_content_type = getattr(lf.ui, "get_content_type", None)
        if callable(get_content_type) and get_content_type() == "empty":
            if not self._was_empty and not restore_guard:
                ToolRegistry.clear_active()
            self._was_empty = True
        else:
            self._was_empty = False

        context = get_context()
        active_tool_id = _native_store_value("active_tool", _MISSING)
        if active_tool_id is _MISSING:
            active_tool_id = lf.ui.get_active_tool() or ""
        else:
            active_tool_id = active_tool_id or ""
        selected_getter = getattr(lf, "get_selected_node_names", None)
        try:
            selected_nodes = tuple(selected_getter() or []) if callable(selected_getter) else ()
        except Exception:
            selected_nodes = ()
        tool_defs = ToolRegistry.get_all()
        tool_def = ToolRegistry.get(active_tool_id) if active_tool_id else None
        select_tool_def = ToolRegistry.get("builtin.select")
        mirror_tool_def = ToolRegistry.get(self._MIRROR_TOOL_ID)
        pre_training = _point_cloud_forced()
        crop_tool_def = ToolRegistry.get(self._ROI_TOOL_ID if pre_training else self._CROP_TOOL_ID)

        transform_tool_defs = [
            tool_def_item
            for tool_def_item in tool_defs
            if getattr(tool_def_item, "id", "") in self._TRANSFORM_TOOL_IDS
        ]
        gizmo_buttons = [
            self._tool_button_record(tool_def_item, active_tool_id, context)
            for tool_def_item in tool_defs
            if (
                tool_def_item.id != "builtin.select" and
                tool_def_item.id != self._MIRROR_TOOL_ID and
                tool_def_item.id not in {self._CROP_TOOL_ID, self._ROI_TOOL_ID} and
                (tool_def_item.id != self._POINT_CROP_TOOL_ID or pre_training) and
                tool_def_item.id not in self._TRANSFORM_TOOL_IDS
            )
        ]
        selection_group_buttons, selection_mode_buttons = self._build_selection_records(
            select_tool_def,
            active_tool_id,
            context,
        )
        transform_group_buttons, transform_tool_buttons = self._build_transform_records(
            transform_tool_defs,
            active_tool_id,
            context,
        )
        mirror_group_buttons = self._build_mirror_records(mirror_tool_def, active_tool_id, context)
        crop_group_buttons = self._build_crop_group_records(crop_tool_def, active_tool_id, context)
        crop_tool_active = active_tool_id in self._CROP_TOOL_IDS
        crop_numeric_visible = numeric_overlay_available and crop_tool_active and self._crop_numeric_controls_visible(selected_nodes)
        selection_volume_active = self._selection_volume_active(active_tool_id)
        crop_object_buttons = self._build_crop_object_records(active_tool_id) if crop_tool_active else []
        crop_transform_buttons = self._build_crop_transform_records(active_tool_id) if crop_tool_active else []
        crop_action_buttons = self._build_crop_action_records(active_tool_id) if crop_tool_active else []
        alignment = lf.ui.get_model_alignment_state()
        model_alignment = alignment.active
        align_tool_active = model_alignment or active_tool_id == self._ALIGN_TOOL_ID
        align_action_buttons = self._build_model_alignment_records(alignment) if model_alignment else (
            self._build_align_action_records(active_tool_id) if align_tool_active else []
        )
        scale_distance_tool_active = active_tool_id == self._SCALE_DISTANCE_TOOL_ID
        selection_volume_gizmo_buttons = self._build_selection_volume_gizmo_records(active_tool_id)
        multi_transform_selection = active_tool_id in self._TRANSFORM_TOOL_IDS and len(selected_nodes) > 1
        submode_buttons = self._build_submode_records(active_tool_id, tool_def, multi_transform_selection)
        pivot_buttons = self._build_pivot_records(tool_def)

        state = {
            "show_transform_toolbar": (
                active_tool_id in self._TRANSFORM_TOOL_IDS and
                not selected_nodes and
                bool(transform_group_buttons) and
                bool(transform_tool_buttons)
            ),
            "show_mirror_toolbar": active_tool_id == self._MIRROR_TOOL_ID and bool(submode_buttons),
            "show_align_toolbar": align_tool_active and bool(align_action_buttons),
            "show_scale_distance_toolbar": scale_distance_tool_active,
            "show_crop_numeric_controls": crop_numeric_visible,
            "show_crop_toolbar": not crop_numeric_visible and (bool(crop_enable_buttons) or (crop_tool_active and bool(crop_object_buttons))),
            "show_crop_edit_controls": crop_tool_active and not crop_numeric_visible and bool(crop_object_buttons),
            "show_crop_enable_separator": bool(crop_enable_buttons) and crop_tool_active and not crop_numeric_visible,
            "show_selection_volume_gizmos": selection_volume_active and bool(selection_volume_gizmo_buttons),
            "show_transform_space_controls": active_tool_id in self._TRANSFORM_TOOL_IDS and bool(submode_buttons),
            "show_transform_pivot_controls": active_tool_id in self._TRANSFORM_TOOL_IDS and bool(pivot_buttons),
            "selection_group_buttons": selection_group_buttons,
            "selection_mode_buttons": selection_mode_buttons,
            "selection_volume_gizmo_buttons": selection_volume_gizmo_buttons,
            "transform_group_buttons": transform_group_buttons,
            "transform_tool_buttons": transform_tool_buttons,
            "mirror_group_buttons": mirror_group_buttons,
            "crop_group_buttons": crop_group_buttons,
            "crop_enable_buttons": crop_enable_buttons,
            "crop_settings_buttons": crop_settings_buttons,
            "crop_object_buttons": crop_object_buttons,
            "crop_transform_buttons": crop_transform_buttons,
            "crop_action_buttons": crop_action_buttons,
            "align_action_buttons": align_action_buttons,
            "gizmo_buttons": gizmo_buttons,
            "submode_buttons": submode_buttons,
            "pivot_buttons": pivot_buttons,
        }
        if model_alignment:
            return {
                **{key: [] if isinstance(value, list) else False for key, value in state.items()},
                "show_align_toolbar": True,
                "show_model_alignment_toolbar": True,
                "align_action_buttons": align_action_buttons,
            }
        return state

    def _tool_button_record(self, tool_def, active_tool_id, context):
        tooltip_key = self._TOOL_LOCALE_KEYS.get(tool_def.id, "")
        return _button_record(
            f"tool-{tool_def.id}",
            "tool",
            tool_def.id,
            _tool_icon_src(tool_def),
            tooltip_key=tooltip_key,
            tooltip_text=tool_def.label,
            action_id=self._TOOL_ACTIONS.get(tool_def.id, ""),
            selected=_tool_selected(tool_def, active_tool_id, context),
            enabled=tool_def.can_activate(context),
        )

    def _build_selection_records(self, tool_def, active_tool_id, context):
        import lichtfeld as lf

        if tool_def is None or not tool_def.submodes:
            return [], []

        enabled = tool_def.can_activate(context)
        active_submode = _native_store_value("active_submode", _MISSING)
        if active_submode is _MISSING:
            get_active_submode = getattr(lf.ui, "get_active_submode", None)
            active_submode = get_active_submode() if callable(get_active_submode) else ""
        active_submode = active_submode or ""
        if active_tool_id == "builtin.select" and not active_submode:
            active_submode = tool_def.submodes[0].id
            set_selection_mode = getattr(lf.ui, "set_selection_mode", None)
            if callable(set_selection_mode):
                set_selection_mode(active_submode, mark_session_dirty=False)

        mode_buttons = []
        for mode in tool_def.submodes:
            tooltip_key = self._SUBMODE_LOCALE_KEYS.get(f"builtin.select:{mode.id}", "")
            selected = active_tool_id == "builtin.select" and active_submode == mode.id
            mode_buttons.append(
                _button_record(
                    f"selection-{mode.id}",
                    "selection_mode",
                    mode.id,
                    _icon_src(mode.icon) if mode.icon else "",
                    tooltip_key=tooltip_key,
                    tooltip_text=mode.label,
                    action_id=self._SELECTION_MODE_ACTIONS.get(mode.id, ""),
                    selected=selected,
                    enabled=enabled,
                )
            )

        if histogram_mode_available(context):
            mode_buttons.append(
                _button_record(
                    "selection-histogram",
                    "toggle_histogram",
                    _HISTOGRAM_PANEL_ID,
                    _icon_src("histogram.png"),
                    tooltip_key="toolbar.histogram",
                    tooltip_text="Histogram",
                    selected=_panel_enabled(_HISTOGRAM_PANEL_ID),
                    enabled=enabled,
                )
            )

        group_button = _button_record(
            "group-selection",
            "tool",
            "builtin.select",
            _tool_icon_src(tool_def),
            tooltip_key=self._TOOL_LOCALE_KEYS.get(tool_def.id, ""),
            tooltip_text=tool_def.label,
            action_id="TOOL_SELECT",
            selected=active_tool_id == "builtin.select",
            enabled=enabled,
        )
        return [group_button], mode_buttons

    def _build_transform_records(self, tool_defs, active_tool_id, context):
        if not tool_defs:
            return [], []

        tool_buttons = [
            self._tool_button_record(tool_def, active_tool_id, context)
            for tool_def in tool_defs
        ]
        active_button = next((b for b in tool_buttons if b["selected"]), None)
        fallback = next((b for b in tool_buttons if b["enabled"]), tool_buttons[0])
        display_button = active_button or fallback
        group_button = _button_record(
            "group-transform",
            "tool",
            display_button["value"],
            display_button["icon_src"],
            tooltip_key="toolbar.transform_tools",
            tooltip_text="Transform Tools",
            action_id=display_button["action_id"],
            selected=active_button is not None,
            enabled=any(b["enabled"] for b in tool_buttons),
        )
        return [group_button], tool_buttons

    def _build_mirror_records(self, tool_def, active_tool_id, context):
        if tool_def is None:
            return []
        return [
            _button_record(
                "group-mirror",
                "tool",
                self._MIRROR_TOOL_ID,
                _tool_icon_src(tool_def),
                tooltip_key=self._TOOL_LOCALE_KEYS.get(self._MIRROR_TOOL_ID, ""),
                tooltip_text=tool_def.label,
                action_id=self._TOOL_ACTIONS.get(self._MIRROR_TOOL_ID, ""),
                selected=active_tool_id == self._MIRROR_TOOL_ID,
                enabled=tool_def.can_activate(context),
            )
        ]

    def _build_crop_group_records(self, tool_def, active_tool_id, context):
        if tool_def is None:
            return []
        return [
            _button_record(
                "group-crop",
                "tool",
                tool_def.id,
                _tool_icon_src(tool_def),
                tooltip_key=self._TOOL_LOCALE_KEYS.get(tool_def.id, ""),
                tooltip_text=tool_def.label,
                selected=active_tool_id == tool_def.id,
                enabled=tool_def.can_activate(context),
            )
        ]

    def _crop_numeric_controls_visible(self, selected_nodes):
        import lichtfeld as lf

        if len(selected_nodes) != 1:
            return False
        get_scene = getattr(lf, "get_scene", None)
        scene = get_scene() if callable(get_scene) else None
        node = scene.get_node(selected_nodes[0]) if scene else None
        expected_type = self._CROP_SHAPE_NODE_TYPES.get(self._active_crop_shape(), "CROPBOX")
        return node is not None and self._node_type_name(node) == expected_type

    def _build_crop_object_records(self, active_tool_id):
        active = active_tool_id in self._CROP_TOOL_IDS
        active_shape = self._active_crop_shape() if active else "box"
        records = [
            _button_record(
                "crop-object-box",
                "crop_object",
                "box",
                _icon_src("cropbox"),
                tooltip_key="toolbar.crop_box",
                tooltip_text="Crop Box",
                selected=active and active_shape == "box",
                enabled=active,
            ),
            _button_record(
                "crop-object-ellipsoid",
                "crop_object",
                "ellipsoid",
                _icon_src("sphere"),
                tooltip_key="toolbar.ellipsoid",
                tooltip_text="Ellipsoid",
                selected=active and active_shape == "ellipsoid",
                enabled=active,
            ),
            _button_record(
                "crop-object-polygon",
                "crop_object",
                "polygon",
                _icon_src("polygon"),
                tooltip_key="toolbar.crop_polygon",
                tooltip_text="Crop Polygon",
                selected=active and active_shape == "polygon",
                enabled=active,
            ),
        ]
        # Training uses a box or polygon ROI only.
        if active_tool_id == self._ROI_TOOL_ID:
            records = [record for record in records if record["value"] != "ellipsoid"]
        return records

    def _build_crop_transform_records(self, active_tool_id):
        import lichtfeld as lf

        active = active_tool_id in self._CROP_TOOL_IDS
        active_gizmo = lf.ui.get_gizmo_type() if active and hasattr(lf.ui, "get_gizmo_type") else ""
        if active and not active_gizmo:
            active_gizmo = "translate"
        return self._build_gizmo_operation_records(active, active_gizmo)

    def _build_gizmo_operation_records(self, active, active_gizmo):
        specs = (
            ("translate", "translation", "toolbar.translate", "Translate"),
            ("rotate", "rotation", "toolbar.rotate", "Rotate"),
            ("scale", "scaling", "toolbar.scale", "Bounds"),
        )
        return [
            _button_record(
                f"crop-transform-{mode}",
                "crop_transform",
                mode,
                _icon_src(icon),
                tooltip_key=tooltip_key,
                tooltip_text=label,
                selected=active and active_gizmo == mode,
                enabled=active,
            )
            for mode, icon, tooltip_key, label in specs
        ]

    def _build_selection_volume_gizmo_records(self, active_tool_id):
        if not self._selection_volume_active(active_tool_id):
            return []
        import lichtfeld as lf

        active_gizmo = ""
        if hasattr(lf.ui, "get_crop_tool_operation"):
            active_gizmo = lf.ui.get_crop_tool_operation()
        return self._build_gizmo_operation_records(True, active_gizmo or "scale")

    def _resolve_selected_cropbox(self, roi_only=False):
        import lichtfeld as lf

        try:
            get_content_type = getattr(lf.ui, "get_content_type", None)
            if not callable(get_content_type) or get_content_type() != "dataset":
                return None

            get_scene = getattr(lf, "get_scene", None)
            get_selected = getattr(lf, "get_selected_node_names", None)
            if not callable(get_scene) or not callable(get_selected):
                return None

            selected_names = tuple(get_selected() or ())
            if len(selected_names) != 1:
                return None

            scene = get_scene()
            if scene is None:
                return None
            get_node = getattr(scene, "get_node", None)
            if not callable(get_node):
                return None

            visited = set()

            def find_cropbox(node):
                if node is None:
                    return None
                node_id = getattr(node, "id", None)
                if node_id is not None:
                    if node_id in visited:
                        return None
                    visited.add(node_id)

                # The training region is the model's crop box or crop polygon; roi_only skips a point cloud's Crop.
                accessor = self._CROP_ROI_ACCESSORS.get(self._node_type_name(node))
                if accessor:
                    get_volume = getattr(node, accessor, None)
                    volume = get_volume() if callable(get_volume) else None
                    if volume is not None and (not roi_only or getattr(volume, "role", "primary") == "primary"):
                        return node, volume

                for child_id in getattr(node, "children", []) or []:
                    child = self._scene_node_by_id(scene, child_id)
                    resolved = find_cropbox(child)
                    if resolved is not None:
                        return resolved
                return None

            return find_cropbox(get_node(selected_names[0]))
        except Exception:
            return None

    def cropbox_toolbar_signature(self, roi_only=False):
        resolved = self._resolve_selected_cropbox(roi_only=roi_only)
        if resolved is None:
            return None
        node, cropbox = resolved
        return (
            getattr(node, "name", ""),
            bool(cropbox.enabled),
            *_crop_roi_param_state(),
        )

    def _build_crop_enable_records(self):
        resolved = self._resolve_selected_cropbox()
        if resolved is None:
            return []
        node, cropbox = resolved
        polygon = self._node_type_name(node) == "CROP_POLYGON"
        return [
            _button_record(
                "crop-enabled",
                "crop_toggle_enabled",
                "",
                _icon_src("scene/visible"),
                tooltip_key="toolbar.enable_crop_polygon" if polygon else "toolbar.enable_crop_box",
                tooltip_text="Enable Crop Polygon" if polygon else "Enable Crop Box",
                selected=bool(cropbox.enabled),
            )
        ]

    def _build_crop_settings_records(self, settings_open):
        if self._resolve_selected_cropbox(roi_only=True) is None:
            return []
        return [
            _button_record(
                "crop-roi-settings",
                "toggle_crop_roi_settings",
                "",
                _icon_src("settings"),
                tooltip_key="toolbar.crop_roi_settings",
                tooltip_text="ROI Settings",
                selected=bool(settings_open),
            )
        ]

    def _build_model_alignment_records(self, alignment):
        import lichtfeld as lf

        linked = alignment.linked
        can_swap = alignment.can_swap_roles
        can_delete = alignment.can_delete_pair
        preview = alignment.preview
        cancel = ("cancel", "align.cancel_session", "Cancel", "scene/x", "", False, True)
        if preview:
            exit_preview = _ui_label("align.edit_points", "Exit preview")
            records = [
                _button_record("align-preview", "model_alignment_preview", "", _icon_src("scene/hidden"),
                               tooltip_key="align.edit_points", tooltip_text=exit_preview,
                               selected=True, enabled=True),
                _button_record("align-apply", "model_alignment_apply", "", _icon_src("check"),
                               tooltip_key="align.apply_preview", tooltip_text="Apply alignment and exit.",
                               enabled=True),
            ]
            wipe = alignment.display_mode == lf.ui.ModelAlignmentDisplayMode.WIPE
            link_tooltip = ("align.wipe_camera" if wipe else
                            "align.unlink_cameras" if linked else "align.link_cameras_help")
            controls = (
                ("separate", "align.separate", "Separate", "layout-columns", "",
                 alignment.display_mode == lf.ui.ModelAlignmentDisplayMode.SEPARATE, True),
                ("left", "align.composite_left", "Overlay left", "alignment-overlay-left", "",
                 alignment.display_mode == lf.ui.ModelAlignmentDisplayMode.OVERLAY_LEFT, True),
                ("right", "align.composite_right", "Overlay right", "alignment-overlay-right", "",
                 alignment.display_mode == lf.ui.ModelAlignmentDisplayMode.OVERLAY_RIGHT, True),
                ("wipe", "align.wipe", "Drag the divider to compare both models from one camera.", "action/wipe", "",
                 wipe, True),
                ("link", link_tooltip, "Link cameras", "link", "",
                 linked, not wipe),
                cancel,
            )
        else:
            running = alignment.auto_running
            records = [
                _button_record("align-auto", "model_alignment_auto", "", _icon_src("action/align-models"),
                               tooltip_key="align.auto_stop" if running else "align.auto",
                               tooltip_text="Stop the search" if running else "Align automatically",
                               selected=running, enabled=True),
                _button_record("align-preview", "model_alignment_preview", "", _icon_src("scene/visible"),
                               tooltip_key="align.preview", tooltip_text="Preview alignment",
                               enabled=alignment.can_apply),
                _button_record("align-pairs", "model_alignment_pairs", "", _icon_src("layout-list"),
                               tooltip_key="align.pair_choose", tooltip_text="Choose a matching pair",
                               enabled=alignment.has_pairs, separator_before=True),
                _button_record("align-clear", "model_alignment_clear", "", _icon_src("reset"),
                               tooltip_key="align.clear", tooltip_text="Clear", enabled=True),
            ]
            controls = (
                ("swap", "align.swap_roles" if can_swap else "align.swap_unavailable", "Swap the fixed and moving models",
                 "ui/swap", "", False, can_swap),
                ("delete", "align.delete_pair", "Delete selected pair", "scene/trash", "", False, can_delete),
                cancel,
            )
        return records + [
            _button_record(f"model-alignment-{action}", "model_alignment_control", action,
                           _icon_src(icon) if icon else "", tooltip_key=key, tooltip_text=fallback,
                           label=label, selected=selected, enabled=enabled,
                           separator_before=action == "cancel" or (preview and action in ("separate", "link")))
            for action, key, fallback, icon, label, selected, enabled in controls
        ]

    def _build_align_action_records(self, active_tool_id):
        import lichtfeld as lf

        active = active_tool_id == self._ALIGN_TOOL_ID
        can_apply = active and lf.ui.can_apply_align()
        auto_level = lf.ui.get_auto_level_active()
        next_direction = auto_level and lf.ui.get_align_preview()
        records = [
            _button_record(
                "align-auto-level", "align_auto_level", "", _icon_src("action/level"),
                tooltip_key="align.auto_level_next" if next_direction else "align.auto_level",
                tooltip_text="Try the next floor direction" if next_direction else "Level automatically",
                label=_ui_label("align.auto_level_label", "Auto level"),
                selected=auto_level, enabled=active and lf.ui.can_auto_level(),
            ),
            _button_record(
                "align-preview", "align_toggle_preview", "", _icon_src("scene/visible"),
                tooltip_key="align.preview", tooltip_text="Preview alignment",
                label=_ui_label("align.preview", "Preview alignment"),
                selected=lf.ui.get_align_preview(), enabled=active and can_apply,
            ),
            _button_record(
                "align-apply",
                "align_apply",
                "",
                _icon_src("check"),
                tooltip_key="align.apply",
                tooltip_text="Apply",
                enabled=active and can_apply,
            ),
            _button_record(
                "align-clear",
                "align_clear",
                "",
                _icon_src("reset"),
                tooltip_key="align.clear",
                tooltip_text="Clear",
                enabled=active,
            ),
        ]

        return records + [
            _button_record(
                "align-snap",
                "align_toggle_snap",
                "",
                _icon_src("action/axis-snap"),
                tooltip_key="align.snap",
                tooltip_text="Axis snap",
                label=_ui_label("align.snap", "Axis snap"),
                selected=lf.ui.get_align_axis_snap(),
                enabled=active and not auto_level,
            ),
            _button_record(
                "align-edge-to-axis",
                "align_toggle_edge_to_axis",
                "",
                _icon_src("action/edge-x"),
                tooltip_key="align.edge_to_axis",
                tooltip_text="Levels the plane, then turns edge 1 to 2 toward the red X arrow. Use Preview to compare.",
                label=_ui_label("align.edge_label", "1 → 2 along X"),
                selected=lf.ui.get_align_edge_to_axis(),
                enabled=active and not auto_level,
            ),
        ]

    def _build_crop_action_records(self, active_tool_id):
        import lichtfeld as lf

        active = active_tool_id in self._CROP_TOOL_IDS
        # The ROI only bounds training: its check commits the edit instead of removing points.
        roi = active_tool_id == self._ROI_TOOL_ID
        get_inverse = getattr(lf.ui, "get_crop_tool_inverse", None)
        inverse = get_inverse() if active and callable(get_inverse) else None
        return [
            _button_record(
                "crop-fit",
                "crop_fit",
                "",
                _icon_src("arrows-maximize"),
                tooltip_key="scene.fit_to_scene",
                tooltip_text="Fit to Scene",
                enabled=active,
            ),
            _button_record(
                "crop-trim",
                "crop_trim",
                "",
                _icon_src("arrows-minimize"),
                tooltip_key="scene.fit_to_scene_trimmed",
                tooltip_text="Fit to Scene (Trimmed)",
                enabled=active,
            ),
            _button_record(
                "crop-reset",
                "crop_reset",
                "",
                _icon_src("reset"),
                tooltip_key="scene.reset_crop",
                tooltip_text="Reset",
                enabled=active,
            ),
            _button_record(
                "crop-invert",
                "crop_toggle_inverse",
                "",
                _icon_src("select-invert"),
                tooltip_key="toolbar.invert_crop",
                tooltip_text="Invert Crop",
                selected=bool(inverse),
                enabled=inverse is not None,
            ),
            _button_record(
                "crop-apply",
                "crop_apply",
                "",
                _icon_src("check"),
                tooltip_key="context_menu.confirm" if roi else "common.apply",
                tooltip_text="Confirm" if roi else "Apply",
                action_id="APPLY_CROP_BOX",
                enabled=active,
            ),
            _button_record(
                "crop-delete",
                "crop_delete",
                "",
                _icon_src("scene/trash"),
                tooltip_key="scene.delete",
                tooltip_text="Delete",
                enabled=active,
                separator_before=True,
            ),
        ]

    @staticmethod
    def _node_type_name(node):
        node_type = getattr(node, "type", None)
        type_name = getattr(node_type, "name", None)
        if type_name:
            return str(type_name).upper()
        text = str(node_type)
        if "." in text:
            text = text.rsplit(".", 1)[-1]
        return text.upper()

    @staticmethod
    def _scene_node_by_id(scene, node_id):
        getter = getattr(scene, "get_node_by_id", None)
        return getter(node_id) if callable(getter) else None

    def _crop_shape_for_existing_selection(self):
        try:
            import lichtfeld as lf

            scene_getter = getattr(lf, "get_scene", None)
            selected_getter = getattr(lf, "get_selected_node_names", None)
            if not callable(scene_getter) or not callable(selected_getter):
                return None
            scene = scene_getter()
            if scene is None:
                return None
            get_node = getattr(scene, "get_node", None)
            if not callable(get_node):
                return None

            def shape_for_node(node):
                type_name = self._node_type_name(node)
                if type_name == "ELLIPSOID":
                    return "ellipsoid"
                if type_name == "CROPBOX":
                    return "box"
                if type_name == "CROP_POLYGON":
                    return "polygon"
                for child_id in getattr(node, "children", []) or []:
                    child = self._scene_node_by_id(scene, child_id)
                    if child is None:
                        continue
                    child_shape = shape_for_node(child)
                    if child_shape:
                        return child_shape
                return None

            for name in selected_getter() or []:
                shape = shape_for_node(get_node(name))
                if shape:
                    return shape
        except Exception:
            pass
        return None

    def _active_crop_shape(self, infer_selection_shape=False):
        if infer_selection_shape:
            shape = self._crop_shape_for_existing_selection()
            if shape in self._CROP_OBJECT_SHAPES:
                return shape
        try:
            import lichtfeld as lf

            get_shape = getattr(lf.ui, "get_crop_tool_shape", None)
            if callable(get_shape):
                shape = get_shape()
                if shape in self._CROP_OBJECT_SHAPES:
                    return shape
        except Exception:
            pass
        return "box"

    def _activate_crop_tool(self, gizmo_type="translate", infer_selection_shape=True):
        import lichtfeld as lf

        # Shape and gizmo changes keep the active role's tool; the volume add commands read it.
        active_tool_id = lf.ui.get_active_tool()
        tool_id = active_tool_id if active_tool_id in self._CROP_TOOL_IDS else self._CROP_TOOL_ID
        shape = self._active_crop_shape(infer_selection_shape)
        if infer_selection_shape:
            set_shape = getattr(lf.ui, "set_crop_tool_shape", None)
            if callable(set_shape):
                set_shape(shape)
        selected_getter = getattr(lf, "get_selected_node_names", None)
        selected = (selected_getter() or []) if callable(selected_getter) else []
        if shape == "box" and selected:
            add_cropbox = getattr(lf.ui, "add_cropbox", None)
            if callable(add_cropbox):
                add_cropbox(selected[0])
        elif shape == "ellipsoid" and selected:
            add_ellipsoid = getattr(lf.ui, "add_ellipsoid", None)
            if callable(add_ellipsoid):
                add_ellipsoid(selected[0])
        elif shape == "polygon" and selected:
            # Edits the selected splat's or point cloud's polygon, or starts drawing one.
            start_crop_polygon = getattr(lf.ui, "start_crop_polygon", None)
            if callable(start_crop_polygon):
                start_crop_polygon()

        lf.ui.set_active_operator(tool_id, gizmo_type)

    def _build_submode_records(self, active_tool_id, tool_def, multi_transform_selection=False):
        import lichtfeld as lf

        if tool_def is None or not tool_def.submodes:
            return []
        if active_tool_id == "builtin.select":
            return []

        is_transform_tool = active_tool_id in self._TRANSFORM_TOOL_IDS
        if is_transform_tool and multi_transform_selection:
            current_multi_mode = _native_store_value("multi_transform_mode", _MISSING)
            if current_multi_mode is _MISSING:
                getter = getattr(lf.ui, "get_multi_transform_mode", None)
                current_multi_mode = getter() if callable(getter) else 0

            records = []
            for mode_id, icon, label in (
                ("selection", "action/bounds-pivot", "Selection"),
                ("individual", "local", "Individual"),
            ):
                tooltip_key = self._SUBMODE_LOCALE_KEYS.get(f"{active_tool_id}:{mode_id}", "")
                records.append(
                    _button_record(
                        f"sub-{mode_id}",
                        "submode",
                        mode_id,
                        _icon_src(icon),
                        tooltip_key=tooltip_key,
                        tooltip_text=label,
                        selected=current_multi_mode == self._MULTI_TRANSFORM_MODE_IDS[mode_id],
                    )
                )
            return records

        current_space = _native_store_value("transform_space", _MISSING)
        if current_space is _MISSING:
            current_space = lf.ui.get_transform_space()
        active_submode = _native_store_value("active_submode", _MISSING)
        if active_submode is _MISSING:
            active_submode = lf.ui.get_active_submode()
        active_submode = active_submode or ""
        is_mirror_tool = active_tool_id == self._MIRROR_TOOL_ID

        if not active_submode and not is_transform_tool and not is_mirror_tool:
            active_submode = tool_def.submodes[0].id
            lf.ui.set_selection_mode(active_submode, mark_session_dirty=False)

        records = []
        for mode in tool_def.submodes:
            tooltip_key = self._SUBMODE_LOCALE_KEYS.get(f"{active_tool_id}:{mode.id}", "")
            selected = False
            if is_transform_tool:
                selected = current_space == self._TRANSFORM_SPACE_IDS.get(mode.id, -1)
            elif not is_mirror_tool:
                selected = active_submode == mode.id

            records.append(
                _button_record(
                    f"sub-{mode.id}",
                    "submode",
                    mode.id,
                    _icon_src(mode.icon) if mode.icon else "",
                    tooltip_key=tooltip_key,
                    tooltip_text=mode.label,
                    selected=selected,
                )
            )
        return records

    def _build_pivot_records(self, tool_def):
        import lichtfeld as lf

        if tool_def is None or not tool_def.pivot_modes:
            return []

        current_pivot = _native_store_value("pivot_mode", _MISSING)
        if current_pivot is _MISSING:
            current_pivot = lf.ui.get_pivot_mode()
        records = []
        for mode in tool_def.pivot_modes:
            tooltip_key = self._PIVOT_LOCALE_KEYS.get(mode.id, "")
            records.append(
                _button_record(
                    f"pivot-{mode.id}",
                    "pivot",
                    mode.id,
                    _icon_src(mode.icon) if mode.icon else "",
                    tooltip_key=tooltip_key,
                    tooltip_text=mode.label,
                    selected=current_pivot == self._PIVOT_IDS.get(mode.id, -1),
                )
            )
        return records

    def dispatch(self, action, value):
        import lichtfeld as lf
        from .op_context import get_context

        if action == "selection_mode":
            tool_def = ToolRegistry.get("builtin.select")
            if tool_def is None or not tool_def.can_activate(get_context()):
                return
            lf.set_render_mode_controls_open(False)
            if lf.ui.get_active_tool() != "builtin.select":
                ToolRegistry.set_active("builtin.select")
            set_selection_mode = getattr(lf.ui, "set_selection_mode", None)
            if callable(set_selection_mode):
                set_selection_mode(value)
            return

        if action == "tool":
            if value == self._CROP_TOOL_ID and _point_cloud_forced():
                value = self._ROI_TOOL_ID
            tool_def = ToolRegistry.get(value)
            if tool_def is None or not tool_def.can_activate(get_context()):
                return
            selector_was_open = lf.get_render_mode_controls_open()
            lf.set_render_mode_controls_open(False)
            if lf.ui.get_active_tool() == value:
                if not selector_was_open:
                    ToolRegistry.clear_active()
            else:
                if value in (self._ROI_TOOL_ID, self._POINT_CROP_TOOL_ID):
                    lf.ui.activate_crop_tool(value.removeprefix("builtin."))
                elif value == self._CROP_TOOL_ID:
                    self._activate_crop_tool("translate")
                else:
                    ToolRegistry.set_active(value)
            return

        if action == "crop_object":
            if value in self._CROP_OBJECT_SHAPES:
                current_gizmo = lf.ui.get_gizmo_type() if hasattr(lf.ui, "get_gizmo_type") else ""
                set_shape = getattr(lf.ui, "set_crop_tool_shape", None)
                if callable(set_shape):
                    set_shape(value)
                self._activate_crop_tool(current_gizmo or "translate", infer_selection_shape=False)
            return

        if action == "crop_transform":
            if value in self._CROP_TRANSFORM_GIZMOS:
                if self._selection_volume_active(lf.ui.get_active_tool()):
                    set_operation = getattr(lf.ui, "set_crop_tool_operation", None)
                    if callable(set_operation):
                        set_operation(value)
                    return
                self._activate_crop_tool(value, infer_selection_shape=False)
            return

        if action == "crop_fit":
            fit_crop = getattr(lf.ui, "fit_crop_tool", None)
            if callable(fit_crop):
                fit_crop(False)
            return

        if action == "crop_trim":
            fit_crop = getattr(lf.ui, "fit_crop_tool", None)
            if callable(fit_crop):
                fit_crop(True)
            return

        if action == "crop_reset":
            reset_crop_tool = getattr(lf.ui, "reset_crop_tool", None)
            if callable(reset_crop_tool):
                reset_crop_tool()
            return

        if action == "crop_apply":
            apply_crop_tool = getattr(lf.ui, "apply_crop_tool", None)
            if callable(apply_crop_tool):
                apply_crop_tool()
            return

        if action == "model_alignment_auto":
            lf.ui.toggle_auto_model_alignment()
            return
        if action == "model_alignment_preview":
            lf.ui.toggle_model_alignment_preview()
            return
        if action == "model_alignment_apply":
            lf.ui.apply_model_alignment()
            return
        if action == "model_alignment_pairs":
            pairs = lf.ui.get_model_alignment_pairs()
            if pairs:
                items = [
                    {"label": lf.ui.tr("align.pair_menu_complete" if complete else "align.pair_menu_unmatched").format(number),
                     "action": str(number)}
                    for number, complete in pairs
                ]
                x, y = lf.ui.get_mouse_screen_pos()
                lf.ui.show_context_menu(items, x, y, lambda number: lf.ui.select_model_alignment_pair(int(number)))
            return
        if action == "model_alignment_clear":
            lf.ui.clear_model_alignment_points()
            return

        if action == "model_alignment_control":
            if value == "swap":
                lf.ui.swap_model_alignment_roles()
            elif value == "delete":
                lf.ui.delete_model_alignment_pair()
            elif value == "cancel":
                lf.ui.cancel_model_alignment()
            elif value == "link":
                lf.ui.set_model_alignment_camera_link(not lf.ui.get_model_alignment_state().linked)
            else:
                mode = lf.ui.ModelAlignmentDisplayMode
                lf.ui.set_model_alignment_display({"separate": mode.SEPARATE, "left": mode.OVERLAY_LEFT,
                                                   "right": mode.OVERLAY_RIGHT, "wipe": mode.WIPE}[value])
            return

        if action == "align_auto_level":
            lf.ui.auto_level()
            if lf.ui.get_auto_level_active():
                lf.focus_selection()  # A turned scene often leaves the view.
            return

        if action == "align_toggle_preview":
            lf.ui.toggle_align_preview()
            return

        if action == "align_apply":
            lf.ui.apply_align()
            return

        if action == "align_clear":
            lf.ui.clear_align_points()
            return

        # The style alone does not stop a click on these.
        if action in ("align_toggle_snap", "align_toggle_edge_to_axis") and lf.ui.get_auto_level_active():
            return

        if action == "align_toggle_snap":
            lf.ui.set_align_axis_snap(not lf.ui.get_align_axis_snap())
            return

        if action == "align_toggle_edge_to_axis":
            lf.ui.set_align_edge_to_axis(not lf.ui.get_align_edge_to_axis())
            return

        if action == "crop_toggle_inverse":
            toggle_inverse = getattr(lf.ui, "toggle_crop_tool_inverse", None)
            if callable(toggle_inverse):
                toggle_inverse()
            return

        if action == "crop_delete":
            delete_crop_tool = getattr(lf.ui, "delete_crop_tool_volume", None)
            if callable(delete_crop_tool):
                delete_crop_tool()
            return

        if action == "crop_toggle_enabled":
            resolved = self._resolve_selected_cropbox()
            if resolved is None:
                return
            node, cropbox = resolved
            polygon = self._node_type_name(node) == "CROP_POLYGON"
            lf.ui.ops.invoke(
                "crop_polygon.set" if polygon else "crop_box.set",
                node=str(node.name),
                enabled=not bool(cropbox.enabled),
            )
            return

        if action == "submode":
            active_tool_id = lf.ui.get_active_tool()
            if active_tool_id == self._MIRROR_TOOL_ID:
                lf.ui.execute_mirror(value)
            elif active_tool_id in self._TRANSFORM_TOOL_IDS:
                multi_transform_mode = self._MULTI_TRANSFORM_MODE_IDS.get(value, -1)
                if multi_transform_mode >= 0:
                    setter = getattr(lf.ui, "set_multi_transform_mode", None)
                    if callable(setter):
                        setter(multi_transform_mode)
                    try:
                        RuntimeState.multi_transform_mode.value = multi_transform_mode
                    except Exception:
                        pass
                else:
                    transform_space = self._TRANSFORM_SPACE_IDS.get(value, -1)
                    if transform_space >= 0:
                        lf.ui.set_transform_space(transform_space)
                        try:
                            RuntimeState.transform_space.value = transform_space
                        except Exception:
                            pass
            else:
                lf.ui.set_selection_mode(value)
            return

        if action == "pivot":
            pivot_mode = self._PIVOT_IDS.get(value, -1)
            if pivot_mode >= 0:
                lf.ui.set_pivot_mode(pivot_mode)
                try:
                    RuntimeState.pivot_mode.value = pivot_mode
                except Exception:
                    pass

    def clear_active_horizontal_tool(self):
        import lichtfeld as lf

        active_tool_id = _native_store_value("active_tool", _MISSING)
        if active_tool_id is _MISSING:
            active_tool_id = lf.ui.get_active_tool() or ""
        else:
            active_tool_id = active_tool_id or ""
        if active_tool_id not in self._HORIZONTAL_TOOL_IDS:
            return

        ToolRegistry.clear_active()
        try:
            RuntimeState.active_tool.value = ""
            RuntimeState.active_submode.value = ""
        except Exception:
            pass


class _UtilityToolbarController:
    _ASSET_MANAGER_PANEL_ID = "lfs.asset_manager"
    _PLUGIN_MARKETPLACE_PANEL_ID = "lfs.plugin_marketplace"
    _CAMERA_MODE_SPECS = (
        ("camera-orbit", "orbit", "toolbar.orbit_camera", "Orbit Camera"),
        ("action/free-orbit", "trackball", "toolbar.free_orbit_camera", "Free Orbit Camera"),
        ("camera-fpv", "fpv", "toolbar.fly_camera", "Fly Camera"),
        ("drone", "drone", "toolbar.drone_camera", "Drone Camera"),
        ("walk", "walk", "collision.walk", "Walk"),
    )
    _PRIMARY_ACTIONS = {
        "home": "CAMERA_RESET_HOME",
        "focus_selection": "CAMERA_FOCUS_SELECTION",
    }

    def __init__(self, viewport_export_visible=None):
        self._viewport_export_visible = viewport_export_visible

    def _is_viewport_export_visible(self):
        if not callable(self._viewport_export_visible):
            return False
        try:
            return bool(self._viewport_export_visible())
        except Exception:
            return False

    def snapshot(self):
        import lichtfeld as lf

        try:
            camera_mode = str(lf.get_camera_navigation_mode()).lower()
        except Exception:
            camera_mode = "orbit"
        if camera_mode == "fly":
            camera_mode = "fpv"
        if camera_mode == "turntable":
            camera_mode = "trackball"

        has_render_manager = True
        try:
            lf.get_render_mode()
        except Exception:
            has_render_manager = False

        camera_mode_buttons = [
            _button_record(
                f"util-camera-{mode_id}",
                "set_camera_navigation_mode",
                mode_id,
                _icon_src(icon_name),
                tooltip_key=tooltip_key,
                tooltip_text=label,
                selected=camera_mode == mode_id,
                enabled=mode_id != "walk" or lf.get_collision_state()["has_collision"],
            )
            for icon_name, mode_id, tooltip_key, label in self._CAMERA_MODE_SPECS
        ]
        primary_buttons = [
            _button_record("util-home", "home", "", _icon_src("home"),
                           tooltip_key="toolbar.home",
                           tooltip_text="Home",
                           action_id=self._PRIMARY_ACTIONS["home"]),
            _button_record(
                "util-focus-selection",
                "focus_selection",
                "",
                _icon_src("focus-selection"),
                tooltip_key="toolbar.focus_selection",
                tooltip_text="Focus Selection",
                action_id=self._PRIMARY_ACTIONS["focus_selection"],
            ),
            _button_record("util-set-home", "set_home", "", _icon_src("home-check"),
                           tooltip_key="input_settings.action.camera_set_home",
                           tooltip_text="Set Home",
                           action_id="CAMERA_SET_HOME"),
            _button_record("util-reset-home", "reset_home", "", _icon_src("home-reset"),
                           tooltip_key="toolbar.reset_home",
                           tooltip_text="Reset Home",
                           action_id="CAMERA_RESTORE_HOME"),
        ]

        utility_extra_buttons = [
            _button_record(
                "util-asset-manager",
                "toggle_panel",
                self._ASSET_MANAGER_PANEL_ID,
                _icon_src("archive"),
                tooltip_key="toolbar.asset_manager",
                tooltip_text="Projects",
                selected=_panel_enabled(self._ASSET_MANAGER_PANEL_ID),
            ),
            _button_record(
                "util-viewport-export",
                "toggle_viewport_export",
                "",
                _icon_src("viewport-export"),
                tooltip_key="toolbar.viewport_export",
                tooltip_text="Viewport Export",
                selected=self._is_viewport_export_visible(),
            ),
        ]
        utility_bottom_buttons = []
        if has_render_manager:
            seq_visible = lf.ui.is_sequencer_visible()
            # The sequencer is disabled while training is active (the native
            # SequencerPanel gates on EditorContext::isToolsDisabled). Reflect
            # that in the button so it greys out instead of appearing live but
            # doing nothing on press, matching the editing-tool buttons.
            seq_enabled = RuntimeState.trainer_state.value not in _TOOLBAR_HIDDEN_STATES
            utility_extra_buttons.append(
                _button_record(
                    "util-sequencer",
                    "toggle_sequencer",
                    "",
                    _icon_src("video"),
                    tooltip_key="toolbar.sequencer",
                    tooltip_text="Sequencer",
                    selected=_bottom_dock_panel_selected(_SEQUENCER_PANEL_ID, seq_visible),
                    enabled=seq_enabled,
                )
            )

        utility_extra_buttons.append(
            _button_record(
                "util-plugin-marketplace",
                "toggle_panel",
                self._PLUGIN_MARKETPLACE_PANEL_ID,
                _icon_src("puzzle"),
                tooltip_key="menu.tools.plugin_marketplace",
                tooltip_text="Plugin Marketplace",
                selected=_panel_enabled(self._PLUGIN_MARKETPLACE_PANEL_ID),
            )
        )

        return {
            "camera_mode_buttons": camera_mode_buttons,
            "primary_buttons": primary_buttons,
            "utility_extra_buttons": utility_extra_buttons,
            "utility_bottom_buttons": utility_bottom_buttons,
        }

    def dispatch(self, action, value):
        import lichtfeld as lf

        if action == "set_camera_navigation_mode":
            try:
                lf.set_camera_navigation_mode(value)
            except RuntimeError:
                # Native entry already published the rejection and left the camera unchanged.
                if value != "walk" or not lf.get_collision_state().get("walk_error"):
                    raise
            return
        if action == "home":
            lf.go_home()
            return
        if action == "set_home":
            lf.set_home()
            return
        if action == "focus_selection":
            lf.focus_selection()
            return
        if action == "reset_home":
            lf.reset_home()
            return
        if action == "toggle_histogram":
            if not histogram_mode_available(lf.ui.context()):
                lf.ui.set_panel_enabled(value, False)
                return
            if not _panel_enabled(value):
                select_tool = ToolRegistry.get("builtin.select")
                if select_tool is not None and select_tool.can_activate(lf.ui.context()):
                    ToolRegistry.set_active("builtin.select")
            _toggle_bottom_dock_panel(
                value,
                _panel_enabled(value),
                lambda visible: lf.ui.set_panel_enabled(value, visible),
            )
            return
        if action == "toggle_sequencer":
            if RuntimeState.trainer_state.value in _TOOLBAR_HIDDEN_STATES:
                return
            _toggle_bottom_dock_panel(
                _SEQUENCER_PANEL_ID,
                lf.ui.is_sequencer_visible(),
                lf.ui.set_sequencer_visible,
            )
            return
        if action == "toggle_panel":
            if value == "lfs.histogram" and not histogram_mode_available(lf.ui.context()):
                lf.ui.set_panel_enabled(value, False)
                return
            if value == _HISTOGRAM_PANEL_ID:
                _toggle_bottom_dock_panel(
                    value,
                    _panel_enabled(value),
                    lambda visible: lf.ui.set_panel_enabled(value, visible),
                )
            else:
                lf.ui.set_panel_enabled(value, not _panel_enabled(value))
            return


class _ViewportToolbarController:
    _SPEED_FIELDS = ("primary_move_speed", "secondary_move_speed")
    _MOVE_SPEED = ScrubFieldSpec(1, 100, .1, "%.4g", logarithmic=True, follow_pointer=True)
    _WALK_SPEED = ScrubFieldSpec(.00001, 1000, 0, "%.4g", logarithmic=True, log_drag_widths=8)

    _BOOLEAN_FIELDS = (
        "show_transform_toolbar",
        "show_mirror_toolbar",
        "show_align_toolbar",
        "show_model_alignment_toolbar",
        "show_scale_distance_toolbar",
        "scale_distance_can_apply",
        "scale_distance_can_reset",
        "show_crop_toolbar",
        "show_crop_edit_controls",
        "show_crop_numeric_controls",
        "show_crop_enable_separator",
        "crop_roi_settings_open",
        "crop_roi_params_available",
        "show_selection_volume_gizmos",
        "show_transform_space_controls",
        "show_transform_pivot_controls",
    )
    _RECORD_FIELDS = (
        "camera_mode_buttons",
        "utility_primary_buttons",
        "utility_extra_buttons",
        "utility_bottom_buttons",
        "selection_group_buttons",
        "selection_mode_buttons",
        "selection_volume_gizmo_buttons",
        "transform_group_buttons",
        "transform_tool_buttons",
        "mirror_group_buttons",
        "crop_group_buttons",
        "crop_enable_buttons",
        "crop_settings_buttons",
        "crop_object_buttons",
        "crop_transform_buttons",
        "crop_action_buttons",
        "align_action_buttons",
        "gizmo_buttons",
        "submode_buttons",
        "pivot_buttons",
    )

    def __init__(self):
        self._gizmo = _GizmoToolbarController()
        self._gt_compare_controls = GTCompareControlsController()
        self._depth_view_controls = DepthViewControlsController()
        self._viewport_export_controls = ViewportExportControlsController(
            self._on_viewport_export_visibility_changed
        )
        self._utility = _UtilityToolbarController(lambda: self._viewport_export_controls.visible)
        self._selection_controls = SelectionControlsController()
        self._transform_controls = TransformControlsController()
        self._speed_fields = ScrubFieldController(
            dict.fromkeys(self._SPEED_FIELDS, self._MOVE_SPEED),
            lambda _prop: self._speed_state[0], self._set_speed, capture_drag=True)
        self.reset()

    def reset(self):
        self._handle = None
        self._mounted_doc_key = None
        self._current_doc = None
        self._next_doc_key = getattr(self, "_next_doc_key", 1)
        self._record_cache = {name: None for name in self._RECORD_FIELDS}
        self._last_toolbar_signature = None
        self._show_transform_toolbar = False
        self._show_mirror_toolbar = False
        self._show_align_toolbar = False
        self._show_model_alignment_toolbar = False
        self._show_scale_distance_toolbar = False
        self._scale_distance_can_apply = False
        self._scale_distance_can_reset = False
        self._scale_distance_measured = 0.0
        self._scale_distance_points = 0
        self._scale_distance_target_str = ""
        self._scale_distance_target_manually_edited = False
        self._show_crop_toolbar = False
        self._show_crop_edit_controls = False
        self._show_crop_numeric_controls = False
        self._show_crop_enable_separator = False
        self._crop_roi_settings_open = False
        self._crop_roi_params_available = False
        self._cropbox_lr_scale = _CROP_ROI_DEFAULT
        self._cropbox_loss_weight = _CROP_ROI_DEFAULT
        self._cropbox_growth_inside = _CROP_ROI_GROWTH_DEFAULT
        self._crop_to_cropbox = False
        self._show_selection_volume_gizmos = False
        self._show_transform_space_controls = False
        self._show_transform_pivot_controls = False
        self._gizmo.reset()
        self._gt_compare_controls.unmount()
        self._depth_view_controls.unmount()
        self._viewport_export_controls.unmount()
        self._selection_controls.unmount()
        self._transform_controls.unmount()
        self._speed_fields.unmount()
        for prop in self._SPEED_FIELDS:
            self._speed_fields.set_spec(prop, self._MOVE_SPEED)
        self._speed_state = (0.0, False, False)

    def _set_speed(self, prop, value):
        import lichtfeld as lf
        lf.ui._set_viewport_movement_speed(value, self._speed_state[1], prop == self._SPEED_FIELDS[1])
        self._sync_speed()

    def _sync_speed(self):
        import lichtfeld as lf
        getter = getattr(lf.ui, "_viewport_movement_speed", None)
        if not getter:
            return False
        state = getter()
        if state == self._speed_state:
            return False
        if state[1:] != self._speed_state[1:]:
            for prop in self._SPEED_FIELDS:
                self._speed_fields.prepare_reset(prop)
                self._speed_fields.set_spec(prop, self._WALK_SPEED if state[1] else self._MOVE_SPEED)
        self._speed_state = state
        self._speed_fields.sync_all()
        for field in ("speed_walk", "speed_secondary", "speed_hint"):
            self._handle.dirty(field)
        return True

    def bind_model(self, model):
        model.bind_func("speed_walk", lambda: self._speed_state[1])
        model.bind_func("speed_secondary", lambda: self._speed_state[2])
        model.bind_func("speed_hint", lambda: _ui_label("toolbar.walk_speed_hint" if self._speed_state[1] else "toolbar.move_speed_hint"))
        for prop in self._SPEED_FIELDS:
            model.bind(prop, lambda: self._speed_state[0], lambda value, p=prop: self._set_speed(p, float(value)))
        for field in self._BOOLEAN_FIELDS:
            model.bind_func(field, lambda name=field: getattr(self, f"_{name}"))
        for field in self._RECORD_FIELDS:
            model.bind_record_list(field)
        model.bind_func(
            "label_crop_roi_settings",
            lambda: _ui_label("toolbar.crop_roi_settings", "ROI Settings"),
        )
        model.bind_func(
            "label_cropbox_lr_scale",
            lambda: _ui_label(
                "toolbar.rejected_splat_lr_scale", "Rejected splat LR scale"
            ),
        )
        model.bind_func(
            "label_cropbox_loss_weight",
            lambda: _ui_label(
                "toolbar.outside_roi_loss_weight", "Outside ROI loss weight"
            ),
        )
        model.bind_func(
            "label_cropbox_growth_inside",
            lambda: _ui_label("toolbar.roi_growth_inside", "ROI growth inside"),
        )
        model.bind_func(
            "cropbox_lr_scale_percent",
            lambda: f"{round(self._cropbox_lr_scale * 100.0):.0f}%",
        )
        model.bind_func(
            "cropbox_loss_weight_percent",
            lambda: f"{round(self._cropbox_loss_weight * 100.0):.0f}%",
        )
        model.bind_func(
            "cropbox_growth_inside_percent",
            lambda: (
                f"{round(self._cropbox_growth_inside * 100.0):.0f}%"
                if self._cropbox_growth_inside > 0.0
                else _ui_label("toolbar.roi_growth_auto", "Auto")
            ),
        )
        model.bind(
            "cropbox_lr_scale",
            lambda: f"{self._cropbox_lr_scale:.3f}",
            lambda value: self._set_crop_roi_param("cropbox_lr_scale", value),
        )
        model.bind(
            "cropbox_loss_weight",
            lambda: f"{self._cropbox_loss_weight:.3f}",
            lambda value: self._set_crop_roi_param("cropbox_loss_weight", value),
        )
        model.bind(
            "cropbox_growth_inside",
            lambda: f"{self._cropbox_growth_inside:.2f}",
            lambda value: self._set_crop_roi_param("cropbox_growth_inside", value),
        )
        model.bind_func(
            "label_crop_to_cropbox",
            lambda: _ui_label("toolbar.crop_to_roi_at_end", "Crop to ROI at end"),
        )
        model.bind(
            "crop_to_cropbox",
            lambda: self._crop_to_cropbox,
            self._set_crop_to_cropbox,
        )
        measured_lambda = lambda: f"{self._scale_distance_measured:.4f}" if self._scale_distance_points >= 2 else "—"
        model.bind_func("scale_distance_measured_str", measured_lambda)
        model.bind(
            "scale_distance_target_str",
            lambda: self._scale_distance_target_str,
            self._set_scale_distance_target,
        )
        model.bind_event("toolbar_action", self._on_toolbar_action)
        self._gt_compare_controls.bind_model(model)
        self._depth_view_controls.bind_model(model)
        self._viewport_export_controls.bind_model(model)
        self._selection_controls.bind_model(model)
        self._transform_controls.bind_model(model)

    def attach_handle(self, handle):
        self._handle = handle
        self._record_cache = {name: None for name in self._RECORD_FIELDS}
        self._last_toolbar_signature = None
        if self._handle:
            self._handle.dirty_all()

    def update(self, doc):
        dirty_sources = []
        if doc is None:
            return dirty_sources
        if self._handle is None:
            return dirty_sources

        can_update_tool_overlays = hasattr(doc, "get_element_by_id")
        self._current_doc = doc if can_update_tool_overlays else None
        mount_key = self._mount_key(doc) if can_update_tool_overlays else None
        if mount_key is not None and mount_key != self._mounted_doc_key:
            self._mounted_doc_key = mount_key
            self._gt_compare_controls.mount(doc)
            self._depth_view_controls.mount(doc)
            self._viewport_export_controls.mount(doc)
            self._record_cache = {name: None for name in self._RECORD_FIELDS}
            self._last_toolbar_signature = None
            self._selection_controls.mount(doc)
            self._transform_controls.mount(doc)
            self._speed_fields.mount(doc)
            self._mount_scale_distance(doc)
            dirty_sources.append("mount")

        if self._sync_speed():
            dirty_sources.append("movement_speed")
        if self._sync_toolbar_state(doc):
            dirty_sources.append("records")
        if can_update_tool_overlays:
            gt_compare_dirty = self._gt_compare_controls.update(doc)
            if gt_compare_dirty:
                dirty_sources.append(f"gt_compare_controls:{gt_compare_dirty}")
            depth_dirty = self._depth_view_controls.update(doc)
            if depth_dirty:
                dirty_sources.append(f"depth_view_controls:{depth_dirty}")
            viewport_export_dirty = self._viewport_export_controls.update(doc)
            if viewport_export_dirty:
                dirty_sources.append(f"viewport_export_controls:{viewport_export_dirty}")
            if self._viewport_export_controls.visible:
                self._hide_tool_overlay(doc, "gt-compare-mode-block")
                self._hide_tool_overlay(doc, "depth-view-block")
                self._hide_tool_overlay(doc, "selection-block")
                self._hide_tool_overlay(doc, "transform-block")
            elif self._depth_view_controls.visible:
                self._hide_tool_overlay(doc, "gt-compare-mode-block")
                self._hide_tool_overlay(doc, "selection-block")
                self._hide_tool_overlay(doc, "transform-block")
            elif self._gt_compare_controls.visible:
                self._hide_tool_overlay(doc, "depth-view-block")
                self._hide_tool_overlay(doc, "transform-block")
                # Selecting works on the comparison too; its bar sits below the compare bar.
                selection_dirty = self._selection_controls.update(doc)
                if selection_dirty:
                    dirty_sources.append(f"selection_controls:{selection_dirty}")
            else:
                selection_dirty = self._selection_controls.update(doc)
                if selection_dirty:
                    dirty_sources.append(f"selection_controls:{selection_dirty}")
                transform_dirty = self._transform_controls.update(doc)
                if transform_dirty:
                    dirty_sources.append("transform_controls")
        return dirty_sources

    def _hide_tool_overlay(self, doc, element_id):
        if element_id == "selection-block":
            self._selection_controls.end_slider_drag()
        element = doc.get_element_by_id(element_id)
        if element:
            element.set_class("hidden", True)

    def _sync_tool_overlays_now(self):
        doc = self._current_doc
        if doc is None or not hasattr(doc, "get_element_by_id"):
            return

        self._gt_compare_controls.update(doc)
        self._depth_view_controls.update(doc)
        self._viewport_export_controls.update(doc)
        if self._viewport_export_controls.visible:
            self._hide_tool_overlay(doc, "gt-compare-mode-block")
            self._hide_tool_overlay(doc, "depth-view-block")
            self._hide_tool_overlay(doc, "selection-block")
            self._hide_tool_overlay(doc, "transform-block")
        elif self._depth_view_controls.visible:
            self._hide_tool_overlay(doc, "gt-compare-mode-block")
            self._hide_tool_overlay(doc, "selection-block")
            self._hide_tool_overlay(doc, "transform-block")
        elif self._gt_compare_controls.visible:
            self._hide_tool_overlay(doc, "depth-view-block")
            self._hide_tool_overlay(doc, "transform-block")
            self._selection_controls.update(doc)
        else:
            self._selection_controls.update(doc)
            self._transform_controls.update(doc)

        try:
            import lichtfeld as lf

            request_redraw = getattr(lf.ui, "request_redraw", None)
            if callable(request_redraw):
                request_redraw()
        except Exception:
            pass

    def _on_viewport_export_visibility_changed(self):
        self._last_toolbar_signature = None
        self._sync_toolbar_state()
        self._sync_tool_overlays_now()

    def _mount_key(self, doc):
        body = doc.get_element_by_id("overlay-body")
        if body is None:
            return None

        root = doc.get_element_by_id("dm-root") or body
        key = root.get_attribute(_OVERLAY_DOC_KEY_ATTR, "")
        if key:
            return key

        key = str(self._next_doc_key)
        self._next_doc_key += 1
        root.set_attribute(_OVERLAY_DOC_KEY_ATTR, key)
        return key

    def _sync_toolbar_state(self, doc=None):
        if self._handle is None:
            return False
        cropbox_toolbar_signature = self._gizmo.cropbox_toolbar_signature()
        roi_toolbar_signature = self._gizmo.cropbox_toolbar_signature(roi_only=True)
        signature = self._toolbar_signature((cropbox_toolbar_signature, roi_toolbar_signature))
        if signature == self._last_toolbar_signature:
            return False

        utility_state = self._utility.snapshot()
        self._handle.dirty("speed_hint")
        gt_compare_active = self._gt_compare_controls._gt_compare_active()
        gizmo_state = self._gizmo.snapshot(
            self._crop_roi_settings_open,
            numeric_overlay_available=not (
                self._viewport_export_controls.visible
                or gt_compare_active
                or self._depth_view_controls._render_mode_selector_open()
            ),
        )

        dirty = False
        if not gizmo_state["crop_settings_buttons"] or gt_compare_active:
            dirty |= self._sync_flag("crop_roi_settings_open", False)
        dirty |= self._sync_crop_roi_params(roi_toolbar_signature)
        dirty |= self._sync_flag("show_transform_toolbar", gizmo_state["show_transform_toolbar"])
        dirty |= self._sync_flag("show_mirror_toolbar", gizmo_state["show_mirror_toolbar"])
        dirty |= self._sync_flag("show_align_toolbar", gizmo_state["show_align_toolbar"])
        dirty |= self._sync_flag("show_model_alignment_toolbar", gizmo_state.get("show_model_alignment_toolbar", False))
        dirty |= self._sync_flag("show_scale_distance_toolbar", gizmo_state["show_scale_distance_toolbar"])
        dirty |= self._sync_scale_distance()
        dirty |= self._sync_flag("show_crop_toolbar", gizmo_state["show_crop_toolbar"] and not gt_compare_active)
        dirty |= self._sync_flag("show_crop_edit_controls", gizmo_state["show_crop_edit_controls"])
        dirty |= self._sync_flag("show_crop_numeric_controls", gizmo_state["show_crop_numeric_controls"])
        dirty |= self._sync_flag("show_crop_enable_separator", gizmo_state["show_crop_enable_separator"])
        dirty |= self._sync_flag("show_selection_volume_gizmos", gizmo_state["show_selection_volume_gizmos"])
        dirty |= self._sync_flag("show_transform_space_controls", gizmo_state["show_transform_space_controls"])
        dirty |= self._sync_flag("show_transform_pivot_controls", gizmo_state["show_transform_pivot_controls"])

        dirty |= self._sync_records("camera_mode_buttons", utility_state["camera_mode_buttons"])
        dirty |= self._sync_records("utility_primary_buttons", utility_state["primary_buttons"])
        dirty |= self._sync_records("utility_extra_buttons", utility_state["utility_extra_buttons"])
        dirty |= self._sync_records("utility_bottom_buttons", utility_state["utility_bottom_buttons"])
        dirty |= self._sync_records("selection_group_buttons", gizmo_state["selection_group_buttons"], doc)
        dirty |= self._sync_records("selection_mode_buttons", gizmo_state["selection_mode_buttons"], doc)
        dirty |= self._sync_records("selection_volume_gizmo_buttons", gizmo_state["selection_volume_gizmo_buttons"])
        dirty |= self._sync_records("transform_group_buttons", gizmo_state["transform_group_buttons"])
        dirty |= self._sync_records("transform_tool_buttons", gizmo_state["transform_tool_buttons"])
        dirty |= self._sync_records("mirror_group_buttons", gizmo_state["mirror_group_buttons"])
        dirty |= self._sync_records("crop_group_buttons", gizmo_state["crop_group_buttons"])
        dirty |= self._sync_records("crop_enable_buttons", gizmo_state["crop_enable_buttons"])
        dirty |= self._sync_records("crop_settings_buttons", gizmo_state["crop_settings_buttons"])
        dirty |= self._sync_records("crop_object_buttons", gizmo_state["crop_object_buttons"])
        dirty |= self._sync_records("crop_transform_buttons", gizmo_state["crop_transform_buttons"])
        dirty |= self._sync_records("crop_action_buttons", gizmo_state["crop_action_buttons"])
        dirty |= self._sync_records("align_action_buttons", gizmo_state["align_action_buttons"])
        dirty |= self._sync_records("gizmo_buttons", gizmo_state["gizmo_buttons"])
        dirty |= self._sync_records("submode_buttons", gizmo_state["submode_buttons"])
        dirty |= self._sync_records("pivot_buttons", gizmo_state["pivot_buttons"])
        self._last_toolbar_signature = signature
        return dirty

    def _sync_crop_roi_params(self, cropbox_toolbar_signature):
        available = bool(cropbox_toolbar_signature and cropbox_toolbar_signature[2])
        dirty = self._sync_flag("crop_roi_params_available", available)
        if not available:
            # Range inputs can emit change events when their bound value changes,
            # even while hidden. Do not replace live values with UI defaults when
            # training initialization clears selection or detaches the owner.
            return dirty
        _node_name, _enabled, _available, lr_scale, loss_weight, growth_inside, crop_at_end = cropbox_toolbar_signature

        if self._sync_value("cropbox_lr_scale", float(lr_scale)):
            dirty = True
            if self._handle:
                self._handle.dirty("cropbox_lr_scale_percent")
        if self._sync_value("cropbox_loss_weight", float(loss_weight)):
            dirty = True
            if self._handle:
                self._handle.dirty("cropbox_loss_weight_percent")
        if self._sync_value("cropbox_growth_inside", float(growth_inside)):
            dirty = True
            if self._handle:
                self._handle.dirty("cropbox_growth_inside_percent")
        dirty |= self._sync_value("crop_to_cropbox", bool(crop_at_end))
        return dirty

    def _mount_scale_distance(self, doc):
        for input_id in (
            "primary-scale-distance-target",
            "secondary-scale-distance-target",
        ):
            el = doc.get_element_by_id(input_id)
            if el:
                el.add_event_listener("change", self._on_scale_distance_input_change)
                el.add_event_listener("submit", self._on_scale_distance_input_change)

    def _on_scale_distance_input_change(self, event):
        if event.get_bool_parameter("numeric_step", False):
            return
        if event.type() == "submit" or event.get_bool_parameter("linebreak", False):
            self._apply_scale_distance()
            event.stop_propagation()

    def _set_scale_distance_target(self, value):
        self._scale_distance_target_str = str(value)
        if self._scale_distance_points >= 2:
            self._scale_distance_target_manually_edited = True

    def _apply_scale_distance(self):
        import lichtfeld as lf
        apply_fn = getattr(lf.ui, "apply_scale_distance", None)
        if callable(apply_fn):
            try:
                target_val = float(self._scale_distance_target_str)
            except (ValueError, TypeError):
                target_val = 0.0
            # The modal operator owns validation and shows the reason for rejection.
            if apply_fn(target_val):
                self._scale_distance_measured = 0.0
                self._scale_distance_points = 0
                self._scale_distance_target_str = ""
                self._scale_distance_target_manually_edited = False
                if self._handle:
                    self._handle.dirty("scale_distance_target_str")
                    self._handle.dirty("scale_distance_measured_str")
                # The scale is done: leave the tool so later viewport
                # clicks don't silently start picking new points.
                self._gizmo.clear_active_horizontal_tool()

    def _reset_scale_distance(self):
        import lichtfeld as lf
        clear_fn = getattr(lf.ui, "clear_scale_distance", None)
        if callable(clear_fn):
            clear_fn()
        self._scale_distance_measured = 0.0
        self._scale_distance_points = 0
        self._scale_distance_target_str = ""
        self._scale_distance_target_manually_edited = False
        if self._handle:
            self._handle.dirty("scale_distance_target_str")
            self._handle.dirty("scale_distance_measured_str")

    def _sync_scale_distance(self):
        import lichtfeld as lf
        dirty = False
        can_apply = bool(getattr(lf.ui, "can_apply_scale_distance", lambda: False)())
        measured = float(getattr(lf.ui, "get_scale_distance_measured", lambda: 0.0)())
        pts = getattr(lf.ui, "get_scale_distance_points", lambda: [])()
        num_pts = len(pts) if pts is not None else 0

        dirty |= self._sync_flag("scale_distance_can_apply", can_apply)
        dirty |= self._sync_flag("scale_distance_can_reset", num_pts > 0)

        measured_dirty = self._sync_value("scale_distance_measured", measured)
        points_dirty = self._sync_value("scale_distance_points", num_pts)

        if (measured_dirty or points_dirty) and self._handle:
            self._handle.dirty("scale_distance_measured_str")
            dirty = True

        if num_pts < 2:
            self._scale_distance_target_manually_edited = False
            if self._scale_distance_target_str != "":
                self._scale_distance_target_str = ""
                if self._handle:
                    self._handle.dirty("scale_distance_target_str")
                dirty = True
        elif not self._scale_distance_target_manually_edited:
            new_target = f"{measured:.4f}" if can_apply else ""
            if new_target != self._scale_distance_target_str:
                self._scale_distance_target_str = new_target
                if self._handle:
                    self._handle.dirty("scale_distance_target_str")
                dirty = True
        return dirty

    def _sync_flag(self, name, value):
        current = getattr(self, f"_{name}")
        if current == value:
            return False
        setattr(self, f"_{name}", value)
        if self._handle:
            self._handle.dirty(name)
        return True

    def _sync_value(self, name, value):
        attribute = f"_{name}"
        if getattr(self, attribute) == value:
            return False
        setattr(self, attribute, value)
        if self._handle:
            self._handle.dirty(name)
        return True

    def _set_crop_to_cropbox(self, value):
        signature = self._gizmo.cropbox_toolbar_signature(roi_only=True)
        if signature is None or not signature[2]:
            return
        enabled = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "on")
        try:
            import lichtfeld as lf

            params = lf.optimization_params()
            if params is None:
                return
            has_params = getattr(params, "has_params", None)
            if callable(has_params) and not has_params():
                return
            params.set("crop_to_cropbox", enabled)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return
        self._sync_value("crop_to_cropbox", enabled)
        self._last_toolbar_signature = None
        if self._handle:
            request_update = getattr(self._handle, "request_update", None)
            if callable(request_update):
                request_update()

    def _set_crop_roi_param(self, name, value):
        # Recheck live selection: an event may arrive before the next toolbar
        # poll has disabled its controls.
        signature = self._gizmo.cropbox_toolbar_signature(roi_only=True)
        if signature is None or not signature[2]:
            return
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return
        if not math.isfinite(parsed):
            return
        parsed = min(max(parsed, 0.0), 1.0)

        try:
            import lichtfeld as lf

            params = lf.optimization_params()
            if params is None:
                return
            has_params = getattr(params, "has_params", None)
            if callable(has_params) and not has_params():
                return
            params.set(name, parsed)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return

        self._sync_value(name, parsed)
        if self._handle:
            self._handle.dirty(f"{name}_percent")
        self._last_toolbar_signature = None
        if self._handle:
            request_update = getattr(self._handle, "request_update", None)
            if callable(request_update):
                request_update()

    # Keep the generic toolbar records available to hooks. The viewport has
    # specific artwork for crop operations and the small selection strip.
    _VIEWPORT_ICONS = {
        "crop_object_buttons": {"ellipsoid": "blob", "polygon": "scene/polygon-crop"},
        "crop_action_buttons": {"crop_fit": "action/fit", "crop_trim": "action/fit-trim"},
        "selection_mode_buttons": {
            "centers": "compact/select-centers",
            "rings": "compact/select-rings",
            **{key: "compact/" + key for key in ("rectangle", "polygon", "lasso", "box", "sphere")},
            "color": "compact/color-picker",
        },
    }

    def _sync_records(self, name, records, doc=None):
        previous = self._record_cache.get(name)
        if previous == records:
            return False
        if self._patch_selection_record_state(name, previous, records, doc):
            self._record_cache[name] = records
            return True
        self._record_cache[name] = records
        if self._handle:
            if icons := self._VIEWPORT_ICONS.get(name):
                records = [
                    dict(record, icon_src=_icon_src(icon))
                    if (icon := icons.get(record["value"] or record["action"])) else record
                    for record in records
                ]
            self._handle.update_record_list(name, records)
        return True

    def _patch_selection_record_state(self, name, previous, records, doc):
        if doc is None or previous is None:
            return False
        if name not in {"selection_group_buttons", "selection_mode_buttons"}:
            return False
        if len(previous) != len(records):
            return False

        stable_fields = {
            "button_id",
            "action",
            "value",
            "tooltip_text",
            "action_id",
            "enabled",
        }
        for old, new in zip(previous, records):
            for field in stable_fields:
                if old.get(field) != new.get(field):
                    return False

        patched = False
        for record in records:
            button_id = record.get("button_id", "")
            if not button_id:
                return False
            try:
                buttons = doc.query_selector_all(f"#{button_id}")
            except Exception:
                return False
            if not buttons:
                return False

            for button in buttons:
                button.set_class("selected", bool(record.get("selected", False)))
                if name == "selection_group_buttons":
                    img = button.query_selector("img")
                    if img is not None:
                        img.set_attribute("src", record.get("icon_src", ""))
                patched = True

        return patched

    def _toolbar_signature(self, cropbox_toolbar_signature):
        import lichtfeld as lf

        try:
            trainer_state = RuntimeState.trainer_state.value
        except Exception:
            trainer_state = ""
        try:
            language_generation = RuntimeState.language_generation.value
        except Exception:
            language_generation = 0

        def call(default, getter, *args):
            if not callable(getter):
                return default
            try:
                return getter(*args)
            except Exception:
                return default

        active_tool = _native_store_value("active_tool", _MISSING)
        if active_tool is _MISSING:
            active_tool = call("", getattr(lf.ui, "get_active_tool", None))
        active_tool = active_tool or ""
        active_submode = _native_store_value("active_submode", _MISSING)
        if active_submode is _MISSING:
            active_submode = call("", getattr(lf.ui, "get_active_submode", None))
        active_submode = active_submode or ""
        gizmo_type = call("", getattr(lf.ui, "get_gizmo_type", None))
        crop_shape = call("box", getattr(lf.ui, "get_crop_tool_shape", None))
        crop_operation = call("translate", getattr(lf.ui, "get_crop_tool_operation", None))
        crop_inverse = None
        if active_tool in _GizmoToolbarController._CROP_TOOL_IDS:
            crop_inverse = call(None, getattr(lf.ui, "get_crop_tool_inverse", None))
        transform_space = _native_store_value("transform_space", _MISSING)
        if transform_space is _MISSING:
            transform_space = call(1, getattr(lf.ui, "get_transform_space", None))
        pivot_mode = _native_store_value("pivot_mode", _MISSING)
        if pivot_mode is _MISSING:
            pivot_mode = call(0, getattr(lf.ui, "get_pivot_mode", None))
        multi_transform_mode = _native_store_value("multi_transform_mode", _MISSING)
        if multi_transform_mode is _MISSING:
            multi_transform_mode = call(0, getattr(lf.ui, "get_multi_transform_mode", None))
        tool_defs = ToolRegistry.get_all()
        tool_ids = tuple(
            (getattr(tool_def, "id", ""), getattr(tool_def, "group", ""))
            for tool_def in tool_defs
        )

        ui_context = call(None, lf.ui.context) if hasattr(lf.ui, "context") else None
        has_scene_getter = getattr(lf, "has_scene", None)
        has_scene = (
            bool(getattr(ui_context, "has_scene", False))
            if ui_context is not None
            else bool(call(False, has_scene_getter)) if callable(has_scene_getter) else False
        )
        num_gaussians = int(getattr(ui_context, "num_gaussians", 0) or 0)
        has_selection = bool(getattr(ui_context, "has_selection", False)) if ui_context is not None else False
        selected_getter = getattr(lf, "get_selected_node_names", None)
        selected_nodes = tuple(call([], selected_getter) or []) if callable(selected_getter) else ()
        selected_node_types = _current_selected_node_types()
        can_transform_selection = bool(
            call(False, getattr(lf, "can_transform_selection", None))
        )
        asset_manager_enabled = bool(
            call(
                False,
                getattr(lf.ui, "is_panel_enabled", None),
                _UtilityToolbarController._ASSET_MANAGER_PANEL_ID,
            )
        )
        plugin_marketplace_enabled = bool(
            call(
                False,
                getattr(lf.ui, "is_panel_enabled", None),
                _UtilityToolbarController._PLUGIN_MARKETPLACE_PANEL_ID,
            )
        )
        split_mode = call("", getattr(lf.ui, "get_split_view_mode", None))
        alignment = lf.ui.get_model_alignment_state()
        if active_tool == "builtin.align" or alignment.active:
            align_split_mode = split_mode
            if alignment.active:
                align_split_mode = (split_mode, alignment.linked, alignment.display_mode,
                                    alignment.can_swap_roles, alignment.can_delete_pair, alignment.can_undo, alignment.has_pairs,
                                    alignment.auto_running)
            else:
                align_split_mode = (split_mode, lf.ui.get_auto_level_active(), lf.ui.can_auto_level())
            align_can_apply = alignment.can_apply if alignment.active else bool(call(False, getattr(lf.ui, "can_apply_align", None)))
            align_axis_snap = bool(call(True, getattr(lf.ui, "get_align_axis_snap", None)))
            align_edge_to_axis = lf.ui.get_align_edge_to_axis()
            align_preview = alignment.preview if alignment.active else lf.ui.get_align_preview()
        else:
            align_split_mode = None
            align_can_apply = False
            align_axis_snap = True
            align_edge_to_axis = False
            align_preview = False

        if active_tool == "builtin.scale_distance":
            scale_distance_can_apply = bool(
                call(
                    False,
                    getattr(lf.ui, "can_apply_scale_distance", None),
                )
            )
            scale_distance_measured = float(
                call(
                    0.0,
                    getattr(lf.ui, "get_scale_distance_measured", None),
                )
            )
            scale_distance_points = len(
                call(
                    [],
                    getattr(lf.ui, "get_scale_distance_points", None),
                )
            )
        else:
            scale_distance_can_apply = False
            scale_distance_measured = 0.0
            scale_distance_points = 0
        return (
            language_generation,
            trainer_state,
            active_tool,
            active_submode,
            gizmo_type,
            crop_shape,
            crop_operation,
            crop_inverse,
            transform_space,
            pivot_mode,
            multi_transform_mode,
            has_scene,
            num_gaussians,
            has_selection,
            selected_nodes,
            selected_node_types,
            can_transform_selection,
            cropbox_toolbar_signature,
            self._crop_roi_settings_open,
            tool_ids,
            str(call("orbit", lf.get_camera_navigation_mode)).lower() if hasattr(lf, "get_camera_navigation_mode") else "orbit",
            self._viewport_export_controls.visible,
            self._gt_compare_controls._gt_compare_active(),
            self._depth_view_controls._render_mode_selector_open(),
            bool(call(False, getattr(lf.ui, "is_sequencer_visible", None))),
            _bottom_dock_panel_space(_SEQUENCER_PANEL_ID),
            call("", getattr(lf.ui, "get_bottom_dock_active_tab", None)),
            bool(call(False, getattr(lf.ui, "is_bottom_dock_collapsed", None))),
            bool(histogram_mode_available(ui_context)) if ui_context is not None else False,
            asset_manager_enabled,
            plugin_marketplace_enabled,
            bool(call(False, getattr(lf.ui, "is_panel_enabled", None), "lfs.histogram")),
            scale_distance_can_apply,
            scale_distance_measured,
            scale_distance_points,
            self._scale_distance_target_str,
            align_preview,
            align_split_mode,
            align_can_apply,
            align_axis_snap,
            align_edge_to_axis,
            _bottom_dock_panel_space(_HISTOGRAM_PANEL_ID),
        )

    def _on_toolbar_action(self, _handle, _event, args):
        if not args:
            return
        action = str(args[0])
        value = str(args[1]) if len(args) > 1 else ""
        if action == "home" and _event is not None:
            # Shift-click sets the home, Ctrl-click restores the default, as Shift+H and Ctrl+H do.
            if _event.get_bool_parameter("ctrl_key"):
                action = "reset_home"
            elif _event.get_bool_parameter("shift_key"):
                action = "set_home"
        if action == "toggle_viewport_export":
            self._gizmo.clear_active_horizontal_tool()
            self._sync_flag("crop_roi_settings_open", False)
            self._viewport_export_controls.toggle(notify=False)
            self._last_toolbar_signature = None
            self._sync_toolbar_state()
            self._sync_tool_overlays_now()
            return
        if action == "toggle_crop_roi_settings":
            if self._gizmo.cropbox_toolbar_signature(roi_only=True) is None:
                return
            self._viewport_export_controls.close(notify=False)
            self._sync_flag(
                "crop_roi_settings_open", not self._crop_roi_settings_open
            )
            self._last_toolbar_signature = None
            self._sync_toolbar_state()
            self._sync_tool_overlays_now()
            return
        if action == "scale_distance_apply":
            self._viewport_export_controls.close(notify=False)
            self._apply_scale_distance()
            self._last_toolbar_signature = None
            self._sync_toolbar_state()
            self._sync_tool_overlays_now()
            return
        if action == "scale_distance_reset":
            self._viewport_export_controls.close(notify=False)
            self._reset_scale_distance()
            self._last_toolbar_signature = None
            self._sync_toolbar_state()
            self._sync_tool_overlays_now()
            return
        if action in {
            "tool",
            "submode",
            "pivot",
            "selection_mode",
            "crop_object",
            "crop_transform",
            "crop_fit",
            "crop_trim",
            "crop_reset",
            "crop_toggle_inverse",
            "crop_apply",
            "crop_delete",
            "crop_toggle_enabled",
            "model_alignment_control",
            "model_alignment_auto",
            "model_alignment_preview",
            "model_alignment_apply",
            "model_alignment_clear",
            "model_alignment_pairs",
            "align_auto_level",
            "align_toggle_preview",
            "align_apply",
            "align_clear",
            "align_toggle_snap",
            "align_toggle_edge_to_axis",
        }:
            self._viewport_export_controls.close(notify=False)
            self._gizmo.dispatch(action, value)
        else:
            self._utility.dispatch(action, value)
        self._last_toolbar_signature = None
        self._sync_toolbar_state()
        self._sync_tool_overlays_now()


def _ensure_controller():
    global _toolbar_controller
    if _toolbar_controller is None:
        _toolbar_controller = _ViewportToolbarController()


def bind_overlay_model(model):
    _ensure_controller()
    _toolbar_controller.bind_model(model)


def attach_overlay_model_handle(handle):
    _ensure_controller()
    _toolbar_controller.attach_handle(handle)


def update_overlay(doc):
    _ensure_controller()
    return _toolbar_controller.update(doc)


def reset_overlay_state():
    if _toolbar_controller is not None:
        _toolbar_controller.reset()
