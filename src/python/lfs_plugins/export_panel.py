# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Export panel for exporting scene nodes."""

import html
import math
from _lfs_path_io import Path
from typing import Set
from enum import IntEnum

import lichtfeld as lf
from . import rml_widgets
from .scrub_fields import ScrubFieldController, ScrubFieldSpec
from .default_reset import LabelDefaultReset, values_match
from .types import Panel
from .panels import panel_class
from .ui import RuntimeState, native_value as _native_store_value

__lfs_panel_classes__ = ["ExportPanel"]
__lfs_panel_ids__ = ["lfs.export"]


class ExportFormat(IntEnum):
    PLY = 0
    SOG = 1
    SPZ = 2
    HTML_VIEWER = 3
    USD = 4
    NUREC_USDZ = 5
    RAD = 6
    COLMAP = 7
    SSOG = 8
    GLB = 13
    TRIGSBIN = 14
    ASOG = 15
    SCHEMATIC = 16


FORMAT_INFO = (
    (ExportFormat.PLY, "export.format.ply_standard", "export_dialog.format_description.ply"),
    (ExportFormat.SOG, "export.format.sog_supersplat", "export_dialog.format_description.sog"),
    (ExportFormat.SSOG, "export.format.ssog", "export_dialog.format_description.ssog"),
    (ExportFormat.SPZ, "export.format.spz_niantic", "export_dialog.format_description.spz"),
    (ExportFormat.GLB, "export.format.glb_gltf", "export_dialog.format_description.glb"),
    (ExportFormat.TRIGSBIN, "export.format.trigsbin", "export_dialog.format_description.trigsbin"),
    (ExportFormat.ASOG, "export.format.asog", "export_dialog.format_description.asog"),
    (ExportFormat.RAD, "export.format.rad_random_access", "export_dialog.format_description.rad"),
    (ExportFormat.USD, "export.format.usd_openusd", "export_dialog.format_description.usd"),
    (ExportFormat.NUREC_USDZ, "export.format.usdz_nurec", "export_dialog.format_description.nurec_usdz"),
    (ExportFormat.HTML_VIEWER, "export.format.html_viewer", "export_dialog.format_description.html_viewer"),
    (ExportFormat.SCHEMATIC, "export.format.schematic", "export_dialog.format_description.schematic"),
    (ExportFormat.COLMAP, "export.format.colmap_sparse", "export_dialog.format_description.colmap"),
)

_FORMAT_LABEL_KEYS = {fmt: label_key for fmt, label_key, _desc_key in FORMAT_INFO}
FORMAT_DESCRIPTION_KEYS = {fmt: desc_key for fmt, _label_key, desc_key in FORMAT_INFO}

EXPORT_PROGRESS_FORMAT_NAMES = {
    ExportFormat.PLY: "PLY",
    ExportFormat.SOG: "SOG",
    ExportFormat.SSOG: "SSOG",
    ExportFormat.SPZ: "SPZ",
    ExportFormat.GLB: "GLB",
    ExportFormat.TRIGSBIN: "TRiGS",
    ExportFormat.ASOG: "ASOG",
    ExportFormat.SCHEMATIC: "Voxel Schematic",
    ExportFormat.HTML_VIEWER: "HTML",
    ExportFormat.USD: "USD",
    ExportFormat.NUREC_USDZ: "USDZ",
    ExportFormat.RAD: "RAD",
    ExportFormat.COLMAP: "COLMAP",
}

SCRUB_FIELD_DEFS = {
    "sh_degree": ScrubFieldSpec(0.0, 3.0, 1.0, "%d", data_type=int),
}


def _xml_unescape(text):
    return html.unescape(text or "")


def _progress_format_name(fmt):
    return EXPORT_PROGRESS_FORMAT_NAMES.get(fmt, "file")


def _exported_count(node):
    """Splats the export writes: soft-deleted rows are left out."""
    try:
        splat = node.splat_data()
    except Exception:
        splat = None
    if splat is None:
        return int(node.gaussian_count)
    return int(splat.visible_count())


SSOG_DEFAULTS = {
    "lod_levels": 4, "lod_ratio": 0.5, "chunk_count_k": 512,
    "chunk_extent": 16.0, "chunk_min_k": 8, "kmeans_iterations": 10,
}


@panel_class("export")
class ExportPanel(Panel):

    def __init__(self):
        self._format = ExportFormat.PLY
        self._selected_nodes: Set[str] = set()
        self._max_export_sh_degree = 3
        self._export_sh_degree = 3
        self._pinned_sh_degree = True
        self._ssog_folder_name = ""
        self._ssog_bundle = True
        self._ssog_settings = SSOG_DEFAULTS.copy()
        self._export_error_text = None
        self._selected_temporal = False
        self._temporal_needs_fps = False
        self._temporal_settings = dict.fromkeys(("output_fps", "motion_tolerance", "opacity_tolerance"), "")
        self._spz_version = 4  # SPZ container: 4 (zstd) or 3 (legacy gzip)
        self._sog_version = 3  # SOG format: 3 (current) or 2 (legacy)
        self._selection_seeded = False
        self._handle = None
        self._last_node_key = None
        self._last_colmap_key = None
        self._last_lang = ""
        self._exporting = False
        self._last_progress = -1.0
        self._progress_value = "0"
        self._has_models = False
        self._show_new_project = False
        self._cached_export_state = {}
        self._default_reset = LabelDefaultReset(self._reset_default, self._apply_reset)
        self._scrub_fields = ScrubFieldController(
            SCRUB_FIELD_DEFS,
            self._get_scrub_value,
            self._set_scrub_value,
        )
        # RAD export settings
        self._rad_flip_y = False  # Y-flip checkbox (off by default)
        self._rad_streamable = True
        self._include_provenance = True
        self._apply_modifiers = True
        self._doc = None  # Document reference for DOM access
        self._reactive_unsubscribers = []

    # ── Data model ────────────────────────────────────────────

    def _reset_default(self, prop):
        if self._exporting:
            return None
        return {"sh_degree": self._max_export_sh_degree, "spz_version": 4, "sog_version": 3, **SSOG_DEFAULTS}.get(prop)

    def _apply_reset(self, prop, value):
        if self._reset_default(prop) is None:
            return False
        self._scrub_fields.prepare_reset(prop)
        if prop == "sh_degree":
            self._set_sh_degree(value)
            current = self._export_sh_degree
        elif prop == "spz_version":
            self._set_spz_version(value)
            current = self._spz_version
        elif prop == "sog_version":
            self._set_sog_version(value)
            current = self._sog_version
        elif prop in SSOG_DEFAULTS:
            self._set_ssog_setting(prop, value)
            current = self._ssog_settings[prop]
        else:
            return False
        self._scrub_fields.sync_all()
        return values_match(current, value)

    def on_bind_model(self, ctx):
        model = ctx.create_data_model("export")
        if model is None:
            return

        model.bind_func("panel_label", lambda: lf.ui.tr("export.export"))
        model.bind_func("export_label", self._get_export_label)
        model.bind_func("selected_format_label", lambda: lf.ui.tr(_FORMAT_LABEL_KEYS[self._format]))
        model.bind_func("selected_format_description", lambda: lf.ui.tr(FORMAT_DESCRIPTION_KEYS[self._format]))
        model.bind_func("show_splat_settings", lambda: self._has_models and self._format != ExportFormat.COLMAP)
        model.bind_func("hide_export_error", lambda: not self._display_export_error())
        model.bind_func("show_no_models", lambda: not self._has_models)
        model.bind_func("show_new_project", lambda: self._show_new_project)
        model.bind_func("show_model_selection", lambda: self._format != ExportFormat.COLMAP)
        model.bind_func("show_sh_degree", lambda: self._format not in (ExportFormat.COLMAP, ExportFormat.SCHEMATIC))
        model.bind_func("show_ssog_settings", lambda: self._format == ExportFormat.SSOG)
        model.bind_func("ssog_bundle", lambda: self._ssog_bundle)
        model.bind_event("toggle_ssog_bundle", self._on_toggle_ssog_bundle)
        model.bind_func("show_ssog_folder", lambda: not self._ssog_bundle)
        model.bind("ssog_folder_name", self._get_ssog_folder_name, self._set_ssog_folder_name)
        for field in self._ssog_settings:
            model.bind(field, lambda f=field: str(self._ssog_settings[f]),
                       lambda value, f=field: self._set_ssog_setting(f, value))
        model.bind_func("show_temporal_motion", lambda: self._show_temporal_setting("motion_tolerance"))
        model.bind_func("show_temporal_fps", lambda: self._show_temporal_setting("output_fps"))
        model.bind_func("show_temporal_opacity", lambda: self._show_temporal_setting("opacity_tolerance"))
        for field in self._temporal_settings:
            model.bind(field, lambda f=field: self._temporal_settings[f],
                       lambda value, f=field: self._set_temporal_setting(f, value))
        model.bind_func("show_spz_version", lambda: self._format == ExportFormat.SPZ)
        model.bind_func("show_sog_version", lambda: self._format in (ExportFormat.SOG, ExportFormat.SSOG))
        model.bind_func("export_error_text", self._display_export_error)
        model.bind_func("can_export", lambda: not self._bound_export_error())
        model.bind_func("progress_value", lambda: self._progress_value)

        model.bind(
            "sh_degree",
            lambda: str(self._export_sh_degree),
            self._set_sh_degree,
        )
        model.bind(
            "spz_version",
            lambda: str(self._spz_version),
            self._set_spz_version,
        )
        model.bind(
            "sog_version",
            lambda: str(self._sog_version),
            self._set_sog_version,
        )

        model.bind_func("show_form", lambda: not self._exporting)
        model.bind_func("show_progress", lambda: self._exporting)
        model.bind_func("progress_title", self._get_progress_title)
        model.bind_func("progress_pct", self._get_progress_pct)
        model.bind_func("progress_stage", self._get_progress_stage)

        # RAD export settings bindings
        model.bind_func("show_rad_settings", lambda: self._format == ExportFormat.RAD)
        model.bind_func("rad_flip_y", lambda: self._rad_flip_y)
        model.bind(
            "rad_export_mode",
            lambda: "stream" if self._rad_streamable else "non_stream",
            self._set_rad_export_mode,
        )
        model.bind_event("toggle_rad_flip_y", self._on_toggle_rad_flip_y)
        model.bind_func("include_provenance", lambda: self._include_provenance)
        model.bind_func("show_include_provenance", self._show_include_provenance)
        model.bind_event("toggle_include_provenance", self._on_toggle_include_provenance)
        model.bind_func("apply_modifiers", lambda: self._apply_modifiers)
        model.bind_event("toggle_apply_modifiers", self._on_toggle_apply_modifiers)

        model.bind_event("do_import_splat", self._on_import_splat)
        model.bind_event("do_new_project", self._on_new_project)
        model.bind_event("do_cancel", self._on_cancel)
        model.bind_event("do_cancel_export", self._on_cancel_export)
        model.bind_record_list("formats")
        model.bind_record_list("models")

        self._handle = model.get_handle()

    def _on_toggle_ssog_bundle(self, _handle, _ev, _args):
        self._set_ssog_bundle(not self._ssog_bundle)

    def _set_ssog_bundle(self, value):
        self._ssog_bundle = bool(value)
        self._dirty_model("ssog_bundle", "show_ssog_folder", "can_export", "export_error_text")

    def _get_ssog_folder_name(self):
        if self._ssog_folder_name:
            return self._ssog_folder_name
        names = self._get_selected_node_names()
        return f"{names[0]}_ssog" if names else "scene_ssog"

    def _set_ssog_folder_name(self, value):
        self._ssog_folder_name = str(value).strip()
        self._dirty_model("ssog_folder_name", "can_export", "export_error_text")

    def _valid_ssog_folder_name(self):
        name = self._get_ssog_folder_name()
        return bool(name) and name not in {".", ".."} and not any(c in name for c in '/\\:')

    def _set_ssog_setting(self, field, value):
        bounds = {
            "lod_levels": (int, 1, 8), "lod_ratio": (float, 0.1, 0.9),
            "chunk_count_k": (int, 1, 2147483), "chunk_extent": (float, 0.01, 1e6),
            "chunk_min_k": (int, 0, 2147483), "kmeans_iterations": (int, 1, 1000),
        }
        cast, low, high = bounds[field]
        try:
            self._ssog_settings[field] = cast(max(low, min(high, float(value))))
        except (ValueError, TypeError, OverflowError):
            return
        self._dirty_model(field)

    def _set_sh_degree(self, v):
        try:
            degree = max(0, min(self._max_export_sh_degree, int(float(v))))
        except (ValueError, TypeError):
            return

        self._pinned_sh_degree = (degree == self._max_export_sh_degree)

        if degree == self._export_sh_degree:
            return

        self._export_sh_degree = degree
        self._dirty_model("sh_degree")

    def _compute_max_export_sh_degree(self, nodes) -> int:
        """Lowest max_sh_degree across selected splats (caps the export to a value all selected splats can produce)."""
        selected = [n for n in nodes if n.name in self._selected_nodes]
        if not selected:
            return 3
        degrees = []
        for node in selected:
            try:
                data = node.splat_data()
            except Exception:
                data = None
            if data is None:
                continue
            try:
                degrees.append(int(data.max_sh_degree))
            except Exception:
                pass
        if not degrees:
            return 3
        return max(0, min(3, min(degrees)))

    def _refresh_sh_degree_bounds(self, nodes):
        new_max = self._compute_max_export_sh_degree(nodes)

        spec_changed = new_max != self._max_export_sh_degree
        self._max_export_sh_degree = new_max

        if spec_changed:
            self._scrub_fields.set_spec(
                "sh_degree",
                ScrubFieldSpec(0.0, float(new_max), 1.0, "%d", data_type=int),
            )

        if self._pinned_sh_degree:
            new_value = new_max
        else:
            new_value = max(0, min(new_max, self._export_sh_degree))

        if new_value != self._export_sh_degree:
            self._export_sh_degree = new_value
            self._dirty_model("sh_degree")

    def _on_toggle_rad_flip_y(self, _handle, _ev, _args):
        self._rad_flip_y = not self._rad_flip_y
        self._dirty_model("rad_flip_y")

    def _show_include_provenance(self):
        if self._format in (ExportFormat.COLMAP, ExportFormat.SCHEMATIC):
            return False
        if self._format == ExportFormat.GLB or (self._format == ExportFormat.SPZ and self._spz_version == 3):
            return False
        return True

    def _on_toggle_include_provenance(self, _handle, _ev, _args):
        self._include_provenance = not self._include_provenance
        self._dirty_model("include_provenance")

    def _on_toggle_apply_modifiers(self, _handle, _ev, _args):
        self._apply_modifiers = not self._apply_modifiers
        self._dirty_model("apply_modifiers")

    def _set_rad_export_mode(self, value):
        streamable = str(value) != "non_stream"
        if streamable == self._rad_streamable:
            return
        self._rad_streamable = streamable
        self._dirty_model("rad_export_mode")

    def _set_spz_version(self, value):
        try:
            version = int(float(value))
        except (ValueError, TypeError):
            return
        if version not in (3, 4) or version == self._spz_version:
            return
        self._spz_version = version
        self._dirty_model("spz_version", "show_include_provenance")

    def _set_sog_version(self, value):
        try:
            version = int(float(value))
        except (ValueError, TypeError):
            return
        if version not in (2, 3) or version == self._sog_version:
            return
        self._sog_version = version
        self._dirty_model("sog_version")

    def _get_scrub_value(self, prop):
        del prop
        return self._export_sh_degree

    def _set_scrub_value(self, prop, value):
        del prop
        self._set_sh_degree(value)

    # ── Lifecycle ─────────────────────────────────────────────

    def on_mount(self, doc):
        super().on_mount(doc)
        self._doc = doc
        self._cached_export_state = self._export_state()
        self._exporting = bool(self._cached_export_state.get("active", False))
        self._last_progress = -1.0
        self._selection_seeded = False
        self._last_node_key = None
        self._last_colmap_key = None
        self._last_lang = lf.ui.get_current_language()

        export_form = doc.get_element_by_id("export-form")
        if export_form:
            export_form.add_event_listener("submit", self._on_export_submit)

        format_list = doc.get_element_by_id("format-list")
        if format_list:
            format_list.add_event_listener("click", self._on_format_click)

        btn_all = doc.get_element_by_id("btn-select-all")
        if btn_all:
            btn_all.add_event_listener("click", self._on_select_all)

        btn_none = doc.get_element_by_id("btn-select-none")
        if btn_none:
            btn_none.add_event_listener("click", self._on_select_none)

        model_list = doc.get_element_by_id("model-list")
        if model_list:
            model_list.add_event_listener("change", self._on_model_toggle)
            model_list.add_event_listener("click", self._on_model_toggle)

        self._rebuild_format_records()
        scene_nodes = self._scene_nodes()
        self._update_new_project_visibility(scene_nodes)
        self._rebuild_model_records(scene_nodes)
        self._scrub_fields.mount(doc)
        self._default_reset.mount(doc)
        self._subscribe_reactive_state()

    def _subscribe_reactive_state(self):
        if self._reactive_unsubscribers:
            return

        self._reactive_unsubscribers = [
            RuntimeState.scene_generation.subscribe(lambda _value: self._request_scene_update()),
            RuntimeState.export_progress_state.subscribe(lambda _value: self._request_reactive_update()),
            RuntimeState.language_generation.subscribe(lambda _value: self._request_reactive_update()),
        ]

    def _unsubscribe_reactive_state(self):
        for unsubscribe in self._reactive_unsubscribers:
            try:
                unsubscribe()
            except Exception:
                pass
        self._reactive_unsubscribers = []

    def _request_scene_update(self):
        self._last_node_key = None
        self._last_colmap_key = None
        self._request_reactive_update()

    def _request_reactive_update(self):
        if self._handle:
            rml_widgets.request_model_update(self._handle)

    def on_update(self, doc):
        # Drag export can start outside this panel. Opening it during that job
        # must show progress directly, without exposing the manual export form.
        if self._exporting or self._export_state().get("active", False):
            dirty = self._update_export_progress()
            dirty |= self._scrub_fields.sync_all()
            return dirty

        if self._last_progress >= 0.0:
            self._last_progress = -1.0
            self._progress_value = "0"
            self._dirty_model("show_form", "show_progress")
            self._scrub_fields.sync_all()
            return True

        dirty = False
        requested = lf.ui.take_splat_export_request()
        if requested:
            self._selected_nodes = set(requested)
            self._selection_seeded = True
            self._pinned_sh_degree = True
            self._last_node_key = None
            if self._format == ExportFormat.COLMAP:
                self._format = ExportFormat.PLY
                self._rebuild_format_records()
                self._dirty_model()
            self._dirty_model("export_label", "can_export", "export_error_text")
            dirty = True
        current_lang = lf.ui.get_current_language()
        if current_lang != self._last_lang:
            self._last_lang = current_lang
            self._dirty_model()
            self._rebuild_format_records()
            self._last_node_key = None
            dirty = True

        scene_nodes = self._scene_nodes()
        dirty |= self._update_new_project_visibility(scene_nodes)
        splat_nodes = [node for node in scene_nodes if self._is_exportable_splat(node)]
        # Parentage is in the key so a regroup rebuilds once, and a quiet frame does not.
        node_key = self._model_structure_key(scene_nodes)
        if self._sync_selection(splat_nodes):
            self._rebuild_model_records(scene_nodes)
            self._dirty_model("export_label", "can_export", "export_error_text")
            dirty = True

        if node_key != self._last_node_key:
            self._last_node_key = node_key
            self._rebuild_model_records(scene_nodes)
            self._dirty_model("show_no_models", "show_splat_settings", "can_export", "export_error_text")
            dirty = True

        colmap_key = (self._format, self._get_colmap_export_info(), self._can_export_colmap())
        if colmap_key != self._last_colmap_key:
            self._last_colmap_key = colmap_key
            self._dirty_model("can_export", "export_error_text")
            dirty = True

        dirty |= self._scrub_fields.sync_all()
        return dirty

    def on_scene_changed(self, doc):
        self._last_node_key = None
        self._last_colmap_key = None

    def on_unmount(self, doc):
        self._unsubscribe_reactive_state()
        doc.remove_data_model("export")
        self._handle = None
        self._doc = None
        self._scrub_fields.unmount()
        self._default_reset.unmount()

    # ── Helpers ──────────────────────────────────────────────

    def _dirty_model(self, *fields):
        if not self._handle:
            return
        if not fields or "can_export" in fields or "export_error_text" in fields:
            self._export_error_text = None
        if not fields:
            self._handle.dirty_all()
            return
        if ("can_export" in fields or "export_error_text" in fields) and "hide_export_error" not in fields:
            self._handle.dirty("hide_export_error")
        for field in fields:
            self._handle.dirty(field)

    def _get_export_label(self):
        tr = lf.ui.tr
        if self._format != ExportFormat.COLMAP and len(self._selected_nodes) > 1:
            return tr("export_dialog.export_merged")
        return tr("export_dialog.export_file")

    def _get_colmap_export_info(self):
        try:
            return lf.get_colmap_export_info()
        except Exception:
            return None

    def _get_colmap_export_extension(self):
        info = self._get_colmap_export_info()
        return info[1] if info is not None else "txt"

    def _get_colmap_suggested_export_path_raw(self):
        info = self._get_colmap_export_info()
        source_path = info[0] if info is not None else ""
        if not source_path:
            return ""

        path = Path(source_path)
        if path.parent.name == "sparse":
            return str(path.parent)
        return source_path

    def _colmap_sparse_data_exists(self, folder):
        path = Path(folder)
        for file_name in (
            "cameras.bin",
            "images.bin",
            "points3D.bin",
            "cameras.txt",
            "images.txt",
            "points3D.txt",
        ):
            if (path / file_name).exists():
                return True
        return False

    def _show_temporal_setting(self, field):
        if not self._selected_temporal:
            return False
        if field == "opacity_tolerance":
            return self._format in (ExportFormat.PLY, ExportFormat.ASOG)
        if field == "output_fps":
            return self._temporal_needs_fps and self._format in (ExportFormat.TRIGSBIN, ExportFormat.ASOG)
        return self._format in (ExportFormat.TRIGSBIN, ExportFormat.ASOG, ExportFormat.PLY)

    def _set_temporal_setting(self, field, value):
        self._temporal_settings[field] = str(value)
        self._dirty_model("can_export", "export_error_text")

    def _temporal_options(self):
        options = {}
        for field, text in self._temporal_settings.items():
            if not self._show_temporal_setting(field) or not text.strip():
                continue
            try:
                value = float(text)
            except ValueError:
                return None
            if not math.isfinite(value):
                return None
            if field == "opacity_tolerance":
                if not 0 <= value <= 1:
                    return None
            elif value <= 0:
                return None
            options[field] = value
        return options

    def _bound_export_error(self):
        if self._export_error_text is None:
            self._export_error_text = self._get_export_error_text()
        return self._export_error_text

    def _display_export_error(self):
        if self._format != ExportFormat.COLMAP and not self._has_models:
            return ""
        return self._bound_export_error()

    def _get_export_error_text(self):
        tr = lf.ui.tr
        if self._format != ExportFormat.COLMAP:
            if not self._selected_nodes:
                return tr("export.select_at_least_one")
            options = self._temporal_options()
            if options is None:
                return tr("shader.invalid_value")
            reason = lf.ui.temporal_splat_export_error(
                int(self._format), self._get_selected_node_names(),
                options.get("output_fps"), options.get("opacity_tolerance"))
            if reason:
                return reason
            if self._format == ExportFormat.SSOG and not self._ssog_bundle and not self._valid_ssog_folder_name():
                return tr("export_dialog.invalid_folder_name")
            return ""

        try:
            if lf.ui.get_content_type() != "dataset":
                return tr("export_dialog.colmap_requires_dataset")
            if self._get_colmap_export_info() is None:
                return tr("export_dialog.colmap_no_sparse")
            scene = lf.get_scene()
            if scene is None or int(getattr(scene, "active_camera_count", 0)) <= 0:
                return tr("export_dialog.colmap_no_cameras")
        except Exception:
            return tr("export_dialog.colmap_unavailable")

        return ""

    def _sync_selection(self, nodes):
        node_names = {node.name for node in nodes}

        if not node_names:
            changed = bool(self._selected_nodes) or self._selection_seeded
            self._selected_nodes.clear()
            self._selection_seeded = False
            self._pinned_sh_degree = True
            return changed

        if not self._selection_seeded:
            self._selected_nodes = node_names
            self._pinned_sh_degree = True
            self._selection_seeded = True
            self._refresh_sh_degree_bounds(nodes)
            return True

        selected_nodes = self._selected_nodes & node_names
        if selected_nodes != self._selected_nodes:
            self._selected_nodes = selected_nodes
            return True

        return False

    def _get_checkbox_from_event(self, event):
        container = event.current_target()
        target = rml_widgets.find_ancestor_with_attribute(
            event.target(), "data-node-name", container
        )
        if target is None:
            return None, None

        checkbox = target
        if (
            checkbox.tag_name != "input"
            or checkbox.get_attribute("type", "") != "checkbox"
        ):
            checkbox = target.query_selector('input[type="checkbox"]')
        if checkbox is None:
            return None, None

        node_name = _xml_unescape(checkbox.get_attribute("data-node-name", ""))
        if not node_name:
            return None, None

        return checkbox, node_name

    # ── Retained model updates ────────────────────────────────

    def _rebuild_format_records(self):
        if not self._handle:
            return
        tr = lf.ui.tr
        self._handle.update_record_list(
            "formats",
            [
                {
                    "index": str(int(fmt)),
                    "label": tr(label_key),
                    "description": tr(desc_key),
                    "selected": fmt == self._format,
                }
                for fmt, label_key, desc_key in FORMAT_INFO
            ],
        )

    def _scene_nodes(self):
        try:
            scene = lf.get_scene()
            if scene is None:
                return []
            return list(scene.get_nodes())
        except Exception:
            return []

    def _is_empty_scene(self, nodes):
        return not nodes and lf.ui.get_content_type() == "empty"

    def _update_new_project_visibility(self, nodes):
        show_new_project = self._is_empty_scene(nodes)
        if show_new_project == self._show_new_project:
            return False
        self._show_new_project = show_new_project
        self._dirty_model("show_new_project")
        return True

    def _is_group_node(self, node):
        return node.type == lf.scene.NodeType.GROUP

    def _is_exportable_splat(self, node):
        return node.type == lf.scene.NodeType.SPLAT and not node.read_only and int(node.gaussian_count) > 0

    def _node_id(self, node):
        value = getattr(node, "id", None)
        return None if value is None else int(value)

    def _parent_id(self, node):
        value = getattr(node, "parent_id", -1)
        return -1 if value is None else int(value)

    def _child_ids(self, node):
        return tuple(int(child) for child in (getattr(node, "children", ()) or ()))

    def _indent(self, depth):
        # Depth 0 keeps the row's 4dp left padding, so a scene with no group does not shift.
        return f"{4 + depth * 12}dp"

    def _splat_row(self, node, depth):
        return {
            "name": node.name,
            "selected": node.name in self._selected_nodes,
            "count_text": f"({_exported_count(node):,})",
            "is_group": False,
            "partial": False,
            "indent": self._indent(depth),
            "group_id": "",
        }

    def _group_id_text(self, node):
        node_id = self._node_id(node)
        return str(node_id) if node_id is not None else node.name

    def _model_structure_key(self, nodes):
        parts = []
        for node in nodes:
            is_group = self._is_group_node(node)
            if not is_group and not self._is_exportable_splat(node):
                continue
            parts.append((
                self._node_id(node), node.name, 1 if is_group else 0,
                self._parent_id(node), int(node.gaussian_count), self._child_ids(node),
            ))
        return tuple(parts)

    def _tree(self, nodes):
        by_id = {}
        for node in nodes:
            node_id = self._node_id(node)
            if node_id is not None:
                by_id[node_id] = node
        child_map = {node_id: [] for node_id in by_id}
        for node in nodes:
            node_id = self._node_id(node)
            parent_id = self._parent_id(node)
            if node_id is not None and parent_id in child_map:
                child_map[parent_id].append(node)
        for node_id, node in by_id.items():
            child_ids = self._child_ids(node)
            if not child_ids:
                continue
            seen = set()
            ordered = []
            for child_id in child_ids:
                child = by_id.get(child_id)
                if child is None or child_id in seen:
                    continue
                ordered.append(child)
                seen.add(child_id)
            for child in child_map[node_id]:
                child_id = self._node_id(child)
                if child_id not in seen:
                    ordered.append(child)
                    seen.add(child_id)
            child_map[node_id] = ordered
        roots = [
            node for node in nodes
            if self._node_id(node) is None or self._parent_id(node) not in by_id
        ]
        return child_map, roots

    def _descendant_splats(self, node, child_map):
        found = []

        def walk(current):
            if self._is_exportable_splat(current):
                found.append(current)
            for child in child_map.get(self._node_id(current), ()):
                walk(child)

        for child in child_map.get(self._node_id(node), ()):
            walk(child)
        return found

    def _group_splat_names(self, group_id, nodes):
        child_map, _roots = self._tree(nodes)
        wanted = str(group_id)
        for node in nodes:
            if self._is_group_node(node) and self._group_id_text(node) == wanted:
                return [splat.name for splat in self._descendant_splats(node, child_map)]
        return []

    def _model_rows(self, nodes):
        if not any(self._is_group_node(node) for node in nodes):
            return [self._splat_row(node, 0) for node in nodes if self._is_exportable_splat(node)]

        child_map, roots = self._tree(nodes)
        rows = []

        def emit(node, depth):
            if self._is_group_node(node):
                splats = self._descendant_splats(node, child_map)
                if not splats:
                    return
                chosen = sum(splat.name in self._selected_nodes for splat in splats)
                rows.append({
                    "name": node.name,
                    "selected": chosen == len(splats),
                    "partial": 0 < chosen < len(splats),
                    "is_group": True,
                    "count_text": f"({sum(_exported_count(splat) for splat in splats):,})",
                    "indent": self._indent(depth),
                    "group_id": self._group_id_text(node),
                })
                for child in child_map.get(self._node_id(node), ()):
                    emit(child, depth + 1)
                return
            if self._is_exportable_splat(node):
                rows.append(self._splat_row(node, depth))
                return
            for child in child_map.get(self._node_id(node), ()):
                emit(child, depth)

        for root in roots:
            emit(root, 0)
        return rows

    def _rebuild_model_records(self, nodes):
        temporal_assets = [
            data
            for node in nodes if node.name in self._selected_nodes
            for data in (node.splat_data(),)
            if data is not None and data.is_temporal
        ]
        self._selected_temporal = bool(temporal_assets)
        self._temporal_needs_fps = any(not data.has_temporal_frame_rate for data in temporal_assets)
        self._dirty_model("show_temporal_motion", "show_temporal_fps", "show_temporal_opacity")
        if self._format == ExportFormat.SSOG:
            self._dirty_model("ssog_folder_name")
        rows = self._model_rows(nodes)
        if self._handle:
            self._handle.update_record_list("models", rows)
        self._has_models = any(not row["is_group"] for row in rows)
        self._refresh_sh_degree_bounds(nodes)

    # ── Event handlers ────────────────────────────────────────

    def _on_format_click(self, ev):
        container = ev.current_target()
        target = rml_widgets.find_ancestor_with_attribute(
            ev.target(), "data-format-idx", container
        )
        if target is None:
            return

        try:
            new_format = ExportFormat(int(target.get_attribute("data-format-idx", "")))
        except ValueError:
            return

        if new_format == self._format:
            return

        self._format = new_format
        self._rebuild_format_records()
        # Dirty format-dependent settings visibility when format changes
        self._dirty_model(
            "selected_format_label",
            "selected_format_description",
            "show_splat_settings",
            "show_ssog_settings",
            "show_temporal_motion",
            "show_temporal_fps",
            "show_temporal_opacity",
            "ssog_bundle",
            "show_ssog_folder",
            "ssog_folder_name",
            "show_rad_settings",
            "show_model_selection",
            "show_sh_degree",
            "show_spz_version",
            "show_sog_version",
            "show_include_provenance",
            "export_error_text",
            "rad_flip_y",
            "rad_export_mode",
            "spz_version",
            "sog_version",
            "can_export",
            "export_label",
        )

    def _on_model_toggle(self, ev):
        checkbox, node_name = self._get_checkbox_from_event(ev)
        if checkbox is None:
            return

        nodes = self._scene_nodes()
        group_id = checkbox.get_attribute("data-group-id", "")
        if group_id:
            names = self._group_splat_names(group_id, nodes)
            if checkbox.has_attribute("checked"):
                self._selected_nodes.update(names)
            else:
                self._selected_nodes.difference_update(names)
        elif checkbox.has_attribute("checked"):
            self._selected_nodes.add(node_name)
        else:
            self._selected_nodes.discard(node_name)

        self._rebuild_model_records(nodes)
        self._dirty_model("can_export", "export_label", "export_error_text")

    def _on_select_all(self, _ev):
        nodes = self._scene_nodes()
        self._selected_nodes = {node.name for node in nodes if self._is_exportable_splat(node)}
        self._rebuild_model_records(nodes)
        self._dirty_model("can_export", "export_label", "export_error_text")

    def _on_select_none(self, _ev):
        nodes = self._scene_nodes()
        self._selected_nodes.clear()
        self._rebuild_model_records(nodes)
        self._dirty_model("can_export", "export_label", "export_error_text")

    def _on_export_submit(self, ev):
        self._do_export()
        ev.stop_propagation()

    def _on_import_splat(self, _handle, _ev, _args):
        if self._has_models:
            return

        from .file_menu import ImportPlyOperator

        ImportPlyOperator().execute(None)

    def _on_new_project(self, _handle, _ev, _args):
        if not self._is_empty_scene(self._scene_nodes()):
            return

        from .import_panels import open_new_project_panel

        if open_new_project_panel():
            lf.ui.set_panel_enabled("lfs.export", False)

    def _on_cancel(self, _handle, _ev, _args):
        if self._exporting:
            lf.ui.cancel_export()
        lf.ui.set_panel_enabled("lfs.export", False)

    def _on_cancel_export(self, _handle, _ev, _args):
        if self._exporting:
            lf.ui.cancel_export()

    # ── Export logic ──────────────────────────────────────────

    def _get_splat_nodes(self):
        try:
            return [node for node in self._scene_nodes() if self._is_exportable_splat(node)]
        except Exception:
            return []

    def _can_export_colmap(self):
        try:
            if lf.ui.get_content_type() != "dataset":
                return False
            scene = lf.get_scene()
            return (
                self._get_colmap_export_info() is not None
                and scene is not None
                and int(getattr(scene, "active_camera_count", 0)) > 0
            )
        except Exception:
            return False

    def _can_export(self):
        return not self._get_export_error_text()

    def _get_selected_node_names(self):
        selected = []
        for node in self._get_splat_nodes():
            if node.name in self._selected_nodes:
                selected.append(node.name)
        return selected

    def _get_save_path(self, default_name):
        if self._format == ExportFormat.SSOG:
            if self._ssog_bundle:
                return lf.ui.save_ssog_file_dialog(default_name)
            if not self._valid_ssog_folder_name():
                return ""
            parent = lf.ui.open_folder_dialog()
            return str(Path(parent) / self._get_ssog_folder_name()) if parent else ""
        if self._format == ExportFormat.PLY:
            return lf.ui.save_ply_file_dialog(default_name)
        if self._format == ExportFormat.SOG:
            return lf.ui.save_sog_file_dialog(default_name)
        if self._format == ExportFormat.SPZ:
            return lf.ui.save_spz_file_dialog(default_name)
        if self._format == ExportFormat.SCHEMATIC:
            return lf.ui.save_schematic_file_dialog(default_name)
        if self._format == ExportFormat.ASOG:
            return lf.ui.save_asog_file_dialog(default_name)
        if self._format == ExportFormat.TRIGSBIN:
            return lf.ui.save_trigsbin_file_dialog(default_name)
        if self._format == ExportFormat.GLB:
            return lf.ui.save_glb_file_dialog(default_name)
        if self._format == ExportFormat.USD:
            return lf.ui.save_usd_file_dialog(default_name)
        if self._format == ExportFormat.NUREC_USDZ:
            return lf.ui.save_usdz_file_dialog(default_name)
        if self._format == ExportFormat.HTML_VIEWER:
            return lf.ui.save_html_file_dialog(default_name)
        if self._format == ExportFormat.RAD:
            return lf.ui.save_rad_file_dialog(default_name)
        if self._format == ExportFormat.COLMAP:
            try:
                default_path = self._get_colmap_suggested_export_path_raw()
                return lf.ui.select_colmap_sparse_folder_dialog(default_path)
            except Exception:
                return ""
        return None

    def _confirm_colmap_overwrite(self, path, selected_nodes):
        tr = lf.ui.tr
        from .localization import safe_format

        written_files = safe_format(
            tr("export_dialog.colmap_writes_sparse"),
            self._get_colmap_export_extension(),
        )
        message = (
            f"{tr('runtime.colmap_overwrite_message')}\n"
            f"{path}\n\n"
            f"{written_files}."
        )
        overwrite_label = tr("export.overwrite")

        def on_result(button_label):
            if button_label == overwrite_label:
                self._start_export(path, selected_nodes)

        lf.ui.confirm_dialog(
            tr("export.format.colmap_sparse"),
            message,
            [overwrite_label, tr("common.cancel")],
            on_result,
        )

    def _do_export(self):
        if not self._can_export():
            self._dirty_model("can_export", "export_error_text")
            return

        selected_nodes = [] if self._format == ExportFormat.COLMAP else self._get_selected_node_names()
        if self._format == ExportFormat.COLMAP:
            default_name = "colmap_sparse"
        else:
            default_name = selected_nodes[0]
            try:
                iteration = lf.trainer_current_iteration()
                if iteration > 0:
                    default_name = f"{default_name}_{iteration}"
            except Exception:
                pass
        path = self._get_save_path(default_name)

        if path:
            if self._format == ExportFormat.SSOG and (Path(path) / "lod-meta.json").exists():
                tr = lf.ui.tr
                overwrite_label = tr("export.overwrite")
                lf.ui.confirm_dialog(
                    tr("export.format.ssog"),
                    f"{tr('export_dialog.ssog_overwrite')}\n{path}",
                    [overwrite_label, tr("common.cancel")],
                    lambda reply: self._start_export(path, selected_nodes) if reply == overwrite_label else None,
                )
                return
            if self._format == ExportFormat.COLMAP:
                if self._colmap_sparse_data_exists(path):
                    self._confirm_colmap_overwrite(path, selected_nodes)
                    return

            self._start_export(path, selected_nodes)

    def _start_export(self, path, selected_nodes):
        if path:
            self._exporting = True
            self._last_progress = -1.0
            self._progress_value = "0"
            self._cached_export_state = {
                "active": True,
                "progress": 0.0,
                "stage": lf.ui.tr("runtime.task_starting"),
                "format": _progress_format_name(self._format),
            }
            self._dirty_model(
                "show_form",
                "show_progress",
                "progress_title",
                "progress_pct",
                "progress_stage",
                "progress_value",
            )

            try:
                lf.export_scene(
                    int(self._format),
                    path,
                    selected_nodes,
                    0 if self._format == ExportFormat.SCHEMATIC else self._export_sh_degree,
                    rad_flip_y=self._rad_flip_y,
                    rad_streamable=self._rad_streamable,
                    spz_version=self._spz_version,
                    sog_version=self._sog_version,
                    include_provenance=self._include_provenance,
                    apply_modifiers=self._apply_modifiers,
                    **self._ssog_settings,
                    **(self._temporal_options() or {}),
                )
            finally:
                self._request_reactive_update()

    # ── Progress helpers ─────────────────────────────────────

    def _get_progress_title(self):
        fmt = self._cached_export_state.get("format", "file")
        return lf.ui.tr("progress.exporting").replace("%s", fmt)

    def _get_progress_pct(self):
        return f"{self._cached_export_state.get('progress', 0.0) * 100:.0f}%"

    def _get_progress_stage(self):
        return self._cached_export_state.get("stage", "")

    def _export_state(self):
        state = _native_store_value("export_progress_state", None)
        if isinstance(state, dict):
            return dict(state)
        return lf.ui.get_export_state()

    def _update_export_progress(self):
        state = self._export_state()
        previous_format = self._cached_export_state.get("format")
        previous_stage = self._cached_export_state.get("stage")
        self._cached_export_state = state
        if not state.get("active", False):
            self._exporting = False
            self._selection_seeded = False
            self._last_progress = -1.0
            self._progress_value = "0"
            self._dirty_model(
                "show_form",
                "show_progress",
                "progress_value",
                "progress_title",
                "progress_pct",
                "progress_stage",
            )
            lf.ui.set_panel_enabled("lfs.export", False)
            return True

        progress = state.get("progress", 0.0)
        current_format = state.get("format", "file")
        current_stage = state.get("stage", "")
        was_exporting = self._exporting
        self._exporting = True
        self._request_reactive_update()
        if (
            progress != self._last_progress
            or current_format != previous_format
            or current_stage != previous_stage
            or not was_exporting
        ):
            self._last_progress = progress
            self._progress_value = str(progress)
            self._dirty_model(
                "show_form",
                "show_progress",
                "progress_value",
                "progress_title",
                "progress_pct",
                "progress_stage",
            )
            return True

        return False
