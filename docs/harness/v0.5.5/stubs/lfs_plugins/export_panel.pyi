from typing import Any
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
FORMAT_INFO: Any
FORMAT_DESCRIPTION_KEYS: Any
EXPORT_PROGRESS_FORMAT_NAMES: Any
SCRUB_FIELD_DEFS: Any

def _xml_unescape(text):
    ...

def _progress_format_name(fmt):
    ...

def _exported_count(node):
    ...
SSOG_DEFAULTS = {'lod_levels': 4, 'lod_ratio': 0.5, 'chunk_count_k': 512, 'chunk_extent': 16.0, 'chunk_min_k': 8, 'kmeans_iterations': 10}

@panel_class('export')
class ExportPanel(Panel):

    def __init__(self):
        ...

    def _reset_default(self, prop):
        ...

    def _apply_reset(self, prop, value):
        ...

    def on_bind_model(self, ctx):
        ...

    def _on_toggle_ssog_bundle(self, _handle, _ev, _args):
        ...

    def _set_ssog_bundle(self, value):
        ...

    def _get_ssog_folder_name(self):
        ...

    def _set_ssog_folder_name(self, value):
        ...

    def _valid_ssog_folder_name(self):
        ...

    def _set_ssog_setting(self, field, value):
        ...

    def _set_sh_degree(self, v):
        ...

    def _compute_max_export_sh_degree(self, nodes) -> int:
        ...

    def _refresh_sh_degree_bounds(self, nodes):
        ...

    def _on_toggle_rad_flip_y(self, _handle, _ev, _args):
        ...

    def _show_include_provenance(self):
        ...

    def _on_toggle_include_provenance(self, _handle, _ev, _args):
        ...

    def _set_rad_export_mode(self, value):
        ...

    def _set_spz_version(self, value):
        ...

    def _get_scrub_value(self, prop):
        ...

    def _set_scrub_value(self, prop, value):
        ...

    def on_mount(self, doc):
        ...

    def _subscribe_reactive_state(self):
        ...

    def _unsubscribe_reactive_state(self):
        ...

    def _request_scene_update(self):
        ...

    def _request_reactive_update(self):
        ...

    def on_update(self, doc):
        ...

    def on_scene_changed(self, doc):
        ...

    def on_unmount(self, doc):
        ...

    def _dirty_model(self, *fields):
        ...

    def _get_export_label(self):
        ...

    def _get_colmap_export_info(self):
        ...

    def _get_colmap_export_extension(self):
        ...

    def _get_colmap_suggested_export_path_raw(self):
        ...

    def _colmap_sparse_data_exists(self, folder):
        ...

    def _show_temporal_setting(self, field):
        ...

    def _set_temporal_setting(self, field, value):
        ...

    def _temporal_options(self):
        ...

    def _bound_export_error(self):
        ...

    def _display_export_error(self):
        ...

    def _get_export_error_text(self):
        ...

    def _sync_selection(self, nodes):
        ...

    def _get_checkbox_from_event(self, event):
        ...

    def _rebuild_format_records(self):
        ...

    def _scene_nodes(self):
        ...

    def _is_empty_scene(self, nodes):
        ...

    def _update_new_project_visibility(self, nodes):
        ...

    def _is_group_node(self, node):
        ...

    def _is_exportable_splat(self, node):
        ...

    def _node_id(self, node):
        ...

    def _parent_id(self, node):
        ...

    def _child_ids(self, node):
        ...

    def _indent(self, depth):
        ...

    def _splat_row(self, node, depth):
        ...

    def _group_id_text(self, node):
        ...

    def _model_structure_key(self, nodes):
        ...

    def _tree(self, nodes):
        ...

    def _descendant_splats(self, node, child_map):
        ...

    def _group_splat_names(self, group_id, nodes):
        ...

    def _model_rows(self, nodes):
        ...

    def _rebuild_model_records(self, nodes):
        ...

    def _on_format_click(self, ev):
        ...

    def _on_model_toggle(self, ev):
        ...

    def _on_select_all(self, _ev):
        ...

    def _on_select_none(self, _ev):
        ...

    def _on_export(self, _handle, _ev, _args):
        ...

    def _on_export_submit(self, ev):
        ...

    def _on_import_splat(self, _handle, _ev, _args):
        ...

    def _on_new_project(self, _handle, _ev, _args):
        ...

    def _on_cancel(self, _handle, _ev, _args):
        ...

    def _on_cancel_export(self, _handle, _ev, _args):
        ...

    def _get_splat_nodes(self):
        ...

    def _can_export_colmap(self):
        ...

    def _can_export(self):
        ...

    def _get_selected_node_names(self):
        ...

    def _get_save_path(self, default_name):
        ...

    def _confirm_colmap_overwrite(self, path, selected_nodes):
        ...

    def _do_export(self):
        ...

    def _start_export(self, path, selected_nodes):
        ...

    def _get_progress_title(self):
        ...

    def _get_progress_pct(self):
        ...

    def _get_progress_stage(self):
        ...

    def _export_state(self):
        ...

    def _update_export_progress(self):
        ...
