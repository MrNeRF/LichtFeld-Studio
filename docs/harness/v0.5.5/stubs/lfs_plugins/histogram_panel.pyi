from __future__ import annotations
from typing import Any
import bisect
import logging
import math
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from collections import OrderedDict
from typing import Iterable
import lichtfeld as lf
from .histogram_support import METRICS, METRIC_BY_ID, histogram_mode_available, histogram_tr
from . import rml_widgets as w
from .types import Panel
from .panels import panel_class
from .scrub_fields import ScrubFieldController, ScrubFieldSpec
from .default_reset import LabelDefaultReset, values_match
from .ui import RuntimeState
DEFAULT_HISTOGRAM_BIN_COUNT = 56
MIN_HISTOGRAM_BIN_COUNT = 16
MAX_HISTOGRAM_BIN_COUNT = 128
SORTED_SAMPLE_POINTS = 4096
DEFAULT_COMPARE_X_BIN_COUNT = 20
DEFAULT_COMPARE_Y_BIN_COUNT = 20
MIN_COMPARE_BIN_COUNT = 8
MAX_COMPARE_BIN_COUNT = 48
HISTOGRAM_BAR_GAP = 2.0
HISTOGRAM_ZOOM_STEP = 0.8
RML_KM_CTRL: Any
RML_KM_SHIFT: Any
RML_KM_ALT: Any
RML_KM_META: Any

def _tr(key: str, fallback: str) -> str:
    ...

def _trf(key: str, fallback: str, **kwargs) -> str:
    ...

def _metric_source(metric_id: str) -> str:
    ...

class _NodeSnapshot:
    __slots__ = ...

    def __init__(self, node):
        ...

class _SceneSnapshot:

    def __init__(self, scene, model_size: int, device: str):
        ...

    def get_nodes(self) -> list[_NodeSnapshot]:
        ...

    def apply_crop_filter(self, mask: lf.Tensor) -> None:
        ...

class _ModelSnapshot:

    def __init__(self, model, metric_ids: Iterable[str]):
        ...

    def get_opacity(self) -> lf.Tensor | None:
        ...

    def get_means(self) -> lf.Tensor | None:
        ...

    def get_scaling(self) -> lf.Tensor | None:
        ...

    def has_deleted_mask(self) -> bool:
        ...

@panel_class('histogram')
class HistogramPanel(Panel):

    def __init__(self):
        ...

    def capture_chrome(self):
        ...

    def apply_chrome(self, payload):
        ...

    def _finish_histogram_init(self):
        ...

    @classmethod
    def poll(cls, context):
        ...

    def _reset_default(self, prop):
        ...

    def _apply_reset(self, prop, value):
        ...

    def on_bind_model(self, ctx):
        ...

    def on_mount(self, doc):
        ...

    def on_update(self, doc):
        ...

    def on_scene_changed(self, doc):
        ...

    def on_unmount(self, doc):
        ...

    def _subscribe_reactive_state(self):
        ...

    def _unsubscribe_reactive_state(self):
        ...

    def _request_reactive_update(self):
        ...

    def _set_metric_id(self, value):
        ...

    def _set_compare_metric_id(self, value):
        ...

    def _set_log_scale_enabled(self, value):
        ...

    def _resolve_active_bounds(self, auto_min: float, auto_max: float) -> tuple[float, float]:
        ...

    def _has_custom_range(self) -> bool:
        ...

    @staticmethod
    def _snap_bounds_to_data(finite_values: lf.Tensor, range_min: float, range_max: float, data_bounds: tuple[float, float] | None=None) -> tuple[float, float]:
        ...

    @staticmethod
    def _sorted_sample(sorted_values: lf.Tensor) -> tuple[int, list[float]]:
        ...

    @staticmethod
    def _sorted_search(sorted_values: lf.Tensor, sample: tuple[int, list[float]], bound: float, right: bool) -> int:
        ...

    @staticmethod
    def _snap_sorted_bounds_to_data(sorted_values: lf.Tensor | None, range_min: float, range_max: float, data_bounds: tuple[float, float] | None=None, sample: tuple[int, list[float]] | None=None) -> tuple[float, float]:
        ...

    @staticmethod
    def _compute_bin_edges(histogram_min: float, histogram_max: float, bin_count: int) -> list[float]:
        ...

    def _reset_custom_range(self):
        ...

    @staticmethod
    def _format_range_input(value: float) -> str:
        ...

    def _refresh_after_range_change(self):
        ...

    def _refresh_range_preserving_mark(self):
        ...

    def _assign_custom_range_values(self, range_min: float, range_max: float) -> bool:
        ...

    def _clear_custom_range_values(self) -> bool:
        ...

    def _assign_compare_y_custom_range_values(self, range_min: float, range_max: float) -> bool:
        ...

    def _clear_compare_y_custom_range_values(self) -> bool:
        ...

    @staticmethod
    def _value_at_fraction(fraction: float, lo: float, hi: float) -> float | None:
        ...

    @staticmethod
    def _cursor_zoom_bounds(current_min: float, current_max: float, focus: float, domain_min: float, domain_max: float, zoom_in: bool, magnitude: float=1.0) -> tuple[float, float] | None:
        ...

    @staticmethod
    def _view_covers_domain(view_min: float, view_max: float, domain_min: float, domain_max: float) -> bool:
        ...

    def _snap_histogram_zoom_bounds_to_data(self, range_min: float, range_max: float) -> tuple[float, float]:
        ...

    def _histogram_value_for_mouse_x(self, mouse_x: float) -> float | None:
        ...

    def _apply_histogram_view_range(self, range_min: float, range_max: float) -> bool:
        ...

    def _zoom_histogram_at_value(self, focus_value: float, zoom_in: bool, magnitude: float=1.0) -> bool:
        ...

    def _compare_value_for_mouse(self, mouse_x: float, mouse_y: float) -> tuple[float, float] | None:
        ...

    def _apply_compare_view_range(self, x_min: float, x_max: float, y_min: float, y_max: float) -> bool:
        ...

    def _zoom_compare_at_value(self, focus_x: float, focus_y: float, zoom_in: bool, magnitude: float=1.0) -> bool:
        ...

    def _range_inputs_ready(self):
        ...

    def _compare_y_range_inputs_ready(self):
        ...

    def _set_custom_range_min(self, value):
        ...

    def _set_custom_range_max(self, value):
        ...

    @staticmethod
    def _parse_range_input(value) -> float | None:
        ...

    @staticmethod
    def _approx_equal(a: float, b: float) -> bool:
        ...

    def _commit_custom_range(self):
        ...

    def _refresh_range_input_strings(self):
        ...

    def _on_range_input_change(self, event):
        ...

    def _on_range_input_blur(self, _event):
        ...

    def _on_reset_range(self, _handle, _event, _args):
        ...

    def _resolve_compare_y_bounds(self, auto_min: float, auto_max: float) -> tuple[float, float]:
        ...

    def _has_compare_y_custom_range(self) -> bool:
        ...

    def _has_any_custom_range(self) -> bool:
        ...

    def _reset_compare_y_custom_range(self):
        ...

    def _set_compare_y_range_min(self, value):
        ...

    def _set_compare_y_range_max(self, value):
        ...

    def _commit_compare_y_range(self):
        ...

    def _refresh_compare_y_input_strings(self):
        ...

    def _on_compare_y_range_input_change(self, event):
        ...

    def _on_compare_y_range_input_blur(self, _event):
        ...

    def _on_reset_compare_range(self, _handle, _event, _args):
        ...

    def _get_bin_scrub_value(self, prop):
        ...

    def _set_bin_scrub_value(self, prop, value):
        ...

    def _set_histogram_bin_count(self, value):
        ...

    def _set_compare_x_bin_count(self, value):
        ...

    def _set_compare_y_bin_count(self, value):
        ...

    def _rebuild_metric_options(self):
        ...

    def _rebuild_compare_metric_options(self):
        ...

    def _sync_metric_select_widths(self) -> bool:
        ...

    def _refresh(self, view_only: bool=False):
        ...

    def _histogram_cache_key(self, scene_generation: int, node_selection: tuple[int, ...]) -> tuple:
        ...

    def _set_computing(self):
        ...

    def _cancel_histogram_compute(self):
        ...

    def _queue_histogram_compute(self, scene, model, cache_key, scope_ids, *, view_only=False):
        ...

    def _on_histogram_future_done(self, token: int, cache_key: tuple, future: Future):
        ...

    def _schedule_histogram_result(self, token: int, cache_key: tuple, result: dict[str, object]):
        ...

    @staticmethod
    def _compute_histogram_result(scene, model, metric_id: str, bin_count: int, compare_metric_id: str, compare_x_bin_count: int, compare_y_bin_count: int, custom_range: tuple[float | None, float | None], compare_y_range: tuple[float | None, float | None], scope_ids, cancel_event: threading.Event | None=None) -> dict[str, object]:
        ...

    @staticmethod
    def _histogram_compute_cancelled(cancel_event: threading.Event | None) -> bool:
        ...

    def _build_series_result(self, values, finite_mask, metric_id, bin_count, custom_range, cancel_event=None):
        ...

    def _build_compare_result(self, x_values, y_values, finite_mask, x_metric_id, y_metric_id, x_bin_count, y_bin_count, custom_range, y_custom_range, cancel_event=None):
        ...

    def _apply_histogram_result(self, result):
        ...

    def _apply_compare_result(self, compare):
        ...

    def _apply_empty_histogram_result(self, result):
        ...

    def _rebind_view_from_cache(self):
        ...

    def _set_empty(self, title: str, message: str):
        ...

    def _rebuild_histogram_from_cache(self, reset_footer: bool=False):
        ...

    def _rebuild_compare_from_cache(self):
        ...

    def _static_bin_records(self, counts: list[int], edges: list[float]) -> list[dict[str, object]]:
        ...

    def _build_bin_records(self, counts: list[int], edges: list[float]) -> Iterable[dict[str, object]]:
        ...

    def _update_bin_records(self):
        ...

    def _extract_metric_values(self, scene, model, metric_id: str | None=None, cancel_event: threading.Event | None=None) -> lf.Tensor | None:
        ...

    def _extract_world_space_means(self, scene, model, cancel_event: threading.Event | None=None) -> lf.Tensor:
        ...

    def _world_space_means(self, scene, means: lf.Tensor, cancel_event: threading.Event | None=None) -> lf.Tensor | None:
        ...

    def _distance_from_positions(self, scene, positions: lf.Tensor) -> lf.Tensor:
        ...

    def _distance_from_world_origin(self, positions: lf.Tensor) -> lf.Tensor:
        ...

    def _visible_splat_nodes(self, scene) -> list:
        ...

    def _resolve_scene_center(self, scene, means: lf.Tensor, finite_rows: lf.Tensor) -> lf.Tensor:
        ...

    @staticmethod
    def _float_tensor(tensor) -> lf.Tensor:
        ...

    @staticmethod
    def _device_string(tensor: lf.Tensor) -> str:
        ...

    @staticmethod
    def _to_device(tensor: lf.Tensor, device: str) -> lf.Tensor:
        ...

    @staticmethod
    def _any_true(mask: lf.Tensor) -> bool:
        ...

    @staticmethod
    def _contiguous_span(indices: list[int]) -> tuple[int, int] | None:
        ...

    @staticmethod
    def _nan_tensor(size: int, device: str) -> lf.Tensor:
        ...

    @staticmethod
    def _event_modifier_mask(event) -> int:
        ...

    @staticmethod
    def _event_parameter_truthy(event, name: str) -> bool:
        ...

    @classmethod
    def _event_has_modifier(cls, event, *bool_names: str, mask: int=0) -> bool:
        ...

    @classmethod
    def _is_rml_event(cls, event) -> bool:
        ...

    @classmethod
    def _event_primary_shortcut_pressed(cls, event) -> bool:
        ...

    @staticmethod
    def _keymap_modifier_value(name: str, fallback: int) -> int:
        ...

    @classmethod
    def _event_keymap_modifier_mask(cls, event) -> int:
        ...

    @staticmethod
    def _event_wheel_delta(event) -> float:
        ...

    @classmethod
    def _event_matches_histogram_zoom_binding(cls, event) -> bool:
        ...

    def _normalize_selection_mask(self, mask: lf.Tensor | None, reference: lf.Tensor | None) -> lf.Tensor | None:
        ...

    def _zero_mask_like(self, reference: lf.Tensor) -> lf.Tensor:
        ...

    def _extract_visible_mask(self, model, values: lf.Tensor) -> lf.Tensor | None:
        ...

    @staticmethod
    def _scene_node_selection_signature() -> tuple[int, ...]:
        ...

    @staticmethod
    def _selection_scope_node_ids() -> set[int] | None:
        ...

    def _selection_scope_mask(self, scene, reference: lf.Tensor, scope_ids=None, cancel_event: threading.Event | None=None) -> lf.Tensor | None:
        ...

    @staticmethod
    def _effective_rank_from_scaling(scaling: lf.Tensor) -> lf.Tensor:
        ...

    def _histogram_bounds(self, values: lf.Tensor, metric_id: str | None=None, data_bounds: tuple[float, float] | None=None) -> tuple[float, float]:
        ...

    @staticmethod
    def _resolve_and_snap_bounds(values: lf.Tensor, auto_min: float, auto_max: float, custom_range: tuple[float | None, float | None], data_bounds: tuple[float, float] | None=None) -> tuple[float, float]:
        ...

    def _build_histogram(self, bin_indices: lf.Tensor, value_count: int, histogram_min: float, histogram_max: float, bin_count: int=DEFAULT_HISTOGRAM_BIN_COUNT) -> tuple[list[int], list[float]]:
        ...

    @staticmethod
    def _bin_indices_for_values(values: lf.Tensor, histogram_min: float, histogram_max: float, bin_count: int=DEFAULT_HISTOGRAM_BIN_COUNT, valid_mask: lf.Tensor | None=None) -> lf.Tensor:
        ...

    def _build_selection_bin_indices(self, values: lf.Tensor, finite_mask: lf.Tensor, histogram_min: float, histogram_max: float, bin_count: int=DEFAULT_HISTOGRAM_BIN_COUNT) -> lf.Tensor:
        ...

    @staticmethod
    def _bin_counts(bin_indices: lf.Tensor, bin_count: int) -> list[int]:
        ...

    @staticmethod
    def _cell_indices(x_bins: lf.Tensor, y_bins: lf.Tensor, x_bin_count: int) -> lf.Tensor:
        ...

    @staticmethod
    def _prefix_counts(counts: list[int]) -> list[int]:
        ...

    def _reset_marks_after_external_selection(self):
        ...

    def _scene_selection_matches_panel(self, scene_mask: lf.Tensor, source: str) -> bool:
        ...

    def _selection_mode_state(self, source: str) -> tuple[lf.Tensor | None, lf.Tensor | None]:
        ...

    def _current_selection_mask_for_source(self, source: str) -> lf.Tensor | None:
        ...

    @classmethod
    def _selection_mode_from_event(cls, event) -> str:
        ...

    def _compose_selection_mask(self, drag_mask: lf.Tensor | None, source: str) -> lf.Tensor | None:
        ...

    def _selected_histogram_bins_from_mask(self, mask: lf.Tensor | None) -> set[int]:
        ...

    def _selected_compare_cells_from_mask(self, mask: lf.Tensor | None) -> set[tuple[int, int]]:
        ...

    def _refresh_compare(self, scene, model, primary_values: lf.Tensor, visible_mask: lf.Tensor | None):
        ...

    def _rebind_compare_from_cache(self, x_bounds=None, y_bounds=None):
        ...

    def _build_compare_heatmap(self, x_bin_indices: lf.Tensor, y_bin_indices: lf.Tensor, value_count: int, x_min: float, x_max: float, y_min: float, y_max: float, x_bin_count: int, y_bin_count: int) -> tuple[list[int], list[float], list[float]]:
        ...

    def _set_compare_empty(self, title: str, message: str, clear_scene: bool):
        ...

    def _hide_compare(self, clear_scene: bool):
        ...

    def _clear_compare_cache(self):
        ...

    def _static_compare_bin_records(self) -> list[dict[str, object]]:
        ...

    def _build_compare_bin_records(self) -> Iterable[dict[str, object]]:
        ...

    def _update_compare_bin_records(self):
        ...

    def _compare_count_for_cells(self, cells: set[tuple[int, int]] | None) -> int | None:
        ...

    def _selected_compare_cells_hint(self, x_lo: int, x_hi: int, y_lo: int, y_hi: int) -> set[tuple[int, int]] | None:
        ...

    def _capture_histogram_mark_value_bounds(self) -> tuple[float, float] | None:
        ...

    def _restore_histogram_mark_from_value_bounds(self, range_min: float, range_max: float):
        ...

    def _capture_compare_mark_value_bounds(self) -> tuple[float, float, float, float] | None:
        ...

    def _restore_compare_mark_from_value_bounds(self, x_min: float, x_max: float, y_min: float, y_max: float):
        ...

    def _selection_mask_for_histogram_bin_bounds(self, lo: int, hi: int) -> lf.Tensor | None:
        ...

    def _histogram_count_for_bins(self, bins: set[int] | None) -> int | None:
        ...

    def _selected_histogram_bins_hint(self, lo: int, hi: int) -> set[int] | None:
        ...

    def _commit_scene_selection_preview(self):
        ...

    def _cancel_scene_selection_preview(self):
        ...

    def _apply_scene_selection_mask(self, mask: lf.Tensor | None, preview: bool=False):
        ...

    def _clear_histogram_overlay(self):
        ...

    def _clear_compare_overlay(self):
        ...

    def _commit_histogram_mask_selection(self, mask: lf.Tensor | None, apply_scene: bool, preview_scene: bool=False, force_full_domain: bool=False, overlay_bounds: tuple[int, int] | None=None, explicit_value_bounds: tuple[float, float] | None=None, count_hint: int | None=None, selected_bins_hint: set[int] | None=None):
        ...

    def _commit_compare_mask_selection(self, mask: lf.Tensor | None, apply_scene: bool, preview_scene: bool=False, force_full_domain: bool=False, overlay_bounds: tuple[int, int, int, int] | None=None, explicit_value_bounds: tuple[float, float, float, float] | None=None, count_hint: int | None=None, selected_cells_hint: set[tuple[int, int]] | None=None):
        ...

    @staticmethod
    def _percentile_from_sorted(sorted_values: lf.Tensor, percentile: float) -> float:
        ...

    def _on_chart_mousedown(self, event):
        ...

    @staticmethod
    def _wheel_zoom_magnitude(delta: float) -> float:
        ...

    def _on_chart_mousescroll(self, event):
        ...

    def _on_chart_dblclick(self, event):
        ...

    def _on_compare_chart_mousedown(self, event):
        ...

    def _on_compare_chart_mousescroll(self, event):
        ...

    def _on_compare_chart_dblclick(self, event):
        ...

    def _on_document_mousemove(self, event):
        ...

    def _on_document_mouseup(self, event):
        ...

    def _event_mouse_x(self, event) -> float:
        ...

    def _event_mouse_y(self, event) -> float:
        ...

    def _bin_index_for_mouse_x(self, mouse_x: float) -> int:
        ...

    def _marked_bounds_from_indices(self, bin_count: int | None=None) -> tuple[int | None, int | None]:
        ...

    def _marked_bounds(self, bin_count: int | None=None) -> tuple[int | None, int | None]:
        ...

    def _has_marked_range(self) -> bool:
        ...

    def _compare_marked_bounds_from_indices(self, x_bin_count: int | None=None, y_bin_count: int | None=None) -> tuple[int | None, int | None, int | None, int | None]:
        ...

    def _compare_marked_bounds(self, x_bin_count: int | None=None, y_bin_count: int | None=None) -> tuple[int | None, int | None, int | None, int | None]:
        ...

    def _has_compare_marked_range(self) -> bool:
        ...

    def _has_any_mark(self) -> bool:
        ...

    def _sync_marked_range(self, apply_scene: bool, preserve_value_bounds: bool=False, preview_scene: bool=False):
        ...

    def _histogram_bar_geometry(self, bin_count: int) -> tuple[float, float, float]:
        ...

    def _histogram_selection_geometry(self, lo: int, hi: int) -> tuple[float, float]:
        ...

    def _sync_compare_mark(self, apply_scene: bool, preserve_value_bounds: bool=False, preview_scene: bool=False):
        ...

    def _reset_mark_fields(self, clear_scene: bool):
        ...

    def _reset_mark_state(self, clear_scene: bool):
        ...

    def _clear_histogram_mark(self, clear_scene: bool):
        ...

    def _clear_compare_mark(self, clear_scene: bool):
        ...

    def _selection_mask_for_value_bounds(self, range_min: float, range_max: float) -> lf.Tensor | None:
        ...

    def _selection_mask_for_compare_value_bounds(self, x_min: float, x_max: float, y_min: float, y_max: float) -> lf.Tensor | None:
        ...

    def _selection_mask_for_compare_bin_bounds(self, x_lo: int, x_hi: int, y_lo: int, y_hi: int) -> lf.Tensor | None:
        ...

    def _compare_bin_indices_for_mouse(self, mouse_x: float, mouse_y: float) -> tuple[int, int]:
        ...

    def _clear_owned_scene_selection(self):
        ...

    @staticmethod
    def _history_generation_value() -> int:
        ...

    @staticmethod
    def _scene_data_generation_value() -> int:
        ...

    @staticmethod
    def _selection_generation_value() -> int:
        ...

    def _dock_toggle_label(self) -> str:
        ...

    def _sync_panel_space_state(self) -> bool:
        ...

    def _on_toggle_dock_mode(self, _handle, _event, _args):
        ...

    def _format_compare_bin_count_text(self) -> str:
        ...

    @staticmethod
    def _coerce_bool(value) -> bool:
        ...

    @staticmethod
    def _clamp_int(value, minimum: int, maximum: int) -> int:
        ...

    @staticmethod
    def _lower_bin_from_ratio(start_ratio: float, bin_count: int) -> int:
        ...

    @staticmethod
    def _upper_bin_from_ratio(end_ratio: float, bin_count: int) -> int:
        ...

    @classmethod
    def _lower_bin_for_value(cls, value: float, axis_min: float, axis_max: float, bin_count: int) -> int:
        ...

    @classmethod
    def _upper_bin_for_value(cls, value: float, axis_min: float, axis_max: float, bin_count: int) -> int:
        ...

    @staticmethod
    def _upper_bound_is_inclusive(upper: float, axis_max: float) -> bool:
        ...

    def _value_range_mask(self, values: lf.Tensor, lower: float, upper: float, axis_max: float) -> lf.Tensor:
        ...

    @staticmethod
    def _format_scientific(value: float, precision: int=2) -> str:
        ...

    @staticmethod
    def _format_value(value: float) -> str:
        ...

    def _format_range_text(self, range_min: float, range_max: float) -> str:
        ...
