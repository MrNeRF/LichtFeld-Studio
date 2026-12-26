from typing import Any
import math
import lichtfeld as lf
from . import rml_widgets as w
from .panels import panel_class
from .scrub_fields import ScrubFieldController, ScrubFieldSpec
from .default_reset import LabelDefaultReset, values_match
from .types import Panel
from .selected_splat import active_splat_node
from .ui import RuntimeState, PanelStateBinding, native_value as _native_store_value
DEFAULT_SIMPLIFY_TARGET_RATIO = 0.5
DEFAULT_SIMPLIFY_LOD_BASE = 2.0
DEFAULT_SIMPLIFY_OPACITY_PRUNE_THRESHOLD = 0.1
SCRUB_FIELD_DEFS: Any

def _tr_fallback(key, fallback):
    ...

def _entry_label(text):
    ...

@panel_class('splat_simplify')
class SplatSimplifyPanel(Panel):

    def __init__(self):
        ...

    def _dirty_model(self, *fields):
        ...

    def _get_scrub_value(self, prop):
        ...

    def _set_scrub_value(self, prop, value):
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

    def on_unmount(self, doc):
        ...

    def _active_splat_node(self):
        ...

    def _refresh_simplify_source(self, force: bool) -> bool:
        ...

    def _sync_simplify_scrub_spec(self):
        ...

    def _default_simplify_target_count(self, original_count=None) -> int:
        ...

    def _clamp_simplify_target_count(self, value, original_count=None):
        ...

    def _compute_simplify_target_count(self) -> int:
        ...

    def _compute_simplify_ratio(self) -> float:
        ...

    def _clamp_simplify_lod_base(self, value):
        ...

    def _compute_simplify_lod_base(self) -> float:
        ...

    def _set_simplify_lod_base(self, value):
        ...

    def _clamp_simplify_opacity_prune_threshold(self, value):
        ...

    def _compute_simplify_opacity_prune_threshold(self) -> float:
        ...

    def _set_simplify_opacity_prune_threshold(self, value):
        ...

    def _simplify_output_name(self) -> str:
        ...

    def _temporal_source_selected(self):
        ...

    def _can_run_simplify(self) -> bool:
        ...

    def _set_simplify_target_count(self, value):
        ...

    def _simplify_progress_pct(self) -> str:
        ...

    def _simplify_task_state(self) -> dict[str, object]:
        ...

    def _sync_simplify_task_state(self, force: bool) -> bool:
        ...

    def _start_simplify(self):
        ...

    def _on_simplify_apply(self, _handle=None, _ev=None, _args=None):
        ...

    def _on_simplify_cancel(self, _handle=None, _ev=None, _args=None):
        ...

    def _toggle_advanced(self, *_):
        ...

    def _sync_label(self):
        ...
