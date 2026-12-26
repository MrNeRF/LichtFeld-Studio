from __future__ import annotations
from typing import Any
from typing import Iterable
import lichtfeld as lf
from . import rml_widgets
from .scrub_fields import ScrubFieldController, ScrubFieldSpec
from .default_reset import LabelDefaultReset, values_match
from .types import Panel
from .panels import panel_class
from .ui import RuntimeState, native_value as _native_store_value
SCRUB_FIELD_DEFS: Any

@panel_class('mesh2splat')
class Mesh2SplatPanel(Panel):
    _RESOLUTION_OPTIONS = ...
    _MIN_RESOLUTION = 16

    def __init__(self):
        ...

    def _reset_default(self, prop):
        ...

    def _apply_reset(self, prop, value):
        ...

    def on_bind_model(self, ctx):
        ...

    def on_mount(self, doc):
        ...

    def _subscribe_reactive_state(self):
        ...

    def _unsubscribe_reactive_state(self):
        ...

    def _request_reactive_update(self):
        ...

    def on_update(self, doc):
        ...

    def on_unmount(self, doc):
        ...

    def on_scene_changed(self, doc):
        ...

    def _dirty_model(self, *fields):
        ...

    def _scene_mesh_nodes(self):
        ...

    def _refresh_scene_state(self, force: bool) -> bool:
        ...

    def _sync_selected_mesh(self, mesh_nodes: Iterable[tuple[object, object]]):
        ...

    def _mesh_stats_text(self, mesh_info) -> str:
        ...

    def _rebuild_mesh_records(self, mesh_nodes):
        ...

    def _rebuild_resolution_records(self):
        ...

    def _compute_resolution_target(self) -> int:
        ...

    def _can_convert(self) -> bool:
        ...

    def _set_gaussian_scale(self, value):
        ...

    def _set_quality(self, value):
        ...

    def _get_scrub_value(self, prop):
        ...

    def _set_scrub_value(self, prop, value):
        ...

    def _progress_pct(self) -> str:
        ...

    def _conversion_state(self) -> dict[str, object]:
        ...

    def _conversion_active(self) -> bool:
        ...

    def _sync_conversion_state(self, force: bool) -> bool:
        ...

    def _on_mesh_click(self, event):
        ...

    def _on_resolution_click(self, event):
        ...

    def _on_parameter_commit(self, _event=None):
        ...

    def _request_reconvert_if_needed(self):
        ...

    def _start_conversion(self):
        ...

    def _on_convert(self, _handle=None, _ev=None, _args=None):
        ...
