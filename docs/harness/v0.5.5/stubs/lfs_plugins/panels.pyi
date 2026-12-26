from __future__ import annotations
from typing import Any
import traceback
from dataclasses import dataclass

@dataclass(frozen=True)
class _PanelSpec:
    module_name: str
    class_name: str
    id: str
    label: str
    space: str
    order: int
    template: str
    height_mode: str
    size: tuple[int, int]
    options: tuple[str, ...] = ...
    update_policy: str = ...
    update_interval_ms: int | None = ...
    style: str = ...
    has_poll: bool = ...
    has_draw: bool = ...
PANEL_SPECS: Any

def panel_metadata(name, lf):
    ...

def panel_class(name):
    ...

def capture_panel_chrome(panel):
    ...

def apply_panel_chrome(panel, payload):
    ...

def _register_lazy_panel(lf, name):
    ...

def __getattr__(name):
    ...

def _build_builtin_panel_steps(lf):
    ...

def register_builtin_panels():
    ...
