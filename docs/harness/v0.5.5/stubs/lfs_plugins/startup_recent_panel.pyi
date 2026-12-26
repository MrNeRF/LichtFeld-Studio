from __future__ import annotations
from _lfs_path_io import native_path
import os
import threading
import time
from _lfs_path_io import Path
import lichtfeld as lf
from .rml_keys import KI_ESCAPE
from .asset_index import display_name
from .training_confirm import _project_has_path
from .types import Panel

def elide_middle(path: str, max_len: int=_PATH_DISPLAY_MAX) -> str:
    ...

def display_name_for_path(path: str) -> str:
    ...

def format_mtime(path: str) -> str:
    ...

def recovery_disposition(path: str) -> str:
    ...

def should_show_startup_recent() -> bool:
    ...

def try_show_startup_recent() -> bool:
    ...

def build_project_rows(paths, *, max_rows: int=_MAX_ROWS, checks=None) -> list[dict]:
    ...

class StartupRecentPanel(Panel):
    id = 'lfs.startup_recent'
    label = 'Recent Projects'
    space = ...
    order = 5
    options = ...
    template = 'rmlui/startup_recent_panel.rml'
    height_mode = ...
    size = ...
    update_policy = 'dirty'

    def __init__(self):
        ...

    def on_bind_model(self, ctx):
        ...

    def on_mount(self, doc):
        ...

    def on_unmount(self, doc):
        ...

    def on_update(self, doc):
        ...

    def _refresh_rows(self, force: bool=False) -> bool:
        ...

    def _start_checks(self, paths) -> None:
        ...

    def _find_with_attr(self, element, attr, stop=None):
        ...

    def _on_projects_click(self, event):
        ...

    def _open_path(self, path: str) -> None:
        ...

    def _report_open_error(self, message: str) -> None:
        ...

    def _on_open_other(self, _handle, _event, _args):
        ...

    def _on_start_blank(self, _handle, _event, _args):
        ...

    def _on_keydown(self, event):
        ...

    def _dismiss(self):
        ...
