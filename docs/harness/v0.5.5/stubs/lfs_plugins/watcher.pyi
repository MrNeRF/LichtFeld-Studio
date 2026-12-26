import hashlib
import importlib
import logging
import os
import sys
import threading
import time
from _lfs_path_io import Path
from typing import Callable, Dict, Set, TYPE_CHECKING
from .plugin import PluginState
from .manager import PluginManager

class PluginWatcher:

    def __init__(self, manager: 'PluginManager', poll_interval: float=1.0, watch_builtins: bool=True):
        ...

    def start(self):
        ...

    def stop(self):
        ...

    def _watch_loop(self):
        ...

    def _check_for_changes(self):
        ...

    def _notify_restart_required(self, plugin_name: str):
        ...

    def _has_changes(self, plugin) -> bool:
        ...

    def _content_changed(self, plugin_name: str, py_file: Path) -> bool:
        ...

    def _check_builtin_changes(self):
        ...

    def _queue_builtin_reload(self, path: Path):
        ...

    def _process_pending_builtin_reloads_on_ui(self):
        ...

    def _reload_builtin(self, path: Path):
        ...

    def _builtin_panel_ids(self, module_name: str) -> list[str]:
        ...

    def _capture_panel_states(self, module_name: str, lf) -> dict[str, bool]:
        ...

    def _restore_panel_states(self, lf, states: dict[str, bool]):
        ...

    def _register_panel_classes(self, module, lf, class_names: list[str]):
        ...

    def _refresh_builtin_module(self, module_name: str, module, lf, panel_states: dict[str, bool]):
        ...

    def _unregister_menu_classes_for_module(self, module_name: str):
        ...

    def _refresh_builtin_menus(self, module, lf):
        ...

    def _save_property_group_values(self):
        ...

    def _request_redraw(self):
        ...

    def _schedule_on_ui_thread(self, callback: Callable[[], None]) -> bool:
        ...

    def _process_pending_reloads(self):
        ...

    def _process_pending_plugin_reloads_on_ui(self):
        ...

    def clear_plugin_hashes(self, plugin_name: str):
        ...
