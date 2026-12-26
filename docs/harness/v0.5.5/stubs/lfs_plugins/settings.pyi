import logging
import copy
import os
import threading
from _lfs_path_io import Path
from typing import Any, Dict, Optional
from .plugin import validate_plugin_name
from .persisted_settings import load_object, write_object

class PluginSettings:

    def __init__(self, plugin_name: str, settings_dir: Path):
        ...

    def _ensure_loaded(self) -> None:
        ...

    def _save(self) -> None:
        ...

    def get(self, key: str, default: Any=None) -> Any:
        ...

    def set(self, key: str, value: Any) -> None:
        ...

    def update(self, values: Dict[str, Any]) -> None:
        ...

    def delete(self, key: str) -> bool:
        ...

    def clear(self) -> None:
        ...

    def all(self) -> Dict[str, Any]:
        ...

    def __contains__(self, key: str) -> bool:
        ...

    def __repr__(self) -> str:
        ...

class SettingsManager:
    _instance: Optional['SettingsManager'] = ...
    _lock = ...

    def __init__(self):
        ...

    @classmethod
    def instance(cls) -> 'SettingsManager':
        ...

    def get(self, plugin_name: str) -> PluginSettings:
        ...
