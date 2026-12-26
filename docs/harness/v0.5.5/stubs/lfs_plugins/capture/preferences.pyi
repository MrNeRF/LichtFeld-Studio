from __future__ import annotations
import os
from functools import lru_cache
from _lfs_path_io import Path, logical_path
from typing import Any
from ..persisted_settings import load_object, write_object
MAX_RECENT_CAPTURES = 12

def _settings_path() -> Path:
    ...

def _legacy_settings_path() -> Path:
    ...

def read_preferences() -> dict[str, Any]:
    ...

def _save_preferences(values: dict[str, Any]) -> None:
    ...

def use_legacy_windows() -> bool:
    ...

def set_use_legacy_windows(enabled: bool) -> None:
    ...

def recent_captures() -> list[str]:
    ...

def record_recent_capture(path: str) -> None:
    ...

@lru_cache(maxsize=1)
def _load_slam_work_directory(_settings_file: Path) -> str:
    ...

def slam_work_directory() -> str:
    ...

def set_slam_work_directory(directory: str) -> None:
    ...
