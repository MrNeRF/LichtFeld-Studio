from __future__ import annotations
import os
from typing import Callable
from _lfs_path_io import Path
from .persisted_settings import load_object, write_object
COLORS = ('theme', 'red', 'green', 'blue', 'yellow', 'magenta', 'cyan')
DEFAULT = 'theme'
_cached: tuple[Path, str] | None = ...
_listeners: list[Callable[[], None]] = ...

def _settings_path() -> Path:
    ...

def get_color() -> str:
    ...

def set_color(color: str) -> None:
    ...

def subscribe(listener: Callable[[], None]) -> Callable[[], None]:
    ...

def css_class(color: str) -> str:
    ...
