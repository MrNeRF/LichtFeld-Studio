# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Plugin data structures."""

from dataclasses import dataclass, field
from _lfs_path_io import Path, walk
from typing import Any, Iterator, List, Optional
from enum import Enum
import re


class PluginState(Enum):
    """Plugin lifecycle states."""

    UNLOADED = "unloaded"
    INSTALLING = "installing"
    LOADING = "loading"
    ACTIVE = "active"
    ERROR = "error"
    DISABLED = "disabled"


_PLUGIN_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


def validate_plugin_name(name: str) -> str:
    """Validate a plugin name before it is used as a filesystem component."""
    if not isinstance(name, str) or not name:
        raise ValueError("Invalid plugin name: project.name must be a non-empty string")
    if name in {".", ".."} or not _PLUGIN_NAME_RE.fullmatch(name):
        raise ValueError(
            f"Invalid plugin name {name!r}: use one safe path component "
            "(ASCII letters, numbers, '.', '_' or '-') of at most 128 characters"
        )
    return name


@dataclass
class PluginInfo:
    """Plugin metadata parsed from pyproject.toml."""

    name: str
    version: str
    path: Path
    description: str = ""
    author: str = ""
    entry_point: str = "__init__"
    dependencies: List[str] = field(default_factory=list)
    auto_start: bool = False
    hot_reload: bool = True
    plugin_api: str = ""
    lichtfeld_version: str = ""
    required_features: List[str] = field(default_factory=list)
    display_name: str = ""


@dataclass
class PluginInstance:
    """Runtime state of a loaded plugin."""

    info: PluginInfo
    state: PluginState = PluginState.UNLOADED
    module: Optional[Any] = None
    error: Optional[str] = None
    error_traceback: Optional[str] = None
    venv_path: Optional[Path] = None
    file_mtimes: dict = field(default_factory=dict)
    sys_paths: List[str] = field(default_factory=list)
    localization_tokens: List[int] = field(default_factory=list)
    needs_restart: bool = False


def iter_plugin_watch_files(plugin_path: Path) -> Iterator[Path]:
    """Yield source files whose changes require a plugin reload."""
    # Prune .venv and __pycache__ instead of scanning their contents on every poll.
    for root, dirs, files in walk(plugin_path):
        dirs[:] = [name for name in dirs if name not in (".venv", "__pycache__")]
        for filename in files:
            if filename.endswith(".py"):
                yield Path(root) / filename

    locales_dir = plugin_path / "locales"
    if locales_dir.is_dir():
        yield from (
            path
            for path in locales_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".json"
        )
