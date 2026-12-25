# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Color of mask overlays in the image preview, kept apart from the theme."""

from __future__ import annotations

import os
from typing import Callable

from _lfs_path_io import Path

from .persisted_settings import load_object, write_object

# "theme" keeps the theme's accent color. Each other color has a
# `mask-color-<name>` rule in image_preview.theme.rcss.
COLORS = ("theme", "red", "green", "blue", "yellow", "magenta", "cyan")
DEFAULT = "theme"
_KEY = "mask_overlay_color"
_cached: tuple[Path, str] | None = None
_listeners: list[Callable[[], None]] = []


def _settings_path() -> Path:
    root = os.environ.get("LFS_RESOLVED_DATA_DIR") or os.environ.get("LFS_HOME")
    if root:
        return Path(root) / "image_preview.json"
    return Path.home() / ".lichtfeld" / "image_preview.json"


def get_color() -> str:
    """The selected color id. The file is read once; later calls are cheap."""
    global _cached
    path = _settings_path()
    if _cached is None or _cached[0] != path:
        data, _ = load_object(path)
        value = data.get(_KEY)
        _cached = (path, value if value in COLORS else DEFAULT)
    return _cached[1]


def set_color(color: str) -> None:
    global _cached
    if color not in COLORS:
        raise ValueError(f"Unknown mask overlay color: {color!r}")
    path = _settings_path()
    data, damaged = load_object(path)
    data[_KEY] = color
    write_object(path, data, damaged=damaged, backup_category="image-preview")
    _cached = (path, color)
    for listener in tuple(_listeners):
        listener()


def subscribe(listener: Callable[[], None]) -> Callable[[], None]:
    """Call `listener` after every set_color(); returns the unsubscribe function."""
    _listeners.append(listener)

    def unsubscribe() -> None:
        if listener in _listeners:
            _listeners.remove(listener)

    return unsubscribe


def css_class(color: str) -> str:
    """The class on #main-area that selects a color, or "" for the theme's."""
    return "" if color == DEFAULT else f"mask-color-{color}"
