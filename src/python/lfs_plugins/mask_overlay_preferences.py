# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Color of mask overlays in the image preview, kept apart from the theme."""

from __future__ import annotations

import os
from _lfs_path_io import Path

from .persisted_settings import load_object, write_object

# "theme" leaves the stylesheet's accent color in place. The others are
# fixed colors that stay visible whatever the theme or the image.
COLORS = (
    ("theme", ""),
    ("red", "rgba(255,40,40,0.45)"),
    ("green", "rgba(40,220,70,0.45)"),
    ("blue", "rgba(40,110,255,0.45)"),
    ("yellow", "rgba(255,220,0,0.45)"),
    ("magenta", "rgba(255,40,220,0.45)"),
    ("cyan", "rgba(0,220,255,0.45)"),
)
DEFAULT = "theme"
_KEY = "mask_overlay_color"
_cached: tuple[Path, str] | None = None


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
        _cached = (path, value if any(value == color for color, _ in COLORS) else DEFAULT)
    return _cached[1]


def set_color(color: str) -> None:
    global _cached
    if not any(color == known for known, _ in COLORS):
        raise ValueError(f"Unknown mask overlay color: {color!r}")
    path = _settings_path()
    data, damaged = load_object(path)
    data[_KEY] = color
    write_object(path, data, damaged=damaged, backup_category="image-preview")
    _cached = (path, color)


def image_color() -> str:
    """The RCSS image-color for overlays, or "" to keep the theme's color."""
    color = get_color()
    return next(value for known, value in COLORS if known == color)
