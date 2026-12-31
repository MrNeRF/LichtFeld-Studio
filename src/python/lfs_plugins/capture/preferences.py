# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Persisted preferences and recent capture list for Capture."""

from __future__ import annotations

import os
from functools import lru_cache
from _lfs_path_io import Path, logical_path
from typing import Any

from ..persisted_settings import load_object, write_object

MAX_RECENT_CAPTURES = 12


def _settings_path() -> Path:
    root = os.environ.get("LFS_RESOLVED_DATA_DIR") or os.environ.get("LFS_HOME")
    if root:
        return Path(root) / "capture.json"
    return Path.home() / ".lichtfeld" / "capture.json"


def _legacy_settings_path() -> Path:
    root = os.environ.get("LFS_RESOLVED_DATA_DIR") or os.environ.get("LFS_HOME")
    if root:
        return Path(root) / "capture_studio.json"
    return Path.home() / ".lichtfeld" / "capture_studio.json"


def read_preferences() -> dict[str, Any]:
    return _read_preferences(for_update=False)


def _read_preferences(*, for_update: bool) -> dict[str, Any]:
    path = _settings_path()
    migrated = False
    if not path.exists():
        legacy = _legacy_settings_path()
        if legacy.exists():
            data, damaged = load_object(legacy)
            # Publishing defaults would permanently shadow the user's old file.
            if damaged is not False and for_update:
                raise OSError(f"Cannot migrate capture settings from {legacy}")
            migrated = damaged is False
        else:
            data = {}
    else:
        data, _ = load_object(path)
    recent = [
        str(p) for p in data.get("recent_captures", [])
        if isinstance(p, str) and p.strip()
    ]
    directory = data.get("slam_work_directory")
    result = {
        "slam_work_directory": directory if isinstance(directory, str) else "",
        "use_legacy_windows": bool(data.get("use_legacy_windows", False)),
        "recent_captures": recent[:MAX_RECENT_CAPTURES],
    }
    if migrated:
        _load_slam_work_directory.cache_clear()
    if migrated and not for_update:
        try:
            write_object(path, result, damaged=False, backup_category="capture")
        except Exception:
            pass
    return result


def _save_preferences(values: dict[str, Any]) -> None:
    path = _settings_path()
    _, damaged = load_object(path)
    write_object(path, values, damaged=damaged, backup_category="capture")


def use_legacy_windows() -> bool:
    return bool(read_preferences().get("use_legacy_windows", False))


def set_use_legacy_windows(enabled: bool) -> None:
    prefs = _read_preferences(for_update=True)
    prefs["use_legacy_windows"] = bool(enabled)
    _save_preferences(prefs)


def recent_captures() -> list[str]:
    return [p for p in read_preferences().get("recent_captures", []) if Path(p).exists()]


def record_recent_capture(path: str) -> None:
    norm = os.path.abspath(logical_path(str(path).strip()))
    if not norm:
        return
    prefs = _read_preferences(for_update=True)
    items = [p for p in prefs.get("recent_captures", []) if os.path.abspath(logical_path(p)) != norm]
    items.insert(0, norm)
    prefs["recent_captures"] = items[:MAX_RECENT_CAPTURES]
    _save_preferences(prefs)


@lru_cache(maxsize=1)
def _load_slam_work_directory(_settings_file: Path) -> str:
    return read_preferences()["slam_work_directory"]


def slam_work_directory() -> str:
    return _load_slam_work_directory(_settings_path())


def set_slam_work_directory(directory: str) -> None:
    prefs = _read_preferences(for_update=True)
    prefs["slam_work_directory"] = directory
    _save_preferences(prefs)
    _load_slam_work_directory.cache_clear()
