from __future__ import annotations
from _lfs_path_io import native_path
import json
import logging
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from _lfs_path_io import Path
from typing import Any, Callable, Iterable, Iterator
from types import SimpleNamespace
from .asset_index import AssetObservation, is_supported_asset_path, resolve_asset_manager_storage_path
from .project_identity import ProjectPathIdentity
SCAN_BATCH_SIZE = 25
SCAN_BATCH_INTERVAL_S = 0.25
SCAN_CACHE_FILENAME = 'scan_cache.json'
SCAN_CACHE_MTIME_GUARD_S = 2.0

class AssetFolderScanProgress:

    def __init__(self, on_change: Callable[[], None] | None=None) -> None:
        ...

    def _notify(self) -> None:
        ...

    def add_directory(self) -> None:
        ...

    def add_project(self) -> None:
        ...

    def report(self, *, directories: int | None=None, projects: int | None=None, current_root: str | None=None) -> None:
        ...

    def snapshot(self) -> tuple[int, int, str]:
        ...

@dataclass(frozen=True)
class AssetFolderScanResult:
    discovered: int = ...
    added: int = ...
    already_cataloged: int = ...
    failed: int = ...
    unavailable: bool = ...
    cancelled: bool = ...

def _directory_is_pruned(name: str) -> bool:
    ...

def _entry_is_dir(entry: Any) -> bool:
    ...

def _directory_key(directory: str | Path) -> str:
    ...

def _directory_mtime_is_recent(mtime_ns: int) -> bool:
    ...

class _DirectoryScanCache:

    def __init__(self) -> None:
        ...

    def _load(self) -> None:
        ...

    def trusted(self, directory: str, mtime_ns: int, *, recursive: bool) -> dict[str, Any] | None:
        ...

    def drop(self, directory: str, *, recursive: bool=True) -> None:
        ...

    def replace(self, directory: str, mtime_ns: int, dirs: list[str], licht: list[str], *, recursive: bool) -> None:
        ...

    def persist(self) -> None:
        ...

def iter_licht_projects(directory: str, cancel_event: threading.Event | None=None, progress: AssetFolderScanProgress | None=None, *, scan_cache: _DirectoryScanCache | None=None, recursive: bool=True) -> Iterator[str]:
    ...

def scan_asset_folder(index: Any, folder_id: str, directory: str, cancel_event: threading.Event | None=None, progress: AssetFolderScanProgress | None=None, *, recursive: bool=True) -> AssetFolderScanResult:
    ...

def scan_all_asset_folders(index: Any, cancel_event: threading.Event | None=None, progress: AssetFolderScanProgress | None=None) -> AssetFolderScanResult:
    ...

def verify_catalog_projects(index: Any, cancel_event: threading.Event | None=None, *, visible_asset_ids: Iterable[str] | None=None, batch_size: int=SCAN_BATCH_SIZE, interval_s: float=SCAN_BATCH_INTERVAL_S) -> int:
    ...

def _should_flush_batch(batch: list[tuple[str, str]], last_flush: float) -> bool:
    ...

def _register_discovered_streaming(index: Any, discovered: Iterable[tuple[str, str]], cancel_event: threading.Event | None=None, progress: AssetFolderScanProgress | None=None) -> AssetFolderScanResult:
    ...

def _existing_skips_inspection(existing: Any) -> bool:
    ...

def _known_path_is_unchanged(index: Any, existing: Any, path: str) -> bool:
    ...

def _commit_registration_batch(index: Any, batch: list[tuple[str, str]], cancel_event: threading.Event | None, *, folder_ids: set[str] | None=None, save: bool=False) -> tuple[int, int, int, bool]:
    ...

def _commit_batch_with_snapshot(index: Any, batch: list[tuple[str, str]], cancel_event: threading.Event | None) -> tuple[int, int, int, bool]:
    ...
