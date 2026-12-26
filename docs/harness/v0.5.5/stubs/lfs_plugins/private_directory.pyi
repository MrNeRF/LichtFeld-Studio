from __future__ import annotations
import os
from _lfs_path_io import Path, native_path

def _windows_create(path: Path) -> None:
    ...

def mkdir_private(path, *, parents=False, exist_ok=False) -> None:
    ...
