from _lfs_path_io import native_path
import json
import itertools
import logging
import os
from _lfs_path_io import Path
import shutil
import tempfile
import time

def load_object(path: Path) -> tuple[dict, bool]:
    ...

def _backup_corrupt(path: Path, backup_root: Path, category: str) -> Path:
    ...

def write_object(path: Path, values: dict, *, damaged: bool=False, backup_root: Path | None=None, backup_category: str='corrupt-settings') -> None:
    ...
