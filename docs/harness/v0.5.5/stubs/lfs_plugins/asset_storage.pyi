from typing import Any
from _lfs_path_io import native_path
import hashlib
import logging
import os
import tempfile
import threading
from contextlib import contextmanager
from _lfs_path_io import Path
from .environment import value as environment_value
PREVIEW_CACHE_BYTES: Any

def lichtfeld_home():
    ...

def _preview_prefix(project_id):
    ...

def prune_previews(project_ids=()):
    ...

@contextmanager
def preview_capture(project_id):
    ...
