from typing import Any
import logging
import threading
from _lfs_path_io import Path
from .persisted_settings import load_object, write_object
UPLOAD_FORMATS = ('auto', 'studio', 'sog', 'ssog', 'spz')
DEFAULTS: Any
VERSION = 3
AUTO_SSOG_ABOVE = 2000000

def _root(root):
    ...

def read_preferences(root=None):
    ...

def _validate(key, value):
    ...

def resolve_upload_format(upload_format, splat_count):
    ...

def set_preference(key, value, root=None):
    ...
