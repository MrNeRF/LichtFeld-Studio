from _lfs_path_io import TemporaryDirectory
from _lfs_path_io import native_path
import json
from _lfs_path_io import Path
import re
import stat
import uuid
from .private_directory import mkdir_private
from . import gallery_validation
from .gallery_logging import failure as log_failure

def staging_path(root, value):
    ...

def staging_files(root, value):
    ...

def read_staging(root, value):
    ...

def unpack_project(root, source, destination, *, progress=None):
    ...

def publication_view_metadata(root, value):
    ...

def publication_preview(png):
    ...

def attach_preview(path, png, *, cancel=None):
    ...
