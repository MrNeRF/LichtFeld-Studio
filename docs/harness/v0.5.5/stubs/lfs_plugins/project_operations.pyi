from __future__ import annotations
import json
import logging
import threading
from _lfs_path_io import Path
from .asset_index import resolve_asset_manager_storage_path
from .asset_storage import lichtfeld_home
from .credential_storage import FileBackend
from .portal_account import _locked_sidecar

class ProjectOperationFailure(RuntimeError):

    def __init__(self, reason, record):
        ...

class ProjectOperations:

    def __init__(self, io, root=None):
        ...

    def _read(self):
        ...

    def _put(self, row):
        ...

    def run(self, identifier, asset, title, operation, *, backup=True, metadata=None):
        ...

    def _recover(self, row):
        ...

    def recover(self):
        ...
