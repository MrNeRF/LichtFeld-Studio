from __future__ import annotations
from _lfs_path_io import native_path
import base64
import hashlib
import os
from _lfs_path_io import Path
import platform
import shutil
import subprocess
import tempfile
from typing import Protocol
from .private_directory import mkdir_private

class CredentialBackend(Protocol):

    def read(self) -> bytes | None:
        ...

    def write(self, value: bytes) -> None:
        ...

    def delete(self) -> None:
        ...

class FileBackend:

    def __init__(self, path):
        ...

    def read(self):
        ...

    def write(self, value):
        ...

    def delete(self):
        ...

def _dpapi(value, *, protect):
    ...

class DPAPIBackend(FileBackend):

    def read(self):
        ...

    def write(self, value):
        ...

class KeychainBackend:

    def __init__(self, path, executable):
        ...

    def _run(self, *args, input=None):
        ...

    def read(self):
        ...

    def write(self, value):
        ...

    def delete(self):
        ...

def default_backend(path):
    ...

class CredentialStorage:

    def __init__(self, path, backend=None):
        ...

    def read(self):
        ...

    def write(self, value):
        ...

    def delete(self):
        ...
