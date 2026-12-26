from typing import Any
import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from dataclasses import dataclass
from http.client import HTTPException
from threading import Lock, Thread
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request
from _lfs_path_io import Path, native_path
from .http import urlopen
from .persisted_settings import load_object, write_object
PROJECT = 'MrNeRF/lichtfeld-blender-plugin'
RELEASES: Any
EXTENSION = 'lichtfeld_training'
MAX_DOWNLOAD: Any
MIN_BLENDER = (5, 3, 0)

@dataclass(frozen=True)
class Release:
    version: str
    url: str
    digest: str
    size: int

class IntegrationError(ValueError):

    def __init__(self, status, message):
        ...

def version_key(value):
    ...

def _settings_path():
    ...

def preferences():
    ...

def save_preferences(path, channel):
    ...

def _read_release_url(url, limit, timeout):
    ...

def releases():
    ...

def _select_releases(entries):
    ...

def _entered_path(value):
    ...

def _executable_path(executable):
    ...

def _blender_environment():
    ...

def _run(executable, args, *, timeout=60):
    ...

def probe(executable):
    ...

def install(executable, release, expected, *, replace_existing=False):
    ...

class PanelSection:

    def __init__(self):
        ...

    def bind(self, model):
        ...

    @staticmethod
    def _tr(key):
        ...

    def _installed(self):
        ...

    def _release(self):
        ...

    def _can_replace(self):
        ...

    def _replace_action(self):
        ...

    def _installable(self):
        ...

    def _is_new_install(self):
        ...

    def _status_label(self):
        ...

    def set_handle(self, handle):
        ...

    def _toggle_version_picker(self):
        ...

    def _set_version_query(self, value):
        ...

    def _version_matches(self):
        ...

    def _dirty(self):
        ...

    def _browse(self):
        ...

    def _open_blender(self):
        ...

    def _set_path(self, value):
        ...

    def _set_channel(self, value):
        ...

    def _set_version(self, value):
        ...

    def _start(self, status, action, complete):
        ...

    def _check(self):
        ...

    def _confirm(self, *, replace_existing=False):
        ...
