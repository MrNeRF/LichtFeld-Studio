from typing import Any
from _lfs_path_io import native_path, open, executable_kwargs
from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import hmac
import io
import json
import logging
import os
import platform
from _lfs_path_io import Path
from pathlib import PurePosixPath
import queue
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Optional, Callable, Tuple
from urllib.parse import urldefrag
import zipfile
logger: Any
from .http import urlopen
from .plugin import PluginInstance
from .errors import PluginDependencyError, PluginError, PluginLoadCancelled
import tomllib
PLUGIN_SOURCE_METADATA_NAME = '.lichtfeld-source.json'
GITHUB_API_URL = 'https://api.github.com/repos'
HTTP_USER_AGENT = 'LichtFeld-PluginInstaller/1.0'
PROCESS_POLL_SECONDS = 0.05
PROCESS_TERMINATE_GRACE_SECONDS = 0.5
PROCESS_OUTPUT_TAIL_LINES = 100

def __getattr__(name):
    ...

def _localized_progress(key: str, fallback: str, **values: object) -> str:
    ...

def _install_digest(url: str, sha256: Optional[str]) -> tuple[str, str]:
    ...

def verify_archive_sha256(archive: Path | bytes, expected: str) -> None:
    ...

def _is_windows() -> bool:
    ...

def _cancel_requested(should_cancel: Optional[Callable[[], bool]]) -> bool:
    ...

def _wait_for_process(proc: subprocess.Popen, timeout: float) -> bool:
    ...

def _terminate_process_tree(proc: subprocess.Popen) -> None:
    ...

def _process_group_popen_kwargs() -> dict:
    ...

def _run_cancellable_process(cmd: list[str], *, env: Optional[dict]=None, on_output: Optional[Callable[[str], None]]=None, should_cancel: Optional[Callable[[], bool]]=None) -> subprocess.CompletedProcess:
    ...

@dataclass(frozen=True)
class PluginSourceInfo:
    transport: str
    origin: str = ...
    github_url: str = ...
    owner: str = ...
    repo: str = ...
    requested_ref: str = ...
    resolved_ref: str = ...
    registry_id: str = ...
    version: str = ...
    archive_url: str = ...
    checksum: str = ...
    git_remote: str = ...
    git_commit: str = ...
    schema: int = ...

    def to_dict(self) -> dict:
        ...

    @classmethod
    def from_dict(cls, data: dict) -> 'PluginSourceInfo':
        ...

def plugin_source_metadata_path(plugin_dir: Path) -> Path:
    ...

def read_plugin_source_metadata(plugin_dir: Path) -> Optional[PluginSourceInfo]:
    ...

def write_plugin_source_metadata(plugin_dir: Path, info: PluginSourceInfo) -> None:
    ...

def is_git_available() -> bool:
    ...

def github_repo_url(owner: str, repo: str) -> str:
    ...

def github_archive_url(owner: str, repo: str, ref: Optional[str]=None) -> str:
    ...

def _download_url_to_temp(url: str, *, on_progress: Optional[Callable[[str], None]]=None, headers: Optional[dict]=None, should_cancel: Optional[Callable[[], bool]]=None) -> Path:
    ...

def _sanitize_archive_path(name: str) -> Optional[Path]:
    ...

def _strip_common_prefix(paths: list[Path]) -> Optional[str]:
    ...

def _extract_zip_archive(src: Path | io.BytesIO, dest: Path, should_cancel: Optional[Callable[[], bool]]=None) -> None:
    ...

def _extract_tar_archive(src: Path | io.BytesIO, dest: Path, should_cancel: Optional[Callable[[], bool]]=None) -> None:
    ...

def extract_archive(src: Path | bytes, dest: Path, should_cancel: Optional[Callable[[], bool]]=None) -> None:
    ...

def prepare_archive_from_download_url(download_url: str, staging_parent: Path, *, temp_prefix: str, on_progress: Optional[Callable[[str], None]]=None, request_headers: Optional[dict]=None, archive_validator: Optional[Callable[[bytes], None]]=None, should_cancel: Optional[Callable[[], bool]]=None) -> Path:
    ...

def prepare_github_archive(url: str, staging_parent: Path, on_progress: Optional[Callable[[str], None]]=None, should_cancel: Optional[Callable[[], bool]]=None, archive_validator: Optional[Callable[[bytes], None]]=None) -> tuple[Path, PluginSourceInfo]:
    ...

class PluginInstaller:

    def __init__(self, plugin: PluginInstance):
        ...

    def _get_embedded_python(self) -> Optional[Path]:
        ...

    def _require_bundled_python(self) -> Path:
        ...

    def _is_portable_bundle(self) -> bool:
        ...

    @staticmethod
    def _uv_env(set_pythonhome: bool=False) -> dict:
        ...

    @staticmethod
    def _normalize_path(path: Path) -> Path:
        ...

    def _bundled_uv_candidates(self, portable_bundle: bool) -> list[Path]:
        ...

    def _venv_creation_attempts(self) -> list[tuple[str, dict, str]]:
        ...

    def _venv_uses_bundled_python(self, venv_path: Path, bundled_python: Path) -> bool:
        ...

    @staticmethod
    def _current_python_version() -> tuple[int, int]:
        ...

    @staticmethod
    def _venv_python_version(venv_path: Path) -> tuple[int, int]:
        ...

    def _repair_venv_interpreter(self, venv_path: Path, bundled_python: Path) -> None:
        ...

    def ensure_venv(self, on_progress: Optional[Callable[[str], None]]=None, should_cancel: Optional[Callable[[], bool]]=None) -> bool:
        ...
    DEPS_STAMP = '.deps_installed'

    def _deps_stamp_path(self) -> Path:
        ...

    def _deps_already_installed(self) -> bool:
        ...

    def install_dependencies(self, on_progress: Optional[Callable[[str], None]]=None, should_cancel: Optional[Callable[[], bool]]=None) -> bool:
        ...

    def _find_uv(self) -> Optional[Path]:
        ...

    def _get_venv_python(self) -> Path:
        ...

def parse_github_url(url: str) -> Tuple[str, str, Optional[str]]:
    ...

def normalize_repo_name(repo: str) -> str:
    ...

def clone_from_url(url: str, plugins_dir: Path, on_progress: Optional[Callable[[str], None]]=None, should_cancel: Optional[Callable[[], bool]]=None) -> Path:
    ...

def update_plugin(plugin_dir: Path, on_progress: Optional[Callable[[str], None]]=None) -> bool:
    ...

def uninstall_plugin(plugin_dir: Path) -> bool:
    ...
