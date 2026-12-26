from _lfs_path_io import native_path, open
import importlib.machinery
import importlib.util
import logging
import os
import shutil
import sys
import threading
import time
import traceback
import types
import uuid
from _lfs_path_io import Path
from typing import Callable, Dict, List, Optional
from .capabilities import CapabilityRegistry
from .compat import LICHTFELD_VERSION, PLUGIN_API_VERSION, SUPPORTED_PLUGIN_FEATURES, compatibility_errors, validate_manifest_compatibility_fields
from .errors import PluginError, PluginLoadCancelled, PluginVersionError
from .installer import PluginInstaller, PluginSourceInfo, _install_digest, _localized_progress, clone_from_url, prepare_archive_from_download_url, prepare_github_archive, read_plugin_source_metadata, normalize_repo_name, parse_github_url, uninstall_plugin, update_plugin, verify_archive_sha256, write_plugin_source_metadata
from .plugin import PluginInfo, PluginInstance, PluginState, validate_plugin_name
from .registry import RegistryClient, RegistryPluginInfo, RegistryVersionInfo
from .watcher import PluginWatcher
import tomllib
from packaging.version import Version
import lichtfeld as _lf

class _LfLogHandler(logging.Handler):

    def emit(self, record):
        ...
MODULE_PREFIX = 'lfs_plugins'

class PluginManager:
    _instance: Optional['PluginManager'] = ...
    _lock = ...

    def __init__(self):
        ...

    @classmethod
    def instance(cls) -> 'PluginManager':
        ...

    @property
    def plugins_dir(self) -> Path:
        ...

    @property
    def registry(self) -> RegistryClient:
        ...

    @staticmethod
    def _normalize_install_transport(transport: str) -> str:
        ...

    @staticmethod
    def _safe_write_source_metadata(plugin_dir: Path, source_info: PluginSourceInfo, *, strict: bool=False) -> None:
        ...

    @staticmethod
    def _validate_plugin_name(name: str) -> str:
        ...

    def _plugin_lifecycle(self, name: str):
        ...

    def _notify_plugin_changed(self, info: PluginInfo) -> None:
        ...

    @staticmethod
    def _source_info_for_git_url(url: str, *, registry_id: str='', version: str='') -> PluginSourceInfo:
        ...

    def _finalize_new_plugin_install(self, staging_dir: Path, source_info: PluginSourceInfo, on_progress: Optional[Callable[[str], None]], auto_load: bool, should_cancel: Optional[Callable[[], bool]]=None) -> str:
        ...

    def _replace_plugin_install(self, plugin_dir: Path, staging_dir: Path, source_info: PluginSourceInfo, after_replace: Optional[Callable[[], object]]=None) -> str:
        ...

    def get_active_plugins_snapshot(self) -> List[tuple]:
        ...

    def discover(self) -> List[PluginInfo]:
        ...

    def get_discovery_errors(self) -> Dict[str, str]:
        ...

    def pre_register(self, discovered: List[PluginInfo]) -> None:
        ...

    def _parse_manifest(self, plugin_dir: Path) -> PluginInfo:
        ...

    @staticmethod
    def _raise_if_cancelled(should_cancel: Optional[Callable[[], bool]]) -> None:
        ...

    @staticmethod
    def _emit_stage(on_stage: Optional[Callable[[str, str], None]], phase: str, detail: str) -> None:
        ...

    def load(self, name: str, on_progress: Optional[Callable[[str], None]]=None, on_stage: Optional[Callable[[str, str], None]]=None, should_cancel: Optional[Callable[[], bool]]=None) -> bool:
        ...

    def _load_locked(self, name: str, on_progress: Optional[Callable[[str], None]], on_stage: Optional[Callable[[str, str], None]], should_cancel: Optional[Callable[[], bool]]) -> bool:
        ...

    def _check_version_compatibility(self, plugin: PluginInstance, name: str):
        ...
    _SLOW_TOTAL_THRESHOLD_MS = 500

    def _load_module(self, plugin: PluginInstance):
        ...

    def _exec_module_timed(self, code, module, plugin_name: str):
        ...

    def _rollback_failed_load(self, plugin: PluginInstance) -> None:
        ...

    def _get_venv_site_packages(self, plugin: PluginInstance) -> Optional[Path]:
        ...

    def unload(self, name: str) -> bool:
        ...

    def _unload_locked(self, name: str) -> bool:
        ...

    def reload(self, name: str) -> bool:
        ...

    def _reload_locked(self, name: str) -> bool:
        ...

    def load_all(self) -> Dict[str, bool]:
        ...

    def list_loaded(self) -> List[str]:
        ...

    def get_info(self, name: str) -> Optional[PluginInfo]:
        ...

    def get_state(self, name: str) -> Optional[PluginState]:
        ...

    def is_restart_required(self, name: str) -> bool:
        ...

    def get_error(self, name: str) -> Optional[str]:
        ...

    def get_traceback(self, name: str) -> Optional[str]:
        ...

    def _update_file_mtimes(self, plugin: PluginInstance):
        ...

    def start_watcher(self, poll_interval: float=1.0):
        ...

    def stop_watcher(self):
        ...

    def on_plugin_loaded(self, callback: Callable):
        ...

    def on_plugin_unloaded(self, callback: Callable):
        ...

    def on_plugin_changed(self, callback: Callable):
        ...

    def remove_plugin_loaded_callback(self, callback: Callable):
        ...

    def remove_plugin_unloaded_callback(self, callback: Callable):
        ...

    def remove_plugin_changed_callback(self, callback: Callable):
        ...

    def install(self, url: str, on_progress: Optional[Callable[[str], None]]=None, auto_load: bool=True, transport: str='archive', source_info: Optional[PluginSourceInfo]=None, should_cancel: Optional[Callable[[], bool]]=None, sha256: Optional[str]=None) -> str:
        ...

    def update(self, name: str, on_progress: Optional[Callable[[str], None]]=None) -> bool:
        ...

    def _update_locked(self, name: str, on_progress: Optional[Callable[[str], None]]) -> bool:
        ...

    def uninstall(self, name: str) -> bool:
        ...

    def _uninstall_locked(self, name: str) -> bool:
        ...

    def _find_plugin_dir(self, name: str) -> Path:
        ...

    def search(self, query: str, compatible_only: bool=True) -> List[RegistryPluginInfo]:
        ...

    def install_from_registry(self, plugin_id: str, version: Optional[str]=None, on_progress: Optional[Callable[[str], None]]=None, auto_load: bool=True, transport: str='archive', should_cancel: Optional[Callable[[], bool]]=None) -> str:
        ...

    def _verify_registry_archive_checksum(self, archive: bytes, version_info: RegistryVersionInfo, plugin_id: str) -> None:
        ...

    def _update_archive_plugin_from_registry(self, plugin_dir: Path, source_info: PluginSourceInfo, on_progress: Optional[Callable[[str], None]]=None, after_replace: Optional[Callable[[], object]]=None) -> None:
        ...

    def _update_archive_plugin_from_github(self, plugin_dir: Path, source_info: PluginSourceInfo, on_progress: Optional[Callable[[str], None]]=None, after_replace: Optional[Callable[[], object]]=None) -> None:
        ...

    def check_updates(self) -> Dict[str, tuple]:
        ...

    def _resolve_registry_plugin_id(self, plugin_name: str) -> Optional[str]:
        ...
