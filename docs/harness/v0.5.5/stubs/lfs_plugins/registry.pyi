from _lfs_path_io import native_path, open
import hashlib
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from _lfs_path_io import Path
from typing import Dict, List, Optional, Tuple
from .environment import value as environment_value
from .compat import LICHTFELD_VERSION, PLUGIN_API_VERSION, SUPPORTED_PLUGIN_FEATURES, compatibility_errors, validate_manifest_compatibility_fields
from .errors import PluginNotFoundError, RegistryOfflineError, VersionNotFoundError
from .http import urlopen
from packaging.version import Version
DEFAULT_REGISTRY_URLS = ('https://lichtfeld.io/plugin-registry', 'https://lichtfeld.github.io/plugin-registry')
CACHE_TTL_HOURS = 1
HTTP_TIMEOUT_SEC = 10

@dataclass(frozen=True)
class RegistryPluginInfo:
    name: str
    namespace: str
    display_name: str
    description: str
    author: str
    latest_version: str
    keywords: Tuple[str, ...] = ...
    downloads: int = ...
    repository: Optional[str] = ...

    @property
    def full_id(self) -> str:
        ...

@dataclass(frozen=True)
class RegistryVersionInfo:
    version: str
    plugin_api: str
    lichtfeld_version: str
    required_features: Tuple[str, ...] = ...
    dependencies: Tuple[str, ...] = ...
    checksum: str = ...
    download_url: str = ...
    git_ref: Optional[str] = ...

class RegistryClient:

    def __init__(self, cache_dir: Optional[Path]=None):
        ...

    def search(self, query: str, compatible_only: bool=True, lichtfeld_version: str=LICHTFELD_VERSION, plugin_api: str=PLUGIN_API_VERSION, supported_features: Tuple[str, ...]=SUPPORTED_PLUGIN_FEATURES) -> List[RegistryPluginInfo]:
        ...

    def get_plugin(self, plugin_id: str) -> Dict:
        ...

    def resolve_version(self, plugin_id: str, requested_version: Optional[str], lichtfeld_version: str, *, plugin_api: str=PLUGIN_API_VERSION, supported_features: Tuple[str, ...]=SUPPORTED_PLUGIN_FEATURES) -> RegistryVersionInfo:
        ...

    def _get_compatibility_issues(self, version_info: Dict, *, plugin_api: str, lichtfeld_version: str, supported_features: Tuple[str, ...]) -> List[str]:
        ...

    def verify_checksum(self, archive: Path | bytes, expected: str) -> bool:
        ...

    def _get_index(self) -> Dict:
        ...

    def _fetch_json(self, url: str) -> Dict:
        ...

    def _fetch_json_with_fallback(self, urls: List[str]) -> Dict:
        ...

    @staticmethod
    def _cache_is_fresh(path: Path) -> bool:
        ...

    @staticmethod
    def _atomic_write_json(path: Path, data: Dict) -> None:
        ...

    def _plugin_cache_path(self, namespace: str, name: str) -> Path:
        ...

    def _plugin_detail_urls(self, namespace: str, name: str) -> Tuple[str, ...]:
        ...

    def _safe_cache_component(self, value: str) -> str:
        ...

    def _parse_id(self, plugin_id: str) -> Tuple[str, str]:
        ...
