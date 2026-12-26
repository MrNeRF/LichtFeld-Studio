from __future__ import annotations
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Callable, List, Optional, Set, Tuple
from .http import urlopen
GITHUB_TIMEOUT_SEC = 4
GITHUB_MAX_WORKERS = 4
CATALOG_CACHE_TTL_SEC = 300
REFRESH_RETRY_COOLDOWN_SEC = 30
REFRESH_RETRY_MAX_COOLDOWN_SEC = 300
GITHUB_API_URL = 'https://api.github.com/repos'
CURATED_PLUGIN_URLS: Tuple[str, ...] = ...

@dataclass(frozen=True)
class MarketplacePluginEntry:
    source_url: str
    github_url: str
    owner: str
    repo: str
    name: str
    description: str
    stars: Optional[int] = ...
    downloads: int = ...
    language: str = ...
    topics: Tuple[str, ...] = ...
    registry_id: str = ...
    error: str = ...
    version: str = ...
    github_enrichment_failed: bool = ...

@dataclass(frozen=True)
class _CatalogCache:
    entries: Tuple[MarketplacePluginEntry, ...]
    registry_loaded: bool
    github_enriched: bool
    stored_at: float
    next_retry_at: float = ...
    failure_count: int = ...
_catalog_cache: Optional[_CatalogCache] = ...

class PluginMarketplaceCatalog:

    def __init__(self):
        ...

    def set_on_change(self, callback: Optional[Callable[[], None]]) -> None:
        ...

    def _notify_change(self) -> None:
        ...

    def _restore_cached_catalog(self, now: float) -> None:
        ...

    @staticmethod
    def _cache_can_serve(cache: Optional[_CatalogCache], now: float, require_github_enrichment: bool) -> bool:
        ...

    def refresh_async(self, force: bool=False, require_github_enrichment: bool=False) -> None:
        ...

    def snapshot(self) -> Tuple[List[MarketplacePluginEntry], bool, bool]:
        ...

def _entry_key(owner: str, repo: str) -> str:
    ...

def _from_registry(info) -> MarketplacePluginEntry:
    ...

def _build_curated_fallback() -> List[MarketplacePluginEntry]:
    ...

def _resolve_curated_from_github() -> List[MarketplacePluginEntry]:
    ...

def _resolve_github_entries(entries: List[MarketplacePluginEntry]) -> List[MarketplacePluginEntry]:
    ...

def _fallback_github_entry(source_url: str, owner: str, repo: str) -> MarketplacePluginEntry:
    ...

def _resolve_github_entry(source_url: str, owner: str, repo: str) -> MarketplacePluginEntry:
    ...

def _fetch_repo_metadata(owner: str, repo: str) -> dict:
    ...

def _unique_key(entry: MarketplacePluginEntry) -> str:
    ...

def _merge_entries(registry: List[MarketplacePluginEntry], curated: List[MarketplacePluginEntry]) -> List[MarketplacePluginEntry]:
    ...
