from __future__ import annotations
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional
from .localization import safe_format

def value(obj: Any, name: str, default: Any=None) -> Any:
    ...

def inspection_cache_key(entry: Any) -> tuple[Any, ...]:
    ...

@dataclass
class InspectionCache:
    key: tuple[Any, ...]
    card: Any = ...
    details: Any = ...
    error: str = ...

class InspectionFactsPipeline:

    def __init__(self, inspect_card: Callable[[str], Any], inspect_details: Callable[[str], Any], on_result: Callable[[str, str, Any, Optional[Exception]], None], *, scheduler: Optional[Callable[[Callable[[], None]], None]]=None, max_background_details: int=1) -> None:
        ...

    @property
    def cache(self) -> dict[str, InspectionCache]:
        ...

    def cached(self, asset_id: str) -> Optional[InspectionCache]:
        ...

    def invalidate(self, asset_id: Optional[str]=None) -> None:
        ...

    def cancel(self) -> None:
        ...

    def refresh(self, entries: Iterable[Any], selected_id: str='') -> None:
        ...

    def _deliver(self, asset_id: str, kind: str, result: Any, error: Optional[Exception], cancel: Any) -> None:
        ...

    def close(self) -> None:
        ...

def _latest_checkpoint(details: Any) -> Any:
    ...

def _format_path(path: Any) -> str:
    ...

def details_rows(entry: Any, details: Any, *, format_size: Callable[[Any], str], format_time: Callable[[Any], str]) -> dict[str, Any]:
    ...

def operation_actions(entry: Any) -> list[dict[str, Any]]:
    ...

def thumbnail_source_options(entry: Any, *, dataset_available: bool=False, embedded_available: bool=False, viewport_available: bool=False) -> list[str]:
    ...

def dialog_model(kind: str, *, entry: Any=None, details: Any=None, dataset_available: bool=False, embedded_available: bool=False, viewport_available: bool=False) -> dict[str, Any]:
    ...
LICENSES = (('CC0-1.0', 'cc0'), ('CC-BY-4.0', 'by'), ('CC-BY-SA-4.0', 'by_sa'), ('CC-BY-NC-4.0', 'by_nc'), ('CC-BY-NC-SA-4.0', 'by_nc_sa'), ('CC-BY-ND-4.0', 'by_nd'), ('CC-BY-NC-ND-4.0', 'by_nc_nd'), ('LicenseRef-Proprietary', 'proprietary'), ('custom', 'custom'))

def license_name(identifier: str, tr: Callable[[str], str]) -> str:
    ...

def license_fields(license_obj: Any) -> dict[str, str]:
    ...

def license_value(fields: dict[str, Any]) -> tuple[str, str]:
    ...

def pending_removals(details: Any) -> list[dict[str, Any]]:
    ...

def commit_kind(save: Any) -> str:
    ...

def save_groups(details: Any) -> list[dict[str, Any]]:
    ...

def contents_rows(entry: Any, details: Any, plan: Any=None, *, tr: Callable[[str], str], format_size: Callable[[Any], str], format_time: Callable[[Any], str], busy: bool=False) -> list[dict[str, Any]]:
    ...
