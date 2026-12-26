from __future__ import annotations
from typing import Any
import getpass
import hashlib
import json
import logging
import os
import re
import socket
import threading
import urllib.parse
from collections.abc import Mapping
from _lfs_path_io import Path, logical_path, native_path
from typing import Optional
import lichtfeld as lf
from .portal_account import PortalHTTPError, PortalProtocolError, get_portal_account_service
from .ui.store import RuntimeState, new_bug_report_state
BUG_REPORT_PATH = '/api/v1/bugs/'
CLIENT_NAME = 'LichtFeld Studio'
LOG_MAX_BYTES = 1048576
BUG_REPORT_JSON_MAX_BYTES: Any
CATEGORY_DETAIL_MAX_LENGTH = 120
CATEGORIES = ('crash', 'training', 'ui', 'performance', 'export', 'other')
FREQUENCIES = ('always', 'sometimes', 'once')
STAGES = ('startup', 'loading', 'training', 'export', 'viewer', 'other')
_submit_thread: Optional[threading.Thread] = ...

def _property_values(config: object) -> dict[str, object]:
    ...

def _dataset_properties() -> dict[str, object]:
    ...

def _optimization_properties() -> dict[str, object]:
    ...

def _render_mode_name(value: object) -> str:
    ...

def collect_diagnostics() -> dict[str, object]:
    ...

def _replace_path(text: str, raw_path: object, replacement: str) -> str:
    ...

def redact(text: str) -> str:
    ...

def truncate_utf8_tail(text: str, max_bytes: int=LOG_MAX_BYTES) -> str:
    ...

def current_session_log() -> str:
    ...

def previous_session_log_available() -> bool:
    ...

def _read_file_tail(path: Path, max_bytes: int) -> str:
    ...

def previous_session_log() -> str:
    ...

def stage_infer() -> str:
    ...

def build_payload(form: Mapping[str, object], *, consent_to_logs: bool, current_log_text: str='', include_previous_log: bool=False, previous_log_text: Optional[str]=None) -> dict[str, object]:
    ...

def is_safe_portal_url(url: str, portal_origin: str) -> bool:
    ...

def open_portal_url(url: str) -> bool:
    ...

def _publish_state(state: Mapping[str, object]) -> dict[str, object]:
    ...

def _redacted_detail(detail: object) -> dict[str, object]:
    ...

def _json_bytes(payload: Mapping[str, object]) -> bytes:
    ...

def _fit_bug_report(payload: Mapping[str, object]) -> dict[str, object]:
    ...

def submit_report(payload: Mapping[str, object], *, service: object | None=None) -> dict[str, object]:
    ...

def submit_async(payload: Mapping[str, object]) -> bool:
    ...
