from __future__ import annotations
from _lfs_path_io import native_path
import logging
import os
from functools import lru_cache
from typing import Optional
from .portal_security import redact

def __getattr__(name):
    ...

def _load_ca_bundle_from_certifi() -> Optional[str]:
    ...

def _context_with_distrusted_cas_first():
    ...

@lru_cache(maxsize=1)
def _system_ssl_context():
    ...

@lru_cache(maxsize=1)
def _fallback_ssl_context() -> Optional[object]:
    ...

def _is_cert_verify_error(exc: BaseException) -> bool:
    ...

def urlopen(url, *, timeout: float, no_redirect: bool=False, **kwargs):
    ...
