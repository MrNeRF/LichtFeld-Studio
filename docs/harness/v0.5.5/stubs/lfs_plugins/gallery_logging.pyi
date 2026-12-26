from __future__ import annotations
import logging
import re
import traceback
from urllib.parse import urlsplit, urlunsplit
from .portal_security import redact

def safe_text(value: object) -> str:
    ...

def safe_url(value: object) -> str:
    ...

def _fields(values: dict[str, object]) -> str:
    ...

def stage(stage_name: str, **values: object) -> None:
    ...

def failure(stage_name: str, exc: BaseException, **values: object) -> None:
    ...
