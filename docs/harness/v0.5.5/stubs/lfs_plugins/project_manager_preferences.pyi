from __future__ import annotations
import json
from typing import Any
import lichtfeld as lf
DEFAULTS = {'defaultView': 'remember', 'openAtStartup': True, 'rememberState': True}

def _validate(key: str, value: Any) -> Any:
    ...

def read_preferences() -> dict[str, Any]:
    ...

def read_state() -> dict[str, Any]:
    ...

def set_preference(key: str, value: Any) -> None:
    ...

def set_state(state: dict[str, Any]) -> None:
    ...

def reset_preferences() -> None:
    ...
