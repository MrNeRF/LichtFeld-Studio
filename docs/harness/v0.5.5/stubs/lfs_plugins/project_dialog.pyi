from html import escape
from .project_inspector import LICENSES
from typing import Any, Callable

def form_content(kind: str, data: dict[str, Any], *, tr: Callable[[str], str], confirm_label: str, busy: bool) -> tuple[str, list[dict[str, Any]]]:
    ...
