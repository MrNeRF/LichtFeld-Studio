from __future__ import annotations
from typing import Any
from os import PathLike

def _build_panel_base(*, module_name: str, panel_space_type: object, panel_option_type: object, poll_dependency_type: object, panel_height_mode_type: object, default_space: object, default_poll_dependencies: set[object], default_height_mode: object):
    ...

def install_runtime_panel_base(ui_module):
    ...
FallbackPanel: Any
