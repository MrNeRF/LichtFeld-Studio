from _lfs_path_io import Path
import lichtfeld as lf

def active_project_path() -> str:
    ...

def is_active_project_path(path: str) -> bool:
    ...

def has_renderable_project_viewport(path: str) -> bool:
    ...
