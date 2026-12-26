import json
import os
import subprocess
import sys
from _lfs_path_io import Path, executable_kwargs
from .templates import create_plugin

def create_plugin_with_venv(name: str, *, uv_path: str, python_path: str, typings_dir: str='', site_packages_dir: str='') -> str:
    ...

def _uv_env(*, set_pythonhome: bool) -> dict:
    ...

def _venv_python_path(venv_path: Path) -> Path:
    ...

def _generate_vscode_config(plugin_dir: Path, venv_path: Path, typings_dir: str, site_packages_dir: str) -> None:
    ...
