import ast
import re
import sys
from _lfs_path_io import Path
from .compat import LICHTFELD_VERSION, PLUGIN_API_VERSION, SUPPORTED_PLUGIN_FEATURES, compatibility_errors, validate_manifest_compatibility_fields
import tomllib

def _read_text(path: Path) -> str:
    ...

def validate_plugin(plugin_path: str | Path) -> list[str]:
    ...

def _check_venv(plugin_dir: Path) -> list[str]:
    ...

def _check_panel_assets(plugin_dir: Path) -> list[str]:
    ...

def _is_panel_class(class_node: ast.ClassDef) -> bool:
    ...

def _expr_name(node: ast.AST) -> str:
    ...

def _extract_class_template(class_node: ast.ClassDef, source_file: Path) -> Path | None:
    ...

def _eval_template_expr(node: ast.AST | None, source_file: Path) -> Path | None:
    ...

def _resolve_template_path(plugin_dir: Path, panel_dir: Path, template_ref: Path) -> Path | None:
    ...

def _check_rml_links(plugin_dir: Path, template_path: Path) -> list[str]:
    ...

def _display_path(plugin_dir: Path, path: Path) -> str:
    ...
