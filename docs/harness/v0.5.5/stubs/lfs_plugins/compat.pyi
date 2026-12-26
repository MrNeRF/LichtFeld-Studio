from __future__ import annotations
from collections.abc import Iterable
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
LICHTFELD_VERSION = '0.5.5'
PLUGIN_API_VERSION = '1.0'
SUPPORTED_PLUGIN_FEATURES = ('capabilities.v1', 'menus.v1', 'operators.v1', 'panels.v1', 'settings.v1', 'signals.v1')
DEFAULT_PLUGIN_API_SPEC = '>=1,<2'
DEFAULT_LICHTFELD_VERSION_SPEC = '>=0.4.2'

def validate_specifier(field_name: str, value: object) -> str | None:
    ...

def validate_required_features(value: object) -> str | None:
    ...

def missing_required_manifest_fields(lf_section: dict) -> list[str]:
    ...

def validate_manifest_compatibility_fields(lf_section: dict) -> list[str]:
    ...

def compatibility_errors(plugin_api: str, lichtfeld_version: str, required_features: Iterable[str], *, current_plugin_api: str=PLUGIN_API_VERSION, current_lichtfeld_version: str=LICHTFELD_VERSION, supported_features: Iterable[str]=SUPPORTED_PLUGIN_FEATURES) -> list[str]:
    ...
