#!/usr/bin/env bash
set -euo pipefail

LFS_BIN="${LFS_BIN:-LichtFeld-Studio}"
LFS_OUT_DIR="${LFS_OUT_DIR:-$(mktemp -d)}"
mkdir -p "$LFS_OUT_DIR"

# region doc
# Scaffold a new plugin in ~/.lichtfeld/plugins/<name>
"$LFS_BIN" plugin create demo_cli_plugin

# List installed plugins discovered under ~/.lichtfeld/plugins
"$LFS_BIN" plugin list

# Validate plugin manifest, entry points, and directory structure
"$LFS_BIN" plugin check demo_cli_plugin
# endregion doc

test -f "$HOME/.lichtfeld/plugins/demo_cli_plugin/pyproject.toml"
test -f "$HOME/.lichtfeld/plugins/demo_cli_plugin/__init__.py"
echo "plugin-cli OK"
