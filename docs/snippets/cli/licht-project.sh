#!/usr/bin/env bash
set -euo pipefail

LFS_BIN="${LFS_BIN:-LichtFeld-Studio}"
LFS_FIXTURES="${LFS_FIXTURES:-docs/snippets/fixtures}"
LFS_OUT_DIR="${LFS_OUT_DIR:-$(mktemp -d)}"
mkdir -p "$LFS_OUT_DIR"

cp "$LFS_FIXTURES/mini.licht" "$LFS_OUT_DIR/scene.licht"

# region doc
# List training checkpoints stored inside a .licht project
"$LFS_BIN" licht "$LFS_OUT_DIR/scene.licht" --checkpoints

# Embed a COLMAP dataset into the .licht container for portable archiving
"$LFS_BIN" licht "$LFS_OUT_DIR/scene.licht" --embed "$LFS_FIXTURES/mini-dataset"

# Export the visible splats from a .licht project to a standalone PLY
"$LFS_BIN" convert "$LFS_OUT_DIR/scene.licht" "$LFS_OUT_DIR/exported.ply" --overwrite
# endregion doc

test -s "$LFS_OUT_DIR/exported.ply"
echo "licht-project OK"
