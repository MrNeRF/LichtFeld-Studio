#!/usr/bin/env bash
set -euo pipefail

LFS_BIN="${LFS_BIN:-LichtFeld-Studio}"
LFS_FIXTURES="${LFS_FIXTURES:-docs/snippets/fixtures}"
LFS_OUT_DIR="${LFS_OUT_DIR:-$(mktemp -d)}"
mkdir -p "$LFS_OUT_DIR"

# region convert
# Convert a PLY splat to SPZ v4 (zstd), SOG (SH degree 2), and a portable .licht project
"$LFS_BIN" convert "$LFS_FIXTURES/mini.ply" -o "$LFS_OUT_DIR/mini.spz" --spz-version 4 --overwrite
"$LFS_BIN" convert "$LFS_FIXTURES/mini.ply" -o "$LFS_OUT_DIR/mini.sog" --sh-degree 2 --overwrite
"$LFS_BIN" convert "$LFS_FIXTURES/mini.ply" -o "$LFS_OUT_DIR/mini.licht" --overwrite
# endregion convert

test -s "$LFS_OUT_DIR/mini.spz"
test -s "$LFS_OUT_DIR/mini.sog"
test -s "$LFS_OUT_DIR/mini.licht"
