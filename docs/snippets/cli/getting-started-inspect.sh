#!/usr/bin/env bash
set -euo pipefail

LFS_BIN="${LFS_BIN:-LichtFeld-Studio}"
LFS_FIXTURES="${LFS_FIXTURES:-docs/snippets/fixtures}"
LFS_OUT_DIR="${LFS_OUT_DIR:-$(mktemp -d)}"
mkdir -p "$LFS_OUT_DIR"

# region quickstart
# 1. Confirm the LichtFeld Studio binary version
version_out="$("$LFS_BIN" --version)"
echo "$version_out"

# 2. Query converter & 4DGS capabilities advertised by this build
caps_out="$("$LFS_BIN" convert --capabilities)"
echo "$caps_out"

# 3. Inspect checkpoints stored inside a portable .licht project
"$LFS_BIN" licht "$LFS_FIXTURES/mini.licht" --checkpoints
# endregion quickstart

[[ -n "$version_out" ]]
grep -q "visible-project-splats-v1" <<<"$caps_out"
grep -q "temporal-training-v1" <<<"$caps_out"
