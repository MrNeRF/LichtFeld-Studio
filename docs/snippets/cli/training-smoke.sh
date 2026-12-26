#!/usr/bin/env bash
set -euo pipefail

LFS_BIN="${LFS_BIN:-LichtFeld-Studio}"
LFS_FIXTURES="${LFS_FIXTURES:-docs/snippets/fixtures}"
LFS_OUT_DIR="${LFS_OUT_DIR:-$(mktemp -d)}"
OUT_RUN="$LFS_OUT_DIR/training-smoke"
mkdir -p "$OUT_RUN"

# region train
# Run a fast 5-iteration headless MRNF training pass and export a PLY alongside project.licht
"$LFS_BIN" --headless \
  -d "$LFS_FIXTURES/mini-dataset" \
  -o "$OUT_RUN" \
  --strategy mrnf \
  -i 5 \
  --export ply
# endregion train

test -s "$OUT_RUN/project.licht"
test -s "$OUT_RUN/splat_5.ply"
