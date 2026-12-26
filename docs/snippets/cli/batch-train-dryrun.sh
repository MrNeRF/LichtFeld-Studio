#!/usr/bin/env bash
set -euo pipefail

LFS_BIN="${LFS_BIN:-LichtFeld-Studio}"
LFS_FIXTURES="${LFS_FIXTURES:-docs/snippets/fixtures}"
LFS_OUT_DIR="${LFS_OUT_DIR:-$(mktemp -d)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST_PATH="${SCRIPT_DIR}/../configs/batch-manifest.json"
mkdir -p "$LFS_OUT_DIR"

# region doc
# Preview a directory-based batch queue without launching training
"$LFS_BIN" batch-train "$LFS_FIXTURES/mini-dataset" \
  -o "$LFS_OUT_DIR/batch_scan" \
  --strategy mrnf \
  --iter 100 \
  --dry-run

# Preview a manifest-driven batch queue with per-job overrides
"$LFS_BIN" batch-train \
  --manifest "$MANIFEST_PATH" \
  -o "$LFS_OUT_DIR/batch_manifest" \
  --dry-run
# endregion doc

echo "batch-train-dryrun OK"
