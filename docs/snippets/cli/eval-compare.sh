#!/usr/bin/env bash
set -euo pipefail

LFS_BIN="${LFS_BIN:-LichtFeld-Studio}"
LFS_FIXTURES="${LFS_FIXTURES:-docs/snippets/fixtures}"
LFS_OUT_DIR="${LFS_OUT_DIR:-$(mktemp -d)}"
mkdir -p "$LFS_OUT_DIR"

# region doc
# Compare reference images against rendered test images (PSNR, SSIM, optional FLIP)
"$LFS_BIN" compare \
  "$LFS_FIXTURES/mini-dataset/images" \
  "$LFS_FIXTURES/mini-dataset/images" \
  -o "$LFS_OUT_DIR/compare_out" \
  --eval-flip \
  --no-download

# Score a trained splat file directly against a COLMAP dataset without retraining
"$LFS_BIN" eval "$LFS_FIXTURES/mini.ply" \
  -d "$LFS_FIXTURES/mini-dataset" \
  -o "$LFS_OUT_DIR/eval_out" \
  --eval-all \
  --no-calibration-correction \
  --no-save-eval-images \
  --no-download
# endregion doc

test -s "$LFS_OUT_DIR/compare_out/compare.json"
test -s "$LFS_OUT_DIR/compare_out/compare_report.txt"
test -s "$LFS_OUT_DIR/eval_out/metrics.csv"
echo "eval-compare OK"
