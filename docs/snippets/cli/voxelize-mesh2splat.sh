#!/usr/bin/env bash
set -euo pipefail

LFS_BIN="${LFS_BIN:-LichtFeld-Studio}"
LFS_FIXTURES="${LFS_FIXTURES:-docs/snippets/fixtures}"
LFS_OUT_DIR="${LFS_OUT_DIR:-$(mktemp -d)}"
mkdir -p "$LFS_OUT_DIR"

# region doc
# Generate a collision voxel pair (.voxel.json + .voxel.bin) from a splat
"$LFS_BIN" voxelize "$LFS_FIXTURES/mini.ply" \
  "$LFS_OUT_DIR/mini.voxel.json" \
  --voxel-size 0.1 \
  --voxel-opacity 0.1 \
  --filter cleanup \
  --overwrite

# Export a Minecraft/WorldEdit voxel schematic (.schem)
"$LFS_BIN" voxelize "$LFS_FIXTURES/mini.ply" \
  "$LFS_OUT_DIR/mini.schem" \
  --voxel-size 0.25 \
  --overwrite

# Convert a triangle mesh (.obj/.glb/.fbx/.stl) into Gaussian splats
"$LFS_BIN" mesh2splat "$LFS_FIXTURES/mini.obj" \
  -o "$LFS_OUT_DIR/cube_splat.ply" \
  --resolution 64 \
  --sigma 0.65 \
  --overwrite
# endregion doc

test -s "$LFS_OUT_DIR/mini.voxel.json"
test -s "$LFS_OUT_DIR/mini.voxel.bin"
test -s "$LFS_OUT_DIR/mini.schem"
test -s "$LFS_OUT_DIR/cube_splat.ply"
echo "voxelize-mesh2splat OK"
