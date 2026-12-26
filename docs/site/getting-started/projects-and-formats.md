---
title: Projects & Formats
description: Deep guide to the crash-safe .licht project container and every import/export format supported in LichtFeld Studio v0.5.5.
section: "getting-started"
order: 2
version: "0.5.5"
summary: Portable .licht projects, checkpoints, dataset embedding, and the complete v0.5.5 format guide.
---

# Projects & Formats

LichtFeld Studio separates **session state** (stored in a single `.licht` project file) from **one-way delivery exports** (`.ply`, `.spz`, `.sog`, `.ssog`, `.glb`, `.rad`, `.usd*`, `.asog`, `.trigsbin`, `.html`, `.schem`, `.voxel.*`, `.mp4`). Understanding both keeps training resumable and downstream assets compact.

## The Portable `.licht` Project Format

A `.licht` file holds your entire session—like a `.blend` file. Reopening `project.licht` (or copying it to another workstation) restores:

- The trained Gaussian splat model and resumable training checkpoint (optimizer state, iteration count, evaluation holdout split, and calibration/appearance state)
- The complete scene graph, node transforms, crop boxes, collision volumes, and active selections
- Panel layout, split-view state, unsaved editor drafts, sequencer timeline, and viewport camera
- User Slang shader library (`SHDR` chapter), node/global bindings, and parameter overrides

### Append-Only, Crash-Safe Container Architecture

Training checkpoints can reach several gigabytes, so `.licht` uses a custom chunked binary container (grammar version **1.1**) designed for fast incremental saves and power-loss resilience:

```text
project.licht
├─ superblock     magic bytes, project UUID, and fixed offsets of the two head slots
├─ head slot A    published generation metadata + THMB thumbnail locator (CRC32c)
├─ head slot B    alternate 4 KiB head slot overwritten atomically on publish
├─ generation 1   [SCNG][PRMS][CKPT][GUIL][SEQR][SHDR][REFS] + table of contents
├─ generation 2   [SCNG][SEQR]  ← appends only modified chapters; reuses CKPT bytes
└─ generation N   append-only chunks framed with LFSZFRM\0 + independent Zstd frames
```

Key guarantees of the `.licht` container:

- **Append-only saves**: Adjusting a camera or keyframe appends a few kilobytes and points the new generation's table of contents back at unchanged multi-GB `CKPT` or `SPLT` payloads.
- **Crash safety & CRC32c checksums**: Every chunk and framed Zstandard record (`LFSZFRM\0`, split at ~64 MiB boundaries) is checksummed with CRC32c. Interrupted tails are ignored cleanly on reopen.
- **Autosave & recovery**: Periodic autosaves write to `<project>.licht.autosave`. Headless `--resume` automatically recovers a newer complete autosave and rejects ambiguous recovery states instead of guessing.
- **Compaction**: Repeated saves accumulate superseded bytes; compacting rewrites live generations into a fresh file and atomically swaps it in (the UI prompts around ~50% waste, and `licht` checkpoint pruning compacts automatically while keeping a backup copy).
- **Capability bits**: Each generation declares required reader and writer capability bits (for example, `COLLISION_VOLUMES_V1`, `USER_SHADERS_V1`, `TEMPORAL_SPLATS_V1`, `TEMPORAL_CAPTURE_V1`, `TEMPORAL_PLAYBACK_TIMELINE_V1`) so older builds safely refuse unsupported chapters rather than corrupting data.
- **Training vs. Edit Mode**: A `CKPT` chapter is resumable only while the scene graph (`SCNG`) binds the training-model node to it. Converting a paused or completed training session to **Edit Mode** detaches the training binding, promotes the model to an editable splat, and retires the orphan checkpoint on the next full save.

### Untrained vs. Resumable `.licht` Projects

- **Untrained dataset project** (saved before training starts): Carries no `CKPT` chapter; pass it to `-d project.licht -o <dir> --headless` to train from scratch using the stored `PRMS` parameters and referenced (or embedded) dataset.
- **Trained / in-progress project** (holds a `CKPT` chapter): Pass it to `--headless --resume project.licht` to continue optimization. Passing a project with a checkpoint to `-d` is rejected to prevent accidental overwrite.

### Managing `.licht` Files with the `licht` Subcommand

Use `LichtFeld-Studio licht` to embed source datasets into portable projects or inspect and prune historical checkpoints:

```bash check="cli" title="Embed a dataset and manage .licht checkpoints"
# Embed the dataset currently referenced by the project (updates in place)
LichtFeld-Studio licht scene.licht --embed

# Embed an explicit dataset directory (COLMAP or Transforms layout)
LichtFeld-Studio licht scene.licht --embed ./dataset

# List stored training checkpoints (newest first, marking the resume checkpoint)
LichtFeld-Studio licht scene.licht --checkpoints

# Keep only the resume checkpoint (and optionally the N newest historical checkpoints)
LichtFeld-Studio licht scene.licht --prune-checkpoints
LichtFeld-Studio licht scene.licht --prune-checkpoints --keep 2

# Remove specific checkpoint iterations (removing the resume checkpoint converts to playback-only)
LichtFeld-Studio licht scene.licht --remove-checkpoints 7000,15000
```

> **Note:** Pruning or removing checkpoints compacts `scene.licht` in place and prints the path to a recovery backup copy written inside LichtFeld Studio's backup folder. Temporal capture datasets remain external to `.licht` and are not embedded by `--embed`.

To keep every saved checkpoint during a training run instead of replacing the previous one, pass `--keep-all-checkpoints` (see [Training & Optimization](/docs/workflows/training-and-optimization/)).

![Published SOG scene in LichtFeld Gallery (Botanical Garden, America House — Simon Bethke, CC BY-SA 4.0)](../assets/gallery-presentation.webp)

## Complete v0.5.5 Import & Export Format Guide

![Export dialog listing all 10 supported v0.5.5 formats, SH degree, model selector, and provenance metadata toggle](../assets/export-dialog.webp)

### Static & LOD Gaussian Splat Formats

| Format | Extension(s) | Import | Export / `convert` | Notes |
| --- | --- | --- | --- | --- |
| **LichtFeld Project** | `.licht` | Yes | Yes (`convert`, training) | Full session container (grammar 1.1). `convert` merges visible splats using saved transforms, enabled crops, and SH degree. |
| **PLY Gaussian Splat** | `.ply` | Yes | Yes (`--export ply`, `convert`) | Binary 3DGS PLY (and temporal PLY with motion schema). Uncompressed, universal interchange. |
| **SPZ (v3 & v4)** | `.spz` | Yes | Yes (`--export spz`, `convert`) | Compact quantized splats. `--spz-version 4` (default, zstd compression) or `--spz-version 3` (legacy gzip). |
| **SPZ-in-glTF Binary** | `.glb` | Yes | Yes (`convert`, `mesh2splat`) | `.glb` carrying `KHR_gaussian_splatting_compression_spz_2` (automatically distinguished from triangle-mesh `.glb`). |
| **SOG / Streamed SOG** | `.sog`, `.ssog` | Yes | Yes (`--export sog,ssog`, `convert`) | Self-Organizing Gaussians with GPU k-means codebook compression (`--sog-iterations`, default `10`). `.ssog` writes a Morton-ordered streaming directory. |
| **RAD & LOD Hierarchies** | `.rad` | Yes | Yes (`--export rad`, `convert`) | Hierarchical Level-of-Detail streaming splats with out-of-core GPU paging and `.rad.meta` sidecar cache. Supports `--lod-levels` (1–8), `--lod-builder bhatt|octree`, `--lod-chunk-count`, `--lod-chunk-min`, `--lod-ratio`, `--lod-chunk-extent`, `--stream` (Spark-compatible, default) or `--none-stream`, and `--tiles AxB`. |
| **OpenUSD ParticleField** | `.usd`, `.usda`, `.usdc` | Yes | Yes (`--export usd,usda,usdc`, `convert`) | OpenUSD Gaussian ParticleField assets (ASCII `.usda`, binary Crate `.usdc`, or generic `.usd`). |
| **NVIDIA NuRec USDZ** | `.usdz` | Yes | Yes (GUI Export / Python) | `.usdz` archives containing gzip-compressed msgpack `.nurec` payloads and `omni:nurec` USD layers, or flat USDZ ParticleField packages. |
| **XGRIDS LCC2** | `.lcc2` | Yes | No (import-only) | Clean-room reader for `.lcc2` LOD manifest trees whose nodes reference `.sog`/`.spz`/`.ply` chunks; decodes a chosen LOD level plus optional skybox environment shell separately so scan bounds stay clean. |
| **Standalone HTML Viewer** | `.html` | No | Yes (`--export html`, `convert`, `mesh2splat`) | Self-contained interactive WebGL viewer bundled in one shareable HTML file. |

### Animated / Temporal 4DGS Formats

| Format | Extension(s) | Import | Export / `convert` | Notes |
| --- | --- | --- | --- | --- |
| **Animated SOG** | `.asog` | Yes | Yes (`convert`, GUI Export) | Quantized animated splats (v1 single-clip, v2 multi-clip) with optional sub-frame clip boundaries, smoothstep fades, and byte-preserved embedded audio. Supports `--output-fps`, `--motion-tolerance`, and `--opacity-tolerance`. |
| **Open4DGS TRiGS Runtime** | `.trigsbin` | Yes | Yes (`convert`, GUI Export) | Frame-cadence runtime format carrying clip schedules and quadratic translation curves; preserves clip schedules when converted to `.licht`. |
| **Temporal PLY & PLY Sequences** | `.ply`, `sequence.json` | Yes | Yes (`convert --sequence-fps`) | Single animated temporal PLY with 30-double motion rows, or numbered static PLY frame directories sampled at 1–240 FPS. See [Temporal 4DGS](/docs/workflows/temporal-4dgs/). |

### Datasets, Photogrammetry, SLAM & Point Clouds

| Format | Extension(s) / Layout | Import | Export | Notes |
| --- | --- | --- | --- | --- |
| **COLMAP Dataset** | `sparse/0/` + `images/` | Yes | Yes (`--slam`, `--pose-opt`) | Binary or text COLMAP models (`PINHOLE`, `SIMPLE_PINHOLE`, `OPENCV`, `FULL_OPENCV`, `OPENCV_FISHEYE`, `RADIAL*`, `EQUIRECTANGULAR`). |
| **Blender / Nerfstudio Transforms** | `transforms*.json` | Yes | No | Standard NeRF / Blender JSON camera manifests with per-frame `transform_matrix`. |
| **Pix4D OPF Photogrammetry** | `.opf` | Yes | No | Open Photogrammetry Format projects: calibrated cameras, sensor intrinsics, georeference, and glTF 2.0 (`.gltf` + `.glbin`) point clouds; supports `.licht --embed`. |
| **Binary Point Cloud Data** | `.pcd` | Yes | No | Binary PCD point clouds (used by LiDAR captures and Tersus preview clouds). |
| **MCAP Sensor Recordings** | `.mcap` | Yes (SLAM) | No | ROS/Foxglove `.mcap` streams carrying IMU, LiDAR, compressed camera frames, and optional initial floorplan poses (including Tersus MVP-S1 captures). |
| **Raw Capture Video** | `.mp4`, `.mov`, `.m4v`, `.qt`, `.insv`, `.osv` | Yes (Capture / SLAM) | No | Monocular video, stitched 360° equirectangular video, packed dual-fisheye video, split Insta360 `.insv` pairs, and Osmo `.osv` / Action 4 & 5 Pro embedded calibration metadata. |

### Meshes, Voxels & Video Exports

| Format | Extension(s) | Import | Export | Notes |
| --- | --- | --- | --- | --- |
| **Triangle Meshes** | `.obj`, `.fbx`, `.gltf`, `.glb`, `.stl`, `.dae`, `.3ds` | Yes | No | Load directly in the viewport, use as `--init` (Mesh2Splat initialization), pass to `--noise-infill-mesh` or `--eval-mask mesh:<file>`, or convert with `mesh2splat`. |
| **SuperSplat Voxel Collision** | `.voxel.json` + `.voxel.bin` | Yes | Yes (`voxelize`, GUI Export) | Paired sparse voxel occupancy volume (SuperSplat v1.1) for Walk mode collision and third-party engines. Keep both files together. |
| **Voxel Schematic** | `.schem` | No | Yes (`voxelize`) | Block-palette voxel schematic export with `--crop`, `--reject-white`, `--largest-component`, and `--voxel-size` (default `0.25`). |
| **Rendered Video** | `.mp4` | Yes (Capture) | Yes (Sequencer, `--render-camera-path`) | H.264/MP4 camera-path renders from the GUI Sequencer (including DoF, haze, chromatic aberration, and Slang shaders) or headless `--render-camera-path`. |

## Executable Format Conversion Example

This verified script converts `mini.ply` into **SPZ v4** (zstd), **SOG** at SH degree 2, and a standalone **`.licht`** project, asserting every output is non-empty:

```bash snippet="cli/convert-formats.sh" region="convert" exec="cli" title="Convert a PLY splat to SPZ v4, SOG, and .licht" run="bash docs/snippets/cli/convert-formats.sh"
```

### Converting Multi-Format Delivery Targets & RAD LODs

```bash check="cli" title="Build a Spark-streamable RAD LOD hierarchy or strip provenance"
# Build a 4-level streamable RAD LOD tree using the hybrid octree builder
LichtFeld-Studio convert scene.ply -o scene.rad \
  --lod-levels 4 --lod-builder octree --lod-ratio 0.5 --stream --overwrite

# Export a clean delivery SPZ v4 without identifying provenance metadata
LichtFeld-Studio convert project.licht -o delivery.spz --spz-version 4 --no-provenance --overwrite

# Convert a triangle mesh into Gaussian splats
LichtFeld-Studio mesh2splat scan.obj -o scan.spz -f spz --resolution 1024 --overwrite
```

For every `convert`, `voxelize`, `mesh2splat`, and `licht` flag, see the [CLI Reference](/docs/reference/cli/). For programmatic Python loading and saving via `lf.io`, see [Python Scripting & Tensors](/docs/python/scripting-and-tensors/).
