---
title: Temporal 4DGS
description: Train, convert, and play back animated 4D Gaussian Splats in LichtFeld Studio v0.5.5 using --temporal, sequence.json, frame_timestamps.json, .asog, .trigsbin, and numbered PLY sequences.
section: "workflows"
order: 3
version: "0.5.5"
badge: "New in 0.5.5"
summary: Synchronized multiview 4DGS training, capture manifests, .asog/.trigsbin conversion, and PLY sequences.
---

# Temporal 4DGS & Animated Splats

LichtFeld Studio v0.5.5 supports end-to-end **4D Gaussian Splatting (4DGS)** across three distinct representations, each with its own playback and editing semantics:

![Temporal 4DGS workflow from synchronized multi-view capture and sequence.json through --temporal training to .asog, .trigsbin, and Blender playback](../assets/temporal-4dgs-pipeline.svg)

| Input | Scene Representation | Playback Behavior |
| --- | --- | --- |
| **Temporal Capture Dataset** (`sequence.json` or `frame_timestamps.json`) | Calibrated multiview cameras grouped by physical camera with per-observation `capture_seconds` | Previews synchronized camera observations and trains a continuous animated 4DGS model (`--temporal`) |
| **Temporal Splat** (Temporal `.ply`, `.asog`, `.trigsbin`, or temporal `.licht`) | One animated Gaussian splat storing canonical geometry + per-splat motion trajectories and optional clip schedule | Deforms the single splat continuously as you scrub or play the Sequencer timeline |
| **Numbered PLY Sequence** (`frame_0000.ply`, `frame_0001.ply`, …) | Streamed collection of independent static splats | Swaps discrete static splat frames at 1–240 FPS; multiple sequences can play simultaneously |

## Temporal Capture Manifests

### 1. Per-Frame Dataset Sequence (`sequence.json`)

Use `sequence.json` when each capture instant is stored as a calibrated COLMAP or Blender dataset in a shared world coordinate system with observed seed points. `frames` must contain at least **two** entries with strictly increasing `frame` numbers and `seconds`, and all dataset paths are resolved relative to the manifest:

```json snippet="configs/temporal-4dgs-manifest.json" exec="config-temporal" title="Exported-sequence temporal manifest (sequence.json)"
```

For a capture-plan layout where each instant lives under `<capture>/dataset/`, replace `"dataset"` with `"capture"` and add consecutive zero-based `"ordinal"` integers on every frame entry (all entries in a manifest must use the same layout):

```json check="config-temporal" title="Capture-plan temporal manifest layout (sequence.json)"
{
  "frames": [
    { "frame": 10, "seconds": 0.0, "capture": "shot_0010", "ordinal": 0 },
    { "frame": 11, "seconds": 0.033333, "capture": "shot_0011", "ordinal": 1 },
    { "frame": 12, "seconds": 0.066667, "capture": "shot_0012", "ordinal": 2 }
  ]
}
```

> **Note:** Keep `sequence.json` together with its per-frame dataset directories when moving or resuming a training project. Temporal capture datasets remain external to `.licht` (they are fingerprinted at startup and are not copied by `licht --embed`).

### 2. Synchronized Static-Rig COLMAP Capture (`frame_timestamps.json`)

For stationary multi-camera rigs with one shared COLMAP sparse model under `sparse/` and consecutively numbered frames under `images/<camera>/`, supply an Open4DGS-compatible `frame_timestamps.json`. Every camera entry must share the exact same sorted `timestamp_ns` array (at least two cameras and two timestamps):

```json check="config-temporal" title="Synchronized multi-camera COLMAP timing file (frame_timestamps.json)"
{
  "logical_origin_timestamp_ns": 1700000000000000000,
  "cameras": {
    "cam_00": {
      "timestamp_ns": [0, 33333333, 66666667]
    },
    "cam_01": {
      "timestamp_ns": [0, 33333333, 66666667]
    }
  }
}
```

- **Timed seed point clouds**: Optionally supply colored point-cloud PLYs under `pcds/` named after the zero-padded frame numbers of the alphabetically first camera folder (for example, `pcds/000000.ply`). If omitted, LichtFeld seeds from the COLMAP sparse points at the first active instant. (Export Open4DGS keyframe `.npz` point clouds to `.ply` before training.)
- **Loading**: Open `frame_timestamps.json` via **New Project**, drag-and-drop into the viewport, pass to `-d` with `--temporal`, or pass the JSON path directly to MCP `scene.load_dataset` (passing the parent directory instead selects static COLMAP loading).

## Training 4DGS with `--temporal`

Each optimizer step trains the active synchronized views for one sampled capture time, visiting timestamps across the sequence within a single total step budget (the budget does **not** restart per frame):

- **GUI Auto step budget**: Proposes `max(6,000, 100 × active capture times)` (for example, 24 capture times → `6,000` steps; 74 capture times → `7,400` steps), recalculating whenever camera groups are toggled. Entering a manual iteration count locks that strategy (`mrnf`, `mcmc`, or `igs+`) in `PRMS.temporal_auto` until Auto is re-enabled.
- **Supported renderers & strategies**: FastGS supports `--strategy mrnf`, `mcmc`, or `igs+`; add `--gut` with `mrnf` or `mcmc` for distorted lenses.
- **Unsupported in `--temporal` mode**: Evaluation (`--eval`), random initialization (`--random`), appearance correction, and timelapse renders are unsupported during temporal training.

```bash check="cli" title="Train and resume a headless 4DGS model"
# Fresh headless 4DGS run (writes temporal.ply and resumable project.licht)
LichtFeld-Studio --headless --temporal \
  --strategy mrnf \
  -d ./capture/sequence.json \
  -o ./output/temporal_run \
  -i 8000

# Resume from project.licht to a new total iteration count and export updated PLY
LichtFeld-Studio --headless \
  --resume ./output/temporal_run/project.licht \
  -o ./output/temporal_continued \
  -i 9000 \
  --export ply
```

Verify that a build supports headless temporal training and sequence sampling via `LichtFeld-Studio convert --capabilities`, which prints `temporal-training-v1`, `temporal-ply-sequence-v1`, and `trigsbin-v1`.

### Stripping the Resume Checkpoint for Playback Distribution

A temporal training `project.licht` stores per-Gaussian motion tensors and both Adam moments in a version 6 `CKPT` chapter (`HAS_TEMPORAL_MOTION`). To distribute a lightweight playback-only `.licht` project without optimizer state, remove the training checkpoint or convert through temporal PLY:

```bash check="cli" title="Convert a temporal training project into a compact playback project"
# Remove the training checkpoint in place while preserving canonical geometry + motion
LichtFeld-Studio licht ./output/temporal_run/project.licht --remove-checkpoints 8000

# Or extract temporal PLY and wrap it in a clean standalone playback .licht
LichtFeld-Studio convert ./output/temporal_run/project.licht -o ./output/motion.ply
LichtFeld-Studio convert ./output/motion.ply -o ./output/playback.licht
```

## Animated Delivery Formats: `.asog` & `.trigsbin`

LichtFeld Studio converts cleanly between temporal `.licht`, temporal `.ply`, **Animated SOG (`.asog`)**, and **Open4DGS TRiGS (`.trigsbin`)** both in the GUI Export panel and via `convert`:

### Animated SOG (`.asog`)

- Stores quantized appearance (SOG codebooks) and motion in version 1 (single clip) or version 2 (multi-clip segments merged into one playback model).
- Supports fractional sub-frame clip boundaries, clips extending beyond the capture span (background clips), smoothstep fades, and byte-preserved embedded audio (preserved through `.licht` saves and `.asog` exports; LichtFeld viewport playback is silent).
- Uses an opacity cutoff of `0.05`. Converting a source with a different cutoff (such as a temporal PLY) requires explicit consent via `--opacity-tolerance` (e.g., `--opacity-tolerance 0.05`), and motion approximation defaults to `0.000001` scene units unless relaxed with `--motion-tolerance`.

### Open4DGS TRiGS (`.trigsbin`)

- Stores frame-cadence clip schedules and float32 quadratic translation curves validated at 129 evenly spaced samples per Gaussian over its visible interval.
- Rejects sub-frame clip boundaries, out-of-capture clip bounds, or embedded audio that TRiGS cannot represent.

```bash check="cli" title="Convert between temporal PLY, .licht, .trigsbin, and .asog"
# View an Animated SOG file directly in the GUI
LichtFeld-Studio -v animation.asog

# Preserve an .asog or .trigsbin clip schedule inside a .licht project
LichtFeld-Studio convert animation.asog -o playback.licht
LichtFeld-Studio convert animation.trigsbin -o playback_trigs.licht

# Export .licht or temporal PLY to .asog and .trigsbin
LichtFeld-Studio convert playback.licht -o delivery.asog --sh-degree -1
LichtFeld-Studio convert motion.ply -o animation.trigsbin --output-fps 12

# Convert a compatible .asog back to .trigsbin or single temporal PLY with explicit tolerances
LichtFeld-Studio convert animation.asog -o animation.trigsbin --motion-tolerance 0.01
LichtFeld-Studio convert animation.asog -o animation.ply --motion-tolerance 0.01 --opacity-tolerance 0.05
```

> **Tip:** When supplying `--output-fps` for temporal PLY input, choose a frame rate whose cadence lands cleanly on both endpoints of the capture interval.

## Numbered PLY Sequences & Sampling

### Sampling a Temporal Model to Static PLY Frames

Use `convert --sequence-fps <1..240>` to bake any temporal `.ply`, `.asog`, `.trigsbin`, or temporal `.licht` (including supported project transforms and clip fades) into standalone numbered static PLY files plus a companion `sequence.json`:

```bash check="cli" title="Sample an animated splat into a 12 FPS numbered PLY sequence"
LichtFeld-Studio convert motion.ply -o ./frames_12fps --sequence-fps 12
LichtFeld-Studio convert animation.asog -o ./asog_frames --sequence-fps 12
```

### Playing Single or Multiple PLY Sequences

- **Drop a sequence folder or numbered PLYs** into the viewport and pick **Import as sequence** (editable 1–240 FPS; numeric filename ordering; replaces the current scene). If an optional `sequence.json` matches the detected filenames and frame count in order, its FPS is adopted automatically.
- **Play multiple sequences together**: After loading the primary sequence, use **Sequencer → PLY → Add PLY Sequence** (or MCP `sequencer.load_ply_sequence` with `append: true`). Each selected animated source displays its own viewport transport (frame scrubber, play/pause, loop, reverse, and preview FPS). `.licht` projects save references to added sequences (`SEQR.ply_sequences`) and decode unedited frames on demand—keep their source folders available and avoid colons or backslashes in filenames.

## Blender Plugin Integration & Live 4DGS Previews

The LichtFeld Blender extension integrates directly with 4DGS workflows:

- **Export calibrated multiview sequences** from Blender (`sequence.json` + per-frame `transforms.json` datasets) for `--temporal` training.
- **Observe live external 4DGS training** inside the LichtFeld viewport via the **External training** tab: progress and preview lines report both the sampled `frame_index` / `frame_count` and `capture_seconds`, updating deformed Gaussians in real time while training runs in Blender or a headless script (pass `--temporal --tcp-connection` for remote TCP progress/control, or enable `lichtfeld_sessions.publisher.install(...)` for local live snapshots). See [External Training Previews](/docs/workflows/editor-and-viewport/#external-training-previews).

## Operations, Playback & Known Limitations

- **Copy & Paste**: Copying selected Gaussians from a temporal splat preserves their trajectories and playback timing in a new temporal node (one Undo reverses multi-source pastes). Copying from a numbered PLY sequence creates a static splat from the currently visible frame.
- **Static-Only Operations** (rejected while a temporal splat is the source or visible):
  - **Collision generation** (`voxelize` / Tools → Collision) requires a static splat.
  - **Splat simplification** cannot simplify a temporal splat directly.
  - **OpenXR VR** is unavailable while a temporal splat is visible.
  - **Video export** and **Gallery publication** reject scenes with visible temporal splats or added numbered PLY sequences (hide them first when exporting static shots).
  - **Temporal-to-PLY export from `.licht`** requires a single visible temporal splat with no LOD hierarchy, noise infill, or active crop, and transforms that preserve motion.
  - **No temporal-splat-to-mesh conversion**: `mesh2splat` converts static meshes into splats, not vice versa.
