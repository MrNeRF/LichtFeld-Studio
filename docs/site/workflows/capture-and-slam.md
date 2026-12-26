---
title: Capture & GPU SLAM
description: Turn raw video, 360° equirectangular or packed dual-fisheye recordings, multi-camera rigs, and VI-MCAP/LiDAR captures into calibrated 3DGS datasets with native GPU SLAM.
section: "workflows"
order: 1
version: "0.5.5"
badge: "New in 0.5.5"
summary: Raw video to 3DGS via native CUDA SLAM, 360°/rig calibration, VI-MCAP/LiDAR, HDR/Log LUTs, SAM 2.1 masking, and TSDF fusion.
---

# Capture & GPU SLAM

LichtFeld Studio v0.5.5 includes a native C++/CUDA SLAM pipeline that takes raw camera recordings directly to calibrated poses, metric geometry, unified masks, and ready-to-train 3DGS scenes—without waiting on external SfM tools.

```mermaid
flowchart LR
  A["Capture Input\nVideo · 360° · Rig · VI-MCAP/LiDAR"] --> B["Color & Calibration\nHDR→SDR · 10-bit 3D LUT · Intrinsics"]
  B --> C["GPU SLAM Tracking\nPopSift · BA · Loop Closure · LIO"]
  C --> D["Dense Geometry & Masks\nDA3 Depth · TSDF · SAM 2.1"]
  D --> E["Zero-Copy 3DGS Handoff\nor COLMAP Export"]
```

## Supported Capture Inputs

Pass any of the following capture sources to the **Capture** panel in the GUI or to `-d` with `--slam` on the command line:

| Source Type | Formats / Layout | Calibration & Tracking Behavior |
| --- | --- | --- |
| **Monocular Video** | `.mp4`, `.mov`, `.m4v`, `.qt` | Uses embedded vendor metadata when supported (e.g., DJI Osmo Action 4 & Action 5 Pro with stabilization off), an explicit `--slam-calibration` JSON, or AnyCalib neural intrinsics estimation. |
| **Stitched 360° Equirectangular** | Unrotated 2:1 `.mp4`/`.mov` | Tracks six perspective views per frame from the same optical center; automatically detected from spherical container metadata or forced with `--slam-equirectangular`. Exports perspective keyframes (1/4 panorama width per face) and projected masks. |
| **Packed Dual-Fisheye** | Single-track square dual-lens `.mp4`/`.osv` | Splits side-by-side (`--slam-packed-fisheye side-by-side`) or top-bottom (`top-bottom`, optional `--slam-reverse-packed-lenses`). Automatically estimates opposite-facing rig calibration when moving, or accepts a `lichtfeld-rig-v1` calibration JSON. |
| **Split Insta360 Recordings** | Paired `VID_…_00_….insv` + `VID_…_10_….insv` | Compatible ONE X2 / X3 recordings with original v3 trailers open as one dual-lens clip using embedded lens profiles and automatic rig calibration. Keep both files in the same folder. |
| **N-Camera Rigid Rigs** | Multiple synchronized videos + rig JSON | Pass a multi-camera calibration JSON via `--slam-calibration` to track arbitrary rigid N-camera arrays (`PINHOLE`, `OPENCV`, or `OPENCV_FISHEYE`) with coupled rig bundle adjustment. |
| **VI-MCAP & LiDAR-Inertial** | `.mcap`, Tersus MVP-S1 capture folder, `.pcd` | Streams IMU (`gyro`/`accel`), LiDAR scans, and stereo fisheye images through an IESKF + voxel surfel map + global 6-DOF GNC loop-closure pipeline with optional LiDAR-anchored visual refinement and colorized metric point clouds. |

## Multi-Camera Rig Calibration JSON

For N-camera rigid rigs (or custom single-camera intrinsics), pass `--slam-calibration <file.json>`. LichtFeld Studio matches each sensor entry by `"name"` (against video filename or stem) or falls back to clip order. Supported `projection_model` values are `PINHOLE`, `OPENCV`, and `OPENCV_FISHEYE`, and extrinsics can be specified via `R_sr` + `t_sr`, `T_sensor_from_rig`, `T_rig_from_sensor`, or `sensor_origin_in_rig`.

```json snippet="configs/slam-rig-calibration.json" exec="config-slam" title="Two-camera rigid fisheye rig calibration (slam-rig-calibration.json)"
```

> **Note:** For packed dual-fisheye captures in Capture with a custom non-opposite rig geometry (such as forward-facing stereo), supply a `lichtfeld-rig-v1` JSON specifying `stream_index`, `profile_id`, `sensor_from_rig_rotation`, `sensor_from_rig_translation`, and an inline `lens_calibration` (`ThetaPolynomial4`, `ThetaPolynomial5Tangential`, or `Insta360Unified`).

## VI-MCAP, LiDAR-Inertial SLAM & Floorplan Metric Localization

### LiDAR-Inertial-Visual SLAM (Tersus MVP-S1 & MCAP)

When opening a Tersus MVP-S1 capture directory or a compatible visual-inertial `.mcap` recording, LichtFeld Studio runs its native LiDAR-Inertial-Visual SLAM engine:

1. **Streaming IESKF & Voxel Surfel Map**: Fuses high-rate IMU samples and LiDAR sweeps in real time, publishing live metric colorized point clouds and camera frustums.
2. **Iterative Loop Closure**: Performs multi-pass submap loop zippering and 6-DOF GNC pose-graph optimization with outlier pruning.
3. **Visual-LiDAR Refinement**: Aligns synchronized fisheye camera frames against the metric surfel cloud, exporting calibrated cameras and dense oriented surfels ready for the [LiDAR training profile](/docs/workflows/training-and-optimization/#profiles-and-lidar-priors).

### 2D Floorplan Metric Localization

For indoor visual-inertial captures where an architectural floorplan PNG is available (and the capture supplies an initial pose), pass `--slam-floorplan` and `--slam-floorplan-resolution` (meters per pixel, default `0.01`) to anchor the trajectory into metric floorplan coordinates and emit `trajectory_floorplan.txt` in TUM format alongside the COLMAP export:

```bash check="cli" title="Run headless SLAM with floorplan metric localization"
LichtFeld-Studio --headless --slam \
  -d ./capture/walkthrough.mcap \
  -o ./output/floorplan_colmap \
  --slam-floorplan ./capture/floorplan.png \
  --slam-floorplan-resolution 0.01
```

## HDR-to-SDR & Fused 10-Bit CUDA 3D LUT Color Pipeline

Capture, SLAM, video extraction, and dataset loading share a GPU color conversion pipeline that handles HDR video (PQ/HLG tonemapping via `libplacebo`) and 10-bit Log camera footage without 8-bit shadow banding:

- Use `--slam-color` during headless `--slam` (or **Input color** in Capture / Video Extractor).
- Use `--input-lut` during 3DGS training and evaluation to convert already-extracted images (16-bit and float images convert at full precision; masks, depth maps, and normal maps are left untouched).

| Value | Behavior |
| --- | --- |
| `original` (default) | Keep source pixel values unchanged |
| `auto` | Inspect stream metadata and apply HDR-to-SDR or detected Log conversion automatically |
| `hdr_to_sdr` | Tonemap HDR (PQ/HLG) video streams to SDR |
| `builtin:gopro-gplog2` | GoPro GP-Log 2 to Rec.709 |
| `builtin:gopro-gplog` | GoPro GP-Log to Rec.709 |
| `builtin:sony-slog3` | Sony S-Log3 to Rec.709 |
| `builtin:panasonic-vlog` | Panasonic V-Log to Rec.709 |
| `builtin:dji-dlog` | DJI D-Log to Rec.709 |
| `builtin:dji-dlog-m` | DJI D-Log M to Rec.709 |
| `builtin:apple-log` | Apple Log to Rec.709 |
| `/path/to/look.cube` | Apply any standard 3D `.cube` LUT on GPU |

```bash check="cli" title="Run SLAM on 10-bit Log footage with a built-in LUT or custom .cube LUT"
# Built-in DJI D-Log M profile
LichtFeld-Studio --headless --slam -d ./clips/dji_clip.mp4 -o ./out/dji_dataset \
  --slam-color builtin:dji-dlog-m

# Custom 3D .cube LUT
LichtFeld-Studio --headless --slam -d ./clips/cinema.mov -o ./out/cinema_dataset \
  --slam-color ./luts/rec709_show.cube
```

## Stage 3 SAM 2.1 Operator Masking & Static `--camera-mask`

Moving operators, tripods, rig shadows, and circular fisheye borders corrupt both SLAM tracking and 3DGS training if left unmasked. LichtFeld Studio provides two complementary masking layers:

### 1. Native SAM 2.1 Operator & Semantic Masking

- **Inside Capture / Dual-Fisheye SLAM**: Stage 3 automatically detects and tracks the operator carrying a dual-fisheye rig (and optionally masks dynamic objects in single-lens captures), projecting masks into tracking, bundle adjustment, TSDF colorization, and exported dataset masks.
- **Video Extractor & Assisted Frame Preview**: Enable **Mask operator / person (SAM 2.1)** during extraction, or refine proposals interactively in **Image Preview** with positive/negative points, bounding boxes, and **Text and categories** (powered by native CUDA LLMDet Tiny + SAM 2.1, up to 16 English descriptions per search).
- **CLI `mask-video`**: Run headless SAM 2.1 operator extraction on video or an existing dataset folder (grayscale PNG masks in `masks/`: `0` = exclude, `255` = keep):

```bash check="cli" title="Extract and mask operator/fisheye circle with SAM 2.1"
# Extract video at 2 FPS and auto-mask the camera operator
LichtFeld-Studio mask-video clip.mp4 -o ./dataset --fps 2 --dilation 12

# Mask an existing fisheye dataset with recentered SAM 2.1 inference and manual seed
LichtFeld-Studio mask-video ./dataset --fps 1 --fisheye --recenter \
  --fisheye-fov 200 --view-fov 160 --seed-frame 12 --seed 0.5,0.8
```

### 2. Static Per-Camera Masks (`--camera-mask`)

When a lens rim, tripod base, or vehicle mount occupies the same pixels in every frame of a camera, apply a single static outline mask with `--camera-mask` during training—LichtFeld combines it pixel-wise (`min`) with any per-frame masks:

```bash check="cli" title="Apply static per-camera masks during training"
# Apply one mask to all images, or scope per camera subfolder / COLMAP camera ID
LichtFeld-Studio --headless -d ./dataset -o ./out \
  --camera-mask cam_front=./masks/front_rim.png \
  --camera-mask cam_rear=./masks/rear_rim.png \
  --mask-mode ignore
```

Pass `--camera-mask=none` to clear remembered camera masks when resuming a project.

## Dense Depth, TSDF Surface Reconstruction & Zero-Copy 3DGS Handoff

By default (unless `--slam-no-dense` is set), GPU SLAM pairs sparse keyframe tracking with learned metric depth (**DA3METRIC-LARGE**) and CUDA **TSDF surface consolidation**:

- **Multi-view TSDF fusion** integrates calibrated keyframe depth maps into a sparse GPU voxel grid, carving empty space to suppress mid-air floaters while preserving uncovered background landmarks.
- **Sharp keyframe selection (`--slam-frame-select`)** filters motion-blurred and spatially redundant frames using sharpness ratios (`--slam-min-sharpness`, default `0.80`), angular/spatial overlap (`--slam-max-overlap`, default `70%`), frame caps (`--slam-max-frames`), and target cadence (`--slam-export-fps`).
- **Zero-copy 3DGS handoff (GUI)**: Clicking **Train** after Capture/SLAM hands poses, the consolidated metric/colorized point cloud, and unified masks directly into the in-memory `SceneManager` without serializing or reloading COLMAP/PLY files on disk—jumping straight into the Training tab.
- **COLMAP disk export (`--slam`)**: Headless `--slam` writes a standard COLMAP dataset (`sparse/0/`, `images/`, optional `masks/`) to `-o` for archival, multi-machine batch runs, or external pipelines.

## Headless `--slam` Examples

```bash check="cli" title="Headless SLAM examples for monocular, 360°, and multi-camera rigs"
# 1. Monocular video with sharp-frame selection and HDR-to-SDR conversion
LichtFeld-Studio --headless --slam \
  -d ./raw/walkaround.mp4 \
  -o ./datasets/walkaround_colmap \
  --slam-fps 30 \
  --slam-color auto \
  --slam-frame-select \
  --slam-min-sharpness 0.85 \
  --slam-max-overlap 65

# 2. Packed side-by-side dual-fisheye video with rig calibration
LichtFeld-Studio --headless --slam \
  -d ./raw/dual_fisheye.mp4 \
  -o ./datasets/dual_colmap \
  --slam-packed-fisheye side-by-side \
  --slam-calibration docs/snippets/configs/slam-rig-calibration.json

# 3. Stitched 360° equirectangular panorama (sparse-only fast check)
LichtFeld-Studio --headless --slam \
  -d ./raw/pano360.mp4 \
  -o ./datasets/pano_colmap \
  --slam-equirectangular \
  --slam-no-dense
```

Once your dataset is staged (via zero-copy handoff or COLMAP export), continue to [Training & Optimization](/docs/workflows/training-and-optimization/). For every SLAM flag and option, consult the [CLI Reference](/docs/reference/cli/).
