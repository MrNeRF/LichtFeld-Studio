---
title: Training & Optimization
description: Master MRNF, MCMC, and IGS+ strategies, SfM and LiDAR profiles, skyspheres, camera optics, appearance correction, depth/normal supervision, ROI crop boxes, and POPSpa sparsification in v0.5.5.
section: "workflows"
order: 2
version: "0.5.5"
summary: Optimization strategies, LiDAR priors, skyspheres, optics & appearance, supervision, ROI training, and POPSpa.
---

# Training & Optimization

LichtFeld Studio trains 3D Gaussian Splatting models natively in C++/CUDA without LibTorch. Every run saves a resumable `.licht` project (and optional `--export` delivery files) and can be driven from the GUI Training panel, CLI flags, or a JSON `--config` file.

## Quick Executable Training Smoke Run

Verify your training pipeline end-to-end with a 5-iteration headless MRNF pass on `mini-dataset/`, producing both `project.licht` and `splat_5.ply`:

```bash snippet="cli/training-smoke.sh" region="train" exec="cli-smoke-gpu" title="Run a 5-iteration headless MRNF training smoke test" run="bash docs/snippets/cli/training-smoke.sh"
```

## Optimization Strategies: `mrnf`, `mcmc`, and `igs+`

![Live MRNF 3DGS training showing camera count, real-time loss curve, iteration progress, and Gaussian budget](../assets/training-mrnf-live.jpg)

Choose the optimization strategy with `--strategy mrnf|mcmc|igs+` (or `"strategy"` in a `--config` JSON file):

| Strategy | Default Budget & Refinement | Key Characteristics | Best For |
| --- | --- | --- | --- |
| **`mrnf`** *(default)* | `30,000` iters, refine every `163` steps (`start_refine=0`, `grow_until_iter=27500`, `stop_refine=28500`), `max_cap=5,000,000` | Error-map (`ssim_cs`) + Canny edge-map guided growth, rendered-only opacity decay, `thin_structure_weight=0.5`, `gradient_loss_weight=1.8`, `densify_structure_weight=1.0`, `late_lr_anneal=0.05`, `sh_degree_interval=1`, `use_exposure_correction=true`, plus visible-footprint opacity entropy (`--vis-opacity-entropy-reg`), sky-nullspace (`--sky-nullspace-reg`), and depth-coherence (`--depth-coherence-reg`) regularizers. | General scenes, outdoor captures, fine thin structures, LiDAR captures, and default production quality. |
| **`mcmc`** | `30,000` iters, MCMC relocation with `opacity_reg` and `scale_reg` | Stochastic relocation preserves fixed splat budgets smoothly without classic clone/split heuristics; works with both FastGS and `--gut` (including temporal `--temporal --gut`). | Predictable splat budgets, classic MCMC comparisons, and GUT/temporal workflows. |
| **`igs+`** | `30,000` iters, refine every `500` steps (`stop_refine=15000`), `max_cap=4,000,000`, `tv_loss_weight=5.0` | Fast initial convergence with higher `scaling_lr=0.02`, `init_opacity=0.1`, and total variation regularization. | Fast previews and sparse-view reconstructions. |

### Reference MRNF Configuration (`--config`)

Pass a JSON optimization config with `--config <file.json>`. Any explicit CLI flag overrides the value from the config file:

```json snippet="configs/training-mrnf.json" exec="config-opt" title="Default v0.5.5 MRNF optimization configuration (training-mrnf.json)"
```

> **Note:** Use `--steps-scaler <factor>` to scale the entire iteration, growth, refinement, evaluation, and calibration-correction schedule proportionally (for example, `--steps-scaler 0.5` for a 15,000-step run). `--iter` and `--steps-scaler` are mutually exclusive.

## Profiles and LiDAR Priors

LichtFeld Studio provides two built-in training preset profiles via `--profile` (alias `--training-profile`):

- **`sfm`** *(default; aliases `default`, `standard`)*: Standard photogrammetry / visual-SLAM defaults.
- **`lidar`** *(aliases `lidar-flat`, `tersus`)*: Tuned specifically for metric LiDAR-anchored captures (such as Tersus MVP-S1 VI-MCAP captures or dense oriented `.pcd`/`.ply` surfel clouds).

Applying `--profile lidar` configures the entire LiDAR surfel pipeline in one step:

1. **Flat Surfel Initialization & Shape Bounds**: Sets `--flat-init` (`flat_init_ratio=0.06`, `flat_init_tangent_scale=1.0`), enforces `--max-flatness-ratio 0.08` (`s_min / s_mid`) and `--max-elongation-ratio 5.0` (`s_max / s_mid` on MRNF), and lowers position noise (`means_noise_weight=6.0`).
2. **GPU LiDAR Prior Projection**: Enables `--use-lidar-priors` to project the seed LiDAR surfel cloud on the GPU into every training camera for calibrated metric Huber depth supervision (`--use-depth-loss`, `--depth-loss-mode metric`, `--depth-loss-weight 0.08`, `--lidar-depth-weight 0.0004`, `--lidar-depth-late-floor 0.15`, `--surface-depth`) and normal supervision (`--use-normal-loss`, `--normal-loss-weight 0.012`, `--normal-loss-space camera-opencv`, `--normal-start-fraction 0.05`, `--normal-end-fraction 0.45`, disabling DA3 auto-generation).
3. **LiDAR Solid Field**: Enables `--lidar-solid-field` (analytic TSDF, 4-class foreground/sky labels, planar gap bridging, and camera-corridor/freespace floater carving) and `--lidar-solid-opacity 0.35` (band-restricted opacity completeness on verified solid LiDAR surfaces).
4. **Skysphere & Regularizers**: Switches to `--bg-mode skysphere` (automatically checking LiDAR enclosure), enables `--exposure-correction`, and tightens MRNF regularizers (`vis_opacity_entropy_reg=0.95`, `sky_nullspace_reg=0.03`, `depth_coherence_reg=0.06`).

```json snippet="configs/training-lidar.json" exec="config-opt" title="LiDAR profile optimization configuration (training-lidar.json)"
```

```bash check="cli" title="Train a LiDAR-anchored capture with the lidar profile"
LichtFeld-Studio --headless \
  -d ./datasets/tersus_capture \
  -o ./output/tersus_run \
  --profile lidar \
  --export ply,rad
```

To fine-tune individual LiDAR levers on top of `--profile lidar`, pass `--no-lidar-solid-field`, `--lidar-solid-opacity`, `--lidar-depth-weight`, `--lidar-depth-late-floor`, `--flat-init-ratio`, `--max-flatness-ratio`, or `--max-elongation-ratio`.

## Skysphere & Backgrounds

Select the background model with `--bg-mode` (`solidcolor`, `modulation`, `image`, `random`, or `skysphere`):

| `--bg-mode` | Behavior |
| --- | --- |
| `solidcolor` *(default)* | Constant RGB color (`--bg-color #RRGGBB` or `(R,G,B)`, default `#000000`). |
| `modulation` | Sinusoidal background modulation to discourage opaque background blobs on isolated objects. |
| `image` | Composite over a user-supplied background image (`--bg-image-path <file>`). |
| `random` | Random per-step background color (commonly combined with `--mask-mode segment`). |
| `skysphere` | Learns a smooth spherical-harmonics + directional-residual skysphere behind the scene so outdoor sky and distant horizons are not modeled by floating mid-air splats. Multi-view sky-floater voting actively carves stray splats in open sky. |

By default, `--export-sky-shell` is **enabled** when training with `--bg-mode skysphere`, exporting the learned skysphere alongside your scene as a separate `<output_stem>_skysphere` Gaussian shell. Pass `--no-export-sky-shell` to omit the sky shell from exports.

```bash check="cli" title="Train an outdoor scene with learned skysphere background"
LichtFeld-Studio --headless \
  -d ./datasets/courtyard \
  -o ./output/courtyard \
  --bg-mode skysphere \
  --export-sky-shell \
  --export ply
```

## Optics, Calibration & Appearance Correction

### Distorted Lenses: Native FastGS, `--gut`, and `--undistort`

LichtFeld Studio supports `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, `OPENCV`, `FULL_OPENCV`, `OPENCV_FISHEYE`, `RADIAL_FISHEYE`, `SIMPLE_RADIAL_FISHEYE`, and `EQUIRECTANGULAR` cameras:

- **Native FastGS** *(default)*: Fast rasterization with native distorted/fisheye camera support and angular screen-size control (`--max-screen-share`, `--screen-share-penalty`).
- **3DGUT (`--gut`)**: Ray-traced Gaussian Unscented Transform for strongly nonlinear lenses and wide-angle / fisheye projections. With MRNF + GUT, `max_screen_share` measures projected image-area coverage directly in the distorted lens.
- **Pre-training Undistortion (`--undistort`)**: Resamples each image (plus its mask, depth map, and normal map) once from full resolution into a distortion-free pinhole camera so training runs on FastGS without `--gut`. Equirectangular panoramas split into 6 pinhole faces; hemispherical fisheyes split into 5 faces; narrower fisheyes keep 1 undistorted view. Control evaluation reference space with `--eval-space distorted|undistorted`.

### Calibration Correction & Pose Refinement

- **Calibration Correction (on by default)**: Starting at step `1000` (scaled with `--steps-scaler`), LichtFeld fits a smooth per-camera image warp that absorbs sub-pixel rolling shutter, stabilization residuals, focus breathing, and tiny pose errors so disagreeing photos no longer blur geometry. Disable with `--no-calibration-correction`. Evaluation reports both plain scores and aligned scores (`psnr_aligned`, `ssim_aligned`, `lpips_aligned`).
- **Pose Optimization (`--pose-opt`)**: Refines training camera poses jointly with the splats (for multi-camera rigs from Capture/SLAM, coupled rig constraints keep inter-camera geometry coherent). Requires pinhole cameras or `--undistort` (incompatible with `--gut`). Writes `pose_refinement.tsv` and a refined COLMAP model in `cameras_refined/`.

### Exposure, PPISP, Bilateral Grid, 16-Bit & Image Preprocessing

| Feature | Flags | When to Use |
| --- | --- | --- |
| **Exposure Correction** | `--exposure-correction` *(MRNF default)* / `--no-exposure-correction` | Per-photo exposure & white-balance model combined with a local residual grid (starts at iteration 1000). Handles auto-exposure drift across captures with minimal overhead. |
| **PPISP** | `--ppisp`, `--no-ppisp-exif-exposure`, `--ppisp-controller`, `--ppisp-freeze`, `--ppisp-sidecar <file>`, `--ppisp-holdout-appearance mean|nearest` | Physically plausible per-camera ISP (exposure seeded from EXIF by default, vignetting, color/CRF). Enable `--ppisp-controller` to distill a view-dependent controller for novel views, or freeze a saved `.ppisp` sidecar across runs. |
| **Bilateral Grid** | `--bilateral-grid` | Learned 3D bilateral grid (`16×16×8`) for spatially varying lighting and tone shifts. |
| **16-Bit HDR Training** | `--use-16bit` | Loads and caches 16-bit color images losslessly (JPEG 2000 cache) instead of 8-bit; pairs cleanly with `--input-lut` on Log footage. |
| **Input Color LUT** | `--input-lut builtin:<id>|<file.cube>` | Applies GPU Log-to-Rec.709 conversion (`gopro-gplog2`, `gopro-gplog`, `sony-slog3`, `panasonic-vlog`, `dji-dlog`, `dji-dlog-m`, `apple-log`) or a 3D `.cube` LUT to training, evaluation, and GT views. |
| **Image Sharpening** | `--sharpen-amount`, `--sharpen-kernel usm|laplacian4|laplacian8`, `--sharpen-radius`, `--sharpen-threshold` | Luma-only GPU sharpening on training images (`usm` default; start at `0.25–0.5`, add `--sharpen-threshold 0.01–0.02` for noisy captures). Evaluation always scores against unsharpened originals. |
| **Determinism & Origin** | `--seed <N>`, `--centralize off|by_pointcloud|by_cameras`, `--resize_factor auto|1|2|4|8`, `--max-width <px>` | Reproducible shuffle order (`--seed 42` default) and optional scene centralization (shifts `--init` meshes by the same offset). |

## Supervision, Detail Controls, ROI & Scene Composition

### DA3 Depth & Normal Supervision

Enable depth and/or normal supervision with `--use-depth-loss` and `--use-normal-loss`. By default, LichtFeld automatically generates any missing or size-mismatched priors from full-resolution `images/` using **DA3METRIC-LARGE** (disable auto-generation with `--no-depth-auto-generate` / `--no-normal-auto-generate`, or pre-generate ahead of time with `LichtFeld-Studio preprocess`):

```bash check="cli" title="Pre-generate 16-bit DA3 priors and train with surface-consistent depth and normals"
# Optional: pre-generate 16-bit depth and normal PNGs for a dataset
LichtFeld-Studio preprocess ./datasets/statue --mode both --bit-depth 16

# Train with depth + normal priors and per-fragment surface depth
LichtFeld-Studio --headless \
  -d ./datasets/statue \
  -o ./output/statue \
  --use-depth-loss --depth-loss-mode ssi \
  --use-normal-loss --surface-depth
```

`--surface-depth` evaluates per-fragment surface depth instead of Gaussian center depth (exact ray density in GUT, first-order conjugate plane in FastGS), yielding tighter surface geometry when paired with depth/normal priors.

### Masks, Noise Infill, and Detail Losses

- **Attention Masks (`--mask-mode`)**: Choose `none`, `segment` (isolate masked subject with opacity penalty), `ignore` (skip masked pixels such as operators or moving crowds), `segment_and_ignore`, or `alpha_consistent`. Combine with `--invert-masks`, `--no-alpha-as-mask`, and static per-camera `--camera-mask`.
- **Noise Infill (`--noise-infill-mesh <mesh>`)**: Voxelizes a closed object mesh (e.g., photogrammetry or scanner mesh in dataset coordinates) and fills its interior with frozen opaque splats that randomize color after 30% of training—forcing semi-transparent shells to become solid. Noise splats do not count toward `--max-cap` and are never exported. Verify solidity with `--eval-green-infill`.
- **Thin Structures & Crisp Texture**: Tune `--thin-structure-weight` (default `0.5` in MRNF; `0.5–1.0` preserves cables, railings, and branches), `--gradient-loss-weight` (default `1.8`, active from iteration 2000 for crisp edges), and `--densify-structure-weight` (default `1.0`, prioritizes thin structures during growth).
- **Color Variance Loss (`--color-variance-weight`, `--color-variance-warmup-iters`)**: SteadySplats color-variance regularizer that makes overlapping splats agree on color, dramatically reducing noise in [stochastic viewport rendering](/docs/workflows/editor-and-viewport/#stochastic-rendering) (try `--color-variance-weight 1 --color-variance-warmup-iters 15000`; requires FastGS without `--gut`, `--enable-mip`, masks, or `--enable-sparsity`).

### Region of Interest (`--cropbox*`) & Tiled Training

![Interactive 3D bounding crop box and transform gizmo isolating a training region of interest](../assets/roi-crop-box.webp)

Train a focused region—or tile a massive scene into independent runs—using `--cropbox`, `--cropbox-rotation`, `--cropbox-loss-weight`, `--cropbox-lr-scale`, `--cropbox-growth-inside`, and `--crop`:

```bash check="cli" title="Train a rotated ROI tile and crop exports cleanly on completion"
LichtFeld-Studio --headless \
  -d ./datasets/city_block \
  -o ./output/tiles \
  --output-name tile_a \
  --cropbox=-10,-5,-10,0,5,0 \
  --cropbox-rotation=0,25,0 \
  --cropbox-loss-weight 0 \
  --crop \
  --export ply
```

> **Note:** `--crop` trims splats outside the box only when training **completes** (or on export copies). If a run is stopped early, every splat is preserved in `project.licht` so `--resume` continues seamlessly.

### Custom Initialization & Composing Existing Splats

- **`--init <file>`**: Initialize from a splat, point cloud, or triangle mesh (`.obj`, `.fbx`, `.gltf`, `.glb`, `.stl`, `.dae`, `.3ds`, or face-bearing `.ply`). Meshes are rasterized on startup via Mesh2Splat at `--init-mesh-resolution` (default `1024`, auto-lowered to respect `--max-cap`).
- **`--add-splat`, `--freeze`, `--freeze-lr-scale`, `--exclude-export`**: Append pre-trained splats into the training model before optimizer initialization. Add `--freeze` right after an `--add-splat` to lock its rows against densification and gradients (or raise `--freeze-lr-scale 0.05` so frozen context absorbs minor appearance shifts), and `--exclude-export` to keep frozen background splats out of the final PLY export:

```bash check="cli" title="Train a hero object inside a frozen pre-trained background splat"
LichtFeld-Studio --headless \
  -d ./datasets/hero_on_stage \
  -o ./output/hero \
  --add-splat ./assets/stage_bg.ply --freeze --freeze-lr-scale 0.02 --exclude-export \
  --export ply
```

### POPSpa Sparsification, Multi-Day Session Colors & Checkpoints

- **POPSpa Sparsification (`--enable-sparsity`, `--popspa-target-count`)**: Runs post-training ADMM-based pruning and photometric recovery to compress a model to an exact Gaussian count (default `256000`):

```bash check="cli" title="Train and compress to exactly 250,000 Gaussians with POPSpa"
LichtFeld-Studio --headless \
  -d ./datasets/garden \
  -o ./output/garden_sparse \
  --enable-sparsity \
  --popspa-target-count 250000 \
  --export ply,spz
```

- **Multi-Day Capture Colors (`--session-colors`)**: When dataset photos span multiple capture days, re-optimizes per-day colors with geometry frozen after the main run and writes `sessions/<day>.ply` beside the export wherever a day's appearance improves held-out views at 97.5% confidence.
- **Checkpoints, Snapshots & Evaluation**:
  - Pass `--keep-all-checkpoints` to preserve every saved checkpoint inside `project.licht` (manage later with `LichtFeld-Studio licht --checkpoints` / `--prune-checkpoints`).
  - Pass `--save-project-at-iter 7000,30000 --save-project-path ./snapshots/run.licht` to save standalone `<stem>_<iter>.licht` snapshots mid-run.
  - Pass `--eval` (or `--eval-all`), `--eval-steps`, `--eval-flip`, `--eval-mask`, `--eval-mask-report`, and `--eval-green-infill` to measure PSNR, SSIM, LPIPS, and FLIP during training, or score any saved model later with `LichtFeld-Studio eval` and `LichtFeld-Studio compare`.

For multi-dataset automation with `batch-train --manifest` and every individual CLI flag, see the [CLI Reference](/docs/reference/cli/) and [Configuration Reference](/docs/reference/configuration/).
