---
title: "Configuration & Storage Reference"
description: "Schemas and user-storage layout for LichtFeld Studio 0.5.5: optimization JSON, batch manifests, 4DGS manifests, SLAM calibration, Theme v2, plugin manifests, and preferences."
section: "reference"
order: 3
version: "0.5.5"
badge: "Schemas"
summary: "Validated v0.5.5 JSON/TOML configuration schemas and ~/.lichtfeld storage boundaries."
---

LichtFeld Studio `0.5.5` uses JSON and TOML files for reproducible training runs, multi-dataset batch queues, synchronized 4DGS captures, multi-camera SLAM calibration, Theme v2 styling, plugin packaging, and user-global preferences. Every schema below is extracted strictly from `v0.5.5` (`b496983141`).

## Optimization Config JSON (`--config`)

Pass a JSON configuration file with `LichtFeld-Studio -d <dataset> -o <output> --config <file.json>` (or load it in Python via `lf.load_config_file(path)`). Explicit CLI flags override fields loaded from `--config`.

Supported strategy presets are `mrnf` (default), `mcmc`, and `igs+`, with profile presets `sfm` and `lidar` (see [Training & Optimization](/docs/workflows/training-and-optimization/)).

```json check="config-opt"
{
  "strategy": "mrnf",
  "iterations": 30000,
  "sh_degree": 3,
  "max_cap": 5000000,
  "means_lr": 0.00016,
  "shs_lr": 0.0025,
  "opacity_lr": 0.05,
  "scaling_lr": 0.005,
  "rotation_lr": 0.001,
  "bg_mode": "solidcolor",
  "calibration_correction": true,
  "use_exposure_correction": true,
  "enable_eval": false
}
```

### Complete `v0.5.5` Optimization Key Reference (152 keys)

| Key | Type | Example Default | Description |
| --- | --- | --- | --- |
| `bg_color` | `array` | `[0.0, 0.0, 0.0]` | — |
| `bg_mode` | `string` | `"solid_color"` | Background mode (choices: `SolidColor`, `Modulation`, `Image`, `Random`, `Skysphere`) |
| `bg_modulation` | `boolean` | `false` | Enable sinusoidal background modulation |
| `bilateral_grid_W` | `integer` | `8` | Bilateral grid intensity bins |
| `bilateral_grid_X` | `integer` | `16` | Bilateral grid X resolution |
| `bilateral_grid_Y` | `integer` | `16` | Bilateral grid Y resolution |
| `bilateral_grid_lr` | `number` | `0.0020000000949949026` | Bilateral grid learning rate |
| `bounds_percentile` | `number` | `0.800000011920929` | Percentile for bounds computation (MRNF) |
| `calibration_correction` | `boolean` | `true` | Fits a small, smooth warp to every training photo that absorbs what the calibration missed (rolling shutter, stabilization, focus breathing, a slightly wrong pose), so photos that disagree by a pixel no longer blur the scene. Starts at step 1000, scaled with the step count; evaluation scores each held-out view as rendered and, in addition, after aligning the render to the photo. |
| `color_variance_warmup_iters` | `integer` | `0` | Completed training iterations before color variance starts |
| `color_variance_weight` | `number` | `0.0` | Reduces noise in stochastic rendering by aligning visible splat colors; 0 disables |
| `crop_to_cropbox` | `boolean` | `false` | With an active crop box, removes every splat outside it when training completes and leaves them out of every export. Stopping keeps every splat so the run can resume |
| `cropbox_growth_inside` | `number` | `0.0` | Share of new splats placed inside the active crop box |
| `cropbox_loss_weight` | `number` | `0.10000000149011612` | Scales pixel losses for camera rays outside the active crop box |
| `cropbox_lr_scale` | `number` | `0.10000000149011612` | Scales Adam steps and refinement signals for rejected splats; strategy noise, decay, and resets remain active |
| `dc_reg` | `number` | `0.0010000000474974513` | Keeps base colors between black and white so splats cannot cancel each other out; 0 turns it off |
| `densify_error_map` | `string` | `"ssim_cs"` | Densification error map: full SSIM or contrast-structure only (choices: `Ssim`, `SsimCs`) |
| `densify_structure_weight` | `number` | `1.0` | Gives thin lines such as cables and branches priority when new splats are added; 0 turns it off |
| `depth_auto_generate` | `boolean` | `true` | Generate missing or size-mismatched depth maps with DA3 from the full-resolution images/ folder |
| `depth_loss_mode` | `string` | `"ssi"` | Depth prior convention: ssi (auto-detect), ssi-disparity, ssi-depth, or metric |
| `depth_loss_weight` | `number` | `2.0` | Weight for depth supervision |
| `enable_eval` | `boolean` | `false` | Run evaluation at specified steps |
| `enable_save_eval_images` | `boolean` | `true` | — |
| `enable_sparsity` | `boolean` | `false` | Run POPSpa sparsification after training |
| `erank_reg` | `number` | `0.0010000000474974513` | Discourages needle-shaped splats that show up as streaks from new angles; 0 turns it off |
| `eval_all` | `boolean` | `false` | Train on every image and evaluate all of them; no image is held out |
| `eval_bit_depth` | `string` | `"auto"` | Grid the render is quantized to before evaluation metrics: auto = each reference image's own encoding (8-bit, 16-bit or float) (choices: `Auto`, `8-bit`, `16-bit`, `Float`) |
| `eval_flip` | `boolean` | `false` | Also compute FLIP per evaluated image and save its error map next to the evaluation images |
| `eval_green_infill` | `boolean` | `false` | Also score with opaque green filling the inside of a mesh, --noise-infill-mesh or else the --eval-mask mesh: a see-through surface loses score. Adds a second pass over the views, saved next to the evaluation images, and the share of the green that shows through the surface |
| `eval_mask` | `string` | `""` | Scores only part of each evaluated image (a mesh, a box, the crop box, a mask folder, a depth range, points or a splat); training is not affected |
| `eval_mask_opacity` | `number` | `0.8500000238418579` | Rendered opacity a pixel needs to count as covered by a splat mask; lower widens the mask past the outline, higher pulls it in |
| `eval_mask_report` | `string` | `""` | Pixel sets scored with the evaluation mask, comma list of mask, unmasked and inverted; the first is the headline set, whose scores go to metrics.csv, the log and this panel |
| `eval_space` | `string` | `"distorted"` | Reference images for evaluation with --undistort: distorted = the original images, with the render warped into the original lens; undistorted = the undistorted training images (choices: `Distorted`, `Undistorted`) |
| `eval_steps` | `array` | `[7000, 30000]` | — |
| `export_sky_shell` | `boolean` | `true` | Export the learned skysphere as a separate Gaussian shell |
| `exposure_correction_grid_start_iter` | `integer` | `1000` | Iteration at which the local residual grid starts training |
| `flat_init` | `boolean` | `false` | Initialize Gaussians as flat surfels aligned to point-cloud surface normals |
| `flat_init_ratio` | `number` | `0.05000000074505806` | Initial normal-to-tangent scale ratio (s_min / s_tan) when flat initialization is enabled |
| `flat_init_tangent_scale` | `number` | `1.0` | Multiplier on local kNN tangent scale during flat surfel initialization |
| `gradient_loss_weight` | `number` | `1.7999999523162842` | From iteration 2000, also matches edges and fine texture of the photos to keep the result sharp; 0 turns it off |
| `grow_fraction` | `number` | `-1.0` | Fraction of above-threshold splats to grow (MRNF) |
| `grow_until_iter` | `integer` | `27500` | Stop MRNF growth after this iteration |
| `gut` | `boolean` | `false` | Gaussian Unscented Transform |
| `headless` | `boolean` | `false` | Run without visualization |
| `image_count_scaler` | `number` | `1.0` | — |
| `image_count_scaler_total` | `number` | `1.0` | — |
| `init_extent` | `number` | `3.0` | Extent of random point cloud |
| `init_mesh_resolution` | `integer` | `1024` | Mesh2Splat raster resolution when the init file is a mesh; lowered automatically to fit the splat budget |
| `init_num_pts` | `integer` | `100000` | Number of random points to initialize |
| `init_opacity` | `number` | `0.5` | Initial opacity for new gaussians |
| `init_scaling` | `number` | `0.10000000149011612` | Initial scale for new gaussians |
| `invert_masks` | `boolean` | `false` | Swap object and background in masks |
| `iterations` | `integer` | `30000` | Maximum number of training iterations |
| `keep_all_checkpoints` | `boolean` | `false` | Keep every training checkpoint in the .licht project. By default, each new checkpoint replaces the one it supersedes; existing history is preserved. |
| `lambda_dssim` | `number` | `0.2199999988079071` | Weight for structural similarity loss |
| `late_lr_anneal` | `number` | `0.05000000074505806` | After growth ends, color and opacity learning slows to this fraction of normal speed by the last iteration, so the model does not memorize single photos; 1 turns it off |
| `lidar_depth_late_floor` | `number` | `0.0` | Post-45% C1 cosine anchor floor for measured LiDAR depth (0 disables late anchors) |
| `lidar_depth_weight` | `number` | `0.0` | Calibrated metric Huber depth loss weight for LiDAR priors (0 falls back to legacy Geman-McClure) |
| `lidar_solid_field` | `boolean` | `false` | Enable LiDAR Solid Field (analytic TSDF, 4-class foreground/sky labels, planar gap bridging) |
| `lidar_solid_opacity` | `number` | `0.0` | Band-restricted opacity completeness weight on verified LiDAR solid surfaces (0 disables) |
| `mask_mode` | `string` | `"none"` | Attention mask behavior during training (choices: `None`, `Segment`, `Ignore`, `SegmentAndIgnore`, `AlphaConsistent`) |
| `mask_opacity_penalty_power` | `number` | `2.0` | Power for opacity penalty in segment mode |
| `mask_opacity_penalty_weight` | `number` | `1.0` | Opacity penalty weight for segment mode |
| `mask_threshold` | `number` | `0.5` | Threshold for mask binarization |
| `max_cap` | `integer` | `5000000` | Maximum number of gaussians |
| `max_elongation_ratio` | `number` | `25.0` | Upper bound on s_max / s_mid enforced during training (<= 1 disables; MRNF also softly pulls s_max above 1 + 0.5*(R-1)) |
| `max_flatness_ratio` | `number` | `0.0` | Upper bound on s_min / s_mid enforced during training to keep Gaussians flat (0 disables) |
| `max_screen_share` | `number` | `0.5865110158920288` | Shrink splats that cover more than this share of the view; 0 or 1 disables |
| `means_lr` | `number` | `2.1787100195069797e-05` | Learning rate for gaussian positions |
| `means_lr_end` | `number` | `2.0000000233721948e-07` | Target end learning rate for gaussian positions |
| `means_noise_weight` | `number` | `50.0` | Exploration noise multiplier for means updates (MRNF) |
| `min_opacity` | `number` | `0.003921568859368563` | Minimum opacity for pruning |
| `mip_filter` | `boolean` | `false` | Enable mip filtering (anti-aliasing) |
| `morton_reorder_interval` | `integer` | `5000` | Reorder Gaussians by 3D Morton code every N iterations (0 disables) |
| `noise_infill_mesh` | `string` | `""` | Closed mesh whose interior opaque noise Gaussians fill during training, re-coloured every step, so transparent surfaces become opaque (noise guided splatting); left out of exports |
| `normal_auto_generate` | `boolean` | `true` | Generate missing or size-mismatched maps with DA3 from the full-resolution images/ folder so they work at every training resolution |
| `normal_consistency_weight` | `number` | `0.0010000000474974513` | Weight for depth-normal consistency |
| `normal_end_fraction` | `number` | `1.0` | Fraction of total iterations at which normal supervision stops; 1.0 keeps it on until the end |
| `normal_flatten_weight` | `number` | `0.0` | Min-axis scale flattening weight while normal supervision is active |
| `normal_loss_space` | `string` | `"auto"` | Normal prior coordinate space: auto, camera-opencv, camera-opengl, or world (choices: `Auto`, `Camera (OpenCV)`, `Camera (OpenGL)`, `World`) |
| `normal_loss_weight` | `number` | `0.004999999888241291` | Weight for prior normal supervision |
| `normal_prior_depth_weight` | `number` | `-1.0` | Weight for depth-derived normal prior loss (-1 auto: 0 when metric Huber LiDAR depth is active, else normal_loss_weight; 0 disables) |
| `normal_start_fraction` | `number` | `0.07999999821186066` | Fraction of total iterations at which normal supervision starts |
| `opacity_decay` | `number` | `0.004000000189989805` | Opacity decay rate per refine (MRNF) |
| `opacity_decay_rendered_only` | `boolean` | `true` | Fades the opacity only of splats drawn since the last refinement, so splats out of view are not lost; no effect with GUT |
| `opacity_lr` | `number` | `0.02500000037252903` | Learning rate for opacity |
| `opacity_reg` | `number` | `0.0` | Opacity regularization weight |
| `popspa_erank_epsilon` | `number` | `1.0000000116860974e-07` | Positive numerical epsilon for effective-rank normalization. |
| `popspa_erank_weight` | `number` | `0.009999999776482582` | Weight of the effective-rank shape regularizer. |
| `popspa_first_prune_count` | `integer` | `0` | Intermediate Gaussian count; zero chooses the geometric-mean budget automatically. |
| `popspa_means_lr` | `number` | `1.6000000186977559e-06` | Position learning rate for POPSpa optimization. |
| `popspa_opacities_lr` | `number` | `0.05000000074505806` | Opacity learning rate for POPSpa optimization. |
| `popspa_projection_interval` | `integer` | `50` | Number of sparse steps between projection and dual updates. |
| `popspa_quaternions_lr` | `number` | `0.0010000000474974513` | Quaternion learning rate for POPSpa optimization. |
| `popspa_refine_steps` | `integer` | `5000` | Photometric recovery steps after the final prune. |
| `popspa_rho` | `number` | `0.0005000000237487257` | GaussianSpa penalty coefficient. |
| `popspa_scales_lr` | `number` | `0.004999999888241291` | Scale learning rate for POPSpa optimization. |
| `popspa_seed` | `integer` | `42` | Random seed for POPSpa optimization. |
| `popspa_sh0_lr` | `number` | `0.0024999999441206455` | Degree-zero spherical-harmonic learning rate. |
| `popspa_shn_lr` | `number` | `0.0001250000059371814` | Higher-degree spherical-harmonic learning rate. |
| `popspa_sparsify_steps` | `integer` | `5000` | GaussianSpa and shape optimization steps after the first prune. |
| `popspa_ssim_weight` | `number` | `0.20000000298023224` | SSIM fraction in the POPSpa photometric loss; the remainder uses L1. |
| `popspa_target_count` | `integer` | `256000` | Exact final Gaussian count. |
| `popspa_thin_scale_weight` | `number` | `1.0` | Weight of the thin-scale shape regularizer. |
| `pose_opt` | `boolean` | `false` | Refine the training camera poses during training; the refined poses replace the cameras' own |
| `ppisp_controller_activation_step` | `integer` | `-1` | Iteration to start controller distillation (negative = final 5000 planned steps) |
| `ppisp_controller_lr` | `number` | `0.0020000000949949026` | Learning rate for PPISP controller |
| `ppisp_exposure_from_exif` | `boolean` | `true` | Seed per-frame PPISP exposure from image EXIF |
| `ppisp_freeze_from_sidecar` | `boolean` | `false` | Load PPISP weights from a sidecar and freeze PPISP learning during training |
| `ppisp_freeze_gaussians_on_distill` | `boolean` | `true` | Freeze Gaussians during controller distillation |
| `ppisp_holdout_appearance` | `string` | `"nearest"` | Nearest uses bracketing training photos from the same camera and capture day, or photo folder for undated photos. Complete EXIF exposure tags can refine its exposure (choices: `Mean`, `Nearest`) |
| `ppisp_lr` | `number` | `0.0020000000949949026` | Learning rate for PPISP parameters |
| `ppisp_reg_weight` | `number` | `0.0010000000474974513` | Regularization weight for PPISP parameters |
| `ppisp_sidecar_path` | `string` | `""` | — |
| `ppisp_use_controller` | `boolean` | `false` | Enable PPISP controller for novel view synthesis |
| `ppisp_warmup_steps` | `integer` | `500` | Steps before PPISP training starts |
| `prune_opacity` | `number` | `0.004999999888241291` | Opacity threshold for pruning |
| `random` | `boolean` | `false` | Use random initialization instead of SfM |
| `ray_depth_lr` | `number` | `0.009999999776482582` | Lets splats far from the cameras slide along the viewing ray to the depth the views agree on, growing in proportion; largest step as a fraction of the distance, decays with the position LR; 0 turns it off |
| `refine_every` | `integer` | `163` | Interval for adaptive density control |
| `reset_every` | `integer` | `3000` | Iteration interval for opacity reset |
| `rotation_lr` | `number` | `0.001500000013038516` | Learning rate for rotations |
| `save_steps` | `array` | `[7000, 30000]` | — |
| `scale_decay` | `number` | `0.0020000000949949026` | Scale decay rate per refine (MRNF) |
| `scale_reg` | `number` | `0.009999999776482582` | Scale regularization weight |
| `scale_reg_decay_power` | `number` | `0.4000000059604645` | How fast the scale penalty fades to zero over training; higher starts stronger and fades faster, negative keeps it constant |
| `scaling_lr` | `number` | `0.008280159905552864` | Learning rate for gaussian scales |
| `scaling_lr_end` | `number` | `0.004999999888241291` | Target end learning rate for gaussian scales |
| `screen_share_penalty` | `number` | `0.8470849990844727` | Soft hinge weight on log-scale for splats over the screen-share cap |
| `session_colors` | `boolean` | `false` | When the photos span two or more capture days, train each day's colors again after the run on that day's photos with the geometry fixed, and write sessions/<day>.ply beside the export where the day beats the main model on its held-out photos at 97.5 % confidence. |
| `sh_degree` | `integer` | `3` | Spherical harmonics degree (0-3) |
| `sh_degree_interval` | `integer` | `1` | Iterations between SH degree increases |
| `sh_rest_reg` | `number` | `0.375` | Keeps the angle-dependent part of each color small so splats cannot fake detail by changing color with the view; 0 turns it off |
| `shs_lr` | `number` | `-1.0` | Learning rate for spherical harmonics |
| `start_refine` | `integer` | `0` | Iteration to start refinement |
| `steps_scaler` | `number` | `1.0` | Scale training step counts |
| `stop_refine` | `integer` | `28500` | Iteration to stop refinement |
| `strategy` | `string` | `"mrnf"` | Optimization strategy: mcmc, mrnf, or igs+ |
| `surface_consistent_depth` | `boolean` | `false` | Evaluate per-fragment surface depth instead of Gaussian center depth (exact ray density in GUT, first-order conjugate plane in FastGS) |
| `thin_structure_weight` | `number` | `0.5` | Makes errors on thin lines such as cables and branches count more so they are not blurred away; 0 turns it off, 0.5 to 1 works well |
| `training_profile` | `string` | `"sfm"` | Training preset profile: sfm or lidar (aliases: default, standard, lidar-flat, tersus) |
| `tv_loss_weight` | `number` | `10.0` | Total variation loss weight |
| `undistort` | `boolean` | `false` | Remove lens distortion before training: each image and its mask, depth and normal map are resampled once from full resolution into a distortion-free pinhole camera, which training then uses. Alternative to --gut for distorted or non-pinhole cameras |
| `use_alpha_as_mask` | `boolean` | `true` | Use alpha channel from RGBA images as mask source |
| `use_bilateral_grid` | `boolean` | `false` | Enable bilateral grid color correction |
| `use_depth_loss` | `boolean` | `false` | Use dataset depth maps for depth supervision |
| `use_edge_map` | `boolean` | `true` | Weight MRNF refine signal by Canny edge map on GT images |
| `use_error_map` | `boolean` | `true` | Weight MRNF refine signal by per-pixel SSIM error map |
| `use_exposure_correction` | `boolean` | `true` | Combine a per-photo exposure/white-balance model with a local residual grid |
| `use_lidar_priors` | `boolean` | `false` | Project the seed LiDAR surfel cloud on GPU into each camera for metric depth and normal supervision |
| `use_normal_loss` | `boolean` | `false` | Use dataset normal maps for normal supervision |
| `use_ppisp` | `boolean` | `false` | Enable per-camera physically plausible image signal processing |

## Batch Training Manifest (`batch-train --manifest`)

`LichtFeld-Studio batch-train --manifest <file.json>` accepts either a JSON object (with shared defaults and a `jobs` array) or a bare JSON array of job objects. Relative paths inside the manifest resolve relative to the manifest's directory.

- **Allowed top-level keys:** `args`, `jobs`, `output_dir`, `summary_file`, `report_file`, `continue_on_failure`, `recursive`, `dry_run`, `timeout_minutes`
- **Allowed job keys:** `dataset`, `name`, `output`, `config`, `args` (`dataset` is required; pass per-job training flags in `args`)

```json snippet="configs/batch-manifest.json" exec="config-batch" title="Validated v0.5.5 batch-train manifest"
```

Preview any manifest before committing GPU time with `--dry-run` (see [`batch-train`](/docs/reference/cli/#batch-train)).

## Temporal 4DGS Capture Manifests (`--temporal`)

Headless 4DGS training (`LichtFeld-Studio --headless --temporal -d <manifest> -o <out>`) accepts two JSON manifest layouts (see [Temporal 4DGS](/docs/workflows/temporal-4dgs/)):

1. **`sequence.json`** — `frames` array with at least two entries whose `frame` (integer) and `seconds` (number) values strictly increase together. Every entry uses either `dataset` (exported per-frame dataset folder) or `capture` + consecutive zero-based `ordinal` (capture folder containing a `dataset/` subdirectory).
2. **`frame_timestamps.json`** (synchronized COLMAP capture next to `sparse/`) — requires nonnegative integer `logical_origin_timestamp_ns` and a `cameras` object mapping at least two camera folder names to identical sorted `timestamp_ns` integer arrays (at least two timestamps each).

```json check="config-temporal"
{
  "frames": [
    { "frame": 0, "seconds": 0.0, "dataset": "frame_0000" },
    { "frame": 1, "seconds": 0.04, "dataset": "frame_0001" },
    { "frame": 2, "seconds": 0.08, "dataset": "frame_0002" }
  ]
}
```

## SLAM Camera & Rig Calibration JSON (`--slam-calibration`)

Use `--slam-calibration <file.json>` with `--slam` to supply known intrinsics for a single camera or calibrated intrinsics and extrinsics for an N-camera rigid rig (see [Capture & Native GPU SLAM](/docs/workflows/capture-and-slam/)).

- **Supported `projection_model` values:** `PINHOLE`, `OPENCV`, `OPENCV_FISHEYE` (default `PINHOLE` if omitted).
- **Required per-camera keys:** `width`, `height`, `fx`, `fy`, `cx`, `cy`.
- **Optional distortion keys:** `k1`–`k4`, `p1`, `p2`, or `distortion_coefficients_k1_k2_k3_k4` (4-element array for `OPENCV_FISHEYE`).
- **Multi-camera rig wrapper:** `cameras` (or `sensors`) array of camera objects with optional `name`, `video_stream_index`, `active`, and extrinsics via `T_sensor_from_rig` (4×4 or 16-element row-major), `T_rig_from_sensor`, `R_sr` (3×3 or 9-element) + `t_sr` (3-element), or `sensor_origin_in_rig` (3-element).

```json check="config-slam"
{
  "cameras": [
    {
      "name": "front",
      "video_stream_index": 0,
      "active": true,
      "projection_model": "OPENCV_FISHEYE",
      "width": 1920,
      "height": 1920,
      "fx": 610.0,
      "fy": 610.0,
      "cx": 960.0,
      "cy": 960.0,
      "distortion_coefficients_k1_k2_k3_k4": [-0.01, 0.002, 0.0, 0.0],
      "T_sensor_from_rig": [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
      ]
    },
    {
      "name": "rear",
      "video_stream_index": 1,
      "active": true,
      "projection_model": "OPENCV_FISHEYE",
      "width": 1920,
      "height": 1920,
      "fx": 610.0,
      "fy": 610.0,
      "cx": 960.0,
      "cy": 960.0,
      "distortion_coefficients_k1_k2_k3_k4": [-0.01, 0.002, 0.0, 0.0],
      "T_sensor_from_rig": [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, -0.04],
        [0.0, 0.0, 0.0, 1.0]
      ]
    }
  ]
}
```

## Theme v2 JSON Schema

Theme v2 family files group `dark` and/or `light` variants under one `schema_version: 2` family document. Colors use `[r, g, b, a]` arrays in `[0.0, 1.0]`, and properties placed under `shared` are applied before variant-specific overrides. Keys starting with `_` are human-readable metadata ignored by the loader.

```json check="config-theme"
{
  "schema_version": 2,
  "id": "studio_slate",
  "name": "Studio Slate",
  "shared": {
    "sizes": {
      "window_rounding": 8.0,
      "frame_rounding": 5.0
    }
  },
  "variants": {
    "dark": {
      "id": "studio_slate_dark",
      "name": "Dark",
      "fallback": "dark",
      "palette": {
        "background": [0.08, 0.09, 0.11, 1.0],
        "surface": [0.13, 0.14, 0.17, 1.0],
        "text": [0.96, 0.97, 0.99, 1.0]
      }
    },
    "light": {
      "id": "studio_slate_light",
      "name": "Light",
      "fallback": "light"
    }
  }
}
```

### Theme v2 Style Sections

| Section | Runtime Properties |
| --- | --- |
| `button` | `tint_active` (number), `tint_hover` (number), `tint_normal` (number) |
| `context_menu` | `header_active_alpha` (number), `header_alpha` (number), `header_hover_alpha` (number), `item_spacing` (array), `padding` (array), `rounding` (number) |
| `fonts` | `base_size` (number), `bold_path` (string), `heading_size` (number), `large_size` (number), `regular_path` (string), `section_size` (number), `small_size` (number) |
| `gradients` | `histogram_fill` (object), `histogram_header` (object), `histogram_selection` (object), `panel_body` (object), `progress` (object), `scrubber_fill` (object), `scrubber_track` (object), `section_header` (object), `section_header_hover` (object), `window_body` (object), `window_title` (object) |
| `menu` | `active_alpha` (number), `bg_lighten` (number), `border_alpha` (number), `bottom_border_darken` (number), `frame_padding` (array), `hover_lighten` (number), `item_spacing` (array), `popup_border_size` (number), `popup_lighten` (number), `popup_padding` (array), `popup_rounding` (number) |
| `overlay` | `background` (array), `border` (array), `highlight` (array), `icon` (array), `selection` (array), `text` (array), `text_dim` (array) |
| `palette` | `background` (array), `border` (array), `error` (array), `info` (array), `primary` (array), `primary_dim` (array), `row_even` (array), `row_odd` (array), `secondary` (array), `success` (array), `surface` (array), `surface_bright` (array), `text` (array), `text_dim` (array), `warning` (array) |
| `shadows` | `alpha` (number), `blur` (number), `enabled` (boolean), `offset` (array) |
| `sizes` | `border_size` (number), `child_border_size` (number), `frame_padding` (array), `frame_rounding` (number), `grab_min_size` (number), `grab_rounding` (number), `indent_spacing` (number), `item_inner_spacing` (array), `item_spacing` (array), `popup_border_size` (number), `popup_rounding` (number), `scrollbar_rounding` (number), `scrollbar_size` (number), `tab_rounding` (number), `toolbar_button_size` (number), `toolbar_padding` (number), `toolbar_spacing` (number), `window_padding` (array), `window_rounding` (number) |
| `viewport` | `border_alpha` (number), `border_darken` (number), `border_size` (number), `corner_radius` (number) |
| `vignette` | `enabled` (boolean), `intensity` (number), `radius` (number), `softness` (number) |

## Plugin Manifest (`pyproject.toml`)

Every plugin installed under `~/.lichtfeld/plugins/<name>/` requires a `pyproject.toml` with `[project]` (`name`, `version`, `description`) and `[tool.lichtfeld]` (`hot_reload`, `plugin_api`, `lichtfeld_version`, `required_features`), plus `__init__.py` defining `on_load()` and `on_unload()`.

- **v0.5.5 host version:** `0.5.5` (`plugin_api` host version `1.0`)
- **Supported `required_features` tokens:** `capabilities.v1`, `menus.v1`, `operators.v1`, `panels.v1`, `settings.v1`, `signals.v1`

```toml check="plugin-toml"
[project]
name = "my_studio_plugin"
version = "0.1.0"
description = "Custom panel and operator plugin for LichtFeld Studio 0.5.5"
dependencies = []

[tool.lichtfeld]
hot_reload = true
auto_start = false
entry_point = "__init__"
plugin_api = ">=1,<2"
lichtfeld_version = ">=0.5.5"
required_features = ["panels.v1", "operators.v1"]
```

See the [Plugin Developer Guide](/docs/guide/) for complete multi-file plugin packages.

## User Preferences & Storage Layout

LichtFeld Studio separates **user-global preferences** (stored under the user root) from **project workspace state** (stored inside each `.licht` project's `GUIL` chapter). Opening a `.licht` project restores its panel layout and docks, but never alters desktop window placement, application theme, language, or MCP server settings.

### Storage Roots

| Mode | Config | Durable Data | Cache | Logs |
| --- | --- | --- | --- | --- |
| **Linux (default)** | `~/.lichtfeld/config` | `~/.lichtfeld/data` | `~/.lichtfeld/cache` | `~/.lichtfeld/logs` |
| **Windows (default)** | `%USERPROFILE%/.lichtfeld/config` | `%USERPROFILE%/.lichtfeld/data` | `%USERPROFILE%/.lichtfeld/cache` | `%USERPROFILE%/.lichtfeld/logs` |
| **`LFS_HOME=<root>`** | `<root>/config` | `<root>/data` | `<root>/cache` | `<root>/logs` |
| **Portable build** | `<exe_dir>/.lichtfeld/config` | `<exe_dir>/.lichtfeld/data` | `<exe_dir>/.lichtfeld/cache` | `<exe_dir>/.lichtfeld/logs` |

### Unified Root Tree

```text
~/.lichtfeld/
├── config/
│   ├── preferences.json         # Theme (family:mode), language, MCP, project_location, viewport styles
│   ├── ui_preferences.json      # User-global HUD and UI preferences
│   ├── window.json              # Desktop window rectangle and maximized state (never fullscreen)
│   ├── project_lifecycle.json   # Autosave and reopen-last settings
│   └── keymaps/                 # Custom input bindings
├── data/
│   ├── asset_library/           # Asset Manager catalog (library.json + rolling library.json.bak)
│   ├── backups/                 # Recovery backups written by licht compactions and resets
│   └── presets/                 # Saved user presets
├── cache/                       # Pipeline and thumbnail caches
├── logs/
│   ├── lichtfeld.log            # Application log
│   └── mcp/                     # Opt-in per-session MCP JSONL request logs (metadata only)
├── onnx/                        # Managed native .lfw weights (SAM 2.1, DA3, AnyCalib, LPIPS, LLMDet; always OS home)
├── plugins/                     # User plugins (<name>/pyproject.toml)
├── projects/                    # Default Project Location and Asset Manager folder
├── tmp/                         # Untitled session crash/autosave .licht files
└── venv/                        # Shared plugin environment metadata
```

### Reset & Recovery Flags

| Flag | Effect |
| --- | --- |
| `--safe-mode` | Disables user plugins, automatic persistence, and the MCP listener for one launch without modifying saved config files. |
| `--reset-preferences` | Backs up `config/preferences.json` and restores built-in defaults. |
| `--reset-layout` | Backs up and clears user-global HUD/UI-layout preferences and floating window rectangles. |
| `--reset-all-settings` | Combines preference and layout resets and also resets `config/window.json` and `config/project_lifecycle.json`. |

All config, keymap, window, and Asset Manager catalog writes use same-directory atomic replacement so crashes never leave half-written JSON files. Managed `.lfw` model archives (SAM 2.1, DA3 Metric Large, AnyCalib ViT-L, LPIPS, LLMDet Tiny) are SHA-256 verified and stored in `~/.lichtfeld/onnx` (independent of `LFS_HOME` and untouched by settings resets).
