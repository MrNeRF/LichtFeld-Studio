---
title: "CLI Reference"
description: "Complete command-line reference for LichtFeld Studio 0.5.5: all 187 top-level flags, 10 subcommands, headless modes, and live-verified shell examples."
section: "reference"
order: 1
version: "0.5.5"
badge: "Complete Reference"
summary: "All top-level modes, 187 flags, and 10 subcommands grounded strictly in LichtFeld Studio v0.5.5."
---

LichtFeld Studio `0.5.5` ships a single native binary (`LichtFeld-Studio` on Linux/Windows) that supports interactive GUI launches, headless training, native GPU SLAM, 4DGS temporal training, camera-path video rendering, embedded Python script execution, and 10 specialized subcommands.

Every flag and subcommand on this page is extracted directly from `v0.5.5` (`b496983141`) and continuously checked by Tier 1 and Tier 2 verification.

## Top-Level Execution Modes

| Mode | Invocation | Behavior |
| --- | --- | --- |
| **Interactive GUI** | `LichtFeld-Studio` | Opens the desktop workstation with the embedded MCP server enabled (default port `45677`). |
| **Viewer** | `LichtFeld-Studio -v <path>` | Opens a single `.licht` project, splat file (`.ply`, `.sog`, `.ssog`, `.spz`, `.rad`, `.usd*`), mesh (`.obj`, `.fbx`, `.gltf`, `.glb`, `.stl`), or a directory containing supported files. Passing a bare existing file path as the first argument behaves identically to `-v`. |
| **Interactive / Headless Training** | `LichtFeld-Studio [--headless] -d <data> -o <out>` | Loads a COLMAP/Blender/OPF dataset or untrained `.licht` project and trains with `mrnf` (default), `mcmc`, or `igs+`. Add `--train` to start immediately in GUI mode, or `--headless` to run without a window. |
| **Resume Training** | `LichtFeld-Studio [--headless] --resume <file>` | Continues training from a `.licht` project or `.resume` checkpoint. |
| **Headless Native GPU SLAM** | `LichtFeld-Studio --slam -d <capture> -o <colmap_out>` | Runs GPU SLAM on video (`.mp4`, `.mov`, `.insv`, `.osv`), multi-camera rigs, `.mcap`, or image folders and exports a COLMAP dataset without launching 3DGS training. See [Capture & Native GPU SLAM](/docs/workflows/capture-and-slam/). |
| **Headless Temporal 4DGS** | `LichtFeld-Studio --headless --temporal -d <manifest> -o <out>` | Trains dynamic 4D splats from a synchronized `sequence.json` or `frame_timestamps.json` capture manifest. See [Temporal 4DGS](/docs/workflows/temporal-4dgs/). |
| **Camera-Path Video Render** | `LichtFeld-Studio --render-camera-path <path.json> --render-load <scene> --render-output <out.mp4>` | Renders a JSON keyframe camera trajectory headlessly to MP4 without creating a GUI window. |
| **Embedded Python Script** | `LichtFeld-Studio --headless --python-script <script.py>` | Executes trusted local Python scripts using the bundled Python 3.12 runtime and `lichtfeld` module without initializing a GUI window, dataset, training loop, or user plugins. See [Scripting & Tensors](/docs/python/scripting-and-tensors/). |
| **GUI + MCP Port Override** | `LichtFeld-Studio --mcp-port 45678` | Isolates the embedded HTTP MCP listener on a custom port for that GUI launch only (rejected in `--headless` mode). See [MCP Server Reference](/docs/reference/mcp/). |
| **Recovery & Debugging** | `LichtFeld-Studio --safe-mode` / `--debug-python` | Starts with user plugins, persistence, and MCP disabled (`--safe-mode`), or attaches a `debugpy` listener on port `5678` (`--debug-python`). |

```bash check="cli"
# Inspect version (pass --version / -V standalone)
LichtFeld-Studio --version

# Launch viewer on a single splat file or project
LichtFeld-Studio -v scene.licht

# Headless MRNF training with LiDAR profile and PLY + SPZ exports
LichtFeld-Studio --headless -d ./lidar_scene -o ./output --profile lidar --export ply,spz

# Headless GPU SLAM with built-in DJI D-Log M conversion and rig calibration
LichtFeld-Studio --slam -d ./rig_videos -o ./colmap_out --slam-color builtin:dji-dlog-m --slam-calibration ./rig.json

# Headless 4DGS temporal training from a capture manifest
LichtFeld-Studio --headless --temporal --strategy mrnf -d ./capture/sequence.json -o ./temporal_out --iter 8000

# Headless camera-path MP4 render
LichtFeld-Studio --render-camera-path path.json --render-load model.ply --render-output flythrough.mp4 --render-width 1920 --render-height 1080

# Script-only headless Python execution (no GUI, no dataset)
LichtFeld-Studio --headless --python-script ./inspect_splat.py
```

## Environment Variables

| Variable | Purpose |
| --- | --- |
| `LFS_LOG_LEVEL` | Default log level (`trace`, `debug`, `info`, `perf`, `warn`, `error`, `critical`, `off`). Overridden by `--log-level`, `--verbose`, or `-q`. |
| `LFS_HOME` | Overrides the unified user root directory (default `~/.lichtfeld` on Linux, `%USERPROFILE%/.lichtfeld` on Windows). See [Configuration & Storage Reference](/docs/reference/configuration/). |
| `LFS_SAFE_MODE` | Set to `1` to enforce safe mode (no user plugins, no automatic settings persistence, MCP listener disabled). |
| `LFS_NATIVE_FLOATING_WINDOWS` | Set to `0` to disable experimental external floating panels for a single run. |

## Top-Level Flags (All 187 Flags / 189 Aliases)

### Mode selection

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `-h`, `--help` | flag | Display help menu |
| `-V`, `--version` | flag | Display version information |
| `-v`, `--view` | `<path>` | View file(s). Supports projects (.licht), splat (.ply, .sog, .ssog, .spz, .rad, .usd, .usda, .usdc, .usdz) and mesh (.obj, .fbx, .gltf, .glb, .stl) formats. If directory, loads all. |
| `--resume` | `<checkpoint>` | Resume training from a .resume checkpoint or .licht project |
| `--render-camera-path` | `<path>` | Render a JSON camera-keyframe path to video, headless (no GUI/window). Requires --render-load and --render-output; see RENDER PATH options. |
| `--slam` | flag | Run headless SLAM pose estimation and export a COLMAP dataset to --output-path without 3DGS training |
| `--slam-fps` | `<fps>` (float) | SLAM processing frame rate in Hz (1..60, default 30) |
| `--slam-no-dense` | flag | Skip learned dense depth during headless --slam (sparse tracking and trajectory only) |
| `--slam-packed-fisheye` | `<layout>` — `side-by-side`, `top-bottom` | Treat input video as packed dual circular fisheye ('side-by-side' or 'top-bottom') during --slam |
| `--slam-reverse-packed-lenses` | flag | Swap front/back lens order for --slam-packed-fisheye |
| `--slam-equirectangular` | flag | Treat input video as 360 equirectangular panorama during --slam (even without spherical container metadata) |
| `--slam-color` | `<transform>` | Input color conversion for --slam: auto, original (default), hdr_to_sdr, builtin:<id> (gopro-gplog2, gopro-gplog, sony-slog3, panasonic-vlog, dji-dlog, dji-dlog-m, apple-log), or the path of a 3D .cube LUT |
| `--slam-calibration` | `<path>` | Calibration JSON for the SLAM capture: single camera or multi-camera rig (matched by camera "name" or clip order) |
| `--slam-floorplan` | `<path>` | Optional 2D floorplan PNG for metric localization during --slam |
| `--slam-floorplan-resolution` | `<m/px>` (float) | Floorplan resolution in meters per pixel (default 0.01) |
| `--slam-frame-select` | flag | Enable sharp-only |
| `--slam-min-sharpness` | `<ratio>` (float) | Minimum sharpness ratio vs median (0.0..1.5, default 0.80) for --slam-frame-select |
| `--slam-max-overlap` | `<pct>` (float) | Maximum spatial-angular overlap % (0..100, default 70) for --slam-frame-select |
| `--slam-max-frames` | `<count>` (int) | Maximum proposed keyframes (0 = auto) for --slam-frame-select |
| `--slam-export-fps` | `<fps>` (float) | Target extraction frame rate in fps (0.1..30, 0 = auto) for --slam-frame-select |

### Training paths & exports

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `-d`, `--data-path` | `<data_path>` | Path to training data (dataset folder or untrained .licht) or a SLAM capture (.mp4, .mov, .insv, .osv, .mcap, or capture/image folder) |
| `--temporal` | flag | Train headless 4D splats from a capture manifest passed to --data-path. |
| `-o`, `--output-path` | `<output_path>` | Directory for the project file and --export files |
| `--output-name` | `<output_name>` | Name of the project file and --export files (default project.licht and splat_ITER) |
| `--config` | `<config_file>` | LichtFeldStudio config file (json) |
| `--init` | `<path>` | Initialize from a splat, point cloud or mesh file; a mesh must be in the dataset's coordinates and is converted to splats when training starts |
| `--add-splat` | `<path>` (repeatable) | Append trained splat file(s) to the training model before optimizer initialization |
| `--freeze` | flag | Freeze the immediately preceding --add-splat rows from optimizer gradients and densification |
| `--freeze-lr-scale` | `<scale>` (float) | Learning-rate scale for frozen splats (0 = fully frozen, default; try 0.01-0.1 to let frozen splats absorb small appearance mismatch) |
| `--exclude-export` | flag | Exclude frozen --add-splat rows from PLY exports |
| `--no-provenance` | flag | Strip identifying metadata (export id, timestamps, training info) from outputs; a minimal build stamp is always embedded |
| `--export` | `<formats>` — `ply`, `sog`, `ssog`, `spz`, `usd`, `usda`, `usdc`, `html`, `rad` | Also export the final trained splat next to project.licht: comma-separated ply, sog, ssog, spz, usd, usda, usdc, html, rad |
| `--import-cameras` | `<path>` | Import COLMAP cameras from sparse folder (no images required) |
| `--sog-iterations` | `<iterations>` (int) | SOG k-means iterations (default: 10) |
| `--lod-levels` | `<value>` (int) | LOD levels including finest [1-8] (default: 4) |
| `--lod-chunk-count` | `<value>` (int) | Target unit size in K gaussians (default: 512) |
| `--lod-chunk-min` | `<value>` (int) | Minimum extent split size in K gaussians (default: 8) |
| `--lod-ratio` | `<value>` (float) | LOD keep ratio (default: 0.5) |
| `--lod-chunk-extent` | `<value>` (float) | Leaf extent in world units (default: 16) |

### Headless camera-path rendering

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--render-load` | `<path>` | Trained scene to render (.ply/.sog/.ssog/.spz or .resume checkpoint) |
| `--render-output` | `<path>` | Output video file (.mp4) |
| `--render-width` | `<width>` (int) | Output width (default 1920) |
| `--render-height` | `<height>` (int) | Output height (default 1080) |
| `--render-fps` | `<fps>` (int) | Output framerate (default 30) |
| `--render-crf` | `<crf>` (int) | Video quality, lower=better (default 18) |

### Training parameters

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `-i`, `--iter` | `<iterations>` (int) | Maximum number of training iterations; cannot be combined with --steps-scaler |
| `--strategy` | `<strategy>` — `mrnf`, `mcmc`, `igs+`, `mnrf`, `lfs` | Optimization strategy: mcmc, mrnf, or igs+; legacy aliases: mnrf, lfs |
| `--sh-degree` | `<sh_degree>` (int) | Spherical harmonics degree (0-3) |
| `--sh-degree-interval` | `<sh_degree_interval>` (int) | Iterations between SH degree increases |
| `--morton-reorder-interval` | `<morton_reorder_interval>` (int) | Reorder Gaussians by 3D Morton code every N iterations (0 disables) |
| `--max-cap` | `<max_cap>` (int) | Maximum number of gaussians |
| `--min-opacity` | `<min_opacity>` (float) | Minimum opacity for pruning |
| `--cropbox` | `<x0,y0,z0,x1,y1,z1>` | Train with a region of interest: an enabled crop box on the training model with that minimum and maximum corner in the dataset's coordinates, set up when a headless run starts a fresh model. --cropbox-rotation turns it, --cropbox-loss-weight 0 ignores every pixel outside it and --crop keeps only the splats inside it |
| `--cropbox-rotation` | `<rx,ry,rz>` | Turn the --cropbox box about its centre, keeping its size, by rx, ry and rz degrees about the dataset's X, Y and Z axes, the frame of the --cropbox corners: the rotation Rx(rx)*Ry(ry)*Rz(rz), turning the box about Z first, then Y, then X. Without it the box stays axis-aligned. The GUI transform panel shows the box in the viewer's axes, with Y and Z flipped, so its Rotation fields show the same turn as rx |
| `--crop` | flag | With an active crop box, removes every splat outside it when training completes and leaves them out of every export. Stopping keeps every splat so the run can resume |
| `--cropbox-lr-scale` | `<scale>` (float) | Scales Adam steps and refinement signals for rejected splats; strategy noise, decay, and resets remain active |
| `--cropbox-loss-weight` | `<weight>` (float) | Scales pixel losses for camera rays outside the active crop box |
| `--cropbox-growth-inside` | `<share>` (float) | Share of new splats placed inside the active crop box |
| `--thin-structure-weight` | `<weight>` (float) | Makes errors on thin lines such as cables and branches count more so they are not blurred away; 0 turns it off, 0.5 to 1 works well |
| `--late-lr-anneal` | `<fraction>` (float) | After growth ends, color and opacity learning slows to this fraction of normal speed by the last iteration, so the model does not memorize single photos; 1 turns it off |
| `--gradient-loss-weight` | `<weight>` (float) | From iteration 2000, also matches edges and fine texture of the photos to keep the result sharp; 0 turns it off |
| `--densify-structure-weight` | `<weight>` (float) | Gives thin lines such as cables and branches priority when new splats are added; 0 turns it off |
| `--color-variance-weight` | `<weight>` (float) | Reduces noise in stochastic rendering by aligning visible splat colors; 0 disables |
| `--color-variance-warmup-iters` | `<iterations>` (int) | Completed training iterations before color variance starts |
| `--opacity-decay-rendered-only` | flag | Fades the opacity only of splats drawn since the last refinement, so splats out of view are not lost; no effect with GUT |
| `--no-opacity-decay-rendered-only` | flag | Disable: Fades the opacity only of splats drawn since the last refinement, so splats out of view are not lost; no effect with GUT |
| `--steps-scaler` | `<steps_scaler>` (float) | Scale training step counts; cannot be combined with --iter |
| `--pose-opt` | flag | Refine the training camera poses during training; the refined poses replace the cameras' own |
| `--no-calibration-correction` | flag | Disable: Fits a small, smooth warp to every training photo that absorbs what the calibration missed (rolling shutter, stabilization, focus breathing, a slightly wrong pose), so photos that disagree by a pixel no longer blur the scene. Starts at step 1000, scaled with the step count; evaluation scores each held-out view as rendered and, in addition, after aligning the render to the photo. |
| `--no-error-map` | flag | Disable: Weight MRNF refine signal by per-pixel SSIM error map |
| `--densify-error-map` | `<densify_error_map>` — `Ssim`, `SsimCs` | Densification error map: full SSIM or contrast-structure only; values: ssim, ssim_cs |
| `--max-screen-share` | `<max_screen_share>` (float) | Shrink splats that cover more than this share of the view; 0 or 1 disables |
| `--screen-share-penalty` | `<screen_share_penalty>` (float) | Soft hinge weight on log-scale for splats over the screen-share cap |
| `--vis-opacity-entropy-reg` | `<weight>` (float) | Area-squared concave visible-footprint opacity sparsity weight (MRNF default: 0.9, 0 disables) |
| `--sky-nullspace-reg` | `<weight>` (float) | Sky-nullspace color-match opacity tie-breaker weight (MRNF default: 0.025, 0 disables) |
| `--depth-coherence-reg` | `<weight>` (float) | Local truncated per-ray depth concentration weight (MRNF default: 0.05, 0 disables) |
| `--lidar-solid-field` | flag | Enable LiDAR Solid Field (analytic TSDF, 4-class foreground/sky labels, planar gap bridging) |
| `--no-lidar-solid-field` | flag | Enable LiDAR Solid Field (analytic TSDF, 4-class foreground/sky labels, planar gap bridging) |
| `--lidar-solid-opacity` | `<weight>` (float) | Band-restricted opacity completeness weight on verified LiDAR solid surfaces (0 disables) |
| `--no-edge-map` | flag | Disable: Weight MRNF refine signal by Canny edge map on GT images |
| `--export-sky-shell` | flag | Export the learned skysphere as a separate Gaussian shell |
| `--no-export-sky-shell` | flag | Disable: Export the learned skysphere as a separate Gaussian shell |
| `--bg-mode` | `<mode>` — `SolidColor`, `Modulation`, `Image`, `Random`, `Skysphere` | Background mode; values: solidcolor, modulation, image, random, skysphere |
| `--bg-color` | `<color>` | solidcolor background color as #RRGGBB or (R,G,B) with 0-255 channels (default: #000000) |
| `--bg-image-path` | `<path>` | Background image path (required when --bg-mode image) |

### Initialization

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--random` | flag | Use random initialization instead of SfM |
| `--init-num-pts` | `<init_num_pts>` (int) | Number of random points to initialize |
| `--init-extent` | `<init_extent>` (float) | Extent of random point cloud |
| `--init-mesh-resolution` | `<init_mesh_resolution>` (int) | Mesh2Splat raster resolution when the init file is a mesh; lowered automatically to fit the splat budget |
| `--noise-infill-mesh` | `<noise_infill_mesh>` | Closed mesh whose interior opaque noise Gaussians fill during training, re-coloured every step, so transparent surfaces become opaque (noise guided splatting); left out of exports |

### Dataset options

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--images` | `<images>` | Images folder name |
| `--test-every` | `<test_every>` (int) | Use every Nth image as test |
| `-r`, `--resize_factor` | `<resize_factor>` — `auto`, `1`, `2`, `4`, `8` | Resize resolution by factor: auto, 1, 2, 4, 8 (default: auto) |
| `--max-width` | `<max_width>` (int) | Max width of images in px; 0 disables the cap (default: 3840) |
| `--min-track-length` | `<min_track_length>` (int) | Minimum point track length for COLMAP sparse point import; 0 disables filtering |
| `--seed` | `<seed>` (int) | Seed controlling training image shuffle order (non-negative integer, default: 42) |
| `--no-cpu-cache` | flag | Disable CPU memory caching (default: enabled) |
| `--use-16bit` | flag | Train with 16-bit color images (HDR); caches losslessly as JPEG 2000 (default: 8-bit) |
| `--sharpen-amount` | `<amount>` (float) | Sharpen training images once as they are loaded and cached, 0 to 5: 0 = off, 0.25-0.5 = subtle, 1 = strong. Only brightness is sharpened; evaluation and the GT view keep the original photos (default: 0) |
| `--sharpen-kernel` | `<kernel>` — `usm`, `laplacian4`, `laplacian8` | Sharpening filter used when --sharpen-amount is above 0: usm = unsharp mask with --sharpen-radius; laplacian4 / laplacian8 = 3x3 kernel over the 4 or 8 neighbours, much stronger per amount (default: usm) |
| `--sharpen-radius` | `<px>` (float) | Unsharp mask blur radius (Gaussian sigma) in pixels of the resized training image, 0.3 to 10: small values sharpen fine detail, large values broader edges; usm only (default: 1) |
| `--sharpen-threshold` | `<threshold>` (float) | Leave brightness differences below this value (0 to 1) unsharpened so flat areas and noise stay untouched; 0.01-0.02 suits noisy photos (default: 0) |
| `--input-lut` | `<lut>` | Convert the colors of all dataset images, evaluation and the GT view included, as they are loaded: builtin:<id> (gopro-gplog2, gopro-gplog, sony-slog3, panasonic-vlog, dji-dlog, dji-dlog-m, apple-log) for Log footage, or the path of a 3D .cube LUT |
| `--undistort` | flag | Remove lens distortion before training: each image and its mask, depth and normal map are resampled once from full resolution into a distortion-free pinhole camera, which training then uses. Alternative to --gut for distorted or non-pinhole cameras |
| `--centralize` | `<mode>` — `off`, `by_pointcloud`, `by_cameras` | Centralize dataset origin: off, by_pointcloud, by_cameras (default: off) |

### Mask, depth, normal & LiDAR options

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--mask-mode` | `<mask_mode>` — `None`, `Segment`, `Ignore`, `SegmentAndIgnore`, `AlphaConsistent` | Attention mask behavior during training; values: none, segment, ignore, segment_and_ignore, alpha_consistent |
| `--invert-masks` | flag | Swap object and background in masks |
| `--no-alpha-as-mask` | flag | Disable: Use alpha channel from RGBA images as mask source |
| `--camera-mask` | `<[camera:]file>` (repeatable) | Apply one static outline mask FILE to every image of CAMERA (camera subfolder, or COLMAP camera ID for flat datasets; omit CAMERA for all images), combined additively (pixel-wise min) with per-frame masks. Repeat per camera or to stack masks; --camera-mask=none clears remembered camera masks |
| `--use-depth-loss` | flag | Use dataset depth maps for depth supervision |
| `--depth-loss-weight` | `<depth_loss_weight>` (float) | Weight for depth supervision |
| `--depth-loss-mode` | `<depth_loss_mode>` — `ssi`, `ssi-disparity`, `ssi-depth`, `metric` | Depth prior convention: ssi (auto-detect), ssi-disparity, ssi-depth, or metric |
| `--no-depth-auto-generate` | flag | Disable: Generate missing or size-mismatched depth maps with DA3 from the full-resolution images/ folder |
| `--surface-depth` | flag | Evaluate per-fragment surface depth instead of Gaussian center depth (exact ray density in GUT, first-order conjugate plane in FastGS) |
| `--no-surface-depth` | flag | Disable: Evaluate per-fragment surface depth instead of Gaussian center depth (exact ray density in GUT, first-order conjugate plane in FastGS) |
| `--lidar-depth-weight` | `<lidar_depth_weight>` (float) | Calibrated metric Huber depth loss weight for LiDAR priors (0 falls back to legacy Geman-McClure) |
| `--lidar-depth-late-floor` | `<lidar_depth_late_floor>` (float) | Post-45% C1 cosine anchor floor for measured LiDAR depth (0 disables late anchors) |
| `--use-normal-loss` | flag | Use dataset normal maps for normal supervision |
| `--no-normal-auto-generate` | flag | Disable: Generate missing or size-mismatched maps with DA3 from the full-resolution images/ folder so they work at every training resolution |
| `--normal-loss-weight` | `<normal_loss_weight>` (float) | Weight for prior normal supervision |
| `--normal-prior-depth-weight` | `<normal_prior_depth_weight>` (float) | Weight for depth-derived normal prior loss (-1 auto: 0 when metric Huber LiDAR depth is active, else normal_loss_weight; 0 disables) |
| `--normal-consistency-weight` | `<normal_consistency_weight>` (float) | Weight for depth-normal consistency |
| `--normal-flatten-weight` | `<normal_flatten_weight>` (float) | Min-axis scale flattening weight while normal supervision is active |
| `--normal-start-fraction` | `<normal_start_fraction>` (float) | Fraction of total iterations at which normal supervision starts |
| `--normal-end-fraction` | `<normal_end_fraction>` (float) | Fraction of total iterations at which normal supervision stops; 1.0 keeps it on until the end |
| `--normal-loss-space` | `<normal_loss_space>` — `Auto`, `Camera (OpenCV)`, `Camera (OpenGL)`, `World` | Normal prior coordinate space: auto, camera-opencv, camera-opengl, or world |
| `--profile`, `--training-profile` | `<profile>` — `sfm`, `lidar`, `default`, `standard`, `lidar-flat`, `tersus` | Training preset profile: sfm or lidar (aliases: default, standard, lidar-flat, tersus) |
| `--flat-init` | flag | Initialize Gaussians as flat surfels aligned to point-cloud surface normals |
| `--flat-init-ratio` | `<flat_init_ratio>` (float) | Initial normal-to-tangent scale ratio (s_min / s_tan) when flat initialization is enabled |
| `--flat-init-tangent-scale` | `<flat_init_tangent_scale>` (float) | Multiplier on local kNN tangent scale during flat surfel initialization |
| `--max-flatness-ratio` | `<max_flatness_ratio>` (float) | Upper bound on s_min / s_mid enforced during training to keep Gaussians flat (0 disables) |
| `--max-elongation-ratio` | `<max_elongation_ratio>` (float) | Upper bound on s_max / s_mid enforced during training (<= 1 disables; MRNF also softly pulls s_max above 1 + 0.5*(R-1)) |
| `--use-lidar-priors` | flag | Project the seed LiDAR surfel cloud on GPU into each camera for metric depth and normal supervision |

### Sparsity optimization (POPSpa)

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--popspa-target-count` | `<popspa_target_count>` (int) | Exact final Gaussian count. |
| `--enable-sparsity` | flag | Run POPSpa sparsification after training |

### Rendering & appearance options

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--enable-mip` | flag | Enable mip filtering (anti-aliasing) |
| `--bilateral-grid` | flag | Enable bilateral grid color correction |
| `--exposure-correction` | flag | Combine a per-photo exposure/white-balance model with a local residual grid |
| `--no-exposure-correction` | flag | Disable: Combine a per-photo exposure/white-balance model with a local residual grid |
| `--ppisp-holdout-appearance` | `<ppisp_holdout_appearance>` — `Mean`, `Nearest` | Nearest uses bracketing training photos from the same camera and capture day, or photo folder for undated photos. Complete EXIF exposure tags can refine its exposure |
| `--ppisp` | flag | Enable per-camera physically plausible image signal processing |
| `--no-ppisp-exif-exposure` | flag | Disable: Seed per-frame PPISP exposure from image EXIF |
| `--ppisp-controller` | flag | Enable PPISP controller for novel view synthesis |
| `--ppisp-freeze` | flag | Load PPISP weights from a sidecar and freeze PPISP learning during training |
| `--ppisp-sidecar` | `<path>` | Path to PPISP sidecar (.ppisp) used for frozen PPISP training |
| `--gut` | flag | Gaussian Unscented Transform |

### Evaluation, checkpoints & output options

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--eval` | flag | Run evaluation at specified steps |
| `--eval-all` | flag | Train on every image and evaluate all of them; no image is held out |
| `--eval-flip` | flag | Also compute FLIP per evaluated image and save its error map next to the evaluation images |
| `--eval-green-infill` | flag | Also score with opaque green filling the inside of a mesh, --noise-infill-mesh or else the --eval-mask mesh: a see-through surface loses score. Adds a second pass over the views, saved next to the evaluation images, and the share of the green that shows through the surface |
| `--eval-space` | `<eval_space>` — `Distorted`, `Undistorted` | Reference images for evaluation with --undistort: distorted = the original images, with the render warped into the original lens; undistorted = the undistorted training images |
| `--eval-bit-depth` | `<eval_bit_depth>` — `Auto`, `8-bit`, `16-bit`, `Float` | Grid the render is quantized to before evaluation metrics: auto = each reference image's own encoding (8-bit, 16-bit or float) |
| `--eval-mask` | `<source>` | Scores only part of each evaluated image (a mesh, a box, the crop box, a mask folder, a depth range, points or a splat); training is not affected. Sources: mesh:<file> pixels covered by the mesh; bbox:x0,y0,z0,x1,y1,z1 pixels covered by the axis-aligned box with that minimum and maximum corner; cropbox pixels covered by the training model's crop box; masks:<folder> one mask per image, white pixels scored, found at the image's relative path in the folder, else by file name, as .png, .jpg, .jpeg, .mask.png or the image's own extension (a relative folder is resolved from the current directory); depth:near,far solid rendered pixels whose depth lies between near and far; points or points:radius,close pixels around the initial point cloud, each point drawn as a disk of radius pixels (default 2) with gaps up to twice close pixels filled (default 3); points:<file> the same around the points of a splat or point cloud PLY; splat:<file> pixels a splat PLY covers when rendered with its positions, sizes, rotations and opacities, counting pixels whose rendered opacity reaches --eval-mask-opacity; none clears a mask stored in a resumed project. Meshes, boxes, point files and splats use the dataset's coordinates |
| `--eval-mask-opacity` | `<opacity>` (float) | Rendered opacity a pixel needs to count as covered by a splat mask; lower widens the mask past the outline, higher pulls it in. Applies to splat:<file> masks. A splat's edges fade out gradually, so the rendered opacity drops from 1 inside the subject to 0 outside over a few pixels; the cutoff picks where along that falloff the mask boundary lies. 0.5 includes a thin rim of background around the outline, 0.85 follows the outline of opaque subjects closely, and values near 1 start trimming the subject's edges |
| `--eval-mask-report` | `<sets>` — `mask`, `unmasked`, `inverted` | Pixel sets scored with the evaluation mask, as a comma list of mask (the mask), unmasked (every valid pixel, as without the mask) and inverted (the valid pixels outside the mask) |
| `--no-download` | flag | Do not download optional model weights |
| `--eval-steps` | `<eval_steps>` (repeatable) | Evaluation iterations as a comma list, e.g. 1000,7000,30000 (replaces the default 7000,30000; the final iteration is always evaluated) |
| `--no-save-eval-images` | flag | Disable saving of evaluation comparison images (GT vs rendered) during eval (default: enabled) |
| `--keep-all-checkpoints` | flag | Keep every training checkpoint in the .licht project. By default, each new checkpoint replaces the one it supersedes; existing history is preserved. |
| `--no-keep-all-checkpoints` | flag | Replace the checkpoint superseded by each new training save, preserving existing history. Overrides the saved project setting. |
| `--session-colors` | flag | When the photos span two or more capture days, train each day's colors again after the run on that day's photos with the geometry fixed, and write sessions/<day>.ply beside the export where the day beats the main model on its held-out photos at 97.5 % confidence. |
| `--timelapse-images` | `<timelapse_images>` (repeatable) | Image filenames to render timelapse images for |
| `--timelapse-every` | `<timelapse_every>` (int) | Render timelapse image every N iterations (default: 50) |
| `--save-project-at-iter` | `<iterations>` (repeatable) | Save a .licht project through the training snapshot service at these iterations, as a comma list, e.g. 7000,30000 |
| `--save-project-path` | `<path>` | Destination for --save-project-at-iter. If omitted, the bound project path is used. Required with several iterations: each is then a standalone <stem>_<iter>.licht with a new project ID and only that iteration's checkpoint. A run from a project keeps that project's other nodes and embedded dataset. An existing file fails the run before training |

### UI, recovery & automation options

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--headless` | flag | Run without visualization |
| `--train`, `--start` | flag | Start training or SLAM reconstruction immediately on startup |
| `--safe-mode` | flag | Start with user plugins disabled (recovery mode) |
| `--reset-preferences` | flag | Back up and reset application preferences |
| `--reset-layout` | flag | Back up and reset the UI layout |
| `--reset-all-settings` | flag | Back up and reset application preferences, UI layout, and window state |
| `--no-splash` | flag | Skip splash screen on startup |
| `--debug-python` | flag | Start debugpy listener on port 5678 for plugin debugging |
| `--debug-python-port` | `<port>` (int) | Port for debugpy listener (default: 5678) |
| `--mcp-port` | `<port>` (int) | Override the MCP server port for this GUI launch (not available in headless mode; does not change the saved preference) |

### Performance & profiling

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--perf-bench` | flag | Enable in-process perf bench collector (writes output/perf_bench.json) |
| `--perf-bench-warmup` | `<N>` (int) | Warmup iterations excluded from steady-state metrics (default: 200) |
| `--profile-window` | `<START:STOP>` | cudaProfilerStart/Stop window [START, STOP); enables per-iter NVTX ranges |

### Logging

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--log-level` | `<level>` — `trace`, `debug`, `info`, `perf`, `warn`, `error`, `critical`, `off` | Log level: trace, debug, info, perf, warn, error, critical, off (default: info) |
| `--verbose` | flag | Verbose output (equivalent to --log-level debug) |
| `-q`, `--quiet` | flag | Suppress non-error output (equivalent to --log-level error) |
| `--log-file` | `<file>` | Optional log file path |
| `--log-filter` | `<pattern>` | Filter log messages (glob: *foo*, regex: \\d |

### TCP event bridge

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--tcp-connection` | flag | Use TCP connection for signals and events |
| `--tcp-server-port` | `<tcp_server_connection_port>` (int) | TCP connection port when tcp connection is in use for server requests, -1 for auto |
| `--tcp-broadcast-port` | `<tcp_broadcast_connection_port>` (int) | TCP connection port when tcp connection is in use for broadcasting, -1 for auto |

### Python training callbacks

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--python-script` | `<path>` (repeatable) | Python script(s) for custom training callbacks |

## Subcommands (All 10 Subcommands)

Run `LichtFeld-Studio <subcommand> --help` for concise inline usage from the binary.

| Subcommand | Aliases | Purpose |
| --- | --- | --- |
| [`convert`](#convert) | — | Convert between `.ply`, `.sog`, `.ssog`, `.spz`, `.glb`, `.usd*`, `.html`, `.rad`, `.licht`, `.trigsbin`, `.asog` |
| [`voxelize`](#voxelize) | — | Generate `.voxel.json`/`.voxel.bin` collision volumes or `.schem` voxel schematics |
| [`compare`](#compare) | — | Score test images against reference images (PSNR, SSIM, LPIPS, FLIP) |
| [`eval`](#eval) | — | Evaluate a `.licht` project, `.resume` checkpoint, or splat file against its dataset |
| [`mesh2splat`](#mesh2splat) | `mesh-to-splat` | Convert triangle meshes into Gaussian splats |
| [`mask-video`](#mask-video) | — | Generate SAM 2.1 operator/object masks for videos or image folders |
| [`preprocess`](#preprocess) | — | Generate 16-bit depth and/or normal maps using DA3METRIC-LARGE |
| [`batch-train`](#batch-train) | `batch`, `batch_train` | Train multiple datasets sequentially with process isolation and JSON manifests |
| [`plugin`](#plugin) | — | Scaffold (`create`), validate (`check`), and list (`list`) user plugins |
| [`licht`](#licht) | — | Embed datasets and list, prune, or remove training checkpoints inside `.licht` projects |

### `convert`

Converts Gaussian splats, projects, checkpoints, and animated 4DGS assets across formats. Supported inputs: `.ply`, `.sog`, `.ssog`, `lod-meta.json`, `.spz`, `.glb`, `.usd`/`.usda`/`.usdc`/`.usdz`, `.rad`, `.resume`, `.licht` (merges visible splat nodes with saved transforms and enabled crops), `.trigsbin`, and `.asog`. Supported outputs: `.ply`, `.sog`, `.ssog`, `.spz` (`--spz-version 4` zstd default or `3` gzip), `.glb`, `.usd`/`.usda`/`.usdc`, `.html`, `.rad`, `.licht`, `.trigsbin`, and `.asog`. Note: `.licht` creation requires source provenance and rejects `--no-provenance`. Pass `--capabilities` to print stable machine-readable feature tokens (`visible-project-splats-v1`, `temporal-training-v1`, `temporal-ply-sequence-v1`, `trigsbin-v1`). See [Projects & Formats](/docs/getting-started/projects-and-formats/) and [Temporal 4DGS](/docs/workflows/temporal-4dgs/).

```bash check="cli"
LichtFeld-Studio convert scene.licht scene.spz --sh-degree 2 --spz-version 4
LichtFeld-Studio convert motion.ply frames --sequence-fps 12
LichtFeld-Studio convert --capabilities
```

**Positional arguments:** `input` — Input file or directory, `output` — Output file (optional)

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `--sequence-fps` | `<fps>` (float) | Sample a temporal model into a new directory of numbered static PLYs at 1-240 FPS |
| `--output-fps` | `<fps>` (float) | Frame rate of an animated delivery file |
| `--motion-tolerance` | `<units>` (float) | Maximum sampled position error for temporal motion conversion |
| `--opacity-tolerance` | `<alpha>` (float) | Maximum alpha error from changing the temporal opacity cutoff for ASOG or PLY |
| `-h`, `--help` | flag | Display help menu |
| `-o`, `--output` | `<path>` | Output file or SSOG directory |
| `--sh-degree` | `<degree>` (int) | SH degree [0-3], -1 to keep original (default: -1) |
| `-f`, `--format` | `<format>` — `ply`, `sog`, `ssog`, `spz`, `glb`, `html`, `usd`, `usda`, `usdc`, `rad`, `licht`, `trigsbin`, `asog` | Output format: {} |
| `--spz-version` | `<version>` — `3`, `4` | SPZ container version: 3 (legacy gzip) or 4 (zstd, default) |
| `--no-provenance` | flag | Strip identifying metadata (export id, timestamps, training info) from outputs; a minimal build stamp is always embedded |
| `--tiles` | `<AxB>` | Replicate a PLY source across an AxB ground-plane grid (RAD output only) |
| `--lod-builder` | `<builder>` — `bhatt`, `octree` | PLY->RAD LOD tree builder: bhatt (default) or octree (hybrid: octree fine levels |
| `--stream` | flag | RAD output: streamable Spark-compatible chunks (default) |
| `--none-stream` | flag | RAD output: native LichtFeld chunks |
| `-y`, `--overwrite` | flag | Overwrite existing files without prompting |
| `--capabilities` | flag | Print stable feature identifiers, one per line, and exit |
| `--sog-iterations` | `<iterations>` (int) | SOG k-means iterations (default: 10) |
| `--lod-levels` | `<value>` (int) | LOD levels including finest [1-8] (default: 4) |
| `--lod-chunk-count` | `<value>` (int) | Target unit size in K gaussians (default: 512) |
| `--lod-chunk-min` | `<value>` (int) | Minimum extent split size in K gaussians (default: 8) |
| `--lod-ratio` | `<value>` (float) | LOD keep ratio (default: 0.5) |
| `--lod-chunk-extent` | `<value>` (float) | Leaf extent in world units (default: 16) |
| `--log-level` | `<level>` — `trace`, `debug`, `info`, `perf`, `warn`, `error`, `critical`, `off` | Log level (trace, debug, info, perf, warn, error, critical, off) |

### `voxelize`

Generates either a `.voxel.json` + `.voxel.bin` collision volume pair (default `--voxel-size 0.05`) or a `.schem` voxel schematic (default `--voxel-size 0.25`) from a static splat file or SOG/SSOG folder. Use `--auto` to choose a scale-relative resolution (roughly 360 blocks across a schematic) and `--filter cleanup` to remove floating haze.

```bash snippet="cli/voxelize-mesh2splat.sh" region="doc" exec="cli" title="Voxelize splats and convert meshes with mesh2splat" run="bash docs/snippets/cli/voxelize-mesh2splat.sh"
```

**Positional arguments:** `input` — Gaussian splat file or SOG/SSOG folder, `output` — Output .voxel.json or .schem

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `-h`, `--help` | flag | Display help |
| `-o`, `--output` | `<path>` | Output .voxel.json or .schem |
| `--crop` | `<bounds>` | Schematic bounds in source axes xmin,ymin,zmin,xmax,ymax,zmax |
| `--reject-white` | flag | Discard weak, unsupported bright haze while retaining solid white surfaces |
| `--largest-component` | flag | Keep only the largest connected surface |
| `--voxel-size` | `<size>` (float) | Cell edge (0.05 for collision, 0.25 for schematic) |
| `--voxel-opacity` | `<opacity>` (float) | Accumulated opacity threshold [0,1) |
| `--max-gaussian-area` | `<area>` (float) | Maximum Gaussian area (0 disables the explicit limit) |
| `--filter` | `<filter>` — `cleanup`, `none` | cleanup (default) or none |
| `--auto` | flag | Scale-relative automatic resolution |
| `-y`, `--overwrite` | flag | Replace output file(s) |
| `--log-level` | `<level>` — `trace`, `debug`, `info`, `perf`, `warn`, `error`, `critical`, `off` | Log level (trace, debug, info, perf, warn, error, critical, off) |

### `compare`

Scores test images against reference images (single files, folders, or COLMAP datasets) using PSNR, SSIM, LPIPS, and optional LDR-FLIP (`--eval-flip`). Images are paired by filename stem so PNG renders match JPEG or EXR plates. Writes `compare.json` and `compare_report.txt` into the output folder.

```bash snippet="cli/eval-compare.sh" region="doc" exec="cli" title="Score renders with compare and eval" run="bash docs/snippets/cli/eval-compare.sh"
```

**Positional arguments:** `reference` — Reference image, folder or COLMAP dataset, `test` — Test image, folder or COLMAP dataset

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `-h`, `--help` | flag | Display help menu |
| `-o`, `--output` | `<path>` | Output folder (default: <test>_compare next to the test images) |
| `--colmap` | `<path>` | COLMAP sparse model with the reference cameras, when the reference is a plain folder |
| `--eval-mask` | `<masks:<folder>\|mesh:<file>\|bbox:x0,y0,z0,x1,y1,z1\|points:<file>\|splat:<file>>` | Score only the selected pixels; all but masks: need cameras |
| `--eval-mask-opacity` | `<opacity>` (float) | Rendered opacity a pixel needs to count as covered by a splat mask; lower widens the mask past the outline, higher pulls it in. Applies to splat:<file> masks. A splat's edges fade out gradually, so the rendered opacity drops from 1 inside the subject to 0 outside over a few pixels; the cutoff picks where along that falloff the mask boundary lies. 0.5 includes a thin rim of background around the outline, 0.85 follows the outline of opaque subjects closely, and values near 1 start trimming the subject's edges |
| `--eval-mask-report` | `<sets>` — `mask`, `unmasked`, `inverted` | Pixel sets scored with the evaluation mask, as a comma list of mask (the mask), unmasked (every valid pixel, as without the mask) and inverted (the valid pixels outside the mask) |
| `--undistort` | flag | Test images without cameras of their own were rendered with the undistorted reference cameras |
| `--eval-space` | `<eval_space>` — `distorted`, `undistorted` | Compare in the reference lens (distorted, default) or on its undistorted pinhole grid (undistorted) |
| `--eval-bit-depth` | `<eval_bit_depth>` — `auto`, `8`, `16`, `float` | Grid the render is quantized to before evaluation metrics: auto = each reference image's own encoding (8-bit, 16-bit or float) |
| `--eval-flip` | flag | Also compute FLIP per evaluated image and save its error map next to the evaluation images |
| `--save-images` | flag | Save reference and test side by side (three rows with a mask), and FLIP error maps with --eval-flip |
| `--no-download` | flag | Do not download the LPIPS weights |
| `--log-level` | `<level>` — `trace`, `debug`, `info`, `perf`, `warn`, `error`, `critical`, `off` | Log level (trace, debug, info, perf, warn, error, critical, off) |

### `eval`

Evaluates a finished `.licht` project, `.resume` checkpoint, or standalone splat file against its dataset without running training. Standalone splat files require `-d <dataset>` alongside `-o <output>`. In addition to the evaluation options below, `eval` accepts top-level dataset, rendering, and evaluation flags, while rejecting training-only flags (`-i`, `--iter`, `--eval-steps`, `--resume`, `--init`, `--train`, `--start`, `-v`, `--view`, `--export`, `--save-project-at-iter`, `--render-camera-path`).

```bash check="cli"
LichtFeld-Studio eval output/project.licht -o output/eval --eval-flip --eval-mask cropbox
```

**Positional arguments:** `model` — Path to .licht project, .resume checkpoint, or splat file

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `-h`, `--help` | flag | Display help menu |
| `-o`, `--output-path` | `<output>` | Output folder for evaluation metrics and comparison images (required) |
| `-d`, `--data-path` | `<dataset>` | Dataset folder (required when evaluating a standalone splat file) |
| `--eval-all` | flag | Train on every image and evaluate all of them; no image is held out |
| `--eval-mask` | `<source>` | Scores only part of each evaluated image (a mesh, a box, the crop box, a mask folder, a depth range, points or a splat); training is not affected. Sources: mesh:<file> pixels covered by the mesh; bbox:x0,y0,z0,x1,y1,z1 pixels covered by the axis-aligned box with that minimum and maximum corner; cropbox pixels covered by the training model's crop box; masks:<folder> one mask per image, white pixels scored, found at the image's relative path in the folder, else by file name, as .png, .jpg, .jpeg, .mask.png or the image's own extension (a relative folder is resolved from the current directory); depth:near,far solid rendered pixels whose depth lies between near and far; points or points:radius,close pixels around the initial point cloud, each point drawn as a disk of radius pixels (default 2) with gaps up to twice close pixels filled (default 3); points:<file> the same around the points of a splat or point cloud PLY; splat:<file> pixels a splat PLY covers when rendered with its positions, sizes, rotations and opacities, counting pixels whose rendered opacity reaches --eval-mask-opacity; none clears a mask stored in a resumed project. Meshes, boxes, point files and splats use the dataset's coordinates |
| `--eval-mask-opacity` | `<opacity>` (float) | Rendered opacity a pixel needs to count as covered by a splat mask; lower widens the mask past the outline, higher pulls it in. Applies to splat:<file> masks. A splat's edges fade out gradually, so the rendered opacity drops from 1 inside the subject to 0 outside over a few pixels; the cutoff picks where along that falloff the mask boundary lies. 0.5 includes a thin rim of background around the outline, 0.85 follows the outline of opaque subjects closely, and values near 1 start trimming the subject's edges |
| `--eval-flip` | flag | Also compute FLIP per evaluated image and save its error map next to the evaluation images |
| `--eval-green-infill` | flag | Also score with opaque green filling the inside of a mesh, --noise-infill-mesh or else the --eval-mask mesh: a see-through surface loses score. Adds a second pass over the views, saved next to the evaluation images, and the share of the green that shows through the surface |
| `--eval-space` | `<eval_space>` — `Distorted`, `Undistorted` | Reference images for evaluation with --undistort: distorted = the original images, with the render warped into the original lens; undistorted = the undistorted training images |
| `--eval-bit-depth` | `<eval_bit_depth>` — `Auto`, `8-bit`, `16-bit`, `Float` | Grid the render is quantized to before evaluation metrics: auto = each reference image's own encoding (8-bit, 16-bit or float) |
| `--no-calibration-correction` | flag | Disable: Fits a small, smooth warp to every training photo that absorbs what the calibration missed (rolling shutter, stabilization, focus breathing, a slightly wrong pose), so photos that disagree by a pixel no longer blur the scene. Starts at step 1000, scaled with the step count; evaluation scores each held-out view as rendered and, in addition, after aligning the render to the photo. |
| `--noise-infill-mesh` | `<noise_infill_mesh>` | Closed mesh whose interior opaque noise Gaussians fill during training, re-coloured every step, so transparent surfaces become opaque (noise guided splatting); left out of exports |
| `--eval-mask-report` | `<sets>` — `mask`, `unmasked`, `inverted` | Pixel sets scored with the evaluation mask, as a comma list of mask (the mask), unmasked (every valid pixel, as without the mask) and inverted (the valid pixels outside the mask) |
| `--no-save-eval-images` | flag | Disable saving of evaluation comparison images (GT vs rendered) during eval (default: enabled) |

### `mesh2splat`

**Aliases:** `mesh-to-splat`

Converts triangle meshes (`.obj`, `.fbx`, `.gltf`, `.glb`, `.stl`, `.dae`, `.3ds`, `.ply`) directly into Gaussian splats in one or more output formats (comma-separated via `-f`). Also callable via the alias `mesh-to-splat`. See the live-tested `voxelize` + `mesh2splat` snippet above.

```bash check="cli"
LichtFeld-Studio mesh2splat model.glb -o ./splats/model -f ply,spz,html --resolution 1024 --sigma 0.65 --overwrite
```

**Positional arguments:** `input` — Input mesh file or directory, `output` — Output file or directory (optional)

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `-h`, `--help` | flag | Display help menu |
| `-o`, `--output` | `<path>` | Output file or directory |
| `-f`, `--format` | `<formats>` — `ply`, `sog`, `ssog`, `spz`, `glb`, `html`, `usd`, `usda`, `usdc`, `rad` | Output format(s): ply, sog, ssog, spz, html, usd, usda, usdc, rad. Use commas for multiple outputs |
| `--spz-version` | `<version>` — `3`, `4` | SPZ container version: 3 (legacy gzip) or 4 (zstd, default) |
| `--no-provenance` | flag | Strip identifying metadata (export id, timestamps, training info) from outputs; a minimal build stamp is always embedded |
| `--resolution` | `<pixels>` (int) | Mesh2Splat raster resolution target (default: 1024) |
| `--sigma` | `<scale>` (float) | Gaussian scale sigma (default: 0.65) |
| `-y`, `--overwrite` | flag | Overwrite existing files without prompting |
| `--sog-iterations` | `<iterations>` (int) | SOG k-means iterations (default: 10) |
| `--lod-levels` | `<value>` (int) | LOD levels including finest [1-8] (default: 4) |
| `--lod-chunk-count` | `<value>` (int) | Target unit size in K gaussians (default: 512) |
| `--lod-chunk-min` | `<value>` (int) | Minimum extent split size in K gaussians (default: 8) |
| `--lod-ratio` | `<value>` (float) | LOD keep ratio (default: 0.5) |
| `--lod-chunk-extent` | `<value>` (float) | Leaf extent in world units (default: 16) |
| `--log-level` | `<level>` — `trace`, `debug`, `info`, `perf`, `warn`, `error`, `critical`, `off` | Log level (trace, debug, info, perf, warn, error, critical, off) |

### `mask-video`

Runs native SAM 2.1 video masking on a video file or an image dataset root to generate binary attention masks (`0` ignored, `255` retained). Supports normalized point/box seeds (`--seed`, `--seed-box`), circular fisheye masks (`--fisheye`, `--circle`), and operator recentering (`--recenter`). See [Capture & Native GPU SLAM](/docs/workflows/capture-and-slam/).

```bash check="cli"
LichtFeld-Studio mask-video clip.mp4 --output ./dataset --fps 1 --seed 0.5,0.8 --seed-frame 0
```

**Positional arguments:** `input` — Video file or dataset root

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `-h`, `--help` | flag | Display help menu |
| `-o`, `--output` | `<folder>` | Output dataset root (required for video input) |
| `--model` | `<file>` | Local SAM2.1 video .lfw weights |
| `--fps` | `<fps>` (float) | Extracted frames per second (default: 1) |
| `--start` | `<seconds>` (float) | Video trim start |
| `--end` | `<seconds>` (float) | Video trim end |
| `--seed` | `<x,y[,label]>` (repeatable) | Normalized operator seed; repeat for multiple points, label 1 or 0 |
| `--seed-frame` | `<index>` (int) | Zero-based extracted frame for seed (default: 0) |
| `--seed-box` | `<x0,y0,x1,y1>` | Normalized operator seed box |
| `--circle` | `<cx,cy,rx,ry>` | Normalized fisheye image circle |
| `--fisheye` | flag | Use a centered image circle with radii 0.5 |
| `--recenter` | flag | Recenter the operator in a fisheye view |
| `--fisheye-fov` | `<degrees>` (float) | Fisheye field of view (default: 200) |
| `--view-fov` | `<degrees>` (float) | Recentered field of view (default: 160) |
| `--dilation` | `<pixels>` (int) | Mask dilation radius (default: 12) |
| `--require-operator` | flag | Fail when no operator can be localized |
| `-y`, `--overwrite` | flag | Replace existing generated masks and extracted frames |
| `--no-download` | flag | Require cached or local weights |
| `--download-only` | flag | Download/verify weights and exit |

### `preprocess`

Generates 16-bit depth (`depth/`) and/or RGB normal (`normals/`) maps for an image dataset using native in-tree CUDA DA3METRIC-LARGE inference with SHA-256 verified `.lfw` weights. Existing outputs are skipped for resumable runs unless `-y`/`--overwrite` is passed.

```bash check="cli"
LichtFeld-Studio preprocess ./data/scene --mode both --bit-depth 16 --threads 8
```

**Positional arguments:** `dataset` — Dataset root containing the images folder

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `-h`, `--help` | flag | Display help menu |
| `--mode` | `<mode>` — `depth`, `normal`, `both` | Output mode: depth, normals, both (default: both) |
| `--images` | `<folder>` | Images subfolder (default: images) |
| `--model` | `<path>` | Local .lfw model path; skips default cache download |
| `--inference-backend` | `<backend>` — `native`, `auto` | Inference backend: native (default; auto is an alias) |
| `--max-side` | `<pixels>` (int) | Inference longest side, rounded to /14 (default: 518; 0 disables resize) |
| `--num-tokens` | `<tokens>` (int) | DA3 dynamic-token input when present (default: 972) |
| `--threads` | `<count>` (int) | Host worker threads for image load/encode (default: all available cores) |
| `--png-compression` | `<level>` (int) | PNG compression level 0-9 (default: 6; 0 is fastest/largest) |
| `--bit-depth` | `<bits>` — `8`, `16` | Output PNG bit depth, 8 or 16 (default: 16; 8-bit depth priors quantize visibly) |
| `-y`, `--overwrite` | flag | Overwrite existing depth/normal files |
| `--no-download` | flag | Fail if the default model is not already cached |
| `--download-only` | flag | Download/verify the default model and exit |

### `batch-train`

**Aliases:** `batch`, `batch_train`

Sequentially trains multiple datasets in isolated CUDA subprocesses with live progress reporting, optional per-job timeouts, failure isolation, and JSON/text summaries. Also callable via aliases `batch` and `batch_train`. Any additional training flags passed on the command line are forwarded to every job; per-job overrides can be configured in a JSON manifest (see [Configuration Reference](/docs/reference/configuration/)).

```bash snippet="cli/batch-train-dryrun.sh" region="doc" exec="cli" title="Preview directory and manifest batch training queues" run="bash docs/snippets/cli/batch-train-dryrun.sh"
```

**Positional arguments:** `inputs...` — Dataset directories, parent directory to scan, or JSON batch manifest

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `-h`, `--help` | flag | Display help menu |
| `-o`, `--output`, `--output-dir`, `--output-path` | `<path>` | Base output directory for trained models and exports |
| `--manifest` | `<path>` | Batch manifest JSON file |
| `--recursive` | flag | Scan input directory recursively for datasets |
| `--stop-on-failure`, `--fail-fast` | flag | Stop batch execution immediately if any dataset fails (default: continue) |
| `--dry-run` | flag | Validate and print the resolved batch queue without running training |
| `--timeout` | `<minutes>` (int) | Timeout per training job in minutes (default: 0 = disabled) |
| `--summary` | `<path>` | Custom path for the batch JSON summary file |
| `--report` | `<path>` | Custom path for the batch text report file |
| `--log-level` | `<level>` — `trace`, `debug`, `info`, `perf`, `warn`, `error`, `critical`, `off` | Log level (trace, debug, info, perf, warn, error, critical, off) |

### `plugin`

Manages user plugins under `~/.lichtfeld/plugins` (or `$LFS_HOME/plugins`). Sub-actions:

- `plugin create <name>` — Scaffolds a new plugin directory, `pyproject.toml`, `__init__.py`, virtual environment, and VS Code settings.
- `plugin check <name>` — Validates plugin structure, `[tool.lichtfeld]` compatibility fields, and required `on_load`/`on_unload` entry points.
- `plugin list` — Lists installed plugins discovered in the user plugin directory.

See the [Plugin Developer Guide](/docs/guide/) for the complete authoring workflow.

```bash snippet="cli/plugin-cli.sh" region="doc" exec="cli" title="Scaffold, list, and validate a plugin from the CLI" run="bash docs/snippets/cli/plugin-cli.sh"
```

**Positional arguments:** `command` — create, check, or list, `name` — Plugin name (required for create and check)

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `-h`, `--help` | flag | Display plugin command usage |

### `licht`

Inspects and maintains portable `.licht` project files in place (embedding external datasets, listing training checkpoints, pruning old checkpoints, or removing specific iterations). Compactions write a recovery backup copy before modifying the project file. See [Projects & Formats](/docs/getting-started/projects-and-formats/).

```bash snippet="cli/licht-project.sh" region="doc" exec="cli" title="Inspect checkpoints, embed a dataset, and export from .licht" run="bash docs/snippets/cli/licht-project.sh"
```

**Positional arguments:** `project.licht` — Path to .licht project file

| Flag | Value / Choices | Description |
| --- | --- | --- |
| `-h`, `--help` | flag | Display licht subcommand usage |
| `--embed` | `[dataset]` | Embed the referenced dataset, or the given dataset folder |
| `--checkpoints` | flag | List the training checkpoints stored in the project |
| `--prune-checkpoints` | flag | Remove every checkpoint except the one training resumes from |
| `--keep` | `<N>` (int) | With --prune-checkpoints, also keep the N newest other checkpoints |
| `--remove-checkpoints` | `<iteration[,iteration...]>` | Remove the checkpoints saved at these iterations |
