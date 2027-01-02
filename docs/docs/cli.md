---
title: Command line
---

# Command line

## Voxel collision

```sh
LichtFeld-Studio voxelize scene.ply -o scene.voxel.json --voxel-size 0.05
LichtFeld-Studio voxelize scene.sog scene.voxel.json --auto --overwrite
LichtFeld-Studio voxelize scene.ply -o scene.obj --voxel-size 0.05
LichtFeld-Studio voxelize scene.ply -o collider.obj --voxel-size 0.1 --low-poly --min-piece 0.3
```

`--low-poly` simplifies the `.obj` mesh. `--tolerance` sets the average deviation in cells (default 0.5),
`--min-piece` drops shorter separate pieces, `--target-triangles` simplifies further towards a count, and
`--allow-thin-loss` turns off the protection of thin walls and gaps.

`--voxel-opacity` sets accumulated opacity (default 0.1, range [0,1)). `--filter cleanup` rejects
outliers; `--filter none` disables cleanup. `--max-gaussian-area` is a three-sigma projected area in
squared scene units (0 disables the manual cap). Cleanup may still apply its automatic limit.

See [Collision](features/collision.md) for the output formats, Auto resolution, limits and overwrite approval.

Python: `lichtfeld.io.generate_voxels(path, settings)` and `lichtfeld.io.save_voxels(volume, path,
overwrite=False, transform=[], low_poly=None)`; an `.obj` path saves a mesh, and
`low_poly=CollisionMeshSettings()` simplifies it. `VoxelSettings` exposes these controls; a progress callback
returning `False` cancels. Optional transforms are 16 column-major data-world values.

## Convert a project

```sh
LichtFeld-Studio convert scene.licht scene.ply
LichtFeld-Studio convert scene.licht scene.spz --sh-degree 2
```

`convert` merges visible splats using saved transforms, enabled crops and the published SH degree.
Referenced RAD data is loaded at full detail; unrelated checkpoints and Undo history are excluded.
`LichtFeld-Studio convert --capabilities` prints `visible-project-splats-v1` when this export is supported.

## Simplify a splat model

Right-click a splat in the scene tree and open **Splat Simplify** to create a new node. The original keeps its visibility. Hide one of the nodes to compare them. The CLI requires one input file and a distinct, untiled splat output. RAD output uses the Bhatt builder. Simplification processes the full model in memory. Voxel merging remains the default. Both [SPARSE](https://ldenninger.github.io/sparse-gs/) modes work on static splats without retraining.

```sh
LichtFeld-Studio convert model.ply small.ply --simplify sparse-merge --keep-ratio 0.1
LichtFeld-Studio convert model.ply visible.ply --simplify sparse --keep-ratio 0.1 --simplify-cameras dataset/sparse/0
```

- `sparse-merge` applies opacity cleanup and repeated nearest-pair merging without cameras. It can reduce a standalone model to any positive target. It does not account for occlusion.
- `sparse` first estimates visibility with FastGS. It skips this step if the minimum survivor count already covers the model (normally at least one third retained). Otherwise the CLI reads COLMAP camera and pose metadata, orders images by name and holds out every eighth view starting with the first. Supply a model in the same coordinate system as the cameras. The GUI uses enabled training cameras in the model frame. Both paths support global-shutter pinhole cameras, including radial distortion supported by FastGS. No photographs are required. The camera path is not opened when the visibility pass is skipped. Training and view-aware simplification cannot run concurrently in the GUI.
- `voxel` uses spatial grouping. The target is approximate.

The ratio is the fraction **kept**. For SPARSE, 0.1 keeps 10% rounded to the nearest whole splat, with a minimum of one. Merge-only results can differ from view-aware results at the same target.

Python `lichtfeld.simplify_splats("Model", ratio=0.1, method="sparse-merge")` and the GUI MCP tool `scene_simplify_splats` accept the same method names. Pass `source_name`, `method` and `ratio` to MCP and monitor or cancel the returned `splat.simplify` job. Check its outcome even if the request returned a job ID. A missing model or incompatible cameras produce a failed job without creating a node.

## Train a synchronized multiview capture

```sh
LichtFeld-Studio --headless --temporal --strategy mrnf -d capture/sequence.json -o run --iter 8000
LichtFeld-Studio --headless --resume run/project.licht -o continued --iter 9000 --export ply
```

Use calibrated per-frame COLMAP or Blender datasets in a common coordinate system with observed
seed points. The manifest contains a `frames` array with at least two entries, for example
`{"frame": 12, "seconds": 0.5, "dataset": "frame_0012"}`. Frame numbers and capture times
must increase together. Paths are relative to the manifest. For a capture plan use `capture`
instead of `dataset` and supply a consecutive, zero-based `ordinal` on every entry. Each
capture folder then contains a `dataset/` subdirectory.

One optimizer step combines views from a single capture time. The iteration limit counts optimizer
updates across the sequence. A fresh run saves the animated model in `temporal.ply` and training
state in `project.licht`. Use the headless resume command above to continue from that project
and keep the referenced datasets accessible. The iteration
limit on resume is the new total. Request `--export ply` on resume to write the updated model.

The token `temporal-training-v1` from `convert --capabilities` identifies support for headless 4DGS training.
FastGS supports `--strategy mrnf`, `mcmc` or `igs+`. Use `--gut` with `mrnf` or `mcmc` to train with GUT. Supply the calibrated pose for each observation, including when a camera moves. Evaluation, random initialization, appearance
correction and timelapse are unsupported for this mode.

## Preserve a temporal splat in a project

A training project keeps the optimizer in its checkpoint and the calibrated cameras in its scene.
To retain only the trained asset, remove the resume checkpoint with the command below.
The embedded splat keeps its canonical geometry, motion and capture interval. Removing the
checkpoint ends the ability to resume that training run. Keep the original project if you need both.

```sh
LichtFeld-Studio licht scene.licht --remove-checkpoints 1200
LichtFeld-Studio convert scene.licht motion.ply
LichtFeld-Studio convert motion.ply playback.licht
```

The PLY import accepts binary Gaussian splats. A temporal PLY requires the complete motion
schema and the capture time range. PLY-to-project conversion records the source locator and fingerprint, so it rejects `--no-provenance`. A project created from a PLY contains the asset alone.
Converting a `.licht` project to temporal PLY preserves motion when the project has one visible temporal splat with no LOD hierarchy, noise infill, or active crop. Supported project transforms are applied to the motion; transforms that cannot preserve it are rejected. The embedded temporal asset requires a reader with the temporal SPLT capability. Static splat formats do not preserve temporal motion.

### Convert Open4DGS runtime files

Use the `.trigsbin` extension for Open4DGS runtime files. A TRiGS file carries its own frame rate and clip schedule. LichtFeld preserves those when saving the asset as a playback project.

```sh
LichtFeld-Studio convert animation.trigsbin playback.licht
LichtFeld-Studio convert playback.licht animation.trigsbin
LichtFeld-Studio convert motion.ply animation.trigsbin --output-fps 12
```

For temporal PLY input, choose a frame rate that places both endpoints of the capture interval on the output cadence. To turn a clip schedule with fades or opacity remapping into PLY files, use `--sequence-fps`.

### Convert Animated SOG assets

```sh
LichtFeld-Studio -v animation.asog
LichtFeld-Studio convert animation.asog playback.licht
LichtFeld-Studio convert playback.licht delivery.asog --sh-degree -1
LichtFeld-Studio convert animation.asog frames --sequence-fps 12
```

Animated SOG quantizes appearance and motion. LichtFeld writes a single clip as
version 1 and multiple clips as version 2. File imports read the segments into
one playback model. Embedded audio is preserved byte for byte in `.licht`
projects and Animated SOG exports. LichtFeld playback is currently silent.
Clip boundaries can fall between recorded frames. ASOG times in seconds are
preserved throughout playback and project saves. Background clips can extend
beyond the capture. If both seconds and frame fields are supplied, they must
agree within the parser's numeric tolerance. The capture uses a recorded
frame rate and frame count. TRiGS export rejects boundaries between frames
or outside the capture.
The export accepts
smoothstep fades and uses the Animated SOG opacity cutoff of 0.05. If the source
cutoff differs, export requires explicit consent through `--opacity-tolerance`.
For a temporal PLY input, `--opacity-tolerance 0.05` accepts this difference. The
reported bound covers the cutoff change per Gaussian before compression. Large SH palettes use the SOG
clustering pipeline. Use a frame rate that includes both capture
endpoints when supplying `--output-fps`.

When converting TRiGS-style motion to ASOG, export checks the sampled position
difference before compression. The default limit is 0.000001 scene units.
Pass `--motion-tolerance` to accept a larger approximation. ASOG quantization
can introduce additional position and opacity error. If export is rejected for exceeding the
position limit, the diagnostic reports the largest sampled error across the
asset. A cutoff rejection reports the minimum opacity tolerance required.

To convert a compatible Animated SOG clip to TRiGS, use
`LichtFeld-Studio convert animation.asog -o animation.trigsbin`.
The converter fits a quadratic translation curve while retaining the source
rotation. It checks the destination float32 motion at 129 evenly spaced times
per Gaussian over its visible capture interval. The default sampled position
limit is 0.000001 scene units. To permit a larger approximation, pass a limit
such as `--motion-tolerance 0.01`. With an explicit tolerance, the converter
also tries a displacement fit for rows where the coefficient fit exceeds the
default limit. It keeps the fit with the smaller sampled position error and reports the measured
maximum and rejects an over-budget file before writing. The limit covers
sampled positions and does not guarantee a continuous-time or rendered-image
error bound.

The graphical Export panel uses the same motion conversion. Select one animated
splat and choose TRiGS, ASOG, or PLY. Leave the motion limit blank for the
default behavior, or enter a positive limit in scene units to allow an
approximation. For ASOG and a single temporal PLY, the optional opacity limit
accepts values from zero to one. For ASOG and TRiGS, enter output FPS when the asset
has no recorded frame rate. The panel checks the output cadence and reports
unsupported linear fades before opening the save dialog for ASOG. Audio and
unsupported clip schedules block export when the destination cannot preserve them.

The resulting file uses the standard TRiGS layout. Audio and unsupported clip
boundaries still prevent that export. A single temporal PLY requires a
schedule that its format can represent. For a full-span clip without fades
or audio, `--opacity-tolerance 0.05` allows a single temporal PLY to omit
the ASOG opacity cutoff:

```sh
LichtFeld-Studio convert animation.asog -o animation.ply --motion-tolerance 0.01 --opacity-tolerance 0.05
```

The reported bound covers absolute per-Gaussian
alpha error, not the composited image. Motion is checked over the entire
capture when omitting the cutoff. For incompatible schedules, use a sampled
PLY sequence or preserve the source in a `.licht` project.

### Sample a temporal model as numbered PLY files

`LichtFeld-Studio convert motion.ply -o frames --sequence-fps 12` samples the recorded interval from its first observation at 12 FPS. A temporal `.licht` project can also be the input. Supply a new output directory and a rate between 1 and 240 FPS. Each file is a standalone static Gaussian splat sampled from the animated model, with any supported project transform applied. The last sample is the last frame on the requested cadence within the interval. The `sequence.json` file records the frame order and rate. Scripts can detect this operation through `temporal-ply-sequence-v1` in `convert --capabilities`.

In the GUI, a **temporal PLY** is one animated splat. A **PLY sequence** is a collection of separate static splats played in order. The sequence import choices, playback FPS, and supported operations differ. See [Temporal datasets and animated splats](features/temporal-4dgs.md).

## Embed a dataset in a project

Temporal capture datasets remain external. Keep the capture manifest and the per-frame dataset directories together when moving a training project.

`LichtFeld-Studio licht <project.licht> --embed` embeds the dataset currently referenced by a project. To select a
different dataset, provide its path after `--embed`:

```sh
LichtFeld-Studio licht scene.licht --embed
LichtFeld-Studio licht scene.licht --embed ./dataset
```

Relative dataset paths are resolved from the current working directory. COLMAP datasets with a supported sparse or
flat layout and Transforms datasets are accepted. The project is updated in place; the source dataset is left on disk.

## Remove checkpoints from a project

A project trained with `--keep-all-checkpoints` keeps one training checkpoint per save. `--checkpoints` lists them, newest
first, and marks the one training resumes from:

```sh
LichtFeld-Studio licht scene.licht --checkpoints
LichtFeld-Studio licht scene.licht --prune-checkpoints
LichtFeld-Studio licht scene.licht --prune-checkpoints --keep 2
LichtFeld-Studio licht scene.licht --remove-checkpoints 7000,15000
```

`--prune-checkpoints` removes every checkpoint except the resume checkpoint; `--keep N` also keeps the N newest other
checkpoints. `--remove-checkpoints` removes the checkpoints saved at the listed iterations. If that includes the resume
checkpoint, the trained model stays in the project, but training can no longer resume from it. The project is compacted
in place, and a recovery copy of the previous file is written to the LichtFeld Studio backup folder; its path is
printed.

Run `LichtFeld-Studio licht --help` for command usage.

## Sharpen training images

`--sharpen-amount` sharpens the training images as they are loaded. [Sharpen training images](features/sharpening.md)
explains the kernels, the other `--sharpen-*` options and how sharpening affects evaluation.

## Convert the colors of the images

`--input-lut` converts every dataset image as it is loaded, for training, evaluation and the ground-truth view. Use it for
images extracted from Log footage:

```bash
LichtFeld-Studio -d ./scene -o ./output --input-lut builtin:dji-dlog-m
LichtFeld-Studio -d ./scene -o ./output --input-lut ./looks/show.cube
```

The built-in conversions are `gopro-gplog2`, `gopro-gplog`, `sony-slog3`, `panasonic-vlog`, `dji-dlog`, `dji-dlog-m` and
`apple-log`. A `.cube` file must hold a 3D LUT; a file that cannot be used is reported before training starts. The setting is
saved with the run, so keep the file in place to resume it.

16-bit and floating-point images are converted at full precision. 8-bit images can show banding in the shadows; extracting
the 10-bit video with the same input color, or as 16-bit images, avoids it. Masks, depth and normal maps are not changed.

## Reduce color variance

`--color-variance-weight` adds the SteadySplats color variance loss, which lowers the noise of a model in stochastic
renderers. [Color variance loss](features/color-variance.md) explains the loss, `--color-variance-warmup-iters` and the
settings it cannot be combined with.

## Train a region of interest

`--cropbox` limits training to a box, `--cropbox-rotation` turns it, and `--crop` removes everything outside it when
training completes and from exports. [Train a region of interest](features/region-of-interest.md) describes the box and
its rotation, the ROI training options and tiled training.

## Refine camera poses

`--pose-opt` refines the training cameras' poses with the model; it needs pinhole cameras or `--undistort` and cannot be
combined with `--gut`. At the end of training `pose_refinement.tsv` lists each camera's move and turn, and
`cameras_refined/` holds the cameras as a COLMAP model. [Refined camera poses](features/evaluation.md#refined-camera-poses)
describes how evaluation scores the held-out cameras.

Calibration correction fits a smooth image displacement for each training camera to absorb small calibration errors. It is on by default; `--no-calibration-correction` turns it off. It starts at step 1000 scaled by `--steps-scaler`. Training checkpoints retain the correction. Projects and checkpoints saved before the option existed resume with it off. Evaluation reports the plain scores as without the option and, in addition, scores after a fresh alignment of each render onto its held-out photograph: `psnr_aligned`, `ssim_aligned` and `lpips_aligned`, the last columns of `metrics.csv`, fields of each image's evaluation in `per_image_metrics.json`, and an `Aligned` line in `metrics_report.txt` and in the log. It also works with `eval` on models trained with any calibration setting.

## Run a Python script

`LichtFeld-Studio --headless --python-script /path/to/check.py` runs trusted local scripts without a dataset, GUI, training or user plugins, returning a nonzero status on failure; never take the script path from downloaded project metadata.
