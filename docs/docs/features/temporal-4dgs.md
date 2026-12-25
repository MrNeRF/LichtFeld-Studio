---
sidebar_position: 5
---

# Temporal datasets and animated splats

LichtFeld Studio supports three related inputs. Their playback and training behavior depends on which one you load.

| Input | What appears in the scene | What playback does |
| --- | --- | --- |
| Temporal capture dataset | A dataset with calibrated cameras grouped by capture time | Displays the synchronized camera observations and supplies them to 4DGS training |
| Temporal PLY | One Gaussian splat containing motion data and a capture time range | Deforms that splat at the selected time |
| Numbered PLY sequence | One static splat per file | Shows successive static splats in the sequence |

## Load a temporal capture dataset

Create a project with **New Project** and select the dataset's `sequence.json` using **Browse sequence**. The project dialog reports the number of capture times and their duration. Keep the sequence manifest and the referenced per-frame dataset folders together when moving the project. The capture data remains external to the `.licht` project.

### Open a synchronized COLMAP capture

Use **New Project** or drag the capture directory or its `frame_timestamps.json` into the viewport. For headless training, pass the timestamp file to `--data-path` with `--temporal`. For MCP dataset loading, pass the timestamp file as the path. A directory passed to the generic MCP loader selects ordinary COLMAP loading.

In the GUI runtime, loading the timestamp file through `scene.load_dataset` returns `pending: true` and the job ID `import.dataset`. Use `runtime.job.wait` or `runtime.job.describe` to check completion. Use `runtime.job.control` with `action: "cancel"` to stop preparation before the scene is replaced.

The directory needs a COLMAP sparse model under `sparse/` with one fixed pose per camera, and consecutively numbered images in `images/<camera>/`. The timing file uses Open4DGS `logical_origin_timestamp_ns` and `cameras.<camera>.timestamp_ns` fields. The same image numbers and strictly increasing timestamps must be present for every camera. Use the camera folder name as the calibration image stem or use one of the recorded numbered images under that camera folder in the COLMAP image record. Keep extra calibration images outside the numbered image folders.

For training, supply point cloud PLYs in `pcds/` named after the frame images in the camera whose folder name sorts first (for example `pcds/000000.ply`). Use the same zero padding as that camera. Seed files can cover a subset of instants. If no timed seed is supplied, LFS uses the existing COLMAP sparse points at the first active instant. Captures without seed points can still be previewed. Open4DGS keyframe NPZ files need their colored points exported to PLY before training in LFS.

The Scene tree groups observations under their physical camera. Each observation carries its own capture time, so one camera group can contain views from many instants. Training switches apply to the camera group. Changing a child observation's training switch selects or deselects the whole group. The observations from different cameras that share a capture time form the synchronized multiview input to a training step.

Open the **Training** panel and choose the desired strategy and renderer. In Auto mode, the proposed total is `max(6,000, 100 × active capture times)`. Views captured at the same time count once. For example, 24 active capture times propose 6,000 steps, while 74 propose 7,400. The GUI recalculates the proposal when the active camera selection changes.

Each optimizer step trains the synchronized active views for one sampled capture time. The trainer may visit capture times in a different order over successive steps. The total step count is the run's optimizer update budget across the sequence, not a count that restarts for every capture time. The normal static dataset Auto proposal remains based on image count, with a 30,000 step minimum. An explicit CLI iteration limit takes precedence. Changing the iteration limit for the loaded temporal trainer keeps that strategy on a manual budget until you select Auto again. The CLI temporal training options and constraints are listed in the [CLI guide](../cli.md#train-a-synchronized-multiview-capture).

## Load an animated temporal PLY

Import a temporal PLY like another PLY splat. LichtFeld detects the motion properties and capture interval in its header and presents it as one animated scene object. It does not need a numbered-frame sequence manifest. Open the Sequencer to scrub or play the object's capture time.

A temporal PLY stores the animated Gaussian data in one file. It is not a set of independently editable static frames. A sequence of static PLYs is described below. Temporal PLY conversion, project export limits, and the reader capability are covered in the [CLI guide](../cli.md#preserve-a-temporal-splat-in-a-project).

Import or drop an Animated SOG (`.asog`) file to play it as one animated scene object. Save the scene as `.licht` to retain its motion and clip intervals. To export a compatible animated splat with a recorded frame rate, select it and choose **ASOG (.asog)** in the export panel. See the [CLI guide](../cli.md#convert-animated-sog-assets) for supported profiles and conversion limits.

## Operations with temporal splats

Copy and paste selected Gaussians to create a new splat with the selected trajectories and playback timing. When a selection spans multiple sources and includes a temporal splat, paste creates a separate node for each source and keeps their world transforms. One Undo reverses the paste. Copying Gaussians from a numbered PLY sequence uses the visible frame and creates a static splat.

LichtFeld can render and play a temporal splat in the viewport. Several operations require a static splat and reject a temporal one:

- **Collision generation** requires a static splat.
- **Splat simplification** cannot use a temporal splat as its source.
- **VR** is unavailable while a temporal splat is visible.
- **Video export** and **Gallery publication** reject scenes containing visible temporal splats.
- **Splat export** supports temporal data in PLY when exporting one temporal model. Formats that cannot store motion do not preserve the animation. Converting a `.licht` project to temporal PLY requires one visible temporal splat with no LOD hierarchy, noise infill, or active crop. Supported project transforms are applied to the motion; transforms that cannot preserve it are rejected.

These restrictions apply to an animated temporal splat. A numbered PLY sequence instead contains independent static frames. The **Mesh to Splat** tool converts a mesh input to a splat; it does not convert an animated splat to a mesh. LFS does not currently provide a temporal-splat-to-mesh conversion.

## Load a numbered PLY sequence

Drop a sequence folder or numbered PLY files onto LichtFeld Studio. The import dialog provides these choices:

- **Import as sequence** uses the selected detected filename group. The dialog also lets you edit its playback FPS.
- **Import single splat** is available when you drop one PLY file.
- **Import separate splats** is available when the drop contains multiple PLY files.
- **Cancel** leaves the current scene unchanged.

Importing as a sequence replaces the current scene. The drag detector sorts numbered filenames numerically. A folder opened from the Sequencer's PLY menu also uses numeric filename ordering. `sequence.json` is optional. Its FPS is used only when its listed PLY filenames and frame count match the files detected in sequence order; it does not reorder the files. Otherwise, the dialog value or current sequence FPS is used. The accepted rate is 1–240 FPS.

The Sequencer's FPS field controls the sequence playback rate. Scrubbing selects a static frame from the collection. By comparison, scrubbing a temporal PLY deforms the same animated object at its selected capture time.

To play several numbered PLY sequences together, load the first one normally. In the sequencer's PLY menu, choose **Add PLY Sequence** for each additional source. Drag and drop continues to use the normal replacement workflow. MCP clients can pass `append: true` to `sequencer.load_ply_sequence`.

Select an animated source to show its viewport transport. Each source has its own frame, play/pause, loop and reverse controls. The FPS field in the viewport changes that preview's rate. The primary sequence's FPS in the sequencer remains the project rate. The preview rate and playback state apply to the current session. Added sequences start in loop mode. A reopened added sequence starts paused at its saved visible frame. A `.licht` project keeps the primary sequence and references to added sequences, so keep their source folders available when reopening it. Use filenames without colons or backslashes for numbered sequences. To retry a missing frame after restoring the source file, seek to it explicitly.

Video export requires hiding added numbered sources and any temporal splats. Support for animating those sources in exported video is separate from viewport playback. Projects containing streamed frame bindings require a version of LichtFeld Studio that understands those bindings.

To create numbered static PLYs from a temporal splat, use `convert --sequence-fps`. This samples the motion into standalone PLY files and writes a `sequence.json` with the frame rate and order. The command and its limits are described in [Sample a temporal model as numbered PLY files](../cli.md#sample-a-temporal-model-as-numbered-ply-files).
