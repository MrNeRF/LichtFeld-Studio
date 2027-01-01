---
title: Editor, Viewport, Shaders & VR
description: Edit splats with precision selection, symlog depth boxes, alignment, AprilTag scaling, and histogram cleanup; render cinematic DoF, fog, Slang user shaders, OpenXR VR, and themes v2 in v0.5.5.
section: "workflows"
order: 4
version: "0.5.5"
summary: Editing tools, camera optics & DoF, OpenXR VR, Walk mode, Gamepad, Slang shaders, Themes v2, and ecosystem panels.
---

# Editor, Viewport, Shaders & VR

LichtFeld Studio's Vulkan viewport pairs interactive editing and inspection tools with physical camera optics, real-time Slang splat shaders, OpenXR VR with hand tracking, Walk-mode collision navigation, and project/asset management.

## Editing & Inspection Tools

Hold **Ctrl** and move the wheel over a numeric control to adjust it in steps. Use the wheel on its own to scroll the panel. Finish any active text edit before stepping the field, except in keyframe dialogs where you can step the draft while editing. For actions that require confirmation, such as applying Scale Distance or creating a project, the wheel updates the field and the action waits for confirmation.

### Precision Selection & Symlog Depth Box

Activate **Select** (`1`) to isolate Gaussians with eight selection modes:

- **Screen-space tools**: **Centers** (paint brush, adjustable radius `1–500 px`), **Rectangle**, **Polygon**, **Lasso**, and **Rings** (selectable splat rings).
- **Attribute & 3D volume tools**: **Color selection** (`select_by_color` matching SH0 base colors within a threshold), **Box selection**, and **Sphere selection**.
- **Symlog Depth Box (Depth Filter)**: Constrains selection (and optional dimming/hiding outside the depth box) to a 3D near/far slice in the active camera's frame (`0` to `1000` scene units in perspective; negative near distances supported in orthographic views). Both sliders share a smooth **symlog curve** anchored to scene scale so millimeter edits near the camera and long-range sweeps share fine precision. In split-view mode, the panel you select in owns the depth filter independently.
- **Crop filter & node scope**: Toggle **Crop Filter** to intersect selections with the active crop box/ellipsoid, or restrict selections to the currently selected scene nodes.

![Brush selection tool highlighting targeted Gaussians with live brush radius preview](../assets/editor-brush-selection.webp)

![Polygon selection tool with editable vertices and live modifier shortcuts](../assets/editor-polygon-selection.webp)

![Ring selection isolating oversized transparent floaters by outer Gaussian ring](../assets/editor-ring-selection.webp)

![Depth box frustum constraining selection to a specific depth slice](../assets/editor-depth-box.webp)

### Polygon Crop, Transform, Mirror & Alignment

- **Crop Box, ROI & Polygon Crop**: Use the **Crop** and **ROI** tools on point clouds and splats to isolate regions non-destructively (or delete/crop inside or outside a drawn polygon selection).
- **Transform & Mirror (`2`–`5`)**: Translate (`2`), Rotate (`3`), Scale (`4`), and **Mirror** (`5`) selected splats in place across the X (YZ plane), Y (XZ plane), or Z (XY plane) axis around the selection centroid—transforming positions, quaternion rotations, and spherical-harmonics coefficients consistently.
- **3-Point Alignment (`6`)**: Pick three surface points directly on a splat to align the scene cleanly to the world axes and ground plane (forces the reference grid on during picking and supports undo).

![Multi-splat composition with interactive transform gizmo across multiple scene nodes](../assets/editor-multi-transform.webp)

![Three-point ground alignment snapping the scene up-axis with live edge measurements](../assets/editor-align-ground.webp)

### Real-World Metric Scaling (Measured Distance & AprilTags)

Bring arbitrary SfM reconstructions to true metric scale using either:

1. **Scale Distance Tool (`7`)**: Pick two points on a known physical span in the viewport and enter the measured real-world distance to uniformly scale the scene.
2. **AprilTag Multi-View Calibration**: Automatically detect AprilTags across your dataset cameras (`detect_scene_apriltags` in Python or the Scale/Calibration UI), triangulate tags seen with sufficient parallax and low reprojection error, and solve/apply metric scene scale from known tag sizes or inter-tag distance constraints.

### Histogram Analysis & Floater Cleanup

Open the docked **Histogram** panel to inspect distributions of Gaussian attributes across the visible scene (computed off the UI thread on snapshots):

- **Metrics**: `Opacity`, `Position X/Y/Z`, `Scale X/Y/Z`, `Scale Max`, `Volume`, `Anisotropy` (`max/min` scale—high values pinpoint spiky needle floaters), `Effective Rank` (`erank`: `1` = line-like, `2` = sheet-like, `3` = sphere-like), and `Distance` from the splat center.
- **1D & 2D Filtering**: Zoom/brush ranges directly on the histogram (or compare two metrics in 2D) to select and delete transparent dust, distant sky floaters, or oversized blobs cleanly with full Undo support.

![Bottom-docked Gaussian Analysis Histogram inspecting opacity distribution and range of interest](../assets/editor-histogram.webp)

### Split-View, Ground-Truth Compare, Splat Simplify & LOD

![Interactive split-view comparison inspecting alignment between two splat models](../assets/editor-split-compare.webp)

- **Split-View & GT Compare**: Compare two models, rendering modes, or a trained model directly against its original dataset camera photos (using per-camera `GTRenderCamera` framing, optional GT loss heatmap overlay, and synced or independent camera controls).
- **Splat Simplify**: Open the **Splat Simplify** panel to decimate a static splat to a target Gaussian count (`simplify_target`), controlling `simplify_lod_base` and `simplify_opacity_prune_threshold` with live progress reporting.
- **Streaming LOD Hierarchies**: For `.rad` LOD assets, configure `lod_max_splats` (default `2.5M`), `lod_render_scale`, gaze/cone foveation (`lod_cone_foveation`, inner/outer cone angles), out-of-core VRAM page pool (`lod_pool_vram_fraction`), smooth `lod_fade_frames` transitions, and `lod_debug_mode` coloring in the **Rendering** panel.

## Viewport, Camera Optics, FX & VR

### Tiled Near/Far Depth of Field, Ortho DoF & Aperture-Sampled Export

LichtFeld Studio shares one physical thin-lens optical model (`CameraOptics`) across interactive viewport rendering and video/image export:

- **Viewport Tiled DoF**: Multi-pass RGBA16F near-field, far-field, and background pyramid blur driven by `focal_length_mm`, `aperture_fstop`, `focus_distance` (with optional `show_focus_point` indicator), and `lens_scene_units_per_meter`.
- **Orthographic DoF**: Works seamlessly in orthographic projection by matching the equivalent ray slope `M / (2 × f-stop)` and shearing parallel rays around the focus plane.
- **Aperture-Sampled Export**: When rendering high-quality stills or Sequencer video with DoF enabled, LichtFeld can evaluate a deterministic **60-sample clipped 8×8 entrance-pupil lattice**, shifting the camera across the pupil (or shearing orthographic rays) while keeping the focus plane locked for artifact-free bokeh and semi-transparent foreground overlap.

### Chromatic Aberration, Atmospheric Haze & Drifting Fog

Configure cinematic post-effects in the **Rendering** panel (persisted in `.licht` sessions and rendered in exports):

- **Chromatic Aberration**: Enable `chromatic_aberration_enabled` and adjust `chromatic_shift`, `chromatic_edge_bias`, and `chromatic_reverse` (swaps red/blue fringe directions).
- **Haze & Drifting Fog**: Enable `haze_enabled` and tune `haze_strength`, `haze_visibility`, and `haze_start` for uniform depth fog. Raise `haze_variation` (`0–100%`) to introduce spatial density clouds controlled by `haze_scale`, `haze_turbulence`, `haze_direction`, and `haze_speed` (`0–100%`, zero for still air; positive values animate drifting fog along the timeline).

### Stochastic Rendering

Switch **Rendering → Quality & Performance → Advanced → Transparency** between three modes (`lf.get_render_settings().transparency_mode`):

| Mode | Value | Behavior & Trade-offs |
| --- | --- | --- |
| **Alpha Blend** *(default)* | `"alpha_blend"` | Sorts and alpha-blends every splat. |
| **Stochastic** | `"stochastic"` | Order-independent white-noise visibility sampling; averages up to `stochastic_max_frames` (default `16`, max `1024`) while the camera rests (~32 B/px). |
| **SteadySplats** | `"steady_splats"` | Spatiotemporal blue-noise + 4-neighbor spatial resampling + Catmull-Rom depth-reprojected temporal accumulation (~96 B/px). Pairs with training-time [`--color-variance-weight`](/docs/workflows/training-and-optimization/#masks-noise-infill-and-detail-losses) for low-noise motion. |

> **Note:** Stochastic modes apply to non-LOD 3DGS views and automatically fall back to alpha blending for 3DGUT, depth views, meshes, camera frustums, selection overlays, and exports.

### OpenXR VR & Tracked Hands

Connect any Vulkan-capable OpenXR headset (SteamVR, Monado, Oculus/Meta Link, etc.) to enter stereoscopic VR directly from the desktop camera pose:

- **Late-Join Support**: If no headset is connected at launch, LichtFeld requests the OpenXR late-join Vulkan extensions so plugging in a headset later works without restarting. Between VR sessions the runtime is released cleanly so SteamVR does not mark LichtFeld as permanently running.
- **Tracked Hands (`XR_EXT_hand_tracking`)**: Renders 26-joint tracked hands (`XR_HAND_JOINT_COUNT_EXT`, 2 cm to 20 m range) with visual state feedback when gripping/moving the scene (`show_hands`), alongside recenter, snap turn, and configurable movement speed (meters/second).
- **Desktop Mirror**: Mirrors the left eye live to the desktop window while the headset paces stereo rendering.

### Walk Mode, Collision Volumes & Gamepad Navigation

- **Collision Volumes & Walk Mode**: Generate a sparse voxel collision child for any static splat via **Tools → Collision** (up to 64M sparse records; Auto targets 8M surface samples; preview opacity defaults to 40%) or `LichtFeld-Studio voxelize`. Switch the camera toolbar to **Walk** to navigate with ground support, clearance checks, and ledge stopping. Export collision pairs as SuperSplat v1.1 (`.voxel.json` + `.voxel.bin`).
- **Gamepad Navigation**: Open **Preferences → Input → Gamepad** to drive any camera mode (including Walk and Sequencer keyframe capture) with any SDL3-mapped controller. Supports per-mode assignment overrides, named profiles with SDL model GUID auto-association, live **Test inputs** diagnostics, and idle handle release when disabled.

### Sequencer & Headless Video Export

Build keyframed camera trajectories in the **Sequencer** (supporting smooth spline playback, keyframe shortcuts, Custom reveal clips, DoF/atmosphere interpolation, and Slang shaders) and export `.mp4` video from the GUI or headlessly from a JSON camera path:

```bash check="cli" title="Render a saved JSON camera path headlessly to 1080p60 MP4"
LichtFeld-Studio --headless \
  --render-camera-path ./paths/flythrough.json \
  --render-load ./output/splat_30000.ply \
  --render-output ./renders/flythrough.mp4 \
  --render-width 1920 \
  --render-height 1080 \
  --render-fps 60 \
  --render-crf 18
```

## User Splat Shaders (Slang ABI v1)

User splat shaders transform how Gaussians render in the viewport and rendered images/video without mutating the underlying Gaussian tensors or geometry exports. In LichtFeld Studio v0.5.5, user shaders are authored in **Slang** (`import lfs;`), compiled on demand by the embedded Slang compiler, and persisted inside the `.licht` `SHDR` chapter.

Open the **Editor**, choose **Shader**, pick a target (**Global**, a specific **Node**, or **Custom Reveal**), write your `effect(...)` function, and click **Run**.

### ABI v1 Entry Point & Structures

Every shader imports `lfs` and defines `LfsElement effect(LfsElement e, LfsContext ctx)` or `LfsElement effect(LfsElement e, LfsContext ctx, Params p)`:

- **`LfsElement`**: Mutable `position` (world space), `scale`, `rotation` (quaternion `w,x,y,z`), `color` (linear view-dependent RGB before display tonemapping), `opacity` (raw opacity), `normal`; read-only `index`, `objectId`, `kind`.
- **`LfsContext`**: `time` (scene timeline seconds—advances on playback, scrubbing, and export), `progress` and `softness` (Custom reveal clip parameters), `boundsMin`/`boundsMax`, `center`/`radius`, `objectToWorld`, `worldToView`, `cameraPosition`, `cameraIntrinsics`, `imageSize`, and low-level `param(slot)`.
- **Built-in helpers (`lfs_helpers`)**: `lfs_hash(p)`, `lfs_noise(p)`, `lfs_ease(t)`, `lfs_hsv_to_rgb(hsv)`, `lfs_rgb_to_hsv(rgb)`, and `lfs_reveal_mask(position, ctx)`.
- **Editable UI parameters**: Tag `float`, `float2`, `float3`, or `float4` fields inside `struct Params` with `[LfsParam(min, max, initial)]` (up to 16 parameter slots).
- **Execution order & limits**: Shaders execute in **Global → Node → Custom Reveal** order, with up to **8 distinct bound assets** simultaneously. Compilation errors retain the last working program in the current session without deleting Custom timeline clips.

### Example 1: Camera-Distance Depth Tint Shader

```glsl snippet="shaders/depth-tint.glsl" exec="shader" title="Camera-distance depth tint user shader (Slang ABI v1)"
```

### Example 2: Timeline Radial Opacity Pulse & Reveal Shader

```glsl snippet="shaders/opacity-pulse.glsl" exec="shader" title="Timeline opacity pulse & reveal user shader (Slang ABI v1)"
```

### Controlling Shaders from Python

Create, bind, compile-wait, and animate shader parameters programmatically via `lf.shaders` and `lf.ui.set_reveal_clip`:

```python check="typecheck" title="Compile, bind, and tweak a user splat shader from Python"
import lichtfeld as lf

source = """import lfs;
struct Params {
    [LfsParam(0.0, 1.0, 0.5)] float strength;
};
LfsElement effect(LfsElement e, LfsContext ctx, Params p) {
    e.color *= p.strength;
    return e;
}
"""

asset = lf.shaders.set_source(source, name="Dimmer")
shader_id = str(asset["shader_id"])
lf.shaders.bind(shader_id, {"kind": "global"})
state = lf.shaders.wait(shader_id, timeout_ms=30000)
if state.get("outcome") == "applied":
    lf.shaders.set_param(shader_id, "strength", 0.75)

# Bind as a Custom reveal clip on the sequencer timeline (effect 12)
lf.ui.set_reveal_clip({
    "start": 0.0,
    "end": 3.0,
    "softness": 0.2,
    "effect": 12,
    "shader_id": shader_id,
})
```

> **Note:** Portable and Gallery publications omit `SHDR` shader assets, drafts, and Custom reveal clips (preserving all other timeline tracks and displaying a notice/warning). Keep the original `.licht` project to retain editable shaders.

## Themes v2

LichtFeld Studio ships built-in theme families (**LichtFeld**, **Signal** with *Night*/*Day* variants, and dark-only **Graphite**) selectable from **Preferences → Appearance → Theme** or **View → Theme**, alongside global **Viewport controls** presentation (**Solid**, **Translucent**, and Vulkan **Frosted glass**) and OS-aware **Auto** mode.

Theme schema **v2** groups related `dark` and `light` variants into one JSON family file with optional `shared` defaults and optional `gradients` (`window_body`, `panel_body`, `window_title`, `section_header`, `section_header_hover`, `progress`, `scrubber_track`, `scrubber_fill`, `histogram_*`). Missing properties automatically inherit from `fallback` (`"dark"` or `"light"`).

```json snippet="configs/theme-v2.json" exec="config-theme" title="Theme family v2 JSON definition (theme-v2.json)"
```

During development, register custom theme files in `src/visualizer/gui/assets/themes/manifest.json`—both the manifest and family JSON hot-reload live without restarting. See the [Configuration Reference](/docs/reference/configuration/) and [RmlUI & UI Styling](/docs/python/rmlui-and-ui/) for RCSS theme tokens (`@{border}`, `@{primary}`, `@{radius.control}dp`, `@{stroke.normal}dp`).

## Ecosystem Panels

### Asset Manager & Portal / Gallery Sync

- **Asset Manager**: Browse UUID-identified `.licht` projects in grid, list, or gallery view with live metadata inspection, disk-size reporting, thumbnails, and file watching.
- **Portal & Gallery Sync**: Connect a LichtFeld Portal account directly inside the Asset Manager to publish scenes, track publication status (`Published`, `Needs Attention`), verify storage quotas, and sync gallery covers and scene revisions.

### Plugin Marketplace

Open the **Plugin Marketplace** floating panel to browse curated catalog entries, inspect required `v0.5.5` plugin capabilities, and install, update, or remove plugins with SHA-256 checksum verification and isolated virtual-environment dependency syncing. You can also scaffold, list, and validate local plugins from the CLI (`LichtFeld-Studio plugin create|list|check`)—see the [Plugin Developer Guide](/docs/guide/).

### External Training Previews

Open the **External training** tab on an empty or model scene to observe a live navigable Gaussian preview streamed from another local training process—such as the LichtFeld Blender extension or a standalone training script that enables the local snapshot publisher:

```python check="syntax" title="Opt into local External Training preview snapshots in a training script"
from lichtfeld_sessions.publisher import install

install(dataset="/path/to/dataset", limit=100_000, degree=1, interval=2.0)
```

Pass that script to a training run with `--python-script`. The observer renders read-only live snapshots (including 4DGS `frame_index`/`capture_seconds` labels) without modifying project saves or undo history; once training finishes, click **Import saved model** to load the full-quality trained `.ply` as an independent editable splat.
