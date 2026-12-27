---
title: "MCP Server Reference"
description: "Connect AI agents and automation clients to LichtFeld Studio 0.5.5 via the embedded HTTP MCP server, with all 167 tools and 33 resources."
section: "reference"
order: 2
version: "0.5.5"
badge: "167 Tools"
summary: "Client setup, discovery-first workflows, and the complete v0.5.5 catalog of 167 MCP tools and 33 resources."
---

LichtFeld Studio `0.5.5` embeds a native **Model Context Protocol (MCP)** server directly inside the GUI application. It exposes **167 tools** and **33 state resources** over HTTP JSON-RPC so coding agents, desktop AI clients, and custom scripts can inspect scenes, drive training, run selections, author user shaders, and export assets with shared undo/redo history.

## Transport & Security Model

![LichtFeld Studio 0.5.5 MCP architecture connecting clients over stdio bridge or localhost HTTP to 167 tools and 33 resources](../assets/mcp-architecture.svg)

- **Default endpoint:** `http://127.0.0.1:45677/mcp` (starts automatically with the GUI; unavailable in `--headless` mode).
- **Per-launch port isolation:** Start a second GUI instance with `--mcp-port=45678` (does not modify the saved preference).
- **Wire naming rule:** Internal dotted names such as `scene.load_dataset` are normalized on the MCP wire by replacing `.` with `_` (`scene_load_dataset`). Both `tools/list` and `tools/call` use the underscored name.
- **Network exposure:** Loopback connections from local clients require no token. If you explicitly bind to the local network (`0.0.0.0`) in **Preferences → MCP**, remote clients must send `Authorization: Bearer <token>` (copied from MCP Preferences).
- **Safe mode:** Launching with `--safe-mode` (or `LFS_SAFE_MODE=1`) forces both the MCP listener and opt-in request logging off for that process without overwriting saved settings.
- **Shortcuts:** `Ctrl+Shift+M` toggles MCP server power; `Ctrl+Shift+N` toggles loopback vs. local-network bind scope.

```bash check="cli"
# Launch a dedicated GUI instance on an alternate MCP port
LichtFeld-Studio --mcp-port=45678
```

## Connecting MCP Clients

| Client | Transport Path | App Lifecycle |
| --- | --- | --- |
| **Claude Code / Streamable HTTP clients** | Direct HTTP (`http://127.0.0.1:45677/mcp`) | Launch LichtFeld Studio yourself |
| **Claude Desktop** | `npx mcp-remote` stdio proxy (`--allow-http`) | Launch LichtFeld Studio yourself |
| **In-repo coding agents (`.mcp.json`)** | `scripts/lichtfeld_mcp_bridge.py` (`Content-Length` stdio bridge) | Bridge launches LichtFeld Studio on demand |

### Direct HTTP (Claude Code & HTTP Clients)

```bash check="none" reason="External Claude Code CLI registration command"
claude mcp add --transport http lichtfeld http://127.0.0.1:45677/mcp
```

Verify a running GUI listener directly with `curl`:

```bash check="none" reason="External HTTP JSON-RPC liveness probe"
curl -s -X POST http://127.0.0.1:45677/mcp \
  -H "content-type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

### Claude Desktop (`mcp-remote`)

Claude Desktop requires `https://` for native connectors and newline-delimited JSON for stdio servers, so connect via [`mcp-remote`](https://www.npmjs.com/package/mcp-remote) in `claude_desktop_config.json` (on Windows, use `"command": "cmd"` with `"/c"` prepended to `args`):

```json snippet="mcp/claude-desktop-config.json" exec="config-json" title="Claude Desktop MCP configuration (Linux/macOS)"
```

### In-Repo stdio Bridge (`scripts/lichtfeld_mcp_bridge.py`)

Coding agents running inside a checkout of `MrNeRF/LichtFeld-Studio` can use the root `.mcp.json`, which runs `scripts/lichtfeld_mcp_bridge.py`. The bridge pings the HTTP endpoint, launches the local binary on demand if unreachable, and forwards `Content-Length`-framed stdio JSON-RPC messages to HTTP. When targeting a network-bound instance, pass `LFS_MCP_ENDPOINT` and `LFS_MCP_TOKEN`.

## Discovery-First Bootstrap Workflow

Follow this sequence in every agent session instead of guessing IDs or polling blindly:

1. Call `initialize` and inspect `serverInfo.version` to confirm which build answered.
2. Call `resources/list` and `tools/list` once.
3. Read `lichtfeld://runtime/catalog`, `lichtfeld://runtime/state`, and `lichtfeld://scene/state` (plus `lichtfeld://ui/state` for GUI tasks).
4. Invoke tools with explicit arguments and track long-running work (`training.main`, `editor.python`, `import.dataset`, `export.scene`, `export.video`, `operator.modal`, `shader.compile`, `apriltag.scan`) using `runtime_job_wait`, `runtime_job_describe`, and `runtime_events_tail`.

## Verified End-to-End MCP Workflows

Each workflow below is validated against the pinned `v0.5.5` MCP tool and resource schema.

### Inspect a Scene & Sample Gaussian Tensors

```json snippet="mcp/scene-inspect-workflow.json" exec="mcp" title="Bootstrap resources, load a PLY, inspect nodes, camera, and raw tensors"
```

### Load a Dataset, Train & Export

```json snippet="mcp/train-and-export-workflow.json" exec="mcp" title="Load a COLMAP dataset, start MRNF training, wait on runtime jobs, and export PLY + SPZ"
```

### Frame Camera, Capture Viewport & Select Gaussians

```json snippet="mcp/render-and-select-workflow.json" exec="mcp" title="Set camera view, capture PNG, run rectangle selection, and inspect undo history"
```

## Resources Catalog (All 33 Resources)

Static resources return current JSON or base64 PNG snapshots; prefix templates accept dynamic suffixes (such as `lichtfeld://runtime/jobs/training.main` or `lichtfeld://render/camera/0`).

| URI / Prefix | Kind | MIME Type | Description |
| --- | --- | --- | --- |
| `lichtfeld://editor/code` | Static resource | `text/x-python` | Current contents of the integrated Python editor |
| `lichtfeld://editor/output` | Static resource | `text/plain` | Captured output from the integrated Python editor console |
| `lichtfeld://editor/state` | Static resource | `application/json` | Current state of the integrated Python editor and console |
| `lichtfeld://gaussians/stats` | Static resource | `application/json` | Statistics about the current GUI scene Gaussian model |
| `lichtfeld://history/stack` | Static resource | `application/json` | Full undo and redo stacks for the shared GUI history service |
| `lichtfeld://history/state` | Static resource | `application/json` | Current undo/redo state for the shared GUI history service |
| `lichtfeld://operators/modal_state` | Static resource | `application/json` | Current modal operator state |
| `lichtfeld://operators/registry` | Static resource | `application/json` | Registered GUI operators with flags, schemas, and poll status |
| `lichtfeld://render/*` | Prefix template | `application/json` | Dynamic resource prefix lichtfeld://render/* |
| `lichtfeld://render/camera/*` | Prefix template | `application/json` | Dynamic resource prefix lichtfeld://render/camera/* |
| `lichtfeld://render/current` | Static resource | `image/png` | Base64-encoded PNG capture of the live viewport region only; excludes panels, toolbars, and other window UI |
| `lichtfeld://render/window` | Static resource | `image/png` | Base64-encoded PNG capture of the full composited app window, including the live viewport, panels, toolbars, and GUI overlays |
| `lichtfeld://runtime/catalog` | Static resource | `application/json` | Discoverable runtime jobs, event types, and resource URIs |
| `lichtfeld://runtime/events` | Static resource | `application/json` | Recent retained runtime events |
| `lichtfeld://runtime/events/*` | Prefix template | `application/json` | Dynamic resource prefix lichtfeld://runtime/events/* |
| `lichtfeld://runtime/jobs` | Static resource | `application/json` | Normalized runtime jobs without large output snapshots |
| `lichtfeld://runtime/jobs/*` | Prefix template | `application/json` | Dynamic resource prefix lichtfeld://runtime/jobs/* |
| `lichtfeld://runtime/state` | Static resource | `application/json` | Normalized runtime job summary plus retained runtime event count |
| `lichtfeld://scene/nodes` | Static resource | `application/json` | All nodes from the shared GUI scene |
| `lichtfeld://scene/selected_nodes` | Static resource | `application/json` | Currently selected nodes from the shared GUI scene |
| `lichtfeld://scene/state` | Static resource | `application/json` | Current training state snapshot (iteration, loss, gaussians) |
| `lichtfeld://selection/current` | Static resource | `application/json` | Current Gaussian selection from the shared GUI scene |
| `lichtfeld://shaders/assets/*` | Prefix template | `application/json` | Dynamic resource prefix lichtfeld://shaders/assets/* |
| `lichtfeld://shaders/catalog` | Static resource | `application/json` | Copied shader service observation |
| `lichtfeld://shaders/state` | Static resource | `application/json` | Copied shader service observation |
| `lichtfeld://training/loss_curve` | Static resource | `application/json` | Training loss history |
| `lichtfeld://ui/menus` | Static resource | `application/json` | Top-level menus, nested item trees, and flat action lists |
| `lichtfeld://ui/menus/*` | Prefix template | `application/json` | Dynamic resource prefix lichtfeld://ui/menus/* |
| `lichtfeld://ui/panels` | Static resource | `application/json` | Registered UI panels across all spaces |
| `lichtfeld://ui/panels/*` | Prefix template | `application/json` | Dynamic resource prefix lichtfeld://ui/panels/* |
| `lichtfeld://ui/state` | Static resource | `application/json` | Current active tool, operator, gizmo, and panel counts |
| `lichtfeld://ui/tools` | Static resource | `application/json` | Interactive UI tools with active state and availability |
| `lichtfeld://ui/tools/*` | Prefix template | `application/json` | Dynamic resource prefix lichtfeld://ui/tools/* |

## Tools Reference (All 167 Tools)

### Scene, Nodes, Exports & Crop Volumes (33 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `camera_group_remove_disabled` | **`camera_group`** (string) | Remove disabled direct cameras from a camera group in one undoable operation |
| `camera_selection_start` | — | Start a cancellable camera-group selection job. Blurry visually selects enabled cameras below the sharpness threshold; it does not change training flags. |
| `crop_volume_action` | **`action`** (string), **`role`** (string), `owner` (string), `owner_uuid` (string), `use_percentile` (boolean) | Fit, reset, delete or apply a pre-training ROI or Crop volume by role |
| `crop_volume_get` | **`role`** (string), `owner` (string), `owner_uuid` (string) | Inspect the pre-training ROI or Crop, or the ROI on the active training model, by owner and role |
| `crop_volume_set` | **`role`** (string), `enabled` (boolean), `half_depth` (number), `inverse` (boolean), `max` (array), `min` (array), `owner` (string), `owner_uuid` (string), `radii` (array), `rotation` (array), `scale` (array), `shape` (string), `translation` (array), `vertices` (array) | Edit the pre-training ROI or Crop volume without changing the other role |
| `scene_add_group` | **`name`** (string), `parent` (string), `parent_uuid` (string) | Create a new empty group node |
| `scene_delete_node` | — | Delete a scene node, optionally keeping its children attached to the parent |
| `scene_duplicate_node` | `name` (string), `uuid` (string) | Duplicate a scene node and its descendants |
| `scene_export_cancel` | — | Request cancellation of the managed scene export |
| `scene_export_collision` | **`path`** (string), **`uuid`** (string), `low_poly` (object) | Export a collision node UUID to a voxel JSON/binary pair or an `.obj` mesh; `low_poly` simplifies the mesh. Caller approves replacing existing files |
| `scene_preview_collision_mesh` | **`uuid`** (string), `low_poly` (object) | Add the low-poly mesh of a collision node to the scene, replacing the previous preview |
| `scene_export_colmap` | **`path`** (string), `format` (string), `source_path` (string) | Write the current scene camera and sparse point cloud transforms to COLMAP sparse files |
| `scene_export_html` | **`path`** (string), `include_provenance` (boolean), `node` (string), `nodes` (array), `sh_degree` (integer), `uuid` (string), `uuids` (array) | Export scene nodes to a standalone HTML viewer and return when the file is written |
| `scene_export_ply` | **`path`** (string), `include_provenance` (boolean), `node` (string), `nodes` (array), `sh_degree` (integer), `uuid` (string), `uuids` (array) | Start an asynchronous export of one or more scene nodes to PLY |
| `scene_export_rad` | **`path`** (string), `include_provenance` (boolean), `node` (string), `nodes` (array), `sh_degree` (integer), `uuid` (string), `uuids` (array) | Export scene nodes to RAD and return when the file is written |
| `scene_export_sog` | **`path`** (string), `include_provenance` (boolean), `node` (string), `nodes` (array), `sh_degree` (integer), `uuid` (string), `uuids` (array) | Export scene nodes to SOG and return when the file is written |
| `scene_export_spz` | **`path`** (string), `include_provenance` (boolean), `node` (string), `nodes` (array), `sh_degree` (integer), `uuid` (string), `uuids` (array) | Export scene nodes to SPZ and return when the file is written |
| `scene_export_ssog` | **`path`** (string), `chunk_count_k` (integer), `chunk_extent` (number), `chunk_min_k` (integer), `include_provenance` (boolean), `kmeans_iterations` (integer), `lod_levels` (integer), `lod_ratio` (number), `node` (string), `node_ids` (array), `nodes` (array), `sh_degree` (integer), `uuid` (string), `uuids` (array) | Export scene nodes to a PlayCanvas multi-LOD SSOG bundle or directory and return when published |
| `scene_export_status` | — | Report the status of the managed scene export worker |
| `scene_export_usd` | **`path`** (string), `include_provenance` (boolean), `node` (string), `nodes` (array), `sh_degree` (integer), `uuid` (string), `uuids` (array) | Export scene nodes to USD and return when the file is written |
| `scene_export_usdz_nurec` | **`path`** (string), `include_provenance` (boolean), `node` (string), `nodes` (array), `sh_degree` (integer), `uuid` (string), `uuids` (array) | Export one or more scene nodes to NuRec USDZ compatible with PLY_to_USD / Omniverse |
| `scene_generate_collision` | `auto_resolution` (boolean), `cleanup` (boolean), `max_gaussian_area` (number), `opacity` (number), `voxel_size` (number) | Voxelize exactly one selected loaded splat into a new undoable collision node; observe collision.main |
| `scene_get_selected_nodes` | — | Get the current shared node selection from the GUI scene |
| `scene_list_nodes` | `include_auxiliary` (boolean), `include_hidden` (boolean) | List scene nodes visible to the shared GUI scene |
| `scene_load_checkpoint` | **`path`** (string) | Load a training checkpoint (.resume file) |
| `scene_load_dataset` | **`path`** (string), `images_folder` (string), `max_iterations` (integer), `min_track_length` (integer), `output_path` (string), `strategy` (string) | Load a COLMAP dataset or a synchronized COLMAP timestamp file for training/viewing |
| `scene_load_ply` | **`path`** (string) | Load a splat file for viewing, including SSOG (.ssog, lod-meta.json) |
| `scene_merge_group` | `name` (string), `uuid` (string) | Merge the splat children of a group into a single splat node |
| `scene_rename_node` | **`new_name`** (string), `old_name` (string), `uuid` (string) | Rename a scene node |
| `scene_reparent_node` | `name` (string), `parent` (string), `parent_uuid` (string), `uuid` (string) | Reparent a scene node under another node or move it to the root |
| `scene_save_ply` | **`path`** (string), `include_provenance` (boolean) | Save current model as a PLY file |
| `scene_select_node` | `mode` (string), `name` (string), `uuid` (string) | Change the shared GUI node selection |
| `scene_set_node_locked` | **`locked`** (boolean), `name` (string), `uuid` (string) | Lock or unlock a scene node for editing |
| `scene_set_node_visibility` | **`visible`** (boolean), `name` (string), `uuid` (string) | Show or hide a scene node using the same command path as the UI |

### Training & Session Control (11 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `session_pause` | — | Pause training in the current runtime |
| `session_request_stop` | — | Stop training in the current runtime |
| `session_resume` | — | Resume training in the current runtime |
| `training_ask_advisor` | `camera_index` (integer), `include_render` (boolean), `problem` (string) | Ask an LLM for training advice based on current state and render |
| `training_get_last_error` | — | Get the most recent training failure as a structured error envelope, or null if none. During an active run this may briefly differ from the legacy 'last_error' string surface. |
| `training_get_loss_history` | `last_n` (integer) | Get training loss history |
| `training_get_state` | — | Get current training state snapshot |
| `training_list_operations` | — | List all available CommandCenter operations |
| `training_params_get` | `advanced_only` (boolean) | Read the training parameters for the next run, with type, range, options and whether each is advanced or applies live |
| `training_params_set` | **`values`** (object) | Set training parameters by id, e.g. {"values": {"thin_structure_weight": 1.0}}. Options are passed by name. Live-update parameters also change a running training |
| `training_start` | — | Start training in the current runtime |

### Runtime Jobs, Events & Frame Ledger (7 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `runtime_events_clear` | `types` (array) | Clear retained runtime journal events, optionally limited to specific event types |
| `runtime_events_tail` | `max_events` (integer), `types` (array) | Read recent retained runtime events without creating an explicit subscription |
| `runtime_frame_ledger` | `reset` (boolean) | Read frame-demand counters, current holders, and the latest frame reasons |
| `runtime_job_control` | **`action`** (string), **`job_id`** (string), `include_output` (boolean), `output_max_chars` (integer), `output_tail` (boolean) | Apply a normalized control action to a runtime job |
| `runtime_job_describe` | **`job_id`** (string), `include_output` (boolean), `output_max_chars` (integer), `output_tail` (boolean) | Describe one normalized runtime job, including output snapshots when available |
| `runtime_job_list` | `include_output` (boolean), `output_max_chars` (integer), `output_tail` (boolean) | List normalized long-running runtime jobs and their current status |
| `runtime_job_wait` | **`job_id`** (string), `include_output` (boolean), `output_max_chars` (integer), `output_tail` (boolean), `poll_interval_ms` (integer), `timeout_ms` (integer), `until` (string) | Poll a runtime job until it becomes active, inactive, or changes state/output |

### Camera & Viewpoint Control (5 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `camera_get` | — | Get the current interactive viewport camera state |
| `camera_go_to_dataset_camera` | `node` (string), `uid` (integer) | Move the interactive viewport to a dataset camera by UID or camera node name |
| `camera_list` | — | List dataset camera nodes currently available in the shared GUI scene |
| `camera_reset` | — | Reset the interactive viewport camera to its saved home position |
| `camera_set_view` | **`eye`** (array), **`target`** (array), `fov_degrees` (number), `up` (array) | Set the interactive viewport camera by eye/target/up, with optional FOV override |

### Viewport Capture & Render Settings (4 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `render_capture` | `camera_index` (integer), `height` (integer), `width` (integer) | Capture the current scene. Omit camera_index to grab the live viewport region only; pass camera_index to render a dataset camera's view (its pose and vertical field of view; the viewport renders lens cameras as pinhole). Scenes with no Gaussian or point-cloud content (meshes and environment backgrounds alone) are composited straight into the window, so their capture is cropped from it and includes any viewport overlays such as the axis gizmo and floating toolbars. |
| `render_capture_window` | `height` (integer), `panel_id` (string), `width` (integer) | Capture the current composited app window, including panels, toolbars, and GUI overlays. Pass panel_id to capture an open native floating panel window instead. |
| `render_settings_get` | — | Read the current viewport render settings |
| `render_settings_set` | `antialiasing` (boolean), `aperture_fstop` (number), `background_color` (array), `depth_filter_enabled` (boolean), `depth_filter_far` (number), `depth_filter_max` (array), `depth_filter_min` (array), `depth_filter_near` (number), `depth_filter_rotation` (array), `depth_filter_translation` (array), `depth_of_field` (boolean), `environment_exposure` (number), `environment_map_path` (string), `environment_mode` (integer), `environment_rotation_degrees` (number), `focal_length_mm` (number), `focus_distance` (number), `hide_disabled_camera_frustums` (boolean), `hide_outside_depth_box` (boolean), `lens_scene_units_per_meter` (number), `point_cloud_mode` (boolean), `ppisp` (object), `ppisp_exposure` (number), `raster_backend` (string), `render_scale` (number), `scene_upscaler` (string), `scene_upscaler_preset` (string), `selection_outline` (boolean), `selection_outline_color` (array), `selection_outline_holes` (boolean), `selection_outline_opacity` (number), `selection_outline_threshold` (number), `selection_outline_width` (number), `show_camera_frustums` (boolean), `show_crop_box` (boolean), `show_ellipsoid` (boolean), `show_focus_point` (boolean), `show_grid` (boolean), `stochastic_max_frames` (integer), `transparency_mode` (string), `use_crop_box` (boolean), `use_ellipsoid` (boolean) | Update one or more viewport render settings |

### Gaussian Selection (9 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `selection_brush` | **`x`** (number), **`y`** (number), `camera_index` (integer), `mode` (string), `radius` (number) | Select Gaussians near a screen point using a brush radius |
| `selection_by_description` | **`description`** (string), `camera_index` (integer) | Select Gaussians by natural language description using LLM vision |
| `selection_clear` | — | Clear all selection |
| `selection_click` | **`x`** (number), **`y`** (number), `camera_index` (integer), `mode` (string), `radius` (number) | Alias for selection_brush |
| `selection_get` | `max_indices` (integer) | Get current selection (returns selected Gaussian indices) |
| `selection_lasso` | **`points`** (any), `camera_index` (integer), `mode` (string) | Select Gaussians inside a screen-space lasso path |
| `selection_polygon` | **`points`** (any), `camera_index` (integer), `mode` (string) | Select Gaussians inside a screen polygon |
| `selection_rect` | **`x0`** (number), **`x1`** (number), **`y0`** (number), **`y1`** (number), `camera_index` (integer), `mode` (string) | Select Gaussians inside a screen rectangle |
| `selection_ring` | **`x`** (number), **`y`** (number), `camera_index` (integer), `mode` (string) | Select the front-most Gaussian under a screen point using ring-mode picking |

### Raw Gaussian Tensors (2 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `gaussians_read` | **`fields`** (array), `indices` (array), `limit` (integer), `node` (string) | Read raw gaussian parameter tensors for a node and index set |
| `gaussians_write` | **`field`** (string), **`indices`** (array), **`values`** (array), `node` (string) | Write raw gaussian parameter tensor rows for a node and index set |

### Node Transforms & AprilTag Scaling (7 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `transform_detect_apriltags` | `active_cameras_only` (boolean), `family` (string), `max_hamming` (integer), `max_image_width` (integer), `max_reprojection_error_px` (number), `min_decision_margin` (number), `min_parallax_deg` (number), `min_views` (integer) | Start an AprilTag detection job; read results with runtime.job_describe for apriltag.scan |
| `transform_get` | `node` (string), `uuid` (string) | Inspect local and world transforms for a node or the current shared node selection |
| `transform_rotate` | **`value`** (array) | Rotate a node or the current shared node selection by visualizer-world XYZ Euler deltas in radians |
| `transform_scale` | **`value`** (array) | Scale a node or the current shared node selection by visualizer-world XYZ factors |
| `transform_scale_by_apriltags` | **`constraints`** (array), `active_cameras_only` (boolean), `apply_to_scene` (boolean), `family` (string), `inlier_absolute_threshold` (number), `inlier_relative_threshold` (number), `manifest_path` (string), `max_hamming` (integer), `max_image_width` (integer), `max_reprojection_error_px` (number), `min_decision_margin` (number), `min_inlier_ratio` (number), `min_inliers` (integer), `min_parallax_deg` (number), `min_views` (integer), `targets` (array) | Start an AprilTag scene calibration job; read results with runtime.job_describe for apriltag.scan |
| `transform_set` | `rotation` (array), `scale` (array), `translation` (array) | Set absolute visualizer-world transform components for a node or the current shared node selection |
| `transform_translate` | **`value`** (array) | Translate a node or the current shared node selection in visualizer-world coordinates |

### Legacy Crop Box Tools (5 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `crop_box_add` | `node` (string) | Add or reuse a crop box for a node in the shared GUI scene |
| `crop_box_fit` | `node` (string), `use_percentile` (boolean) | Fit a crop box to its parent node bounds |
| `crop_box_get` | `node` (string) | Inspect a crop box in the shared GUI scene |
| `crop_box_reset` | `node` (string) | Reset a crop box to default bounds and identity transform |
| `crop_box_set` | `enabled` (boolean), `inverse` (boolean), `max` (array), `min` (array), `node` (string), `rotation` (array), `scale` (array), `show` (boolean), `translation` (array), `use` (boolean) | Update crop box bounds, transform, or render toggles in the shared GUI scene |

### Ellipsoid Crop Tools (5 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `ellipsoid_add` | `node` (string) | Add or reuse an ellipsoid helper for a node in the shared GUI scene |
| `ellipsoid_fit` | `node` (string), `use_percentile` (boolean) | Fit an ellipsoid helper to its parent node bounds |
| `ellipsoid_get` | `node` (string) | Inspect an ellipsoid helper in the shared GUI scene |
| `ellipsoid_reset` | `node` (string) | Reset an ellipsoid helper to default radii and identity transform |
| `ellipsoid_set` | `enabled` (boolean), `inverse` (boolean), `node` (string), `radii` (array), `rotation` (array), `scale` (array), `show` (boolean), `translation` (array), `use` (boolean) | Update ellipsoid radii, transform, or render toggles in the shared GUI scene |

### Project Files (.licht) (5 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `project_compact` | — | Verify, compact, and atomically replace the active .licht master |
| `project_get_info` | — | Read the active project path, identity, generation, dirty chapters, and hydration state |
| `project_open` | **`path`** (string), `discard_changes` (boolean) | Transactionally open a .licht project and return once its interactive shell is ready |
| `project_save` | — | Append one explicit generation to the active .licht project |
| `project_save_as` | **`path`** (string) | Save the active project to a new .licht path and bind that path as the master |

### Dataset Inspection (1 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `dataset_get_info` | — | Inspect the current dataset/training scene metadata |

### Camera Sequencer & PLY Sequence Playback (18 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `sequencer_add_keyframe` | `eye` (array), `fov_degrees` (number), `show_sequencer` (boolean), `target` (array), `time` (number), `up` (array) | Add a keyframe at the current viewport camera, optionally setting the camera first |
| `sequencer_clear` | — | Clear all sequencer keyframes |
| `sequencer_delete_keyframe` | **`keyframe_id`** (integer) | Delete a keyframe from the shared sequencer timeline |
| `sequencer_get` | — | Inspect sequencer visibility, selected keyframe, and stable keyframe IDs |
| `sequencer_go_to_keyframe` | **`keyframe_id`** (integer), `show_sequencer` (boolean) | Move the viewport camera to a sequencer keyframe |
| `sequencer_load_path` | **`path`** (string), `show_sequencer` (boolean) | Load the sequencer camera path from JSON |
| `sequencer_load_ply_sequence` | **`directory`** (string), `append` (boolean), `fps` (number), `numbered_order` (boolean), `show_sequencer` (boolean) | Load an ordered PLY frame sequence from a directory for streaming playback |
| `sequencer_play_pause` | — | Toggle sequencer playback |
| `sequencer_reveal_get` | — | Read the live sequencer reveal clip |
| `sequencer_reveal_remove` | — | Remove the live sequencer reveal clip |
| `sequencer_reveal_set` | **`effect`** (integer), **`end`** (number), **`softness`** (number), **`start`** (number), `shader_id` (string) | Set the live sequencer reveal clip |
| `sequencer_save_path` | **`path`** (string) | Save the sequencer camera path to JSON |
| `sequencer_scrub` | `frame` (integer), `time` (number), `update_camera` (boolean) | Move the sequencer playhead to a time (seconds) or PLY-sequence frame index, optionally updating the viewport camera. PLY seeks are asynchronous: success is false and pending is true until the requested frame is displayed. Poll sequencer.get ply_player.on_target and requested_frame_failed for completion |
| `sequencer_select_keyframe` | **`keyframe_id`** (integer), `show_sequencer` (boolean) | Select a keyframe in the shared sequencer timeline |
| `sequencer_set_easing` | **`easing`** (integer), **`keyframe_id`** (integer) | Set the easing mode for a keyframe |
| `sequencer_set_playback_speed` | **`speed`** (number) | Set the sequencer playback speed multiplier |
| `sequencer_set_ply_source_playback` | **`uuid`** (string), `frame` (integer), `playing` (boolean) | Seek or pause/resume an individual PLY source by scene UUID |
| `sequencer_update_keyframe` | `eye` (array), `fov_degrees` (number), `keyframe_id` (integer), `show_sequencer` (boolean), `target` (array), `up` (array) | Update the selected keyframe, optionally selecting it and/or setting the viewport camera first |

### Embedded Python & Shader Editor (12 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `editor_activate_document` | **`document_id`** (string) | Activate an existing editor document |
| `editor_get_code` | `document_id` (string), `max_chars` (integer) | Read document text and current diagnostic markers |
| `editor_get_output` | `document_id` (string), `max_chars` (integer), `tail` (boolean) | Read bounded Python console or shader compiler output |
| `editor_interrupt` | `document_id` (string) | Interrupt Python or release this document's Shader Run bindings |
| `editor_is_running` | `document_id` (string) | Observe document work separately from applied shader bindings |
| `editor_list_documents` | — | List editor documents without changing focus |
| `editor_new_document` | `code` (string), `mode` (any) | Create and activate an editor document |
| `editor_run` | `code` (string), `document_id` (string), `output_max_chars` (integer), `output_tail` (boolean), `show_console` (boolean), `timeout_ms` (integer), `wait_for_completion` (boolean), `wait_for_output` (boolean) | Run a document; Python wait defaults remain true with a 2000 ms timeout |
| `editor_set_code` | **`code`** (string), `document_id` (string), `show_console` (boolean) | Replace document text without executing it |
| `editor_set_mode` | **`mode`** (any), `document_id` (string), `shader_id` (string) | Change document language without executing or replacing text |
| `editor_set_target` | **`target`** (object), `document_id` (string) | Choose the target of the document's next Shader Run |
| `editor_wait` | `asset_revision` (integer), `document_id` (string), `output_max_chars` (integer), `output_tail` (boolean), `timeout_ms` (integer), `wait_for_completion` (boolean), `wait_for_output` (boolean) | Observe one document submission even if the active buffer changes |

### User Splat Shaders (7 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `shader_bind` | **`shader_id`** (string), **`target`** (object) | Bind a shader to a target; acceptance does not imply display |
| `shader_get` | **`shader_id`** (string), `include_source` (boolean) | Read a shader asset and its current status |
| `shader_list` | — | List shader assets and bindings |
| `shader_remove` | **`shader_id`** (string) | Remove an unbound shader asset |
| `shader_set_param` | **`name`** (string), **`shader_id`** (string), **`value`** (number), `expected_revision` (integer) | Update a reflected parameter without linking |
| `shader_set_source` | **`source`** (string), `expected_revision` (integer), `name` (string), `shader_id` (string) | Create or update shader source; linking follows draw demand |
| `shader_unbind` | **`target`** (object), `shader_id` (string) | Remove a shader binding |

### UI Tools, Menus, Panels & Modal Dialogs (15 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `ui_menu_describe` | **`menu_id`** (string) | Describe one top-level menu, including its nested item tree and flat action list |
| `ui_menu_invoke` | **`menu_id`** (string), `action_index` (integer), `callback_index` (integer), `operator_id` (string), `path` (array) | Invoke one menu action by action index, callback index, operator id, or label path |
| `ui_menu_list` | `include_items` (boolean) | List menu-bar menus and optionally include their full item trees and actionable entries |
| `ui_modal_get` | — | Inspect the currently shown confirm/input modal overlay, including button labels and queued dialogs behind it |
| `ui_modal_press` | **`label`** (string) | Press an enabled button on the currently shown modal overlay by label, running the same result path as a real click |
| `ui_operator_activate` | **`operator_id`** (string), `gizmo_type` (string) | Set the editor's active operator and optional gizmo type |
| `ui_operator_clear_active` | — | Clear the editor's active operator and gizmo state |
| `ui_panel_describe` | **`panel_id`** (string) | Describe a registered UI panel |
| `ui_panel_list` | — | List registered UI panels across all panel spaces |
| `ui_panel_update` | **`panel_id`** (string), `enabled` (boolean), `label` (string), `order` (integer), `parent_id` (string), `space` (string) | Update a panel's enabled state or layout metadata |
| `ui_tool_clear_active` | `clear_submode` (boolean) | Clear the active built-in tool by switching the editor toolbar to none |
| `ui_tool_describe` | **`tool_id`** (string), `include_poll` (boolean) | Describe one interactive UI tool |
| `ui_tool_invoke` | **`tool_id`** (string), `submode_id` (string) | Invoke a registered interactive UI tool, typically activating it in the editor |
| `ui_tool_list` | `include_poll` (boolean) | List interactive UI tools, including active state and selection submode |
| `ui_tool_set_submode` | **`submode_id`** (string) | Set the active selection submode tracked by the editor and unified tool registry |

### Operator Registry & Modal Execution (6 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `operator_cancel_modal` | — | Cancel the currently active modal operator, if any |
| `operator_describe` | **`operator_id`** (string), `include_poll` (boolean), `include_schema` (boolean) | Describe a registered GUI operator, including schema, flags, and current poll state |
| `operator_invoke` | **`operator_id`** (string), `arguments` (object) | Invoke any registered GUI operator by id using its registered property schema |
| `operator_list` | `include_internal` (boolean), `include_poll` (boolean), `include_schema` (boolean) | List registered GUI operators, including Python operators, schemas, and modal/poll metadata |
| `operator_modal_event` | **`type`** (string), `action` (integer), `button` (integer), `dx` (number), `dy` (number), `key` (integer), `mods` (integer), `scancode` (integer), `scroll_x` (number), `scroll_y` (number), `x` (number), `y` (number) | Dispatch a modal mouse or key event to the currently active modal operator |
| `operator_modal_state` | — | Inspect whether a modal operator is currently active |

### Undo / Redo History & Transactions (9 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `history_begin_transaction` | `name` (string) | Begin a grouped transaction in the shared undo/redo history service |
| `history_commit_transaction` | — | Commit the current grouped transaction in the shared undo/redo history service |
| `history_get` | — | Inspect the shared undo/redo history state |
| `history_jump` | **`count`** (integer), **`stack`** (string) | Apply multiple undo or redo steps to navigate to a shared history state |
| `history_list` | — | List the full undo and redo stacks for the shared history service |
| `history_redo` | — | Redo the next shared scene operation |
| `history_rollback_transaction` | — | Rollback the current grouped transaction in the shared undo/redo history service |
| `history_shrink` | **`target_gpu_bytes`** (integer) | Offload shared history to CPU and evict cold entries until GPU usage fits the requested budget |
| `history_undo` | — | Undo the most recent shared scene operation |

### Event Subscriptions (4 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `events_list` | — | List active event subscriptions and supported event types |
| `events_poll` | **`subscription_id`** (integer), `clear` (boolean), `max_events` (integer) | Poll queued events for a subscription created with events_subscribe |
| `events_subscribe` | `max_queue` (integer), `types` (array) | Create a polling subscription for shared scene/training/render events |
| `events_unsubscribe` | **`subscription_id`** (integer) | Remove an events polling subscription |

### Plugin Capabilities (2 tools)

| Tool | Parameters (**bold** = required) | Description |
| --- | --- | --- |
| `plugin_invoke` | **`capability`** (string), `args` (object) | Invoke a plugin capability by name. Use plugin_list to see available capabilities. |
| `plugin_list` | — | List all registered plugin capabilities |

## Related Guides

- [CLI Reference](/docs/reference/cli/) — `--mcp-port`, `--safe-mode`, and headless modes
- [Configuration & Storage Reference](/docs/reference/configuration/) — MCP preferences, request logging (`logs/mcp/`), and safe mode behavior
- [Editor & Viewport](/docs/workflows/editor-and-viewport/) — User splat shaders, ROI/crop volumes, and AprilTag scaling
- [Python API Reference](/docs/api-reference/) — `lf.mcp` Python bindings
