---
title: "Python & Plugin API Reference"
description: "Complete LichtFeld Studio v0.5.5 reference for all 21 lichtfeld modules and the lfs_plugins framework."
section: "python-plugins"
order: 4
version: "0.5.5"
badge: "API Reference"
summary: "All 21 lichtfeld modules and lfs_plugins classes grounded in v0.5.5 stubs."
---

This reference covers the complete Python and plugin surface shipped in **LichtFeld Studio `v0.5.5`** (`PLUGIN_API_VERSION == "1.0"`), grounded directly in the 32 `lichtfeld` `.pyi` stubs and the `lfs_plugins` framework.

Related guides: [Python Scripting & CUDA Tensors](/docs/python/scripting-and-tensors/), [RmlUI Panels & UI Design Language](/docs/python/rmlui-and-ui/), [Plugin Developer Guide](/docs/guide/), [CLI Reference](/docs/reference/cli/), and [MCP Server Reference](/docs/reference/mcp/).

## Complete Module Map (All 21 `lichtfeld` Modules)

| # | Module | Stub Files | Primary Responsibility |
| --- | --- | --- | --- |
| 1 | `lichtfeld` (`lf`) | `__init__.pyi` | Training control/hooks, `Tensor`, rendering, viewport, export, gizmos, draw handlers, `OptimizationParams`, `DatasetParams`, errors |
| 2 | `lichtfeld.animation` | `animation.pyi` | Multi-track property keyframes (`AnimationTrack`, `AnimationClip`) and camera `Timeline` |
| 3 | `lichtfeld.app` | `app.pyi` | Application-level file/dataset `open(path)` |
| 4 | `lichtfeld.capture` | `capture.pyi` | Unified `CaptureSource`, `CaptureRange`, `CaptureMaskSpec`, SAM 2 video masking, operator masking, color/log profiles |
| 5 | `lichtfeld.diagnostics` | `diagnostics.pyi` | Best-effort system, CUDA, and GPU diagnostics (`collect()`) |
| 6 | `lichtfeld.io` | `io.pyi` | Load/save splats, point clouds, images, datasets, `.licht` project inspection/verification/reduction/export, voxelization |
| 7 | `lichtfeld.keymap` | `keymap.pyi` | Input binding profiles, action lookup, conflict detection, interactive capture |
| 8 | `lichtfeld.log` | `log.pyi` | Native application log sink, ring buffer snapshots, session log paths |
| 9 | `lichtfeld.mcp` | `mcp.pyi` | Register Python MCP tools (`@tool`, `register_tool`) and call/read shared MCP capabilities & resources |
| 10 | `lichtfeld.mesh` | `mesh.pyi` | `MeshData`, OpenMesh `TriMesh`/`PolyMesh`, readers/writers, decimators, handles & iterators |
| 11 | `lichtfeld.ops` | `ops.pyi` | Native/Python operator invocation, descriptors, `BuiltinOp`, `BuiltinTool`, `OperatorFlags` |
| 12 | `lichtfeld.packages` | `packages.pyi` | `uv`-backed package installation, `install_torch()`, embedded Python & typings paths |
| 13 | `lichtfeld.pipeline` | `pipeline/{__init__,select,edit,transform}.pyi` | Chainable selection, transform, and edit operation stages (`Pipeline`, `Stage`) |
| 14 | `lichtfeld.plugins` | `plugins.pyi` | Plugin discovery, lifecycle, hot-reload watcher, registry install/update, capabilities, settings, `create()` |
| 15 | `lichtfeld.scene` | `scene.pyi` | Scene graph (`Scene`, `SceneNode`), `SplatData`, `PointCloud`, `Camera`, crop volumes, selection groups, collision export |
| 16 | `lichtfeld.scripts` | `scripts.pyi` | Scripts panel state, enable/disable toggles, error reporting, batch `run()` |
| 17 | `lichtfeld.selection` | `selection.pyi` | Stroke lifecycle, brush/rect/polygon/lasso previews, depth/crop filters, screen picking, grow/shrink/attribute selection |
| 18 | `lichtfeld.shaders` | `shaders.pyi` | User Slang shader lifecycle (`set_source`, `bind`, `unbind`, `set_param`, `status`, `wait`) |
| 19 | `lichtfeld.slam` | `slam.pyi` | Native calibrated SLAM `Session`, `ScenePublisher`, `RecordingPlayback`, capture discovery & drop classification |
| 20 | `lichtfeld.ui` | `ui/{__init__,action,key,mod,mouse,ops,rml,signals,store}.pyi` | `Panel`, layouts (`RmlUILayout`/`UILayout`), `DynamicTexture`, themes, dialogs, file dialogs, hooks, `lf.ui.rml` DOM & data models |
| 21 | `lichtfeld.undo` | `undo.pyi` | Undo/redo stack, grouped `Transaction`, memory accounting & budgets, history subscriptions |
| — | `lfs_plugins.*` | 152 `.pyi` files | Pure-Python plugin framework (`PluginManager`, `Operator`, `Menu`, `PropertyGroup`, `ToolDef`, `Signal`, `RuntimeState`, `CapabilityRegistry`, `ScrubFieldController`, `LabelDefaultReset`, icons) |

---

## Core `lichtfeld` Module

### Scene Shortcuts & Transforms

| Function | Returns | Description |
| --- | --- | --- |
| `lf.get_scene()` / `lf.get_render_scene()` | `Scene \| None` | Active live scene (or `None` outside GUI/viewer) |
| `lf.has_scene()` / `lf.clear_scene()` | `bool` / `None` | Check or clear active scene |
| `lf.load_file(path, is_dataset=False, output_path='', init_path='', centralize_dataset='off', max_width=None, apply_auto_crop=False, min_track_length=None, stop_training=False, discard_changes=False, replace=False, images_folder='', temporal_capture=False, preserve_view=False)` | `None` | Open a splat, mesh, `.licht`, or dataset into the app |
| `lf.load_files(paths, ...)` | `None` | Batch-load multiple paths |
| `lf.load_config_file(path)` / `lf.save_config_file(path)` | `None` | Load or save optimization JSON config |
| `lf.get_scene_generation()` / `lf.get_num_gaussians()` | `int` | Scene revision counter / total Gaussian count |
| `lf.select_node(name)` / `lf.select_nodes(names)` / `lf.add_to_selection(name)` / `lf.deselect_all()` | `None` | Node selection helpers |
| `lf.has_selection()` / `lf.get_selected_node_name()` / `lf.get_selected_node_names()` | `bool` / `str` / `list[str]` | Selection queries |
| `lf.get_node_transform(name)` / `lf.set_node_transform(name, matrix, *, record_history=True)` | `list[float] \| None` / `None` | 16-float column-major node transform |
| `lf.get_node_visualizer_world_transform(name)` / `lf.set_node_visualizer_world_transform(...)` | `list[float] \| None` / `None` | Visualizer world-space transform |
| `lf.compose_transform(translation, euler_deg, scale)` | `list[float]` | Build 16 column-major floats (Euler in degrees) |
| `lf.decompose_transform(matrix)` | `dict` | Returns `translation`, `rotation_quat`, `rotation_euler`, `rotation_euler_deg`, `scale` |
| `lf.get_selection_visualizer_world_center()` / `lf.get_selection_center()` | `list[float] \| None` | Selection center in visualizer-world or local space |
| `lf.bake_selected_node_transforms()` | `int` | Bake transforms of selected nodes into Gaussian coordinates |

### Training Control, Status & Parameters

| API | Returns | Description |
| --- | --- | --- |
| `lf.prepare_training_from_scene()` / `lf.start_training()` / `lf.pause_training()` / `lf.resume_training()` / `lf.stop_training()` / `lf.reset_training()` | `None` | Training lifecycle control |
| `lf.project_save(wait=False, regenerate_preview=True)` / `lf.project_save_as(path='', wait=False)` / `lf.project_open(path='', ...)` | `bool` / `ProjectOpenOutcome` | Active `.licht` project persistence |
| `lf.has_trainer()` / `lf.is_training_active()` / `lf.trainer_state()` / `lf.finish_reason()` / `lf.trainer_error()` | `bool` / `str` / `str \| None` | Trainer state queries |
| `lf.trainer_current_iteration()` / `lf.trainer_total_iterations()` / `lf.trainer_current_loss()` / `lf.trainer_num_splats()` / `lf.trainer_max_gaussians()` | `int` / `float` | Live counters |
| `lf.trainer_elapsed_seconds()` / `lf.trainer_eta_seconds()` / `lf.trainer_strategy_type()` / `lf.trainer_is_gut_enabled()` | `float` / `str` / `bool` | Timing and strategy metadata |
| `lf.loss_buffer()` / `lf.psnr_buffer()` | `list[float]` | Recorded loss and PSNR metric histories |
| `lf.optimization_params()` | `OptimizationParams` | Access 152-key `v0.5.5` optimization parameter group (`has_params()`, `get()`, `set()`, `prop_info()`, `builtin_default()`, `set_scaled_iterations()`, `validate()`) |
| `lf.dataset_params()` | `DatasetParams` | Access dataset parameters (`data_path`, `output_path`, `images`, `resize_factor`, `test_every`, `max_width`, `min_track_length`, `sharpen_*`, `input_lut`, `camera_masks`) |
| `lf.detect_dataset_info(path, images_path=None)` / `lf.is_dataset_path(path)` | `DatasetInfo` / `bool` | Inspect dataset format and image/camera counts |
| `lf.read_checkpoint_header(path)` / `lf.read_checkpoint_params(path)` | `CheckpointHeader \| None` / `CheckpointParams \| None` | Read checkpoint metadata |

### Training Hooks & Sessions

| API | Description |
| --- | --- |
| `lf.Hook` | Enum: `training_start`, `iteration_start`, `pre_optimizer_step`, `post_step`, `training_end`, `save_start`, `save_end` |
| `lf.ControlSession()` | Preferred scoped hook owner for plugins (`on_training_start`, `on_iteration_start`, `on_pre_optimizer_step`, `on_post_step`, `on_training_end`, `on_save_start`, `on_save_end`, `clear()`) |
| `lf.ScopedHandler()` | Alternative scoped callback registrar with the same hook methods and `clear()` |
| `@lf.on_training_start`, `@lf.on_iteration_start`, `@lf.on_pre_optimizer_step`, `@lf.on_post_step`, `@lf.on_training_end`, `@lf.on_save_start`, `@lf.on_save_end` | Process-lifetime decorators (unregister only at shutdown) |
| `lf.context()` -> `Context` | Snapshot (`iteration`, `max_iterations`, `loss`, `num_gaussians`, `is_refining`, `is_training`, `is_paused`, `phase`, `strategy`, `refresh()`) |
| `lf.session()` -> `Session` | Training session controls (`pause()`, `resume()`, `request_stop()`, `optimizer()`, `model()`) |
| `lf.gaussians()` -> `Gaussians` | Live Gaussian count & SH degree view (`count`, `sh_degree`, `max_sh_degree`) |

### Rendering, Viewport, Export & Geometry Helpers

| API | Returns | Description |
| --- | --- | --- |
| `lf.get_current_view(panel='main')` | `ViewInfo \| None` | Active viewport camera (`"main"`, `"left"`, `"right"`) |
| `lf.get_viewport_render()` / `lf.capture_viewport()` | `ViewportRender \| None` | Cached capture or explicit readback clone |
| `lf.export_viewport_image(path, format='', width=0, height=0, transparent=False, jpeg_quality=95, include_provenance=True, dof_supersampling=1, dof_samples=1, progress=None)` | `dict` | Export active viewport PNG/JPEG with optional DoF supersampling/aperture grid |
| `lf.look_at(eye, target, up=(0,1,0))` | `(Tensor, Tensor)` | Compute `(rotation, translation)` pose |
| `lf.render_view(rotation, translation, width, height, fov=60, bg_color=None, with_depth=False, depth_mode='median')` | `Tensor \| tuple \| None` | Render active scene to CPU RGB `[H,W,3]` (and optional depth `[H,W]`) |
| `lf.render_view_u8(...)` / `lf.render_lightfield_view_u8(...)` / `lf.render_at(...)` | `Tensor \| None` | CPU uint8, off-axis light-field quilt, and look-at renders |
| `lf.render_asset_preview(path, width=512, height=224, focal_length_mm=35)` | `Tensor \| None` | Offscreen asset preview without mutating live scene |
| `lf.compute_screen_positions(rotation, translation, width, height, fov=60)` | `Tensor` | Project Gaussians to `[N, 2]` screen coordinates |
| `lf.get_render_settings()` / `lf.get_render_mode()` / `lf.set_render_mode(mode)` | `RenderSettings \| None` / `RenderMode` / `None` | Render configuration and `RenderMode` enum |
| `lf.reset_camera()` / `lf.focus_selection()` / `lf.go_home()` / `lf.set_orthographic(ortho, extent_world=None)` / `lf.toggle_fullscreen()` / `lf.toggle_ui()` | `None` / `bool` | Viewport navigation and chrome controls |
| `lf.export_scene(format, path, node_names, sh_degree, ...)` | `None` | Export scene nodes (`0=PLY`, `1=SOG`, `2=SPZ`, `3=HTML`, `4=USD`, `5=USDZ NuRec`, `6=RAD`, `7=COLMAP`, `8=SSOG`, `13=GLB`) |
| `lf.mesh_to_splat(mesh_name, sigma=0.65, quality=0.5, max_resolution=1024, ...)` | `None` | Async mesh-to-splat conversion (`is_mesh2splat_active()`, `get_mesh2splat_progress()`) |
| `lf.simplify_splats(source_name, ratio=0.1, ...)` / `lf.simplify_splat_data_with_history(...)` / `lf.build_splat_lod_hierarchy(...)` | `None` / `SplatSimplifyResult` / `object` | Gaussian simplification and multi-LOD hierarchy construction |
| `lf.detect_scene_apriltags(...)` / `lf.scale_scene_by_apriltags(constraints, ...)` | `dict` | Metric AprilTag detection and scene scaling |
| `lf.TransformGizmo(operation='translate', matrix=[], id='')`, `lf.TranslationGizmo`, `lf.RotationGizmo`, `lf.ScaleGizmo` | `TransformGizmo` | Reusable native 3D TRS handles (`attach()`, `attach_to_node()`, `attach_to_callbacks()`, `detach()`, `clear_transform_gizmos()`) |
| `@lf.draw_handler(timing='POST_VIEW')`, `lf.add_draw_handler()`, `lf.remove_draw_handler()` | `None` / `bool` | Custom viewport draw handlers (`DrawHandlerTiming`, `ViewportDrawContext`) |

### Tensor API (`lf.Tensor`)

| Category | Key Methods / Properties |
| --- | --- |
| **Constructors** | `zeros`, `ones`, `full`, `eye`, `arange`, `linspace`, `rand`, `randn`, `empty`, `randint`, `zeros_like`, `ones_like`, `from_numpy`, `from_dlpack`, `cat`, `stack`, `where` |
| **Metadata** | `.shape`, `.ndim`, `.numel`, `.device`, `.dtype`, `.is_contiguous`, `.is_cuda`, `.size(dim)` |
| **Transfer & Interop** | `.clone()`, `.cpu()`, `.cuda()`, `.contiguous()`, `.sync()`, `.to(dtype)`, `.numpy(copy=True)`, `.__dlpack__()`, `.item()` |
| **Shape & Views** | `.reshape()`, `.view()`, `.squeeze()`, `.unsqueeze()`, `.transpose()`, `.permute()`, `.flatten()`, `.expand()`, `.repeat()` |
| **Math & Reductions** | `+`, `-`, `*`, `/`, `**`, comparisons, `[]` slicing, `.clamp()`, `.sum()`, `.mean()`, `.min()`, `.max()`, `.prod()`, `.std()`, `.var()`, `.argmax()`, `.argmin()`, `.all()`, `.any()`, `.matmul()`, `.mm()`, `.bmm()`, `.masked_select()`, `.masked_fill()` |
| **Helpers** | `lf.mat4(rows)`, `lf.colormap(values, name='jet')` |

### Application Helpers & API Error Hierarchy

- **Application**: `lf.register_class(cls)`, `lf.unregister_class(cls)`, `lf.register_uilist(cls)`, `lf.run(path)`, `lf.on_frame(callback, duration_s=None)`, `lf.stop_animation()`, `lf.on_scene_time(callback)`, `lf.request_exit()`, `lf.force_exit()`, `lf.help()`, `lf.get_vulkan_capabilities()`.
- **Errors**: Native failures raise `lf.Error` (subclass of `RuntimeError`) exposing `code`, `domain`, `user_message`, `operation_id`, `retryable`, `details`, and `context`. Specialized subclasses: `lf.InvalidArgumentError`, `lf.NotFoundError`, `lf.CancelledError`, and `lf.ResourceError`.

---

## Scene API (`lf.scene`)

### `Scene`

| Method / Property | Returns | Description |
| --- | --- | --- |
| `add_group(name, parent=-1)` / `add_splat(name, means, sh0, shN, scaling, rotation, opacity, ...)` / `add_point_cloud(name, points, colors, parent=-1)` / `add_mesh(name, vertices, indices, ...)` | `int` | Create scene nodes and return node ID |
| `add_camera_group(name, parent, camera_count)` / `add_camera(name, parent, R, T, focal_x, focal_y, width, height, ...)` | `int` | Create camera group or camera node (supports optional in-memory `mask` tensor) |
| `get_node(name)` / `get_node_by_id(id)` / `get_node_by_uuid(uuid)` / `get_nodes(type=None)` / `get_visible_nodes()` / `root_nodes()` | `SceneNode \| None` / `list` | Query scene graph (`NodeType` filter) |
| `rename_node(old, new)` / `reparent(node_id, new_parent_id)` / `remove_node(name, keep_children=False)` / `duplicate_node(name)` / `merge_group(group_name)` / `clear()` | `bool` / `str` / `None` | Mutate scene hierarchy |
| `combined_model()` / `training_model()` / `snapshot_visible_splats()` | `SplatData \| None` / `list[SceneSplatSnapshot]` | Merged render splat, training splat, or thread-safe owned snapshot |
| `set_selection_mask(mask)` / `preview_selection_mask(mask)` / `commit_selection_preview()` / `cancel_selection_preview()` / `clear_selection()` / `has_selection()` / `selection_mask` | `None` / `bool` / `Tensor \| None` | Gaussian-level selection state |
| `add_selection_group(name, color)` / `selection_groups()` / `active_selection_group` / `set_selection_group_locked(id, locked)` | `int` / `list[SelectionGroup]` / `None` | Named selection groups |
| `get_active_cameras()` / `active_camera_count` / `set_camera_training_enabled(name, enabled)` / `set_camera_training_flags(flags)` | `list[SceneNode]` / `int` / `None` | Training camera selection |
| `total_gaussian_count`, `node_count`, `generation`, `render_generation`, `is_valid()` | `int` / `bool` | Scene counters and validity check |
| `notify_changed()` / `invalidate_cache()` / `apply_deleted()` | `None` / `int` | Refresh renderer after edits (`notify_changed()` triggers redraw) |

### `SplatData`, `PointCloud`, `Camera` & Collision Helpers

- **`SplatData`**: raw views `means_raw`, `sh0_raw`, `shN_raw`, `scaling_raw`, `rotation_raw`, `opacity_raw`; activated accessors `get_means()`, `get_opacity()`, `get_scaling()`, `get_rotation()`, `get_shs()`, `get_colors_rgb()`, `set_colors_rgb(colors)`, `shN_rows(rows, degree)`; metadata `num_points`, `active_sh_degree`, `max_sh_degree`, `scene_scale`, `antialiased`, `is_temporal`, `has_temporal_frame_rate`; deletion lifecycle `soft_delete(mask)`, `undelete(mask)`, `clear_deleted()`, `apply_deleted()`, `deleted`, `has_deleted_mask()`, `visible_count()`, `reserve_capacity(n)`.
- **`PointCloud`**: `means`, `colors`, optional `normals`/`sh0`/`shN`/`opacity`/`scaling`/`rotation`, `normalize_colors()`, `filter(mask)`, `filter_indices(indices)`, `set_data(points, colors)`.
- **`Camera` & `CameraDataset`**: `cameras()`, `focal_x`, `focal_y`, `rotation`, `translation`, `K`, `view_matrix`, `load_image(resize_factor=1, max_width=0, output_uint8=False)`.
- **Collision & External Preview**: `lf.scene.generate_collision()`, `export_collision()`, `cancel_collision()`, `get_collision_state()`, `set_walk_settings()`, `prepare_external_splat()`, `prepare_external_cameras()`.

---

## File, Project & Voxel I/O (`lf.io`)

### Asset Loaders & Exporters

| Function | Returns | Description |
| --- | --- | --- |
| `lf.io.load(path, format=None, resize_factor=None, max_width=None, images_folder=None, progress=None, min_track_length=None)` | `LoadResult` | Load `.ply`, `.spz`, `.sog`, `.ssog`, mesh, or dataset (`splat_data`, `point_cloud`, `cameras`, `scene_center`, `loader_used`, `is_dataset`) |
| `lf.io.load_point_cloud(path)` | `(Tensor, Tensor)` | Load PLY point cloud as `(means, colors)` |
| `lf.io.save_ply(data, path, binary=True, progress=None, extra_attributes=None, include_provenance=True)` | `None` | Save `SplatData` as PLY with optional custom float attributes |
| `lf.io.save_point_cloud_ply(point_cloud, path, extra_attributes=None, include_provenance=True)` | `None` | Save `PointCloud` as PLY |
| `lf.io.save_spz(data, path, version=4, include_provenance=True)` | `None` | Save SPZ (`version=4` zstd, `version=3` legacy gzip) |
| `lf.io.save_sog(data, path, kmeans_iterations=10, use_gpu=True, progress=None, include_provenance=True)` | `None` | Save SOG compressed splats |
| `lf.io.save_ssog(splat, path, lod_levels=4, lod_ratio=0.5, chunk_count_k=512, chunk_extent=16.0, chunk_min_k=8, kmeans_iterations=10, use_gpu=True, progress=None, include_provenance=True)` | `None` | Save PlayCanvas multi-LOD SSOG bundle/directory |
| `lf.io.save_usd(data, path, include_provenance=True)` / `lf.io.save_nurec_usdz(data, path, include_provenance=True)` / `lf.io.export_html(data, path, ...)` | `None` | OpenUSD, NuRec USDZ, and self-contained HTML viewer exports |
| `lf.io.save_image(path, image, include_provenance=True)` | `None` | Save `[H,W,C]` or `[C,H,W]` tensor as PNG, JPG, TIFF, or EXR |
| `lf.io.is_gaussian_splat_ply(path)` / `is_dataset_path(path)` / `is_ssog_path(path)` / `is_mesh_file(path)` / `get_supported_formats()` / `get_supported_extensions()` | `bool` / `list[str]` | Format classification and capability discovery |

### `.licht` Project & Voxelization APIs

| Function | Returns | Description |
| --- | --- | --- |
| `lf.io.inspect_project(path, resolve_preview_fallback=True)` / `inspect_project_head(path)` / `classify_project(path)` | `ProjectInspection` / `ProjectHeadIdentity` / `ProjectOpenClassification` | Read `.licht` metadata without opening the GUI |
| `lf.io.inspect_project_card(path)` / `inspect_project_details(path, checkpoint_byte_budget=8388608)` / `project_storage_stats(path)` | `ProjectInspectorCard` / `ProjectInspectorDetails` / `ProjectStorageStats` | Library card, chapters, checkpoints, metrics, and storage breakdown |
| `lf.io.verify_project_file(path, progress=None, cancel=None)` | `ProjectVerificationResult` | Check integrity (`status == ProjectVerificationStatus.VERIFIED`, `verified_chunks`) |
| `lf.io.plan_reduce_size(path)` / `reduce_size(path, options={}, ...)` / `compact_project_file(path)` / `clean_project_file(path, ...)` | `ProjectReducePlan` / `ProjectReduceResult` / `ProjectInspectorCard` | Size reduction, compaction, and cleanup |
| `lf.io.export_project_as(path, format, destination, progress=None, cancel=None)` | `ProjectExportResult` | Export `.licht` directly to `"ply"`, `"sog"`, `"ssog"`, or `"spz"` |
| `lf.io.backup_project_file(path)` / `restore_project_backup(...)` / `repair_project(...)` / `read_preview(path)` / `set_project_license(...)` / `set_project_title(...)` | `Path` / `ProjectRepairResult` / `bytes` / `ProjectInspectorCard` | Backup, repair, embedded preview, and license/title metadata |
| `lf.io.generate_voxels(path, settings=VoxelSettings(), progress=None)` / `save_voxels(volume, path, ...)` / `export_schematic(input, output, ...)` | `VoxelVolume` / `None` / `int` | Voxelization and `.schem` export |
| `lf.io.fingerprint_path(path)` / `check_fingerprint(path, expected)` / `asset_library_dir()` / `native_path(path)` | `ReferenceFingerprint` / `FingerprintCheck` / `Path` / `str` | Content fingerprinting and cross-platform path helpers |

---

## Selection Primitives (`lf.selection`)

| Function | Returns | Description |
| --- | --- | --- |
| `begin_stroke()` / `get_stroke_selection()` / `commit_stroke(mode)` / `cancel_stroke()` / `is_stroke_active()` | `None` / `Tensor \| None` / `bool` | Manage one undoable selection stroke (`SelectionMode`) |
| `set_preview(add_mode=True)` / `clear_preview()` / `draw_brush_circle(...)` / `draw_rect_preview(...)` / `draw_polygon_preview(...)` / `draw_lasso_preview(...)` | `None` | Interactive selection overlays |
| `has_screen_positions()` / `get_screen_positions()` / `screen_to_render(x, y)` / `get_viewport_bounds()` / `get_render_scale()` | `bool` / `Tensor \| None` / `tuple` / `float` | Viewport projection coordinates |
| `pick_at_screen(x, y)` / `get_hovered_gaussian_id()` | `PickResult \| None` / `int` | Screen-space depth/world pick (note: `PickResult.index` tracks cursor hover; use `depth` and `world_position` for the queried point) |
| `set_depth_filter_range(enabled, depth_near=0, depth_far=100, frustum_half_width=0)` / `get_depth_filter_range()` / `set_crop_filter(enabled)` / `apply_crop_filter()` | `None` / `tuple` | Depth- and crop-constrained selection |
| `ring_select(index, add=True)` / `grow(radius, iterations=1)` / `shrink(radius, iterations=1)` / `by_opacity(min_opacity=0, max_opacity=1)` / `by_scale(max_scale)` / `by_color(gaussian_index, threshold=0.2)` | `None` | Criteria and morphological selection operations |

---

## Pipeline, Operators & Undo (`lf.pipeline`, `lf.ops`, `lf.undo`)

### `lf.pipeline`

Compose built-in operations with `Pipeline.add(stage)` or the `|` operator, check readiness via `pipe.poll()`, and run via `pipe.execute()`:

- **Selection stages (`lf.pipeline.select`)**: `all()`, `none()`, `invert()`, `grow(radius=...)`, `shrink(radius=...)`.
- **Transform stages (`lf.pipeline.transform`)**: `translate(delta=(x, y, z))`, `rotate(axis=..., angle=...)`, `scale(scale=...)`, `set(transform=...)`.
- **Edit stages (`lf.pipeline.edit`)**: `duplicate()`.

### `lf.ops` & `lf.ui.ops`

- `lf.ops.invoke(operator_id, /, **kwargs)` -> `OperatorReturnValue` (check `.finished`, `.cancelled`, `.running_modal`, `.pass_through`, or `bool(result)`).
- `lf.ops.poll(id)`, `lf.ops.get_all()`, `lf.ops.get_descriptor(id)` -> `OperatorDescriptor | None`, `lf.ops.has_modal()`, `lf.ops.cancel_modal()`.
- Enums: `OperatorResult`, `BuiltinOp`, `BuiltinTool`, `OperatorFlags`.

### `lf.undo`

- `lf.undo.push(name, undo, redo, validate=False, ...)` — record a custom undo/redo pair.
- `with lf.undo.transaction(name='Grouped Changes'):` — group multiple edits into one history entry.
- `lf.undo.undo()`, `lf.undo.redo()`, `lf.undo.can_undo()`, `lf.undo.can_redo()`, `lf.undo.stack()`, `lf.undo.clear()`, `lf.undo.jump(stack, count)`.
- Memory accounting: `undo_bytes()`, `redo_bytes()`, `total_bytes()`, `total_cpu_bytes()`, `total_gpu_bytes()`, `max_bytes()`, `set_max_bytes()`, `shrink_to_fit(target_gpu_bytes)`.
- Observers: `lf.undo.subscribe(callback)` -> `int`, `lf.undo.unsubscribe(id)`, `lf.undo.generation()`.

---

## UI & RmlUI Bridge (`lf.ui` & `lf.ui.rml`)

### Panel Management, Themes & App UI State

| Function | Returns | Description |
| --- | --- | --- |
| `lf.ui.context()` / `lf.ui.theme()` / `lf.ui.tr(key)` | `AppContext` / `Theme` / `str` | App context, active theme object, localization lookup |
| `lf.ui.themes()` / `get_theme()` / `set_theme(name)` / `get_theme_family()` / `get_theme_mode()` / `set_theme_family(family_id, mode)` / `supports_system_theme()` | `list` / `str` / `bool` / `None` | Theme v2 family catalog and dark/light/auto switching |
| `lf.ui.get_panel(id)` / `get_panel_names(space)` / `get_main_panel_tabs()` / `set_panel_enabled(id, enabled)` / `is_panel_enabled(id)` / `set_panel_label` / `set_panel_order` / `set_panel_space` / `set_panel_parent` | `PanelInfo \| None` / `list` / `bool` | Runtime panel inspection and management |
| `lf.ui.get_bottom_dock_tabs()` / `get_bottom_dock_active_tab()` / `set_bottom_dock_active_tab(id)` / `activate_bottom_dock_tab(id)` / `is_bottom_dock_collapsed()` / `set_bottom_dock_collapsed(bool)` | `list[str]` / `str` / `bool` / `None` | Bottom dock control |
| `lf.ui.schedule_on_ui_thread(cb)` / `request_redraw(delay=0)` / `get_fps()` / `get_ui_fps()` / `get_git_commit()` | `None` / `float` / `str` | UI thread scheduling and telemetry |
| `lf.ui.is_key_pressed(key, repeat=False)` / `is_key_down(key)` | `bool` | SDL keyboard queries (constants in `lf.ui.key`, `lf.ui.mod`, `lf.ui.mouse`, `lf.ui.action`) |
| `lf.ui.confirm_dialog(...)` / `input_dialog(...)` / `message_dialog(...)` / `form_dialog(...)` / `form_dialog_update(...)` | `None` / `bool` | Modal dialogs backed by `modal_overlay.rml` |
| `lf.ui.add_hook(panel, section, cb, position='append')` / `@lf.ui.hook(...)` / `remove_hook(...)` / `get_hook_points()` | `None` / `list[str]` | Legacy UI hooks (prefer panels + `RuntimeState` for new plugins) |

### File Dialogs

- **Open**: `open_file_dialog`, `open_project_file_dialog`, `open_new_project_file_dialog`, `open_ply_file_dialog`, `open_mesh_file_dialog`, `open_init_file_dialog`, `open_checkpoint_file_dialog`, `open_ppisp_file_dialog`, `open_image_dialog`, `open_environment_map_dialog`, `open_video_file_dialog`, `open_json_file_dialog`, `open_cube_file_dialog`, `open_csv_file_dialog`, `open_xml_file_dialog`, `open_las_file_dialog`, `open_folder_dialog`, `open_dataset_folder_dialog`, `select_colmap_sparse_folder_dialog`, `open_slam_capture_file_dialog`, `open_slam_capture_files_dialog`.
- **Save**: `save_project_file_dialog`, `save_ply_file_dialog`, `save_spz_file_dialog`, `save_sog_file_dialog`, `save_ssog_file_dialog`, `save_usd_file_dialog`, `save_usdz_file_dialog`, `save_html_file_dialog`, `save_rad_file_dialog`, `save_glb_file_dialog`, `save_schematic_file_dialog`, `save_las_file_dialog`, `save_laz_file_dialog`, `save_png_file_dialog`, `save_jpg_file_dialog`, `save_json_file_dialog`, `save_text_file_dialog`.

### Immediate-Mode `RmlUILayout`, `DynamicTexture` & `lf.ui.rml`

- **`RmlUILayout`** (passed to `Panel.draw(ui)`): text (`label`, `heading`, `text_colored`, `text_wrapped`, `text_disabled`, `bullet_text`), buttons (`button`, `button_styled`, `small_button`, `image_button`, `toolbar_button`), inputs (`checkbox`, `radio_button`, `input_text`, `input_float`, `input_int`, `slider_float`, `slider_int`, `drag_float`, `drag_int`, `combo`, `listbox`, `selectable`, `color_edit3`, `color_edit4`, `path_input`, `prop`, `prop_enum`, `prop_search`), structure (`separator`, `spacing`, `same_line`, `collapsing_header`, `begin_table`..`end_table`, `begin_child`..`end_child`, `begin_context_menu`..`end_context_menu`, `progress_bar`, `plot_lines`, `set_tooltip`, `template_list`), and composable sub-layouts (`row()`, `column()`, `split(factor=0.5)`, `box()`, `grid_flow(columns=0)`).
- **Overlay `UILayout`** (passed to `VIEWPORT_OVERLAY` panels): live 2D screen-space `draw_line`, `draw_rect`, `draw_rect_filled`, `draw_rect_rounded`, `draw_circle`, `draw_circle_filled`, `draw_triangle_filled`, `draw_text`, `draw_polyline`, `draw_poly_filled`.
- **`lf.ui.DynamicTexture`**: GPU tensor-to-UI texture bridge (`update(tensor)`, `destroy()`, `.id`, `.width`, `.height`, `.valid`).
- **`lf.ui.rml`**: `RmlContext`, `RmlDocument`, `RmlElement` (`get_element_by_id`, `query_selector`, `set_class`, `set_attribute`, `set_property`, `add_event_listener`, `animate`, `measure_text`), `RmlEvent`, `DataModelConstructor` (`bind`, `bind_func`, `bind_event`, `bind_string_list`, `bind_record_list`, `get_handle`), `DataModelHandle` (`dirty`, `dirty_all`, `request_update`, `update_string_list`, `update_record_list`), and `get_document(name)`.
- **`lf.ui.store` & `lf.ui.signals`**: low-level C++ reactive store (`get`, `set`, `subscribe`, `unsubscribe`, `begin_batch`, `end_batch`) and signal bridge (`init`, `shutdown`).

---

## Automation, Capture, SLAM, Geometry & Shaders

### `lf.plugins`

- Constants: `API_VERSION` (`"1.0"`), `FEATURES` (`["capabilities.v1", "menus.v1", "operators.v1", "panels.v1", "settings.v1", "signals.v1"]`).
- Lifecycle: `discover()`, `load(name)`, `unload(name)`, `reload(name)`, `load_all()`, `list_loaded()`, `start_watcher()`, `stop_watcher()`, `get_state(name)`, `get_error(name)`, `get_traceback(name)`, `startup_load_status()`, `create(name)`.
- Marketplace & GitHub: `install(url, auto_load=True, transport='archive')`, `install_from_registry(plugin_id, version='', ...)`, `search(query)`, `check_updates()`, `update(name)`, `uninstall(name)`.
- Capabilities & Storage: `register_capability(...)`, `unregister_capability(name)`, `invoke(name, args={})`, `has_capability(name)`, `list_capabilities()`, `settings(plugin_name)`, `data_dir(plugin_name)`.

### `lf.packages` & `lf.scripts`

- **`lf.packages`**: `init()`, `install(pkg)`, `install_async(pkg)`, `uninstall(pkg)`, `list()` -> `list[PackageInfo]`, `is_installed(pkg)`, `install_torch(cuda='auto', version='')`, `install_torch_async(...)`, `is_busy()`, `is_uv_available()`, `uv_path()`, `embedded_python_path()`, `site_packages_dir()`, `typings_dir()`.
- **`lf.scripts`**: `get_scripts()`, `set_script_enabled(index, enabled)`, `set_script_error(index, error)`, `clear_errors()`, `clear()`, `run(paths)`, `get_enabled_paths()`, `count()`.

### `lf.keymap`, `lf.animation`, `lf.mesh` & `lf.mcp`

- **`lf.keymap`**: `get_action_for_key(mode, key, modifiers=0)`, `get_action_for_scroll(...)`, `get_key_for_action(action, mode)`, `get_trigger(...)`, `set_binding(...)`, `set_trigger_binding(...)`, `clear_binding(...)`, `reset_to_default()`, `find_conflict_for_action(...)`, `get_available_profiles()`, `get_current_profile()`, `load_profile()`, `save_profile()`, `export_profile()`, `import_profile()`, interactive `start_capture()`/`cancel_capture()`/`is_capturing()`, plus enums `Action`, `ToolMode`, `Modifier`, `MouseButton`, `KeyTrigger`, `MouseButtonTrigger`.
- **`lf.animation`**: `Timeline` (`animation_clip()`, `evaluate_clip(time)`, `camera_duration`, `total_duration`), `AnimationClip` (`add_track(value_type, target_path)`, `remove_track(id)`, `get_track(id)`, `evaluate(time)`), `AnimationTrack` (`add_keyframe(time, value, easing='ease_in_out')`, `remove_keyframe(index)`, `evaluate(time)`, `keyframes()`). Supported `value_type` values: `"bool"`, `"int"`, `"float"`, `"vec2"`, `"vec3"`, `"vec4"`, `"quat"`, `"mat4"`.
- **`lf.mesh`**: `MeshData` (tensor-backed mesh payload), OpenMesh `TriMesh` / `PolyMesh`, `read_trimesh(filename)`, `read_polymesh(filename)`, `write_mesh(...)`, `TriMeshDecimater` / `PolyMeshDecimater`.
- **`lf.mcp`**: `@lf.mcp.tool(name='', description='')`, `register_tool(fn, name='', description='')`, `unregister_tool(name)`, `list_tools()`, `list_python_tools()`, `describe_tools()`, `list_resources()`, `read_resource(uri)`, `call_tool(name, args=None)`. See [MCP Server Reference](/docs/reference/mcp/).

### `lf.capture`, `lf.slam` & `lf.shaders`

- **`lf.capture`**: unified multi-lens `open(path_or_paths, camera_vendor='auto', cancellation=None)` -> `CaptureSource`, `CaptureRange` (`in_time`, `out_time`, `excluded_spans`, `density: CaptureDensityMode`, `select_frame_indices()`), `CaptureMaskSpec` (`set_static_lens_mask`, `set_frame_mask`, `load_mask_directory`, `merge_job`, `merge_operator_job`), async SAM 2 masking `mask_range(...)` -> `CaptureMaskRangeJob`, automatic dual-fisheye operator tracking `find_operator_masks(...)` -> `CaptureOperatorMaskJob`, `hdr_to_sdr_runtime_available()`, `log_profiles()`, and native mask/filmstrip/SLAM-lane helpers. See [Capture & SLAM](/docs/workflows/capture-and-slam/).
- **`lf.slam`**: `inspect_recording(video_or_videos, vendor='auto')`, `discover_video_files(path)`, `resolve_capture_path(path)`, `classify_capture_drop(paths)`, `Session` (`start()`, `pause()`, `stop()`, `propose_keyframes()`, `export_colmap()`, `handoff_to_scene()`, `trajectory()`, `snapshot()`, `covisibility()`, `keyframe_samples()`), `ScenePublisher`, `RecordingPlayback`, `RecordingPlaybackSnapshot`, `DEPTH_PRODUCTION_TOKENS`.
- **`lf.shaders`**: draw-driven user Slang shader API (`list()`, `get(shader_id, include_source=True)`, `set_source(source, shader_id=None, name=None, expected_revision=None)`, `bind(shader_id, target)`, `unbind(target, shader_id=None)`, `set_param(shader_id, name, value, expected_revision=None)`, `remove(shader_id)`, `status(shader_id)`, `wait(shader_id, source_revision=None, timeout_ms=2000)`).

### `lf.log`, `lf.diagnostics` & `lf.app`

- **`lf.log`**: `info(msg)`, `debug(msg)`, `warn(msg)`, `error(msg)`, `snapshot(previous_generation=-1)`, `buffered_text(max_bytes=1048576)`, `clear_buffer()`, `set_buffer_limit(limit)`, `capture_level()`, `set_capture_level(level)`, `log_file_path()`, `previous_session()`.
- **`lf.diagnostics`**: `collect()` -> `dict` (best-effort system, CUDA, and GPU diagnostics).
- **`lf.app`**: `open(path)` -> open a dataset or file in the application.

---

## `lfs_plugins` Framework Reference

### `PluginManager`, `PluginInfo` & `PluginState`

Import from `lfs_plugins.manager` (`PluginManager.instance()`) and `lfs_plugins.plugin` (`PluginInfo`, `PluginState`):

- **Methods**: `plugins_dir`, `discover()`, `load(name, on_progress=None)`, `unload(name)`, `reload(name)`, `load_all()`, `install(url, on_progress=None, auto_load=True)`, `uninstall(name)`, `update(name, on_progress=None)`, `search(query, compatible_only=True)`, `check_updates()`, `get_state(name)`, `get_error(name)`, `get_traceback(name)`.
- **`PluginState` enum**: `UNLOADED`, `INSTALLING`, `LOADING`, `ACTIVE`, `ERROR`, `DISABLED`.

### `Panel`, `RuntimeState`, `PanelStateBinding`, `ScrubFieldController` & `LabelDefaultReset`

- **`lf.ui.Panel`** (aliased as `lfs_plugins.types.Panel`): attributes `id`, `label`, `space`, `parent`, `order`, `options`, `poll_dependencies`, `size`, `template`, `style`, `height_mode`, `update_policy` (`"dirty"` or `"interval"`), `update_interval_ms`; methods `poll(cls, context)`, `draw(self, ui)`, `on_bind_model(self, ctx)`, `on_mount(self, doc)`, `on_unmount(self, doc)`, `on_visibility_changed(self, visible)`, `on_update(self, doc)`, `on_scene_changed(self, doc)`, `capture_chrome(self)`, `apply_chrome(self, payload)`.
- **`RuntimeState`** (`from lfs_plugins.ui import RuntimeState, PanelStateBinding, batch_updates`): native signals `iteration`, `total_iterations`, `loss`, `num_gaussians`, `max_gaussians`, `training_running`, `training_state`, `trainer_loaded`, `eval_psnr`, `eval_ssim`, `eval_lpips`, `scene_generation`, `selection_generation`, `mode_text`, `active_tool`, `active_submode`, `transform_space`, `pivot_mode`, `multi_transform_mode`, `scripts_generation`, `language_generation`, `render_settings_generation`, plus overlay/job state fields (`import_overlay_state`, `video_export_overlay_state`, `export_progress_state`, `mesh2splat_state`, `splat_simplify_state`, `account_state`, `gallery_state`).
- **`ScrubFieldController` & `ScrubFieldSpec`** (`from lfs_plugins import ScrubFieldController, ScrubFieldSpec`): upgrades range inputs into scrub fields (`mount(doc)`, `unmount()`, `sync_all()`).
- **`LabelDefaultReset`** (`from lfs_plugins.default_reset import LabelDefaultReset`): double-click label reset controller (`mount(doc)`, `unmount()`).

### `Operator`, `Event` & `Menu`

Import from `lfs_plugins.types`:

- **`Operator(PropertyGroup)`**: class attributes `label`, `description`, `options` (`set[str]`); methods `poll(cls, context) -> bool`, `invoke(self, context, event) -> set`, `execute(self, context) -> set`, `modal(self, context, event) -> set`, `cancel(self, context)`. Return sets: `{"FINISHED"}`, `{"CANCELLED"}`, `{"RUNNING_MODAL"}`, `{"PASS_THROUGH"}` (or dict `{"status": "FINISHED", ...}`).
- **`Event`**: `type`, `value`, `mouse_x`, `mouse_y`, `mouse_region_x`, `mouse_region_y`, `delta_x`, `delta_y`, `scroll_x`, `scroll_y`, `shift`, `ctrl`, `alt`, `pressure`, `over_gui`, `key_code`. Subtract `lf.ui.context().viewport_bounds[:2]` from `(mouse_x, mouse_y)` when viewport-local coordinates are needed.
- **`Menu`**: class attributes `label`, `location` (e.g. `"MENU_BAR"`), `order`; implement `menu_items()` with `menu_action`, `menu_operator`, `menu_toggle`, `menu_submenu`, and `menu_separator` from `lfs_plugins.layouts.menus`.

### `PropertyGroup`, Property Types & `PropSubtype`

Import from `lfs_plugins.props`:

- **Descriptors**: `FloatProperty`, `IntProperty`, `BoolProperty`, `StringProperty`, `EnumProperty`, `FloatVectorProperty`, `IntVectorProperty`, `TensorProperty`, `CollectionProperty`, `PointerProperty`.
- **`PropertyGroup`**: `get_instance()`, `add_property(name, prop)`, `remove_property(name)`, `get_all_properties()`, `get(prop_id)`, `set(prop_id, value)`.
- **`PropSubtype` constants**: `NONE`, `FILE_PATH`, `DIR_PATH`, `FILE_NAME`, `COLOR`, `COLOR_GAMMA`, `TRANSLATION`, `DIRECTION`, `VELOCITY`, `ACCELERATION`, `XYZ`, `EULER`, `QUATERNION`, `AXISANGLE`, `ANGLE`, `FACTOR`, `PERCENTAGE`, `TIME`, `DISTANCE`, `POWER`, `TEMPERATURE`, `PIXEL`, `UNSIGNED`, `LAYER`, `LAYER_MEMBER`.

### `ToolDef`, `ToolRegistry`, `Signal` & `CapabilityRegistry`

- **Tools** (`lfs_plugins.tool_defs.definition`, `lfs_plugins.tools`): frozen dataclasses `ToolDef`, `SubmodeDef`, `PivotModeDef`; `ToolRegistry` (`register_tool`, `unregister_tool`, `get`, `get_all`, `set_active`, `get_active`, `get_active_id`).
- **Signals** (`lfs_plugins.ui.signals`, `lfs_plugins.ui.subscription_registry`): `Signal[T]` (`.value`, `.peek()`, `.subscribe()`, `.subscribe_as()`), `ComputedSignal[T]`, `ThrottledSignal[T]` (`.flush()`), `Batch` / `batch()`, `SubscriptionRegistry`.
- **Capabilities** (`lfs_plugins.capabilities`, `lfs_plugins.context`): `CapabilityRegistry.instance()` (`register`, `unregister`, `unregister_all_for_plugin`, `invoke`, `get`, `list_all`, `has`), `CapabilitySchema(properties, required)`, `Capability`, `PluginContext` (`scene: SceneContext | None`, `view: ViewContext | None`, `capabilities: CapabilityBroker`).

### `pyproject.toml` Schema, Icons & Errors

- **`pyproject.toml` v1 schema**: see [Manifest (`pyproject.toml`) & v1 Contract](/docs/guide/#manifest-pyprojecttoml--v1-contract).
- **Icons** (`lfs_plugins.icon_manager`): `get_icon(name)`, `get_ui_icon(name)`, `get_scene_icon(name)`, `get_plugin_icon(name, plugin_path, plugin_name)` plus native `lf.load_icon(name)` / `lf.free_icon(id)` (all return opaque Vulkan UI texture IDs, `0` on failure).
- **GPU memory helper**: `lfs_plugins.get_gpu_memory()` returns PyTorch's CUDA allocated bytes (`0` when PyTorch/CUDA is unavailable); use `lf.diagnostics.collect()` for native system/CUDA diagnostics.
- **Plugin errors** (`lfs_plugins.errors`): `PluginError`, `PluginLoadCancelled`, `PluginVersionError`; inspect failures via `lf.plugins.get_state()`, `get_error()`, and `get_traceback()`.
