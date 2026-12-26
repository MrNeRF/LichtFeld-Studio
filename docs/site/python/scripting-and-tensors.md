---
title: "Python Scripting & CUDA Tensors"
description: "Automate LichtFeld Studio v0.5.5 with CUDA Tensors, lf.io, SplatData editing, headless scripts, and training hooks."
section: "python-plugins"
order: 1
version: "0.5.5"
badge: "Executable"
summary: "CUDA tensors, NumPy & DLPack interop, lf.io, scene editing, headless scripts, and training hooks."
---

LichtFeld Studio v0.5.5 embeds Python 3.12 with native nanobind bindings (`import lichtfeld as lf`) exposing GPU tensors, file and `.licht` project I/O, scene graph inspection, training hooks, and automation submodules. Every executable example on this page is backed by a real script verified against LichtFeld Studio `v0.5.5`.

## Execution Environments

Choose the runtime that matches your workflow:

| Runtime | How to launch | Live GUI / Scene | Best for |
| --- | --- | --- | --- |
| **Embedded headless runner** | `LichtFeld-Studio --headless --python-script script.py` | Headless app runtime (optional `-d` trainer) | CI automation, training hooks, batch conversions, `.licht` inspection |
| **Built-in Python Editor & Console** | Open the Python Console / Scripts panel inside LichtFeld Studio | Live Vulkan viewer, active `Scene`, UI panels, `OptimizationParams` | Interactive scene edits, inspecting Gaussians, rapid plugin prototyping |
| **Standalone ABI-matched Python 3.12** | Run bundled Python 3.12 with `PYTHONPATH` pointing to the build's `src/python` | No live GUI (`lf.get_scene()` is `None`); full CUDA `Tensor`, `lf.io`, `SplatData`, `lf.animation`, `lf.mesh` | Data pipelines, offline conversion tests, unit testing |

```bash check="cli" title="Run a script headlessly with or without training"
# Standalone headless automation (no GUI window)
LichtFeld-Studio --headless --python-script my_automation.py

# Attach training hooks to a headless training run
LichtFeld-Studio --headless -d ./dataset -o ./output --iter 7000 --python-script my_hooks.py
```

### Interactive Debugging with `debugpy`

Inside the built-in Python Editor or a plugin's `on_load()`, start a `debugpy` listener to attach VS Code breakpoints to the embedded Python 3.12 interpreter:

```python check="typecheck" title="Start a debugpy listener inside LichtFeld Studio"
import lichtfeld as lf


def enable_debugger(port: int = 5678) -> None:
    try:
        import debugpy  # type: ignore[import-not-found]
    except ImportError:
        lf.log.warn("debugpy is not installed; install it with lf.packages.install('debugpy')")
        return
    debugpy.listen(("127.0.0.1", port))
    lf.log.info(f"debugpy listening on 127.0.0.1:{port}")
```

For full VS Code and Pyright configuration, see [IDE Setup & Debugging](/docs/guide/#ide-setup--debugging) in the Plugin Developer Guide.

## CUDA Tensors, NumPy & DLPack Interop

`lf.Tensor` stores n-dimensional arrays on `"cuda"` or `"cpu"` with familiar creation helpers (`zeros`, `ones`, `full`, `arange`, `linspace`, `rand`, `randn`, `cat`, `stack`, `where`), element-wise operators, reductions, and zero-copy buffer bridges:

![Python interop boundary: nanobind moves objects across Python and C++ while DLPack shares CUDA tensor buffers with zero copy](../assets/python-dlpack-architecture.svg)

- **NumPy bridge**: `lf.Tensor.from_numpy(arr)` and `tensor.numpy()` copy cleanly across host and device (long transfers in `.cpu()`, `.cuda()`, `.sync()`, and `.numpy()` release the GIL).
- **DLPack bridge**: `lf.Tensor.from_dlpack(obj)` and `tensor.__dlpack__()` interoperate directly with NumPy on CPU and PyTorch on CUDA without extra copies.
- **Colormaps and matrices**: `lf.mat4(rows)` constructs 4x4 transform matrices; `lf.colormap(values, name="jet")` maps scalar `[N]` tensors to `[N, 3]` RGB colors (`"jet"` is the built-in colormap in `v0.5.5`).

```python snippet="python/tensor_basics.py" exec="python" title="CUDA Tensor operations, NumPy & DLPack interop" run="python3.12 docs/snippets/python/tensor_basics.py"
```

## File & Project I/O (`lf.io`)

Use `lf.io` when reading, converting, or validating assets directly without mutating the live viewport scene:

- **Splat formats**: `lf.io.load()` detects `.ply`, `.spz`, `.sog`, `.ssog`, point clouds, meshes, and dataset directories, returning a `LoadResult` with `.splat_data`, `.point_cloud`, `.cameras`, `.scene_center`, and `.loader_used`.
- **Exporters**: `save_ply()` (with optional custom per-vertex float `extra_attributes`), `save_spz(..., version=4)` (zstd) or `version=3` (legacy gzip), `save_sog()`, `save_ssog()`, `save_usd()`, `save_nurec_usdz()`, `export_html()`, and `save_image()`.
- **`.licht` project containers**: inspect, verify, check storage stats, and export `.licht` files natively using `inspect_project()`, `verify_project_file()`, `project_storage_stats()`, `inspect_project_details()`, and `export_project_as()`.

```python snippet="python/io_load_save.py" exec="python" title="Load, convert (.ply/.spz/.sog), and verify .licht projects" run="python3.12 docs/snippets/python/io_load_save.py"
```

For full `.licht` container semantics and export format tradeoffs, see [Projects & File Formats](/docs/getting-started/projects-and-formats/).

## Inspecting Scenes, `SplatData`, and Datasets

A Gaussian splat asset exposes both raw storage views (`means_raw`, `sh0_raw`, `scaling_raw`, `rotation_raw`, `opacity_raw`) and activated tensors (`get_opacity()`, `get_scaling()`, `get_rotation()`, `get_colors_rgb()`, `get_shs()`). Note that `shN_raw` materializes canonical `[N, (degree + 1)**2 - 1, 3]` storage from the internal swizzled layout; for selective CPU reads during training, prefer `SplatData.shN_rows(rows, degree)`.

Inside the viewer, `lf.get_scene()` returns the live `lf.scene.Scene` graph (`get_nodes()`, `add_splat()`, `add_group()`, `combined_model()`). In standalone Python scripts, `lf.get_scene()` returns `None` and you operate directly on `LoadResult.splat_data`, `LoadResult.cameras`, and `LoadResult.point_cloud`.

```python snippet="python/scene_inspection.py" exec="python" title="Inspect SplatData, COLMAP datasets, cameras, and 4x4 transforms" run="python3.12 docs/snippets/python/scene_inspection.py"
```

## Selection & Editing Gaussians

Edits operate on CUDA tensors attached to each `SplatData` payload:

- Update base colors with `sd.set_colors_rgb(rgb)` (handles SH0 encoding automatically).
- Hide Gaussians non-destructively with `sd.soft_delete(bool_mask)`, restore selectively with `sd.undelete(mask)` or completely with `sd.clear_deleted()`, and permanently compact with `sd.apply_deleted()`.
- `apply_deleted()` preserves the model unchanged (returning `0`) if a mask would delete every remaining Gaussian.
- When mutating a live scene node's `node.splat_data()`, always call `scene.notify_changed()` afterward so the Vulkan renderer refreshes (`scene.invalidate_cache()` alone does not trigger a redraw).

```python snippet="python/selection_and_editing.py" exec="python" title="Recolor, soft-delete, restore, and compact Gaussians" run="python3.12 docs/snippets/python/selection_and_editing.py"
```

Inside the live viewer, you can also drive interactive selections via `scene.set_selection_mask(mask)`, `scene.preview_selection_mask(mask)` / `commit_selection_preview()`, named `SelectionGroup` entries, and the lower-level `lf.selection` primitives. See [Scene API](/docs/api-reference/#scene-api-lfscene) and [Selection Primitives](/docs/api-reference/#selection-primitives-lfselection).

## Training & Dataset Parameters

`lf.optimization_params()` and `lf.dataset_params()` expose the complete `v0.5.5` parameter metadata registry (`get_all_properties()`, `prop_info(name)`) in every runtime, and bind directly to the active trainer's settings when `has_params()` is `True`.

```python snippet="python/optimization_params.py" exec="python" title="Inspect OptimizationParams, DatasetParams, enums, and JSON presets" run="python3.12 docs/snippets/python/optimization_params.py"
```

See [Training & Optimization](/docs/workflows/training-and-optimization/) and [Configuration Reference](/docs/reference/configuration/) for strategy defaults (`mrnf`, `mcmc`, `igs+`) and all 152 optimization keys.

## Headless Automation Scripts

Pass `--headless --python-script <file>` to execute a Python workflow inside the LichtFeld Studio binary without opening a Vulkan window. The runner pre-imports `lichtfeld`, sets `__file__`, routes `lf.log.*` into the application log, and propagates non-zero exit codes cleanly for CI jobs.

```python snippet="python/headless_script.py" exec="headless-python" title="Headless filtering, export, .licht verification, and animation evaluation" run="LichtFeld-Studio --headless --python-script docs/snippets/python/headless_script.py"
```

## Training Hooks & Control Sessions

LichtFeld Studio provides seven training lifecycle hooks: `training_start`, `iteration_start`, `pre_optimizer_step`, `post_step`, `training_end`, `save_start`, and `save_end`.

- **Use `lf.ControlSession()` in plugins and reusable scripts**: calling `session.clear()` (and releasing the reference) cleanly unregisters every callback on plugin unload. Module-level `@lf.on_*` decorators remain active until process exit.
- **Hook payloads**: every step callback receives a `dict` containing `iteration`, `iterations`, `loss`, `num_splats`, `is_refining`, and `is_paused`. `on_training_end` adds `terminal_state` (`"completed"`, `"stopped"`, or `"failed"`). `on_save_start` / `on_save_end` add `snapshot_id`, `path`, `type`, and (on end) `ok`, `error`, `generation`, `bytes`, and `seconds`.

```python snippet="python/training_hooks.py" exec="python" title="Lifecycle-safe training hooks with lf.ControlSession" run="python3.12 docs/snippets/python/training_hooks.py"
```

## Additional v0.5.5 Submodules

Beyond tensors and file I/O, LichtFeld Studio `v0.5.5` exposes dedicated submodules for pipelines, automation, media capture, geometry, and shaders:

| Submodule | Primary capabilities | Example entry points |
| --- | --- | --- |
| `lf.pipeline` | Composable selection, transform, and edit chains (`\|` operator) | `Pipeline`, `select.grow()`, `transform.translate()`, `edit.duplicate()` |
| `lf.scripts` | Scripts panel registry and batch script runner | `get_scripts()`, `set_script_enabled()`, `run(paths)` |
| `lf.packages` | `uv`-backed user venv management and stub discovery | `init()`, `install()`, `install_torch()`, `typings_dir()` |
| `lf.keymap` | Input profiles, action lookup, conflict checks, interactive capture | `get_action_for_key()`, `set_binding()`, `export_profile()` |
| `lf.animation` | Multi-track property keyframes (`bool`..`mat4`) and camera timelines | `Timeline`, `AnimationClip`, `AnimationTrack` |
| `lf.mesh` | OpenMesh `TriMesh`/`PolyMesh`, `MeshData`, readers/writers, decimators | `read_trimesh()`, `write_mesh()`, `TriMeshDecimater` |
| `lf.mcp` | Register Python MCP tools and call/read shared MCP tools & resources | `@lf.mcp.tool()`, `list_tools()`, `call_tool()`, `read_resource()` |
| `lf.capture` / `lf.slam` | Unified multi-lens capture, SAM 2 range masking, calibrated SLAM | `capture.open()`, `CaptureRange`, `slam.Session`, `ScenePublisher` |
| `lf.shaders` | Manage draw-driven user Slang shaders and live parameters | `set_source()`, `bind()`, `set_param()`, `wait()` |

```python check="typecheck" title="Chain selection and transform operations with lf.pipeline"
import lichtfeld as lf

pipe = (
    lf.pipeline.Pipeline("grow-and-lift")
    | lf.pipeline.select.grow(radius=0.05)
    | lf.pipeline.transform.translate(delta=(0.0, 0.1, 0.0))
)
if pipe.poll():
    result = pipe.execute()
    lf.log.info(f"Pipeline result: {result}")
```

```python check="typecheck" title="Register a Python MCP tool via lf.mcp"
from typing import Any
import lichtfeld as lf


def splat_summary(args: dict[str, Any]) -> dict[str, Any]:
    del args
    scene = lf.get_scene()
    return {
        "has_scene": scene is not None,
        "gaussians": scene.total_gaussian_count if scene is not None else 0,
    }


lf.mcp.register_tool(
    splat_summary,
    name="my_tools.splat_summary",
    description="Return Gaussian count for the active scene",
)
```

Continue to [RmlUI Panels & UI Design Language](/docs/python/rmlui-and-ui/), the [Plugin Developer Guide](/docs/guide/), or the complete [Python & Plugin API Reference](/docs/api-reference/).
