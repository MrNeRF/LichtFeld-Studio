---
sidebar_position: 1
---

# MCP Guide

This branch exposes a broad MCP surface for LichtFeld Studio. The goal of this section is not to repeat every tool signature. It is to make the surface fast to navigate so an agent can discover state, pick the right namespace, and execute the shortest safe sequence for a task.

## Working Contract

- Use MCP resources for discovery and current state.
- Use MCP tools for mutations and long-running actions.
- Read state before acting.
- Prefer targeted resources over code reading.
- Fall back to source only when the resource and tool metadata still leave ambiguity.

## Tool Metadata

In `tools/list`, `annotations` contains only the standard MCP hints `readOnlyHint`, `destructiveHint`, and `idempotentHint`. LichtFeld-specific metadata lives under `_meta` with namespaced keys: `app.lichtfeld/category`, `app.lichtfeld/kind`, `app.lichtfeld/runtime`, `app.lichtfeld/thread_affinity`, `app.lichtfeld/long_running`, and `app.lichtfeld/user_visible`.

## First Resources To Read

Read these first in most sessions:

1. `lichtfeld://runtime/catalog`
2. `lichtfeld://runtime/state`
3. `lichtfeld://ui/state`
4. `lichtfeld://scene/state`
5. `lichtfeld://selection/current`
6. `lichtfeld://history/state`

Then narrow further:

- `lichtfeld://ui/screen` for editor areas, the active 3D view, and layout
- `lichtfeld://ui/tools` for tool ids, active state, and availability
- `lichtfeld://ui/menus` for menu trees and invokable actions
- `lichtfeld://ui/panels` for panel ids and registry state
- `lichtfeld://operators/registry` for operator ids, flags, and input schemas
- `lichtfeld://scene/nodes` and `lichtfeld://scene/selected_nodes` for scene manipulation
- `lichtfeld://history/state` and `lichtfeld://history/stack` for undo/redo inspection
- `lichtfeld://runtime/jobs/<job_id>` and `lichtfeld://runtime/events/<event_type>` for long-running work

## Main Namespaces

| Namespace | Use |
| --- | --- |
| `scene_*` | Load datasets, checkpoints, scene nodes, exports |
| `training_*` | Training state, loss, and training control |
| `runtime_*` | Normalized job and event tracking |
| `ui_tool_*`, `ui_menu_*`, `ui_panel_*`, `ui_operator_*`, `ui_modal_*` | Drive the registered GUI surface, including confirm dialogs |
| `screen_*`, `view_*` | Editor areas and 3D views: `screen.get`/`split`/`join`/`close`/`swap`/`set_editor`/`maximize`/`reset`, `view.command`/`get_camera`/`set_camera`/`get_settings`/`set_settings`. Resource: `lichtfeld://ui/screen`. `camera.get`/`set_view`/`reset` take optional `view`. |
| `operator_*` | Introspect and invoke registered GUI operators, including modal flows |
| `selection_*` | Screen-space Gaussian selection |
| `transform_*` | Node transform inspection and edits |
| `gaussians_*` | Raw Gaussian tensor reads and writes |
| `history_*` | Shared undo/redo inspection, playback, and grouped transactions |
| `editor_*` | Python execution and Shader documents |
| `nodes_*` | [Node graphs, modifier stacks, evaluation and Node Editor](node-editor.md), without Python execution |
| `shader_*` | Shader assets, bindings, parameter overrides and diagnostics |
| `camera_*`, `render_*`, `sequencer_*` | View state, captures, and timeline workflows |

## Pointer Injection

`ui.pointer` drives the same SDL event and polled-pointer path as the physical mouse. Coordinates are window pixels, matching `render_capture_window`. Supported actions are `move`, `hover`, `down`, `up`, `wheel`, `pinch`, and `drag`; `drag` accepts `from`, `to`, `button`, `steps`, and optional Ctrl, Shift, Alt, or Meta modifiers. During an injected gesture the physical cursor is ignored, and normal input resumes after the injected button is released.

`hover` accepts `x`, `y` and optional `duration_ms` (1–10000, default 1000). It returns immediately and retains the pointer for delayed tooltips; capture after the 500 ms tooltip delay. Normal input resumes when the duration expires or another pointer action starts.

Use this tool for end-to-end GUI automation instead of pushing SDL events directly. A direct push does not update SDL's polled mouse state, which causes event-driven and per-frame GUI input to disagree.

`wheel` also accepts optional `x`, `y` to position the cursor for that event,
and `modifiers: ["ctrl"]` (or `["super"]`) for cursor-centered canvas zoom in trackpad mode. Unmodified wheel events zoom in mouse mode and pan in trackpad mode, using the same navigation preferences as the viewport.
For example, `{"action":"wheel","x":800,"y":600,"dy":-1,"modifiers":["ctrl"]}`.
Modifier names for all pointer actions are `ctrl`, `shift`, `alt`, and `super`.
`pinch` accepts a positive `scale` (1 means unchanged), plus optional `x`, `y`.
It injects `SDL_EVENT_PINCH_UPDATE` through the normal input path; for example
`{"action":"pinch","scale":1.1,"x":800,"y":600}`.

## Pre-training ROI and Crop

Before training, with the dataset point cloud selected, invoke `ui_tool_invoke` with `tool_id` set to `builtin.roi` or `builtin.crop`. The first activation creates the corresponding box; subsequent activations select the existing volume. Check `lichtfeld://ui/state` for the active tool and `lichtfeld://scene/nodes` for each volume's `crop_role` and UUID.

Use `crop_volume_get`, `crop_volume_set`, and `crop_volume_action` with a point cloud `owner` name or `owner_uuid` and `role` of `roi` or `crop`. Shape changes and geometry edits target only that role. Box bounds and ellipsoid radii are local; translation, XYZ rotation in radians, and scale use visualizer-world coordinates. Polygon vertices are local XY coordinates and `half_depth` is local. Supported actions are `fit`, `reset`, `delete`, and `apply`; only Crop can be applied. ROI supports box and polygon, while Crop also supports ellipsoid; an ellipsoid ROI from an older project loads and converts to a box or polygon.

From the Python editor, `lf.ui.activate_crop_tool("roi")` and `lf.ui.activate_crop_tool("crop")` activate the same workflows. `SceneNode.crop_role` exposes `"roi"` or `"crop"` for the dataset point cloud's volumes and `"roi"` for the training model's ROI, and `lf.ui.set_crop_polygon_outline(uuid, vertices)` updates an outline as one undoable action. Existing `role` properties continue to use `"primary"` and `"secondary"`.

## Runtime Model

`lichtfeld://runtime/catalog` is the bootstrap resource for long-running work. It advertises normalized job ids and event types, including:

- `training.main`
- `editor.python`
- `import.dataset`
- `export.scene`
- `export.video`
- `operator.modal`
- `nodes.evaluate`

When a tool can block or keep running, use the runtime APIs instead of sleeping:

- `runtime_job_list`
- `runtime_job_describe`
- `runtime_job_wait`
- `runtime_job_control`
- `runtime_events_tail`

## Recommended Reading Order

- [Connecting MCP Clients](connecting-clients.md) for client setup (Claude Desktop, Claude Code, in-repo agents)
- [Bootstrap](bootstrap.md) for the discovery-first workflow
- [Recipes](recipes/) for concrete task sequences
- [User shaders](recipes/user-shaders.md) for draw-driven assets, editor targets and persistence
- [Frame demand and idle verification](recipes/render-on-demand.md) for the runtime frame ledger and GPU idle test

## What Not To Do

- Do not guess operator ids or modal event shapes.
- Do not scan the entire source tree before checking `resources/list`, `tools/list`, and the bootstrap resources.
- Do not poll blindly when `runtime_job_wait` or `runtime_events_tail` can tell you what changed.
- Use a separate status or cancellation request when a managed scene export is in progress.
