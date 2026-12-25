# Agent Guide

This repository exposes a large local MCP surface for LichtFeld Studio. When the task is to drive the app, inspect runtime state, manipulate the GUI, run training, edit selections, or export data, prefer MCP discovery before reading C++.

## Fast Start

- MCP server config lives in `.mcp.json`.
- Repo MCP config launches `scripts/lichtfeld_mcp_bridge.py`, which starts LichtFeld Studio and then proxies MCP over the local HTTP endpoint.
- Default HTTP endpoint after startup: `http://localhost:45677/mcp`.
- Initialize first, then use `tools/list` and `resources/list`.
- Read these resources before guessing tool names or argument shapes:
  1. `lichtfeld://runtime/catalog`
  2. `lichtfeld://runtime/state`
  3. `lichtfeld://ui/state`
  4. `lichtfeld://scene/state`
  5. `lichtfeld://selection/current`

Pull narrower resources only when needed:

- `lichtfeld://ui/screen`
- `lichtfeld://ui/tools`
- `lichtfeld://ui/menus`
- `lichtfeld://ui/panels`
- `lichtfeld://operators/registry`
- `lichtfeld://operators/modal_state`
- `lichtfeld://scene/nodes`
- `lichtfeld://scene/selected_nodes`
- `lichtfeld://runtime/jobs/<job_id>`
- `lichtfeld://runtime/events/<event_type>`

## Operating Rules

- Prefer the bridge-backed `.mcp.json` entry when you want Codex to start LichtFeld for you. Use the raw HTTP endpoint only if LichtFeld is already running.
- Prefer resources for discovery and current state; use tools for mutations.
- Check tool metadata before invoking. `annotations` contains only the standard MCP hints `readOnlyHint`, `destructiveHint`, and `idempotentHint`. LichtFeld metadata is under `_meta`, using keys such as `app.lichtfeld/category`, `app.lichtfeld/kind`, `app.lichtfeld/runtime`, `app.lichtfeld/thread_affinity`, `app.lichtfeld/long_running`, and `app.lichtfeld/user_visible`.
- For long-running operations, pair the mutating call with `runtime_job_describe`, `runtime_job_wait`, or `runtime_events_tail` instead of sleeping.
- Do not guess operator ids, menu paths, panel ids, or UI tool ids. Read `operators/registry`, `ui/tools`, or `ui/menus` first.
- After selection writes, confirm with `selection_get` or `lichtfeld://selection/current`.
- SOG, SSOG, SPZ, USD, HTML, and RAD use the managed GUI export worker and wait for completion. Call `scene_export_status` or `scene_export_cancel` in a separate request while an export runs.
- `editor_run` can wait inline. For longer scripts, use `editor_is_running`, `editor_wait`, and `editor_get_output`.

## Important Runtime Job IDs

- `training.main`
- `editor.python`
- `import.dataset`
- `export.scene`
- `export.video`
- `operator.modal`
- `nodes.evaluate`

## Default Playbooks

### Build A Node Graph

- read `lichtfeld://nodes/types`, `lichtfeld://nodes/trees`, and `lichtfeld://scene/nodes`
- `nodes_tree_create`, then `nodes_node_add`, `nodes_node_set_input`, `nodes_link` / `nodes_unlink` using exact descriptor identifiers
- `nodes_modifier_add` with the target scene node and the graph, each by unique name or UUID
- `nodes_editor_open`, `nodes_editor_show`, `nodes_editor_arrange`; inspect `lichtfeld://nodes/editor`
- `nodes_evaluate`, then watch `nodes.evaluate` through `runtime_job_wait` or `runtime_events_tail`
- for reusable parts, add stable sockets with `nodes_interface_add`, select a connected subset with `nodes_group_make`, then use `nodes_group_set_graph` or `nodes_group_make_single_user` for instances; inspect resolved sockets before linking
- use `nodes_editor_enter_group` / `nodes_editor_exit_group` to edit the referenced graph in context, and verify the breadcrumb in `lichtfeld://nodes/editor`
- inspect `lichtfeld://nodes/stacks/<scene UUID>` before `nodes_modifier_apply`; changes use shared undo/redo
- start discoverable workflows with `nodes.template_list` and `nodes.template_apply`; every apply creates a fresh graph

### Load Dataset And Train

- `scene_load_dataset` or `scene_load_checkpoint`
- read `lichtfeld://scene/state`
- `training_start`
- watch `training.main` through `runtime_job_*` or `runtime_events_tail`

### Manipulate UI Or Operators

- read `lichtfeld://ui/state`
- inspect `lichtfeld://ui/tools`, `lichtfeld://ui/menus`, or `lichtfeld://operators/registry`
- call `ui_*` or `operator_*`
- if the tool goes modal, watch `operator.modal` and `lichtfeld://operators/modal_state`
- for confirm/input overlays, `ui_modal_get` then `ui_modal_press` with a button label

### Work On Gaussian Selection

- use `selection_rect`, `selection_click`, `selection_brush`, `selection_lasso`, or `selection_by_description`
- verify via `selection_get` or `lichtfeld://selection/current`
- then call `gaussians_read`, `gaussians_write`, `transform_*`, `scene_*`, or `operator_invoke`

## Docs

See `docs/docs/development/mcp/` for the repo-local MCP guide and workflow recipes.
