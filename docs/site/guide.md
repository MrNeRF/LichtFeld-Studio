---
title: "Plugin Developer Guide"
description: "Complete LichtFeld Studio v0.5.5 plugin guide covering scaffolding, pyproject.toml manifests, panels, operators, tools, properties, signals, capabilities, hot reload, and publishing."
section: "python-plugins"
order: 3
version: "0.5.5"
badge: "Plugin Guide"
summary: "End-to-end v0.5.5 plugin lifecycle with installable hello-panel and selection-operator examples."
---

LichtFeld Studio plugins extend the application with RmlUI panels, typed operators, viewport tools, reactive signals, training hooks, and shared capabilities. Plugins live in `~/.lichtfeld/plugins/<name>/` and are ordinary Python 3.12 packages with a `pyproject.toml` manifest and an `__init__.py` entry point.

Related references: [Python Scripting & CUDA Tensors](/docs/python/scripting-and-tensors/), [RmlUI Panels & UI Design Language](/docs/python/rmlui-and-ui/), and the [Python & Plugin API Reference](/docs/api-reference/).

## Learning Path

`lf.ui.Panel` is one unified public base class that scales progressively without rewrites:

| Stage | Goal | Key APIs |
| --- | --- | --- |
| **1. Immediate-mode panel** | Ship a working sidebar tab with `draw(ui)` only | `lf.ui.Panel`, `ui.row()`, `ui.button_styled()` |
| **2. Retained shell & styling** | Add `style` or `.rml`/`.rcss` without rewriting `draw(ui)` | `template`, `style`, `height_mode`, `#im-root` |
| **3. Reactive retained panel** | Bind RML data models to `RuntimeState` with `update_policy = "dirty"` | `on_bind_model()`, `PanelStateBinding`, `RuntimeState` |
| **4. Operators & Capabilities** | Add reusable typed actions and cross-plugin APIs | `Operator`, `PropertyGroup`, `CapabilityRegistry` |
| **5. Tools, Hooks & Publishing** | Register toolbar tools, training hooks, and publish to the Marketplace | `ToolDef`, `ControlSession`, `pyproject.toml` v1 |

![LichtFeld Studio v0.5.5 plugin lifecycle from pyproject.toml discovery and isolated .venv through on_load() registration, hot reload, and plugin check](./assets/plugin-lifecycle.svg)

## Quick Start & Scaffolding

### Plugin Directory Layout

```text
~/.lichtfeld/plugins/my_plugin/
├── pyproject.toml            # Required v1 plugin manifest ([project] + [tool.lichtfeld])
├── __init__.py               # Required entry point defining on_load() and on_unload()
├── panels/
│   └── main_panel.py         # lf.ui.Panel subclasses
├── ui/
│   ├── main_panel.rml        # Optional RmlUI template
│   ├── main_panel.rcss       # Static layout stylesheet (dp units)
│   └── main_panel.theme.rcss # Optional theme-token overrides
├── operators/                # Optional Operator subclasses
│   └── my_operator.py
└── icons/                    # Optional PNG icons for toolbar tools
    └── my_icon.png
```

### Scaffold & Validate with CLI or Python

Use the `LichtFeld-Studio plugin` CLI when you want a full development scaffold (source files, isolated `.venv`, `.vscode/`, and `pyrightconfig.json`), and validate plugins at any time with `plugin check`:

```bash check="cli" title="Scaffold, validate, and list plugins via CLI"
LichtFeld-Studio plugin create my_plugin
LichtFeld-Studio plugin check my_plugin
LichtFeld-Studio plugin list
```

To generate the source package only from inside the app's Python console:

```python check="typecheck" title="Create a minimal source scaffold from Python"
import lichtfeld as lf

plugin_path = lf.plugins.create("my_plugin")
lf.log.info(f"Created plugin scaffold at {plugin_path}")
```

## Manifest (`pyproject.toml`) & v1 Contract

LichtFeld Studio v0.5.5 enforces the strict **v1 plugin manifest** (`lf.PLUGIN_API_VERSION == "1.0"`):

- `[project]` requires `name`, `version`, and `description`.
- `[tool.lichtfeld]` requires `hot_reload`, `plugin_api` (PEP 440 range, e.g. `">=1,<2"`), `lichtfeld_version` (PEP 440 range, e.g. `">=0.5.5"`), and `required_features` (list of host feature flags).
- Supported host features in `v0.5.5` (`lf.plugins.FEATURES`): `"capabilities.v1"`, `"menus.v1"`, `"operators.v1"`, `"panels.v1"`, `"settings.v1"`, and `"signals.v1"`.
- Legacy `min_lichtfeld_version` and `max_lichtfeld_version` fields are rejected.
- Only declare `[project].dependencies` when your plugin installs third-party PyPI packages into its isolated `.venv` (if `dependencies` is present in `pyproject.toml`, `LichtFeld-Studio plugin check` verifies that `.venv` exists and dependencies are synced).

```toml check="plugin-toml" title="Complete v1 plugin manifest with optional Python dependencies"
[project]
name = "example-plugin"
version = "0.1.0"
description = "Example LichtFeld Studio v0.5.5 plugin"
authors = [{ name = "Your Name" }]

[tool.lichtfeld]
hot_reload = true
auto_start = false
entry_point = "__init__"
plugin_api = ">=1,<2"
lichtfeld_version = ">=0.5.5"
required_features = ["panels.v1", "operators.v1"]
```

## Example 1: Installable `hello-panel` Plugin

Every file below is a real, validated plugin under `docs/snippets/plugins/hello-panel/` that passes `LichtFeld-Studio plugin check hello-panel` and `pyright` cleanly.

### Manifest (`pyproject.toml`)

```toml snippet="plugins/hello-panel/pyproject.toml" exec="plugin" title="plugins/hello-panel/pyproject.toml"
```

### Entry Point (`__init__.py`)

Every plugin entry point defines `on_load()` and `on_unload()`. Unregister classes in reverse order on unload so hot reload leaves zero stale registrations.

```python snippet="plugins/hello-panel/__init__.py" exec="plugin" title="plugins/hello-panel/__init__.py"
```

### Hybrid Panel (`panels/hello_panel.py`)

`HelloPanel` binds reactive scene metrics to an RmlUI data model using `update_policy = "dirty"` and `PanelStateBinding`, while also rendering immediate-mode buttons into `#im-root`.

```python snippet="plugins/hello-panel/panels/hello_panel.py" exec="plugin" title="plugins/hello-panel/panels/hello_panel.py"
```

### Template & Stylesheet (`ui/hello_panel.rml`, `ui/hello_panel.rcss`)

```rml snippet="plugins/hello-panel/ui/hello_panel.rml" exec="rml" title="plugins/hello-panel/ui/hello_panel.rml"
```

```rcss snippet="plugins/hello-panel/ui/hello_panel.rcss" exec="rcss" title="plugins/hello-panel/ui/hello_panel.rcss"
```

## Example 2: Installable `selection-operator` Plugin

Operators wrap undoable or parameterized scene actions, and Capabilities expose those actions to other plugins and automation workflows. The complete `selection-operator` plugin under `docs/snippets/plugins/selection-operator/` passes `LichtFeld-Studio plugin check selection-operator` and `pyright` with zero errors.

### Manifest (`pyproject.toml`)

```toml snippet="plugins/selection-operator/pyproject.toml" exec="plugin" title="plugins/selection-operator/pyproject.toml"
```

### Entry Point with Capability Registration (`__init__.py`)

```python snippet="plugins/selection-operator/__init__.py" exec="plugin" title="plugins/selection-operator/__init__.py"
```

### Typed Operator Implementation (`operators/prune_low_opacity.py`)

```python snippet="plugins/selection-operator/operators/prune_low_opacity.py" exec="plugin" title="plugins/selection-operator/operators/prune_low_opacity.py"
```

## Panels, Spaces & Layout Composition

### Panel Spaces & Embedding

Use the typed `lf.ui.PanelSpace`, `lf.ui.PanelHeightMode`, `lf.ui.PanelOption`, and `lf.ui.PollDependency` enums (string enum literals are rejected during `lf.register_class()`):

- `MAIN_PANEL_TAB`: dedicated tab in the right sidebar category rail (default for plugins).
- `FLOATING`: independent resizable floating window (supply `size = (width, height)`).
- `SIDE_PANEL`, `BOTTOM_DOCK`, `LEFT_DOCK`, `SCENE_HEADER`, `STATUS_BAR`, `VIEWPORT_OVERLAY`.
- **Embed in an existing tab**: set `parent = "lfs.rendering"` or `parent = "lfs.training"` without overriding `space`.
- **Replace a built-in panel**: register a panel with the same `id` (for example `id = "lfs.training"`).

### Composable Immediate Sub-Layouts

Inside `draw(self, ui)`, compose responsive rows, columns, boxes, splits, and grids with automatic cascading state (`enabled`, `active`, `alert`):

```python check="typecheck" title="Immediate-mode panel with sub-layouts and GPU texture preview"
from typing import Any
import lichtfeld as lf


class QuickPreviewPanel(lf.ui.Panel):
    id = "example.quick_preview"
    label = "Quick Preview"
    space = lf.ui.PanelSpace.FLOATING
    order = 120

    def __init__(self) -> None:
        self._enabled = True
        self._texture = lf.ui.DynamicTexture()
        self._preview = lf.Tensor.rand([128, 128, 3], device="cuda")

    def draw(self, ui: Any) -> None:
        _, self._enabled = ui.checkbox("Enable Controls", self._enabled)
        with ui.column() as col:
            col.enabled = self._enabled
            with col.row() as row:
                if row.button_styled("Refresh", "primary"):
                    self._preview = lf.Tensor.rand([128, 128, 3], device="cuda")
                row.button_styled("Reset", "secondary")
        self._texture.update(self._preview)
        ui.image(self._texture.id, (128, 128))

    def on_unmount(self, doc: Any) -> None:
        del doc
        self._texture.destroy()
```

For full RmlUI markup, `.theme.rcss` design tokens, scrub controls, menus, and dialogs, see [RmlUI Panels & UI Design Language](/docs/python/rmlui-and-ui/).

## Modal Operators & Undo Transactions

For interactive viewport tools, override `invoke(context, event)` to return `{"RUNNING_MODAL"}` and handle events inside `modal(context, event)`:

```python check="typecheck" title="Modal distance-measuring operator"
from typing import Any
import lichtfeld as lf
from lfs_plugins.types import Event, Operator


class MeasurePixelsOperator(Operator):
    label = "Measure Screen Distance"
    description = "Click two screen points to measure distance in pixels"
    options: set[str] = set()

    def __init__(self) -> None:
        super().__init__()
        self._start: tuple[float, float] | None = None

    def invoke(self, context: Any, event: Event) -> set[str]:
        del context, event
        self._start = None
        return {"RUNNING_MODAL"}

    def modal(self, context: Any, event: Event) -> set[str]:
        del context
        if event.type == "ESC":
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            pos = (event.mouse_x, event.mouse_y)
            if self._start is None:
                self._start = pos
                return {"RUNNING_MODAL"}
            dx = pos[0] - self._start[0]
            dy = pos[1] - self._start[1]
            lf.log.info(f"Distance: {(dx * dx + dy * dy) ** 0.5:.1f} px")
            return {"FINISHED"}
        return {"RUNNING_MODAL"}

    def cancel(self, context: Any) -> None:
        del context
        self._start = None
```

Group multi-step custom mutations into a single history step using `with lf.undo.transaction("My Action"):` or push explicit callbacks with `lf.undo.push(...)`. Only include `"UNDO"` in `Operator.options` when every mutation is recorded in history.

## Toolbar Tools & Native Transform Gizmos

Register custom viewport toolbar buttons (with optional submodes, pivot modes, and PNG icons placed in `icons/`) via `ToolDef` and `ToolRegistry`:

```python check="typecheck" title="Register a viewport toolbar tool with submodes"
from pathlib import Path
from lfs_plugins.tool_defs.definition import PivotModeDef, SubmodeDef, ToolDef
from lfs_plugins.tools import ToolRegistry


def register_measure_tool(plugin_root: Path) -> None:
    tool = ToolDef(
        id="my_plugin.measure",
        label="Measure",
        icon="ruler",
        group="utility",
        order=100,
        description="Measure scene distances and bounds",
        submodes=(
            SubmodeDef("distance", "Distance", "ruler"),
            SubmodeDef("bounds", "Bounds", "box"),
        ),
        pivot_modes=(
            PivotModeDef("center", "Selection Center", "circle-dot"),
        ),
        poll=lambda ctx: bool(getattr(ctx, "has_scene", False)),
        plugin_name="my_plugin",
        plugin_path=str(plugin_root),
    )
    ToolRegistry.register_tool(tool)
```

For reusable 3D translate/rotate/scale handles attached to a scene node or custom Python callbacks, use `lf.TransformGizmo`, `lf.TranslationGizmo`, `lf.RotationGizmo`, or `lf.ScaleGizmo`, and call `gizmo.detach()` (or `lf.clear_transform_gizmos()`) in `on_unload()`.

## Typed Properties (`PropertyGroup`)

Both `Operator` subclasses and standalone `PropertyGroup` singletons support validated, range-clamped descriptors (`FloatProperty`, `IntProperty`, `BoolProperty`, `StringProperty`, `EnumProperty`, `FloatVectorProperty`, `IntVectorProperty`, `TensorProperty`, `CollectionProperty`, `PointerProperty`):

```python check="typecheck" title="Validated PropertyGroup singleton with typed descriptors"
from lfs_plugins.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    PropertyGroup,
    StringProperty,
)


class CleanupSettings(PropertyGroup):
    min_opacity = FloatProperty(default=0.05, min=0.0, max=1.0, subtype="FACTOR")
    apply_permanently = BoolProperty(default=False, name="Apply Permanently")
    export_dir = StringProperty(default="exports", subtype="DIR_PATH")
    tint_color = FloatVectorProperty(default=(1.0, 1.0, 1.0), size=3, subtype="COLOR")
    mode = EnumProperty(
        items=[
            ("soft", "Soft Delete", "Hide Gaussians non-destructively"),
            ("compact", "Compact", "Permanently remove deleted Gaussians"),
        ]
    )


settings = CleanupSettings.get_instance()
settings.min_opacity = 0.1
```

Property `update` callbacks receive `(owner, None)` after assignment; inspect `owner.<field>` inside the callback.

## Scene Access, Signals & Capabilities

### Live Scene Edits

Always inspect `lf.get_scene()` before reading or editing nodes. Remember that `scene.combined_model()` returns a merged render view (or `None`); modify each node's `node.splat_data()` and call `scene.notify_changed()` so the viewport redraws immediately.

### Reactive Signals & `RuntimeState`

Create local reactive state with `Signal`, `ComputedSignal`, `ThrottledSignal`, and `Batch` from `lfs_plugins.ui.signals`, and subscribe with `signal.subscribe_as("my_plugin", cb)` so plugin unload cleans up subscriptions automatically. For application state (`iteration`, `loss`, `training_state`, `eval_psnr`, `scene_generation`, `selection_generation`, `active_tool`), import `RuntimeState` from `lfs_plugins.ui`.

### Cross-Plugin Capabilities

Register capabilities in `on_load()` with `CapabilityRegistry.instance().register(...)` (or `lf.plugins.register_capability(...)`) and clean them up in `on_unload()` with `unregister_all_for_plugin(plugin_name)` as shown in [selection-operator](#example-2-installable-selection-operator-plugin). Handlers receive `(args: dict, ctx: PluginContext)` and return a JSON-serializable `dict`.

## Training Hooks in Plugins

Inside an unloadable plugin, NEVER leave dangling module-level `@lf.on_*` decorators — always own registrations inside a `lf.ControlSession()` and call `clear()` in `on_unload()`:

```python check="typecheck" title="Unload-safe training hook controller in a plugin"
from typing import Any
import lichtfeld as lf


class AutoSaveController:
    def __init__(self, every_n_steps: int = 5000) -> None:
        self._every = every_n_steps
        self._last_saved = 0
        self._hooks: lf.ControlSession | None = lf.ControlSession()
        self._hooks.on_post_step(self._on_step)

    def _on_step(self, payload: dict[str, Any]) -> None:
        step = int(payload.get("iteration", 0))
        if step - self._last_saved >= self._every:
            lf.project_save()
            self._last_saved = step

    def close(self) -> None:
        if self._hooks is not None:
            self._hooks.clear()
            self._hooks = None
```

## Hot Reload, Dependencies & Plugin Diagnostics

When `hot_reload = true` in `pyproject.toml`, LichtFeld Studio watches your plugin directory and automatically runs `on_unload()` followed by `on_load()` on edits (`lf.plugins.start_watcher()` / `stop_watcher()` control watching explicitly).

- **Isolated dependencies**: packages declared in `[project].dependencies` are installed into each plugin's `.venv` via bundled Python 3.12 and `uv` (`--no-managed-python --no-python-downloads`).
- **State & traceback inspection**: check `lf.plugins.get_state(name)` (`UNLOADED`, `INSTALLING`, `LOADING`, `ACTIVE`, `ERROR`, `DISABLED`), `lf.plugins.get_error(name)`, and `lf.plugins.get_traceback(name)`.
- **Persistent storage**: store plugin preferences via `lf.plugins.settings(name)` and durable files in `lf.plugins.data_dir(name)`.

## IDE Setup & Debugging

Point Pyright / Pylance at LichtFeld Studio's `v0.5.5` type stubs (`lf.packages.typings_dir()` or `docs/harness/v0.5.5/stubs`) and your plugin's `.venv` for full autocomplete and type checking:

```json snippet="configs/pyrightconfig.json" exec="config-json" title="Recommended pyrightconfig.json for LichtFeld Studio v0.5.5 plugins"
```

To step through plugin code with VS Code breakpoints, start `debugpy.listen(5678)` in `on_load()` and attach with this `.vscode/launch.json` configuration:

```json check="json" title=".vscode/launch.json for attaching debugpy"
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Attach to LichtFeld Plugin",
      "type": "debugpy",
      "request": "attach",
      "connect": {
        "host": "127.0.0.1",
        "port": 5678
      }
    }
  ]
}
```

## Installing & Publishing to the Marketplace

Users can install plugins directly from the built-in Plugin Marketplace UI, from GitHub repositories, or from Python:

```python check="typecheck" title="Discover, install, update, and reload plugins from Python"
import lichtfeld as lf

# Search and install from the Marketplace registry
results = lf.plugins.search("selection")
lf.log.info(f"Found {len(results) if isinstance(results, list) else 0} matching plugins")

# Manage local plugins
loaded = lf.plugins.list_loaded()
lf.log.info(f"Loaded plugins: {loaded}")
```

Before publishing your repository to the LichtFeld Studio Plugin Marketplace:

1. Verify `LichtFeld-Studio plugin check <your_plugin>` exits with `OK` and code `0`.
2. Ensure `pyproject.toml` declares valid `name`, semantic `version`, `description`, `authors`, `hot_reload`, `plugin_api = ">=1,<2"`, `lichtfeld_version = ">=0.5.5"`, and exact `required_features`.
3. Confirm `on_unload()` releases every registered panel, operator, tool, capability, `ControlSession`, `DynamicTexture`, and `PanelStateBinding` so hot reload and disable/re-enable work cleanly.
4. Type-check your plugin against `v0.5.5` stubs with `pyright`.
