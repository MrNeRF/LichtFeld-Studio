---
title: "RmlUI Panels & UI Design Language"
description: "Build themed RmlUI panels in LichtFeld Studio v0.5.5 with .rml templates, .rcss/.theme.rcss stylesheets, reactive data models, menus, dialogs, and scrub controls."
section: "python-plugins"
order: 2
version: "0.5.5"
summary: "RmlUI panel architecture, .rml/.rcss/.theme.rcss layers, reactive data models, design tokens, menus, dialogs, and themes."
---

LichtFeld Studio v0.5.5 renders its workspace chrome, docked sidebars, floating windows, and plugin panels through **RmlUI**. One unified `lf.ui.Panel` base class scales from immediate-mode `draw(ui)` widgets to full retained DOM templates with reactive data models and theme-aware stylesheets.

## The Four-Layer Architecture

Keep document structure, static layout, theme palette values, and runtime behavior strictly separated:

![Four-layer RmlUI architecture connecting .rml templates, .rcss layout, .theme.rcss tokens, and Python PanelStateBinding](../assets/rmlui-layers.svg)

| Layer | File / Owner | Owns | Must NOT own |
| --- | --- | --- | --- |
| **Structure** | `.rml` | Semantic DOM hierarchy, stable IDs, shared classes, `data-model` / `data-value` / `data-event-*` bindings | Palette hex literals, layout math, business logic |
| **Static Layout** | `.rcss` | Flex layout, `dp` spacing/dimensions, overflow, typography scale (`400` / `600` weight), transitions | Hardcoded dark/light theme colors |
| **Theme Styling** | `.theme.rcss` | Palette-driven `color`, `image-color`, `background-color`, `border-color`, themed decorators, shadows, radii via `@{...}` tokens | DOM structure or runtime state |
| **Runtime State** | Python / C++ | Data-model getters/setters, `RuntimeState` subscriptions, visibility (`display`), dynamic chart/popup geometry, data-driven colors | Broad per-frame `set_property()` styling |

### Stylesheet Load Order & Hot Reload

Every hosted RmlUI document receives stylesheets in deterministic order:

1. Shared `components.rcss`
2. Shared `components.theme.rcss`
3. `<link type="text/rcss" .../>` stylesheets declared in `<head>`, in document order
4. The document's sibling `.rcss` file (if not already linked)
5. `panel_host.theme.rcss` (for `RmlPanelHost`-hosted panels)
6. The document's sibling `.theme.rcss` file

Keep sibling files together (for example `hello_panel.rml`, `hello_panel.rcss`, and optional `hello_panel.theme.rcss`). Editing `.rml`, `.rcss`, or `.theme.rcss` hot-reloads the live UI without rebuilding C++.

## Window Taxonomy & Panel Shells

Choose the smallest surface that matches your interaction scope before authoring markup:

| Surface | `PanelSpace` / API | Built-in shell | Use it for |
| --- | --- | --- | --- |
| **Docked panel** | `MAIN_PANEL_TAB`, `SIDE_PANEL`, `BOTTOM_DOCK`, `LEFT_DOCK`, or `parent="lfs.rendering"` | `docked_panel.rml` (`builtin:docked-panel`) | Persistent controls beside the viewport |
| **Floating window** | `FLOATING` (with initial `size=(w, h)`) | `floating_window.rml` (`builtin:floating-window`) | Independent utility or multi-step workflow |
| **Status bar** | `STATUS_BAR` | `status_bar_panel.rml` (`builtin:status-bar`) | Compact bottom-bar indicators |
| **Viewport overlay** | `VIEWPORT_OVERLAY` | Direct overlay canvas (`UILayout.draw_*`) | Contextual 2D geometry/text over the 3D view |
| **Modal dialog** | `lf.ui.confirm_dialog`, `input_dialog`, `message_dialog`, `form_dialog` | `modal_overlay.rml` | Blocking confirmation or required input |
| **Context menu** | `Menu` class or `ui.begin_context_menu()` | Global context menu | Command lists attached to an item or click |

Panels registered in `MAIN_PANEL_TAB` appear in the right sidebar's vertical category strip alongside Rendering and Training (`Ctrl+Tab` / `Ctrl+Shift+Tab` cycle categories). For `BOTTOM_DOCK` panels, use `lf.ui.set_bottom_dock_active_tab(panel_id)` to select a tab without changing collapse state, `lf.ui.activate_bottom_dock_tab(panel_id)` to select and expand the dock, and `lf.ui.is_bottom_dock_collapsed()` to inspect visibility.

![Right-docked tabbed panels and viewport overlay chrome in LichtFeld Studio 0.5.5](../assets/editor-workspace.webp)

![Undockable bottom-docked retained RmlUI panel showing live Gaussian histogram controls](../assets/editor-histogram.webp)

## Real `.rml`, `.rcss`, and Hybrid Panel Example

The `hello-panel` example plugin demonstrates the recommended hybrid layout: a semantic `.rml` template bound to a reactive data model, static `dp`-unit layout rules in `.rcss`, and an embedded `<div id="im-root"></div>` slot populated by `draw(ui)`.

```rml snippet="plugins/hello-panel/ui/hello_panel.rml" exec="rml" title="hello-panel RML template (ui/hello_panel.rml)"
```

```rcss snippet="plugins/hello-panel/ui/hello_panel.rcss" exec="rcss" title="hello-panel base layout stylesheet (ui/hello_panel.rcss)"
```

```python snippet="plugins/hello-panel/panels/hello_panel.py" exec="plugin" title="hello-panel reactive Python panel (panels/hello_panel.py)"
```

## Reactive Data Models & `PanelStateBinding`

Prefer `update_policy = "dirty"` for all data-driven panels instead of interval polling:

1. Bind variables and events inside `on_bind_model(ctx)` using `ctx.create_data_model(name)`:
   - `model.bind_func(name, getter)` for read-only values
   - `model.bind(name, getter, setter)` for two-way `data-value` inputs
   - `model.bind_event(name, callback)` for `data-event-click` handlers
   - `model.bind_string_list(name)` / `model.bind_record_list(name)` for dynamic lists updated via `handle.update_string_list()` / `handle.update_record_list()`
2. Subscribe to `RuntimeState` signals inside `on_mount(doc)` through `PanelStateBinding`, specifying targeted `dirty="field"` or `dirty=("a", "b")` invalidation rather than dirtying every field.
3. Always close the binding (`self._store_binding.close()`) and call `doc.remove_data_model(name)` in `on_unmount(doc)` so closed panels release listeners cleanly.

Use `update_policy = "interval"` (with an integer `update_interval_ms`) only for time-driven animations such as progress indicators.

## UI Design Language Tokens & Shared Classes

Reuse LichtFeld Studio's shared design tokens and component classes so plugin UI adapts cleanly across every built-in and custom theme (dark, light, and gradient families).

### Typography, Density, and Geometry

- **Fonts**: Inter at `12dp` is the default body/control scale; use `14dp` for subsection emphasis and `16–17dp` for prominent metrics. Use JetBrains Mono for aligned numeric telemetry, paths, and diagnostics.
- **Font weights**: Use numeric `400` (Inter Regular) and `600` (Inter SemiBold) rather than `normal`, `bold`, `500`, or `700`.
- **Units**: Author static dimensions in `dp`; reserve `px` for runtime-calculated geometry (for example popup coordinates or chart bars).
- **Border widths**: `0` for no edge, `1dp` (`@{stroke.normal}dp`) for standard outlines, `2dp` (`@{stroke.emphasis}dp`) for emphasis.

### Theme Tokens in `.theme.rcss`

Theme stylesheets are templates evaluated against the active theme family using `@{...}` tokens:

```rcss check="rcss" title="Example sibling .theme.rcss using palette, radius, and helper tokens"
.hello-card {
    background-color: @{surface};
    border-width: @{stroke.normal}dp;
    border-color: @{border};
    border-radius: @{radius.surface}dp;
}

.hello-summary__title {
    color: @{text};
}

.hello-card:hover {
    background-color: @{blend(surface,primary,0.08)};
    border-color: @{alpha(primary,0.55)};
}
```

| Role / Token | Intended use | Shared helper classes |
| --- | --- | --- |
| `@{background}` | Application and chart backdrop depth | — |
| `@{surface}` / `@{surface_bright}` | Panel bodies, ordinary controls, raised hover/selected surfaces | — |
| `@{border}` | Dividers, input outlines, card edges | — |
| `@{text}` / `@{text_dim}` | Primary labels vs hints, metadata, disabled copy | `.text-body`, `.text-default`, `.text-muted`, `.text-disabled` |
| `@{primary}` | Active tabs, focus, selection, primary action | `.text-accent`, `.btn--primary` |
| `@{success}` / `@{warning}` / `@{error}` / `@{info}` | Semantic status and destructive actions | `.status-success`, `.status-warning`, `.status-error`, `.status-info`, `.btn--success`, `.btn--warning`, `.btn--error` |
| `@{radius.control}dp`, `@{radius.surface}dp`, `@{radius.round}dp` | Theme-consistent corner radii | — |
| `@{alpha(role, a)}`, `@{blend(a, b, t)}`, `@{num(size.frame_rounding)}` | Derived colors and numeric theme metrics | — |

### Shared Component Patterns

- **Aligned settings rows**: `.setting-row.setting-row--aligned` with `.setting-row__label-col` and `.setting-row__control-col` (`--fill`, `--slider`, `--checkbox`, `--color`).
- **Collapsible sections**: `.section-header.text-accent` + `.section-arrow` + `.section-content`.
- **Buttons**: `.btn` combined with one semantic variant (`.btn--primary`, `.btn--secondary`, `.btn--success`, `.btn--warning`, `.btn--error`). Never use `.btn--primary` for destructive actions.
- **Label double-click resets**: Mount `LabelDefaultReset(reset_default_fn, apply_reset_fn)` from `lfs_plugins.default_reset` in `on_mount(doc)`, mark rows with `data-reset-row="true"` and labels with `data-reset-prop="<prop>"`, and unmount it in `on_unmount()`.

## Scrub Controls

Retained panels can upgrade standard `<input type="range" class="setting-slider"/>` controls into interactive numeric scrubbers (horizontal drag to scrub, click or press `Enter`/`Space` to type an exact value, `Escape` to cancel, `Tab` to commit and advance) using `ScrubFieldController` and `ScrubFieldSpec`:

```python check="typecheck" title="Mount ScrubFieldController on a retained RmlUI panel"
from typing import Any
import lichtfeld as lf
from lfs_plugins import ScrubFieldController, ScrubFieldSpec

SCRUB_SPECS = {
    "opacity_floor": ScrubFieldSpec(min_value=0.0, max_value=1.0, step=0.01, fmt="%.2f"),
}


class ScrubDemoPanel(lf.ui.Panel):
    id = "example.scrub_demo"
    label = "Scrub Demo"
    space = lf.ui.PanelSpace.MAIN_PANEL_TAB

    def __init__(self) -> None:
        self._opacity_floor = 0.05
        self._scrubs = ScrubFieldController(
            SCRUB_SPECS,
            self._get_value,
            self._set_value,
        )

    def _get_value(self, prop: str) -> float:
        return self._opacity_floor if prop == "opacity_floor" else 0.0

    def _set_value(self, prop: str, value: float) -> None:
        if prop == "opacity_floor":
            self._opacity_floor = value

    def on_bind_model(self, ctx: Any) -> None:
        model = ctx.create_data_model("scrub_demo")
        if model is None:
            return
        model.bind("opacity_floor", lambda: f"{self._opacity_floor:.2f}", lambda v: self._set_value("opacity_floor", float(v)))

    def on_mount(self, doc: Any) -> None:
        self._scrubs.mount(doc)

    def on_unmount(self, doc: Any) -> None:
        del doc
        self._scrubs.unmount()

    def on_update(self, doc: Any) -> bool:
        del doc
        return self._scrubs.sync_all()
```

## Menus & UI Hooks

### Declarative Menus

Subclass `lfs_plugins.types.Menu`, implement `menu_items()` with declarative menu builders from `lfs_plugins.layouts.menus`, and register the class with `lf.register_class()`:

```python check="typecheck" title="Declarative menu bar entry"
from typing import Any
import lichtfeld as lf
from lfs_plugins.types import Menu
from lfs_plugins.layouts.menus import (
    menu_action,
    menu_separator,
    menu_submenu,
    menu_toggle,
)


class DiagnosticsMenu(Menu):
    label = "Diagnostics"
    location = "MENU_BAR"
    order = 250

    def __init__(self) -> None:
        self._verbose = False

    def _toggle_verbose(self) -> None:
        self._verbose = not self._verbose

    def menu_items(self) -> list[dict[str, Any]]:
        return [
            menu_action("Log Scene Count", lambda: lf.log.info(f"Gaussians: {lf.get_num_gaussians():,}")),
            menu_toggle("Verbose Output", self._toggle_verbose, self._verbose),
            menu_separator(),
            menu_submenu("Checks", [menu_action("Collect Diagnostics", lambda: lf.log.info(str(lf.diagnostics.collect())))]),
        ]
```

### UI Hooks (Compatibility Surface)

For new plugins, prefer standalone panels (`parent="lfs.rendering"` or `MAIN_PANEL_TAB`), retained data models, and `RuntimeState` subscriptions. Legacy UI hooks (`lf.ui.add_hook`, `@lf.ui.hook`, `lf.ui.remove_hook`) remain available for compatibility; query registered hook points dynamically with `lf.ui.get_hook_points()` rather than hardcoding section keys.

## Modal & File Dialogs

Use the built-in modal APIs instead of hand-rolling local overlays so the modal backdrop blocks viewport input cleanly:

```python check="typecheck" title="Open native modal and file dialogs"
import lichtfeld as lf


def prompt_export() -> None:
    def on_confirm(choice: str) -> None:
        if choice == "Export":
            path = lf.ui.save_ply_file_dialog(default_name="cleaned.ply")
            if path:
                lf.log.info(f"Selected export target: {path}")

    lf.ui.confirm_dialog(
        title="Export Cleaned Splat",
        message="Choose a destination .ply file for the visible Gaussians.",
        buttons=["Export", "Cancel"],
        callback=on_confirm,
        style="info",
    )
```

- **Modals**: `lf.ui.confirm_dialog()`, `lf.ui.input_dialog()`, `lf.ui.message_dialog()`, and custom RML `lf.ui.form_dialog()` / `lf.ui.form_dialog_update()`.
- **File dialogs**: `open_ply_file_dialog()`, `open_mesh_file_dialog()`, `open_project_file_dialog()`, `open_dataset_folder_dialog()`, `open_json_file_dialog()`, `open_image_dialog()`, `open_video_file_dialog()`, `save_ply_file_dialog()`, `save_spz_file_dialog()`, `save_sog_file_dialog()`, `save_ssog_file_dialog()`, `save_project_file_dialog()`, and more (see [File Dialogs](/docs/api-reference/#file-dialogs)).

## Icons & GPU Texture Previews

Load built-in or plugin-local PNG icons via `lfs_plugins.icon_manager` (`get_icon`, `get_ui_icon`, `get_scene_icon`, `get_plugin_icon`) or `lf.load_icon(name)` / `lf.free_icon(texture_id)`. All icon helpers return an opaque Vulkan UI texture ID (`int`, `0` on failure).

To display live CUDA tensors (`[H, W, 3]` or `[H, W, 4]`) inside `Panel.draw(ui)`, keep a `lf.ui.DynamicTexture()` instance on the panel, upload via `texture.update(tensor)` on the UI thread, render with `ui.image(texture.id, (width, height))`, and call `texture.destroy()` in `on_unmount(doc)`.

## Themes v2 & Appearance

LichtFeld Studio v0.5.5 organizes themes into v2 families (`dark`, `light`, or both variants in one JSON file) with optional gradient roles (`window_body`, `panel_body`, `window_title`, `section_header`, `progress`, `scrubber_track`, `scrubber_fill`, `histogram_*`). Always read the catalog dynamically rather than hardcoding theme IDs:

```python check="typecheck" title="Inspect and switch theme families dynamically"
import lichtfeld as lf

catalog = lf.ui.themes()
family = lf.ui.get_theme_family()
mode = lf.ui.get_theme_mode()
lf.log.info(f"Active theme: {family} ({mode}) from {len(catalog)} entries")

if lf.ui.supports_system_theme():
    lf.ui.set_theme_family(family, "auto")
```

Theme families defining `panel_body` opt into enhanced hosted-panel chrome and theme-tinted viewport toolbars; the user's global Appearance preference independently selects **solid**, **translucent**, or **frosted** (Vulkan backdrop blur) viewport chrome with safe fallback. See [Configuration Reference](/docs/reference/configuration/) for the complete Theme v2 JSON schema.
