"""Reactive hybrid RmlUI panel combining data bindings and embedded draw(ui)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lichtfeld as lf
from lfs_plugins.ui import PanelStateBinding, RuntimeState

MODEL_NAME = "hello_panel"


class HelloPanel(lf.ui.Panel):
    """Example docked plugin tab backed by RML, RCSS, and RuntimeState."""

    id = "hello_panel.main"
    label = "Hello Panel"
    space = lf.ui.PanelSpace.MAIN_PANEL_TAB
    order = 150
    template = str(Path(__file__).resolve().parent.parent / "ui" / "hello_panel.rml")
    height_mode = lf.ui.PanelHeightMode.CONTENT
    update_policy = "dirty"

    def __init__(self) -> None:
        self._handle: Any = None
        self._store_binding = PanelStateBinding()
        self._summary = "No scene loaded"
        self._opacity_floor = 0.05
        self._clicks = 0

    def on_bind_model(self, ctx: Any) -> None:
        model = ctx.create_data_model(MODEL_NAME)
        if model is None:
            return
        model.bind_func("scene_summary", lambda: self._summary)
        model.bind(
            "opacity_floor",
            lambda: f"{self._opacity_floor:.2f}",
            self._set_opacity_floor,
        )
        model.bind_func("opacity_label", lambda: f"{self._opacity_floor:.2f}")
        model.bind_event("reset_floor", self._on_reset_floor)
        self._handle = model.get_handle()

    def on_mount(self, doc: Any) -> None:
        del doc
        self._store_binding.set_handle(self._handle).watch(
            RuntimeState.scene_generation,
            RuntimeState.selection_generation,
            refresh=self._refresh_summary,
            dirty="scene_summary",
            immediate=True,
        )

    def on_unmount(self, doc: Any) -> None:
        self._store_binding.close()
        if doc is not None:
            doc.remove_data_model(MODEL_NAME)
        self._handle = None

    def draw(self, ui: Any) -> None:
        """Render immediate-mode controls into #im-root inside hello_panel.rml."""
        with ui.row() as row:
            if row.button_styled(f"Log Summary ({self._clicks})", "primary"):
                self._clicks += 1
                lf.log.info(f"hello-panel: {self._summary}")
            if row.button_styled("Reset Clicks", "secondary"):
                self._clicks = 0

    def _set_opacity_floor(self, raw_value: Any) -> None:
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            return
        self._opacity_floor = max(0.0, min(1.0, value))
        if self._handle is not None:
            self._handle.dirty("opacity_floor")
            self._handle.dirty("opacity_label")

    def _on_reset_floor(self, _handle: Any, _event: Any, _args: Any) -> None:
        self._set_opacity_floor(0.05)

    def _refresh_summary(self) -> None:
        scene = lf.get_scene()
        if scene is None:
            self._summary = "No scene loaded"
            return
        count = scene.total_gaussian_count
        selected = "selected" if scene.has_selection() else "no selection"
        self._summary = f"{count:,} Gaussians ({selected})"
