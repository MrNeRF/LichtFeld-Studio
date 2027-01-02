# SPDX-FileCopyrightText: 2027 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Navigation shared by the Rendering and Training property panels."""

import weakref

import lichtfeld as lf

from .default_reset import values_match


_SEARCH_ALIASES = {
    "depth_of_field": "dof bokeh blur",
    "aperture_fstop": "bokeh blur",
    "focus_distance": "bokeh blur",
    "focal_length_mm": "lens fov zoom",
    "max_cap": "splats gaussians capacity",
    "show_coord_axes": "axes guides",
    "show_camera_frustums": "cameras guides",
    "show_grid": "guides",
    "mip_filter": "mipmap",
}


_PANEL_ICONS = {
    "lfs.rendering": "adjustments",
    "lfs.training": "histogram",
    "lfs.capture_rail": "video",
    "lfs.frame_extractor_rail": "video",
    "lfs.external_training": "gpu",
}


def bind_panel_picker(model, panel):
    model.bind_event("workspace_picker", lambda *_: pick_panel(panel.id))


def pick_panel(current):
    tabs = lf.ui.get_main_panel_tabs()
    items = [
        {"label": tab.label, "action": tab.id, "icon": f"../icon/{_PANEL_ICONS.get(tab.id, 'puzzle')}.png"}
        for tab in tabs if tab.enabled and tab.id != current
    ]
    if items:
        lf.ui.show_context_menu(items, *lf.ui.get_mouse_screen_pos(), lf.ui.set_main_panel_active_tab)


def _caption(value, info):
    if isinstance(value, bool):
        return lf.ui.tr("workspace.on" if value else "workspace.off")
    for item in info.get("items", ()):
        if item.get("value") == value:
            return item.get("name") or item.get("label") or str(value)
    if isinstance(value, float):
        return f"{value:.5g}"
    if isinstance(value, (tuple, list)):
        return ", ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in value)
    return str(value)


class WorkspaceSettings:
    def __init__(self, owner):
        self.owner = weakref.proxy(owner)
        self.mode = "basic"
        self.group = ""
        self.previous = None
        self.query = ""
        self.records = []
        self.changed = 0
        self.pending = None
        self.generation = None

    def bind(self, model):
        self.generation = None
        model.bind_func("workspace_group", lambda: self.group)
        model.bind_func("workspace_heading", self.heading)
        model.bind_event("workspace_open", lambda _, ev, args: self.open_group(str(args[0])))
        model.bind_event("workspace_back", lambda *_: self.back())
        model.bind_func("workspace_mode", lambda: self.mode)
        model.bind_func("workspace_count", lambda: str(self.changed))
        model.bind_func("workspace_filter", lambda: bool(self.query.strip()) or self.mode == "changed")
        model.bind("pv_search_query", lambda: self.query, self.search)
        model.bind_record_list("workspace_results")
        model.bind_event("pv_search_clear", lambda *_: self.search(""))
        model.bind_event("workspace_tab", lambda _, ev, args: self.navigate(str(args[0])))
        model.bind_event("workspace_detail", lambda _, ev, args: self.navigate("advanced", str(args[0])))
        model.bind_event("workspace_reset", self.reset)
        bind_panel_picker(model, self.owner)

    def reset(self, handle, event, args):
        prop = str(args[0])
        value = self.owner._reset_default(prop)
        if value is not None:
            self.owner._apply_reset(prop, value)
            self.generation = None
            handle.dirty_all()

    def refresh(self, generation):
        if not self.owner._doc or self.generation == generation:
            return False
        self.generation = generation
        self.records = []
        for key, label, value, default, info in self.owner._workspace_properties():
            modified = default is not None and not values_match(value, default)
            self.records.append(dict(
                key=key, label=label, current=_caption(value, info),
                original=_caption(default, info) if modified else "",
                modified=modified, note=info.get("note", ""),
                resettable=modified and info.get("reset", True) and self.owner._reset_default(key) is not None,
            ))
        self.changed = sum(row["modified"] for row in self.records)
        self.publish()
        return True

    def publish(self):
        handle = self.owner._handle
        if not handle or not self.owner._doc:
            return
        for key in ("workspace_group", "workspace_heading", "workspace_mode", "pv_search_query", "workspace_count", "workspace_filter"):
            handle.dirty(key)
        words = self.query.lower().split()
        rows = []
        if words or self.mode == "changed":
            for row in self.records:
                if self.mode == "changed" and not row["modified"]:
                    continue
                text = " ".join((row["label"], row["key"], row["key"].replace("_", " "),
                                 _SEARCH_ALIASES.get(row["key"], ""))).lower()
                if all(word in text for word in words):
                    rows.append(row)
        handle.update_record_list("workspace_results", rows)

    def search(self, value):
        self.query = str(value or "")
        self.publish()
        self._scroll_top()

    def _scroll_top(self):
        doc = self.owner._doc
        if doc:
            area = doc.get_element_by_id("workspace-scroll")
            if area:
                area.scroll_top = 0

    def _remember(self):
        area = self.owner._doc.get_element_by_id("workspace-scroll")
        self.previous = self.mode, self.group, self.query, area.scroll_top if area else 0

    def back(self):
        if self.previous is None:
            self.navigate("advanced")
            return
        self.mode, self.group, self.query, scroll = self.previous
        self.previous = None
        self.publish()
        self.pending = (None, scroll)
        self.owner._handle.request_update()

    def heading(self):
        return lf.ui.tr(f"workspace.{self.group}") if self.group else ""

    def open_group(self, group):
        self._remember()
        self._open(group, None)

    def _open(self, group, target):
        self.mode, self.group, self.query = "advanced", group, ""
        self.owner._collapsed.discard(group)
        self.owner._sync_section_states()
        self.publish()
        self._scroll_top()
        if target:
            self.pending = (target, 0)
            self.owner._handle.request_update()

    def navigate(self, mode, target=""):
        self.pending = None
        doc = self.owner._doc
        if not doc or not target:
            self.mode, self.group, self.query = mode, "", ""
            self.previous = None
            self.publish()
            self._scroll_top()
            return
        self._remember()
        section = doc.get_element_by_id("sec-" + target.replace("_", "-"))
        node = section
        if not node:
            advanced = doc.get_element_by_id("workspace-advanced")
            for attr in ("data-workspace-key", "data-reset-prop", "data-pv-id", "data-prop", "data-value", "data-checked"):
                node = advanced.query_selector(f'[{attr}="{target}"]')
                if node:
                    break
            if not node:
                node = advanced.query_selector(f'[data-value="{target}_str"]')
            if not node:
                node = advanced.query_selector(f'[data-value="{target}_hex"]')
            if not node and target.startswith(("ppisp_color_", "ppisp_wb_")):
                node = advanced.query_selector("chromaticity-diagram")
        group = "all"
        if not node:
            if target in ("reset_every", "prune_opacity", "min_opacity"):
                group = "refinement"
            elif target == "ppisp_reg_weight":
                group = "appearance"
        parent = node
        while parent:
            if parent.id.startswith("sec-"):
                self.owner._collapsed.discard(parent.id[4:].replace("-", "_"))
            if parent.has_attribute("data-workspace-group"):
                group = parent.get_attribute("data-workspace-group", "")
                break
            parent = parent.parent()
        if section:
            node = doc.get_element_by_id("hdr-" + target.replace("_", "-"))
        self._open(group, node)

    def reveal(self, doc):
        if not self.pending:
            return False
        node, scroll = self.pending
        self.pending = None
        if node:
            node.scroll_into_view(True)
        else:
            area = doc.get_element_by_id("workspace-scroll")
            if area:
                area.scroll_top = scroll
        return True
