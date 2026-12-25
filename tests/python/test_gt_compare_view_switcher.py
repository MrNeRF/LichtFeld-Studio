# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for GT Compare split-view switcher and split-view image preview."""

from types import SimpleNamespace
import importlib
import sys
from pathlib import Path

from test_rmlui_image_sources import panel_modules


class _FakeElement:
    def __init__(self, element_id):
        self.id = element_id
        self.classes = {"hidden"}
        self.attrs = {}
        self.inner_rml = ""
        self.listeners = {}

    def set_class(self, name, enabled):
        if enabled:
            self.classes.add(name)
        else:
            self.classes.discard(name)

    def is_class_set(self, name):
        return name in self.classes

    def set_inner_rml(self, rml):
        self.inner_rml = rml
        for cb in self.listeners.get("change", []):
            cb(_FakeEvent(self, value=self.attrs.get("value", "")))

    def get_attribute(self, name, default=""):
        return self.attrs.get(name, default)

    def set_attribute(self, name, value):
        self.attrs[name] = value
        if name == "value":
            for cb in self.listeners.get("change", []):
                cb(_FakeEvent(self, value=value))

    def add_event_listener(self, event_type, callback):
        self.listeners.setdefault(event_type, []).append(callback)


class _FakeEvent:
    def __init__(self, target, value=""):
        self._target = target
        self._value = value

    def get_parameter(self, key, default=""):
        if key == "value":
            return self._value
        return default

    def current_target(self):
        return self._target


class _FakeDocument:
    def __init__(self, elements):
        self._elements = elements

    def get_element_by_id(self, element_id):
        return self._elements.get(element_id)


def test_gt_compare_view_switcher_populates_and_dispatches(panel_modules, monkeypatch):
    module, _ = panel_modules
    lf = module.lf
    gt_mod = importlib.import_module("lfs_plugins.gt_compare_controls")

    state = {
        "split_mode": "gt_comparison",
        "mode": "rgb",
        "views": [(0, "Front"), (1, "+X"), (2, "-X"), (-2, "Raw")],
        "view_index": 0,
        "set_calls": [],
    }
    monkeypatch.setattr(lf.ui, "get_split_view_mode", lambda: state["split_mode"], raising=False)
    monkeypatch.setattr(lf.ui, "get_gt_comparison_mode", lambda: state["mode"], raising=False)
    monkeypatch.setattr(lf.ui, "get_gt_comparison_views", lambda: list(state["views"]), raising=False)
    monkeypatch.setattr(lf.ui, "get_gt_comparison_view_index", lambda: state["view_index"], raising=False)

    def _set_view(idx):
        state["set_calls"].append(idx)
        state["view_index"] = idx

    monkeypatch.setattr(lf.ui, "set_gt_comparison_view_index", _set_view, raising=False)

    wrap = _FakeElement("gt-compare-mode-block")
    view_select = _FakeElement("gt-compare-view-select")
    doc = _FakeDocument({"gt-compare-mode-block": wrap, "gt-compare-view-select": view_select})

    ctrl = gt_mod.GTCompareControlsController()
    ctrl.mount(doc)
    ctrl.update(doc)

    # Programmatic sync must not trigger set_gt_comparison_view_index.
    assert not wrap.is_class_set("hidden")
    assert not view_select.is_class_set("hidden")
    assert '<option value="0">Front</option>' in view_select.inner_rml
    assert '<option value="1">+X</option>' in view_select.inner_rml
    assert '<option value="-2">Raw</option>' in view_select.inner_rml
    assert view_select.get_attribute("value") == "0"
    assert state["set_calls"] == []

    # User selection dispatches to set_gt_comparison_view_index.
    for cb in view_select.listeners["change"]:
        cb(_FakeEvent(view_select, value="1"))
    assert state["set_calls"] == [1]

    # Single-view camera hides the switcher cleanly.
    state["views"] = []
    ctrl.update(doc)
    assert view_select.is_class_set("hidden")


def test_image_preview_split_view_url_title_and_dimensions(panel_modules, monkeypatch, tmp_path):
    module, _ = panel_modules
    img_path = tmp_path / "cam0" / "frame_0001.png"
    img_path.parent.mkdir(parents=True)
    img_path.write_bytes(b"")

    node = SimpleNamespace(id=10, uuid="u-10", type="camera", camera_uid=42,
                           image_path=str(img_path), name="frame_0001.png",
                           training_enabled=True, parent_id=-1, mask_path="")
    scene = SimpleNamespace(
        get_nodes=lambda: [node],
        get_node_by_id=lambda nid: node if nid == 10 else None,
        refresh_sidecars=lambda: 0,
    )
    go_calls = []
    monkeypatch.setattr(module.lf, "get_scene", lambda: scene, raising=False)
    monkeypatch.setattr(module.lf, "scene", SimpleNamespace(NodeType=SimpleNamespace(CAMERA="camera")), raising=False)
    monkeypatch.setattr(module.lf.ui, "go_to_camera_view", lambda *args: go_calls.append(args), raising=False)
    monkeypatch.setattr(module.lf.ui, "get_camera_view_label",
                        lambda uid, idx=-1: {0: "Front", 1: "+X", -2: "Raw"}.get(idx, "Front"),
                        raising=False)
    monkeypatch.setattr(module.lf.ui, "get_camera_view_dimensions",
                        lambda uid, idx=-1, ud=False: (1769, 1162) if idx == 1 else (1260, 1260),
                        raising=False)

    panel = module.ImagePreviewPanel()
    panel._image_info_cache[str(img_path)] = (3840, 3840, 3)
    panel.open([img_path], [None], 0, [42], {42: (10, "u-10")}, view_index=1)
    panel._last_training_params = (1, 1600, True, False)

    url = panel._make_preview_url(img_path, 42)
    assert "cam=42" in url
    assert "ud=1" in url
    assert "&face=1" in url
    assert "+X" in panel._get_title()
    assert panel._get_display_dimensions(img_path) == (1769, 1162, 3)

    panel._action_go_to_camera_view()
    assert go_calls == [(42, 1)]
