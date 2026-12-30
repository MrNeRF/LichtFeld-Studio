# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the retained splat simplify controls in the rendering panel."""

import math
from enum import IntEnum
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import xml.etree.ElementTree as ET

import pytest


class _HandleStub:
    def __init__(self):
        self.dirty_fields = []

    def dirty(self, name):
        self.dirty_fields.append(name)

    def dirty_all(self):
        self.dirty_fields.append("__all__")


def _make_splat_node(node_type, name, visible_count):
    splat = SimpleNamespace(visible_count=lambda: visible_count)
    return SimpleNamespace(type=node_type, name=name, id=0, parent_id=-1, splat_data=lambda: splat)


def _install_lf_stub(monkeypatch):
    panel_space = SimpleNamespace(
        SIDE_PANEL="SIDE_PANEL",
        FLOATING="FLOATING",
        VIEWPORT_OVERLAY="VIEWPORT_OVERLAY",
        MAIN_PANEL_TAB="MAIN_PANEL_TAB",
        SCENE_HEADER="SCENE_HEADER",
        STATUS_BAR="STATUS_BAR",
    )
    panel_height_mode = SimpleNamespace(FILL="fill", CONTENT="content")
    panel_option = SimpleNamespace(DEFAULT_CLOSED="DEFAULT_CLOSED", HIDE_HEADER="HIDE_HEADER")
    node_type = IntEnum("NodeType", {"SPLAT": 20, "PLY_SEQUENCE": 21})

    state = SimpleNamespace(
        selected_name="",
        nodes={},
        simplify_calls=[],
        cancel_calls=0,
        active=False,
        progress=0.0,
        stage="",
        error="",
    )

    class _SceneStub:
        def get_node(self, name):
            return state.nodes.get(name)

        def get_node_by_id(self, node_id):
            return state.nodes.get(node_id)

        def is_node_effectively_visible(self, node_id):
            node = self.get_node_by_id(node_id)
            return node is None or (
                node.visible and self.is_node_effectively_visible(node.parent_id))

        def get_visible_nodes(self):
            return [node for key, node in state.nodes.items()
                    if isinstance(key, int) and node.type == node_type.SPLAT
                    and self.is_node_effectively_visible(key)]

    lf_stub = ModuleType("lichtfeld")
    lf_stub.scene = SimpleNamespace(NodeType=node_type)
    lf_stub.ui = SimpleNamespace(
        PanelSpace=panel_space,
        PanelHeightMode=panel_height_mode,
        PanelOption=panel_option,
        tr=lambda key: key,
        set_panel_label=lambda _panel_id, _label: True,
        is_windows_platform=lambda: False,
        toggle_system_console=lambda: None,
    )
    lf_stub.get_render_settings = lambda: SimpleNamespace(
        focal_length_mm=50.0,
        prop_info=lambda prop_id: {"name": prop_id},
    )
    lf_stub.get_current_view = lambda: SimpleNamespace(width=1920, height=1080)
    lf_stub.get_scene = lambda: _SceneStub()
    lf_stub.get_selected_node_name = lambda: state.selected_name
    lf_stub.simplify_splats = lambda name, **kwargs: state.simplify_calls.append((name, kwargs))
    lf_stub.cancel_splat_simplify = lambda: setattr(state, "cancel_calls", state.cancel_calls + 1)
    lf_stub.is_splat_simplify_active = lambda: state.active
    lf_stub.get_splat_simplify_progress = lambda: state.progress
    lf_stub.get_splat_simplify_stage = lambda: state.stage
    lf_stub.get_splat_simplify_error = lambda: state.error

    monkeypatch.setitem(sys.modules, "lichtfeld", lf_stub)
    return state


@pytest.fixture
def rendering_panel_module(monkeypatch):
    project_root = Path(__file__).parent.parent.parent
    source_python = project_root / "src" / "python"
    if str(source_python) not in sys.path:
        sys.path.insert(0, str(source_python))

    sys.modules.pop("lfs_plugins.splat_simplify_panel", None)
    sys.modules.pop("lfs_plugins.scrub_fields", None)
    sys.modules.pop("lfs_plugins", None)
    state = _install_lf_stub(monkeypatch)
    module = import_module("lfs_plugins.splat_simplify_panel")
    return module, state


def test_sparse_localizes_invisible_model(rendering_panel_module):
    module, state = rendering_panel_module
    panel = module.SplatSimplifyPanel()
    panel._handle = _HandleStub()
    state.error = "No visible splats in the supplied views"
    panel._sync_simplify_task_state(force=True)
    assert panel._simplify_error_text == "scene.sparse_invisible"


def test_sparse_checks_native_availability_before_start(rendering_panel_module, monkeypatch):
    module, state = rendering_panel_module
    panel = module.SplatSimplifyPanel()
    panel._handle = _HandleStub()
    state.selected_name = "Patio"
    state.nodes["Patio"] = _make_splat_node(module.lf.scene.NodeType.SPLAT, "Patio", 100)
    def status(name, ratio, method):
        if method == "sparse-merge" or ratio == 0.5:
            return "", 0
        return ("", cameras) if cameras else ("No cameras", 0)

    cameras = 0
    monkeypatch.setattr(module.lf, "sparse_simplify_status", status, raising=False)
    monkeypatch.setattr(module.lf.ui, "tr", lambda key: "Cameras: {count}" if key == "scene.sparse_views" else key)
    panel._refresh_simplify_source(force=True)
    panel._set_method("sparse")
    assert panel._sparse_hint == "scene.sparse_skip_views"
    panel._set_simplify_target_count(10)
    assert panel._sparse_issue == "No cameras" and not panel._sparse_hint
    panel._start_simplify()
    assert not state.simplify_calls
    cameras = 71
    panel._refresh_sparse_status()
    assert panel._sparse_hint == "Cameras: 71" and panel._can_run_simplify()
    panel._set_simplify_target_count(50)
    assert panel._sparse_hint == "scene.sparse_skip_views"
    panel._start_simplify()
    assert state.simplify_calls[0][1]["method"] == "sparse"
    panel._set_method("sparse-merge")
    assert panel._sparse_hint == "scene.sparse_merge_hint"
    panel._set_simplify_target_count(10)
    panel._start_simplify()
    assert state.simplify_calls[1][1]["method"] == "sparse-merge"
    assert state.simplify_calls[1][1]["ratio"] == pytest.approx(0.1)


def test_rendering_panel_simplify_tracks_selected_splat_and_applies(rendering_panel_module):
    module, state = rendering_panel_module
    panel = module.SplatSimplifyPanel()
    panel._handle = _HandleStub()
    state.selected_name = "Patio"
    state.nodes["Patio"] = _make_splat_node(module.lf.scene.NodeType.SPLAT, "Patio", 608_640)

    assert panel._refresh_simplify_source(force=True) is True
    assert panel._simplify_source_name == "Patio"
    assert panel._simplify_original_count == 608_640
    assert panel._scrub_fields._specs["simplify_target"].min_value == 1.0
    assert panel._scrub_fields._specs["simplify_target"].max_value == 608_640.0
    assert panel._scrub_fields._specs["simplify_lod_base"].max_value == 10.0
    assert panel._compute_simplify_target_count() == 304_320
    assert panel._compute_simplify_lod_base() == pytest.approx(2.0)
    assert panel._compute_simplify_opacity_prune_threshold() == pytest.approx(0.1)
    assert panel._simplify_output_name() == "Patio_304320"
    assert panel._can_run_simplify() is True

    panel._set_scrub_value("simplify_target", 100_000)
    panel._set_scrub_value("simplify_lod_base", 3.5)
    panel._set_scrub_value("simplify_opacity_prune_threshold", 0.35)

    assert panel._compute_simplify_target_count() == 100_000
    assert panel._compute_simplify_lod_base() == pytest.approx(3.5)
    assert panel._compute_simplify_opacity_prune_threshold() == pytest.approx(0.35)
    assert panel._simplify_output_name() == "Patio_100000"

    panel._start_simplify()

    assert state.simplify_calls == [
        (
            "Patio",
            {
                "ratio": pytest.approx(100_000 / 608_640),
                "lod_base": pytest.approx(3.5),
                "method": "voxel",
                "opacity_prune_threshold": pytest.approx(0.35),
            },
        )
    ]


def test_rendering_panel_simplify_target_input_clamps_when_source_changes(rendering_panel_module):
    module, state = rendering_panel_module
    panel = module.SplatSimplifyPanel()
    panel._handle = _HandleStub()

    state.selected_name = "Large"
    state.nodes["Large"] = _make_splat_node(module.lf.scene.NodeType.SPLAT, "Large", 608_640)
    assert panel._refresh_simplify_source(force=True) is True

    panel._set_scrub_value("simplify_target", 100_000)
    panel._set_scrub_value("simplify_lod_base", 4.0)
    assert panel._compute_simplify_target_count() == 100_000
    assert panel._compute_simplify_lod_base() == pytest.approx(4.0)

    state.selected_name = "Small"
    state.nodes["Small"] = _make_splat_node(module.lf.scene.NodeType.SPLAT, "Small", 5)
    assert panel._refresh_simplify_source(force=False) is True
    assert panel._scrub_fields._specs["simplify_target"].max_value == 5.0
    assert panel._compute_simplify_target_count() == 5
    assert panel._compute_simplify_lod_base() == pytest.approx(4.0)
    assert panel._simplify_output_name() == "Small_5"


def test_rendering_panel_simplify_lod_base_defaults_to_2_when_source_appears(rendering_panel_module):
    module, state = rendering_panel_module
    panel = module.SplatSimplifyPanel()
    panel._handle = _HandleStub()

    assert panel._refresh_simplify_source(force=True) is True
    assert panel._simplify_source_name == ""

    state.selected_name = "Patio"
    state.nodes["Patio"] = _make_splat_node(module.lf.scene.NodeType.SPLAT, "Patio", 608_640)
    assert panel._refresh_simplify_source(force=False) is True
    assert panel._compute_simplify_lod_base() == pytest.approx(2.0)


def test_rendering_panel_simplify_progress_and_cancel_update_retained_state(rendering_panel_module):
    module, state = rendering_panel_module
    panel = module.SplatSimplifyPanel()
    panel._handle = _HandleStub()

    state.active = True
    state.progress = 0.625
    state.stage = "Pass 2: merging 1024 pairs"
    state.error = "simplify failed"

    assert panel._sync_simplify_task_state(force=False) is True
    assert panel._simplify_task_active is True
    assert panel._simplify_progress_value == "0.625"
    assert panel._simplify_progress_pct() == "62%"
    assert panel._simplify_progress_stage == "Pass 2: merging 1024 pairs"
    assert panel._simplify_error_text == "simplify failed"
    assert panel._handle.dirty_fields == [
        "simplify_can_apply",
        "simplify_show_progress",
        "simplify_cancel_tooltip",
        "simplify_progress_value",
        "simplify_progress_pct",
        "simplify_progress_stage",
        "simplify_show_error",
        "simplify_error_text",
    ]

    panel._on_simplify_cancel()
    assert state.cancel_calls == 1


def test_rendering_panel_simplify_prefers_native_store_progress(rendering_panel_module, monkeypatch):
    module, state = rendering_panel_module
    panel = module.SplatSimplifyPanel()
    panel._handle = _HandleStub()
    state.active = False
    state.progress = 0.0
    state.stage = "legacy"
    state.error = "legacy error"

    monkeypatch.setattr(
        module,
        "_native_store_value",
        lambda field, fallback: {
            "active": True,
            "progress": 0.875,
            "stage": "Native simplify",
            "error": "native error",
        }
        if field == "splat_simplify_state"
        else fallback,
    )

    assert panel._sync_simplify_task_state(force=False) is True
    assert panel._simplify_task_active is True
    assert panel._simplify_progress_value == "0.875"
    assert panel._simplify_progress_stage == "Native simplify"
    assert panel._simplify_error_text == "native error"


@pytest.mark.parametrize("active", [False, True])
def test_simplify_window_close_is_available_without_source(rendering_panel_module, monkeypatch, active):
    module, state = rendering_panel_module
    panel = module.SplatSimplifyPanel()
    state.active = active
    listeners, enabled_calls = {}, []
    close = SimpleNamespace(add_event_listener=lambda event, handler: listeners.update({event: handler}))
    doc = SimpleNamespace(get_element_by_id=lambda element_id: close if element_id == "close-btn" else None,
                          add_event_listener=lambda *_: None, set_attribute=lambda *_: None,
                          has_attribute=lambda *_: False)
    monkeypatch.setattr(module.lf.ui, "set_panel_enabled", lambda *args: enabled_calls.append(args), raising=False)
    monkeypatch.setattr(panel._scrub_fields, "mount", lambda _doc: None)
    panel._reactive_binding = SimpleNamespace(
        set_handle=lambda _handle: panel._reactive_binding,
        watch=lambda *args, **kwargs: None,
    )
    panel.on_mount(doc)
    assert panel._simplify_source_name == ""
    assert not panel._can_run_simplify()
    listeners["click"](None)
    assert enabled_calls == [("lfs.splat_simplify", False)]
    assert state.cancel_calls == 0


def test_simplify_uses_standard_floating_window_chrome():
    resources = Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources"
    root = ET.parse(resources / "splat_simplify.rml").getroot()
    assert root.find("body").get("template") == "floating-window"
    assert root.find("head/link[@type='text/template']").get("href") == "floating_window.rml"
    template = ET.parse(resources / "floating_window.rml").getroot()
    assert template.find(".//*[@id='close-btn']") is not None
    cancel = root.find("body/div[@class='rendering-simplify-actions']/button[@data-event-click='simplify_cancel()']")
    assert cancel is not None
    assert "data-attrif-disabled" not in cancel.attrib


def test_simplify_cancel_closes_idle_window_without_cancelling_job(rendering_panel_module, monkeypatch):
    module, state = rendering_panel_module
    panel = module.SplatSimplifyPanel()
    enabled_calls = []
    monkeypatch.setattr(module.lf.ui, "set_panel_enabled", lambda *args: enabled_calls.append(args), raising=False)
    panel._on_simplify_cancel()
    assert enabled_calls == [("lfs.splat_simplify", False)]
    assert state.cancel_calls == 0


def test_simplify_uses_the_displayed_sequence_frame(rendering_panel_module):
    module, state = rendering_panel_module
    from lichtfeld import scene
    state.selected_name = "Sequence"
    state.nodes["Sequence"] = SimpleNamespace(
        type=scene.NodeType.PLY_SEQUENCE, visible=True, id=3, parent_id=-1)
    state.nodes[3] = state.nodes['Sequence']
    state.nodes[1] = _make_splat_node(scene.NodeType.SPLAT, "hidden", 100)
    state.nodes[1].visible = False
    state.nodes[2] = _make_splat_node(scene.NodeType.SPLAT, "displayed", 200)
    state.nodes[2].visible = True
    for frame_id in (1, 2):
        state.nodes[frame_id].id = frame_id
        state.nodes[frame_id].parent_id = 3
        state.nodes[state.nodes[frame_id].name] = state.nodes[frame_id]
    panel = module.SplatSimplifyPanel()
    panel._refresh_simplify_source(force=True)
    panel._start_simplify()
    assert panel._simplify_source_name == "displayed"
    assert state.simplify_calls[0][0] == "Sequence"

    state.selected_name = "hidden"
    panel._refresh_simplify_source(force=True)
    assert not panel._can_run_simplify()

    state.selected_name = "Sequence"
    state.nodes[3].visible = False
    panel._refresh_simplify_source(force=True)
    assert not panel._can_run_simplify()


def test_rendering_panel_simplify_ratio_keeps_exact_target_count(rendering_panel_module):
    module, state = rendering_panel_module
    panel = module.SplatSimplifyPanel()
    panel._handle = _HandleStub()

    state.selected_name = "Dense"
    state.nodes["Dense"] = _make_splat_node(module.lf.scene.NodeType.SPLAT, "Dense", 600_000)
    assert panel._refresh_simplify_source(force=True) is True

    panel._set_scrub_value("simplify_target", 3)
    panel._start_simplify()

    # Native target_count_for (src/core/splat_simplify.cpp) computes
    # ceil(double(input_count) * ratio) in IEEE double, the same expression as below.
    # The native module is not importable in this test, so this mirrors that formula.
    (_name, kwargs), = state.simplify_calls
    assert math.ceil(float(600_000) * kwargs["ratio"]) == 3
