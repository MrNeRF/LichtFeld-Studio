# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera Selection popup control regressions."""

from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest


@pytest.fixture
def camera_selection_module(monkeypatch):
    root = Path(__file__).parents[2]
    source_python = root / "src/python"
    if str(source_python) not in sys.path:
        sys.path.insert(0, str(source_python))
    sys.modules.pop("lfs_plugins.camera_selection_panel", None)

    lf_stub = ModuleType("lichtfeld")
    lf_stub.ui = SimpleNamespace(
        Panel=object,
        PanelSpace=SimpleNamespace(FLOATING="FLOATING"),
        PanelHeightMode=SimpleNamespace(CONTENT="CONTENT"),
        PanelOption=SimpleNamespace(DEFAULT_CLOSED="DEFAULT_CLOSED"),
        tr=lambda key: key,
        store=None,
        get_camera_selection_operation=lambda: "random",
        get_camera_selection_group_id=lambda: 0,
        set_panel_enabled=lambda *_args: None,
    )
    lf_stub.scene = SimpleNamespace(NodeType=SimpleNamespace(CROPBOX="CROPBOX"))
    lf_stub.get_scene = lambda: None
    lf_stub.camera_selection_status = lambda: {}
    lf_stub.camera_selection_start = lambda *_args: {"handle": 1}
    lf_stub.camera_selection_cancel = lambda: None
    monkeypatch.setitem(sys.modules, "lichtfeld", lf_stub)
    return import_module("lfs_plugins.camera_selection_panel")


def test_distinct_and_cropbox_controls_use_editable_scrub_fields():
    root = Path(__file__).parents[2]
    panel = (root / "src/python/lfs_plugins/camera_selection_panel.py").read_text(encoding="utf-8")
    popup = (root / "src/visualizer/gui/rmlui/resources/camera_selection.rml").read_text(encoding="utf-8")

    assert "ScrubFieldController" in panel
    assert '"percentage": ScrubFieldSpec(0, 100, 1, "%d", data_type=int)' in panel
    assert '"overlap": ScrubFieldSpec(0, 100, 1, "%d", data_type=int)' in panel
    assert '"coverage": ScrubFieldSpec(0, 100, 1, "%d", data_type=int)' in panel
    assert "self._scrub_fields.mount(doc)" in panel
    assert "self._scrub_fields.sync_all()" in panel
    assert 'data-value="percentage" min="0" max="100" step="1"' in popup
    assert 'data-value="overlap" min="0" max="100" step="1"' in popup
    assert 'data-value="coverage" min="0" max="100" step="1"' in popup


def test_cropbox_popup_registers_its_record_list_and_keeps_coverage_retained():
    root = Path(__file__).parents[2]
    panel = (root / "src/python/lfs_plugins/camera_selection_panel.py").read_text(encoding="utf-8")
    popup = (root / "src/visualizer/gui/rmlui/resources/camera_selection.rml").read_text(encoding="utf-8")

    assert 'data-class-hidden="!is_distinct"' in popup
    assert 'model.bind_record_list("cropboxes")' in panel
    assert '<div data-if="is_distinct">' not in popup
    assert 'data-if="is_cropbox"' in popup
    assert 'data-class-hidden="!is_cropbox"' in popup
    assert "if len(records) == 1 and not self._cropbox_id:" in panel
    assert 'self._cropbox_id = records[0]["id"]' in panel


def test_popup_title_tracks_the_selected_operation_with_i18n_keys():
    root = Path(__file__).parents[2]
    panel = (root / "src/python/lfs_plugins/camera_selection_panel.py").read_text(encoding="utf-8")

    assert 'model.bind_func("panel_label", self._panel_label)' in panel
    assert '"random": "scene.select_random_cameras"' in panel
    assert '"every_n": "scene.select_every_n_cameras"' in panel
    assert '"distinct": "scene.select_distinct_cameras"' in panel
    assert '"cropbox_visibility": "scene.select_cropbox_cameras"' in panel
    assert '"panel_label"' in panel


def test_panel_rebind_refreshes_cropboxes_and_preserves_local_validation_errors():
    root = Path(__file__).parents[2]
    panel = (root / "src/python/lfs_plugins/camera_selection_panel.py").read_text(encoding="utf-8")

    assert "self._cropbox_records = None" in panel
    assert "self._local_error = \"\"" in panel
    assert "self._task_error = \"\"" in panel
    assert "lambda: self._local_error or self._task_error" in panel
    assert "self._local_error = str(error)" in panel


def test_camera_selection_uses_viewer_thread_and_safe_crop_projection():
    root = Path(__file__).parents[2]
    module = (root / "src/python/lfs/module.cpp").read_text(encoding="utf-8")
    tasks = (root / "src/visualizer/gui/async_task_manager.cpp").read_text(encoding="utf-8")
    algorithms = (root / "src/core/include/core/camera_selection_algorithms.hpp").read_text(encoding="utf-8")
    scene_graph = (root / "src/visualizer/gui/rmlui/elements/scene_graph_element.cpp").read_text(encoding="utf-8")
    interaction = (root / "src/visualizer/rendering/camera_interaction_service.cpp").read_text(encoding="utf-8")

    assert '"python.camera_selection_start"' in module
    assert '"python.camera_selection_status"' in module
    assert '"python.camera_selection_cancel"' in module
    assert "post_guarded_and_wait" in module
    assert "camera.center_x" in algorithms and "camera.center_y" in algorithms
    assert "camera.world_to_camera" in algorithms
    assert "camera_selection_pinhole_required" in tasks
    assert "camera_selection_stale" in tasks
    assert "same_cropbox_points" in tasks
    assert "panel->on_content_changed()" in scene_graph
    assert "scene.getVisibleCamerasCached()" in interaction
    assert "scene.getTrainingDisabledCameraUids()" in interaction
    assert "settings.hide_disabled_camera_frustums && !style.always_visible" in interaction
    assert "disabled.contains(camera->uid())" in interaction


def test_camera_selection_is_group_scoped_and_reports_validation_errors():
    root = Path(__file__).parents[2]
    module = (root / "src/python/lfs/module.cpp").read_text(encoding="utf-8")
    tasks = (root / "src/visualizer/gui/async_task_manager.cpp").read_text(encoding="utf-8")
    header = (root / "src/visualizer/gui/async_task_manager.hpp").read_text(encoding="utf-8")
    scene = (root / "src/core/scene.cpp").read_text(encoding="utf-8")
    graph = (root / "src/visualizer/gui/rmlui/elements/scene_graph_element.cpp").read_text(encoding="utf-8")
    mcp = (root / "src/app/mcp_gui_tools.cpp").read_text(encoding="utf-8")

    assert "camera_group_id" in module
    assert "camera_group_id" in header
    assert "setCameraGroupTrainingSelection" in scene
    assert "cropbox_world_to_local" in tasks
    assert "camera_group" in mcp
    assert '"enum", json::array' in mcp
    assert "set_camera_selection_group_id" in graph
    assert '"select_cameras"' not in module


@pytest.mark.parametrize(
    ("draft", "expected"),
    [("1", 1), ("1000000", 1_000_000), (" 42 ", 42)],
)
def test_every_n_valid_draft_starts_with_exact_integer(
    camera_selection_module, monkeypatch, draft, expected
):
    module = camera_selection_module
    calls = []
    monkeypatch.setattr(
        module.lf,
        "camera_selection_start",
        lambda *args: calls.append(args) or {"handle": 17},
    )
    panel = module.CameraSelectionPanel()
    panel._operation = "every_n"
    panel._camera_group_id = 9
    panel._every_n_draft = draft
    monkeypatch.setattr(panel, "_sync_task_state", lambda force=False: False)

    panel._apply()

    assert len(calls) == 1
    assert calls[0][0:2] == ("every_n", 9)
    assert calls[0][3] == expected
    assert panel._task_handle == 17
    assert panel._local_error == ""


@pytest.mark.parametrize(
    "draft",
    ["", "letters", "2.9", "1,5", "1e309", "0", "-1", "1000001", "٢"],
)
def test_every_n_invalid_draft_does_not_start(
    camera_selection_module, monkeypatch, draft
):
    module = camera_selection_module
    calls = []
    monkeypatch.setattr(
        module.lf,
        "camera_selection_start",
        lambda *args: calls.append(args) or {"handle": 1},
    )
    panel = module.CameraSelectionPanel()
    panel._operation = "every_n"
    panel._every_n_draft = draft

    panel._apply()

    assert calls == []
    assert panel._local_error == "scene.camera_every_n_invalid"


def test_numeric_setter_ignores_overflow(camera_selection_module):
    panel = camera_selection_module.CameraSelectionPanel()
    panel._percentage = 25

    panel._set_int("_percentage", "1e309", 0, 100)

    assert panel._percentage == 25


def test_task_state_is_associated_with_own_handle(
    camera_selection_module, monkeypatch
):
    panel = camera_selection_module.CameraSelectionPanel()
    panel._task_handle = 7
    state = {
        "handle": 8,
        "active": False,
        "status": "failed",
        "error": "another request failed",
        "progress": 1.0,
    }
    monkeypatch.setattr(panel, "_task_state", lambda: state)

    panel._sync_task_state(force=True)
    assert panel._task_error == ""

    state["handle"] = 7
    state["error"] = "own request failed"
    panel._sync_task_state(force=True)
    assert panel._task_error == "own request failed"


def test_operation_and_target_changes_clear_stale_task_state(
    camera_selection_module, monkeypatch
):
    module = camera_selection_module
    context = {"operation": "random", "group": 3}
    monkeypatch.setattr(
        module.lf.ui,
        "get_camera_selection_operation",
        lambda: context["operation"],
    )
    monkeypatch.setattr(
        module.lf.ui,
        "get_camera_selection_group_id",
        lambda: context["group"],
    )
    panel = module.CameraSelectionPanel()
    panel._camera_group_id = 3
    panel._task_error = "stale"
    panel._task_handle = 11

    context["operation"] = "every_n"
    assert panel._refresh()
    assert panel._task_error == ""
    assert panel._task_handle == 0

    panel._task_error = "stale again"
    panel._task_handle = 12
    context["group"] = 4
    assert panel._refresh()
    assert panel._task_error == ""
    assert panel._task_handle == 0


def test_popup_title_includes_target_camera_group_name(
    camera_selection_module, monkeypatch
):
    module = camera_selection_module
    nodes = [
        SimpleNamespace(id=3, name="Training"),
        SimpleNamespace(id=4, name="Validation"),
    ]
    scene = SimpleNamespace(
        get_node_by_id=lambda node_id: next((n for n in nodes if n.id == node_id), None),
        get_nodes=lambda: nodes,
    )
    monkeypatch.setattr(module.lf, "get_scene", lambda: scene)
    panel = module.CameraSelectionPanel()
    panel._operation = "every_n"

    panel._camera_group_id = 3
    assert panel._panel_label() == "scene.select_every_n_cameras (Training)"

    panel._camera_group_id = 4
    assert panel._panel_label() == "scene.select_every_n_cameras (Validation)"

    panel._camera_group_id = 999
    assert panel._panel_label() == "scene.select_every_n_cameras"


if __name__ == "__main__":
    test_distinct_and_cropbox_controls_use_editable_scrub_fields()
    test_cropbox_popup_registers_its_record_list_and_keeps_coverage_retained()
    test_popup_title_tracks_the_selected_operation_with_i18n_keys()
    test_panel_rebind_refreshes_cropboxes_and_preserves_local_validation_errors()
    test_camera_selection_uses_viewer_thread_and_safe_crop_projection()
    test_camera_selection_is_group_scoped_and_reports_validation_errors()
