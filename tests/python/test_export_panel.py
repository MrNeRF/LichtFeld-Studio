# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the retained export panel data model."""

from enum import IntEnum
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest

from locale_utils import locale_key_exists, missing_locale_keys


def _confirm_reply(state, buttons):
    """Pick the reply button by index so it matches whatever labels were passed."""
    index = 0 if state.confirm_response == "Overwrite" else 1
    return tuple(buttons)[index] if buttons else state.confirm_response


def _make_node(node_type, name, gaussian_count):
    return SimpleNamespace(type=node_type, name=name, gaussian_count=gaussian_count, read_only=False, splat_data=lambda: None)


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
    node_type = IntEnum("NodeType", {"SPLAT": 1, "MESH": 2, "GROUP": 3})
    state = SimpleNamespace(
        language=["en"],
        nodes=[],
        splat_export_requests=[],
        content_type="empty",
        active_camera_count=0,
        export_state={"active": False},
        set_panel_enabled_calls=[],
        export_calls=[],
        folder_dialog_calls=[],
        folder_dialog_result="/tmp/colmap_sparse",
        confirm_calls=[],
        confirm_response="Overwrite",
        colmap_source_path="/datasets/source/sparse/0",
        cancel_calls=0,
    )

    lf_stub = ModuleType("lichtfeld")
    lf_stub.scene = SimpleNamespace(NodeType=node_type)
    lf_stub.ui = SimpleNamespace(
        PanelSpace=panel_space,
        PanelHeightMode=panel_height_mode,
        PanelOption=panel_option,
        tr=lambda key: key,
        get_current_language=lambda: state.language[0],
        take_splat_export_request=lambda: state.splat_export_requests.pop(0) if state.splat_export_requests else [],
        get_export_state=lambda: dict(state.export_state),
        temporal_splat_export_error=lambda _format, _names, *_options: "",
        set_panel_enabled=lambda panel_id, enabled: state.set_panel_enabled_calls.append((panel_id, enabled)),
        cancel_export=lambda: setattr(state, "cancel_calls", state.cancel_calls + 1),
        save_ply_file_dialog=lambda default_name: f"/tmp/{default_name}.ply",
        save_sog_file_dialog=lambda default_name: f"/tmp/{default_name}.sog",
        save_spz_file_dialog=lambda default_name: f"/tmp/{default_name}.spz",
        save_usd_file_dialog=lambda default_name: f"/tmp/{default_name}.usd",
        save_usdz_file_dialog=lambda default_name: f"/tmp/{default_name}.usdz",
        save_html_file_dialog=lambda default_name: f"/tmp/{default_name}.html",
        save_rad_file_dialog=lambda default_name: f"/tmp/{default_name}.rad",
        open_folder_dialog=lambda: (state.folder_dialog_calls.append("") or state.folder_dialog_result),
        open_dataset_folder_dialog=lambda default_path="": (
            state.folder_dialog_calls.append(default_path) or state.folder_dialog_result
        ),
        select_colmap_sparse_folder_dialog=lambda default_path="": (
            state.folder_dialog_calls.append(default_path) or state.folder_dialog_result
        ),
        # Reply with the button the panel actually offered. Echoing a hardcoded
        # "Overwrite" only matched while the panel used English literals; it now
        # passes translation keys, so a fixed reply never equals its own label
        # and the confirm branch silently never fires.
        confirm_dialog=lambda title, message, buttons, callback=None: (
            state.confirm_calls.append((title, message, tuple(buttons)))
            or (
                callback(_confirm_reply(state, buttons))
                if callback
                else None
            )
        ),
        get_content_type=lambda: state.content_type,
    )
    def colmap_export_info():
        if not state.colmap_source_path:
            return None
        folder = Path(state.colmap_source_path)
        binary = (folder / "cameras.bin").is_file() and (folder / "images.bin").is_file()
        return state.colmap_source_path, "bin" if binary else "txt"

    lf_stub.get_colmap_export_info = colmap_export_info
    lf_stub.get_scene = lambda: SimpleNamespace(
        get_nodes=lambda: list(state.nodes),
        active_camera_count=state.active_camera_count,
    )
    lf_stub.export_scene = (
        lambda fmt, path, nodes, sh_degree, **_kwargs:
        state.export_calls.append((fmt, path, tuple(nodes), sh_degree))
    )
    monkeypatch.setitem(sys.modules, "lichtfeld", lf_stub)
    return state


@pytest.fixture
def export_panel_module(monkeypatch):
    project_root = Path(__file__).parent.parent.parent
    source_python = project_root / "src" / "python"
    if str(source_python) not in sys.path:
        sys.path.insert(0, str(source_python))

    sys.modules.pop("lfs_plugins.export_panel", None)
    sys.modules.pop("lfs_plugins", None)
    state = _install_lf_stub(monkeypatch)
    module = import_module("lfs_plugins.export_panel")
    return module, state


class _HandleStub:
    def __init__(self):
        self.records = {}
        self.dirty_fields = []

    def update_record_list(self, name, rows):
        self.records[name] = rows

    def dirty(self, name):
        self.dirty_fields.append(name)

    def dirty_all(self):
        self.dirty_fields.append("__all__")

    def request_update(self):
        self.dirty_fields.append("__update__")


class _SignalStub:
    def __init__(self):
        self.callbacks = []

    def subscribe(self, callback):
        self.callbacks.append(callback)

        def unsubscribe():
            if callback in self.callbacks:
                self.callbacks.remove(callback)

        return unsubscribe

    def emit(self, value):
        for callback in list(self.callbacks):
            callback(value)


def test_export_panel_builds_format_and_model_records(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    panel._format = module.ExportFormat.SPZ
    panel._selected_nodes = {"Tree"}
    state.nodes = [
        _make_node(module.lf.scene.NodeType.SPLAT, "Tree", 128),
        _make_node(module.lf.scene.NodeType.SPLAT, "House", 64),
    ]

    panel._rebuild_format_records()
    panel._rebuild_model_records(state.nodes)

    assert panel._handle.records["formats"] == [
        {"index": "0", "label": "export.format.ply_standard", "description": "export_dialog.format_description.ply", "selected": False},
        {"index": "1", "label": "export.format.sog_supersplat", "description": "export_dialog.format_description.sog", "selected": False},
        {"index": "8", "label": "export.format.ssog", "description": "export_dialog.format_description.ssog", "selected": False},
        {"index": "2", "label": "export.format.spz_niantic", "description": "export_dialog.format_description.spz", "selected": True},
        {"index": "13", "label": "export.format.glb_gltf", "description": "export_dialog.format_description.glb", "selected": False},
        {"index": "14", "label": "export.format.trigsbin", "description": "export_dialog.format_description.trigsbin", "selected": False},
        {"index": "15", "label": "export.format.asog", "description": "export_dialog.format_description.asog", "selected": False},
        {"index": "6", "label": "export.format.rad_random_access", "description": "export_dialog.format_description.rad", "selected": False},
        {"index": "4", "label": "export.format.usd_openusd", "description": "export_dialog.format_description.usd", "selected": False},
        {"index": "5", "label": "export.format.usdz_nurec", "description": "export_dialog.format_description.nurec_usdz", "selected": False},
        {"index": "3", "label": "export.format.html_viewer", "description": "export_dialog.format_description.html_viewer", "selected": False},
        {"index": "16", "label": "export.format.schematic", "description": "export_dialog.format_description.schematic", "selected": False},
        {"index": "7", "label": "export.format.colmap_sparse", "description": "export_dialog.format_description.colmap", "selected": False},
    ]
    assert panel._handle.records["models"] == [
        {"name": "Tree", "selected": True, "count_text": "(128)",
         "is_group": False, "partial": False, "indent": "4dp", "group_id": ""},
        {"name": "House", "selected": False, "count_text": "(64)",
         "is_group": False, "partial": False, "indent": "4dp", "group_id": ""},
    ]
    assert panel._has_models is True
    assert panel.update_policy == "dirty"
    assert module.ExportPanel.update_interval_ms is None


def test_export_panel_counts_only_splats_that_are_not_deleted(export_panel_module):
    # Catches the model row showing the stored count after a soft delete, which the export drops.
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    panel._selected_nodes = {"Tree"}
    tree = _make_node(module.lf.scene.NodeType.SPLAT, "Tree", 128)
    tree.splat_data = lambda: SimpleNamespace(is_temporal=False, visible_count=lambda: 96)
    state.nodes = [tree]

    panel._rebuild_model_records(state.nodes)

    assert panel._handle.records["models"] == [{
        "name": "Tree", "selected": True, "count_text": "(96)",
        "is_group": False, "partial": False, "indent": "4dp", "group_id": "",
    }]


def test_export_panel_seeds_selection_from_scene_nodes(export_panel_module):
    module, _state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    panel._export_sh_degree = 1
    nodes = [
        _make_node(module.lf.scene.NodeType.SPLAT, "Tree", 128),
        _make_node(module.lf.scene.NodeType.SPLAT, "House", 64),
    ]

    assert panel._sync_selection(nodes) is True
    assert panel._selected_nodes == {"Tree", "House"}
    assert panel._selection_seeded is True
    assert panel._export_sh_degree == 3
    assert panel._handle.dirty_fields == ["sh_degree"]


def test_export_panel_excludes_external_preview_even_when_preselected(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    local = _make_node(module.lf.scene.NodeType.SPLAT, "Local", 128)
    preview = _make_node(module.lf.scene.NodeType.SPLAT, "Preview", 64)
    preview.read_only = True
    state.nodes = [local, preview]
    panel._selected_nodes = {"Local", "Preview"}
    assert panel._get_selected_node_names() == ["Local"]
    panel._sync_selection(panel._get_splat_nodes())
    assert panel._selected_nodes == {"Local"}


def test_export_panel_progress_updates_bound_value(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    state.export_state = {
        "active": True,
        "progress": 0.5,
        "stage": "writing",
        "format": "ply",
    }

    assert panel._update_export_progress() is True
    assert panel._progress_value == "0.5"
    assert panel._cached_export_state["stage"] == "writing"
    assert panel._handle.dirty_fields == [
        "__update__",
        "show_form",
        "show_progress",
        "progress_value",
        "progress_title",
        "progress_pct",
        "progress_stage",
    ]


def test_export_panel_progress_prefers_native_store(export_panel_module, monkeypatch):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    state.export_state = {
        "active": True,
        "progress": 0.1,
        "stage": "legacy",
        "format": "legacy",
    }
    monkeypatch.setattr(
        module,
        "_native_store_value",
        lambda field, fallback: {
            "active": True,
            "progress": 0.75,
            "stage": "native",
            "format": "SPZ",
        }
        if field == "export_progress_state"
        else fallback,
    )

    assert panel._update_export_progress() is True
    assert panel._progress_value == "0.75"
    assert panel._cached_export_state["stage"] == "native"
    assert panel._cached_export_state["format"] == "SPZ"


def test_export_panel_discovers_drag_job_and_uses_existing_cancel(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    state.export_state = {"active": True, "progress": 0.25, "stage": "writing", "format": "SOG"}

    assert panel._exporting is False
    assert panel.on_update(None) is True
    assert panel._exporting is True
    assert panel._progress_value == "0.25"
    assert "show_form" in panel._handle.dirty_fields
    assert "show_progress" in panel._handle.dirty_fields
    assert state.folder_dialog_calls == []
    assert state.export_calls == []

    panel._on_cancel_export(None, None, None)
    assert state.cancel_calls == 1
    state.export_state = {"active": False}
    assert panel.on_update(None) is True
    assert state.set_panel_enabled_calls == [("lfs.export", False)]


def test_export_panel_closes_when_export_finishes(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._exporting = True
    panel._selection_seeded = True
    state.export_state = {"active": False}

    assert panel._update_export_progress() is True
    assert panel._exporting is False
    assert panel._selection_seeded is False
    assert state.set_panel_enabled_calls == [("lfs.export", False)]


def test_export_panel_store_subscriptions_mark_panel_dirty(export_panel_module, monkeypatch):
    module, _state = export_panel_module
    scene_signal = _SignalStub()
    export_signal = _SignalStub()
    language_signal = _SignalStub()
    monkeypatch.setattr(
        module,
        "RuntimeState",
        SimpleNamespace(
            scene_generation=scene_signal,
            export_progress_state=export_signal,
            language_generation=language_signal,
        ),
    )
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    panel._last_node_key = ("stale",)
    panel._last_colmap_key = ("stale",)

    panel._subscribe_reactive_state()
    export_signal.emit({"active": True})

    assert panel._handle.dirty_fields == ["__update__"]

    scene_signal.emit(1)

    assert panel._last_node_key is None
    assert panel._last_colmap_key is None
    assert panel._handle.dirty_fields == ["__update__", "__update__"]

    language_signal.emit(1)

    assert panel._handle.dirty_fields == ["__update__", "__update__", "__update__"]

    panel._unsubscribe_reactive_state()
    assert scene_signal.callbacks == []
    assert export_signal.callbacks == []
    assert language_signal.callbacks == []


def test_export_panel_uses_usd_dialog_and_format_id(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    panel._format = module.ExportFormat.USD
    panel._selected_nodes = {"Tree"}
    state.nodes = [_make_node(module.lf.scene.NodeType.SPLAT, "Tree", 128)]

    panel._do_export()

    assert state.export_calls == [
        (int(module.ExportFormat.USD), "/tmp/Tree.usd", ("Tree",), 3),
    ]


def test_export_panel_uses_nurec_usdz_dialog_and_format_id(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    panel._format = module.ExportFormat.NUREC_USDZ
    panel._selected_nodes = {"Tree"}
    state.nodes = [_make_node(module.lf.scene.NodeType.SPLAT, "Tree", 128)]

    panel._do_export()

    assert state.export_calls == [
        (int(module.ExportFormat.NUREC_USDZ), "/tmp/Tree.usdz", ("Tree",), 3),
    ]


def test_export_panel_uses_colmap_folder_picker_without_selected_models(export_panel_module, tmp_path):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    panel._format = module.ExportFormat.COLMAP
    panel._selected_nodes = set()
    state.content_type = "dataset"
    state.active_camera_count = 3
    state.folder_dialog_result = str(tmp_path)

    panel._do_export()

    assert state.export_calls == [
        (int(module.ExportFormat.COLMAP), str(tmp_path), (), 3),
    ]
    assert state.folder_dialog_calls == [str(Path("/datasets/source/sparse"))]
    assert state.confirm_calls == []


def test_export_panel_exports_to_selected_sparse_root_not_child_model(export_panel_module, tmp_path):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    panel._format = module.ExportFormat.COLMAP
    panel._selected_nodes = set()
    state.content_type = "dataset"
    state.active_camera_count = 3
    sparse_root = tmp_path / "sparse"
    child_model = sparse_root / "0"
    child_model.mkdir(parents=True)
    (child_model / "cameras.bin").write_text("existing child data\n")
    state.folder_dialog_result = str(sparse_root)

    panel._do_export()

    assert state.export_calls == [
        (int(module.ExportFormat.COLMAP), str(sparse_root), (), 3),
    ]
    assert state.confirm_calls == []


def test_export_panel_uses_exact_folder_returned_by_picker(export_panel_module, tmp_path):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    panel._format = module.ExportFormat.COLMAP
    panel._selected_nodes = set()
    state.content_type = "dataset"
    state.active_camera_count = 3
    sparse_root = tmp_path / "sparse"
    child_model = sparse_root / "0"
    child_model.mkdir(parents=True)
    (child_model / "cameras.bin").write_text("existing cameras\n")
    (child_model / "images.bin").write_text("existing images\n")
    state.colmap_source_path = str(child_model)
    state.folder_dialog_result = str(child_model)

    panel._do_export()

    assert state.folder_dialog_calls == [str(sparse_root)]
    assert len(state.confirm_calls) == 1
    title, message, buttons = state.confirm_calls[0]
    # tr() is stubbed as identity here, so `title` is the raw key. Asserting an
    # English literal only tracked the stub; what matters is that the key the
    # panel asks for actually exists, otherwise the dialog shows the raw key.
    assert locale_key_exists(title), f"confirm dialog title key missing from en.json: {title}"
    assert str(child_model) in message
    # Buttons are translation keys under the identity tr() stub; assert they
    # resolve rather than pinning English text that only the stub produced.
    assert not missing_locale_keys(buttons), f"confirm buttons missing from en.json: {buttons}"
    assert len(buttons) == 2
    assert state.export_calls == [
        (int(module.ExportFormat.COLMAP), str(child_model), (), 3),
    ]


def test_export_panel_colmap_available_has_no_error(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._format = module.ExportFormat.COLMAP
    state.content_type = "dataset"
    state.active_camera_count = 3

    assert panel._can_export() is True
    assert panel._get_export_error_text() == ""


def test_slam_colmap_export_has_no_source_folder_suggestion(export_panel_module, monkeypatch):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._format = module.ExportFormat.COLMAP
    state.content_type = "dataset"
    state.active_camera_count = 3
    monkeypatch.setattr(module.lf, "get_colmap_export_info", lambda: ("", "bin"))

    panel._handle = _HandleStub()
    panel.on_update(None)
    assert panel._can_export()
    assert panel._get_colmap_suggested_export_path_raw() == ""
    assert panel._get_colmap_export_extension() == "bin"
    monkeypatch.setattr(module.lf, "get_colmap_export_info", lambda: None)
    assert panel.on_update(None)
    assert not panel._can_export()
    assert not panel.on_update(None)



def test_export_panel_confirms_colmap_overwrite(export_panel_module, tmp_path):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    panel._format = module.ExportFormat.COLMAP
    state.content_type = "dataset"
    state.active_camera_count = 3
    state.folder_dialog_result = str(tmp_path)
    (tmp_path / "cameras.txt").write_text("# existing\n")

    panel._do_export()

    assert len(state.confirm_calls) == 1
    title, message, buttons = state.confirm_calls[0]
    # tr() is stubbed as identity here, so `title` is the raw key. Asserting an
    # English literal only tracked the stub; what matters is that the key the
    # panel asks for actually exists, otherwise the dialog shows the raw key.
    assert locale_key_exists(title), f"confirm dialog title key missing from en.json: {title}"
    assert str(tmp_path) in message
    # Buttons are translation keys under the identity tr() stub; assert they
    # resolve rather than pinning English text that only the stub produced.
    assert not missing_locale_keys(buttons), f"confirm buttons missing from en.json: {buttons}"
    assert len(buttons) == 2
    assert state.export_calls == [
        (int(module.ExportFormat.COLMAP), str(tmp_path), (), 3),
    ]


def test_export_panel_cancel_colmap_overwrite(export_panel_module, tmp_path):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    panel._format = module.ExportFormat.COLMAP
    state.content_type = "dataset"
    state.active_camera_count = 3
    state.folder_dialog_result = str(tmp_path)
    state.confirm_response = "Cancel"
    (tmp_path / "images.txt").write_text("# existing\n")

    panel._do_export()

    assert len(state.confirm_calls) == 1
    assert state.export_calls == []


def test_ssog_directory_and_options(export_panel_module, tmp_path, monkeypatch):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._format = module.ExportFormat.SSOG
    panel._on_toggle_ssog_bundle(None, None, None)
    panel._selected_nodes = {"Tree"}
    state.nodes = [_make_node(module.lf.scene.NodeType.SPLAT, "Tree", 128)]
    state.folder_dialog_result = str(tmp_path)
    calls = []
    monkeypatch.setattr(module.lf, "export_scene", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert panel._get_ssog_folder_name() == "Tree_ssog"
    panel._set_ssog_folder_name("my_scene")
    settings = dict(lod_levels=3, lod_ratio=0.4, chunk_count_k=64,
                    chunk_extent=12.5, chunk_min_k=2, kmeans_iterations=7)
    for key, value in settings.items():
        panel._set_ssog_setting(key, str(value))
    panel._do_export()
    assert calls[0][0] == (8, str(tmp_path / "my_scene"), ["Tree"], 3)
    assert {key: calls[0][1][key] for key in settings} == settings
    assert not state.confirm_calls
    assert panel._cached_export_state["format"] == "SSOG"


@pytest.mark.parametrize("reply,expected_exports", [("Overwrite", 1), ("Cancel", 0)])
def test_ssog_overwrite_confirmation(export_panel_module, tmp_path, reply, expected_exports):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._format = module.ExportFormat.SSOG
    panel._set_ssog_bundle(False)
    panel._selected_nodes = {"Tree"}
    state.nodes = [_make_node(module.lf.scene.NodeType.SPLAT, "Tree", 128)]
    state.folder_dialog_result = str(tmp_path)
    state.confirm_response = reply
    output = tmp_path / "Tree_ssog"
    output.mkdir()
    (output / "lod-meta.json").write_text("{}")
    panel._do_export()
    assert len(state.confirm_calls) == 1
    assert len(state.export_calls) == expected_exports



@pytest.mark.parametrize("name", ["..", "a\\b"])
def test_ssog_rejects_path_in_folder_name(export_panel_module, name):
    module, _ = export_panel_module
    panel = module.ExportPanel()
    panel._format = module.ExportFormat.SSOG
    panel._set_ssog_bundle(False)
    panel._selected_nodes = {"Tree"}
    panel._set_ssog_folder_name(name)
    assert not panel._can_export()



@pytest.mark.parametrize("chosen", ["/tmp/Tree.ssog", ""])
def test_ssog_bundle_default_and_option_forwarding(export_panel_module, monkeypatch, chosen):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._format = module.ExportFormat.SSOG
    panel._selected_nodes = {"Tree"}
    state.nodes = [_make_node(module.lf.scene.NodeType.SPLAT, "Tree", 128)]
    picked = []
    monkeypatch.setattr(module.lf.ui, "save_ssog_file_dialog", lambda name: picked.append(name) or chosen, raising=False)
    calls = []
    monkeypatch.setattr(module.lf, "export_scene", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert panel._ssog_bundle is True
    panel._set_ssog_folder_name("../unused")
    assert panel._can_export()
    panel._set_ssog_setting("lod_levels", "3")
    panel._do_export()
    assert picked == ["Tree"]
    assert not state.folder_dialog_calls
    if chosen:
        assert calls[0][0] == (8, chosen, ["Tree"], 3)
        assert calls[0][1]["lod_levels"] == 3
    else:
        assert not calls


def _linked(node_type, name, count, node_id, parent_id=-1, children=()):
    node = _make_node(node_type, name, count)
    node.id, node.parent_id, node.children = node_id, parent_id, list(children)
    degree = 1 if name == "A" else 3
    node.splat_data = lambda n=node, d=degree: SimpleNamespace(is_temporal=False, max_sh_degree=d, visible_count=lambda: n.gaussian_count)
    return node

def _toggle(panel, name, checked, group_id=""):
    attrs = {"type": "checkbox", "data-node-name": name}
    if group_id:
        attrs["data-group-id"] = group_id
    element = SimpleNamespace(
        tag_name="input", parent=lambda: None,
        has_attribute=lambda attr: checked if attr == "checked" else attr in attrs,
        get_attribute=lambda attr, default="": attrs.get(attr, default))
    panel._on_model_toggle(SimpleNamespace(current_target=lambda: SimpleNamespace(), target=lambda: element))

def test_export_panel_group_selects_nested_models(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    splat, group = module.lf.scene.NodeType.SPLAT, module.lf.scene.NodeType.GROUP
    panel._selected_nodes = {"Tree"}
    state.nodes = [_make_node(splat, "Tree", 128), _make_node(splat, "House", 64)]
    panel._rebuild_model_records(state.nodes)
    flat = panel._handle.records["models"]
    assert [(r["name"], r["selected"], r["count_text"]) for r in flat] == [
        ("Tree", True, "(128)"), ("House", False, "(64)"),
    ]
    assert not any(r.get("is_group") for r in flat)

    outer = _linked(group, "Outer", 0, 1, children=(2, 3))
    nested = _linked(group, "Nested", 0, 2, 1, (4,))
    model_a, model_b = _linked(splat, "A", 10, 4, 2), _linked(splat, "B", 20, 3, 1)
    loose = _linked(splat, "Loose", 5, 6)
    state.nodes = [model_a, loose, model_b, outer, nested, _linked(group, "Empty", 0, 9),
                   _linked(module.lf.scene.NodeType.MESH, "Mesh", 0, 8)]
    panel._selected_nodes = set()
    _toggle(panel, "Outer", True, "1")
    assert panel._selected_nodes == {"A", "B"}
    by_name = {row["name"]: row for row in panel._handle.records["models"]}
    assert list(by_name) == ["Loose", "Outer", "Nested", "A", "B"]
    assert by_name["Outer"]["selected"] and not by_name["Outer"]["partial"] and by_name["A"]["indent"] != by_name["Loose"]["indent"]
    _toggle(panel, "B", False)
    partial = {row["name"]: row for row in panel._handle.records["models"]}
    assert partial["Outer"]["partial"] and not partial["Outer"]["selected"] and partial["Nested"]["selected"] and not partial["Nested"]["partial"]
    _toggle(panel, "Outer", False, "1")
    assert panel._selected_nodes == set()

    _toggle(panel, "Outer", True, "1")
    panel._do_export()
    grouped = (state.export_calls[-1][2], panel._get_export_label(),
               panel._compute_max_export_sh_degree(state.nodes))
    panel._ssog_folder_name, folder = "", panel._get_ssog_folder_name()
    panel._exporting = False
    panel._selected_nodes = set()
    _toggle(panel, "A", True)
    _toggle(panel, "B", True)
    panel._do_export()
    assert grouped[0] == state.export_calls[-1][2] == ("A", "B")
    assert panel._get_export_label() == grouped[1] == "export_dialog.export_merged"
    assert panel._compute_max_export_sh_degree(state.nodes) == grouped[2] == 1
    panel._ssog_folder_name = ""
    assert panel._get_ssog_folder_name() == folder == "A_ssog"

    panel._exporting = False
    panel._selection_seeded, panel._selected_nodes = True, {"A", "B", "Loose"}
    panel._last_lang, panel._last_node_key = "en", None
    writes, base = [], panel._handle.update_record_list
    panel._handle.update_record_list = lambda name, rows: (writes.append(name) if name == "models" else None, base(name, rows))
    panel.on_update(None)
    panel.on_update(None)
    assert writes == ["models"]
    loose.parent_id, outer.children = 1, [2, 3, 6]
    panel.on_update(None)
    assert writes == ["models", "models"]


@pytest.mark.parametrize("requested", [("B",), ("A", "B")])
def test_tree_export_request_selects_only_requested_splats(export_panel_module, requested):
    module, state = export_panel_module
    state.nodes = [_make_node(module.lf.scene.NodeType.SPLAT, name, 64) for name in ("A", "B", "Other")]
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    panel._format = module.ExportFormat.COLMAP
    panel._selected_nodes = {"Other"}
    panel._selection_seeded = True
    state.splat_export_requests.append(list(requested))
    panel.on_update(None)
    assert panel._format == module.ExportFormat.PLY
    assert panel._selected_nodes == set(requested)
    assert {row["name"] for row in panel._handle.records["models"] if row["selected"]} == set(requested)
    panel.on_update(None)
    assert panel._selected_nodes == set(requested)
    assert not state.splat_export_requests


def test_drag_progress_updates_node_name_without_resetting_total(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._handle = _HandleStub()
    for progress, stage in [(0.25, "Esportazione 1/2: Foresta"),
                            (0.5, "Esportazione 1/2: Foresta"),
                            (0.5, "Esportazione 2/2: Edificio <è>")]:
        state.export_state = {"active": True, "progress": progress, "stage": stage, "format": "PLY"}
        assert panel._update_export_progress()
        assert panel._get_progress_stage() == stage
        assert panel._progress_value == str(progress)
        assert "progress_stage" in panel._handle.dirty_fields
    assert state.export_calls == []


def test_drag_progress_translations_have_identical_parameters():
    import json
    import string
    locales = Path(__file__).resolve().parents[2] / "src/visualizer/gui/resources/locales"
    paths = list(locales.glob("*.json"))
    assert paths
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        for key, count in (("preferences.drag_item", 3), ("preferences.drag_failed_item", 3),
                           ("preferences.drag_rejected_node", 1)):
            text = data[key]
            parameters = [field for _literal, field, _spec, _conversion in string.Formatter().parse(text)
                          if field is not None]
            assert parameters == [""] * count, (path.name, key)
            assert text.format(*((2, 5, "Scena <è>") if count == 3 else ("Scena <è>",)))


def test_label_reset_export_uses_available_sh_and_respects_export_lock(export_panel_module):
    module = export_panel_module
    if isinstance(module, tuple):
        module = module[0]
    panel = module.ExportPanel()
    panel._max_export_sh_degree = 1
    panel._export_sh_degree = 0
    assert panel._reset_default("sh_degree") == 1
    assert panel._apply_reset("sh_degree", 1)
    assert panel._export_sh_degree == 1 and panel._pinned_sh_degree
    panel._exporting = True
    assert panel._reset_default("sh_degree") is None
    assert not panel._apply_reset("spz_version", 4)


def _bound_export_model(panel):
    getters = {}
    model = SimpleNamespace(
        bind_func=lambda name, getter: getters.update({name: getter}),
        bind=lambda *args: None,
        bind_event=lambda *args: None,
        bind_record_list=lambda *args: None,
        get_handle=_HandleStub,
    )
    panel.on_bind_model(SimpleNamespace(create_data_model=lambda name: model))
    return getters


def test_empty_scene_hides_settings_until_splats_arrive(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    getters = _bound_export_model(panel)
    panel.on_update(None)
    assert getters["show_no_models"]()
    assert not getters["show_splat_settings"]()
    assert getters["hide_export_error"]()
    assert not getters["can_export"]()

    state.nodes = [_make_node(module.lf.scene.NodeType.SPLAT, "Tree", 128)]
    panel._handle.dirty_fields.clear()
    panel.on_update(None)
    assert not getters["show_no_models"]()
    assert getters["show_splat_settings"]()
    assert getters["can_export"]()
    assert "show_splat_settings" in panel._handle.dirty_fields

    state.nodes = []
    panel.on_update(None)
    assert getters["show_no_models"]()
    assert not getters["show_splat_settings"]()
    assert not getters["can_export"]()


@pytest.mark.parametrize("content", ["dataset", "mesh", "read_only_splat"])
def test_new_project_is_only_available_in_an_empty_scene(export_panel_module, monkeypatch, content):
    module, state = export_panel_module
    import_panel = ModuleType("lfs_plugins.import_panels")
    calls = []
    import_panel.open_new_project_panel = lambda: calls.append("open") or True
    monkeypatch.setitem(sys.modules, "lfs_plugins.import_panels", import_panel)
    panel = module.ExportPanel()
    getters = _bound_export_model(panel)
    panel.on_update(None)
    assert getters["show_new_project"]()

    if content == "dataset":
        state.content_type = "dataset"
    elif content == "mesh":
        state.nodes = [_make_node(module.lf.scene.NodeType.MESH, "Mesh", 0)]
    else:
        state.nodes = [_make_node(module.lf.scene.NodeType.SPLAT, "Preview", 128)]
        state.nodes[0].read_only = True

    panel._handle.dirty_fields.clear()
    panel.on_update(None)
    assert "show_new_project" in panel._handle.dirty_fields
    assert getters["show_no_models"]()
    assert not getters["show_new_project"]()
    panel._on_new_project(None, None, None)
    assert calls == []
    assert state.set_panel_enabled_calls == []

    state.content_type = "empty"
    state.nodes = []
    panel.on_update(None)
    assert getters["show_new_project"]()


def test_empty_scene_colmap_keeps_dataset_error_and_format_description(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    getters = _bound_export_model(panel)
    panel._format = module.ExportFormat.COLMAP
    assert not getters["show_model_selection"]()
    assert not getters["show_splat_settings"]()
    assert not getters["hide_export_error"]()
    assert getters["selected_format_label"]() == "export.format.colmap_sparse"
    assert getters["selected_format_description"]() == "export_dialog.format_description.colmap"
    assert getters["export_error_text"]() == "export_dialog.colmap_requires_dataset"
    assert not missing_locale_keys(module.FORMAT_DESCRIPTION_KEYS.values())


@pytest.mark.parametrize("opened", [True, False])
def test_empty_scene_new_project_handoff(export_panel_module, monkeypatch, opened):
    module, state = export_panel_module
    import_panel = ModuleType("lfs_plugins.import_panels")
    calls = []
    import_panel.open_new_project_panel = lambda: calls.append("open") or opened
    monkeypatch.setitem(sys.modules, "lfs_plugins.import_panels", import_panel)
    panel = module.ExportPanel()
    panel._on_new_project(None, None, None)
    assert calls == ["open"]
    assert state.set_panel_enabled_calls == ([("lfs.export", False)] if opened else [])


def test_empty_scene_import_splat_invokes_operator_only_when_no_models(export_panel_module, monkeypatch):
    module, state = export_panel_module
    file_menu = ModuleType("lfs_plugins.file_menu")
    calls = []

    class _ImportPlyStub:
        def execute(self, context):
            calls.append(context)
            return {"FINISHED"}

    file_menu.ImportPlyOperator = _ImportPlyStub
    monkeypatch.setitem(sys.modules, "lfs_plugins.file_menu", file_menu)

    panel = module.ExportPanel()
    panel._has_models = False
    panel._on_import_splat(None, None, None)
    assert calls == [None]
    # Keep Export open so the imported splat appears immediately for export.
    assert state.set_panel_enabled_calls == []

    panel._has_models = True
    panel._on_import_splat(None, None, None)
    assert calls == [None]


def test_empty_state_locale_keys_and_error_visibility(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    getters = _bound_export_model(panel)

    assert not missing_locale_keys([
        "export_dialog.empty_hint",
        "export_dialog.import_splat_action",
        "export_dialog.new_project_action",
    ])
    assert not locale_key_exists("export_dialog.no_models")

    # An empty PLY scene hides the error but cannot export.
    panel.on_update(None)
    assert not getters["can_export"]()
    assert getters["export_error_text"]() == ""
    assert getters["hide_export_error"]()

    # Once a splat exists, deselecting all models shows the error again.
    state.nodes = [_make_node(module.lf.scene.NodeType.SPLAT, "Tree", 128)]
    panel.on_update(None)
    assert getters["export_error_text"]() == ""
    assert getters["hide_export_error"]()

    panel._on_select_none(None)
    assert getters["export_error_text"]() == "export.select_at_least_one"
    assert not getters["hide_export_error"]()


@pytest.mark.parametrize("target", ("PLY", "ASOG"))
def test_temporal_export_requires_valid_explicit_precision_settings(export_panel_module, target):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._format = module.ExportFormat[target]
    node = _make_node(module.lf.scene.NodeType.SPLAT, "animated", 1)
    node.splat_data = lambda: SimpleNamespace(is_temporal=True, has_temporal_frame_rate=True, visible_count=lambda: 1)
    state.nodes = [node]
    panel._selected_nodes = {"animated"}
    panel._rebuild_model_records(state.nodes)
    calls = []
    module.lf.export_scene = lambda *args, **kwargs: calls.append(kwargs)
    checks = []

    def export_error(_format, _names, _fps, opacity):
        checks.append(opacity)
        return "Minimum alpha tolerance: 0.05" if opacity is None else ""

    module.lf.ui.temporal_splat_export_error = export_error
    panel._handle = _HandleStub()
    panel._dirty_model("can_export", "export_error_text")
    panel._dirty_model("can_export", "export_error_text")
    assert panel._bound_export_error() == "Minimum alpha tolerance: 0.05"
    assert panel._bound_export_error() == "Minimum alpha tolerance: 0.05"
    assert checks == [None]
    assert not panel._can_export()
    panel._set_temporal_setting("opacity_tolerance", "0.05")
    panel._set_temporal_setting("motion_tolerance", "nan")
    assert not panel._can_export()
    panel._set_temporal_setting("motion_tolerance", "0.06")
    assert panel._can_export()
    panel._start_export(f"animated.{target.lower()}", ["animated"])
    assert calls[0]["motion_tolerance"] == 0.06
    assert calls[0]["opacity_tolerance"] == 0.05
    assert "output_fps" not in calls[0]


def test_export_settings_accept_a_decimal_comma_in_turkish(export_panel_module):
    module, state = export_panel_module
    state.language[0] = "tr"
    panel = module.ExportPanel()
    panel._set_ssog_setting("lod_ratio", "0,4")
    panel._set_ssog_setting("chunk_extent", "12,5")
    panel._set_ssog_setting("chunk_count_k", "2.048")
    assert panel._ssog_settings["lod_ratio"] == 0.4
    assert panel._ssog_settings["chunk_extent"] == 12.5
    assert panel._ssog_settings["chunk_count_k"] == 2048
    for text in ("0,5e999", "nan", "inf", "1.234,5"):
        panel._set_ssog_setting("lod_ratio", text)
        panel._set_ssog_setting("chunk_count_k", text)
    assert panel._ssog_settings["lod_ratio"] == 0.4
    assert panel._ssog_settings["chunk_count_k"] == 2048

    panel._format = module.ExportFormat.ASOG
    panel._show_temporal_setting = lambda field: field == "opacity_tolerance"
    panel._set_temporal_setting("opacity_tolerance", "0,05")
    assert panel._temporal_options() == {"opacity_tolerance": 0.05}


def test_temporal_asog_export_uses_recorded_frame_rate_when_available(export_panel_module):
    module, state = export_panel_module
    panel = module.ExportPanel()
    panel._format = module.ExportFormat.ASOG
    node = _make_node(module.lf.scene.NodeType.SPLAT, "animated", 1)
    data = SimpleNamespace(is_temporal=True, has_temporal_frame_rate=False, visible_count=lambda: 1)
    node.splat_data = lambda: data
    state.nodes = [node]
    panel._selected_nodes = {"animated"}
    panel._set_temporal_setting("output_fps", "30")
    panel._set_temporal_setting("opacity_tolerance", "0.05")
    panel._rebuild_model_records(state.nodes)
    assert panel._temporal_options() == {"output_fps": 30, "opacity_tolerance": 0.05}

    data.has_temporal_frame_rate = True
    panel._rebuild_model_records(state.nodes)
    assert panel._temporal_options() == {"opacity_tolerance": 0.05}


def test_sog_version_selector_defaults_resets_and_forwards(export_panel_module, monkeypatch):
    module, state = export_panel_module
    panel = module.ExportPanel()
    getters = _bound_export_model(panel)
    state.nodes = [_make_node(module.lf.scene.NodeType.SPLAT, "Tree", 128)]
    panel._selected_nodes = {"Tree"}

    # Hidden for PLY, visible for SOG and SSOG.
    panel._format = module.ExportFormat.PLY
    assert getters["show_sog_version"]() is False
    panel._format = module.ExportFormat.SOG
    assert getters["show_sog_version"]() is True
    assert panel._sog_version == 3
    assert panel._reset_default("sog_version") == 3

    calls = []
    monkeypatch.setattr(module.lf, "export_scene", lambda *args, **kwargs: calls.append((args, kwargs)))

    panel._set_sog_version("2")
    assert panel._sog_version == 2
    panel._do_export()
    assert calls[-1][1]["sog_version"] == 2

    panel._exporting = False
    assert panel._apply_reset("sog_version", 3) is True
    assert panel._sog_version == 3

    panel._format = module.ExportFormat.SSOG
    assert getters["show_sog_version"]() is True
    monkeypatch.setattr(module.lf.ui, "save_ssog_file_dialog", lambda name: f"/tmp/{name}.ssog", raising=False)
    panel._set_sog_version(2)
    panel._do_export()
    assert calls[-1][1]["sog_version"] == 2
