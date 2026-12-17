# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the `.licht`-only Asset Manager panel."""

from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from urllib.parse import quote
import json
import inspect
import math
import re
import shutil
import sys
import threading
import time
import uuid

import pytest

def _install_lf_stub(monkeypatch):
    class _Panel:
        def __init__(self):
            pass

        def on_mount(self, _doc):
            pass

    context_menus = []
    state = SimpleNamespace(
        context_menus=context_menus,
        confirm_dialogs=[],
        message_dialogs=[],
        removed_recent_files=[],
        opened=[],
        revealed=[],
        enabled=[],
        drag_begins=[],
        drag_ends=[],
        drag_cancels=[],
        released_textures=[],
        dialog_path="",
        folder_dialog_path="",
        project_dirty=False,
    )

    def show_context_menu(items, x, y, on_action=None):
        context_menus.append(
            {"items": items, "position": (x, y), "on_action": on_action}
        )

    def begin_drag_payload(payload_type, data, label=""):
        token = len(state.drag_begins) + 1
        state.drag_begins.append((token, payload_type, data, label))
        return token

    lf_stub = ModuleType("lichtfeld")
    lf_stub.ui = SimpleNamespace(
        Panel=_Panel,
        PanelSpace=SimpleNamespace(
            FLOATING="FLOATING",
            LEFT_DOCK="LEFT_DOCK",
        ),
        PanelHeightMode=SimpleNamespace(FILL="FILL", CONTENT="CONTENT"),
        PanelOption=SimpleNamespace(DEFAULT_CLOSED="DEFAULT_CLOSED"),
        tr=lambda key: {
            "projects.dialog.remove_folder_message": 'Remove "{name}" with {count} projects?',
            "projects.status.scanning": "Scanning {name}: {folders} folders, {projects} projects found",
            "projects.action.stop_scan": "Stop scan",
            "projects.status.scan_stopped": "Scan stopped",
        }.get(key, key),
        get_current_language=lambda: "en",
        get_mouse_screen_pos=lambda: (120.0, 220.0),
        show_context_menu=show_context_menu,
        confirm_dialog=lambda title, message, buttons, callback=None, *extra: state.confirm_dialogs.append(
            (title, message, buttons, callback, *extra)
        ),
        message_dialog=lambda title, message, style=None: state.message_dialogs.append(
            (title, message, style)
        ),
        reveal_in_file_manager=lambda path: state.revealed.append(path) or True,
        open_project_file_dialog=lambda _start="": state.dialog_path,
        open_folder_dialog=lambda _title, _start="": state.folder_dialog_path,
        get_project_location=lambda: "/home/tester/.lichtfeld/projects",
        input_dialog=lambda *_args: None,
        set_panel_enabled=lambda panel_id, enabled: state.enabled.append(
            (panel_id, enabled)
        ),
        schedule_on_ui_thread=lambda callback: callback(),
        begin_drag_payload=begin_drag_payload,
        end_drag_payload=lambda token: state.drag_ends.append(token),
        cancel_drag_payload=lambda token: state.drag_cancels.append(token),
        release_rml_texture=lambda source: state.released_textures.append(source) or True,
    )
    lf_stub.log = SimpleNamespace(info=lambda _msg: None, warn=lambda _msg: None, error=lambda _msg: None)
    lf_stub.project_is_dirty = lambda: state.project_dirty
    lf_stub.project_has_path = lambda: False
    lf_stub.is_training_active = lambda: False
    lf_stub.project_open = (
        lambda path, discard_changes=False, stop_training=False, keep_asset_manager_open=False: state.opened.append(
            (path, discard_changes, stop_training, keep_asset_manager_open)
        )
    )
    lf_stub.project_remove_recent_file = lambda path: state.removed_recent_files.append(path)
    lf_stub.is_dataset_path = lambda _path: True
    lf_stub.read_checkpoint_header = lambda _path: object()
    lf_stub.read_checkpoint_params = lambda _path: object()
    lf_stub.load_file = lambda *_args, **_kwargs: None
    lf_stub.load_config_file = lambda *_args, **_kwargs: None
    lf_stub.shaders = SimpleNamespace(list=lambda: [])
    lf_stub.io = SimpleNamespace(inspect_project_details=lambda _path, **_kwargs: SimpleNamespace(chapters=[]))
    lf_stub._test_state = state
    monkeypatch.setitem(sys.modules, "lichtfeld", lf_stub)

@pytest.fixture
def panel_module(monkeypatch):
    source_python = Path(__file__).resolve().parents[2] / "src" / "python"
    if str(source_python) not in sys.path:
        sys.path.insert(0, str(source_python))
    for name in list(sys.modules):
        if name == "lfs_plugins" or name.startswith("lfs_plugins."):
            sys.modules.pop(name, None)
    _install_lf_stub(monkeypatch)
    module = import_module("lfs_plugins.asset_manager_panel")
    monkeypatch.setattr(
        module,
        "read_project_manager_preferences",
        lambda: {"defaultView": "remember", "rememberState": True},
    )
    monkeypatch.setattr(module, "read_project_manager_state", lambda: {})
    monkeypatch.setattr(module, "set_project_manager_state", lambda _value: None)
    yield module
    controller_module = sys.modules.get("lfs_plugins.gallery_controller")
    controller = getattr(controller_module, "_controller", None)
    if controller is not None:
        _stop_gallery_controller(controller)

def _stop_gallery_controller(controller):
    """Stop fixture-owned timers after the singleton's test lifetime."""
    controller._poll = lambda: None
    if controller._timer:
        controller._timer.cancel()
        controller._timer = None
    controller._subscribers.clear()


class _Handle:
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

class _BindingModel:
    def __init__(self):
        self.func_bindings = {}
        self.event_bindings = {}
        self.handle = _Handle()

    def bind(self, name, getter, setter=None):
        return None

    def bind_func(self, name, getter):
        self.func_bindings[name] = getter

    def bind_event(self, name, handler):
        self.event_bindings[name] = handler

    def bind_record_list(self, name):
        return None

    def get_handle(self):
        return self.handle

class _BindingContext:
    def __init__(self, model):
        self._model = model

    def create_data_model(self, _name):
        return self._model

class _Element:
    def __init__(self, attrs=None, parent=None):
        self.attrs = attrs or {}
        self._parent = parent
        self.children = []
        self.classes = set(str(self.attrs.get("class", "")).split())
        self.listeners = {}
        self.scroll_top = 0.0
        self.scroll_height = 900.0
        self.client_height = 300.0
        self.client_width = 800.0
        self.absolute_left = 0.0
        self.absolute_top = 0.0
        self.absolute_width = self.client_width
        self.absolute_height = 24.0
        self.properties = {}
        self.focused = False
        self.selection_range = None
        if parent is not None:
            parent.children.append(self)

    def get_attribute(self, name, default=""):
        return self.attrs.get(name, default)

    def has_attribute(self, name):
        return name in self.attrs

    def parent(self):
        return self._parent

    def add_event_listener(self, event, callback):
        self.listeners[event] = callback

    def query_selector_all(self, selectors):
        wanted = {
            selector.strip().removeprefix(".")
            for selector in selectors.split(",")
        }
        rows = []

        def visit(node):
            for child in node.children:
                if child.classes.intersection(wanted):
                    rows.append(child)
                visit(child)

        visit(self)
        return rows

    def set_class(self, name, enabled):
        if enabled:
            self.classes.add(name)
        else:
            self.classes.discard(name)

    def set_property(self, name, value):
        self.properties[name] = value

    def is_class_set(self, name):
        return name in self.classes

    def focus(self):
        self.focused = True

    def set_selection_range(self, start, end):
        self.selection_range = (start, end)
        return True

class _Event:
    def __init__(self, current_target=None, target=None, params=None, bool_params=None):
        self._current_target = current_target
        self._target = target or current_target
        self.params = params or {}
        self.bool_params = bool_params or {}
        self.stopped = False

    def current_target(self):
        return self._current_target

    def target(self):
        return self._target

    def get_parameter(self, name, default=""):
        return self.params.get(name, default)

    def get_bool_parameter(self, name, default=False):
        return self.bool_params.get(name, default)

    def stop_propagation(self):
        self.stopped = True

class _Document:
    def __init__(self, elements=None):
        self.elements = elements or {}
        self.listeners = {}

    def get_element_by_id(self, element_id):
        return self.elements.get(element_id)

    def add_event_listener(self, event, callback):
        self.listeners[event] = callback

_MIN_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082"
)

def _write_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_MIN_PNG)
    return path

def _project(project_id="11111111-1111-4111-8111-111111111111", **overrides):
    value = {
        "id": project_id,
        "project_uuid": project_id,
        "name": "Bicycle",
        "path": "/tmp/bicycle project.licht",
        "folder_id": "default",
        "file_uuid": "22222222-2222-4222-8222-222222222222",
        "commit_uuid": "33333333-3333-4333-8333-333333333333",
        "generation": 4,
        "created_at_unix_ns": 1_700_000_000_000_000_000,
        "saved_at_unix_ns": 1_710_000_000_000_000_000,
        "file_size_bytes": 4_206_437_268,
        "role": "MASTER",
        "open_state": "OPEN",
        "has_preview": True,
        "fallback_preview_path": "",
        "exists": True,
        "available": True,
        "status": "AVAILABLE",
        "error": "",
    }
    value.update(overrides)
    return value

def _index(assets=None, folders=None, **methods):
    payload = {"load_issues": []}
    payload.update(methods)
    return SimpleNamespace(
        assets=assets or {},
        folders=folders
        or {
            "default": {
                "id": "default",
                "name": "assets",
                "path": "/home/tester/.lichtfeld/assets",
            }
        },
        **payload,
    )

def _wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False

def _scan_result(**overrides):
    value = SimpleNamespace(
        discovered=0, added=0, already_cataloged=0, failed=0, cancelled=False
    )
    for key, item in overrides.items():
        setattr(value, key, item)
    return value

def test_panel_contract_polls_preference_and_remains_left_dock(panel_module, monkeypatch):
    panel_type = panel_module.AssetManagerPanel
    assert panel_type.update_policy == "dirty"
    assert panel_type.space == panel_module.lf.ui.PanelSpace.LEFT_DOCK
    assert panel_type.order == 20
    panel = panel_type()
    updates = []
    monkeypatch.setattr(panel, "_request_model_update", lambda: updates.append(True))
    panel.on_host_geometry_changed(1140, 900, 1.5)
    assert panel._host_geometry == (760, 600)
    assert panel._layout_signature is None
    assert updates == [True]
    panel.on_host_geometry_changed(1140.4, 900.4, 1.5)
    assert updates == [True]
    panel._layout_signature = ("stable",)
    panel.on_host_geometry_changed(1170, 900, 1.5)
    assert panel._layout_signature == ("stable",)
    assert updates == [True, True]

def test_thumbnail_decorator_embedded_fallback_and_none(panel_module, tmp_path):
    panel = panel_module.AssetManagerPanel()

    def format_asset(asset):
        row = panel._format_asset_for_ui(asset)
        decorator = row["thumbnail_decorator"]
        source = panel._thumbnail_source_from_decorator(decorator)
        if decorator == "none":
            assert source == ""
        else:
            assert decorator == f"image({source} cover center)"
            assert " " not in source
            assert source.startswith("preview://")
            assert "cover" not in source and "center" not in source
            assert panel._thumbnail_sources_by_asset[asset["id"]] == source
        return row

    fallback_image = _write_png(tmp_path / "dataset" / "frame 1.png")
    stat = fallback_image.stat()
    encoded_fallback = quote(str(fallback_image), safe="/:._-~")
    fallback_rev = quote(f"{stat.st_size}-{stat.st_mtime_ns}", safe="-._~")
    assert " " not in encoded_fallback
    expected_fallback = (
        "image(preview://kind=image&thumb=256"
        f"&rev={fallback_rev}&path={encoded_fallback} cover center)"
    )

    embedded = _project(
        path="/tmp/a folder/project & one.licht",
        preview_width=512,
        preview_height=384,
    )
    embedded_decorator = panel._thumbnail_decorator(embedded)
    encoded_project = quote(embedded["path"], safe="/:._-~")
    assert " " not in encoded_project
    assert embedded_decorator == (
        "image(preview://kind=licht&thumb=256"
        f"&rev={embedded['commit_uuid']}&w=512&h=384&path={encoded_project} cover center)"
    )
    assert embedded["path"] not in embedded_decorator
    assert "&w=512&h=384&" in embedded_decorator
    embedded_row = format_asset(embedded)
    assert embedded_row["shows_placeholder"] is False
    assert embedded_row["has_preview"] is True

    fallback_asset = _project(
        has_preview=False,
        fallback_preview_path=str(fallback_image),
        preview_width=320,
        preview_height=180,
    )
    expected_fallback_with_dimensions = expected_fallback.replace(
        "&path=", "&w=320&h=180&path="
    )
    fallback_decorator = panel._thumbnail_decorator(fallback_asset)
    assert fallback_decorator == expected_fallback_with_dimensions
    assert "kind=image" in fallback_decorator
    assert "kind=licht" not in fallback_decorator
    assert "frame 1.png" not in fallback_decorator
    fallback_row = format_asset(fallback_asset)
    assert fallback_row["shows_placeholder"] is False
    assert fallback_row["has_preview"] is False
    assert fallback_row["thumbnail_decorator"] == expected_fallback_with_dimensions

    none_asset = _project(has_preview=False)
    assert panel._thumbnail_decorator(none_asset) == "none"
    none_row = format_asset(none_asset)
    assert none_row["shows_placeholder"] is True
    assert none_row["has_preview"] is False

    missing_fallback = _project(
        has_preview=False,
        fallback_preview_path=str(tmp_path / "missing.png"),
    )
    assert panel._thumbnail_decorator(missing_fallback) == "none"

    both = _project(fallback_preview_path=str(fallback_image))
    assert "kind=licht" in panel._thumbnail_decorator(both)


def test_thumbnail_decorator_uses_dimensions_from_current_native_inspection(
    panel_module,
):
    panel = panel_module.AssetManagerPanel()
    asset = _project(preview_width=0, preview_height=0)
    panel._inspection_by_asset[asset["id"]] = {
        "card": SimpleNamespace(
            has_preview=True,
            preview_width=1600,
            preview_height=900,
            physical_file_size=asset["file_size_bytes"],
            saved_at_unix_ns=asset["saved_at_unix_ns"],
            commit_uuid=asset["commit_uuid"],
            project_uuid=asset["id"],
        )
    }

    row = panel._format_asset_for_ui(asset)

    assert "&w=1600&h=900&" in row["thumbnail_decorator"]


def test_fallback_thumbnail_source_is_tracked_and_released(panel_module, tmp_path):
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index()
    fallback_image = _write_png(tmp_path / "dataset" / "preview.png")
    asset = _project(has_preview=False, fallback_preview_path=str(fallback_image))

    first = panel._format_asset_for_ui(asset)["thumbnail_decorator"]
    first_source = panel._thumbnail_source_from_decorator(first)
    assert first.startswith("image(preview://kind=image")
    assert first.endswith(" cover center)")
    assert first_source.startswith("preview://kind=image")
    assert " cover center" not in first_source
    assert panel._thumbnail_sources_by_asset[asset["id"]] == first_source

    fallback_image.write_bytes(_MIN_PNG + b"\x00")
    second = panel._format_asset_for_ui(asset)["thumbnail_decorator"]
    second_source = panel._thumbnail_source_from_decorator(second)
    assert first != second
    assert panel._thumbnail_sources_by_asset[asset["id"]] == second_source
    assert panel_module.lf._test_state.released_textures == [first_source]

    asset["fallback_preview_path"] = ""
    none_row = panel._format_asset_for_ui(asset)
    assert none_row["thumbnail_decorator"] == "none"
    assert none_row["shows_placeholder"] is True
    assert asset["id"] not in panel._thumbnail_sources_by_asset
    assert panel_module.lf._test_state.released_textures == [first_source, second_source]

def test_asset_rows_use_custom_name_and_runtime_metadata(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={_project()["id"]: _project()})
    panel._selected_folder_id = "default"

    row = panel.get_filtered_assets()[0]

    assert row["display_name"] == "Bicycle"
    assert "display_subtitle" not in row
    assert row["status_label"] == "projects.status.available"
    assert row["saved_label"]
    assert row["thumbnail_decorator"].startswith("image(preview://kind=licht")


def test_asset_catalog_snapshot_is_reused_for_the_current_epoch(panel_module):
    project = _project()
    folders = {"default": {"id": "default", "name": "Projects"}}
    epoch = [7]

    class _Library:
        def __init__(self):
            self.calls = 0

        def snapshot(self):
            self.calls += 1
            return {"projects": {project["id"]: project}, "folders": folders, "epoch": epoch[0]}

    library = _Library()
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = SimpleNamespace(
        catalog_epoch=lambda: epoch[0],
        iter_project_ids=lambda: [project["id"]],
    )
    panel._library_service = library

    assert panel._asset_index_assets()[project["id"]]["id"] == project["id"]
    assert panel._asset_index_folders()["default"]["name"] == "Projects"
    panel._asset_index_assets()

    operation_asset = panel._asset_dict(project["id"])
    operation_asset["name"] = "Operation copy"
    assert panel._asset_index_assets()[project["id"]]["name"] == project["name"]

    assert library.calls == 1

    epoch[0] += 1
    panel._asset_index_assets()
    assert library.calls == 2


def test_filtered_rows_follow_in_place_gallery_update(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(catalog_epoch=lambda: 1)
    panel._active_filter = "gallery"
    first = panel._filtered_assets()
    assert first == []

    state = panel._gallery_state
    state["scenes"].append({"id": "remote", "title": "Remote", "status": "ready"})
    panel._gallery_changed(state)

    assert [asset["id"] for asset in panel._filtered_assets()] == ["remote:remote"]


def test_filtered_rows_invalidate_after_inspection_error(panel_module):
    asset = _project()
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={asset["id"]: asset}, catalog_epoch=lambda: 1)
    first = panel._filtered_assets()

    panel._on_inspection_result(asset["id"], "card", None, ValueError("unreadable"))

    assert panel._filtered_assets() is not first


def test_filtered_rows_invalidate_after_folder_records_change(panel_module):
    asset = _project()
    folder = {"id": "default", "name": "Old name"}
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(
        assets={asset["id"]: asset}, folders={"default": folder}, catalog_epoch=lambda: 1
    )
    panel._selected_folder_id = "default"
    first = panel._filtered_assets()

    folder["name"] = "New name"
    panel._handle = _Handle()
    panel._refresh_records(folders=True)

    assert panel._filtered_assets() is not first


def test_saved_catalog_is_prefetched_before_panel_mount(panel_module, monkeypatch, tmp_path):
    project = _project()
    preview = {"projects": {project["id"]: project}, "folders": {}}
    monkeypatch.setattr(panel_module.lf.ui, "get_panel_object", lambda _id: None, raising=False)
    monkeypatch.setattr(panel_module, "resolve_asset_manager_storage_path", lambda: tmp_path)
    monkeypatch.setattr(panel_module, "read_catalog_preview", lambda _path: preview)

    class InlineThread:
        def __init__(self, target, **_kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(panel_module.threading, "Thread", InlineThread)
    panel = panel_module.AssetManagerPanel()

    assert panel._asset_index_assets()[project["id"]]["name"] == project["name"]
    assert panel._asset_index is None


def test_cached_catalog_preview_uses_persisted_card_metadata(panel_module, tmp_path):
    from lfs_plugins.asset_index import read_catalog_preview, SCHEMA_VERSION

    project_id = str(uuid.uuid4())
    library = tmp_path / "library.json"
    library.write_text(json.dumps({
        "schema_version": SCHEMA_VERSION,
        "folders": {"local": {"path": str(tmp_path / "local")}},
        "projects": {project_id: {
            "path": str(tmp_path / "local" / "sample.licht"),
            "folder_id": "local", "name": "Saved title", "name_origin": "user",
            "has_preview": True, "preview_width": 230, "preview_height": 256,
            "file_size_bytes": 3000, "status": "AVAILABLE",
        }},
    }))

    preview = read_catalog_preview(library)
    card = preview["projects"][project_id]
    assert card["name"] == "Saved title"
    assert card["has_preview"] is True
    assert card["preview_width"] == 230
    assert preview["folders"]["local"]["name"] == "local"


def test_locale_width_texts_are_collected_without_ui_calls(panel_module, tmp_path):
    (tmp_path / "en.json").write_text(json.dumps({
        "projects": {
            "gallery": {"state": {"ready": "Ready {percent}%", "other": "Needs {name}"}},
            "property": {"size": "Size"},
        },
    }))

    gallery, labels = panel_module._load_locale_measure_texts(tmp_path)

    assert gallery == ["Ready 100%"]
    assert labels == ["Size"]


def test_inspected_card_title_is_saved_for_the_next_panel_session(panel_module, tmp_path):
    from lfs_plugins.asset_index import AssetIndex, Project, read_catalog_preview

    library = tmp_path / "library.json"
    index = AssetIndex(library_path=library, default_folder_path=tmp_path / "projects")
    assert index.load()
    project_id = str(uuid.uuid4())
    index._projects[project_id] = Project(
        project_uuid=project_id,
        name="sample",
        path=str(tmp_path / "projects" / "sample.licht"),
        folder_id="default",
    )

    assert index.cache_display_names({project_id: "Saved card title"})
    first_epoch = index.catalog_epoch()
    assert index.cache_display_names({project_id: "Saved card title"})

    assert index.catalog_epoch() == first_epoch
    assert read_catalog_preview(library)["projects"][project_id]["display_name"] == "Saved card title"


def test_inspection_result_refresh_is_batched_on_ui_turn(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    refreshed = []
    monkeypatch.setattr(panel_module.lf.ui, "schedule", lambda callback: None, raising=False)
    monkeypatch.setattr(panel, "_refresh_records", lambda **kwargs: refreshed.append(kwargs))

    panel._schedule_visible_records_refresh()
    panel._schedule_visible_records_refresh()

    assert panel._asset_window_refresh_pending is True
    assert refreshed == []


def test_filtered_rows_are_reused_until_catalog_or_filter_changes(panel_module, monkeypatch):
    first = _project(name="First")
    second = _project(project_id="22222222-2222-4222-8222-222222222222", name="Second")
    epoch = [1]
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={first["id"]: first, second["id"]: second})
    panel._asset_index.catalog_epoch = lambda: epoch[0]
    original = panel._asset_index_assets
    reads = []

    def counted():
        reads.append(True)
        return original()

    monkeypatch.setattr(panel, "_asset_index_assets", counted)
    assert len(panel._filtered_assets()) == 2
    first_read_count = len(reads)
    panel._asset_window_client_width = 500.0
    assert len(panel._filtered_assets()) == 2
    panel._asset_window_client_width = 540.0
    assert len(panel._filtered_assets()) == 2
    assert len(reads) == first_read_count

    panel._search_query = "First"
    assert [row["name"] for row in panel._filtered_assets()] == ["First"]
    search_read_count = len(reads)
    assert search_read_count > first_read_count
    panel._search_query = ""
    panel._active_filter = "missing"
    assert panel._filtered_assets() == []
    filter_read_count = len(reads)
    assert filter_read_count > search_read_count
    panel._active_filter = "all"
    epoch[0] += 1
    assert len(panel._filtered_assets()) == 2
    assert len(reads) > filter_read_count


def test_thumbnail_cleanup_reads_detached_catalog_without_index_lock(panel_module):
    project = _project()
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = SimpleNamespace(
        catalog_epoch=lambda: 1,
        iter_project_ids=lambda: (_ for _ in ()).throw(AssertionError("locked index read")),
    )
    panel._library_service = SimpleNamespace(snapshot=lambda: {
        "projects": {project["id"]: project}, "folders": {}, "epoch": 1,
    })

    panel._release_obsolete_thumbnail_sources()


def test_gallery_window_only_keeps_one_row_near_the_viewport(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._view_mode = "gallery"
    panel._layout_class = "narrow"
    panel._asset_window_client_width = 500.0
    panel._asset_window_client_height = 400.0
    panel._asset_window_scroll_top = 0.0
    columns, _slot_width, row_height = panel._gallery_window_metrics(500.0)
    assets = [{"id": str(i)} for i in range(150)]

    window = panel._window_assets(assets)

    visible_rows = math.ceil(400.0 / row_height)
    assert len(window) <= columns * (visible_rows + 2)


def test_project_card_name_uses_project_filename_not_assets_parent(panel_module):
    asset = _project(
        name="project",
        name_origin="stem",
        path="/work/garden/assets/project.licht",
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={asset["id"]: asset})

    row = panel.get_filtered_assets()[0]

    assert row["display_name"] == "project"


def test_inspected_native_title_overrides_filename_name(panel_module):
    asset = _project(
        name="project",
        name_origin="stem",
        path="/work/garden/assets/project.licht",
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={asset["id"]: asset})
    panel._inspection_by_asset[asset["id"]] = {
        "details": SimpleNamespace(card=SimpleNamespace(title="Inspected title"))
    }

    row = panel.get_filtered_assets()[0]

    assert row["display_name"] == "Inspected title"


def test_dom_right_click_uses_shared_app_context_menu(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    asset = _project()
    panel._asset_index = _index(
        assets={asset["id"]: asset},
        folders={
            "default": {"id": "default", "name": "assets", "path": "/tmp"},
            "archive": {"id": "archive", "name": "Archive", "path": "/archive"},
        },
    )
    shell = _Element()
    row = _Element(
        {"class": "asset-list-row", "data-asset-id": asset["id"], "data-asset-action": "select"},
        shell,
    )
    event = _Event(shell, row, params={"button": "1"})

    panel._on_asset_manager_mousedown(event)

    menu = panel_module.lf._test_state.context_menus[-1]
    assert menu["position"] == (120.0, 220.0)
    assert [item["action"] for item in menu["items"]] == [
        "load",
        "project:rename",
        "inspector",
        "show_in_folder",
        "remove",
        "trash",
        "gallery:publish",
    ]
    assert event.stopped is True

@pytest.mark.parametrize("status", ["AVAILABLE", "MISSING", "IDENTITY_MISMATCH", "UNREADABLE", "UNSUPPORTED_NEWER", "REPAIR_ONLY"])
@pytest.mark.parametrize("has_details", [False, True])
def test_context_menu_opens_inspector_for_local_project(panel_module, status, has_details):
    panel = panel_module.AssetManagerPanel()
    panel._panel_mounted = False
    panel._handle = _Handle()
    asset = _project(status=status, exists=status != "MISSING", available=status == "AVAILABLE")
    other = _project(id="other", project_uuid="other")
    panel._asset_index = _index(assets={asset["id"]: asset, "other": other})
    if has_details:
        panel._inspection_by_asset[asset["id"]] = {"details": object()}
    panel._select_asset_id("other")
    panel._inspector_expanded = True
    panel._operations_expanded = False
    panel.open_project_operation = lambda *_args: pytest.fail("Inspector must not open a project operation")

    assert panel._show_asset_context_menu(asset["id"]) is True
    menu = panel_module.lf._test_state.context_menus[-1]
    item = next(item for item in menu["items"] if item["action"] == "inspector")
    assert item["label"] == "projects.inspector.title"
    actions = [entry["action"] for entry in menu["items"]]
    assert "project:contents" not in actions
    assert actions.count("inspector") == 1
    expected_prefix = (
        [
            "load",
            "project:rename",
            *( ["project:update_thumbnail"] if has_details else [] ),
            "inspector",
        ]
        if status == "AVAILABLE"
        else ["inspector"]
    )
    assert actions[:len(expected_prefix)] == expected_prefix
    assert ("project:rename" in actions) == (status == "AVAILABLE")
    assert not menu["items"][0].get("separator_before", False)
    assert not item.get("separator_before", False)
    assert next(item for item in menu["items"] if item["action"] == "show_in_folder")["separator_before"] is True
    group_three = next(
        (item for item in menu["items"] if item["action"] == "project:export_as"),
        next(
            (item for item in menu["items"] if item["action"].startswith("gallery:")),
            None,
        ),
    )
    if group_three is not None:
        assert group_three["separator_before"] is True
    menu["on_action"](item["action"])

    assert panel._selected_asset_ids == {asset["id"]}
    assert panel._selection_type == "asset"
    assert panel.get_selected_asset_id() == asset["id"]
    assert panel._inspector_expanded is True
    assert panel._operations_expanded is True
    assert "inspector_expanded" in panel._handle.dirty_fields
    menu["on_action"](item["action"])
    assert panel._inspector_expanded is True


def test_gallery_more_button_uses_same_shared_menu(panel_module):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    panel._asset_index = _index(assets={asset["id"]: asset})
    shell = _Element()
    button = _Element(
        {"data-asset-id": asset["id"], "data-asset-action": "menu"}, shell
    )
    event = _Event(shell, button)

    panel._on_asset_manager_click(event)

    assert len(panel_module.lf._test_state.context_menus) == 1
    assert event.stopped is True


def test_list_view_exposes_the_same_more_menu_affordance(panel_module):
    import xml.etree.ElementTree as ET

    resources = Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources"
    root = ET.fromstring((resources / "asset_manager.rml").read_text())
    row = root.find('.//div[@class="asset-list-row"]')
    assert row is not None
    button = row.find('.//button[@data-asset-action="menu"]')
    assert button is not None
    assert button.get("data-attr-data-asset-id") == "asset.id"
    children = list(row)
    assert children.index(button) == next(
        index for index, child in enumerate(children)
        if "asset-col-gallery" in child.get("class", "")
    ) + 1

    rcss = (resources / "asset_manager.rcss").read_text()
    assert ".asset-list-menu-spacer { flex: 0 0 32dp; width: 32dp; min-width: 32dp;" in rcss
    menu_rule = rcss.split(".asset-list-menu {", 1)[1].split("}", 1)[0]
    assert "flex: 0 0 24dp;" in menu_rule
    assert "visibility: visible;" in menu_rule


@pytest.mark.parametrize("filename", ("asset_manager.rml", "gallery_file_panel.rml"))
def test_projects_flex_elements_wrap_text_labels(filename):
    import xml.etree.ElementTree as ET

    resources = Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources"
    root = ET.fromstring((resources / filename).read_text())
    flex_classes = {
        "asset-button", "contents-action", "inspector-multi", "gallery-file-content",
        "gallery-file-fields", "gallery-file-actions", "gallery-conflict",
        "gallery-replacement", "gallery-choice-row", "gallery-choice-description",
        "gallery-segmented", "gallery-cover-option", "setting-row",
    }
    flex_elements = [
        element for element in root.iter()
        if flex_classes.intersection(element.get("class", "").split())
    ]
    flex_elements.extend(root.findall('.//div[@class="inspector-actions"]/button'))
    assert [
        (element.tag, element.get("data-event-click"), element.text.strip())
        for element in flex_elements if element.text and element.text.strip()
    ] == []


def test_real_folder_menu_reveals_or_removes_mapping(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(
        folders={"projects": {"id": "projects", "name": "Projects", "path": "/tmp/projects"}}
    )
    calls = []
    monkeypatch.setattr(
        panel,
        "on_delete_folder",
        lambda _handle, _event, args: calls.append(tuple(args)),
    )

    assert panel._show_folder_context_menu("projects") is True
    menu = panel_module.lf._test_state.context_menus[-1]
    assert [item["action"] for item in menu["items"]] == [
        "show",
        "rescan",
        "remove",
    ]
    menu["on_action"]("show")
    assert panel_module.lf._test_state.revealed == ["/tmp/projects"]
    menu["on_action"]("remove")
    assert calls == [("projects",)]

@pytest.mark.parametrize("last_error", ["", "Previous catalog operation failed"])
def test_open_project_verifies_then_uses_project_lifecycle(panel_module, last_error):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    project = SimpleNamespace(to_dict=lambda: asset)
    panel._handle = _Handle()
    panel._asset_index = _index(
        assets={asset["id"]: asset},
        verify_asset=lambda project_id: project if project_id == asset["id"] else None,
        last_error=last_error,
    )

    panel._load_asset(asset["id"])

    assert _wait_until(lambda: bool(panel_module.lf._test_state.opened))
    assert panel_module.lf._test_state.opened == [
        (asset["path"], True, False, True)
    ]
    assert panel.get_selected_asset_id() == asset["id"]

def test_open_project_returns_while_verification_is_blocked(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    entered, release, returned = threading.Event(), threading.Event(), threading.Event()
    scheduled = []
    monkeypatch.setattr(panel_module.lf.ui, "schedule_on_ui_thread", scheduled.append)

    def verify(_asset_id):
        entered.set()
        assert release.wait(5)
        return SimpleNamespace(to_dict=lambda: asset)

    panel._asset_index = _index(assets={asset["id"]: asset}, verify_asset=verify)
    panel._folder_scan_cancel = threading.Event()
    panel._catalog_verify_cancel = threading.Event()
    panel._folder_scan_rerun_pending = True

    def open_on_ui():
        panel._load_asset(asset["id"])
        returned.set()

    caller = threading.Thread(target=open_on_ui)
    caller.start()
    try:
        assert entered.wait(2)
        assert returned.wait(1), "Project opening blocked the UI on catalog verification"
        assert panel._folder_scan_cancel.is_set()
        assert panel._catalog_verify_cancel.is_set()
        assert not panel._folder_scan_rerun_pending
        assert panel_module.lf._test_state.opened == []
    finally:
        release.set()
        caller.join(5)
    assert _wait_until(lambda: bool(scheduled))
    for callback in scheduled:
        callback()
    assert panel_module.lf._test_state.opened == [(asset["path"], True, False, True)]

@pytest.mark.parametrize("active_worker", ["_folder_scan_active", "_catalog_verify_active"])
def test_project_save_poll_defers_catalog_access_during_scan(panel_module, active_worker):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    project = SimpleNamespace(id=asset["id"])
    accesses = []

    def find(_path):
        assert not getattr(panel, active_worker), "UI poll waited on the busy catalog"
        accesses.append("find")
        return project

    panel._asset_index = _index(
        assets={asset["id"]: asset}, find_asset_by_path=find,
        verify_asset=lambda _id: accesses.append("verify") or project,
    )
    panel_module.lf.project_poll_write = lambda: {
        "path": asset["path"], "generation": asset["generation"] + 1, "running": False,
    }
    setattr(panel, active_worker, True)
    assert panel._refresh_after_project_write() is False
    assert accesses == []
    setattr(panel, active_worker, False)
    assert panel._refresh_after_project_write() is True
    assert accesses == ["find", "verify"]

@pytest.mark.parametrize("invalidate", ["new_request", "unmount"])
def test_open_project_ignores_stale_verification(panel_module, monkeypatch, invalidate):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    scheduled = []
    monkeypatch.setattr(panel_module.lf.ui, "schedule_on_ui_thread", scheduled.append)
    panel._asset_index = _index(
        assets={asset["id"]: asset},
        verify_asset=lambda _id: SimpleNamespace(to_dict=lambda: asset),
    )
    panel._load_asset(asset["id"])
    assert _wait_until(lambda: len(scheduled) == 1)
    if invalidate == "unmount":
        panel.on_unmount(None)
    else:
        panel._load_asset(asset["id"])
        assert _wait_until(lambda: len(scheduled) == 2)
    scheduled[0]()
    assert panel_module.lf._test_state.opened == []
    if invalidate == "new_request":
        scheduled[1]()
        assert panel_module.lf._test_state.opened == [(asset["path"], True, False, True)]

@pytest.mark.parametrize("result", ["missing", "unavailable", "error"])
def test_open_project_rejects_failed_verification(panel_module, monkeypatch, result):
    panel = panel_module.AssetManagerPanel()
    asset = _project(available=False, exists=False, status="MISSING")
    scheduled, refreshed = [], []
    monkeypatch.setattr(panel_module.lf.ui, "schedule_on_ui_thread", scheduled.append)
    panel.refresh_catalog = lambda **kwargs: refreshed.append(kwargs)

    def verify(_id):
        if result == "error":
            raise OSError("Cannot read project")
        return None if result == "missing" else SimpleNamespace(to_dict=lambda: asset)

    panel._asset_index = _index(assets={asset["id"]: asset}, verify_asset=verify)
    panel._load_asset(asset["id"])
    assert _wait_until(lambda: bool(scheduled))
    scheduled[0]()
    assert panel_module.lf._test_state.opened == []
    assert bool(refreshed) == (result == "unavailable")
    if result == "error":
        assert panel._catalog_notice == "Cannot read project"

def test_gallery_overlay_has_no_projects_details_button(panel_module):
    from lfs_plugins.gallery_transfer_overlay import GalleryTransferOverlay
    overlay = GalleryTransferOverlay()
    model = _BindingModel()
    overlay.bind_model(model)
    try:
        rml = (Path(__file__).resolve().parents[2] / 'src/visualizer/gui/rmlui/resources/viewport_overlay.rml').read_text()
        assert "gallery_transfer_action('details')" not in rml
        assert 'gallery_transfer_details_label' not in model.func_bindings
    finally:
        overlay.reset()


def test_gallery_overlay_stays_visible_when_projects_opens(panel_module, monkeypatch):
    from lfs_plugins.gallery_transfer_overlay import GalleryTransferOverlay
    from lfs_plugins.ui import RuntimeState

    monkeypatch.setattr(panel_module.lf.ui, 'is_panel_enabled', lambda _name: True, raising=False)
    monkeypatch.setattr(RuntimeState.gallery_transfers, 'value', {
        'identity': 'account', 'rows': [{'id': 'transfer', 'status': 'running'}]
    })
    overlay = GalleryTransferOverlay()
    model = _BindingModel()
    overlay.bind_model(model)
    try:
        assert overlay.update()
        assert model.func_bindings['gallery_transfer_visible']()
        assert model.handle.records['gallery_transfer_rows'][0]['id'] == 'transfer'
    finally:
        overlay.reset()


def test_gallery_overlay_show_with_projects_open(panel_module, monkeypatch):
    from lfs_plugins.gallery_transfer_overlay import GalleryTransferOverlay

    monkeypatch.setattr(panel_module.lf.ui, 'is_panel_enabled', lambda _name: True, raising=False)
    redraws = []
    monkeypatch.setattr(panel_module.lf.ui, 'request_redraw', lambda: redraws.append(True), raising=False)
    overlay = GalleryTransferOverlay()
    overlay._handle = _Handle()
    overlay._collapsed = True

    overlay.show()

    assert overlay._visible and not overlay._collapsed
    assert overlay._handle.dirty_fields == ['__all__']
    assert redraws == [True]
    assert panel_module.lf._test_state.enabled == []

    overlay._action(None, None, ['toggle'])
    assert overlay._collapsed and overlay._visible
    overlay._action(None, None, ['close'])
    assert not overlay._visible
    overlay.show()
    assert overlay._visible and not overlay._collapsed


def test_gallery_journal_recovery_event_opens_recovery_folder(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    calls, events = [], {}
    monkeypatch.setattr(panel, '_controller', lambda: SimpleNamespace(command=calls.append))
    model = _BindingModel()
    model.bind_event = lambda name, handler: events.__setitem__(name, handler)
    panel.on_bind_model(_BindingContext(model))
    events['transfer_open_recovery'](None, None, ['journal'])
    assert calls == ['show_recovery_folder']


def test_open_project_confirms_before_discarding_unsaved_changes(panel_module):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    panel._handle = _Handle()
    panel._asset_index = _index(
        assets={asset["id"]: asset},
        verify_asset=lambda _project_id: SimpleNamespace(
            to_dict=lambda: asset
        ),
    )
    state = panel_module.lf._test_state
    state.project_dirty = True

    panel._load_asset(asset["id"])

    assert _wait_until(lambda: bool(state.confirm_dialogs))
    assert state.opened == []
    assert len(state.confirm_dialogs) == 1
    title, _message, buttons, callback = state.confirm_dialogs[0]
    assert title == "menu.file.open_project"
    assert buttons == [
        "menu.file.save_project_as",
        "unsaved_work.continue_without_saving",
        "common.cancel",
    ]

    callback("common.cancel")
    assert state.opened == []

    callback("unsaved_work.continue_without_saving")
    assert state.opened == [(asset["path"], True, False, True)]

def test_import_registers_only_selected_licht_project(panel_module):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    calls = []
    panel_module.lf._test_state.dialog_path = asset["path"]
    panel._selected_folder_id = "default"
    panel._asset_index = _index(
        register_licht_asset=lambda path, folder_id=None, pin=False: (
            calls.append((path, folder_id, pin)) or SimpleNamespace(id=asset["id"]),
            True,
        ),

    )
    panel.refresh_catalog = lambda **_kwargs: None

    panel.on_import_project()

    assert calls == [(asset["path"], None, True)]
    assert panel.get_selected_asset_id() == asset["id"]


def test_add_folder_uses_real_directory_picker(panel_module):
    panel = panel_module.AssetManagerPanel()
    selected = "/tmp/assets"
    panel_module.lf._test_state.folder_dialog_path = selected
    calls = []
    panel._asset_index = _index(
        add_folder=lambda path, recursive=None: calls.append((path, recursive))
        or SimpleNamespace(id="selected-folder"),

    )
    panel.refresh_catalog = lambda **_kwargs: None
    panel._scan_asset_folders = lambda **_kwargs: None

    panel.on_add_folder()

    assert len(panel_module.lf._test_state.confirm_dialogs) == 1
    panel_module.lf._test_state.confirm_dialogs[-1][3]("projects.action.include_subfolders")
    assert calls == [(selected, True)]
    assert panel._selected_folder_id == "selected-folder"

def test_folder_counts_match_search_results(panel_module):
    first = _project(name="Bicycle")
    second = _project(
        "44444444-4444-4444-8444-444444444444",
        name="Garden",
        path="/tmp/garden.licht",
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={first["id"]: first, second["id"]: second})
    panel._selected_folder_id = "default"
    panel._search_query = "garden"

    assert len(panel.get_filtered_assets()) == 1
    assert panel.get_folder_list()[0]["project_count"] == 1

def test_search_matches_project_display_title(panel_module):
    asset = _project(name="Original file name", display_name="Local Revision Test")
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={asset["id"]: asset})

    for query in ("Local Revision Test", "Revision", "Original file name", "bicycle project.licht"):
        panel._search_query = query
        assert [row["id"] for row in panel.get_filtered_assets()] == [asset["id"]]

def test_search_matches_path_and_type(panel_module):
    asset = _project(type="capture")
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={asset["id"]: asset})

    for query in ("bicycle project.licht", "capture", "licht project"):
        panel._search_query = query
        assert [row["id"] for row in panel.get_filtered_assets()] == [asset["id"]]

def test_project_filters_use_catalog_inspection_for_unselected_projects(panel_module):
    checkpoint = _project(
        name="project-a",
        path="project-a.licht",
        inspection={"has_checkpoint": True, "has_dataset": True},
    )
    empty = _project(
        "44444444-4444-4444-8444-444444444444",
        name="project-b",
        path="project-b.licht",
        inspection={"has_checkpoint": False, "has_dataset": False},
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={checkpoint["id"]: checkpoint, empty["id"]: empty})

    for active in ("checkpoint", "dataset"):
        panel._active_filter = active
        assert [row["id"] for row in panel.get_filtered_assets()] == [checkpoint["id"]]


def test_filter_menu_names_the_all_option_as_a_clear_action(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._active_filter = "missing"

    panel.open_filter_menu()

    menu = panel_module.lf._test_state.context_menus[-1]
    assert menu["items"][0] == {"label": "projects.filter.clear", "action": "all"}
    menu["on_action"]("all")
    assert panel._active_filter == "all"

    assert panel.get_filter_label() == "projects.filter.clear"

    resources = Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources"
    rml = (resources / "asset_manager.rml").read_text()
    assert '<select id="asset-filter-select" data-value="active_filter"' in rml
    assert '<option value="local">@tr:projects.filter.local</option>' in rml


def test_filter_summary_explains_empty_results_with_scope_count_and_filter(panel_module, monkeypatch):
    panel, _local, _remote = _gallery_fixture(panel_module)
    panel._selected_folder_id = "default"
    panel._active_filter = "missing"
    translations = {
        "projects.status.showing_filtered_projects.one": "Showing {count}/{total} project",
        "projects.status.showing_filtered_projects.other": "Showing {count}/{total} projects",
    }
    monkeypatch.setattr(panel_module.lf.ui, "tr", lambda key: translations.get(key, key))

    panel._filtered_assets()

    assert panel.get_asset_results_summary() == "Showing 0/1 project"


def test_filtered_results_plural_uses_total_count(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    panel._active_filter = "local"
    panel._last_asset_match_count = 1
    panel._last_asset_scope_count = 5
    translations = {
        "projects.status.showing_filtered_projects.one": "Showing {count}/{total} project",
        "projects.status.showing_filtered_projects.other": "Showing {count}/{total} projects",
        "projects.status.showing_filtered_projects.few": "Pokazano {count}/{total} projekty",
    }
    monkeypatch.setattr(panel_module.lf.ui, "tr", lambda key: translations.get(key, key))

    assert panel.get_asset_results_summary() == "Showing 1/5 projects"

    monkeypatch.setattr(panel_module.lf.ui, "get_current_language", lambda: "pl")
    panel._last_asset_scope_count = 3
    assert panel.get_asset_results_summary() == "Pokazano 1/3 projekty"


def test_all_assets_navigation_and_folder_scopes_filter_catalog(panel_module):
    first = _project(name="Bicycle")
    second = _project(
        "44444444-4444-4444-8444-444444444444",
        name="Garden",
        path="/tmp/garden.licht",
        folder_id="archive",
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(
        assets={first["id"]: first, second["id"]: second},
        folders={
            "default": {"id": "default", "name": "Default", "path": "/tmp/default"},
            "archive": {"id": "archive", "name": "Archive", "path": "/tmp/archive"},
        },
    )

    assert panel._selected_folder_id == panel_module.SCOPE_ALL
    assert [row["id"] for row in panel.get_filtered_assets()] == [first["id"], second["id"]]
    assert panel._select_folder_id("archive") is True
    assert [row["id"] for row in panel.get_filtered_assets()] == [second["id"]]

    folders = panel.get_folder_list()
    assert {row["id"] for row in folders} == {"default", "archive"}
    assert all(row["can_manage"] for row in folders)
    assert panel.get_all_assets_count() == 2

def test_scope_dropdown_has_all_projects_and_watched_folders(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(folders={
        "other": {"id": "other", "name": "Other", "path": "/tmp/other"},
        "default": {"id": "default", "name": "Projects", "path": "/tmp/projects"},
    })
    assert [row["id"] for row in panel.get_folder_list()] == ["default", "other"]
    assert panel._select_folder_id("other")
    rml = (Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources/asset_manager.rml").read_text()
    assert '<select id="asset-scope-select" data-value="selected_folder_id"' in rml
    assert '<option data-for="folder : folders" data-attr-value="folder.id">{{folder.scope_name}}</option>' in rml
    assert 'id="asset-sidebar"' not in rml


def test_scope_and_filter_select_bindings_combine(panel_module):
    panel = panel_module.AssetManagerPanel()
    first = _project(name="First", folder_id="default")
    second = _project(project_id="22222222-2222-4222-8222-222222222222", name="Second", folder_id="other")
    panel._asset_index = _index(
        assets={first["id"]: first, second["id"]: second},
        folders={"default": {"name": "Projects"}, "other": {"name": "Other"}},
    )
    bindings = {}
    model = _BindingModel()
    model.bind = lambda name, getter, setter=None: bindings.__setitem__(name, (getter, setter))
    panel.on_bind_model(_BindingContext(model))
    bindings["selected_folder_id"][1]("other")
    bindings["active_filter"][1]("missing")
    assert bindings["selected_folder_id"][0]() == "other"
    assert bindings["active_filter"][0]() == "missing"
    assert panel._filtered_assets() == []
    bindings["active_filter"][1]("all")
    assert [row["id"] for row in panel._filtered_assets()] == [second["id"]]


def test_drag_targets_remain_available_without_sidebar(panel_module):
    panel, local, _remote = _gallery_fixture(panel_module)
    shell = _Element()
    folder_target = _Element({"data-gallery-drop-target": "default"}, shell)
    panel._gallery_drag = (local["id"], "account")
    assert panel._gallery_drop_target(_Event(shell, _Element({"data-gallery-drop-target": "__gallery__"}, shell))) is None
    panel._gallery_drag = ("remote:remote-only", "account")
    assert panel._gallery_drop_target(_Event(shell, folder_target)) is folder_target

def test_recent_scope_and_shift_click_select_a_range(panel_module):
    assets = {
        str(index): _project(id=str(index), project_uuid=str(index), name=f"Project {index}")
        for index in range(3)
    }
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets=assets)

    assert panel._select_folder_id(panel_module.SCOPE_RECENT) is True
    assert panel._select_folder_id(panel_module.SCOPE_ALL) is True
    assert panel._select_asset_id("0") is True
    shell = _Element()
    row = _Element({"data-asset-id": "2", "data-asset-action": "select"}, shell)
    panel._on_asset_manager_click(
        _Event(shell, row, bool_params={"shift_key": True})
    )

    assert panel._selected_asset_ids == {"0", "1", "2"}


def test_recent_scope_includes_projects_outside_the_asset_index(panel_module):
    indexed = _project(
        "44444444-4444-4444-8444-444444444444",
        path="/watched/indexed.licht",
        name="Indexed",
    )
    recent_paths = ["/outside/recent.licht", indexed["path"]]
    panel_module.lf.project_recent_files = lambda: list(recent_paths)
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={indexed["id"]: indexed})
    panel._selected_folder_id = panel_module.SCOPE_RECENT

    rows = panel._filtered_assets()

    assert [row["path"] for row in rows] == recent_paths
    assert rows[0]["recent_only"] is True
    assert rows[0]["id"].startswith("recent:")
    assert rows[1]["id"] == indexed["id"]
    formatted = panel._format_asset_for_ui(rows[0])
    assert formatted["display_name"] == "recent"
    assert formatted["can_load"] is False
    assert rows[0]["id"] not in panel._all_display_assets()

    panel._selected_folder_id = panel_module.SCOPE_ATTENTION
    assert panel._filtered_assets() == []


@pytest.mark.parametrize("signed_in", [False, True], ids=["disconnected", "connected"])
def test_recent_only_project_has_no_gallery_inspector_action(
    panel_module, monkeypatch, tmp_path, signed_in
):
    project_path = tmp_path / "external.licht"
    project_path.write_bytes(b"project")
    monkeypatch.setattr(
        panel_module.lf, "project_recent_files", lambda: [str(project_path)], raising=False
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index()
    panel._selected_folder_id = panel_module.SCOPE_RECENT
    panel._gallery_state = {
        "identity": ("account", "owner") if signed_in else None,
        "signed_in": signed_in,
        "connected": signed_in,
        "checkedAt": 1 if signed_in else 0,
        "links": {},
        "scenes": [],
        "jobs": [],
    }
    recent = panel._filtered_assets()[0]
    assert recent["recent_only"] is True
    assert panel._select_asset_id(recent["id"])

    model = _BindingModel()
    panel.on_bind_model(_BindingContext(model))
    assert model.func_bindings["inspector_has_gallery_action"]() is False
    assert model.func_bindings["inspector_gallery_action_label"]() == ""
    assert model.func_bindings["inspector_gallery_action_enabled"]() is False
    assert panel._gallery_badge(recent)["gallery_has_action"] is False
    assert panel._selected_gallery_action() == ""

    controller_calls = []
    panel._controller = lambda: controller_calls.append(True) or SimpleNamespace(
        _failure_notice=""
    )
    monkeypatch.setattr(panel, "_open_gallery_review", lambda *_args: None)
    panel._gallery_command("primary")
    assert controller_calls == []


def test_recent_only_project_uses_inspected_identity_for_gallery_state(
    panel_module, monkeypatch, tmp_path
):
    project_path = tmp_path / "external.licht"
    project_path.write_bytes(b"project")
    monkeypatch.setattr(
        panel_module.lf, "project_recent_files", lambda: [str(project_path)], raising=False
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index()
    panel._selected_folder_id = panel_module.SCOPE_RECENT
    recent = panel._filtered_assets()[0]
    panel._inspection_by_asset[recent["id"]] = {
        "card": SimpleNamespace(
            project_uuid="native-project", commit_uuid="local-commit",
            has_preview=False, physical_file_size=7, saved_at_unix_ns=1,
        )
    }
    scene = {
        "id": "scene-id", "originProjectUuid": "native-project",
        "status": "ready", "contentRevision": "remote-commit",
    }
    panel._gallery_state = {
        "signed_in": True, "connected": True, "checkedAt": 1,
        "links": {"native-project": {
            "sceneId": "scene-id", "uploadFormat": "sog",
            "exchangedAt": time.time(),
        }},
        "scenes": [scene], "jobs": [],
    }
    scene["contentLength"] = 2048
    monkeypatch.setattr(
        panel_module.lf.ui,
        "tr",
        lambda key: {
            "projects.gallery.info.published_relative": "Published as {format} · {size} · {time}",
            "projects.gallery.time.just_now": "just now",
            "projects.unit.kb": "KB",
        }.get(key, key),
    )
    assert panel._select_asset_id(recent["id"])

    formatted = panel._format_asset_for_ui(recent)

    assert formatted["native_project_uuid"] == "native-project"
    assert panel._gallery_project_id(formatted) == "native-project"
    assert panel._gallery_scene(formatted) is scene
    assert panel._has_gallery_link() is True
    assert panel._gallery_published_summary() == "Published as SOG · 2.0 KB · just now"
    assert panel._selected_gallery_action() == ""


def test_recent_only_project_uses_native_inspection_without_joining_library(
    panel_module, monkeypatch, tmp_path
):
    project_path = tmp_path / "external.licht"
    project_path.write_bytes(b"project")
    monkeypatch.setattr(
        panel_module.lf, "project_recent_files", lambda: [str(project_path)], raising=False
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index()
    panel._selected_folder_id = panel_module.SCOPE_RECENT
    recent = panel._filtered_assets()[0]
    panel._inspection_by_asset[recent["id"]] = {
        "card": SimpleNamespace(
            has_preview=True,
            physical_file_size=2048,
            saved_at_unix_ns=1_700_000_000_000_000_000,
            commit_uuid="inspected-commit",
        ),
        "details": object(),
    }

    formatted = panel._format_asset_for_ui(recent)
    assert formatted["size_label"].startswith("2.0 ")
    assert formatted["saved_label"]
    assert formatted["has_preview"] is True
    assert formatted["commit_uuid"] == "inspected-commit"
    assert panel._asset_index.assets == {}
    assert panel._show_asset_context_menu(recent["id"]) is True
    menu = panel_module.lf._test_state.context_menus[-1]
    assert [item["action"] for item in menu["items"]] == [
        "load",
        "project:rename",
        "project:update_thumbnail",
        "inspector",
        "project:clean",
        "project:compact_content",
        "show_in_folder",
        "project:export_as",
    ]
    assert [item["label"] for item in menu["items"] if item["action"] == "inspector"] == [
        "projects.inspector.title"
    ]
    panel._operations_expanded = False
    menu["on_action"]("inspector")
    assert panel.get_selected_asset_id() == recent["id"]
    assert panel._inspector_expanded is True
    assert panel._operations_expanded is True


def test_recent_only_project_cache_identity_tracks_external_file_changes(
    panel_module, monkeypatch, tmp_path
):
    project_path = tmp_path / "external.licht"
    project_path.write_bytes(b"version-a")
    monkeypatch.setattr(
        panel_module.lf, "project_recent_files", lambda: [str(project_path)], raising=False
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index()

    first = panel._recent_scope_assets()[0]
    project_path.write_bytes(b"version-b-is-larger")
    second = panel._recent_scope_assets()[0]

    assert first is not second
    assert first["stat_identity"] != second["stat_identity"]
    assert second["file_size_bytes"] == len(b"version-b-is-larger")


def test_recent_only_inspection_drives_preview_and_exposes_failure(
    panel_module, monkeypatch, tmp_path
):
    project_path = tmp_path / "external.licht"
    project_path.write_bytes(b"project")
    monkeypatch.setattr(
        panel_module.lf, "project_recent_files", lambda: [str(project_path)], raising=False
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index()
    panel._selected_folder_id = panel_module.SCOPE_RECENT
    recent = panel._recent_scope_assets()[0]
    panel._selected_asset_ids = {recent["id"]}
    panel._inspection_by_asset[recent["id"]] = {
        "card": SimpleNamespace(
            project_uuid="native-project",
            commit_uuid="native-commit",
            has_preview=True,
            physical_file_size=7,
            saved_at_unix_ns=1,
        )
    }

    decorator = panel.get_selected_asset_thumbnail_decorator()
    assert "kind=licht" in decorator and "native-commit" in decorator

    panel._panel_mounted = True
    panel._on_inspection_result(
        recent["id"], "card", None, ValueError("corrupt project")
    )
    assert panel.get_selected_health_state() == "UNREADABLE"
    assert panel.selected_has_problem() is True
    assert panel.get_catalog_notice() == "corrupt project"


@pytest.mark.parametrize("backup", [False, True])
def test_recent_only_operation_uses_inspected_native_identity(
    panel_module, monkeypatch, tmp_path, backup
):
    from lfs_plugins import project_operations

    project_path = tmp_path / "external.licht"
    project_path.write_bytes(b"project")
    recent_id = "recent:temporary-row"
    native_id = str(uuid.uuid4())
    card = SimpleNamespace(project_uuid=native_id, commit_uuid=str(uuid.uuid4()))
    details = SimpleNamespace(card=card)
    backup_path = tmp_path / "backup.licht"
    backup_path.write_bytes(b"backup")
    calls = []
    io = SimpleNamespace(
        inspect_project_card=lambda _path: card,
        inspect_project_details=lambda _path: details,
        plan_reduce_size=lambda _path: object(),
        backup_project_file=lambda _path: backup_path,
        run_project_operation=lambda _path, project_id, commit_id, action: (
            calls.append((project_id, commit_id)), action()
        )[1],
    )
    real_store = project_operations.ProjectOperations(io, tmp_path / "records")
    monkeypatch.setattr(project_operations, "ProjectOperations", lambda _io: real_store)
    monkeypatch.setattr(panel_module.lf, "io", io, raising=False)

    class InlineThread:
        def __init__(self, target, **_kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(panel_module.threading, "Thread", InlineThread)
    panel = panel_module.AssetManagerPanel()
    recent = {
        "id": recent_id,
        "path": str(project_path),
        "name": "external",
        "recent_only": True,
    }
    monkeypatch.setattr(panel, "_asset_dict", lambda asset_id: recent if asset_id == recent_id else None)
    panel._inspection_by_asset[recent_id] = {"card": card, "details": details}

    panel._start_project_operation(
        recent_id,
        "Export project",
        lambda _progress, _cancel: calls.append("executed"),
        backup=backup,
    )

    assert calls[-1] == "executed"
    if backup:
        assert calls[0] == (native_id, str(card.commit_uuid))
    assert next(iter(panel._project_operations.values()))["status"] == "completed"
    assert panel._asset_index is None


def test_recent_only_operation_executes_against_native_project_fixture(
    lf, panel_module, monkeypatch, tmp_path
):
    from lfs_plugins import project_operations

    project_path = tmp_path / "external.licht"
    shutil.copy2(Path(__file__).parents[1] / "data" / "portable-sog.licht", project_path)
    card = lf.io.inspect_project_card(project_path)
    details = lf.io.inspect_project_details(project_path)
    recent_id = "recent:native-fixture"
    store = project_operations.ProjectOperations(lf.io, tmp_path / "records")
    monkeypatch.setattr(project_operations, "ProjectOperations", lambda _io: store)
    monkeypatch.setattr(panel_module.lf, "io", lf.io, raising=False)

    class InlineThread:
        def __init__(self, target, **_kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(panel_module.threading, "Thread", InlineThread)
    panel = panel_module.AssetManagerPanel()
    recent = {
        "id": recent_id,
        "path": str(project_path),
        "name": "external",
        "recent_only": True,
    }
    monkeypatch.setattr(panel, "_asset_dict", lambda asset_id: recent if asset_id == recent_id else None)
    panel._inspection_by_asset[recent_id] = {"card": card, "details": details}

    panel._start_project_operation(
        recent_id,
        "Rename project",
        lambda _progress, _cancel: lf.io.set_project_title(project_path, "Recent renamed"),
        backup=False,
    )

    assert lf.io.inspect_project_card(project_path).title == "Recent renamed"
    assert next(iter(panel._project_operations.values()))["status"] == "completed"
    assert not (tmp_path / "records").exists()


def test_recent_scope_resolves_path_aliases(panel_module, tmp_path):
    watched = tmp_path / "watched"
    watched.mkdir()
    indexed_path = watched / "indexed.licht"
    alias_path = watched / "nested" / ".." / "indexed.licht"
    indexed = _project(path=str(indexed_path), name="Indexed")
    panel_module.lf.project_recent_files = lambda: [str(alias_path)]
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={indexed["id"]: indexed})
    panel._selected_folder_id = panel_module.SCOPE_RECENT

    rows = panel._filtered_assets()

    assert [row["id"] for row in rows] == [indexed["id"]]


def test_recent_projection_caches_paths_until_mru_change_or_catalog_refresh(
    panel_module, monkeypatch, tmp_path
):
    first_path = tmp_path / "first.licht"
    second_path = tmp_path / "second.licht"
    first_path.write_bytes(b"first")
    second_path.write_bytes(b"second")
    recent_paths = [str(first_path)]
    monkeypatch.setattr(panel_module.lf, "project_recent_files", lambda: list(recent_paths), raising=False)
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={})
    panel._selected_folder_id = panel_module.SCOPE_RECENT
    keyed_paths = []
    project_path_key = panel._project_path_key
    panel._project_path_key = lambda path: keyed_paths.append(str(path)) or project_path_key(path)

    first_rows = panel._recent_scope_assets()
    first_key_count = len(keyed_paths)
    repeated_rows = panel._recent_scope_assets()

    assert repeated_rows is first_rows
    assert len(keyed_paths) == first_key_count
    recent_id = first_rows[0]["id"]
    assert panel._asset_dict(recent_id) is first_rows[0]
    assert panel._asset_dict(recent_id) is first_rows[0]
    assert len(keyed_paths) == first_key_count

    recent_paths[:] = [str(second_path)]
    changed_rows = panel._recent_scope_assets()
    assert [row["path"] for row in changed_rows] == [str(second_path)]
    assert len(keyed_paths) > first_key_count

    indexed = _project("55555555-5555-4555-8555-555555555555", path=str(second_path))
    panel._asset_index.assets[indexed["id"]] = indexed
    before_refresh_count = len(keyed_paths)
    panel.refresh_catalog(scan_folders=False)

    assert len(keyed_paths) > before_refresh_count
    assert [row["id"] for row in panel._recent_scope_assets()] == [indexed["id"]]


@pytest.mark.parametrize("exists", [True, False])
@pytest.mark.parametrize("trigger", ["double_click", "enter"])
def test_unindexed_recent_open_actions_preserve_mru_and_library_safety(
    panel_module, monkeypatch, tmp_path, exists, trigger
):
    from importlib import import_module

    path = tmp_path / "outside" / "recent.licht"
    path.parent.mkdir()
    if exists:
        path.write_bytes(b"project")
    path = str(path)
    panel_module.lf.project_recent_files = lambda: [path]
    calls = []
    asset_index = _index(
        register_licht_asset=lambda *_args: calls.append("register"),
        verify_asset=lambda *_args: calls.append("verify"),
        delete_assets=lambda *_args: calls.append("delete"),
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = asset_index
    panel._selected_folder_id = panel_module.SCOPE_RECENT
    panel._handle = _Handle()
    inspections = []
    panel._inspection_pipeline = SimpleNamespace(
        refresh=lambda entries, selected_id: inspections.append((list(entries), selected_id))
    )
    monkeypatch.setattr(panel, "_scan_asset_folders", lambda **_kwargs: calls.append("scan"))
    recent = panel._filtered_assets()[0]
    import_module("lfs_plugins.file_menu")

    expected_actions = ["load"] + (["show_in_folder"] if exists else [])
    assert [item["action"] for item in panel._asset_context_menu_items(recent)] == expected_actions
    assert panel._select_asset_id(recent["id"]) is True
    assert inspections == [([recent], recent["id"])]
    assert panel.get_contents_rows() == []

    shell = _Element()
    row = _Element(
        {"data-asset-action": "select", "data-asset-id": recent["id"]}, shell
    )
    if trigger == "double_click":
        event = _Event(shell, row)
        panel._on_asset_manager_double_click(event)
    else:
        event = _Event(params={"key_identifier": str(panel_module.KI_RETURN)})
        panel._on_asset_results_keydown(event)

    assert calls == []
    assert event.stopped is True
    if exists:
        assert panel_module.lf._test_state.opened == [(path, True, False, True)]
        assert panel_module.lf._test_state.confirm_dialogs == []
    else:
        assert panel_module.lf._test_state.opened == []
        assert len(panel_module.lf._test_state.confirm_dialogs) == 1
        title, _message, buttons, _callback, *_extra = (
            panel_module.lf._test_state.confirm_dialogs[0]
        )
        assert title == "menu.file.recent_missing_title"
        assert buttons[0] == "menu.file.remove_from_recent"
    assert panel._selected_asset_ids == {recent["id"]}
    assert panel._delete_selected_assets() is False
    assert calls == []

@pytest.mark.parametrize("active", [False, True])
def test_card_rename_writes_project_title_and_library_name(panel_module, monkeypatch, tmp_path, active):
    panel = panel_module.AssetManagerPanel()
    asset = _project(path=str(tmp_path / "old-name.licht"))
    panel._asset_index = _index(assets={asset["id"]: asset})
    if active:
        panel_module.lf.project_poll_write = lambda: {"path": asset["path"]}
    calls = []
    panel._asset_index.update_asset = lambda *args, **kwargs: calls.append((args, kwargs))
    panel_module.lf.ui.input_dialog = lambda _title, _hint, _current, callback: callback("New name")
    monkeypatch.setattr(panel_module.lf.ui, "form_dialog", lambda *_args, **_kwargs: None, raising=False)
    panel_module.lf.io = SimpleNamespace(
        set_project_title=lambda path, name: calls.append(("file", path, name))
    )
    def run_operation(_id, _title, operation, **kwargs):
        assert kwargs.get("closed_file", True) is True
        assert kwargs.get("reverify_asset") is True
        operation(lambda *_args: None, lambda: False)
        kwargs["after"]()

    panel._start_project_operation = run_operation

    rename_action = next(
        item["action"] for item in panel._asset_context_menu_items(asset)
        if item["label"] == "projects.action.rename"
    )
    panel._handle_asset_context_action(rename_action, asset["id"])
    panel._dialog_data["name"] = "New name"
    panel.confirm_project_dialog()

    assert calls == [
        ("file", asset["path"], "New name"),
        ((asset["id"],), {"name": "New name"}),
    ]

def test_typeahead_places_caret_after_appended_character(panel_module):
    panel = panel_module.AssetManagerPanel()
    search = _Element()
    panel._doc = _Document({"asset-search-input": search})
    panel.set_search_query("x")

    panel._on_asset_results_keydown(
        _Event(search, search, params={"key_identifier": "12"})
    )

    assert panel.get_search_query() == "xa"
    assert search.selection_range == (2, 2)

def test_startup_keeps_local_folder_but_rejects_gallery_scope(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(folders={"default": {"id": "default", "name": "assets"}, "work": {"id": "work", "name": "Work"}})

    panel.apply_chrome({"selected_folder_id": "__gallery_attention__"})
    assert panel._selected_folder_id == panel_module.SCOPE_ALL
    panel.apply_chrome({"selected_folder_id": "work"})
    assert panel._selected_folder_id == "work"
    assert panel.capture_chrome()["selected_folder_id"] == "work"

def test_search_empty_state_can_clear_query(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={"one": _project(id="one", project_uuid="one")})
    panel.set_search_query("does-not-exist")

    assert panel.get_asset_search_empty() is True
    panel.set_search_query("")
    assert panel.get_asset_search_empty() is False
    rml = (Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources/asset_manager.rml").read_text()
    assert 'data-if="asset_search_empty"' in rml

def test_gallery_completion_toast_expires_in_six_seconds_and_action_dismisses(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    timers = []
    monkeypatch.setattr(panel_module.threading, "Timer", lambda delay, callback: timers.append((delay, callback)) or SimpleNamespace(start=lambda: None, cancel=lambda: None))
    panel._show_gallery_toast("done")
    assert timers[-1][0] == 6
    assert panel._gallery_toast
    panel._gallery_controller = SimpleNamespace(refresh=lambda: None)
    panel._gallery_command("refresh")
    assert panel._gallery_toast is None

def test_gallery_checked_completion_is_not_a_notice_or_toast(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._gallery_changed({"identity": "account", "message": "Gallery checked.", "scenes": [], "links": {}, "jobs": []})

    assert panel._gallery_state["message"] == ""
    assert panel._gallery_toast is None


def test_relink_notice_survives_identity_change_and_is_not_repeated_per_row(panel_module):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    message = "Use the Portal button to approve gallery access. Your local work is safe."

    panel._gallery_changed({
        "identity": "account", "signed_in": True, "relink_required": True,
        "message": message, "scenes": [], "links": {}, "jobs": [],
    })

    badge = panel._gallery_badge(asset)
    assert panel._gallery_notice_text() == message
    assert badge["gallery_label"] == ""
    assert badge["gallery_has_badge"] is False

def test_gallery_batches_use_only_visible_filtered_rows(panel_module):
    panel, local, remote = _gallery_fixture(panel_module)
    other = _project(id="other", project_uuid="other", name="Garden", path="/tmp/garden.licht", folder_id="archive")
    panel._asset_index.assets[other["id"]] = other
    panel._asset_index.folders["archive"] = {"id": "archive", "name": "Archive"}
    local["commit_uuid"] = "changed-local"
    other["commit_uuid"] = "changed-other"
    panel._gallery_state["links"][other["id"]] = {
        "sceneId": "scene", "commitUuid": "old-other",
        "contentRevision": "r1", "metadataRevision": "r1",
    }
    panel._search_query = "bicycle"

    assert [asset["id"] for asset in panel._gallery_update_candidates()] == [local["id"]]
    panel._selected_asset_ids = {local["id"], other["id"]}
    assert panel._gallery_counts()["linked"] == 1

@pytest.mark.parametrize("width,columns,slot", [(260, 1, 212.0), (320, 1, 272.0), (700, 3, (652 - 20) / 3), (1000, 4, (952 - 30) / 4)])
@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_gallery_grid_geometry_uses_dp_and_subtracts_column_gaps(panel_module, monkeypatch, width, columns, slot, scale):
    from lfs_plugins.asset_layout import gallery_columns, gallery_slot_width
    panel = panel_module.AssetManagerPanel()
    scroll = _Element()
    scroll.scroll_top = 150 * scale
    scroll.client_height = 300 * scale
    scroll.client_width = width * scale
    panel._doc = _Document({"asset-gallery-scroll": scroll})
    monkeypatch.setattr(panel_module.lf.ui, "get_ui_scale", lambda: scale, raising=False)
    panel._view_mode = "gallery"

    panel._sync_asset_window_viewport()

    assert panel._asset_window_scroll_top == 150
    assert panel._asset_window_client_width == width
    assert gallery_columns(width) == columns
    assert gallery_slot_width(width) == pytest.approx(slot)
    assert panel._gallery_columns() == columns
    panel._window_assets([_project(id=str(index), project_uuid=str(index)) for index in range(12)])
    assert panel._asset_card_slot_width == pytest.approx(slot)


def test_width_only_viewport_changes_do_not_rebuild_list_rows(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    scroll = _Element()
    scroll.scroll_top = 0
    scroll.client_height = 400
    scroll.client_width = 500
    panel._doc = _Document({"asset-gallery-scroll": scroll})
    panel._view_mode = "list"
    assert panel._sync_asset_window_viewport() is True
    panel._handle.dirty_fields.clear()

    scroll.client_width = 503
    assert panel._sync_asset_window_viewport() is False
    assert panel._asset_window_client_width == 503
    assert panel._handle.dirty_fields == []

    scroll.client_width = 512
    assert panel._sync_asset_window_viewport() is False
    assert panel._handle.dirty_fields == []
    assert "assets" not in panel._handle.dirty_fields

    panel._view_mode = "gallery"
    scroll.client_width = 530
    assert panel._sync_asset_window_viewport() is False
    scroll.client_width = 700
    assert panel._sync_asset_window_viewport() is True


def test_gallery_width_change_updates_card_geometry_without_rebuilding_rows(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._layout_class = "wide"
    panel._view_mode = "gallery"
    scroll = _Element()
    scroll.scroll_top = 300
    scroll.client_height = 400
    scroll.client_width = 570
    panel._doc = _Document({"asset-gallery-scroll": scroll})
    assets = [_project(id=str(index), project_uuid=str(index)) for index in range(100)]
    panel._window_assets(assets)
    assert panel._sync_asset_window_viewport() is True
    panel._window_assets(assets)
    old_slot = panel._asset_card_slot_width
    old_bottom = panel._asset_gallery_bottom_spacer_height
    panel._handle.dirty_fields.clear()

    scroll.client_width = 580
    assert panel._sync_asset_window_viewport() is False

    assert panel._asset_card_slot_width != old_slot
    assert panel._asset_gallery_bottom_spacer_height != old_bottom
    assert "asset_card_slot_width" in panel._handle.dirty_fields
    assert "asset_gallery_bottom_spacer_height" in panel._handle.dirty_fields
    assert "assets" not in panel._handle.dirty_fields


def test_thumbnail_size_is_shared_across_responsive_breakpoints(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._layout_class = "compact"
    panel.set_thumbnail_size(224)
    panel._layout_class = "wide"

    assert panel.get_thumbnail_size() == 224
    assert panel.capture_chrome()["thumbnail_size"] == 224

    restored = panel_module.AssetManagerPanel()
    restored.apply_chrome({"thumbnail_size": 224})
    assert restored.get_thumbnail_size() == 224

    migrated = panel_module.AssetManagerPanel()
    migrated.apply_chrome({"thumbnail_sizes": {"compact": 112, "wide": 240}})
    assert migrated.get_thumbnail_size() == 240


def test_remembered_project_manager_state_overrides_project_chrome(panel_module, monkeypatch):
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_preferences",
        lambda: {"defaultView": "remember", "rememberState": True},
    )
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_state",
        lambda: {"view_mode": "gallery", "thumbnail_size": 208},
    )

    panel = panel_module.AssetManagerPanel()
    panel.apply_chrome({"view_mode": "list", "thumbnail_size": 112})

    assert panel._view_mode == "gallery"
    assert panel.get_thumbnail_size() == 208


def test_fixed_project_manager_view_does_not_restore_last_view(panel_module, monkeypatch):
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_preferences",
        lambda: {"defaultView": "gallery", "rememberState": True},
    )
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_state",
        lambda: {"view_mode": "list", "thumbnail_size": 208},
    )

    panel = panel_module.AssetManagerPanel()
    panel.apply_chrome({"view_mode": "list"})

    assert panel._view_mode == "gallery"
    assert panel.get_thumbnail_size() == 208


def test_project_manager_state_is_device_chrome_not_catalog_selection(panel_module, monkeypatch):
    stored = []
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_preferences",
        lambda: {"defaultView": "remember", "rememberState": True},
    )
    monkeypatch.setattr(panel_module, "read_project_manager_state", lambda: {})
    monkeypatch.setattr(panel_module, "set_project_manager_state", lambda value: stored.append(value))

    panel = panel_module.AssetManagerPanel()
    panel._selected_folder_id = "work"
    panel.set_view_mode(None, None, ["gallery"])

    assert stored[-1]["view_mode"] == "gallery"
    assert "selected_folder_id" not in stored[-1]


def test_project_manager_state_restores_outer_panel_width(panel_module, monkeypatch):
    restored_widths = []
    monkeypatch.setattr(
        panel_module.lf.ui,
        "get_panel",
        lambda _id: SimpleNamespace(space=panel_module.lf.ui.PanelSpace.LEFT_DOCK),
        raising=False,
    )
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_preferences",
        lambda: {"defaultView": "remember", "rememberState": True},
    )
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_state",
        lambda: {"view_mode": "list", "panel_width": 468.0},
    )
    monkeypatch.setattr(
        panel_module.lf.ui,
        "set_left_dock_width",
        lambda width: restored_widths.append(width),
        raising=False,
    )

    panel_module.AssetManagerPanel()

    assert restored_widths == [468.0]


def test_project_manager_state_does_not_resize_left_dock_while_floating(panel_module, monkeypatch):
    restored_widths = []
    info = SimpleNamespace(space=panel_module.lf.ui.PanelSpace.FLOATING)
    monkeypatch.setattr(panel_module.lf.ui, "get_panel", lambda _id: info, raising=False)
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_preferences",
        lambda: {"defaultView": "remember", "rememberState": True},
    )
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_state",
        lambda: {"view_mode": "list", "panel_width": 468.0},
    )
    monkeypatch.setattr(
        panel_module.lf.ui,
        "set_left_dock_width",
        lambda width: restored_widths.append(width),
        raising=False,
    )

    panel = panel_module.AssetManagerPanel()

    assert restored_widths == []
    info.space = panel_module.lf.ui.PanelSpace.LEFT_DOCK
    panel._sync_panel_space_state()
    assert restored_widths == [468.0]


def test_floating_project_manager_preserves_remembered_left_dock_width(panel_module, monkeypatch):
    stored = []
    info = SimpleNamespace(space=panel_module.lf.ui.PanelSpace.FLOATING)
    monkeypatch.setattr(panel_module.lf.ui, "get_panel", lambda _id: info, raising=False)
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_preferences",
        lambda: {"defaultView": "remember", "rememberState": True},
    )
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_state",
        lambda: {"view_mode": "list", "panel_width": 468.0},
    )
    monkeypatch.setattr(panel_module, "set_project_manager_state", lambda value: stored.append(value))
    monkeypatch.setattr(panel_module.lf.ui, "get_left_dock_width", lambda: 712.0, raising=False)

    panel = panel_module.AssetManagerPanel()
    panel._sync_panel_space_state()
    panel._persist_project_manager_state()

    assert stored[-1]["panel_width"] == 468.0


def test_project_manager_state_captures_outer_width_without_transient_visibility(panel_module, monkeypatch):
    stored = []
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_preferences",
        lambda: {"defaultView": "remember", "rememberState": True},
    )
    monkeypatch.setattr(panel_module, "read_project_manager_state", lambda: {})
    monkeypatch.setattr(panel_module, "set_project_manager_state", lambda value: stored.append(value))
    monkeypatch.setattr(panel_module.lf.ui, "get_left_dock_width", lambda: 512.0, raising=False)

    panel = panel_module.AssetManagerPanel()
    panel._persist_project_manager_state()

    assert "panel_open" not in stored[-1]
    assert stored[-1]["panel_width"] == 512.0


def test_project_manager_state_preserves_last_width_when_native_geometry_is_unavailable(
        panel_module, monkeypatch):
    stored = []
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_preferences",
        lambda: {"defaultView": "remember", "rememberState": True},
    )
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_state",
        lambda: {"panel_width": 468.0, "panel_open": False, "future_key": "keep"},
    )
    monkeypatch.setattr(panel_module, "set_project_manager_state", lambda value: stored.append(value))
    monkeypatch.setattr(panel_module.lf.ui, "get_left_dock_width", lambda: 0.0, raising=False)

    panel = panel_module.AssetManagerPanel()
    panel._persist_project_manager_state()

    assert stored[-1]["panel_width"] == 468.0
    assert stored[-1]["future_key"] == "keep"
    assert "panel_open" not in stored[-1]


def test_disabling_project_manager_state_keeps_project_chrome_and_avoids_writes(panel_module, monkeypatch):
    stored = []
    monkeypatch.setattr(
        panel_module,
        "read_project_manager_preferences",
        lambda: {"defaultView": "remember", "rememberState": False},
    )
    monkeypatch.setattr(panel_module, "read_project_manager_state", lambda: {"view_mode": "gallery"})
    monkeypatch.setattr(panel_module, "set_project_manager_state", lambda value: stored.append(value))

    panel = panel_module.AssetManagerPanel()
    panel.apply_chrome({"view_mode": "list", "thumbnail_size": 176})
    panel.set_thumbnail_size(192)

    assert panel._view_mode == "list"
    assert panel.get_thumbnail_size() == 192
    assert stored == []


def test_move_to_trash_uses_platform_helper_before_catalog_removal(panel_module, monkeypatch):
    asset = _project(path="C:/projects/example.licht")
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={asset["id"]: asset})
    actions = []
    dialogs = []
    monkeypatch.setattr(panel_module, "_move_to_trash", lambda path: actions.append(("trash", path)))
    monkeypatch.setattr(panel, "_library_command", lambda name, *args, **_kwargs: actions.append((name, *args)) or True)
    monkeypatch.setattr(panel, "refresh_catalog", lambda **_kwargs: actions.append(("refresh",)))
    monkeypatch.setattr(
        panel_module.lf.ui,
        "confirm_dialog",
        lambda _title, _message, buttons, callback, tone: dialogs.append(buttons) or callback(buttons[0]),
        raising=False,
    )

    panel.on_move_asset_to_trash(None, None, [asset["id"]])

    # The error style marks the first button: it must be the destructive action, not Cancel.
    assert dialogs[0][-1] == panel_module.tr("common.cancel")
    assert actions[:2] == [
        ("trash", "C:/projects/example.licht"),
        ("delete_asset", asset["id"]),
    ]


def test_windows_trash_warns_before_shell_falls_back_to_permanent_delete(panel_module, tmp_path):
    calls = []

    class Shell32:
        def SHFileOperationW(self, operation):
            calls.append(operation._obj)
            return 0

    panel_module._move_to_trash(str(tmp_path / "project.licht"), platform="nt", shell32=Shell32())

    assert len(calls) == 1
    flags = calls[0].fFlags
    assert flags & 0x0040  # FOF_ALLOWUNDO
    assert flags & 0x4000  # FOF_WANTNUKEWARNING
    assert not flags & 0x0010  # FOF_NOCONFIRMATION

@pytest.mark.parametrize("status,action", [("MISSING", "locate"), ("UNREADABLE", ""), ("UNSUPPORTED", ""), ("REPAIR_ONLY", ""), ("UNSUPPORTED_NEWER", "")])
def test_file_problems_hide_gallery_verbs(panel_module, status, action):
    asset = _project(status=status, exists=status != "MISSING", available=False)
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={asset["id"]: asset})

    badge = panel._gallery_badge(asset)
    actions = [item["action"] for item in panel._asset_context_menu_items(asset)]

    assert badge["gallery_action"] == action
    assert badge["gallery_has_badge"] is False
    assert "gallery:publish" not in actions
    assert "gallery:update" not in actions
    assert "gallery:pull" not in actions
    assert ("gallery:locate" in actions) is (status == "MISSING")
    if status in ("REPAIR_ONLY", "UNSUPPORTED_NEWER"):
        assert panel._project_status_label(asset) == {
            "REPAIR_ONLY": "projects.status.needs_repair",
            "UNSUPPORTED_NEWER": "projects.status.newer_version",
        }[status]

def test_log_only_asset_manager_failures_show_catalog_notice(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(relink_asset=lambda *_args: False)
    panel._selected_asset_ids = {"missing"}
    panel_module.lf._test_state.dialog_path = "/tmp/wrong.licht"
    panel.on_locate_file()
    assert panel.get_catalog_notice() == "projects.status.locate_id_mismatch"

    panel._catalog_notice = ""
    panel_module.lf._test_state.dialog_path = "/tmp/not-a-project.ply"
    panel.on_import_project()
    assert panel.get_catalog_notice() == "projects.status.import_failed"

    panel._folder_scan_refresh_pending = True
    panel._folder_scan_unavailable = True
    panel._complete_folder_scan()
    assert panel.get_catalog_notice() == "projects.status.folder_unavailable"

def test_pull_undo_survives_gallery_checks_and_restores_project(panel_module, monkeypatch):
    # Gallery checks now retain the durable recovery action in Transfers.
    panel = panel_module.AssetManagerPanel()
    timers, restored = [], []
    monkeypatch.setattr(panel_module.threading, "Timer", lambda delay, callback: timers.append((delay, callback)) or SimpleNamespace(start=lambda: None, cancel=lambda: None))
    undo = lambda: restored.append(True)
    panel._set_gallery_undo(undo, kind="pull")
    assert timers == []
    panel._gallery_controller = SimpleNamespace(refresh=lambda: None)
    panel._gallery_command("refresh")
    assert panel._gallery_undo == (float("inf"), undo)
    panel._gallery_undo[1]()
    assert restored == [True]

def test_list_gallery_column_stays_a_compact_status_icon(panel_module, monkeypatch):
    import xml.etree.ElementTree as ET
    from lfs_plugins.asset_layout import list_columns, list_column_widths
    panel = panel_module.AssetManagerPanel()
    model = _BindingModel()
    panel.on_bind_model(_BindingContext(model))
    for width in (260, 359, 360, 479, 480, 559, 560, 699, 700, 1100):
        columns = list_columns(width)
        assert columns["gallery"] == 32
        assert columns["size"] == (width >= 360)
        assert columns["modified"] == (width >= 560)
        assert columns["folder"] == (width >= 700)
        panel._asset_window_client_width = width
        assert model.func_bindings["asset_list_gallery_compact"]() is True
        expected = list_column_widths(width)
        for name, value in expected.items():
            assert model.func_bindings[f"asset_list_{name}_width"]() == f"{value:.1f}dp"
    resources = Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources"
    root = ET.fromstring((resources / "asset_manager.rml").read_text())
    row = root.find('.//div[@class="asset-list-row"]')
    gallery = row.find('./span[@class="asset-col asset-col-gallery"]')
    assert gallery.get("data-style-width") == "asset_list_gallery_width"
    assert gallery.find("img") is not None
    assert gallery.find("span") is None
    assert gallery.get("data-attr-title") == "asset.gallery_tooltip"
    assert gallery.findall(".//button") == []
    columns = [child.get("class") for child in row]
    assert columns.index("asset-col asset-col-gallery") == columns.index("asset-button asset-button--small-icon asset-list-menu") - 1
    header = root.find('.//div[@class="asset-list-header"]')
    header_columns = [child.get("class") for child in header]
    assert header_columns.index("asset-col asset-col-gallery") == header_columns.index("asset-list-menu-spacer") - 1

def test_gallery_status_is_available_on_icons_without_label_text(panel_module):
    import xml.etree.ElementTree as ET

    resources = Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources"
    root = ET.fromstring((resources / "asset_manager.rml").read_text())
    rcss = (resources / "asset_manager.rcss").read_text()

    card = root.find('.//div[@class="asset-card"]')
    card_state = card.find('.//span[@class="gallery-card-state"]')
    card_icon = card_state.find('img[@class="gallery-list-icon"]')
    assert card_icon is not None
    assert card_icon.get("data-attr-title") == "asset.gallery_tooltip"
    assert list(card_state) == [card_icon]
    assert "{{asset.gallery_label}}" not in ET.tostring(card, encoding="unicode")

    row = root.find('.//div[@class="asset-list-row"]')
    name = row.find('./span[@class="asset-col asset-col-name"]')
    gallery = row.find('./span[@class="asset-col asset-col-gallery"]')
    assert name.find('.//span[@class="asset-list-secondary text-muted"]') is None
    assert gallery.find("img").get("data-attr-title") == "asset.gallery_tooltip"
    assert "{{asset.gallery_label}}" not in ET.tostring(row, encoding="unicode")
    assert row.find('.//span[@class="asset-health-badge"]').get("data-attr-title") == "asset.health_label"
    assert card.find('.//span[@class="asset-health-badge"]').get("data-attr-title") == "asset.health_label"
    assert row.find('.//span[@class="gallery-activity"]').get("data-attr-title") == "asset.gallery_tooltip"
    assert card.find('.//span[@class="gallery-activity"]').get("data-attr-title") == "asset.gallery_tooltip"
    assert row.find('./div[@class="gallery-list-progress gallery-progress"]').get("data-attr-title") == "asset.gallery_tooltip"
    assert card.find('.//div[@class="gallery-card-transfer"]').get("data-attr-title") == "asset.gallery_tooltip"
    assert card.find('.//span[@data-if="asset.has_problem"]').text == "{{asset.health_label}}"
    assert ".asset-scroll-shell-list.gallery-compact .asset-list-row { height: 48dp" not in rcss
    assert ".asset-list-secondary" not in rcss
    panel = panel_module.AssetManagerPanel()
    panel._layout_class = "compact"
    assert panel._asset_window_viewport_signature(0.0, 100.0, 320.0)[1] == 40.0

def test_old_sidebar_controls_are_gone(panel_module):
    panel = panel_module.AssetManagerPanel()
    rml = (Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources/asset_manager.rml").read_text()
    assert 'data-sidebar-action=' not in rml
    assert 'data-resize="navigator"' not in rml
    assert 'data-event-click="add_asset_folder"' not in rml
    assert "navigator_width" not in panel.capture_chrome()

def test_precise_scroll_moves_gallery_container(panel_module):
    panel = panel_module.AssetManagerPanel()
    scroll = _Element()
    scroll.scroll_top = 120.0
    event = _Event(scroll, params={"wheel_delta_y": "1"})

    panel._on_gallery_precise_scroll(event)

    assert scroll.scroll_top == 152.0
    assert event.stopped is True


def test_scroll_refreshes_only_when_the_virtual_record_window_changes(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    scroll = _Element()
    scroll.scroll_top = 0.0
    scroll.client_height = 400.0
    scroll.client_width = 500.0
    panel._doc = _Document({"asset-gallery-scroll": scroll})
    panel._view_mode = "list"
    assert panel._sync_asset_window_viewport() is True
    panel._handle.dirty_fields.clear()

    scroll.scroll_top = 32.0
    panel._on_asset_scroll(_Event(scroll))
    assert panel._asset_window_refresh_pending is False
    assert panel._handle.dirty_fields == []

    scroll.scroll_top = 288.0
    panel._on_asset_scroll(_Event(scroll))
    assert panel._asset_window_refresh_pending is True
    assert "__update__" in panel._handle.dirty_fields


def test_horizontal_host_resize_uses_native_name_flex(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    scroll = _Element()
    scroll.client_width = 500.0
    panel._doc = _Document({"asset-gallery-scroll": scroll})
    panel._view_mode = "list"
    assert panel._sync_asset_window_viewport() is True
    panel._handle.dirty_fields.clear()

    scroll.client_width = 520.0
    assert panel._sync_asset_window_viewport() is False
    assert panel._handle.dirty_fields == []

    resources = Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources"
    rml = (resources / "asset_manager.rml").read_text()
    rcss = (resources / "asset_manager.rcss").read_text()
    assert 'class="asset-col asset-col-name" data-style-width=' not in rml
    assert ".asset-list-header .asset-col-name, .asset-list-row .asset-col-name { flex: 1 1 0dp; width: auto; }" in rcss


def test_open_inspector_keeps_list_column_density_continuous_when_it_docks(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._inspector_expanded = True
    panel._content_width = 679.0
    panel._asset_window_client_width = 679.0
    panel._layout_class = "narrow"

    stacked_width = panel._effective_list_layout_width()
    assert stacked_width == pytest.approx(359.0)

    panel._content_width = 680.0
    panel._asset_window_client_width = 360.0
    panel._layout_class = "medium"
    assert panel._effective_list_layout_width() == pytest.approx(360.0)

def test_mount_binds_stable_delegated_handlers(panel_module):
    panel = panel_module.AssetManagerPanel()
    shell = _Element()
    scroll = _Element()
    doc = _Document({"asset-shell": shell, "asset-gallery-scroll": scroll})

    panel._bind_dom_event_listeners(doc)

    assert {"mousedown", "click", "dblclick", "dragstart", "dragend"}.issubset(shell.listeners)
    assert {"scroll", "mousescroll", "keydown"}.issubset(scroll.listeners)
    assert {"mousemove", "mouseup"}.issubset(doc.listeners)

def test_keyboard_navigation_enter_delete_and_typeahead(panel_module, monkeypatch):
    first = _project(name="Alpha", path="/tmp/alpha.licht")
    second = _project(
        "44444444-4444-4444-8444-444444444444",
        name="Beta",
        path="/tmp/beta.licht",
    )
    third = _project(
        "55555555-5555-4555-8555-555555555555",
        name="Gamma",
        path="/tmp/gamma.licht",
    )
    assets = {first["id"]: first, second["id"]: second, third["id"]: third}
    deleted = []

    def delete_assets(asset_ids):
        deleted.append(list(asset_ids))
        for asset_id in asset_ids:
            assets.pop(asset_id, None)
        return len(asset_ids)

    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index(assets=assets, delete_assets=delete_assets)
    scroll = _Element()
    search = _Element()
    panel._doc = _Document({"asset-gallery-scroll": scroll, "asset-search-input": search})

    panel._on_asset_results_keydown(
        _Event(scroll, params={"key_identifier": str(panel_module.KI_DOWN)})
    )
    assert panel.get_selected_asset_id() == first["id"]
    panel._on_asset_results_keydown(
        _Event(scroll, params={"key_identifier": str(panel_module.KI_DOWN)})
    )
    assert panel.get_selected_asset_id() == second["id"]

    opened = []
    monkeypatch.setattr(panel, "_load_asset", lambda asset_id: opened.append(asset_id))
    panel._on_asset_results_keydown(
        _Event(scroll, params={"key_identifier": str(panel_module.KI_RETURN)})
    )
    assert opened == [second["id"]]

    panel._on_asset_results_keydown(
        _Event(scroll, params={"key_identifier": str(panel_module.KI_DELETE)})
    )
    panel_module.lf._test_state.confirm_dialogs[-1][3]("common.delete")
    assert deleted == [[second["id"]]]
    assert panel.get_selected_asset_id() == third["id"]

    panel._on_asset_results_keydown(_Event(scroll, params={"key_identifier": "12"}))
    assert search.focused is True
    assert panel.get_search_query() == "a"

def test_filter_clamps_hidden_selection_for_enter_and_delete(panel_module, monkeypatch):
    alpha = _project(name="Alpha", path="/tmp/alpha.licht")
    beta = _project(
        "44444444-4444-4444-8444-444444444444",
        name="Beta",
        path="/tmp/beta.licht",
    )
    deleted = []
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index(
        assets={alpha["id"]: alpha, beta["id"]: beta},
        delete_assets=lambda ids: deleted.extend(ids) or len(ids),
    )
    panel._selected_asset_ids = {alpha["id"]}
    panel._selection_cursor_id = alpha["id"]

    panel.set_search_query("beta")

    assert panel._selected_asset_ids == set()
    assert panel._selection_cursor_id is None
    panel._selected_asset_ids = {alpha["id"]}
    panel._selection_cursor_id = alpha["id"]
    assert panel._delete_selected_assets() is False
    opened = []
    monkeypatch.setattr(panel, "_load_asset", opened.append)
    panel._on_asset_results_keydown(
        _Event(params={"key_identifier": str(panel_module.KI_RETURN)})
    )
    assert deleted == []
    assert opened == []

def test_gallery_keyboard_navigation_uses_visual_columns(panel_module):
    assets = {}
    for index, name in enumerate(("Alpha", "Beta", "Gamma", "Omega"), start=1):
        asset = _project(
            f"{index:08d}-1111-4111-8111-111111111111",
            name=name,
            path=f"/tmp/{name.casefold()}.licht",
        )
        assets[asset["id"]] = asset
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets=assets)
    panel._view_mode = "gallery"
    panel._asset_window_client_width = 500.0

    assert panel._navigate_selection(panel_module.KI_RIGHT) is True
    assert panel.get_selected_asset_id() == list(assets)[0]
    panel._navigate_selection(panel_module.KI_DOWN)
    assert panel.get_selected_asset_id() == list(assets)[2]
    panel._navigate_selection(panel_module.KI_LEFT)
    assert panel.get_selected_asset_id() == list(assets)[1]

def test_toolbar_refresh_does_not_verify_on_ui_thread_then_scans(
    panel_module, monkeypatch
):
    missing = _project(exists=False, available=False, status="MISSING")
    present = _project(
        "44444444-4444-4444-8444-444444444444",
        name="Garden",
        path="/tmp/garden.licht",
    )
    assets = {missing["id"]: missing, present["id"]: present}
    calls = []


    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index(
        assets=assets,
    )
    monkeypatch.setattr(panel, "_scan_asset_folders", lambda: calls.append("scan"))
    monkeypatch.setattr(panel, "_start_catalog_verify", lambda: calls.append("verify_bg"))

    panel.refresh_catalog()

    assert calls == ["verify_bg", "scan"]
    assert set(assets) == {missing["id"], present["id"]}

def test_delete_folder_requires_confirmation_with_project_count(panel_module):
    first = _project(folder_id="projects")
    second = _project(
        "44444444-4444-4444-8444-444444444444",
        folder_id="projects",
    )
    deleted = []
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(
        assets={first["id"]: first, second["id"]: second},
        folders={"projects": {"id": "projects", "name": "Work"}},
        delete_folder=lambda folder_id: deleted.append(folder_id) or True,

    )
    panel.refresh_catalog = lambda **_kwargs: None

    panel.on_delete_folder(None, None, ["projects"])

    assert deleted == []
    title, message, buttons, callback = panel_module.lf._test_state.confirm_dialogs[-1]
    assert title == "projects.dialog.remove_folder"
    assert message == 'Remove "Work" with 2 projects?'
    assert buttons[-1] == "projects.action.remove_folder"
    callback("common.cancel")
    assert deleted == []
    callback("projects.action.remove_folder")
    assert deleted == ["projects"]

def test_delete_folder_count_skips_pinned_projects(panel_module):
    pinned = _project(folder_id="projects", pinned=True)
    ordinary = _project(
        "44444444-4444-4444-8444-444444444444",
        folder_id="projects",
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(
        assets={pinned["id"]: pinned, ordinary["id"]: ordinary},
        folders={"projects": {"id": "projects", "name": "Work"}},
        delete_folder=lambda _folder_id: True,
    )
    panel.refresh_catalog = lambda **_kwargs: None

    panel.on_delete_folder(None, None, ["projects"])

    # The pinned project moves to the default folder instead of being removed.
    _title, message, _buttons, _callback = panel_module.lf._test_state.confirm_dialogs[-1]
    assert message == 'Remove "Work" with 1 projects?'

def test_remove_from_library_requires_confirmation(panel_module):
    asset = _project()
    removed = []
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(
        assets={asset["id"]: asset},
        delete_asset=lambda asset_id: removed.append(asset_id) or True,
    )
    panel.refresh_catalog = lambda **_kwargs: None

    panel._handle_asset_context_action("remove", asset["id"])

    assert removed == []
    title, message, buttons, callback = panel_module.lf._test_state.confirm_dialogs[-1]
    assert title == "projects.action.remove_from_library"
    assert message == "/tmp/bicycle project.licht"
    assert buttons == ["common.cancel", "projects.action.remove_from_library"]
    callback("common.cancel")
    assert removed == []
    callback("projects.action.remove_from_library")
    assert removed == [asset["id"]]

@pytest.mark.parametrize("status", ["IDENTITY_MISMATCH", "UNREADABLE"])
def test_gallery_check_rescans_registered_folder_for_identity_mismatch(panel_module, status):
    asset = _project(status=status, exists=True, available=False)
    calls = []
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={asset["id"]: asset})
    panel._selected_asset_ids = {asset["id"]}
    panel._selection_cursor_id = asset["id"]
    panel._update_selection_type()
    panel._gallery_controller = SimpleNamespace(
        refresh=lambda: calls.append("portal_refresh")
    )
    panel.refresh_catalog = lambda **kwargs: calls.append(("catalog_refresh", kwargs))
    panel._scan_asset_folders = lambda **kwargs: calls.append(("folder_scan", kwargs))

    panel._gallery_command("check")

    assert calls == [
        ("catalog_refresh", {"scan_folders": False}),
        (
            "folder_scan",
            {
                "folder_id": "default",
                "directory": "/home/tester/.lichtfeld/assets",
            },
        ),
    ]


def test_thumbnail_revision_falls_back_and_releases_stale_source(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index()
    asset = _project(commit_uuid="", generation=4)

    first = panel._format_asset_for_ui(asset)["thumbnail_decorator"]
    asset["generation"] = 5
    second = panel._format_asset_for_ui(asset)["thumbnail_decorator"]

    assert "rev=4-" in first
    assert "rev=5-" in second
    assert first.endswith(" cover center)")
    assert second.endswith(" cover center)")
    assert first != second
    assert panel_module.lf._test_state.released_textures == [
        panel._thumbnail_source_from_decorator(first)
    ]

def test_completed_project_save_reverifies_catalog_thumbnail(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    asset = _project(commit_uuid="old", generation=4)
    project = SimpleNamespace(id=asset["id"])
    verified = []

    def verify_asset(asset_id):
        verified.append(asset_id)
        asset["commit_uuid"] = "new"
        asset["generation"] = 5
        return project

    panel._asset_index = _index(
        assets={asset["id"]: asset},
        find_asset_by_path=lambda path: project if path == asset["path"] else None,
        verify_asset=verify_asset,
    )
    polls = [
        {"running": False, "generation": 4, "path": asset["path"], "error": ""},
        {"running": False, "generation": 5, "path": asset["path"], "error": ""},
    ]
    panel_module.lf.project_poll_write = lambda: polls.pop(0)

    assert panel._refresh_after_project_write() is False
    assert panel._refresh_after_project_write() is True
    assert verified == [asset["id"]]
    assert "rev=new" in panel._handle.records["assets"][0]["thumbnail_decorator"]


def test_first_project_write_poll_reverifies_open_catalog_project(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    asset = _project(commit_uuid="old", generation=2)
    project = SimpleNamespace(id=asset["id"])
    verified = []

    def verify_asset(asset_id):
        verified.append(asset_id)
        asset["commit_uuid"] = "new"
        asset["generation"] = 3
        return project

    panel._asset_index = _index(
        assets={asset["id"]: asset},
        find_asset_by_path=lambda path: project if path == asset["path"] else None,
        verify_asset=verify_asset,
    )
    panel_module.lf.project_poll_write = lambda: {
        "running": False, "generation": 3, "path": asset["path"], "error": "",
    }

    assert panel._refresh_after_project_write() is True
    assert verified == [asset["id"]]
    assert "rev=new" in panel._handle.records["assets"][0]["thumbnail_decorator"]

def test_drag_available_project_publishes_typed_payload(panel_module):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    panel._handle = _Handle()
    panel._asset_index = _index(
        assets={asset["id"]: asset},
        verify_asset=lambda _asset_id: SimpleNamespace(to_dict=lambda: asset),
    )
    shell = _Element()
    row = _Element(
        {
            "class": "asset-list-row is-draggable",
            "data-asset-id": asset["id"],
            "data-asset-action": "select",
        },
        shell,
    )

    start = _Event(shell, row)
    panel._on_asset_drag_start(start)

    state = panel_module.lf._test_state
    assert state.drag_begins == [
        (1, panel_module.PROJECT_DRAG_PAYLOAD_TYPE, asset["path"], "Bicycle")
    ]
    assert start.stopped is True
    assert panel.get_selected_asset_id() == asset["id"]

    end = _Event(shell, row)
    panel._on_asset_drag_end(end)
    assert state.drag_ends == [1]
    assert end.stopped is True

def test_drag_missing_project_is_rejected(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    panel._asset_index = _index(
        assets={asset["id"]: asset},
        verify_asset=lambda _asset_id: None,
    )
    monkeypatch.setattr(panel, "refresh_catalog", lambda **_kwargs: None)
    shell = _Element()
    row = _Element(
        {"data-asset-id": asset["id"], "data-asset-action": "select"}, shell
    )

    panel._on_asset_drag_start(_Event(shell, row))

    assert panel_module.lf._test_state.drag_begins == []

def test_default_folder_links_to_settings_instead_of_removal(panel_module):
    panel = panel_module.AssetManagerPanel()
    assert panel._folder_context_menu_items("default") == [
        {
            "label": "projects.action.show_in_folder",
            "action": "show",
        },
        {
            "label": "projects.action.rescan_folders",
            "action": "rescan",
        },
        {
            "label": "projects.action.settings",
            "action": "settings",
            "separator_before": True,
        },
    ]

def test_catalog_notice_for_skipped_entries_and_clean_load(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(load_issues=["bad uuid", "duplicate path"])

    assert panel.get_catalog_notice() == "projects.status.skipped_entries"
    assert panel.get_has_catalog_notice() is True

    panel._asset_index.load_issues = []
    assert panel.get_catalog_notice() == ""
    assert panel.get_has_catalog_notice() is False

def test_catalog_notice_for_failed_load_and_on_mount_warning(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    panel._catalog_load_failed = True
    assert panel.get_catalog_notice() == "projects.status.load_failed"
    assert panel.get_has_catalog_notice() is True

    monkeypatch.setattr(
        panel,
        "_start_backend_initialization",
        lambda: setattr(panel, "_catalog_load_failed", True),
    )
    monkeypatch.setattr(panel, "_bind_dom_event_listeners", lambda _doc: None)
    monkeypatch.setattr(panel, "_scan_asset_folders", lambda **_kwargs: None)
    panel.on_mount(_Document())
    assert panel.get_has_catalog_notice()
    panel.on_unmount(_Document())

def test_backend_initialization_completes_without_ui_scheduler(panel_module, monkeypatch, tmp_path):
    loaded = threading.Event()

    class _LoadedIndex:
        load_issues = []

        def load(self):
            loaded.set()
            return True

    monkeypatch.setattr(panel_module, "AssetIndex", _LoadedIndex)
    monkeypatch.setattr(
        panel_module,
        "resolve_asset_manager_storage_path",
        lambda: tmp_path / "catalog",
    )
    monkeypatch.setattr(
        panel_module,
        "resolve_default_asset_directory",
        lambda: tmp_path / "assets",
    )
    monkeypatch.setattr(panel_module, "BACKEND_AVAILABLE", True)
    monkeypatch.delattr(panel_module.lf.ui, "schedule_on_ui_thread", raising=False)

    panel = panel_module.AssetManagerPanel()
    monkeypatch.setattr(panel, "_repair_selection", lambda: None)
    monkeypatch.setattr(panel, "_refresh_records", lambda **_kwargs: None)
    monkeypatch.setattr(panel, "_start_catalog_verify", lambda: None)
    monkeypatch.setattr(panel, "_scan_asset_folders", lambda: None)
    updates = []
    monkeypatch.setattr(panel, "_request_model_update", lambda: updates.append(True))

    panel._start_backend_initialization()

    assert loaded.wait(timeout=2.0)
    assert _wait_until(lambda: not panel._backend_load_active)
    assert isinstance(panel._asset_index, _LoadedIndex)
    assert panel._catalog_load_failed is False
    assert updates == [True]
    service = panel._library_service
    assert service is not None
    service.close()
    assert not service._worker.is_alive()


@pytest.mark.parametrize(("remounted", "expected_service_count"), [(False, 1), (True, 2)])
def test_stale_backend_initialization_closes_service_and_recovers_after_remount(
    panel_module, monkeypatch, tmp_path, remounted, expected_service_count
):
    scheduled = []
    services = []

    class _LoadedIndex:
        load_issues = []

        def load(self):
            return True

        def snapshot(self):
            return {"epoch": len(services)}

    class _LibraryService:
        def __init__(self, index):
            self.index = index
            self.closed = False
            services.append(self)

        def _call(self, method, *args, **kwargs):
            return getattr(self.index, method)(*args, **kwargs)

        def snapshot(self):
            return self.index.snapshot()

        def close(self):
            self.closed = True

    class _ImmediateThread:
        def __init__(self, *, target, **_kwargs):
            self._target = target

        def start(self):
            self._target()

    project_operations = import_module("lfs_plugins.project_operations")
    monkeypatch.setattr(project_operations.ProjectOperations, "recover", lambda _self: {})
    monkeypatch.setattr(panel_module, "AssetIndex", _LoadedIndex)
    monkeypatch.setattr(panel_module, "LibraryService", _LibraryService)
    monkeypatch.setattr(panel_module, "BACKEND_AVAILABLE", True)
    monkeypatch.setattr(
        panel_module, "resolve_asset_manager_storage_path", lambda: tmp_path / "catalog"
    )
    monkeypatch.setattr(
        panel_module, "resolve_default_asset_directory", lambda: tmp_path / "assets"
    )
    monkeypatch.setattr(panel_module.lf.ui, "schedule_on_ui_thread", scheduled.append)

    panel = panel_module.AssetManagerPanel()
    monkeypatch.setattr(panel_module.threading, "Thread", _ImmediateThread)
    monkeypatch.setattr(panel, "_repair_selection", lambda: None)
    monkeypatch.setattr(panel, "_refresh_records", lambda **_kwargs: None)
    monkeypatch.setattr(panel, "_start_catalog_verify", lambda: None)
    monkeypatch.setattr(panel, "_scan_asset_folders", lambda: None)
    monkeypatch.setattr(panel, "_subscribe_catalog", lambda: None)
    monkeypatch.setattr(panel, "_request_model_update", lambda: None)

    panel._start_backend_initialization()
    assert len(scheduled) == 1

    panel._mount_generation += 1
    panel._panel_mounted = remounted
    scheduled.pop(0)()

    assert services[0].closed is True
    assert len(services) == expected_service_count
    assert panel._library_service is None

    if remounted:
        assert panel._backend_load_active is True
        assert len(scheduled) == 1
        scheduled.pop(0)()
        assert panel._backend_load_active is False
        assert panel._library_service is services[1]
        assert services[1].closed is False
    else:
        assert panel._backend_load_active is False


def test_unmount_cancels_running_folder_scan(panel_module, monkeypatch):
    started = threading.Event()
    observed = {}

    def fake_scan(_index, cancel_event=None, progress=None):
        observed["event"] = cancel_event
        started.set()
        if cancel_event is not None:
            observed["waited"] = cancel_event.wait(timeout=2.0)
        return _scan_result()

    monkeypatch.setattr(panel_module, "scan_all_asset_folders", fake_scan)
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index()
    panel._scan_asset_folders()
    assert started.wait(timeout=2.0)

    cancel = panel._folder_scan_cancel
    thread = panel._folder_scan_thread
    panel.on_unmount(_Document())

    assert cancel is not None and cancel.is_set()
    assert observed["event"] is cancel
    assert thread is not None
    thread.join(timeout=2.0)
    assert observed.get("waited") is True
    assert not thread.is_alive()

def test_unmount_does_not_join_scan_worker(panel_module):
    class NoJoin:
        ident = 1
        def join(self, *args, **kwargs):
            raise AssertionError("unmount must not join workers")

        def is_alive(self):
            return True

    panel = panel_module.AssetManagerPanel()
    panel._folder_scan_thread = NoJoin()
    panel._folder_scan_cancel = threading.Event()
    panel.on_unmount(_Document())

def test_refresh_during_scan_schedules_exactly_one_rerun(panel_module, monkeypatch):
    started = threading.Event()
    gate = threading.Event()
    calls = []

    def fake_scan(_index, cancel_event=None, progress=None):
        calls.append(1)
        started.set()
        gate.wait(timeout=2.0)
        return _scan_result()

    monkeypatch.setattr(panel_module, "scan_all_asset_folders", fake_scan)
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index()
    panel._scan_asset_folders()
    assert started.wait(timeout=2.0)

    panel._scan_asset_folders()
    panel._scan_asset_folders()
    assert len(calls) == 1

    started.clear()
    gate.set()
    assert _wait_until(lambda: len(calls) == 2)
    assert len(calls) == 2
    assert _wait_until(lambda: not panel._folder_scan_active)
    panel.on_unmount(_Document())

def test_add_folder_scans_only_the_added_folder(panel_module, monkeypatch):
    started = threading.Event()
    one_calls = []
    all_calls = []

    def fake_one(_index, folder_id, directory, cancel_event=None, progress=None):
        one_calls.append((folder_id, directory))
        started.set()
        if cancel_event is not None:
            cancel_event.wait(timeout=2.0)
        return _scan_result()

    def fake_all(_index, cancel_event=None, progress=None):
        all_calls.append(1)
        return _scan_result()

    monkeypatch.setattr(panel_module, "scan_asset_folder", fake_one)
    monkeypatch.setattr(panel_module, "scan_all_asset_folders", fake_all)
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index(
        add_folder=lambda path, recursive=None: SimpleNamespace(
            id="selected-folder", path=path, recursive=recursive
        ),

    )
    assert panel._add_folder_from_path("/tmp/mrnf_local") == "selected-folder"
    assert started.wait(timeout=2.0)
    assert one_calls == [("selected-folder", "/tmp/mrnf_local")]
    assert all_calls == []
    panel.on_unmount(_Document())


def test_rescan_folder_preserves_non_recursive_policy(panel_module):
    calls = []
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(
        folders={
            "selected-folder": {
                "id": "selected-folder",
                "path": "/tmp/mrnf_local",
                "recursive": False,
            }
        }
    )
    panel.refresh_catalog = lambda **kwargs: calls.append(("refresh", kwargs))
    panel._scan_asset_folders = lambda **kwargs: calls.append(("scan", kwargs))

    panel._handle_folder_context_action("rescan", "selected-folder")

    assert calls == [
        ("refresh", {"scan_folders": False}),
        (
            "scan",
            {
                "folder_id": "selected-folder",
                "directory": "/tmp/mrnf_local",
                "recursive": False,
            },
        ),
    ]

def test_on_mount_scans_all_folders_only_before_first_completed_scan(
    panel_module, monkeypatch
):
    started = threading.Event()
    gate = threading.Event()
    calls = []

    def fake_all(_index, cancel_event=None, progress=None):
        calls.append("all")
        started.set()
        gate.wait(timeout=2.0)
        return _scan_result()

    monkeypatch.setattr(panel_module, "scan_all_asset_folders", fake_all)
    monkeypatch.setattr(
        panel_module,
        "scan_asset_folder",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("mount must scan all folders")
        ),
    )
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index()
    monkeypatch.setattr(panel, "_bind_dom_event_listeners", lambda _doc: None)
    panel_module._folder_scan_completed_in_process = False

    panel.on_mount(_Document())
    assert started.wait(timeout=2.0)
    assert calls == ["all"]
    gate.set()
    assert _wait_until(lambda: not panel._folder_scan_active)
    assert panel_module._folder_scan_completed_in_process is True

    started.clear()
    panel.on_unmount(_Document())
    panel._panel_mounted = True
    panel.on_mount(_Document())
    assert calls == ["all"]
    assert not started.is_set()
    panel.on_unmount(_Document())

def test_refresh_during_scan_cancels_and_shows_stopped_status(panel_module, monkeypatch):
    started = threading.Event()
    calls = []

    def fake_scan(_index, cancel_event=None, progress=None):
        calls.append(1)
        started.set()
        if cancel_event is not None:
            cancel_event.wait(timeout=2.0)
        return _scan_result(cancelled=True)

    monkeypatch.setattr(panel_module, "scan_all_asset_folders", fake_scan)
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index()
    panel._scan_asset_folders()
    assert started.wait(timeout=2.0)
    assert panel.get_scan_active() is True

    panel.refresh_catalog()
    assert panel._folder_scan_cancel is not None and panel._folder_scan_cancel.is_set()
    assert _wait_until(lambda: not panel._folder_scan_active)
    assert len(calls) == 1
    assert panel.get_scan_active() is False
    assert panel.get_scan_status() == "Scan stopped"
    assert panel.get_has_scan_status() is True
    assert panel.get_refresh_action_tooltip() == "projects.tooltip.refresh"
    panel.on_unmount(_Document())

def test_scan_status_reads_worker_progress_counters(panel_module, monkeypatch):
    started = threading.Event()
    gate = threading.Event()

    def fake_scan(_index, cancel_event=None, progress=None):
        if progress is not None:
            progress.report(
                directories=12, projects=3, current_root="/tmp/mrnf_local"
            )
        started.set()
        gate.wait(timeout=2.0)
        return _scan_result()

    monkeypatch.setattr(panel_module, "scan_all_asset_folders", fake_scan)
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index()
    panel._scan_asset_folders()
    assert started.wait(timeout=2.0)
    assert panel.get_scan_active() is True
    assert panel.get_scan_status() == (
        "Scanning mrnf_local: 12 folders, 3 projects found"
    )
    assert panel.get_has_scan_status() is True
    assert panel.get_refresh_action_tooltip() == "projects.action.stop_scan"
    panel._published_scan_status = ""
    panel._published_scan_active = False
    assert panel.on_update(_Document()) is True
    assert "scan_status" in panel._handle.dirty_fields
    gate.set()
    assert _wait_until(lambda: not panel._folder_scan_active)
    panel.on_unmount(_Document())

def test_use_found_location_relinks_selected_asset(panel_module):
    asset = _project(
        exists=False,
        available=False,
        status="MISSING",
        relocation_candidate="/tmp/found.licht",
    )
    relinked = []
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(
        assets={asset["id"]: asset},
        relink_asset=lambda asset_id, path: relinked.append((asset_id, path)) or True,

    )
    panel._selected_asset_ids = {asset["id"]}
    panel._selection_cursor_id = asset["id"]
    panel._update_selection_type()
    panel.refresh_catalog = lambda **_kwargs: relinked.append("refresh")

    assert panel.get_selected_asset_has_relocation_candidate() is True
    assert panel.get_selected_asset_relocation_candidate() == "/tmp/found.licht"
    assert panel.get_selected_asset_has_folder() is True

    panel.on_use_found_location()

    assert relinked == [(asset["id"], "/tmp/found.licht"), "refresh"]

def test_context_menu_shows_use_found_location_only_with_candidate(panel_module):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    panel._inspection_by_asset[asset["id"]] = {"details": object()}
    items = panel._asset_context_menu_items(asset)
    assert [item["action"] for item in items] == [
        "load",
        "project:rename",
        "project:update_thumbnail",
        "inspector",
        "project:clean",
        "project:compact_content",
        "show_in_folder",
        "remove",
        "trash",
        "project:export_as",
        "gallery:publish",
    ]
    assert [item.get("separator_before", False) for item in items] == [
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
    ]

    asset["relocation_candidate"] = "/tmp/found.licht"
    assert "use_found_location" in [
        item["action"] for item in panel._asset_context_menu_items(asset)
    ]

def test_identity_mismatch_exposes_locate_and_relinks(panel_module):
    asset = _project(status="IDENTITY_MISMATCH", exists=True, available=False)
    relinked = []
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(
        assets={asset["id"]: asset},
        relink_asset=lambda asset_id, path: relinked.append((asset_id, path)) or True,

    )
    panel._selected_asset_ids = {asset["id"]}
    panel._selection_cursor_id = asset["id"]
    panel._update_selection_type()
    panel.refresh_catalog = lambda **_kwargs: None
    panel_module.lf._test_state.dialog_path = "/tmp/correct.licht"

    assert panel.get_selected_asset_can_locate() is True
    assert panel.get_selected_asset_file_missing() is False
    assert panel.get_locate_section_title() == "projects.status.identity_mismatch"
    assert panel._project_status_label(asset) == "projects.status.identity_mismatch"

    root = Path(__file__).resolve().parents[2]
    rml = (root / "src/visualizer/gui/rmlui/resources/asset_manager.rml").read_text()
    assert 'data-if="selected_asset_can_locate"' in rml
    assert 'data-if="selected_asset_file_missing"' not in rml

    panel.on_locate_file()
    assert relinked == [(asset["id"], "/tmp/correct.licht")]

def test_completed_save_registers_new_project_inside_project_location(panel_module):
    registered = []
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index(
        find_asset_by_path=lambda _path: None,
        folder_id_for_path=lambda path: "default" if path.startswith("/tmp/projects") else None,
        register_licht_asset=lambda path: registered.append(path) or SimpleNamespace(id="new"),

    )
    polls = [
        {"running": False, "generation": 4, "path": "", "error": ""},
        {"running": False, "generation": 5, "path": "/tmp/projects/new.licht", "error": ""},
    ]
    panel_module.lf.project_poll_write = lambda: polls.pop(0)

    assert panel._refresh_after_project_write() is False
    assert panel._refresh_after_project_write() is True
    assert registered == ["/tmp/projects/new.licht"]

def test_completed_save_outside_folder_is_ignored(panel_module):
    registered = []
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index(
        find_asset_by_path=lambda _path: None,
        folder_id_for_path=lambda _path: None,
        register_licht_asset=lambda path: registered.append(path),

    )
    polls = [
        {"running": False, "generation": 4, "path": "", "error": ""},
        {"running": False, "generation": 5, "path": "/tmp/outside/new.licht", "error": ""},
    ]
    panel_module.lf.project_poll_write = lambda: polls.pop(0)

    assert panel._refresh_after_project_write() is False
    assert panel._refresh_after_project_write() is False
    assert registered == []

def test_missing_thumbnails_use_the_project_icon(panel_module):
    panel = panel_module.AssetManagerPanel()
    row = panel._format_asset_for_ui(
        _project(name="Bicycle Scene Extra Words", has_preview=False)
    )
    assert row["has_preview"] is False
    assert row["shows_placeholder"] is True
    assert "placeholder_label" not in row

    root = Path(__file__).resolve().parents[2]
    rml = (root / "src/visualizer/gui/rmlui/resources/asset_manager.rml").read_text()
    rcss = (root / "src/visualizer/gui/rmlui/resources/asset_manager.rcss").read_text()
    theme = (root / "src/visualizer/gui/rmlui/resources/asset_manager.theme.rcss").read_text()
    assert 'data-if="asset.shows_placeholder"' in rml
    assert rml.count('../icon/lichtfeld.png') == 3  # gallery, list, and quick look
    assert "{{asset.placeholder_label}}" not in rml
    assert "{{quick_look_placeholder}}" not in rml
    assert ".asset-thumbnail-placeholder > img" in rcss
    assert "background-color: @{darken(primary,0.40)};" in theme


def test_viewport_thumbnail_capture_refuses_a_different_active_project(panel_module):
    panel_module.lf.project_poll_write = lambda: {
        "path": "/tmp/other-project.licht"
    }
    exports = []
    panel_module.lf.export_viewport_image = lambda *args: exports.append(args)

    with pytest.raises(RuntimeError, match="no longer belongs to this project"):
        panel_module.AssetManagerPanel._capture_viewport_preview(
            "/tmp/target-project.licht", "target"
        )
    assert exports == []


def test_viewport_thumbnail_uses_active_project_write_not_closed_file(
    panel_module, monkeypatch, tmp_path
):
    from lfs_plugins import project_operations

    project_path = tmp_path / "active.licht"
    project_path.write_bytes(b"project")
    asset = _project(path=str(project_path))
    closed = []
    applied = []

    def export_viewport_image(target, fmt, *args, **kwargs):
        Path(target).write_bytes(_MIN_PNG)

    def fail_closed(name):
        def inner(*_args, **_kwargs):
            closed.append(name)
            raise AssertionError(f"closed-file {name}")

        return inner

    io = SimpleNamespace(
        inspect_project_card=lambda _path: SimpleNamespace(
            project_uuid=asset["id"], commit_uuid=asset["commit_uuid"]
        ),
        backup_project_file=fail_closed("backup_project_file"),
        run_project_operation=fail_closed("run_project_operation"),
        set_project_preview=fail_closed("set_project_preview"),
    )
    store = project_operations.ProjectOperations(io, tmp_path / "records")
    monkeypatch.setattr(project_operations, "ProjectOperations", lambda _io: store)
    monkeypatch.setattr(panel_module.lf, "io", io, raising=False)
    panel_module.lf.project_poll_write = lambda: {
        "path": str(project_path),
        "running": False,
        "error": "",
    }
    panel_module.lf.get_render_scene = lambda: SimpleNamespace(total_gaussian_count=8)
    panel_module.lf.export_viewport_image = export_viewport_image
    panel_module.lf.project_set_preview = lambda data, wait=False, **kwargs: applied.append(
        (bytes(data), wait, kwargs.get("path"), kwargs.get("project_uuid"))
    )

    class InlineThread:
        def __init__(self, target, **_kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(panel_module.threading, "Thread", InlineThread)
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index(assets={asset["id"]: asset})
    panel._inspection_by_asset[asset["id"]] = {
        "card": SimpleNamespace(
            project_uuid=asset["id"], commit_uuid=asset["commit_uuid"]
        )
    }
    monkeypatch.setattr(panel, "refresh_catalog", lambda **_kwargs: None)
    monkeypatch.setattr(panel, "_request_model_update", lambda: None)
    monkeypatch.setattr(panel, "_dirty_selection", lambda: None)

    panel._dialog_data = {"source": "viewport"}
    assert panel._start_thumbnail_operation(asset)
    assert closed == []
    assert applied == [(_MIN_PNG, False, str(project_path), asset["id"])]
    assert next(iter(panel._project_operations.values()))["status"] == "completed"


def test_viewport_thumbnail_capture_applies_preview_to_active_project(panel_module, tmp_path):
    project_path = tmp_path / "active.licht"
    project_path.write_bytes(b"project")
    native_calls = []
    applied = []
    panel_module.lf.project_poll_write = lambda: {"path": str(project_path), "running": False}
    panel_module.lf.get_render_scene = lambda: SimpleNamespace(total_gaussian_count=3)
    panel_module.lf.export_viewport_image = lambda target, fmt, *args, **kwargs: Path(
        target
    ).write_bytes(_MIN_PNG)
    panel_module.lf.project_set_preview = lambda data, wait=False, **kwargs: applied.append(
        (bytes(data), wait, kwargs.get("path"), kwargs.get("project_uuid"))
    )
    panel_module.lf.io = SimpleNamespace(
        set_project_preview=lambda *args: native_calls.append(("set_project_preview", args))
    )

    panel_module.AssetManagerPanel._capture_viewport_preview(str(project_path), "target")
    assert applied == [(_MIN_PNG, False, str(project_path), "target")]
    assert native_calls == []


def test_external_thumbnail_write_refreshes_recent_card_and_inspector(panel_module, tmp_path):
    project_path = tmp_path / "project-a.licht"
    project_path.write_bytes(b"saved")
    panel_module.lf.project_recent_files = lambda: [str(project_path)]
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index()
    panel._panel_mounted = True
    asset_id = next(iter(panel._recent_only_assets()))
    panel._inspection_by_asset[asset_id] = {"card": object(), "details": object()}
    invalidated = []
    refreshed = []
    panel._inspection_pipeline = SimpleNamespace(invalidate=invalidated.append)
    panel._refresh_records = lambda **kwargs: refreshed.append(kwargs)
    panel._dirty_selection = lambda: None
    panel._start_inspection_refresh = lambda: refreshed.append("inspection")

    panel.refresh_after_thumbnail_write(str(project_path))

    assert invalidated == [asset_id]
    assert asset_id not in panel._inspection_by_asset
    assert refreshed == [{"assets": True}, "inspection"]


def test_viewport_thumbnail_capture_refuses_project_switch_after_capture(
    panel_module, tmp_path
):
    project_path = tmp_path / "active.licht"
    project_path.write_bytes(b"project")
    applied = []
    exported = []

    def poll_write():
        if exported:
            return {"path": str(tmp_path / "other.licht"), "running": False}
        return {"path": str(project_path), "running": False}

    def export_viewport_image(target, fmt, *args, **kwargs):
        Path(target).write_bytes(_MIN_PNG)
        exported.append(True)

    panel_module.lf.project_poll_write = poll_write
    panel_module.lf.get_render_scene = lambda: SimpleNamespace(total_gaussian_count=3)
    panel_module.lf.export_viewport_image = export_viewport_image
    panel_module.lf.project_set_preview = lambda data, wait=False, **kwargs: applied.append(
        data
    )

    with pytest.raises(RuntimeError, match="no longer belongs to this project"):
        panel_module.AssetManagerPanel._capture_viewport_preview(
            str(project_path), "target"
        )
    assert exported == [True]
    assert applied == []


def test_thumbnail_source_probe_rejects_unavailable_embedded_and_empty_viewport(panel_module):
    panel_module.lf.project_poll_write = lambda: {
        "path": "/tmp/target-project.licht"
    }
    panel_module.lf.get_render_scene = lambda: SimpleNamespace(total_gaussian_count=0)
    panel_module.lf.export_viewport_image = lambda *_args: None
    panel_module.lf.io = SimpleNamespace(
        inspect_project_thumbnail_sources=lambda _path: SimpleNamespace(
            first_dataset_image=False,
            first_embedded_image=False,
        )
    )
    panel = panel_module.AssetManagerPanel.__new__(panel_module.AssetManagerPanel)

    assert panel._thumbnail_source_availability("/tmp/target-project.licht") == (False, False)
    assert not panel._has_renderable_project_viewport("/tmp/target-project.licht")
    panel_module.lf.get_render_scene = lambda: SimpleNamespace(total_gaussian_count=3)
    assert panel._has_renderable_project_viewport("/tmp/target-project.licht")

def test_data_if_model_fields_are_boolean_bindings(panel_module):
    root = Path(__file__).resolve().parents[2]
    rml = (root / "src/visualizer/gui/rmlui/resources/asset_manager.rml").read_text()
    expressions = re.findall(r'\bdata-if="([^"]+)"', rml)
    assert expressions

    asset = _project(
        has_preview=False,
        relocation_candidate="/tmp/found.licht",
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={asset["id"]: asset})
    panel._selected_asset_ids = {asset["id"]}
    panel._selection_cursor_id = asset["id"]
    panel._update_selection_type()

    model = _BindingModel()
    panel.on_bind_model(_BindingContext(model))
    formatted = panel._format_asset_for_ui(asset)
    folders = panel.get_folder_list()
    assert folders

    plain = re.compile(r"^!?[A-Za-z_][A-Za-z0-9_]*$")
    dotted = re.compile(r"^!?([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)$")
    for expr in expressions:
        if plain.fullmatch(expr):
            name = expr[1:] if expr.startswith("!") else expr
            assert name in model.func_bindings, expr
            result = model.func_bindings[name]()
            assert isinstance(result, bool), (expr, type(result), result)
            continue
        match = dotted.fullmatch(expr)
        assert match, f"unsupported data-if expression: {expr}"
        scope, field = match.group(1), match.group(2)
        if scope == "asset":
            assert field in formatted, expr
            assert isinstance(formatted[field], bool), (expr, type(formatted[field]))
        elif scope == "folder":
            assert field in folders[0], expr
            assert isinstance(folders[0][field], bool), (expr, type(folders[0][field]))
        elif scope == "part":
            from lfs_plugins.project_inspector import contents_rows
            parts = contents_rows(asset, SimpleNamespace(), tr=lambda key: key,
                                  format_size=str, format_time=str)
            assert parts and all(isinstance(part[field], bool) for part in parts), expr
        else:
            raise AssertionError(f"unsupported data-if scope: {expr}")

def test_library_identity_failure_is_visible_in_projects(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = SimpleNamespace(last_error="The project identity changed. Refresh Projects and try again.",
                                        update_asset=lambda *_args, **_kwargs: None)
    assert panel._library_command("update_asset", "project", name="Renamed") is None
    assert "project identity changed" in panel._catalog_notice
    assert "project identity changed" in panel.get_catalog_notice()


def test_on_mount_shows_cached_rows_without_inspecting(
    panel_module, monkeypatch, tmp_path
):
    from lfs_plugins.asset_index import AssetIndex
    monkeypatch.setattr(panel_module, "resolve_default_asset_directory", lambda: tmp_path)

    inspect_calls = []
    projects = {}
    inspections = {}
    for index in range(34):
        project_uuid = str(uuid.uuid4())
        path = tmp_path / f"{project_uuid}.licht"
        path.write_bytes(b"container")
        projects[project_uuid] = {
            "name": f"P{index:02d}",
            "path": str(path),
            "folder_id": "default",
        }
        inspections[path.name] = SimpleNamespace(
            project_uuid=project_uuid,
            file_uuid=str(uuid.uuid4()),
            commit_uuid=str(uuid.uuid4()),
            generation=1,
            created_at_unix_ns=100,
            saved_at_unix_ns=200,
            physical_file_size=1234,
            role=SimpleNamespace(name="MASTER"),
            open_state=SimpleNamespace(name="OPEN"),
            has_preview=False,
            fallback_preview_path="",
        )

    def inspect(path):
        inspect_calls.append(path)
        time.sleep(0.002)
        return inspections[Path(path).name]

    monkeypatch.setattr(AssetIndex, "_inspect_path", staticmethod(inspect))
    verify_done = threading.Event()
    original_verify_catalog = panel_module.verify_catalog_projects

    def verify_catalog(*args, **kwargs):
        try:
            return original_verify_catalog(*args, **kwargs)
        finally:
            verify_done.set()

    monkeypatch.setattr(panel_module, "verify_catalog_projects", verify_catalog)
    library_path = tmp_path / "library.json"
    library_path.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "folders": {"default": {"path": str(tmp_path)}},
                "projects": projects,
            }
        ),
        encoding="utf-8",
    )
    index = AssetIndex(library_path=library_path, default_folder_path=tmp_path)
    loaded_at = time.perf_counter()
    assert index.load() is True
    load_ms = (time.perf_counter() - loaded_at) * 1000
    assert inspect_calls == []
    assert {project.status for project in index.list_projects()} == {"READING"}

    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = index
    panel_module._folder_scan_completed_in_process = True
    monkeypatch.setattr(panel, "_bind_dom_event_listeners", lambda _doc: None)
    monkeypatch.setattr(panel, "_scan_asset_folders", lambda **_kwargs: None)
    refresh_at = {}
    original_refresh = panel._refresh_records

    def timed_refresh(*, assets=False, folders=False):
        refresh_at["inspects"] = len(inspect_calls)
        refresh_at["time"] = time.perf_counter()
        return original_refresh(assets=assets, folders=folders)

    panel._refresh_records = timed_refresh
    ui_callbacks = []
    monkeypatch.setattr(panel_module.lf.ui, "schedule_on_ui_thread", ui_callbacks.append)
    started = time.perf_counter()
    panel.on_mount(_Document())
    mount_to_refresh_ms = (refresh_at["time"] - started) * 1000

    assert refresh_at["inspects"] == 0
    assert panel._last_asset_match_count == 34
    assert {row["status"] for row in panel._handle.records["assets"]} == {"READING"}
    assert mount_to_refresh_ms < 100.0
    panel._mount_timing = {
        "load_ms": load_ms,
        "mount_to_refresh_ms": mount_to_refresh_ms,
    }
    assert verify_done.wait(timeout=2.0)
    assert {project.status for project in index.list_projects()} == {"AVAILABLE"}
    if panel._catalog_verify_thread:
        panel._catalog_verify_thread.join(timeout=2.0)
    for callback in ui_callbacks:
        callback()
    panel.on_update(_Document())
    assert {row["status"] for row in panel._handle.records["assets"]} <= {
        "AVAILABLE",
        "READING",
    }
    panel.on_unmount(_Document())

def test_on_update_publishes_new_catalog_rows(panel_module):
    first = _project()
    second = _project(
        "44444444-4444-4444-8444-444444444444",
        name="Garden",
        path="/tmp/garden.licht",
    )
    epoch = {"value": 1}
    assets = {first["id"]: first}
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index(
        assets=assets,
        catalog_epoch=lambda: epoch["value"],
    )
    panel._catalog_epoch_seen = 1
    panel._refresh_records(assets=True, folders=True)
    assert {row["id"] for row in panel._handle.records["assets"]} == {first["id"]}

    assets[second["id"]] = second
    epoch["value"] = 2
    assert panel.on_update(_Document()) is True
    assert {row["id"] for row in panel._handle.records["assets"]} == {
        first["id"],
        second["id"],
    }

def test_catalog_epoch_removal_repairs_selection_and_closes_inspector(panel_module, monkeypatch):
    asset = _project()
    epoch = {"value": 1}
    panel = panel_module.AssetManagerPanel()
    panel._panel_mounted = False
    panel._handle = _Handle()
    panel._asset_index = _index(assets={asset["id"]: asset}, catalog_epoch=lambda: epoch["value"])
    panel._catalog_epoch_seen = 1
    panel._selected_folder_id = panel_module.SCOPE_ALL
    panel._select_asset_id(asset["id"])
    panel._inspector_expanded = True
    panel._refresh_records(assets=True, folders=True)
    refreshes = []
    inspections = []
    refresh = panel._refresh_records
    def refresh_records(**kwargs):
        refreshes.append((kwargs, panel.get_selected_asset_id(), panel._selection_type, panel._inspector_expanded))
        refresh(**kwargs)
    monkeypatch.setattr(panel, "_refresh_records", refresh_records)
    monkeypatch.setattr(panel, "_start_inspection_refresh", lambda: inspections.append(
        (panel.get_selected_asset_id(), list(panel._handle.records["assets"]))
    ))

    panel._asset_index.assets.clear()
    epoch["value"] = 2
    assert panel._publish_catalog_if_changed() is True

    assert panel._selected_asset_ids == set()
    assert panel._selection_cursor_id is None
    assert panel._selection_anchor_id is None
    assert panel._selection_type == "none"
    assert panel._inspector_expanded is False
    assert refreshes == [({"assets": True, "folders": True}, "", "none", False)]
    assert inspections == [("", [])]
    assert panel._publish_catalog_if_changed() is False
    assert len(refreshes) == len(inspections) == 1


def _gallery_fixture(panel_module):
    from lfs_plugins.gallery_sync import shared_fields
    panel = panel_module.AssetManagerPanel()
    local = _project(commit_uuid='saved')
    remote = dict(id='scene',title='Published project',description='',visibility='private',revision='r1',status='ready',sourceFormat='licht',contentLength=42,viewerSettings={}, contentRevision='r1', metadataRevision='r1')
    panel._asset_index = _index(assets={local['id']:local})
    panel._gallery_state = dict(identity='account',signed_in=True,connected=True,checkedAt=1,
        links={local['id']:dict(sceneId='scene',revision='r1',commitUuid='saved',sharedFields=shared_fields(remote), contentRevision='r1', metadataRevision='r1')},
        scenes=[remote,dict(remote,id='remote-only',title='Remote only')],jobs=[])
    panel._portal_account_snapshot = lambda: SimpleNamespace(
        signed_in=panel._gallery_state.get("signed_in", False),
        authorized=panel._gallery_state.get("signed_in", False),
        linking=False, disconnecting=False,
    )
    return panel,local,remote


def test_gallery_pull_review_defaults_to_project_location_with_other_watched_folder(panel_module, monkeypatch, tmp_path):
    from lfs_plugins import asset_gallery_ui, gallery_file_panel

    panel, _local, remote = _gallery_fixture(panel_module)
    default = tmp_path / "default"
    other = tmp_path / "other"
    default.mkdir()
    other.mkdir()
    panel._asset_index.folders = {
        "default": {"id": "default", "name": "default", "path": str(default)},
        "other": {"id": "other", "name": "other", "path": str(other)},
    }
    panel._gallery_last_folder = "other"
    monkeypatch.setattr(asset_gallery_ui, "resolve_default_asset_directory", lambda: default)
    monkeypatch.setattr(asset_gallery_ui, "tr", lambda key, **values: f"{values['name']} (default)" if key == "review.default_folder" else key)
    panel._gallery_scene = lambda _asset: remote
    panel._controller = lambda: SimpleNamespace(safe_filename=lambda _title: "download.licht", upload_format="sog")
    reviews = []
    monkeypatch.setattr(gallery_file_panel, "open_gallery_file_panel", lambda **kwargs: reviews.append(kwargs))

    panel._pull_gallery_asset({"id": "remote:remote-only"})

    assert reviews[0]["fields"]["pull_folder"] == str(default)
    assert reviews[0]["pull_folders"] == [
        {"name": "default (default)", "path": str(default)},
        {"name": "other", "path": str(other)},
    ]


def test_gallery_details_prefill_uses_unpublished_catalog_draft(panel_module):
    panel = panel_module.AssetManagerPanel()
    asset = _project(name="project-a", gallery_details_draft={"title": "Gallery title", "description": "Prepared text"})
    panel._asset_index = _index(assets={asset["id"]: asset})
    panel._gallery_state = {"links": {}, "scenes": []}

    assert panel._gallery_details(asset) == {"title": "Gallery title", "description": "Prepared text"}


def test_linked_gallery_details_ignore_leftover_catalog_draft(panel_module):
    panel, asset, _scene = _gallery_fixture(panel_module)
    asset["gallery_details_draft"] = {"title": "Old draft", "description": "Old text"}
    assert panel._gallery_details(asset) == {"title": "Published project", "description": ""}
    panel._gallery_state["links"][asset["id"]]["localFields"] = {
        "title": "Pending title", "description": "Pending text", "viewerSettings": {}
    }
    assert panel._gallery_details(asset) == {"title": "Pending title", "description": "Pending text"}


def test_gallery_inspector_has_title_description_and_edit_action(panel_module):
    template = (Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources/asset_manager.rml").read_text()
    gallery_section = template.split('class="inspector-section inspector-section-gallery"', 1)[1].split('class="inspector-section"', 1)[0]
    assert "{{inspector_gallery_title}}" in gallery_section
    assert "{{inspector_gallery_description}}" in gallery_section
    assert "open_gallery_details" in gallery_section


def test_gallery_inspector_reads_link_and_saves_pending_details(panel_module, monkeypatch):
    from html.parser import HTMLParser

    panel, asset, scene = _gallery_fixture(panel_module)
    description = 'first line\n"quoted" <tag> & 😀 https://example.com/a?x=1&y=2\n'
    panel._gallery_state["identity"] = "account"
    panel._gallery_state["links"][asset["id"]]["localFields"] = {
        "title": "Local title", "description": description, "viewerSettings": {"camera": 1}
    }
    panel._select_asset_id(asset["id"])
    assert panel._gallery_details() == {"title": "Local title", "description": description}
    assert panel._can_edit_gallery_details()
    forms = []
    monkeypatch.setattr(panel_module.lf.ui, "form_dialog", lambda *args, **kwargs: forms.append((args, kwargs)), raising=False)
    saved = []
    service = SimpleNamespace(identity=lambda: "account", set_local_details=lambda *args: saved.append(args))
    monkeypatch.setattr(panel, "_controller", lambda: SimpleNamespace(service=service, _schedule_poll=lambda: None))
    panel.open_gallery_details()
    assert 'name="gallery_title"' in forms[-1][0][2]
    assert 'name="gallery_description"' in forms[-1][0][2]
    markup = forms[-1][0][2]

    class TextareaParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.in_textarea = False
            self.value = []
            self.attributes = {}

        def handle_starttag(self, tag, attrs):
            self.in_textarea = tag == "textarea"
            if self.in_textarea:
                self.attributes = dict(attrs)

        def handle_endtag(self, tag):
            if tag == "textarea":
                self.in_textarea = False

        def handle_data(self, value):
            if self.in_textarea:
                self.value.append(value)

    parser = TextareaParser()
    parser.feed(markup)
    assert parser.attributes["value"] == description
    assert "".join(parser.value) == ""

    edited = 'edited\n"quotes" < > & 😀 https://example.com/?a=1&b=2\n'
    panel._read_project_form({"gallery_title": "Edited title", "gallery_description": edited})
    panel.confirm_project_dialog()
    assert saved == [(asset["id"], "Edited title", edited)]


def test_gallery_description_textarea_can_scroll_multiline(panel_module):
    css = (Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources/modal_overlay.rcss").read_text()
    assert ".form-modal .modal-field--multiline textarea" in css
    assert "max-height: none" in css
    assert "overflow-y: auto" in css


def test_recent_only_gallery_details_need_a_link(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    recent = _project(id="recent:project-a", recent_only=True, native_project_uuid="project-a")
    panel._gallery_state = {"links": {}}
    monkeypatch.setattr(panel, "_get_selected_asset", lambda: recent)
    assert not panel._can_edit_gallery_details()
    panel._gallery_state["links"]["project-a"] = {"sceneId": "scene"}
    assert panel._can_edit_gallery_details()


def test_unpublished_gallery_details_persist_without_renaming(panel_module, monkeypatch, tmp_path):
    from lfs_plugins.asset_index import AssetIndex

    project_id = str(uuid.uuid4())
    project_path = tmp_path / "project-a.licht"
    project_path.write_bytes(b"local project")
    catalog = tmp_path / "library.json"
    catalog.write_text(json.dumps({
        "schema_version": 6,
        "folders": {"default": {"path": str(tmp_path)}},
        "projects": {project_id: {"path": str(project_path), "folder_id": "default", "name": "project-a", "name_origin": "user", "future_field": 7}},
    }))
    index = AssetIndex(library_path=catalog, default_folder_path=tmp_path)
    assert index.load()
    assert "gallery_details_draft" not in index.get_asset_dict(project_id)
    monkeypatch.setattr(index, "_inspect_path", lambda _path, *_args: SimpleNamespace(project_uuid=project_id))
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = index
    panel._gallery_state = {"links": {}, "scenes": []}
    panel._select_asset_id(project_id)
    assert panel._can_edit_gallery_details()
    monkeypatch.setattr(panel_module.lf.ui, "form_dialog", lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(panel, "refresh_catalog", lambda **kwargs: None)
    panel.open_gallery_details()
    panel._read_project_form({"gallery_title": "Prepared title", "gallery_description": "Prepared description"})
    panel.confirm_project_dialog()
    saved = json.loads(catalog.read_text())["projects"][project_id]
    assert saved["gallery_details_draft"] == {"title": "Prepared title", "description": "Prepared description"}
    assert saved["future_field"] == 7
    assert saved["name"] == "project-a"
    reloaded = AssetIndex(library_path=catalog, default_folder_path=tmp_path)
    assert reloaded.load()
    assert reloaded.get_asset_dict(project_id)["gallery_details_draft"] == saved["gallery_details_draft"]
    assert panel._gallery_details(reloaded.get_asset_dict(project_id))["title"] == "Prepared title"


@pytest.mark.parametrize("panel_available", [True, False])
def test_file_menu_publish_review_prefills_unpublished_draft(panel_module, monkeypatch, tmp_path, panel_available):
    from lfs_plugins import asset_index, file_menu, gallery_controller, gallery_file_panel

    project_id = str(uuid.uuid4())
    path = tmp_path / "project-a.licht"
    path.write_bytes(b"local project")
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={project_id: {
        "id": project_id, "path": str(path), "name": "project-a",
        "gallery_details_draft": {"title": "Prepared title", "description": "Prepared text"},
    }})
    monkeypatch.setattr(panel_module.lf.ui, "get_panel_object", lambda panel_id: panel if panel_available else None, raising=False)
    monkeypatch.setattr(asset_index, "AssetIndex", lambda: pytest.fail("File menu opened a second catalog"))
    monkeypatch.setattr(file_menu, "_project_has_path", lambda: True)
    monkeypatch.setattr(panel_module.lf, "project_poll_write", lambda: {"path": str(path)}, raising=False)
    monkeypatch.setattr(panel_module.lf, "get_scene", lambda: SimpleNamespace(get_nodes=lambda: []), raising=False)
    monkeypatch.setattr(panel_module.lf, "io", SimpleNamespace(inspect_project_card=lambda _path: SimpleNamespace(
        project_uuid=project_id, title="File title", commit_uuid="saved", file_uuid="file", physical_file_size=1, has_preview=False
    )), raising=False)
    monkeypatch.setattr(gallery_controller, "get_gallery_controller", lambda: SimpleNamespace(
        snapshot=lambda: {"links": {}, "scenes": [], "jobs": []}, upload_format="sog"
    ))
    reviews = []
    monkeypatch.setattr(gallery_file_panel, "open_gallery_file_panel", lambda **kwargs: reviews.append(kwargs))

    file_menu._publish_current_project_to_gallery()

    assert reviews[0]["fields"]["title"] == ("Prepared title" if panel_available else "File title")
    assert reviews[0]["fields"]["description"] == ("Prepared text" if panel_available else "")


def test_publish_review_keeps_the_entered_details_for_the_next_attempt(panel_module, monkeypatch, tmp_path):
    # A failed upload is retried from a fresh review, which must offer the typed details, not the project name.
    from lfs_plugins import gallery_file_panel
    from lfs_plugins.asset_index import AssetIndex

    project_id = str(uuid.uuid4())
    project_path = tmp_path / "project-a.licht"
    project_path.write_bytes(b"local project")
    catalog = tmp_path / "library.json"
    catalog.write_text(json.dumps({
        "schema_version": 6,
        "folders": {"default": {"path": str(tmp_path)}},
        "projects": {project_id: {"path": str(project_path), "folder_id": "default", "name": "project-a", "name_origin": "user"}},
    }))
    index = AssetIndex(library_path=catalog, default_folder_path=tmp_path)
    assert index.load()
    monkeypatch.setattr(index, "_inspect_path", lambda _path, *_args: SimpleNamespace(project_uuid=project_id))
    library = panel_module.AssetManagerPanel()
    library._asset_index = index
    library._gallery_state = {"links": {}, "scenes": []}
    monkeypatch.setattr(library, "refresh_catalog", lambda **kwargs: None)
    state = {"identity": "account", "signed_in": True, "links": {}}
    published = []
    controller = SimpleNamespace(
        service=SimpleNamespace(identity=lambda: "account"), upload_format="sog", snapshot=lambda: state,
        subscribe=lambda changed: (changed(state), lambda: None)[1],
        publish_asset=lambda asset, details, upload_format, **kwargs: published.append(details))
    monkeypatch.setattr(panel_module.lf.ui, "get_panel_object",
                        lambda panel_id: library if panel_id == "lfs.asset_manager" else None, raising=False)
    monkeypatch.setattr(panel_module.lf.ui, "set_panel_enabled", lambda *_args: None, raising=False)
    monkeypatch.setattr(panel_module.lf.ui, "request_redraw", lambda: None, raising=False)
    monkeypatch.setattr(panel_module.lf, "project_poll_write", lambda: {"path": ""}, raising=False)
    review = gallery_file_panel.GalleryFilePanel()
    review.show(controller=controller, asset=index.get_asset_dict(project_id), scene=None, action="publish",
                fields={"title": "project-a", "description": "", "upload_format": "sog"})
    review._set("title", "Playground")
    review._set("description", "Small training of a playground")
    review._submit()

    assert published[0]["title"] == "Playground"
    assert library._gallery_details(index.get_asset_dict(project_id)) == {
        "title": "Playground", "description": "Small training of a playground"}


def test_missing_filter_removes_the_shown_missing_entries_only(panel_module, monkeypatch, tmp_path):
    from lfs_plugins.asset_index import AssetIndex

    present_id, missing_id, other_missing_id = (str(uuid.uuid4()) for _ in range(3))
    present = tmp_path / "present.licht"
    present.write_bytes(b"local project")
    catalog = tmp_path / "library.json"
    catalog.write_text(json.dumps({
        "schema_version": 6,
        "folders": {"default": {"path": str(tmp_path)}},
        "projects": {
            present_id: {"path": str(present), "folder_id": "default", "name": "present", "name_origin": "user"},
            missing_id: {"path": str(tmp_path / "archived.licht"), "folder_id": "default", "name": "archived", "name_origin": "user"},
            other_missing_id: {"path": str(tmp_path / "deleted.licht"), "folder_id": "default", "name": "deleted", "name_origin": "user"},
        },
    }))
    index = AssetIndex(library_path=catalog, default_folder_path=tmp_path)
    assert index.load()
    index.reconcile_all()
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = index
    monkeypatch.setattr(panel, "refresh_catalog", lambda **kwargs: None)
    assert not panel.get_can_clean_missing()
    panel._active_filter = "missing"
    panel._search_query = "arch"
    assert panel.get_can_clean_missing()

    panel.on_clean_missing()

    remaining = json.loads(catalog.read_text())["projects"]
    assert set(remaining) == {present_id, other_missing_id}
    assert present.read_bytes() == b"local project"


def test_gallery_union_has_one_linked_pair_and_remote_projection(panel_module):
    panel, local, remote = _gallery_fixture(panel_module)
    panel.select_gallery_scope()
    assert panel._selected_folder_id == '__all__'
    assert panel._active_filter == 'published'
    rows = panel._filtered_assets()
    assert {r['id'] for r in rows} == {local['id'],'remote:remote-only'}
    assert panel.get_all_assets_count() == 2
    assert set(panel._asset_index.assets) == {local['id']}
    assert panel._select_asset_id('remote:remote-only')
    panel._repair_selection()
    assert panel.get_selected_asset_id() == 'remote:remote-only'
    badge = panel._gallery_badge(panel._asset_dict('remote:remote-only'))
    assert badge['gallery_state'] == 'remote_only' and badge['gallery_action'] == 'pull'
    panel._select_folder_id('__all__')
    assert {r['id'] for r in panel._filtered_assets()} == {local['id'], 'remote:remote-only'}


def test_all_projects_scope_includes_gallery_only_rows(panel_module):
    panel, local, _remote = _gallery_fixture(panel_module)

    assert [row["id"] for row in panel._filtered_assets()] == [local["id"], "remote:remote-only"]
    assert panel.get_all_assets_count() == 2
    assert panel.get_local_assets_count() == 1


def test_count_getters_use_detached_catalog_during_verification(panel_module):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    panel._asset_index = _index(count=lambda: pytest.fail("count waited on index lock"))
    panel._library_service = SimpleNamespace(
        snapshot=lambda: pytest.fail("count rebuilt catalog snapshot")
    )
    panel._catalog_snapshot = {"projects": {asset["id"]: asset}, "folders": {}}
    panel._catalog_snapshot_epoch = None

    assert panel.get_all_assets_count() == 1
    assert panel.get_local_assets_count() == 1


def test_mount_does_not_write_unchanged_project_manager_state(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index()
    for name in (
        "_invalidate_recent_scope_cache", "_subscribe_gallery", "_repair_selection",
        "_bind_dom_event_listeners", "_subscribe_reactive_state", "_sync_panel_space_state",
        "_sync_panel_layout", "_sync_asset_window_viewport", "_request_layout_recheck",
        "_refresh_records", "_subscribe_catalog", "_sync_default_folder_path",
        "_refresh_after_project_write", "_start_catalog_verify", "_start_inspection_refresh",
    ):
        monkeypatch.setattr(panel, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(panel, "_catalog_epoch", lambda: 1)
    monkeypatch.setattr(panel_module, "_folder_scan_completed_in_process", True)
    monkeypatch.setattr(panel, "_persist_project_manager_state",
                        lambda: pytest.fail("mount wrote unchanged state"))

    panel.on_mount(SimpleNamespace())


def test_local_projects_scope_keeps_only_local_rows(panel_module):
    panel, local, _remote = _gallery_fixture(panel_module)
    assert panel._select_folder_id("__local__") is True

    assert [row["id"] for row in panel._filtered_assets()] == [local["id"]]


def test_local_projects_filter_combines_with_all_projects(panel_module):
    panel, local, _remote = _gallery_fixture(panel_module)
    panel._set_filter("local")
    assert [row["id"] for row in panel._filtered_assets()] == [local["id"]]
    assert panel._last_asset_scope_count == 2


def test_missing_files_filter_excludes_gallery_only_rows(panel_module):
    panel, _local, _remote = _gallery_fixture(panel_module)
    panel._set_filter("missing")
    assert panel._filtered_assets() == []


@pytest.mark.parametrize("old_scope,expected_filter", [
    ("__local__", "local"),
    ("__gallery__", "published"),
    ("__gallery_attention__", "attention"),
    ("__recent__", "all"),
])
def test_old_scope_migrates_to_filter(panel_module, old_scope, expected_filter):
    panel = panel_module.AssetManagerPanel()
    panel._apply_chrome_payload({"selected_folder_id": old_scope})
    assert panel._selected_folder_id == "__all__"
    assert panel._active_filter == expected_filter


def test_corrupt_old_scope_and_filter_fall_back_to_all_projects(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._apply_chrome_payload({"selected_folder_id": [], "active_filter": {}})
    assert panel._selected_folder_id == "__all__"
    assert panel._active_filter == "all"


def test_gallery_only_filter_keeps_only_gallery_rows_without_local_projects(panel_module):
    panel, _local, _remote = _gallery_fixture(panel_module)
    panel.select_gallery_scope()
    panel._active_filter = "gallery"

    assert [row["id"] for row in panel._filtered_assets()] == ["remote:remote-only"]


def test_projects_menu_returns_from_gallery_without_resetting_local_scope(panel_module):
    panel, local, _remote = _gallery_fixture(panel_module)
    panel.select_gallery_scope()
    assert panel._selected_folder_id == panel_module.SCOPE_ALL
    assert panel._active_filter == 'published'

    panel.select_projects_scope()
    assert panel._selected_folder_id == panel_module.SCOPE_ALL
    assert panel._active_filter == 'all'
    assert {asset['id'] for asset in panel._filtered_assets()} == {local['id'], 'remote:remote-only'}

    panel._selected_folder_id = "default"
    panel.select_projects_scope()
    assert panel._selected_folder_id == "default"


def test_explicit_unlink_hides_catalog_and_origin_associations(panel_module):
    panel, local, remote = _gallery_fixture(panel_module)
    remote["originProjectUuid"] = local["id"]
    local.update(scene_id=remote["id"], gallery={"state": "equal"}, previous_project_uuid="old-project")
    panel._gallery_state["links"]["old-project"] = panel._gallery_state["links"].pop(local["id"])
    panel._gallery_state["unlinkedProjects"] = [local["id"]]

    facts = panel._gallery_facts(local)
    badge = panel._gallery_badge(local)
    assert (facts["relationship"], facts["state"], facts.get("originMatch")) == ("unlinked", "unlinked", None)
    assert badge["gallery_label"] == "projects.gallery.state.unlinked"
    assert badge["gallery_action"] == "publish"
    assert panel._select_asset_id(local["id"])
    assert panel._selected_gallery_action() == "publish"
    assert panel._has_gallery_link() is False
    assert panel._gallery_published_summary() == ""


def test_thumbnail_dialog_only_updates_the_local_project(panel_module):
    panel, local, _ = _gallery_fixture(panel_module)
    panel._select_asset_id(local["id"])
    panel._dialog_kind = "update_thumbnail"
    panel._dialog_data = {"path": local["path"], "source": "viewport",
                          "sources": ["viewport"], "use_gallery_cover": True,
                          "gallery_cover_available": True}
    body, _ = panel._project_form()
    assert 'use_gallery_cover' not in body
    calls = []
    panel._start_project_operation = lambda *args, **kwargs: calls.append(kwargs)
    assert panel._start_thumbnail_operation(local)
    assert len(calls) == 1
    assert calls[0].get("after") is None
    assert calls[0]["reverify_asset"] is True


def test_gallery_attention_scope_and_state_specific_context_menu(panel_module):
    panel, local, remote = _gallery_fixture(panel_module)
    assert panel._gallery_facts(local)['state'] == 'equal'
    local['commit_uuid'] = 'new'
    remote['title'] = 'Portal edit'
    remote['metadataRevision'] = 'metadata-edited'
    assert panel._gallery_facts(local)['state'] == 'diverged'
    panel._select_folder_id('__gallery_attention__')
    assert [r['id'] for r in panel._filtered_assets()] == [local['id']]
    actions = [i['action'] for i in panel._asset_context_menu_items(local)]
    assert actions[0:3] == ['load', 'project:rename', 'inspector']
    assert 'gallery:update' not in actions and 'gallery:publish' not in actions
    remote_actions=[i['action'] for i in panel._asset_context_menu_items(panel._asset_dict('remote:remote-only'))]
    assert remote_actions == ['gallery:pull','gallery:pull_open','gallery:open','gallery:copy','gallery:remove']

def test_needs_attention_filter_only_shows_card_attention_states(panel_module):
    panel, equal, _remote = _gallery_fixture(panel_module)
    clean_local = _project("clean-local")
    unpublished = _project("unpublished")
    missing = _project("missing", status="MISSING", exists=False, available=False)
    diverged = _project("diverged", commit_uuid="local-edit")
    failed_upload = _project("failed-upload")
    panel._asset_index.assets.update({
        clean_local["id"]: clean_local,
        unpublished["id"]: unpublished,
        missing["id"]: missing,
        diverged["id"]: diverged,
        failed_upload["id"]: failed_upload,
    })
    panel._gallery_state["links"][diverged["id"]] = {
        **panel._gallery_state["links"][equal["id"]], "sceneId": "scene",
        "commitUuid": "saved",
    }
    panel._gallery_state["scenes"].append({
        **_remote, "id": "diverged-scene", "originProjectUuid": diverged["id"],
        "contentRevision": "r2", "metadataRevision": "r1",
    })
    panel._gallery_state["links"][diverged["id"]]["sceneId"] = "diverged-scene"
    panel._gallery_state["jobs"] = [{
        "id": "failed", "project": failed_upload["id"], "status": "completed",
        "kind": "upload", "localUpdate": {"state": "failed"}, "message": "Upload failed",
    }]
    panel._active_filter = "attention"
    assert panel._gallery_facts(unpublished)["action"] == "publish"
    assert {a["id"] for a in panel._asset_index.assets.values()
            if panel._asset_matches_filter(a)} == {missing["id"], diverged["id"], failed_upload["id"]}

def test_relink_required_does_not_mark_clean_projects_as_attention(panel_module):
    panel, equal, _remote = _gallery_fixture(panel_module)
    clean_local = _project("clean-local")
    unpublished = _project("unpublished")
    panel._asset_index.assets.update({
        clean_local["id"]: clean_local,
        unpublished["id"]: unpublished,
    })
    panel._gallery_state["relink_required"] = True
    panel._active_filter = "attention"

    assert panel._gallery_facts(equal)["relink_required"] is True
    assert panel._filtered_assets() == []

def test_update_all_visibility_matches_visible_candidates(panel_module):
    panel, local, _remote = _gallery_fixture(panel_module)
    panel.select_gallery_scope()
    model = _BindingModel()
    panel.on_bind_model(_BindingContext(model))
    assert model.func_bindings['gallery_update_all_visible']() is False
    local['commit_uuid'] = 'local-edit'
    assert model.func_bindings['gallery_update_all_visible']() is True

def test_multi_selection_publish_and_update_are_disjoint(panel_module):
    panel,local,remote = _gallery_fixture(panel_module)
    local["commit_uuid"] = "local-edit"
    ready=_project(id='ready',project_uuid='ready')
    missing=_project(id='missing',project_uuid='missing',exists=False,available=False)
    panel._asset_index.assets.update(ready=ready,missing=missing)
    panel._selected_asset_ids={local['id'],'ready','missing'}
    assert panel._gallery_counts()==dict(count=3,ready=1,linked=1,missing=1)

@pytest.mark.parametrize('elapsed,key,count', [(0,'just_now',None),(59,'just_now',None),(60,'minutes',1),
    (3599,'minutes',59),(3600,'hours',1),(86399,'hours',23),(86400,'yesterday',None),(172800,'days',2)])
def test_gallery_relative_time_shared_boundaries(panel_module, monkeypatch, elapsed, key, count):
    from lfs_plugins import asset_gallery_ui as ui
    monkeypatch.setattr(ui, 'tr', lambda key, **values: (key, values))
    assert ui.relative_time(1000, now=1000+elapsed) == ('time.'+key, {} if count is None else {'count': count})

def test_signed_out_gallery_never_claims_offline_or_checked(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._gallery_state = {'signed_in': False, 'offline': True, 'checkedAt': 123,
                            'message': 'Sign in and refresh to connect your gallery.'}
    assert panel._gallery_checked_label().endswith('sidebar.not_checked')
    assert panel._gallery_notice_text() == ''
    model = _BindingModel()
    panel.on_bind_model(_BindingContext(model))
    assert not {'gallery_account', 'gallery_account_reason', 'gallery_has_account_reason'} & model.func_bindings.keys()
    panel._gallery_state['signed_in'] = True
    panel._portal_connection_state = lambda: "connected"
    assert panel._gallery_checked_label().endswith('sidebar.offline')
    panel._gallery_state['relink_required'] = True
    assert panel._gallery_checked_label().endswith('sidebar.not_checked')

def test_old_sidebar_geometry_is_ignored(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel.apply_chrome({'sidebar_height': 176, 'navigator_width': 240, 'folders_collapsed': True})
    assert not {'sidebar_height', 'navigator_width', 'folders_collapsed'} & panel.capture_chrome().keys()

def test_remote_double_click_routes_to_explicit_pull_open(panel_module, monkeypatch):
    panel, local, remote = _gallery_fixture(panel_module)
    actions = []
    monkeypatch.setattr(panel, '_gallery_command', lambda action: actions.append(action))
    panel._load_asset('remote:remote-only')
    assert actions == ['pull_open']
    assert panel.get_selected_asset_id() == 'remote:remote-only'

def test_pull_completion_reloads_catalog_and_selects_new_card(panel_module, monkeypatch):
    panel, local, remote = _gallery_fixture(panel_module)
    panel._gallery_state['identity'] = 'account'
    new = _project(id='pulled', project_uuid='pulled')
    def load():
        panel._asset_index.assets['pulled'] = new
        return True
    panel._asset_index.load = load
    panel._gallery_changed(dict(panel._gallery_state, pulledProject={'id':'pulled','jobId':'job','path':new['path']},
        links={**panel._gallery_state['links'], 'pulled':{'sceneId':'remote-only'}}))
    assert panel.get_selected_asset_id() == 'pulled'
    assert panel._selected_folder_id == '__all__'
    assert panel._active_filter == 'published'
    assert panel._gallery_notice.endswith('info.pulled')

def test_removed_scene_keeps_unlink_action(panel_module):
    panel, local, remote = _gallery_fixture(panel_module)
    panel._select_asset_id(local['id'])
    panel._gallery_state['scenes'] = []
    panel._gallery_state['links'][local['id']]['remoteDeleted'] = True
    assert panel._has_gallery_link()
    assert panel._gallery_scene(local) is None
    actions = panel._gallery_context_items(local)
    assert any(item['action'] == 'gallery:unlink' for item in actions)

def test_D1_undo_window_rearms_after_worker_failure(panel_module, monkeypatch):
    panel, local, remote = _gallery_fixture(panel_module)
    clock = [100.0]
    from lfs_plugins import asset_gallery_ui as ui
    monkeypatch.setattr(ui.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(ui.threading, 'Timer', lambda *args: SimpleNamespace(start=lambda:None, cancel=lambda:None))
    calls = []
    panel._gallery_controller = SimpleNamespace(undo_pull=lambda: calls.append('restore'))
    state = dict(panel._gallery_state, undoPull={'backup':'/backup', 'attempt':0})
    panel._gallery_changed(state)
    panel._gallery_command('undo')
    assert panel._gallery_undo and calls == ['restore']
    clock[0] = 120.0
    panel._gallery_changed(dict(state, undoPull={'backup':'/backup', 'attempt':1, 'error':'localized reason'}))
    assert panel._gallery_undo[0] == float("inf")
    assert panel._gallery_notice == 'localized reason'
    panel._gallery_changed(dict(state, undoPull={'backup':'/backup', 'attempt':2, 'backupMissing':True, 'error':'gone'}))
    assert panel._gallery_undo is None and panel._gallery_notice == 'gone'

# Moved from test_gallery_controller: the Asset Manager owns the editor/open flow.
def test_project_panel_layout_ignores_old_sidebar_state(panel_module):
    panel = panel_module.AssetManagerPanel()
    popup = SimpleNamespace(client_height=600, client_width=640)
    panel._doc = _Document({'asset-popup': popup})
    panel.apply_chrome({'sidebar_height': 1000, 'folders_collapsed': True,
                        'navigator_width': 240, 'bottom_panel_height': 220})
    assert not panel._sync_panel_layout()
    assert panel._main_min_height == 0
    assert not panel._sync_panel_layout()
    popup.client_height = 1000
    assert panel._sync_panel_layout()
    assert panel.capture_chrome()['bottom_panel_height'] == 220

def test_P13_breakpoint_tracks_shell_width_and_panel_space(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    scale = 1.5
    monkeypatch.setattr(panel_module.lf.ui, "get_ui_scale", lambda: scale, raising=False)
    info = SimpleNamespace(space=panel_module.lf.ui.PanelSpace.LEFT_DOCK)
    monkeypatch.setattr(panel_module.lf.ui, "get_panel", lambda _id: info, raising=False)
    shell = SimpleNamespace(client_width=1280 * scale)
    popup = SimpleNamespace(client_width=1280 * scale, client_height=700 * scale)
    panel._doc = _Document({"asset-shell": shell, "asset-popup": popup})

    panel._sync_panel_space_state()
    panel._sync_panel_layout()
    assert panel._layout_class == "wide"
    assert panel._content_width == pytest.approx(1280)
    assert panel._is_floating is False

    info.space = panel_module.lf.ui.PanelSpace.FLOATING
    panel._sync_panel_space_state()
    panel._sync_panel_layout()
    assert panel._is_floating is True
    assert panel._layout_class == "wide"

    shell.client_width = popup.client_width = 320 * scale
    panel._sync_panel_layout()
    assert panel._layout_class == "compact"
    assert panel._main_min_height == 0.0


@pytest.mark.parametrize("scale", [1.0, 1.5])
@pytest.mark.parametrize("width,expected", [
    (260, "compact"), (360, "narrow"), (480, "narrow"),
    (700, "medium"), (900, "medium"),
])
def test_projects_toolbar_layout_class_uses_dock_dp(panel_module, monkeypatch, scale, width, expected):
    panel = panel_module.AssetManagerPanel()
    monkeypatch.setattr(panel_module.lf.ui, "get_ui_scale", lambda: scale, raising=False)
    shell = SimpleNamespace(client_width=width * scale)
    popup = SimpleNamespace(client_width=width * scale, client_height=700 * scale)
    panel._doc = _Document({"asset-shell": shell, "asset-popup": popup})

    panel._sync_panel_layout()

    assert panel._content_width == pytest.approx(width)
    assert panel._layout_class == expected


def test_projects_toolbar_rows_grow_with_wrapped_content():
    resources = Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources"
    rcss = (resources / "asset_manager.rcss").read_text()
    toolbar_rules = re.findall(r"#asset-popup-toolbar\s*\{([^}]+)\}", rcss)
    row_rules = re.findall(r"\.toolbar-row-primary\s*\{([^}]+)\}", rcss)
    assert toolbar_rules and row_rules
    assert all(not any(decl.strip() in ("height: 40dp", "height: 80dp")
                       for decl in rule.split(";")) for rule in toolbar_rules)
    assert all(not any(decl.strip() in ("height: 40dp", "height: 80dp")
                       for decl in rule.split(";")) for rule in row_rules)
    assert "flex-wrap: wrap" in row_rules[0] or "flex-wrap: wrap" in row_rules[1]


@pytest.mark.parametrize("height,expected", [(200.0, "180.0dp"), (700.0, "350.0dp"), (1440.0, "720.0dp")])
def test_narrow_inspector_resize_reset_restores_readable_height(panel_module, height, expected):
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._layout_class = "narrow"
    panel._content_width = 500.0
    panel._host_geometry = (500.0, height)
    panel._inspector_expanded = True
    panel._inspector_preferred_height = 180.0
    shell = _Element()
    popup = _Element()
    popup.client_width = 500.0
    popup.client_height = height
    panel._doc = _Document({"asset-popup": popup, "asset-shell": shell})
    handle = _Element({"data-resize": "inspector-height"}, parent=shell)
    event = _Event(shell, handle)

    panel._on_asset_manager_double_click(event)

    assert panel._inspector_preferred_height == 1000.0
    assert panel.get_inspector_style_height() == expected
    assert panel._inspector_expanded is True
    assert event.stopped is True


def test_legacy_stacked_inspector_height_migrates_once_then_persists(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel.apply_chrome({"inspector_height": 200.0})
    assert panel._inspector_preferred_height == 1000.0

    panel.apply_chrome({"inspector_height": 260.0, "inspector_height_version": 3})
    assert panel._inspector_preferred_height == 260.0
    assert panel.capture_chrome()["inspector_height_version"] == 3


def test_P13_inspector_follows_project_selection_and_closes_when_selection_is_cleared(panel_module):
    import xml.etree.ElementTree as ET

    first = _project(id="first", project_uuid="first", name="First")
    second = _project(id="second", project_uuid="second", name="Second")
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = _index(assets={"first": first, "second": second})
    panel._selected_asset_ids = {"first"}
    panel._selection_cursor_id = "first"
    panel._update_selection_type()
    panel._layout_class = "wide"
    panel._inspector_expanded = True

    assert panel._select_asset_id("second") is True
    assert panel._inspector_expanded is True
    assert panel._navigate_selection(panel_module.KI_UP) is True
    assert panel._inspector_expanded is True
    assert panel._select_folder_id(panel_module.SCOPE_ALL) is True
    assert panel._inspector_expanded is False
    assert panel._select_asset_id("first") is True
    panel._handle_asset_context_action("inspector", "first")
    assert panel._inspector_expanded is True

    resources = Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources"
    rml = (resources / "asset_manager.rml").read_text()
    rcss = (resources / "asset_manager.rcss").read_text()
    theme_rcss = (resources / "asset_manager.theme.rcss").read_text()
    assert 'data-style-padding-bottom="inspector_reserved_height"' not in rml
    assert "inspector-strip" not in rml
    assert "inspector-strip" not in rcss
    assert ".asset-shell.inspector-expanded .asset-inspector { display: flex; }" in rcss
    assert ".asset-inspector { position: absolute; display: none;" in rcss
    assert "border-left-width: 1dp; z-index: 10;" in rcss
    inspector_theme = theme_rcss.split(".asset-inspector {", 1)[1].split("\n}", 1)[0]
    assert "background-color: @{surface};" in inspector_theme
    assert "border-left-color: @{border};" in inspector_theme
    assert ".asset-inspector-content {\n    background-color: @{surface};" in theme_rcss
    label_rule = rcss.split(".parameter-label {", 1)[1].split("}", 1)[0]
    assert "overflow: visible" not in label_rule
    assert ".asset-shell.inspector-expanded.is-medium .inspector-resize-handle { display: block; }" in rcss
    vertical_handle_rule = rcss.split(".inspector-resize-handle {", 1)[1].split("}", 1)[0]
    assert "width: 8dp;" in vertical_handle_rule
    # The results scrollbar runs along the inspector edge; the grab area must not cover it.
    assert "margin-left: 0; margin-right: -8dp;" in vertical_handle_rule
    assert ".asset-shell.is-narrow .inspector-resize-handle, .asset-shell.is-compact .inspector-resize-handle { display: none; }" in rcss
    side_inspector_rule = rcss.split(
        ".asset-shell.is-wide .asset-inspector, .asset-shell.is-medium .asset-inspector {",
        1,
    )[1].split("}", 1)[0]
    assert "position: relative;" in side_inspector_rule
    assert "flex: 0 0 auto;" in side_inspector_rule
    stacked_handle_rule = rcss.split(
        ".asset-shell.inspector-expanded.is-narrow .asset-resize-handle--horizontal,",
        1,
    )[1].split("}", 1)[0]
    assert "display: block;" in stacked_handle_rule
    assert "cursor: resize-vertical;" in stacked_handle_rule
    horizontal_handle_rule = rcss.split(".asset-resize-handle--horizontal {", 1)[1].split("}", 1)[0]
    assert "position: relative;" in horizontal_handle_rule
    assert "height: 12dp;" in horizontal_handle_rule
    assert "flex: 0 0 12dp;" in horizontal_handle_rule
    root = ET.fromstring(rml)
    handle = root.find('.//div[@data-resize="inspector-height"]')
    inspector = root.find('.//aside[@id="asset-inspector"]')
    results_stack = root.find('.//div[@class="asset-results-stack"]')
    assert handle is not None and inspector is not None
    assert results_stack is not None
    assert list(results_stack).index(handle) + 1 == list(results_stack).index(inspector)
    assert 'data-class-dragging="bottom_panel_resize_dragging"' in rml
    assert '<span class="asset-resize-handle-line" aria-hidden="true"></span>' in rml
    assert ".asset-resize-handle--horizontal .asset-resize-handle-line" in theme_rcss
    assert ".asset-resize-handle--horizontal:hover .asset-resize-handle-line" in theme_rcss
    assert ".asset-resize-handle--horizontal.dragging .asset-resize-handle-line" in theme_rcss
    assert ".asset-resize-handle--horizontal:focus .asset-resize-handle-line" not in theme_rcss


def test_stacked_inspector_resize_is_lightweight_and_clears_drag_state(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._layout_class = "narrow"
    panel._content_width = 500.0
    panel._host_geometry = (500.0, 800.0)
    panel._inspector_preferred_height = 300.0
    monkeypatch.setattr(panel, "_ui_scale", lambda: 2.0)
    monkeypatch.setattr(
        panel,
        "_sync_panel_layout",
        lambda: pytest.fail("continuous Inspector resize must not remeasure the panel"),
    )

    panel._start_resize("inspector-height", _Event(params={"mouse_x": "20", "mouse_y": "400"}))
    move = _Event(params={"mouse_x": "20", "mouse_y": "300"})
    panel._on_resize_mousemove(move)

    assert panel._inspector_preferred_height == pytest.approx(350.0)
    assert panel._bottom_panel_dragging is True
    assert "inspector_style_height" not in panel._handle.dirty_fields
    assert "bottom_panel_height" not in panel._handle.dirty_fields
    assert move.stopped is True

    release = _Event()
    panel._on_resize_mouseup(release)

    assert panel._resize_region == ""
    assert panel._bottom_panel_dragging is False
    assert panel._info_preferred_height == pytest.approx(350.0)
    assert "inspector_style_height" in panel._handle.dirty_fields
    assert release.stopped is True


def test_stacked_inspector_resize_starts_from_displayed_clamped_height(panel_module):
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._layout_class = "narrow"
    panel._content_width = 500.0
    panel._host_geometry = (500.0, 700.0)
    panel._inspector_preferred_height = 1000.0
    panel._start_resize(
        "inspector-height", _Event(params={"mouse_x": "20", "mouse_y": "400"})
    )

    panel._on_resize_mousemove(
        _Event(params={"mouse_x": "20", "mouse_y": "450"})
    )

    assert panel._resize_start_height == pytest.approx(350.0)
    assert panel._inspector_preferred_height == pytest.approx(300.0)


def test_native_inspector_resize_target_is_document_scoped():
    source = (
        Path(__file__).resolve().parents[2]
        / "src/visualizer/gui/rmlui/rml_panel_host.cpp"
    ).read_text()
    reload_body = source[
        source.index("bool RmlPanelHost::reloadDocument()"):
        source.index("bool RmlPanelHost::loadDocument()")
    ]
    assert reload_body.index("live_inspector_resize_target_ = nullptr;") < reload_body.index(
        "UnloadDocument(document_)"
    )
    begin_body = source[
        source.index("void RmlPanelHost::beginLiveInspectorResize"):
        source.index("void RmlPanelHost::updateLiveInspectorResize")
    ]
    assert 'document_->GetElementById("asset-inspector")' in begin_body

def test_P13_space_toggles_quick_look_and_arrows_update_its_project(panel_module):
    asset = _project(name="Bonsai")
    other = _project(id="other", project_uuid="other", name="Garden")
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index(assets={asset["id"]: asset, other["id"]: other})
    panel._selected_asset_ids = {asset["id"]}
    panel._selection_cursor_id = asset["id"]
    panel._update_selection_type()
    shell = _Element()

    panel._on_asset_manager_keydown(_Event(shell, shell, {"key_identifier": str(panel_module.KI_SPACE)}))

    assert panel._quick_look_visible is True
    navigation = _Event(shell, shell, {"key_identifier": str(panel_module.KI_DOWN)})
    panel._on_asset_results_keydown(navigation)
    assert panel.get_selected_asset_id() == other["id"]
    assert panel._quick_look_visible is True
    assert "quick_look_thumbnail" in panel._handle.dirty_fields
    assert navigation.stopped is True

    panel._on_asset_manager_keydown(_Event(shell, shell, {"key_identifier": str(panel_module.KI_SPACE)}))
    assert panel._quick_look_visible is False


def test_compact_view_menu_retains_every_collapsed_toolbar_action(panel_module):
    import xml.etree.ElementTree as ET

    panel = panel_module.AssetManagerPanel()
    captured = {}
    panel._show_shared_context_menu = lambda items, choose: captured.update(
        items=items, choose=choose
    )

    panel.open_view_menu()

    actions = {item["action"] for item in captured["items"]}
    assert {"sort:name", "gallery", "list", "thumbnail"}.issubset(actions)
    assert not any(action.startswith("filter:") for action in actions)
    assert "check_gallery" not in actions
    assert "rescan_folders" not in actions

    resources = Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources"
    rml = (resources / "asset_manager.rml").read_text()
    rcss = (resources / "asset_manager.rcss").read_text()
    assert 'class="asset-button asset-button--icon asset-button--toolbar24 asset-add-existing-icon"' in rml
    assert 'class="asset-button asset-button--icon asset-panel-close"' in rml
    root = ET.fromstring(rml)
    primary_toolbar = root.find(
        ".//div[@class='toolbar-row toolbar-row-primary']"
    )
    assert primary_toolbar is not None
    direct_child_classes = {
        child.get("class", "") for child in list(primary_toolbar)
    }
    assert "asset-search-box" in direct_child_classes
    assert "asset-button asset-button--icon asset-panel-close" in direct_child_classes
    assert rml.count('class="asset-button asset-button--icon asset-view-button"') == 2
    toolbar_rules = [
        rule.split("}", 1)[0]
        for rule in rcss.split(".toolbar-row-primary {")[1:]
    ]
    assert any("position: relative" in rule for rule in toolbar_rules)
    assert any("padding: 8dp 40dp 8dp 8dp" in rule for rule in toolbar_rules)
    close_rule = rcss.split(".asset-panel-close {", 1)[1].split("}", 1)[0]
    assert "position: absolute" in close_rule
    assert "top: 8dp" in close_rule
    assert "right: 8dp" in close_rule
    assert "z-index: 1" in close_rule
    icon_rule = rcss.split(
        ".asset-shell.is-compact .asset-view-toggle-icons {", 1
    )[1].split("}", 1)[0]
    assert "display: none" not in icon_rule
    search_rule = rcss.split(
        ".asset-shell.is-compact .asset-search-box", 1
    )[1].split("}", 1)[0]
    assert "flex-basis: 100%" in search_rule
    assert "min-width: 0" in search_rule
    assert ".asset-shell.is-compact .toolbar-row-primary { column-gap: 2dp; }" in rcss
    assert ".asset-shell.is-compact .asset-view-toggle-icons { gap: 2dp; }" in rcss


def test_scope_and_filter_controls_are_above_results():
    import xml.etree.ElementTree as ET
    resources = Path(__file__).resolve().parents[2] / 'src/visualizer/gui/rmlui/resources'
    root = ET.fromstring((resources / 'asset_manager.rml').read_text())
    controls = root.find('.//*[@id="asset-scope-controls"]')
    assert controls is not None
    assert [child.get('id') for child in controls] == ['asset-scope-select', 'asset-filter-select']
    assert controls.find('.//*[@id="asset-scope-select"]') is not None
    assert controls.find('.//*[@data-gallery-drop-target="__gallery__"]') is None
    assert root.find('.//*[@id="asset-sidebar"]') is None
    assert root.find('.//*[@data-resize="navigator"]') is None

@pytest.mark.parametrize('size,expected', [(0, '0.0 B'), (9, '9.0 B'), (10, '10 B'), (999, '999 B'), (1000, '1.0 KB'),
    (137114, '137 KB'), (10 * 1000, '10 KB'), (1000**2, '1.0 MB'), (42 * 1000**2, '42 MB'), (1000**3, '1.0 GB'), (281213248, '281 MB')])
def test_A4_adaptive_sizes_match_overlay_cards_and_info(panel_module, monkeypatch, size, expected):
    from lfs_plugins.asset_format import format_size
    from lfs_plugins.gallery_transfer_ui import transfer_rows
    locale = json.loads((Path(__file__).resolve().parents[2] / 'src/visualizer/gui/resources/locales/en.json').read_text())
    # Use the real localized templates/units instead of checking untranslated keys.
    flattened = dict(locale)
    flattened.update({'projects.' + key: value for key, value in locale['projects'].items()})
    monkeypatch.setattr(panel_module.lf.ui, 'tr', lambda key: flattened.get(key, key))
    assert format_size(size) == expected
    panel, local, remote = _gallery_fixture(panel_module)
    local['file_size_bytes'] = size
    remote['contentLength'] = size
    panel._select_asset_id(local['id'])
    assert panel._format_asset_for_ui(local)['size_label'] == expected
    assert expected in panel._gallery_published_summary()
    job = dict(id='job', status='running', completed=size, total=size)
    assert transfer_rows({'jobs':[job]})[0]['bytes'] == f'{expected} / {expected}'

@pytest.mark.parametrize('width,modified', [(320, False), (560, True), (700, True)])
def test_A4_list_gallery_header_fits_before_modified(panel_module, width, modified):
    import xml.etree.ElementTree as ET
    from lfs_plugins.asset_layout import list_columns, list_column_widths
    panel = panel_module.AssetManagerPanel()
    # Native geometry has already converted the browser width to logical dp.
    panel._asset_window_client_width = width
    model = _BindingModel()
    panel.on_bind_model(_BindingContext(model))
    assert model.func_bindings['asset_list_wide']() == modified
    assert model.func_bindings['asset_list_show_size']() == (width >= 360)
    assert model.func_bindings['asset_list_show_folder']() == (width >= 700)
    assert model.func_bindings['asset_list_gallery_compact']() is True
    assert model.func_bindings['col_gallery_label']().endswith('gallery.sidebar.title')
    resources = Path(__file__).resolve().parents[2] / 'src/visualizer/gui/rmlui/resources'
    root = ET.fromstring((resources / 'asset_manager.rml').read_text())
    header = root.find('.//*[@class="asset-list-header"]')
    row = root.find('.//div[@class="asset-list-row"]')
    for overrides in ({}, {'name': 350, 'gallery': 200, 'size': 100, 'modified': 110, 'folder': 120}):
        panel._list_column_overrides = overrides
        widths = list_column_widths(width, overrides)
        for column, value in widths.items():
            binding = f'asset_list_{column}_width'
            cell = f'./span[@class="asset-col asset-col-{column}"]'
            expected_binding = None if column == 'name' else binding
            assert header.find(cell).get('data-style-width') == expected_binding
            assert row.find(cell).get('data-style-width') == expected_binding
            assert model.func_bindings[binding]() == f'{value:.1f}dp'
        columns = list_columns(width)
        visible = 2 + sum(columns[key] for key in ('size', 'modified', 'folder'))
        # Fixed chrome includes the dedicated 32 dp column after Size.
        assert sum(widths.values()) + 24 + 16 + 32 + 8 + 32 <= width + 0.1
        assert widths['name'] >= 80
        measured = dict(gallery=220, size=87, modified=132, folder=180)
        fitted = list_column_widths(width, overrides, measured)
        assert sum(fitted.values()) + 80 <= width + 0.1
        for col in ("size", "modified", "folder"):
            assert fitted[col] == 0 or fitted[col] >= measured[col]


def test_P12_model_bindings_do_not_register_duplicate_gallery_width(panel_module, monkeypatch):
    class StrictBindingModel(_BindingModel):
        def bind_func(self, name, getter):
            assert name not in self.func_bindings, f'duplicate binding: {name}'
            super().bind_func(name, getter)

    panel = panel_module.AssetManagerPanel()
    model = StrictBindingModel()
    panel.on_bind_model(_BindingContext(model))
    assert model.func_bindings['catalog_loading']() is False
    panel._backend_load_active = True
    assert model.func_bindings['catalog_loading']() is True
    assert model.func_bindings['check_gallery_tooltip']().startswith('portal.status.connect')
    panel._gallery_state['message'] = 'Sign in'
    assert panel._gallery_notice_text() == ''
    panel._gallery_state['signed_in'] = True
    panel._portal_connection_state = lambda: "connected"
    assert panel._gallery_notice_text() == 'Sign in'


def test_portal_connection_labels_share_one_snapshot_and_state(panel_module, monkeypatch):
    from lfs_plugins.gallery_actions import gallery_actions
    from lfs_plugins.portal_connection_ui import connection_state
    states = (
        (SimpleNamespace(signed_in=False, authorized=False, linking=False, disconnecting=False,
                         display_name="", connected_since=""), "portal.status.connect"),
        (SimpleNamespace(signed_in=False, authorized=True, linking=False, disconnecting=False,
                         display_name="", connected_since=""), "portal.status.turn_on"),
        (SimpleNamespace(signed_in=False, authorized=False, linking=True, disconnecting=False,
                         display_name="", connected_since=""), "portal.status.busy"),
        (SimpleNamespace(signed_in=True, authorized=True, linking=False, disconnecting=False,
                         display_name="A Long Display Name", connected_since="2026-09-24"),
         "portal.status.connected_as"),
    )
    for snapshot, expected_key in states:
        reads = []
        account = SimpleNamespace(snapshot=lambda: reads.append(snapshot) or snapshot)
        controller = SimpleNamespace(service=SimpleNamespace(account=account))
        panel = panel_module.AssetManagerPanel()
        panel._gallery_state["signed_in"] = snapshot.signed_in
        monkeypatch.setattr(panel, "_controller", lambda: controller)
        model = _BindingModel()
        panel.on_bind_model(_BindingContext(model))

        assert model.func_bindings["gallery_connection_action_label"]() == expected_key
        assert len(reads) == 1
        if not snapshot.signed_in:
            assert panel._gallery_check_label() == expected_key
            assert model.func_bindings["check_gallery_label"]() == expected_key
            assert model.func_bindings["check_gallery_tooltip"]().startswith(expected_key)
            action = gallery_actions(
                {"id": "project", "exists": True, "status": "AVAILABLE"},
                {"state": "unlinked", "relationship": "unlinked",
                 "connection_state": connection_state(snapshot),
                 "signed_in": False, "source_formats": ["licht"]},
            )[0]
            assert action["label"] == expected_key
        else:
            assert panel._gallery_check_label() == "projects.action.check_gallery"
            assert model.func_bindings["check_gallery_label"]() == "projects.action.check_gallery"


def test_publish_resume_waits_for_gallery_session_snapshot(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    panel._gallery_state = {"identity": "old", "signed_in": False, "scenes": [], "links": {}, "jobs": []}
    busy = [False]
    polls = []
    commands = []
    selections = []
    controller = SimpleNamespace(_panel_busy=lambda: busy[0], _schedule_poll=lambda: polls.append(True))
    monkeypatch.setattr(panel, "_controller", lambda: controller)
    monkeypatch.setattr(panel, "_portal_connection_state", lambda: "connected")
    monkeypatch.setattr(panel, "_asset_dict", lambda identifier: {"id": identifier})
    monkeypatch.setattr(panel, "_select_asset_id", lambda identifier: selections.append(identifier))
    monkeypatch.setattr(panel, "_gallery_command", lambda action: commands.append(action))
    monkeypatch.setattr(panel, "_gallery_completions", lambda *_: None)
    monkeypatch.setattr(panel, "_repair_selection", lambda: None)
    monkeypatch.setattr(panel, "_refresh_records", lambda **_: None)
    monkeypatch.setattr(panel, "_request_model_update", lambda: None)

    panel._resume_gallery_action("project", "publish")
    assert commands == []
    assert selections == []
    assert polls

    busy[0] = True
    panel._gallery_changed({"identity": "new", "signed_in": True, "scenes": [], "links": {}, "jobs": []})
    assert commands == []
    busy[0] = False
    panel._gallery_changed({"identity": "new", "signed_in": True, "scenes": [], "links": {}, "jobs": []})
    assert commands == []
    panel._gallery_changed({"identity": "new", "signed_in": True, "checkedAt": 1,
                            "scenes": [], "links": {}, "jobs": []})
    assert commands == ["publish"]
    assert selections == ["project"]

    panel._gallery_state["signed_in"] = False
    panel._resume_gallery_action("project", "publish")
    monkeypatch.setattr(panel, "_portal_connection_state", lambda: "not_connected")
    panel._gallery_changed({"identity": "new", "signed_in": False, "scenes": [], "links": {}, "jobs": []})
    assert commands == ["publish"]
    assert panel._gallery_connection_resume is None


def test_gallery_review_keeps_typing_and_delete_out_of_projects(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    review = SimpleNamespace(_review={"mode": "publish"})
    monkeypatch.setattr(panel_module.lf.ui, "get_panel_object", lambda _: review, raising=False)
    panel._delete_selected_assets = lambda: pytest.fail("Delete reached Projects under a review")
    panel._on_asset_results_keydown(_Event(params={"key_identifier": str(panel_module.KI_DELETE)}))
    panel._on_asset_results_keydown(_Event(params={"key_identifier": "18"}))
    assert panel._search_query == ""

def test_portal_posters_obey_scope_and_release_on_scroll(panel_module, tmp_path):
    panel, local, remote = _gallery_fixture(panel_module)
    poster = _write_png(tmp_path / "portal poster.png")
    panel._gallery_state["posters"] = {"scene": str(poster), "remote-only": str(poster)}
    panel._selected_folder_id = "__all__"
    assert "kind=licht" in panel._format_asset_for_ui(local)["thumbnail_decorator"]
    panel._selected_folder_id = panel_module.SCOPE_PUBLISHED
    assert "kind=image" in panel._format_asset_for_ui(local)["thumbnail_decorator"]
    row = panel._gallery_remote_assets()["remote:remote-only"]
    card = panel._format_asset_for_ui(row)
    assert "kind=image" in card["thumbnail_decorator"] and not card["shows_placeholder"]
    source = panel._thumbnail_sources_by_asset[row["id"]]
    panel._release_obsolete_thumbnail_sources()
    assert panel._thumbnail_sources_by_asset[row["id"]] == source
    panel._window_assets = lambda assets: []
    panel._release_thumbnails_outside_window()
    assert source in panel_module.lf._test_state.released_textures
    assert panel._thumbnail_sources_by_asset == {}
    panel._gallery_state["posters"] = {}
    assert panel._format_asset_for_ui(row)["thumbnail_decorator"] == "none"

def test_gallery_title_change_explains_the_field_without_opening(panel_module, monkeypatch):
    translations = json.loads(
        (Path(__file__).resolve().parents[2] / "src/visualizer/gui/resources/locales/en.json").read_text()
    )
    monkeypatch.setattr(panel_module.lf.ui, "tr", lambda key: translations.get(key, key))
    panel, local, remote = _gallery_fixture(panel_module)
    remote["title"] = "Portal title"
    remote["metadataRevision"] = "title-edit"
    panel._select_asset_id(local["id"])
    badge = panel._gallery_badge(local)
    model = _BindingModel()
    panel.on_bind_model(_BindingContext(model))

    assert badge["gallery_state"] == "remote"
    assert badge["gallery_label"] == "Changes in gallery: Title"
    assert "Published project" in badge["gallery_reason"]
    assert "Portal title" in badge["gallery_reason"]
    assert badge["gallery_has_reason"]
    assert "Title" in badge["gallery_tooltip"]
    assert model.func_bindings["gallery_selected_state"]() == "Changes in gallery: Title"
    assert model.func_bindings["gallery_has_selected_reason"]()
    assert "Portal title" in model.func_bindings["gallery_selected_reason"]()
    assert panel_module.lf._test_state.opened == []


def test_gallery_view_change_explains_the_viewer_settings(panel_module, monkeypatch):
    translations = json.loads(
        (Path(__file__).resolve().parents[2] / "src/visualizer/gui/resources/locales/en.json").read_text()
    )
    monkeypatch.setattr(panel_module.lf.ui, "tr", lambda key: translations.get(key, key))
    panel, local, remote = _gallery_fixture(panel_module)
    remote["viewerSettings"] = {"exposure": 3}
    remote["metadataRevision"] = "view-edit"
    badge = panel._gallery_badge(local)

    assert badge["gallery_state"] == "remote"
    assert badge["gallery_label"] == "Changes in gallery: View settings"
    assert "Different settings" in badge["gallery_reason"]
    assert panel_module.lf._test_state.opened == []


@pytest.mark.parametrize("domain,expected", [("presentationRevision", "equal"), ("contentRevision", "remote"), ("metadataRevision", "remote")])
def test_freshness_uses_domain_tokens_not_presentation(panel_module, domain, expected):
    from lfs_plugins.gallery_controller import asset_sync_state
    panel, local, remote = _gallery_fixture(panel_module)
    link = panel._gallery_state["links"][local["id"]]
    link.update(contentRevision="c", metadataRevision="m")
    remote.update(contentRevision="c", metadataRevision="m", presentationRevision="p")
    remote[domain] = "changed"
    remote["revision"] = "broad-change"
    assert asset_sync_state(local, link, remote)["freshness"] == expected

def test_update_review_explains_cover_choice(panel_module):
    panel, local, remote = _gallery_fixture(panel_module)
    panel._select_asset_id(local["id"])
    text = panel._gallery_review_includes()
    assert "projects.gallery.review.cover_on_update" in text

@pytest.mark.parametrize('visibility', ['private', 'public'])
def test_open_in_portal_uses_the_scene_login_destination(panel_module, visibility):
    from lfs_plugins.gallery_controller import GalleryController
    urls = []
    panel_module.lf.ui.open_url = urls.append
    controller = SimpleNamespace(service=SimpleNamespace(account=SimpleNamespace(base_url='https://portal.example')))
    scene = {'id': str(uuid.uuid4()), 'visibility': visibility}
    GalleryController.open_portal(controller, scene)
    assert urls == [f'https://portal.example/gallery/scenes/{scene["id"]}/open/']

@pytest.mark.parametrize(
    ("layout", "content_width", "expected_width"),
    [("medium", 800.0, 292.0), ("narrow", 600.0, 240.0)],
)
def test_info_poster_is_inserted_updated_and_released(
    panel_module, tmp_path, layout, content_width, expected_width
):
    panel, local, remote = _gallery_fixture(panel_module)
    panel._layout_class = layout
    panel._content_width = content_width
    poster = _write_png(tmp_path / "poster.png")
    panel._gallery_state["posters"] = {"remote-only": str(poster)}
    panel._selected_folder_id = panel_module.SCOPE_PUBLISHED
    panel._select_asset_id("remote:remote-only")
    elements = {}
    class Element:
        def __init__(self, tag="div"):
            self.tag = tag
            self.properties = {}
            self.attributes = {}
            self.classes = ""
            self.children = []
        def set_id(self, value):
            elements[value] = self
        def set_property(self, key, value):
            changed = self.properties.get(key) != value
            self.properties[key] = value
            return changed
        def get_property(self, key):
            return self.properties.get(key, "")
        def set_attribute(self, key, value):
            self.attributes[key] = value
        def get_attribute(self, key, default=""):
            return self.attributes.get(key, default)
        def set_class_names(self, value):
            self.classes = value
        def append_child(self, tag):
            child = Element(tag)
            self.children.append(child)
            return child
        def query_selector(self, selector):
            if selector == ".asset-thumbnail-placeholder":
                return next((child for child in self.children if "asset-thumbnail-placeholder" in child.classes), None)
            return None
    thumbnail = Element()
    header_parent = SimpleNamespace(insert_before=lambda *args: thumbnail)
    header = SimpleNamespace(parent=lambda: header_parent)
    doc = SimpleNamespace(query_selector=lambda selector: header if selector == ".asset-info-header" else None,
                          get_element_by_id=elements.get)
    assert panel._sync_info_thumbnail(doc)
    assert thumbnail.properties["display"] == "flex" and "kind=image" in thumbnail.properties["decorator"]
    expected_height = expected_width * 10.0 / 16.0
    assert thumbnail.properties["width"] == f"{expected_width:.2f}dp"
    assert thumbnail.properties["height"] == f"{expected_height:.2f}dp"
    assert thumbnail.properties["flex-basis"] == f"{expected_height:.2f}dp"
    placeholder = thumbnail.children[0]
    assert placeholder.properties["display"] == "none"
    assert thumbnail.children[0].children[0].attributes["src"] == "../icon/lichtfeld.png"
    assert panel._sync_info_thumbnail(doc) is False
    source = panel._info_thumbnail_source
    panel._selected_asset_ids.clear()
    assert panel._sync_info_thumbnail(doc)
    assert thumbnail.properties["display"] == "none"
    assert placeholder.properties["display"] == "flex"
    assert source in panel_module.lf._test_state.released_textures


def test_info_thumbnail_shows_project_icon_without_a_preview(panel_module):
    panel, local, _remote = _gallery_fixture(panel_module)
    local["has_preview"] = False
    panel._select_asset_id(local["id"])
    elements = {}
    class Element:
        def __init__(self, tag="div"):
            self.tag = tag
            self.properties = {}
            self.attributes = {}
            self.classes = ""
            self.children = []
        def set_id(self, value):
            elements[value] = self
        def set_property(self, key, value):
            changed = self.properties.get(key) != value
            self.properties[key] = value
            return changed
        def get_property(self, key):
            return self.properties.get(key, "")
        def set_attribute(self, key, value):
            self.attributes[key] = value
        def get_attribute(self, key, default=""):
            return self.attributes.get(key, default)
        def set_class_names(self, value):
            self.classes = value
        def append_child(self, tag):
            child = Element(tag)
            self.children.append(child)
            return child
        def query_selector(self, selector):
            if selector == ".asset-thumbnail-placeholder":
                return next((child for child in self.children if "asset-thumbnail-placeholder" in child.classes), None)
            return None
    thumbnail = Element()
    header = SimpleNamespace(parent=lambda: SimpleNamespace(insert_before=lambda *args: thumbnail))
    doc = SimpleNamespace(query_selector=lambda selector: header if selector == ".asset-info-header" else None,
                          get_element_by_id=elements.get)

    assert panel._sync_info_thumbnail(doc)
    placeholder = thumbnail.children[0]
    assert thumbnail.properties["display"] == "flex"
    assert placeholder.properties["display"] == "flex"
    assert placeholder.attributes["title"] == panel._get_asset_display_name(local)

def test_translated_message_has_no_english_append(panel_module):
    from lfs_plugins.gallery_messages import localize_message
    panel_module.lf.ui.tr = lambda key: "Téléversement terminé."
    assert localize_message("Upload complete.") == "Téléversement terminé."


def test_project_operation_thread_start_failure_restores_controls(panel_module, monkeypatch, caplog):
    panel = panel_module.AssetManagerPanel()
    monkeypatch.setattr(panel, '_asset_dict', lambda _id: {'id': 'project', 'path': '/项目.licht'})
    monkeypatch.setattr(panel, '_dirty_selection', lambda: None)
    class FailedThread:
        def __init__(self, **_kwargs):
            pass
        def start(self):
            raise RuntimeError('thread start marker')
    monkeypatch.setattr(panel_module.threading, 'Thread', FailedThread)
    panel._start_project_operation('project', 'Set license', lambda *_args: None)
    row = next(iter(panel._project_operations.values()))
    assert row['status'] == 'failed'
    assert panel._contents_feedback['project'] == dict(row_id='', status='failed', reason='thread start marker')
    assert not panel._contents_busy('project')
    assert 'path=/项目.licht' in caplog.text


def test_project_operation_refresh_failure_restores_controls(panel_module, monkeypatch, caplog, tmp_path):
    from lfs_plugins import project_operations
    panel = panel_module.AssetManagerPanel()
    monkeypatch.setattr(panel, '_asset_dict', lambda _id: {'id': 'project', 'path': '/项目.licht'})
    monkeypatch.setattr(panel, '_dirty_selection', lambda: None)
    backup = tmp_path / 'backup.licht'
    backup.write_bytes(b'recovery copy')
    io = SimpleNamespace(
        inspect_project_card=lambda _path: SimpleNamespace(project_uuid='project', commit_uuid='saved'),
        backup_project_file=lambda _path: backup,
        run_project_operation=lambda _path, _project, _commit, action: action(),
    )
    store = project_operations.ProjectOperations(io, tmp_path / 'records')
    monkeypatch.setattr(project_operations, 'ProjectOperations', lambda _io: store)
    monkeypatch.setattr(panel_module.lf, 'io', io, raising=False)
    class InlineThread:
        def __init__(self, target, **_kwargs):
            self.target = target
        def start(self):
            self.target()
    monkeypatch.setattr(panel_module.threading, 'Thread', InlineThread)
    def fail():
        raise OSError('refresh marker')
    panel._start_project_operation('project', 'Rename', lambda *_args: None, after=fail)
    row = next(iter(panel._project_operations.values()))
    assert row['status'] == 'failed'
    assert panel._contents_feedback['project'] == dict(row_id='', status='failed', reason='refresh marker')
    records = store.recover()
    assert len(records) == 1
    record = next(iter(records.values()))
    assert record['status'] == 'completed' and record['backup_path'] == str(backup)
    assert backup.read_bytes() == b'recovery copy'
    assert not panel._contents_busy('project')
    assert 'operation=Rename path=/项目.licht' in caplog.text


def test_project_scheduler_failure_preserves_completion_for_ui_update(panel_module, monkeypatch, caplog):
    panel = panel_module.AssetManagerPanel()
    def fail(_callback):
        raise RuntimeError('scheduler marker')
    monkeypatch.setattr(panel_module.lf.ui, 'schedule_on_ui_thread', fail, raising=False)
    called = []
    panel._schedule_ui(lambda: called.append(True))
    assert called == []
    panel._drain_ui_callbacks()
    assert called == [True]
    assert 'Schedule Projects callback failed' in caplog.text


def test_catalog_worker_start_failure_restores_controls(panel_module, monkeypatch, caplog):
    panel = panel_module.AssetManagerPanel()
    class FailedThread:
        def __init__(self, **_kwargs):
            pass
        def start(self):
            raise RuntimeError('catalog thread marker')
    monkeypatch.setattr(panel_module.threading, 'Thread', FailedThread)
    panel._start_backend_initialization()
    assert not panel._backend_load_active
    assert panel._catalog_load_failed
    assert 'Start Projects catalog worker failed' in caplog.text


def test_failed_owned_upload_retry_opens_review_after_discard(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    asset = _project(project_id='project', path='/项目.licht')
    panel._asset_index = _index(assets={asset['id']: asset})
    panel._gallery_state['signed_in'] = True
    panel._select_asset_id(asset['id'])
    job = {'id': 'job', 'project': 'project', 'status': 'error', 'requiresPreparation': True,
           'metadata': {'title': 'Project'}}
    calls = []
    account_snapshot = SimpleNamespace(signed_in=True, authorized=True, linking=False, disconnecting=False)
    account = SimpleNamespace(snapshot=lambda: account_snapshot)
    service = SimpleNamespace(account=account, identity=lambda: 'account', snapshot=lambda: {'jobs': [job]},
        discard=lambda identifier: calls.append(('discard', identifier)))
    controller = SimpleNamespace(service=service, _schedule_poll=lambda: None)
    monkeypatch.setattr(panel, '_controller', lambda: controller)
    monkeypatch.setattr(panel, '_open_gallery_review', lambda current, action: calls.append(('review', current['id'], action)))
    panel._gallery_state['jobs'] = [job]
    badge = panel._gallery_badge(asset)
    assert badge['gallery_action'] == 'retry'
    panel._gallery_command(badge['gallery_action'])
    assert calls == [('discard', 'job')]
    controller._after_service()
    assert calls == [('discard', 'job')]
    job['status'] = 'canceled'
    controller._after_service()
    assert calls[-1] == ('review', 'project', 'publish')


def test_image_file_thumbnail_uses_native_decode_and_cancel_keeps_dialog(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel.__new__(panel_module.AssetManagerPanel)
    panel._dialog_data = {"source": "image_file"}
    operations = []
    panel._start_project_operation = lambda asset_id, title, operation, **kwargs: operations.append(
        (asset_id, title, operation, kwargs)
    )
    monkeypatch.setattr(panel_module.lf.ui, "open_image_dialog", lambda *_args: "/tmp/selected.jpg", raising=False)
    native_calls = []
    monkeypatch.setattr(
        panel_module.AssetManagerPanel,
        "_native_io_call",
        staticmethod(lambda name, *args: native_calls.append((name, *args))),
    )

    assert panel._start_thumbnail_operation(
        {"id": "target", "path": "/tmp/target.licht"}
    )
    assert len(operations) == 1
    operations[0][2](lambda *_args: None, lambda: False)
    assert native_calls == [
        ("preview_from_image_file", "/tmp/target.licht", "/tmp/selected.jpg")
    ]
    assert operations[0][3]["reverify_asset"] is True

    panel._dialog_kind = "update_thumbnail"
    panel._dialog_data = {"source": "image_file"}
    panel._dialog_entry = lambda: {"id": "target", "path": "/tmp/target.licht"}
    panel._inspection_by_asset = {}
    closed = []
    panel.close_project_dialog = lambda: closed.append(True)
    monkeypatch.setattr(panel_module.lf.ui, "open_image_dialog", lambda *_args: "", raising=False)
    panel.confirm_project_dialog()
    assert panel._dialog_kind == "update_thumbnail"
    assert closed == []


def test_active_image_file_thumbnail_uses_live_preview_write_not_closed_file(
    panel_module, monkeypatch
):
    panel = panel_module.AssetManagerPanel.__new__(panel_module.AssetManagerPanel)
    panel._dialog_data = {"source": "image_file"}
    operations = []
    panel._start_project_operation = lambda asset_id, title, operation, **kwargs: operations.append(
        (asset_id, title, operation, kwargs)
    )
    monkeypatch.setattr(
        panel_module.lf.ui, "open_image_dialog", lambda *_args: "/tmp/selected.jpg", raising=False
    )
    panel_module.lf.project_poll_write = lambda: {"path": "/tmp/target.licht"}
    applied = []
    native_calls = []
    monkeypatch.setattr(
        panel_module.AssetManagerPanel,
        "_native_io_call",
        staticmethod(lambda name, *args: native_calls.append((name, *args)) or _MIN_PNG),
    )
    monkeypatch.setattr(
        panel_module.AssetManagerPanel,
        "_apply_active_project_preview",
        staticmethod(lambda path, project_id, png: applied.append((path, project_id, png))),
        raising=False,
    )

    assert panel._start_thumbnail_operation(
        {"id": "target", "path": "/tmp/target.licht"}
    )
    assert operations[0][3].get("closed_file") is False
    operations[0][2](lambda *_args: None, lambda: False)
    assert native_calls == [("encode_preview_from_image_file", "/tmp/selected.jpg")]
    assert applied == [("/tmp/target.licht", "target", _MIN_PNG)]


def test_active_dataset_thumbnail_uses_live_preview_write_not_closed_file(
    panel_module, monkeypatch
):
    panel = panel_module.AssetManagerPanel.__new__(panel_module.AssetManagerPanel)
    panel._dialog_data = {"source": "first_dataset"}
    operations = []
    panel._start_project_operation = lambda asset_id, title, operation, **kwargs: operations.append(
        (asset_id, title, operation, kwargs)
    )
    panel_module.lf.project_poll_write = lambda: {"path": "/tmp/target.licht"}
    applied = []
    native_calls = []
    monkeypatch.setattr(
        panel_module.AssetManagerPanel,
        "_native_io_call",
        staticmethod(lambda name, *args: native_calls.append((name, *args)) or _MIN_PNG),
    )
    monkeypatch.setattr(
        panel_module.AssetManagerPanel,
        "_apply_active_project_preview",
        staticmethod(lambda path, project_id, png: applied.append((path, project_id, png))),
        raising=False,
    )

    assert panel._start_thumbnail_operation(
        {"id": "target", "path": "/tmp/target.licht"}
    )
    assert operations[0][3].get("closed_file") is False
    operations[0][2](lambda *_args: None, lambda: False)
    assert native_calls == [
        ("encode_preview_from_first_dataset_image", "/tmp/target.licht")
    ]
    assert applied == [("/tmp/target.licht", "target", _MIN_PNG)]


def test_completed_thumbnail_operation_reverifies_asset_before_refresh(
    panel_module, monkeypatch, tmp_path
):
    from lfs_plugins import project_operations

    project_path = tmp_path / "thumbnail.licht"
    project_path.write_bytes(b"project")
    asset = _project(path=str(project_path), commit_uuid="old", generation=4)
    project = SimpleNamespace(id=asset["id"])
    calls = []

    def verify_asset(asset_id):
        calls.append(("verify", asset_id))
        asset["commit_uuid"] = "new"
        asset["generation"] = 5
        return project

    io = SimpleNamespace(
        inspect_project_card=lambda _path: SimpleNamespace(
            project_uuid=asset["id"], commit_uuid="old"
        ),
        backup_project_file=lambda _path: None,
        run_project_operation=lambda _path, _project, _commit, action: action(),
    )
    store = project_operations.ProjectOperations(io, tmp_path / "records")
    monkeypatch.setattr(project_operations, "ProjectOperations", lambda _io: store)
    monkeypatch.setattr(panel_module.lf, "io", io, raising=False)

    class InlineThread:
        def __init__(self, target, **_kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(panel_module.threading, "Thread", InlineThread)
    panel = panel_module.AssetManagerPanel()
    panel._handle = _Handle()
    panel._asset_index = _index(
        assets={asset["id"]: asset}, verify_asset=verify_asset
    )
    panel._inspection_by_asset[asset["id"]] = {
        "card": SimpleNamespace(
            project_uuid=asset["id"], commit_uuid="old",
            has_preview=True, physical_file_size=asset["file_size_bytes"],
            saved_at_unix_ns=asset["saved_at_unix_ns"],
        )
    }
    monkeypatch.setattr(
        panel,
        "refresh_catalog",
        lambda **kwargs: calls.append(("refresh", kwargs)),
    )

    old_decorator = panel._format_asset_for_ui(asset)["thumbnail_decorator"]
    panel._start_project_operation(
        asset["id"],
        "Update thumbnail",
        lambda _progress, _cancel: None,
        backup=False,
        reverify_asset=True,
    )
    new_decorator = panel._format_asset_for_ui(asset)["thumbnail_decorator"]

    assert calls == [
        ("verify", asset["id"]),
        ("refresh", {"scan_folders": False}),
    ]
    assert "rev=old" in old_decorator
    assert "rev=new" in new_decorator
    assert old_decorator != new_decorator
    assert asset["id"] not in panel._inspection_by_asset


def test_asset_menu_button_anchors_menu_without_mouse_position(
    panel_module, monkeypatch
):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    panel._asset_index = _index(assets={asset["id"]: asset})
    shell = _Element()
    button = _Element(
        {"data-asset-id": asset["id"], "data-asset-action": "menu"}, shell
    )
    button.absolute_left = 310.0
    button.absolute_top = 42.0
    button.absolute_height = 24.0
    monkeypatch.setattr(panel_module.lf.ui, "get_mouse_screen_pos", None)
    event = _Event(shell, button)

    panel._on_asset_manager_click(event)

    assert panel_module.lf._test_state.context_menus[-1]["position"] == (310.0, 66.0)
    assert event.stopped is True


@pytest.mark.parametrize("key_name", ["KI_RETURN", "KI_SPACE"])
def test_asset_menu_button_is_left_to_native_keyboard_activation(panel_module, key_name):
    panel = panel_module.AssetManagerPanel()
    asset = _project()
    panel._asset_index = _index(assets={asset["id"]: asset})
    panel._selected_asset_ids = {asset["id"]}
    panel._selection_cursor_id = asset["id"]
    loaded = []
    quick_look = []
    panel._load_asset = loaded.append
    panel.open_quick_look = lambda: quick_look.append(asset["id"])
    shell = _Element()
    button = _Element(
        {"data-asset-id": asset["id"], "data-asset-action": "menu"}, shell
    )
    event = _Event(
        shell,
        button,
        params={"key_identifier": str(getattr(panel_module, key_name))},
    )

    panel._on_asset_results_keydown(event)
    panel._on_asset_manager_keydown(event)

    assert loaded == []
    assert quick_look == []
    assert panel_module.lf._test_state.context_menus == []
    assert event.stopped is False


@pytest.mark.parametrize("active", [True, False])
def test_export_as_shows_the_file_export_panel(panel_module, monkeypatch, active):
    from lfs_plugins import file_menu

    panel = panel_module.AssetManagerPanel()
    project = _project(path="/projects/scene.licht")
    panel._asset_index = _index(assets={project["id"]: project})
    panel._set_asset_selection({project["id"]}, cursor=project["id"], anchor=project["id"])
    monkeypatch.setattr(panel_module.AssetManagerPanel, "_is_active_project_path", staticmethod(lambda _path: active))
    opened = []

    def open_project(path, *, then=None, **_kwargs):
        opened.append(path)
        then()

    monkeypatch.setattr(file_menu, "open_project_with_confirmation", open_project)

    panel.open_project_operation(None, None, ["export_as"])

    assert opened == ([] if active else ["/projects/scene.licht"])
    assert panel_module.lf._test_state.enabled[-1] == ("lfs.export", True)
    assert panel._dialog_asset_id != project["id"]


@pytest.mark.parametrize("action", ["gallery:publish", "project:export_as"])
def test_removed_asset_context_action_does_not_reuse_previous_selection(
    panel_module, action
):
    panel = panel_module.AssetManagerPanel()
    first = _project(id="first", project_uuid="first", name="First")
    second = _project(id="second", project_uuid="second", name="Second")
    panel._asset_index = _index(assets={first["id"]: first, second["id"]: second})
    panel._selected_asset_ids = {second["id"]}
    panel._selection_cursor_id = second["id"]
    gallery_actions = []
    project_actions = []
    panel._gallery_command = gallery_actions.append
    panel.open_project_operation = lambda _handle, _event, args: project_actions.extend(args)
    assert panel._show_asset_context_menu(first["id"]) is True
    del panel._asset_index.assets[first["id"]]

    panel_module.lf._test_state.context_menus[-1]["on_action"](action)

    assert panel.get_selected_asset_id() == second["id"]
    assert gallery_actions == []
    assert project_actions == []


def test_recent_thumbnail_uses_native_project_identity(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel.__new__(panel_module.AssetManagerPanel)
    panel._dialog_data = {"source": "viewport"}
    operations = []
    panel._start_project_operation = lambda asset_id, title, operation, **kwargs: operations.append(operation)
    panel_module.lf.project_poll_write = lambda: {"path": "/tmp/recent.licht"}
    native_id = "976ebf83-5764-435b-953c-dc8444e538aa"
    monkeypatch.setattr(panel_module.AssetManagerPanel, "_native_io_call",
                        staticmethod(lambda name, path: SimpleNamespace(project_uuid=native_id)))
    captured = []
    monkeypatch.setattr(panel_module.AssetManagerPanel, "_capture_viewport_preview",
                        staticmethod(lambda path, project_id: captured.append((path, project_id))))
    assert panel._start_thumbnail_operation({"id": "recent:temporary", "path": "/tmp/recent.licht"})
    operations[0](lambda *_: None, lambda: False)
    assert captured == [("/tmp/recent.licht", native_id)]


def test_thumbnail_training_rejection_shows_short_user_message(panel_module):
    def rejected(*args, **kwargs):
        raise RuntimeError("lfs::Error[FailedPrecondition/IO]\n user_message: Stop training before updating the project thumbnail.\n detail: internal context")
    panel_module.lf.project_set_preview = rejected
    with pytest.raises(RuntimeError, match=r"^Stop training before updating the project thumbnail\.$"):
        panel_module.AssetManagerPanel._apply_active_project_preview("/tmp/test.licht", "target", _MIN_PNG)


@pytest.mark.parametrize("status", ["MISSING", "IDENTITY_MISMATCH", "UNREADABLE", "UNSUPPORTED_NEWER", "REPAIR_ONLY"])
def test_project_maintenance_is_unavailable_for_unwritable_projects(panel_module, status):
    panel = panel_module.AssetManagerPanel()
    asset = _project(status=status)
    panel._asset_index = _index(assets={asset["id"]: asset})
    panel._inspection_by_asset[asset["id"]] = {"details": object()}
    actions = {item["action"] for item in panel._asset_context_menu_items(asset)}
    assert not actions.intersection({"project:clean", "project:compact_content"})
    panel._set_asset_selection({asset["id"]}, cursor=asset["id"], anchor=asset["id"])
    panel.open_project_operation(None, None, ["compact_content"])
    assert not panel._dialog_kind


def test_context_cleanup_targets_selected_file_and_uses_guarded_operation(panel_module, monkeypatch):
    from lfs_plugins import project_cleanup

    panel = panel_module.AssetManagerPanel()
    asset = _project(path="/projects/closed.licht")
    panel._asset_index = _index(assets={asset["id"]: asset})
    panel._inspection_by_asset[asset["id"]] = {"details": object()}
    opened = []
    operations = []
    monkeypatch.setattr(project_cleanup, "open_project_cleanup", lambda *args: opened.append(args))
    panel._start_project_operation = lambda *args, **kwargs: operations.append((args, kwargs)) or True
    panel._handle_asset_context_action("project:clean", asset["id"])
    assert len(opened) == 1
    path, run_closed, refresh = opened[0]
    assert path == asset["path"]
    operation, complete = lambda *_: None, lambda _: None
    run_closed(operation, complete, expected_commit_uuid="preview-commit")
    args, kwargs = operations[0]
    assert args == (asset["id"], "project_cleanup.title", operation)
    assert kwargs["on_finished"] is complete
    assert kwargs["operation_kind"] == "clean"
    assert kwargs["expected_commit_uuid"] == "preview-commit"
    assert panel_module.lf._test_state.opened == []
    asset["path"] = "/projects/relinked.licht"
    with pytest.raises(RuntimeError, match="project_cleanup.changed"):
        run_closed(operation, complete, expected_commit_uuid="preview-commit")
    assert len(operations) == 1


def test_context_compact_requires_confirmation_and_uses_selected_file(panel_module, monkeypatch):
    panel = panel_module.AssetManagerPanel()
    asset = _project(path="/projects/closed.licht")
    panel._asset_index = _index(assets={asset["id"]: asset})
    panel._inspection_by_asset[asset["id"]] = {"details": object()}
    operations = []
    calls = []
    monkeypatch.setattr(panel_module.lf.ui, "form_dialog", lambda *_args, **_kwargs: True, raising=False)
    panel._start_project_operation = lambda *args, **kwargs: operations.append(args) or True
    panel_module.lf.io = SimpleNamespace(compact_project_file=lambda *args: calls.append(args))
    panel._handle_asset_context_action("project:compact_content", asset["id"])
    assert panel._dialog_kind == "compact_content"
    assert operations == []
    panel.confirm_project_dialog()
    operations[0][2](None, lambda: False)
    assert calls[0][0] == asset["path"]
    assert panel_module.lf._test_state.opened == []


@pytest.mark.parametrize("recent_only", [False, True])
@pytest.mark.parametrize("change", ["none", "save_after_preview", "replaced_project"])
def test_preview_operation_guards_confirmed_commit_and_identity(
    panel_module, monkeypatch, tmp_path, recent_only, change
):
    from lfs_plugins import project_operations

    path = tmp_path / "selected.licht"
    path.write_bytes(b"unchanged project")
    project_id = str(uuid.uuid4())
    cached = SimpleNamespace(project_uuid=project_id, commit_uuid="old-catalog-commit")
    current = SimpleNamespace(project_uuid=project_id, commit_uuid="preview-commit")
    if change == "save_after_preview":
        current.commit_uuid = "newer-unconfirmed-commit"
    elif change == "replaced_project":
        current.project_uuid = str(uuid.uuid4())
    calls, completed = [], []

    def guard(_path, identity, commit, operation):
        calls.append((identity, commit))
        if identity != current.project_uuid or commit != current.commit_uuid:
            raise RuntimeError("The project changed")
        return operation()

    io = SimpleNamespace(inspect_project_card=lambda _path: current,
        run_project_operation=guard,
        backup_project_file=lambda _path: calls.append("backup") or str(tmp_path / "backup.licht"))
    store = project_operations.ProjectOperations(io, tmp_path / "records")
    monkeypatch.setattr(project_operations, "ProjectOperations", lambda _io: store)
    monkeypatch.setattr(panel_module.lf, "io", io, raising=False)
    monkeypatch.setattr(panel_module.threading, "Thread",
        lambda target, **kwargs: SimpleNamespace(start=target))
    panel = panel_module.AssetManagerPanel()
    asset_id = "recent:preview" if recent_only else project_id
    asset = dict(id=asset_id, project_uuid=project_id, commit_uuid=cached.commit_uuid,
        path=str(path), name="Selected", status="AVAILABLE", recent_only=recent_only)
    panel._asset_dict = lambda identifier: asset if identifier == asset_id else None
    panel._inspection_by_asset[asset_id] = dict(card=cached, details=SimpleNamespace(card=cached))
    panel._inspect_contents = lambda _path: {}
    assert panel._start_project_operation(asset_id, "Clean", lambda *_: calls.append("clean"),
        expected_commit_uuid="preview-commit", on_finished=completed.append)
    assert calls[0] == (project_id, "preview-commit")
    assert asset["commit_uuid"] == "old-catalog-commit"
    assert cached.commit_uuid == "old-catalog-commit"
    if change == "none":
        assert calls[1:] == ["backup", "clean"]
        assert completed == [None]
    else:
        assert len(calls) == 1
        assert len(completed) == 1 and isinstance(completed[0], Exception)
        assert path.read_bytes() == b"unchanged project"


def _gallery_control(panel, predicate):
    """Resolve visibility and click dispatch from the shipped RML and model."""
    import xml.etree.ElementTree as ET
    path = Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources/asset_manager.rml"
    root = ET.fromstring(path.read_text())
    buttons = [element for element in root.iter("button")
               if element.get("data-if") == predicate]
    assert len(buttons) == 1, f"missing Gallery control: {predicate}"
    button = buttons[0]
    model = _BindingModel()
    panel.on_bind_model(_BindingContext(model))
    event = button.attrib["data-event-click"]
    assert event in model.event_bindings
    return model.func_bindings[predicate](), lambda: model.event_bindings[event](model.handle, None, [])


def test_gallery_undo_control_dispatches_restore_and_hides_during_operation(panel_module):
    panel = panel_module.AssetManagerPanel()
    calls = []
    panel._gallery_controller = SimpleNamespace(undo_pull=lambda: calls.append("restore"))
    state = dict(panel._gallery_state, undoPull={"backup": "/backup", "attempt": 0})
    panel._gallery_changed(state)
    visible, click = _gallery_control(panel, "gallery_has_undo")
    assert visible
    click()
    assert calls == ["restore"]
    panel._gallery_changed(dict(state, undoPull={"backup": "/backup", "operation": "restoring"}))
    assert not _gallery_control(panel, "gallery_has_undo")[0]
    panel._gallery_changed(dict(state, undoPull={"backup": "/backup", "attempt": 1, "error": "retry"}))
    visible, click = _gallery_control(panel, "gallery_has_undo")
    assert visible
    click()
    assert calls == ["restore", "restore"]


def test_gallery_missing_backup_control_opens_recovery(panel_module):
    panel = panel_module.AssetManagerPanel()
    calls = []
    panel._gallery_controller = SimpleNamespace(undo_pull=lambda: None, command=calls.append)
    assert not _gallery_control(panel, "gallery_has_recovery")[0]
    panel._gallery_changed(dict(panel._gallery_state, undoPull={
        "backup": "/backup", "attempt": 1, "backupMissing": True, "error": "gone"}))
    assert not _gallery_control(panel, "gallery_has_undo")[0]
    visible, click = _gallery_control(panel, "gallery_has_recovery")
    assert visible
    click()
    assert calls == ["show_recovery_folder"]


class _FakeLibraryService:
    def __init__(self, assets, folders=None):
        self.assets = dict(assets)
        self.folders = dict(
            folders
            or {
                "default": {
                    "id": "default",
                    "name": "assets",
                    "path": "/home/tester/.lichtfeld/assets",
                }
            }
        )
        self.epoch = 1

    def snapshot(self):
        return {
            "folders": {fid: dict(folder) for fid, folder in self.folders.items()},
            "projects": {aid: dict(asset) for aid, asset in self.assets.items()},
            "epoch": self.epoch,
        }

    def _call(self, command, *args, **_kwargs):
        if command == "set_default_folder_path":
            return False
        if command == "delete_asset":
            removed = self.assets.pop(args[0], None) is not None
            if removed:
                self.epoch += 1
            return removed
        if command == "delete_assets":
            removed = 0
            for aid in args[0]:
                if self.assets.pop(aid, None) is not None:
                    removed += 1
            if removed:
                self.epoch += 1
            return removed
        raise AssertionError(f"Unexpected library command: {command}")


def _panel_with_service(panel_module, assets, *, view_mode="list"):
    service = _FakeLibraryService(assets)
    index = _index(
        assets=service.assets,
        folders=service.folders,
        catalog_epoch=lambda: service.epoch,
        last_error="",
    )
    panel = panel_module.AssetManagerPanel()
    panel._asset_index = index
    panel._library_service = service
    panel._view_mode = view_mode
    panel._sort_by = "name"
    panel._sort_descending = False
    model = _BindingModel()
    panel.on_bind_model(_BindingContext(model))
    panel._catalog_snapshot = service.snapshot()
    panel._catalog_snapshot_epoch = service.epoch
    panel._catalog_epoch_seen = service.epoch
    panel._refresh_records(assets=True, folders=True)
    return panel, model, service


def test_move_to_trash_syncs_library_snapshot_and_updates_records_immediately(panel_module, monkeypatch, tmp_path):
    first = tmp_path / "alpha.licht"
    second = tmp_path / "beta.licht"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    a = _project("a", name="Alpha", path=str(first))
    b = _project("b", name="Beta", path=str(second))
    panel, model, _service = _panel_with_service(panel_module, {"a": a, "b": b})
    panel._select_asset_id("a")

    trashed = []
    monkeypatch.setattr(panel_module, "_move_to_trash", lambda path: trashed.append(path))
    monkeypatch.setattr(
        panel_module.lf.ui,
        "confirm_dialog",
        lambda _title, _message, buttons, callback, *_rest: callback(
            next(btn for btn in buttons if btn != panel_module.tr("common.cancel"))
        ),
        raising=False,
    )

    panel.on_move_asset_to_trash(None, None, ["a"])

    assert trashed == [str(first)]
    assert [row["id"] for row in model.handle.records["assets"]] == ["b"]
    assert "a" not in panel._catalog_snapshot["projects"]
    assert panel._catalog_notice == ""


def test_move_to_trash_removes_missing_project_from_catalog_and_refreshes_ui(panel_module, monkeypatch, tmp_path):
    missing_path = tmp_path / "already_gone.licht"
    vanished_path = tmp_path / "vanished.licht"
    kept_path = tmp_path / "kept.licht"
    kept_path.write_bytes(b"ok")
    missing = _project("missing", name="Missing", path=str(missing_path), exists=False, available=False, status="MISSING")
    vanished = _project("vanished", name="Vanished", path=str(vanished_path), exists=True, available=True, status="AVAILABLE")
    kept = _project("kept", name="Kept", path=str(kept_path))
    panel, model, _service = _panel_with_service(
        panel_module, {"missing": missing, "vanished": vanished, "kept": kept}
    )

    monkeypatch.setattr(
        panel_module.lf.ui,
        "confirm_dialog",
        lambda _title, _message, buttons, callback, *_rest: callback(
            next(btn for btn in buttons if btn != panel_module.tr("common.cancel"))
        ),
        raising=False,
    )

    panel.on_move_asset_to_trash(None, None, ["missing"])
    assert panel._catalog_notice == ""
    assert [row["id"] for row in model.handle.records["assets"]] == ["kept", "vanished"]

    panel.on_move_asset_to_trash(None, None, ["vanished"])
    assert panel._catalog_notice == ""
    assert [row["id"] for row in model.handle.records["assets"]] == ["kept"]


def test_posix_move_to_trash_falls_back_to_freedesktop_trash(panel_module, monkeypatch, tmp_path):
    xdg_home = tmp_path / "xdg"
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_home))
    monkeypatch.setattr(
        panel_module.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(FileNotFoundError("gio missing")),
    )
    monkeypatch.setattr(panel_module.shutil, "which", lambda _cmd: None)

    first = tmp_path / "scene.licht"
    first.write_bytes(b"first")
    panel_module._move_to_trash(str(first), platform="posix")

    assert not first.exists()
    trashed_first = xdg_home / "Trash" / "files" / "scene.licht"
    info_first = xdg_home / "Trash" / "info" / "scene.licht.trashinfo"
    assert trashed_first.read_bytes() == b"first"
    info_text = info_first.read_text(encoding="utf-8")
    assert "[Trash Info]" in info_text
    assert f"Path={first.resolve()}" in info_text
    assert "DeletionDate=" in info_text

    second = tmp_path / "scene.licht"
    second.write_bytes(b"second")
    panel_module._move_to_trash(str(second), platform="posix")

    assert not second.exists()
    assert (xdg_home / "Trash" / "files" / "scene.1.licht").read_bytes() == b"second"
    assert (xdg_home / "Trash" / "info" / "scene.1.licht.trashinfo").exists()


def test_ctrl_shift_click_selection_updates_rendered_asset_records(panel_module):
    assets = {
        aid: _project(aid, name=name, path=f"/tmp/{aid}.licht")
        for aid, name in (("a", "Alpha"), ("b", "Beta"), ("c", "Charlie"), ("d", "Delta"))
    }
    panel, model, _service = _panel_with_service(panel_module, assets)
    container = _Element({"id": "asset-manager"})
    rows = {
        aid: _Element({"class": "asset-list-row", "data-asset-action": "select", "data-asset-id": aid}, parent=container)
        for aid in ("a", "b", "c", "d")
    }

    def selected_record_ids():
        return {row["id"] for row in model.handle.records["assets"] if row["is_selected"]}

    panel._on_asset_manager_click(_Event(container, rows["a"]))
    assert panel._selected_asset_ids == {"a"}
    assert selected_record_ids() == {"a"}

    panel._on_asset_manager_click(_Event(container, rows["c"], bool_params={"ctrl_key": True}))
    assert panel._selected_asset_ids == {"a", "c"}
    assert selected_record_ids() == {"a", "c"}

    panel._on_asset_manager_click(
        _Event(container, rows["d"], params={"ctrl_key": "1", "shift_key": "1"})
    )
    assert panel._selected_asset_ids == {"a", "c", "d"}
    assert selected_record_ids() == {"a", "c", "d"}

    panel._on_asset_manager_click(
        _Event(container, rows["b"], params={"key_modifier_state": "2"})
    )
    assert panel._selected_asset_ids == {"b", "c"}
    assert selected_record_ids() == {"b", "c"}

    panel._on_asset_manager_click(
        _Event(container, rows["b"], params={"key_modifier_state": "1"})
    )
    assert panel._selected_asset_ids == {"c"}
    assert selected_record_ids() == {"c"}


def test_shift_arrow_and_ctrl_a_keyboard_multiselect(panel_module):
    assets = {
        aid: _project(aid, name=name, path=f"/tmp/{aid}.licht")
        for aid, name in (("a", "Alpha"), ("b", "Beta"), ("c", "Charlie"), ("d", "Delta"))
    }
    panel, model, _service = _panel_with_service(panel_module, assets)
    container = _Element({"id": "asset-gallery-scroll"})
    panel._select_asset_id("a")

    panel._on_asset_results_keydown(
        _Event(container, container, params={"key_identifier": str(panel_module.KI_DOWN)}, bool_params={"shift_key": True})
    )
    panel._on_asset_results_keydown(
        _Event(container, container, params={"key_identifier": str(panel_module.KI_DOWN)}, bool_params={"shift_key": True})
    )
    assert panel._selected_asset_ids == {"a", "b", "c"}
    assert {row["id"] for row in model.handle.records["assets"] if row["is_selected"]} == {"a", "b", "c"}

    panel._on_asset_results_keydown(
        _Event(container, container, params={"key_identifier": str(panel_module.KI_UP)}, bool_params={"shift_key": True})
    )
    assert panel._selected_asset_ids == {"a", "b"}

    panel._on_asset_results_keydown(
        _Event(container, container, params={"key_identifier": str(panel_module.KI_A)}, bool_params={"ctrl_key": True})
    )
    assert panel._selected_asset_ids == {"a", "b", "c", "d"}
    assert {row["id"] for row in model.handle.records["assets"] if row["is_selected"]} == {"a", "b", "c", "d"}


def test_right_click_and_row_menu_preserve_multiselection_and_offer_batch_actions(panel_module, monkeypatch):
    assets = {
        aid: _project(aid, name=name, path=f"/tmp/{aid}.licht")
        for aid, name in (("a", "Alpha"), ("b", "Beta"), ("c", "Gamma"))
    }
    panel, _model, _service = _panel_with_service(panel_module, assets)
    container = _Element({"id": "asset-manager"})
    rows = {
        aid: _Element({"class": "asset-list-row", "data-asset-action": "select", "data-asset-id": aid}, parent=container)
        for aid in ("a", "b", "c")
    }
    menu_btn_a = _Element(
        {"class": "asset-list-menu", "data-asset-action": "menu", "data-asset-id": "a"},
        parent=rows["a"],
    )

    menus = []
    monkeypatch.setattr(
        panel,
        "_show_shared_context_menu",
        lambda items, callback, anchor=None: menus.append((items, callback, anchor)) or True,
    )

    panel._on_asset_manager_click(_Event(container, rows["a"]))
    panel._on_asset_manager_click(_Event(container, rows["b"], bool_params={"ctrl_key": True}))
    assert panel._selected_asset_ids == {"a", "b"}

    # Right-click on selected row preserves multi-selection and opens batch menu.
    panel._on_asset_manager_mousedown(_Event(container, rows["b"], params={"button": "1"}))
    assert panel._selected_asset_ids == {"a", "b"}
    assert [item["action"] for item in menus[-1][0]] == [
        "gallery:publish_many",
        "remove_selected",
        "trash_selected",
    ]

    # Clicking row overflow button on selected row also preserves multi-selection.
    panel._on_asset_manager_click(_Event(container, menu_btn_a))
    assert panel._selected_asset_ids == {"a", "b"}
    assert [item["action"] for item in menus[-1][0]] == [
        "gallery:publish_many",
        "remove_selected",
        "trash_selected",
    ]

    # Right-clicking an unselected row collapses selection and opens single-item menu.
    panel._on_asset_manager_mousedown(_Event(container, rows["c"], params={"button": "1"}))
    assert panel._selected_asset_ids == {"c"}
    actions = [item["action"] for item in menus[-1][0]]
    assert "remove" in actions and "trash" in actions and "trash_selected" not in actions


def test_multiselection_batch_trash_and_remove_update_ui_and_preserve_failed(panel_module, monkeypatch, tmp_path):
    p_a = tmp_path / "a.licht"
    p_c = tmp_path / "c.licht"
    p_d = tmp_path / "d.licht"
    p_a.write_bytes(b"a")
    p_c.write_bytes(b"c")
    p_d.write_bytes(b"d")
    assets = {
        "a": _project("a", name="Alpha", path=str(p_a)),
        "b": _project("b", name="Beta", path=str(tmp_path / "missing.licht"), exists=False, available=False, status="MISSING"),
        "c": _project("c", name="Charlie", path=str(p_c)),
        "d": _project("d", name="Delta", path=str(p_d)),
    }
    panel, model, _service = _panel_with_service(panel_module, assets)
    panel._set_asset_selection({"a", "b"}, cursor="b", anchor="a")

    # Inspector RML multi-selection controls are bound and enabled.
    remove_visible, _remove_click = _gallery_control(panel, "can_remove_selected")
    trash_visible, _trash_click = _gallery_control(panel, "can_trash_selected")
    assert remove_visible and trash_visible
    panel._handle = model.handle

    trashed = []
    monkeypatch.setattr(panel_module, "_move_to_trash", lambda path: trashed.append(path))
    monkeypatch.setattr(
        panel_module.lf.ui,
        "confirm_dialog",
        lambda _title, _message, buttons, callback, *_rest: callback(
            next(btn for btn in buttons if btn != panel_module.tr("common.cancel"))
        ),
        raising=False,
    )

    # Batch trash across one existing + one missing item deletes both cleanly.
    panel.on_trash_selected_assets()
    assert trashed == [str(p_a)]
    assert [row["id"] for row in model.handle.records["assets"]] == ["c", "d"]
    assert panel._catalog_notice == ""

    # Partial failure keeps failed project selected and shows error notice while removing succeeded item.
    panel._set_asset_selection({"c", "d"}, cursor="c", anchor="c")

    def fail_on_d(path):
        if path == str(p_d):
            raise OSError("permission denied")
        trashed.append(path)

    monkeypatch.setattr(panel_module, "_move_to_trash", fail_on_d)
    panel.on_trash_selected_assets()
    assert [row["id"] for row in model.handle.records["assets"]] == ["d"]
    assert panel._selected_asset_ids == {"d"}
    assert panel._catalog_notice == panel_module.tr("projects.status.trash_failed")

    # Batch remove from library updates records immediately.
    panel._library_service.assets["e"] = _project("e", name="Echo", path=str(tmp_path / "e.licht"))
    panel._library_service.epoch += 1
    panel._sync_library_snapshot(force=True)
    panel._set_asset_selection({"d", "e"}, cursor="d", anchor="d")
    panel.on_remove_selected_assets()
    assert model.handle.records["assets"] == []
    assert panel._selected_asset_ids == set()


def test_selected_missing_row_theme_css_overrides_missing_border():
    theme_rcss = (
        Path(__file__).resolve().parents[2]
        / "src/visualizer/gui/rmlui/resources/asset_manager.theme.rcss"
    ).read_text(encoding="utf-8")
    missing_pos = theme_rcss.index(".asset-list-row.is-missing")
    selected_pos = theme_rcss.index(".asset-list-row.is-selected")
    assert selected_pos > missing_pos
    assert ".asset-list-row.is-missing.is-selected" in theme_rcss
