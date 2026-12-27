# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for hook-driven viewport overlay controllers."""

from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest


class _DataModelHandleStub:
    def __init__(self):
        self.dirty_all_calls = 0
        self.dirty_calls = []
        self.record_updates = {}

    def dirty_all(self):
        self.dirty_all_calls += 1

    def dirty(self, name):
        self.dirty_calls.append(name)

    def update_record_list(self, name, records):
        self.record_updates[name] = records


class _DataModelStub:
    def __init__(self):
        self.bound_binds = {}
        self.bound_funcs = {}
        self.bound_events = {}
        self.bound_record_lists = []
        self.handle = _DataModelHandleStub()

    def bind(self, name, getter, setter):
        self.bound_binds[name] = (getter, setter)

    def bind_func(self, name, getter):
        self.bound_funcs[name] = getter

    def bind_event(self, name, callback):
        self.bound_events[name] = callback

    def bind_record_list(self, name):
        self.bound_record_lists.append(name)

    def get_handle(self):
        return self.handle


class _ElementStub:
    def __init__(self):
        self.attrs = {}
        self.listeners = []

    def add_event_listener(self, name, callback):
        self.listeners.append((name, callback))

    def get_attribute(self, name, default_val=""):
        return self.attrs.get(name, default_val)

    def set_attribute(self, name, value):
        self.attrs[name] = value

    def remove_attribute(self, name):
        self.attrs.pop(name, None)


class _DocumentStub:
    def __init__(self):
        self.body = _ElementStub()
        self.created_models = []
        self.removed_models = []
        self.model = _DataModelStub()

    def get_element_by_id(self, element_id):
        if element_id == "overlay-body":
            return self.body
        return None

    def add_event_listener(self, event_name, callback):
        pass

    def query_selector_all(self, selector):
        return []

    def create_data_model(self, name):
        self.created_models.append(name)
        return self.model

    def remove_data_model(self, name):
        self.removed_models.append(name)
        return True


def _install_stub_modules(monkeypatch):
    hook_calls = []
    remove_calls = []
    dismiss_calls = []
    cancel_calls = []
    import_state = {}
    video_state = {}
    document = _DocumentStub()

    translations = {
        "menu.file": "File",
        "menu.file.import": "Import",
        "startup.drop_files_hint": "Or use {path}",
    }
    ui_stub = SimpleNamespace(
        get_model_alignment_state=lambda: SimpleNamespace(active=False),
        add_hook=lambda panel, section, callback, position="append": hook_calls.append(
            (panel, section, callback, position)
        ),
        remove_hook=lambda panel, section, callback: remove_calls.append(
            (panel, section, callback)
        ),
        rml=SimpleNamespace(get_document=lambda _name: document),
        context=lambda: SimpleNamespace(),
        get_content_type=lambda: "splat_files",
        get_active_tool=lambda: "",
        get_transform_space=lambda: 1,
        get_pivot_mode=lambda: 0,
        UILayout=SimpleNamespace(WindowFlags=SimpleNamespace(
            NoTitleBar=1,
            NoResize=2,
            NoMove=4,
            NoScrollbar=8,
            NoInputs=16,
            NoBackground=32,
            NoFocusOnAppearing=64,
            NoBringToFrontOnFocus=128,
        )),
        tr=lambda key: translations.get(key, key),
        get_import_state=lambda: dict(import_state),
        get_video_export_state=lambda: dict(video_state),
        dismiss_import=lambda: dismiss_calls.append(True),
        cancel_video_export=lambda: cancel_calls.append(True),
        is_scene_empty=lambda: False,
        is_panel_enabled=lambda _panel_id: False,
        is_drag_hovering=lambda: False,
        is_startup_visible=lambda: False,
        is_sequencer_visible=lambda: False,
        get_sequencer_state=lambda: None,
        get_time=lambda: 0.0,
    )

    lf_stub = ModuleType("lichtfeld")
    lf_stub.get_collision_state = lambda: {"has_collision": False}
    lf_stub.ui = ui_stub
    lf_stub.can_transform_selection = lambda: True
    lf_stub.get_selected_node_names = lambda: []
    monkeypatch.setitem(sys.modules, "lichtfeld", lf_stub)

    return hook_calls, remove_calls, dismiss_calls, cancel_calls, import_state, video_state, document


@pytest.fixture
def overlays_module(monkeypatch):
    project_root = Path(__file__).parent.parent.parent
    source_python = project_root / "src" / "python"
    if str(source_python) in sys.path:
        sys.path.remove(str(source_python))
    sys.path.insert(0, str(source_python))

    sys.modules.pop("lfs_plugins", None)
    sys.modules.pop("lfs_plugins.overlays", None)
    sys.modules.pop("lfs_plugins.toolbar", None)
    sys.modules.pop("lfs_plugins.transform_controls", None)
    fixture = _install_stub_modules(monkeypatch)
    module = import_module("lfs_plugins.overlays")
    return (module, *fixture)


def test_register_uses_draw_hook_and_native_document_sync(overlays_module):
    module, hook_calls, _remove_calls, *_rest = overlays_module

    module.register()

    assert hook_calls == [
        ("viewport_overlay", "draw", hook_calls[0][2], "append"),
    ]


def test_unregister_removes_draw_hook(overlays_module):
    module, hook_calls, remove_calls, *_rest = overlays_module

    module.register()
    module.unregister()

    assert len(hook_calls) == 1
    assert remove_calls == [
        ("viewport_overlay", "draw", hook_calls[0][2]),
    ]


def test_on_document_unloaded_resets_controller(overlays_module):
    module, *_rest, _document = overlays_module

    module.register()
    assert module._document_controller is not None
    assert module._document_controller._handle is not None

    module.on_document_unloaded()

    assert module._document_controller is not None
    assert module._document_controller._handle is None


def test_document_sync_binds_model_and_updates_actions(overlays_module):
    (
        module,
        _hook_calls,
        _remove_calls,
        dismiss_calls,
        cancel_calls,
        import_state,
        video_state,
        document,
    ) = overlays_module

    import_state.update({
        "active": True,
        "dataset_type": "dataset",
        "path": "/tmp/demo",
        "progress": 0.25,
        "stage": "Scanning",
    })
    video_state.update({
        "active": True,
        "progress": 0.5,
        "current_frame": 12,
        "total_frames": 48,
        "stage": "Encoding",
    })

    module._hook_registered = True
    assert module.sync_document(document) is True

    assert document.created_models == ["viewport_overlay_status"]
    assert document.model.handle.dirty_all_calls == 3
    assert document.body.get_attribute("data-viewport-overlay-status-bound", "") == "1"
    assert document.model.bound_funcs["show_import_overlay"]() is True
    assert document.model.bound_funcs["show_import_backdrop"]() is True
    assert document.model.bound_funcs["import_progress_pct"]() == "25%"
    assert document.model.bound_funcs["video_frame_text"]() == "Frame 12 / 48"

    document.model.bound_events["overlay_action"](None, None, ["dismiss_import"])
    document.model.bound_events["overlay_action"](None, None, ["cancel_video_export"])

    assert dismiss_calls == [True]
    assert cancel_calls == [True]


def test_document_sync_prefers_native_overlay_store(overlays_module, monkeypatch):
    (
        module,
        _hook_calls,
        _remove_calls,
        _dismiss_calls,
        _cancel_calls,
        import_state,
        video_state,
        document,
    ) = overlays_module

    import_state.update({"active": False})
    video_state.update({"active": False})
    native_states = {
        "import_overlay_state": {
            "active": True,
            "dataset_type": "COLMAP",
            "path": "bicycle",
            "progress": 0.7,
            "stage": "Reading cameras",
        },
        "video_export_overlay_state": {
            "active": True,
            "progress": 0.25,
            "current_frame": 4,
            "total_frames": 16,
            "stage": "Encoding",
        },
    }
    monkeypatch.setattr(
        module,
        "_native_store_value",
        lambda field, fallback: native_states.get(field, fallback),
    )

    module._hook_registered = True
    assert module.sync_document(document) is True

    assert document.model.bound_funcs["show_import_overlay"]() is True
    assert document.model.bound_funcs["import_progress_pct"]() == "70%"
    assert document.model.bound_funcs["import_stage"]() == "Reading cameras"
    assert document.model.bound_funcs["show_video_overlay"]() is True
    assert document.model.bound_funcs["video_frame_text"]() == "Frame 4 / 16"


def test_import_completion_hides_backdrop(overlays_module):
    (
        module,
        _hook_calls,
        _remove_calls,
        _dismiss_calls,
        _cancel_calls,
        import_state,
        _video_state,
        document,
    ) = overlays_module

    import_state.update({
        "active": False,
        "show_completion": True,
        "success": True,
    })

    module._sync_viewport_overlay_document(document)

    assert document.model.bound_funcs["show_import_overlay"]() is True
    assert document.model.bound_funcs["show_import_backdrop"]() is False


def test_empty_state_hint_follows_the_scene_and_dirties_only_on_change(overlays_module, monkeypatch):
    module, *_rest, document = overlays_module
    scene_empty = [True]
    drag_hovering = [False]
    monkeypatch.setattr(module.lf.ui, "is_scene_empty", lambda: scene_empty[0])
    monkeypatch.setattr(module.lf.ui, "is_drag_hovering", lambda: drag_hovering[0])

    module._sync_viewport_overlay_document(document)
    funcs = document.model.bound_funcs
    handle = document.model.handle
    assert funcs["show_empty_state"]() is True
    assert funcs["empty_state_title"]() == "startup.drop_files_title"
    assert funcs["empty_state_import_hint"]() == "Or use File > Import"

    dirty_after_first_sync = handle.dirty_all_calls
    module._sync_viewport_overlay_document(document)
    assert handle.dirty_all_calls == dirty_after_first_sync, "an idle frame dirtied the overlay model"

    drag_hovering[0] = True
    module._sync_viewport_overlay_document(document)
    assert funcs["show_empty_state"]() is False
    assert handle.dirty_all_calls == dirty_after_first_sync + 1

    drag_hovering[0] = False
    scene_empty[0] = False
    module._sync_viewport_overlay_document(document)
    assert funcs["show_empty_state"]() is False


def test_empty_state_hint_stays_hidden_while_capture_tracks(overlays_module, monkeypatch):
    from types import SimpleNamespace
    import sys

    module, *_ = overlays_module
    monkeypatch.setattr(module.lf.ui, "is_scene_empty", lambda: True)
    monkeypatch.setattr(module.lf.ui, "is_drag_hovering", lambda: False)
    monkeypatch.setattr(module.lf.ui, "is_startup_visible", lambda: False)
    controller = SimpleNamespace(slam_phase="ready")
    controller.slam_in_progress = lambda: controller.slam_phase in ("starting", "running", "finishing")
    monkeypatch.setitem(sys.modules, "lfs_plugins.capture.controller", SimpleNamespace(get_existing=lambda: controller))
    assert module._empty_state_visible(False)
    for phase in ("starting", "running", "finishing"):
        controller.slam_phase = phase
        assert not module._empty_state_visible(False)


@pytest.mark.parametrize("import_overlay", [
    {"active": True},
    {"active": False, "show_completion": True},
])
def test_empty_state_hint_stays_hidden_while_import_overlay_is_visible(
    overlays_module, monkeypatch, import_overlay
):
    (
        module,
        _hook_calls,
        _remove_calls,
        _dismiss_calls,
        _cancel_calls,
        import_state,
        _video_state,
        document,
    ) = overlays_module
    monkeypatch.setattr(module.lf.ui, "is_scene_empty", lambda: True)
    import_state.update(import_overlay)

    module._sync_viewport_overlay_document(document)

    assert document.model.bound_funcs["show_import_overlay"]() is True
    assert document.model.bound_funcs["show_empty_state"]() is False

    import_state.clear()
    module._sync_viewport_overlay_document(document)

    assert document.model.bound_funcs["show_import_overlay"]() is False
    assert document.model.bound_funcs["show_empty_state"]() is True
