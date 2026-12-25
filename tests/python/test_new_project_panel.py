# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Focused behavior tests for the New Project panel."""

from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
import threading
import time
import sys

import pytest


class _Handle:
    def dirty(self, _name):
        pass

    def dirty_all(self):
        pass


@pytest.fixture
def new_project_module(monkeypatch, tmp_path):
    source_python = Path(__file__).parents[2] / "src" / "python"
    if str(source_python) not in sys.path:
        sys.path.insert(0, str(source_python))
    for name in list(sys.modules):
        if name == "lfs_plugins" or name.startswith("lfs_plugins."):
            sys.modules.pop(name, None)

    location = tmp_path / "projects"
    location.mkdir()
    dataset = tmp_path / "garden"
    dataset.mkdir()
    splat = tmp_path / "model.ply"
    splat.write_bytes(b"ply")
    info = SimpleNamespace(
        base_path=dataset,
        images_path=dataset / "images",
        sparse_path=dataset / "sparse",
        masks_path=dataset / "masks",
        has_masks=False,
        image_count=4,
        mask_count=0,
    )
    state = SimpleNamespace(
        location=location,
        dataset=dataset,
        splat=splat,
        info=info,
        enabled=[],
        prompts=[],
        calls=[],
        dirty=False,
        training=False,
        embed_default=False,
        scheduled=[],
        scheduled_event=threading.Event(),
        registered_classes=[],
        registered_panels={},
        create_result=True,
        create_pending=False,
    )

    def schedule_on_ui_thread(callback):
        state.scheduled.append(callback)
        state.scheduled_event.set()

    def confirm(title, message, buttons, callback=None):
        state.prompts.append((title, message, buttons, callback))

    lf_stub = ModuleType("lichtfeld")
    lf_stub.io = SimpleNamespace(is_ssog_path=lambda _path: False, is_tiles3d_path=lambda _path: False)
    lf_stub.ui = SimpleNamespace(
        Panel=type("Panel", (), {}),
        PanelSpace=SimpleNamespace(FLOATING="FLOATING"),
        PanelHeightMode=SimpleNamespace(CONTENT="CONTENT"),
        PanelOption=SimpleNamespace(DEFAULT_CLOSED="DEFAULT_CLOSED"),
        get_current_language=lambda: "en",
        get_project_location=lambda: str(state.location),
        get_default_project_location=lambda: str(location),
        set_panel_enabled=lambda panel_id, enabled: state.enabled.append((panel_id, enabled)),
        is_panel_enabled=lambda panel_id: next((enabled for identifier, enabled in reversed(state.enabled)
                                               if identifier == panel_id), False),
        tr=lambda key: key,
        confirm_dialog=confirm,
        open_dataset_folder_dialog=lambda: str(dataset),
        open_ply_file_dialog=lambda _start="": str(splat),
        open_init_file_dialog=lambda _start="": str(splat),
        get_embed_dataset_by_default=lambda: state.embed_default,
        schedule_on_ui_thread=schedule_on_ui_thread,
        get_panel_object=lambda panel_id: state.registered_panels.get(panel_id),
    )
    def register_class(cls):
        state.registered_classes.append(cls)
        state.registered_panels[cls.id] = cls()

    lf_stub.register_class = register_class
    lf_stub.is_dataset_path = lambda path: str(path) == str(dataset)
    lf_stub.detect_dataset_info = lambda _path: info
    lf_stub.optimization_params = lambda: None
    lf_stub.project_is_dirty = lambda: state.dirty
    lf_stub.project_has_path = lambda: True
    lf_stub.is_training_active = lambda: state.training
    def project_create(*args, **kwargs):
        state.calls.append(("create", args, kwargs))
        return state.create_result

    lf_stub.project_create = project_create
    lf_stub.project_create_pending = lambda: state.create_pending
    lf_stub.load_file = lambda *args, **kwargs: state.calls.append(("load", args, kwargs))
    lf_stub.project_embed_dataset = lambda: state.calls.append(("embed", (), {}))
    monkeypatch.setitem(sys.modules, "lichtfeld", lf_stub)
    state.lf = lf_stub
    return import_module("lfs_plugins.import_panels"), state


def _panel(module):
    panel = module.NewProjectPanel()
    panel._handle = _Handle()
    panel._dialog_mounted = True
    return panel


def test_choose_project_folder_creates_there_without_changing_default(new_project_module, tmp_path):
    module, state = new_project_module
    panel = _panel(module)
    panel.show("")
    destination = tmp_path / "自定义 projects"
    destination.mkdir()
    state.lf.ui.open_folder_dialog = lambda *_: str(destination)
    panel._on_browse_destination()
    panel._set_name("Garden")
    panel._on_do_create()
    assert state.calls[0][1] == (str(destination / "Garden.licht"),)
    assert state.lf.ui.get_project_location() == str(state.location)
    panel.show("")
    assert panel._target_path().parent == state.location


def test_custom_folder_overwrite_and_cancel(new_project_module, tmp_path):
    module, state = new_project_module
    panel = _panel(module)
    panel.show("")
    destination = tmp_path / "custom"
    destination.mkdir()
    existing = destination / "Garden.licht"
    existing.write_bytes(b"existing project")
    panel._set_name("Garden")
    state.lf.ui.open_folder_dialog = lambda *_: str(destination)
    panel._on_browse_destination()
    state.lf.ui.open_folder_dialog = lambda *_: ""
    panel._on_browse_destination()
    assert panel._target_path() == existing
    panel._on_do_create()
    assert not state.calls
    assert existing.read_bytes() == b"existing project"
    state.prompts[-1][3]("new_project.overwrite")
    assert state.calls[0][1] == (str(existing),)
    assert state.calls[0][2]["overwrite"] is True


def test_changing_destination_invalidates_pending_overwrite(new_project_module, tmp_path):
    module, state = new_project_module
    panel = _panel(module)
    panel.show("")
    panel._set_name("Garden")
    (state.location / "Garden.licht").write_bytes(b"existing")
    panel._on_do_create()
    confirm = state.prompts[-1][3]
    destination = tmp_path / "custom"
    destination.mkdir()
    state.lf.ui.open_folder_dialog = lambda *_: str(destination)
    panel._on_browse_destination()
    confirm("new_project.overwrite")
    assert not state.calls


def _run_scheduled(state, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if state.scheduled:
            callbacks = state.scheduled[:]
            del state.scheduled[:]
            state.scheduled_event.clear()
            for callback in callbacks:
                callback()
            return
        state.scheduled_event.wait(max(0.0, deadline - time.monotonic()))
    raise AssertionError("worker did not schedule a UI callback")


def test_temporal_source_dispatches_the_manifest_to_the_temporal_importer(new_project_module, tmp_path):
    module, state = new_project_module
    manifest = tmp_path / "sequence.json"
    manifest.write_text("{}", encoding="utf-8")
    state.lf._probe_temporal_capture = lambda path: (
        {"manifest": str(manifest), "frame_count": 24, "first_seconds": 0.5, "last_seconds": 2.5}
        if Path(path) == manifest
        else None
    )
    state.lf.ui.tr = lambda key: (
        "{frames} time samples · {seconds} s" if key == "new_project.temporal_summary" else key
    )
    panel = _panel(module)
    panel._name = "capture"
    state.lf.ui.open_json_file_dialog = lambda: str(manifest)
    panel._on_browse_sequence()
    _run_scheduled(state)

    assert panel._source_path == str(manifest)
    assert panel._source_kind == "temporal"
    assert panel._temporal_summary() == "24 time samples · 2.000 s"
    assert panel._can_create()
    panel._on_do_create()
    assert [call[0] for call in state.calls] == ["create", "load"]
    assert state.calls[-1][2]["path"] == str(manifest)
    assert state.calls[-1][2]["temporal_capture"]

    panel._apply_source_path(str(state.dataset))
    panel._start_source_probe()
    _run_scheduled(state)
    assert panel._source_kind == "dataset"
    assert panel._temporal_summary() == ""
    assert panel._can_create()


def _register_lazy_panel(state, name):
    panels = import_module("lfs_plugins.panels")
    panels._register_lazy_panel(state.lf, name)


def test_open_new_project_panel_loads_lazy_proxy(new_project_module):
    module, state = new_project_module
    _register_lazy_panel(state, "new_project")

    assert len(state.registered_classes) == 1
    assert module._new_project_panel is None
    assert module.open_new_project_panel("/tmp/x") is True
    assert module._new_project_panel._source_path == "/tmp/x"


def test_open_resume_checkpoint_panel_loads_lazy_proxy(new_project_module):
    module, state = new_project_module
    module.lf.read_checkpoint_header = lambda _path: SimpleNamespace(
        iteration=12, num_gaussians=34
    )
    module.lf.read_checkpoint_params = lambda _path: SimpleNamespace(
        dataset_path=state.dataset, output_path=state.location / "resumed.licht"
    )
    _register_lazy_panel(state, "resume_checkpoint")

    assert len(state.registered_classes) == 1
    assert module._resume_checkpoint_panel is None
    assert module.open_resume_checkpoint_panel("/tmp/checkpoint.ckpt") is True
    assert module._resume_checkpoint_panel._checkpoint_path == "/tmp/checkpoint.ckpt"


def test_dataset_create_emits_project_before_load_without_output_path(new_project_module):
    module, state = new_project_module
    panel = _panel(module)

    assert panel.show(str(state.dataset)) is True
    _run_scheduled(state)
    panel._on_do_create()

    assert [call[0] for call in state.calls] == ["create", "load"]
    assert state.calls[0][1][0].endswith("garden.licht")
    assert state.calls[1][2]["is_dataset"] is True
    assert "output_path" not in state.calls[1][2]


def test_splat_and_blank_create(new_project_module):
    module, state = new_project_module
    panel = _panel(module)
    panel.show(str(state.splat))
    _run_scheduled(state)
    panel._on_do_create()
    assert len(state.calls) == 2
    assert state.calls[1][2] == {"path": str(state.splat), "is_dataset": False, "discard_changes": True}

    state.calls.clear()
    panel.show("")
    _run_scheduled(state)
    panel._on_do_create()
    assert len(state.calls) == 1
    assert state.calls[0][0] == "create"


def test_dataset_checkbox_defaults_from_preference_and_embeds_after_load(new_project_module):
    module, state = new_project_module
    state.embed_default = True
    panel = _panel(module)

    assert panel.show(str(state.dataset)) is True
    _run_scheduled(state)
    assert panel._source_kind == "dataset"
    assert panel._embed_dataset is True
    panel._on_do_create()
    assert [call[0] for call in state.calls] == ["create", "load", "embed"]

    state.calls.clear()
    panel.show(str(state.splat))
    _run_scheduled(state)
    assert panel._source_kind == "splat"
    assert panel._embed_dataset is True
    panel._on_do_create()
    assert [call[0] for call in state.calls] == ["create", "load"]


def test_create_prompts_only_when_pressed_and_propagates_stop_training(new_project_module):
    module, state = new_project_module
    panel = _panel(module)
    state.dirty = True
    state.training = True
    panel.show("")
    assert state.prompts == []
    panel._on_do_create()
    assert len(state.prompts) == 1
    state.prompts[0][3]("unsaved_work.continue_without_saving")
    assert len(state.prompts) == 2
    state.prompts[1][3]("common.yes")
    assert state.calls[0][2]["stop_training"] is True


@pytest.mark.parametrize("name", ["", "bad/name", "bad?name", "bad.", "CON", "Lpt1.txt"])
def test_name_validation_gates_creation(new_project_module, name):
    module, _state = new_project_module
    panel = _panel(module)
    panel.show("")
    panel._set_name(name)
    assert panel._name_is_valid() is False
    assert panel._can_create() is False


def test_exists_check_and_dedupe(new_project_module):
    module, state = new_project_module
    (state.location / "garden.licht").write_bytes(b"existing")
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)
    assert panel._name == "garden-2"
    panel._set_name("garden")
    panel._source_probe_due = time.monotonic() - 1.0
    panel.on_update(None)
    _run_scheduled(state)
    assert panel._target_exists() is True
    assert panel._can_create() is True


def test_existing_name_prompts_overwrite_cancel_keeps_form(new_project_module):
    module, state = new_project_module
    (state.location / "garden.licht").write_bytes(b"existing")
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)
    panel._set_name("garden")
    panel._on_do_create()

    assert state.calls == []
    assert len(state.prompts) == 1
    title, message, buttons, callback = state.prompts[0]
    assert title == "new_project.overwrite_title"
    assert message == "new_project.overwrite_message"
    assert buttons == ["new_project.overwrite", "common.cancel"]
    callback("common.cancel")
    assert state.calls == []
    assert state.enabled[-1] == ("lfs.new_project", True)
    assert panel._name == "garden"
    assert panel._source_path == str(state.dataset)


def test_overwrite_message_substitutes_project_name(new_project_module):
    module, state = new_project_module
    originals = {}

    def tr(key):
        if key == "new_project.overwrite_message":
            return 'A project named "{name}" already exists.'
        return key

    originals["tr"] = module.lf.ui.tr
    module.lf.ui.tr = tr
    (state.location / "garden.licht").write_bytes(b"existing")
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)
    panel._set_name("garden")
    panel._on_do_create()
    assert 'A project named "garden" already exists.' == state.prompts[0][1]
    module.lf.ui.tr = originals["tr"]


def test_existing_name_overwrite_creates_and_loads_dataset(new_project_module):
    module, state = new_project_module
    (state.location / "garden.licht").write_bytes(b"existing")
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)
    panel._set_name("garden")
    panel._on_do_create()
    state.prompts[0][3]("new_project.overwrite")

    assert [call[0] for call in state.calls] == ["create", "load"]
    assert state.calls[0][2]["overwrite"] is True
    assert state.calls[0][2]["discard_changes"] is True
    assert state.enabled[-1] == ("lfs.new_project", False)


def test_rapid_create_before_exists_probe_still_prompts(new_project_module):
    module, state = new_project_module
    (state.location / "garden.licht").write_bytes(b"existing")
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)
    panel._set_name("garden")
    assert panel._target_exists() is False
    assert panel._can_create() is True
    panel._on_do_create()
    assert state.calls == []
    assert state.prompts[0][0] == "new_project.overwrite_title"
    assert panel._name == "garden"
    assert state.enabled[-1] == ("lfs.new_project", True)


def test_late_collision_after_create_click_prompts_overwrite(new_project_module):
    module, state = new_project_module
    state.dirty = True
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)
    panel._on_do_create()
    assert state.calls == []
    assert state.prompts[0][0] == "new_project.title"
    (state.location / "garden.licht").write_bytes(b"late")
    state.prompts[0][3]("unsaved_work.continue_without_saving")
    assert state.calls == []
    assert state.prompts[-1][0] == "new_project.overwrite_title"
    state.prompts[-1][3]("common.cancel")
    assert state.calls == []
    assert state.enabled[-1] == ("lfs.new_project", True)
    assert panel._name == "garden"


def test_failed_create_keeps_form_and_skips_load(new_project_module):
    module, state = new_project_module
    state.create_result = False
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)
    panel._on_do_create()
    assert [call[0] for call in state.calls] == ["create"]
    assert state.enabled[-1] == ("lfs.new_project", True)


def test_deferred_create_still_issues_dependent_load(new_project_module):
    module, state = new_project_module
    state.create_result = False
    state.create_pending = True
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)
    panel._on_do_create()
    assert [call[0] for call in state.calls] == ["create", "load"]
    assert state.enabled[-1] == ("lfs.new_project", False)


@pytest.mark.parametrize("folder", ["images", "images_2", "images_4", "images_8", "input", "rgb", "."])
@pytest.mark.parametrize("deferred", [False, True])
def test_create_imports_detected_image_folder(new_project_module, folder, deferred):
    module, state = new_project_module
    state.info.images_path = state.dataset / folder
    state.create_result = not deferred
    state.create_pending = deferred
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)
    assert panel._string_attr("images_path") == str(state.info.images_path)

    panel._on_do_create()

    assert [call[0] for call in state.calls] == ["create", "load"]
    assert state.calls[1][2].get("images_folder", "images") == folder
    assert state.calls[1][2]["path"] == str(state.dataset)
    assert state.calls[1][2]["is_dataset"] is True


def test_detected_image_folder_is_captured_before_consent(new_project_module):
    module, state = new_project_module
    state.info.images_path = state.dataset / "images_8"
    state.dirty = True
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)
    panel._on_do_create()
    state.info.images_path = state.dataset / "images"
    state.prompts[0][3]("unsaved_work.continue_without_saving")
    assert state.calls[1][2]["images_folder"] == "images_8"


def test_blank_and_splat_overwrite_authorization(new_project_module):
    module, state = new_project_module
    (state.location / "untitled.licht").write_bytes(b"existing")
    panel = _panel(module)
    panel.show("")
    panel._set_name("untitled")
    panel._on_do_create()
    state.prompts[0][3]("new_project.overwrite")
    assert len(state.calls) == 1
    assert state.calls[0][0] == "create"
    assert state.calls[0][2]["overwrite"] is True

    state.calls.clear()
    state.prompts.clear()
    (state.location / "model.licht").write_bytes(b"existing")
    panel.show(str(state.splat))
    _run_scheduled(state)
    panel._set_name("model")
    panel._on_do_create()
    state.prompts[0][3]("new_project.overwrite")
    assert [call[0] for call in state.calls] == ["create", "load"]
    assert state.calls[0][2]["overwrite"] is True
    assert state.calls[1][2]["is_dataset"] is False


def test_min_track_length_and_keyboard_boundaries(new_project_module):
    module, state = new_project_module
    sparse = state.dataset / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "points3D.txt").write_text("", encoding="utf-8")
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)
    assert panel._show_min_track_length() is True
    panel._set_min_track_length_str("4")
    panel._on_min_track_length_step(args=["1"])
    assert panel._min_track_length == 5
    panel._set_init_path("seed.ply")
    assert panel._show_min_track_length_warning() is True
    panel._on_do_cancel()
    assert state.enabled[-1] == ("lfs.new_project", False)


def test_source_probe_is_debounced_until_idle(new_project_module, monkeypatch):
    module, state = new_project_module
    calls = []
    module.lf.is_dataset_path = lambda path: calls.append(path) or True
    panel = _panel(module)
    panel._set_source_path(str(state.dataset))
    assert calls == []
    assert panel._source_kind == "checking"
    panel._source_probe_due = time.monotonic() - 1.0
    panel.on_update(None)
    _run_scheduled(state)
    assert calls == [str(state.dataset)]


def test_creation_does_not_save_the_open_dialog(new_project_module):
    module, state = new_project_module
    panel = _panel(module)
    panel.show("")
    original_create = state.lf.project_create

    def create(*args, **kwargs):
        assert state.enabled[-1] == ("lfs.new_project", False)
        return original_create(*args, **kwargs)

    state.lf.project_create = create
    panel._on_do_create()
    assert state.calls[0][0] == "create"


def test_failed_creation_restores_the_dialog(new_project_module):
    module, state = new_project_module
    panel = _panel(module)
    panel.show("")

    def fail(*args, **kwargs):
        assert state.enabled[-1] == ("lfs.new_project", False)
        raise RuntimeError("write failed")

    state.lf.project_create = fail
    with pytest.raises(RuntimeError, match="write failed"):
        panel._on_do_create()
    assert state.enabled[-1] == ("lfs.new_project", True)


def test_restored_panel_visibility_does_not_request_a_new_project(new_project_module):
    module, state = new_project_module
    panel = _panel(module)
    assert not panel.poll(None)
    panel.show("")
    assert panel.poll(None)
    panel._on_do_cancel()
    # Old projects may contain enabled=True for this command dialog.
    state.lf.ui.set_panel_enabled(panel.id, True)
    from lfs_plugins.panels import apply_panel_chrome
    apply_panel_chrome(panel, {})
    assert state.enabled[-1] == (panel.id, False)
    assert not panel.poll(None)
    panel.show("")
    assert panel.poll(None)


@pytest.mark.parametrize("deferred_unmount", [False, True])
def test_failed_creation_keeps_requested_dialog_after_unmount(new_project_module, deferred_unmount):
    module, state = new_project_module
    panel = _panel(module)
    panel.show("")

    def fail(*args, **kwargs):
        if not deferred_unmount:
            panel.on_unmount(None)
        raise RuntimeError("write failed")

    state.lf.project_create = fail
    with pytest.raises(RuntimeError, match="write failed"):
        panel._on_do_create()
    if deferred_unmount:
        panel.on_unmount(None)
    panel.apply_chrome({})
    assert panel.poll(None)
    assert state.enabled[-1] == (panel.id, True)
    assert panel._can_create()


def _colmap_model(state):
    state.info.sparse_path.mkdir()
    (state.info.sparse_path / "cameras.bin").write_bytes(b"")


def test_dataset_without_images_asks_for_the_images_folder(new_project_module):
    module, state = new_project_module
    _colmap_model(state)
    state.info.image_count = 0
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)

    assert panel._advanced_expanded is True
    assert panel._can_create() is False
    assert panel._create_hint() == "new_project.no_images"


@pytest.mark.parametrize("outside", [True, False])
def test_chosen_images_folder_is_detected_and_loaded(new_project_module, tmp_path, outside):
    module, state = new_project_module
    _colmap_model(state)
    state.info.image_count = 0
    photos = tmp_path / "photos" if outside else state.dataset / "frames"
    photos.mkdir()
    probed = []

    def detect(path, images_path=None):
        probed.append(images_path)
        if images_path is None:
            return state.info
        return SimpleNamespace(**{**vars(state.info), "images_path": Path(images_path), "image_count": 3})

    state.lf.detect_dataset_info = detect
    state.lf.ui.open_folder_dialog = lambda *_: str(photos)
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)
    panel._on_browse_images()
    panel._start_source_probe()
    _run_scheduled(state)

    assert probed[-1] == str(photos)
    assert panel._shown_images_path() == str(photos)
    assert panel._can_create() is True
    panel._on_do_create()
    assert [call[0] for call in state.calls] == ["create", "load"]
    assert state.calls[1][2]["images_folder"] == (str(photos) if outside else "frames")


def test_dataset_without_colmap_model_is_not_held_for_images(new_project_module):
    module, state = new_project_module
    state.info.image_count = 0
    panel = _panel(module)
    panel.show(str(state.dataset))
    _run_scheduled(state)

    assert panel._can_create() is True
    assert panel._create_hint() == ""
