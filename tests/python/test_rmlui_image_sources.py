# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for RmlUI image source escaping in Python panels."""

from importlib import import_module
from pathlib import Path
from threading import Lock
from types import ModuleType, SimpleNamespace
from urllib.parse import quote
import sys

import pytest


_RML_PATH_SAFE_CHARS = "/:._-~"


def _install_lf_stub(monkeypatch):
    class _Panel:
        def on_mount(self, _doc):
            pass

        def on_unmount(self, _doc):
            pass

    lf_stub = ModuleType("lichtfeld")
    lf_stub.get_scene = lambda: None
    lf_stub.optimization_params = lambda: None
    lf_stub.ui = SimpleNamespace(
        Panel=_Panel,
        PanelSpace=SimpleNamespace(FLOATING="FLOATING"),
        PanelHeightMode=SimpleNamespace(FILL="FILL", CONTENT="CONTENT"),
        PanelOption=SimpleNamespace(DEFAULT_CLOSED="DEFAULT_CLOSED"),
        tr=lambda key: key,
        open_url=lambda _url: None,
        get_ui_scale=lambda: 1.0,
        set_panel_enabled=lambda _panel_id, _enabled: None,
        is_panel_enabled=lambda _panel_id: False,
        get_panel_object=lambda _panel_id: None,
        get_image_info=lambda _path: (0, 0, 0),
        preview_texture_status=lambda _source, _document=None: "ready",
        request_redraw=lambda _delay=0.0: None,
        sam_preview_poll=lambda: {"phase": "idle"},
        sam_preview_close=lambda: None,
    )
    actions = SimpleNamespace(NONE="none", IMAGE_PREVIEW_DELETE="delete",
                              IMAGE_PREVIEW_GENERATE="generate", IMAGE_PREVIEW_REMOVE_POINT="remove")
    keys = {(261, 0): actions.IMAGE_PREVIEW_DELETE, (257, 0): actions.IMAGE_PREVIEW_GENERATE}
    mouse = {(1, 0): actions.IMAGE_PREVIEW_REMOVE_POINT}
    lf_stub.keymap = SimpleNamespace(
        Action=actions, ToolMode=SimpleNamespace(IMAGE_PREVIEW="image_preview"),
        MouseButton=SimpleNamespace(LEFT=0, RIGHT=1, MIDDLE=2),
        is_capturing=lambda: False,
        bindings_revision=lambda: 0,
        get_action_for_key=lambda scope, key, mods: keys.get((key, mods), actions.NONE),
        get_action_for_mouse_button=lambda scope, button, mods, double=False: mouse.get((button, mods), actions.NONE) if not double else actions.NONE,
        get_trigger_description=lambda action, scope: action,
        get_action_name=lambda action: action,
    )
    lf_stub.undo = SimpleNamespace(push=lambda *a, **kw: None, undo=lambda: False, can_undo=lambda: False)
    monkeypatch.setitem(sys.modules, "lichtfeld", lf_stub)


@pytest.fixture
def panel_modules(monkeypatch):
    project_root = Path(__file__).parent.parent.parent
    source_python = project_root / "src" / "python"
    if str(source_python) in sys.path:
        sys.path.remove(str(source_python))
    sys.path.insert(0, str(source_python))

    for module_name in [
        "lfs_plugins.image_preview_panel",
        "lfs_plugins.getting_started_panel",
        "lfs_plugins",
    ]:
        sys.modules.pop(module_name, None)

    _install_lf_stub(monkeypatch)

    image_preview = import_module("lfs_plugins.image_preview_panel")
    getting_started = import_module("lfs_plugins.getting_started_panel")
    return image_preview, getting_started


def test_preview_url_percent_encodes_image_paths(panel_modules, tmp_path):
    image_preview, _ = panel_modules
    panel = image_preview.ImagePreviewPanel()
    panel._last_training_params = (2, 3840, True)

    image_path = tmp_path / "Photogrammetry Sekal pipes" / "frame & sample(1).jpg"
    preview_url = panel._make_preview_url(image_path, cam_uid=9, thumb=256)

    expected_path = quote(str(image_path), safe=_RML_PATH_SAFE_CHARS)
    assert preview_url.endswith(f"&path={expected_path}")
    assert str(image_path) not in preview_url
    assert "%20" in preview_url
    assert "%26" in preview_url
    assert "%28" in preview_url
    assert "%29" in preview_url


def test_first_preview_request_survives_lazy_panel_creation(panel_modules, tmp_path):
    image_preview, _ = panel_modules
    image_preview._pending_open = None
    image_path = tmp_path / "first.jpg"

    image_preview.open_image_preview([image_path], [None], 0, [17])

    assert image_preview._pending_open is not None
    panel = image_preview.ImagePreviewPanel()
    assert image_preview._pending_open is None
    assert panel._image_paths == [image_path.resolve()]
    assert panel._camera_uids == [17]


def test_first_preview_request_opens_once_during_lazy_reentry(
        panel_modules, tmp_path, monkeypatch):
    image_preview, _ = panel_modules
    image_preview._pending_open = None
    image_path = tmp_path / "first.jpg"
    open_calls = []
    original_open = image_preview.ImagePreviewPanel.open

    def track_open(panel, image_paths, mask_paths, start_index, camera_uids=None, camera_nodes=None):
        open_calls.append((image_paths, mask_paths, start_index, camera_uids))
        return original_open(panel, image_paths, mask_paths, start_index, camera_uids, camera_nodes)

    monkeypatch.setattr(image_preview.ImagePreviewPanel, "open", track_open)

    instances = []

    class LazyPanel:
        @property
        def open(self):
            panel = image_preview.ImagePreviewPanel()
            instances.append(panel)
            return panel.open

    sys.modules["lichtfeld"].ui.get_panel_object = lambda _panel_id: LazyPanel()

    image_preview.open_image_preview([image_path], [None], 0, [17])

    assert image_preview._pending_open is None
    assert open_calls == [([image_path], [None], 0, [17])]
    assert len(instances) == 1
    assert instances[0]._image_paths == [image_path.resolve()]
    assert instances[0]._camera_uids == [17]


def test_preview_request_uses_the_current_registered_panel_after_replacement(panel_modules, tmp_path, monkeypatch):
    image_preview, _ = panel_modules
    old_panel = image_preview.ImagePreviewPanel()
    new_panel = image_preview.ImagePreviewPanel()
    monkeypatch.setattr(image_preview.lf.ui, "get_panel_object", lambda _id: new_panel)
    image_path = tmp_path / "replacement.jpg"

    image_preview.open_image_preview([image_path], [None], 0)

    assert new_panel._image_paths == [image_path.resolve()]
    assert old_panel._image_paths == []


def test_image_preview_discards_info_for_previous_image_sets(panel_modules, tmp_path):
    image_preview, _ = panel_modules
    panel = image_preview.ImagePreviewPanel()
    old_path = tmp_path / "old.jpg"
    retained_path = tmp_path / "retained.jpg"
    panel._image_info_cache = {
        str(old_path): (640, 480, 3),
        str(retained_path): (1920, 1080, 3),
    }

    panel.open([retained_path], [None], 0)

    assert panel._image_info_cache == {
        str(retained_path): (1920, 1080, 3),
    }


class _ElementStub:
    def __init__(self):
        self.properties = {}
        self.attributes = {}
        self.client_width = 800
        self.client_height = 600
        self.offset_top = 0
        self.offset_height = 0
        self.id = ""
        self.tag_name = "div"
        self.scroll_top = 0.0

    def parent(self):
        return None

    def set_property(self, name, value):
        self.properties[name] = value

    def remove_property(self, name):
        self.properties.pop(name, None)

    def set_attribute(self, name, value):
        self.attributes[name] = value

    def set_text(self, value):
        self.text = value

    def set_inner_rml(self, value):
        self.inner_rml = value

    def query_selector(self, selector):
        if selector == ".card-body":
            return getattr(self, "body", None)
        return None


class _DocumentStub:
    def __init__(self, elements):
        self._elements = dict(elements)
        if "main-image-a" in elements:
            self._elements.setdefault("main-image-b", _ElementStub())
        self.removed_models = []
        self.attributes = {}

    def has_attribute(self, name):
        return name in self.attributes

    def set_attribute(self, name, value):
        self.attributes[name] = value

    def get_element_by_id(self, element_id):
        return self._elements.get(element_id)

    def query_selector_all(self, _selector):
        return []

    def remove_data_model(self, name):
        self.removed_models.append(name)


class _HandleStub:
    def __init__(self):
        self.request_update_count = 0

    def request_update(self):
        self.request_update_count += 1


def test_image_preview_mask_decorator_escapes_paths(panel_modules, tmp_path):
    image_preview, _ = panel_modules
    panel = image_preview.ImagePreviewPanel()

    image_path = tmp_path / "images" / "scene image.jpg"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"img")
    mask_path = tmp_path / "masks" / "mask overlay 01.png"
    mask_path.parent.mkdir(parents=True)
    mask_path.write_bytes(b"mask")

    panel._image_paths = [image_path]
    panel._mask_paths = [mask_path]
    panel._path_stat_cache = {
        str(image_path): (True, image_path.stat().st_mtime_ns, image_path.stat().st_size),
        str(mask_path): (True, mask_path.stat().st_mtime_ns, mask_path.stat().st_size),
    }
    panel._camera_uids = [7]
    panel._show_overlay = True
    panel._prev_image_index = -1
    panel._doc = _DocumentStub({
        "main-image-a": _ElementStub(),
        "main-image-b": _ElementStub(),
        "mask-overlay": _ElementStub(),
        "no-image-text": _ElementStub(),
        "image-viewport": _ElementStub(),
    })
    panel._get_image_info = lambda _path: (400, 200, 4)

    panel._update_main_image(panel._doc, has_images=True)

    expected_mask = quote(str(mask_path), safe=_RML_PATH_SAFE_CHARS)
    mask_img = panel._doc.get_element_by_id("mask-overlay")
    assert mask_img.properties["decorator"].startswith("image(preview://")
    assert mask_img.properties["decorator"].endswith(f"&path={expected_mask})")
    assert "&rev=" in mask_img.properties["decorator"]


def test_getting_started_panel_escapes_thumbnail_paths(panel_modules, tmp_path):
    _, getting_started = panel_modules
    panel = getting_started.GettingStartedPanel()
    thumb_path = tmp_path / "thumb cache" / "video & thumb(1).jpg"

    body = _ElementStub()
    card = _ElementStub()
    card.body = body

    panel._ready_lock = Lock()
    panel._ready_queue = [("intro", str(thumb_path))]
    panel._thumb_card_map = {"intro": "card-intro"}

    doc = _DocumentStub({"card-intro": card})
    panel.on_update(doc)

    expected_thumb = quote(str(thumb_path), safe=_RML_PATH_SAFE_CHARS)
    assert body.properties["decorator"] == f"image({expected_thumb})"


def test_getting_started_panel_uses_dirty_update_policy(panel_modules):
    _, getting_started = panel_modules
    assert getting_started.GettingStartedPanel.update_policy == "dirty"
    assert getting_started.GettingStartedPanel.update_interval_ms is None


def test_image_preview_uses_dirty_update_policy(panel_modules):
    image_preview, _ = panel_modules
    assert image_preview.ImagePreviewPanel.update_policy == "dirty"


def test_about_panel_is_dirty_driven_without_idle_redraw(panel_modules):
    _image_preview, _getting_started = panel_modules
    about = import_module("lfs_plugins.about_panel")
    source = (
        Path(__file__).parent.parent.parent
        / "src"
        / "python"
        / "lfs_plugins"
        / "about_panel.py"
    ).read_text(encoding="utf-8")

    assert about.AboutPanel.update_policy == "dirty"
    assert "on_update" not in about.AboutPanel.__dict__
    assert "def on_update" not in source
    assert "request_redraw" not in source


def test_image_preview_dirty_request_schedules_update(panel_modules):
    image_preview, _ = panel_modules
    panel = image_preview.ImagePreviewPanel()
    panel._handle = _HandleStub()
    panel._dirty = False

    panel._mark_dirty()

    assert panel._dirty is True
    assert panel._handle.request_update_count == 1


def test_getting_started_panel_requests_update_when_thumbnail_ready(panel_modules):
    _, getting_started = panel_modules
    callbacks = []
    sys.modules["lichtfeld"].ui.schedule_on_ui_thread = callbacks.append

    panel = getting_started.GettingStartedPanel()
    panel._handle = _HandleStub()
    panel._ready_lock = Lock()
    panel._ready_queue = []
    panel._thumb_update_scheduled = False
    panel._mounted = True

    generation = panel._mount_generation
    panel._on_thumb_ready("intro", "/tmp/intro.jpg", generation)
    panel._on_thumb_ready("next", "/tmp/next.jpg", generation)

    assert panel._ready_queue == [
        ("intro", "/tmp/intro.jpg"),
        ("next", "/tmp/next.jpg"),
    ]
    assert len(callbacks) == 1
    assert panel._handle.request_update_count == 0

    callbacks.pop()()

    assert panel._handle.request_update_count == 1
    assert panel._thumb_update_scheduled is False


def test_getting_started_ignores_thumbnail_completion_after_unmount(panel_modules):
    _, getting_started = panel_modules
    callbacks = []
    sys.modules["lichtfeld"].ui.schedule_on_ui_thread = callbacks.append

    panel = getting_started.GettingStartedPanel()
    old_handle = _HandleStub()
    panel._handle = old_handle
    panel._mounted = True
    generation = panel._mount_generation

    panel._on_thumb_ready("intro", "/tmp/intro.jpg", generation)
    assert len(callbacks) == 1

    doc = _DocumentStub({})
    panel.on_unmount(doc)
    panel.on_mount(doc)
    new_handle = _HandleStub()
    panel._handle = new_handle
    callbacks.pop()()
    panel._on_thumb_ready("late", "/tmp/late.jpg", generation)

    assert doc.removed_models == ["getting_started"]
    assert panel._ready_queue == []
    assert panel._thumb_card_map == {}
    assert old_handle.request_update_count == 0
    assert new_handle.request_update_count == 0


def test_getting_started_defaults_to_editing_and_switches_all_tabs(panel_modules):
    _, getting_started = panel_modules
    panel = getting_started.GettingStartedPanel()
    views, events, dirty = {}, {}, []
    model = SimpleNamespace(
        bind_func=lambda name, getter: views.update({name: getter}),
        bind_event=lambda name, callback: events.update({name: callback}),
        get_handle=lambda: SimpleNamespace(dirty=dirty.append),
    )
    panel.on_bind_model(SimpleNamespace(create_data_model=lambda _name: model))
    assert views["show_editing"]()
    tab_fields = {name for name in views if name.startswith("show_")}
    for selected in ("highlights", "training", "datasets", "editing"):
        dirty.clear()
        events[f"show_{selected}"]()
        assert {name for name in tab_fields if views[name]()} == {f"show_{selected}"}
        assert set(dirty) == tab_fields


def test_getting_started_includes_release_055_video_and_translations(panel_modules):
    import json
    import re

    _, getting_started = panel_modules
    project_root = Path(__file__).parent.parent.parent
    rml = (
        project_root / "src" / "visualizer" / "gui" / "rmlui" / "resources" / "getting_started.rml"
    ).read_text(encoding="utf-8")

    match = re.search(
        r'id="card-release-055"[^>]*data-url="([^"]+)"',
        rml,
        re.DOTALL,
    )
    assert match is not None
    assert getting_started._extract_video_id(match.group(1)) == "v_sRyB7LboA"
    assert rml.index('id="card-release-055"') < rml.index('id="card-release-054"')
    assert "@tr:getting_started.video_release_055" in rml

    locales_dir = project_root / "src" / "visualizer" / "gui" / "resources" / "locales"
    locale_files = sorted(locales_dir.glob("*.json"))
    assert len(locale_files) == 10
    for locale_file in locale_files:
        data = json.loads(locale_file.read_text(encoding="utf-8"))
        value = data["getting_started"].get("video_release_055", "")
        assert value.strip(), f"Missing getting_started.video_release_055 in {locale_file.name}"
