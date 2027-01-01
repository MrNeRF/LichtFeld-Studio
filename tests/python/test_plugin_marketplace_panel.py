# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for plugin marketplace feedback rendering."""

from importlib import import_module
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import threading
import time
import sys

import pytest


def _install_lf_stub(monkeypatch):
    state = SimpleNamespace(translations={}, ui_scale=1.0, marketplace_preferences={"view": "list", "git_checkout": False})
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

    def tr(key):
        return state.translations.get(key, key)

    lf_stub = ModuleType("lichtfeld")
    lf_stub.ui = SimpleNamespace(
        PanelSpace=panel_space,
        PanelHeightMode=panel_height_mode,
        PanelOption=panel_option,
        tr=tr,
        get_ui_scale=lambda: state.ui_scale,
        get_marketplace_preferences=lambda: dict(state.marketplace_preferences),
        request_redraw=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "lichtfeld", lf_stub)
    return state


@pytest.fixture
def plugin_marketplace_module(monkeypatch):
    project_root = Path(__file__).parent.parent.parent
    source_python = project_root / "src" / "python"
    if str(source_python) not in sys.path:
        sys.path.insert(0, str(source_python))

    sys.modules.pop("lfs_plugins.marketplace_preferences", None)
    sys.modules.pop("lfs_plugins.plugin_marketplace_panel", None)
    sys.modules.pop("lfs_plugins", None)
    state = _install_lf_stub(monkeypatch)
    module = import_module("lfs_plugins.plugin_marketplace_panel")
    monkeypatch.setattr(
        module,
        "PluginMarketplaceCatalog",
        lambda: SimpleNamespace(
            snapshot=lambda: ([], False, False),
            refresh_async=lambda force=False, **_kwargs: None,
        ),
    )
    return module, state


class _HandleStub:
    def __init__(self):
        self.dirty_fields = []
        self.request_update_count = 0

    def dirty(self, name):
        self.dirty_fields.append(name)

    def request_update(self):
        self.request_update_count += 1


class _ElementStub:
    def __init__(self, client_width=0):
        self.text = ""
        self.classes = {}
        self.attributes = {}
        self.inner_rml = ""
        self.client_width = client_width
        self.set_inner_rml_count = 0
        self.set_text_count = 0
        self.set_attribute_count = 0
        self._parent = None
        self.scroll_top = 0.0
        self.focus_count = 0

    def set_text(self, value):
        self.set_text_count += 1
        self.text = value

    def set_class(self, name, enabled):
        self.classes[name] = enabled

    def set_attribute(self, name, value):
        self.set_attribute_count += 1
        self.attributes[name] = value

    def remove_attribute(self, name):
        self.attributes.pop(name, None)

    def get_attribute(self, name, default=""):
        return self.attributes.get(name, default)

    def has_attribute(self, name):
        return name in self.attributes

    def set_inner_rml(self, value):
        self.set_inner_rml_count += 1
        self.inner_rml = value

    def parent(self):
        return self._parent

    def focus(self):
        self.focus_count += 1

    def is_class_set(self, name):
        return self.classes.get(name, False)


class _EventStub:
    def __init__(self, key=None, target=None):
        self.key = key
        self._target = target
        self.stopped = False

    def get_parameter(self, name, default=""):
        return str(self.key) if name == "key_identifier" and self.key is not None else default

    def target(self):
        return self._target

    def stop_propagation(self):
        self.stopped = True


class _DocStub:
    def __init__(self, elements):
        self._elements = elements

    def get_element_by_id(self, element_id):
        return self._elements.get(element_id)


def test_plugin_marketplace_syncs_feedback_nodes(plugin_marketplace_module):
    module, _state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    doc = _DocStub({
        "feedback-card": _ElementStub(),
        "feedback-card-progress": _ElementStub(),
        "feedback-card-progress-text": _ElementStub(),
        "feedback-card-success": _ElementStub(),
        "feedback-card-error": _ElementStub(),
    })

    panel._sync_feedback_state(
        doc,
        "feedback-card",
        module.CardOpState(
            phase=module.CardOpPhase.IN_PROGRESS,
            message="Installing plugin",
            progress=0.42,
        ),
        "plugin_manager.working",
    )

    assert doc.get_element_by_id("feedback-card").classes["hidden"] is False
    assert doc.get_element_by_id("feedback-card-progress").classes["hidden"] is False
    assert doc.get_element_by_id("feedback-card-progress").attributes["value"] == "0.42"
    assert doc.get_element_by_id("feedback-card-progress-text").text == "Installing plugin"
    assert doc.get_element_by_id("feedback-card-success").classes["hidden"] is True
    assert doc.get_element_by_id("feedback-card-error").classes["hidden"] is True


def test_plugin_marketplace_uses_dirty_update_policy(plugin_marketplace_module):
    module, _state = plugin_marketplace_module
    assert module.PluginMarketplacePanel.update_policy == "dirty"


def test_plugin_marketplace_converts_grid_width_from_pixels_to_dp(plugin_marketplace_module):
    module, state = plugin_marketplace_module
    state.ui_scale = 1.5
    panel = module.PluginMarketplacePanel()
    grid = _ElementStub(client_width=900)
    doc = _DocStub({"card-grid": grid})

    assert panel._grid_viewport_width(doc, grid) == 600


def test_plugin_marketplace_idle_status_does_not_rewrite_dom(
    plugin_marketplace_module,
):
    module, state = plugin_marketplace_module
    state.translations.update({
        "plugin_marketplace.loading": "Loading",
        "plugin_marketplace.view.grid": "Grid view",
        "plugin_marketplace.view.list": "List view",
    })
    panel = module.PluginMarketplacePanel()
    status = _ElementStub()
    doc = _DocStub({
        "catalog-status": status,
        "catalog-status-dot": _ElementStub(),
    })

    panel._update_catalog_status(doc, 0, True, False)
    panel._update_catalog_status(doc, 0, True, False)

    assert status.text == "Loading"
    assert status.set_text_count == 1


def test_plugin_marketplace_requests_update_on_language_generation(plugin_marketplace_module):
    module, _state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    panel._handle = _HandleStub()
    module.RuntimeState.language_generation._fallback = 0

    panel._subscribe_reactive_state()
    module.RuntimeState.language_generation.value = 1

    assert panel._handle.request_update_count == 1

    panel._unsubscribe_reactive_state()


def test_plugin_marketplace_coalesces_catalogue_update_requests(
    plugin_marketplace_module,
    monkeypatch,
):
    module, _state = plugin_marketplace_module
    callbacks = []
    monkeypatch.setattr(
        module.lf.ui,
        "schedule_on_ui_thread",
        callbacks.append,
        raising=False,
    )

    panel = module.PluginMarketplacePanel()
    panel._handle = _HandleStub()

    panel._schedule_model_update()
    panel._schedule_model_update()

    assert len(callbacks) == 1
    assert panel._handle.request_update_count == 0

    callbacks[0]()

    assert panel._handle.request_update_count == 1


def test_plugin_marketplace_cache_ttl_and_retry_backoff(plugin_marketplace_module):
    module, _state = plugin_marketplace_module
    marketplace = __import__("lfs_plugins.marketplace", fromlist=["_CatalogCache"])
    entry = module.MarketplacePluginEntry(
        source_url="https://github.com/owner/repo",
        github_url="https://github.com/owner/repo",
        owner="owner",
        repo="repo",
        name="Sample Plugin",
        description="",
    )

    cached = marketplace._CatalogCache(
        entries=(entry,),
        registry_loaded=True,
        github_enriched=False,
        stored_at=100.0,
    )
    assert marketplace.PluginMarketplaceCatalog._cache_can_serve(cached, 100.0, False)
    assert not marketplace.PluginMarketplaceCatalog._cache_can_serve(
        cached, 100.0, True
    )
    assert not marketplace.PluginMarketplaceCatalog._cache_can_serve(
        cached, 100.0 + marketplace.CATALOG_CACHE_TTL_SEC, False
    )

    failed = marketplace._CatalogCache(
        entries=(entry,),
        registry_loaded=False,
        github_enriched=False,
        stored_at=100.0,
        next_retry_at=130.0,
        failure_count=1,
    )
    assert marketplace.PluginMarketplaceCatalog._cache_can_serve(failed, 129.9, True)
    assert not marketplace.PluginMarketplaceCatalog._cache_can_serve(failed, 130.0, True)


def test_plugin_marketplace_merges_registry_metadata_with_github_enrichment(
    plugin_marketplace_module,
):
    module, _state = plugin_marketplace_module
    marketplace = __import__("lfs_plugins.marketplace", fromlist=["_merge_entries"])
    registry_entry = module.MarketplacePluginEntry(
        source_url="https://github.com/owner/repo",
        github_url="https://github.com/owner/repo",
        owner="owner",
        repo="repo",
        name="Registry Name",
        description="Registry description",
        downloads=12,
        registry_id="community:repo",
        version="1.2.3",
    )
    enriched_entry = module.MarketplacePluginEntry(
        source_url="https://github.com/owner/repo",
        github_url="https://github.com/owner/repo",
        owner="owner",
        repo="repo",
        name="GitHub Name",
        description="GitHub description",
        stars=48,
        language="Python",
        topics=("lichtfeld", "plugin"),
    )

    merged = marketplace._merge_entries([registry_entry], [enriched_entry])

    assert len(merged) == 1
    assert merged[0].registry_id == "community:repo"
    assert merged[0].version == "1.2.3"
    assert merged[0].name == "Registry Name"
    assert merged[0].description == "Registry description"
    assert merged[0].stars == 48
    assert merged[0].language == "Python"
    assert merged[0].topics == ("lichtfeld", "plugin")
    assert merged[0].downloads == 12


def test_plugin_marketplace_rate_limited_enrichment_is_unknown_and_visible(
    plugin_marketplace_module,
    monkeypatch,
):
    module, state = plugin_marketplace_module
    marketplace = __import__("lfs_plugins.marketplace", fromlist=["_resolve_github_entry"])
    monkeypatch.setattr(
        module.lf.ui, "get_current_language", lambda: "en", raising=False
    )

    def rate_limited(_request, *, timeout):
        assert timeout == marketplace.GITHUB_TIMEOUT_SEC
        raise OSError("rate limited")

    monkeypatch.setattr(marketplace, "urlopen", rate_limited)
    entry = marketplace._resolve_github_entry(
        "https://github.com/owner/repo", "owner", "repo"
    )

    assert entry.stars is None
    assert entry.github_enrichment_failed is True

    state.translations["plugin_marketplace.popularity_unavailable"] = (
        "Popularity data unavailable."
    )
    panel = module.PluginMarketplacePanel()
    panel._sort_idx = 0
    known_entry = module.MarketplacePluginEntry(
        source_url="https://github.com/owner/known",
        github_url="https://github.com/owner/known",
        owner="owner",
        repo="known",
        name="Known",
        description="",
        stars=3,
    )
    assert panel._sort_entries([entry, known_entry]) == [known_entry, entry]

    status = _ElementStub()
    panel._update_catalog_status(
        _DocStub({"catalog-status": status}), 1, False, True, [entry]
    )

    assert "Popularity data unavailable." in status.text


def test_plugin_marketplace_enriches_registry_github_urls_with_bounded_resolver(
    plugin_marketplace_module,
    monkeypatch,
):
    module, _state = plugin_marketplace_module
    marketplace = __import__("lfs_plugins.marketplace", fromlist=["_resolve_github_entries"])
    requests = []

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({
                "name": "repo",
                "stargazers_count": 19,
                "language": "Python",
                "topics": ["plugin"],
            }).encode("utf-8")

    def fake_urlopen(request, *, timeout):
        assert timeout == marketplace.GITHUB_TIMEOUT_SEC
        requests.append(request.full_url)
        return _Response()

    monkeypatch.setattr(marketplace, "urlopen", fake_urlopen)
    registry_entry = module.MarketplacePluginEntry(
        source_url="https://github.com/owner/repo",
        github_url="https://github.com/owner/repo",
        owner="owner",
        repo="repo",
        name="Registry Name",
        description="Registry description",
        registry_id="community:repo",
    )

    enriched = marketplace._resolve_github_entries([registry_entry])
    merged = marketplace._merge_entries([registry_entry], enriched)

    assert requests == ["https://api.github.com/repos/owner/repo"]
    assert merged[0].registry_id == "community:repo"
    assert merged[0].stars == 19


def test_plugin_marketplace_lifecycle_callback_invalidates_discovery_cache(
    plugin_marketplace_module,
):
    module, _state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    panel._discover_cache = [object()]

    panel._on_manager_plugin_changed(None)

    assert panel._discover_cache is None


def test_plugin_marketplace_resubscribes_manager_callbacks_after_unmount(
    plugin_marketplace_module,
):
    module, _state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()

    class ManagerStub:
        def __init__(self):
            self.loaded = []
            self.unloaded = []
            self.changed = []

        def on_plugin_loaded(self, callback):
            self.loaded.append(callback)

        def on_plugin_unloaded(self, callback):
            self.unloaded.append(callback)

        def on_plugin_changed(self, callback):
            self.changed.append(callback)

        def remove_plugin_loaded_callback(self, callback):
            self.loaded.remove(callback)

        def remove_plugin_unloaded_callback(self, callback):
            self.unloaded.remove(callback)

        def remove_plugin_changed_callback(self, callback):
            self.changed.remove(callback)

    manager = ManagerStub()
    panel._plugin_manager = manager

    panel._subscribe_manager_callbacks()
    panel._subscribe_manager_callbacks()
    assert [len(manager.loaded), len(manager.unloaded), len(manager.changed)] == [1, 1, 1]

    panel._unsubscribe_manager_callbacks()
    assert [manager.loaded, manager.unloaded, manager.changed] == [[], [], []]

    panel._subscribe_manager_callbacks()
    assert [len(manager.loaded), len(manager.unloaded), len(manager.changed)] == [1, 1, 1]


def test_plugin_marketplace_rediscovers_plugins_when_reopened(plugin_marketplace_module, monkeypatch):
    module, _state = plugin_marketplace_module
    monkeypatch.setattr(module.lf.ui, "get_current_language", lambda: "en", raising=False)
    panel = module.PluginMarketplacePanel()
    for name in ("_subscribe_manager_callbacks", "reload_marketplace_preferences", "_subscribe_reactive_state",
                 "_ensure_loaded", "_request_model_update"):
        setattr(panel, name, lambda *_args: None)
    doc = _DocStub({})
    doc.add_event_listener = lambda *_args: None
    panel._discover_cache = [object()]
    panel._installed_state_dirty = False

    panel.on_mount(doc)

    assert panel._discover_cache is None
    assert panel._installed_state_dirty is True


def test_plugin_marketplace_refresh_is_cached_across_catalog_instances(
    plugin_marketplace_module,
    monkeypatch,
):
    _module, _state = plugin_marketplace_module
    marketplace = __import__(
        "lfs_plugins.marketplace", fromlist=["PluginMarketplaceCatalog"]
    )
    calls = []

    class _ManagerStub:
        @classmethod
        def instance(cls):
            return cls()

        def search(self, _query):
            calls.append("search")
            return []

    manager_module = ModuleType("lfs_plugins.manager")
    manager_module.PluginManager = _ManagerStub
    monkeypatch.setitem(sys.modules, "lfs_plugins.manager", manager_module)
    monkeypatch.setattr(marketplace, "_build_curated_fallback", lambda: [])
    monkeypatch.setattr(marketplace, "_catalog_cache", None)
    monkeypatch.setattr(marketplace._log, "disabled", True)

    class _ImmediateThread:
        def __init__(self, target, daemon=False):
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(marketplace.threading, "Thread", _ImmediateThread)

    first = marketplace.PluginMarketplaceCatalog()
    first.refresh_async()
    second = marketplace.PluginMarketplaceCatalog()
    second.refresh_async()

    assert calls == ["search"]
    assert first.snapshot()[2] is True
    assert second.snapshot()[2] is True


def test_plugin_marketplace_refresh_exception_clears_inflight_and_loading(
    plugin_marketplace_module,
    monkeypatch,
):
    _module, _state = plugin_marketplace_module
    marketplace = __import__(
        "lfs_plugins.marketplace", fromlist=["PluginMarketplaceCatalog"]
    )

    class _ManagerStub:
        @classmethod
        def instance(cls):
            return cls()

        def search(self, _query):
            return []

    manager_module = ModuleType("lfs_plugins.manager")
    manager_module.PluginManager = _ManagerStub
    monkeypatch.setitem(sys.modules, "lfs_plugins.manager", manager_module)
    monkeypatch.setattr(marketplace, "_build_curated_fallback", lambda: [])
    monkeypatch.setattr(marketplace, "_merge_entries", lambda *_args: (_ for _ in ()).throw(
        RuntimeError("worker failed")
    ))
    monkeypatch.setattr(marketplace, "_catalog_cache", None)

    class _ImmediateThread:
        def __init__(self, target, daemon=False):
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(marketplace.threading, "Thread", _ImmediateThread)

    catalog = marketplace.PluginMarketplaceCatalog()
    with pytest.raises(RuntimeError, match="worker failed"):
        catalog.refresh_async()

    assert catalog.snapshot()[1] is False


def test_plugin_marketplace_github_enrichment_is_parallel_and_isolated(
    plugin_marketplace_module,
    monkeypatch,
):
    _module, _state = plugin_marketplace_module
    marketplace = __import__("lfs_plugins.marketplace", fromlist=["_resolve_curated_from_github"])
    urls = tuple(f"https://github.com/owner/repo-{index}" for index in range(6))
    monkeypatch.setattr(marketplace, "CURATED_PLUGIN_URLS", urls)

    lock = threading.Lock()
    active = 0
    maximum_active = 0

    def fetch(owner, repo):
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        try:
            time.sleep(0.03)
            if repo == "repo-2":
                raise OSError("rate limited")
            return {"name": repo, "stargazers_count": 3, "html_url": f"https://github.com/{owner}/{repo}"}
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(marketplace, "_fetch_repo_metadata", fetch)
    entries = marketplace._resolve_curated_from_github()

    assert marketplace.GITHUB_TIMEOUT_SEC == 4
    assert len(entries) == 6
    assert maximum_active > 1
    assert entries[2].name == "repo-2"
    assert entries[0].stars == 3


def test_plugin_marketplace_manual_success_clears_url(plugin_marketplace_module):
    module, _state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    panel._handle = _HandleStub()
    panel._manual_url = "owner/repo"
    panel._card_ops["__manual_url__"] = module.CardOpState(
        phase=module.CardOpPhase.SUCCESS,
        message="Installed",
    )

    doc = _DocStub({
        "manual-feedback": _ElementStub(),
        "manual-feedback-progress": _ElementStub(),
        "manual-feedback-progress-text": _ElementStub(),
        "manual-feedback-success": _ElementStub(),
        "manual-feedback-error": _ElementStub(),
        "btn-install-url": _ElementStub(),
    })

    panel._update_manual_feedback(doc)

    assert doc.get_element_by_id("manual-feedback-success").text == "Installed"
    assert "disabled" not in doc.get_element_by_id("btn-install-url").attributes
    assert panel._manual_url == ""
    assert panel._handle.dirty_fields == ["manual_url"]


def test_plugin_marketplace_confirm_message_sets_plain_text(plugin_marketplace_module):
    module, state = plugin_marketplace_module
    state.translations["plugin_marketplace.confirm_uninstall_message"] = "Remove {name}?"

    panel = module.PluginMarketplacePanel()
    message_el = _ElementStub()
    overlay_el = _ElementStub()
    panel._doc = _DocStub({
        "confirm-message": message_el,
        "confirm-overlay": overlay_el,
    })

    panel._request_uninstall_confirmation("Sample Plugin", "sample-card", None)

    assert panel._pending_uninstall_name == "Sample Plugin"
    assert panel._pending_uninstall_card_id == "sample-card"
    assert message_el.text == "Remove Sample Plugin?"
    assert overlay_el.classes["hidden"] is False


def test_plugin_marketplace_confirm_is_keyboard_and_click_modal(plugin_marketplace_module):
    module, state = plugin_marketplace_module
    state.translations["plugin_marketplace.confirm_uninstall_message"] = "Remove {name}?"
    panel = module.PluginMarketplacePanel()
    overlay = _ElementStub()
    dialog = _ElementStub()
    message = _ElementStub()
    panel._doc = _DocStub({
        "confirm-overlay": overlay,
        "confirm-dialog": dialog,
        "confirm-message": message,
    })

    panel._request_uninstall_confirmation("Sample Plugin", "sample-card", None)
    enter = _EventStub(module.KI_RETURN)
    panel._on_keydown(enter)
    assert enter.stopped
    assert panel._confirm_is_open
    assert panel._pending_uninstall_name == "Sample Plugin"

    outside = _EventStub(target=overlay)
    panel._on_confirm_overlay_click(outside)
    assert outside.stopped
    assert not panel._confirm_is_open
    assert overlay.classes["hidden"] is True

    panel._request_uninstall_confirmation("Sample Plugin", "sample-card", None)
    escape = _EventStub(module.KI_ESCAPE)
    panel._on_keydown(escape)
    assert escape.stopped
    assert not panel._confirm_is_open


def test_plugin_marketplace_full_grid_rebuild_preserves_panel_chrome(plugin_marketplace_module):
    module, _state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    panel._manual_url = "owner/repo"
    panel._manual_url_focused = True
    main = _ElementStub()
    main.scroll_top = 240.0
    manual = _ElementStub()
    manual.attributes["value"] = "owner/repo"
    overlay = _ElementStub()
    overlay.classes["hidden"] = False
    grid = _ElementStub()
    doc = _DocStub({
        "main-area": main,
        "manual-url-input": manual,
        "confirm-overlay": overlay,
        "card-grid": grid,
    })
    panel._render_entry_layout(doc, [{"card_id": "sample-card"}], force=True)

    assert main.scroll_top == 240.0
    assert panel._manual_url == "owner/repo"
    assert manual.focus_count == 1
    assert overlay.classes["hidden"] is False


def test_plugin_marketplace_grid_rebuild_restores_scroll_after_layout(
    plugin_marketplace_module,
):
    module, _state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    main = _ElementStub()
    main.scroll_top = 843.0
    main.scroll_height = 2400.0
    main.client_height = 500.0

    class _ReflowGrid(_ElementStub):
        def set_inner_rml(self, value):
            super().set_inner_rml(value)
            # Simulate RML clamping against the not-yet-final grid height.
            main.scroll_top = 523.0

    doc = _DocStub({"main-area": main, "card-grid": _ReflowGrid()})
    panel._render_entry_layout(doc, [{"card_id": "sample-card"}], force=True)

    assert main.scroll_top == 523.0
    panel._restore_pending_scroll(doc)
    assert main.scroll_top == 843.0


def test_plugin_marketplace_keeps_git_preference_out_of_both_views(plugin_marketplace_module):
    module, state = plugin_marketplace_module
    state.translations["plugin_marketplace.install_as_git_checkout"] = "Install as git checkout"

    panel = module.PluginMarketplacePanel()
    panel._git_available = True

    record = {
        "card_id": "sample-card",
        "name": "Sample Plugin",
        "show_install": True,
        "is_installed": False,
    }

    for markup in (panel._build_card_markup(record), panel._build_list_markup(record)):
        assert 'data-action="git-checkout"' not in markup
        assert "Install as git checkout" not in markup


def test_plugin_marketplace_install_uses_git_transport_when_selected(plugin_marketplace_module):
    module, state = plugin_marketplace_module
    state.marketplace_preferences["git_checkout"] = True
    panel = module.PluginMarketplacePanel()
    panel._git_available = True
    panel._run_async = lambda _card_id, operation, _success, _error: operation(lambda _msg: None)

    calls = {}

    class _ManagerStub:
        def install(self, url, on_progress=None, transport="archive"):
            calls["url"] = url
            calls["transport"] = transport
            return "sample_plugin"

        def get_state(self, name):
            assert name == "sample_plugin"
            return module.PluginState.ACTIVE

        def get_error(self, _name):
            return ""

    entry = module.MarketplacePluginEntry(
        source_url="https://github.com/owner/repo",
        github_url="https://github.com/owner/repo",
        owner="owner",
        repo="repo",
        name="Sample Plugin",
        description="",
    )

    panel._install_plugin_from_marketplace(_ManagerStub(), entry, "sample-card")

    assert calls["url"] == "https://github.com/owner/repo"
    assert calls["transport"] == "git"


def test_plugin_marketplace_refresh_updates_available_actions(plugin_marketplace_module):
    module, _state = plugin_marketplace_module

    panel = module.PluginMarketplacePanel()
    panel._git_available = True
    panel._view_mode = "list"
    entry = module.MarketplacePluginEntry(
        source_url="https://github.com/owner/repo",
        github_url="https://github.com/owner/repo",
        owner="owner",
        repo="repo",
        name="Sample Plugin",
        description="",
    )
    panel._cached_entries = [entry]
    panel._cached_card_ids = ["sample-card"]
    panel._cached_card_records = [{
        "card_id": "sample-card",
        "show_install": True,
    }]
    card = _ElementStub()
    card.inner_rml = panel._build_list_markup(panel._cached_card_records[0])
    doc = _DocStub({"card-sample-card": card})

    class _ManagerStub:
        def discover(self):
            return []

    panel._card_ops["sample-card"] = module.CardOpState(
        phase=module.CardOpPhase.IN_PROGRESS,
    )
    panel._refresh_card_record(doc, "sample-card", _ManagerStub())

    assert 'data-action="install"' not in card.inner_rml


def test_plugin_marketplace_applies_saved_layout_changes(plugin_marketplace_module):
    module, state = plugin_marketplace_module
    state.marketplace_preferences["view"] = "card"
    panel = module.PluginMarketplacePanel()
    assert panel._view_mode == "card"
    panel._entries_dirty = False
    state.marketplace_preferences["view"] = "list"
    panel.reload_marketplace_preferences()
    assert panel._view_mode == "list"
    assert panel._entries_dirty is True


def test_plugin_marketplace_git_preference_falls_back_without_git(plugin_marketplace_module):
    module, state = plugin_marketplace_module
    state.marketplace_preferences["git_checkout"] = True
    panel = module.PluginMarketplacePanel()
    panel._git_available = False
    assert panel._selected_install_transport() == "archive"


def test_plugin_marketplace_renders_list_markup(plugin_marketplace_module):
    module, state = plugin_marketplace_module
    state.translations["plugin_marketplace.local_install"] = "Local Installation"

    panel = module.PluginMarketplacePanel()
    markup = panel._build_list_markup({
        "card_id": "sample-card",
        "name": "Sample Plugin",
        "description": "Plugin description",
        "has_error": False,
        "has_version": True,
        "version_label": "v1.0.0",
        "has_repo": True,
        "repo_label": "owner/repo",
        "has_metrics": True,
        "metrics_text": "Stars: 10",
        "has_tags": True,
        "tags_text": "Utility",
        "is_local": True,
        "is_installed": True,
        "status_text": "Status: active",
        "summary_status_text": "Status: active",
        "status_class": "status-success",
        "plugin_name": "sample_plugin",
        "show_install": False,
        "show_load": False,
        "show_unload": True,
        "show_reload": True,
        "show_update": False,
        "show_uninstall": True,
        "show_startup": True,
        "startup_checked": True,
    })

    assert 'class="plugin-list-row"' in markup
    assert 'data-action="toggle-expand"' in markup
    assert 'plugin-list-toggle' not in markup
    assert 'type="checkbox"' in markup
    assert 'data-action="startup"' in markup
    assert 'checked="checked"' in markup
    assert 'class="plugin-list-option-row"' in markup
    assert 'class="plugin-list-option-label' in markup
    assert 'data-action="unload"' in markup
    assert 'class="plugin-list-detail-meta"' in markup
    assert 'data-action="unload"' in markup
    assert 'data-action="reload"' in markup
    assert "Local Installation" in markup


def test_plugin_marketplace_collapsed_list_row_marks_details_hidden(plugin_marketplace_module):
    module, _state = plugin_marketplace_module

    panel = module.PluginMarketplacePanel()
    markup = panel._build_list_markup({
        "card_id": "sample-card",
        "name": "Sample Plugin",
        "description": "Plugin description",
        "has_error": False,
        "has_version": False,
        "has_repo": False,
        "has_metrics": False,
        "has_tags": False,
        "is_local": False,
        "summary_status_text": "",
        "status_class": "status-muted",
        "show_install": True,
        "show_load": False,
        "show_unload": False,
        "show_reload": False,
        "show_update": False,
        "show_uninstall": False,
        "show_startup": False,
    })

    assert 'class="plugin-list-details hidden"' in markup
    assert '>▶<' in markup


def test_plugin_marketplace_unload_failure_sets_dismissable_error(plugin_marketplace_module):
    module, state = plugin_marketplace_module
    state.translations["plugin_manager.status.unload_failed"] = "Unload failed"

    panel = module.PluginMarketplacePanel()

    class _ManagerStub:
        def get_state(self, name):
            assert name == "sample_plugin"
            return module.PluginState.ACTIVE

        def unload(self, name):
            assert name == "sample_plugin"
            return False

    panel._unload_plugin(_ManagerStub(), "sample_plugin", "sample-card")

    op_state = panel._card_ops["sample-card"]
    assert op_state.phase == module.CardOpPhase.ERROR
    assert op_state.message == "Unload failed"
    assert op_state.finished_at > 0.0


def test_plugin_marketplace_error_state_auto_dismisses_and_collapses_row(
    plugin_marketplace_module,
    monkeypatch,
):
    module, _state = plugin_marketplace_module

    panel = module.PluginMarketplacePanel()
    panel._card_ops["sample-card"] = module.CardOpState(
        phase=module.CardOpPhase.ERROR,
        message="Unload failed",
        finished_at=10.0,
    )

    monkeypatch.setattr(
        module.time,
        "monotonic",
        lambda: 10.0 + module.ERROR_DISMISS_SEC + 0.1,
    )

    current_state = panel._get_card_state("sample-card")

    assert current_state.phase == module.CardOpPhase.IDLE
    assert current_state.message == ""
    assert panel._is_list_row_expanded("sample-card") is False


def test_plugin_marketplace_auto_expanded_row_can_be_collapsed_and_reopened(
    plugin_marketplace_module,
    monkeypatch,
):
    module, _state = plugin_marketplace_module

    panel = module.PluginMarketplacePanel()
    panel._card_ops["sample-card"] = module.CardOpState(
        phase=module.CardOpPhase.ERROR,
        message="Unload failed",
        finished_at=10.0,
    )
    monkeypatch.setattr(module.time, "monotonic", lambda: 10.0)

    assert panel._is_list_row_expanded("sample-card") is True

    panel._set_list_row_expanded("sample-card", False, rerender=False)
    assert panel._is_list_row_expanded("sample-card") is False

    panel._set_list_row_expanded("sample-card", True, rerender=False)
    assert panel._is_list_row_expanded("sample-card") is True


def test_plugin_marketplace_resources_use_unified_window_language(plugin_marketplace_module):
    root = Path(__file__).parent.parent.parent
    resources = root / "src" / "visualizer" / "gui" / "rmlui" / "resources"
    rml = (resources / "plugin_marketplace.rml").read_text(encoding="utf-8")
    rcss = (resources / "plugin_marketplace.rcss").read_text(encoding="utf-8")
    theme_rcss = (resources / "plugin_marketplace.theme.rcss").read_text(encoding="utf-8")
    source = (root / "src" / "python" / "lfs_plugins" / "plugin_marketplace_panel.py").read_text(
        encoding="utf-8"
    )

    assert '<body template="floating-window"' in rml
    assert 'class="mp-intro"' in rml
    assert 'class="mp-manual-section"' in rml
    assert 'class="mp-empty-state hidden"' in rml
    assert "mp-warning-text" not in source
    assert source.count("mp-warning-note") == 2
    assert ".mp-controls {" in rcss
    assert ".mp-manual-section {" in rcss
    assert ".plugin-card {" in rcss
    assert ".plugin-list-summary {" in rcss
    assert ".confirm-dialog {" in rcss
    assert ".mp-intro > .mp-warning-note {" in rcss
    assert "#formats-content.section-content {" in rcss
    assert ".card-grid.hidden," in rcss
    assert ".mp-intro > .mp-warning-note {" in theme_rcss
    assert "background-color: @{surface};" in theme_rcss
    assert "border-color: @{primary};" in theme_rcss


@pytest.mark.parametrize("git_checkout,git_available,expected", [
    (False, True, "archive"), (True, True, "git"), (True, False, "archive"),
])
def test_manual_url_install_uses_marketplace_preference(
    plugin_marketplace_module, git_checkout, git_available, expected,
):
    module, state = plugin_marketplace_module
    state.marketplace_preferences["git_checkout"] = git_checkout
    panel = module.PluginMarketplacePanel()
    panel._git_available = git_available
    panel._run_async = lambda _id, operation, *_args: operation(lambda _msg: None)
    calls = []
    manager = SimpleNamespace(
        install=lambda url, **kwargs: calls.append((url, kwargs["transport"])) or "sample_plugin",
        get_state=lambda _name: module.PluginState.ACTIVE,
    )
    panel._install_plugin_from_url(manager, "owner/repo", "manual")
    assert calls == [("owner/repo", expected)]


@pytest.mark.parametrize("stars,expected", [(0, "0"), (37, "37"), (None, "—")])
def test_marketplace_star_badges_preserve_zero_and_unknown_counts(
    plugin_marketplace_module, stars, expected,
):
    from xml.etree import ElementTree

    module, _state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    record = {
        "card_id": "sample", "name": "Sample", "github_url": "https://github.com/owner/repo",
        "stars": stars,
    }
    for markup in (panel._build_card_markup(record), panel._build_list_markup(record)):
        root = ElementTree.fromstring(markup)
        count = next(el for el in root.iter("span") if el.attrib.get("class") == "mp-star-count")
        assert count.text == expected
        icon = next(el for el in root.iter("span") if el.attrib.get("class") == "mp-star-icon")
        assert icon.text == "★"
    record["github_url"] = ""
    assert panel._build_star_count_markup(record) == ""


@pytest.mark.parametrize("sort_idx", [0, 1, 2, 3])
def test_marketplace_only_loads_star_metadata_for_popularity_sort(plugin_marketplace_module, sort_idx):
    module, _state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    calls = []
    panel._catalog.refresh_async = lambda **kwargs: calls.append(kwargs)
    panel._sort_idx = sort_idx
    panel._ensure_loaded()
    assert calls == [{"require_github_enrichment": sort_idx in (0, 1)}]


def test_marketplace_refresh_preserves_unchanged_card_dom(plugin_marketplace_module):
    module, _state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    panel._cached_entries = ["same", "changed"]
    panel._cached_card_ids = ["same", "changed"]
    panel._cached_card_records = [
        {"card_id": "same", "name": "Same"},
        {"card_id": "changed", "name": "Old"},
    ]
    panel._build_card_record = lambda entry, *_args: {
        "card_id": entry, "name": "Same" if entry == "same" else "New",
    }
    same, changed = _ElementStub(), _ElementStub()
    doc = _DocStub({"card-same": same, "card-changed": changed})
    manager = SimpleNamespace(discover=lambda: [])
    panel._refresh_all_card_records(doc, manager)
    assert same.set_inner_rml_count == 0
    assert changed.set_inner_rml_count == 1
    assert "New" in changed.inner_rml
    panel._refresh_all_card_records(doc, manager)
    panel._refresh_card_record(doc, "changed", manager)
    assert same.set_inner_rml_count == 0
    assert changed.set_inner_rml_count == 1


@pytest.mark.parametrize("bulk_refresh", [False, True])
@pytest.mark.parametrize("explicit_expansion", [False, True])
def test_equal_list_record_syncs_expansion_when_error_expires(
    plugin_marketplace_module, monkeypatch, bulk_refresh, explicit_expansion,
):
    module, _state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    panel._view_mode = "list"
    card_id = "sample-card"
    entry = module.MarketplacePluginEntry(
        source_url="https://github.com/owner/repo", github_url="https://github.com/owner/repo",
        owner="owner", repo="repo", name="Sample", description="Description",
    )
    manager = SimpleNamespace(discover=lambda: [])
    panel._card_ops[card_id] = module.CardOpState(
        phase=module.CardOpPhase.ERROR, message="Failed", finished_at=10.0,
    )
    monkeypatch.setattr(module.time, "monotonic", lambda: 10.0)
    if explicit_expansion:
        panel._set_list_row_expanded(card_id, False, rerender=False)
        panel._set_list_row_expanded(card_id, True, rerender=False)
    record = panel._build_card_record(entry, card_id, manager, {}, {}, set())
    panel._cached_entries = [entry]
    panel._cached_card_ids = [card_id]
    panel._cached_card_records = [record]
    card, details, disclosure = _ElementStub(), _ElementStub(), _ElementStub()
    card.set_inner_rml(panel._build_list_inner_markup(record))
    assert 'class="plugin-list-details hidden"' not in card.inner_rml
    details.set_class("hidden", False)
    disclosure.set_text("▼")
    doc = _DocStub({
        f"card-{card_id}": card, f"details-{card_id}": details,
        f"disclosure-{card_id}": disclosure,
    })
    panel._doc = doc
    monkeypatch.setattr(module.time, "monotonic", lambda: 10.0 + module.ERROR_DISMISS_SEC + 0.1)
    if bulk_refresh:
        panel._refresh_all_card_records(doc, manager)
    else:
        panel._refresh_card_record(doc, card_id, manager)
    assert panel._cached_card_records == [record]
    assert panel._is_list_row_expanded(card_id) is explicit_expansion
    assert details.is_class_set("hidden") is not explicit_expansion
    assert disclosure.text == ("▼" if explicit_expansion else "▶")
    assert card.set_inner_rml_count == 1
    panel._toggle_list_row(card_id)
    assert panel._is_list_row_expanded(card_id) is not explicit_expansion
    assert ('class="plugin-list-details hidden"' in card.inner_rml) is explicit_expansion
    panel._toggle_list_row(card_id)
    assert panel._is_list_row_expanded(card_id) is explicit_expansion
    assert ('class="plugin-list-details hidden"' in card.inner_rml) is not explicit_expansion


def test_default_marketplace_opens_and_cache_expiry_do_not_fetch_github_metadata(plugin_marketplace_module, monkeypatch):
    module, _ = plugin_marketplace_module
    marketplace = import_module("lfs_plugins.marketplace")
    now = [0.0]
    lookups = []
    registry_calls = []
    manager_module = ModuleType("lfs_plugins.manager")
    manager_module.PluginManager = SimpleNamespace(instance=lambda: SimpleNamespace(
        search=lambda _: registry_calls.append(now[0]) or []))
    monkeypatch.setitem(sys.modules, "lfs_plugins.manager", manager_module)
    monkeypatch.setattr(marketplace, "_catalog_cache", None)
    monkeypatch.setattr(marketplace.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(marketplace, "_resolve_github_entries", lambda entries: lookups.extend(entries) or entries)

    class ImmediateThread:
        def __init__(self, target, **kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(marketplace.threading, "Thread", ImmediateThread)
    for timestamp in (0.0, 1.0, marketplace.CATALOG_CACHE_TTL_SEC + 1.0):
        now[0] = timestamp
        panel = module.PluginMarketplacePanel()
        panel._catalog = marketplace.PluginMarketplaceCatalog()
        panel._ensure_loaded()
        assert panel._catalog.snapshot()[0]
        assert panel._catalog.snapshot()[2]
    assert len(registry_calls) == 2
    assert lookups == []


def test_panel_layout_buttons_save_preferences_and_follow_external_changes(plugin_marketplace_module, monkeypatch):
    from unittest.mock import MagicMock

    module, state = plugin_marketplace_module
    writes = []

    def set_view(value):
        writes.append(value)
        state.marketplace_preferences["view"] = value

    monkeypatch.setattr(module.lf.ui, "set_marketplace_view", set_view, raising=False)
    panel = module.PluginMarketplacePanel()
    functions, events = {}, {}
    model = MagicMock()
    model.bind_func.side_effect = functions.__setitem__
    model.bind_event.side_effect = events.__setitem__
    panel.on_bind_model(SimpleNamespace(create_data_model=lambda _: model))
    for event, expected in (("view_cards", "card"), ("view_list", "list")):
        events[event](None, None, None)
        assert panel._view_mode == expected
        assert state.marketplace_preferences["view"] == expected
        assert functions["view_is_card"]() == (expected == "card")
        assert functions["view_is_list"]() == (expected == "list")
    assert writes == ["card", "list"]
    state.marketplace_preferences["view"] = "card"
    panel.reload_marketplace_preferences()
    assert functions["view_is_card"]()
    assert writes == ["card", "list"]


@pytest.mark.parametrize("label,expected", [("SpaceMouse", "SpaceMouse"), ("", "spacemouse")])
def test_local_card_display_name_preserves_plugin_id(plugin_marketplace_module, tmp_path, label, expected):
    module, _ = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    panel._discover_cache = [SimpleNamespace(name="spacemouse", display_name=label, description="Device")]
    entry = module.MarketplacePluginEntry(
        source_url=str(tmp_path / "spacemouse"), github_url="", owner="", repo="spacemouse",
        name="spacemouse", description="Device",
    )
    mgr = SimpleNamespace(get_state=lambda _: module.PluginState.ACTIVE, is_restart_required=lambda _: False)
    record = panel._build_card_record(entry, "local", mgr, {"spacemouse": "spacemouse"}, {}, {"spacemouse"})
    assert record["name"] == expected
    assert record["plugin_name"] == "spacemouse"


def test_unreadable_settings_warn_in_both_layouts_and_recover(plugin_marketplace_module, tmp_path, monkeypatch):
    from lfs_plugins.settings import SettingsManager

    monkeypatch.setenv("LFS_RESOLVED_PLUGIN_DIR", str(tmp_path))
    monkeypatch.setattr(SettingsManager, "_instance", None)
    module, state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    state.translations["plugin_marketplace.settings_unreadable"] = "Read access <denied>"
    entry = module.MarketplacePluginEntry(
        source_url="", github_url="", owner="", repo="", name="sample", description="Desc")
    mgr = SimpleNamespace(is_restart_required=lambda name: False, get_state=lambda name: module.PluginState.UNLOADED)
    path = tmp_path / "sample" / "settings.json"
    path.parent.mkdir()
    path.write_text('{"load_on_startup":true}')

    def denied(*args, **kwargs):
        raise PermissionError("access denied")

    with monkeypatch.context() as blocked:
        blocked.setattr(Path, "read_text", denied)
        record = panel._build_card_record(entry, "sample", mgr, {"sample": "sample"}, {}, {"sample"})
        for markup in (panel._build_list_markup(record), panel._build_card_markup(record)):
            assert "Read access &lt;denied&gt;" in markup
            assert "status-warning" in markup
            assert 'data-action="startup"' not in markup
    from lfs_plugins import settings
    now = settings.monotonic() + 3
    monkeypatch.setattr(settings, "monotonic", lambda: now)
    record = panel._build_card_record(entry, "sample", mgr, {"sample": "sample"}, {}, {"sample"})
    assert record["show_startup"] and record["startup_checked"]


def test_build_card_record_uses_status_restart_required_translation(plugin_marketplace_module):
    module, state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    state.translations["plugin_manager.status"] = "Status"
    state.translations["plugin_manager.status_restart_required"] = "restart required (translated)"

    entry = module.MarketplacePluginEntry(
        source_url="",
        github_url="",
        owner="owner",
        repo="repo",
        name="test_plugin",
        description="Desc",
    )

    mock_mgr = SimpleNamespace(
        is_restart_required=lambda name: True,
        get_state=lambda name: module.PluginState.ACTIVE,
    )

    record = panel._build_card_record(
        entry=entry,
        card_id="test_card",
        mgr=mock_mgr,
        installed_lookup={"test_plugin": "test_plugin"},
        installed_versions={},
        installed_names={"test_plugin"},
    )
    assert record["status_text"] == "Status: restart required (translated)"
    assert record["status_class"] == "status-warning"


def test_marketplace_explains_interrupted_startup_and_allows_retry(plugin_marketplace_module):
    module, state = plugin_marketplace_module
    panel = module.PluginMarketplacePanel()
    state.translations["startup.plugin_interrupted"] = "Retry {} manually"
    entry = module.MarketplacePluginEntry(
        source_url="", github_url="", owner="", repo="", name="sample", description="Desc")
    manager = SimpleNamespace(is_restart_required=lambda name: False, get_state=lambda name: module.PluginState.DISABLED)
    record = panel._build_card_record(entry, "sample", manager, {"sample": "sample"}, {}, {"sample"})
    for markup in (panel._build_list_markup(record), panel._build_card_markup(record)):
        assert "Retry sample manually" in markup and "status-warning" in markup
        assert 'data-action="load"' in markup

