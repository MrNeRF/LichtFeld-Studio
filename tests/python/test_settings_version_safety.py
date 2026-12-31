# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generated settings records from older, newer, and damaged writers."""

import json
import os

import pytest


@pytest.mark.parametrize('version,upload_format,expected', [
    (999, 'sog', 'sog'), (1000, 'ssog', 'ssog'), (1000, 'new-format', 'auto')])
def test_gallery_future_preferences_keep_version_and_fields(tmp_path, version, upload_format, expected):
    from lfs_plugins.gallery_preferences import read_preferences, set_preference
    path = tmp_path / 'preferences.json'
    original = dict(version=version, uploadFormat=upload_format,
                    posterCacheMiB=64, futureFeature={'enabled': True})
    path.write_text(json.dumps(original))
    assert read_preferences(tmp_path)['uploadFormat'] == expected
    set_preference('posterCacheMiB', 128, tmp_path)
    assert json.loads(path.read_text()) == dict(original, posterCacheMiB=128)

@pytest.mark.parametrize('contents', ['{"version":', '{"version":"future","posterCacheMiB":64}'])
def test_gallery_damaged_file_is_backed_up_before_write(tmp_path, monkeypatch, contents):
    from lfs_plugins.gallery_preferences import set_preference
    monkeypatch.setenv('LFS_RESOLVED_DATA_DIR', str(tmp_path / 'data'))
    path = tmp_path / 'preferences.json'
    path.write_text(contents)
    set_preference('posterCacheMiB', 128, tmp_path)
    backup = next((tmp_path / 'data' / 'backups').glob(
        'reset-corrupt-gallery-preferences-*/preferences.json'))
    assert backup.read_text() == contents
    assert json.loads(path.read_text())['posterCacheMiB'] == 128


@pytest.mark.parametrize('contents', ['null', '42', '{"enabled":'])
def test_settings_invalid_file_defaults_and_backs_up_before_write(tmp_path, contents, monkeypatch):
    from lfs_plugins.settings import PluginSettings
    monkeypatch.setenv('LFS_RESOLVED_DATA_DIR', str(tmp_path / 'data'))
    settings_root = tmp_path / 'plugins'
    path = settings_root / 'settings_plugin' / 'settings.json'
    path.parent.mkdir(parents=True)
    path.write_text(contents)
    settings = PluginSettings('settings_plugin', settings_root)
    assert settings.get('enabled', False) is False
    settings.set('new_option', 9)
    assert json.loads(path.read_text()) == {'new_option': 9}
    backups = list((tmp_path / 'data' / 'backups').glob(
        'reset-corrupt-plugin-settings-*/settings.json'))
    assert len(backups) == 1
    assert backups[0].read_text() == contents


@pytest.mark.skipif(os.name != "nt", reason="Windows file permissions")
def test_settings_replacement_keeps_explicit_permissions(tmp_path):
    import subprocess
    from lfs_plugins.persisted_settings import write_object

    path = tmp_path / "settings.json"
    write_object(path, {"version": 1})
    inherited = subprocess.check_output(["icacls", path])
    # Add an explicit ACE for SYSTEM to distinguish replacement from a new
    # temporary file that only inherits the parent directory's permissions.
    subprocess.check_output(["icacls", path, "/grant", "*S-1-5-18:R"])
    original = subprocess.check_output(["icacls", path])
    assert original != inherited
    write_object(path, {"version": 2})
    assert json.loads(path.read_text()) == {"version": 2}
    assert subprocess.check_output(["icacls", path]) == original


def test_denied_reads_are_bounded_and_recover(tmp_path, monkeypatch):
    from lfs_plugins.settings import PluginSettings
    from lfs_plugins import settings as module

    settings = PluginSettings("sample", tmp_path)
    calls = 0

    def denied(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise PermissionError("access denied")

    with monkeypatch.context() as blocked:
        blocked.setattr(type(tmp_path), "read_text", denied)
        for _ in range(60):
            assert settings.get("key") is None
            assert "key" not in settings
            assert settings.all() == {}
        assert calls == 1
        assert settings.read_failed
    path = tmp_path / "sample" / "settings.json"
    path.parent.mkdir()
    path.write_text('{"key":42}')
    now = module.monotonic() + 3
    monkeypatch.setattr(module, "monotonic", lambda: now)
    assert settings.get("key") == 42
    assert not settings.read_failed


def test_write_failure_keeps_session_edits_and_retries_merge(tmp_path, monkeypatch):
    from lfs_plugins.settings import PluginSettings
    from lfs_plugins import settings as module

    settings = PluginSettings("sample", tmp_path)
    settings.update({"key": 1, "old": True})

    def locked(*args, **kwargs):
        raise PermissionError("read-only")

    with monkeypatch.context() as blocked:
        blocked.setattr(module, "write_object", locked)
        settings.set("key", 2)
        assert settings.get("key") == 2
        assert settings.delete("old")
        assert not settings.read_failed
    other = PluginSettings("sample", tmp_path)
    assert other.all() == {"key": 1, "old": True}
    other.set("external", 3)
    settings.set("new", True)
    assert PluginSettings("sample", tmp_path).all() == {"key": 2, "external": 3, "new": True}


@pytest.mark.parametrize("cached", [False, True])
def test_unreadable_plugin_settings_are_not_backed_up_or_replaced(tmp_path, monkeypatch, cached):
    from lfs_plugins.settings import PluginSettings
    from lfs_plugins import persisted_settings

    monkeypatch.setenv("LFS_RESOLVED_DATA_DIR", str(tmp_path / "data"))
    settings = PluginSettings("sample", tmp_path)
    path = tmp_path / "sample" / "settings.json"
    path.parent.mkdir()
    original = '{"load_on_startup":true,"other":42}'
    path.write_text(original)
    if cached:
        assert settings.get("load_on_startup", False)

    def denied(*args, **kwargs):
        raise PermissionError("access denied")

    with monkeypatch.context() as blocked:
        blocked.setattr(type(path), "read_text", denied)
        _, damaged = persisted_settings.load_object(path)
        assert not damaged
        with pytest.raises(OSError):
            persisted_settings.write_object(path, {}, damaged=damaged)
        if cached:
            assert not settings.delete("other")
        settings.set("load_on_startup", False)
        settings.update({"pending": True})
        assert settings.get("pending") is None
        settings.clear()
        assert not settings.get("load_on_startup", False)
    assert path.read_text() == original
    assert not (tmp_path / "data" / "backups").exists()
    from lfs_plugins import settings as module
    now = module.monotonic() + 3
    monkeypatch.setattr(module, "monotonic", lambda: now)
    assert settings.get("load_on_startup", False)
    settings.set("new", 1)
    assert json.loads(path.read_text()) == dict(json.loads(original), new=1)


def test_unreadable_gallery_preferences_are_not_overwritten(tmp_path, monkeypatch):
    from lfs_plugins.gallery_preferences import set_preference

    path = tmp_path / "preferences.json"
    path.write_text('{"future":42}')
    with monkeypatch.context() as blocked:
        def denied(*args, **kwargs):
            raise PermissionError("access denied")
        blocked.setattr(type(path), "read_text", denied)
        with pytest.raises(OSError):
            set_preference("posterCacheMiB", 128, tmp_path)
    assert path.read_text() == '{"future":42}'


def test_plugin_settings_preserve_future_fields_from_both_writers(tmp_path):
    from lfs_plugins.settings import PluginSettings
    path = tmp_path / 'settings_plugin' / 'settings.json'
    path.parent.mkdir()
    path.write_text(json.dumps({'version': 999, 'shortcut': 'S', 'enabled': 'yes', 'count': None,
                                'future_feature': {'enabled': True}}))
    settings = PluginSettings('settings_plugin', tmp_path)
    assert settings.get('shortcut', '') == 'S'
    assert settings.get('enabled', False) is False
    assert settings.get('count', 5) == 5
    path.write_text(json.dumps({'version': 1000, 'shortcut': 'S', 'new_field': 8,
                                'enabled': 'yes', 'count': None,
                                'future_feature': {'enabled': True}}))
    settings.set('shortcut', 'A')
    assert json.loads(path.read_text()) == {'version': 1000, 'shortcut': 'A', 'new_field': 8,
                                           'enabled': 'yes', 'count': None,
                                           'future_feature': {'enabled': True}}
