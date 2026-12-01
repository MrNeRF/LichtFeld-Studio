# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Asset Manager catalog keeps several rolling backups of library.json."""

import logging
import os
from pathlib import Path

from lfs_plugins import asset_index as asset_index_module
from lfs_plugins.asset_index import CATALOG_BACKUP_COUNT, AssetIndex


def _backups(library_path: Path) -> list[Path]:
    newest = library_path.with_suffix(".json.bak")
    return [newest] + [
        newest.with_name(f"{newest.name}.{index}") for index in range(1, CATALOG_BACKUP_COUNT)
    ]


def _mutate(index: AssetIndex, root: Path, step: int) -> str:
    """Change the catalog through a real mutation and return the text it replaced."""
    previous = index._library_path.read_text(encoding="utf-8")
    folder = root / f"watched-{step}"
    folder.mkdir()
    assert index.add_folder(str(folder)) is not None
    return previous


def test_saves_keep_rotating_catalog_backups(tmp_path: Path):
    library_path = tmp_path / "library.json"
    index = AssetIndex(library_path, tmp_path / "default")
    assert index.load()
    assert index.save()

    replaced = [_mutate(index, tmp_path, step) for step in range(CATALOG_BACKUP_COUNT + 2)]

    backups = _backups(library_path)
    # ".bak" is the catalog the last save replaced; each ".bak.N" is one save older.
    for backup, expected in zip(backups, reversed(replaced)):
        assert backup.read_text(encoding="utf-8") == expected
    beyond = backups[0].with_name(f"{backups[0].name}.{CATALOG_BACKUP_COUNT}")
    assert not beyond.exists()
    assert sorted(path.name for path in tmp_path.glob("library.json.bak*")) == sorted(
        path.name for path in backups
    )


def test_backup_rotation_failure_does_not_block_the_save(tmp_path: Path, monkeypatch, caplog):
    library_path = tmp_path / "library.json"
    index = AssetIndex(library_path, tmp_path / "default")
    assert index.load()
    assert index.save()
    first = _mutate(index, tmp_path, 0)

    real_replace = os.replace

    def failing_rotation(source, target):
        if os.fspath(source).endswith(".bak"):
            raise PermissionError("backup is locked")
        return real_replace(source, target)

    monkeypatch.setattr(asset_index_module.os, "replace", failing_rotation)
    with caplog.at_level(logging.WARNING, logger=asset_index_module.__name__):
        second = _mutate(index, tmp_path, 1)

    assert index.last_error == ""
    assert "watched-1" in library_path.read_text(encoding="utf-8")
    # Rotation failed, so ".bak" is still refreshed in place and nothing older appears.
    assert library_path.with_suffix(".json.bak").read_text(encoding="utf-8") == second
    assert second != first
    assert not _backups(library_path)[1].exists()
    assert "Could not rotate Asset Manager catalog backups" in caplog.text


def test_failed_saves_do_not_churn_backups(tmp_path: Path, monkeypatch):
    library_path = tmp_path / "library.json"
    index = AssetIndex(library_path, tmp_path / "default")
    assert index.load()
    assert index.save()
    for step in range(CATALOG_BACKUP_COUNT + 1):
        _mutate(index, tmp_path, step)
    before = {path.name: path.read_bytes() for path in _backups(library_path)}
    current = library_path.read_bytes()

    def conflict():
        raise ValueError("project identity changed")

    monkeypatch.setattr(index, "_check_write_identities", conflict)
    for _ in range(CATALOG_BACKUP_COUNT + 1):
        assert index.save() is False

    assert library_path.read_bytes() == current
    assert {path.name: path.read_bytes() for path in _backups(library_path)} == before


def test_unchanged_saves_do_not_rotate(tmp_path: Path):
    library_path = tmp_path / "library.json"
    index = AssetIndex(library_path, tmp_path / "default")
    assert index.load()
    for _ in range(CATALOG_BACKUP_COUNT + 2):
        assert index.save()

    assert library_path.with_suffix(".json.bak").read_bytes() == library_path.read_bytes()
    assert not _backups(library_path)[1].exists()


def test_rotation_leaves_migration_backups_alone(tmp_path: Path):
    library_path = tmp_path / "library.json"
    index = AssetIndex(library_path, tmp_path / "default")
    assert index.load()
    assert index.save()
    legacy = tmp_path / "library.json.legacy.bak"
    v5 = tmp_path / "library.json.v5.bak"
    legacy.write_text("legacy", encoding="utf-8")
    v5.write_text("v5", encoding="utf-8")

    for step in range(CATALOG_BACKUP_COUNT + 1):
        _mutate(index, tmp_path, step)

    assert legacy.read_text(encoding="utf-8") == "legacy"
    assert v5.read_text(encoding="utf-8") == "v5"
