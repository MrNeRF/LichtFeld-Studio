# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Linux thumbnailer extracts the preview of the newest valid head."""

import importlib.util
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
THUMBNAILER = ROOT / "resources" / "linux" / "lichtfeld-thumbnailer"
PROJECT = ROOT / "tests" / "data" / "portable-sog.licht"

spec = importlib.util.spec_from_file_location("inspect_licht", ROOT / "tools" / "inspect_licht.py")
inspect_licht = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inspect_licht)

HEAD_SLOTS = inspect_licht.HEAD_SLOTS
HEAD_BYTES = inspect_licht.HEAD_BYTES
OLD_PNG = b"\x89PNG\r\n\x1a\n" + b"old preview"
NEW_PNG = b"\x89PNG\r\n\x1a\n" + b"new preview"
OLD_OFFSET = 65536
NEW_OFFSET = 65536 + 64


def put_head(data, slot, sequence, locator):
    """Copy head A into a slot with another sequence and preview locator."""
    head = bytearray(data[HEAD_SLOTS[0] : HEAD_SLOTS[0] + HEAD_BYTES])
    struct.pack_into("<I", head, 8, slot)
    struct.pack_into("<Q", head, 16, sequence)
    struct.pack_into("<QII", head, 112, *locator)
    struct.pack_into("<I", head, 4092, inspect_licht.crc32c(bytes(head[:4092])))
    data[HEAD_SLOTS[slot] : HEAD_SLOTS[slot] + HEAD_BYTES] = head


@pytest.fixture
def project():
    """A project saved by the application, given an old and a new preview."""
    data = bytearray(PROJECT.read_bytes())
    data[OLD_OFFSET : OLD_OFFSET + len(OLD_PNG)] = OLD_PNG
    data[NEW_OFFSET : NEW_OFFSET + len(NEW_PNG)] = NEW_PNG
    put_head(data, 1, 8, (NEW_OFFSET, len(NEW_PNG), 1))
    put_head(data, 0, 7, (OLD_OFFSET, len(OLD_PNG), 1))
    return data


def run(tmp_path, data):
    source = tmp_path / "my project.licht"
    source.write_bytes(data)
    output = tmp_path / "thumbnail.png"
    result = subprocess.run(
        [sys.executable, str(THUMBNAILER), str(source), str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    return result, output.read_bytes() if output.exists() else None


def test_newest_head_wins(tmp_path, project):
    result, png = run(tmp_path, project)
    assert result.returncode == 0, result.stderr
    assert png == NEW_PNG

    put_head(project, 0, 9, (OLD_OFFSET, len(OLD_PNG), 1))
    result, png = run(tmp_path, project)
    assert result.returncode == 0, result.stderr
    assert png == OLD_PNG


def test_torn_newest_head_falls_back(tmp_path, project):
    project[HEAD_SLOTS[1] + 200] ^= 0xFF
    result, png = run(tmp_path, project)
    assert result.returncode == 0, result.stderr
    assert png == OLD_PNG


@pytest.mark.parametrize(
    "locator",
    [
        (NEW_OFFSET + 1, len(NEW_PNG), 1),
        (NEW_OFFSET, 0, 1),
        (NEW_OFFSET, 16 * 1024 * 1024 + 1, 1),
        (NEW_OFFSET, len(NEW_PNG), 2),
        (1 << 40, len(NEW_PNG), 1),
    ],
)
def test_invalid_locator_is_not_followed(tmp_path, project, locator):
    put_head(project, 1, 8, locator)
    result, png = run(tmp_path, project)
    assert result.returncode == 0, result.stderr
    assert png == OLD_PNG


def test_project_without_preview_writes_nothing(tmp_path):
    result, png = run(tmp_path, PROJECT.read_bytes())
    assert result.returncode == 1
    assert "no preview" in result.stderr
    assert png is None


def test_other_files_write_nothing(tmp_path, project):
    project[NEW_OFFSET] = 0
    for data in (b"", b"not a project", bytes(PROJECT.stat().st_size), project[:5000], project):
        result, png = run(tmp_path, data)
        assert result.returncode == 1
        assert result.stderr.startswith("lichtfeld-thumbnailer: ")
        assert png is None
