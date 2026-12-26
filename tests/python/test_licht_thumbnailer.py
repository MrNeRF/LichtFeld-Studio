# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Linux thumbnailer extracts the preview of the newest valid head."""

import importlib.util
import struct
import subprocess
import sys
import zlib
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
PROJECT_BYTES = PROJECT.stat().st_size


def png_chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def make_png(gray, ihdr=(2, 2, 8, 0, 0, 0, 0)):
    """A 2x2 grayscale PNG, or the same pixels behind another IHDR."""
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", *ihdr))
        + png_chunk(b"IDAT", zlib.compress(bytes((0, gray, gray)) * 2))
        + png_chunk(b"IEND", b"")
    )


def aligned(offset):
    return (offset + 63) // 64 * 64


OLD_PNG = make_png(0)
NEW_PNG = make_png(255)
OLD_OFFSET = aligned(PROJECT_BYTES)
NEW_OFFSET = aligned(OLD_OFFSET + len(OLD_PNG))


def put_head(data, slot, sequence, locator):
    """Copy head A into a slot with another sequence and preview locator."""
    head = bytearray(data[HEAD_SLOTS[0] : HEAD_SLOTS[0] + HEAD_BYTES])
    struct.pack_into("<I", head, 8, slot)
    struct.pack_into("<Q", head, 16, sequence)
    struct.pack_into("<Q", head, 96, len(data))
    struct.pack_into("<QII", head, 112, *locator)
    struct.pack_into("<I", head, 4092, inspect_licht.crc32c(bytes(head[:4092])))
    data[HEAD_SLOTS[slot] : HEAD_SLOTS[slot] + HEAD_BYTES] = head


def with_preview(preview):
    """The project with a single preview."""
    data = bytearray(PROJECT.read_bytes()).ljust(OLD_OFFSET, b"\0") + preview
    put_head(data, 0, 7, (OLD_OFFSET, len(preview), 1))
    return data


@pytest.fixture
def project():
    """A project saved by the application, given an old and a new preview."""
    data = with_preview(OLD_PNG).ljust(NEW_OFFSET, b"\0") + NEW_PNG
    put_head(data, 1, 8, (NEW_OFFSET, len(NEW_PNG), 1))
    put_head(data, 0, 7, (OLD_OFFSET, len(OLD_PNG), 1))
    return data


def run(tmp_path, data, output="thumbnail.png"):
    source = tmp_path / "my project.licht"
    source.write_bytes(data)
    output = tmp_path / output
    result = subprocess.run(
        [sys.executable, str(THUMBNAILER), str(source), str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert not list(tmp_path.glob(".lichtfeld-*"))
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
        (8320, len(NEW_PNG), 1),
        (12288, len(NEW_PNG), 1),
        (65536, len(NEW_PNG), 1),
        (0, 1, 1),
        (0, 1, 0),
        (0, 0, 1),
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


def test_newest_head_without_preview_wins(tmp_path, project):
    put_head(project, 1, 8, (0, 0, 0))
    result, png = run(tmp_path, project)
    assert result.returncode == 1
    assert "no preview" in result.stderr
    assert png is None


def test_preview_at_lowest_offset(tmp_path):
    data = bytearray(PROJECT.read_bytes())[:65536].ljust(65600, b"\0") + NEW_PNG
    put_head(data, 0, 7, (65600, len(NEW_PNG), 1))
    result, png = run(tmp_path, data)
    assert result.returncode == 0, result.stderr
    assert png == NEW_PNG


@pytest.mark.parametrize("size", [(32768, 1024), (1024, 32768)])
def test_largest_dimensions(tmp_path, size):
    preview = make_png(0, (*size, 8, 6, 0, 0, 1))
    result, png = run(tmp_path, with_preview(preview))
    assert result.returncode == 0, result.stderr
    assert png == preview


@pytest.mark.parametrize(
    "preview",
    [
        b"\x89PNG\r\n\x1a\n",
        OLD_PNG[:33],
        OLD_PNG[:-1],
        OLD_PNG[:16] + OLD_PNG[-12:],
        OLD_PNG[:19] + b"\3" + OLD_PNG[20:],
        OLD_PNG[:8] + png_chunk(b"iHDR", OLD_PNG[16:29]) + OLD_PNG[33:],
        make_png(0, (0, 2, 8, 0, 0, 0, 0)),
        make_png(0, (2, 0, 8, 0, 0, 0, 0)),
        make_png(0, (32769, 1, 8, 0, 0, 0, 0)),
        make_png(0, (1, 32769, 8, 0, 0, 0, 0)),
        make_png(0, (32768, 1025, 8, 0, 0, 0, 0)),
        make_png(0, (2, 2, 4, 2, 0, 0, 0)),
        make_png(0, (2, 2, 8, 1, 0, 0, 0)),
        make_png(0, (2, 2, 8, 0, 1, 0, 0)),
        make_png(0, (2, 2, 8, 0, 0, 1, 0)),
        make_png(0, (2, 2, 8, 0, 0, 0, 2)),
    ],
)
def test_bad_png_writes_nothing(tmp_path, preview):
    result, png = run(tmp_path, with_preview(preview))
    assert result.returncode == 1
    assert result.stderr.startswith("lichtfeld-thumbnailer: ")
    assert "the preview" in result.stderr
    assert png is None


def test_existing_thumbnail_is_replaced(tmp_path, project):
    (tmp_path / "thumbnail.png").write_bytes(b"old thumbnail")
    result, png = run(tmp_path, project)
    assert result.returncode == 0, result.stderr
    assert png == NEW_PNG


def test_output_never_overwrites_the_project(tmp_path, project):
    result, data = run(tmp_path, project, "my project.licht")
    assert result.returncode == 1
    assert data == project

    (tmp_path / "hard link.png").hardlink_to(tmp_path / "my project.licht")
    result, data = run(tmp_path, project, "hard link.png")
    assert result.returncode == 1
    assert data == project


def test_output_links_are_not_followed(tmp_path, project):
    target = tmp_path / "target"
    target.write_bytes(b"keep")
    (tmp_path / "link.png").symlink_to(target)
    result, data = run(tmp_path, project, "link.png")
    assert result.returncode == 1
    assert data == b"keep"

    (tmp_path / "dangling.png").symlink_to(tmp_path / "missing")
    result, data = run(tmp_path, project, "dangling.png")
    assert result.returncode == 1
    assert data is None
    assert not (tmp_path / "missing").exists()


def test_other_files_write_nothing(tmp_path, project):
    project[NEW_OFFSET] = 0
    for data in (b"", b"not a project", bytes(PROJECT_BYTES), project[:5000], project):
        result, png = run(tmp_path, data)
        assert result.returncode == 1
        assert result.stderr.startswith("lichtfeld-thumbnailer: ")
        assert png is None
