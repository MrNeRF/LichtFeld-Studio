# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Linux native thumbnailer extracts and normalizes the newest valid head preview."""

import importlib.util
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux",
    reason="lichtfeld-thumbnailer CLI tests are Linux-only",
)

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "tests" / "data" / "portable-sog.licht"

spec = importlib.util.spec_from_file_location("inspect_licht", ROOT / "tools" / "inspect_licht.py")
inspect_licht = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inspect_licht)

HEAD_SLOTS = inspect_licht.HEAD_SLOTS
HEAD_BYTES = inspect_licht.HEAD_BYTES
PROJECT_BYTES = PROJECT.stat().st_size
COMMIT_BYTES = 256


def _candidate_bins_in_dir(build_dir: Path) -> list[Path]:
    return [
        build_dir / "lichtfeld-thumbnailer",
        build_dir / "bin" / "lichtfeld-thumbnailer",
        build_dir / "src" / "thumbnail" / "lichtfeld-thumbnailer",
    ]


def _resolve_thumbnailer_bin() -> Path:
    explicit = os.environ.get("LFS_THUMBNAILER_BIN")
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            pytest.fail(f"Configured LFS_THUMBNAILER_BIN is missing or not executable: {candidate}")
        return candidate

    for env_var in ("LFS_TEST_BUILD_DIR", "LFS_BUILD_DIR"):
        configured = os.environ.get(env_var)
        if configured:
            build_dir = Path(configured)
            for candidate in _candidate_bins_in_dir(build_dir):
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    return candidate
            pytest.fail(f"lichtfeld-thumbnailer not found under {env_var}={build_dir}")

    for build_dir in (ROOT / "build", ROOT / "build-thumb"):
        for candidate in _candidate_bins_in_dir(build_dir):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate

    pytest.skip(
        "lichtfeld-thumbnailer binary not found; build it or set LFS_THUMBNAILER_BIN"
    )


@pytest.fixture(scope="module")
def thumbnailer_bin() -> Path:
    return _resolve_thumbnailer_bin()


def png_chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)


def make_png(gray: int, ihdr=(2, 2, 8, 0, 0, 0, 0)) -> bytes:
    """A 2x2 grayscale PNG, or the same pixels behind another IHDR."""
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", *ihdr))
        + png_chunk(b"IDAT", zlib.compress(bytes((0, gray, gray)) * 2))
        + png_chunk(b"IEND", b"")
    )


def make_solid_gray_png(width: int, height: int, gray: int) -> bytes:
    row = bytes((0,)) + bytes((gray,)) * width
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(row * height))
        + png_chunk(b"IEND", b"")
    )


def make_solid_rgba_png(width: int, height: int, rgba: tuple[int, int, int, int]) -> bytes:
    row = bytes((0,)) + bytes(rgba) * width
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(row * height))
        + png_chunk(b"IEND", b"")
    )


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def parse_normalized_rgba_png(data: bytes) -> tuple[int, int, bytes, list[bytes]]:
    """Validate chunk framing + IEEE CRC32 on every chunk and decode 8-bit RGBA PNG."""
    assert data is not None and data.startswith(b"\x89PNG\r\n\x1a\n")
    pos = 8
    chunks: list[bytes] = []
    ihdr = None
    idat_parts: list[bytes] = []

    while pos < len(data):
        assert pos + 12 <= len(data)
        length, kind = struct.unpack_from(">I4s", data, pos)
        assert pos + 12 + length <= len(data)
        body = data[pos + 8 : pos + 8 + length]
        stored_crc = struct.unpack_from(">I", data, pos + 8 + length)[0]
        actual_crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        assert stored_crc == actual_crc, f"CRC mismatch on {kind!r}"
        chunks.append(kind)
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat_parts.append(body)
        elif kind == b"IEND":
            assert length == 0
            assert pos + 12 == len(data), "trailing bytes after IEND"
            break
        pos += 12 + length

    assert ihdr is not None and chunks[0] == b"IHDR" and chunks[-1] == b"IEND"
    width, height, bit_depth, color_type, comp, filt, interlace = ihdr
    assert (bit_depth, color_type, comp, filt, interlace) == (8, 6, 0, 0, 0)

    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * 4
    assert len(raw) == height * (stride + 1)

    pixels = bytearray(height * stride)
    prev = bytes(stride)
    for y in range(height):
        f = raw[y * (stride + 1)]
        scan = raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)]
        row = bytearray(stride)
        if f == 0:
            row[:] = scan
        elif f == 1:
            for i in range(stride):
                left = row[i - 4] if i >= 4 else 0
                row[i] = (scan[i] + left) & 0xFF
        elif f == 2:
            for i in range(stride):
                row[i] = (scan[i] + prev[i]) & 0xFF
        elif f == 3:
            for i in range(stride):
                left = row[i - 4] if i >= 4 else 0
                row[i] = (scan[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif f == 4:
            for i in range(stride):
                left = row[i - 4] if i >= 4 else 0
                up = prev[i]
                up_left = prev[i - 4] if i >= 4 else 0
                row[i] = (scan[i] + _paeth(left, up, up_left)) & 0xFF
        else:
            raise AssertionError(f"unexpected PNG filter {f}")
        pixels[y * stride : (y + 1) * stride] = row
        prev = bytes(row)

    return width, height, bytes(pixels), chunks


def assert_solid_rgba(
    png_bytes: bytes,
    expected_w: int,
    expected_h: int,
    expected_rgba: tuple[int, int, int, int],
) -> None:
    width, height, pixels, chunks = parse_normalized_rgba_png(png_bytes)
    assert (width, height) == (expected_w, expected_h)
    assert set(chunks) == {b"IHDR", b"IDAT", b"IEND"}
    expected_pixel = bytes(expected_rgba)
    assert pixels == expected_pixel * (expected_w * expected_h)


def aligned(offset: int) -> int:
    return (offset + 63) // 64 * 64


OLD_PNG = make_png(0)
NEW_PNG = make_png(255)
OLD_OFFSET = aligned(PROJECT_BYTES)
NEW_OFFSET = aligned(OLD_OFFSET + len(OLD_PNG)) + COMMIT_BYTES
NEW_COMMIT = aligned(NEW_OFFSET + len(NEW_PNG))


def add_commit(data: bytearray) -> bytearray:
    """Append an aligned commit record. The thumbnailer checks only where it is."""
    return data.ljust(aligned(len(data)) + COMMIT_BYTES, b"\0")


def put_head(data: bytearray, slot: int, sequence: int, locator, *changes) -> None:
    """Copy head A into a slot, pointing to the last commit and another preview.

    Each change is (offset, struct format, values...), made before the CRC.
    """
    head = bytearray(data[HEAD_SLOTS[0] : HEAD_SLOTS[0] + HEAD_BYTES])
    struct.pack_into("<I", head, 8, slot)
    struct.pack_into("<Q", head, 16, sequence)
    struct.pack_into("<QQQ", head, 80, len(data) - COMMIT_BYTES, COMMIT_BYTES, len(data))
    struct.pack_into("<QII", head, 112, *locator)
    for offset, layout, *values in changes:
        struct.pack_into(layout, head, offset, *values)
    struct.pack_into("<I", head, 4092, inspect_licht.crc32c(bytes(head[:4092])))
    data[HEAD_SLOTS[slot] : HEAD_SLOTS[slot] + HEAD_BYTES] = head


def with_preview(preview: bytes) -> bytearray:
    """The project with a single preview."""
    data = add_commit(bytearray(PROJECT.read_bytes()).ljust(OLD_OFFSET, b"\0") + preview)
    put_head(data, 0, 7, (OLD_OFFSET, len(preview), 1))
    return data


@pytest.fixture
def project() -> bytearray:
    """A project saved by the application, given an old and a new preview."""
    data = add_commit(with_preview(OLD_PNG) + NEW_PNG)
    put_head(data, 1, 8, (NEW_OFFSET, len(NEW_PNG), 1))
    return data


def run(
    thumbnailer_bin: Path,
    tmp_path: Path,
    data: bytes | bytearray,
    output: str = "thumbnail.png",
    size: str | int | None = None,
    source_name: str = "my project.licht",
):
    source = tmp_path / source_name
    source.write_bytes(data)
    out_path = tmp_path / output
    cmd = [str(thumbnailer_bin), str(source), str(out_path)]
    if size is not None:
        cmd.append(str(size))
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    assert not list(tmp_path.glob(".lichtfeld-*"))
    return result, out_path.read_bytes() if out_path.exists() else None


def test_version_flag(thumbnailer_bin):
    result = subprocess.run(
        [str(thumbnailer_bin), "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.startswith("lichtfeld-thumbnailer ")


def test_newest_head_wins(thumbnailer_bin, tmp_path, project):
    result, png = run(thumbnailer_bin, tmp_path, project)
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, 2, 2, (255, 255, 255, 255))

    put_head(project, 0, 9, (OLD_OFFSET, len(OLD_PNG), 1))
    result, png = run(thumbnailer_bin, tmp_path, project)
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, 2, 2, (0, 0, 0, 255))


def test_torn_newest_head_falls_back(thumbnailer_bin, tmp_path, project):
    project[HEAD_SLOTS[1] + 200] ^= 0xFF
    result, png = run(thumbnailer_bin, tmp_path, project)
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, 2, 2, (0, 0, 0, 255))


def test_conflicting_equal_sequence_heads_rejected(thumbnailer_bin, tmp_path, project):
    put_head(project, 1, 7, (NEW_OFFSET, len(NEW_PNG), 1), (64, "16s", b"other-commit-id!"))
    result, png = run(thumbnailer_bin, tmp_path, project)
    assert result.returncode == 1
    assert png is None


def test_damaged_png_in_valid_newest_head_does_not_fall_back(thumbnailer_bin, tmp_path, project):
    # Corrupt IDAT payload byte inside newest head's PNG without touching the head slot.
    project[NEW_OFFSET + 40] ^= 0xFF
    result, png = run(thumbnailer_bin, tmp_path, project)
    assert result.returncode == 1
    assert "the preview" in result.stderr
    assert png is None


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
def test_invalid_locator_is_not_followed(thumbnailer_bin, tmp_path, project, locator):
    put_head(project, 1, 8, locator)
    result, png = run(thumbnailer_bin, tmp_path, project)
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, 2, 2, (0, 0, 0, 255))


@pytest.mark.parametrize(
    "change",
    [
        (8, "<I", 0),
        (12, "<I", 4095),
        (24, "<Q", 0),
        (32, "16s", b"another project"),
        (48, "16s", b"another file"),
        (64, "16s", b""),
        (80, "<QQQ", 65536 - 64, COMMIT_BYTES, 65536 - 64 + COMMIT_BYTES),
        (80, "<QQQ", NEW_COMMIT - 32, COMMIT_BYTES, NEW_COMMIT - 32 + COMMIT_BYTES),
        (80, "<QQQ", NEW_COMMIT, COMMIT_BYTES - 1, NEW_COMMIT + COMMIT_BYTES),
        (80, "<QQQ", NEW_COMMIT, COMMIT_BYTES, NEW_COMMIT + COMMIT_BYTES - 1),
        (80, "<QQQ", NEW_COMMIT - 64, COMMIT_BYTES, NEW_COMMIT + COMMIT_BYTES),
        (80, "<QQQ", NEW_COMMIT + 64, COMMIT_BYTES, NEW_COMMIT + 64 + COMMIT_BYTES),
        (108, "<I", 1),
        (128, "B", 1),
        (4091, "B", 1),
    ],
)
def test_invalid_newer_head_falls_back(thumbnailer_bin, tmp_path, project, change):
    # Without a preview of its own, this head hides the older one if it is accepted
    put_head(project, 1, 8, (0, 0, 0), change)
    result, png = run(thumbnailer_bin, tmp_path, project)
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, 2, 2, (0, 0, 0, 255))


def test_head_sequence_starts_at_one(thumbnailer_bin, tmp_path):
    data = with_preview(OLD_PNG)
    data[HEAD_SLOTS[1] : HEAD_SLOTS[1] + HEAD_BYTES] = bytes(HEAD_BYTES)
    put_head(data, 0, 1, (OLD_OFFSET, len(OLD_PNG), 1))
    result, png = run(thumbnailer_bin, tmp_path, data, "first.png")
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, 2, 2, (0, 0, 0, 255))

    put_head(data, 0, 0, (OLD_OFFSET, len(OLD_PNG), 1))
    result, png = run(thumbnailer_bin, tmp_path, data)
    assert result.returncode == 1
    assert "no valid head slot" in result.stderr
    assert png is None


def test_first_commit_offset(thumbnailer_bin, tmp_path, project):
    change = (80, "<QQQ", 65536, COMMIT_BYTES, 65536 + COMMIT_BYTES)
    put_head(project, 1, 8, (0, 0, 0), change)
    result, png = run(thumbnailer_bin, tmp_path, project)
    assert result.returncode == 1
    assert "no preview" in result.stderr
    assert png is None


def test_project_without_preview_writes_nothing(thumbnailer_bin, tmp_path):
    result, png = run(thumbnailer_bin, tmp_path, PROJECT.read_bytes())
    assert result.returncode == 1
    assert "no preview" in result.stderr
    assert png is None


def test_newest_head_without_preview_wins(thumbnailer_bin, tmp_path, project):
    put_head(project, 1, 8, (0, 0, 0))
    result, png = run(thumbnailer_bin, tmp_path, project)
    assert result.returncode == 1
    assert "no preview" in result.stderr
    assert png is None


def test_preview_at_lowest_offset(thumbnailer_bin, tmp_path):
    data = bytearray(PROJECT.read_bytes())[:65536].ljust(65600, b"\0")
    data = add_commit(data + NEW_PNG)
    put_head(data, 0, 7, (65600, len(NEW_PNG), 1))
    result, png = run(thumbnailer_bin, tmp_path, data)
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, 2, 2, (255, 255, 255, 255))


@pytest.mark.parametrize("size,expected", [((32768, 1), (512, 1)), ((1, 32768), (1, 512))])
def test_largest_dimensions(thumbnailer_bin, tmp_path, size, expected):
    preview = make_solid_gray_png(size[0], size[1], 180)
    result, png = run(thumbnailer_bin, tmp_path, with_preview(preview))
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, expected[0], expected[1], (180, 180, 180, 255))


def test_over_memory_budget_dimensions_fail_cleanly(thumbnailer_bin, tmp_path):
    # 32768x1024 RGBA8 == 128 MiB decoded > 64 MiB single-alloc Linux codec cap.
    preview = make_png(0, (32768, 1024, 8, 6, 0, 0, 1))
    result, png = run(thumbnailer_bin, tmp_path, with_preview(preview))
    assert result.returncode == 1
    assert "the preview" in result.stderr
    assert png is None


@pytest.mark.parametrize(
    "preview",
    [
        b"\x89PNG\r\n\x1a\n",
        OLD_PNG[:33],
        OLD_PNG[:-1],
        OLD_PNG[:-4] + bytes(4),
        OLD_PNG[:16] + OLD_PNG[-12:],
        OLD_PNG[:19] + b"\3" + OLD_PNG[20:],
        OLD_PNG[:8] + png_chunk(b"iHDR", OLD_PNG[16:29]) + OLD_PNG[33:],
        OLD_PNG[:33] + OLD_PNG[-12:],
        OLD_PNG[:33] + png_chunk(b"tEXt", b"IDAT") + OLD_PNG[-12:],
        OLD_PNG[:33] + OLD_PNG[-12:] + OLD_PNG[33:],
        OLD_PNG[:36] + bytes((OLD_PNG[36] + 1,)) + OLD_PNG[37:],
        OLD_PNG[:33] + b"\xff\xff\xff\xff" + OLD_PNG[37:],
        OLD_PNG[:-12] + b"\0" + OLD_PNG[-12:],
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
        # Valid chunk CRCs with corrupted DEFLATE stream (must fail, no zero-decode passthrough).
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 0, 0, 0, 0))
        + png_chunk(b"IDAT", b"\x78\x9c\xff\xff\xff")
        + png_chunk(b"IEND", b""),
        # Corrupted IDAT chunk CRC.
        OLD_PNG[:-13] + bytes((OLD_PNG[-13] ^ 0x01,)) + OLD_PNG[-12:],
        # Corrupted ancillary chunk CRC.
        OLD_PNG[:33]
        + png_chunk(b"tEXt", b"k\0v")[:-1]
        + bytes((png_chunk(b"tEXt", b"k\0v")[-1] ^ 0xFF,))
        + OLD_PNG[33:],
        # Empty IDAT chunk inside an IDAT sequence.
        OLD_PNG[:33] + png_chunk(b"IDAT", b"") + OLD_PNG[33:],
        # Out-of-range grayscale tRNS sample (value 256 for 8-bit grayscale).
        OLD_PNG[:33] + png_chunk(b"tRNS", struct.pack(">H", 256)) + OLD_PNG[33:],
        # Out-of-range palette index in indexed PNG.
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 3, 0, 0, 0))
        + png_chunk(b"PLTE", bytes([255, 0, 0, 0, 255, 0]))
        + png_chunk(b"IDAT", zlib.compress(bytes([0, 0, 2])))
        + png_chunk(b"IEND", b""),
        # Valid PNG chunk CRCs with corrupted Adler-32 in zlib stream.
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 0, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(bytes(6))[:-1] + bytes([zlib.compress(bytes(6))[-1] ^ 0x01]))
        + png_chunk(b"IEND", b""),
        # Valid zlib stream with excess decompressed scanline bytes.
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 0, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(bytes(7)))
        + png_chunk(b"IEND", b""),
        # Valid zlib stream followed by trailing garbage byte inside IDAT.
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 0, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(bytes(6)) + b"\x00")
        + png_chunk(b"IEND", b""),
    ],
)
def test_bad_png_writes_nothing(thumbnailer_bin, tmp_path, preview):
    result, png = run(thumbnailer_bin, tmp_path, with_preview(preview))
    assert result.returncode == 1
    assert result.stderr.startswith("lichtfeld-thumbnailer: ")
    assert "the preview" in result.stderr
    assert png is None


def test_chunk_count_bomb_rejected(thumbnailer_bin, tmp_path):
    tiny_text = png_chunk(b"tEXt", b"k\0v")
    bomb = OLD_PNG[:33] + tiny_text * 4096 + OLD_PNG[33:]
    result, png = run(thumbnailer_bin, tmp_path, with_preview(bomb))
    assert result.returncode == 1
    assert "the preview" in result.stderr
    assert png is None


def test_other_chunks_are_accepted_and_stripped(thumbnailer_bin, tmp_path):
    split = zlib.compress(bytes(6))
    preview = (
        OLD_PNG[:33]
        + png_chunk(b"tEXt", b"Software\0test")
        + png_chunk(b"iCCP", b"sRGB\0\0" + zlib.compress(b"profile"))
        + png_chunk(b"zTXt", b"Comment\0\0" + zlib.compress(b"hello"))
        + png_chunk(b"IDAT", split[:4])
        + png_chunk(b"IDAT", split[4:])
        + png_chunk(b"tIME", bytes((7, 234, 12, 27, 0, 0, 0)))
        + OLD_PNG[-12:]
    )
    result, png = run(thumbnailer_bin, tmp_path, with_preview(preview))
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, 2, 2, (0, 0, 0, 255))
    for stripped_tag in (b"tEXt", b"iCCP", b"zTXt", b"tIME"):
        assert stripped_tag not in png


@pytest.mark.parametrize(
    "src_dims,req_size,expected_dims",
    [
        ((128, 64), 32, (32, 16)),
        ((64, 128), 64, (32, 64)),
        ((20, 10), 256, (20, 10)),       # never upscale
        ((1200, 600), 4096, (1024, 512)),  # clamp max to 1024
        ((64, 64), 4, (16, 16)),         # clamp min to 16
        ((800, 400), None, (512, 256)),  # default size 512
    ],
)
def test_size_downscaling_and_clamping(
    thumbnailer_bin, tmp_path, src_dims, req_size, expected_dims
):
    preview = make_solid_rgba_png(src_dims[0], src_dims[1], (40, 120, 220, 255))
    result, png = run(thumbnailer_bin, tmp_path, with_preview(preview), size=req_size)
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, expected_dims[0], expected_dims[1], (40, 120, 220, 255))


@pytest.mark.parametrize("bad_size", ["0", "-16", "abc", "128px", "99999999999999999999", ""])
def test_invalid_size_argument_rejected(thumbnailer_bin, tmp_path, project, bad_size):
    result, png = run(thumbnailer_bin, tmp_path, project, size=bad_size)
    assert result.returncode == 2
    assert png is None


def test_existing_thumbnail_is_replaced(thumbnailer_bin, tmp_path, project):
    (tmp_path / "thumbnail.png").write_bytes(b"old thumbnail")
    result, png = run(thumbnailer_bin, tmp_path, project)
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, 2, 2, (255, 255, 255, 255))

    # GNOME's thumbnail sandbox may pre-create an empty regular file at %o.
    (tmp_path / "empty.png").write_bytes(b"")
    result, png = run(thumbnailer_bin, tmp_path, project, "empty.png")
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, 2, 2, (255, 255, 255, 255))


def test_nonregular_output_fifo_is_rejected(thumbnailer_bin, tmp_path, project):
    fifo_path = tmp_path / "pipe.png"
    os.mkfifo(fifo_path)
    source = tmp_path / "src.licht"
    source.write_bytes(project)
    result = subprocess.run(
        [str(thumbnailer_bin), str(source), str(fifo_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert fifo_path.is_fifo()
    assert not list(tmp_path.glob(".lichtfeld-*"))


def test_output_never_overwrites_the_project(thumbnailer_bin, tmp_path, project):
    result, data = run(thumbnailer_bin, tmp_path, project, "my project.licht")
    assert result.returncode == 1
    assert data == project

    (tmp_path / "hard link.png").hardlink_to(tmp_path / "my project.licht")
    result, data = run(thumbnailer_bin, tmp_path, project, "hard link.png")
    assert result.returncode == 1
    assert data == project


def test_output_links_are_not_followed(thumbnailer_bin, tmp_path, project):
    target = tmp_path / "target"
    target.write_bytes(b"keep")
    (tmp_path / "link.png").symlink_to(target)
    result, data = run(thumbnailer_bin, tmp_path, project, "link.png")
    assert result.returncode == 1
    assert data == b"keep"

    (tmp_path / "dangling.png").symlink_to(tmp_path / "missing")
    result, data = run(thumbnailer_bin, tmp_path, project, "dangling.png")
    assert result.returncode == 1
    assert data is None
    assert not (tmp_path / "missing").exists()


def test_input_symlink_is_rejected(thumbnailer_bin, tmp_path, project):
    real_project = tmp_path / "real.licht"
    real_project.write_bytes(project)
    link_project = tmp_path / "link.licht"
    link_project.symlink_to(real_project)
    out_path = tmp_path / "out.png"
    result = subprocess.run(
        [str(thumbnailer_bin), str(link_project), str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert not out_path.exists()


def test_special_characters_and_unicode_paths(thumbnailer_bin, tmp_path, project):
    result, png = run(
        thumbnailer_bin,
        tmp_path,
        project,
        output="out '100%s' café.png",
        source_name="in '100%s' 日本語.licht",
    )
    assert result.returncode == 0, result.stderr
    assert_solid_rgba(png, 2, 2, (255, 255, 255, 255))


def test_other_files_write_nothing(thumbnailer_bin, tmp_path, project):
    project[NEW_OFFSET] = 0
    for data in (b"", b"not a project", bytes(PROJECT_BYTES), project[:5000], project):
        result, png = run(thumbnailer_bin, tmp_path, data)
        assert result.returncode == 1
        assert result.stderr.startswith("lichtfeld-thumbnailer: ")
        assert png is None


def _make_standard_3dgs_ply(splats: list[tuple[float, ...]]) -> bytes:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(splats)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    body = b"".join(struct.pack("<14f", *s) for s in splats)
    return header + body


def _make_compressed_3dgs_ply(legacy_12_float: bool = False, sh_coeffs: int = 0) -> bytes:
    hdr = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "element chunk 1\n"
        "property float min_x\nproperty float min_y\nproperty float min_z\n"
        "property float max_x\nproperty float max_y\nproperty float max_z\n"
        "property float min_scale_x\nproperty float min_scale_y\nproperty float min_scale_z\n"
        "property float max_scale_x\nproperty float max_scale_y\nproperty float max_scale_z\n"
    )
    if not legacy_12_float:
        hdr += (
            "property float min_r\nproperty float min_g\nproperty float min_b\n"
            "property float max_r\nproperty float max_g\nproperty float max_b\n"
        )
    hdr += (
        "element vertex 1\n"
        "property uint packed_position\n"
        "property uint packed_rotation\n"
        "property uint packed_scale\n"
        "property uint packed_color\n"
    )
    if sh_coeffs > 0:
        hdr += f"element sh 1\n" + "".join(
            f"property uchar f_rest_{i}\n" for i in range(sh_coeffs)
        )
    hdr += "end_header\n"

    chunk_vals = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5]
    if not legacy_12_float:
        chunk_vals += [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    chunk_bytes = struct.pack(f"<{len(chunk_vals)}f", *chunk_vals)

    # Center (0,0,0), identity quat (mode=0, a=b=c=0 -> 512), scale=0, linear bright green (0,255,0,255).
    packed_pos = (1024 << 21) | (512 << 11) | 1024
    packed_rot = (0 << 30) | (512 << 20) | (512 << 10) | 512
    packed_scl = 0
    packed_col = (0 << 24) | (255 << 16) | (0 << 8) | 255
    vert_bytes = struct.pack("<4I", packed_pos, packed_rot, packed_scl, packed_col)
    sh_bytes = bytes([128] * sh_coeffs)
    return hdr.encode("ascii") + chunk_bytes + vert_bytes + sh_bytes


def test_standard_3dgs_ply_renders_normalized_png(thumbnailer_bin, tmp_path):
    sh_c0 = 0.28209479177387814
    dc_r = (1.0 - 0.5) / sh_c0
    dc_0 = (0.0 - 0.5) / sh_c0
    ply_data = _make_standard_3dgs_ply(
        [(0.0, 0.0, 0.0, dc_r, dc_0, dc_0, 6.0, -0.5, -0.5, -0.5, 1.0, 0.0, 0.0, 0.0)]
    )
    result, png = run(
        thumbnailer_bin, tmp_path, ply_data, output="ply.png", size=128, source_name="scene.ply"
    )
    assert result.returncode == 0, result.stderr
    w, h, pixels, chunks = parse_normalized_rgba_png(png)
    assert (w, h) == (128, 128)
    assert set(chunks) == {b"IHDR", b"IDAT", b"IEND"}
    # Center pixel is bright red from the Gaussian splat.
    c_off = (64 * 128 + 64) * 4
    assert pixels[c_off + 0] > 180
    assert pixels[c_off + 1] < 60
    assert pixels[c_off + 3] == 255


@pytest.mark.parametrize("legacy_12_float,sh_coeffs", [(False, 0), (True, 0), (False, 9)])
def test_compressed_3dgs_ply_renders_linear_color(
    thumbnailer_bin, tmp_path, legacy_12_float, sh_coeffs
):
    ply_data = _make_compressed_3dgs_ply(legacy_12_float=legacy_12_float, sh_coeffs=sh_coeffs)
    result, png = run(
        thumbnailer_bin,
        tmp_path,
        ply_data,
        output="cmp.png",
        size=64,
        source_name="scene.compressed.ply",
    )
    assert result.returncode == 0, result.stderr
    w, h, pixels, chunks = parse_normalized_rgba_png(png)
    assert (w, h) == (64, 64)
    assert set(chunks) == {b"IHDR", b"IDAT", b"IEND"}
    # Center pixel must be bright green (linear RGBA, no double SH/sigmoid).
    c_off = (32 * 64 + 32) * 4
    assert pixels[c_off + 1] > 180
    assert pixels[c_off + 0] < 60


def test_ply_content_dispatch_ignores_extension(thumbnailer_bin, tmp_path):
    ply_data = _make_compressed_3dgs_ply()
    result, png = run(
        thumbnailer_bin, tmp_path, ply_data, output="any.png", size=64, source_name="renamed.dat"
    )
    assert result.returncode == 0, result.stderr
    w, h, _, _ = parse_normalized_rgba_png(png)
    assert (w, h) == (64, 64)


def test_standard_3dgs_ply_with_long_comments_renders(thumbnailer_bin, tmp_path):
    sh_c0 = 0.28209479177387814
    dc_r = (1.0 - 0.5) / sh_c0
    dc_0 = (0.0 - 0.5) / sh_c0
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment Generated by LichtFeld Studio with many space separated metadata words here\n"
        "obj_info k1 v1 k2 v2 k3 v3 k4 v4 k5 v5\n"
        "element vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    body = struct.pack(
        "<14f", 0.0, 0.0, 0.0, dc_r, dc_0, dc_0, 6.0, -0.5, -0.5, -0.5, 1.0, 0.0, 0.0, 0.0
    )
    result, png = run(
        thumbnailer_bin, tmp_path, header + body, output="comment.png", size=64, source_name="c.ply"
    )
    assert result.returncode == 0, result.stderr
    w, h, _, _ = parse_normalized_rgba_png(png)
    assert (w, h) == (64, 64)


def test_all_invisible_opacity_ply_writes_nothing(thumbnailer_bin, tmp_path):
    ply_data = _make_standard_3dgs_ply(
        [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -20.0, -0.5, -0.5, -0.5, 1.0, 0.0, 0.0, 0.0)]
    )
    result, png = run(
        thumbnailer_bin, tmp_path, ply_data, output="inv.png", size=64, source_name="inv.ply"
    )
    assert result.returncode == 1
    assert result.stderr.startswith("lichtfeld-thumbnailer: ")
    assert png is None


@pytest.mark.parametrize(
    "bad_ply",
    [
        # ASCII PLY rejected.
        b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n0\n",
        # Ordinary triangle mesh rejected.
        (
            b"ply\nformat binary_little_endian 1.0\n"
            b"element vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
            b"element face 1\nproperty list uchar int vertex_indices\nend_header\n"
            + bytes(64)
        ),
        # Plain XYZ+RGB point cloud rejected.
        (
            b"ply\nformat binary_little_endian 1.0\n"
            b"element vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
            b"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            + bytes(15)
        ),
        # Truncated 3DGS PLY rejected.
        _make_compressed_3dgs_ply()[:-1],
    ],
)
def test_non_gaussian_and_malformed_ply_writes_nothing(thumbnailer_bin, tmp_path, bad_ply):
    result, png = run(
        thumbnailer_bin, tmp_path, bad_ply, output="bad.png", size=64, source_name="bad.ply"
    )
    assert result.returncode == 1
    assert result.stderr.startswith("lichtfeld-thumbnailer: ")
    assert png is None
