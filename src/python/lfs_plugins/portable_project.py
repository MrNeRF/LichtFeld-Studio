# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable native projects: a fresh .licht container with embedded splat and HDR assets.

Only the bounded, stored, single-generation gallery publishing subset is
admitted here; this is deliberately not a general project importer.
"""
import hashlib
import json
import io
import math
import re
import uuid
import zlib
import stat
import struct
from zipfile import ZIP_STORED, ZipFile

from . import gallery_validation as codec

MAX_PROJECT_BYTES = 8 * 1024 * 1024
CHAPTERS = {b'PROJ', b'REFS', b'SCNG', b'PRMS', b'SELM', b'VIEW', b'GUIL', b'EDTR', b'SEQR', b'METR'}


def _check(value, message='Invalid portable LichtFeld project.'):
    codec._require(value, message)


def _crc(data):
    # Castagnoli, as used by the native container (not ZIP's IEEE CRC).
    value = 0xffffffff
    for byte in data:
        value = _CRC_TABLE[(value ^ byte) & 255] ^ (value >> 8)
    return value ^ 0xffffffff


def _crc_table():
    result = []
    for byte in range(256):
        for _ in range(8):
            byte = (byte >> 1) ^ (0x82f63b78 if byte & 1 else 0)
        result.append(byte)
    return tuple(result)


_CRC_TABLE = _crc_table()


def read_project(source):
    """Validate container identity, checksums, live chunks and ALL unused bytes.

    Reject history, compressed/opaque chunks, stale trailing payloads, external
    references and editor buffers before allowing native project opening.
    """
    size_total = source.seek(0, 2)
    _check(65536 < size_total <= 100 * 1024**3)
    occupied = []

    def region(start, size, read=True):
        _check(0 <= start <= size_total and 0 <= size <= size_total - start)
        occupied.append((start, start + size))
        if not read:
            return None
        _check(size <= MAX_PROJECT_BYTES)
        source.seek(start)
        data = source.read(size)
        _check(len(data) == size)
        return data

    def number(blob, offset, kind='Q'):
        return struct.unpack_from('<' + kind, blob, offset)[0]

    def checksum(blob):
        _check(_crc(blob[:-4]) == number(blob, len(blob) - 4, 'I'), 'Project checksum failed.')

    superblock = region(0, 256)
    _check(superblock[:8] == b'\x89LFS\r\n\x1a\n')
    checksum(superblock)
    _check(number(superblock, 8, 'H') == 1 and number(superblock, 10, 'H') <= 1)
    _check(number(superblock, 12, 'I') == 0x01020304 and number(superblock, 16, 'I') == 256)
    _check(number(superblock, 20, 'I') == 0)
    project_id, file_id = superblock[24:40], superblock[40:56]
    _check(any(project_id) and any(file_id))
    _check(struct.unpack_from('<QQIIQ', superblock, 56) == (4096, 8192, 4096, 2, 65536))
    _check(not any(superblock[96:252]), 'Project contains recovery or private metadata.')
    heads = []
    for slot, offset in enumerate((4096, 8192)):
        head = region(offset, 4096)
        if not any(head):
            continue
        _check(head[:8] == b'LFSHEAD\0')
        checksum(head)
        _check(number(head, 8, 'I') == slot and number(head, 12, 'I') == 4096)
        _check(number(head, 16) == 1 and number(head, 24) == 1, 'Publish a fresh project without history.')
        _check(head[32:48] == project_id and head[48:64] == file_id)
        _check(number(head, 88) == 256 and number(head, 96) == size_total)
        _check(not any(head[108:112]) and not any(head[128:4092]), 'Project contains unexpected session bytes.')
        heads.append(head)
    _check(len(heads) == 1, 'Publish a fresh project without history.')
    head = heads[0]
    commit_offset = number(head, 80)
    commit = region(commit_offset, 256)
    checksum(commit)
    _check(commit[:8] == b'LFSCOMIT' and struct.unpack_from('<HH', commit, 8) == (256, 1))
    _check(commit[16:32] == project_id and commit[32:48] == file_id and commit[48:64] == head[64:80])
    _check(number(commit, 64) == 1 and not any(commit[72:96]), 'Project history is excluded from publishing.')
    _check(number(commit, 176) == size_total == commit_offset + 256)
    _check(int.from_bytes(commit[192:208], 'little') & (1 << 9), 'Project is missing its embedded-asset compatibility requirement.')
    _check(number(commit, 252, 'I') == number(head, 104, 'I'))
    _check(number(commit, 168, 'I') == 0 and number(commit, 172, 'I') == 0, 'Unsupported project index compression.')
    index_offset, size, decoded_size = struct.unpack_from('<QQQ', commit, 136)
    _check(size == decoded_size and 64 <= size <= 64 + (len(CHAPTERS) + codec.MAX_NODES + 2) * 96)
    index = region(index_offset, size)
    _check(_crc(index) == number(commit, 160, 'I') == number(commit, 164, 'I'))
    _check(index[:8] == b'LFSINDEX' and struct.unpack_from('<HHHH', index, 8) == (1, 64, 96, 1))
    count = number(index, 16)
    _check(len(CHAPTERS) < count <= len(CHAPTERS) + codec.MAX_NODES + 2 and size == 64 + count * 96)
    _check(number(index, 24) == 1 and index[32:48] == commit[48:64])
    _check(number(index, 48, 'I') <= 3 and not any(index[52:64]))
    chapters, assets = {}, {}
    preview_record = None
    for i in range(count):
        row = index[64 + i * 96:160 + i * 96]
        kind = row[:4]
        _check((kind in CHAPTERS | {b'THMB'} and kind not in chapters) or kind == b'DSRC', 'Checkpoints and unknown project chapters cannot be published.')
        flags = number(row, 8, 'I')
        _check(struct.unpack_from('<HBB', row, 4) == (1, 0, 0) and flags in (0, 2))
        _check(flags == 0 or kind == b'DSRC')
        _check((kind == b'DSRC' or row[16:32] == project_id) and not any(row[12:16]) and not any(row[80:]))
        header_offset, payload_offset, stored, decoded, generation = struct.unpack_from('<QQQQQ', row, 32)
        _check(generation == 1 and stored == decoded and 0 < stored <= (100 * 1024**3 if kind == b'DSRC' else MAX_PROJECT_BYTES))
        _check(header_offset >= 65536 and header_offset % 64 == payload_offset % 64 == 0)
        _check(payload_offset + stored <= index_offset)
        header = region(header_offset, 64)
        checksum(header)
        _check(header[:4] == kind and struct.unpack_from('<HH', header, 4) == (1, 64) and header[8:24] == row[16:32])
        _check(number(header, 24, 'I') == flags and number(header, 28, 'H') == 0)
        if flags == 2:
            _check(number(header, 30, 'H') == 1 and number(header, 48) == header_offset + 64)
            table_offset = header_offset + 64
            table = region(table_offset, 64)
            checksum(table)
            _check(table[:8] == b'LFSBCRC\0' and struct.unpack_from('<HHHHIIQQQ', table, 8) ==
                   (1, 64, 4, 1, 4 * 1024**2, 0, payload_offset, stored, (stored + 4 * 1024**2 - 1) // (4 * 1024**2)))
            _check(not any(table[52:60]))
            entries_size = number(table, 40) * 4
            _check(payload_offset == (table_offset + 64 + entries_size + 63) // 64 * 64)
            entries = region(table_offset + 64, entries_size)
            _check(_crc(entries) == number(table, 48, 'I'), 'Project block table checksum failed.')
        else:
            _check(not any(header[30:32]) and not any(header[48:56]) and payload_offset == header_offset + 64)
            _check(stored < 1024**3, 'Large assets require native block checksums.')
        _check(struct.unpack_from('<QQ', header, 32) == (stored, stored))
        if kind == b'DSRC':
            identity = str(uuid.UUID(bytes=row[16:32]))
            _check(identity not in assets)
            _check(number(row, 72, 'I') == number(header, 56, 'I') and number(row, 76, 'I') == number(header, 60, 'I'))
            assets[identity] = {'offset': payload_offset, 'size': stored, 'crc32c': number(row, 72, 'I')}
            if flags == 2:
                assets[identity]['blocks'] = list(struct.unpack('<' + 'I' * (len(entries) // 4), entries))
            region(payload_offset, stored, read=False)
            continue
        payload = region(payload_offset, stored)
        _check(_crc(payload) == number(row, 72, 'I') == number(header, 56, 'I'))
        _check(number(row, 76, 'I') == number(header, 60, 'I'))
        if kind == b'THMB':
            _check(33 <= len(payload) <= 2 * 1024**2 and payload[:8] == b'\x89PNG\r\n\x1a\n'
                   and payload[12:16] == b'IHDR' and all(0 < n <= 2048 for n in struct.unpack_from('>II', payload, 16)),
                   'Project thumbnail must be a bounded PNG image.')
            preview_record = (payload_offset, stored, 1)
            chapters[kind] = payload
        elif kind in (b'SELM', b'METR'):
            chapters[kind] = payload
        else:
            try:
                chapters[kind] = json.loads(payload, object_pairs_hook=codec._object, parse_constant=codec._constant)
            except (ValueError, UnicodeError, RecursionError):
                raise ValueError('Invalid project chapter JSON.') from None
    cursor = 0
    for start, end in sorted(occupied):
        _check(cursor <= start, 'Overlapping project records.')
        source.seek(cursor)
        while cursor < start:
            gap = source.read(min(codec.CHUNK_BYTES, start - cursor))
            _check(gap and not any(gap), 'Project contains unreferenced data or history.')
            cursor += len(gap)
        cursor = end
    _check(cursor == size_total and chapters.keys() - {b'THMB'} == CHAPTERS)
    _check(struct.unpack_from('<QII', head, 112) == (preview_record or (0, 0, 0)), 'Project preview locator does not match its thumbnail.')
    project = chapters[b'PROJ']
    _check(project.get('dataset_reference_uuid') is None and project.get('project_lineage') == []
           and all(project.get(key) == [] for key in ('embed_decisions', 'provenance', 'embedded_payloads')),
           'Training sources, history and import provenance cannot be published.')
    _check(chapters[b'METR'] == b'LFMETR\r\n' + struct.pack('<I', 1) + bytes(40),
           'Training metrics cannot be published.')
    _check(chapters[b'SELM'] == bytes.fromhex('4c53454c010040000000000000000000000000000001000040000000000000004000000000000000400000000000000040000000000000004000000000000000'),
           'Private selection state cannot be published.')
    _check(chapters[b'PRMS'].get('dataset', {}).get('timelapse_images') == []
           and 'embedded_dataset' not in chapters[b'PRMS'], 'Training images cannot be published.')
    reveal = chapters[b'SEQR'].get('timeline', {}).get('reveal_clip')
    _check(not isinstance(reveal, dict) or reveal.get('effect') != 12,
           'Custom shader clips cannot be published.')
    editor = chapters[b'EDTR']
    _check(editor.get('open_files') == [] and editor.get('active_file') is None and editor.get('contains_embedded_secrets') is False,
           'Editor files and buffers cannot be published.')
    graph = chapters[b'SCNG']
    _check(graph.get('training_model_uuid') is None, 'Training state cannot be published.')
    return chapters, assets


class SliceReader(io.RawIOBase):
    def __init__(self, source, offset, size):
        self.source, self.offset, self.size, self.position = source, offset, size, 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position
    def seek(self, offset, whence=0):
        position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        _check(whence in (0, 1, 2) and 0 <= position <= self.size)
        self.position = position
        return position
    def read(self, size=-1):
        size = self.size - self.position if size < 0 else min(size, self.size - self.position)
        _check(size <= codec.MAX_READ_BYTES)
        self.source.seek(self.offset + self.position)
        value = self.source.read(size)
        self.position += len(value)
        return value


class ProjectFile:
    def __init__(self, source):
        self.source = source
        self.chapters, self.assets = read_project(source)
        graph = self.chapters[b'SCNG']
        nodes = graph['nodes']
        _check(isinstance(nodes, list) and 0 < len(nodes) <= codec.MAX_NODES)
        self._nodes, manifest_nodes, bound = [], [], set()
        for i, node in enumerate(nodes):
            _check(node['type'] == 'splat' and node.get('parent_uuid') is None and node['visible'] is True)
            _check(node.get('training_enabled') is False)
            payload = node['payload']
            extension = payload['source_kind']
            _check(payload['fourcc'] == 'DSRC' and extension in ('ply', 'sog', 'ssog', 'spz') and payload.get('reference_uuid') is None)
            identity = payload['instance_uuid']
            _check(identity == node['uuid'] and identity in self.assets and identity not in bound)
            bound.add(identity)
            asset = self.assets[identity]
            transform = node['local_transform']
            _check(isinstance(transform, list) and len(transform) == 16)
            matrix = codec._matrix([[transform[column * 4 + row] for column in range(4)] for row in range(4)])
            publication = node.get('publication')
            _check(isinstance(publication, dict), 'Published splat metadata is invalid.')
            count, degree = publication.get('count'), publication.get('sh_degree')
            _check(type(count) is int and 0 < count)
            codec._degree(degree)
            stream = SliceReader(source, asset['offset'], asset['size'])
            if extension == 'ply':
                actual, stored_degree = codec._ply_header(stream, asset['size'])
                _check(actual == count and stored_degree >= degree)
            elif extension == 'spz':
                _check(degree <= validate_spz(stream, count),
                       'Published lighting detail exceeds the encoded splat data.')
            else:
                _check(degree <= validate_compressed(stream, extension, count),
                       'Published lighting detail exceeds the encoded splat data.')
            self._nodes.append(asset)
            manifest_nodes.append({'file': f'nodes/{i:06d}.{extension}', 'count': count, 'shDegree': degree,
                                   'transform': matrix, 'sha256': '', 'bytes': asset['size']})
        self.manifest = {'format': 'lichtfeld-gallery', 'version': 1, 'nodes': manifest_nodes}
        settings = self.chapters[b'VIEW']['render_settings']
        references = self.chapters[b'REFS']['references']
        _check(isinstance(references, list) and len(references) <= 1)
        environment_id = settings.get('environment_reference_uuid')
        if environment_id:
            _check(len(references) == 1 and references[0]['uuid'] == environment_id)
            ref = references[0]
            _check(ref['kind'] == 'environment_map' and ref['locator']['base'] == 'project'
                   and ref['locator'].get('absolute_fallback') is None
                   and ref['locator']['preferred'] == environment_id + '.lfsenv')
            _check(environment_id in self.assets and environment_id not in bound)
            bound.add(environment_id)
            self._environment = self.assets[environment_id]
            stream = SliceReader(source, self._environment['offset'], self._environment['size'])
            width, height = codec.environment_header(stream, self._environment['size'])
            self.manifest.update(version=2, environment={'file': 'environment.lfsenv', 'width': width, 'height': height, 'sha256': ''})
        else:
            _check(not references)
        _check(bound == self.assets.keys(), 'Unreferenced embedded assets cannot be published.')

    def _copy(self, asset, output, metadata, progress, environment=False):
        try:
            import google_crc32c
            crc = google_crc32c.Checksum()
        except ImportError:
            crc = None
        digest, completed, crc32c, ieee = hashlib.sha256(), 0, 0xffffffff, 0
        stream = SliceReader(self.source, asset['offset'], asset['size'])
        while chunk := stream.read(codec.MAX_READ_BYTES):
            if environment:
                codec._environment_values(chunk[16:] if completed == 0 else chunk)
            if crc:
                crc.update(chunk)
            else:
                for byte in chunk:
                    crc32c = _CRC_TABLE[(crc32c ^ byte) & 255] ^ (crc32c >> 8)
            ieee = zlib.crc32(chunk, ieee)
            digest.update(chunk)
            output.write(chunk)
            completed += len(chunk)
            if progress: progress(completed)
        actual_crc = int.from_bytes(crc.digest(), 'big') if crc else crc32c ^ 0xffffffff
        _check(completed == asset['size'] and actual_crc == asset['crc32c'], 'Embedded asset checksum failed.')
        metadata['sha256'] = digest.hexdigest()
        asset['crc32'] = ieee
        return completed

    def copy_node(self, index, output, *, progress=None):
        return self._copy(self._nodes[index], output, self.manifest['nodes'][index], progress)

    def copy_environment(self, output, *, progress=None):
        return self._copy(self._environment, output, self.manifest['environment'], progress, environment=True)


NGSP_MAGIC = 0x5053474e
SPZ_COORDINATE_EXTENSION = 0xADBE0003
SPZ_FLAG_ANTIALIASED = 0x1
SPZ_FLAG_HAS_EXTENSIONS = 0x2
SPZ_MAX_COORDINATE_SYSTEM = 16  # RBU
SPZ_HEADER_SIZE = 32


def spz_stream_sizes(count, degree):
    # Packed NGSP streams: positions, alphas, colors, scales, rotations, optional SH.
    sizes = [count * 9, count, count * 3, count * 3, count * 4]
    sh = count * ((degree + 1) ** 2 - 1) * 3
    if sh:
        sizes.append(sh)
    return sizes


def validate_spz(stream, count):
    """Bounded SPZ v4 NGSP header/TOC checks. Does not decode ZSTD payloads."""
    size = stream.size
    _check(type(count) is int and 0 < count)
    _check(size >= SPZ_HEADER_SIZE, 'Incomplete SPZ payload.')
    header = stream.read(SPZ_HEADER_SIZE)
    _check(len(header) == SPZ_HEADER_SIZE)
    magic, version, num_points, sh_degree, fractional_bits, flags, num_streams, toc_offset = struct.unpack_from(
        '<III BBBB I', header)
    reserved = header[20:32]
    _check(magic == NGSP_MAGIC, 'Not an SPZ payload.')
    _check(version == 4, 'Gallery SPZ payloads must be container version 4.')
    _check(reserved == b'\x00' * 12, 'SPZ header is reserved or corrupt.')
    _check(flags & ~(SPZ_FLAG_ANTIALIASED | SPZ_FLAG_HAS_EXTENSIONS) == 0, 'SPZ flags are invalid.')
    codec._degree(sh_degree)
    _check(fractional_bits <= 24, 'SPZ fractional bits exceed the format limit.')
    _check(num_points == count)
    expected = spz_stream_sizes(count, sh_degree)
    _check(num_streams == len(expected), 'SPZ stream table is invalid.')
    _check(toc_offset >= SPZ_HEADER_SIZE and toc_offset <= size, 'SPZ table of contents is invalid.')
    has_extensions = bool(flags & SPZ_FLAG_HAS_EXTENSIONS)
    _check(has_extensions != (toc_offset == SPZ_HEADER_SIZE), 'SPZ extension region is invalid.')
    _check(toc_offset - SPZ_HEADER_SIZE <= codec.MAX_READ_BYTES, 'SPZ extension region is too large.')
    if has_extensions:
        _validate_spz_extensions(stream, SPZ_HEADER_SIZE, toc_offset)
    toc_size = num_streams * 16
    _check(toc_offset + toc_size <= size, 'SPZ table of contents is truncated.')
    stream.seek(toc_offset)
    toc = stream.read(toc_size)
    _check(len(toc) == toc_size)
    packed = toc_offset + toc_size
    for index, expected_size in enumerate(expected):
        compressed, uncompressed = struct.unpack_from('<QQ', toc, index * 16)
        _check(compressed > 0 and compressed <= size - packed, 'SPZ attribute stream size is invalid.')
        _check(uncompressed == expected_size, 'SPZ attribute stream size is invalid.')
        packed += compressed
    _check(packed == size, 'SPZ compressed streams do not fill the payload.')
    return sh_degree


def _validate_spz_extensions(stream, start, end):
    remaining = end - start
    stream.seek(start)
    seen_coord = False
    while remaining > 0:
        _check(remaining >= 8, 'SPZ extension records are truncated.')
        header = stream.read(8)
        _check(len(header) == 8)
        ext_type, byte_length = struct.unpack('<II', header)
        remaining -= 8
        _check(byte_length <= remaining, 'SPZ extension records are truncated.')
        if ext_type == SPZ_COORDINATE_EXTENSION:
            _check(byte_length == 4, 'SPZ coordinate extension is invalid.')
            payload = stream.read(byte_length)
            _check(len(payload) == byte_length)
            coord, = struct.unpack('<I', payload)
            _check(coord <= SPZ_MAX_COORDINATE_SYSTEM, 'SPZ coordinate extension is invalid.')
            _check(not seen_coord, 'SPZ coordinate extension is invalid.')
            seen_coord = True
            # coord 0 is UNSPECIFIED and treated as default RUB, matching upstream.
        else:
            stream.seek(byte_length, 1)
        remaining -= byte_length
    _check(remaining == 0)


MAX_WEBP_DIMENSION = 16384
MAX_ENCODED_WEBP_BYTES = 128 * 1024 * 1024
MAX_DECODED_WEBP_BYTES = 2 * 1024 * 1024 * 1024
SOG_V3_OPACITY_MAX = 1.5625
SOG_BLIND_ENCODING_BYTES = {
    'u8': 1,
    'u16': 2,
    'u24': 3,
    'u32': 4,
    'unorm8': 1,
    'unorm16': 2,
    'f16': 2,
    'f32': 4,
}


def _finite_float(value, message):
    _check(isinstance(value, (int, float)) and type(value) is not bool, message)
    try:
        number = float(value)
    except OverflowError:
        _check(False, message)
    _check(math.isfinite(number), message)
    return number


def _webp_dimensions(archive, member_name):
    info = archive.getinfo(member_name)
    _check(0 < info.file_size <= MAX_ENCODED_WEBP_BYTES,
           'Compressed splat texture exceeds encoded byte limit.')
    with archive.open(info) as member:
        header = member.read(32)
    _check(len(header) >= 24 and header[:4] == b'RIFF' and header[8:12] == b'WEBP',
           'Compressed splat texture is not a valid WebP image.')
    riff_size = struct.unpack_from('<I', header, 4)[0]
    _check(riff_size >= 4 and riff_size + 8 <= info.file_size,
           'Compressed splat WebP header is truncated or invalid.')
    chunk = header[12:16]
    chunk_size = struct.unpack_from('<I', header, 16)[0]
    _check(chunk_size <= info.file_size - 20,
           'Compressed splat WebP chunk exceeds file size.')
    if chunk == b'VP8L':
        _check(len(header) >= 25 and chunk_size >= 5 and header[20] == 0x2F,
               'Compressed splat lossless WebP header is invalid.')
        bits = struct.unpack_from('<I', header, 21)[0]
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
    elif chunk == b'VP8 ':
        _check(len(header) >= 30 and chunk_size >= 10 and header[23:26] == b'\x9d\x01\x2a',
               'Compressed splat lossy WebP header is invalid.')
        raw_w, raw_h = struct.unpack_from('<HH', header, 26)
        width = raw_w & 0x3FFF
        height = raw_h & 0x3FFF
    elif chunk == b'VP8X':
        _check(len(header) >= 30 and chunk_size >= 10,
               'Compressed splat extended WebP header is invalid.')
        width = int.from_bytes(header[24:27], 'little') + 1
        height = int.from_bytes(header[27:30], 'little') + 1
    else:
        _check(False, 'Unsupported compressed splat WebP bitstream.')
    _check(1 <= width <= MAX_WEBP_DIMENSION and 1 <= height <= MAX_WEBP_DIMENSION,
           'Compressed splat WebP dimensions exceed format limits.')
    _check(width * height * 4 <= MAX_DECODED_WEBP_BYTES,
           'Compressed splat WebP decoded size exceeds memory limit.')
    return width, height


def _validate_shn_labels(archive, member_name, expected_width, expected_height, chunk_count, palette_size, labels_24bit):
    info = archive.getinfo(member_name)
    _check(0 < info.file_size <= MAX_ENCODED_WEBP_BYTES,
           'Compressed lighting labels texture exceeds encoded byte limit.')
    # Read in bounded chunks so large label textures stay within SliceReader's per-read limit.
    chunks = []
    total = 0
    chunk_limit = max(1, min(codec.CHUNK_BYTES, codec.MAX_READ_BYTES))
    with archive.open(info) as member:
        while total <= info.file_size:
            step = min(chunk_limit, info.file_size + 1 - total)
            piece = member.read(step)
            if not piece:
                break
            chunks.append(piece)
            total += len(piece)
    _check(total == info.file_size, 'Compressed lighting labels texture size mismatch.')
    raw = b''.join(chunks)

    # Decode RGB channels boundedly via PIL, OpenCV, or ctypes libwebp (fail closed if unavailable).
    rgb_array = None
    rgb_bytes = None
    try:
        from PIL import Image
        with Image.open(io.BytesIO(raw)) as img:
            _check(img.size == (expected_width, expected_height),
                   'Compressed lighting labels texture dimensions do not match header.')
            rgb = img.convert('RGB')
            try:
                import numpy as np
                rgb_array = np.asarray(rgb, dtype=np.uint8)
            except ImportError:
                rgb_bytes = rgb.tobytes()
    except ImportError:
        try:
            import cv2
            import numpy as np
            buf = np.frombuffer(raw, dtype=np.uint8)
            decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            _check(decoded is not None and decoded.ndim == 3
                   and decoded.shape[0] == expected_height
                   and decoded.shape[1] == expected_width
                   and decoded.shape[2] in (3, 4),
                   'Compressed lighting labels texture could not be decoded.')
            # OpenCV decodes BGR/BGRA; reorder to RGB.
            rgb_array = decoded[:, :, 2::-1]
        except ImportError:
            import ctypes
            import ctypes.util
            lib_name = ctypes.util.find_library('webp')
            _check(lib_name is not None,
                   'WebP decoder is unavailable to validate compressed lighting labels.')
            libwebp = ctypes.CDLL(lib_name)
            libwebp.WebPDecodeRGB.argtypes = [
                ctypes.c_char_p, ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ]
            libwebp.WebPDecodeRGB.restype = ctypes.c_void_p
            libwebp.WebPFree.argtypes = [ctypes.c_void_p]
            libwebp.WebPFree.restype = None
            w_out = ctypes.c_int(0)
            h_out = ctypes.c_int(0)
            ptr = libwebp.WebPDecodeRGB(raw, len(raw), ctypes.byref(w_out), ctypes.byref(h_out))
            _check(ptr is not None and ptr != 0,
                   'Compressed lighting labels texture could not be decoded.')
            try:
                _check(w_out.value == expected_width and h_out.value == expected_height,
                       'Compressed lighting labels texture dimensions do not match header.')
                rgb_bytes = ctypes.string_at(ptr, expected_width * expected_height * 3)
            finally:
                libwebp.WebPFree(ptr)
    except ValueError:
        raise
    except Exception:
        _check(False, 'Compressed lighting labels texture could not be decoded.')

    if rgb_array is not None:
        import numpy as np
        flat = rgb_array.reshape(-1, 3)[:chunk_count]
        labels = flat[:, 0].astype(np.uint32) | (flat[:, 1].astype(np.uint32) << 8)
        if labels_24bit:
            labels = labels | (flat[:, 2].astype(np.uint32) << 16)
        _check(int(labels.max(initial=0)) < palette_size,
               'Compressed lighting label index exceeds palette count.')
    else:
        _check(rgb_bytes is not None and len(rgb_bytes) >= chunk_count * 3,
               'Compressed lighting labels texture is truncated.')
        for i in range(chunk_count):
            base = i * 3
            label = rgb_bytes[base] | (rgb_bytes[base + 1] << 8)
            if labels_24bit:
                label |= (rgb_bytes[base + 2] << 16)
            _check(label < palette_size,
                   'Compressed lighting label index exceeds palette count.')


def _blind_field_identifier(name):
    _check(isinstance(name, str) and len(name) > 0, 'Invalid compressed blind field name.')
    _check(re.search(r'[A-Za-z0-9_]', name) is not None, 'Invalid compressed blind field identifier.')
    return re.sub(r'[^A-Za-z0-9_]', '_', name)


def license_member(name):
    return name.lower() in ('license', 'license.txt', 'license.md')


def validate_compressed(stream, extension, count):
    # Check ZIP structure and referenced texture paths before browser decoding.
    with ZipFile(stream) as archive:
        entries = archive.infolist()
        _check(1 <= len(entries) <= 100000)
        names = set()
        expanded = 0
        for entry in entries:
            name = entry.filename
            _check(name == entry.orig_filename and name not in names and not entry.is_dir()
                   and not any(c in name for c in '\\:%?#\x00') and not name.startswith('/')
                   and all(part not in ('', '.', '..') for part in name.split('/')))
            if license_member(name):
                _check(entry.file_size <= 64 * 1024, 'Compressed splat license exceeds 64 KiB.')
            deflatable = (name.endswith('.json') and entry.file_size <= codec.MAX_MANIFEST_BYTES) or license_member(name)
            _check((entry.compress_type == ZIP_STORED or (entry.compress_type == 8 and deflatable)) and not (entry.flag_bits & 1)
                   and stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG))
            names.add(name)
            expanded += entry.file_size
            _check(expanded <= max(stream.size * 20, codec.MAX_READ_BYTES))
        manifest_name = 'meta.json' if extension == 'sog' else 'lod-meta.json'
        _check(manifest_name in names and archive.getinfo(manifest_name).file_size <= codec.MAX_MANIFEST_BYTES)
        data = json.loads(archive.read(manifest_name), object_pairs_hook=codec._object, parse_constant=codec._constant)
        _check(isinstance(data, dict))
        if extension == 'ssog':
            _check(isinstance(data.get('counts'), list) and 1 <= len(data['counts']) <= 16)
        actual = data.get('count') if extension == 'sog' else data['counts'][0]
        _check(actual == count)
        metadata_files = [manifest_name] if extension == 'sog' else data['filenames']
        _check(isinstance(metadata_files, list) and 1 <= len(metadata_files) <= len(entries))
        used = {manifest_name}
        degree = 0
        for filename in metadata_files:
            _check(isinstance(filename, str))
            used.add(filename)
            _check(filename in names and filename.endswith('meta.json') and archive.getinfo(filename).file_size <= codec.MAX_MANIFEST_BYTES)
            meta = json.loads(archive.read(filename), object_pairs_hook=codec._object, parse_constant=codec._constant)
            _check(isinstance(meta, dict))
            if 'version' in meta:
                version = meta['version']
                _check(type(version) is int and version in (1, 2, 3),
                       'Unsupported compressed splat version.')
            else:
                version = None
            chunk_count = meta.get('count')
            if chunk_count is None:
                chunk_count = count if extension == 'sog' else data['counts'][0]
            _check(type(chunk_count) is int and chunk_count > 0, 'Invalid compressed splat count.')
            if 'opacity' in meta:
                _check(version == 3, 'Invalid compressed opacity metadata.')
                op = meta['opacity']
                _check(isinstance(op, dict) and 'max' in op, 'Invalid compressed opacity metadata.')
                op_max = _finite_float(op['max'], 'Invalid compressed opacity maximum.')
                _check(1.0 < op_max <= SOG_V3_OPACITY_MAX, 'Invalid compressed opacity maximum.')
            prefix = filename[:-len('meta.json')]
            has_any_texture = any(k in meta for k in ('means', 'quats', 'scales', 'sh0', 'shN', 'blind'))
            require_base_sections = version in (2, 3) or has_any_texture
            for key, expected_file_count in (('means', 2), ('quats', 1), ('scales', 1), ('sh0', 1)):
                section = meta.get(key)
                if section is None:
                    _check(not require_base_sections,
                           f'Missing required compressed splat section: {key}.')
                    continue
                _check(isinstance(section, dict))
                sec_files = section.get('files')
                _check(isinstance(sec_files, list) and len(sec_files) == expected_file_count,
                       f'Compressed splat section {key} must list exactly {expected_file_count} texture(s).')
                for texture in sec_files:
                    _check(isinstance(texture, str) and '/' not in texture and '\\' not in texture
                           and texture.endswith('.webp') and prefix + texture in names)
                    member = prefix + texture
                    w, h = _webp_dimensions(archive, member)
                    _check(w * h >= chunk_count, 'Compressed splat texture is too small for splat count.')
                    used.add(member)
            if 'shN' in meta:
                sh = meta['shN']
                _check(isinstance(sh, dict))
                bands, coeffs = sh.get('bands', 0), sh.get('coeffs', 0)
                _check(type(bands) is int and type(coeffs) is int)
                max_bands = 4 if version == 3 else 3
                bands = bands or {3: 1, 8: 2, 15: 3, 24: 4}.get(coeffs, 0)
                expected_coeffs = (bands + 1) ** 2 - 1
                _check(1 <= bands <= max_bands and coeffs in (0, expected_coeffs),
                       'Compressed lighting detail is invalid.')
                if version == 3:
                    _check('count' in sh, 'Compressed lighting palette count is required for SOG v3.')
                    palette_size = sh['count']
                    _check(type(palette_size) is int and 1 <= palette_size <= 262144 and palette_size <= chunk_count,
                           'Compressed lighting palette size is invalid.')
                elif version == 2:
                    palette_size = sh.get('count', sh.get('palette_size'))
                    _check(palette_size is not None,
                           'Compressed lighting palette count is required for SOG v2.')
                    _check(type(palette_size) is int and 1 <= palette_size <= 65536 and palette_size <= chunk_count,
                           'Compressed lighting palette size is invalid.')
                else:
                    palette_size = sh.get('count', sh.get('palette_size'))
                    if palette_size is not None:
                        _check(type(palette_size) is int and 1 <= palette_size <= 65536 and palette_size <= chunk_count,
                               'Compressed lighting palette size is invalid.')
                sh_files = sh.get('files')
                _check(isinstance(sh_files, list) and len(sh_files) == 2,
                       'Compressed lighting metadata must list centroids and labels textures.')
                for texture in sh_files:
                    _check(isinstance(texture, str) and '/' not in texture and '\\' not in texture
                           and texture.endswith('.webp') and prefix + texture in names)
                    used.add(prefix + texture)
                cw, ch = _webp_dimensions(archive, prefix + sh_files[0])
                _check(cw == 64 * expected_coeffs,
                       'Compressed lighting centroids texture width does not match SH bands.')
                if palette_size is not None:
                    _check(ch == math.ceil(palette_size / 64),
                           'Compressed lighting centroids texture height does not match palette size.')
                lw, lh = _webp_dimensions(archive, prefix + sh_files[1])
                _check(lw * lh >= chunk_count,
                       'Compressed lighting labels texture is too small for splat count.')
                effective_palette = (
                    palette_size if palette_size is not None
                    else min(ch * 64, chunk_count, 65536)
                )
                _validate_shn_labels(
                    archive, prefix + sh_files[1], lw, lh, chunk_count,
                    effective_palette, version == 3)
                degree = max(degree, min(bands, 3))
            if 'blind' in meta:
                blind = meta['blind']
                _check(version == 3 and isinstance(blind, list), 'Invalid compressed blind metadata.')
                seen_field_ids = set()
                for entry in blind:
                    _check(isinstance(entry, dict))
                    files = entry.get('files')
                    _check(isinstance(files, list) and len(files) == 1, 'Invalid compressed blind texture files.')
                    texture = files[0]
                    _check(isinstance(texture, str) and '/' not in texture and '\\' not in texture
                           and texture.endswith('.webp') and prefix + texture in names)
                    member = prefix + texture
                    bw, bh = _webp_dimensions(archive, member)
                    _check(bw * bh >= chunk_count, 'Compressed blind texture is too small for splat count.')
                    used.add(member)
                    fields = entry.get('fields')
                    _check(isinstance(fields, list) and len(fields) >= 1, 'Invalid compressed blind fields.')
                    total_bytes = 0
                    for field in fields:
                        _check(isinstance(field, dict))
                        field_id = _blind_field_identifier(field.get('name'))
                        _check(field_id not in seen_field_ids, 'Duplicate or colliding compressed blind field identifier.')
                        seen_field_ids.add(field_id)
                        encoding = field.get('type')
                        _check(isinstance(encoding, str) and encoding in SOG_BLIND_ENCODING_BYTES,
                               'Unsupported compressed blind field encoding.')
                        total_bytes += SOG_BLIND_ENCODING_BYTES[encoding]
                        if 'range' in field:
                            _check(encoding in ('unorm8', 'unorm16'),
                                   'Compressed blind range is only valid for unorm encodings.')
                            field_range = field['range']
                            _check(isinstance(field_range, list) and len(field_range) == 2,
                                   'Invalid compressed blind field range.')
                            rmin = _finite_float(field_range[0], 'Invalid compressed blind field range.')
                            rmax = _finite_float(field_range[1], 'Invalid compressed blind field range.')
                            _check(rmin < rmax, 'Invalid compressed blind field range.')
                    _check(total_bytes <= 4, 'Compressed blind texture exceeds 4 bytes per texel.')
        _check(used | {name for name in names if license_member(name)} == names, 'Unreferenced files cannot be published inside compressed splats.')
        return degree
