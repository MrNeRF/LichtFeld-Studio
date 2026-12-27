import gzip
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED


def rewrite_chapter(data, kind, change):
    """Mutate semantic data while maintaining valid native container checksums."""
    data = bytearray(data)
    head_offset = next(offset for offset in (4096, 8192) if data[offset:offset+8] == b'LFSHEAD\0')
    commit_offset = struct.unpack_from('<Q', data, head_offset + 80)[0]
    index_offset, index_size = struct.unpack_from('<QQ', data, commit_offset + 136)
    count = struct.unpack_from('<Q', data, index_offset + 16)[0]
    row_offset = next(index_offset+64+i*96 for i in range(count) if data[index_offset+64+i*96:index_offset+68+i*96] == kind)
    header_offset, payload_offset, size = struct.unpack_from('<QQQ', data, row_offset + 32)
    value = json.loads(data[payload_offset:payload_offset+size])
    change(value)
    payload = json.dumps(value, separators=(',',':')).encode()
    assert len(payload) <= size
    payload = payload.ljust(size,b' ')
    data[payload_offset:payload_offset+size] = payload
    checksum = codec._crc(payload)
    struct.pack_into('<I',data,row_offset+72,checksum)
    struct.pack_into('<I',data,header_offset+56,checksum)
    checksum = codec._crc(data[header_offset:header_offset+60])
    struct.pack_into('<I',data,header_offset+60,checksum)
    struct.pack_into('<I',data,row_offset+76,checksum)
    checksum = codec._crc(data[index_offset:index_offset+index_size])
    struct.pack_into('<II',data,commit_offset+160,checksum,checksum)
    checksum = codec._crc(data[commit_offset:commit_offset+252])
    struct.pack_into('<I',data,commit_offset+252,checksum)
    struct.pack_into('<I',data,head_offset+104,checksum)
    struct.pack_into('<I',data,head_offset+4092,codec._crc(data[head_offset:head_offset+4092]))
    return bytes(data)


class PortableProjectTests(unittest.TestCase):
    def fixture(self, format='sog'):
        return (FIXTURES / ('portable-'+format+'.licht')).read_bytes()

    def test_custom_shader_clip_is_rejected_even_in_valid_container(self):
        changed = rewrite_chapter(self.fixture(), b'SEQR', lambda chapter: chapter['timeline'].update(
            reveal_clip={'effect': 12, 'shader_id': '11111111-1111-4111-8111-111111111111'}))
        with self.assertRaisesRegex(ValueError, 'Custom shader clips'):
            codec.ProjectFile(io.BytesIO(changed))

    def test_real_native_exports_keep_compression_and_hdr(self):
        for format in ('ply','sog','ssog'):
            with self.subTest(format=format):
                project = codec.ProjectFile(io.BytesIO(self.fixture(format)))
                self.assertEqual(project.manifest['nodes'][0]['count'],64)
                self.assertTrue(project.manifest['nodes'][0]['file'].endswith('.'+format))
                output = io.BytesIO()
                project.copy_node(0,output)
                self.assertTrue(output.getvalue().startswith(b'ply\n' if format == 'ply' else b'PK'))
                output = io.BytesIO()
                project.copy_environment(output)
                self.assertTrue(output.getvalue().startswith(b'LFSENV1\0'))
                self.assertNotIn(b'CKPT', project.chapters)
                self.assertEqual(project.chapters[b'EDTR']['open_files'],[])
                self.assertIsNone(project.chapters[b'PROJ']['dataset_reference_uuid'])

    def test_native_camera_path_and_multiple_objects(self):
        project = codec.ProjectFile(io.BytesIO(self.fixture('multi')))
        self.assertEqual(len(project.manifest['nodes']), 2)
        self.assertIn('environment', project.manifest)
        sequencer = project.chapters[b'SEQR']
        self.assertEqual(len(sequencer['timeline']['keyframes']), 2)
        self.assertEqual(sequencer['loop_mode'], 'ping_pong')
        self.assertEqual(sequencer['playback_speed'], 1.5)
        self.assertEqual(sequencer['ply_sequences'], [])

    def test_tampered_embedded_bytes_fail_integrity(self):
        stream=io.BytesIO(self.fixture())
        project=codec.ProjectFile(stream)
        offset=project._nodes[0]['offset']+100
        stream.seek(offset); byte=stream.read(1)
        stream.seek(offset); stream.write(bytes([byte[0]^1]))
        with self.assertRaisesRegex(ValueError,'checksum'):
            project.copy_node(0,io.BytesIO())

    def test_editor_buffers_are_rejected_even_with_valid_checksums(self):
        data=rewrite_chapter(self.fixture(),b'EDTR',lambda value:value.update(open_files=[{'buffer':'private'}]))
        with self.assertRaisesRegex(ValueError,'Editor'):
            codec.ProjectFile(io.BytesIO(data))

    def test_dataset_reference_is_rejected_even_with_valid_checksums(self):
        data=rewrite_chapter(self.fixture(),b'PROJ',lambda value:value.update(dataset_reference_uuid='00000000-0000-4000-8000-000000000001'))
        with self.assertRaisesRegex(ValueError,'Training'):
            codec.ProjectFile(io.BytesIO(data))

    def test_absolute_asset_reference_is_rejected(self):
        def absolute(value): value['references'][0]['locator']['absolute_fallback']='/private/file'
        data=rewrite_chapter(self.fixture(),b'REFS',absolute)
        with self.assertRaises(ValueError):codec.ProjectFile(io.BytesIO(data))

    def test_unreferenced_history_bytes_are_rejected(self):
        with self.assertRaises(ValueError):codec.ProjectFile(io.BytesIO(self.fixture()+b'CKPT private history'))

    def test_missing_compatibility_gate_is_rejected(self):
        data=bytearray(self.fixture())
        offset=next(offset for offset in (4096,8192) if data[offset:offset+8]==b'LFSHEAD\0')
        commit=struct.unpack_from('<Q',data,offset+80)[0]
        data[commit+192:commit+208]=bytes(16)
        checksum=codec._crc(data[commit:commit+252])
        struct.pack_into('<I',data,commit+252,checksum)
        struct.pack_into('<I',data,offset+104,checksum)
        struct.pack_into('<I',data,offset+4092,codec._crc(data[offset:offset+4092]))
        with self.assertRaisesRegex(ValueError,'compatibility'):codec.ProjectFile(io.BytesIO(data))

    def test_asset_ranges_cannot_escape_container(self):
        stream=codec.SliceReader(io.BytesIO(b'privatePUBLICprivate'),7,6)
        self.assertEqual(stream.read(100),b'PUBLIC')
        with self.assertRaises(ValueError):stream.seek(-1)
        with self.assertRaises(ValueError):stream.seek(7)

    def test_compressed_license_members(self):
        cases = (
            ('sog', 'license.txt', ZIP_STORED, b'License: Example', True),
            ('sog', 'LICENSE.md', ZIP_DEFLATED, b'License: Example', True),
            ('ssog', 'license', ZIP_STORED, b'License: Example', True),
            ('sog', 'sub/license.txt', ZIP_STORED, b'License: Example', 'Unreferenced files'),
            ('sog', 'license.txt', ZIP_STORED, b'x' * (64 * 1024 + 1), 'exceeds 64 KiB'),
            ('sog', 'readme.txt', ZIP_STORED, b'Unreferenced', 'Unreferenced files'),
        )
        with tempfile.TemporaryDirectory() as directory:
            for index, (extension, name, compression, content, accepted) in enumerate(cases):
                with self.subTest(extension=extension, name=name, accepted=accepted):
                    path = Path(directory) / f'{index}.{extension}'
                    manifest = 'meta.json' if extension == 'sog' else 'lod-meta.json'
                    metadata = {'count': 1} if extension == 'sog' else {
                        'counts': [1], 'filenames': ['lod-meta.json']}
                    with ZipFile(path, 'w') as archive:
                        archive.writestr(manifest, json.dumps(metadata))
                        archive.writestr(name, content, compress_type=compression)
                    payload = path.read_bytes()
                    stream = codec.SliceReader(io.BytesIO(payload), 0, len(payload))
                    if accepted is True:
                        self.assertEqual(codec.validate_compressed(stream, extension, 1), 0)
                    else:
                        with self.assertRaisesRegex(ValueError, accepted):
                            codec.validate_compressed(stream, extension, 1)

from lfs_plugins import portable_project as codec
FIXTURES = Path(__file__).parents[1] / "data"
NATIVE_SPZ = Path(__file__).parents[1] / "data" / "spz"


def test_large_ply_header_still_requires_matching_payload_size():
    count = 200_000_000
    properties = codec.codec._properties(0)
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex " + str(count) + "\n" +
              "".join("property float " + name + "\n" for name in properties) + "end_header\n").encode()
    size = len(header) + count * len(properties) * 4
    assert codec.codec._ply_header(io.BytesIO(header), size) == (count, 0)
    with unittest.TestCase().assertRaisesRegex(ValueError, "size does not match"):
        codec.codec._ply_header(io.BytesIO(header), size - 1)


def test_invalid_publication_reports_validation_error():
    source = (FIXTURES / 'portable-ply.licht').read_bytes()
    for publication in (None, {}, {'count': 1}):
        data = rewrite_chapter(source, b'SCNG',
                               lambda graph: graph['nodes'][0].update(publication=publication))
        with unittest.TestCase().assertRaises(ValueError):
            codec.ProjectFile(io.BytesIO(data))


def test_gallery_publishing_corpus():
    expected = json.loads((FIXTURES / 'gallery_publishing' / 'expected.json').read_text())
    messages = {
        'history': 'Project history is excluded',
        'training': 'Training sources',
        'unreferenced_asset': 'Unreferenced embedded assets',
        'degree': 'Published lighting detail exceeds',
        'unreferenced_member': 'Unreferenced files',
        'license_size': 'license exceeds 64 KiB',
        'compressed_texture': 'Invalid portable LichtFeld project',
        'manifest_count': 'Invalid portable LichtFeld project',
        'spz_flags': 'SPZ flags are invalid',
        'spz_extension': 'SPZ coordinate extension is invalid',
        'spz_version': 'container version 4',
        'spz_legacy': 'Not an SPZ payload',
    }
    for name, item in expected.items():
        data = (FIXTURES / 'gallery_publishing' / name).read_bytes()
        if item.get('reason') == 'compressed_texture':
            with ZipFile(io.BytesIO(data)) as archive:
                assert archive.getinfo('texture.webp').compress_type == ZIP_DEFLATED
        if item.get('reason') == 'manifest_count':
            with ZipFile(io.BytesIO(data)) as archive:
                assert json.loads(archive.read('meta.json'))['count'] != 1

        def validate():
            suffix = name.rsplit('.', 1)[1]
            stream = io.BytesIO(data)
            if suffix == 'licht':
                project = codec.ProjectFile(stream)
                assert project.manifest['format'] == 'lichtfeld-gallery'
                for index in range(len(project.manifest['nodes'])):
                    project.copy_node(index, io.BytesIO())
                if 'environment' in project.manifest:
                    project.copy_environment(io.BytesIO())
            elif suffix == 'spz':
                codec.validate_spz(codec.SliceReader(stream, 0, len(data)), 64)
            else:
                codec.validate_compressed(codec.SliceReader(stream, 0, len(data)), suffix, 1)

        with unittest.TestCase().subTest(name=name):
            if item['verdict'] == 'accept':
                validate()
            else:
                try:
                    validate()
                except ValueError as error:
                    assert messages[item['reason']] in str(error), name
                else:
                    raise AssertionError(f'{name} unexpectedly accepted')


def test_gallery_publishing_zip_timestamps_are_fixed():
    corpus = FIXTURES / 'gallery_publishing'
    for name in ('license_case.sog', 'valid_ssog_license.licht'):
        if name.endswith('.licht'):
            project = codec.ProjectFile(io.BytesIO((corpus / name).read_bytes()))
            output = io.BytesIO()
            project.copy_node(0, output)
            stream = output
        else:
            stream = corpus / name
        with ZipFile(stream) as archive:
            for member in archive.infolist():
                assert member.date_time == (1980, 1, 1, 0, 0, 0)


def test_gallery_publishing_compressed_projects_keep_native_textures():
    corpus = FIXTURES / 'gallery_publishing'
    for name in ('valid_sog_environment.licht', 'valid_ssog_license.licht'):
        project = codec.ProjectFile(io.BytesIO((corpus / name).read_bytes()))
        output = io.BytesIO()
        project.copy_node(0, output)
        with ZipFile(io.BytesIO(output.getvalue())) as archive:
            assert any(member.endswith('.webp') for member in archive.namelist()), name


def _validate(payload, count):
    return codec.validate_spz(codec.SliceReader(io.BytesIO(payload), 0, len(payload)), count)


def _spz_v4(count, sh_degree=0, *, flags=0, coord=None, unknown_ext=None, compressed=None):
    expected = codec.spz_stream_sizes(count, sh_degree)
    streams = len(expected)
    extensions = b''
    if unknown_ext is not None:
        extensions += struct.pack('<II', 0xDEAD0001, len(unknown_ext)) + unknown_ext
        flags |= 2
    if coord is not None:
        extensions += struct.pack('<II I', 0xADBE0003, 4, coord)
        flags |= 2
    toc_offset = 32 + len(extensions)
    header = struct.pack('<III BBBB I 12s', 0x5053474e, 4, count, sh_degree, 12, flags, streams, toc_offset, b'\x00' * 12)
    if compressed is None:
        compressed = [1] * streams
    toc = b''.join(struct.pack('<QQ', size, expected[i]) for i, size in enumerate(compressed))
    payload = b''.join(bytes(size) for size in compressed)
    return header + extensions + toc + payload


class SpzPortableValidationTests(unittest.TestCase):
    def test_v4_header_count_degree_aa_and_coordinate_extension(self):
        payload = _spz_v4(64, 2, flags=1, coord=6)
        self.assertEqual(_validate(payload, 64), 2)
        self.assertEqual(_validate(_spz_v4(8, 0, coord=0), 8), 0)

    def test_exact_stream_counts_for_sh0_and_sh3(self):
        self.assertEqual(codec.spz_stream_sizes(64, 0), [576, 64, 192, 192, 256])
        self.assertEqual(len(codec.spz_stream_sizes(64, 0)), 5)
        self.assertEqual(codec.spz_stream_sizes(4096, 3)[-1], 4096 * 15 * 3)
        self.assertEqual(len(codec.spz_stream_sizes(4096, 3)), 6)
        self.assertEqual(_validate(_spz_v4(8, 0), 8), 0)
        self.assertEqual(_validate(_spz_v4(8, 3), 8), 3)

    def test_rejects_wrong_stream_count_and_uncompressed_toc(self):
        payload = bytearray(_spz_v4(8, 0))
        payload[15] = 1
        with self.assertRaises(ValueError):
            _validate(bytes(payload), 8)
        payload = bytearray(_spz_v4(8, 0))
        struct.pack_into('<Q', payload, 40, 10**12)
        with self.assertRaises(ValueError):
            _validate(bytes(payload), 8)
        payload = bytearray(_spz_v4(8, 0))
        struct.pack_into('<Q', payload, 32, 0)
        with self.assertRaises(ValueError):
            _validate(bytes(payload), 8)

    def test_rejects_count_mismatch_unknown_version_truncated_and_legacy_gzip(self):
        payload = _spz_v4(8, 0)
        with self.assertRaises(ValueError):
            _validate(payload, 9)
        broken = bytearray(payload)
        struct.pack_into('<I', broken, 4, 99)
        with self.assertRaises(ValueError):
            _validate(bytes(broken), 8)
        with self.assertRaises(ValueError):
            _validate(payload[:20], 8)
        gzipped = gzip.compress(struct.pack('<III BBB x', 0x5053474e, 3, 8, 1, 12, 1))
        with self.assertRaises(ValueError):
            _validate(gzipped, 8)

    def test_rejects_unknown_coordinate_duplicate_coord_and_flag_mismatch(self):
        with self.assertRaises(ValueError):
            _validate(_spz_v4(8, 0, coord=99), 8)
        dup = _spz_v4(8, 0, coord=6)
        extra = struct.pack('<II I', 0xADBE0003, 4, 4)
        toc = 32 + 12
        patched = bytearray(dup)
        patched[16:20] = struct.pack('<I', toc + len(extra))
        patched = patched[:toc] + extra + patched[toc:]
        with self.assertRaises(ValueError):
            _validate(bytes(patched), 8)
        flagged = bytearray(_spz_v4(8, 0))
        flagged[14] = 2
        with self.assertRaises(ValueError):
            _validate(bytes(flagged), 8)

    def test_skips_unknown_extensions_without_materializing_payload(self):
        blob = b'\x11' * 4096
        payload = _spz_v4(8, 1, unknown_ext=blob, coord=4)
        self.assertEqual(_validate(payload, 8), 1)

    def test_highly_compressed_exact_toc_is_accepted(self):
        count = 1_000_000
        payload = _spz_v4(count, 0)
        uncompressed = sum(codec.spz_stream_sizes(count, 0))
        self.assertGreater(uncompressed, 8 * 1024 * 1024)
        self.assertGreater(uncompressed / len(payload), 20)
        self.assertEqual(_validate(payload, count), 0)

    def test_native_writer_fixtures_validate(self):
        for name, count, degree in [('native-v4.spz', 64, 0), ('reference-sh3-v4.spz', 4096, 3)]:
            data = (NATIVE_SPZ / name).read_bytes()
            self.assertEqual(_validate(data, count), degree, name)
        # Native writer emits one Adobe coordinate record before the TOC.
        data = bytearray((NATIVE_SPZ / 'reference-sh3-v4.spz').read_bytes())
        self.assertEqual(struct.unpack_from('<I', data, 32)[0], 0xADBE0003)
        for coordinate in (0, 4, 6, 9, 14, 16):
            struct.pack_into('<I', data, 40, coordinate)
            self.assertEqual(_validate(bytes(data), 4096), 3)

    def test_does_not_require_python_zstd(self):
        self.assertFalse(hasattr(codec, 'zstd') or hasattr(codec, 'zstandard'))


def _minimal_vp8l_webp(width, height):
    """Build a valid minimal VP8L RIFF/WEBP header for bounded validator tests."""
    bits = ((width - 1) & 0x3FFF) | (((height - 1) & 0x3FFF) << 14)
    payload = b'\x2f' + struct.pack('<I', bits) + b'\x00' * 4
    vp8l = b'VP8L' + struct.pack('<I', len(payload)) + payload
    return b'RIFF' + struct.pack('<I', 4 + len(vp8l)) + b'WEBP' + vp8l


def _lossless_rgba_webp(width, height, pixels=None):
    """Encode a real lossless RGBA WebP image using PIL, OpenCV, or libwebp."""
    rgba = bytearray(width * height * 4)
    rgba[3::4] = b'\xff' * (width * height)
    if pixels is not None:
        for index, (r, g, b, a) in pixels.items():
            off = index * 4
            rgba[off:off + 4] = bytes((r, g, b, a))
    try:
        from PIL import Image
        buf = io.BytesIO()
        Image.frombytes('RGBA', (width, height), bytes(rgba)).save(
            buf, format='WEBP', lossless=True,
        )
        return buf.getvalue()
    except (ImportError, KeyError, ValueError, OSError):
        pass
    try:
        import cv2
        import numpy as np
        arr = np.frombuffer(rgba, dtype=np.uint8).reshape((height, width, 4))
        bgra = arr[:, :, [2, 1, 0, 3]]
        ok, buf = cv2.imencode('.webp', bgra, [cv2.IMWRITE_WEBP_QUALITY, 101])
        assert ok
        return buf.tobytes()
    except (ImportError, KeyError, ValueError, OSError):
        pass
    import ctypes
    import ctypes.util
    lib_name = ctypes.util.find_library('webp')
    if lib_name is None:
        raise RuntimeError('No WebP encoder available (PIL, cv2, or libwebp)')
    libwebp = ctypes.CDLL(lib_name)
    libwebp.WebPEncodeLosslessRGBA.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    libwebp.WebPEncodeLosslessRGBA.restype = ctypes.c_size_t
    libwebp.WebPFree.argtypes = [ctypes.c_void_p]
    libwebp.WebPFree.restype = None
    out_ptr = ctypes.c_void_p()
    size = libwebp.WebPEncodeLosslessRGBA(
        bytes(rgba), width, height, width * 4, ctypes.byref(out_ptr),
    )
    assert size > 0 and out_ptr.value
    try:
        return ctypes.string_at(out_ptr.value, size)
    finally:
        libwebp.WebPFree(out_ptr)


def _make_sog_zip(meta, textures):
    buf = io.BytesIO()
    with ZipFile(buf, 'w') as archive:
        archive.writestr('meta.json', json.dumps(meta))
        for name, data in textures.items():
            archive.writestr(name, data, compress_type=ZIP_STORED)
    raw = buf.getvalue()
    return codec.SliceReader(io.BytesIO(raw), 0, len(raw))


class SogV3PortableValidationTests(unittest.TestCase):
    def _base_v3(self, count=64, width=8, height=8):
        tex = _minimal_vp8l_webp(width, height)
        meta = {
            'version': 3,
            'count': count,
            'means': {'mins': [0, 0, 0], 'maxs': [1, 1, 1], 'files': ['means_l.webp', 'means_u.webp']},
            'scales': {'codebook': [0.0], 'files': ['scales.webp']},
            'quats': {'files': ['quats.webp']},
            'sh0': {'codebook': [0.0], 'files': ['sh0.webp']},
        }
        files = {
            'means_l.webp': tex,
            'means_u.webp': tex,
            'scales.webp': tex,
            'quats.webp': tex,
            'sh0.webp': tex,
        }
        return meta, files

    def test_valid_sog_v3_with_opacity_blind_and_24bit_shn(self):
        meta, files = self._base_v3(count=64, width=8, height=8)
        meta['opacity'] = {'max': 1.5625}
        meta['shN'] = {
            'count': 64,
            'bands': 3,
            'codebook': [0.0],
            'files': ['shN_centroids.webp', 'shN_labels.webp'],
        }
        files['shN_centroids.webp'] = _minimal_vp8l_webp(64 * 15, 1)
        files['shN_labels.webp'] = _lossless_rgba_webp(8, 8)
        meta['blind'] = [
            {
                'files': ['blind_0.webp'],
                'fields': [
                    {'name': 'segment', 'type': 'u16'},
                    {'name': 'depth', 'type': 'unorm16', 'range': [0.1, 42.0]},
                ],
            }
        ]
        files['blind_0.webp'] = _minimal_vp8l_webp(8, 8)
        self.assertEqual(codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 64), 3)

    def test_distinguishes_missing_version_from_explicit_null(self):
        meta = {'count': 1}
        self.assertEqual(codec.validate_compressed(_make_sog_zip(meta, {}), 'sog', 1), 0)
        with self.assertRaisesRegex(ValueError, 'Unsupported compressed splat version'):
            codec.validate_compressed(_make_sog_zip({'version': None, 'count': 1}, {}), 'sog', 1)
        with self.assertRaisesRegex(ValueError, 'Unsupported compressed splat version'):
            codec.validate_compressed(_make_sog_zip({'version': 4, 'count': 1}, {}), 'sog', 1)

    def test_opacity_bounds_and_huge_int_overflow_guard(self):
        for bad_max in (0.5, 1.0, 1.5626, True, 10 ** 400):
            meta, files = self._base_v3()
            meta['opacity'] = {'max': bad_max}
            with self.subTest(bad_max=bad_max):
                with self.assertRaisesRegex(ValueError, 'opacity'):
                    codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 64)
        # Opacity block is v3-only.
        meta, files = self._base_v3()
        meta['version'] = 2
        meta['opacity'] = {'max': 1.5}
        with self.assertRaisesRegex(ValueError, 'opacity'):
            codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 64)

    def test_blind_validation_headers_dimensions_collisions_and_ranges(self):
        # Colliding normalized shader identifiers ('a-b' vs 'a_b') must fail.
        meta, files = self._base_v3()
        meta['blind'] = [{
            'files': ['blind_0.webp'],
            'fields': [{'name': 'a-b', 'type': 'u8'}, {'name': 'a_b', 'type': 'u8'}],
        }]
        files['blind_0.webp'] = _minimal_vp8l_webp(8, 8)
        with self.assertRaisesRegex(ValueError, 'Duplicate or colliding'):
            codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 64)

        # Empty / punctuation-only identifier ('--') must fail.
        meta, files = self._base_v3()
        meta['blind'] = [{'files': ['blind_0.webp'], 'fields': [{'name': '--', 'type': 'u8'}]}]
        files['blind_0.webp'] = _minimal_vp8l_webp(8, 8)
        with self.assertRaisesRegex(ValueError, 'blind field identifier'):
            codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 64)

        # Huge integer in blind range must not leak OverflowError.
        meta, files = self._base_v3()
        meta['blind'] = [{
            'files': ['blind_0.webp'],
            'fields': [{'name': 'depth', 'type': 'unorm8', 'range': [0, 10 ** 400]}],
        }]
        files['blind_0.webp'] = _minimal_vp8l_webp(8, 8)
        with self.assertRaisesRegex(ValueError, 'blind field range'):
            codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 64)

        # Invalid WebP header or undersized blind texture must fail.
        meta, files = self._base_v3()
        meta['blind'] = [{'files': ['blind_0.webp'], 'fields': [{'name': 'seg', 'type': 'u8'}]}]
        files['blind_0.webp'] = b'not-a-webp'
        with self.assertRaisesRegex(ValueError, 'WebP'):
            codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 64)

        files['blind_0.webp'] = _minimal_vp8l_webp(4, 4)
        with self.assertRaisesRegex(ValueError, 'too small'):
            codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 64)

    def test_v3_shn_requires_count_and_exact_centroid_dimensions(self):
        # Missing count in v3 shN must fail.
        meta, files = self._base_v3()
        meta['shN'] = {'bands': 1, 'codebook': [0.0], 'files': ['shN_centroids.webp', 'shN_labels.webp']}
        files['shN_centroids.webp'] = _minimal_vp8l_webp(64 * 3, 1)
        files['shN_labels.webp'] = _lossless_rgba_webp(8, 8)
        with self.assertRaisesRegex(ValueError, 'palette count is required'):
            codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 64)

        # Wrong centroid width or height must fail.
        meta['shN']['count'] = 64
        files['shN_centroids.webp'] = _minimal_vp8l_webp(64 * 8, 1)
        with self.assertRaisesRegex(ValueError, 'centroids texture width'):
            codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 64)

        files['shN_centroids.webp'] = _minimal_vp8l_webp(64 * 3, 2)
        with self.assertRaisesRegex(ValueError, 'centroids texture height'):
            codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 64)

        # v3 accepts 4-band SH (clamped to degree 3 for Studio).
        meta['shN'] = {'count': 64, 'bands': 4, 'codebook': [0.0], 'files': ['shN_centroids.webp', 'shN_labels.webp']}
        files['shN_centroids.webp'] = _minimal_vp8l_webp(64 * 24, 1)
        self.assertEqual(codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 64), 3)

    def test_shn_labels_decoded_bounds_and_mandatory_sections(self):
        # Count = 5 on a 4x4 texture (11 padding texels) with 1-entry palette.
        meta, files = self._base_v3(count=5, width=4, height=4)
        meta['shN'] = {'count': 1, 'bands': 1, 'codebook': [0.0], 'files': ['shN_centroids.webp', 'shN_labels.webp']}
        files['shN_centroids.webp'] = _minimal_vp8l_webp(64 * 3, 1)

        # Valid label (0,0,0) on active splats + arbitrary (255,255,255) on padding texel 5 -> accepted!
        files['shN_labels.webp'] = _lossless_rgba_webp(4, 4, {0: (0, 0, 0, 255), 5: (255, 255, 255, 255)})
        self.assertEqual(codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 5), 1)

        # Invalid active label (1,0,0) -> label=1 >= count(1) -> rejected!
        files['shN_labels.webp'] = _lossless_rgba_webp(4, 4, {0: (1, 0, 0, 255)})
        with self.assertRaisesRegex(ValueError, 'label index exceeds palette count'):
            codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 5)

        # Invalid 24-bit active label (0,0,1) -> label=65536 >= count(1) -> rejected!
        files['shN_labels.webp'] = _lossless_rgba_webp(4, 4, {4: (0, 0, 1, 255)})
        with self.assertRaisesRegex(ValueError, 'label index exceeds palette count'):
            codec.validate_compressed(_make_sog_zip(meta, files), 'sog', 5)

        # Empty shN.files must be rejected.
        meta_empty, files_empty = self._base_v3(count=5, width=4, height=4)
        meta_empty['shN'] = {'count': 1, 'bands': 1, 'codebook': [0.0], 'files': []}
        with self.assertRaisesRegex(ValueError, 'centroids and labels'):
            codec.validate_compressed(_make_sog_zip(meta_empty, files_empty), 'sog', 5)

        # Missing mandatory base section ('quats') on v3 must be rejected.
        meta_missing, files_missing = self._base_v3(count=5, width=4, height=4)
        del meta_missing['quats']
        del files_missing['quats.webp']
        with self.assertRaisesRegex(ValueError, 'Missing required compressed splat section: quats'):
            codec.validate_compressed(_make_sog_zip(meta_missing, files_missing), 'sog', 5)

        # v2 with count=5, omitted shN.count, and label 63 must be rejected (matches native reader).
        meta_v2, files_v2 = self._base_v3(count=5, width=4, height=4)
        meta_v2['version'] = 2
        meta_v2['shN'] = {'bands': 1, 'codebook': [0.0], 'files': ['shN_centroids.webp', 'shN_labels.webp']}
        files_v2['shN_centroids.webp'] = _minimal_vp8l_webp(64 * 3, 1)
        files_v2['shN_labels.webp'] = _lossless_rgba_webp(4, 4, {0: (63, 0, 0, 255)})
        with self.assertRaisesRegex(ValueError, 'palette count is required'):
            codec.validate_compressed(_make_sog_zip(meta_v2, files_v2), 'sog', 5)

    def test_shn_labels_chunked_read_above_slice_reader_limit(self):
        # Verify SliceReader succeeds when shN_labels.webp exceeds MAX_READ_BYTES.
        import random
        rng = random.Random(12345)
        meta_big, files_big = self._base_v3(count=64 * 64, width=64, height=64)
        meta_big['shN'] = {
            'count': 4096, 'bands': 1, 'codebook': [0.0],
            'files': ['shN_centroids.webp', 'shN_labels.webp'],
        }
        files_big['shN_centroids.webp'] = _minimal_vp8l_webp(64 * 3, 64)
        # Random low-compressibility labels so encoded WebP exceeds 4 KiB.
        pixels = {
            i: (rng.randrange(256), rng.randrange(16), 0, 255)
            for i in range(64 * 64)
        }
        files_big['shN_labels.webp'] = _lossless_rgba_webp(64, 64, pixels)
        self.assertGreater(len(files_big['shN_labels.webp']), 4096)
        big_stream = _make_sog_zip(meta_big, files_big)
        orig_max = codec.codec.MAX_READ_BYTES
        orig_chunk = codec.codec.CHUNK_BYTES
        try:
            codec.codec.CHUNK_BYTES = 1024
            codec.codec.MAX_READ_BYTES = 4096
            self.assertEqual(codec.validate_compressed(big_stream, 'sog', 64 * 64), 1)
        finally:
            codec.codec.MAX_READ_BYTES = orig_max
            codec.codec.CHUNK_BYTES = orig_chunk
