# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contracts for tools/generate_ptx_inventory.py on synthetic ELF and PE images."""

import contextlib
import hashlib
import importlib.util
import io
import json
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("generate_ptx_inventory", ROOT / "tools/generate_ptx_inventory.py")
inv = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = inv
_SPEC.loader.exec_module(inv)

PTX, CUBIN = 1, 2
COMPRESSED = 0x2000


def entry(kind, arch, payload=b"x" * 24, flags=0x11, uncompressed=None, header_size=64, compressed=None):
    if flags & COMPRESSED:
        compressed = len(payload) if compressed is None else compressed
        uncompressed = len(payload) * 4 if uncompressed is None else uncompressed
    header = struct.pack("<HHIQIIHHIIIQQQ", kind, 0x0101, header_size, len(payload),
                         compressed or 0, 0, 0, 0, arch, 0, 0, flags, 0, uncompressed or 0)
    return header + b"\0" * (header_size - 64) + payload


def container(*entries, version=1, header_size=16, fat_size=None):
    body = b"".join(entries)
    size = len(body) if fat_size is None else fat_size
    return struct.pack("<IHHQ", inv.CONTAINER_MAGIC, version, header_size, size) + body


def ptx_container(arch=75, payload=b"p" * 40, **kwargs):
    return container(entry(PTX, arch, payload, **kwargs))


def elf(sections, executable=False, e_type=inv.ET_DYN, address_bias=0x200000):
    """Minimal ELF64 image. sections: [(name, data, sh_type, sh_flags)]."""
    phdrs = struct.pack("<IIQQQQQQ", inv.PT_INTERP, 4, 0, 0, 0, 0, 0, 1) if executable else b""
    body = bytearray(b"\0" * 64 + phdrs)
    names = bytearray(b"\0")
    headers = [struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    for name, data, sh_type, sh_flags in sections:
        while len(body) % 8:
            body.append(0)
        offset = len(body)
        body += data
        name_offset = len(names)
        names += name + b"\0"
        headers.append(struct.pack("<IIQQQQIIQQ", name_offset, sh_type, sh_flags, offset + address_bias,
                                   offset, len(data), 0, 0, 8, 0))
    shstr_name = len(names)
    names += b".shstrtab\0"
    shstr_offset = len(body)
    body += names
    headers.append(struct.pack("<IIQQQQIIQQ", shstr_name, inv.SHT_STRTAB, 0, 0, shstr_offset, len(names),
                               0, 0, 1, 0))
    while len(body) % 8:
        body.append(0)
    shoff = len(body)
    body += b"".join(headers)
    struct.pack_into("<4sBBBB8sHHIQQQIHHHHHH", body, 0, b"\x7fELF", 2, 1, 1, 0, b"\0" * 8, e_type, 62, 1, 0,
                     64 if executable else 0, shoff, 0, 64, 56, 1 if executable else 0, 64, len(headers),
                     len(headers) - 1)
    return bytes(body)


def fatbin_elf(*containers, executable=False, relfatbin=b""):
    sections = [(b".nv_fatbin", b"".join(containers), inv.SHT_PROGBITS, inv.SHF_ALLOC)]
    if relfatbin:
        sections.append((b"__nv_relfatbin", relfatbin, inv.SHT_PROGBITS, inv.SHF_ALLOC))
    return elf(sections, executable=executable)


def pe(section_name, data, virtual_size=None, raw_padding=b"", dll=True, magic=inv.PE32_PLUS,
       characteristics=0x40000040):
    raw = data + raw_padding
    lfanew = 0x80
    optional_size = 240
    table = lfanew + 24 + optional_size
    raw_offset = (table + 40 + 0x1FF) & ~0x1FF
    image = bytearray(raw_offset + len(raw))
    image[0:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, lfanew)
    image[lfanew:lfanew + 4] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", image, lfanew + 4, 0x8664, 1, 0, 0, 0, optional_size,
                     0x2022 if dll else 0x0022)
    struct.pack_into("<H", image, lfanew + 24, magic)
    struct.pack_into("<I", image, lfanew + 24 + 56, 0x1000 + ((len(raw) + 0xFFF) & ~0xFFF))
    struct.pack_into("<8sIIIIIIHHI", image, table, section_name,
                     len(data) if virtual_size is None else virtual_size, 0x1000, len(raw), raw_offset,
                     0, 0, 0, 0, characteristics)
    image[raw_offset:] = raw
    return bytes(image)


def scan(data, arch=75, suffix=".so"):
    with tempfile.TemporaryDirectory(prefix="ptx_test_") as directory:
        path = Path(directory) / f"image{suffix}"
        path.write_bytes(data)
        return inv.scan_file(path, arch)


class ContainerWalkTest(unittest.TestCase):
    def test_pe_linker_zero_padding_gaps_are_skipped(self):
        first = ptx_container(payload=b"a" * 40)
        parts = [first]
        for gap in (8, 16, 32, 64):
            parts.append(b"\0" * gap)
            parts.append(ptx_container(payload=bytes([gap]) * 40))
        image, result, _, _ = scan(pe(inv.PE_FATBIN, b"".join(parts)), suffix=".dll")
        self.assertEqual(len(result.containers), 5)
        self.assertEqual([c.length for c in result.containers], [len(first)] * 5)

    def test_unexplained_non_zero_gap_is_rejected(self):
        data = ptx_container() + b"\0" * 8 + b"\x01" + b"\0" * 7 + ptx_container()
        with self.assertRaisesRegex(inv.InventoryError, "non-zero"):
            scan(pe(inv.PE_FATBIN, data), suffix=".dll")

    def test_oversized_zero_gap_is_rejected(self):
        data = ptx_container() + b"\0" * (inv.MAX_ZERO_GAP + 8) + ptx_container()
        with self.assertRaisesRegex(inv.InventoryError, "zero gap"):
            scan(fatbin_elf(data))

    def test_trailing_zero_padding_is_accepted(self):
        _, result, _, _ = scan(fatbin_elf(ptx_container(), b"\0" * 24))
        self.assertEqual(len(result.containers), 1)

    def test_container_overrunning_section_is_rejected_without_overflow(self):
        bad = struct.pack("<IHHQ", inv.CONTAINER_MAGIC, 1, 16, (1 << 64) - 1) + b"\0" * 64
        with self.assertRaisesRegex(inv.InventoryError, "overruns its section"):
            scan(fatbin_elf(bad))

    def test_entry_overrunning_container_is_rejected(self):
        payload_entry = bytearray(entry(PTX, 75))
        struct.pack_into("<Q", payload_entry, 8, (1 << 63))
        with self.assertRaisesRegex(inv.InventoryError, "overruns its container"):
            scan(fatbin_elf(container(bytes(payload_entry))))

    def test_entry_header_must_make_progress(self):
        with self.assertRaisesRegex(inv.InventoryError, "header size"):
            scan(fatbin_elf(container(entry(PTX, 75, header_size=56)[:64])))

    def test_entries_must_consume_container_exactly(self):
        with self.assertRaisesRegex(inv.InventoryError, "truncated"):
            scan(fatbin_elf(container(entry(PTX, 75), b"\0" * 8)))

    def test_unknown_container_version_is_rejected(self):
        with self.assertRaisesRegex(inv.InventoryError, "unsupported fatbin container"):
            scan(fatbin_elf(container(entry(PTX, 75), version=2)))

    def test_uncompressed_ptx_weight_falls_back_to_payload_size(self):
        _, result, _, _ = scan(fatbin_elf(ptx_container(payload=b"p" * 96)))
        self.assertEqual(result.containers[0].ptx_weight, 96)

    def test_compressed_ptx_weight_uses_uncompressed_size(self):
        _, result, _, _ = scan(fatbin_elf(ptx_container(payload=b"z" * 32, flags=0x2011, uncompressed=5000)))
        self.assertEqual(result.containers[0].ptx_weight, 5000)

    def test_invalid_compressed_size_is_rejected(self):
        with self.assertRaisesRegex(inv.InventoryError, "compressed payload"):
            scan(fatbin_elf(ptx_container(flags=0x2011, compressed=0)))

    def test_vendor_containers_are_not_jobs(self):
        vendor = container(entry(CUBIN, 80), entry(CUBIN, 120, flags=0x1000011), entry(PTX, 120))
        _, result, _, digest = scan(fatbin_elf(vendor, container(entry(4, 90))))
        self.assertEqual(result.containers, [])
        self.assertEqual(digest, "")

    def test_mixed_first_party_container_is_a_job(self):
        _, result, _, _ = scan(fatbin_elf(container(entry(CUBIN, 75), entry(PTX, 75))))
        self.assertEqual(len(result.containers), 1)

    def test_architecture_specific_or_unknown_entries_block_a_job(self):
        for extra in (entry(CUBIN, 90, flags=0x100011), entry(4, 75)):
            with self.subTest(extra=extra[:2]), self.assertRaisesRegex(inv.InventoryError, "unsupported entry"):
                scan(fatbin_elf(container(entry(PTX, 75), extra)))

    def test_container_digest_covers_exact_bytes(self):
        data = ptx_container(payload=b"q" * 40)
        image_bytes = fatbin_elf(b"\0" * 8, data)
        _, result, _, _ = scan(image_bytes)
        record = result.containers[0]
        self.assertEqual(image_bytes[record.offset:record.offset + record.length], data)
        self.assertEqual(record.sha256, hashlib.sha256(data).hexdigest())


class ElfTest(unittest.TestCase):
    def test_file_offsets_come_from_sh_offset_not_sh_addr(self):
        data = ptx_container()
        image_bytes = fatbin_elf(data)
        _, result, _, _ = scan(image_bytes)
        offset = result.containers[0].offset
        self.assertLess(offset, len(image_bytes))
        self.assertEqual(image_bytes[offset:offset + len(data)], data)

    def test_unallocated_fatbin_section_is_rejected(self):
        with self.assertRaisesRegex(inv.InventoryError, "allocated PROGBITS"):
            scan(elf([(b".nv_fatbin", ptx_container(), inv.SHT_PROGBITS, 0)]))

    def test_section_beyond_file_is_rejected(self):
        image_bytes = bytearray(fatbin_elf(ptx_container()))
        shoff = struct.unpack_from("<Q", image_bytes, 40)[0]
        struct.pack_into("<Q", image_bytes, shoff + 64 + 32, len(image_bytes) * 4)
        with self.assertRaisesRegex(inv.InventoryError, "exceeds file size"):
            scan(bytes(image_bytes))

    def test_section_name_table_index_is_bounds_checked(self):
        image_bytes = bytearray(fatbin_elf(ptx_container()))
        struct.pack_into("<H", image_bytes, 62, 0x7FFF)
        with self.assertRaisesRegex(inv.InventoryError, "out of range"):
            scan(bytes(image_bytes))

    def test_missing_section_headers_cannot_prove_coverage(self):
        image_bytes = bytearray(fatbin_elf(ptx_container()))
        struct.pack_into("<QHHH", image_bytes, 40, 0, 0, 0, 0)
        struct.pack_into("<HH", image_bytes, 58, 0, 0)
        with self.assertRaisesRegex(inv.InventoryError, "no section header table"):
            scan(bytes(image_bytes))

    def test_relocatable_fatbin_and_empty_container_mark_rdc(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            image, result, _, _ = scan(fatbin_elf(ptx_container(), relfatbin=b"r" * 32))
        self.assertGreater(image.relfatbin_size, 0)
        # An unreadable relocatable section is reported and left to the RDC finalizer.
        self.assertIsNone(result.relocatable)
        self.assertIn("not prelinked", stderr.getvalue())
        _, result, _, _ = scan(fatbin_elf(container(), ptx_container()))
        self.assertEqual(result.empty_containers, 1)
        self.assertEqual(len(result.containers), 1)

    def test_relocatable_span_covers_every_container_of_the_section(self):
        # cudart links the whole section, including the device runtime's native-only container.
        ptx = ptx_container(payload=b"r" * 48)
        runtime = container(entry(CUBIN, 80), entry(CUBIN, 89))
        data = fatbin_elf(ptx_container(), relfatbin=b"\0" * 8 + ptx + runtime + b"\0" * 16)
        image, result, _, _ = scan(data)
        span = result.relocatable
        self.assertIsNotNone(span)
        self.assertEqual(span.offset, image.relfatbin.offset + 8)
        self.assertEqual(data[span.offset:span.offset + span.length], ptx + runtime)
        self.assertEqual(span.ptx_weight, 48)
        self.assertEqual(span.sha256, hashlib.sha256(ptx + runtime).hexdigest())

    def test_relocatable_code_without_build_ptx_is_not_linked(self):
        _, result, _, _ = scan(fatbin_elf(ptx_container(), relfatbin=container(entry(CUBIN, 80), entry(PTX, 120))))
        self.assertIsNone(result.relocatable)


class PeTest(unittest.TestCase):
    def test_section_name_must_match_all_eight_bytes(self):
        image, result, _, _ = scan(pe(b".nv_fat\0", ptx_container()), suffix=".dll")
        self.assertIsNone(image.fatbin)
        self.assertEqual(result.containers, [])

    def test_raw_alignment_padding_past_virtual_size(self):
        data = ptx_container()
        _, result, _, _ = scan(pe(inv.PE_FATBIN, data, raw_padding=b"\0" * 240), suffix=".dll")
        self.assertEqual(len(result.containers), 1)
        with self.assertRaisesRegex(inv.InventoryError, "alignment padding"):
            scan(pe(inv.PE_FATBIN, data, raw_padding=b"\x07" * 16), suffix=".dll")

    def test_virtual_size_larger_than_raw_data_uses_raw_extent(self):
        data = ptx_container()
        _, result, _, _ = scan(pe(inv.PE_FATBIN, data, virtual_size=len(data) + 512), suffix=".dll")
        self.assertEqual(len(result.containers), 1)

    def test_header_validation(self):
        good = pe(inv.PE_FATBIN, ptx_container())
        cases = {
            "e_lfanew": lambda b: struct.pack_into("<I", b, 0x3C, 8),
            "signature": lambda b: b.__setitem__(slice(0x80, 0x84), b"PX\0\0"),
            "PE32\\+": lambda b: struct.pack_into("<H", b, 0x80 + 24, 0x10B),
            "section table": lambda b: struct.pack_into("<H", b, 0x80 + 6, 4000),
        }
        for message, mutate in cases.items():
            image_bytes = bytearray(good)
            mutate(image_bytes)
            with self.subTest(message), self.assertRaisesRegex(inv.InventoryError, message):
                scan(bytes(image_bytes), suffix=".dll")

    def test_discardable_fatbin_section_is_rejected(self):
        with self.assertRaisesRegex(inv.InventoryError, "characteristics"):
            scan(pe(inv.PE_FATBIN, ptx_container(), characteristics=0x42000040), suffix=".dll")

    def test_relocatable_section_is_found_in_pe_images(self):
        ptx = ptx_container(payload=b"q" * 40)
        image, result, _, digest = scan(pe(inv.PE_RELFATBIN, ptx), suffix=".dll")
        self.assertIsNone(image.fatbin)
        self.assertEqual(result.containers, [])
        self.assertEqual(result.relocatable.length, len(ptx))
        self.assertTrue(digest)

    def test_dll_and_exe_are_distinguished(self):
        self.assertFalse(scan(pe(inv.PE_FATBIN, ptx_container()), suffix=".dll")[0].executable)
        self.assertTrue(scan(pe(inv.PE_FATBIN, ptx_container(), dll=False), suffix=".exe")[0].executable)


class GenerateTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="ptx_test_")
        self.root = Path(self.directory.name)
        (self.root / "bin").mkdir()
        (self.root / "lib/extensions").mkdir(parents=True)
        self.exe = self.root / "bin/LichtFeld-Studio"
        self.exe.write_bytes(fatbin_elf(container(), ptx_container(payload=b"e" * 40), executable=True))
        (self.root / "lib/liblfs_core.so").write_bytes(fatbin_elf(ptx_container(payload=b"c" * 48)))
        (self.root / "lib/libvendor.so").write_bytes(fatbin_elf(container(entry(CUBIN, 80), entry(PTX, 120))))
        (self.root / "lib/extensions/libnvjpeg_ext.so.0").write_bytes(fatbin_elf(ptx_container(payload=b"j" * 40)))
        (self.root / "lib/extensions/libnvjpeg_ext.so").symlink_to("libnvjpeg_ext.so.0")
        (self.root / "bin/tool").write_bytes(fatbin_elf(ptx_container(payload=b"t" * 40), executable=True))
        (self.root / "bin/readme.txt").write_text("not a binary " * 10)
        self.roots = [self.root / "lib", self.root / "lib/extensions", self.root / "missing"]

    def tearDown(self):
        self.directory.cleanup()

    def test_package_relative_artifacts(self):
        inventory = inv.generate(self.exe, self.roots, 75)
        paths = [artifact["rel_path"] for artifact in inventory["artifacts"]]
        self.assertEqual(paths, ["../lib/extensions/libnvjpeg_ext.so.0", "../lib/liblfs_core.so", "LichtFeld-Studio"])
        self.assertTrue(inventory["has_rdc"])
        for artifact in inventory["artifacts"]:
            data = (self.exe.parent / artifact["rel_path"]).read_bytes()
            self.assertEqual(artifact["file_size"], len(data))
            self.assertEqual(artifact["file_sha256"], hashlib.sha256(data).hexdigest())
            for record in artifact["containers"]:
                chunk = data[record["offset"]:record["offset"] + record["length"]]
                self.assertEqual(hashlib.sha256(chunk).hexdigest(), record["sha256"])

    def test_relocatable_span_is_recorded_and_hashed(self):
        span = ptx_container(payload=b"s" * 40)
        (self.root / "lib/liblfs_core.so").write_bytes(fatbin_elf(ptx_container(payload=b"c" * 48), relfatbin=span))
        inventory = inv.generate(self.exe, self.roots, 75)
        core = next(a for a in inventory["artifacts"] if a["rel_path"] == "../lib/liblfs_core.so")
        data = (self.root / "lib/liblfs_core.so").read_bytes()
        record = core["relocatable"]
        self.assertEqual(data[record["offset"]:record["offset"] + record["length"]], span)
        self.assertIn(f"relocatable\t{record['offset']}".encode(), inv.canonical_records(inventory))
        self.assertTrue(all("relocatable" not in a for a in inventory["artifacts"] if a is not core))
        self.assertIn("1 relocatable link,", inv.summary(inventory))

    def test_digest_is_canonical_and_tracks_bytes(self):
        first = inv.generate(self.exe, self.roots, 75)
        self.assertEqual(first, inv.generate(self.exe, self.roots, 75))
        self.assertEqual(first["inventory_digest"], hashlib.sha256(inv.canonical_records(first)).hexdigest())
        (self.root / "lib/liblfs_core.so").write_bytes(fatbin_elf(ptx_container(payload=b"d" * 48)))
        self.assertNotEqual(first["inventory_digest"], inv.generate(self.exe, self.roots, 75)["inventory_digest"])

    def test_cli_writes_and_tracks_the_binaries(self):
        output = self.exe.parent / inv.INVENTORY_NAME
        arguments = ["--exe", str(self.exe), "--ptx-arch", "75"] + [f"--root={root}" for root in self.roots]
        self.assertEqual(inv.main(arguments), 0)
        written = json.loads(output.read_text())
        self.assertEqual(written["schema_version"], 2)
        self.assertEqual(list(written)[:2], ["schema_version", "inventory_digest"])
        self.assertEqual(written, inv.generate(self.exe, self.roots, 75))
        (self.root / "lib/liblfs_core.so").write_bytes(fatbin_elf(ptx_container(payload=b"d" * 48)))
        self.assertEqual(inv.main(arguments), 0)
        self.assertNotEqual(json.loads(output.read_text())["inventory_digest"], written["inventory_digest"])

    def test_native_build_has_no_jobs(self):
        with self.assertRaisesRegex(inv.InventoryError, "PTX-only"):
            inv.generate(self.exe, self.roots, 86)

    def test_canonical_reference_vector(self):
        # tests/test_ptx_precompile.cpp hashes the same records; keep both in sync.
        inventory = {
            "schema_version": 2, "ptx_arch": 75, "has_rdc": True,
            "artifacts": [{"rel_path": "LichtFeld-Studio", "file_size": 4096, "file_sha256": "ab" * 32,
                           "containers": [{"offset": 64, "length": 128, "ptx_weight": 1000, "sha256": "cd" * 32}],
                           "relocatable": {"offset": 256, "length": 512, "ptx_weight": 2000, "sha256": "ef" * 32}}],
        }
        self.assertEqual(hashlib.sha256(inv.canonical_records(inventory)).hexdigest(),
                         "8410d585150c958dc91c491ce27fb3c77fa959acdb010066c64e469d86dfd692")


class WindowsDelayLoadContractTest(unittest.TestCase):
    def test_ptx_builds_delay_load_the_driver_in_every_startup_image(self):
        source = (ROOT / "CMakeLists.txt").read_text()
        block = re.search(r"if\(MSVC AND BUILD_CUDA_PTX_ONLY\)(.*?)\nendif\(\)", source, re.S)
        self.assertIsNotNone(block, "PTX builds must configure /DELAYLOAD:nvcuda.dll")
        body = block.group(1)
        self.assertIn("/DELAYLOAD:nvcuda.dll", body)
        self.assertIn("delayimp", body)
        targets = re.search(r"foreach\(\w+ IN ITEMS ([^)]*)\)", body)
        self.assertIsNotNone(targets)
        self.assertEqual(set(targets.group(1).split()),
                         {"${PROJECT_NAME}", "lfs_core", "lfs_visualizer", "lfs_mcp", "lfs_py"})

    def test_inventory_is_generated_only_for_ptx_builds(self):
        source = (ROOT / "CMakeLists.txt").read_text()
        self.assertRegex(source, r"if\(LFS_HAS_CUDA AND BUILD_CUDA_PTX_ONLY\)\s*\n\s*include\(cmake/PtxFatbinInventory.cmake\)")
        module = (ROOT / "cmake/PtxFatbinInventory.cmake").read_text()
        self.assertIn("generate_ptx_inventory.py", module)
        self.assertIn("install(CODE", module)


if __name__ == "__main__":
    unittest.main()
