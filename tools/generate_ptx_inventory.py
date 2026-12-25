#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate the PTX fatbin inventory of a PTX-only LichtFeld Studio build.

The runtime precompiler compiles exactly the fatbin containers listed here, so
the inventory must describe the shipped binaries byte for byte. Binaries are
parsed from disk (ELF ``.nv_fatbin`` or PE ``.nv_fatb``), every container is
validated against its section and file, and anything the parser does not
understand fails generation instead of producing a partial inventory.

Jobs are containers that carry PTX for the build's own virtual architecture
(``compute_<ptx-arch>``). Vendor libraries ship native code plus PTX for a
newer architecture, so they never qualify.

Relocatable device code (ELF ``__nv_relfatbin``, PE ``__nv_rel``) is linked by
cudart at run time from every container of that section. When the section
holds ``compute_<ptx-arch>`` PTX, its container span is recorded per artifact
as ``relocatable`` so the worker can link it in parallel with the other jobs;
the RDC finalizer still performs the authoritative link.

The worker resolves ``rel_path`` against the executable's directory, which is
also where the inventory is written; the same rule holds in the build tree,
the Linux ``bin``/``lib`` install and the Windows portable layout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA_VERSION = 2
INVENTORY_NAME = "ptx_fatbin_inventory.json"

CONTAINER_MAGIC = 0xBA55ED50
CONTAINER_VERSION = 1
CONTAINER_HEADER_SIZE = 16
ENTRY_HEADER_MIN = 64
ENTRY_KIND_PTX = 1
ENTRY_KIND_CUBIN = 2
ENTRY_FLAG_COMPRESSED = 0x2000
# Architecture-specific targets (sm_90a, sm_100a, ...) only run on one exact
# architecture; the precompiler does not handle them.
ENTRY_FLAG_ARCH_SPECIFIC = 0x100000
# Largest run of zero bytes accepted between containers: linkers align each
# object's contribution to at most a page.
MAX_ZERO_GAP = 4096

ELF_FATBIN = b".nv_fatbin"
ELF_RELFATBIN = b"__nv_relfatbin"
PE_FATBIN = b".nv_fatb"
PE_RELFATBIN = b"__nv_rel"

SHT_PROGBITS = 1
SHT_STRTAB = 3
SHT_NOBITS = 8
SHF_ALLOC = 0x2
SHN_XINDEX = 0xFFFF
ET_EXEC = 2
ET_DYN = 3
PT_INTERP = 3

IMAGE_FILE_DLL = 0x2000
IMAGE_SCN_CNT_INITIALIZED_DATA = 0x00000040
IMAGE_SCN_MEM_DISCARDABLE = 0x02000000
IMAGE_SCN_MEM_READ = 0x40000000
PE32_PLUS = 0x20B


class InventoryError(Exception):
    """Raised for any binary the inventory cannot describe completely."""


@dataclass(frozen=True)
class Container:
    offset: int
    length: int
    ptx_weight: int
    sha256: str


@dataclass
class Section:
    offset: int
    size: int


@dataclass
class ParsedImage:
    executable: bool
    fatbin: Section | None
    relfatbin_size: int = 0
    relfatbin: Section | None = None  # the single relocatable section, when there is exactly one


@dataclass
class Scan:
    containers: list[Container] = field(default_factory=list)
    empty_containers: int = 0
    span: tuple[int, int] | None = None  # first container start, last container end
    relocatable: Container | None = None


def _u16(data, offset: int) -> int:
    return struct.unpack_from("<H", data, offset)[0]


def _u32(data, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def _u64(data, offset: int) -> int:
    return struct.unpack_from("<Q", data, offset)[0]


def _need(size: int, offset: int, length: int, what: str) -> None:
    if offset < 0 or length < 0 or offset > size or length > size - offset:
        raise InventoryError(f"{what} [{offset}, +{length}) exceeds file size {size}")


def parse_elf(data) -> ParsedImage | None:
    """Locate .nv_fatbin through the section header table (file offsets only)."""
    size = len(data)
    _need(size, 0, 64, "ELF header")
    if data[4] != 2 or data[5] != 1:
        raise InventoryError("only 64-bit little-endian ELF images are supported")
    if data[6] != 1:
        raise InventoryError(f"unsupported ELF version {data[6]}")
    e_type = _u16(data, 16)
    if e_type not in (ET_EXEC, ET_DYN):
        return None
    e_phoff = _u64(data, 32)
    e_shoff = _u64(data, 40)
    e_phentsize = _u16(data, 54)
    e_phnum = _u16(data, 56)
    e_shentsize = _u16(data, 58)
    e_shnum = _u16(data, 60)
    e_shstrndx = _u16(data, 62)

    executable = False
    if e_phnum:
        if e_phentsize != 56:
            raise InventoryError(f"unexpected program header size {e_phentsize}")
        _need(size, e_phoff, e_phnum * 56, "program header table")
        executable = any(_u32(data, e_phoff + i * 56) == PT_INTERP for i in range(e_phnum))

    if e_shoff == 0:
        raise InventoryError("ELF image has no section header table; fatbin coverage cannot be proven")
    if e_shentsize != 64:
        raise InventoryError(f"unexpected section header size {e_shentsize}")
    _need(size, e_shoff, 64, "section header 0")
    if e_shnum == 0:
        e_shnum = _u64(data, e_shoff + 32)
    if e_shstrndx == SHN_XINDEX:
        e_shstrndx = _u32(data, e_shoff + 40)
    if e_shnum == 0 or e_shnum > 1 << 20:
        raise InventoryError(f"implausible section count {e_shnum}")
    _need(size, e_shoff, e_shnum * 64, "section header table")
    if e_shstrndx >= e_shnum:
        raise InventoryError(f"section name table index {e_shstrndx} out of range")

    def header(index: int) -> tuple[int, int, int, int, int]:
        base = e_shoff + index * 64
        return (_u32(data, base), _u32(data, base + 4), _u64(data, base + 8),
                _u64(data, base + 24), _u64(data, base + 32))

    _, str_type, _, str_offset, str_size = header(e_shstrndx)
    if str_type != SHT_STRTAB:
        raise InventoryError("section name table is not SHT_STRTAB")
    _need(size, str_offset, str_size, "section name table")
    names = bytes(data[str_offset:str_offset + str_size])

    def section_name(offset: int) -> bytes:
        if offset >= len(names):
            raise InventoryError(f"section name offset {offset} outside the name table")
        end = names.find(b"\0", offset)
        if end < 0:
            raise InventoryError("unterminated section name")
        return names[offset:end]

    fatbin = None
    relfatbin_size = 0
    relfatbins = []
    for index in range(e_shnum):
        name_offset, sh_type, sh_flags, sh_offset, sh_size = header(index)
        name = section_name(name_offset)
        if name == ELF_FATBIN:
            if fatbin is not None:
                raise InventoryError("duplicate .nv_fatbin section")
            if sh_type != SHT_PROGBITS or not sh_flags & SHF_ALLOC:
                raise InventoryError(".nv_fatbin is not an allocated PROGBITS section")
            _need(size, sh_offset, sh_size, ".nv_fatbin")
            fatbin = Section(sh_offset, sh_size)
        elif name == ELF_RELFATBIN and sh_type != SHT_NOBITS:
            _need(size, sh_offset, sh_size, "__nv_relfatbin")
            relfatbin_size += sh_size
            relfatbins.append(Section(sh_offset, sh_size))
    return ParsedImage(executable, fatbin, relfatbin_size, relfatbins[0] if len(relfatbins) == 1 else None)


def parse_pe(data) -> ParsedImage:
    """Locate .nv_fatb through validated DOS, PE and optional headers."""
    size = len(data)
    _need(size, 0, 64, "DOS header")
    lfanew = _u32(data, 0x3C)
    if lfanew < 64:
        raise InventoryError(f"e_lfanew {lfanew} overlaps the DOS header")
    _need(size, lfanew, 24, "PE signature and COFF header")
    if bytes(data[lfanew:lfanew + 4]) != b"PE\0\0":
        raise InventoryError("missing PE signature")
    coff = lfanew + 4
    section_count = _u16(data, coff + 2)
    optional_size = _u16(data, coff + 16)
    characteristics = _u16(data, coff + 18)
    optional = coff + 20
    if optional_size < 112:
        raise InventoryError(f"optional header of {optional_size} bytes is too small for PE32+")
    _need(size, optional, optional_size, "optional header")
    if _u16(data, optional) != PE32_PLUS:
        raise InventoryError("only PE32+ images are supported")
    size_of_image = _u32(data, optional + 56)
    table = optional + optional_size
    _need(size, table, section_count * 40, "section table")

    fatbin = None
    relfatbin_size = 0
    relfatbins = []
    for index in range(section_count):
        base = table + index * 40
        name = bytes(data[base:base + 8])
        virtual_size, virtual_address, raw_size, raw_offset = struct.unpack_from("<IIII", data, base + 8)
        flags = _u32(data, base + 36)
        if name == PE_RELFATBIN:
            extent = min(virtual_size or raw_size, raw_size)
            _need(size, raw_offset, extent, "__nv_rel raw data")
            relfatbin_size += extent
            relfatbins.append(Section(raw_offset, extent))
            continue
        if name != PE_FATBIN:
            continue
        if fatbin is not None:
            raise InventoryError("duplicate .nv_fatb section")
        required = IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ
        if flags & required != required or flags & IMAGE_SCN_MEM_DISCARDABLE:
            raise InventoryError(f".nv_fatb has unexpected characteristics 0x{flags:08x}")
        _need(size, raw_offset, raw_size, ".nv_fatb raw data")
        # Bytes past VirtualSize are file alignment; bytes past SizeOfRawData
        # are zero-filled in memory. Containers can only live in both.
        extent = min(virtual_size, raw_size) if virtual_size else raw_size
        if virtual_address + extent > size_of_image:
            raise InventoryError(".nv_fatb extends beyond SizeOfImage")
        if any(data[raw_offset + extent:raw_offset + raw_size]):
            raise InventoryError(".nv_fatb file alignment padding is not zero")
        fatbin = Section(raw_offset, extent)
    return ParsedImage(not characteristics & IMAGE_FILE_DLL, fatbin, relfatbin_size,
                       relfatbins[0] if len(relfatbins) == 1 else None)


def _skip_zero_gap(data, section: Section, position: int) -> int:
    """Return the next container start after linker zero padding, or the section end."""
    end = section.offset + section.size
    cursor = position
    while cursor < end and data[cursor] == 0:
        cursor += 1
    if cursor == end:
        return end
    if cursor - position > MAX_ZERO_GAP:
        raise InventoryError(f"{cursor - position}-byte zero gap at file offset {position}")
    if (cursor - section.offset) % 8:
        raise InventoryError(f"unexplained non-zero bytes at file offset {cursor}")
    return cursor


def _walk_entries(data, begin: int, end: int, ptx_arch: int) -> tuple[int, bool]:
    """Return (PTX weight for ptx_arch, container is a job) after validating every entry."""
    cursor = begin
    weight = 0
    job = False
    kinds = set()
    arch_specific = False
    while cursor < end:
        if end - cursor < ENTRY_HEADER_MIN:
            raise InventoryError(f"truncated fatbin entry header at file offset {cursor}")
        kind = _u16(data, cursor)
        header_size = _u32(data, cursor + 4)
        payload_size = _u64(data, cursor + 8)
        compressed_size = _u32(data, cursor + 16)
        arch = _u32(data, cursor + 28)
        flags = _u64(data, cursor + 40)
        uncompressed_size = _u64(data, cursor + 56)
        if header_size < ENTRY_HEADER_MIN or header_size % 8 or header_size > end - cursor:
            raise InventoryError(f"invalid fatbin entry header size {header_size} at file offset {cursor}")
        if payload_size > end - cursor - header_size:
            raise InventoryError(f"fatbin entry payload overruns its container at file offset {cursor}")
        if flags & ENTRY_FLAG_COMPRESSED and not 0 < compressed_size <= payload_size:
            raise InventoryError(f"invalid compressed payload size at file offset {cursor}")
        kinds.add(kind)
        arch_specific |= bool(flags & ENTRY_FLAG_ARCH_SPECIFIC)
        if kind == ENTRY_KIND_PTX and arch == ptx_arch:
            job = True
            # Uncompressed entries record 0 here; their payload is the PTX.
            weight += uncompressed_size if uncompressed_size else payload_size
        cursor += header_size + payload_size
    if job and (kinds - {ENTRY_KIND_PTX, ENTRY_KIND_CUBIN} or arch_specific):
        raise InventoryError(f"unsupported entry kinds {sorted(kinds)} or architecture-specific "
                             f"code in a compute_{ptx_arch} container at file offset {begin}")
    return weight, job


def walk_section(data, section: Section, ptx_arch: int) -> Scan:
    """Validate every container of a fatbin section; return the compute_<ptx_arch> jobs."""
    scan = Scan()
    end = section.offset + section.size
    cursor = section.offset
    while cursor < end:
        if end - cursor < CONTAINER_HEADER_SIZE or _u32(data, cursor) != CONTAINER_MAGIC:
            next_cursor = _skip_zero_gap(data, section, cursor)
            if next_cursor == cursor:
                raise InventoryError(f"unexplained non-zero bytes at file offset {cursor}")
            cursor = next_cursor
            continue
        version = _u16(data, cursor + 4)
        header_size = _u16(data, cursor + 6)
        fat_size = _u64(data, cursor + 8)
        if version != CONTAINER_VERSION or header_size != CONTAINER_HEADER_SIZE:
            raise InventoryError(f"unsupported fatbin container v{version}/{header_size} at file offset {cursor}")
        if fat_size > end - cursor - header_size:
            raise InventoryError(f"fatbin container at file offset {cursor} overruns its section")
        length = header_size + fat_size
        scan.span = (scan.span[0] if scan.span else cursor, cursor + length)
        if fat_size == 0:
            scan.empty_containers += 1
        else:
            weight, job = _walk_entries(data, cursor + header_size, cursor + length, ptx_arch)
            if job:
                digest = hashlib.sha256(data[cursor:cursor + length]).hexdigest()
                scan.containers.append(Container(cursor, length, max(1, weight), digest))
        cursor += length
    return scan


def scan_file(path: Path, ptx_arch: int) -> tuple[ParsedImage, Scan, int, str] | None:
    """Parse one candidate binary; None when it is not an ELF/PE image."""
    size = path.stat().st_size
    if size < 64:
        return None
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        magic = bytes(data[:4])
        try:
            if magic == b"\x7fELF":
                image = parse_elf(data)
            elif magic[:2] == b"MZ":
                image = parse_pe(data)
            else:
                return None
            if image is None:
                return None
            scan = walk_section(data, image.fatbin, ptx_arch) if image.fatbin else Scan()
        except (InventoryError, struct.error) as error:
            raise InventoryError(f"{path}: {error}") from None
        scan.relocatable = _relocatable(data, image, ptx_arch, path)
        file_digest = hashlib.sha256(data).hexdigest() if scan.containers or scan.relocatable else ""
    return image, scan, size, file_digest


def _relocatable(data, image: ParsedImage, ptx_arch: int, path: Path) -> Container | None:
    """The relocatable container span the worker links, when it carries compute_<ptx_arch> PTX.

    Prelinking is an optimization the RDC finalizer backs up, so a section this
    parser cannot walk is reported and skipped instead of failing generation.
    """
    if image.relfatbin is None:
        return None
    try:
        scan = walk_section(data, image.relfatbin, ptx_arch)
    except (InventoryError, struct.error) as error:
        print(f"generate_ptx_inventory: {path}: relocatable device code is not prelinked: {error}",
              file=sys.stderr)
        return None
    if not scan.containers or scan.span is None:
        return None
    start, end = scan.span
    weight = sum(container.ptx_weight for container in scan.containers)
    return Container(start, end - start, weight, hashlib.sha256(data[start:end]).hexdigest())


def canonical_records(inventory: dict) -> bytes:
    """Canonical byte stream hashed into inventory_digest; mirrored in ptx_precompile.cpp."""
    lines = [
        "lfs-ptx-inventory",
        f"schema_version={inventory['schema_version']}",
        f"ptx_arch={inventory['ptx_arch']}",
        f"has_rdc={1 if inventory['has_rdc'] else 0}",
    ]
    for artifact in inventory["artifacts"]:
        lines.append(f"artifact\t{artifact['rel_path']}\t{artifact['file_size']}\t{artifact['file_sha256']}")
        for container in artifact["containers"]:
            lines.append(f"container\t{container['offset']}\t{container['length']}\t"
                         f"{container['ptx_weight']}\t{container['sha256']}")
        if "relocatable" in artifact:
            relocatable = artifact["relocatable"]
            lines.append(f"relocatable\t{relocatable['offset']}\t{relocatable['length']}\t"
                         f"{relocatable['ptx_weight']}\t{relocatable['sha256']}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _relative(path: Path, base: Path) -> str:
    rel = Path(os.path.relpath(path, base)).as_posix()
    if any(character in rel for character in "\t\n\r\0") or rel.startswith("/"):
        raise InventoryError(f"{path}: unsupported characters in package-relative path")
    return rel


def candidate_files(exe: Path, roots: list[Path]) -> list[Path]:
    """Regular files of each root (non-recursive); real files first, then symlink aliases."""
    seen = set()
    ordered: list[Path] = []
    for root in [exe.parent, *roots]:
        if not root.is_dir():
            continue
        entries = sorted(root.iterdir(), key=lambda entry: (entry.is_symlink(), entry.name))
        for entry in entries:
            if not entry.is_file():
                continue
            real = entry.resolve()
            if real in seen:
                continue
            seen.add(real)
            ordered.append(entry)
    return ordered


def _record(container: Container) -> dict:
    return {"offset": container.offset, "length": container.length, "ptx_weight": container.ptx_weight,
            "sha256": container.sha256}


def generate(exe: Path, roots: list[Path], ptx_arch: int) -> dict:
    exe = exe.absolute()
    if not exe.is_file():
        raise InventoryError(f"executable {exe} does not exist")
    base = exe.parent
    artifacts = []
    has_rdc = False
    found_exe = False
    for path in candidate_files(exe, roots):
        result = scan_file(path, ptx_arch)
        if result is None:
            continue
        image, scan, size, file_digest = result
        is_main = path.resolve() == exe.resolve()
        found_exe |= is_main
        # Other executables in the package (tools, Python launchers) never
        # load into the application process.
        if image.executable and not is_main:
            continue
        if not scan.containers and not scan.relocatable:
            continue
        has_rdc |= image.relfatbin_size > 0 or scan.empty_containers > 0
        artifact = {
            "rel_path": _relative(path, base),
            "file_size": size,
            "file_sha256": file_digest,
            "containers": [_record(c) for c in scan.containers],
        }
        if scan.relocatable:
            artifact["relocatable"] = _record(scan.relocatable)
        artifacts.append(artifact)
    if not found_exe:
        raise InventoryError(f"{exe} is not an ELF or PE executable")
    if not artifacts:
        raise InventoryError(f"no compute_{ptx_arch} fatbin containers found; is this a PTX-only build?")
    artifacts.sort(key=lambda artifact: artifact["rel_path"])
    inventory = {"schema_version": SCHEMA_VERSION, "ptx_arch": ptx_arch, "has_rdc": has_rdc, "artifacts": artifacts}
    digest = hashlib.sha256(canonical_records(inventory)).hexdigest()
    return {"schema_version": SCHEMA_VERSION, "inventory_digest": digest, **inventory}


def summary(inventory: dict) -> str:
    containers = [c for artifact in inventory["artifacts"] for c in artifact["containers"]]
    unique = {c["sha256"]: c["ptx_weight"] for c in containers}
    relocatable = {a["relocatable"]["sha256"] for a in inventory["artifacts"] if "relocatable" in a}
    return (f"{len(inventory['artifacts'])} artifacts, {len(containers)} containers "
            f"({len(unique)} unique, {sum(unique.values()) / 1e6:.1f} MB PTX), "
            f"{len(relocatable)} relocatable link{'' if len(relocatable) == 1 else 's'}, "
            f"has_rdc={inventory['has_rdc']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exe", type=Path, required=True, help="main application executable")
    parser.add_argument("--root", type=Path, action="append", default=[],
                        help="additional directory holding runtime libraries (non-recursive)")
    parser.add_argument("--ptx-arch", type=int, required=True, help="virtual architecture, e.g. 75")
    parser.add_argument("--output", type=Path, help=f"default: <exe dir>/{INVENTORY_NAME}")
    args = parser.parse_args(argv)
    output = args.output or args.exe.absolute().parent / INVENTORY_NAME
    try:
        inventory = generate(args.exe, args.root, args.ptx_arch)
    except (InventoryError, OSError) as error:
        print(f"generate_ptx_inventory: {error}", file=sys.stderr)
        return 1
    text = json.dumps(inventory, indent=1) + "\n"
    if not output.is_file() or output.read_text(encoding="utf-8") != text:
        temporary = output.with_name(output.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, output)
    print(f"PTX inventory: {summary(inventory)} -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
