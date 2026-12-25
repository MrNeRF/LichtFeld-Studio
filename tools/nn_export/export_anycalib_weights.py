# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Export the pinned official Apache-2.0 AnyCalib checkpoint without Torch."""
from __future__ import annotations

import argparse
import collections
import io
import pickle
import zipfile
from dataclasses import dataclass
from math import prod
from pathlib import Path

import numpy as np

from lfw import FloatTensor, HalfTensor, sha256_file, write_lfw

MODEL_ID = "javrtg/AnyCalib"
MODEL_REVISION = "660ab9b7924ccca12d1e353585594e34f1251341"
SOURCE_URL = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/anycalib_gen.pt"
SOURCE_SHA256 = "65d375de971456d0bcc2c8dcdeb711e4f2ac892366b8ae7dd4351868a9d4d940"

_SKIPPED_TENSORS = {
    "backbone.model.mask_token",
    "backbone.model.norm.weight",
    "backbone.model.norm.bias",
}

_STORAGE_DTYPES: dict[str, tuple[str, int]] = {
    "FloatStorage": ("<f4", 4),
    "HalfStorage": ("<f2", 2),
    "DoubleStorage": ("<f8", 8),
    "LongStorage": ("<i8", 8),
    "IntStorage": ("<i4", 4),
}


@dataclass(frozen=True)
class _StorageRef:
    storage_type: str
    key: str
    numel: int


@dataclass(frozen=True)
class _TensorRecord:
    storage: _StorageRef
    offset: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]


def _rebuild_tensor_v2(
    storage: _StorageRef,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool = False,
    backward_hooks: object = None,
    metadata: object = None,
) -> _TensorRecord:
    return _TensorRecord(
        storage=storage,
        offset=int(storage_offset),
        shape=tuple(int(d) for d in size),
        strides=tuple(int(s) for s in stride),
    )


class _TorchZipUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch" and name in _STORAGE_DTYPES:
            return name
        raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")

    def persistent_load(self, saved_id):
        if not isinstance(saved_id, tuple) or len(saved_id) < 5 or saved_id[0] != "storage":
            raise pickle.UnpicklingError(f"Unsupported persistent_id: {saved_id!r}")
        storage_type, key, _location, numel = saved_id[1], saved_id[2], saved_id[3], saved_id[4]
        if storage_type not in _STORAGE_DTYPES:
            raise pickle.UnpicklingError(f"Unsupported storage type: {storage_type!r}")
        return _StorageRef(str(storage_type), str(key), int(numel))


def _load_pt_state_dict(path: Path) -> dict[str, np.ndarray]:
    with zipfile.ZipFile(path, "r") as archive:
        names = archive.namelist()
        pkl_entries = [n for n in names if n.endswith("/data.pkl") or n == "data.pkl"]
        if len(pkl_entries) != 1:
            raise ValueError(f"Expected single data.pkl in checkpoint archive, got {pkl_entries}")
        pkl_name = pkl_entries[0]
        prefix = pkl_name[: -len("data.pkl")]
        raw_sd = _TorchZipUnpickler(io.BytesIO(archive.read(pkl_name))).load()
        if not isinstance(raw_sd, dict):
            raise ValueError(f"Unexpected checkpoint top-level object: {type(raw_sd)}")

        storage_cache: dict[str, bytes] = {}
        arrays: dict[str, np.ndarray] = {}
        for name, rec in raw_sd.items():
            if not isinstance(rec, _TensorRecord):
                raise ValueError(f"Unexpected entry {name!r}: {type(rec)}")
            dtype_str, itemsize = _STORAGE_DTYPES[rec.storage.storage_type]
            key = rec.storage.key
            if key not in storage_cache:
                storage_cache[key] = archive.read(f"{prefix}data/{key}")
            blob = storage_cache[key]
            arr_full = np.frombuffer(blob, dtype=dtype_str, count=rec.storage.numel)
            n_elems = prod(rec.shape) if rec.shape else 1
            # Verify contiguous C-order layout (standard for PyTorch state_dict checkpoints)
            expected_strides = []
            acc = 1
            for dim in reversed(rec.shape):
                expected_strides.append(acc)
                acc *= dim
            expected_strides.reverse()
            if rec.strides and tuple(rec.strides) != tuple(expected_strides):
                arr = np.lib.stride_tricks.as_strided(
                    arr_full[rec.offset :],
                    shape=rec.shape,
                    strides=tuple(s * itemsize for s in rec.strides),
                ).copy()
            else:
                arr = arr_full[rec.offset : rec.offset + n_elems].reshape(rec.shape).copy()
            arrays[str(name)] = arr.astype(np.float32, copy=False)
        return arrays


def _canonical_name(raw_name: str) -> str:
    if raw_name == "backbone.image_mean":
        return "image_mean"
    if raw_name == "backbone.image_std":
        return "image_std"
    if raw_name.startswith("backbone.model."):
        return "backbone." + raw_name[len("backbone.model.") :]
    if raw_name.startswith("decoder.") or raw_name.startswith("head."):
        return raw_name
    raise ValueError(f"Unexpected AnyCalib tensor name: {raw_name}")


def _is_fp32_tensor(name: str) -> bool:
    if name in {
        "image_mean",
        "image_std",
        "backbone.cls_token",
        "backbone.pos_embed",
        "head.tangent_head.2.weight",
        "head.tangent_head.2.bias",
        "head.upsampling_weights_head.2.weight",
        "head.upsampling_weights_head.2.bias",
    }:
        return True
    if name.startswith("backbone.blocks."):
        suffix = name.split(".", 3)[-1]
        return suffix in {
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
            "ls1.gamma",
            "ls2.gamma",
        }
    return False


def convert(checkpoint: Path, output: Path, *, allow_unverified: bool = False) -> str:
    source, target = Path(checkpoint), Path(output)
    if source.resolve() == target.resolve() or (target.exists() and source.samefile(target)):
        raise ValueError("Model conversion output must differ from its source")

    with source.open("rb") as stream:
        digest = sha256_file(stream)
        if not allow_unverified and digest != SOURCE_SHA256:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch: expected {SOURCE_SHA256}, got {digest}"
            )

    raw_arrays = _load_pt_state_dict(source)
    if len(raw_arrays) != 399:
        raise ValueError(f"Expected 399 tensors in AnyCalib checkpoint, found {len(raw_arrays)}")

    tensors: dict[str, FloatTensor | HalfTensor] = {}
    fp32_names: list[str] = []

    for raw_name, arr in sorted(raw_arrays.items()):
        if raw_name in _SKIPPED_TENSORS:
            continue
        name = _canonical_name(raw_name)
        shape = tuple(int(d) for d in arr.shape)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite weights in {raw_name}")
        if _is_fp32_tensor(name):
            tensors[name] = FloatTensor(shape, np.ascontiguousarray(arr, dtype="<f4").tobytes())
            fp32_names.append(name)
        else:
            max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
            if max_abs > 60000.0:
                raise ValueError(f"FP16 range overflow in {raw_name}: max_abs={max_abs}")
            half = np.ascontiguousarray(arr.astype("<f2"))
            tensors[name] = HalfTensor(shape, half.tobytes())

    meta = {
        "architecture": "anycalib_gen",
        "architecture_schema": 1,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "license": "Apache-2.0",
        "source_sha256": digest,
        "encoder": {
            "backbone": "dinov2_vitl14",
            "patch_size": 14,
            "embed_dim": 1024,
            "num_blocks": 24,
            "num_heads": 16,
            "head_dim": 64,
            "mlp_hidden_dim": 4096,
            "mlp_kind": "gelu_erf",
            "num_register_tokens": 0,
            "pos_grid": 37,
            "norm_eps": 1e-6,
            "position_offset": 0.1,
            "position_antialias": False,
            "apply_final_norm": False,
            "tap_indices": [4, 11, 17, 23],
        },
        "decoder": {
            "kind": "light_dpt",
            "post_process_channels": [128, 256, 512, 1024],
            "dim_dhat": 256,
            "up_factor": 7,
        },
        "preprocess": {
            "rgb_range": [0.0, 1.0],
            "target_resolution": 102400,
            "edge_divisible_by": 14,
            "ar_range": [0.5, 2.0],
        },
        "precision_policy": {
            "learned_compute": "float16_fp32_accumulate",
            "transformer_state": "float32",
            "fp32_tensors": sorted(fp32_names),
        },
    }
    write_lfw(target, tensors, meta)

    with target.open("rb") as out_stream:
        return sha256_file(out_stream)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Downloaded official anycalib_gen.pt")
    parser.add_argument("output", type=Path, help="Output .lfw path")
    parser.add_argument("--allow-unverified", action="store_true")
    args = parser.parse_args(argv)
    digest = convert(args.checkpoint, args.output, allow_unverified=args.allow_unverified)
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes) sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
