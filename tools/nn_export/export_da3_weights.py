# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Export the pinned official Apache-2.0 DA3METRIC-LARGE checkpoint without Torch."""
from __future__ import annotations

import argparse
import json
import mmap
from math import prod
from pathlib import Path

import numpy as np

from lfw import FloatTensor, HalfTensor, sha256_file, write_lfw

MODEL_ID = "depth-anything/DA3METRIC-LARGE"
MODEL_REVISION = "4010e39f3634a45bc60553321fb49fb760bd594e"
SOURCE_URL = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/model.safetensors"
SOURCE_SHA256 = "bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776"

IMAGE_MEAN = np.array([[[[0.485]], [[0.456]], [[0.406]]]], dtype=np.float32)
IMAGE_STD = np.array([[[[0.229]], [[0.224]], [[0.225]]]], dtype=np.float32)


def _canonical_name(raw_name: str) -> str:
    if raw_name.startswith("model.backbone.pretrained."):
        return "backbone." + raw_name[len("model.backbone.pretrained.") :]
    if raw_name.startswith("model.head."):
        return "head." + raw_name[len("model.head.") :]
    raise ValueError(f"Unexpected DA3METRIC-LARGE tensor name: {raw_name}")


def _is_fp32_tensor(name: str) -> bool:
    if name in {
        "image_mean",
        "image_std",
        "backbone.cls_token",
        "backbone.pos_embed",
        "backbone.norm.weight",
        "backbone.norm.bias",
        "head.scratch.output_conv2.2.weight",
        "head.scratch.output_conv2.2.bias",
        "head.scratch.sky_output_conv2.2.weight",
        "head.scratch.sky_output_conv2.2.bias",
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
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            header_bytes = int.from_bytes(mapped[:8], "little")
            if not 2 <= header_bytes <= len(mapped) - 8:
                raise ValueError("Invalid safetensors header")
            header = json.loads(mapped[8 : 8 + header_bytes])
            payload = 8 + header_bytes

            tensors: dict[str, FloatTensor | HalfTensor] = {
                "image_mean": FloatTensor((1, 3, 1, 1), IMAGE_MEAN.tobytes()),
                "image_std": FloatTensor((1, 3, 1, 1), IMAGE_STD.tobytes()),
            }
            fp32_names: list[str] = ["image_mean", "image_std"]

            raw_items = [(k, v) for k, v in header.items() if k != "__metadata__"]
            if len(raw_items) != 406:
                raise ValueError(f"Expected 406 tensors in DA3METRIC-LARGE, found {len(raw_items)}")

            for raw_name, record in sorted(raw_items):
                name = _canonical_name(raw_name)
                shape = tuple(int(d) for d in record["shape"])
                begin, end = record["data_offsets"]
                if not 0 <= begin <= end <= len(mapped) - payload:
                    raise ValueError(f"Invalid tensor extent for {raw_name}")
                if record["dtype"] != "F32" or end - begin != prod(shape) * 4:
                    raise ValueError(f"Unsupported tensor representation for {raw_name}: {record['dtype']}")
                arr = np.frombuffer(mapped, dtype="<f4", count=prod(shape), offset=payload + begin).reshape(shape)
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
                del arr

            meta = {
                "architecture": "da3_metric",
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
                    "tap_indices": [4, 11, 17, 23],
                },
                "head": {
                    "kind": "dpt",
                    "features": 256,
                    "out_channels": [256, 512, 1024, 1024],
                    "output_dim": 1,
                    "activation": "exp",
                    "use_sky_head": True,
                    "sky_activation": "relu",
                    "sky_threshold": 0.3,
                    "canonical_focal": 300.0,
                    "align_corners": True,
                },
                "preprocess": {
                    "rgb_range": [0.0, 1.0],
                    "image_antialias": True,
                    "default_tokens": 972,
                    "default_process_res": 504,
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help=SOURCE_URL)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path.home() / ".lichtfeld/onnx/da3-metric-large-v1.lfw",
    )
    parser.add_argument("--allow-unverified", action="store_true")
    args = parser.parse_args()
    out_sha = convert(args.checkpoint, args.out, allow_unverified=args.allow_unverified)
    print(f"wrote {args.out} bytes={args.out.stat().st_size} sha256={out_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
