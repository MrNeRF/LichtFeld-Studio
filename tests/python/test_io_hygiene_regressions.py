# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Structural checks for currently constrained IO paths."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _read(relative: str) -> str:
    return (PROJECT_ROOT / relative).read_text(encoding="utf-8")


def test_mask_cache_and_eight_bit_staging_contracts():
    pipeline = _read("src/io/pipelined_image_loader_cuda.cpp")
    nvcodec = _read("src/io/nvcodec_image_loader.cpp")

    mask_start = pipeline.index("} else if (batch[i].is_mask) {")
    mask_end = pipeline.index("try_complete_pair(", mask_start)
    mask_body = pipeline[mask_start:mask_end]
    assert "mask_tensor.dtype() == lfs::core::DataType::UInt8" in mask_body
    assert "normalize_mask_bytes(mask_tensor)" in mask_body
    assert "reinterpret_cast<const uint16_t*>" not in mask_body

    encode_start = nvcodec.index("NvCodecImageLoader::encode_grayscale_to_jpeg2k")
    encode_end = nvcodec.index("NvCodecImageLoader::decode_jpeg2k_16bit_from_memory_gpu")
    encode_body = nvcodec[encode_start:encode_end]
    # Staging runs on the resolved execution stream and completes before the encoder reads it.
    assert "cuda_stream = image_execution_stream(cuda_stream);" in encode_body
    assert "cudaStreamSynchronize(static_cast<cudaStream_t>(cuda_stream))" in encode_body
    assert "cuda_stream == nullptr" not in encode_body
    assert "cudaDeviceSynchronize" not in encode_body
