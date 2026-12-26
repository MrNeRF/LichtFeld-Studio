"""CUDA Tensor operations, NumPy conversion, and DLPack interop in LichtFeld Studio v0.5.5."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import lichtfeld as lf

FIXTURES = Path(os.environ.get("LFS_FIXTURES", Path(__file__).resolve().parents[1] / "fixtures"))


def main() -> None:
    # Create tensors directly on CUDA
    positions = lf.Tensor.linspace(-1.0, 1.0, 12, device="cuda", dtype="float32").reshape([4, 3])
    offsets = lf.Tensor.ones([4, 3], device="cuda", dtype="float32") * 0.5
    shifted = positions + offsets

    assert positions.shape == (4, 3)
    assert positions.is_cuda
    assert positions.dtype == "float32"
    assert shifted.numel == 12

    # Reductions, masking, and concatenation on GPU
    sq_dist = (shifted * shifted).sum(dim=1)
    far_mask = sq_dist > 1.0
    clamped = lf.Tensor.where(far_mask.unsqueeze(1).expand([4, 3]), positions, shifted)
    assert clamped.shape == (4, 3)
    assert float(sq_dist.min().item()) >= 0.0

    identity_quat = lf.Tensor.cat(
        [
            lf.Tensor.ones([4, 1], device="cuda", dtype="float32"),
            lf.Tensor.zeros([4, 3], device="cuda", dtype="float32"),
        ],
        dim=1,
    )
    assert identity_quat.shape == (4, 4)

    # NumPy <-> CUDA Tensor round-trip
    host_array = np.arange(6, dtype=np.float32).reshape(2, 3)
    gpu_tensor = lf.Tensor.from_numpy(host_array).cuda()
    doubled = np.asarray((gpu_tensor * 2.0).numpy(), dtype=np.float32)
    assert np.allclose(doubled, host_array * 2.0)

    # DLPack interop (CPU NumPy <-> Tensor and CUDA Tensor <-> CUDA Tensor)
    cpu_tensor = lf.Tensor.from_dlpack(host_array)
    dl_view = np.from_dlpack(cpu_tensor)
    assert dl_view.shape == (2, 3)
    assert np.allclose(dl_view, host_array)

    cuda_dl = lf.Tensor.from_dlpack(gpu_tensor)
    assert cuda_dl.is_cuda
    assert np.allclose(np.asarray(cuda_dl.numpy(), dtype=np.float32), host_array)

    # Optional zero-copy PyTorch GPU interop when torch is installed
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        torch = None

    if torch is not None and torch.cuda.is_available():
        torch_tensor = torch.from_dlpack(gpu_tensor)
        roundtrip = lf.Tensor.from_dlpack(torch_tensor)
        assert roundtrip.is_cuda and roundtrip.shape == gpu_tensor.shape

    # Matrix and colormap helpers
    transform = lf.mat4(
        [
            [1.0, 0.0, 0.0, 2.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    colors = lf.colormap(lf.Tensor.linspace(0.0, 1.0, 4, device="cuda"), name="jet")
    assert transform.shape == (4, 4)
    assert colors.shape == (4, 3)
    assert FIXTURES.is_dir()

    print(f"Tensor basics OK: shape={shifted.shape}, mean={shifted.mean().item():.4f}")


if __name__ == "__main__":
    main()
