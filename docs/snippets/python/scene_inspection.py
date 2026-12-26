"""Inspect SplatData tensors, COLMAP datasets, cameras, and 4x4 transforms."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import lichtfeld as lf

FIXTURES = Path(os.environ.get("LFS_FIXTURES", Path(__file__).resolve().parents[1] / "fixtures"))


def main() -> None:
    # 1. Inspect SplatData raw views vs activated values
    splat_result = lf.io.load(FIXTURES / "mini.ply")
    sd = splat_result.splat_data
    assert sd is not None

    means = sd.means_raw           # [N, 3] CUDA view
    opacity = sd.get_opacity()     # [N] sigmoid-activated opacity in (0, 1)
    scaling = sd.get_scaling()     # [N, 3] exp-activated world scales
    rotation = sd.get_rotation()   # [N, 4] normalized quaternions (w, x, y, z)
    colors = sd.get_colors_rgb()   # [N, 3] RGB colors in [0, 1]

    assert means.shape == (sd.num_points, 3)
    assert opacity.shape == (sd.num_points,)
    assert scaling.shape == (sd.num_points, 3)
    assert rotation.shape == (sd.num_points, 4)
    assert colors.shape == (sd.num_points, 3)
    assert sd.active_sh_degree <= sd.max_sh_degree
    assert not sd.is_temporal

    # Compute spatial bounding box on GPU
    bbox_min = means.min(dim=0)
    bbox_max = means.max(dim=0)
    extent = np.asarray((bbox_max - bbox_min).numpy(), dtype=np.float32)
    assert np.all(extent > 0.0)

    # 2. Inspect a COLMAP dataset (cameras + sparse point cloud)
    dataset_dir = FIXTURES / "mini-dataset"
    info = lf.detect_dataset_info(str(dataset_dir))
    assert info.image_count > 0

    ds = lf.io.load(dataset_dir)
    assert ds.is_dataset
    assert ds.cameras is not None
    assert ds.point_cloud is not None

    cameras = ds.cameras.cameras()
    assert len(cameras) == info.image_count
    cam0 = cameras[0]
    assert cam0.focal_x > 0.0 and cam0.focal_y > 0.0
    assert cam0.rotation.shape == (3, 3)
    assert cam0.translation.shape == (3,)
    img = cam0.load_image()
    assert img.ndim == 3 and img.shape[0] == 3

    pc_means = ds.point_cloud.means
    assert pc_means.ndim == 2 and pc_means.shape[1] == 3 and pc_means.shape[0] > 0

    # 3. Compose and decompose column-major 4x4 scene transforms
    matrix = lf.compose_transform(
        translation=[1.5, -0.5, 2.0],
        euler_deg=[0.0, 45.0, 0.0],
        scale=[1.0, 1.0, 1.0],
    )
    parts = lf.decompose_transform(matrix)
    assert np.allclose(parts["translation"], [1.5, -0.5, 2.0], atol=1e-5)
    assert np.allclose(parts["rotation_euler_deg"], [0.0, 45.0, 0.0], atol=1e-3)

    # Live GUI scene access returns Scene inside the viewer, None in standalone Python
    live_scene = lf.get_scene()
    if live_scene is not None:
        assert live_scene.is_valid()

    print(
        f"Inspection OK: splat={sd.num_points} pts, extent={extent.round(3).tolist()}, "
        f"dataset={len(cameras)} cameras, sparse={pc_means.shape[0]} pts"
    )


if __name__ == "__main__":
    main()
