"""Filter, recolor, soft-delete, restore, and compact Gaussian splats."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import lichtfeld as lf

FIXTURES = Path(os.environ.get("LFS_FIXTURES", Path(__file__).resolve().parents[1] / "fixtures"))


def main() -> None:
    loaded = lf.io.load(FIXTURES / "mini.ply")
    sd = loaded.splat_data
    assert sd is not None
    original_count = sd.num_points
    assert original_count > 0

    # 1. Edit RGB colors on CUDA through the SH0 color helper
    colors = sd.get_colors_rgb().clone()
    boosted = (colors * 0.8 + 0.1).clamp(0.0, 1.0)
    sd.set_colors_rgb(boosted)
    assert np.allclose(
        np.asarray(sd.get_colors_rgb().numpy(), dtype=np.float32),
        np.asarray(boosted.numpy(), dtype=np.float32),
        atol=1e-4,
    )

    # 2. Build a boolean mask selecting Gaussians in the positive-X half-space
    means = sd.means_raw
    x_coords = means[:, 0]
    positive_x = x_coords > 0.0
    selected_count = int(positive_x.sum().item())
    assert 0 < selected_count < original_count

    # 3. Non-destructive soft delete, restore, and full clear
    previous_mask = sd.soft_delete(positive_x)
    assert sd.has_deleted_mask()
    assert sd.visible_count() == original_count - selected_count
    assert previous_mask.shape == (original_count,)

    sd.undelete(positive_x)
    assert sd.visible_count() == original_count

    # 4. Permanently compact soft-deleted Gaussians and export the cropped splat
    sd.soft_delete(positive_x)
    removed = sd.apply_deleted()
    assert removed == selected_count
    assert sd.num_points == original_count - selected_count

    # In a live GUI scene, call scene.notify_changed() after editing node.splat_data()
    live_scene = lf.get_scene()
    if live_scene is not None:
        live_scene.notify_changed()

    with tempfile.TemporaryDirectory() as tmp_dir:
        cropped_path = Path(tmp_dir) / "cropped.ply"
        lf.io.save_ply(sd, cropped_path)
        reloaded = lf.io.load(cropped_path)
        assert reloaded.splat_data is not None
        assert reloaded.splat_data.num_points == original_count - selected_count
        assert float(reloaded.splat_data.means_raw[:, 0].max().item()) <= 0.0

    print(
        f"Selection & editing OK: {original_count} -> {sd.num_points} gaussians "
        f"(removed {removed})"
    )


if __name__ == "__main__":
    main()
