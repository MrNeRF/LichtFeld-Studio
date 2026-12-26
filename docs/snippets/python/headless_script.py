"""Headless automation script run via: LichtFeld-Studio --headless --python-script."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import lichtfeld as lf

FIXTURES = Path(os.environ.get("LFS_FIXTURES", Path(__file__).resolve().parents[1] / "fixtures"))


def main() -> None:
    lf.log.info(f"Starting headless job on LichtFeld plugin API {lf.PLUGIN_API_VERSION}")

    # Collect runtime and CUDA diagnostics
    diag = lf.diagnostics.collect()
    assert isinstance(diag, dict)

    # Load and filter a Gaussian splat in headless mode
    loaded = lf.io.load(FIXTURES / "mini.ply")
    splat = loaded.splat_data
    assert splat is not None
    initial_count = splat.num_points

    below_ground = splat.means_raw[:, 1] < 0.0
    splat.soft_delete(below_ground)
    removed = splat.apply_deleted()
    assert removed > 0
    assert splat.num_points == initial_count - removed

    # Export filtered splat to both PLY and SPZ v4 inside an isolated temp directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir)
        out_ply = out_dir / "filtered.ply"
        out_spz = out_dir / "filtered.spz"
        lf.io.save_ply(splat, out_ply)
        lf.io.save_spz(splat, out_spz, version=4)

        check_spz = lf.io.load(out_spz)
        assert check_spz.splat_data is not None
        assert check_spz.splat_data.num_points == splat.num_points

    # Verify a .licht project container headlessly
    ver = lf.io.verify_project_file(FIXTURES / "mini.licht")
    assert ver.status == lf.io.ProjectVerificationStatus.VERIFIED

    # Evaluate a multi-track animation clip without opening a GUI window
    timeline = lf.animation.Timeline()
    clip = timeline.animation_clip()
    track = clip.add_track("float", "node:Model.opacity")
    track.add_keyframe(0.0, 0.2, easing="linear")
    track.add_keyframe(2.0, 1.0, easing="linear")
    mid = clip.evaluate(1.0)
    assert abs(float(mid["node:Model.opacity"]) - 0.6) < 1e-4

    lf.log.info(f"Headless job finished: kept {splat.num_points}/{initial_count} gaussians")
    print(f"Headless OK: kept {splat.num_points}/{initial_count} gaussians, clip@1s={mid}")


if __name__ == "__main__":
    main()
