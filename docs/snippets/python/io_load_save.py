"""Load, save, convert, and inspect .ply, .spz, .sog, and .licht files via lf.io."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import lichtfeld as lf

FIXTURES = Path(os.environ.get("LFS_FIXTURES", Path(__file__).resolve().parents[1] / "fixtures"))


def main() -> None:
    ply_path = FIXTURES / "mini.ply"
    licht_path = FIXTURES / "mini.licht"

    # Format discovery and file classification
    formats = lf.io.get_supported_formats()
    extensions = lf.io.get_supported_extensions()
    assert len(formats) > 0 and len(extensions) > 0
    assert lf.io.is_gaussian_splat_ply(ply_path)
    assert lf.io.is_dataset_path(FIXTURES / "mini-dataset")

    # Load a Gaussian splat PLY into memory
    loaded = lf.io.load(ply_path)
    splat = loaded.splat_data
    assert splat is not None
    assert splat.num_points > 0
    assert not loaded.is_dataset

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir)

        # Save PLY (with a custom per-vertex float attribute), SPZ v4 (zstd), and SOG
        out_ply = out_dir / "export.ply"
        out_spz = out_dir / "export.spz"
        out_sog = out_dir / "export.sog"

        confidence = np.linspace(0.2, 1.0, splat.num_points, dtype=np.float32)
        lf.io.save_ply(splat, out_ply, binary=True, extra_attributes={"confidence": confidence})
        lf.io.save_spz(splat, out_spz, version=4)
        lf.io.save_sog(splat, out_sog, kmeans_iterations=5, use_gpu=True)

        # Reload and verify point counts across all formats
        reloaded_ply = lf.io.load(out_ply)
        reloaded_spz = lf.io.load(out_spz)
        reloaded_sog = lf.io.load(out_sog)
        assert reloaded_ply.splat_data is not None
        assert reloaded_spz.splat_data is not None
        assert reloaded_sog.splat_data is not None

        assert reloaded_ply.splat_data.num_points == splat.num_points
        assert reloaded_spz.splat_data.num_points == splat.num_points
        assert reloaded_sog.splat_data.num_points == splat.num_points
        assert np.allclose(
            np.asarray(reloaded_ply.splat_data.means_raw.numpy(), dtype=np.float32),
            np.asarray(splat.means_raw.numpy(), dtype=np.float32),
            atol=1e-4,
        )

        # Inspect, verify, and export a .licht project file without opening the GUI
        inspection = lf.io.inspect_project(licht_path)
        verification = lf.io.verify_project_file(licht_path)
        storage = lf.io.project_storage_stats(licht_path)
        details = lf.io.inspect_project_details(licht_path)

        assert inspection.project_uuid != ""
        assert verification.status == lf.io.ProjectVerificationStatus.VERIFIED
        assert verification.verified_chunks > 0
        assert storage.physical_bytes > 0
        assert details.scene_graph.node_counts_by_type.get("splat", 0) >= 1

        from_licht = out_dir / "from_project.ply"
        exported = lf.io.export_project_as(licht_path, "ply", from_licht)
        assert exported.gaussian_count == splat.num_points
        assert from_licht.is_file() and exported.bytes_written > 0

    print(
        f"IO round-trip OK: {splat.num_points} gaussians across PLY/SPZ/SOG "
        f"+ verified .licht ({verification.verified_chunks} chunks)"
    )


if __name__ == "__main__":
    main()
