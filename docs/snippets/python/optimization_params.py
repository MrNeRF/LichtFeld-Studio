"""Inspect OptimizationParams, DatasetParams, enums, and v0.5.5 JSON config presets."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import lichtfeld as lf

FIXTURES = Path(os.environ.get("LFS_FIXTURES", Path(__file__).resolve().parents[1] / "fixtures"))


def main() -> None:
    opt = lf.optimization_params()
    ds = lf.dataset_params()

    # Property registries are always available for schema inspection and UI binding
    opt_props = opt.get_all_properties()
    ds_props = ds.get_all_properties()
    assert "iterations" in opt_props
    assert "strategy" in opt_props
    assert "max_cap" in opt_props
    assert "sh_degree" in opt_props
    assert "test_every" in ds_props
    assert "resize_factor" in ds_props

    iter_info = opt.prop_info("iterations")
    strategy_info = opt.prop_info("strategy")
    test_every_info = ds.prop_info("test_every")
    assert iter_info["default"] == 30000
    assert strategy_info["default"] == "mrnf"
    assert test_every_info["default"] == 8

    # Verify v0.5.5 training enum surfaces
    assert lf.MaskMode.SEGMENT.name == "SEGMENT"
    assert lf.BackgroundMode.SOLID_COLOR.name == "SOLID_COLOR"
    assert lf.EvalSpace.DISTORTED.name == "DISTORTED"
    assert lf.EvalBitDepth.AUTO.name == "AUTO"
    assert lf.DensifyErrorMap.SSIM_CS.name == "SSIM_CS"
    assert lf.NormalLossSpace.AUTO.name == "AUTO"

    # Inside the GUI/app runtime, opt.has_params() is True and live values can be tuned
    if opt.has_params():
        original_iters = opt.iterations
        opt.set_scaled_iterations(15000)
        assert opt.validate() == ""
        opt.set_scaled_iterations(original_iters)

    # Author a valid v0.5.5 optimization JSON config for CLI --config runs
    config_payload = {
        "strategy": "mrnf",
        "iterations": 30000,
        "max_cap": 1500000,
        "sh_degree": 3,
        "means_lr": 2.18e-5,
        "shs_lr": -1.0,
        "opacity_lr": 0.025,
        "scaling_lr": 0.00828,
        "rotation_lr": 0.0015,
        "lambda_dssim": 0.22,
        "min_opacity": 0.00392,
        "start_refine": 0,
        "stop_refine": 28500,
        "refine_every": 163,
        "use_ppisp": True,
        "calibration_correction": True,
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "mrnf_preset.json"
        config_path.write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")
        reloaded = json.loads(config_path.read_text(encoding="utf-8"))
        assert reloaded["strategy"] == "mrnf"
        assert reloaded["iterations"] == 30000

    assert FIXTURES.is_dir()
    print(
        f"Params OK: {len(opt_props)} optimization properties, "
        f"{len(ds_props)} dataset properties (default strategy={strategy_info['default']})"
    )


if __name__ == "__main__":
    main()
