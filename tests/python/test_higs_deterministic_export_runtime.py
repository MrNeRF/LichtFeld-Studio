# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generated depth ties through Python, PNG export and MCP capture entrypoints."""

import json
import math
import struct

import pytest

from runtime_test_app import isolated_app
from test_api_camera_project_runtime import _editor
from test_render_capture_camera import _capture
from test_render_capture_environment import _splat_fixture
from test_render_on_demand_idle import _tool

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


@pytest.mark.parametrize("route", ["capture", "png"])
@pytest.mark.parametrize("side", [5, 65], ids=["single-partition", "multiple-partitions"])
def test_render_exports_preserve_splat_coverage(tmp_path, route, side):
    from PIL import Image, ImageStat

    model = tmp_path / "translucent-grid.ply"
    _splat_fixture(model, side=side)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, """
import lichtfeld as lf
lf.toggle_ui()
lf.set_camera((0., 0., 2.), (0., 0., 0.))
settings = lf.get_render_settings()
settings.raster_backend = "3dgs"
settings.focal_length_mm = 35
settings.show_grid = False
settings.show_coord_axes = False
settings.show_pivot = False
""")
        # The centered grid covers the central square at this camera pose.
        # Check each cell against an absolute floor, even on the first frame.
        for frame in range(48):
            if route == "png":
                output = tmp_path / "viewport.png"
                # Change the render extent to exercise reuse across exports.
                size = (512, 768) if frame % 2 == 0 else (384, 576)
                _editor(endpoint, f"""lf.export_viewport_image(
    {str(output)!r}, width={size[0]}, height={size[1]}, include_provenance=False)
""")
                with Image.open(output) as exported:
                    image = exported.convert("RGB")
                assert image.size == size
            else:
                result, image = _capture(endpoint, {})
                assert image is not None, result
            width, height = image.size
            cell = min(width, height) * 3 // 25
            left = (width - 5 * cell) // 2
            top = (height - 5 * cell) // 2
            for row in range(5):
                for column in range(5):
                    x, y = left + column * cell, top + row * cell
                    red = ImageStat.Stat(image.crop((x, y, x + cell, y + cell))).mean[0]
                    assert red > 40, (route, side * side, frame, image.size, row, column, red)


def _depth_ties(path):
    properties = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
                  "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    count = 8193
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {count}\n"
    header += "".join(f"property float {name}\n" for name in properties) + "end_header\n"
    with path.open("wb") as output:
        output.write(header.encode())
        for index in range(count):
            colors = [(0.45 if (index // 64) % 3 == channel else -0.45) / 0.28209479177387814
                      for channel in range(3)]
            output.write(struct.pack("<17f", 0, 0, 0, 0, 0, 0, *colors,
                                     math.log(.01 / .99), *([math.log(.1)] * 3), 1, 0, 0, 0))


@pytest.mark.parametrize("split", [False, True], ids=["single", "independent"])
def test_offline_pixels_repeat_with_exact_depth_ties(tmp_path, split):
    from PIL import Image

    model = tmp_path / "depth-ties.ply"
    _depth_ties(model)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _tool(endpoint, "render_settings_set", {
            "raster_backend": "3dgs", "render_scale": 1.,
            "show_grid": False, "show_coord_axes": False, "show_pivot": False,
        })
        if split:
            # Independent views are screen areas, each with its own camera and settings.
            _editor(endpoint, """
import lichtfeld as lf
view = next(area for area in lf.ui.screen.areas() if area['is_view'])['id']
assert lf.ui.screen.split(view, 'vertical', .5)
views = [area['id'] for area in lf.ui.screen.areas() if area['is_view']]
assert len(views) == 2
for area in views:
    lf.ui.screen.set_view_camera(area, (0., 0., 4.), (0., 0., 0.), (0., 1., 0.))
    lf.ui.screen.set_view_settings(area, show_grid=False, show_coord_axes=False, show_pivot=False)
""")
        _editor(endpoint, """
import lichtfeld as lf
from array import array

def pixel_bytes(image):
    # Preserve float32 pixels without NumPy or 8-bit quantization.
    return array('f', image.cpu().flatten().tolist()).tobytes()

for panel in ['left', 'right']:
    lf.set_camera((0., 0., 4.), (0., 0., 0.), (0., 1., 0.), panel=panel)
""")
        export_reference = None
        capture_reference = None
        for mode in ["alpha_blend", "stochastic", "steady_splats"]:
            _tool(endpoint, "render_settings_set", {"transparency_mode": mode})
            # Float output and the synchronous capture callback must both rebuild
            # deterministic frames, even after stochastic interactive redraws.
            _editor(endpoint, """
first = lf.render_at((0., 0., 4.), (0., 0., 0.), 64, 64)
second = lf.render_at((0., 0., 4.), (0., 0., 0.), 64, 64)
assert first is not None and second is not None
assert pixel_bytes(first) == pixel_bytes(second)
first_capture = lf.capture_viewport()
second_capture = lf.capture_viewport()
assert first_capture is not None and second_capture is not None
assert pixel_bytes(first_capture.image) == pixel_bytes(second_capture.image)
""")
            paths = [tmp_path / f"{mode}-{frame}.png" for frame in range(2)]
            # Default dimensions exercise the split-view capture export branch.
            for path in paths:
                _editor(endpoint, f"lf.export_viewport_image({json.dumps(str(path))}, include_provenance=False)")
            with Image.open(paths[0]) as first, Image.open(paths[1]) as second:
                assert first.size == second.size
                pixels = (first.size, first.tobytes())
                assert pixels == (second.size, second.tobytes())
                if export_reference is None:
                    export_reference = pixels
                assert pixels == export_reference

            for _ in range(2):
                result, image = _capture(endpoint, {})
                assert image is not None, result
                assert max(high for low, high in image.getextrema()) > 0
                captured = (image.size, image.tobytes())
                if capture_reference is None:
                    capture_reference = captured
                assert captured == capture_reference
