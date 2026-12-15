# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene reconstruction must not change the ground-truth reference's sampling."""

import os
import time
from contextlib import nullcontext

import pytest

from runtime_test_app import isolated_app
from test_api_camera_project_runtime import _editor
from test_render_capture_camera import _capture
from test_render_capture_environment import _splat_fixture
from test_render_on_demand_idle import _initialize, _tool

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


def _python(endpoint, code):
    return _editor(endpoint, "import lichtfeld as lf\n" + code)


def _image(endpoint):
    # Let resize/reconstruction feedback settle, then read the presented frame.
    time.sleep(0.6)
    _capture(endpoint, {})
    time.sleep(0.6)
    result, image = _capture(endpoint, {})
    assert image is not None, result
    return image


def _settings(endpoint, **settings):
    _tool(endpoint, "render_settings_set", settings)
    return _image(endpoint)


def _reference(image):
    return image.crop((image.width // 10, image.height // 5,
                       image.width * 2 // 5, image.height * 4 // 5))


@pytest.fixture(scope="module")
def comparison(tmp_path_factory):
    from PIL import Image

    directory = tmp_path_factory.mktemp("gt-reconstruction")
    dataset = directory / "dataset"
    images = dataset / "images"
    sparse = dataset / "sparse" / "0"
    images.mkdir(parents=True)
    sparse.mkdir(parents=True)
    # An odd aspect ratio exposes rounding of the presentation rectangle at
    # reduced scene resolutions. Fine detail makes resampling visible.
    for index in range(2):
        image = Image.new("RGB", (618, 410))
        image.putdata([((x * 31 + index * 71) % 256, (y * 37) % 256,
                        ((x + y) * 19) % 256)
                       for y in range(410) for x in range(618)])
        image.save(images / f"{index}.png")
    (sparse / "cameras.txt").write_text("1 PINHOLE 618 410 580 580 309 205\n")
    (sparse / "images.txt").write_text(
        "1 1 0 0 0 0 0 4 1 0.png\n\n2 1 0 0 0 0.3 0 4 1 1.png\n\n")
    (sparse / "points3D.txt").write_text("".join(
        f"{y * 20 + x + 1} {(x - 9.5) * .1} {(y - 9.5) * .1} 0 200 100 50 0\n"
        for y in range(20) for x in range(20)))
    model = directory / "synthetic.ply"
    _splat_fixture(model)
    configured = os.environ.get("LFS_GT_RECONSTRUCTION_ENDPOINT")
    with (nullcontext(configured) if configured else isolated_app(directory)) as endpoint:
        _initialize(endpoint)
        _tool(endpoint, "scene_load_dataset", {
            "path": str(dataset), "output_path": str(directory / "output"),
            "min_track_length": 0, "max_iterations": 3,
        })
        job = _tool(endpoint, "runtime_job_wait", {
            "job_id": "import.dataset", "until": "inactive", "timeout_ms": 60000,
        })
        assert not job.get("timed_out") and job.get("status") != "failed", job
        _python(endpoint, f"s = lf.io.load({str(model)!r}).splat_data\n"
                "lf.get_scene().add_splat('synthetic', s.means_raw, s.sh0_raw, s.shN_raw, "
                "s.scaling_raw, s.rotation_raw, s.opacity_raw, s.active_sh_degree, s.scene_scale)\n"
                "lf.ui.go_to_camera_view(0)\nlf.ui.toggle_gt_comparison()\n"
                "lf.ui.set_gt_comparison_mode('rgb')\n"
                "assert lf.ui.is_gt_comparison_active()")
        _settings(endpoint, point_cloud_mode=False, environment_mode=0, show_grid=False)
        yield endpoint


def test_depth_of_field_leaves_ground_truth_comparison_unchanged(comparison, tmp_path):
    from PIL import ImageChops

    from viewer_mesh_test_support import MESH_CODE, viewport_image
    endpoint = comparison
    _python(endpoint, "lf.get_render_settings().depth_of_field = False")
    before = _image(endpoint)
    try:
        _python(endpoint, """lf.get_render_settings().depth_of_field = True
assert not lf.viewport_depth_of_field_eligible()
assert not lf.begin_viewport_focus_pick()
""")
        assert ImageChops.difference(before, _image(endpoint)).getbbox() is None

        extra = tmp_path / "extra-splat.ply"
        _splat_fixture(extra)
        _python(endpoint, f"""lf.ui.toggle_gt_comparison()
assert not lf.ui.is_gt_comparison_active()
s = lf.get_render_settings()
s.point_cloud_mode = False
lf.set_node_visibility('synthetic', True)
# With one imported splat and no training model, the dataset still draws its point cloud.
assert not lf.viewport_depth_of_field_eligible()
assert not lf.begin_viewport_focus_pick()
geometry = lf.io.load({str(extra)!r}).splat_data
lf.get_scene().add_splat('dof-extra', geometry.means_raw, geometry.sh0_raw, geometry.shN_raw,
                         geometry.scaling_raw, geometry.rotation_raw, geometry.opacity_raw,
                         geometry.active_sh_degree, geometry.scene_scale)
original_optics = (s.aperture_fstop, s.focus_distance, s.lens_scene_units_per_meter, s.raster_backend)
original_frustums = s.show_camera_frustums
s.raster_backend = "3dgut"
lf.set_node_visibility('synthetic', True)
lf.select_node('synthetic')
lf.set_node_visualizer_world_transform('synthetic', [1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0., 0.,0.,0.,1.], record_history=False)
assert lf.viewport_depth_of_field_eligible()
lf.set_camera((0.23, -0.17, 2), (0.23, -0.17, 0))
s.aperture_fstop = 1.4
s.focus_distance = 0.6
s.lens_scene_units_per_meter = 5.0
s.depth_of_field = False
""")
        sharp = viewport_image(endpoint, tmp_path, "dataset-sharp", require_green=False)
        _python(endpoint, "s.depth_of_field = True")
        blurred = viewport_image(endpoint, tmp_path, "dataset-blur", require_green=False)
        assert ImageChops.difference(sharp, blurred).getbbox() is not None

        # 3DGS also needs full exact depth when the frustum overlay requests
        # exact depth only at its sample pixels.
        _python(endpoint, """s.raster_backend = "3dgs"
s.show_camera_frustums = True
lf.set_camera((0.23, -0.17, 6), (0.23, -0.17, 0))
s.focus_distance = 6.0
""")
        focused_frustums = viewport_image(endpoint, tmp_path, "frustums-focused", require_green=False)
        _python(endpoint, "s.focus_distance = 0.6")
        blurred_frustums = viewport_image(endpoint, tmp_path, "frustums-blurred", require_green=False)
        assert ImageChops.difference(focused_frustums, blurred_frustums).getbbox() is not None
        _python(endpoint, """s.show_camera_frustums = original_frustums
s.raster_backend = "3dgut"
lf.set_camera((0.23, -0.17, 2), (0.23, -0.17, 0))
""")

        _python(endpoint, """s.point_cloud_mode = True
assert not lf.viewport_depth_of_field_eligible()
assert not lf.begin_viewport_focus_pick()
s.point_cloud_mode = False
lf.get_scene().remove_node('dof-extra')
lf.set_node_visibility('synthetic', False)
assert not lf.viewport_depth_of_field_eligible()
assert not lf.begin_viewport_focus_pick()
""")
        points = _image(endpoint)
        _python(endpoint, "s.depth_of_field = False")
        assert ImageChops.difference(points, _image(endpoint)).getbbox() is None

        _python(endpoint, MESH_CODE)
        _python(endpoint, """s.depth_of_field = True
assert not lf.viewport_depth_of_field_eligible()
assert not lf.begin_viewport_focus_pick()
lf.set_node_visibility('PointCloud', False)
assert lf.viewport_depth_of_field_eligible()
assert lf.begin_viewport_focus_pick()
lf.set_node_visibility('QA_mesh', False)
assert not lf.viewport_depth_of_field_eligible()
assert not lf.begin_viewport_focus_pick()
""")
    finally:
        _python(endpoint, """lf.get_render_settings().depth_of_field = False
lf.get_render_settings().point_cloud_mode = False
if any(node.name == 'dof-extra' for node in lf.get_scene().get_nodes()):
    lf.get_scene().remove_node('dof-extra')
if any(node.name == 'QA_mesh' for node in lf.get_scene().get_nodes()):
    lf.get_scene().remove_node('QA_mesh')
lf.set_node_visibility('PointCloud', True)
lf.set_node_visibility('synthetic', True)
if "original_optics" in globals():
    s.aperture_fstop, s.focus_distance, s.lens_scene_units_per_meter, s.raster_backend = original_optics
    s.show_camera_frustums = original_frustums
lf.ui.go_to_camera_view(0)
if not lf.ui.is_gt_comparison_active():
    lf.ui.toggle_gt_comparison()
""")


def test_gt_divider_spans_letterbox_bars(comparison, tmp_path):
    from viewer_mesh_test_support import viewport_image

    # Move clear of the GT toolbar. Use the actual window, since the divider
    # is an overlay and must stay out of the reference pixels.
    try:
        _settings(comparison, split_position=0.7)
        view = viewport_image(comparison, tmp_path, "gt-divider", require_green=False)
        margin = (view.height - view.width * 410 / 618) / 2
        if margin < 8:
            pytest.skip("This window has no horizontal letterbox bars")
        x = round(view.width * 0.7)
        for y in (round(margin / 2), view.height - 5):
            assert view.getpixel((x, y)) != view.getpixel((x - 16, y))
    finally:
        _settings(comparison, split_position=0.5)


@pytest.mark.parametrize("scale", [1.0, 0.5, 0.25])
@pytest.mark.parametrize("preset", ["quality", "balanced", "performance"])
def test_reconstruction_preserves_reference(comparison, tmp_path, scale, preset):
    from PIL import ImageChops

    endpoint = comparison
    native = _settings(endpoint, render_scale=scale,
                       scene_upscaler="native", scene_upscaler_preset="native")
    reconstructed = _settings(endpoint, scene_upscaler="spatial", scene_upscaler_preset=preset)
    restored = _settings(endpoint, scene_upscaler="native", scene_upscaler_preset="native")
    for name, image in [("native", native), ("reconstructed", reconstructed), ("restored", restored)]:
        image.save(tmp_path / f"{name}.png")
    reference = _reference(native)
    assert all(high - low > 30 for low, high in reference.getextrema()), "reference is missing"
    if scale == 1.0 and preset == "performance":
        right = (native.width * 3 // 5, native.height // 5,
                 native.width * 9 // 10, native.height * 4 // 5)
        assert ImageChops.difference(native.crop(right), reconstructed.crop(right)).getbbox() is not None
    # Existing native presentation and round-trip restoration must stay exact.
    assert ImageChops.difference(native, restored).getbbox() is None
    assert ImageChops.difference(reference, _reference(reconstructed)).getbbox() is None


def test_camera_navigation_and_reference_restoration(comparison):
    from PIL import ImageChops

    endpoint = comparison
    _settings(endpoint, render_scale=1.0, scene_upscaler="native", scene_upscaler_preset="native")
    _python(endpoint, "lf.ui.go_to_camera_view(0)")
    first = _image(endpoint)
    _python(endpoint, "lf.ui.go_to_camera_view(1)")
    second = _image(endpoint)
    _python(endpoint, "lf.ui.go_to_camera_view(0)")
    restored = _image(endpoint)
    assert ImageChops.difference(_reference(first), _reference(second)).getbbox() is not None
    assert ImageChops.difference(first, restored).getbbox() is None


def test_viewport_dof_waits_until_training_has_finished(tmp_path):
    from crop_role_runtime import finish_training, pause_training, training_app

    with training_app(tmp_path) as endpoint:
        _python(endpoint, """
lf.get_render_settings().raster_backend = "3dgut"
lf.get_render_settings().depth_of_field = True
assert not lf.viewport_depth_of_field_eligible()
assert not lf.begin_viewport_focus_pick()
""")
        pause_training(endpoint)
        _python(endpoint, """
assert not lf.viewport_depth_of_field_eligible()
assert not lf.begin_viewport_focus_pick()
""")
        finish_training(endpoint)
        _python(endpoint, "assert lf.viewport_depth_of_field_eligible()")
