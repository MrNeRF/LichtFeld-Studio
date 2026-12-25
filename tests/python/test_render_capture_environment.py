# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport captures preserve environment backgrounds and alpha compositing."""

import math
import struct
import time

import pytest

from test_api_camera_project_runtime import _editor
from test_render_capture_camera import _capture
from test_render_on_demand_idle import _ledger, _tool
from runtime_test_app import isolated_app

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


def test_dof_supersampling_waits_until_training_has_finished(tmp_path):
    from PIL import Image

    from crop_role_runtime import finish_training, pause_training, training_app

    with training_app(tmp_path) as endpoint:
        _editor(endpoint, """import lichtfeld as lf
s = lf.get_render_settings()
s.raster_backend = "3dgut"
s.depth_of_field = True
lf.set_camera((0., 0., 4.), (0., 0., 0.))
""")

        def assert_export_rejected(path):
            _editor(endpoint, f"""for options in (dict(dof_supersampling=2), dict(dof_samples=64)):
    try:
        lf.export_viewport_image({str(path)!r}, width=320, height=240, **options)
    except ValueError as error:
        assert "training to finish" in str(error), error
    else:
        raise AssertionError(f"Depth of field export with {{options}} unexpectedly succeeded")
""")
            assert not path.exists()

        assert_export_rejected(tmp_path / "running.png")
        pause_training(endpoint)
        assert_export_rejected(tmp_path / "paused.png")
        finish_training(endpoint)
        finished = tmp_path / "finished.png"
        _editor(endpoint, f"""lf.export_viewport_image(
    {str(finished)!r}, width=320, height=240, dof_supersampling=2)
""")
        with Image.open(finished) as image:
            assert image.size == (320, 240)


def _write_splats(path, vertices):
    properties = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
                  "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n"
    header += "".join(f"property float {name}\n" for name in properties) + "end_header\n"
    with path.open("wb") as output:
        output.write(header.encode())
        for vertex in vertices:
            output.write(struct.pack("<17f", *vertex))


def _splat_fixture(path, *, side=5):
    # A translucent colored grid exposes accidental straight-alpha RGB capture.
    step = 1.0 / (side - 1)
    scale = -2 + math.log(step * 4)
    _write_splats(path, [
        (x * step - 0.5, y * step - 0.5, 0, 0, 0, 0,
         1.5, 0.6, -0.5, 0, scale, scale, scale, 1, 0, 0, 0)
        for y in range(side) for x in range(side)
    ])


@pytest.mark.parametrize("backend", ["3dgs", "3dgut"])
def test_extreme_dof_does_not_sharpen_translucent_splat_edge(tmp_path, backend):
    from PIL import Image

    def splat(x, y, z, gray, opacity, sx, sy):
        dc = (gray - 0.5) / 0.2820947918
        return (x, y, z, 0, 0, 0, dc, dc, dc, math.log(opacity / (1 - opacity)),
                math.log(sx), math.log(sy), math.log(0.002), 1, 0, 0, 0)

    model = tmp_path / "overlapping-splats.ply"
    # The striped back plane makes leakage at the median-depth contour visible.
    background = [
        splat(x * 0.045, y * 0.035, 6, 0.94 if y % 4 < 2 else 0.06, 0.99, 0.048, 0.024)
        for y in range(-42, 43) for x in range(-60, 61)
    ]
    _write_splats(model, background + [splat(0, 0, 1.75, 0.4, 0.85, 0.13, 0.13)])

    def edge_step(image):
        # The upper intersection of the center column with the coverage contour.
        column = [image.getpixel((300, y)) for y in range(213, 231)]
        return max(abs(a - b) for a, b in zip(column, column[1:]))

    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, f"""import lichtfeld as lf
lf.set_camera((0, 0, 0), (0, 0, -1))
s = lf.get_render_settings()
s.raster_backend = {backend!r}
s.show_grid = False
s.focal_length_mm = 70
s.lens_scene_units_per_meter = 1
s.render_scale = 0.75
s.aperture_fstop = 0.7
""")
        images = []
        for name, enabled, focus in (("pinhole", False, 6), ("near", True, 0.01), ("far", True, 100000)):
            output = tmp_path / f"{name}.png"
            _editor(endpoint, f"""s.depth_of_field = {enabled!r}
s.focus_distance = {focus!r}
lf.export_viewport_image({str(output)!r}, width=600, height=800, include_provenance=False)
""")
            with Image.open(output) as image:
                images.append(image.convert("L"))
        pinhole, *defocused = images
        # Check that the sampled stripe actually passes through the front splat.
        assert pinhole.getpixel((300, 220)) - pinhole.getpixel((80, 220)) > 16
        assert all(_difference(pinhole, image) > 1 for image in defocused)
        baseline = edge_step(pinhole)
        near_step, far_step = map(edge_step, defocused)
        assert max(near_step, far_step) <= baseline, (near_step, far_step, baseline)


@pytest.fixture(scope="module")
def capture_endpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp("environment-capture")
    model = directory / "translucent.ply"
    _splat_fixture(model)
    with isolated_app(directory) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        yield endpoint


def _settings(endpoint, **settings):
    _tool(endpoint, "render_settings_set", settings)
    # A settings write schedules a frame; captures do not themselves advance it.
    time.sleep(0.2)
    _capture(endpoint, {})
    time.sleep(0.2)


def _image(endpoint):
    result, image = _capture(endpoint, {})
    assert image is not None, result
    return image


def _difference(first, second):
    from PIL import ImageChops, ImageStat

    assert first.size == second.size
    return max(ImageStat.Stat(ImageChops.difference(first, second)).mean)


@pytest.mark.parametrize("backend", ["3dgs", "3dgut"])
def test_camera_postprocess_focus_and_diagnostic_bypass(tmp_path, backend):
    model = tmp_path / "focus-plane.ply"
    _splat_fixture(model)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _assert_camera_postprocess(endpoint, backend, tmp_path)


def _assert_camera_postprocess(endpoint, backend, tmp_path):
    from PIL import ImageFilter, ImageStat
    _editor(endpoint, f"""import lichtfeld as lf
lf.set_camera((0, 0, 2), (0, 0, 0))
s = lf.get_render_settings()
s.raster_backend = {backend!r}
s.show_grid = False
s.show_pivot = False
s.show_coord_axes = False
s.focal_length_mm = 35
s.lens_scene_units_per_meter = 5
s.aperture_fstop = 1.4
s.focus_distance = 2
s.depth_of_field = False
assert lf.viewport_depth_of_field_eligible()
assert not lf.begin_viewport_focus_pick()
""")
    # The disabled capture can use the splat-only image. For sharpness
    # compare two focus distances through the same composed capture path.
    initial_capture = _image(endpoint)
    response = _tool(endpoint, "render_settings_set", {
        "depth_of_field": True,
        "focus_distance": 2.0,
        "aperture_fstop": 1.4,
        "lens_scene_units_per_meter": 5.0,
        "show_focus_point": False,
    })
    assert response["success"], response
    settings = _tool(endpoint, "render_settings_get")["settings"]
    assert settings["depth_of_field"]
    assert settings["focus_distance"] == pytest.approx(2.0)
    assert settings["aperture_fstop"] == pytest.approx(1.4)
    assert settings["lens_scene_units_per_meter"] == pytest.approx(5.0)
    assert not settings["show_focus_point"]
    focused_capture = _image(endpoint)
    assert _difference(focused_capture, _image(endpoint)) == 0
    _editor(endpoint, "lf.get_render_settings().focus_distance = 0.6")
    defocused_capture = _image(endpoint)
    focused_capture.save(tmp_path / "focused.png")
    defocused_capture.save(tmp_path / "defocused.png")
    width, height = focused_capture.size
    region = (width // 4, height // 4, 3 * width // 4, 3 * height // 4)

    def edge_energy(image):
        return ImageStat.Stat(image.convert("L").filter(ImageFilter.FIND_EDGES).crop(region)).mean[0]

    assert edge_energy(focused_capture) > edge_energy(defocused_capture) * 1.1
    assert _difference(defocused_capture, _image(endpoint).convert("RGB")) == 0
    # The same setting gives the same frame whether focus approached it from
    # the near or far side. Exercise both signs of the circle of confusion.
    _editor(endpoint, "lf.get_render_settings().focus_distance = 1.2")
    intermediate = _image(endpoint)
    _editor(endpoint, "lf.get_render_settings().focus_distance = 4.0")
    assert _difference(intermediate, _image(endpoint)) > 0
    _editor(endpoint, "lf.get_render_settings().focus_distance = 1.2")
    assert _difference(intermediate, _image(endpoint)) == 0

    _editor(endpoint, "lf.get_render_settings().depth_of_field = False")
    assert _difference(initial_capture, _image(endpoint).convert("RGB")) == 0

    _settings(endpoint, depth_view=True)
    diagnostics = _image(endpoint).convert("RGB")
    _editor(endpoint, """lf.get_render_settings().depth_of_field = True
assert not lf.viewport_depth_of_field_eligible()
assert not lf.begin_viewport_focus_pick()
assert not lf.viewport_focus_state()[1]
""")
    assert _difference(diagnostics, _image(endpoint).convert("RGB")) == 0
    _editor(endpoint, "lf.get_render_settings().depth_of_field = False")
    _settings(endpoint, depth_view=False)


def test_chromatic_aberration_composes_after_dof(capture_endpoint, tmp_path):
    from PIL import Image, ImageChops

    _editor(capture_endpoint, """import lichtfeld as lf
lf.set_camera((0, 0, 2), (0, 0, 0))
s = lf.get_render_settings()
s.raster_backend = "3dgs"
s.show_grid = False
s.show_pivot = False
s.depth_of_field = True
s.aperture_fstop = 1.4
s.focus_distance = 1.0
s.chromatic_shift = 0.8
s.chromatic_edge_bias = 0
""")
    def render(name, enabled, reverse=False, edge_bias=0, supersampling=1):
        path = tmp_path / (name + ".png")
        _editor(capture_endpoint, f"""s.chromatic_aberration_enabled = {enabled}
s.chromatic_reverse = {reverse}
s.chromatic_edge_bias = {edge_bias}
lf.export_viewport_image({str(path)!r}, width=641, height=421, include_provenance=False,
                         dof_supersampling={supersampling})
""")
        with Image.open(path) as image:
            return image.convert("RGB")

    try:
        _editor(capture_endpoint, "s.depth_of_field = False; s.chromatic_aberration_enabled = False")
        live_plain = _image(capture_endpoint)
        _editor(capture_endpoint, "s.chromatic_aberration_enabled = True")
        assert _difference(live_plain, _image(capture_endpoint)) > 0.1

        for dof in (False, True):
            _editor(capture_endpoint, f"s.depth_of_field = {dof}")
            plain = render(f"plain-{dof}", False)
            fringed = render(f"fringed-{dof}", True)
            reverse = render(f"reverse-{dof}", True, reverse=True)
            assert ImageChops.difference(fringed.getchannel("G"), reverse.getchannel("G")).getbbox() is None
            assert _difference(fringed, reverse) > 0.1
            if not dof:
                rejected = tmp_path / "chromatic-only-supersampling.png"
                _editor(capture_endpoint, f"""try:
    lf.export_viewport_image({str(rejected)!r}, width=641, height=421, dof_supersampling=2)
except ValueError as exc:
    assert "requires active depth of field" in str(exc), exc
else:
    raise AssertionError("chromatic-only supersampling was accepted")
""")
                assert not rejected.exists()
            if dof:
                assert ImageChops.difference(plain.getchannel("G"), fringed.getchannel("G")).getbbox() is None
                assert _difference(plain, fringed) > 0.1
                biased = render("biased", True, edge_bias=100)
                assert _difference(fringed, biased) > 0.025
                plain_4x = render("plain-4x", False, supersampling=4)
                fringed_4x = render("fringed-4x", True, supersampling=4)
                assert plain_4x.size == fringed_4x.size == (641, 421)
                assert ImageChops.difference(plain_4x.getchannel("G"), fringed_4x.getchannel("G")).getbbox() is None
                assert _difference(plain_4x, fringed_4x) > 0.1
    finally:
        _editor(capture_endpoint, "s.chromatic_aberration_enabled = False; s.depth_of_field = False")


@pytest.mark.parametrize("backend", ["3dgs", "3dgut"])
def test_camera_atmosphere_respects_clear_zone_and_export_depth(tmp_path, backend):
    from PIL import Image, ImageStat
    from test_lod_budget_recovery_runtime import _quiet

    model = tmp_path / "fog-grid.ply"
    _splat_fixture(model)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, f"""import lichtfeld as lf
lf.set_camera((0, 0, 2), (0, 0, 0))
s = lf.get_render_settings()
s.raster_backend = {backend!r}
s.show_grid = False
s.depth_of_field = True
s.aperture_fstop = 22
s.focus_distance = 2
s.haze_mode = "fog"
s.haze_color = (0.25, 0.55, 0.9)
s.haze_visibility = 3
s.haze_strength = 65
s.haze_variation = 0
""")
        def export(name, settings):
            path = tmp_path / (name + ".png")
            _editor(endpoint, settings + f"""
lf.export_viewport_image({str(path)!r}, width=512, height=512, include_provenance=False)
""")
            with Image.open(path) as image:
                return image.convert("RGB").crop((128, 128, 384, 384))

        baseline = export("plain", "s.haze_enabled = False")
        near_clear = export("clear", "s.haze_enabled = True; s.haze_start = 4")
        assert _difference(baseline, near_clear) <= 1
        fog = export("fog", "s.haze_start = 0; s.depth_of_field = False")
        assert ImageStat.Stat(fog).mean[2] > ImageStat.Stat(baseline).mean[2] + 10
        assert _difference(fog, export("fog-repeat", "")) == 0
        varied = export("varied", "s.haze_variation = 100; s.haze_scale = 45")
        assert _difference(varied, fog) > 0.5
        haze = export("haze", "s.haze_mode = 'haze'; s.haze_variation = 0")
        assert 1.0 < _difference(haze, baseline) < _difference(fog, baseline)

        _editor(endpoint, "s.haze_mode = 'fog'; s.haze_variation = 100; s.haze_speed = 0")
        still = _image(endpoint)
        assert _difference(still, _image(endpoint)) == 0
        _editor(endpoint, "s.haze_speed = 100")

        # The settings update can render the view once. Observe playback after
        # that frame and without repeatedly requesting composed captures.
        before = _quiet(endpoint)
        assert any(holder["detail"] == "camera_atmosphere" and holder["scope"] == "gui"
                   for holder in before["live_holders"]), before
        deadline = time.monotonic() + 3.0
        while True:
            after = _ledger(endpoint)
            if after["presents_by_reason"]["Playback"] >= before["presents_by_reason"]["Playback"] + 3:
                break
            assert time.monotonic() < deadline, "Camera fog presentation did not advance"
            time.sleep(0.02)
        assert after["view_renders_by_reason"]["Playback"] == before["view_renders_by_reason"]["Playback"]
        assert _difference(still, _image(endpoint)) > 0

        if backend == "3dgut":
            # Private raster scratch is eligible for release after three seconds.
            # Keep the camera still beyond that deadline and sample the drift again.
            before_idle = _quiet(endpoint)
            time.sleep(5)
            settled = _ledger(endpoint)
            assert settled["presents_by_reason"]["Playback"] > before_idle["presents_by_reason"]["Playback"]
            assert settled["views_rendered"] == before_idle["views_rendered"]
            settled_fog = _image(endpoint)
            assert _difference(still, settled_fog) > 0.1
            time.sleep(0.5)
            assert _difference(settled_fog, _image(endpoint)) > 0, "Camera fog stopped drifting after scratch retirement"
            _editor(endpoint, "s.haze_enabled = False")
            assert _difference(settled_fog, _image(endpoint)) > 0.1


def test_standalone_ppisp_resets_manual_color_in_free_view(tmp_path):
    from PIL import Image

    model = tmp_path / "translucent.ply"
    _splat_fixture(model)
    # One physical camera, one frame, no controller. Free views use neutral
    # per-frame colour and exposure unless the viewer overrides them.
    payload = struct.pack("<8I", 0x50505349, 2, 1, 1, 0, 0, 0, 0)
    payload += struct.pack("<4I", 0x4C465049, 1, 1, 1)
    for count in (1, 15, 8, 12):
        payload += struct.pack("<IIBBH4xQQ", 0x4C465354, 1, 0, 0, 1, count, count)
        payload += bytes(4 * count)
    model.with_suffix(".ppisp").write_bytes(payload)

    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, """import lichtfeld as lf
s = lf.get_render_settings()
s.apply_appearance_correction = True
lf.set_camera((0, 0, 3), (0, 0, 0))
""")

        def export(name, mode, temperature=0.0, exposure=0.0):
            path = tmp_path / f"{name}.png"
            _editor(endpoint, f"""s.ppisp_mode = {mode}
s.ppisp_wb_temperature = {temperature}
s.ppisp_exposure = {exposure}
lf.export_viewport_image({str(path)!r}, width=320, height=240, include_provenance=False)
""")
            with Image.open(path) as image:
                return image.convert("RGB")

        manual, auto = 0, 1
        neutral = export("neutral", auto)
        assert _difference(neutral, export("darker", manual, exposure=-1.0)) > 0.1
        assert _difference(neutral, export("warmer", manual, temperature=0.5)) > 0.1
        assert _difference(neutral, export("reset", auto)) == 0


def _hdr(path, pixel):
    # A constant, uncompressed Radiance fixture, large enough for the image loader.
    path.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 4\n" + bytes(pixel) * 16)
    return str(path)


def _unavailable_environment(endpoint, path, kind, background=None):
    code = rf"""
import lichtfeld as lf
from pathlib import Path
import threading
_fixture_done = threading.Event()
_fixture_errors = []
def _invalidate_environment():
    try:
        path = Path({str(path)!r})
        hdr = b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 4\n' + bytes([0, 0, 0, 0]) * 16
        if {kind!r} == 'renamed':
            color = lf.media.FrameColor()
            color.transfer = lf.media.ColorTransfer.Linear
            color.primaries = lf.media.ColorPrimaries.Bt709
            lf.io.save_exr_image(str(path), lf.Tensor.zeros([4, 4, 3], device='cpu'),
                                color, lf.media.ExrOutputOptions())
        else:
            path.write_bytes(hdr)
        settings = lf.get_render_settings()
        if {background!r} is not None:
            settings.background_color = {background!r}
        settings.environment_map_path = str(path)
        if {kind!r} == 'missing':
            path.unlink()
        elif {kind!r} == 'empty':
            path.write_bytes(b'')
        elif {kind!r} == 'corrupt':
            path.write_bytes(bytes(range(256)) * 20)
        else:
            path.write_bytes(hdr)
    except Exception as error:
        _fixture_errors.append(str(error))
    finally:
        _fixture_done.set()
lf.ui.schedule_on_ui_thread(_invalidate_environment)
assert _fixture_done.wait(15), 'UI fixture callback did not run'
assert not _fixture_errors, _fixture_errors
"""
    result = _tool(endpoint, "editor_run", {
        "code": code, "show_console": False, "wait_for_completion": True,
    })
    assert result.get("success", True), result
    time.sleep(0.2)
    _capture(endpoint, {})


@pytest.mark.parametrize("backend", ["3dgs", "3dgut"])
def test_opaque_export_applies_dof_at_requested_resolution(tmp_path, backend):
    from PIL import Image, ImageFilter, ImageStat

    model = tmp_path / "translucent-grid.ply"
    _splat_fixture(model)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, f"""import lichtfeld as lf
lf.set_camera((0.23, -0.17, 2), (0.23, -0.17, 0))
s = lf.get_render_settings()
s.raster_backend = {backend!r}
s.aperture_fstop = 1.4
s.focus_distance = 0.6
s.lens_scene_units_per_meter = 5.0
""")
        images = []
        for enabled in (False, True):
            output = tmp_path / f"dof-{enabled}.png"
            _editor(endpoint, f"""s.depth_of_field = {enabled!r}
original_view = lf.get_current_view()
lf.export_viewport_image({str(output)!r}, width=320, height=240, include_provenance=False)
view = lf.get_current_view()
assert (view.width, view.height) == (original_view.width, original_view.height)
""")
            with Image.open(output) as image:
                assert image.size == (320, 240)
                images.append(image.convert("RGB"))
        assert _difference(*images) > 0.1
        refocused = tmp_path / "dof-refocused.png"
        _editor(endpoint, f"""s.focus_distance = 2.0
lf.export_viewport_image({str(refocused)!r}, width=320, height=240, include_provenance=False)
""")
        with Image.open(refocused) as image:
            assert _difference(images[1], image.convert("RGB")) > 0.1

        # At the focal plane, composing DoF should preserve the framing and
        # display response of an ordinary opaque export.
        with Image.open(refocused) as in_focus:
            in_focus_rgb = in_focus.convert("RGB")
            assert _difference(images[0], in_focus_rgb) < 2.0

        def edge_energy(image):
            edges = image.convert("L").filter(ImageFilter.FIND_EDGES)
            return ImageStat.Stat(edges.crop((50, 40, 270, 200))).mean[0]

        assert edge_energy(in_focus_rgb) > 1.02 * edge_energy(images[1])

        selected = _tool(endpoint, "scene_select_node", {"name": model.stem})
        assert selected["success"], selected
        selected_output = tmp_path / "dof-selected.png"
        _editor(endpoint, f"""s.selection_outline = True
lf.export_viewport_image({str(selected_output)!r}, width=320, height=240, include_provenance=False)
""")
        with Image.open(selected_output) as selected_image:
            assert _difference(in_focus_rgb, selected_image.convert("RGB")) < 0.05

        oversized = tmp_path / "oversized.png"
        _editor(endpoint, f"""try:
    lf.export_viewport_image({str(oversized)!r}, width=1000000, height=240)
except ValueError as exc:
    assert "Vulkan limits" in str(exc), exc
else:
    raise AssertionError("Oversized DOF export should fail")
""")
        assert not oversized.exists()

        repeated = tmp_path / "dof-refocused-repeat.png"
        _editor(endpoint, f"""lf.export_viewport_image({str(repeated)!r}, width=320, height=240)
view = lf.get_current_view()
assert (view.width, view.height) == (original_view.width, original_view.height)
""")
        with Image.open(refocused) as reference, Image.open(repeated) as actual:
            assert _difference(reference.convert("RGB"), actual.convert("RGB")) < 0.05


@pytest.mark.parametrize("backend", ["3dgs", "3dgut"])
def test_dof_supersampling_keeps_blur_at_output_resolution(tmp_path, backend):
    model = tmp_path / "supersampling-grid.ply"
    _splat_fixture(model)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _assert_dof_supersampling(endpoint, tmp_path, backend)


def _assert_dof_supersampling(endpoint, tmp_path, backend):
    from PIL import Image

    _editor(endpoint, f"""import lichtfeld as lf
lf.set_camera((0, 0, 2), (0, 0, 0))
s = lf.get_render_settings()
s.raster_backend = {backend!r}
s.depth_of_field = True
s.focal_length_mm = 35
s.aperture_fstop = 1.4
s.lens_scene_units_per_meter = 5.0
""")
    # At 768 output rows the old 4x render-pixel cap shrank the maximum
    # blur from about 27 output pixels to 16. Use a strongly defocused grid.
    width, height = 512, 768
    region = (width // 4, height // 4, 3 * width // 4, 3 * height // 4)
    blur = []
    focused = []
    for factor in (1, 4):
        focus_pair = []
        for distance in (2.0, 0.6):
            output = tmp_path / f"factor-{factor}-{distance}.png"
            _editor(endpoint, f"""s.focus_distance = {distance!r}
lf.export_viewport_image({str(output)!r}, width={width}, height={height},
                         dof_supersampling={factor}, include_provenance=False)
""")
            with Image.open(output) as image:
                assert image.size == (width, height)
                focus_pair.append(image.convert("RGB").crop(region))
        blur.append(_difference(*focus_pair))
        focused.append(focus_pair[0])
    # A missing raster region can also increase the focus-pair difference.
    assert _difference(*focused) < 1.0
    assert blur[0] > 0.2, blur
    assert 0.75 < blur[1] / blur[0] < 1.25, blur

    rejected = tmp_path / "rejected.png"
    _editor(endpoint, f"""s.depth_of_field = False
view = lf.get_current_view()
checks = [
    (dict(dof_supersampling=0), "between 1 and 4"),
    (dict(dof_supersampling=5, transparent=True), "between 1 and 4"),
    (dict(dof_supersampling=4, transparent=True), "opaque export"),
    (dict(dof_supersampling=4), "active depth of field"),
]
if view.width != view.height:
    long_axis = "height" if view.width > view.height else "width"
    checks.append(({{long_axis: 2147483647}}, "Inferred viewport export dimension"))
for options, error in checks:
    try:
        lf.export_viewport_image({str(rejected)!r}, **options)
    except ValueError as exc:
        assert error in str(exc), exc
    else:
        raise AssertionError("Invalid supersampling export was accepted")
s.depth_of_field = True
s.equirectangular = True
try:
    lf.export_viewport_image({str(rejected)!r}, dof_supersampling=2)
except ValueError as exc:
    assert "active depth of field" in str(exc), exc
else:
    raise AssertionError("Equirectangular supersampling export was accepted")
s.equirectangular = False
""")
    assert not rejected.exists()


@pytest.fixture
def aperture_scene(capture_endpoint):
    _editor(capture_endpoint, """import lichtfeld as lf
lf.set_orthographic(False)
lf.set_camera((0, 0, 2), (0, 0, 0))
s = lf.get_render_settings()
original = {name: getattr(s, name) for name in (
    "depth_of_field", "focus_distance", "aperture_fstop", "lens_scene_units_per_meter",
    "render_scale", "haze_enabled", "haze_mode", "haze_color", "haze_visibility",
    "haze_strength", "haze_start", "haze_variation")}
s.depth_of_field = True
s.focus_distance = 0.6
s.aperture_fstop = 1.4
s.lens_scene_units_per_meter = 5.0
s.haze_enabled = False
def export(path, **options):
    lf.export_viewport_image(path, width=320, height=240, include_provenance=False, **options)
""")
    yield capture_endpoint
    _editor(capture_endpoint, "for name, value in original.items(): setattr(s, name, value)")


def _aperture_export(endpoint, path, options="dof_samples=64"):
    from PIL import Image

    result = _tool(endpoint, "editor_run", {
        "code": f"export({str(path)!r}, {options})", "show_console": False, "timeout_ms": 30000})
    assert result.get("completed") and result.get("success"), result
    with Image.open(path) as image:
        assert image.size == (320, 240)
        return image.convert("RGB")


def test_dof_samples_repeat_exactly_and_keep_the_default_export(aperture_scene, tmp_path):
    default = _aperture_export(aperture_scene, tmp_path / "default.png", "")
    _editor(aperture_scene, "calls = []")
    record = "progress=lambda *step: calls.append(step)"
    single = _aperture_export(aperture_scene, tmp_path / "single.png", f"dof_samples=1, {record}")
    assert single.tobytes() == default.tobytes()
    _editor(aperture_scene, "assert calls == [(1, 1)], calls; calls.clear()")

    sampled = _aperture_export(aperture_scene, tmp_path / "sampled.png", f"dof_samples=64, {record}")
    _editor(aperture_scene, "assert calls == [(i, 60) for i in range(1, 61)], calls")
    repeated = _aperture_export(aperture_scene, tmp_path / "repeated.png")
    assert repeated.tobytes() == sampled.tobytes()
    assert 0 < _difference(sampled, default) < 10
    assert _aperture_export(aperture_scene, tmp_path / "after.png", "").tobytes() == default.tobytes()


def test_dof_samples_keep_haze_and_the_focus_plane_in_place(aperture_scene, tmp_path):
    # Every sample moves the principal point. The grid stands in the focus plane, so neither
    # its pixels nor the haze over them may move or change.
    _editor(aperture_scene, """s.focus_distance = 2.0
s.haze_enabled = True
s.haze_mode = "fog"
s.haze_color = (0.25, 0.55, 0.9)
s.haze_visibility = 3
s.haze_strength = 65
s.haze_start = 0
s.haze_variation = 0
""")
    single = _aperture_export(aperture_scene, tmp_path / "single.png", "")
    sampled = _aperture_export(aperture_scene, tmp_path / "sampled.png")
    assert _difference(sampled, single) < 1.0


@pytest.mark.parametrize("finished", [1, 30, 60])
@pytest.mark.parametrize("stop", ["error", "interrupt"])
def test_canceled_dof_samples_leave_no_file_and_no_state(aperture_scene, tmp_path, stop, finished):
    reference = _aperture_export(aperture_scene, tmp_path / "reference.png")
    canceled = tmp_path / "canceled.png"
    waiting = tmp_path / "waiting"
    action = "raise LookupError('stop here')" if stop == "error" else f"open({str(waiting)!r}, 'w').close(); wait()"
    _tool(aperture_scene, "editor_run", {"show_console": False, "timeout_ms": 0, "code": f"""import time
def wait():
    while True:
        time.sleep(0.01)
def progress(done, total):
    if done == {finished}:
        {action}
outcome = None
try:
    export({str(canceled)!r}, dof_samples=64, progress=progress)
except (LookupError, KeyboardInterrupt) as error:
    outcome = type(error).__name__
"""})
    if stop == "interrupt":
        deadline = time.monotonic() + 30
        while not waiting.exists():
            assert time.monotonic() < deadline, "The export did not reach the sample"
            time.sleep(0.02)
        _tool(aperture_scene, "editor_interrupt")
    assert _tool(aperture_scene, "editor_wait", {"timeout_ms": 30000})["completed"]
    expected = "LookupError" if stop == "error" else "KeyboardInterrupt"
    _editor(aperture_scene, f"assert outcome == {expected!r}, outcome")
    assert not canceled.exists()
    assert _aperture_export(aperture_scene, tmp_path / "again.png").tobytes() == reference.tobytes()


def test_interrupt_reaches_dof_samples_without_a_progress_callback(aperture_scene, tmp_path):
    canceled = tmp_path / "canceled.png"
    started = tmp_path / "started"
    _tool(aperture_scene, "editor_run", {"show_console": False, "timeout_ms": 0, "code": f"""outcome = None
try:
    open({str(started)!r}, "w").close()
    lf.export_viewport_image({str(canceled)!r}, width=1920, height=1080, dof_supersampling=2, dof_samples=64)
except KeyboardInterrupt:
    outcome = "interrupted"
"""})
    deadline = time.monotonic() + 30
    while not started.exists():
        assert time.monotonic() < deadline, "The script did not start"
        time.sleep(0.01)
    _tool(aperture_scene, "editor_interrupt")
    assert _tool(aperture_scene, "editor_wait", {"timeout_ms": 30000})["completed"]
    _editor(aperture_scene, "assert outcome == 'interrupted', outcome")
    assert not canceled.exists()


@pytest.mark.parametrize("change,restore", [
    ("lf.set_node_transform('translucent', moved)", "lf.set_node_transform('translucent', unmoved)"),
    ("s.render_scale = 0.5", "s.render_scale = original['render_scale']"),
], ids=["scene", "raster-scale"])
def test_dof_samples_fail_when_the_view_changes_meanwhile(aperture_scene, tmp_path, change, restore):
    reference = _aperture_export(aperture_scene, tmp_path / "reference.png")
    stale = tmp_path / "stale.png"
    result = _tool(aperture_scene, "editor_run", {"show_console": False, "timeout_ms": 30000, "code": f"""
unmoved = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0]
moved = unmoved[:12] + [0.1, 0, 0, 1.0]
def progress(done, total):
    if done == 30:
        {change}
try:
    export({str(stale)!r}, dof_samples=64, progress=progress)
except RuntimeError as error:
    assert "changed during the export" in str(error), error
else:
    raise AssertionError("A stale export succeeded")
finally:
    {restore}
"""})
    assert result.get("completed") and result.get("success"), result
    assert not stale.exists()
    _image(aperture_scene) # Draws the restored view, whose height sets the raster scale.
    assert _aperture_export(aperture_scene, tmp_path / "again.png").tobytes() == reference.tobytes()


def test_dof_samples_reject_unsupported_requests(aperture_scene, tmp_path):
    rejected = tmp_path / "rejected.png"
    _editor(aperture_scene, f"""def rejects(kind, message, **options):
    try:
        export({str(rejected)!r}, **options)
    except kind as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"{{options}} was accepted")
for samples in (-1, 0, 2, 32, 60, 128):
    rejects(ValueError, "1 or 64", dof_samples=samples)
rejects(TypeError, "", dof_samples=64, progress=3)
rejects(ValueError, "opaque export", dof_samples=64, transparent=True)
s.depth_of_field = False
rejects(ValueError, "active depth of field", dof_samples=64)
s.depth_of_field = True
s.equirectangular = True
rejects(ValueError, "active depth of field", dof_samples=64)
s.equirectangular = False

import threading
finished = threading.Event()
failure = []
def on_viewer_thread(delta):
    lf.stop_animation()
    try:
        rejects(ValueError, "must run in a script", dof_samples=64)
    except BaseException as error:
        failure.append(error)
    finished.set()
lf.on_frame(on_viewer_thread)
assert finished.wait(5)
assert not failure, failure
""")
    _settings(aperture_scene, split_view_mode=3)
    try:
        _editor(aperture_scene, 'rejects(ValueError, "single viewport", dof_samples=64)')
    finally:
        _settings(aperture_scene, split_view_mode=0)
    assert not rejected.exists()


@pytest.mark.parametrize("backend", ["3dgs", "3dgut"])
def test_orthographic_dof_live_and_exports(tmp_path, backend):
    from PIL import Image, ImageFilter, ImageStat

    model = tmp_path / "ortho-dof.ply"
    _splat_fixture(model)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, f"""import lichtfeld as lf
lf.set_camera((0, 0, 2), (0, 0, 0))
lf.set_orthographic(True, extent_world=1.6)
s = lf.get_render_settings()
s.raster_backend = {backend!r}
s.show_grid = False
s.show_pivot = False
s.show_coord_axes = False
s.aperture_fstop = 1.0
s.lens_scene_units_per_meter = 5.0
s.focus_distance = 2.0
s.depth_of_field = False
assert lf.get_current_view().orthographic
assert lf.viewport_depth_of_field_eligible()
""")
        pinhole_live = _image(endpoint)
        _editor(endpoint, "s.depth_of_field = True")
        focused_live = _image(endpoint)
        assert _difference(focused_live, _image(endpoint)) == 0
        _editor(endpoint, "s.focus_distance = 0.6")
        near_live = _image(endpoint)
        _editor(endpoint, "s.focus_distance = 3.5")
        far_live = _image(endpoint)
        width, height = focused_live.size
        region = (width // 4, height // 4, 3 * width // 4, 3 * height // 4)

        def edge_energy(image):
            return ImageStat.Stat(image.convert("L").filter(ImageFilter.FIND_EDGES).crop(region)).mean[0]

        assert edge_energy(focused_live) > edge_energy(near_live) * 1.1
        assert edge_energy(focused_live) > edge_energy(far_live) * 1.1
        _editor(endpoint, "s.depth_of_field = False")
        assert _difference(pinhole_live, _image(endpoint)) == 0

        def export(name, **options):
            path = tmp_path / f"{name}.png"
            args = ", ".join(f"{k}={v!r}" for k, v in options.items())
            _editor(endpoint, f"lf.export_viewport_image({str(path)!r}, width=320, height=240, include_provenance=False{', ' + args if args else ''})")
            with Image.open(path) as image:
                assert image.size == (320, 240)
                return image.convert("RGB")

        pinhole = export("pinhole")
        _editor(endpoint, "s.depth_of_field = True; s.focus_distance = 0.6")
        mode_a = export("mode_a")
        mode_a_ss = export("mode_a_ss", dof_supersampling=2)
        mode_b = export("mode_b", dof_samples=64)
        mode_b_repeat = export("mode_b_repeat", dof_samples=64)
        assert mode_b.tobytes() == mode_b_repeat.tobytes()
        assert _difference(pinhole, mode_a) > 0.5
        assert _difference(pinhole, mode_b) > 0.5
        assert _difference(mode_a, mode_a_ss) < 3.0
        assert _difference(mode_a, mode_b) < 10.0

        # Focused plane stays sharp with orthographic haze under dof_samples=64.
        _editor(endpoint, """s.focus_distance = 2.0
s.haze_enabled = True
s.haze_mode = "fog"
s.haze_color = (0.25, 0.55, 0.9)
s.haze_visibility = 3
s.haze_strength = 65
s.haze_start = 0
s.haze_variation = 0
""")
        focused_haze_a = export("focused_haze_a")
        focused_haze_b = export("focused_haze_b", dof_samples=64)
        assert _difference(focused_haze_a, focused_haze_b) < 1.0

        # Geometry behind the eye plane (negative signed depth) still blurs cleanly.
        _editor(endpoint, """s.haze_enabled = False
lf.set_camera((0, 0, -2), (0, 0, -4))
s.depth_of_field = False
""")
        neg_pinhole = export("neg_pinhole")
        _editor(endpoint, "s.depth_of_field = True; s.focus_distance = 0.01")
        neg_mode_a = export("neg_mode_a")
        neg_mode_b = export("neg_mode_b", dof_samples=64)
        assert _difference(neg_pinhole, neg_mode_a) > 0.5
        assert _difference(neg_pinhole, neg_mode_b) > 0.5
        assert _difference(neg_mode_a, neg_mode_b) < 10.0


@pytest.fixture(params=[False, True], ids=["plain", "appearance"])
def environment_capture(capture_endpoint, request):
    endpoint = capture_endpoint
    _settings(endpoint, apply_appearance_correction=request.param,
              environment_mode=0, background_color=[0, 0, 0])
    yield endpoint
    _settings(endpoint, environment_mode=0, background_color=[0, 0, 0])


@pytest.mark.parametrize("invalid_kind", ["missing", "empty", "corrupt", "renamed"])
def test_invalid_environment_matches_black_composite(environment_capture, tmp_path, invalid_kind):
    endpoint = environment_capture
    black = _hdr(tmp_path / "black.hdr", [0, 0, 0, 0])
    _settings(endpoint, environment_mode=1, environment_map_path=black)
    reference = _image(endpoint)
    assert max(high for low, high in reference.getextrema()) > 20, "fixture is not visible"
    path = tmp_path / ("invalid.exr" if invalid_kind == "renamed" else "invalid.hdr")
    # Interactive edits now reject invalid files. Invalidate a validated resource
    # on the UI thread before the next render to exercise the capture fallback.
    _unavailable_environment(endpoint, path, invalid_kind, background=[1, 0, 0])
    actual = _image(endpoint)
    assert _difference(reference, actual) < 0.01


def test_valid_environment_and_solid_restore_exactly(environment_capture, tmp_path):
    endpoint = environment_capture
    solid = _image(endpoint)
    _settings(endpoint, background_color=[1, 0, 0])
    assert _difference(solid, _image(endpoint)) > 1
    _settings(endpoint, background_color=[0, 0, 0])
    assert _difference(solid, _image(endpoint)) == 0
    path = _hdr(tmp_path / "valid.hdr", [128, 64, 32, 129])
    _settings(endpoint, environment_mode=1, environment_map_path=path)
    valid = _image(endpoint)
    assert _difference(solid, valid) > 1
    with pytest.raises(AssertionError, match="previous environment was kept"):
        _settings(endpoint, environment_map_path=str(tmp_path / "absent.hdr"))
    assert _difference(valid, _image(endpoint)) == 0
    _unavailable_environment(endpoint, tmp_path / "absent.hdr", "missing")
    _image(endpoint)
    _settings(endpoint, environment_map_path=path)
    assert _difference(valid, _image(endpoint)) == 0
    _settings(endpoint, environment_mode=0)
    assert _difference(solid, _image(endpoint)) == 0


def test_independent_split_keeps_environment_in_capture(environment_capture, tmp_path):
    from PIL import ImageStat

    endpoint = environment_capture
    path = _hdr(tmp_path / "split-sky.hdr", [128, 64, 32, 129])
    _settings(endpoint, environment_mode=1, environment_map_path=path)
    single = _image(endpoint)

    def editor(code):
        result = _tool(endpoint, "editor_run", {
            "code": code, "show_console": False, "wait_for_completion": True,
        })
        assert result.get("success", True), result
        time.sleep(0.2)

    editor("import lichtfeld as lf\n"
           "_original_view = lf.ui.screen.active_view()\n"
           "_added_view = lf.ui.screen.split(_original_view, direction='vertical', factor=0.5)\n"
           "assert _added_view > 0")
    try:
        # Independent panels are separate screen views on dev. Capture each view.
        for name in ("_original_view", "_added_view"):
            editor(f"assert lf.ui.screen.set_active_view({name})")
            image = _image(endpoint)
            image.save(tmp_path / f"split-capture-{name}.png")
            for x in (image.width // 4, 3 * image.width // 4):
                sky = ImageStat.Stat(image.crop((x, 20, x + 20, 40))).mean
                assert all(value > minimum for value, minimum in zip(sky, (200, 170, 130))), sky
    finally:
        editor("assert lf.ui.screen.join(_original_view, _added_view) or lf.ui.screen.close(_added_view)\n"
               "assert lf.ui.screen.set_active_view(_original_view)")
    assert _difference(single, _image(endpoint)) < 0.06


def test_paused_training_uses_the_ordinary_still_export(tmp_path):
    from PIL import Image, ImageChops

    from crop_role_runtime import pause_training, training_app

    without_dof = tmp_path / "ordinary.png"
    with_dof = tmp_path / "dof-requested.png"
    with training_app(tmp_path) as endpoint:
        pause_training(endpoint)
        _editor(endpoint, f"""import lichtfeld as lf
s = lf.get_render_settings()
s.raster_backend = "3dgut"
lf.set_camera((0., 0., 4.), (0., 0., 0.))
s.depth_of_field = False
lf.export_viewport_image({str(without_dof)!r}, width=320, height=240, include_provenance=False)
s.depth_of_field = True
lf.export_viewport_image({str(with_dof)!r}, width=320, height=240, include_provenance=False)
""")
    with Image.open(without_dof) as ordinary, Image.open(with_dof) as requested:
        assert ordinary.size == requested.size == (320, 240)
        rgb = ordinary.convert("RGB")
        assert any(low != high for low, high in rgb.getextrema()), "The export is uniform"
        assert ImageChops.difference(rgb, requested.convert("RGB")).getbbox() is None
