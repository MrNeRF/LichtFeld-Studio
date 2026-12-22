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
            _editor(endpoint, f"""try:
    lf.export_viewport_image({str(path)!r}, width=320, height=240, dof_supersampling=2)
except ValueError as error:
    assert "training to finish" in str(error), error
else:
    raise AssertionError("Depth of field supersampling unexpectedly succeeded")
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


def _splat_fixture(path, *, side=5, footprint=4.0):
    # A translucent colored grid exposes accidental straight-alpha RGB capture.
    step = 1.0 / (side - 1)
    scale = -2 + math.log(step * footprint)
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
        for name, enabled, focus in (
            ("pinhole", False, 6), ("near", True, 0.01), ("far", True, 100000),
            ("different_radii", True, 1.5), ("mixed", True, 4),
        ):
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
        near_step, far_step, different_radii_step, mixed_step = map(edge_step, defocused)
        assert max(near_step, far_step) <= baseline, (near_step, far_step, baseline)
        # Both layers are behind focus at 1.5, with distinct blur radii.
        # Limit the median-depth rim even when the striped background is visible.
        assert different_radii_step <= 20, different_radii_step
        # Focus lies between the layers. The near rim should transition into the far blur.
        assert mixed_step <= 12, mixed_step


@pytest.mark.parametrize("backend", ["3dgs", "3dgut"])
@pytest.mark.parametrize("screen_space", [False, True])
def test_dof_softens_small_gaps_without_blurring_focused_edges(tmp_path, backend, screen_space):
    from PIL import Image

    model = tmp_path / "gap.ply"
    # A small central gap and two larger holes in an otherwise continuous plane.
    _write_splats(model, [
        (x * 0.004, y * 0.004, 3, 0, 0, 0, 1.3, 1.3, 1.3, 4,
         math.log(0.0027), math.log(0.0027), -7, 1, 0, 0, 0)
        for x in range(-28, 29) for y in range(-46, 47)
        if max(abs(x), abs(y)) > 1 and max(abs(x), abs(abs(y) - 30)) > 12
    ])
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, f"""import lichtfeld as lf
lf.set_camera((0, 0, 0), (0, 0, -1))
s = lf.get_render_settings()
s.show_grid = False
s.raster_backend = {backend!r}
s.focal_length_mm = 70
s.aperture_fstop = 1
s.lens_scene_units_per_meter = 1
# Select the screen-space path without adding measurable airlight to the
# black regions whose contrast is checked below.
s.haze_enabled = {screen_space!r}
s.haze_strength = 0.001
s.haze_color = (0, 0, 0)
s.haze_start = 100
""")
        images = {}
        for name, enabled, focus in (
            ("off", False, 2), ("far", True, 2), ("near", True, 4), ("sharp", True, 3),
        ):
            output = tmp_path / f"{name}.png"
            _editor(endpoint, f"""s.depth_of_field = {enabled!r}
s.focus_distance = {focus}
lf.export_viewport_image({str(output)!r}, width=256, height=600, include_provenance=False)
""")
            with Image.open(output) as image:
                images[name] = image.convert("L")

    gap, plane, large_gap, empty = (128, 300), (118, 300), (128, 370), (0, 300)
    pinhole, far, near, focused = (images[name] for name in ("off", "far", "near", "sharp"))
    assert pinhole.getpixel(plane) - pinhole.getpixel(gap) > 100
    for blurred in (far, near):
        # A rendering failure or dark plane must not pass the gap comparison.
        assert blurred.getpixel(plane) > pinhole.getpixel(plane) * 0.6
    assert abs(far.getpixel(gap) - far.getpixel(plane)) < 30
    # Near blur must soften the gap even when its disk covers few wide-gather taps.
    assert abs(near.getpixel(gap) - near.getpixel(plane)) < 40
    assert pinhole.getpixel(large_gap) == 0
    assert far.getpixel(large_gap) == pinhole.getpixel(large_gap)
    assert near.getpixel(large_gap) == pinhole.getpixel(large_gap)
    assert far.getpixel(empty) == pinhole.getpixel(empty)
    assert near.getpixel(empty) == pinhole.getpixel(empty)
    assert abs(focused.getpixel(gap) - pinhole.getpixel(gap)) < 3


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
    # Resolve individual splat edges even at a large viewport size. A nearly
    # uniform plane built from broad splats is insensitive to the lens footprint.
    _splat_fixture(model, footprint=1.0)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _assert_camera_postprocess(endpoint, backend, tmp_path)


def _assert_camera_postprocess(endpoint, backend, tmp_path):
    from PIL import ImageChops, ImageFilter, ImageStat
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
    shader_job = _tool(endpoint, "runtime_job_wait", {"job_id": "shader.compile", "timeout_ms": 60000})
    assert not shader_job["timed_out"], shader_job
    focused_capture = _image(endpoint)
    assert _difference(focused_capture, _image(endpoint)) == 0
    _editor(endpoint, "lf.get_render_settings().focus_distance = 0.6")
    defocused_capture = _image(endpoint)
    focused_capture.save(tmp_path / "focused.png")
    defocused_capture.save(tmp_path / "defocused.png")
    width, height = focused_capture.size
    region = (width // 4, height // 4, 3 * width // 4, 3 * height // 4)

    def detail_energy(image):
        luma = image.convert("L")
        low_frequencies = luma.filter(ImageFilter.GaussianBlur(radius=height / 96))
        # Measure fine contrast without counting more pixels just because the
        # defocused splat covers a wider area.
        residual = ImageChops.difference(luma, low_frequencies)
        return ImageStat.Stat(residual.crop(region)).rms[0]

    assert detail_energy(focused_capture) > detail_energy(defocused_capture) * 1.1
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
lf.set_orthographic(True)
assert lf.get_current_view().orthographic
try:
    lf.export_viewport_image({str(rejected)!r}, dof_supersampling=2)
except ValueError as exc:
    assert "active depth of field" in str(exc), exc
else:
    raise AssertionError("Orthographic supersampling export was accepted")
""")
    assert not rejected.exists()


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
    if invalid_kind == "empty":
        path.touch()
    elif invalid_kind == "corrupt":
        path.write_bytes(bytes(range(256)) * 20)
    elif invalid_kind == "renamed":
        _hdr(path, [0, 0, 0, 0])
    # A nonblack solid setting must not leak into the failed HDRI fallback.
    with pytest.raises(AssertionError, match="previous environment was kept"):
        _settings(endpoint, environment_map_path=str(path), background_color=[1, 0, 0])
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

    _settings(endpoint, split_view_mode=3)
    try:
        assert _tool(endpoint, "render_settings_get")["settings"]["split_view_mode"] == 3
        image = _image(endpoint)
        image.save(tmp_path / "split-capture.png")
        # The small central splat fixture leaves sky at the top of each pane.
        for x in (image.width // 4, 3 * image.width // 4):
            sky = ImageStat.Stat(image.crop((x, 20, x + 20, 40))).mean
            assert all(value > minimum for value, minimum in zip(sky, (200, 170, 130))), sky
    finally:
        _settings(endpoint, split_view_mode=0)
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
