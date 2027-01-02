# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for Capture SamBridge async retirement and UI-thread deferral."""

import sys
import types
import re
from pathlib import Path

import pytest


def _install_fake_lf(phases: list[str], fail_first_close: bool = False):
    state = {
        "closed": 0,
        "request": 7,
        "polls": 0,
        "redraws": 0,
        "phases": list(phases),
        "fail_first_close": fail_first_close,
    }

    def _close():
        if state["fail_first_close"]:
            state["fail_first_close"] = False
            raise RuntimeError("sam_preview_close must be called on the UI thread")
        state["closed"] += 1

    def _poll():
        state["polls"] += 1
        if not state["closed"]:
            return {"phase": "ready", "request": state["request"]}
        return {"phase": state["phases"].pop(0) if state["phases"] else "idle", "request": 0}

    ui = types.SimpleNamespace(
        sam_preview_close=_close,
        sam_preview_poll=_poll,
        request_redraw=lambda: state.__setitem__("redraws", state["redraws"] + 1),
        tr=lambda k: k,
    )
    fake_lf = types.ModuleType("lichtfeld")
    fake_lf.ui = ui
    fake_lf.Tensor = object
    fake_lf.capture = types.SimpleNamespace()
    return fake_lf, state


def test_sam_bridge_close_polls_until_idle(tmp_path, monkeypatch):
    scripts_dir = Path(__file__).parent.parent.parent / "src" / "python"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    fake_lf, state = _install_fake_lf(["closing", "closing", "idle"])
    monkeypatch.setitem(sys.modules, "lichtfeld", fake_lf)
    monkeypatch.delitem(sys.modules, "lfs_plugins.capture.masks", raising=False)

    from lfs_plugins.capture.masks import SamBridge

    bridge = SamBridge(str(tmp_path / "sam"))
    bridge.request = 7
    bridge.phase = "ready"

    bridge.close()
    assert state["closed"] == 1
    assert state["polls"] == 2
    assert bridge.request == 0
    assert bridge.phase == "closing"
    assert bridge.busy is True

    assert bridge.poll() is False
    assert state["polls"] == 3
    assert bridge.phase == "closing"
    assert bridge.busy is True

    assert bridge.poll() is False
    assert state["polls"] == 4
    assert bridge.phase == "idle"
    assert bridge.busy is False

    # Subsequent polls are no-ops
    assert bridge.poll() is False
    assert state["polls"] == 4


def test_sam_bridge_close_defers_from_non_ui_thread(tmp_path, monkeypatch):
    scripts_dir = Path(__file__).parent.parent.parent / "src" / "python"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    fake_lf, state = _install_fake_lf(["closing", "idle"], fail_first_close=True)
    monkeypatch.setitem(sys.modules, "lichtfeld", fake_lf)
    monkeypatch.delitem(sys.modules, "lfs_plugins.capture.masks", raising=False)

    from lfs_plugins.capture.masks import SamBridge

    bridge = SamBridge(str(tmp_path / "sam_defer"))
    state["request"] = bridge.request = 9
    bridge.phase = "ready"

    # Simulate calling close() from a worker/editor thread where sam_preview_close raises.
    bridge.close()
    assert state["closed"] == 0
    assert state["redraws"] == 1
    assert bridge.busy is True
    assert bridge.phase == "closing"

    # Next UI-thread poll retries sam_preview_close() and polls once -> still closing.
    assert bridge.poll() is False
    assert state["closed"] == 1
    assert state["polls"] == 3
    assert bridge.busy is True

    # Following UI-thread poll observes idle -> cleanly retired.
    assert bridge.poll() is False
    assert state["polls"] == 4
    assert bridge.busy is False
    assert bridge.phase == "idle"


def test_open_and_remember_capture_at_long_logical_path(lf, tmp_path, monkeypatch):
    from _lfs_path_io import Path as IoPath
    from _lfs_path_io import native_path
    from lfs_plugins.capture import controller as controller_mod
    from lfs_plugins.capture import preferences

    settings = tmp_path / "settings"
    settings.mkdir()
    monkeypatch.setenv("LFS_RESOLVED_DATA_DIR", str(settings))
    capture = IoPath(tmp_path).joinpath(*(["capture_" + "x" * 50] * 6), "測試")
    capture.mkdir(parents=True)
    pixels = lf.Tensor.full([8, 8, 3], 0.5, device="cpu", dtype="float32")
    sample = tmp_path / "sample.png"
    lf.io.save_image(str(sample), pixels, include_provenance=False)
    for index in range(2):
        IoPath(capture / f"frame_{index:03d}.png").write_bytes(sample.read_bytes())

    missing = capture / "missing"
    controller = controller_mod.CaptureController()
    monkeypatch.setattr(controller, "ensure_hooks", lambda: None)
    monkeypatch.setattr(controller, "_start_background_analysis", lambda: None)
    try:
        controller.open(str(missing))
        assert "open" not in controller._jobs
        assert preferences.recent_captures() == []

        controller.open(native_path(capture))
        assert controller.loading
        assert preferences.recent_captures() == []
        controller._jobs["open"][0].result(timeout=10)
        controller._poll_jobs()
        assert controller.source is not None
        assert controller.capture_path == str(capture)
        assert preferences.recent_captures() == [str(capture)]

        preferences.record_recent_capture(str(missing))
        assert preferences.recent_captures() == [str(capture)]
    finally:
        controller.close_capture()
        controller.pool.shutdown(wait=True)
        controller._scrub_pool.shutdown(wait=True)


def test_video_sam_stages_the_displayed_lens_without_encoded_bytes(lf, tmp_path, monkeypatch):
    from unittest.mock import Mock

    import numpy as np

    from lfs_plugins.capture import controller as controller_mod
    from lfs_plugins.capture import masks

    submit = Mock(return_value=7)
    ui = types.SimpleNamespace(sam_preview_submit=submit)
    monkeypatch.setattr(masks, "lf", types.SimpleNamespace(io=lf.io, ui=ui))
    bridge = masks.SamBridge(str(tmp_path))
    left = lf.Tensor.full([48, 64, 3], 40, device="cpu", dtype="uint8")
    rgb = np.empty((48, 64, 3), dtype=np.uint8)
    rgb[:] = (160, 80, 20)
    right = lf.Tensor.from_numpy(rgb)
    source = types.SimpleNamespace(kind="video", lens_count=2, read_encoded=Mock(return_value=b""))
    controller = controller_mod.CaptureController.__new__(controller_mod.CaptureController)
    controller._reset_people_masking()
    controller.source = source
    controller.lens_count = source.lens_count
    controller.displayed = (3, left, right)
    controller.sam = bridge
    controller.sam_points = {(1, 3): [(0.5, 0.5, True)]}
    controller.sam_boxes = {}
    controller.wells_rev = 0
    controller.touch = Mock()
    controller.post = lambda callback: callback()

    controller._submit_sam_preview(1, 4)
    submit.assert_not_called()
    controller._submit_sam_preview(1, 3)

    source.read_encoded.assert_not_called()
    submit.assert_called_once()
    path = Path(submit.call_args.kwargs["path"])
    assert submit.call_args.kwargs["size_bytes"] == path.stat().st_size > 0
    assert path.suffix == ".png"
    # Capture requires at least two images to open a sequence.
    path.with_name("lens1_frame00004.png").write_bytes(path.read_bytes())
    staged = lf.capture.open(str(tmp_path)).read_preview(0, 0, 64)
    assert tuple(staged.shape) == (48, 64, 3)
    assert [staged[24, 32, channel].item() for channel in range(3)] == [160, 80, 20]
    assert bridge.key == (1, 3)


def test_queued_video_sam_preview_is_discarded_after_source_change():
    from unittest.mock import Mock

    from lfs_plugins.capture import controller as controller_mod

    callbacks = []
    controller = controller_mod.CaptureController.__new__(controller_mod.CaptureController)
    controller._reset_people_masking()
    controller.source = types.SimpleNamespace(kind="video")
    controller.lens_count = 1
    controller.displayed = (3, types.SimpleNamespace(shape=(48, 64, 3)), None)
    controller.sam = Mock()
    controller.sam_points = {(0, 3): [(0.5, 0.5, True)]}
    controller.sam_boxes = {}
    controller.wells_rev = 0
    controller.touch = Mock()
    controller.post = callbacks.append

    controller._submit_sam_preview(0, 3)
    (callback,) = callbacks
    controller.source = types.SimpleNamespace(kind="video")
    callback()

    controller.sam.submit.assert_not_called()


def test_image_folder_sam_submits_the_original_png(lf, tmp_path, monkeypatch):
    from unittest.mock import Mock

    from lfs_plugins.capture import controller as controller_mod
    from lfs_plugins.capture import masks

    folder = tmp_path / "capture_images"
    folder.mkdir()
    original = folder / "frame_000.png"
    pixels = lf.Tensor.full([48, 64, 3], 0.5, device="cpu", dtype="float32")
    lf.io.save_image(str(original), pixels, include_provenance=False)
    (folder / "frame_001.png").write_bytes(original.read_bytes())
    source = lf.capture.open(str(folder))
    assert source.image_frame_path(0, 2) == ""
    assert source.image_frame_path(1, 0) == ""

    submit = Mock(return_value=7)
    monkeypatch.setattr(masks, "lf", types.SimpleNamespace(ui=types.SimpleNamespace(sam_preview_submit=submit)))
    work_dir = tmp_path / "sam"
    controller = controller_mod.CaptureController.__new__(controller_mod.CaptureController)
    controller._reset_people_masking()
    controller.source = source
    controller.lens_count = source.lens_count
    controller.displayed = (0, source.read_preview(0, 0, 64), None)
    controller.sam = masks.SamBridge(str(work_dir))
    controller.sam_points = {(0, 0): [(0.5, 0.5, True)]}
    controller.sam_boxes = {}
    controller.wells_rev = 0
    controller.touch = Mock()
    controller.post = lambda callback: callback()

    controller._submit_sam_preview(0, 0)

    submit.assert_called_once()
    request = submit.call_args.kwargs
    assert Path(request["path"]).samefile(original)
    assert request["size_bytes"] == original.stat().st_size
    assert not list(work_dir.iterdir())


def test_capture_opens_image_folder_with_unicode_name(lf, tmp_path):
    folder = tmp_path / "cattura_\u00e8"
    folder.mkdir()
    frame = folder / "frame_000.png"
    pixels = lf.Tensor.full([48, 64, 3], 0.5, device="cpu", dtype="float32")
    lf.io.save_image(str(frame), pixels, include_provenance=False)
    (folder / "frame_001.png").write_bytes(frame.read_bytes())

    source = lf.capture.open(str(folder))

    assert source.kind == "image_folder"
    assert source.frame_count(0) == 2
    metadata = source.metadata()
    assert Path(metadata["lens_calibration_source"]).samefile(folder)
    assert Path(metadata["lenses"][0]["source"]).samefile(folder)
    assert tuple(source.read_preview(0, 0, 64).shape) == (48, 64, 3)


@pytest.mark.parametrize("sidecar_location", ["inside", "sibling"])
def test_capture_reports_unicode_rig_sidecar_path(lf, tmp_path, sidecar_location):
    folder = tmp_path / "cattura_\u00e8"
    left = folder / "images" / "cam0"
    right = folder / "images" / "cam1"
    left.mkdir(parents=True)
    right.mkdir(parents=True)

    frame = left / "frame_000.png"
    pixels = lf.Tensor.full([48, 64, 3], 0.5, device="cpu", dtype="float32")
    lf.io.save_image(str(frame), pixels, include_provenance=False)
    encoded = frame.read_bytes()
    (left / "frame_001.png").write_bytes(encoded)
    (right / "frame_000.png").write_bytes(encoded)
    (right / "frame_001.png").write_bytes(encoded)

    sidecar = folder / "rig.json" if sidecar_location == "inside" else folder.with_suffix(".rig.json")
    sidecar.write_text("{}", encoding="utf-8")

    source = lf.capture.open(str(folder))

    assert source.frame_count(0) == source.frame_count(1) == 2
    metadata = source.metadata()
    assert metadata["input_kind"] == "dual_image_sequence"
    assert Path(metadata["rig_calibration_path"]).samefile(sidecar)


def test_rig_export_reports_missing_image_after_open(lf, tmp_path):
    folder = tmp_path / "rig"
    pixels = lf.Tensor.full([48, 64, 3], 0.5, device="cpu", dtype="float32")
    for lens in ("cam0", "cam1"):
        images = folder / "images" / lens
        images.mkdir(parents=True)
        for index in range(2):
            lf.io.save_image(str(images / f"frame_{index:03}.png"), pixels, include_provenance=False)
    source = lf.capture.open(str(folder))
    assert source.lens_count == 2
    selection = lf.capture.CaptureRange()
    selection.normalize(source.duration)
    missing = folder / "images" / "cam1" / "frame_001.png"
    missing.unlink()
    control = lf.capture.FrameExtractionControl()
    with pytest.raises(RuntimeError) as failure:
        source.export_frames(selection, str(tmp_path / "partial"), "png", control=control, require_complete=True)
    assert str(failure.value) == lf.ui.tr("capture.err_export_read_frame") + " (1/2)"
    assert failure.value.written_frames == len(list((tmp_path / "partial").glob("*.png"))) == 3
    tolerated = source.export_frames(selection, str(tmp_path / "public"), "png")
    assert tolerated["written_frames"] == len(list((tmp_path / "public").glob("*.png"))) == 3
    lf.io.save_image(str(missing), pixels, include_provenance=False)
    result = source.export_frames(selection, str(tmp_path / "retry"), "png")
    assert result["written_frames"] == len(list((tmp_path / "retry").glob("*.png"))) == 4


def test_extraction_intervals_update_the_native_range_per_clip(lf):
    from lfs_plugins.capture.controller import CaptureController

    studio = CaptureController(extracting=True)
    studio.source = object()
    studio.stage = 2
    studio.source_kind = "video"
    studio.clips = [
        dict(path="a.mov", start_frame=0, frame_count=6),
        dict(path="b.mov", start_frame=6, frame_count=4),
    ]
    studio.duration = 10.0
    studio.frame_times = list(range(10))
    studio.frame_count = len(studio.frame_times)
    studio.capture_range.reset(studio.duration)
    studio._sync_range_fields()
    studio.touch = lambda **_: None
    assert studio.range_intervals() == ((0, 6),)

    studio.set_range_interval(0, (0, 6), (0, 2))
    studio.set_range_interval(0, None, (4, 6))
    assert studio.range_intervals() == ((0, 2), (4, 6))
    studio.select_range_interval((0, 2), seek=False)
    assert studio.range_draft_edge(True) == "2"
    studio.set_range_draft_edge(True, "3")
    studio.apply_range_draft("apply")
    assert studio.range_intervals() == ((0, 3), (4, 6))

    studio.frame = 6
    assert studio.range_intervals() == ((6, 10),)
    studio.apply_range_draft("cut")
    assert studio.range_intervals() == ((6, 10),)
    studio.frame = 0
    studio.set_range_interval(0, (4, 6), None)
    assert studio.range_intervals() == ((0, 3),)
    assert [i for i in studio.frame_times if studio.capture_range.is_time_kept(i)] == [0, 1, 2, 6, 7, 8, 9]


def test_mono_reviewed_masks_reject_incompatible_export_before_video_open(lf):
    from collections import defaultdict
    from lfs_plugins.capture.extraction import DEFAULTS, validated

    labels = defaultdict(lambda: "setting")
    masks = lf.capture.CaptureMaskSpec()
    opts = validated({**DEFAULTS, "video": "unused.mov", "mask": True}, labels)
    with pytest.raises(ValueError) as error:
        lf.capture._prepare_clip(opts, [(0.0, 1.0, -1.0)], masks, [0.0, 0.1])
    assert str(error.value) == lf.ui.tr("video_extractor.err_reviewed_mask_options")
    opts["mask"] = False
    for invalid_timeline in ([0.1, 0.0], [0.0, 0.0]):
        with pytest.raises(ValueError) as error:
            lf.capture._prepare_clip(opts, [(0.0, 1.0, -1.0)], masks, invalid_timeline)
        assert str(error.value) == lf.ui.tr("capture.err_video_timeline")


@pytest.mark.parametrize(("overrides", "error_key"), [
    ({"dilation": "129"}, "masking_invalid_dilation"),
    ({"model": "missing.weights"}, "masking_invalid_model"),
    ({"circle": True, "fov": "360"}, "masking_invalid_fov"),
    ({"manual": True, "x": "1.1"}, "masking_invalid_seed"),
])
def test_automatic_mask_preflight_rejects_invalid_options_before_open(lf, overrides, error_key):
    from collections import defaultdict
    from lfs_plugins.capture.extraction import DEFAULTS, validated

    opts = validated({**DEFAULTS, "video": "unused.mov", "mask": True, **overrides},
                     defaultdict(lambda: "setting"))
    with pytest.raises(ValueError) as error:
        lf.capture._prepare_clip(opts, [(0.0, 1.0, -1.0)])
    assert str(error.value) == lf.ui.tr(f"video_extractor.{error_key}")


def test_mono_reviewed_masks_reject_incomplete_coverage_before_video_open(lf):
    from collections import defaultdict
    from lfs_plugins.capture.extraction import DEFAULTS, validated

    masks = lf.capture.CaptureMaskSpec()
    mask = lf.Tensor.full([8, 8], 255, device="cpu", dtype="uint8")
    masks.set_frame_mask(0, 5, mask)
    opts = validated({**DEFAULTS, "video": "unused.mov", "mode": "interval"}, defaultdict(lambda: "setting"))
    with pytest.raises(RuntimeError) as error:
        lf.capture._prepare_clip(opts, [(0.0, 0.1, -1.0)], masks, [0.0, 0.1], 5)
    assert str(error.value) == lf.ui.tr("capture.mask_apply_range_hint")


def test_mono_export_resolves_color_override_for_noncanonical_video_path(lf, tmp_path):
    from collections import defaultdict
    from pathlib import Path
    from shutil import copyfile
    from lfs_plugins.capture.extraction import DEFAULTS, validated

    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "panorama-vfr.mp4"
    video = tmp_path / "clip.mp4"
    copyfile(fixture, video)
    (tmp_path / "nested").mkdir()
    alias = tmp_path / "nested" / ".." / video.name
    opts = validated({**DEFAULTS, "video": str(alias), "mode": "interval"}, defaultdict(lambda: "setting"))
    profile = "builtin:sony-slog3"

    def extract(name, color, overrides):
        target = tmp_path / name
        run = lf.capture._prepare_clip(
            {**opts, "color_transform": color, "clip_color_transforms": overrides}, [(0.0, 0.1, 0.0)])
        assert run(str(target), lf.capture.FrameExtractionControl())[0] == 1
        return next(target.glob("*.png")).read_bytes()

    expected = extract("builtin", profile, {})
    assert extract("override", "original", {str(video): profile}) == expected
    assert extract("original", "original", {}) != expected


def test_mono_sparse_reviewed_export_writes_only_matching_masks(lf, tmp_path):
    from collections import defaultdict
    from pathlib import Path
    from lfs_plugins.capture.extraction import DEFAULTS, validated

    video = Path(__file__).resolve().parents[1] / "fixtures" / "panorama-vfr.mp4"
    source = lf.capture.open(str(video), index_variable_rate=True)
    times = source.frame_times()
    masks = lf.capture.CaptureMaskSpec()
    mask = lf.Tensor.full([8, 8], 255, device="cpu", dtype="uint8")
    masks.set_frame_mask(0, 5, mask)
    opts = validated({**DEFAULTS, "video": str(video), "mode": "interval", "interval": "1"},
                     defaultdict(lambda: "setting"))
    opts["sparse_reviewed_masks"] = True
    segments = [(times[i], times[i + 1], times[i]) for i in range(2)]
    run = lf.capture._prepare_clip(opts, segments, masks, times, 5)
    count, summary, _ = run(str(tmp_path), lf.capture.FrameExtractionControl())
    images = sorted((tmp_path / "images").glob("*.png"))
    sidecars = list((tmp_path / "masks").glob("*.png"))
    assert count == len(images) == 2
    assert [sidecar.name for sidecar in sidecars] == [images[0].name + ".png"]
    assert lf.ui.tr("video_extractor.reviewed_masks_written").format(1) in summary
    with pytest.raises(lf.Error) as failure:
        run(str(tmp_path), lf.capture.FrameExtractionControl())
    assert failure.value.written_frames == 0
    assert sorted((tmp_path / "images").glob("*.png")) == images


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_reviewed_export_applies_display_rotation_once(lf, tmp_path, rotation):
    from collections import defaultdict
    import shutil
    import subprocess
    import numpy as np
    from lfs_plugins.capture.extraction import DEFAULTS, validated

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("MOV display matrix fixture requires ffmpeg")

    def transcode(*args):
        return subprocess.check_output([ffmpeg, "-v", "error", *args])

    raw, video = tmp_path / "raw.mov", tmp_path / "portrait.mov"
    transcode("-f", "lavfi", "-i", "color=black:s=128x64:r=5:d=1",
              "-vf", "drawbox=x=0:y=0:w=64:h=64:c=white:t=fill", "-c:v", "mpeg4", raw)
    if b"-display_rotation" in transcode("-h", "full"):
        transcode("-display_rotation", "90", "-i", raw, "-c", "copy", video)
    else:
        transcode("-i", raw, "-c", "copy", "-metadata:s:v:0", "rotate=90", video)
    source = lf.capture.open(str(video), index_variable_rate=True)
    times = source.frame_times()
    preview = source.read_preview(0, 0, 128).numpy()
    assert preview.shape == (128, 64, 3)
    valid = np.where(preview[:, :, 0] > 127, 255, 0).astype(np.uint8)
    masks = lf.capture.CaptureMaskSpec()
    masks.set_frame_mask(0, 0, lf.Tensor.from_numpy(valid))
    opts = validated({**DEFAULTS, "video": str(video), "mode": "interval", "rotation": str(rotation)},
                     defaultdict(lambda: "setting"))
    run = lf.capture._prepare_clip(opts, [(times[0], times[1], times[0])], masks, times, 0)
    out = tmp_path / "export"
    assert run(str(out), lf.capture.FrameExtractionControl())[0] == 1

    def pixels(folder):
        path = next((out / folder).glob("*.png"))
        return np.frombuffer(transcode("-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"), dtype=np.uint8)

    image, mask = pixels("images"), pixels("masks")
    assert 0 < np.count_nonzero(mask) < mask.size
    np.testing.assert_array_equal(image > 127, mask > 127)


def test_extraction_capability_controls_workspace_batch(lf, tmp_path, monkeypatch):
    import json
    from lfs_plugins.capabilities import CapabilityRegistry
    from lfs_plugins.capture import controller, extraction

    registry = CapabilityRegistry()
    monkeypatch.setattr(CapabilityRegistry, "_instance", registry)
    extraction.register_extraction_capability()

    def invoke(action, **kwargs):
        reply = registry.invoke("capture.frame_extraction", dict(action=action, **kwargs))
        return json.loads(json.dumps(reply))

    studio = controller.CaptureController(extracting=True)
    monkeypatch.setattr(controller, "_EXTRACTOR", studio)
    studio.touch = lambda **_: None
    try:
        assert not invoke("start")["success"]
        video = str(Path(__file__).resolve().parents[1] / "fixtures" / "panorama-vfr.mp4")
        source = lf.capture.open(video, index_variable_rate=True)
        studio.source, studio.stage = source, extraction.OUTPUT
        studio.source_kind, studio.lens_count = source.kind, source.lens_count
        studio.capture_path, studio.video_paths = video, [video]
        studio.clips = source.clips()
        studio.frame_times = source.frame_times()
        studio.frame_count = len(studio.frame_times)
        studio.duration = studio.clips[0]["duration"]
        studio.capture_range.reset(studio.duration)
        runner = studio.extraction
        runner.settings(studio).update(output=str(tmp_path / "out"), mode="interval", interval="3")
        start = invoke("start")
        assert start["success"] and start["state"] == "running", start
        assert not invoke("start")["success"]
        assert not invoke("cancel", job_id="stale")["success"]
        assert not runner.control.cancelled
        runner.future.result(timeout=15)
        assert runner.poll(studio)
        done = invoke("status", job_id=start["job_id"])
        assert done["state"] == "completed", done
        assert done["results"][video]["count"] == len(list((tmp_path / "out").rglob("*.png"))) > 0
        conflict = invoke("start")
        runner.future.result(timeout=15)
        runner.poll(studio)
        blocked = invoke("status", job_id=conflict["job_id"])
        assert blocked["state"] == "needs_destination" and video in blocked["proposals"]
        assert not blocked["results"]

        from threading import Event
        release = Event()
        run = extraction.ExtractionBatch.run

        def delayed(batch, progress):
            assert release.wait(5)
            return run(batch, progress)

        monkeypatch.setattr(extraction.ExtractionBatch, "run", delayed)
        runner.settings(studio)["output"] = str(tmp_path / "cancelled")
        job = invoke("start")
        try:
            assert not invoke("cancel", job_id=start["job_id"])["success"]
            assert invoke("cancel", job_id=job["job_id"])["state"] == "cancelling"
        finally:
            release.set()
        runner.future.result(timeout=15)
        runner.poll(studio)
        assert invoke("status")["state"] == "cancelled"
        assert not (tmp_path / "cancelled").exists()
    finally:
        studio.pool.shutdown(wait=True, cancel_futures=True)


def test_apply_settings_probes_an_unclicked_queued_video(lf, tmp_path):
    import time
    from pathlib import Path
    from lfs_plugins.capture.controller import CaptureController
    from lfs_plugins.capture.extraction import OUTPUT

    video = Path(__file__).resolve().parents[1] / "fixtures" / "panorama-vfr.mp4"
    source = lf.capture.open(str(video))
    studio = CaptureController(extracting=True)
    studio.source, studio.stage = source, OUTPUT
    studio.source_kind, studio.lens_count = source.kind, source.lens_count
    studio.capture_path = str(tmp_path / "donor.mp4")
    studio.video_paths = [studio.capture_path]
    studio.clips = [{**source.clips()[0], "path": studio.capture_path}]
    studio.touch = lambda **_: None
    try:
        extraction = studio.extraction
        donor = extraction.settings(studio)
        donor.update(mode="interval", interval="3", sharp=True, threshold="25")
        extraction.queue_videos(studio, [str(video)])
        assert not extraction.selected_queue_path
        extraction.apply_to_all(studio)
        assert extraction.queue_probes
        deadline = time.monotonic() + 10
        while extraction.queue_probes and time.monotonic() < deadline:
            while studio._posted:
                studio._posted.pop(0)()
            time.sleep(0.01)
        assert not extraction.queue_probes, extraction.queue_errors
        options = extraction.settings_for_path(str(video))
        assert (options["mode"], options["interval"], options["sharp"], options["threshold"]) == (
            "interval", "3", True, "25")
    finally:
        studio.pool.shutdown(wait=True, cancel_futures=True)


def test_closed_mask_workspace_releases_its_shared_history_entries(lf):
    from lfs_plugins.capture.controller import CaptureController

    lf.undo.clear()
    try:
        capture = CaptureController()
        extractor = CaptureController(extracting=True)
        for studio in (capture, extractor):
            studio.source = object()
            studio.stage, studio.slam_phase = 3, "ready"
            studio.touch = lambda **_: None
            studio._update_coverage = lambda: None

        def change(owner, value):
            owner.frame_add = value

        before, after = {}, {(0, 0): object()}
        for studio in (capture, extractor):
            change(studio, after)
            studio._record_mask_edit("capture.find_people", change, before, after)
        lf.undo._discard_scope(extractor._mask_undo_scope)
        assert all(item["scope"] != extractor._mask_undo_scope for item in lf.undo.stack()["undo"])
        assert capture._dispatch_capture_action(lf.keymap.Action.UNDO)
        assert capture.frame_add == before and extractor.frame_add == after
    finally:
        lf.undo.clear()


def test_mono_people_this_frame_is_visible_to_reviewed_export(lf, monkeypatch):
    from lfs_plugins.capture.controller import CaptureController
    from lfs_plugins.capture.people import PeopleProposal

    studio = CaptureController()
    studio.extraction.enabled = True
    studio.source = object()
    studio.source_kind = "video"
    studio.clips = [{"path": "clip.mov", "start_frame": 0, "frame_count": 1}]
    studio.stage, studio.frame, studio.slam_phase = 3, 0, "ready"
    studio.frame_count, studio.lens_count = 1, 1
    studio.frame_times = [0.0]
    studio.mask_frame_is_kept = lambda _: True
    studio._lens_shape = lambda _: (8, 8)
    undo = []
    monkeypatch.setattr(lf.undo, "push", lambda _label, undo_fn, redo_fn, **_: undo.append((undo_fn, redo_fn)))
    studio._update_coverage = lambda: None
    studio.touch = lambda **_: None
    studio._set_sam_enabled(0, True)
    mask = lf.Tensor.full([8, 8], 255, dtype="uint8", device="cpu")
    studio.people_proposal = PeopleProposal(studio.source, 0, {}, masks={0: mask}, ready=True)

    studio.apply_people()

    assert studio.has_sam_edit()
    assert studio.extraction.clip_has_people_mask(studio, 0)
    assert (0, 0) in studio.sam_single
    assert (0, 0) not in studio.frame_add
    undo[-1][0]()
    assert not studio.extraction.clip_has_people_mask(studio, 0)
    undo[-1][1]()
    assert studio.extraction.clip_has_people_mask(studio, 0)
    studio.clear_sam()
    assert not studio.has_sam_edit()
    assert not studio.extraction.clip_has_people_mask(studio, 0)


def test_rig_mask_export_keeps_complete_pairs_on_conflict(lf, tmp_path):
    folder = tmp_path / "source"
    pixels = lf.Tensor.full([48, 64, 3], 0.5, device="cpu", dtype="float32")
    for lens in ("cam0", "cam1"):
        images = folder / "images" / lens
        images.mkdir(parents=True)
        for index in range(2):
            lf.io.save_image(str(images / f"frame_{index:03}.png"), pixels, include_provenance=False)
    source = lf.capture.open(str(folder))
    selection = lf.capture.CaptureRange()
    selection.normalize(source.duration)
    masks = lf.capture.CaptureMaskSpec()
    mask = lf.Tensor.full([48, 64], 0, device="cpu", dtype="uint8")
    masks.set_frame_mask(0, 0, mask)

    output = tmp_path / "paired"
    result = source.export_frames(selection, str(output), "png", require_complete=True, masks=masks)
    images = sorted((output / "images").glob("*.png"))
    assert result["written_frames"] == len(images) == 4
    assert {path.name for path in (output / "masks").glob("*.png")} == {
        image.name + ".png" for image in images
    }

    partial = tmp_path / "partial"
    conflicts = partial / "masks"
    conflicts.mkdir(parents=True)
    blocked = conflicts / (images[1].name + ".png")
    blocked.write_bytes(b"existing mask")
    control = lf.capture.FrameExtractionControl()
    with pytest.raises(RuntimeError, match=re.escape(images[1].name)) as failure:
        source.export_frames(selection, str(partial), "png", control=control, require_complete=True, masks=masks)
    assert failure.value.written_frames == 1
    assert [path.name for path in (partial / "images").glob("*.png")] == [images[0].name]
    assert blocked.read_bytes() == b"existing mask"


def test_people_proposal_is_applied_to_both_lenses_in_one_edit(lf):
    from lfs_plugins.capture import controller as capture
    from lfs_plugins.capture.people import PeopleProposal

    studio = capture.CaptureController()
    studio.frame_count, studio.frame_times = 6, list(range(6))
    studio.lens_count = 2
    studio.source = types.SimpleNamespace(lens_count=2)
    studio.stage, studio.frame, studio.slam_phase = 3, 4, "ready"
    studio._lens_shape = lambda _lens: (2, 2)
    studio.touch = lambda **_kwargs: None
    studio._update_coverage = lambda: None
    edits = []
    studio._record_mask_edit = lambda *args: edits.append(args)
    mask = lf.Tensor.full([2, 2], 255, dtype="uint8", device="cpu")
    studio.people_proposal = PeopleProposal(
        studio.source, studio.frame, {}, masks={0: mask, 1: mask}, ready=True)

    # Applying a proposal to a different frame must leave both lenses untouched.
    studio.frame = 5
    studio.apply_people()
    assert not studio.frame_add and not edits

    studio.frame = 4
    studio.frame_erase[0, 4] = mask
    assert not capture.mk.any_nonzero(studio.user_paint(0, 4, include_people=True))
    assert capture.mk.any_nonzero(studio.user_paint(1, 4, include_people=True))
    studio.apply_people()
    assert not capture.mk.any_nonzero(studio.user_paint(0, 4))
    assert capture.mk.any_nonzero(studio.user_paint(1, 4))
    assert set(studio.frame_add) == {(0, 4), (1, 4)}
    assert len(edits) == 1
    _, restore, before, after, _ = edits[0]
    restore(studio, before)
    assert not studio.frame_add
    restore(studio, after)
    assert set(studio.frame_add) == {(0, 4), (1, 4)}

def test_people_request_is_discarded_when_sam_worker_retires(lf, monkeypatch):
    from lfs_plugins.capture import controller as capture
    from lfs_plugins.capture.people import PeopleProposal

    studio = capture.CaptureController()
    studio.source = object()
    studio.stage, studio.frame, studio.slam_phase = 3, 4, "ready"
    studio.people_proposal = PeopleProposal(studio.source, studio.frame, {})
    studio.people_status = "Searching"
    studio.touch = lambda **_kwargs: None
    sam = types.SimpleNamespace(request=0, busy=True, phase="closing", mask=None, key=None)

    def poll():
        sam.busy = False
        sam.phase = "idle"
        return False

    sam.poll = poll
    monkeypatch.setattr(studio, "sam", sam)
    assert studio._poll_sam()
    assert studio.people_proposal is None
    assert not studio.people_status
    assert not studio.frame_add


@pytest.mark.parametrize("scenario", ["retry", "seek", "color", "queued_color", "undo_box", "late_close", "disable"])
def test_manual_sam_waits_for_cancelled_people_request(lf, tmp_path, monkeypatch, scenario):
    from unittest.mock import Mock

    from lfs_plugins.capture import controller as capture, masks
    from lfs_plugins.capture.people import PeopleProposal

    phases = ["idle", "closing", "idle"] if scenario == "late_close" else ["closing", "closing", "idle"]
    fake_lf, state = _install_fake_lf(phases)
    fake_lf.io = lf.io
    submit = Mock(side_effect=[0, 7] if scenario == "late_close" else [7])
    fake_lf.ui.sam_preview_submit = submit
    monkeypatch.setattr(masks, "lf", fake_lf)

    image = tmp_path / "preview.png"
    image.touch()
    studio = capture.CaptureController()
    studio.source = types.SimpleNamespace(kind="image_folder", image_frame_path=lambda *_: str(image))
    studio.stage, studio.frame, studio.slam_phase = 3, 4, "ready"
    studio.mask_tool = "sam"
    studio.touch = Mock()
    studio._update_coverage = Mock()
    studio.mask_frame_is_kept = lambda _: True
    studio.sam = masks.SamBridge(str(tmp_path))
    bridge_submit = Mock(wraps=studio.sam.submit)
    studio.sam.submit = bridge_submit
    if scenario in ("color", "queued_color"):
        studio.source = types.SimpleNamespace(kind="video", lens_count=1)
        old_image = lf.Tensor.full([16, 16, 3], 40, device="cpu", dtype="uint8")
        fresh_image = lf.Tensor.full([16, 16, 3], 80, device="cpu", dtype="uint8")
        studio.displayed = (4, old_image, None)
    state["request"] = studio.sam.request = 2
    studio.people_proposal = PeopleProposal(studio.source, studio.frame, {})

    studio.cancel_people()
    studio.mask_click(0, 0.3, 0.5)
    studio.mask_click(0, 0.6, 0.5, positive=False)
    if scenario == "undo_box":
        studio._record_mask_edit = Mock()
        studio.mask_box(0, 0.1, 0.1, 0.8, 0.8)
    while studio._posted:
        studio._posted.pop(0)()
    assert studio.sam.phase == "closing"
    assert state["closed"] == 1
    initial_calls = int(scenario == "late_close")
    assert submit.call_count == initial_calls
    studio._poll_sam()
    assert submit.call_count == initial_calls
    if scenario in ("seek", "undo_box"):
        studio.frame += 1
        if scenario == "undo_box":
            _, restore, before, _, _ = studio._record_mask_edit.call_args.args
            restore(studio, before)
            assert (0, 4) not in studio.sam_boxes
    elif scenario == "color":
        studio._on_effective_color_changed(None)
    elif scenario == "disable":
        studio.set_mask_preset("operator", False)
    studio._poll_sam()
    if scenario == "queued_color":
        assert studio.sam.phase == "queued" and len(studio._posted) == 1
        studio._on_effective_color_changed(None)
        studio._posted.pop(0)()
        assert studio.sam.phase == "idle"
    if scenario in ("seek", "undo_box", "color", "queued_color"):
        assert studio._pending_sam_preview == (0, 4)
        submit.assert_not_called()
        if scenario in ("seek", "undo_box"):
            studio.frame = 4
            studio._poll_sam()
        else:
            assert studio._accept_frame_preview(studio.source, 4, fresh_image, None)
    while studio._posted:
        studio._posted.pop(0)()
    if scenario in ("color", "queued_color"):
        assert bridge_submit.call_args.args[2] is fresh_image
    assert studio._pending_sam_preview is None
    if scenario == "disable":
        submit.assert_not_called()
    else:
        assert submit.call_count == initial_calls + 1
        assert submit.call_args.kwargs["points"] == [[0.3, 0.5, 1.0], [0.6, 0.5, 0.0]]
        mask = object()
        monkeypatch.setattr(masks, "overlay_to_masked", lambda *_: mask)
        fake_lf.ui.sam_preview_poll = lambda: {"phase": "ready", "request": 7, "overlays": [object()]}
        studio._poll_sam()
        assert studio.sam_single[(0, 4)] is mask


@pytest.mark.parametrize("closing", [False, True])
def test_older_sam_callback_preserves_newer_deferred_frame(lf, tmp_path, monkeypatch, closing):
    from unittest.mock import Mock

    from lfs_plugins.capture import controller as capture, masks

    fake_lf, state = _install_fake_lf(["closing", "idle"] if closing else [])
    fake_lf.io = lf.io
    submit = Mock(return_value=7)
    fake_lf.ui.sam_preview_submit = submit
    monkeypatch.setattr(masks, "lf", fake_lf)

    studio = capture.CaptureController()
    studio.source = types.SimpleNamespace(kind="video", lens_count=1)
    studio.stage, studio.frame = 3, 4
    studio.mask_tool = "sam"
    studio.touch = Mock()
    studio._update_coverage = Mock()
    studio.mask_frame_is_kept = lambda _: True
    studio.sam = masks.SamBridge(str(tmp_path))
    frame = lf.Tensor.full([16, 16, 3], 40, device="cpu", dtype="uint8")
    studio.displayed = (4, frame, None)

    studio.mask_click(0, 0.3, 0.5)
    assert len(studio._posted) == 1
    if closing:
        studio.sam.request = state["request"]
        studio.sam.close()
    studio.frame = 5
    studio.mask_click(0, 0.8, 0.5)
    assert studio._pending_sam_preview == (0, 5)
    studio._posted.pop(0)()
    assert studio._pending_sam_preview == (0, 5)
    submit.assert_not_called()
    assert studio._accept_frame_preview(studio.source, 5, frame, None)
    if closing:
        assert not studio._posted
        studio._poll_sam()
    studio._posted.pop(0)()
    submit.assert_called_once()
    assert submit.call_args.kwargs["points"] == [[0.8, 0.5, 1.0]]
    assert studio.sam.key == (0, 5)


def test_queued_sam_resumes_immediately_after_color_change_when_input_ready(lf, tmp_path, monkeypatch):
    from unittest.mock import Mock

    from lfs_plugins.capture import controller as capture, masks

    fake_lf, _ = _install_fake_lf(["idle"])
    fake_lf.io = lf.io
    submit = Mock(return_value=7)
    fake_lf.ui.sam_preview_submit = submit
    monkeypatch.setattr(masks, "lf", fake_lf)

    image = tmp_path / "preview.png"
    image.touch()
    studio = capture.CaptureController()
    studio.source = types.SimpleNamespace(kind="image_folder", image_frame_path=lambda *_: str(image))
    studio.stage, studio.frame, studio.slam_phase = 3, 4, "ready"
    studio.mask_tool = "sam"
    studio.touch = Mock()
    studio._update_coverage = Mock()
    studio.mask_frame_is_kept = lambda _: True
    studio.sam = masks.SamBridge(str(tmp_path))

    studio.mask_click(0, 0.3, 0.5)
    assert len(studio._posted) == 1
    studio._on_effective_color_changed(None)
    assert studio.sam.phase == "idle"
    # Pop the stale callback: image_folder needs no async decode, so it must immediately
    # re-queue a fresh submit without stalling for another UI event.
    studio._posted.pop(0)()
    assert len(studio._posted) == 1
    studio._posted.pop(0)()
    assert studio._pending_sam_preview is None
    submit.assert_called_once()
    assert submit.call_args.kwargs["points"] == [[0.3, 0.5, 1.0]]


def test_clear_frame_masks_and_apply_mask_range_discard_pending_sam_preview(lf, tmp_path, monkeypatch):
    from unittest.mock import Mock

    from lfs_plugins.capture import controller as capture, masks

    fake_lf, _ = _install_fake_lf(["idle", "idle"])
    fake_lf.io = lf.io
    monkeypatch.setattr(masks, "lf", fake_lf)

    image = tmp_path / "preview.png"
    image.touch()
    studio = capture.CaptureController()
    studio.source = types.SimpleNamespace(kind="image_folder", lens_count=1, image_frame_path=lambda *_: str(image))
    studio.stage, studio.frame, studio.slam_phase = 3, 4, "ready"
    studio.lens_count = 1
    studio.mask_tool = "sam"
    studio.touch = Mock()
    studio._update_coverage = Mock()
    studio._record_mask_edit = Mock()
    studio.mask_frame_is_kept = lambda _: True
    studio.sam = masks.SamBridge(str(tmp_path))

    studio.sam_points[(0, 4)] = [(0.3, 0.5, True)]
    studio.sam_single[(0, 4)] = lf.Tensor.full([8, 8], 255, device="cpu", dtype="uint8")
    studio._pending_sam_preview = (0, 4)
    studio.clear_frame_masks()
    assert studio._pending_sam_preview is None

    # Undo restoring sam_single must also keep _pending_sam_preview cleared.
    _, apply_frame, before, _, _ = studio._record_mask_edit.call_args.args
    studio._pending_sam_preview = (0, 4)
    apply_frame(studio, before)
    assert studio._pending_sam_preview is None

    # Starting range tracking on the clip clears any deferred single-frame preview for that clip.
    studio._pending_sam_preview = (0, 4)
    studio.sam_seeds[0] = (0, 4)
    fake_job = types.SimpleNamespace(status=lambda: {"done": False, "progress": 0.0})
    studio._launch_mask_range = Mock(return_value=fake_job)
    assert studio.apply_mask_range(0, 4)
    assert studio._pending_sam_preview is None


@pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
def test_people_range_publishes_both_lenses_together(lf, monkeypatch, outcome):
    from lfs_plugins.capture import controller as capture
    from lfs_plugins.capture.people import PeopleProposal

    studio = capture.CaptureController()
    times = [[0.0, 0.1, 0.2], [0.0, 0.3, 0.4]]
    studio.source = types.SimpleNamespace(
        lens_count=2,
        frame_count=lambda lens: len(times[lens]),
        frame_time=lambda lens, frame: times[lens][frame],
    )
    studio.stage, studio.frame, studio.slam_phase = 3, 1, "ready"
    studio.frame_times = [0.0, 0.1, 0.2]
    studio.capture_range.out_time = 0.2
    studio.lens_count = 2
    studio.sam = types.SimpleNamespace(busy=True)
    mask = lf.Tensor.full([2, 2], 255, dtype="uint8", device="cpu")
    adjusted = lf.Tensor.full([2, 2], 0, dtype="uint8", device="cpu")
    studio.people_proposal = PeopleProposal(
        studio.source, studio.frame, {}, masks={0: mask, 1: mask}, ready=True,
        border_offset=-2, adjusted_masks={0: adjusted, 1: adjusted})
    monkeypatch.setattr(studio, "_update_coverage", lambda: None)
    jobs = []

    class Job:
        done = False
        error = ""
        cancelled = False

        def status(self):
            return dict(done=self.done, error=self.error, cancelled=self.cancelled)

        def cancel(self):
            self.cancelled = True

    def launch(lens, seed_frame, window, *, selection, seed_mask, reviewed_border_offset):
        assert lens == len(jobs)
        expected_window = (0, 2) if lens == 0 else (0, 1)
        assert seed_frame == 1 and window == expected_window
        assert selection is not studio.capture_range
        assert selection.min_angle_deg == 4.5 and selection.target_fps == 3.0
        assert list(seed_mask.shape) == [1, 1, 2, 2]
        assert seed_mask.to("float32").sum().item() == 4 * 255
        assert reviewed_border_offset == -2
        jobs.append(Job())
        return jobs[-1]

    monkeypatch.setattr(studio, "_launch_mask_range", launch)
    # Lens 0 is in range, but lens 1 initially has an out-of-range timestamp.
    assert not studio.can_track_people_range()
    studio.apply_people_range()
    assert not jobs and studio.people_proposal is not None
    times[1][1] = 0.12
    studio.capture_range.min_angle_deg = 4.5
    studio.capture_range.target_fps = 3.0
    studio.apply_people_range()
    assert studio.people_proposal is None
    assert not studio._poll_people_range() and not jobs
    studio.sam.busy = False
    assert studio._poll_people_range()
    jobs[0].done = True
    assert studio._poll_people_range()
    assert not studio.mask_range_jobs
    assert len(jobs) == 2

    if outcome == "cancel":
        studio.cancel_mask_range()
        assert studio._active_range_job is not None
    elif outcome == "failure":
        jobs[1].error = "write failed"
    jobs[1].done = True
    assert studio._poll_people_range()
    assert studio._active_range_job is None
    if outcome == "success":
        assert studio.mask_range_jobs == {(0, 0): jobs[0], (0, 1): jobs[1]}
        assert studio.sam_enabled_for(studio.frame)
    else:
        assert not studio.mask_range_jobs
        assert all(job.cancelled for job in jobs)

def test_find_people_submits_two_lenses_and_clears_review_on_seek(lf, monkeypatch):
    from unittest.mock import Mock

    from lfs_plugins.capture import controller as capture, people

    studio = capture.CaptureController()
    studio.frame_times = [0.0, 1.0]
    studio.stage, studio.slam_phase = 3, "ready"
    studio.frame_count, studio.lens_count, studio.duration = 2, 2, 1.0
    studio.source = types.SimpleNamespace(lens_count=2, nearest_frame=lambda *_args: 1)
    studio.displayed = (0, object(), object())
    studio._sam_preview_input = lambda lens, _frame: studio.displayed[lens + 1]
    studio._lens_shape = lambda _lens: (2, 2)
    studio.touch = lambda **_kwargs: None
    studio._update_coverage = lambda: None
    studio.post = lambda callback: callback()
    studio.sam = types.SimpleNamespace(busy=False, phase="idle", request=0,
                                       submit=Mock(return_value=True), close=Mock(),
                                       semantic_limited=False, key=None,
                                       mask=lf.Tensor.full([2, 2], 255, dtype="uint8", device="cpu"))
    monkeypatch.setattr(people, "_person_tokens", lambda: (101, 2711, 102))
    studio.find_people()
    assert studio.sam.submit.call_args.args[0] == 0
    assert studio._poll_people_proposal(True)
    assert studio.sam.submit.call_args.args[0] == 1
    assert not studio.people_proposal.ready
    assert studio._poll_people_proposal(True)
    assert set(studio.people_proposal.preview_masks) == {0, 1}
    assert studio.people_proposal.ready

    studio.seek(1.0, decode_preview=False)
    assert studio.people_proposal is None
    assert not studio.people_status
    assert not studio.mask_edit_locked()


def test_people_range_blocks_mask_shortcuts_and_direct_edits(lf, monkeypatch):
    from lfs_plugins.capture import controller as capture

    studio = capture.CaptureController()
    studio.stage, studio.source, studio.slam_phase = 3, object(), "ready"
    studio._people_range = object()
    before = studio.paint_scope
    def forbidden(*_args):
        pytest.fail("Mask edit ran while range tracking owned SAM")
    monkeypatch.setattr(studio, "brush_end", forbidden)
    monkeypatch.setattr(studio, "_sam_preview_input", forbidden)
    assert studio._dispatch_capture_action(lf.keymap.Action.UNDO)
    assert studio._dispatch_capture_action(lf.keymap.Action.REDO)
    studio.clear_paint()
    studio.clear_sam()
    studio.remove_mask_box()
    studio.set_paint_scope("frame" if before == "static" else "static")
    studio._submit_sam_preview(0, 0)
    assert studio.paint_scope == before


def test_offset_masked_boundary_u8_signed_disk(lf, gpu_available):
    if not gpu_available:
        pytest.skip("CUDA device unavailable")
    import numpy as np

    pixels = np.zeros((5, 5), dtype=np.uint8)
    pixels[1:4, 1:4] = 255
    mask = lf.Tensor.from_numpy(pixels)
    for offset, count in ((-1, 1), (0, 9), (1, 21)):
        result = lf.capture.offset_masked_boundary_u8(mask, offset)
        assert tuple(result.shape) == (5, 5)
        assert result.to("float32").sum().item() == 255 * count
    with pytest.raises(ValueError):
        lf.capture.offset_masked_boundary_u8(mask, 7)


def test_sam_bridge_and_people_report_live_weight_download_progress(lf, tmp_path, monkeypatch):
    from lfs_plugins.capture import controller as capture, masks as mk, people

    snapshots = [
        {"request": 1, "phase": "downloading", "download_model": "LLMDet",
         "download_done": 50 * 1024 * 1024, "download_total": 200 * 1024 * 1024},
        {"request": 1, "phase": "verifying", "download_model": "LLMDet",
         "download_done": 150 * 1024 * 1024, "download_total": 200 * 1024 * 1024},
        {"request": 1, "phase": "loading", "download_model": "", "download_done": 0, "download_total": 0},
        {"request": 1, "phase": "predicting", "download_model": "", "download_done": 0, "download_total": 0},
    ]
    monkeypatch.setattr(lf.ui, "sam_preview_poll", lambda: snapshots.pop(0) if snapshots else {"request": 1, "phase": "predicting"}, raising=False)
    monkeypatch.setattr(lf.ui, "tr", lambda k: {
        "image_preview.sam_downloading": "Downloading weights",
        "image_preview.sam_verifying": "Verifying weights",
        "image_preview.sam_loading": "Loading model",
        "image_preview.sam_predicting": "Predicting",
        "image_preview.sam_tracking": "Tracking",
    }.get(k, k), raising=False)

    studio = capture.CaptureController()
    studio.source = object()
    studio.stage, studio.frame, studio.slam_phase = 3, 0, "ready"
    studio.frame_count, studio.lens_count = 4, 2
    studio.frame_times = [0.0, 1.0, 2.0, 3.0]
    studio.touch = lambda **_k: None
    studio.sam.request = 1
    studio.sam.phase = "running"
    studio.people_proposal = people.PeopleProposal(studio.source, 0, {})
    studio.people_status = "Predicting"

    # Downloading weights reports model name, percent, MB, and determinate progress fraction.
    assert studio._poll_sam()
    assert "Downloading weights" in studio.people_status
    assert "LLMDet" in studio.people_status
    assert "25%" in studio.people_status
    assert mk.sam_download_progress(studio) == (True, pytest.approx(0.25))

    # Verifying weights updates live text and determinate fraction.
    assert studio._poll_sam()
    assert "Verifying weights" in studio.people_status
    assert "75%" in studio.people_status
    assert mk.sam_download_progress(studio) == (True, pytest.approx(0.75))

    # Loading clears download progress fraction and reports loading model.
    assert studio._poll_sam()
    assert "Loading model" in studio.people_status
    assert mk.sam_download_progress(studio) == (False, 0.0)

    # Predicting includes lens progress (1/2) on dual-lens captures.
    assert studio._poll_sam()
    assert "Predicting" in studio.people_status
    assert "(1/2)" in studio.people_status

    # Range tracking status formats percentage and frame count.
    studio.people_proposal = None
    studio._active_range_job = (0, 0)
    studio.mask_range_status = {"progress": 0.4, "completed": 40, "total": 100}
    status = mk.sam_tool_status(studio)
    assert "Tracking" in status and "40%" in status and "40 / 100" in status


def test_people_proposal_can_be_refined_with_brush_before_range_tracking(lf, monkeypatch):
    import numpy as np
    from lfs_plugins.capture import controller as capture
    from lfs_plugins.capture.people import PeopleProposal

    studio = capture.CaptureController()
    studio.source = types.SimpleNamespace(
        frame_count=lambda _lens: 4,
        frame_time=lambda _lens, frame: float(frame),
    )
    studio.stage, studio.frame, studio.slam_phase = 3, 1, "ready"
    studio.frame_count, studio.lens_count = 4, 2
    studio.frame_times = [0.0, 1.0, 2.0, 3.0]
    studio._lens_shape = lambda _lens: (16, 16)
    studio.mask_presets["circle"] = False
    studio.touch = lambda **_k: None
    studio._update_coverage = lambda: None
    studio.sam = types.SimpleNamespace(busy=False, phase="idle", request=0)

    base = lf.Tensor.zeros([16, 16], dtype="uint8", device="cpu")
    studio.people_proposal = PeopleProposal(studio.source, 1, {}, masks={0: base}, ready=True)
    studio.mask_tool = "paint"
    studio.brush_px = 4.0

    # Brush adds missed object (e.g. phone in hand) directly onto proposal.masks[0]
    # and can also paint onto Lens 1 before tracking across the clip.
    assert studio.can_brush_people_proposal()
    studio.brush_start(0, 0.5, 0.5)
    studio.brush_end()
    studio.brush_start(1, 0.5, 0.5)
    studio.brush_end()

    assert studio.people_proposal is not None and studio.people_proposal.ready
    assert 0 in studio.people_proposal.masks and 1 in studio.people_proposal.masks
    assert studio.people_proposal.masks[0].numpy()[8, 8] == 255
    assert studio.people_proposal.masks[1].numpy()[8, 8] == 255

    # Erase trims false positives on the ready proposal too.
    studio.set_mask_tool("erase")
    assert studio.mask_tool == "erase"
    studio.brush_start(0, 0.5, 0.5)
    studio.brush_end()
    assert studio.people_proposal.masks[0].numpy()[8, 8] == 0

    # Applying to range launches tracking with the refined proposal masks.
    launched = []
    studio._launch_mask_range = lambda lens, seed_frame, window, *, selection, seed_mask, reviewed_border_offset: (
        launched.append((lens, seed_frame, seed_mask.numpy().copy())),
        types.SimpleNamespace(status=lambda: {"done": True}, cancel=lambda: None),
    )[1]
    studio.apply_people_range()
    studio._poll_people_range()
    studio._poll_people_range()
    assert [lens for lens, _, _ in launched] == [0, 1]
    assert launched[1][2][0, 0, 8, 8] == 255


def test_clear_all_masks_and_clear_frame_masks_with_undo(lf, monkeypatch):
    from lfs_plugins.capture import controller as capture, masks as mk

    undo_stack = []
    monkeypatch.setattr(lf.undo, "push", lambda _lbl, u, r, **_k: undo_stack.append((u, r)), raising=False)
    monkeypatch.setattr(lf.ui, "tr", lambda k: k, raising=False)

    studio = capture.CaptureController()
    studio.source = object()
    studio.stage, studio.frame, studio.slam_phase = 3, 1, "ready"
    studio.frame_count, studio.lens_count = 4, 2
    studio.frame_times = [0.0, 1.0, 2.0, 3.0]
    studio._lens_shape = lambda _lens: (8, 8)
    studio.is_fisheye = True
    studio.mask_presets = {"circle": True, "rim": True, "operator": True}
    studio.touch = lambda **_k: None
    studio._update_coverage = lambda: None
    studio.sam.close = lambda: None

    rim = lf.Tensor.full([8, 8], 255, dtype="uint8", device="cpu")
    st_paint = lf.Tensor.full([8, 8], 255, dtype="uint8", device="cpu")
    sam_f1 = lf.Tensor.full([8, 8], 255, dtype="uint8", device="cpu")
    studio.occluders = [rim, rim]
    studio.static_paint = [st_paint, None]
    studio.frame_add[(0, 1)] = st_paint.clone()
    studio.sam_single[(0, 1)] = sam_f1
    studio.sam_points[(0, 1)] = [(0.5, 0.5, True)]
    studio.sam_seeds[0] = (0, 1)

    # Clear frame only: frame 1 becomes unmasked across static paint, rim, and SAM,
    # while frame 2 keeps its static paint & rim, and presets stay enabled.
    assert studio.has_frame_mask(1)
    studio.clear_frame_masks()
    assert not studio.has_frame_mask(1)
    assert not mk.any_nonzero(studio.user_paint(0, 1))
    assert not mk.any_nonzero(studio.effective_occluder(0, 1))
    assert not mk.any_nonzero(studio.sam_mask_for(0, 1))
    assert mk.any_nonzero(studio.user_paint(0, 2))
    assert mk.any_nonzero(studio.effective_occluder(0, 2))
    assert studio.mask_presets["circle"] is True
    assert studio.mask_presets["rim"] is True

    # Undo restores frame 1 masks cleanly.
    undo_stack[-1][0]()
    assert studio.has_frame_mask(1)
    assert (0, 1) in studio.sam_single

    # Clear all masks: wipes every mask layer AND disables Lens circle, Lens rim, and SAM 2.
    studio.mask_tool = "sam"
    studio.dropped_mask_paths = ["/tmp/ext.png"]
    studio.clear_all_masks()
    assert studio.mask_presets == {"circle": False, "rim": False, "operator": False}
    assert studio.mask_tool == "paint"
    assert not studio.has_any_mask()
    assert not studio.frame_add and not studio.frame_erase and not studio.sam_single and not studio.dropped_mask_paths

    # Undo restores presets and masks cleanly.
    undo_stack[-1][0]()
    assert studio.mask_presets == {"circle": True, "rim": True, "operator": True}
    assert studio.has_any_mask()


def test_slam_live_match_preview_renders_mask_overlay_when_enabled(lf):
    import numpy as np
    from lfs_plugins.capture import controller as capture, timeline_panel as tl

    studio = capture.CaptureController()
    studio.source = types.SimpleNamespace(nearest_frame=lambda _lens, _ts: 1)
    studio.timeline_mode = "match"
    studio.frame_count, studio.lens_count = 4, 2
    studio.frame_times = [0.0, 1.0, 2.0, 3.0]
    studio._lens_shape = lambda _lens: (16, 16)
    studio.is_fisheye = True
    studio.mask_presets = {"circle": False, "rim": False, "operator": False}
    studio.snap = {"timestamp": 1.0}
    studio.touch = lambda **_k: None
    studio.palette = lambda: {"error": (0.9, 0.2, 0.2), "warning": (0.9, 0.6, 0.1)}

    paint = lf.Tensor.full([16, 16], 255, dtype="uint8", device="cpu")
    studio.static_paint = [paint, None]
    raw = lf.Tensor.full([16, 16, 3], 100, dtype="uint8", device="cpu")
    studio.match_images = [raw, None]
    studio.match_lens_rev = [1, 0]

    panel = tl.CaptureTimelinePanel()
    # Enabled by default: match preview is tinted with the error/mask color.
    assert studio.visual_opts["show_slam_mask"] is True
    key_on, img_on, _ = panel._well_image(studio, 0)
    assert len(key_on) == 5 and key_on[4] == 1
    px_on = img_on.numpy()[8, 8]
    assert int(px_on[0]) > 140 and int(px_on[1]) < 90

    # Toggling show_slam_mask off bumps match_lens_rev and returns the untinted frame.
    studio.toggle_visual_option("show_slam_mask")
    assert studio.visual_opts["show_slam_mask"] is False
    key_off, img_off, _ = panel._well_image(studio, 0)
    assert key_off == ("match", 2, 0, False)
    assert np.array_equal(img_off.numpy()[8, 8], np.array([100, 100, 100], dtype=np.uint8))


def test_capture_stages_2_and_3_mark_done_when_advancing(lf):
    from lfs_plugins.capture import controller as capture

    studio = capture.CaptureController()
    studio.source = types.SimpleNamespace(select_frames=lambda _r: [0, 1])
    studio.frame_count = 2
    studio.frame_times = [0.0, 1.0]
    studio.status = {1: "done", 2: "ready", 3: "ready", 4: "ready", 5: "locked"}
    studio.stage = 1
    studio.touch = lambda **_k: None

    studio.open_stage(2)
    assert studio.status[2] == "ready"
    assert studio.status[3] == "ready"

    studio.open_stage(3)
    assert studio.status[2] == "done"
    assert studio.status[3] == "ready"

    studio.open_stage(4)
    assert studio.status[2] == "done"
    assert studio.status[3] == "done"


def test_capture_mask_scrub_composites_masks_instantly_on_tiles_and_playback(lf):
    import numpy as np
    from lfs_plugins.capture import controller as capture, timeline_panel as tl

    studio = capture.CaptureController()
    studio.source = types.SimpleNamespace(nearest_frame=lambda _lens, ts: int(round(ts)))
    studio.timeline_mode = "mask"
    studio.stage = 3
    studio.frame_count, studio.lens_count = 4, 1
    studio.frame_times = [0.0, 1.0, 2.0, 3.0]
    studio.duration = 3.0
    studio.range_in, studio.range_out = 0.0, 3.0
    studio.frame = 2
    studio.playhead = 2.0
    studio.displayed = (0, lf.Tensor.full([16, 16, 3], 90, dtype="uint8", device="cpu"), None)
    studio._lens_shape = lambda _lens: (16, 16)
    studio.is_fisheye = False
    studio.mask_presets = {"circle": False, "rim": False, "operator": True}
    studio.mask_show = True
    studio.mask_alpha = 0.55
    studio.touch = lambda **_k: None
    studio.palette = lambda: {"error": (0.9, 0.2, 0.2), "warning": (0.9, 0.6, 0.1)}

    # Frame 2 has a SAM mask, frame 1 has no mask.
    studio.sam_single[(0, 2)] = lf.Tensor.full([16, 16], 255, dtype="uint8", device="cpu")

    tile = lf.Tensor.full([16, 16, 3], 100, dtype="uint8", device="cpu")
    panel = tl.CaptureTimelinePanel()
    panel._drag = ("scrub",)
    panel._scrub_is_dragging = True
    panel._scrub_tile = lambda _s, _lens, _snap: tile

    # Scrubbing onto frame 2 immediately composites the mask onto the filmstrip tile.
    key_f2, img_f2, _ = panel._well_image(studio, 0)
    assert key_f2[0] == "film-scrub" and "mask" in key_f2
    px_f2 = img_f2.numpy()[8, 8]
    assert int(px_f2[0]) > 140 and int(px_f2[1]) < 90
    panel._well_key[0] = key_f2

    # Same frame hits the cache key immediately without re-uploading.
    assert panel._well_image(studio, 0)[1] is None

    # Scrubbing onto frame 1 (no mask) shows the untinted tile immediately.
    studio.frame = 1
    studio.playhead = 1.0
    key_f1, img_f1, _ = panel._well_image(studio, 0)
    assert np.array_equal(img_f1.numpy()[8, 8], np.array([100, 100, 100], dtype=np.uint8))

    # Video transport playback also composites masks onto snapshot frames.
    panel._drag = None
    panel._scrub_is_dragging = False
    panel._playing = True
    panel._transport = object()
    panel._transport_snapshot = types.SimpleNamespace(revision=7, lens_count=1, preview=[tile], timestamp=2.0)
    key_play, img_play, _ = panel._well_image(studio, 0)
    assert key_play[0] == "transport" and "mask" in key_play
    px_play = img_play.numpy()[8, 8]
    assert int(px_play[0]) > 140 and int(px_play[1]) < 90


def test_sam_superseded_workspace_releases_busy_without_closing_new_request(tmp_path, monkeypatch):
    fake_lf, state = _install_fake_lf([])
    monkeypatch.setitem(sys.modules, "lichtfeld", fake_lf)
    monkeypatch.delitem(sys.modules, "lfs_plugins.capture.masks", raising=False)
    from lfs_plugins.capture.masks import SamBridge

    capture = SamBridge(str(tmp_path / "capture"))
    extractor = SamBridge(str(tmp_path / "extractor"))
    capture.request, capture.phase = 7, "running"
    state["request"] = extractor.request = 8
    extractor.phase = "running"

    capture.close()
    assert state["closed"] == 0
    assert not capture.busy

    capture.request, capture.phase = 7, "running"
    assert not capture.poll()  # No mask result belongs to this bridge.
    assert not capture.busy
    assert extractor.request == 8

    extractor.close()
    assert state["closed"] == 1



def test_extraction_sampling_uses_localized_decimal_text(lf, monkeypatch):
    from lfs_plugins.capture.extraction_settings import numeric_setting

    monkeypatch.setattr(lf.ui, "get_current_language", lambda: "tr")
    assert numeric_setting("fps", "0,5", "FPS") == 0.5
    assert numeric_setting("fps", "0.5", "FPS") == 0.5
    with pytest.raises(ValueError, match="FPS"):
        numeric_setting("fps", "0,5,0", "FPS")
    monkeypatch.setattr(lf.ui, "get_current_language", lambda: "en")
    with pytest.raises(ValueError, match="FPS"):
        numeric_setting("fps", "0,5", "FPS")
