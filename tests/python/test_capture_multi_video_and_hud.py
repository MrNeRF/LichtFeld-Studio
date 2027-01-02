# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and integration tests for multi-video SLAM capture, HUD fixes, and branding."""

from __future__ import annotations

import errno
import importlib
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import CancelledError
from enum import IntEnum
from pathlib import Path
from threading import Event, get_ident
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
LOCALES = ROOT / "src" / "visualizer" / "gui" / "resources" / "locales"


@pytest.fixture
def capture_modules(monkeypatch, tmp_path):
    # Keep test files out of the developer's own recent captures.
    monkeypatch.setenv("LFS_RESOLVED_DATA_DIR", str(tmp_path))
    package = ModuleType("_capture_mv_test")
    package.__path__ = [str(ROOT / "src" / "python" / "lfs_plugins")]
    capture_strings = json.loads((LOCALES / "en.json").read_text(encoding="utf-8"))["capture"]
    export_strings = {
        f"capture.{key}": capture_strings[key]
        for key in ("export_use_folder", "export_destination_exists", "export_redirected_destination",
                    "export_restore_failed", "dataset_saved_training_failed")
    }
    fake_lf = SimpleNamespace(
        has_scene=lambda: False,
        slam=SimpleNamespace(_scene_epoch=lambda: 1, _resolve_rig_calibration=lambda *_: {}),
        ui=SimpleNamespace(
            Panel=object,
            PanelSpace=SimpleNamespace(VIEWPORT_OVERLAY=0),
            request_redraw=lambda: None,
            tr=lambda key: export_strings.get(key, key),
            open_slam_capture_files_dialog=Mock(return_value=[]),
            open_slam_capture_file_dialog=Mock(return_value=""),
            open_video_file_dialog=Mock(return_value=""),
        ),
        capture=SimpleNamespace(OpenCancellation=lambda: SimpleNamespace(cancel=Mock()), CaptureRange=lambda: SimpleNamespace(clip_density=[], is_time_kept=lambda _: True),
                                log_profiles=lambda: [
                                    {"id": "sony-slog3", "name": "Sony S-Log3", "approximate": False},
                                    {"id": "dji-dlog-m", "name": "DJI D-Log M", "approximate": True},
                                ]),
    )
    modules = {
        package.__name__: package,
        f"{package.__name__}.panels": SimpleNamespace(panel_class=lambda _: lambda cls: cls),
        f"{package.__name__}.types": SimpleNamespace(Panel=object),
        "lichtfeld": fake_lf,
    }
    with patch.dict(sys.modules, modules):
        ctrl_mod = importlib.import_module(f"{package.__name__}.capture.controller")
        hud_mod = importlib.import_module(f"{package.__name__}.capture.hud_overlay")
        rail_mod = importlib.import_module(f"{package.__name__}.capture.rail_panel")
        tl_mod = importlib.import_module(f"{package.__name__}.capture.timeline_panel")
        yield SimpleNamespace(
            lf=fake_lf,
            controller=ctrl_mod,
            hud=hud_mod,
            rail=rail_mod,
            timeline=tl_mod,
            legacy=importlib.import_module(f"{package.__name__}.slam_panel"),
        )


def test_close_capture_cancels_native_source_open(capture_modules):
    from concurrent.futures import Future

    ctrl = capture_modules.controller.CaptureController()
    running = Future()
    running.set_running_or_notify_cancel()
    cancellation = Mock()
    ctrl._source_open_cancel = cancellation
    ctrl._jobs["open"] = (running,)
    ctrl.reset()
    cancellation.cancel.assert_called_once_with()
    assert "open" not in ctrl._jobs
    assert ctrl._source_open_cancel is None


@pytest.mark.parametrize(("indices", "full_range", "excluded", "missing"), [
    ([0, 0, 2], True, set(), ["b/take.mov"]),
    ([0, 1, 2], True, set(), []),
    ([0, None, 2], True, set(), []),
    ([0, -1, 2], True, set(), []),
    ([0, 3, 2], True, set(), []),
    ([0, 2], False, set(), []),
    ([0, 2], True, {1}, []),
    ([], True, set(), []),
])
def test_capture_missing_keyframes_use_slam_order(capture_modules, monkeypatch, indices, full_range, excluded, missing):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source_kind = "video"
    ctrl.video_paths = ["b/take.mov", "a/take.mov", "last.mov"]
    ctrl.snap = {"phase": "finished", "source_video_paths": ["a/take.mov", "b/take.mov", "last.mov"]}
    ctrl.capture_range.is_default = lambda _: full_range
    ctrl._excluded_clips = excluded
    ctrl.session = SimpleNamespace(keyframe_samples=lambda: [{"source_video_index": i} for i in indices])
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    monkeypatch.setattr(capture_modules.lf.ui, "tr", lambda key: "Missing {clips}")
    ctrl._on_slam_terminal(ctrl.snap)
    assert ctrl.snap.get("clips_without_keyframes", []) == missing
    assert capture_modules.rail.CaptureRailPanel._missing_clips() == ("Missing take.mov" if missing else "")
    assert ctrl.slam_phase == "done" and ctrl.handoff_phase == "ready"


@pytest.fixture(scope="module")
def numpy_arrays():
    return pytest.importorskip("numpy")


@pytest.mark.parametrize(("layout", "axis"), [("side_by_side", 1), ("top_bottom", 0)])
def test_packed_fisheye_hint_requires_two_illuminated_discs(numpy_arrays, capture_modules, layout, axis):
    np = numpy_arrays
    y, x = np.ogrid[-32:32, -32:32]
    lens = np.zeros((64, 64, 3), dtype=np.uint8)
    lens[x * x + y * y <= 31 * 31] = 128
    has_hint = capture_modules.controller.CaptureController._looks_like_packed_fisheye

    assert has_hint(np.concatenate((lens, lens), axis=axis), layout)
    assert not has_hint(np.concatenate((lens, np.zeros_like(lens)), axis=axis), layout)
    assert not has_hint(np.full((64 * (2 - axis), 64 * (1 + axis), 3), 128, dtype=np.uint8), layout)


@pytest.mark.parametrize("background_extractor", [False, True])
def test_packed_source_opens_and_retries_when_initial_preview_is_unavailable(
    capture_modules, tmp_path, background_extractor,
):
    from concurrent.futures import Future

    ctrl = capture_modules.controller.CaptureController(extracting=background_extractor)
    ui = capture_modules.lf.ui
    ui.get_main_panel_active_tab = lambda: "lfs.capture_rail"
    ui.is_panel_enabled = Mock(return_value=False)
    ui.set_panel_enabled = Mock()
    ui.activate_bottom_dock_tab = Mock()
    ui.set_bottom_dock_collapsed = Mock()
    ctrl.source = object()
    ctrl.close_capture = Mock()
    ctrl._sync_range_fields = Mock()
    ctrl._update_coverage = Mock()
    ctrl._start_background_analysis = Mock()
    ctrl.request_frame_decode = Mock()
    path = tmp_path / "packed.mp4"
    path.touch()
    source = SimpleNamespace(
        kind="video", duration=1, lens_count=2, video_paths=[str(path)],
        metadata=lambda: {"packed_fisheye_layout": "top_bottom", "reverse_packed_lenses": False},
        clips=lambda: [{"path": str(path)}],
        lenses=lambda: [], frame_times=lambda _: [0.0], frame_count=lambda _: 1,
        odometry=lambda: None, read_preview=lambda *_: None,
    )
    capture_modules.lf.capture._open_packed_fisheye = Mock(return_value=source)
    capture_modules.lf.capture.CaptureRange = Mock()
    capture_modules.lf.Tensor = SimpleNamespace(full=Mock())
    job = Future()
    ctrl.pool = Mock()
    ctrl.pool.submit.return_value = job

    ctrl._open_source(str(path), 2 if background_extractor else 1, False, "", "", (), False, packed_layout="top_bottom")
    job.set_result(ctrl.pool.submit.call_args.args[0]())
    assert ctrl._poll_jobs()

    assert ctrl.source is source
    assert ctrl.lens_count == 2
    assert not ctrl.loading
    assert not ctrl.error
    ctrl.request_frame_decode.assert_called_once_with(0)
    if background_extractor:
        ui.set_panel_enabled.assert_any_call(ctrl.timeline_panel_id, True)
        ui.activate_bottom_dock_tab.assert_not_called()
        ui.set_bottom_dock_collapsed.assert_not_called()


def test_packed_layout_change_preserves_cli_output_destination(capture_modules):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source_kind = "video"
    ctrl.clips = [{"path": "packed.mp4"}]
    ctrl.metadata = {"packed_fisheye_candidate": "top_bottom"}
    ctrl._cli_output_path = "dataset"
    ctrl._open_source = Mock()
    ctrl._confirm_source_change = lambda action, **_: action()

    ctrl.change_packed_layout("top_bottom")

    assert ctrl._open_source.call_args.kwargs["packed_layout"] == "top_bottom"
    assert ctrl._open_source.call_args.args[3] == "dataset"


def test_packed_reverse_and_return_require_confirmation_with_calibration(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.source_kind = "video"
    ctrl.clips = [{"path": "packed.mp4"}]
    ctrl.metadata = {"packed_fisheye_layout": "top_bottom", "reverse_packed_lenses": False}
    ctrl.calibration_path = "packed.rig.json"
    ctrl._open_source = Mock()
    dialog = Mock()
    monkeypatch.setattr(capture_modules.lf.ui, "confirm_dialog", dialog, raising=False)

    ctrl.change_packed_layout("top_bottom", reverse=True)
    _, message, buttons, respond = dialog.call_args.args
    assert message == "capture.packed_change_warning"
    respond(buttons[1])
    ctrl._open_source.assert_not_called()
    assert ctrl.calibration_path == "packed.rig.json"

    ctrl.change_packed_layout("top_bottom", reverse=True)
    _, _, buttons, respond = dialog.call_args.args
    respond(buttons[0])
    assert ctrl._open_source.call_args.kwargs == {"packed_layout": "top_bottom", "reverse_packed_lenses": True}

    ctrl.change_packed_layout("")
    _, _, buttons, respond = dialog.call_args.args
    respond(buttons[0])
    assert ctrl._open_source.call_args.kwargs == {"packed_layout": "", "reverse_packed_lenses": False}


@pytest.mark.parametrize(("metadata", "error_key"), [
    ({"packed_fisheye_layout": "top_bottom"}, "capture.packed_append_blocked"),
    ({"equirectangular_tracking": True}, "capture.err_panorama_source"),
])
def test_single_video_layout_drop_does_not_replace_source(capture_modules, metadata, error_key, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = source = object()
    ctrl.source_kind = "video"
    ctrl.metadata = metadata
    ctrl._open_source = Mock()

    ctrl.open("another.mp4", append_videos=True)

    ctrl._open_source.assert_not_called()
    assert ctrl.source is source
    assert ctrl.error == error_key

    # Non-video drops (e.g., MCAP) must fall through to normal source replacement with the usual confirmation.
    ctrl.error = ""
    ctrl._confirm_source_change = lambda action, **_: action()
    ctrl._probe_source_folder = lambda fn, paths, cb: cb(fn(paths))
    monkeypatch.setattr(capture_modules.lf.slam, "classify_capture_drop", Mock(return_value={
        "videos": [], "mcap": ["scan.mcap"], "image_sequences": [],
        "calibration": "", "masks": [], "is_clean_slam_drop": True,
    }), raising=False)
    ctrl.open("scan.mcap", append_videos=True)
    ctrl._open_source.assert_called_once()
    assert ctrl.error == ""


def test_packed_layout_no_op_preserves_swap_and_normalizes_flat_reverse(capture_modules):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source_kind = "video"
    ctrl.clips = [{"path": "packed.mp4"}]
    ctrl.metadata = {"packed_fisheye_layout": "top_bottom", "reverse_packed_lenses": True}
    ctrl._open_source = Mock()
    ctrl._confirm_source_change = Mock()

    ctrl.change_packed_layout("top_bottom", reverse=True)
    ctrl._confirm_source_change.assert_not_called()

    ctrl.metadata = {"packed_fisheye_layout": "", "packed_fisheye_candidate": "top_bottom", "reverse_packed_lenses": False}
    ctrl.change_packed_layout("", reverse=True)
    ctrl._confirm_source_change.assert_not_called()


def test_untagged_panorama_layout_is_explicit_and_reversible(capture_modules):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source_kind = "video"
    ctrl.clips = [{"path": "panorama.mp4"}]
    ctrl.metadata = {"packed_fisheye_candidate": "side_by_side"}
    ctrl._open_source = Mock()
    ctrl._confirm_source_change = lambda action, **_: action()

    ctrl.change_packed_layout("equirectangular")
    assert ctrl._open_source.call_args.kwargs["packed_layout"] == "equirectangular"

    ctrl.metadata = {"assume_equirectangular": True}
    ctrl.change_packed_layout("")
    assert ctrl._open_source.call_args.kwargs["packed_layout"] == ""

    ctrl.metadata = {"packed_fisheye_candidate": "top_bottom"}
    ctrl._open_source.reset_mock()
    ctrl.change_packed_layout("equirectangular")
    ctrl._open_source.assert_not_called()


def test_packed_fisheye_calibration_is_not_resolved_as_multiple_video_files(capture_modules):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = Mock()
    ctrl.capture_path = "packed.mp4"
    ctrl.calibration_path = "packed.rig.json"
    ctrl.lens_count = 2
    ctrl.metadata = {"packed_fisheye_layout": "top_bottom"}
    resolve = Mock(side_effect=ValueError("Rig cameras do not match the video inputs"))
    capture_modules.lf.slam._resolve_rig_calibration = resolve

    ctrl._refresh_calibration()

    resolve.assert_not_called()
    ctrl.source._validate_packed_calibration.assert_called_once_with("packed.rig.json")
    assert ctrl.calibration_error == ""


def test_submap_indicator_is_only_for_pre_start_multi_video_tracking(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    resolve = Mock(return_value=2)
    monkeypatch.setattr(capture_modules.lf.slam, "_capture_submap_workers", resolve, raising=False)
    workers = capture_modules.rail.CaptureRailPanel._submap_workers
    ctrl.stage = 4
    ctrl.source_kind = "video"
    ctrl.video_paths = ["a.mov"]
    assert workers() == 0
    ctrl.video_paths.append("b.mov")
    assert workers() == 2
    resolve.assert_called_once_with(2, ctrl.duration, ctrl.capture_range)
    ctrl.slam_phase = "running"
    assert workers() == 0
    ctrl.slam_phase = "stopped"
    resolve.return_value = 1
    assert workers() == 1
    ctrl.calibration_info = {"cameras": [{}, {}]}
    assert workers() == 0
    ctrl.calibration_info = {}
    ctrl.lens_count = 2
    assert workers() == 0


def test_capture_locks_preparation_and_sends_one_stop_while_slam_is_active(capture_modules):
    from concurrent.futures import Future

    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.stage = 4
    ctrl.slam_phase = "starting"
    ctrl.session = Mock()
    ctrl.pool = Mock()
    ctrl.pool.submit.return_value = Future()
    ctrl.status.update({1: "done", 2: "done", 3: "done"})

    for stage in (1, 2, 3):
        assert ctrl.capture_stage_locked(stage)
        ctrl.open_stage(stage)
        assert ctrl.stage == 4

    ctrl.pause_slam()
    ctrl.session.pause.assert_not_called()
    ctrl.stop_slam()
    ctrl.stop_slam()
    ctrl.pool.submit.assert_called_once_with(ctrl.session.stop)
    assert not ctrl.can_pause_slam()
    assert not ctrl.can_stop_slam()
    ctrl.slam_phase = "stopped"
    assert not ctrl.can_start_slam()

    ctrl.slam_stop_future.set_result(None)
    assert ctrl._poll_slam_stop()
    assert not ctrl.capture_stage_locked(2)
    assert ctrl.can_start_slam()


@pytest.mark.parametrize(("phase", "retry"), [("starting", True), ("running", False)])
def test_capture_retry_after_slam_error(capture_modules, phase, retry):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.calibration_path = "rig.json"
    ctrl.slam_phase = phase
    ctrl.stage = 4
    ctrl._sync_timeline_dock = Mock()
    capture_range = ctrl.capture_range

    ctrl._on_slam_terminal({"phase": "error", "error": "Source could not be decoded"})

    assert ctrl.can_start_slam() is retry
    assert ctrl.status[4] == ("ready" if retry else "error")
    assert ctrl.capture_range is capture_range
    assert ctrl.calibration_path == "rig.json"
    assert ctrl.error == "Source could not be decoded"
    if retry:
        assert ctrl.timeline_mode == "range"


@pytest.mark.parametrize("scene_state", ["owned", "empty", "mixed", "replaced", "saved", "start_failure", "cleanup_failure"])
def test_capture_restarts_after_stop_with_current_range_and_masks(capture_modules, scene_state):
    ctrl = capture_modules.controller.CaptureController()
    lf = capture_modules.lf
    ctrl.source = object()
    ctrl.capture_path = "sample.mp4"
    ctrl.status.update({2: "done", 3: "done"})
    ctrl.stage = 4
    ctrl.slam_phase = "running"
    ctrl.timeline_mode = "match"
    ctrl.camera.mode = "chase"
    ctrl.session = previous_session = Mock()
    ctrl.publisher = Mock(name="previous_publisher")
    ctrl.publisher.name = "SLAM map"
    ctrl.publisher.render_cache_stats.return_value = {"root_uuid": "owned"}
    root = SimpleNamespace(id=1, name="SLAM map", uuid="owned", parent_id=-1, children=[2])
    camera = SimpleNamespace(id=2, name="Camera", children=[])
    if scene_state == "replaced":
        root.uuid = "replacement"
    nodes = [] if scene_state == "empty" else [root, camera]
    if scene_state == "mixed":
        nodes.append(SimpleNamespace(id=3, name="Other project data", children=[]))
    scene = SimpleNamespace(
        get_nodes=lambda: nodes,
        get_node=lambda name: next((node for node in nodes if node.name == name), None),
        remove_node=Mock(side_effect=lambda _: nodes.clear()),
    )
    lf.has_scene = lambda: bool(nodes)
    lf.get_scene = lambda: scene
    lf.project_has_path = lambda: scene_state == "saved"
    lf.slam.Session = Mock()
    next_session = lf.slam.Session.return_value
    lf.slam.ScenePublisher = Mock()
    ctrl._sync_timeline_dock = Mock()

    ctrl._on_slam_terminal({"phase": "stopped", "message": "Stopped"})

    assert ctrl.can_start_slam()
    assert ctrl.timeline_mode == "range"
    assert ctrl.camera.mode == "idle"
    assert ctrl.error == ""
    ctrl.open_stage(2)
    assert ctrl.stage == 2
    new_range = lf.capture.CaptureRange()
    ctrl.capture_range = new_range
    new_masks = object()
    ctrl.build_mask_spec = Mock(return_value=new_masks)
    if scene_state == "start_failure":
        next_session.start.side_effect = [RuntimeError("Could not start"), None]
    if scene_state == "cleanup_failure":
        from concurrent.futures import Future

        ctrl.pool = Mock()
        ctrl.pool.submit.return_value = Future()
        scene.remove_node.side_effect = RuntimeError("Could not remove map")

    ctrl.start_slam()
    if scene_state in ("start_failure", "cleanup_failure"):
        assert ctrl.session is previous_session
        assert ctrl.slam_phase == "stopped"
        assert ctrl.error == "capture.err_slam_start_failed"
        assert scene.get_node(root.name) is root
        if scene_state == "start_failure":
            scene.remove_node.assert_not_called()
        else:
            ctrl.pool.submit.assert_called_once_with(next_session.stop)
            assert not ctrl.can_start_slam()
            ctrl.slam_stop_future.set_result(None)
            assert ctrl._poll_slam_stop()
        assert ctrl.can_start_slam()
        next_session.start.reset_mock()
        scene.remove_node.reset_mock(side_effect=True)
        scene.remove_node.side_effect = lambda _: nodes.clear()
        ctrl.start_slam()

    if scene_state in ("mixed", "replaced", "saved"):
        assert ctrl.session is previous_session
        scene.remove_node.assert_not_called()
        next_session.start.assert_not_called()
        assert ctrl.error == "capture.err_slam_prepared_project_open"
    else:
        assert ctrl.session is next_session
        assert ctrl.slam_phase == "starting"
        assert ctrl.timeline_mode == "match"
        next_session.start.assert_called_once()
        assert next_session.start.call_args.kwargs["capture_range"] is new_range
        assert next_session.start.call_args.kwargs["capture_masks"] is new_masks
        if scene_state != "empty":
            scene.remove_node.assert_called_once_with("SLAM map")
        else:
            scene.remove_node.assert_not_called()


def test_capture_pause_uses_live_session_state(capture_modules):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.slam_phase = "running"
    ctrl.session = Mock()
    ctrl.session.snapshot.side_effect = [
        {"running": True, "paused": False},
        {"running": True, "paused": True},
    ]
    ctrl.pause_slam()
    ctrl.pause_slam()
    assert [call.args for call in ctrl.session.pause.call_args_list] == [(True,), (False,)]

    ctrl.slam_phase = "finishing"
    ctrl.pause_slam()
    assert ctrl.session.pause.call_count == 2


def test_capture_source_prompts_before_preparation_in_an_occupied_project(capture_modules, monkeypatch):
    lf = capture_modules.lf
    monkeypatch.setattr(lf, "has_scene", lambda: True)
    dialog = Mock()
    monkeypatch.setattr(lf.ui, "confirm_dialog", dialog, raising=False)
    ctrl = capture_modules.controller.CaptureController()
    ctrl._open_source = Mock()
    project_switch = Mock()
    package = capture_modules.controller.__package__.rsplit(".", 1)[0]
    monkeypatch.setitem(sys.modules, f"{package}.file_menu",
                        SimpleNamespace(new_project_with_confirmation=project_switch))

    ctrl.open("source.insv", auto_start=True)

    ctrl._open_source.assert_not_called()
    _, message, buttons, confirm = dialog.call_args.args
    assert message == "capture.capture_requires_new_project"
    assert buttons == ["menu.file.new_project", "common.cancel"]
    confirm("common.cancel")
    project_switch.assert_not_called()
    confirm("menu.file.new_project")
    project_switch.assert_called_once()
    ctrl._open_source.assert_not_called()

    monkeypatch.setattr(lf, "has_scene", lambda: False)
    ctrl.open("source.insv", auto_start=True)
    ctrl._open_source.assert_called_once()


def test_extract_video_frames_can_prepare_an_occupied_project(capture_modules, monkeypatch):
    lf = capture_modules.lf
    monkeypatch.setattr(lf, "has_scene", lambda: True)
    dialog = Mock()
    monkeypatch.setattr(lf.ui, "confirm_dialog", dialog, raising=False)
    ctrl = capture_modules.controller.CaptureController()
    ctrl._open_source = Mock()

    ctrl.open("source.mp4", initial_stage=2)

    dialog.assert_not_called()
    ctrl._open_source.assert_called_once()


def test_capture_and_extraction_keep_independent_sessions(capture_modules, monkeypatch):
    controllers = capture_modules.controller
    package = importlib.import_module(controllers.__package__)
    ui = capture_modules.lf.ui
    activate_tab = Mock()
    activate_dock = Mock()
    monkeypatch.setattr(ui, "set_panel_enabled", Mock(), raising=False)
    monkeypatch.setattr(ui, "set_bottom_dock_collapsed", Mock(), raising=False)
    monkeypatch.setattr(ui, "set_main_panel_active_tab", activate_tab, raising=False)
    monkeypatch.setattr(ui, "activate_bottom_dock_tab", activate_dock, raising=False)

    capture = controllers.get()
    capture.source = original = object()
    capture.capture_path = "tracking.insv"
    capture.slam_phase = "running"
    capture.stage = 4

    assert package.open_for_extraction()
    extractor = controllers.get_extractor()
    assert extractor is not capture
    assert capture_modules.rail.CaptureRailPanel._controller() is capture
    assert capture_modules.rail.FrameExtractorRailPanel._controller() is extractor
    assert capture_modules.timeline.FrameExtractorTimelinePanel._controller() is extractor
    assert extractor.source is None
    activate_tab.assert_called_with("lfs.frame_extractor_rail")
    activate_dock.assert_not_called()
    extractor.source = clip = object()
    extractor.capture_path = "extract.mov"
    extractor.status[2] = "ready"
    extractor.open_stage(2)
    extractor.open_stage(3)
    assert extractor.stage == 2
    extractor.open_stage(controllers.OUTPUT)
    assert extractor.status[2] == "done"
    assert extractor.status[3] != "done"

    extractor.extraction.future = object()
    assert package.open_capture()
    activate_tab.assert_called_with("lfs.capture_rail")
    activate_dock.assert_called_with("lfs.capture_timeline")
    assert capture.source is original and capture.stage == 4 and capture.slam_phase == "running"
    assert not package.open_for_extraction("different.mov")
    assert package.open_for_extraction()
    assert extractor.source is clip and extractor.stage == controllers.OUTPUT


def test_extraction_video_drop_enters_range(capture_modules, monkeypatch):
    controllers = capture_modules.controller
    package = importlib.import_module(controllers.__package__)
    extractor = controllers.get_extractor()
    monkeypatch.setattr(extractor, "open", Mock())

    assert package.open_capture("clip.osv", append_videos=True, extraction=True)

    assert extractor.open.call_args.kwargs["initial_stage"] == 2
    assert extractor.open.call_args.kwargs["append_videos"] is True


def test_extraction_progress_preserves_completed_clip_fraction(capture_modules):
    extraction = capture_modules.controller.get_extractor().extraction
    extraction.control = SimpleNamespace(progress=1.0)
    extraction.control.reset_progress = lambda: setattr(extraction.control, "progress", 0.0)
    extraction.total = 3

    assert extraction.progress_fraction() == pytest.approx(1 / 3)
    extraction.finish_clip_progress()
    assert extraction.progress_fraction() == pytest.approx(1 / 3)
    extraction.control.progress = 0.5
    assert extraction.progress_fraction() == pytest.approx(0.5)


def test_extraction_keeps_trim_without_inheriting_tracking_density(capture_modules):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = Mock()
    ctrl.source_kind, ctrl.lens_count = "video", 1
    ctrl.clips = [dict(start_frame=0, frame_count=4)]
    ctrl.frame_count, ctrl.frame_times = 4, [0, 1, 2, 3]
    capture_modules.lf.capture.CaptureDensityMode = SimpleNamespace(ALL=0, EVERY_NTH=1, BY_DISTANCE=2, FPS=3)
    ctrl.capture_range = SimpleNamespace(clip_density=[(0, 1)], in_time=1, out_time=3, excluded_spans=[])
    ctrl.source.frame_count.return_value = ctrl.frame_count
    ctrl.source.select_frames.side_effect = lambda r: list(range(r.in_time, r.out_time + 1, 2 if r.clip_density else 1))
    ctrl.extraction.enabled = True
    assert ctrl.active_density == "all" and ctrl.kept_indices() == [1, 2, 3]
    ctrl.extraction.enabled = False
    assert ctrl.active_density == "every2" and ctrl.kept_indices() == [1, 3]


def test_extraction_snaps_exclusions_and_last_frame_to_local_timestamps(capture_modules):
    extraction = importlib.import_module(capture_modules.controller.__package__ + ".extraction")
    clip = dict(start_frame=2, frame_count=5, start_time=2.0, duration=2.0)
    times = [0, 1, 2, 2.25, 2.5, 3.25, 3.5]
    spans = [SimpleNamespace(start=0, end=2.25), SimpleNamespace(start=3.25, end=3.5)]
    selection = SimpleNamespace(is_time_kept=lambda t: not 2.25 <= t <= 3.25)
    assert extraction.clip_segments(clip, times, selection, spans, False) == [(0, .25, -1), (1.5, 2.0, -1)]
    assert extraction.clip_segments(clip, times, selection, spans, True, True) == [(0, .125, 0), (1.375, -1.0, 1.5)]


@pytest.mark.parametrize("case_only", [
    False,
    pytest.param(True, marks=pytest.mark.skipif(sys.platform != "win32", reason="Windows path equality")),
])
@pytest.mark.parametrize("panoramic", [False, True])
def test_extraction_per_clip_settings_follow_paths_and_reject_shared_output(
        capture_modules, monkeypatch, tmp_path, case_only, panoramic):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source_kind = "video"
    ctrl.lens_count = 1
    ctrl.stage = capture_modules.controller.OUTPUT
    ctrl.extraction.enabled = True
    ctrl.clips = [dict(path=str(tmp_path / name), start_frame=i, frame_count=1, start_time=i, duration=1)
                  for i, name in enumerate(("a.mp4", "b.mp4"))]
    ctrl.frame_times = [0, 1]
    ctrl.duration = 2
    a, b = [ctrl.extraction.settings(ctrl, i) for i in range(2)]
    a.update(mode="interval", interval="3")
    ctrl.source = object()
    ctrl.input_color = "original"
    ctrl.clip_input_colors = {a["video"]: "builtin:sony-slog3"}
    ctrl.metadata = {"equirectangular_tracking": panoramic}
    assert a["output"] != b["output"] and b["mode"] == "fps"
    ctrl.clips.reverse()
    assert ctrl.extraction.settings(ctrl, 1)["interval"] == "3"
    shared = Path(a["output"])
    b["output"] = str(shared.with_name(shared.name.upper())) if case_only else str(shared)
    ctrl._copy_capture_range = lambda **_: SimpleNamespace(
        kept_segments=lambda _: [SimpleNamespace(start=0, end=2)], is_time_kept=lambda _: True)
    api = capture_modules.lf.capture
    writer = Mock()
    prepare = Mock(return_value=writer)
    monkeypatch.setattr(api, "_prepare_clip", prepare, raising=False)
    monkeypatch.setattr(api, "FrameExtractionControl", lambda: SimpleNamespace(cancelled=False), raising=False)
    monkeypatch.setattr(api, "_extraction_progress", Mock(), raising=False)
    ctrl.extraction.start(ctrl, batch=True)
    ctrl.extraction.future.result(timeout=5)
    assert ctrl.extraction.poll(ctrl)
    assert "destination_overlap" in ctrl.error
    writer.assert_not_called()
    assert {call.args[0]["video"]: call.args[0]["color_transform"] for call in prepare.call_args_list} == {
        a["video"]: "hdr_to_sdr" if panoramic else "builtin:sony-slog3",
        b["video"]: "hdr_to_sdr" if panoramic else "original",
    }
    assert not list(tmp_path.iterdir())

    ctrl.extraction.select_clip(ctrl, 0)
    ctrl.active_clip_index = lambda: 1
    assert ctrl.extraction.output_settings(ctrl) is b
    custom = str(tmp_path / "custom")
    ctrl.extraction.set_destination(b, custom)
    ctrl.extraction.set_output_root(ctrl, str(tmp_path / "default"))
    assert b["output"] == custom
    assert Path(a["output"]).parent == tmp_path / "default"


def test_extraction_conflict_does_not_write_any_batch_output(capture_modules, monkeypatch, tmp_path):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.source_kind, ctrl.lens_count = "video", 1
    ctrl.stage = capture_modules.controller.OUTPUT
    ex = ctrl.extraction
    ex.enabled = True
    ctrl.clips = [dict(path=str(tmp_path / name), start_frame=i, frame_count=1, start_time=i, duration=1)
                  for i, name in enumerate(("a.mp4", "b.mp4"))]
    ctrl.frame_times = [0, 1]
    ctrl.duration = 2
    ctrl._copy_capture_range = lambda **_: SimpleNamespace(
        kept_segments=lambda _: [SimpleNamespace(start=0, end=2)], is_time_kept=lambda _: True)
    a, b = [ex.settings(ctrl, i) for i in range(2)]
    occupied = tmp_path / "b_frames"
    occupied.mkdir()
    original = occupied / "frame_00000.png"
    original.write_bytes(b"existing")
    unrelated = occupied / "reference.png"
    unrelated.write_bytes(b"unrelated")
    (tmp_path / "b_frames_2").mkdir()
    api = capture_modules.lf.capture
    writer = Mock(return_value=(1, "", None))
    monkeypatch.setattr(api, "_prepare_clip", lambda *_: writer, raising=False)
    monkeypatch.setattr(api, "FrameExtractionControl", lambda: SimpleNamespace(
        cancelled=False, reset_progress=Mock()), raising=False)
    monkeypatch.setattr(api, "_extraction_progress", Mock(), raising=False)
    ex.start(ctrl, batch=True)
    ex.future.result(timeout=5)
    assert ex.poll(ctrl)
    writer.assert_not_called()
    assert not Path(a["output"]).exists() and original.read_bytes() == b"existing"
    assert b["output"] == str(occupied)
    assert ex.proposals == {b["video"]: str(tmp_path / "b_frames_3")}
    ex.accept_outputs(ctrl)
    assert b["output"] == str(tmp_path / "b_frames_3")
    assert not Path(b["output"]).exists()
    assert unrelated.read_bytes() == b"unrelated"

    ex.set_destination(b, str(Path(a["output"]) / "nested"))
    ex.start(ctrl, batch=True)
    ex.future.result(timeout=5)
    assert ex.poll(ctrl)
    overlap = ex.results[b["video"]]
    assert overlap.error
    ctrl.capture_range = ctrl._copy_capture_range()
    ex.range_changed(ctrl)
    assert ex.results[b["video"]] is overlap
    writer.assert_not_called()
    assert not Path(a["output"]).exists()

    ex.set_destination(b, str(tmp_path / "unreadable"))
    Path(b["output"]).mkdir()
    writer.reset_mock()
    monkeypatch.setattr(capture_modules.lf.ui, "tr", lambda key: (
        "Export failed: {error}" if key == "capture.err_export_failed" else key))

    def prepare(opts, _segments):
        if opts["video"] == a["video"]:
            raise ValueError("video_extractor.naming_error_pattern")
        return writer

    original_iterdir = type(capture_modules.controller.Path(tmp_path)).iterdir

    def iterdir(path):
        if path.name == "unreadable":
            raise PermissionError("test destination cannot be listed")
        return original_iterdir(path)

    monkeypatch.setattr(type(capture_modules.controller.Path(tmp_path)), "iterdir", iterdir)
    monkeypatch.setattr(api, "_prepare_clip", prepare)
    ex.keep_going = True
    ex.start(ctrl, batch=True)
    ex.future.result(timeout=5)
    assert ex.poll(ctrl)
    assert "naming_error" in ex.results[a["video"]].error
    assert "test destination cannot be listed" in ex.results[b["video"]].error
    assert ex.retry_paths == {a["video"], b["video"]}
    writer.assert_not_called()

    # With one invalid job and one occupied destination, both remain pending.
    ex.set_destination(b, str(occupied))
    ex.retry_paths.clear()
    ex.start(ctrl, batch=True)
    ex.future.result(timeout=5)
    assert ex.poll(ctrl)
    assert ex.proposals.keys() == {b["video"]}
    assert ex.retry_paths == {a["video"], b["video"]}
    error = ctrl.error
    assert "naming_error" in error
    ex.accept_outputs(ctrl)
    assert ctrl.error == error and ex.can_retry(ctrl)
    writer.assert_not_called()
    monkeypatch.setattr(api, "_prepare_clip", lambda *_: writer)
    ex.start(ctrl, retry=True)
    ex.future.result(timeout=5)
    assert ex.poll(ctrl)
    assert writer.call_count == 2 and not ex.can_retry(ctrl)
    assert original.read_bytes() == b"existing"


def test_new_project_resets_capture_without_interrupting_extraction(capture_modules, monkeypatch):
    controllers = capture_modules.controller
    package = importlib.import_module(controllers.__package__)
    capture, extractor = controllers.get(), controllers.get_extractor()
    monkeypatch.setattr(capture, "stop_slam", Mock())
    monkeypatch.setattr(capture, "close_capture", Mock())
    monkeypatch.setattr(extractor, "close_capture", Mock())
    extractor.source = object()
    future = extractor.extraction.future = object()

    package.reset_for_new_project()

    capture.stop_slam.assert_called_once_with()
    capture.close_capture.assert_called_once_with()
    extractor.close_capture.assert_not_called()
    assert extractor.extraction.future is future


def test_extraction_apply_all_keeps_destinations_and_clip_local_edits(capture_modules, tmp_path):
    ctrl = capture_modules.controller.CaptureController(extracting=True)
    ctrl.source = object()
    ctrl.source_kind, ctrl.lens_count = "video", 1
    ctrl.stage = capture_modules.controller.OUTPUT
    a, b, rig = (str(tmp_path / name) for name in ("a.mov", "b.mp4", "rig.insv"))
    ctrl.capture_path, ctrl.video_paths = a, [a, b]
    ctrl.clips = [dict(path=a, start_frame=0, frame_count=2),
                  dict(path=b, start_frame=2, frame_count=2)]
    ctrl._clip_trims[1] = (2, 3)
    ex = ctrl.extraction
    ex.queue_videos(ctrl, [rig])
    first, second = [ex.settings(ctrl, i) for i in range(2)]
    rig_opts = ex.settings_for_path(rig)
    first.update(fps="5", format="jpg", quality="85", sharp=True, threshold="19",
                 rotation="90", manual=True, x="0.2", seed="7")
    second.update(fps="2", manual=True, x="0.7", seed="3")
    roots = [opts["output"] for opts in (first, second, rig_opts)]

    ex.apply_to_all(ctrl)

    assert second["fps"] == "5" and second["format"] == "jpg" and second["quality"] == "85"
    assert second["sharp"] and second["threshold"] == "19" and second["rotation"] == "0"
    assert not rig_opts["sharp"]
    assert (second["manual"], second["x"], second["seed"]) == (True, "0.7", "3")
    assert rig_opts["format"] == "jpg" and rig_opts["quality"] == "85" and rig_opts["fps"] == "1"
    assert [opts["output"] for opts in (first, second, rig_opts)] == roots
    assert ctrl._clip_trims == {1: (2, 3)}

    ex.select_queued(ctrl, rig)
    assert ex.output_settings(ctrl) is rig_opts
    assert ex.settings(ctrl) is first
    ex.select_queued(ctrl, "")
    assert ex.output_settings(ctrl) is first


def test_extraction_mask_opt_out_survives_reopening_mask_stage(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController(extracting=True)
    ctrl.source = object()
    ctrl.source_kind, ctrl.lens_count = "video", 2
    ctrl.stage = 2
    ctrl.status[3] = "ready"
    monkeypatch.setattr(ctrl, "mask_review_frame", lambda *_: None)
    export = capture_modules.controller.OUTPUT

    ctrl.open_stage(export)
    assert ctrl.extraction.exports_masks(ctrl)
    ctrl.open_stage(3)
    assert ctrl.extraction.pre_mask is True
    ctrl.extraction.set_pre_mask(ctrl, False)
    ctrl.open_stage(export)
    ctrl.open_stage(3)

    assert ctrl.stage == 3
    assert ctrl.extraction.pre_mask is False

    lf = capture_modules.lf
    monkeypatch.setattr(lf, "undo", SimpleNamespace(_discard_scope=Mock()), raising=False)
    monkeypatch.setattr(lf, "get_scene", lambda: None, raising=False)
    monkeypatch.setattr(lf.ui, "set_panel_enabled", Mock(), raising=False)
    ctrl.close_capture(keep_options=True)
    assert ctrl.extraction.pre_mask is False
    ctrl.close_capture()
    assert ctrl.extraction.pre_mask is True


def test_extraction_shortcuts_follow_active_rail_when_timeline_is_hidden(capture_modules):
    lf = capture_modules.lf
    capture = capture_modules.controller.CaptureController()
    extractor = capture_modules.controller.CaptureController(extracting=True)
    lf.ui.get_main_panel_active_tab = lambda: extractor.rail_panel_id
    lf.ui.get_bottom_dock_active_tab = lambda: ""
    lf.ui.Key = IntEnum("Key", {"I": 73, "O": 79})
    lf.keymap = SimpleNamespace(is_capturing=lambda: False, ToolMode=SimpleNamespace(CAPTURE=1),
                                get_action_for_key=lambda *_: 0, Action=SimpleNamespace(NONE=0))
    for controller in (capture, extractor):
        controller.capture_path = "clip.mp4"
        controller.source = object()
        controller.stage = 2
        controller.slam_phase = "ready"
        controller.set_range_edge_at_playhead = Mock()

    assert not capture.on_global_key(73, 73, 0, False)
    assert extractor.on_global_key(73, 73, 0, False)
    capture.set_range_edge_at_playhead.assert_not_called()
    extractor.set_range_edge_at_playhead.assert_called_once_with("in")


@pytest.mark.parametrize("scenario", ["stop", "invalid_naming", "invalid_owner", "failed_owner_open", "partial_failure"])
def test_extraction_mixed_batch_uses_independent_sources_and_keeps_stop_status(
    capture_modules, monkeypatch, tmp_path, scenario,
):
    ctrl = capture_modules.controller.CaptureController(extracting=True)
    ctrl.source = object()
    ctrl.source_kind, ctrl.lens_count = "video", 1
    ctrl.stage = capture_modules.controller.OUTPUT
    ordinary = str(tmp_path / "clip.mov")
    rig = str(tmp_path / "clip.insv")
    ctrl.clips = [dict(path=ordinary, start_frame=0, frame_count=1, start_time=0, duration=1)]
    ctrl.capture_path, ctrl.video_paths = ordinary, [ordinary]
    ctrl.frame_times, ctrl.duration = [0], 1
    ctrl._copy_capture_range = lambda **_: SimpleNamespace(
        kept_segments=lambda _: [SimpleNamespace(start=0, end=1)], is_time_kept=lambda _: True)

    api = capture_modules.lf.capture
    control = SimpleNamespace(cancelled=False, reset_progress=Mock())
    writer = Mock(return_value=(1, "", None))
    selection = Mock()
    rig_source = SimpleNamespace(video_paths=[rig], kind="video", lens_count=2, duration=2, clips=lambda: [])

    def export_frames(rng, output, fmt, quality, job_control, *, require_complete):
        assert rng is selection and require_complete
        assert Path(output).parent == tmp_path / "outputs"
        assert job_control is control
        if scenario == "partial_failure" and rig_source.export_frames.call_count == 1:
            Path(output).mkdir(parents=True)
            (Path(output) / "partial.png").write_bytes(b"partial")
            error = RuntimeError("decoder failed after one frame")
            error.written_frames = 1
            raise error
        control.cancelled = scenario == "stop"
        return {"written_frames": 2}

    rig_source.export_frames = Mock(side_effect=export_frames)
    monkeypatch.setattr(api, "open", Mock(return_value=rig_source), raising=False)
    monkeypatch.setattr(api, "CaptureRange", lambda: selection)
    monkeypatch.setattr(api, "_prepare_clip", lambda *_: writer, raising=False)
    monkeypatch.setattr(api, "FrameExtractionControl", lambda: control, raising=False)
    monkeypatch.setattr(api, "_extraction_progress", Mock(), raising=False)

    ex = ctrl.extraction
    ex.queue_videos(ctrl, [ordinary, rig, rig])
    assert ex.queued == [rig]
    ex.set_output_root(ctrl, str(tmp_path / "outputs"))
    assert Path(ex.settings(ctrl)["output"]).name == "clip_frames"
    assert Path(ex.settings_for_path(rig)["output"]).name == "clip_frames_2"
    assert not list(tmp_path.iterdir())

    if scenario == "invalid_naming":
        rig_source.lens_count = 1

        def prepare(opts, _segments):
            if opts["video"] == rig:
                raise ValueError("video_extractor.naming_error_placeholder")
            return writer

        monkeypatch.setattr(api, "_prepare_clip", prepare)
        ex.keep_going = False
        ex.start(ctrl, batch=True)
        ex.future.result(timeout=5)
        assert ex.poll(ctrl)
        writer.assert_not_called()
        assert not list(tmp_path.iterdir())
        assert ex.results[rig].error == "video_extractor.naming_error_placeholder"
        return

    alias = str(tmp_path / "lens2.insv")
    rig_source.video_paths.append(alias)
    ex.settings_for_path(rig).update(mask=True, model=str(tmp_path / "missing-model.pt"))
    ex.queue_videos(ctrl, [alias])
    if scenario in ("invalid_owner", "failed_owner_open"):
        ex.settings_for_path(rig).update(format="jpg", quality="invalid" if scenario == "invalid_owner" else "95")
        if scenario == "failed_owner_open":
            api.open.side_effect = [OSError("temporary read error"), rig_source, rig_source]
        ex.start(ctrl, batch=True)
        ex.future.result(timeout=5)
        assert ex.poll(ctrl)
        assert ex.results[rig].error
        assert ex.results[alias].included_in == rig
        assert ex.retry_paths == {rig}
        rig_source.export_frames.assert_not_called()
        assert not Path(ex.settings_for_path(alias)["output"]).exists()
        retry_path = rig
        if scenario == "failed_owner_open":
            ex.remove_queued(ctrl, rig)
            assert alias not in ex.results
            assert ex.retry_paths == {alias} and ex.can_retry(ctrl)
            retry_path = alias
        else:
            ex.settings_for_path(rig)["quality"] = "95"
        ex.start(ctrl, batch=True, retry=True)
        ex.future.result(timeout=5)
        assert ex.poll(ctrl)
        assert not ex.can_retry(ctrl)
        rig_source.export_frames.assert_called_once()
        assert rig_source.export_frames.call_args.args[1] == ex.settings_for_path(retry_path)["output"]
        if retry_path == rig:
            assert ex.results[alias].included_in == rig
        else:
            assert ex.results[alias].count == 2 and not ex.results[alias].included_in
        return

    occupied = Path(ex.settings_for_path(alias)["output"])
    occupied.mkdir(parents=True)
    old_frame = occupied / "previous.png"
    old_frame.write_bytes(b"previous")

    ex.start(ctrl, batch=True)
    ex.future.result(timeout=5)
    assert ex.poll(ctrl)
    writer.assert_called_once()
    api.open.assert_called_once()
    assert api.open.call_args.args == (rig,)
    rig_source.export_frames.assert_called_once()
    selection.normalize.assert_called_once_with(2)
    assert ex.results[ordinary].count == 1 and not ex.results[ordinary].stopped
    if scenario == "partial_failure":
        assert ex.results[rig].count == 1 and ex.results[rig].error
        assert ex.can_retry(ctrl)
        ex.start(ctrl, batch=True, retry=True)
        ex.future.result(timeout=5)
        assert ex.poll(ctrl)
        assert set(ex.proposals) == {rig}
        ex.accept_outputs(ctrl)
        assert ex.can_retry(ctrl)
        ex.start(ctrl, batch=True, retry=True)
        ex.future.result(timeout=5)
        assert ex.poll(ctrl)
        assert not ex.can_retry(ctrl)
        writer.assert_called_once()
        assert rig_source.export_frames.call_count == 2
        assert ex.results[rig].count == 2 and not ex.results[rig].error
        return
    assert ex.results[rig].count == 2 and ex.results[rig].stopped
    assert ex.results[rig].review is None
    assert ctrl.error == "video_extractor.batch_stopped"
    ex.remove_queued(ctrl, rig)
    assert ex.queued == [alias] and rig not in ex.results
    assert alias not in ex.results
    assert ex.retry_paths == {alias} and ex.can_retry(ctrl)
    assert not ex.proposals and old_frame.read_bytes() == b"previous"


def test_extraction_retry_tracks_current_selection(capture_modules, monkeypatch, tmp_path):
    ctrl = capture_modules.controller.CaptureController(extracting=True)
    clip = str(tmp_path / "clip.mov")
    ctrl.source = object()
    ctrl.source_kind, ctrl.lens_count = "video", 1
    ctrl.stage = capture_modules.controller.OUTPUT
    ctrl.capture_path, ctrl.video_paths = clip, [clip]
    ctrl.clips = [dict(path=clip, start_frame=0, frame_count=2, start_time=0, duration=2)]
    ctrl.frame_times, ctrl.duration = [0, 1], 2
    selection = SimpleNamespace(kept_segments=lambda _: [SimpleNamespace(start=0, end=2)],
                                is_time_kept=lambda _: True)
    ctrl._copy_capture_range = lambda **_: selection
    ex = ctrl.extraction
    ex.retry_paths.add(clip)
    assert ex.can_retry(ctrl)

    ctrl._excluded_clips.add(0)
    assert not ex.can_retry(ctrl)
    ex.start(ctrl, batch=True, retry=True)
    assert ex.future is None and not ctrl.error

    queued = str(tmp_path / "queued.mov")
    ex.queue_videos(ctrl, [queued])
    ex.retry_paths.add(queued)
    api = capture_modules.lf.capture
    writer = Mock(return_value=(1, "", None))
    monkeypatch.setattr(api, "open", lambda *_args, **_kwargs: SimpleNamespace(
        video_paths=[queued], kind="video", lens_count=1, duration=2, clips=lambda: []), raising=False)
    monkeypatch.setattr(api, "CaptureRange", lambda: SimpleNamespace(normalize=Mock()))
    monkeypatch.setattr(api, "FrameExtractionControl", lambda: SimpleNamespace(
        cancelled=False, reset_progress=Mock()), raising=False)
    monkeypatch.setattr(api, "_prepare_clip", lambda *_: writer, raising=False)
    monkeypatch.setattr(api, "_extraction_progress", Mock(), raising=False)

    assert ex.can_retry(ctrl)
    ex.start(ctrl, batch=True, retry=True)
    ex.future.result(timeout=5)
    assert ex.poll(ctrl)
    writer.assert_called_once()
    assert ex.retry_paths == {clip} and not ex.can_retry(ctrl)

    ctrl._excluded_clips.clear()
    assert ex.can_retry(ctrl)
    selection.kept_segments = lambda _: []
    assert not ex.can_retry(ctrl)


def test_extraction_results_follow_each_clips_effective_range(capture_modules):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.clips = [dict(path=f"{i}.mov", start_frame=i * 3, frame_count=3, start_time=i * 3, duration=3)
                  for i in range(2)]
    ctrl.source_kind, ctrl.lens_count = "video", 1
    ctrl.duration, ctrl.frame_times = 6, list(range(6))
    ex = ctrl.extraction
    ex.enabled = True
    span = SimpleNamespace(start=0, end=6)
    ctrl.capture_range.kept_segments = lambda _: [span]
    result_type = importlib.import_module(ex.__module__).ExtractionResult
    for i in range(2):
        ex.results[f"{i}.mov"] = result_type(3, "", Mock(), "", ex.segments(ctrl, i))
    span.start = 2.5
    ex.range_changed(ctrl)
    assert not ex.segments(ctrl, 0)
    assert list(ex.results) == ["1.mov"]
    ex.change(ex.settings(ctrl, 1), "output", "another-folder")
    assert not ex.results

    ctrl.lens_count = 2
    ex.queued = ["independent.mov"]
    rig_result = result_type(2, "", None, "", None)
    ex.results.update({"0.mov": rig_result, "1.mov": rig_result, "independent.mov": rig_result})
    ex.range_changed(ctrl)
    assert ex.results == {"independent.mov": rig_result}
    partial = result_type(2, "", None, "decoder failed", None, range_revision=ctrl.range_rev)
    ex.results["0.mov"] = partial
    ex.range_changed(ctrl)
    assert ex.results["0.mov"] is partial
    ctrl.range_rev += 1
    ex.range_changed(ctrl)
    assert "0.mov" not in ex.results


def test_extraction_job_focus_moves_to_stop_then_back_to_export(capture_modules, monkeypatch):
    panel = capture_modules.rail.CaptureRailPanel()
    state = SimpleNamespace(stage=capture_modules.controller.OUTPUT, extraction=SimpleNamespace(future=None))

    def start(_state, **_kwargs):
        state.extraction.future = object()

    state.extraction.start = start
    monkeypatch.setattr(panel, "_controller", lambda: state)
    stop = Mock()
    stop.focus.return_value = True
    export = Mock()
    elements = {"ex-stop": stop}
    doc = SimpleNamespace(get_element_by_id=elements.get, query_selector=lambda _: elements.get("focused"))
    panel._start_extraction("ex-retry", batch=True, retry=True)
    panel._update_extraction_job_focus(doc, state)
    panel._update_extraction_job_focus(doc, state)
    stop.focus.assert_called_once()

    state.extraction.future = None
    elements.clear()
    elements["ex-queue-add"] = export
    panel._update_extraction_job_focus(doc, state)
    panel._update_extraction_job_focus(doc, state)
    export.focus.assert_called_once()

    export.focus.reset_mock()
    elements["ex-stop"] = stop
    panel._start_extraction("ex-retry", batch=True, retry=True)
    panel._update_extraction_job_focus(doc, state)
    elements["focused"] = SimpleNamespace(id="ex-pattern")
    state.extraction.future = None
    panel._update_extraction_job_focus(doc, state)
    export.focus.assert_not_called()

    stop.reset_mock()
    stop.focus.return_value = False
    panel._start_extraction("ex-retry", batch=True, retry=True)
    panel._update_extraction_job_focus(doc, state)
    panel._update_extraction_job_focus(doc, state)
    stop.focus.assert_called_once()
    stop.add_event_listener.assert_not_called()
    state.extraction.future = None
    elements.pop("focused")
    panel._update_extraction_job_focus(doc, state)
    export.focus.assert_not_called()


def test_single_composite_extraction_preserves_result_after_range_roundtrip(capture_modules):
    ctrl = capture_modules.controller.CaptureController(extracting=True)
    ctrl.source_kind, ctrl.lens_count = "rig", 2
    ctrl.capture_path = "rig"
    selection = SimpleNamespace(frames=[0, 1, 2])
    ctrl._copy_capture_range = Mock(return_value=selection)
    ctrl.source = SimpleNamespace(select_frames=lambda rng: rng.frames)
    ex = ctrl.extraction
    module = importlib.import_module(ex.__module__)
    opts, _, _, frames, _ = next(ex._jobs(ctrl, batch=False, retry=False))
    ex.results[opts["video"]] = module.ExtractionResult(
        2, "", None, "decoder failed", None, range_revision=ctrl.range_rev,
        selected_frames=module.array("Q", frames).tobytes())

    ctrl.range_rev += 2
    ex.range_changed(ctrl)
    assert ex.results["rig"].count == 2
    ctrl._copy_capture_range.assert_called_with(timing_only=True)

    selection.frames = [0, 2]
    ctrl.range_rev += 1
    ex.range_changed(ctrl)
    assert "rig" not in ex.results

    opts.update(sequence_mode="fps", fps="0")
    ex.results["rig"] = module.ExtractionResult(
        0, "", None, "invalid fps", None, range_revision=ctrl.range_rev,
        selected_frames=module.array("Q", frames).tobytes())
    ctrl.range_rev += 1
    ex.range_changed(ctrl)
    assert "rig" not in ex.results


def test_composite_extraction_preserves_other_clip_results_after_trim(capture_modules):
    ctrl = capture_modules.controller.CaptureController(extracting=True)
    ctrl.source_kind, ctrl.lens_count = "video", 2
    ctrl.stage = capture_modules.controller.OUTPUT
    ctrl.clips = [dict(path=f"{index}.insv", start_frame=index * 3, frame_count=3,
                       start_time=index * 3, duration=3) for index in range(2)]
    ctrl.frame_times = list(range(6))
    excluded = set()
    ctrl.capture_range.is_time_kept = lambda time: time not in excluded
    ctrl._copy_capture_range = SimpleNamespace
    ctrl.source = SimpleNamespace(select_frames=lambda rng: [
        frame for frame in ctrl.frame_times if rng.in_time <= frame <= rng.out_time and frame not in excluded])
    module = importlib.import_module(ctrl.extraction.__module__)
    ex = ctrl.extraction
    for index, clip in enumerate(ctrl.clips):
        frames = ctrl.source.select_frames(ex._composite_clip_range(ctrl, index))
        assert frames == list(range(index * 3, index * 3 + 3))
        ex.results[clip["path"]] = module.ExtractionResult(
            2, "", None, "decoder failed", None, range_revision=ctrl.range_rev,
            selected_frames=module.array("Q", frames).tobytes())

    excluded.add(1)
    ctrl.range_rev += 1
    ex.range_changed(ctrl)

    assert "0.insv" not in ex.results
    assert ex.results["1.insv"].count == 2
    assert ex.results["1.insv"].error == "decoder failed"


def test_capture_device_preview_does_not_touch_occupied_scene(capture_modules, monkeypatch):
    lf = capture_modules.lf
    scene = SimpleNamespace(add_point_cloud=Mock(), remove_node=Mock())
    monkeypatch.setattr(lf, "has_scene", lambda: True)
    monkeypatch.setattr(lf, "get_scene", lambda: scene, raising=False)
    monkeypatch.setattr(lf, "get_render_settings", Mock(), raising=False)
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = SimpleNamespace(has_preview_point_cloud=True, load_preview_point_cloud=Mock())
    ctrl._start_preview_analysis = Mock()
    ctrl.frame_bounds = Mock()
    ctrl._start_background_analysis()
    ctrl._show_device_preview(object(), object(), ((0, 0, 0), (1, 1, 1)))

    assert "cloud" not in ctrl._jobs
    ctrl.source.load_preview_point_cloud.assert_not_called()
    ctrl._start_preview_analysis.assert_called_once()
    scene.add_point_cloud.assert_not_called()
    scene.remove_node.assert_not_called()
    lf.get_render_settings.assert_not_called()
    ctrl.frame_bounds.assert_not_called()


@pytest.fixture
def legacy_tracking(capture_modules, monkeypatch):
    lf = capture_modules.lf
    native_session = SimpleNamespace(snapshot=lambda *_: None, start=Mock())
    publisher = SimpleNamespace(name="", publish=lambda *_: False, render_cache_stats=lambda: {})
    monkeypatch.setattr(lf, "slam", SimpleNamespace(
        Session=lambda: native_session, ScenePublisher=lambda: publisher,
        RecordingPlayback=Mock, DEPTH_PRODUCTION_TOKENS=972,
    ), raising=False)
    panel = capture_modules.legacy.SlamPanel()
    panel._video = "source.mp4"
    panel._metadata = {"tracking_calibration_ready": True}
    panel._update_viewport = lambda *_: False
    panel._handle = SimpleNamespace(dirty_all=Mock())
    return panel, native_session


def test_legacy_tracking_rechecks_project_before_start_and_refreshes_when_closed(
    capture_modules, legacy_tracking, monkeypatch,
):
    panel, session = legacy_tracking
    lf = capture_modules.lf
    monkeypatch.setattr(lf, "has_scene", lambda: True)
    capture_modules.legacy.start_tracking()
    session.start.assert_not_called()
    assert panel._tracking_unavailable_reason() == "capture.err_slam_project_open"
    panel.on_update(None)
    panel._handle.dirty_all.reset_mock()

    monkeypatch.setattr(lf, "has_scene", lambda: False)
    assert panel.on_update(None)
    panel._handle.dirty_all.assert_called_once()
    assert panel._tracking_unavailable_reason() == ""
    assert not panel.on_update(None)


def test_legacy_tracking_restarts_only_with_its_own_subtree(
    capture_modules, legacy_tracking, monkeypatch,
):
    panel, session = legacy_tracking
    lf = capture_modules.lf
    root = SimpleNamespace(id=1, uuid="owned", parent_id=-1, children=[2])
    camera_group = SimpleNamespace(id=2, children=[3])
    camera = SimpleNamespace(id=3, children=[])
    nodes = [root, camera_group, camera]
    scene = SimpleNamespace(
        get_node=lambda name: root if name == "Camera Tracking" else None,
        get_nodes=lambda: nodes,
        has_training_data=lambda: True,
    )
    monkeypatch.setattr(lf, "has_scene", lambda: True)
    monkeypatch.setattr(lf, "get_scene", lambda: scene, raising=False)
    panel._published_root = ("Camera Tracking", "owned")

    nodes.append(SimpleNamespace(id=4, children=[]))
    capture_modules.legacy.start_tracking()
    session.start.assert_not_called()
    nodes.pop()
    root.uuid = "replacement"
    capture_modules.legacy.start_tracking()
    session.start.assert_not_called()
    root.uuid = "owned"
    monkeypatch.setattr(lf, "project_has_path", lambda: True, raising=False)
    capture_modules.legacy.start_tracking()
    session.start.assert_not_called()
    monkeypatch.setattr(lf, "project_has_path", lambda: False)

    capture_modules.legacy.start_tracking()

    session.start.assert_called_once()
    assert panel._state["running"]


def test_dataset_export_keeps_existing_folder_and_stays_in_capture(capture_modules, monkeypatch, tmp_path):
    module = capture_modules.controller
    studio = module.CaptureController()
    studio.slam_phase = "done"
    studio.handoff_phase = "ready"
    studio.capture_path = str(tmp_path / "source.mp4")
    studio.dataset_export_format = "txt"
    studio.dataset_export_undistort = True
    selection = {"sharp_only": True}
    monkeypatch.setattr(studio, "frame_selection_dict", lambda: selection)
    monkeypatch.setattr(module.lf.ui, "open_folder_dialog", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(module.lf, "load_file", Mock(), raising=False)

    existing = tmp_path / "source_capture_dataset"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("unchanged", encoding="utf-8")
    exported = existing.with_name(existing.name + "_2")
    def write_dataset(path, *_args, **_kwargs):
        (Path(path) / "sparse").mkdir()

    export = Mock(side_effect=write_dataset)
    studio.session = SimpleNamespace(_validate_dataset_destination=Mock(), export_colmap=export)
    try:
        studio.export_dataset()
        assert studio.handoff_phase == "exporting"
        assert studio.source_change_blocked()
        studio.export_future.result(timeout=5)
        studio._poll_handoff()
    finally:
        studio.pool.shutdown(wait=True)

    assert export.call_count == 1
    staging, point_budget, passed_selection = export.call_args.args
    assert Path(staging).parent == tmp_path
    assert not Path(staging).exists()
    assert point_budget == 4_000_000 and passed_selection == selection
    assert export.call_args.kwargs["binary"] is False
    assert export.call_args.kwargs["undistort"] is True
    assert callable(export.call_args.kwargs["progress"])
    assert (exported / "sparse").is_dir()
    assert studio.handoff_phase == "ready"
    assert studio.exported_dataset_dir == str(exported)
    assert sentinel.read_text(encoding="utf-8") == "unchanged"
    assert not module.lf.load_file.called


@pytest.mark.parametrize("format_name, undistort", [("txt", False), ("bin", True), ("txt", True)])
@pytest.mark.parametrize("cli_destination", [False, True])
def test_prepare_training_honors_colmap_output_options(
    capture_modules, monkeypatch, tmp_path, format_name, undistort, cli_destination
):
    lf = capture_modules.lf
    ctrl = capture_modules.controller.CaptureController()
    ctrl.capture_path = str(tmp_path / "source.mp4")
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    ctrl.dataset_export_format = format_name
    ctrl.dataset_export_undistort = undistort
    target = tmp_path / "dataset"
    picker = Mock(return_value=target)
    monkeypatch.setattr(ctrl, "_choose_dataset_destination", picker)
    if cli_destination:
        ctrl._cli_output_path = str(target)
    params = SimpleNamespace(has_params=lambda: True, undistort=True, gut=True, pose_opt=False)
    monkeypatch.setattr(lf, "optimization_params", lambda: params, raising=False)
    monkeypatch.setattr(lf, "get_render_settings", lambda: None, raising=False)
    monkeypatch.setattr(lf, "MaskMode", SimpleNamespace(NONE="none", IGNORE="ignore"), raising=False)
    monkeypatch.setattr(ctrl, "_sync_timeline_dock", Mock())
    monkeypatch.setattr(lf, "load_file", Mock(), raising=False)
    placement = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                 0.0, 0.0, 1.0, 0.0, 3.0, 2.0, 4.0, 1.0)
    ctrl.publisher = SimpleNamespace(dataset_output_transform=lambda: placement)

    def write(staging, *_args, **kwargs):
        assert kwargs["binary"] == (format_name == "bin")
        assert kwargs["undistort"] is undistort
        assert kwargs["output_transform"] == placement
        sparse = Path(staging) / "sparse"
        sparse.mkdir()
        (sparse / f"cameras.{format_name}").write_text("dataset", encoding="utf-8")

    prepare = Mock()
    export = Mock(side_effect=write)
    ctrl.session = SimpleNamespace(_prepare_handoff=prepare, export_colmap=export,
                                   _validate_dataset_destination=Mock())
    try:
        ctrl.train(choose_destination=True)
        assert picker.call_count == (0 if cli_destination else 1)
        assert ctrl.handoff_phase == "exporting"
        assert ctrl._export_has_undistort is undistort
        ctrl.export_future.result(timeout=5)
        ctrl._poll_handoff()
        assert ctrl.handoff_phase == "loading"
        assert ctrl.dataset_dir == str(target)
        assert ctrl.exported_dataset_dir == str(target)
        assert not ctrl.handoff_counts["in_memory"]
        assert params.undistort is False
        assert params.pose_opt is True
    finally:
        ctrl.pool.shutdown(wait=True)
    prepare.assert_not_called()
    export.assert_called_once()
    assert (target / "sparse" / f"cameras.{format_name}").is_file()
    assert lf.load_file.call_args.args == (str(target),)


def test_prepare_training_disk_reload_waits_for_scene_epoch_and_errors_on_timeout(
    capture_modules, monkeypatch, tmp_path
):
    import os
    import time
    lf = capture_modules.lf
    ctrl = capture_modules.controller.CaptureController()
    ctrl.capture_path = str(tmp_path / "source.mp4")
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    ctrl.dataset_export_format = "txt"
    ctrl.dataset_export_undistort = True
    target = tmp_path / "undistorted_ds"
    monkeypatch.setattr(ctrl, "_choose_dataset_destination", lambda: target)
    params = SimpleNamespace(has_params=lambda: True, undistort=True, gut=True, pose_opt=False)
    monkeypatch.setattr(lf, "optimization_params", lambda: params, raising=False)
    monkeypatch.setattr(lf, "get_render_settings", lambda: None, raising=False)
    monkeypatch.setattr(lf, "MaskMode", SimpleNamespace(NONE="none", IGNORE="ignore"), raising=False)
    monkeypatch.setattr(ctrl, "_sync_timeline_dock", Mock())
    monkeypatch.setattr(lf, "load_file", Mock(), raising=False)

    epoch = [10]
    monkeypatch.setattr(lf.slam, "_scene_epoch", lambda: epoch[0], raising=False)
    stale_scene_cam = SimpleNamespace(type="CAMERA", name="old_slam_cam.jpg")
    monkeypatch.setattr(lf, "get_scene", lambda: SimpleNamespace(get_nodes=lambda: [stale_scene_cam]), raising=False)
    loaded_data_path = [""]
    monkeypatch.setattr(
        lf,
        "dataset_params",
        lambda: SimpleNamespace(has_params=lambda: bool(loaded_data_path[0]), data_path=loaded_data_path[0]),
        raising=False,
    )

    def write(staging, *_args, **_kwargs):
        (Path(staging) / "sparse").mkdir()

    # Session without _prepare_handoff must still dispatch cleanly to disk export.
    ctrl.session = SimpleNamespace(export_colmap=Mock(side_effect=write), _validate_dataset_destination=Mock())
    try:
        ctrl.train(choose_destination=True)
        ctrl.export_future.result(timeout=5)
        ctrl._poll_handoff()
        assert ctrl.handoff_phase == "loading"
        # Old SLAM cameras are still in the scene at the same epoch: must keep waiting.
        ctrl._poll_handoff()
        assert ctrl.handoff_phase == "loading"

        # If the disk load times out without advancing the scene, report an error instead of settling on old cameras.
        ctrl.handoff_t -= 25.0
        ctrl._poll_handoff()
        assert ctrl.handoff_phase == "error"
        assert ctrl.status[5] == "error"
        assert ctrl.error

        # Now verify normal completion once the scene epoch advances and dataset matches.
        ctrl.handoff_phase = "loading"
        ctrl.status[5] = "running"
        ctrl.error = ""
        ctrl._handoff_session = ctrl.session
        ctrl._handoff_load_epoch = epoch[0]
        ctrl._handoff_load_target = os.path.normcase(os.path.abspath(str(target)))
        ctrl._handoff_had_scene_cameras = True
        ctrl.handoff_t = time.monotonic()
        epoch[0] = 11
        loaded_data_path[0] = str(target)
        ctrl._poll_handoff()
        assert ctrl.handoff_phase == "settling"
        assert ctrl._handoff_load_target is None
        assert ctrl._handoff_session is None
    finally:
        ctrl.pool.shutdown(wait=True)


def test_dataset_export_shows_current_phase_and_completed_count(capture_modules, monkeypatch):
    state = SimpleNamespace(
        handoff_phase="exporting",
        dataset_export_only=True,
        _export_has_undistort=False,
        _shown_export_progress=(0, 0, 0),
    )
    monkeypatch.setattr(capture_modules.controller, "get", lambda: state)
    panel = capture_modules.rail.CaptureRailPanel

    # Monotonic progress across Preparing -> Images -> Masks -> Writing -> Finalizing (no undistort).
    samples = [
        (0, 0, 0),
        (0, 10, 20),
        (1, 0, 20),
        (1, 10, 20),
        (1, 20, 20),
        (2, 15, 20),
        (2, 20, 20),
        (4, 0, 0),
        (5, 0, 0),
    ]
    values = []
    for sample in samples:
        state._shown_export_progress = sample
        val = float(panel._handoff_progress())
        values.append(val)
        assert 0.0 < val < 1.0
        assert panel._handoff_progress_pct().endswith("%")
    assert values == sorted(values)
    assert values[0] < values[1] < values[3] < values[5] < values[7] < values[-1]

    state._shown_export_progress = (0, 10, 20)
    assert panel._handoff_text() == "capture.export_scoring_sharpness · 10 / 20"
    state._shown_export_progress = (1, 10, 20)
    assert panel._handoff_text() == "capture.export_extracting_images · 10 / 20"
    state._export_phase_timing = (1, capture_modules.rail.time.monotonic() - 2.0, 0)
    assert "5/s" in panel._handoff_text() and "~2s" in panel._handoff_text()
    state._export_phase_timing = None
    state._shown_export_progress = (2, 15, 20)
    assert panel._handoff_text().startswith("capture.export_writing_masks")
    assert panel._handoff_text().endswith("15 / 20")
    assert panel._sum5().endswith(panel._handoff_progress_pct())
    state._shown_export_progress = (4, 0, 0)
    assert panel._handoff_text() == "runtime.export_writing_colmap"
    state._shown_export_progress = (5, 0, 0)
    assert panel._handoff_text() == "capture.export_finalizing"

    # With undistort enabled, phase 3 advances monotonically between Masks and Writing.
    state._export_has_undistort = True
    state._shown_export_progress = (2, 20, 20)
    masks_end = float(panel._handoff_progress())
    state._shown_export_progress = (3, 10, 20)
    undistort_mid = float(panel._handoff_progress())
    state._shown_export_progress = (4, 0, 0)
    writing_val = float(panel._handoff_progress())
    assert masks_end < undistort_mid < writing_val

    # Training COLMAP fallback stays monotonic across exporting -> loading -> settling.
    state.dataset_export_only = False
    state._export_has_undistort = False
    state._shown_export_progress = (4, 0, 0)
    export_end = float(panel._handoff_progress())
    state.handoff_phase = "loading"
    state._shown_export_progress = None
    load_val = float(panel._handoff_progress())
    state.handoff_phase = "settling"
    settle_val = float(panel._handoff_progress())
    assert export_end < load_val < settle_val

    # In-memory handoff progress advances during loading and reports live item counts.
    state.handoff_phase = "loading"
    state._shown_export_progress = (1, 10, 20)
    assert 0.0 < float(panel._handoff_progress()) < load_val
    assert panel._handoff_text().endswith("10 / 20")
    state._shown_export_progress = (4, 0, 0)
    assert panel._handoff_text() == "Loading dataset & enabling Mask Mode…"


def test_capture_calibration_picker_uses_source_actions(capture_modules, monkeypatch):
    import xml.etree.ElementTree as ET

    rml = ROOT / "src/visualizer/gui/rmlui/resources/capture_rail.rml"
    root = ET.fromstring(rml.read_text(encoding="utf-8"))
    actions = next(div for div in root.iter("div") if "cs-source-actions" in div.get("class", "").split())
    events = [button.get("data-event-click") for button in actions]
    assert events.index("pick_file") < events.index("choose_calibration") < events.index("toggle_recent")

    details = next(div for div in root.iter("div") if div.get("class") == "cs-source-calibration")
    assert details.get("data-if").startswith("!extracting_mode && (calibration_file != ''")
    assert [button.get("data-event-click") for button in details.iter("button")] == ["clear_calibration"]

    controller = capture_modules.controller.get()
    set_calibration = Mock()
    monkeypatch.setattr(controller, "set_calibration", set_calibration)
    picker = Mock(side_effect=["/tmp/rig.json", ""])
    monkeypatch.setattr(capture_modules.lf.ui, "open_json_file_dialog", picker, raising=False)

    capture_modules.rail.CaptureRailPanel._choose_calibration()
    capture_modules.rail.CaptureRailPanel._choose_calibration()
    set_calibration.assert_called_once_with("/tmp/rig.json")

    capture_modules.rail.FrameExtractorRailPanel._choose_calibration()
    assert picker.call_count == 2


def test_capture_rail_rml_shows_progress_bar_during_dataset_export(capture_modules):
    import xml.etree.ElementTree as ET

    rml = Path(__file__).resolve().parents[2] / "src/visualizer/gui/rmlui/resources/capture_rail.rml"
    root = ET.fromstring(rml.read_text(encoding="utf-8"))
    containers = [
        el for el in root.iter("div")
        if "cs-dataset-export-progress" in el.get("class", "").split()
    ]
    assert len(containers) == 1
    assert containers[0].get("data-if") == "handoff_busy"
    bars = [
        el for el in containers[0].iter("progress")
        if el.get("data-attr-value") == "handoff_progress"
    ]
    assert len(bars) == 1


def test_in_memory_handoff_forwards_progress_callback_and_requests_redraw(capture_modules, monkeypatch):
    import threading

    module = capture_modules.controller
    ctrl = module.CaptureController()
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    redraws = []
    monkeypatch.setattr(module.lf.ui, "request_redraw", lambda: redraws.append(True), raising=False)
    gate = threading.Event()
    reported = threading.Event()

    def prepare(_frame_sel, _gen, progress=None):
        assert callable(progress)
        progress(1, 5, 10)
        reported.set()
        gate.wait(timeout=5)
        return lambda: {"staging_root": "/tmp/handoff", "masks": 0}

    ctrl.session = SimpleNamespace(_prepare_handoff=prepare)
    try:
        ctrl.train()
        assert reported.wait(timeout=5)
        ctrl._poll_handoff()
        assert ctrl.handoff_phase == "loading"
        assert ctrl._shown_export_progress == (1, 5, 10)
        assert redraws
    finally:
        gate.set()
        ctrl.pool.shutdown(wait=True)


@pytest.mark.parametrize("mode", ["export", "disk_training", "memory", "persistent_memory"])
def test_capture_dataset_placement_is_snapshotted_before_background_work(capture_modules, tmp_path, mode):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    transform = tuple(float(i) for i in range(16))
    changed = tuple(float(i + 100) for i in range(16))
    current = [transform]
    gui_thread = get_ident()
    entered = Event()
    release = Event()
    received = []

    def snapshot():
        assert get_ident() == gui_thread
        return current[0]

    def wait_and_check(value):
        assert get_ident() != gui_thread
        entered.set()
        assert release.wait(timeout=5)
        received.append(tuple(value))

    def export(path, *_args, output_transform=None, **_kwargs):
        wait_and_check(output_transform)
        sparse = Path(path) / "sparse"
        sparse.mkdir()
        (sparse / "fresh.bin").write_bytes(b"dataset")

    def prepare(_selection, _epoch, *, progress, output_transform=None, staging_dir=""):
        wait_and_check(output_transform)
        if staging_dir:
            sparse = Path(staging_dir) / "sparse"
            sparse.mkdir()
            (sparse / "fresh.bin").write_bytes(b"dataset")
        return lambda *_: {"staging_root": str(tmp_path), "masks": 0}

    ctrl.publisher = SimpleNamespace(dataset_output_transform=snapshot)
    ctrl.session = SimpleNamespace(export_colmap=export, _validate_dataset_destination=Mock())
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    target = tmp_path / "dataset"
    try:
        if mode in ("memory", "persistent_memory"):
            ctrl._start_memory_handoff(ctrl.session, prepare, None, 1,
                                       target=target if mode == "persistent_memory" else None, overwrite=False)
            future = ctrl.handoff_future
        elif mode == "export":
            ctrl._choose_dataset_destination = lambda: target
            ctrl.export_dataset()
            future = ctrl.export_future
        else:
            ctrl.train(str(target))
            future = ctrl.export_future
        assert entered.wait(timeout=5)
        current[0] = changed
        release.set()
        future.result(timeout=5)
        assert received == [transform]
    finally:
        release.set()
        ctrl.pool.shutdown(wait=True)


def test_legacy_reconstruction_captures_dataset_placement_before_export(capture_modules, tmp_path):
    panel = object.__new__(capture_modules.legacy.SlamPanel)
    panel._video = str(tmp_path / "source.mp4")
    panel._state = {"keyframes": 2}
    panel._export_future = None
    panel._export_executor = None
    panel._cli_output_path = str(tmp_path / "dataset")
    panel._fs_sharp_only = False
    panel._fs_spatial = False
    panel._fs_max_frames = 0
    panel._fs_min_sharpness_pct = 80
    panel._fs_max_overlap_pct = 70
    panel._dirty = Mock()
    placement = tuple(float(i) for i in range(16))
    gui_thread = get_ident()

    def snapshot():
        assert get_ident() == gui_thread
        return placement

    def export(*_args, output_transform):
        assert get_ident() != gui_thread
        assert output_transform == placement

    panel._publisher = SimpleNamespace(dataset_output_transform=snapshot)
    panel._session = SimpleNamespace(export_colmap=export)
    try:
        panel._reconstruct_3dgs()
        panel._export_future.result(timeout=5)
    finally:
        if panel._export_executor is not None:
            panel._export_executor.shutdown(wait=True)


def test_colmap_export_failure_does_not_publish_a_partial_dataset(capture_modules, tmp_path):
    module = capture_modules.controller
    target = tmp_path / "capture"

    def broken_export(path, *_args, **_kwargs):
        (Path(path) / "images").mkdir()
        raise RuntimeError("decoder failed")

    session = SimpleNamespace(_validate_dataset_destination=Mock(), export_colmap=broken_export)
    with pytest.raises(RuntimeError, match="decoder failed"):
        module.CaptureController._export_colmap_dataset(session, target, None, binary=True, undistort=False)
    assert list(tmp_path.iterdir()) == []


def test_colmap_export_falls_back_only_when_the_default_parent_is_unwritable(
    capture_modules, monkeypatch, tmp_path,
):
    handoff = sys.modules[capture_modules.controller.__package__ + ".handoff"]

    requested = tmp_path / "read-only" / "dataset"
    work_root = tmp_path / "work"
    temporary_directory = handoff.TemporaryDirectory
    staging_error = PermissionError(errno.EACCES, "read-only source")

    def open_staging(*args, **kwargs):
        if kwargs["dir"] == requested.parent:
            raise staging_error
        return temporary_directory(*args, **kwargs)

    monkeypatch.setattr(handoff, "TemporaryDirectory", open_staging)
    monkeypatch.setattr(handoff, "_work_root", lambda: str(work_root))

    def export(path, *_args, **_kwargs):
        (Path(path) / "sparse").mkdir()

    session = SimpleNamespace(_validate_dataset_destination=Mock(), export_colmap=Mock(side_effect=export))
    publish = capture_modules.controller.CaptureController._export_colmap_dataset
    with pytest.raises(PermissionError, match="read-only source"):
        publish(session, requested, None, binary=True, undistort=False, exact_path=True)
    session.export_colmap.assert_not_called()

    actual = publish(session, requested, None, binary=True, undistort=False, allow_work_root=True)
    assert Path(actual) == work_root / "exports" / "dataset"
    assert (Path(actual) / "sparse").is_dir()

    staging_error = OSError(errno.ENAMETOOLONG, "path too long")
    session.export_colmap.reset_mock()
    with pytest.raises(OSError, match="path too long"):
        publish(session, requested, None, binary=True, undistort=False, allow_work_root=True)
    session.export_colmap.assert_not_called()


def test_explicit_colmap_export_rejects_an_existing_destination(capture_modules, tmp_path):
    target = tmp_path / "dataset"
    target.mkdir()
    original = target / "keep.txt"
    original.write_text("unchanged", encoding="utf-8")
    session = SimpleNamespace(_validate_dataset_destination=Mock(), export_colmap=Mock())
    publish = capture_modules.controller.CaptureController._export_colmap_dataset
    with pytest.raises(FileExistsError, match="Output folder already exists"):
        publish(session, target, None, binary=True, undistort=False, exact_path=True)
    session.export_colmap.assert_not_called()
    assert original.read_text(encoding="utf-8") == "unchanged"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("pick_destination", [False, True])
@pytest.mark.parametrize("choice", ["cancel", "suffix", "overwrite", "suffix_taken"])
def test_train_with_existing_output_prompts_for_overwrite_or_suffixed_folder(
    capture_modules, monkeypatch, tmp_path, pick_destination, choice,
):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    ctrl.capture_path = str(tmp_path / "walk.mp4")
    existing = tmp_path / ("walk_capture_dataset" if pick_destination else "output")
    suffixed = existing.with_name(f"{existing.name}_2")
    existing.mkdir()
    (existing / "sparse").mkdir()
    (existing / "sparse" / "stale.bin").write_text("old-sparse", encoding="utf-8")
    (existing / "masks").mkdir()
    (existing / "masks" / "stale.png").write_text("old-mask", encoding="utf-8")
    sentinel = existing / "keep.txt"
    sentinel.write_text("unchanged", encoding="utf-8")
    if not pick_destination:
        ctrl._cli_output_path = str(existing)
    choose_folder = Mock(return_value=None)
    monkeypatch.setattr(module.lf.ui, "open_folder_dialog", choose_folder, raising=False)
    monkeypatch.setattr(ctrl, "frame_selection_dict", lambda: None)
    monkeypatch.setattr(ctrl, "_configure_training_params_for_handoff", Mock())
    monkeypatch.setattr(ctrl, "_sync_timeline_dock", Mock())
    monkeypatch.setattr(module.lf, "load_file", Mock(), raising=False)
    confirm = Mock()
    monkeypatch.setattr(module.lf.ui, "confirm_dialog", confirm, raising=False)

    def write_dataset(path, *_args, **_kwargs):
        (Path(path) / "sparse").mkdir()
        (Path(path) / "sparse" / "fresh.bin").write_text("new-sparse", encoding="utf-8")
        (Path(path) / "images").mkdir()

    ctrl.session = SimpleNamespace(_validate_dataset_destination=Mock(), export_colmap=write_dataset)
    if pick_destination:
        def prepare(_selection, _generation, *, progress, staging_dir):
            write_dataset(staging_dir)
            return lambda destination: {"staging_root": destination, "masks": 0}
        ctrl.session._prepare_handoff = Mock(side_effect=prepare)
        ctrl.session.export_colmap = Mock(side_effect=AssertionError("Persistent handoff must not export again"))
    ctrl.sam.close = Mock()
    ctrl.error = "previous error"

    def finish():
        future = ctrl.handoff_future if pick_destination else ctrl.export_future
        assert future is not None
        future.result(timeout=5)
        ctrl._poll_handoff()
        return Path(ctrl.dataset_dir)

    try:
        if pick_destination:
            ctrl.train(choose_destination=True)
            assert ctrl.export_future is None
            confirm.assert_not_called()
            choose_folder.return_value = str(tmp_path)
        ctrl.train(choose_destination=True)
        if not pick_destination:
            choose_folder.assert_not_called()
        confirm.assert_called_once()
        title, message, buttons, respond = confirm.call_args.args
        assert title == "capture.stage_dataset_export"
        assert str(existing) in message
        assert suffixed.name in message
        assert buttons == ["export.overwrite", f"Use {suffixed.name}", "common.cancel"]

        if choice == "cancel":
            respond(buttons[2])
            assert ctrl.export_future is None
            assert ctrl.handoff_future is None
            assert ctrl.handoff_phase == "ready"
            assert ctrl._handoff_scene_generation is None
            assert ctrl.error == "previous error"
            ctrl.sam.close.assert_not_called()
            return
        if choice == "suffix_taken":
            suffixed.mkdir()
            respond(buttons[1])
            future = ctrl.handoff_future if pick_destination else ctrl.export_future
            with pytest.raises(FileExistsError):
                future.result(timeout=5)
            ctrl._poll_handoff()
            assert ctrl.handoff_phase == "error"
            assert list(suffixed.iterdir()) == []
            assert not existing.with_name(existing.name + "_3").exists()
            assert sentinel.read_text(encoding="utf-8") == "unchanged"
            return
        if choice == "suffix":
            respond(buttons[1])
            assert finish() == suffixed
            assert (suffixed / "sparse" / "fresh.bin").is_file()
            assert (existing / "sparse" / "stale.bin").is_file()
        else:
            respond(buttons[0])
            assert finish() == existing
            assert (existing / "sparse" / "fresh.bin").is_file()
            assert not (existing / "sparse" / "stale.bin").exists()
            assert not (existing / "masks").exists()
    finally:
        ctrl.pool.shutdown(wait=True)

    assert sentinel.read_text(encoding="utf-8") == "unchanged"
    if pick_destination:
        ctrl.session._prepare_handoff.assert_called_once()
        ctrl.session.export_colmap.assert_not_called()
        module.lf.load_file.assert_not_called()
    else:
        assert module.lf.load_file.call_args.args == (str(suffixed if choice == "suffix" else existing),)


@pytest.mark.parametrize("scene_changes", [False, True])
def test_capture_training_picker_revalidates_scene_before_export(capture_modules, monkeypatch, tmp_path, scene_changes):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    ctrl.capture_path = str(tmp_path / "walk.mp4")
    ctrl.session = SimpleNamespace(_prepare_handoff=Mock())
    ctrl.sam.close = Mock()
    ctrl._start_memory_handoff = Mock()
    generation = 1
    monkeypatch.setattr(module.lf.slam, "_scene_epoch", lambda: generation)

    def pick():
        nonlocal generation
        if scene_changes:
            generation += 1
        return str(tmp_path)

    monkeypatch.setattr(module.lf.ui, "open_folder_dialog", pick, raising=False)
    ctrl.train(choose_destination=True)
    ctrl.session._prepare_handoff.assert_not_called()
    if scene_changes:
        ctrl.sam.close.assert_not_called()
        ctrl._start_memory_handoff.assert_not_called()
        assert ctrl._handoff_scene_generation is None
    else:
        ctrl.sam.close.assert_called_once()
        ctrl._start_memory_handoff.assert_called_once()
        assert ctrl._start_memory_handoff.call_args.kwargs["target"] == tmp_path / "walk_capture_dataset"


def test_capture_overwrite_keeps_backup_if_restore_fails(capture_modules, monkeypatch, tmp_path):
    stage_dataset = capture_modules.controller.CaptureController._stage_dataset
    path_type = sys.modules[stage_dataset.__module__].Path
    target = tmp_path / "dataset"
    old_images = target / "images"
    old_images.mkdir(parents=True)
    (old_images / "old.jpg").write_bytes(b"old")
    (target / "keep.txt").write_text("unrelated", encoding="utf-8")
    rename = path_type.rename

    def fail_publish_and_restore(path, destination):
        if path.name == "images" and path.parent.name.startswith(".lfs-colmap-"):
            raise PermissionError("Blocked directory rename")
        return rename(path, destination)

    monkeypatch.setattr(path_type, "rename", fail_publish_and_restore)
    with pytest.raises(OSError, match="Backup:"):
        stage_dataset(path_type(target), lambda staging: (staging / "images").mkdir(), overwrite=True)

    [backup] = tmp_path.glob(".lfs-colmap-old-*")
    assert (backup / "images" / "old.jpg").read_bytes() == b"old"
    assert (target / "keep.txt").read_text(encoding="utf-8") == "unrelated"


def test_capture_persistent_handoff_failure_does_not_retry_elsewhere(capture_modules, monkeypatch, tmp_path):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    ctrl.capture_path = str(tmp_path / "walk.mp4")
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    ctrl.session = SimpleNamespace(
        _prepare_handoff=Mock(side_effect=OSError("Write failed")),
        _validate_dataset_destination=Mock(),
        export_colmap=Mock(),
    )
    monkeypatch.setattr(module.lf.ui, "open_folder_dialog", lambda: str(tmp_path), raising=False)
    try:
        ctrl.train(choose_destination=True)
        with pytest.raises(OSError, match="Write failed"):
            ctrl.handoff_future.result(timeout=5)
        ctrl._poll_handoff()
    finally:
        ctrl.pool.shutdown(wait=True)

    assert ctrl.handoff_phase == "error"
    ctrl.session.export_colmap.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_capture_passes_destination_link_to_native_validation(capture_modules, tmp_path):
    source = tmp_path / "source"
    (source / "images").mkdir(parents=True)
    original = source / "images" / "frame.jpg"
    original.write_bytes(b"original")
    destination = tmp_path / "destination"
    try:
        destination.symlink_to(source, target_is_directory=True)
    except OSError as error:
        pytest.skip(str(error))

    writer = Mock()

    def validate(path):
        assert path == destination
        assert path.is_symlink()
        raise OSError("link or junction")

    with pytest.raises(OSError, match="link or junction"):
        capture_modules.controller.CaptureController._stage_dataset(
            destination, writer, overwrite=True, validate=validate,
        )
    writer.assert_not_called()
    assert original.read_bytes() == b"original"


@pytest.mark.parametrize("scene_changes", [None, "epoch", "session"])
def test_capture_prepares_before_publication_and_keeps_saved_path_on_load_failure(
    capture_modules, monkeypatch, tmp_path, scene_changes,
):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    ctrl.capture_path = str(tmp_path / "walk.mp4")
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    target = tmp_path / "walk_capture_dataset"
    (target / "images").mkdir(parents=True)
    old_image = target / "images" / "old.jpg"
    old_image.write_bytes(b"old")
    generation = 1
    monkeypatch.setattr(module.lf.slam, "_scene_epoch", lambda: generation)
    monkeypatch.setattr(module.lf.ui, "open_folder_dialog", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(ctrl, "_configure_training_params_for_handoff", Mock())
    apply_dataset = Mock(side_effect=RuntimeError("Could not load scene"))
    ui_thread = get_ident()
    cleanup_threads = []
    schedule_cleanup = ctrl._schedule_handoff_cleanup

    def observe_cleanup(cleanup, *args):
        def run():
            cleanup_threads.append(get_ident())
            cleanup(*args)

        schedule_cleanup(run)

    monkeypatch.setattr(ctrl, "_schedule_handoff_cleanup", observe_cleanup)

    def prepare(_selection, _generation, *, progress, staging_dir):
        staging = Path(staging_dir)
        (staging / "images").mkdir()
        (staging / "images" / "new.jpg").write_bytes(b"new")
        return apply_dataset

    ctrl.session = SimpleNamespace(
        _prepare_handoff=prepare, _validate_dataset_destination=Mock(), export_colmap=Mock(),
    )
    try:
        ctrl.train(choose_destination=True, overwrite=True)
        ctrl.handoff_future.result(timeout=5)
        assert old_image.read_bytes() == b"old"
        assert not (target / "images" / "new.jpg").exists()
        if scene_changes == "epoch":
            generation += 1
        elif scene_changes == "session":
            ctrl.session = SimpleNamespace(**vars(ctrl.session))
        ctrl._poll_handoff()
    finally:
        ctrl.pool.shutdown(wait=True)

    ctrl.session.export_colmap.assert_not_called()
    assert cleanup_threads and ui_thread not in cleanup_threads
    if scene_changes:
        apply_dataset.assert_not_called()
        assert old_image.read_bytes() == b"old"
        assert ctrl.handoff_phase == "ready"
        assert not list(tmp_path.glob(".lfs-colmap-*"))
    else:
        apply_dataset.assert_called_once_with(str(target))
        assert ctrl.handoff_phase == "error"
        assert ctrl.exported_dataset_dir == str(target)
        assert str(target) in ctrl.error
        assert (target / "images" / "new.jpg").read_bytes() == b"new"


def test_capture_backup_cleanup_failure_keeps_successful_publication(capture_modules, monkeypatch, tmp_path):
    stage_dataset = capture_modules.controller.CaptureController._stage_dataset
    handoff = sys.modules[stage_dataset.__module__]
    target = tmp_path / "dataset"
    (target / "images").mkdir(parents=True)
    (target / "images" / "old.jpg").write_bytes(b"old")
    remove_tree = handoff.shutil.rmtree

    def locked_backup(path, *args, **kwargs):
        if Path(path).name.startswith(".lfs-colmap-old-"):
            raise PermissionError("Backup is locked")
        return remove_tree(path, *args, **kwargs)

    monkeypatch.setattr(handoff.shutil, "rmtree", locked_backup)
    assert stage_dataset(handoff.Path(target), lambda staging: (staging / "images").mkdir(), overwrite=True) == str(target)
    [backup] = tmp_path.glob(".lfs-colmap-old-*")
    assert (backup / "images" / "old.jpg").read_bytes() == b"old"
    assert list((target / "images").iterdir()) == []


def test_explicit_output_training_does_not_publish_after_scene_change_and_forwards_dropped_masks(
    capture_modules, monkeypatch, tmp_path,
):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    ctrl.capture_path = str(tmp_path / "walk.mp4")
    dropped_mask = tmp_path / "ext_mask.png"
    dropped_mask.write_bytes(b"mask")
    ctrl.dropped_mask_paths = [str(dropped_mask)]
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    target = tmp_path / "explicit_dataset"
    (target / "images").mkdir(parents=True)
    old_image = target / "images" / "old.jpg"
    old_image.write_bytes(b"old")
    generation = 1
    monkeypatch.setattr(module.lf.slam, "_scene_epoch", lambda: generation)
    monkeypatch.setattr(ctrl, "frame_selection_dict", lambda: None)
    validate = Mock()

    def write_export(staging, *_args, **_kwargs):
        (Path(staging) / "images").mkdir()
        (Path(staging) / "images" / "new.jpg").write_bytes(b"new")

    ctrl.session = SimpleNamespace(_validate_dataset_destination=validate, export_colmap=write_export)
    try:
        ctrl.train(output_dir=str(target), overwrite=True)
        ctrl.export_future.result(timeout=5)
        # Worker prepared in staging only; destination is untouched before UI authorization.
        assert old_image.read_bytes() == b"old"
        assert not (target / "images" / "new.jpg").exists()
        generation += 1
        ctrl._poll_handoff()
    finally:
        ctrl.pool.shutdown(wait=True)

    assert old_image.read_bytes() == b"old"
    assert not (target / "images" / "new.jpg").exists()
    assert ctrl.handoff_phase == "ready"
    assert not list(tmp_path.glob(".lfs-colmap-*"))
    assert any(
        len(call.args) >= 2 and str(dropped_mask) in call.args[1]
        for call in validate.call_args_list
    )


def test_picker_handoff_cancellation_discards_cleanly_without_error_state(capture_modules, monkeypatch, tmp_path):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    ctrl.capture_path = str(tmp_path / "walk.mp4")
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    target = tmp_path / "walk_capture_dataset"
    monkeypatch.setattr(module.lf.ui, "open_folder_dialog", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(ctrl, "frame_selection_dict", lambda: None)
    apply_dataset = Mock()

    def prepare(_selection, _generation, *, progress, staging_dir):
        (Path(staging_dir) / "images").mkdir()
        return apply_dataset

    ctrl.session = SimpleNamespace(_prepare_handoff=prepare, _validate_dataset_destination=Mock(), export_colmap=Mock())
    try:
        ctrl.train(choose_destination=True)
        ctrl.handoff_future.result(timeout=5)
        ctrl.dataset_export_cancel.set()
        ctrl._poll_handoff()
    finally:
        ctrl.pool.shutdown(wait=True)

    assert ctrl.handoff_phase == "ready"
    assert ctrl.error == ""
    assert ctrl._handoff_session is None
    assert not target.exists()
    apply_dataset.assert_not_called()


def test_export_dataset_overwrite_replaces_existing_destination(capture_modules, monkeypatch, tmp_path):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    ctrl.capture_path = str(tmp_path / "walk.insv")
    existing = tmp_path / "walk_capture_dataset"
    existing.mkdir()
    (existing / "sparse").mkdir()
    (existing / "sparse" / "old.bin").write_text("old", encoding="utf-8")
    monkeypatch.setattr(ctrl, "frame_selection_dict", lambda: None)
    monkeypatch.setattr(module.lf.ui, "open_folder_dialog", lambda: str(tmp_path), raising=False)
    confirm = Mock()
    monkeypatch.setattr(module.lf.ui, "confirm_dialog", confirm, raising=False)
    ctrl.session = SimpleNamespace(
        _validate_dataset_destination=Mock(),
        export_colmap=lambda path, *_args, **_kwargs: (
            (Path(path) / "sparse").mkdir(),
            (Path(path) / "sparse" / "new.bin").write_text("new", encoding="utf-8"),
        ),
    )

    try:
        ctrl.export_dataset()
        confirm.assert_called_once()
        _, _, buttons, respond = confirm.call_args.args
        respond(buttons[0])
        assert ctrl.export_future is not None
        exported = ctrl.export_future.result(timeout=5)
        ctrl._poll_handoff()
    finally:
        ctrl.pool.shutdown(wait=True)

    assert Path(exported) == existing
    assert (existing / "sparse" / "new.bin").is_file()
    assert not (existing / "sparse" / "old.bin").exists()
    assert ctrl.exported_dataset_dir == str(existing)


def test_capture_handoff_reconciles_auto_steps_scaler_without_clobbering_iterations(capture_modules, monkeypatch):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    reconciled = []

    def reconcile():
        reconciled.append(True)
        params.iterations = 173300

    params = SimpleNamespace(
        has_params=lambda: True,
        iterations=30000,
        set_scaled_iterations=Mock(),
        clear_auto_schedule_manual_override_and_reconcile=reconcile,
    )
    monkeypatch.setattr(module.lf, "optimization_params", lambda: params, raising=False)

    ctrl._set_iteration_budget()

    assert reconciled == [True]
    params.set_scaled_iterations.assert_not_called()
    assert params.iterations == 173300
    assert ctrl.handoff_counts["iterations"] == 173300


def test_slam_handoff_disables_undistortion_before_load(capture_modules, tmp_path):
    lf = capture_modules.lf
    params = SimpleNamespace(has_params=lambda: True, undistort=True)
    lf.optimization_params = lambda: params
    lf.MaskMode = SimpleNamespace(NONE="none")
    lf.BackgroundMode = SimpleNamespace(SOLID_COLOR="solid")
    lf.get_render_settings = lambda: None
    snapshot = []
    lf.load_file = lambda *args, **kwargs: snapshot.append((params.undistort, params.pose_opt))
    panel = Mock(_export_dataset_dir=tmp_path)
    capture_modules.legacy.SlamPanel._poll_export_3dgs(panel)
    assert snapshot == [(False, True)]


@pytest.mark.parametrize(
    ("loaded", "needs_handling", "can_undistort", "expected"),
    [
        (True, False, True, False),
        (False, False, False, False),
        (True, True, True, True),
        (True, True, False, False),
    ],
    ids=["native", "no_cameras", "needs_undistort", "invalid_calibration"],
)
def test_capture_handoff_trains_native_lenses_without_undistort(
    capture_modules, monkeypatch, loaded, needs_handling, can_undistort, expected
):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    params = SimpleNamespace(has_params=lambda: True, gut=True, undistort=True, pose_opt=False)
    scene = SimpleNamespace(
        get_active_cameras=lambda: [object()] if loaded else [],
        has_active_distorted_cameras=lambda: needs_handling,
        can_undistort_active_cameras=lambda: can_undistort,
    )
    for attr, val in (
        ("optimization_params", lambda: params),
        ("get_scene", lambda: scene),
        ("get_render_settings", lambda: None),
        ("MaskMode", SimpleNamespace(NONE="none")),
    ):
        monkeypatch.setattr(module.lf, attr, val, raising=False)
    order = []
    monkeypatch.setattr(ctrl, "_set_iteration_budget", lambda: order.append((params.gut, params.undistort, params.pose_opt)))
    for name in ("loaded_bounds", "open_training_tab", "touch"):
        monkeypatch.setattr(ctrl, name, lambda: None)
    ctrl.final_bounds = None
    ctrl.settle = {"t0": 0.0, "framed_at": None, "rechecked": False}

    ctrl._configure_training_params_for_handoff(has_masks=False)
    assert params.undistort is False
    ctrl._settle_view()

    assert order == [(False, expected, True)]
    assert ctrl.handoff_phase == "handed_off"


@pytest.mark.parametrize(
    ("source_kind", "expected"),
    [("lidar_rig_mcap", (False, False, True, True)), ("video", (False, False, True, False))],
    ids=["lidar_profile", "sfm_profile"],
)
def test_capture_handoff_lidar_profile_on_native_fisheyes_stays_trainable(
    capture_modules, monkeypatch, source_kind, expected
):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    ctrl.source_kind = source_kind
    params = SimpleNamespace(
        has_params=lambda: True, gut=True, undistort=False, pose_opt=False,
        surface_consistent_depth=False, training_profile="sfm", mask_mode=None, bg_mode=None,
    )
    params.apply_training_profile = lambda name: (
        setattr(params, "training_profile", name),
        setattr(params, "surface_consistent_depth", name == "lidar"),
    )
    scene = SimpleNamespace(
        get_active_cameras=lambda: [SimpleNamespace(has_distortion=True)] * 2,
        has_active_distorted_cameras=lambda: False,
        has_active_native_non_pinhole_cameras=lambda: True,
    )
    for attr, val in (
        ("optimization_params", lambda: params),
        ("get_scene", lambda: scene),
        ("get_render_settings", lambda: None),
        ("MaskMode", SimpleNamespace(IGNORE="ignore", NONE="none")),
    ):
        monkeypatch.setattr(module.lf, attr, val, raising=False)

    ctrl._configure_training_params_for_handoff(has_masks=False)
    ctrl._configure_lens_params_for_handoff()

    assert (params.gut, params.undistort, params.pose_opt, params.surface_consistent_depth) == expected


def test_reset_prevents_publication_of_a_pending_export(capture_modules, monkeypatch, tmp_path):
    module = capture_modules.controller
    studio = module.CaptureController()
    studio.slam_phase = "done"
    studio.handoff_phase = "ready"
    studio.capture_path = str(tmp_path / "source.mp4")
    monkeypatch.setattr(studio, "frame_selection_dict", lambda: None)
    monkeypatch.setattr(module.lf.ui, "open_folder_dialog", lambda: str(tmp_path), raising=False)
    started, release = Event(), Event()

    def write_dataset(path, *_args, **_kwargs):
        (Path(path) / "sparse").mkdir()
        started.set()
        assert release.wait(timeout=5)

    studio.session = SimpleNamespace(_validate_dataset_destination=Mock(), export_colmap=write_dataset)
    try:
        studio.export_dataset()
        future = studio.export_future
        assert started.wait(timeout=5)
        studio.reset()
        release.set()
        with pytest.raises(CancelledError):
            future.result(timeout=5)
    finally:
        release.set()
        studio.pool.shutdown(wait=True)

    assert list(tmp_path.iterdir()) == []


def test_training_disk_fallback_does_not_replace_an_export(capture_modules, monkeypatch, tmp_path):
    module = capture_modules.controller
    studio = module.CaptureController()
    studio.slam_phase = "done"
    studio.handoff_phase = "ready"
    studio.capture_path = str(tmp_path / "source.mp4")
    monkeypatch.delenv("LFS_CAPTURE_EXPORT_DIR", raising=False)
    monkeypatch.setattr(studio, "_configure_training_params_for_handoff", Mock())
    monkeypatch.setattr(studio, "_sync_timeline_dock", Mock())
    monkeypatch.setattr(module.lf, "load_file", Mock(), raising=False)

    existing = tmp_path / "source_capture_dataset"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("unchanged", encoding="utf-8")
    studio.exported_dataset_dir = str(existing)

    selection = {"sharp_only": True}
    monkeypatch.setattr(studio, "frame_selection_dict", lambda: selection)
    placement = tuple(float(i) for i in range(16))
    publisher = Mock(return_value=placement)
    studio.publisher = SimpleNamespace(dataset_output_transform=publisher)

    def write_dataset(path, _budget, frame_selection, *, output_transform, binary, undistort, **_kwargs):
        assert binary is True and undistort is False
        assert frame_selection == selection
        assert output_transform == placement
        (Path(path) / "sparse").mkdir()

    studio.session = SimpleNamespace(
        _prepare_handoff=Mock(side_effect=RuntimeError("handoff failed")),
        _validate_dataset_destination=Mock(),
        export_colmap=write_dataset,
    )
    try:
        studio.train()
        assert studio.handoff_future.exception(timeout=5) is not None
        monkeypatch.setattr(studio, "frame_selection_dict", lambda: {"sharp_only": False})
        publisher.return_value = None
        studio.dataset_export_format = "txt"
        studio.dataset_export_undistort = True
        studio._poll_handoff()
        studio.export_future.result(timeout=5)
        studio._poll_handoff()
    finally:
        studio.pool.shutdown(wait=True)

    assert studio.handoff_phase == "loading"
    assert studio.exported_dataset_dir == ""
    assert Path(studio.dataset_dir) == existing.with_name(existing.name + "_2")
    assert module.lf.load_file.call_args.args == (studio.dataset_dir,)
    assert sentinel.read_text(encoding="utf-8") == "unchanged"
    publisher.assert_called_once_with()


def test_invalid_dataset_placement_does_not_retry_disk_export(capture_modules, monkeypatch, tmp_path):
    lf = capture_modules.lf
    ctrl = capture_modules.controller.CaptureController()
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    ctrl.capture_path = str(tmp_path / "source.mp4")
    monkeypatch.delenv("LFS_CAPTURE_EXPORT_DIR", raising=False)
    monkeypatch.setattr(lf.ui, "tr", lambda key: "Export failed: {error}" if key == "capture.err_export_failed" else key)
    placement = (2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    ctrl.publisher = SimpleNamespace(dataset_output_transform=lambda: placement)
    export = Mock()
    prepare = Mock(side_effect=ValueError("Invalid dataset placement"))
    ctrl.session = SimpleNamespace(_prepare_handoff=prepare, export_colmap=export)
    try:
        ctrl.train()
        assert isinstance(ctrl.handoff_future.exception(timeout=5), ValueError)
        ctrl._poll_handoff()
        assert ctrl.handoff_phase == ctrl.status[5] == "error"
        assert ctrl.error == "Export failed: Invalid dataset placement"
        assert ctrl.handoff_future is None and ctrl.export_future is None
        assert ctrl._handoff_session is None and ctrl._handoff_scene_generation is None
    finally:
        ctrl.pool.shutdown(wait=True)
    assert prepare.call_args.kwargs["output_transform"] == placement
    export.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("apply_value_error", [False, True])
def test_training_disk_fallback_accepts_scene_clear_by_apply(capture_modules, monkeypatch, tmp_path, apply_value_error):
    lf = capture_modules.lf
    ctrl = capture_modules.controller.CaptureController()
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    ctrl.capture_path = str(tmp_path / "source.mp4")
    monkeypatch.delenv("LFS_CAPTURE_EXPORT_DIR", raising=False)
    monkeypatch.setattr(ctrl, "_configure_training_params_for_handoff", Mock())
    monkeypatch.setattr(ctrl, "_sync_timeline_dock", Mock())
    monkeypatch.setattr(lf, "load_file", Mock(), raising=False)
    placement = ((1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                  0.0, 0.0, 1.0, 0.0, 3.0, 2.0, 4.0, 1.0) if apply_value_error else None)
    publisher = Mock(return_value=placement)
    ctrl.publisher = SimpleNamespace(dataset_output_transform=publisher)

    def rejected_apply():
        monkeypatch.setattr(lf.slam, "_scene_epoch", lambda: 2)
        publisher.return_value = tuple(float(i) for i in range(16))
        error = ValueError if apply_value_error else RuntimeError
        raise error("Apply failed after clearing scene")

    def export(path, *_args, **kwargs):
        assert kwargs.get("output_transform") == placement
        (Path(path) / "sparse").mkdir()

    ctrl.session = SimpleNamespace(
        _prepare_handoff=Mock(return_value=rejected_apply),
        _validate_dataset_destination=Mock(),
        export_colmap=export,
    )
    try:
        ctrl.train()
        ctrl.handoff_future.result(timeout=5)
        ctrl._poll_handoff()
        assert ctrl.handoff_phase == "exporting"
        ctrl.export_future.result(timeout=5)
        ctrl._poll_handoff()
    finally:
        ctrl.pool.shutdown(wait=True)

    lf.load_file.assert_called_once()
    assert ctrl.handoff_phase == "loading"
    assert ctrl.session is not None
    publisher.assert_called_once_with()


@pytest.mark.parametrize("fails", [False, True])
def test_training_handoff_ignores_result_after_scene_switch(capture_modules, monkeypatch, fails):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    apply_dataset = Mock()
    prepare = Mock(return_value=apply_dataset, side_effect=RuntimeError("prepare failed") if fails else None)
    export = Mock()
    ctrl.session = SimpleNamespace(_prepare_handoff=prepare, export_colmap=export, _validate_dataset_destination=Mock())
    try:
        ctrl.train()
        pending = ctrl.handoff_future
        pending.exception(timeout=5)
        monkeypatch.setattr(capture_modules.lf.slam, "_scene_epoch", lambda: 2)
        ctrl._poll_handoff()
    finally:
        ctrl.pool.shutdown(wait=True)
    prepare.assert_called_once()
    assert prepare.call_args.args[1] == 1
    apply_dataset.assert_not_called()
    export.assert_not_called()
    assert ctrl.handoff_phase == "ready"
    assert ctrl.handoff_future is None
    assert ctrl.session is not None


def test_capture_empty_timeline_cannot_start_transport(capture_modules, monkeypatch):
    state = SimpleNamespace(loading=False, source=None, frame_count=0, step=Mock(), touch=Mock())
    monkeypatch.setattr(capture_modules.controller, "get", lambda: state)
    panel = capture_modules.timeline.CaptureTimelinePanel()

    panel._toggle_play()
    panel._step_frame(1)

    assert not panel._can_transport(state)
    assert not panel._playing
    state.step.assert_not_called()
    state.touch.assert_not_called()


def test_capture_sam_tracking_keeps_lens_jobs_and_windows_per_clip(capture_modules, monkeypatch, tmp_path):
    module = capture_modules.controller
    studio = module.CaptureController()
    studio.source = SimpleNamespace(clip_index_for_frame=lambda frame: int(frame >= 4))
    studio.frame_count = 8
    studio.frame_times = list(range(8))
    studio.clips = [{"start_frame": 0, "frame_count": 4}, {"start_frame": 4, "frame_count": 4}]
    studio.slam_phase = "ready"
    studio.sam.close = Mock()
    left_job = Mock()
    right_job = Mock()
    launch = Mock(side_effect=(left_job, right_job))
    monkeypatch.setattr(module.lf.capture, "mask_range", launch, raising=False)
    monkeypatch.setattr(module, "_work_root", lambda: str(tmp_path))
    studio.sam_points = {(0, 1): [(0.3, 0.4, True)], (0, 5): [(0.6, 0.4, True)]}
    studio.sam_seeds = {0: (0, 1), 1: (0, 5)}

    studio.frame = 1
    assert studio.apply_mask_range(frame_window=(0, 7))
    assert launch.call_args.kwargs["frame_window"] == (0, 3)
    studio._active_range_job = None

    studio.frame = 5
    assert studio.apply_mask_range()
    assert launch.call_args.kwargs["frame_window"] == (4, 7)
    assert studio.mask_range_jobs == {(0, 0): left_job, (1, 0): right_job}


def test_capture_source_edits_preserve_external_masks_indexed_by_frame(capture_modules, tmp_path):
    cls = capture_modules.controller.CaptureController
    state = cls.__new__(cls)
    state.stage = 1
    state.clips = [{"path": "b.insv"}, {"path": "a.insv"}]
    state.video_paths = ["unresolved-folder"]
    state.calibration_path = ""
    state.can_edit_videos = Mock(return_value=True)
    state.open = Mock()
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    state.dropped_mask_paths = [str(mask_dir)]
    state.move_video(1, 0)
    state.remove_video(0)
    state.open.assert_not_called()

    state.remove_video(1)
    state.open.assert_called_once_with("b.insv", calibration_path="",
                                       mask_paths=[str(mask_dir)], video_paths_only=True)
    state.open.reset_mock()

    static_mask = str(tmp_path / "lens.png")
    state.dropped_mask_paths = [static_mask]
    state.move_video(1, 0)
    state.open.assert_called_once_with(["a.insv", "b.insv"], calibration_path="",
                                       mask_paths=[static_mask], video_paths_only=True)


@pytest.mark.parametrize("mode", ["range", "mask"])
def test_capture_timeline_hands_continuous_playback_to_the_next_clip(capture_modules, monkeypatch, mode):
    transport = Mock()
    transport.has_pending_seek.return_value = False
    transport.snapshot.return_value = SimpleNamespace(revision=0)
    capture_modules.lf.slam = SimpleNamespace(RecordingPlayback=lambda: transport)
    state = SimpleNamespace(
        source=SimpleNamespace(nearest_frame=lambda *_: 0),
        loading=False,
        source_kind="video",
        timeline_mode=mode,
        stage=3 if mode == "mask" else 2,
        slam_phase="ready",
        frame_times=[0.0, 1.9, 2.0, 3.0],
        mask_review_span=lambda index=None: (0, 2) if index in (None, 0) else (2, 4),
        mask_frame_is_kept=lambda _: True,
        playhead=0.5,
        range_in=0.0,
        range_out=3.0,
        clips=[{"path": "a.mp4", "start_time": 0.0}, {"path": "b.mp4", "start_time": 2.0}],
        frame=0,
        frame_count=90,
        frame_preview_revision=0,
        request_frame_decode=Mock(),
        touch=Mock(),
    )
    state.active_clip_index = lambda: int(state.playhead >= 2.0)
    state.seek = Mock(side_effect=lambda time, **_kw: setattr(state, "playhead", time))
    monkeypatch.setattr(capture_modules.controller, "get", lambda: state)
    panel = capture_modules.timeline.CaptureTimelinePanel()

    panel._toggle_play()
    transport.open.assert_called_once_with("a.mp4", width=320, allow_proxy=True, color_transform="original")
    transport.seek.assert_called_once_with(0.5)
    transport.play.assert_called_once()

    transport.snapshot.return_value = SimpleNamespace(
        error="", loading=False, lens_count=1, timestamp=1.9, finished=mode == "range", revision=1,
    )
    panel._poll_transport(state)
    transport.open.assert_called_with("b.mp4", width=320, allow_proxy=True, color_transform="original")
    transport.seek.assert_called_with(0.0)
    assert state.playhead == 2.0
    state.request_frame_decode.assert_not_called()

    transport.snapshot.return_value = SimpleNamespace(
        error="", loading=False, lens_count=1, timestamp=1.0, finished=False, revision=2,
    )
    panel._poll_transport(state)
    assert state.playhead == state.range_out
    transport.pause.assert_called_once()
    state.request_frame_decode.assert_called_once_with(state.frame)


@pytest.mark.parametrize("manual_override", [False, True])
def test_capture_timeline_only_forces_manually_selected_panorama(capture_modules, manual_override):
    playback = Mock()
    clip = {"path": "sphere.mp4", "projection": "equirectangular"}
    expected = {"width": 320, "allow_proxy": True, "color_transform": "original"}
    if manual_override:
        clip["assume_equirectangular"] = True
        expected["assume_equirectangular"] = True

    capture_modules.timeline.CaptureTimelinePanel._open_clip_playback(playback, clip, 320, "original")

    playback.open.assert_called_once_with(clip["path"], **expected)
    playback._open_packed_fisheye.assert_not_called()


def test_capture_transport_open_failure_requests_exact_preview(capture_modules, monkeypatch):
    transport = Mock()
    transport.open.side_effect = RuntimeError("cannot open clip")
    capture_modules.lf.slam = SimpleNamespace(RecordingPlayback=lambda: transport)
    state = SimpleNamespace(
        source=object(), clips=[{"path": "clip.insv", "start_time": 0.0}],
        frame=3, frame_times=[0.0, 0.04, 0.08, 0.12], playhead=0.1, active_clip_index=lambda: 0,
        seek=Mock(), pool=Mock(), request_frame_decode=Mock(), touch=Mock(),
    )
    monkeypatch.setattr(capture_modules.controller, "get", lambda: state)
    panel = capture_modules.timeline.CaptureTimelinePanel()

    panel._seek_transport(state, 0.1)

    state.request_frame_decode.assert_called_once_with(3)
    state.pool.submit.assert_called_once_with(transport.close)
    assert panel._transport is None


def test_capture_timeline_visibility_hide_closes_transport(capture_modules, monkeypatch):
    transport = Mock()
    source = object()
    state = SimpleNamespace(
        source=source,
        loading=False,
        frame=7,
        displayed=(2, "old", None),
        pool=Mock(),
        request_frame_decode=Mock(),
    )
    monkeypatch.setattr(capture_modules.controller, "get", lambda: state)
    panel = capture_modules.timeline.CaptureTimelinePanel()
    panel._transport = transport
    panel._transport_source = source
    panel._playing = True

    panel.on_visibility_changed(False)

    assert panel._transport is None
    assert not panel._playing
    transport.pause.assert_called_once_with()
    state.pool.submit.assert_called_once_with(transport.close)
    state.request_frame_decode.assert_called_once_with(7)


@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_device_hud_contains_text_in_narrow_viewport(capture_modules, monkeypatch, scale):
    module = capture_modules.hud
    panel = module.CaptureHudOverlay()
    colors = dict.fromkeys(("border", "primary", "text", "text_dim"), (1, 1, 1))
    state = SimpleNamespace(
        capture_path="capture.mcap", handoff_phase="ready", slam_phase="ready",
        source_kind="tersus_mcap", metadata={}, palette=lambda: colors, timeline_visible=True,
    )
    monkeypatch.setattr(module.controller_mod, "get", lambda: state)
    monkeypatch.setattr(module.lf.ui, "is_bottom_dock_collapsed", lambda: False, raising=False)
    monkeypatch.setattr(panel, "_lines", lambda _: (
        "Device preview  |  not yet refined", "colorized-realtime.las  6.3 M points  |  236 m path",
    ))
    text = []
    plate = []
    measure = lambda value: (len(value) * 7 * scale, 16 * scale)
    ui = SimpleNamespace(
        get_viewport_pos=lambda: (0, 0), get_viewport_size=lambda: (350, 160),
        calc_text_size=measure, draw_rect_rounded_filled=lambda *args: plate.append(args),
        draw_rect_rounded=lambda *args: None,
        draw_text=lambda x, y, value, _color: text.append((x, y, value)),
    )
    panel.draw(ui)
    assert len(plate) == 1
    assert len(text) == 3
    assert plate[0][2] <= 350
    assert all(x + measure(value)[0] <= plate[0][2] for x, _, value in text)
    assert all(b[1] >= a[1] + measure(a[2])[1] for a, b in zip(text, text[1:]))
    assert text[-1][2].endswith("...")


def test_hud_reads_live_kf_and_loops_without_timeline_or_shown_state(capture_modules):
    hud = capture_modules.hud.CaptureHudOverlay
    ctrl = capture_modules.controller.CaptureController()
    assert not hasattr(ctrl, "shown"), "stale s.shown indirection must stay removed"

    # Simulate live video SLAM with timeline closed (no timeline panel ever invoked).
    s = SimpleNamespace(
        slam_phase="running",
        source_kind="video",
        preview_cloud=False,
        loading=False,
        stage=4,
        frame_count=900,
        duration=30.0,
        clips=[{"index": i} for i in range(5)],
        video_paths=[f"/tmp/v{i}.mp4" for i in range(5)],
        peak={},
        fit_chip=lambda: ("Reproj", "1.1 px"),
        kept_count=lambda: 900,
        mask_summary=lambda: "None",
        snap={
            "state": "Tracking",
            "timestamp": 12.5,
            "duration": 30.0,
            "video_count": 5,
            "active_video_index": 2,
            "keyframes": 147,
            "loop_closures": 4,
            "map_points": 42000,
            "processing_ms": 18.0,
            "lidar_rmse_m": 0.0,
        },
    )

    line1, line2 = hud._lines(s)
    assert "Video 3/5" in line1
    assert "KF 147" not in line2
    assert "Loops 4" not in line2
    assert "18 ms/frame" not in line2
    assert "ms/scan" not in line2
    assert line2 == ""

    # Advance active video in snap and verify HUD reflects it immediately with zero timeline involvement.
    s.snap["keyframes"] = 212
    s.snap["loop_closures"] = 9
    s.snap["active_video_index"] = 4
    line1, line2 = hud._lines(s)
    assert "Video 5/5" in line1
    assert line2 == ""

    # Exceptional tracking loss surfaces a clear warning on line 2.
    s.snap["state"] = "Lost"
    _, line2_lost = hud._lines(s)
    assert line2_lost != ""
    s.snap["state"] = "Tracking"

    # Finishing video SLAM says "global BA", never "visual-LiDAR BA".
    s.slam_phase = "finishing"
    _, line2 = hud._lines(s)
    assert "global BA" in line2
    assert "visual-LiDAR BA" not in line2

    # LiDAR SLAM keeps "visual-LiDAR BA" on finishing and stays calm without ms/scan while running.
    s.source_kind = "tersus_mcap"
    _, line2_lidar_fin = hud._lines(s)
    assert "visual-LiDAR BA" in line2_lidar_fin
    s.slam_phase = "running"
    _, line2_lidar_run = hud._lines(s)
    assert "ms/scan" not in line2_lidar_run

    # Ready stage shows multi-video count.
    s.slam_phase = "ready"
    s.source_kind = "video"
    s.stage = 1
    line1_ready, _ = hud._lines(s)
    assert "5 videos" in line1_ready


def test_multi_video_controller_pick_add_remove_and_size(capture_modules, tmp_path):
    ctrl_mod = capture_modules.controller
    rail_mod = capture_modules.rail
    fake_lf = capture_modules.lf

    files = []
    for name in ("clip_10.mp4", "clip_2.mp4", "clip_1.mp4", "clip_3.mp4", "clip_4.mp4"):
        p = tmp_path / name
        p.write_bytes(b"0" * 1024)
        files.append(str(p))

    ctrl = ctrl_mod.CaptureController()
    ctrl.open = Mock()

    # 1. Multi-file picker sorts naturally and passes all 5 paths.
    fake_lf.ui.open_slam_capture_files_dialog.return_value = files
    ctrl.pick_file()
    ctrl.open.assert_called_once()
    opened = ctrl.open.call_args.args[0]
    assert [Path(p).name for p in opened] == [
        "clip_1.mp4", "clip_2.mp4", "clip_3.mp4", "clip_4.mp4", "clip_10.mp4"
    ]

    # 2. add_videos deduplicates existing clips, drops .mcap, and merges new clips.
    extra = tmp_path / "clip_11.mp4"
    extra.write_bytes(b"0" * 2048)
    mcap = tmp_path / "scan.mcap"
    mcap.write_bytes(b"0" * 512)
    ctrl.open.reset_mock()
    ctrl.slam_phase = "ready"
    ctrl.source_kind = "video"
    ctrl.video_paths = list(opened)
    ctrl.capture_path = opened[0]
    fake_lf.ui.open_slam_capture_files_dialog.return_value = [opened[1], str(mcap), str(extra)]
    ctrl.add_videos()
    ctrl.open.assert_called_once()
    merged = ctrl.open.call_args.args[0]
    assert len(merged) == 6
    assert Path(merged[-1]).name == "clip_11.mp4"
    assert all(Path(p).suffix != ".mcap" for p in merged)

    # 3. remove_video removes the chosen index and collapses to single path when 1 remains.
    ctrl.open.reset_mock()
    ctrl.video_paths = list(merged)
    ctrl.remove_video(2)
    removed = ctrl.open.call_args.args[0]
    assert len(removed) == 5
    assert "clip_3.mp4" not in [Path(p).name for p in removed]

    ctrl.open.reset_mock()
    ctrl.video_paths = merged[:2]
    ctrl.remove_video(0)
    assert ctrl.open.call_args.args[0] == merged[1]

    # Removing a leading clip would shift external per-frame mask indices.
    ctrl.open.reset_mock()
    ctrl.video_paths = merged[:2]
    mask_dir = tmp_path / "frame-masks"
    mask_dir.mkdir()
    ctrl.dropped_mask_paths = [str(mask_dir)]
    ctrl.remove_video(0)
    ctrl.open.assert_not_called()
    ctrl.remove_video(1)
    ctrl.open.assert_called_once_with(merged[0], calibration_path="",
                                     mask_paths=[str(mask_dir)], video_paths_only=True)
    ctrl.dropped_mask_paths = []

    # Refuses removal while SLAM is running.
    ctrl.open.reset_mock()
    ctrl.slam_phase = "running"
    ctrl.video_paths = merged[:3]
    ctrl.remove_video(0)
    ctrl.open.assert_not_called()

    # 4. Rail total disk size sums across ALL clips in video_paths.
    ctrl.slam_phase = "ready"
    ctrl.video_paths = [str(tmp_path / "clip_1.mp4"), str(tmp_path / "clip_2.mp4"), str(extra)]
    ctrl.capture_path = ctrl.video_paths[0]
    rail_mod.controller_mod.get = lambda: ctrl
    panel = rail_mod.CaptureRailPanel()
    # 1024 + 1024 + 2048 = 4096 bytes = 4 KB
    assert panel._fact_size() == "4 KB"

    # 5. active_clip_index clamps out-of-range values returned by C++ safely.
    ctrl.clips = [{"start_frame": 0, "frame_count": 10}, {"start_frame": 10, "frame_count": 10}]
    ctrl.source = SimpleNamespace(clip_index_for_frame=lambda _f: 999)
    assert ctrl.active_clip_index() == 1
    ctrl.source = SimpleNamespace(clip_index_for_frame=lambda _f: -5)
    assert ctrl.active_clip_index() == 0


def test_unreadable_legacy_preferences_never_publish_defaults(tmp_path, monkeypatch):
    from lfs_plugins.capture import preferences as prefs

    monkeypatch.setenv("LFS_RESOLVED_DATA_DIR", str(tmp_path))
    legacy = tmp_path / "capture_studio.json"
    current = tmp_path / "capture.json"
    original = json.dumps({"slam_work_directory": "kept", "use_legacy_windows": True})
    legacy.write_text(original)

    def denied(*args, **kwargs):
        raise PermissionError("access denied")

    with monkeypatch.context() as blocked:
        blocked.setattr(type(legacy), "read_text", denied)
        assert not prefs.use_legacy_windows()
        assert prefs.slam_work_directory() == ""
        assert not current.exists()
        for update, value in ((prefs.set_slam_work_directory, "new"),
                              (prefs.set_use_legacy_windows, False),
                              (prefs.record_recent_capture, "clip.mp4")):
            with pytest.raises(OSError):
                update(value)
            assert not current.exists()

    assert legacy.read_text() == original
    assert prefs.use_legacy_windows()
    assert prefs.slam_work_directory() == "kept"
    assert json.loads(current.read_text())["slam_work_directory"] == "kept"


def test_legacy_preferences_migrate_to_capture_json(tmp_path, monkeypatch):
    from lfs_plugins.capture import preferences as prefs

    monkeypatch.setenv("LFS_RESOLVED_DATA_DIR", str(tmp_path))
    legacy = tmp_path / "capture_studio.json"
    legacy.write_text(json.dumps({
        "use_legacy_windows": True,
        "recent_captures": ["/tmp/sample_a.mp4", "/tmp/sample_b.mp4"],
    }), encoding="utf-8")

    loaded = prefs.read_preferences()
    assert loaded["use_legacy_windows"] is True
    assert loaded["recent_captures"] == ["/tmp/sample_a.mp4", "/tmp/sample_b.mp4"]
    assert (tmp_path / "capture.json").is_file()


def test_filmstrip_retries_the_fast_seek_after_one_failure(capture_modules):
    fallback = object()
    fresh = object()
    first, second = Mock(), Mock()
    first.snapshot.side_effect = [
        SimpleNamespace(revision=1), SimpleNamespace(revision=2, error="seek failed"),
    ]
    second.snapshot.side_effect = [
        SimpleNamespace(revision=1),
        SimpleNamespace(revision=1),
        SimpleNamespace(revision=2, error="", lens_count=1, loading=False,
                        preview=[Mock(cpu=Mock(return_value=fresh))]),
    ]
    first.has_pending_seek.return_value = second.has_pending_seek.return_value = False
    capture_modules.lf.slam = SimpleNamespace(RecordingPlayback=Mock(side_effect=[first, second]))
    source = Mock()
    source.clip_index_for_frame.return_value = 0
    source.nearest_frame.side_effect = lambda _lens, ts: ts
    source.read_preview.return_value = fallback
    panel = capture_modules.timeline.CaptureTimelinePanel

    samples = list(panel._film_samples(source, [{"path": "clip.insv", "start_time": 0}],
                                       1, [(0, 0.1), (1, 0.5)], Event()))

    assert samples == [(0, [fallback]), (1, [fresh])]
    second.seek.assert_called_once_with(0.5, approximate=True)
    source.read_preview.assert_called_once_with(0, 0.1, 160, color_transform="original")
    first.close.assert_called_once()
    second.close.assert_called_once()


def test_timeline_filmstrip_cache_invalidates_when_projection_is_forced(capture_modules, tmp_path):
    path = tmp_path / "clip.mp4"
    path.touch()
    clip = {"path": str(path)}
    state = SimpleNamespace(source=object(), source_kind="video", clips=[clip], lens_count=1)
    panel = capture_modules.timeline.CaptureTimelinePanel()
    panel._sync_film_source(state)
    flat = panel._film_clips[clip["path"]]
    panel._film_cache[(flat, 0)] = "flat thumbnail"

    state.source = object()
    clip["assume_equirectangular"] = True
    panel._sync_film_source(state)

    assert panel._film_clips[clip["path"]] != flat
    assert not panel._film_cache


def test_timeline_filmstrip_cache_invalidates_when_source_changes(capture_modules):
    tl_mod = capture_modules.timeline
    panel = tl_mod.CaptureTimelinePanel()
    src_a = SimpleNamespace(read_preview=Mock(return_value=None))
    src_b = SimpleNamespace(read_preview=Mock(return_value=None))
    s = SimpleNamespace(
        source=src_a,
        timeline_mode="range",
        clips=[],
        source_kind="images",
        loading=False,
        lens_count=2,
        frame_count=10,
        frame_times=[float(i) for i in range(10)],
        duration=10.0,
        capture_path="/tmp/same_path_clip0.mp4",
        pool=Mock(),
        post=Mock(),
    )
    panel._ensure_film(s, 8)
    canceled = panel._film_cancel
    panel._film = [(0, "stale_thumb")]
    panel._film_n = 8
    panel._lane_keys["film"] = (200, 24, 1, 8, 8)
    s.source = src_b
    res = panel._ensure_film(s, 8)
    assert res is None
    assert panel._film is None
    assert panel._film_n == 8
    assert panel._film_source is src_b
    assert "film" not in panel._lane_keys
    assert canceled.is_set()
    assert s.pool.submit.call_count == 2


def test_mask_timeline_uses_kept_clip_bounds_for_clock_filmstrip_and_playback(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    panel = capture_modules.timeline.CaptureTimelinePanel()
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    ctrl.source = SimpleNamespace(nearest_frame=lambda _, time: round(time),
                                  clip_index_for_frame=lambda frame: frame // 10,
                                  select_frames=lambda rng: [i for i in range(20)
                                                             if rng.in_time <= i <= rng.out_time
                                                             and i not in rng.excluded_spans])
    ctrl.frame_times = list(range(20))
    ctrl.frame_count = 20
    ctrl.duration = 20
    ctrl.clips = [
        {"path": "excluded.mp4", "start_frame": 0, "frame_count": 10},
        {"path": "kept.mp4", "start_frame": 10, "frame_count": 10},
    ]
    ctrl.capture_range = SimpleNamespace(
        in_time=12, out_time=16, excluded_spans=[14],
        is_time_kept=lambda time: 12 <= time <= 16 and time != 14,
    )
    ctrl.request_frame_decode = Mock()
    ctrl._update_coverage = Mock()
    ctrl.status[2] = ctrl.status[3] = "ready"
    panel._film_clips = {"kept.mp4": "fingerprint"}

    ctrl.open_stage(3)

    assert ctrl.frame == 12
    assert panel._view(ctrl) == (12, 16)
    assert panel._time_text() == "00:00.0 / 00:04.0"
    assert panel._clip_playback_window(ctrl, 0) is None
    assert panel._clip_playback_window(ctrl, 1) == (12, 16, True)
    first_key, start, end = panel._film_sampling_view(ctrl)
    assert (start, end) == (12, 16)

    ctrl.seek(14)
    assert ctrl.frame == 13
    panel._step_frame(1)
    assert ctrl.frame == 15
    panel._step_frame(-1)
    assert ctrl.frame == 13
    assert panel._mask_playback_time(ctrl, 14, 1) == 15
    ctrl.frame = 14
    ctrl.mask_tool = "sam"
    ctrl.mask_click(0, 0.3, 0.4)
    assert not ctrl.sam_points

    ctrl.capture_range.in_time, ctrl.capture_range.out_time = 13, 17
    ctrl.range_rev += 1
    second_key, start, end = panel._film_sampling_view(ctrl)
    assert (start, end) == (13, 17)
    assert second_key != first_key

    ctrl.open_stage(2)
    assert panel._view(ctrl) == (10, 19)


def test_timeline_filmstrip_reuses_surviving_clip_after_removal(capture_modules, tmp_path):
    from concurrent.futures import Future

    panel = capture_modules.timeline.CaptureTimelinePanel()
    s = capture_modules.controller.CaptureController()
    s.source = object()
    s.source_kind = "video"
    s.lens_count = 1
    s.timeline_mode = "range"
    s.frame = 2
    s.frame_times = [0.0, 0.5, 1.0, 1.5]
    s.duration = 2.0
    s.pool = Mock()
    first, second = tmp_path / "first.mp4", tmp_path / "second.mp4"
    for path in (first, second):
        path.write_bytes(b"capture")
    original = [{"path": str(first), "start_frame": 0, "frame_count": 2},
                {"path": str(second), "start_frame": 2, "frame_count": 2}]
    s.clips = original.copy()
    job = Future()
    s.pool.submit.return_value = job
    panel._ensure_film(s, 2)
    rows = [[object(), object()]]
    job.set_result(rows)
    assert panel._ensure_film(s, 2) is rows

    s.loading = True
    assert panel._ensure_film(s, 2) is rows
    s.loading = False
    s.source = object()
    s.clips = [dict(original[1], start_frame=0)]
    s.frame = 0
    s.frame_times = [0.0, 0.5]
    s.duration = 1.0
    assert panel._ensure_film(s, 2) is rows
    assert s.pool.submit.call_count == 1
    s.playhead = 0.1
    assert panel._scrub_tile(s, 0, None) is rows[0][0]

    second.write_bytes(b"replacement clip")
    s.source = object()
    s.pool.submit.return_value = Future()
    assert panel._ensure_film(s, 2) is None
    assert s.pool.submit.call_count == 2


def test_file_menu_routes_slam_capture_to_capture_not_legacy():
    package = ModuleType("_file_menu_route_test")
    package.__path__ = [str(ROOT / "src" / "python" / "lfs_plugins")]
    open_capture_mock = Mock()
    open_legacy_mock = Mock()
    fake_lf = SimpleNamespace(
        _has_temporal_capture_manifest=lambda _p: False,
        is_dataset_path=lambda _p: False,
        slam=SimpleNamespace(resolve_capture_path=lambda p: p),
        ui=SimpleNamespace(tr=lambda k: k),
    )
    modules = {
        package.__name__: package,
        f"{package.__name__}.import_panels": SimpleNamespace(open_new_project_panel=Mock(return_value=True)),
        f"{package.__name__}.capture": SimpleNamespace(
            open_capture=open_capture_mock,
            use_legacy_windows=lambda: False,
        ),
        f"{package.__name__}.slam_panel": SimpleNamespace(open_video=open_legacy_mock),
        "lichtfeld": fake_lf,
    }
    with patch.dict(sys.modules, modules):
        fm = importlib.import_module(f"{package.__name__}.file_menu")
        fm._open_dataset_import_checked("/tmp/multi_video_dir")

    open_capture_mock.assert_called_once_with("/tmp/multi_video_dir")
    open_legacy_mock.assert_not_called()


def test_no_capture_studio_branding_remains_in_locales():
    locale_files = sorted(LOCALES.glob("*.json"))
    assert len(locale_files) >= 10
    for path in locale_files:
        raw = path.read_text(encoding="utf-8")
        assert "capture studio" not in raw.lower(), f"Found 'Capture Studio' in {path.name}"
        data = json.loads(raw)
        cap = data["capture"]
        assert "studio_title" not in cap, f"Stale studio_title key in {path.name}"
        for key in ("panel_title", "pick_files", "add_videos", "videos_count"):
            assert key in cap and str(cap[key]).strip(), f"Missing capture.{key} in {path.name}"


def test_embedded_dji_flight_samples_keep_clip_times_without_enabling_gps(lf, tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg is required to mux the timed text fixture")
    cues = tmp_path / "input.srt"
    cues.write_text(
        "1\n00:00:00,000 --> 00:00:00,100\nGPS (0,0,22), H.S 9m/s\n\n"
        "2\n00:00:00,300 --> 00:00:00,550\nGPS (0,0,22), D 1m, H 2m, H.S 3m/s, V.S -4m/s\n\n"
        "3\n00:00:01,100 --> 00:00:01,200\nGPS (0,0,22), D 5m, H 6m, H.S 7m/s, V.S 8m/s\n\n"
        "4\n00:00:01,400 --> 00:00:01,600\nGPS (0,0,22), H.S 10m/s\n",
        encoding="utf-8",
    )
    video = tmp_path / "flight.mp4"
    plain = tmp_path / "plain.mp4"
    ambiguous = tmp_path / "ambiguous.mp4"
    # Only the two cues inside the video interval [0.2, 1.4) belong to this clip.
    subprocess.run(
        [ffmpeg, "-v", "error", "-itsoffset", "0.2", "-f", "lavfi", "-i", "color=size=64x64:rate=10:duration=1.2",
         "-i", str(cues), "-map", "0:v", "-map", "1:s", "-c:v", "mpeg4", "-c:s", "mov_text",
         str(video), "-map", "0:v", "-c:v", "mpeg4", str(plain),
         "-map", "0:v", "-map", "1:s", "-map", "1:s", "-c:v", "mpeg4", "-c:s", "mov_text", str(ambiguous)],
        check=True, timeout=30,
    )
    report = lf.slam.inspect_recording(str(video))
    assert not report.get("has_gps")
    samples = report["dji_flight_samples"]
    assert [s["time_s"] for s in samples] == pytest.approx([0.1, 0.9])
    assert samples[0]["vertical_speed_mps"] == -4
    assert samples[1]["relative_height_m"] == 6
    assert "dji_flight_samples" not in lf.slam.inspect_recording(str(ambiguous))
    multi = lf.slam.inspect_recording([str(video), str(plain)])
    assert "dji_flight_samples" not in multi
    assert multi["clips"][0]["dji_flight_samples"] == samples
    assert "dji_flight_samples" not in multi["clips"][1]


def test_real_capture_source_and_slam_discovery_on_multi_video_folder(lf):
    sfm_dir = ROOT / "data" / "sfm_video"
    if not sfm_dir.is_dir():
        pytest.skip("data/sfm_video test fixture not available")

    discovered = lf.slam.discover_video_files(str(sfm_dir))
    assert len(discovered) >= 2
    assert lf.slam.resolve_capture_path(str(sfm_dir)) == str(sfm_dir)

    for open_arg in (str(sfm_dir), discovered[:2]):
        src = lf.capture.open(open_arg)
        assert src.kind == "video"
        assert src.clip_count == 2
        assert len(src.video_paths) == 2
        clips = src.clips()
        assert len(clips) == 2
        assert clips[0]["start_frame"] == 0
        assert clips[1]["start_frame"] == clips[0]["frame_count"]
        assert clips[0]["frame_count"] > 0 and clips[1]["frame_count"] > 0
        assert src.frame_count(0) == clips[0]["frame_count"] + clips[1]["frame_count"]
        assert src.clip_index_for_frame(0) == 0
        assert src.clip_index_for_frame(clips[1]["start_frame"]) == 1

        times = src.frame_times(0)
        assert len(times) == src.frame_count(0)
        assert times[clips[1]["start_frame"]] > times[clips[0]["frame_count"] - 1]

        # Read real preview frames from BOTH clip 0 and clip 1 (cross-clip decoder switch).
        f0 = src.read_preview(0, 0, 256)
        f1 = src.read_preview(0, clips[1]["start_frame"], 256)
        assert f0 is not None and f0.shape[2] == 3
        assert f1 is not None and f1.shape[2] == 3
        # Back to clip 0 to verify reverse clip switching works cleanly.
        f0_again = src.read_preview(0, 0, 256)
        assert f0_again is not None and f0_again.shape == f0.shape

        report = lf.slam.inspect_recording(open_arg)
        assert report["video_count"] == 2
        assert len(report["video_paths"]) == 2

        remaining_path = src.video_paths[1]
        trimmed = src.without_video(0)
        fresh = lf.capture.open(remaining_path)
        assert src.clip_count == 2
        assert trimmed.video_paths == [remaining_path]
        assert trimmed.metadata() == fresh.metadata()
        assert trimmed.frame_times(0) == fresh.frame_times(0)
        assert trimmed.clip_index_for_frame(0) == 0

        reversed_paths = list(reversed(src.video_paths))
        reordered = src.with_videos(reversed_paths)
        fresh_reordered = lf.capture.open(reversed_paths)
        assert reordered.video_paths == reversed_paths
        assert reordered.metadata() == fresh_reordered.metadata()
        assert reordered.frame_times(0) == fresh_reordered.frame_times(0)


def test_stage4_color_modes_visual_toggles_and_rml_bindings(capture_modules):
    import re
    import xml.etree.ElementTree as ET

    ctrl_mod = capture_modules.controller
    rail_mod = capture_modules.rail
    handoff_mod = importlib.import_module(f"{ctrl_mod.__package__}.handoff")
    capture_modules.lf.ui.is_bottom_dock_collapsed = lambda: False
    ctrl = ctrl_mod.CaptureController()

    # Verify default color mode and state() exposure
    assert ctrl.color_mode == "live_rgb"
    st = ctrl.state()
    assert st["slam_color_mode"] == "live_rgb"
    assert st["slam_cutaway_mode"] == "auto"
    assert isinstance(st["slam_visual_opts"], dict)
    assert st["slam_visual_opts"]["show_trajectory_ribbon"] is True

    # Mock live SLAM publisher and render settings to verify live forwarding
    calls = []
    settings = SimpleNamespace(
        show_camera_frustums=True,
        point_cloud_mode=True,
        voxel_size=0.01,
    )
    ctrl.publisher = SimpleNamespace(
        name="Camera Tracking",
        set_color_mode=lambda m: calls.append(("color", m)),
        set_cutaway_mode=lambda m: calls.append(("cutaway", m)),
        set_visual_options=lambda d: calls.append(("visuals", dict(d))),
        viewport_state=lambda: {"scene_scale_unit": 2.0},
    )
    fake_lf = SimpleNamespace(
        ui=SimpleNamespace(request_redraw=lambda: None, tr=lambda k: k),
        get_render_settings=lambda: settings,
        get_viewport_render_settings=lambda: settings,
    )
    handoff_mod.lf = fake_lf

    ctrl.set_color_mode("lidar")
    assert ctrl.color_mode == "lidar"
    assert ("color", "lidar") in calls

    ctrl.set_color_mode("rgb")
    assert ctrl.color_mode == "rgb"
    assert ("color", "rgb") in calls

    ctrl.set_color_mode("invalid_mode")
    assert ctrl.color_mode == "rgb"  # ignores invalid values

    # Toggling show_camera_frustum must sync both SLAM visual options and scene frustum setting
    init_frustum = ctrl.visual_opts["show_camera_frustum"]
    ctrl.toggle_visual_option("show_camera_frustum")
    assert ctrl.visual_opts["show_camera_frustum"] is (not init_frustum)
    assert settings.show_camera_frustums is (not init_frustum)
    ctrl.toggle_visual_option("show_camera_frustum")
    assert ctrl.visual_opts["show_camera_frustum"] is init_frustum
    assert settings.show_camera_frustums is init_frustum

    # Toggling cutaway cycles auto -> on -> off -> auto and forwards to publisher
    ctrl.toggle_visual_option("cutaway")
    assert ctrl.cutaway_mode == "on"
    assert ("cutaway", "on") in calls
    ctrl.toggle_visual_option("cutaway")
    assert ctrl.cutaway_mode == "off"
    assert ("cutaway", "off") in calls
    ctrl.toggle_visual_option("cutaway")
    assert ctrl.cutaway_mode == "auto"
    assert ("cutaway", "auto") in calls

    # Toggling show_overlays must also hide/restore scene camera frustums cleanly
    assert settings.show_camera_frustums is True
    ctrl.toggle_visual_option("show_overlays")
    assert ctrl.visual_opts["show_overlays"] is False
    assert settings.show_camera_frustums is False
    ctrl.toggle_visual_option("show_overlays")
    assert ctrl.visual_opts["show_overlays"] is True
    assert settings.show_camera_frustums is True

    # Toggling every overlay chip updates visual_opts and forwards to publisher.set_visual_options
    for opt in (
        "show_overlays",
        "show_trajectory_ribbon",
        "show_loop_rings",
        "show_scan_beam",
        "scan_wavefront",
        "show_active_landmarks",
        "show_sighting_rays",
        "sparse_gap_fill",
    ):
        before = ctrl.visual_opts[opt]
        ctrl.toggle_visual_option(opt)
        assert ctrl.visual_opts[opt] is (not before)
        assert calls[-1][0] == "visuals" and calls[-1][1][opt] is (not before)

    # Verify adaptive SLAM voxel_size stays compact across large/small spans and respects manual user override
    ctrl.camera.mode = "idle"  # Must still update point scale even when user manually orbited!
    ctrl._update_slam_camera()
    assert 0.0004 <= settings.voxel_size <= 0.0045
    settings.voxel_size = 0.00123  # User manually edits Point Size slider
    ctrl.voxel_unit = 10.0  # Force scale change threshold
    ctrl._update_slam_camera()
    assert settings.voxel_size == pytest.approx(0.00123)

    # Verify capture_rail.rml is well-formed XML and uses distinct event names without collisions
    rml_path = ROOT / "src" / "visualizer" / "gui" / "rmlui" / "resources" / "capture_rail.rml"
    rml_text = rml_path.read_text(encoding="utf-8")
    ET.fromstring(rml_text)
    events = set(re.findall(r'data-event-click="([^"]+)"', rml_text))
    for expected in (
        "set_color_live_rgb",
        "set_color_rgb",
        "set_color_lidar",
        "toggle_vis_overlays",
        "toggle_vis_traj",
        "toggle_vis_frustum",
        "toggle_vis_loops",
        "toggle_vis_beam",
        "toggle_vis_wavefront",
        "toggle_vis_landmarks",
        "toggle_vis_rays",
        "toggle_vis_gap_fill",
        "toggle_vis_cutaway",
    ):
        assert expected in events, f"Missing Stage 4 RML event {expected}"

    # Bind CaptureRailPanel to a mock RmlUI model and verify EVERY Stage 4 RML event and variable!
    rail_mod.controller_mod.get = lambda: ctrl
    panel = rail_mod.CaptureRailPanel()
    bound_funcs = {}
    bound_events = {}
    mock_handle = SimpleNamespace(dirty=lambda *_: None, dirty_all=lambda: None, update_record_list=lambda *_: None)
    mock_model = SimpleNamespace(
        bind_func=lambda name, fn: bound_funcs.__setitem__(name, fn),
        bind_event=lambda name, fn: bound_events.__setitem__(name, fn),
        bind=lambda name, getter, setter=None: bound_funcs.__setitem__(name, getter),
        bind_record_list=lambda _name: None,
        get_handle=lambda: mock_handle,
    )
    mock_ctx = SimpleNamespace(create_data_model=lambda _name: mock_model)
    panel.on_bind_model(mock_ctx)
    for expected in (
        "set_color_live_rgb",
        "set_color_rgb",
        "set_color_lidar",
        "toggle_vis_overlays",
        "toggle_vis_traj",
        "toggle_vis_frustum",
        "toggle_vis_loops",
        "toggle_vis_beam",
        "toggle_vis_wavefront",
        "toggle_vis_landmarks",
        "toggle_vis_rays",
        "toggle_vis_gap_fill",
        "toggle_vis_cutaway",
    ):
        assert expected in bound_events, f"Unbound Stage 4 RML event {expected}"
    # Clicking color events through RmlUI bindings must flip color_* bindings
    bound_events["set_color_lidar"](None, None, None)
    assert bound_funcs["color_lidar"]() is True and bound_funcs["color_rgb"]() is False
    bound_events["set_color_live_rgb"](None, None, None)
    assert bound_funcs["color_live_rgb"]() is True and bound_funcs["color_lidar"]() is False
    # Drawer button says "Hide options" (not misleading "Hide overlays")
    ctrl.show_visuals = True
    assert "options" in bound_funcs["visuals_btn"]().lower()
    assert "overlay" not in bound_funcs["visuals_btn"]().lower()

    # RmlUI data-binding variables and event names must be strictly disjoint (prevents silent lookup collisions).
    overlap = set(bound_funcs.keys()) & set(bound_events.keys())
    assert not overlap, f"RmlUI event/variable name collision: {overlap}"


def test_close_capture_does_not_delete_unrelated_camera_tracking_node(capture_modules):
    ctrl_mod = capture_modules.controller
    existing_nodes = {"Camera Tracking", "Custom SLAM Track"}
    remove_node = Mock(side_effect=lambda name: existing_nodes.discard(name))
    fake_scene = SimpleNamespace(
        get_node=lambda name: object() if name in existing_nodes else None,
        remove_node=remove_node,
    )
    capture_modules.lf.get_scene = lambda: fake_scene
    capture_modules.lf.ui.set_panel_enabled = lambda *_: None
    capture_modules.lf.ui.get_panel = lambda *_: None

    ctrl = ctrl_mod.CaptureController()
    ctrl.publisher = None
    ctrl.close_capture()
    remove_node.assert_not_called()
    assert "Camera Tracking" in existing_nodes

    # When a publisher IS active, closing removes only the publisher's own node name.
    ctrl.publisher = SimpleNamespace(name="Custom SLAM Track", clear=Mock())
    ctrl.close_capture()
    remove_node.assert_called_once_with("Custom SLAM Track")
    assert "Camera Tracking" in existing_nodes


def test_point_size_and_capture_locale_keys_present_in_all_locales():
    locale_files = sorted(LOCALES.glob("*.json"))
    assert len(locale_files) >= 10
    for path in locale_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        mp = data["main_panel"]
        assert "point_size" in mp and str(mp["point_size"]).strip(), f"Missing main_panel.point_size in {path.name}"
        assert "voxel_size" in mp and str(mp["voxel_size"]).strip(), f"Missing main_panel.voxel_size in {path.name}"
        tt = data["tooltip"]
        assert "point_size" in tt and str(tt["point_size"]).strip(), f"Missing tooltip.point_size in {path.name}"
        cap = data["capture"]
        assert "slam_hide_options" in cap and str(cap["slam_hide_options"]).strip(), (
            f"Missing capture.slam_hide_options in {path.name}"
        )


@pytest.mark.parametrize("training, project, training_data, nodes", [
    (True, False, False, ()),
    (False, True, False, ()),
    (False, False, False, ("Imported dataset",)),
    (False, False, False, ("Capture preview", "Trained splat")),
    (False, False, True, ("Capture preview",)),
])
def test_capture_blocks_start_in_an_occupied_project(capture_modules, training, project, training_data, nodes):
    lf = capture_modules.lf
    lf.is_training_active = lambda: training
    lf.project_has_path = lambda: project
    lf.has_scene = lambda: bool(nodes)
    lf.get_scene = lambda: SimpleNamespace(
        has_training_data=lambda: training_data,
        get_nodes=lambda: [SimpleNamespace(name=name) for name in nodes],
    )
    lf.slam = SimpleNamespace(Session=Mock(), ScenePublisher=Mock())
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.preview_cloud = "Capture preview" in nodes
    ctrl._stop_timeline_transport = Mock()

    ctrl.start_slam()

    assert ctrl.error == "capture.err_slam_prepared_project_open"
    assert ctrl.session is None
    ctrl._stop_timeline_transport.assert_not_called()
    lf.slam.Session.assert_not_called()
    lf.slam.ScenePublisher.assert_not_called()


@pytest.mark.parametrize("phase, editable", [
    ("ready", True), ("stopped", True), ("error", True),
    ("starting", False), ("running", False), ("finishing", False), ("done", False),
])
def test_capture_source_removal_is_available_after_slam_stops(capture_modules, phase, editable):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.source_kind = "video"
    ctrl.slam_phase = phase
    ctrl.video_paths = ["first.mp4", "second.mp4"]
    ctrl.open = Mock()

    assert ctrl.can_remove_video(0) is editable
    ctrl.remove_video(0)
    if editable:
        ctrl.open.assert_called_once_with("second.mp4", calibration_path="",
                                         mask_paths=[], video_paths_only=True)
    else:
        ctrl.open.assert_not_called()


@pytest.mark.parametrize("exclude_all", [False, True])
def test_capture_does_not_start_slam_without_kept_frames_after_skipping_first_clip(
    capture_modules, exclude_all,
):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.video_paths = ["first.mp4", "second.mp4"]
    ctrl.clips = [{"start_frame": i * 2, "frame_count": 2} for i in range(2)]
    ctrl.frame_times = [0.0, 0.5, 1.0, 1.5]
    ctrl._excluded_clips = {0, 1} if exclude_all else {0}
    ctrl.capture_range.is_time_kept = lambda _: False
    ctrl._stop_timeline_transport = Mock()
    capture_modules.lf.slam = SimpleNamespace(Session=Mock())

    ctrl.start_slam()

    assert ctrl.error == "capture.err_slam_empty_range"
    assert ctrl.slam_phase == "ready"
    ctrl._stop_timeline_transport.assert_not_called()
    capture_modules.lf.slam.Session.assert_not_called()


def test_capture_invalid_work_directory_does_not_start_or_tear_down(capture_modules, monkeypatch, tmp_path):
    lf = capture_modules.lf
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.capture_path = str(tmp_path / "source.insv")
    ctrl.slam_work_directory_override = str(tmp_path / "missing")
    ctrl.build_mask_spec = Mock(return_value=None)
    ctrl._project_blocks_capture = Mock(return_value=False)
    ctrl._stop_timeline_transport = Mock()
    ctrl.sam.close = Mock()
    start = Mock()
    validate = Mock(side_effect=RuntimeError("Working directory does not exist"))
    monkeypatch.setattr(lf, "slam", SimpleNamespace(Session=lambda: SimpleNamespace(start=start),
                                                     _validate_work_directory=validate))
    ctrl.start_slam()
    validate.assert_called_once_with(ctrl.slam_work_directory_override)
    start.assert_not_called()
    ctrl._stop_timeline_transport.assert_not_called()
    ctrl.sam.close.assert_not_called()
    assert ctrl.session is None and ctrl.slam_phase == "ready"
    assert ctrl.error


def test_slam_work_directory_persistence_and_cache(tmp_path, monkeypatch, capture_modules):
    prefs = capture_modules.controller.prefs
    monkeypatch.setattr(prefs, "_settings_path", lambda: tmp_path / "capture.json")
    assert prefs.slam_work_directory() == ""
    prefs.set_slam_work_directory(str(tmp_path))
    assert prefs.slam_work_directory() == str(tmp_path)
    assert prefs.read_preferences()["slam_work_directory"] == str(tmp_path)
    prefs.set_slam_work_directory("")
    assert prefs.slam_work_directory() == ""
    assert prefs.read_preferences()["slam_work_directory"] == ""


@pytest.mark.parametrize("excluded", [(), (1,), (0, 1)])
@pytest.mark.parametrize("preview_only", [False, True])
def test_capture_start_slam_passes_bulk_publish_interval_fallback(capture_modules, excluded, preview_only, tmp_path):
    ctrl_mod = capture_modules.controller
    fake_lf = capture_modules.lf

    started_calls = []

    class FakeSession:
        def start(self, target, **kwargs):
            started_calls.append((target, kwargs))

    class FakePublisher:
        name = ""

        def set_color_mode(self, _):
            pass

        def set_cutaway_mode(self, _):
            pass

        def set_visual_options(self, _):
            pass

    fake_lf.slam = SimpleNamespace(_resolve_rig_calibration=lambda *_: {}, Session=FakeSession, ScenePublisher=FakePublisher,
                                     _validate_work_directory=Mock())
    fake_lf.capture.CaptureMaskSpec = lambda: SimpleNamespace()
    fake_lf.ui.set_panel_enabled = lambda *_: None
    fake_lf.ui.set_bottom_dock_collapsed = lambda *_: None
    fake_lf.ui.activate_bottom_dock_tab = lambda *_: None
    fake_lf.ui.set_bottom_dock_height = lambda *_: None

    ctrl = ctrl_mod.CaptureController()
    ctrl.capture_path = "/tmp/sample.insv"
    ctrl.resolved_slam_path = "/tmp/sample.insv"
    ctrl.source = object()
    ctrl.build_mask_spec = lambda: None
    ctrl.slam_work_directory_override = str(tmp_path)
    if preview_only:
        preview = SimpleNamespace(name="Capture preview")
        scene = SimpleNamespace(
            has_training_data=lambda: False,
            get_nodes=lambda: [preview],
            get_node=lambda name: preview if name == preview.name else None,
            remove_node=Mock(),
        )
        fake_lf.has_scene = lambda: True
        fake_lf.get_scene = lambda: scene
        ctrl.preview_cloud = True
    ctrl.video_paths = ["/tmp/sample.insv", "/tmp/second.insv", "/tmp/third.insv"]
    ctrl.clips = [{"start_frame": i * 2, "frame_count": 2} for i in range(3)]
    ctrl.frame_times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    ctrl._excluded_clips = set(excluded)
    ctrl.capture_range.is_time_kept = lambda timestamp: timestamp != 2.0
    ctrl.start_slam()
    if preview_only:
        scene.remove_node.assert_called_once_with("Capture preview")

    assert len(started_calls) == 1
    target, kwargs = started_calls[0]
    assert target == "/tmp/sample.insv"
    fake_lf.slam._validate_work_directory.assert_called_once_with(str(tmp_path))
    assert kwargs["work_directory"] == str(tmp_path)
    assert kwargs["bulk_publish_interval"] == pytest.approx(1.0)
    assert kwargs["videos"] == ctrl.video_paths
    assert kwargs["capture_source"] is ctrl.source
    assert kwargs["capture_range"] is ctrl.capture_range
    assert kwargs.get("auto_order_clips", True) is (not excluded)
    assert kwargs.get("start_time", 0.0) == (2.5 if 0 in excluded else 0.0)


@pytest.mark.parametrize("panorama, hdr_supported, enabled", [
    (False, False, True),
    (False, True, True),
    (False, True, False),
    (True, True, True),
])
def test_single_video_slam_reuses_capture_source(capture_modules, tmp_path, panorama, hdr_supported, enabled):
    ctrl = capture_modules.controller.CaptureController()
    fake_lf = capture_modules.lf
    start = Mock()
    publisher = Mock()
    publisher.name = ""
    fake_lf.slam = SimpleNamespace(
        Session=lambda: SimpleNamespace(start=start),
        ScenePublisher=lambda: publisher,
        _validate_work_directory=Mock(),
    )
    ctrl.source_kind = "video"
    ctrl.capture_path = ctrl.resolved_slam_path = "/tmp/panorama.mp4" if panorama else "/tmp/VID_10_001.insv"
    ctrl.video_paths = [ctrl.capture_path if panorama else "/tmp/VID_00_001.insv"]
    ctrl.source = object()
    ctrl.metadata = {"equirectangular_tracking": True, "assume_equirectangular": True} if panorama else {}
    ctrl.clips = [{"hdr_to_sdr_supported": hdr_supported}]
    ctrl.input_color = "auto" if enabled else "original"
    ctrl.slam_work_directory_override = str(tmp_path)
    ctrl.build_mask_spec = lambda: None

    ctrl.start_slam()

    start.assert_called_once()
    assert start.call_args.args == (ctrl.video_paths[0],)
    assert start.call_args.kwargs["capture_source"] is ctrl.source
    assert start.call_args.kwargs.get("assume_equirectangular", False) is panorama
    assert start.call_args.kwargs["save_camera_images"] is not panorama
    assert start.call_args.kwargs["color_transform"] == (
        "auto" if hdr_supported and enabled and not panorama else "original")


def test_hdr_toggle_locks_during_slam_and_syncs_preview_playback_and_sam2(capture_modules, monkeypatch, tmp_path):
    ctrl = capture_modules.controller.CaptureController()
    fake_lf = capture_modules.lf
    timeline_panel = capture_modules.timeline.CaptureTimelinePanel()
    timeline_panel.invalidate_color_caches = Mock(wraps=timeline_panel.invalidate_color_caches)
    fake_lf.ui.get_panel_object = lambda panel_id: timeline_panel if panel_id == "lfs.capture_timeline" else None

    source = SimpleNamespace(
        set_color_options=Mock(),
        clip_index_for_frame=lambda _frame: 0,
        nearest_frame=lambda _lens, _ts: 0,
    )
    ctrl.source = source
    ctrl.source_kind = "video"
    ctrl.is_fisheye = True
    ctrl.lens_count = 2
    ctrl.frame_count = 4
    ctrl.frame_times = [0.0, 0.5, 1.0, 1.5]
    ctrl.frame = 1
    ctrl.clips = [{"path": str(tmp_path / "hdr_dual.insv"), "start_time": 0.0, "start_frame": 0,
                   "frame_count": 4, "hdr_to_sdr_supported": True}]
    ctrl.video_paths = [ctrl.clips[0]["path"]]
    ctrl.capture_path = ctrl.resolved_slam_path = ctrl.clips[0]["path"]
    ctrl.sam.close = Mock()
    ctrl.request_frame_decode = Mock()
    ctrl.slam_work_directory_override = str(tmp_path)
    ctrl.build_mask_spec = lambda: None

    assert ctrl.input_color_available() is True
    assert ctrl.input_color_locked() is False
    assert ctrl.effective_color_transform() == "auto"

    # Disabling HDR->SDR before tracking updates CaptureSource, invalidates timeline/SAM, and re-decodes frame.
    ctrl.set_input_color("original")
    assert ctrl.input_color == "original"
    assert ctrl.effective_color_transform() == "original"
    source.set_color_options.assert_called_once_with(color_transform="original")
    timeline_panel.invalidate_color_caches.assert_called_once()
    ctrl.sam.close.assert_called_once()
    ctrl.request_frame_decode.assert_called_once_with(1)

    # SAM2 range propagation receives the disabled HDR->SDR state.
    launch = Mock(return_value=Mock(status=Mock(return_value={"running": True})))
    monkeypatch.setattr(capture_modules.controller.lf.capture, "mask_range", launch, raising=False)
    monkeypatch.setattr(capture_modules.controller, "_work_root", lambda: str(tmp_path))
    ctrl.sam_points = {(0, 1): [(0.5, 0.5, True)]}
    ctrl.sam_seeds = {0: (0, 1)}
    assert ctrl.apply_mask_range() is True
    assert launch.call_args.kwargs["color_transform"] == "original"

    # Re-enabling HDR->SDR updates SAM2 and timeline playback reopening.
    ctrl._active_range_job = None
    ctrl.set_input_color("auto")
    assert source.set_color_options.call_args.kwargs == {"color_transform": "auto"}
    assert ctrl.apply_mask_range() is True
    assert launch.call_args.kwargs["color_transform"] == "auto"

    # Timeline transport playback passes the effective color transform.
    playback = Mock()
    capture_modules.timeline.CaptureTimelinePanel._open_clip_playback(
        playback, ctrl.clips[0], 320, "original"
    )
    playback.open.assert_called_once_with(ctrl.clips[0]["path"], width=320, allow_proxy=True, color_transform="original")
    playback.open.reset_mock()
    capture_modules.timeline.CaptureTimelinePanel._open_clip_playback(
        playback, ctrl.clips[0], 320, "auto"
    )
    playback.open.assert_called_once_with(ctrl.clips[0]["path"], width=320, allow_proxy=True, color_transform="auto")

    # Filmstrip cache invalidates when the input color changes.
    clip_file = tmp_path / "hdr_dual.insv"
    clip_file.touch()
    timeline_panel._sync_film_source(ctrl)
    enabled_key = timeline_panel._film_clips[ctrl.clips[0]["path"]]
    timeline_panel._film_cache[(enabled_key, 0)] = "tonemapped"
    ctrl.input_color = "original"
    timeline_panel._sync_film_source(ctrl)
    assert timeline_panel._film_clips[ctrl.clips[0]["path"]] != enabled_key
    assert not timeline_panel._film_cache

    # Starting dual-fisheye HDR SLAM keeps operator_mask and the input color independent, and locks the selector.
    ctrl.input_color = "auto"
    ctrl.auto_operator_mask = True
    start = Mock()
    publisher = Mock(name="pub")
    publisher.name = ""
    fake_lf.slam = SimpleNamespace(
        Session=lambda: SimpleNamespace(start=start),
        ScenePublisher=lambda: publisher,
        _validate_work_directory=Mock(),
    )
    ctrl.start_slam()
    start.assert_called_once()
    assert start.call_args.kwargs["operator_mask"] is True
    assert start.call_args.kwargs["realtime"] is False
    assert start.call_args.kwargs["color_transform"] == "auto"
    assert ctrl.input_color_locked() is True

    # Toggling while locked is ignored.
    source.set_color_options.reset_mock()
    ctrl.set_input_color("original")
    assert ctrl.input_color == "auto"
    source.set_color_options.assert_not_called()


def test_capture_hdr_timeline_and_controller_policy_parity(capture_modules, monkeypatch, tmp_path):
    fake_lf = capture_modules.lf
    timeline_panel = capture_modules.timeline.CaptureTimelinePanel()
    fake_lf.ui.get_panel_object = lambda panel_id: (
        timeline_panel if panel_id == "lfs.capture_timeline" else None
    )

    sdr_path = tmp_path / "sdr.mp4"
    hdr_path = tmp_path / "hdr.mp4"
    sdr_path.touch()
    hdr_path.touch()

    ctrl = capture_modules.controller.CaptureController()
    source = SimpleNamespace(
        kind="video",
        lens_count=1,
        set_color_options=Mock(),
        nearest_frame=lambda _lens, t: 0 if t < 1.0 else 1,
        clip_index_for_frame=lambda idx: 0 if idx == 0 else 1,
        read_preview=Mock(return_value="fallback-frame"),
    )
    ctrl.source = source
    ctrl.source_kind = "video"
    ctrl.stage = 2
    ctrl.lens_count = 1
    ctrl.frame_count = 2
    ctrl.duration = 2.0
    ctrl.frame_times = [0.0, 1.0]
    ctrl.clips = [
        {"path": str(sdr_path), "start_time": 0.0, "end_time": 1.0, "start_frame": 0,
         "frame_count": 1, "hdr_to_sdr_supported": False},
        {"path": str(hdr_path), "start_time": 1.0, "end_time": 2.0, "start_frame": 1,
         "frame_count": 1, "hdr_to_sdr_supported": True, "color": "HDR"},
    ]
    ctrl.capture_range = SimpleNamespace(
        in_time=0.0,
        out_time=2.0,
        excluded_spans=[],
        normalize=lambda _d: None,
        exclude_span=lambda *a: None,
        restore_span=lambda *a: None,
        is_time_kept=lambda _t: True,
    )
    ctrl.request_frame_decode = Mock()

    # 1. Unavailable HDR tone-mapping runtime disables HDR in BOTH controller and Timeline transport/filmstrip.
    monkeypatch.setattr(fake_lf.capture, "hdr_to_sdr_runtime_available", lambda: False, raising=False)
    ctrl._hdr_runtime_available = None
    assert ctrl.effective_color_transform() == "original"

    transport = Mock()
    transport.snapshot.return_value = SimpleNamespace(error="", loading=False, lens_count=1, revision=1, preview=[])
    fake_lf.slam = SimpleNamespace(RecordingPlayback=lambda: transport)
    ctrl.frame = 1
    ctrl.playhead = 1.0
    timeline_panel._seek_transport(ctrl, 1.0)
    transport.open.assert_called_once_with(str(hdr_path), width=320, allow_proxy=True, color_transform="original")

    # Filmstrip playback & fallback preview also keep HDR as recorded when runtime is unavailable.
    film_playback = Mock()
    film_playback.snapshot.return_value = SimpleNamespace(error="fail", loading=False, lens_count=0, revision=1, preview=[])
    film_playback.has_pending_seek.return_value = False
    fake_lf.slam = SimpleNamespace(RecordingPlayback=lambda: film_playback)
    from threading import Event
    rows = list(
        capture_modules.timeline.CaptureTimelinePanel._film_samples(
            source, ctrl.clips, 1, [(0, 1.0)], Event(), color_transform=ctrl.effective_color_transform()
        )
    )
    assert rows == [(0, ["fallback-frame"])]
    film_playback.open.assert_called_once_with(str(hdr_path), width=160, allow_proxy=True, color_transform="original")
    source.read_preview.assert_called_once_with(0, 1, 160, color_transform="original")

    # 2. When runtime IS available, excluding the sole HDR clip disables HDR in BOTH controller and Timeline.
    monkeypatch.setattr(fake_lf.capture, "hdr_to_sdr_runtime_available", lambda: True, raising=False)
    ctrl._hdr_runtime_available = None
    assert ctrl.effective_color_transform() == "auto"
    timeline_panel._sync_film_source(ctrl)
    hdr_enabled_key = timeline_panel._film_clips[str(hdr_path)]
    rev_before = ctrl.color_revision

    monkeypatch.setattr(
        fake_lf.capture,
        "CaptureSpan",
        lambda start, end: SimpleNamespace(start=start, end=end),
        raising=False,
    )
    ctrl.toggle_clip_exclusion(1)
    assert ctrl.effective_color_transform() == "original"
    assert ctrl.color_revision == rev_before + 1
    assert source.set_color_options.call_args.kwargs == {"color_transform": "original"}
    timeline_panel._sync_film_source(ctrl)
    assert timeline_panel._film_clips[str(hdr_path)] != hdr_enabled_key

    transport2 = Mock()
    transport2.snapshot.return_value = SimpleNamespace(error="", loading=False, lens_count=1, revision=1, preview=[])
    fake_lf.slam = SimpleNamespace(RecordingPlayback=lambda: transport2)
    timeline_panel._close_transport()
    ctrl.frame = 1
    ctrl.playhead = 1.0
    timeline_panel._seek_transport(ctrl, 1.0)
    transport2.open.assert_called_once_with(str(hdr_path), width=320, allow_proxy=True, color_transform="original")


def test_capture_source_reopen_preserves_disabled_hdr_before_initial_preview(capture_modules, monkeypatch, tmp_path):
    fake_lf = capture_modules.lf
    video_path = tmp_path / "packed_hdr.mp4"
    video_path.write_bytes(b"hdr")

    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = SimpleNamespace(kind="video")
    ctrl.source_kind = "video"
    ctrl.capture_path = str(video_path)
    ctrl.input_color = "original"

    call_log = []

    class FakePackedSource:
        kind = "video"
        lens_count = 2
        duration = 1.0
        has_preview_point_cloud = False
        video_paths = [str(video_path)]

        def metadata(self):
            return {"packed_fisheye_layout": "side_by_side", "reverse_packed_lenses": False}

        def lenses(self):
            return [{"is_fisheye": False}, {"is_fisheye": False}]

        def frame_times(self, _lens):
            return [0.0, 0.5]

        def frame_count(self, _lens):
            return 2

        def clips(self):
            return [{"path": str(video_path), "start_time": 0.0, "start_frame": 0,
                     "frame_count": 2, "hdr_to_sdr_supported": True}]

        def odometry(self):
            return None

        def set_color_options(self, *, color_transform):
            call_log.append(("set_color_options", color_transform))

        def read_preview(self, lens, frame_index, max_dim):
            call_log.append(("read_preview", lens, frame_index))
            return SimpleNamespace(shape=(48, 64, 3), tag=f"orig-{lens}")

    fake_source = FakePackedSource()
    monkeypatch.setenv("LFS_RESOLVED_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(capture_modules.controller.prefs, "record_recent_capture", Mock())
    monkeypatch.setattr(fake_lf.capture, "_open_packed_fisheye", lambda *_a: fake_source, raising=False)
    monkeypatch.setattr(fake_lf.capture, "hdr_to_sdr_runtime_available", lambda: True, raising=False)
    monkeypatch.setattr(
        fake_lf.capture,
        "CaptureRange",
        lambda: SimpleNamespace(
            in_time=0.0,
            out_time=1.0,
            excluded_spans=[],
            clip_density=[],
            reset=lambda _d: None,
            normalize=lambda _d: None,
            is_time_kept=lambda _t: True,
        ),
        raising=False,
    )
    monkeypatch.setattr(
        fake_lf,
        "Tensor",
        SimpleNamespace(full=lambda shape, *_a, **_kw: SimpleNamespace(shape=tuple(shape))),
        raising=False,
    )
    ctrl.close_capture = Mock()
    ctrl._start_background_analysis = Mock()
    ctrl.request_frame_decode = Mock()

    ctrl._open_source(
        str(video_path), 1, False, "", "", [], False,
        packed_layout="side_by_side", reverse_packed_lenses=False,
    )
    fut = ctrl._jobs["open"][0]
    fut.result(timeout=5.0)
    ctrl._poll_jobs()

    # The color selection must be applied BEFORE initial frame 0 preview decoding.
    assert call_log[0] == ("set_color_options", "original")
    assert call_log[1] == ("read_preview", 0, 0)
    assert call_log[2] == ("read_preview", 1, 0)
    assert ctrl.input_color == "original"
    assert ctrl.effective_color_transform() == "original"
    assert ctrl.displayed[0] == 0
    assert ctrl.displayed[1].tag == "orig-0"
    ctrl.request_frame_decode.assert_not_called()


def test_capture_color_revision_invalidates_stale_async_work_and_preserves_manual_edits(capture_modules, tmp_path):
    import math
    fake_lf = capture_modules.lf
    timeline_panel = Mock()
    fake_lf.ui.get_panel_object = lambda panel_id: (
        timeline_panel if panel_id == "lfs.capture_timeline" else None
    )

    ctrl = capture_modules.controller.CaptureController()
    source = SimpleNamespace(kind="video", lens_count=1, set_color_options=Mock())
    ctrl.source = source
    ctrl.source_kind = "video"
    ctrl.stage = 3
    ctrl.lens_count = 1
    ctrl.frame_count = 4
    ctrl.frame_times = [0.0, 0.5, 1.0, 1.5]
    ctrl.frame = 1
    ctrl.displayed = (1, SimpleNamespace(shape=(48, 64, 3)), None)
    ctrl.clips = [{"path": str(tmp_path / "hdr.mp4"), "start_time": 0.0, "start_frame": 0,
                   "frame_count": 4, "hdr_to_sdr_supported": True}]
    ctrl.request_frame_decode = Mock()
    ctrl._update_coverage = Mock()

    # Manual user edits that must survive color toggle.
    manual_paint = SimpleNamespace(tag="manual-paint")
    ctrl.static_paint = [manual_paint, None]
    ctrl.sam_points = {(0, 1): [(0.25, 0.5, True)]}
    ctrl.sam_boxes = {(0, 1): (0.1, 0.1, 0.9, 0.9)}

    # Derived caches and in-flight async work from the old color revision.
    old_rev = ctrl.color_revision
    ctrl.sam_single[(0, 1)] = SimpleNamespace(tag="old-sam")
    ctrl.occluders = [SimpleNamespace(tag="old-occ")]
    ctrl.sharpness = [1.0, 2.0, 3.0, 4.0]
    old_range_job = Mock()
    ctrl.mask_range_jobs[(0, 0)] = old_range_job
    ctrl._active_range_job = (0, 0)
    ctrl._mask_range_color_revision[(0, 0)] = old_rev
    ctrl.sam.submit = Mock()
    ctrl.sam.close = Mock()
    ctrl._submit_sam_preview(0, 1)
    pending_sam_cb = ctrl._posted.pop()
    people_mod = importlib.import_module(f"{capture_modules.controller.__package__}.people")
    old_proposal = people_mod.PeopleProposal(source, 1, {}, color_revision=old_rev)
    ctrl.people_proposal = old_proposal

    # Toggle HDR->SDR off: bumps revision, cancels active derived work, preserves manual edits.
    ctrl.set_input_color("original")
    assert ctrl.color_revision == old_rev + 1
    old_range_job.cancel.assert_called_once()
    assert not ctrl.mask_range_jobs
    assert ctrl._active_range_job is None
    assert not ctrl.sam_single
    assert ctrl.occluders == []
    assert all(math.isnan(v) for v in ctrl.sharpness)
    assert ctrl.people_proposal is None
    assert ctrl._people_context_matches(old_proposal) is False

    # Stale posted SAM submit callback from old_rev must not submit.
    pending_sam_cb()
    ctrl.sam.submit.assert_not_called()

    # Stale completed SAM mask from old_rev must be ignored by _poll_sam().
    ctrl._sam_submit_color_revision = old_rev
    ctrl.sam.request = (0, 1)
    ctrl.sam.poll = Mock(return_value=True)
    ctrl.sam.mask = SimpleNamespace(tag="stale-mask")
    ctrl.sam.key = (0, 1)
    ctrl._poll_sam()
    assert (0, 1) not in ctrl.sam_single

    # Stale queued frame decode from old_rev is discarded; current revision is accepted.
    stale_img = SimpleNamespace(tag="stale-hdr")
    fresh_img = SimpleNamespace(tag="fresh-orig")
    ctrl._ready_frame = (source, 1, 1024, old_rev, stale_img, None)
    assert ctrl._poll_frame_decode() is False
    assert ctrl.displayed[1] is not stale_img

    ctrl._ready_frame = (source, 1, 1024, ctrl.color_revision, fresh_img, None)
    assert ctrl._poll_frame_decode() is True
    assert ctrl.displayed[1] is fresh_img

    # Manual user edits remain intact.
    assert ctrl.static_paint[0] is manual_paint
    assert ctrl.sam_points[(0, 1)] == [(0.25, 0.5, True)]
    assert ctrl.sam_boxes[(0, 1)] == (0.1, 0.1, 0.9, 0.9)


def test_capture_sam_defers_on_stale_displayed_tensor_and_undo_drops_stale_sam_masks(capture_modules, tmp_path):
    fake_lf = capture_modules.lf
    fake_lf.ui.get_panel_object = lambda _id: None
    undo_stack = []
    fake_lf.undo = SimpleNamespace(
        push=lambda _label, undo_fn, redo_fn, **_kw: undo_stack.append((undo_fn, redo_fn)),
    )

    ctrl = capture_modules.controller.CaptureController()
    source = SimpleNamespace(kind="video", lens_count=1, set_color_options=Mock())
    ctrl.source = source
    ctrl.source_kind = "video"
    ctrl.stage = 3
    ctrl.lens_count = 1
    ctrl.frame_count = 4
    ctrl.frame_times = [0.0, 0.5, 1.0, 1.5]
    ctrl.frame = 1
    ctrl.clips = [{"path": str(tmp_path / "hdr.mp4"), "start_time": 0.0, "start_frame": 0,
                   "frame_count": 4, "hdr_to_sdr_supported": True}]
    ctrl.request_frame_decode = Mock()
    ctrl._update_coverage = Mock()
    ctrl.sam.submit = Mock()
    ctrl.sam.close = Mock(side_effect=lambda: setattr(ctrl.sam, "phase", "idle"))

    # Accept initial frame under revision 0 and record a SAM box + derived SAM mask + manual paint.
    old_frame = SimpleNamespace(shape=(48, 64, 3), tag="hdr-frame")
    ctrl._accept_frame_preview(source, 1, old_frame, None)
    assert ctrl.displayed_color_revision == ctrl.color_revision

    class FakeMask:
        numel = 16

        def __init__(self, tag):
            self.tag = tag

        def clone(self):
            return FakeMask(self.tag)

    manual_paint = FakeMask("manual-paint")
    stale_sam = FakeMask("stale-hdr-sam")
    ctrl.static_paint = [manual_paint, None]
    ctrl.sam_boxes[(0, 1)] = (0.1, 0.1, 0.8, 0.8)
    ctrl.sam_points[(0, 1)] = [(0.5, 0.5, True)]
    ctrl.sam_single[(0, 1)] = stale_sam
    ctrl.sam_seeds[0] = (0, 1)

    # Record an undo snapshot via clear_sam() and remove_mask_box() under revision 0.
    ctrl._edit_mask_box((0, 1), None)
    assert len(undo_stack) == 1
    box_undo, _ = undo_stack[-1]

    # Put prompts/masks back and also record clear_all_masks() undo snapshot under revision 0.
    ctrl.static_paint = [manual_paint, None]
    ctrl.sam_boxes[(0, 1)] = (0.2, 0.2, 0.9, 0.9)
    ctrl.sam_single[(0, 1)] = stale_sam
    ctrl.has_any_mask = lambda: True
    ctrl.clear_all_masks()
    assert len(undo_stack) == 2
    clear_all_undo, _ = undo_stack[-1]

    # Toggle HDR->SDR off: bumps color_revision and marks self.displayed stale.
    ctrl.set_input_color("original")
    assert ctrl.displayed_color_revision != ctrl.color_revision

    # 1. Submitting SAM before fresh frame arrives must NOT consume the stale displayed tensor;
    #    instead it defers until the fresh frame at the new color_revision is accepted.
    ctrl.capture_range.is_time_kept = lambda _: True
    ctrl._set_sam_enabled(0, True)
    ctrl.sam_points[(0, 1)] = [(0.4, 0.4, True)]
    ctrl._posted.clear()
    ctrl._submit_sam_preview(0, 1)
    assert not ctrl._posted
    assert ctrl._pending_sam_preview == (0, 1)
    ctrl.sam.submit.assert_not_called()

    # Once the fresh frame at the new color_revision arrives, SAM submits with the fresh tensor.
    fresh_frame = SimpleNamespace(shape=(48, 64, 3), tag="orig-frame")
    assert ctrl._accept_frame_preview(source, 1, fresh_frame, None) is True
    assert ctrl.displayed_color_revision == ctrl.color_revision
    assert len(ctrl._posted) == 1
    ctrl._posted.pop()()
    ctrl.sam.submit.assert_called_once()
    assert ctrl.sam.submit.call_args.args[2] is fresh_frame

    # 2. Undoing box removal after color toggle restores manual box prompt, NOT stale SAM mask.
    ctrl.sam_single.clear()
    ctrl._posted.clear()
    box_undo()
    assert ctrl.sam_boxes[(0, 1)] == (0.1, 0.1, 0.8, 0.8)
    assert (0, 1) not in ctrl.sam_single

    # 3. Undoing clear_all_masks after color toggle restores manual paint/box, NOT stale SAM mask.
    clear_all_undo()
    assert ctrl.static_paint[0] is not None and ctrl.static_paint[0].tag == "manual-paint"
    assert ctrl.sam_boxes[(0, 1)] == (0.2, 0.2, 0.9, 0.9)
    assert not ctrl.sam_single


def _input_color_controller(capture_modules, monkeypatch, tmp_path, *clips, vulkan=True):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = SimpleNamespace(set_color_options=Mock())
    ctrl.source_kind = "video"
    ctrl.clips = [{"path": str(tmp_path / f"{i}.mp4"), "start_time": float(i), "start_frame": i,
                   "frame_count": 1, **clip} for i, clip in enumerate(clips)]
    ctrl.request_frame_decode = Mock()
    capture_modules.lf.ui.get_panel_object = lambda _id: None
    probe = Mock(return_value=vulkan)
    monkeypatch.setattr(capture_modules.lf.capture, "hdr_to_sdr_runtime_available", probe, raising=False)
    monkeypatch.setattr(capture_modules.lf.ui, "tr", lambda key: {
        "capture.input_color_status_log": "log {profile}",
        "capture.input_color_status_log_approximate": "approximate {profile}",
        "capture.input_color_status_cube": "lut {name}",
        "capture.err_input_color": "failed: {error}",
    }.get(key, key.rsplit("_", 1)[-1]))
    return ctrl, probe


@pytest.mark.parametrize("selected, clips, vulkan, effective, status, probes", [
    ("auto", [{}], True, "original", "original", 0),
    ("auto", [{"log_profile": "dji-dlog-m"}], False, "auto", "approximate DJI D-Log M", 0),
    ("auto", [{"log_profile": "sony-slog3"}, {}], False, "auto", "log Sony S-Log3 · original", 0),
    ("auto", [{"log_profile": "sony-slog3"}, {"hdr_to_sdr_supported": True}], True, "auto", "log Sony S-Log3 · hdr", 1),
    ("auto", [{"log_profile": "sony-slog3"}, {"hdr_to_sdr_supported": True}], False,
     "auto", "log Sony S-Log3 · unavailable", 1),
    ("hdr_to_sdr", [{"log_profile": "sony-slog3"}], True, "original", "original", 0),
    ("original", [{"log_profile": "sony-slog3"}, {"hdr_to_sdr_supported": True}], True, "original", "original", 0),
    ("builtin:sony-slog3", [{}, {"hdr_to_sdr_supported": True}], False, "builtin:sony-slog3", "log Sony S-Log3", 0),
    ("/luts/look.cube", [{"hdr_to_sdr_supported": True}], False, "/luts/look.cube", "lut look.cube", 0),
])
def test_input_color_resolves_to_what_the_clips_need(capture_modules, monkeypatch, tmp_path, selected, clips,
                                                     vulkan, effective, status, probes):
    ctrl, probe = _input_color_controller(capture_modules, monkeypatch, tmp_path, *clips, vulkan=vulkan)
    ctrl.input_color = selected
    assert ctrl.effective_color_transform() == effective
    assert ctrl.input_color_status() == status
    assert probe.call_count == probes


@pytest.mark.parametrize(("clip", "runtime", "expected"), [
    ({"log_profile": "sony-slog3"}, False, "auto"),
    ({"hdr_to_sdr_supported": True}, False, "original"),
    ({"hdr_to_sdr_supported": True}, True, "auto"),
])
def test_queued_export_uses_capture_color_plan(capture_modules, monkeypatch, tmp_path, clip, runtime, expected):
    ctrl, _ = _input_color_controller(capture_modules, monkeypatch, tmp_path, clip, vulkan=runtime)
    ctrl.input_color = "original"
    queued = SimpleNamespace(kind="video", metadata=lambda: {}, clips=lambda: ctrl.clips)
    assert ctrl.queued_source_color_arguments(queued) == {"color_transform": expected}


def test_extraction_color_change_invalidates_only_affected_clip_and_aliases(capture_modules):
    ctrl = capture_modules.controller.CaptureController(extracting=True)
    ctrl.source = object()
    ctrl.source_kind, ctrl.lens_count = "video", 1
    ctrl.clips = [{"path": "a.mov"}, {"path": "b.mov"}]
    extraction = ctrl.extraction
    result = importlib.import_module(extraction.__module__).ExtractionResult
    extraction.results = {
        "a.mov": result(4, "", None, "", None),
        "b.mov": result(5, "", None, "", None),
        "alias.mov": result(0, "", None, "", None, included_in="a.mov"),
        "queued.mov": result(2, "", None, "", None),
    }

    extraction.color_changed(ctrl, 0)
    assert set(extraction.results) == {"b.mov", "queued.mov"}
    extraction.color_changed(ctrl, None)
    assert set(extraction.results) == {"queued.mov"}


def test_clip_input_colors_override_the_capture_and_follow_their_files(capture_modules, monkeypatch, tmp_path):
    ctrl, _ = _input_color_controller(
        capture_modules, monkeypatch, tmp_path,
        {"log_profile": "dji-dlog-m"}, {"log_profile": "sony-slog3"}, {})
    log_a, log_b, plain = (clip["path"] for clip in ctrl.clips)
    sent = ctrl.source.set_color_options

    # Without overrides every clip follows the capture and the decoders get no extra argument.
    assert ctrl.color_arguments() == {"color_transform": "auto"}

    ctrl.set_clip_input_color(log_a, "original")
    sent.assert_called_once_with(color_transform="auto", clip_color_transforms={log_a: "original"})
    assert ctrl.color_revision == 1
    ctrl.set_clip_input_color(plain, "/luts/look.cube")
    assert ctrl.color_arguments() == {
        "color_transform": "auto", "clip_color_transforms": {log_a: "original", plain: "/luts/look.cube"}}
    assert ctrl.input_color_status() == "original · log Sony S-Log3 · lut look.cube"

    # The capture default changes only the clips without an override.
    ctrl.set_input_color("builtin:sony-slog3")
    assert ctrl.color_arguments() == {
        "color_transform": "builtin:sony-slog3",
        "clip_color_transforms": {log_a: "original", plain: "/luts/look.cube"}}
    ctrl.set_clip_input_color(log_a, "auto")
    assert ctrl.effective_clip_color_transforms()[log_a] == "auto"

    # Automatic on both levels is the same as following the capture.
    ctrl.set_input_color("auto")
    assert ctrl.clip_input_colors == {plain: "/luts/look.cube"}

    # An override equal to what the clip gets anyway does not discard any preview.
    revision = ctrl.color_revision
    ctrl.set_clip_input_color(log_b, "auto")
    assert log_b not in ctrl.clip_input_colors
    assert ctrl.color_revision == revision
    ctrl.set_clip_input_color(plain, "")
    assert ctrl.color_arguments() == {"color_transform": "auto"}

    # A LUT that cannot be loaded keeps the previous selections.
    sent.side_effect = ValueError("bad LUT")
    ctrl.set_clip_input_color(log_a, "/luts/broken.cube")
    assert ctrl.clip_input_colors == {}
    assert ctrl.error == "failed: bad LUT"


def test_unavailable_hdr_clip_does_not_turn_off_log_conversion(capture_modules, monkeypatch, tmp_path):
    ctrl, _ = _input_color_controller(
        capture_modules, monkeypatch, tmp_path, {"log_profile": "sony-slog3"},
        {"hdr_to_sdr_supported": True, "color": "HDR", "hdr_type": "HDR10"}, vulkan=False)
    assert ctrl.color_arguments() == {
        "color_transform": "auto", "clip_color_transforms": {ctrl.clips[1]["path"]: "original"}}
    assert ctrl.clip_color_badges(0) == (("pill-ok", "Sony S-Log3"), None)
    assert ctrl.clip_color_badges(1) == (("pill-warn", "HDR10"), None)


@pytest.mark.parametrize("remaining, selected, overrides", [
    ((2, 0, 1), "auto", {0: "original", 2: "builtin:sony-slog3"}),
    ((1, 2), "auto", {2: "builtin:sony-slog3"}),
    # A clip left on its own has only the capture's selector, which takes over its override.
    ((2,), "builtin:sony-slog3", {}),
    ((1,), "auto", {}),
])
def test_clip_input_colors_survive_reordering_and_removal(capture_modules, remaining, selected, overrides):
    paths = ["/v/a.mp4", "/v/b.mp4", "/v/c.mp4"]
    colors = {paths[0]: "original", paths[2]: "builtin:sony-slog3"}
    assert capture_modules.controller.CaptureController._selections_for_clips(
        "auto", colors, [{"path": paths[index]} for index in remaining]
    ) == (selected, {paths[index]: color for index, color in overrides.items()})


def test_clip_input_colors_apply_to_the_reopened_source_before_its_first_preview(
        capture_modules, monkeypatch, tmp_path):
    from concurrent.futures import Future

    ctrl, _ = _input_color_controller(
        capture_modules, monkeypatch, tmp_path, {"log_profile": "sony-slog3"}, {"log_profile": "dji-dlog-m"}, {})
    first, second, third = (clip["path"] for clip in ctrl.clips)
    for clip in ctrl.clips:
        Path(clip["path"]).touch()
    ctrl.video_paths = [first, second, third]
    ctrl.clip_input_colors = {first: "original", third: "/luts/look.cube"}
    reordered = [ctrl.clips[2], ctrl.clips[0]]
    calls = []
    source = SimpleNamespace(
        kind="video", duration=2, lens_count=1, video_paths=[third, first], metadata=lambda: {},
        clips=lambda: [dict(clip) for clip in reordered], lenses=lambda: [], frame_times=lambda _: [0.0, 1.0],
        frame_count=lambda _: 2, odometry=lambda: None,
        set_color_options=lambda **kwargs: calls.append(kwargs),
        read_preview=lambda *_a: calls.append("preview"),
    )
    ctrl.source = SimpleNamespace(with_videos=lambda *_a, **_k: source, clip_index_for_frame=lambda _f: 0)
    capture_modules.lf.capture.CaptureRange = Mock()
    capture_modules.lf.Tensor = SimpleNamespace(full=Mock())
    ctrl._sync_range_fields = ctrl._update_coverage = ctrl._start_background_analysis = Mock()
    ctrl.close_capture = Mock(side_effect=lambda: setattr(ctrl, "clip_input_colors", {}))
    job = Future()
    ctrl.pool = Mock()
    ctrl.pool.submit.return_value = job

    ctrl._open_source([third, first], 1, False, "", "", (), True)
    job.set_result(ctrl.pool.submit.call_args.args[0]())
    assert ctrl._poll_jobs()

    expected = {"color_transform": "original", "clip_color_transforms": {third: "/luts/look.cube"}}
    assert calls[0] == expected
    assert "preview" in calls
    assert ctrl.source is source
    assert ctrl.clip_input_colors == {first: "original", third: "/luts/look.cube"}
    assert ctrl.color_arguments() == expected


@pytest.mark.parametrize("opened, selected, overrides", [
    (["new.mp4"], "auto", {}),
    (["new.mp4", "other.mp4"], "auto", {}),
    (["1.mp4", "0.mp4"], "/luts/look.cube", {"0.mp4": "original"}),
    (["1.mp4"], "/luts/look.cube", {}),
    (["0.mp4", "1.mp4", "new.mp4"], "/luts/look.cube", {"0.mp4": "original"}),
    (["0.mp4", "1.mp4"], "/luts/look.cube", {"0.mp4": "original"}),
], ids=["replaced", "replaced_by_several", "reordered", "removed", "appended", "same"])
def test_input_colors_stay_with_their_recording(capture_modules, monkeypatch, tmp_path, opened, selected, overrides):
    from concurrent.futures import Future

    ctrl, _ = _input_color_controller(capture_modules, monkeypatch, tmp_path, {}, {})
    first = ctrl.clips[0]["path"]
    ctrl.capture_path = first
    ctrl.video_paths = [clip["path"] for clip in ctrl.clips]
    ctrl.input_color, ctrl.clip_input_colors = "/luts/look.cube", {first: "original"}
    paths = [str(tmp_path / name) for name in opened]
    for path in paths:
        Path(path).touch()
    calls = []
    source = SimpleNamespace(
        kind="video", duration=2, lens_count=1, video_paths=paths, metadata=lambda: {},
        clips=lambda: [{"path": path, "start_time": float(i), "start_frame": i, "frame_count": 1}
                       for i, path in enumerate(paths)],
        lenses=lambda: [], frame_times=lambda _: [0.0, 1.0], frame_count=lambda _: 2, odometry=lambda: None,
        set_color_options=lambda **kwargs: calls.append(kwargs), read_preview=lambda *_a: None,
    )
    ctrl.source.with_videos = ctrl.source.without_video = lambda *_a, **_k: source
    capture_modules.lf.capture.open = lambda *_a, **_k: source
    capture_modules.lf.capture.CaptureRange = Mock()
    capture_modules.lf.Tensor = SimpleNamespace(full=Mock())
    ctrl._sync_range_fields = ctrl._update_coverage = ctrl._start_background_analysis = Mock()
    ctrl.close_capture = Mock()
    job = Future()
    ctrl.pool = Mock()
    ctrl.pool.submit.return_value = job

    ctrl._open_source(paths if len(paths) > 1 else paths[0], 1, False, "", "", (), True)
    job.set_result(ctrl.pool.submit.call_args.args[0]())
    assert ctrl._poll_jobs()

    assert ctrl.source is source
    assert ctrl.input_color == selected
    assert ctrl.clip_input_colors == {str(tmp_path / name): color for name, color in overrides.items()}
    assert calls[0] == ctrl.color_arguments()


def test_clip_input_color_discards_only_that_clips_derived_work(capture_modules, monkeypatch, tmp_path):
    ctrl, _ = _input_color_controller(
        capture_modules, monkeypatch, tmp_path, {"log_profile": "sony-slog3"}, {"log_profile": "sony-slog3"})
    for clip in ctrl.clips:
        Path(clip["path"]).touch()
    changed, kept = (clip["path"] for clip in ctrl.clips)
    ctrl.source.clip_index_for_frame = lambda frame: frame
    panel = capture_modules.timeline.CaptureTimelinePanel()
    capture_modules.lf.ui.get_panel_object = lambda _id: panel
    panel._sync_film_source(ctrl)
    views = {path: (panel._film_clips[path], 0, 1, 1.0) for path in (changed, kept)}
    panel._film_cache.update({**{view: ("film", 1) for view in views.values()}, (None, 0.0, 2.0): ("both", 1)})
    jobs = {(0, 0): Mock(), (1, 0): Mock()}
    ctrl.mask_range_jobs = dict(jobs)
    ctrl._mask_range_color_revision = dict.fromkeys(jobs, ctrl.color_revision)
    ctrl._active_range_job = (1, 0)
    ctrl.sam_single = {(0, 0): "changed", (0, 1): "kept"}

    ctrl.set_clip_input_color(changed, "original")

    jobs[0, 0].cancel.assert_called_once_with()
    jobs[1, 0].cancel.assert_not_called()
    assert ctrl.mask_range_jobs == {(1, 0): jobs[1, 0]}
    assert ctrl._mask_range_color_revision == {(1, 0): ctrl.color_revision}
    assert ctrl._active_range_job == (1, 0)
    assert ctrl.sam_single == {(0, 1): "kept"}
    assert list(panel._film_cache) == [views[kept]]
    panel._sync_film_source(ctrl)
    assert panel._film_clips[changed][-1] == "original"
    assert panel._film_clips[kept] == views[kept][0]


def test_clip_input_colors_reach_playback_thumbnails_masks_and_slam(capture_modules, monkeypatch, tmp_path):
    ctrl, _ = _input_color_controller(
        capture_modules, monkeypatch, tmp_path, {"log_profile": "sony-slog3"}, {})
    first, second = (clip["path"] for clip in ctrl.clips)
    ctrl.clip_input_colors = {second: "builtin:dji-dlog-m"}
    ctrl.source.nearest_frame = lambda _lens, seconds: int(seconds)
    ctrl.source.clip_index_for_frame = lambda frame: frame
    ctrl.source.read_preview = Mock(return_value="frame")
    ctrl.frame_times = [0.0, 1.0]
    ctrl.frame_count = 2
    expected = {"color_transform": "auto", "clip_color_transforms": {second: "builtin:dji-dlog-m"}}

    playback = Mock()
    playback.snapshot.return_value = SimpleNamespace(
        error="unreadable", loading=False, lens_count=0, revision=1, preview=[])
    playback.has_pending_seek.return_value = False
    capture_modules.lf.slam.RecordingPlayback = lambda: playback
    panel = capture_modules.timeline.CaptureTimelinePanel
    list(panel._film_samples(ctrl.source, ctrl.clips, 1, [(0, 0.0), (1, 1.0)], Event(),
                             color_transform=ctrl.effective_color_transform(),
                             clip_colors=ctrl.effective_clip_color_transforms()))
    assert [(call.args[0], call.kwargs["color_transform"]) for call in playback.open.call_args_list] == [
        (first, "auto"), (second, "builtin:dji-dlog-m")]
    assert [call.kwargs["color_transform"] for call in ctrl.source.read_preview.call_args_list] == [
        "auto", "builtin:dji-dlog-m"]

    mask_range = Mock()
    monkeypatch.setattr(capture_modules.lf.capture, "mask_range", mask_range, raising=False)
    monkeypatch.setattr(capture_modules.controller, "_work_root", lambda: str(tmp_path))
    ctrl._launch_mask_range(0, 0, None, selection=object())
    assert expected.items() <= mask_range.call_args.kwargs.items()

    start = Mock()
    capture_modules.lf.slam.Session = lambda: SimpleNamespace(start=start)
    capture_modules.lf.slam.ScenePublisher = lambda: Mock(name="publisher")
    capture_modules.lf.slam._validate_work_directory = Mock()
    ctrl.video_paths = [first, second]
    ctrl.capture_path = ctrl.resolved_slam_path = first
    ctrl.slam_work_directory_override = str(tmp_path)
    ctrl.build_mask_spec = lambda: None
    ctrl.start_slam()
    assert expected.items() <= start.call_args.kwargs.items()
    # Overrides are locked while SLAM runs.
    ctrl.set_clip_input_color(second, "original")
    assert ctrl.clip_input_colors == {second: "builtin:dji-dlog-m"}


def _clip_rows(capture_modules, monkeypatch, ctrl):
    """Build the rail's clip list and return its markup and elements."""
    monkeypatch.setattr(capture_modules.rail.controller_mod, "get", lambda: ctrl)
    elements = {}

    class Element:
        def __init__(self):
            self.rml, self.listeners = "", {}

        def set_inner_rml(self, rml):
            self.rml = rml

        def add_event_listener(self, name, callback):
            self.listeners[name] = callback

        set_attribute = set_class = set_property = remove_property = focus = lambda *_a: None

    doc = SimpleNamespace(get_element_by_id=lambda key: elements.setdefault(key, Element()))
    panel = capture_modules.rail.CaptureRailPanel()
    ctrl.capture_path = ctrl.clips[0]["path"]
    ctrl.source.clip_index_for_frame = lambda _frame: 0
    panel.on_update(doc)
    return panel, doc, elements


def test_capture_interval_rows_rebuild_on_remount_and_reject_stale_clicks(capture_modules, monkeypatch):
    panel = capture_modules.rail.CaptureRailPanel()
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.stage = 2
    ctrl.frame_times = [0.0, 0.1, 0.35, 0.5]
    ctrl.can_edit_range_intervals = lambda: True
    ctrl.active_clip_index = lambda: 0
    ctrl.review_clip_span = lambda _index: (0, 4)
    ctrl.range_intervals = lambda _index: ((0, 1), (2, 4))
    ctrl.selected_range_interval = lambda: (2, 4)
    ctrl.select_range_interval = Mock()
    ctrl.set_range_interval = Mock()
    ctrl.ensure_hooks = Mock()
    monkeypatch.setattr(capture_modules.rail.controller_mod, "get", lambda: ctrl)

    class Element:
        def __init__(self):
            self.rml = ""
            self.children = {}
            self.listeners = {}
            self.focus = Mock()

        def set_inner_rml(self, rml):
            self.rml = rml
            self.children.clear()

        def get_element_by_id(self, name):
            return self.children.setdefault(name, Element())

        def add_event_listener(self, name, callback):
            self.listeners[name] = callback

    row = Element()
    doc = SimpleNamespace(get_element_by_id=lambda _: row, add_event_listener=Mock())
    panel.on_mount(doc)
    panel._update_range_intervals(doc, ctrl)
    assert "1 – 1" in row.rml and "3 – 4" in row.rml
    first = row.get_element_by_id("cs-interval-0")
    first.listeners["focus"](None)
    stale = row.get_element_by_id("cs-interval-remove-0").listeners["click"]
    ctrl.range_rev += 1
    stale(None)
    ctrl.set_range_interval.assert_not_called()
    panel._update_range_intervals(doc, ctrl)
    row.get_element_by_id("cs-interval-0").focus.assert_called_once()
    row.get_element_by_id("cs-interval-remove-0").listeners["click"](None)
    ctrl.set_range_interval.assert_called_once_with(0, (0, 1), None)
    # A new document must rebuild even if source, selection and range are identical.
    replacement = Element()
    replacement_doc = SimpleNamespace(get_element_by_id=lambda _: replacement, add_event_listener=Mock())
    panel.on_mount(replacement_doc)
    panel._update_range_intervals(replacement_doc, ctrl)
    assert "3 – 4" in replacement.rml
    # Closing or leaving interval editing clears hidden row markup so old listeners drop the source.
    ctrl.can_edit_range_intervals = lambda: False
    panel._update_range_intervals(replacement_doc, ctrl)
    assert replacement.rml == ""


def test_clip_rows_show_and_change_their_input_color(capture_modules, monkeypatch, tmp_path):
    ctrl, _ = _input_color_controller(
        capture_modules, monkeypatch, tmp_path, {"log_profile": "dji-dlog-m"}, {},
        {"hdr_to_sdr_supported": True, "color": "HDR", "hdr_type": "HLG"})
    base_tr = capture_modules.lf.ui.tr
    monkeypatch.setattr(capture_modules.lf.ui, "tr", lambda key: {
        "capture.input_color_auto_detected": "Auto ({format})",
        "capture.input_color_inherit": "Same as capture ({name})",
        "capture.input_color_detected": "Detected: {format}",
    }.get(key, base_tr(key)))
    ctrl.seek = Mock()
    panel, doc, elements = _clip_rows(capture_modules, monkeypatch, ctrl)
    first = ctrl.clips[0]["path"]
    rows = elements["cs-clips"].rml

    assert rows.count("<select") == rows.count("cs-clip-pill") == 3
    assert '<option value="" selected>Auto (DJI D-Log M)</option>' in rows
    assert '<option value="" selected>Auto (HLG)</option>' in rows
    assert '<option value="" selected>auto</option>' in rows
    for value in ("original", "hdr_to_sdr", "builtin:sony-slog3", "builtin:dji-dlog-m", "cube"):
        assert rows.count(f'<option value="{value}">') == 3
    assert 'pill-ok" title="approximate DJI D-Log M">DJI D-Log M</span>' in rows
    assert "is-override" not in rows

    # Using the selector does not seek to the clip.
    event = SimpleNamespace(stop_propagation=Mock(), get_parameter=lambda _k, _d="": "")
    elements["cs-clip-color-0"].listeners["click"](event)
    event.stop_propagation.assert_called_once_with()
    ctrl.seek.assert_not_called()

    # The selector reporting its own value changes nothing.
    elements["cs-clip-color-0"].listeners["change"](event)
    ctrl.source.set_color_options.assert_not_called()

    event.get_parameter = lambda _k, _d="": "builtin:sony-slog3"
    elements["cs-clip-color-0"].listeners["change"](event)
    assert ctrl.clip_input_colors == {first: "builtin:sony-slog3"}
    panel.on_update(doc)
    rows = elements["cs-clips"].rml
    assert '<option value="builtin:sony-slog3" selected>Sony S-Log3</option>' in rows
    assert ('pill-neutral is-override" title="log Sony S-Log3 · Detected: DJI D-Log M">Sony S-Log3</span>') in rows
    assert rows.count("is-override") == 1

    # A cancelled file dialog puts the selector back; a chosen file is listed by name.
    dialog = Mock(return_value="")
    monkeypatch.setattr(capture_modules.lf.ui, "open_cube_file_dialog", dialog, raising=False)
    event.get_parameter = lambda _k, _d="": "cube"
    elements["cs-clip-color-0"].listeners["change"](event)
    assert ctrl.clip_input_colors == {first: "builtin:sony-slog3"}
    elements["cs-clips"].rml = ""
    panel.on_update(doc)
    assert '<option value="builtin:sony-slog3" selected>' in elements["cs-clips"].rml
    dialog.return_value = "/luts/a & b.cube"
    elements["cs-clip-color-0"].listeners["change"](event)
    panel.on_update(doc)
    assert '<option value="/luts/a &amp; b.cube" selected>a &amp; b.cube</option>' in elements["cs-clips"].rml

    # Another capture default is offered as such, next to the clip's own Automatic.
    ctrl.set_input_color("original")
    panel.on_update(doc)
    rows = elements["cs-clips"].rml
    assert '<option value="" selected>Same as capture (original)</option><option value="auto">Auto (HLG)</option>' in rows

    assert "disabled" not in rows
    ctrl.slam_phase = "running"
    panel.on_update(doc)
    assert elements["cs-clips"].rml.count('disabled="disabled"') == 3


def test_clip_color_selectors_need_several_clips_outside_range_review(capture_modules, monkeypatch, tmp_path):
    ctrl, _ = _input_color_controller(capture_modules, monkeypatch, tmp_path, {"log_profile": "sony-slog3"})
    panel, _, elements = _clip_rows(capture_modules, monkeypatch, ctrl)
    assert "cs-clip-row" in elements["cs-clips"].rml
    assert "<select" not in elements["cs-clips"].rml
    # A lone video shows its badges next to the capture's selector instead.
    assert [panel._capture_color_badge(i) for i in (0, 1)] == [("pill-ok", "Sony S-Log3"), ("", "")]
    ctrl.input_color = "/luts/look.cube"
    assert [panel._capture_color_badge(i) for i in (0, 1)] == [
        ("pill-dim", "Sony S-Log3"), ("pill-neutral", "look.cube")]

    ctrl.clips.append({**ctrl.clips[0], "path": str(tmp_path / "second.mp4")})
    assert panel._capture_color_badge(0) == ("", "")
    ctrl.stage = 2
    ctrl.review_clip_span = lambda _i: None
    ctrl.clip_is_excluded = lambda _i: False
    _, _, elements = _clip_rows(capture_modules, monkeypatch, ctrl)
    assert "cs-range-clip" in elements["cs-range-clips"].rml
    assert "<select" not in elements["cs-range-clips"].rml


def test_input_color_reaches_playback_and_keeps_unaffected_thumbnails(capture_modules, monkeypatch, tmp_path):
    ctrl, _ = _input_color_controller(capture_modules, monkeypatch, tmp_path, {}, {"log_profile": "sony-slog3"})
    for clip in ctrl.clips:
        Path(clip["path"]).touch()
    panel = capture_modules.timeline.CaptureTimelinePanel()

    def film_colors():
        panel._sync_film_source(ctrl)
        return [panel._film_clips[clip["path"]][-1] for clip in ctrl.clips]

    assert film_colors() == ["original", "auto"]
    ctrl.set_input_color("original")
    assert film_colors() == ["original", "original"]
    ctrl.set_input_color("builtin:sony-slog3")
    assert film_colors() == ["builtin:sony-slog3"] * 2
    ctrl.source.set_color_options.assert_called_with(color_transform="builtin:sony-slog3")

    playback = Mock()
    packed = {"path": "packed.mp4", "packed_fisheye_layout": "side_by_side", "reverse_packed_lenses": False}
    panel._open_clip_playback(playback, packed, 320, "builtin:sony-slog3")
    playback._open_packed_fisheye.assert_called_once_with(
        "packed.mp4", 320, "side_by_side", False, color_transform="builtin:sony-slog3")


def test_input_color_custom_cube_selection(capture_modules, monkeypatch, tmp_path):
    ctrl, _ = _input_color_controller(capture_modules, monkeypatch, tmp_path, {})
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    rail = capture_modules.rail.CaptureRailPanel
    dialog = Mock(return_value="")
    monkeypatch.setattr(capture_modules.lf.ui, "open_cube_file_dialog", dialog, raising=False)

    # A cancelled dialog keeps the selection.
    rail._set_input_color("cube")
    assert ctrl.input_color == "auto"
    ctrl.source.set_color_options.assert_not_called()

    dialog.return_value = "/luts/look.cube"
    rail._set_input_color("cube")
    assert ctrl.input_color == "/luts/look.cube"
    assert rail._input_color() == "cube"
    assert ctrl.color_revision == 1

    # The select reporting its own value back must not open the dialog; choosing the file again reloads it.
    rail._set_input_color("cube")
    assert dialog.call_count == 2
    ctrl.choose_cube_lut()
    assert ctrl.color_revision == 2

    # A LUT that cannot be loaded leaves the working selection and the previews untouched.
    dialog.return_value = "/luts/broken.cube"
    ctrl.source.set_color_options.side_effect = ValueError("bad LUT")
    ctrl.choose_cube_lut()
    assert ctrl.input_color == "/luts/look.cube"
    assert ctrl.error == "failed: bad LUT"
    assert ctrl.color_revision == 2

    ctrl.slam_phase = "running"
    dialog.reset_mock()
    ctrl.choose_cube_lut()
    ctrl.set_input_color("original")
    dialog.assert_not_called()
    assert ctrl.input_color == "/luts/look.cube"


def test_capture_original_mode_does_not_probe_hdr_runtime(capture_modules, monkeypatch, tmp_path):
    fake_lf = capture_modules.lf
    probe = Mock(return_value=True)
    monkeypatch.setattr(fake_lf.capture, "hdr_to_sdr_runtime_available", probe, raising=False)

    ctrl = capture_modules.controller.CaptureController()
    ctrl.source_kind = "video"
    ctrl.clips = [{"path": str(tmp_path / "hdr.mp4"), "start_time": 0.0, "start_frame": 0,
                   "frame_count": 4, "hdr_to_sdr_supported": True, "color": "HDR"}]
    ctrl.input_color = "original"

    # Bind the actual CaptureRailPanel model to verify rail rendering never probes Vulkan in Original mode.
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    bound_getters = {}
    bound_setters = {}
    mock_model = SimpleNamespace(
        bind_func=lambda name, fn: bound_getters.__setitem__(name, fn),
        bind_event=lambda _name, _fn: None,
        bind=lambda name, getter, setter=None: (
            bound_getters.__setitem__(name, getter),
            bound_setters.__setitem__(name, setter),
        ),
        bind_record_list=lambda _name: None,
        get_handle=lambda: SimpleNamespace(dirty=lambda *_: None, dirty_all=lambda: None, update_record_list=lambda *_: None),
    )
    capture_modules.rail.CaptureRailPanel().on_bind_model(
        SimpleNamespace(create_data_model=lambda _name: mock_model)
    )

    # Original mode: selector visibility, value, status and effective policy make 0 runtime probes.
    assert bound_getters["input_color_available"]() is True
    assert bound_getters["input_color"]() == "original"
    assert bound_getters["input_color_status"]() == "capture.input_color_status_original"
    assert ctrl.effective_color_transform() == "original"
    probe.assert_not_called()

    # Toggling HDR->SDR on through the rail binding probes the runtime lazily once.
    bound_setters["input_color"]("auto")
    assert ctrl.effective_color_transform() == "auto"
    assert bound_getters["input_color_status"]() == "capture.input_color_status_hdr"
    probe.assert_called_once()


def test_capture_retains_calibration_before_and_during_video_load(capture_modules, tmp_path):
    ctrl = capture_modules.controller.CaptureController()
    first = str(tmp_path / "first.json")
    latest = str(tmp_path / "latest.json")
    ctrl.open("", calibration_path=first)
    assert ctrl.calibration_path == first
    assert ctrl.display_calibration_path() == first

    ctrl.loading = True
    ctrl.open("", calibration_path=latest)
    assert ctrl.calibration_path == first
    assert ctrl.display_calibration_path() == latest
    assert not ctrl.error


def test_capture_does_not_partially_attach_sidecar_drop_while_loading(capture_modules, tmp_path):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.capture_path = "a.mp4"
    ctrl.loading = True
    ctrl.open("", calibration_path=str(tmp_path / "rig.json"), mask_paths=[str(tmp_path / "mask.png")])

    assert not ctrl.display_calibration_path()
    assert not ctrl.dropped_mask_paths
    assert ctrl.error == "capture.err_source_busy"


def test_capture_reset_clears_queued_calibration(capture_modules, tmp_path):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.loading = True
    ctrl.open("", calibration_path=str(tmp_path / "rig.json"))
    assert ctrl.display_calibration_path()
    ctrl.reset()
    assert not ctrl.display_calibration_path()
    assert not ctrl.calibration_info
    assert not ctrl.calibration_error


def test_capture_requires_confirmation_for_positional_rig(capture_modules, tmp_path):
    ctrl = capture_modules.controller.CaptureController()
    lf = capture_modules.lf
    ctrl.source = object()
    ctrl.capture_path = "a.mp4"
    ctrl.video_paths = ["a.mp4", "b.mp4"]
    ctrl.calibration_path = str(tmp_path / "rig.json")
    ctrl.build_mask_spec = Mock()
    lf.ui.confirm_dialog = Mock()
    lf.ui.tr = lambda key: {"capture.start_slam": "Avvia SLAM", "common.cancel": "Annulla"}.get(key, key)
    lf.slam._resolve_rig_calibration = Mock(return_value={"cameras": ["cam0", "cam1"], "positional": True})
    lf.slam.Session = Mock()
    lf.slam.ScenePublisher = Mock()
    ctrl._sync_timeline_dock = Mock()

    ctrl.start_slam()
    lf.slam.Session.assert_not_called()
    _, _, buttons, confirm = lf.ui.confirm_dialog.call_args.args
    assert buttons == ["Avvia SLAM", "Annulla"]
    confirm("Annulla")
    lf.slam.Session.assert_not_called()

    confirm("Avvia SLAM")
    lf.slam.Session.return_value.start.assert_called_once()
    assert lf.slam.Session.return_value.start.call_args.kwargs["videos"] == ["a.mp4", "b.mp4"]
    assert "capture_range" not in lf.slam.Session.return_value.start.call_args.kwargs


def test_capture_rig_mapping_distinguishes_duplicate_filenames(capture_modules, tmp_path):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.video_paths = [str(tmp_path / "left" / "clip.mp4"), str(tmp_path / "right" / "clip.mp4"), "rear.mp4"]
    ctrl.calibration_info = {"cameras": ["cam0", "cam1", "cam2"]}
    assert ctrl.calibration_mapping().splitlines() == [
        f"cam0 -> {ctrl.video_paths[0]}", f"cam1 -> {ctrl.video_paths[1]}", "cam2 -> rear.mp4",
    ]


@pytest.mark.parametrize("range_edit", ["exclude_clip", "exclude_span", "trim_in", "trim_out"])
def test_capture_requires_full_clips_for_synchronized_rig(capture_modules, tmp_path, range_edit):
    ctrl = capture_modules.controller.CaptureController()
    lf = capture_modules.lf
    ctrl.source = object()
    ctrl.capture_path = "a.mp4"
    ctrl.video_paths = ["a.mp4", "b.mp4"]
    ctrl.calibration_path = str(tmp_path / "rig.json")
    ctrl.duration = ctrl.range_out = 24.0
    if range_edit == "exclude_clip":
        ctrl._excluded_clips.add(0)
    elif range_edit == "exclude_span":
        ctrl.excluded = [(1.0, 3.0)]
    elif range_edit == "trim_in":
        ctrl.range_in = 1.0
    else:
        ctrl.range_out = 22.0
    lf.slam._resolve_rig_calibration = Mock(return_value={"cameras": ["cam0", "cam1"], "positional": True})
    lf.slam.Session = Mock()
    lf.ui.confirm_dialog = Mock()
    ctrl.start_slam()
    lf.slam.Session.assert_not_called()
    lf.ui.confirm_dialog.assert_not_called()
    assert ctrl.error == "capture.err_rig_range"


def test_capture_rig_rejects_invalid_mapping_before_start(capture_modules, tmp_path):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.capture_path = "front.mp4"
    ctrl.calibration_path = str(tmp_path / "rig.json")
    capture_modules.lf.slam._resolve_rig_calibration = Mock(side_effect=ValueError("Invalid pairing"))
    capture_modules.lf.slam.Session = Mock()
    ctrl.start_slam()
    capture_modules.lf.slam.Session.assert_not_called()
    assert ctrl.calibration_error == "Invalid pairing"


@pytest.mark.parametrize("load_order", ["calibration_first", "mixed", "during_load"])
def test_capture_drop_forwards_calibration_and_masks(capture_modules, tmp_path, load_order):
    ctrl_mod = capture_modules.controller
    fake_lf = capture_modules.lf

    v1 = tmp_path / "cam0.mp4"
    v2 = tmp_path / "cam1.mp4"
    calib = tmp_path / "rig.json"
    mask_png = tmp_path / "mask0.png"
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")
    calib.write_text('{"rig_type":"multi_camera"}', encoding="utf-8")
    mask_png.write_bytes(b"png")

    started_calls = []
    loaded_static_files = []
    loaded_mask_dirs = []

    class FakeSession:
        def start(self, target, **kwargs):
            started_calls.append((target, kwargs))

    class FakePublisher:
        name = ""

        def set_color_mode(self, _):
            pass

        def set_cutaway_mode(self, _):
            pass

        def set_visual_options(self, _):
            pass

    class FakeMaskSpec:
        enable_lens_circle = False
        lens_circle_radius_fraction = 0.455
        enable_rim_occluder = False

        def set_static_lens_mask_file(self, lens, path):
            loaded_static_files.append((lens, path))
            return True

        def load_mask_directory(self, lens, path):
            loaded_mask_dirs.append((lens, path))
            return 2

    def fake_classify(paths):
        return {
            "videos": [str(v1), str(v2)],
            "mcap": [],
            "image_sequences": [],
            "calibration": str(calib) if str(calib) in paths else "",
            "masks": [str(mask_png), str(mask_dir)],
            "unhandled": [],
            "is_clean_slam_drop": True,
        }

    fake_lf.get_scene = lambda: None
    fake_lf.slam = SimpleNamespace(
        _resolve_rig_calibration=lambda *_: {},
        Session=FakeSession,
        ScenePublisher=FakePublisher,
        classify_capture_drop=fake_classify,
    )
    fake_lf.capture.CaptureMaskSpec = FakeMaskSpec
    fake_lf.capture.CaptureRange = lambda: SimpleNamespace(clip_density=[])
    fake_lf.ui.set_panel_enabled = lambda *_: None
    fake_lf.ui.set_main_panel_active_tab = lambda *_: None
    fake_lf.ui.set_bottom_dock_collapsed = lambda *_: None
    fake_lf.ui.activate_bottom_dock_tab = lambda *_: None
    fake_lf.ui.set_bottom_dock_height = lambda *_: None
    fake_lf.ui.add_tick_callback = lambda *_: None
    fake_lf.ui.add_key_handler = lambda *_: None
    fake_lf.ui.request_redraw = lambda *_: None

    ctrl = ctrl_mod.CaptureController()
    src = SimpleNamespace(kind="video", lens_count=2, duration=1.0, frame_count=lambda _: 24)
    paths = [str(v1.resolve()), str(v2.resolve())]
    fake_lf.capture.CaptureRange = lambda: SimpleNamespace(reset=lambda _: None)
    fake_lf.Tensor = SimpleNamespace(full=lambda shape, *_a, **_kw: SimpleNamespace(shape=shape))
    ctrl._sync_range_fields = Mock()
    ctrl._update_coverage = Mock()
    ctrl._start_background_analysis = Mock()
    job = Mock()
    job.result.return_value = (
        src, {}, [], [], None, (None, None), paths[0], {}, paths, [], "auto", ctrl._color_plan())
    ctrl.pool = SimpleNamespace(submit=lambda *_a: job)
    ctrl.request_frame_decode = Mock()
    inputs = [str(v1), str(v2), str(mask_png), str(mask_dir)]
    if load_order == "calibration_first":
        ctrl.open("", calibration_path=str(calib))
    else:
        inputs.append(str(calib))
    ctrl.open(inputs)
    assert ctrl.display_calibration_path() == str(calib.resolve()) and ctrl.loading
    expected_calibration = calib
    if load_order == "during_load":
        expected_calibration = tmp_path / "queued.json"
        ctrl.open("", calibration_path=str(expected_calibration))
    assert ctrl.display_calibration_path() == str(expected_calibration.resolve())
    assert ctrl._poll_jobs()

    assert ctrl.calibration_path == str(expected_calibration.resolve())
    assert ctrl.video_paths == paths
    assert len(ctrl.dropped_mask_paths) == 2

    # Dropping an updated calibration JSON onto an active session preserves loaded videos.
    calib2 = tmp_path / "rig_v2.json"
    calib2.write_text('{"rig_type":"multi_camera"}', encoding="utf-8")
    ctrl.open("", calibration_path=str(calib2))
    assert ctrl.calibration_path == str(calib2.resolve())
    assert ctrl.video_paths == [str(v1.resolve()), str(v2.resolve())]

    ctrl.start_slam()
    assert len(started_calls) == 1
    target, kwargs = started_calls[0]
    assert target == str(v1.resolve())
    assert kwargs["videos"] == [str(v1.resolve()), str(v2.resolve())]
    assert kwargs["calibration"] == str(calib2.resolve())
    assert len(loaded_static_files) == 1
    assert len(loaded_mask_dirs) == 1


@pytest.mark.parametrize("from_recents", [False, True])
@pytest.mark.parametrize("phase", ["ready", "done"])
def test_capture_video_drop_and_recents_append_to_active_source(capture_modules, monkeypatch, from_recents, phase):
    controller = capture_modules.controller.CaptureController()
    controller.source_kind = "video"
    controller.slam_phase = phase
    controller.video_paths = [str(Path("rig.insv").resolve())]
    controller._open_source = Mock()
    monkeypatch.setattr(capture_modules.controller, "get", lambda: controller)
    bundle = dict(videos=["single.mp4"], mcap=[], image_sequences=[], calibration="", masks=[],
                  is_clean_slam_drop=True)
    classify = Mock(return_value=bundle)
    monkeypatch.setattr(capture_modules.lf, "slam", SimpleNamespace(classify_capture_drop=classify), raising=False)
    capture = importlib.import_module(capture_modules.controller.__package__)

    from concurrent.futures import Future

    probe = Future()
    controller.pool = Mock()
    controller.pool.submit.return_value = probe
    if from_recents:
        capture_modules.rail.CaptureRailPanel()._open_recent("single.mp4")
    else:
        capture.open_capture("single.mp4", append_videos=True)

    if phase == "done":
        classify.assert_not_called()
        assert controller._open_source.call_args.args[0] == "single.mp4"
        return
    controller.pool.submit.assert_called_once_with(classify, ["single.mp4"])
    assert controller.loading
    assert not controller._poll_jobs()
    controller._open_source.assert_not_called()
    probe.set_result(bundle)
    assert controller._poll_jobs()
    args = controller._open_source.call_args.args
    assert args[0] == (controller.video_paths[0], str(Path("single.mp4").resolve()))
    assert args[-2:] == (True, None)


@pytest.mark.parametrize("from_recents", [False, True])
def test_capture_can_add_videos_to_extraction_in_occupied_project(capture_modules, monkeypatch, from_recents):
    from concurrent.futures import Future

    lf = capture_modules.lf
    monkeypatch.setattr(lf, "has_scene", lambda: True)
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = active = object()
    ctrl.source_kind = "video"
    ctrl.stage = 2
    ctrl.video_paths = [str(Path("first.mp4").resolve())]
    ctrl.mask_presets = ctrl._default_mask_presets(ctrl.is_fisheye)
    ctrl._open_source = Mock()
    capture = importlib.import_module(capture_modules.controller.__package__)
    if from_recents:
        classify = Mock()
        monkeypatch.setattr(lf, "slam", SimpleNamespace(classify_capture_drop=classify), raising=False)
        monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
        probe = Future()
        ctrl.pool = Mock()
        ctrl.pool.submit.return_value = probe
        capture_modules.rail.CaptureRailPanel()._open_recent("second.mp4")
        ctrl.pool.submit.assert_called_once_with(classify, ["second.mp4"])
        probe.set_result(dict(videos=["second.mp4"], mcap=[], image_sequences=[], calibration="",
                              masks=[], is_clean_slam_drop=True))
        assert ctrl._poll_jobs()
    else:
        monkeypatch.setattr(capture, "pick_capture_paths", lambda: ["second.mp4"])
        ctrl.add_videos()

    ctrl._open_source.assert_called_once()
    assert ctrl._open_source.call_args.args[0] == tuple(str(Path(p).resolve()) for p in ("first.mp4", "second.mp4"))
    assert ctrl.source is active
    assert not ctrl.error


def test_capture_mixed_append_drop_reuses_classification(capture_modules, monkeypatch, tmp_path):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = active = object()
    ctrl.source_kind = "video"
    ctrl.mask_presets = ctrl._default_mask_presets(ctrl.is_fisheye)
    video = tmp_path / "source.mp4"
    video.touch()
    calibration = tmp_path / "rig.json"
    calibration.touch()
    bundle = dict(videos=[str(video)], mcap=[], image_sequences=[], calibration=str(calibration),
                  masks=[], is_clean_slam_drop=True)
    classify = Mock(return_value=bundle)
    monkeypatch.setattr(capture_modules.lf, "slam", SimpleNamespace(classify_capture_drop=classify), raising=False)
    from concurrent.futures import Future

    probe, opening, rejected = Future(), Future(), Future()
    ctrl.pool = Mock()
    ctrl.pool.submit.side_effect = [probe, opening, rejected]
    ctrl.open([str(video), str(calibration)], append_videos=True)
    ctrl.pool.submit.assert_called_once_with(classify, [str(video), str(calibration)])
    assert not ctrl._poll_jobs()
    assert ctrl.source is active
    probe.set_result(bundle)
    assert ctrl._poll_jobs()
    assert ctrl._jobs["open"][-2] == str(calibration.resolve())
    classify.assert_not_called()
    assert ctrl.source is active

    opening.set_exception(RuntimeError("Open failed"))
    ctrl._poll_jobs()
    ctrl.pool.reset_mock()
    ctrl.open([str(video), str(calibration)], append_videos=True)
    ctrl.pool.submit.assert_called_once_with(classify, [str(video), str(calibration)])
    rejected.set_exception(RuntimeError("Probe failure"))
    assert ctrl._poll_jobs()
    assert ctrl.error and ctrl.source is active and not ctrl.loading


def test_capture_probes_recent_folder_without_blocking_source_controls(capture_modules, monkeypatch, tmp_path):
    from concurrent.futures import Future

    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = active = object()
    ctrl.capture_path = "rig.insv"
    ctrl.source_kind = "video"
    ctrl.mask_presets = ctrl._default_mask_presets(ctrl.is_fisheye)
    ctrl.ensure_hooks = Mock()
    ctrl._open_source = Mock()
    future = Future()
    ctrl.pool = Mock()
    ctrl.pool.submit.return_value = future
    classify = Mock()
    monkeypatch.setattr(capture_modules.lf, "slam", SimpleNamespace(classify_capture_drop=classify), raising=False)

    ctrl.open(str(tmp_path), append_videos=True)
    ctrl.pool.submit.assert_called_once_with(classify, [str(tmp_path)])
    assert ctrl.loading and ctrl.source is active
    ctrl._poll_jobs()
    ctrl._open_source.assert_not_called()

    bundle = dict(videos=[], mcap=[], image_sequences=[str(tmp_path)], calibration="",
                  masks=[], is_clean_slam_drop=True)
    future.set_result(bundle)
    assert ctrl._poll_jobs()
    assert not ctrl.loading and ctrl.source is active
    ctrl._open_source.assert_called_once_with(str(tmp_path), 1, False, "", "", (), False, bundle)


def test_capture_reset_starts_analysis_for_replacement_before_stale_job_finishes(capture_modules):
    from concurrent.futures import Future

    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    stale, fresh = Future(), Future()
    assert stale.set_running_or_notify_cancel()
    ctrl._preview_analysis = (ctrl.source, stale)
    ctrl.pool = Mock()
    ctrl.pool.submit.return_value = fresh

    ctrl.reset()
    ctrl.source = SimpleNamespace(frame_count=lambda _lens: 10)
    ctrl._start_preview_analysis()
    ctrl.pool.submit.assert_called_once()
    assert not stale.done()
    stale.set_result([1.0])
    assert not ctrl._poll_jobs()
    fresh.set_result([2.0])
    assert ctrl._poll_jobs()
    assert ctrl._preview_analysis is None


def test_capture_replacement_blocks_edits_and_omits_range_frame_export(capture_modules):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = Mock()
    ctrl.capture_range = Mock()
    ctrl.loading = True
    ctrl.set_in(1.0)
    ctrl.clear_sam()

    ctrl.capture_range.set_in.assert_not_called()
    assert not hasattr(ctrl, "export_frames")
    rail_rml = (ROOT / "src/visualizer/gui/rmlui/resources/capture_rail.rml").read_text(encoding="utf-8")
    assert "export_frames" not in rail_rml


def test_capture_discard_confirmation_is_bound_to_source(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = source = object()
    ctrl.range_in = 1.0
    confirm = Mock()
    monkeypatch.setattr(capture_modules.lf.ui, "confirm_dialog", confirm, raising=False)
    action = ctrl.close_capture = Mock()
    ctrl.clear_source()
    done = confirm.call_args.args[-1]
    done("common.cancel")
    action.assert_not_called()
    done("exit_popup.discard")
    action.assert_called_once()
    ctrl.source = object()
    done("exit_popup.discard")
    assert ctrl.source is not source and action.call_count == 1


def test_capture_waits_for_posted_sharpness_samples_before_finishing_analysis(capture_modules):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.sharpness = [0.1, 0.9]
    ctrl.frame_count = 2
    ctrl.frame_times = [0.0, 0.5]
    ctrl._preview_analysis = (ctrl.source, Mock())
    ctrl.rail_handle = Mock()

    final_sample = Mock()
    ctrl.post(final_sample)

    assert not ctrl._poll_jobs()
    ctrl._posted.pop(0)()
    assert ctrl._poll_jobs()
    final_sample.assert_called_once()

    assert ctrl._preview_analysis is None


def test_capture_failed_replacement_preserves_active_source(capture_modules, tmp_path):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    ctrl.source = source = object()
    ctrl.capture_path = "original.insv"
    ctrl.status[1] = "done"
    ctrl.range_in = 0.25
    ctrl._confirm_source_change = lambda action: action()
    ctrl.close_capture = Mock()
    job = Mock()
    job.result.side_effect = RuntimeError("Incompatible source")
    ctrl.pool = SimpleNamespace(submit=lambda *_a: job)
    path = tmp_path / "replacement.mp4"
    path.touch()

    ctrl.open(str(path))
    assert ctrl._poll_jobs()
    assert ctrl.source is source and ctrl.capture_path == "original.insv"
    assert ctrl.status[1] == "done" and not ctrl.loading and ctrl.range_in == 0.25
    ctrl.close_capture.assert_not_called()

    empty = module.CaptureController()
    empty.close_capture = Mock()
    empty.pool = SimpleNamespace(submit=lambda *_a: job)
    empty.open(str(path))
    assert empty._poll_jobs()
    assert empty.source is None and not empty.capture_path
    assert empty.status[1] == "error" and not empty.loading


@pytest.mark.parametrize("format_name, undistort", [("bin", False), ("txt", False), ("bin", True), ("txt", True)])
def test_capture_train_prefers_zero_copy_in_memory_handoff_and_falls_back_on_explicit_output(
    capture_modules, tmp_path, format_name, undistort
):
    ctrl_mod = capture_modules.controller
    fake_lf = capture_modules.lf

    handoff_calls = []
    export_calls = []
    load_file_calls = []

    class FakeSession:
        def _prepare_handoff(self, _frame_selection, _scene_generation):
            def apply():
                handoff_calls.append(True)
                fake_params.mask_mode = "ignore"
                return {"cameras": 12, "points": 5000, "masks": 4, "staging_root": str(tmp_path), "in_memory": True}

            return apply

        _validate_dataset_destination = Mock()

        def export_colmap(self, out_dir, *_args, **kwargs):
            assert kwargs["binary"] == (format_name == "bin")
            assert kwargs["undistort"] is undistort
            export_calls.append(out_dir)
            (Path(out_dir) / "sparse").mkdir()

    fake_params = SimpleNamespace(
        has_params=lambda: True,
        mask_mode=None,
        gut=True,
        undistort=False,
        pose_opt=False,
        bg_mode=None,
    )
    fake_lf.MaskMode = SimpleNamespace(IGNORE="ignore", NONE="none")
    fake_lf.BackgroundMode = SimpleNamespace(SKYSPHERE="skysphere")
    fake_lf.get_render_settings = lambda: SimpleNamespace(point_cloud_mode=True)
    fake_lf.optimization_params = lambda: fake_params
    fake_lf.load_file = lambda *a, **kw: load_file_calls.append((a, kw))
    fake_lf.ui.set_panel_enabled = lambda *_: None
    fake_lf.ui.set_bottom_dock_collapsed = lambda *_: None
    fake_lf.ui.activate_bottom_dock_tab = lambda *_: None
    fake_lf.ui.set_bottom_dock_height = lambda *_: None

    ctrl = ctrl_mod.CaptureController()
    ctrl.capture_path = str(tmp_path / "walk.mp4")
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    ctrl.session = FakeSession()

    # A transient handoff should stay in memory regardless of persistent export options.
    ctrl.dataset_export_format = format_name
    ctrl.dataset_export_undistort = undistort
    ctrl.train()
    ctrl.handoff_future.result(timeout=5)
    assert not handoff_calls
    ctrl._poll_handoff()
    assert len(handoff_calls) == 1
    assert len(export_calls) == 0
    assert len(load_file_calls) == 0
    assert ctrl.handoff_phase == "loading"
    assert ctrl.handoff_counts.get("in_memory") is True
    assert ctrl.handoff_counts.get("masks") == 4
    assert fake_params.mask_mode == "ignore"

    # 2. Explicit output_dir still triggers disk COLMAP export cleanly.
    ctrl.handoff_phase = "ready"
    explicit_dir = tmp_path / "explicit_colmap_out"
    try:
        ctrl.train(output_dir=str(explicit_dir))
        assert ctrl.handoff_phase == "exporting"
        ctrl.export_future.result(timeout=5)
        ctrl._poll_handoff()
    finally:
        ctrl.pool.shutdown(wait=True)

    assert len(handoff_calls) == 1 and len(export_calls) == 1
    assert (explicit_dir / "sparse").is_dir()
    assert load_file_calls[0][0] == (str(explicit_dir),)


def test_capture_clip_drag_previews_order_and_restores_it_on_cancel(capture_modules, monkeypatch):
    state = SimpleNamespace(
        source=object(),
        clips=[{"path": path} for path in ("a.mov", "b.mov", "c.mov")],
        can_reorder_videos=lambda: True,
        move_video=Mock(),
    )
    monkeypatch.setattr(capture_modules.controller, "get", lambda: state)
    panel = capture_modules.rail.CaptureRailPanel()
    container = Mock()
    elements = {"cs-clip-slots": container}
    for i, top in enumerate((100.0, 130.0, 160.0)):
        elements[f"cs-clip-slot-{i}"] = SimpleNamespace(absolute_top=top)
        elements[f"cs-clip-{i}"] = Mock(absolute_top=top)
        elements[f"cs-clip-idx-{i}"] = Mock()
    panel._doc = SimpleNamespace(get_element_by_id=elements.get)

    start = SimpleNamespace(get_parameter={"mouse_y": "110"}.get)
    move = SimpleNamespace(get_parameter={"mouse_y": "148"}.get)
    panel._start_clip_drag(start, 0)
    container.set_class.assert_called_with("is-reordering", True)
    elements["cs-clip-0"].set_class.assert_called_with("is-dragged", True)

    panel._move_clip_drag(move)
    elements["cs-clip-0"].set_property.assert_called_with("top", "38px")
    panel._preview_clip_drop(2)
    for i, offset in enumerate(("38px", "-30px", "-30px")):
        elements[f"cs-clip-{i}"].set_property.assert_called_with("top", offset)
    for i, number in enumerate(("3", "1", "2")):
        elements[f"cs-clip-idx-{i}"].set_inner_rml.assert_called_with(number)

    panel._end_clip_drag(None)
    container.set_class.assert_called_with("is-reordering", False)
    for i in range(3):
        elements[f"cs-clip-{i}"].remove_property.assert_called_with("top")
        elements[f"cs-clip-{i}"].set_class.assert_called_with("is-dragged", False)
        elements[f"cs-clip-idx-{i}"].set_inner_rml.assert_called_with(str(i + 1))
    state.move_video.assert_not_called()


def test_capture_reorder_grips_survive_stage_roundtrip_and_cancel_clears_focus(capture_modules, tmp_path, monkeypatch):
    ctrl_mod = capture_modules.controller
    rail_mod = capture_modules.rail
    fake_lf = capture_modules.lf

    clip_a = tmp_path / "a.mp4"
    clip_b = tmp_path / "b.mp4"
    clip_a.write_bytes(b"a")
    clip_b.write_bytes(b"b")

    ctrl = ctrl_mod.CaptureController()
    ctrl.source_kind = "video"
    ctrl.slam_phase = "ready"
    ctrl.stage = 1
    ctrl.capture_path = str(clip_a)
    ctrl.video_paths = [str(clip_a), str(clip_b)]
    ctrl.clips = [
        {"path": str(clip_a), "display_name": "a.mp4", "start_time": 0.0, "duration": 2.0,
         "start_frame": 0, "frame_count": 60, "width": 640, "height": 360, "fps": 30.0},
        {"path": str(clip_b), "display_name": "b.mp4", "start_time": 2.0, "duration": 2.0,
         "start_frame": 60, "frame_count": 60, "width": 640, "height": 360, "fps": 30.0},
    ]
    ctrl.frame_times = [i / 30.0 for i in range(120)]
    ctrl.duration = 4.0
    ctrl.range_out = 4.0

    with_videos_calls = []
    fake_reordered = SimpleNamespace(
        kind="video",
        metadata=lambda: {},
        lenses=lambda: [{"width": 640, "height": 360, "is_fisheye": False}],
        frame_times=lambda _l: [0.0],
        video_paths=[str(clip_b), str(clip_a)],
        clips=lambda: [],
        odometry=lambda: None,
        lens_count=1,
        read_preview=lambda *_a: None,
    )
    ctrl.source = SimpleNamespace(
        clip_index_for_frame=lambda _f: 0,
        with_videos=lambda paths, cancellation=None: (with_videos_calls.append(list(paths)), fake_reordered)[1],
    )

    monkeypatch.setattr(rail_mod.controller_mod, "get", lambda: ctrl)

    class FakeEl:
        def __init__(self):
            self.rml = ""
            self.attrs = {}
            self.listeners = {}

        def set_inner_rml(self, rml):
            self.rml = rml

        def set_attribute(self, k, v):
            self.attrs[k] = v

        def add_event_listener(self, ev, fn):
            self.listeners[ev] = fn

        def focus(self):
            pass

    elements = {"cs-clips": FakeEl(), "cs-review-clips": FakeEl()}

    class FakeDoc:
        def get_element_by_id(self, eid):
            if eid not in elements:
                elements[eid] = FakeEl()
            return elements[eid]

    panel = rail_mod.CaptureRailPanel()
    doc = FakeDoc()

    # Stage 1 shows reorder grips; Stage 3 hides them (same cs-clips container); returning to Stage 1 restores them.
    panel.on_update(doc)
    assert "cs-clip-grip" in elements["cs-clips"].rml

    ctrl.stage = 3
    panel.on_update(doc)
    assert "cs-clip-grip" not in elements["cs-clips"].rml

    ctrl.stage = 1
    panel.on_update(doc)
    assert "cs-clip-grip" in elements["cs-clips"].rml

    # Cancelling discard dialog during keyboard reorder must not leave stale _clip_focus_path.
    ctrl.range_in = 0.5  # unsaved edit forces confirm_dialog
    confirm = Mock()
    monkeypatch.setattr(fake_lf.ui, "confirm_dialog", confirm, raising=False)
    submitted = []
    ctrl.pool = SimpleNamespace(
        submit=lambda fn: (submitted.append(fn), SimpleNamespace(add_done_callback=lambda _cb: None))[1]
    )
    event = SimpleNamespace(
        get_parameter=lambda _k, _d="0": str(rail_mod.KI_DOWN),
        stop_propagation=lambda: None,
    )
    panel._reorder_clip_with_key(event, 0)
    confirm.assert_called_once()
    assert panel._clip_focus_path is None
    confirm.call_args.args[-1]("common.cancel")
    assert panel._clip_focus_path is None
    assert len(submitted) == 0

    # Confirming discard sets focus target and runs previous.with_videos(reordered_paths).
    confirm.call_args.args[-1]("exit_popup.discard")
    assert panel._clip_focus_path == str(clip_a)
    assert len(submitted) == 1
    fake_lf.capture.open = Mock(side_effect=AssertionError("expected cached with_videos"))
    submitted[0]()
    assert with_videos_calls == [[str(clip_b), str(clip_a)]]


def test_capture_open_single_directory_auto_discovers_rig_calibration(capture_modules, tmp_path, monkeypatch):
    ctrl_mod = capture_modules.controller
    fake_lf = capture_modules.lf

    cap_dir = tmp_path / "rig_capture"
    cap_dir.mkdir()
    clips = [cap_dir / f"cam{i}.mp4" for i in range(3)]
    for clip in clips:
        clip.write_bytes(b"mp4")
    calib = cap_dir / "rig.json"
    calib.write_text('{"rig_type": "multi_camera", "cameras": []}')

    def fake_classify(paths):
        assert paths == [str(cap_dir)]
        return {
            "videos": [str(c) for c in clips],
            "calibration": str(calib),
            "masks": [],
            "mcap": [],
            "image_sequences": [],
            "is_clean_slam_drop": True,
        }

    monkeypatch.setattr(fake_lf, "get_scene", lambda: None, raising=False)
    monkeypatch.setattr(fake_lf.slam, "classify_capture_drop", fake_classify, raising=False)
    monkeypatch.setattr(fake_lf.ui, "set_main_panel_active_tab", lambda *_: None, raising=False)
    monkeypatch.setattr(fake_lf.ui, "set_panel_enabled", lambda *_: None, raising=False)
    monkeypatch.setattr(fake_lf.ui, "set_bottom_dock_collapsed", lambda *_: None, raising=False)
    monkeypatch.setattr(fake_lf.ui, "activate_bottom_dock_tab", lambda *_: None, raising=False)

    for open_arg in (str(cap_dir), [str(cap_dir)]):
        ctrl = ctrl_mod.CaptureController()
        opened_arg = []
        fake_src = SimpleNamespace(
            kind="video",
            metadata=lambda: {},
            lenses=lambda: [{"width": 640, "height": 480, "is_fisheye": True}],
            frame_times=lambda _l: [0.0],
            video_paths=[str(c) for c in clips],
            clips=lambda: [],
            odometry=lambda: None,
            lens_count=1,
            read_preview=lambda *_a: None,
        )
        monkeypatch.setattr(
            fake_lf.capture, "open", lambda p, cancellation=None: (opened_arg.append(p), fake_src)[1], raising=False
        )
        submitted = []
        ctrl.pool = SimpleNamespace(
            submit=lambda fn: (submitted.append(fn), SimpleNamespace(add_done_callback=lambda _cb: None))[1]
        )
        ctrl.open(open_arg, initial_stage=1, auto_start=False)
        assert ctrl.calibration_path == str(calib)
        assert len(submitted) == 1
        submitted[0]()
        assert opened_arg == [[str(c) for c in clips]]


def test_capture_rail_and_timeline_slam_steps_stay_in_sync(capture_modules, monkeypatch):
    import xml.etree.ElementTree as ET

    ctrl = capture_modules.controller.CaptureController()
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    monkeypatch.setattr(capture_modules.rail.controller_mod, "get", lambda: ctrl)
    monkeypatch.setattr(capture_modules.timeline.controller_mod, "get", lambda: ctrl)

    class ModelCapture:
        def __init__(self):
            self.bindings = {}

        def bind_func(self, name, fn):
            self.bindings[name] = fn

        def bind(self, name, getter, _setter=None):
            self.bindings[name] = getter

        def bind_event(self, _name, _fn):
            pass

        def bind_record_list(self, _name):
            pass

        def get_handle(self):
            return SimpleNamespace(dirty=lambda *_: None, dirty_all=lambda: None, update_record_list=lambda *_: None)

    rail_model = ModelCapture()
    timeline_model = ModelCapture()
    capture_modules.rail.CaptureRailPanel().on_bind_model(
        SimpleNamespace(create_data_model=lambda _name: rail_model)
    )
    capture_modules.timeline.CaptureTimelinePanel().on_bind_model(
        SimpleNamespace(create_data_model=lambda _name: timeline_model)
    )

    def read_states():
        rail_active = [bool(rail_model.bindings[f"step{i}_on"]()) for i in range(4)]
        rail_done = [bool(rail_model.bindings[f"step{i}_done"]()) for i in range(4)]
        tl_active = [bool(timeline_model.bindings[f"step{i}_active"]()) for i in range(4)]
        tl_done = [bool(timeline_model.bindings[f"step{i}_done"]()) for i in range(4)]
        assert rail_active == tl_active
        assert rail_done == tl_done
        return rail_active, rail_done

    # Idle / stopped: nothing lit or done in either panel.
    for idle_phase in ("ready", "stopped"):
        ctrl.slam_phase = idle_phase
        ctrl.snap = {"phase": "tracking", "state": "Tracking", "loop_closures": 54}
        active, done = read_states()
        assert active == [False, False, False, False]
        assert done == [False, False, False, False]
        assert not rail_model.bindings["step3_has_progress"]()

    # Tracking with live loop closures: ONLY step 0 active (step 1 must not light out of sync).
    ctrl.slam_phase = "running"
    ctrl.snap = {"phase": "tracking", "state": "Tracking", "loop_closures": 54, "keyframes": 1733}
    active, done = read_states()
    assert active == [True, False, False, False]
    assert done == [False, False, False, False]
    assert rail_model.bindings["step1_v"]() == "54 loops"
    assert not rail_model.bindings["step3_has_progress"]()

    # Dedicated loop-closure phase: step 0 done, step 1 active.
    ctrl.slam_phase = "finishing"
    ctrl.snap = {"phase": "loop_closure", "state": "Closing loops", "loop_closures": 54}
    active, done = read_states()
    assert active == [False, True, False, False]
    assert done == [True, False, False, False]

    # Refining / post-tracking optimization: steps 0-1 done, step 2 active.
    ctrl.slam_phase = "finishing"
    ctrl.snap = {"phase": "refining", "state": "Refining", "message": "Finishing map optimization"}
    active, done = read_states()
    assert active == [False, False, True, False]
    assert done == [True, True, False, False]
    assert not rail_model.bindings["step3_has_progress"]()

    # Colorizing / draining depth: steps 0-2 done, step 3 active with progress bar enabled.
    ctrl.snap = {
        "phase": "colorizing",
        "state": "Draining depth",
        "depth_message": "Estimating depth 4/10",
        "depth_views": 4,
        "depth_total": 10,
    }
    active, done = read_states()
    assert active == [False, False, False, True]
    assert done == [True, True, True, False]
    assert rail_model.bindings["step3_has_progress"]()
    assert 0.05 < float(rail_model.bindings["track_progress"]()) < 0.98

    # Done: all 4 steps done, none active.
    ctrl.slam_phase = "done"
    ctrl.snap = {"phase": "finished", "state": "Colorizing", "loop_closures": 57}
    active, done = read_states()
    assert active == [False, False, False, False]
    assert done == [True, True, True, True]
    assert not rail_model.bindings["step3_has_progress"]()

    # Verify capture_rail.rml binds the step 0, step 2 (refining), and step 3 progress bars cleanly inside Stage 4's cs-steps container.
    rml = ROOT / "src/visualizer/gui/rmlui/resources/capture_rail.rml"
    root = ET.fromstring(rml.read_text(encoding="utf-8"))
    steps_box = next(el for el in root.iter("div") if "cs-steps" in el.get("class", "").split())
    step_bars = [el.get("data-if") for el in steps_box.iter("progress") if "cs-step-progress" in el.get("class", "").split()]
    assert step_bars == ["step0_on", "step2_on", "step3_has_progress"]


def test_capture_operator_mask_stage3_flow_live_preview_and_slam_overlay(capture_modules, monkeypatch):
    fake_lf = capture_modules.lf
    ctrl = capture_modules.controller.CaptureController()
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    monkeypatch.setattr(capture_modules.rail.controller_mod, "get", lambda: ctrl)
    monkeypatch.setattr(capture_modules.timeline.controller_mod, "get", lambda: ctrl)
    fake_pal = SimpleNamespace(
        primary=(0.2, 0.5, 0.9, 1.0), primary_dim=(0.2, 0.5, 0.9, 0.4),
        success=(0.2, 0.8, 0.4, 1.0), warning=(0.9, 0.7, 0.2, 1.0), error=(0.9, 0.3, 0.3, 1.0),
        info=(0.3, 0.7, 0.9, 1.0), text=(1.0, 1.0, 1.0, 1.0), text_dim=(0.7, 0.7, 0.7, 1.0),
        border=(0.3, 0.3, 0.3, 1.0), surface=(0.1, 0.1, 0.1, 1.0),
        surface_bright=(0.2, 0.2, 0.2, 1.0), background=(0.05, 0.05, 0.05, 1.0),
    )
    monkeypatch.setattr(fake_lf.ui, "theme", lambda: SimpleNamespace(palette=fake_pal), raising=False)

    class FakeTensor:
        def __init__(self, shape, tag="t"):
            self.shape = shape
            self.tag = tag
            self.numel = 1
            for d in shape:
                self.numel *= d

        def clone(self):
            return FakeTensor(self.shape, self.tag)

    class FakeMaskSpec:
        def __init__(self):
            self.enable_lens_circle = False
            self.lens_circle_radius_fraction = 0.455
            self.enable_rim_occluder = False
            self.merged_operator_jobs = []

        def merge_operator_job(self, job):
            self.merged_operator_jobs.append(job)

        def set_static_lens_mask(self, *_a):
            pass

        def set_static_lens_unmask(self, *_a):
            pass

        def set_clip_mask(self, *_a):
            pass

        def set_clip_unmask(self, *_a):
            pass

        def set_frame_mask(self, *_a, **_k):
            pass

        def set_frame_mask_path(self, *_a):
            pass

    monkeypatch.setattr(fake_lf.capture, "CaptureMaskSpec", FakeMaskSpec, raising=False)
    monkeypatch.setattr(fake_lf.capture, "valid_to_masked_u8", lambda t, h, w: FakeTensor((h, w), f"inv:{t.tag}"), raising=False)
    monkeypatch.setattr(fake_lf.capture, "mask_any_nonzero", lambda t: t is not None, raising=False)
    monkeypatch.setattr(
        fake_lf.capture,
        "mask_coverage",
        lambda _h, _w, _c, _o, op, _p=None: {"rim": 0.0, "paint": 0.0, "sam": 0.12 if op is not None else 0.0, "masked": 0.35 if op is not None else 0.23},
        raising=False,
    )
    compose_calls = []
    monkeypatch.setattr(
        fake_lf.capture,
        "compose_mask_well",
        lambda **kw: (compose_calls.append(kw), FakeTensor((364, 364, 3), "composed"))[1],
        raising=False,
    )

    jobs_created = []

    class FakeOperatorJob:
        def __init__(self, status_seq, previews=None, frames=120):
            self._status_seq = list(status_seq)
            self._idx = 0
            self._previews = list(previews or [])
            self._pidx = 0
            self._frames = frames
            self.cancelled = False

        def cancel(self):
            self.cancelled = True
            self._status_seq[-1] = {
                "running": False,
                "done": True,
                "cancelled": True,
                "phase": "cancelled",
                "progress": 0.4,
                "operator_status": "cancelled",
                "error": "",
            }
            self._idx = len(self._status_seq) - 1

        def status(self):
            return dict(self._status_seq[min(self._idx, len(self._status_seq) - 1)])

        def advance(self):
            if self._idx + 1 < len(self._status_seq):
                self._idx += 1
            if self._pidx + 1 < len(self._previews):
                self._pidx += 1

        def live_preview(self):
            if not self._previews:
                return (None, None, 0)
            return self._previews[min(self._pidx, len(self._previews) - 1)]

        def preview_mask(self, lens, frame_idx, w=364, h=364):
            return FakeTensor((h, w), f"op_l{lens}_f{frame_idx}") if self._frames > 0 else None

        def frame_count(self, _lens):
            return self._frames

        def masked_frame_indices(self, _lens):
            return [0, 3, 6] if self._frames > 0 else []

    next_job_factory = [None]

    source = SimpleNamespace(
        kind="video",
        lens_count=2,
        nearest_frame=lambda _lens, t: min(9, max(0, int(round(t)))),
        clip_index_for_frame=lambda _idx: 0,
        set_color_options=Mock(),
        select_frames=lambda _rng: list(range(10)),
        find_operator_masks=lambda rng, fps=30.0, **kw: (
            jobs_created.append((rng, fps, kw, next_job_factory[0]())) or jobs_created[-1][3]
        ),
    )

    ctrl.capture_path = "/tmp/tata.osv"
    ctrl.source = source
    ctrl.source_kind = "video"
    ctrl.is_fisheye = True
    ctrl.lens_count = 2
    ctrl.frame_count = 10
    ctrl.duration = 10.0
    ctrl.frame_times = [float(i) for i in range(10)]
    ctrl.range_in = 0.0
    ctrl.range_out = 10.0
    ctrl.clips = [{"path": "/tmp/tata.osv", "start_time": 0.0, "duration": 10.0, "start_frame": 0, "frame_count": 10, "fps": 30.0}]
    ctrl.displayed = (0, FakeTensor((364, 364, 3), "disp0"), FakeTensor((364, 364, 3), "disp1"))
    ctrl.status = {1: "done", 2: "done", 3: "ready", 4: "ready", 5: "locked"}
    ctrl.stage = 4
    ctrl.auto_operator_mask = True
    ctrl.capture_range = SimpleNamespace(
        in_time=0.0, out_time=10.0, excluded_spans=[], clip_density=[], clip_density_param=[],
        normalize=lambda _d: None, is_time_kept=lambda _t: True,
    )

    # Non-video dual-fisheye (e.g. Tersus MCAP) does not expose video operator masking.
    ctrl.source_kind = "tersus_mcap"
    assert not ctrl.operator_mask_supported()
    ctrl.source_kind = "video"
    assert ctrl.operator_mask_supported() and ctrl.operator_mask_job_supported()

    live0 = FakeTensor((364, 364, 3), "live0")
    live1 = FakeTensor((364, 364, 3), "live1")
    next_job_factory[0] = lambda: FakeOperatorJob(
        status_seq=[
            {"running": True, "done": False, "cancelled": False, "phase": "loading", "completed": 0, "total": 0, "clip_index": 0, "clip_count": 1, "lens": 0, "progress": 0.0, "operator_status": "off", "error": ""},
            {"running": True, "done": False, "cancelled": False, "phase": "locating", "completed": 8, "total": 24, "clip_index": 0, "clip_count": 1, "lens": 0, "progress": 0.1, "operator_status": "off", "error": ""},
            {"running": True, "done": False, "cancelled": False, "phase": "tracking", "completed": 48, "total": 160, "clip_index": 0, "clip_count": 1, "lens": 0, "progress": 0.51, "operator_status": "off", "error": ""},
            {"running": False, "done": True, "cancelled": False, "phase": "done", "completed": 160, "total": 160, "clip_index": 0, "clip_count": 1, "lens": 1, "progress": 1.0, "operator_status": "masked", "error": ""},
        ],
        previews=[(None, None, 0), (live0, live1, 1), (live0, live1, 2)],
        frames=120,
    )

    start_calls = []
    publisher = Mock(name="pub")
    publisher.name = ""
    fake_lf.slam = SimpleNamespace(
        Session=lambda: SimpleNamespace(start=lambda *a, **kw: start_calls.append((a, kw))),
        ScenePublisher=lambda: publisher,
        _validate_work_directory=Mock(),
    )

    # Clicking Start SLAM from Stage 4 redirects cleanly to Stage 3 operator masking first.
    ctrl.start_slam()
    assert len(start_calls) == 0
    assert len(jobs_created) == 1
    assert ctrl.stage == 3
    assert ctrl.timeline_mode == "mask"
    assert ctrl.operator_mask_running()
    assert ctrl.mask_edit_locked()
    assert ctrl.input_color_locked()
    assert ctrl.source_change_blocked()

    # Cannot leave Stage 3 while operator masking runs.
    ctrl.open_stage(4)
    assert ctrl.stage == 3

    job = jobs_created[0][3]
    tl = capture_modules.timeline.CaptureTimelinePanel()
    rail = capture_modules.rail.CaptureRailPanel()

    # Phase 2: locating with live previews
    job.advance()
    assert ctrl._poll_operator_mask()
    assert "8 / 24" in rail._mask_busy_text()
    assert rail._mask_busy_has_progress()
    assert float(rail._mask_busy_progress()) == pytest.approx(0.1)
    k0, img0, _ = tl._well_image(ctrl, 0)
    k1, img1, _ = tl._well_image(ctrl, 1)
    assert k0[0] == "operator-live" and img0 is live0
    assert k1[0] == "operator-live" and img1 is live1

    # Phase 3: tracking with frame counts & %
    job.advance()
    assert ctrl._poll_operator_mask()
    assert "48 / 160" in rail._mask_busy_text()
    assert "51%" in rail._mask_busy_text()
    assert "48 / 160" in tl._lens_foot(0)

    # Phase 4: completion automatically starts SLAM with precomputed automatic masks (operator_mask=False -> no duplicate pass!)
    job.advance()
    assert ctrl._poll_operator_mask()
    assert not ctrl.operator_mask_running()
    assert ctrl.operator_mask_has_masks()
    assert ctrl.stage == 4
    assert ctrl.timeline_mode == "match"
    assert len(start_calls) == 1
    assert start_calls[0][1]["operator_mask"] is False
    assert start_calls[0][1]["realtime"] is False
    assert start_calls[0][1]["capture_masks"].merged_operator_jobs == [job]

    # During Stage 4 startup ("opening"), _track_progress reports startup_progress (not stuck at 0)
    # and match preview does NOT overlay stale frame-0 masks onto startup frames.
    ctrl.match_images = [FakeTensor((364, 364, 3), "m0"), FakeTensor((364, 364, 3), "m1")]
    ctrl.snap = {"phase": "opening", "startup_progress": 0.42, "timestamp": 0.0}
    assert float(rail._track_progress()) == pytest.approx(0.42)
    compose_calls.clear()
    _mk, img_open, _ = tl._well_image(ctrl, 0)
    assert len(compose_calls) == 0
    assert img_open is ctrl.match_images[0]

    # During Stage 4 live tracking, LENS 1 / LENS 2 overlay the operator mask!
    ctrl.snap = {"phase": "tracking", "timestamp": 3.0}
    ctrl.match_lens_rev = [2, 2]
    _mk, img_trk, _ = tl._well_image(ctrl, 0)
    assert len(compose_calls) == 1
    assert compose_calls[0]["sam_masked"].tag == "inv:op_l0_f3"
    assert img_trk.tag == "composed"

    # Toggling vis_slam_mask hides the live overlay cleanly.
    ctrl.visual_opts["show_slam_mask"] = False
    ctrl.match_lens_rev = [3, 3]
    compose_calls.clear()
    _mk, img_no_mask, _ = tl._well_image(ctrl, 0)
    assert len(compose_calls) == 0
    assert img_no_mask is ctrl.match_images[0]

    # Cancel flow: stopping operator masking must NOT auto-start SLAM.
    ctrl.slam_phase = "ready"
    ctrl.stage = 3
    ctrl.invalidate_operator_mask()
    start_calls.clear()
    next_job_factory[0] = lambda: FakeOperatorJob(
        status_seq=[
            {"running": True, "done": False, "cancelled": False, "phase": "locating", "completed": 2, "total": 24, "clip_index": 0, "clip_count": 1, "lens": 0, "progress": 0.05, "operator_status": "off", "error": ""},
            {"running": False, "done": True, "cancelled": False, "phase": "done", "completed": 24, "total": 24, "clip_index": 0, "clip_count": 1, "lens": 0, "progress": 1.0, "operator_status": "masked", "error": ""},
        ],
    )
    ctrl.start_slam()
    assert ctrl.operator_mask_running()
    ctrl.cancel_operator_mask()
    ctrl._poll_operator_mask()
    assert len(start_calls) == 0
    assert ctrl.stage == 3
    assert ctrl.operator_mask_needs_run()

    # not_found flow: completes without infinite loop and surfaces status in Stage 5 _result_masks.
    next_job_factory[0] = lambda: FakeOperatorJob(
        status_seq=[
            {"running": True, "done": False, "cancelled": False, "phase": "locating", "completed": 10, "total": 24, "clip_index": 0, "clip_count": 1, "lens": 0, "progress": 0.2, "operator_status": "off", "error": ""},
            {"running": False, "done": True, "cancelled": False, "phase": "done", "completed": 24, "total": 24, "clip_index": 0, "clip_count": 1, "lens": 0, "progress": 1.0, "operator_status": "not_found", "error": ""},
        ],
        frames=0,
    )
    ctrl.start_slam()
    jobs_created[-1][3].advance()
    ctrl._poll_operator_mask()
    assert len(start_calls) == 1
    assert start_calls[0][1]["operator_mask"] is False
    ctrl.snap = {"operator_mask": "off"}
    assert "capture.operator_not_found" in rail._result_masks()

    # Stage 3 operator masks survive Stage 4 slam_fps changes (30 -> 15 -> 2 -> 30)
    # and calibration_path changes, and start_slam() reuses them with zero duplicate runs.
    ctrl.slam_phase = "ready"
    ctrl.stage = 3
    ctrl.set_slam_fps(15.0)
    next_job_factory[0] = lambda: FakeOperatorJob(
        status_seq=[
            {"running": True, "done": False, "cancelled": False, "phase": "tracking", "completed": 80, "total": 160, "clip_index": 0, "clip_count": 1, "lens": 0, "progress": 0.65, "operator_status": "off", "error": ""},
            {"running": False, "done": True, "cancelled": False, "phase": "done", "completed": 160, "total": 160, "clip_index": 0, "clip_count": 1, "lens": 1, "progress": 1.0, "operator_status": "masked", "error": ""},
        ],
        frames=120,
    )
    assert ctrl.start_operator_mask()
    reused_job = jobs_created[-1][3]
    # Operator masking plans at native source FPS rather than lowered slam_fps.
    assert jobs_created[-1][1] == pytest.approx(30.0)
    reused_job.advance()
    assert ctrl._poll_operator_mask()
    assert ctrl.operator_mask_has_result() and ctrl.operator_mask_has_masks()
    assert not ctrl.operator_mask_needs_run()

    jobs_before = len(jobs_created)
    start_calls.clear()
    fake_lf.slam._resolve_rig_calibration = lambda *_a, **_kw: {}

    # Lowering, raising, and restoring slam_fps plus changing calibration_path keep masks intact.
    ctrl.open_stage(4)
    for fps in (15.0, 2.0, 30.0, 15.0):
        ctrl.set_slam_fps(fps)
        assert ctrl.operator_mask_has_result()
        assert ctrl.operator_mask_has_masks()
        assert not ctrl.operator_mask_needs_run()
        assert ctrl._operator_mask_job is reused_job
    ctrl.calibration_path = "/tmp/osmo_rig_calib.json"
    assert ctrl.operator_mask_has_result()
    assert ctrl.operator_mask_has_masks()
    assert not ctrl.operator_mask_needs_run()

    ctrl.start_slam()
    assert len(jobs_created) == jobs_before
    assert len(start_calls) == 1
    assert start_calls[0][1]["fps"] == pytest.approx(15.0)
    assert start_calls[0][1]["operator_mask"] is False
    assert start_calls[0][1]["capture_masks"].merged_operator_jobs == [reused_job]


def test_capture_operator_mask_edge_cases_and_undo(capture_modules, monkeypatch):
    fake_lf = capture_modules.lf
    ctrl = capture_modules.controller.CaptureController()
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    monkeypatch.setattr(capture_modules.rail.controller_mod, "get", lambda: ctrl)
    monkeypatch.setattr(capture_modules.timeline.controller_mod, "get", lambda: ctrl)
    undo_stack = []
    monkeypatch.setattr(
        fake_lf,
        "undo",
        SimpleNamespace(push=lambda _lbl, u, r, **_k: undo_stack.append((u, r))),
        raising=False,
    )
    fake_pal = SimpleNamespace(
        primary=(0.2, 0.5, 0.9, 1.0), primary_dim=(0.2, 0.5, 0.9, 0.4),
        success=(0.2, 0.8, 0.4, 1.0), warning=(0.9, 0.7, 0.2, 1.0), error=(0.9, 0.3, 0.3, 1.0),
        info=(0.3, 0.7, 0.9, 1.0), text=(1.0, 1.0, 1.0, 1.0), text_dim=(0.7, 0.7, 0.7, 1.0),
        border=(0.3, 0.3, 0.3, 1.0), surface=(0.1, 0.1, 0.1, 1.0),
        surface_bright=(0.2, 0.2, 0.2, 1.0), background=(0.05, 0.05, 0.05, 1.0),
    )
    monkeypatch.setattr(fake_lf.ui, "theme", lambda: SimpleNamespace(palette=fake_pal), raising=False)

    class FakeTensor:
        def __init__(self, shape, tag="t", nonzero=True):
            self.shape = shape
            self.tag = tag
            self.nonzero = nonzero
            self.numel = 1
            for d in shape:
                self.numel *= d

        def clone(self):
            return FakeTensor(self.shape, self.tag, self.nonzero)

    monkeypatch.setattr(
        fake_lf,
        "Tensor",
        SimpleNamespace(full=staticmethod(lambda shape, val, **_k: FakeTensor(tuple(shape), f"full:{val}", val != 0))),
        raising=False,
    )
    monkeypatch.setattr(fake_lf.capture, "valid_to_masked_u8", lambda t, h, w: FakeTensor((h, w), f"inv:{t.tag}", t.nonzero), raising=False)
    monkeypatch.setattr(fake_lf.capture, "mask_any_nonzero", lambda t: bool(t is not None and getattr(t, "nonzero", True)), raising=False)
    monkeypatch.setattr(
        fake_lf.capture, "combine_paint_masked_u8",
        lambda h, w, a, b, erase=None: FakeTensor((h, w), "erased", nonzero=False) if erase is not None else (a or b),
        raising=False,
    )
    monkeypatch.setattr(
        fake_lf.capture, "mask_coverage",
        lambda _h, _w, _c, _o, op, _p=None: {"rim": 0.0, "paint": 0.0, "sam": 0.1 if op else 0.0, "masked": 0.1 if op else 0.0},
        raising=False,
    )
    compose_calls = []
    monkeypatch.setattr(
        fake_lf.capture, "compose_mask_well",
        lambda **kw: (compose_calls.append(kw), FakeTensor((364, 364, 3), "comp"))[1],
        raising=False,
    )

    next_job = [None]
    source = SimpleNamespace(
        kind="video",
        lens_count=2,
        nearest_frame=lambda _lens, t: min(19, max(0, int(round(t)))),
        clip_index_for_frame=lambda idx: 0 if idx < 10 else 1,
        set_color_options=Mock(),
        select_frames=lambda _rng: list(range(20)),
        find_operator_masks=lambda *_a, **_kw: next_job[0](),
    )
    ctrl.capture_path = "/tmp/clip0.osv"
    ctrl.source = source
    ctrl.source_kind = "video"
    ctrl.is_fisheye = True
    ctrl.lens_count = 2
    ctrl.frame_count = 20
    ctrl.duration = 20.0
    ctrl.frame_times = [float(i) for i in range(20)]
    ctrl.range_in = 0.0
    ctrl.range_out = 20.0
    ctrl.clips = [
        {"path": "/tmp/clip0.osv", "start_time": 0.0, "duration": 10.0, "start_frame": 0, "frame_count": 10, "fps": 30.0},
        {"path": "/tmp/clip1.osv", "start_time": 10.0, "duration": 10.0, "start_frame": 10, "frame_count": 10, "fps": 30.0},
    ]
    ctrl.displayed = (0, FakeTensor((364, 364, 3), "d0"), FakeTensor((364, 364, 3), "d1"))
    ctrl.status = {1: "done", 2: "done", 3: "ready", 4: "ready", 5: "locked"}
    ctrl.stage = 3
    ctrl.timeline_mode = "mask"
    ctrl.auto_operator_mask = True
    ctrl.capture_range = SimpleNamespace(
        in_time=0.0, out_time=20.0, excluded_spans=[],
        density=0, every_n=1, min_distance_m=0.0, target_fps=0.0,
        clip_density=[(10, 1)], clip_density_param=[(10, 2.0)],
        normalize=lambda _d: None, is_time_kept=lambda _t: True,
    )

    start_calls = []
    fake_lf.slam = SimpleNamespace(
        Session=lambda: SimpleNamespace(start=lambda *a, **kw: start_calls.append((a, kw))),
        ScenePublisher=lambda: Mock(name="pub", spec=[]),
        _validate_work_directory=Mock(),
    )

    # 1. Immediate completion (missing_weights) must run terminal transition ONCE, set error, and NOT start SLAM.
    imm_job = SimpleNamespace(
        cancel=Mock(),
        wait=Mock(),
        status=lambda: {"running": False, "done": True, "cancelled": False, "phase": "done", "progress": 1.0, "operator_status": "missing_weights", "error": ""},
        live_preview=lambda: (None, None, None, None, 0),
        frame_count=lambda _l: 0,
        masked_pair_count=lambda: 0,
    )
    next_job[0] = lambda: imm_job
    ctrl.start_slam()
    assert ctrl.operator_mask_running()
    assert ctrl._poll_operator_mask() is True
    assert ctrl._poll_operator_mask() is False
    assert not ctrl.operator_mask_running()
    assert not ctrl.operator_mask_has_result()
    assert ctrl.operator_mask_has_terminal_status()
    assert ctrl.error == "capture.operator_missing_weights"
    assert len(start_calls) == 0

    # 2. Live 5-tuple raw preview + mask honors mask_show and mask_alpha, then completes as partial.
    raw_l = FakeTensor((364, 364, 3), "raw_l")
    raw_r = FakeTensor((364, 364, 3), "raw_r")
    mask_l = FakeTensor((364, 364), "mask_l")
    done_flag = [False]
    live_job = SimpleNamespace(
        cancel=Mock(),
        wait=Mock(),
        status=lambda: (
            {"running": False, "done": True, "cancelled": False, "phase": "done", "progress": 1.0, "operator_status": "partial", "error": ""}
            if done_flag[0]
            else {"running": True, "done": False, "cancelled": False, "phase": "tracking", "completed": 5, "total": 20, "lens": 0, "progress": 0.4, "operator_status": "off", "error": ""}
        ),
        live_preview=lambda: (raw_l, raw_r, mask_l, None, 7),
        preview_mask=lambda lens, frame_idx, w=364, h=364: FakeTensor((h, w), f"pm_l{lens}_f{frame_idx}"),
        frame_count=lambda _l: 5,
        masked_pair_count=lambda: 6,
        coverage=lambda _l: [(0, True), (1, False), (2, True), (3, False)],
    )
    next_job[0] = lambda: live_job
    ctrl.error = ""
    assert ctrl.start_operator_mask()
    assert ctrl._poll_operator_mask()
    tl = capture_modules.timeline.CaptureTimelinePanel()
    rail = capture_modules.rail.CaptureRailPanel()
    compose_calls.clear()
    ctrl.mask_show = True
    _k, out_on, _ = tl._well_image(ctrl, 0)
    assert out_on.tag == "comp" and len(compose_calls) == 1
    ctrl.mask_show = False
    _k, out_off, _ = tl._well_image(ctrl, 0)
    assert out_off is raw_l

    done_flag[0] = True
    assert ctrl._poll_operator_mask()
    assert ctrl.operator_mask_has_result() and ctrl.operator_mask_has_masks()
    assert ctrl.operator_mask_frame_count() == 6

    # 3. Switching playhead between clips with different clip densities does NOT invalidate cached result.
    ctrl.frame = 0
    assert ctrl.operator_mask_has_result()
    ctrl.frame = 12
    assert ctrl.operator_mask_has_result()
    assert not ctrl.operator_mask_needs_run()

    # 4. Partial outcome surfaces as partial in Stage 5 even when snapshot reports masked.
    ctrl.snap = {"operator_mask": "masked"}
    assert "capture.operator_partial" in rail._result_masks()

    # 5. Multi-clip transport scrub mask lookup converts clip-local timestamp to global capture time.
    ctrl.mask_show = True
    ctrl.timeline_mode = "mask"
    tl._transport = object()
    tl._transport_clip = 1
    tl._transport_snapshot = SimpleNamespace(timestamp=1.0, revision=9, lens_count=2, preview=[raw_l, raw_r])
    tl._playing = True
    compose_calls.clear()
    tl._well_image(ctrl, 0)
    assert compose_calls[-1]["sam_masked"].tag == "inv:pm_l0_f11"
    tl._playing = False
    tl._transport = None

    # 6. Stage 4 match preview uses exact preview_source_frame_left AND preview_source_lens_left (swapped rig).
    ctrl.timeline_mode = "match"
    ctrl.snap = {"phase": "tracking", "timestamp": 18.0}
    ctrl.match_images = [raw_l, raw_r]
    ctrl.match_source_frames = [4, 4]
    ctrl.match_source_lenses = [1, 0]
    ctrl.match_lens_rev = [5, 5]
    compose_calls.clear()
    tl._well_image(ctrl, 0)
    assert compose_calls[-1]["sam_masked"].tag == "inv:pm_l1_f4"

    # 7. Filmstrip fallback scrubbing uses thumbnail's relative offset from view start (survives clip removal).
    ctrl.timeline_mode = "mask"
    ctrl.mask_show = True
    ctrl.frame = 18
    ctrl.playhead = 18.0
    ctrl.displayed = (0, raw_l, raw_r)
    tl._film_source = ctrl.source
    tl._film_view, fstart, _fend = tl._film_sampling_view(ctrl)
    tl._film = [[raw_l, raw_l], [raw_r, raw_r]]
    tl._film_times = [2.0 - fstart, 12.0 - fstart]
    tl._drag = ("scrub",)
    tl._scrub_is_dragging = True
    tl._transport = None
    compose_calls.clear()
    tl._well_image(ctrl, 0)
    assert compose_calls[-1]["sam_masked"].tag == "inv:pm_l0_f12"
    tl._drag = None
    tl._scrub_is_dragging = False

    # 8. Mixed SAM + automatic coverage: gap navigation ignores automatic absences and lands on SAM gap.
    sam_job = SimpleNamespace(
        coverage=lambda: [
            {"frame": 0, "time_s": 0.0, "found": True},
            {"frame": 7, "time_s": 7.0, "found": False},
            {"frame": 8, "time_s": 8.0, "found": True},
        ],
        preview_mask=lambda f: None,
        status=lambda: {"done": True, "cancelled": False},
    )
    ctrl.sam_clip_enabled[0] = True
    ctrl.mask_range_jobs[(0, 0)] = sam_job
    ctrl.mask_range_status[(0, 0)] = {"done": True, "cancelled": False}
    ctrl.frame = 0
    ctrl.playhead = 0.0
    tl._mask_cov_cache_key = None
    cov = tl._mask_coverage(ctrl)
    assert any(e.get("automatic") and not e.get("found") for e in cov.get(1, ()))
    assert ctrl.mask_gap_times(cov) == [7.0]
    assert ctrl.next_mask_gap_time(1, cov) == 7.0

    # 9. Clear frame checks raw operator mask BEFORE user erase (never resurrects an already-erased operator mask).
    ctrl.timeline_mode = "mask"
    ctrl.frame = 2
    ctrl.frame_erase[(0, 2)] = FakeTensor((364, 364), "user_erase", nonzero=True)
    ctrl.frame_add[(0, 2)] = FakeTensor((364, 364), "user_add", nonzero=True)
    ctrl.clear_frame_masks()
    assert (0, 2) in ctrl.frame_erase

    # 10. Clear all persists through handoff (auto_operator_mask=False) and Undo restores BOTH auto + SAM range jobs.
    undo_stack.clear()
    ctrl.clear_all_masks()
    assert ctrl.auto_operator_mask is False
    assert not ctrl.operator_mask_has_result()
    assert not ctrl.operator_mask_needs_run()
    assert len(ctrl.mask_range_jobs) == 0
    undo_stack[-1][0]()
    assert ctrl.auto_operator_mask is True
    assert ctrl.operator_mask_has_result()
    assert ctrl._operator_mask_job is live_job
    assert ctrl.mask_range_jobs.get((0, 0)) is sam_job

    # 11. Failed synchronous operator rerun clears old job, updates coverage, and bumps wells_rev/lanes_rev.
    wells_before_err = ctrl.wells_rev
    lanes_before_err = ctrl.lanes_rev
    def _boom():
        raise RuntimeError("launch error")
    next_job[0] = _boom
    assert ctrl.start_operator_mask() is False
    assert ctrl.operator_mask_frame_count() == 0
    assert ctrl.wells_rev > wells_before_err
    assert ctrl.lanes_rev > lanes_before_err

    # Restore job to verify slam_fps changes preserve cached masks while real range/color changes invalidate them.
    ctrl._operator_mask_job = live_job
    ctrl.operator_mask_status = {"done": True, "cancelled": False, "operator_status": "partial"}
    ctrl.operator_mask_result_status = "partial"
    ctrl._operator_mask_key = ctrl._operator_mask_cache_key()
    ctrl._operator_mask_terminal_handled = True
    ctrl.set_slam_fps(15.0)
    assert ctrl.operator_mask_has_masks()
    assert ctrl._operator_mask_job is live_job
    assert not ctrl.operator_mask_needs_run()
    wells_before = ctrl.wells_rev
    lanes_before = ctrl.lanes_rev
    ctrl.color_revision += 1
    ctrl._invalidate_operator_mask_if_stale()
    assert not ctrl.operator_mask_has_masks()
    assert ctrl.wells_rev > wells_before
    assert ctrl.lanes_rev > lanes_before

    # 12. Stopped SLAM allows full Stage 3 mask editing and disabling auto_operator_mask.
    ctrl.slam_phase = "stopped"
    assert ctrl.can_edit_masks()
    assert ctrl.can_run_operator_mask()
    ctrl.set_auto_operator_mask(False)
    assert ctrl.auto_operator_mask is False


def test_capture_tick_debounce_preserves_redraw_chain_when_busy(capture_modules, monkeypatch):
    ctrl_mod = capture_modules.controller
    ctrl = ctrl_mod.CaptureController()
    fake_now = [100.0]
    monkeypatch.setattr(ctrl_mod.time, "monotonic", lambda: fake_now[0])

    redraw_args = []
    monkeypatch.setattr(
        ctrl_mod.lf.ui,
        "request_redraw",
        lambda *args: redraw_args.append(args),
        raising=False,
    )

    # Idle rapid ticks (<4ms) do not spin redraws.
    ctrl._last_tick = fake_now[0]
    fake_now[0] += 0.001
    ctrl.tick()
    assert redraw_args == []

    # Busy rapid ticks (<4ms) reschedule a delayed redraw so live updates never stall.
    for setup in (
        lambda: setattr(ctrl, "slam_phase", "finishing"),
        lambda: (setattr(ctrl, "slam_phase", "ready"), setattr(ctrl, "_operator_mask_job", object()), setattr(ctrl, "_operator_mask_terminal_handled", False)),
        lambda: (setattr(ctrl, "_operator_mask_job", None), setattr(ctrl, "handoff_phase", "exporting")),
        lambda: (setattr(ctrl, "handoff_phase", "idle"), setattr(ctrl.camera, "mode", "orbit")),
        lambda: (setattr(ctrl.camera, "mode", "idle"), setattr(ctrl.extraction, "future", object())),
    ):
        redraw_args.clear()
        setup()
        ctrl._last_tick = fake_now[0]
        fake_now[0] += 0.001
        ctrl.tick()
        assert len(redraw_args) == 1
        assert len(redraw_args[0]) == 1
        assert 0.001 <= redraw_args[0][0] <= 0.004

    # 0-arg request_redraw stubs also work cleanly without raising TypeError.
    zero_arg_calls = []
    monkeypatch.setattr(
        ctrl_mod.lf.ui,
        "request_redraw",
        lambda: zero_arg_calls.append(True),
        raising=False,
    )
    ctrl._last_tick = fake_now[0]
    fake_now[0] += 0.001
    ctrl.tick()
    assert zero_arg_calls == [True]


def test_capture_operator_mask_preview_applies_to_all_lenses_across_all_modes(capture_modules, monkeypatch):
    fake_lf = capture_modules.lf
    ctrl = capture_modules.controller.CaptureController()
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    monkeypatch.setattr(capture_modules.timeline.controller_mod, "get", lambda: ctrl)
    fake_pal = SimpleNamespace(
        primary=(0.2, 0.5, 0.9, 1.0), primary_dim=(0.2, 0.5, 0.9, 0.4),
        success=(0.2, 0.8, 0.4, 1.0), warning=(0.9, 0.7, 0.2, 1.0), error=(0.9, 0.3, 0.3, 1.0),
        info=(0.3, 0.7, 0.9, 1.0), text=(1.0, 1.0, 1.0, 1.0), text_dim=(0.7, 0.7, 0.7, 1.0),
        border=(0.3, 0.3, 0.3, 1.0), surface=(0.1, 0.1, 0.1, 1.0),
        surface_bright=(0.2, 0.2, 0.2, 1.0), background=(0.05, 0.05, 0.05, 1.0),
    )
    monkeypatch.setattr(fake_lf.ui, "theme", lambda: SimpleNamespace(palette=fake_pal), raising=False)

    class FakeTensor:
        def __init__(self, shape, tag="t", nonzero=True):
            self.shape = shape
            self.tag = tag
            self.nonzero = nonzero
            self.numel = 1
            for d in shape:
                self.numel *= d

    monkeypatch.setattr(
        fake_lf.capture,
        "valid_to_masked_u8",
        lambda t, h, w: FakeTensor((h, w), f"inv:{t.tag}", t.nonzero),
        raising=False,
    )
    monkeypatch.setattr(
        fake_lf.capture,
        "mask_any_nonzero",
        lambda t: bool(t is not None and getattr(t, "nonzero", True)),
        raising=False,
    )
    monkeypatch.setattr(
        fake_lf.capture,
        "mask_coverage",
        lambda _h, _w, _c, _o, op, _p=None: {"rim": 0.0, "paint": 0.0, "sam": 0.1 if op else 0.0, "masked": 0.1 if op else 0.0},
        raising=False,
    )
    compose_calls = []
    monkeypatch.setattr(
        fake_lf.capture,
        "compose_mask_well",
        lambda **kw: (compose_calls.append(kw), FakeTensor((364, 364, 3), f"comp:{kw['sam_masked'].tag if kw['sam_masked'] else 'none'}"))[1],
        raising=False,
    )

    raw_l = FakeTensor((364, 364, 3), "raw_l")
    raw_r = FakeTensor((364, 364, 3), "raw_r")
    raw_l2 = FakeTensor((364, 364, 3), "raw_l2")
    mask_l = FakeTensor((364, 364), "mask_l")
    mask_r = FakeTensor((364, 364), "mask_r")
    mask_l2 = FakeTensor((364, 364), "mask_l2")

    live_seq = [
        (raw_l, raw_r, mask_l, mask_r, 1),
        # Partial one-sided update must preserve the other lens's preview and operator mask.
        (raw_l2, None, mask_l2, None, 2),
    ]
    live_idx = [0]
    done_flag = [False]
    job = SimpleNamespace(
        cancel=Mock(),
        wait=Mock(),
        status=lambda: (
            {"running": False, "done": True, "cancelled": False, "phase": "done", "progress": 1.0, "operator_status": "masked", "error": ""}
            if done_flag[0]
            else {"running": True, "done": False, "cancelled": False, "phase": "tracking", "completed": 10, "total": 20, "lens": 1, "progress": 0.65, "operator_status": "off", "error": ""}
        ),
        live_preview=lambda: live_seq[live_idx[0]],
        preview_mask=lambda lens, frame_idx, w=364, h=364: FakeTensor((h, w), f"pm_l{lens}_f{frame_idx}"),
        frame_count=lambda _l: 10,
        masked_pair_count=lambda: 10,
        coverage=lambda _l: [(i, True) for i in range(10)],
    )

    source = SimpleNamespace(
        kind="video",
        lens_count=2,
        nearest_frame=lambda _lens, t: min(9, max(0, int(round(t)))),
        clip_index_for_frame=lambda _idx: 0,
        set_color_options=Mock(),
        select_frames=lambda _rng: list(range(10)),
        find_operator_masks=lambda *_a, **_kw: job,
    )
    ctrl.capture_path = "/tmp/osmo.osv"
    ctrl.source = source
    ctrl.source_kind = "video"
    ctrl.is_fisheye = True
    ctrl.lens_count = 2
    ctrl.frame_count = 10
    ctrl.duration = 10.0
    ctrl.frame_times = [float(i) for i in range(10)]
    ctrl.range_in = 0.0
    ctrl.range_out = 10.0
    ctrl.clips = [{"path": "/tmp/osmo.osv", "start_time": 0.0, "duration": 10.0, "start_frame": 0, "frame_count": 10, "fps": 30.0, "projection": "dual_fisheye"}]
    ctrl.displayed = (4, raw_l, raw_r)
    ctrl.frame = 4
    ctrl.playhead = 4.0
    ctrl.status = {1: "done", 2: "done", 3: "ready", 4: "ready", 5: "locked"}
    ctrl.stage = 3
    ctrl.timeline_mode = "mask"
    ctrl.auto_operator_mask = True
    ctrl.mask_show = True
    ctrl.capture_range = SimpleNamespace(
        in_time=0.0, out_time=10.0, excluded_spans=[], clip_density=[], clip_density_param=[],
        normalize=lambda _d: None, is_time_kept=lambda _t: True,
    )

    tl = capture_modules.timeline.CaptureTimelinePanel()

    # 1. Live operator-mask preview: BOTH Lens 0 AND Lens 1 render with their operator masks applied.
    assert ctrl.start_operator_mask()
    assert ctrl._poll_operator_mask()
    compose_calls.clear()
    k0, out0, _ = tl._well_image(ctrl, 0)
    k1, out1, _ = tl._well_image(ctrl, 1)
    assert k0[0] == "operator-live" and k1[0] == "operator-live"
    assert out0.tag == "comp:inv:mask_l"
    assert out1.tag == "comp:inv:mask_r"
    assert len(compose_calls) == 2

    # 2. One-sided live update preserves Lens 1's RGB frame and operator mask instead of clearing it.
    live_idx[0] = 1
    assert ctrl._poll_operator_mask()
    compose_calls.clear()
    _k0b, out0b, _ = tl._well_image(ctrl, 0)
    _k1b, out1b, _ = tl._well_image(ctrl, 1)
    assert out0b.tag == "comp:inv:mask_l2"
    assert out1b.tag == "comp:inv:mask_r"
    assert compose_calls[0]["frame_rgb"] is raw_l2
    assert compose_calls[1]["frame_rgb"] is raw_r

    # Complete operator masking so cached masks are ready for all preview modes.
    done_flag[0] = True
    assert ctrl._poll_operator_mask()
    assert ctrl.operator_mask_has_masks()

    # 3. Stage 3 settled preview: BOTH lenses apply operator masks.
    ctrl.timeline_mode = "mask"
    tl._well_key = [None, None]
    compose_calls.clear()
    _km0, m_out0, _ = tl._well_image(ctrl, 0)
    _km1, m_out1, _ = tl._well_image(ctrl, 1)
    assert m_out0.tag == "comp:inv:pm_l0_f4"
    assert m_out1.tag == "comp:inv:pm_l1_f4"

    # 4. Stage 2 ("range") settled, transport playback, and panorama preview ALSO apply operator masks to BOTH lenses.
    ctrl.timeline_mode = "range"
    tl._well_key = [None, None]
    compose_calls.clear()
    kr0, r_out0, _ = tl._well_image(ctrl, 0)
    kr1, r_out1, _ = tl._well_image(ctrl, 1)
    assert kr0[0] == "raw-opmask" and kr1[0] == "raw-opmask"
    assert r_out0.tag == "comp:inv:pm_l0_f4"
    assert r_out1.tag == "comp:inv:pm_l1_f4"

    # Panorama surface accepts "raw-opmask" keys for both lenses so 360 preview displays masked textures.
    panorama = SimpleNamespace(
        set_capture_panorama=Mock(),
        reset_capture_panorama=Mock(),
        clear_capture_panorama=Mock(),
    )
    tl._panorama_active = True
    tl._well_key = [kr0, kr1]
    tl._well_src = ["lfs-vk://masked0", "lfs-vk://masked1"]
    tl._sync_panorama_surface(ctrl, panorama)
    panorama.set_capture_panorama.assert_called_once_with(source, 0, "lfs-vk://masked0", "lfs-vk://masked1")
    tl._panorama_active = False

    # Stage 2 transport playback composites operator masks on BOTH lenses.
    tl._well_key = [None, None]
    tl._transport = object()
    tl._transport_clip = 0
    tl._transport_snapshot = SimpleNamespace(timestamp=6.0, revision=11, lens_count=2, preview=[raw_l, raw_r])
    tl._playing = True
    compose_calls.clear()
    _kt0, t_out0, _ = tl._well_image(ctrl, 0)
    _kt1, t_out1, _ = tl._well_image(ctrl, 1)
    assert t_out0.tag == "comp:inv:pm_l0_f6"
    assert t_out1.tag == "comp:inv:pm_l1_f6"
    tl._playing = False
    tl._transport = None

    # Disabling overlay in Stage 2 cleanly falls back to raw frames on both lenses.
    ctrl.mask_show = False
    tl._well_key = [None, None]
    compose_calls.clear()
    kr0_off, r_off0, _ = tl._well_image(ctrl, 0)
    kr1_off, r_off1, _ = tl._well_image(ctrl, 1)
    assert kr0_off[0] == "raw" and r_off0 is raw_l
    assert kr1_off[0] == "raw" and r_off1 is raw_r
    assert len(compose_calls) == 0
    ctrl.mask_show = True

    # 5. Stage 4 ("match") preview overlays operator masks on BOTH lenses during initializing (with exact frames)
    # and tracking (including swapped rig order), while keeping "opening" unmasked.
    ctrl.timeline_mode = "match"
    ctrl.match_images = [raw_l, raw_r]
    ctrl.match_source_frames = [5, 5]
    ctrl.match_source_lenses = [1, 0]
    ctrl.match_lens_rev = [10, 10]
    tl._well_key = [None, None]

    ctrl.snap = {"phase": "initializing", "timestamp": 5.0}
    compose_calls.clear()
    _ki0, init_out0, _ = tl._well_image(ctrl, 0)
    _ki1, init_out1, _ = tl._well_image(ctrl, 1)
    assert init_out0.tag == "comp:inv:pm_l1_f5"
    assert init_out1.tag == "comp:inv:pm_l0_f5"

    # Initializing WITHOUT exact source frames (leftover startup preview) stays unmasked on both lenses.
    ctrl.match_source_frames = [None, None]
    ctrl.match_lens_rev = [11, 11]
    tl._well_key = [None, None]
    compose_calls.clear()
    _ki0_none, init_raw0, _ = tl._well_image(ctrl, 0)
    _ki1_none, init_raw1, _ = tl._well_image(ctrl, 1)
    assert init_raw0 is raw_l and init_raw1 is raw_r
    assert len(compose_calls) == 0

    ctrl.snap = {"phase": "tracking", "timestamp": 7.0}
    ctrl.match_source_frames = [7, 7]
    ctrl.match_lens_rev = [12, 12]
    tl._well_key = [None, None]
    compose_calls.clear()
    _ks0, trk_out0, _ = tl._well_image(ctrl, 0)
    _ks1, trk_out1, _ = tl._well_image(ctrl, 1)
    assert trk_out0.tag == "comp:inv:pm_l1_f7"
    assert trk_out1.tag == "comp:inv:pm_l0_f7"


def test_capture_allows_blank_bound_project_and_marks_preview_and_publisher_transient(
    capture_modules, monkeypatch,
):
    lf = capture_modules.lf
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.source_kind = "video"
    ctrl.capture_path = "clip.mp4"
    ctrl.video_paths = ["clip.mp4"]
    ctrl.metadata = {}
    ctrl.calibration_info = {}
    ctrl.auto_operator_mask = False
    ctrl.stage = 3
    ctrl.status = {1: "done", 2: "done", 3: "ready", 4: "ready", 5: "locked"}

    added_clouds = []
    removed_nodes = []
    nodes = {}

    class _FakeScene:
        def get_node(self, name):
            return nodes.get(name)

        def get_nodes(self):
            return list(nodes.values())

        def has_training_data(self):
            return False

        def add_point_cloud(self, name, pts, cols, parent=-1, transient=False):
            added_clouds.append((name, transient))
            nodes[name] = SimpleNamespace(id=len(nodes) + 1, name=name, uuid=f"u-{name}", parent_id=parent, children=[])
            return nodes[name].id

        def remove_node(self, name):
            removed_nodes.append(name)
            nodes.pop(name, None)

    fake_scene = _FakeScene()
    monkeypatch.setattr(lf, "has_scene", lambda: bool(nodes))
    monkeypatch.setattr(lf, "get_scene", lambda: fake_scene, raising=False)
    monkeypatch.setattr(lf, "get_render_settings", lambda: None, raising=False)
    monkeypatch.setattr(lf, "get_camera", lambda: None, raising=False)
    monkeypatch.setattr(lf, "project_has_path", lambda: True, raising=False)
    monkeypatch.setattr(lf, "project_is_blank", lambda: True, raising=False)
    monkeypatch.setattr(lf.ui, "theme", lambda: SimpleNamespace(palette=SimpleNamespace(
        primary=(1, 1, 1, 1), primary_dim=(1, 1, 1, 1), success=(1, 1, 1, 1), warning=(1, 1, 1, 1),
        error=(1, 1, 1, 1), info=(1, 1, 1, 1), text=(1, 1, 1, 1), text_dim=(1, 1, 1, 1),
        border=(1, 1, 1, 1), surface=(1, 1, 1, 1), surface_bright=(1, 1, 1, 1), background=(1, 1, 1, 1),
    )), raising=False)

    # Blank bound project allows Stage 1 device preview cloud and marks it transient.
    ctrl._show_device_preview(SimpleNamespace(shape=(4, 3)), SimpleNamespace(shape=(4, 3)), ((0, 0, 0), (1, 1, 1)))
    assert added_clouds == [(capture_modules.controller.PREVIEW_NODE, True)]
    assert ctrl.preview_cloud is True
    assert ctrl._project_blocks_capture() is False

    # Stage 4 Start SLAM succeeds on a blank bound project and marks ScenePublisher transient.
    sessions = []
    publishers = []

    class _FakeSession:
        def __init__(self):
            self.start = Mock()
            self.stop = Mock()
            sessions.append(self)

    class _FakePublisher:
        def __init__(self):
            self.set_transient = Mock()
            self.set_color_mode = Mock()
            self.set_cutaway_mode = Mock()
            self.set_visual_options = Mock()
            publishers.append(self)

    monkeypatch.setattr(lf.slam, "Session", _FakeSession, raising=False)
    monkeypatch.setattr(lf.slam, "ScenePublisher", _FakePublisher, raising=False)
    ctrl.build_mask_spec = Mock(return_value={})
    ctrl._sync_timeline_dock = Mock()
    ctrl.set_timeline_mode = Mock()
    ctrl.sam = SimpleNamespace(close=Mock())

    ctrl.start_slam()
    assert len(sessions) == 1
    sessions[0].start.assert_called_once()
    assert len(publishers) == 1
    publishers[0].set_transient.assert_called_once_with(True)
    assert capture_modules.controller.PREVIEW_NODE in removed_nodes

    # Non-blank bound project still blocks Start SLAM.
    monkeypatch.setattr(lf, "project_is_blank", lambda: False, raising=False)
    assert ctrl._project_blocks_capture() is True


def test_legacy_tracking_allows_blank_bound_project_and_marks_publisher_transient(
    capture_modules, legacy_tracking, monkeypatch,
):
    panel, session = legacy_tracking
    lf = capture_modules.lf
    monkeypatch.setattr(lf, "has_scene", lambda: False)
    monkeypatch.setattr(lf, "project_has_path", lambda: True, raising=False)
    monkeypatch.setattr(lf, "project_is_blank", lambda: False, raising=False)
    assert panel._project_blocks_tracking() is True

    monkeypatch.setattr(lf, "project_is_blank", lambda: True, raising=False)
    assert panel._project_blocks_tracking() is False

    created_publishers = []

    class _FakePublisher:
        def __init__(self):
            self.name = ""
            self.set_transient = Mock()
            self.set_color_mode = Mock()
            self.set_cutaway_mode = Mock()
            self.set_visual_options = Mock()
            self.set_lidar_color = Mock()
            created_publishers.append(self)

    monkeypatch.setattr(lf.slam, "ScenePublisher", _FakePublisher, raising=False)
    capture_modules.legacy.start_tracking()
    session.start.assert_called_once()
    assert len(created_publishers) == 1
    created_publishers[0].set_transient.assert_called_once_with(True)


def test_multivideo_take_groups_calib_badges_and_mixed_warning(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source_kind = "video"
    ctrl.clips = [
        {
            "path": "/tmp/a1.mp4", "display_name": "a1.mp4", "duration": 45.0,
            "take_group_index": 0, "take_start_label": "11:43",
            "tracking_calibration_kind": "embedded_fisheye", "eis_status": 0, "has_attitude": True,
        },
        {
            "path": "/tmp/b1.mp4", "display_name": "b1.mp4", "duration": 44.0,
            "take_group_index": 0, "take_start_label": "11:43",
            "tracking_calibration_kind": "auto_pinhole", "eis_status": 1, "has_attitude": False,
        },
        {
            "path": "/tmp/a2.mp4", "display_name": "a2.mp4", "duration": 50.0,
            "take_group_index": 1, "take_start_label": "11:48",
            "tracking_calibration_kind": "embedded_fisheye", "eis_status": 0, "has_attitude": True,
        },
    ]

    assert ctrl.has_simultaneous_take_groups() is True
    style0, label0, _ = ctrl.clip_calib_badge(0)
    style1, label1, _ = ctrl.clip_calib_badge(1)
    assert style0 == "pill-ok" and label0
    assert style1 == "pill-warn" and label1
    assert ctrl.mixed_calibration_warning() != ""

    # User-supplied calibration JSON silences the mixed fallback warning.
    ctrl.calibration_path = "/tmp/custom_calib.json"
    assert ctrl.mixed_calibration_warning() == ""


def test_slam_execution_mode_and_ignore_sky_toggle(capture_modules, monkeypatch):
    lf = capture_modules.lf
    ctrl = capture_modules.controller.CaptureController()
    ctrl.source = object()
    ctrl.source_kind = "video"
    ctrl.lens_count = 1
    ctrl.duration = 90.0
    ctrl.range_in = 0.0
    ctrl.range_out = 90.0
    ctrl.clips = [
        {"path": "c1.mp4", "display_name": "c1.mp4", "start_time": 0.0, "duration": 30.0},
        {"path": "c2.mp4", "display_name": "c2.mp4", "start_time": 30.0, "duration": 30.0},
        {"path": "c3.mp4", "display_name": "c3.mp4", "start_time": 60.0, "duration": 30.0},
    ]
    ctrl.video_paths = ["c1.mp4", "c2.mp4", "c3.mp4"]
    ctrl.capture_range = SimpleNamespace(clip_density=[], is_time_kept=lambda _: True, is_default=lambda _dur=0.0: True)
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)

    # 1. Missing/non-callable/non-int/raising _capture_submap_workers falls back cleanly.
    for bad_resolver in (None, "not-callable", Mock(return_value=True), Mock(return_value=Mock()),
                         Mock(return_value=0), Mock(side_effect=TypeError("stub range"))):
        monkeypatch.setattr(lf.slam, "_capture_submap_workers", bad_resolver, raising=False)
        mode = ctrl.slam_execution_mode()
        assert mode == {"mode": "parallel", "clips": 3, "workers": 3, "reason_non_default_range": False}

    # 2. Valid C++ _capture_submap_workers binding is honored directly and surfaced via unified pill.
    resolve_ok = Mock(return_value=2)
    monkeypatch.setattr(lf.slam, "_capture_submap_workers", resolve_ok, raising=False)
    mode = ctrl.slam_execution_mode()
    assert mode == {"mode": "parallel", "clips": 3, "workers": 2, "reason_non_default_range": False}
    resolve_ok.assert_called_once_with(3, 90.0, ctrl.capture_range)
    assert "3" in capture_modules.rail.CaptureRailPanel._exec_mode_text()
    assert "2" in capture_modules.rail.CaptureRailPanel._exec_mode_text()
    assert capture_modules.rail.CaptureRailPanel._exec_mode_hint() == ""

    resolve_seq = Mock(return_value=1)
    monkeypatch.setattr(lf.slam, "_capture_submap_workers", resolve_seq, raising=False)
    seq_mode = ctrl.slam_execution_mode()
    assert seq_mode == {"mode": "sequential", "clips": 3, "workers": 1, "reason_non_default_range": True}
    assert capture_modules.rail.CaptureRailPanel._exec_mode_text() != ""
    assert capture_modules.rail.CaptureRailPanel._exec_mode_hint() != ""

    # Fallback sequential path when binding is absent and range is non-default.
    monkeypatch.setattr(lf.slam, "_capture_submap_workers", None, raising=False)
    ctrl.capture_range = SimpleNamespace(clip_density=[], is_time_kept=lambda _: True, is_default=lambda _dur=0.0: False)
    seq_fallback = ctrl.slam_execution_mode()
    assert seq_fallback == {"mode": "sequential", "clips": 3, "workers": 1, "reason_non_default_range": True}

    # Spherical panorama metadata disables parallel submap indicator.
    ctrl.metadata = {"spherical_projection": "equirectangular"}
    assert ctrl.slam_execution_mode() is None
    ctrl.metadata = {}

    # Ignore sky defaults to True and is passed cleanly to Session.start().
    assert ctrl.slam_ignore_sky is True
    ctrl.toggle_slam_ignore_sky()
    assert ctrl.slam_ignore_sky is False

    fake_session = Mock()
    monkeypatch.setattr(lf.slam, "Session", lambda: fake_session, raising=False)
    monkeypatch.setattr(lf.slam, "ScenePublisher", Mock, raising=False)
    ctrl.build_mask_spec = Mock(return_value={})
    ctrl._sync_timeline_dock = Mock()
    ctrl.set_timeline_mode = Mock()
    ctrl.sam = SimpleNamespace(close=Mock())
    ctrl.start_slam()
    fake_session.start.assert_called_once()
    assert fake_session.start.call_args.kwargs["ignore_sky"] is False


def test_merge_diagnostics_flag_and_copy_full_distribution(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.clips = [{} for _ in range(88)]
    ctrl.snap = {"source_video_paths": [f"{i}.mp4" for i in range(88)], "depth_accepted": 3, "depth_points": 42, "submap_merge_summary": {
        "valid": True, "submaps_total": 88, "submaps_merged": 87, "submaps_disconnected": 1,
        "verification": [(4, 768, True), (241, 400, False)],
        "non_kf": 100, "fallback": 3, "refined": 96, "bridged": 1,
        "clip_diagnostics": {77: (20, 3, False), 44: (1, 0, True)},
        "disconnected_ids": [86], "focal_lengths": [420, 480], "rejected_cameras": 1,
    }}
    ctrl.snap["submap_merge_summary"]["disconnected_clip_names"] = ["a\nb_@team.mp4"]
    ctrl.snap["source_video_paths"][85] = "private/a\nb_<c>&`@team #12.mp4"
    ctrl.snap["source_video_paths"][87] = "private/clip|[88].mp4"
    ctrl.frame_proposal = {"proposed_by_clip": [0 if i == 86 else 42 for i in range(88)]}
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    monkeypatch.setattr(ctrl, "touch", Mock())
    copied = Mock()
    monkeypatch.setattr(capture_modules.rail.lf.ui, "tr", lambda key: "Clips" if key == "capture.diag_clips" else key)
    monkeypatch.setattr(capture_modules.rail.lf.ui, "get_current_language", lambda: "en", raising=False)
    monkeypatch.setattr(capture_modules.rail.lf.ui, "set_clipboard_text", copied, raising=False)
    panel = capture_modules.rail.CaptureRailPanel()
    assert not panel._details_open
    panel._toggle_diagnostics("details")
    assert panel._details_open
    d = panel._diagnostics()
    assert "4/768" in d.warnings and "3/100" in d.warnings and "241/400" in d.metrics
    assert len(d.rows.splitlines()) == 88 and len(d.flagged.splitlines()) == 3
    assert d.rows.startswith(d.flagged) and "77.mp4" in d.flagged
    monkeypatch.setattr(capture_modules.rail.lf.ui, "get_current_language", lambda: "de")
    assert panel._diagnostics() is not d
    panel._toggle_diagnostics("flagged")
    panel._copy_diagnostics()
    text = copied.call_args.args[0]
    assert "capture.diag_check" in d.status and "3/88" in d.status and "4/768" in text
    assert r"logging.warnings\_errors" in text
    assert "| --- | ---: | --- |" in text and len(re.findall(r"^\| C\d+ · ", text, re.M)) == 88
    assert r"| C88 · clip\|\[88\].mp4 | 42 |" in text and "private/" not in text
    assert r"a b\_&lt;c&gt;&amp;\``@`team `#`12.mp4" in text
    assert r"a b\_`@`team.mp4" in text
    assert "| C87 · 86.mp4 | 0 |" in text
    ctrl._proposal_future = Mock()
    assert not panel._diagnostics().distribution
    assert len(panel._diagnostics().flagged.splitlines()) == 3


def test_merge_diagnostics_count_clips_not_segments(capture_modules):
    summary = {"valid": True, "submaps_total": 3, "empty_ids": [1], "disconnected_ids": [2]}
    snap = {"source_video_paths": ["a/x.mp4", "b/x.mp4", "c/y.mp4"], "submap_merge_summary": summary}
    details = capture_modules.rail.merge_details
    d = details(snap, None, False)
    assert "capture.diag_flagged 2/3" in d.status
    assert len(d.flagged.splitlines()) == 2 and "C1" not in d.flagged
    assert "capture.submap_warn_empty" in d.flagged
    assert "capture.diag_disconnected" in d.flagged
    summary["global_ba_budget_exhausted"] = True
    assert "capture.diag_check · capture.diag_flagged 2/3" in details(snap, None, False).status

    single = {"source_video_paths": ["long.mp4"], "submap_merge_summary": {
        "valid": True, "submaps_total": 4, "submaps_empty": 2, "empty_ids": [0, 0],
        "submaps_disconnected": 1, "disconnected_ids": [0],
    }}
    d = details(single, {"proposed_by_clip": [420]}, False)
    assert d.warning and not d.flagged and "420" in d.rows and "1/1" not in d.status


def test_merge_counts_use_snapshot_order_without_frame_filter(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.slam_phase = "done"
    ctrl.session = Mock()
    ctrl.clips = [{"path": "b"}, {"path": "excluded"}, {"path": "a"}]
    ctrl.source_kind = "video"
    ctrl._excluded_clips = {1}
    ctrl.session.keyframe_samples.return_value = [{"source_video_index": i} for i in [1, 0, 0]]
    ctrl.snap = {"source_video_paths": ["a", "b"], "keyframes": 3, "submap_merge_summary": {"valid": True}}
    monkeypatch.setattr(ctrl, "frame_selection_dict", lambda: {"enabled": False})
    monkeypatch.setattr(ctrl, "_apply_proposed_cameras_to_viewport", Mock())
    ctrl.snap["phase"] = "finished"
    ctrl._on_slam_terminal(ctrl.snap)
    ctrl.snap = dict(ctrl.snap, revision=2)
    ctrl.frame_proposal = None
    ctrl._submit_frame_proposal()
    assert ctrl.frame_proposal["proposed_by_clip"] == [2, 1]
    ctrl.session.propose_keyframes.assert_not_called()


def test_merge_diagnostics_boundary_and_disabled_depth(capture_modules):
    summary = {"valid": True, "depth_requested": True, "non_kf": 100, "fallback": 2, "refined": 98, "bridged": 0}
    snap = {"source_video_paths": ["b", "a"], "submap_merge_summary": summary, "depth_accepted": 0, "depth_total": 5}
    proposal = {"proposed_by_clip": [10, 0]}
    details = capture_modules.rail.merge_details
    assert not details({}, None, False).status
    d = details(snap, proposal, False)
    assert not d.warnings and "C1  10" in d.distribution and "C2  0" in d.distribution and not d.warning
    assert details(snap, proposal, True).warnings
    summary["depth_requested"] = False
    assert not details(snap, proposal, True).warning
    summary["clip_diagnostics"] = {1: (1, 1, False)}
    assert details(snap, None, True).warning


def test_parallel_submap_live_workers_follow_and_merge_summary(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.stage = 4
    ctrl.slam_phase = "running"
    ctrl.session = Mock()
    ctrl.publisher = Mock()
    ctrl.clips = [
        {"path": "c1.mp4", "display_name": "c1.mp4", "take_group_index": 0, "take_start_label": "11:43"},
        {"path": "c2.mp4", "display_name": "c2.mp4", "take_group_index": 0, "take_start_label": "11:43"},
        {"path": "c3.mp4", "display_name": "c3.mp4", "take_group_index": 1, "take_start_label": "11:48"},
    ]
    ctrl.snap = {
        "phase": "tracking",
        "parallel_submap_active": True,
        "followed_submap_index": 1,
        "followed_submap_label": "Group 1 · c2.mp4",
        "sky_masked_keypoints": 1240,
        "sky_fraction": 0.34,
        "submap_workers": [
            {
                "clip_index": 0, "clip_label": "c1.mp4", "take_group_index": 0, "take_label": "Group 1 · 11:43",
                "state": "done", "progress": 1.0, "keyframes": 47, "median_reproj_px": 0.51,
                "rot_priors": 120, "orphan_submaps": 0, "has_attitude": True, "warning_text": "",
            },
            {
                "clip_index": 1, "clip_label": "c2.mp4", "take_group_index": 0, "take_label": "Group 1 · 11:43",
                "state": "tracking", "progress": 0.64, "keyframes": 82, "median_reproj_px": 0.72,
                "rot_priors": 0, "orphan_submaps": 1, "has_attitude": False, "warning_text": "1 orphan submap(s)",
            },
        ],
        "submap_merge_summary": {
            "valid": True, "submaps_total": 3, "submaps_merged": 2, "submaps_disconnected": 1,
            "disconnected_clip_names": ["c3.mp4"], "fused_landmarks": 1480,
            "global_ba_applied": True, "global_ba_budget_exhausted": True, "merge_seconds": 3.2,
        },
    }
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)

    # Timeline LENS 1 preview badge and subtitle surface the followed submap cleanly.
    tl = capture_modules.timeline.CaptureTimelinePanel
    assert tl._match_badge(0) == "LENS 1 · Group 1 · c2.mp4"
    assert "Group 1 · c2.mp4" in tl._match_phase_sub()

    # Clicking a submap row calls Session.set_followed_submap(clip_index).
    ctrl.set_followed_submap(0)
    ctrl.session.set_followed_submap.assert_called_once_with(0)

    # Step 5 merge summary surfaces disconnected clips and early BA stop warning,
    # and suppresses duplicate #4740 clips_without_keyframes banner when already explained.
    rp = capture_modules.rail.CaptureRailPanel
    ctrl.snap["clips_without_keyframes"] = ["/tmp/c3.mp4"]
    assert "2" in rp._merge_summary_line() and "3" in rp._merge_summary_line()
    assert "c3.mp4" in rp._merge_disconnected_text()
    assert rp._missing_clips() == ""
    ba_hint = rp._merge_ba_budget_warning()
    assert ba_hint != "" and "FPS" in ba_hint

    # Verify Python stub and binding default final_sparse_ba_budget_seconds == 85.0.
    repo_root = Path(__file__).resolve().parents[2]
    assert "final_sparse_ba_budget_seconds: float = 85.0" in (
        repo_root / "src/python/stubs/lichtfeld/slam.pyi"
    ).read_text(encoding="utf-8")
    assert 'nb::arg("final_sparse_ba_budget_seconds") = 85.0' in (
        repo_root / "src/python/lfs/py_slam.cpp"
    ).read_text(encoding="utf-8")

    # Step 5 camera color mode cycles default -> clip -> group -> default and syncs publisher + legend.
    monkeypatch.setattr(ctrl, "step5_cameras_visible", lambda: True)
    ctrl.snap["source_video_paths"] = ["/tmp/c3.mp4", "/tmp/c1.mp4", "/tmp/c2.mp4"]
    ctrl.snap["clip_take_group_indices"] = [1, 0, -1]
    ctrl.snap["clip_take_labels"] = ["Group 2 · 11:48", "Group 1 · 11:43", ""]
    assert ctrl.camera_color_mode == "default"
    assert ctrl.camera_color_legend_items() == []
    ctrl.cycle_camera_color_mode()
    assert ctrl.camera_color_mode == "clip"
    ctrl.publisher.set_camera_color_mode.assert_called_with("clip")
    clip_legend = ctrl.camera_color_legend_items()
    assert [name for _col, name in clip_legend] == ["c3.mp4", "c1.mp4", "c2.mp4"]
    ctrl.cycle_camera_color_mode()
    assert ctrl.camera_color_mode == "group"
    ctrl.publisher.set_camera_color_mode.assert_called_with("group")
    group_legend = ctrl.camera_color_legend_items()
    assert len(group_legend) == 3
    assert group_legend[-1][0] == capture_modules.controller.CAMERA_COLOR_UNGROUPED
    ctrl.cycle_camera_color_mode()
    assert ctrl.camera_color_mode == "default"

    # EIS warnings take precedence on dual_fisheye and embedded_pinhole calibration badges too.
    ctrl.clips = [
        {"path": "/tmp/d.osv", "display_name": "d.osv", "tracking_calibration_kind": "dual_fisheye",
         "eis_status": 1, "has_attitude": True},
        {"path": "/tmp/p.mp4", "display_name": "p.mp4", "tracking_calibration_kind": "embedded_pinhole",
         "eis_status": 1, "has_attitude": True},
    ]
    assert ctrl.clip_calib_badge(0)[0] == "pill-warn"
    assert ctrl.clip_calib_badge(1)[0] == "pill-warn"


def test_grouped_interleaved_clips_reorder_targets_visible_neighbor(capture_modules, monkeypatch):
    # Interleaved source indices: [A(G0), B(G1), C(G0)] render visually as [0(A), 2(C), 1(B)].
    reorder_calls = []
    state = SimpleNamespace(
        source=object(),
        clips=[
            {"path": "a.mp4", "take_group_index": 0, "take_start_label": "11:43"},
            {"path": "b.mp4", "take_group_index": 1, "take_start_label": "11:48"},
            {"path": "c.mp4", "take_group_index": 0, "take_start_label": "11:43"},
        ],
        can_reorder_videos=lambda: True,
        move_video=Mock(),
        reorder_videos=lambda order, on_commit=None: reorder_calls.append(list(order)),
    )
    monkeypatch.setattr(capture_modules.controller, "get", lambda: state)
    panel = capture_modules.rail.CaptureRailPanel()
    panel._clip_render_order = [0, 2, 1]

    # 1. Keyboard UP on C (src=2, visual pos=1) moves C directly above visible neighbor A (src=0).
    up_ev = SimpleNamespace(get_parameter=lambda k, d="0": str(capture_modules.rail.KI_UP), stop_propagation=Mock())
    panel._reorder_clip_with_key(up_ev, 2)
    assert reorder_calls[-1] == [2, 0, 1]

    # 2. Keyboard UP on B (src=1, visual pos=2, Group 2) steps cleanly above Group 1 ([0, 2]).
    panel._reorder_clip_with_key(up_ev, 1)
    assert reorder_calls[-1] == [1, 0, 2]

    # 3. Dragging visual first clip A (src=0, top=100) onto visual second slot C (src=2, top=130)
    #    clamps to visual endpoints [slot 0 top=100 .. slot 1 top=160] and swaps A and C in visual order.
    container = Mock()
    elements = {
        "cs-clip-slots": container,
        "cs-clip-slot-0": SimpleNamespace(absolute_top=100.0),
        "cs-clip-0": Mock(absolute_top=100.0),
        "cs-clip-idx-0": Mock(),
        "cs-clip-slot-2": SimpleNamespace(absolute_top=130.0),
        "cs-clip-2": Mock(absolute_top=130.0),
        "cs-clip-idx-2": Mock(),
        "cs-clip-slot-1": SimpleNamespace(absolute_top=160.0),
        "cs-clip-1": Mock(absolute_top=160.0),
        "cs-clip-idx-1": Mock(),
    }
    panel._doc = SimpleNamespace(get_element_by_id=elements.get)
    panel._start_clip_drag(SimpleNamespace(get_parameter={"mouse_y": "105"}.get), 0)
    panel._move_clip_drag(SimpleNamespace(get_parameter={"mouse_y": "200"}.get))
    # Clamped to bottommost visual slot (slot-1, top=160) -> offset = 160 - 100 = 60px!
    elements["cs-clip-0"].set_property.assert_called_with("top", "60px")
    panel._preview_clip_drop(2)
    # Clip 2 (visual neighbor) shifts up to slot-0 (100 - 130 = -30px), clip 1 stays untouched.
    elements["cs-clip-2"].set_property.assert_called_with("top", "-30px")
    elements["cs-clip-idx-2"].set_inner_rml.assert_called_with("1")
    elements["cs-clip-idx-0"].set_inner_rml.assert_called_with("2")
    elements["cs-clip-idx-1"].set_inner_rml.assert_called_with("3")
    drop_ev = SimpleNamespace(stop_propagation=Mock())
    panel._drop_clip(drop_ev)
    assert reorder_calls[-1] == [2, 0, 1]


def test_unified_camera_ownership_recenter_and_continuous_azimuth(capture_modules, monkeypatch):
    lf = capture_modules.lf
    ctrl = capture_modules.controller.CaptureController()
    ctrl.capture_path = "/tmp/walk.mp4"
    ctrl.slam_phase = "running"
    ctrl.handoff_phase = "locked"
    ctrl.publisher = SimpleNamespace(
        name="Camera Tracking",
        viewport_state=lambda: {
            "center": (2.0, 0.0, 0.0),
            "forward": (0.0, 0.0, 1.0),
            "scene_scale_unit": 1.0,
            "camera_span": 5.0,
            "ceiling_cutaway_active": False,
        },
    )

    cam_state = {"eye": (0.0, 3.0, -5.0), "target": (0.0, 0.0, 0.0), "fov": 50.0}
    set_calls = []

    def fake_set_camera(eye, target, up):
        cam_state["eye"] = tuple(eye)
        cam_state["target"] = tuple(target)
        set_calls.append((tuple(eye), tuple(target)))

    monkeypatch.setattr(lf, "get_camera", lambda: SimpleNamespace(**cam_state), raising=False)
    monkeypatch.setattr(lf, "set_camera", fake_set_camera, raising=False)
    monkeypatch.setattr(lf, "get_render_settings", lambda: None, raising=False)
    sync_mock = Mock()
    monkeypatch.setattr(lf.ui, "request_viewport_overlay_sync", sync_mock, raising=False)

    # 1. Untouched chase moves the camera and keeps the Re-center pill hidden.
    ctrl.camera.mode = "chase"
    ctrl._update_slam_camera()
    assert len(set_calls) == 1
    assert not ctrl.camera.user_override
    assert not ctrl.should_show_recenter_pill()

    # 2. User manually orbits camera -> camera ownership flips to user, Re-center pill appears,
    #    and ALL subsequent automatic moves (chase, collapse overview, training handoff reframe) stay suspended!
    cam_state["eye"] = (12.0, 7.0, 9.0)
    ctrl._update_slam_camera()
    assert ctrl.camera.user_override is True
    assert ctrl.camera.mode == "idle"
    assert ctrl.should_show_recenter_pill() is True
    assert sync_mock.called

    before_auto = len(set_calls)
    ctrl.frame_bounds(((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))
    ctrl._frame_overview(((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))
    assert ctrl.camera.mode == "idle"
    assert len(set_calls) == before_auto

    # 3. Clicking Re-center seeds chase from the user's current eye/target and eases smoothly back!
    ctrl.recenter_camera()
    assert ctrl.camera.user_override is False
    assert ctrl.camera.mode == "chase"
    assert not ctrl.should_show_recenter_pill()
    assert ctrl.chase["eye"] == (12.0, 7.0, 9.0)
    assert ctrl.chase["target"] == cam_state["target"]

    # 4. For untouched sessions, _frame_overview preserves the current viewing azimuth (never hardcoded 220 deg).
    cam_state["eye"] = (0.0, 4.0, 10.0)  # azimuth == 0 deg
    cam_state["target"] = (0.0, 0.0, 0.0)
    ctrl.camera.reset_state()
    framed_args = []
    monkeypatch.setattr(ctrl, "frame_bounds", lambda bounds, **kw: framed_args.append(kw))
    ctrl._frame_overview(((-2.0, -1.0, -2.0), (2.0, 1.0, 2.0)))
    assert len(framed_args) == 1
    assert abs(framed_args[0]["azimuth"]) < 1.0
    assert 26.0 <= framed_args[0]["elevation"] <= 44.0


@pytest.mark.parametrize("native_second_worker", [False, True])
def test_parallel_worker_fit_trace_isolation_and_local_clock(capture_modules, monkeypatch, native_second_worker):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.capture_path = "/tmp/a.mp4"
    ctrl.slam_phase = "running"
    ctrl.duration = 120.0
    ctrl.publisher = SimpleNamespace(name="Camera Tracking", publish=lambda *_: False, tick_visuals=lambda: False, viewport_state=lambda: None)
    monkeypatch.setattr(ctrl, "_apply_slam_render_settings", Mock())

    snaps = [
        {
            "revision": 1, "running": True, "phase": "tracking", "state": "Tracking",
            "timestamp": 30.0, "duration": 120.0, "keyframes": 5, "reprojection_median_px": 0.9,
            "parallel_submap_active": True, "followed_submap_index": 0,
            "followed_submap_label": "clip_a.mp4", "followed_submap_state": "Tracking",
            "followed_submap_timestamp": 4.0, "followed_submap_duration": 20.0,
            "followed_submap_loop_closures": 1, "followed_submap_loop_arcs": [(1.0, 3.5)],
        },
        {
            "revision": 2, "running": True, "phase": "tracking", "state": "Tracking",
            "timestamp": 60.0, "duration": 120.0, "keyframes": 3, "reprojection_median_px": 2.8,
            "parallel_submap_active": True, "followed_submap_index": 1,
            "followed_submap_label": "clip_b.mp4", "followed_submap_state": "Lost",
            "followed_submap_timestamp": 2.0, "followed_submap_duration": 15.0,
            "followed_submap_loop_closures": 0, "followed_submap_loop_arcs": [],
        },
        {
            "revision": 3, "running": True, "phase": "tracking", "state": "Tracking",
            "timestamp": 65.0, "duration": 120.0, "keyframes": 6, "reprojection_median_px": 1.1,
            "parallel_submap_active": True, "followed_submap_index": 0,
            "followed_submap_label": "clip_a.mp4", "followed_submap_state": "Tracking",
            "followed_submap_timestamp": 5.0, "followed_submap_duration": 20.0,
            "followed_submap_loop_closures": 1, "followed_submap_loop_arcs": [(1.0, 3.5)],
        },
    ]
    if native_second_worker:
        # Worker 0 only has polled samples. Visiting a worker with native
        # history must not discard those samples when switching back.
        snaps[1]["followed_submap_kf_marks"] = [(1.0, 1), (2.0, 2)]
        snaps[1]["followed_submap_fit_trace"] = [(2.0, 2.8, 0.0)]
    it = iter(snaps)
    ctrl.session = SimpleNamespace(snapshot=lambda _rev: next(it, None))

    # Worker 0 receives its own local timestamp & loop arc.
    ctrl._poll_slam()
    assert ctrl.slam_timeline_clock() == (4.0, 20.0)
    assert len(ctrl.fit_trace) == 1 and ctrl.fit_trace[0][0] == 4.0
    assert ctrl.loop_arcs == [(1.0, 3.5)]

    # Switching to Worker 1 MUST isolate fit_trace & loop_arcs instead of splicing Worker 0's points.
    ctrl._poll_slam()
    assert ctrl.slam_timeline_clock() == (2.0, 15.0)
    assert len(ctrl.fit_trace) == 1 and ctrl.fit_trace[0][0] == 2.0 and ctrl.fit_trace[0][1] == pytest.approx(2.8)
    assert ctrl.loop_arcs == []

    # Switching back to Worker 0 restores Worker 0's history seamlessly and appends t=5.0.
    ctrl._poll_slam()
    assert ctrl.slam_timeline_clock() == (5.0, 20.0)
    assert ctrl.kf_marks == [(4.0, 5), (5.0, 6)]
    assert [pt[0] for pt in ctrl.fit_trace] == [4.0, 5.0]
    assert ctrl.loop_arcs == [(1.0, 3.5)]


def test_parallel_worker_timeline_includes_unfollowed_frames(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.slam_phase = "running"
    ctrl.duration = 120.0
    ctrl.publisher = None
    monkeypatch.setattr(ctrl, "_apply_slam_render_settings", Mock())

    def preview(revision, worker, times):
        return {
            "revision": revision, "running": True, "phase": "tracking",
            "timestamp": 80.0, "keyframes": 99, "reprojection_median_px": 9.0,
            "parallel_submap_active": True, "followed_submap_index": worker,
            "followed_submap_timestamp": (times[-1] if times else 0.0) + 0.5, "followed_submap_duration": 20.0,
            "followed_submap_kf_marks": tuple((t, i + 1) for i, t in enumerate(times)),
            "followed_submap_fit_trace": tuple((t, t + 0.1, 0.0) for t in times),
        }

    last_native = preview(4, 0, [0.2, 0.6, 1.0, 1.4])
    last_native.update(followed_submap_state="Lost", lens_inliers=(0, 0), lens_features=(0, 0))
    polled = {k: v for k, v in last_native.items() if k not in ("followed_submap_kf_marks", "followed_submap_fit_trace")}
    snaps = iter([
        preview(1, 0, [0.2]),
        preview(2, 1, [0.3, 0.7, 1.1]),  # First visit after tracking started.
        dict(preview(3, 0, [0.2, 0.6, 1.0, 1.4]), lens_inliers=(32, 0), lens_features=(80, 0)),
        last_native,
        dict(polled, revision=5),
        preview(6, 2, []),  # No valid pose yet. Ignore the global metrics.
        {"revision": 7, "running": True, "phase": "tracking", "timestamp": 2.0,
         "keyframes": 3, "lidar_rmse_m": 0.02, "processing_ms": 8.0},
    ])
    ctrl.session = SimpleNamespace(snapshot=lambda _rev: next(snaps))
    for times in ([0.2], [0.3, 0.7, 1.1], [0.2, 0.6, 1.0, 1.4]):
        ctrl._poll_slam()
        assert list(ctrl.kf_marks) == [(t, i + 1) for i, t in enumerate(times)]
        assert list(ctrl.fit_trace) == [(t, t + 0.1, 0.0) for t in times]
        assert ctrl.fit_unit == "px"

    # A blank final frame must clear the match meter without losing recorded samples.
    panel = capture_modules.timeline.CaptureTimelinePanel
    assert panel._lens_counts(ctrl, 0) == (32, 80)
    ctrl._poll_slam()
    assert panel._lens_counts(ctrl, 0) == (0, 0)
    assert ctrl.kf_marks == last_native["followed_submap_kf_marks"]
    assert ctrl.fit_trace == last_native["followed_submap_fit_trace"]
    ctrl._poll_slam()
    assert ctrl.kf_marks[-1] == (1.9, 99)
    assert ctrl.fit_trace[-1] == (1.9, 9.0, 0.0)
    assert len(last_native["followed_submap_kf_marks"]) == len(last_native["followed_submap_fit_trace"]) == 4
    ctrl._poll_slam()
    assert not ctrl.kf_marks and not ctrl.fit_trace
    ctrl._poll_slam()
    assert ctrl.kf_marks == [(2.0, 3)]
    assert ctrl.fit_trace == [(2.0, 2.0, 8.0)]
    assert ctrl.fit_unit == "cm"
    assert not ctrl._worker_histories


def test_quiet_hud_declutter_and_exceptional_warnings(capture_modules):
    ctrl = capture_modules.controller.CaptureController()
    hud_cls = capture_modules.hud.CaptureHudOverlay
    ctrl.capture_path = "/tmp/scene.mp4"
    ctrl.slam_phase = "running"
    ctrl.duration = 60.0

    # Healthy single-clip live tracking: zero ms/frame, zero redundant KF/Loops/Cloud clutter!
    ctrl.snap = {
        "state": "Tracking", "timestamp": 12.0, "duration": 60.0,
        "keyframes": 42, "loop_closures": 2, "map_points": 120000,
        "reprojection_median_px": 0.85, "processing_ms": 14.0,
    }
    l1, l2 = hud_cls._lines(ctrl)
    assert "Tracking" in l1
    assert l2 == ""
    assert "ms/frame" not in (l1 + l2)
    assert "KF" not in (l1 + l2)
    assert "Cloud" not in (l1 + l2)

    # Followed parallel submap shows identity calmly; tracking loss expands warning line!
    ctrl.snap.update({
        "parallel_submap_active": True,
        "followed_submap_label": "clip_02.mp4",
        "followed_submap_state": "Lost",
        "live_camera_is_ghost": True,
    })
    l1, l2 = hud_cls._lines(ctrl)
    assert "clip_02.mp4" in l1
    assert l2 != ""
    assert hud_cls._line2_alert_level(ctrl) == "error"

    # High fit error expands fit warning line in warning level.
    ctrl.snap.update({"followed_submap_state": "Tracking", "live_camera_is_ghost": False, "reprojection_median_px": 3.4})
    l1, l2 = hud_cls._lines(ctrl)
    assert "3.40 px" in l2
    assert hud_cls._line2_alert_level(ctrl) == "warning"


def test_cutaway_auto_cycle_legend_hover_timeline_hover_and_chip_budget(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.publisher = Mock()

    # 1. Cutaway defaults to "auto" and cycles cleanly auto -> on -> off -> auto without adding any chip!
    assert ctrl.cutaway_mode == "auto"
    ctrl.toggle_visual_option("cutaway")
    assert ctrl.cutaway_mode == "on"
    ctrl.publisher.set_cutaway_mode.assert_called_with("on")
    ctrl.toggle_visual_option("cutaway")
    assert ctrl.cutaway_mode == "off"
    ctrl.publisher.set_cutaway_mode.assert_called_with("off")
    ctrl.toggle_visual_option("cutaway")
    assert ctrl.cutaway_mode == "auto"
    ctrl.publisher.set_cutaway_mode.assert_called_with("auto")

    # Verify capture_rail.rml keeps <= 11 visualization chips in #cs-slam-visuals!
    rail_rml = (ROOT / "src" / "visualizer" / "gui" / "rmlui" / "resources" / "capture_rail.rml").read_text(encoding="utf-8")
    vis_start = rail_rml.index('id="cs-slam-visuals"')
    vis_end = rail_rml.index("</div>\n        </div>", vis_start)
    chip_count = rail_rml[vis_start:vis_end].count('class="cs-chip"')
    assert chip_count <= 11

    # 2. Legend hover forwards bucket ID cleanly to publisher and clears on reset.
    ctrl.set_hovered_legend_bucket(1)
    ctrl.publisher.set_hovered_legend_bucket.assert_called_with(1)
    ctrl.set_hovered_legend_bucket(None)
    ctrl.publisher.set_hovered_legend_bucket.assert_called_with(None)

    # 3. Timeline hover forwards timestamp & hit-tests loop arcs for 3D replay, clearing on mouseout.
    panel = capture_modules.timeline.CaptureTimelinePanel()
    ctrl.duration = 20.0
    ctrl.timeline_mode = "match"
    ctrl.loop_arcs = [(2.0, 10.0)]
    hit_el = SimpleNamespace(absolute_left=0.0, absolute_width=200.0)
    loops_el = SimpleNamespace(absolute_top=10.0, absolute_height=60.0)
    line_el = Mock()
    chip_el = Mock()
    elems = {"cs-hit": hit_el, "cs-tex-slam_loops": loops_el, "cs-hover-line": line_el, "cs-hover-chip": chip_el}
    panel._doc = SimpleNamespace(get_element_by_id=elems.get)
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)

    # Mouse near endpoint t=2.0 (px=20.0) on the loops rail (y_local = 60 - 1 - 6.67 ≈ 52.3 -> my = 62.3)
    ev = SimpleNamespace(get_parameter=lambda k, d="0": {"mouse_x": "20.0", "mouse_y": "62.0"}.get(k, d))
    panel._update_match_hover(ctrl, ev)
    ctrl.publisher.set_timeline_hover_time.assert_called_with(pytest.approx(2.0))
    ctrl.publisher.set_hovered_loop_arc.assert_called_with((2.0, 10.0))

    panel._hide_match_hover()
    ctrl.publisher.set_timeline_hover_time.assert_called_with(None)
    ctrl.publisher.set_hovered_loop_arc.assert_called_with(None)


def test_parallel_timeline_uses_local_clock_for_axis_playhead_and_worker_lane_keys(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.session = SimpleNamespace()
    ctrl.timeline_mode = "match"
    ctrl.slam_phase = "running"
    ctrl.frame_count = 1800
    ctrl.duration = 60.0
    ctrl.snap = {
        "state": "Tracking",
        "timestamp": 60.0,
        "duration": 60.0,
        "parallel_submap_active": True,
        "followed_submap_index": 0,
        "followed_submap_timestamp": 2.0,
        "followed_submap_duration": 15.0,
    }
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    panel = capture_modules.timeline.CaptureTimelinePanel()

    # 1. Axis chip renders local worker time (00:02) at ~13% width (never global 01:00 clamped to right edge).
    axis_html = {}
    axis_el = SimpleNamespace(
        absolute_width=300,
        set_inner_rml=lambda s: axis_html.__setitem__("rml", s),
    )
    ph_props = {}
    ph_el = SimpleNamespace(
        remove_property=lambda _k: None,
        set_property=lambda k, v: ph_props.__setitem__(k, v),
    )
    col_el = SimpleNamespace(absolute_width=300.0)
    doc = SimpleNamespace(
        get_element_by_id=lambda eid: {"cs-axis": axis_el, "cs-playhead": ph_el, "cs-texcol": col_el}.get(eid)
    )
    panel._update_axis(doc, ctrl)
    assert "00:02" in axis_html["rml"]
    assert "01:00" not in axis_html["rml"]
    # Chip left near 40 - 22 = 18px (far from right edge 300 - 48 = 252px)
    assert "left:18px;" in axis_html["rml"]

    # 2. Playhead and time text also use worker-local 00:02 / 00:15.
    panel._update_playhead(doc, ctrl)
    assert ph_props["left"] == "40.0px"
    assert panel._time_text() == "00:02 / 00:15"

    # 3. Switching followed workers with identically sized histories MUST invalidate lane cache keys!
    lane_paints = []
    tex_el = SimpleNamespace(absolute_width=200, absolute_height=40, parent=lambda: None)
    lane_doc = SimpleNamespace(
        get_element_by_id=lambda eid: tex_el if eid in ("cs-tex-slam_loops", "cs-tex-slam_fit") else None
    )
    panel._renderer = SimpleNamespace(
        slam_loops_lane=lambda *a: lane_paints.append(("loops", ctrl.snap["followed_submap_index"])) or "t",
        slam_fit_lane=lambda *a: lane_paints.append(("fit", ctrl.snap["followed_submap_index"])) or "t",
        fit_scale_and_threshold=lambda _s: (4.0, 2.0, "px"),
        fit_threshold_y_px=lambda *a: 20,
    )
    panel._set_tex = lambda *a: None
    ctrl.kf_marks = [(1.0, 1)]
    ctrl.fit_trace = [(1.0, 0.8, 0.8)]
    panel._update_lanes(lane_doc, ctrl)
    assert ("loops", 0) in lane_paints and ("fit", 0) in lane_paints

    # Switch to worker 1 with identical history counts & timestamp -> must repaint both lanes!
    ctrl.snap["followed_submap_index"] = 1
    panel._update_lanes(lane_doc, ctrl)
    assert ("loops", 1) in lane_paints and ("fit", 1) in lane_paints


def test_shared_finite_positive_fit_resolver_consistency(capture_modules):
    cam_mod = importlib.import_module(f"{capture_modules.controller.__package__}.camera_director")
    hud = capture_modules.hud.CaptureHudOverlay
    ctrl = capture_modules.controller.CaptureController()
    ctrl.slam_phase = "running"

    # reproj=0, rmse=3.2 and reproj=NaN, rmse=3.2 MUST behave identically across fit_chip and HUD.
    for snap in (
        {"state": "Tracking", "reprojection_median_px": 0.0, "rmse": 3.2, "lidar_rmse_m": 0.0},
        {"state": "Tracking", "reprojection_median_px": float("nan"), "rmse": 3.2, "lidar_rmse_m": 0.0},
        {"state": "Tracking", "reprojection_median_px": float("inf"), "rmse": 3.2, "lidar_rmse_m": float("nan")},
    ):
        ctrl.snap = snap
        label, val, text, is_high = cam_mod.resolve_fit_metric(snap)
        assert label == "Reprojection"
        assert val == pytest.approx(3.2)
        assert text == "3.20 px"
        assert is_high is True
        assert ctrl.fit_chip() == ("Reprojection", "3.20 px")
        assert hud._has_high_fit_error(ctrl) is True

    # Finite healthy reproj / rmse -> no warning.
    ctrl.snap = {"state": "Tracking", "reprojection_median_px": float("nan"), "rmse": 1.1}
    assert ctrl.fit_chip() == ("Reprojection", "1.10 px")
    assert hud._has_high_fit_error(ctrl) is False


def test_hover_cleanup_on_worker_switch_and_panel_lifecycle(capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    ctrl.publisher = SimpleNamespace(
        name="Camera Tracking",
        set_timeline_hover_time=Mock(),
        set_hovered_loop_arc=Mock(),
        set_hovered_legend_bucket=Mock(),
    )
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)

    # 1. Worker history switch clears active timeline hover & loop arc.
    ctrl.set_timeline_hover_time(4.0)
    ctrl.set_hovered_loop_arc((1.0, 4.0))
    ctrl._switch_worker_history(1)
    assert ctrl._timeline_hover_time is None
    assert ctrl._hovered_loop_arc is None
    ctrl.publisher.set_timeline_hover_time.assert_called_with(None)
    ctrl.publisher.set_hovered_loop_arc.assert_called_with(None)

    # 2. Timeline panel hide & unmount clear timeline hover & loop arc even without live doc.
    tpanel = capture_modules.timeline.CaptureTimelinePanel()
    ctrl.set_timeline_hover_time(6.0)
    ctrl.set_hovered_loop_arc((2.0, 6.0))
    tpanel.on_visibility_changed(False)
    assert ctrl._timeline_hover_time is None
    assert ctrl._hovered_loop_arc is None

    ctrl.set_timeline_hover_time(8.0)
    ctrl.set_hovered_loop_arc((3.0, 8.0))
    mock_doc = SimpleNamespace(get_element_by_id=lambda _id: None, remove_data_model=lambda _m: None)
    tpanel.on_unmount(mock_doc)
    assert ctrl._timeline_hover_time is None
    assert ctrl._hovered_loop_arc is None

    # 3. Rail panel hide & unmount clear hovered legend bucket.
    rpanel = capture_modules.rail.CaptureRailPanel()
    ctrl.set_hovered_legend_bucket(2)
    rpanel.on_visibility_changed(False)
    assert ctrl._hovered_legend_bucket is None
    ctrl.set_hovered_legend_bucket(1)
    rpanel.on_unmount(mock_doc)
    assert ctrl._hovered_legend_bucket is None


def test_chase_34_view_turns_smoothly_across_180_reversal():
    import math
    slam_panel = importlib.import_module("lfs_plugins.slam_panel")
    # Forward pose along +Z, then direct 180-degree reversal along -Z.
    pose_fwd = {"center": (0.0, 0.0, 5.0), "forward": (0.0, 0.0, 1.0), "scene_scale_unit": 1.0}
    eye, tgt, _up, sc, fwd = slam_panel._chase_34_view(None, None, None, None, pose_fwd, 0.25, 0.0)
    assert fwd[2] > 0.8

    # Reversing directly 180 degrees along -Z must smoothly turn via wrapped yaw instead of locking at +Z.
    pose_rev = {"center": (0.0, 0.0, 4.0), "forward": (0.0, 0.0, -1.0), "scene_scale_unit": 1.0}
    for i in range(16):
        eye, tgt, _up, sc, fwd = slam_panel._chase_34_view(eye, tgt, sc, fwd, pose_rev, 0.25, 0.25 * (i + 1))
        assert math.isfinite(fwd[0]) and math.isfinite(fwd[2])
    assert fwd[2] < -0.5


def test_step5_handoff_respects_show_overlays_and_frustum_toggle(capture_modules, monkeypatch):
    handoff_mod = importlib.import_module(f"{capture_modules.controller.__package__}.handoff")
    settings = SimpleNamespace(
        show_camera_frustums=False,
        camera_frustum_scale=0.1,
    )
    monkeypatch.setattr(handoff_mod.lf, "get_render_settings", lambda: settings, raising=False)

    ctrl = capture_modules.controller.CaptureController()
    ctrl.slam_phase = "done"
    ctrl.session = object()
    ctrl.publisher = SimpleNamespace(sync_proposed_cameras=lambda *_a: None)

    ctrl._step5_frustums_applied = False
    ctrl.visual_opts["show_overlays"] = False
    ctrl.visual_opts["show_camera_frustum"] = True
    ctrl._apply_proposed_cameras_to_viewport([1])
    assert settings.show_camera_frustums is False

    ctrl._step5_frustums_applied = False
    ctrl.visual_opts["show_overlays"] = True
    ctrl.visual_opts["show_camera_frustum"] = False
    ctrl._apply_proposed_cameras_to_viewport([1])
    assert settings.show_camera_frustums is False

    ctrl._step5_frustums_applied = False
    ctrl.visual_opts["show_overlays"] = True
    ctrl.visual_opts["show_camera_frustum"] = True
    ctrl._apply_proposed_cameras_to_viewport([1])
    assert settings.show_camera_frustums is True


def test_capture_controller_shutdown_drains_pools_and_blocks_unmount_recreation(capture_modules, monkeypatch):
    cmod = capture_modules.controller
    ctrl = cmod.CaptureController()
    session_stopped = []
    ctrl.session = SimpleNamespace(stop=lambda: session_stopped.append(True))
    scrub_calls = []
    pool_calls = []
    ctrl._scrub_pool = SimpleNamespace(shutdown=lambda **kw: scrub_calls.append(kw))
    ctrl.pool = SimpleNamespace(shutdown=lambda **kw: pool_calls.append(kw))
    monkeypatch.setattr(cmod, "_CONTROLLER", ctrl)
    monkeypatch.setattr(cmod, "_SHUTTING_DOWN", False)

    cmod.shutdown()
    assert session_stopped == [True]
    assert scrub_calls == [{"wait": True, "cancel_futures": True}]
    assert pool_calls == [{"wait": True, "cancel_futures": True}]
    assert cmod.get_existing() is None

    # Unmounting panels after shutdown must NOT recreate a new controller singleton.
    mock_doc = SimpleNamespace(get_element_by_id=lambda _id: None, remove_data_model=lambda _m: None)
    expanded_mod = importlib.import_module(f"{cmod.__package__}.expanded_preview")
    capture_modules.rail.CaptureRailPanel().on_unmount(mock_doc)
    capture_modules.timeline.CaptureTimelinePanel().on_unmount(mock_doc)
    expanded_mod.CaptureExpandedPreview().on_unmount(mock_doc)
    assert cmod._CONTROLLER is None
    monkeypatch.setattr(cmod, "_SHUTTING_DOWN", False)


def test_step5_cancel_button_present_in_capture_rail_rml():
    import xml.etree.ElementTree as ET

    rml = ROOT / "src/visualizer/gui/rmlui/resources/capture_rail.rml"
    root = ET.fromstring(rml.read_text(encoding="utf-8"))
    container = next(
        el for el in root.iter("div")
        if "cs-dataset-export-progress" in el.get("class", "").split()
    )
    cancel_btns = [
        btn for btn in container.iter("button")
        if btn.get("data-event-click") == "cancel_handoff"
    ]
    assert len(cancel_btns) == 1
    assert cancel_btns[0].get("data-if") == "can_cancel_handoff"


def test_step5_cancel_transient_handoff_aborts_without_disk_fallback_or_error(
    capture_modules, monkeypatch,
):
    module = capture_modules.controller
    handoff_mod = sys.modules[module.__package__ + ".handoff"]
    ctrl = module.CaptureController()
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    ctrl.status[5] = "ready"

    native_cancelled = []

    class FakeOpenCancellation:
        def cancel(self):
            native_cancelled.append(True)

    monkeypatch.setattr(handoff_mod.lf, "capture", SimpleNamespace(OpenCancellation=FakeOpenCancellation), raising=False)
    entered = Event()
    release = Event()
    export_called = []

    def prepare(_frame_sel, _gen, *, progress=None, cancel=None):
        assert isinstance(cancel, FakeOpenCancellation)
        if callable(progress):
            progress(1, 2, 10)
        entered.set()
        assert release.wait(timeout=5)
        raise RuntimeError("Operation cancelled")

    ctrl.session = SimpleNamespace(
        _prepare_handoff=prepare,
        export_colmap=lambda *a, **kw: export_called.append((a, kw)),
    )
    try:
        ctrl.train()
        assert entered.wait(timeout=5)
        assert ctrl.handoff_phase == "loading"
        assert ctrl.can_cancel_handoff() is True

        ctrl.cancel_handoff()
        assert native_cancelled == [True]
        assert ctrl.handoff_phase == "cancelling"
        assert ctrl.status[5] == "running"
        assert ctrl.can_cancel_handoff() is False
        assert ctrl.source_change_blocked() is True
        # While still cancelling, polling keeps cancelling state and blocks new exports.
        ctrl._poll_handoff()
        assert ctrl.handoff_phase == "cancelling"

        release.set()
        ctrl.handoff_future.result(timeout=5) if False else None
        # Wait for worker completion then poll cleanly.
        fut = ctrl.handoff_future
        assert fut is not None
        with pytest.raises(handoff_mod.CancelledError):
            fut.result(timeout=5)
        ctrl._poll_handoff()

        assert ctrl.handoff_phase == "ready"
        assert ctrl.status[5] == "ready"
        assert ctrl.error == ""
        assert ctrl.session is not None
        assert export_called == []
        assert ctrl.dataset_export_only is False
    finally:
        release.set()
        ctrl.pool.shutdown(wait=True)


def test_step5_cancel_dataset_export_waits_for_worker_and_protects_destination(
    capture_modules, monkeypatch, tmp_path,
):
    module = capture_modules.controller
    handoff_mod = sys.modules[module.__package__ + ".handoff"]
    ctrl = module.CaptureController()
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    ctrl.status[5] = "ready"
    ctrl.capture_path = str(tmp_path / "walk.mp4")

    native_cancelled = []

    class FakeOpenCancellation:
        def cancel(self):
            native_cancelled.append(True)

    monkeypatch.setattr(handoff_mod.lf, "capture", SimpleNamespace(OpenCancellation=FakeOpenCancellation), raising=False)
    target = tmp_path / "walk_capture_dataset"
    monkeypatch.setattr(ctrl, "_choose_dataset_destination", lambda: target)

    entered = Event()
    release = Event()

    def export_colmap(staging, *_args, cancel=None, **_kwargs):
        assert isinstance(cancel, FakeOpenCancellation)
        (Path(staging) / "images").mkdir()
        (Path(staging) / "images" / "0001.jpg").write_bytes(b"partial")
        entered.set()
        assert release.wait(timeout=5)
        raise RuntimeError("Operation cancelled")

    ctrl.session = SimpleNamespace(
        _validate_dataset_destination=Mock(),
        export_colmap=export_colmap,
    )
    try:
        ctrl.export_dataset()
        assert entered.wait(timeout=5)
        assert ctrl.handoff_phase == "exporting"
        assert ctrl.dataset_export_only is True
        assert ctrl.can_cancel_handoff() is True

        ctrl.cancel_handoff()
        assert native_cancelled == [True]
        assert ctrl.handoff_phase == "cancelling"
        assert ctrl.can_cancel_handoff() is False
        # Clicking export again while cancelling must be ignored.
        old_future = ctrl.export_future
        ctrl.export_dataset()
        assert ctrl.export_future is old_future

        release.set()
        with pytest.raises(handoff_mod.CancelledError):
            old_future.result(timeout=5)
        ctrl._poll_handoff()

        assert ctrl.handoff_phase == "ready"
        assert ctrl.status[5] == "ready"
        assert ctrl.dataset_export_only is False
        assert ctrl.error == ""
        assert ctrl.exported_dataset_dir == ""
        # Staging temp directory cleaned up and destination never created.
        assert list(tmp_path.iterdir()) == []
    finally:
        release.set()
        ctrl.pool.shutdown(wait=True)


def test_step5_cancel_after_publication_commit_does_not_hide_or_delete_dataset(
    capture_modules, monkeypatch, tmp_path,
):
    handoff_mod = sys.modules[capture_modules.controller.__package__ + ".handoff"]
    cancel = handoff_mod._HandoffCancel()
    staging = tmp_path / "staging"
    (staging / "images").mkdir(parents=True)
    (staging / "sparse").mkdir(parents=True)
    (staging / "images" / "a.jpg").write_bytes(b"img")
    (staging / "sparse" / "cameras.bin").write_bytes(b"cam")
    dest = tmp_path / "published"

    # Once commit starts, request_cancel() must return False and publication must succeed intact.
    assert cancel.begin_commit() is True
    assert cancel.request_cancel() is False
    assert cancel.is_committed() is True

    # A second _HandoffCancel where cancel arrives before begin_commit() aborts cleanly before touching dest.
    cancel2 = handoff_mod._HandoffCancel()
    assert cancel2.request_cancel() is True
    assert cancel2.begin_commit() is False
    with pytest.raises(handoff_mod.CancelledError):
        handoff_mod.SlamHandoffMixin._publish_dataset(staging, dest, cancel=cancel2, exact_path=True)
    assert not dest.exists()

    # Publishing with an active cancel completes cleanly and marks committed.
    cancel3 = handoff_mod._HandoffCancel()
    published_path, backup = handoff_mod.SlamHandoffMixin._publish_dataset(
        staging, dest, cancel=cancel3, exact_path=True,
    )
    assert published_path == str(dest)
    assert backup is None
    assert cancel3.is_committed() is True
    assert cancel3.request_cancel() is False
    assert (dest / "sparse" / "cameras.bin").read_bytes() == b"cam"


def test_step5_native_lf_cancelled_error_never_triggers_disk_fallback(capture_modules, monkeypatch):
    module = capture_modules.controller
    handoff_mod = sys.modules[module.__package__ + ".handoff"]

    class FakeLfCancelledError(RuntimeError):
        pass

    monkeypatch.setattr(handoff_mod.lf, "CancelledError", FakeLfCancelledError, raising=False)
    ctrl = module.CaptureController()
    ctrl.slam_phase = "done"
    ctrl.handoff_phase = "ready"
    export_called = []

    def prepare(*_args, **_kwargs):
        raise FakeLfCancelledError("Operation cancelled")

    ctrl.session = SimpleNamespace(
        _prepare_handoff=prepare,
        export_colmap=lambda *a, **kw: export_called.append(True),
    )
    try:
        ctrl.train()
        with pytest.raises(handoff_mod.CancelledError):
            ctrl.handoff_future.result(timeout=5)
        ctrl._poll_handoff()
        assert ctrl.handoff_phase == "ready"
        assert ctrl.error == ""
        assert export_called == []
    finally:
        ctrl.pool.shutdown(wait=True)


def test_extractor_rig_jobs_track_each_lens_selection(capture_modules):
    ctrl = capture_modules.controller.CaptureController()
    try:
        ctrl.capture_path = "dual.bag"
        ctrl.source_kind, ctrl.lens_count = "lidar_rig_mcap", 2
        indices = [[], [0, 1]]
        ctrl.source = SimpleNamespace(kind=ctrl.source_kind, lens_count=2,
                                      select_frames=lambda rng, lens: indices[lens])
        ctrl._copy_capture_range = Mock(return_value=object())
        ex = ctrl.extraction
        module = importlib.import_module(ex.__module__)
        opts, _, _, frames, _ = next(ex._jobs(ctrl, batch=False, retry=False))
        ex.results[opts["video"]] = module.ExtractionResult(
            2, "", None, "", None, range_revision=ctrl.range_rev,
            selected_frames=module.array("Q", frames).tobytes())
        indices[:] = [[0], [1]]
        ctrl.range_rev += 1
        ex.range_changed(ctrl)
        assert not ex.results
        indices[:] = [[], []]
        assert not list(ex._jobs(ctrl, batch=False, retry=False))
    finally:
        ctrl.pool.shutdown(wait=True)


def test_capture_controller_mono_and_unequal_stereo_playback_and_selection(capture_modules, tmp_path, monkeypatch):
    module = capture_modules.controller

    class FakeFrame:
        def __init__(self, lens, idx):
            self.lens = lens
            self.idx = idx
            self.shape = (64, 96, 3)

    class FakeMonoOrUnequalSource:
        def __init__(self, counts):
            self._counts = tuple(counts)
            self._times = tuple([float(i) for i in range(c)] for c in counts)
            self.lens_count = len(counts)
            self.kind = "TersusMcap"
            self.duration = max((ts[-1] for ts in self._times if ts), default=0.0)
            self.has_preview_point_cloud = False
            self.sharpness_calls = []

        def metadata(self):
            return {"input_kind": "lidar_rig_mcap", "tracking_calibration_ready": True}

        def lenses(self):
            return [
                {"name": f"lens{i}", "width": 1920, "height": 1200, "cx": 960.0, "cy": 600.0, "is_fisheye": True}
                for i in range(self.lens_count)
            ]

        def frame_count(self, lens):
            return self._counts[lens] if 0 <= lens < len(self._counts) else 0

        def frame_times(self, lens):
            return list(self._times[lens]) if 0 <= lens < len(self._times) else []

        def frame_time(self, lens, idx):
            ts = self._times[lens]
            return ts[idx] if 0 <= idx < len(ts) else 0.0

        def nearest_frame(self, lens, t):
            ts = self._times[lens] if 0 <= lens < len(self._times) else []
            if not ts:
                return 0
            return min(range(len(ts)), key=lambda i: abs(ts[i] - t))

        def read_preview(self, lens, idx, max_dim=0):
            if idx < 0 or idx >= self.frame_count(lens):
                return None
            return FakeFrame(lens, idx)

        def read_encoded(self, lens, idx):
            if idx < 0 or idx >= self.frame_count(lens):
                return b""
            return f"jpeg-l{lens}-f{idx}".encode("ascii")

        def select_frames(self, capture_range, lens=0):
            ts = self.frame_times(lens)
            return [i for i, t in enumerate(ts) if capture_range.is_time_kept(t)]

        def compute_sharpness(self, lens, max_dim, stride=1, first=0, stop=None):
            self.sharpness_calls.append(lens)
            return [10.0] * self.frame_count(lens)

        def odometry(self):
            return None

        def clips(self):
            return []

    cap_file = tmp_path / "capture.bag"
    cap_file.write_bytes(b"#ROSBAG V2.0\n")
    monkeypatch.setattr(module.lf, "get_scene", lambda: None, raising=False)
    monkeypatch.setattr(module.lf, "Tensor", SimpleNamespace(full=lambda shape, *a, **kw: SimpleNamespace(shape=tuple(shape))), raising=False)
    monkeypatch.setattr(module.mk, "lens_circle", lambda _cx, _cy, _nw, _nh, w, h, **_kw: SimpleNamespace(shape=(h, w)), raising=False)
    monkeypatch.setattr(module.lf.capture, "estimate_rim_occluders", lambda *_a, **_kw: [None, None], raising=False)
    monkeypatch.setattr(
        module.lf.capture,
        "CaptureRange",
        lambda: SimpleNamespace(
            clip_density=[],
            excluded_spans=[],
            in_time=0.0,
            out_time=-1.0,
            density="all",
            every_n=1,
            min_distance_m=0.5,
            min_angle_deg=15.0,
            target_fps=2.0,
            reset=lambda _d: None,
            normalize=lambda _d: None,
            is_time_kept=lambda _t: True,
        ),
        raising=False,
    )

    tl_mod = capture_modules.timeline
    cases = [
        ((0, 2), 1, 1.0, 1, [0, 1], False, True),
        ((2, 0), 0, 1.0, 1, [0, 1], True, False),
        ((2, 2), 0, 1.0, 1, [0, 1], True, True),
        ((2, 4), 1, 3.0, 3, [0, 1, 2, 3], True, True),
    ]
    for counts, expected_tl, seek_t, expected_frame, expected_kept, want_left, want_right in cases:
        src = FakeMonoOrUnequalSource(counts)
        monkeypatch.setattr(module.lf.capture, "open", lambda _p, cancellation=None, s=src: s, raising=False)
        ctrl = module.CaptureController()
        ctrl._update_coverage = lambda: None
        try:
            ctrl.open(str(cap_file))
            ctrl._jobs["open"][0].result(timeout=5)
            ctrl._poll_jobs()
            assert ctrl.error == ""

            assert ctrl._timeline_lens == expected_tl
            assert ctrl.frame_preview_failed is False
            assert (ctrl.displayed[1] is not None) is want_left
            assert (ctrl.displayed[2] is not None) is want_right
            assert ctrl.kept_indices() == expected_kept

            # Verify timeline panel recognizes frames and enables footer for right-only (0/2) as well!
            assert tl_mod._has_any_displayed_frame(ctrl) is True
            assert tl_mod._show_well_footer(ctrl) is True
            if counts == (0, 2):
                bindings = {}

                class FakeModel:
                    def bind_func(self, name, fn):
                        bindings[name] = fn

                    def bind(self, name, getter, _setter=None):
                        bindings[name] = getter

                    def bind_event(self, _name, _fn):
                        pass

                    def get_handle(self):
                        return None

                class FakeCtx:
                    def create_data_model(self, _name):
                        return FakeModel()

                monkeypatch.setattr(tl_mod.controller_mod, "get", lambda c=ctrl: c)
                panel = tl_mod.CaptureTimelinePanel()
                panel.on_bind_model(FakeCtx())
                assert bindings["has_frames"]() is True
                assert bindings["show_foot"]() is True

            ctrl.seek(seek_t, decode_preview=False)
            assert ctrl.frame == expected_frame
            left, right = ctrl._decode_frame_preview(src, ctrl.frame)
            assert ctrl._accept_frame_preview(src, ctrl.frame, left, right) is True
            assert ctrl.frame_preview_failed is False
            assert (ctrl.displayed[1] is not None) is want_left
            assert (ctrl.displayed[2] is not None) is want_right

            if counts == (2, 4):
                # At timeline frame 3, left displayed image is source frame 1 and right is source frame 3!
                assert ctrl._displayed_lens_frames == (1, 3)
                assert ctrl._source_frame_for_lens(0, 3) == 1
                assert ctrl._source_frame_for_lens(1, 3) == 3

                submitted = []
                monkeypatch.setattr(ctrl, "_submit_sam_preview", lambda l, f: submitted.append((l, f)))
                ctrl.mask_click(0, 0.5, 0.5)
                assert (0, 1) in ctrl.sam_points
                assert (0, 3) not in ctrl.sam_points
                assert submitted == [(0, 1)]
                assert ctrl._sam_preview_input(0, 1) == b"jpeg-l0-f1"

                # Brush edits in frame scope must also target source frame (0, 1) and export at index 1!
                ctrl.paint_scope = "frame"
                ctrl.mask_tool = "paint"
                fake_buf = SimpleNamespace(numel=16, clone=lambda: SimpleNamespace(numel=16))
                monkeypatch.setattr(module.mk, "paint_buffer_for_frame", lambda b, _h, _w: b or fake_buf)
                monkeypatch.setattr(module.mk, "stamp_segment", lambda *a, **kw: None)
                monkeypatch.setattr(module.mk, "any_nonzero", lambda m: m is not None)
                monkeypatch.setattr(module.lf, "undo", SimpleNamespace(push=lambda *a, **kw: None), raising=False)
                ctrl.brush_start(0, 0.5, 0.5)
                ctrl.brush_to(0, 0.55, 0.55)
                ctrl.brush_end()
                assert (0, 1) in ctrl.frame_add
                assert (0, 3) not in ctrl.frame_add
                assert ctrl.user_paint(0, 3, include_external=False) is not None

            if ctrl._preview_analysis is not None:
                ctrl._preview_analysis[1].result(timeout=5)
            assert src.sharpness_calls and src.sharpness_calls[0] == expected_tl
        finally:
            ctrl.pool.shutdown(wait=True)


def test_capture_controller_lidar_rig_calibration_gate_and_mixed_drop_rejection(capture_modules, tmp_path, monkeypatch):
    module = capture_modules.controller
    ctrl = module.CaptureController()
    try:
        # 1. LiDAR rig with tracking_calibration_ready=False MUST block can_start_slam().
        ctrl.source = SimpleNamespace(lens_count=2)
        ctrl.source_kind = "tersusmcap"
        ctrl.slam_phase = "ready"
        ctrl.report = {"input_kind": "lidar_rig_mcap", "tracking_calibration_ready": False}
        ctrl.metadata = {"input_kind": "lidar_rig_mcap", "tracking_calibration_ready": False}
        assert ctrl.can_start_slam() is False

        ctrl.report["tracking_calibration_ready"] = True
        ctrl.metadata["tracking_calibration_ready"] = True
        assert ctrl.can_start_slam() is True

        # 2. Mixed drop containing both video and LiDAR (.bag) files MUST be rejected explicitly.
        vid = tmp_path / "clip.mp4"
        bag = tmp_path / "all_capture.bag"
        vid.write_bytes(b"mp4")
        bag.write_bytes(b"#ROSBAG V2.0\n")
        monkeypatch.setattr(
            module.lf.slam,
            "classify_capture_drop",
            lambda _paths: {"videos": [str(vid)], "mcap": [str(bag)], "image_sequences": [], "masks": []},
            raising=False,
        )
        ctrl2 = module.CaptureController()
        try:
            ctrl2.open([str(vid), str(bag)])
            assert "open" not in ctrl2._jobs
            assert "LiDAR" in ctrl2.error or "cannot be opened together" in ctrl2.error
        finally:
            ctrl2.pool.shutdown(wait=True)
    finally:
        ctrl.pool.shutdown(wait=True)


def test_capture_people_clear_paint_and_staggered_hover_use_lens_local_indices(capture_modules, monkeypatch):
    ctrl_mod = capture_modules.controller
    tl_mod = capture_modules.timeline
    people_mod = sys.modules[ctrl_mod.__package__ + ".people"]
    lanes_mod = sys.modules[ctrl_mod.__package__ + ".lanes"]

    monkeypatch.setattr(ctrl_mod.lf, "undo", SimpleNamespace(push=lambda *a, **kw: None), raising=False)
    monkeypatch.setattr(
        ctrl_mod.lf.capture,
        "combine_paint_masked_u8",
        lambda _h, _w, a, b, _e: b if b is not None else a,
        raising=False,
    )

    def make_source(times_by_lens):
        return SimpleNamespace(
            kind="TersusMcap",
            lens_count=len(times_by_lens),
            frame_count=lambda l: len(times_by_lens[l]),
            frame_times=lambda l: list(times_by_lens[l]),
            frame_time=lambda l, f: times_by_lens[l][f],
            nearest_frame=lambda l, t: (
                min(range(len(times_by_lens[l])), key=lambda f: abs(times_by_lens[l][f] - t))
                if times_by_lens[l]
                else 0
            ),
            read_encoded=lambda l, f: (
                f"img-l{l}-f{f}".encode("ascii") if 0 <= f < len(times_by_lens[l]) else b""
            ),
        )

    ctrl = ctrl_mod.CaptureController()
    ctrl._update_coverage = lambda: None
    ctrl.stage = 3
    ctrl.lens_count = 2
    ctrl.paint_scope = "frame"
    ctrl.capture_range = SimpleNamespace(is_time_kept=lambda _t, *_a: True)

    try:
        # 1. 2/4 stereo at timeline frame 3 -> left decoded frame is 1.
        t_24 = ([0.0, 1.0], [0.0, 1.0, 2.0, 3.0])
        ctrl.source = make_source(t_24)
        ctrl._timeline_lens = 1
        ctrl.frame_times = list(t_24[1])
        ctrl.frame = 3
        ctrl.displayed = (3, None, None)
        ctrl._displayed_lens_frames = (1, 3)
        submitted = []
        ctrl.sam = SimpleNamespace(
            busy=False,
            request=None,
            phase="idle",
            close=lambda: None,
            submit=lambda l, f, image, *a, **kw: submitted.append((l, f, image)) or True,
        )
        prop = people_mod.PeopleProposal(ctrl.source, 3, {})
        ctrl.people_proposal = prop
        ctrl._submit_people_lens(prop)
        assert submitted == [(0, 1, b"img-l0-f1")]

        ctrl.people_proposal = None
        ctrl.frame_add = {(0, 1): SimpleNamespace(numel=4)}
        ctrl.frame_erase = {}
        ctrl.clear_paint()
        assert ctrl.frame_add == {}

        # 2. 0/2 right-only at timeline frame 1 -> must skip empty lens 0 and submit lens 1 frame 1!
        t_02 = ([], [0.0, 1.0])
        ctrl.source = make_source(t_02)
        ctrl._timeline_lens = 1
        ctrl.frame_times = list(t_02[1])
        ctrl.frame = 1
        ctrl.displayed = (1, None, None)
        ctrl._displayed_lens_frames = (None, 1)
        submitted.clear()
        prop02 = people_mod.PeopleProposal(ctrl.source, 1, {})
        ctrl.people_proposal = prop02
        ctrl._submit_people_lens(prop02)
        assert submitted == [(1, 1, b"img-l1-f1")]

        # 3. Staggered 3/4 at timeline frame 2 -> left decoded frame is 1 (at t=2.0), right is 2 (at t=2.0).
        t_34 = ([0.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0])
        ctrl.source = make_source(t_34)
        ctrl._timeline_lens = 1
        ctrl.frame_times = list(t_34[1])
        ctrl.duration = 3.0
        ctrl.frame = 2
        ctrl.displayed = (2, None, None)
        ctrl._displayed_lens_frames = (1, 2)
        submitted.clear()
        prop34 = people_mod.PeopleProposal(ctrl.source, 2, {})
        ctrl.people_proposal = prop34
        ctrl._submit_people_lens(prop34)
        assert submitted == [(0, 1, b"img-l0-f1")]

        prop34.ready = True
        prop34.masks = {0: SimpleNamespace(numel=8, shape=(8, 8))}
        ctrl.frame_add = {}
        ctrl.frame_erase = {}
        assert ctrl._people_lens_range_window(prop34, 0) == (0, 2)
        ctrl.apply_people()
        assert list(ctrl.frame_add.keys()) == [(0, 1)]

        # 4. Hover text and lane columns must use lens 0's own timestamps (left frame 1 is at t=2.0, NOT t=1.0).
        ctrl.has_static_paint_for_lens = lambda _l: False
        ctrl.per_frame_masked_keys = lambda: {(0, 1)}
        ctrl.per_frame_mask_keys = lambda: {(0, 1)}
        panel = tl_mod.CaptureTimelinePanel()
        panel._view = lambda _s: (0.0, 3.0)
        panel._mask_coverage = lambda _s: {}
        panel._mask_cov_times = {}
        panel._tr = lambda _k, v: v
        hover_t1, _ = panel._mask_hover_text(ctrl, 1.0)
        hover_t2, _ = panel._mask_hover_text(ctrl, 2.0)
        assert "L1: Not masked" in hover_t1
        assert "L1: Masked (Edited)" in hover_t2

        renderer = lanes_mod.LaneRenderer.__new__(lanes_mod.LaneRenderer)
        cols_l0 = renderer._mask_lens_columns(ctrl, 0, 300, 0.0, 3.0, (), {(0, 1)}, 4)
        # x=100 corresponds to t=1.0s (not masked); x=200 corresponds to t=2.0s (masked!).
        assert cols_l0[100] == 0
        assert cols_l0[200] == 1
    finally:
        ctrl.pool.shutdown(wait=True)


@pytest.mark.parametrize("scenario", ("probe_failure", "selected_export", "manual_override"))
def test_apply_all_preserves_sampling_when_queued_probe_is_delayed_or_retried(capture_modules, tmp_path, scenario):
    from threading import Event
    import time

    ctrl = capture_modules.controller.CaptureController(extracting=True)
    ctrl.source = object()
    ctrl.source_kind, ctrl.lens_count = "video", 1
    ctrl.stage = capture_modules.controller.OUTPUT
    ordinary, queued = str(tmp_path / "donor.mov"), str(tmp_path / "queued.mov")
    ctrl.clips = [dict(path=ordinary, start_frame=0, frame_count=1, start_time=0, duration=1)]
    ctrl.capture_path, ctrl.video_paths = ordinary, [ordinary]
    ctrl.frame_times, ctrl.duration = [0], 1
    ctrl._copy_capture_range = lambda **_: SimpleNamespace(
        kept_segments=lambda _: [SimpleNamespace(start=0, end=1)], is_time_kept=lambda _: True)
    api = capture_modules.lf.capture
    api.FrameExtractionControl = lambda: SimpleNamespace(cancelled=False, reset_progress=lambda: None)
    api._extraction_progress = Mock()
    api.CaptureRange = lambda: SimpleNamespace(normalize=lambda _: None)
    api.open = Mock(side_effect=[OSError("Temporary probe failure"), SimpleNamespace(
        kind="video", lens_count=1, duration=1, video_paths=[queued], clips=lambda: [])])
    probe_release = Event()
    if scenario == "selected_export":
        target = SimpleNamespace(
            kind="video", lens_count=1, duration=1, video_paths=[queued],
            clips=lambda: [{"log_profile": "sony-slog3"}],
            metadata=lambda: {"equirectangular_tracking": True})

        def open_video(*_args, **kwargs):
            if not kwargs.get("index_variable_rate"):
                assert probe_release.wait(5)
            return target

        api.open = Mock(side_effect=open_video)

    writer = Mock(return_value=(1, "", None))
    api._prepare_clip = Mock(return_value=writer)
    ex = ctrl.extraction
    try:
        ex.settings(ctrl).update(mode="interval", interval="3")
        ex.queue_videos(ctrl, [queued])
        ex.apply_to_all(ctrl)
        if scenario == "selected_export":
            assert ex.queue_probes
            ex.start(ctrl)
            assert ex.future is None
            probe_release.set()
        deadline = time.monotonic() + 5
        while ex.queue_probes and time.monotonic() < deadline:
            while ctrl._posted:
                ctrl._posted.pop(0)()
            time.sleep(.01)
        assert not ex.queue_probes
        if scenario == "selected_export":
            assert queued in ex.queue_info and queued not in ex.pending_queue_settings
            assert ex.settings_for_path(queued)["mode"] == "interval"
        else:
            assert queued in ex.queue_errors and queued in ex.pending_queue_settings
            ex.selected_queue_path = queued
            opts = ex.settings_for_path(queued)
            opts["format"] = "jpg"
            ex.apply_to_all(ctrl)
            assert ex.settings_for_path(ordinary)["format"] == "png"
            opts["format"] = "png"
            ex.selected_queue_path = ""
        if scenario == "manual_override":
            options = ex.settings_for_path(queued)
            ex.change(options, "fps", "5")
        ex.start(ctrl, batch=True)
        ex.future.result(timeout=5)
        assert ex.poll(ctrl)
        prepared = [call.args[0] for call in api._prepare_clip.call_args_list if call.args[0]["video"] == queued]
        assert len(prepared) == 1
        assert prepared[0]["color_transform"] == ("hdr_to_sdr" if scenario == "selected_export" else "auto")
        assert queued not in ex.pending_queue_settings
        assert queued not in ex.queue_errors
        assert ex.queue_info[queued] == (True, False)
        if scenario == "manual_override":
            assert prepared[0]["mode"] == "fps" and prepared[0]["fps"] == 5
            assert ex.settings_for_path(queued)["fps"] == "5"
        else:
            assert prepared[0]["mode"] == "interval" and prepared[0]["interval"] == 3
            assert ex.settings_for_path(queued)["mode"] == "interval"
    finally:
        probe_release.set()
        ctrl.pool.shutdown(wait=True, cancel_futures=True)
        ctrl._scrub_pool.shutdown(wait=True, cancel_futures=True)


def test_extractor_shutdown_cancels_active_export_and_uses_shared_teardown(capture_modules, monkeypatch):
    module = capture_modules.controller
    ctrl = module.CaptureController(extracting=True)

    from threading import Event

    started = Event()
    cancelled = Event()

    def running_export():
        started.set()
        return cancelled.wait(5)

    control = ctrl.extraction.control = Mock()
    control.cancel.side_effect = cancelled.set
    future = ctrl.extraction.future = ctrl.pool.submit(running_export)
    assert started.wait(5)
    native_mask_job = Mock()
    ctrl.mask_range_jobs[(0, 0)] = native_mask_job
    monkeypatch.setattr(module, "_EXTRACTOR", ctrl)
    monkeypatch.setattr(module, "_SHUTTING_DOWN", False)
    assert module.extraction_running()
    assert capture_modules.rail.FrameExtractorRailPanel._existing_controller() is ctrl
    module.shutdown()
    control.cancel.assert_called()
    assert future.done() and future.result()
    native_mask_job.cancel.assert_called()
    native_mask_job.wait.assert_called()
    assert not module.extraction_running()
    rail = capture_modules.rail.FrameExtractorRailPanel()
    rail.on_visibility_changed(False)
    assert module._EXTRACTOR is None
    assert rail._existing_controller() is None
