# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regression tests for Capture Stage 3/4/5 UX and handoff improvements."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import pytest

from test_capture_multi_video_and_hud import capture_modules  # noqa: F401


ROOT = Path(__file__).resolve().parents[2]


def test_sam_tool_status_distinguishes_stages_and_lens_step(capture_modules):
    mk = importlib.import_module(f"{capture_modules.controller.__package__}.masks")
    s = SimpleNamespace(
        _people_range=object(),
        mask_range_status={"stage": "staging", "progress": 0.15, "completed": 15, "total": 100, "lens_index": 1, "lens_total": 2},
    )
    assert mk.sam_tool_status(s) == "Staging frames (1/2) · 15% (15 / 100)"

    s.mask_range_status = {"stage": "forward", "progress": 0.45, "completed": 45, "total": 100, "lens_index": 1, "lens_total": 2}
    assert mk.sam_tool_status(s) == "Tracking forward (1/2) · 45% (45 / 100)"

    s.mask_range_status = {"stage": "reverse", "progress": 0.80, "completed": 80, "total": 100, "lens_index": 2, "lens_total": 2}
    assert mk.sam_tool_status(s) == "Tracking reverse (2/2) · 80% (80 / 100)"

    for stage_key, expected_prefix in [
        ("preparing", "Preparing frames"),
        ("patches", "Extracting patches"),
        ("motion", "Analyzing motion"),
        ("seed", "Seeding subject"),
        ("writing", "Writing masks"),
    ]:
        s.mask_range_status = {"stage": stage_key, "progress": 0.50, "completed": 5, "total": 10}
        assert mk.sam_tool_status(s).startswith(expected_prefix)


def test_people_range_updates_coverage_after_first_lens_and_cleans_on_cancel(capture_modules):
    ctrl_mod = capture_modules.controller
    people_mod = importlib.import_module(f"{ctrl_mod.__package__}.people")

    ctrl = ctrl_mod.CaptureController()
    src = object()
    ctrl.source = src
    ctrl.color_revision = 0
    ctrl.sam = SimpleNamespace(busy=False)
    cov_calls = []
    ctrl._update_coverage = lambda: cov_calls.append(dict(ctrl.mask_range_jobs))

    class FakeMask:
        shape = (8, 8)
        def reshape(self, _):
            return self

    class FakeJob:
        def __init__(self, statuses):
            self._statuses = list(statuses)
            self.cancelled = False
        def status(self):
            return self._statuses.pop(0) if len(self._statuses) > 1 else self._statuses[0]
        def cancel(self):
            self.cancelled = True

    job0 = FakeJob([
        {"done": False, "stage": "forward", "progress": 0.5, "completed": 5, "total": 10},
        {"done": True, "stage": "done", "progress": 1.0, "completed": 10, "total": 10},
    ])
    job1 = FakeJob([
        {"done": False, "stage": "staging", "progress": 0.2, "completed": 2, "total": 10},
        {"done": True, "cancelled": True, "progress": 0.2},
    ])
    launched = [job0, job1]
    ctrl._launch_mask_range = lambda *_a, **_kw: launched.pop(0)

    proposal = people_mod.PeopleProposal(
        source=src, frame=0, semantic={}, masks={0: FakeMask(), 1: FakeMask()}, limited=False, color_revision=0, border_offset=0
    )
    ctrl._people_range = people_mod.PeopleRange(proposal, object(), 0, (0, 9), [0, 1])

    # Launch lens 0
    assert ctrl._poll_people_range()
    assert ctrl._active_range_job == (0, 0)
    # Lens 0 mid-progress includes lens_index=1/2
    assert ctrl._poll_people_range()
    assert ctrl.mask_range_status["lens_index"] == 1
    assert ctrl.mask_range_status["lens_total"] == 2
    assert ctrl.mask_range_status["stage"] == "forward"
    assert len(cov_calls) == 0

    # Lens 0 completes -> coverage updates progressively BEFORE lens 1 finishes while keeping mask_range_jobs atomic!
    assert ctrl._poll_people_range()
    assert not ctrl.mask_range_jobs
    assert ctrl._people_range.completed.get((0, 0)) is job0
    assert len(cov_calls) == 1
    assert ctrl._active_range_job == (0, 1)

    # Lens 1 cancelled -> partial lens 0 job discarded cleanly and coverage refreshed
    assert ctrl._poll_people_range()
    assert ctrl.mask_range_status["lens_index"] == 2
    assert ctrl._poll_people_range()
    assert not ctrl.mask_range_jobs
    assert ctrl._people_range is None
    assert len(cov_calls) == 2


def test_stage4_refining_progress_imu_badge_and_fast_sparse_mode(capture_modules, tmp_path):
    ctrl_mod = capture_modules.controller
    rail_mod = capture_modules.rail
    fake_lf = capture_modules.lf

    ctrl = ctrl_mod.CaptureController()
    ctrl.capture_path = str(tmp_path / "clip.mp4")
    ctrl.source_kind = "video"
    ctrl.slam_phase = "finishing"
    ctrl.snap = {"phase": "refining", "state": "Refining", "message": "Running Global BA", "orientation_predictions": 420}

    with patch.object(rail_mod.controller_mod, "get", return_value=ctrl):
        assert rail_mod.CaptureRailPanel._step_value(2) == "Global BA…"
        assert 0.2 <= float(rail_mod.CaptureRailPanel._track_progress()) <= 0.9
        assert "IMU: active" in rail_mod.CaptureRailPanel._imu_badge_text()

        # Verify monotonic refining progress across all real C++ SlamEngine::finish() stages
        # and ensure "ba" substring does not false-match unrelated words like "balance".
        stage_progression = [
            ("Finishing map optimization", "Refining…"),
            ("Enriching spatial covisibility", "Covisibility…"),
            ("Running Global BA", "Global BA…"),
            ("Refining multi-camera rig BA", "Rig BA…"),
            ("Polishing covisibility & Global BA", "Global BA polish…"),
            ("High-res keyframe refinement", "High-res BA…"),
            ("Refining trajectory & scale", "Trajectory…"),
        ]
        prev_prog = 0.0
        for msg, expected_label in stage_progression:
            ctrl.snap["message"] = msg
            assert rail_mod.CaptureRailPanel._step_value(2) == expected_label
            cur_prog = float(rail_mod.CaptureRailPanel._track_progress())
            assert cur_prog > prev_prog, f"Non-monotonic refining progress for {msg!r}: {cur_prog} <= {prev_prog}"
            prev_prog = cur_prog
        ctrl.snap["message"] = "Rebalancing map weights"
        assert rail_mod.CaptureRailPanel._step_value(2) == "Refining…"

        # Verify Stage 1/3..3/3 depth drain prefix does not break frame counter parsing!
        ctrl.snap = {"phase": "colorizing", "state": "Draining depth", "depth_message": "Stage 1/3 · Estimating depth 10 / 100"}
        p1_early = float(rail_mod.CaptureRailPanel._track_progress())
        ctrl.snap["depth_message"] = "Stage 1/3 · Estimating depth 90 / 100"
        p1_late = float(rail_mod.CaptureRailPanel._track_progress())
        assert p1_late > p1_early + 0.30

        ctrl.snap["depth_message"] = "Stage 2/3 · Refining depth (MVS) 10 / 100"
        p2_early = float(rail_mod.CaptureRailPanel._track_progress())
        ctrl.snap["depth_message"] = "Stage 2/3 · Refining depth (MVS) 90 / 100"
        p2_late = float(rail_mod.CaptureRailPanel._track_progress())
        assert p2_early > p1_late
        assert p2_late > p2_early + 0.15

        ctrl.snap["depth_message"] = "Stage 3/3 · Fusing surfaces 10 / 100"
        p3_early = float(rail_mod.CaptureRailPanel._track_progress())
        ctrl.snap["depth_message"] = "Stage 3/3 · Fusing surfaces 90 / 100"
        p3_late = float(rail_mod.CaptureRailPanel._track_progress())
        assert p3_early > p2_late
        assert p3_late > p3_early + 0.05

        ctrl.snap["orientation_predictions"] = 0
        ctrl.snap["orientation_samples"] = 0
        assert rail_mod.CaptureRailPanel._imu_badge_text() == ""

    # Stage 4 refining step2 must have a progress bar wired to track_progress in capture_rail.rml
    rml = ROOT / "src/visualizer/gui/rmlui/resources/capture_rail.rml"
    root = ET.fromstring(rml.read_text(encoding="utf-8"))
    step2_progress = [
        el for el in root.iter("progress")
        if el.get("data-if") == "step2_on" and el.get("data-attr-value") == "track_progress"
    ]
    assert len(step2_progress) == 1

    # Overlap-only toggle clears cleanly when setting explicit Max frames or Export FPS
    ctrl.frame_sel_spatial = True
    ctrl.frame_sel_overlap_only = False
    ctrl.toggle_frame_sel_overlap_only()
    assert ctrl.frame_sel_overlap_only is True
    assert ctrl.frame_selection_dict()["target_export_fps"] == -1.0
    ctrl.set_frame_sel_max_frames(50)
    assert ctrl.frame_sel_overlap_only is False
    assert ctrl.frame_selection_dict()["target_max_frames"] == 50
    assert ctrl.frame_selection_dict()["target_export_fps"] > 0.0
    ctrl.toggle_frame_sel_overlap_only()
    assert ctrl.frame_sel_overlap_only is True
    ctrl.set_frame_sel_export_fps(2.0)
    assert ctrl.frame_sel_overlap_only is False
    assert ctrl.frame_selection_dict()["target_export_fps"] == 2.0

    # Fast sparse mode toggle forwards no_dense=True to Session.start
    clip_file = tmp_path / "clip.mp4"
    clip_file.touch()
    ctrl.capture_path = str(clip_file)
    ctrl.video_paths = [str(clip_file)]
    ctrl.slam_phase = "ready"
    assert ctrl.slam_no_dense is False
    ctrl.toggle_slam_no_dense()
    assert ctrl.slam_no_dense is True

    start = Mock()
    publisher = Mock(name="pub")
    publisher.name = ""
    fake_lf.slam = SimpleNamespace(
        Session=lambda: SimpleNamespace(start=start),
        ScenePublisher=lambda: publisher,
        _validate_work_directory=Mock(),
    )
    ctrl.source = SimpleNamespace(
        frame_count=lambda _l=0: 10,
        frame_time=lambda _l, f: float(f),
        select_frames=lambda _r: list(range(10)),
    )
    ctrl.frame_count = 10
    ctrl.frame_times = [float(i) for i in range(10)]
    ctrl.duration = 9.0
    ctrl.stage = 4
    ctrl.status = {1: "done", 2: "done", 3: "done", 4: "ready", 5: "locked"}
    ctrl.build_mask_spec = lambda: None
    ctrl.start_slam()
    start.assert_called_once()
    assert start.call_args.kwargs.get("no_dense") is True


def test_stage5_frustum_autoscale_show_cameras_skysphere_and_lidar_visibility(capture_modules, monkeypatch):
    ctrl_mod = capture_modules.controller
    fake_lf = capture_modules.lf

    ctrl = ctrl_mod.CaptureController()
    ctrl.session = object()
    ctrl.slam_phase = "done"
    ctrl.samples = [{"center": (0.0, 0.0, 0.0)}, {"center": (0.2, 0.0, 0.0)}, {"center": (0.4, 0.0, 0.0)}]
    ctrl.publisher = SimpleNamespace(sync_proposed_cameras=lambda *_a: None)
    settings = SimpleNamespace(show_camera_frustums=False, camera_frustum_scale=0.045)
    monkeypatch.setattr(fake_lf, "get_render_settings", lambda: settings, raising=False)

    # Tight 0.2m camera spacing auto-scales frustum down from 0.25 to ~0.07
    ctrl._apply_proposed_cameras_to_viewport([1, 2, 3])
    assert settings.show_camera_frustums is True
    assert 0.05 <= settings.camera_frustum_scale <= 0.10

    # Quick Show cameras toggle flips render settings cleanly
    assert ctrl.step5_cameras_visible() is True
    ctrl.toggle_step5_cameras()
    assert settings.show_camera_frustums is False
    assert ctrl.step5_cameras_visible() is False

    # Handoff preserves BackgroundMode.SKYSPHERE when already configured
    bg_enum = SimpleNamespace(SOLID_COLOR="solid", SKYSPHERE="skysphere")
    params = SimpleNamespace(
        has_params=lambda: True, gut=True, undistort=True, pose_opt=False,
        training_profile="sfm", mask_mode=None, bg_mode=bg_enum.SKYSPHERE,
    )
    monkeypatch.setattr(fake_lf, "BackgroundMode", bg_enum, raising=False)
    monkeypatch.setattr(fake_lf, "optimization_params", lambda: params, raising=False)
    monkeypatch.setattr(fake_lf, "MaskMode", SimpleNamespace(IGNORE="ignore", NONE="none"), raising=False)

    ctrl._configure_training_params_for_handoff(has_masks=False)
    assert params.bg_mode == bg_enum.SKYSPHERE

    # When bg_mode is None, handoff defaults to SOLID_COLOR
    params.bg_mode = None
    ctrl._configure_training_params_for_handoff(has_masks=False)
    assert params.bg_mode == bg_enum.SOLID_COLOR

    # LiDAR color button in capture_rail.rml is gated on has_lidar
    rml = ROOT / "src/visualizer/gui/rmlui/resources/capture_rail.rml"
    root = ET.fromstring(rml.read_text(encoding="utf-8"))
    lidar_btn = next(el for el in root.iter("button") if el.get("id") == "cs-color-lidar")
    assert lidar_btn.get("data-if") == "has_lidar"


def test_stage5_deferred_proposed_cameras_flush_when_show_cameras_toggled_on(capture_modules, monkeypatch):
    ctrl_mod = capture_modules.controller
    fake_lf = capture_modules.lf

    ctrl = ctrl_mod.CaptureController()
    ctrl.session = object()
    ctrl.slam_phase = "done"
    ctrl.render_mode_set = True
    ctrl.visual_opts["show_camera_frustum"] = False

    sync_calls = []
    vis_opts_calls = []
    settings = SimpleNamespace(show_camera_frustums=False, camera_frustum_scale=0.1)
    monkeypatch.setattr(fake_lf, "get_render_settings", lambda: settings, raising=False)
    ctrl.publisher = SimpleNamespace(
        name="",
        set_visual_options=lambda opts: vis_opts_calls.append(dict(opts)),
        sync_proposed_cameras=lambda sess, ids: sync_calls.append((sess, ids, settings.show_camera_frustums)),
    )

    # 1. With Show cameras disabled, _apply_proposed_cameras_to_viewport records deferred state.
    ctrl._apply_proposed_cameras_to_viewport([10, 20, 30])
    assert ctrl._proposed_cameras_deferred is True
    assert ctrl._pending_proposed_camera_ids == [10, 20, 30]
    assert sync_calls == [(ctrl.session, [10, 20, 30], False)]
    assert vis_opts_calls[-1]["show_camera_frustum"] is False

    # 2. Toggling Show cameras ON via Step 5 chip immediately flushes pending cameras with frustums visible.
    ctrl.toggle_step5_cameras()
    assert settings.show_camera_frustums is True
    assert ctrl._proposed_cameras_deferred is False
    assert sync_calls[-1] == (ctrl.session, [10, 20, 30], True)
    assert vis_opts_calls[-1]["show_camera_frustum"] is True

    # 3. Toggling OFF via visual option, receiving a new proposal, then enabling externally flushes on tick().
    ctrl.toggle_visual_option("show_camera_frustum")
    assert settings.show_camera_frustums is False
    ctrl._apply_proposed_cameras_to_viewport([40, 50])
    assert ctrl._proposed_cameras_deferred is True
    assert sync_calls[-1] == (ctrl.session, [40, 50], False)

    settings.show_camera_frustums = True
    ctrl._last_tick = 0.0
    ctrl.tick()
    assert ctrl._proposed_cameras_deferred is False
    assert sync_calls[-1] == (ctrl.session, [40, 50], True)
