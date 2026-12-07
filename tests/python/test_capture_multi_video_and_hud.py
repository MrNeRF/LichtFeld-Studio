# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and integration tests for multi-video SLAM capture, HUD fixes, and branding."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
LOCALES = ROOT / "src" / "visualizer" / "gui" / "resources" / "locales"


@pytest.fixture
def capture_modules():
    package = ModuleType("_capture_mv_test")
    package.__path__ = [str(ROOT / "src" / "python" / "lfs_plugins")]
    fake_lf = SimpleNamespace(
        ui=SimpleNamespace(
            Panel=object,
            PanelSpace=SimpleNamespace(VIEWPORT_OVERLAY=0),
            request_redraw=lambda: None,
            tr=lambda key: key,
            open_slam_capture_files_dialog=Mock(return_value=[]),
            open_slam_capture_file_dialog=Mock(return_value=""),
            open_video_file_dialog=Mock(return_value=""),
        ),
        capture=SimpleNamespace(CaptureRange=lambda: SimpleNamespace()),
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
        )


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
    assert "KF 147" in line2
    assert "Loops 4" in line2
    assert "18 ms/frame" in line2
    assert "ms/scan" not in line2

    # Advance counters in snap and verify HUD reflects them immediately with zero timeline involvement.
    s.snap["keyframes"] = 212
    s.snap["loop_closures"] = 9
    s.snap["active_video_index"] = 4
    line1, line2 = hud._lines(s)
    assert "Video 5/5" in line1
    assert "KF 212" in line2
    assert "Loops 9" in line2

    # Finishing video SLAM says "global BA", never "visual-LiDAR BA".
    s.slam_phase = "finishing"
    _, line2 = hud._lines(s)
    assert "global BA" in line2
    assert "visual-LiDAR BA" not in line2

    # LiDAR SLAM keeps "visual-LiDAR BA" and "ms/scan".
    s.source_kind = "tersus_mcap"
    _, line2_lidar_fin = hud._lines(s)
    assert "visual-LiDAR BA" in line2_lidar_fin
    s.slam_phase = "running"
    _, line2_lidar_run = hud._lines(s)
    assert "ms/scan" in line2_lidar_run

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


def test_timeline_filmstrip_cache_invalidates_when_source_changes(capture_modules):
    tl_mod = capture_modules.timeline
    panel = tl_mod.CaptureTimelinePanel()
    src_a = SimpleNamespace(read_preview=Mock(return_value=None))
    src_b = SimpleNamespace(read_preview=Mock(return_value=None))
    s = SimpleNamespace(
        source=src_a,
        frame_count=10,
        frame_times=[float(i) for i in range(10)],
        duration=10.0,
        capture_path="/tmp/same_path_clip0.mp4",
        pool=Mock(),
        post=Mock(),
    )
    panel._film_source = src_a
    panel._film = [(0, "stale_thumb")]
    panel._film_n = 8
    panel._lane_keys["film"] = (200, 24, 1, 8, 8)
    s.source = src_b
    res = panel._ensure_film(s, 8)
    assert res is None
    assert panel._film is None
    assert panel._film_n == 0
    assert panel._film_source is src_b
    assert "film" not in panel._lane_keys
    s.pool.submit.assert_called_once()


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
