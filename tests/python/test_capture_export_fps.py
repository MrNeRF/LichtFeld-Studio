# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for Capture Stage 5 dataset extraction FPS slider with no artificial frame cap."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def capture_modules():
    package = ModuleType("_capture_fps_test")
    package.__path__ = [str(ROOT / "src" / "python" / "lfs_plugins")]
    fake_lf = SimpleNamespace(
        has_scene=lambda: False,
        slam=SimpleNamespace(_scene_epoch=lambda: 1, _resolve_rig_calibration=lambda *_: {}),
        ui=SimpleNamespace(
            Panel=object,
            PanelSpace=SimpleNamespace(VIEWPORT_OVERLAY=0, SIDE_PANEL=1),
            request_redraw=lambda: None,
            tr=lambda key: key,
            open_slam_capture_files_dialog=Mock(return_value=[]),
            open_slam_capture_file_dialog=Mock(return_value=""),
            open_video_file_dialog=Mock(return_value=""),
        ),
        capture=SimpleNamespace(CaptureRange=lambda: SimpleNamespace(clip_density=[], is_time_kept=lambda _: True)),
    )
    modules = {
        package.__name__: package,
        f"{package.__name__}.panels": SimpleNamespace(panel_class=lambda _: lambda cls: cls),
        f"{package.__name__}.types": SimpleNamespace(Panel=object),
        "lichtfeld": fake_lf,
    }
    with patch.dict(sys.modules, modules):
        ctrl_mod = importlib.import_module(f"{package.__name__}.capture.controller")
        rail_mod = importlib.import_module(f"{package.__name__}.capture.rail_panel")
        yield SimpleNamespace(controller=ctrl_mod, rail=rail_mod)


def test_operator_refinement_requires_a_tracked_rig_even_after_changing_inputs(capture_modules):
    st = capture_modules.controller.CaptureController()
    st.source = object()
    st.source_kind = "video"
    st.is_fisheye = True
    st.lens_count = 2
    st.snap = {"operator_mask": "masked"}
    assert st.can_refine_operator_masks()
    assert not st.frame_selection_dict()["exact_operator_masks"]
    st.exact_operator_masks = True
    st.frame_sel_export_fps = 10.0
    for status in ("masked", "partial"):
        st.snap["operator_mask"] = status
        selection = st.frame_selection_dict()
        assert selection["exact_operator_masks"]
        assert selection["target_export_fps"] == 10.0
    for status in ("off", "failed", "not_found"):
        st.snap["operator_mask"] = status
        assert not st.frame_selection_dict()["exact_operator_masks"]
    st.snap["operator_mask"] = "masked"
    st.lens_count = 1
    assert not st.frame_selection_dict()["exact_operator_masks"]


def test_export_fps_stops_and_uncapped_estimation(capture_modules):
    controller_mod = capture_modules.controller
    rail_panel_mod = capture_modules.rail
    st = controller_mod.CaptureController()
    st.duration = 3600.0  # 3 x 20 min capture
    st.frame_count = 36000
    st.frame_proposal = {
        "total_keyframes": 23671,
        "proposed_keyframes": 7200,
        "blurry_rejected": 120,
        "spatial_rejected": 16351,
        "auto_target_frames": 7200,
        "tracked_duration_sec": 3600.0,
    }

    assert st.EXPORT_FPS_STOPS == (0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0)
    # Defaults to 2 fps (index 4), uncapped -> ~7,200 frames on a 60-minute capture!
    assert st.frame_sel_export_fps == 2.0
    assert st.frame_sel_export_fps_index() == 4
    assert st.estimated_export_frames() == 7200

    # Selecting 0.1 fps -> ~360 frames
    st.set_frame_sel_export_fps_index(0)
    assert st.frame_sel_export_fps == 0.1
    assert st.frame_selection_dict()["target_export_fps"] == 0.1
    assert st.frame_selection_dict()["target_max_frames"] == 0
    assert st.estimated_export_frames() == 360

    # Selecting 0.5 fps -> ~1,800 frames (no 300/1000 cap!)
    st.set_frame_sel_export_fps_index(2)
    assert st.frame_sel_export_fps == 0.5
    assert st.estimated_export_frames() == 1800

    # Selecting 5 fps -> ~18,000 frames
    st.set_frame_sel_export_fps_index(7)
    assert st.frame_sel_export_fps == 5.0
    assert st.estimated_export_frames() == 18000

    # Selecting 30 fps -> clamped only by available 23,671 frames!
    st.set_frame_sel_export_fps_index(10)
    assert st.frame_sel_export_fps == 30.0
    assert st.estimated_export_frames() == 23671

    with patch.object(controller_mod, "get", return_value=st):
        st.set_frame_sel_export_fps_index(4)
        assert rail_panel_mod.CaptureRailPanel._export_fps_text() == "2 fps (~7,200)"
        st.set_frame_sel_export_fps_index(0)
        assert rail_panel_mod.CaptureRailPanel._export_fps_text() == "0.1 fps (~360)"


def test_max_frames_api_has_no_artificial_cap(capture_modules):
    controller_mod = capture_modules.controller
    st = controller_mod.CaptureController()
    st.set_frame_sel_max_frames(25000)
    assert st.frame_sel_max_frames == 25000
    assert st.frame_selection_dict()["target_max_frames"] == 25000


def test_overlap_only_mode_decouples_fps_cap(capture_modules):
    controller_mod = capture_modules.controller
    st = controller_mod.CaptureController()
    st.duration = 60.0
    assert st.frame_sel_overlap_only is False
    assert st.frame_selection_dict()["target_export_fps"] == 2.0

    st.toggle_frame_sel_overlap_only()
    assert st.frame_sel_overlap_only is True
    assert st.frame_sel_spatial is True
    assert st.frame_selection_dict()["target_export_fps"] == -1.0
    assert st.frame_selection_dict()["target_max_frames"] == 0

    st.toggle_frame_sel_overlap_only()
    assert st.frame_sel_overlap_only is False
    assert st.frame_selection_dict()["target_export_fps"] == 2.0
