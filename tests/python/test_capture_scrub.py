# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

import importlib
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest


@pytest.mark.parametrize("gesture", ["box", "brush"])
def test_mask_gesture_does_not_follow_the_playhead(gesture):
    package = ModuleType("_capture_gesture_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    modules = {
        package.__name__: package,
        f"{package.__name__}.panels": SimpleNamespace(panel_class=lambda _: lambda cls: cls),
        f"{package.__name__}.types": SimpleNamespace(Panel=object),
        "lichtfeld": SimpleNamespace(ui=SimpleNamespace(request_redraw=lambda: None)),
    }
    with patch.dict(sys.modules, modules):
        module = importlib.import_module(f"{package.__name__}.capture_studio.timeline_panel")

    studio = SimpleNamespace(
        source=object(), frame=1, displayed=(1, "frame", None), stage=3,
        timeline_mode="mask", slam_phase="ready", mask_tool="paint" if gesture == "brush" else "box",
        wells_rev=0, brush_start=Mock(), brush_to=Mock(), brush_end=Mock(), mask_box=Mock(),
        touch=Mock(),
    )
    module.studio_mod.get = lambda: studio
    panel = module.CaptureTimelinePanel.__new__(module.CaptureTimelinePanel)
    panel._drag = None
    panel._well_norm = Mock(return_value=(0.2, 0.3))
    panel._on_well_down(0, Mock(get_parameter=Mock(return_value="0")))
    panel._well_norm.return_value = (0.5, 0.6)
    panel._on_move(None)
    studio.brush_to.reset_mock()
    studio.frame = 2
    studio.displayed = (2, "next", None)
    panel._on_move(None)
    panel._on_up(None)

    assert panel._drag is None
    studio.mask_box.assert_not_called()
    studio.brush_to.assert_not_called()
    if gesture == "brush":
        studio.brush_end.assert_called_once_with()


@pytest.mark.parametrize(("switch_source", "stage", "show_intermediate"), [
    (True, 2, False),
    (False, 3, False),
    (False, 2, True),
])
def test_capture_scrub_handles_result_after_navigation(switch_source, stage, show_intermediate):
    package = ModuleType("_capture_scrub_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    fake_lf = SimpleNamespace(ui=SimpleNamespace(request_redraw=lambda: None))
    with patch.dict(sys.modules, {package.__name__: package, "lichtfeld": fake_lf}):
        module = importlib.import_module(f"{package.__name__}.capture_studio.studio")

    studio = module.CaptureStudio.__new__(module.CaptureStudio)
    studio._frame_lock = threading.Lock()
    studio._scrub_pool = Mock()
    studio._frame_worker_busy = False
    studio._ready_frame = None
    studio.frame_count = 3
    studio.frame = 1
    studio.frame_preview_failed = False
    studio.stage = stage
    studio._update_coverage = Mock()
    studio.wells_rev = 0
    studio.displayed = (-1, None, None)

    def finish_old_decode(*_args):
        if switch_source:
            studio.source = second
        else:
            studio.frame = 2
        return "old"

    first = SimpleNamespace(lens_count=1, read_preview=Mock(side_effect=finish_old_decode))
    second = SimpleNamespace(lens_count=1, read_preview=Mock(return_value="current"))
    studio.source = first
    studio.request_frame_decode(1)
    studio._drain_frame_decode()

    assert studio._poll_frame_decode() == show_intermediate
    assert studio.displayed == ((1, "old", None) if show_intermediate else (-1, None, None))
    assert studio.wells_rev == int(show_intermediate)

    if not switch_source:
        first.read_preview.side_effect = None
        first.read_preview.return_value = "current"
    studio.request_frame_decode(studio.frame)
    studio._drain_frame_decode()

    assert studio._poll_frame_decode()
    assert studio.displayed == (studio.frame, "current", None)
    assert studio.wells_rev == 1 + int(show_intermediate)

    if stage == 3:
        studio.frame = 0
        studio.source.read_preview.side_effect = RuntimeError("decoder failed")
        studio.request_frame_decode(0)
        studio._drain_frame_decode()
        assert studio._poll_frame_decode()
        assert studio.frame_preview_failed
        assert studio.displayed[0] != studio.frame

        studio.source.read_preview.side_effect = None
        studio.touch = Mock()
        studio.source.nearest_frame = lambda *_: 0
        studio.duration = 1.0
        studio.seek(0.0)
        studio._drain_frame_decode()
        assert studio._poll_frame_decode()
        assert not studio.frame_preview_failed
        assert studio.displayed == (0, "current", None)

        studio.frame = 1
        studio.source.lens_count = 2
        studio.source.read_preview.side_effect = ["left", None]
        studio.request_frame_decode(1)
        studio._drain_frame_decode()
        assert studio._poll_frame_decode()
        assert studio.frame_preview_failed
        assert studio.displayed == (0, "current", None)
