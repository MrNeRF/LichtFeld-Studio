# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

import importlib
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest


@pytest.mark.parametrize("switch_source", [False, True])
def test_capture_scrub_discards_result_after_navigation(switch_source):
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
    studio.stage = 2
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

    assert not studio._poll_frame_decode()
    assert studio.displayed == (-1, None, None)
    assert studio.wells_rev == 0

    if not switch_source:
        first.read_preview.side_effect = None
        first.read_preview.return_value = "current"
    studio.request_frame_decode(studio.frame)
    studio._drain_frame_decode()

    assert studio._poll_frame_decode()
    assert studio.displayed == (studio.frame, "current", None)
    assert studio.wells_rev == 1
