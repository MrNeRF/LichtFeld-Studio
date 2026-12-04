# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for Capture Studio SamBridge async retirement and UI-thread deferral."""

import sys
import types
from pathlib import Path


def _install_fake_lf(phases: list[str], fail_first_close: bool = False):
    state = {
        "closed": 0,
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
    monkeypatch.delitem(sys.modules, "lfs_plugins.capture_studio.masks", raising=False)

    from lfs_plugins.capture_studio.masks import SamBridge

    bridge = SamBridge(str(tmp_path / "sam"))
    bridge.request = 7
    bridge.phase = "ready"

    bridge.close()
    assert state["closed"] == 1
    assert state["polls"] == 1
    assert bridge.request == 0
    assert bridge.phase == "closing"
    assert bridge.busy is True

    assert bridge.poll() is False
    assert state["polls"] == 2
    assert bridge.phase == "closing"
    assert bridge.busy is True

    assert bridge.poll() is False
    assert state["polls"] == 3
    assert bridge.phase == "idle"
    assert bridge.busy is False

    # Subsequent polls are no-ops
    assert bridge.poll() is False
    assert state["polls"] == 3


def test_sam_bridge_close_defers_from_non_ui_thread(tmp_path, monkeypatch):
    scripts_dir = Path(__file__).parent.parent.parent / "src" / "python"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    fake_lf, state = _install_fake_lf(["closing", "idle"], fail_first_close=True)
    monkeypatch.setitem(sys.modules, "lichtfeld", fake_lf)
    monkeypatch.delitem(sys.modules, "lfs_plugins.capture_studio.masks", raising=False)

    from lfs_plugins.capture_studio.masks import SamBridge

    bridge = SamBridge(str(tmp_path / "sam_defer"))
    bridge.request = 9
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
    assert state["polls"] == 1
    assert bridge.busy is True

    # Following UI-thread poll observes idle -> cleanly retired.
    assert bridge.poll() is False
    assert state["polls"] == 2
    assert bridge.busy is False
    assert bridge.phase == "idle"
