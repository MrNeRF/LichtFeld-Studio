# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture Studio built-in workflow package for LichtFeld Studio."""

from __future__ import annotations

from . import preferences as preferences

__all__ = [
    "CaptureHudOverlay",
    "CaptureRailPanel",
    "CaptureTimelinePanel",
    "get_studio",
    "open_capture",
    "open_for_extraction",
    "preferences",
    "reset_for_new_project",
    "use_legacy_windows",
]


def __getattr__(name: str):
    if name == "CaptureHudOverlay":
        from .hud_overlay import CaptureHudOverlay
        return CaptureHudOverlay
    if name == "CaptureRailPanel":
        from .rail_panel import CaptureRailPanel
        return CaptureRailPanel
    if name == "CaptureTimelinePanel":
        from .timeline_panel import CaptureTimelinePanel
        return CaptureTimelinePanel
    if name == "studio_mod":
        from . import studio as studio_mod
        return studio_mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_studio():
    from . import studio as studio_mod
    return studio_mod.get()


def use_legacy_windows() -> bool:
    return preferences.use_legacy_windows()


def open_capture(path: str = "", auto_start: bool = False, output_path: str = "", initial_stage: int = 1) -> bool:
    """Open Capture Studio, optionally loading a capture folder/video/MCAP."""
    import lichtfeld as lf
    from . import studio as studio_mod

    st = studio_mod.get()
    st.ensure_hooks()
    try:
        lf.ui.set_panel_enabled("lfs.capture_rail", True)
        lf.ui.set_main_panel_active_tab("lfs.capture_rail")
    except Exception:
        pass
    if path:
        st.open(path, initial_stage=initial_stage, auto_start=auto_start, output_path=output_path)
    else:
        try:
            lf.ui.set_panel_enabled("lfs.capture_timeline", True)
            lf.ui.set_bottom_dock_collapsed(False)
            lf.ui.activate_bottom_dock_tab("lfs.capture_timeline")
        except Exception:
            pass
    return True


def open_for_extraction(path: str = "") -> bool:
    """Entry point for Tools > Extract Video Frames: opens Capture Studio at Stage 2 (Range)."""
    import lichtfeld as lf

    if not path:
        picker = getattr(lf.ui, "open_slam_capture_file_dialog", lf.ui.open_video_file_dialog)
        path = picker() or ""
    return open_capture(path=path, initial_stage=2)


def reset_for_new_project() -> None:
    """Called when creating a new project so stale Capture Studio state clears cleanly."""
    from . import studio as studio_mod

    st = studio_mod.get()
    if st.session is not None and st.snap.get("running"):
        st.stop_slam()
    st.close_capture()
