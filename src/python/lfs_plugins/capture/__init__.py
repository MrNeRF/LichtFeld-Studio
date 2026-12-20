# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture built-in workflow package for LichtFeld Studio."""

from __future__ import annotations

from collections.abc import Sequence

from . import preferences as preferences

__all__ = [
    "CaptureHudOverlay",
    "CaptureRailPanel",
    "CaptureTimelinePanel",
    "get_controller",
    "open_capture",
    "open_for_extraction",
    "pick_capture_paths",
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
    if name == "controller_mod":
        from . import controller as controller_mod
        return controller_mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_controller():
    from . import controller as controller_mod
    return controller_mod.get()


def use_legacy_windows() -> bool:
    return preferences.use_legacy_windows()


def open_capture(
    path: str | Sequence[str] = "",
    auto_start: bool = False,
    output_path: str = "",
    initial_stage: int = 1,
    calibration_path: str = "",
    mask_paths: Sequence[str] = (),
    *,
    append_videos: bool = False,
    extraction: bool = False,
) -> bool:
    """Open Capture, optionally loading a capture folder, video(s), calibration JSON, masks, or MCAP."""
    import lichtfeld as lf
    from . import controller as controller_mod

    st = controller_mod.get_extractor() if extraction else controller_mod.get()
    st.ensure_hooks()
    try:
        other_preview = "lfs.capture_preview" if extraction else "lfs.frame_extractor_preview"
        lf.ui.set_panel_enabled(other_preview, False)
        lf.ui.set_panel_enabled(st.rail_panel_id, True)
        lf.ui.set_main_panel_active_tab(st.rail_panel_id)
    except Exception:
        pass
    if extraction and (path or calibration_path or mask_paths) and st.source_change_blocked():
        st.error = lf.ui.tr("capture.err_source_busy")
        st.touch()
        return False
    if path or calibration_path or mask_paths:
        st.open(
            path,
            initial_stage=initial_stage,
            auto_start=auto_start,
            output_path=output_path,
            calibration_path=calibration_path,
            mask_paths=mask_paths,
            append_videos=append_videos,
        )
    elif not extraction or st.source is not None:
        try:
            lf.ui.set_panel_enabled(st.timeline_panel_id, True)
            lf.ui.set_bottom_dock_collapsed(False)
            lf.ui.activate_bottom_dock_tab(st.timeline_panel_id)
        except Exception:
            pass
    return True


def pick_capture_paths() -> list[str]:
    """Open the native multi-select capture dialog and return naturally sorted paths."""
    import lichtfeld as lf
    from .controller import _natural_sort_key

    multi = getattr(lf.ui, "open_slam_capture_files_dialog", None)
    if callable(multi):
        picked = [str(p) for p in (multi() or []) if str(p).strip()]
        return sorted(picked, key=_natural_sort_key) if len(picked) > 1 else picked
    picker = getattr(lf.ui, "open_slam_capture_file_dialog", lf.ui.open_video_file_dialog)
    one = picker() or ""
    return [str(one)] if str(one).strip() else []


def open_for_extraction(path: str | Sequence[str] = "") -> bool:
    """Open the three-stage extraction flow, preserving the independent extraction session."""
    return open_capture(path=path, initial_stage=2, extraction=True)


def reset_for_new_project() -> None:
    """Called when creating a new project so stale Capture state clears cleanly."""
    from . import controller as controller_mod

    st = controller_mod.get()
    st.stop_slam()
    st.close_capture()
