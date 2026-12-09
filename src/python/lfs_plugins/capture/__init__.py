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
) -> bool:
    """Open Capture, optionally loading a capture folder, video(s), calibration JSON, masks, or MCAP."""
    import lichtfeld as lf
    from . import controller as controller_mod

    st = controller_mod.get()
    st.ensure_hooks()
    try:
        lf.ui.set_panel_enabled("lfs.capture_rail", True)
        lf.ui.set_main_panel_active_tab("lfs.capture_rail")
    except Exception:
        pass
    if append_videos and path and not (auto_start or calibration_path or mask_paths) and st.source_kind == "video":
        bundle = lf.slam.classify_capture_drop([path] if isinstance(path, str) else list(path))
        if (bundle["videos"] and bundle["is_clean_slam_drop"] and
                not (bundle["mcap"] or bundle["image_sequences"] or bundle["calibration"] or bundle["masks"])):
            st.append_videos(bundle["videos"])
            return True
    if path or calibration_path or mask_paths:
        st.open(
            path,
            initial_stage=initial_stage,
            auto_start=auto_start,
            output_path=output_path,
            calibration_path=calibration_path,
            mask_paths=mask_paths,
        )
    else:
        try:
            lf.ui.set_panel_enabled("lfs.capture_timeline", True)
            lf.ui.set_bottom_dock_collapsed(False)
            lf.ui.activate_bottom_dock_tab("lfs.capture_timeline")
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
    """Entry point for Tools > Extract Video Frames: opens Capture at Stage 2 (Range)."""
    if not path:
        picked = pick_capture_paths()
        path = picked if len(picked) > 1 else (picked[0] if picked else "")
    return open_capture(path=path, initial_stage=2)


def reset_for_new_project() -> None:
    """Called when creating a new project so stale Capture state clears cleanly."""
    from . import controller as controller_mod

    st = controller_mod.get()
    if st.session is not None and st.snap.get("running"):
        st.stop_slam()
    st.close_capture()
