# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture viewport HUD for Capture (lfs.capture_hud)."""

from __future__ import annotations

import os

import lichtfeld as lf

from . import controller as controller_mod
from .camera_director import resolve_fit_metric
from .telemetry import summary_for


def _rgba(c, a: float = 1.0) -> tuple[float, float, float, float]:
    return (float(c[0]), float(c[1]), float(c[2]), a)


def _fit_text(ui, text: str, width: float) -> str:
    if ui.calc_text_size(text)[0] <= width:
        return text
    suffix = "..."
    if ui.calc_text_size(suffix)[0] > width:
        return ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ui.calc_text_size(text[:mid] + suffix)[0] <= width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + suffix


class CaptureHudOverlay(lf.ui.Panel):
    """Viewport overlay showing capture/SLAM telemetry and collapsed Timeline T pill."""

    id = "lfs.capture_hud"
    label = "capture.hud_label"
    space = lf.ui.PanelSpace.VIEWPORT_OVERLAY
    order = 40

    @classmethod
    def poll(cls, context) -> bool:
        s = controller_mod.get()
        return bool(s.capture_path) and s.handoff_phase not in ("loading", "settling", "handed_off")

    def draw(self, ui):
        s = controller_mod.get()
        if not s.capture_path or s.handoff_phase in ("loading", "settling", "handed_off"):
            return
        pal = s.palette()
        surface = pal.get("surface", (0.055, 0.063, 0.078))
        x0, y0 = ui.get_viewport_pos()
        vw, vh = ui.get_viewport_size()
        line1, line2 = self._lines(s)
        line2_alert = self._line2_alert_level(s)
        badge = self._badge(s)
        pad = 10.0
        X, Y = x0 + 62.0, y0 + 12.0
        available = vw - 62.0 - 3.0 * pad
        telemetry = summary_for(s)
        for rate in (telemetry.hud_rate, telemetry.hud_compact):
            if rate and ui.calc_text_size(f"{badge}   {rate}")[0] <= available:
                badge = f"{badge}   {rate}"
                break
        _, line_height = ui.calc_text_size(badge)
        if available > 0.0 and line_height > 0.0:
            live = s.slam_phase in ("starting", "running", "finishing", "done")
            line2_col = (
                _rgba(pal["error"])
                if line2_alert == "error"
                else (_rgba(pal["warning"]) if line2_alert == "warning" else _rgba(pal["text_dim"]))
            )
            rows = [
                (badge, _rgba(pal["primary"])),
                (line1, _rgba(pal["text"], 1.0 if live else 0.86)),
                (line2, line2_col),
            ]
            rows = [(_fit_text(ui, content, available), color) for content, color in rows if content]
            rows = [(content, color) for content, color in rows if content]
            stride = line_height + 4.0
            rows = rows[:max(0, int((vh - 12.0 - 2.0 * pad + 4.0) / stride))]
            if rows:
                box_w = max(ui.calc_text_size(content)[0] for content, _ in rows) + 2.0 * pad
                box_h = len(rows) * stride - 4.0 + 2.0 * pad
                ui.draw_rect_rounded_filled(X, Y, X + box_w, Y + box_h, _rgba(surface, 0.90), 6.0)
                ui.draw_rect_rounded(X, Y, X + box_w, Y + box_h, _rgba(pal["border"], 0.55), 6.0, 1.0)
                for i, (content, color) in enumerate(rows):
                    ui.draw_text(X + pad, Y + pad + i * stride, content, color)

        # Quiet bottom-center pill when the timeline dock is collapsed or closed
        timeline_shown = (
            s.timeline_is_visible()
            if hasattr(s, "timeline_is_visible")
            else (bool(s.timeline_visible) and not lf.ui.is_bottom_dock_collapsed())
        )
        if not timeline_shown:
            text = self._timeline_pill_text()
            tw, th = ui.calc_text_size(text)
            cx = x0 + vw * 0.5
            py = y0 + vh - th - 26.0
            ui.draw_rect_rounded_filled(cx - tw * 0.5 - 14.0, py - 6.0, cx + tw * 0.5 + 14.0, py + th + 6.0,
                                        _rgba(surface, 0.90), 12.0)
            ui.draw_rect_rounded(cx - tw * 0.5 - 14.0, py - 6.0, cx + tw * 0.5 + 14.0, py + th + 6.0,
                                 _rgba(pal["primary"], 0.72), 12.0, 1.0)
            ui.draw_text(cx - tw * 0.5, py, text, _rgba(pal["text"], 0.95))

    @staticmethod
    def _timeline_pill_text() -> str:
        label = lf.ui.tr("capture.timeline_label")
        trigger = ""
        keymap = getattr(lf, "keymap", None)
        if keymap is not None:
            try:
                trigger = keymap.get_trigger_description(
                    keymap.Action.CAPTURE_TOGGLE_TIMELINE, keymap.ToolMode.CAPTURE,
                )
            except Exception:
                trigger = ""
        return f"{label}   {trigger}" if trigger else label

    @staticmethod
    def _badge(s) -> str:
        if s.source_kind in ("lidar_rig_mcap", "tersus_mcap"):
            meta = s.metadata or {}
            vendor = str(meta.get("vendor") or "")
            model = str(meta.get("device_model") or meta.get("model") or ("SHARE C1" if vendor == "share_c1" else "MVP-S1"))
            if vendor == "share_c1" or model.lower().startswith("share"):
                return model if model.lower().startswith("share") else f"SHARE {model}"
            return f"Tersus {model}"
        return lf.ui.tr("capture.tab_label")

    @staticmethod
    def _tr(key: str, default: str) -> str:
        try:
            val = lf.ui.tr(key)
            if val and val != key:
                return val
        except Exception:
            pass
        return default

    @staticmethod
    def _effective_tracking_lost(s) -> bool:
        snap = s.snap or {}
        if snap.get("live_camera_is_ghost"):
            return True
        if snap.get("parallel_submap_active"):
            return str(snap.get("followed_submap_state") or "") == "Lost"
        return str(snap.get("state") or "") == "Lost"

    @staticmethod
    def _has_high_fit_error(s) -> bool:
        _, _, _, is_high = resolve_fit_metric(s.snap or {})
        return is_high

    @classmethod
    def _line2_alert_level(cls, s) -> str:
        if s.slam_phase not in ("starting", "running"):
            return "normal"
        if cls._effective_tracking_lost(s):
            return "error"
        if cls._has_high_fit_error(s):
            return "warning"
        return "normal"

    @classmethod
    def _lines(cls, s) -> tuple[str, str]:
        snap = s.snap or {}
        if s.slam_phase == "ready":
            if s.preview_cloud:
                path = f"  |  {s.odometry['path_length_m']:.0f} m path" if s.odometry else ""
                pts = f"{s.preview_point_count / 1e6:.1f} M points" if s.preview_point_count else ""
                cloud_path = getattr(s.source, "preview_point_cloud_path", "") if s.source is not None else ""
                cloud_name = os.path.basename(cloud_path) if cloud_path else "Preview.pcd"
                return "Device preview  |  not yet refined", f"{cloud_name}  {pts}{path}  |  on-device odometry"
            if s.loading:
                return "Reading capture...", ""
            kept = s.kept_count() if s.frame_count else 0
            clips = getattr(s, "clips", ()) or ()
            clip_tag = f"  |  {len(clips)} videos" if len(clips) > 1 else ""
            stage = lf.ui.tr(controller_mod.STAGES[s.stage - 1])
            kept_label = lf.ui.tr("capture.range_kept")
            return f"{stage}{clip_tag}  |  {kept_label} {kept} / {s.frame_count}", s.mask_summary()

        state = "Tracking done" if s.slam_phase == "done" else str(snap.get("state") or "Starting")
        video_count = max(int(snap.get("video_count", 0) or 0), len(getattr(s, "video_paths", ()) or ()))
        vid_idx = int(snap.get("active_video_index", 0) or 0)
        parallel = bool(snap.get("parallel_submap_active", False))
        followed_label = str(snap.get("followed_submap_label") or "").strip()
        is_lidar = s.source_kind in ("lidar_rig_mcap", "tersus_mcap") or float(snap.get("lidar_rmse_m", 0.0) or 0.0) > 0.0

        if s.slam_phase == "done":
            kept = s.kept_count() if s.frame_count else int(snap.get("keyframes", 0) or 0)
            warn = ""
            if cls._has_high_fit_error(s):
                label, value = s.fit_chip()
                warn = f"  |  {label} {value}"
            return state, f"{kept} kept{warn}"

        if s.slam_phase == "finishing" or state.lower() in ("draining depth", "adding depth"):
            dm = str(snap.get("depth_message") or "").strip()
            if state.lower() in ("draining depth", "adding depth") and dm:
                return state, dm
            ba_label = "visual-LiDAR BA" if is_lidar else "global BA"
            return state, ba_label

        # Live tracking: stay calm and uncluttered — show active capture/followed submap identity,
        # and expand line 2 ONLY for exceptional conditions (tracking loss or high fit error).
        if parallel and followed_label:
            line1 = cls._tr("capture.hud_following", "Following: {label}").format(label=followed_label)
        else:
            vid_tag = f"  |  Video {min(vid_idx + 1, video_count)}/{video_count}" if video_count > 1 else ""
            line1 = f"{state}{vid_tag}"

        if cls._effective_tracking_lost(s):
            return line1, cls._tr(
                "capture.hud_tracking_lost",
                "Tracking lost — hold steady or revisit mapped area",
            )
        if cls._has_high_fit_error(s):
            label, value = s.fit_chip()
            return line1, f"{label} {value}"
        return line1, ""
