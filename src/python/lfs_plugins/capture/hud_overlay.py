# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Quiet 2-line viewport HUD for Capture (lfs.capture_hud)."""

from __future__ import annotations

import os

import lichtfeld as lf

from . import controller as controller_mod


def _rgba(c, a: float = 1.0) -> tuple[float, float, float, float]:
    return (float(c[0]), float(c[1]), float(c[2]), a)


class CaptureHudOverlay(lf.ui.Panel):
    """Viewport overlay showing 2-line capture/SLAM telemetry and collapsed Timeline T pill."""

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
        x0, y0 = ui.get_viewport_pos()
        vw, vh = ui.get_viewport_size()
        line1, line2 = self._lines(s)
        badge = self._badge(s)
        pad = 10.0
        bw, bh = ui.calc_text_size(badge)
        w1 = ui.calc_text_size(line1)[0]
        w2 = ui.calc_text_size(line2)[0] if line2 else 0.0
        box_w = max(bw + 14.0 + w1, w2) + 2.0 * pad + 4.0
        box_h = (bh * (2 if line2 else 1)) + 2.0 * pad + (6.0 if line2 else 0.0)
        X, Y = x0 + 62.0, y0 + 12.0
        ui.draw_rect_rounded_filled(X, Y, X + box_w, Y + box_h, (0.055, 0.063, 0.078, 0.90), 6.0)
        ui.draw_rect_rounded(X, Y, X + box_w, Y + box_h, _rgba(pal["border"], 0.55), 6.0, 1.0)
        bx, by = X + pad, Y + pad
        ui.draw_rect_rounded_filled(bx - 4.0, by - 2.0, bx + bw + 4.0, by + bh + 2.0, _rgba(pal["primary"], 0.22), 4.0)
        ui.draw_text(bx, by, badge, _rgba(pal["primary"], 1.0))
        live = s.slam_phase in ("starting", "running", "finishing", "done")
        ui.draw_text(bx + bw + 14.0, by, line1, _rgba(pal["text"], 1.0 if live else 0.86))
        if line2:
            ui.draw_text(bx, by + bh + 6.0, line2, _rgba(pal["text_dim"], 1.0))

        # Quiet bottom-center pill when the timeline dock is collapsed
        if lf.ui.is_bottom_dock_collapsed() or not s.timeline_visible:
            text = "Timeline   T"
            tw, th = ui.calc_text_size(text)
            cx = x0 + vw * 0.5
            py = y0 + vh - th - 26.0
            ui.draw_rect_rounded_filled(cx - tw * 0.5 - 14.0, py - 6.0, cx + tw * 0.5 + 14.0, py + th + 6.0,
                                        (0.055, 0.063, 0.078, 0.84), 12.0)
            ui.draw_rect_rounded(cx - tw * 0.5 - 14.0, py - 6.0, cx + tw * 0.5 + 14.0, py + th + 6.0,
                                 _rgba(pal["primary"], 0.72), 12.0, 1.0)
            ui.draw_text(cx - tw * 0.5, py, text, _rgba(pal["text"], 0.95))

    @staticmethod
    def _badge(s) -> str:
        if s.source_kind in ("lidar_rig_mcap", "tersus_mcap"):
            model = str((s.metadata or {}).get("device_model") or "MVP-S1")
            return f"Tersus {model}"
        return "Capture"

    @staticmethod
    def _lines(s) -> tuple[str, str]:
        snap = s.snap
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
        dur = float(snap.get("duration", s.duration) or s.duration)
        ts = float(snap.get("timestamp", 0.0) or 0.0)
        clock = f"{controller_mod.fmt_clock(ts, False)} / {controller_mod.fmt_clock(dur, False)}"
        video_count = max(int(snap.get("video_count", 0) or 0), len(getattr(s, "video_paths", ()) or ()))
        vid_idx = int(snap.get("active_video_index", 0) or 0)
        vid_tag = f"  |  Video {min(vid_idx + 1, video_count)}/{video_count}" if video_count > 1 else ""
        label, value = s.fit_chip()
        pts = int(snap.get("map_points", 0) or 0)
        s.peak["cloud"] = pts = max(pts, int(s.peak.get("cloud", 0)))
        cloud = f"{pts / 1e6:.2f} M" if pts >= 1e6 else f"{pts / 1e3:.0f}k"
        kf = int(snap.get("keyframes", 0) or 0)
        loops = int(snap.get("loop_closures", 0) or 0)
        is_lidar = s.source_kind in ("lidar_rig_mcap", "tersus_mcap") or float(snap.get("lidar_rmse_m", 0.0) or 0.0) > 0.0
        if s.slam_phase == "done":
            kept = s.kept_count() if s.frame_count else kf
            return (
                f"{state}{vid_tag}   {clock}",
                f"{kept} kept  |  {label} {value}  |  Loops {loops}  |  Cloud {cloud}",
            )
        if s.slam_phase == "finishing" or state.lower() in ("draining depth", "adding depth"):
            dm = str(snap.get("depth_message") or "").strip()
            if state.lower() in ("draining depth", "adding depth") and dm:
                return f"{state}{vid_tag}   {clock}", f"KF {kf}  |  Loops {loops}  |  {dm}"
            ba_label = "visual-LiDAR BA" if is_lidar else "global BA"
            return f"{state}{vid_tag}   {clock}", f"KF {kf}  |  Loops {loops}  |  Cloud {cloud}  |  {ba_label}"
        ms = float(snap.get("processing_ms", 0.0) or 0.0)
        unit = "ms/scan" if is_lidar else "ms/frame"
        return f"{state}{vid_tag}   {clock}", f"KF {kf}  |  {label} {value}  |  Loops {loops}  |  Cloud {cloud}  |  {ms:.0f} {unit}"
