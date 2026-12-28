# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport camera director, formatting, and geometry helpers for Capture."""

from __future__ import annotations

import bisect
import math
import os
import tempfile
import time
from datetime import datetime
from _lfs_path_io import Path

import lichtfeld as lf


def fmt_clock(seconds: float, tenths: bool = True) -> str:
    seconds = max(0.0, float(seconds))
    m = int(seconds // 60)
    s = seconds - 60 * m
    return f"{m:02d}:{s:04.1f}" if tenths else f"{m:02d}:{int(s):02d}"


def fmt_bytes(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f} GB"
    if n >= 1_000_000:
        return f"{n / 1e6:.0f} MB"
    if n >= 1_000:
        return f"{n / 1e3:.0f} KB"
    return f"{n} B"


def fmt_capture_date(iso_text: str) -> str:
    text = (iso_text or "").strip()
    if not text:
        return ""
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.strftime("%-d %b %Y, %H:%M")
    except Exception:
        return text[:16]


def dataset_to_view(p) -> tuple[float, float, float]:
    return (float(p[0]), -float(p[1]), -float(p[2]))


def _rgb255(c) -> tuple[int, int, int]:
    return tuple(int(round(255.0 * float(v))) for v in c[:3])


def _smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _interp1d(xs: list[float], ys: list[float], x: float) -> float:
    if not xs:
        return 0.0
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    idx = bisect.bisect_right(xs, x)
    if idx <= 0:
        return ys[0]
    if idx >= len(xs):
        return ys[-1]
    x0, x1 = xs[idx - 1], xs[idx]
    span = x1 - x0
    if span <= 1e-12:
        return ys[idx]
    return ys[idx - 1] + (ys[idx] - ys[idx - 1]) * ((x - x0) / span)


def _work_root() -> str:
    root = os.environ.get("LFS_RESOLVED_CACHE_DIR") or os.environ.get("LFS_HOME")
    if root:
        d = (
            os.path.join(root, "cache", "capture")
            if root == os.environ.get("LFS_HOME")
            else os.path.join(root, "capture")
        )
    else:
        d = os.path.join(tempfile.gettempdir(), "lichtfeld_capture")
    os.makedirs(d, exist_ok=True)
    return d


def _capture_dataset_location(capture_path: str) -> tuple[Path, str]:
    p = Path(capture_path)
    if p.is_file() and p.suffix.lower() in (".mcap", ".bag"):
        capture_root = p.parent.parent if p.parent.name == "data" else p.parent
        dataset_name = f"{capture_root.name}_capture_dataset"
        target_parent = capture_root.parent
    elif p.is_dir():
        dataset_name = f"{p.name}_capture_dataset"
        target_parent = p.parent
    else:
        dataset_name = f"{p.stem}_capture_dataset"
        target_parent = p.parent
    return target_parent, dataset_name


def _clamp_vec3_len(v: tuple[float, float, float], max_len: float) -> tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n <= max_len or n < 1e-9 or not math.isfinite(n):
        return v
    scale = max_len / n
    return (v[0] * scale, v[1] * scale, v[2] * scale)


def _hermite_vec3(
    p0: tuple[float, float, float],
    m0: tuple[float, float, float],
    p1: tuple[float, float, float],
    m1: tuple[float, float, float],
    u: float,
) -> tuple[float, float, float]:
    u = max(0.0, min(1.0, u))
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    return tuple(h00 * p0[i] + h10 * m0[i] + h01 * p1[i] + h11 * m1[i] for i in range(3))


def _finite_pos(val) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    return f if (math.isfinite(f) and f > 0.0) else 0.0


def resolve_fit_metric(snap: dict | None) -> tuple[str, float, str, bool]:
    """Resolve the active SLAM fit metric consistently across HUD, fit chip, and camera director.

    Returns ``(label, value, formatted, is_high_error)`` using strictly finite positive values
    and matching thresholds (``> 15 cm`` LiDAR RMSE or ``> 2.0 px`` visual reprojection/RMSE).
    """
    if not snap:
        return ("Fit", 0.0, "—", False)
    lidar_m = _finite_pos(snap.get("lidar_rmse_m"))
    reproj_px = _finite_pos(snap.get("reprojection_median_px"))
    rmse_px = _finite_pos(snap.get("rmse"))
    visual_px = reproj_px if reproj_px > 0.0 else rmse_px
    if snap.get("final_ba_applied") and visual_px > 0.0:
        return ("Reprojection", visual_px, f"{visual_px:.2f} px", visual_px > 2.0)
    if lidar_m > 0.0:
        return ("LiDAR fit", lidar_m, f"{100.0 * lidar_m:.1f} cm", lidar_m > 0.15)
    if visual_px > 0.0:
        return ("Reprojection", visual_px, f"{visual_px:.2f} px", visual_px > 2.0)
    return ("Fit", 0.0, "—", False)


def _request_overlay_sync() -> None:
    ui = getattr(lf, "ui", None)
    sync = getattr(ui, "request_viewport_overlay_sync", None) if ui is not None else None
    if callable(sync):
        try:
            sync()
        except Exception:
            pass
    redraw = getattr(ui, "request_redraw", None) if ui is not None else None
    if callable(redraw):
        try:
            redraw()
        except Exception:
            pass


class CameraDirector:
    """Eased viewport moves and gentle orbits in visualizer (Y-up) coordinates."""

    def __init__(self):
        self.mode = "idle"  # idle | tween | orbit | chase
        self.tween = None
        self.orbit = None
        self.commanded = None
        self.user_override = False
        self._last_set_t: float | None = None
        self._last_set_pose: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
        self._vel_eye: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._vel_target: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def reset_state(self) -> None:
        was_override = self.user_override
        self.mode = "idle"
        self.tween = None
        self.orbit = None
        self.commanded = None
        self.user_override = False
        self._last_set_t = None
        self._last_set_pose = None
        self._vel_eye = (0.0, 0.0, 0.0)
        self._vel_target = (0.0, 0.0, 0.0)
        if was_override:
            _request_overlay_sync()

    def mark_user_override(self) -> None:
        changed = not self.user_override
        self.user_override = True
        self.mode = "idle"
        self.tween = None
        self.orbit = None
        self.commanded = None
        self._last_set_t = None
        self._last_set_pose = None
        self._vel_eye = (0.0, 0.0, 0.0)
        self._vel_target = (0.0, 0.0, 0.0)
        if changed:
            _request_overlay_sync()

    def clear_user_override(self) -> None:
        if self.user_override:
            self.user_override = False
            self.commanded = None
            self._last_set_t = None
            self._last_set_pose = None
            self._vel_eye = (0.0, 0.0, 0.0)
            self._vel_target = (0.0, 0.0, 0.0)
            _request_overlay_sync()

    @staticmethod
    def _current():
        getter = getattr(lf, "get_camera", None)
        cam = getter() if callable(getter) else None
        if cam is None:
            return None
        return tuple(map(float, cam.eye)), tuple(map(float, cam.target))

    def user_moved(self) -> bool:
        if self.commanded is None:
            return False
        cur = self._current()
        if cur is None:
            return False
        eye, tgt = cur
        ce, ct = self.commanded
        eps = max(0.02, 0.004 * math.dist(ce, ct))
        return math.dist(eye, ce) > eps or math.dist(tgt, ct) > eps

    def check_user_override(self) -> bool:
        if self.user_override:
            return True
        if self.commanded is not None and self.user_moved():
            self.mark_user_override()
            return True
        return False

    def tween_to(
        self,
        eye,
        target,
        duration: float = 1.6,
        then_orbit=None,
        *,
        preserve_velocity: bool = True,
    ) -> None:
        cur = self._current()
        if cur is None:
            return
        now = time.monotonic()
        dur = max(1e-3, float(duration))
        e0, g0 = cur[0], cur[1]
        e1, g1 = tuple(map(float, eye)), tuple(map(float, target))
        eye_span = math.dist(e0, e1)
        tgt_span = math.dist(g0, g1)

        if preserve_velocity and self._last_set_t is not None and (now - self._last_set_t) <= 0.25:
            m0_eye = _clamp_vec3_len(tuple(v * dur for v in self._vel_eye), 0.75 * eye_span)
            m0_tgt = _clamp_vec3_len(tuple(v * dur for v in self._vel_target), 0.75 * tgt_span)
        else:
            m0_eye = (0.0, 0.0, 0.0)
            m0_tgt = (0.0, 0.0, 0.0)

        if then_orbit:
            rad = float(then_orbit["radius"])
            elev = math.radians(float(then_orbit["elevation_deg"]))
            az = math.radians(float(then_orbit["azimuth_deg"]))
            w = math.radians(float(then_orbit["deg_per_s"]))
            v1_eye = (
                rad * math.cos(elev) * math.cos(az) * w,
                0.0,
                -rad * math.cos(elev) * math.sin(az) * w,
            )
            m1_eye = _clamp_vec3_len(tuple(v * dur for v in v1_eye), 0.75 * eye_span)
        else:
            m1_eye = (0.0, 0.0, 0.0)
        m1_tgt = (0.0, 0.0, 0.0)

        self.tween = (now, dur, e0, g0, e1, g1, m0_eye, m0_tgt, m1_eye, m1_tgt, then_orbit)
        self.mode = "tween"
        self.commanded = None

    def start_orbit(self, center, radius: float, elevation_deg: float,
                    azimuth_deg: float, deg_per_s: float) -> None:
        self.orbit = dict(
            center=tuple(center),
            radius=float(radius),
            elev=math.radians(elevation_deg),
            az=math.radians(azimuth_deg),
            w=math.radians(deg_per_s),
            t=time.monotonic(),
        )
        self.mode = "orbit"

    @staticmethod
    def orbit_pose(center, radius: float, elev: float, az: float):
        eye = (
            center[0] + radius * math.cos(elev) * math.sin(az),
            center[1] + radius * math.sin(elev),
            center[2] + radius * math.cos(elev) * math.cos(az),
        )
        return eye, center

    def update(self) -> bool:
        if self.check_user_override():
            return False
        if self.mode in ("idle", "chase"):
            return False
        now = time.monotonic()
        if self.mode == "tween":
            t0, dur, e0, g0, e1, g1, m0_eye, m0_tgt, m1_eye, m1_tgt, then_orbit = self.tween
            u = max(0.0, min(1.0, (now - t0) / max(1e-3, dur)))
            eye = _hermite_vec3(e0, m0_eye, e1, m1_eye, u)
            tgt = _hermite_vec3(g0, m0_tgt, g1, m1_tgt, u)
            self._set(eye, tgt)
            if u >= 1.0:
                if then_orbit:
                    self.start_orbit(**then_orbit)
                else:
                    self.mode = "idle"
            return True
        if self.mode == "orbit":
            o = self.orbit
            az = o["az"] + o["w"] * (now - o["t"])
            eye, tgt = self.orbit_pose(o["center"], o["radius"], o["elev"], az)
            self._set(eye, tgt)
            return True
        return False

    def _set(self, eye, tgt) -> None:
        now = time.monotonic()
        eye_t = tuple(map(float, eye))
        tgt_t = tuple(map(float, tgt))
        if self._last_set_t is not None and self._last_set_pose is not None:
            dt = now - self._last_set_t
            if 0.004 <= dt <= 0.25:
                pe, pt = self._last_set_pose
                raw_ve = tuple((eye_t[i] - pe[i]) / dt for i in range(3))
                raw_vt = tuple((tgt_t[i] - pt[i]) / dt for i in range(3))
                a = 0.45
                self._vel_eye = tuple((1.0 - a) * self._vel_eye[i] + a * raw_ve[i] for i in range(3))
                self._vel_target = tuple((1.0 - a) * self._vel_target[i] + a * raw_vt[i] for i in range(3))
        self._last_set_t = now
        self._last_set_pose = (eye_t, tgt_t)
        lf.set_camera(eye_t, tgt_t, (0.0, 1.0, 0.0))
        cur = self._current()
        self.commanded = cur if cur is not None else (eye_t, tgt_t)
