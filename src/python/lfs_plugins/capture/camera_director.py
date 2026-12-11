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
    if p.is_file() and p.suffix.lower() == ".mcap":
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


def _default_export_dir(capture_path: str) -> str:
    target_parent, dataset_name = _capture_dataset_location(capture_path)
    override = os.environ.get("LFS_CAPTURE_EXPORT_DIR", "").strip()
    if override:
        base = Path(override) / dataset_name
        base.mkdir(parents=True, exist_ok=True)
        return str(base)

    candidate = target_parent / dataset_name
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        return str(candidate)
    except OSError:
        fallback = Path(_work_root()) / "exports" / dataset_name
        fallback.mkdir(parents=True, exist_ok=True)
        return str(fallback)


class CameraDirector:
    """Eased viewport moves and gentle orbits in visualizer (Y-up) coordinates."""

    def __init__(self):
        self.mode = "idle"  # idle | tween | orbit | chase
        self.tween = None
        self.orbit = None
        self.commanded = None

    @staticmethod
    def _current():
        cam = lf.get_camera()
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

    def tween_to(self, eye, target, duration: float = 1.6, then_orbit=None) -> None:
        cur = self._current()
        if cur is None:
            return
        self.tween = (time.monotonic(), duration, cur[0], cur[1], tuple(eye), tuple(target), then_orbit)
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
        if self.mode in ("idle", "chase"):
            return False
        if self.commanded is not None and self.user_moved():
            self.mode = "idle"
            self.commanded = None
            return False
        now = time.monotonic()
        if self.mode == "tween":
            t0, dur, e0, g0, e1, g1, then_orbit = self.tween
            u = _smooth((now - t0) / max(1e-3, dur))
            eye = tuple(e0[i] + (e1[i] - e0[i]) * u for i in range(3))
            tgt = tuple(g0[i] + (g1[i] - g0[i]) * u for i in range(3))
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
        lf.set_camera(eye, tgt, (0.0, 1.0, 0.0))
        cur = self._current()
        self.commanded = cur if cur is not None else (eye, tgt)
