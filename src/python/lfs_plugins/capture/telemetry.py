# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared presentation of native Capture throughput and active time."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import NamedTuple

import lichtfeld as lf


class TelemetrySummary(NamedTuple):
    hud_rate: str = ""
    hud_compact: str = ""
    slam_rate: str = ""
    slam_timing: str = ""
    slam_rate_hint: str = ""
    slam_summary: str = ""


_UNITS = {
    "frames": "status.fps",
    "pairs": "capture.slam_pair_rate",
    "scans": "capture.slam_scan_rate",
    "probes": "capture.slam_probe_rate",
    "lens_frames": "capture.slam_lens_rate",
    "views": "capture.slam_view_rate",
}


def _positive(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return number if math.isfinite(number) and number > 0 else 0.0


def _clock(seconds: int) -> str:
    if seconds < 0:
        return "--:--"
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02}:{seconds:02}"
    return f"{minutes}:{seconds:02}"


def _timing(elapsed: str, eta: int | None) -> str:
    text = f"{lf.ui.tr('capture.slam_elapsed')} {elapsed}"
    if eta is not None:
        text += f" · {lf.ui.tr('capture.slam_stage_eta')} {_clock(eta or -1)}"
    return text


def _speed(value: float) -> str:
    return f"{value:.1f}×" if value >= 0.05 else ("<0.1×" if value else "--")


def format_telemetry(snap: dict | None, slam_phase: str) -> TelemetrySummary:
    """Accept either a throughput sub-dictionary or flat ThroughputSnapshot fields."""
    if slam_phase not in ("starting", "running", "finishing", "done"):
        return TelemetrySummary()
    snap = snap or {}
    data = snap.get("throughput") or snap
    phase = snap.get("phase")
    if phase in ("error", "stopped"):
        return TelemetrySummary()
    if phase == "finished":
        slam_phase = "done"
    elif phase in ("loop_closure", "refining", "colorizing"):
        slam_phase = "finishing"
    elapsed = _positive(data.get("active_elapsed_sec"))
    unit = str(data.get("rate_unit", "frames"))
    language = getattr(lf.ui, "get_current_language", lambda: "")()
    return _present(language, slam_phase, bool(snap.get("paused")), unit,
                    int(elapsed) if elapsed else -1, math.ceil(_positive(data.get("stage_eta_sec"))),
                    _positive(data.get("fps")), _positive(data.get("realtime_factor")),
                    _positive(data.get("avg_realtime_factor")) if slam_phase == "done" else 0.0,
                    _positive(data.get("rate_instant")))


# Cache only displayed scalars. Never keep a native snapshot or preview alive.
@lru_cache(maxsize=8)
def _present(language, phase, paused, unit, seconds, eta, fps, factor, average, instant):
    elapsed = _clock(seconds)
    if phase == "done":
        if seconds < 0 and not average:
            return TelemetrySummary()
        total = f"{lf.ui.tr('capture.slam_total')} {elapsed}"
        summary = f"{total} · {lf.ui.tr('capture.slam_average')} {_speed(average)}"
        return TelemetrySummary(hud_rate=summary, hud_compact=total, slam_summary=summary)

    timing = _timing(elapsed, None if paused else eta)
    if paused or (phase == "finishing" and unit in ("frames", "pairs", "scans")):
        return TelemetrySummary(hud_rate=elapsed, slam_timing=timing)

    label = lf.ui.tr(_UNITS.get(unit, "status.fps"))
    rate = f"{fps:.1f}" if fps else "--"
    rail = f"{rate} {label}"
    hint = f"{lf.ui.tr('capture.slam_now')} {instant:.1f} {label}" if instant else ""
    if unit in ("probes", "lens_frames", "views"):
        return TelemetrySummary(elapsed, "", rail, timing, hint)

    speed = _speed(factor)
    hud = f"{rate} {lf.ui.tr('status.fps')}" if unit == "pairs" else rail
    return TelemetrySummary(f"{hud} · {speed}", speed, f"{rail} · {speed}", timing, hint)


def summary_for(ctrl) -> TelemetrySummary:
    summary = getattr(ctrl, "telemetry_summary", None)
    if callable(summary):
        return summary()
    return format_telemetry(getattr(ctrl, "snap", None), getattr(ctrl, "slam_phase", ""))


class MaskTiming:
    """Measure per-phase mask progress using the job clock across both lenses."""

    def __init__(self):
        self._key = None

    def text(self, ctrl) -> str:
        status = getattr(ctrl, "operator_mask_status", None) or {}
        if not status.get("running") or status.get("done"):
            self._key = None
            return ""
        phase = status.get("phase")
        key = (id(getattr(ctrl, "_operator_mask_job", None)), status.get("clip_index"), phase)
        wall = _positive(status.get("wall_seconds"))
        count = _positive(status.get("completed"))
        total = _positive(status.get("total"))
        if self._key != key or wall < self._wall or count < self._count:
            self._key = key
            self._start = wall
            self._baseline = count
            self._last_progress = wall
        elif count > self._count:
            self._last_progress = wall
        self._wall, self._count = wall, count
        duration = wall - self._start
        prefix = ""
        eta = 0
        if phase in ("tracking", "locating") and duration >= 0.25 and wall - self._last_progress < 2:
            rate = (count - self._baseline) / duration
            if rate > 0:
                unit = "lens_frames" if phase == "tracking" else "probes"
                prefix = f"{rate:.1f} {lf.ui.tr(_UNITS[unit])} · "
                if duration >= 1.5 and total > count:
                    eta = math.ceil((total - count) / rate)
        return prefix + _timing(_clock(int(wall) if wall else -1), eta)
