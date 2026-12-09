# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture Timeline lane renderers (pure Python + lf.capture native tensor ops, zero numpy)."""

from __future__ import annotations

import bisect
import math

import lichtfeld as lf


def _clamp255(v: float) -> int:
    iv = int(round(v))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


def _rgb255(c) -> tuple[int, int, int]:
    return (_clamp255(c[0] * 255.0), _clamp255(c[1] * 255.0), _clamp255(c[2] * 255.0))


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
    u = (x - x0) / span
    return ys[idx - 1] + (ys[idx] - ys[idx - 1]) * u


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


def visible_range_handles(studio, view):
    span = studio.review_clip_span()
    if span is not None:
        kept = studio.clip_kept_frames(span)
        if kept is None:
            return ()
        first, stop = kept
        return ("in", studio.frame_times[first]), ("out", studio.frame_times[stop - 1])

    start, end = view
    times = studio.frame_times
    next_frame = bisect.bisect_right(times, end)
    boundary = times[next_frame] if next_frame < len(times) else None

    def belongs_here(timestamp):
        return start <= timestamp and (boundary is None or timestamp < boundary)

    return tuple(
        (name, min(end, timestamp))
        for name, timestamp in (("in", studio.range_in), ("out", studio.range_out))
        if belongs_here(timestamp)
    )


class LaneRenderer:
    """Renders shared-axis timeline lanes into CPU uint8 [H, W, 4] lf.Tensors."""

    def __init__(self, palette: dict):
        p = {k: tuple(float(x) for x in v[:3]) for k, v in palette.items()}
        self.primary = _rgb255(p["primary"])
        self.primary_dim = _rgb255(p["primary_dim"])
        self.warning = _rgb255(p["warning"])
        self.success = _rgb255(p["success"])
        self.error = _rgb255(p["error"])
        self.text = _rgb255(p["text"])
        self.text_dim = _rgb255(p["text_dim"])
        self.border = _rgb255(p["border"])
        self.bg = (20, 22, 26)

    def _canvas(self, w: int, h: int) -> bytearray:
        row = bytes([self.bg[0], self.bg[1], self.bg[2], 255]) * w
        return bytearray(row * h)

    @staticmethod
    def _x(t: float, duration: float, w: int, t0: float = 0.0) -> int:
        v = int((float(t) - t0) / max(1e-6, duration) * w)
        return 0 if v < 0 else (w - 1 if v >= w else v)

    def _excluded_cols(self, studio, w: int, view=None) -> list[int]:
        if studio.stage != 2:
            return [0] * w
        t0, t1 = view if view is not None else (0.0, studio.duration)
        d = max(1e-6, t1 - t0)
        cols = [0] * w
        for x in range(w):
            t = t0 + (x / float(w)) * d
            if t < studio.range_in or t > studio.range_out:
                cols[x] = 1
        for a, b in studio.excluded:
            if b < t0 or a > t1:
                continue
            x0 = self._x(a, d, w, t0)
            x1 = min(w, self._x(b, d, w, t0) + 1)
            if x1 - x0 < 8:
                x0 = max(0, x1 - 8)
            for x in range(x0, x1):
                cols[x] = 1
        return cols

    def _dim_excluded(self, buf: bytearray, studio, w: int, h: int,
                      amount: float = 0.62, view=None) -> None:
        cols = self._excluded_cols(studio, w, view)
        keep = 1.0 - amount
        br, bg, bb = self.bg
        for x, dimmed in enumerate(cols):
            if not dimmed:
                continue
            for y in range(h):
                off = (y * w + x) * 4
                buf[off] = int(buf[off] * keep + br * amount)
                buf[off + 1] = int(buf[off + 1] * keep + bg * amount)
                buf[off + 2] = int(buf[off + 2] * keep + bb * amount)

    @staticmethod
    def _set_px(buf: bytearray, w: int, x: int, y: int, rgb: tuple[int, int, int], alpha: float = 1.0) -> None:
        off = (y * w + x) * 4
        if alpha >= 0.999:
            buf[off] = rgb[0]
            buf[off + 1] = rgb[1]
            buf[off + 2] = rgb[2]
        else:
            inv = 1.0 - alpha
            buf[off] = int(buf[off] * inv + rgb[0] * alpha)
            buf[off + 1] = int(buf[off + 1] * inv + rgb[1] * alpha)
            buf[off + 2] = int(buf[off + 2] * inv + rgb[2] * alpha)

    def _fill_rect(self, buf: bytearray, w: int, h: int,
                   x0: int, y0: int, x1: int, y1: int,
                   rgb: tuple[int, int, int], alpha: float = 1.0) -> None:
        x0 = max(0, min(w, x0))
        x1 = max(0, min(w, x1))
        y0 = max(0, min(h, y0))
        y1 = max(0, min(h, y1))
        if x1 <= x0 or y1 <= y0:
            return
        if alpha >= 0.999:
            chunk = bytes([rgb[0], rgb[1], rgb[2], 255]) * (x1 - x0)
            for y in range(y0, y1):
                off = (y * w + x0) * 4
                buf[off:off + len(chunk)] = chunk
        else:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    self._set_px(buf, w, x, y, rgb, alpha)

    def filmstrip(self, studio, w: int, h: int, tiles, lens: int, view=None) -> lf.Tensor:
        cols = self._excluded_cols(studio, w, view)
        fisheye = lens < len(studio.lenses) and studio.lenses[lens].get("is_fisheye", False)
        return lf.capture.render_filmstrip_lane(
            tiles, int(w), int(h), fisheye,
            [self.bg[0], self.bg[1], self.bg[2]], cols, 0.68,
        )

    def motion_bytes(self, studio, w: int, h: int, view=None) -> bytearray:
        buf = self._canvas(w, h)
        odo = studio.odometry
        if not odo or not odo.get("times_s"):
            return buf
        times = odo["times_s"]
        speeds = odo["speeds_mps"]
        t0, t1 = view if view is not None else (0.0, studio.duration)
        d = max(1e-6, t1 - t0)
        vmax = max(1.6, _percentile(speeds, 98.0) * 1.15)
        for x in range(w):
            t = t0 + ((x + 0.5) / float(w)) * d
            sp = _interp1d(times, speeds, t)
            top = min(1.0, max(0.0, sp / vmax)) * (h - 3)
            y_top = max(0, min(h - 1, int(round(h - 1 - top))))
            for y in range(y_top, h):
                a = 0.55 - 0.37 * (y / float(max(1, h - 1)))
                self._set_px(buf, w, x, y, self.primary, a)
            self._set_px(buf, w, x, y_top, self.primary, 0.95)
        for a, b in odo.get("at_rest_spans", []):
            if b < t0 or a > t1:
                continue
            x0 = self._x(a, d, w, t0)
            x1 = min(w, self._x(b, d, w, t0) + 1)
            self._fill_rect(buf, w, h, x0, 0, x1, h, self.warning, 0.25)
        self._dim_excluded(buf, studio, w, h, 0.50, view)
        return buf

    def motion(self, studio, w: int, h: int, view=None) -> lf.Tensor:
        return lf.capture.tensor_from_bytes(bytes(self.motion_bytes(studio, w, h, view)), [h, w, 4])

    def sharpness(self, studio, w: int, h: int, view=None) -> lf.Tensor:
        buf = self._canvas(w, h)
        s = studio.sharpness
        t0, t1 = view if view is not None else (0.0, studio.duration)
        first = bisect.bisect_left(studio.frame_times, t0)
        end = min(len(s), bisect.bisect_right(studio.frame_times, t1))
        samples = [(studio.frame_times[i], s[i]) for i in range(first, end)
                   if math.isfinite(s[i]) and s[i] >= 0.0]
        if not samples:
            return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])
        values = [value for _, value in samples]
        lo = _percentile(values, 2.0)
        hi = _percentile(values, 98.0)
        soft = _percentile(values, 12.0)
        duration = max(1e-6, t1 - t0)
        def y_at(value):
            fraction = min(1.0, max(0.0, (value - lo) / max(1e-6, hi - lo)))
            return h - 2 - fraction * (h - 3)

        def plot(x, y, color):
            row = int(y)
            weight = y - row
            self._set_px(buf, w, x, row, color, 0.95 * (1.0 - weight))
            if weight:
                self._set_px(buf, w, x, row + 1, color, 0.95 * weight)

        if end == len(s) and math.isfinite(s[end - 1]) and samples[-1][0] < t1:
            # The last measured frame covers the remaining display time.
            samples.append((t1, samples[-1][1]))

        threshold_y = round(y_at(soft))
        start_x = self._x(samples[0][0], duration, w, t0)
        end_x = self._x(samples[-1][0], duration, w, t0)
        for x in range(start_x, end_x + 1):
            if (x // 4) % 2 == 0:
                self._set_px(buf, w, x, threshold_y, self.warning, 0.45)

        previous = None
        for timestamp, value in samples:
            x = self._x(timestamp, duration, w, t0)
            if previous is not None:
                px, pv = previous
                for xx in range(px + 1, x):
                    interpolated = pv + (value - pv) * (xx - px) / (x - px)
                    plot(xx, y_at(interpolated), self.warning if interpolated < soft else self.text_dim)
            plot(x, y_at(value), self.warning if value < soft else self.text_dim)
            previous = (x, value)
        self._dim_excluded(buf, studio, w, h, 0.55, view)
        return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])

    def mask_lane(self, studio, w: int, h: int, view=None) -> lf.Tensor:
        buf = self._canvas(w, h)
        t0, t1 = view if view is not None else (0.0, studio.duration)
        d = max(1e-6, t1 - t0)
        if studio.has_static_paint():
            self._fill_rect(buf, w, h, 0, max(0, h - 4), w, max(0, h - 1), self.warning, 0.55)
        cov_entries = studio.mask_range_coverage_entries()
        if cov_entries:
            bar_w = max(2, int(round(w / max(1, len(studio.frame_times)))) + 1)
            for item in cov_entries:
                t = float(item.get("time_s", 0.0))
                if not t0 <= t <= t1:
                    continue
                found = bool(item.get("found", False))
                score = float(item.get("score", 0.0))
                frac = float(item.get("masked_fraction", 0.0))
                x0 = self._x(t, d, w, t0)
                x1 = min(w, x0 + bar_w)
                if found:
                    bh = max(3, int(round(min(1.0, max(0.25, frac * 4.0)) * (h - 4))))
                    col = self.success if score >= 0.5 else self.warning
                    self._fill_rect(buf, w, h, x0, max(1, h - 2 - bh), x1, max(2, h - 2), col, 1.0)
                else:
                    self._fill_rect(buf, w, h, x0, 2, x1, min(h, 5), self.error, 1.0)
        for (_lens, frame_idx) in studio.per_frame_mask_keys():
            if 0 <= frame_idx < len(studio.frame_times) and t0 <= studio.frame_times[frame_idx] <= t1:
                x = self._x(studio.frame_times[frame_idx], d, w, t0)
                self._fill_rect(buf, w, h, x, 2, min(w, x + 2), max(3, h - 2), self.error, 1.0)
        self._dim_excluded(buf, studio, w, h, 0.55, view)
        return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])

    def range_bytes(self, studio, w: int, h: int, show_handles: bool = True, view=None) -> bytearray:
        buf = self._canvas(w, h)
        t0, t1 = view if view is not None else (0.0, studio.duration)
        d = max(1e-6, t1 - t0)
        x_in = self._x(studio.range_in, d, w, t0)
        x_out = self._x(studio.range_out, d, w, t0)
        y_top = min(h - 1, 3)
        y_bot = max(y_top + 1, h - 3)
        if studio.range_in <= t1 and studio.range_out >= t0:
            self._fill_rect(buf, w, h, x_in, y_top, x_out + 1, y_bot, self.primary, 0.38)
            self._fill_rect(buf, w, h, x_in, y_top, x_out + 1, y_top + 1, self.primary, 1.0)
            self._fill_rect(buf, w, h, x_in, max(0, y_bot - 1), x_out + 1, y_bot, self.primary, 1.0)

        for a, b in studio.excluded:
            if b < t0 or a > t1:
                continue
            x0 = self._x(a, d, w, t0)
            x1 = min(w, self._x(b, d, w, t0) + 1)
            if x1 - x0 < 8:
                x0 = max(0, x1 - 8)
            self._fill_rect(buf, w, h, x0, y_top, x1, y_bot, self.bg, 1.0)
            for y in range(y_top, y_bot):
                for x in range(x0, x1):
                    if ((x + y) % 6) < 2:
                        self._set_px(buf, w, x, y, self.warning, 0.85)

        if (studio.suggestion is not None and not studio.suggestion_accepted and
                studio.suggestion[0] <= t1 and studio.suggestion[1] >= t0):
            a, b = studio.suggestion
            x0 = max(0, self._x(a, d, w, t0) - 2)
            x1 = min(w - 1, self._x(b, d, w, t0) + 2)
            for x in range(x0, x1 + 1):
                if (x // 3) % 2 == 0:
                    self._set_px(buf, w, x, min(h - 1, 1), self.warning, 1.0)
                    self._set_px(buf, w, x, max(0, h - 2), self.warning, 1.0)
            for y in range(h):
                if (y // 3) % 2 == 0:
                    self._set_px(buf, w, x0, y, self.warning, 1.0)
                    self._set_px(buf, w, x1, y, self.warning, 1.0)

        if show_handles and studio.density != "all":
            times = studio.frame_times
            columns = {
                self._x(times[index], d, w, t0)
                for index in studio.kept_indices()
                if 0 <= index < len(times) and t0 <= times[index] <= t1
            }
            for x in columns:
                self._fill_rect(buf, w, x, max(y_top + 1, y_bot - 4), x + 1, y_bot, self.text, 0.8)

        if show_handles:
            mid = h // 2
            for _, timestamp in visible_range_handles(studio, (t0, t1)):
                x = self._x(timestamp, d, w, t0)
                self._fill_rect(buf, w, h, x - 1, 0, x + 2, h, self.text, 1.0)
                self._fill_rect(buf, w, h, x - 3, mid - 3, x + 4, mid + 3, self.text, 1.0)
        clips = getattr(studio, "clips", ()) or ()
        if len(clips) > 1:
            for clip in clips[1:]:
                ct = float(clip.get("start_time", 0.0))
                if t0 < ct < t1:
                    cx = self._x(ct, d, w, t0)
                    self._fill_rect(buf, w, h, cx, 0, min(w, cx + 1), h, self.text_dim, 0.75)
        return buf

    def range_lane(self, studio, w: int, h: int, show_handles: bool = True, view=None) -> lf.Tensor:
        return lf.capture.tensor_from_bytes(bytes(self.range_bytes(studio, w, h, show_handles, view)), [h, w, 4])

    def inset_lane(self, studio, w: int, h: int, view) -> lf.Tensor:
        mh = max(6, int(h * 0.58))
        rh = max(4, h - mh - 2)
        sep_h = max(0, h - mh - rh)
        m_buf = self.motion_bytes(studio, w, mh, view=view)
        r_buf = self.range_bytes(studio, w, rh, show_handles=False, view=view)
        sep = bytes([0, 0, 0, 255]) * (w * sep_h)
        combined = bytes(m_buf) + sep + bytes(r_buf)
        return lf.capture.tensor_from_bytes(combined, [mh + sep_h + rh, w, 4])

    def slam_lane(self, studio, w: int, h: int) -> lf.Tensor:
        buf = self._canvas(w, h)
        if studio.duration <= 0.0:
            return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])
        d = studio.duration
        ts = float(studio.snap.get("timestamp", 0.0) or 0.0) if studio.session is not None else 0.0
        if ts > 0.0:
            x = self._x(ts, d, w)
            self._fill_rect(buf, w, h, 0, 2, x + 1, max(3, h - 2), self.primary_dim, 0.28)
        mid = h // 2
        for t, _kf in studio.kf_marks:
            x = self._x(t, d, w)
            self._fill_rect(buf, w, h, x, mid + 1, x + 1, max(mid + 2, h - 2), self.primary, 1.0)
        for t in sorted(set(round(float(t), 1) for t in studio.loop_marks)):
            x = self._x(t, d, w)
            self._fill_rect(buf, w, h, x, 2, min(w, x + 2), max(3, mid), self.success, 1.0)
        clips = getattr(studio, "clips", ()) or ()
        if len(clips) > 1:
            for clip in clips[1:]:
                ct = float(clip.get("start_time", 0.0))
                if 0.0 < ct < d:
                    cx = self._x(ct, d, w)
                    self._fill_rect(buf, w, h, cx, 0, min(w, cx + 1), h, self.border, 0.85)
        if ts > 0.0 and studio.slam_phase in ("starting", "running"):
            x = self._x(ts, d, w)
            self._fill_rect(buf, w, h, max(0, x - 1), 0, x + 1, h, self.text, 1.0)
        return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])
