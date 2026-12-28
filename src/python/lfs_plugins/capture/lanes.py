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


def timeline_tick_step(duration: float, span_px: float, min_label_px: float = 58.0) -> float:
    step = 1800.0
    for cand in (1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1800.0):
        if (cand / max(1e-6, duration)) * span_px >= min_label_px:
            step = cand
            break
    return step


def visible_range_handles(studio, view):
    if studio.excluded:
        intervals = studio.range_intervals()
        span = studio.review_clip_span()
        if span is None or intervals != (studio.clip_trim_frames(span),):
            start, end = view
            return tuple(((interval, edge), studio.frame_times[frame])
                         for interval in intervals
                         for edge, frame in (("in", interval[0]), ("out", interval[1] - 1))
                         if start <= studio.frame_times[frame] <= end)
    span = studio.review_clip_span()
    if span is not None:
        kept = studio.clip_trim_frames(span)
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
        if studio.stage not in (2, 3):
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

        def bar_height(value):
            fraction = min(1.0, max(0.08, (value - lo) / max(1e-6, hi - lo)))
            return max(2, round(fraction * (h - 2)))

        if end == len(s) and math.isfinite(s[end - 1]):
            # The last measured frame covers the remaining display time.
            samples[-1] = (t1, samples[-1][1])

        for timestamp, value in samples:
            x = self._x(timestamp, duration, w, t0)
            height = bar_height(value)
            color = self.warning if value < soft else self.text_dim
            self._fill_rect(buf, w, h, x, h - height, x + 1, h, color, 0.9)

        threshold_y = h - bar_height(soft)
        start_x = self._x(samples[0][0], duration, w, t0)
        end_x = self._x(samples[-1][0], duration, w, t0)
        for x in range(start_x, end_x + 1):
            if (x // 4) % 2 == 0:
                self._set_px(buf, w, x, threshold_y, self.warning, 0.45)
        self._dim_excluded(buf, studio, w, h, 0.55, view)
        return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])

    def _mask_lens_columns(
        self,
        studio,
        lens: int,
        w: int,
        t0: float,
        t1: float,
        entries: list[dict],
        manual_masked: set[tuple[int, int]],
        n_view: int,
    ) -> list[int]:
        """Per-column worst-state binning: 0 = unmasked, 1 = masked, 2 = missing mask."""
        d = max(1e-6, t1 - t0)
        has_static = (
            studio.has_static_paint_for_lens(lens)
            if hasattr(studio, "has_static_paint_for_lens")
            else studio.has_static_paint()
        )
        cols = [1] * w if has_static else [0] * w

        if entries:
            step_s = d / max(1, n_view)
            if len(entries) >= 2:
                dts = []
                stride = max(1, len(entries) // 64)
                for i in range(0, len(entries) - 1, stride):
                    dt = float(entries[i + 1].get("time_s", 0.0)) - float(entries[i].get("time_s", 0.0))
                    if dt > 1e-6:
                        dts.append(dt)
                if dts:
                    dts.sort()
                    step_s = max(step_s, dts[len(dts) // 2])
            cell_w = max(1, min(w, int(math.ceil((step_s / d) * w))))
            for item in entries:
                t = float(item.get("time_s", 0.0))
                if not t0 <= t <= t1:
                    continue
                found = bool(item.get("found", False))
                frame_idx = item.get("frame")
                if not found and frame_idx is not None and (lens, int(frame_idx)) in manual_masked:
                    found = True
                state = 1 if found else (0 if item.get("automatic") else 2)
                x0 = self._x(t, d, w, t0)
                x1 = min(w, x0 + cell_w)
                for x in range(x0, x1):
                    if state > cols[x]:
                        cols[x] = state

        times = self._lens_frame_times(studio, lens)
        if manual_masked and times:
            frame_w = max(2, min(w, int(math.ceil(w / max(1, n_view)))))
            for l, frame_idx in manual_masked:
                if l != lens or not (0 <= frame_idx < len(times)):
                    continue
                t = float(times[frame_idx])
                if not t0 <= t <= t1:
                    continue
                x0 = self._x(t, d, w, t0)
                x1 = min(w, x0 + frame_w)
                for x in range(x0, x1):
                    if cols[x] == 0:
                        cols[x] = 1
        return cols

    @staticmethod
    def _lens_frame_times(studio, lens: int):
        src = getattr(studio, "source", None)
        ft_fn = getattr(src, "frame_times", None) if src is not None else None
        if callable(ft_fn):
            try:
                lt = ft_fn(lens)
                if lt is not None:
                    return lt
            except Exception:
                pass
        return getattr(studio, "frame_times", ()) or ()

    def _draw_mask_row(
        self,
        buf: bytearray,
        w: int,
        h: int,
        ry0: int,
        ry1: int,
        cols: list[int],
        edit_xs: set[int],
    ) -> None:
        rh = ry1 - ry0
        if rh <= 0:
            return
        pad = max(2, rh // 4) if rh >= 8 else max(0, (rh - 2) // 2)
        gy0 = ry0 + pad
        gy1 = max(gy0 + 2, ry1 - pad)
        rpad = max(1, pad - 2) if rh >= 8 else 0
        my0 = ry0 + rpad
        my1 = max(my0 + 3, ry1 - rpad) if rh >= 4 else ry1

        # 1. Calm green bar where frames have a mask.
        x = 0
        while x < w:
            if cols[x] != 1:
                x += 1
                continue
            x0 = x
            while x < w and cols[x] == 1:
                x += 1
            self._fill_rect(buf, w, h, x0, gy0, x, gy1, self.success, 0.58)

        # 2. Taller high-contrast red breaks for missing masks (min 2px wide so single-frame gaps stay visible).
        x = 0
        while x < w:
            if cols[x] != 2:
                x += 1
                continue
            x0 = x
            while x < w and cols[x] == 2:
                x += 1
            rx0, rx1 = x0, x
            if rx1 - rx0 < 2:
                rx1 = min(w, rx0 + 2)
                if rx1 - rx0 < 2:
                    rx0 = max(0, rx1 - 2)
            self._fill_rect(buf, w, h, rx0, my0, rx1, my1, self.error, 1.0)

        # 3. Crisp white ticks with 1px dark halo for manual edits and SAM seeds.
        tick_w = 2 if w >= 240 else 1
        for ex in sorted(edit_xs):
            self._fill_rect(buf, w, h, max(0, ex - 1), my0, min(w, ex + tick_w + 1), my1, self.bg, 0.92)
            self._fill_rect(buf, w, h, ex, my0, min(w, ex + tick_w), my1, self.text, 0.96)

    def mask_lane_bytes(self, studio, w: int, h: int, view, cov_entries) -> bytearray:
        buf = self._canvas(w, h)
        t0, t1 = view if view is not None else (0.0, studio.duration)
        d = max(1e-6, t1 - t0)
        if isinstance(cov_entries, dict):
            cov_by_lens = cov_entries
        elif cov_entries:
            cov_by_lens = {0: cov_entries}
        else:
            cov_by_lens = {}

        lens_count = min(2, max(1, int(getattr(studio, "lens_count", 1) or 1)))
        times = getattr(studio, "frame_times", ()) or ()
        if times:
            n_view = max(1, bisect.bisect_right(times, t1) - bisect.bisect_left(times, t0))
        else:
            n_view = max(1, max((len(v) for v in cov_by_lens.values()), default=1))

        manual_masked = studio.per_frame_masked_keys() if hasattr(studio, "per_frame_masked_keys") else set()
        manual_edits = studio.per_frame_mask_keys() if hasattr(studio, "per_frame_mask_keys") else set()

        lens_cols = [
            self._mask_lens_columns(studio, lens, w, t0, t1, cov_by_lens.get(lens, ()), manual_masked, n_view)
            for lens in range(lens_count)
        ]
        lens_times_by_lens = [self._lens_frame_times(studio, lens) for lens in range(lens_count)]
        edit_xs_by_lens: list[set[int]] = [set() for _ in range(lens_count)]
        for lens, frame_idx in manual_edits:
            if 0 <= lens < lens_count:
                lt = lens_times_by_lens[lens]
                if 0 <= frame_idx < len(lt):
                    t = float(lt[frame_idx])
                    if t0 <= t <= t1:
                        edit_xs_by_lens[lens].add(self._x(t, d, w, t0))

        if lens_count == 2 and h >= 24:
            mid = h // 2
            self._fill_rect(buf, w, h, 0, mid, w, mid + 1, self.border, 0.35)
            self._draw_mask_row(buf, w, h, 0, mid, lens_cols[0], edit_xs_by_lens[0])
            self._draw_mask_row(buf, w, h, mid + 1, h, lens_cols[1], edit_xs_by_lens[1])
        else:
            merged_cols = [max(c[x] for c in lens_cols) for x in range(w)]
            merged_edits = set().union(*edit_xs_by_lens) if edit_xs_by_lens else set()
            self._draw_mask_row(buf, w, h, 0, h, merged_cols, merged_edits)

        self._dim_excluded(buf, studio, w, h, 0.55, view)
        return buf

    def mask_lane(self, studio, w: int, h: int, view, cov_entries) -> lf.Tensor:
        return lf.capture.tensor_from_bytes(bytes(self.mask_lane_bytes(studio, w, h, view, cov_entries)), [h, w, 4])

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

        if show_handles and studio.active_density != "all":
            times = studio.frame_times
            columns = {
                self._x(times[index], d, w, t0)
                for index in studio.kept_indices()
                if 0 <= index < len(times) and t0 <= times[index] <= t1
            }
            for x in columns:
                self._fill_rect(buf, w, h, x, max(y_top + 1, y_bot - 4), x + 1, y_bot, self.text, 0.8)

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
        ts, raw_dur = self._slam_clock(studio)
        if raw_dur <= 0.0:
            return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])
        d = raw_dur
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

    # ------------------------------------------------------------------ Variant B Match-Mode Hero Lanes
    @staticmethod
    def _grid_xs(duration: float, w: int) -> list[int]:
        if duration <= 0.0 or w < 40:
            return []
        step = timeline_tick_step(duration, float(w), 72.0)
        xs = []
        t = step
        while t < duration - 0.1 * step:
            x = int(round((t / duration) * w))
            if 1 <= x < w - 1:
                xs.append(x)
            t += step
        return xs

    def _match_canvas(self, w: int, h: int, ts: float, duration: float) -> tuple[bytearray, int]:
        bg = (16, 18, 23)
        wash = (21, 24, 30)
        grid = (30, 35, 44)
        base = (40, 46, 58)
        x_now = self._x(ts, duration, w) if (ts > 0.0 and duration > 0.0) else 0
        row_arr = bytearray(bytes([bg[0], bg[1], bg[2], 255]) * w)
        if x_now > 0:
            row_arr[: x_now * 4] = bytes([wash[0], wash[1], wash[2], 255]) * x_now
        for gx in self._grid_xs(duration, w):
            off = gx * 4
            row_arr[off : off + 3] = bytes(grid)
        row_bytes = bytes(row_arr)
        buf = bytearray(row_bytes * h)
        if h >= 1:
            base_row = bytes([base[0], base[1], base[2], 255]) * w
            buf[(h - 1) * w * 4 : h * w * 4] = base_row
        return buf, x_now

    def _draw_line_aa(self, buf: bytearray, w: int, h: int,
                      x0: float, y0: float, x1: float, y1: float,
                      rgb: tuple[int, int, int], alpha: float = 1.0) -> None:
        dx = x1 - x0
        dy = y1 - y0
        steep = abs(dy) > abs(dx)
        if steep:
            x0, y0 = y0, x0
            x1, y1 = y1, x1
            dx, dy = dy, dx
        if x0 > x1:
            x0, x1 = x1, x0
            y0, y1 = y1, y0
            dx, dy = -dx, -dy
        grad = dy / dx if abs(dx) > 1e-4 else 0.0
        xs = max(0, int(math.floor(x0)))
        xe = min((h if steep else w) - 1, int(math.ceil(x1)))
        y = y0 + grad * (xs - x0)
        for x in range(xs, xe + 1):
            iy = int(math.floor(y))
            frac = y - iy
            if steep:
                if 0 <= iy < w and 0 <= x < h:
                    self._set_px(buf, w, iy, x, rgb, alpha * (1.0 - frac))
                if 0 <= iy + 1 < w and 0 <= x < h:
                    self._set_px(buf, w, iy + 1, x, rgb, alpha * frac)
            else:
                if 0 <= x < w and 0 <= iy < h:
                    self._set_px(buf, w, x, iy, rgb, alpha * (1.0 - frac))
                if 0 <= x < w and 0 <= iy + 1 < h:
                    self._set_px(buf, w, x, iy + 1, rgb, alpha * frac)
            y += grad

    def _draw_dot(self, buf: bytearray, w: int, h: int, cx: int, cy: int,
                  rgb: tuple[int, int, int], radius: int = 2, alpha: float = 1.0) -> None:
        r2 = radius * radius + 1
        for dy in range(-radius, radius + 1):
            yy = cy + dy
            if yy < 0 or yy >= h:
                continue
            for dx in range(-radius, radius + 1):
                xx = cx + dx
                if 0 <= xx < w and dx * dx + dy * dy <= r2:
                    self._set_px(buf, w, xx, yy, rgb, alpha)

    @staticmethod
    def _slam_clock(studio) -> tuple[float, float]:
        clock_fn = getattr(studio, "slam_timeline_clock", None)
        if callable(clock_fn):
            try:
                ts, dur = clock_fn()
                return float(ts or 0.0), float(dur or 0.0)
            except Exception:
                pass
        ts = float(studio.snap.get("timestamp", 0.0) or 0.0) if studio.session is not None else 0.0
        return ts, float(studio.duration or 0.0)

    def slam_loops_lane(self, studio, w: int, h: int, dp_scale: float = 1.0) -> lf.Tensor:
        ts, raw_dur = self._slam_clock(studio)
        d = max(1e-6, raw_dur)
        native = getattr(getattr(lf, "capture", None), "render_slam_loops_lane", None)
        if callable(native):
            kf_times = [float(t) for t, _kf in getattr(studio, "kf_marks", ())]
            arcs = [(float(a), float(b)) for a, b in (getattr(studio, "loop_arcs", ()) or ())]
            marks = sorted(set(round(float(t), 1) for t in (getattr(studio, "loop_marks", ()) or ())))
            return native(int(w), int(h), raw_dur, ts, kf_times, arcs, marks, float(dp_scale))
        buf, x_now = self._match_canvas(w, h, ts, d)
        if raw_dur <= 0.0 or h < 12:
            return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])

        rail_h = min(8, max(4, h // 9))
        rail_y1 = h - 1
        rail_y0 = max(1, rail_y1 - rail_h)
        kf_col = (86, 96, 114)
        kf_dim = (56, 63, 76)

        # Subtle KF rail background up to playhead + individual KF density ticks.
        if x_now > 0:
            self._fill_rect(buf, w, h, 0, rail_y0 + 1, x_now, rail_y1, kf_dim, 0.35)
        slot_counts: dict[int, int] = {}
        for t_kf, _kf in getattr(studio, "kf_marks", ()):
            sx = (self._x(t_kf, d, w) // 3) * 3
            slot_counts[sx] = slot_counts.get(sx, 0) + 1
        for sx, cnt in slot_counts.items():
            bh = min(rail_h, max(3, int(round(rail_h * min(1.0, 0.55 + 0.15 * cnt)))))
            self._fill_rect(buf, w, h, sx, rail_y1 - bh, min(w, sx + 2), rail_y1, kf_col, 0.92)

        # Verified loop closure half-ellipse arcs sitting directly on the KF rail.
        arcs = list(getattr(studio, "loop_arcs", ()) or ())
        if not arcs and getattr(studio, "loop_marks", ()):
            # Graceful fallback when only scalar loop timestamps exist.
            for t_lp in sorted(set(round(float(t), 1) for t in studio.loop_marks)):
                x = self._x(t_lp, d, w)
                self._draw_dot(buf, w, h, x, rail_y0, (52, 211, 153), 2, 0.95)
        else:
            emerald = (52, 211, 153)
            emerald_hi = (78, 236, 178)
            arc_top_pad = 5
            max_ry = max(8.0, float(rail_y0 - arc_top_pad))
            n_arcs = len(arcs)
            # Cap drawn arcs if hundreds exist (keep spatially distinct + newest 8 always drawn).
            if n_arcs > 64:
                step_i = max(1, (n_arcs - 8) // 56)
                drawn = [(i, arcs[i]) for i in range(0, n_arcs - 8, step_i)]
                drawn.extend((i, arcs[i]) for i in range(max(0, n_arcs - 8), n_arcs))
            else:
                drawn = list(enumerate(arcs))
            for idx, (t_a, t_b) in drawn:
                x0 = float(self._x(min(t_a, t_b), d, w))
                x1 = float(self._x(max(t_a, t_b), d, w))
                span = x1 - x0
                if span < 3.0:
                    self._draw_dot(buf, w, h, int(round(x1)), rail_y0, emerald, 2, 0.85)
                    continue
                cx = 0.5 * (x0 + x1)
                rx = 0.5 * span
                ry = max(8.0, min(max_ry, math.sqrt(span / max(1.0, float(w))) * max_ry * 1.18))
                is_newest = idx >= n_arcs - 2
                col = emerald_hi if is_newest else emerald
                alpha = 0.94 if is_newest else 0.56
                segs = max(14, min(48, int(span / 8.0) + 12))
                px_prev, py_prev = x0, float(rail_y0)
                for s_i in range(1, segs + 1):
                    ang = math.pi * (1.0 - float(s_i) / float(segs))
                    px = cx + rx * math.cos(ang)
                    py = float(rail_y0) - ry * math.sin(ang)
                    self._draw_line_aa(buf, w, h, px_prev, py_prev, px, py, col, alpha)
                    if is_newest:
                        self._draw_line_aa(buf, w, h, px_prev, py_prev - 0.8, px, py - 0.8, col, alpha * 0.55)
                    px_prev, py_prev = px, py
                self._draw_dot(buf, w, h, int(round(x0)), rail_y0, col, 2 if is_newest else 1, 0.95 if is_newest else 0.78)
                self._draw_dot(buf, w, h, int(round(x1)), rail_y0, col, 2 if is_newest else 1, 0.95 if is_newest else 0.78)
        return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])

    @staticmethod
    def motion_scale_max(studio) -> float:
        odo = getattr(studio, "odometry", None)
        speeds = odo.get("speeds_mps") if odo else None
        if not speeds:
            return 2.0
        p98 = _percentile(speeds, 98.0)
        return max(2.0, math.ceil(p98 * 1.15 * 2.0) / 2.0)

    @staticmethod
    def speed_at(studio, ts: float) -> float | None:
        odo = studio.odometry
        if not odo or not odo.get("times_s") or not odo.get("speeds_mps"):
            return None
        return float(_interp1d(odo["times_s"], odo["speeds_mps"], ts))

    @classmethod
    def speed_at_and_peak(cls, studio, ts: float) -> tuple[float | None, float]:
        cur = cls.speed_at(studio, ts)
        if cur is None:
            return None, 0.0
        odo = studio.odometry
        times = odo["times_s"]
        speeds = odo["speeds_mps"]
        if ts > 0.0:
            end_i = min(len(speeds), max(1, bisect.bisect_right(times, ts)))
            peak = max(speeds[:end_i])
        else:
            peak = max(speeds)
        return float(cur), float(peak)

    def slam_motion_lane(self, studio, w: int, h: int, dp_scale: float = 1.0) -> lf.Tensor:
        ts, raw_dur = self._slam_clock(studio)
        d = max(1e-6, raw_dur)
        odo = getattr(studio, "odometry", None)
        vmax = self.motion_scale_max(studio)
        native = getattr(getattr(lf, "capture", None), "render_slam_motion_lane", None)
        if callable(native):
            times = [float(t) for t in (odo.get("times_s") if odo else ())]
            speeds = [float(v) for v in (odo.get("speeds_mps") if odo else ())]
            rests = [(float(a), float(b)) for a, b in (odo.get("at_rest_spans", ()) if odo else ())]
            return native(int(w), int(h), raw_dur, ts, times, speeds, rests, float(vmax), float(dp_scale))
        buf, x_now = self._match_canvas(w, h, ts, d)
        if not odo or not odo.get("times_s") or raw_dur <= 0.0 or h < 8:
            return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])

        times = odo["times_s"]
        speeds = odo["speeds_mps"]
        blue = (74, 143, 247)
        rest_col = (91, 100, 114)

        # Quiet 3 px baseline rest bars up to playhead.
        for a, b in odo.get("at_rest_spans", []):
            if a > ts and ts > 0.0:
                continue
            xa = self._x(a, d, w)
            xb = min(x_now if ts > 0.0 else w, self._x(b, d, w) + 1)
            if xb > xa:
                self._fill_rect(buf, w, h, xa, max(0, h - 4), xb, h - 1, rest_col, 0.85)

        draw_w = min(w, max(1, x_now + 1)) if ts > 0.0 else 0
        if draw_w >= 2:
            top_pad = 6
            usable_h = max(4.0, float(h - 2 - top_pad))
            prev_y = None
            for x in range(draw_w):
                t = ((x + 0.5) / float(w)) * d
                sp = _interp1d(times, speeds, t)
                frac = min(1.0, max(0.0, sp / vmax))
                yf = float(h - 2) - frac * usable_h
                y_i = max(top_pad, min(h - 2, int(round(yf))))
                # Soft gradient fill under the blue speed curve (capped to 28px band for speed).
                fill_end = min(h - 1, y_i + 28)
                span_f = max(1, fill_end - y_i)
                for y in range(y_i, fill_end):
                    a = 0.22 * (1.0 - float(y - y_i) / float(span_f))
                    self._set_px(buf, w, x, y, blue, a)
                if prev_y is not None:
                    self._draw_line_aa(buf, w, h, float(x - 1), prev_y, float(x), yf, blue, 0.96)
                prev_y = yf
        return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])

    @staticmethod
    def fit_scale_and_threshold(studio) -> tuple[float, float, str]:
        unit = getattr(studio, "fit_unit", "cm") or "cm"
        if unit == "cm":
            return 20.0, 15.0, "cm"
        return 4.0, 2.0, "px"

    @staticmethod
    def fit_threshold_y_px(h: int, ymax: float, thresh: float, dp_scale: float = 1.0) -> int:
        dp = max(0.75, min(3.0, float(dp_scale)))
        top_pad = max(6, int(round(7.0 * dp)))
        bot_pad = max(3, int(round(4.0 * dp)))
        y_base = float(h - bot_pad)
        usable_h = max(4.0, y_base - float(top_pad))
        frac = max(0.0, min(1.0, float(thresh) / max(1e-3, float(ymax))))
        return max(top_pad, min(max(top_pad, h - 2), int(round(y_base - frac * usable_h))))

    def slam_fit_lane(self, studio, w: int, h: int, dp_scale: float = 1.0) -> lf.Tensor:
        ts, raw_dur = self._slam_clock(studio)
        d = max(1e-6, raw_dur)
        ymax, thresh, _unit = self.fit_scale_and_threshold(studio)
        native = getattr(getattr(lf, "capture", None), "render_slam_fit_lane", None)
        if callable(native):
            trace = getattr(studio, "fit_trace", ()) or ()
            xs_tr = [float(pt[0]) for pt in trace]
            ys_tr = [float(pt[1]) for pt in trace]
            return native(int(w), int(h), raw_dur, ts, xs_tr, ys_tr, float(ymax), float(thresh), float(dp_scale))
        buf, x_now = self._match_canvas(w, h, ts, d)
        if raw_dur <= 0.0 or h < 8:
            return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])

        top_pad = max(6, int(round(7.0 * max(0.75, min(3.0, float(dp_scale))))))
        bot_pad = max(3, int(round(4.0 * max(0.75, min(3.0, float(dp_scale))))))
        usable_h = max(4.0, float(h - bot_pad - top_pad))
        y_thresh = self.fit_threshold_y_px(h, ymax, thresh, dp_scale)
        amber = (232, 168, 74)
        slate = (196, 203, 214)

        # Dashed amber threshold across full width.
        for x in range(w):
            if (x // 5) % 2 == 0:
                self._set_px(buf, w, x, y_thresh, amber, 0.45)

        trace = getattr(studio, "fit_trace", ()) or ()
        if len(trace) >= 2:
            xs_tr = [pt[0] for pt in trace]
            ys_tr = [pt[1] for pt in trace]
            t_max = min(ts if ts > 0.0 else d, xs_tr[-1])
            x_start = self._x(xs_tr[0], d, w)
            x_end = min(w - 1, self._x(t_max, d, w))
            prev_y = None
            for x in range(x_start, x_end + 1):
                t = ((x + 0.5) / float(w)) * d
                val = _interp1d(xs_tr, ys_tr, t)
                frac = min(1.0, max(0.0, val / ymax))
                yf = float(h - 2) - frac * usable_h
                above = val > thresh
                if above:
                    y_top = max(top_pad, int(math.floor(yf)))
                    if y_top < y_thresh:
                        for y in range(y_top, y_thresh):
                            self._set_px(buf, w, x, y, amber, 0.16)
                if prev_y is not None:
                    col = amber if above else slate
                    self._draw_line_aa(buf, w, h, float(x - 1), prev_y, float(x), yf, col, 0.96 if above else 0.88)
                prev_y = yf
        return lf.capture.tensor_from_bytes(bytes(buf), [h, w, 4])
