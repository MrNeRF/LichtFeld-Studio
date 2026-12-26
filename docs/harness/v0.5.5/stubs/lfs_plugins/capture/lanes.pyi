from __future__ import annotations
import bisect
import math
import lichtfeld as lf

def _clamp255(v: float) -> int:
    ...

def _rgb255(c) -> tuple[int, int, int]:
    ...

def _interp1d(xs: list[float], ys: list[float], x: float) -> float:
    ...

def _percentile(values: list[float], pct: float) -> float:
    ...

def timeline_tick_step(duration: float, span_px: float, min_label_px: float=58.0) -> float:
    ...

def visible_range_handles(studio, view):
    ...

class LaneRenderer:

    def __init__(self, palette: dict):
        ...

    def _canvas(self, w: int, h: int) -> bytearray:
        ...

    @staticmethod
    def _x(t: float, duration: float, w: int, t0: float=0.0) -> int:
        ...

    def _excluded_cols(self, studio, w: int, view=None) -> list[int]:
        ...

    def _dim_excluded(self, buf: bytearray, studio, w: int, h: int, amount: float=0.62, view=None) -> None:
        ...

    @staticmethod
    def _set_px(buf: bytearray, w: int, x: int, y: int, rgb: tuple[int, int, int], alpha: float=1.0) -> None:
        ...

    def _fill_rect(self, buf: bytearray, w: int, h: int, x0: int, y0: int, x1: int, y1: int, rgb: tuple[int, int, int], alpha: float=1.0) -> None:
        ...

    def filmstrip(self, studio, w: int, h: int, tiles, lens: int, view=None) -> lf.Tensor:
        ...

    def motion_bytes(self, studio, w: int, h: int, view=None) -> bytearray:
        ...

    def motion(self, studio, w: int, h: int, view=None) -> lf.Tensor:
        ...

    def sharpness(self, studio, w: int, h: int, view=None) -> lf.Tensor:
        ...

    def _mask_lens_columns(self, studio, lens: int, w: int, t0: float, t1: float, entries: list[dict], manual_masked: set[tuple[int, int]], n_view: int) -> list[int]:
        ...

    def _draw_mask_row(self, buf: bytearray, w: int, h: int, ry0: int, ry1: int, cols: list[int], edit_xs: set[int]) -> None:
        ...

    def mask_lane_bytes(self, studio, w: int, h: int, view, cov_entries) -> bytearray:
        ...

    def mask_lane(self, studio, w: int, h: int, view, cov_entries) -> lf.Tensor:
        ...

    def range_bytes(self, studio, w: int, h: int, show_handles: bool=True, view=None) -> bytearray:
        ...

    def range_lane(self, studio, w: int, h: int, show_handles: bool=True, view=None) -> lf.Tensor:
        ...

    def inset_lane(self, studio, w: int, h: int, view) -> lf.Tensor:
        ...

    def slam_lane(self, studio, w: int, h: int) -> lf.Tensor:
        ...

    @staticmethod
    def _grid_xs(duration: float, w: int) -> list[int]:
        ...

    def _match_canvas(self, w: int, h: int, ts: float, duration: float) -> tuple[bytearray, int]:
        ...

    def _draw_line_aa(self, buf: bytearray, w: int, h: int, x0: float, y0: float, x1: float, y1: float, rgb: tuple[int, int, int], alpha: float=1.0) -> None:
        ...

    def _draw_dot(self, buf: bytearray, w: int, h: int, cx: int, cy: int, rgb: tuple[int, int, int], radius: int=2, alpha: float=1.0) -> None:
        ...

    def slam_loops_lane(self, studio, w: int, h: int, dp_scale: float=1.0) -> lf.Tensor:
        ...

    @staticmethod
    def motion_scale_max(studio) -> float:
        ...

    @staticmethod
    def speed_at(studio, ts: float) -> float | None:
        ...

    @classmethod
    def speed_at_and_peak(cls, studio, ts: float) -> tuple[float | None, float]:
        ...

    def slam_motion_lane(self, studio, w: int, h: int, dp_scale: float=1.0) -> lf.Tensor:
        ...

    @staticmethod
    def fit_scale_and_threshold(studio) -> tuple[float, float, str]:
        ...

    @staticmethod
    def fit_threshold_y_px(h: int, ymax: float, thresh: float, dp_scale: float=1.0) -> int:
        ...

    def slam_fit_lane(self, studio, w: int, h: int, dp_scale: float=1.0) -> lf.Tensor:
        ...
