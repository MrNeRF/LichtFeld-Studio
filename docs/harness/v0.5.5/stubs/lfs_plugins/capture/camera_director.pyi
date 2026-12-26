from __future__ import annotations
import bisect
import math
import os
import tempfile
import time
from datetime import datetime
from _lfs_path_io import Path
import lichtfeld as lf

def fmt_clock(seconds: float, tenths: bool=True) -> str:
    ...

def fmt_bytes(n: int) -> str:
    ...

def fmt_capture_date(iso_text: str) -> str:
    ...

def dataset_to_view(p) -> tuple[float, float, float]:
    ...

def _rgb255(c) -> tuple[int, int, int]:
    ...

def _smooth(x: float) -> float:
    ...

def _interp1d(xs: list[float], ys: list[float], x: float) -> float:
    ...

def _work_root() -> str:
    ...

def _capture_dataset_location(capture_path: str) -> tuple[Path, str]:
    ...

class CameraDirector:

    def __init__(self):
        ...

    @staticmethod
    def _current():
        ...

    def user_moved(self) -> bool:
        ...

    def tween_to(self, eye, target, duration: float=1.6, then_orbit=None) -> None:
        ...

    def start_orbit(self, center, radius: float, elevation_deg: float, azimuth_deg: float, deg_per_s: float) -> None:
        ...

    @staticmethod
    def orbit_pose(center, radius: float, elev: float, az: float):
        ...

    def update(self) -> bool:
        ...

    def _set(self, eye, tgt) -> None:
        ...
