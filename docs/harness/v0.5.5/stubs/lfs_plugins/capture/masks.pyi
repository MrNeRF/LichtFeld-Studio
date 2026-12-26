from __future__ import annotations
import os
import time
from typing import Any
from _lfs_path_io import Path
import lichtfeld as lf
PREVIEW_PX = 364
ENGINE_CIRCLE_FRAC = 0.455

def _capture_shortcut(action_name: str) -> str:
    ...

def _tooltip_with_shortcut(key: str, action_name: str | None=None) -> str:
    ...

def effective_mask_tool(s) -> str:
    ...

def bind_mask_tools(model, state, *, available=lambda: True) -> None:
    ...

def people_border(s) -> int:
    ...

def track_runs_on_current_clip(s) -> bool:
    ...

def operator_mask_progress(s) -> float:
    ...

def operator_mask_has_progress(s) -> bool:
    ...

def operator_mask_status_text(s) -> str:
    ...

def sam_download_progress(s) -> tuple[bool, float]:
    ...

def sam_live_phase_text(s, *, lens_step: tuple[int, int] | None=None) -> str:
    ...

def sam_tool_status(s) -> str:
    ...

def lens_circle(cx: float, cy: float, width: int, height: int, out_w: int=PREVIEW_PX, out_h: int=PREVIEW_PX) -> lf.Tensor:
    ...

def zero_mask(h: int, w: int) -> lf.Tensor:
    ...

def any_nonzero(mask: lf.Tensor | None) -> bool:
    ...

def overlay_to_masked(overlay: Any, out_h: int, out_w: int) -> lf.Tensor | None:
    ...

def valid_to_masked(valid_mask: Any, out_h: int, out_w: int) -> lf.Tensor | None:
    ...

def paint_buffer_for_frame(mask: lf.Tensor | None, h: int, w: int) -> lf.Tensor:
    ...

def stamp_segment(mask: lf.Tensor, p0: tuple[float, float], p1: tuple[float, float], radius_fraction: float, value: bool, clip_valid: lf.Tensor | None=None) -> None:
    ...

def coverage(h: int, w: int, circle_valid: lf.Tensor | None, occluder_masked: lf.Tensor | None, sam_masked: lf.Tensor | None, paint_masked: lf.Tensor | None=None) -> dict[str, float]:
    ...

def compose_mask_well(frame_rgb: lf.Tensor, circle_valid: lf.Tensor | None, occluder_masked: lf.Tensor | None, sam_masked: lf.Tensor | None, alpha: float, error_rgb: tuple[float, float, float], warning_rgb: tuple[float, float, float], show_overlay: bool=True, points: list[tuple[float, float, bool]]=(), box: tuple[float, float, float, float] | None=None, paint_masked: lf.Tensor | None=None, static_masked: lf.Tensor | None=None) -> lf.Tensor:
    ...

def build_capture_mask_spec(*, enable_lens_circle: bool, enable_rim_occluder: bool, lens_count: int, lens_shapes: list[tuple[int, int]], static_paint: list[lf.Tensor | None], static_erase: list[lf.Tensor | None] | None=None, clip_paint=(), clip_erase=(), frame_add: dict[tuple[int, int], lf.Tensor], frame_erase: dict[tuple[int, int], lf.Tensor], sam_single_masks: dict[tuple[int, int], lf.Tensor], range_jobs: dict[tuple[int, int], Any], rim_occluders: list[lf.Tensor | None] | None=None) -> Any:
    ...

class SamBridge:

    def __init__(self, work_dir: str):
        ...

    @property
    def busy(self) -> bool:
        ...

    def submit(self, lens: int, frame_idx: int, image: str | bytes | lf.Tensor, points: list[tuple[float, float, bool]], box: tuple[float, float, float, float] | None, out_shape: tuple[int, int], *, semantic: dict | None=None) -> int:
        ...

    def poll(self) -> bool:
        ...

    def close(self) -> None:
        ...
