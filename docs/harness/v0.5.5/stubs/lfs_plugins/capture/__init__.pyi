from __future__ import annotations
from collections.abc import Sequence
from . import preferences as preferences
__all__ = ['CaptureHudOverlay', 'CaptureRailPanel', 'CaptureTimelinePanel', 'get_controller', 'open_capture', 'open_for_extraction', 'pick_capture_paths', 'preferences', 'reset_for_new_project', 'use_legacy_windows']

def __getattr__(name: str):
    ...

def get_controller():
    ...

def use_legacy_windows() -> bool:
    ...

def open_capture(path: str | Sequence[str]='', auto_start: bool=False, output_path: str='', initial_stage: int=1, calibration_path: str='', mask_paths: Sequence[str]=(), *, append_videos: bool=False) -> bool:
    ...

def pick_capture_paths() -> list[str]:
    ...

def open_for_extraction(path: str | Sequence[str]='') -> bool:
    ...

def reset_for_new_project() -> None:
    ...
