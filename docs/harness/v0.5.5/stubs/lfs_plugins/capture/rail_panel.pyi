from __future__ import annotations
import html as html_lib
import os
import re
import time
from pathlib import PurePath
from urllib.parse import quote
import lichtfeld as lf
from ..panels import panel_class
from ..rml_keys import KI_DOWN, KI_UP
from ..types import Panel
from . import controller as controller_mod, masks as mk, open_capture
MODEL = 'capture_rail'

def _tr(key: str, default: str) -> str:
    ...

def _preview_src(path: str, thumb: int=128) -> str:
    ...

def _fmt_ba(text: str) -> str:
    ...

@panel_class('capture_rail')
class CaptureRailPanel(Panel):

    def __init__(self):
        ...

    @staticmethod
    def _choose_calibration():
        ...

    @staticmethod
    def _input_color():
        ...

    @classmethod
    def _set_input_color(cls, value):
        ...

    @staticmethod
    def _capture_color_badge(position):
        ...

    @staticmethod
    def _clip_color_control(s, index, element_id):
        ...

    def _set_clip_input_color(self, event, path):
        ...

    def on_bind_model(self, ctx):
        ...

    def on_mount(self, doc):
        ...

    def on_unmount(self, doc):
        ...

    def on_update(self, doc):
        ...

    def _build_clips(self, doc, clips, can_edit: bool, *, list_id='cs-clips', reviewing=False):
        ...

    @staticmethod
    def _build_camera_masks(doc, container, s, locked: bool) -> None:
        ...

    @staticmethod
    def _clear_clip_focus_style(event):
        ...

    def _reorder_clip_with_key(self, event, index):
        ...

    def _start_clip_drag(self, event, index):
        ...

    def _move_clip_drag(self, event):
        ...

    def _preview_clip_drop(self, target):
        ...

    def _end_clip_drag(self, _event):
        ...

    def _drop_clip(self, event):
        ...

    def _toggle_recent(self):
        ...

    def _packed_options_open(self, controller):
        ...

    def _toggle_packed_options(self):
        ...

    def _open_recent(self, path):
        ...

    def _build_shelf(self, doc, rows):
        ...

    @staticmethod
    def _toggle_visuals_drawer():
        ...

    @staticmethod
    def _flow_text() -> str:
        ...

    @staticmethod
    def _dev_name() -> str:
        ...

    @staticmethod
    def _dev_product() -> str:
        ...

    @staticmethod
    def _dev_serial() -> str:
        ...

    @staticmethod
    def _pill_cam() -> str:
        ...

    @staticmethod
    def _pill_calib() -> str:
        ...

    @staticmethod
    def _pill_mount() -> str:
        ...

    @staticmethod
    def _pill_rtk() -> str:
        ...

    @staticmethod
    def _fact_size() -> str:
        ...

    @staticmethod
    def _facts() -> str:
        ...

    @staticmethod
    def _source_note() -> str:
        ...

    @staticmethod
    def _sum1() -> str:
        ...

    @staticmethod
    def _sum2() -> str:
        ...

    @staticmethod
    def _suggestion_text() -> str:
        ...

    @staticmethod
    def _suggestion_hint() -> str:
        ...

    @staticmethod
    def _cov(lens: int) -> str:
        ...

    @staticmethod
    def _engine_text() -> str:
        ...

    @staticmethod
    def _step_value(i: int) -> str:
        ...

    @staticmethod
    def _track_progress() -> str:
        ...

    @staticmethod
    def _slam_msg() -> str:
        ...

    @staticmethod
    def _mask_audit_text() -> str:
        ...

    @staticmethod
    def _sum4() -> str:
        ...

    @classmethod
    def _sum5(cls) -> str:
        ...

    @staticmethod
    def _result_line() -> str:
        ...

    @staticmethod
    def _result_line2() -> str:
        ...

    @staticmethod
    def _result_masks() -> str:
        ...

    @staticmethod
    def _result_range() -> str:
        ...

    @staticmethod
    def _export_fps_text() -> str:
        ...

    @staticmethod
    def _proposal_text() -> str:
        ...

    @staticmethod
    def _export_phase_label(phase: int, total: int) -> str:
        ...

    @staticmethod
    def _format_eta(seconds: float) -> str:
        ...

    @staticmethod
    def _export_phase_fraction(phase: int, completed: int, total: int, *, undistort: bool=False) -> float:
        ...

    @classmethod
    def _handoff_progress_value(cls) -> float:
        ...

    @classmethod
    def _handoff_progress(cls) -> str:
        ...

    @classmethod
    def _handoff_progress_pct(cls) -> str:
        ...

    @classmethod
    def _handoff_text(cls) -> str:
        ...

    @staticmethod
    def _mask_busy_text() -> str:
        ...

    @staticmethod
    def _mask_busy_has_progress() -> bool:
        ...

    @staticmethod
    def _mask_busy_progress() -> str:
        ...

    @staticmethod
    def _timeline_tooltip() -> str:
        ...

    @staticmethod
    def _train_label() -> str:
        ...

    @staticmethod
    def _export_note() -> str:
        ...
