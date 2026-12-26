from __future__ import annotations
import os
import lichtfeld as lf
from . import controller as controller_mod

def _rgba(c, a: float=1.0) -> tuple[float, float, float, float]:
    ...

def _fit_text(ui, text: str, width: float) -> str:
    ...

class CaptureHudOverlay(lf.ui.Panel):
    id = 'lfs.capture_hud'
    label = 'capture.hud_label'
    space = ...
    order = 40

    @classmethod
    def poll(cls, context) -> bool:
        ...

    def draw(self, ui):
        ...

    @staticmethod
    def _timeline_pill_text() -> str:
        ...

    @staticmethod
    def _badge(s) -> str:
        ...

    @staticmethod
    def _lines(s) -> tuple[str, str]:
        ...
