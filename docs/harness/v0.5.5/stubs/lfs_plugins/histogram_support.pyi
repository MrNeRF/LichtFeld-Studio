from __future__ import annotations
from typing import Any
from dataclasses import dataclass
import lichtfeld as lf
from .ui import RuntimeState

def histogram_tr(key: str, fallback: str) -> str:
    ...

@dataclass(frozen=True)
class HistogramMetric:
    id: str
    label_key: str
    label_fallback: str
    description_key: str
    description_fallback: str

    def label(self) -> str:
        ...

    def description(self) -> str:
        ...
METRICS: Any
METRIC_BY_ID: Any

def histogram_mode_available(context=None) -> bool:
    ...
