from __future__ import annotations
from typing import Any
import math
import time
from collections import deque
from functools import partial
from .asset_format import format_size
from .gallery_messages import localize_message, tr as gallery_tr
tr: Any

def transfer_phase(job):
    ...

class TransferEstimate:

    def __init__(self):
        ...

    def sample(self, jobs, stage, *, now=None):
        ...

def transfer_metrics(speed, remaining):
    ...

def processing_detail(job):
    ...

def transfer_bytes_label(job, phase, done, total):
    ...

def _completed_scene_id(job, snapshot):
    ...

def transfer_rows(snapshot, history_limit=30):
    ...
