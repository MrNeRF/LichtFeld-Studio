import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
import lichtfeld as lf
from lichtfeld_sessions import ensure_numpy, geometry
from lichtfeld_sessions.transport import TERMINAL, discover, resolve_result, validate_result
from .external_training import ExternalTraining, presentation_transform
from .types import Panel

class ExternalTrainingPanel(Panel):
    id = 'lfs.external_training'
    label = 'external_training.title'
    space = ...
    order = 30
    template = 'rmlui/external_training.rml'
    height_mode = ...
    update_policy = 'interval'
    update_interval_ms = 500

    def __init__(self):
        ...

    def on_bind_model(self, ctx):
        ...

    def on_mount(self, doc):
        ...

    def on_unmount(self, doc):
        ...

    def _refresh(self):
        ...

    def on_update(self, doc):
        ...

    def _connect(self):
        ...

    def _disconnect(self):
        ...

    def _can_connect(self):
        ...

    def _remove(self):
        ...

    def _frame(self):
        ...

    def _cameras_shown(self):
        ...

    def _message(self):
        ...

    def _show_cameras(self, value):
        ...

    @staticmethod
    def _frame_label(record):
        ...

    def _progress(self):
        ...

    def _preview(self):
        ...

    def _refresh_saved_result(self):
        ...

    def _saved_result(self):
        ...

    def _can_import_result(self):
        ...

    def _import_result(self):
        ...
