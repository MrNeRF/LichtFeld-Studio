from html import escape
from _lfs_path_io import Path
import threading
import lichtfeld as lf
from .localization import safe_format

def _size(value):
    ...

def _error_message(reason):
    ...

class ProjectCleanup:

    def __init__(self, path='', run_closed=None, on_complete=None):
        ...

    def error(self, reason):
        ...

    def start(self):
        ...

    def schedule(self, callback):
        ...

    def current(self):
        ...

    def changed(self):
        ...

    def saved(self):
        ...

    def inspect(self):
        ...

    def review(self, plan, saves):
        ...

    def choose(self, button, *_values):
        ...

    @staticmethod
    def body(message):
        ...

    def cancel(self, *_args):
        ...

    def poll(self):
        ...

def open_project_cleanup(path='', run_closed=None, on_complete=None):
    ...
