from _lfs_path_io import Path
import time
import weakref
import lichtfeld as lf
from .asset_format import format_size

class ModelPreferencesSection:

    def __init__(self):
        ...

    def bind(self, model):
        ...

    def sync(self, *, force=False):
        ...

    @staticmethod
    def _error_text(error, code):
        ...

    def _publish(self):
        ...

    def _start(self, model, action):
        ...

    def _action(self, _handle, _event, args):
        ...

    def cancel_pending_confirmation(self):
        ...

    def _cancel(self, *_args):
        ...
