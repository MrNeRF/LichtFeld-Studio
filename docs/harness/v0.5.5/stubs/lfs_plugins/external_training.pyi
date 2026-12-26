import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
import lichtfeld as lf
from lichtfeld_sessions import ensure_numpy, geometry
from lichtfeld_sessions.transport import TERMINAL, SessionClient, read_snapshot, session_liveness, validate_session
from .ui import RuntimeState

def _session_finished(status):
    ...

def presentation_transform(value, np):
    ...

def shutdown():
    ...

class ExternalTraining:
    _active = None

    def __init__(self, record):
        ...

    @property
    def scene(self):
        ...

    def close(self, *, remove=False):
        ...

    def _retire(self):
        ...

    def _is_active(self):
        ...

    def _check_target(self, _value=None):
        ...

    def _submit(self, update, kind, descriptor):
        ...

    def _install(self, update, kind, descriptor):
        ...

    def _failed(self, kind, error, descriptor=None):
        ...

    def _read(self):
        ...
