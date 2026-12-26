from __future__ import annotations
import lichtfeld as lf
from .gallery_logging import failure as log_failure
from .gallery_transfer_ui import tr
from .gallery_messages import localize_message
from .ui import RuntimeState

class GalleryTransferOverlay:

    def __init__(self):
        ...

    def reset(self):
        ...

    def bind_model(self, model):
        ...

    def _changed(self, _state):
        ...

    def _refresh(self):
        ...

    def _header(self):
        ...

    def update(self):
        ...

    def show(self):
        ...

    def _action(self, _handle, _event, args):
        ...
