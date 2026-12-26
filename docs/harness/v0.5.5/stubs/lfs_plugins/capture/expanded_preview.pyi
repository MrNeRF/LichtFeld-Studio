import lichtfeld as lf
from ..panels import panel_class
from ..rml_keys import KI_ESCAPE
from ..types import Panel
from . import controller as controller_mod
from . import masks as mk
MODEL = 'capture_preview'

@panel_class('capture_preview')
class CaptureExpandedPreview(Panel):

    def __init__(self):
        ...

    def on_bind_model(self, ctx):
        ...

    def _play_label(self):
        ...

    def _play_icon(self):
        ...

    def on_mount(self, doc):
        ...

    def _key_down(self, event):
        ...

    @staticmethod
    def _close():
        ...

    def panorama(self):
        ...

    def sync(self):
        ...

    def on_visibility_changed(self, visible):
        ...

    def release_surfaces(self):
        ...

    def on_unmount(self, doc):
        ...
