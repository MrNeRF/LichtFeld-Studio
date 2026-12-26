from typing import Any
from _lfs_path_io import Path
import lichtfeld as lf
from math import isclose
from . import rml_widgets as w
from .scrub_fields import ScrubFieldController, ScrubFieldSpec
from .ui import invalidate_panel, RuntimeState, PanelStateBinding
from .panels import panel_class
from .types import Panel
WALK_FIELDS = ('height', 'radius', 'step', 'speed')
SPECS: Any

@panel_class('collision')
class CollisionPanel(Panel):

    def __init__(self):
        ...

    def mount(self, doc):
        ...

    def show(self, export=False):
        ...

    @staticmethod
    def localized_error(message):
        ...

    def set_value(self, prop, value):
        ...

    def commit(self, key, value):
        ...

    def bind(self, model, popup=False):
        ...

    def generation_settings(self):
        ...

    def resolved_size(self):
        ...

    def run(self, action):
        ...

    def export(self, *_):
        ...

    def update(self, doc=None):
        ...

    def on_bind_model(self, ctx):
        ...

    def on_mount(self, doc):
        ...
    on_update = ...

    def on_unmount(self, doc):
        ...
