from typing import Any
import lichtfeld as lf
from .panels import panel_class
from .scrub_fields import ScrubFieldController, ScrubFieldSpec
from .types import Panel
from .ui import RuntimeState, PanelStateBinding, native_value as _native_store_value
SCRUB_FIELD_DEFS: Any
OPERATION_LABEL_KEYS = {'random': 'scene.select_random_cameras', 'every_n': 'scene.select_every_n_cameras', 'distinct': 'scene.select_distinct_cameras', 'cropbox_visibility': 'scene.select_cropbox_cameras', 'blurry': 'scene.select_blurry_cameras'}

@panel_class('camera_selection')
class CameraSelectionPanel(Panel):

    def __init__(self):
        ...

    def on_bind_model(self, ctx):
        ...

    def on_mount(self, doc):
        ...

    def on_update(self, doc):
        ...

    def on_unmount(self, doc):
        ...

    def _dirty(self, *names):
        ...

    def _camera_group_name(self):
        ...

    def _panel_label(self):
        ...

    def _refresh(self):
        ...

    def _set_int(self, attribute, value, minimum, maximum):
        ...

    def _set_every_n_draft(self, value):
        ...

    def _validated_every_n(self):
        ...

    def _get_scrub_value(self, prop):
        ...

    def _set_scrub_value(self, prop, value):
        ...

    def _set_cropbox(self, value):
        ...

    def _scene(self):
        ...

    def _refresh_cropboxes(self):
        ...

    def _task_state(self):
        ...

    def _sync_task_state(self, force=False):
        ...

    def _apply(self, *_):
        ...

    def _cancel(self, *_):
        ...
