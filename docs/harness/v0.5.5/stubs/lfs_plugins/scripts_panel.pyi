from _lfs_path_io import Path
import lichtfeld as lf
from . import rml_widgets
from .types import Panel
from .panels import panel_class
from .ui import RuntimeState

@panel_class('scripts')
class ScriptsPanel(Panel):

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

    def _subscribe_reactive_state(self):
        ...

    def _unsubscribe_reactive_state(self):
        ...

    def _request_reactive_update(self):
        ...

    def _dirty_model(self, *fields):
        ...

    def _get_scripts(self):
        ...

    def _script_signature(self, scripts):
        ...

    def _build_script_records(self, scripts):
        ...

    def _refresh_scripts(self, force=False):
        ...

    def _find_with_attr(self, element, attr, stop=None):
        ...

    def _on_scripts_click(self, event):
        ...

    def _on_scripts_change(self, event):
        ...

    def _reload_script(self, index, script):
        ...

    def _reload_all(self):
        ...

    def _on_reload_all(self, _handle, _event, _args):
        ...

    def _on_clear_all(self, _handle, _event, _args):
        ...
