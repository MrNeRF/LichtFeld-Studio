from _lfs_path_io import native_path, open
import os
import threading
from functools import partial
from urllib.parse import parse_qs, quote, urlparse
import lichtfeld as lf
from . import rml_widgets
from .http import urlopen
from .types import Panel
from .panels import panel_class

def _encode_rml_path(path):
    ...

def _extract_video_id(url):
    ...

def _download_thumbnail(video_id, on_done):
    ...

@panel_class('getting_started')
class GettingStartedPanel(Panel):
    SECTIONS = ...

    def __init__(self):
        ...

    def on_bind_model(self, ctx):
        ...

    def _set_section(self, section):
        ...

    def on_mount(self, doc):
        ...

    def on_unmount(self, doc):
        ...

    @staticmethod
    def _on_open_blender(*_):
        ...

    def _on_open_url(self, _handle, event, _args):
        ...

    def _on_thumb_ready(self, video_id, path, generation):
        ...

    def _schedule_thumbnail_update(self, generation):
        ...

    def on_update(self, doc):
        ...
