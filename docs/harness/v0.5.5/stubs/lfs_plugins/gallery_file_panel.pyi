from typing import Any
from copy import deepcopy
from functools import partial
from _lfs_path_io import Path
from .gallery_logging import failure as log_failure
import lichtfeld as lf
from .gallery_messages import localize_message, tr as gallery_tr
from .gallery_preferences import UPLOAD_FORMATS, resolve_upload_format
from .panels import panel_class
from .types import Panel
tr: Any
PHONE_SPLAT_LIMIT = 3000000

def gallery_lod_levels(count):
    ...

def estimate_upload_size(publication, upload_format):
    ...

def open_gallery_file_panel(**review):
    ...

@panel_class('gallery_file')
class GalleryFilePanel(Panel):

    def __init__(self):
        ...

    def poll(self, _context):
        ...

    def apply_chrome(self, _payload):
        ...

    def show(self, *, controller, asset, scene, action, fields, includes='', quota='', warning='', publish_new=False, open_after=False, on_done=None, mode='publish', groups=(), on_submit=None, apply_only=False, expected_project_path=None, unlinked=False, pull_folders=()):
        ...

    def _update_library_input(self):
        ...

    def _changed(self, state):
        ...

    def _dirty(self):
        ...

    def _set(self, name, value):
        ...

    def _is_pull(self):
        ...

    def _browse_pull_folder(self):
        ...

    def _can_submit(self):
        ...

    def _submit_label(self):
        ...

    def _panel_label(self):
        ...

    def _choose(self, args):
        ...

    def _replacement(self, args):
        ...

    def on_bind_model(self, ctx):
        ...

    def _submit(self, *, local_only=False):
        ...

    def _remember_unpublished_details(self, review, details):
        ...

    def _eligibility_reason(self):
        ...

    def _eligibility_facts(self):
        ...

    def _splat_count(self):
        ...

    def _resolved_format(self):
        ...

    def _phone_warning(self):
        ...

    def _format_hint(self):
        ...

    def _prepared_size(self):
        ...

    def _upload_size_label(self):
        ...

    def _estimated_bytes(self):
        ...

    def _estimate(self):
        ...

    def _space_warning(self):
        ...

    def _finish(self, submitted):
        ...

    def _close(self, submitted):
        ...

    def on_mount(self, doc):
        ...

    def on_unmount(self, doc):
        ...
