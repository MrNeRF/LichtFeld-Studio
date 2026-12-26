from __future__ import annotations
import copy
import math
import lichtfeld as lf
from .gallery_actions import gallery_actions
from .gallery_messages import tr, localize_message
from .gallery_transfer_ui import transfer_phase

def needs_attention(facts):
    ...

def _same_view(a, b):
    ...

def _same_shared_fields(a, b):
    ...

def stored_local_scene(link, details=None):
    ...

def _change_labels(groups):
    ...

def conflict_groups(asset, link, local, remote, *, apply_only=False, saved_stamp='', closed=False, translate=tr):
    ...

def asset_sync_state(project=None, link=None, scene=None, jobs=(), *, checked=False, phase='idle', storage_issue=False, cached_projection=None, established=True, translate=tr):
    ...

def combine_camera_tracks(mine, portal):
    ...
