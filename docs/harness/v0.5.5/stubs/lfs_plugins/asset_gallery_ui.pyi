from __future__ import annotations
from typing import Any
import time
import copy
import threading
from .gallery_logging import failure as log_failure
from _lfs_path_io import Path
import lichtfeld as lf
from .gallery_messages import tr, localize_message
from .gallery_controller import asset_sync_state, get_gallery_controller
from .gallery_transfer_ui import processing_detail, transfer_bytes_label
from .gallery_sync_facts import needs_attention
from .gallery_actions import gallery_actions, gallery_quota
from .asset_index import display_name, last_known_gallery_label, previous_scene_for, resolve_default_asset_directory
from .portal_connection_ui import connection_action, connection_state
SCOPE_PUBLISHED = '__gallery__'
SCOPE_ATTENTION = '__gallery_attention__'
GALLERY_DRAG_PAYLOAD_TYPE = 'application/x-lichtfeld-gallery-scene'
GALLERY_SCOPES: Any

def relative_time(timestamp, *, now=None):
    ...

class GalleryAssetMixin:

    def _init_gallery(self):
        ...

    def _portal_account_snapshot(self):
        ...

    def _portal_connection_state(self):
        ...

    def _controller(self):
        ...

    def _subscribe_gallery(self):
        ...

    def _gallery_changed(self, snapshot):
        ...

    def _has_gallery_link(self):
        ...

    @staticmethod
    def _gallery_project_id(asset):
        ...

    def _gallery_scene(self, asset):
        ...

    def _gallery_facts(self, asset):
        ...

    def _asset_with_poster(self, asset):
        ...

    def _gallery_remote_assets(self):
        ...

    def _all_display_assets(self):
        ...

    def _gallery_rows(self, attention=False):
        ...

    def _gallery_badge(self, asset):
        ...

    def select_gallery_scope(self):
        ...

    def focus_gallery(self, path=None):
        ...

    def _gallery_verb_enabled(self, asset, verb):
        ...

    def _gallery_counts(self):
        ...

    def _gallery_checked_label(self):
        ...

    def _gallery_check_label(self):
        ...

    def _resume_gallery_action(self, identifier, action):
        ...

    def _gallery_connection_ready(self):
        ...

    def _gallery_notice_text(self):
        ...

    def _selected_gallery_badge_value(self, name):
        ...

    def _bind_gallery_model(self, model):
        ...

    def _transfer_command(self, action, args=()):
        ...

    def _restart_failed_upload(self, asset, job):
        ...

    def _gallery_context_items(self, asset):
        ...

    def _gallery_command(self, action, args=()):
        ...

    def _gallery_drag_payload(self, asset):
        ...

    def gallery_viewport_drop(self, payload):
        ...

    def _gallery_drop_asset(self, identifier, folder, identity):
        ...

    def _gallery_quota(self):
        ...

    def _gallery_quota_warning(self):
        ...

    def _gallery_update_candidates(self):
        ...

    def _show_gallery_toast(self, text, **actions):
        ...

    def _dismiss_gallery_toast(self):
        ...

    def _gallery_completions(self, previous, snapshot):
        ...

    def _confirm_gallery(self, key, continuation):
        ...

    def _set_gallery_undo(self, action, *, kind):
        ...

    def _dismiss_gallery_undo(self):
        ...

    def _gallery_details(self, asset=None):
        ...

    def _open_replacement_review(self, asset):
        ...

    def _gallery_review_includes(self, *, publish_new=False):
        ...

    def _gallery_published_summary(self):
        ...

    def _selected_gallery_action(self):
        ...

    def _begin_gallery_publish(self, asset, action):
        ...

    def _publish_as_new(self, asset):
        ...

    def _open_gallery_review(self, asset, action, *, open_after=False, publish_new=False):
        ...

    def _pull_gallery_asset(self, asset, *, open_after=False):
        ...
