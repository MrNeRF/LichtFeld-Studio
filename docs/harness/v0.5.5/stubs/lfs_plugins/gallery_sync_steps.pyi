from __future__ import annotations
from _lfs_path_io import open
import copy
import uuid
import time
from _lfs_path_io import Path
import lichtfeld as lf
from .gallery_sync import file_stamp, friendly_error
from .gallery_view import restore_view
from .portal_gallery import domain_tokens, UNSUPPORTED_PORTAL
from .gallery_logging import failure as log_failure, safe_url, stage as log_stage
from .gallery_messages import tr
from .gallery_preferences import resolve_upload_format
from . import gallery_preparation

class LocalUpdateSteps:

    def __init__(self, service, app, clock, *, project_identity, current_identity, visible_splats, staged_nodes, acquire_native_use, save_project, save_pending, cancel_save, link_saved_download, refresh_model, schedule_poll, apply_update, recover_update, set_undo_pull, message_changed):
        ...

    @property
    def message(self):
        ...

    @property
    def _message(self):
        ...

    @_message.setter
    def _message(self, value):
        ...

    def cancel(self):
        ...

    def discard_preview(self):
        ...

    def begin(self, job, project):
        ...

    def advance(self, job):
        ...

    def prepare_backup(self, job):
        ...

    def recover_failure(self, update, exc):
        ...

    def finish_save(self, job):
        ...

    def apply(self, scene, incoming, job, update):
        ...

class DownloadOpenSteps:

    def __init__(self, service, app, clock, *, acquire_native_use, release_native_use, mark_viewing_copy, link_saved_download, refresh_model, schedule_poll, message_changed):
        ...

    @property
    def message(self):
        ...

    @property
    def _message(self):
        ...

    @_message.setter
    def _message(self, value):
        ...

    def cancel(self):
        ...

    def start(self, job, identity):
        ...

    def advance(self):
        ...

    def start_keep(self, job, identity):
        ...

    def advance_keep(self, job):
        ...

class PublishSteps:

    def __init__(self, service, app, clock, asset_sync_state, *, model_state, project_identity, visible_splats, details, save_project, start_saved, patch_saved_update, pin_publish_preview, cleanup_preparation, refresh_model, schedule_poll, set_operation, operation_title, set_last_canceled, set_upload_format, message_changed):
        ...

    @property
    def message(self):
        ...

    @property
    def _message(self):
        ...

    @_message.setter
    def _message(self, value):
        ...

    def start_closed(self, asset, details, upload_format, *, update, publish_as_new, handoff=None):
        ...

    def start(self, metadata, *, expected_project=None, environment_source=None, upload_format='studio', update=False, save_project=True, expected_commit=None):
        ...

    def start_live(self, metadata, upload_format, *, project_id=None, unlinked=False):
        ...

    def patch_saved_update(self, metadata, project_id, path, *, update, expected_commit=None):
        ...

    def start_saved(self, metadata, project_id, path, identity, environment_source=None, upload_format='studio', *, update=False, expected_commit=None):
        ...

    def owns_export(self, state):
        ...

    def cancel_export(self):
        ...

    def remove_preparation(self, export):
        ...

    def advance(self):
        ...
