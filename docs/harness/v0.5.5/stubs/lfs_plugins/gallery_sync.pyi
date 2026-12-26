from __future__ import annotations
from typing import Any
from _lfs_path_io import native_path, open
import copy
from contextlib import contextmanager
import hashlib
from http.client import IncompleteRead, RemoteDisconnected
import json
import math
import os
import shutil
import tempfile
import threading
import uuid
import time
import urllib.error
from _lfs_path_io import Path
from .private_directory import mkdir_private
from .portal_account import PortalHTTPError, PortalProtocolError, _locked_sidecar
from .portal_gallery import PortalGalleryClient, GalleryTransferCanceled, GalleryProcessingPaused, GalleryProcessingTimeout, GalleryTransferInvalid, PROCESSING_TIMEOUT, DEFAULT_MAX_FILE_BYTES, disk_preflight, domain_tokens, UNSUPPORTED_PORTAL, _fingerprint
from .portal_retry import transfer_attempts, is_transient
from .portal_security import redact, safe_filename
from .credential_storage import FileBackend
from .project_identity import ProjectPathIdentity
from . import gallery_validation, gallery_preparation
from .gallery_storage import is_storage_error
from .gallery_logging import failure as log_failure, safe_url, safe_text, stage as log_stage
MAX_JOURNAL_BYTES: Any

def shared_fields(scene):
    ...

def exchange_link(scene, commit_uuid=''):
    ...
JOURNAL_RECOVERY_MESSAGE = "LichtFeld Studio couldn't read your saved gallery links and transfers. Your files have been kept. Open the recovery folder for help, then retry."
JOURNAL_CHANGED_MESSAGE = 'Another LichtFeld Studio window updated gallery sync. Refresh to load its changes before continuing.'

def _journal_object(pairs):
    ...

def _journal_number(text):
    ...

def _validate_journal(data):
    ...
COVER_WARNING = 'projects.gallery.warning.cover_failed'

def portal_sentence(exc):
    ...

def friendly_error(exc):
    ...

def file_stamp(path):
    ...

def _project_uuid(path):
    ...

def _require_project(path, project_id):
    ...

class GallerySync:

    def __init__(self, account, root):
        ...

    def _journal_bytes(self):
        ...

    def _reload_journal(self, *, recover_interrupted=False):
        ...

    def _save(self, *, project_checks=()):
        ...

    def _prune_jobs(self):
        ...

    @staticmethod
    def _owns_recovery_path(job):
        ...

    def _journal_digest(self):
        ...

    def _check_journal_ready(self):
        ...

    def identity(self):
        ...

    def _bucket(self):
        ...

    @property
    def busy(self):
        ...

    @property
    def metadata_busy(self):
        ...

    def snapshot(self):
        ...

    def _client(self):
        ...

    def _launch(self, action, *, reload_journal=False, operation=None):
        ...

    def _launch_metadata(self, action):
        ...

    def _report_incomplete_account(self, snap):
        ...

    def refresh(self, *, force=False):
        ...

    def _check_poster_account(self, snap):
        ...

    def _trim_poster_cache(self, limit):
        ...

    def _cache_posters(self, client, scenes, identity):
        ...

    @staticmethod
    def _origin_publication_links(scenes, links, unlinked_projects=()):
        ...

    def queue_prepared_upload(self, staging, metadata, project_id):
        ...

    def queue_upload(self, export_path, metadata, project_id, *, owned_export=False, preparation=None):
        ...

    def _check_handoff(self, job):
        ...

    def download(self, scene, *, destination=None):
        ...

    def _download_destination(self, job):
        ...

    def _job(self, job_id):
        ...

    def resume(self, job_id, *, keep_waiting=False):
        ...

    def link_download(self, job_id, project_id, commit_uuid='', *, project_path=None, local_fields=None):
        ...

    def prepare_local_update(self, job_id, project_id, project_path, expected_stamp):
        ...

    def stage_download(self, job_id, *, for_update=False):
        ...

    def finish_update_download(self, job_id, stage_id):
        ...

    def _retire_update_download(self, job):
        ...

    def environment_path(self, job):
        ...

    def pause(self):
        ...

    def restore_local_backup(self, path, backup, expected_stamp):
        ...

    @contextmanager
    def local_use(self, job_id):
        ...

    def _cleanup_references(self):
        ...

    def _cleanup_paths(self, job, references):
        ...

    @staticmethod
    def _unlink_temporary(path):
        ...

    def clear_finished(self, job_ids):
        ...

    def _retire_export(self, job):
        ...

    def discard(self, job_id):
        ...

    def unlink(self, project_id):
        ...

    def set_local_details(self, project_id, title, description):
        ...

    def edit(self, scene_id, baseline, metadata, *, commit_uuid=None, content_stamp=None, project_id=None, cover_png=None):
        ...

    def remove(self, scene_id, baseline):
        ...

    def fail_local_update(self, job_id, reason):
        ...

    @contextmanager
    def _supersede_failed_local_updates(self, current):
        ...

    def finish_settings_update(self, job_id, commit_uuid, stamp, fields, *, acknowledge=True, preserve_local_content=False):
        ...

    def acknowledge_gallery_text(self, scene, project_id, path, stamp, reviewed_link):
        ...

    def prepare_settings_environment(self, job_id):
        ...

    def prepare_settings_update(self, scene, project_id, path, stamp):
        ...

    def acknowledge_replacement(self, project_id, old_project, scene_id):
        ...

    def remember_replacement(self, handoff):
        ...

    def acknowledge_presentation(self, project_id, scene):
        ...

    def set_cover(self, project_id, scene, png):
        ...

    def find_publications(self, project_id):
        ...

def get_gallery_sync():
    ...

def same_undo_link(current, applied):
    ...
