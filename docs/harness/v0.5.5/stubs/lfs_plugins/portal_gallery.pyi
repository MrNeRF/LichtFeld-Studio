from __future__ import annotations
from typing import Any
from _lfs_path_io import native_path
import hashlib
from http.client import IncompleteRead, RemoteDisconnected
import json
import os
import shutil
import time
import re
import urllib.error
import threading
import urllib.parse
import urllib.request
import uuid
from _lfs_path_io import Path
from .gallery_storage import GalleryStorageError, gallery_quota, storage_requirement, is_storage_error
from .private_directory import mkdir_private
from .http import urlopen
from .portal_retry import retry_call
from .portal_account import _default_client_version
from .portal_account import PortalHTTPError, PortalProtocolError
from .gallery_logging import failure as log_failure, safe_text, safe_url, stage as log_stage
API = '/api/gallery/v1'
UNSUPPORTED_PORTAL = 'This portal version does not support gallery sync'
GALLERY_JSON_MAX_BYTES: Any
GALLERY_CAMERA_PATH_MAX_KEYFRAMES = 4096
GALLERY_COVER_IMAGE_MAX_BYTES: Any

def gallery_cover_json_max_bytes():
    ...
GALLERY_COVER_JSON_MAX_BYTES: Any

def _camera_frames(body):
    ...

def _reject_oversized_gallery_json(body):
    ...

class GalleryTransferCanceled(RuntimeError):
    ...

class GalleryProcessingPaused(GalleryTransferCanceled):
    ...

class GalleryProcessingTimeout(ValueError):
    ...
PROCESSING_TIMEOUT: Any
DEFAULT_MAX_FILE_BYTES: Any

class GalleryTransferInvalid(PortalProtocolError, ValueError):
    ...

def disk_preflight(allocations):
    ...

def validate_download(path, extension, cancel=None):
    ...

def _validate_download(path, extension, cancel=None):
    ...

def _identifier(value):
    ...

def _fingerprint(path, cancel=None):
    ...

def domain_tokens(scene):
    ...

class PortalGalleryClient:

    def __init__(self, account, *, expected_session=None, revision_domains=None):
        ...

    def _request(self, method, path, body=None):
        ...

    def _response(self, path, *, etag=None, max_bytes=4 * 1024 * 1024):
        ...

    @staticmethod
    def _etag(headers):
        ...

    def thumbnail(self, scene_id, *, etag=None, size=256):
        ...

    def guards(self, baseline, domains):
        ...

    def list_scenes(self, etag=None, *, owner_wide=False, origin_project_uuid=None):
        ...

    def changes_since(self, since):
        ...

    def share_link_details(self, scene_id):
        ...

    def share_link(self, scene_id):
        ...

    def _list_pages(self, etag, origin_project_uuid=None):
        ...

    def scene(self, scene_id):
        ...

    def set_cover(self, scene_id, scene, image, mime_type='image/png'):
        ...

    def update(self, scene_id, baseline, **metadata):
        ...

    def delete(self, scene_id, baseline):
        ...

    def cancel_upload(self, upload_id):
        ...

    def _storage_url(self, url):
        ...

    def download(self, scene_id, destination, *, on_progress=lambda completed, total: None, cancel=None, checkpoint=None, on_checkpoint=lambda value: None, on_message=lambda message: None, final_destination=None, on_processing=lambda state: None, reuse_completed=False):
        ...

    def _recheck_download_scene(self, scene_id, scene):
        ...

    def _download_representation(self, scene_id, choice, destination, cancel, checkpoint, on_checkpoint, on_progress, on_message, final_destination, destination_identity, *, reuse_completed=False):
        ...

    def _await_processing(self, upload, upload_id, size, cancel, on_processing):
        ...

    def _await_processing_checked(self, upload, upload_id, size, cancel, on_processing):
        ...

    def upload(self, path, metadata, *, checkpoint=None, on_checkpoint=lambda value: None, on_progress=lambda completed, total: None, on_processing=lambda state: None, cancel=None):
        ...
