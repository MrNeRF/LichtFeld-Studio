# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""LichtFeld Studio <-> Portal Training Board telemetry sync, journal, and CLI helpers."""

from __future__ import annotations

from contextlib import closing, contextmanager
from http.client import IncompleteRead
from dataclasses import asdict, dataclass, field, fields, replace
import gzip
import hashlib
import io
import json
import logging
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Mapping, Optional, get_type_hints
from zipfile import ZIP_DEFLATED, ZipFile

from _lfs_path_io import Path, walk
from .http import urlopen
from .portal_account import (
    PortalAccountError, PortalHTTPError, PortalProtocolError, PortalTokenTransport,
    _locked_sidecar, get_portal_account_service,
)
from .portal_retry import is_transient
from .portal_security import redact

_log = logging.getLogger(__name__)
TRAINING_API_PREFIX = "/api/training/v1"
PORTAL_TOKEN_ENV = "LFS_PORTAL_TOKEN"
DEFAULT_FLUSH_INTERVAL_SEC = 5.0
MAX_WAL_READ_BYTES = 512 * 1024
MAX_OVERSIZED_WAL_LINE_BYTES = 4 * 1024 * 1024
MAX_BATCH_POINTS = 10_000
MAX_BATCH_TAGS = 200
MAX_IMPORT_BYTES = 10 * 1024 * 1024
_IMAGE_MIME_BY_EXT = {".png": "image/png", ".webp": "image/webp", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


class TrainingQuotaExceededError(PortalAccountError):
    """Unified Gallery and Training storage quota exhausted."""


class TrainingUnavailableError(PortalAccountError):
    """Training Board is unavailable for this account."""


class _PendingMediaError(FileNotFoundError):
    """Transient local image flush wait; retried on a short fixed cadence."""


def _json(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def is_uuid(value):
    try:
        return str(uuid.UUID(value)) == value.lower()
    except ValueError:
        return False


def default_training_sync_dir():
    return Path(os.environ.get("LFS_RESOLVED_DATA_DIR") or Path.home() / ".lichtfeld") / "training_sync"


def hparams_digest(hparams: Mapping[str, Any] | None) -> str:
    # Normalize stable subset so harmless runtime-only keys do not trigger false forks.
    ignore_keys = {"headless", "debug_python", "debug_python_port"}
    cleaned = {k: v for k, v in (hparams or {}).items() if k not in ignore_keys}
    raw = json.dumps(cleaned, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def format_bytes_short(num_bytes: int) -> str:
    for power, unit in ((3, "GB"), (2, "MB"), (1, "KB")):
        if num_bytes >= 1024 ** power:
            return f"{num_bytes / 1024 ** power:.{power - 1}f} {unit}"
    return f"{max(0, int(num_bytes))} B"


@dataclass(frozen=True)
class QuotaInfo:
    quota_bytes: int = 0
    used_bytes: int = 0
    reserved_bytes: int = 0
    gallery_used_bytes: int = 0
    training_used_bytes: int = 0
    training_reserved_bytes: int = 0
    free_bytes: int = 0
    max_compressed_batch_bytes: int = 512 * 1024
    max_inflated_batch_bytes: int = 2 * 1024 * 1024
    max_media_bytes: int = 16 * 1024 * 1024

    @property
    def total_used_bytes(self) -> int:
        return self.used_bytes + self.reserved_bytes

    @property
    def fraction_used(self) -> float:
        if self.quota_bytes <= 0:
            return 0.0
        return min(1.0, max(0.0, self.total_used_bytes / float(self.quota_bytes)))

    @classmethod
    def from_me_payload(cls, data: Mapping[str, Any]) -> "QuotaInfo":
        limits = {}
        for f in fields(cls):
            first, *rest = f.name.split("_")
            key = first + "".join(word.title() for word in rest)
            try:
                limits[f.name] = max(0, int(data.get(key, f.default)))
            except (TypeError, ValueError):
                limits[f.name] = f.default
        return cls(**limits)


@dataclass(frozen=True)
class TrainingAvailability:
    available: bool
    reason: str = ""  # "", "paid_required", "sign_in_required", "membership_required", "relink_required", "offline", "error"
    message: str = ""
    quota: Optional[QuotaInfo] = None


@dataclass(frozen=True)
class PortalTrainingSummary:
    id: str
    title: str
    description: str = ""
    run_count: int = 0
    active_run_count: int = 0
    best_psnr: Optional[float] = None
    storage_bytes: int = 0
    matched_capture: bool = False
    origin_project_uuid: str = ""
    dataset_fingerprint: str = ""
    url: str = ""
    updated_at: str = ""

    @classmethod
    def from_api(cls, data: Mapping[str, Any]) -> "PortalTrainingSummary":
        best_psnr = data.get("bestPsnr")
        try:
            psnr_val = float(best_psnr) if best_psnr is not None and math.isfinite(float(best_psnr)) else None
        except (TypeError, ValueError):
            psnr_val = None
        return cls(
            id=str(data.get("id") or ""),
            title=str(data.get("title") or "Untitled Training"),
            description=str(data.get("description") or ""),
            run_count=int(data.get("runCount") or 0),
            active_run_count=int(data.get("activeRunCount") or 0),
            best_psnr=psnr_val,
            storage_bytes=int(data.get("storageBytes") or 0),
            matched_capture=bool(data.get("matchedCapture", False)),
            origin_project_uuid=str(data.get("originProjectUuid") or ""),
            dataset_fingerprint=str(data.get("datasetFingerprint") or ""),
            url=str(data.get("url") or ""),
            updated_at=str(data.get("updatedAt") or ""),
        )

    def picker_label(self) -> str:
        runs_word = "run" if self.run_count == 1 else "runs"
        parts = [f"{self.run_count} {runs_word}"]
        if self.best_psnr is not None:
            parts.append(f"{self.best_psnr:.2f} dB")
        prefix = "Matches this capture: " if self.matched_capture else ""
        return f"{prefix}{self.title} ({', '.join(parts)})"


@dataclass(frozen=True)
class JournalRunEntry:
    portal_origin: str
    portal_training_id: str
    portal_training_title: str
    portal_training_url: str
    portal_run_id: str
    run_uuid: str
    origin_project_uuid: str = ""
    dataset_fingerprint: str = ""
    last_acked_seq: int = 0
    last_step: int = 0
    hparams_hash: str = ""
    wal_path: str = ""
    wal_offset: int = 0
    updated_at: float = 0.0

    # A scalar record may span multiple batches. The index qualifies the byte
    # offset until all points in that line have been acknowledged.
    scalar_index: int = 0
    wal_owner: str = ""
    inflight: dict = field(default_factory=dict)
    pending_media: list = field(default_factory=list)
    pending_finish: str = ""
    finished: bool = False
    gt_assets: dict = field(default_factory=dict)
    media_error: str = ""
    uploaded_asset: str = ""

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, raw):
        if not isinstance(raw, dict) or not raw.get("portal_training_id") or not raw.get("portal_run_id"):
            return None
        try:
            entry = cls(**{f.name: raw[f.name] for f in fields(cls) if f.name in raw})
            for name, kind in get_type_hints(cls).items():
                value = getattr(entry, name)
                if type(value) is not kind or (kind is int and value < 0):
                    return None
            return entry
        except (TypeError, ValueError):
            return None

    def recommendation(self, step, hparams):
        changed = hparams and self.hparams_hash and hparams_digest(hparams) != self.hparams_hash
        return "fork" if step < self.last_step or changed else "continue"


class TrainingSyncJournal:
    """One atomic sidecar update commits the byte cursor and its sequence."""

    def __init__(self, journal_path=None):
        self.path = Path(journal_path) if journal_path else default_training_sync_dir() / "journal.json"
        self._lock_path = self.path.with_suffix(".json.lock")

    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if all(isinstance(data.get(key), dict) for key in ("by_run", "by_project")):
                return data
        except (FileNotFoundError, ValueError, AttributeError):
            pass
        return {"version": 1, "by_run": {}, "by_project": {}}

    @contextmanager
    def _edit(self):
        with _locked_sidecar(self._lock_path):
            data = self._read()
            yield data
            tmp = self.path.with_suffix(".json.tmp")
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as fp:
                fp.write(_json(data))
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp, self.path)

    def defer_finish(self, run_uuid, status):
        # Shutdown can time out even before the first /me response.
        with self._edit() as data:
            run = data["by_run"].get(run_uuid)
            if run is None:
                data.setdefault("deferred", {}).setdefault(run_uuid, status)
            elif not run.get("finished") and not run.get("pending_finish"):
                run["pending_finish"] = status

    def deferred_finish(self, run_uuid):
        with _locked_sidecar(self._lock_path):
            return self._read().get("deferred", {}).get(run_uuid, "")

    def upsert(self, entry):
        with self._edit() as data:
            deferred = data.get("deferred", {}).pop(entry.run_uuid, "")
            if not entry.finished and not entry.pending_finish:
                prior = data["by_run"].get(entry.run_uuid, {})
                entry = replace(entry, pending_finish=prior.get("pending_finish") or deferred)
            runs = data["by_run"]
            runs[entry.run_uuid] = replace(entry, updated_at=time.time()).to_dict()
            if entry.origin_project_uuid:
                data["by_project"][entry.origin_project_uuid] = entry.run_uuid
            if len(runs) > 500:
                for key in sorted(runs, key=lambda k: runs[k]["updated_at"]):
                    if runs[key].get("finished") and key not in data["by_project"].values():
                        del runs[key]
                        if len(runs) <= 400:
                            break

    def _find(self, index, key, origin):
        if key:
            with _locked_sidecar(self._lock_path):
                data = self._read()
                raw = data[index].get(key)
                # Older journals embedded the entire entry in both indexes.
                if isinstance(raw, str):
                    raw = data["by_run"].get(raw)
                entry = JournalRunEntry.from_dict(raw)
                if entry and (not origin or not entry.portal_origin or entry.portal_origin == origin):
                    return entry

    def find_by_run_uuid(self, run_uuid, *, portal_origin=""):
        return self._find("by_run", run_uuid, portal_origin)

    def find_by_project_uuid(self, project_uuid, *, portal_origin=""):
        return self._find("by_project", project_uuid, portal_origin)

    def recommend_resume_mode(self, *, origin_project_uuid, resumed_at_step, hparams=None, portal_origin=""):
        entry = self.find_by_project_uuid(origin_project_uuid, portal_origin=portal_origin)
        return (entry.recommendation(resumed_at_step, hparams) if entry else "new"), entry


def _encode_multipart(fields, filename, raw, mime):
    boundary = f"----LichtFeldTraining{uuid.uuid4().hex}"
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
             for k, v in fields.items() if v]
    name = filename.replace('"', "_").replace("\r", "_").replace("\n", "_")
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                 f'Content-Type: {mime}\r\n\r\n')
    body = b"".join(("".join(parts).encode(), raw, f"\r\n--{boundary}--\r\n".encode()))
    return body, f"multipart/form-data; boundary={boundary}"


def _prepare_image_bytes(image_path: Path, *, max_bytes: int = 16 * 1024 * 1024) -> tuple[bytes, str, int, int, str]:
    """Read image bytes, preferring compact WebP conversion when Pillow is available."""
    with image_path.open("rb") as fp:
        raw = fp.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"Image '{image_path.name}' exceeds the {format_bytes_short(max_bytes)} upload limit.")
    mime = _IMAGE_MIME_BY_EXT.get(image_path.suffix.lower(), "image/png")
    width = height = 0

    try:
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(raw)) as img:
            width, height = img.size
            if mime == "image/png" and len(raw) > 256 * 1024:
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="WEBP", quality=86, method=4)
                webp_bytes = buf.getvalue()
                if len(webp_bytes) < len(raw):
                    raw = webp_bytes
                    mime = "image/webp"
    except Exception:
        # Pillow is optional in embedded Python; read PNG/JPEG dimensions without Pillow if needed.
        if mime == "image/png" and len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
            width = int.from_bytes(raw[16:20], "big")
            height = int.from_bytes(raw[20:24], "big")

    return raw, mime, width, height, hashlib.sha256(raw).hexdigest()


def _zip_headless_run_folder(folder, *, max_bytes=MAX_IMPORT_BYTES):
    buf = io.BytesIO()
    names = {"telemetry.wal", "metrics.csv", "per_image_metrics.json", "training_config.json", "config.json", "hparams.json"}
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as archive:
        for root, dirs, files in walk(folder):
            dirs[:] = [d for d in dirs if d.lower() not in ("checkpoints", "splats", "point_cloud", "__pycache__")]
            rel = Path(root).relative_to(folder)
            parts = rel.as_posix().lower()
            images = ("telemetry_media/gt" in parts or "media/gt" in parts or "timelapse" in parts
                      or "eval_step_" in parts or "eval-step-" in parts)
            for name in sorted(files):
                src = Path(root) / name
                lower = name.lower()
                if (lower in names or lower.endswith("_metrics.csv") or "tfevents" in lower
                        or images and src.suffix.lower() in _IMAGE_MIME_BY_EXT):
                    with src.open("rb") as source, archive.open((rel / name).as_posix(), "w") as dest:
                        while block := source.read(65536):
                            dest.write(block)
                            if buf.tell() > max_bytes:
                                raise ValueError("Run ZIP exceeds the import limit. Import a smaller folder.")
    if buf.tell() > max_bytes:
        raise ValueError("Run ZIP exceeds the import limit. Import a smaller folder.")
    return buf.getvalue()


def _transient(exc):
    return isinstance(exc, (OSError, IncompleteRead)) or is_transient(exc)


def _compressed(payload, quota):
    raw = _json(payload)
    if len(raw) <= quota.max_inflated_batch_bytes:
        compressed = gzip.compress(raw, compresslevel=5, mtime=0)
        if len(compressed) <= quota.max_compressed_batch_bytes:
            return compressed
    raise OverflowError("Telemetry batch exceeds Portal payload limits")


class PortalTrainingClient:
    """Training endpoints share the account service's transport and retry policy."""

    def __init__(self, *, account_service=None, token=None, base_url=None, timeout=30.0):
        token = (os.getenv(PORTAL_TOKEN_ENV, "") if token is None else token).strip()
        self._token_transport = PortalTokenTransport(token, base_url) if token else None
        self._account = self._token_transport or account_service or get_portal_account_service()
        self.base_url = self._account.base_url
        self._timeout = timeout
        self.quota = QuotaInfo()
        self._reservations = {}
        creds = self._account._current_credentials()
        self._session = None if self._token_transport or not creds else (creds.email, creds.connected_since)

    def close(self):
        if self._token_transport:
            self._token_transport.close()

    @property
    def has_credentials(self):
        return bool(self._account._current_credentials())

    _AVAILABILITY_PATHS = ("/me", "/trainings")

    def _request(self, method, path, body=None, **options):
        if body is not None:
            options["data"] = _json({k: v for k, v in body.items() if v is not None and v != ""})
        try:
            return self._account.request_bytes_authenticated(
                method, TRAINING_API_PREFIX + path, keep_alive=True, expected_session=self._session,
                timeout=options.pop("timeout", self._timeout), **options)
        except PortalHTTPError as exc:
            if exc.status == 400 and exc.code == "quota_exceeded":
                raise TrainingQuotaExceededError(exc.error or "Storage quota exhausted") from exc
            if exc.status == 404 and path in self._AVAILABILITY_PATHS:
                raise TrainingUnavailableError("Training Board requires a paid Portal membership.") from exc
            raise

    def check_availability(self):
        if not self.has_credentials:
            return TrainingAvailability(False, "sign_in_required", "Sign in to LichtFeld Portal")
        try:
            self.quota = QuotaInfo.from_me_payload(self._request("GET", "/me", timeout=10.0))
            return TrainingAvailability(True, quota=self.quota)
        except TrainingUnavailableError as exc:
            return TrainingAvailability(False, "paid_required", str(exc))
        except (PortalAccountError, OSError) as exc:
            reason = "offline" if _transient(exc) else "error"
            if isinstance(exc, PortalHTTPError):
                if exc.status == 401:
                    reason = "sign_in_required"
                elif exc.status == 403:
                    reason = {"membership_required": "membership_required",
                              "gallery_relink_required": "relink_required"}.get(exc.error, reason)
            return TrainingAvailability(False, reason, redact(exc))

    def list_trainings(self, *, origin_project_uuid="", dataset_fingerprint="", query="", archived="0"):
        params = dict(archived=archived, originProjectUuid=origin_project_uuid, datasetFingerprint=dataset_fingerprint, q=query)
        qs = urllib.parse.urlencode({k: v for k, v in params.items() if v})
        data = self._request("GET", f"/trainings?{qs}")
        return [PortalTrainingSummary.from_api(t) for t in data["trainings"]]

    def get_training(self, training_id):
        return self._request("GET", f"/trainings/{training_id}")

    def create_training(self, title, *, description="", tags=None, origin_project_uuid="", dataset_fingerprint="",
                        get_or_create=False, idempotency_key=""):
        body = dict(title=(title.strip() or "Untitled Training")[:160], description=description, tags=tags,
                    getOrCreate=get_or_create, originProjectUuid=origin_project_uuid, datasetFingerprint=dataset_fingerprint)
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else {}
        return PortalTrainingSummary.from_api(self._request("POST", "/trainings", body, headers=headers,
                                                            idempotent=bool(idempotency_key or get_or_create)))

    def create_run(self, training_id, name, *, client_run_uuid="", origin_project_uuid="", origin_commit_uuid="",
                   hparams=None, dataset_info=None, system_info=None, parent_run_id="", forked_at_step=None):
        body = dict(name=(name.strip() or "run")[:160], status="running", clientRunUuid=client_run_uuid,
                    originProjectUuid=origin_project_uuid, originCommitUuid=origin_commit_uuid,
                    hparams=hparams, datasetInfo=dataset_info, systemInfo=system_info,
                    parentRunId=parent_run_id, forkedAtStep=forked_at_step)
        return self._request("POST", f"/trainings/{training_id}/runs", body, idempotent=bool(client_run_uuid))

    def update_run(self, run_id, *, hparams=None, dataset_info=None, system_info=None):
        body = dict(hparams=hparams, datasetInfo=dataset_info, systemInfo=system_info)
        return self._request("PATCH", f"/runs/{run_id}", body, idempotent=True)

    def ingest_metrics(self, run_id, payload):
        return self._request("POST", f"/runs/{run_id}/metrics", data=_compressed(payload, self.quota),
                             content_encoding="gzip", idempotent=True)

    def resume_run(self, run_id, *, resumed_at_step, hparams=None, note=""):
        body = dict(resumedAtStep=max(0, resumed_at_step), hparams=hparams, note=note)
        return self._request("POST", f"/runs/{run_id}/resume", body)

    def fork_run(self, run_id, *, forked_at_step, name="", hparams=None, client_run_uuid=""):
        body = dict(forkedAtStep=max(0, forked_at_step), name=name[:160], hparams=hparams, clientRunUuid=client_run_uuid)
        return self._request("POST", f"/runs/{run_id}/fork", body, idempotent=bool(client_run_uuid))

    def finish_run(self, run_id, status="completed"):
        status = "interrupted" if status == "stopped" else status
        return self._request("POST", f"/runs/{run_id}/finish", {"status": status}, idempotent=True)

    def _put_presigned(self, upload_url, data, content_type, extra_headers=None):
        headers = {"Content-Type": content_type, **(extra_headers or {})}
        req = urllib.request.Request(upload_url, data=data, headers=headers, method="PUT")
        try:
            with urlopen(req, timeout=60.0, no_redirect=True) as response:
                if not 200 <= response.status < 300:
                    raise PortalHTTPError(response.status, "presigned_put_failed")
        except urllib.error.HTTPError as exc:
            exc.close()
            raise PortalHTTPError(exc.code, "presigned_put_failed") from None

    def complete_asset(self, resource, asset_id):
        return self._request("POST", f"/{resource}/{asset_id}/complete", {}, idempotent=True)

    def _upload(self, parent, resource, image_path, body, prepared=None, on_uploaded=None):
        raw, mime, width, height, digest = prepared or _prepare_image_bytes(image_path, max_bytes=self.quota.max_media_bytes)
        body.update(contentLength=len(raw), contentType=mime, width=width, height=height, sha256=digest)
        key = (parent, resource, _json(body))
        reservation = self._reservations.get(key)
        if not reservation:
            reservation = self._request("POST", f"/{parent}/{resource}/presign", body)
            if reservation.get("alreadyUploaded"):
                return reservation["asset"]
            self._reservations[key] = reservation
        asset_id = reservation["asset"]["id"]
        try:
            if not reservation.get("uploaded"):
                self._put_presigned(reservation["uploadUrl"], raw, mime, reservation.get("headers"))
                reservation["uploaded"] = True
            if on_uploaded:
                on_uploaded(asset_id)
            asset = self.complete_asset(resource, asset_id)
        except Exception as exc:
            if not _transient(exc) or (on_uploaded and reservation.get("uploaded")):
                del self._reservations[key]
            raise
        del self._reservations[key]
        return asset

    def upload_gt(self, training_id, camera_name, image_path, *, prepared=None):
        return self._upload(f"trainings/{training_id}", "gt", image_path, dict(cameraName=camera_name), prepared)

    def upload_media(self, run_id, *, kind, step, camera_name, tag, image_path, gt_asset_id="", metrics=None, on_uploaded=None):
        body = dict(kind=kind, step=max(0, step), cameraName=camera_name, tag=tag, gtAssetId=gt_asset_id, metrics=metrics)
        return self._upload(f"runs/{run_id}", "media", image_path, body, on_uploaded=on_uploaded)

    def import_run(self, source_path, *, training_id="", training_title="", run_name="", fmt="auto"):
        path = Path(source_path)
        if path.is_dir():
            raw = _zip_headless_run_folder(path)
            filename, mime = f"{path.name or 'training_run'}.zip", "application/zip"
            if fmt == "auto":
                fmt = "folder_zip"
        else:
            with path.open("rb") as fp:
                raw = fp.read(MAX_IMPORT_BYTES + 1)
            filename, mime = path.name, "application/octet-stream"
        if len(raw) > MAX_IMPORT_BYTES:
            raise ValueError("Portal import exceeds the 10 MiB file limit")
        fields = dict(format=fmt, runName=run_name, trainingTitle=training_title)
        body, content_type = _encode_multipart(fields, filename, raw, mime)
        if len(body) > 24 * 1024 * 1024:
            raise ValueError("Portal import exceeds the 24 MiB request limit")
        endpoint = f"/trainings/{training_id}/import" if training_id else "/import"
        return self._request("POST", endpoint, data=body, content_type=content_type, timeout=120.0)


def _destination(client, title, *, training_id="", new=False, explicit=False, project="", fingerprint="", key="", create=True):
    if training_id or (not new and is_uuid(title)):
        return PortalTrainingSummary(training_id or title, title)
    if explicit and not new:
        for item in client.list_trainings(query=title):
            if item.title.strip().casefold() == title.casefold():
                return item
    if not create:
        return PortalTrainingSummary("", title)
    return client.create_training(title or "LichtFeld Training", origin_project_uuid=project,
                                  dataset_fingerprint=fingerprint, idempotency_key=key,
                                  get_or_create=not (new or explicit) and bool(project or fingerprint))


@dataclass(frozen=True)
class TrainingSyncStatus:
    state: str = "idle"  # idle|connecting|synced|syncing|offline|quota_exceeded|unavailable|error|finished
    portal_training_id: str = ""
    portal_training_title: str = ""
    portal_training_url: str = ""
    portal_run_id: str = ""
    last_synced_step: int = 0
    last_acked_seq: int = 0
    queued_batches: int = 0
    error_message: str = ""
    can_open: bool = False


def _terminal(*statuses):
    # A caller's default completion must never erase a recorded failure or stop.
    return next((s for s in statuses if s and s != "completed"), "completed" if any(statuses) else "")


def _points(record):
    """Expand multi-tag lines so a single step can cross a batch boundary."""
    kind = record.get("type")
    if kind not in ("scalar", "scalars"):
        yield record
        return
    values = record.get("values") if kind == "scalars" else {record.get("tag"): record.get("value")}
    for tag, value in (values or {}).items():
        if tag and tag.strip() and type(value) in (float, int) and math.isfinite(value):
            yield dict(type="scalar", tag=tag.strip()[:128], value=value,
                       step=record.get("step", 0), wallMs=record.get("wallMs", 0))


def _batch(rows, seq, quota):
    payload = {"batchSeq": seq, "scalars": {}}
    scalars = payload["scalars"]
    limits = {"event": 200, "eval": 25, "histogram": 64}
    for i, (r, _) in enumerate(rows):
        kind = r.get("type")
        if kind == "scalar":
            tag = r["tag"]
            if len(scalars) == MAX_BATCH_TAGS and tag not in scalars:
                break
            series = scalars.setdefault(tag, dict(steps=[], wallMs=[], values=[]))
            series["steps"].append(max(0, int(r["step"])))
            series["wallMs"].append(max(0, int(r["wallMs"])))
            series["values"].append(r["value"])
        elif kind in limits:
            group = payload.setdefault(kind + "s", [])
            if len(group) == limits[kind]:
                break
            item = {k: v for k, v in r.items() if k not in ("type", "runUuid")}
            if kind == "event" and len(_json(item.get("metadata"))) > 16384:
                item["metadata"] = {"truncated": True}
            if kind == "eval":
                item["perView"] = (item.get("perView") or [])[:2000]
            if kind == "histogram" and not 1 <= len(item.get("bins", [])) <= 64:
                raise ValueError("Portal histograms require 1 to 64 bins")
            group.append(item)
        elif kind in ("camera_diagnostics", "cameraDiagnostics"):
            payload.setdefault("cameraDiagnostics", {}).update(r.get("diagnostics") or r.get("cameraDiagnostics") or {})
    else:
        i = len(rows)
    if not scalars and len(payload) == 2:
        return rows[:i], None
    try:
        _compressed(payload, quota)
    except OverflowError:
        if i == 1:
            raise
        return _batch(rows[:i // 2], seq, quota)
    return rows[:i], payload


class TrainingWalSyncWorker:
    """The WAL is the queue. Freeze just one request until Portal acknowledges it."""

    def __init__(self, *, journal, wal_path, client=None, client_factory=PortalTrainingClient,
                 training_id="", training_title="", run_name="", run_uuid="", origin_project_uuid="",
                 dataset_fingerprint="", resume_mode="auto", create_new_training=False, explicit_training_title=None,
                 flush_interval_sec=DEFAULT_FLUSH_INTERVAL_SEC, on_status=None):
        self._client, self._factory = client, client_factory
        self._journal, self._path = journal, Path(wal_path)
        self._uuid = run_uuid.strip()
        self._wal_run_uuid = self._uuid
        self._project, self._fingerprint = origin_project_uuid, dataset_fingerprint
        self._title, self._name = training_title.strip(), run_name.strip()
        self._training_id, self._new = training_id.strip(), create_new_training
        self._explicit = bool(self._title) if explicit_training_title is None else explicit_training_title
        self._mode = resume_mode or "auto"
        self._entry = None
        self._restored = False
        self._scan = (0, 0, "")
        self._quota = QuotaInfo()
        self._status = TrainingSyncStatus(state="connecting")
        self._on_status = on_status
        self._interval = max(0.1, flush_interval_sec)
        self._wake = threading.Event()
        self._detached = False
        self._deadline = None
        self._final = ""
        self._thread = None

    def status(self):
        return self._status

    def _publish(self, state, error=""):
        e = self._entry
        if e:
            self._status = TrainingSyncStatus(state, e.portal_training_id, e.portal_training_title,
                e.portal_training_url, e.portal_run_id, e.last_step, e.last_acked_seq,
                int(bool(e.inflight)), error or e.media_error, bool(e.portal_training_url))
        else:
            self._status = TrainingSyncStatus(state=state, error_message=error)
        if self._on_status:
            self._on_status(self._status)

    def start(self, after=None):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, args=(after,), daemon=True, name="lfs-training-sync")
            self._thread.start()

    def detach(self):
        self._detached = True
        self._wake.set()

    def finish(self, final_status, timeout=15.0):
        self._final = self._final or final_status
        self._deadline = time.monotonic() + max(0, timeout)
        self._wake.set()

    def stop(self, *, final_status=None, timeout=15.0):
        # Legacy synchronous callers may request a drain without a terminal status.
        self.finish(final_status or "", timeout)
        if self._thread:
            self._thread.join(max(0, timeout))
            if self._uuid and self._final and self._status.state != "finished":
                self._journal.defer_finish(self._uuid, self._final)
            if self._thread.is_alive():
                return replace(self._status, state="timeout", error_message="Portal sync drain timed out")
        return self.status()

    def _run(self, after):
        if after:
            after.join()
        delay = 1
        ready = False
        try:
            while not self._detached:
                deadline = self._deadline
                try:
                    if not ready:
                        self._client = self._client or self._factory()
                        avail = self._client.check_availability()
                        if not avail.available:
                            if avail.reason == "offline":
                                raise ConnectionError(avail.message)
                            raise TrainingUnavailableError(avail.message or avail.reason)
                        self._quota = avail.quota or self._quota
                        ready = True
                    self._tick()
                    if self._status.state == "finished" or (deadline and not self._final):
                        return
                    delay = 1
                    wait = 0.1 if deadline else self._interval
                except _PendingMediaError:
                    wait = 0.2
                except Exception as exc:
                    if not _transient(exc):
                        state = "error"
                        if isinstance(exc, TrainingQuotaExceededError):
                            state = "quota_exceeded"
                        elif isinstance(exc, TrainingUnavailableError):
                            state = "unavailable"
                        self._publish(state, redact(exc))
                        return
                    self._publish("offline", redact(exc))
                    wait, delay = delay, min(60, delay * 2)
                if deadline:
                    wait = min(wait, deadline - time.monotonic())
                    if wait <= 0:
                        self._publish("timeout", "Portal sync drain timed out")
                        return
                self._wake.wait(wait)
                self._wake.clear()
        finally:
            if self._client:
                self._client.close()
            if self._final and self._uuid and self._status.state != "finished":
                self._journal.defer_finish(self._uuid, self._final)

    def _restore(self):
        if not self._uuid:
            # Imported single-run WALs can omit the UUID argument.
            with self._path.open("rb") as fp:
                for line in fp.readlines(MAX_WAL_READ_BYTES):
                    try:
                        self._uuid = json.loads(line).get("runUuid")
                    except (ValueError, AttributeError):
                        continue
                    if self._uuid:
                        break
            self._uuid = self._uuid or str(uuid.uuid4())
        self._wal_run_uuid = self._wal_run_uuid or self._uuid
        e = self._journal.find_by_run_uuid(self._uuid, portal_origin=self._client.base_url)
        same_dest = (
            e is not None
            and not self._new
            and (not self._training_id or self._training_id == e.portal_training_id)
            and (not self._explicit or not self._title or self._title == e.portal_training_title)
        )
        if not same_dest and e is not None:
            if self._new:
                self._uuid = str(uuid.uuid4())
                e = None
            else:
                dest_key = f"id:{self._training_id}" if self._training_id else f"title:{self._title}"
                self._uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self._wal_run_uuid}:{self._client.base_url}:{dest_key}"))
                e = self._journal.find_by_run_uuid(self._uuid, portal_origin=self._client.base_url)
                same_dest = e is not None
        if same_dest:
            self._entry = e
            self._scan = (e.wal_offset, e.scalar_index, e.wal_owner)
            self._publish("finished" if e.finished else "synced")
        else:
            self._final = self._journal.deferred_finish(self._uuid) or self._final
        self._restored = True

    def _read(self, end):
        offset, index, owner = self._scan
        rows = []
        with self._path.open("rb") as fp:
            fp.seek(offset)
            while fp.tell() < min(end, offset + MAX_WAL_READ_BYTES):
                start = fp.tell()
                line = fp.readline(MAX_OVERSIZED_WAL_LINE_BYTES + 1)
                if len(line) > MAX_OVERSIZED_WAL_LINE_BYTES:
                    raise ValueError("Telemetry WAL line exceeds 4 MiB")
                if not line.endswith(b"\n"):
                    break
                try:
                    record = json.loads(line)
                except ValueError:
                    record = None
                if isinstance(record, dict):
                    # Legacy files tag only the meta line. An explicitly tagged
                    # point overrides its section, without changing that section.
                    if record.get("type") == "meta" and record.get("runUuid"):
                        owner = record["runUuid"]
                    if (record.get("runUuid") or owner or self._wal_run_uuid) == self._wal_run_uuid:
                        for n, point in enumerate(_points(record), 1):
                            if n > index:
                                if len(rows) >= MAX_BATCH_POINTS:
                                    return rows
                                rows.append((point, (start, n, owner)))
                index = 0
                cursor = (fp.tell(), 0, owner)
                if rows:
                    rows[-1] = (rows[-1][0], cursor)
                else:
                    self._scan = cursor
        return rows

    def _remote_parent(self):
        candidates = []
        for item in self._client.list_trainings(origin_project_uuid=self._project)[:5]:
            if item.origin_project_uuid == self._project or item.matched_capture:
                for run in self._client.get_training(item.id)["runs"]:
                    if run.get("originProjectUuid") == self._project:
                        candidates.append((item, run))
        if candidates:
            item, run = max(candidates, key=lambda pair: pair[1].get("updatedAt", ""))
            return JournalRunEntry(self._client.base_url, item.id, item.title, item.url, run["id"],
                                   run.get("clientRunUuid") or "", last_acked_seq=run["lastIngestedSeq"],
                                   last_step=run["summaryMetrics"].get("latest_step", 0),
                                   hparams_hash=hparams_digest(run.get("hparams")))

    def _parent(self, step):
        if (self._new or self._training_id or self._explicit or not self._project
                or self._mode == "new" or (self._mode == "auto" and not step)):
            return None
        return self._journal.find_by_project_uuid(self._project, portal_origin=self._client.base_url) or self._remote_parent()

    def _server_run(self, training_id, run_id):
        runs = self._client.get_training(training_id)["runs"]
        return next((r for r in runs if r["id"] == run_id), None)

    def _bind(self, meta, step):
        client = self._client
        self._project = self._project or meta.get("originProjectUuid", "")
        self._fingerprint = self._fingerprint or meta.get("datasetFingerprint", "")
        title = self._title or meta.get("trainingTitle", "")
        name = self._name or meta.get("runName", "")
        hp = meta.get("hparams")
        parent = self._parent(step)
        run = None
        if parent:
            mode = parent.recommendation(step, hp) if self._mode == "auto" else self._mode
            training = PortalTrainingSummary(parent.portal_training_id, parent.portal_training_title, url=parent.portal_training_url)
            if mode == "fork":
                run = client.fork_run(parent.portal_run_id, forked_at_step=step, name=name or f"fork-step-{step}",
                                      hparams=hp, client_run_uuid=self._uuid)
            else:
                # Resume appends a segment. Reconcile an ambiguous earlier response before posting again.
                note = f"Studio {self._uuid}"
                remote = self._server_run(training.id, parent.portal_run_id)
                if remote:
                    run = remote if any(s.get("note") == note for s in remote.get("resumeSegments", [])) else (
                        client.resume_run(parent.portal_run_id, resumed_at_step=step, hparams=hp, note=note))
        if run is None:
            training = _destination(client, title, training_id=self._training_id, new=self._new, explicit=self._explicit,
                                    project=self._project, fingerprint=self._fingerprint, key=f"studio-run-{self._uuid}")
            run = client.create_run(training.id, name or "run", client_run_uuid=self._uuid,
                                    origin_project_uuid=self._project, origin_commit_uuid=meta.get("originCommitUuid"),
                                    hparams=hp, dataset_info=meta.get("datasetInfo"), system_info=meta.get("systemInfo"))
        url = training.url or f"{client.base_url}/training/{training.id}/"
        self._entry = JournalRunEntry(client.base_url, training.id, training.title, url, run["id"], self._uuid,
                                      self._project, self._fingerprint, int(run.get("lastIngestedSeq", 0)),
                                      hparams_hash=hparams_digest(run.get("hparams") or hp), wal_path=str(self._path))

    def _save(self, **changes):
        entry = replace(self._entry, **changes)
        self._journal.upsert(entry)
        self._entry = entry
        self._scan = (entry.wal_offset, entry.scalar_index, entry.wal_owner)

    def _prepare(self, rows):
        meta, media, terminal = {}, [], ""
        steps = []
        sections = {"hparams": "hparams", "datasetInfo": "dataset_info", "systemInfo": "system_info"}
        for r, _ in rows:
            kind = r.get("type")
            if kind == "meta":
                for key, value in r.items():
                    if key in sections and value:
                        meta.setdefault(key, {}).update(value)
                    elif key not in sections and value:
                        meta[key] = value
            elif kind == "media":
                media.append(r)
            elif kind == "finish":
                terminal = r.get("status") or "completed"
            if "step" in r:
                steps.append(int(r["step"]))
        if not self._entry:
            self._bind(meta, next((s for s in steps if s > 0), 0))
        elif sections.keys() & meta.keys():
            e = self._entry
            remote = self._server_run(e.portal_training_id, e.portal_run_id)
            if remote is None:
                raise PortalProtocolError("Cannot merge metadata for a missing Portal run")
            patch = {arg: {**(remote.get(key) or {}), **meta[key]} for key, arg in sections.items() if key in meta}
            self._client.update_run(e.portal_run_id, **patch)
            if "hparams" in patch:
                self._entry = replace(e, hparams_hash=hparams_digest(patch["hparams"]))
        media.sort(key=lambda m: m.get("kind") != "gt")
        return dict(pending_media=media, pending_finish=_terminal(self._entry.pending_finish, terminal),
                    last_step=max([self._entry.last_step, *steps]))

    def _ack(self):
        e = self._entry
        request = e.inflight
        batch = request["payload"]
        self._publish("syncing")
        response = self._client.ingest_metrics(e.portal_run_id, batch)
        seq = batch["batchSeq"]
        if (not isinstance(response, dict) or response.get("ok") is not True
                or type(response.get("ackedSeq")) is not int or response["ackedSeq"] != seq):
            raise PortalProtocolError(f"Portal did not acknowledge telemetry batch {seq}")
        self._save(inflight={}, last_acked_seq=seq, **request["commit"])
        self._publish("synced")

    def _media(self):
        while self._entry.pending_media and not self._detached:
            e = self._entry
            r = e.pending_media[0]
            path = Path(r["path"])
            camera = r.get("cameraName") or path.stem
            gt = dict(e.gt_assets)
            error = e.media_error
            try:
                if e.uploaded_asset:
                    self._client.complete_asset("media", e.uploaded_asset)
                elif not path.exists() or not path.stat().st_size:
                    attempts = int(r.get("_missing_attempts", 0)) + 1
                    limit = 1 if self._deadline is not None else 3
                    if attempts <= limit:
                        updated = [{**r, "_missing_attempts": attempts}, *e.pending_media[1:]]
                        self._save(pending_media=updated)
                        raise _PendingMediaError(f"Waiting for telemetry image {path.name}")
                    error = f"Skipping missing telemetry image {path.name}"
                    _log.warning("%s", error)
                elif r.get("kind") == "gt":
                    prepared = _prepare_image_bytes(path, max_bytes=self._quota.max_media_bytes)
                    if gt.get(camera, {}).get("digest") != prepared[-1]:
                        asset = self._client.upload_gt(e.portal_training_id, camera, path, prepared=prepared)
                        gt[camera] = dict(id=asset["id"], digest=prepared[-1])
                else:
                    self._client.upload_media(e.portal_run_id, kind=r.get("kind", "custom"), step=r.get("step", 0),
                        camera_name=camera, tag=r.get("tag") or path.stem, image_path=path,
                        gt_asset_id=gt.get(camera, {}).get("id", ""), metrics=r.get("metrics"),
                        on_uploaded=lambda asset: self._save(uploaded_asset=asset))
            except (PortalHTTPError, ValueError) as exc:
                if _transient(exc) or isinstance(exc, PortalHTTPError) and exc.status in (401, 403, 404):
                    raise
                error = f"Media upload failed for {path.name}: {redact(exc)}"
                _log.warning("%s", error)
            self._save(pending_media=e.pending_media[1:], gt_assets=gt, media_error=error, uploaded_asset="")

    def _tick(self):
        if not self._restored:
            self._restore()
        if self._detached or (self._entry and self._entry.finished):
            return False
        progressed = False
        if self._entry and self._entry.inflight:
            self._ack()
            progressed = True
        if self._entry and self._entry.pending_media:
            self._media()
            progressed = True
        end = self._path.stat().st_size
        if end < self._scan[0]:
            raise PortalProtocolError("WAL was truncated before the acknowledged cursor")
        while self._scan[0] < end and not self._detached:
            previous = self._scan
            rows = self._read(end)
            if not rows:
                if previous == self._scan:  # Partial line, wait for the writer.
                    return progressed
                continue
            seq = self._entry.last_acked_seq + 1 if self._entry else 1
            rows, payload = _batch(rows, seq, self._quota)
            changes = self._prepare(rows)
            offset, index, owner = rows[-1][1]
            commit = dict(wal_offset=offset, scalar_index=index, wal_owner=owner, last_step=changes.pop("last_step"))
            if payload:
                payload["batchSeq"] = self._entry.last_acked_seq + 1
                self._save(inflight=dict(payload=payload, commit=commit), **changes)
                if self._detached:
                    return progressed
                self._ack()
            else:
                self._save(**commit, **changes)
            self._media()
            self._publish("synced")
            progressed = True
        if self._entry and not self._detached:
            status = _terminal(self._entry.pending_finish, self._final)
            if status and self._path.stat().st_size == end:
                if status != self._entry.pending_finish:
                    self._save(pending_finish=status)
                self._client.finish_run(self._entry.portal_run_id, status)
                self._save(pending_finish="", finished=True)
                self._publish("finished")
                return True
        return progressed


@dataclass(frozen=True)
class TrainingPickerSnapshot:
    signed_in: bool = False
    available: bool = False
    availability_reason: str = ""
    availability_message: str = ""
    loading: bool = False
    quota: Optional[QuotaInfo] = None
    trainings: tuple[PortalTrainingSummary, ...] = ()
    sync_enabled: bool = False
    destination_mode: str = "new"  # "new" | "existing"
    selected_training_id: str = ""
    new_training_title: str = ""
    run_name: str = ""
    resume_mode: str = "auto"  # "auto" | "continue" | "fork"
    resume_recommended: str = ""  # "" | "continue" | "fork"
    resume_existing_run_label: str = ""
    resume_existing_run_step: int = 0
    sync_status: TrainingSyncStatus = field(default_factory=TrainingSyncStatus)
    import_busy: bool = False
    import_message: str = ""
    import_error: str = ""


class TrainingSyncController:
    """UI actions only publish immutable state and schedule background work."""

    def __init__(self, *, account_service=None, journal=None, client_factory=None):
        self._journal = journal or TrainingSyncJournal()
        self._factory = client_factory or (lambda: PortalTrainingClient(account_service=account_service))
        self._snapshot = TrainingPickerSnapshot()
        self._lock = threading.RLock()
        self._listeners = []
        self._worker = self._tail = self._refresh_thread = None
        self._generation = self._refresh_id = self._context_id = 0
        self._context = ("", "")
        self._resume = None
        self._last_refresh = 0
        self._user_picked_destination = self._edited_title = False

    def snapshot(self):
        return self._snapshot

    def subscribe(self, callback):
        with self._lock:
            self._listeners.append(callback)

        def unsubscribe():
            with self._lock:
                if callback in self._listeners:
                    self._listeners.remove(callback)
        return unsubscribe

    def _update(self, **changes):
        with self._lock:
            self._snapshot = replace(self._snapshot, **changes)
            for callback in tuple(self._listeners):
                try:
                    callback(self._snapshot)
                except Exception as exc:
                    _log.debug("Training picker callback failed: %s", redact(exc))

    def set_sync_enabled(self, enabled):
        if enabled:
            self._update(sync_enabled=True)
        else:
            self.detach()

    def set_destination(self, mode, training_id=""):
        with self._lock:
            self._user_picked_destination = True
            existing = mode == "existing" and training_id
            self._update(destination_mode="existing" if existing else "new", selected_training_id=training_id if existing else "")

    def set_new_training_title(self, title):
        with self._lock:
            self._edited_title = bool(title.strip())
            self._user_picked_destination |= self._edited_title
            self._update(new_training_title=title)

    def set_run_name(self, name):
        self._update(run_name=name)

    def set_resume_mode(self, mode):
        self._update(resume_mode=mode if mode in ("auto", "continue", "fork") else "auto")

    def handle_account_change(self, *, signed_in):
        with self._lock:
            self.detach()
            self._context_id += 1
            self._refresh_id += 1
            self._user_picked_destination = False
            self._snapshot = TrainingPickerSnapshot()
            self._edited_title = False
            self._resume = None
            self._update(signed_in=signed_in, availability_reason="" if signed_in else "sign_in_required")
        if signed_in:
            self.refresh_async(force=True)

    def update_capture_context(self, *, origin_project_uuid="", dataset_fingerprint="", default_title="",
                               default_run_name="", resumed_at_step=0, hparams=None, allow_refresh=True):
        key = (origin_project_uuid.strip(), dataset_fingerprint.strip())
        with self._lock:
            prev, snap = self._context, self._snapshot
            switched = key[0] != prev[0] or (key[1] != prev[1] and (not key[0] or bool(prev[1] and key[1])))
            changes = {}
            if key != prev:
                self._refresh_id += 1
                changes["loading"] = False
            if switched:
                self._user_picked_destination = False
                self._context_id += 1
                self._generation += 1
                if self._worker:
                    self._worker.detach()
                    self._worker = None
                changes.update(sync_enabled=False, sync_status=TrainingSyncStatus(),
                               destination_mode="new", selected_training_id="", trainings=(), loading=False,
                               resume_recommended="", resume_existing_run_label="", resume_existing_run_step=0, import_busy=False, import_message="", import_error="")
            self._context = key
            if not self._edited_title and (switched or not snap.new_training_title):
                changes["new_training_title"] = default_title
            self._update(run_name=snap.run_name or default_run_name, **changes)
            resume = (key[0], resumed_at_step, hparams)
            lookup = bool(key[0] and resumed_at_step and (switched or resume != self._resume))
            if resume != self._resume or switched:
                self._resume = resume
        if lookup:
            threading.Thread(target=self._recommend, args=(resume,), daemon=True).start()
        if key != prev and allow_refresh:
            self.refresh_async(force=True)

    def _recommend(self, resume):
        project, step, hparams = resume
        try:
            with closing(self._factory()) as client:
                mode, entry = self._journal.recommend_resume_mode(origin_project_uuid=project, resumed_at_step=step,
                                                                  hparams=hparams, portal_origin=client.base_url)
            with self._lock:
                if self._resume is resume:
                    self._update(resume_recommended=mode if entry else "",
                                 resume_existing_run_label=entry.portal_training_title if entry else "",
                                 resume_existing_run_step=entry.last_step if entry else 0)
        except Exception as exc:
            _log.debug("Resume lookup failed: %s", redact(exc))

    def refresh_async(self, *, origin_project_uuid=None, dataset_fingerprint=None, query="", force=False):
        with self._lock:
            project = self._context[0] if origin_project_uuid is None else origin_project_uuid
            fp = self._context[1] if dataset_fingerprint is None else dataset_fingerprint
            now = time.monotonic()
            if (project, fp) != self._context:
                self.update_capture_context(origin_project_uuid=project, dataset_fingerprint=fp, allow_refresh=False)
            elif not force and now - self._last_refresh < 15:
                return
            self._last_refresh = now
            self._refresh_id += 1
            self._update(loading=True)
            thread = threading.Thread(target=self._refresh, args=(self._refresh_id, project, fp, query), daemon=True)
            self._refresh_thread = thread
            thread.start()
            return thread

    def refresh_sync(self, **kwargs):
        self.refresh_async(force=True, **kwargs).join()
        return self.snapshot()

    def _refresh(self, refresh_id, project, fingerprint, query):
        trainings = ()
        signed_in = False
        try:
            with closing(self._factory()) as client:
                signed_in = client.has_credentials
                avail = client.check_availability()
                if avail.available:
                    trainings = tuple(client.list_trainings(origin_project_uuid=project, dataset_fingerprint=fingerprint, query=query))
        except Exception as exc:
            avail = TrainingAvailability(False, "error", redact(exc))
        with self._lock:
            if refresh_id != self._refresh_id:
                return
            choice = {}
            if not self._user_picked_destination and avail.available:
                match = next((t.id for t in trainings if t.matched_capture), "")
                choice.update(selected_training_id=match, destination_mode="existing" if match else "new")
            self._update(loading=False, signed_in=signed_in, available=avail.available, availability_reason=avail.reason,
                         availability_message=avail.message, quota=avail.quota, trainings=trainings, **choice)

    def attach(self, wal_path, *, run_uuid="", origin_project_uuid="", dataset_fingerprint="",
               fallback_title="", fallback_run_name=""):
        if not wal_path:
            return False
        with self._lock:
            snap = self._snapshot
            if self._worker:
                self._worker.detach()
            self._generation += 1
            generation = self._generation

            def on_status(status):
                with self._lock:
                    if generation == self._generation:
                        self._update(sync_status=status)

            def make_client():
                lf = sys.modules.get("lichtfeld")
                if lf and run_uuid:
                    state = lf.get_telemetry_state()
                    if state.get("run_uuid") == run_uuid and state.get("active") and not state.get("recording"):
                        if not lf.enable_telemetry_recording():
                            raise RuntimeError("Could not start telemetry recording")
                return self._factory()

            infer = not self._user_picked_destination and (snap.resume_recommended or snap.resume_mode != "auto")
            self._worker = TrainingWalSyncWorker(
                client_factory=make_client, journal=self._journal, wal_path=wal_path, run_uuid=run_uuid,
                origin_project_uuid=origin_project_uuid, dataset_fingerprint=dataset_fingerprint,
                training_id="" if infer else snap.selected_training_id, training_title=snap.new_training_title or fallback_title,
                run_name=snap.run_name or fallback_run_name, create_new_training=not infer and snap.destination_mode == "new",
                explicit_training_title=False, resume_mode=snap.resume_mode, on_status=on_status)
            self._worker.start(after=self._tail)
            self._tail = self._worker._thread
            self._update(sync_enabled=True, sync_status=self._worker.status())
            return True

    attach_to_wal = attach

    def detach(self):
        with self._lock:
            self._generation += 1
            if self._worker:
                self._worker.detach()
                self._worker = None
            self._update(sync_enabled=False, sync_status=TrainingSyncStatus())

    def finish(self, final_status, timeout=15.0):
        with self._lock:
            if self._worker:
                self._worker.finish(final_status, timeout)
                self._worker = None
            self._update(sync_enabled=False)

    def stop_active_sync(self, *, final_status=None, timeout=10.0):
        if final_status:
            self.finish(final_status, timeout)
        else:
            self.detach()

    def import_run(self, path):
        with self._lock:
            snap = self._snapshot
            if not path or snap.import_busy:
                return
            context, generation = self._context_id, self._generation
            self._update(import_busy=True, import_message="Importing run...", import_error="")

        def run():
            try:
                with closing(self._factory()) as client:
                    result = client.import_run(path, training_id=snap.selected_training_id,
                                               training_title=snap.new_training_title, run_name=snap.run_name)
                training, run = result["training"], result["run"]
                url = training.get("url", "")
                changes = dict(import_message=f"Imported '{run['name']}' into {training['title']}")
                with self._lock:
                    if context != self._context_id:
                        return
                    if self._worker is None and generation == self._generation:
                        changes["sync_status"] = TrainingSyncStatus("finished", training["id"], training["title"],
                                                                    url, run["id"], can_open=bool(url))
                    self._update(import_busy=False, **changes)
                    self.refresh_async(force=True)
            except Exception as exc:
                with self._lock:
                    if context == self._context_id:
                        self._update(import_busy=False, import_message="", import_error=redact(exc))
        threading.Thread(target=run, daemon=True, name="lfs-training-import").start()

    import_local_run_async = import_run


_controller = None
_headless_worker = None
_lock = threading.Lock()


def get_training_sync_controller():
    global _controller
    with _lock:
        if _controller is None:
            _controller = TrainingSyncController()
        return _controller


def resolve_batch_training(*, training="", fallback_title="Batch Training", origin_project_uuid="", dataset_fingerprint=""):
    hint = training.strip()
    if is_uuid(hint):
        return hint
    try:
        with closing(PortalTrainingClient()) as client:
            return _destination(client, hint or fallback_title, explicit=bool(hint), project=origin_project_uuid,
                                fingerprint=dataset_fingerprint).id
    except Exception as exc:
        _log.warning("Portal training resolution failed: %s", redact(exc))
        return None


def cli_resolve_training(*, training="", origin_project_uuid="", dataset_fingerprint=""):
    return resolve_batch_training(training=training, fallback_title="LichtFeld Training",
                                  origin_project_uuid=origin_project_uuid, dataset_fingerprint=dataset_fingerprint) or ""


def start_headless_sync(*, wal_path, **config):
    global _headless_worker
    worker = TrainingWalSyncWorker(client_factory=PortalTrainingClient, journal=TrainingSyncJournal(), wal_path=wal_path, **config)
    with _lock:
        old = _headless_worker
        if old:
            old.detach()
        worker.start(after=old._thread if old else None)
        _headless_worker = worker
    return True


def finish_headless_sync(*, final_status="completed", timeout=15.0):
    global _headless_worker
    with _lock:
        worker = _headless_worker
    if worker is None:
        return True
    status = worker.stop(final_status=final_status, timeout=timeout)
    if status.state != "finished":
        _log.warning("Portal drain incomplete (%s): %s", status.state, status.error_message)
        return False
    with _lock:
        if _headless_worker is worker:
            _headless_worker = None
    _log.info("Portal Training Board: %s (step %d)", status.portal_training_url, status.last_synced_step)
    return True


stop_headless_sync = finish_headless_sync


def cli_sync_run(*, path, training="", run_name="", fmt="auto"):
    try:
        with closing(PortalTrainingClient()) as client:
            availability = client.check_availability()
            if not availability.available:
                raise TrainingUnavailableError(availability.message or availability.reason)
            target = _destination(client, training.strip(), explicit=bool(training.strip()), create=False)
            result = client.import_run(path, training_id=target.id, training_title="" if target.id else target.title,
                                       run_name=run_name, fmt=fmt)
        training, run = result["training"], result["run"]
        print(f"Synced run '{run['name']}' ({run['id']}) -> {training.get('url') or training['id']}", flush=True)
        return 0
    except Exception as exc:
        print(f"Error: {redact(exc)}", file=sys.stderr, flush=True)
        return 1
