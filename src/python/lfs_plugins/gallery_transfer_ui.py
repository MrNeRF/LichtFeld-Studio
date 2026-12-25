# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared transfer measurements and presentation for gallery UI surfaces."""
from __future__ import annotations

import math
import time
from collections import deque
from functools import partial

from .asset_format import format_size
from .gallery_messages import localize_message, tr as gallery_tr

tr = partial(gallery_tr, prefix="gallery.transfer.")


def transfer_phase(job):
    status = job.get("status", "queued")
    if job.get("localUpdate", {}).get("state") == "failed":
        return "error"
    if job.get("settingsEnvironment", {}).get("state") == "preparing":
        return "downloading"
    if job.get("localUpdate", {}).get("interrupted"):
        return "interrupted"
    if job.get("localUpdate", {}).get("state") in ("preparing", "applying"):
        return "applying"
    if job.get("serverProcessing") and job.get("needsAttention"):
        return "processing"
    if status != "running":
        return "interrupted" if status == "paused" and job.get("interrupted") else status
    if job.get("serverProcessing"):
        return "processing"
    if job.get("preparation") and not job.get("packaged"):
        return "preparing"
    return "downloading" if job.get("kind") == "download" else "uploading"


class TransferEstimate:
    def __init__(self):
        self._key = None
        self._samples = deque()
        self._last_advance = 0.0

    def sample(self, jobs, stage, *, now=None):
        if (stage not in ("uploading", "downloading") or not jobs
                or any(j.get("total", 0) <= 0 or (j.get("kind") == "download") != (stage == "downloading") for j in jobs)):
            self._key = None
            self._samples.clear()
            return None, None
        now = time.monotonic() if now is None else now
        key = tuple((j["id"], j.get("kind"), j["total"], j["status"]) for j in jobs)
        done = sum(min(j["total"], max(0, j.get("completed", 0))) for j in jobs)
        samples = self._samples
        if key != self._key or (samples and done < samples[-1][1]):
            samples.clear()
            self._key = key
            self._last_advance = now
        if not samples or done > samples[-1][1]:
            samples.append((now, done))
            self._last_advance = now
            # Keep a complete interval when updates arrive once per multipart part.
            while len(samples) > 2 and samples[1][0] < now - 10.0:
                samples.popleft()
        elapsed = now - samples[0][0]
        transferred = done - samples[0][1]
        if elapsed < 1.0 or transferred <= 0 or now - self._last_advance > 30.0:
            return None, None
        speed = transferred / elapsed
        return speed, math.ceil((sum(j["total"] for j in jobs) - done) / speed)


def transfer_metrics(speed, remaining):
    if remaining is None:
        return gallery_tr("gallery.status.estimating", prefix="")
    minutes, seconds = divmod(remaining, 60)
    hours, minutes = divmod(minutes, 60)
    duration = f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"
    return gallery_tr("gallery.status.metrics", prefix="", speed=format_size(speed), remaining=duration)


_PROCESSING_STAGE_BY_MESSAGE = {
    "Waiting for the portal": "queued",
    "Assembling upload": "assembling",
    "Checking scene": "validating",
    "Publishing scene": "publishing",
    "Preparing viewing copy": "preparing_download",
}

_PROCESSING_STAGES = frozenset(_PROCESSING_STAGE_BY_MESSAGE.values())


def processing_detail(job):
    stage = job.get("processingStage") or _PROCESSING_STAGE_BY_MESSAGE.get(job.get("message", ""))
    if job.get("kind") == "download":
        stage = "preparing_download"
    if stage in _PROCESSING_STAGES:
        return tr("processing." + stage)
    return tr("processing.default")


def transfer_bytes_label(job, phase, done, total):
    if job.get("settingsOnly", False) or job.get("batchQueued"):
        return ""
    status = job.get("status", "queued")
    if status == "completed":
        return format_size(total) if total > 0 else ""
    if status == "canceled":
        return format_size(done) if done > 0 else ""
    if phase == "processing":
        if total <= 0:
            return ""
        if job.get("kind") == "download":
            return format_size(total)
        if 0 < done < total:
            return tr("bytes", done=format_size(done), total=format_size(total))
        return tr("uploaded_bytes", size=format_size(total))
    if phase == "preparing":
        if total <= 0:
            return ""
        if done <= 0:
            return format_size(total)
        return tr("bytes", done=format_size(done), total=format_size(total))
    return tr("bytes", done=format_size(done), total=format_size(total))


def _completed_scene_id(job, snapshot):
    if job.get("status") != "completed" or job.get("kind", "upload") == "download":
        return ""
    result = job.get("result")
    if isinstance(result, dict) and result.get("id"):
        return str(result["id"])
    link = (snapshot.get("links") or {}).get(job.get("project", ""))
    if isinstance(link, dict) and link.get("sceneId"):
        return str(link["sceneId"])
    return ""


def transfer_rows(snapshot, history_limit=30):
    from .gallery_actions import gallery_actions
    pending, history = [], []
    for job in snapshot.get("jobs", []):
        if job.get("retired"):
            continue
        status = job["status"]
        done, total = max(0, job.get("completed", 0)), max(0, job.get("total", 0))
        phase = transfer_phase(job)
        progress = 100 if status == "completed" else min(100, 100 * done / max(1, total))
        indeterminate = status == "running" and (phase in ("preparing", "processing") or total <= 0)
        phase_label = tr("phase." + phase)
        if status == "running" and not indeterminate:
            phase_label = gallery_tr("gallery.status.progress", prefix="", stage=phase_label, percent=int(progress))
        detail = gallery_tr("info.prepare_again") if job.get("requiresPreparation") else job.get("transferDetail", "")
        if phase == "processing" and not detail and not job.get("needsAttention"):
            detail = processing_detail(job)
        row = {"id": job["id"], "title": job.get("metadata", {}).get("title", "") or tr("title"),
               "direction": "↓" if job.get("kind") == "download" else "↑", "status": status,
               "bytes": transfer_bytes_label(job, phase, done, total),
               "phase": phase_label,
               "reason": localize_message(job.get("message", "")) if phase in ("error", "conflict", "paused", "interrupted") else "",
               "detail": detail,
               "requiresPreparation": bool(job.get("requiresPreparation")),
               "progress": progress, "progress_width": f"{35 if indeterminate else progress:.1f}%",
               "indeterminate": indeterminate,
               "pause_label": tr("action.stop_waiting") if phase == "processing" else tr("action.pause"),
               "can_open": bool(_completed_scene_id(job, snapshot)),
               "can_pause": status == "running",
               "can_resume": status in ("paused", "error", "queued") and job.get("retryable") is not False
                             and not job.get("batchQueued") and not snapshot.get("busy"),
               "can_cancel": status not in ("completed", "canceled")}
        checkpoint = job.get("checkpoint") or {}
        if job.get("kind", "upload") == "upload" and phase in ("error", "conflict", "paused", "interrupted") and checkpoint.get("uploadId"):
            reserved = checkpoint.get("reservedBytes")
            if reserved is None and not job.get("metadata", {}).get("replaceSceneId"):
                reserved = total
            detail = gallery_tr("info.reserves", size=format_size(reserved)) if reserved is not None else gallery_tr("info.reserves_unknown")
            row["detail"] = " ".join(filter(None, (row["detail"], detail)))
        elif phase == "error":
            from .gallery_storage import is_localized_storage_message, is_storage_error
            message = job.get("message", "")
            if (is_storage_error(message) or is_localized_storage_message(message)) and not job.get("preparedRemoved"):
                row["detail"] = gallery_tr("info.storage_retry")
        facts = dict(snapshot, job=job, activity=phase, freshness="diverged" if status == "conflict" else "unknown",
                     relationship="replaced" if job.get("handoffIntent") else "linked",
                     undoAvailable=job["id"] in snapshot.get("undoHistory", {}),
                     active=phase in ("uploading", "downloading", "preparing", "applying", "processing"),
                     state="completed" if status == "completed" else phase)
        actions = gallery_actions({}, facts)
        verbs = {action["id"] for action in actions if action["enabled"]}
        primary = actions[0] if actions else {}
        row.update(project=job.get("project", ""), can_pause="pause" in verbs,
                   can_resume=bool(verbs & {"resume", "retry", "keep_waiting", "replace_review"}), can_cancel="cancel" in verbs,
                   action=primary.get("id", ""), action_label=primary.get("label", ""),
                   can_resolve="resolve" in verbs, can_recover="open_recovery" in verbs, can_undo="undo" in verbs)
        (history if status in ("completed", "canceled") and phase not in ("applying", "interrupted", "error", "downloading") else pending).append(row)
    pending.sort(key=lambda row: {"running": 0, "queued": 1}.get(row["status"], 2))
    if snapshot.get("phase", "idle") != "idle":
        progress = snapshot.get("preparationProgress", 0)
        pending.insert(0, {"id": "native", "title": snapshot.get("operationTitle") or tr("title"),
            "direction": "↓" if snapshot["phase"] == "applying" else "↑", "status": "running",
            "bytes": "", "phase": tr("phase." + snapshot["phase"]), "reason": "", "detail": "",
            "progress": progress, "progress_width": f"{progress or 35:.1f}%", "indeterminate": not progress,
            "can_pause": False, "can_resume": False, "can_cancel": snapshot["phase"] != "applying"})
    failure = snapshot.get("preparationFailure")
    if failure:
        entry = dict(id=failure.get("project", ""), commit_uuid=failure.get("commitUuid", ""))
        actions = gallery_actions(entry, dict(snapshot, job=failure, activity="error"))
        retry = next((action for action in actions if action["id"] == "retry"), {})
        pending.insert(0, {"id": failure["id"], "title": failure.get("metadata", {}).get("title", "Gallery upload"),
            "direction": "↑", "status": "error", "bytes": "", "phase": tr("phase.error"),
            "reason": localize_message(failure.get("message", "Scene preparation failed.")), "detail": "",
            "progress": 0, "progress_width": "0%", "indeterminate": False,
            "can_pause": False, "can_resume": retry.get("enabled", False), "can_cancel": False,
            "project": failure.get("project", ""), "action": "retry", "action_label": retry.get("label", "")})
    if snapshot.get("batchQueued") and not any(j.get("batchQueued") for j in snapshot.get("jobs", [])):
        pending.append({"id": "batch-queue", "title": tr("batch", count=snapshot["batchQueued"]),
            "direction": "↑", "status": "queued", "bytes": "", "phase": tr("phase.queued"), "reason": "", "detail": "",
            "progress": 0, "progress_width": "0%", "indeterminate": False,
            "can_pause": False, "can_resume": False, "can_cancel": False})
    rows = pending + list(reversed(history))[:history_limit]
    for row in rows:
        for key, default in (("action", ""), ("action_label", ""), ("can_resolve", False), ("can_recover", False),
                             ("can_undo", False), ("can_open", False), ("pause_label", tr("action.pause")), ("project", "")):
            row.setdefault(key, default)
    return rows
