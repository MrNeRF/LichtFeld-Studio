# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture controller: unified Source -> Range -> Mask -> SLAM -> Train workflow."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
import math
import os
import re
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from _lfs_path_io import Path, logical_path
from typing import Any

import lichtfeld as lf

from ..rml_keys import native_key
from ..training_confirm import slam_project_blocked
from . import masks as mk
from . import preferences as prefs
from .people import PeopleMaskingMixin
from .camera_director import (
    CameraDirector,
    _rgb255,
    _smooth,
    _work_root,
    dataset_to_view,
    fmt_bytes,
    fmt_capture_date,
    fmt_clock,
)
from .extraction import Extraction, OUTPUT, kept_frame_intervals
from .handoff import (
    PATH_NODE,
    PREVIEW_NODE,
    SCENE_PUBLISH_INTERVAL_S,
    SLAM_STEPS,
    TRAIN_ITERATIONS,
    SlamHandoffMixin,
)

STAGES = ("capture.stage_source", "capture.stage_range", "capture.stage_mask", "capture.stage_slam",
          "capture.stage_dataset_export", "export.export")
MONO_FRAME_PREVIEW_MAX_DIM = 640
CAMERA_COLOR_PALETTE = (
    "#38BDF8",
    "#F59E0B",
    "#34D399",
    "#F472B6",
    "#A78BFA",
    "#FB7185",
    "#FACC15",
    "#2DD4BF",
    "#FB923C",
    "#818CF8",
)
CAMERA_COLOR_UNGROUPED = "#949EAD"
_NATURAL_TOKEN_RE = re.compile(r"(\d+)")


def _tr(key: str, default: str) -> str:
    try:
        val = lf.ui.tr(key)
        if val and val != key:
            return val
    except Exception:
        pass
    return default


def _natural_sort_key(path: str) -> list[tuple[int, Any]]:
    parts: list[tuple[int, Any]] = []
    for tok in _NATURAL_TOKEN_RE.split(path.lower()):
        if not tok:
            continue
        if tok.isdigit():
            parts.append((0, int(tok)))
        else:
            parts.append((1, tok))
    return parts


class CaptureController(PeopleMaskingMixin, SlamHandoffMixin):
    """Unified Capture state machine driving rail, timeline dock, and HUD."""

    review_preview_dim = 0

    def __init__(self, *, extracting: bool = False):
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="capture")
        self._scrub_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture-scrub")
        self._posted: list[Any] = []
        self._preview_analysis = None
        self._frame_lock = threading.Lock()
        self._pending_frame: tuple[lf.capture.CaptureSource, int, int, int] | None = None
        self._ready_frame: tuple[lf.capture.CaptureSource, int, int, int, lf.Tensor | None, lf.Tensor | None] | None = None
        self._frame_worker_busy = False
        self.camera = CameraDirector()
        self.rail_handle = None
        self.timeline_handle = None
        self.preview_handle = None
        self.timeline_doc = None
        self.rail_doc = None
        self._registered_hooks = False
        self._last_tick = 0.0
        self._last_toggle = 0.0
        self._last_mask_key = 0.0
        self._pointer_in_timeline = False
        self._cli_output_path = ""
        self._shutting_down = False
        self.extraction = Extraction()
        self.extraction.enabled = extracting
        prefix = "lfs.frame_extractor" if extracting else "lfs.capture"
        self.rail_panel_id = f"{prefix}_rail"
        self.timeline_panel_id = f"{prefix}_timeline"
        self.preview_panel_id = f"{prefix}_preview"
        self._mask_undo_scope = f"workspace:{self.rail_panel_id}"
        self.reset()

    def ensure_hooks(self) -> None:
        if self._registered_hooks:
            return
        self._registered_hooks = True
        try:
            lf.ui.add_tick_callback(self.tick)
        except Exception:
            pass
        try:
            lf.ui.add_key_handler(self.on_global_key)
        except Exception:
            pass

    def shutdown_hooks(self) -> None:
        self.extraction.cancel()
        if not self._registered_hooks:
            return
        self._registered_hooks = False
        try:
            lf.ui.remove_tick_callback(self.tick)
        except Exception:
            pass
        try:
            lf.ui.remove_key_handler(self.on_global_key)
        except Exception:
            pass

    def shutdown(self) -> None:
        """Synchronously stop active SLAM sessions, native mask jobs, SAM, and worker pools before GPU teardown."""
        def _warn(msg: str) -> None:
            log = getattr(lf, "log", None)
            if log is not None and hasattr(log, "warn"):
                log.warn(msg)

        self._shutting_down = True
        self.extraction.retain((), close_session=True)
        self._cancel_source_open()
        export_cancel = getattr(self, "dataset_export_cancel", None)
        if export_cancel is not None:
            export_cancel.set()
        self._cancel_pending_handoff()

        # Collect every active native mask job before clearing references so we can join them.
        native_mask_jobs: list[Any] = []
        people_range = getattr(self, "_people_range", None)
        if people_range is not None:
            for job in getattr(people_range, "completed", {}).values():
                if job is not None:
                    native_mask_jobs.append(job)
            if getattr(people_range, "job", None) is not None:
                native_mask_jobs.append(people_range.job)
        for job in getattr(self, "mask_range_jobs", {}).values():
            if job is not None:
                native_mask_jobs.append(job)
        op_job = getattr(self, "_operator_mask_job", None)
        if op_job is not None:
            native_mask_jobs.append(op_job)

        for fn_name in ("cancel_mask_range", "cancel_people", "invalidate_operator_mask"):
            fn = getattr(self, fn_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception as exc:
                    _warn(f"Capture shutdown {fn_name} failed: {exc}")

        seen_job_ids: set[int] = set()
        for job in native_mask_jobs:
            jid = id(job)
            if jid in seen_job_ids:
                continue
            seen_job_ids.add(jid)
            if hasattr(job, "cancel"):
                try:
                    job.cancel()
                except Exception as exc:
                    _warn(f"Capture shutdown native mask job cancel failed: {exc}")
            if hasattr(job, "wait"):
                try:
                    job.wait()
                except Exception as exc:
                    _warn(f"Capture shutdown native mask job wait failed: {exc}")

        cloud = getattr(self, "_jobs", {}).get("cloud")
        if cloud is not None:
            cloud.cancel()
        analysis, self._preview_analysis = self._preview_analysis, None
        if analysis is not None:
            analysis[1].cancel()

        session, self.session = self.session, None
        stop_future, self.slam_stop_future = self.slam_stop_future, None
        if session is not None and hasattr(session, "stop"):
            try:
                session.stop()
            except Exception as exc:
                _warn(f"Capture shutdown session.stop() failed: {exc}")
        if stop_future is not None:
            try:
                stop_future.result()
            except Exception as exc:
                _warn(f"Capture shutdown slam_stop_future failed: {exc}")

        sam = getattr(self, "sam", None)
        if sam is not None and hasattr(sam, "close"):
            try:
                sam.close()
                poll_fn = getattr(getattr(lf, "ui", None), "sam_preview_poll", None)
                if callable(poll_fn):
                    deadline = time.monotonic() + 2.0
                    while getattr(sam, "_closing", False) and time.monotonic() < deadline:
                        res = poll_fn()
                        phase = str((res or {}).get("phase", "idle")).lower() if res else "idle"
                        if phase == "idle":
                            sam._closing = False
                            sam.phase = "idle"
                            break
                        time.sleep(0.01)
            except Exception as exc:
                _warn(f"Capture shutdown SAM close failed: {exc}")

        self.shutdown_hooks()

        with self._frame_lock:
            self._pending_frame = None
            self._ready_frame = None
        scrub_pool, self._scrub_pool = getattr(self, "_scrub_pool", None), None
        if scrub_pool is not None:
            try:
                scrub_pool.shutdown(wait=True, cancel_futures=True)
            except Exception as exc:
                _warn(f"Capture shutdown _scrub_pool failed: {exc}")

        pool, self.pool = getattr(self, "pool", None), None
        if pool is not None:
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except Exception as exc:
                _warn(f"Capture shutdown pool failed: {exc}")

    def reset(self) -> None:
        self._cancel_source_open()
        export_cancel = getattr(self, "dataset_export_cancel", None)
        if export_cancel is not None:
            export_cancel.set()
        self._cancel_pending_handoff()
        cloud = getattr(self, "_jobs", {}).get("cloud")
        if cloud is not None:
            cloud.cancel()
        analysis, self._preview_analysis = self._preview_analysis, None
        if analysis is not None:
            analysis[1].cancel()
        with self._frame_lock:
            self._pending_frame = None
            self._ready_frame = None
        self.capture_path = ""
        self.resolved_slam_path = ""
        self.calibration_path = ""
        self._pending_calibration_path: str | None = None
        self.calibration_info: dict = {}
        self.calibration_error = ""
        self.dropped_mask_paths: list[str] = []
        self.dropped_mask_dirs: dict[int, list[str]] = {}
        self.lens_static_masks: dict[int, list[str]] = {}
        self._stashed_video_masks: dict[str, tuple[list[str], list[str]]] = {}
        self._mask_video_owner: dict[tuple[int, str], str] = {}
        self._static_mask_preview_cache: dict[int, tuple[Any, lf.Tensor | None]] = {}
        self._external_mask_error: str = ""
        self._static_mask_undo_labels: set[str] = set()
        self._open_preserved_masks: tuple[Any, list[tuple[str | None, str | None, int, list[str], list[str]]]] | None = None
        self.video_paths: list[str] = []
        self.clips: list[dict[str, Any]] = []
        self._clip_trims: dict[int, tuple[int, int]] = {}
        self._excluded_clips: set[int] = set()
        self._manual_exclusions: list[lf.capture.CaptureSpan] | None = None
        self._range_selection = None
        self._range_draft = {}
        self._range_draft_context = None
        self._range_editor_error = ""
        self.stage = 1
        self.status = {1: "empty", 2: "locked", 3: "locked", 4: "locked", 5: "locked"}
        self.source = None
        self.extraction.pre_mask = True
        self.source_kind = ""
        self.metadata: dict[str, Any] = {}
        self.lenses: list[dict[str, Any]] = []
        self.lens_count = 1
        self._timeline_lens = 0
        self.is_fisheye = False
        self.frame_count = 0
        self.duration = 0.0
        self.frame_times: list[float] = []
        self.odometry: dict[str, Any] | None = None
        self.sharpness: list[float] = []
        self.sharpness_progress = (0, 0)
        self.report: dict[str, Any] = {}
        self.error = ""
        self.loading = False
        self._jobs: dict[str, Any] = {}
        self.preview_cloud = False
        self.preview_bounds = None
        self.preview_point_count = 0
        self.playhead = 0.0
        self.frame = 0
        self.frame_preview_failed = False
        self._frame_preview_error_dismissed = False
        self.displayed: tuple[int, lf.Tensor | None, lf.Tensor | None] = (-1, None, None)
        self._displayed_lens_frames: tuple[int | None, int | None] = (None, None)

        # Canonical CaptureRange
        self.capture_range = lf.capture.CaptureRange()
        self.range_in = 0.0
        self.range_out = 0.0
        self.excluded: list[tuple[float, float]] = []
        self.suggestion: tuple[float, float] | None = None
        self.suggestion_accepted = False
        self.density = "all"

        # Timeline dock state
        self.timeline_mode = "range"
        self.timeline_visible = True
        self._applied_timeline: bool | None = None
        self.lanes_rev = 0
        self.range_rev = 0
        self._mask_review_frames: list[int] = []
        self._mask_review_revision = -1
        self.wells_rev = 0
        self.paint_rev = [0, 0]
        self.frame_preview_revision = 0

        # Unified Mask state (Stage 3) — all masks are CPU uint8 lf.Tensors
        self.mask_show = True
        self.mask_alpha = 0.55
        self.mask_presets = self._default_mask_presets(True)
        self.auto_operator_mask = True
        self._operator_mask_job = None
        self.operator_mask_status: dict[str, Any] = {}
        self.operator_mask_result_status: str = ""
        self._operator_mask_key = None
        self._operator_mask_continue: Any = None
        self._operator_mask_terminal_handled = False
        self._operator_mask_preview: list[lf.Tensor | None] = [None, None]
        self._operator_mask_preview_masks: list[lf.Tensor | None] = [None, None]
        self._operator_mask_preview_rev = 0
        self._operator_mask_job_preview_rev = 0
        self.circles: list[lf.Tensor | None] = [None, None]
        self.occluders: list[lf.Tensor | None] = [None, None]
        self.sam_single: dict[tuple[int, int], lf.Tensor] = {}
        self._reset_people_masking()
        self.sam = mk.SamBridge(os.path.join(_work_root(), "sam_frames"))
        self.sam_points: dict[tuple[int, int], list[tuple[float, float, bool]]] = {}
        self.sam_boxes: dict[tuple[int, int], tuple[float, float, float, float]] = {}
        self.sam_seeds: dict[int, tuple[int, int]] = {}
        self.sam_clip_enabled: dict[int, bool] = {}
        self.mask_range_jobs: dict[tuple[int, int], Any] = {}
        self.mask_range_status: dict[str, Any] = {}
        self._active_range_job: tuple[int, int] | None = None
        self.coverage = [
            {"rim": 0.0, "paint": 0.0, "sam": 0.0, "masked": 0.0},
            {"rim": 0.0, "paint": 0.0, "sam": 0.0, "masked": 0.0},
        ]
        self.mask_tool = "paint"
        self.brush_px = 16.0
        self.paint_scope = "static"
        self.static_paint: list[lf.Tensor | None] = [None, None]
        self.static_erase: list[lf.Tensor | None] = [None, None]
        self.clip_paint: dict[int, list[lf.Tensor | None]] = {}
        self.clip_erase: dict[int, list[lf.Tensor | None]] = {}
        self.frame_add: dict[tuple[int, int], lf.Tensor] = {}
        self.frame_erase: dict[tuple[int, int], lf.Tensor] = {}
        self.brush_cursor: tuple[int, float, float] | None = None
        self.brush_erase_override: bool | None = None
        self._stroke = None
        self._stroke_erase = False
        self._stroke_history = None
        self._mask_edit_identity = object()

        self._reset_tracking()
        self._reset_handoff()

    def _reset_tracking(self) -> None:
        # SLAM state (Stage 4)
        self.session = None
        self.publisher = None
        self.snap: dict[str, Any] = {}
        self.slam_fps: float = 30.0
        self.slam_no_dense: bool = False
        self.slam_ignore_sky: bool = True
        self.camera_color_mode: str = "default"
        self.slam_phase = "ready"
        self.slam_stop_future = None
        self.slam_work_directory_override = ""
        self.slam_revision = -1
        self.next_publish = 0.0
        self._last_slam_ui_touch = 0.0
        self.match_images: list[Any] = [None, None]
        self.match_ref_images: list[Any] = [None, None]
        self.match_source_frames: list[int | None] = [None, None]
        self.match_source_lenses: list[int] = [0, 1]
        self.match_lens_rev: list[int] = [0, 0]
        self.match_ref_rev: list[int] = [0, 0]
        self._last_preview_rev: list[int] = [0, 0]
        self._last_ref_rev: list[int] = [0, 0]
        self._step5_frustums_applied = False
        self._pending_proposed_camera_ids: list[int] | None = None
        self._proposed_cameras_deferred = False
        self.match_counts: list[tuple[int, int]] = [(0, 0), (0, 0)]
        self.hold_ref = False
        self.match_rev = 0
        self.kf_marks: list[tuple[float, int]] | tuple[tuple[float, int], ...] = []
        self.loop_marks: list[float] = []
        self.loop_arcs: list[tuple[float, float]] = []
        self.fit_trace: list[tuple[float, float, float]] | tuple[tuple[float, float, float], ...] = []
        self._worker_histories: dict[int, dict[str, Any]] = {}
        self._active_worker_key: int | None = None
        self._chase_coord_frame: tuple[bool, int] | None = None
        self._hovered_legend_bucket: int | None = None
        self._timeline_hover_time: float | None = None
        self._hovered_loop_arc: tuple[float, float] | None = None
        if hasattr(self.camera, "reset_state"):
            self.camera.reset_state()
        self.fit_unit = "cm"
        self.last_loops = 0
        self.slam_t0 = 0.0
        self.finished_at = 0.0
        self.track_done_at = 0.0
        self.collapse_state = "none"
        self._advanced = False
        self.chase = None
        self.render_mode_set = False
        self.voxel_unit = None
        self._last_auto_voxel_size: float | None = None
        self.peak: dict[str, int] = {}
        self.show_visuals = False
        self.color_mode = "live_rgb"
        self.visual_opts = {
            "scan_wavefront": True,
            "show_overlays": True,
            "show_trajectory_ribbon": True,
            "show_camera_frustum": True,
            "show_scan_beam": True,
            "show_active_landmarks": True,
            "show_sighting_rays": True,
            "show_loop_rings": True,
            "sparse_gap_fill": True,
            "show_slam_mask": True,
        }
        self.cutaway_mode = "auto"

    def _reset_handoff(self) -> None:
        # Stage 5 Handoff (switches straight into regular Training tab)
        self.handoff_phase = "locked"
        self.dataset_dir = ""
        self.export_future = None
        self.handoff_future = None
        self._handoff_frame_selection = None
        self._handoff_output_transform = None
        self._handoff_destination = None
        self._handoff_scene_generation = None
        self._handoff_session = None
        self._handoff_save_exported_dir = False
        self._handoff_load_epoch = None
        self._handoff_load_target = None
        self._handoff_had_scene_cameras = False
        self._handoff_exported_camera_masks = []
        self.dataset_export_cancel = None
        self.dataset_export_progress = None
        self._shown_export_progress = None
        self._export_has_undistort = False
        self.dataset_export_only = False
        self.dataset_export_format = "bin"
        self.dataset_export_undistort = False
        self.exact_operator_masks = False
        self.input_color = "auto"  # auto, original, hdr_to_sdr, builtin:<id> or a .cube path
        self.clip_input_colors: dict[str, str] = {}  # the same for clips that differ, by path
        self.color_revision: int = 0
        self.displayed_color_revision: int = 0
        self._pending_sam_preview: tuple[int, int] | None = None
        self._sam_preview_revision = 0
        self._hdr_runtime_available: bool | None = None
        self._sam_submit_color_revision: int = 0
        self._mask_range_color_revision: dict[tuple[int, int], int] = {}
        self.exported_dataset_dir = ""
        self.samples: list[dict[str, Any]] = []
        self.handoff_counts: dict[str, Any] = {}
        self.handoff_t = 0.0
        self.settle: dict[str, Any] | None = None
        self.final_bounds = None

        # Pre-dataset sharp & spatially clever frame selection (user-adjustable before Train 3DGS)
        self.frame_sel_sharp_only: bool = True
        self.frame_sel_min_sharpness_pct: float = 80.0
        self.frame_sel_spatial: bool = True
        self.frame_sel_overlap_only: bool = False
        self.frame_sel_max_overlap_pct: float = 70.0
        self.frame_sel_max_frames: int = 0
        self.frame_sel_export_fps: float = 2.0
        self._keyframes_by_clip: list[int] | None = None
        self.frame_proposal: dict[str, Any] | None = None
        self._proposal_future = None
        self._proposal_seq: int = 0
        self._proposal_inflight_seq: int = 0

    def touch(self, rail: bool = True, timeline: bool = True) -> None:
        if rail and self.rail_handle is not None:
            self.rail_handle.dirty_all()
        if timeline and self.timeline_handle is not None:
            self.timeline_handle.dirty_all()
        if timeline and getattr(self, "preview_handle", None) is not None:
            self.preview_handle.dirty_all()
        lf.ui.request_redraw()

    @staticmethod
    def palette() -> dict[str, Any]:
        p = lf.ui.theme().palette
        return {
            k: getattr(p, k)
            for k in (
                "primary", "primary_dim", "success", "warning", "error", "info",
                "text", "text_dim", "border", "surface", "surface_bright", "background",
            )
        }

    # ------------------------------------------------------------------ Stage 1: Source
    def recent_shelf(self) -> list[dict[str, str]]:
        rows = []
        for path in prefs.recent_captures():
            p = Path(path)
            thumb = ""
            is_folder = p.is_dir()
            if is_folder:
                cand = p / "Preview.jpg"
                if cand.is_file():
                    thumb = str(cand)
            rows.append({
                "path": path,
                "name": p.name or path,
                "meta": lf.ui.tr("projects.gallery.info.folder") if is_folder else (p.suffix.lstrip(".").upper() or lf.ui.tr("capture.tab_label")),
                "thumb": thumb,
            })
        return rows

    def _confirm_capture_project(self) -> bool:
        if self.extraction.enabled or not self._project_blocks_capture():
            return False
        if self.source is not None:
            self.error = lf.ui.tr("capture.err_slam_prepared_project_open")
            self.touch()
        else:
            tr = lf.ui.tr
            new_project = tr("menu.file.new_project")

            def confirm(button):
                if button == new_project and self._project_blocks_capture():
                    from ..file_menu import new_project_with_confirmation

                    new_project_with_confirmation()

            lf.ui.confirm_dialog(
                tr("capture.stage_source"), tr("capture.capture_requires_new_project"),
                [new_project, tr("common.cancel")], confirm,
            )
        return True

    def pick_folder(self) -> None:
        if self.source_change_blocked() or self._confirm_capture_project():
            return
        path = lf.ui.open_folder_dialog()
        if path:
            self.open(path)

    def pick_file(self) -> None:
        if self.source_change_blocked() or self._confirm_capture_project():
            return
        from . import pick_capture_paths

        picked = pick_capture_paths()
        if not picked:
            return
        self.open(picked if len(picked) > 1 else picked[0])

    def can_edit_videos(self) -> bool:
        return (self.source_kind == "video" and self.slam_phase in ("ready", "stopped", "error")
                and not self._append_video_error()
                and not self.source_change_blocked())

    def _append_video_error(self) -> str:
        if self.metadata.get("packed_fisheye_layout"):
            return "capture.packed_append_blocked"
        if self.metadata.get("equirectangular_tracking"):
            return "capture.err_panorama_source"
        return ""

    def add_videos(self) -> None:
        if self.can_edit_videos():
            from . import pick_capture_paths

            self.append_videos(pick_capture_paths())

    def add_video_folder(self) -> None:
        if not self.can_edit_videos():
            return
        path = lf.ui.open_folder_dialog()
        if path and self.can_edit_videos():
            self._probe_source_folder(lf.slam.discover_video_files, path, self._append_discovered_videos)

    def _append_discovered_videos(self, videos) -> None:
        if videos:
            self.append_videos(videos)
        else:
            self.error = lf.ui.tr("capture.folder_no_videos")

    def _probe_source_folder(self, probe, argument, accept) -> None:
        self.ensure_hooks()
        future = self.pool.submit(probe, argument)
        self._jobs["source_folder"] = (future, accept)
        self.loading = True
        self.error = ""
        future.add_done_callback(lambda _f: lf.ui.request_redraw())
        self.touch()

    def append_videos(self, picked: Sequence[str]) -> None:
        if not self.can_edit_videos():
            self.error = lf.ui.tr(self._append_video_error() or "capture.err_source_busy")
            self.touch()
            return
        existing = self._ordered_clip_paths()
        merged = list(existing)
        seen = {os.path.normcase(os.path.abspath(logical_path(path))) for path in existing}
        for path in picked:
            normalized = os.path.abspath(logical_path(path))
            key = os.path.normcase(normalized)
            if Path(normalized).suffix.lower() not in (".mcap", ".bag") and key not in seen:
                seen.add(key)
                merged.append(normalized)
        if merged != existing:
            self.open(merged if len(merged) > 1 else merged[0],
                      calibration_path=self.calibration_path, mask_paths=self.dropped_mask_paths,
                      video_paths_only=True)

    def _has_frame_mask_directory(self) -> bool:
        # External mask directories use global frame indices.
        if any(bool(v) for v in (getattr(self, "dropped_mask_dirs", None) or {}).values()):
            return True
        return any(Path(path).is_dir() for path in self.dropped_mask_paths)

    def can_reorder_videos(self) -> bool:
        return (self.stage == 1 and len(self.clips) > 1 and self.can_edit_videos()
                and not self._has_frame_mask_directory())

    def _ordered_clip_paths(self) -> list[str]:
        if self.clips:
            return [clip["path"] for clip in self.clips]
        return list(self.video_paths)

    def can_remove_video(self, index: int) -> bool:
        count = len(self.clips or self.video_paths)
        return (self.can_edit_videos() and 0 <= index < count
                and (index == count - 1 or not self._has_frame_mask_directory()))

    def move_video(self, source_index: int, target_index: int, *, on_commit=None) -> None:
        if not self.can_reorder_videos() or source_index == target_index:
            return
        paths = self._ordered_clip_paths()
        if not (0 <= source_index < len(paths) and 0 <= target_index < len(paths)):
            return
        paths.insert(target_index, paths.pop(source_index))
        kwargs = dict(calibration_path=self.calibration_path,
                      mask_paths=self.dropped_mask_paths, video_paths_only=True)
        if on_commit is not None:
            kwargs["on_commit"] = on_commit
        self.open(paths, **kwargs)

    def reorder_videos(self, order: list[int], *, on_commit=None) -> None:
        if not self.can_reorder_videos():
            return
        paths = self._ordered_clip_paths()
        if len(order) != len(paths) or sorted(order) != list(range(len(paths))):
            return
        reordered = [paths[i] for i in order]
        if reordered == paths:
            return
        kwargs = dict(calibration_path=self.calibration_path,
                      mask_paths=self.dropped_mask_paths, video_paths_only=True)
        if on_commit is not None:
            kwargs["on_commit"] = on_commit
        self.open(reordered, **kwargs)

    def remove_video(self, index: int) -> None:
        if not self.can_remove_video(index):
            return
        paths = self._ordered_clip_paths()
        del paths[index]
        if paths:
            self.open(paths if len(paths) > 1 else paths[0],
                      calibration_path=self.calibration_path, mask_paths=self.dropped_mask_paths,
                      video_paths_only=True)
        else:
            self.clear_source()

    def clear_source(self) -> None:
        if self.source is None:
            return

        self._confirm_source_change(self.close_capture)

    @staticmethod
    def _default_mask_presets(is_fisheye: bool) -> dict[str, bool]:
        return {"circle": is_fisheye, "rim": is_fisheye, "operator": False}

    def can_change_packed_layout(self) -> bool:
        return bool(self.packed_layout_choice())

    def packed_layout_choice(self) -> str:
        if self.source_kind != "video" or len(self.clips) != 1:
            return ""
        if self.metadata.get("assume_equirectangular"):
            return "side_by_side"
        return (self.metadata.get("packed_fisheye_layout")
                or self.metadata.get("packed_fisheye_candidate", ""))

    def change_packed_layout(self, layout: str, reverse: bool = False) -> None:
        packed_choice = self.packed_layout_choice()
        allowed = ("", packed_choice, "equirectangular") if packed_choice == "side_by_side" else ("", packed_choice)
        if not packed_choice or layout not in allowed:
            return
        reverse = bool(reverse and layout and layout != "equirectangular")
        current_layout = ("equirectangular" if self.metadata.get("assume_equirectangular")
                          else self.metadata.get("packed_fisheye_layout", ""))
        if (layout == current_layout
                and reverse == bool(self.metadata.get("reverse_packed_lenses", False))):
            return
        self._confirm_source_change(lambda: self._open_source(
            self.clips[0]["path"], 1, False, self._cli_output_path, "", (),
            False, packed_layout=layout, reverse_packed_lenses=reverse),
            has_source_assets=bool(
                self.calibration_path or self.dropped_mask_paths
                or getattr(self, "lens_static_masks", None)
                or getattr(self, "dropped_mask_dirs", None)
                or getattr(self, "_stashed_video_masks", None)
            ),
            warning_key="capture.packed_change_warning")

    def source_change_blocked(self) -> bool:
        return (self.loading or self.extraction.future is not None or self._people_range is not None or self.operator_mask_running()
                or self.slam_in_progress()
                or self.handoff_phase in ("exporting", "loading", "settling", "cancelling"))

    def _confirm_source_change(self, action, *, has_source_assets: bool = False,
                               warning_key: str = "exit_popup.unsaved_warning") -> None:
        source = self.source
        if self.source_change_blocked():
            self.error = lf.ui.tr("capture.err_source_busy")
            self.touch()
            return
        has_edits = source is not None and (
            has_source_assets or (self.slam_phase == "done" and self.handoff_phase != "handed_off")
            or self.range_in != 0.0 or self.range_out != self.duration or self.excluded or self.density != "all" or self.capture_range.clip_density
            or self.mask_presets != self._default_mask_presets(self.is_fisheye) or not self.auto_operator_mask
            or self.sam_clip_enabled or self.sam_single or self.sam_points or self.sam_boxes or self.mask_range_jobs
            or self._active_range_job is not None or self.clip_paint or any(x is not None for x in self.static_paint)
            or self.clip_erase or any(x is not None for x in self.static_erase)
            or self.frame_add or self.frame_erase
            or bool(getattr(self, "lens_static_masks", None))
            or bool(getattr(self, "dropped_mask_dirs", None))
            or bool(getattr(self, "_stashed_video_masks", None))
        )
        if not has_edits:
            action()
            return

        tr = lf.ui.tr
        discard = tr("exit_popup.discard")

        def confirm(button):
            if button == discard and self.source is source and not self.source_change_blocked():
                action()

        lf.ui.confirm_dialog(tr("capture.stage_source"), tr(warning_key),
                             [discard, tr("common.cancel")], confirm)

    def active_clip_index(self) -> int:
        if len(self.clips) <= 1:
            return 0
        if self.source is not None and hasattr(self.source, "clip_index_for_frame"):
            try:
                ci = int(self.source.clip_index_for_frame(int(self.frame)))
                return max(0, min(ci, len(self.clips) - 1))
            except Exception:
                pass
        for i, clip in enumerate(self.clips):
            start = int(clip.get("start_frame", 0))
            count = int(clip.get("frame_count", 0))
            if self.frame < start + count:
                return i
        return len(self.clips) - 1

    def review_clip_span(self, index=None):
        if self.timeline_mode not in ("range", "mask") or len(self.clips) <= 1:
            return None
        return self._clip_span(self.active_clip_index() if index is None else index)

    def _clip_span(self, index):
        if not 0 <= index < len(self.clips):
            return None
        clip = self.clips[index]
        first = int(clip["start_frame"])
        stop = min(len(self.frame_times), first + int(clip["frame_count"]))
        return (first, stop) if 0 <= first < stop else None

    def clip_is_excluded(self, index):
        return index in self._excluded_clips

    def clip_trim_frames(self, span):
        index = self.active_clip_index()
        if self.clip_is_excluded(index):
            return None
        return self._clip_trims.get(index, span)

    def range_intervals(self, index=None):
        """Return the canonical kept spans as half-open source frame intervals."""
        index = self.active_clip_index() if index is None else index
        if self.clip_is_excluded(index) or not self.frame_times:
            return ()
        first, stop = self.review_clip_span(index) or (0, len(self.frame_times))
        selection = self.capture_range
        return tuple(kept_frame_intervals(self.frame_times, selection,
                                          selection.kept_segments(self.duration), first, stop))

    def clip_kept_frames(self, span):
        first, stop = span
        while first < stop and not self.capture_range.is_time_kept(self.frame_times[first]):
            first += 1
        while first < stop and not self.capture_range.is_time_kept(self.frame_times[stop - 1]):
            stop -= 1
        return (first, stop) if first < stop else None

    def _mask_review_positions(self, index):
        if self._mask_review_revision != self.range_rev:
            time_range = self._copy_capture_range(timing_only=True)
            self._mask_review_frames = (
                self._select_frames_for_lens(self.source, time_range, self._active_timeline_lens())
                if self.source is not None
                else []
            )
            self._mask_review_revision = self.range_rev
        span = self._clip_span(index) if self.clips else (0, len(self.frame_times))
        if span is None:
            return 0, 0
        first = bisect_left(self._mask_review_frames, span[0])
        return first, bisect_left(self._mask_review_frames, span[1], lo=first)

    def mask_review_span(self, index=None):
        first, stop = self._mask_review_positions(self.active_clip_index() if index is None else index)
        if first < stop:
            return self._mask_review_frames[first], self._mask_review_frames[stop - 1] + 1
        return None

    def mask_frame_is_kept(self, frame: int) -> bool:
        return (0 <= frame < len(self.frame_times)
                and self.capture_range.is_time_kept(self.frame_times[frame]))

    def mask_review_frame(self, frame: int, index: int, direction: int = 0) -> int | None:
        first, stop = self._mask_review_positions(index)
        if first == stop:
            return None
        frames = self._mask_review_frames
        pos = bisect_left(frames, frame, lo=first, hi=stop)
        if pos == first:
            return frames[first]
        if pos == stop:
            return frames[stop - 1]
        left, right = frames[pos - 1], frames[pos]
        if frame == right or direction > 0:
            return right
        if direction < 0:
            return left
        t = self.frame_times[frame]
        return left if t - self.frame_times[left] <= self.frame_times[right] - t else right

    def _frame_boundary(self, index):
        if index <= 0:
            return 0.0
        if index >= len(self.frame_times):
            return self.duration
        return (self.frame_times[index - 1] + self.frame_times[index]) / 2.0

    def _use_clip_exclusions(self):
        # Keep the canonical range shared by masks, SLAM and export. Convert
        # any older global trim to frame-safe exclusions before editing a clip.
        rng = self.capture_range
        out_time = rng.out_time if rng.out_time >= 0.0 else self.duration
        if rng.in_time == 0.0 and out_time == self.duration:
            return
        first = bisect_left(self.frame_times, rng.in_time - 1e-6)
        stop = bisect_right(self.frame_times, out_time + 1e-6)
        rng.in_time, rng.out_time = 0.0, self.duration
        if first > 0:
            rng.exclude_span(0.0, self._frame_boundary(first), self.duration)
        if stop < len(self.frame_times):
            rng.exclude_span(self._frame_boundary(stop), self.duration, self.duration)

    def _copy_excluded_spans(self):
        # The binding exposes span elements by reference to the native vector.
        return [lf.capture.CaptureSpan(span.start, span.end)
                for span in self.capture_range.excluded_spans]

    def _begin_clip_edits(self):
        if self._manual_exclusions is None:
            self._use_clip_exclusions()
            self._manual_exclusions = self._copy_excluded_spans()

    def _apply_clip_edits(self):
        if self._manual_exclusions is None:
            return
        spans = list(self._manual_exclusions)
        for index in tuple(self._clip_trims.keys() | self._excluded_clips):
            span = self._clip_span(index)
            if span is None:
                self._clip_trims.pop(index, None)
                self._excluded_clips.discard(index)
                continue
            first, stop = span
            if index in self._excluded_clips:
                spans.append(lf.capture.CaptureSpan(self._frame_boundary(first), self._frame_boundary(stop)))
                continue
            begin, end = self._clip_trims[index]
            for a, b in ((first, begin), (end, stop)):
                if a < b:
                    spans.append(lf.capture.CaptureSpan(self._frame_boundary(a), self._frame_boundary(b)))
        self.capture_range.excluded_spans = spans
        self.capture_range.normalize(self.duration)

    def _edit_manual_range(self, operation, *args):
        if self._manual_exclusions is None:
            operation(*args)
            return
        self.capture_range.excluded_spans = self._manual_exclusions
        try:
            operation(*args)
            self._manual_exclusions = self._copy_excluded_spans()
        finally:
            self._apply_clip_edits()
            self.capture_range.normalize(self.duration)

    def toggle_clip_exclusion(self, index):
        if self.loading or self.stage != 2 or not 0 <= index < len(self.clips):
            return
        if self.review_clip_span(index) is None:
            return
        previous_color = self._color_plan()
        self._begin_clip_edits()
        if index in self._excluded_clips:
            self._excluded_clips.remove(index)
        else:
            self._excluded_clips.add(index)
        self._apply_clip_edits()
        self._sync_range_fields()
        self._apply_color_change(previous_color)

    def set_clip_edge(self, edge, seconds, clip_index=None):
        if self.loading or self.stage != 2:
            return
        index = self.active_clip_index() if clip_index is None else int(clip_index)
        span = self.review_clip_span(index)
        if span is None:
            (self.set_in if edge == "in" else self.set_out)(seconds)
            return
        if index in self._excluded_clips:
            return
        first, stop = span
        begin, end = self._clip_trims.get(index, span)
        frame = min(stop - 1, max(first, int(self.source.nearest_frame(self._active_timeline_lens(), seconds))))
        if edge == "in":
            begin = min(frame, end - 1)
        else:
            end = max(frame + 1, begin + 1)
        self.set_clip_trim(index, begin, end)

    def set_clip_trim(self, index, begin, end):
        """Apply a half-open frame interval in the shared timeline."""
        if self.loading or self.stage != 2 or self.clip_is_excluded(index):
            return
        span = self.review_clip_span(index)
        first, stop = span or (0, len(self.frame_times))
        if not first <= begin < end <= stop:
            return
        if span is None:
            self.capture_range.in_time = self.frame_times[begin]
            self.capture_range.out_time = self.frame_times[end - 1] if end < stop else self.duration
            self.capture_range.normalize(self.duration)
        else:
            self._begin_clip_edits()
            self._clip_trims[index] = (begin, end)
            self._apply_clip_edits()
        self._sync_range_fields()
        self.touch()

    def can_edit_range_intervals(self):
        return (self.stage == 2 and not self.loading and self.extraction.future is None and self.source is not None
                and bool(self.frame_times) and not self.clip_is_excluded(self.active_clip_index()))

    def selected_range_interval(self):
        intervals = self.range_intervals()
        selected = self._range_selection
        if selected and selected[:2] == (self.source, self.active_clip_index()) and selected[2] in intervals:
            return selected[2]
        return intervals[0] if len(intervals) == 1 else None

    def select_range_interval(self, interval, *, seek=True, keep_draft=False):
        if not self.can_edit_range_intervals() or interval not in self.range_intervals():
            return
        self._range_selection = (self.source, self.active_clip_index(), interval)
        if not keep_draft:
            self._range_draft.clear()
            self._clear_range_editor_error()
        if seek:
            self.seek(self.frame_times[interval[0]])
        self.touch()

    def range_draft(self):
        context = (self.source, self.active_clip_index(), self.range_rev, self.stage)
        if context != self._range_draft_context:
            self._range_draft.clear()
            self._clear_range_editor_error()
            self._range_draft_context = context
        return self._range_draft

    def range_draft_edge(self, end):
        if not self.can_edit_range_intervals():
            return ""
        draft = self.range_draft()
        if end in draft:
            return draft[end]
        first, stop = self.review_clip_span() or (0, len(self.frame_times))
        begin, until = self.selected_range_interval() or (first, stop)
        return str((until if end else begin + 1) - first)

    def _clear_range_editor_error(self):
        if self._range_editor_error and self.error == self._range_editor_error:
            self.error = ""
        self._range_editor_error = ""

    def _set_range_editor_error(self, message):
        self._range_editor_error = self.error = message
        self.touch()

    def can_add_range_draft(self):
        draft = self.range_draft()
        return bool(draft) and (len(draft) == 2 or self.selected_range_interval() is not None)

    def can_reset_range_intervals(self):
        first, stop = self.review_clip_span() or (0, len(self.frame_times))
        return self.range_intervals() != ((first, stop),) or bool(self.range_draft())

    def set_range_draft_edge(self, end, value=None):
        if not self.can_edit_range_intervals():
            return
        draft = self.range_draft()
        first, stop = self.review_clip_span() or (0, len(self.frame_times))
        if value is None:
            frame = int(self.source.nearest_frame(self._active_timeline_lens(), self.playhead))
            if not first <= frame < stop:
                self._set_range_editor_error(lf.ui.tr("video_extractor.playhead_outside_clip"))
                return
            value = str(frame - first + 1)
        draft[end] = str(value)
        self._clear_range_editor_error()
        self.touch()

    def apply_range_draft(self, operation):
        if not self.can_edit_range_intervals():
            return
        first, stop = self.review_clip_span() or (0, len(self.frame_times))
        if operation == "reset":
            if self.range_intervals() != ((first, stop),):
                self.set_range_interval(self.active_clip_index(), None, (first, stop))
            self._range_draft.clear()
            self._clear_range_editor_error()
            self.touch()
            return
        selected = self.selected_range_interval()
        draft = self.range_draft()
        if (not draft or (operation == "cut" and len(draft) != 2)
                or (operation == "add" and not self.can_add_range_draft())
                or (operation == "apply" and selected is None)):
            return
        try:
            begin = first + int(self.range_draft_edge(False)) - 1
            until = first + int(self.range_draft_edge(True))
            if not first <= begin < until <= stop:
                raise ValueError
        except ValueError:
            self._set_range_editor_error(lf.ui.tr("capture.range_editor_invalid").format(count=stop - first))
            return
        self._clear_range_editor_error()
        interval = (begin, until)
        if operation == "cut":
            self.set_range_interval(self.active_clip_index(), interval, None)
        elif operation in ("add", "apply"):
            self.set_range_interval(self.active_clip_index(), selected if operation == "apply" else None, interval)
        else:
            return
        self._range_draft.clear()
        self.touch()

    def set_range_edge_at_playhead(self, edge):
        """Set the edge of the interval containing (or adjacent to) the playhead."""
        index = self.active_clip_index()
        span = self.review_clip_span(index)
        intervals = self.range_intervals(index)
        if not self.excluded or (span is not None and intervals == (self.clip_trim_frames(span),)):
            self.set_clip_edge(edge, self.playhead)
            return
        if not intervals or self.source is None:
            return
        first, stop = span or (0, len(self.frame_times))
        frame = min(stop - 1, max(first, int(self.source.nearest_frame(self._active_timeline_lens(), self.playhead))))
        if edge == "in":
            old = next((interval for interval in intervals if frame < interval[1]), intervals[-1])
            new = min(frame, old[1] - 1), old[1]
        else:
            old = next((interval for interval in reversed(intervals) if frame >= interval[0]), intervals[0])
            new = old[0], max(old[0] + 1, frame + 1)
        self.set_range_interval(index, old, new)

    def set_range_interval(self, index, old, new):
        """Edit one frame-aligned interval without changing the other clips."""
        if self.loading or self.extraction.future is not None or self.stage != 2 or self.source is None or self.clip_is_excluded(index):
            return False
        if self.clips and not 0 <= index < len(self.clips):
            return False
        first, stop = self.review_clip_span(index) or (0, len(self.frame_times))
        for interval in (old, new):
            if interval is not None and not first <= interval[0] < interval[1] <= stop:
                return False
        if old == new:
            return False
        if old is not None and new is None:
            intervals = self.range_intervals(index)
            if intervals and all(old[0] <= begin and end <= old[1] for begin, end in intervals):
                self._set_range_editor_error(lf.ui.tr("capture.range_keep_one_frame"))
                return False
        self._begin_clip_edits()
        trim = self._clip_trims.get(index)

        def replace():
            self._use_clip_exclusions()
            # Fold the old outer trim into the canonical exclusions before
            # restoring or shortening a disjoint interval.
            if trim is not None:
                for a, b in ((first, trim[0]), (trim[1], stop)):
                    if a < b:
                        self.capture_range.exclude_span(self._frame_boundary(a), self._frame_boundary(b), self.duration)
            if old:
                self.capture_range.exclude_span(self._frame_boundary(old[0]), self._frame_boundary(old[1]), self.duration)
            if new:
                self.capture_range.restore_span(self._frame_boundary(new[0]), self._frame_boundary(new[1]))
            self._clip_trims.pop(index, None)

        self._edit_manual_range(replace)
        self._sync_range_fields()
        suggestion = getattr(self, "suggestion", None)
        if getattr(self, "suggestion_accepted", False) and suggestion is not None:
            a, b = max(0.0, suggestion[0]), min(self.duration, suggestion[1])
            self.suggestion_accepted = any(
                s <= a + 1e-6 and e >= b - 1e-6 for s, e in self.excluded
            )
        self._range_selection = None
        self._range_draft.clear()
        if new and index == self.active_clip_index():
            selected = next((span for span in self.range_intervals(index) if span[0] <= new[0] < span[1]), None)
            if selected:
                self._range_selection = (self.source, index, selected)
        self.touch()
        return True

    def review_frame_counts(self) -> tuple[int, int]:
        span = self.review_clip_span()
        if span is None:
            return self.kept_count() if self.frame_count else 0, self.frame_count
        first, stop = span
        return sum(first <= frame < stop for frame in self.kept_indices()), stop - first

    def _refresh_calibration(self) -> None:
        self.calibration_info = {}
        self.calibration_error = ""
        if self.calibration_path and self.source is not None and not self.loading:
            if self.metadata.get("equirectangular_tracking"):
                self.calibration_error = lf.ui.tr("capture.err_panorama_source")
                return
            if self.metadata.get("packed_fisheye_layout"):
                try:
                    self.source._validate_packed_calibration(self.calibration_path)
                except (RuntimeError, ValueError) as error:
                    self.calibration_error = str(error)
                return
            paths = self.video_paths or [self.resolved_slam_path or self.capture_path]
            try:
                info = lf.slam._resolve_rig_calibration(self.calibration_path, paths)
                if info and self.lens_count != 1:
                    self.calibration_error = lf.ui.tr("capture.err_rig_source")
                else:
                    self.calibration_info = info
            except Exception as error:
                self.calibration_error = str(error)

    def _apply_calibration_change(self, path: str) -> None:
        old_target_count = self.mask_target_count()
        old_preserved = self._capture_preserved_external_masks()
        self.calibration_path = path
        self._refresh_calibration()
        self._reconcile_external_masks_after_calibration_change(old_target_count, old_preserved)

    def set_calibration(self, path: str) -> None:
        if (self._people_range is not None or self.slam_in_progress()
                or self.handoff_phase in ("exporting", "loading", "settling", "cancelling")):
            self.error = lf.ui.tr("capture.err_source_busy")
            self.touch()
            return
        path = os.path.abspath(logical_path(str(path))) if str(path).strip() else ""
        if self.loading:
            self._pending_calibration_path = path
        else:
            self._apply_calibration_change(path)
        self.touch()

    def display_calibration_path(self) -> str:
        return self.calibration_path if self._pending_calibration_path is None else self._pending_calibration_path

    def calibration_mapping(self) -> str:
        paths = self.video_paths or [self.resolved_slam_path or self.capture_path]
        names = [os.path.basename(path) for path in paths]
        folded_names = [name.casefold() for name in names]
        labels = [path if folded_names.count(name.casefold()) > 1 else name
                  for path, name in zip(paths, names)]
        return "\n".join(f"{camera} -> {label}"
                         for camera, label in zip(self.calibration_info.get("cameras", ()), labels))

    def open(self, path: str | Sequence[str], *, initial_stage: int = 1, auto_start: bool = False,
             output_path: str = "", calibration_path: str = "",
             mask_paths: Sequence[str] = (), video_paths_only: bool = False,
             append_videos: bool = False, on_commit=None) -> None:
        # Allow dropping calibration JSON and/or mask files onto an already-loaded Capture session
        # without resetting the active video list.
        has_primary = bool(path) if not isinstance(path, (list, tuple)) else any(str(p).strip() for p in path)
        if not has_primary:
            if not self.capture_path:
                if calibration_path:
                    self.set_calibration(calibration_path)
                if mask_paths:
                    first_mask = next((str(mp).strip() for mp in mask_paths if str(mp).strip()), "")
                    self.error = lf.ui.tr("capture.err_mask_load_failed").format(
                        path=Path(first_mask).name if first_mask else ""
                    )
                    self.touch()
                return
            if mask_paths and (
                self.source_change_blocked()
                or not self.can_edit_static_masks()
            ):
                self.error = lf.ui.tr("capture.err_source_busy")
                self.touch()
                return
            if calibration_path:
                self.set_calibration(calibration_path)
            if mask_paths:
                self._ingest_dropped_mask_paths(mask_paths, record_undo=True)
                self.touch()
            return

        paths = tuple(path) if isinstance(path, (list, tuple)) else path
        masks = tuple(mask_paths or ())

        def accept(bundle=None):
            if (bundle and bundle["videos"] and bundle["is_clean_slam_drop"] and
                    not (bundle["mcap"] or bundle["image_sequences"] or bundle["calibration"] or bundle["masks"])):
                if append_error := self._append_video_error():
                    self.error = lf.ui.tr(append_error)
                    self.touch()
                    return
                self.append_videos(bundle["videos"])
                return
            # Video list edits reopen the composite source. Extract Video Frames
            # enters at Range. Neither operation requires starting SLAM.
            requires_project = auto_start or (initial_stage == 1 and not video_paths_only)
            if has_primary and requires_project and self._confirm_capture_project():
                return
            if on_commit is not None:
                self._confirm_source_change(
                    lambda: self._open_source(paths, initial_stage, auto_start, output_path, calibration_path, masks,
                                              video_paths_only, bundle, on_commit=on_commit)
                )
            else:
                self._confirm_source_change(
                    lambda: self._open_source(paths, initial_stage, auto_start, output_path, calibration_path, masks,
                                              video_paths_only, bundle)
                )

        if append_videos and has_primary and not (auto_start or calibration_path or mask_paths):
            append_error = self._append_video_error()
            can_probe_single_source = (
                self.source_kind == "video" and self.slam_phase in ("ready", "stopped", "error")
                and bool(append_error)
                and not self.source_change_blocked()
            )
            if self.can_edit_videos() or can_probe_single_source:
                classify_fn = getattr(getattr(lf, "slam", None), "classify_capture_drop", None)
                if callable(classify_fn):
                    candidates = [paths] if isinstance(paths, str) else list(paths)
                    self._probe_source_folder(classify_fn, candidates, accept)
                    return
                if can_probe_single_source:
                    self.error = lf.ui.tr(append_error)
                    self.touch()
                    return
        accept()

    def _open_source(self, path, initial_stage, auto_start, output_path, calibration_path, mask_paths,
                     video_paths_only, bundle=None, *, on_commit=None,
                     packed_layout="", reverse_packed_lenses=False) -> None:
        self.ensure_hooks()

        resolved_calib = os.path.abspath(logical_path(str(calibration_path))) if str(calibration_path or "").strip() else ""
        resolved_masks: list[str] = [
            os.path.abspath(logical_path(str(mp)))
            for mp in (mask_paths or ())
            if str(mp).strip()
        ]

        multi_paths: list[str] = []
        classify_fn = getattr(getattr(lf, "slam", None), "classify_capture_drop", None)
        if not isinstance(path, (list, tuple)):
            single_norm = os.path.abspath(logical_path(str(path)))
            if not video_paths_only and callable(classify_fn) and Path(single_norm).is_dir():
                try:
                    if bundle is None:
                        bundle = classify_fn([single_norm]) or {}
                    b_videos = list(bundle.get("videos", []) or [])
                    if b_videos:
                        path = [single_norm]
                except Exception:
                    pass
        if isinstance(path, (list, tuple)):
            raw_list = [str(p) for p in path if str(p).strip()]
            if not raw_list:
                return
            # Automatically classify mixed multi-camera drops and single capture directories
            # (videos + calibration JSON + masks + folders).
            single_dir_drop = len(raw_list) == 1 and Path(os.path.abspath(logical_path(raw_list[0]))).is_dir()
            if not video_paths_only and callable(classify_fn) and (len(raw_list) > 1 or single_dir_drop):
                try:
                    if bundle is None:
                        bundle = classify_fn(raw_list) or {}
                    if not resolved_calib and bundle.get("calibration"):
                        resolved_calib = os.path.abspath(logical_path(str(bundle["calibration"])))
                    classified_masks: list[str] = []
                    for mp in bundle.get("masks", []) or []:
                        nmp = os.path.abspath(logical_path(str(mp)))
                        if nmp not in classified_masks:
                            classified_masks.append(nmp)
                    b_videos = list(bundle.get("videos", []) or [])
                    b_mcap = list(bundle.get("mcap", []) or [])
                    b_seq = list(bundle.get("image_sequences", []) or [])
                    if len(b_mcap) > 1 or (b_mcap and (b_videos or b_seq)):
                        self.error = (
                            "Multiple LiDAR rig recordings or mixed video and LiDAR captures cannot be opened together; "
                            "select a single capture folder or recording file."
                        )
                        if self.source is None:
                            self.status[1] = "error"
                        self.touch()
                        return
                    if b_videos:
                        # Keep explicit selections (including videos discovered inside dropped
                        # folders) in timeline drop order. The classifier naturally sorts sources
                        # and permutes 1:1 classifier-derived masks to match; apply the inverse
                        # permutation ONLY to classified_masks, never to caller-supplied mask_paths.
                        order: dict[str, int] = {}
                        drop_dirs: list[tuple[str, int]] = []
                        for i, p in enumerate(raw_list):
                            abs_p = os.path.abspath(logical_path(p))
                            norm_p = os.path.normcase(abs_p)
                            order.setdefault(norm_p, i)
                            if Path(abs_p).is_dir():
                                drop_dirs.append((norm_p, i))
                        drop_dirs.sort(key=lambda item: len(item[0]), reverse=True)

                        def _source_drop_order(video_path: str) -> int:
                            nv = os.path.normcase(os.path.abspath(logical_path(video_path)))
                            if nv in order:
                                return order[nv]
                            for dir_norm, dir_idx in drop_dirs:
                                try:
                                    if os.path.commonpath([dir_norm, nv]) == dir_norm:
                                        return dir_idx
                                except ValueError:
                                    continue
                            return len(order)

                        perm = sorted(range(len(b_videos)), key=lambda idx: _source_drop_order(b_videos[idx]))
                        raw_list = [b_videos[idx] for idx in perm]
                        if len(b_videos) > 1 and classified_masks:
                            explicit_classified = [
                                m for m in classified_masks
                                if os.path.normcase(os.path.abspath(logical_path(m))) in order
                            ]
                            discovered_classified = [
                                m for m in classified_masks
                                if os.path.normcase(os.path.abspath(logical_path(m))) not in order
                            ]
                            if len(explicit_classified) == len(b_videos):
                                explicit_classified = [explicit_classified[idx] for idx in perm]
                            if not explicit_classified and len(discovered_classified) == len(b_videos):
                                discovered_classified = [discovered_classified[idx] for idx in perm]
                            classified_masks = explicit_classified + discovered_classified
                    elif b_mcap:
                        raw_list = b_mcap
                    elif b_seq:
                        raw_list = b_seq
                    for nmp in classified_masks:
                        if nmp not in resolved_masks:
                            resolved_masks.append(nmp)
                except Exception:
                    pass
            if len(raw_list) == 1:
                norm = os.path.abspath(logical_path(raw_list[0]))
            else:
                seen_multi: set[str] = set()
                rig_containers: list[str] = []
                for item in raw_list:
                    n = os.path.abspath(logical_path(item))
                    if not Path(n).exists():
                        self.error = lf.ui.tr("capture.err_not_found").format(path=n)
                        if self.source is None:
                            self.status[1] = "error"
                        self.touch()
                        return
                    if Path(n).suffix.lower() in (".mcap", ".bag"):
                        if n not in seen_multi:
                            seen_multi.add(n)
                            rig_containers.append(n)
                        continue
                    if n not in seen_multi:
                        seen_multi.add(n)
                        multi_paths.append(n)
                if len(rig_containers) > 1 or (rig_containers and multi_paths):
                    self.error = (
                        "Multiple LiDAR rig recordings cannot be opened together; "
                        "select a single capture folder or recording file."
                    )
                    if self.source is None:
                        self.status[1] = "error"
                    self.touch()
                    return
                if not multi_paths:
                    norm = rig_containers[0] if rig_containers else os.path.abspath(logical_path(raw_list[0]))
                elif len(multi_paths) == 1:
                    norm = multi_paths[0]
                    multi_paths = []
                else:
                    norm = multi_paths[0]
        else:
            norm = os.path.abspath(logical_path(str(path)))

        if not multi_paths and not Path(norm).exists():
            self.error = lf.ui.tr("capture.err_not_found").format(path=norm)
            if self.source is None:
                self.status[1] = "error"
            self.touch()
            return

        if self.source is None:
            resolved_calib = resolved_calib or self.calibration_path
            if self._pending_calibration_path is not None:
                # A standalone choice during discovery is newer than the opening request.
                resolved_calib = self._pending_calibration_path
            self.close_capture()
            self.calibration_path = resolved_calib
            self.capture_path = norm
            self.status[1] = "busy"
        self.loading = True
        self.error = ""

        try:
            lf.ui.set_main_panel_active_tab(self.rail_panel_id)
            if not self.extraction.enabled:
                lf.ui.set_panel_enabled(self.timeline_panel_id, True)
                lf.ui.set_bottom_dock_collapsed(False)
                lf.ui.activate_bottom_dock_tab(self.timeline_panel_id)
                self._applied_timeline = True
        except Exception:
            pass

        previous = self.source if video_paths_only and self.source_kind == "video" else None
        removed_index = None
        if previous is not None:
            current_paths = self._ordered_clip_paths()
            next_paths = multi_paths or [norm]
            if len(current_paths) == len(next_paths) + 1:
                index = next((i for i, (old, new) in enumerate(zip(current_paths, next_paths))
                              if old != new), len(next_paths))
                if current_paths[index + 1:] == next_paths[index:]:
                    removed_index = index

        self._cancel_source_open()
        cancellation = self._source_open_cancel = lf.capture.OpenCancellation()

        # The selected colors stay with their recording; an unrelated one starts on Automatic.
        known_paths = {self.capture_path, *self._ordered_clip_paths()} if self.source is not None else set()
        opening_input_color = "auto" if known_paths.isdisjoint(multi_paths or [norm]) else self.input_color
        opening_clip_colors = dict(self.clip_input_colors)

        def _open_job():
            if packed_layout == "equirectangular":
                src = lf.capture._open_equirectangular(norm, cancellation=cancellation)
            elif packed_layout:
                src = lf.capture._open_packed_fisheye(norm, packed_layout, reverse_packed_lenses)
            elif removed_index is not None:
                src = previous.without_video(removed_index, cancellation=cancellation)
            elif previous is not None and multi_paths and callable(getattr(previous, "with_videos", None)):
                src = previous.with_videos(multi_paths, cancellation=cancellation)
            else:
                options = {"index_variable_rate": True} if self.extraction.enabled else {}
                src = lf.capture.open(multi_paths or norm, cancellation=cancellation, **options)
            meta = src.metadata() or {}
            lenses = src.lenses() or []
            timeline_lens = self._select_timeline_lens(src)
            times = [float(t) for t in src.frame_times(timeline_lens)]
            vpaths = list(getattr(src, "video_paths", []) or multi_paths)
            clips = list(src.clips()) if hasattr(src, "clips") else []
            if meta.get("packed_fisheye_layout"):
                for clip in clips:
                    clip["packed_fisheye_layout"] = meta["packed_fisheye_layout"]
                    clip["reverse_packed_lenses"] = meta["reverse_packed_lenses"]
            elif meta.get("assume_equirectangular") and len(clips) == 1:
                clips[0]["assume_equirectangular"] = True
            opened_color = self._color_plan_for(
                *self._selections_for_clips(opening_input_color, opening_clip_colors, clips),
                str(src.kind).split(".")[-1].lower(), meta, clips)
            set_color = getattr(src, "set_color_options", None)
            if callable(set_color):
                set_color(**self._color_arguments(opened_color))
            odo = src.odometry()
            if odo is not None:
                odo["times_s"] = [float(t) for t in odo.get("times_s", [])]
                odo["speeds_mps"] = [float(v) for v in odo.get("speeds_mps", [])]
                odo["positions_dataset"] = [tuple(map(float, p)) for p in odo.get("positions_dataset", [])]
            first = self._decode_frame_preview(src, 0)
            candidate = meta.get("packed_fisheye_candidate")
            if candidate and first[0] is not None:
                try:
                    meta["packed_fisheye_suggested"] = self._looks_like_packed_fisheye(first[0], candidate)
                except (AttributeError, IndexError, TypeError, ValueError, RuntimeError):
                    # An optional hint must not reject an otherwise usable source.
                    meta["packed_fisheye_suggested"] = False
            resolved = norm
            if not multi_paths:
                try:
                    resolved = lf.slam.resolve_capture_path(norm) or norm
                except Exception:
                    pass
            rep = meta if meta else {}
            if not rep:
                try:
                    rep = lf.slam.inspect_recording(vpaths if len(vpaths) > 1 else resolved) or {}
                except Exception:
                    pass
            return src, meta, lenses, times, odo, first, resolved, rep, vpaths, clips, opening_input_color, opened_color

        fut = self.pool.submit(_open_job)
        fut.add_done_callback(lambda _f: lf.ui.request_redraw())
        if video_paths_only and (
            getattr(self, "lens_static_masks", None)
            or getattr(self, "dropped_mask_dirs", None)
            or getattr(self, "_stashed_video_masks", None)
        ):
            self._open_preserved_masks = (
                fut,
                self._capture_preserved_external_masks(),
            )
        else:
            self._open_preserved_masks = None
        self._jobs["open"] = (fut, norm, not multi_paths, initial_stage, auto_start, output_path, resolved_calib, resolved_masks)
        if on_commit is not None:
            on_commit()
        self.touch()

    def _cancel_source_open(self) -> None:
        cancellation = getattr(self, "_source_open_cancel", None)
        if cancellation is not None:
            cancellation.cancel()
            self._source_open_cancel = None
        pending = getattr(self, "_jobs", {}).pop("open", None)
        if pending is not None:
            pending[0].cancel()

    def _start_background_analysis(self) -> None:
        src = self.source
        if src is None:
            return
        if not self.extraction.enabled and src.has_preview_point_cloud and not self._project_blocks_capture():
            def _cloud_job():
                res = src.load_preview_point_cloud(1)
                if res is None:
                    return None
                pos_t, col_t = res
                desat = lf.capture.desaturate_rgb_u8(col_t, 0.78)
                bounds = lf.capture.point_cloud_bounds(pos_t, 2.0, 98.0)
                return pos_t, desat, bounds

            fut = self.pool.submit(_cloud_job)
            fut.add_done_callback(lambda _f: lf.ui.request_redraw())
            self._jobs["cloud"] = fut

        self._start_preview_analysis()

    @property
    def sharpness_pending(self) -> bool:
        return (
            self._preview_analysis is not None
            and self._preview_analysis[0] is self.source
            and (
                len(self._preview_analysis) < 3
                or self._preview_analysis[2] == getattr(self, "color_revision", 0)
            )
        )

    def _start_preview_analysis(self) -> None:
        src = self.source
        if src is None or self._preview_analysis is not None:
            return

        color_rev = getattr(self, "color_revision", 0)
        estimate_occluders = self.is_fisheye and self.frame_count >= 16
        is_video = self.source_kind == "video"

        timeline_lens = self._active_timeline_lens(src)
        frame_count = src.frame_count(timeline_lens)
        stride = max(1, frame_count // 48)
        self.sharpness = [math.nan] * frame_count
        self.sharpness_progress = (0, 0)
        spans = tuple(
            (int(clip["start_frame"]), min(frame_count, int(clip["start_frame"]) + int(clip["frame_count"])))
            for clip in self.clips
        ) or ((0, frame_count),)

        indices = []
        if is_video:
            for start, stop in spans:
                if start < stop:
                    indices.extend(range(start, stop, stride))
                    if indices[-1] != stop - 1:
                        indices.append(stop - 1)

        def _publish_sharpness(first, scores, completed=0):
            if self.source is src and getattr(self, "color_revision", 0) == color_rev:
                self.sharpness[first:first + len(scores)] = scores
                self.sharpness_progress = (completed, len(indices))
                self.lanes_rev += 1
                self.touch(rail=False)

        def _analysis_job():
            if self.source is not src or getattr(self, "color_revision", 0) != color_rev:
                return
            if estimate_occluders:
                occ = list(lf.capture.estimate_rim_occluders(src, mk.PREVIEW_PX, 20))
                def _apply_occ(occ_val=occ):
                    if self.source is not src or getattr(self, "color_revision", 0) != color_rev:
                        return
                    self.occluders = occ_val
                    self._update_coverage()
                    self.wells_rev += 1
                    self.touch()
                self.post(_apply_occ)
            if not is_video:
                if self.source is src and getattr(self, "color_revision", 0) == color_rev:
                    scores = src.compute_sharpness(timeline_lens, 160, stride)
                    self.post(lambda: _publish_sharpness(0, scores))
                return
            for completed, index in enumerate(indices, 1):
                if self.source is not src or getattr(self, "color_revision", 0) != color_rev:
                    return
                score = src.compute_sharpness(timeline_lens, 160, 1, index, index + 1)
                self.post(lambda index=index, score=score, completed=completed:
                          _publish_sharpness(index, score, completed))

        afut = self.pool.submit(_analysis_job)
        afut.add_done_callback(lambda _f: lf.ui.request_redraw())
        self._preview_analysis = (src, afut, color_rev)

    def _poll_jobs(self) -> bool:
        changed = False
        folder_probe = self._jobs.get("source_folder")
        if folder_probe is not None and folder_probe[0].done():
            future, accept = self._jobs.pop("source_folder")
            self.loading = False
            try:
                discovered = future.result()
            except Exception as error:
                self.error = lf.ui.tr("capture.err_open_failed").format(error=error)
            else:
                accept(discovered)
            if not self.loading and self._pending_calibration_path is not None:
                pending_path = self._pending_calibration_path
                self._pending_calibration_path = None
                self._apply_calibration_change(pending_path)
            changed = True
        pending_open = self._jobs.get("open")
        if pending_open is not None and pending_open[0].done():
            self._jobs.pop("open")
            job, path, remember, initial_stage, auto_start, output_path, calibration_path, mask_paths = pending_open
            preserved_state = getattr(self, "_open_preserved_masks", None)
            self._open_preserved_masks = None
            preserved_external_masks = preserved_state[1] if (preserved_state and preserved_state[0] is job) else None
            previous_source = self.source
            pending_calibration = self._pending_calibration_path
            self._pending_calibration_path = None
            try:
                (src, meta, lenses, times, odo, first, resolved, rep, vpaths, clips,
                 opening_input_color, opened_color) = job.result()
                skipped = meta.get("skipped_clips", ()) if self.extraction.enabled else ()
                skipped_detail = " · ".join(f'{clip["filename"]}: {clip["reason"]}' for clip in skipped)
                if skipped_detail and previous_source is not None and list(previous_source.video_paths) == vpaths:
                    raise RuntimeError(skipped_detail)
                duration = float(src.duration)
                source_kind = str(src.kind).split(".")[-1].lower()
                lens_count = max(1, int(src.lens_count))
                frame_count = max((int(src.frame_count(l)) for l in range(min(2, lens_count))), default=0)
                capture_range = lf.capture.CaptureRange()
                capture_range.reset(duration)
                circles = [None, None]
                for lens in range(min(2, lens_count)):
                    spec = lenses[lens] if lens < len(lenses) else None
                    frame = first[lens]
                    h, w = (int(frame.shape[0]), int(frame.shape[1])) if frame is not None else (mk.PREVIEW_PX, mk.PREVIEW_PX)
                    if spec is not None and spec.get("is_fisheye", False):
                        circles[lens] = mk.lens_circle(
                            float(spec["cx"]), float(spec["cy"]), int(spec["width"]), int(spec["height"]), w, h,
                            radius_fraction=float(spec.get("circle_radius_fraction", mk.ENGINE_CIRCLE_FRAC)),
                        )
                    else:
                        circles[lens] = lf.Tensor.full([h, w], 255.0, dtype="uint8", device="cpu")
                is_fisheye = any(bool(lens.get("is_fisheye", False)) for lens in lenses)
                suggestion = None
                if odo is not None and odo.get("at_rest_spans"):
                    a, b = odo["at_rest_spans"][0]
                    suggestion = (float(a), float(b))
                opening_clip_colors = self.clip_input_colors
                if previous_source is not None:
                    if self.extraction.enabled:
                        self.close_capture(keep_options=True)
                    else:
                        self.close_capture()
            except Exception as error:
                self.loading = False
                self.error = lf.ui.tr("capture.err_open_failed").format(error=error)
                if previous_source is None:
                    self.capture_path = ""
                    self.status[1] = "error"
                if pending_calibration is not None:
                    self._apply_calibration_change(pending_calibration)
            else:
                self.capture_path = path
                self.calibration_path = calibration_path if pending_calibration is None else pending_calibration
                self.dropped_mask_paths = []
                self.dropped_mask_dirs = {}
                self.lens_static_masks = {}
                self._stashed_video_masks = {}
                self._mask_video_owner = {}
                self._static_mask_preview_cache = {}
                self._external_mask_error = ""
                self._cli_output_path = str(output_path or "")
                self.source = src
                self.source_kind = source_kind
                self.metadata = meta
                self.lenses = lenses
                self.video_paths = vpaths
                self.clips = clips
                self.input_color, self.clip_input_colors = self._selections_for_clips(
                    opening_input_color, opening_clip_colors, clips)
                self._sync_source_color_options()
                self.lens_count = lens_count
                self._timeline_lens = self._select_timeline_lens(src)
                self.extraction.retain(self.extraction.clip_paths(self))
                self.is_fisheye = is_fisheye
                self.frame_count = frame_count
                self.duration = duration
                self.frame_times = times
                self.odometry = odo
                self.resolved_slam_path = resolved
                self.report = rep
                self.slam_fps = min(30.0, self.slam_fps_max())
                self.capture_range = capture_range
                self.suggestion = suggestion
                self.mask_presets = self._default_mask_presets(self.is_fisheye)
                self.auto_operator_mask = True
                self.circles = circles
                self.loading = False
                self.status[1] = "done"
                self._refresh_calibration()
                if preserved_external_masks is not None:
                    self._restore_preserved_external_masks(preserved_external_masks, mask_paths=mask_paths)
                elif mask_paths:
                    self._ingest_dropped_mask_paths(mask_paths, record_undo=False)
                for stage in (2, 3, 4):
                    self.status[stage] = "ready"
                try:
                    self._sync_range_fields()
                    if self._color_plan() == opened_color:
                        self._accept_frame_preview(src, 0, *first)
                        if source_kind == "video" and self.frame_preview_failed:
                            self.request_frame_decode(0)
                    else:
                        self.request_frame_decode(0)
                    self._update_coverage()
                    self.lanes_rev += 1
                    self.range_rev += 1
                    self._start_background_analysis()
                    active_rail = getattr(lf.ui, "get_main_panel_active_tab", lambda: self.rail_panel_id)()
                    activate_timeline = active_rail == self.rail_panel_id
                    if initial_stage > 1:
                        self.open_stage(min(4, int(initial_stage)), activate_timeline=activate_timeline)
                    if self.extraction.enabled and not self.timeline_is_visible():
                        self.show_timeline(activate=activate_timeline)
                    if auto_start:
                        self.start_slam()
                except Exception as error:
                    self.error = lf.ui.tr("capture.err_activate_failed").format(error=error)
                if skipped_detail and not self.error:
                    self.error = lf.ui.tr("capture.err_open_failed").format(error=skipped_detail)
                if remember:
                    try:
                        prefs.record_recent_capture(path)
                    except OSError as error:
                        lf.log.warn(f"Capture: could not save recent source ({error})")
            changed = True

        job = self._jobs.get("cloud")
        if job is not None and job.done():
            self._jobs.pop("cloud")
            if self.session is None:
                try:
                    res = job.result()
                    if res is not None:
                        pos_t, col_t, bounds = res
                        self._show_device_preview(pos_t, col_t, bounds)
                except Exception as error:
                    self.error = lf.ui.tr("capture.err_preview_unavailable").format(error=error)
                changed = True

        if self._preview_analysis is not None:
            analyzed_source = self._preview_analysis[0]
            job = self._preview_analysis[1]
            analyzed_rev = (
                self._preview_analysis[2]
                if len(self._preview_analysis) >= 3
                else getattr(self, "color_revision", 0)
            )
            # The worker posts its last samples before marking the future done.
            if job.done() and not self._posted:
                self._preview_analysis = None
                if analyzed_source is self.source and analyzed_rev == getattr(self, "color_revision", 0):
                    try:
                        job.result()
                    except Exception:
                        self.sharpness = []
                        self.lanes_rev += 1
                    self.touch(rail=False)
                    changed = True
                elif not self.loading:
                    self._start_preview_analysis()

        return changed

    def _project_blocks_capture(self, *, publisher_root=None) -> bool:
        preview_nodes = (PREVIEW_NODE, PATH_NODE) if self.preview_cloud else ()
        return slam_project_blocked(capture_preview_nodes=preview_nodes, publisher_root=publisher_root)

    def _show_device_preview(self, pos_t: lf.Tensor, col_t: lf.Tensor, bounds) -> None:
        if self._project_blocks_capture():
            return
        scene = lf.get_scene()
        if scene is None:
            return
        for name in (PREVIEW_NODE, PATH_NODE):
            if scene.get_node(name) is not None:
                scene.remove_node(name)
        try:
            scene.add_point_cloud(PREVIEW_NODE, pos_t, col_t, transient=True)
        except TypeError:
            scene.add_point_cloud(PREVIEW_NODE, pos_t, col_t)
        self.preview_point_count = int(pos_t.shape[0])
        if self.odometry is not None and len(self.odometry["positions_dataset"]) >= 2:
            pts = self.odometry["positions_dataset"]
            rgb = list(_rgb255(self.palette()["primary"]))
            ribbon = lf.capture.build_path_ribbon(pts, rgb, 40000)
            if ribbon is not None:
                p_t, c_t = ribbon
                try:
                    scene.add_point_cloud(PATH_NODE, p_t, c_t, transient=True)
                except TypeError:
                    scene.add_point_cloud(PATH_NODE, p_t, c_t)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            zs = [p[2] for p in pts]
            bounds = (
                (min(xs) - 4.0, min(ys) - 4.0, min(zs) - 4.0),
                (max(xs) + 4.0, max(ys) + 4.0, max(zs) + 4.0),
            )
        self.preview_cloud = True
        self.preview_bounds = bounds
        settings = lf.get_render_settings()
        if settings is not None:
            settings.point_cloud_mode = True
            settings.show_grid = True
            settings.grid_opacity = 0.20
            settings.background_color = (0.038, 0.056, 0.088)
            settings.voxel_size = 0.0020
            settings.focal_length_mm = 35.0
        if bounds is not None:
            self.frame_bounds(bounds, azimuth=215.0, elevation=46.0, fill=0.95, duration=2.0, orbit=True)

    def frame_bounds(self, bounds, azimuth: float = 215.0, elevation: float = 35.0,
                     fill: float = 0.9, duration: float = 1.8,
                     orbit: bool = False, deg_per_s: float = 2.2,
                     *, force: bool = False) -> None:
        if hasattr(self.camera, "check_user_override"):
            self.camera.check_user_override()
        if not force and getattr(self.camera, "user_override", False):
            return
        lo, hi = bounds
        corners = [
            dataset_to_view((x, y, z))
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ]
        vmin = [min(c[i] for c in corners) for i in range(3)]
        vmax = [max(c[i] for c in corners) for i in range(3)]
        center = (
            0.5 * (vmin[0] + vmax[0]),
            vmin[1] + 0.35 * (vmax[1] - vmin[1]),
            0.5 * (vmin[2] + vmax[2]),
        )
        horiz = math.hypot(vmax[0] - vmin[0], vmax[2] - vmin[2]) * 0.5
        cam = lf.get_camera()
        fov = math.radians(float(cam.fov) if cam is not None else 50.0)
        radius = max(3.0, horiz / max(0.2, math.tan(fov * 0.5)) / fill)
        elev = math.radians(elevation)
        az = math.radians(azimuth)
        eye, tgt = CameraDirector.orbit_pose(center, radius, elev, az)
        then = (
            dict(center=center, radius=radius, elevation_deg=elevation, azimuth_deg=azimuth, deg_per_s=deg_per_s)
            if orbit
            else None
        )
        self.camera.tween_to(eye, tgt, duration, then)

    def _stop_timeline_transport(self) -> None:
        try:
            panel = lf.ui.get_panel_object(self.timeline_panel_id)
        except Exception:
            panel = None
        if panel is not None and hasattr(panel, "stop_transport"):
            panel.stop_transport()

    def close_capture(self, *, keep_options=False) -> None:
        if self.source is not None:
            lf.undo._discard_scope(self._mask_undo_scope)
        self.extraction.cancel()
        if not keep_options:
            self.extraction.retain((), close_session=True)
        self._stop_timeline_transport()
        self.cancel_mask_range()
        self.invalidate_operator_mask()
        sam = self.sam
        sam.close()
        scene = lf.get_scene()
        if scene is not None and not self.extraction.enabled:
            names = [PREVIEW_NODE, PATH_NODE]
            if self.publisher is not None and self.publisher.name:
                names.append(self.publisher.name)
            for name in names:
                if name and scene.get_node(name) is not None:
                    scene.remove_node(name)
        handles = (self.rail_handle, self.timeline_handle, self.preview_handle, self.timeline_doc, self.rail_doc)
        pre_mask = self.extraction.pre_mask
        self.reset()
        if keep_options:
            self.extraction.pre_mask = pre_mask
        if sam.busy:
            self.sam = sam
        self.rail_handle, self.timeline_handle, self.preview_handle, self.timeline_doc, self.rail_doc = handles
        if self.extraction.enabled and not keep_options:
            lf.ui.set_panel_enabled(self.preview_panel_id, False)
            lf.ui.set_panel_enabled(self.timeline_panel_id, False)
        self.touch()

    # ------------------------------------------------------------------ Stage Navigation
    def stage_title(self) -> str:
        return lf.ui.tr(STAGES[self.stage - 1])

    def flow_text(self) -> str:
        if not self.capture_path:
            return lf.ui.tr("capture.no_source")
        if self.extraction.enabled:
            steps = 4 if self.extraction.supports_pre_mask(self) else 3
            number = steps if self.stage == OUTPUT else self.stage
            return f"{number}/{steps} · {self.stage_title()}"
        return f"{self.stage}/5 · {self.stage_title()}"

    def capture_stage_locked(self, stage: int) -> bool:
        if stage == OUTPUT:
            return (not self.extraction.enabled or self.source is None or self.loading
                    or self._people_range is not None or self._active_range_job is not None)
        if self.extraction.enabled:
            if stage > 3 or self.extraction.future:
                return True
            if stage == 3 and not self.extraction.supports_pre_mask(self):
                return True
        return self.status.get(stage) == "locked" or (stage in (1, 2, 3) and self.slam_in_progress())

    def open_stage(self, n: int, *, activate_timeline: bool = True) -> None:
        if self.loading:
            return
        n = int(n)
        if n != 3 and (self._people_range is not None or self.operator_mask_running()):
            return
        if self.capture_stage_locked(n):
            return
        prev = self.stage
        if n != prev:
            self.extraction.proposals.clear()
            self.cancel_people()
            if prev in (4, 5):
                self.set_hovered_legend_bucket(None)
                self.set_timeline_hover_time(None)
                self.set_hovered_loop_arc(None)
            if prev == 2:
                self._range_draft.clear()
                self._range_selection = None
                self._clear_range_editor_error()
        if self.extraction.enabled and n == OUTPUT and prev != n:
            self.extraction.target_path = self.clips[self.active_clip_index()].get("path", "") if self.clips else ""
        if n == OUTPUT and prev != OUTPUT:
            self._stop_timeline_transport()
            self.extraction.range_changed(self)
        if self.source is not None and n > prev:
            first_uncompleted_stage = min(3 if n == OUTPUT else 4, n)
            for step in range(max(2, prev), first_uncompleted_stage):
                if self.status.get(step) == "ready":
                    self.status[step] = "done"
        self.stage = n
        if n == 3:
            if prev != n:
                self._stop_timeline_transport()
            self.set_timeline_mode("mask")
            target = self.mask_review_frame(self.frame, self.active_clip_index())
            if target is None:
                for index in range(len(self.clips)):
                    span = self.mask_review_span(index)
                    if span is not None:
                        target = span[0]
                        break
            if target is not None and target != self.frame:
                self.seek(self.frame_times[target])
        elif n in (1, 2, OUTPUT):
            self.set_timeline_mode("range")
        elif n == 4 and self.slam_phase in ("starting", "running", "finishing"):
            self.set_timeline_mode("match")
        if prev == 3 and n != 3:
            self.sam.close()
        if n in (2, 3) and self.capture_path and not self.timeline_is_visible():
            self.show_timeline(activate=activate_timeline)
            return
        self.touch()

    def set_timeline_mode(self, mode: str) -> None:
        if mode != self.timeline_mode:
            self.timeline_mode = mode
            self.wells_rev += 1
            self.touch()

    # ------------------------------------------------------------------ Stage 2: Range & Frame Seek
    def _sync_range_fields(self) -> None:
        self.capture_range.normalize(self.duration)
        self.range_in = float(self.capture_range.in_time)
        self.range_out = float(self.capture_range.out_time if self.capture_range.out_time >= 0.0 else self.duration)
        self.excluded = [(float(sp.start), float(sp.end)) for sp in self.capture_range.excluded_spans]
        self._invalidate_operator_mask_if_stale()
        self.range_rev += 1
        self.lanes_rev += 1

    @property
    def has_frame_preview_error(self) -> bool:
        return self.frame_preview_failed and not self._frame_preview_error_dismissed

    def dismiss_error(self) -> None:
        self.error = ""
        self._frame_preview_error_dismissed = self.frame_preview_failed
        self.touch(timeline=False)

    def request_frame_decode(self, idx: int) -> None:
        if getattr(self, "_shutting_down", False) or getattr(self, "_scrub_pool", None) is None:
            return
        source = self.source
        if source is None or self.frame_count <= 0:
            return
        idx = max(0, min(self.frame_count - 1, int(idx)))
        if self.frame_preview_failed:
            self.frame_preview_failed = False
            self.touch()
        color_rev = getattr(self, "color_revision", 0)
        with self._frame_lock:
            if getattr(self, "_shutting_down", False) or getattr(self, "_scrub_pool", None) is None:
                return
            self._pending_frame = (source, idx, self.review_preview_dim, color_rev)
            if self._frame_worker_busy:
                return
            self._frame_worker_busy = True
        scrub_pool = self._scrub_pool
        if scrub_pool is None:
            with self._frame_lock:
                self._frame_worker_busy = False
            return
        fut = scrub_pool.submit(self._drain_frame_decode)
        fut.add_done_callback(lambda _f: lf.ui.request_redraw())

    @staticmethod
    def _looks_like_packed_fisheye(rgb, layout):
        # A visual hint only. The image alone cannot establish rig geometry.
        shape = rgb.shape
        if len(shape) != 3 or shape[2] != 3:
            return False
        height, width = shape[:2]
        if layout == "side_by_side":
            rows, cols = height, width // 2
            origins = ((0, 0), (0, cols))
        elif layout == "top_bottom":
            rows, cols = height // 2, width
            origins = ((0, 0), (rows, 0))
        else:
            return False

        if min(rows, cols) < 32:
            return False

        def brightness(origin, point):
            y, x = point
            row = origin[0] + round(y * (rows - 1))
            col = origin[1] + round(x * (cols - 1))
            return max(rgb[row, col, channel].item() for channel in range(3))

        corners = ((.08, .08), (.08, .92), (.92, .08), (.92, .92))
        interior = ((.5, .2), (.2, .5), (.5, .5), (.8, .5), (.5, .8))
        for origin in origins:
            if any(brightness(origin, point) > 24 for point in corners):
                return False
            if sum(brightness(origin, point) >= 48 for point in interior) < 3:
                return False
        return True

    @staticmethod
    def _available_lenses(source) -> list[int]:
        if source is None:
            return []
        lens_count = min(2, max(1, int(getattr(source, "lens_count", 1))))
        fc = getattr(source, "frame_count", None)
        if not callable(fc):
            return list(range(lens_count))
        return [l for l in range(lens_count) if int(fc(l)) > 0]

    @classmethod
    def _select_timeline_lens(cls, source, *, fallback_lens_count: int = 1) -> int:
        if source is None:
            return 0
        raw_lc = getattr(source, "lens_count", None)
        lens_count = min(2, max(1, int(raw_lc if raw_lc is not None else fallback_lens_count)))
        fc = getattr(source, "frame_count", None)
        if not callable(fc):
            return 0
        best_lens = 0
        best_count = -1
        for lens in range(lens_count):
            cnt = int(fc(lens))
            if cnt > best_count:
                best_count = cnt
                best_lens = lens
        return best_lens if best_count > 0 else 0

    def _active_timeline_lens(self, source=None) -> int:
        src = self.source if source is None else source
        if src is None:
            return 0
        if src is self.source:
            tl = getattr(self, "_timeline_lens", None)
            if isinstance(tl, int) and tl >= 0:
                fc = getattr(src, "frame_count", None)
                if not callable(fc) or int(fc(tl)) > 0:
                    return tl
        return self._select_timeline_lens(src)

    @staticmethod
    def _select_frames_for_lens(source, capture_range, lens: int) -> list[int]:
        if source is None:
            return []
        if lens != 0:
            try:
                return list(source.select_frames(capture_range, lens))
            except TypeError:
                pass
        return list(source.select_frames(capture_range))

    @classmethod
    def _lens_frame_index(cls, source, lens: int, timeline_index: int, *,
                          fallback_lens_count: int | None = None) -> int | None:
        if source is None or lens < 0:
            return None
        raw_lc = getattr(source, "lens_count", None)
        fc = getattr(source, "frame_count", None)
        if raw_lc is not None:
            lens_count = min(2, max(1, int(raw_lc)))
        elif fallback_lens_count is not None:
            lens_count = min(2, max(1, int(fallback_lens_count)))
        else:
            lens_count = 2
        if lens >= lens_count:
            return None
        if not callable(fc):
            return int(timeline_index)
        cnt = int(fc(lens))
        if cnt <= 0:
            return None
        primary_lens = cls._select_timeline_lens(source, fallback_lens_count=lens_count)
        primary_cnt = int(fc(primary_lens))
        idx = int(timeline_index)
        if lens != primary_lens and cnt != primary_cnt and primary_cnt > 0:
            ft = getattr(source, "frame_time", None)
            nf = getattr(source, "nearest_frame", None)
            if callable(ft) and callable(nf):
                t = float(ft(primary_lens, max(0, min(primary_cnt - 1, idx))))
                idx = int(nf(lens, t))
        return max(0, min(cnt - 1, idx))

    def _source_frame_for_lens(self, lens: int, timeline_index: int | None = None) -> int | None:
        t_idx = self.frame if timeline_index is None else int(timeline_index)
        if t_idx == self.displayed[0]:
            df = getattr(self, "_displayed_lens_frames", None)
            if df is not None and 0 <= lens < len(df) and df[lens] is not None:
                return int(df[lens])
        if self.source is None:
            return t_idx if 0 <= lens < min(2, max(1, int(getattr(self, "lens_count", 1) or 1))) else None
        fallback_lc = max(int(getattr(self, "lens_count", 1) or 1), lens + 1) if getattr(self.source, "lens_count", None) is None and not callable(getattr(self.source, "frame_count", None)) else int(getattr(self, "lens_count", 1) or 1)
        return self._lens_frame_index(self.source, lens, t_idx, fallback_lens_count=fallback_lc)

    def _lens_frame_is_kept(self, lens: int, lens_frame: int) -> bool:
        if self.source is not None and lens != self._active_timeline_lens():
            fc = getattr(self.source, "frame_count", None)
            ft = getattr(self.source, "frame_time", None)
            if callable(fc) and callable(ft):
                cnt = int(fc(lens))
                if not 0 <= lens_frame < cnt:
                    return False
                return bool(self.capture_range.is_time_kept(float(ft(lens, lens_frame))))
        return self.mask_frame_is_kept(lens_frame)

    @classmethod
    def _decode_frame_preview(cls, source, index, max_dim=0):
        try:
            lens_count = min(2, max(1, int(getattr(source, "lens_count", 1))))
            dual_lens = lens_count > 1
            max_dim = max_dim or (mk.PREVIEW_PX if dual_lens else MONO_FRAME_PREVIEW_MAX_DIM)
            fc = getattr(source, "frame_count", None)
            if not callable(fc):
                left = source.read_preview(0, index, max_dim)
                right = source.read_preview(1, index, max_dim) if dual_lens else None
                return left, right
            imgs: list[Any] = [None, None]
            for lens in range(lens_count):
                lens_idx = cls._lens_frame_index(source, lens, int(index))
                if lens_idx is None:
                    continue
                imgs[lens] = source.read_preview(lens, lens_idx, max_dim)
            return imgs[0], imgs[1]
        except Exception:
            return None, None

    def _drain_frame_decode(self) -> None:
        while True:
            with self._frame_lock:
                request = self._pending_frame
                self._pending_frame = None
                if request is None:
                    self._frame_worker_busy = False
                    return
            if len(request) >= 4:
                src, idx, max_dim, color_rev = request[:4]
            else:
                src, idx, max_dim = request
                color_rev = getattr(self, "color_revision", 0)
            img0, img1 = self._decode_frame_preview(src, idx, max_dim)
            with self._frame_lock:
                self._ready_frame = (src, idx, max_dim, color_rev, img0, img1)

    def _poll_frame_decode(self) -> bool:
        with self._frame_lock:
            ready, self._ready_frame = self._ready_frame, None
        if ready is None:
            return False
        if len(ready) >= 6:
            source, index, width, color_rev, left, right = ready[:6]
        else:
            source, index, width, left, right = ready
            color_rev = getattr(self, "color_revision", 0)
        if color_rev != getattr(self, "color_revision", 0):
            return False
        if width < self.review_preview_dim:
            return False
        return self._accept_frame_preview(source, index, left, right)

    def _accept_frame_preview(self, source, index, left, right) -> bool:
        if source is not self.source or index != self.frame:
            return False
        avail = self._available_lenses(source)
        need_left = (0 in avail) if avail else True
        need_right = (1 in avail) if avail else (source.lens_count > 1)
        if (need_left and left is None) or (need_right and right is None):
            if self.frame_preview_failed:
                return False
            self.frame_preview_failed = True
            self._frame_preview_error_dismissed = False
            return True
        self.displayed = (index, left, right)
        self._displayed_lens_frames = (
            self._lens_frame_index(source, 0, index) if left is not None else None,
            self._lens_frame_index(source, 1, index) if right is not None else None,
        )
        self.displayed_color_revision = getattr(self, "color_revision", 0)
        self.frame_preview_failed = False
        self.frame_preview_revision += 1
        self.wells_rev += 1
        if self.stage == 3:
            self._update_coverage()
        self._resume_sam_preview()
        return True

    def seek(self, seconds: float, *, decode_preview: bool = True) -> None:
        if self.loading or self.source is None or self.frame_count <= 0:
            return
        previous_clip = self.active_clip_index() if self.stage == 2 and len(self.clips) > 1 else None
        playhead = float(max(0.0, min(self.duration, seconds)))
        idx = int(self.source.nearest_frame(self._active_timeline_lens(), playhead))
        if self.timeline_mode == "mask" and not self.mask_frame_is_kept(idx):
            target = self.mask_review_frame(idx, self._mask_clip(idx))
            if target is None:
                return
            idx, playhead = target, self.frame_times[target]
        self.playhead = playhead
        if idx != self.frame:
            self.cancel_people()
            self.frame = idx
            if decode_preview:
                self.request_frame_decode(idx)
            if self.stage == 3 and decode_preview:
                self._update_coverage()
                self.wells_rev += 1
        elif self.frame_preview_failed and decode_preview:
            self.request_frame_decode(idx)
        self.touch(rail=previous_clip is not None and previous_clip != self.active_clip_index())

    def step(self, delta: int) -> None:
        if self.source is None or self.frame_count <= 0:
            return
        idx = max(0, min(self.frame_count - 1, self.frame + int(delta)))
        if idx != self.frame:
            self.cancel_people()
        self.frame = idx
        self.playhead = float(self.frame_times[idx]) if idx < len(self.frame_times) else 0.0
        self.request_frame_decode(idx)
        if self.stage == 3:
            self._update_coverage()
            self.wells_rev += 1
        self.touch()

    def set_in(self, seconds: float) -> None:
        if self.loading:
            return
        self._edit_manual_range(self.capture_range.set_in, float(seconds), self.duration)
        self._sync_range_fields()
        self.touch()

    def set_out(self, seconds: float) -> None:
        if self.loading:
            return
        self._edit_manual_range(self.capture_range.set_out, float(seconds), self.duration)
        self._sync_range_fields()
        self.touch()

    def exclude_span(self, start_s: float, end_s: float) -> None:
        if self.loading:
            return
        self._edit_manual_range(self.capture_range.exclude_span, float(start_s), float(end_s), self.duration)
        self._sync_range_fields()
        self.touch()

    def exclude_around_playhead(self, half_width_s: float = 2.0) -> None:
        if self.duration <= 0.0:
            return
        lo, hi = self.range_in, self.range_out
        span = self.review_clip_span()
        if span is not None and self.frame_times:
            lo = max(lo, float(self.frame_times[span[0]]))
            hi = min(hi, float(self.frame_times[span[1] - 1]))
        a = max(lo, self.playhead - half_width_s)
        b = min(hi, self.playhead + half_width_s)
        if b > a:
            self.exclude_span(a, b)

    def reset_range(self) -> None:
        if self.loading:
            return
        previous_color = self._color_plan()
        self.capture_range.reset(self.duration)
        self._clip_trims.clear()
        self._excluded_clips.clear()
        self._manual_exclusions = None
        self._range_selection = None
        self._range_draft.clear()
        self._clear_range_editor_error()
        self.suggestion_accepted = False
        self.density = "all"
        self.capture_range.density = lf.capture.CaptureDensityMode.ALL
        self._sync_range_fields()
        self._apply_color_change(previous_color)

    def accept_suggestion(self) -> None:
        if self.loading:
            return
        if self.suggestion is None or self.suggestion_accepted:
            return
        a, b = self.suggestion
        self._edit_manual_range(self.capture_range.exclude_span, a, b, self.duration)
        self.suggestion_accepted = True
        self._sync_range_fields()
        self.touch()

    def restore_excluded(self) -> None:
        if self.loading:
            return
        if self.suggestion is not None:
            a, b = self.suggestion
            self._edit_manual_range(self.capture_range.restore_span, a, b)
        self.suggestion_accepted = False
        self._sync_range_fields()
        self.touch()

    DENSITY_PRESETS: dict[str, tuple[str, float]] = {
        "all": ("all", 0.0),
        "every2": ("every_nth", 2.0),
        "every3": ("every_nth", 3.0),
        "every4": ("every_nth", 4.0),
        "every5": ("every_nth", 5.0),
        "every10": ("every_nth", 10.0),
        "dist_0_25": ("by_distance", 0.25),
        "distance": ("by_distance", 0.5),
        "dist_1": ("by_distance", 1.0),
        "dist_2": ("by_distance", 2.0),
        "dist_5": ("by_distance", 5.0),
        "fps_0_25": ("fps", 0.25),
        "fps_0_5": ("fps", 0.5),
        "fps_1": ("fps", 1.0),
        "fps_2": ("fps", 2.0),
        "fps_5": ("fps", 5.0),
        "fps_10": ("fps", 10.0),
        "fps_15": ("fps", 15.0),
    }
    DENSITY_FPS_OPTIONS: tuple[tuple[str, float], ...] = (
        ("fps_0_25", 0.25),
        ("fps_0_5", 0.5),
        ("fps_1", 1.0),
        ("fps_2", 2.0),
        ("fps_5", 5.0),
        ("fps_10", 10.0),
        ("fps_15", 15.0),
    )

    @classmethod
    def _density_key_from_mode(cls, mode, param: float) -> str:
        modes = lf.capture.CaptureDensityMode
        if mode == modes.EVERY_NTH:
            n = max(1, int(round(float(param))))
            candidates = [(k, v) for k, (kind, v) in cls.DENSITY_PRESETS.items() if kind == "every_nth"]
            return min(candidates, key=lambda item: abs(item[1] - n))[0]
        if mode == modes.BY_DISTANCE:
            d = max(1e-3, float(param))
            candidates = [(k, v) for k, (kind, v) in cls.DENSITY_PRESETS.items() if kind == "by_distance"]
            return min(candidates, key=lambda item: abs(item[1] - d))[0]
        if mode == modes.FPS:
            fps = max(1e-3, float(param))
            candidates = [(k, v) for k, (kind, v) in cls.DENSITY_PRESETS.items() if kind == "fps"]
            return min(candidates, key=lambda item: abs(item[1] - fps))[0]
        return "all"

    @property
    def active_density(self) -> str:
        if self.extraction.enabled and self.extraction.ordinary(self):
            return "all"
        if not self.clips:
            return self.density
        first = int(self.clips[self.active_clip_index()]["start_frame"])
        mode_map = dict(getattr(self.capture_range, "clip_density", ()) or ())
        if first not in mode_map:
            return "all"
        mode = mode_map[first]
        param_map = dict(getattr(self.capture_range, "clip_density_param", ()) or ())
        modes = lf.capture.CaptureDensityMode
        if first in param_map:
            param = float(param_map[first])
        elif mode == modes.EVERY_NTH:
            param = float(getattr(self.capture_range, "every_n", 2) or 2)
        elif mode == modes.FPS:
            param = float(getattr(self.capture_range, "target_fps", 2.0) or 2.0)
        else:
            param = 0.0
        return self._density_key_from_mode(mode, param)

    def set_density(self, mode: str) -> None:
        if self.loading or self.source is None:
            return
        spec = self.DENSITY_PRESETS.get(mode)
        if spec is None:
            return
        kind, param = spec
        modes = lf.capture.CaptureDensityMode
        if kind == "by_distance" and (self.clips or not (self.odometry and self.odometry.get("times_s"))):
            return
        mode_enum = {
            "all": modes.ALL,
            "every_nth": modes.EVERY_NTH,
            "by_distance": modes.BY_DISTANCE,
            "fps": modes.FPS,
        }[kind]
        if self.clips:
            first = int(self.clips[self.active_clip_index()]["start_frame"])
            overrides = {start: density for start, density in self.capture_range.clip_density if start != first}
            param_overrides = {
                start: val
                for start, val in (getattr(self.capture_range, "clip_density_param", ()) or ())
                if start != first
            }
            if kind != "all":
                overrides[first] = mode_enum
                param_overrides[first] = float(param)
            self.density = "all"
            self.capture_range.density = modes.ALL
            if kind == "every_nth":
                self.capture_range.every_n = max(1, int(round(param)))
            elif kind == "fps":
                self.capture_range.target_fps = max(1e-3, float(param))
            self.capture_range.clip_density = sorted(overrides.items())
            if hasattr(self.capture_range, "clip_density_param"):
                self.capture_range.clip_density_param = sorted(param_overrides.items())
        else:
            self.density = mode
            self.capture_range.density = mode_enum
            if kind == "every_nth":
                self.capture_range.every_n = max(1, int(round(param)))
            elif kind == "by_distance":
                self.capture_range.min_distance_m = max(1e-3, float(param))
            elif kind == "fps":
                self.capture_range.target_fps = max(1e-3, float(param))
            else:
                self.capture_range.every_n = 1
        self._sync_range_fields()
        self.touch()

    def source_capture_fps(self) -> float:
        if getattr(self, "source_kind", "") == "image_folder":
            return 0.0
        clips = getattr(self, "clips", ()) or ()
        if clips:
            idx = self.active_clip_index()
            if 0 <= idx < len(clips):
                try:
                    val = float(clips[idx].get("fps", 0.0) or 0.0)
                    if math.isfinite(val) and val > 0.0:
                        return val
                except (TypeError, ValueError):
                    pass
            fps = self.source_video_fps()
            if fps > 0.0:
                return fps
        times = getattr(self, "frame_times", ()) or ()
        if len(times) >= 2:
            span = float(times[-1]) - float(times[0])
            if math.isfinite(span) and span > 1e-6:
                return float(len(times) - 1) / span
        return 0.0

    def show_fps_density_option(self, key: str, rate: float) -> bool:
        if self.active_density == key:
            return True
        return self.source_capture_fps() > float(rate) * 1.05

    SLAM_FPS_CAP: float = 60.0

    def hdr_to_sdr_runtime_available(self) -> bool:
        cached = getattr(self, "_hdr_runtime_available", None)
        if cached is not None:
            return bool(cached)
        checker = getattr(getattr(lf, "capture", None), "hdr_to_sdr_runtime_available", None)
        if callable(checker):
            try:
                available = bool(checker())
            except Exception:
                available = False
        else:
            available = True
        self._hdr_runtime_available = available
        return available

    @staticmethod
    def _is_hdr_clip(clip) -> bool:
        return bool(clip.get("hdr_to_sdr_supported") and not clip.get("assume_equirectangular"))

    def _clip_color_for(self, selected, clip) -> str:
        """Return the selection the decoders can run for one clip."""
        if selected not in ("auto", "hdr_to_sdr"):
            return selected
        # Only tone mapping needs the Vulkan runtime, so probe it only for HDR clips.
        if self._is_hdr_clip(clip):
            return selected if self.hdr_to_sdr_runtime_available() else "original"
        return "auto" if selected == "auto" and clip.get("log_profile") else "original"

    def _color_plan_for(self, selected, overrides, kind, meta, clips, excluded=()) -> tuple[str, dict[str, str]]:
        """Return the capture-wide conversion and the clips, by path, that need another one."""
        if kind != "video" or (meta or {}).get("equirectangular_tracking"):
            return "original", {}
        automatic = selected in ("auto", "hdr_to_sdr")
        colors = {index: self._clip_color_for(overrides.get(clip.get("path"), selected), clip)
                  for index, clip in enumerate(clips)
                  if clip.get("path") in overrides or automatic and index not in excluded}
        default = selected
        if automatic and all(color == "original" for index, color in colors.items()
                             if clips[index].get("path") not in overrides):
            default = "original"
        exceptions = {}
        # An HDR clip that cannot be tone mapped becomes an exception instead of
        # turning the other clips back to Original.
        for index, color in colors.items():
            clip = clips[index]
            inherited = default
            if default in ("auto", "hdr_to_sdr") and not self._is_hdr_clip(clip):
                inherited = self._clip_color_for(default, clip)
            if color != inherited:
                exceptions[clip.get("path")] = color
        return default, exceptions

    def _color_plan(self) -> tuple[str, dict[str, str]]:
        return self._color_plan_for(self.input_color, self.clip_input_colors, self.source_kind,
                                    self.metadata, self.clips, self._excluded_clips)

    @staticmethod
    def _color_arguments(plan) -> dict[str, Any]:
        default, exceptions = plan
        arguments: dict[str, Any] = {"color_transform": default}
        if exceptions:
            arguments["clip_color_transforms"] = exceptions
        return arguments

    def color_arguments(self) -> dict[str, Any]:
        """Keyword arguments that make a decoder follow the current color selections."""
        return self._color_arguments(self._color_plan())

    def effective_color_transform(self) -> str:
        return self._color_plan()[0]

    def effective_clip_color_transforms(self) -> dict[str, str]:
        return self._color_plan()[1]

    def clip_input_color(self, index: int) -> str:
        """The clip's own selection, or an empty string while it follows the capture."""
        return self.clip_input_colors.get(self.clips[index].get("path"), "")

    def input_color_available(self) -> bool:
        return bool(self.source_kind == "video" and self.clips
                    and not (self.metadata or {}).get("equirectangular_tracking"))

    def input_color_locked(self) -> bool:
        return self.slam_phase not in ("ready", "stopped", "error") or self.operator_mask_running()

    def input_color_status(self) -> str:
        """Describe what the current selections do to the included clips."""
        parts = [self.clip_color_status(index) for index in range(len(self.clips))
                 if index not in self._excluded_clips]
        return " · ".join(dict.fromkeys(parts))

    @staticmethod
    def _log_profile(profile_id) -> dict[str, Any] | None:
        return next((profile for profile in lf.capture.log_profiles() if profile["id"] == profile_id), None)

    def clip_color_status(self, index: int) -> str:
        """Describe in a sentence what happens to the colors of one clip."""
        tr = lf.ui.tr
        clip = self.clips[index]
        selected = self.clip_input_color(index) or self.input_color
        if selected in ("auto", "hdr_to_sdr") and self._is_hdr_clip(clip):
            return tr("capture.input_color_status_hdr" if self.hdr_to_sdr_runtime_available()
                      else "capture.input_color_status_hdr_unavailable")
        profile = None
        if selected.startswith("builtin:"):
            profile = self._log_profile(selected.removeprefix("builtin:"))
        elif selected == "auto":
            profile = self._log_profile(clip.get("log_profile"))
        elif selected not in ("original", "hdr_to_sdr"):
            return tr("capture.input_color_status_cube").format(name=Path(selected).name)
        if profile is None:
            return tr("capture.input_color_status_original")
        return tr("capture.input_color_status_log_approximate" if profile["approximate"]
                  else "capture.input_color_status_log").format(profile=profile["name"])

    def clip_detected_color(self, index: int) -> str:
        """Name the HDR format or Log profile the clip declares, if any."""
        clip = self.clips[index]
        if clip.get("hdr_to_sdr_supported") or clip.get("color") == "HDR":
            return clip.get("hdr_type") or "HDR"
        profile = self._log_profile(clip.get("log_profile"))
        return profile["name"] if profile else ""

    def input_color_name(self, selected: str) -> str:
        """Name a selection the way the selectors list it."""
        keys = {"auto": "capture.input_color_auto", "original": "capture.input_color_original",
                "hdr_to_sdr": "capture.input_color_hdr"}
        if selected in keys:
            return lf.ui.tr(keys[selected])
        if selected.startswith("builtin:"):
            profile = self._log_profile(selected.removeprefix("builtin:"))
            return profile["name"] if profile else selected.removeprefix("builtin:")
        return Path(selected).name

    def clip_color_badges(self, index: int) -> tuple[tuple[str, str], tuple[str, str] | None]:
        """Return (style, label) of the detected format, and of the selection that replaces it if any."""
        clip = self.clips[index]
        selected = self.clip_input_color(index) or self.input_color
        detected = self.clip_detected_color(index)
        label = detected or "SDR"
        if selected != "auto":
            ineffective = selected == "hdr_to_sdr" and self._clip_color_for(selected, clip) != selected
            return ("pill-dim", label), ("pill-warn" if ineffective else "pill-neutral", self.input_color_name(selected))
        if not detected:
            return ("pill-dim", label), None
        return ("pill-ok" if self._clip_color_for("auto", clip) == "auto" else "pill-warn", label), None

    def _sync_source_color_options(self) -> None:
        setter = getattr(self.source, "set_color_options", None)
        if callable(setter):
            setter(**self.color_arguments())

    def _apply_color_change(self, previous, clip_index: int | None = None) -> None:
        """Apply the selections unless they still equal the `previous` plan. `clip_index` limits the change to one clip."""
        if self._color_plan() != previous:
            self._sync_source_color_options()
            self._on_effective_color_changed(clip_index)
        else:
            self.touch()

    def _on_effective_color_changed(self, clip_index: int | None = None) -> None:
        self.color_revision = getattr(self, "color_revision", 0) + 1
        self.displayed_color_revision = -1
        self._stop_timeline_transport()
        try:
            panel = lf.ui.get_panel_object("lfs.capture_timeline")
        except Exception:
            panel = None
        if panel is not None and hasattr(panel, "invalidate_color_caches"):
            if clip_index is None:
                panel.invalidate_color_caches()
            else:
                panel.invalidate_color_caches(self.clips[clip_index]["path"])

        # Discard stale frame decode work queued under the previous color pipeline.
        frame_lock = getattr(self, "_frame_lock", None)
        if frame_lock is not None:
            with frame_lock:
                self._pending_frame = None
                self._ready_frame = None

        # Cancel active image-dependent segmentation while preserving manual user edits.
        self.invalidate_operator_mask()
        if getattr(self, "people_proposal", None) is not None or getattr(self, "people_status", ""):
            self.cancel_people()
        if getattr(self, "_people_range", None) is not None:
            self._discard_people_range()
        def is_affected(clip: int) -> bool:
            return clip_index is None or clip == clip_index

        range_jobs = getattr(self, "mask_range_jobs", None)
        revisions = getattr(self, "_mask_range_color_revision", {})
        for key in tuple(range_jobs or ()):
            if is_affected(key[0]):
                try:
                    range_jobs.pop(key).cancel()
                except Exception:
                    pass
            else:
                revisions[key] = self.color_revision
        for key in tuple(revisions):
            if is_affected(key[0]):
                del revisions[key]
        if self._active_range_job is None or is_affected(self._active_range_job[0]):
            self._active_range_job = None
            self.mask_range_status = {}
        singles = getattr(self, "sam_single", {})
        for key in tuple(singles):
            if clip_index is None or is_affected(self._mask_clip(key[1])):
                del singles[key]
        self._sam_submit_color_revision = self.color_revision
        sam = getattr(self, "sam", None)
        if sam is not None:
            sam.close()
            sam.mask = None
            sam.key = None

        # Invalidate and restart image-dependent preview analysis (rim occluders & sharpness).
        analysis = getattr(self, "_preview_analysis", None)
        self._preview_analysis = None
        if analysis is not None:
            try:
                analysis[1].cancel()
            except Exception:
                pass
        if hasattr(self, "occluders"):
            self.occluders = []
        frame_count = int(getattr(self, "frame_count", 0) or 0)
        if hasattr(self, "sharpness"):
            self.sharpness = [math.nan] * frame_count
        if hasattr(self, "sharpness_progress"):
            self.sharpness_progress = (0, 0)
        if (
            self.source is not None
            and not getattr(self, "loading", False)
            and callable(getattr(self.source, "frame_count", None))
        ):
            self._start_preview_analysis()
        if self.source is not None and frame_count > 0:
            self.request_frame_decode(self.frame)
        if hasattr(self, "_update_coverage"):
            try:
                self._update_coverage()
            except Exception:
                pass
        if hasattr(self, "wells_rev"):
            self.wells_rev += 1
        if hasattr(self, "lanes_rev"):
            self.lanes_rev += 1
        self.touch()

    def set_input_color(self, value: str) -> None:
        is_cube = value.lower().endswith(".cube")
        if self.loading or self.input_color_locked() or (value == self.input_color and not is_cube):
            return
        # Choosing the same .cube again reloads it, because the file may have been edited.
        # With an automatic capture, a clip that asks for Automatic simply follows it.
        clip_colors = {path: color for path, color in self.clip_input_colors.items() if color != value or value != "auto"}
        self._select_input_color(value, clip_colors, reload=is_cube)

    def set_clip_input_color(self, path: str, value: str) -> None:
        """Give one clip its own selection. An empty value makes it follow the capture again."""
        index = next((i for i, clip in enumerate(self.clips) if clip.get("path") == path), None)
        is_cube = value.lower().endswith(".cube")
        if index is None or self.loading or self.input_color_locked() or (
                value == self.clip_input_color(index) and not is_cube):
            return
        colors = {key: color for key, color in self.clip_input_colors.items() if key != path}
        if value and (value, self.input_color) != ("auto", "auto"):
            colors[path] = value
        self._select_input_color(self.input_color, colors, reload=is_cube, clip_index=index)

    def _select_input_color(self, value: str, clip_colors: dict[str, str], *, reload: bool,
                            clip_index: int | None = None) -> None:
        selected = self.input_color, self.clip_input_colors
        previous = None if reload else self._color_plan()
        self.input_color, self.clip_input_colors = value, clip_colors
        try:
            self._apply_color_change(previous, clip_index)
        except (RuntimeError, ValueError) as error:
            # The source keeps its previous conversion when a LUT cannot be loaded.
            self.input_color, self.clip_input_colors = selected
            self.error = lf.ui.tr("capture.err_input_color").format(error=error)
            self.touch()

    @staticmethod
    def _selections_for_clips(selected: str, clip_colors: dict[str, str], clips) -> tuple[str, dict[str, str]]:
        """Drop the selections of clips that are gone. A clip left on its own uses the capture's selector."""
        paths = [clip.get("path") for clip in clips]
        kept = {path: color for path, color in clip_colors.items() if path in paths}
        if len(paths) == 1:
            return kept.get(paths[0], selected), {}
        return selected, kept

    def choose_cube_lut(self) -> None:
        if self.loading or self.input_color_locked():
            return
        path = lf.ui.open_cube_file_dialog()
        if path:
            self.set_input_color(path)
        self.touch()

    def choose_clip_cube_lut(self, clip_path: str) -> None:
        if self.loading or self.input_color_locked():
            return
        path = lf.ui.open_cube_file_dialog()
        if path:
            self.set_clip_input_color(clip_path, path)
        self.touch()

    def source_video_fps(self) -> float:
        best = 0.0
        for clip in getattr(self, "clips", ()) or ():
            try:
                val = float(clip.get("fps", 0.0) or 0.0)
            except (TypeError, ValueError):
                val = 0.0
            if math.isfinite(val) and val > best:
                best = val
        if best <= 0.0:
            for track in (getattr(self, "report", None) or {}).get("video_tracks", ()) or ():
                rate = track.get("average_frame_rate") if isinstance(track, dict) else None
                if isinstance(rate, (list, tuple)) and len(rate) == 2:
                    try:
                        num, den = float(rate[0]), float(rate[1])
                        if den > 0.0 and num > 0.0:
                            val = num / den
                            if math.isfinite(val) and val > best:
                                best = val
                    except (TypeError, ValueError):
                        pass
        return best

    def slam_fps_max(self) -> float:
        raw = self.source_video_fps()
        if raw > 0.0:
            return float(max(1.0, min(self.SLAM_FPS_CAP, round(raw))))
        return self.SLAM_FPS_CAP

    def set_slam_fps(self, fps: float) -> None:
        clamped = float(max(1.0, min(self.slam_fps_max(), round(float(fps)))))
        if abs(clamped - self.slam_fps) < 1e-6:
            return
        self.slam_fps = clamped
        self.touch(timeline=False)

    EXPORT_FPS_STOPS: tuple[float, ...] = (0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0)

    def can_refine_operator_masks(self) -> bool:
        return self.operator_mask_supported() and (self.snap or {}).get("operator_mask") in ("masked", "partial")

    def frame_selection_dict(self) -> dict[str, Any]:
        enabled = bool(
            self.frame_sel_sharp_only
            or self.frame_sel_spatial
            or self.frame_sel_max_frames > 0
            or self.frame_sel_export_fps > 0.0
        )
        overlap_only = bool(self.frame_sel_spatial and self.frame_sel_overlap_only and self.frame_sel_max_frames == 0)
        return {
            "enabled": enabled,
            "sharp_only": bool(self.frame_sel_sharp_only),
            "min_sharpness_ratio": float(self.frame_sel_min_sharpness_pct) / 100.0,
            "spatial_select": bool(self.frame_sel_spatial),
            "max_overlap_pct": float(self.frame_sel_max_overlap_pct),
            "target_max_frames": int(max(0, self.frame_sel_max_frames)),
            "target_export_fps": -1.0 if overlap_only else float(max(0.0, self.frame_sel_export_fps)),
            "exact_operator_masks": self.exact_operator_masks and self.can_refine_operator_masks(),
        }

    def frame_sel_export_fps_index(self) -> int:
        fps = float(self.frame_sel_export_fps)
        best_idx = 0
        best_err = abs(self.EXPORT_FPS_STOPS[0] - fps)
        for i in range(1, len(self.EXPORT_FPS_STOPS)):
            err = abs(self.EXPORT_FPS_STOPS[i] - fps)
            if err < best_err:
                best_err = err
                best_idx = i
        return best_idx

    def set_frame_sel_export_fps_index(self, idx: float) -> None:
        clamped_idx = max(0, min(len(self.EXPORT_FPS_STOPS) - 1, int(round(float(idx)))))
        self.set_frame_sel_export_fps(self.EXPORT_FPS_STOPS[clamped_idx])

    def set_frame_sel_export_fps(self, fps: float) -> None:
        val = float(fps)
        clamped = max(0.1, min(30.0, val))
        if (abs(clamped - self.frame_sel_export_fps) < 1e-6 and self.frame_sel_max_frames == 0
                and not self.frame_sel_overlap_only):
            return
        self.frame_sel_export_fps = clamped
        self.frame_sel_max_frames = 0
        self.frame_sel_overlap_only = False
        self.refresh_frame_proposal()
        self.touch(timeline=False)

    def tracked_video_duration_sec(self) -> float:
        p = self.frame_proposal
        if isinstance(p, dict):
            dur = float(p.get("tracked_duration_sec", 0.0) or 0.0)
            if dur > 0.5:
                return dur
        return float(self.duration or 0.0) if float(self.duration or 0.0) > 0.5 else 0.0

    def estimated_export_frames(self) -> int:
        p = self.frame_proposal if isinstance(self.frame_proposal, dict) else None
        dur = self.tracked_video_duration_sec()
        if dur <= 0.5:
            return int(p.get("auto_target_frames", 0) or 0) if p else 0
        tot = int(p.get("total_keyframes", 0) or 0) if p else 0
        if tot <= 0:
            tot = int(self.kept_count() if self.frame_count else 0)
        fps = max(0.1, float(self.frame_sel_export_fps or 2.0))
        est = max(2, int(round(dur * fps)))
        return min(tot, est) if tot > 0 else est

    def toggle_frame_sel_sharp_only(self) -> None:
        self.frame_sel_sharp_only = not self.frame_sel_sharp_only
        self.refresh_frame_proposal()
        self.touch(timeline=False)

    def toggle_frame_sel_spatial(self) -> None:
        self.frame_sel_spatial = not self.frame_sel_spatial
        self.refresh_frame_proposal()
        self.touch(timeline=False)

    def toggle_frame_sel_overlap_only(self) -> None:
        self.frame_sel_overlap_only = not self.frame_sel_overlap_only
        if self.frame_sel_overlap_only:
            self.frame_sel_spatial = True
            self.frame_sel_max_frames = 0
        self.refresh_frame_proposal()
        self.touch(timeline=False)

    def toggle_slam_no_dense(self) -> None:
        if self.slam_phase not in ("ready", "stopped"):
            return
        self.slam_no_dense = not self.slam_no_dense
        self.touch(timeline=False)

    def toggle_slam_ignore_sky(self) -> None:
        if self.slam_phase not in ("ready", "stopped"):
            return
        self.slam_ignore_sky = not self.slam_ignore_sky
        self.touch(timeline=False)

    def set_followed_submap(self, clip_index: int) -> None:
        if self.session is None or not hasattr(self.session, "set_followed_submap"):
            return
        try:
            self.session.set_followed_submap(int(clip_index))
        except Exception:
            return
        self.touch()

    def has_simultaneous_take_groups(self) -> bool:
        if any(int(c.get("take_group_index", -1)) >= 0 for c in (self.clips or ())):
            return True
        snap_groups = (self.snap or {}).get("clip_take_group_indices") or ()
        return any(int(g) >= 0 for g in snap_groups)

    def clip_calib_badge(self, index: int) -> tuple[str, str, str]:
        if not 0 <= index < len(self.clips):
            return ("", "", "")
        clip = self.clips[index]
        kind = str(clip.get("tracking_calibration_kind") or "")
        if not kind or kind == "unknown":
            return ("", "", "")
        eis = int(clip.get("eis_status", -1))
        has_att = bool(clip.get("has_attitude", False))
        if kind == "dual_fisheye":
            if eis > 0:
                return (
                    "pill-warn",
                    _tr("capture.clip_badge_dual_fisheye_eis", "Dual Fisheye · EIS"),
                    _tr(
                        "capture.clip_badge_tip_eis",
                        "Electronic image stabilization is active on this clip; camera crop/dewarp can reduce cross-clip alignment accuracy.",
                    ),
                )
            label = (
                _tr("capture.clip_badge_dual_fisheye_gyro", "Dual Fisheye + Gyro")
                if has_att
                else _tr("capture.clip_badge_dual_fisheye", "Dual Fisheye")
            )
            tip = _tr(
                "capture.clip_badge_tip_embedded",
                "Embedded camera lens calibration available for accurate tracking.",
            )
            return ("pill-ok", label, tip)
        if kind == "embedded_fisheye":
            if eis > 0:
                return (
                    "pill-warn",
                    _tr("capture.clip_badge_fisheye_eis", "Fisheye · EIS"),
                    _tr(
                        "capture.clip_badge_tip_eis",
                        "Electronic image stabilization is active on this clip; camera crop/dewarp can reduce cross-clip alignment accuracy.",
                    ),
                )
            label = (
                _tr("capture.clip_badge_fisheye_gyro", "Fisheye + Gyro")
                if has_att
                else _tr("capture.clip_badge_fisheye", "Fisheye")
            )
            tip = _tr(
                "capture.clip_badge_tip_embedded",
                "Embedded camera lens calibration available for accurate tracking.",
            )
            return ("pill-ok", label, tip)
        if kind == "embedded_pinhole":
            if eis > 0:
                return (
                    "pill-warn",
                    _tr("capture.clip_badge_pinhole_eis", "Calibrated · EIS"),
                    _tr(
                        "capture.clip_badge_tip_eis",
                        "Electronic image stabilization is active on this clip; camera crop/dewarp can reduce cross-clip alignment accuracy.",
                    ),
                )
            label = (
                _tr("capture.clip_badge_pinhole_gyro", "Calibrated + Gyro")
                if has_att
                else _tr("capture.clip_badge_pinhole", "Calibrated")
            )
            tip = _tr(
                "capture.clip_badge_tip_embedded",
                "Embedded camera lens calibration available for accurate tracking.",
            )
            return ("pill-ok", label, tip)
        if kind == "auto_pinhole":
            if eis > 0:
                return (
                    "pill-warn",
                    _tr("capture.clip_badge_auto_eis", "Auto Pinhole · EIS"),
                    _tr(
                        "capture.clip_badge_tip_eis",
                        "Electronic image stabilization is active on this clip; camera crop/dewarp can reduce cross-clip alignment accuracy.",
                    ),
                )
            if not has_att:
                return (
                    "pill-warn",
                    _tr("capture.clip_badge_auto_no_gyro", "Auto Pinhole · No Gyro"),
                    _tr(
                        "capture.clip_badge_tip_auto",
                        "Using automatic pinhole intrinsics without embedded gyroscope priors; provide a calibration JSON for tighter accuracy.",
                    ),
                )
            return (
                "pill-dim",
                _tr("capture.clip_badge_auto_gyro", "Auto Pinhole + Gyro"),
                _tr(
                    "capture.clip_badge_tip_auto",
                    "Using automatic pinhole intrinsics; embedded gyroscope is available.",
                ),
            )
        return ("", "", "")

    def mixed_calibration_warning(self) -> str:
        if len(self.clips) < 2 or self.calibration_path:
            return ""
        kinds = [str(c.get("tracking_calibration_kind") or "") for c in self.clips]
        has_embedded = any(k in ("embedded_fisheye", "embedded_pinhole", "dual_fisheye") for k in kinds)
        has_auto = any(k == "auto_pinhole" for k in kinds)
        eis_vals = [int(c.get("eis_status", -1)) for c in self.clips]
        has_eis_on = any(e > 0 for e in eis_vals)
        has_eis_off = any(e == 0 for e in eis_vals)
        if (has_embedded and has_auto) or (has_eis_on and has_eis_off):
            return _tr(
                "capture.mixed_calibration_warning",
                "Mixed calibration or stabilization across clips — clips using EIS or automatic pinhole fallback may align less tightly than embedded-fisheye clips.",
            )
        return ""

    def slam_execution_mode(self) -> dict[str, Any] | None:
        n_clips = max(len(self.clips), len(self.video_paths))
        if (
            self.source_kind != "video"
            or n_clips < 2
            or self.lens_count != 1
            or bool(self.calibration_info.get("cameras"))
            or bool((self.metadata or {}).get("spherical_projection"))
        ):
            return None
        workers: int | None = None
        resolve_workers = getattr(getattr(lf, "slam", None), "_capture_submap_workers", None)
        if callable(resolve_workers):
            try:
                raw = resolve_workers(n_clips, self.duration, self.capture_range)
                if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
                    workers = raw
            except Exception:
                workers = None
        if workers is None:
            is_default_range = not bool(self._excluded_clips)
            if is_default_range:
                rng = getattr(self, "capture_range", None)
                if rng is not None and hasattr(rng, "is_default"):
                    try:
                        is_default_range = bool(rng.is_default(float(self.duration or 0.0)))
                    except Exception:
                        is_default_range = not (
                            self.excluded
                            or self.range_in > 0.0
                            or (self.duration > 0.0 and self.range_out < self.duration - 1e-3)
                        )
                else:
                    is_default_range = not (
                        self.excluded
                        or self.range_in > 0.0
                        or (self.duration > 0.0 and self.range_out < self.duration - 1e-3)
                    )
            workers = min(4, n_clips) if is_default_range else 1
        if workers >= 2:
            return {
                "mode": "parallel",
                "clips": n_clips,
                "workers": workers,
                "reason_non_default_range": False,
            }
        return {
            "mode": "sequential",
            "clips": n_clips,
            "workers": 1,
            "reason_non_default_range": True,
        }

    def set_camera_color_mode(self, mode: str) -> None:
        allowed = ("default", "clip", "group") if self.has_simultaneous_take_groups() else ("default", "clip")
        if mode not in allowed:
            mode = "default"
        self.camera_color_mode = mode
        self._hovered_legend_bucket = None
        if self.publisher is not None and hasattr(self.publisher, "set_camera_color_mode"):
            try:
                self.publisher.set_camera_color_mode(mode)
            except Exception:
                pass
        self.touch(timeline=False)

    def cycle_camera_color_mode(self) -> None:
        order = ("default", "clip", "group") if self.has_simultaneous_take_groups() else ("default", "clip")
        cur = getattr(self, "camera_color_mode", "default")
        idx = (order.index(cur) + 1) % len(order) if cur in order else 0
        self.set_camera_color_mode(order[idx])

    def set_timeline_hover_time(self, timestamp: float | None) -> None:
        val = float(timestamp) if timestamp is not None else None
        if val == getattr(self, "_timeline_hover_time", None):
            return
        self._timeline_hover_time = val
        setter = getattr(self.publisher, "set_timeline_hover_time", None) if self.publisher is not None else None
        if callable(setter):
            try:
                setter(val)
            except Exception:
                pass

    def set_hovered_loop_arc(self, arc: tuple[float, float] | None) -> None:
        val = (float(arc[0]), float(arc[1])) if arc is not None else None
        if val == getattr(self, "_hovered_loop_arc", None):
            return
        self._hovered_loop_arc = val
        setter = getattr(self.publisher, "set_hovered_loop_arc", None) if self.publisher is not None else None
        if callable(setter):
            try:
                setter(val)
            except Exception:
                pass

    def set_hovered_legend_bucket(self, bucket: int | None) -> None:
        val = int(bucket) if bucket is not None else None
        if val == getattr(self, "_hovered_legend_bucket", None):
            return
        self._hovered_legend_bucket = val
        setter = getattr(self.publisher, "set_hovered_legend_bucket", None) if self.publisher is not None else None
        if callable(setter):
            try:
                setter(val)
            except Exception:
                pass

    def camera_color_legend_entries(self) -> list[tuple[int, str, str]]:
        mode = getattr(self, "camera_color_mode", "default")
        if mode == "default" or not self.step5_cameras_visible():
            return []
        snap = self.snap or {}
        if mode == "group" and self.has_simultaneous_take_groups():
            seen: dict[int, str] = {}
            has_ungrouped = False
            snap_groups = snap.get("clip_take_group_indices") or ()
            snap_labels = snap.get("clip_take_labels") or ()
            if snap_groups:
                for i, g in enumerate(snap_groups):
                    gi = int(g)
                    if gi < 0:
                        has_ungrouped = True
                    elif gi not in seen:
                        lbl = str(snap_labels[i]) if i < len(snap_labels) and snap_labels[i] else ""
                        seen[gi] = lbl or _tr("capture.take_group_short", "Group {index}").format(index=gi + 1)
            else:
                for c in self.clips or ():
                    g = int(c.get("take_group_index", -1))
                    if g < 0:
                        has_ungrouped = True
                    elif g not in seen:
                        tlabel = str(c.get("take_start_label") or "")
                        seen[g] = (
                            _tr("capture.take_group_short_time", "Group {index} · {time}").format(
                                index=g + 1, time=tlabel,
                            )
                            if tlabel
                            else _tr("capture.take_group_short", "Group {index}").format(index=g + 1)
                        )
            items = [
                (g, CAMERA_COLOR_PALETTE[g % len(CAMERA_COLOR_PALETTE)], label)
                for g, label in sorted(seen.items())
            ]
            if has_ungrouped:
                items.append((-2, CAMERA_COLOR_UNGROUPED, _tr("capture.take_group_ungrouped", "Ungrouped")))
            return items
        # In ByClip mode, prefer snapshot source_video_paths order because backend auto-ordering
        # defines the source_video_index used to color camera frustums and trajectory segments.
        snap_paths = snap.get("source_video_paths") or ()
        if snap_paths:
            clip_display_by_path: dict[str, str] = {}
            for c in self.clips or ():
                cp = str(c.get("path") or "")
                dn = str(c.get("display_name") or "")
                if cp and dn:
                    clip_display_by_path[cp] = dn
            names = [clip_display_by_path.get(str(p), Path(str(p)).name) for p in snap_paths]
        elif self.clips:
            names = [str(c.get("display_name") or Path(str(c.get("path", ""))).name) for c in self.clips]
        else:
            vpaths = self.video_paths or ()
            names = [Path(str(p)).name for p in vpaths]
        if len(names) < 2:
            return []
        return [
            (i, CAMERA_COLOR_PALETTE[i % len(CAMERA_COLOR_PALETTE)], name)
            for i, name in enumerate(names)
        ]

    def camera_color_legend_items(self) -> list[tuple[str, str]]:
        return [(hex_col, label) for _bucket, hex_col, label in self.camera_color_legend_entries()]

    def step5_cameras_visible(self) -> bool:
        settings = lf.get_render_settings()
        if settings is not None and hasattr(settings, "show_camera_frustums"):
            return bool(settings.show_camera_frustums)
        return bool(self.visual_opts.get("show_camera_frustum", True))

    def toggle_step5_cameras(self) -> None:
        next_val = not self.step5_cameras_visible()
        self.visual_opts["show_camera_frustum"] = next_val
        settings = lf.get_render_settings()
        if settings is not None and hasattr(settings, "show_camera_frustums"):
            settings.show_camera_frustums = next_val
        if self.publisher is not None:
            try:
                self.publisher.set_visual_options(dict(self.visual_opts))
            except Exception:
                pass
        if next_val and getattr(self, "_proposed_cameras_deferred", False):
            self._apply_proposed_cameras_to_viewport(getattr(self, "_pending_proposed_camera_ids", None))
        self.touch(timeline=False)

    def set_frame_sel_min_sharpness_pct(self, pct: float) -> None:
        clamped = float(max(0.0, min(100.0, round(float(pct)))))
        if abs(clamped - self.frame_sel_min_sharpness_pct) < 1e-6:
            return
        self.frame_sel_min_sharpness_pct = clamped
        self.refresh_frame_proposal()
        self.touch(timeline=False)

    def set_frame_sel_max_overlap_pct(self, pct: float) -> None:
        clamped = float(max(20.0, min(100.0, round(float(pct)))))
        if abs(clamped - self.frame_sel_max_overlap_pct) < 1e-6:
            return
        self.frame_sel_max_overlap_pct = clamped
        self.refresh_frame_proposal()
        self.touch(timeline=False)

    def set_frame_sel_max_frames(self, count: float) -> None:
        clamped = int(max(0, round(float(count))))
        if clamped == self.frame_sel_max_frames and not (clamped > 0 and self.frame_sel_overlap_only):
            return
        self.frame_sel_max_frames = clamped
        if clamped > 0:
            self.frame_sel_overlap_only = False
        self.refresh_frame_proposal()
        self.touch(timeline=False)

    def refresh_frame_proposal(self) -> None:
        if self.session is None or self.slam_phase != "done":
            return
        propose_fn = getattr(self.session, "propose_keyframes", None)
        if not callable(propose_fn):
            return
        self._proposal_seq += 1
        if self._proposal_future is not None and not self._proposal_future.done():
            return
        self._submit_frame_proposal()

    def _submit_frame_proposal(self) -> None:
        if self.session is None or self.slam_phase != "done":
            return
        propose_fn = getattr(self.session, "propose_keyframes", None)
        if not callable(propose_fn):
            return
        seq = self._proposal_seq
        sel = self.frame_selection_dict()
        self._proposal_inflight_seq = seq
        if not sel["enabled"]:
            total = int((self.snap or {}).get("keyframes", 0) or 0)
            self.frame_proposal = {
                "total_keyframes": total,
                "proposed_keyframes": total,
                "blurry_rejected": 0,
                "spatial_rejected": 0,
                "median_sharpness": 0.0,
            }
            if counts := self._keyframes_by_clip:
                self.frame_proposal["proposed_by_clip"] = counts
            self._proposal_future = None
            self._apply_proposed_cameras_to_viewport(None)
            return
        # Once sharpness scores are already cached/precomputed, proposal selection is pure in-memory
        # O(N) C++ (< 1 ms): run inline for zero-frame-latency live frustum scrubbing while dragging.
        cache_warm = (
            self._proposal_future is None
            and isinstance(self.frame_proposal, dict)
            and float(self.frame_proposal.get("median_sharpness", 0.0) or 0.0) > 0.0
        )
        if cache_warm:
            try:
                res = propose_fn(
                    sharp_only=sel["sharp_only"],
                    min_sharpness_ratio=sel["min_sharpness_ratio"],
                    spatial_select=sel["spatial_select"],
                    max_overlap_pct=sel["max_overlap_pct"],
                    target_max_frames=sel["target_max_frames"],
                    target_export_fps=sel["target_export_fps"],
                )
                if isinstance(res, dict):
                    self.frame_proposal = res
                    self._apply_proposed_cameras_to_viewport(res.get("selected_camera_ids"))
                    return
            except Exception:
                pass
        fut = self.pool.submit(
            propose_fn,
            sharp_only=sel["sharp_only"],
            min_sharpness_ratio=sel["min_sharpness_ratio"],
            spatial_select=sel["spatial_select"],
            max_overlap_pct=sel["max_overlap_pct"],
            target_max_frames=sel["target_max_frames"],
            target_export_fps=sel["target_export_fps"],
        )
        fut.add_done_callback(lambda _f: lf.ui.request_redraw())
        self._proposal_future = fut

    def _poll_frame_proposal(self) -> bool:
        if self._proposal_future is None or not self._proposal_future.done():
            return False
        fut, self._proposal_future = self._proposal_future, None
        try:
            res = fut.result()
            if isinstance(res, dict):
                self.frame_proposal = res
                self._apply_proposed_cameras_to_viewport(res.get("selected_camera_ids"))
        except Exception:
            pass
        if self._proposal_seq > self._proposal_inflight_seq:
            self._submit_frame_proposal()
        return True

    def kept_indices(self) -> list[int]:
        if self.frame_count <= 0 or not self.frame_times:
            return []
        if self.source is None:
            return []
        selection = self.capture_range
        if self.extraction.enabled:
            selection = self._copy_capture_range(timing_only=True)
        return self._select_frames_for_lens(self.source, selection, self._active_timeline_lens())

    def kept_count(self) -> int:
        return len(self.kept_indices())

    def kept_set(self) -> set[int]:
        return set(self.kept_indices())

    def _copy_capture_range(self, *, timing_only=False):
        rng = lf.capture.CaptureRange()
        rng.in_time = self.capture_range.in_time
        rng.out_time = self.capture_range.out_time
        rng.excluded_spans = list(self.capture_range.excluded_spans)
        if timing_only:
            return rng
        rng.density = self.capture_range.density
        rng.clip_density = list(self.capture_range.clip_density)
        if hasattr(rng, "clip_density_param") and hasattr(self.capture_range, "clip_density_param"):
            rng.clip_density_param = list(self.capture_range.clip_density_param)
        rng.every_n = self.capture_range.every_n
        rng.min_distance_m = self.capture_range.min_distance_m
        rng.min_angle_deg = self.capture_range.min_angle_deg
        rng.target_fps = self.capture_range.target_fps
        return rng

    # ------------------------------------------------------------------ Stage 3: Unified Masking
    def _lens_shape(self, lens: int) -> tuple[int, int]:
        frame = self.displayed[1] if lens == 0 else self.displayed[2]
        if frame is not None:
            h, w = int(frame.shape[0]), int(frame.shape[1])
            limit = mk.PREVIEW_PX if self.lens_count > 1 else MONO_FRAME_PREVIEW_MAX_DIM
            scale = min(1.0, limit / max(h, w))
            return max(1, round(h * scale)), max(1, round(w * scale))
        c = self.circles[lens] if lens < len(self.circles) else None
        if c is not None:
            return int(c.shape[0]), int(c.shape[1])
        return (mk.PREVIEW_PX, mk.PREVIEW_PX)

    def _brush_radius_fraction(self, extent: int) -> float:
        return self.brush_px / max(1, min(extent, mk.PREVIEW_PX))

    def _mask_clip(self, frame: int) -> int:
        return int(self.source.clip_index_for_frame(frame)) if len(self.clips) > 1 else 0

    def _sam_enabled_in_clip(self, clip: int) -> bool:
        if len(self.clips) > 1:
            return self.sam_clip_enabled.get(clip, False)
        return bool(self.mask_presets.get("operator"))

    def sam_enabled_for(self, frame: int) -> bool:
        return self._sam_enabled_in_clip(self._mask_clip(frame))

    def has_sam_edit(self) -> bool:
        clip = self._mask_clip(self.frame)
        return (clip in self.sam_seeds or any(index == clip for index, _ in self.mask_range_jobs)
                or (self.extraction.people_masks_only(self)
                    and any(self._mask_clip(frame) == clip for _, frame in self.sam_single)))

    def _set_sam_enabled(self, clip: int, enabled: bool) -> bool:
        enabled = bool(enabled)
        if len(self.clips) > 1:
            prev = self.sam_clip_enabled.get(clip, False)
            if prev == enabled:
                return False
            if enabled:
                self.sam_clip_enabled[clip] = True
            else:
                self.sam_clip_enabled.pop(clip, None)
            return True
        prev = bool(self.mask_presets.get("operator", False))
        if prev == enabled:
            return False
        self.mask_presets["operator"] = enabled
        return True

    def _combined_erase_for(self, lens: int, frame_idx: int) -> lf.Tensor | None:
        st_erase = self._static_erase_for(frame_idx)[lens]
        src_idx = self._source_frame_for_lens(lens, frame_idx)
        fr_erase = self.frame_erase.get((lens, src_idx)) if src_idx is not None else None
        if st_erase is None:
            return fr_erase
        if fr_erase is None:
            return st_erase
        h, w = self._lens_shape(lens)
        return lf.capture.combine_paint_masked_u8(h, w, st_erase, fr_erase, None)

    def effective_occluder(self, lens: int, frame_idx: int) -> lf.Tensor | None:
        if not self.mask_presets.get("rim", False) or lens >= len(self.occluders):
            return None
        occ = self.occluders[lens]
        if occ is None:
            return None
        erase = self._combined_erase_for(lens, frame_idx)
        if erase is None:
            return occ
        h, w = self._lens_shape(lens)
        return lf.capture.combine_paint_masked_u8(h, w, occ, None, erase)

    def sam_mask_for(self, lens: int, frame_idx: int) -> lf.Tensor | None:
        if not self.sam_enabled_for(frame_idx):
            return None
        src_idx = self._source_frame_for_lens(lens, frame_idx)
        if src_idx is None:
            return None
        h, w = self._lens_shape(lens)
        key = (lens, src_idx)
        single = self.sam_single.get(key)
        job = self.mask_range_jobs.get((self._mask_clip(frame_idx), lens))
        tracked = mk.valid_to_masked(job.preview_mask(int(src_idx)), h, w) if job is not None else None
        erase = self._combined_erase_for(lens, frame_idx)
        base = single if tracked is None else (
            tracked if single is None else lf.capture.combine_paint_masked_u8(h, w, tracked, single, None)
        )
        if base is None or erase is None:
            return base
        return lf.capture.combine_paint_masked_u8(h, w, base, None, erase)

    # ------------------------------------------------------------------ Automatic Operator Masking
    def can_edit_masks(self) -> bool:
        return bool(not getattr(self, "loading", False) and getattr(self, "slam_phase", "ready") in ("ready", "stopped"))

    def can_edit_static_masks(self) -> bool:
        return bool(
            self.source is not None
            and self.can_edit_masks()
            and self._people_range is None
            and not self.operator_mask_running()
            and not self.slam_in_progress()
        )

    def operator_mask_supported(self) -> bool:
        return bool(
            getattr(self, "source", None) is not None
            and getattr(self, "source_kind", "") == "video"
            and getattr(self, "is_fisheye", False)
            and getattr(self, "lens_count", 1) == 2
        )

    def operator_mask_job_supported(self) -> bool:
        src = getattr(self, "source", None)
        return bool(
            self.operator_mask_supported()
            and callable(getattr(src, "find_operator_masks", None))
        )

    def _operator_mask_cache_key(self) -> tuple[Any, ...]:
        rng = getattr(self, "capture_range", None)
        density_mode = getattr(rng, "density", None) if rng is not None else None
        every_n = int(getattr(rng, "every_n", 1) or 1) if rng is not None else 1
        min_dist = round(float(getattr(rng, "min_distance_m", 0.0) or 0.0), 4) if rng is not None else 0.0
        target_fps = round(float(getattr(rng, "target_fps", 0.0) or 0.0), 4) if rng is not None else 0.0
        clip_density = tuple(getattr(rng, "clip_density", ()) or ()) if rng is not None else ()
        clip_density_param = tuple(getattr(rng, "clip_density_param", ()) or ()) if rng is not None else ()
        return (
            id(getattr(self, "source", None)),
            round(float(getattr(self, "range_in", 0.0)), 4),
            round(float(getattr(self, "range_out", 0.0)), 4),
            tuple((round(float(a), 4), round(float(b), 4)) for a, b in (getattr(self, "excluded", ()) or ())),
            density_mode,
            every_n,
            min_dist,
            target_fps,
            clip_density,
            clip_density_param,
            getattr(self, "color_revision", 0),
        )

    def operator_mask_running(self) -> bool:
        job = getattr(self, "_operator_mask_job", None)
        return bool(job is not None and not getattr(self, "_operator_mask_terminal_handled", False))

    def operator_mask_has_terminal_status(self) -> bool:
        job = getattr(self, "_operator_mask_job", None)
        st = getattr(self, "operator_mask_status", None) or {}
        return bool(
            job is not None
            and getattr(self, "_operator_mask_terminal_handled", False)
            and st.get("done", False)
            and not st.get("cancelled", False)
            and getattr(self, "_operator_mask_key", None) == self._operator_mask_cache_key()
            and bool(getattr(self, "operator_mask_result_status", ""))
        )

    def operator_mask_has_result(self) -> bool:
        return bool(
            self.operator_mask_has_terminal_status()
            and getattr(self, "operator_mask_result_status", "") in ("masked", "partial", "not_found")
        )

    def operator_mask_has_masks(self) -> bool:
        return self.operator_mask_frame_count() > 0

    def operator_mask_frame_count(self) -> int:
        if not getattr(self, "auto_operator_mask", False) or not self.operator_mask_has_result():
            return 0
        if getattr(self, "operator_mask_result_status", "") not in ("masked", "partial"):
            return 0
        job = getattr(self, "_operator_mask_job", None)
        if job is None:
            return 0
        try:
            pair_fn = getattr(job, "masked_pair_count", None)
            if callable(pair_fn):
                return int(pair_fn())
            return max(int(job.frame_count(0)), int(job.frame_count(1)))
        except Exception:
            return 0

    def operator_mask_needs_run(self) -> bool:
        return bool(
            getattr(self, "auto_operator_mask", False)
            and self.operator_mask_job_supported()
            and not self.operator_mask_running()
            and not self.operator_mask_has_result()
        )

    def can_run_operator_mask(self, *, allow_stopped: bool = False) -> bool:
        del allow_stopped
        return bool(
            self.operator_mask_job_supported()
            and getattr(self, "auto_operator_mask", False)
            and self.can_edit_masks()
            and self.people_proposal is None
            and self._people_range is None
            and self._active_range_job is None
            and not self.operator_mask_running()
        )

    def _operator_mask_ui_key(self) -> tuple[Any, ...]:
        st = getattr(self, "operator_mask_status", None) or {}
        return (
            id(getattr(self, "_operator_mask_job", None)),
            bool(getattr(self, "auto_operator_mask", False)),
            self.operator_mask_running(),
            self.operator_mask_has_result(),
            self.operator_mask_has_terminal_status(),
            getattr(self, "operator_mask_result_status", ""),
            getattr(self, "_operator_mask_preview_rev", 0),
            st.get("phase", ""),
            st.get("completed", 0),
            st.get("total", 0),
            st.get("lens", 0),
            round(float(st.get("progress", 0.0) or 0.0), 3),
        )

    def _retire_operator_job(self, job) -> None:
        if job is None:
            return
        try:
            job.cancel()
        except Exception:
            pass
        wait_fn = getattr(job, "wait", None)
        pool = getattr(self, "pool", None)
        if callable(wait_fn) and pool is not None and hasattr(pool, "submit"):
            try:
                # Hold job reference on the pool thread so destructor join never blocks the UI thread.
                pool.submit(lambda j=job: j.wait())
            except Exception:
                pass

    def _invalidate_operator_mask_if_stale(self) -> None:
        key = getattr(self, "_operator_mask_key", None)
        if key is not None and key != self._operator_mask_cache_key():
            self.invalidate_operator_mask()

    def invalidate_operator_mask(self) -> None:
        job = getattr(self, "_operator_mask_job", None)
        had_state = bool(
            job is not None
            or getattr(self, "operator_mask_status", None)
            or getattr(self, "operator_mask_result_status", "")
            or getattr(self, "_operator_mask_key", None) is not None
        )
        if job is not None:
            self._retire_operator_job(job)
        self._operator_mask_job = None
        self.operator_mask_status = {}
        self.operator_mask_result_status = ""
        self._operator_mask_key = None
        self._operator_mask_continue = None
        self._operator_mask_terminal_handled = False
        self._operator_mask_preview = [None, None]
        self._operator_mask_preview_masks = [None, None]
        self._operator_mask_job_preview_rev = 0
        self._operator_mask_preview_rev = getattr(self, "_operator_mask_preview_rev", 0) + 1
        if had_state:
            if getattr(self, "source", None) is not None and hasattr(self, "_update_coverage"):
                self._update_coverage()
            if hasattr(self, "wells_rev"):
                self.wells_rev += 1
            if hasattr(self, "lanes_rev"):
                self.lanes_rev += 1
            if hasattr(self, "touch"):
                self.touch()

    def cancel_operator_mask(self) -> None:
        job = getattr(self, "_operator_mask_job", None)
        if job is not None:
            try:
                job.cancel()
            except Exception:
                pass
        self._operator_mask_continue = None
        self._operator_mask_key = None
        self._operator_mask_preview = [None, None]
        self._operator_mask_preview_masks = [None, None]
        self._operator_mask_job_preview_rev = 0
        self._operator_mask_preview_rev += 1
        self.wells_rev += 1
        self.touch()

    def start_operator_mask(self, *, continue_action: Any = None, from_slam: bool = False) -> bool:
        if not self.can_run_operator_mask(allow_stopped=from_slam):
            return False
        self.brush_end()
        self.cancel_people()
        self._stop_timeline_transport()
        self.sam.close()
        prev = self._operator_mask_job
        if prev is not None:
            self._retire_operator_job(prev)
        self.error = ""
        self._operator_mask_preview = [None, None]
        self._operator_mask_preview_masks = [None, None]
        self._operator_mask_job_preview_rev = 0
        self._operator_mask_preview_rev += 1
        self.operator_mask_result_status = ""
        self._operator_mask_terminal_handled = False
        cache_key = self._operator_mask_cache_key()
        mask_fps = float(self.source_video_fps() or self.slam_fps_max() or 30.0)
        try:
            job = self.source.find_operator_masks(
                self.capture_range,
                fps=mask_fps,
                **self.color_arguments(),
            )
        except Exception as error:
            self.error = lf.ui.tr("capture.err_operator_mask_failed").format(error=error)
            self._operator_mask_job = None
            self.operator_mask_status = {}
            self.operator_mask_result_status = ""
            self._operator_mask_key = None
            self._operator_mask_continue = None
            self._operator_mask_terminal_handled = False
            if self.source is not None:
                self._update_coverage()
            self.wells_rev += 1
            self.lanes_rev += 1
            self.touch()
            return False
        self._operator_mask_job = job
        self._operator_mask_key = cache_key
        self._operator_mask_continue = continue_action
        # Keep initial cached status non-terminal so _poll_operator_mask processes even immediate completion once.
        self.operator_mask_status = {"running": True, "done": False, "cancelled": False, "phase": "loading", "progress": 0.0}
        if self.stage != 3:
            self.stage = 3
            if self.status.get(2) == "ready":
                self.status[2] = "done"
        self.set_timeline_mode("mask")
        if self.capture_path and not self.timeline_is_visible():
            self.show_timeline()
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()
        return True

    def continue_to_slam(self) -> None:
        if (self.loading or self.operator_mask_running()
                or self._people_range is not None or self._active_range_job is not None):
            return
        if self.people_proposal is not None:
            self.cancel_people()
        if self.operator_mask_needs_run():
            self.start_operator_mask(continue_action="stage4", from_slam=True)
            return
        self.open_stage(4)

    def _poll_operator_mask(self) -> bool:
        job = getattr(self, "_operator_mask_job", None)
        if job is None or getattr(self, "_operator_mask_terminal_handled", False):
            return False
        changed = False
        try:
            st = dict(job.status())
        except Exception:
            return False
        if st != self.operator_mask_status:
            self.operator_mask_status = st
            changed = True
        if not st.get("done", False):
            live_fn = getattr(job, "live_preview", None)
            if callable(live_fn):
                try:
                    raw = live_fn()
                except Exception:
                    raw = None
                if isinstance(raw, tuple):
                    if len(raw) >= 5:
                        left, right, mleft, mright, rev = raw[:5]
                    elif len(raw) >= 3:
                        left, right, rev = raw[:3]
                        mleft = mright = None
                    else:
                        left = right = mleft = mright = None
                        rev = 0
                    rev_i = int(rev or 0)
                    if rev_i > 0 and rev_i != getattr(self, "_operator_mask_job_preview_rev", 0):
                        if left is not None:
                            self._operator_mask_preview[0] = left
                            self._operator_mask_preview_masks[0] = mleft
                        if right is not None:
                            self._operator_mask_preview[1] = right
                            self._operator_mask_preview_masks[1] = mright
                        self._operator_mask_job_preview_rev = rev_i
                        self._operator_mask_preview_rev += 1
                        self.wells_rev += 1
                        changed = True
            return changed

        # Terminal transition — executed strictly once per job.
        self._operator_mask_terminal_handled = True
        self._operator_mask_preview = [None, None]
        self._operator_mask_preview_masks = [None, None]
        self._operator_mask_job_preview_rev = 0
        self._operator_mask_preview_rev += 1
        cont, self._operator_mask_continue = self._operator_mask_continue, None
        cancelled = bool(st.get("cancelled", False))
        res = "" if cancelled else str(st.get("operator_status") or "")
        self.operator_mask_result_status = res
        if cancelled:
            self._operator_mask_key = None
        elif st.get("error"):
            self.error = lf.ui.tr("capture.err_operator_mask_failed").format(error=st["error"])
        elif res == "missing_weights":
            self.error = lf.ui.tr("capture.operator_missing_weights")
        elif res == "failed":
            self.error = lf.ui.tr("capture.operator_failed")
        self._update_coverage()
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()
        if not cancelled and cont is not None and res in ("masked", "partial", "not_found"):
            if cont == "stage4":
                self.open_stage(4)
            elif isinstance(cont, tuple) and cont[0] == "start_slam":
                self.start_slam(confirmed_rig_order=cont[1])
        return True

    def has_raw_operator_mask_for(self, lens: int, frame_idx: int) -> bool:
        if not self.operator_mask_has_masks():
            return False
        try:
            valid = self._operator_mask_job.preview_mask(int(lens), int(frame_idx), 32, 32)
        except Exception:
            return False
        if valid is None:
            return False
        masked = mk.valid_to_masked(valid, 32, 32)
        return mk.any_nonzero(masked)

    def operator_mask_for(self, lens: int, frame_idx: int) -> lf.Tensor | None:
        if not self.operator_mask_has_masks():
            return None
        h, w = self._lens_shape(lens)
        try:
            valid = self._operator_mask_job.preview_mask(int(lens), int(frame_idx), int(w), int(h))
        except Exception:
            return None
        if valid is None:
            return None
        masked = mk.valid_to_masked(valid, h, w)
        if masked is None:
            return None
        erase = self._combined_erase_for(lens, frame_idx)
        if erase is None:
            return masked
        return lf.capture.combine_paint_masked_u8(h, w, masked, None, erase)

    def tracked_overlay_mask_for(self, lens: int, frame_idx: int) -> lf.Tensor | None:
        sam = self.sam_mask_for(lens, frame_idx)
        op = self.operator_mask_for(lens, frame_idx)
        if sam is None:
            return op
        if op is None:
            return sam
        h, w = self._lens_shape(lens)
        return lf.capture.combine_paint_masked_u8(h, w, sam, op, None)

    def _static_paint_for(self, frame: int, *, create=False):
        if len(self.clips) <= 1:
            return self.static_paint
        index = self._mask_clip(frame)
        if create:
            return self.clip_paint.setdefault(index, [None, None])
        return self.clip_paint.get(index, (None, None))

    def _static_erase_for(self, frame: int, *, create=False):
        if len(self.clips) <= 1:
            erase = getattr(self, "static_erase", None)
            if erase is None:
                if not create:
                    return (None, None)
                erase = [None, None]
                self.static_erase = erase
            return erase
        index = self._mask_clip(frame)
        clip_erase = getattr(self, "clip_erase", None)
        if clip_erase is None:
            if not create:
                return (None, None)
            clip_erase = {}
            self.clip_erase = clip_erase
        if create:
            return clip_erase.setdefault(index, [None, None])
        return clip_erase.get(index, (None, None))

    @staticmethod
    def _copy_lens_masks(mapping: dict[int, list[str]] | None) -> dict[int, list[str]]:
        return {int(k): list(v) for k, v in (mapping or {}).items() if v}

    @staticmethod
    def _copy_stashed_video_masks(
        mapping: dict[str, tuple[list[str], list[str]]] | None
    ) -> dict[str, tuple[list[str], list[str]]]:
        return {
            str(k): (list(files), list(dirs))
            for k, (files, dirs) in (mapping or {}).items()
            if files or dirs
        }

    def _snapshot_external_masks(
        self,
    ) -> tuple[
        dict[int, list[str]],
        list[str],
        dict[int, list[str]],
        dict[str, tuple[list[str], list[str]]],
        list[tuple[str | None, str | None, int, list[str], list[str]]],
        int,
        tuple[str, ...],
        dict[str, str],
    ]:
        calib_cams = tuple(str(c) for c in ((getattr(self, "calibration_info", None) or {}).get("cameras") or ()))
        return (
            self._copy_lens_masks(getattr(self, "lens_static_masks", None)),
            list(getattr(self, "dropped_mask_paths", ()) or ()),
            self._copy_lens_masks(getattr(self, "dropped_mask_dirs", None)),
            self._copy_stashed_video_masks(getattr(self, "_stashed_video_masks", None)),
            self._capture_preserved_external_masks(),
            self.mask_target_count(),
            calib_cams,
            dict(getattr(self, "_mask_video_owner", None) or {}),
        )

    @staticmethod
    def _restore_external_masks(owner, state) -> None:
        lens_masks, dropped_paths, dropped_dirs = state[:3]
        stashed = state[3] if len(state) > 3 else {}
        preserved = state[4] if len(state) > 4 else None
        snap_target_count = state[5] if len(state) > 5 else None
        snap_calib_cams = state[6] if len(state) > 6 else None
        mask_owners = state[7] if len(state) > 7 else {}
        owner.lens_static_masks = CaptureController._copy_lens_masks(lens_masks)
        owner.dropped_mask_paths = list(dropped_paths)
        owner.dropped_mask_dirs = CaptureController._copy_lens_masks(dropped_dirs)
        owner._stashed_video_masks = CaptureController._copy_stashed_video_masks(stashed)
        owner._mask_video_owner = dict(mask_owners or {})
        cur_target_count = owner.mask_target_count()
        cur_calib_cams = tuple(str(c) for c in ((getattr(owner, "calibration_info", None) or {}).get("cameras") or ()))
        has_out_of_range = any(
            int(k) < 0 or int(k) >= cur_target_count
            for k in (*owner.lens_static_masks.keys(), *owner.dropped_mask_dirs.keys())
        )
        if snap_target_count is not None and (
            cur_target_count != snap_target_count or cur_calib_cams != snap_calib_cams or has_out_of_range
        ):
            owner._reconcile_external_masks_after_calibration_change(
                int(snap_target_count), preserved or []
            )
        cache = getattr(owner, "_static_mask_preview_cache", None)
        if cache is not None:
            cache.clear()
        if hasattr(owner, "_clear_external_mask_error_if_resolved"):
            owner._clear_external_mask_error_if_resolved()
        owner.paint_rev = [r + 1 for r in owner.paint_rev]

    def _capture_preserved_external_masks(
        self,
    ) -> list[tuple[str | None, str | None, int, list[str], list[str]]]:
        lens_masks = getattr(self, "lens_static_masks", None) or {}
        mask_dirs = getattr(self, "dropped_mask_dirs", None) or {}
        stashed = getattr(self, "_stashed_video_masks", None) or {}
        mask_owners = getattr(self, "_mask_video_owner", None) or {}
        calib = getattr(self, "calibration_info", None) or {}
        calib_cams = calib.get("cameras") or ()
        positional = bool(calib.get("positional"))
        vpaths = self._ordered_clip_paths()
        entries: list[tuple[str | None, str | None, int, list[str], list[str]]] = []
        for idx in sorted({int(k) for k in lens_masks} | {int(k) for k in mask_dirs}):
            files = list(lens_masks.get(idx, ()))
            dirs = list(mask_dirs.get(idx, ()))
            if not files and not dirs:
                continue
            if calib_cams and 0 <= idx < len(calib_cams):
                cam_name: str | None = None
                norm_vpath: str | None = None
                if not positional:
                    raw_name = str(calib_cams[idx] or "").strip()
                    cam_name = raw_name or None
                if 0 <= idx < len(vpaths):
                    norm_vpath = os.path.normcase(os.path.abspath(logical_path(vpaths[idx])))
                entries.append((cam_name, norm_vpath, idx, files, dirs))
            else:
                # Partition uncalibrated masks by formerly-calibrated video provenance (if any) vs
                # genuinely shared timeline-wide masks (owner=None) so clearing calibration +
                # reordering clips never merges independent cameras' masks.
                by_owner: dict[str | None, tuple[list[str], list[str]]] = {}
                for p in files:
                    owner_v = mask_owners.get((idx, os.path.normcase(p)))
                    by_owner.setdefault(owner_v, ([], []))[0].append(p)
                for p in dirs:
                    owner_v = mask_owners.get((idx, os.path.normcase(p)))
                    by_owner.setdefault(owner_v, ([], []))[1].append(p)
                for owner_v, (o_files, o_dirs) in by_owner.items():
                    entries.append((None, owner_v, idx, o_files, o_dirs))
        for norm_vpath, (files, dirs) in sorted(stashed.items()):
            if not files and not dirs:
                continue
            entries.append((None, norm_vpath, -1, list(files), list(dirs)))
        return entries

    def _restore_preserved_external_masks(
        self,
        entries: list[tuple[str | None, str | None, int, list[str], list[str]]] | None,
        *,
        mask_paths: Sequence[str] | None = None,
    ) -> None:
        if not entries:
            self.lens_static_masks = {}
            self.dropped_mask_dirs = {}
            self._stashed_video_masks = {}
            self._mask_video_owner = {}
            self.dropped_mask_paths = []
            return
        target_count = self.mask_target_count()
        calib = getattr(self, "calibration_info", None) or {}
        calib_cams = calib.get("cameras") or ()
        positional = bool(calib.get("positional"))
        vpaths = self._ordered_clip_paths()
        norm_vpaths = [os.path.normcase(os.path.abspath(logical_path(p))) for p in vpaths]
        cam_to_idx: dict[str, int] = {}
        if calib_cams and not positional:
            for i, raw_name in enumerate(calib_cams):
                name = str(raw_name or "").strip()
                if name:
                    cam_to_idx[name] = i
        video_to_idx: dict[str, int] = {}
        if int(getattr(self, "lens_count", 1) or 1) == 1:
            for i, np in enumerate(norm_vpaths):
                video_to_idx[np] = i

        def _append_unique(bucket: list[str], items: Sequence[str]) -> None:
            for p in items:
                if not any(os.path.normcase(existing) == os.path.normcase(p) for existing in bucket):
                    bucket.append(p)

        new_static: dict[int, list[str]] = {}
        new_dirs: dict[int, list[str]] = {}
        new_stashed: dict[str, tuple[list[str], list[str]]] = {}
        new_owners: dict[tuple[int, str], str] = {}
        for cam_name, norm_vpath, old_idx, files, dirs in entries:
            new_idx: int | None = None
            if cam_name is not None and cam_name in cam_to_idx:
                new_idx = cam_to_idx[cam_name]
            elif norm_vpath is not None and norm_vpath in video_to_idx:
                new_idx = video_to_idx[norm_vpath]
            elif cam_name is None and norm_vpath is None and 0 <= int(old_idx) < target_count:
                new_idx = int(old_idx)
            if new_idx is None:
                continue
            resolved_owner = (
                norm_vpaths[new_idx]
                if (norm_vpath is not None or cam_name is not None) and 0 <= new_idx < len(norm_vpaths)
                else norm_vpath
            )
            if 0 <= new_idx < target_count:
                if files:
                    _append_unique(new_static.setdefault(new_idx, []), files)
                if dirs:
                    if cam_name is None and norm_vpath is None:
                        unowned_owners = [self._unique_owner_clip_slot(d) for d in dirs]
                        unowned_counts: dict[int, int] = {}
                        for slot in unowned_owners:
                            if slot is not None:
                                unowned_counts[slot] = unowned_counts.get(slot, 0) + 1
                        for d, owner_slot in zip(dirs, unowned_owners):
                            dst_idx = (
                                owner_slot
                                if owner_slot is not None and unowned_counts.get(owner_slot, 0) == 1
                                else new_idx
                            )
                            _append_unique(new_dirs.setdefault(dst_idx, []), [d])
                            if dst_idx != new_idx and 0 <= dst_idx < len(norm_vpaths):
                                new_owners[(dst_idx, os.path.normcase(d))] = norm_vpaths[dst_idx]
                    else:
                        _append_unique(new_dirs.setdefault(new_idx, []), dirs)
                if resolved_owner:
                    for p in (*files, *dirs):
                        new_owners[(new_idx, os.path.normcase(p))] = resolved_owner
            else:
                stash_key = resolved_owner
                if stash_key:
                    st_files, st_dirs = new_stashed.setdefault(stash_key, ([], []))
                    _append_unique(st_files, files)
                    _append_unique(st_dirs, dirs)
        self.lens_static_masks = new_static
        self.dropped_mask_dirs = new_dirs
        self._stashed_video_masks = new_stashed
        self._mask_video_owner = new_owners
        surviving_keys = {
            os.path.normcase(p)
            for bucket in (*new_static.values(), *new_dirs.values())
            for p in bucket
        }
        source_dropped = list(self.dropped_mask_paths) if mask_paths is None else list(mask_paths)
        self.dropped_mask_paths = [
            p for p in source_dropped if os.path.normcase(p) in surviving_keys
        ]

    def _reconcile_external_masks_after_calibration_change(
        self,
        old_target_count: int,
        old_preserved: list[tuple[str | None, str | None, int, list[str], list[str]]],
    ) -> None:
        if not old_preserved and not getattr(self, "dropped_mask_paths", None):
            return
        new_target_count = self.mask_target_count()
        before = self._snapshot_external_masks()
        stashed_before = getattr(self, "_stashed_video_masks", None) or {}
        dropped_before = list(getattr(self, "dropped_mask_paths", ()) or ())
        has_single_owned_dir = (
            len(dropped_before) == 1
            and Path(dropped_before[0]).is_dir()
            and self._unique_owner_clip_slot(dropped_before[0]) is not None
        )
        collapsed_drops = (
            old_target_count == 1
            and new_target_count > 1
            and not stashed_before
            and (len(dropped_before) > 1 or has_single_owned_dir)
            and not any(int(k) > 0 for k in (getattr(self, "lens_static_masks", None) or {}))
            and not any(int(k) > 0 for k in (getattr(self, "dropped_mask_dirs", None) or {}))
        )
        if collapsed_drops:
            dropped = list(self.dropped_mask_paths)
            dropped_keys = {os.path.normcase(p) for p in dropped}
            manual_files = [
                p for p in (getattr(self, "lens_static_masks", None) or {}).get(0, ())
                if os.path.normcase(p) not in dropped_keys
            ]
            manual_dirs = [
                p for p in (getattr(self, "dropped_mask_dirs", None) or {}).get(0, ())
                if os.path.normcase(p) not in dropped_keys
            ]
            self.lens_static_masks = {}
            self.dropped_mask_dirs = {}
            self.dropped_mask_paths = []
            self._ingest_dropped_mask_paths(dropped, record_undo=False)
            if manual_files:
                bucket = self.lens_static_masks.setdefault(0, [])
                existing = {os.path.normcase(p) for p in bucket}
                self.lens_static_masks[0] = [p for p in manual_files if os.path.normcase(p) not in existing] + bucket
            if manual_dirs:
                bucket = self.dropped_mask_dirs.setdefault(0, [])
                existing = {os.path.normcase(p) for p in bucket}
                self.dropped_mask_dirs[0] = [p for p in manual_dirs if os.path.normcase(p) not in existing] + bucket
        else:
            self._restore_preserved_external_masks(old_preserved)
        after = self._snapshot_external_masks()
        if after != before:
            cache = getattr(self, "_static_mask_preview_cache", None)
            if cache is not None:
                cache.clear()
            self.paint_rev = [r + 1 for r in self.paint_rev]
            self.wells_rev += 1
            self.lanes_rev += 1
            if self.source is not None:
                self._update_coverage()

    def mask_target_count(self) -> int:
        calib_cams = (getattr(self, "calibration_info", None) or {}).get("cameras") or ()
        if calib_cams:
            return len(calib_cams)
        return max(1, int(getattr(self, "lens_count", 1) or 1))

    _GENERIC_LENS_NAMES = frozenset({"lens", "cam", "camera"})

    @staticmethod
    def _fallback_lens_label(idx: int, multi: bool) -> str:
        if multi:
            return _tr("capture.mask_lens_label", "Lens {lens}").format(lens=idx + 1)
        return _tr("capture.mask_camera_label", "Camera")

    def mask_target_label(self, index: int) -> str:
        idx = int(index)
        calib_cams = (getattr(self, "calibration_info", None) or {}).get("cameras") or ()
        if 0 <= idx < len(calib_cams):
            name = str(calib_cams[idx] or "").strip()
            folded = name.casefold()
            if name and folded not in self._GENERIC_LENS_NAMES:
                dup = sum(
                    1 for cam in calib_cams if str(cam or "").strip().casefold() == folded
                ) > 1
                return f"{name} {idx + 1}" if (dup and len(calib_cams) > 1) else name
            return self._fallback_lens_label(idx, len(calib_cams) > 1)
        return self.lens_label(idx)

    def _clip_index_for_frame(self, frame_idx: int) -> int:
        clips = getattr(self, "clips", ()) or ()
        if len(clips) <= 1:
            return 0
        if self.source is not None and hasattr(self.source, "clip_index_for_frame"):
            try:
                ci = int(self.source.clip_index_for_frame(int(frame_idx)))
                return max(0, min(ci, len(clips) - 1))
            except Exception:
                pass
        for i, clip in enumerate(clips):
            start = int(clip.get("start_frame", 0))
            count = int(clip.get("frame_count", 0))
            if frame_idx < start + count:
                return i
        return len(clips) - 1

    def _external_mask_target(self, lens: int, frame_idx: int | None = None) -> int:
        idx = int(lens)
        calib_cams = (getattr(self, "calibration_info", None) or {}).get("cameras") or ()
        if (calib_cams and int(getattr(self, "lens_count", 1) or 1) == 1
                and len(getattr(self, "clips", ()) or ()) > 1):
            if 0 < idx < len(calib_cams):
                return idx
            clip = self.active_clip_index() if frame_idx is None else self._clip_index_for_frame(int(frame_idx))
            if 0 <= clip < len(calib_cams):
                return clip
        return idx

    def _unique_owner_clip_slot(self, dir_entry: str) -> int | None:
        target_count = self.mask_target_count()
        if target_count <= 1 or int(getattr(self, "lens_count", 1) or 1) != 1:
            return None
        p = Path(dir_entry)
        if p.name.lower() not in ("mask", "masks"):
            return None
        vpaths = self._ordered_clip_paths()
        if len(vpaths) != target_count:
            return None
        parent_norm = os.path.normcase(os.path.abspath(str(p.parent)))
        matches: list[int] = []
        for clip_idx, vp in enumerate(vpaths):
            clip_norm = os.path.normcase(os.path.abspath(logical_path(vp)))
            try:
                if os.path.commonpath([parent_norm, clip_norm]) == parent_norm:
                    matches.append(clip_idx)
            except ValueError:
                continue
        return matches[0] if len(matches) == 1 else None

    def _ingest_dropped_mask_paths(self, mask_paths: Sequence[str], *, record_undo: bool = False) -> None:
        normalized = [os.path.abspath(logical_path(str(mp))) for mp in mask_paths if str(mp).strip()]
        if not normalized:
            return
        if not hasattr(self, "dropped_mask_dirs"):
            self.dropped_mask_dirs = {}
        if not hasattr(self, "lens_static_masks"):
            self.lens_static_masks = {}
        before = self._snapshot_external_masks() if record_undo else None
        target_count = self.mask_target_count()
        any_file = False
        multi = len(normalized) > 1
        candidate_owners: list[int | None] = [
            self._unique_owner_clip_slot(entry) if Path(entry).is_dir() else None
            for entry in normalized
        ]
        owner_slot_counts: dict[int, int] = {}
        for slot in candidate_owners:
            if slot is not None:
                owner_slot_counts[slot] = owner_slot_counts.get(slot, 0) + 1
        used_dir_slots: set[int] = {
            slot for slot, count in owner_slot_counts.items() if count == 1
        }

        for idx, entry in enumerate(normalized):
            p = Path(entry)
            is_dir = p.is_dir()
            is_file = p.is_file()
            if not any(os.path.normcase(existing) == os.path.normcase(entry) for existing in self.dropped_mask_paths):
                self.dropped_mask_paths.append(entry)
            owner_slot = candidate_owners[idx]
            if owner_slot is not None and owner_slot_counts.get(owner_slot, 0) == 1:
                lens = owner_slot
            elif multi:
                preferred = idx if idx < target_count else 0
                if is_dir and preferred in used_dir_slots:
                    lens = next((l for l in range(target_count) if l not in used_dir_slots), preferred)
                else:
                    lens = preferred
            else:
                target_map = self.dropped_mask_dirs if is_dir else self.lens_static_masks
                lens = next((l for l in range(target_count) if not target_map.get(l)), 0)
            if is_dir:
                used_dir_slots.add(lens)
            if is_dir:
                bucket = self.dropped_mask_dirs.setdefault(lens, [])
                if not any(os.path.normcase(existing) == os.path.normcase(entry) for existing in bucket):
                    bucket.append(entry)
                if len(bucket) > 1:
                    self._set_external_mask_error(
                        lf.ui.tr("capture.err_mask_load_failed").format(path=p.name)
                    )
            else:
                if not is_file:
                    self._set_external_mask_error(
                        lf.ui.tr("capture.err_mask_load_failed").format(path=p.name)
                    )
                bucket = self.lens_static_masks.setdefault(lens, [])
                if not any(os.path.normcase(existing) == os.path.normcase(entry) for existing in bucket):
                    bucket.append(entry)
                any_file = True
        if record_undo and before is not None:
            after = self._snapshot_external_masks()
            if after != before:
                self._record_mask_edit(
                    "capture.static_camera_masks_add",
                    self._restore_external_masks,
                    before,
                    after,
                    allow_during_people_proposal=True,
                )
        if any_file:
            self._static_mask_preview_cache.clear()
            self.paint_rev = [r + 1 for r in self.paint_rev]
            self.wells_rev += 1
            self.lanes_rev += 1
            if self.source is not None:
                self._update_coverage()

    def lens_label(self, lens: int) -> str:
        idx = int(lens)
        if 0 <= idx < len(self.lenses):
            name = str(self.lenses[idx].get("name") or "").strip()
            folded = name.casefold()
            if name and folded not in self._GENERIC_LENS_NAMES:
                dup = sum(
                    1
                    for entry in self.lenses
                    if str(entry.get("name") or "").strip().casefold() == folded
                ) > 1
                if not dup:
                    return name
                if self.lens_count > 1:
                    return f"{name} {idx + 1}"
        return self._fallback_lens_label(idx, self.lens_count > 1)

    def lens_static_mask_paths(self, lens: int) -> list[str]:
        return list(self.lens_static_masks.get(int(lens), ()))

    def lens_mask_dir_paths(self, lens: int) -> list[str]:
        return list((getattr(self, "dropped_mask_dirs", None) or {}).get(int(lens), ()))

    @staticmethod
    def _norm_mask_key(path: str) -> str:
        return os.path.normcase(os.path.normpath(str(path)))

    def _set_external_mask_error(self, message: str) -> None:
        self._external_mask_error = message
        self.error = message

    def _clear_external_mask_error_if_resolved(self) -> None:
        tracked = getattr(self, "_external_mask_error", "")
        if not tracked or self.error != tracked:
            return
        mask_dirs = getattr(self, "dropped_mask_dirs", None) or {}
        if any(len(dirs) > 1 for dirs in mask_dirs.values()):
            return
        if any(not Path(p).is_dir() for dirs in mask_dirs.values() for p in dirs):
            return
        if any(not Path(p).is_file() for paths in self.lens_static_masks.values() for p in paths):
            return
        self.error = ""
        self._external_mask_error = ""

    def remove_lens_mask_dir(self, lens: int, path: str) -> None:
        idx = int(lens)
        if not self.can_edit_static_masks():
            return
        mask_dirs = getattr(self, "dropped_mask_dirs", None)
        if not mask_dirs:
            return
        bucket = mask_dirs.get(idx)
        if not bucket:
            return
        target_key = self._norm_mask_key(path)
        updated = [p for p in bucket if self._norm_mask_key(p) != target_key]
        if len(updated) == len(bucket):
            return
        before = self._snapshot_external_masks()
        if updated:
            mask_dirs[idx] = updated
        else:
            mask_dirs.pop(idx, None)
        still_present = any(
            self._norm_mask_key(p) == target_key
            for bucket_vals in (*self.lens_static_masks.values(), *mask_dirs.values())
            for p in bucket_vals
        )
        if not still_present:
            self.dropped_mask_paths = [p for p in self.dropped_mask_paths if self._norm_mask_key(p) != target_key]
        if hasattr(self, "_mask_video_owner"):
            self._mask_video_owner.pop((idx, target_key), None)
            self._mask_video_owner.pop((idx, os.path.normcase(path)), None)
        self._clear_external_mask_error_if_resolved()
        after = self._snapshot_external_masks()
        self._record_mask_edit(
            "capture.static_camera_masks_remove",
            self._restore_external_masks,
            before,
            after,
            allow_during_people_proposal=True,
        )
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()

    def all_static_mask_paths(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for paths in self.lens_static_masks.values():
            for p in paths:
                key = os.path.normcase(p)
                if key not in seen:
                    seen.add(key)
                    out.append(p)
        return out

    def add_lens_static_mask(self, lens: int, path: str) -> bool:
        idx = int(lens)
        if (not self.can_edit_static_masks()
                or idx < 0 or idx >= self.mask_target_count() or not str(path).strip()):
            return False
        norm = os.path.abspath(logical_path(str(path)))
        loader = getattr(getattr(lf, "capture", None), "load_static_mask_valid_u8", None)
        if callable(loader) and loader(norm) is None:
            self._set_external_mask_error(
                lf.ui.tr("capture.err_mask_load_failed").format(path=os.path.basename(norm))
            )
            self.touch()
            return False
        bucket = self.lens_static_masks.setdefault(idx, [])
        if any(self._norm_mask_key(existing) == self._norm_mask_key(norm) for existing in bucket):
            return True
        before = self._snapshot_external_masks()
        bucket.append(norm)
        after = self._snapshot_external_masks()
        self._static_mask_preview_cache.clear()
        self._clear_external_mask_error_if_resolved()
        self.paint_rev = [r + 1 for r in self.paint_rev]
        self._record_mask_edit(
            "capture.static_camera_masks_add",
            self._restore_external_masks,
            before,
            after,
            allow_during_people_proposal=True,
        )
        self.wells_rev += 1
        self.lanes_rev += 1
        self._update_coverage()
        self.touch()
        return True

    def remove_lens_static_mask(self, lens: int, path: str) -> None:
        idx = int(lens)
        if not self.can_edit_static_masks():
            return
        bucket = self.lens_static_masks.get(idx)
        if not bucket:
            return
        target_key = self._norm_mask_key(path)
        updated = [p for p in bucket if self._norm_mask_key(p) != target_key]
        if len(updated) == len(bucket):
            return
        before = self._snapshot_external_masks()
        if updated:
            self.lens_static_masks[idx] = updated
        else:
            self.lens_static_masks.pop(idx, None)
        still_present = any(
            self._norm_mask_key(p) == target_key
            for bucket_vals in (
                *self.lens_static_masks.values(),
                *(getattr(self, "dropped_mask_dirs", None) or {}).values(),
            )
            for p in bucket_vals
        )
        if not still_present:
            self.dropped_mask_paths = [p for p in self.dropped_mask_paths if self._norm_mask_key(p) != target_key]
        if hasattr(self, "_mask_video_owner"):
            self._mask_video_owner.pop((idx, target_key), None)
            self._mask_video_owner.pop((idx, os.path.normcase(path)), None)
        self._clear_external_mask_error_if_resolved()
        after = self._snapshot_external_masks()
        self._static_mask_preview_cache.clear()
        self.paint_rev = [r + 1 for r in self.paint_rev]
        self._record_mask_edit(
            "capture.static_camera_masks_remove",
            self._restore_external_masks,
            before,
            after,
            allow_during_people_proposal=True,
        )
        self.wells_rev += 1
        self.lanes_rev += 1
        self._update_coverage()
        self.touch()

    def choose_lens_static_mask(self, lens: int) -> None:
        if not self.can_edit_static_masks():
            return
        existing = self.lens_static_mask_paths(lens)
        start_dir = os.path.dirname(existing[-1]) if existing else (
            os.path.dirname(self.capture_path) if self.capture_path else ""
        )
        picker = getattr(lf.ui, "open_image_dialog", None) or getattr(lf.ui, "open_file_dialog", None)
        if not callable(picker):
            return
        chosen = picker(start_dir)
        if chosen:
            self.add_lens_static_mask(lens, chosen)

    @staticmethod
    def _static_mask_file_sig(path: str) -> tuple[str, int, int] | tuple[str, None, None]:
        try:
            st = os.stat(path)
            return (path, int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return (path, None, None)

    def external_static_mask_signature(self, lens: int, frame_idx: int | None = None) -> tuple[Any, ...]:
        target = self._external_mask_target(lens, frame_idx)
        lens_masks = getattr(self, "lens_static_masks", None) or {}
        paths = lens_masks.get(target, ())
        if not paths:
            return ()
        return (target, *(self._static_mask_file_sig(p) for p in paths))

    def external_static_masked(self, lens: int, frame_idx: int | None = None) -> lf.Tensor | None:
        preview_lens = int(lens)
        target = self._external_mask_target(preview_lens, frame_idx)
        lens_masks = getattr(self, "lens_static_masks", None) or {}
        paths = tuple(lens_masks.get(target, ()))
        if not paths:
            return None
        shape_lens = preview_lens if 0 <= preview_lens < max(1, int(getattr(self, "lens_count", 1) or 1)) else 0
        h, w = self._lens_shape(shape_lens)
        cache = getattr(self, "_static_mask_preview_cache", None)
        file_sigs = tuple(self._static_mask_file_sig(p) for p in paths)
        cache_key = (target, file_sigs, h, w)
        if cache is not None:
            cached = cache.get(preview_lens)
            if cached is not None and cached[0] == cache_key:
                return cached[1]
        loader = getattr(getattr(lf, "capture", None), "load_static_mask_valid_u8", None)
        if not callable(loader):
            return None
        combined: lf.Tensor | None = None
        for p in paths:
            valid = loader(p)
            if valid is None:
                continue
            masked = mk.valid_to_masked(valid, h, w)
            if masked is None:
                continue
            if combined is None:
                combined = masked
            else:
                combined = lf.capture.combine_paint_masked_u8(h, w, combined, masked, None)
        if cache is not None:
            cache[preview_lens] = (cache_key, combined)
        return combined

    def static_overlay_for(self, lens: int, frame_idx: int) -> lf.Tensor | None:
        st = self._static_paint_for(frame_idx)[lens]
        ext = self.external_static_masked(lens, frame_idx)
        if ext is None:
            return st
        if st is None:
            return ext
        h, w = self._lens_shape(lens)
        return lf.capture.combine_paint_masked_u8(h, w, ext, st, None)

    def user_paint(self, lens: int, frame_idx: int, *, include_people: bool = False,
                   include_external: bool = True) -> lf.Tensor | None:
        st = self._static_paint_for(frame_idx)[lens]
        src_idx = self._source_frame_for_lens(lens, frame_idx)
        add = self.frame_add.get((lens, src_idx)) if src_idx is not None else None
        erase = self.frame_erase.get((lens, src_idx)) if src_idx is not None else None
        people = self.people_preview_for(lens, frame_idx) if include_people else None
        if people is not None:
            add = self._merge_people_paint(lens, add, people)
        h, w = self._lens_shape(lens)
        if add is None and erase is None:
            painted = st
        elif st is None and erase is None:
            painted = add
        elif st is None and add is None:
            painted = None
        else:
            painted = lf.capture.combine_paint_masked_u8(h, w, st, add, erase)
        if not include_external:
            return painted
        ext = self.external_static_masked(lens, frame_idx)
        if ext is None:
            return painted
        if painted is None:
            return ext
        return lf.capture.combine_paint_masked_u8(h, w, ext, painted, None)

    def has_static_paint(self) -> bool:
        lens_masks = getattr(self, "lens_static_masks", None) or {}
        return (any(mk.any_nonzero(p) for p in self._static_paint_for(self.frame))
                or any(bool(v) for v in lens_masks.values()))

    def has_static_paint_for_lens(self, lens: int) -> bool:
        paint = self._static_paint_for(self.frame)
        lens_masks = getattr(self, "lens_static_masks", None) or {}
        target = self._external_mask_target(lens, self.frame)
        return (0 <= lens < len(paint) and mk.any_nonzero(paint[lens])) or bool(lens_masks.get(target))

    def has_frame_paint(self) -> bool:
        return any(mk.any_nonzero(m) for m in self.frame_add.values()) or any(
            mk.any_nonzero(m) for m in self.frame_erase.values()
        )

    def tracked_mask_count(self) -> int:
        total = 0
        clip = self._mask_clip(self.frame)
        for (index, _), job in self.mask_range_jobs.items():
            if index != clip:
                continue
            try:
                total += int(job.mask_count()) if hasattr(job, "mask_count") else len(job.mask_paths())
            except Exception:
                pass
        return total

    def per_frame_masked_keys(self) -> set[tuple[int, int]]:
        keys = {k for k, v in self.frame_add.items() if mk.any_nonzero(v)}
        keys |= {k for k, v in self.sam_single.items() if self.sam_enabled_for(k[1]) and mk.any_nonzero(v)}
        return keys

    def per_frame_mask_keys(self) -> set[tuple[int, int]]:
        keys = self.per_frame_masked_keys()
        keys |= {k for k, v in self.frame_erase.items() if mk.any_nonzero(v)}
        keys |= {k for k, v in self.sam_points.items() if v and self.sam_enabled_for(k[1])}
        keys |= {k for k, v in self.sam_boxes.items() if v is not None and self.sam_enabled_for(k[1])}
        return keys

    def mask_range_coverage_by_lens(self) -> dict[int, list[dict[str, Any]]]:
        clip = self._mask_clip(self.frame)
        lens_n = min(2, max(1, int(getattr(self, "lens_count", 1) or 1)))
        result: dict[int, list[dict[str, Any]]] = {}
        if self.sam_enabled_for(self.frame):
            for lens in range(lens_n):
                job = self.mask_range_jobs.get((clip, lens))
                if job is None:
                    continue
                try:
                    entries = list(job.coverage())
                except Exception:
                    entries = []
                if entries:
                    result[lens] = entries
        if self.operator_mask_has_masks() and self.frame_times:
            span = self._clip_span(clip) if self.clips else (0, len(self.frame_times))
            first_f, stop_f = span if span is not None else (0, len(self.frame_times))
            cov_fn = getattr(self._operator_mask_job, "coverage", None)
            idx_fn = getattr(self._operator_mask_job, "masked_frame_indices", None)
            for lens in range(lens_n):
                if lens in result:
                    continue
                entries = []
                if callable(cov_fn):
                    try:
                        pairs = cov_fn(lens)
                    except Exception:
                        pairs = ()
                    entries = [
                        {
                            "frame": int(f),
                            "time_s": float(self.frame_times[int(f)]),
                            "found": bool(found),
                            "automatic": True,
                        }
                        for f, found in pairs
                        if first_f <= int(f) < stop_f and 0 <= int(f) < len(self.frame_times)
                    ]
                elif callable(idx_fn):
                    try:
                        frames = idx_fn(lens)
                    except Exception:
                        frames = ()
                    entries = [
                        {
                            "frame": int(f),
                            "time_s": float(self.frame_times[int(f)]),
                            "found": True,
                            "automatic": True,
                        }
                        for f in frames
                        if first_f <= int(f) < stop_f and 0 <= int(f) < len(self.frame_times)
                    ]
                if entries:
                    result[lens] = entries
        return result

    def mask_range_coverage_entries(self) -> list[dict[str, Any]]:
        by_lens = self.mask_range_coverage_by_lens()
        if not by_lens:
            return []
        if self._active_range_job is not None and self._active_range_job[1] in by_lens:
            return by_lens[self._active_range_job[1]]
        return next(iter(by_lens.values()))

    def mask_gap_times(self, cov_by_lens: dict[int, list[dict[str, Any]]] | None = None) -> list[float]:
        if cov_by_lens is None:
            cov_by_lens = self.mask_range_coverage_by_lens()
        if not cov_by_lens:
            return []
        span_bounds = None
        if hasattr(self, "mask_review_span") and getattr(self, "frame_times", None):
            try:
                span = self.mask_review_span()
            except Exception:
                span = None
            if span is not None and 0 <= span[0] < span[1] <= len(self.frame_times):
                span_bounds = (float(self.frame_times[span[0]]), float(self.frame_times[span[1] - 1]))
        manual_masked = self.per_frame_masked_keys()
        spans: list[tuple[float, float]] = []
        for lens, entries in cov_by_lens.items():
            gap_start: float | None = None
            gap_end: float | None = None
            for item in entries:
                if item.get("automatic"):
                    continue
                t = float(item.get("time_s", 0.0))
                if span_bounds is not None and not (span_bounds[0] <= t <= span_bounds[1]):
                    if gap_start is not None and gap_end is not None:
                        spans.append((gap_start, gap_end))
                        gap_start = gap_end = None
                    continue
                found = bool(item.get("found", False))
                frame_idx = item.get("frame")
                if not found and frame_idx is not None and (lens, int(frame_idx)) in manual_masked:
                    found = True
                if not found:
                    if gap_start is None:
                        gap_start = t
                    gap_end = t
                elif gap_start is not None and gap_end is not None:
                    spans.append((gap_start, gap_end))
                    gap_start = gap_end = None
            if gap_start is not None and gap_end is not None:
                spans.append((gap_start, gap_end))
        if not spans:
            return []
        spans.sort()
        merged: list[tuple[float, float]] = []
        for start, end in spans:
            if merged and start <= merged[-1][1] + 0.5:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return [start for start, _ in merged]

    def next_mask_gap_time(
        self,
        direction: int,
        cov_by_lens: dict[int, list[dict[str, Any]]] | None = None,
    ) -> float | None:
        gaps = self.mask_gap_times(cov_by_lens)
        if not gaps:
            return None
        eps = 0.05
        if direction >= 0:
            for t in gaps:
                if t > self.playhead + eps:
                    return t
            return gaps[0]
        for t in reversed(gaps):
            if t < self.playhead - eps:
                return t
        return gaps[-1]

    def _update_coverage(self) -> None:
        tracking = getattr(self, "_people_range", None)
        clip = self._mask_clip(self.frame) if tracking is not None else 0
        for lens in range(min(2, self.lens_count)):
            h, w = self._lens_shape(lens)
            circ = self.circles[lens] if self.mask_presets.get("circle", True) else None
            occ = self.effective_occluder(lens, self.frame)
            if occ is None and tracking is not None:
                done_job = tracking.completed.get((clip, lens))
                if done_job is not None and hasattr(done_job, "preview_mask"):
                    occ = done_job.preview_mask(self.frame)
            op = self.tracked_overlay_mask_for(lens, self.frame)
            pnt = self.user_paint(lens, self.frame)
            self.coverage[lens] = mk.coverage(h, w, circ, occ, op, pnt)

    def mask_edit_locked(self) -> bool:
        return self.people_proposal is not None or self._people_range is not None or self.operator_mask_running()

    def set_mask_tool(self, tool: str) -> None:
        if tool not in ("sam", "box", "paint", "erase"):
            return
        if self.extraction.people_masks_only(self):
            return
        if self.mask_edit_locked() and not (tool in ("paint", "erase") and self.can_brush_people_proposal()):
            return
        self.brush_end()
        self.mask_tool = tool
        clip = self._mask_clip(self.frame)
        if tool in ("sam", "box"):
            self._set_sam_enabled(clip, True)
            self.brush_cursor = None
            self.brush_erase_override = None
        elif self.people_proposal is None:
            tracking = (self._active_range_job is not None and self._active_range_job[0] == clip)
            if not self.has_sam_edit() and not tracking:
                self._set_sam_enabled(clip, False)
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()

    def set_paint_scope(self, scope: str) -> None:
        if scope == "frame" and self.extraction.people_masks_only(self):
            return
        if not self.mask_edit_locked() and scope in ("static", "frame"):
            self.brush_end()
            self.paint_scope = scope
            self.touch()

    def set_brush_px(self, px: float) -> None:
        self.brush_px = float(max(4.0, min(48.0, px)))
        self.wells_rev += 1
        self.touch()

    def has_any_mask(self) -> bool:
        if any(self.mask_presets.values()) or any(self.sam_clip_enabled.values()):
            return True
        if self.operator_mask_has_masks():
            return True
        if (self.people_proposal is not None or self.mask_range_jobs or self.dropped_mask_paths
                or getattr(self, "lens_static_masks", None) or getattr(self, "dropped_mask_dirs", None)
                or getattr(self, "_stashed_video_masks", None)):
            return True
        if self.sam_points or self.sam_boxes or self.sam_single or self.sam_seeds:
            return True
        for group in (self.static_paint, self.static_erase, *self.clip_paint.values(), *self.clip_erase.values()):
            if any(mk.any_nonzero(mask) for mask in group):
                return True
        return self.has_frame_paint()

    def has_frame_mask(self, frame: int | None = None) -> bool:
        idx = self.frame if frame is None else int(frame)
        for lens in range(min(2, self.lens_count)):
            if mk.any_nonzero(self.user_paint(lens, idx, include_external=False)):
                return True
            if self.effective_occluder(lens, idx) is not None and mk.any_nonzero(self.effective_occluder(lens, idx)):
                return True
            tracked = self.tracked_overlay_mask_for(lens, idx)
            if tracked is not None and mk.any_nonzero(tracked):
                return True
            src_idx = self._source_frame_for_lens(lens, idx)
            if src_idx is not None and ((lens, src_idx) in self.sam_points or (lens, src_idx) in self.sam_boxes):
                return True
        return False

    def clear_all_masks(self) -> None:
        if (not self.can_edit_masks() or self.source is None
                or self._people_range is not None or self._active_range_job is not None
                or self.operator_mask_running()):
            return
        self.brush_end()
        self.cancel_people()
        has_auto_enabled = bool(self.auto_operator_mask and self.operator_mask_supported())
        if not self.has_any_mask() and not has_auto_enabled:
            return
        self._pending_sam_preview = None
        self.sam.close()
        snap_color_rev = getattr(self, "color_revision", 0)
        op_before = (
            bool(self.auto_operator_mask),
            self._operator_mask_job,
            dict(self.operator_mask_status),
            str(self.operator_mask_result_status),
            self._operator_mask_key,
            bool(self._operator_mask_terminal_handled),
        )
        op_after = (False, None, {}, "", None, False)
        range_before = (dict(self.mask_range_jobs), dict(self.mask_range_status))
        range_after = ({}, {})
        before = (
            dict(self.mask_presets),
            dict(self.sam_clip_enabled),
            [t.clone() if t is not None else None for t in self.static_paint],
            [t.clone() if t is not None else None for t in self.static_erase],
            {k: [t.clone() if t is not None else None for t in v] for k, v in self.clip_paint.items()},
            {k: [t.clone() if t is not None else None for t in v] for k, v in self.clip_erase.items()},
            {k: v.clone() for k, v in self.frame_add.items()},
            {k: v.clone() for k, v in self.frame_erase.items()},
            {k: list(v) for k, v in self.sam_points.items()},
            dict(self.sam_boxes),
            dict(self.sam_single),
            dict(self.sam_seeds),
            list(self.dropped_mask_paths),
            snap_color_rev,
            op_before,
            range_before,
            {k: list(v) for k, v in self.lens_static_masks.items()},
            {k: list(v) for k, v in (getattr(self, "dropped_mask_dirs", None) or {}).items()},
            self._copy_stashed_video_masks(getattr(self, "_stashed_video_masks", None)),
            self._capture_preserved_external_masks(),
            self.mask_target_count(),
            tuple(str(c) for c in ((getattr(self, "calibration_info", None) or {}).get("cameras") or ())),
            dict(getattr(self, "_mask_video_owner", None) or {}),
        )
        after = (
            {"circle": False, "rim": False, "operator": False},
            {},
            [None, None],
            [None, None],
            {},
            {},
            {},
            {},
            {},
            {},
            {},
            {},
            [],
            snap_color_rev,
            op_after,
            range_after,
            {},
            {},
            {},
            [],
            self.mask_target_count(),
            tuple(str(c) for c in ((getattr(self, "calibration_info", None) or {}).get("cameras") or ())),
            {},
        )

        def apply_all(owner, state):
            (presets, clip_en, st_p, st_e, cp_p, cp_e, f_add, f_erase,
             pts, boxes, singles, seeds, dropped, *rest) = state
            singles_rev = rest[0] if rest else getattr(owner, "color_revision", 0)
            op_state = rest[1] if len(rest) > 1 else None
            range_state = rest[2] if len(rest) > 2 else None
            lens_masks_state = rest[3] if len(rest) > 3 else None
            mask_dirs_state = rest[4] if len(rest) > 4 else None
            stashed_state = rest[5] if len(rest) > 5 else None
            preserved_state = rest[6] if len(rest) > 6 else None
            snap_target_count = rest[7] if len(rest) > 7 else None
            snap_calib_cams = rest[8] if len(rest) > 8 else None
            mask_owners_state = rest[9] if len(rest) > 9 else None
            owner.mask_presets = dict(presets)
            owner.sam_clip_enabled = dict(clip_en)
            owner.static_paint = [t.clone() if t is not None else None for t in st_p]
            owner.static_erase = [t.clone() if t is not None else None for t in st_e]
            owner.clip_paint = {k: [t.clone() if t is not None else None for t in v] for k, v in cp_p.items()}
            owner.clip_erase = {k: [t.clone() if t is not None else None for t in v] for k, v in cp_e.items()}
            owner.frame_add = {k: v.clone() for k, v in f_add.items()}
            owner.frame_erase = {k: v.clone() for k, v in f_erase.items()}
            owner.sam_points = {k: list(v) for k, v in pts.items()}
            owner.sam_boxes = dict(boxes)
            if singles_rev == getattr(owner, "color_revision", 0):
                owner.sam_single = dict(singles)
            else:
                owner.sam_single = {}
            owner.sam_seeds = dict(seeds)
            owner.dropped_mask_paths = list(dropped)
            if lens_masks_state is not None:
                owner.lens_static_masks = {k: list(v) for k, v in lens_masks_state.items()}
                owner._static_mask_preview_cache.clear()
            if mask_dirs_state is not None:
                owner.dropped_mask_dirs = {k: list(v) for k, v in mask_dirs_state.items()}
            if stashed_state is not None:
                owner._stashed_video_masks = CaptureController._copy_stashed_video_masks(stashed_state)
            if mask_owners_state is not None:
                owner._mask_video_owner = dict(mask_owners_state)
            if snap_target_count is not None:
                cur_target_count = owner.mask_target_count()
                cur_calib_cams = tuple(
                    str(c) for c in ((getattr(owner, "calibration_info", None) or {}).get("cameras") or ())
                )
                has_out_of_range = any(
                    int(k) < 0 or int(k) >= cur_target_count
                    for k in (*owner.lens_static_masks.keys(), *owner.dropped_mask_dirs.keys())
                )
                if (
                    cur_target_count != snap_target_count
                    or cur_calib_cams != snap_calib_cams
                    or has_out_of_range
                ):
                    owner._reconcile_external_masks_after_calibration_change(
                        int(snap_target_count), preserved_state or []
                    )
            if range_state is not None:
                r_jobs, r_status = range_state
                if singles_rev == getattr(owner, "color_revision", 0):
                    owner.mask_range_jobs = dict(r_jobs)
                    owner.mask_range_status = dict(r_status)
                else:
                    owner.mask_range_jobs = {}
                    owner.mask_range_status = {}
            if op_state is not None:
                auto_en, op_job, op_status, op_res, op_key, op_done = op_state
                owner.auto_operator_mask = bool(auto_en)
                if (
                    op_job is not None
                    and singles_rev == getattr(owner, "color_revision", 0)
                    and op_key == owner._operator_mask_cache_key()
                ):
                    owner._operator_mask_job = op_job
                    owner.operator_mask_status = dict(op_status)
                    owner.operator_mask_result_status = str(op_res)
                    owner._operator_mask_key = op_key
                    owner._operator_mask_terminal_handled = bool(op_done)
                else:
                    owner._operator_mask_job = None
                    owner.operator_mask_status = {}
                    owner.operator_mask_result_status = ""
                    owner._operator_mask_key = None
                    owner._operator_mask_terminal_handled = False
                owner._operator_mask_continue = None
                owner._operator_mask_preview = [None, None]
                owner._operator_mask_preview_masks = [None, None]
                owner._operator_mask_job_preview_rev = 0
                owner._operator_mask_preview_rev += 1
            if not any(owner.mask_presets.values()) and getattr(owner, "mask_tool", None) in ("sam", "box"):
                owner.mask_tool = "paint"
            owner.paint_rev = [r + 1 for r in owner.paint_rev]

        apply_all(self, after)
        est = sum(
            t.numel for t in (
                *before[2], *before[3],
                *(m for v in before[4].values() for m in v),
                *(m for v in before[5].values() for m in v),
                *before[6].values(), *before[7].values(), *before[10].values(),
            ) if t is not None
        )
        self._record_mask_edit("capture.mask_clear_all", apply_all, before, after, est)
        self._update_coverage()
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()

    def clear_frame_masks(self) -> None:
        if self.mask_edit_locked() or not self.can_edit_masks() or self.source is None:
            return
        self.brush_end()
        frame = self.frame
        if not self.has_frame_mask(frame):
            return
        clip = self._mask_clip(frame)
        n_lenses = min(2, self.lens_count)
        lens_frames = {l: self._source_frame_for_lens(l, frame) for l in range(n_lenses)}
        before_add = {
            l: self.frame_add[(l, lens_frames[l])].clone()
            for l in range(n_lenses)
            if lens_frames[l] is not None and (l, lens_frames[l]) in self.frame_add
        }
        before_erase = {
            l: self.frame_erase[(l, lens_frames[l])].clone()
            for l in range(n_lenses)
            if lens_frames[l] is not None and (l, lens_frames[l]) in self.frame_erase
        }
        before_pts = {
            l: list(self.sam_points[(l, lens_frames[l])])
            for l in range(n_lenses)
            if lens_frames[l] is not None and (l, lens_frames[l]) in self.sam_points
        }
        before_box = {
            l: self.sam_boxes[(l, lens_frames[l])]
            for l in range(n_lenses)
            if lens_frames[l] is not None and (l, lens_frames[l]) in self.sam_boxes
        }
        before_single = {
            l: self.sam_single[(l, lens_frames[l])]
            for l in range(n_lenses)
            if lens_frames[l] is not None and (l, lens_frames[l]) in self.sam_single
        }
        before_seed = self.sam_seeds.get(clip)

        after_erase: dict[int, lf.Tensor] = {}
        st_paint = self._static_paint_for(frame)
        for l in range(n_lenses):
            if lens_frames[l] is None:
                continue
            has_static = st_paint[l] is not None and mk.any_nonzero(st_paint[l])
            has_rim = bool(self.mask_presets.get("rim", False) and l < len(self.occluders) and self.occluders[l] is not None)
            has_tracked = bool(self.sam_enabled_for(frame) and (clip, l) in self.mask_range_jobs)
            has_operator = self.has_raw_operator_mask_for(l, frame)
            if has_static or has_rim or has_tracked or has_operator:
                h, w = self._lens_shape(l)
                after_erase[l] = lf.Tensor.full([h, w], 255.0, dtype="uint8", device="cpu")

        snap_color_rev = getattr(self, "color_revision", 0)
        after_seed = (
            None
            if (before_seed is not None and lens_frames.get(before_seed[0]) == before_seed[1])
            else before_seed
        )
        before = (before_add, before_erase, before_pts, before_box, before_single, before_seed, snap_color_rev)
        after = ({}, after_erase, {}, {}, {}, after_seed, snap_color_rev)

        def apply_frame(owner, state):
            f_add, f_erase, f_pts, f_box, f_single, seed, *rest = state
            singles_rev = rest[0] if rest else getattr(owner, "color_revision", 0)
            same_color = singles_rev == getattr(owner, "color_revision", 0)
            pending = getattr(owner, "_pending_sam_preview", None)
            if pending is not None and lens_frames.get(pending[0]) == pending[1]:
                owner._pending_sam_preview = None
            for l in range(n_lenses):
                lf_idx = lens_frames[l]
                if lf_idx is None:
                    continue
                key = (l, lf_idx)
                if l in f_add:
                    owner.frame_add[key] = f_add[l].clone()
                else:
                    owner.frame_add.pop(key, None)
                if l in f_erase:
                    owner.frame_erase[key] = f_erase[l].clone()
                else:
                    owner.frame_erase.pop(key, None)
                if l in f_pts:
                    owner.sam_points[key] = list(f_pts[l])
                else:
                    owner.sam_points.pop(key, None)
                if l in f_box:
                    owner.sam_boxes[key] = f_box[l]
                else:
                    owner.sam_boxes.pop(key, None)
                if same_color and l in f_single:
                    owner.sam_single[key] = f_single[l]
                else:
                    owner.sam_single.pop(key, None)
                owner.paint_rev[l] += 1
            if seed is None:
                owner.sam_seeds.pop(clip, None)
            else:
                owner.sam_seeds[clip] = seed

        apply_frame(self, after)
        est = sum(
            t.numel for t in (
                *before_add.values(), *before_erase.values(), *before_single.values(), *after_erase.values(),
            ) if t is not None
        )
        self._record_mask_edit("capture.mask_clear_frame", apply_frame, before, after, est)
        self._update_coverage()
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()

    def clear_paint(self) -> None:
        if self.mask_edit_locked() or not self.can_edit_masks() or self.source is None:
            return
        self.brush_end()
        scope, frame = self.paint_scope, self.frame
        n_lenses = min(2, self.lens_count)
        target_frames = [
            (self._source_frame_for_lens(lens, frame) if scope == "frame" else frame)
            for lens in range(n_lenses)
        ]
        before = tuple(
            self._brush_buffers(scope, lens, tf) if tf is not None else (None, None)
            for lens, tf in enumerate(target_frames)
        )
        if not any(buffer is not None for buffers in before for buffer in buffers):
            return
        after = tuple((None,) * len(buffers) for buffers in before)

        def restore(owner, values):
            for lens, buffers in enumerate(values):
                tf = target_frames[lens]
                if tf is not None:
                    owner._restore_brush_stroke(scope, lens, tf, buffers)

        restore(self, after)
        self._record_mask_edit(
            "capture.btn_clear", restore, before, after,
            sum(buffer.numel for buffers in before for buffer in buffers if buffer is not None),
        )
        self._update_coverage()
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()

    def clear_sam(self) -> None:
        if self.mask_edit_locked() or self.loading:
            return
        clip = self._mask_clip(self.frame)
        pending = getattr(self, "_pending_sam_preview", None)
        if pending is not None and self._mask_clip(pending[1]) == clip:
            self._pending_sam_preview = None
        points = {key: list(val) for key, val in self.sam_points.items() if self._mask_clip(key[1]) == clip}
        boxes = {key: val for key, val in self.sam_boxes.items() if self._mask_clip(key[1]) == clip}
        singles = {key: val for key, val in self.sam_single.items() if self._mask_clip(key[1]) == clip}
        seed = self.sam_seeds.get(clip)
        enabled = self.sam_clip_enabled.get(clip) if len(self.clips) > 1 else bool(self.mask_presets.get("operator"))
        had_prompt_state = bool(points or boxes or singles or seed is not None)
        if self._active_range_job is not None and self._active_range_job[0] == clip:
            self.cancel_mask_range()
            self.mask_range_status = {}
        if self.sam.key is not None and self._mask_clip(self.sam.key[1]) == clip:
            self.sam.close()
        for key in [key for key in self.mask_range_jobs if key[0] == clip]:
            self.mask_range_jobs.pop(key)

        def apply_sam_state(owner, state):
            st_points, st_boxes, st_singles, st_seed, st_enabled, *rest = state
            singles_rev = rest[0] if rest else getattr(owner, "color_revision", 0)
            if owner.sam.key is not None and owner._mask_clip(owner.sam.key[1]) == clip:
                owner.sam.close()
            for edits in (owner.sam_points, owner.sam_boxes, owner.sam_single):
                for key in [key for key in edits if owner._mask_clip(key[1]) == clip]:
                    edits.pop(key)
            for key, val in st_points.items():
                owner.sam_points[key] = list(val)
            owner.sam_boxes.update(st_boxes)
            if singles_rev == getattr(owner, "color_revision", 0):
                owner.sam_single.update(st_singles)
            if st_seed is None:
                owner.sam_seeds.pop(clip, None)
            else:
                owner.sam_seeds[clip] = st_seed
            if len(owner.clips) > 1:
                if st_enabled is None:
                    owner.sam_clip_enabled.pop(clip, None)
                else:
                    owner.sam_clip_enabled[clip] = st_enabled
            else:
                owner.mask_presets["operator"] = bool(st_enabled)

        snap_color_rev = getattr(self, "color_revision", 0)
        before = (points, boxes, singles, seed, enabled, snap_color_rev)
        after = ({}, {}, {}, None, None if len(self.clips) > 1 else False, snap_color_rev)
        apply_sam_state(self, after)
        if getattr(self, "mask_tool", None) in ("sam", "box"):
            self.mask_tool = "paint"
        if had_prompt_state and self.source is not None and self.can_edit_masks():
            self._record_mask_edit(
                "capture.btn_clear", apply_sam_state, before, after,
                sum(mask.numel for mask in singles.values() if mask is not None),
            )
        self._update_coverage()
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()

    def effective_brush_erase(self, override: bool | None = None) -> bool:
        if override is not None:
            return bool(override)
        if self.brush_erase_override is not None:
            return self.brush_erase_override
        return self.mask_tool == "erase"

    def _stamp(self, lens: int, p0: tuple[float, float], p1: tuple[float, float],
               *, erase: bool | None = None) -> None:
        h, w = self._lens_shape(lens)
        clip = self.circles[lens] if self.mask_presets.get("circle", True) else None
        radius = self._brush_radius_fraction(max(h, w))
        erase = (self.mask_tool == "erase") if erase is None else bool(erase)
        history = getattr(self, "_stroke_history", None)
        active_scope = "people" if (history is not None and history[0] == "people") else self.paint_scope
        if active_scope == "people":
            proposal = self.people_proposal
            if proposal is None or not proposal.ready:
                return
            buf = proposal.masks.get(lens)
            if erase and buf is None:
                return
            buf = mk.paint_buffer_for_frame(buf, h, w)
            mk.stamp_segment(buf, p0, p1, radius, not erase, clip)
            proposal.masks[lens] = buf
            if proposal.border_offset:
                proposal.adjusted_masks[lens] = lf.capture.offset_masked_boundary_u8(buf, proposal.border_offset)
            return
        if active_scope == "static":
            paint = self._static_paint_for(self.frame, create=True)
            erase_list = self._static_erase_for(self.frame, create=True)
            if erase:
                if paint[lens] is not None:
                    paint[lens] = mk.paint_buffer_for_frame(paint[lens], h, w)
                    mk.stamp_segment(paint[lens], p0, p1, radius, False, clip)
                ebuf = mk.paint_buffer_for_frame(erase_list[lens], h, w)
                erase_list[lens] = ebuf
                mk.stamp_segment(ebuf, p0, p1, radius, True, clip)
            else:
                buf = mk.paint_buffer_for_frame(paint[lens], h, w)
                paint[lens] = buf
                mk.stamp_segment(buf, p0, p1, radius, True, clip)
                if erase_list[lens] is not None:
                    erase_list[lens] = mk.paint_buffer_for_frame(erase_list[lens], h, w)
                    mk.stamp_segment(erase_list[lens], p0, p1, radius, False, clip)
        else:
            src_frame = self._source_frame_for_lens(lens, self.frame)
            if src_frame is None:
                return
            key = (lens, src_frame)
            if erase:
                if key in self.frame_add:
                    self.frame_add[key] = mk.paint_buffer_for_frame(self.frame_add[key], h, w)
                    mk.stamp_segment(self.frame_add[key], p0, p1, radius, False, clip)
                ebuf = mk.paint_buffer_for_frame(self.frame_erase.get(key), h, w)
                self.frame_erase[key] = ebuf
                mk.stamp_segment(ebuf, p0, p1, radius, True, clip)
            else:
                abuf = mk.paint_buffer_for_frame(self.frame_add.get(key), h, w)
                self.frame_add[key] = abuf
                mk.stamp_segment(abuf, p0, p1, radius, True, clip)
                if key in self.frame_erase:
                    self.frame_erase[key] = mk.paint_buffer_for_frame(self.frame_erase[key], h, w)
                    mk.stamp_segment(self.frame_erase[key], p0, p1, radius, False, clip)

    def _record_mask_edit(self, label, apply, before, after, estimated_bytes=0, *,
                          allow_during_people_proposal: bool = False) -> None:
        owner = weakref.ref(self)
        identity = self._mask_edit_identity

        def restore(value):
            controller = owner()
            if controller is None or controller._mask_edit_identity is not identity:
                return
            busy = (
                controller._people_range is not None or controller.operator_mask_running()
                if allow_during_people_proposal
                else controller.mask_edit_locked()
            )
            if controller.loading or busy or controller.slam_phase in ("starting", "running", "finishing"):
                raise RuntimeError(lf.ui.tr("projects.gallery.error.busy"))
            if not controller.can_edit_masks():
                return
            apply(controller, value)
            controller._update_coverage()
            controller.wells_rev += 1
            controller.lanes_rev += 1
            controller.touch()

        display_label = lf.ui.tr(label)
        if allow_during_people_proposal:
            labels = getattr(self, "_static_mask_undo_labels", None)
            if labels is None:
                labels = set()
                self._static_mask_undo_labels = labels
            labels.add(display_label)
        lf.undo.push(display_label, lambda: restore(before), lambda: restore(after),
                     scope=self._mask_undo_scope, estimated_bytes=estimated_bytes)

    def _brush_buffers(self, scope, lens, frame):
        if scope == "static":
            return self._static_paint_for(frame)[lens], self._static_erase_for(frame)[lens]
        key = (lens, frame)
        return self.frame_add.get(key), self.frame_erase.get(key)

    def _set_brush_buffers(self, scope, lens, frame, buffers):
        if scope == "static":
            paint_buf = buffers[0]
            erase_buf = buffers[1] if len(buffers) > 1 else None
            if paint_buf is not None or len(self.clips) <= 1 or self._mask_clip(frame) in self.clip_paint:
                paint = self._static_paint_for(frame, create=True)
                paint[lens] = paint_buf
                if len(self.clips) > 1 and not any(mask is not None for mask in paint):
                    self.clip_paint.pop(self._mask_clip(frame), None)
            if erase_buf is not None or len(self.clips) <= 1 or self._mask_clip(frame) in getattr(self, "clip_erase", {}):
                erase_list = self._static_erase_for(frame, create=True)
                erase_list[lens] = erase_buf
                if len(self.clips) > 1 and not any(mask is not None for mask in erase_list):
                    self.clip_erase.pop(self._mask_clip(frame), None)
            return
        key = (lens, frame)
        for masks, buffer in zip((self.frame_add, self.frame_erase), buffers):
            if buffer is None:
                masks.pop(key, None)
            else:
                masks[key] = buffer

    def _has_static_erasable_mask(self, lens: int, frame: int) -> bool:
        if self._static_paint_for(frame)[lens] is not None:
            return True
        if self.mask_presets.get("rim", False) and lens < len(self.occluders) and self.occluders[lens] is not None:
            return True
        if self.operator_mask_has_masks():
            return True
        if self.sam_enabled_for(frame):
            clip = self._mask_clip(frame)
            if (clip, lens) in self.mask_range_jobs:
                return True
            if any(l == lens and self._mask_clip(f) == clip for l, f in self.sam_single):
                return True
        return False

    def brush_start(self, lens: int, u: float, v: float, *, erase: bool | None = None) -> None:
        if self.extraction.people_masks_only(self):
            return
        if self.loading or not self.mask_frame_is_kept(self.frame):
            return
        editing_people = self.can_brush_people_proposal()
        if self.mask_edit_locked() and not editing_people:
            return
        if not editing_people:
            self.cancel_people()
        self.brush_end()
        p = (u, v)
        scope = "people" if editing_people else self.paint_scope
        frame = self.frame
        if scope == "frame":
            src_frame = self._source_frame_for_lens(lens, self.frame)
            if src_frame is None:
                return
            frame = src_frame
        effective_erase = (self.mask_tool == "erase") if erase is None else bool(erase)
        label = "capture.mask_erase" if effective_erase else "capture.mask_brush"
        if scope == "people":
            if effective_erase and self.people_proposal.masks.get(lens) is None:
                return
            self._stroke_history = (scope, lens, frame, label, ())
        else:
            before = self._brush_buffers(scope, lens, frame)
            if scope == "static" and effective_erase and not self._has_static_erasable_mask(lens, frame):
                return
            # Later strokes edit private copies so the shared undo entries stay immutable.
            self._set_brush_buffers(scope, lens, frame, tuple(t.clone() if t is not None else None for t in before))
            self._stroke_history = (scope, lens, frame, label, before)
        self._stroke_timeline_frame = self.frame
        self._stroke_erase = effective_erase
        self._stroke = (lens, p)
        self._stamp(lens, p, p, erase=effective_erase)
        self.brush_cursor = (lens, u, v)
        self.brush_erase_override = erase
        self._after_stamp(lens)

    def brush_to(self, lens: int, u: float, v: float) -> None:
        if self.loading:
            return
        if self._stroke is None:
            return
        scope, _, frame, _, _ = self._stroke_history
        stroke_timeline_frame = getattr(self, "_stroke_timeline_frame", frame)
        if stroke_timeline_frame != self.frame or (scope == "people" and not self.can_brush_people_proposal()) or (
            scope != "people" and scope != self.paint_scope
        ):
            self.brush_end()
            return
        slens, last = self._stroke
        p = (u, v)
        self._stamp(slens, last, p, erase=self._stroke_erase)
        self._stroke = (slens, p)
        self.brush_cursor = (slens, u, v)
        self._after_stamp(slens)

    def brush_end(self) -> None:
        if self._stroke is None:
            return
        self._stroke = None
        self._stroke_erase = False
        history, self._stroke_history = self._stroke_history, None
        if history is not None:
            scope, lens, frame, label, before = history
            if scope != "people":
                after = self._brush_buffers(scope, lens, frame)
                self._record_mask_edit(
                    label, lambda owner, value: owner._restore_brush_stroke(scope, lens, frame, value),
                    before, after, sum(t.numel for t in (*before, *after) if t is not None),
                )
        self.lanes_rev += 1
        self._update_coverage()
        self.wells_rev += 1
        self.touch()

    def _restore_brush_stroke(self, scope, lens, frame, buffers) -> None:
        self._set_brush_buffers(scope, lens, frame, buffers)
        self.paint_rev[lens] += 1

    def _after_stamp(self, lens: int) -> None:
        self.paint_rev[lens] += 1
        if self.timeline_handle is not None:
            self.timeline_handle.request_update()

    def set_brush_cursor(self, lens: int | None, u: float, v: float,
                         *, erase_override: bool | None = None) -> None:
        if (self.mask_edit_locked() and not self.can_brush_people_proposal()) or mk.effective_mask_tool(self) not in ("paint", "erase"):
            return
        cursor = None if lens is None else (lens, u, v)
        override = erase_override if cursor is not None else None
        if cursor == self.brush_cursor and override == self.brush_erase_override:
            return
        self.brush_cursor = cursor
        self.brush_erase_override = override
        if self.timeline_handle is not None:
            self.timeline_handle.request_update()

    def _sync_brush_modifier(self, event) -> None:
        if (getattr(self, "brush_cursor", None) is None
                or mk.effective_mask_tool(self) not in ("paint", "erase")
                or getattr(self, "_stroke", None) is not None):
            return
        ctrl = event.get_bool_parameter("ctrl_key", False) is True
        shift = event.get_bool_parameter("shift_key", False) is True
        override = True if ctrl else (False if shift else None)
        if override != getattr(self, "brush_erase_override", None):
            self.brush_erase_override = override
            handle = getattr(self, "timeline_handle", None)
            if handle is not None:
                handle.request_update()

    def set_auto_operator_mask(self, enabled: bool) -> None:
        if not self.can_edit_masks() or self.auto_operator_mask == bool(enabled):
            return
        self.auto_operator_mask = bool(enabled)
        if not self.auto_operator_mask and self.operator_mask_running():
            self.cancel_operator_mask()
        self._update_coverage()
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()

    def set_mask_preset(self, name: str, enabled: bool) -> None:
        if self.extraction.people_masks_only(self):
            return
        if self.loading:
            return
        if name not in self.mask_presets:
            return
        enabled = bool(enabled)
        if name == "operator":
            clip = self._mask_clip(self.frame)
            changed = self._set_sam_enabled(clip, enabled)
            if not enabled:
                pending = getattr(self, "_pending_sam_preview", None)
                if pending is not None and self._mask_clip(pending[1]) == clip:
                    self._pending_sam_preview = None
                if ((self._people_range is not None and self._people_range.clip == clip)
                        or (self._active_range_job is not None and self._active_range_job[0] == clip)):
                    self.cancel_mask_range()
                if self.people_proposal is not None:
                    self.cancel_people()
                sam = getattr(self, "sam", None)
                if sam is not None and (sam.key is None or self._mask_clip(sam.key[1]) == clip):
                    if getattr(sam, "busy", False) or getattr(sam, "request", 0):
                        sam.close()
                if getattr(self, "mask_tool", None) in ("sam", "box"):
                    self.mask_tool = "paint"
                    changed = True
            else:
                if getattr(self, "mask_tool", None) not in ("sam", "box") and not self.has_sam_edit():
                    self.brush_end()
                    self.mask_tool = "sam"
                    self.brush_cursor = None
                    self.brush_erase_override = None
                    changed = True
            if not changed:
                return
        elif self.mask_presets[name] == enabled:
            return
        else:
            self.mask_presets[name] = enabled
        self._update_coverage()
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()

    def toggle_mask_overlay(self) -> None:
        self.mask_show = not self.mask_show
        self.wells_rev += 1
        self.touch()

    def set_mask_alpha(self, value: float) -> None:
        self.mask_alpha = float(max(0.0, min(1.0, value)))
        self.wells_rev += 1
        self.touch()

    def mask_click(self, lens: int, x: float, y: float, positive: bool = True) -> None:
        if self.loading or self.mask_edit_locked() or not self.mask_frame_is_kept(self.frame):
            return
        if self.source is None or not self.can_edit_masks():
            return
        src_frame = self._source_frame_for_lens(lens, self.frame)
        if src_frame is None:
            return
        key = (lens, src_frame)
        pts = self.sam_points.setdefault(key, [])
        pts.append((float(x), float(y), bool(positive)))
        self.sam_seeds[self._mask_clip(self.frame)] = key
        self.set_mask_preset("operator", True)
        self.lanes_rev += 1
        self._submit_sam_preview(lens, src_frame)

    def mask_box(self, lens: int, x0: float, y0: float, x1: float, y1: float) -> None:
        if self.loading or self.mask_edit_locked() or not self.mask_frame_is_kept(self.frame):
            return
        if self.source is None or not self.can_edit_masks():
            return
        bx0, bx1 = sorted((max(0.0, min(1.0, float(x0))), max(0.0, min(1.0, float(x1)))))
        by0, by1 = sorted((max(0.0, min(1.0, float(y0))), max(0.0, min(1.0, float(y1)))))
        if (bx1 - bx0) < 0.01 or (by1 - by0) < 0.01:
            return
        src_frame = self._source_frame_for_lens(lens, self.frame)
        if src_frame is None:
            return
        key = (lens, src_frame)
        self._edit_mask_box(key, (bx0, by0, bx1, by1))

    def _current_mask_box_key(self):
        seed = self.sam_seeds.get(self._mask_clip(self.frame))
        if (
            seed is not None
            and self._source_frame_for_lens(seed[0], self.frame) == seed[1]
            and seed in self.sam_boxes
        ):
            return seed
        for lens in range(self.lens_count):
            src_frame = self._source_frame_for_lens(lens, self.frame)
            if src_frame is not None and (lens, src_frame) in self.sam_boxes:
                return (lens, src_frame)
        return None

    def has_mask_box(self) -> bool:
        return self._current_mask_box_key() is not None

    def remove_mask_box(self) -> None:
        if self.mask_edit_locked() or not self.can_edit_masks() or self.source is None:
            return
        key = self._current_mask_box_key()
        if key is not None:
            self._edit_mask_box(key, None)

    def _edit_mask_box(self, key, box) -> None:
        clip = self._mask_clip(key[1])
        seed = self.sam_seeds.get(clip)
        points = tuple(self.sam_points.get(key, ()))
        snap_color_rev = getattr(self, "color_revision", 0)
        before = (self.sam_boxes.get(key), self.sam_single.get(key), seed, points, snap_color_rev)
        if before[0] == box:
            return
        if box is not None or self.sam_points.get(key):
            seed = key
        elif seed == key:
            seed = None
        after = (box, None, seed, points, snap_color_rev)
        self._restore_mask_box(key, after)
        mask = before[1]
        self._record_mask_edit(
            "capture.remove_box" if box is None else "capture.tool_box",
            lambda owner, value: owner._restore_mask_box(key, value),
            before, after, mask.numel if mask is not None else 0,
        )
        self._update_coverage()
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()

    def _restore_mask_box(self, key, state) -> None:
        lens, frame = key
        box, mask, seed, points, *rest = state
        mask_rev = rest[0] if rest else getattr(self, "color_revision", 0)
        clip = self._mask_clip(frame)
        if tuple(self.sam_points.get(key, ())) != points:
            mask = None
            seed = self.sam_seeds.get(clip)
        if mask_rev != getattr(self, "color_revision", 0):
            mask = None
        has_prompt = box is not None or bool(self.sam_points.get(key))
        if self._pending_sam_preview == key and (mask is not None or not has_prompt):
            self._pending_sam_preview = None
        is_current = self._source_frame_for_lens(lens, self.frame) == frame
        if self.sam.key == key or (is_current and self.sam.phase == "queued"):
            self.sam.close()
        if box is None:
            self.sam_boxes.pop(key, None)
        else:
            self.sam_boxes[key] = box
        if mask is None:
            self.sam_single.pop(key, None)
        else:
            self.sam_single[key] = mask
        if seed is None:
            self.sam_seeds.pop(clip, None)
        else:
            self.sam_seeds[clip] = seed
        if is_current and has_prompt:
            if box is not None:
                self.set_mask_preset("operator", True)
            if mask is None:
                self._submit_sam_preview(lens, frame)

    def _sam_preview_input(self, lens: int, frame_idx: int):
        source = self.source
        if source.kind == "video":
            current_rev = getattr(self, "color_revision", 0)
            if getattr(self, "displayed_color_revision", current_rev) != current_rev:
                return None
            displayed_idx, *frames = self.displayed
            return (
                frames[lens]
                if self._source_frame_for_lens(lens, displayed_idx) == frame_idx and lens < len(frames)
                else None
            )
        if source.kind == "image_folder":
            return source.image_frame_path(lens, frame_idx)
        return bytes(source.read_encoded(lens, frame_idx))

    def _submit_sam_preview(self, lens: int, frame_idx: int) -> None:
        if self.mask_edit_locked():
            return
        self.cancel_people()
        revision = self._sam_preview_revision = getattr(self, "_sam_preview_revision", 0) + 1
        key = (lens, frame_idx)
        if self.sam.phase == "closing":
            self._pending_sam_preview = key
            return
        self._pending_sam_preview = None
        pts = list(self.sam_points.get(key, []))
        box = self.sam_boxes.get(key)
        source = self.source
        color_rev = getattr(self, "color_revision", 0)
        image = self._sam_preview_input(lens, frame_idx)
        if image is None:
            if self.sam.phase == "queued":
                self.sam.phase = "running" if self.sam.request else "idle"
            if (
                source is not None
                and getattr(source, "kind", "") == "video"
                and (getattr(self, "frame", None) == frame_idx
                     or getattr(self, "displayed_color_revision", color_rev) != color_rev)
            ):
                self._pending_sam_preview = key
            return
        out_shape = self._lens_shape(lens)
        self.sam.phase = "queued"
        self.sam.error = ""

        def _submit():
            if revision != self._sam_preview_revision:
                return
            if (self.source is not source or self.mask_edit_locked()
                    or self.sam_boxes.get(key) != box or self.sam_points.get(key, []) != pts):
                if self.sam.phase == "queued":
                    self.sam.phase = "running" if self.sam.request else "idle"
                return
            if getattr(self, "color_revision", 0) != color_rev:
                # Color changes close the old worker. Replay from the new display
                # when no newer deferred request has already taken its place.
                if self._pending_sam_preview is None:
                    self._pending_sam_preview = key
                    self._resume_sam_preview()
                return
            if self.sam.phase == "closing":
                self._pending_sam_preview = key
                return
            self._pending_sam_preview = None
            try:
                self._sam_submit_color_revision = color_rev
                self.sam.submit(lens, frame_idx, image, pts, box, out_shape)
                if self.sam.phase == "closing":
                    self._pending_sam_preview = key
            except Exception as error:
                self.sam.phase = "error"
                self.sam.error = str(error)
            self.wells_rev += 1
            self.touch()

        self.post(_submit)
        self.wells_rev += 1
        self.touch()

    def _resume_sam_preview(self) -> None:
        key = getattr(self, "_pending_sam_preview", None)
        if key is None:
            return
        lens, frame = key
        if self.source is None or not self.sam_enabled_for(frame) or not (
            self.sam_points.get(key) or self.sam_boxes.get(key) is not None
        ):
            self._pending_sam_preview = None
            return
        # A deferred prompt belongs to its frame. Resolve its image again after
        # the worker and the currently displayed color revision are ready.
        if (self.stage != 3 or self._source_frame_for_lens(lens, self.frame) != frame
                or not self.can_edit_masks() or self.mask_edit_locked()
                or not self._lens_frame_is_kept(lens, frame) or self.sam.busy):
            return
        if self.source.kind == "video" and self._sam_preview_input(lens, frame) is None:
            return
        self._submit_sam_preview(lens, frame)

    def _poll_sam(self) -> bool:
        worker_was_busy = self.sam.busy
        prev_status_rev = getattr(self.sam, "status_rev", 0)
        people_was_active = self.people_proposal is not None
        updated = (self.sam.request or self.sam.busy) and self.sam.poll()
        changed = self._poll_people_proposal(updated)
        if getattr(self.sam, "status_rev", 0) != prev_status_rev:
            changed = True
        current_color_rev = getattr(self, "color_revision", 0)
        if updated and not people_was_active:
            if (
                self.sam.mask is not None
                and self.sam.key is not None
                and getattr(self, "_sam_submit_color_revision", current_color_rev) == current_color_rev
            ):
                self.sam_single[self.sam.key] = self.sam.mask
                self._update_coverage()
                self.wells_rev += 1
                self.lanes_rev += 1
            else:
                self.sam.mask = None
                self.sam.key = None
            changed = True
        changed |= worker_was_busy != self.sam.busy
        self._resume_sam_preview()
        if self._people_range is not None:
            changed |= self._poll_people_range()
        elif self._active_range_job is not None:
            job_key = self._active_range_job
            job_rev = getattr(self, "_mask_range_color_revision", {}).get(job_key, current_color_rev)
            job = self.mask_range_jobs.get(job_key)
            if job_rev != current_color_rev:
                if job is not None:
                    try:
                        job.cancel()
                    except Exception:
                        pass
                    self.mask_range_jobs.pop(job_key, None)
                self._active_range_job = None
                self.mask_range_status = {}
                changed = True
            elif job is not None:
                st = job.status()
                prev_completed = self.mask_range_status.get("completed", -1)
                prev_done = self.mask_range_status.get("done", False)
                changed |= st != self.mask_range_status
                self.mask_range_status = st
                if st.get("completed", 0) != prev_completed or st.get("done", False) != prev_done:
                    self._update_coverage()
                    self.wells_rev += 1
                    self.lanes_rev += 1
                if st.get("done", False):
                    self._active_range_job = None
                    if st.get("error"):
                        self.error = lf.ui.tr("capture.err_mask_tracking").format(error=st["error"])
        if changed:
            self.touch()
        return changed

    def can_track_mask_range(self) -> bool:
        key = self.sam_seeds.get(self._mask_clip(self.frame))
        return bool(self.can_edit_masks() and self.source is not None
                    and self.people_proposal is None and self._active_range_job is None and not self.sam.busy
                    and not self.operator_mask_running()
                    and key is not None and self.sam_enabled_for(key[1]) and self._lens_frame_is_kept(key[0], key[1])
                    and (self.sam_points.get(key) or self.sam_boxes.get(key)))

    def apply_mask_range(
        self,
        lens: int | None = None,
        seed_frame: int | None = None,
        frame_window: tuple[int, int] | None = None,
        direction: str = "both",
    ) -> bool:
        if not self.can_edit_masks() or self.source is None:
            return False
        if self.people_proposal is not None or self._active_range_job is not None:
            return False
        current_clip = self._mask_clip(self.frame)
        tl = self._active_timeline_lens()
        default_lens, default_frame = self.sam_seeds.get(current_clip, (tl, self.frame))
        key = (int(default_lens if lens is None else lens), int(default_frame if seed_frame is None else seed_frame))
        lens, seed_frame = key
        if not self._lens_frame_is_kept(lens, seed_frame):
            return False
        clip = self._mask_clip(seed_frame)
        if len(self.clips) > 1:
            first, stop = self._clip_span(clip)
            low, high = frame_window if frame_window is not None else (first, stop - 1)
            frame_window = (max(first, low), min(stop - 1, high))
            if not frame_window[0] <= seed_frame <= frame_window[1]:
                return False
        pts = self.sam_points.get(key, [])
        box = self.sam_boxes.get(key)
        if not pts and box is None:
            self.error = lf.ui.tr("capture.err_need_sam_seed")
            self.touch()
            return False

        pending = getattr(self, "_pending_sam_preview", None)
        if pending is not None and self._mask_clip(pending[1]) == clip:
            self._pending_sam_preview = None
        self.sam.close()
        self.error = ""
        pts_arg = [[float(x), float(y), 1.0 if pos else 0.0] for (x, y, pos) in pts]
        box_arg = [float(box[0]), float(box[1]), float(box[2]), float(box[3])] if box is not None else None
        try:
            job = self._launch_mask_range(lens, seed_frame, frame_window, selection=self.capture_range,
                                          points=pts_arg, box=box_arg, direction=direction)
            self.mask_range_jobs[(clip, lens)] = job
            if hasattr(self, "_mask_range_color_revision"):
                self._mask_range_color_revision[(clip, lens)] = getattr(self, "color_revision", 0)
            self._active_range_job = (clip, lens)
            self.mask_range_status = job.status()
            self._enable_tracked_clip(clip)
            self.lanes_rev += 1
            self.touch()
            return True
        except Exception as error:
            self.error = lf.ui.tr("capture.err_mask_tracking_failed").format(error=error)
            self.touch()
            return False

    def _lens_circle_radius_fraction(self, lens: int = 0) -> float:
        if 0 <= lens < len(self.lenses):
            return float(self.lenses[lens].get("circle_radius_fraction", mk.ENGINE_CIRCLE_FRAC))
        return float(mk.ENGINE_CIRCLE_FRAC)

    def _launch_mask_range(self, lens, seed_frame, frame_window, *, selection, **prompt):
        reviewed = prompt.get("reviewed_border_offset") is not None
        return lf.capture.mask_range(
            source=self.source, range=selection, lens=lens, seed_frame=seed_frame,
            frame_window=frame_window, dilation=8,
            apply_lens_circle=not reviewed and self.mask_presets.get("circle", True) and self.is_fisheye,
            circle_radius_fraction=self._lens_circle_radius_fraction(lens), preview_mask_size=mk.PREVIEW_PX,
            cache_dir=_work_root(), **self.color_arguments(), **prompt,
        )

    def _enable_tracked_clip(self, clip: int) -> None:
        if len(self.clips) > 1:
            self.sam_clip_enabled[clip] = True
        else:
            self.mask_presets["operator"] = True

    def cancel_mask_range(self) -> None:
        if self._people_range is not None:
            self._people_range.cancel()
            self.touch()
            return
        if self._active_range_job is not None:
            job = self.mask_range_jobs.get(self._active_range_job)
            if job is not None:
                try:
                    job.cancel()
                except Exception:
                    pass
            self._active_range_job = None
            self.touch()

    def build_mask_spec(self):
        people_only = self.extraction.people_masks_only(self)
        spec = mk.build_capture_mask_spec(
            enable_lens_circle=bool(not people_only and self.mask_presets.get("circle", True) and self.is_fisheye),
            enable_rim_occluder=bool(not people_only and self.mask_presets.get("rim", False) and self.is_fisheye),
            lens_count=self.lens_count,
            lens_shapes=[self._lens_shape(l) for l in range(min(2, self.lens_count))],
            static_paint=[None, None] if people_only else self.static_paint,
            static_erase=[None, None] if people_only else self.static_erase,
            clip_paint=[] if people_only else [(self._clip_span(i), paint) for i, paint in self.clip_paint.items()],
            clip_erase=[] if people_only else [(self._clip_span(i), erase) for i, erase in self.clip_erase.items()],
            frame_add={} if people_only else self.frame_add,
            frame_erase={} if people_only else self.frame_erase,
            sam_single_masks={key: mask for key, mask in self.sam_single.items() if self.sam_enabled_for(key[1])},
            range_jobs={key: job for key, job in self.mask_range_jobs.items() if self._sam_enabled_in_clip(key[0])},
            rim_occluders=self.occluders,
            lens_circle_radius_fraction=self._lens_circle_radius_fraction(0),
            lens_circle_radius_fractions=[
                self._lens_circle_radius_fraction(l) for l in range(min(2, self.lens_count))
            ],
        )
        if spec is not None and self.operator_mask_has_masks() and hasattr(spec, "merge_operator_job"):
            spec.merge_operator_job(self._operator_mask_job)
        lens_static = getattr(self, "lens_static_masks", None) or {}
        target_count = self.mask_target_count()
        attached_files: set[str] = set()
        attached_dirs: set[str] = set()
        if lens_static and spec is not None:
            adder = getattr(spec, "add_static_lens_mask_file", None) or getattr(spec, "set_static_lens_mask_file", None)
            if callable(adder):
                for lens, paths in sorted(lens_static.items()):
                    target_lens = int(lens)
                    if paths and (target_lens < 0 or target_lens >= target_count):
                        raise RuntimeError(lf.ui.tr("capture.err_mask_load_failed").format(path=Path(paths[0]).name))
                    for mpath in paths:
                        p = Path(mpath)
                        if not p.is_file():
                            raise RuntimeError(lf.ui.tr("capture.err_mask_load_failed").format(path=p.name))
                        if adder(target_lens, str(p)) is False:
                            raise RuntimeError(lf.ui.tr("capture.err_mask_load_failed").format(path=p.name))
                        attached_files.add(os.path.normcase(str(p)))
        mask_dirs = getattr(self, "dropped_mask_dirs", None) or {}
        loaded_dir_targets: set[int] = set()
        if mask_dirs and spec is not None and hasattr(spec, "load_mask_directory"):
            for lens, dirs in sorted(mask_dirs.items()):
                target_lens = int(lens)
                if dirs and (target_lens < 0 or target_lens >= target_count):
                    raise RuntimeError(lf.ui.tr("capture.err_mask_load_failed").format(path=Path(dirs[0]).name))
                if len(dirs) > 1:
                    raise RuntimeError(lf.ui.tr("capture.err_mask_load_failed").format(path=Path(dirs[1]).name))
                for dpath in dirs:
                    p = Path(dpath)
                    if target_lens in loaded_dir_targets:
                        raise RuntimeError(lf.ui.tr("capture.err_mask_load_failed").format(path=p.name))
                    if not p.is_dir():
                        raise RuntimeError(lf.ui.tr("capture.err_mask_load_failed").format(path=p.name))
                    loaded = spec.load_mask_directory(target_lens, str(p))
                    if loaded is False or (isinstance(loaded, int) and loaded <= 0):
                        raise RuntimeError(lf.ui.tr("capture.err_mask_load_failed").format(path=p.name))
                    loaded_dir_targets.add(target_lens)
                    attached_dirs.add(os.path.normcase(str(p)))
        dropped = list(getattr(self, "dropped_mask_paths", []) or [])
        if not people_only and dropped and spec is not None:
            adder = getattr(spec, "add_static_lens_mask_file", None) or getattr(spec, "set_static_lens_mask_file", None)
            target_count = self.mask_target_count()
            for idx, mpath in enumerate(dropped):
                p = Path(mpath)
                norm_key = os.path.normcase(str(p))
                if norm_key in attached_dirs or norm_key in attached_files:
                    continue
                if p.is_dir() and hasattr(spec, "load_mask_directory"):
                    lens = idx if (len(dropped) > 1 and idx < target_count) else 0
                    if lens in loaded_dir_targets:
                        raise RuntimeError(lf.ui.tr("capture.err_mask_load_failed").format(path=p.name))
                    loaded = spec.load_mask_directory(lens, str(p))
                    if loaded is False or (isinstance(loaded, int) and loaded <= 0):
                        raise RuntimeError(lf.ui.tr("capture.err_mask_load_failed").format(path=p.name))
                    loaded_dir_targets.add(lens)
                    attached_dirs.add(norm_key)
                elif p.is_file() and callable(adder):
                    lens = idx if (len(dropped) > 1 and idx < target_count) else 0
                    if adder(lens, str(p)) is False:
                        raise RuntimeError(lf.ui.tr("capture.err_mask_load_failed").format(path=p.name))
                    attached_files.add(norm_key)
                elif not p.exists():
                    raise RuntimeError(lf.ui.tr("capture.err_mask_load_failed").format(path=p.name))
        return spec

    def mask_summary(self, *, all_clips: bool = False) -> str:
        parts = []
        if self.mask_presets.get("circle") and self.is_fisheye:
            parts.append("Lens circle")
        if self.mask_presets.get("rim") and self.is_fisheye:
            parts.append("rim")
        if self.operator_mask_has_masks():
            parts.append(lf.ui.tr("capture.mask_operator_short"))
        if any(bool(v) for v in (getattr(self, "lens_static_masks", None) or {}).values()):
            parts.append(lf.ui.tr("capture.static_camera_masks"))
        static_paint = (self.static_paint, *self.clip_paint.values()) if all_clips else (
            self._static_paint_for(self.frame),)
        if any(mk.any_nonzero(mask) for paint in static_paint for mask in paint):
            parts.append("static paint")
        if self.has_frame_paint():
            parts.append("frame paint")
        if all_clips:
            has_tracked = any(self._sam_enabled_in_clip(clip) for clip, _ in self.mask_range_jobs)
            has_preview = any(self.sam_enabled_for(frame) for _, frame in self.sam_single)
            if has_tracked or has_preview:
                parts.append("SAM 2")
        elif self.sam_enabled_for(self.frame):
            tracked = self.tracked_mask_count()
            if tracked > 0:
                parts.append(f"SAM 2 ({tracked} frames)")
            elif any(
                (src_f := self._source_frame_for_lens(lens, self.frame)) is not None
                and (lens, src_f) in self.sam_single
                for lens in range(self.lens_count)
            ):
                parts.append("SAM 2")
        return " · ".join(parts) if parts else "None"

    def _can_shortcut_mask_history(self, is_undo: bool) -> bool:
        if not self.mask_edit_locked():
            return True
        if self._people_range is not None or self.operator_mask_running() or self.people_proposal is None:
            return False
        getter = getattr(lf.undo, "get_undo_name" if is_undo else "get_redo_name", None)
        if not callable(getter):
            return False
        top_name = str(getter() or "")
        if not top_name:
            return False
        allowed = {
            lf.ui.tr("capture.static_camera_masks_add"),
            lf.ui.tr("capture.static_camera_masks_remove"),
            *(getattr(self, "_static_mask_undo_labels", None) or ()),
        }
        return top_name in allowed

    # ------------------------------------------------------------------ Keymap & Tick
    def _dispatch_capture_action(self, action) -> bool:
        A = lf.keymap.Action
        if action == A.CAPTURE_TOGGLE_TIMELINE and self.capture_path:
            self.toggle_timeline()
            return True
        if not self.can_edit_masks() or self.source is None:
            return False
        if self.stage == 3 and action in (A.UNDO, A.REDO):
            is_undo = action == A.UNDO
            if not self._can_shortcut_mask_history(is_undo):
                return True
            self.brush_end()
            if is_undo:
                if not lf.undo.can_undo():
                    return False
                lf.undo.undo()
                return True
            if not lf.undo.can_redo():
                return False
            (lf.undo.undo if action == A.UNDO else lf.undo.redo)()
            return True
        if action == A.CAPTURE_TOGGLE_MASK_OVERLAY and self.stage == 3:
            self.toggle_mask_overlay()
            return True
        if action == A.CAPTURE_MASK_BRUSH and self.stage == 3:
            self._mask_key("paint")
            return True
        if action == A.CAPTURE_MASK_ERASE and self.stage == 3:
            self._mask_key("erase")
            return True
        if action == A.CAPTURE_EXCLUDE_SPAN and self.stage == 2:
            self.exclude_around_playhead()
            return True
        return False

    def _mask_key(self, tool: str) -> None:
        now = time.monotonic()
        if now - self._last_mask_key < 0.2:
            return
        self._last_mask_key = now
        self.set_mask_tool(tool)

    def on_global_key(self, logical_key: int, physical_key: int, mods: int, repeat: bool) -> bool:
        active_rail = lf.ui.get_main_panel_active_tab()
        if active_rail in ("lfs.capture_rail", "lfs.frame_extractor_rail"):
            if active_rail != self.rail_panel_id:
                return False
        else:
            active_dock = lf.ui.get_bottom_dock_active_tab()
            if active_dock in ("lfs.capture_timeline", "lfs.frame_extractor_timeline"):
                if active_dock != self.timeline_panel_id:
                    return False
            elif self.extraction.enabled:
                return False
        if not self.capture_path or repeat:
            return False
        if self.handoff_phase == "handed_off":
            return False
        try:
            keymap = lf.keymap
            if keymap.is_capturing():
                return False
            action = keymap.get_action_for_key(keymap.ToolMode.CAPTURE, int(logical_key), int(mods))
            if action != keymap.Action.NONE and self._dispatch_capture_action(action):
                return True
            if self.slam_phase == "ready" and self.source is not None and mods == 0:
                if logical_key == int(lf.ui.Key.I) and self.stage == 2:
                    self.set_range_edge_at_playhead("in")
                    return True
                if logical_key == int(lf.ui.Key.O) and self.stage == 2:
                    self.set_range_edge_at_playhead("out")
                    return True
        except Exception:
            pass
        return False

    def on_rml_key(self, event) -> None:
        if not self.capture_path:
            return
        target = event.target()
        while target is not None:
            if target.tag_name.lower() in ("input", "textarea", "select"):
                return
            if target.has_attribute("contenteditable"):
                return
            target = target.parent()
        try:
            self._sync_brush_modifier(event)
            ki = int(event.get_parameter("key_identifier", "0"))
            code = native_key(ki)
            if code is None:
                return
            mods = 0
            if event.get_bool_parameter("shift_key", False):
                mods |= lf.keymap.Modifier.SHIFT.value
            if event.get_bool_parameter("ctrl_key", False):
                mods |= lf.keymap.Modifier.CTRL.value
            if event.get_bool_parameter("alt_key", False):
                mods |= lf.keymap.Modifier.ALT.value
            if event.get_bool_parameter("meta_key", False):
                mods |= lf.keymap.Modifier.SUPER.value
            action = lf.keymap.get_action_for_key(lf.keymap.ToolMode.CAPTURE, code, mods)
            if action != lf.keymap.Action.NONE and self._dispatch_capture_action(action):
                event.stop_propagation()
                return
            if self.timeline_mode == "match" and mods == 0 and code == ord("R"):
                if not self.hold_ref:
                    self.hold_ref = True
                    self.match_rev += 1
                    self.touch(rail=False)
                event.stop_propagation()
                return
            if self.slam_phase == "ready" and mods == 0 and self.stage == 2:
                if code == ord("I"):
                    self.set_range_edge_at_playhead("in")
                    event.stop_propagation()
                elif code == ord("O"):
                    self.set_range_edge_at_playhead("out")
                    event.stop_propagation()
        except Exception:
            pass

    def on_rml_keyup(self, event) -> None:
        try:
            self._sync_brush_modifier(event)
        except Exception:
            pass
        if not getattr(self, "hold_ref", False):
            return
        try:
            self._sync_brush_modifier(event)
            ki = int(event.get_parameter("key_identifier", "0"))
            code = native_key(ki)
            if code == ord("R"):
                self.hold_ref = False
                self.match_rev += 1
                self.touch(rail=False)
                event.stop_propagation()
        except Exception:
            pass

    def set_hold_ref(self, active: bool) -> None:
        active = bool(active)
        if active != self.hold_ref:
            self.hold_ref = active
            self.match_rev += 1
            self.touch(rail=False)

    def post(self, fn) -> None:
        self._posted.append(fn)
        lf.ui.request_redraw()

    def _is_tick_busy(self) -> bool:
        return bool(
            self.loading
            or self.extraction.future is not None
            or self.camera.mode in ("tween", "orbit", "chase")
            or self.sam.busy
            or self._active_range_job is not None
            or self.operator_mask_running()
            or self.slam_phase in ("starting", "running", "finishing")
            or self.handoff_phase in ("exporting", "loading", "settling", "cancelling")
            or self._proposal_future is not None
        )

    @staticmethod
    def _request_redraw(delay: float = 0.0) -> None:
        if delay > 0.0:
            try:
                lf.ui.request_redraw(delay)
                return
            except TypeError:
                pass
        lf.ui.request_redraw()

    def tick(self) -> None:
        while self._posted:
            fn = self._posted.pop(0)
            try:
                fn()
            except Exception as error:
                self.error = str(error)

        now = time.monotonic()
        elapsed = now - self._last_tick
        if elapsed < 0.004:
            # A settled frame may be the only update that wakes an idle viewport.
            if self._poll_frame_decode():
                self.touch()
            if self._is_tick_busy():
                self._request_redraw(min(0.004, max(0.001, 0.004 - elapsed)))
            return
        self._last_tick = now

        if self._handoff_scene_stale():
            self._discard_stale_handoff()
            return

        changed = self._poll_jobs()
        changed |= self.extraction.poll(self)
        changed |= self._poll_frame_decode()

        changed |= self._poll_sam()
        changed |= self._poll_operator_mask()
        changed |= self._poll_slam_stop()
        viewport_changed = False
        if self.session is not None and self.slam_phase in ("starting", "running", "finishing", "done"):
            if self.slam_phase != "done" or now - self.finished_at < 6.0:
                prev_slam_phase = self.slam_phase
                prev_snap_phase = (self.snap or {}).get("phase")
                prev_match_rev = self.match_rev
                if self._poll_slam():
                    viewport_changed = True
                    phase_changed = (
                        self.slam_phase != prev_slam_phase
                        or (self.snap or {}).get("phase") != prev_snap_phase
                        or self.match_rev != prev_match_rev
                    )
                    if phase_changed or now - getattr(self, "_last_slam_ui_touch", 0.0) >= 0.10:
                        changed = True
                        self._last_slam_ui_touch = now
            elif self.publisher is not None and self.publisher.name:
                self.publisher.tick_visuals()

        self._update_collapse()
        changed |= self._poll_frame_proposal()
        if (
            self.slam_phase == "done"
            and getattr(self, "_proposed_cameras_deferred", False)
            and self.step5_cameras_visible()
        ):
            self._apply_proposed_cameras_to_viewport(getattr(self, "_pending_proposed_camera_ids", None))
            changed = True
        self._poll_handoff()
        if hasattr(self.camera, "check_user_override"):
            self.camera.check_user_override()
        if self.camera.update():
            viewport_changed = True
        if changed:
            self.touch()
        elif viewport_changed:
            lf.ui.request_redraw()

        if self._is_tick_busy():
            lf.ui.request_redraw()

    def state(self) -> dict[str, Any]:
        s = self.snap
        return {
            "capture": self.capture_path,
            "video_paths": list(self.video_paths),
            "clip_count": len(self.clips),
            "source_kind": self.source_kind,
            "stage": self.stage,
            "status": dict(self.status),
            "loading": self.loading,
            "error": self.error,
            "duration": self.duration,
            "frame_count": self.frame_count,
            "lens_count": self.lens_count,
            "playhead": self.playhead,
            "frame": self.frame,
            "range": [self.range_in, self.range_out],
            "excluded": list(self.excluded),
            "kept_count": self.kept_count() if self.frame_count > 0 else 0,
            "suggestion": list(self.suggestion) if self.suggestion else None,
            "suggestion_accepted": self.suggestion_accepted,
            "density": self.active_density if self.source is not None else self.density,
            "preview_cloud": self.preview_cloud,
            "preview_point_count": self.preview_point_count,
            "odometry_path_m": float(self.odometry["path_length_m"]) if self.odometry else None,
            "capture_time": str(self.metadata.get("capture_time", "")),
            "timeline_mode": self.timeline_mode,
            "timeline_visible": self.timeline_visible,
            "bottom_dock_collapsed": bool(lf.ui.is_bottom_dock_collapsed()),
            "mask_tool": self.mask_tool,
            "paint_scope": self.paint_scope,
            "mask_presets": dict(self.mask_presets),
            "mask_coverage": list(self.coverage),
            "sam_phase": self.sam.phase,
            "sam_error": self.sam.error,
            "sam_scores": list(self.sam.scores),
            "mask_range_status": dict(self.mask_range_status),
            "operator_mask_status": dict(self.operator_mask_status),
            "operator_mask_result_status": self.operator_mask_result_status,
            "tracked_mask_count": self.tracked_mask_count(),
            "slam_phase": self.slam_phase,
            "slam_fps": self.slam_fps,
            "slam_snapshot_phase": s.get("phase"),
            "frame_selection": self.frame_selection_dict(),
            "frame_proposal": dict(self.frame_proposal) if self.frame_proposal else None,
            "slam_state": s.get("state"),
            "slam_color_mode": self.color_mode,
            "slam_cutaway_mode": self.cutaway_mode,
            "slam_visual_opts": dict(self.visual_opts),
            "slam_keyframes": s.get("keyframes"),
            "slam_loops": s.get("loop_closures"),
            "slam_map_points": s.get("map_points"),
            "lidar_rmse_m": s.get("lidar_rmse_m"),
            "reprojection_median_px": s.get("reprojection_median_px"),
            "masked_keypoints_rejected": s.get("masked_keypoints_rejected"),
            "masked_keypoints_in_mask": s.get("masked_keypoints_in_mask"),
            "handoff_phase": self.handoff_phase,
            "dataset_dir": self.dataset_dir,
            "handoff_counts": dict(self.handoff_counts),
        }


_CONTROLLER: CaptureController | None = None
_SHUTTING_DOWN: bool = False


def get() -> CaptureController:
    global _CONTROLLER
    if _CONTROLLER is None:
        _CONTROLLER = CaptureController()
    return _CONTROLLER


_DEFAULT_GET = get


def get_existing() -> CaptureController | None:
    if _SHUTTING_DOWN:
        return None
    if _CONTROLLER is not None:
        return _CONTROLLER
    if get is not _DEFAULT_GET:
        return get()
    return None


def shutdown() -> None:
    """Called during Python UI cleanup before process GPU teardown."""
    global _CONTROLLER, _EXTRACTOR, _SHUTTING_DOWN
    _SHUTTING_DOWN = True
    ctrl, _CONTROLLER = _CONTROLLER, None
    extractor, _EXTRACTOR = _EXTRACTOR, None
    try:
        if extractor is not None:
            extractor.shutdown()
    finally:
        if ctrl is not None:
            ctrl.shutdown()
_EXTRACTOR: CaptureController | None = None


def extraction_running() -> bool:
    return _EXTRACTOR is not None and _EXTRACTOR.extraction.future is not None and not _EXTRACTOR.extraction.future.done()


def get_extractor() -> CaptureController:
    global _EXTRACTOR
    if _EXTRACTOR is None:
        _EXTRACTOR = CaptureController(extracting=True)
    return _EXTRACTOR


def get_existing_extractor() -> CaptureController | None:
    return None if _SHUTTING_DOWN else _EXTRACTOR
