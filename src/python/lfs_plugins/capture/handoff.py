# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 4 (SLAM execution/visuals) and Stage 5 (COLMAP + regular Training tab handoff)."""

from __future__ import annotations

import errno
import inspect
import math
import os
import shutil
import time
from concurrent.futures import CancelledError
from itertools import count
from tempfile import mkdtemp
from threading import Event, Lock
from _lfs_path_io import Path, TemporaryDirectory
from typing import Any

import lichtfeld as lf

from . import preferences as capture_prefs
from .camera_director import _capture_dataset_location, _request_overlay_sync, _work_root, resolve_fit_metric

SLAM_STEPS = (
    ("Tracking", ("initializing", "tracking")),
    ("Closing loops", ("loop_closure",)),
    ("Refining poses", ("refining",)),
    ("Colouring cloud", ("colorizing",)),
)
SCENE_PUBLISH_INTERVAL_S = 0.033
SLAM_BULK_PUBLISH_INTERVAL_S = 1.0
PREVIEW_NODE = "Capture preview"
PATH_NODE = "Capture path"
TRAIN_ITERATIONS = 30000


def _has_worker_timeline(snapshot: dict[str, Any]) -> bool:
    return "followed_submap_kf_marks" in snapshot and "followed_submap_fit_trace" in snapshot


def _is_cancelled_error(exc: BaseException) -> bool:
    if isinstance(exc, CancelledError):
        return True
    lf_cancelled = getattr(lf, "CancelledError", None)
    return isinstance(lf_cancelled, type) and issubclass(lf_cancelled, BaseException) and isinstance(exc, lf_cancelled)


class _HandoffCancel:
    """Pairs a Python Event, a native std::stop_source, and a publication commit gate."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._event = Event()
        self._state = "active"  # active | cancelled | committing | committed
        self.native = None
        cap = getattr(lf, "capture", None)
        factory = getattr(cap, "OpenCancellation", None)
        if callable(factory):
            try:
                self.native = factory()
            except Exception:
                self.native = None

    def request_cancel(self) -> bool:
        with self._lock:
            if self._state in ("committing", "committed"):
                return False
            self._state = "cancelled"
            self._event.set()
        if self.native is not None:
            try:
                self.native.cancel()
            except Exception:
                pass
        return True

    def set(self) -> None:
        self.request_cancel()

    def begin_commit(self) -> bool:
        with self._lock:
            if self._state == "cancelled" or self._event.is_set():
                return False
            self._state = "committing"
            return True

    def mark_committed(self) -> None:
        with self._lock:
            if self._state == "committing":
                self._state = "committed"

    def is_committed(self) -> bool:
        with self._lock:
            return self._state in ("committing", "committed")

    def is_set(self) -> bool:
        return self._event.is_set()


def _handoff_progress_reporter(cancel, progress_state):
    last_redraw = 0.0

    def report(phase, completed, total):
        nonlocal last_redraw
        if cancel.is_set():
            return
        previous = progress_state[0]
        current = (phase, completed, total)
        if current == previous:
            return
        progress_state[0] = current
        now = time.monotonic()
        if previous is not None and previous[0] == phase and completed != total and now - last_redraw < 0.10:
            return
        last_redraw = now
        try:
            lf.ui.request_redraw()
        except Exception:
            pass

    return report


def _supports_kwarg(fn, name: str) -> bool:
    side_effect = getattr(fn, "side_effect", None)
    probe = side_effect if callable(side_effect) else fn
    try:
        sig = inspect.signature(probe)
    except (TypeError, ValueError):
        # Built-in / nanobind callables without inspectable Python signatures support the kwarg.
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or (
            param.name == name
            and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ):
            return True
    return False


def _call_with_optional_cancel(fn, *args, cancel=None, **kwargs):
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    native = getattr(cancel, "native", None)
    if native is not None and _supports_kwarg(fn, "cancel"):
        return fn(*args, cancel=native, **kwargs)
    return fn(*args, **kwargs)


class SlamHandoffMixin:
    """Mixin providing Stage 4 live SLAM monitoring and Stage 5 training handoff for CaptureController."""

    # ------------------------------------------------------------------ Stage 4: SLAM
    def slam_stopping(self) -> bool:
        return self.slam_stop_future is not None and not self.slam_stop_future.done()

    def slam_in_progress(self) -> bool:
        return self.slam_phase in ("starting", "running", "finishing") or self.slam_stopping()

    def can_pause_slam(self) -> bool:
        return self.session is not None and self.slam_phase == "running" and self.slam_stop_future is None

    def can_stop_slam(self) -> bool:
        return self.session is not None and self.slam_in_progress() and self.slam_stop_future is None

    def _lidar_rig_calibration_blocked(self) -> bool:
        report = getattr(self, "report", None) or {}
        meta = getattr(self, "metadata", None) or {}
        is_lidar_rig = (
            report.get("input_kind") == "lidar_rig_mcap"
            or meta.get("input_kind") == "lidar_rig_mcap"
            or getattr(self, "source_kind", "") == "tersusmcap"
        )
        if not is_lidar_rig:
            return False
        return (
            report.get("tracking_calibration_ready") is False
            or meta.get("tracking_calibration_ready") is False
        )

    def can_start_slam(self) -> bool:
        return (self.slam_stop_future is None and self.slam_phase in ("ready", "stopped")
                and not self.loading and self.source is not None
                and not self._lidar_rig_calibration_blocked()
                and self._people_range is None
                and not (self._active_range_job is not None and self.operator_mask_needs_run())
                and not self.operator_mask_running()
                and self.handoff_phase not in ("exporting", "cancelling"))

    def slam_work_directory(self) -> str:
        return self.slam_work_directory_override or capture_prefs.slam_work_directory()

    def choose_slam_work_directory(self, reset: bool = False) -> None:
        if not self.can_start_slam():
            return
        path = "" if reset else lf.ui.open_folder_dialog(
            lf.ui.tr("capture.slam_work_directory"), self.slam_work_directory(),
        )
        if reset or path:
            self.slam_work_directory_override = path
            self.touch()

    def start_slam(self, *, confirmed_rig_order=None) -> None:
        if not self.can_start_slam():
            return
        stopped_root = None
        if self.slam_phase == "stopped" and self.publisher is not None and self.publisher.name:
            stopped_root = (self.publisher.name, self.publisher.render_cache_stats()["root_uuid"])
        if self._project_blocks_capture(publisher_root=stopped_root):
            self.error = lf.ui.tr("capture.err_slam_prepared_project_open")
            self.touch()
            return
        if self.calibration_path:
            if hasattr(self, "_apply_calibration_change"):
                self._apply_calibration_change(self.calibration_path)
            else:
                self._refresh_calibration()
            if self.calibration_error:
                self.error = lf.ui.tr("capture.err_slam_start_failed").format(error=self.calibration_error)
                self.touch()
                return
            if self.calibration_info.get("cameras") and (
                self._excluded_clips or self.excluded or self.range_in > 0.0 or self.range_out < self.duration
            ):
                self.error = lf.ui.tr("capture.err_rig_range")
                self.touch()
                return
            if self.calibration_info.get("positional"):
                rig_order = (self.source, self.calibration_path, tuple(self.video_paths),
                             tuple(self.calibration_info["cameras"]))
                if confirmed_rig_order != rig_order:
                    tr = lf.ui.tr
                    start_label = tr("capture.start_slam")

                    def confirm(button):
                        if button == start_label and self.source is rig_order[0]:
                            self.start_slam(confirmed_rig_order=rig_order)

                    lf.ui.confirm_dialog(
                        tr("capture.pill_calibration"),
                        tr("capture.rig_confirm_order").format(mapping=self.calibration_mapping()),
                        [start_label, tr("common.cancel")],
                        confirm,
                    )
                    return
        start_time = None
        if self.clip_is_excluded(0):
            for index in range(1, len(self.clips)):
                if self.clip_is_excluded(index):
                    continue
                span = self._clip_span(index)
                kept = self.clip_kept_frames(span) if span is not None else None
                if kept is not None:
                    start_time = self.frame_times[kept[0]]
                    break
            if start_time is None:
                self.error = lf.ui.tr("capture.err_slam_empty_range")
                self.touch()
                return
        work_directory = self.slam_work_directory()
        try:
            if work_directory:
                lf.slam._validate_work_directory(work_directory)
        except Exception as error:
            self.error = lf.ui.tr("capture.err_slam_start_failed").format(error=error)
            self.touch()
            return
        if self.people_proposal is not None:
            self.cancel_people()
        if self.operator_mask_needs_run():
            self.start_operator_mask(continue_action=("start_slam", confirmed_rig_order), from_slam=True)
            return
        try:
            mask_spec = self.build_mask_spec()
        except Exception as error:
            msg = lf.ui.tr("capture.err_slam_start_failed").format(error=error)
            if hasattr(self, "_set_external_mask_error"):
                self._set_external_mask_error(msg)
            else:
                self.error = msg
            self.touch()
            return
        session = lf.slam.Session()
        vpaths = list(getattr(self, "video_paths", []) or [])
        calib_path = str(getattr(self, "calibration_path", "") or "")
        slam_target = self.resolved_slam_path or self.capture_path
        if vpaths and (self.source_kind == "video" or len(vpaths) > 1):
            slam_target = vpaths[0]
        operator_mask_enabled = bool(self.auto_operator_mask and self.is_fisheye and self.lens_count == 2)
        operator_mask_in_slam = bool(operator_mask_enabled and not self.operator_mask_has_result())
        start_kwargs: dict[str, Any] = {
            "fps": float(getattr(self, "slam_fps", 30.0) or 30.0),
            "realtime": False,
            "save_camera_images": not self.metadata.get("equirectangular_tracking", False),
            "capture_masks": mask_spec,
            "operator_mask": operator_mask_in_slam,
            "ignore_sky": bool(getattr(self, "slam_ignore_sky", True)),
            "capture_source": self.source,
            **self.color_arguments(),
            "bulk_publish_interval": SLAM_BULK_PUBLISH_INTERVAL_S,
            "final_sparse_ba_budget_seconds": 120.0,
        }
        if bool(getattr(self, "slam_no_dense", False)):
            start_kwargs["no_dense"] = True
        if not self.calibration_info.get("cameras"):
            start_kwargs["capture_range"] = self.capture_range
        if work_directory:
            start_kwargs["work_directory"] = work_directory
        if calib_path:
            start_kwargs["calibration"] = calib_path
        if self.metadata.get("assume_equirectangular"):
            start_kwargs["assume_equirectangular"] = True
        layout = self.metadata.get("packed_fisheye_layout")
        if layout:
            start_kwargs["packed_fisheye_layout"] = layout
            start_kwargs["reverse_packed_lenses"] = bool(self.metadata.get("reverse_packed_lenses", False))
        if len(vpaths) > 1:
            start_kwargs["videos"] = vpaths
            if self._excluded_clips:
                # The range and masks use Capture's original clip order.
                start_kwargs["auto_order_clips"] = False
            if start_time is not None:
                start_kwargs["start_time"] = start_time
        self._stop_timeline_transport()
        self.sam.close()
        self.error = ""
        self.exported_dataset_dir = ""
        # Drop any in-flight device preview cloud and remove existing preview nodes so an RGB
        # preview cloud never lingers underneath live SLAM LiDAR-height / color-mode clouds.
        pending_cloud = self._jobs.pop("cloud", None)
        if pending_cloud is not None:
            pending_cloud.cancel()
        if self.preview_cloud:
            scene = lf.get_scene()
            for name in (PREVIEW_NODE, PATH_NODE):
                if scene is not None and scene.get_node(name) is not None:
                    scene.remove_node(name)
            self.preview_cloud = False
        started = False
        try:
            session.start(slam_target, **start_kwargs)
            started = True
            if stopped_root is not None:
                scene = lf.get_scene()
                name, uuid = stopped_root
                root = scene.get_node(name) if scene is not None else None
                if root is not None and root.uuid == uuid:
                    scene.remove_node(name)
        except Exception as error:
            if started:
                self._queue_slam_stop(session)
            self.error = lf.ui.tr("capture.err_slam_start_failed").format(error=error)
            self.touch()
            return
        self.slam_stop_future = None
        self.session = session
        self.publisher = lf.slam.ScenePublisher()
        try:
            self.publisher.set_transient(True)
        except Exception:
            pass
        try:
            self.publisher.set_color_mode(self.color_mode)
            self.publisher.set_cutaway_mode(self.cutaway_mode)
            self.publisher.set_visual_options(dict(self.visual_opts))
            if hasattr(self.publisher, "set_camera_color_mode"):
                self.publisher.set_camera_color_mode(getattr(self, "camera_color_mode", "default"))
        except Exception:
            pass

        self.slam_phase = "starting"
        self.training_seed_budget = "0"
        self.snap = {}
        self.frame_proposal = None
        self._keyframes_by_clip = None
        self._proposal_future = None
        self.slam_t0 = time.monotonic()
        self.slam_revision = -1
        self.next_publish = 0.0
        self.kf_marks, self.loop_marks, self.last_loops = [], [], 0
        self.loop_arcs = []
        self.fit_trace = []
        self._worker_histories = {}
        self._active_worker_key = None
        self._chase_coord_frame = None
        self._hovered_legend_bucket = None
        self._timeline_hover_time = None
        self._hovered_loop_arc = None
        self.fit_unit = "cm" if self.source_kind in ("lidar_rig_mcap", "tersus_mcap") else "px"
        self.match_images = [None, None]
        self.match_ref_images = [None, None]
        self.match_source_frames = [None, None]
        self.match_source_lenses = [0, 1]
        self.match_lens_rev = [0, 0]
        self.match_ref_rev = [0, 0]
        self._last_preview_rev = [0, 0]
        self._last_ref_rev = [0, 0]
        self._step5_frustums_applied = False
        self._pending_proposed_camera_ids = None
        self._proposed_cameras_deferred = False
        self.match_counts = [(0, 0), (0, 0)]
        self.hold_ref = False
        self.render_mode_set = False
        self.voxel_unit = None
        self._last_auto_voxel_size = None
        self.chase = None
        if hasattr(self.camera, "reset_state"):
            self.camera.reset_state()
        else:
            self.camera.user_override = False
            self.camera.commanded = None
        self.camera.mode = "chase"
        self.stage = 4
        for step in (2, 3):
            if self.status.get(step) == "ready":
                self.status[step] = "done"
        self.status[4] = "running"
        self.status[5] = "locked"
        self.collapse_state = "none"
        self._advanced = False
        self.timeline_visible = True
        self.set_timeline_mode("match")
        self._sync_timeline_dock(force=True)
        self.touch()

    def pause_slam(self) -> None:
        if not self.can_pause_slam():
            return
        state = self.session.snapshot()
        if state and state.get("running"):
            self.session.pause(not state.get("paused", False))
            self.touch()

    def stop_slam(self) -> None:
        if not self.can_stop_slam():
            return
        self._queue_slam_stop(self.session)
        self.touch()

    def _queue_slam_stop(self, session) -> None:
        self.slam_stop_future = self.pool.submit(session.stop)
        self.slam_stop_future.add_done_callback(lambda _future: lf.ui.request_redraw())

    def _poll_slam_stop(self) -> bool:
        future = self.slam_stop_future
        if future is None or not future.done():
            return False
        self.slam_stop_future = None
        try:
            future.result()
        except Exception as error:
            self.error = str(error)
        return True

    def set_color_mode(self, mode: str) -> None:
        if mode not in ("live_rgb", "rgb", "lidar"):
            return
        self.color_mode = mode
        if self.publisher is not None:
            try:
                self.publisher.set_color_mode(mode)
            except Exception:
                pass
        self.touch()

    def toggle_visual_option(self, key: str) -> None:
        if key == "cutaway":
            self.cutaway_mode = {"auto": "on", "on": "off", "off": "auto"}.get(
                getattr(self, "cutaway_mode", "auto"), "auto"
            )
            if self.publisher is not None:
                try:
                    self.publisher.set_cutaway_mode(self.cutaway_mode)
                except Exception:
                    pass
        elif key in self.visual_opts:
            self.visual_opts[key] = not self.visual_opts[key]
            if key == "show_slam_mask":
                self.match_rev += 1
                if hasattr(self, "match_lens_rev"):
                    self.match_lens_rev = [r + 1 for r in self.match_lens_rev]
            if key in ("show_camera_frustum", "show_overlays"):
                settings = lf.get_render_settings()
                if settings is not None:
                    settings.show_camera_frustums = bool(
                        self.visual_opts.get("show_overlays", True)
                        and self.visual_opts.get("show_camera_frustum", True)
                    )
            if self.publisher is not None:
                try:
                    self.publisher.set_visual_options(dict(self.visual_opts))
                except Exception:
                    pass
            if (
                key in ("show_camera_frustum", "show_overlays")
                and self.slam_phase == "done"
                and getattr(self, "_proposed_cameras_deferred", False)
                and self.step5_cameras_visible()
            ):
                self._apply_proposed_cameras_to_viewport(getattr(self, "_pending_proposed_camera_ids", None))
        self.touch()

    def slam_step_index(self) -> int:
        if self.slam_phase == "done":
            return len(SLAM_STEPS)
        state_str = str(self.snap.get("state", "")).lower()
        if state_str in ("draining depth", "adding depth"):
            return 3
        phase = str(self.snap.get("phase", "")).lower()
        for i, (_label, phases) in enumerate(SLAM_STEPS):
            if phase in phases:
                return i
        return 0

    def slam_step_active(self, index: int) -> bool:
        return self.slam_in_progress() and self.slam_step_index() == index

    def slam_step_done(self, index: int) -> bool:
        if self.slam_phase == "done":
            return True
        return self.slam_in_progress() and self.slam_step_index() > index

    def _apply_slam_render_settings(self, unit=None) -> None:
        settings = lf.get_render_settings()
        if settings is None:
            return
        if not self.render_mode_set:
            settings.show_camera_frustums = bool(
                self.visual_opts.get("show_overlays", True)
                and self.visual_opts.get("show_camera_frustum", True)
            )
            settings.point_cloud_mode = True
            settings.camera_frustum_scale = 0.045
            settings.focal_length_mm = 24.0
            settings.background_color = (0.038, 0.056, 0.088)
            settings.show_grid = True
            settings.grid_opacity = 0.20
            settings.voxel_size = 0.0015
            self._last_auto_voxel_size = float(settings.voxel_size)
            self.render_mode_set = True
        if unit is not None:
            from .. import slam_panel as sp
            unit_f = max(0.08, float(unit))
            if self.voxel_unit is None or abs(unit_f - self.voxel_unit) > 0.15 * self.voxel_unit:
                # Respect manual user adjustments to the Point Size slider during capture.
                cur_voxel = float(getattr(settings, "voxel_size", 0.0))
                user_overrode = (
                    self._last_auto_voxel_size is not None
                    and abs(cur_voxel - self._last_auto_voxel_size) > 1e-5
                )
                if not user_overrode:
                    auto_voxel = sp.auto_slam_voxel_size(unit_f)
                    settings.voxel_size = auto_voxel
                    self._last_auto_voxel_size = auto_voxel
                self.voxel_unit = unit_f

    def slam_timeline_clock(self) -> tuple[float, float]:
        snap = self.snap or {}
        if snap.get("parallel_submap_active") and int(snap.get("followed_submap_index", -1)) >= 0:
            dur = float(snap.get("followed_submap_duration", 0.0) or 0.0)
            ts = float(snap.get("followed_submap_timestamp", 0.0) or 0.0)
            if dur > 0.0:
                return ts, dur
        ts = float(snap.get("timestamp", 0.0) or 0.0) if self.session is not None else 0.0
        dur = float(snap.get("duration", self.duration) or self.duration or 0.0)
        return ts, dur

    def should_show_recenter_pill(self) -> bool:
        return (
            bool(self.capture_path)
            and self.handoff_phase not in ("loading", "settling", "handed_off")
            and self.slam_phase in ("starting", "running", "finishing", "done")
            and self.publisher is not None
            and bool(getattr(self.publisher, "name", ""))
            and bool(getattr(self.camera, "user_override", False))
        )

    def recenter_camera(self) -> None:
        if not self.capture_path or self.publisher is None or not getattr(self.publisher, "name", ""):
            return
        if hasattr(self.camera, "clear_user_override"):
            self.camera.clear_user_override()
        else:
            self.camera.user_override = False
            self.camera.commanded = None
        if self.slam_phase in ("starting", "running", "finishing"):
            cur = self.camera._current() if hasattr(self.camera, "_current") else None
            pose = self.publisher.viewport_state() if hasattr(self.publisher, "viewport_state") else None
            now = time.monotonic()
            center = tuple(float(v) for v in pose["center"]) if pose and "center" in pose else None
            raw_fwd = tuple(float(v) for v in pose["forward"]) if pose and "forward" in pose else None
            horiz_fwd = None
            if raw_fwd is not None:
                n = math.hypot(raw_fwd[0], raw_fwd[2])
                horiz_fwd = (raw_fwd[0] / n, 0.0, raw_fwd[2] / n) if n > 1e-6 else (0.0, 0.0, 1.0)
            self.chase = dict(
                eye=cur[0] if cur is not None else None,
                target=cur[1] if cur is not None else None,
                center=center,
                fwd=horiz_fwd,
                last=now,
                t0=now,
                sway_scale=0.0,
            )
            self.camera.mode = "chase"
            self.camera.commanded = None
            snap = self.snap or {}
            self._chase_coord_frame = (
                bool(snap.get("parallel_submap_active", False)),
                int(snap.get("followed_submap_index", -1)),
            )
        elif self.slam_phase == "done":
            b = self.final_bounds if self.final_bounds is not None else self.slam_bounds()
            if b is not None:
                self.frame_bounds(
                    b,
                    azimuth=self._current_azimuth(),
                    elevation=46.0,
                    fill=0.82,
                    duration=1.4,
                    orbit=True,
                    deg_per_s=2.5,
                    force=True,
                )
        self.touch()

    def _switch_worker_history(self, new_key: int | None) -> None:
        if not hasattr(self, "_worker_histories"):
            self._worker_histories = {}
        if not hasattr(self, "_active_worker_key"):
            self._active_worker_key = None
        if new_key == self._active_worker_key:
            return
        if new_key is None:
            self._worker_histories.clear()
        elif self._active_worker_key is not None:
            # The outgoing snapshot owns native history. Only keep polled lists
            # here, transferring them back to the controller on the next visit.
            history = {
                "loop_marks": self.loop_marks,
                "loop_arcs": self.loop_arcs,
                "last_loops": self.last_loops,
            }
            if not _has_worker_timeline(self.snap):
                history["kf_marks"] = self.kf_marks
                history["fit_trace"] = self.fit_trace
            self._worker_histories[self._active_worker_key] = history
        saved = self._worker_histories.pop(new_key, {}) if new_key is not None else {}
        self.kf_marks = saved.get("kf_marks", [])
        self.loop_marks = saved.get("loop_marks", [])
        self.loop_arcs = saved.get("loop_arcs", [])
        self.fit_trace = saved.get("fit_trace", [])
        self.last_loops = saved.get("last_loops", 0)
        self._active_worker_key = new_key
        if hasattr(self, "set_timeline_hover_time"):
            self.set_timeline_hover_time(None)
        if hasattr(self, "set_hovered_loop_arc"):
            self.set_hovered_loop_arc(None)
        self.range_rev += 1
        self.lanes_rev += 1

    def _poll_slam(self) -> bool:
        if self.session is None:
            return False
        # The training scene owns the data now. Avoid waiting on the session cleanup lock.
        if self.slam_phase == "done" and self.handoff_phase in ("settling", "handed_off"):
            return False
        now = time.monotonic()
        if self.publisher is not None and self.publisher.name:
            self.publisher.tick_visuals()
        state = self.session.snapshot(self.slam_revision if self.slam_revision >= 0 else (2**64 - 1))
        img_l = img_r = ref_l = ref_r = None
        if state is not None:
            self.slam_revision = state["revision"]
            img_l = state.pop("preview", None)
            img_r = state.pop("preview_right", None)
            ref_l = state.pop("preview_ref", None)
            ref_r = state.pop("preview_ref_right", None)
            worker_idx = int(state.get("followed_submap_index", -1)) if state.get("parallel_submap_active") else -1
            self._switch_worker_history(worker_idx if worker_idx >= 0 else None)
            self.snap = state
        phase_str = str(self.snap.get("phase", "")).lower()
        terminal = (
            state is not None
            and phase_str in ("finished", "stopped", "error")
            and not state.get("running", False)
        )
        dense = now >= self.next_publish or terminal
        if dense:
            self.next_publish = now + SCENE_PUBLISH_INTERVAL_S
        created = self.publisher.publish(self.session, dense) if self.publisher is not None else False
        if created or (self.publisher is not None and self.publisher.name and not self.render_mode_set):
            self._apply_slam_render_settings()
        if self.preview_cloud and self.publisher is not None and self.publisher.name:
            scene = lf.get_scene()
            for name in (PREVIEW_NODE, PATH_NODE):
                if scene is not None and scene.get_node(name) is not None:
                    scene.remove_node(name)
            self.preview_cloud = False

        if (img_l is not None or img_r is not None or ref_l is not None or ref_r is not None) and self.slam_phase not in ("finishing", "done"):
            if not hasattr(self, "_last_preview_rev"):
                self._last_preview_rev = [0, 0]
            if not hasattr(self, "_last_ref_rev"):
                self._last_ref_rev = [0, 0]
            if not hasattr(self, "match_lens_rev"):
                self.match_lens_rev = [0, 0]
            if not hasattr(self, "match_ref_rev"):
                self.match_ref_rev = [0, 0]
            if not hasattr(self, "match_source_frames"):
                self.match_source_frames = [None, None]
            if not hasattr(self, "match_source_lenses"):
                self.match_source_lenses = [0, 1]
            rev_l = int(state.get("preview_revision_left", 0) or 0) if state is not None else 0
            rev_r = int(state.get("preview_revision_right", 0) or 0) if state is not None else 0
            sf_l = state.get("preview_source_frame_left") if state is not None else None
            sf_r = state.get("preview_source_frame_right") if state is not None else None
            sl_l = state.get("preview_source_lens_left", 0) if state is not None else 0
            sl_r = state.get("preview_source_lens_right", 1) if state is not None else 1
            rrev_l = int(state.get("preview_ref_revision_left", 0) or 0) if state is not None else 0
            rrev_r = int(state.get("preview_ref_revision_right", 0) or 0) if state is not None else 0
            any_updated = False
            for idx, img, rev, src_frame, src_lens in (
                (0, img_l, rev_l, sf_l, sl_l),
                (1, img_r, rev_r, sf_r, sl_r),
            ):
                if img is not None and (rev == 0 or rev != self._last_preview_rev[idx] or self.match_images[idx] is None):
                    self.match_images[idx] = img
                    self.match_source_frames[idx] = int(src_frame) if src_frame is not None else None
                    self.match_source_lenses[idx] = int(src_lens) if src_lens is not None else idx
                    if rev > 0:
                        self._last_preview_rev[idx] = rev
                    self.match_lens_rev[idx] += 1
                    any_updated = True
            for idx, rimg, rrev in ((0, ref_l, rrev_l), (1, ref_r, rrev_r)):
                if rimg is not None and (rrev == 0 or rrev != self._last_ref_rev[idx] or self.match_ref_images[idx] is None):
                    self.match_ref_images[idx] = rimg
                    if rrev > 0:
                        self._last_ref_rev[idx] = rrev
                    self.match_ref_rev[idx] += 1
                    any_updated = True
            if any_updated:
                self.match_rev += 1

        if state is not None:
            if self.slam_phase == "starting" and phase_str == "tracking":
                self.slam_phase = "running"
            worker_key = self._active_worker_key
            lens_in = state.get("lens_inliers") or ()
            lens_fe = state.get("lens_features") or ()
            for l_idx in range(2):
                inl = int(lens_in[l_idx]) if l_idx < len(lens_in) else 0
                fea = int(lens_fe[l_idx]) if l_idx < len(lens_fe) else 0
                # A followed worker can end on a blank frame. Its zero counts are authoritative.
                if inl > 0 or fea > 0 or (worker_key is not None and l_idx < len(lens_in) and l_idx < len(lens_fe)):
                    self.match_counts[l_idx] = (inl, fea)
            ts = (
                float(state.get("followed_submap_timestamp", 0.0) or 0.0)
                if worker_key is not None
                else float(state.get("timestamp", 0.0) or 0.0)
            )
            if worker_key is not None and _has_worker_timeline(state):
                # The worker sampled all frames, including intervals without a UI poll.
                # Empty histories are authoritative too, e.g. before initialization.
                marks = state["followed_submap_kf_marks"]
                if len(marks) != len(self.kf_marks):
                    self.range_rev += 1
                self.kf_marks = marks
                self.fit_trace = state["followed_submap_fit_trace"]
                self.fit_unit = "px"
            elif phase_str == "tracking":
                # Polling may resume on the same worker after a native preview.
                if isinstance(self.kf_marks, tuple):
                    self.kf_marks = list(self.kf_marks)
                if isinstance(self.fit_trace, tuple):
                    self.fit_trace = list(self.fit_trace)
                kf = int(state.get("keyframes", 0) or 0)
                if not self.kf_marks or kf != self.kf_marks[-1][1]:
                    if not self.kf_marks or ts >= self.kf_marks[-1][0] - 1e-3:
                        self.kf_marks.append((ts, kf))
                        self.range_rev += 1
                lidar_m = float(state.get("lidar_rmse_m", 0.0) or 0.0)
                reproj_px = float(state.get("reprojection_median_px", 0.0) or state.get("rmse", 0.0) or 0.0)
                proc_ms = float(state.get("processing_ms", 0.0) or 0.0)
                if ts > 0.0 and (not self.fit_trace or ts >= self.fit_trace[-1][0] + 0.20):
                    if lidar_m > 0.0:
                        self.fit_unit = "cm"
                        self.fit_trace.append((ts, lidar_m * 100.0, proc_ms))
                    elif reproj_px > 0.0:
                        self.fit_unit = "px"
                        self.fit_trace.append((ts, reproj_px, proc_ms))
            raw_arcs = state.get("followed_submap_loop_arcs") if worker_key is not None else state.get("loop_arcs")
            if raw_arcs is not None:
                parsed_arcs = [(float(a), float(b)) for a, b in raw_arcs]
                if parsed_arcs != self.loop_arcs:
                    self.loop_arcs = parsed_arcs
                    self.range_rev += 1
            loops = (
                int(state.get("followed_submap_loop_closures", 0) or 0)
                if worker_key is not None
                else int(state.get("loop_closures", 0) or 0)
            )
            if loops > self.last_loops and phase_str in ("tracking", "loop_closure"):
                self.loop_marks.extend([ts] * (loops - self.last_loops))
                self.last_loops = loops
                self.range_rev += 1
            elif loops < self.last_loops:
                self.last_loops = loops
            if phase_str in ("loop_closure", "refining", "colorizing") and self.slam_phase in ("starting", "running"):
                self.slam_phase = "finishing"
                self.match_images = [None, None]
                self.match_ref_images = [None, None]
                self.match_source_frames = [None, None]
                self.match_source_lenses = [0, 1]
                self.match_lens_rev = [self.match_lens_rev[0] + 1, self.match_lens_rev[1] + 1]
                self.match_ref_rev = [self.match_ref_rev[0] + 1, self.match_ref_rev[1] + 1]
                self.hold_ref = False
                self.match_rev += 1
                self.track_done_at = time.monotonic()
                if self.collapse_state == "none":
                    self.collapse_state = "armed"
            if terminal and self.slam_phase not in ("done", "stopped", "error"):
                self._on_slam_terminal(state)

        self._update_slam_camera()
        return bool(state is not None or created)

    def _apply_proposed_cameras_to_viewport(self, selected_ids) -> None:
        if self.session is None or self.publisher is None or self.slam_phase != "done":
            return
        sync_fn = getattr(self.publisher, "sync_proposed_cameras", None)
        if not callable(sync_fn):
            return
        ids_arg = None if selected_ids is None else [int(x) for x in selected_ids]
        self._pending_proposed_camera_ids = ids_arg
        settings = lf.get_render_settings()
        if settings is not None:
            if not getattr(self, "_step5_frustums_applied", False):
                self._step5_frustums_applied = True
                if (
                    not getattr(self, "render_mode_set", False)
                    and hasattr(settings, "show_camera_frustums")
                    and (
                        self.visual_opts.get("show_overlays", True)
                        and self.visual_opts.get("show_camera_frustum", True)
                    )
                ):
                    settings.show_camera_frustums = True
                # Auto-scale frustums from scene spacing/extent when still at our tiny live-SLAM default.
                if hasattr(settings, "camera_frustum_scale") and abs(float(settings.camera_frustum_scale) - 0.045) < 0.01:
                    settings.camera_frustum_scale = self._auto_step5_frustum_scale()
        try:
            if hasattr(self.publisher, "set_visual_options"):
                self.publisher.set_visual_options(dict(self.visual_opts))
            if hasattr(self.publisher, "set_camera_color_mode"):
                self.publisher.set_camera_color_mode(getattr(self, "camera_color_mode", "default"))
            sync_fn(self.session, ids_arg)
        except Exception:
            return
        self._proposed_cameras_deferred = not self.step5_cameras_visible()
        lf.ui.request_redraw()

    def _auto_step5_frustum_scale(self) -> float:
        samples = getattr(self, "samples", None) or []
        positions = []
        for s in samples:
            c = s.get("center") if isinstance(s, dict) else getattr(s, "center", None)
            if c is not None and len(c) >= 3:
                try:
                    x, y, z = float(c[0]), float(c[1]), float(c[2])
                    if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                        positions.append((x, y, z))
                except (TypeError, ValueError):
                    pass
        if len(positions) >= 2:
            steps = []
            for a, b in zip(positions, positions[1:]):
                d = math.dist(a, b)
                if d > 1e-4:
                    steps.append(d)
            if steps:
                steps.sort()
                med_step = steps[len(steps) // 2]
                return max(0.03, min(0.25, round(0.35 * med_step, 3)))
        bounds = getattr(self, "final_bounds", None)
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            try:
                lo, hi = bounds[0], bounds[1]
                diag = math.dist(
                    (float(lo[0]), float(lo[1]), float(lo[2])),
                    (float(hi[0]), float(hi[1]), float(hi[2])),
                )
                if math.isfinite(diag) and diag > 1e-3:
                    return max(0.03, min(0.25, round(0.015 * diag, 3)))
            except (TypeError, ValueError, IndexError):
                pass
        return 0.25

    def _on_slam_terminal(self, state: dict[str, Any]) -> None:
        phase_str = str(state.get("phase", "")).lower()
        startup_failed = phase_str == "error" and self.slam_phase == "starting"
        if phase_str == "finished":
            if self.publisher is not None:
                self.publisher.publish(self.session, True)
            self.slam_phase = "done"
            self.status[4] = "done"
            self.status[5] = "ready"
            self.handoff_phase = "ready"
            self.finished_at = time.monotonic()
            if self.collapse_state == "none":
                self.collapse_state = "armed"
            self.match_images = [None, None]
            self.match_ref_images = [None, None]
            self.match_source_frames = [None, None]
            self.match_source_lenses = [0, 1]
            if hasattr(self, "match_lens_rev"):
                self.match_lens_rev = [self.match_lens_rev[0] + 1, self.match_lens_rev[1] + 1]
            if hasattr(self, "match_ref_rev"):
                self.match_ref_rev = [self.match_ref_rev[0] + 1, self.match_ref_rev[1] + 1]
            self.hold_ref = False
            self.match_rev += 1
            try:
                self.samples = list(self.session.keyframe_samples())
            except Exception:
                self.samples = []
            paths = state.get("source_video_paths") or ()
            if paths and self.samples and self.source_kind == "video" and not self.calibration_info.get("cameras"):
                # Auto-ordering defines the indices for both coverage and the unfiltered proposal.
                counts = [0] * len(paths)
                for sample in self.samples:
                    idx = sample.get("source_video_index")
                    if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < len(paths):
                        break
                    counts[idx] += 1
                else:
                    if (state.get("submap_merge_summary") or {}).get("valid") and len(self.samples) == state.get("keyframes"):
                        self._keyframes_by_clip = counts
                    if len(paths) > 1 and not self._excluded_clips and self.capture_range.is_default(self.duration):
                        state["clips_without_keyframes"] = [
                            path for i, path in enumerate(paths) if not counts[i]
                        ]
            self.refresh_frame_proposal()
        elif phase_str == "stopped" or startup_failed:
            self.slam_phase = "stopped"
            self.status[4] = "ready"
            self.collapse_state = "none"
            if self.camera.mode == "chase":
                self.camera.mode = "idle"
            if startup_failed:
                self.error = str(state.get("error") or state.get("message") or "")
            self.set_timeline_mode("range")
        else:
            self.slam_phase = "error"
            self.status[4] = "error"
            self.error = str(state.get("error") or state.get("message") or "")
        _request_overlay_sync()
        self.touch()

    def _update_slam_camera(self) -> None:
        if self.publisher is None or not self.publisher.name:
            return
        pose = self.publisher.viewport_state()
        if not pose:
            return
        if "scene_scale_unit" in pose:
            self._apply_slam_render_settings(pose["scene_scale_unit"])
        if hasattr(self.camera, "check_user_override") and self.camera.check_user_override():
            return
        if getattr(self.camera, "user_override", False):
            return
        if self.camera.mode != "chase":
            return
        if self.camera.commanded is not None and self.camera.user_moved():
            if hasattr(self.camera, "mark_user_override"):
                self.camera.mark_user_override()
            else:
                self.camera.mode = "idle"
            return

        from .. import slam_panel as sp

        now = time.monotonic()
        snap = self.snap or {}
        coord_frame = (
            bool(snap.get("parallel_submap_active", False)),
            int(snap.get("followed_submap_index", -1)),
        )
        prev_frame = getattr(self, "_chase_coord_frame", None)
        frame_changed = prev_frame is not None and coord_frame != prev_frame
        self._chase_coord_frame = coord_frame

        center = tuple(float(v) for v in pose["center"])
        raw_fwd = tuple(float(v) for v in pose["forward"])
        horiz_fwd = sp._normalize_vec3((raw_fwd[0], 0.0, raw_fwd[2]), fallback=(0.0, 0.0, 1.0))
        unit = max(0.25, float(pose.get("scene_scale_unit", 1.0)))

        if frame_changed and self.chase is not None:
            # Independent local submaps have unrelated coordinate origins; reset chase smoothing
            # immediately while preserving the user's relative viewing angle (no wild fly-throughs).
            cur_az = math.radians(self._current_azimuth())
            cur_elev = math.radians(self._current_elevation())
            dist = unit * (7.2 if pose.get("ceiling_cutaway_active", False) else 4.6)
            target = (center[0] + horiz_fwd[0] * unit * 1.4, center[1] - 0.20 * unit, center[2] + horiz_fwd[2] * unit * 1.4)
            eye = (
                target[0] + dist * math.cos(cur_elev) * math.sin(cur_az),
                target[1] + dist * math.sin(cur_elev),
                target[2] + dist * math.cos(cur_elev) * math.cos(cur_az),
            )
            self.chase = dict(eye=eye, target=target, center=center, fwd=horiz_fwd, last=now, t0=now, sway_scale=0.0)
            self.camera._set(eye, target)
            return

        if self.chase is None:
            self.chase = dict(eye=None, target=None, center=None, fwd=None, last=None, t0=now, sway_scale=0.0)
        c = self.chase
        dt = 0.016 if c["last"] is None else max(0.001, min(0.25, now - c["last"]))
        c["last"] = now

        # Smoothly attenuate procedural lateral sway on sharp turns, tracking instability, or stationary segments.
        eff_state = (
            str(snap.get("followed_submap_state") or "")
            if snap.get("parallel_submap_active")
            else str(snap.get("state") or "")
        )
        _, _, _, fit_high = resolve_fit_metric(snap)
        unstable = (
            eff_state == "Lost"
            or bool(snap.get("live_camera_is_ghost", False))
            or fit_high
        )
        if unstable or c["center"] is None:
            target_sway = 0.0
        else:
            step_dist = math.dist(center, c["center"])
            move_rate = step_dist / max(unit * max(dt, 0.04), 1e-3)
            move_gate = min(1.0, max(0.0, move_rate / 0.16))
            if c["fwd"] is not None:
                turn_cos = max(-1.0, min(1.0, horiz_fwd[0] * c["fwd"][0] + horiz_fwd[2] * c["fwd"][2]))
                turn_gate = min(1.0, max(0.0, (turn_cos - 0.82) / 0.16))
            else:
                turn_gate = 1.0
            target_sway = move_gate * turn_gate
        sway_alpha = 1.0 - math.exp(-dt / 0.65)
        c["sway_scale"] = (1.0 - sway_alpha) * float(c.get("sway_scale", 0.0)) + sway_alpha * target_sway

        eye, target, _up, c["center"], c["fwd"] = sp._chase_34_view(
            c["eye"],
            c["target"],
            c["center"],
            c["fwd"],
            pose,
            dt,
            now - c["t0"],
            tracking_unstable=unstable,
            sway_scale=c["sway_scale"],
        )
        c["eye"], c["target"] = eye, target
        self.camera._set(eye, target)

    def slam_bounds(self):
        scene = lf.get_scene()
        if scene is None or self.publisher is None or not self.publisher.name:
            return None
        node = scene.get_node(self.publisher.name + " Depth")
        if node is None or node.gaussian_count == 0:
            node = scene.get_node(self.publisher.name + " Points")
        if node is None:
            return None
        cloud = node.point_cloud()
        if cloud is None:
            return None
        return lf.capture.point_cloud_bounds(cloud.means, 2.0, 98.0)

    def _update_collapse(self) -> None:
        if (
            self.slam_phase == "done"
            and self.stage == 4
            and self.handoff_phase == "ready"
            and not self._advanced
            and time.monotonic() - self.finished_at >= 0.25
        ):
            self._advanced = True
            self.open_stage(5)

        if self.collapse_state != "armed":
            return
        since = time.monotonic() - (self.track_done_at or self.finished_at)
        if since < 0.25:
            return
        if self._pointer_in_timeline:
            self.collapse_state = "cancelled"
            return
        self.collapse_state = "collapsed"
        self.timeline_visible = False
        self._sync_timeline_dock(force=True)
        b = self.slam_bounds()
        self.final_bounds = b
        if hasattr(self.camera, "check_user_override"):
            self.camera.check_user_override()
        if b is not None and not getattr(self.camera, "user_override", False):
            self.frame_bounds(
                b,
                azimuth=self._current_azimuth(),
                elevation=46.0,
                fill=0.82,
                duration=2.2,
                orbit=True,
                deg_per_s=2.5,
            )
        self.touch()

    def _current_azimuth(self) -> float:
        getter = getattr(lf, "get_camera", None)
        cam = getter() if callable(getter) else None
        if cam is None:
            return 215.0
        e, t = cam.eye, cam.target
        return math.degrees(math.atan2(e[0] - t[0], e[2] - t[2]))

    def _current_elevation(self) -> float:
        getter = getattr(lf, "get_camera", None)
        cam = getter() if callable(getter) else None
        if cam is None:
            return 34.0
        e, t = cam.eye, cam.target
        horiz = math.hypot(e[0] - t[0], e[2] - t[2])
        if horiz < 1e-5:
            return 34.0
        elev = math.degrees(math.atan2(e[1] - t[1], horiz))
        return max(26.0, min(44.0, elev))

    def timeline_is_visible(self) -> bool:
        if not self.timeline_visible:
            return False
        is_enabled = getattr(lf.ui, "is_panel_enabled", None)
        if callable(is_enabled):
            try:
                if not is_enabled("lfs.capture_timeline"):
                    return False
            except Exception:
                pass
        is_collapsed = getattr(lf.ui, "is_bottom_dock_collapsed", None)
        if callable(is_collapsed):
            try:
                if is_collapsed():
                    return False
            except Exception:
                pass
        return True

    def _sync_timeline_dock(self, force: bool = False) -> None:
        if not force and self._applied_timeline == self.timeline_visible:
            return
        self._applied_timeline = self.timeline_visible
        try:
            if self.timeline_visible:
                if hasattr(lf.ui, "set_panel_enabled"):
                    lf.ui.set_panel_enabled("lfs.capture_timeline", True)
                if hasattr(lf.ui, "set_bottom_dock_collapsed"):
                    lf.ui.set_bottom_dock_collapsed(False)
                if hasattr(lf.ui, "activate_bottom_dock_tab"):
                    lf.ui.activate_bottom_dock_tab("lfs.capture_timeline")
            else:
                if hasattr(lf.ui, "set_bottom_dock_collapsed"):
                    lf.ui.set_bottom_dock_collapsed(True)
        except Exception as error:
            self.error = lf.ui.tr("capture.err_timeline_dock").format(error=error)

    def show_timeline(self) -> None:
        self.timeline_visible = True
        if self.timeline_mode == "match" and self.slam_phase == "done":
            self.set_timeline_mode("range")
        self._sync_timeline_dock(force=True)
        self.touch()

    def toggle_timeline(self) -> None:
        now = time.monotonic()
        if now - self._last_toggle < 0.2:
            return
        self._last_toggle = now
        self.timeline_visible = not self.timeline_is_visible()
        if self.timeline_visible and self.timeline_mode == "match" and self.slam_phase == "done":
            self.set_timeline_mode("range")
        self._sync_timeline_dock(force=True)
        self.touch()

    def fit_chip(self) -> tuple[str, str]:
        label, _val, text, _high = resolve_fit_metric(self.snap)
        return (label, text)

    # ------------------------------------------------------------------ Stage 5: Regular Trainer Handoff
    def _configure_training_params_for_handoff(self, has_masks: bool | None) -> None:
        self.camera.mode = "idle"
        settings = lf.get_render_settings()
        if settings is not None:
            settings.point_cloud_mode = False
        params = lf.optimization_params()
        if params and params.has_params():
            is_lidar = bool(
                self.source_kind in ("lidar_rig_mcap", "tersus_mcap")
                or float((self.snap or {}).get("lidar_rmse_m", 0.0) or 0.0) > 0.0
                or int((self.report or {}).get("lidar_scans", 0) or 0) > 0
                or (getattr(self, "info", None) or {}).get("has_lidar", False)
            )
            if hasattr(params, "apply_training_profile"):
                if is_lidar:
                    params.apply_training_profile("lidar")
                elif getattr(params, "training_profile", "sfm") == "lidar":
                    params.apply_training_profile("sfm")
            if has_masks is not None:
                params.mask_mode = lf.MaskMode.IGNORE if has_masks else lf.MaskMode.NONE
            params.gut = False
            params.undistort = False
            params.pose_opt = True
            solid_bg = getattr(getattr(lf, "BackgroundMode", None), "SOLID_COLOR", None)
            if solid_bg is not None and getattr(params, "bg_mode", None) is None:
                params.bg_mode = solid_bg

    @staticmethod
    def _configure_lens_params_for_handoff() -> None:
        """Train the loaded cameras through native FastGS when it renders their lenses as they are."""
        params = lf.optimization_params()
        scene = lf.get_scene()
        if not params or not params.has_params() or scene is None:
            return
        params.undistort = (
            bool(scene.get_active_cameras())
            and scene.has_active_distorted_cameras()
            and scene.can_undistort_active_cameras()
        )

    def _prompt_existing_export_destination(
        self,
        requested: Path,
        *,
        on_overwrite,
        on_suffixed,
        scene_generation: int | None = None,
    ) -> bool:
        confirm = getattr(getattr(lf, "ui", None), "confirm_dialog", None)
        if not os.path.lexists(requested) or not callable(confirm):
            return False
        next_target = self._next_available_path(requested)
        session = self.session
        tr = lf.ui.tr
        overwrite_label = tr("export.overwrite")
        new_folder_label = tr("capture.export_use_folder").format(name=next_target.name)

        def on_confirm(button):
            if (self.loading or self.slam_phase != "done"
                    or self.handoff_phase not in ("ready", "error")
                    or self.session is not session
                    or (scene_generation is not None and lf.slam._scene_epoch() != scene_generation)):
                return
            if button == overwrite_label:
                on_overwrite()
            elif button == new_folder_label:
                on_suffixed(next_target)

        confirm(
            tr("capture.stage_dataset_export"),
            tr("capture.export_destination_exists").format(path=requested, name=next_target.name),
            [overwrite_label, new_folder_label, tr("common.cancel")],
            on_confirm,
        )
        return True

    def _choose_dataset_destination(self) -> Path | None:
        parent = lf.ui.open_folder_dialog()
        if parent:
            _, name = _capture_dataset_location(self.capture_path)
            return Path(parent) / name
        return None

    def export_dataset(self) -> None:
        if self.loading or self.slam_phase != "done" or self.handoff_phase not in ("ready", "error"):
            return
        target = self._choose_dataset_destination()
        if target is None:
            return
        frame_sel = self.frame_selection_dict()

        def start(destination=target, *, exact_path: bool = False, overwrite: bool = False) -> None:
            self.error = ""
            self.exported_dataset_dir = ""
            self._start_colmap_export(
                destination, frame_sel,
                binary=self.dataset_export_format == "bin", undistort=self.dataset_export_undistort,
                export_only=True, exact_path=exact_path, overwrite=overwrite,
                output_transform=self._dataset_output_transform(),
            )

        if self._prompt_existing_export_destination(
            target,
            on_overwrite=lambda: start(exact_path=True, overwrite=True),
            on_suffixed=lambda path: start(path, exact_path=True),
        ):
            return
        start(exact_path=False, overwrite=False)

    def _protected_source_paths(self) -> list[str]:
        paths: list[str] = []
        seen: set[str] = set()

        def _add(value) -> None:
            if not value:
                return
            s = str(value)
            key = os.path.normcase(s)
            if key not in seen:
                seen.add(key)
                paths.append(s)

        for attr in ("capture_path", "calibration_path"):
            _add(getattr(self, attr, ""))
        for attr in ("video_paths", "dropped_mask_paths"):
            for value in getattr(self, attr, ()) or ():
                _add(value)
        for value in (getattr(self, "all_static_mask_paths", lambda: ())() or ()):
            _add(value)
        for bucket in (getattr(self, "dropped_mask_dirs", None) or {}).values():
            for value in bucket:
                _add(value)
        for files, dirs in (getattr(self, "_stashed_video_masks", None) or {}).values():
            for value in files:
                _add(value)
            for value in dirs:
                _add(value)
        return paths

    @staticmethod
    def _validate_destination(session, path: Path, extra_sources: list[str]) -> None:
        if extra_sources:
            session._validate_dataset_destination(str(path), extra_sources)
        else:
            session._validate_dataset_destination(str(path))

    @staticmethod
    def _export_colmap_dataset(
        session, requested: Path, frame_sel, *, binary: bool, undistort: bool, cancel: Event | None = None,
        allow_work_root: bool = False, exact_path: bool = False, overwrite: bool = False, progress=None,
        extra_sources: list[str] | None = None, output_transform=None,
    ) -> str:
        sources = list(extra_sources or ())

        def write(staging):
            kwargs = {"progress": progress} if progress is not None else {}
            if output_transform is not None:
                kwargs["output_transform"] = output_transform
            try:
                _call_with_optional_cancel(
                    session.export_colmap, str(staging), 4_000_000, frame_sel,
                    binary=binary, undistort=undistort, cancel=cancel, **kwargs,
                )
            except Exception as exc:
                if _is_cancelled_error(exc) or (cancel is not None and cancel.is_set()):
                    raise CancelledError()
                raise

        return SlamHandoffMixin._stage_dataset(
            requested, write, cancel=cancel, allow_work_root=allow_work_root,
            exact_path=exact_path, overwrite=overwrite, progress=progress,
            validate=lambda target: SlamHandoffMixin._validate_destination(session, target, sources),
        )

    @staticmethod
    def _prepare_dataset(
        requested: Path, write, *, cancel: Event | None = None, allow_work_root: bool = False,
        exact_path: bool = False, overwrite: bool = False, validate=None,
    ):
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        def reserve(target):
            # Pin the physical parent, but keep the final component so the
            # native validator can reject a linked destination root.
            target = target.parent.resolve() / target.name
            if validate is not None:
                validate(target)
            if overwrite:
                if target.exists() and not target.is_dir():
                    raise FileExistsError(f"Output path exists and is not a directory: {target}")
            elif exact_path and os.path.lexists(target):
                raise FileExistsError(f"Output folder already exists: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            return target, TemporaryDirectory(prefix=".lfs-colmap-", dir=target.parent, ignore_cleanup_errors=True)

        try:
            requested, temp = reserve(requested)
        except OSError as error:
            if not allow_work_root or not (isinstance(error, PermissionError) or error.errno == errno.EROFS):
                raise
            requested, temp = reserve(Path(_work_root()) / "exports" / requested.name)
        try:
            prepared = write(Path(temp.name))
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            return requested, temp, prepared
        except BaseException:
            temp.cleanup()
            raise

    @staticmethod
    def _stage_dataset(
        requested: Path, write, *, cancel: Event | None = None, allow_work_root: bool = False,
        exact_path: bool = False, overwrite: bool = False, progress=None, validate=None,
    ) -> str:
        requested, temp, _ = SlamHandoffMixin._prepare_dataset(
            requested, write, cancel=cancel, allow_work_root=allow_work_root,
            exact_path=exact_path, overwrite=overwrite, validate=validate,
        )
        with temp as staging:
            destination, backup = SlamHandoffMixin._publish_dataset(
                Path(staging), requested, cancel=cancel, exact_path=exact_path,
                overwrite=overwrite, progress=progress, validate=validate,
            )
        if backup is not None:
            SlamHandoffMixin._clean_export_backup(backup)
        return destination

    @staticmethod
    def _clean_export_backup(backup: Path) -> None:
        try:
            shutil.rmtree(backup)
        except OSError as error:
            log = getattr(lf, "log", None)
            if log is not None:
                log.warn(f"Could not remove Capture export backup '{backup}': {error}")

    @staticmethod
    def _publish_dataset(
        staging: Path, requested: Path, *, cancel: Event | None = None,
        exact_path: bool = False, overwrite: bool = False, progress=None, validate=None,
        authorize=None,
    ) -> tuple[str, Path | None]:
        if progress is not None:
            progress(5, 0, 0)
        if validate is not None:
            validate(requested)
        if authorize is not None:
            authorize()
        if cancel is not None:
            if hasattr(cancel, "begin_commit"):
                if not cancel.begin_commit():
                    raise CancelledError()
            elif cancel.is_set():
                raise CancelledError()
        if overwrite and requested.exists():
            if not requested.is_dir():
                raise FileExistsError(f"Output path exists and is not a directory: {requested}")
            backup = Path(mkdtemp(prefix=".lfs-colmap-old-", dir=requested.parent))
            replaced: list[str] = []
            moved_new: list[str] = []
            try:
                # Preserve the old dataset entries so a failed sequence of renames can be rolled back.
                for name in ("sparse", "images", "masks", "camera_masks"):
                    existing_entry = requested / name
                    if os.path.lexists(existing_entry):
                        existing_entry.rename(backup / name)
                        replaced.append(name)
                for entry in sorted(staging.iterdir(), key=lambda entry: entry.name == "sparse"):
                    dest = requested / entry.name
                    if os.path.lexists(dest):
                        dest.rename(backup / entry.name)
                        replaced.append(entry.name)
                    entry.rename(dest)
                    moved_new.append(entry.name)
            except OSError:
                restore_error: OSError | None = None
                for name in reversed(moved_new):
                    try:
                        (requested / name).rename(staging / name)
                    except OSError as err:
                        if restore_error is None:
                            restore_error = err
                for name in replaced:
                    try:
                        (backup / name).rename(requested / name)
                    except OSError as err:
                        if restore_error is None:
                            restore_error = err
                if restore_error is not None:
                    raise OSError(lf.ui.tr("capture.export_restore_failed").format(path=backup)) from restore_error
                SlamHandoffMixin._clean_export_backup(backup)
                raise
            if cancel is not None and hasattr(cancel, "mark_committed"):
                cancel.mark_committed()
            return str(requested), backup
        for index in count(1):
            target = requested if index == 1 else requested.with_name(f"{requested.name}_{index}")
            if index != 1:
                if validate is not None:
                    validate(target)
                if authorize is not None:
                    authorize()
            try:
                target.mkdir()
            except FileExistsError:
                if exact_path or overwrite:
                    raise
                continue
            try:
                # Expose the sparse model only after all of its assets are present.
                for entry in sorted(staging.iterdir(), key=lambda entry: entry.name == "sparse"):
                    entry.rename(target / entry.name)
            except OSError:
                shutil.rmtree(target, ignore_errors=True)
                raise
            if cancel is not None and hasattr(cancel, "mark_committed"):
                cancel.mark_committed()
            return str(target), None

    def _dataset_output_transform(self):
        # Snapshot on the GUI thread before submitting any background export.
        return self.publisher.dataset_output_transform() if self.publisher is not None else None

    def _start_colmap_export(
        self, target: Path, frame_sel, *, binary: bool, undistort: bool, export_only: bool = False,
        allow_work_root: bool = False, exact_path: bool = False, overwrite: bool = False,
        output_transform, max_points: int = 0,
    ) -> None:
        cancel = _HandoffCancel()
        progress_state = [None]
        session = self.session
        extra_sources = self._protected_source_paths()
        report = _handoff_progress_reporter(cancel, progress_state)

        if export_only:
            future = self.pool.submit(
                self._export_colmap_dataset, session, target, frame_sel,
                binary=binary, undistort=undistort, cancel=cancel,
                allow_work_root=allow_work_root, exact_path=exact_path, overwrite=overwrite,
                progress=report, extra_sources=extra_sources, output_transform=output_transform,
            )
        else:
            max_points = max_points or 4_000_000

            def prepare_training_export():
                def write(staging):
                    kwargs = {"progress": report} if report is not None else {}
                    if output_transform is not None:
                        kwargs["output_transform"] = output_transform
                    export_with_masks = getattr(session, "_export_colmap_with_masks", None)
                    try:
                        if callable(export_with_masks):
                            _out_path, raw_masks = _call_with_optional_cancel(
                                export_with_masks,
                                str(staging), max_points, frame_sel, binary=binary, undistort=undistort,
                                cancel=cancel, **kwargs,
                            )
                            rel_masks: list[tuple[str, str]] = []
                            for item in raw_masks or ():
                                cam_sel = str(item.get("camera", "") or "")
                                mask_file = str(item.get("file", "") or "")
                                if not mask_file:
                                    continue
                                try:
                                    rel_file = os.path.relpath(mask_file, str(staging))
                                except ValueError:
                                    rel_file = mask_file
                                rel_masks.append((cam_sel, rel_file))
                            return rel_masks
                        _call_with_optional_cancel(
                            session.export_colmap, str(staging), max_points, frame_sel,
                            binary=binary, undistort=undistort, cancel=cancel, **kwargs,
                        )
                        return []
                    except Exception as exc:
                        if _is_cancelled_error(exc) or cancel.is_set():
                            raise CancelledError()
                        raise

                destination, temp, rel_camera_masks = self._prepare_dataset(
                    target, write, cancel=cancel, allow_work_root=allow_work_root,
                    exact_path=exact_path, overwrite=overwrite,
                    validate=lambda path: self._validate_destination(session, path, extra_sources),
                )
                return destination, temp, exact_path, overwrite, extra_sources, rel_camera_masks

            future = self.pool.submit(prepare_training_export)
        self.dataset_export_cancel = cancel
        self.dataset_export_progress = progress_state
        self._shown_export_progress = None
        self._export_phase_timing = None
        self._export_has_undistort = bool(undistort)
        self.dataset_export_only = export_only
        self.handoff_phase = "exporting"
        self.status[5] = "running"
        self.handoff_t = time.monotonic()
        self.export_future = future
        self.export_future.add_done_callback(lambda _f: lf.ui.request_redraw())
        self.touch()

    @staticmethod
    def _run_prepare_handoff(prepare, frame_sel, scene_generation, progress=None, output_transform=None,
                             cancel=None, *, staging_dir="", max_points=0):
        kwargs = {}
        if staging_dir:
            kwargs["staging_dir"] = staging_dir
        if max_points:
            kwargs["max_points"] = max_points
        if output_transform is not None:
            kwargs["output_transform"] = output_transform
        if staging_dir or output_transform is not None or (progress is not None and _supports_kwarg(prepare, "progress")):
            kwargs["progress"] = progress
        return _call_with_optional_cancel(prepare, frame_sel, scene_generation, cancel=cancel, **kwargs)

    @staticmethod
    def _next_available_path(requested: Path) -> Path:
        for index in count(2):
            candidate = requested.with_name(f"{requested.name}_{index}")
            if not os.path.lexists(candidate):
                return candidate

    def train(self, output_dir: str | None = None, *, overwrite: bool = False, choose_destination: bool = False) -> None:
        if self.loading or self.slam_phase != "done" or self.handoff_phase not in ("ready", "error"):
            return
        session = self.session
        scene_generation = lf.slam._scene_epoch()
        picked_destination = choose_destination and not (output_dir or self._cli_output_path)
        if picked_destination:
            target = self._choose_dataset_destination()
            if (target is None or self.session is not session or lf.slam._scene_epoch() != scene_generation
                    or self.loading or self.slam_phase != "done" or self.handoff_phase not in ("ready", "error")):
                return
            output_dir = str(target)

        prepare = getattr(session, "_prepare_handoff", None)
        requested = Path(output_dir or self._cli_output_path) if output_dir or self._cli_output_path else None
        # Dataset export options apply to a requested output, including the
        # destination selected by the Prepare for Training button. A transient
        # handoff keeps the native cameras and does not create an export.
        binary = requested is None or self.dataset_export_format == "bin"
        undistort = requested is not None and self.dataset_export_undistort
        use_memory = (
            callable(prepare)
            and binary
            and not undistort
            and (picked_destination or requested is None)
        )
        frame_sel = self.frame_selection_dict() if hasattr(self, "frame_selection_dict") else None

        budget = str(self.training_seed_budget)
        max_points = 0
        if self.snap.get("has_visual_depth_seed") and budget in ("360000", "750000", "1500000", "4000000"):
            max_points = int(budget)

        def launch(destination=requested, *, do_overwrite=overwrite) -> None:
            self.sam.close()
            self.error = ""
            self.exported_dataset_dir = ""
            self._handoff_scene_generation = scene_generation
            self._handoff_session = session
            self._handoff_save_exported_dir = bool(destination is not None)
            self._handoff_load_epoch = None
            self._handoff_load_target = None
            self._handoff_had_scene_cameras = False
            if use_memory:
                self._start_memory_handoff(
                    session, prepare, frame_sel, scene_generation, target=destination, overwrite=do_overwrite,
                    max_points=max_points,
                )
            else:
                self._export_for_training(destination, frame_sel, overwrite=do_overwrite,
                                          output_transform=self._dataset_output_transform(),
                                          binary=binary, undistort=undistort, max_points=max_points)

        if requested is not None and not overwrite and (picked_destination or not output_dir):
            if self._prompt_existing_export_destination(
                requested,
                on_overwrite=lambda: launch(do_overwrite=True),
                on_suffixed=launch,
                scene_generation=scene_generation,
            ):
                return
        launch()

    def _start_memory_handoff(
        self, session, prepare, frame_sel, scene_generation, *, target: Path | None, overwrite: bool, max_points: int = 0,
    ) -> None:
        progress_state = [None]
        cancel = _HandoffCancel()
        output_transform = self._dataset_output_transform()
        report = _handoff_progress_reporter(cancel, progress_state)

        def run():
            if cancel.is_set():
                raise CancelledError()
            if target is None:
                try:
                    apply_dataset = self._run_prepare_handoff(
                        prepare, frame_sel, scene_generation, report, output_transform, cancel=cancel, max_points=max_points,
                    )
                except Exception as exc:
                    if _is_cancelled_error(exc) or cancel.is_set():
                        raise CancelledError()
                    raise
                if cancel.is_set():
                    raise CancelledError()
                return apply_dataset, None
            extra_sources = self._protected_source_paths()

            def write_persistent(staging):
                try:
                    return self._run_prepare_handoff(
                        prepare, frame_sel, scene_generation, report, output_transform, cancel=cancel,
                        staging_dir=str(staging), max_points=max_points,
                    )
                except Exception as exc:
                    if _is_cancelled_error(exc) or cancel.is_set():
                        raise CancelledError()
                    raise

            destination, temp, apply_dataset = self._prepare_dataset(
                target,
                write_persistent,
                cancel=cancel, exact_path=True, overwrite=overwrite,
                validate=lambda path: self._validate_destination(session, path, extra_sources),
            )
            return apply_dataset, (destination, temp, overwrite, extra_sources)

        self._handoff_frame_selection = frame_sel
        self._handoff_max_points = max_points
        self._handoff_output_transform = output_transform
        self._handoff_destination = target
        self.dataset_export_progress = progress_state
        self.dataset_export_cancel = cancel
        self._shown_export_progress = None
        self._export_phase_timing = None
        self._export_has_undistort = False
        self.dataset_export_only = False
        self.handoff_future = self.pool.submit(run)
        self.handoff_future.add_done_callback(lambda _f: lf.ui.request_redraw())
        self.handoff_phase = "loading"
        self.status[5] = "running"
        self.touch()

    def _export_for_training(
        self, output_dir, frame_sel, *, exact_path: bool | None = None, overwrite: bool = False,
        output_transform, binary: bool, undistort: bool, max_points: int,
    ) -> None:
        explicit_export = bool(output_dir or self._cli_output_path)
        override = os.environ.get("LFS_CAPTURE_EXPORT_DIR", "").strip()
        if explicit_export:
            target = Path(output_dir or self._cli_output_path)
        else:
            parent, name = _capture_dataset_location(self.capture_path)
            target = (Path(override) if override else parent) / name
        self._start_colmap_export(
            target, frame_sel, binary=binary, undistort=undistort,
            max_points=max_points, allow_work_root=not explicit_export and not override,
            exact_path=explicit_export if exact_path is None else exact_path,
            overwrite=overwrite,
            output_transform=output_transform,
        )

    def open_training_tab(self) -> None:
        try:
            lf.ui.set_main_panel_active_tab("lfs.training")
        except Exception:
            pass

    def can_cancel_handoff(self) -> bool:
        if self.handoff_phase not in ("exporting", "loading"):
            return False
        future = self.handoff_future if self.handoff_phase == "loading" else self.export_future
        if future is None or future.done():
            return False
        cancel = getattr(self, "dataset_export_cancel", None)
        if cancel is not None and hasattr(cancel, "is_committed") and cancel.is_committed():
            return False
        return True

    def cancel_handoff(self) -> None:
        if not self.can_cancel_handoff():
            return
        cancel = self.dataset_export_cancel
        if cancel is not None:
            if hasattr(cancel, "request_cancel"):
                if not cancel.request_cancel():
                    self.touch()
                    return
            else:
                cancel.set()
        self.error = ""
        self.handoff_phase = "cancelling"
        self.status[5] = "running"
        future = self.handoff_future if self.handoff_future is not None else self.export_future
        if future is not None and future.cancel():
            self._finish_handoff_cancel()
            return
        self.touch()

    @staticmethod
    def _dispose_apply_dataset(apply_dataset) -> None:
        if apply_dataset is None:
            return
        if type(apply_dataset).__module__ == "nanobind":
            try:
                apply_dataset(discard=True)
            except Exception:
                pass
            return
        try:
            sig = inspect.signature(apply_dataset)
        except (TypeError, ValueError):
            return
        param = sig.parameters.get("discard")
        if param is not None and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            try:
                apply_dataset(discard=True)
            except Exception:
                pass

    def _finish_handoff_cancel(self) -> None:
        self.handoff_future = None
        self.export_future = None
        self.dataset_export_cancel = None
        self.dataset_export_only = False
        self.dataset_export_progress = self._shown_export_progress = None
        self._export_phase_timing = None
        self._export_has_undistort = False
        self._handoff_frame_selection = None
        self._handoff_max_points = 0
        self._handoff_output_transform = None
        self._handoff_destination = None
        self._handoff_scene_generation = None
        self._handoff_session = None
        self._handoff_save_exported_dir = False
        self._handoff_load_epoch = None
        self._handoff_load_target = None
        self._handoff_had_scene_cameras = False
        self._handoff_exported_camera_masks = []
        self.handoff_phase = self.status[5] = "ready"
        self.touch()

    def _handoff_scene_stale(self) -> bool:
        session_changed = self._handoff_session is not None and self.session is not self._handoff_session
        if getattr(self, "_handoff_load_target", None) is not None:
            return session_changed
        return (self._handoff_scene_generation is not None
                and (lf.slam._scene_epoch() != self._handoff_scene_generation or session_changed))

    def _cancel_pending_handoff(self) -> None:
        future = getattr(self, "handoff_future", None)
        if future is not None:
            self.handoff_future = None
            if not future.cancel():
                future.add_done_callback(self._discard_prepared_handoff)
        export_future = getattr(self, "export_future", None)
        if export_future is not None:
            self.export_future = None
            if not export_future.cancel() and not getattr(self, "dataset_export_only", False):
                export_future.add_done_callback(self._discard_prepared_export)

    def _discard_prepared_handoff(self, future) -> None:
        if future.cancelled() or future.exception() is not None:
            return
        apply_dataset, publication = future.result()
        if apply_dataset is not None:
            self._schedule_handoff_cleanup(self._dispose_apply_dataset, apply_dataset)
        if publication is not None:
            self._schedule_handoff_cleanup(publication[1].cleanup)

    def _discard_prepared_export(self, future) -> None:
        if future.cancelled() or future.exception() is not None:
            return
        result = future.result()
        if isinstance(result, tuple) and len(result) >= 2 and hasattr(result[1], "cleanup"):
            self._schedule_handoff_cleanup(result[1].cleanup)

    def _schedule_handoff_cleanup(self, cleanup, *args):
        submit = getattr(getattr(self, "pool", None), "submit", None)
        if callable(submit):
            try:
                return submit(cleanup, *args)
            except RuntimeError:
                pass  # Executor shutdown.
        cleanup(*args)
        return None

    def _discard_stale_handoff(self) -> None:
        if self.dataset_export_cancel is not None:
            self.dataset_export_cancel.set()
            self.dataset_export_cancel = None
        self._cancel_pending_handoff()
        self._finish_handoff_cancel()

    def _poll_handoff(self) -> None:
        if self.handoff_phase == "cancelling":
            hfut = getattr(self, "handoff_future", None)
            efut = getattr(self, "export_future", None)
            if (hfut is not None and not hfut.done()) or (efut is not None and not efut.done()):
                return
            if hfut is not None:
                self._discard_prepared_handoff(hfut)
            if efut is not None and not getattr(self, "dataset_export_only", False):
                self._discard_prepared_export(efut)
            self._finish_handoff_cancel()
            return
        if self._handoff_scene_stale():
            self._discard_stale_handoff()
            return
        if self.dataset_export_progress is not None:
            now = time.monotonic()
            current_progress = self.dataset_export_progress[0]
            shown = self._shown_export_progress
            elapsed = now - float(getattr(self, "_export_ui_tick", 0.0) or 0.0)
            changed = current_progress != shown
            immediate = (
                shown is None or current_progress is None or current_progress[0] != shown[0]
                or current_progress[1] == current_progress[2]
            )
            if changed and (immediate or elapsed >= 0.125):
                prev_timing = getattr(self, "_export_phase_timing", None)
                if current_progress is not None:
                    cur_phase, cur_done, _cur_total = current_progress
                    if prev_timing is None or prev_timing[0] != cur_phase:
                        self._export_phase_timing = (cur_phase, now, cur_done)
                else:
                    self._export_phase_timing = None
                self._shown_export_progress = current_progress
                self._export_ui_tick = now
                self.touch()
            elif elapsed >= 1.0:
                self._export_ui_tick = now
                self.touch()
        if self.handoff_future is not None:
            if not self.handoff_future.done():
                return
            future, self.handoff_future = self.handoff_future, None
            frame_sel, self._handoff_frame_selection = self._handoff_frame_selection, None
            max_points, self._handoff_max_points = self._handoff_max_points, 0
            output_transform, self._handoff_output_transform = self._handoff_output_transform, None
            persistent = self._handoff_destination is not None
            self._handoff_destination = None
            cancel = self.dataset_export_cancel
            self.dataset_export_cancel = None
            self.dataset_export_progress = self._shown_export_progress = None
            self._export_phase_timing = None
            saved_path = None
            apply_dataset = None
            try:
                apply_dataset, publication = future.result()
                if cancel is not None and cancel.is_set() and not (
                    hasattr(cancel, "is_committed") and cancel.is_committed()
                ):
                    if publication is not None:
                        self._schedule_handoff_cleanup(publication[1].cleanup)
                    raise CancelledError()
                if publication is not None:
                    destination, temp, overwrite, extra_sources = publication

                    def authorize_publication():
                        if self._handoff_scene_stale() or (cancel is not None and cancel.is_set()):
                            raise CancelledError()

                    try:
                        authorize_publication()
                        saved_path, backup = self._publish_dataset(
                            Path(temp.name), destination, cancel=cancel, exact_path=True, overwrite=overwrite,
                            validate=lambda path: self._validate_destination(self.session, path, extra_sources),
                            authorize=authorize_publication,
                        )
                    finally:
                        self._schedule_handoff_cleanup(temp.cleanup)
                    self.exported_dataset_dir = saved_path
                    if backup is not None:
                        self._schedule_handoff_cleanup(self._clean_export_backup, backup)
                if saved_path is None and cancel is not None and cancel.is_set():
                    raise CancelledError()
                self._configure_training_params_for_handoff(has_masks=None)
                apply_fn, apply_dataset = apply_dataset, None
                result = apply_fn(saved_path) if saved_path is not None else apply_fn()
                if saved_path is not None and result is None:
                    raise CancelledError()
            except Exception as exc:
                if apply_dataset is not None:
                    self._schedule_handoff_cleanup(self._dispose_apply_dataset, apply_dataset)
                if _is_cancelled_error(exc):
                    self._discard_stale_handoff()
                    if saved_path is not None:
                        self.exported_dataset_dir = saved_path
                    return
                # Invalid placement is rejected during native preparation. A disk
                # retry cannot repair it, but a failure during scene apply may still
                # be recoverable through the existing fallback.
                invalid_placement = (output_transform is not None and isinstance(exc, ValueError)
                                     and future.exception() is exc)
                if persistent or invalid_placement:
                    self.dataset_export_only = False
                    self._handoff_scene_generation = None
                    self._handoff_session = None
                    self.handoff_phase = self.status[5] = "error"
                    if saved_path is not None:
                        self.error = lf.ui.tr("capture.dataset_saved_training_failed").format(path=saved_path, error=exc)
                    else:
                        self.error = lf.ui.tr("capture.err_export_failed").format(error=exc)
                    self.touch()
                    return
                log = getattr(lf, "log", None)
                if log is not None:
                    log.info(f"Capture: in-memory SLAM handoff unavailable ({exc}); falling back to disk COLMAP export")
                # A failed scene apply may have cleared the old scene itself.
                self._handoff_scene_generation = lf.slam._scene_epoch()
                self._export_for_training(None, frame_sel, output_transform=output_transform,
                                          binary=True, undistort=False, max_points=max_points)
                return
            if result is None:
                self._discard_stale_handoff()
                return
            self._handoff_scene_generation = None
            self._handoff_session = None
            self._handoff_save_exported_dir = False
            self._handoff_load_epoch = None
            self._handoff_load_target = None
            self._handoff_had_scene_cameras = False
            self._handoff_exported_camera_masks = []
            self.dataset_dir = str(result["staging_root"])
            self.handoff_counts["masks"] = int(result["masks"])
            self.handoff_counts["in_memory"] = True
            self.handoff_counts["points"] = int(result.get("points", 0))
            has_masks = int(result["masks"]) > 0 or bool(result.get("camera_masks"))
            opt_fn = getattr(lf, "optimization_params", None)
            params = opt_fn() if callable(opt_fn) else None
            mask_mode_enum = getattr(lf, "MaskMode", None)
            if params and params.has_params() and mask_mode_enum is not None:
                if has_masks and params.mask_mode == mask_mode_enum.NONE:
                    params.mask_mode = mask_mode_enum.IGNORE
                elif not has_masks and params.mask_mode != mask_mode_enum.NONE:
                    params.mask_mode = mask_mode_enum.NONE
            self.timeline_visible = False
            self._sync_timeline_dock(force=True)
            self.handoff_t = time.monotonic()
            self.touch()
            return
        if self.handoff_phase == "exporting" and self.export_future is not None and self.export_future.done():
            fut, self.export_future = self.export_future, None
            cancel = self.dataset_export_cancel
            self.dataset_export_cancel = None
            self.dataset_export_progress = self._shown_export_progress = None
            saved_path = None
            try:
                raw_result = fut.result()
                if self.dataset_export_only:
                    self.dataset_export_only = False
                    self.exported_dataset_dir = str(raw_result)
                    self.handoff_phase = "ready"
                    self.status[5] = "done"
                    self.touch()
                    return
                if len(raw_result) >= 6:
                    destination, temp, exact_path, overwrite, extra_sources, rel_camera_masks = raw_result
                else:
                    destination, temp, exact_path, overwrite, extra_sources = raw_result
                    rel_camera_masks = []

                def authorize_export():
                    if self._handoff_scene_stale() or (cancel is not None and cancel.is_set()):
                        raise CancelledError()

                try:
                    authorize_export()
                    saved_path, backup = self._publish_dataset(
                        Path(temp.name), destination, cancel=cancel, exact_path=exact_path, overwrite=overwrite,
                        validate=lambda path: self._validate_destination(self.session, path, extra_sources),
                        authorize=authorize_export,
                    )
                finally:
                    self._schedule_handoff_cleanup(temp.cleanup)
                if backup is not None:
                    self._schedule_handoff_cleanup(self._clean_export_backup, backup)
                self._handoff_scene_generation = None
                self.dataset_dir = saved_path
                if getattr(self, "_handoff_save_exported_dir", False):
                    self.exported_dataset_dir = saved_path
                self._handoff_save_exported_dir = False
                resolved_camera_masks: list[dict[str, str]] = []
                for cam_sel, rel_file in rel_camera_masks:
                    abs_mask = rel_file if os.path.isabs(rel_file) else os.path.join(saved_path, rel_file)
                    if os.path.isfile(abs_mask):
                        resolved_camera_masks.append({"camera": cam_sel, "file": abs_mask})
                self._handoff_exported_camera_masks = resolved_camera_masks
                masks_dir = os.path.join(self.dataset_dir, "masks")
                has_masks = (os.path.isdir(masks_dir) and any(os.scandir(masks_dir))) or bool(resolved_camera_masks)
                self._configure_training_params_for_handoff(has_masks=has_masks)
                self.handoff_counts["masks"] = len(os.listdir(masks_dir)) if has_masks else 0
                self.handoff_counts["in_memory"] = False
                self.handoff_counts.pop("points", None)
                self.timeline_visible = False
                self._sync_timeline_dock(force=True)
                self._handoff_load_target = os.path.normcase(os.path.abspath(self.dataset_dir))
                self._handoff_load_epoch = lf.slam._scene_epoch()
                self._handoff_had_scene_cameras = bool(self._scene_camera_names())
                lf.load_file(
                    self.dataset_dir,
                    is_dataset=True,
                    min_track_length=0,
                    discard_changes=True,
                    preserve_view=True,
                )
                self.handoff_phase = "loading"
                self.handoff_t = time.monotonic()
                self.touch()
            except Exception as error:
                if _is_cancelled_error(error):
                    self._discard_stale_handoff()
                    if saved_path is not None:
                        self.exported_dataset_dir = saved_path
                    return
                self.dataset_export_only = False
                self._handoff_scene_generation = None
                self._handoff_session = None
                self._handoff_save_exported_dir = False
                self._handoff_load_epoch = None
                self._handoff_load_target = None
                self._handoff_had_scene_cameras = False
                self.handoff_phase = "error"
                self.status[5] = "error"
                if saved_path is not None:
                    self.exported_dataset_dir = saved_path
                    self.error = lf.ui.tr("capture.dataset_saved_training_failed").format(path=saved_path, error=error)
                else:
                    self.error = lf.ui.tr("capture.err_export_failed").format(error=error)
                self.touch()
                return
        elif self.handoff_phase == "loading":
            names = self._scene_camera_names()
            load_target = getattr(self, "_handoff_load_target", None)
            load_epoch = getattr(self, "_handoff_load_epoch", None)
            had_cams = bool(getattr(self, "_handoff_had_scene_cameras", False))
            epoch_changed = load_epoch is None or lf.slam._scene_epoch() != load_epoch
            dataset_matches = True
            if load_target is not None:
                dp_fn = getattr(lf, "dataset_params", None)
                dp = dp_fn() if callable(dp_fn) else None
                loaded_path = ""
                if dp is not None and getattr(dp, "has_params", lambda: False)():
                    loaded_path = str(getattr(dp, "data_path", "") or "")
                if loaded_path:
                    if os.path.normcase(os.path.abspath(loaded_path)) != load_target:
                        if epoch_changed:
                            self._discard_stale_handoff()
                            return
                        dataset_matches = False
            ready = bool(names) and (not had_cams or epoch_changed) and dataset_matches
            if ready:
                self._handoff_session = None
                self._handoff_load_epoch = None
                self._handoff_load_target = None
                self._handoff_had_scene_cameras = False
                self._finish_camera_loading(names)
            elif time.monotonic() - self.handoff_t > 20.0:
                self._handoff_session = None
                self._handoff_load_epoch = None
                self._handoff_load_target = None
                self._handoff_had_scene_cameras = False
                if load_target is not None:
                    self.handoff_phase = "error"
                    self.status[5] = "error"
                    self.error = lf.ui.tr("capture.dataset_saved_training_failed").format(
                        path=self.dataset_dir,
                        error=lf.ui.tr("training_panel.no_dataset_loaded"),
                    )
                    self.touch()
                else:
                    self._finish_camera_loading(names)
        elif self.handoff_phase in ("settling", "handed_off"):
            self._settle_view()

    @staticmethod
    def _scene_camera_names() -> list[str]:
        getter = getattr(lf, "get_scene", None)
        scene = getter() if callable(getter) else None
        if scene is None:
            return []
        names = []
        try:
            for node in scene.get_nodes():
                if str(getattr(node, "type", "")).endswith("CAMERA"):
                    names.append(node.name)
        except Exception:
            return []
        return names

    def _finish_camera_loading(self, names: list[str]) -> None:
        # SLAM and dataset selection already determine which cameras are exported.
        # The rig filename pair index identifies an emitted SLAM pair, not a source frame.
        exported_masks = list(getattr(self, "_handoff_exported_camera_masks", ()) or ())
        self._handoff_exported_camera_masks = []
        if exported_masks:
            dp_fn = getattr(lf, "dataset_params", None)
            dp = dp_fn() if callable(dp_fn) else None
            setter = getattr(dp, "set_camera_masks", None) if dp is not None else None
            if callable(setter) and getattr(dp, "has_params", lambda: False)():
                try:
                    setter(exported_masks)
                except Exception as exc:
                    log = getattr(lf, "log", None)
                    if log is not None:
                        log.warn(f"Capture: could not attach exported camera masks: {exc}")
        self.handoff_counts["cameras"] = len(names)
        self.handoff_counts["disabled"] = 0
        self._release_slam_handoff_resources()
        self.handoff_phase = "settling"
        self.settle = {"t0": time.monotonic(), "framed_at": None, "rechecked": False}
        _request_overlay_sync()
        self.touch()

    def _release_slam_handoff_resources(self) -> None:
        """Retire resident SLAM GPU/host caches once the training scene owns the dataset."""
        pub = getattr(self, "publisher", None)
        release_pub = getattr(pub, "release_gpu_resources", None)
        if callable(release_pub):
            try:
                release_pub()
            except Exception:
                pass
        snap = getattr(self, "snap", None)
        if isinstance(snap, dict):
            for key in ("preview", "preview_right", "preview_ref", "preview_ref_right"):
                if snap.get(key) is not None:
                    snap[key] = None
        # The bound method keeps this session alive even if a new capture starts.
        self._handoff_release_future = None
        release_sess = getattr(getattr(self, "session", None), "release_finished_resources", None)
        if callable(release_sess):
            def release_session():
                try:
                    release_sess()
                except Exception:
                    pass
                try:
                    lf.ui.request_redraw()
                except Exception:
                    pass

            self._handoff_release_future = self._schedule_handoff_cleanup(release_session)

    @staticmethod
    def _loaded_geometry():
        scene = lf.get_scene()
        if scene is None:
            return None, 0
        means = None
        try:
            for node in scene.get_nodes():
                if str(getattr(node, "type", "")).endswith("POINTCLOUD"):
                    pc = node.point_cloud()
                    if pc is not None:
                        means = pc.means
                        break
        except Exception:
            means = None
        if means is None:
            try:
                model = scene.training_model()
                means = model.get_means() if model is not None else None
            except Exception:
                means = None
        if means is None:
            return None, 0
        return lf.capture.point_cloud_bounds(means, 2.0, 98.0), int(means.shape[0])

    def _settle_view(self) -> None:
        st = self.settle
        if st is None:
            return
        now = time.monotonic()
        if st["framed_at"] is None:
            rel_fut = getattr(self, "_handoff_release_future", None)
            if rel_fut is not None and callable(getattr(rel_fut, "done", None)) and rel_fut.done() is False:
                return
            self._handoff_release_future = None
            min_settle = 0.0 if (getattr(self, "handoff_counts", None) or {}).get("in_memory") else 0.15
            if now - st["t0"] < min_settle:
                return
            settings = lf.get_render_settings()
            if settings is not None:
                if hasattr(settings, "show_camera_frustums"):
                    settings.show_camera_frustums = True
                settings.point_cloud_mode = False
                settings.show_grid = False
                settings.background_color = (0.038, 0.056, 0.088)
            self._configure_lens_params_for_handoff()
            self._set_iteration_budget()
            cam = getattr(self, "camera", None)
            if cam is not None and hasattr(cam, "check_user_override"):
                cam.check_user_override()
            lb, points = self._loaded_geometry()
            if points and self.snap.get("has_visual_depth_seed") and not self.handoff_counts.get("in_memory"):
                self.handoff_counts["points"] = points
            b = lb if lb is not None else self.final_bounds
            st["framed_bounds"] = b
            if b is not None and not getattr(cam, "user_override", False):
                self._frame_overview(b)
            self.open_training_tab()
            st["framed_at"] = now
            self.handoff_phase = "handed_off"
            self.status[5] = "done"
            self.touch()
        elif not st["rechecked"] and now - st["framed_at"] > 2.5:
            st["rechecked"] = True
            cam = getattr(self, "camera", None)
            if cam is not None and hasattr(cam, "check_user_override"):
                cam.check_user_override()
            if cam is not None and getattr(cam, "mode", None) == "idle" and not getattr(cam, "user_override", False):
                lb, _ = self._loaded_geometry()
                b = lb if lb is not None else self.final_bounds
                if b is not None and b != st.get("framed_bounds"):
                    self._frame_overview(b)

    def _frame_overview(self, bounds) -> None:
        if getattr(self.camera, "user_override", False):
            return
        self.frame_bounds(
            bounds,
            azimuth=self._current_azimuth(),
            elevation=self._current_elevation(),
            fill=1.3,
            duration=1.8,
            orbit=False,
        )

    def _set_iteration_budget(self) -> None:
        params = lf.optimization_params()
        if not params or not params.has_params():
            return
        try:
            # Let AutoSchedulePolicy compute steps_scaler and scaled iterations from the
            # active training views (including undistorted fisheye views and disabled cameras)
            # rather than overwriting them with a fixed iteration count.
            if hasattr(params, "clear_auto_schedule_manual_override_and_reconcile"):
                params.clear_auto_schedule_manual_override_and_reconcile()
            elif hasattr(params, "reconcile_auto_schedule"):
                params.reconcile_auto_schedule()
            self.handoff_counts["iterations"] = int(params.iterations)
        except Exception as exc:
            lf.log.warn(f"Capture: failed to reconcile iteration schedule: {exc}")
