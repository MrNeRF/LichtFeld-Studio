# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Native camera tracking and live video/map preview."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
import math
import os
from _lfs_path_io import Path
import tempfile
from weakref import ref
from time import monotonic, monotonic_ns

import lichtfeld as lf

from .panels import panel_class
from .training_confirm import slam_project_blocked
from .types import Panel

__lfs_panel_classes__ = ["SlamPanel"]
__lfs_panel_ids__ = ["lfs.slam"]


def _tr(key, fallback):
    text = lf.ui.tr(key)
    return fallback if not text or text == key else text


_instance = None
_panel_ref = None
_pending_video = ""
_pending_videos = []
_pending_auto_start = False
_pending_output_path = ""
_SCENE_PUBLISH_INTERVAL_S = 0.25
_UI_POLL_INTERVAL_S = 0.033


def open_video(path, auto_start: bool = False, output_path: str = ""):
    """Open the tracking panel with a local capture or list of videos selected."""
    global _pending_video, _pending_videos, _pending_auto_start, _pending_output_path
    if isinstance(path, (list, tuple)):
        videos = [str(p) for p in path if str(p).strip()]
        video = videos[0] if videos else ""
    else:
        video = str(path)
        videos = []
    out_dir = str(output_path) if output_path else ""
    _pending_video = video
    _pending_videos = list(videos)
    _pending_auto_start = bool(auto_start)
    _pending_output_path = out_dir
    lf.ui.set_panel_enabled("lfs.slam", True)
    activate = getattr(lf.ui, "activate_bottom_dock_tab", None)
    if callable(activate):
        activate("lfs.slam")
    if _instance is not None and not _instance._state.get("running", False):
        _pending_video = ""
        _pending_videos = []
        _pending_auto_start = False
        _pending_output_path = ""
        _instance._video = video
        _instance._videos = list(videos)
        _instance._calibration = ""
        _instance._error = ""
        _instance._auto_start_pending = bool(auto_start)
        _instance._cli_output_path = out_dir
        _instance._request_metadata()
        if not auto_start:
            _instance._start_preview(autoplay=False)
        _instance._dirty()


def start_tracking():
    if _instance is None:
        raise RuntimeError("Open the camera tracking panel first")
    _instance._start()


def reset_project():
    global _pending_video, _pending_auto_start, _pending_output_path
    _pending_video, _pending_auto_start, _pending_output_path = "", False, ""
    panel = _panel_ref() if _panel_ref else None
    if panel is not None:
        panel._reset_project()


def stop_active_session():
    if _instance is not None:
        _instance._stop()


def shutdown():
    """Synchronously stop any active SLAM session and worker executors before GPU teardown."""
    global _instance
    panel, _instance = _instance, None
    if panel is None:
        return
    session = getattr(panel, "_session", None)
    if session is not None and hasattr(session, "stop"):
        try:
            session.stop()
        except Exception as exc:
            lf.log.warn(f"SLAM panel shutdown session.stop() failed: {exc}")
    stop_future = getattr(panel, "_stop_future", None)
    panel._stop_future = None
    if stop_future is not None:
        try:
            stop_future.result()
        except Exception as exc:
            lf.log.warn(f"SLAM panel shutdown _stop_future failed: {exc}")
    cancel = getattr(panel, "_export_cancel", None)
    if cancel is not None:
        try:
            cancel.cancel()
        except Exception:
            pass
    executors = []
    for attr in ("_stop_executor", "_export_executor", "_bounds_executor", "_metadata_executor"):
        executor = getattr(panel, attr, None)
        setattr(panel, attr, None)
        if executor is not None:
            executors.append(executor)
    retiring = getattr(panel, "_retiring_executors", None)
    if retiring:
        executors.extend(retiring)
        retiring.clear()
    for executor in executors:
        try:
            executor.shutdown(wait=True, cancel_futures=True)
        except Exception as exc:
            lf.log.warn(f"SLAM panel shutdown executor failed: {exc}")
    playback = getattr(panel, "_playback", None)
    if playback is not None and hasattr(playback, "close"):
        try:
            playback.close()
        except Exception as exc:
            lf.log.warn(f"SLAM panel shutdown playback.close() failed: {exc}")


def _sync_viewport_overlay():
    try:
        from . import overlays
        overlays.sync_document()
    except Exception:
        pass


def get_viewport_startup_state():
    if _instance is None:
        return {}
    state = _instance._state
    running = bool(state.get("running", False))
    stopping = _instance._stop_future is not None
    has_map = bool(_instance._publisher.name)
    frames = int(state.get("frames", 0) or 0)
    active = running and not stopping and not has_map and frames == 0
    elapsed = max(0.0, monotonic() - _instance._start_time) if _instance._start_time > 0.0 else 0.0
    return {
        "active": active,
        "slam_running": running or stopping,
        "title": _instance._state_label(),
        "stage": str(state.get("message", "") or ""),
        "progress": max(0.0, min(1.0, float(state.get("startup_progress", 0.0) or 0.0))),
        "elapsed": elapsed,
    }


def get_tracking_state():
    if _instance is None:
        return {"state": "Closed"}
    state = _instance._session.snapshot()
    state.pop("preview", None)
    state.pop("preview_right", None)
    return state


def _lerp_vec3(previous, desired, alpha):
    if previous is None:
        return tuple(float(v) for v in desired)
    inv = 1.0 - alpha
    return tuple(inv * previous[i] + alpha * desired[i] for i in range(3))


def _normalize_vec3(v, fallback=(0.0, 0.0, 1.0)):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-6 or not math.isfinite(n):
        return fallback
    return (v[0] / n, v[1] / n, v[2] / n)


def _chase_34_view(
    previous_eye,
    previous_target,
    smooth_center,
    smooth_fwd,
    pose,
    dt,
    elapsed,
    *,
    tracking_unstable: bool = False,
    sway_scale: float | None = None,
):
    center = tuple(float(v) for v in pose["center"])
    raw_fwd = tuple(float(v) for v in pose["forward"])
    # Project heading onto the horizontal plane so pitch wobbles never swing the elevated camera.
    horiz_fwd = _normalize_vec3((raw_fwd[0], 0.0, raw_fwd[2]), fallback=(0.0, 0.0, 1.0))

    alpha_pos = 1.0 - math.exp(-dt / 0.45)
    alpha_fwd = 1.0 - math.exp(-dt / 1.60)
    alpha_eye = 1.0 - math.exp(-dt / 0.38)

    unit = max(0.25, float(pose.get("scene_scale_unit", 1.0)))

    # Calm procedural sway on sharp turns, tracking instability, and stationary pauses.
    if sway_scale is None:
        if tracking_unstable:
            eff_sway = 0.0
        else:
            if smooth_center is not None:
                step_dist = math.dist(center, smooth_center)
                move_rate = step_dist / max(unit * max(dt, 0.04), 1e-3)
                move_gate = min(1.0, max(0.0, move_rate / 0.16))
            else:
                move_gate = 0.0
            if smooth_fwd is not None:
                turn_cos = max(-1.0, min(1.0, horiz_fwd[0] * smooth_fwd[0] + horiz_fwd[2] * smooth_fwd[2]))
                turn_gate = min(1.0, max(0.0, (turn_cos - 0.82) / 0.16))
            else:
                turn_gate = 1.0
            eff_sway = move_gate * turn_gate
    else:
        eff_sway = max(0.0, min(1.0, float(sway_scale)))

    sm_center = _lerp_vec3(smooth_center, center, alpha_pos)
    if smooth_fwd is None:
        sm_fwd = horiz_fwd
    else:
        cur_yaw = math.atan2(smooth_fwd[0], smooth_fwd[2])
        tgt_yaw = math.atan2(horiz_fwd[0], horiz_fwd[2])
        delta_yaw = (tgt_yaw - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi
        if abs(abs(delta_yaw) - math.pi) < 1e-6:
            delta_yaw = math.pi
        new_yaw = cur_yaw + delta_yaw * alpha_fwd
        sm_fwd = (math.sin(new_yaw), 0.0, math.cos(new_yaw))

    # Right vector in Y-up visualizer coordinates: cross(fwd, +Y) = (-fwd.z, 0, fwd.x).
    right = _normalize_vec3((-sm_fwd[2], 0.0, sm_fwd[0]), fallback=(1.0, 0.0, 0.0))

    span = max(float(pose.get("camera_span", unit * 4.0)), unit * 2.0)
    growth = min(1.0, max(0.0, (span / max(unit, 1e-3) - 3.0) / 22.0))

    # Elevated 3/4 architectural cutaway framing matching the live reconstruction showcase.
    sway = math.sin(elapsed * 0.12) * 0.22 * eff_sway + 0.30
    if pose.get("ceiling_cutaway_active", False):
        dist = unit * (7.2 + 4.4 * growth)
        elev = unit * (6.2 + 3.6 * growth)
    else:
        dist = unit * (4.2 + 3.0 * growth)
        elev = unit * (3.2 + 2.4 * growth)
    look_ahead = unit * (1.8 - 0.5 * growth)

    chase_dir = (
        -sm_fwd[0] * math.cos(sway) + right[0] * math.sin(sway),
        0.0,
        -sm_fwd[2] * math.cos(sway) + right[2] * math.sin(sway),
    )
    desired_eye = (
        sm_center[0] + chase_dir[0] * dist,
        sm_center[1] + elev,
        sm_center[2] + chase_dir[2] * dist,
    )
    chase_target = (
        sm_center[0] + sm_fwd[0] * look_ahead,
        sm_center[1] - 0.20 * unit,
        sm_center[2] + sm_fwd[2] * look_ahead,
    )
    map_center = pose.get("map_center")
    if map_center is not None and growth > 0.05:
        blend_map = 0.22 * growth
        desired_target = tuple(
            (1.0 - blend_map) * chase_target[i] + blend_map * float(map_center[i])
            for i in range(3)
        )
    else:
        desired_target = chase_target
    eye = _lerp_vec3(previous_eye, desired_eye, alpha_eye)
    target = _lerp_vec3(previous_target, desired_target, alpha_eye)
    return eye, target, (0.0, 1.0, 0.0), sm_center, sm_fwd


def _follow_view(previous_eye, previous_target, center, forward, up, span, alpha):
    scale = max(float(span) / 10.0, 0.1)
    desired_eye = tuple(center[i] - 2.5 * scale * forward[i] + 1.2 * scale * up[i] for i in range(3))
    eye = _lerp_vec3(previous_eye, desired_eye, alpha)
    target = _lerp_vec3(previous_target, center, alpha)
    ahead = sum((eye[i] - target[i]) * forward[i] for i in range(3))
    correction = max(0.0, ahead + 0.1 * scale)
    eye = tuple(eye[i] - correction * forward[i] for i in range(3))
    return eye, target, tuple(up)


def _birds_eye_view(previous_eye, previous_target, pose, fov, alpha):
    cam_center = tuple(float(v) for v in pose["center"])
    map_center = tuple(float(v) for v in pose.get("map_center", cam_center))
    map_min = pose.get("map_min")
    map_max = pose.get("map_max")
    if map_min is not None and map_max is not None:
        hx = abs(float(map_max[0]) - float(map_min[0]))
        hy = abs(float(map_max[1]) - float(map_min[1]))
        hz = abs(float(map_max[2]) - float(map_min[2]))
        extent = max(math.hypot(hx, hz), hy, 3.0)
    else:
        extent = max(float(pose.get("camera_span", 3.0)), 3.0)
    desired_target = tuple(0.75 * map_center[i] + 0.25 * cam_center[i] for i in range(3))
    fov_rad = math.radians(max(15.0, min(float(fov), 120.0)))
    distance = max(3.5, min(250.0, 0.72 * extent / math.sin(fov_rad * 0.5)))
    elevation = math.radians(62.0)
    azimuth = math.radians(32.0)
    desired_eye = (
        desired_target[0] + distance * math.cos(elevation) * math.sin(azimuth),
        desired_target[1] + distance * math.sin(elevation),
        desired_target[2] + distance * math.cos(elevation) * math.cos(azimuth),
    )
    eye = _lerp_vec3(previous_eye, desired_eye, alpha)
    target = _lerp_vec3(previous_target, desired_target, alpha)
    return eye, target, (0.0, 1.0, 0.0)


def _orbit_view(center, bounds, elapsed, fov):
    radius = max(math.dist(center, corner) for corner in product(*zip(*bounds)))
    distance = max(0.1, 1.15 * radius / math.sin(math.radians(max(5.0, min(float(fov), 120.0))) * 0.5))
    angle = elapsed * math.tau / 60.0
    elevation = math.radians(25.0)
    eye = (
        center[0] + distance * math.cos(elevation) * math.sin(angle),
        center[1] + distance * math.sin(elevation),
        center[2] + distance * math.cos(elevation) * math.cos(angle),
    )
    return eye, tuple(center), (0.0, 1.0, 0.0)


def _world_point(point, transform):
    data = tuple(sum(transform[i][j] * point[j] for j in range(3)) + transform[i][3] for i in range(3))
    return data[0], -data[1], -data[2]


def auto_slam_voxel_size(scene_scale_unit: float) -> float:
    unit = max(0.08, float(scene_scale_unit))
    return max(0.0004, min(0.0045, 0.0022 * unit))


@panel_class("slam")
class SlamPanel(Panel):
    def __init__(self):
        global _instance, _panel_ref
        _instance = self
        _panel_ref = ref(self)
        self._handle = None
        self._is_floating = False
        self._initialize_capture()

    def _initialize_capture(self):
        global _pending_video, _pending_videos, _pending_auto_start, _pending_output_path
        self._session = lf.slam.Session()
        self._publisher = lf.slam.ScenePublisher()
        try:
            self._publisher.set_transient(True)
        except Exception:
            pass
        self._published_root = None
        self._last_project_blocked = None
        self._texture = None
        self._playback = lf.slam.RecordingPlayback()
        self._playback_textures = [None, None]
        self._playback_revision = -1
        self._playback_sources = ["", ""]
        self._preview_mode = False
        self._video = _pending_video
        self._videos = list(_pending_videos)
        self._auto_start_pending = _pending_auto_start
        self._cli_output_path = _pending_output_path
        _pending_video = ""
        _pending_videos = []
        _pending_auto_start = False
        _pending_output_path = ""
        self._calibration = ""
        self._vendor = "auto"
        self._metadata = None
        self._metadata_error = ""
        self._metadata_executor = None
        self._metadata_future = None
        self._metadata_future_key = None
        self._metadata_pending = None
        self._width = "1920"
        self._target_fps = "30"
        self._fs_sharp_only = True
        self._fs_min_sharpness_pct = 80
        self._fs_spatial = True
        self._fs_max_overlap_pct = 70
        self._fs_max_frames = 0
        self._tracking_budget_expanded = False
        self._feature_extract_width = "0"
        self._sift_octaves = "4"
        self._sift_filter_max_extrema = "4000"
        self._sift_pipeline_overlap = False
        self._tracker_cpu_affinity = False
        self._use_orientation = True
        self._gravity_leveling = True
        self._live_dense = True
        self._no_dense = False
        self._save_camera_images = True
        self._live_dense_sample_interval = "0.5"
        self._learned_depth_refinement = True
        self._surface_policy = "balanced"
        self._depth_tokens = lf.slam.DEPTH_PRODUCTION_TOKENS
        self._maximum_frames = 0
        self._viewport_mode = "chase"
        self._color_mode = "live_rgb"
        self._cutaway_mode = "auto"
        self._visual_options = {
            "scan_wavefront": True,
            "show_overlays": True,
            "show_trajectory_ribbon": True,
            "show_camera_frustum": True,
            "show_scan_beam": True,
            "show_active_landmarks": True,
            "show_sighting_rays": True,
            "show_loop_rings": True,
            "sparse_gap_fill": True,
        }
        self._apply_publisher_visual_state()
        self._viewport_eye = None
        self._viewport_target = None
        self._chase_smooth_center = None
        self._chase_smooth_fwd = None
        self._chase_started = monotonic()
        self._viewport_last_time = None
        self._commanded_camera = None
        self._applied_voxel_unit = None
        self._last_auto_voxel_size = None
        self._orbit_started = monotonic()
        self._bounds_executor = None
        self._bounds_future = None
        self._bounds_future_uuid = ""
        self._bounds_uuid = ""
        self._cloud_bounds = None
        self._next_bounds_update = 0.0
        self._stop_executor = None
        self._stop_future = None
        self._export_executor = None
        self._export_future = None
        self._export_cancel = None
        self._retiring_executors = []
        self._export_dataset_dir = None
        self._pending_training_dir = None
        self._settings_expanded = False
        self._visuals_expanded = False
        self._state = {}
        self._published = {}
        self._revision = -1
        self._next_ui_poll = 0.0
        self._next_scene_publish = 0.0
        self._last_terminal_publish_revision = -1
        self._render_settings_mode = None
        self._error = ""
        self._source = ""
        self._clear_preview_decorators = False
        self._start_time = 0.0
        self._viewport_overlay_flags = (False, False)

    def on_bind_model(self, ctx):
        model = ctx.create_data_model("slam")
        if model is None:
            return
        model.bind_func("panel_label", lambda: lf.ui.tr("slam.panel_title"))
        model.bind_func("video_name", lambda: Path(self._video).name if self._video else lf.ui.tr("slam.choose_video_prompt"))
        model.bind_func(
            "calibration_name",
            lambda: Path(self._calibration).name if self._calibration else
            "Embedded lenses + rig sidecar" if (self._metadata or {}).get("rig_calibration_path")
            else "Automatic dual-fisheye self-calibration" if (self._metadata or {}).get("self_calibration_supported")
            else "Automatic from camera metadata",
        )
        model.bind_func("calibration_detail", self._calibration_detail)
        model.bind_func("metadata_detail", self._metadata_detail)
        model.bind_func("metadata_busy", lambda: self._metadata_future is not None or self._metadata_pending is not None)
        model.bind_func(
            "can_start",
            lambda: not self._state.get("running", False) and not self._tracking_unavailable_reason(),
        )
        model.bind_func(
            "can_preview",
            lambda: bool(self._video) and not self._state.get("running", False) and not self._is_mcap_capture(),
        )
        model.bind_func(
            "can_reconstruct",
            lambda: (
                not self._state.get("running", False)
                and not self._preview_mode
                and bool(self._video)
                and self._state.get("keyframes", 0) >= 2
            ),
        )
        model.bind_func("exporting_3dgs", lambda: self._export_future is not None)
        model.bind_func(
            "reconstruct_label",
            lambda: lf.ui.tr("slam.exporting_3dgs") if self._export_future is not None else lf.ui.tr("slam.reconstruct_3dgs"),
        )
        model.bind_func("settings_expanded", lambda: self._settings_expanded)
        model.bind_func("settings_toggle_label", lambda: lf.ui.tr("slam.hide_setup") if self._settings_expanded else lf.ui.tr("slam.setup"))
        model.bind_func("visuals_expanded", lambda: self._visuals_expanded)
        model.bind_func("visuals_toggle_label", lambda: lf.ui.tr("slam.hide_visuals") if self._visuals_expanded else lf.ui.tr("slam.visuals"))
        model.bind_func("dock_toggle_label", lambda: lf.ui.tr("slam.dock") if self._is_floating else lf.ui.tr("slam.float"))
        model.bind_func(
            "tracking_availability",
            lambda: "" if self._state.get("running", False) else self._tracking_unavailable_reason(),
        )
        model.bind_func("running", lambda: self._state.get("running", False))
        model.bind_func("start_button_label", self._start_button_label)
        model.bind_func("pause_label", lambda: lf.ui.tr("slam.resume") if self._state.get("paused") else lf.ui.tr("slam.pause"))
        model.bind_func("state_label", self._state_label)
        model.bind_func(
            "message",
            lambda: "Synchronized camera playback" if self._preview_mode
            else self._state.get("message", "Use a calibrated video recorded with stabilization off."),
        )
        model.bind_func("stats", self._stats)
        model.bind_func("timing", self._timing)
        model.bind_func(
            "orientation",
            lambda: self._state.get("orientation_status", "Visual tracking · Camera attitude is available for diagnostics."),
        )
        model.bind_func(
            "mapping",
            lambda: f"{self._state.get('loop_closures', 0)} loop closures · {self._state.get('relocalizations', 0)} recoveries · {self._state.get('local_ba_runs', 0)} local BA runs",
        )
        model.bind_func("depth", self._depth_label)
        model.bind_func("error", lambda: self._error or self._state.get("error") or self._state.get("depth_error", ""))
        model.bind_func("has_error", lambda: bool(self._error or self._state.get("error") or self._state.get("depth_error")))
        model.bind_func("has_preview_left", lambda: bool(self._playback_sources[0]) if self._preview_mode else bool(self._source))
        model.bind_func("has_preview_right", lambda: bool(self._playback_sources[1]))
        model.bind_func("has_preview", lambda: bool(self._source) or any(self._playback_sources))
        model.bind_func("preview_mode", lambda: self._preview_mode)
        model.bind_func("preview_duration", lambda: str(max(0.001, self._playback.snapshot().duration)))
        model.bind_func(
            "dual_preview",
            lambda: (self._playback.snapshot().lens_count if self._preview_mode else self._state.get("lens_count", 1)) == 2,
        )
        model.bind_func("rig_source", lambda: len((self._metadata or {}).get("video_tracks", [])) == 2)
        model.bind_func(
            "preview_pause_label",
            lambda: lf.ui.tr("slam.resume_preview") if self._playback.snapshot().paused else lf.ui.tr("slam.pause_preview"),
        )
        model.bind_func("preview_lens0", lambda: self._preview_lens_label(0))
        model.bind_func("preview_lens1", lambda: self._preview_lens_label(1))
        model.bind("preview_time", self._preview_timestamp, self._seek_preview)
        model.bind_func("progress", self._progress_value)
        model.bind("viewport_mode", lambda: self._viewport_mode, self._set_viewport_mode)
        model.bind("color_mode", lambda: self._color_mode, self._set_color_mode)
        model.bind("cutaway_mode", lambda: self._cutaway_mode, self._set_cutaway_mode)
        for vis_key in (
            "scan_wavefront",
            "show_overlays",
            "show_trajectory_ribbon",
            "show_camera_frustum",
            "show_scan_beam",
            "show_active_landmarks",
            "show_sighting_rays",
            "show_loop_rings",
            "sparse_gap_fill",
        ):
            model.bind(
                f"vis_{vis_key}",
                lambda key=vis_key: self._visual_options.get(key, True),
                lambda value, key=vis_key: self._set_visual_option(key, bool(value)),
            )
        model.bind("processing_width", lambda: self._width, lambda value: setattr(self, "_width", str(value)))
        model.bind("target_fps", lambda: self._target_fps, self._set_target_fps)
        model.bind("fs_sharp_only", lambda: self._fs_sharp_only, lambda value: setattr(self, "_fs_sharp_only", bool(value)))
        model.bind("fs_min_sharpness_pct", lambda: self._fs_min_sharpness_pct,
                   lambda value: setattr(self, "_fs_min_sharpness_pct", max(0, min(100, int(value)))))
        model.bind("fs_spatial", lambda: self._fs_spatial, lambda value: setattr(self, "_fs_spatial", bool(value)))
        model.bind("fs_max_overlap_pct", lambda: self._fs_max_overlap_pct,
                   lambda value: setattr(self, "_fs_max_overlap_pct", max(20, min(100, int(value)))))
        model.bind("fs_max_frames", lambda: self._fs_max_frames,
                   lambda value: setattr(self, "_fs_max_frames", max(0, int(value))))
        model.bind_func("tracking_budget_expanded", lambda: self._tracking_budget_expanded)
        model.bind(
            "feature_extract_width",
            lambda: self._feature_extract_width,
            lambda value: setattr(self, "_feature_extract_width", str(value)),
        )
        model.bind("sift_octaves", lambda: self._sift_octaves, lambda value: setattr(self, "_sift_octaves", str(value)))
        model.bind(
            "sift_filter_max_extrema",
            lambda: self._sift_filter_max_extrema,
            lambda value: setattr(self, "_sift_filter_max_extrema", str(value)),
        )
        model.bind(
            "sift_pipeline_overlap",
            lambda: self._sift_pipeline_overlap,
            lambda value: setattr(self, "_sift_pipeline_overlap", bool(value)),
        )
        model.bind(
            "tracker_cpu_affinity",
            lambda: self._tracker_cpu_affinity,
            lambda value: setattr(self, "_tracker_cpu_affinity", bool(value)),
        )
        model.bind("camera_vendor", lambda: self._vendor, self._set_vendor)
        model.bind("gravity_leveling", lambda: self._gravity_leveling, lambda value: setattr(self, "_gravity_leveling", bool(value)))
        model.bind_func(
            "gravity_status",
            lambda: self._session.gravity_alignment()["status"] if self._session else "No running gravity estimate",
        )
        model.bind("live_dense", lambda: self._live_dense, lambda value: setattr(self, "_live_dense", bool(value)))
        model.bind("no_dense", lambda: self._no_dense, self._set_no_dense)
        model.bind("save_camera_images", lambda: self._save_camera_images, lambda value: setattr(self, "_save_camera_images", bool(value)))
        model.bind(
            "live_dense_sample_interval",
            lambda: self._live_dense_sample_interval,
            lambda value: setattr(self, "_live_dense_sample_interval", str(value)),
        )
        model.bind(
            "learned_depth_refinement",
            lambda: self._learned_depth_refinement,
            lambda value: setattr(self, "_learned_depth_refinement", bool(value)),
        )
        model.bind("surface_policy", lambda: self._surface_policy, lambda value: setattr(self, "_surface_policy", str(value)))
        model.bind("depth_tokens", lambda: self._depth_tokens, lambda value: setattr(self, "_depth_tokens", int(value)))
        for name, callback in {
            "choose_video": self._choose_video,
            "choose_folder": self._choose_folder,
            "choose_calibration": self._choose_calibration,
            "automatic_calibration": self._automatic_calibration,
            "read_metadata": self._request_metadata,
            "toggle_visuals": self._toggle_visuals,
            "toggle_settings": self._toggle_settings,
            "toggle_dock_mode": self._toggle_dock_mode,
            "toggle_tracking_budget": self._toggle_tracking_budget,
            "start": self._start,
            "pause": self._pause,
            "stop": self._stop,
            "reconstruct_3dgs": self._reconstruct_3dgs,
            "focus": self._focus,
            "preview": self._start_preview,
            "preview_pause": self._toggle_preview,
        }.items():
            model.bind_event(name, lambda *args, action=callback: action())
        self._handle = model.get_handle()

    def on_mount(self, doc):
        global _instance
        _instance = self
        super().on_mount(doc)
        self._revision = -1
        self._request_metadata()
        if self._video and not self._auto_start_pending:
            self._start_preview(autoplay=False)
        self._dirty()

    def on_unmount(self, doc):
        global _instance
        self._handle = None
        self._release_capture()
        self._publisher.publish(self._session)
        for name in ("slam-preview", "slam-preview-right"):
            preview = doc.get_element_by_id(name)
            if preview:
                preview.remove_property("decorator")
        if _instance is self:
            _instance = None
        if any(self._viewport_overlay_flags):
            self._viewport_overlay_flags = (False, False)
            _sync_viewport_overlay()

    def _reset_project(self):
        export = self._export_future
        self._release_capture()
        self._initialize_capture()
        # An export already writing files must finish before another can start.
        # Its destination belongs to the old project and must not be loaded.
        self._export_future = export
        self._clear_preview_decorators = True
        self._dirty()
        _sync_viewport_overlay()

    def _release_capture(self):
        self._request_session_stop()
        if not hasattr(self, "_retiring_executors"):
            self._retiring_executors = []
        if self._stop_executor:
            self._stop_executor.shutdown(wait=False)
            self._retiring_executors.append(self._stop_executor)
            self._stop_executor = None
        if self._export_executor:
            self._export_executor.shutdown(wait=False, cancel_futures=True)
            self._retiring_executors.append(self._export_executor)
            self._export_executor = None
        self._export_future = None
        self._export_dataset_dir = None
        self._pending_training_dir = None
        if self._bounds_executor:
            self._bounds_executor.shutdown(wait=False, cancel_futures=True)
            self._retiring_executors.append(self._bounds_executor)
            self._bounds_executor = None
        self._bounds_future = None
        self._playback.close()
        if self._texture:
            self._texture.destroy()
            self._texture = None
        for index, texture in enumerate(self._playback_textures):
            if texture:
                texture.destroy()
                self._playback_textures[index] = None
        self._source = ""
        self._playback_sources = ["", ""]
        self._metadata_pending = None
        if self._metadata_executor:
            self._metadata_executor.shutdown(wait=False, cancel_futures=True)
            self._retiring_executors.append(self._metadata_executor)
            self._metadata_executor = None

    def on_update(self, doc):
        project_changed = self._refresh_project_availability()
        self._poll_export_3dgs()
        if self._pending_training_dir is not None:
            scene = lf.get_scene()
            cameras = scene.get_active_cameras() if scene else []
            if cameras and Path(cameras[0].image_path).is_relative_to(self._pending_training_dir):
                from .capture.handoff import SlamHandoffMixin

                SlamHandoffMixin._configure_lens_params_for_handoff()
                self._pending_training_dir = None
        if self._clear_preview_decorators:
            for name in ("slam-preview", "slam-preview-right"):
                element = doc.get_element_by_id(name)
                if element:
                    element.remove_property("decorator")
            self._clear_preview_decorators = False
        if self._stop_future is not None:
            if not self._stop_future.done():
                self._state["running"] = True
                self._state["state"] = "Stopping"
                self._dirty()
                return True
            try:
                self._stop_future.result()
            except Exception as error:
                self._error = str(error)
            self._stop_future = None
            self._revision = -1
        metadata_changed = self._poll_metadata()
        if self._preview_mode:
            playback = self._playback.snapshot()
            self._state = {
                "running": False,
                "paused": playback.paused,
                "timestamp": playback.timestamp,
                "duration": playback.duration,
                "state": "Opening" if playback.lens_count == 0 and not playback.error
                else ("Finished" if playback.finished else "Preview"),
            }
            if playback.revision != self._playback_revision:
                self._playback_revision = playback.revision
                for lens in range(playback.lens_count):
                    image = playback.preview[lens] if lens < len(playback.preview) else None
                    if image is None:
                        continue
                    if self._playback_textures[lens] is None:
                        self._playback_textures[lens] = lf.ui.DynamicTexture()
                    self._playback_textures[lens].update(image)
                    element = doc.get_element_by_id("slam-preview" if lens == 0 else "slam-preview-right")
                    source = self._playback_textures[lens].rml_source
                    if element and self._playback_sources[lens] != source:
                        element.set_property("decorator", f"image({source} contain center)")
                        self._playback_sources[lens] = source
                for lens in range(playback.lens_count, 2):
                    element = doc.get_element_by_id("slam-preview" if lens == 0 else "slam-preview-right")
                    if element:
                        element.remove_property("decorator")
                    self._playback_sources[lens] = ""
                self._error = playback.error
                self._dirty()
            return True
        now = monotonic()
        visuals_active = (
            bool(self._publisher.name)
            and hasattr(self._publisher, "tick_visuals")
            and self._publisher.tick_visuals()
        )
        if (
            self._state.get("running", False)
            and not metadata_changed
            and now < self._next_ui_poll
        ):
            return self._update_viewport(bool(self._publisher.name)) or visuals_active
        self._next_ui_poll = now + _UI_POLL_INTERVAL_S
        state = self._session.snapshot(self._revision if self._revision >= 0 else 2**64 - 1)
        image = image_right = None
        if state is not None:
            self._revision = state["revision"]
            image = state.pop("preview", None)
            image_right = state.pop("preview_right", None)
            self._state = state
        published = False
        try:
            terminal = (
                state is not None
                and not state.get("running", False)
                and state.get("message") in ("Rig tracking stopped", "Video finished")
                and state.get("revision", -1) != self._last_terminal_publish_revision
            )
            publish_dense = now >= self._next_scene_publish or terminal
            if publish_dense:
                self._next_scene_publish = now + _SCENE_PUBLISH_INTERVAL_S
                if terminal:
                    self._last_terminal_publish_revision = state.get("revision", -1)
            created = self._publisher.publish(self._session, publish_dense)
            published = bool(self._publisher.name)
            if created:
                self._apply_render_settings()
            if state is not None or created or publish_dense:
                self._published = self._publisher.render_cache_stats()
                if published and self._published.get("root_uuid"):
                    self._published_root = (self._publisher.name, self._published["root_uuid"])
        except Exception as error:
            self._error = str(error)
            self._request_session_stop()
        if state is None:
            startup_busy = self._state.get("running", False) and self._state.get("frames", 0) == 0
            if startup_busy:
                self._dirty()
                lf.ui.request_redraw_after(0.25)
            return self._update_viewport(published) or metadata_changed or visuals_active or startup_busy or project_changed
        if image is not None:
            if self._texture is None:
                self._texture = lf.ui.DynamicTexture()
            self._texture.update(image)
            source = self._texture.rml_source
            preview = doc.get_element_by_id("slam-preview")
            if preview and source != self._source:
                preview.set_property("decorator", f"image({source} contain center)")
            self._source = source
        preview_right = doc.get_element_by_id("slam-preview-right")
        if image_right is not None:
            if self._playback_textures[1] is None:
                self._playback_textures[1] = lf.ui.DynamicTexture()
            self._playback_textures[1].update(image_right)
            source = self._playback_textures[1].rml_source
            if preview_right and source != self._playback_sources[1]:
                preview_right.set_property("decorator", f"image({source} contain center)")
            self._playback_sources[1] = source
        elif state.get("lens_count", 1) == 1:
            if preview_right:
                preview_right.remove_property("decorator")
            self._playback_sources[1] = ""
        self._update_viewport(published)
        self._dirty()
        return True

    def _set_viewport_mode(self, value):
        mode = str(value)
        if mode not in ("chase", "birds_eye", "free", "follow", "orbit") or mode == self._viewport_mode:
            return
        self._viewport_mode = mode
        self._apply_render_settings()
        self._viewport_eye = None
        self._viewport_target = None
        self._chase_smooth_center = None
        self._chase_smooth_fwd = None
        self._chase_started = monotonic()
        self._viewport_last_time = None
        self._commanded_camera = None
        self._orbit_started = monotonic()
        self._dirty()
        lf.ui.request_redraw()

    def _set_color_mode(self, value):
        mode = str(value)
        if mode not in ("live_rgb", "rgb", "lidar") or mode == self._color_mode:
            return
        self._color_mode = mode
        if hasattr(self._publisher, "set_color_mode"):
            self._publisher.set_color_mode(mode)
        elif hasattr(self._publisher, "set_lidar_color"):
            self._publisher.set_lidar_color(mode == "lidar")
        self._dirty()
        lf.ui.request_redraw()

    def _set_cutaway_mode(self, value):
        mode = str(value)
        if mode not in ("auto", "on", "off") or mode == self._cutaway_mode:
            return
        self._cutaway_mode = mode
        if hasattr(self._publisher, "set_cutaway_mode"):
            self._publisher.set_cutaway_mode(mode)
        self._dirty()
        lf.ui.request_redraw()

    def _apply_publisher_visual_state(self):
        if hasattr(self._publisher, "set_color_mode"):
            self._publisher.set_color_mode(self._color_mode)
        elif hasattr(self._publisher, "set_lidar_color"):
            self._publisher.set_lidar_color(self._color_mode == "lidar")
        if hasattr(self._publisher, "set_cutaway_mode"):
            self._publisher.set_cutaway_mode(self._cutaway_mode)
        if hasattr(self._publisher, "set_visual_options"):
            self._publisher.set_visual_options(dict(self._visual_options))

    def _toggle_visuals(self):
        self._visuals_expanded = not self._visuals_expanded
        self._dirty()
        lf.ui.request_redraw()

    def _set_visual_option(self, key: str, enabled: bool):
        if key not in self._visual_options or self._visual_options[key] == enabled:
            return
        self._visual_options[key] = enabled
        if hasattr(self._publisher, "set_visual_options"):
            self._publisher.set_visual_options(dict(self._visual_options))
        self._dirty()
        lf.ui.request_redraw()

    def _apply_render_settings(self, scene_scale_unit=None):
        mode = self._viewport_mode
        settings = lf.get_render_settings()
        if settings is None:
            return False
        if scene_scale_unit is not None and hasattr(settings, "voxel_size"):
            unit = max(0.08, float(scene_scale_unit))
            if self._applied_voxel_unit is None or abs(unit - self._applied_voxel_unit) > 0.15 * self._applied_voxel_unit:
                cur_voxel = float(getattr(settings, "voxel_size", 0.0))
                last_auto = getattr(self, "_last_auto_voxel_size", None)
                if last_auto is None or abs(cur_voxel - last_auto) <= 1e-5:
                    auto_voxel = auto_slam_voxel_size(unit)
                    settings.voxel_size = auto_voxel
                    self._last_auto_voxel_size = auto_voxel
                self._applied_voxel_unit = unit
        if self._render_settings_mode == mode:
            return False
        settings.show_camera_frustums = True
        settings.point_cloud_mode = True
        settings.camera_frustum_scale = 0.045
        if hasattr(settings, "focal_length_mm") and mode in ("chase", "birds_eye"):
            settings.focal_length_mm = 24.0
        if hasattr(settings, "background_color"):
            settings.background_color = (0.038, 0.056, 0.088)
        if hasattr(settings, "show_grid"):
            settings.show_grid = True
        if hasattr(settings, "grid_opacity"):
            settings.grid_opacity = 0.20
        if hasattr(settings, "voxel_size") and self._applied_voxel_unit is None:
            settings.voxel_size = 0.0015
            self._last_auto_voxel_size = 0.0015
        if mode != "free":
            if hasattr(settings, "orthographic"):
                settings.orthographic = False
            if hasattr(settings, "equirectangular"):
                settings.equirectangular = False
        self._render_settings_mode = mode
        return True

    def _user_moved_camera(self, camera):
        if self._commanded_camera is None or camera is None:
            return False
        cmd_eye, cmd_target = self._commanded_camera
        cur_eye = tuple(float(v) for v in camera.eye)
        cur_target = tuple(float(v) for v in camera.target)
        # Both poses come from get_camera(). Even a one-pixel drag should take control.
        return cur_eye != cmd_eye or cur_target != cmd_target

    def _update_viewport(self, published):
        if self._preview_mode or self._viewport_mode == "free":
            return False
        camera = lf.get_camera()
        if self._user_moved_camera(camera):
            self._viewport_mode = "free"
            self._commanded_camera = None
            self._viewport_eye = None
            self._viewport_target = None
            self._viewport_last_time = None
            self._dirty()
            return False
        pose = self._publisher.viewport_state()
        if not pose:
            return False
        if "scene_scale_unit" in pose:
            self._apply_render_settings(pose["scene_scale_unit"])
        now = monotonic()
        dt = 0.016 if self._viewport_last_time is None else max(0.001, min(0.25, now - self._viewport_last_time))
        self._viewport_last_time = now
        alpha = 1.0 - math.exp(-dt / 0.30)
        if self._viewport_mode == "chase":
            eye, target, up, self._chase_smooth_center, self._chase_smooth_fwd = _chase_34_view(
                self._viewport_eye, self._viewport_target,
                self._chase_smooth_center, self._chase_smooth_fwd,
                pose, dt, now - self._chase_started,
            )
            if (
                self._viewport_eye is not None
                and self._viewport_target is not None
                and math.dist(eye, self._viewport_eye) < 1e-4
                and math.dist(target, self._viewport_target) < 1e-4
            ):
                return False
        elif self._viewport_mode == "birds_eye":
            fov = pose.get("fit_fov", camera.fov if camera is not None else 45.0)
            eye, target, up = _birds_eye_view(self._viewport_eye, self._viewport_target, pose, fov, alpha)
            if (
                self._viewport_eye is not None
                and self._viewport_target is not None
                and math.dist(eye, self._viewport_eye) < 1e-4
                and math.dist(target, self._viewport_target) < 1e-4
            ):
                return False
        elif self._viewport_mode == "follow":
            if not published and self._viewport_eye is not None:
                return False
            eye, target, up = _follow_view(
                self._viewport_eye, self._viewport_target,
                pose["center"], pose["forward"], pose["up"], pose["camera_span"], alpha,
            )
        else:
            scene = lf.get_scene()
            node = scene.get_node(self._publisher.name + " Depth")
            if node is None or not node.visible or node.gaussian_count == 0:
                node = scene.get_node(self._publisher.name + " Points")
            if node is None or not node.visible or node.gaussian_count == 0:
                return False
            if node.uuid != self._bounds_uuid:
                self._bounds_uuid = node.uuid
                self._cloud_bounds = None
                self._next_bounds_update = 0.0
            if self._bounds_future is not None and self._bounds_future.done():
                future_uuid, future = self._bounds_future_uuid, self._bounds_future
                self._bounds_future = None
                try:
                    bounds = future.result()
                    if future_uuid == self._bounds_uuid and all(math.isfinite(v) for side in bounds for v in side):
                        self._cloud_bounds = bounds
                except Exception as error:
                    self._error = str(error)
            if self._bounds_future is None and now >= self._next_bounds_update:
                cloud = node.point_cloud()
                if cloud is not None:
                    if self._bounds_executor is None:
                        self._bounds_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slam-viewport-bounds")
                    self._bounds_future = self._bounds_executor.submit(lf.slam.point_bounds, cloud.means)
                    self._bounds_future_uuid = node.uuid
                    self._next_bounds_update = now + 1.0
                    self._bounds_future.add_done_callback(lambda _: lf.ui.request_redraw())
            if self._cloud_bounds is None:
                return False
            transform = node.world_transform
            center = _world_point(node.centroid, transform)
            corners = [_world_point(corner, transform) for corner in product(*zip(*self._cloud_bounds))]
            bounds = (
                tuple(min(c[i] for c in corners) for i in range(3)),
                tuple(max(c[i] for c in corners) for i in range(3)),
            )
            if camera is None:
                return False
            eye, target, up = _orbit_view(center, bounds, now - self._orbit_started, pose.get("fit_fov", camera.fov))
            lf.ui.request_redraw()
        self._viewport_eye = eye
        self._viewport_target = target
        lf.set_camera(eye, target, up)
        actual = lf.get_camera()
        self._commanded_camera = (
            (tuple(float(v) for v in actual.eye), tuple(float(v) for v in actual.target))
            if actual is not None else (eye, target)
        )
        return True

    def _dirty(self):
        if self._handle:
            self._handle.dirty_all()
        overlay_state = get_viewport_startup_state()
        flags = (
            bool(overlay_state.get("active", False)),
            bool(overlay_state.get("slam_running", False)),
        )
        if flags[0] or flags != self._viewport_overlay_flags:
            self._viewport_overlay_flags = flags
            _sync_viewport_overlay()

    def _start(self):
        if self._stop_future is not None or self._state.get("running"):
            return
        unavailable = self._tracking_unavailable_reason()
        if unavailable:
            if unavailable != lf.ui.tr("capture.err_slam_project_open"):
                self._error = unavailable
            self._dirty()
            return
        self._error = ""
        try:
            self._preview_mode = False
            self._source = ""
            self._playback_sources = ["", ""]
            self._clear_preview_decorators = True
            self._start_time = monotonic()
            self._playback.close()
            self._publisher = lf.slam.ScenePublisher()
            try:
                self._publisher.set_transient(True)
            except Exception:
                pass
            self._apply_publisher_visual_state()
            self._published = {}
            self._next_ui_poll = 0.0
            self._next_scene_publish = 0.0
            self._last_terminal_publish_revision = -1
            self._render_settings_mode = None
            self._applied_voxel_unit = None
            self._last_auto_voxel_size = None
            self._viewport_eye = None
            self._viewport_target = None
            self._chase_smooth_center = None
            self._chase_smooth_fwd = None
            self._chase_started = monotonic()
            self._viewport_last_time = None
            self._commanded_camera = None
            self._orbit_started = monotonic()
            self._bounds_uuid = ""
            self._cloud_bounds = None
            calibration = self._calibration or (self._metadata or {}).get("rig_calibration_path", "")
            tracking_only = self._no_dense
            try:
                target_fps = max(1.0, min(60.0, float(self._target_fps)))
            except (TypeError, ValueError):
                target_fps = 30.0
            self._session.start(
                self._video,
                calibration,
                int(self._width),
                target_fps,
                False,
                self._use_orientation,
                not tracking_only,
                progressive_depth=self._live_dense and not tracking_only,
                gravity_leveling=self._gravity_leveling,
                camera_vendor=self._vendor,
                learned_depth_refinement=self._learned_depth_refinement,
                depth_method="none" if tracking_only else "learned",
                depth_tokens=self._depth_tokens,
                surface_policy=self._surface_policy,
                no_dense=tracking_only,
                maximum_frames=self._maximum_frames,
                save_camera_images=self._save_camera_images,
                feature_extract_width=int(self._feature_extract_width),
                videos=list(self._videos),
                sift_octaves=int(self._sift_octaves),
                sift_filter_max_extrema=int(self._sift_filter_max_extrema),
                sift_pipeline_overlap=self._sift_pipeline_overlap,
                tracker_cpu_affinity=self._tracker_cpu_affinity,
                final_drain_budget_seconds=30.0,
                final_sparse_ba_budget_seconds=85.0,
                rig_display_interval_s=float(self._live_dense_sample_interval),
            )
            self._settings_expanded = False
            lens_count = len((self._metadata or {}).get("video_tracks", [])) or 1
            will_self_cal = (
                lens_count == 2
                and not calibration
                and bool((self._metadata or {}).get("self_calibration_supported", False))
            )
            self._state = {
                "running": True,
                "lens_count": lens_count,
                "frames": 0,
                "startup_progress": 0.02,
                "state": "Calibrating rig" if will_self_cal else ("Opening rig" if lens_count == 2 else "Opening"),
                "message": "Starting dual-fisheye self-calibration..." if will_self_cal else "Opening camera streams...",
            }
            self._revision = -1
        except Exception as error:
            self._error = str(error)
        self._dirty()
        lf.ui.request_redraw()

    def _is_startup_phase(self):
        return (
            not self._preview_mode
            and bool(self._state.get("running", False))
            and int(self._state.get("frames", 0) or 0) == 0
        )

    def _start_button_label(self):
        if self._stop_future is not None:
            return "Stopping..."
        if not self._state.get("running", False):
            return lf.ui.tr("slam.start_tracking")
        if self._is_startup_phase():
            state = str(self._state.get("state", "")).lower()
            if "calibrat" in state:
                return "Calibrating..."
            if "depth" in state:
                return "Loading depth..."
            return "Starting..."
        return "Tracking..."

    def _set_no_dense(self, value):
        self._no_dense = bool(value)
        if self._no_dense:
            self._save_camera_images = True
        self._dirty()

    def _progress_value(self):
        if self._is_startup_phase():
            return str(max(0.02, min(1.0, float(self._state.get("startup_progress", 0.02) or 0.02))))
        return str(min(1, self._state.get("timestamp", 0) / max(0.001, self._state.get("duration", 0))))

    def _toggle_settings(self):
        self._settings_expanded = not self._settings_expanded
        self._dirty()

    def _toggle_dock_mode(self):
        target_space = lf.ui.PanelSpace.BOTTOM_DOCK if self._is_floating else lf.ui.PanelSpace.FLOATING
        try:
            changed = bool(lf.ui.set_panel_space("lfs.slam", target_space))
        except Exception:
            changed = False
        if not changed:
            return
        self._is_floating = target_space == lf.ui.PanelSpace.FLOATING
        if not self._is_floating:
            activate = getattr(lf.ui, "activate_bottom_dock_tab", None)
            if callable(activate):
                activate("lfs.slam")
        self._dirty()

    def _toggle_tracking_budget(self):
        self._tracking_budget_expanded = not self._tracking_budget_expanded
        self._dirty()

    def _is_mcap_capture(self):
        return (self._metadata or {}).get("input_kind") == "lidar_rig_mcap"

    def _start_preview(self, autoplay=True):
        if not self._video or self._state.get("running") or self._is_mcap_capture():
            return
        if Path(self._video).suffix.lower() in (".mcap", ".bag") or (
            self._metadata is None and Path(self._video).is_dir()
        ):
            return
        try:
            self._playback.close()
            self._playback = lf.slam.RecordingPlayback()
            self._playback.open(self._video, self._vendor, min(640, int(self._width)))
            self._preview_mode = True
            self._playback_revision = -1
            self._playback_sources = ["", ""]
            if autoplay:
                self._playback.play()
            self._error = ""
        except Exception as error:
            self._preview_mode = False
            self._error = str(error)
        self._dirty()

    def _project_blocks_tracking(self):
        return not self._state.get("running") and slam_project_blocked(publisher_root=self._published_root)

    def _refresh_project_availability(self):
        blocked = self._project_blocks_tracking()
        if blocked == self._last_project_blocked:
            return False
        self._last_project_blocked = blocked
        self._dirty()
        return True

    def _tracking_unavailable_reason(self):
        if self._project_blocks_tracking():
            return lf.ui.tr("capture.err_slam_project_open")
        if not self._video:
            return "Choose a video to start tracking."
        if self._metadata_future is not None or self._metadata_pending is not None:
            return "Checking camera calibration…"
        if self._metadata and len(self._metadata.get("video_tracks", [])) > 1:
            if (
                self._calibration
                or self._metadata.get("rig_calibration_path")
                or self._metadata.get("rig_extrinsics_validated", False)
                or self._metadata.get("self_calibration_supported", False)
            ):
                return ""
            return "Both lens calibrations are imported. Choose a rig calibration JSON with their fixed relative rotation and position to start tracking."
        if self._calibration:
            return ""
        if self._metadata_error:
            return self._metadata_error
        if self._metadata is None:
            return "Read the camera metadata before starting tracking."
        if self._metadata.get("tracking_calibration_ready", False):
            return ""
        return "Tracking needs a supported camera calibration. Choose a calibration JSON."

    def _preview_timestamp(self):
        return float(self._state.get("timestamp", 0.0))

    def _seek_preview(self, value):
        if not self._preview_mode:
            return
        try:
            target = float(value)
            if abs(target - self._preview_timestamp()) <= max(0.001, abs(target) * 1e-6):
                return
            self._playback.seek(target)
        except (TypeError, ValueError, RuntimeError) as error:
            self._error = str(error)
        self._dirty()

    def _preview_lens_label(self, index):
        if not self._preview_mode and self._source:
            if self._is_startup_phase():
                if self._state.get("lens_count", 1) == 2:
                    return f"Lens {index + 1} · Calibration Sampling"
                return "Calibration Sampling"
            if self._state.get("lens_count", 1) == 2:
                return f"Lens {index + 1} · Reference KF  |  Live Frame (Feature Matching)"
            return "Reference Keyframe  |  Live Frame · Feature Matching"
        fallback = f"Lens {index + 1}"
        lenses = (self._metadata or {}).get("lenses", [])
        if index >= len(lenses):
            return fallback
        lens = lenses[index]
        name = lens.get("profile_name") or lens.get("profile_id") or fallback
        model = lens.get("model") or ""
        matrix = lens.get("camera_matrix") or []
        try:
            fx, fy = float(matrix[0][0]), float(matrix[1][1])
            return f"{fallback} · {name} · f {fx:.1f}/{fy:.1f} at {lens.get('width', '?')}px"
        except (IndexError, TypeError, ValueError):
            return f"{name} · {model}" if model else str(name)

    def _toggle_preview(self):
        if self._preview_mode:
            snapshot = self._playback.snapshot()
            if snapshot.paused:
                self._playback.play()
            else:
                self._playback.pause()
        self._dirty()

    def _focus(self):
        self._set_viewport_mode("free")
        if not self._publisher.name:
            return
        lf.select_nodes([self._publisher.name])
        scene = lf.get_scene()
        camera = lf.get_camera()
        if scene is None or camera is None:
            lf.focus_selection()
            return
        world_mins = []
        world_maxs = []
        primary = scene.get_node(self._publisher.name + " Depth")
        if primary is None or not primary.visible or primary.gaussian_count == 0:
            primary = scene.get_node(self._publisher.name + " Points")
        for node in (primary, scene.get_node(self._publisher.name + " Trajectory")):
            if node is None or not node.visible or node.gaussian_count == 0:
                continue
            cloud = node.point_cloud()
            if cloud is None:
                continue
            try:
                local_bounds = lf.slam.point_bounds(cloud.means)
            except Exception:
                continue
            if not all(math.isfinite(v) for side in local_bounds for v in side):
                continue
            transform = node.world_transform
            corners = [_world_point(corner, transform) for corner in product(*zip(*local_bounds))]
            world_mins.append(tuple(min(c[i] for c in corners) for i in range(3)))
            world_maxs.append(tuple(max(c[i] for c in corners) for i in range(3)))
        if not world_mins:
            lf.focus_selection()
            return
        bmin = tuple(min(m[i] for m in world_mins) for i in range(3))
        bmax = tuple(max(m[i] for m in world_maxs) for i in range(3))
        center = tuple(0.5 * (bmin[i] + bmax[i]) for i in range(3))
        radius = max(0.25, 0.5 * math.dist(bmin, bmax))
        cur_eye = tuple(float(v) for v in camera.eye)
        cur_target = tuple(float(v) for v in camera.target)
        view_dir = tuple(cur_eye[i] - cur_target[i] for i in range(3))
        vnorm = math.sqrt(sum(v * v for v in view_dir))
        if vnorm < 1e-4:
            view_dir = (0.45, 0.72, 0.52)
            vnorm = math.sqrt(sum(v * v for v in view_dir))
        view_dir = tuple(v / vnorm for v in view_dir)
        fov_rad = math.radians(max(15.0, min(float(camera.fov), 120.0)))
        distance = max(0.5, 1.1 * radius / math.sin(fov_rad * 0.5))
        eye = tuple(center[i] + distance * view_dir[i] for i in range(3))
        up = (0.0, 1.0, 0.0) if abs(view_dir[1]) < 0.98 else (0.0, 0.0, -1.0)
        lf.set_camera(eye, center, up)
        lf.ui.request_redraw()

    def _pause(self):
        if self._preview_mode:
            self._toggle_preview()
        else:
            self._session.pause(not self._state.get("paused", False))

    def _request_session_stop(self):
        if self._stop_future is None:
            if self._stop_executor is None:
                self._stop_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slam-stop")
            self._stop_future = self._stop_executor.submit(self._session.stop)
        self._state["running"] = True
        self._state["state"] = "Stopping"
        self._dirty()

    def _stop(self):
        if self._preview_mode:
            self._playback.pause()
            self._playback.seek(0.0)
        else:
            self._request_session_stop()

    def _reconstruct_3dgs(self):
        if (
            not self._video
            or self._state.get("running")
            or self._state.get("keyframes", 0) < 2
            or self._export_future is not None
        ):
            return
        self._error = ""
        video_path = Path(self._video)
        if self._cli_output_path:
            dataset_dir = Path(self._cli_output_path)
            dataset_dir.mkdir(parents=True, exist_ok=True)
        else:
            if video_path.suffix.lower() in (".mcap", ".bag"):
                capture_root = video_path.parent.parent if video_path.parent.name == "data" else video_path.parent
                target_parent = capture_root.parent
                dataset_name = f"{capture_root.name}_slam_dataset"
            else:
                target_parent = video_path.parent
                dataset_name = f"{video_path.stem}_slam_dataset"
            candidate_dir = target_parent / dataset_name
            try:
                candidate_dir.mkdir(parents=True, exist_ok=True)
                dataset_dir = candidate_dir
            except OSError:
                dataset_dir = Path(tempfile.gettempdir()) / dataset_name
                dataset_dir.mkdir(parents=True, exist_ok=True)
        self._export_dataset_dir = dataset_dir
        if self._export_executor is None:
            self._export_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slam-export")
        frame_sel = {
            "enabled": bool(self._fs_sharp_only or self._fs_spatial or self._fs_max_frames > 0),
            "sharp_only": bool(self._fs_sharp_only),
            "min_sharpness_ratio": float(self._fs_min_sharpness_pct) / 100.0,
            "spatial_select": bool(self._fs_spatial),
            "max_overlap_pct": float(self._fs_max_overlap_pct),
            "target_max_frames": int(max(0, self._fs_max_frames)),
        }
        cancel = None
        cap_mod = getattr(lf, "capture", None)
        factory = getattr(cap_mod, "OpenCancellation", None)
        if callable(factory):
            try:
                cancel = factory()
            except Exception:
                cancel = None
        self._export_cancel = cancel
        export_kwargs = {"output_transform": self._publisher.dataset_output_transform()}
        if cancel is not None:
            import inspect
            try:
                sig = inspect.signature(self._session.export_colmap)
                accepts_cancel = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD or p.name == "cancel"
                    for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_cancel = True
            if accepts_cancel:
                export_kwargs["cancel"] = cancel
        self._export_future = self._export_executor.submit(
            self._session.export_colmap, str(dataset_dir), 4000000, frame_sel,
            **export_kwargs,
        )
        self._export_future.add_done_callback(lambda _: lf.ui.request_redraw())
        self._dirty()

    def _set_target_fps(self, value):
        try:
            fps = max(1, min(60, int(round(float(value)))))
            self._target_fps = str(fps)
        except (TypeError, ValueError):
            self._target_fps = "30"
        self._dirty()

    def _poll_export_3dgs(self):
        if self._export_future is None or not self._export_future.done():
            return
        future = self._export_future
        dataset_dir = self._export_dataset_dir
        self._export_future = None
        self._export_dataset_dir = None
        self._pending_training_dir = None
        try:
            future.result()
            if dataset_dir is not None:
                # Exit point-cloud preview and release SLAM viewport lock before loading the 3DGS dataset.
                self._set_viewport_mode("free")
                settings = lf.get_render_settings()
                if settings is not None:
                    settings.point_cloud_mode = False
                # Configure optimization params BEFORE lf.load_file snapshots them for dataset loading.
                params = lf.optimization_params()
                if params and params.has_params():
                    has_masks = (dataset_dir / "masks").is_dir() and any((dataset_dir / "masks").iterdir())
                    params.mask_mode = lf.MaskMode.IGNORE if has_masks else lf.MaskMode.NONE
                    params.gut = False
                    params.undistort = False
                    params.pose_opt = True
                    params.bg_mode = lf.BackgroundMode.SOLID_COLOR
                lf.load_file(
                    str(dataset_dir),
                    is_dataset=True,
                    min_track_length=0,
                    discard_changes=True,
                    preserve_view=True,
                )
                self._pending_training_dir = dataset_dir
        except Exception as error:
            if dataset_dir is None:
                lf.log.error(f"Camera Tracking export from the previous project failed: {error}")
                self._dirty()
                return
            self._error = str(error)
        self._dirty()

    def _choose_video(self):
        multi = getattr(lf.ui, "open_slam_capture_files_dialog", None)
        if callable(multi):
            picked = [str(p) for p in (multi() or []) if str(p).strip()]
            if not picked:
                return
            self._video = picked[0]
            self._videos = picked if len(picked) > 1 else []
        else:
            picker = getattr(lf.ui, "open_slam_capture_file_dialog", lf.ui.open_video_file_dialog)
            path = picker()
            if not path:
                return
            self._video = path
            self._videos = []
        self._calibration = ""
        self._error = ""
        self._auto_start_pending = False
        self._cli_output_path = ""
        self._request_metadata()
        self._start_preview(autoplay=False)
        self._dirty()

    def _choose_folder(self):
        path = lf.ui.open_folder_dialog()
        if path:
            self._video = path
            self._videos = []
            self._calibration = ""
            self._error = ""
            self._auto_start_pending = False
            self._cli_output_path = ""
            self._request_metadata()
            self._start_preview(autoplay=False)
            self._dirty()

    def _choose_calibration(self):
        path = lf.ui.open_json_file_dialog()
        if path:
            self._calibration = path
            self._dirty()

    def _automatic_calibration(self):
        self._calibration = ""
        self._request_metadata()
        self._dirty()

    def _set_vendor(self, value):
        value = str(value)
        if value not in ("auto", "dji", "insta360") or self._state.get("running"):
            return
        if self._vendor != value:
            self._vendor = value
            self._request_metadata()

    def _metadata_key(self):
        target = tuple(self._videos) if len(self._videos) > 1 else self._video
        return (target, self._vendor) if self._video else None

    def _request_metadata(self):
        self._metadata = None
        self._metadata_error = ""
        self._metadata_pending = self._metadata_key()
        self._dirty()

    def _poll_metadata(self):
        changed = False
        auto_start_ready = False
        current_key = self._metadata_key()
        if self._metadata_future is not None and self._metadata_future.done():
            try:
                report = self._metadata_future.result()
                if self._metadata_future_key == current_key and self._metadata_pending is None:
                    self._metadata = report
                    auto_start_ready = self._auto_start_pending
            except Exception as error:
                if self._metadata_future_key == current_key and self._metadata_pending is None:
                    self._metadata_error = str(error)
                    self._auto_start_pending = False
            self._metadata_future = None
            changed = True
        if self._metadata_future is None and self._metadata_pending is not None:
            if self._metadata_executor is None:
                self._metadata_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-metadata")
            self._metadata_future_key = self._metadata_pending
            self._metadata_pending = None
            target, vendor = self._metadata_future_key
            arg = list(target) if isinstance(target, tuple) else target
            self._metadata_future = self._metadata_executor.submit(lf.slam.inspect_recording, arg, vendor)
            self._metadata_future.add_done_callback(lambda _: lf.ui.request_redraw())
            changed = True
        if auto_start_ready and self._auto_start_pending and not self._state.get("running", False):
            self._auto_start_pending = False
            self._start()
            changed = True
        if changed:
            self._dirty()
        return changed

    def _metadata_detail(self):
        if self._metadata_future is not None or self._metadata_pending is not None:
            return "Reading camera metadata…"
        if self._metadata_error:
            return self._metadata_error
        if self._metadata:
            product = self._metadata.get("product", "")
            status = self._metadata.get("status", "")
            return f"{product} · {status}" if product else status
        return "Choose Auto, DJI or Insta360 to use embedded camera information."

    def _state_label(self):
        return "Paused" if self._state.get("paused") else self._state.get("state", "Ready")

    def _calibration_detail(self):
        if self._preview_mode:
            lenses = (self._metadata or {}).get("lenses", [])
            if not lenses:
                return "No usable lens calibration imported" if self._metadata else "Reading lens calibration…"
            if any(not lens.get("assignment_verified", False) for lens in lenses):
                return "Embedded lens profiles imported · Lens assignment and rig geometry need validation"
            return "Embedded camera calibration imported"
        text = self._state.get("calibration_source", "Supports perspective and fisheye calibration.")
        if self._state.get("centered_principal_point"):
            text += " · Principal point assumed at image center"
        return text

    def _stats(self):
        if self._preview_mode:
            s = self._playback.snapshot()
            if s.lens_count == 2:
                return f"Two lenses · Same source clock · Pair difference {s.pair_skew_ns / 1e6:.3f} ms"
            return "Single lens" if s.lens_count == 1 else "Opening camera images…"
        if self._is_startup_phase():
            state = str(self._state.get("state", ""))
            if "calibrat" in state.lower():
                return "Dual-fisheye self-calibration in progress"
            return "Preparing camera streams and tracker"
        s = self._state
        if s.get("lens_count") == 2:
            inliers = s.get("lens_inliers", [0, 0])
            return f"{inliers[0]}/{inliers[1]} inl · {s.get('map_points', 0):,} pts · {s.get('keyframes', 0)} pairs"
        return f"{s.get('inliers', 0)} inl · {s.get('map_points', 0):,} pts · {s.get('keyframes', 0)} KFs · {s.get('image_rmse', 0):.2f} px"

    def _depth_label(self):
        s = self._state
        if self._is_startup_phase():
            depth_msg = s.get("depth_message", "")
            if depth_msg:
                return depth_msg
            return "3D map and live cameras appear in the viewport once tracking starts"
        if self._no_dense:
            return f"{s.get('tracked_frames', 0)} / {s.get('frames', 0)} frames tracked · {s.get('keyframes', 0)} keyframes · {s.get('map_points', 0):,} map points"
        published = self._published
        revision = published.get("displayed_surface_revision", 0)
        if revision:
            completed = published.get("displayed_surface_completed_ns", 0)
            age = max(0, (monotonic_ns() - completed) / 1e9) if completed else None
            parts = [f"Surface {revision} · {published.get('displayed_surface_points', 0):,} points"]
            if age is not None and s.get("running"):
                parts.append(f"last update {age:.1f} s ago")
            if s.get("depth_surface_stale"):
                parts.append("map correction pending")
            pending = s.get("depth_pending_views", 0)
            if pending:
                parts.append(f"{pending} views pending")
            return " · ".join(parts)
        if s.get("depth_surface_stale") and s.get("depth_points"):
            return "Updating surfaces after map correction…" if s.get("running") else "Showing the last complete surface map"
        if s.get("depth_points"):
            return f"{s['depth_points']:,} surface points · {s.get('depth_accepted', 0)} checked views"
        if s.get("running") and self._live_dense:
            return "Reconstructing surfaces as overlapping views become available…"
        if self._live_dense:
            return "Surfaces update during tracking"
        return "Surfaces reconstruct when tracking finishes"

    def _timing(self):
        if self._preview_mode:
            s = self._playback.snapshot()
            return f"{s.timestamp:.2f} / {s.duration:.2f} s · {s.lens_count} lens" + ("es" if s.lens_count != 1 else "")
        if self._is_startup_phase():
            pct = max(0.0, min(100.0, float(self._state.get("startup_progress", 0.0) or 0.0) * 100.0))
            elapsed = max(0.0, monotonic() - self._start_time) if self._start_time > 0.0 else 0.0
            return f"{pct:.0f}% · {elapsed:.1f} s elapsed"
        s = self._state
        return f"{s.get('timestamp', 0):.1f}/{s.get('duration', 0):.1f}s · {s.get('tracked_frames', 0)}/{s.get('frames', 0)} trk · map {self._published.get('displayed_map_version', 0)} · {s.get('processing_ms', 0):.0f} ms/f"
