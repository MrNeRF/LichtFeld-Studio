# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture Studio controller: unified Source -> Range -> Mask -> SLAM -> Train workflow."""

from __future__ import annotations

import bisect
import math
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import lichtfeld as lf

from ..rml_keys import native_key
from . import masks as mk
from . import preferences as prefs

STAGES = ("Source", "Range", "Mask", "SLAM", "Train")
SLAM_STEPS = (
    ("Tracking", ("initializing", "tracking")),
    ("Closing loops", ("loop_closure",)),
    ("Refining poses", ("refining",)),
    ("Colouring cloud", ("colorizing",)),
)
SCENE_PUBLISH_INTERVAL_S = 0.25
PREVIEW_NODE = "Capture preview"
PATH_NODE = "Capture path"
TRAIN_ITERATIONS = 30000

DOCK_HEIGHT_RANGE = 260.0
DOCK_HEIGHT_MASK = 280.0
DOCK_HEIGHT_MATCH = 290.0


def fmt_clock(seconds: float, tenths: bool = True) -> str:
    seconds = max(0.0, float(seconds))
    m = int(seconds // 60)
    s = seconds - 60 * m
    return f"{m:02d}:{s:04.1f}" if tenths else f"{m:02d}:{int(s):02d}"


def fmt_bytes(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f} GB"
    if n >= 1_000_000:
        return f"{n / 1e6:.0f} MB"
    if n >= 1_000:
        return f"{n / 1e3:.0f} KB"
    return f"{n} B"


def fmt_capture_date(iso_text: str) -> str:
    text = (iso_text or "").strip()
    if not text:
        return ""
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.strftime("%-d %b %Y, %H:%M")
    except Exception:
        return text[:16]


def dataset_to_view(p) -> tuple[float, float, float]:
    return (float(p[0]), -float(p[1]), -float(p[2]))


def _rgb255(c) -> tuple[int, int, int]:
    return tuple(int(round(255.0 * float(v))) for v in c[:3])


def _smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _interp1d(xs: list[float], ys: list[float], x: float) -> float:
    if not xs:
        return 0.0
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    idx = bisect.bisect_right(xs, x)
    if idx <= 0:
        return ys[0]
    if idx >= len(xs):
        return ys[-1]
    x0, x1 = xs[idx - 1], xs[idx]
    span = x1 - x0
    if span <= 1e-12:
        return ys[idx]
    return ys[idx - 1] + (ys[idx] - ys[idx - 1]) * ((x - x0) / span)


def _work_root() -> str:
    root = os.environ.get("LFS_RESOLVED_CACHE_DIR") or os.environ.get("LFS_HOME")
    if root:
        d = (
            os.path.join(root, "cache", "capture_studio")
            if root == os.environ.get("LFS_HOME")
            else os.path.join(root, "capture_studio")
        )
    else:
        d = os.path.join(tempfile.gettempdir(), "lichtfeld_capture_studio")
    os.makedirs(d, exist_ok=True)
    return d


def _default_export_dir(capture_path: str) -> str:
    override = os.environ.get("LFS_CAPTURE_EXPORT_DIR", "").strip()
    p = Path(capture_path)
    if p.is_file() and p.suffix.lower() == ".mcap":
        capture_root = p.parent.parent if p.parent.name == "data" else p.parent
        dataset_name = f"{capture_root.name}_capture_dataset"
        target_parent = capture_root.parent
    elif p.is_dir():
        dataset_name = f"{p.name}_capture_dataset"
        target_parent = p.parent
    else:
        dataset_name = f"{p.stem}_capture_dataset"
        target_parent = p.parent

    if override:
        base = Path(override) / dataset_name
        base.mkdir(parents=True, exist_ok=True)
        return str(base)

    candidate = target_parent / dataset_name
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        return str(candidate)
    except OSError:
        fallback = Path(_work_root()) / "exports" / dataset_name
        fallback.mkdir(parents=True, exist_ok=True)
        return str(fallback)


class CameraDirector:
    """Eased viewport moves and gentle orbits in visualizer (Y-up) coordinates."""

    def __init__(self):
        self.mode = "idle"  # idle | tween | orbit | chase
        self.tween = None
        self.orbit = None
        self.commanded = None

    @staticmethod
    def _current():
        cam = lf.get_camera()
        if cam is None:
            return None
        return tuple(map(float, cam.eye)), tuple(map(float, cam.target))

    def user_moved(self) -> bool:
        if self.commanded is None:
            return False
        cur = self._current()
        if cur is None:
            return False
        eye, tgt = cur
        ce, ct = self.commanded
        eps = max(0.02, 0.004 * math.dist(ce, ct))
        return math.dist(eye, ce) > eps or math.dist(tgt, ct) > eps

    def tween_to(self, eye, target, duration: float = 1.6, then_orbit=None) -> None:
        cur = self._current()
        if cur is None:
            return
        self.tween = (time.monotonic(), duration, cur[0], cur[1], tuple(eye), tuple(target), then_orbit)
        self.mode = "tween"
        self.commanded = None

    def start_orbit(self, center, radius: float, elevation_deg: float,
                    azimuth_deg: float, deg_per_s: float) -> None:
        self.orbit = dict(
            center=tuple(center),
            radius=float(radius),
            elev=math.radians(elevation_deg),
            az=math.radians(azimuth_deg),
            w=math.radians(deg_per_s),
            t=time.monotonic(),
        )
        self.mode = "orbit"

    @staticmethod
    def orbit_pose(center, radius: float, elev: float, az: float):
        eye = (
            center[0] + radius * math.cos(elev) * math.sin(az),
            center[1] + radius * math.sin(elev),
            center[2] + radius * math.cos(elev) * math.cos(az),
        )
        return eye, center

    def update(self) -> bool:
        if self.mode in ("idle", "chase"):
            return False
        if self.commanded is not None and self.user_moved():
            self.mode = "idle"
            self.commanded = None
            return False
        now = time.monotonic()
        if self.mode == "tween":
            t0, dur, e0, g0, e1, g1, then_orbit = self.tween
            u = _smooth((now - t0) / max(1e-3, dur))
            eye = tuple(e0[i] + (e1[i] - e0[i]) * u for i in range(3))
            tgt = tuple(g0[i] + (g1[i] - g0[i]) * u for i in range(3))
            self._set(eye, tgt)
            if u >= 1.0:
                if then_orbit:
                    self.start_orbit(**then_orbit)
                else:
                    self.mode = "idle"
            return True
        if self.mode == "orbit":
            o = self.orbit
            az = o["az"] + o["w"] * (now - o["t"])
            eye, tgt = self.orbit_pose(o["center"], o["radius"], o["elev"], az)
            self._set(eye, tgt)
            return True
        return False

    def _set(self, eye, tgt) -> None:
        lf.set_camera(eye, tgt, (0.0, 1.0, 0.0))
        cur = self._current()
        self.commanded = cur if cur is not None else (eye, tgt)


class CaptureStudio:
    """Unified Capture Studio state machine driving rail, timeline dock, and HUD."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="capture-studio")
        self._scrub_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture-scrub")
        self._posted: list[Any] = []
        self._frame_lock = threading.Lock()
        self._pending_frame_idx: int | None = None
        self._ready_frame: tuple[int, lf.Tensor | None, lf.Tensor | None] | None = None
        self._frame_worker_busy = False
        self.camera = CameraDirector()
        self.rail_handle = None
        self.timeline_handle = None
        self.timeline_doc = None
        self.rail_doc = None
        self._registered_hooks = False
        self._last_tick = 0.0
        self._last_toggle = 0.0
        self._last_mask_key = 0.0
        self._pointer_in_timeline = False
        self._cli_output_path = ""
        self._auto_start_after_load = False
        self._initial_stage_after_load = 1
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

    def reset(self) -> None:
        self.capture_path = ""
        self.resolved_slam_path = ""
        self.stage = 1
        self.status = {1: "empty", 2: "locked", 3: "locked", 4: "locked", 5: "locked"}
        self.source = None
        self.source_kind = ""
        self.metadata: dict[str, Any] = {}
        self.lenses: list[dict[str, Any]] = []
        self.lens_count = 1
        self.is_fisheye = False
        self.frame_count = 0
        self.duration = 0.0
        self.frame_times: list[float] = []
        self.odometry: dict[str, Any] | None = None
        self.sharpness: list[float] = []
        self.report: dict[str, Any] = {}
        self.error = ""
        self.loading = False
        self._jobs: dict[str, Any] = {}
        self.preview_cloud = False
        self.preview_bounds = None
        self.preview_point_count = 0
        self.playhead = 0.0
        self.frame = 0
        self.displayed: tuple[int, lf.Tensor | None, lf.Tensor | None] = (-1, None, None)

        # Canonical CaptureRange
        self.capture_range = lf.capture.CaptureRange()
        self.range_in = 0.0
        self.range_out = 0.0
        self.excluded: list[tuple[float, float]] = []
        self.suggestion: tuple[float, float] | None = None
        self.suggestion_accepted = False
        self.density = "all"

        # Stage 2 frame extraction
        self.export_frames_future = None
        self.export_frames_status = ""

        # Timeline dock state
        self.timeline_mode = "range"
        self.timeline_visible = True
        self._applied_timeline: bool | None = None
        self._applied_dock_height: float | None = None
        self.lanes_rev = 0
        self.range_rev = 0
        self.wells_rev = 0

        # Unified Mask state (Stage 3) — all masks are CPU uint8 lf.Tensors
        self.mask_show = True
        self.mask_alpha = 0.55
        self.mask_presets = {"circle": True, "rim": True, "operator": False}
        self.circles: list[lf.Tensor | None] = [None, None]
        self.occluders: list[lf.Tensor | None] = [None, None]
        self.sam_single: dict[tuple[int, int], lf.Tensor] = {}
        self.sam = mk.SamBridge(os.path.join(_work_root(), "sam_frames"))
        self.sam_points: dict[tuple[int, int], list[tuple[float, float, bool]]] = {}
        self.sam_boxes: dict[tuple[int, int], tuple[float, float, float, float]] = {}
        self.sam_seed_lens: int | None = None
        self.sam_seed_frame: int | None = None
        self.mask_range_jobs: dict[int, Any] = {}
        self.mask_range_status: dict[str, Any] = {}
        self._active_range_job_lens: int | None = None
        self.coverage = [
            {"rim": 0.0, "paint": 0.0, "sam": 0.0, "masked": 0.0},
            {"rim": 0.0, "paint": 0.0, "sam": 0.0, "masked": 0.0},
        ]
        self.mask_tool = "sam"
        self.brush_px = 16.0
        self.paint_scope = "static"
        self.static_paint: list[lf.Tensor | None] = [None, None]
        self.frame_add: dict[tuple[int, int], lf.Tensor] = {}
        self.frame_erase: dict[tuple[int, int], lf.Tensor] = {}
        self.brush_cursor: tuple[int, float, float] | None = None
        self._stroke = None
        self._last_cov = 0.0
        self._last_cursor = 0.0

        # SLAM state (Stage 4)
        self.session = None
        self.publisher = None
        self.snap: dict[str, Any] = {}
        self.slam_phase = "ready"
        self.slam_revision = -1
        self.next_publish = 0.0
        self.match_images: list[Any] = [None, None]
        self.match_rev = 0
        self.kf_marks: list[tuple[float, int]] = []
        self.loop_marks: list[float] = []
        self.last_loops = 0
        self.slam_t0 = 0.0
        self.finished_at = 0.0
        self.track_done_at = 0.0
        self.collapse_state = "none"
        self._advanced = False
        self.chase = None
        self.render_mode_set = False
        self.voxel_unit = None
        self.peak: dict[str, int] = {}
        self.shown: dict[str, Any] = {}
        self.show_visuals = False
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
        }
        self.cutaway_mode = "auto"

        # Stage 5 Handoff (switches straight into regular Training tab)
        self.handoff_phase = "locked"
        self.dataset_dir = ""
        self.export_future = None
        self.samples: list[dict[str, Any]] = []
        self.disabled_cameras: list[str] = []
        self.handoff_counts: dict[str, Any] = {}
        self.handoff_t = 0.0
        self.settle: dict[str, Any] | None = None
        self.final_bounds = None
        self.dirty = True

    def touch(self, rail: bool = True, timeline: bool = True) -> None:
        self.dirty = True
        if rail and self.rail_handle is not None:
            self.rail_handle.dirty_all()
        if timeline and self.timeline_handle is not None:
            self.timeline_handle.dirty_all()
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
            if p.is_dir():
                cand = p / "Preview.jpg"
                if cand.is_file():
                    thumb = str(cand)
            rows.append({
                "path": path,
                "name": p.name or path,
                "meta": "Folder" if p.is_dir() else p.suffix.lstrip(".").upper() or "Capture",
                "thumb": thumb,
            })
        return rows

    def pick_folder(self) -> None:
        path = lf.ui.open_folder_dialog()
        if path:
            self.open(path)

    def pick_file(self) -> None:
        picker = getattr(lf.ui, "open_slam_capture_file_dialog", lf.ui.open_video_file_dialog)
        path = picker()
        if path:
            self.open(path)

    def open(self, path: str, *, initial_stage: int = 1, auto_start: bool = False,
             output_path: str = "") -> None:
        if self.session is not None and self.snap.get("running"):
            self.stop_slam()
        self.ensure_hooks()
        self.close_capture()
        norm = os.path.abspath(str(path))
        if not os.path.exists(norm):
            self.error = lf.ui.tr("capture.err_not_found").format(path=norm)
            self.status[1] = "error"
            self.touch()
            return
        self.capture_path = norm
        self._cli_output_path = str(output_path or "")
        self._auto_start_after_load = bool(auto_start)
        self._initial_stage_after_load = int(max(1, min(4, initial_stage)))
        self.stage = 1
        self.status[1] = "busy"
        self.loading = True
        self.timeline_visible = True
        self.timeline_mode = "range"
        prefs.record_recent_capture(norm)

        try:
            lf.ui.set_main_panel_active_tab("lfs.capture_rail")
            lf.ui.set_panel_enabled("lfs.capture_timeline", True)
            lf.ui.set_bottom_dock_collapsed(False)
            lf.ui.activate_bottom_dock_tab("lfs.capture_timeline")
            lf.ui.set_bottom_dock_height(DOCK_HEIGHT_RANGE, 0)
            self._applied_timeline = True
            self._applied_dock_height = DOCK_HEIGHT_RANGE
        except Exception:
            pass

        def _open_job():
            src = lf.capture.open(norm)
            meta = src.metadata() or {}
            lenses = src.lenses() or []
            times = [float(t) for t in src.frame_times(0)]
            odo = src.odometry()
            if odo is not None:
                odo["times_s"] = [float(t) for t in odo.get("times_s", [])]
                odo["speeds_mps"] = [float(v) for v in odo.get("speeds_mps", [])]
                odo["positions_dataset"] = [tuple(map(float, p)) for p in odo.get("positions_dataset", [])]
            img0 = src.read_preview(0, 0, mk.PREVIEW_PX)
            img1 = src.read_preview(1, 0, mk.PREVIEW_PX) if src.lens_count > 1 else None
            resolved = norm
            try:
                resolved = lf.slam.resolve_capture_path(norm) or norm
            except Exception:
                pass
            rep = {}
            try:
                rep = lf.slam.inspect_recording(resolved) or {}
            except Exception:
                pass
            return src, meta, lenses, times, odo, (img0, img1), resolved, rep

        fut = self.pool.submit(_open_job)
        fut.add_done_callback(lambda _f: lf.ui.request_redraw())
        self._jobs["open"] = fut
        self.touch()

    def _start_background_analysis(self) -> None:
        src = self.source
        if src is None:
            return
        if src.has_preview_point_cloud:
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

        def _analysis_job():
            if self.is_fisheye and self.frame_count >= 16:
                occ = list(lf.capture.estimate_rim_occluders(src, mk.PREVIEW_PX, 20))
                def _apply_occ(occ_val=occ):
                    self.occluders = occ_val
                    self._update_coverage()
                    self.wells_rev += 1
                    self.touch()
                self.post(_apply_occ)
            stride = max(1, src.frame_count(0) // 48)
            sharp = [float(v) for v in src.compute_sharpness(0, 160, stride)]
            return sharp

        afut = self.pool.submit(_analysis_job)
        afut.add_done_callback(lambda _f: lf.ui.request_redraw())
        self._jobs["analysis"] = afut

    def _poll_jobs(self) -> bool:
        changed = False
        job = self._jobs.get("open")
        if job is not None and job.done():
            self._jobs.pop("open")
            try:
                src, meta, lenses, times, odo, first, resolved, rep = job.result()
                self.source = src
                self.source_kind = str(src.kind).split(".")[-1].lower()
                self.metadata = meta
                self.lenses = lenses
                self.lens_count = max(1, int(src.lens_count))
                self.is_fisheye = any(bool(l.get("is_fisheye", False)) for l in lenses)
                self.frame_count = int(src.frame_count(0))
                self.duration = float(src.duration)
                self.frame_times = times
                self.odometry = odo
                self.resolved_slam_path = resolved
                self.report = rep
                self.capture_range = lf.capture.CaptureRange()
                self.capture_range.reset(self.duration)
                self._sync_range_fields()
                if odo is not None and odo.get("at_rest_spans"):
                    a, b = odo["at_rest_spans"][0]
                    self.suggestion = (float(a), float(b))
                self.displayed = (0, first[0], first[1])
                self.mask_presets["circle"] = self.is_fisheye
                self.mask_presets["rim"] = self.is_fisheye
                for lens in range(min(2, self.lens_count)):
                    L = lenses[lens] if lens < len(lenses) else None
                    frame_t = first[lens]
                    fh, fw = (int(frame_t.shape[0]), int(frame_t.shape[1])) if frame_t is not None else (mk.PREVIEW_PX, mk.PREVIEW_PX)
                    if L is not None and L.get("is_fisheye", False):
                        self.circles[lens] = mk.lens_circle(
                            float(L["cx"]), float(L["cy"]), int(L["width"]), int(L["height"]), fw, fh
                        )
                    else:
                        self.circles[lens] = lf.Tensor.full([fh, fw], 255.0, dtype="uint8", device="cpu")
                self._update_coverage()
                self.wells_rev += 1
                self.lanes_rev += 1
                self.range_rev += 1
                self.loading = False
                self.status[1] = "done"
                for s in (2, 3, 4):
                    self.status[s] = "ready"
                self._start_background_analysis()
                if self._initial_stage_after_load > 1:
                    self.open_stage(self._initial_stage_after_load)
                if self._auto_start_after_load:
                    self._auto_start_after_load = False
                    self.start_slam()
            except Exception as error:
                self.loading = False
                self.error = lf.ui.tr("capture.err_open_failed").format(error=error)
                self.status[1] = "error"
            changed = True

        job = self._jobs.get("cloud")
        if job is not None and job.done():
            self._jobs.pop("cloud")
            try:
                res = job.result()
                if res is not None:
                    pos_t, col_t, bounds = res
                    self._show_device_preview(pos_t, col_t, bounds)
            except Exception as error:
                self.error = lf.ui.tr("capture.err_preview_unavailable").format(error=error)
            changed = True

        job = self._jobs.get("analysis")
        if job is not None and job.done():
            self._jobs.pop("analysis")
            try:
                self.sharpness = job.result()
                self.lanes_rev += 1
            except Exception:
                pass
            changed = True

        if self.export_frames_future is not None and self.export_frames_future.done():
            fut, self.export_frames_future = self.export_frames_future, None
            try:
                res = fut.result()
                n = int(res.get("written_frames", 0))
                out = res.get("output_dir", "")
                self.export_frames_status = f"Exported {n:,} frames to {out}"
            except Exception as error:
                self.export_frames_status = f"Frame export failed: {error}"
            changed = True

        return changed

    def _show_device_preview(self, pos_t: lf.Tensor, col_t: lf.Tensor, bounds) -> None:
        scene = lf.get_scene()
        if scene is None:
            return
        for name in (PREVIEW_NODE, PATH_NODE):
            if scene.get_node(name) is not None:
                scene.remove_node(name)
        scene.add_point_cloud(PREVIEW_NODE, pos_t, col_t)
        self.preview_point_count = int(pos_t.shape[0])
        if self.odometry is not None and len(self.odometry["positions_dataset"]) >= 2:
            pts = self.odometry["positions_dataset"]
            rgb = list(_rgb255(self.palette()["primary"]))
            ribbon = lf.capture.build_path_ribbon(pts, rgb, 40000)
            if ribbon is not None:
                p_t, c_t = ribbon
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
            settings.voxel_size = 0.0045
            settings.focal_length_mm = 35.0
        if bounds is not None:
            self.frame_bounds(bounds, azimuth=215.0, elevation=46.0, fill=0.95, duration=2.0, orbit=True)

    def frame_bounds(self, bounds, azimuth: float = 215.0, elevation: float = 35.0,
                     fill: float = 0.9, duration: float = 1.8,
                     orbit: bool = False, deg_per_s: float = 2.2) -> None:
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

    def close_capture(self) -> None:
        self.cancel_mask_range()
        self.sam.close()
        scene = lf.get_scene()
        if scene is not None:
            for name in (PREVIEW_NODE, PATH_NODE):
                if scene.get_node(name) is not None:
                    scene.remove_node(name)
        handles = (self.rail_handle, self.timeline_handle, self.timeline_doc, self.rail_doc)
        self.reset()
        self.rail_handle, self.timeline_handle, self.timeline_doc, self.rail_doc = handles

    # ------------------------------------------------------------------ Stage Navigation
    def open_stage(self, n: int) -> None:
        n = int(n)
        if self.status.get(n) == "locked":
            return
        if self.slam_phase in ("starting", "running", "finishing") and n in (1, 2, 3):
            return
        prev = self.stage
        self.stage = n
        if n == 3:
            self.set_timeline_mode("mask")
        elif n in (1, 2):
            self.set_timeline_mode("range")
        elif n == 4 and self.slam_phase in ("starting", "running"):
            self.set_timeline_mode("match")
        if prev == 3 and n != 3:
            self.sam.close()
        self.touch()

    def set_timeline_mode(self, mode: str) -> None:
        if mode != self.timeline_mode:
            self.timeline_mode = mode
            self.wells_rev += 1
            self.lanes_rev += 1
            target_h = (
                DOCK_HEIGHT_MASK if mode == "mask"
                else (DOCK_HEIGHT_MATCH if mode == "match" else DOCK_HEIGHT_RANGE)
            )
            if self.timeline_visible and self._applied_dock_height != target_h:
                self._applied_dock_height = target_h
                try:
                    lf.ui.set_bottom_dock_height(target_h, 220)
                except Exception:
                    pass
            self.touch()

    # ------------------------------------------------------------------ Stage 2: Range & Frame Seek
    def _sync_range_fields(self) -> None:
        self.capture_range.normalize(self.duration)
        self.range_in = float(self.capture_range.in_time)
        self.range_out = float(self.capture_range.out_time if self.capture_range.out_time >= 0.0 else self.duration)
        self.excluded = [(float(sp.start), float(sp.end)) for sp in self.capture_range.excluded_spans]
        self.range_rev += 1
        self.lanes_rev += 1

    def request_frame_decode(self, idx: int) -> None:
        if self.source is None or self.frame_count <= 0:
            return
        idx = max(0, min(self.frame_count - 1, int(idx)))
        with self._frame_lock:
            self._pending_frame_idx = idx
            if self._frame_worker_busy:
                return
            self._frame_worker_busy = True
        fut = self._scrub_pool.submit(self._drain_frame_decode)
        fut.add_done_callback(lambda _f: lf.ui.request_redraw())

    def _drain_frame_decode(self) -> None:
        while True:
            with self._frame_lock:
                idx = self._pending_frame_idx
                self._pending_frame_idx = None
                if idx is None:
                    self._frame_worker_busy = False
                    return
            src = self.source
            if src is None:
                continue
            try:
                img0 = src.read_preview(0, idx, mk.PREVIEW_PX)
                img1 = src.read_preview(1, idx, mk.PREVIEW_PX) if src.lens_count > 1 else None
                with self._frame_lock:
                    self._ready_frame = (idx, img0, img1)
            except Exception:
                pass

    def seek(self, seconds: float) -> None:
        if self.source is None or self.frame_count <= 0:
            return
        self.playhead = float(max(0.0, min(self.duration, seconds)))
        idx = int(self.source.nearest_frame(0, self.playhead))
        if idx != self.frame:
            self.frame = idx
            self.request_frame_decode(idx)
            if self.stage == 3:
                self._update_coverage()
                self.wells_rev += 1
        self.touch(rail=False)

    def step(self, delta: int) -> None:
        if self.source is None or self.frame_count <= 0:
            return
        idx = max(0, min(self.frame_count - 1, self.frame + int(delta)))
        self.frame = idx
        self.playhead = float(self.frame_times[idx]) if idx < len(self.frame_times) else 0.0
        self.request_frame_decode(idx)
        if self.stage == 3:
            self._update_coverage()
            self.wells_rev += 1
        self.touch()

    def set_in(self, seconds: float) -> None:
        self.capture_range.set_in(float(seconds), self.duration)
        self._sync_range_fields()
        self.touch()

    def set_out(self, seconds: float) -> None:
        self.capture_range.set_out(float(seconds), self.duration)
        self._sync_range_fields()
        self.touch()

    def exclude_span(self, start_s: float, end_s: float) -> None:
        self.capture_range.exclude_span(float(start_s), float(end_s), self.duration)
        self._sync_range_fields()
        self.touch()

    def exclude_around_playhead(self, half_width_s: float = 2.0) -> None:
        if self.duration <= 0.0:
            return
        a = max(self.range_in, self.playhead - half_width_s)
        b = min(self.range_out, self.playhead + half_width_s)
        if b > a:
            self.exclude_span(a, b)

    def reset_range(self) -> None:
        self.capture_range.reset(self.duration)
        self.suggestion_accepted = False
        self.density = "all"
        self.capture_range.density = lf.capture.CaptureDensityMode.ALL
        self._sync_range_fields()
        self.touch()

    def accept_suggestion(self) -> None:
        if self.suggestion is None or self.suggestion_accepted:
            return
        a, b = self.suggestion
        self.capture_range.exclude_span(a, b, self.duration)
        self.suggestion_accepted = True
        self._sync_range_fields()
        self.touch()

    def restore_excluded(self) -> None:
        if self.suggestion is not None:
            a, b = self.suggestion
            self.capture_range.restore_span(a, b)
        self.suggestion_accepted = False
        self._sync_range_fields()
        self.touch()

    def set_density(self, mode: str) -> None:
        self.density = mode
        if mode == "every2":
            self.capture_range.density = lf.capture.CaptureDensityMode.EVERY_NTH
            self.capture_range.every_n = 2
        elif mode == "distance":
            self.capture_range.density = lf.capture.CaptureDensityMode.BY_DISTANCE
            self.capture_range.min_distance_m = 0.5
        else:
            self.capture_range.density = lf.capture.CaptureDensityMode.ALL
        self._sync_range_fields()
        self.touch()

    def kept_indices(self) -> list[int]:
        if self.frame_count <= 0 or not self.frame_times:
            return []
        positions = []
        if self.density == "distance" and self.odometry and self.odometry.get("times_s"):
            ot = self.odometry["times_s"]
            op = self.odometry["positions_dataset"]
            ox = [p[0] for p in op]
            oy = [p[1] for p in op]
            oz = [p[2] for p in op]
            positions = [
                (_interp1d(ot, ox, t), _interp1d(ot, oy, t), _interp1d(ot, oz, t))
                for t in self.frame_times
            ]
        sharp = list(self.sharpness) if len(self.sharpness) == len(self.frame_times) else []
        return [int(i) for i in self.capture_range.select_frame_indices(self.frame_times, positions, [], sharp)]

    def kept_count(self) -> int:
        return len(self.kept_indices())

    def kept_set(self) -> set[int]:
        return set(self.kept_indices())

    def export_frames(self, output_dir: str | None = None) -> None:
        if self.source is None or self.export_frames_future is not None:
            return
        if not output_dir:
            output_dir = lf.ui.open_folder_dialog()
        if not output_dir:
            return
        src = self.source
        rng = lf.capture.CaptureRange()
        rng.in_time = self.capture_range.in_time
        rng.out_time = self.capture_range.out_time
        rng.excluded_spans = list(self.capture_range.excluded_spans)
        rng.density = self.capture_range.density
        rng.every_n = self.capture_range.every_n
        rng.min_distance_m = self.capture_range.min_distance_m
        self.export_frames_status = "Exporting frames…"
        fut = self.pool.submit(src.export_frames, rng, str(output_dir), "jpg", 95)
        fut.add_done_callback(lambda _f: lf.ui.request_redraw())
        self.export_frames_future = fut
        self.touch()

    # ------------------------------------------------------------------ Stage 3: Unified Masking
    def _lens_shape(self, lens: int) -> tuple[int, int]:
        frame = self.displayed[1] if lens == 0 else self.displayed[2]
        if frame is not None:
            return int(frame.shape[0]), int(frame.shape[1])
        c = self.circles[lens] if lens < len(self.circles) else None
        if c is not None:
            return int(c.shape[0]), int(c.shape[1])
        return (mk.PREVIEW_PX, mk.PREVIEW_PX)

    def sam_mask_for(self, lens: int, frame_idx: int) -> lf.Tensor | None:
        if not self.mask_presets.get("operator", True):
            return None
        h, w = self._lens_shape(lens)
        job = self.mask_range_jobs.get(lens)
        if job is not None:
            pm = job.preview_mask(int(frame_idx))
            if pm is not None:
                return mk.valid_to_masked(pm, h, w)
        return self.sam_single.get((lens, frame_idx))

    def user_paint(self, lens: int, frame_idx: int) -> lf.Tensor | None:
        st = self.static_paint[lens] if lens < len(self.static_paint) else None
        add = self.frame_add.get((lens, frame_idx))
        erase = self.frame_erase.get((lens, frame_idx))
        if st is None and add is None:
            return None
        h, w = self._lens_shape(lens)
        return lf.capture.combine_paint_masked_u8(h, w, st, add, erase)

    def has_static_paint(self) -> bool:
        return any(mk.any_nonzero(p) for p in self.static_paint)

    def has_frame_paint(self) -> bool:
        return any(mk.any_nonzero(m) for m in self.frame_add.values()) or any(
            mk.any_nonzero(m) for m in self.frame_erase.values()
        )

    def tracked_mask_count(self) -> int:
        total = 0
        for job in self.mask_range_jobs.values():
            try:
                total += len(job.mask_paths())
            except Exception:
                pass
        return total

    def per_frame_mask_keys(self) -> set[tuple[int, int]]:
        keys = {k for k, v in self.frame_add.items() if mk.any_nonzero(v)}
        if self.mask_presets.get("operator", False):
            keys |= {k for k, v in self.sam_single.items() if mk.any_nonzero(v)}
        return keys

    def mask_range_coverage_entries(self) -> list[dict[str, Any]]:
        lens = self._active_range_job_lens
        if lens is None and self.mask_range_jobs:
            lens = next(iter(self.mask_range_jobs.keys()))
        job = self.mask_range_jobs.get(lens) if lens is not None else None
        if job is None:
            return []
        try:
            return list(job.coverage())
        except Exception:
            return []

    def _update_coverage(self) -> None:
        for lens in range(min(2, self.lens_count)):
            h, w = self._lens_shape(lens)
            circ = self.circles[lens] if self.mask_presets.get("circle", True) else None
            occ = self.occluders[lens] if self.mask_presets.get("rim", False) else None
            op = self.sam_mask_for(lens, self.frame)
            pnt = self.user_paint(lens, self.frame)
            self.coverage[lens] = mk.coverage(h, w, circ, occ, op, pnt)

    def set_mask_tool(self, tool: str) -> None:
        if tool not in ("sam", "box", "paint", "erase"):
            return
        self.mask_tool = tool
        if tool not in ("paint", "erase"):
            self.brush_cursor = None
        self.wells_rev += 1
        self.touch()

    def set_paint_scope(self, scope: str) -> None:
        if scope in ("static", "frame"):
            self.paint_scope = scope
            self.touch()

    def set_brush_px(self, px: float) -> None:
        self.brush_px = float(max(4.0, min(48.0, px)))
        self.wells_rev += 1
        self.touch(timeline=False)

    def clear_paint(self) -> None:
        if self.paint_scope == "static":
            self.static_paint = [None, None]
        else:
            for lens in range(2):
                self.frame_add.pop((lens, self.frame), None)
                self.frame_erase.pop((lens, self.frame), None)
        self._update_coverage()
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()

    def clear_sam(self) -> None:
        self.cancel_mask_range()
        self.sam.close()
        self.sam_points.clear()
        self.sam_boxes.clear()
        self.sam_single.clear()
        self.mask_range_jobs.clear()
        self.mask_range_status = {}
        self.sam_seed_lens = None
        self.sam_seed_frame = None
        self.mask_presets["operator"] = False
        self._update_coverage()
        self.wells_rev += 1
        self.lanes_rev += 1
        self.touch()

    def _stamp(self, lens: int, p0: tuple[float, float], p1: tuple[float, float]) -> None:
        h, w = self._lens_shape(lens)
        clip = self.circles[lens] if self.mask_presets.get("circle", True) else None
        erase = self.mask_tool == "erase"
        if self.paint_scope == "static":
            buf = self.static_paint[lens]
            if buf is None or int(buf.shape[0]) != h or int(buf.shape[1]) != w:
                buf = mk.zero_mask(h, w)
                self.static_paint[lens] = buf
            mk.stamp_segment(buf, p0, p1, self.brush_px, not erase, clip)
        else:
            key = (lens, self.frame)
            if erase:
                if key in self.frame_add:
                    mk.stamp_segment(self.frame_add[key], p0, p1, self.brush_px, False, clip)
                ebuf = self.frame_erase.get(key)
                if ebuf is None or int(ebuf.shape[0]) != h or int(ebuf.shape[1]) != w:
                    ebuf = mk.zero_mask(h, w)
                    self.frame_erase[key] = ebuf
                mk.stamp_segment(ebuf, p0, p1, self.brush_px, True, clip)
            else:
                abuf = self.frame_add.get(key)
                if abuf is None or int(abuf.shape[0]) != h or int(abuf.shape[1]) != w:
                    abuf = mk.zero_mask(h, w)
                    self.frame_add[key] = abuf
                mk.stamp_segment(abuf, p0, p1, self.brush_px, True, clip)
                if key in self.frame_erase:
                    mk.stamp_segment(self.frame_erase[key], p0, p1, self.brush_px, False, clip)

    def brush_start(self, lens: int, u: float, v: float) -> None:
        h, w = self._lens_shape(lens)
        p = (u * w, v * h)
        self._stroke = (lens, p)
        self._stamp(lens, p, p)
        self.brush_cursor = (lens, u, v)
        self._after_stamp(force=True)

    def brush_to(self, lens: int, u: float, v: float) -> None:
        if self._stroke is None:
            return
        slens, last = self._stroke
        h, w = self._lens_shape(slens)
        p = (u * w, v * h)
        self._stamp(slens, last, p)
        self._stroke = (slens, p)
        self.brush_cursor = (slens, u, v)
        self._after_stamp(force=False)

    def brush_end(self) -> None:
        if self._stroke is None:
            return
        self._stroke = None
        self.lanes_rev += 1
        self._after_stamp(force=True)

    def _after_stamp(self, force: bool = False) -> None:
        now = time.monotonic()
        self.wells_rev += 1
        if force or now - self._last_cov >= 0.033:
            self._last_cov = now
            self._update_coverage()
            self.touch()
        else:
            self.touch(rail=False)

    def set_brush_cursor(self, lens: int | None, u: float, v: float) -> None:
        if self.mask_tool not in ("paint", "erase"):
            return
        now = time.monotonic()
        if now - self._last_cursor < 0.03 and self._stroke is None:
            return
        self._last_cursor = now
        self.brush_cursor = None if lens is None else (lens, u, v)
        self.wells_rev += 1
        lf.ui.request_redraw()

    def toggle_preset(self, name: str) -> None:
        if name not in self.mask_presets:
            return
        self.mask_presets[name] = not self.mask_presets[name]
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
        self.touch(rail=False)

    def mask_click(self, lens: int, x: float, y: float, positive: bool = True) -> None:
        if self.source is None or self.slam_phase != "ready":
            return
        key = (lens, self.frame)
        pts = self.sam_points.setdefault(key, [])
        pts.append((float(x), float(y), bool(positive)))
        self.sam_seed_lens = lens
        self.sam_seed_frame = self.frame
        self.mask_presets["operator"] = True
        self._submit_sam_preview(lens, self.frame)

    def mask_box(self, lens: int, x0: float, y0: float, x1: float, y1: float) -> None:
        if self.source is None or self.slam_phase != "ready":
            return
        bx0, bx1 = sorted((max(0.0, min(1.0, float(x0))), max(0.0, min(1.0, float(x1)))))
        by0, by1 = sorted((max(0.0, min(1.0, float(y0))), max(0.0, min(1.0, float(y1)))))
        if (bx1 - bx0) < 0.01 or (by1 - by0) < 0.01:
            return
        key = (lens, self.frame)
        self.sam_boxes[key] = (bx0, by0, bx1, by1)
        self.sam_seed_lens = lens
        self.sam_seed_frame = self.frame
        self.mask_presets["operator"] = True
        self._submit_sam_preview(lens, self.frame)

    def _submit_sam_preview(self, lens: int, frame_idx: int) -> None:
        key = (lens, frame_idx)
        pts = list(self.sam_points.get(key, []))
        box = self.sam_boxes.get(key)
        encoded = bytes(self.source.read_encoded(lens, frame_idx))
        out_shape = self._lens_shape(lens)
        self.sam.phase = "queued"
        self.sam.error = ""

        def _submit():
            try:
                self.sam.submit(lens, frame_idx, encoded, pts, box, out_shape)
            except Exception as error:
                self.sam.phase = "error"
                self.sam.error = str(error)
            self.wells_rev += 1
            self.touch()

        self.post(_submit)
        self.wells_rev += 1
        self.touch()

    def _poll_sam(self) -> bool:
        changed = False
        if self.sam.request and self.sam.poll():
            if self.sam.mask is not None and self.sam.key is not None:
                self.sam_single[self.sam.key] = self.sam.mask
                self._update_coverage()
                self.wells_rev += 1
                self.lanes_rev += 1
            changed = True

        if self._active_range_job_lens is not None:
            job = self.mask_range_jobs.get(self._active_range_job_lens)
            if job is not None:
                st = job.status()
                prev_completed = self.mask_range_status.get("completed", -1)
                prev_done = self.mask_range_status.get("done", False)
                self.mask_range_status = st
                if st.get("completed", 0) != prev_completed or st.get("done", False) != prev_done:
                    self._update_coverage()
                    self.wells_rev += 1
                    self.lanes_rev += 1
                    changed = True
                if st.get("done", False):
                    self._active_range_job_lens = None
                    if st.get("error"):
                        self.error = lf.ui.tr("capture.err_mask_tracking").format(error=st["error"])
        if changed:
            self.touch()
        return changed

    def apply_mask_range(
        self,
        lens: int | None = None,
        seed_frame: int | None = None,
        frame_window: tuple[int, int] | None = None,
        direction: str = "both",
    ) -> bool:
        if self.source is None or self.slam_phase != "ready":
            return False
        if self._active_range_job_lens is not None:
            return False
        if lens is None:
            lens = self.sam_seed_lens if self.sam_seed_lens is not None else 0
        if seed_frame is None:
            seed_frame = self.sam_seed_frame if self.sam_seed_frame is not None else self.frame
        key = (int(lens), int(seed_frame))
        pts = self.sam_points.get(key, [])
        box = self.sam_boxes.get(key)
        if not pts and box is None:
            self.error = lf.ui.tr("capture.err_need_sam_seed")
            self.touch()
            return False

        self.sam.close()
        self.error = ""
        pts_arg = [[float(x), float(y), 1.0 if pos else 0.0] for (x, y, pos) in pts]
        box_arg = [float(box[0]), float(box[1]), float(box[2]), float(box[3])] if box is not None else None
        cache_dir = os.path.join(_work_root(), f"mask_range_lens{lens}_{int(time.time())}")
        try:
            job = lf.capture.mask_range(
                source=self.source,
                range=self.capture_range,
                lens=int(lens),
                seed_frame=int(seed_frame),
                points=pts_arg,
                box=box_arg,
                frame_window=frame_window,
                dilation=8,
                apply_lens_circle=bool(self.mask_presets.get("circle", True) and self.is_fisheye),
                circle_radius_fraction=float(mk.ENGINE_CIRCLE_FRAC),
                direction=direction,
                keep_subject=False,
                preview_mask_size=mk.PREVIEW_PX,
                cache_dir=cache_dir,
            )
            self.mask_range_jobs[int(lens)] = job
            self._active_range_job_lens = int(lens)
            self.mask_range_status = job.status()
            self.mask_presets["operator"] = True
            self.lanes_rev += 1
            self.touch()
            return True
        except Exception as error:
            self.error = lf.ui.tr("capture.err_mask_tracking_failed").format(error=error)
            self.touch()
            return False

    def cancel_mask_range(self) -> None:
        if self._active_range_job_lens is not None:
            job = self.mask_range_jobs.get(self._active_range_job_lens)
            if job is not None:
                try:
                    job.cancel()
                except Exception:
                    pass
            self._active_range_job_lens = None
            self.touch()

    def build_mask_spec(self):
        return mk.build_capture_mask_spec(
            enable_lens_circle=bool(self.mask_presets.get("circle", True) and self.is_fisheye),
            enable_rim_occluder=bool(self.mask_presets.get("rim", False) and self.is_fisheye),
            lens_count=self.lens_count,
            lens_shapes=[self._lens_shape(l) for l in range(min(2, self.lens_count))],
            static_paint=self.static_paint,
            frame_add=self.frame_add,
            frame_erase=self.frame_erase,
            sam_single_masks=self.sam_single,
            sam_enabled=bool(self.mask_presets.get("operator", False)),
            range_jobs=self.mask_range_jobs,
        )

    def mask_summary(self) -> str:
        parts = []
        if self.mask_presets.get("circle") and self.is_fisheye:
            parts.append("Lens circle")
        if self.mask_presets.get("rim") and self.is_fisheye:
            parts.append("rim")
        if self.has_static_paint():
            parts.append("static paint")
        if self.has_frame_paint():
            parts.append("frame paint")
        tracked = self.tracked_mask_count()
        if tracked > 0 and self.mask_presets.get("operator"):
            parts.append(f"SAM 2 ({tracked} frames)")
        elif self.sam_single and self.mask_presets.get("operator"):
            parts.append("SAM 2")
        return " · ".join(parts) if parts else "None"

    # ------------------------------------------------------------------ Stage 4: SLAM
    def start_slam(self) -> None:
        if self.session is not None and self.snap.get("running"):
            return
        if not self.capture_path:
            return
        self.sam.close()
        self.error = ""
        mask_spec = self.build_mask_spec()
        self.session = lf.slam.Session()
        self.publisher = lf.slam.ScenePublisher()
        try:
            self.publisher.set_color_mode("live_rgb")
            self.publisher.set_cutaway_mode(self.cutaway_mode)
            self.publisher.set_visual_options(dict(self.visual_opts))
        except Exception:
            pass

        slam_target = self.resolved_slam_path or self.capture_path
        self.session.start(
            slam_target,
            save_camera_images=True,
            capture_range=self.capture_range,
            capture_masks=mask_spec,
        )
        self.slam_phase = "starting"
        self.slam_t0 = time.monotonic()
        self.slam_revision = -1
        self.next_publish = 0.0
        self.kf_marks, self.loop_marks, self.last_loops = [], [], 0
        self.match_images = [None, None]
        self.render_mode_set = False
        self.voxel_unit = None
        self.chase = None
        self.camera.mode = "chase"
        self.stage = 4
        self.status[4] = "running"
        self.status[5] = "locked"
        self.collapse_state = "none"
        self._advanced = False
        self.timeline_visible = True
        self.set_timeline_mode("match")
        self._sync_timeline_dock(force=True)
        self.touch()

    def pause_slam(self) -> None:
        if self.session is not None and self.snap.get("running"):
            self.session.pause(not self.snap.get("paused", False))
            self.touch()

    def stop_slam(self) -> None:
        if self.session is not None and self.snap.get("running"):
            self.pool.submit(self.session.stop)

    def toggle_visual_option(self, key: str) -> None:
        if key == "cutaway":
            self.cutaway_mode = "off" if self.cutaway_mode == "auto" else "auto"
            if self.publisher is not None:
                try:
                    self.publisher.set_cutaway_mode(self.cutaway_mode)
                except Exception:
                    pass
        elif key in self.visual_opts:
            self.visual_opts[key] = not self.visual_opts[key]
            if self.publisher is not None:
                try:
                    self.publisher.set_visual_options(dict(self.visual_opts))
                except Exception:
                    pass
        self.touch()

    def slam_step_index(self) -> int:
        if self.slam_phase == "done":
            return len(SLAM_STEPS)
        phase = str(self.snap.get("phase", "")).lower()
        for i, (_label, phases) in enumerate(SLAM_STEPS):
            if phase in phases:
                return i
        return 0

    def _apply_slam_render_settings(self, unit=None) -> None:
        settings = lf.get_render_settings()
        if settings is None:
            return
        if not self.render_mode_set:
            settings.show_camera_frustums = True
            settings.point_cloud_mode = True
            settings.camera_frustum_scale = 0.045
            settings.focal_length_mm = 24.0
            settings.background_color = (0.038, 0.056, 0.088)
            settings.show_grid = True
            settings.grid_opacity = 0.20
            settings.voxel_size = 0.0048
            self.render_mode_set = True
        if unit is not None:
            unit_f = max(0.25, float(unit))
            if self.voxel_unit is None or abs(unit_f - self.voxel_unit) > 0.15 * self.voxel_unit:
                settings.voxel_size = max(0.0038, min(0.016, 0.0135 * unit_f))
                self.voxel_unit = unit_f

    def _poll_slam(self) -> bool:
        if self.session is None:
            return False
        now = time.monotonic()
        if self.publisher is not None and self.publisher.name:
            self.publisher.tick_visuals()
        state = self.session.snapshot(self.slam_revision if self.slam_revision >= 0 else (2**64 - 1))
        img_l = img_r = None
        if state is not None:
            self.slam_revision = state["revision"]
            img_l = state.pop("preview", None)
            img_r = state.pop("preview_right", None)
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
            if self.preview_cloud:
                scene = lf.get_scene()
                for name in (PREVIEW_NODE, PATH_NODE):
                    if scene is not None and scene.get_node(name) is not None:
                        scene.remove_node(name)
                self.preview_cloud = False

        if (img_l is not None or img_r is not None) and self.slam_phase not in ("finishing", "done"):
            if img_l is not None:
                self.match_images[0] = img_l
            if img_r is not None:
                self.match_images[1] = img_r
            self.match_rev += 1

        if state is not None:
            if self.slam_phase == "starting" and phase_str == "tracking":
                self.slam_phase = "running"
            ts = float(state.get("timestamp", 0.0) or 0.0)
            kf = int(state.get("keyframes", 0) or 0)
            if phase_str == "tracking" and (not self.kf_marks or kf != self.kf_marks[-1][1]):
                self.kf_marks.append((ts, kf))
                self.range_rev += 1
            loops = int(state.get("loop_closures", 0) or 0)
            if loops > self.last_loops and phase_str in ("tracking", "loop_closure"):
                self.loop_marks.extend([ts] * (loops - self.last_loops))
                self.last_loops = loops
                self.range_rev += 1
            if phase_str in ("loop_closure", "refining", "colorizing") and self.slam_phase == "running":
                self.slam_phase = "finishing"
                self.match_images = [None, None]
                self.match_rev += 1
                self.track_done_at = time.monotonic()
                if self.collapse_state == "none":
                    self.collapse_state = "armed"
            if terminal and self.slam_phase not in ("done", "stopped", "error"):
                self._on_slam_terminal(state)

        self._update_slam_camera()
        return True

    def _on_slam_terminal(self, state: dict[str, Any]) -> None:
        phase_str = str(state.get("phase", "")).lower()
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
            self.match_rev += 1
            try:
                self.samples = list(self.session.keyframe_samples())
            except Exception:
                self.samples = []
        else:
            self.slam_phase = "stopped" if phase_str == "stopped" else "error"
            self.status[4] = "error" if phase_str == "error" else "ready"
            self.error = str(state.get("error") or state.get("message") or "")
        self.touch()

    def _update_slam_camera(self) -> None:
        if self.camera.mode != "chase" or self.publisher is None or not self.publisher.name:
            return
        if self.camera.commanded is not None and self.camera.user_moved():
            self.camera.mode = "idle"
            return
        pose = self.publisher.viewport_state()
        if not pose:
            return
        if "scene_scale_unit" in pose:
            self._apply_slam_render_settings(pose["scene_scale_unit"])
        from .. import slam_panel as sp
        now = time.monotonic()
        if self.chase is None:
            self.chase = dict(eye=None, target=None, center=None, fwd=None, last=None, t0=now)
        c = self.chase
        dt = 0.016 if c["last"] is None else max(0.001, min(0.25, now - c["last"]))
        c["last"] = now
        eye, target, _up, c["center"], c["fwd"] = sp._chase_34_view(
            c["eye"], c["target"], c["center"], c["fwd"], pose, dt, now - c["t0"]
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
            and time.monotonic() - self.finished_at >= 2.5
        ):
            self._advanced = True
            self.open_stage(5)

        if self.collapse_state != "armed":
            return
        since = time.monotonic() - (self.track_done_at or self.finished_at)
        if since < 1.2:
            return
        if self._pointer_in_timeline:
            self.collapse_state = "cancelled"
            return
        self.collapse_state = "collapsed"
        self.timeline_visible = False
        self._sync_timeline_dock(force=True)
        b = self.slam_bounds()
        self.final_bounds = b
        if b is not None:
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
        cam = lf.get_camera()
        if cam is None:
            return 215.0
        e, t = cam.eye, cam.target
        return math.degrees(math.atan2(e[0] - t[0], e[2] - t[2]))

    def _sync_timeline_dock(self, force: bool = False) -> None:
        if not force and self._applied_timeline == self.timeline_visible:
            return
        self._applied_timeline = self.timeline_visible
        try:
            if self.timeline_visible:
                lf.ui.set_panel_enabled("lfs.capture_timeline", True)
                lf.ui.set_bottom_dock_collapsed(False)
                lf.ui.activate_bottom_dock_tab("lfs.capture_timeline")
                target_h = (
                    DOCK_HEIGHT_MASK if self.timeline_mode == "mask"
                    else (DOCK_HEIGHT_MATCH if self.timeline_mode == "match" else DOCK_HEIGHT_RANGE)
                )
                lf.ui.set_bottom_dock_height(target_h, 180)
                self._applied_dock_height = target_h
            else:
                lf.ui.set_bottom_dock_collapsed(True)
        except Exception as error:
            self.error = lf.ui.tr("capture.err_timeline_dock").format(error=error)

    def toggle_timeline(self) -> None:
        now = time.monotonic()
        if now - self._last_toggle < 0.2:
            return
        self._last_toggle = now
        self.timeline_visible = not self.timeline_visible
        if self.timeline_visible and self.timeline_mode == "match" and self.slam_phase == "done":
            self.set_timeline_mode("range")
        self._sync_timeline_dock(force=True)
        self.touch()

    def fit_chip(self) -> tuple[str, str]:
        s = self.snap
        if not s:
            return ("Fit", "—")
        reproj = float(s.get("reprojection_median_px", 0.0) or 0.0)
        if s.get("final_ba_applied") and reproj > 0.0:
            return ("Reprojection", f"{reproj:.2f} px")
        lidar_m = float(s.get("lidar_rmse_m", 0.0) or 0.0)
        if lidar_m > 0.0:
            return ("LiDAR fit", f"{100.0 * lidar_m:.1f} cm")
        if reproj > 0.0:
            return ("Reprojection", f"{reproj:.2f} px")
        return ("Fit", "—")

    # ------------------------------------------------------------------ Stage 5: Regular Trainer Handoff
    def train(self, output_dir: str | None = None) -> None:
        if self.slam_phase != "done" or self.handoff_phase not in ("ready", "error"):
            return
        self.error = ""
        target = output_dir or self._cli_output_path or _default_export_dir(self.capture_path)
        self.dataset_dir = str(target)
        if os.path.isdir(self.dataset_dir):
            shutil.rmtree(self.dataset_dir, ignore_errors=True)
        os.makedirs(self.dataset_dir, exist_ok=True)
        self.handoff_phase = "exporting"
        self.status[5] = "running"
        self.handoff_t = time.monotonic()
        fut = self.pool.submit(self.session.export_colmap, self.dataset_dir)
        fut.add_done_callback(lambda _f: lf.ui.request_redraw())
        self.export_future = fut
        self.touch()

    def open_training_tab(self) -> None:
        try:
            lf.ui.set_main_panel_active_tab("lfs.training")
        except Exception:
            pass

    def _poll_handoff(self) -> None:
        if self.handoff_phase == "exporting" and self.export_future is not None and self.export_future.done():
            fut, self.export_future = self.export_future, None
            try:
                fut.result()
            except Exception as error:
                self.handoff_phase = "error"
                self.status[5] = "error"
                self.error = lf.ui.tr("capture.err_export_failed").format(error=error)
                self.touch()
                return
            self.camera.mode = "idle"
            settings = lf.get_render_settings()
            if settings is not None:
                settings.point_cloud_mode = False
            params = lf.optimization_params()
            masks_dir = os.path.join(self.dataset_dir, "masks")
            has_masks = os.path.isdir(masks_dir) and any(os.scandir(masks_dir))
            if params and params.has_params():
                params.mask_mode = lf.MaskMode.IGNORE if has_masks else lf.MaskMode.NONE
                params.gut = False
                params.undistort = True
                params.pose_opt = True
                params.bg_mode = lf.BackgroundMode.SKYBOX
            self.handoff_counts["masks"] = len(os.listdir(masks_dir)) if has_masks else 0
            self.timeline_visible = False
            self._sync_timeline_dock(force=True)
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
        elif self.handoff_phase == "loading":
            names = self._scene_camera_names()
            if names or time.monotonic() - self.handoff_t > 20.0:
                self._apply_range_to_cameras(names)
        elif self.handoff_phase in ("settling", "handed_off"):
            self._settle_view()

    @staticmethod
    def _scene_camera_names() -> list[str]:
        scene = lf.get_scene()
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

    def _apply_range_to_cameras(self, names: list[str]) -> None:
        kept = self.kept_set()
        disabled = []
        for name in names:
            base = os.path.splitext(os.path.basename(name))[0]
            pair = None
            if base.startswith("rig_"):
                try:
                    pair = int(base.split("_")[1])
                except (IndexError, ValueError):
                    pair = None
            if pair is not None and 0 <= pair < self.frame_count and pair not in kept:
                try:
                    lf.set_camera_training_enabled(name, False)
                    disabled.append(name)
                except Exception:
                    pass
        self.disabled_cameras = disabled
        self.handoff_counts["cameras"] = len(names)
        self.handoff_counts["disabled"] = len(disabled)
        self.handoff_phase = "settling"
        self.settle = {"t0": time.monotonic(), "framed_at": None, "rechecked": False}
        self.touch()

    @staticmethod
    def loaded_bounds():
        scene = lf.get_scene()
        if scene is None:
            return None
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
        return lf.capture.point_cloud_bounds(means, 2.0, 98.0) if means is not None else None

    def _settle_view(self) -> None:
        st = self.settle
        if st is None:
            return
        now = time.monotonic()
        if st["framed_at"] is None:
            if now - st["t0"] < 1.2:
                return
            settings = lf.get_render_settings()
            if settings is not None:
                if hasattr(settings, "show_camera_frustums"):
                    settings.show_camera_frustums = False
                settings.point_cloud_mode = False
                settings.show_grid = False
                settings.background_color = (0.038, 0.056, 0.088)
            self._set_iteration_budget()
            lb = self.loaded_bounds()
            b = lb if lb is not None else self.final_bounds
            if b is not None:
                self._frame_overview(b)
            # Owner Mandate #3: switch straight into LichtFeld Studio's regular Training tab!
            self.open_training_tab()
            st["framed_at"] = now
            self.handoff_phase = "handed_off"
            self.status[5] = "done"
            self.touch()
        elif not st["rechecked"] and now - st["framed_at"] > 2.5:
            st["rechecked"] = True
            if self.camera.mode == "idle":
                lb = self.loaded_bounds()
                b = lb if lb is not None else self.final_bounds
                if b is not None:
                    self._frame_overview(b)

    def _frame_overview(self, bounds) -> None:
        self.frame_bounds(bounds, azimuth=220.0, elevation=28.0, fill=1.3, duration=1.8, orbit=False)

    def _set_iteration_budget(self) -> None:
        params = lf.optimization_params()
        if not params or not params.has_params():
            return
        try:
            if hasattr(params, "set_scaled_iterations"):
                params.set_scaled_iterations(TRAIN_ITERATIONS)
            else:
                params.iterations = TRAIN_ITERATIONS
            self.handoff_counts["iterations"] = int(params.iterations)
        except Exception:
            pass

    # ------------------------------------------------------------------ Keymap & Tick
    def _dispatch_capture_action(self, action) -> bool:
        A = lf.keymap.Action
        if action == A.CAPTURE_TOGGLE_TIMELINE and self.capture_path:
            self.toggle_timeline()
            return True
        if self.slam_phase != "ready" or self.source is None:
            return False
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
                    self.set_in(self.playhead)
                    return True
                if logical_key == int(lf.ui.Key.O) and self.stage == 2:
                    self.set_out(self.playhead)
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
            ki = int(event.get_parameter("key_identifier", "0"))
            code = native_key(ki)
            if code is None:
                return
            mods = 0
            if event.get_bool_parameter("shift_key", False):
                mods |= int(lf.keymap.Modifier.SHIFT)
            if event.get_bool_parameter("ctrl_key", False):
                mods |= int(lf.keymap.Modifier.CTRL)
            if event.get_bool_parameter("alt_key", False):
                mods |= int(lf.keymap.Modifier.ALT)
            if event.get_bool_parameter("meta_key", False):
                mods |= int(lf.keymap.Modifier.SUPER)
            action = lf.keymap.get_action_for_key(lf.keymap.ToolMode.CAPTURE, code, mods)
            if action != lf.keymap.Action.NONE and self._dispatch_capture_action(action):
                event.stop_propagation()
                return
            if self.slam_phase == "ready" and mods == 0 and self.stage == 2:
                if code == ord("I"):
                    self.set_in(self.playhead)
                    event.stop_propagation()
                elif code == ord("O"):
                    self.set_out(self.playhead)
                    event.stop_propagation()
        except Exception:
            pass

    def post(self, fn) -> None:
        self._posted.append(fn)
        lf.ui.request_redraw()

    def tick(self) -> None:
        while self._posted:
            fn = self._posted.pop(0)
            try:
                fn()
            except Exception as error:
                self.error = str(error)

        now = time.monotonic()
        if now - self._last_tick < 0.004:
            return
        self._last_tick = now

        changed = self._poll_jobs()
        ready_frame = None
        with self._frame_lock:
            if self._ready_frame is not None:
                ready_frame = self._ready_frame
                self._ready_frame = None
        if ready_frame is not None and ready_frame[1] is not None:
            self.displayed = ready_frame
            self.wells_rev += 1
            if self.stage == 3:
                self._update_coverage()
            changed = True

        changed |= self._poll_sam()
        if self.session is not None and self.slam_phase in ("starting", "running", "finishing", "done"):
            if self.slam_phase != "done" or now - self.finished_at < 6.0:
                self._poll_slam()
                changed = True
            elif self.publisher is not None and self.publisher.name:
                self.publisher.tick_visuals()

        self._update_collapse()
        self._poll_handoff()
        if self.camera.update():
            changed = True
        if changed:
            self.touch()

        busy = (
            self.loading
            or "analysis" in self._jobs
            or self.camera.mode in ("tween", "orbit", "chase")
            or self.sam.busy
            or self._active_range_job_lens is not None
            or self.slam_phase in ("starting", "running", "finishing")
            or self.handoff_phase in ("exporting", "loading", "settling")
            or self.export_frames_future is not None
        )
        if busy:
            lf.ui.request_redraw()

    def state(self) -> dict[str, Any]:
        s = self.snap
        return {
            "capture": self.capture_path,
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
            "density": self.density,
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
            "tracked_mask_count": self.tracked_mask_count(),
            "slam_phase": self.slam_phase,
            "slam_snapshot_phase": s.get("phase"),
            "slam_state": s.get("state"),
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


_STUDIO: CaptureStudio | None = None


def get() -> CaptureStudio:
    global _STUDIO
    if _STUDIO is None:
        _STUDIO = CaptureStudio()
    return _STUDIO
