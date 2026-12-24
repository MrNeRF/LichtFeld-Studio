# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture right-rail panel (lfs.capture_rail)."""

from __future__ import annotations

import html as html_lib
import os
import re
import time
from pathlib import PurePath
from urllib.parse import quote

import lichtfeld as lf

from ..localization import localized_count
from ..panels import panel_class
from ..rml_keys import KI_DOWN, KI_UP
from ..types import Panel
from ..workspace_settings import bind_panel_picker
from . import controller as controller_mod, masks as mk, open_capture, pick_capture_paths
from .extraction import DEFAULTS, OUTPUT
from .telemetry import MaskTiming, merge_details, summary_for

MODEL = "capture_rail"
_SAFE = "/:._-~"
_BA_RE = re.compile(r"(?P<a>[\d.]+)\s*->\s*(?P<b>[\d.]+)\s*px\s*med.*?(?P<n>\d+)\s*tracks", re.S)


def _tr(key: str, default: str) -> str:
    try:
        val = lf.ui.tr(key)
        if val and val != key:
            return val
    except Exception:
        pass
    return default


def _preview_src(path: str, thumb: int = 128) -> str:
    if not path:
        return ""
    try:
        st = os.stat(path)
    except OSError:
        return ""
    rev = quote(f"{st.st_size}-{st.st_mtime_ns}", safe="-._~")
    return f"preview://kind=image&thumb={thumb}&rev={rev}&path={quote(path, safe=_SAFE)}"


def _fmt_ba(text: str) -> str:
    m = _BA_RE.search(text or "")
    if not m:
        return text or ""
    head = text.split(":")[0].strip() if ":" in text else "Visual-LiDAR BA"
    return f"{head} · {m.group('a')} → {m.group('b')} px median · {int(m.group('n')):,} tracks"


def _extraction_summary(item, results=None):
    if item is None:
        return ""
    if item.error:
        if item.count:
            count = localized_count("video_extractor.extracted_count", item.count)
            return f"{item.error} · {count}"
        return item.error
    if item.included_in:
        link = lf.ui.tr("video_extractor.included_in").format(PurePath(item.included_in).name)
        owner = results.get(item.included_in) if results is not None else None
        if owner is not None and (owner.error or owner.stopped):
            return f"{link} · {_extraction_summary(owner)}"
        return link
    count = localized_count("video_extractor.extracted_count", item.count)
    stopped = lf.ui.tr("video_extractor.batch_stopped") if item.stopped else ""
    return " · ".join(part for part in (stopped, count, item.warning) if part)


@panel_class("capture_rail")
class CaptureRailPanel(Panel):
    """Five-stage Capture rail hosted as a right-panel tab."""

    @staticmethod
    def _controller():
        return controller_mod.get()

    @staticmethod
    def _existing_controller():
        return controller_mod.get_existing()

    def __init__(self):
        self._handle = None
        self._doc = None
        self._clip_drag = None
        self._clip_render_order: list[int] = []
        self._clip_focus_path = None
        self._clip_color_focus_path = None
        self._details_open = self._clips_open = self._flagged_only = False
        self._diag_input = self._diag = None
        self._extraction_row_focus = None
        self._extraction_job_action = None
        self._extraction_stop_focused = False
        self._queue_sig = None
        self._interval_sig = None
        self._recent_rows = None
        self._shelf_built = False
        self._clips_sig = None
        self._submap_workers_sig = None
        self._color_legend_sig = None
        self._camera_masks_sig = None
        self._interval_sig = None
        self._interval_focus = None
        self._thumb_path = ""
        self._layout_options_source = None
        self._layout_options_override = None

    @classmethod
    def _choose_calibration(cls):
        if cls._controller().extraction.enabled:
            return
        path = lf.ui.open_json_file_dialog()
        if path:
            cls._controller().set_calibration(path)

    def _bind_extraction_model(self, model):
        st = self._controller
        b = model.bind_func
        extraction = st().extraction

        def options():
            return extraction.output_settings(st())

        def change(key, value):
            if not extraction.future and st().source is not None:
                extraction.change(options(), key, value)
                st().touch()

        def destination():
            target = options()
            folder = lf.ui.open_folder_dialog()
            if folder and target.get("video") and not extraction.future:
                extraction.set_destination(target, folder)
                st().touch()

        def result():
            return extraction.results.get(options().get("video"))

        def toggle_advanced():
            extraction.advanced = not extraction.advanced
            st().touch()

        def batch_root():
            folder = lf.ui.open_folder_dialog()
            if folder:
                extraction.set_output_root(st(), folder)

        b("extracting_mode", lambda: extraction.enabled)
        b("output_open", lambda: st().stage == OUTPUT)
        b("ex_supports_pre_mask", lambda: extraction.supports_pre_mask(st()))
        b("ex_has_reviewed_mask", lambda: not editing_queue() and extraction.clip_has_people_mask(st(), extraction.target_index(st())))
        b("ex_can_export_masks", lambda: extraction.supports_pre_mask(st()) and (
            not extraction.people_masks_only(st())
            or extraction.has_reviewed_people_mask(st(), extraction.target_index(st()))))
        def camera_masks_hint():
            scope = lf.ui.tr("video_extractor.camera_masks_timeline_hint")
            if extraction.people_masks_only(st()):
                return f'{lf.ui.tr("video_extractor.reviewed_masks_hint")} {scope}'
            return scope

        b("ex_camera_masks_hint", camera_masks_hint)
        model.bind("ex_pre_mask", lambda: extraction.exports_masks(st()), lambda value: extraction.set_pre_mask(st(), value))
        b("output_locked", lambda: st().capture_stage_locked(OUTPUT))
        b("ex_conflict", lambda: bool(extraction.proposals))
        b("ex_suggestions", lambda: "\n".join(
            f"{PurePath(clip).name} → {PurePath(folder).name}" for clip, folder in extraction.proposals.items()))
        b("ex_suggestion_paths", lambda: "\n".join(extraction.proposals.values()))
        b("ex_running", lambda: extraction.future is not None)
        def editing_queue():
            return st().stage == OUTPUT and bool(extraction.selected_queue_path)

        def video_info():
            if editing_queue():
                return extraction.queued_video_info() or (False, False)
            ordinary = extraction.ordinary(st())
            return ordinary, ordinary and str(st().clips[extraction.target_index(st())].get("color", "")).upper() == "HDR"

        b("ex_video", lambda: video_info()[0])
        b("ex_sequence", lambda: (not video_info()[0] and
                                  (extraction.queued_video_info() is not None if editing_queue()
                                   else st().source is not None and not st().loading)))
        b("ex_hdr", lambda: video_info()[1])
        b("ex_editing_queue", editing_queue)
        b("ex_reading_queue", lambda: editing_queue() and extraction.selected_queue_path in extraction.queue_probes)
        b("ex_queue_error", lambda: editing_queue() and extraction.selected_queue_path in extraction.queue_errors)
        b("ex_name", lambda: extraction.current or PurePath(options().get("video", "")).name)
        b("ex_estimate", lambda: extraction.estimate(st()))
        b("ex_result", lambda: _extraction_summary(result(), extraction.results))
        b("ex_can_retry", lambda: extraction.can_retry(st()))
        b("ex_batch_reading", lambda: bool(extraction.queue_probes))
        b("ex_advanced", lambda: extraction.advanced)
        b("ex_in_label", lambda: lf.ui.tr("video_extractor.set_start"))
        b("ex_out_label", lambda: lf.ui.tr("video_extractor.set_end"))
        b("ex_scale_label", lambda: lf.ui.tr("video_extractor.resolution"))
        b("ex_seed_x_label", lambda: lf.ui.tr("video_extractor.masking_seed_position") + " X")
        b("ex_seed_y_label", lambda: lf.ui.tr("video_extractor.masking_seed_position") + " Y")
        b("ex_folder_name", lambda: PurePath(options().get("output", "")).name)
        b("ex_root_name", lambda: PurePath(extraction.output_root).name)
        b("ex_progress", lambda: extraction.percent())
        b("ex_output_root", lambda: extraction.output_root)
        b("ex_batch_available", lambda: bool(extraction.queued) or (
            st().source_kind == "video" and len(st().clips) > 1))
        b("ex_reviewable", lambda: bool(result() and result().count and result().review))
        b("ex_skipped", lambda: not editing_queue() and (
            st().clip_is_excluded(extraction.target_index(st())) or
            (st().stage == OUTPUT and extraction.ordinary(st())
             and not extraction.segments(st(), extraction.target_index(st())))))
        model.bind("ex_continue", lambda: extraction.keep_going, lambda v: setattr(extraction, "keep_going", v))
        for key in DEFAULTS:
            model.bind("ex_" + key, lambda k=key: options()[k], lambda v, k=key: change(k, v))

        return {
            "ex_open_output": lambda: st().open_stage(OUTPUT),
            "ex_folder": destination,
            "ex_batch_root": batch_root,
            "ex_queue_videos": lambda: extraction.queue_videos(st(), pick_capture_paths()),
            "ex_apply_all": lambda: extraction.apply_to_all(st()),
            "ex_edit_current": lambda: extraction.select_queued(st(), ""),
            "ex_accept": lambda: extraction.accept_outputs(st()),
            "ex_start": lambda: self._start_extraction("ex-start"),
            "ex_retry": lambda: self._start_extraction("ex-retry", batch=True, retry=True),
            "ex_toggle_advanced": lambda: toggle_advanced(),
            "ex_batch": lambda: self._start_extraction("ex-batch", batch=True),
            "ex_stop": extraction.cancel,
            "ex_review": lambda: result() and result().review and st().post(result().review),
        }

    @classmethod
    def _input_color(cls):
        selected = cls._controller().input_color
        fixed = selected in ("auto", "original", "hdr_to_sdr") or selected.startswith("builtin:")
        return selected if fixed else "cube"

    @classmethod
    def _set_input_color(cls, value):
        value = str(value)
        if value == cls._input_color():
            return
        if value == "cube":
            cls._controller().choose_cube_lut()
        else:
            cls._controller().set_input_color(value)

    @classmethod
    def _capture_color_badge(cls, position):
        """Style and label of a lone video's badge: 0 is the detected format, 1 the selection replacing it."""
        s = cls._controller()
        if len(s.clips) != 1 or not s.input_color_available():
            return "", ""
        return s.clip_color_badges(0)[position] or ("", "")

    @staticmethod
    def _clip_color_control(s, index, element_id):
        """Build one clip's color badge and its selector."""
        tr = lf.ui.tr
        own = s.clip_input_color(index)
        detected = s.clip_detected_color(index)
        automatic = (tr("capture.input_color_auto_detected").format(format=detected) if detected
                     else tr("capture.input_color_auto"))
        if s.input_color == "auto":
            options = [("", automatic)]
        else:
            inherited = tr("capture.input_color_inherit").format(name=s.input_color_name(s.input_color))
            options = [("", inherited), ("auto", automatic)]
        options += [(value, s.input_color_name(value)) for value in ("original", "hdr_to_sdr")]
        options += [(f"builtin:{profile['id']}", profile["name"]) for profile in lf.capture.log_profiles()]
        if own.lower().endswith(".cube"):
            options.append((own, s.input_color_name(own)))
        options.append(("cube", tr("capture.input_color_cube")))

        def text(value):
            return html_lib.escape(value, quote=True)

        found, replaced = s.clip_color_badges(index)
        style, label = replaced or found
        hint = s.clip_color_status(index)
        if replaced and detected:
            hint += " · " + tr("capture.input_color_detected").format(format=detected)
        badge = (f'<span class="cs-pill cs-clip-pill {style}{" is-override" if own else ""}"'
                 f' title="{text(hint)}">{text(label)}</span>')
        items = "".join(f'<option value="{text(value)}"{" selected" if value == own else ""}>{text(caption)}</option>'
                        for value, caption in options)
        name = text(tr("capture.clip_input_color"))
        disabled = ' disabled="disabled"' if s.loading or s.input_color_locked() else ""
        return badge, (f'<select class="control cs-clip-color" id="{element_id}" title="{name}"'
                       f' aria-label="{name}"{disabled}>{items}</select>')

    def _set_clip_input_color(self, event, path):
        event.stop_propagation()
        s = self._controller()
        value = str(event.get_parameter("value", ""))
        index = next((i for i, clip in enumerate(s.clips) if clip.get("path") == path), None)
        # Building the list reports the value it was built with.
        if index is None or value == s.clip_input_color(index):
            return
        # Rebuild even when the dialog is cancelled or the LUT is rejected, so the selector shows what applies.
        self._clips_sig = None
        self._clip_color_focus_path = path
        if value == "cube":
            s.choose_clip_cube_lut(path)
        else:
            s.set_clip_input_color(path, value)

    def on_bind_model(self, ctx):
        model = ctx.create_data_model(MODEL)
        if model is None:
            return
        bind_panel_picker(model, self)
        st = self._controller
        model.bind_func("people_range_running", lambda: st()._people_range is not None)
        model.bind_func("mask_range_running", lambda: st()._active_range_job is not None)
        model.bind_func("operator_mask_running", lambda: st().operator_mask_running())
        b = model.bind_func

        extraction = st().extraction
        extraction_events = self._bind_extraction_model(model)

        b("flow_text", self._flow_text)
        b("has_capture", lambda: bool(st().capture_path))
        b("has_multi_video", lambda: len(st().clips) > 1)
        b("ex_has_clip_list", lambda: st().source_kind == "video" and len(st().clips) > 1)
        b("clips_label", lambda: lf.ui.tr("capture.videos_count").format(count=len(st().clips)))
        b("mixed_calib_warning", lambda: st().mixed_calibration_warning())
        b("has_recent", lambda: bool(self._recent_rows))
        b("recent_open", lambda: self._recent_rows is not None)
        b("recent_expanded", lambda: "true" if self._recent_rows is not None else "false")
        b("loading", lambda: st().loading)
        b("can_edit_videos", lambda: st().can_edit_videos())
        b("clear_source_label", lambda: lf.ui.tr("capture.clear_source"))
        b("choose_calibration_label", lambda: lf.ui.tr("capture.choose_calibration"))
        b("source_change_blocked", lambda: st().source_change_blocked())
        b("packed_layout_available", lambda: bool(st().can_change_packed_layout()))
        b("packed_options_open", lambda: self._packed_options_open(st()))
        b("packed_options_expanded", lambda: "true" if self._packed_options_open(st()) else "false")
        b("packed_layout_choice", lambda: st().packed_layout_choice())
        b("packed_layout", lambda: st().metadata.get("packed_fisheye_layout", ""))
        b("equirectangular_tracking", lambda: bool(st().metadata.get("equirectangular_tracking")))
        b("manual_equirectangular", lambda: bool(st().metadata.get("assume_equirectangular")))
        b("packed_reversed", lambda: st().metadata.get("reverse_packed_lenses", False))
        b("packed_horizontal_tooltip", lambda: lf.ui.tr("capture.packed_horizontal_tooltip"))
        b("packed_vertical_tooltip", lambda: lf.ui.tr("capture.packed_vertical_tooltip"))
        b("packed_swap_tooltip", lambda: lf.ui.tr("capture.packed_swap_tooltip"))
        b("has_video_clips", lambda: st().source_kind == "video" and bool(st().clips))
        b("single_video_clip", lambda: st().source_kind == "video" and len(st().clips) == 1)
        b("ready", lambda: st().status[1] == "done" and not st().loading)
        for n in range(1, 6):
            idx = str(n)
            b("open" + idx, lambda n=n: st().stage == n and not st().capture_stage_locked(n))
            b("done" + idx, lambda n=n: st().status[n] == "done")
            b("locked" + idx, lambda n=n: st().capture_stage_locked(n))
            b("ready" + idx, lambda n=n: st().status[n] == "ready")
        b("busy1", lambda: st().loading)
        b("error1", lambda: st().status[1] == "error")
        b("running4", lambda: st().slam_phase in ("starting", "running", "finishing"))
        b("busy5", lambda: st().handoff_phase in ("exporting", "loading", "settling", "cancelling"))
        b("sum1", self._sum1)
        b("sum2", self._sum2)
        b("sum3", lambda: st().mask_summary(all_clips=True) if st().capture_path else "")
        b("sum4", self._sum4)
        b("sum5", self._sum5)

        # Stage 1: Source
        b("source_path", lambda: st().capture_path)
        b("has_device_thumb", lambda: bool((st().metadata or {}).get("preview_image_path")))
        b("dev_name", self._dev_name)
        b("dev_product", self._dev_product)
        b("dev_serial", self._dev_serial)
        b("has_lidar", lambda: bool((st().report or {}).get("lidar_scans", 0)))
        b("has_imu", lambda: bool((st().report or {}).get("imu_samples", 0)))
        b("has_calib", lambda: bool((st().report or {}).get("tracking_calibration_ready")))
        b("calibration_file", lambda: st().display_calibration_path())
        b("calibration_name", lambda: os.path.basename(st().display_calibration_path()))
        b("calibration_mapping", lambda: st().calibration_mapping())
        b("calibration_error", lambda: st().calibration_error)

        b("has_odo", lambda: st().odometry is not None)
        b("pill_lidar", lambda: f"10 Hz · {(st().report or {}).get('lidar_scans', 0):,} scans" if st().report else "…")
        b("pill_imu", lambda: f"200 Hz · {(st().report or {}).get('imu_samples', 0):,}" if st().report else "…")
        b("pill_cam", self._pill_cam)
        b("pill_calib", self._pill_calib)
        b("pill_mount", self._pill_mount)
        b("pill_rtk", self._pill_rtk)
        b("fact_dur", lambda: controller_mod.fmt_clock(st().duration) if st().frame_count else "…")
        b("fact_path", lambda: f"{st().odometry['path_length_m']:.0f} m" if st().odometry else "—")
        b("fact_size", self._fact_size)
        b("facts", self._facts)
        b("source_note", self._source_note)

        # Stage 2: Range
        b("range_total", lambda: str(st().frame_count))
        b("range_selected", lambda: str(st().kept_count()))
        b("range_editor_ready", lambda: st().can_edit_range_intervals())
        b("range_clip_name", lambda: self._range_clip_name(st()))
        for end, name in enumerate(("range_from", "range_to")):
            model.bind(name, lambda end=end: st().range_draft_edge(end),
                       lambda value, end=end: st().set_range_draft_edge(end, value))
        b("range_has_draft", lambda: st().can_edit_range_intervals() and bool(st().range_draft()))
        b("range_can_add", lambda: st().can_edit_range_intervals() and st().can_add_range_draft())
        b("range_can_reset", lambda: st().can_edit_range_intervals() and st().can_reset_range_intervals())
        b("range_reset_label", lambda: lf.ui.tr("capture.range_reset_clip_intervals"))
        b("range_reset_all_label", lambda: lf.ui.tr("capture.range_reset_all_intervals"))
        b("range_has_cut_bounds", lambda: st().can_edit_range_intervals() and len(st().range_draft()) == 2)
        b("range_interval_selected", lambda: st().can_edit_range_intervals() and st().selected_range_interval() is not None)
        b("range_in_label", lambda: lf.ui.tr("video_extractor.set_start"))
        b("range_out_label", lambda: lf.ui.tr("video_extractor.set_end"))
        b("range_from_label", lambda: f"{lf.ui.tr('status_bar.slam_frames')} · {lf.ui.tr('capture.range_in')}")
        b("range_to_label", lambda: f"{lf.ui.tr('status_bar.slam_frames')} · {lf.ui.tr('capture.range_out')}")
        b("suggestion_accepted", lambda: st().suggestion_accepted)
        b("suggestion_pending", lambda: st().suggestion is not None and not st().suggestion_accepted)
        b("suggestion_text", self._suggestion_text)
        b("suggestion_hint", self._suggestion_hint)

        # Stage 3: Unified Mask
        b("mask_busy", lambda: (
            st().sam.busy or st()._active_range_job is not None
            or st()._people_range is not None or st().operator_mask_running()
        ))
        b("mask_busy_text", self._mask_busy_text)
        mask_timing = MaskTiming()
        b("mask_timing", lambda: mask_timing.text(st()))
        b("mask_busy_has_progress", self._mask_busy_has_progress)
        b("mask_busy_progress", self._mask_busy_progress)
        b("has_second_lens", lambda: st().lens_count > 1)
        b("cov0", lambda: self._cov(0))
        b("cov1", lambda: self._cov(1))

        # Stage 4: SLAM
        b("engine_text", self._engine_text)
        b("show_slam_fps", lambda: st().source_kind == "video" and st().slam_phase in ("ready", "stopped"))
        model.bind("slam_fps", lambda: st().slam_fps, lambda v: st().set_slam_fps(float(v)))
        b("slam_fps_max", lambda: str(int(round(st().slam_fps_max()))))
        b("slam_fps_text", lambda: f"{int(round(st().slam_fps))} / {int(round(st().slam_fps_max()))} fps")
        b("slam_fps_hint", lambda: lf.ui.tr("capture.slam_fps_hint"))
        b("show_slam_no_dense", lambda: st().slam_phase in ("ready", "stopped") and st().source_kind not in ("lidar_rig_mcap", "tersus_mcap"))
        b("slam_no_dense", lambda: bool(getattr(st(), "slam_no_dense", False)))
        b("slam_no_dense_label", lambda: _tr("capture.slam_fast_sparse", "Fast sparse mode"))
        b("slam_no_dense_hint", lambda: _tr("capture.slam_fast_sparse_hint", "Skip dense depth reconstruction during SLAM for faster tracking"))
        b("show_slam_ignore_sky", lambda: st().slam_phase in ("ready", "stopped") and st().source_kind not in ("lidar_rig_mcap", "tersus_mcap"))
        b("slam_ignore_sky", lambda: bool(getattr(st(), "slam_ignore_sky", True)))
        b("slam_ignore_sky_label", lambda: _tr("capture.slam_ignore_sky", "Ignore sky during tracking"))
        b("slam_ignore_sky_hint", lambda: _tr("capture.slam_ignore_sky_hint", "Ignore sky and clouds strictly during SLAM tracking to prevent drift; keeps sky intact for 3DGS training"))
        b("has_exec_mode", lambda: st().slam_execution_mode() is not None)
        b("exec_mode_parallel", lambda: (st().slam_execution_mode() or {}).get("mode") == "parallel")
        b("exec_mode_text", self._exec_mode_text)
        b("exec_mode_hint", self._exec_mode_hint)
        b("show_submap_workers", lambda: bool((st().snap or {}).get("submap_workers")))
        b("show_followed_submap", lambda: bool(
            (st().snap or {}).get("parallel_submap_active")
            and str((st().snap or {}).get("followed_submap_label") or "")
        ))
        b("followed_submap_text", self._followed_submap_text)
        b("show_sky_audit", lambda: int((st().snap or {}).get("sky_masked_keypoints", 0) or 0) > 0)
        b("sky_audit_text", self._sky_audit_text)
        b("slam_started", lambda: st().slam_phase not in ("ready", "stopped"))
        b("slam_running", lambda: st().slam_in_progress())
        b("can_pause_slam", lambda: st().can_pause_slam())
        b("can_stop_slam", lambda: st().can_stop_slam())
        b("slam_work_directory", lambda: st().slam_work_directory() if st().stage == 4 else "")
        b("slam_work_directory_overridden", lambda: bool(st().slam_work_directory_override))
        b("can_start_slam", lambda: st().can_start_slam())
        for i in range(4):
            b(f"step{i}_on", lambda i=i: st().slam_step_active(i))
            b(f"step{i}_done", lambda i=i: st().slam_step_done(i))
            b(f"step{i}_v", lambda i=i: self._step_value(i))
        b("step3_has_progress", lambda: (
            st().slam_step_active(3)
            and str(st().snap.get("state", "")).lower() in ("draining depth", "adding depth")
        ))
        b("track_progress", self._track_progress)
        b("slam_msg", self._slam_msg)
        b("slam_rate", lambda: summary_for(st()).slam_rate)
        b("slam_timing", lambda: summary_for(st()).slam_timing)
        b("slam_rate_hint", lambda: summary_for(st()).slam_rate_hint)
        b("slam_summary", lambda: summary_for(st()).slam_summary)
        b("show_slam_init_hint", lambda: (
            st().source_kind not in ("lidar_rig_mcap", "tersus_mcap")
            and (
                st().slam_phase in ("ready", "stopped")
                or str(st().snap.get("state", "")).lower().startswith("initializing")
            )
        ))
        b("show_mask_audit", lambda: int(st().snap.get("masked_keypoints_rejected", 0) or 0) > 0)
        b("mask_audit_text", self._mask_audit_text)
        b("imu_badge_text", self._imu_badge_text)
        b("pause_label", lambda: lf.ui.tr("slam.resume" if st().snap.get("paused") else "slam.pause"))
        b("pause_icon", lambda: ("../icon/sequencer/play.png" if st().snap.get("paused")
                                 else "../icon/sequencer/pause.png"))
        b("stop_slam_label", lambda: lf.ui.tr("capture.stop_slam"))
        b("timeline_label", self._timeline_label)
        b("recent_label", lambda: lf.ui.tr(
            "video_extractor.recent_sources" if self._controller().extraction.enabled else "capture.recent_captures"))
        b("no_recent_label", lambda: lf.ui.tr(
            "video_extractor.no_recent_sources" if self._controller().extraction.enabled else "capture.no_recent"))
        b("timeline_tooltip", self._timeline_tooltip)
        b("timeline_visible", lambda: st().timeline_is_visible())
        b("visuals_btn", lambda: _tr("capture.slam_hide_options", "Hide options")
          if st().show_visuals else _tr("capture.slam_visuals", "3D Overlays"))
        b("show_visuals", lambda: st().show_visuals)
        b("color_live_rgb", lambda: st().color_mode == "live_rgb")
        b("color_rgb", lambda: st().color_mode == "rgb")
        b("color_lidar", lambda: st().color_mode == "lidar")
        b("vis_overlays", lambda: bool(st().visual_opts.get("show_overlays", True)))
        b("vis_traj", lambda: bool(st().visual_opts.get("show_trajectory_ribbon", True)))
        b("vis_frustum", lambda: bool(st().visual_opts.get("show_camera_frustum", True)))
        b("vis_loops", lambda: bool(st().visual_opts.get("show_loop_rings", True)))
        b("vis_beam", lambda: bool(st().visual_opts.get("show_scan_beam", True)))
        b("vis_wavefront", lambda: bool(st().visual_opts.get("scan_wavefront", True)))
        b("vis_landmarks", lambda: bool(st().visual_opts.get("show_active_landmarks", True)))
        b("vis_rays", lambda: bool(st().visual_opts.get("show_sighting_rays", True)))
        b("vis_gap_fill", lambda: bool(st().visual_opts.get("sparse_gap_fill", True)))
        b("vis_cutaway", lambda: st().cutaway_mode != "off")
        b("vis_cutaway_label", self._vis_cutaway_label)
        b("vis_slam_mask", lambda: bool(st().visual_opts.get("show_slam_mask", True)))
        b("vis_overlay_child_inactive", lambda: not bool(st().visual_opts.get("show_overlays", True)))
        b("vis_wavefront_inactive", lambda: st().color_mode != "live_rgb" or not st().slam_in_progress())
        b("vis_live_only_inactive", lambda: not bool(st().visual_opts.get("show_overlays", True)) or not st().slam_in_progress())
        b("vis_gap_fill_inactive", lambda: getattr(st(), "source_kind", "") in ("lidar_rig_mcap", "tersus_mcap"))
        b("vis_slam_mask_inactive", lambda: not st().slam_in_progress() or not st().has_any_mask())

        # Stage 5: Train handoff (no duplicate training controls!)
        b("result_line", self._result_line)
        b("result_line2", self._result_line2)
        b("missing_clips", self._missing_clips)
        b("missing_clip_paths", lambda: "\n".join(st().snap.get("clips_without_keyframes", ())))
        b("result_masks", self._result_masks)
        b("result_range", self._result_range)
        b("has_merge_summary", lambda: bool(((st().snap or {}).get("submap_merge_summary") or {}).get("valid")))
        b("merge_summary_line", self._merge_summary_line)
        b("details_open", lambda: self._details_open)
        b("diag_clips_open", lambda: self._clips_open)
        b("diag_flagged_only", lambda: self._flagged_only)
        b("diag_status", lambda: self._diagnostics().status)
        b("diag_warnings", lambda: self._diagnostics().warnings)
        b("diag_metrics", lambda: self._diagnostics().metrics)
        b("diag_distribution", lambda: self._diagnostics().distribution)
        b("diag_rows", lambda: self._diagnostics().flagged if self._flagged_only else self._diagnostics().rows)
        b("diag_large", lambda: self._diagnostics().large)
        b("diag_warning", lambda: self._diagnostics().warning)
        b("diag_has_flags", lambda: bool(self._diagnostics().flagged))
        b("merge_disconnected_text", self._merge_disconnected_text)
        b("merge_ba_budget_warning", self._merge_ba_budget_warning)
        b("fs_sharp_only", lambda: bool(st().frame_sel_sharp_only))
        b("fs_spatial", lambda: bool(st().frame_sel_spatial))
        b("fs_overlap_only", lambda: bool(
            st().frame_sel_spatial and st().frame_sel_overlap_only and st().frame_sel_max_frames == 0))
        b("step5_show_cameras", lambda: st().step5_cameras_visible())
        b("step5_show_cameras_label", lambda: _tr("capture.show_cameras", "Show cameras"))
        b("show_camera_color_toggle", lambda: st().step5_cameras_visible() and len(st().clips) > 1)
        b("camera_color_active", lambda: getattr(st(), "camera_color_mode", "default") != "default")
        b("camera_color_label", self._camera_color_label)
        b("camera_color_hint", lambda: _tr("capture.color_by_clip_hint", "Color camera frustums and trajectories by source clip or simultaneous take group"))
        b("has_camera_color_legend", lambda: bool(st().camera_color_legend_items()))
        model.bind("fs_min_sharp_pct", lambda: st().frame_sel_min_sharpness_pct,
                   lambda v: st().set_frame_sel_min_sharpness_pct(float(v)))
        b("fs_min_sharp_text", lambda: f"{int(round(st().frame_sel_min_sharpness_pct))} %")
        model.bind("fs_max_overlap_pct", lambda: st().frame_sel_max_overlap_pct,
                   lambda v: st().set_frame_sel_max_overlap_pct(float(v)))
        b("fs_max_overlap_text", lambda: f"{int(round(st().frame_sel_max_overlap_pct))} %")
        b("fs_has_fps", lambda: st().tracked_video_duration_sec() > 0.5 and not (
            st().frame_sel_spatial and st().frame_sel_overlap_only and st().frame_sel_max_frames == 0))
        model.bind("fs_export_fps_idx", lambda: float(st().frame_sel_export_fps_index()),
                   lambda v: st().set_frame_sel_export_fps_index(float(v)))
        b("fs_export_fps_text", self._export_fps_text)
        b("proposal_text", self._proposal_text)
        b("handoff_busy", lambda: st().handoff_phase in ("exporting", "loading", "settling", "cancelling"))
        b("can_cancel_handoff", lambda: st().can_cancel_handoff())
        b("handoff_progress", self._handoff_progress)
        b("handoff_progress_pct", self._handoff_progress_pct)
        b("export_in_progress", lambda: st().handoff_phase == "exporting")
        b("dataset_exporting", lambda: st().dataset_export_only and st().handoff_phase == "exporting")
        model.bind("dataset_export_format", lambda: st().dataset_export_format,
                   lambda v: setattr(st(), "dataset_export_format", "txt" if v == "txt" else "bin"))
        model.bind("dataset_export_undistort", lambda: st().dataset_export_undistort,
                   lambda v: setattr(st(), "dataset_export_undistort", bool(v)))
        b("can_refine_operator_masks", lambda: st().can_refine_operator_masks())
        model.bind("exact_operator_masks", lambda: st().exact_operator_masks,
                   lambda v: setattr(st(), "exact_operator_masks", bool(v)))
        b("input_color_available", lambda: st().input_color_available())
        b("input_color_locked", lambda: st().input_color_locked())
        b("input_color_status", lambda: st().input_color_status() if st().input_color_available() else "")
        model.bind("input_color", self._input_color, self._set_input_color)
        b("input_color_label", lambda: lf.ui.tr(
            "capture.input_color_default" if len(st().clips) > 1 else "capture.input_color"))
        b("color_detected", lambda: self._capture_color_badge(0)[1])
        b("color_detected_style", lambda: self._capture_color_badge(0)[0])
        b("color_override", lambda: self._capture_color_badge(1)[1])
        b("color_override_style", lambda: self._capture_color_badge(1)[0])
        model.bind_record_list("log_profiles")
        b("handoff_text", self._handoff_text)
        b("can_train", lambda: not st().loading and st().slam_phase == "done" and st().handoff_phase in ("ready", "error"))
        b("train_label", self._train_label)
        b("handed_off", lambda: st().handoff_phase == "handed_off")
        b("export_note", self._export_note)

        b("has_error", lambda: bool(st().error) or st().has_frame_preview_error)
        b("close_label", lambda: lf.ui.tr("common.close"))
        b("error_text", lambda: st().error or (
            lf.ui.tr("capture.err_frame_preview_unavailable") if st().has_frame_preview_error else ""
        ))

        events = {
            "add_video_folder": lambda: st().add_video_folder(),
            "toggle_recent": self._toggle_recent,
            "dismiss_error": lambda: st().dismiss_error(),
            "stage1": lambda: st().open_stage(1),
            "stage2": lambda: st().open_stage(2),
            "stage3": lambda: st().open_stage(3),
            "stage4": lambda: st().open_stage(4),
            "stage5": lambda: st().open_stage(5),
            "pick_folder": lambda: st().pick_folder(),
            "pick_file": lambda: st().pick_file(),
            "add_videos": lambda: st().add_videos(),
            "choose_calibration": self._choose_calibration,
            "choose_cube_lut": lambda: st().choose_cube_lut(),
            "clear_calibration": lambda: st().set_calibration(""),
            "clear_source": lambda: st().clear_source(),
            "toggle_packed_options": self._toggle_packed_options,
            "packed_flat": lambda: st().change_packed_layout(""),
            "packed_side_by_side": lambda: st().change_packed_layout(
                "side_by_side", st().metadata.get("reverse_packed_lenses", False)),
            "packed_top_bottom": lambda: st().change_packed_layout(
                "top_bottom", st().metadata.get("reverse_packed_lenses", False)),
            "layout_equirectangular": lambda: st().change_packed_layout("equirectangular"),
            "packed_swap": lambda: st().change_packed_layout(
                st().metadata.get("packed_fisheye_layout", ""),
                not st().metadata.get("reverse_packed_lenses", False)),
            "continue1": lambda: st().open_stage(2),
            "continue2": lambda: st().open_stage(3 if not extraction.enabled or extraction.supports_pre_mask(st()) else OUTPUT),
            **extraction_events,
            "continue3": lambda: st().open_stage(OUTPUT) if extraction.enabled else st().continue_to_slam(),
            "cancel_operator_mask": lambda: st().cancel_operator_mask(),
            "reset_range": lambda: st().reset_range(),
            "range_mark_in": lambda: st().set_range_draft_edge(False),
            "range_mark_out": lambda: st().set_range_draft_edge(True),
            "range_add_interval": lambda: st().apply_range_draft("add"),
            "range_apply_interval": lambda: st().apply_range_draft("apply"),
            "range_cut_interval": lambda: st().apply_range_draft("cut"),
            "range_reset_intervals": lambda: st().apply_range_draft("reset"),
            "accept_suggestion": lambda: st().accept_suggestion(),
            "restore_span": lambda: st().restore_excluded(),
            "browse_slam_work_directory": lambda: st().choose_slam_work_directory(),
            "reset_slam_work_directory": lambda: st().choose_slam_work_directory(reset=True),
            "start_slam": lambda: st().start_slam(),
            "pause_slam": lambda: st().pause_slam(),
            "stop_slam": lambda: st().stop_slam(),
            "show_timeline": lambda: st().toggle_timeline(),
            "open_timeline": lambda: st().show_timeline(),
            "toggle_visuals": self._toggle_visuals_drawer,
            "set_color_live_rgb": lambda: st().set_color_mode("live_rgb"),
            "set_color_rgb": lambda: st().set_color_mode("rgb"),
            "set_color_lidar": lambda: st().set_color_mode("lidar"),
            "toggle_vis_overlays": lambda: st().toggle_visual_option("show_overlays"),
            "toggle_vis_traj": lambda: st().toggle_visual_option("show_trajectory_ribbon"),
            "toggle_vis_frustum": lambda: st().toggle_visual_option("show_camera_frustum"),
            "toggle_vis_loops": lambda: st().toggle_visual_option("show_loop_rings"),
            "toggle_vis_beam": lambda: st().toggle_visual_option("show_scan_beam"),
            "toggle_vis_wavefront": lambda: st().toggle_visual_option("scan_wavefront"),
            "toggle_vis_landmarks": lambda: st().toggle_visual_option("show_active_landmarks"),
            "toggle_vis_rays": lambda: st().toggle_visual_option("show_sighting_rays"),
            "toggle_vis_gap_fill": lambda: st().toggle_visual_option("sparse_gap_fill"),
            "toggle_vis_cutaway": lambda: st().toggle_visual_option("cutaway"),
            "toggle_vis_slam_mask": lambda: st().toggle_visual_option("show_slam_mask"),
            "toggle_details": lambda: self._toggle_diagnostics("details"),
            "toggle_diag_clips": lambda: self._toggle_diagnostics("clips"),
            "diag_all": lambda: self._toggle_diagnostics("all"),
            "diag_flags": lambda: self._toggle_diagnostics("flagged"),
            "copy_diagnostics": self._copy_diagnostics,
            "toggle_fs_sharp": lambda: st().toggle_frame_sel_sharp_only(),
            "toggle_fs_spatial": lambda: st().toggle_frame_sel_spatial(),
            "toggle_fs_overlap_only": lambda: st().toggle_frame_sel_overlap_only(),
            "toggle_slam_no_dense": lambda: st().toggle_slam_no_dense(),
            "toggle_slam_ignore_sky": lambda: st().toggle_slam_ignore_sky(),
            "toggle_step5_cameras": lambda: st().toggle_step5_cameras(),
            "cycle_camera_color_mode": lambda: st().cycle_camera_color_mode(),
            "train": lambda: st().train(choose_destination=True),
            "export_dataset": lambda: st().export_dataset(),
            "cancel_handoff": lambda: st().cancel_handoff(),
            "open_training_tab": lambda: st().open_training_tab(),
        }
        for name, fn in events.items():
            model.bind_event(name, lambda *_a, fn=fn: fn())

        self._handle = model.get_handle()
        self._handle.update_record_list("log_profiles", [
            {"value": f"builtin:{profile['id']}", "name": profile["name"]} for profile in lf.capture.log_profiles()
        ])
        st().rail_handle = self._handle

    def on_mount(self, doc):
        self._doc = doc
        self._mount_telemetry(doc)
        self._queue_sig = None
        self._recent_rows = None
        self._shelf_built = False
        self._clips_sig = None
        self._submap_workers_sig = None
        self._color_legend_sig = None
        self._camera_masks_sig = None
        self._interval_sig = None
        self._interval_focus = None
        self._thumb_path = ""
        s = self._controller()
        s.ensure_hooks()
        s.rail_handle = self._handle
        s.rail_doc = doc
        doc.add_event_listener("keydown", lambda ev: self._controller().on_rml_key(ev))

    @staticmethod
    def _mount_telemetry(doc):
        # Install the readouts once on rail templates that lack the bindings.
        query = getattr(doc, "query_selector", None)
        if not query or query('[data-attr-title="slam_timing"]') is not None:
            return
        rows = (
            (".cs-truth", """
                <span class="cs-readout" data-if="mask_timing != ''" data-attr-title="mask_timing">{{mask_timing}}</span>
            """),
            (".cs-follow-pill", """
                <span class="cs-readout" data-if="slam_rate != ''" data-attr-title="slam_rate_hint">{{slam_rate}}</span>
                <span class="cs-readout" data-if="slam_timing != ''" data-attr-title="slam_timing">{{slam_timing}}</span>
                <span class="cs-readout" data-if="slam_summary != ''" data-attr-title="slam_summary">{{slam_summary}}</span>
            """),
            (".cs-result-dim", """
                <span class="cs-result-dim" data-if="slam_summary != ''" data-attr-title="slam_summary">{{slam_summary}}</span>
            """),
        )
        for selector, markup in rows:
            anchor = query(selector)
            if anchor is not None:
                anchor.parent().insert_before("div", anchor).set_inner_rml(markup)

    def on_visibility_changed(self, visible):
        if not visible:
            s = self._existing_controller()
            if s is not None and hasattr(s, "set_hovered_legend_bucket"):
                s.set_hovered_legend_bucket(None)

    def on_unmount(self, doc):
        s = self._existing_controller()
        if s is not None:
            if hasattr(s, "set_hovered_legend_bucket"):
                s.set_hovered_legend_bucket(None)
            if s.rail_handle is self._handle:
                s.rail_handle = None
            if s.rail_doc is doc:
                s.rail_doc = None
        doc.remove_data_model(MODEL)
        self._handle = None
        self._doc = None
        self._clip_drag = None
        self._extraction_job_action = None
        self._extraction_stop_focused = False

    def on_visibility_changed(self, visible):
        if not visible:
            self._extraction_job_action = None
            self._extraction_row_focus = None

    def _start_extraction(self, action, **kwargs):
        s = self._controller()
        was_running = s.extraction.future is not None
        s.extraction.start(s, **kwargs)
        if not was_running and s.extraction.future is not None:
            self._extraction_job_action = action
            self._extraction_stop_focused = False

    def _update_extraction_job_focus(self, doc, s):
        if self._extraction_job_action is None:
            return
        if s.stage != OUTPUT:
            self._extraction_job_action = None
            return
        if s.extraction.future is not None:
            if not self._extraction_stop_focused:
                stop = doc.get_element_by_id("ex-stop")
                if stop is not None:
                    if stop.focus():
                        self._extraction_stop_focused = True
                        stop.add_event_listener("blur", lambda _: self._release_extraction_job_focus(s))
                    else:
                        self._extraction_job_action = None
            return
        focused = doc.query_selector(":focus")
        if focused is not None and focused.id not in ("", "ex-stop"):
            self._extraction_job_action = None
            return
        action = doc.get_element_by_id(self._extraction_job_action)
        if action is None or action.has_attribute("disabled"):
            action = doc.get_element_by_id("ex-queue-add")
        if action is not None:
            self._extraction_job_action = None
            action.focus()

    def _release_extraction_job_focus(self, s):
        if s.extraction.future is not None:
            self._extraction_job_action = None

    def on_update(self, doc):
        s = self._controller()
        if not ((s.snap or {}).get("submap_merge_summary") or {}).get("valid"):
            self._details_open = self._clips_open = self._flagged_only = False
            self._diag_input = self._diag = None
        if self._recent_rows is not None:
            if s.stage != 1 or s.loading:
                self._recent_rows = None
                s.touch(timeline=False)
            elif not self._shelf_built and doc.get_element_by_id("cs-shelf") is not None:
                self._build_shelf(doc, self._recent_rows)
                self._shelf_built = True
        output = s.stage == OUTPUT and s.source_kind == "video" and len(s.clips) > 1
        reviewing = s.stage == 2 and len(s.clips) > 1
        list_id = "cs-output-clips" if output else "cs-range-clips" if reviewing else "cs-clips"
        if not s.capture_path or doc.get_element_by_id(list_id) is None:
            self._end_clip_drag(None)
            self._clips_sig = None
        else:
            clips = s.clips
            can_edit = not output and not s.loading and (reviewing or s.can_edit_videos())
            reorder = can_edit and not reviewing and s.can_reorder_videos()
            active = s.extraction.target_index(s) if s.extraction.enabled and (output or reviewing) else s.active_clip_index()
            mask_exports = (tuple(s.extraction.clip_has_people_mask(s, i) for i in range(len(clips)))
                            if output and s.extraction.people_masks_only(s) else None)
            csig = (list_id, s.source, can_edit, reorder, active, mask_exports,
                    s.range_rev if reviewing or output else tuple(s.dropped_mask_paths),
                    (s.extraction.selected_queue_path, tuple(
                        (key, value.count, value.error, value.stopped, value.warning, value.included_in)
                        for key, value in s.extraction.results.items())) if output else (),
                    None if reviewing or output else (s.input_color, tuple(sorted(s.clip_input_colors.items())),
                                                       s.loading, s.input_color_locked()))
            if csig != self._clips_sig:
                self._build_clips(doc, clips, can_edit, list_id=list_id, reviewing=reviewing, mask_exports=mask_exports)
                self._clips_sig = csig
        cam_masks_el = doc.get_element_by_id("cs-camera-masks") if s.capture_path and s.stage == 3 else None
        if cam_masks_el is None:
            self._camera_masks_sig = None
        else:
            can_edit_static = (
                s.can_edit_static_masks()
                if hasattr(s, "can_edit_static_masks")
                else (not s.mask_edit_locked() and s.can_edit_masks() and not s.slam_in_progress())
            )
            locked = not can_edit_static
            target_count = s.mask_target_count() if hasattr(s, "mask_target_count") else max(1, int(s.lens_count))
            label_fn = s.mask_target_label if hasattr(s, "mask_target_label") else s.lens_label
            dir_fn = s.lens_mask_dir_paths if hasattr(s, "lens_mask_dir_paths") else (lambda _l: ())
            msig = (
                s.source,
                target_count,
                tuple(label_fn(l) for l in range(target_count)),
                tuple(tuple(s.lens_static_mask_paths(l)) for l in range(target_count)),
                tuple(tuple(dir_fn(l)) for l in range(target_count)),
                locked,
                lf.ui.get_current_language() if hasattr(lf.ui, "get_current_language") else "",
            )
            if msig != self._camera_masks_sig:
                self._build_camera_masks(doc, cam_masks_el, s, locked)
                self._camera_masks_sig = msig
        self._update_range_intervals(doc, s)
        self._update_submap_workers(doc, s)
        self._update_camera_color_legend(doc, s)
        if s.extraction.enabled:
            self._update_batch_queue(doc, s)
            self._update_extraction_job_focus(doc, s)
        thumb = str(s.metadata.get("preview_image_path", "")) if s.metadata else ""
        if thumb != self._thumb_path:
            el = doc.get_element_by_id("cs-device-thumb")
            if el is not None:
                self._thumb_path = thumb
                src = _preview_src(thumb, 128)
                if src:
                    el.set_property("decorator", f"image({src} cover center)")
                else:
                    el.remove_property("decorator")
        return False

    @staticmethod
    def _range_clip_name(s):
        index = s.active_clip_index()
        if 0 <= index < len(s.clips):
            clip = s.clips[index]
            return str(clip.get("display_name") or PurePath(clip.get("path", "")).name)
        return PurePath(s.capture_path).name

    def _update_range_intervals(self, doc, s):
        element = doc.get_element_by_id("cs-range-intervals")
        if element is None or not s.can_edit_range_intervals():
            if element is not None and self._interval_sig is not None:
                element.set_inner_rml("")
            self._interval_sig = None
            self._interval_focus = None
            return
        index = s.active_clip_index()
        intervals = s.range_intervals(index)
        selected = s.selected_range_interval()
        signature = (s.source, index, s.range_rev, intervals, selected)
        if signature == self._interval_sig:
            return
        self._interval_sig = signature
        first, _ = s.review_clip_span(index) or (0, len(s.frame_times))
        origin = s.frame_times[first]
        remove = html_lib.escape(lf.ui.tr("common.remove"), quote=True)
        rows = []
        for i, interval in enumerate(intervals):
            a, b = interval
            frame_label = " – ".join((str(a - first + 1), str(b - first)))
            start = controller_mod.fmt_clock(s.frame_times[a] - origin)
            end = controller_mod.fmt_clock(s.frame_times[b - 1] - origin)
            label = " – ".join((start, end))
            remove_label = " ".join((remove, label))
            active = interval == selected
            rows.append(
                f'<div class="cs-clip-row{" is-active" if active else ""}">'
                f'<button type="button" class="cs-clip-text cs-range-interval-row" id="cs-interval-{i}" '
                f'aria-pressed="{str(active).lower()}" title="{frame_label}"><span class="cs-clip-name">{label}</span></button>'
                f'<button type="button" class="cs-clip-rm" id="cs-interval-remove-{i}" '
                f'title="{remove}" aria-label="{remove_label}"'
                f'{" disabled" if len(intervals) == 1 else ""}>×</button></div>')
        restore_focus = self._interval_focus
        element.set_inner_rml("".join(rows))
        context = (s.source, index, s.range_rev)

        def edit_interval(span, remove=False):
            if context != (s.source, s.active_clip_index(), s.range_rev) or not s.can_edit_range_intervals():
                return
            if remove:
                row = intervals.index(span)
                next_row = row + 1 if row + 1 < len(intervals) else row - 1
                self._interval_focus = (s.source, index, intervals[next_row]) if len(intervals) > 1 else None
                s.set_range_interval(index, span, None)
            else:
                s.select_range_interval(span)

        for i, interval in enumerate(intervals):
            select = element.get_element_by_id(f"cs-interval-{i}")
            remove_button = element.get_element_by_id(f"cs-interval-remove-{i}")
            select.add_event_listener("click", lambda _, span=interval: edit_interval(span))
            remove_button.add_event_listener("click", lambda _, span=interval: edit_interval(span, remove=True))
            key = (s.source, index, interval)
            select.add_event_listener("focus", lambda _, key=key: setattr(self, "_interval_focus", key))
            select.add_event_listener("blur", lambda _, key=key: self._clear_interval_focus(key))
            if key == restore_focus:
                select.focus()

    def _clear_interval_focus(self, key):
        if self._interval_focus == key:
            self._interval_focus = None

    def _update_batch_queue(self, doc, s):
        el = doc.get_element_by_id("ex-batch-queue")
        if el is None:
            self._queue_sig = None
            return
        ex = s.extraction
        rows = [(path, ex.queue_errors.get(path) or _extraction_summary(ex.results.get(path), ex.results),
                 path == ex.selected_queue_path) for path in ex.queued]
        if rows == self._queue_sig:
            return
        self._queue_sig = rows
        restore_focus = self._extraction_row_focus
        remove = html_lib.escape(lf.ui.tr("video_extractor.remove_video"), quote=True)
        el.set_inner_rml("".join(
            f'<div class="cs-clip-row{" is-active" if active else ""}" title="{html_lib.escape(path, quote=True)}">'
            f'<button type="button" class="cs-clip-text ex-queue-edit" id="ex-queue-edit-{i}" '
            f'aria-pressed="{str(active).lower()}">'
            f'<span class="cs-clip-name">{html_lib.escape(PurePath(path).name)}</span>'
            f'<span class="cs-clip-meta">{html_lib.escape(status)}</span></button>'
            f'<button type="button" class="cs-clip-rm" id="ex-queue-remove-{i}" '
            f'title="{remove}" aria-label="{remove}">×</button></div>'
            for i, (path, status, active) in enumerate(rows)
        ))
        for i, (path, _, _) in enumerate(rows):
            button = el.get_element_by_id(f"ex-queue-edit-{i}")
            self._bind_extraction_row_focus(button, ("queue", path), restore_focus)
            button.add_event_listener("click", lambda _event, path=path: ex.select_queued(s, path))
            remove_button = el.get_element_by_id(f"ex-queue-remove-{i}")
            self._bind_extraction_row_focus(remove_button, ("queue-remove", path), restore_focus)
            remove_button.add_event_listener(
                "click", lambda _event, path=path: ex.remove_queued(s, path))

        if (restore_focus is not None and restore_focus[0] == "queue-remove"
                and restore_focus[1] not in ex.queued):
            self._extraction_row_focus = None
            fallback = el.get_element_by_id("ex-queue-edit-0") if rows else doc.get_element_by_id("ex-queue-add")
            if fallback is not None:
                fallback.focus()

    def _bind_extraction_row_focus(self, button, key, restore_focus):
        button.add_event_listener("focus", lambda _event: setattr(self, "_extraction_row_focus", key))

        def blur(_event):
            if self._extraction_row_focus == key:
                self._extraction_row_focus = None

        button.add_event_listener("blur", blur)
        if key == restore_focus:
            button.focus()

    def _select_extraction_clip(self, index, timestamp):
        state = self._controller()
        if not state.extraction.select_clip(state, index):
            return
        state.seek(timestamp)

    def _build_clips(self, doc, clips, can_edit: bool, *, list_id="cs-clips", reviewing=False, mask_exports=None):
        el = doc.get_element_by_id(list_id)
        if el is None:
            return
        self._end_clip_drag(None)
        html = []
        s = self._controller()
        reorder = can_edit and not reviewing and s.can_reorder_videos()
        drag_label = html_lib.escape(lf.ui.tr("capture.reorder_clip"), quote=True) if reorder else ""
        prefix = "cs-range-clip" if reviewing else "cs-clip"
        active = s.extraction.target_index(s) if s.extraction.enabled and (reviewing or list_id == "cs-output-clips") else s.active_clip_index()
        remove = html_lib.escape(lf.ui.tr("video_extractor.remove_video"), quote=True)
        choose_colors = not reviewing and len(clips) > 1 and s.input_color_available()
        show_take_groups = (
            not reviewing
            and len(clips) > 1
            and any(int(c.get("take_group_index", -1)) >= 0 for c in clips)
        )
        group_counts: dict[int, int] = {}
        render_order: list[int] = list(range(len(clips)))
        if show_take_groups:
            group_buckets: dict[int, list[int]] = {}
            group_order: list[int] = []
            ungrouped_indices: list[int] = []
            for idx, c in enumerate(clips):
                gi = int(c.get("take_group_index", -1))
                if gi >= 0:
                    if gi not in group_buckets:
                        group_buckets[gi] = []
                        group_order.append(gi)
                    group_buckets[gi].append(idx)
                else:
                    ungrouped_indices.append(idx)
            for gi, members in group_buckets.items():
                group_counts[gi] = len(members)
            render_order = []
            for gi in group_order:
                render_order.extend(group_buckets[gi])
            render_order.extend(ungrouped_indices)
        if not reviewing:
            self._clip_render_order = list(render_order)
        last_take_group: int | None = None
        for vis_pos, i in enumerate(render_order):
            c = clips[i]
            if show_take_groups:
                gi = int(c.get("take_group_index", -1))
                if gi != last_take_group:
                    last_take_group = gi
                    if gi >= 0:
                        tlabel = str(c.get("take_start_label") or "")
                        cnt = group_counts.get(gi, 1)
                        if tlabel:
                            g_title = _tr("capture.take_group_header", "Group {index} · {time} ({count} clips)").format(
                                index=gi + 1, time=tlabel, count=cnt,
                            )
                        else:
                            g_title = _tr("capture.take_group_header_notime", "Group {index} ({count} clips)").format(
                                index=gi + 1, count=cnt,
                            )
                    else:
                        g_title = _tr("capture.take_group_ungrouped", "Ungrouped")
                    html.append(
                        f'<div class="cs-take-group-head">'
                        f'<span class="cs-take-group-title">{html_lib.escape(g_title)}</span>'
                        f'</div>'
                    )
            path = str(c.get("path", ""))
            title = html_lib.escape(path, quote=True)
            name = html_lib.escape(str(c.get("display_name") or PurePath(path).name))
            w = int(c.get("width", 0) or 0)
            h = int(c.get("height", 0) or 0)
            dur = controller_mod.fmt_clock(float(c.get("duration", 0.0) or 0.0), False)
            meta = f"{w}×{h} · {dur}" if w > 0 and h > 0 else dur
            action, glyph = remove, "×"
            if list_id == "cs-output-clips":
                if s.clip_is_excluded(i) or (s.extraction.ordinary(s) and not s.extraction.segments(s, i)):
                    meta = lf.ui.tr("capture.clip_excluded")
                else:
                    if path in s.extraction.results:
                        meta = _extraction_summary(s.extraction.results[path])
                    if mask_exports is not None:
                        key = "video_extractor.reviewed_masks_enabled" if mask_exports[i] else "video_extractor.reviewed_masks_inactive"
                        meta += f" · {lf.ui.tr(key)}"
                meta = html_lib.escape(meta)
            if reviewing:
                span = s.review_clip_span(i)
                kept = s.clip_kept_frames(span) if span is not None else None
                intervals = s.range_intervals(i) if kept is not None else ()
                if kept is None:
                    meta = lf.ui.tr("capture.clip_excluded")
                elif len(intervals) > 1:
                    meta = f"{len(intervals)} · {lf.ui.tr('video_extractor.kept_ranges')}"
                else:
                    origin = s.frame_times[span[0]]
                    a = controller_mod.fmt_clock(s.frame_times[kept[0]] - origin)
                    b = controller_mod.fmt_clock(s.frame_times[kept[1] - 1] - origin)
                    meta = f"{a} – {b}"
                if s.clip_is_excluded(i):
                    action, glyph = lf.ui.tr("capture.clip_include_action"), "+"
                else:
                    action = lf.ui.tr("capture.clip_exclude_action")
                action = html_lib.escape(action, quote=True)
            selected = " is-active" if i == active and (
                list_id != "cs-output-clips" or not s.extraction.selected_queue_path) else ""
            can_remove = can_edit and (reviewing or s.can_remove_video(i))
            rm_btn = (f'<button type="button" class="cs-clip-rm" id="{prefix}-rm-{i}"'
                      f' title="{action}" aria-label="{action}">{glyph}</button>') if can_remove else ""
            grip = (f'<span class="cs-clip-grip" id="{prefix}-grip-{i}"'
                    f' title="{drag_label}" aria-label="{drag_label}">'
                    '<img src="../icon/scene/grip.png"/></span>') if reorder else ""
            badge, color_select = (self._clip_color_control(s, i, f"{prefix}-color-{i}") if choose_colors
                                   else ("", ""))
            calib_badge = ""
            if not reviewing:
                c_style, c_label, c_tip = s.clip_calib_badge(i)
                if c_label:
                    calib_badge = (
                        f'<span class="cs-pill cs-clip-pill {c_style}"'
                        f' title="{html_lib.escape(c_tip, quote=True)}">{html_lib.escape(c_label)}</span>'
                    )
            tag = "button" if s.extraction.enabled and (reviewing or list_id == "cs-output-clips") else "div"
            attrs = (f' type="button" id="{prefix}-target-{i}" class="cs-clip-text ex-queue-edit"'
                     f' aria-pressed="{str(bool(selected)).lower()}"') if tag == "button" else ' class="cs-clip-text"'
            row = (
                f'<div class="cs-clip-row{selected}" id="{prefix}-{i}" title="{title}">'
                f'{grip}<span class="cs-clip-idx" id="{prefix}-idx-{i}">{vis_pos + 1}</span>'
                f'<{tag}{attrs}><span class="cs-clip-name">{name}</span>'
                f'<div class="cs-clip-facts"><span class="cs-clip-meta">{meta}</span>{badge}{calib_badge}</div>{color_select}</{tag}>'
                f'{rm_btn}</div>'
            )
            html.append(f'<div class="cs-clip-slot" id="{prefix}-slot-{i}">{row}</div>' if reorder else row)
        rows = "".join(html)
        restore_focus = self._extraction_row_focus
        el.set_inner_rml(f'<div class="cs-clip-slots" id="cs-clip-slots">{rows}</div>' if reorder else rows)
        if reorder:
            slots = doc.get_element_by_id("cs-clip-slots")
            if slots is not None:
                slots.add_event_listener("dragdrop", self._drop_clip)
        for i, c in enumerate(clips):
            row = doc.get_element_by_id(f"{prefix}-{i}")
            if row is not None:
                start_t = float(c.get("start_time", 0.0) or 0.0)
                if s.extraction.enabled and (reviewing or list_id == "cs-output-clips"):
                    target = doc.get_element_by_id(f"{prefix}-target-{i}")
                    if target is not None:
                        self._bind_extraction_row_focus(target, (list_id, c.get("path")), restore_focus)
                        target.add_event_listener("click", lambda _e, idx=i, t=start_t: self._select_extraction_clip(idx, t))
                else:
                    row.add_event_listener("click", lambda _e, t=start_t: self._controller().seek(t))
            color_select = doc.get_element_by_id(f"{prefix}-color-{i}") if choose_colors else None
            if color_select is not None:
                # The row seeks to its clip when clicked.
                color_select.add_event_listener("click", lambda ev: ev.stop_propagation())
                color_select.add_event_listener(
                    "change", lambda ev, path=c.get("path"): self._set_clip_input_color(ev, path))
                if self._clip_color_focus_path == c.get("path"):
                    self._clip_color_focus_path = None
                    color_select.focus()
            if reorder and row is not None:
                grip = doc.get_element_by_id(f"{prefix}-grip-{i}")
                if grip is not None:
                    grip.set_attribute("aria-keyshortcuts", "ArrowUp ArrowDown")
                    grip.add_event_listener("dragstart", lambda ev, idx=i: self._start_clip_drag(ev, idx))
                    grip.add_event_listener("drag", self._move_clip_drag)
                    grip.add_event_listener("dragend", self._end_clip_drag)
                    grip.add_event_listener("keydown", lambda ev, idx=i: self._reorder_clip_with_key(ev, idx))
                    if self._clip_focus_path == c.get("path"):
                        self._clip_focus_path = None
                        grip.set_class("has-restored-focus", True)
                        grip.add_event_listener("blur", self._clear_clip_focus_style)
                        grip.add_event_listener("mousedown", self._clear_clip_focus_style)
                        grip.focus()
                slot = doc.get_element_by_id(f"{prefix}-slot-{i}")
                if slot is not None:
                    slot.add_event_listener("dragover", lambda _ev, idx=i: self._preview_clip_drop(idx))
            if can_edit:
                rm = doc.get_element_by_id(f"{prefix}-rm-{i}")
                if rm is not None:
                    if s.extraction.enabled and reviewing:
                        self._bind_extraction_row_focus(rm, ("range-toggle", c.get("path")), restore_focus)

                    def _on_rm(ev, idx=i):
                        ev.stop_propagation()
                        if reviewing:
                            self._controller().toggle_clip_exclusion(idx)
                        else:
                            self._controller().remove_video(idx)
                    rm.add_event_listener("click", _on_rm)

    def _update_submap_workers(self, doc, s) -> None:
        el = doc.get_element_by_id("cs-submap-workers")
        snap = s.snap or {}
        workers = snap.get("submap_workers") or []
        if el is None or not workers or s.stage != 4:
            if el is not None and self._submap_workers_sig is not None:
                el.set_inner_rml("")
            self._submap_workers_sig = None
            return
        followed_idx = int(snap.get("followed_submap_index", -1))
        requested_idx = int(snap.get("requested_submap_index", -1))
        parallel_active = bool(snap.get("parallel_submap_active", False))
        sig = (
            followed_idx,
            requested_idx,
            parallel_active,
            s.slam_phase,
            tuple(
                (
                    int(w.get("chunk_index", w.get("clip_index", i))),
                    int(w.get("clip_index", 0)),
                    str(w.get("state", "queued")),
                    int(round(float(w.get("progress", 0.0)) * 100)),
                    int(w.get("keyframes", 0)),
                    round(float(w.get("median_reproj_px", 0.0)), 2),
                    int(w.get("rot_priors", 0)),
                    int(w.get("orphan_submaps", 0)),
                    bool(w.get("empty_warning", False)),
                    bool(w.get("high_reproj_warning", False)),
                    str(w.get("warning_text", "")),
                )
                for i, w in enumerate(workers)
            ),
        )
        if sig == self._submap_workers_sig:
            return
        self._submap_workers_sig = sig

        show_groups = any(int(w.get("take_group_index", -1)) >= 0 for w in workers)
        worker_order: list[int] = list(range(len(workers)))
        if show_groups:
            w_buckets: dict[int, list[int]] = {}
            w_group_order: list[int] = []
            w_ungrouped: list[int] = []
            for idx, w in enumerate(workers):
                gi = int(w.get("take_group_index", -1))
                if gi >= 0:
                    if gi not in w_buckets:
                        w_buckets[gi] = []
                        w_group_order.append(gi)
                    w_buckets[gi].append(idx)
                else:
                    w_ungrouped.append(idx)
            worker_order = []
            for gi in w_group_order:
                worker_order.extend(w_buckets[gi])
            worker_order.extend(w_ungrouped)
        last_group: int | None = None
        rows_html: list[str] = []
        click_hint = html_lib.escape(
            _tr("capture.submap_click_follow_hint", "Click any clip to view its live 3D map and camera preview"),
            quote=True,
        )
        done_count = 0
        any_merging = False
        for i in worker_order:
            w = workers[i]
            gi = int(w.get("take_group_index", -1))
            if show_groups and gi != last_group:
                last_group = gi
                if gi >= 0:
                    tlabel = str(
                        w.get("take_label")
                        or _tr("capture.take_group_short", "Group {index}").format(index=gi + 1)
                    )
                else:
                    tlabel = _tr("capture.take_group_ungrouped", "Ungrouped")
                rows_html.append(
                    f'<div class="cs-take-group-head">'
                    f'<span class="cs-take-group-title">{html_lib.escape(tlabel)}</span>'
                    f'</div>'
                )
            chunk_idx = int(w.get("chunk_index", w.get("clip_index", i)))
            label = html_lib.escape(str(w.get("clip_label") or f"#{chunk_idx + 1}"))
            state = str(w.get("state") or "queued")
            prog_pct = max(0, min(100, int(round(float(w.get("progress", 0.0) or 0.0) * 100))))
            kfs = int(w.get("keyframes", 0) or 0)
            reproj = float(w.get("median_reproj_px", 0.0) or 0.0)
            has_att = bool(w.get("has_attitude", False))
            rot_priors = int(w.get("rot_priors", 0) or 0)
            orphans = int(w.get("orphan_submaps", 0) or 0)
            empty_warn = bool(w.get("empty_warning", False))
            high_reproj_warn = bool(w.get("high_reproj_warning", False))
            if empty_warn:
                warn = _tr("capture.submap_warn_empty", "0 keyframes")
            elif orphans > 0:
                warn = _tr("capture.submap_warn_orphans", "{count} orphan submap(s)").format(count=orphans)
            elif high_reproj_warn or reproj > 2.5:
                warn = _tr("capture.submap_warn_high_reproj", "High reproj ({px} px)").format(px=f"{reproj:.2f}")
            else:
                warn = str(w.get("warning_text") or "")
            if state in ("done", "merging"):
                done_count += 1
            if state == "merging":
                any_merging = True

            if state == "queued":
                detail = _tr("capture.submap_state_queued", "Queued")
            elif state == "tracking":
                detail = _tr("capture.submap_state_tracking", "Tracking {pct}% · {kf} KFs").format(
                    pct=prog_pct, kf=kfs,
                )
            elif state == "done":
                parts = [_tr("capture.submap_state_done", "Done · {kf} KFs").format(kf=kfs)]
                if reproj > 0.0:
                    parts.append(f"{reproj:.2f} px")
                if has_att or rot_priors > 0:
                    parts.append(_tr("capture.submap_gyro_ok", "Gyro ✓"))
                detail = " · ".join(parts)
            elif state == "merging":
                detail = _tr("capture.submap_state_merging", "Merging · {kf} KFs").format(kf=kfs)
            elif state == "cancelled":
                detail = _tr("capture.submap_state_cancelled", "Cancelled")
            else:
                detail = _tr("capture.submap_state_failed", "Failed")

            is_followed = parallel_active and chunk_idx == followed_idx
            is_pending = (
                parallel_active
                and requested_idx >= 0
                and chunk_idx == requested_idx
                and requested_idx != followed_idx
            )
            warn_html = (
                f'<span class="cs-pill cs-clip-pill pill-warn" title="{html_lib.escape(warn, quote=True)}">'
                f'{html_lib.escape(warn)}</span>'
                if warn
                else ""
            )
            row_cls = "cs-submap-row"
            if is_followed:
                row_cls += " is-followed"
            elif is_pending:
                row_cls += " is-pending"
            rows_html.append(
                f'<div class="{row_cls}"'
                f' id="cs-submap-row-{i}" title="{click_hint}">'
                f'<span class="cs-submap-dot state-{html_lib.escape(state)}"></span>'
                f'<div class="cs-submap-text">'
                f'<span class="cs-submap-name">{label}</span>'
                f'<div class="cs-submap-meta-row">'
                f'<span class="cs-submap-detail">{html_lib.escape(detail)}</span>{warn_html}'
                f'</div></div></div>'
            )

        if s.slam_phase == "done":
            merge_line = _tr("capture.submap_merge_done", "Merge & Global BA — Done")
            merge_cls = "state-done"
        elif any_merging:
            merge_line = _tr("capture.submap_merge_running", "Merge & Global BA — Running…")
            merge_cls = "state-merging"
        else:
            merge_line = _tr("capture.submap_merge_waiting", "Merge & Global BA — Waiting ({done}/{total} done)").format(
                done=done_count, total=len(workers),
            )
            merge_cls = "state-queued"
        rows_html.append(
            f'<div class="cs-submap-footer">'
            f'<span class="cs-submap-dot {merge_cls}"></span>'
            f'<span class="cs-submap-detail">{html_lib.escape(merge_line)}</span>'
            f'</div>'
        )
        el.set_inner_rml("".join(rows_html))
        for i in worker_order:
            w = workers[i]
            row = doc.get_element_by_id(f"cs-submap-row-{i}")
            if row is not None:
                chunk_idx = int(w.get("chunk_index", w.get("clip_index", i)))
                row.add_event_listener(
                    "click", lambda _e, cid=chunk_idx: controller_mod.get().set_followed_submap(cid),
                )

    def _update_camera_color_legend(self, doc, s) -> None:
        el = doc.get_element_by_id("cs-camera-color-legend")
        entries = (
            s.camera_color_legend_entries()
            if (s.stage == 5 and hasattr(s, "camera_color_legend_entries"))
            else [(idx, col, lbl) for idx, (col, lbl) in enumerate(s.camera_color_legend_items())]
            if s.stage == 5
            else []
        )
        if el is None or not entries:
            if el is not None and self._color_legend_sig is not None:
                el.set_inner_rml("")
                if hasattr(s, "set_hovered_legend_bucket"):
                    s.set_hovered_legend_bucket(None)
            self._color_legend_sig = None
            return
        sig = tuple(entries)
        if sig == self._color_legend_sig:
            return
        self._color_legend_sig = sig
        chips = [
            f'<span class="cs-legend-item" id="cs-legend-item-{idx}" title="{html_lib.escape(label, quote=True)}">'
            f'<span class="cs-legend-swatch" style="background-color: {hex_col};"></span>'
            f'<span class="cs-legend-label">{html_lib.escape(label)}</span>'
            f'</span>'
            for idx, (_bucket, hex_col, label) in enumerate(entries)
        ]
        el.set_inner_rml("".join(chips))
        for idx, (bucket, _hex_col, _label) in enumerate(entries):
            item = doc.get_element_by_id(f"cs-legend-item-{idx}")
            if item is not None:
                item.add_event_listener(
                    "mouseover",
                    lambda _e, b=bucket: controller_mod.get().set_hovered_legend_bucket(b),
                )
                item.add_event_listener(
                    "mouseout",
                    lambda _e: controller_mod.get().set_hovered_legend_bucket(None),
                )

    @staticmethod
    def _vis_cutaway_label() -> str:
        mode = getattr(controller_mod.get(), "cutaway_mode", "auto")
        if mode == "auto":
            return _tr("capture.vis_cutaway_auto", "Cutaway: Auto")
        if mode == "on":
            return _tr("capture.vis_cutaway_on", "Cutaway: On")
        return _tr("capture.vis_cutaway", "Cutaway")

    @staticmethod
    def _exec_mode_text() -> str:
        info = controller_mod.get().slam_execution_mode()
        if not info:
            return ""
        if info["mode"] == "parallel":
            return _tr(
                "capture.slam_parallel",
                "Parallel submaps ({count} clips · up to {workers} workers)",
            ).format(count=info["clips"], workers=info["workers"])
        return _tr("capture.slam_sequential", "Sequential (clip-by-clip)")

    @staticmethod
    def _exec_mode_hint() -> str:
        info = controller_mod.get().slam_execution_mode()
        if info and info.get("reason_non_default_range"):
            return _tr(
                "capture.slam_parallel_hint",
                "Reset the range in step 2 to use parallel submap merging.",
            )
        return ""

    @staticmethod
    def _followed_submap_text() -> str:
        snap = controller_mod.get().snap or {}
        label = str(snap.get("followed_submap_label") or "")
        if not label:
            return ""
        return _tr("capture.following_submap_local", "Following: {label} (local frame)").format(label=label)

    @staticmethod
    def _sky_audit_text() -> str:
        snap = controller_mod.get().snap or {}
        rej = int(snap.get("sky_masked_keypoints", 0) or 0)
        frac = float(snap.get("sky_fraction", 0.0) or 0.0)
        return _tr("capture.sky_filter_audit", "Sky filter: {count} sky keypoints ignored ({pct}% sky)").format(
            count=f"{rej:,}", pct=int(round(max(0.0, min(1.0, frac)) * 100.0)),
        )

    def _diagnostics(self):
        s = controller_mod.get()
        snap = s.snap or {}
        proposal = s.frame_proposal if s._proposal_future is None else None
        # The controller replaces snapshots and proposals when publishing new results.
        key = (snap.get("submap_merge_summary"), (proposal or {}).get("proposed_by_clip"),
               snap.get("source_video_paths"), s.slam_phase, snap.get("depth_error"),
               snap.get("lost_frames"), snap.get("depth_accepted"), snap.get("depth_points"),
               snap.get("depth_seconds"), snap.get("depth_total"), snap.get("depth_views"),
               lf.ui.get_current_language())
        if self._diag_input != key:
            self._diag = merge_details(snap, proposal, s.slam_phase == "done")
            self._diag_input = key
            if not self._diag.flagged:
                self._flagged_only = False
        return self._diag

    def _toggle_diagnostics(self, action):
        if action == "details":
            self._details_open = not self._details_open
        elif action == "clips":
            self._clips_open = not self._clips_open
        else:
            self._flagged_only = action == "flagged"
        controller_mod.get().touch(timeline=False)

    def _copy_diagnostics(self):
        d = self._diagnostics()
        lines = [self._result_line(), self._result_line2(), self._merge_summary_line(), d.status,
                 self._merge_disconnected_text(), self._merge_ba_budget_warning(), d.warnings,
                 d.metrics, d.distribution]

        def escape(text):
            # Keep filenames literal when the report is pasted into a GitHub issue.
            escaped = html_lib.escape(text, quote=False)
            escaped = re.sub(r"([\\|`*_\[\]~])", r"\\\1", escaped)
            return re.sub(r"([@#])(?=\w)", r"`\1`", escaped)

        report = [f"- {escape(line)}" for text in lines for line in text.splitlines() if line]
        if d.clips:
            tr = lf.ui.tr
            headers = (tr("capture.diag_clips"), tr("capture.diag_proposed"), tr("logging.warnings_errors"))
            report.extend(["", "| " + " | ".join(map(escape, headers)) + " |", "| --- | ---: | --- |"])
            report.extend(f"| {escape(clip)} | {value} | {escape(issue)} |" for clip, value, issue in d.clips)
        lf.ui.set_clipboard_text("\n".join(report))

    @staticmethod
    def _merge_summary_line() -> str:
        ms = ((controller_mod.get().snap or {}).get("submap_merge_summary") or {})
        if not ms.get("valid"):
            return ""
        return _tr(
            "capture.merge_summary_line",
            "Merged {merged}/{total} submaps · {landmarks} fused landmarks",
        ).format(
            merged=int(ms.get("submaps_merged", 0) or 0),
            total=int(ms.get("submaps_total", 0) or 0),
            landmarks=f"{int(ms.get('fused_landmarks', 0) or 0):,}",
        )

    @staticmethod
    def _merge_disconnected_text() -> str:
        ms = ((controller_mod.get().snap or {}).get("submap_merge_summary") or {})
        if not ms.get("valid"):
            return ""
        parts: list[str] = []
        disc_names = [str(n) for n in (ms.get("disconnected_clip_names") or ()) if n]
        if disc_names:
            parts.append(
                _tr("capture.merge_disconnected_clips", "Unmerged clips (no visual overlap): {clips}").format(
                    clips=", ".join(disc_names),
                )
            )
        empty_names = [str(n) for n in (ms.get("empty_clip_names") or ()) if n]
        if empty_names:
            parts.append(
                _tr("capture.merge_empty_clips", "Clips with 0 keyframes: {clips}").format(
                    clips=", ".join(empty_names),
                )
            )
        failed_names = [str(n) for n in (ms.get("failed_clip_names") or ()) if n]
        if failed_names:
            parts.append(
                _tr("capture.merge_failed_clips", "Failed clips: {clips}").format(
                    clips=", ".join(failed_names),
                )
            )
        cancelled = int(ms.get("submaps_cancelled", 0) or 0)
        if cancelled > 0:
            parts.append(_tr("capture.merge_cancelled_count", "{count} cancelled").format(count=cancelled))
        return " ".join(" · ".join(parts).splitlines())

    @staticmethod
    def _merge_ba_budget_warning() -> str:
        ms = ((controller_mod.get().snap or {}).get("submap_merge_summary") or {})
        if not ms.get("valid") or not ms.get("global_ba_budget_exhausted"):
            return ""
        return _tr(
            "capture.merge_ba_budget_warning",
            "Global refinement hit its time limit — try lowering SLAM FPS for very long captures.",
        )

    @staticmethod
    def _camera_color_label() -> str:
        mode = getattr(controller_mod.get(), "camera_color_mode", "default")
        if mode == "clip":
            return _tr("capture.color_by_clip_on", "Color: By clip")
        if mode == "group":
            return _tr("capture.color_by_group_on", "Color: By group")
        return _tr("capture.color_by_clip_off", "Color by clip")

    @staticmethod
    def _build_camera_masks(doc, container, s, locked: bool) -> None:
        tr = lf.ui.tr
        add_label = html_lib.escape(tr("capture.mask_add_file"))
        rm_label = html_lib.escape(tr("capture.mask_remove_file"), quote=True)
        disabled = ' disabled="disabled"' if locked else ""
        rm_title = "" if locked else f' title="{rm_label}"'
        groups_html = []
        rm_bindings: list[tuple[str, int, str]] = []
        dir_rm_bindings: list[tuple[str, int, str]] = []
        target_count = s.mask_target_count() if hasattr(s, "mask_target_count") else max(1, int(s.lens_count))
        dir_fn = s.lens_mask_dir_paths if hasattr(s, "lens_mask_dir_paths") else (lambda _l: ())
        for lens in range(target_count):
            label = html_lib.escape(
                s.mask_target_label(lens) if hasattr(s, "mask_target_label") else s.lens_label(lens)
            )
            paths = s.lens_static_mask_paths(lens)
            dirs = dir_fn(lens)
            files_html = []
            for idx, mpath in enumerate(paths):
                name = html_lib.escape(os.path.basename(mpath))
                full = html_lib.escape(mpath, quote=True)
                rm_id = f"cs-cam-mask-rm-{lens}-{idx}"
                rm_bindings.append((rm_id, lens, mpath))
                files_html.append(
                    f'<div class="cs-cam-mask-file" title="{full}">'
                    f'<span class="cs-cam-mask-name">{name}</span>'
                    f'<button type="button" class="cs-cam-mask-rm" id="{rm_id}"'
                    f'{rm_title} aria-label="{rm_label}"{disabled}>&#215;</button>'
                    f'</div>'
                )
            for idx, dpath in enumerate(dirs):
                base = os.path.basename(dpath.rstrip("/\\")) or dpath
                name = html_lib.escape(f"{base}/")
                full = html_lib.escape(dpath, quote=True)
                rm_id = f"cs-cam-mask-dir-rm-{lens}-{idx}"
                dir_rm_bindings.append((rm_id, lens, dpath))
                files_html.append(
                    f'<div class="cs-cam-mask-file" title="{full}">'
                    f'<span class="cs-cam-mask-name">{name}</span>'
                    f'<button type="button" class="cs-cam-mask-rm" id="{rm_id}"'
                    f'{rm_title} aria-label="{rm_label}"{disabled}>&#215;</button>'
                    f'</div>'
                )
            files_block = f'<div class="cs-cam-mask-files">{"".join(files_html)}</div>' if files_html else ""
            groups_html.append(
                f'<div class="cs-cam-mask-group">'
                f'<div class="cs-cam-mask-head">'
                f'<span class="cs-cam-mask-label">{label}</span>'
                f'<button type="button" class="btn btn--secondary cs-cam-mask-add"'
                f' id="cs-cam-mask-add-{lens}"{disabled}>{add_label}</button>'
                f'</div>'
                f'{files_block}'
                f'</div>'
            )
        container.set_inner_rml("".join(groups_html))
        for lens in range(target_count):
            add_btn = doc.get_element_by_id(f"cs-cam-mask-add-{lens}")
            if add_btn is not None:
                def _on_add(ev, l=lens):
                    ev.stop_propagation()
                    self._controller().choose_lens_static_mask(l)
                add_btn.add_event_listener("click", _on_add)
        for rm_id, lens, mpath in rm_bindings:
            rm_btn = doc.get_element_by_id(rm_id)
            if rm_btn is not None:
                def _on_rm_file(ev, l=lens, p=mpath):
                    ev.stop_propagation()
                    self._controller().remove_lens_static_mask(l, p)
                rm_btn.add_event_listener("click", _on_rm_file)
        for rm_id, lens, dpath in dir_rm_bindings:
            rm_btn = doc.get_element_by_id(rm_id)
            if rm_btn is not None:
                def _on_rm_dir(ev, l=lens, p=dpath):
                    ev.stop_propagation()
                    self._controller().remove_lens_mask_dir(l, p)
                rm_btn.add_event_listener("click", _on_rm_dir)

    @staticmethod
    def _clear_clip_focus_style(event):
        event.current_target().set_class("has-restored-focus", False)

    def _visual_clip_order(self, count: int) -> list[int]:
        order = self._clip_render_order
        if len(order) == count and sorted(order) == list(range(count)):
            return list(order)
        return list(range(count))

    def _reorder_clip_with_key(self, event, index):
        key = int(event.get_parameter("key_identifier", "0"))
        if key not in (KI_UP, KI_DOWN):
            return
        event.stop_propagation()
        s = self._controller()
        count = len(s.clips)
        if not (s.can_reorder_videos() and 0 <= index < count):
            return
        order = self._visual_clip_order(count)
        vis_pos = order.index(index)
        step = -1 if key == KI_UP else 1
        target_vis = vis_pos + step
        if not 0 <= target_vis < count:
            return
        moved_path = s.clips[index]["path"]
        commit_cb = lambda p=moved_path: setattr(self, "_clip_focus_path", p)
        if order == list(range(count)):
            s.move_video(index, target_vis, on_commit=commit_cb)
            return
        # When clips are visually grouped by take, stepping across a group boundary jumps past
        # the neighboring group's span so keyboard movement always produces an immediate visible move.
        src_group = int(s.clips[index].get("take_group_index", -1))
        nbr_group = int(s.clips[order[target_vis]].get("take_group_index", -1))
        if src_group != nbr_group:
            if step < 0:
                while target_vis > 0 and int(s.clips[order[target_vis - 1]].get("take_group_index", -1)) == nbr_group:
                    target_vis -= 1
            else:
                while target_vis + 1 < count and int(s.clips[order[target_vis + 1]].get("take_group_index", -1)) == nbr_group:
                    target_vis += 1
        new_order = list(order)
        new_order.insert(target_vis, new_order.pop(vis_pos))
        if hasattr(s, "reorder_videos"):
            s.reorder_videos(new_order, on_commit=commit_cb)
        else:
            s.move_video(index, order[target_vis], on_commit=commit_cb)

    def _start_clip_drag(self, event, index):
        s = self._controller()
        doc = self._doc
        count = len(s.clips)
        if doc is None or not s.can_reorder_videos() or not 0 <= index < count:
            return
        slots = doc.get_element_by_id("cs-clip-slots")
        row = doc.get_element_by_id(f"cs-clip-{index}")
        if slots is None or row is None:
            return
        order = self._visual_clip_order(count)
        grab_offset = float(event.get_parameter("mouse_y", "0")) - row.absolute_top
        self._clip_drag = (s.source, count, index, index, grab_offset, order)
        slots.set_class("is-reordering", True)
        row.set_class("is-dragged", True)

    def _move_clip_drag(self, event):
        if self._clip_drag is None:
            return
        _, count, index, _, grab_offset, order = self._clip_drag
        doc = self._doc
        row = doc.get_element_by_id(f"cs-clip-{index}")
        slot = doc.get_element_by_id(f"cs-clip-slot-{index}")
        first = doc.get_element_by_id(f"cs-clip-slot-{order[0]}")
        last = doc.get_element_by_id(f"cs-clip-slot-{order[-1]}")
        if row is None or slot is None or first is None or last is None:
            self._end_clip_drag(event)
            return
        y = float(event.get_parameter("mouse_y", "0")) - grab_offset
        offset = min(max(y, first.absolute_top), last.absolute_top) - slot.absolute_top
        row.set_property("top", f"{offset:g}px")

    def _preview_clip_drop(self, target):
        if self._clip_drag is None:
            return
        source, count, index, previous, grab_offset, order = self._clip_drag
        if source is not self._controller().source or not 0 <= target < count or previous == target:
            return
        doc = self._doc
        # Keep the hit targets in their original slots while moving the cards in visual order.
        slots, rows, badges = [
            [doc.get_element_by_id(f"cs-clip-{prefix}{i}") for i in range(count)]
            for prefix in ("slot-", "", "idx-")
        ]
        if any(el is None for elements in (slots, rows, badges) for el in elements):
            self._end_clip_drag(None)
            return
        self._clip_drag = (source, count, index, target, grab_offset, order)
        src_vis = order.index(index)
        dst_vis = order.index(target)
        preview_order = list(order)
        preview_order.insert(dst_vis, preview_order.pop(src_vis))
        for vis_pos, clip in enumerate(preview_order):
            if clip != index:
                slot_clip = order[vis_pos]
                offset = slots[slot_clip].absolute_top - slots[clip].absolute_top
                rows[clip].set_property("top", f"{offset:g}px")
            badges[clip].set_inner_rml(str(vis_pos + 1))

    def _end_clip_drag(self, _event):
        drag, self._clip_drag = self._clip_drag, None
        doc = self._doc
        if drag is None or doc is None:
            return
        slots = doc.get_element_by_id("cs-clip-slots")
        if slots is not None:
            slots.set_class("is-reordering", False)
        order = drag[5] if len(drag) > 5 else list(range(drag[1]))
        for vis_pos, clip in enumerate(order):
            row = doc.get_element_by_id(f"cs-clip-{clip}")
            if row is not None:
                row.remove_property("top")
                row.set_class("is-dragged", False)
            badge = doc.get_element_by_id(f"cs-clip-idx-{clip}")
            if badge is not None:
                badge.set_inner_rml(str(vis_pos + 1))

    def _drop_clip(self, event):
        drag = self._clip_drag
        if drag is None:
            return
        self._end_clip_drag(event)
        s = self._controller()
        if drag[0] is s.source:
            event.stop_propagation()
            count, src_idx, target_idx = drag[1], drag[2], drag[3]
            order = drag[5] if len(drag) > 5 else list(range(count))
            if src_idx == target_idx:
                return
            if order == list(range(count)):
                s.move_video(src_idx, target_idx)
                return
            src_vis = order.index(src_idx)
            dst_vis = order.index(target_idx)
            new_order = list(order)
            new_order.insert(dst_vis, new_order.pop(src_vis))
            if hasattr(s, "reorder_videos"):
                s.reorder_videos(new_order)
            else:
                s.move_video(src_idx, target_idx)

    def _toggle_recent(self):
        s = self._controller()
        self._recent_rows = s.recent_shelf() if self._recent_rows is None else None
        self._shelf_built = False
        s.touch(timeline=False)

    def _packed_options_open(self, controller):
        if controller.metadata.get("packed_fisheye_layout") or controller.metadata.get("assume_equirectangular"):
            return True
        if self._layout_options_source == controller.capture_path and self._layout_options_override is not None:
            return self._layout_options_override
        return bool(controller.metadata.get("packed_fisheye_suggested"))

    def _toggle_packed_options(self):
        s = self._controller()
        if not s.can_change_packed_layout() or s.source_change_blocked():
            return
        self._layout_options_override = not self._packed_options_open(s)
        self._layout_options_source = s.capture_path
        s.touch(timeline=False)

    def _open_recent(self, path):
        s = self._controller()
        self._recent_rows = None
        s.touch(timeline=False)
        open_capture(path, append_videos=True, extraction=s.extraction.enabled)

    def _build_shelf(self, doc, rows):
        el = doc.get_element_by_id("cs-shelf")
        if el is None:
            return
        html = []
        for i, r in enumerate(rows):
            src = _preview_src(r["thumb"], 128)
            thumb_style = f' style="decorator: image({src} cover center);"' if src else ""
            name_esc = html_lib.escape(str(r["name"]))
            meta_esc = html_lib.escape(str(r["meta"]))
            html.append(
                f'<div class="cs-shelf-row" id="cs-shelf-{i}">'
                f'<div class="cs-shelf-thumb"{thumb_style}></div>'
                f'<div class="cs-shelf-text"><span class="cs-shelf-name">{name_esc}</span>'
                f'<span class="cs-shelf-meta">{meta_esc}</span></div></div>'
            )
        el.set_inner_rml("".join(html))
        for i, r in enumerate(rows):
            row = doc.get_element_by_id(f"cs-shelf-{i}")
            if row is not None:
                row.add_event_listener("click", lambda _e, p=r["path"]: self._open_recent(p))

    @classmethod
    def _toggle_visuals_drawer(cls):
        s = cls._controller()
        s.show_visuals = not s.show_visuals
        s.touch(timeline=False)

    # ------------------------------------------------------------------ Text helpers
    @classmethod
    def _flow_text(cls) -> str:
        return cls._controller().flow_text()

    @classmethod
    def _dev_name(cls) -> str:
        s = cls._controller()
        if not s.capture_path:
            return ""
        if len(s.clips) > 1 and not os.path.isdir(s.capture_path):
            return lf.ui.tr("capture.videos_count").format(count=len(s.clips))
        return PurePath(s.capture_path).name or s.capture_path

    @classmethod
    def _dev_product(cls) -> str:
        s = cls._controller()
        if s.source_kind in ("lidar_rig_mcap", "tersus_mcap"):
            meta = s.metadata or {}
            vendor = str(meta.get("vendor") or "")
            model = str(meta.get("device_model") or meta.get("model") or ("SHARE C1" if vendor == "share_c1" else "MVP-S1"))
            if vendor == "share_c1" or model.lower().startswith("share"):
                brand = model if model.lower().startswith("share") else f"SHARE {model}"
            else:
                brand = f"Tersus {model}"
            return brand if cls._controller().extraction.enabled else f"{brand} · LiDAR · fisheye · IMU"
        if s.source_kind == "video":
            if s.is_fisheye and s.lens_count == 2:
                return lf.ui.tr("capture.source_dual_fisheye")
            if s.lens_count > 1:
                return lf.ui.tr("capture.source_rig")
            return lf.ui.tr("capture.source_video")
        if s.source_kind == "image_folder":
            return lf.ui.tr("capture.source_image_folder")
        return lf.ui.tr("capture.inspecting") if s.loading else ""

    @classmethod
    def _dev_serial(cls) -> str:
        s = cls._controller()
        m = s.metadata or {}
        sn = str(m.get("serial_number") or "")
        fw = str(m.get("firmware") or "")
        if sn and fw:
            return f"SN {sn} · FW {fw}"
        if sn:
            return f"SN {sn}"
        return ""

    @classmethod
    def _pill_cam(cls) -> str:
        s = cls._controller()
        if not s.lenses:
            return "…"
        resolutions = [f"{lens['width']}×{lens['height']}" for lens in s.lenses]
        if len(set(resolutions)) == 1:
            return f"{len(resolutions)}× {resolutions[0]}"
        return " · ".join(resolutions)

    @classmethod
    def _pill_calib(cls) -> str:
        s = cls._controller()
        if s.metadata.get("packed_fisheye_layout") and not s.calibration_path:
            return lf.ui.tr("common.auto")
        cal = str((s.metadata or {}).get("calibration_time") or "")
        if cal:
            return lf.ui.tr("capture.calibration_factory").format(date=cal[:10])
        return lf.ui.tr("status.ready" if (s.report or {}).get("tracking_calibration_ready") else "common.auto")

    @classmethod
    def _pill_mount(cls) -> str:
        s = cls._controller()
        return lf.ui.tr("capture.mount_calibrated" if (s.metadata or {}).get("imu_calibrated") else "capture.mount_nominal")

    @classmethod
    def _pill_rtk(cls) -> str:
        s = cls._controller()
        rtk = str((s.metadata or {}).get("rtk_fixed_ratio") or "")
        if not rtk or rtk.startswith("0.00"):
            return lf.ui.tr("capture.rtk_no_fix")
        return rtk

    @classmethod
    def _fact_size(cls) -> str:
        s = cls._controller()
        n = int((s.metadata or {}).get("folder_bytes") or 0)
        if n <= 0 and s.video_paths:
            total = 0
            for vp in s.video_paths:
                try:
                    total += os.path.getsize(vp)
                except OSError:
                    pass
            n = total
        if n <= 0 and s.capture_path and os.path.isfile(s.capture_path):
            try:
                n = os.path.getsize(s.capture_path)
            except OSError:
                n = 0
        return controller_mod.fmt_bytes(n) if n > 0 else "—"

    @classmethod
    def _facts(cls) -> str:
        s = cls._controller()
        parts = []
        dt = controller_mod.fmt_capture_date(str((s.metadata or {}).get("capture_time") or ""))
        if dt:
            parts.append(dt)
        if s.frame_count > 0:
            key = "capture.frame_groups_count" if s.lens_count > 1 else "capture.frames_count"
            parts.append(lf.ui.tr(key).format(count=f"{s.frame_count:,}"))
        return " · ".join(parts)

    @classmethod
    def _source_note(cls) -> str:
        s = cls._controller()
        if s.loading:
            return lf.ui.tr("capture.inspecting")
        if s.preview_cloud and not cls._controller().extraction.enabled:
            return lf.ui.tr("capture.source_cloud_ready").format(count=f"{s.preview_point_count / 1e6:.1f}")
        return ""

    @classmethod
    def _sum1(cls) -> str:
        s = cls._controller()
        if not s.capture_path:
            return ""
        name = PurePath(s.capture_path).name
        if len(s.clips) > 1:
            count = lf.ui.tr("capture.videos_count").format(count=len(s.clips))
            return f"{name} · {count}" if os.path.isdir(s.capture_path) else count
        if s.odometry and not cls._controller().extraction.enabled:
            return f"{name} · {s.odometry['path_length_m']:.0f} m"
        return name

    @classmethod
    def _sum2(cls) -> str:
        s = cls._controller()
        if s.frame_count <= 0:
            return ""
        kept = s.kept_count()
        if s.extraction.enabled:
            return f'{lf.ui.tr("capture.range_kept")} {kept} / {s.frame_count}'
        unit = "pairs" if s.lens_count > 1 else "frames"
        ex = f" · {len(s.excluded)} excluded" if s.excluded else ""
        return f"{kept} / {s.frame_count} {unit}{ex}"

    @classmethod
    def _suggestion_text(cls) -> str:
        s = cls._controller()
        if s.suggestion is None:
            return ""
        a, b = s.suggestion
        return f"Excluded {controller_mod.fmt_clock(a, False)}–{controller_mod.fmt_clock(b, False)}"

    @classmethod
    def _suggestion_hint(cls) -> str:
        s = cls._controller()
        if s.suggestion is None:
            return ""
        a, b = s.suggestion
        return f"At rest {controller_mod.fmt_clock(a, False)}–{controller_mod.fmt_clock(b, False)}"

    @classmethod
    def _cov(cls, lens: int) -> str:
        s = cls._controller()
        if lens >= len(s.coverage):
            return ""
        c = s.coverage[lens]
        target = s._external_mask_target(lens) if hasattr(s, "_external_mask_target") else lens
        if hasattr(s, "mask_target_label"):
            label = s.mask_target_label(target)
        elif hasattr(s, "lens_label"):
            label = s.lens_label(lens)
        else:
            label = _tr("capture.mask_lens_label", "Lens {lens}").format(lens=lens + 1)
        parts = [f"{label}: {100.0 * c['masked']:.1f}% masked"]
        if c["rim"] > 0.001:
            parts.append(f"rim {100.0 * c['rim']:.1f}%")
        if c["paint"] > 0.001:
            parts.append(f"paint {100.0 * c['paint']:.1f}%")
        if c["sam"] > 0.001:
            if s.operator_mask_has_masks() and not s.sam_enabled_for(s.frame):
                parts.append(f"{lf.ui.tr('capture.mask_operator_short')} {100.0 * c['sam']:.1f}%")
            else:
                parts.append(f"SAM 2 {100.0 * c['sam']:.1f}%")
        return " · ".join(parts)

    @staticmethod
    def _submap_workers() -> int:
        s = controller_mod.get()
        if s.stage != 4 or s.slam_phase not in ("ready", "stopped"):
            return 0
        info = s.slam_execution_mode()
        return int(info["workers"]) if info else 0

    @classmethod
    def _engine_text(cls) -> str:
        s = cls._controller()
        if s.source_kind in ("lidar_rig_mcap", "tersus_mcap"):
            vendor = str((s.metadata or {}).get("vendor") or "")
            brand = "SHARE" if vendor == "share_c1" else "Tersus"
            return f"{brand} LiDAR-Inertial-Visual SLAM · IESKF · loop closure · visual-LiDAR BA"
        if cameras := s.calibration_info.get("cameras"):
            return lf.ui.tr("capture.rig_cameras").format(count=len(cameras))
        if len(s.clips) > 1:
            return f"Multi-video Visual SLAM ({len(s.clips)} videos) · cross-clip relocalization · global BA"
        return "Visual SLAM · unified mask filtering · bundle adjustment"

    @classmethod
    def _step_value(cls, i: int) -> str:
        s = cls._controller()
        snap = s.snap
        if not snap:
            return ""
        if i == 0:
            kf = int(snap.get("keyframes", 0) or 0)
            if cameras := s.calibration_info.get("cameras"):
                rig = lf.ui.tr("capture.rig_cameras").format(count=len(cameras))
                return f"{rig} · {kf} KF"
            vc = max(int(snap.get("video_count", 0) or 0), len(s.video_paths))
            if vc > 1:
                vi = int(snap.get("active_video_index", 0) or 0)
                return f"Vid {min(vi + 1, vc)}/{vc} · {kf} KF"
            return f"{kf} KF"
        if i == 1:
            loops = int(snap.get("loop_closures", 0) or 0)
            return f"{loops} loop{'s' if loops != 1 else ''}" if loops else "—"
        if i == 2:
            rp = float(snap.get("reprojection_median_px", 0.0) or 0.0)
            if rp > 0.0:
                return f"{rp:.2f} px"
            if str(snap.get("phase", "")).lower() == "refining":
                msg = str(snap.get("message") or "").strip().lower()
                if "trajectory" in msg or "rescal" in msg:
                    return "Trajectory…"
                if "high-res" in msg or "high res" in msg:
                    return "High-res BA…"
                if "polish" in msg:
                    return "Global BA polish…"
                if "rig" in msg and ("calibrat" in msg or re.search(r"\bba\b", msg)):
                    return "Rig BA…"
                if "global" in msg or "bundle" in msg or re.search(r"\bba\b", msg):
                    return "Global BA…"
                if "covis" in msg or "loop" in msg:
                    return "Covisibility…"
                return "Refining…"
            return "…"
        if i == 3:
            if str(snap.get("state", "")).lower() in ("draining depth", "adding depth"):
                dv = int(snap.get("depth_views", 0) or 0)
                dt = int(snap.get("depth_total", 0) or 0)
                if dt > 0:
                    return f"{min(dv, dt)}/{dt} views"
            pts = int(snap.get("map_points", 0) or 0)
            return f"{pts / 1e6:.2f} M pts" if pts >= 1e6 else (f"{pts / 1e3:.0f}k pts" if pts > 0 else "…")
        return ""

    @classmethod
    def _track_progress(cls) -> str:
        s = cls._controller()
        snap = s.snap
        if not snap:
            return "0"
        if str(snap.get("phase", "")).lower() in ("opening", "initializing"):
            return str(float(snap.get("startup_progress", 0.0) or 0.0))
        if str(snap.get("phase", "")).lower() == "refining":
            msg = str(snap.get("message") or "").lower()
            if "trajectory" in msg or "rescal" in msg:
                return "0.900"
            if "high-res" in msg or "high res" in msg:
                return "0.750"
            if "polish" in msg:
                return "0.600"
            if "rig" in msg and ("calibrat" in msg or re.search(r"\bba\b", msg)):
                return "0.550"
            if "global" in msg or "bundle" in msg or re.search(r"\bba\b", msg):
                return "0.450"
            if "covis" in msg or "loop" in msg:
                return "0.250"
            return "0.150"
        if str(snap.get("state", "")).lower() in ("draining depth", "adding depth"):
            dm = str(snap.get("depth_message") or "")
            # Strip any leading "Stage X/Y · " prefix so the frame counter (e.g. "10 / 100") is parsed.
            dm_body = re.sub(r"^\s*stage\s+\d+\s*/\s*\d+\s*[·:\-]?\s*", "", dm, flags=re.IGNORECASE)
            frac = None
            m = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", dm_body)
            if m:
                try:
                    num = float(m.group(1))
                    den = float(m.group(2))
                    if den > 0:
                        frac = min(1.0, max(0.0, num / den))
                except ValueError:
                    frac = None
            dml = dm.lower()
            if "estimating depth" in dml:
                p = 0.05 + 0.45 * (frac if frac is not None else 0.0)
            elif "refining depth (mvs)" in dml:
                p = 0.55 + 0.25 * (frac if frac is not None else 0.0)
            elif "refining depth" in dml:
                p = 0.52
            elif "fusing" in dml:
                p = 0.82 + 0.10 * (frac if frac is not None else 0.0)
            elif "carving" in dml or "consolidat" in dml:
                p = 0.94
            else:
                dv = float(snap.get("depth_views", 0) or 0)
                dt = float(snap.get("depth_total", 0) or 0)
                p = 0.10 + 0.40 * min(1.0, dv / dt) if dt > 0 else 0.15
            return f"{min(0.98, max(0.05, p)):.3f}"
        dur = max(0.001, float(snap.get("duration", s.duration) or s.duration or 1.0))
        ts = float(snap.get("timestamp", 0.0) or 0.0)
        return str(min(1.0, max(0.0, ts / dur)))

    @classmethod
    def _slam_msg(cls) -> str:
        s = cls._controller()
        if s.slam_stopping():
            return lf.ui.tr("runtime.task_cancelling")
        if s.slam_phase == "done":
            return _fmt_ba(str(s.snap.get("final_ba_status") or "Finished"))
        if str(s.snap.get("state", "")).lower() in ("draining depth", "adding depth"):
            dm = str(s.snap.get("depth_message") or "").strip()
            if dm:
                return dm
        return str(s.snap.get("message") or "Starting SLAM…")

    @classmethod
    def _mask_audit_text(cls) -> str:
        s = cls._controller()
        rej = int(s.snap.get("masked_keypoints_rejected", 0) or 0)
        inside = int(s.snap.get("masked_keypoints_in_mask", 0) or 0)
        return f"Masks: {rej:,} rejected · {inside} inside"

    @staticmethod
    def _imu_badge_text() -> str:
        s = controller_mod.get()
        snap = s.snap or {}
        preds = int(snap.get("orientation_predictions", 0) or 0)
        samples = int(snap.get("orientation_samples", 0) or 0)
        status = str(snap.get("orientation_status") or "").strip().lower()
        if preds > 0 or (samples > 0 and status not in ("", "off", "disabled", "none", "unavailable")):
            return f"IMU: active ({preds:,} predictions)" if preds > 0 else f"IMU: active ({samples:,} samples)"
        return ""

    @classmethod
    def _sum4(cls) -> str:
        s = cls._controller()
        if s.slam_phase == "done":
            label, val = s.fit_chip()
            return f"{label} {val}"
        if s.slam_phase in ("starting", "running", "finishing"):
            return str(s.snap.get("state") or "Running")
        return ""

    @classmethod
    def _sum5(cls) -> str:
        s = cls._controller()
        if s.dataset_export_only and s.handoff_phase == "exporting":
            shown = getattr(s, "_shown_export_progress", None)
            phase, _done, total = shown or (0, 0, 0)
            label = cls._export_phase_label(int(phase), int(total))
            pct = cls._handoff_progress_pct()
            return f"{label} · {pct}" if pct else label
        if s.handoff_phase == "handed_off":
            return "Training tab active"
        if s.handoff_phase == "cancelling":
            return _tr("runtime.task_cancelling", "Cancelling…")
        if s.handoff_phase in ("exporting", "loading", "settling"):
            return "Preparing…"
        return ""

    @classmethod
    def _result_line(cls) -> str:
        s = cls._controller()
        snap = s.snap
        pts = int(snap.get("map_points", 0) or 0)
        cloud = f"{pts / 1e6:.2f} M points" if pts >= 1e6 else f"{pts:,} points"
        kf = int(snap.get("keyframes", 0) or 0)
        loops = int(snap.get("loop_closures", 0) or 0)
        if (snap.get("submap_merge_summary") or {}).get("valid") and snap.get("depth_points"):
            cloud = f"{pts:,} {lf.ui.tr('capture.diag_sparse')} + {snap['depth_points']:,} {lf.ui.tr('capture.diag_dense')}"
        return f"{kf} keyframes · {loops} loops · {cloud}"

    @classmethod
    def _result_line2(cls) -> str:
        s = cls._controller()
        label, val = s.fit_chip()
        ms = s.snap.get("submap_merge_summary") or {}
        if ms.get("valid") and ms.get("median_error", 0) > 0 and s.snap.get("reprojection_median_px", 0) > 0:
            val += f" (KF) · {lf.ui.tr('capture.diag_anchor')} {ms['median_error']:.2f} px (non-KF)"
        rej = int(s.snap.get("masked_keypoints_rejected", 0) or 0)
        if rej > 0:
            return f"{label} {val} · {rej:,} masked keypoints rejected"
        return f"{label} {val}"

    @staticmethod
    def _missing_clips() -> str:
        # Avoid duplicate coverage warnings when the structured parallel merge summary already
        # explains disconnected, empty, failed, or cancelled clips.
        if CaptureRailPanel._merge_disconnected_text():
            return ""
        missing = controller_mod.get().snap.get("clips_without_keyframes")
        if not missing:
            return ""
        names = ", ".join(PurePath(path).name for path in missing)
        return lf.ui.tr("capture.clips_without_keyframes").format(clips=names)

    @classmethod
    def _result_masks(cls) -> str:
        s = cls._controller()
        op_state = s.snap.get("operator_mask")
        stage3_status = (
            s.operator_mask_result_status
            if s.auto_operator_mask and s.operator_mask_has_terminal_status()
            else ""
        )
        if stage3_status == "partial" or (not op_state or op_state == "off"):
            if stage3_status:
                op_state = stage3_status
        operator = {
            "masked": "capture.operator_masked",
            "partial": "capture.operator_partial",
            "not_found": "capture.operator_not_found",
            "missing_weights": "capture.operator_missing_weights",
            "failed": "capture.operator_failed",
        }.get(op_state)
        summary = f"Unified masks: {s.mask_summary(all_clips=True)}"
        return f"{summary} · {lf.ui.tr(operator)}" if operator else summary

    @classmethod
    def _result_range(cls) -> str:
        s = cls._controller()
        kept = s.kept_count() if s.frame_count else 0
        unit = "pairs" if s.lens_count > 1 else "frames"
        return f"Training range: {kept} / {s.frame_count} {unit}"

    @classmethod
    def _export_fps_text(cls) -> str:
        s = cls._controller()
        fps = max(0.1, float(s.frame_sel_export_fps or 2.0))
        est = s.estimated_export_frames()
        rate = f"{fps:g} fps"
        return f"{rate} (~{est:,})" if est > 0 else rate

    @classmethod
    def _proposal_text(cls) -> str:
        s = cls._controller()
        p = s.frame_proposal
        if p is None:
            if s._proposal_future is not None:
                return "Analyzing frame sharpness…"
            return ""
        tot = int(p.get("total_keyframes", 0) or 0)
        prop = int(p.get("proposed_keyframes", 0) or 0)
        blur = int(p.get("blurry_rejected", 0) or 0)
        spat = int(p.get("spatial_rejected", 0) or 0)
        unit = "pairs" if s.lens_count > 1 else "frames"
        if tot <= 0:
            return ""
        parts = []
        if blur > 0:
            parts.append(f"{blur:,} blurry")
        if spat > 0:
            parts.append(f"{spat:,} skipped")
        suffix = f" ({' · '.join(parts)})" if parts else ""
        return f"Proposed: {prop:,} / {tot:,} {unit}{suffix}"

    @staticmethod
    def _export_phase_label(phase: int, total: int) -> str:
        if phase == 0:
            key = "capture.export_scoring_sharpness" if total > 0 else "runtime.export_preparing_data"
            return lf.ui.tr(key)
        phases = (
            "runtime.export_preparing_data",
            "capture.export_extracting_images",
            "capture.export_writing_masks",
            "capture.dataset_export_undistort",
            "runtime.export_writing_colmap",
            "capture.export_finalizing",
        )
        return lf.ui.tr(phases[phase] if 0 <= phase < len(phases) else phases[0])

    @staticmethod
    def _format_eta(seconds: float) -> str:
        secs = max(1, int(round(seconds)))
        if secs < 60:
            return f"~{secs}s"
        mins, rem = divmod(secs, 60)
        return f"~{mins}m {rem:02d}s"

    @staticmethod
    def _export_phase_fraction(phase: int, completed: int, total: int, *, undistort: bool = False) -> float:
        sub = min(1.0, max(0.0, float(completed) / float(total))) if total > 0 else 0.0
        if undistort:
            ranges = (
                (0.02, 0.12),  # 0: preparing / sharpness analysis
                (0.12, 0.58),  # 1: images
                (0.58, 0.68),  # 2: masks
                (0.68, 0.92),  # 3: undistort
                (0.94, 0.98),  # 4: writing sparse model
                (0.98, 0.99),  # 5: finalizing output folder
            )
        else:
            ranges = (
                (0.02, 0.12),  # 0: preparing / sharpness analysis
                (0.12, 0.80),  # 1: images
                (0.80, 0.90),  # 2: masks
                (0.90, 0.94),  # 3: undistort (unused when off)
                (0.94, 0.98),  # 4: writing sparse model
                (0.98, 0.99),  # 5: finalizing output folder
            )
        if 0 <= phase < len(ranges):
            lo, hi = ranges[phase]
            return lo + (hi - lo) * sub
        return 0.02

    @classmethod
    def _handoff_progress_value(cls) -> float:
        s = cls._controller()
        phase_name = getattr(s, "handoff_phase", "")
        shown = getattr(s, "_shown_export_progress", None)
        if phase_name == "exporting":
            p, done, total = shown or (0, 0, 0)
            undistort = bool(getattr(s, "_export_has_undistort", getattr(s, "dataset_export_undistort", False)))
            frac = cls._export_phase_fraction(int(p), int(done), int(total), undistort=undistort)
            if not getattr(s, "dataset_export_only", True):
                return frac * 0.70
            return frac
        if phase_name == "loading":
            if shown is not None:
                p, done, total = shown
                frac = cls._export_phase_fraction(int(p), int(done), int(total), undistort=False)
                return frac * 0.88
            return 0.75
        if phase_name == "settling":
            return 0.92
        return 0.0

    @classmethod
    def _handoff_progress(cls) -> str:
        val = cls._handoff_progress_value()
        return "0" if val <= 0.0 else f"{min(1.0, max(0.0, val)):.3f}"

    @classmethod
    def _handoff_progress_pct(cls) -> str:
        s = cls._controller()
        if getattr(s, "handoff_phase", "") not in ("exporting", "loading", "settling"):
            return ""
        val = cls._handoff_progress_value()
        return f"{int(round(min(1.0, max(0.0, val)) * 100))}%"

    @classmethod
    def _handoff_text(cls) -> str:
        s = cls._controller()
        if s.handoff_phase == "cancelling":
            return _tr("runtime.task_cancelling", "Cancelling…")
        shown = getattr(s, "_shown_export_progress", None)
        if s.handoff_phase == "exporting" or (s.handoff_phase == "loading" and shown is not None):
            phase, completed, total = shown or (0, 0, 0)
            phase_i, done_i, total_i = int(phase), int(completed), int(total)
            if s.handoff_phase == "loading" and phase_i == 4:
                return "Loading dataset & enabling Mask Mode…"
            label = cls._export_phase_label(phase_i, total_i)
            timing = getattr(s, "_export_phase_timing", None)
            elapsed = (time.monotonic() - float(timing[1])) if (timing is not None and timing[0] == phase_i) else 0.0
            if total_i <= 0:
                return f"{label} · {int(elapsed)}s" if elapsed >= 2.0 else label
            text = f"{label} · {done_i:,} / {total_i:,}"
            if timing is not None and timing[0] == phase_i and 0 < done_i < total_i:
                delta = done_i - int(timing[2])
                if elapsed >= 1.5 and delta > 0:
                    rate = delta / elapsed
                    eta = (total_i - done_i) / rate
                    text = f"{text} · {rate:.0f}/s · {cls._format_eta(eta)}"
            elif timing is not None and timing[0] == phase_i and done_i == 0 and elapsed >= 2.0:
                text = f"{text} · {int(elapsed)}s"
            return text
        if s.handoff_phase == "loading":
            return "Loading dataset & enabling Mask Mode…"
        if s.handoff_phase == "settling":
            return "Framing scene & opening Training tab…"
        if s.handoff_phase == "handed_off":
            cams = int(s.handoff_counts.get("cameras", 0))
            masks = int(s.handoff_counts.get("masks", 0))
            return f"Loaded {cams:,} cameras · {masks:,} masks · Mask Mode enabled"
        return ""

    @classmethod
    def _mask_busy_text(cls) -> str:
        s = cls._controller()
        if s.operator_mask_running():
            return mk.operator_mask_status_text(s)
        if s._people_range is not None or s._active_range_job is not None:
            return mk.sam_tool_status(s)
        if s.people_proposal is not None and not s.people_proposal.ready:
            return s.people_status
        if s.sam.busy:
            return mk.sam_live_phase_text(s)
        if s.auto_operator_mask and s.operator_mask_has_terminal_status():
            return mk.operator_mask_status_text(s)
        return ""

    @classmethod
    def _mask_busy_has_progress(cls) -> bool:
        s = cls._controller()
        if s.operator_mask_running():
            return mk.operator_mask_has_progress(s)
        if s._people_range is not None or s._active_range_job is not None:
            return True
        return mk.sam_download_progress(s)[0]

    @classmethod
    def _mask_busy_progress(cls) -> str:
        s = cls._controller()
        if s.operator_mask_running():
            return str(mk.operator_mask_progress(s))
        if s._people_range is not None or s._active_range_job is not None:
            return str(float((s.mask_range_status or {}).get("progress", 0.0)))
        has_dl, frac = mk.sam_download_progress(s)
        return str(frac if has_dl else 0.0)

    @classmethod
    def _timeline_label(cls) -> str:
        return lf.ui.tr("video_extractor.timeline_label" if cls._controller().extraction.enabled else "capture.timeline_label")

    @classmethod
    def _timeline_tooltip(cls) -> str:
        label = cls._timeline_label()
        keymap = lf.keymap
        trigger = keymap.get_trigger_description(
            keymap.Action.CAPTURE_TOGGLE_TIMELINE, keymap.ToolMode.CAPTURE,
        )
        return f"{label} ({trigger})" if trigger else label

    @classmethod
    def _train_label(cls) -> str:
        s = cls._controller()
        if s.handoff_phase == "cancelling":
            return _tr("runtime.task_cancelling", "Cancelling…")
        if s.handoff_phase in ("exporting", "loading", "settling"):
            return lf.ui.tr("capture.exporting_scene")
        return lf.ui.tr("capture.prepare_training")

    @classmethod
    def _export_note(cls) -> str:
        s = cls._controller()
        if s.exported_dataset_dir:
            return lf.ui.tr("capture.dataset_exported").format(path=s.exported_dataset_dir)
        if s.dataset_dir:
            return f"Dataset: {s.dataset_dir}"
        return ""


@panel_class("frame_extractor_rail")
class FrameExtractorRailPanel(CaptureRailPanel):
    @staticmethod
    def _controller():
        return controller_mod.get_extractor()

    @staticmethod
    def _existing_controller():
        return controller_mod.get_existing_extractor()

    def on_visibility_changed(self, visible):
        super().on_visibility_changed(visible)
        s = self._controller()
        if visible and s.source is not None and not s.timeline_is_visible():
            s.show_timeline()
