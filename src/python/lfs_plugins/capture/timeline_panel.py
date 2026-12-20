# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture Timeline bottom-dock panel (lfs.capture_timeline, zero numpy)."""

from __future__ import annotations

import bisect
import math
import time
from collections import OrderedDict
from threading import Event
from _lfs_path_io import Path

import lichtfeld as lf

from ..panels import panel_class
from ..rml_keys import KI_ESCAPE
from ..types import Panel
from . import controller as controller_mod
from . import lanes as lanes_mod
from . import masks as mk

MODEL = "capture_timeline"
MATCH_ASPECT = 1.0
LANE_IDS = ("film", "film2", "slam_loops", "motion", "sharp", "mask", "range", "slam_fit")


def _has_any_displayed_frame(studio) -> bool:
    return studio.displayed[1] is not None or studio.displayed[2] is not None


def _show_well_footer(studio):
    return studio.timeline_mode in ("range", "mask") and _has_any_displayed_frame(studio)


@panel_class("capture_timeline")
class CaptureTimelinePanel(Panel):
    """Shared bottom-dock timeline morphing across Source, Range, Mask, and SLAM."""

    @staticmethod
    def _controller():
        return controller_mod.get()

    @staticmethod
    def _existing_controller():
        return controller_mod.get_existing()

    def __init__(self):
        self._handle = None
        self._mask_lane_detail = ""
        self._mask_gap_times: list[float] = []
        self._mask_cov_cache_key = None
        self._mask_cov_by_lens: dict[int, list[dict]] = {}
        self._mask_cov_times: dict[int, list[float]] = {}
        self._doc = None
        self._tex = {}
        self._tex_src = {}
        self._lane_keys = {}
        self._well_tex = [None, None]
        self._well_src = ["", ""]
        self._drag_image = None
        self._well_key = [None, None]
        self._well_aspect = [1.0, 1.0]
        self._layout_key = None
        self._drag = None
        self._drag_clip = None
        self._range_tool = None
        self._range_hit_key = None
        self._range_feedback_key = None
        self._scrub_is_dragging = False
        self._hit_cursor = None
        self._playing = False
        self._play_last = 0.0
        self._transport = None
        self._transport_source = None
        self._transport_clip = None
        self._transport_color = None
        self._transport_snapshot = None
        self._awaiting_exact = False
        self._exact_preview_revision = 0
        self.expanded_preview = None
        self._pre_expand_dock_h = None
        self._panorama_active = False
        self._panorama_key = None
        self._film_revision = 0
        self._film = None
        self._film_times = None
        self._film_times_cache = {}
        self._film_job_times = None
        self._last_scrub_tile_ts = None
        self._film_n = 0
        self._film_source = None
        self._film_color = None
        self._film_clip_colors = {}
        self._film_view = None
        self._film_cache = OrderedDict()
        self._film_clips = {}
        self._film_job = None
        self._film_draining = None
        self._film_cancel = None
        self._renderer = None
        self._axis_key = None
        self._playhead_left = None
        self._inset_key = None
        self._hover_text = ""
        self._hover_active = False
        self._lane_last_ts_paint: dict[str, float] = {}
        self._fit_thresh_top: str | None = None

    def on_bind_model(self, ctx):
        model = ctx.create_data_model(MODEL)
        if model is None:
            return
        st = self._controller
        b = model.bind_func
        mk.bind_mask_tools(model, st, available=lambda: self.expanded_preview is None)

        b("can_expand", lambda: self._can_expand(st()))
        b("preview_expanded", lambda: self.expanded_preview is not None)
        b("expanded_label", lambda: lf.ui.tr("capture.expanded_preview"))
        b("dock_panorama", lambda: self.expanded_preview is None and self._panorama_active)
        b("dock_wells", lambda: self.expanded_preview is None and not self._panorama_active)
        self.bind_preview_badges(b)
        b("panorama_label", lambda: self._panorama_label(st()))
        b("can_panorama", lambda: self._can_panorama(st()))
        b("panorama_active", lambda: self._panorama_active)
        b("has_frames", lambda: (
            _has_any_displayed_frame(st())
            or st().timeline_mode == "match"
            or (callable(getattr(st(), "operator_mask_running", None)) and st().operator_mask_running())
        ))
        b("match_mode", lambda: st().timeline_mode == "match")
        b("hold_ref", lambda: bool(getattr(st(), "hold_ref", False)))
        b("show_second_well", lambda: st().lens_count > 1)
        b("match_badge0", lambda: self._match_badge(0))
        b("match_badge1", lambda: self._match_badge(1))
        b("lens0_inliers", lambda: self._lens_inlier_text(0)[0])
        b("lens0_total", lambda: self._lens_inlier_text(0)[1])
        b("lens0_degraded", lambda: self._lens_inlier_text(0)[2])
        b("lens1_inliers", lambda: self._lens_inlier_text(1)[0])
        b("lens1_total", lambda: self._lens_inlier_text(1)[1])
        b("lens1_degraded", lambda: self._lens_inlier_text(1)[2])
        b("match_clock", self._match_clock)
        b("match_phase_sub", self._match_phase_sub)
        b("loops_has_any", lambda: self._loops_summary()[0] > 0)
        b("loops_now", lambda: str(self._loops_summary()[0]))
        b("loops_sub", lambda: self._loops_summary()[1])
        b("speed_now", lambda: self._speed_summary()[0])
        b("speed_sub", lambda: self._speed_summary()[1])
        b("fit_title", self._fit_title)
        b("fit_now", lambda: self._fit_summary()[0])
        b("fit_sub", lambda: self._fit_summary()[1])
        b("fit_health", lambda: self._fit_summary()[2])
        for i in range(4):
            b(f"step{i}_active", lambda i=i: st().slam_step_active(i))
            b(f"step{i}_done", lambda i=i: st().slam_step_done(i))
        b("motion_scale_label", lambda: f"{lanes_mod.LaneRenderer.motion_scale_max(st()):.1f}")
        b("fit_scale_label", self._fit_scale_label)
        b("fit_thresh_label", self._fit_thresh_label)
        b("hover_text", lambda: self._hover_text)
        b("empty_text", lambda: "Indexing capture frames…" if st().capture_path else "Open a capture in the Capture tab")
        b("lens0_label", lambda: self._lens_label(0))
        b("lens1_label", lambda: self._lens_label(1))
        b("film0_size", lambda: self._film_size(st(), 0))
        b("film1_size", lambda: self._film_size(st(), 1))
        b("show_foot", lambda: _show_well_footer(st()))
        b("lens0_foot", lambda: self._lens_foot(0))
        b("lens1_foot", lambda: self._lens_foot(1))
        b("legend_left", self._legend_left)
        b("legend_right", self._legend_right)
        b("scrub_mode", lambda: st().timeline_mode in ("range", "mask"))
        b("show_density", lambda: st().timeline_mode == "range" and st().stage == 2
          and not st().extraction.enabled)
        b("show_range", lambda: st().timeline_mode == "range" and st().stage == 2)
        b("show_interval_tools", lambda: self._can_edit_intervals(st()))
        b("range_add_active", lambda: self._interval_tool(st()) == "add")
        b("range_cut_active", lambda: self._interval_tool(st()) == "cut")
        b("range_tool_active", lambda: bool(self._interval_tool(st())))
        b("range_add_label", lambda: lf.ui.tr("video_extractor.add_interval"))
        b("range_cut_label", lambda: lf.ui.tr("video_extractor.exclude_interval"))
        b("range_add_hint", lambda: self._interval_hint("video_extractor.add_interval"))
        b("range_cut_hint", lambda: self._interval_hint("video_extractor.exclude_interval"))
        model.bind("range_density", lambda: st().active_density, lambda value: st().set_density(str(value)))
        b("show_distance_density", lambda: not st().clips and bool(st().odometry and st().odometry.get("times_s")))
        b("density_tooltip", self._density_tooltip)
        for key, rate in controller_mod.CaptureController.DENSITY_FPS_OPTIONS:
            b(f"show_{key}", lambda k=key, r=rate: st().show_fps_density_option(k, r))
        b("slam_live", lambda: st().slam_phase in ("starting", "running", "finishing"))
        b("slam_state", self._slam_state)
        b("step_back_label", lambda: lf.ui.tr("video_extractor.step_backward"))
        b("step_fwd_label", lambda: lf.ui.tr("video_extractor.step_forward"))
        b("playing", lambda: self._playing)
        b("can_transport", lambda: self._can_transport(st()))
        b("play_label", lambda: lf.ui.tr("slam.pause_preview" if self._playing else "slam.resume_preview"))
        b("capture_phase", lambda: st().stage_title())
        b("time_text", self._time_text)
        b("show_clip_selector", lambda: self._local_clip(st()) and not st().loading)
        b("can_clip_back", lambda: self._adjacent_clip(st(), -1) is not None)
        b("can_clip_fwd", lambda: self._adjacent_clip(st(), 1) is not None)
        b("clip_number", lambda: f"{st().active_clip_index() + 1}/{len(st().clips)}")
        b("show_kept", lambda: st().timeline_mode != "match" and st().frame_count > 0)
        b("kept_text", self._kept_text)
        b("show_chip", lambda: st().suggestion is not None and not st().suggestion_accepted and st().timeline_mode == "range" and st().stage == 2)
        b("chip_text", self._chip_text)
        b("right_text", self._right_text)
        b("show_film", lambda: st().timeline_mode in ("range", "mask"))
        b("show_film2", lambda: st().timeline_mode in ("range", "mask") and st().lens_count > 1)
        b("show_slam_lane", lambda: st().timeline_mode == "match")
        b("show_motion", lambda: st().timeline_mode != "mask" and bool(st().odometry and st().odometry.get("times_s")))
        b("film_pending", lambda: self._film_job is not None)
        b("sharp_pending", lambda: st().sharpness_pending)
        b("sharp_detail", lambda: self._sharp_detail(st()))
        b("range_detail", lambda: self._range_detail(st()))
        b("mask_detail", lambda: self._mask_lane_detail)
        b("mask_lane_hint", lambda: self._tr("capture.mask_lane_hint", "Green: masked · Red: missing mask · White: manual edit or seed"))
        b("mask_gap_count", lambda: len(self._mask_gap_times))
        b("mask_gap_text", self._mask_gap_text)
        b("mask_prev_gap_label", lambda: self._tr("capture.mask_prev_gap", "Previous missing mask"))
        b("mask_next_gap_label", lambda: self._tr("capture.mask_next_gap", "Next missing mask"))
        b("motion_detail", lambda: self._motion_detail(st()))
        b("preview_pending", lambda: (
            st().timeline_mode != "match" and (
                st().loading or self._awaiting_exact or (
                    st().source is not None and st().displayed[0] != st().frame and not st().frame_preview_failed
                    and not self._playing and self._drag != ("scrub",)
                )
            )
        ))
        b("show_sharp", lambda: st().timeline_mode == "range" and st().stage == 2)
        b("show_mask_lane", lambda: st().timeline_mode == "mask")
        b("inset_text", self._inset_text)
        b("status_text", self._status_text)

        events = {
            "step_back": lambda: self._step_frame(-1),
            "step_fwd": lambda: self._step_frame(1),
            "play": self._toggle_play,
            "range_tool_add": lambda: self._toggle_interval_tool("add"),
            "range_tool_cut": lambda: self._toggle_interval_tool("cut"),
            "panorama": self._toggle_panorama,
            "expand_preview": self._toggle_expanded_preview,
            "clip_back": lambda: self._switch_clip(st(), -1),
            "clip_fwd": lambda: self._switch_clip(st(), 1),
            "accept_suggestion": lambda: st().accept_suggestion(),
            "mask_prev_gap": lambda: self._jump_mask_gap(-1),
            "mask_next_gap": lambda: self._jump_mask_gap(1),
        }
        for name, fn in events.items():
            model.bind_event(name, lambda *_a, fn=fn: fn())

        self._handle = model.get_handle()
        st().timeline_handle = self._handle

    def on_mount(self, doc):
        self._doc = doc
        s = self._controller()
        s.ensure_hooks()
        s.timeline_doc = doc
        s.timeline_handle = self._handle
        doc.add_event_listener("keydown", self._on_timeline_key)
        doc.add_event_listener("keyup", lambda ev: self._controller().on_rml_keyup(ev))
        self._layout_key = None
        self._range_hit_key = None
        self._range_feedback_key = None
        self._lane_keys = {}
        self._lane_last_ts_paint = {}
        self._fit_thresh_top = None
        self._well_key = [None, None]
        media = doc.get_element_by_id("cs-media")
        if media is not None:
            media.add_event_listener("animationend", lambda _e: self._request_update())
        hold_ref = doc.get_element_by_id("cs-hold-ref")
        if hold_ref is not None:
            hold_ref.add_event_listener("mousedown", lambda _e: self._controller().set_hold_ref(True))
            hold_ref.add_event_listener("mouseup", lambda _e: self._controller().set_hold_ref(False))
            hold_ref.add_event_listener("mouseout", lambda _e: self._controller().set_hold_ref(False))
        panorama = doc.get_element_by_id("cs-panorama")
        if panorama is not None:
            panorama.add_event_listener("change", lambda _e: self._request_update())
        hit = doc.get_element_by_id("cs-hit")
        if hit is not None:
            hit.add_event_listener("mousedown", self._on_lane_down)
            hit.add_event_listener("mousemove", self._on_lane_hover)
            hit.add_event_listener("mouseout", self._on_lane_out)
        dock = doc.get_element_by_id("cs-dock")
        if dock is not None:
            dock.add_event_listener("mousemove", self._on_move)
            dock.add_event_listener("mouseup", self._on_up)
            dock.add_event_listener("mouseover", lambda _e: setattr(self._controller(), "_pointer_in_timeline", True))
            dock.add_event_listener("mouseout", lambda _e: setattr(self._controller(), "_pointer_in_timeline", False))
        self.bind_mask_images(doc, "cs-img-")
        self._range_hit_key = None
        self._range_feedback_key = None
        self._axis_key = None
        self._playhead_left = None

    def stop_transport(self, *, restore_frame: bool = False):
        s = self._existing_controller()
        should_restore = (
            s is not None and restore_frame and self._transport is not None
            and s.source is self._transport_source and not s.loading
            and s.displayed[0] != s.frame
        )
        self._close_transport()
        self._playing = False
        if should_restore and s is not None:
            s.request_frame_decode(s.frame)

    def _sync_controller_timeline_closed(self, s) -> None:
        is_enabled = getattr(lf.ui, "is_panel_enabled", None)
        if not callable(is_enabled):
            return
        try:
            if not is_enabled(s.timeline_panel_id):
                if getattr(s, "timeline_visible", False) or getattr(s, "_applied_timeline", None) is not False:
                    s.timeline_visible = False
                    s._applied_timeline = False
                    if hasattr(s, "touch"):
                        s.touch(timeline=False)
        except Exception:
            pass

    def on_visibility_changed(self, visible):
        if not visible:
            s = self._existing_controller()
            self._hide_match_hover()
            if s is not None:
                if hasattr(s, "set_timeline_hover_time"):
                    s.set_timeline_hover_time(None)
                if hasattr(s, "set_hovered_loop_arc"):
                    s.set_hovered_loop_arc(None)
            if self.expanded_preview is not None:
                self.expanded_preview.release_surfaces()
                lf.ui.set_panel_enabled(self._preview_panel_id, False)
            self.stop_transport(restore_frame=True)
            if s is not None:
                self._finish_drag(s, commit=False)
                self._set_interval_tool(None)
                self._sync_controller_timeline_closed(s)
        else:
            s = controller_mod.get()
            if not getattr(s, "timeline_visible", True) or getattr(s, "_applied_timeline", None) is not True:
                s.timeline_visible = True
                s._applied_timeline = True
                if hasattr(s, "touch"):
                    s.touch(timeline=False)

    @staticmethod
    def _clear_panorama_element(panorama):
        if panorama is not None and hasattr(panorama, "clear_capture_panorama"):
            panorama.clear_capture_panorama()

    def on_unmount(self, doc):
        if self.expanded_preview is not None:
            self.expanded_preview.release_surfaces()
            lf.ui.set_panel_enabled(self._preview_panel_id, False)
        s = self._existing_controller()
        self._hide_match_hover()
        if s is not None:
            if hasattr(s, "set_timeline_hover_time"):
                s.set_timeline_hover_time(None)
            if hasattr(s, "set_hovered_loop_arc"):
                s.set_hovered_loop_arc(None)
        self.stop_transport(restore_frame=True)
        self._clear_panorama_element(doc.get_element_by_id("cs-panorama"))
        if s is not None:
            s.review_preview_dim = 0
        self._panorama_active = False
        self._panorama_key = None
        if s is not None:
            self._finish_drag(s, commit=False)
        self._set_interval_tool(None)
        if s is not None:
            self._sync_controller_timeline_closed(s)
        self._reset_film()
        if s is not None and s.timeline_doc is doc:
            s.timeline_doc = None
            s.timeline_handle = None
        for tex in list(self._tex.values()) + [t for t in self._well_tex if t is not None]:
            try:
                tex.destroy()
            except Exception:
                pass
        self._tex, self._tex_src = {}, {}
        self._well_tex, self._well_src = [None, None], ["", ""]
        doc.remove_data_model(MODEL)
        self._handle = None
        self._doc = None

    def _request_update(self):
        if self._handle is not None:
            self._handle.request_update()

    def on_update(self, doc):
        s = self._controller()
        if self._range_tool is not None and not self._interval_tool(s):
            self._finish_drag(s, commit=False)
            self._set_interval_tool(None)
        if not self._can_transport(s):
            self._playing = False
        if s.loading and self._film_job is not None:
            self._cancel_film_work()
            self._film_view = None
        if self._transport is not None:
            if (not self._uses_transport(s) or s.source is not self._transport_source or
                    (not self._awaiting_exact and s.active_clip_index() != self._transport_clip)):
                if s.source is self._transport_source and s.displayed[0] != s.frame:
                    s.request_frame_decode(s.frame)
                self._close_transport()
                self._playing = False
            else:
                self._poll_transport(s)
        if self._playing and self._transport is None and s.frame_count > 0:
            now = time.monotonic()
            dt = min(0.1, now - self._play_last)
            self._play_last = now
            self._advance_frame_playback(s, dt)
        if self._awaiting_exact and (
            s.frame_preview_failed or (s.displayed[0] == s.frame
                and s.frame_preview_revision != self._exact_preview_revision)
        ):
            self._awaiting_exact = False
            if not s.frame_preview_failed and 0 <= s.frame < len(s.frame_times):
                s.playhead = s.frame_times[s.frame]
            if self._handle is not None:
                self._handle.dirty("preview_pending")
        self._cancel_stale_mask_drag(s)
        if self._range_tool is not None and not self._interval_tool(s):
            self._set_interval_tool(None)
        if self._drag is not None and self._drag[0] == "interval" and not self._interval_drag_valid(s):
            self._finish_drag(s, commit=False)
        if self._panorama_active and not self._can_panorama(s):
            self._panorama_active = False
            self._panorama_key = None
            self._clear_panorama_element(doc.get_element_by_id("cs-panorama"))
            if self.expanded_preview is not None:
                self._clear_panorama_element(self.expanded_preview.panorama())
            if self._handle is not None:
                self._handle.dirty("panorama_active")
        if self.expanded_preview is not None:
            if not lf.ui.is_panel_enabled(self._controller().preview_panel_id):
                self.detach_expanded_preview(self.expanded_preview, restore_view=False)
            elif not self._can_expand(s) and not s.loading:
                lf.ui.set_panel_enabled(self._preview_panel_id, False)
        self._sync_review_quality(s)
        self._layout(doc, s)
        self._update_wells(doc, s)
        self.update_brush_cursors(doc, "cs-img-", s)
        if self.expanded_preview is not None:
            self.expanded_preview.sync()
        if s.source is None:
            self._refresh_range_targets(s)
            self._reset_film()
            return self._clear_timeline(doc)
        if s.timeline_mode == "mask" and s.mask_review_span() is None:
            if self._film_source is not s.source:
                self._sync_film_source(s)
            elif self._film_job is not None:
                self._cancel_film_work()
                self._film_view = None
                self._film_n = 0
            return self._clear_timeline(doc)
        lanes_changed = self._update_lanes(doc, s)
        self._update_inset(doc, s)
        self._update_axis(doc, s)
        self._update_playhead(doc, s)
        return lanes_changed

    @staticmethod
    def _video_clip(s):
        if s.timeline_mode != "range" or s.loading or not s.clips:
            return {}
        return s.clips[s.active_clip_index()]

    def _video_color_detail(self, s):
        clip = self._video_clip(s)
        if clip.get("assumed_sdr"):
            return lf.ui.tr("capture.assumed_sdr")
        return clip.get("hdr_type", "")

    def _projection_badge(self, s):
        projection = self._video_clip(s).get("projection")
        if projection in ("equirectangular", "dual_fisheye", "cubemap"):
            return "360°"
        return ""

    def bind_preview_badges(self, bind):
        st = self._controller
        bind("has_video_color", lambda: bool(self._video_clip(st()).get("color")))
        bind("has_video_projection", lambda: bool(self._projection_badge(st())))
        bind("video_is_hdr", lambda: self._video_clip(st()).get("color") == "HDR")
        bind("video_color", lambda: self._video_clip(st()).get("color", ""))
        bind("video_color_detail", lambda: self._video_color_detail(st()))
        bind("video_projection", lambda: self._projection_badge(st()))

    def _panorama_label(self, s):
        clip = self._video_clip(s)
        if clip.get("projection") == "dual_fisheye" and not clip.get("projection_calibrated"):
            return lf.ui.tr("capture.approximate_panorama")
        return lf.ui.tr("video_extractor.panorama_preview")

    def _can_panorama(self, s):
        return self._video_clip(s).get("projection") in ("equirectangular", "dual_fisheye")

    def _toggle_panorama(self):
        s = self._controller()
        if not self._can_panorama(s):
            return
        self._panorama_active = not self._panorama_active
        if not self._panorama_active:
            if self._doc is not None:
                self._clear_panorama_element(self._doc.get_element_by_id("cs-panorama"))
            if self.expanded_preview is not None:
                self._clear_panorama_element(self.expanded_preview.panorama())
        self._sync_review_quality(s)
        s.touch(rail=False)

    def _sync_review_quality(self, s, *, refresh=False):
        projection = self._video_clip(s).get("projection") if self._panorama_active else None
        if projection in ("dual_fisheye", "equirectangular"):
            width = 1024 if projection == "dual_fisheye" else 2048
            if self.expanded_preview is not None:
                width = width * 5 // 4
        elif self.expanded_preview is not None and s.timeline_mode in ("range", "mask"):
            width = 1024 if s.lens_count > 1 else 1536
        else:
            width = 0
        previous = getattr(s, "review_preview_dim", 0)
        s.review_preview_dim = width
        if (refresh or width > previous) and not self._playing and self._drag != ("scrub",):
            s.request_frame_decode(s.frame)

    @staticmethod
    def _can_expand(s):
        return s.timeline_mode in ("range", "mask") and s.source is not None and not s.loading

    def _toggle_expanded_preview(self):
        if self.expanded_preview is not None:
            lf.ui.set_panel_enabled(self._preview_panel_id, False)
        elif self._can_expand(self._controller()):
            lf.ui.set_panel_enabled(self._controller().preview_panel_id, True)

    def attach_expanded_preview(self, panel):
        if self.expanded_preview is panel:
            return
        dock = self._doc.get_element_by_id("cs-panorama") if self._doc is not None else None
        panorama = panel.panorama() if hasattr(panel, "panorama") else None
        if dock is not None and panorama is not None:
            panorama.copy_capture_panorama_view(dock)
        self._clear_panorama_element(dock)
        self.expanded_preview = panel
        get_h = getattr(lf.ui, "get_bottom_dock_height", None)
        set_h = getattr(lf.ui, "set_bottom_dock_height", None)
        if callable(get_h) and callable(set_h):
            try:
                scale = max(0.1, float(getattr(lf.ui, "get_ui_scale", lambda: 1.0)() or 1.0))
                cur_h = float(get_h() or 0.0)
                compact_h = 220.0 * scale
                if cur_h > compact_h + 12.0 * scale:
                    self._pre_expand_dock_h = cur_h
                    set_h(compact_h, 140)
            except Exception:
                pass
        s = self._controller()
        self._sync_panorama_surface(s, panorama)
        self._sync_review_quality(s, refresh=True)
        s.touch(rail=False)

    def detach_expanded_preview(self, panel, *, restore_view=True):
        if self.expanded_preview is not panel:
            return
        dock = self._doc.get_element_by_id("cs-panorama") if self._doc is not None else None
        panorama = panel.panorama() if hasattr(panel, "panorama") else None
        if restore_view and dock is not None and panorama is not None:
            dock.copy_capture_panorama_view(panorama)
        self._clear_panorama_element(panorama)
        self.expanded_preview = None
        saved_h, self._pre_expand_dock_h = self._pre_expand_dock_h, None
        if restore_view and saved_h is not None:
            get_h = getattr(lf.ui, "get_bottom_dock_height", None)
            set_h = getattr(lf.ui, "set_bottom_dock_height", None)
            if callable(set_h):
                try:
                    cur_h = float(get_h() or 0.0) if callable(get_h) else 0.0
                    if cur_h <= 0.0 or cur_h < saved_h - 4.0:
                        set_h(saved_h, 140)
                except Exception:
                    pass
        s = self._controller()
        self._sync_panorama_surface(s, dock)
        self._sync_review_quality(s)
        s.touch(rail=False)

    def _layout(self, doc, s):
        dock = doc.get_element_by_id("cs-dock")
        media = doc.get_element_by_id("cs-media")
        if dock is None or media is None:
            return
        W, H = dock.absolute_width, dock.absolute_height
        if W < 50 or H < 50:
            return
        wells_n = 2 if s.lens_count > 1 else 1
        aspects = tuple(
            float(frame.shape[1]) / max(1, int(frame.shape[0])) if frame is not None else 1.0
            for frame in s.displayed[1:1 + wells_n]
        )
        scale = max(0.1, float(lf.ui.get_ui_scale() or 1.0))
        compact = H < 260 * scale
        has_footer = not compact and _show_well_footer(s)
        short = H < 145 * scale
        match = s.timeline_mode == "match"
        image = doc.get_element_by_id("cs-img-0") if not match else None
        image_h = image.absolute_height if image is not None else 0.0
        key = (int(W), int(H), match, wells_n, aspects, scale, has_footer, int(image_h), self.expanded_preview is not None)
        if key == self._layout_key:
            return
        first = self._layout_key is None
        self._layout_key = key
        dock.set_class("cs-dock--compact", compact)
        dock.set_class("cs-dock--match", s.timeline_mode == "match")
        dock.set_class("cs-dock--short", short)
        dock.set_class("cs-dock--minimal", H < 108 * scale)
        gap = 6.0 * scale if wells_n == 2 else 0.0
        if not match:
            # At the first layout pass the preview well may not have a box yet.
            image_budget = image_h or H - (22.0 if short else 30.0) * scale - (21.0 + (35.0 if has_footer else 0.0)) * scale
            # Keep both preview actions reachable when a short dock narrows the image.
            width = min(W * 0.56, max(62.0 * scale, wells_n * max(aspects) * max(1.0, image_budget) + gap))
        else:
            # Variant B: compact vertically stacked flow column (~21% width) giving ~79% to hero timeline.
            available = max(0.0, W - 10 * scale)
            if wells_n == 2:
                preferred = min(available * 0.22, max(150.0 * scale, (H - 6.0 * scale) * 0.60))
                width = min(available * 0.36, max(120.0 * scale, preferred))
            else:
                preferred = min(available * 0.26, max(150.0 * scale, H * 0.92))
                width = min(available * 0.36, max(120.0 * scale, preferred))
        dock.set_class("cs-dock--wide-intervals", (W if self.expanded_preview is not None else W - width) >= 1250 * scale)
        width_px = f"{width:.0f}px"
        if first:
            media.set_property("width", width_px)
        elif s.timeline_mode == "match":
            # Replace any in-flight width animation from range or mask mode.
            media.animate("width", width_px, 0.0, start_value=width_px)
            media.set_property("width", width_px)
        else:
            media.animate("width", width_px, 0.24, "cubic-out")
        for lens in range(2):
            well = doc.get_element_by_id(f"cs-well-{lens}")
            if well is not None:
                if s.timeline_mode == "match":
                    well.remove_property("height")
                else:
                    well.set_property("height", "100%")
        self._lane_keys = {}
        self._request_update()

    def _scrub_tile(self, s, lens, snapshot):
        if self._film_source is not s.source or not self._film or lens >= len(self._film):
            return None
        view, start, end = self._film_sampling_view(s)
        if self._film_view != view or end <= start:
            return None
        row = self._film[lens]
        step = (end - start) / max(1, len(row))
        nearest = min(len(row) - 1, max(0, int((s.playhead - start) / step)))
        if nearest < 0 or row[nearest] is None:
            return None
        tile_ts = (
            start + float(self._film_times[nearest])
            if (self._film_times is not None and nearest < len(self._film_times)
                and self._film_times[nearest] is not None)
            else (start + (nearest + 0.5) * step)
        )
        if snapshot is not None and self._transport_clip is not None:
            clip_start = float(s.clips[self._transport_clip]["start_time"])
            snapshot_error = abs(s.playhead - clip_start - snapshot.timestamp)
            tile_error = abs(s.playhead - tile_ts)
            if snapshot_error <= max(0.10, tile_error):
                return None
        self._last_scrub_tile_ts = tile_ts
        return row[nearest]

    def _well_image(self, s, lens: int):
        mode = s.timeline_mode
        if mode == "match":
            show_ref = bool(getattr(s, "hold_ref", False))
            ref_imgs = getattr(s, "match_ref_images", None)
            use_ref = bool(show_ref and ref_imgs and lens < len(ref_imgs) and ref_imgs[lens] is not None)
            img = ref_imgs[lens] if use_ref else s.match_images[lens]
            aspect = (float(img.shape[1]) / max(1.0, float(img.shape[0]))
                      if (img is not None and hasattr(img, "shape") and len(img.shape) >= 2) else MATCH_ASPECT)
            # Per-lens revision avoids re-uploading lens B when only lens A received a new frame.
            revs = getattr(s, "match_ref_rev" if use_ref else "match_lens_rev", None)
            rev = int(revs[lens]) if (revs and lens < len(revs)) else int(s.match_rev)
            snap_phase = str((getattr(s, "snap", None) or {}).get("phase", "")).lower()
            src_frames = getattr(s, "match_source_frames", None)
            has_exact_src_frame = bool(src_frames and lens < len(src_frames) and src_frames[lens] is not None)
            show_mask = bool(
                not use_ref
                and img is not None
                and (snap_phase not in ("opening", "initializing") or (snap_phase == "initializing" and has_exact_src_frame))
                and getattr(s, "visual_opts", {}).get("show_slam_mask", True)
                and getattr(s, "source", None) is not None
                and callable(getattr(s, "has_any_mask", None))
                and s.has_any_mask()
            )
            frame_idx = None
            src_lenses = getattr(s, "match_source_lenses", None)
            mask_lens = int(src_lenses[lens]) if (src_lenses and lens < len(src_lenses)) else lens
            if show_mask:
                if has_exact_src_frame:
                    frame_idx = int(src_frames[lens])
                    if s.frame_count > 0:
                        frame_idx = max(0, min(s.frame_count - 1, frame_idx))
                else:
                    ts = float((getattr(s, "snap", None) or {}).get("timestamp", 0.0) or 0.0)
                    nf = getattr(s.source, "nearest_frame", None)
                    if callable(nf):
                        try:
                            frame_idx = int(nf(mask_lens, ts))
                            if s.frame_count > 0:
                                frame_idx = max(0, min(s.frame_count - 1, frame_idx))
                        except Exception:
                            frame_idx = None
                if frame_idx is None:
                    show_mask = False
            if show_mask:
                key = (
                    ("match", rev, lens, use_ref, frame_idx)
                    if mask_lens == lens
                    else ("match", rev, lens, use_ref, frame_idx, mask_lens)
                )
            else:
                key = ("match", rev, lens, use_ref)
            if show_mask and key == self._well_key[lens]:
                return key, None, aspect
            if show_mask and frame_idx is not None:
                circ = s.circles[mask_lens] if (s.mask_presets.get("circle", True) and mask_lens < len(s.circles)) else None
                occ = s.effective_occluder(mask_lens, frame_idx) if hasattr(s, "effective_occluder") else None
                op = (
                    s.tracked_overlay_mask_for(mask_lens, frame_idx)
                    if hasattr(s, "tracked_overlay_mask_for")
                    else (s.sam_mask_for(mask_lens, frame_idx) if hasattr(s, "sam_mask_for") else None)
                )
                paint = s.user_paint(mask_lens, frame_idx) if hasattr(s, "user_paint") else None
                if any(m is not None for m in (circ, occ, op, paint)):
                    pal = s.palette()
                    img = mk.compose_mask_well(
                        img,
                        circ,
                        occ,
                        op,
                        min(0.45, float(getattr(s, "mask_alpha", 0.45))),
                        controller_mod._rgb255(pal["error"]),
                        controller_mod._rgb255(pal["warning"]),
                        True,
                        [],
                        paint_masked=paint,
                        static_masked=None,
                    )
            return key, img, aspect

        if mode == "mask" and callable(getattr(s, "operator_mask_running", None)) and s.operator_mask_running():
            previews = getattr(s, "_operator_mask_preview", None)
            live = previews[lens] if (previews and lens < len(previews)) else None
            if live is not None:
                aspect = float(live.shape[1]) / max(1.0, float(live.shape[0]))
                live_masks = getattr(s, "_operator_mask_preview_masks", None)
                raw_mask = live_masks[lens] if (live_masks and lens < len(live_masks)) else None
                show_overlay = bool(getattr(s, "mask_show", True))
                alpha = float(getattr(s, "mask_alpha", 0.55))
                if raw_mask is not None and show_overlay:
                    pal = s.palette()
                    error_rgb = controller_mod._rgb255(pal["error"])
                    warning_rgb = controller_mod._rgb255(pal["warning"])
                    key = (
                        "operator-live",
                        int(getattr(s, "_operator_mask_preview_rev", 0)),
                        lens,
                        True,
                        round(alpha, 3),
                        error_rgb,
                        warning_rgb,
                    )
                    if key == self._well_key[lens]:
                        return key, None, aspect
                    lh, lw = int(live.shape[0]), int(live.shape[1])
                    op_masked = mk.valid_to_masked(raw_mask, lh, lw)
                    comp = mk.compose_mask_well(
                        live, None, None, op_masked, alpha, error_rgb, warning_rgb, True, []
                    )
                    return key, comp, aspect
                key = ("operator-live", int(getattr(s, "_operator_mask_preview_rev", 0)), lens, False)
                if key == self._well_key[lens]:
                    return key, None, aspect
                return key, live, aspect

        has_range_op_mask = bool(
            mode == "range"
            and getattr(s, "mask_show", True)
            and callable(getattr(s, "operator_mask_has_masks", None))
            and s.operator_mask_has_masks()
            and callable(getattr(s, "operator_mask_for", None))
        )

        def _maybe_compose_scrub_mask(raw_frame, frame_idx: int, base_key):
            if mode == "mask":
                if not getattr(s, "mask_show", False):
                    return base_key, raw_frame
                if not (callable(getattr(s, "has_any_mask", None)) and s.has_any_mask()):
                    return base_key, raw_frame
                pal = s.palette()
                error_rgb = controller_mod._rgb255(pal["error"])
                warning_rgb = controller_mod._rgb255(pal["warning"])
                ext_sig = (
                    s.external_static_mask_signature(lens, frame_idx)
                    if hasattr(s, "external_static_mask_signature")
                    else ()
                )
                key = (*base_key, "mask", frame_idx, s.wells_rev, s.paint_rev[lens], ext_sig, error_rgb, warning_rgb)
                if key == self._well_key[lens]:
                    return key, None
                circ = s.circles[lens] if (s.mask_presets.get("circle", True) and lens < len(s.circles)) else None
                occ = s.effective_occluder(lens, frame_idx) if hasattr(s, "effective_occluder") else (
                    s.occluders[lens] if (s.mask_presets.get("rim", False) and lens < len(s.occluders)) else None
                )
                op = (
                    s.tracked_overlay_mask_for(lens, frame_idx)
                    if hasattr(s, "tracked_overlay_mask_for")
                    else (s.sam_mask_for(lens, frame_idx) if hasattr(s, "sam_mask_for") else None)
                )
                paint = s.user_paint(lens, frame_idx) if hasattr(s, "user_paint") else None
                if not any(m is not None for m in (circ, occ, op, paint)):
                    return key, raw_frame
                static = (
                    s.static_overlay_for(lens, frame_idx)
                    if hasattr(s, "static_overlay_for")
                    else (s._static_paint_for(frame_idx)[lens] if hasattr(s, "_static_paint_for") else None)
                )
                comp = mk.compose_mask_well(
                    raw_frame,
                    circ,
                    occ,
                    op,
                    s.mask_alpha,
                    error_rgb,
                    warning_rgb,
                    True,
                    [],
                    paint_masked=paint,
                    static_masked=static,
                )
                return key, comp
            if not has_range_op_mask:
                return base_key, raw_frame
            pal = s.palette()
            error_rgb = controller_mod._rgb255(pal["error"])
            warning_rgb = controller_mod._rgb255(pal["warning"])
            wells_rev = int(getattr(s, "wells_rev", 0))
            paint_revs = getattr(s, "paint_rev", None)
            paint_rev = int(paint_revs[lens]) if (paint_revs and lens < len(paint_revs)) else 0
            key = (*base_key, "opmask", frame_idx, wells_rev, paint_rev, error_rgb, warning_rgb)
            if key == self._well_key[lens]:
                return key, None
            op = s.operator_mask_for(lens, frame_idx)
            if op is None:
                return key, raw_frame
            comp = mk.compose_mask_well(
                raw_frame,
                None,
                None,
                op,
                float(getattr(s, "mask_alpha", 0.55)),
                error_rgb,
                warning_rgb,
                True,
                [],
            )
            return key, comp

        scrub_active = self._drag == ("scrub",) and self._scrub_is_dragging and not self._awaiting_exact
        snapshot = self._transport_snapshot if self._playing or scrub_active else None
        if self._awaiting_exact or (self._transport is not None and self._drag == ("scrub",) and not scrub_active):
            snapshot = self._settled_proxy_preview(s)
            if snapshot is None or lens >= snapshot.lens_count or snapshot.preview[lens] is None:
                # The last visible texture stays in place until the target is decoded.
                return self._well_key[lens], None, self._well_aspect[lens]
        want_scrub_tile = (
            (scrub_active and (self._transport is not None or s.displayed[0] != s.frame))
            or (self._transport is None and (self._drag == ("scrub",) or self._playing) and s.displayed[0] != s.frame)
        )
        if want_scrub_tile:
            self._last_scrub_tile_ts = None
            tile = self._scrub_tile(s, lens, snapshot)
            if tile is not None:
                aspect = float(tile.shape[1]) / max(1.0, float(tile.shape[0]))
                tile_idx = s.frame
                tile_ts = self._last_scrub_tile_ts
                if tile_ts is not None and (mode == "mask" or has_range_op_mask) and getattr(s, "source", None) is not None:
                    nf = getattr(s.source, "nearest_frame", None)
                    if callable(nf):
                        try:
                            tile_idx = max(0, min(max(0, s.frame_count - 1), int(nf(lens, float(tile_ts)))))
                        except Exception:
                            tile_idx = s.frame
                base_key = ("film-scrub", s.source, id(tile), lens)
                key, out = _maybe_compose_scrub_mask(tile, tile_idx, base_key)
                if key == self._well_key[lens]:
                    return key, None, self._well_aspect[lens]
                return key, out, aspect
        if snapshot is not None and lens < snapshot.lens_count:
            frame = snapshot.preview[lens]
            if frame is not None:
                aspect = float(frame.shape[1]) / max(1.0, float(frame.shape[0]))
                snap_idx = s.frame
                if (mode == "mask" or has_range_op_mask) and getattr(s, "source", None) is not None:
                    nf = getattr(s.source, "nearest_frame", None)
                    snap_ts = getattr(snapshot, "timestamp", None)
                    if callable(nf) and snap_ts is not None:
                        try:
                            clips = getattr(s, "clips", None) or ()
                            clip_start = (
                                float(clips[self._transport_clip]["start_time"])
                                if (self._transport_clip is not None and 0 <= self._transport_clip < len(clips))
                                else 0.0
                            )
                            snap_idx = max(0, min(max(0, s.frame_count - 1), int(nf(lens, clip_start + float(snap_ts)))))
                        except Exception:
                            snap_idx = s.frame
                base_key = ("transport", self._transport, snapshot.revision, lens)
                key, out = _maybe_compose_scrub_mask(frame, snap_idx, base_key)
                if key == self._well_key[lens]:
                    return key, None, self._well_aspect[lens]
                return key, out, aspect
        idx, left, right = s.displayed
        frame = left if lens == 0 else right
        if frame is None:
            return None, None, 1.0
        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        aspect = float(fw) / max(1.0, float(fh))
        if mode == "mask":
            lens_idx = s._source_frame_for_lens(lens, idx) if hasattr(s, "_source_frame_for_lens") else idx
            box = None
            if self._drag and self._drag[0] == "box" and self._drag[1] == lens:
                box = (self._drag[2], self._drag[3], self._drag[4], self._drag[5])
            elif lens_idx is not None and (lens, lens_idx) in s.sam_boxes:
                box = s.sam_boxes[(lens, lens_idx)]
            pal = s.palette()
            error_rgb = controller_mod._rgb255(pal["error"])
            warning_rgb = controller_mod._rgb255(pal["warning"])
            ext_sig = (
                s.external_static_mask_signature(lens, idx)
                if hasattr(s, "external_static_mask_signature")
                else ()
            )
            key = ("mask", s.source, idx, lens, s.wells_rev, s.paint_rev[lens], ext_sig, box, error_rgb, warning_rgb)
            if key == self._well_key[lens]:
                return key, None, aspect
            circ = s.circles[lens] if s.mask_presets.get("circle", True) else None
            occ = s.effective_occluder(lens, idx) if hasattr(s, "effective_occluder") else (
                s.occluders[lens] if s.mask_presets.get("rim", False) else None
            )
            op = (
                s.tracked_overlay_mask_for(lens, idx)
                if hasattr(s, "tracked_overlay_mask_for")
                else s.sam_mask_for(lens, idx)
            )
            pts = (
                s.sam_points.get((lens, lens_idx), [])
                if (s.mask_show and lens_idx is not None)
                else []
            )
            paint = s.user_paint(lens, idx, include_people=s.mask_show)
            static = s.static_overlay_for(lens, idx) if hasattr(s, "static_overlay_for") else s._static_paint_for(idx)[lens]
            comp = mk.compose_mask_well(
                frame,
                circ,
                occ,
                op,
                s.mask_alpha,
                error_rgb,
                warning_rgb,
                s.mask_show,
                pts,
                box=box,
                paint_masked=paint,
                static_masked=static if s.mask_show else None,
            )
            return key, comp, aspect
        if has_range_op_mask:
            pal = s.palette()
            error_rgb = controller_mod._rgb255(pal["error"])
            warning_rgb = controller_mod._rgb255(pal["warning"])
            wells_rev = int(getattr(s, "wells_rev", 0))
            paint_revs = getattr(s, "paint_rev", None)
            paint_rev = int(paint_revs[lens]) if (paint_revs and lens < len(paint_revs)) else 0
            key = ("raw-opmask", s.source, idx, lens, s.frame_preview_revision, wells_rev, paint_rev, error_rgb, warning_rgb)
            if key == self._well_key[lens]:
                return key, None, aspect
            op = s.operator_mask_for(lens, idx)
            if op is None:
                return key, frame, aspect
            comp = mk.compose_mask_well(
                frame,
                None,
                None,
                op,
                float(getattr(s, "mask_alpha", 0.55)),
                error_rgb,
                warning_rgb,
                True,
                [],
            )
            return key, comp, aspect
        return ("raw", s.source, idx, lens, s.frame_preview_revision), frame, aspect

    def _sync_panorama_surface(self, s, panorama):
        if panorama is None:
            return
        if not self._panorama_active or s.source is None or not getattr(s, "clips", ()):
            self._clear_panorama_element(panorama)
            return
        index = s.active_clip_index()
        key = (s.source, index)
        if self._panorama_key != key:
            panorama.reset_capture_panorama()
            self._panorama_key = key
        urls = []
        for frame_key, url in zip(self._well_key, self._well_src):
            if not frame_key or (
                frame_key[0] in ("raw", "raw-opmask") and s.source.clip_index_for_frame(frame_key[2]) != index
            ):
                url = ""
            urls.append(url)
        if any(urls):
            panorama.set_capture_panorama(s.source, index, *urls)
        else:
            self._clear_panorama_element(panorama)

    def _update_wells(self, doc, s):
        for lens in range(2):
            el = doc.get_element_by_id(f"cs-img-{lens}")
            if el is None:
                continue
            key, tensor, aspect = self._well_image(s, lens)
            if key == self._well_key[lens]:
                continue
            if tensor is None:
                self._well_key[lens] = key
                if self._well_src[lens]:
                    el.remove_property("decorator")
                    self._well_src[lens] = ""
                continue
            if self._well_tex[lens] is None:
                self._well_tex[lens] = lf.ui.DynamicTexture()
            self._well_tex[lens].update(tensor)
            self._well_key[lens] = key
            self._well_aspect[lens] = aspect
            src = self._well_tex[lens].rml_source
            if src != self._well_src[lens]:
                el.set_property("decorator", f"image({src} contain center)")
                self._well_src[lens] = src

        if s.timeline_mode == "match":
            for lens in range(2):
                meter = doc.get_element_by_id(f"cs-meter-{lens}")
                if meter is not None:
                    inl, tot = self._lens_counts(s, lens)
                    pct = 100.0 * min(1.0, max(0.0, float(inl) / float(max(1, tot)))) if tot > 0 else 0.0
                    meter.set_property("width", f"{pct:.1f}%")

        panorama = (self.expanded_preview.panorama() if self.expanded_preview is not None
                    else doc.get_element_by_id("cs-panorama"))
        self._sync_panorama_surface(s, panorama)

    def _cancel_film_work(self):
        if self._film_job is None:
            return
        self._film_cancel.set()
        if not self._film_job.cancel() and not self._film_job.done():
            self._film_draining = self._film_job
        self._film_job = self._film_cancel = None

    def _reset_film(self):
        self._cancel_film_work()
        self._film = self._film_source = self._film_view = None
        self._film_n = 0
        self._film_cache.clear()
        self._film_clips.clear()

    def invalidate_color_caches(self, clip_path=None):
        self._close_transport()
        self._playing = False
        if clip_path is None:
            self._reset_film()
        else:
            # Views of several clips have no fingerprint of their own.
            self._cancel_film_work()
            self._film_source = None
            for view in tuple(self._film_cache):
                if view[0] is None or view[0][0] == clip_path:
                    del self._film_cache[view]
        self._request_update()

    @staticmethod
    def _color_transform(s) -> str:
        effective = getattr(s, "effective_color_transform", None)
        return effective() if callable(effective) else "original"

    @staticmethod
    def _clip_colors(s) -> dict:
        effective = getattr(s, "effective_clip_color_transforms", None)
        return effective() if callable(effective) else {}

    @staticmethod
    def _clip_color(clip, transform: str, clip_colors=None) -> str:
        """Clips that Automatic or HDR to SDR leaves alone keep their thumbnails when the selection changes."""
        transform = (clip_colors or {}).get(clip.get("path"), transform)
        if transform in ("auto", "hdr_to_sdr") and not (
                clip.get("hdr_to_sdr_supported") or transform == "auto" and clip.get("log_profile")):
            return "original"
        return transform

    def _sync_film_source(self, s):
        self._cancel_film_work()
        self._film = self._film_times = self._film_view = None
        self._film_source = s.source
        self._film_color = self._color_transform(s)
        self._film_clip_colors = self._clip_colors(s)
        self._film_n = 0
        self._film_clips = {}
        if getattr(s, "source_kind", "") == "video":
            for clip in s.clips:
                path = clip["path"]
                try:
                    stat = Path(path).stat()
                except OSError:
                    continue
                self._film_clips[path] = (
                    path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                    tuple(clip.get("stream_indices", ())), s.lens_count,
                    clip.get("packed_fisheye_layout"), clip.get("reverse_packed_lenses"),
                    bool(clip.get("assume_equirectangular")),
                    self._clip_color(clip, self._film_color, self._film_clip_colors),
                )
        retained = set(self._film_clips.values())
        for key in tuple(self._film_cache):
            if key[0] not in retained:
                del self._film_cache[key]
                self._film_times_cache.pop(key, None)
        self._lane_keys.pop("film", None)
        self._lane_keys.pop("film2", None)

    def _film_sampling_view(self, s):
        start, end = self._view(s)
        if self._film_clips and (len(s.clips) == 1 or self._local_clip(s)):
            index = s.active_clip_index()
            clip = s.clips[index]
            fingerprint = self._film_clips.get(clip["path"])
            span = s._clip_span(index)
            if fingerprint is not None and span is not None:
                origin = span[0]
                if s.timeline_mode == "mask":
                    span = s.mask_review_span(index)
                    if span is None:
                        return (None, start, end), start, end
                first, stop = span
                start, end = s.frame_times[first], s.frame_times[stop - 1]
                # Samples are evenly spaced inside this clip. A composite offset
                # change must not invalidate them when another clip is removed.
                return (fingerprint, first - origin, stop - origin, round(end - start, 9)), start, end
        return (None, start, end), start, end

    @staticmethod
    def _film_samples(source, clips, lenses, samples, cancel, *, color_transform: str = "original",
                      clip_colors=None, out_times: dict[int, float] | None = None):
        playback = None
        active_clip = None
        failed_seeks = {}
        # Group samples by clip, preserving progressive order inside each clip.
        jobs = ((source.clip_index_for_frame(source.nearest_frame(0, timestamp)) if clips else 0,
                 index, timestamp) for index, timestamp in samples)
        if len(clips) > 1:
            # Show one sample per clip first, then amortize decoder opens.
            first_by_clip, remaining = {}, []
            for job in jobs:
                if job[0] in first_by_clip:
                    remaining.append(job)
                else:
                    first_by_clip[job[0]] = job
            jobs = [*first_by_clip.values(), *sorted(remaining, key=lambda job: job[0])]
        try:
            for clip_index, index, timestamp in jobs:
                if cancel.is_set():
                    break
                previews = ()
                actual_ts = timestamp
                clip = clips[clip_index] if clips else None
                clip_color = ""
                if clip is not None:
                    clip_color = CaptureTimelinePanel._clip_color(clip, color_transform, clip_colors)
                    if failed_seeks.get(clip_index, 0) < 3:
                        try:
                            if playback is None:
                                playback = lf.slam.RecordingPlayback()
                            if clip_index != active_clip:
                                CaptureTimelinePanel._open_clip_playback(
                                    playback, clip, 160, clip_color
                                )
                                active_clip = clip_index
                            before = playback.snapshot().revision
                            playback.seek(max(0.0, timestamp - float(clip["start_time"])), approximate=True)
                            deadline = time.monotonic() + 2.0
                            while not cancel.is_set() and time.monotonic() < deadline:
                                snapshot = playback.snapshot()
                                if snapshot.revision != before and not playback.has_pending_seek(snapshot.revision):
                                    if snapshot.error:
                                        break
                                    if snapshot.lens_count and not snapshot.loading:
                                        previews = [frame.cpu() if frame is not None else None for frame in snapshot.preview]
                                        snap_ts = getattr(snapshot, "timestamp", None)
                                        if snap_ts is not None:
                                            actual_ts = float(clip["start_time"]) + float(snap_ts)
                                        break
                                cancel.wait(0.005)
                        except (RuntimeError, ValueError):
                            active_clip = None
                        if any(frame is not None for frame in previews):
                            failed_seeks.pop(clip_index, None)
                        else:
                            failed_seeks[clip_index] = failed_seeks.get(clip_index, 0) + 1
                            if playback is not None:
                                playback.close()
                                playback = None
                                active_clip = None
                if cancel.is_set():
                    break
                frames = []
                for lens in range(lenses):
                    frame = previews[lens] if lens < len(previews) else None
                    if frame is None:
                        try:
                            frame_idx = source.nearest_frame(lens, timestamp)
                            frame = source.read_preview(lens, frame_idx, 160, color_transform=clip_color)
                            actual_ts = timestamp
                        except (RuntimeError, ValueError, IndexError):
                            pass
                    frames.append(frame)
                if out_times is not None:
                    out_times[index] = actual_ts
                yield index, frames
        finally:
            if playback is not None:
                playback.close()

    def _ensure_film(self, s, n: int):
        if s.loading:
            return self._film
        if (self._film_source is not s.source or self._film_color != self._color_transform(s)
                or self._film_clip_colors != self._clip_colors(s)):
            self._sync_film_source(s)
        if self._film_job is not None and self._film_job.done():
            try:
                self._film = self._film_job.result()
                self._film_times = self._film_job_times
                if any(any(frame is not None for frame in row) for row in self._film):
                    self._film_cache[self._film_view] = (self._film, self._film_n)
                    if self._film_times is not None:
                        self._film_times_cache[self._film_view] = self._film_times
                    while len(self._film_cache) > 4:
                        evicted_key, _ = self._film_cache.popitem(last=False)
                        self._film_times_cache.pop(evicted_key, None)
            except Exception:
                self._film = ()
                self._film_times = None
            self._film_job = self._film_cancel = self._film_job_times = None
            self._film_revision += 1
        view, start, end = self._film_sampling_view(s)
        if self._film_view != view:
            self._cancel_film_work()
            self._film_view = view
            self._film, self._film_n = self._film_cache.get(view, (None, 0))
            self._film_times = self._film_times_cache.get(view)
            if view in self._film_cache:
                self._film_cache.move_to_end(view)
            self._film_revision += 1
        if self._film_job is not None:
            return self._film
        if self._film_n == n:
            return self._film
        if self._film_draining is not None:
            if not self._film_draining.done():
                return self._film
            self._film_draining = None

        src = s.source
        clips = tuple(s.clips) if s.source_kind == "video" else ()
        lenses = min(2, s.lens_count)
        color_transform, clip_colors = self._film_color, self._film_clip_colors
        cancel = Event()

        def _publish(rows, times):
            if self._film_cancel is cancel and not cancel.is_set():
                self._film = rows
                self._film_times = times
                self._film_revision += 1
                self._request_update()

        times_out: list[float | None] = [None] * n

        def _work():
            rows = [[None] * n for _ in range(lenses)]
            decoded_times: dict[int, float] = {}
            # Cover the timeline first, then fill the gaps in the same rows.
            order = [*range(0, n, 8), *range(4, n, 8), *range(2, n, 4), *range(1, n, 2)]
            samples = ((k, start + (end - start) * (k + 0.5) / n) for k in order)
            for completed, (k, frames) in enumerate(
                self._film_samples(src, clips, lenses, samples, cancel, color_transform=color_transform,
                                   clip_colors=clip_colors, out_times=decoded_times), 1
            ):
                for row, frame in zip(rows, frames):
                    row[k] = frame
                if k in decoded_times:
                    times_out[k] = float(decoded_times[k]) - start
                if completed < n and (completed == 1 or completed % 4 == 0):
                    snapshot = [row.copy() for row in rows]
                    times_snap = times_out.copy()
                    s.post(lambda snapshot=snapshot, times_snap=times_snap: _publish(snapshot, times_snap))
            return rows

        self._film_n = n
        self._film_cancel = cancel
        self._film_job_times = times_out
        self._film_job = s.pool.submit(_work)
        self._film_job.add_done_callback(lambda _f: s.post(self._request_update))
        return self._film

    @staticmethod
    def _film_slots(rows, width, height, lens):
        if not rows:
            return []
        n = len(rows[0])
        aspect = 1.0
        if not lens.get("is_fisheye"):
            frame = next((frame for frame in rows[0] if frame is not None), None)
            width_px, height_px = ((frame.shape[1], frame.shape[0]) if frame is not None
                                   else (lens.get("width", 1), lens.get("height", 1)))
            aspect = max(1, width_px) / max(1, height_px)
        pitch = max(1.0, (height - 2) * aspect + 2.0)
        count = min(n, max(1, round(width / pitch)))
        slots = []
        for slot in range(count):
            start, end = slot * n // count, (slot + 1) * n // count
            center = (start + end - 1) * 0.5
            available = (i for i in range(start, end) if any(row[i] is not None for row in rows))
            slots.append(min(available, key=lambda i: abs(i - center), default=start))
        return slots

    def _set_tex(self, doc, key_name: str, el_id: str, tensor: lf.Tensor) -> None:
        el = doc.get_element_by_id(el_id)
        if el is None:
            return
        if key_name not in self._tex:
            self._tex[key_name] = lf.ui.DynamicTexture()
        self._tex[key_name].update(tensor)
        src = self._tex[key_name].rml_source
        if src != self._tex_src.get(key_name):
            el.set_property("decorator", f"image({src} fill)")
            self._tex_src[key_name] = src

    def _clear_timeline(self, doc):
        changed = bool(self._tex_src) or self._axis_key is not None or self._playhead_left is not None
        for key in self._tex_src:
            el = doc.get_element_by_id(f"cs-tex-{key}" if key != "inset" else "cs-inset-tex")
            if el is not None:
                el.remove_property("decorator")
        self._tex_src.clear()
        self._lane_keys.clear()
        self._mask_cov_cache_key = None
        self._mask_cov_by_lens = {}
        self._mask_cov_times = {}
        self._set_mask_gaps([])
        self._set_mask_lane_detail("")
        self._lane_last_ts_paint.clear()
        self._fit_thresh_top = None
        self._inset_key = None
        if self._axis_key is not None:
            axis = doc.get_element_by_id("cs-axis")
            if axis is not None:
                axis.set_inner_rml("")
            self._axis_key = None
        if self._playhead_left is not None:
            playhead = doc.get_element_by_id("cs-playhead")
            if playhead is not None:
                playhead.set_property("display", "none")
            self._playhead_left = None
        return changed

    def _update_lanes(self, doc, s):
        self._refresh_range_targets(s)
        if s.frame_count <= 0 or s.duration <= 0.0:
            return False
        if self._renderer is None:
            self._renderer = lanes_mod.LaneRenderer(s.palette())
        R = self._renderer
        changed = False
        film_pending = self._film_job is not None
        film_rows = None
        film_slots = []
        view = self._view(s)
        get_scale = getattr(getattr(lf, "ui", None), "get_ui_scale", None)
        dp_scale = max(0.75, float((get_scale() if callable(get_scale) else 1.0) or 1.0))
        now_mono = time.monotonic()
        for lane in LANE_IDS:
            el = doc.get_element_by_id(f"cs-tex-{lane}")
            if el is None:
                continue
            p1 = el.parent()
            p2 = p1.parent() if p1 is not None else None
            if (p1 is not None and p1.get_property("display") == "none") or (
                p2 is not None and p2.get_property("display") == "none"
            ):
                continue
            w, h = int(el.absolute_width), int(el.absolute_height)
            if w < 8 or h < 4:
                continue
            structural_key = None
            if lane in ("film", "film2"):
                lens = int(lane == "film2")
                if lens == 0:
                    span = (s.mask_review_span() if s.timeline_mode == "mask"
                            else s.review_clip_span() if self._local_clip(s) else None)
                    frame_count = span[1] - span[0] if span is not None else s.frame_count
                    film_rows = self._ensure_film(s, min(frame_count, 64))
                    film_slots = self._film_slots(film_rows, w, h, s.lenses[0] if s.lenses else {})
                row = film_rows[lens] if film_rows and lens < len(film_rows) else []
                key = (w, h, s.range_rev, self._film_revision, s.stage)
            elif lane == "motion":
                if s.timeline_mode == "match":
                    clock_ts, clock_dur = (
                        s.slam_timeline_clock()
                        if hasattr(s, "slam_timeline_clock")
                        else (float(s.snap.get("timestamp", 0.0) or 0.0) if s.session is not None else 0.0, float(s.duration or 0.0))
                    )
                    worker_sig = (
                        bool(s.snap.get("parallel_submap_active", False)),
                        int(s.snap.get("followed_submap_index", -1)),
                        int(getattr(s, "lanes_rev", 0)),
                        round(clock_dur, 1),
                    )
                    ts = round(clock_ts, 1) if s.session is not None else 0.0
                    structural_key = (w, h, "match", s.odometry is not None, s.slam_phase, worker_sig)
                    key = (*structural_key, ts)
                else:
                    key = (w, h, s.range_rev, s.odometry is not None, s.stage)
            elif lane == "sharp":
                key = (w, h, s.range_rev, s.lanes_rev)
            elif lane == "mask":
                coverage = self._mask_coverage(s)
                lens_n = min(2, max(1, int(getattr(s, "lens_count", 1) or 1)))
                static_sig = tuple(
                    s.has_static_paint_for_lens(l) if hasattr(s, "has_static_paint_for_lens") else s.has_static_paint()
                    for l in range(lens_n)
                )
                op_frames = s.operator_mask_frame_count() if hasattr(s, "operator_mask_frame_count") else 0
                key = (
                    w, h, s.range_rev, s.lanes_rev, s.tracked_mask_count(), op_frames,
                    len(self._mask_gap_times), static_sig, lens_n,
                )
            elif lane == "range":
                key = (w, h, s.range_rev, s.timeline_mode)
            elif lane == "slam_loops":
                clock_ts, clock_dur = (
                    s.slam_timeline_clock()
                    if hasattr(s, "slam_timeline_clock")
                    else (float(s.snap.get("timestamp", 0.0) or 0.0) if s.session is not None else 0.0, float(s.duration or 0.0))
                )
                worker_sig = (
                    bool(s.snap.get("parallel_submap_active", False)),
                    int(s.snap.get("followed_submap_index", -1)),
                    int(getattr(s, "lanes_rev", 0)),
                    round(clock_dur, 1),
                )
                ts = round(clock_ts, 1) if s.session is not None else 0.0
                arcs_n = len(getattr(s, "loop_arcs", ()) or ())
                structural_key = (w, h, len(s.kf_marks), len(s.loop_marks), arcs_n, s.slam_phase, worker_sig)
                key = (*structural_key, ts)
            else:
                clock_ts, clock_dur = (
                    s.slam_timeline_clock()
                    if hasattr(s, "slam_timeline_clock")
                    else (float(s.snap.get("timestamp", 0.0) or 0.0) if s.session is not None else 0.0, float(s.duration or 0.0))
                )
                worker_sig = (
                    bool(s.snap.get("parallel_submap_active", False)),
                    int(s.snap.get("followed_submap_index", -1)),
                    int(getattr(s, "lanes_rev", 0)),
                    round(clock_dur, 1),
                )
                ts = round(clock_ts, 1) if s.session is not None else 0.0
                fit_n = len(getattr(s, "fit_trace", ()) or ())
                structural_key = (w, h, fit_n, getattr(s, "fit_unit", "cm"), s.slam_phase, worker_sig)
                key = (*structural_key, ts)
            full_key = (view, key)
            prev_full = self._lane_keys.get(lane)
            if full_key == prev_full:
                continue
            # Wall-clock throttle pure-timestamp repaints during fast SLAM replay while updating
            # immediately on any structural change (resize, new KF, new loop arc, new fit point).
            if (structural_key is not None and prev_full is not None
                    and prev_full[0] == view and prev_full[1][:-1] == structural_key
                    and (now_mono - self._lane_last_ts_paint.get(lane, 0.0)) < 0.065):
                continue
            self._lane_keys[lane] = full_key
            self._lane_last_ts_paint[lane] = now_mono
            if lane in ("film", "film2"):
                tensor = R.filmstrip(s, w, h, [row[i] for i in film_slots] if row else [], lens, view)
            elif lane == "motion":
                tensor = R.slam_motion_lane(s, w, h, dp_scale) if s.timeline_mode == "match" else R.motion(s, w, h, view)
            elif lane == "sharp":
                tensor = R.sharpness(s, w, h, view)
            elif lane == "mask":
                tensor = R.mask_lane(s, w, h, view, coverage)
            elif lane == "range":
                tensor = R.range_lane(s, w, h, show_handles=(s.timeline_mode == "range"), view=view)
            elif lane == "slam_loops":
                tensor = R.slam_loops_lane(s, w, h, dp_scale)
            else:
                tensor = R.slam_fit_lane(s, w, h, dp_scale)
                # Keep the threshold pill pixel-aligned with the dashed threshold line.
                pill = doc.get_element_by_id("cs-fit-thresh")
                if pill is not None and s.timeline_mode == "match":
                    ymax, thresh, _unit = R.fit_scale_and_threshold(s)
                    y_px = R.fit_threshold_y_px(h, ymax, thresh, dp_scale)
                    pill_h = 16.0 * dp_scale
                    top_px = max(2.0, min(float(h) - pill_h - 2.0, float(y_px) - 0.5 * pill_h))
                    top_str = f"{top_px:.1f}px"
                    if top_str != self._fit_thresh_top:
                        pill.set_property("top", top_str)
                        self._fit_thresh_top = top_str
            self._set_tex(doc, lane, f"cs-tex-{lane}", tensor)
            changed = True
        if film_pending != (self._film_job is not None) and self._handle is not None:
            self._handle.dirty("film_pending")
        return changed

    def _update_inset(self, doc, s):
        el = doc.get_element_by_id("cs-inset")
        tex_el = doc.get_element_by_id("cs-inset-tex")
        if el is None or tex_el is None:
            return
        show = bool(s.suggestion_accepted and s.suggestion is not None and s.timeline_mode == "range" and s.stage == 2)
        display = "block" if show else "none"
        if el.get_property("display") != display:
            el.set_property("display", display)
            if show:
                self._request_update()
        if not show:
            return
        w, h = int(tex_el.absolute_width), int(tex_el.absolute_height)
        if w < 16 or h < 8:
            return
        a, b = s.suggestion
        view = (max(0.0, a - 12.0), min(s.duration, b + 1.5))
        key = (w, h, s.range_rev, view)
        if key == self._inset_key:
            return
        self._inset_key = key
        R = self._renderer or lanes_mod.LaneRenderer(s.palette())
        self._set_tex(doc, "inset", "cs-inset-tex", R.inset_lane(s, w, h, view))

    def _update_axis(self, doc, s):
        axis = doc.get_element_by_id("cs-axis")
        if axis is None:
            return
        w = int(axis.absolute_width)
        if w < 40:
            return
        start, end = self._view(s)
        duration = max(0.0, end - start)
        if duration <= 0.0:
            return
        is_match = s.timeline_mode == "match"
        if is_match and s.session is not None:
            clock_ts, _clock_dur = (
                s.slam_timeline_clock()
                if hasattr(s, "slam_timeline_clock")
                else (float(s.snap.get("timestamp", 0.0) or 0.0), duration)
            )
            ts_sec = int(round(max(0.0, min(duration, clock_ts)))) if duration > 0.0 else int(round(max(0.0, clock_ts)))
        else:
            ts_sec = -1
        worker_sig = (
            bool(s.snap.get("parallel_submap_active", False)),
            int(s.snap.get("followed_submap_index", -1)),
        ) if is_match else None
        get_scale = getattr(getattr(lf, "ui", None), "get_ui_scale", None)
        dp_scale = max(0.75, float((get_scale() if callable(get_scale) else 1.0) or 1.0))
        key = (w, duration, is_match, ts_sec, worker_sig, round(dp_scale, 2))
        if key == self._axis_key:
            return
        self._axis_key = key
        span_px = w
        step = lanes_mod.timeline_tick_step(duration, float(span_px), (72.0 if is_match else 58.0) * dp_scale)
        chip_x = int(round(max(0.0, min(1.0, float(ts_sec) / max(1e-6, duration))) * span_px)) if (is_match and ts_sec >= 0) else -9999
        end_x = span_px
        chip_guard = int(round(52.0 * dp_scale))
        end_guard = int(round(62.0 * dp_scale))
        end_chip_guard = int(round(54.0 * dp_scale))
        chip_w = int(round(48.0 * dp_scale))
        chip_half = int(round(22.0 * dp_scale))
        pad_px = max(2, int(round(4.0 * dp_scale)))
        html = []
        t = 0.0
        while t <= duration:
            frac = min(1.0, t / max(1e-6, duration))
            x = int(round(frac * span_px))
            html.append(f'<span class="cs-tick" style="left:{x}px;"></span>')
            suppress = is_match and (abs(x - chip_x) < chip_guard or (x > 0 and abs(x - end_x) < end_guard))
            if not suppress:
                html.append(f'<span class="cs-tick-l" style="left:{x + pad_px}px;">{controller_mod.fmt_clock(t, False)}</span>')
            t += step
        if is_match:
            if abs(end_x - chip_x) >= end_chip_guard:
                html.append(f'<span class="cs-tick" style="left:{max(0, span_px - 1)}px;"></span>')
                html.append(f'<span class="cs-tick-l" style="right:{pad_px}px;">{controller_mod.fmt_clock(duration, False)}</span>')
            if ts_sec >= 0:
                chip_left = max(0, min(span_px - chip_w, chip_x - chip_half))
                html.append(f'<span class="cs-axis-chip" style="left:{chip_left}px;">{controller_mod.fmt_clock(float(ts_sec), False)}</span>')
        axis.set_inner_rml("".join(html))

    def _update_playhead(self, doc, s):
        ph = doc.get_element_by_id("cs-playhead")
        col = doc.get_element_by_id("cs-texcol")
        if ph is None or col is None:
            return
        start, end = self._view(s)
        if end <= start:
            return
        w = float(col.absolute_width)
        if w < 10.0:
            return
        if s.timeline_mode == "match" and s.session is not None:
            t, _ = (
                s.slam_timeline_clock()
                if hasattr(s, "slam_timeline_clock")
                else (float(s.snap.get("timestamp", 0.0) or 0.0), float(s.duration or 0.0))
            )
        else:
            t = s.playhead
        frac = max(0.0, min(1.0, (t - start) / max(1e-6, end - start)))
        left = f"{frac * w:.1f}px"
        if left != self._playhead_left:
            if self._playhead_left is None:
                ph.remove_property("display")
            ph.set_property("left", left)
            self._playhead_left = left

    # ------------------------------------------------------------------ Mouse interactions
    def _lane_time(self, event) -> tuple[float, float, float]:
        hit = self._doc.get_element_by_id("cs-hit") if self._doc else None
        if hit is None:
            return 0.0, 0.0, 1.0
        s = self._controller()
        mx = float(event.get_parameter("mouse_x", "0"))
        my = float(event.get_parameter("mouse_y", "0"))
        x0 = float(hit.absolute_left)
        w = max(1.0, float(hit.absolute_width))
        frac = max(0.0, min(1.0, (mx - x0) / w))
        start, end = self._view(s)
        if mx >= x0 + w - 1.0:
            return end, my, w
        return start + frac * (end - start), my, w

    @staticmethod
    def _local_clip(s):
        return getattr(s, "timeline_mode", "") in ("range", "mask") and len(s.clips) > 1

    @classmethod
    def _view(cls, s):
        if s.timeline_mode == "match":
            clock_fn = getattr(s, "slam_timeline_clock", None)
            if callable(clock_fn):
                _ts, dur = clock_fn()
                if dur > 0.0:
                    return 0.0, float(dur)
            return 0.0, s.duration
        if s.timeline_mode == "mask":
            span = s.mask_review_span()
            return (s.frame_times[span[0]], s.frame_times[span[1] - 1]) if span else (0.0, 0.0)
        if cls._local_clip(s):
            span = s.review_clip_span()
            if span is not None:
                first, stop = span
                return s.frame_times[first], s.frame_times[stop - 1]
        return 0.0, s.duration

    @staticmethod
    def _adjacent_clip(s, delta):
        index = s.active_clip_index() + delta
        while 0 <= index < len(s.clips):
            if s.timeline_mode != "mask" or s.mask_review_span(index) is not None:
                return index
            index += delta
        return None

    def _switch_clip(self, s, delta):
        if s.loading or not self._local_clip(s):
            return
        index = self._adjacent_clip(s, delta)
        if index is None:
            return
        if s.timeline_mode == "mask":
            first, _ = s.mask_review_span(index)
            start = s.frame_times[first]
        else:
            start = float(s.clips[index]["start_time"])
        if s.extraction.enabled and s.stage in (2, controller_mod.OUTPUT):
            if not s.extraction.select_clip(s, index):
                return
        self._scrub_to(s, start)

    @staticmethod
    def _interval_hint(label):
        return f"{lf.ui.tr(label)}\n{lf.ui.tr('video_extractor.draw_interval_hint')}"

    def _can_edit_intervals(self, s):
        return s.timeline_mode == "range" and self._can_transport(s) and s.can_edit_range_intervals()

    def _interval_context(self, s):
        return s.source, s.active_clip_index(), s.range_rev

    def _interval_tool(self, s):
        if self._range_tool is None or not self._can_edit_intervals(s):
            return ""
        mode, source, index = self._range_tool
        return mode if source is s.source and index == s.active_clip_index() else ""

    def _set_interval_tool(self, tool):
        if tool == self._range_tool:
            return
        self._range_tool = tool
        if self._handle is not None:
            self._handle.dirty("range_add_active")
            self._handle.dirty("range_cut_active")
            self._handle.dirty("range_tool_active")
        self._request_update()

    def _toggle_interval_tool(self, mode):
        s = self._controller()
        if not self._can_edit_intervals(s):
            return
        self.stop_transport(restore_frame=True)
        self._finish_drag(s, commit=False)
        tool = None if self._interval_tool(s) == mode else (mode, s.source, s.active_clip_index())
        self._set_interval_tool(tool)

    def _on_timeline_key(self, event):
        s = self._controller()
        if int(event.get_parameter("key_identifier", "0")) == KI_ESCAPE:
            if self._drag is not None and self._drag[0] == "interval":
                self._finish_drag(s, commit=False)
                event.stop_propagation()
                return
            if self._interval_tool(s):
                self._set_interval_tool(None)
                event.stop_propagation()
                return
        s.on_rml_key(event)

    def _interval_frame(self, s, timestamp):
        first, stop = s.review_clip_span() or (0, len(s.frame_times))
        tl = s._active_timeline_lens() if hasattr(s, "_active_timeline_lens") else 0
        return min(stop - 1, max(first, int(s.source.nearest_frame(tl, timestamp))))

    def _interval_drag_valid(self, s):
        return self._can_edit_intervals(s) and self._drag[-1] == self._interval_context(s)

    def _interval_preview(self, s):
        if self._drag is None or self._drag[0] != "interval" or not self._interval_drag_valid(s):
            return None
        first, stop = self._drag[4]
        return s.frame_times[first], s.frame_times[stop - 1], self._drag[2] == "cut"

    def _selected_interval_times(self, s):
        if not self._can_edit_intervals(s):
            return None
        interval = s.selected_range_interval()
        return (s.frame_times[interval[0]], s.frame_times[interval[1] - 1]) if interval else None

    def _interval_candidate(self, frame):
        _, old, edge, anchor, _, _ = self._drag
        if edge in ("in", "out") and frame == anchor:
            return old
        if edge == "in":
            return min(frame, old[1] - 1), old[1]
        if edge == "out":
            return old[0], max(old[0] + 1, frame + 1)
        return min(frame, anchor), max(frame, anchor) + 1

    def _refresh_range_targets(self, s):
        """Keep the draft's real drag targets and immediate RML selection feedback."""
        if self._doc is None:
            return
        hit = self._doc.get_element_by_id("cs-hit")
        row = self._doc.get_element_by_id("cs-tex-range")
        targets = self._doc.get_element_by_id("cs-range-targets")
        feedback = self._doc.get_element_by_id("cs-interval-feedback")
        if hit is None or targets is None or feedback is None:
            return
        editable = row is not None and self._can_edit_intervals(s) and row.absolute_height > 0
        start, end = self._view(s) if editable else (0.0, 0.0)
        handles = lanes_mod.visible_range_handles(s, (start, end)) if editable and not self._interval_tool(s) else ()
        top = row.absolute_top - hit.absolute_top if editable else 0.0
        height = row.absolute_height if editable else 0.0
        key = (handles, top, height, start, end)

        def percentage(value):
            return 100 * min(1.0, max(0.0, (value - start) / max(end - start, 1e-6)))

        # Do not replace the pressed grip while dragging. The committed range
        # and its targets change only after release.
        if key != self._range_hit_key:
            self._range_hit_key = key
            elements = []
            for index, (_, timestamp) in enumerate(handles):
                position = percentage(timestamp)
                side = " is-end" if position >= 99.9 else " is-start" if position <= 0.1 else ""
                elements.append(
                    f'<div class="cs-range-grip{side}" data-resize="timeline-range" data-range-grip="{index}" '
                    f'style="top:{top}px;height:{height}px;left:{position}%"></div>')
            targets.set_inner_rml("".join(elements))

        preview = self._interval_preview(s) if editable else None
        selected = self._selected_interval_times(s) if editable else None
        active = preview[:2] if preview else selected
        cutting = bool(preview and preview[2])
        feedback_key = (active, cutting, top, height, start, end)
        if feedback_key != self._range_feedback_key:
            self._range_feedback_key = feedback_key
            feedback.set_property("display", "block" if active else "none")
            feedback.set_class("is-cut", cutting)
            if active:
                left, right = percentage(active[0]), percentage(active[1])
                for name, value in (("top", f"{top}px"), ("height", f"{height}px"),
                                    ("left", f"{left}%"), ("width", f"{right - left}%")):
                    feedback.set_property(name, value)

    def _range_handle_at(self, s, t, y, width):
        if not self._can_edit_intervals(s) or self._doc is None:
            return None
        row = self._doc.get_element_by_id("cs-tex-range")
        if row is None or not row.absolute_top <= y < row.absolute_top + row.absolute_height:
            return None
        start, end = self._view(s)
        handles = lanes_mod.visible_range_handles(s, (start, end))
        if not handles:
            return None
        name, timestamp = min(handles, key=lambda handle: abs(t - handle[1]))
        if t >= timestamp:
            name = next((edge for edge, time in reversed(handles)
                         if abs(time - timestamp) <= 1e-6), name)
        tolerance = (end - start) * 10.0 / max(1.0, width)
        return name if abs(t - timestamp) <= tolerance else None

    def _on_lane_hover(self, event):
        s = self._controller()
        hit = self._doc.get_element_by_id("cs-hit") if self._doc else None
        if hit is None:
            return
        if s.timeline_mode == "match":
            if hit.get_property("cursor") != "crosshair":
                hit.set_property("cursor", "crosshair")
                self._hit_cursor = "crosshair"
            self._update_match_hover(s, event)
            return
        if s.timeline_mode == "mask":
            if self._hit_cursor != "pointer":
                hit.set_property("cursor", "pointer")
                self._hit_cursor = "pointer"
            if self._drag is None:
                self._update_mask_hover(s, event)
            else:
                self._hide_match_hover()
            return
        self._hide_match_hover()
        dragging_range = self._drag is not None and self._drag[0] in ("in", "out", "interval")
        timestamp, y, width = self._lane_time(event)
        handle = not s.loading and self._range_handle_at(s, timestamp, y, width)
        row = self._doc.get_element_by_id("cs-tex-range")
        drawing = self._interval_tool(s) and row is not None and row.absolute_top <= y < row.absolute_top + row.absolute_height
        cursor = "crosshair" if drawing else ("ew-resize" if dragging_range or handle else "pointer")
        if cursor != self._hit_cursor:
            hit.set_property("cursor", cursor)
            self._hit_cursor = cursor

    def _on_lane_out(self, _event):
        self._hide_match_hover()

    def _hide_match_hover(self):
        s = self._existing_controller()
        if s is not None:
            if hasattr(s, "set_timeline_hover_time"):
                s.set_timeline_hover_time(None)
            if hasattr(s, "set_hovered_loop_arc"):
                s.set_hovered_loop_arc(None)
        if not self._hover_active or self._doc is None:
            return
        self._hover_active = False
        for el_id in ("cs-hover-line", "cs-hover-chip"):
            el = self._doc.get_element_by_id(el_id)
            if el is not None:
                el.set_property("display", "none")

    @staticmethod
    def _hit_test_loop_arc(arcs, px: float, y_local: float, width: float, height: float, duration: float):
        if not arcs or duration <= 0.0 or width <= 1.0 or height < 12.0:
            return None
        rail_h = min(8.0, max(4.0, height / 9.0))
        rail_y0 = max(1.0, (height - 1.0) - rail_h)
        max_ry = max(8.0, rail_y0 - 5.0)
        best_arc = None
        best_dist = 10.0
        for a, b in arcs:
            t0, t1 = (float(a), float(b)) if a <= b else (float(b), float(a))
            x0 = (t0 / duration) * width
            x1 = (t1 / duration) * width
            d = min(math.hypot(px - x0, y_local - rail_y0), math.hypot(px - x1, y_local - rail_y0))
            span = x1 - x0
            if span >= 3.0 and (x0 - 8.0) <= px <= (x1 + 8.0):
                cx = 0.5 * (x0 + x1)
                rx = 0.5 * span
                ry = max(8.0, min(max_ry, math.sqrt(span / max(1.0, width)) * max_ry * 1.18))
                u = max(-1.0, min(1.0, (px - cx) / max(1e-3, rx)))
                arc_y = rail_y0 - ry * math.sqrt(max(0.0, 1.0 - u * u))
                d = min(d, abs(y_local - arc_y))
            if d < best_dist:
                best_dist = d
                best_arc = (t0, t1)
        return best_arc

    def _update_match_hover(self, s, event):
        if self._doc is None:
            return
        _cur_ts, active_dur = s.slam_timeline_clock() if hasattr(s, "slam_timeline_clock") else (0.0, float(s.duration or 0.0))
        if active_dur <= 0.0:
            return
        t, my, width = self._lane_time(event)
        frac = max(0.0, min(1.0, t / max(1e-6, active_dur)))
        px = frac * width
        if hasattr(s, "set_timeline_hover_time"):
            s.set_timeline_hover_time(t)

        hovered_arc = None
        loops_el = self._doc.get_element_by_id("cs-tex-slam_loops")
        if loops_el is not None:
            ly0 = float(loops_el.absolute_top)
            lh = float(loops_el.absolute_height)
            if lh > 0.0 and ly0 <= my <= ly0 + lh:
                hovered_arc = self._hit_test_loop_arc(
                    getattr(s, "loop_arcs", ()) or (), px, my - ly0, width, lh, active_dur,
                )
        if hasattr(s, "set_hovered_loop_arc"):
            s.set_hovered_loop_arc(hovered_arc)

        parts = [controller_mod.fmt_clock(t, False)]
        if hovered_arc is not None:
            parts.append(
                self._tr("capture.loop_arc_hover", "Loop {start} ↔ {end}").format(
                    start=controller_mod.fmt_clock(hovered_arc[0], False),
                    end=controller_mod.fmt_clock(hovered_arc[1], False),
                )
            )
        odo = getattr(s, "odometry", None)
        if odo and odo.get("times_s") and not (getattr(s, "snap", None) or {}).get("parallel_submap_active"):
            sp = lanes_mod._interp1d(odo["times_s"], odo["speeds_mps"], t)
            parts.append(f"{sp:.2f} m/s")
        trace = getattr(s, "fit_trace", ()) or ()
        if trace and t <= trace[-1][0] + 0.5:
            xs = [pt[0] for pt in trace]
            fit_v = lanes_mod._interp1d(xs, [pt[1] for pt in trace], t)
            unit = getattr(s, "fit_unit", "cm") or "cm"
            parts.append(f"{fit_v:.1f} {unit}")
        kf_marks = getattr(s, "kf_marks", ()) or ()
        if kf_marks:
            last_t = float(kf_marks[-1][0]) if isinstance(kf_marks[-1], (tuple, list)) else float(kf_marks[-1])
            if t <= last_t + 1.0:
                best_idx, best_item = min(
                    enumerate(kf_marks),
                    key=lambda pair: abs((float(pair[1][0]) if isinstance(pair[1], (tuple, list)) else float(pair[1])) - t),
                )
                nearest_kf = int(best_item[1]) if (isinstance(best_item, (tuple, list)) and len(best_item) > 1) else (best_idx + 1)
                parts.append(f"KF {nearest_kf}")
        text = " · ".join(parts)
        if text != self._hover_text:
            self._hover_text = text
            if self._handle is not None:
                self._handle.dirty("hover_text")
        line = self._doc.get_element_by_id("cs-hover-line")
        chip = self._doc.get_element_by_id("cs-hover-chip")
        if line is not None:
            line.set_property("display", "block")
            line.set_property("left", f"{px:.1f}px")
        if chip is not None:
            chip.set_property("display", "block")
            chip.set_class("is-alert", False)
            chip_left = px + 8.0 if px < width - 190.0 else max(4.0, px - 184.0)
            chip.set_property("left", f"{chip_left:.1f}px")
        self._hover_active = True

    def _mask_coverage(self, s) -> dict[int, list[dict]]:
        clip = s._mask_clip(s.frame) if hasattr(s, "_mask_clip") else 0
        lens_n = min(2, max(1, int(getattr(s, "lens_count", 1) or 1)))
        sam_on = s.sam_enabled_for(s.frame) if hasattr(s, "sam_enabled_for") else True
        tracked = s.tracked_mask_count() if hasattr(s, "tracked_mask_count") else 0
        op_frames = s.operator_mask_frame_count() if hasattr(s, "operator_mask_frame_count") else 0
        key = (id(s.source), clip, s.lanes_rev, s.range_rev, tracked, op_frames, sam_on, lens_n)
        if key != self._mask_cov_cache_key:
            self._mask_cov_cache_key = key
            if hasattr(s, "mask_range_coverage_by_lens"):
                cov_by_lens = s.mask_range_coverage_by_lens()
            else:
                raw = s.mask_range_coverage_entries() if hasattr(s, "mask_range_coverage_entries") else []
                cov_by_lens = {0: raw} if raw else {}
            self._mask_cov_by_lens = cov_by_lens
            self._mask_cov_times = {
                lens: [float(entry.get("time_s", 0.0)) for entry in entries]
                for lens, entries in cov_by_lens.items()
            }
            sam_only_cov = {
                lens: [e for e in entries if not e.get("automatic")]
                for lens, entries in cov_by_lens.items()
            }
            sam_only_cov = {lens: entries for lens, entries in sam_only_cov.items() if entries}
            gaps = s.mask_gap_times(sam_only_cov) if (sam_only_cov and hasattr(s, "mask_gap_times")) else []
            self._set_mask_gaps(gaps)
            total = sum(len(entries) for entries in cov_by_lens.values())
            if total > 0:
                found_n = sum(1 for entries in cov_by_lens.values() for e in entries if e.get("found", False))
                if sam_only_cov:
                    self._set_mask_lane_detail("100%" if not gaps else "")
                else:
                    pct = int(round(100.0 * found_n / max(1, total)))
                    self._set_mask_lane_detail(f"{pct}%" if found_n > 0 else "")
            else:
                all_static = all(
                    s.has_static_paint_for_lens(l) if hasattr(s, "has_static_paint_for_lens") else s.has_static_paint()
                    for l in range(lens_n)
                )
                self._set_mask_lane_detail("100%" if all_static else "")
        return self._mask_cov_by_lens

    def _mask_hover_text(self, s, t: float, half_window_s: float = 0.05) -> tuple[str, bool]:
        start, _end = self._view(s)
        parts = [controller_mod.fmt_clock(max(0.0, t - start), True)]
        lens_n = min(2, max(1, int(getattr(s, "lens_count", 1) or 1)))
        cov_by_lens = self._mask_coverage(s)
        manual_masked = s.per_frame_masked_keys() if hasattr(s, "per_frame_masked_keys") else set()
        manual_edits = s.per_frame_mask_keys() if hasattr(s, "per_frame_mask_keys") else set()
        times = getattr(s, "frame_times", ()) or ()
        lo_t, hi_t = t - half_window_s, t + half_window_s

        any_missing = False
        lbl_masked = self._tr("capture.mask_status_masked", "Masked")
        lbl_missing = self._tr("capture.mask_status_missing", "Missing mask")
        lbl_none = self._tr("capture.mask_status_none", "Not masked")
        lbl_edited = self._tr("capture.mask_status_edited", "Edited")

        for lens in range(lens_n):
            has_static = (
                s.has_static_paint_for_lens(lens)
                if hasattr(s, "has_static_paint_for_lens")
                else s.has_static_paint()
            )
            state = 1 if has_static else 0
            edited = False
            lens_times = lanes_mod.LaneRenderer._lens_frame_times(s, lens)
            if lens_times:
                l_lo = bisect.bisect_left(lens_times, lo_t)
                l_hi = bisect.bisect_right(lens_times, hi_t)
                l_idx = bisect.bisect_left(lens_times, t)
                l_cands = [i for i in (l_idx - 1, l_idx) if 0 <= i < len(lens_times)]
                l_nearest = min(l_cands, key=lambda i: abs(lens_times[i] - t)) if l_cands else None
                for fi in range(l_lo, l_hi):
                    if (lens, fi) in manual_edits:
                        edited = True
                    if (lens, fi) in manual_masked and state == 0:
                        state = 1
                if l_nearest is not None and abs(lens_times[l_nearest] - t) <= max(half_window_s, 0.15):
                    if (lens, l_nearest) in manual_edits:
                        edited = True
                    if (lens, l_nearest) in manual_masked and state == 0:
                        state = 1

            entries = cov_by_lens.get(lens, ())
            et = self._mask_cov_times.get(lens, ())
            if entries and et:
                i0 = bisect.bisect_left(et, lo_t)
                i1 = bisect.bisect_right(et, hi_t)
                matched = entries[i0:i1]
                if not matched:
                    cands = [i for i in (i0 - 1, i0) if 0 <= i < len(et)]
                    if cands:
                        best = min(cands, key=lambda i: abs(et[i] - t))
                        if abs(et[best] - t) <= max(half_window_s * 2.0, 0.25):
                            matched = [entries[best]]
                for entry in matched:
                    found = bool(entry.get("found", False))
                    frame_idx = entry.get("frame")
                    if not found and frame_idx is not None and (lens, int(frame_idx)) in manual_masked:
                        found = True
                    st = 1 if found else (0 if entry.get("automatic") else 2)
                    if st > state:
                        state = st

            if state == 2:
                any_missing = True
                status = lbl_missing
            elif state == 1:
                status = lbl_masked
            else:
                status = lbl_none

            if lens_n == 1:
                parts.append(status)
                if edited:
                    parts.append(lbl_edited)
            else:
                tag = self._tr(f"capture.lane_lens{lens + 1}_short", f"L{lens + 1}")
                desc = f"{status} ({lbl_edited})" if edited else status
                parts.append(f"{tag}: {desc}")

        return " · ".join(parts), any_missing

    def _update_mask_hover(self, s, event):
        if self._doc is None or s.duration <= 0.0:
            return
        start, end = self._view(s)
        span = end - start
        if span <= 1e-6:
            self._hide_match_hover()
            return
        t, _y, width = self._lane_time(event)
        frac = max(0.0, min(1.0, (t - start) / span))
        px = frac * width
        half_win = max(0.05, 1.5 * span / max(1.0, width))
        text, any_missing = self._mask_hover_text(s, t, half_win)
        if text != self._hover_text:
            self._hover_text = text
            if self._handle is not None:
                self._handle.dirty("hover_text")
        line = self._doc.get_element_by_id("cs-hover-line")
        chip = self._doc.get_element_by_id("cs-hover-chip")
        if line is not None:
            line.set_property("display", "block")
            line.set_property("left", f"{px:.1f}px")
        if chip is not None:
            chip.set_property("display", "block")
            chip.set_class("is-alert", any_missing)
            est_w = max(float(chip.absolute_width or 0.0), len(text) * 6.6 + 20.0)
            chip_left = px + 8.0 if px + 8.0 + est_w <= width - 4.0 else max(4.0, px - est_w - 8.0)
            chip.set_property("left", f"{chip_left:.1f}px")
        self._hover_active = True

    def _jump_mask_gap(self, direction: int) -> None:
        s = self._controller()
        if not self._can_transport(s) or s.timeline_mode != "mask":
            return
        cov_by_lens = self._mask_coverage(s)
        sam_only_cov = {
            lens: [e for e in entries if not e.get("automatic")]
            for lens, entries in cov_by_lens.items()
        }
        sam_only_cov = {lens: entries for lens, entries in sam_only_cov.items() if entries}
        target = s.next_mask_gap_time(direction, sam_only_cov) if (sam_only_cov and hasattr(s, "next_mask_gap_time")) else None
        if target is None:
            return
        self._scrub_to(s, target)

    def _on_lane_down(self, event):
        s = self._controller()
        if not self._can_transport(s) or s.timeline_mode == "match":
            return
        t, y, width = self._lane_time(event)
        handle = self._range_handle_at(s, t, y, width)
        target = event.target() if hasattr(event, "target") else None
        if handle is None and target is not None and target.has_attribute("data-range-grip"):
            grip = int(target.get_attribute("data-range-grip"))
            handles = lanes_mod.visible_range_handles(s, self._view(s)) if self._can_edit_intervals(s) else ()
            if 0 <= grip < len(handles):
                handle = handles[grip][0]
        row = self._doc.get_element_by_id("cs-tex-range") if self._doc else None
        if (row is not None and row.absolute_top <= y < row.absolute_top + row.absolute_height
                and self._can_edit_intervals(s)):
            tool = self._interval_tool(s)
            if tool or isinstance(handle, tuple):
                if int(event.get_parameter("button", "0")) != 0:
                    return
                self.stop_transport(restore_frame=True)
                frame = self._interval_frame(s, t)
                old, edge = (None, tool) if tool else handle
                if old is not None:
                    s.select_range_interval(old, seek=False)
                self._drag = ("interval", old, edge, frame, old or (frame, frame + 1), self._interval_context(s))
                self._refresh_range_targets(s)
                self._request_update()
                return
            frame = self._interval_frame(s, t)
            selected = next((span for span in s.range_intervals() if span[0] <= frame < span[1]), None)
            if selected is not None:
                s.select_range_interval(selected, seek=False, keep_draft=True)
        if handle in ("in", "out"):
            self._drag = (handle,)
            self._drag_clip = s.active_clip_index()
            return
        self._drag = ("scrub",)
        self._scrub_is_dragging = False
        self._hide_match_hover()
        self._scrub_to(s, t)

    @staticmethod
    def _brush_erase_override(event) -> bool | None:
        if event is None:
            return None
        if event.get_bool_parameter("ctrl_key", False) is True:
            return True
        if event.get_bool_parameter("shift_key", False) is True:
            return False
        return None

    def update_brush_cursors(self, doc, prefix, s):
        cursor = s.brush_cursor if s.timeline_mode == "mask" and s.displayed[0] == s.frame else None
        erasing = s.effective_brush_erase() if hasattr(s, "effective_brush_erase") else (getattr(s, "mask_tool", None) == "erase")
        for lens in range(2):
            element = doc.get_element_by_id(f"{prefix}{lens}-cursor")
            if element is None:
                continue
            image = doc.get_element_by_id(f"{prefix}{lens}")
            rect = self._well_rect(lens, image) if cursor and cursor[0] == lens else None
            if rect is not None:
                rx, ry, rw, rh = rect
                _, u, v = cursor
                radius = s._brush_radius_fraction(max(s._lens_shape(lens))) * max(rw, rh)
                element.set_property("left", f"{rx - image.absolute_left + rw * u - radius:.2f}px")
                element.set_property("top", f"{ry - image.absolute_top + rh * v - radius:.2f}px")
                element.set_property("width", f"{2 * radius:.2f}px")
                element.set_property("height", f"{2 * radius:.2f}px")
                for corner in ("top-left", "top-right", "bottom-left", "bottom-right"):
                    element.set_property(f"border-{corner}-radius", f"{radius:.2f}px")
            element.set_class("is-visible", rect is not None)
            element.set_class("is-erasing", rect is not None and erasing)

    def bind_mask_images(self, doc, prefix):
        for lens in range(2):
            img = doc.get_element_by_id(f"{prefix}{lens}")
            if img is not None:
                img.add_event_listener("mousedown", lambda event, lens=lens, img=img: self._on_well_down(lens, event, img))
                img.add_event_listener("mousemove", lambda event, lens=lens, img=img: self._on_well_hover(lens, event, img))
                img.add_event_listener("mouseout", lambda _e: self._controller().set_brush_cursor(None, 0.0, 0.0))

    def _well_rect(self, lens, el):
        if el is None:
            return None
        ex, ey = float(el.absolute_left), float(el.absolute_top)
        ew, eh = float(el.absolute_width), float(el.absolute_height)
        if ew < 4.0 or eh < 4.0:
            return None
        aspect = self._well_aspect[lens]
        if ew / eh > aspect:
            rw, rh = eh * aspect, eh
            rx, ry = ex + 0.5 * (ew - rw), ey
        else:
            rw, rh = ew, ew / aspect
            rx, ry = ex, ey + 0.5 * (eh - rh)
        return rx, ry, rw, rh

    def _well_norm(self, lens: int, event, image=None) -> tuple[float, float] | None:
        if image is None and self._doc is not None:
            image = self._doc.get_element_by_id(f"cs-img-{lens}")
        rect = self._well_rect(lens, image)
        if rect is None:
            return None
        rx, ry, rw, rh = rect
        mx = float(event.get_parameter("mouse_x", "0"))
        my = float(event.get_parameter("mouse_y", "0"))
        u = (mx - rx) / max(1.0, rw)
        v = (my - ry) / max(1.0, rh)
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return None
        s = self._controller()
        if s.timeline_mode == "mask":
            if (s.displayed[0] != s.frame or self._playing or self._awaiting_exact
                    or (self._drag is not None and self._drag[0] == "scrub")):
                return None
        return max(0.0, min(1.0, u)), max(0.0, min(1.0, v))

    def _on_well_down(self, lens: int, event, image=None):
        s = self._controller()
        extraction = getattr(s, "extraction", None)
        if extraction and extraction.people_masks_only(s):
            return
        if s.loading:
            return
        can_brush_people = callable(getattr(s, "can_brush_people_proposal", None)) and s.can_brush_people_proposal()
        can_edit = s.can_edit_masks() if callable(getattr(s, "can_edit_masks", None)) else (
            not getattr(s, "loading", False) and getattr(s, "slam_phase", "ready") in ("ready", "stopped")
        )
        if ((s.mask_edit_locked() and not can_brush_people) or s.timeline_mode != "mask" or s.stage != 3
                or not can_edit or not s.mask_frame_is_kept(s.frame)):
            return
        uv = self._well_norm(lens, event, image)
        if uv is None:
            return
        u, v = uv
        tool = mk.effective_mask_tool(s)
        if can_brush_people and tool not in ("paint", "erase"):
            return
        btn = int(event.get_parameter("button", "0"))
        if btn not in (0, 1) or (btn != 0 and tool != "sam"):
            return
        if tool in ("paint", "erase"):
            self._drag_image = image
            self._drag = ("brush", lens, (s.source, s.frame))
            override = self._brush_erase_override(event)
            if override is None:
                s.brush_start(lens, u, v)
            else:
                s.brush_start(lens, u, v, erase=override)
        elif tool == "box":
            self._drag_image = image
            self._drag = ("box", lens, u, v, u, v, (s.source, s.frame))
            s.wells_rev += 1
            s.touch(rail=False)
        else:
            s.mask_click(lens, u, v, positive=(btn == 0))

    def _on_well_hover(self, lens: int, event, image=None):
        s = self._controller()
        if s.timeline_mode != "mask":
            return
        uv = self._well_norm(lens, event, image)
        if uv is None:
            s.set_brush_cursor(None, 0.0, 0.0)
            return
        override = self._brush_erase_override(event)
        if override is None:
            s.set_brush_cursor(lens, uv[0], uv[1])
        else:
            s.set_brush_cursor(lens, uv[0], uv[1], erase_override=override)

    def _on_move(self, event):
        if self._drag is None:
            return
        s = self._controller()
        if self._cancel_stale_mask_drag(s):
            return
        kind = self._drag[0]
        if kind == "scrub":
            t, _, _ = self._lane_time(event)
            if t != s.playhead:
                self._scrub_is_dragging = True
                self._scrub_to(s, t)
        elif kind == "interval":
            if not self._interval_drag_valid(s):
                self._finish_drag(s, commit=False)
                return
            t, _, _ = self._lane_time(event)
            frame = self._interval_frame(s, t)
            candidate = self._interval_candidate(frame)
            if candidate != self._drag[4]:
                self._drag = (*self._drag[:4], candidate, self._drag[5])
                self._refresh_range_targets(s)
        elif kind in ("in", "out") and s.stage == 2:
            t, _, _ = self._lane_time(event)
            if self._drag_clip is not None:
                s.set_clip_edge(kind, t, clip_index=self._drag_clip)
            else:
                s.set_clip_edge(kind, t)
        elif kind == "interval":
            if not self._interval_drag_valid(s):
                self._finish_drag(s, commit=False)
                return
            t, _, _ = self._lane_time(event)
            candidate = self._interval_candidate(self._interval_frame(s, t))
            self._drag = (*self._drag[:4], candidate, self._drag[5])
            self._refresh_range_targets(s)
            self._request_update()
        elif kind == "brush":
            lens = self._drag[1]
            uv = self._well_norm(lens, event, self._drag_image)
            if uv is not None:
                s.brush_to(lens, uv[0], uv[1])
        elif kind == "box":
            lens, u0, v0 = self._drag[1], self._drag[2], self._drag[3]
            uv = self._well_norm(lens, event, self._drag_image)
            if uv is not None:
                self._drag = ("box", lens, u0, v0, uv[0], uv[1], self._drag[-1])
                s.wells_rev += 1
                self._request_update()

    def _on_up(self, _event):
        s = self._controller()
        if not self._cancel_stale_mask_drag(s):
            if self._drag and self._drag[0] == "interval" and _event is not None:
                self._on_move(_event)
            if self._drag == ("scrub",) and _event is not None and not s.loading:
                t, _, _ = self._lane_time(_event)
                if t != s.playhead:
                    self._scrub_is_dragging = False
                    self._scrub_to(s, t)
            if self._drag and self._drag[0] == "interval" and _event is not None:
                self._on_move(_event)
            self._finish_drag(s, commit=True)
            if _event is not None and hasattr(s, "_sync_brush_modifier"):
                s._sync_brush_modifier(_event)

    def _cancel_stale_mask_drag(self, s):
        if self._drag is None or self._drag[0] not in ("brush", "box"):
            return False
        source, frame = self._drag[-1]
        can_edit = s.can_edit_masks() if callable(getattr(s, "can_edit_masks", None)) else (
            not getattr(s, "loading", False) and getattr(s, "slam_phase", "ready") in ("ready", "stopped")
        )
        if (source is s.source and frame == s.frame == s.displayed[0]
                and s.timeline_mode == "mask" and s.stage == 3 and can_edit):
            return False
        self._finish_drag(s, commit=False)
        return True

    def _finish_drag(self, s, *, commit):
        if self._drag is None:
            return
        drag, self._drag = self._drag, None
        self._drag_image = None
        self._drag_clip = None
        if drag[0] == "scrub" and self._transport is not None and not self._awaiting_exact:
            if commit and self._uses_transport(s) and self._settled_proxy_preview(s) is None:
                self._seek_transport(s, s.playhead)
            self._finish_transport_preview(s)
        elif drag[0] == "interval":
            old, edge, candidate, context = drag[1], drag[2], drag[4], drag[5]
            if commit and self._can_edit_intervals(s) and context == self._interval_context(s):
                if edge == "cut":
                    s.set_range_interval(context[1], candidate, None)
                else:
                    s.set_range_interval(context[1], old, candidate)
            if edge in ("add", "cut"):
                self._set_interval_tool(None)
            self._refresh_range_targets(s)
            self._request_update()
        elif drag[0] == "brush":
            if drag[-1][0] is s.source:
                s.brush_end()
        elif drag[0] == "box":
            s.wells_rev += 1
            if commit:
                s.mask_box(*drag[1:6])
            self._request_update()

    @staticmethod
    def _uses_transport(s):
        return (not s.loading and s.source_kind == "video" and bool(s.clips)
                and (s.stage in (1, 2, controller_mod.OUTPUT) and s.timeline_mode == "range"
                     or s.stage == 3 and s.timeline_mode == "mask" and s.slam_phase == "ready"))

    def _close_transport(self):
        transport = self._transport
        self._transport = self._transport_source = self._transport_clip = None
        self._transport_color = None
        self._transport_snapshot = None
        self._awaiting_exact = False
        if transport is not None:
            transport.pause()
            s = self._existing_controller()
            pool = getattr(s, "pool", None) if s is not None and not getattr(s, "_shutting_down", False) else None
            if pool is not None:
                try:
                    pool.submit(transport.close)
                except RuntimeError:
                    transport.close()
            else:
                transport.close()

    def _seek_transport(self, s, seconds, *, scrubbing=False):
        s.seek(seconds, decode_preview=False)
        index = s.active_clip_index()
        clip = s.clips[index]
        color = self._clip_color(clip, self._color_transform(s), self._clip_colors(s))
        timestamp = s.playhead if self._playing else s.frame_times[s.frame]
        local_time = max(0.0, timestamp - float(clip["start_time"]))
        if self._transport_source is not s.source:
            self._close_transport()
            self._transport = lf.slam.RecordingPlayback()
            self._transport_source = s.source
        if self._transport_clip != index or self._transport_color != color:
            try:
                self._open_clip_playback(self._transport, clip, 320, color)
            except (RuntimeError, ValueError):
                self._recover_transport(s)
                return
            self._transport_clip = index
            self._transport_color = color
            self._transport_snapshot = None
        self._awaiting_exact = False
        try:
            if self._playing:
                self._transport.play()
            if scrubbing:
                self._transport.seek(local_time, approximate=True)
            else:
                self._transport.seek(local_time)
        except RuntimeError:
            if not self._transport.snapshot().error:
                raise
            self._recover_transport(s)
            return
        self._request_update()

    @staticmethod
    def _open_clip_playback(playback, clip, width, color_transform: str):
        layout = clip.get("packed_fisheye_layout")
        if layout:
            playback._open_packed_fisheye(
                clip["path"], width, layout, clip["reverse_packed_lenses"], color_transform=color_transform)
        else:
            kwargs = {"width": width, "allow_proxy": True, "color_transform": color_transform}
            if clip.get("assume_equirectangular"):
                kwargs["assume_equirectangular"] = True
            if clip.get("exact_video_times"):
                kwargs["exact_video_times"] = True
            playback.open(clip["path"], **kwargs)

    def _recover_transport(self, s):
        self._close_transport()
        self._playing = False
        s.request_frame_decode(s.frame)
        s.touch(rail=False)

    def _settled_proxy_preview(self, s):
        if self._transport is None or self._transport_source is not s.source:
            return None
        if self._transport_clip != s.active_clip_index():
            return None
        snapshot = self._transport_snapshot
        if snapshot is None or self._transport.has_pending_seek(snapshot.revision):
            return None
        clip_start = float(s.clips[self._transport_clip]["start_time"])
        tl = s._active_timeline_lens() if hasattr(s, "_active_timeline_lens") else 0
        return snapshot if s.source.nearest_frame(tl, clip_start + snapshot.timestamp) == s.frame else None

    @staticmethod
    def _clip_playback_window(s, clip_index=None):
        if s.timeline_mode == "mask":
            span = s.mask_review_span(clip_index)
            if span is None:
                return None
            first, stop = span
            return float(s.frame_times[first]), float(s.frame_times[stop - 1]), True
        review_span = getattr(s, "review_clip_span", None)
        frame_times = getattr(s, "frame_times", None)
        if review_span is not None and frame_times:
            idx = s.active_clip_index() if clip_index is None else int(clip_index)
            span = review_span(idx)
            if span is not None:
                excluded = getattr(s, "_excluded_clips", None)
                if excluded and idx in excluded:
                    return None
                first, stop = span
                kept = s.clip_kept_frames(span)
                if kept is None:
                    return None
                begin, end = kept
                clip_in = max(float(s.range_in), float(frame_times[begin]))
                clip_out = min(float(s.range_out), float(frame_times[end - 1]))
                trimmed_out = end < stop
                return clip_in, clip_out, trimmed_out
        if frame_times and getattr(s, "excluded", None):
            kept = s.clip_kept_frames((0, len(frame_times)))
            if kept is None:
                return None
            begin, end = kept
            if begin > 0 or end < len(frame_times):
                return float(frame_times[begin]), float(frame_times[end - 1]), end < len(frame_times)
        return float(s.range_in), float(s.range_out), False

    @classmethod
    def _next_playable_clip_start(cls, s, start_index):
        clips = getattr(s, "clips", ()) or ()
        for idx in range(start_index, len(clips)):
            window = cls._clip_playback_window(s, idx)
            if window is None:
                continue
            clip_in, clip_out, _ = window
            if clip_in <= clip_out and (s.timeline_mode == "mask" or clip_in < s.range_out):
                return max(float(clips[idx]["start_time"]), clip_in)
        return None

    def _advance_frame_playback(self, s, dt):
        target = s.playhead + dt * 6.0
        mask = s.timeline_mode == "mask"
        end = self._view(s)[1] if mask else s.range_out
        if target >= end:
            next_start = (self._next_playable_clip_start(s, s.active_clip_index() + 1)
                          if mask else None)
            self._playing = next_start is not None
            target = next_start if self._playing else end
        elif mask:
            target = self._mask_playback_time(s, target, s.active_clip_index())
        s.seek(target)
        if self._playing:
            self._request_update()

    @staticmethod
    def _mask_playback_time(s, timestamp, clip_index) -> float:
        tl = s._active_timeline_lens() if hasattr(s, "_active_timeline_lens") else 0
        frame = s.source.nearest_frame(tl, timestamp)
        if s.mask_frame_is_kept(frame):
            return timestamp
        target = s.mask_review_frame(frame, clip_index, direction=1)
        return s.frame_times[target] if target is not None else timestamp

    def _poll_transport(self, s):
        snapshot = self._transport.snapshot()
        if self._awaiting_exact:
            if snapshot.loading or self._transport.has_pending_seek(snapshot.revision):
                self._request_update()
            elif not snapshot.error and snapshot.lens_count:
                self._transport_snapshot = snapshot
            return
        if snapshot.error:
            self._recover_transport(s)
            return
        if snapshot.loading:
            self._request_update()
            return
        if self._transport.has_pending_seek(snapshot.revision):
            self._request_update()
            if self._drag is None or self._drag[0] != "scrub":
                return
        if not snapshot.lens_count:
            return
        if not self._playing:
            self._transport_snapshot = snapshot
            return
        self._request_update()
        clip = s.clips[self._transport_clip]
        timestamp = float(clip["start_time"]) + snapshot.timestamp
        window = self._clip_playback_window(s, self._transport_clip)
        if window is None:
            next_start = self._next_playable_clip_start(s, self._transport_clip + 1)
            if next_start is not None:
                self._seek_transport(s, next_start)
            else:
                self._playing = False
                self._transport.pause()
                self._finish_transport_preview(s)
            return
        _, clip_out, trimmed_out = window
        stop_time = clip_out if trimmed_out else float(s.range_out)
        if timestamp >= stop_time:
            next_start = (self._next_playable_clip_start(s, self._transport_clip + 1)
                          if s.timeline_mode == "mask" else None)
            if next_start is not None:
                self._seek_transport(s, next_start)
            else:
                self._playing = False
                self._transport.pause()
                s.seek(stop_time, decode_preview=False)
                self._finish_transport_preview(s)
        elif s.timeline_mode == "mask" and (
            (target := self._mask_playback_time(s, timestamp, self._transport_clip)) != timestamp
        ):
            self._seek_transport(s, target)
        elif snapshot.finished:
            next_start = self._next_playable_clip_start(s, self._transport_clip + 1)
            if next_start is not None:
                self._seek_transport(s, next_start)
            else:
                self._playing = False
                s.seek(min(timestamp, clip_out), decode_preview=False)
                self._finish_transport_preview(s)
        else:
            self._transport_snapshot = snapshot
            if timestamp != s.playhead:
                # The transport clock can slightly overshoot the last sample.
                s.seek(min(timestamp, clip_out), decode_preview=False)

    def _scrub_to(self, s, seconds):
        if not self._uses_transport(s):
            s.seek(seconds)
            return
        if self._playing:
            self._playing = False
            if self._transport is not None:
                self._transport.pause()
        self._seek_transport(s, seconds, scrubbing=self._drag == ("scrub",))
        if self._drag != ("scrub",):
            self._finish_transport_preview(s)

    def _finish_transport_preview(self, s):
        self._awaiting_exact = True
        self._exact_preview_revision = s.frame_preview_revision
        if self._handle is not None:
            self._handle.dirty("preview_pending")
        s.request_frame_decode(s.frame)

    @staticmethod
    def _can_transport(s):
        op_running = callable(getattr(s, "operator_mask_running", None)) and s.operator_mask_running()
        return (not s.loading and not op_running and s.source is not None and s.frame_count > 0
                and (s.timeline_mode != "mask" or s.mask_review_span() is not None))

    def _step_frame(self, delta):
        s = self._controller()
        if not self._can_transport(s):
            return
        if s.timeline_mode == "mask":
            frame = s.mask_review_frame(s.frame + delta, s.active_clip_index(), direction=delta)
            if frame is not None:
                s.seek(s.frame_times[frame])
        else:
            s.step(delta)

    def _toggle_play(self):
        s = self._controller()
        if not self._can_transport(s):
            return
        self._playing = not self._playing
        self._play_last = time.monotonic()
        if self._uses_transport(s):
            if self._playing:
                window = self._clip_playback_window(s)
                if window is None:
                    start = self._next_playable_clip_start(s, 0)
                    if start is None:
                        self._playing = False
                        s.touch(rail=False)
                        return
                else:
                    clip_in, clip_out, trimmed_out = window
                    limit = clip_out if trimmed_out else float(s.range_out)
                    start = max(clip_in, s.playhead) if s.playhead < limit else clip_in
                    if s.timeline_mode == "mask":
                        start = self._mask_playback_time(s, start, s.active_clip_index())
                self._seek_transport(s, start)
            elif self._transport is not None:
                self._transport.pause()
                self._finish_transport_preview(s)
        s.touch(rail=False)

    # ------------------------------------------------------------------ Text helpers
    @staticmethod
    def _lens_counts(s, lens: int) -> tuple[int, int]:
        counts = getattr(s, "match_counts", None)
        if counts and lens < len(counts):
            inl, tot = counts[lens]
            if inl > 0 or tot > 0:
                return int(inl), int(tot)
        snap = getattr(s, "snap", None) or {}
        li = snap.get("lens_inliers") or ()
        lf_ = snap.get("lens_features") or ()
        inl = int(li[lens]) if lens < len(li) else 0
        tot = int(lf_[lens]) if lens < len(lf_) else 0
        return inl, tot

    @staticmethod
    def _tr(key: str, fallback: str) -> str:
        tr_fn = getattr(getattr(lf, "ui", None), "tr", None)
        if callable(tr_fn):
            val = tr_fn(key)
            if val and val != key:
                return val
        return fallback

    @classmethod
    def _match_badge(cls, lens: int) -> str:
        s = cls._controller()
        snap = getattr(s, "snap", None) or {}
        follow_label = ""
        if lens == 0 and snap.get("parallel_submap_active"):
            follow_label = str(snap.get("followed_submap_label") or "").strip()
        base = f"LENS {lens + 1} · {follow_label}" if follow_label else f"LENS {lens + 1}"
        if getattr(s, "hold_ref", False):
            return f"{base} · REF"
        return base

    @classmethod
    def _lens_inlier_text(cls, lens: int) -> tuple[str, str, bool]:
        s = cls._controller()
        inl, tot = cls._lens_counts(s, lens)
        if tot <= 0 and inl <= 0:
            return ("—", "", False)
        degraded = tot >= 20 and (float(inl) / float(max(1, tot))) < 0.20
        matched_lbl = cls._tr("capture.matched_unit", "matched")
        return (f"{inl}", f" / {tot} {matched_lbl}" if tot > 0 else "", degraded)

    @classmethod
    def _match_clock(cls) -> str:
        s = cls._controller()
        if hasattr(s, "slam_timeline_clock"):
            t, dur = s.slam_timeline_clock()
        else:
            t = float((getattr(s, "snap", None) or {}).get("timestamp", 0.0) or 0.0) if s.session is not None else 0.0
            dur = float(s.duration or 0.0)
        return f"{controller_mod.fmt_clock(t, False)} / {controller_mod.fmt_clock(dur, False)}"

    @classmethod
    def _match_phase_sub(cls) -> str:
        s = cls._controller()
        if s.slam_phase == "done":
            return cls._tr("capture.phase_done", "Ready for dataset selection & training")
        step = s.slam_step_index()
        if step == 0:
            snap = getattr(s, "snap", None) or {}
            if snap.get("parallel_submap_active"):
                follow_label = str(snap.get("followed_submap_label") or "").strip()
                if follow_label:
                    return cls._tr(
                        "capture.following_submap_local",
                        "Following: {label} (local frame)",
                    ).format(label=follow_label)
            if getattr(s, "fit_unit", "cm") == "cm":
                return cls._tr("capture.phase_tracking_lidar", "Estimating pose from LiDAR + IMU")
            return cls._tr("capture.phase_tracking_visual", "Tracking visual features & camera poses")
        if step == 1:
            return cls._tr("capture.phase_loops", "Closing loops & optimizing pose graph")
        if step == 2:
            return cls._tr("capture.phase_refine", "Bundle-adjusting camera poses")
        return cls._tr("capture.phase_color", "Colorizing dense point cloud")

    @classmethod
    def _loops_summary(cls) -> tuple[int, str]:
        s = cls._controller()
        snap = getattr(s, "snap", None) or {}
        loops = max(int(snap.get("loop_closures", 0) or 0), len(getattr(s, "loop_arcs", ()) or ()))
        kf = int(snap.get("keyframes", 0) or 0)
        return loops, f"{kf} keyframes"

    @classmethod
    def _speed_summary(cls) -> tuple[str, str]:
        s = cls._controller()
        ts = float((getattr(s, "snap", None) or {}).get("timestamp", 0.0) or 0.0) if s.session is not None else 0.0
        cur, peak = lanes_mod.LaneRenderer.speed_at_and_peak(s, ts)
        if cur is None:
            return "—", ""
        return f"{cur:.1f} m/s", f"peak {peak:.1f} m/s"

    @classmethod
    def _fit_title(cls) -> str:
        unit = getattr(cls._controller(), "fit_unit", "cm") or "cm"
        if unit == "cm":
            return cls._tr("capture.lane_lidar_fit", "LiDAR Fit")
        return cls._tr("capture.lane_reproj", "Reproj Error")

    @classmethod
    def _fit_summary(cls) -> tuple[str, str, int]:
        s = cls._controller()
        ymax, thresh, unit = lanes_mod.LaneRenderer.fit_scale_and_threshold(s)
        _ = ymax
        snap = getattr(s, "snap", None) or {}
        trace = getattr(s, "fit_trace", ()) or ()
        val = None
        if unit == "cm":
            lidar_m = float(snap.get("lidar_rmse_m", 0.0) or 0.0)
            if lidar_m > 0.0:
                val = lidar_m * 100.0
        else:
            reproj = float(snap.get("reprojection_median_px", 0.0) or snap.get("rmse", 0.0) or 0.0)
            if reproj > 0.0:
                val = reproj
        if val is None and trace:
            val = float(trace[-1][1])
        lim_str = f"{thresh:.0f} {unit}" if unit == "cm" else f"{thresh:.1f} {unit}"
        if val is None:
            return "—", f"≤ {lim_str}", -1
        watch_lo = thresh * (2.0 / 3.0)
        if val > thresh:
            health = 2
            word = cls._tr("capture.fit_poor", "Poor")
            sub = f"{word} · > {lim_str}"
        elif val > watch_lo:
            health = 1
            word = cls._tr("capture.fit_watch", "Watch")
            sub = f"{word} · ≤ {lim_str}"
        else:
            health = 0
            word = cls._tr("capture.fit_good", "Good")
            sub = f"{word} · ≤ {lim_str}"
        return f"{val:.1f} {unit}", sub, health

    @classmethod
    def _fit_scale_label(cls) -> str:
        ymax, _thresh, unit = lanes_mod.LaneRenderer.fit_scale_and_threshold(cls._controller())
        return f"{ymax:.0f}" if unit == "cm" else f"{ymax:.1f}"

    @classmethod
    def _fit_thresh_label(cls) -> str:
        _ymax, thresh, unit = lanes_mod.LaneRenderer.fit_scale_and_threshold(cls._controller())
        lim = cls._tr("capture.fit_limit", "limit")
        val = f"{thresh:.0f} {unit}" if unit == "cm" else f"{thresh:.1f} {unit}"
        return f"{lim} {val}"

    def _set_mask_lane_detail(self, value: str) -> None:
        if value != self._mask_lane_detail:
            self._mask_lane_detail = value
            if self._handle is not None:
                self._handle.dirty("mask_detail")

    def _set_mask_gaps(self, gaps: list[float]) -> None:
        prev_n = len(self._mask_gap_times)
        self._mask_gap_times = list(gaps)
        if len(self._mask_gap_times) != prev_n and self._handle is not None:
            self._handle.dirty("mask_gap_count")
            self._handle.dirty("mask_gap_text")

    def _mask_gap_text(self) -> str:
        count = len(self._mask_gap_times)
        if count <= 0:
            return ""
        if count == 1:
            return self._tr("capture.mask_gap_one", "1 gap")
        return self._tr("capture.mask_gap_many", "{count} gaps").format(count=count)

    @staticmethod
    def _sharp_detail(s) -> str:
        completed, total = s.sharpness_progress
        return f"{completed * 100 // total}%" if s.sharpness_pending and total else ""

    @staticmethod
    def _range_detail(s) -> str:
        if not s.frame_count:
            return ""
        intervals = s.range_intervals()
        if not intervals:
            return lf.ui.tr("capture.clip_excluded")
        if len(intervals) > 1:
            return f"{len(intervals)} · {lf.ui.tr('video_extractor.kept_ranges')}"
        span = s.review_clip_span()
        if span is not None:
            kept = s.clip_kept_frames(span)
            if kept is None:
                return lf.ui.tr("capture.clip_excluded")
            origin = s.frame_times[span[0]]
            start, end = s.frame_times[kept[0]] - origin, s.frame_times[kept[1] - 1] - origin
        elif s.excluded:
            first, stop = intervals[0]
            start, end = s.frame_times[first], s.frame_times[stop - 1]
        else:
            start, end = s.range_in, s.range_out
        return f"{controller_mod.fmt_clock(start)}–{controller_mod.fmt_clock(end)}"

    @staticmethod
    def _motion_detail(s) -> str:
        speed = lanes_mod.LaneRenderer.speed_at(s, s.playhead)
        return f"{speed:.1f} m/s" if speed is not None else ""

    @staticmethod
    def _film_size(s, lens: int) -> str:
        if lens >= len(s.lenses):
            return ""
        metadata = s.lenses[lens]
        width, height = metadata.get("width", 0), metadata.get("height", 0)
        return f"{width} × {height}" if width and height else ""

    @classmethod
    def _lens_label(cls, lens: int) -> str:
        s = cls._controller()
        if s.timeline_mode == "match":
            if s.lens_count > 1:
                return f"Lens {lens + 1} · Reference KF | Live Frame (Feature Matching)"
            return "Reference KF | Live Frame (Feature Matching)" if lens == 0 else "Secondary lens"
        return f"Lens {lens + 1}"

    @classmethod
    def _lens_foot(cls, lens: int) -> str:
        s = cls._controller()
        if s.timeline_mode == "mask":
            if callable(getattr(s, "operator_mask_running", None)) and s.operator_mask_running():
                return mk.operator_mask_status_text(s)
            if lens < len(s.coverage):
                return f"{100.0 * s.coverage[lens]['masked']:.1f}% masked"
            return ""
        clips = getattr(s, "clips", ()) or ()
        if len(clips) > 1:
            ci = s.active_clip_index()
            return f"Video {ci + 1}/{len(clips)} · Frame {s.frame + 1} / {s.frame_count}"
        return f"Frame {s.frame + 1} / {s.frame_count}"

    @classmethod
    def _legend_left(cls) -> str:
        s = cls._controller()
        if s.timeline_mode == "match":
            return "Green: mapped points · Yellow: candidate features"
        if s.timeline_mode == "mask":
            parts = [cls._tr("capture.mask_legend_sam", "Click/Box = SAM 2")]
            for action, key, fallback in (
                ("CAPTURE_MASK_BRUSH", "capture.mask_brush", "Brush"),
                ("CAPTURE_MASK_ERASE", "capture.mask_erase", "Erase"),
                ("CAPTURE_TOGGLE_MASK_OVERLAY", "capture.mask_overlay_short", "Overlay"),
            ):
                trigger = mk._capture_shortcut(action)
                if trigger:
                    parts.append(f"{trigger} = {cls._tr(key, fallback)}")
            return " · ".join(parts)
        if cls._controller().extraction.enabled:
            parts = [lf.ui.tr("video_extractor.scrub_legend")]
            if s.stage != 2:
                return parts[0]
            parts.append(lf.ui.tr("video_extractor.draft_range_legend").format(
                keep=lf.ui.tr("common.apply" if s.selected_range_interval() else "common.add"),
                cut=lf.ui.tr("video_extractor.cut_span")))
        else:
            parts = ["Drag timeline to scrub", "I / O = In / Out"]
        x_key = mk._capture_shortcut("CAPTURE_EXCLUDE_SPAN")
        if x_key:
            parts.append(f"{x_key} = {cls._tr('input_settings.action.capture_exclude_span', 'Exclude')}")
        return " · ".join(parts)

    @classmethod
    def _legend_right(cls) -> str:
        s = cls._controller()
        if s.timeline_mode == "match":
            rej = int(s.snap.get("masked_keypoints_rejected", 0) or 0)
            if rej > 0:
                return f"Masked rejected: {rej:,}"
        t_key = mk._capture_shortcut("CAPTURE_TOGGLE_TIMELINE")
        if t_key:
            key = "video_extractor.timeline_label" if cls._controller().extraction.enabled else "capture.timeline_label"
            return f"{t_key} = {lf.ui.tr(key)}"
        return ""

    @classmethod
    def _slam_state(cls) -> str:
        s = cls._controller()
        if s.slam_phase == "done":
            return "Tracking done"
        return str(s.snap.get("state") or "Starting")

    def _time_text(self) -> str:
        s = self._controller()
        if s.timeline_mode == "match" and s.session is not None:
            t, d = (
                s.slam_timeline_clock()
                if hasattr(s, "slam_timeline_clock")
                else (float(s.snap.get("timestamp", 0.0) or 0.0), float(s.duration or 0.0))
            )
            return f"{controller_mod.fmt_clock(t, False)} / {controller_mod.fmt_clock(d, False)}"
        start, end = self._view(s)
        return f"{controller_mod.fmt_clock(s.playhead - start)} / {controller_mod.fmt_clock(end - start)}"

    @classmethod
    def _kept_text(cls) -> str:
        s = cls._controller()
        kept, total = s.review_frame_counts()
        return f"{kept}/{total}"

    @classmethod
    def _density_tooltip(cls) -> str:
        s = cls._controller()
        if s.source_kind in ("lidar_rig_mcap", "tersus_mcap"):
            return cls._tr(
                "capture.range_density_hint_lidar",
                "Subsamples camera frames for masking, visual-LiDAR BA, cloud colorizing, and training. "
                "LiDAR and IMU still track continuously at full rate.",
            )
        if s.source_kind == "image_folder":
            return cls._tr(
                "capture.range_density_hint_images",
                "Subsamples images used for masking, SLAM, and training.",
            )
        return cls._tr(
            "capture.range_density_hint_video",
            "Subsamples frames for masking, visual SLAM tracking, and training. "
            "Too few frames can weaken visual tracking.",
        )

    @classmethod
    def _chip_text(cls) -> str:
        s = cls._controller()
        if s.suggestion is None:
            return ""
        a, b = s.suggestion
        return f"At rest {controller_mod.fmt_clock(a, False)}–{controller_mod.fmt_clock(b, False)} · Exclude"

    @classmethod
    def _right_text(cls) -> str:
        s = cls._controller()
        if s.timeline_mode == "match":
            snap = s.snap
            kf = int(snap.get("keyframes", 0) or 0)
            loops = int(snap.get("loop_closures", 0) or 0)
            _label, val = s.fit_chip()
            vc = max(int(snap.get("video_count", 0) or 0), len(getattr(s, "video_paths", ()) or ()))
            if vc > 1:
                vi = int(snap.get("active_video_index", 0) or 0)
                return f"Video {min(vi + 1, vc)}/{vc} · KF {kf} · Loops {loops} · {val}"
            return f"KF {kf} · Loops {loops} · {val}"
        return ""

    @classmethod
    def _inset_text(cls) -> str:
        s = cls._controller()
        if s.suggestion is None:
            return ""
        a, b = s.suggestion
        return f"Excluded at-rest tail · {controller_mod.fmt_clock(a, False)}–{controller_mod.fmt_clock(b, False)}"

    @classmethod
    def _status_text(cls) -> str:
        s = cls._controller()
        if s.timeline_mode == "match":
            if str(s.snap.get("state", "")).lower() in ("draining depth", "adding depth"):
                dm = str(s.snap.get("depth_message") or "").strip()
                if dm:
                    return dm
            return str(s.snap.get("message") or "")
        if s.timeline_mode == "mask":
            if cls._controller().extraction.enabled:
                ex = s.extraction
                if ex.people_masks_only(s):
                    enabled = ex.clip_has_people_mask(s, s.active_clip_index())
                else:
                    enabled = ex.exports_masks(s)
                return lf.ui.tr("video_extractor.export_camera_masks") if enabled else ""
            if callable(getattr(s, "operator_mask_running", None)) and s.operator_mask_running():
                return mk.operator_mask_status_text(s)
            tracked = s.tracked_mask_count()
            op_frames = s.operator_mask_frame_count() if hasattr(s, "operator_mask_frame_count") else 0
            if op_frames > 0 and tracked <= 0:
                return mk.operator_mask_status_text(s)
            if tracked > 0:
                return f"Unified mask stack active ({tracked} tracked SAM 2 frames) — applied during SLAM & 3DGS export"
            return "Unified masks (lens circle + rim + paint + SAM 2) are applied during SLAM tracking and 3DGS export."
        clips = getattr(s, "clips", ()) or ()
        if len(clips) > 1:
            ci = s.active_clip_index()
            cname = clips[ci].get("display_name") or clips[ci].get("path") or ""
            return f"Video {ci + 1}/{len(clips)}: {cname}"
        return f"Source: {s.capture_path}"


@panel_class("frame_extractor_timeline")
class FrameExtractorTimelinePanel(CaptureTimelinePanel):
    @staticmethod
    def _controller():
        return controller_mod.get_extractor()

    @staticmethod
    def _existing_controller():
        return controller_mod.get_existing_extractor()
