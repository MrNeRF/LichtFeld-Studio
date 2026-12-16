# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport surface for the active Capture preview."""

import lichtfeld as lf

from ..panels import panel_class
from ..rml_keys import KI_ESCAPE
from ..types import Panel
from . import controller as controller_mod
from . import masks as mk
from .timeline_panel import CaptureTimelinePanel

MODEL = "capture_preview"


@panel_class("capture_preview")
class CaptureExpandedPreview(Panel):
    def __init__(self):
        self._doc = None
        self._handle = None
        self._timeline = None
        self._frame_key = None
        self._cursor_key = None

    def on_bind_model(self, ctx):
        model = ctx.create_data_model(MODEL)
        if model is None:
            return
        mk.bind_mask_tools(model, controller_mod.get)
        model.bind_func("panel_label", lambda: lf.ui.tr("capture.expanded_preview"))
        model.bind_func("close_label", lambda: lf.ui.tr("common.close"))
        model.bind_func("panoramic", lambda: bool(self._timeline and self._timeline._panorama_active))
        model.bind_func("can_panorama", lambda: bool(self._timeline and self._timeline._can_panorama(controller_mod.get())))
        model.bind_func("second_lens", lambda: controller_mod.get().lens_count > 1 or self._virtual_lenses())
        model.bind_func("show_virtual_lenses", lambda: bool(
            self._timeline and self._timeline._has_virtual_lenses(controller_mod.get())))
        model.bind_func("can_virtual_lenses", lambda: bool(
            self._timeline and self._timeline._can_virtual_lenses(controller_mod.get())))
        model.bind_func("virtual_lenses", self._virtual_lenses)
        model.bind_func("can_transport", lambda: bool(self._timeline and self._timeline._can_transport(controller_mod.get())))
        timeline = lf.ui.get_panel_object("lfs.capture_timeline")
        if timeline is not None:
            timeline.bind_preview_badges(model.bind_func)
        model.bind_func("back_label", lambda: lf.ui.tr("video_extractor.step_backward"))
        model.bind_func("forward_label", lambda: lf.ui.tr("video_extractor.step_forward"))
        model.bind_func("play_label", self._play_label)
        model.bind_func("play_icon", self._play_icon)
        model.bind_func("frame_time", lambda: self._timeline._time_text() if self._timeline else "")
        model.bind_func("virtual_lenses_label", lambda: lf.ui.tr("capture.virtual_lenses"))
        model.bind_func("panorama_label", lambda: self._timeline._panorama_label(controller_mod.get()) if self._timeline else "")
        for name, callback in (
            ("close", self._close),
            ("back", lambda: self._timeline._step_frame(-1) if self._timeline else None),
            ("forward", lambda: self._timeline._step_frame(1) if self._timeline else None),
            ("play", lambda: self._timeline._toggle_play() if self._timeline else None),
            ("panorama", lambda: self._timeline._toggle_panorama() if self._timeline else None),
            ("virtual_lenses", lambda: self._timeline._toggle_virtual_lenses() if self._timeline else None),
        ):
            model.bind_event(name, lambda *_event, callback=callback: callback())
        self._handle = model.get_handle()

    def _virtual_lenses(self):
        return bool(self._timeline and self._timeline.virtual_lenses_active(controller_mod.get()))

    def _play_label(self):
        return lf.ui.tr("slam.pause_preview" if self._timeline and self._timeline._playing else "slam.resume_preview")

    def _play_icon(self):
        return "../icon/sequencer/pause.png" if self._timeline and self._timeline._playing else "../icon/sequencer/play.png"

    def on_mount(self, doc):
        self._doc = doc
        self._timeline = lf.ui.get_panel_object("lfs.capture_timeline")
        if self._timeline is None:
            lf.ui.set_panel_enabled("lfs.capture_preview", False)
            return
        doc.add_event_listener("keydown", self._key_down)
        self._timeline.bind_mask_images(doc, "capture-expanded-lens-")
        doc.add_event_listener("mousemove", self._timeline._on_move)
        doc.add_event_listener("mouseup", self._timeline._on_up)
        panorama = self.panorama()
        if panorama is not None and self._handle is not None:
            panorama.add_event_listener("change", lambda _e: self._handle.request_update())
        if lf.ui.is_panel_enabled("lfs.capture_preview"):
            self.on_visibility_changed(True)

    def _key_down(self, event):
        if int(event.get_parameter("key_identifier", "0")) == KI_ESCAPE:
            event.stop_propagation()
            self._close()
        else:
            controller_mod.get().on_rml_key(event)

    @staticmethod
    def _close():
        lf.ui.set_panel_enabled("lfs.capture_preview", False)

    def panorama(self):
        return self._doc.get_element_by_id("capture-expanded-panorama")

    def sync(self):
        timeline = self._timeline
        if not timeline or self._handle is None or self._doc is None:
            return
        s = controller_mod.get()
        timeline.update_brush_cursors(self._doc, "capture-expanded-lens-", s)
        cursor_key = s.brush_cursor if s.timeline_mode == "mask" and s.displayed[0] == s.frame else None
        cursor_changed = cursor_key != self._cursor_key
        self._cursor_key = cursor_key
        urls = tuple(timeline._well_src)
        virtual = timeline.virtual_lenses_active(s)
        key = (tuple(timeline._well_key), urls, timeline._panorama_active, virtual, timeline._playing,
               s.source, s.frame, s.loading, s.lens_count, s.stage, s.mask_tool,
               s.paint_scope, s.brush_px, s.mask_alpha, s.mask_show, s.slam_phase,
               tuple(s.mask_presets.items()), s.sam.phase, s.sam.busy, s.sam.error,
               s.sam_seeds.get(s._mask_clip(s.frame)), s._active_range_job, s.sam_enabled_for(s.frame),
               s.mask_range_status.get("progress"), s.tracked_mask_count(), s._people_ui_key())
        if key == self._frame_key:
            if cursor_changed:
                self._handle.request_update()
            return
        self._frame_key = key
        for lens, url in enumerate(urls):
            timeline.apply_well_surface(self._doc, f"capture-expanded-lens-{lens}",
                                        "" if virtual else url, urls[0] if virtual else "")
        self._handle.dirty_all()
        self._handle.request_update()

    def on_visibility_changed(self, visible):
        if self._doc is None or self._timeline is None:
            return
        if visible:
            if not self._timeline._can_expand(controller_mod.get()):
                self._close()
                return
            button = self._doc.get_element_by_id("capture-expanded-close")
            if button is not None:
                button.focus()
            self._timeline.attach_expanded_preview(self)
            self.sync()
        else:
            self._timeline._finish_drag(controller_mod.get(), commit=False)
            self._timeline.detach_expanded_preview(self)
            self.release_surfaces()

    def release_surfaces(self):
        if self._doc is None:
            return
        panorama = self.panorama()
        if panorama is not None and hasattr(panorama, "clear_capture_panorama"):
            panorama.clear_capture_panorama()
        for lens in range(2):
            CaptureTimelinePanel.apply_well_surface(self._doc, f"capture-expanded-lens-{lens}", "", "")
        self._frame_key = None
        self._cursor_key = None

    def on_unmount(self, doc):
        self.release_surfaces()
        if self._timeline is not None:
            self._timeline.detach_expanded_preview(self)
        doc.remove_data_model(MODEL)
        self._timeline = self._doc = self._handle = self._frame_key = None
