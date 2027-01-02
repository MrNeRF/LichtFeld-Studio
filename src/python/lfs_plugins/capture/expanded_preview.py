# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport surface for the active Capture preview."""

import lichtfeld as lf

from ..panels import panel_class
from ..rml_keys import KI_ESCAPE
from ..types import Panel
from . import controller as controller_mod
from . import masks as mk

MODEL = "capture_preview"


@panel_class("capture_preview")
class CaptureExpandedPreview(Panel):
    @staticmethod
    def _controller():
        return controller_mod.get()

    @staticmethod
    def _existing_controller():
        return controller_mod.get_existing()

    def __init__(self):
        self._doc = None
        self._handle = None
        self._timeline = None
        self._frame_key = None
        self._cursor_key = None
        self._urls = ("", "")

    def on_bind_model(self, ctx):
        model = ctx.create_data_model(MODEL)
        if model is None:
            return
        mk.bind_mask_tools(model, self._controller)
        model.bind_func("panel_label", lambda: lf.ui.tr("capture.expanded_preview"))
        model.bind_func("close_label", lambda: lf.ui.tr("common.close"))
        model.bind_func("panoramic", lambda: bool(self._timeline and self._timeline._panorama_active))
        model.bind_func("can_panorama", lambda: bool(self._timeline and self._timeline._can_panorama(self._controller())))
        model.bind_func("second_lens", lambda: self._controller().lens_count > 1)
        model.bind_func("can_transport", lambda: bool(self._timeline and self._timeline._can_transport(self._controller())))
        timeline = lf.ui.get_panel_object(self._controller().timeline_panel_id)
        if timeline is not None:
            timeline.bind_preview_badges(model.bind_func)
        model.bind_func("back_label", lambda: lf.ui.tr("video_extractor.step_backward"))
        model.bind_func("forward_label", lambda: lf.ui.tr("video_extractor.step_forward"))
        model.bind_func("play_label", self._play_label)
        model.bind_func("play_icon", self._play_icon)
        model.bind_func("frame_time", lambda: self._timeline._time_text() if self._timeline else "")
        model.bind_func("panorama_label", lambda: self._timeline._panorama_label(self._controller()) if self._timeline else "")
        for name, callback in (
            ("close", self._close),
            ("back", lambda: self._timeline._step_frame(-1) if self._timeline else None),
            ("forward", lambda: self._timeline._step_frame(1) if self._timeline else None),
            ("play", lambda: self._timeline._toggle_play() if self._timeline else None),
            ("panorama", lambda: self._timeline._toggle_panorama() if self._timeline else None),
        ):
            model.bind_event(name, lambda *_event, callback=callback: callback())
        self._handle = model.get_handle()
        self._controller().preview_handle = self._handle

    def _play_label(self):
        return lf.ui.tr("slam.pause_preview" if self._timeline and self._timeline._playing else "slam.resume_preview")

    def _play_icon(self):
        return "../icon/sequencer/pause.png" if self._timeline and self._timeline._playing else "../icon/sequencer/play.png"

    def on_mount(self, doc):
        self._doc = doc
        self._timeline = lf.ui.get_panel_object(self._controller().timeline_panel_id)
        if self._timeline is None:
            lf.ui.set_panel_enabled(self._controller().preview_panel_id, False)
            return
        doc.add_event_listener("keydown", self._key_down)
        doc.add_event_listener("keyup", lambda e: self._controller().on_rml_keyup(e))
        self._timeline.bind_mask_images(doc, "capture-expanded-lens-")
        doc.add_event_listener("mousemove", self._timeline._on_move)
        doc.add_event_listener("mouseup", self._timeline._on_up)
        panorama = self.panorama()
        if panorama is not None and self._handle is not None:
            panorama.add_event_listener("change", lambda _e: self._handle.request_update())
        s = self._controller()
        s.preview_handle = self._handle
        if lf.ui.is_panel_enabled(self._controller().preview_panel_id):
            self.on_visibility_changed(True)

    def _key_down(self, event):
        if int(event.get_parameter("key_identifier", "0")) == KI_ESCAPE:
            event.stop_propagation()
            self._close()
        else:
            self._controller().on_rml_key(event)

    @classmethod
    def _close(cls):
        lf.ui.set_panel_enabled(cls._controller().preview_panel_id, False)

    def panorama(self):
        return self._doc.get_element_by_id("capture-expanded-panorama")

    def sync(self):
        timeline = self._timeline
        if not timeline or self._handle is None or self._doc is None:
            return
        s = self._controller()
        timeline.update_brush_cursors(self._doc, "capture-expanded-lens-", s)
        cursor_key = (
            (s.brush_cursor, s.effective_brush_erase())
            if s.timeline_mode == "mask" and s.displayed[0] == s.frame and s.brush_cursor is not None
            else None
        )
        cursor_changed = cursor_key != self._cursor_key
        self._cursor_key = cursor_key
        urls = tuple(timeline._well_src)
        clip = s._mask_clip(s.frame)
        seed = s.sam_seeds.get(clip)
        key = (tuple(timeline._well_key), urls, timeline._panorama_active, timeline._playing,
               s.source, s.frame, s.loading, s.lens_count, s.stage, s.mask_tool,
               s.paint_scope, s.brush_px, s.mask_alpha, s.mask_show, s.slam_phase,
               tuple(s.mask_presets.items()), s.sam.phase, s.sam.busy, s.sam.error,
               getattr(s.sam, "status_rev", 0),
               seed, s._active_range_job, s.sam_enabled_for(s.frame),
               s.has_sam_edit(), s.can_track_mask_range(), s.has_mask_box(),
               s.can_find_people(), s.can_track_people_range(),
               s.has_any_mask(), s.has_frame_mask(),
               s.mask_frame_is_kept(s.frame),
               len(s.sam_points.get(seed, ())) if seed is not None else 0,
               s.sam_boxes.get(seed) if seed is not None else None,
               tuple(sorted(s.mask_range_status.items())),
               s.tracked_mask_count(), s._people_ui_key(),
               s._operator_mask_ui_key() if hasattr(s, "_operator_mask_ui_key") else ())
        if key == self._frame_key:
            if cursor_changed:
                self._handle.request_update()
            return
        self._frame_key = key
        for lens, (old, new) in enumerate(zip(self._urls, urls)):
            if new == old:
                continue
            image = self._doc.get_element_by_id(f"capture-expanded-lens-{lens}")
            if image is not None:
                if new:
                    image.set_property("decorator", f"image({new} contain center)")
                else:
                    image.remove_property("decorator")
        self._urls = urls
        self._handle.dirty_all()
        self._handle.request_update()

    def on_visibility_changed(self, visible):
        if self._doc is None or self._timeline is None:
            return
        if visible:
            if not self._timeline._can_expand(self._controller()):
                self._close()
                return
            button = self._doc.get_element_by_id("capture-expanded-close")
            if button is not None:
                button.focus()
            self._timeline.attach_expanded_preview(self)
            self.sync()
        else:
            s = self._existing_controller()
            if s is not None:
                self._timeline._finish_drag(s, commit=False)
            self._timeline.detach_expanded_preview(self)
            self.release_surfaces()

    def release_surfaces(self):
        if self._doc is None:
            return
        panorama = self.panorama()
        if panorama is not None and hasattr(panorama, "clear_capture_panorama"):
            panorama.clear_capture_panorama()
        for lens in range(2):
            image = self._doc.get_element_by_id(f"capture-expanded-lens-{lens}")
            if image is not None:
                image.remove_property("decorator")
        self._urls = ("", "")
        self._frame_key = None
        self._cursor_key = None

    def on_unmount(self, doc):
        self.release_surfaces()
        s = self._existing_controller()
        if s is not None and getattr(s, "preview_handle", None) is self._handle:
            s.preview_handle = None
        if self._timeline is not None:
            self._timeline.detach_expanded_preview(self)
        doc.remove_data_model(MODEL)
        self._timeline = self._doc = self._handle = self._frame_key = None
        self._urls = ("", "")


@panel_class("frame_extractor_preview")
class FrameExtractorExpandedPreview(CaptureExpandedPreview):
    @staticmethod
    def _controller():
        return controller_mod.get_extractor()

    @staticmethod
    def _existing_controller():
        return controller_mod.get_existing_extractor()
