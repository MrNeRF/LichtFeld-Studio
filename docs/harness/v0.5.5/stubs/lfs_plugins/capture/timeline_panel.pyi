from __future__ import annotations
import bisect
import time
from collections import OrderedDict
from threading import Event
from _lfs_path_io import Path
import lichtfeld as lf
from ..panels import panel_class
from ..types import Panel
from . import controller as controller_mod
from . import lanes as lanes_mod
from . import masks as mk
MODEL = 'capture_timeline'
MATCH_ASPECT = 1.0
LANE_IDS = ('film', 'film2', 'slam_loops', 'motion', 'sharp', 'mask', 'range', 'slam_fit')

def _show_well_footer(studio):
    ...

@panel_class('capture_timeline')
class CaptureTimelinePanel(Panel):

    def __init__(self):
        ...

    def on_bind_model(self, ctx):
        ...

    def on_mount(self, doc):
        ...

    def stop_transport(self, *, restore_frame: bool=False):
        ...

    def _sync_controller_timeline_closed(self, s) -> None:
        ...

    def on_visibility_changed(self, visible):
        ...

    @staticmethod
    def _clear_panorama_element(panorama):
        ...

    def on_unmount(self, doc):
        ...

    def _request_update(self):
        ...

    def on_update(self, doc):
        ...

    @staticmethod
    def _video_clip(s):
        ...

    def _video_color_detail(self, s):
        ...

    def _projection_badge(self, s):
        ...

    def bind_preview_badges(self, bind):
        ...

    def _panorama_label(self, s):
        ...

    def _can_panorama(self, s):
        ...

    def _toggle_panorama(self):
        ...

    def _sync_review_quality(self, s, *, refresh=False):
        ...

    @staticmethod
    def _can_expand(s):
        ...

    def _toggle_expanded_preview(self):
        ...

    def attach_expanded_preview(self, panel):
        ...

    def detach_expanded_preview(self, panel, *, restore_view=True):
        ...

    def _layout(self, doc, s):
        ...

    def _scrub_tile(self, s, lens, snapshot):
        ...

    def _well_image(self, s, lens: int):
        ...

    def _sync_panorama_surface(self, s, panorama):
        ...

    def _update_wells(self, doc, s):
        ...

    def _cancel_film_work(self):
        ...

    def _reset_film(self):
        ...

    def invalidate_color_caches(self, clip_path=None):
        ...

    @staticmethod
    def _color_transform(s) -> str:
        ...

    @staticmethod
    def _clip_colors(s) -> dict:
        ...

    @staticmethod
    def _clip_color(clip, transform: str, clip_colors=None) -> str:
        ...

    def _sync_film_source(self, s):
        ...

    def _film_sampling_view(self, s):
        ...

    @staticmethod
    def _film_samples(source, clips, lenses, samples, cancel, *, color_transform: str='original', clip_colors=None, out_times: dict[int, float] | None=None):
        ...

    def _ensure_film(self, s, n: int):
        ...

    @staticmethod
    def _film_slots(rows, width, height, lens):
        ...

    def _set_tex(self, doc, key_name: str, el_id: str, tensor: lf.Tensor) -> None:
        ...

    def _clear_timeline(self, doc):
        ...

    def _update_lanes(self, doc, s):
        ...

    def _update_inset(self, doc, s):
        ...

    def _update_axis(self, doc, s):
        ...

    def _update_playhead(self, doc, s):
        ...

    def _lane_time(self, event) -> tuple[float, float, float]:
        ...

    @staticmethod
    def _local_clip(s):
        ...

    @classmethod
    def _view(cls, s):
        ...

    @staticmethod
    def _adjacent_clip(s, delta):
        ...

    def _switch_clip(self, s, delta):
        ...

    def _range_handle_at(self, s, t, y, width):
        ...

    def _on_lane_hover(self, event):
        ...

    def _on_lane_out(self, _event):
        ...

    def _hide_match_hover(self):
        ...

    def _update_match_hover(self, s, event):
        ...

    def _mask_coverage(self, s) -> dict[int, list[dict]]:
        ...

    def _mask_hover_text(self, s, t: float, half_window_s: float=0.05) -> tuple[str, bool]:
        ...

    def _update_mask_hover(self, s, event):
        ...

    def _jump_mask_gap(self, direction: int) -> None:
        ...

    def _on_lane_down(self, event):
        ...

    @staticmethod
    def _brush_erase_override(event) -> bool | None:
        ...

    def update_brush_cursors(self, doc, prefix, s):
        ...

    def bind_mask_images(self, doc, prefix):
        ...

    def _well_rect(self, lens, el):
        ...

    def _well_norm(self, lens: int, event, image=None) -> tuple[float, float] | None:
        ...

    def _on_well_down(self, lens: int, event, image=None):
        ...

    def _on_well_hover(self, lens: int, event, image=None):
        ...

    def _on_move(self, event):
        ...

    def _on_up(self, _event):
        ...

    def _cancel_stale_mask_drag(self, s):
        ...

    def _finish_drag(self, s, *, commit):
        ...

    @staticmethod
    def _uses_transport(s):
        ...

    def _close_transport(self):
        ...

    def _seek_transport(self, s, seconds, *, scrubbing=False):
        ...

    @staticmethod
    def _open_clip_playback(playback, clip, width, color_transform: str):
        ...

    def _recover_transport(self, s):
        ...

    def _settled_proxy_preview(self, s):
        ...

    @staticmethod
    def _clip_playback_window(s, clip_index=None):
        ...

    @classmethod
    def _next_playable_clip_start(cls, s, start_index):
        ...

    def _advance_frame_playback(self, s, dt):
        ...

    @staticmethod
    def _mask_playback_time(s, timestamp, clip_index) -> float:
        ...

    def _poll_transport(self, s):
        ...

    def _scrub_to(self, s, seconds):
        ...

    def _finish_transport_preview(self, s):
        ...

    @staticmethod
    def _can_transport(s):
        ...

    def _step_frame(self, delta):
        ...

    def _toggle_play(self):
        ...

    @staticmethod
    def _lens_counts(s, lens: int) -> tuple[int, int]:
        ...

    @staticmethod
    def _tr(key: str, fallback: str) -> str:
        ...

    @classmethod
    def _match_badge(cls, lens: int) -> str:
        ...

    @classmethod
    def _lens_inlier_text(cls, lens: int) -> tuple[str, str, bool]:
        ...

    @staticmethod
    def _match_clock() -> str:
        ...

    @classmethod
    def _match_phase_sub(cls) -> str:
        ...

    @staticmethod
    def _loops_summary() -> tuple[int, str]:
        ...

    @staticmethod
    def _speed_summary() -> tuple[str, str]:
        ...

    @classmethod
    def _fit_title(cls) -> str:
        ...

    @classmethod
    def _fit_summary(cls) -> tuple[str, str, int]:
        ...

    @staticmethod
    def _fit_scale_label() -> str:
        ...

    @classmethod
    def _fit_thresh_label(cls) -> str:
        ...

    def _set_mask_lane_detail(self, value: str) -> None:
        ...

    def _set_mask_gaps(self, gaps: list[float]) -> None:
        ...

    def _mask_gap_text(self) -> str:
        ...

    @staticmethod
    def _sharp_detail(s) -> str:
        ...

    @staticmethod
    def _range_detail(s) -> str:
        ...

    @staticmethod
    def _motion_detail(s) -> str:
        ...

    @staticmethod
    def _film_size(s, lens: int) -> str:
        ...

    @staticmethod
    def _lens_label(lens: int) -> str:
        ...

    @staticmethod
    def _lens_foot(lens: int) -> str:
        ...

    @classmethod
    def _legend_left(cls) -> str:
        ...

    @classmethod
    def _legend_right(cls) -> str:
        ...

    @staticmethod
    def _slam_state() -> str:
        ...

    def _time_text(self) -> str:
        ...

    @staticmethod
    def _kept_text() -> str:
        ...

    @classmethod
    def _density_tooltip(cls) -> str:
        ...

    @staticmethod
    def _chip_text() -> str:
        ...

    @staticmethod
    def _right_text() -> str:
        ...

    @staticmethod
    def _inset_text() -> str:
        ...

    @staticmethod
    def _status_text() -> str:
        ...
