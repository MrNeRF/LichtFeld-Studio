# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

import importlib
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest


@pytest.fixture
def capture_timeline():
    package = ModuleType("_capture_gesture_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    modules = {
        package.__name__: package,
        f"{package.__name__}.panels": SimpleNamespace(panel_class=lambda _: lambda cls: cls),
        f"{package.__name__}.types": SimpleNamespace(Panel=object),
        "lichtfeld": SimpleNamespace(ui=SimpleNamespace(request_redraw=lambda: None)),
    }
    with patch.dict(sys.modules, modules):
        return importlib.import_module(f"{package.__name__}.capture.timeline_panel")


@pytest.mark.parametrize("gesture", ["box", "brush"])
def test_mask_gesture_does_not_follow_the_playhead(gesture, capture_timeline):
    module = capture_timeline

    studio = SimpleNamespace(
        source=object(), loading=False, frame=1, displayed=(1, "frame", None), stage=3,
        timeline_mode="mask", slam_phase="ready", mask_tool="paint" if gesture == "brush" else "box",
        wells_rev=0, brush_start=Mock(), brush_to=Mock(), brush_end=Mock(), mask_box=Mock(),
        touch=Mock(), mask_edit_locked=lambda: False, mask_frame_is_kept=lambda _: True,
    )
    module.controller_mod.get = lambda: studio
    panel = module.CaptureTimelinePanel()
    panel._well_norm = Mock(return_value=(0.2, 0.3))
    panel._on_well_down(0, Mock(get_parameter=Mock(return_value="0")))
    panel._well_norm.return_value = (0.5, 0.6)
    panel._on_move(None)
    studio.brush_to.reset_mock()
    studio.frame = 2
    studio.displayed = (2, "next", None)
    panel._on_move(None)
    panel._on_up(None)

    assert panel._drag is None
    studio.mask_box.assert_not_called()
    studio.brush_to.assert_not_called()
    if gesture == "brush":
        studio.brush_end.assert_called_once_with()


@pytest.mark.parametrize(("switch_source", "stage"), [
    (True, 2),
    (False, 3),
    (False, 2),
])
def test_capture_scrub_handles_result_after_navigation(switch_source, stage):
    package = ModuleType("_capture_scrub_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    fake_lf = SimpleNamespace(ui=SimpleNamespace(request_redraw=lambda: None))
    with patch.dict(sys.modules, {package.__name__: package, "lichtfeld": fake_lf}):
        module = importlib.import_module(f"{package.__name__}.capture.controller")

    studio = module.CaptureController.__new__(module.CaptureController)
    studio.extraction = SimpleNamespace(future=None)
    studio._frame_lock = threading.Lock()
    studio._scrub_pool = Mock()
    studio._frame_worker_busy = False
    studio._ready_frame = None
    studio.loading = False
    studio.frame_count = 3
    studio.frame = 1
    studio.frame_preview_failed = False
    studio.stage = stage
    studio._update_coverage = Mock()
    studio.wells_rev = 0
    studio.frame_preview_revision = 0
    studio.displayed = (-1, None, None)

    def finish_old_decode(*_args):
        if switch_source:
            studio.source = second
        else:
            studio.frame = 2
        return "old"

    first = SimpleNamespace(lens_count=1, read_preview=Mock(side_effect=finish_old_decode))
    second = SimpleNamespace(lens_count=1, read_preview=Mock(return_value="current"))
    studio.source = first
    studio.request_frame_decode(1)
    studio._drain_frame_decode()

    assert not studio._poll_frame_decode()
    assert studio.displayed == (-1, None, None)
    assert studio.wells_rev == 0

    if not switch_source:
        first.read_preview.side_effect = None
        first.read_preview.return_value = "current"
    studio.request_frame_decode(studio.frame)
    studio._drain_frame_decode()

    assert studio._poll_frame_decode()
    assert studio.displayed == (studio.frame, "current", None)
    assert studio.wells_rev == 1

    if stage == 3:
        studio.frame = 0
        studio.source.read_preview.side_effect = RuntimeError("decoder failed")
        studio.request_frame_decode(0)
        studio._drain_frame_decode()
        assert studio._poll_frame_decode()
        assert studio.frame_preview_failed
        assert studio.displayed[0] != studio.frame

        studio.source.read_preview.side_effect = None
        studio.touch = Mock()
        studio.source.nearest_frame = lambda *_: 0
        studio.duration = 1.0
        studio.timeline_mode = "range"
        studio.seek(0.0)
        studio._drain_frame_decode()
        assert studio._poll_frame_decode()
        assert not studio.frame_preview_failed
        assert studio.displayed == (0, "current", None)

        studio.frame = 1
        studio.source.lens_count = 2
        studio.source.read_preview.side_effect = ["left", None]
        studio.request_frame_decode(1)
        studio._drain_frame_decode()
        assert studio._poll_frame_decode()
        assert studio.frame_preview_failed
        assert studio.displayed == (0, "current", None)


@pytest.mark.parametrize(
    ("lens_count", "scale", "dock_width", "expected_width"),
    [
        (2, 1.0, 1350, 248),
        (2, 1.5, 1150, 247),
        (2, 2.0, 1150, 249),
        (1, 1.0, 1150, 296),
        (1, 1.5, 500, 175),
        (1, 2.0, 350, 119),
    ],
)
def test_capture_match_layout_scales_the_lane_budget(capture_timeline, lens_count, scale, dock_width, expected_width):
    capture_timeline.lf.ui.get_ui_scale = lambda: scale
    panel = capture_timeline.CaptureTimelinePanel()
    dock = SimpleNamespace(absolute_width=1600, absolute_height=420, set_class=Mock())
    media = Mock()
    doc = SimpleNamespace(get_element_by_id={"cs-dock": dock, "cs-media": media}.get)
    studio = SimpleNamespace(lens_count=lens_count, timeline_mode="match", displayed=(0, None, None))

    panel._layout(doc, studio)
    media.reset_mock()
    dock.absolute_width = dock_width
    panel._layout(doc, studio)

    media.set_property.assert_called_once_with("width", f"{expected_width}px")
    media.animate.assert_called_once_with("width", f"{expected_width}px", 0.0, start_value=f"{expected_width}px")


def test_capture_single_mask_preview_maps_pointer_once(capture_timeline):
    panel = capture_timeline.CaptureTimelinePanel()
    image = SimpleNamespace(absolute_left=20, absolute_top=40, absolute_width=300, absolute_height=200)
    panel._doc = SimpleNamespace(get_element_by_id={"cs-img-0": image}.get)
    panel._well_aspect = [2.0, 1.0]
    capture_timeline.controller_mod.get = lambda: SimpleNamespace(
        timeline_mode="mask", displayed=(0, None, None), frame=0,
    )
    hit = Mock(get_parameter={"mouse_x": "245", "mouse_y": "140"}.get)
    label = Mock(get_parameter={"mouse_x": "245", "mouse_y": "55"}.get)

    assert panel._well_norm(0, hit) == (0.75, 0.5)
    assert panel._well_norm(0, label) is None


@pytest.mark.parametrize(
    ("first_shape", "h", "w", "expected_shape"),
    [
        ((120, 160), 480, 640, (480, 640)),
        ((360, 640), 640, 360, (640, 360)),
        ((480, 640), 360, 640, (360, 640)),
        ((480, 640), 240, 320, (480, 640)),
    ],
)
def test_capture_static_brush_preserves_strokes_when_preview_changes(lf, first_shape, h, w, expected_shape):
    from lfs_plugins.capture.controller import CaptureController

    studio = CaptureController.__new__(CaptureController)
    studio.lens_count = 1
    studio.clips = []
    studio.brush_px = 16.0
    studio.static_paint = [None, None]
    studio.paint_scope, studio.mask_tool, studio.mask_presets = "static", "paint", {"circle": False}
    studio.frame = 0
    studio.displayed = (0, lf.Tensor.zeros([*first_shape, 3], device="cpu", dtype="uint8"), None)
    studio._stamp(0, (0.25, 0.5), (0.25, 0.5))

    studio.displayed = (1, lf.Tensor.zeros([h, w, 3], device="cpu", dtype="uint8"), None)
    studio._stamp(0, (0.75, 0.5), (0.75, 0.5))
    result = studio.static_paint[0].numpy()
    assert result.shape == expected_shape
    h, w = result.shape
    assert result[h // 2, w // 4] and result[h // 2, 3 * w // 4]
    # The new stroke is round in the new preview, even when the aspect changes.
    x = 3 * w // 4
    y = h // 2
    assert (result[y, x:].astype(bool).sum() == result[y:, x].astype(bool).sum())

    studio.mask_tool = "erase"
    studio._stamp(0, (0.75, 0.5), (0.75, 0.5))
    result = studio.static_paint[0].numpy()
    assert result[y, w // 4] and not result[y, x]


def test_capture_box_undo_recomputes_mask_after_points_change(lf):
    from lfs_plugins.capture.controller import CaptureController

    ctrl = CaptureController()
    key = (0, 0)
    old_points = [(0.2, 0.3, True)]
    ctrl.sam_boxes[key] = (0.1, 0.1, 0.8, 0.8)
    ctrl.sam_points[key] = [*old_points, (0.5, 0.5, True)]
    ctrl.sam_seeds[0] = key
    ctrl.sam_single[key] = object()
    ctrl._submit_sam_preview = Mock()

    ctrl._restore_mask_box(key, (None, object(), key, tuple(old_points)))

    assert key not in ctrl.sam_boxes and key not in ctrl.sam_single
    assert len(ctrl.sam_points[key]) == 2 and ctrl.sam_seeds[0] == key
    ctrl._submit_sam_preview.assert_called_once_with(*key)


def test_capture_brush_ends_stroke_before_editing_a_different_frame(lf):
    from lfs_plugins.capture.controller import CaptureController

    studio = CaptureController()
    studio.frame_count, studio.frame_times = 2, [0.0, 1.0]
    studio.paint_scope = "frame"
    studio.mask_tool = "paint"
    studio.mask_presets["circle"] = False
    studio._record_mask_edit = Mock()
    studio._update_coverage = Mock()
    image = lf.Tensor.zeros([80, 120, 3], device="cpu", dtype="uint8")
    studio.frame = 0
    studio.displayed = (0, image, None)
    studio.brush_start(0, 0.25, 0.5)

    studio.frame = 1
    studio.displayed = (1, image, None)
    studio.brush_to(0, 0.75, 0.5)

    assert set(studio.frame_add) == {(0, 0)}
    assert studio._stroke is None
    studio._record_mask_edit.assert_called_once()


def test_capture_terminal_slam_leaves_global_undo_unblocked(lf, monkeypatch):
    from lfs_plugins.capture.controller import CaptureController

    studio = CaptureController()
    push = Mock()
    monkeypatch.setattr(lf.undo, "push", push)
    apply = Mock()
    studio._record_mask_edit("capture.mask_brush", apply, "before", "after")
    undo = push.call_args.args[1]

    studio.slam_phase = "running"
    with pytest.raises(RuntimeError):
        undo()
    studio.slam_phase = "done"
    undo()
    apply.assert_not_called()


def test_capture_global_mask_summary_includes_masks_on_inactive_clips(lf):
    from lfs_plugins.capture.controller import CaptureController

    studio = CaptureController()
    studio.clips = [{}, {}]
    studio.source = SimpleNamespace(clip_index_for_frame=lambda frame: int(frame > 0))
    studio.sam_clip_enabled[1] = True
    studio.sam_single[(0, 1)] = object()

    assert studio.mask_summary() == "None"
    assert studio.mask_summary(all_clips=True) == "SAM 2"
    studio.sam_clip_enabled[1] = False
    assert studio.mask_summary(all_clips=True) == "None"


def test_capture_eraser_on_empty_clip_does_not_create_mask_edit(lf):
    from lfs_plugins.capture.controller import CaptureController

    studio = CaptureController()
    studio.frame_count, studio.frame_times = 1, [0.0]
    studio.clips = [{}, {}]
    studio.source = SimpleNamespace(clip_index_for_frame=lambda _frame: 0)
    studio.paint_scope = "static"
    studio.mask_tool = "erase"
    studio._record_mask_edit = Mock()

    studio.brush_start(0, 0.25, 0.5)
    studio.brush_to(0, 0.75, 0.5)
    studio.brush_end()

    assert studio.clip_paint == {}
    studio._record_mask_edit.assert_not_called()


@pytest.mark.parametrize("phase", ["done", "stopped", "error"])
def test_mask_frame_playback_continues_to_next_kept_clip(capture_timeline, phase):
    panel = capture_timeline.CaptureTimelinePanel()
    spans = [(0, 2), None, (2, 3)]
    studio = SimpleNamespace(
        source=object(), source_kind="video", loading=False, timeline_mode="mask",
        stage=3, slam_phase=phase, frame_count=3, frame_times=[0.0, 1.0, 4.0],
        range_out=4.0, playhead=0.9,
        clips=[{"start_time": 0.0}, {"start_time": 2.0}, {"start_time": 4.0}],
    )
    studio.active_clip_index = lambda: 0 if studio.playhead < 4.0 else 2
    studio.mask_review_span = lambda i=None: spans[studio.active_clip_index() if i is None else i]
    studio.seek = Mock(side_effect=lambda time: setattr(studio, "playhead", time))
    assert not panel._uses_transport(studio)
    panel._playing = True
    panel._advance_frame_playback(studio, 0.1)
    studio.seek.assert_called_once_with(4.0)
    assert panel._playing

    panel._advance_frame_playback(studio, 0.1)
    assert studio.playhead == 4.0
    assert not panel._playing


def test_empty_mask_view_preserves_completed_filmstrip_cache(capture_timeline):
    panel = capture_timeline.CaptureTimelinePanel()
    studio = SimpleNamespace(
        source=object(), loading=False, timeline_mode="mask", stage=3, frame_count=10,
        mask_review_span=lambda: None,
    )
    capture_timeline.controller_mod.get = lambda: studio
    panel._film_source = studio.source
    panel._film_cache["range"] = ("tiles", 8)
    panel._layout = panel._update_wells = panel.update_brush_cursors = Mock()
    panel._sync_review_quality = Mock()
    doc = SimpleNamespace(get_element_by_id=lambda _: None)

    assert not panel.on_update(doc)
    assert panel._film_cache["range"] == ("tiles", 8)


def test_capture_timeline_skips_unchanged_playhead_and_inset(capture_timeline):
    panel = capture_timeline.CaptureTimelinePanel()
    panel._renderer = Mock()
    panel._handle = Mock()
    playhead = Mock()
    inset = Mock(get_property=Mock(return_value="none"))
    doc = SimpleNamespace(get_element_by_id={
        "cs-playhead": playhead,
        "cs-texcol": SimpleNamespace(absolute_width=200),
        "cs-inset": inset,
        "cs-inset-tex": SimpleNamespace(absolute_width=0, absolute_height=0),
    }.get)
    studio = SimpleNamespace(
        source=object(), loading=False, timeline_mode="mask", stage=3, frame_count=10, duration=10.0, playhead=0.0, suggestion_accepted=False, clips=[],
        brush_cursor=None, displayed=(0, None, None), frame=0,
        frame_times=list(range(11)), mask_review_span=lambda: (0, 11),
    )
    capture_timeline.controller_mod.get = lambda: studio

    assert not panel.on_update(doc)
    assert not panel.on_update(doc)
    playhead.set_property.assert_called_once_with("left", "0.0px")
    inset.set_property.assert_not_called()

    studio.playhead = 5.0
    assert not panel.on_update(doc)
    playhead.set_property.assert_called_with("left", "100.0px")
    assert playhead.set_property.call_count == 2

    assert not panel._handle.request_update.called
    studio.timeline_mode, studio.stage = "range", 2
    studio.suggestion_accepted, studio.suggestion = True, (1.0, 3.0)
    assert not panel.on_update(doc)
    inset.set_property.assert_called_once_with("display", "block")
    panel._handle.request_update.assert_called_once_with()


def test_capture_range_out_can_be_dragged_from_each_clip_edge(capture_timeline):
    lf = pytest.importorskip("lichtfeld")
    panel = capture_timeline.CaptureTimelinePanel()
    timeline = SimpleNamespace(absolute_left=100, absolute_width=200)
    range_row = SimpleNamespace(absolute_top=25, absolute_height=10)
    panel._doc = SimpleNamespace(get_element_by_id={"cs-hit": timeline, "cs-tex-range": range_row}.get)
    module = capture_timeline.controller_mod
    studio = module.CaptureController.__new__(module.CaptureController)
    studio.extraction = SimpleNamespace(future=None)
    studio.loading, studio.stage, studio.timeline_mode = False, 2, "range"
    studio.source_kind, studio.input_color, studio.metadata = "video", "auto", {}
    studio.clip_input_colors = {}
    studio.frame_count, studio.duration = 6, 6.0
    studio.frame_times = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    studio.clips = [{"start_frame": 0, "frame_count": 3}, {"start_frame": 3, "frame_count": 3}]
    studio.active_clip_index = lambda: 0
    studio.source = SimpleNamespace(nearest_frame=lambda lens, time: round(time))
    studio.range_in, studio.range_out, studio.range_rev = 0.0, 6.0, 0
    studio.lanes_rev = 0
    studio.capture_range = lf.capture.CaptureRange()
    studio.capture_range.reset(6.0)
    studio._clip_trims = {}
    studio.excluded = []
    studio._excluded_clips = set()
    studio._manual_exclusions = None
    studio._range_selection = None
    studio._range_draft = {}
    studio._range_draft_context = None
    studio._range_editor_error = ""
    module.lf.capture = lf.capture
    studio.touch = Mock()
    module.get = lambda: studio

    def event(x):
        return SimpleNamespace(get_parameter=lambda name, default: str(x if name == "mouse_x" else 30))

    def indices():
        return studio.capture_range.select_frame_indices(studio.frame_times)

    panel._on_lane_down(event(299))
    assert panel._drag == ("out",)
    panel._on_move(event(200))
    panel._on_up(None)
    assert indices() == [0, 1, 3, 4, 5]

    studio.active_clip_index = lambda: 1
    panel._on_lane_down(event(299))
    assert panel._drag == ("out",)
    panel._on_move(event(200))
    panel._on_up(None)
    assert indices() == [0, 1, 3, 4]

    studio.exclude_span(3.75, 4.25)
    assert indices() == [0, 1, 3]
    studio.toggle_clip_exclusion(1)
    assert indices() == [0, 1]
    studio.toggle_clip_exclusion(1)
    assert indices() == [0, 1, 3]

    studio.set_clip_edge("out", 3.0)
    studio.set_clip_edge("out", 5.0)
    assert indices() == [0, 1, 3, 5]
    studio.set_clip_edge("in", 5.0)
    studio.set_clip_edge("in", 3.0)
    assert indices() == [0, 1, 3, 5]

    studio.toggle_clip_exclusion(1)
    studio.exclude_span(4.75, 5.25)
    assert indices() == [0, 1]
    studio.toggle_clip_exclusion(1)
    assert indices() == [0, 1, 3]


@pytest.mark.parametrize("extracting", [False, True])
def test_capture_multiple_intervals_cut_restore_resize_and_cancel(capture_timeline, monkeypatch, extracting):
    lf = pytest.importorskip("lichtfeld")
    module = capture_timeline.controller_mod
    module.lf.capture = lf.capture
    monkeypatch.setattr(module.lf.ui, "tr", lambda key: key, raising=False)
    studio = module.CaptureController.__new__(module.CaptureController)
    studio.extraction = SimpleNamespace(future=None)
    studio.loading, studio.stage, studio.timeline_mode = False, 2, "range"
    studio.source_kind, studio.input_color, studio.metadata = "video", "auto", {}
    studio.clip_input_colors = {}
    studio.frame_count, studio.duration = 20, 20.0
    studio.frame_times = [float(i) for i in range(20)]
    studio.clips = [{"start_frame": i * 10, "frame_count": 10} for i in range(2)]
    studio.active_clip_index = lambda: 0
    studio.source = SimpleNamespace(nearest_frame=lambda lens, time: round(time))
    studio.range_in, studio.range_out, studio.range_rev = 0.0, 20.0, 0
    studio.lanes_rev = 0
    studio.capture_range = lf.capture.CaptureRange()
    studio.capture_range.reset(20.0)
    studio._clip_trims = {}
    studio._excluded_clips = set()
    studio._manual_exclusions = None
    studio._range_selection = None
    studio._range_draft = {}
    studio._range_draft_context = None
    studio._range_editor_error = ""
    studio.excluded = []
    studio.touch = Mock()
    if extracting:
        monkeypatch.setattr(module, "get_extractor", lambda: studio)
        panel = capture_timeline.FrameExtractorTimelinePanel()
    else:
        monkeypatch.setattr(module, "get", lambda: studio)
        panel = capture_timeline.CaptureTimelinePanel()
    timeline = SimpleNamespace(absolute_left=100, absolute_width=360)
    range_row = SimpleNamespace(absolute_top=25, absolute_height=10)
    panel._doc = SimpleNamespace(get_element_by_id={"cs-hit": timeline, "cs-tex-range": range_row}.get)

    def event(frame):
        x = 100 + (frame % 10) * 40
        return SimpleNamespace(get_parameter=lambda name, default: str({"mouse_x": x, "mouse_y": 30, "button": 0}.get(name, default)))

    def draw(mode, first, last, commit=True):
        panel._toggle_interval_tool(mode)
        panel._on_lane_down(event(first))
        panel._on_move(event(last))
        assert panel._interval_preview(studio) is not None
        if commit:
            panel._on_up(event(last))
        else:
            panel._finish_drag(studio, commit=False)

    # Existing outer trim, two disjoint cuts, and the other clip remain independent.
    studio.set_clip_edge("in", 1.0)
    draw("cut", 3, 4)
    draw("cut", 6, 7)
    assert studio.range_intervals() == ((1, 3), (5, 6), (8, 10))
    assert studio.capture_range.select_frame_indices(studio.frame_times) == [1, 2, 5, 8, 9, *range(10, 20)]
    # RML resize targets follow the canonical intervals and disappear outside Range.
    targets, feedback = Mock(), Mock()
    timeline.absolute_top = 0
    original_doc = panel._doc
    elements = {"cs-hit": timeline, "cs-tex-range": range_row,
                "cs-range-targets": targets, "cs-interval-feedback": feedback}
    panel._doc = SimpleNamespace(get_element_by_id=elements.get)
    panel._refresh_range_targets(studio)
    assert targets.set_inner_rml.call_args.args[0].count('data-range-grip=') == 6
    studio.stage, studio.timeline_mode = 3, "mask"
    elements.pop("cs-tex-range")
    panel._refresh_range_targets(studio)
    targets.set_inner_rml.assert_called_with("")
    feedback.set_property.assert_called_with("display", "none")
    studio.stage, studio.timeline_mode = 2, "range"
    panel._doc = original_doc
    # Drag the end of the first segment to restore one cut frame.
    panel._on_lane_down(event(2))
    assert panel._drag[:3] == ("interval", (1, 3), "out")
    panel._on_up(event(3))
    assert studio.range_intervals() == ((1, 4), (5, 6), (8, 10))
    # A cancelled drag does not change the selection, and Add restores exact frames.
    draw("add", 6, 7, commit=False)
    assert studio.range_intervals() == ((1, 4), (5, 6), (8, 10))
    draw("add", 6, 7)
    assert studio.range_intervals() == ((1, 4), (5, 10))
    studio.active_clip_index = lambda: 1
    draw("cut", 12, 14)
    assert studio.range_intervals() == ((10, 12), (15, 20))
    assert studio.range_intervals(0) == ((1, 4), (5, 10))
    studio.toggle_clip_exclusion(1)
    assert studio.range_intervals(1) == ()
    studio.toggle_clip_exclusion(1)
    assert studio.range_intervals(1) == ((10, 12), (15, 20))
    # Stale edits cannot commit after switching clips.
    panel._toggle_interval_tool("cut")
    panel._on_lane_down(event(16))
    studio.active_clip_index = lambda: 0
    panel._on_up(event(2))
    assert studio.range_intervals(0) == ((1, 4), (5, 10))
    assert studio.range_intervals(1) == ((10, 12), (15, 20))
    # Cutting every kept frame is rejected; clip exclusion stays explicit.
    studio.error = ""
    rev = studio.range_rev
    assert not studio.set_range_interval(0, (0, 10), None)
    assert studio.range_rev == rev and not studio.clip_is_excluded(0)
    assert studio.error == "capture.range_keep_one_frame"
    studio.set_range_draft_edge(False, "2")
    assert not studio.error and not studio.can_add_range_draft()
    studio.range_draft().clear()

    # The rail edits clip-local 1-based inclusive frame numbers. A draft can
    # cut, add, or update the selected interval without touching another clip.
    studio.error = ""
    studio.select_range_interval((1, 4), seek=False)
    assert (studio.range_draft_edge(False), studio.range_draft_edge(True)) == ("2", "4")
    studio.set_range_draft_edge(False, "3")
    studio.set_range_draft_edge(True, "4")
    studio.apply_range_draft("cut")
    assert studio.range_intervals(0) == ((1, 2), (5, 10))
    studio.select_range_interval((5, 10), seek=False)
    studio.set_range_draft_edge(False, "7")
    studio.apply_range_draft("apply")
    assert studio.range_intervals(0) == ((1, 2), (6, 10))
    studio.set_range_draft_edge(False, "3")
    studio.set_range_draft_edge(True, "5")
    studio.apply_range_draft("add")
    assert studio.range_intervals(0) == ((1, 5), (6, 10))
    studio.set_range_draft_edge(False, "bad")
    studio.set_range_draft_edge(True, "9")
    studio.apply_range_draft("cut")
    assert studio.error and studio.range_intervals(0) == ((1, 5), (6, 10))
    studio.active_clip_index = lambda: 1
    assert studio.range_draft() == {}
    assert not studio.error
    assert studio.range_intervals(1) == ((10, 12), (15, 20))
    studio.apply_range_draft("reset")
    assert studio.range_intervals(1) == ((10, 20),)
    assert studio.range_intervals(0) == ((1, 5), (6, 10))
    rev = studio.range_rev
    studio.apply_range_draft("reset")
    assert studio.range_rev == rev
    # Legacy clip trim preserves manual cuts on the other clip.
    studio.set_clip_edge("in", 11.0)
    assert studio.range_intervals(1) == ((11, 20),)
    assert studio.range_intervals(0) == ((1, 5), (6, 10))
    # Marking outside the active clip produces feedback and no draft.
    studio.playhead = 2.0
    studio.set_range_draft_edge(False)
    assert studio.error and not studio.range_draft()
    studio.capture_path = "clip.mp4"
    key = SimpleNamespace(target=lambda: SimpleNamespace(tag_name="input"), get_parameter=Mock())
    studio.on_rml_key(key)
    key.get_parameter.assert_not_called()


def test_capture_interval_grip_click_without_move_and_lane_scrub_keep_draft(capture_timeline, monkeypatch):
    lf = pytest.importorskip("lichtfeld")
    module = capture_timeline.controller_mod
    module.lf.capture = lf.capture
    monkeypatch.setattr(module.lf.ui, "tr", lambda key: key, raising=False)
    studio = module.CaptureController.__new__(module.CaptureController)
    studio.extraction = SimpleNamespace(future=None)
    studio.loading, studio.stage, studio.timeline_mode = False, 2, "range"
    studio.source_kind, studio.input_color, studio.metadata = "video", "auto", {}
    studio.clip_input_colors = {}
    studio.frame_count, studio.duration = 100, 100.0
    studio.frame_times = [float(i) for i in range(100)]
    studio.clips = []
    studio.active_clip_index = lambda: 0
    studio.source = SimpleNamespace(nearest_frame=lambda _lens, t: max(0, min(99, round(t))))
    studio.playhead, studio.frame = 0.0, 0
    studio.range_in, studio.range_out, studio.range_rev = 0.0, 100.0, 0
    studio.lanes_rev = 0
    studio.capture_range = lf.capture.CaptureRange()
    studio.capture_range.reset(100.0)
    studio._clip_trims = {}
    studio._excluded_clips = set()
    studio._manual_exclusions = None
    studio._range_selection = None
    studio._range_draft = {}
    studio._range_draft_context = None
    studio._range_editor_error = ""
    studio.excluded = []
    studio.touch = Mock()
    studio.seek = Mock(side_effect=lambda t, **_kw: (
        setattr(studio, "playhead", t),
        setattr(studio, "frame", studio.source.nearest_frame(0, t)),
    ))
    module.get = lambda: studio

    assert studio.set_range_interval(0, (40, 60), None)
    assert studio.range_intervals() == ((0, 40), (60, 100))

    panel = capture_timeline.CaptureTimelinePanel()
    timeline = SimpleNamespace(absolute_left=100, absolute_width=400)
    range_row = SimpleNamespace(absolute_top=25, absolute_height=10)
    panel._doc = SimpleNamespace(get_element_by_id={"cs-hit": timeline, "cs-tex-range": range_row}.get)

    def mouse_event(x):
        return SimpleNamespace(
            get_parameter=lambda name, default: str({"mouse_x": x, "mouse_y": 30, "button": 0}.get(name, default))
        )

    # Clicking inside the 10px grab zone of the first interval's end edge without dragging must not shift it.
    edge_x = 100 + 39 * (400 / 100)
    rev_before = studio.range_rev
    panel._on_lane_down(mouse_event(edge_x + 8))
    assert panel._drag[:3] == ("interval", (0, 40), "out")
    panel._on_up(mouse_event(edge_x + 8))
    assert studio.range_intervals() == ((0, 40), (60, 100))
    assert studio.range_rev == rev_before

    # Actually dragging the same grip still resizes the interval.
    panel._on_lane_down(mouse_event(edge_x + 8))
    panel._on_up(mouse_event(100 + 45 * (400 / 100)))
    assert studio.range_intervals() == ((0, 46), (60, 100))

    # Clicking the Range lane to scrub between In and Out marks preserves the numeric draft.
    panel._on_lane_down(mouse_event(100 + 10 * (400 / 100)))
    panel._on_up(mouse_event(100 + 10 * (400 / 100)))
    studio.set_range_draft_edge(False)
    panel._on_lane_down(mouse_event(100 + 25 * (400 / 100)))
    panel._on_up(mouse_event(100 + 25 * (400 / 100)))
    studio.set_range_draft_edge(True)
    assert studio.range_draft() == {False: "11", True: "26"}
    studio.apply_range_draft("cut")
    assert studio.range_intervals() == ((0, 10), (26, 46), (60, 100))


def test_capture_single_vfr_interval_restoration_after_legacy_trim(capture_timeline):
    lf = pytest.importorskip("lichtfeld")
    module = capture_timeline.controller_mod
    module.lf.capture = lf.capture
    studio = module.CaptureController.__new__(module.CaptureController)
    studio.extraction = SimpleNamespace(future=None)
    studio.loading, studio.stage, studio.timeline_mode = False, 2, "range"
    studio.frame_times = [0.0, 0.04, 0.09, 0.17, 0.21, 0.50, 0.54, 0.90]
    studio.source = SimpleNamespace(nearest_frame=lambda lens, time: min(range(len(studio.frame_times)), key=lambda i: abs(studio.frame_times[i] - time)))
    studio.frame_count, studio.duration = len(studio.frame_times), 1.0
    studio.clips = []
    studio.active_clip_index = lambda: 0
    studio.capture_range = lf.capture.CaptureRange()
    studio.capture_range.reset(studio.duration)
    studio.range_in, studio.range_out, studio.range_rev = 0.0, studio.duration, 0
    studio.lanes_rev = 0
    studio._clip_trims = {}
    studio._excluded_clips = set()
    studio._manual_exclusions = None
    studio._range_selection = None
    studio._range_draft = {}
    studio._range_draft_context = None
    studio._range_editor_error = ""
    studio.excluded = []
    studio.touch = Mock()

    studio.set_in(0.09)
    studio.set_out(0.54)
    assert studio.set_range_interval(0, (3, 4), None)
    assert studio.set_range_interval(0, (5, 6), None)
    assert studio.range_intervals() == ((2, 3), (4, 5), (6, 7))
    assert studio.capture_range.select_frame_indices(studio.frame_times) == [2, 4, 6]
    assert studio.set_range_interval(0, None, (0, 8))
    assert studio.range_intervals() == ((0, 8),)
    # A subsequent legacy trim must also be converted before restoring frames.
    studio.set_in(0.17)
    assert studio.set_range_interval(0, (5, 6), None)
    assert studio.range_intervals() == ((3, 5), (6, 8))
    assert studio.set_range_interval(0, (3, 5), (1, 5))
    assert studio.range_intervals() == ((1, 5), (6, 8))
    assert studio.capture_range.select_frame_indices(studio.frame_times) == [1, 2, 3, 4, 6, 7]
    # The I/O shortcut path restores an interval edge without erasing the other gap.
    studio.playhead = 0.0
    studio.set_range_edge_at_playhead("in")
    assert studio.range_intervals() == ((0, 5), (6, 8))
    studio.playhead = 0.50
    studio.set_range_edge_at_playhead("out")
    assert studio.range_intervals() == ((0, 8),)


def test_capture_range_seek_notifies_rail_only_when_active_clip_changes(capture_timeline):
    controller = capture_timeline.controller_mod.CaptureController
    studio = controller.__new__(controller)
    studio.loading, studio.stage, studio.timeline_mode = False, 2, "range"
    studio.frame_count, studio.duration = 20, 20.0
    studio.frame, studio.playhead = 0, 0.0
    studio.clips = [{"start_frame": 0, "frame_count": 10}, {"start_frame": 10, "frame_count": 10}]
    studio.source = SimpleNamespace(nearest_frame=lambda lens, time: int(time))
    studio.frame_preview_failed = False
    studio.cancel_people = Mock()
    studio.request_frame_decode = Mock()
    studio.touch = Mock()
    studio.seek(3.0, decode_preview=False)
    studio.touch.assert_called_with(rail=False)
    studio.seek(12.0, decode_preview=False)
    assert studio.active_clip_index() == 1
    studio.touch.assert_called_with(rail=True)
    studio.seek(16.0, decode_preview=False)
    studio.touch.assert_called_with(rail=False)


def test_capture_range_draws_ticks_for_kept_frames(capture_timeline):
    renderer = capture_timeline.lanes_mod.LaneRenderer(dict.fromkeys(
        ("primary", "primary_dim", "warning", "success", "error", "text", "text_dim", "border"),
        (0.8, 0.8, 0.8),
    ))
    studio = SimpleNamespace(
        duration=2.0, range_in=0.0, range_out=2.0, excluded=[],
        suggestion=None, active_density="all", frame_times=[0.0, 0.5, 1.0, 1.5],
        kept_indices=lambda: [0, 2], review_clip_span=lambda: None,
    )
    base = renderer.range_bytes(studio, 40, 12)
    studio.active_density = "every2"
    sampled = renderer.range_bytes(studio, 40, 12)
    kept_pixel = (7 * 40 + 20) * 4
    dropped_pixel = (7 * 40 + 10) * 4
    assert sampled[kept_pixel] > base[kept_pixel]
    assert sampled[dropped_pixel] == base[dropped_pixel]


def test_capture_mask_scrub_uses_proxy_without_editing_the_preview(capture_timeline):
    panel = capture_timeline.CaptureTimelinePanel()
    capture_timeline.lf.slam = SimpleNamespace(RecordingPlayback=Mock())
    preview = SimpleNamespace(shape=(90, 160, 3))
    studio = SimpleNamespace(
        loading=False, source=SimpleNamespace(nearest_frame=lambda _lens, timestamp: round(timestamp * 25)),
        source_kind="video", stage=3, timeline_mode="mask", slam_phase="ready", playhead=2.0, frame=50,
        frame_count=51, frame_times=[i / 25 for i in range(51)], mask_review_span=lambda: (0, 51),
        clips=[{"path": "clip.insv", "start_time": 0.0}], active_clip_index=lambda: 0,
        displayed=(50, preview, None), frame_preview_revision=0,
        seek=Mock(), request_frame_decode=Mock(),
    )
    capture_timeline.controller_mod.get = lambda: studio
    panel._doc = SimpleNamespace(get_element_by_id=lambda _: SimpleNamespace(
        absolute_left=0, absolute_top=0, absolute_width=160, absolute_height=90,
    ))
    panel._well_aspect[0] = 160 / 90
    panel._lane_time = Mock(side_effect=[(0.48, 0, 100), (2.0, 0, 100)])

    def seek(seconds, *, decode_preview):
        assert not decode_preview
        studio.playhead = seconds
        studio.frame = round(seconds * 25)

    studio.seek.side_effect = seek
    panel._on_lane_down(None)
    studio.request_frame_decode.assert_not_called()
    panel._transport.seek.assert_called_once_with(0.48, approximate=True)
    panel._transport.has_pending_seek.return_value = False
    panel._transport_snapshot = SimpleNamespace(revision=1, lens_count=1, preview=[preview], timestamp=0.0)
    assert panel._well_image(studio, 0)[1] is None
    panel._on_move(None)
    assert studio.seek.call_count == 2
    panel._transport.seek.assert_called_with(2.0, approximate=True)
    panel._transport_snapshot = SimpleNamespace(revision=1, lens_count=1, preview=[preview], timestamp=1.6)
    key, image, aspect = panel._well_image(studio, 0)
    assert image is preview
    panel._well_key[0] = key

    event = SimpleNamespace(get_parameter=lambda *_: "40")
    assert panel._well_norm(0, event) is None
    panel._on_up(None)
    panel._transport.seek.assert_called_with(2.0)
    studio.request_frame_decode.assert_called_once_with(50)
    panel._transport.has_pending_seek.return_value = False
    assert panel._well_image(studio, 0) == (key, None, aspect)
    target = SimpleNamespace(shape=(90, 160, 3))
    panel._transport.snapshot.return_value = SimpleNamespace(
        revision=2, lens_count=1, preview=[target], timestamp=2.0, error="", loading=False,
    )
    panel._poll_transport(studio)
    assert panel._well_image(studio, 0)[1] is target
    assert panel._well_norm(0, event) is None


def test_capture_panorama_uses_quality_of_active_clip(capture_timeline):
    panel = capture_timeline.CaptureTimelinePanel()
    studio = SimpleNamespace(
        timeline_mode="range", loading=False,
        clips=[{"projection": "dual_fisheye"}, {"projection": "equirectangular"}],
        active_clip_index=Mock(return_value=0), review_preview_dim=0, frame=3,
        request_frame_decode=Mock(), touch=Mock(),
    )
    capture_timeline.controller_mod.get = lambda: studio
    panel._toggle_panorama()
    assert studio.review_preview_dim == 1024
    studio.request_frame_decode.assert_called_once_with(3)

    studio.active_clip_index.return_value = 1
    studio.frame = 20
    panel._sync_review_quality(studio)
    panel._sync_review_quality(studio)
    assert studio.review_preview_dim == 2048
    assert [call.args for call in studio.request_frame_decode.call_args_list] == [(3,), (20,)]

    panel.expanded_preview = object()
    panel._sync_review_quality(studio)
    assert studio.review_preview_dim == 2560
    studio.active_clip_index.return_value = 0
    panel._sync_review_quality(studio)
    assert studio.review_preview_dim == 1280


def test_capture_expanding_requeues_quality_and_rejects_an_older_preview(capture_timeline):
    from threading import Lock

    panel = capture_timeline.CaptureTimelinePanel()
    controller = capture_timeline.controller_mod
    studio = controller.CaptureController.__new__(controller.CaptureController)
    studio.timeline_mode, studio.lens_count, studio.frame = "range", 2, 3
    studio.review_preview_dim = 1024
    studio.request_frame_decode = Mock()
    studio.touch = Mock()
    studio._frame_lock = Lock()
    studio._accept_frame_preview = Mock(return_value=True)
    controller.get = lambda: studio

    panel.attach_expanded_preview(object())

    studio.request_frame_decode.assert_called_once_with(3)
    source, image = object(), object()
    studio._ready_frame = (source, 3, 0, image, image)
    assert not studio._poll_frame_decode()
    studio._accept_frame_preview.assert_not_called()
    studio._ready_frame = (source, 3, 1024, image, image)
    assert studio._poll_frame_decode()
    studio._accept_frame_preview.assert_called_once_with(source, 3, image, image)


def test_capture_expanded_preview_preserves_review_quality_in_mask_editing(capture_timeline):
    panel = capture_timeline.CaptureTimelinePanel()
    preview = object()
    panel.expanded_preview = preview
    studio = SimpleNamespace(
        timeline_mode="range", lens_count=1, review_preview_dim=0, frame=3,
        request_frame_decode=Mock(), touch=Mock(),
    )
    capture_timeline.controller_mod.get = lambda: studio
    panel._sync_review_quality(studio)
    assert studio.review_preview_dim == 1536
    studio.request_frame_decode.assert_called_once_with(3)

    studio.timeline_mode = "mask"
    panel._sync_review_quality(studio)
    assert studio.review_preview_dim == 1536

    studio.timeline_mode = "range"
    studio.lens_count = 2
    panel._playing = True
    panel._sync_review_quality(studio)
    assert studio.review_preview_dim == 1024
    studio.request_frame_decode.assert_called_once_with(3)

    panel.detach_expanded_preview(preview, restore_view=False)
    assert panel.expanded_preview is None
    assert studio.review_preview_dim == 0


def test_capture_clip_playback_respects_trims_exclusions_and_clip_bounds(capture_timeline):
    lf = pytest.importorskip("lichtfeld")
    transport = Mock()
    transport.has_pending_seek.return_value = False
    transport.snapshot.return_value = SimpleNamespace(revision=0)
    capture_timeline.lf.slam = SimpleNamespace(RecordingPlayback=lambda: transport)
    module = capture_timeline.controller_mod
    studio = module.CaptureController.__new__(module.CaptureController)
    studio.extraction = SimpleNamespace(future=None)
    studio.loading, studio.stage, studio.timeline_mode = False, 2, "range"
    studio.input_color, studio.metadata = "auto", {}
    studio.clip_input_colors = {}
    studio.source_kind = "video"
    studio.frame_count, studio.duration = 9, 9.0
    studio.frame_times = [float(i) for i in range(9)]
    studio.clips = [
        {"path": "c0.mp4", "start_time": 0.0, "start_frame": 0, "frame_count": 3},
        {"path": "c1.mp4", "start_time": 3.0, "start_frame": 3, "frame_count": 3},
        {"path": "c2.mp4", "start_time": 6.0, "start_frame": 6, "frame_count": 3},
    ]
    studio.playhead, studio.frame = 0.0, 0
    studio.frame_preview_revision = 0
    studio.source = SimpleNamespace(nearest_frame=lambda _lens, t: max(0, min(8, round(t))))
    studio.active_clip_index = lambda: min(2, int(studio.playhead // 3.0))
    studio.range_in, studio.range_out, studio.range_rev = 0.0, 9.0, 0
    studio.lanes_rev = 0
    studio.capture_range = lf.capture.CaptureRange()
    studio.capture_range.reset(9.0)
    studio._clip_trims = {}
    studio.excluded = []
    studio._excluded_clips = set()
    studio._manual_exclusions = None
    studio._range_selection = None
    studio._range_draft = {}
    studio._range_draft_context = None
    studio._range_editor_error = ""
    studio.request_frame_decode = Mock()
    studio.touch = Mock()
    studio.seek = Mock(side_effect=lambda t, **_kw: (
        setattr(studio, "playhead", t),
        setattr(studio, "frame", studio.source.nearest_frame(0, t)),
    ))
    module.lf.capture = lf.capture
    module.get = lambda: studio

    # Trim clip 0 Out to 1.0s and verify playback stops at 1.0s.
    studio.set_clip_edge("out", 1.0)
    panel = capture_timeline.CaptureTimelinePanel()
    panel._toggle_play()
    assert panel._playing
    transport.snapshot.return_value = SimpleNamespace(
        error="", loading=False, lens_count=1, timestamp=1.2, finished=False, revision=1,
    )
    panel._poll_transport(studio)
    assert not panel._playing
    assert studio.playhead == pytest.approx(1.0)
    transport.pause.assert_called_once()

    # Restore clip 0, exclude clip 1, verify clip 0 EOF skips clip 1 and enters clip 2.
    studio.set_clip_edge("out", 2.0)
    studio.toggle_clip_exclusion(1)
    studio.playhead, studio.frame = 0.0, 0
    panel._awaiting_exact = False
    panel._toggle_play()
    transport.snapshot.return_value = SimpleNamespace(
        error="", loading=False, lens_count=1, timestamp=2.0, finished=True, revision=2,
    )
    panel._poll_transport(studio)
    assert panel._playing
    assert studio.playhead == pytest.approx(6.0)
    transport.open.assert_called_with("c2.mp4", width=320, allow_proxy=True, color_transform="original")

    # exclude_around_playhead near clip 2 start must stay inside clip 2.
    studio.playhead = 6.2
    studio.exclude_around_playhead(2.0)
    assert all(a >= 6.0 - 1e-6 for a, _ in studio.excluded if a >= 5.5)

    # Stale clip edit indices are pruned safely and excluded spans stay normalized.
    studio._clip_trims[99] = (0, 1)
    studio._excluded_clips.add(100)
    studio._apply_clip_edits()
    assert 99 not in studio._clip_trims
    assert 100 not in studio._excluded_clips
    spans = [(sp.start, sp.end) for sp in studio.capture_range.excluded_spans]
    assert spans == sorted(spans)

    # Multi-clip set_density resets any stale non-interval base density to ALL.
    studio.odometry = None
    studio.capture_range.density = lf.capture.CaptureDensityMode.BY_DISTANCE
    studio.set_density("every2")
    assert studio.capture_range.density == lf.capture.CaptureDensityMode.ALL
    assert studio.capture_range.clip_density == [(6, lf.capture.CaptureDensityMode.EVERY_NTH)]


def test_capture_panorama_clears_stale_sources_and_refreshes_while_settling(capture_timeline):
    panel = capture_timeline.CaptureTimelinePanel()
    panorama = SimpleNamespace(
        set_capture_panorama=Mock(),
        reset_capture_panorama=Mock(),
        clear_capture_panorama=Mock(),
    )
    img0 = SimpleNamespace(set_property=Mock(), remove_property=Mock())
    img1 = SimpleNamespace(set_property=Mock(), remove_property=Mock())
    doc = SimpleNamespace(get_element_by_id={
        "cs-img-0": img0, "cs-img-1": img1, "cs-panorama": panorama,
    }.get)
    source = SimpleNamespace(clip_index_for_frame=lambda _idx: 0)
    studio = SimpleNamespace(
        source=source, loading=False, stage=2, timeline_mode="range",
        clips=[{"projection": "dual_fisheye"}], active_clip_index=lambda: 0,
        lens_count=2, frame=0, displayed=(0, None, None), frame_preview_revision=1,
        panorama_preview_dim=1024, request_frame_decode=Mock(), touch=Mock(),
    )
    panel._doc = doc
    panel._panorama_active = True
    panel._awaiting_exact = True
    panel._well_key = [("raw", source, 0, 0, 1), ("raw", source, 0, 1, 1)]
    panel._well_src = ["lfs-vk://live0", "lfs-vk://live1"]
    panel._well_image = lambda _s, lens: (panel._well_key[lens], None, 1.0)

    # Even while awaiting an exact frame, active panorama binds live URLs instead of going black/stale.
    panel._update_wells(doc, studio)
    panorama.set_capture_panorama.assert_called_once_with(source, 0, "lfs-vk://live0", "lfs-vk://live1")

    # Turning panorama off clears stored texture references immediately.
    capture_timeline.controller_mod.get = lambda: studio
    panel._toggle_panorama()
    panorama.clear_capture_panorama.assert_called_once_with()


def test_capture_expanded_preview_clears_panorama_and_closes_when_dock_hides(capture_timeline):
    panel = capture_timeline.CaptureTimelinePanel()
    dock_pano = SimpleNamespace(
        set_capture_panorama=Mock(),
        reset_capture_panorama=Mock(),
        clear_capture_panorama=Mock(),
        copy_capture_panorama_view=Mock(),
    )
    exp_pano = SimpleNamespace(
        set_capture_panorama=Mock(),
        reset_capture_panorama=Mock(),
        clear_capture_panorama=Mock(),
        copy_capture_panorama_view=Mock(),
    )
    panel._doc = SimpleNamespace(get_element_by_id={"cs-panorama": dock_pano}.get)
    source = SimpleNamespace(clip_index_for_frame=lambda _idx: 0)
    studio = SimpleNamespace(
        source=source, loading=False, stage=2, timeline_mode="range",
        clips=[{"projection": "dual_fisheye"}], active_clip_index=lambda: 0,
        lens_count=2, frame=0, displayed=(0, None, None), frame_preview_revision=1,
        review_preview_dim=1024, request_frame_decode=Mock(), touch=Mock(),
        preview_panel_id="lfs.capture_preview",
    )
    capture_timeline.controller_mod.get = lambda: studio
    capture_timeline.lf.ui.set_panel_enabled = Mock()
    panel._panorama_active = True
    panel._well_key = [("raw", source, 0, 0, 1), ("raw", source, 0, 1, 1)]
    panel._well_src = ["lfs-vk://live0", "lfs-vk://live1"]

    expanded = SimpleNamespace(panorama=lambda: exp_pano, release_surfaces=Mock())
    panel.attach_expanded_preview(expanded)
    dock_pano.clear_capture_panorama.assert_called_once_with()
    exp_pano.copy_capture_panorama_view.assert_called_once_with(dock_pano)
    exp_pano.set_capture_panorama.assert_called_once_with(source, 0, "lfs-vk://live0", "lfs-vk://live1")

    panel.on_visibility_changed(False)
    expanded.release_surfaces.assert_called_once_with()
    capture_timeline.lf.ui.set_panel_enabled.assert_called_once_with("lfs.capture_preview", False)


def test_capture_clear_paint_handles_more_than_two_lenses_and_clear_sam_is_undoable():
    package = ModuleType("_capture_mask_clear_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    undo_stack = []
    fake_undo = SimpleNamespace(
        push=lambda _label, undo_fn, redo_fn, **_kw: undo_stack.append((undo_fn, redo_fn)),
    )
    fake_lf = SimpleNamespace(
        ui=SimpleNamespace(request_redraw=lambda: None, tr=lambda key: key),
        undo=fake_undo,
    )
    with patch.dict(sys.modules, {package.__name__: package, "lichtfeld": fake_lf}):
        module = importlib.import_module(f"{package.__name__}.capture.controller")

    studio = module.CaptureController.__new__(module.CaptureController)
    studio.extraction = SimpleNamespace(future=None)
    studio._mask_undo_scope = "capture_mask"
    studio._reset_people_masking()
    studio.loading = False
    studio.source = object()
    studio.slam_phase = "ready"
    studio.lens_count = 3
    studio.paint_scope = "static"
    studio.frame = 0
    studio.clips = []
    studio.static_paint = [SimpleNamespace(numel=16), None]
    studio.paint_rev = [0, 0]
    studio.clip_paint = {}
    studio.frame_add = {}
    studio.frame_erase = {}
    studio._stroke = None
    studio._mask_edit_identity = object()
    studio._active_range_job = None
    studio.mask_range_jobs = {}
    studio.mask_range_status = {}
    studio.sam = SimpleNamespace(key=None, close=Mock())
    studio.sam_points = {}
    studio.sam_boxes = {(0, 0): (0.1, 0.1, 0.5, 0.5)}
    studio.sam_single = {}
    studio.sam_seeds = {0: (0, 0)}
    studio.sam_clip_enabled = {}
    studio.mask_presets = {"operator": True}
    studio._update_coverage = Mock()
    studio.wells_rev = 0
    studio.lanes_rev = 0
    studio.touch = Mock()

    studio.clear_paint()
    assert studio.static_paint == [None, None]
    assert len(undo_stack) == 1

    studio.clear_sam()
    assert studio.sam_boxes == {}
    assert len(undo_stack) == 2
    studio._people_range = object()
    with pytest.raises(RuntimeError, match="projects.gallery.error.busy"):
        undo_stack[-1][0]()
    assert studio.sam_boxes == {}
    studio._people_range = None
    undo_stack[-1][0]()
    assert studio.sam_boxes == {(0, 0): (0.1, 0.1, 0.5, 0.5)}


def test_late_preview_cloud_ignored_while_slam_session_active():
    package = ModuleType("_capture_preview_race_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    fake_lf = SimpleNamespace(ui=SimpleNamespace(request_redraw=lambda: None))
    with patch.dict(sys.modules, {package.__name__: package, "lichtfeld": fake_lf}):
        module = importlib.import_module(f"{package.__name__}.capture.controller")

    studio = module.CaptureController.__new__(module.CaptureController)
    studio.extraction = SimpleNamespace(future=None)
    done_job = Mock()
    done_job.done.return_value = True
    done_job.result.return_value = ("pts", "cols", (0.0, 1.0))
    studio._jobs = {"cloud": done_job}
    studio._preview_analysis = None
    studio._show_device_preview = Mock()
    studio.session = object()  # active SLAM session

    changed = studio._poll_jobs()

    assert changed is False
    assert "cloud" not in studio._jobs
    studio._show_device_preview.assert_not_called()


def test_capture_variant_b_slam_lanes_and_hold_ref_blink(capture_timeline):
    captured = []

    def fake_tensor_from_bytes(raw: bytes, shape: list[int]):
        captured.append((raw, tuple(shape)))
        return SimpleNamespace(raw=raw, shape=tuple(shape))

    package = ModuleType("_capture_variant_b_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    fake_lf = SimpleNamespace(
        ui=SimpleNamespace(request_redraw=lambda: None, tr=lambda key: key),
        capture=SimpleNamespace(tensor_from_bytes=fake_tensor_from_bytes),
    )
    with patch.dict(sys.modules, {package.__name__: package, "lichtfeld": fake_lf}):
        lanes_mod = importlib.import_module(f"{package.__name__}.capture.lanes")
        ctrl_mod = importlib.import_module(f"{package.__name__}.capture.controller")

    # 1. Adaptive tick intervals stay clean across short, medium, and narrow/long captures.
    assert lanes_mod.timeline_tick_step(45.0, 800) == 5.0
    assert lanes_mod.timeline_tick_step(912.0, 1000) == 60.0
    assert lanes_mod.timeline_tick_step(912.0, 480) == 120.0

    # 2. All three Variant B hero lanes render non-empty RGBA canvases with loops, motion, and fit excursions.
    renderer = lanes_mod.LaneRenderer({
        "primary": (0.29, 0.56, 0.97, 1.0),
        "primary_dim": (0.20, 0.38, 0.65, 1.0),
        "warning": (0.91, 0.66, 0.29, 1.0),
        "success": (0.20, 0.83, 0.60, 1.0),
        "error": (0.92, 0.34, 0.34, 1.0),
        "text": (0.90, 0.92, 0.95, 1.0),
        "text_dim": (0.55, 0.58, 0.64, 1.0),
        "border": (0.22, 0.24, 0.28, 1.0),
    })
    studio = SimpleNamespace(
        duration=600.0,
        session=object(),
        snap={"timestamp": 420.0},
        kf_marks=[(20.0, 1), (120.0, 50), (300.0, 140), (410.0, 210)],
        loop_arcs=[(40.0, 390.0), (120.0, 410.0)],
        loop_marks=[390.0, 410.0],
        odometry={
            "times_s": [0.0, 100.0, 200.0, 300.0, 420.0, 600.0],
            "speeds_mps": [0.0, 0.9, 1.4, 0.8, 1.1, 0.0],
            "at_rest_spans": [(0.0, 15.0)],
        },
        fit_trace=[(10.0, 8.0), (180.0, 11.5), (300.0, 17.8), (420.0, 9.2)],
        fit_unit="cm",
    )

    loops_tex = renderer.slam_loops_lane(studio, 320, 72)
    motion_tex = renderer.slam_motion_lane(studio, 320, 96)
    fit_tex = renderer.slam_fit_lane(studio, 320, 92)
    assert loops_tex.shape == (72, 320, 4)
    assert motion_tex.shape == (96, 320, 4)
    assert fit_tex.shape == (92, 320, 4)
    # Emerald loop arc pixels must appear above the KF rail.
    emerald_hits = sum(
        1 for i in range(0, len(loops_tex.raw), 4)
        if loops_tex.raw[i + 1] > 110 and loops_tex.raw[i + 1] > loops_tex.raw[i] + 35
    )
    assert emerald_hits > 20
    # Amber fit excursion pixels (> 15 cm threshold) must appear in the Fit lane.
    amber_hits = sum(
        1 for i in range(0, len(fit_tex.raw), 4)
        if fit_tex.raw[i] > 140 and fit_tex.raw[i + 1] > 90 and fit_tex.raw[i] > fit_tex.raw[i + 2] + 60
    )
    assert amber_hits > 20
    # Visual SLAM pixel-mode scale switches cleanly to 4 px max / 2 px threshold.
    studio.fit_unit = "px"
    assert renderer.fit_scale_and_threshold(studio) == (4.0, 2.0, "px")

    # 3. Hold-R toggles Ref KF blink only while match mode is active and resets cleanly on keyup.
    fake_lf.keymap = SimpleNamespace(
        Modifier=SimpleNamespace(SHIFT=1, CTRL=2, ALT=4, SUPER=8),
        ToolMode=SimpleNamespace(CAPTURE=1),
        Action=SimpleNamespace(NONE=0),
        get_action_for_key=lambda _mode, _code, _mods: 0,
    )
    ctrl = ctrl_mod.CaptureController.__new__(ctrl_mod.CaptureController)
    ctrl.capture_path = "/tmp/demo"
    ctrl.source = object()
    ctrl.loading = False
    ctrl.stage = 4
    ctrl.slam_phase = "tracking"
    ctrl.timeline_mode = "match"
    ctrl.hold_ref = False
    ctrl.match_rev = 0
    ctrl.touch = Mock()

    def make_key_event(ki: int):
        return SimpleNamespace(
            target=lambda: None,
            get_parameter=lambda name, default="0": str(ki) if name == "key_identifier" else default,
            get_bool_parameter=lambda _name, default=False: default,
            stop_propagation=Mock(),
        )

    # RmlUI KI_R = 18 -> native_key(18) == ord('R')? Use ctrl_mod.native_key lookup dynamically.
    r_ki = next(k for k in range(1, 256) if ctrl_mod.native_key(k) == ord("R"))
    ev_down = make_key_event(r_ki)
    ctrl.on_rml_key(ev_down)
    assert ctrl.hold_ref is True
    assert ctrl.match_rev == 1
    ev_down.stop_propagation.assert_called_once_with()

    ev_up = make_key_event(r_ki)
    ctrl.on_rml_keyup(ev_up)
    assert ctrl.hold_ref is False
    assert ctrl.match_rev == 2
    ev_up.stop_propagation.assert_called_once_with()

    ctrl.timeline_mode = "range"
    ctrl.on_rml_key(make_key_event(r_ki))
    assert ctrl.hold_ref is False

    ctrl.set_hold_ref(True)
    assert ctrl.hold_ref is True
    assert ctrl.match_rev == 3
    ctrl.set_hold_ref(False)
    assert ctrl.hold_ref is False
    assert ctrl.match_rev == 4

    # 4. Timeline panel swaps live flow tile to reference keyframe image while hold_ref is active.
    panel = capture_timeline.CaptureTimelinePanel()
    live_img = SimpleNamespace(shape=(240, 480, 3))
    ref_img = SimpleNamespace(shape=(240, 480, 3))
    view_studio = SimpleNamespace(
        timeline_mode="match",
        match_images=[live_img, None],
        match_ref_images=[ref_img, None],
        match_rev=3,
        hold_ref=False,
    )
    key_live, img_live, _ = panel._well_image(view_studio, 0)
    assert img_live is live_img
    assert key_live == ("match", 3, 0, False)

    view_studio.hold_ref = True
    key_ref, img_ref, _ = panel._well_image(view_studio, 0)
    assert img_ref is ref_img
    assert key_ref == ("match", 3, 0, True)


def test_capture_timeline_readability_per_lens_rev_and_step5_live_frustums(capture_timeline):
    package = ModuleType("_capture_readability_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    settings = SimpleNamespace(show_camera_frustums=False, camera_frustum_scale=0.045)
    redraws = []
    fake_lf = SimpleNamespace(
        ui=SimpleNamespace(request_redraw=lambda: redraws.append(1), tr=lambda key: key, get_ui_scale=lambda: 1.0),
        get_render_settings=lambda: settings,
    )
    with patch.dict(sys.modules, {package.__name__: package, "lichtfeld": fake_lf}):
        lanes_mod = importlib.import_module(f"{package.__name__}.capture.lanes")
        ctrl_mod = importlib.import_module(f"{package.__name__}.capture.controller")

    # 1. Exact threshold Y calculation stays strictly inside [top_pad, h-2] and matches 15/20 height.
    y_15 = lanes_mod.LaneRenderer.fit_threshold_y_px(96, 20.0, 15.0, 1.0)
    assert 20 <= y_15 <= 35

    # 2. Per-lens revision avoids bumping lens 1 well key when only lens 0 received a new frame.
    panel = capture_timeline.CaptureTimelinePanel()
    img0 = SimpleNamespace(shape=(364, 364, 3))
    img1 = SimpleNamespace(shape=(364, 364, 3))
    st = SimpleNamespace(
        timeline_mode="match",
        match_images=[img0, img1],
        match_ref_images=[None, None],
        match_lens_rev=[5, 2],
        match_ref_rev=[1, 1],
        match_rev=7,
        hold_ref=False,
    )
    k0_a, _, _ = panel._well_image(st, 0)
    k1_a, _, _ = panel._well_image(st, 1)
    st.match_lens_rev[0] = 6
    st.match_rev = 8
    k0_b, _, _ = panel._well_image(st, 0)
    k1_b, _, _ = panel._well_image(st, 1)
    assert k0_b != k0_a
    assert k1_b == k1_a

    # 3. Step 5 frame proposal updates immediately sync COLMAP frustums & restore 0.25 frustum scale.
    ctrl = ctrl_mod.CaptureController.__new__(ctrl_mod.CaptureController)
    ctrl.session = object()
    ctrl.slam_phase = "done"
    ctrl.snap = {"keyframes": 100}
    ctrl.visual_opts = {"show_camera_frustum": True}
    ctrl._step5_frustums_applied = False
    synced = []
    ctrl.publisher = SimpleNamespace(sync_proposed_cameras=lambda sess, ids: synced.append((sess, ids)))

    ctrl._apply_proposed_cameras_to_viewport([10, 20, 30])
    assert synced == [(ctrl.session, [10, 20, 30])]
    assert settings.show_camera_frustums is True
    assert abs(settings.camera_frustum_scale - 0.25) < 1e-6

    # Passing None (all filters disabled) shows all candidate cameras without overriding manual scale.
    settings.camera_frustum_scale = 0.40
    ctrl._apply_proposed_cameras_to_viewport(None)
    assert synced[-1] == (ctrl.session, None)
    assert abs(settings.camera_frustum_scale - 0.40) < 1e-6


def test_capture_brush_modifier_keys_and_cursor_state(capture_timeline):
    package = ModuleType("_capture_brush_mod_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    stamped = []
    undo_labels = []
    fake_lf = SimpleNamespace(
        ui=SimpleNamespace(request_redraw=lambda: None, tr=lambda key: key),
        undo=SimpleNamespace(push=lambda label, *_a, **_kw: undo_labels.append(label)),
    )
    with patch.dict(sys.modules, {package.__name__: package, "lichtfeld": fake_lf}):
        ctrl_mod = importlib.import_module(f"{package.__name__}.capture.controller")

    studio = ctrl_mod.CaptureController.__new__(ctrl_mod.CaptureController)
    studio.extraction = ctrl_mod.Extraction()
    studio._mask_undo_scope = "capture_mask"
    studio._reset_people_masking()
    studio.loading = False
    studio.source = object()
    studio.slam_phase = "ready"
    studio.stage = 3
    studio.timeline_mode = "mask"
    studio.frame = 0
    studio.displayed = (0, object(), None)
    studio.clips = []
    studio.mask_tool = "paint"
    studio.paint_scope = "frame"
    studio.static_paint = [None, None]
    studio.clip_paint = {}
    studio.frame_add = {}
    studio.frame_erase = {}
    studio.paint_rev = [0, 0]
    studio.brush_cursor = None
    studio.brush_erase_override = None
    studio.hold_ref = False
    studio._stroke = None
    studio._stroke_erase = False
    studio._stroke_history = None
    studio._mask_edit_identity = object()
    studio._active_range_job = None
    studio.timeline_handle = SimpleNamespace(request_update=Mock())
    studio.mask_frame_is_kept = lambda _f: True
    studio._stamp = lambda lens, p0, p1, *, erase=None: stamped.append((lens, p0, p1, erase))
    studio._update_coverage = Mock()
    studio.touch = Mock()
    studio.lanes_rev = 0
    studio.wells_rev = 0

    def make_event(*, button="0", ctrl=False, shift=False):
        return SimpleNamespace(
            get_parameter=lambda key, default="0": button if key == "button" else default,
            get_bool_parameter=lambda key, default=False: (
                ctrl if key == "ctrl_key" else shift if key == "shift_key" else default
            ),
        )

    capture_timeline.controller_mod.get = lambda: studio
    panel = capture_timeline.CaptureTimelinePanel()
    panel._well_norm = Mock(return_value=(0.25, 0.5))

    # Ctrl+drag while in Brush tool erases and records an erase undo label.
    panel._on_well_down(0, make_event(ctrl=True))
    panel._well_norm.return_value = (0.5, 0.5)
    panel._on_move(make_event(ctrl=True))
    panel._on_up(make_event(ctrl=False))
    assert stamped == [(0, (0.25, 0.5), (0.25, 0.5), True), (0, (0.25, 0.5), (0.5, 0.5), True)]
    assert undo_labels[-1] == "capture.mask_erase"

    # Shift+drag while in Erase tool adds and records a brush undo label.
    stamped.clear()
    studio.mask_tool = "erase"
    panel._well_norm.return_value = (0.2, 0.2)
    panel._on_well_down(0, make_event(shift=True))
    panel._on_up(make_event(shift=False))
    assert stamped == [(0, (0.2, 0.2), (0.2, 0.2), False)]
    assert undo_labels[-1] == "capture.mask_brush"

    # Ctrl takes precedence over Shift (matching viewport selection convention).
    stamped.clear()
    studio.mask_tool = "paint"
    panel._on_well_down(0, make_event(ctrl=True, shift=True))
    panel._on_up(make_event())
    assert stamped == [(0, (0.2, 0.2), (0.2, 0.2), True)]

    # Hover + key modifiers drive effective_brush_erase() and cursor .is-erasing class.
    studio.mask_tool = "paint"
    panel._on_well_hover(0, make_event(ctrl=True))
    assert studio.effective_brush_erase() is True
    studio.on_rml_keyup(make_event(ctrl=False, shift=False))
    assert studio.effective_brush_erase() is False
    studio.mask_tool = "erase"
    assert studio.effective_brush_erase() is True
    panel._on_well_hover(0, make_event(shift=True))
    assert studio.effective_brush_erase() is False


def test_unchecking_sam2_preset_cancels_active_range_tracking():
    package = ModuleType("_capture_sam2_toggle_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    fake_lf = SimpleNamespace(ui=SimpleNamespace(request_redraw=lambda: None, tr=lambda key: key))
    with patch.dict(sys.modules, {package.__name__: package, "lichtfeld": fake_lf}):
        ctrl_mod = importlib.import_module(f"{package.__name__}.capture.controller")

    studio = ctrl_mod.CaptureController.__new__(ctrl_mod.CaptureController)
    studio.extraction = ctrl_mod.Extraction()
    studio._mask_undo_scope = "capture_mask"
    studio._reset_people_masking()
    studio.loading = False
    studio.frame = 0
    studio.clips = []
    studio.mask_presets = {"circle": True, "rim": True, "operator": True}
    active_job = Mock()
    studio.mask_range_jobs = {(0, 0): active_job}
    studio._active_range_job = (0, 0)
    studio._update_coverage = Mock()
    studio.wells_rev = 0
    studio.lanes_rev = 0
    studio.touch = Mock()

    studio.set_mask_preset("operator", False)

    active_job.cancel.assert_called_once()
    assert studio._active_range_job is None
    assert studio.mask_presets["operator"] is False


def test_capture_slam_fps_visibility_and_dynamic_max():
    package = ModuleType("_capture_slam_fps_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    fake_lf = SimpleNamespace(ui=SimpleNamespace(request_redraw=lambda: None, tr=lambda key: key))
    with patch.dict(sys.modules, {package.__name__: package, "lichtfeld": fake_lf}):
        ctrl_mod = importlib.import_module(f"{package.__name__}.capture.controller")

    studio = ctrl_mod.CaptureController.__new__(ctrl_mod.CaptureController)
    studio.clips = []
    studio.report = {}
    studio.slam_fps = 30.0
    studio.touch = Mock()

    # Unknown FPS falls back to engine cap 60 fps.
    assert studio.slam_fps_max() == 60.0

    # 23.976 fps clip caps slider at 24 fps.
    studio.clips = [{"fps": 24000 / 1001}]
    assert studio.slam_fps_max() == 24.0
    studio.set_slam_fps(50.0)
    assert studio.slam_fps == 24.0

    # Multi-clip takes highest clip fps, capped at 60 fps for high-speed video.
    studio.clips = [{"fps": 29.97}, {"fps": 50.0}]
    assert studio.slam_fps_max() == 50.0
    studio.set_slam_fps(50.0)
    assert studio.slam_fps == 50.0

    studio.clips = [{"fps": 120.0}]
    assert studio.slam_fps_max() == 60.0
    studio.set_slam_fps(120.0)
    assert studio.slam_fps == 60.0

    # Fallback to report.video_tracks average_frame_rate when clips has no fps.
    studio.clips = [{}]
    studio.report = {"video_tracks": [{"average_frame_rate": [30000, 1001]}]}
    assert studio.slam_fps_max() == 30.0


def test_capture_mask_tooltips_insert_dynamic_keymap_shortcuts():
    package = ModuleType("_capture_mask_shortcut_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    bindings = {"CAPTURE_MASK_BRUSH": "Alt+B", "CAPTURE_MASK_ERASE": "", "CAPTURE_TOGGLE_MASK_OVERLAY": "Ctrl+M"}
    fake_action = SimpleNamespace(
        CAPTURE_MASK_BRUSH="CAPTURE_MASK_BRUSH",
        CAPTURE_MASK_ERASE="CAPTURE_MASK_ERASE",
        CAPTURE_TOGGLE_MASK_OVERLAY="CAPTURE_TOGGLE_MASK_OVERLAY",
    )
    fake_lf = SimpleNamespace(
        ui=SimpleNamespace(tr=lambda key: key),
        keymap=SimpleNamespace(
            Action=fake_action,
            ToolMode=SimpleNamespace(CAPTURE="CAPTURE"),
            get_trigger_description=lambda action, mode: bindings.get(action, "") if mode == "CAPTURE" else "",
        ),
    )
    with patch.dict(sys.modules, {package.__name__: package, "lichtfeld": fake_lf}):
        masks_mod = importlib.import_module(f"{package.__name__}.capture.masks")

    assert masks_mod._tooltip_with_shortcut("capture.mask_brush_hint", "CAPTURE_MASK_BRUSH") == "capture.mask_brush_hint (Alt+B)"
    assert masks_mod._tooltip_with_shortcut("capture.mask_erase_hint", "CAPTURE_MASK_ERASE") == "capture.mask_erase_hint"
    assert masks_mod._tooltip_with_shortcut("capture.mask_overlay_hint", "CAPTURE_TOGGLE_MASK_OVERLAY") == "capture.mask_overlay_hint (Ctrl+M)"


def test_capture_mask_lane_worst_case_binning_per_lens_and_white_edit_ticks():
    package = ModuleType("_capture_mask_lane_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    fake_lf = SimpleNamespace(
        ui=SimpleNamespace(request_redraw=lambda: None, tr=lambda key: key),
        capture=SimpleNamespace(mask_any_nonzero=lambda m: bool(m)),
    )
    with patch.dict(sys.modules, {package.__name__: package, "lichtfeld": fake_lf}):
        lanes_mod = importlib.import_module(f"{package.__name__}.capture.lanes")

    palette = {
        "primary": (0.2, 0.5, 1.0),
        "primary_dim": (0.1, 0.3, 0.6),
        "warning": (0.95, 0.72, 0.15),
        "success": (0.20, 0.78, 0.45),
        "error": (0.95, 0.25, 0.22),
        "text": (0.95, 0.96, 0.98),
        "text_dim": (0.55, 0.58, 0.62),
        "border": (0.30, 0.33, 0.38),
    }
    renderer = lanes_mod.LaneRenderer(palette)

    # 15-minute (900s) dual-lens capture at 10 Hz (9000 frames) rendered into 300x44 px.
    # Each pixel column spans 30 frames (3.0s).
    times = [i * 0.1 for i in range(9000)]
    cov_l0 = [{"frame": i, "time_s": times[i], "found": True} for i in range(9000)]
    cov_l1 = [{"frame": i, "time_s": times[i], "found": True} for i in range(9000)]
    # Drop a single frame on L1 at t = 450.0s (column x = 150) inside a dense green neighborhood.
    cov_l1[4500]["found"] = False

    studio = SimpleNamespace(
        stage=3,
        duration=900.0,
        range_in=0.0,
        range_out=900.0,
        excluded=[],
        lens_count=2,
        frame_times=times,
        has_static_paint=lambda: False,
        has_static_paint_for_lens=lambda _lens: False,
        per_frame_masked_keys=lambda: set(),
        # Manual edit / seed on L0 at t = 150.0s (column x = 50): must render white, NEVER red.
        per_frame_mask_keys=lambda: {(0, 1500)},
    )
    w, h = 300, 44
    buf = renderer.mask_lane_bytes(studio, w, h, (0.0, 900.0), {0: cov_l0, 1: cov_l1})

    def px(x: int, y: int) -> tuple[int, int, int]:
        off = (y * w + x) * 4
        return (buf[off], buf[off + 1], buf[off + 2])

    # Top half (L0) at x=150 is calm green (not red); bottom half (L1) at x=150 is bright error red!
    top_150 = px(150, 11)
    bot_150 = px(150, 33)
    assert top_150[1] > top_150[0] + 40, f"expected green on L0 at x=150, got {top_150}"
    assert bot_150 == renderer.error, f"expected red missing-mask break on L1 at x=150, got {bot_150}"

    # Manual edit tick on L0 at x=50 is crisp bright white (text), NEVER error red.
    edit_px = px(50, 11)
    assert edit_px[0] > 210 and edit_px[1] > 210 and edit_px[2] > 210, f"expected white edit tick, got {edit_px}"
    assert edit_px != renderer.error

    # Manually fixing frame 4500 on L1 clears the red missing-mask gap!
    studio.per_frame_masked_keys = lambda: {(1, 4500)}
    buf_fixed = renderer.mask_lane_bytes(studio, w, h, (0.0, 900.0), {0: cov_l0, 1: cov_l1})
    off = (33 * w + 150) * 4
    fixed_px = (buf_fixed[off], buf_fixed[off + 1], buf_fixed[off + 2])
    assert fixed_px != renderer.error
    assert fixed_px[1] > fixed_px[0] + 40


def test_capture_mask_gap_navigation_and_hover_chip_text():
    package = ModuleType("_capture_mask_gap_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    translations = {
        "capture.mask_status_masked": "Masked",
        "capture.mask_status_missing": "Missing mask",
        "capture.mask_status_none": "Not masked",
        "capture.mask_status_edited": "Edited",
        "capture.lane_lens1_short": "L1",
        "capture.lane_lens2_short": "L2",
    }
    fake_lf = SimpleNamespace(
        ui=SimpleNamespace(
            request_redraw=lambda: None,
            tr=lambda key: translations.get(key, key),
            PanelSpace=SimpleNamespace(
                SIDE_PANEL="SIDE_PANEL",
                BOTTOM_DOCK="BOTTOM_DOCK",
                FLOATING="FLOATING",
                MAIN_PANEL_TAB="MAIN_PANEL_TAB",
                SCENE_HEADER="SCENE_HEADER",
                STATUS_BAR="STATUS_BAR",
                VIEWPORT_OVERLAY="VIEWPORT_OVERLAY",
            ),
            PanelOption=SimpleNamespace(DEFAULT_CLOSED="DEFAULT_CLOSED", HIDE_HEADER="HIDE_HEADER", SELF_MANAGED="SELF_MANAGED"),
            PanelHeightMode=SimpleNamespace(FILL="FILL", CONTENT="CONTENT"),
        ),
        capture=SimpleNamespace(mask_any_nonzero=lambda m: bool(m)),
    )
    with patch.dict(sys.modules, {package.__name__: package, "lichtfeld": fake_lf}):
        ctrl_mod = importlib.import_module(f"{package.__name__}.capture.controller")
        tp_mod = importlib.import_module(f"{package.__name__}.capture.timeline_panel")

    studio = ctrl_mod.CaptureController.__new__(ctrl_mod.CaptureController)
    studio.source = object()
    studio.clips = []
    studio.frame = 0
    studio.playhead = 0.0
    studio.lens_count = 2
    studio.duration = 20.0
    studio.frame_times = [float(i) for i in range(21)]
    studio.mask_presets = {"operator": True}
    studio.sam_clip_enabled = {}
    studio.static_paint = [None, None]
    studio.clip_paint = {}
    studio.frame_add = {}
    studio.frame_erase = {(0, 2): True}
    studio.sam_single = {}
    studio.sam_points = {(1, 15): [(0.5, 0.5, True)]}
    studio.sam_boxes = {}
    studio._active_range_job = None
    studio.lanes_rev = 1
    studio.range_rev = 1
    studio.timeline_mode = "mask"
    studio.mask_review_span = lambda _index=None: (0, 21)

    cov_l0 = [{"frame": i, "time_s": float(i), "found": i not in (5, 6, 12)} for i in range(21)]
    cov_l1 = [{"frame": i, "time_s": float(i), "found": i not in (6, 7, 18)} for i in range(21)]
    studio.mask_range_jobs = {
        (0, 0): SimpleNamespace(coverage=lambda: cov_l0, mask_count=lambda: 18),
        (0, 1): SimpleNamespace(coverage=lambda: cov_l1, mask_count=lambda: 18),
    }

    # Overlapping L0 (5..6) and L1 (6..7) merge into one gap at 5.0; distinct gaps at 12.0 and 18.0.
    assert studio.mask_gap_times() == [5.0, 12.0, 18.0]
    assert (0, 2) in studio.per_frame_mask_keys()
    assert (1, 15) in studio.per_frame_mask_keys()

    studio.playhead = 0.0
    assert studio.next_mask_gap_time(+1) == 5.0
    studio.playhead = 5.0
    assert studio.next_mask_gap_time(+1) == 12.0
    studio.playhead = 18.0
    assert studio.next_mask_gap_time(+1) == 5.0  # wraps cleanly
    assert studio.next_mask_gap_time(-1) == 12.0
    studio.playhead = 5.0
    assert studio.next_mask_gap_time(-1) == 18.0  # wraps backward cleanly

    panel = tp_mod.CaptureTimelinePanel()
    text_gap, alert_gap = panel._mask_hover_text(studio, 5.0, half_window_s=0.1)
    assert alert_gap is True
    assert "L1: Missing mask" in text_gap and "L2: Masked" in text_gap

    text_edit, alert_edit = panel._mask_hover_text(studio, 2.0, half_window_s=0.1)
    assert alert_edit is False
    assert "L1: Masked (Edited)" in text_edit and "L2: Masked" in text_edit


def test_capture_frame_density_presets_per_clip_and_source_filtering(capture_timeline):
    modes = SimpleNamespace(ALL=0, EVERY_NTH=1, BY_DISTANCE=2, FPS=3, SHARPEST_IN_WINDOW=4)

    class _FakeRange:
        def __init__(self):
            self.in_time = 0.0
            self.out_time = 912.0
            self.excluded_spans = []
            self.density = modes.ALL
            self.clip_density = []
            self.clip_density_param = []
            self.every_n = 1
            self.min_distance_m = 0.5
            self.min_angle_deg = 15.0
            self.target_fps = 2.0

        def normalize(self, _dur):
            pass

    module = capture_timeline.controller_mod
    module.lf.capture = SimpleNamespace(CaptureDensityMode=modes, CaptureRange=_FakeRange)

    # 1) Single-source LiDAR MCAP at 2.0 Hz with odometry
    studio = module.CaptureController()
    studio.loading = False
    studio.source = object()
    studio.source_kind = "lidar_rig_mcap"
    studio.clips = []
    studio.density = "all"
    studio.duration = 912.0
    studio.frame_times = [i * 0.5 for i in range(1825)]
    studio.odometry = {"times_s": [0.0, 1.0, 2.0]}
    studio.capture_range = _FakeRange()
    studio.range_rev = 0
    studio.lanes_rev = 0
    studio.touch = Mock()

    assert studio.source_capture_fps() == pytest.approx(2.0, rel=1e-3)
    assert studio.show_fps_density_option("fps_0_25", 0.25) is True
    assert studio.show_fps_density_option("fps_0_5", 0.5) is True
    assert studio.show_fps_density_option("fps_1", 1.0) is True
    assert studio.show_fps_density_option("fps_2", 2.0) is False
    assert studio.show_fps_density_option("fps_10", 10.0) is False

    studio.set_density("every5")
    assert studio.capture_range.density == modes.EVERY_NTH
    assert studio.capture_range.every_n == 5
    assert studio.active_density == "every5"

    studio.set_density("dist_2")
    assert studio.capture_range.density == modes.BY_DISTANCE
    assert studio.capture_range.min_distance_m == pytest.approx(2.0)
    assert studio.active_density == "dist_2"

    studio.set_density("fps_0_5")
    assert studio.capture_range.density == modes.FPS
    assert studio.capture_range.target_fps == pytest.approx(0.5)
    assert studio.active_density == "fps_0_5"

    # 2) Image folder hides FPS options
    studio.source_kind = "image_folder"
    studio.set_density("all")
    assert studio.source_capture_fps() == 0.0
    assert studio.show_fps_density_option("fps_0_25", 0.25) is False

    # 3) Multi-clip video stores per-clip mode AND param independently
    studio.source_kind = "video"
    studio.odometry = None
    studio.clips = [
        {"start_frame": 0, "fps": 30.0},
        {"start_frame": 900, "fps": 30.0},
    ]
    active_idx = [0]
    studio.active_clip_index = lambda: active_idx[0]
    studio.capture_range = _FakeRange()

    assert studio.show_fps_density_option("fps_15", 15.0) is True
    studio.set_density("every4")
    assert studio.active_density == "every4"
    assert studio.capture_range.clip_density == [(0, modes.EVERY_NTH)]
    assert studio.capture_range.clip_density_param == [(0, 4.0)]

    active_idx[0] = 1
    assert studio.active_density == "all"
    studio.set_density("fps_5")
    assert studio.active_density == "fps_5"
    assert studio.capture_range.clip_density == [(0, modes.EVERY_NTH), (900, modes.FPS)]
    assert studio.capture_range.clip_density_param == [(0, 4.0), (900, 5.0)]
    copied = studio._copy_capture_range()
    assert copied.clip_density_param == [(0, 4.0), (900, 5.0)]

    # ByDistance is rejected for video clips without odometry
    studio.set_density("dist_1")
    assert studio.active_density == "fps_5"

    # Source-aware localized tooltips
    capture_timeline.controller_mod.get = lambda: studio
    studio.source_kind = "lidar_rig_mcap"
    assert "LiDAR" in capture_timeline.CaptureTimelinePanel._density_tooltip()
    studio.source_kind = "video"
    assert "visual SLAM" in capture_timeline.CaptureTimelinePanel._density_tooltip()
    studio.source_kind = "image_folder"
    assert "images" in capture_timeline.CaptureTimelinePanel._density_tooltip()


@pytest.mark.parametrize("prefix", ["rig_", "clip01_rig_"])
def test_capture_handoff_keeps_native_selected_cameras_after_trim(capture_timeline, monkeypatch, prefix):
    module = capture_timeline.controller_mod
    batch = Mock()
    single = Mock()
    monkeypatch.setattr(module.lf, "set_camera_training_flags", batch, raising=False)
    monkeypatch.setattr(module.lf, "set_camera_training_enabled", single, raising=False)

    studio = module.CaptureController.__new__(module.CaptureController)
    studio.extraction = SimpleNamespace(future=None)
    # The source runs at 25 fps, with a trim starting at 10 seconds.
    # SLAM assigns its emitted pairs independent indices starting at zero.
    studio.frame_times = [i / 25.0 for i in range(500)]
    studio.capture_range = SimpleNamespace(is_time_kept=lambda t, tol=0.0: t >= 10.0 - tol)
    studio.handoff_counts = {}
    studio.handoff_phase = "loading"
    studio.handoff_future = None
    studio.dataset_export_progress = None
    studio._handoff_scene_stale = lambda: False
    studio._scene_camera_names = lambda: [
        f"{prefix}{pair:012d}_lens{lens}.jpg" for pair in range(25) for lens in (1, 2)
    ]
    studio.touch = Mock()

    studio._poll_handoff()

    batch.assert_not_called()
    single.assert_not_called()
    assert studio.handoff_counts == {"cameras": 50, "disabled": 0}
    assert studio.handoff_phase == "settling"


def test_capture_handoff_keeps_camera_frustums_enabled_on_settle(capture_timeline, monkeypatch):
    module = capture_timeline.controller_mod
    settings = SimpleNamespace(
        show_camera_frustums=False,
        point_cloud_mode=True,
        show_grid=True,
        background_color=(0.0, 0.0, 0.0),
    )
    monkeypatch.setattr(module.lf, "get_render_settings", lambda: settings, raising=False)

    studio = module.CaptureController.__new__(module.CaptureController)
    studio.extraction = SimpleNamespace(future=None)
    studio.settle = {"t0": 0.0, "framed_at": None, "rechecked": False}
    studio.final_bounds = None
    studio.status = {5: "running"}
    studio.handoff_phase = "settling"
    studio._configure_lens_params_for_handoff = Mock()
    studio._set_iteration_budget = Mock()
    studio.loaded_bounds = Mock(return_value=None)
    studio.open_training_tab = Mock()
    studio.touch = Mock()

    studio._settle_view()

    assert settings.show_camera_frustums is True
    assert settings.point_cloud_mode is False
    assert studio.handoff_phase == "handed_off"
    assert studio.status[5] == "done"


def test_capture_expanded_preview_compacts_and_restores_bottom_dock_height(capture_timeline):
    dock_h = [480.0]
    calls = []
    capture_timeline.lf.ui.get_bottom_dock_height = lambda: dock_h[0]
    capture_timeline.lf.ui.set_bottom_dock_height = lambda h, ms=0: (dock_h.__setitem__(0, float(h)), calls.append((float(h), int(ms))))
    capture_timeline.lf.ui.get_ui_scale = lambda: 1.0

    studio = SimpleNamespace(
        timeline_mode="mask",
        loading=False,
        source=object(),
        clips=[],
        lens_count=2,
        frame=0,
        displayed=(0, None, None),
        odometry={"times_s": [0.0, 1.0]},
        request_frame_decode=Mock(),
        touch=Mock(),
    )
    capture_timeline.controller_mod.get = lambda: studio

    panel = capture_timeline.CaptureTimelinePanel()
    preview = SimpleNamespace(panorama=lambda: None)

    # Expanding shrinks a tall bottom dock down to a compact scrubber height so masking frames grow large.
    panel.attach_expanded_preview(preview)
    assert dock_h[0] == pytest.approx(220.0)
    assert calls[-1] == (220.0, 140)

    # Closing expanded preview restores the previous dock height cleanly.
    panel.detach_expanded_preview(preview, restore_view=True)
    assert dock_h[0] == pytest.approx(480.0)
    assert calls[-1] == (480.0, 140)

    # Motion lane is hidden in Mask mode (shown in Range/Match) so Mask coverage isn't pushed down.
    bindings = {}
    fake_model = SimpleNamespace(
        bind_func=lambda k, fn: bindings.__setitem__(k, fn),
        bind=lambda k, g, s=None: bindings.__setitem__(k, g),
        bind_event=lambda k, fn: None,
        get_handle=lambda: SimpleNamespace(dirty_all=lambda: None, request_update=lambda: None),
    )
    fake_ctx = SimpleNamespace(create_data_model=lambda _name: fake_model)
    panel.on_bind_model(fake_ctx)
    studio.timeline_mode = "mask"
    assert bindings["show_motion"]() is False
    studio.timeline_mode = "range"
    assert bindings["show_motion"]() is True
    studio.timeline_mode = "match"
    assert bindings["show_motion"]() is True


def test_capture_sam2_toggle_syncs_with_tools_and_expanded_preview(capture_timeline):
    ctrl_mod = capture_timeline.controller_mod
    mk_mod = capture_timeline.mk
    capture_timeline.lf.ui.tr = lambda k: k
    capture_timeline.lf.capture = SimpleNamespace(
        CaptureRange=lambda: SimpleNamespace(
            in_time=0.0,
            out_time=-1.0,
            excluded_spans=[],
            clip_density=[],
            clip_density_param=[],
            is_time_kept=lambda *_a, **_k: True,
        )
    )
    capture_timeline.lf.undo = SimpleNamespace(push=lambda *a, **k: None)

    ctrl = ctrl_mod.CaptureController()
    ctrl.source = object()
    ctrl.frame_count = 10
    ctrl.frame_times = [float(i) for i in range(10)]
    ctrl.lens_count = 2
    ctrl.stage = 3
    ctrl.timeline_mode = "mask"
    ctrl.slam_phase = "ready"
    ctrl._update_coverage = Mock()
    preview_handle = Mock()
    ctrl.preview_handle = preview_handle

    # Default state: SAM 2 unchecked and tool starts in paint (not stale "sam").
    assert ctrl.mask_presets["operator"] is False
    assert ctrl.mask_tool == "paint"
    assert ctrl.sam_enabled_for(0) is False
    assert mk_mod.effective_mask_tool(ctrl) == "paint"

    # Picking Point or Box enables SAM 2 and dirties expanded preview handle.
    ctrl.set_mask_tool("sam")
    assert ctrl.mask_presets["operator"] is True
    assert ctrl.sam_enabled_for(0) is True
    assert mk_mod.effective_mask_tool(ctrl) == "sam"
    assert preview_handle.dirty_all.called

    # Switching back to Brush with no SAM edits disables SAM 2 cleanly.
    ctrl.set_mask_tool("paint")
    assert ctrl.mask_presets["operator"] is False
    assert ctrl.sam_enabled_for(0) is False

    # Checking SAM 2 selects Point when no SAM edit exists yet.
    ctrl.set_mask_preset("operator", True)
    assert ctrl.mask_presets["operator"] is True
    assert ctrl.mask_tool == "sam"

    # With a SAM seed present, switching to Brush keeps SAM 2 enabled so tracked masks stay active.
    ctrl.sam_points[(0, 0)] = [(0.5, 0.5, True)]
    ctrl.sam_seeds[0] = (0, 0)
    ctrl.sam_single[(0, 0)] = SimpleNamespace(numel=16)
    ctrl.set_mask_tool("paint")
    assert ctrl.mask_presets["operator"] is True
    assert ctrl.can_track_mask_range() is True

    # Unchecking SAM 2 turns off Apply to range and switches SAM/Box tools back to Brush.
    ctrl.set_mask_tool("box")
    ctrl.set_mask_preset("operator", False)
    assert ctrl.mask_presets["operator"] is False
    assert ctrl.mask_tool == "paint"
    assert ctrl.can_track_mask_range() is False

    # Re-enabling SAM 2 and clearing SAM resets tool away from SAM/Box.
    ctrl.set_mask_preset("operator", True)
    ctrl.set_mask_tool("sam")
    ctrl.clear_sam()
    assert ctrl.mask_presets["operator"] is False
    assert ctrl.mask_tool == "paint"


def test_capture_static_and_frame_erase_clears_rim_and_sam_with_undo(capture_timeline):
    np = pytest.importorskip("numpy")
    ctrl_mod = capture_timeline.controller_mod
    mk_mod = capture_timeline.mk

    class FakeTensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=np.uint8)
            self.shape = self.arr.shape
            self.numel = int(self.arr.size)

        def clone(self):
            return FakeTensor(self.arr.copy())

    def stamp_brush(buf, x0, y0, x1, y1, radius, draw, _clip=None):
        h, w = buf.shape
        yy, xx = np.ogrid[:h, :w]
        mask = (xx - x1) ** 2 + (yy - y1) ** 2 <= radius * radius
        buf.arr[mask] = 255 if draw else 0

    def combine_valid(h, w, st, add, erase, op):
        valid = np.full((h, w), 255, dtype=np.uint8)
        if st is not None:
            valid[st.arr > 0] = 0
        if op is not None:
            valid[op.arr > 0] = 0
        if erase is not None:
            valid[erase.arr > 0] = 255
        if add is not None:
            valid[add.arr > 0] = 0
        return FakeTensor(valid)

    def combine_paint(h, w, st, add, erase):
        out = np.zeros((h, w), dtype=np.uint8)
        if st is not None:
            out[st.arr > 0] = 255
        if erase is not None:
            out[erase.arr > 0] = 0
        if add is not None:
            out[add.arr > 0] = 255
        return FakeTensor(out)

    def valid_to_masked(valid, h, w):
        return FakeTensor(np.where(valid.arr == 0, 255, 0))

    undo_stack = []
    capture_timeline.lf.ui.tr = lambda k: k
    capture_timeline.lf.Tensor = SimpleNamespace(
        zeros=lambda shape, dtype="uint8", device="cpu": FakeTensor(np.zeros(shape, dtype=np.uint8)),
        full=lambda shape, val, dtype="uint8", device="cpu": FakeTensor(np.full(shape, int(val), dtype=np.uint8)),
    )
    capture_timeline.lf.undo = SimpleNamespace(
        push=lambda _label, undo_fn, redo_fn, **_kw: undo_stack.append((undo_fn, redo_fn)),
    )
    spec_calls = {"static_mask": [], "static_unmask": [], "frame_mask": []}

    class FakeSpec:
        def set_lens_circle(self, *_a):
            pass

        def set_static_lens_mask(self, lens, mask):
            spec_calls["static_mask"].append((lens, mask.arr.copy()))

        def set_static_lens_unmask(self, lens, mask):
            spec_calls["static_unmask"].append((lens, mask.arr.copy()))

        def set_frame_mask(self, lens, frame, mask, replaces_static=False, unmask=None):
            spec_calls["frame_mask"].append(
                (lens, frame, mask.arr.copy(), unmask.arr.copy() if unmask is not None else None)
            )

        def set_frame_mask_path(self, *_a):
            pass

    capture_timeline.lf.capture = SimpleNamespace(
        CaptureRange=lambda: SimpleNamespace(clip_density=[], is_time_kept=lambda *_a, **_k: True),
        CaptureMaskSpec=FakeSpec,
        stamp_brush_segment=stamp_brush,
        combine_masks_to_valid_u8=combine_valid,
        combine_paint_masked_u8=combine_paint,
        valid_to_masked_u8=valid_to_masked,
        mask_any_nonzero=lambda t: bool(np.any(t.arr > 0)),
        mask_any_nonzero_u8=lambda t: bool(np.any(t.arr > 0)),
    )

    ctrl = ctrl_mod.CaptureController()
    ctrl.source = object()
    ctrl.frame_count = 4
    ctrl.frame_times = [0.0, 1.0, 2.0, 3.0]
    ctrl.lens_count = 1
    ctrl.stage = 3
    ctrl.timeline_mode = "mask"
    ctrl.slam_phase = "ready"
    ctrl.is_fisheye = True
    ctrl.mask_presets["rim"] = True
    ctrl.mask_presets["operator"] = True
    ctrl._lens_shape = lambda _lens: (16, 16)
    ctrl._update_coverage = Mock()

    rim = FakeTensor(np.zeros((16, 16), dtype=np.uint8))
    rim.arr[2:8, 2:8] = 255
    ctrl.occluders = [rim]

    sam = FakeTensor(np.zeros((16, 16), dtype=np.uint8))
    sam.arr[10:15, 10:15] = 255
    ctrl.sam_single[(0, 0)] = sam

    # All frames ("static") erase punches through BOTH Lens rim and SAM 2 on all frames.
    ctrl.paint_scope = "static"
    ctrl.mask_tool = "erase"
    ctrl.brush_px = 4.0
    ctrl.brush_start(0, 5.0 / 16.0, 5.0 / 16.0)
    ctrl.brush_end()
    ctrl.brush_start(0, 12.0 / 16.0, 12.0 / 16.0)
    ctrl.brush_end()

    eff_rim = ctrl.effective_occluder(0, 0)
    eff_sam = ctrl.sam_mask_for(0, 0)
    assert eff_rim.arr[5, 5] == 0
    assert eff_rim.arr[2, 2] == 255
    assert eff_sam.arr[12, 12] == 0
    assert ctrl.has_static_paint() is False  # erasing must NOT pretend the lens is fully painted!

    # Spec carries static_unmask so SLAM & export honor All-frames erase on rim & tracked SAM.
    ctrl.build_mask_spec()
    assert len(spec_calls["static_unmask"]) == 1
    assert spec_calls["static_unmask"][0][1][5, 5] == 255
    assert spec_calls["static_unmask"][0][1][12, 12] == 255
    # Static rim mask already subtracts static_erase.
    assert spec_calls["static_mask"][0][1][5, 5] == 255  # 255 = valid (unmasked)

    # Undo restores static_erase cleanly; clear_paint removes it too.
    undo_stack[-1][0]()
    assert ctrl.sam_mask_for(0, 0).arr[12, 12] == 255
    ctrl.clear_paint()
    assert ctrl.effective_occluder(0, 0).arr[5, 5] == 255

    # This frame ("frame") erase ALSO erases Lens rim (rim is applied before frame_erase).
    ctrl.paint_scope = "frame"
    ctrl.frame = 1
    ctrl.brush_start(0, 5.0 / 16.0, 5.0 / 16.0)
    ctrl.brush_end()
    assert ctrl.effective_occluder(0, 1).arr[5, 5] == 0
    assert ctrl.effective_occluder(0, 2).arr[5, 5] == 255
    spec_calls["frame_mask"].clear()
    ctrl.build_mask_spec()
    frame1_masks = [(m, u) for lens, frame, m, u in spec_calls["frame_mask"] if lens == 0 and frame == 1]
    assert len(frame1_masks) == 1
    assert frame1_masks[0][0][5, 5] == 255  # valid (erased)
    assert frame1_masks[0][0][2, 2] == 0    # masked (untouched rim)
    assert frame1_masks[0][1] is not None
    assert frame1_masks[0][1][5, 5] == 255  # per-frame unmask carries the erased pixels


def test_capture_timeline_close_tab_syncs_and_recovers(capture_timeline):
    ctrl_mod = capture_timeline.controller_mod
    dock_state = {"enabled": True, "collapsed": False, "active": "lfs.capture_timeline"}
    ui = capture_timeline.lf.ui
    ui.Panel = object
    ui.PanelSpace = SimpleNamespace(VIEWPORT_OVERLAY=0)
    ui.tr = lambda k: "Capture Timeline" if k == "capture.timeline_label" else k
    ui.is_panel_enabled = lambda pid: dock_state["enabled"] if pid == "lfs.capture_timeline" else False
    ui.set_panel_enabled = lambda pid, val: dock_state.__setitem__("enabled", bool(val)) if pid == "lfs.capture_timeline" else None
    ui.is_bottom_dock_collapsed = lambda: dock_state["collapsed"]
    ui.set_bottom_dock_collapsed = lambda val: dock_state.__setitem__("collapsed", bool(val))
    ui.activate_bottom_dock_tab = lambda pid: dock_state.__setitem__("active", pid)
    capture_timeline.lf.capture = SimpleNamespace(
        CaptureRange=lambda: SimpleNamespace(
            in_time=0.0,
            out_time=-1.0,
            excluded_spans=[],
            clip_density=[],
            clip_density_param=[],
            is_time_kept=lambda *_a, **_k: True,
        )
    )
    capture_timeline.lf.keymap = SimpleNamespace(
        Action=SimpleNamespace(CAPTURE_TOGGLE_TIMELINE=1),
        ToolMode=SimpleNamespace(CAPTURE=2),
        get_trigger_description=lambda _a, _m: "T",
    )

    package = ModuleType("_capture_close_recover_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "src/python/lfs_plugins")]
    with patch.dict(sys.modules, {
        package.__name__: package,
        "lichtfeld": capture_timeline.lf,
    }):
        hud_mod = importlib.import_module(f"{package.__name__}.capture.hud_overlay")
    hud_mod.controller_mod = ctrl_mod
    hud_mod.lf = capture_timeline.lf

    ctrl = ctrl_mod.CaptureController()
    ctrl.capture_path = "demo_capture"
    ctrl.source = SimpleNamespace(select_frames=lambda _r: [0, 1, 2])
    ctrl.frame_count = 3
    ctrl.frame_times = [0.0, 1.0, 2.0]
    ctrl.stage = 3
    ctrl.timeline_mode = "mask"
    ctrl.status = {1: "done", 2: "ready", 3: "ready", 4: "ready", 5: "locked"}
    ctrl.touch = Mock()
    ctrl_mod.get = lambda: ctrl

    panel = capture_timeline.CaptureTimelinePanel()

    # Simulate clicking the close 'x' button on the Capture Timeline bottom-dock tab.
    # C++ disables lfs.capture_timeline WITHOUT setting bottom_dock_collapsed=True.
    dock_state["enabled"] = False
    panel.on_visibility_changed(False)

    assert ctrl.timeline_visible is False
    assert ctrl.timeline_is_visible() is False
    assert ctrl.touch.called

    # Viewport HUD immediately shows the bottom-center recovery pill even though collapsed==False.
    hud = hud_mod.CaptureHudOverlay()
    colors = dict.fromkeys(("border", "primary", "text", "text_dim"), (1, 1, 1))
    ctrl.palette = lambda: colors
    drawn = []
    fake_ui = SimpleNamespace(
        get_viewport_pos=lambda: (0, 0),
        get_viewport_size=lambda: (800, 600),
        calc_text_size=lambda text: (len(text) * 8.0, 16.0),
        draw_rect_rounded_filled=lambda *_a: None,
        draw_rect_rounded=lambda *_a: None,
        draw_text=lambda _x, _y, text, _c: drawn.append(text),
    )
    hud.draw(fake_ui)
    assert any("Capture Timeline" in t and "T" in t for t in drawn)

    # First press of T / toggle_timeline immediately restores the closed tab (not a no-op!).
    ctrl._last_toggle = 0.0
    ctrl.toggle_timeline()
    assert dock_state["enabled"] is True
    assert dock_state["collapsed"] is False
    assert dock_state["active"] == "lfs.capture_timeline"
    assert ctrl.timeline_is_visible() is True

    # Closing again and clicking Stage 3 ("Mask") in Capture Rail also brings Capture Timeline back.
    dock_state["enabled"] = False
    panel.on_visibility_changed(False)
    assert ctrl.timeline_is_visible() is False
    ctrl.open_stage(3)
    assert dock_state["enabled"] is True
    assert dock_state["collapsed"] is False
    assert ctrl.timeline_is_visible() is True


@pytest.mark.parametrize("stage", [2, "export"])
@pytest.mark.parametrize("accepted", [True, False])
def test_extractor_switch_clip_seeks_only_after_selection(capture_timeline, stage, accepted):
    module = capture_timeline
    panel = module.FrameExtractorTimelinePanel()
    panel._scrub_to = Mock()
    state = SimpleNamespace(
        stage=module.controller_mod.OUTPUT if stage == "export" else stage,
        loading=False, timeline_mode="range",
        clips=[{"start_time": 0.0}, {"start_time": 2.5}],
        active_clip_index=lambda: 0,
        extraction=SimpleNamespace(enabled=True, select_clip=Mock(return_value=accepted)),
    )

    panel._switch_clip(state, 1)

    state.extraction.select_clip.assert_called_once_with(state, 1)
    if accepted:
        panel._scrub_to.assert_called_once_with(state, 2.5)
    else:
        panel._scrub_to.assert_not_called()
