# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for per-camera static mask UI in Capture Stage 3 and Training Panel."""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]


class _FakeRange:
    def __init__(self, in_time: float = 0.0, out_time: float = 100.0):
        self.in_time = in_time
        self.out_time = out_time
        self.clip_density = []

    def is_time_kept(self, t: float, eps: float = 0.0) -> bool:
        return (self.in_time - eps) <= float(t) <= (self.out_time + eps)


class _FakeElement:
    def __init__(self, elem_id: str = ""):
        self.id = elem_id
        self.rml = ""
        self.listeners: dict[str, list] = {}
        self._children: dict[str, _FakeElement] = {}

    def set_inner_rml(self, html: str) -> None:
        self.rml = html
        self._children.clear()
        import re
        for match in re.finditer(r'id="([^"]+)"', html):
            cid = match.group(1)
            self._children[cid] = _FakeElement(cid)

    def add_event_listener(self, event: str, cb) -> None:
        self.listeners.setdefault(event, []).append(cb)

    def click(self) -> None:
        for cb in self.listeners.get("click", ()):
            cb(SimpleNamespace(stop_propagation=lambda: None))


class _FakeDoc:
    def __init__(self, container_id: str):
        self.container = _FakeElement(container_id)

    def get_element_by_id(self, elem_id: str):
        if elem_id == self.container.id:
            return self.container
        return self.container._children.get(elem_id)


@pytest.fixture
def capture_env():
    package = ModuleType("_capture_cam_mask_test")
    package.__path__ = [str(ROOT / "src" / "python" / "lfs_plugins")]
    undo_stack: list[tuple] = []
    redo_stack: list[tuple] = []

    def push_undo(label, undo_fn, redo_fn, **_kwargs):
        undo_stack.append((str(label), undo_fn, redo_fn))
        redo_stack.clear()

    def do_undo():
        label, undo_fn, redo_fn = undo_stack.pop()
        undo_fn()
        redo_stack.append((label, undo_fn, redo_fn))

    def do_redo():
        label, undo_fn, redo_fn = redo_stack.pop()
        redo_fn()
        undo_stack.append((label, undo_fn, redo_fn))

    fake_lf = SimpleNamespace(
        has_scene=lambda: True,
        get_scene=lambda: SimpleNamespace(get_nodes=lambda: []),
        get_render_settings=lambda: None,
        optimization_params=lambda: SimpleNamespace(has_params=lambda: False),
        load_file=Mock(),
        log=SimpleNamespace(info=Mock(), warn=Mock()),
        keymap=SimpleNamespace(
            Action=SimpleNamespace(
                CAPTURE_TOGGLE_TIMELINE="CAPTURE_TOGGLE_TIMELINE",
                UNDO="UNDO",
                REDO="REDO",
                CAPTURE_TOGGLE_MASK_OVERLAY="CAPTURE_TOGGLE_MASK_OVERLAY",
                CAPTURE_MASK_BRUSH="CAPTURE_MASK_BRUSH",
                CAPTURE_MASK_ERASE="CAPTURE_MASK_ERASE",
                CAPTURE_EXCLUDE_SPAN="CAPTURE_EXCLUDE_SPAN",
            )
        ),
        undo=SimpleNamespace(
            push=push_undo,
            undo=do_undo,
            redo=do_redo,
            can_undo=lambda: bool(undo_stack),
            can_redo=lambda: bool(redo_stack),
            get_undo_name=lambda: undo_stack[-1][0] if undo_stack else "",
            get_redo_name=lambda: redo_stack[-1][0] if redo_stack else "",
        ),
        slam=SimpleNamespace(
            _scene_epoch=lambda: 1,
            _resolve_rig_calibration=lambda *_: {},
            _validate_work_directory=lambda *_: None,
            Session=Mock(),
            ScenePublisher=Mock(),
        ),
        ui=SimpleNamespace(
            Panel=object,
            PanelSpace=SimpleNamespace(VIEWPORT_OVERLAY=0, SIDE_PANEL=1),
            request_redraw=lambda: None,
            tr=lambda key: key,
            get_current_language=lambda: "en",
            open_folder_dialog=Mock(return_value=""),
            open_image_dialog=Mock(return_value=""),
            confirm_dialog=Mock(),
            set_main_panel_active_tab=Mock(),
        ),
        capture=SimpleNamespace(
            CaptureRange=_FakeRange,
            load_static_mask_valid_u8=Mock(return_value=SimpleNamespace(shape=(24, 32), numel=768)),
            valid_to_masked_u8=Mock(return_value=SimpleNamespace(shape=(24, 32), numel=768)),
            combine_paint_masked_u8=Mock(side_effect=lambda h, w, a, b, c: a or b),
            mask_any_nonzero=Mock(side_effect=lambda t: t is not None),
            mask_coverage=Mock(return_value={"masked": 0.1, "rim": 0.0, "paint": 0.1, "sam": 0.0}),
        ),
    )
    modules = {
        package.__name__: package,
        f"{package.__name__}.panels": SimpleNamespace(panel_class=lambda _: lambda cls: cls),
        f"{package.__name__}.types": SimpleNamespace(Panel=object),
        "lichtfeld": fake_lf,
    }
    with patch.dict(sys.modules, modules):
        ctrl_mod = importlib.import_module(f"{package.__name__}.capture.controller")
        rail_mod = importlib.import_module(f"{package.__name__}.capture.rail_panel")
        yield SimpleNamespace(
            controller=ctrl_mod,
            rail=rail_mod,
            lf=fake_lf,
            undo=do_undo,
            redo=do_redo,
        )


def test_capture_stage3_per_lens_static_masks_and_undo_redo(capture_env, tmp_path):
    st = capture_env.controller.CaptureController()
    try:
        st.source = object()
        st.capture_path = str(tmp_path / "tata.osv")
        st.lens_count = 2
        st.lenses = [{"width": 32, "height": 24}, {"width": 32, "height": 24}]
        st.stage = 3

        mask0_a = tmp_path / "lens1_a.png"
        mask0_b = tmp_path / "lens1_b.png"
        mask1_a = tmp_path / "lens2_a.png"
        for p in (mask0_a, mask0_b, mask1_a):
            p.write_bytes(b"PNG")

        assert st.add_lens_static_mask(0, str(mask0_a)) is True
        assert st.add_lens_static_mask(0, str(mask0_b)) is True
        assert st.add_lens_static_mask(1, str(mask1_a)) is True
        assert len(st.lens_static_mask_paths(0)) == 2
        assert len(st.lens_static_mask_paths(1)) == 1
        assert st.has_any_mask() is True
        assert st.has_frame_mask(0) is False
        assert st.user_paint(0, 0, include_external=True) is not None
        assert str(mask0_a) in st._protected_source_paths()
        assert str(mask1_a) in st._protected_source_paths()

        # build_mask_spec attaches each lens's static masks additively.
        fake_spec = SimpleNamespace(add_static_lens_mask_file=Mock(return_value=True))
        with patch.object(capture_env.controller.mk, "build_capture_mask_spec", return_value=fake_spec):
            st.build_mask_spec()
        assert fake_spec.add_static_lens_mask_file.call_args_list == [
            ((0, str(mask0_a)),),
            ((0, str(mask0_b)),),
            ((1, str(mask1_a)),),
        ]

        # Rail panel renders per-lens groups with Add and Remove buttons wired to controller.
        doc = _FakeDoc("cs-camera-masks")
        with patch.object(capture_env.controller, "get", return_value=st):
            capture_env.rail.CaptureRailPanel._build_camera_masks(doc, doc.container, st, locked=False)
            assert "lens1_a.png" in doc.container.rml
            assert "lens2_a.png" in doc.container.rml
            rm_btn = doc.get_element_by_id("cs-cam-mask-rm-0-0")
            assert rm_btn is not None
            rm_btn.click()
        assert st.lens_static_mask_paths(0) == [str(mask0_b)]

        # Undo remove -> restores mask0_a; clear_all -> add mask0_b -> undo -> undo restores prior masks.
        capture_env.undo()
        assert st.lens_static_mask_paths(0) == [str(mask0_a), str(mask0_b)]
        st.clear_all_masks()
        assert st.lens_static_mask_paths(0) == []
        assert st.lens_static_mask_paths(1) == []
        assert st.add_lens_static_mask(0, str(mask0_b)) is True
        capture_env.undo()
        assert st.lens_static_mask_paths(0) == []
        capture_env.undo()
        assert st.lens_static_mask_paths(0) == [str(mask0_a), str(mask0_b)]
        assert st.lens_static_mask_paths(1) == [str(mask1_a)]
    finally:
        st.pool.shutdown(wait=True)
        st._scrub_pool.shutdown(wait=True)


def test_capture_mixed_and_sequential_dropped_masks_preserve_lens_order(capture_env, tmp_path):
    st = capture_env.controller.CaptureController()
    try:
        st.source = object()
        st.lens_count = 2
        st.lenses = [{"width": 32, "height": 24}, {"width": 32, "height": 24}]

        mask_file = tmp_path / "lens0.png"
        mask_file.write_bytes(b"PNG")
        mask_dir = tmp_path / "lens1_masks"
        mask_dir.mkdir()

        # Mixed multi-drop preserves exact slot order: lens 0 = file, lens 1 = directory.
        st._ingest_dropped_mask_paths([str(mask_file), str(mask_dir)])
        assert st.lens_static_mask_paths(0) == [str(mask_file)]
        assert st.dropped_mask_dirs == {1: [str(mask_dir)]}

        fake_spec = SimpleNamespace(
            add_static_lens_mask_file=Mock(return_value=True),
            load_mask_directory=Mock(return_value=5),
        )
        with patch.object(capture_env.controller.mk, "build_capture_mask_spec", return_value=fake_spec):
            st.build_mask_spec()
        fake_spec.add_static_lens_mask_file.assert_called_once_with(0, str(mask_file))
        fake_spec.load_mask_directory.assert_called_once_with(1, str(mask_dir))

        # Empty or failing mask directory must fail loudly in build_mask_spec().
        empty_spec = SimpleNamespace(
            add_static_lens_mask_file=Mock(return_value=True),
            load_mask_directory=Mock(return_value=0),
        )
        with patch.object(capture_env.controller.mk, "build_capture_mask_spec", return_value=empty_spec):
            with pytest.raises(RuntimeError):
                st.build_mask_spec()

        # Sequential single-file drops fill lens 0, then lens 1; interactive drop is undoable independently.
        st.lens_static_masks.clear()
        st.dropped_mask_dirs.clear()
        st.dropped_mask_paths.clear()
        f1 = tmp_path / "first.png"
        f2 = tmp_path / "second.png"
        f1.write_bytes(b"PNG")
        f2.write_bytes(b"PNG")
        assert st.add_lens_static_mask(0, str(f1)) is True
        st._ingest_dropped_mask_paths([str(f2)], record_undo=True)
        assert st.lens_static_mask_paths(0) == [str(f1)]
        assert st.lens_static_mask_paths(1) == [str(f2)]
        capture_env.undo()
        assert st.lens_static_mask_paths(0) == [str(f1)]
        assert st.lens_static_mask_paths(1) == []
        capture_env.redo()
        assert st.lens_static_mask_paths(1) == [str(f2)]

        # Calibrated multi-camera rig (preview lens_count == 1, 2 calibrated cameras) exposes both targets.
        st.lens_count = 1
        st.calibration_info = {"cameras": ["cam_left", "cam_right"]}
        st.lens_static_masks.clear()
        st.dropped_mask_dirs.clear()
        st.dropped_mask_paths.clear()
        assert st.mask_target_count() == 2
        assert st.mask_target_label(0) == "cam_left"
        assert st.mask_target_label(1) == "cam_right"
        st._ingest_dropped_mask_paths([str(f1), str(f2)], record_undo=False)
        assert st.lens_static_mask_paths(0) == [str(f1)]
        assert st.lens_static_mask_paths(1) == [str(f2)]
        doc = _FakeDoc("cs-camera-masks")
        with patch.object(capture_env.controller, "get", return_value=st):
            capture_env.rail.CaptureRailPanel._build_camera_masks(doc, doc.container, st, locked=False)
            assert "cam_left" in doc.container.rml
            assert "cam_right" in doc.container.rml
    finally:
        st.pool.shutdown(wait=True)
        st._scrub_pool.shutdown(wait=True)


def test_capture_static_masks_preserved_on_video_edits_and_fail_loudly_when_missing(capture_env, tmp_path):
    st = capture_env.controller.CaptureController()
    try:
        st.source = SimpleNamespace(clip_index_for_frame=lambda _f: 0)
        st.source_kind = "video"
        st.lens_count = 2
        st.lenses = [{"width": 32, "height": 24}, {"width": 32, "height": 24}]
        v0 = str(tmp_path / "a.mp4")
        v1 = str(tmp_path / "b.mp4")
        st.clips = [{"path": v0}, {"path": v1}]
        st.video_paths = [v0, v1]
        mask_p = tmp_path / "static.png"
        mask_p.write_bytes(b"PNG")

        assert st.add_lens_static_mask(1, str(mask_p)) is True

        # Preview cache hits while file is unchanged, then invalidates when the file on disk is updated,
        # updating the outer well signature and retaining only the latest entry per lens.
        sig_before = st.external_static_mask_signature(1)
        capture_env.lf.capture.load_static_mask_valid_u8.reset_mock()
        assert st.external_static_masked(1) is not None
        assert st.external_static_masked(1) is not None
        assert capture_env.lf.capture.load_static_mask_valid_u8.call_count == 0
        mask_p.write_bytes(b"PNG_UPDATED_BYTES")
        os.utime(mask_p, (mask_p.stat().st_atime, mask_p.stat().st_mtime + 2))
        assert st.external_static_mask_signature(1) != sig_before
        assert st.external_static_masked(1) is not None
        assert capture_env.lf.capture.load_static_mask_valid_u8.call_count == 1
        assert len(st._static_mask_preview_cache) == 1

        # _confirm_source_change treats lens_static_masks as unsaved edits.
        action = Mock()
        st._confirm_source_change(action)
        action.assert_not_called()
        capture_env.lf.ui.confirm_dialog.assert_called_once()

        # append_videos preserves open() signature cleanly without extra kwargs.
        open_spy = Mock()
        st.open = open_spy
        st.append_videos([str(tmp_path / "c.mp4")])
        assert open_spy.call_args.kwargs == {
            "calibration_path": "",
            "mask_paths": [],
            "video_paths_only": True,
        }

        # Deleted static mask file fails build_mask_spec and surfaces error in start_slam().
        mask_p.unlink()
        st._project_blocks_capture = lambda **_kw: False
        st.auto_operator_mask = False
        fake_spec = SimpleNamespace(add_static_lens_mask_file=Mock(return_value=True))
        with patch.object(capture_env.controller.mk, "build_capture_mask_spec", return_value=fake_spec):
            with pytest.raises(RuntimeError):
                st.build_mask_spec()
            st.error = ""
            st.start_slam()
            assert st.error
            assert st.session is None
    finally:
        st.pool.shutdown(wait=True)
        st._scrub_pool.shutdown(wait=True)


def test_training_panel_per_camera_masks_ui_and_steady_state_gating(tmp_path):
    package = ModuleType("_training_cam_masks_test")
    package.__path__ = [str(ROOT / "src" / "python" / "lfs_plugins")]

    masks_state: list[dict[str, str]] = []
    mask_file = str(tmp_path / "cam0_mask.png")
    groups_reads = [0]

    class _FakeDatasetParams:
        data_path = str(tmp_path)

        @property
        def camera_groups(self):
            groups_reads[0] += 1
            return [
                {"key": "cam0", "width": 1920, "height": 1080, "image_count": 20, "is_folder": True},
                {"key": "cam1", "width": 1920, "height": 1080, "image_count": 15, "is_folder": True},
            ]

        def has_params(self):
            return True

        def can_edit(self):
            return True

        @property
        def camera_masks(self):
            return list(masks_state)

        def add_camera_mask(self, camera: str, file: str):
            if file.endswith("bad.png"):
                raise ValueError("Camera mask 'bad.png' is 16x16 but image is 1920x1080")
            masks_state.append({"camera": camera, "file": file, "spec": f"{camera}:{file}" if camera else file})

        def remove_camera_mask(self, index: int):
            del masks_state[index]

    dp = _FakeDatasetParams()
    scene_gen = SimpleNamespace(value=1)
    lang_gen = SimpleNamespace(value=1)
    fake_lf = SimpleNamespace(
        dataset_params=lambda: dp,
        optimization_params=lambda: SimpleNamespace(has_params=lambda: False),
        ui=SimpleNamespace(
            PanelSpace=SimpleNamespace(MAIN_PANEL_TAB=0),
            PanelHeightMode=SimpleNamespace(FILL=0),
            tr=lambda key: {
                "training_params.camera_masks_all": "All cameras",
                "training_params.camera_masks_camera_id": "Camera {id}",
                "training_params.camera_masks_count": "{count} active",
                "training_params.camera_masks_add": "Add…",
                "training_params.camera_masks_remove": "Remove mask",
                "training_params.camera_masks_images": "{count} images",
                "training.value.none": "None",
            }.get(key, key),
            open_image_dialog=Mock(return_value=mask_file),
        ),
    )

    with patch.dict(
        sys.modules,
        {
            package.__name__: package,
            f"{package.__name__}.types": SimpleNamespace(Panel=object),
            f"{package.__name__}.panels": SimpleNamespace(panel_class=lambda _: lambda cls: cls),
            f"{package.__name__}.ui": SimpleNamespace(
                RuntimeState=SimpleNamespace(language_generation=lang_gen, scene_generation=scene_gen),
                PanelStateBinding=object,
            ),
            f"{package.__name__}.rml_widgets": SimpleNamespace(EscapeRevertController=lambda: None),
            f"{package.__name__}.default_reset": SimpleNamespace(LabelDefaultReset=lambda *_: None, values_match=lambda a, b: a == b),
            f"{package.__name__}.property_view": SimpleNamespace(parse_number=float),
            f"{package.__name__}.scrub_fields": SimpleNamespace(ScrubFieldController=lambda *_: None, ScrubFieldSpec=lambda *_: None),
            f"{package.__name__}.training_confirm": SimpleNamespace(
                _invoke_project_save_as=None,
                _project_has_path=None,
                _save_titled_project=None,
                _schedule_once_project_bound=None,
                confirm_discard_work_then=None,
            ),
            f"{package.__name__}.utils": SimpleNamespace(refresh_scene_sidecars=None),
            "lichtfeld": fake_lf,
        },
    ):
        tp_mod = importlib.import_module(f"{package.__name__}.training_panel")
        panel = object.__new__(tp_mod.TrainingPanel)
        panel._handle = SimpleNamespace(dirty=Mock(), dirty_all=Mock())
        panel._pv_bindings = ()
        panel._last_camera_masks_sig = None
        panel._last_camera_masks_gate = None
        panel._camera_masks_revision = 0
        panel._cached_camera_groups_key = None
        panel._cached_camera_groups = []
        panel._camera_masks_error = ""
        doc = _FakeDoc("training-camera-masks-list")
        panel._doc = doc

        assert panel._update_camera_masks(doc) is True
        assert groups_reads[0] == 1
        assert "All cameras" in doc.container.rml
        assert "cam0" in doc.container.rml
        assert "cam1" in doc.container.rml

        # Steady-state ticks must not touch camera_groups at all.
        assert panel._update_camera_masks(doc) is False
        assert panel._update_camera_masks(doc) is False
        assert groups_reads[0] == 1

        # Click Add on cam0 (index 1, after "All cameras" at index 0).
        doc.get_element_by_id("training-cam-mask-add-1").click()
        assert masks_state == [{"camera": "cam0", "file": mask_file, "spec": f"cam0:{mask_file}"}]
        assert "cam0_mask.png" in doc.container.rml
        assert panel._camera_masks_error == ""

        # Validation errors surface cleanly in camera_masks_error.
        fake_lf.ui.open_image_dialog.return_value = str(tmp_path / "bad.png")
        doc.get_element_by_id("training-cam-mask-add-2").click()
        assert "16x16" in panel._camera_masks_error

        # Click remove button on cam0 mask.
        doc.get_element_by_id("training-cam-mask-rm-0").click()
        assert masks_state == []
        assert panel._camera_masks_error == ""

        # Remounting into a fresh document (even with unchanged scene/language generation) rebuilds rows.
        fresh_doc = _FakeDoc("training-camera-masks-list")
        panel._last_camera_masks_sig = None
        panel._doc = fresh_doc
        assert panel._update_camera_masks(fresh_doc) is True
        assert "cam0" in fresh_doc.container.rml
        assert "cam1" in fresh_doc.container.rml


def test_capture_round3_calibrated_reorder_preview_guards_and_conflicts(capture_env, tmp_path):
    st = capture_env.controller.CaptureController()
    try:
        v_left = str(tmp_path / "left.mp4")
        v_right = str(tmp_path / "right.mp4")
        m_left = tmp_path / "left_mask.png"
        m_right = tmp_path / "right_mask.png"
        m_left.write_bytes(b"PNG_LEFT")
        m_right.write_bytes(b"PNG_RIGHT")

        # 1. P1.4: Reordering calibrated named rig preserves mask ownership by camera identity.
        st.source = SimpleNamespace(clip_index_for_frame=lambda f: 0 if f < 10 else 1)
        st.capture_path = v_left
        st.source_kind = "video"
        st.lens_count = 1
        st.lenses = [{"width": 32, "height": 24}]
        st.clips = [
            {"path": v_left, "start_frame": 0, "frame_count": 10},
            {"path": v_right, "start_frame": 10, "frame_count": 10},
        ]
        st.video_paths = [v_left, v_right]
        st.calibration_info = {"cameras": ["left", "right"], "positional": False}
        assert st.add_lens_static_mask(0, str(m_left)) is True
        assert st.add_lens_static_mask(1, str(m_right)) is True

        captured = st._capture_preserved_external_masks()
        st.clips = [
            {"path": v_right, "start_frame": 0, "frame_count": 10},
            {"path": v_left, "start_frame": 10, "frame_count": 10},
        ]
        st.video_paths = [v_right, v_left]
        st.calibration_info = {"cameras": ["right", "left"], "positional": False}
        st._restore_preserved_external_masks(captured)
        assert st.lens_static_masks == {0: [str(m_right)], 1: [str(m_left)]}

        # Positional calibration follows video path identity when reordered.
        st.calibration_info = {"cameras": ["cam0", "cam1"], "positional": True}
        pos_captured = st._capture_preserved_external_masks()
        st.clips = [
            {"path": v_left, "start_frame": 0, "frame_count": 10},
            {"path": v_right, "start_frame": 10, "frame_count": 10},
        ]
        st.video_paths = [v_left, v_right]
        st._restore_preserved_external_masks(pos_captured)
        assert st.lens_static_masks == {0: [str(m_left)], 1: [str(m_right)]}

        # 2. P2.2: Calibrated multi-video preview resolves external mask from frame's clip target.
        sig_clip0 = st.external_static_mask_signature(0, 2)
        sig_clip1 = st.external_static_mask_signature(0, 15)
        assert sig_clip0 != sig_clip1
        assert sig_clip0[0] == 0
        assert sig_clip1[0] == 1
        capture_env.lf.capture.load_static_mask_valid_u8.reset_mock()
        st._static_mask_preview_cache.clear()
        st.external_static_masked(0, 2)
        assert capture_env.lf.capture.load_static_mask_valid_u8.call_args.args == (str(m_left),)
        st.external_static_masked(0, 15)
        assert capture_env.lf.capture.load_static_mask_valid_u8.call_args.args == (str(m_right),)

        # 3. P2.1: Rail panel msig updates when calibrated camera 1's masks change.
        panel = object.__new__(capture_env.rail.CaptureRailPanel)
        panel._camera_masks_sig = None
        panel._clips_sig = None
        panel._recent_rows = None
        panel._shelf_built = False
        panel._thumb_path = ""
        panel._build_camera_masks = Mock()
        panel._end_clip_drag = Mock()
        st.stage = 3
        doc = _FakeDoc("cs-camera-masks")
        with patch.object(capture_env.controller, "get", return_value=st):
            panel.on_update(doc)
            assert panel._build_camera_masks.call_count == 1
            st.remove_lens_static_mask(1, str(m_right))
            panel.on_update(doc)
            assert panel._build_camera_masks.call_count == 2

        # 4. P2.3: Auxiliary mask drop is rejected when SLAM is already done or masks are locked.
        st.slam_phase = "done"
        st.error = ""
        st.open("", mask_paths=[str(m_right)])
        assert st.error == "capture.err_source_busy"
        assert st.lens_static_mask_paths(1) == []
        st.slam_phase = "ready"

        # 5. P2.4: Missing dropped mask path is preserved with error and blocks build_mask_spec().
        missing = tmp_path / "does_not_exist.png"
        st.error = ""
        st._ingest_dropped_mask_paths([str(missing)], record_undo=False)
        assert st.error
        assert str(missing) in st.lens_static_mask_paths(1)
        fake_spec = SimpleNamespace(
            add_static_lens_mask_file=Mock(return_value=True),
            load_mask_directory=Mock(return_value=4),
        )
        with patch.object(capture_env.controller.mk, "build_capture_mask_spec", return_value=fake_spec):
            with pytest.raises(RuntimeError):
                st.build_mask_spec()
        st.remove_lens_static_mask(1, str(missing))

        # 6. P2.7 + P2.5: Conflicting mask directories fail loudly AND are individually removable from rail UI.
        d1 = tmp_path / "dir_a"
        d2 = tmp_path / "dir_b"
        d1.mkdir()
        d2.mkdir()
        st.lens_count = 1
        st.calibration_info = {}
        st.dropped_mask_dirs.clear()
        st.dropped_mask_paths.clear()
        st.error = ""
        st._ingest_dropped_mask_paths([str(d1), str(d2)], record_undo=False)
        assert st.error
        with patch.object(capture_env.controller.mk, "build_capture_mask_spec", return_value=fake_spec):
            with pytest.raises(RuntimeError):
                st.build_mask_spec()
        dir_doc = _FakeDoc("cs-camera-masks")
        with patch.object(capture_env.controller, "get", return_value=st):
            capture_env.rail.CaptureRailPanel._build_camera_masks(dir_doc, dir_doc.container, st, locked=False)
            assert "dir_a/" in dir_doc.container.rml
            assert "dir_b/" in dir_doc.container.rml
            rm_dir_btn = dir_doc.get_element_by_id("cs-cam-mask-dir-rm-0-1")
            assert rm_dir_btn is not None
            rm_dir_btn.click()
        assert st.lens_mask_dir_paths(0) == [str(d1)]
        assert st.error == ""
        with patch.object(capture_env.controller.mk, "build_capture_mask_spec", return_value=fake_spec):
            st.build_mask_spec()
        fake_spec.load_mask_directory.assert_called_once_with(0, str(d1))
    finally:
        st.pool.shutdown(wait=True)
        st._scrub_pool.shutdown(wait=True)


def test_capture_round4_calibration_reconciliation_stashing_and_empty_drop(capture_env, tmp_path):
    st = capture_env.controller.CaptureController()
    try:
        v_a = str(tmp_path / "a.mp4")
        v_b = str(tmp_path / "b.mp4")
        v_c = str(tmp_path / "c.mp4")
        m_a = tmp_path / "a.png"
        m_b = tmp_path / "b.png"
        m_c = tmp_path / "c.png"
        for p in (m_a, m_b, m_c):
            p.write_bytes(b"PNG")

        # 1. P2.6: Mask-only drop with no active capture never opens CWD.
        open_source_spy = Mock()
        st._open_source = open_source_spy
        st.capture_path = ""
        st.error = ""
        st.open("", mask_paths=[str(m_a)])
        open_source_spy.assert_not_called()
        assert st.error

        # 2. P1.2: Removing C from 3-cam rig breaks calibration count, stashes B, restores B on 2-cam calib.
        st.source = SimpleNamespace(clip_index_for_frame=lambda _f: 0)
        st.capture_path = v_a
        st.source_kind = "video"
        st.lens_count = 1
        st.lenses = [{"width": 32, "height": 24}]
        st.video_paths = [v_a, v_b, v_c]
        st.clips = [{"path": v} for v in st.video_paths]
        st.calibration_info = {"cameras": ["a", "b", "c"], "positional": False}
        st.lens_static_masks = {0: [str(m_a)], 1: [str(m_b)], 2: [str(m_c)]}
        captured = st._capture_preserved_external_masks()
        st.video_paths = [v_a, v_b]
        st.clips = [{"path": v} for v in st.video_paths]
        st.calibration_info = {}  # calibration count mismatch cleared calibration_info
        st._restore_preserved_external_masks(captured)
        assert st.lens_static_masks == {0: [str(m_a)]}
        assert len(st._stashed_video_masks) == 1

        capture_env.lf.slam._resolve_rig_calibration = lambda *_: {"cameras": ["a", "b"], "positional": False}
        st.set_calibration(str(tmp_path / "rig2.json"))
        assert st.lens_static_masks == {0: [str(m_a)], 1: [str(m_b)]}
        assert st._stashed_video_masks == {}

        # 3. P1.3: Clearing calibration stashes camera 1 so build_mask_spec never submits target 1.
        st.set_calibration("")
        assert st.mask_target_count() == 1
        assert st.lens_static_masks == {0: [str(m_a)]}
        fake_spec = SimpleNamespace(add_static_lens_mask_file=Mock(return_value=True))
        with patch.object(capture_env.controller.mk, "build_capture_mask_spec", return_value=fake_spec):
            st.build_mask_spec()
        assert fake_spec.add_static_lens_mask_file.call_args_list == [((0, str(m_a)),)]

        # 4. P1.3 + P1.4: Dropping 2 masks before calibration preserves manually picked mask and redistributes drops.
        st.lens_static_masks = {}
        st.dropped_mask_dirs = {}
        st.dropped_mask_paths = []
        st._stashed_video_masks = {}
        st.set_calibration("")
        assert st.add_lens_static_mask(0, str(m_c)) is True
        st._ingest_dropped_mask_paths([str(m_a), str(m_b)], record_undo=True)
        assert st.lens_static_masks == {0: [str(m_c), str(m_a), str(m_b)]}
        capture_env.lf.slam._resolve_rig_calibration = lambda *_: {"cameras": ["a", "b"], "positional": False}
        st.set_calibration(str(tmp_path / "rig2.json"))
        assert st.lens_static_masks == {0: [str(m_c), str(m_a)], 1: [str(m_b)]}

        # 5. P1.3: Undo/redo reconciles across calibration changes cleanly.
        capture_env.undo()
        assert st.lens_static_masks == {0: [str(m_c)]}
        capture_env.redo()
        assert st.lens_static_masks == {0: [str(m_c), str(m_a)], 1: [str(m_b)]}

        # Add+remove on calibrated camera 1, clear calibration, undo -> stashes camera 1 instead of leaving key 1.
        st.remove_lens_static_mask(1, str(m_b))
        st.set_calibration("")
        assert st.mask_target_count() == 1
        capture_env.undo()
        assert 1 not in st.lens_static_masks
        assert len(st._stashed_video_masks) == 1

        # 6. P2.4: Clear All is eligible and clears stash-only mask configurations.
        st.lens_static_masks = {}
        st.dropped_mask_dirs = {}
        st.dropped_mask_paths = []
        st.mask_presets = {"circle": False, "rim": False, "operator": False}
        st.auto_operator_mask = False
        assert st.has_any_mask() is True
        st.clear_all_masks()
        assert st._stashed_video_masks == {}
        assert st.has_any_mask() is False

        # 7. P1.5: Reordering uncalibrated mono clips preserves shared lens 0 mask instead of stashing it.
        st.calibration_info = {}
        st._mask_video_owner = {}
        st.video_paths = [v_a, v_b]
        st.clips = [{"path": v_a}, {"path": v_b}]
        st.lens_static_masks = {0: [str(m_a)]}
        shared_cap = st._capture_preserved_external_masks()
        st.video_paths = [v_b, v_a]
        st.clips = [{"path": v_b}, {"path": v_a}]
        st._restore_preserved_external_masks(shared_cap)
        assert st.lens_static_masks == {0: [str(m_a)]}
        assert st._stashed_video_masks == {}

        # 8. Round 6 P1.2 + P1.3: Clearing calibration + reordering clips never merges A and B masks,
        #    and restored mask directories stay protected in _protected_source_paths().
        mask_dir_b = tmp_path / "export_masks_b"
        mask_dir_b.mkdir()
        st.video_paths = [v_a, v_b]
        st.clips = [{"path": v_a}, {"path": v_b}]
        st.calibration_info = {"cameras": ["a", "b"], "positional": False}
        st.lens_static_masks = {0: [str(m_a)], 1: [str(m_b)]}
        st.dropped_mask_dirs = {1: [str(mask_dir_b)]}
        st.dropped_mask_paths = [str(m_a), str(m_b), str(mask_dir_b)]
        st._stashed_video_masks = {}
        st._mask_video_owner = {}

        st.set_calibration("")
        assert st.lens_static_masks == {0: [str(m_a)]}
        assert str(mask_dir_b) in st._protected_source_paths()
        cap_after_clear = st._capture_preserved_external_masks()
        st.video_paths = [v_b, v_a]
        st.clips = [{"path": v_b}, {"path": v_a}]
        st._restore_preserved_external_masks(cap_after_clear)
        assert st.lens_static_masks == {0: [str(m_b)]}
        assert st.dropped_mask_dirs == {0: [str(mask_dir_b)]}
        assert str(mask_dir_b) in st._protected_source_paths()

        capture_env.lf.slam._resolve_rig_calibration = lambda *_: {"cameras": ["b", "a"], "positional": False}
        st.set_calibration(str(tmp_path / "rig2.json"))
        assert st.lens_static_masks == {0: [str(m_b)], 1: [str(m_a)]}
        assert st.dropped_mask_dirs == {0: [str(mask_dir_b)]}
        assert str(mask_dir_b) in st._protected_source_paths()

        # 9. Round 7 P1-1: A mask shared by two cameras survives clear + re-apply calibration on both cameras.
        shared_mask = tmp_path / "shared_mask.png"
        shared_mask.write_bytes(b"\x89PNG\r\n\x1a\n")
        st.video_paths = [v_a, v_b]
        st.clips = [{"path": v_a}, {"path": v_b}]
        st.calibration_info = {"cameras": ["a", "b"], "positional": False}
        st.lens_static_masks = {0: [str(shared_mask)], 1: [str(shared_mask)]}
        st.dropped_mask_dirs = {}
        st.dropped_mask_paths = [str(shared_mask)]
        st._stashed_video_masks = {}
        st._mask_video_owner = {}

        st.set_calibration("")
        assert st.lens_static_masks == {0: [str(shared_mask)]}
        assert len(st._stashed_video_masks) == 1

        capture_env.lf.slam._resolve_rig_calibration = lambda *_: {"cameras": ["a", "b"], "positional": False}
        st.set_calibration(str(tmp_path / "rig3.json"))
        assert st.lens_static_masks == {0: [str(shared_mask)], 1: [str(shared_mask)]}
        assert st._stashed_video_masks == {}

        # Removing the shared mask from camera 0 leaves camera 1's attachment intact.
        st.remove_lens_static_mask(0, str(shared_mask))
        assert st.lens_static_masks == {1: [str(shared_mask)]}
        assert str(shared_mask) in st.dropped_mask_paths
    finally:
        st.pool.shutdown(wait=True)
        st._scrub_pool.shutdown(wait=True)


def test_capture_open_path_preserves_folder_video_and_mask_pairing(capture_env, tmp_path):
    """Round 7 P2-1: Dropping video folders + masks keeps 1:1 drop-order pairing."""
    dir_z = tmp_path / "z_cam"
    dir_a = tmp_path / "a_cam"
    dir_z.mkdir()
    dir_a.mkdir()
    vid_z = dir_z / "vz.mp4"
    vid_a = dir_a / "va.mp4"
    mask_z = tmp_path / "mz.png"
    mask_a = tmp_path / "ma.png"
    for p in (vid_z, vid_a, mask_z, mask_a):
        p.write_bytes(b"stub")

    opened_videos: list[list[str]] = []

    def _fake_open(arg, **_kwargs):
        opened_videos.append(list(arg) if isinstance(arg, list) else [arg])
        raise RuntimeError("stop-after-capture")

    capture_env.lf.get_scene = lambda: SimpleNamespace(get_nodes=lambda: [], get_node=lambda _name: None)
    capture_env.lf.capture.OpenCancellation = lambda: SimpleNamespace(cancel=lambda: None)
    capture_env.lf.capture.open = _fake_open

    # Simulate C++ classify_slam_capture_drop naturally sorting videos [a, z] and permuting masks [ma, mz].
    capture_env.lf.slam.classify_capture_drop = lambda paths: {
        "videos": [str(vid_a), str(vid_z)],
        "masks": [str(mask_a), str(mask_z)],
        "mcap": [],
        "image_sequences": [],
        "calibration": "",
    }
    st = capture_env.controller.CaptureController()
    try:
        st.open([str(dir_z), str(dir_a), str(mask_z), str(mask_a)], initial_stage=2)
        fut, *_rest, resolved_masks = st._jobs["open"]
        try:
            fut.result(timeout=5)
        except RuntimeError:
            pass
        assert [os.path.abspath(p) for p in opened_videos[-1]] == [
            os.path.abspath(str(vid_z)),
            os.path.abspath(str(vid_a)),
        ]
        assert [os.path.abspath(p) for p in resolved_masks] == [
            os.path.abspath(str(mask_z)),
            os.path.abspath(str(mask_a)),
        ]
    finally:
        st.pool.shutdown(wait=True)
        st._scrub_pool.shutdown(wait=True)

    # Folder + loose file drop: folder video must keep first mask, loose file second mask.
    st2 = capture_env.controller.CaptureController()
    try:
        rig_dir = tmp_path / "rig"
        folder_sub = rig_dir / "folder"
        folder_sub.mkdir(parents=True)
        vid_sub = folder_sub / "cam1.mp4"
        vid_file = rig_dir / "cam2.mp4"
        m1 = tmp_path / "m1.png"
        m2 = tmp_path / "m2.png"
        for p in (vid_sub, vid_file, m1, m2):
            p.write_bytes(b"stub")
        capture_env.lf.slam.classify_capture_drop = lambda paths: {
            "videos": [str(vid_file), str(vid_sub)],
            "masks": [str(m2), str(m1)],
            "mcap": [],
            "image_sequences": [],
            "calibration": "",
        }
        st2.open([str(folder_sub), str(vid_file), str(m1), str(m2)], initial_stage=2)
        fut, *_rest, resolved_masks = st2._jobs["open"]
        try:
            fut.result(timeout=5)
        except RuntimeError:
            pass
        assert [os.path.abspath(p) for p in opened_videos[-1]] == [
            os.path.abspath(str(vid_sub)),
            os.path.abspath(str(vid_file)),
        ]
        assert [os.path.abspath(p) for p in resolved_masks] == [
            os.path.abspath(str(m1)),
            os.path.abspath(str(m2)),
        ]
    finally:
        st2.pool.shutdown(wait=True)
        st2._scrub_pool.shutdown(wait=True)

    # Round 8 P2-2: Dropped video folder containing its own masks/ subfolder routes
    # masks/ to its owning camera (both alone and alongside explicit 1:1 masks).
    z_masks_dir = dir_z / "masks"
    z_masks_dir.mkdir()
    (z_masks_dir / "0000.png").write_bytes(b"stub")

    # (a) GUI drop: videos already sorted [a, z], single discovered mask dir [z_cam/masks] -> slot 1 (z).
    st3 = capture_env.controller.CaptureController()
    try:
        st3.lens_count = 1
        st3.video_paths = [str(vid_a), str(vid_z)]
        st3.clips = [{"path": str(vid_a)}, {"path": str(vid_z)}]
        st3.calibration_info = {"cameras": ["a", "z"], "positional": False}
        st3._ingest_dropped_mask_paths([str(z_masks_dir)], record_undo=False)
        assert st3.lens_mask_dir_paths(0) == []
        assert st3.lens_mask_dir_paths(1) == [os.path.abspath(str(z_masks_dir))]
    finally:
        st3.pool.shutdown(wait=True)
        st3._scrub_pool.shutdown(wait=True)

    # (b) Python open([z_cam, a_cam, mz, ma]) where z_cam also contains masks/:
    #     explicit masks still invert to [mz, ma] and z_cam/masks still routes to z (slot 0).
    st4 = capture_env.controller.CaptureController()
    try:
        capture_env.lf.slam.classify_capture_drop = lambda paths: {
            "videos": [str(vid_a), str(vid_z)],
            "masks": [str(mask_a), str(mask_z), str(z_masks_dir)],
            "mcap": [],
            "image_sequences": [],
            "calibration": "",
        }
        st4.open([str(dir_z), str(dir_a), str(mask_z), str(mask_a)], initial_stage=2)
        fut, *_rest, resolved_masks = st4._jobs["open"]
        try:
            fut.result(timeout=5)
        except RuntimeError:
            pass
        assert [os.path.abspath(p) for p in opened_videos[-1]] == [
            os.path.abspath(str(vid_z)),
            os.path.abspath(str(vid_a)),
        ]
        assert [os.path.abspath(p) for p in resolved_masks] == [
            os.path.abspath(str(mask_z)),
            os.path.abspath(str(mask_a)),
            os.path.abspath(str(z_masks_dir)),
        ]
        st4.lens_count = 1
        st4.video_paths = [str(vid_z), str(vid_a)]
        st4.clips = [{"path": str(vid_z)}, {"path": str(vid_a)}]
        st4.calibration_info = {"cameras": ["z", "a"], "positional": False}
        st4._ingest_dropped_mask_paths(resolved_masks, record_undo=False)
        assert st4.lens_static_mask_paths(0) == [os.path.abspath(str(mask_z))]
        assert st4.lens_static_mask_paths(1) == [os.path.abspath(str(mask_a))]
        assert st4.lens_mask_dir_paths(0) == [os.path.abspath(str(z_masks_dir))]
        assert st4.lens_mask_dir_paths(1) == []
    finally:
        st4.pool.shutdown(wait=True)
        st4._scrub_pool.shutdown(wait=True)

    # Round 9 P2-1: Single discovered masks/ folder dropped BEFORE calibration re-routes to owning camera on calibration.
    st5 = capture_env.controller.CaptureController()
    try:
        st5.source = SimpleNamespace(clip_index_for_frame=lambda _f: 0)
        st5.source_kind = "video"
        st5.lens_count = 1
        st5.lenses = [{"width": 32, "height": 24}]
        st5.video_paths = [str(vid_a), str(vid_z)]
        st5.clips = [{"path": str(vid_a)}, {"path": str(vid_z)}]
        st5.calibration_info = {}
        st5._ingest_dropped_mask_paths([str(z_masks_dir)], record_undo=False)
        assert st5.lens_mask_dir_paths(0) == [os.path.abspath(str(z_masks_dir))]
        rig_after = tmp_path / "rig_after.json"
        rig_after.write_text("{}", encoding="utf-8")
        capture_env.lf.slam._resolve_rig_calibration = lambda *_: {"cameras": ["a", "z"], "positional": False}
        st5.set_calibration(str(rig_after))
        assert st5.lens_mask_dir_paths(0) == []
        assert st5.lens_mask_dir_paths(1) == [os.path.abspath(str(z_masks_dir))]

        # Round 9 P2-2: Explicit custom-named mask folders beside cam1 keep positional 1:1 pairing.
        masks_cam1 = dir_a / "masks_cam1"
        masks_cam2 = dir_a / "masks_cam2"
        masks_cam1.mkdir()
        masks_cam2.mkdir()
        st5.dropped_mask_dirs = {}
        st5.dropped_mask_paths = []
        st5.error = ""
        st5._ingest_dropped_mask_paths([str(masks_cam1), str(masks_cam2)], record_undo=False)
        assert st5.error == ""
        assert st5.lens_mask_dir_paths(0) == [os.path.abspath(str(masks_cam1))]
        assert st5.lens_mask_dir_paths(1) == [os.path.abspath(str(masks_cam2))]

        # Round 10 P2-1: Restoring preserved unowned masks after appending a 3rd clip routes z_cam/masks to z.
        dir_c = tmp_path / "c_cam"
        dir_c.mkdir()
        vid_c = dir_c / "vc.mp4"
        vid_c.write_bytes(b"stub")
        st5.calibration_info = {}
        st5.video_paths = [str(vid_a), str(vid_z)]
        st5.clips = [{"path": str(vid_a)}, {"path": str(vid_z)}]
        st5.dropped_mask_dirs = {0: [os.path.abspath(str(z_masks_dir))]}
        st5.dropped_mask_paths = [os.path.abspath(str(z_masks_dir))]
        st5._mask_video_owner = {}
        preserved = st5._capture_preserved_external_masks()
        st5.video_paths = [str(vid_a), str(vid_z), str(vid_c)]
        st5.clips = [{"path": str(vid_a)}, {"path": str(vid_z)}, {"path": str(vid_c)}]
        st5.calibration_info = {"cameras": ["a", "z", "c"], "positional": False}
        st5._restore_preserved_external_masks(preserved)
        assert st5.lens_mask_dir_paths(0) == []
        assert st5.lens_mask_dir_paths(1) == [os.path.abspath(str(z_masks_dir))]
        assert st5.lens_mask_dir_paths(2) == []

        # Round 10 P2-2: Positional custom folder doesn't collide with slot already claimed by an owned masks/ folder.
        a_masks_dir = dir_a / "masks"
        a_masks_dir.mkdir()
        masks_z_custom = tmp_path / "masks_z"
        masks_z_custom.mkdir()
        st5.video_paths = [str(vid_a), str(vid_z)]
        st5.clips = [{"path": str(vid_a)}, {"path": str(vid_z)}]
        st5.calibration_info = {"cameras": ["a", "z"], "positional": False}
        st5.dropped_mask_dirs = {}
        st5.dropped_mask_paths = []
        st5.error = ""
        st5._ingest_dropped_mask_paths([str(masks_z_custom), str(a_masks_dir)], record_undo=False)
        assert st5.error == ""
        assert st5.lens_mask_dir_paths(0) == [os.path.abspath(str(a_masks_dir))]
        assert st5.lens_mask_dir_paths(1) == [os.path.abspath(str(masks_z_custom))]
    finally:
        st5.pool.shutdown(wait=True)
        st5._scrub_pool.shutdown(wait=True)


def test_training_panel_renders_orphaned_camera_masks_for_removed_groups(tmp_path):
    package = ModuleType("_training_orphan_masks_test")
    package.__path__ = [str(ROOT / "src" / "python" / "lfs_plugins")]
    mask_file = str(tmp_path / "orphan.png")
    masks_state = [{"camera": "removed_cam", "file": mask_file, "spec": f"removed_cam:{mask_file}"}]

    class _FakeDP:
        data_path = str(tmp_path)
        camera_groups = []

        def has_params(self):
            return True

        def can_edit(self):
            return True

        @property
        def camera_masks(self):
            return list(masks_state)

        def remove_camera_mask(self, idx: int):
            del masks_state[idx]

    dp = _FakeDP()
    fake_lf = SimpleNamespace(
        dataset_params=lambda: dp,
        optimization_params=lambda: SimpleNamespace(has_params=lambda: False),
        ui=SimpleNamespace(
            PanelSpace=SimpleNamespace(MAIN_PANEL_TAB=0),
            PanelHeightMode=SimpleNamespace(FILL=0),
            tr=lambda key: key,
            open_image_dialog=Mock(return_value=""),
        ),
    )
    with patch.dict(
        sys.modules,
        {
            package.__name__: package,
            f"{package.__name__}.types": SimpleNamespace(Panel=object),
            f"{package.__name__}.panels": SimpleNamespace(panel_class=lambda _: lambda cls: cls),
            f"{package.__name__}.ui": SimpleNamespace(
                RuntimeState=SimpleNamespace(
                    language_generation=SimpleNamespace(value=1),
                    scene_generation=SimpleNamespace(value=1),
                ),
                PanelStateBinding=object,
            ),
            f"{package.__name__}.rml_widgets": SimpleNamespace(EscapeRevertController=lambda: None),
            f"{package.__name__}.default_reset": SimpleNamespace(LabelDefaultReset=lambda *_: None, values_match=lambda a, b: a == b),
            f"{package.__name__}.property_view": SimpleNamespace(parse_number=float),
            f"{package.__name__}.scrub_fields": SimpleNamespace(ScrubFieldController=lambda *_: None, ScrubFieldSpec=lambda *_: None),
            f"{package.__name__}.training_confirm": SimpleNamespace(
                _invoke_project_save_as=None,
                _project_has_path=None,
                _save_titled_project=None,
                _schedule_once_project_bound=None,
                confirm_discard_work_then=None,
            ),
            f"{package.__name__}.utils": SimpleNamespace(refresh_scene_sidecars=None),
            "lichtfeld": fake_lf,
        },
    ):
        tp_mod = importlib.import_module(f"{package.__name__}.training_panel")
        panel = object.__new__(tp_mod.TrainingPanel)
        panel._handle = SimpleNamespace(dirty=Mock(), dirty_all=Mock())
        panel._pv_bindings = ()
        panel._last_camera_masks_sig = None
        panel._last_camera_masks_gate = None
        panel._camera_masks_revision = 0
        panel._cached_camera_groups_key = None
        panel._cached_camera_groups = []
        panel._camera_masks_error = ""
        doc = _FakeDoc("training-camera-masks-list")
        panel._doc = doc

        assert panel._update_camera_masks(doc) is True
        assert "removed_cam" in doc.container.rml
        assert "orphan.png" in doc.container.rml
        assert doc.get_element_by_id("training-cam-mask-add-0") is None
        rm_btn = doc.get_element_by_id("training-cam-mask-rm-0")
        assert rm_btn is not None
        rm_btn.click()
        assert masks_state == []


def test_capture_stage3_generic_lens_labels_and_remove_during_people_proposal(capture_env, tmp_path):
    """Regressions for Capture Stage 3 duplicate 'lens' labels and remove/Next during a people proposal."""
    people_mod = sys.modules[capture_env.controller.__name__.rsplit(".", 1)[0] + ".people"]
    capture_env.lf.ui.tr = lambda key: {
        "capture.mask_lens_label": "Lens {lens}",
        "capture.mask_camera_label": "Camera",
        "capture.mask_add_file": "Add mask...",
        "capture.mask_remove_file": "Remove mask",
    }.get(key, key)

    st = capture_env.controller.CaptureController()
    try:
        op_job = SimpleNamespace(status=lambda: {"done": False, "phase": "loading", "progress": 0.0}, cancel=Mock())
        st.source = SimpleNamespace(
            kind="video",
            find_operator_masks=Mock(return_value=op_job),
            frame_count=lambda _l: 10,
        )
        st.source_kind = "video"
        st.is_fisheye = True
        st.capture_path = str(tmp_path / "dual.osv")
        st.lens_count = 2
        st.lenses = [
            {"name": "lens", "width": 32, "height": 24},
            {"name": "lens", "width": 32, "height": 24},
        ]
        st.stage = 3
        st.status = {1: "done", 2: "done", 3: "ready", 4: "ready", 5: "locked"}

        # 1. Generic "lens" fallback names render as distinct "Lens 1" / "Lens 2", never literal "lens".
        assert st.mask_target_label(0) == "Lens 1"
        assert st.mask_target_label(1) == "Lens 2"

        # Single-lens video with generic "lens" renders as "Camera".
        st.lens_count = 1
        st.lenses = [{"name": "lens", "width": 32, "height": 24}]
        assert st.mask_target_label(0) == "Camera"

        # Duplicate non-generic names are disambiguated; distinct names are preserved.
        st.lens_count = 2
        st.lenses = [{"name": "fisheye"}, {"name": "fisheye"}]
        assert st.mask_target_label(0) == "fisheye 1"
        assert st.mask_target_label(1) == "fisheye 2"
        st.lenses = [{"name": "cam0"}, {"name": "cam1"}]
        assert st.mask_target_label(0) == "cam0"
        assert st.mask_target_label(1) == "cam1"

        # Restore dual-fisheye unnamed tracks for UI verification.
        st.lenses = [
            {"name": "lens", "width": 32, "height": 24},
            {"name": "lens", "width": 32, "height": 24},
        ]
        mask_p = tmp_path / "rig_000000000009_lens1.png"
        mask_p.write_bytes(b"PNG")
        assert st.add_lens_static_mask(0, str(mask_p)) is True

        # 2. A ready people_proposal must NOT lock static camera mask add/remove/undo or dead-click Next.
        st.people_proposal = people_mod.PeopleProposal(st.source, 0, {}, ready=True)
        st.people_status = "ready"
        assert st.mask_edit_locked() is True
        assert st.can_edit_static_masks() is True

        panel = capture_env.rail.CaptureRailPanel()
        doc = _FakeDoc("cs-camera-masks")
        with patch.object(capture_env.controller, "get", return_value=st), \
             patch.object(type(st), "_people_context_matches", lambda *_: True):
            panel.on_update(doc)
            assert ">Lens 1<" in doc.container.rml
            assert ">Lens 2<" in doc.container.rml
            assert ">lens<" not in doc.container.rml
            assert 'disabled="disabled"' not in doc.container.rml
            assert 'title="Remove mask"' in doc.container.rml
            assert capture_env.rail.CaptureRailPanel._cov(0).startswith("Lens 1:")
            assert capture_env.rail.CaptureRailPanel._cov(1).startswith("Lens 2:")

            rm_btn = doc.get_element_by_id("cs-cam-mask-rm-0-0")
            assert rm_btn is not None
            rm_btn.click()
            assert st.lens_static_mask_paths(0) == []

            # Undo/redo via Ctrl+Z / Ctrl+Y (_dispatch_capture_action) works for static mask edits
            # while people_proposal is open, while non-static mask history stays blocked.
            A = capture_env.lf.keymap.Action
            assert st._dispatch_capture_action(A.UNDO) is True
            assert st.lens_static_mask_paths(0) == [str(mask_p)]
            assert st._dispatch_capture_action(A.REDO) is True
            assert st.lens_static_mask_paths(0) == []
            assert st._dispatch_capture_action(A.UNDO) is True
            assert st.lens_static_mask_paths(0) == [str(mask_p)]

            non_static_undone = []
            capture_env.lf.undo.push(
                "Brush stroke",
                lambda: non_static_undone.append(True),
                lambda: None,
            )
            assert st._dispatch_capture_action(A.UNDO) is True
            assert non_static_undone == []

            # Clicking Next · SLAM cancels the open people proposal and starts operator masking.
            st.continue_to_slam()
            assert st.people_proposal is None
            assert st.source.find_operator_masks.called
            assert st.operator_mask_running() is True

            # While operator masking runs with a mask present, buttons ARE disabled and omit actionable title.
            panel.on_update(doc)
            assert 'id="cs-cam-mask-rm-0-0"' in doc.container.rml
            assert 'disabled="disabled"' in doc.container.rml
            assert 'title="Remove mask"' not in doc.container.rml

            # 3. Unrelated errors survive mask add/remove; external mask errors (including start_slam
            #    build_mask_spec failures) clear once the offending mask/folder is removed.
            st._operator_mask_job = None
            st._operator_mask_terminal_handled = False
            mask_dir = tmp_path / "m_dir"
            mask_dir.mkdir()
            st.dropped_mask_dirs = {0: [str(mask_dir)]}
            st.error = "SLAM could not start: disk full"
            st.remove_lens_static_mask(0, str(mask_p))
            assert st.error == "SLAM could not start: disk full"
            st.remove_lens_mask_dir(0, str(mask_dir))
            assert st.error == "SLAM could not start: disk full"
            assert st.add_lens_static_mask(0, str(mask_p)) is True
            assert st.error == "SLAM could not start: disk full"

            # An external mask error DOES clear once the offending missing mask is removed.
            missing = tmp_path / "missing_static.png"
            st.error = ""
            st._ingest_dropped_mask_paths([str(missing)], record_undo=False)
            assert st.error
            st.remove_lens_static_mask(1, str(missing))
            assert st.error == ""

            # A build_mask_spec() failure in start_slam() also clears when the broken mask dir is removed.
            empty_dir = tmp_path / "empty_masks"
            empty_dir.mkdir()
            st.dropped_mask_dirs = {0: [str(empty_dir)]}
            st.auto_operator_mask = False
            st._project_blocks_capture = lambda **_kw: False
            bad_spec = SimpleNamespace(
                add_static_lens_mask_file=Mock(return_value=True),
                load_mask_directory=Mock(return_value=0),
            )
            with patch.object(capture_env.controller.mk, "build_capture_mask_spec", return_value=bad_spec):
                st.start_slam()
            assert st.error
            st.remove_lens_mask_dir(0, str(empty_dir))
            assert st.error == ""
            st.auto_operator_mask = True

            # 4. Active SAM range tracking gates continue_to_slam, can_start_slam, and capture_rail.rml.
            st.stage = 3
            st._active_range_job = (0, 0)
            st.source.find_operator_masks.reset_mock()
            assert st.can_start_slam() is False
            st.continue_to_slam()
            assert st.stage == 3
            assert not st.source.find_operator_masks.called
            st._active_range_job = None
            rail_rml = (ROOT / "src/visualizer/gui/rmlui/resources/capture_rail.rml").read_text(encoding="utf-8")
            assert 'data-attrif-disabled="people_range_running || mask_range_running || operator_mask_running"' in rail_rml

            # 5. Coverage label matches calibrated rig target name for the active clip.
            st.lens_count = 1
            st.lenses = [{"name": "lens", "width": 32, "height": 24}]
            st.clips = [
                {"path": str(tmp_path / "front.mp4"), "start_frame": 0, "frame_count": 5},
                {"path": str(tmp_path / "rear.mp4"), "start_frame": 5, "frame_count": 5},
            ]
            st.calibration_info = {"cameras": ["front", "rear"], "positional": False}
            st.frame = 0
            assert capture_env.rail.CaptureRailPanel._cov(0).startswith("front:")
            st.frame = 6
            assert capture_env.rail.CaptureRailPanel._cov(0).startswith("rear:")
    finally:
        st.pool.shutdown(wait=True)
        st._scrub_pool.shutdown(wait=True)


def test_training_panel_flat_colmap_dataset_shows_only_all_cameras_and_orphan_removal(tmp_path):
    """Flat COLMAP datasets with many camera_ids must show only 'All cameras' (strictly folder-based)."""
    package = ModuleType("_training_flat_colmap_masks_test")
    package.__path__ = [str(ROOT / "src" / "python" / "lfs_plugins")]

    mask_all = str(tmp_path / "all_mask.png")
    mask_cam3 = str(tmp_path / "cam3_mask.png")
    masks_state: list[dict[str, str]] = [
        {"camera": "3", "file": mask_cam3, "spec": f"3:{mask_cam3}"},
    ]
    # Include both the new single flat global group and verify defensive collapse of non-folder groups.
    groups_ref = [[{"key": "", "width": 0, "height": 0, "image_count": 698, "total_image_count": 698, "is_folder": False}]]

    class _FakeFlatDP:
        data_path = str(tmp_path)

        @property
        def camera_groups(self):
            return list(groups_ref[0])

        def has_params(self):
            return True

        def can_edit(self):
            return True

        @property
        def camera_masks(self):
            return list(masks_state)

        def add_camera_mask(self, camera: str, file: str):
            masks_state.append({"camera": camera, "file": file, "spec": f"{camera}:{file}" if camera else file})

        def remove_camera_mask(self, index: int):
            del masks_state[index]

    dp = _FakeFlatDP()
    fake_lf = SimpleNamespace(
        dataset_params=lambda: dp,
        optimization_params=lambda: SimpleNamespace(has_params=lambda: False),
        ui=SimpleNamespace(
            PanelSpace=SimpleNamespace(MAIN_PANEL_TAB=0),
            PanelHeightMode=SimpleNamespace(FILL=0),
            tr=lambda key: {
                "training_params.camera_masks_all": "All cameras",
                "training_params.camera_masks_camera_id": "Camera {id}",
                "training_params.camera_masks_count": "{count} active",
                "training_params.camera_masks_add": "Add…",
                "training_params.camera_masks_remove": "Remove mask",
                "training_params.camera_masks_images": "{count} images",
                "training.value.none": "None",
            }.get(key, key),
            open_image_dialog=Mock(return_value=mask_all),
        ),
    )
    with patch.dict(
        sys.modules,
        {
            package.__name__: package,
            f"{package.__name__}.types": SimpleNamespace(Panel=object),
            f"{package.__name__}.panels": SimpleNamespace(panel_class=lambda _: lambda cls: cls),
            f"{package.__name__}.ui": SimpleNamespace(
                RuntimeState=SimpleNamespace(
                    language_generation=SimpleNamespace(value=1),
                    scene_generation=SimpleNamespace(value=1),
                ),
                PanelStateBinding=object,
            ),
            f"{package.__name__}.rml_widgets": SimpleNamespace(EscapeRevertController=lambda: None),
            f"{package.__name__}.default_reset": SimpleNamespace(LabelDefaultReset=lambda *_: None, values_match=lambda a, b: a == b),
            f"{package.__name__}.property_view": SimpleNamespace(parse_number=float),
            f"{package.__name__}.scrub_fields": SimpleNamespace(ScrubFieldController=lambda *_: None, ScrubFieldSpec=lambda *_: None),
            f"{package.__name__}.training_confirm": SimpleNamespace(
                _invoke_project_save_as=None,
                _project_has_path=None,
                _save_titled_project=None,
                _schedule_once_project_bound=None,
                confirm_discard_work_then=None,
            ),
            f"{package.__name__}.utils": SimpleNamespace(refresh_scene_sidecars=None),
            "lichtfeld": fake_lf,
        },
    ):
        tp_mod = importlib.import_module(f"{package.__name__}.training_panel")
        panel = object.__new__(tp_mod.TrainingPanel)
        panel._handle = SimpleNamespace(dirty=Mock(), dirty_all=Mock())
        panel._pv_bindings = ()
        panel._last_camera_masks_sig = None
        panel._last_camera_masks_gate = None
        panel._camera_masks_revision = 0
        panel._cached_camera_groups_key = None
        panel._cached_camera_groups = []
        panel._camera_masks_error = ""
        doc = _FakeDoc("training-camera-masks-list")
        panel._doc = doc

        assert panel._update_camera_masks(doc) is True
        assert "All cameras" in doc.container.rml
        assert "698 images" in doc.container.rml
        # Orphaned CLI camera_id mask ("3") is still rendered as removable without an Add button.
        assert "Camera 3" in doc.container.rml
        assert "cam3_mask.png" in doc.container.rml
        assert doc.get_element_by_id("training-cam-mask-add-0") is not None
        assert doc.get_element_by_id("training-cam-mask-add-1") is None

        # Remove the orphaned CLI camera_id mask -> only "All cameras" remains.
        doc.get_element_by_id("training-cam-mask-rm-0").click()
        assert masks_state == []
        assert "Camera 3" not in doc.container.rml
        assert doc.container.rml.count('class="camera-mask-group"') == 1

        # Add and remove a global mask on the flat dataset.
        doc.get_element_by_id("training-cam-mask-add-0").click()
        assert masks_state == [{"camera": "", "file": mask_all, "spec": mask_all}]
        assert "all_mask.png" in doc.container.rml
        doc.get_element_by_id("training-cam-mask-rm-0").click()
        assert masks_state == []

        # Defensive check: even if non-folder per-camera-ID groups arrive, UI still shows only "All cameras".
        groups_ref[0] = [
            {"key": str(i), "width": 3840, "height": 2880, "image_count": 1, "total_image_count": 698, "is_folder": False}
            for i in range(1, 6)
        ]
        panel._cached_camera_groups_key = None
        panel._last_camera_masks_gate = None
        panel._last_camera_masks_sig = None
        assert panel._update_camera_masks(doc) is True
        assert doc.container.rml.count('class="camera-mask-group"') == 1
        assert "All cameras" in doc.container.rml
        assert "698 images" in doc.container.rml
        assert "Camera 1" not in doc.container.rml


def test_capture_stage5_export_options_stay_visible_and_handoff_wires_camera_masks(capture_env, tmp_path):
    """Stage 5 format/undistort controls stay visible while busy; handoff preserves mask_mode and attaches exported camera masks."""
    rail_rml = (ROOT / "src/visualizer/gui/rmlui/resources/capture_rail.rml").read_text(encoding="utf-8")
    assert 'data-if="can_train || handoff_busy"' in rail_rml
    assert 'id="cs-dataset-format" class="control cs-full" data-value="dataset_export_format" data-attrif-disabled="!can_train"' in rail_rml
    assert 'data-checked="dataset_export_undistort" data-attrif-disabled="!can_train"' in rail_rml

    st = capture_env.controller.CaptureController()
    try:
        # 1. _configure_training_params_for_handoff(has_masks=None) must NOT overwrite mask_mode
        #    before apply_dataset(), preserving automatic dataset mask defaults on repeat runs.
        mask_mode_writes: list = []

        class _TrackingParams:
            def __init__(self):
                self._mask_mode = "IGNORE"
                self.gut = True
                self.undistort = True
                self.pose_opt = False

            def has_params(self):
                return True

            @property
            def mask_mode(self):
                return self._mask_mode

            @mask_mode.setter
            def mask_mode(self, value):
                mask_mode_writes.append(value)
                self._mask_mode = value

        params = _TrackingParams()
        capture_env.lf.MaskMode = SimpleNamespace(NONE="NONE", IGNORE="IGNORE")
        capture_env.lf.optimization_params = lambda: params
        st._configure_training_params_for_handoff(has_masks=None)
        assert mask_mode_writes == []
        assert params.mask_mode == "IGNORE"

        # 2. Disk-export handoff attaches exported camera_masks via dataset_params().set_camera_masks().
        attached: list = []
        mask_file = tmp_path / "camera_masks" / "lens1.png"
        mask_file.parent.mkdir(parents=True)
        mask_file.write_bytes(b"PNG")
        fake_dp = SimpleNamespace(
            has_params=lambda: True,
            set_camera_masks=lambda specs: attached.extend(specs),
        )
        capture_env.lf.dataset_params = lambda: fake_dp
        st._handoff_exported_camera_masks = [{"camera": "1", "file": str(mask_file)}]
        st._finish_camera_loading(["rig_000000000000_lens1.jpg"])
        assert attached == [{"camera": "1", "file": str(mask_file)}]
        assert st._handoff_exported_camera_masks == []
    finally:
        st.pool.shutdown(wait=True)
        st._scrub_pool.shutdown(wait=True)
