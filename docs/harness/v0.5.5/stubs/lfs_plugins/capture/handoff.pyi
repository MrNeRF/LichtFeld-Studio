from __future__ import annotations
import errno
import math
import os
import shutil
import time
from concurrent.futures import CancelledError
from itertools import count
from tempfile import mkdtemp
from threading import Event
from _lfs_path_io import Path, TemporaryDirectory
from typing import Any
import lichtfeld as lf
from . import preferences as capture_prefs
from .camera_director import _capture_dataset_location, _work_root
SLAM_STEPS = (('Tracking', ('initializing', 'tracking')), ('Closing loops', ('loop_closure',)), ('Refining poses', ('refining',)), ('Colouring cloud', ('colorizing',)))
SCENE_PUBLISH_INTERVAL_S = 0.05
SLAM_BULK_PUBLISH_INTERVAL_S = 2.0
PREVIEW_NODE = 'Capture preview'
PATH_NODE = 'Capture path'
TRAIN_ITERATIONS = 30000

class SlamHandoffMixin:

    def slam_stopping(self) -> bool:
        ...

    def slam_in_progress(self) -> bool:
        ...

    def can_pause_slam(self) -> bool:
        ...

    def can_stop_slam(self) -> bool:
        ...

    def can_start_slam(self) -> bool:
        ...

    def slam_work_directory(self) -> str:
        ...

    def choose_slam_work_directory(self, reset: bool=False) -> None:
        ...

    def start_slam(self, *, confirmed_rig_order=None) -> None:
        ...

    def pause_slam(self) -> None:
        ...

    def stop_slam(self) -> None:
        ...

    def _queue_slam_stop(self, session) -> None:
        ...

    def _poll_slam_stop(self) -> bool:
        ...

    def set_color_mode(self, mode: str) -> None:
        ...

    def toggle_visual_option(self, key: str) -> None:
        ...

    def slam_step_index(self) -> int:
        ...

    def slam_step_active(self, index: int) -> bool:
        ...

    def slam_step_done(self, index: int) -> bool:
        ...

    def _apply_slam_render_settings(self, unit=None) -> None:
        ...

    def _poll_slam(self) -> bool:
        ...

    def _apply_proposed_cameras_to_viewport(self, selected_ids) -> None:
        ...

    def _on_slam_terminal(self, state: dict[str, Any]) -> None:
        ...

    def _update_slam_camera(self) -> None:
        ...

    def slam_bounds(self):
        ...

    def _update_collapse(self) -> None:
        ...

    def _current_azimuth(self) -> float:
        ...

    def timeline_is_visible(self) -> bool:
        ...

    def _sync_timeline_dock(self, force: bool=False) -> None:
        ...

    def show_timeline(self) -> None:
        ...

    def toggle_timeline(self) -> None:
        ...

    def fit_chip(self) -> tuple[str, str]:
        ...

    def _configure_training_params_for_handoff(self, has_masks: bool | None) -> None:
        ...

    @staticmethod
    def _configure_lens_params_for_handoff() -> None:
        ...

    def _prompt_existing_export_destination(self, requested: Path, *, on_overwrite, on_suffixed, scene_generation: int | None=None) -> bool:
        ...

    def _choose_dataset_destination(self) -> Path | None:
        ...

    def export_dataset(self) -> None:
        ...

    def _protected_source_paths(self) -> list[str]:
        ...

    @staticmethod
    def _validate_destination(session, path: Path, extra_sources: list[str]) -> None:
        ...

    @staticmethod
    def _export_colmap_dataset(session, requested: Path, frame_sel, *, binary: bool, undistort: bool, cancel: Event | None=None, allow_work_root: bool=False, exact_path: bool=False, overwrite: bool=False, progress=None, extra_sources: list[str] | None=None, output_transform=None) -> str:
        ...

    @staticmethod
    def _prepare_dataset(requested: Path, write, *, cancel: Event | None=None, allow_work_root: bool=False, exact_path: bool=False, overwrite: bool=False, validate=None):
        ...

    @staticmethod
    def _stage_dataset(requested: Path, write, *, cancel: Event | None=None, allow_work_root: bool=False, exact_path: bool=False, overwrite: bool=False, progress=None, validate=None) -> str:
        ...

    @staticmethod
    def _clean_export_backup(backup: Path) -> None:
        ...

    @staticmethod
    def _publish_dataset(staging: Path, requested: Path, *, cancel: Event | None=None, exact_path: bool=False, overwrite: bool=False, progress=None, validate=None, authorize=None) -> tuple[str, Path | None]:
        ...

    def _dataset_output_transform(self):
        ...

    def _start_colmap_export(self, target: Path, frame_sel, *, binary: bool, undistort: bool, export_only: bool=False, allow_work_root: bool=False, exact_path: bool=False, overwrite: bool=False, output_transform) -> None:
        ...

    @staticmethod
    def _run_prepare_handoff(prepare, frame_sel, scene_generation, progress=None, output_transform=None):
        ...

    @staticmethod
    def _next_available_path(requested: Path) -> Path:
        ...

    def train(self, output_dir: str | None=None, *, overwrite: bool=False, choose_destination: bool=False) -> None:
        ...

    def _start_memory_handoff(self, session, prepare, frame_sel, scene_generation, *, target: Path | None, overwrite: bool) -> None:
        ...

    def _export_for_training(self, output_dir, frame_sel, *, exact_path: bool | None=None, overwrite: bool=False, output_transform, binary: bool, undistort: bool) -> None:
        ...

    def open_training_tab(self) -> None:
        ...

    def _handoff_scene_stale(self) -> bool:
        ...

    def _cancel_pending_handoff(self) -> None:
        ...

    def _discard_prepared_handoff(self, future) -> None:
        ...

    def _discard_prepared_export(self, future) -> None:
        ...

    def _schedule_handoff_cleanup(self, cleanup, *args) -> None:
        ...

    def _discard_stale_handoff(self) -> None:
        ...

    def _poll_handoff(self) -> None:
        ...

    @staticmethod
    def _scene_camera_names() -> list[str]:
        ...

    def _finish_camera_loading(self, names: list[str]) -> None:
        ...

    @staticmethod
    def loaded_bounds():
        ...

    def _settle_view(self) -> None:
        ...

    def _frame_overview(self, bounds) -> None:
        ...

    def _set_iteration_budget(self) -> None:
        ...
