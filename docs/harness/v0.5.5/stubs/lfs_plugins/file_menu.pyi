from collections.abc import Callable
from _lfs_path_io import Path
from pathlib import PureWindowsPath
import threading
import uuid
import lichtfeld as lf
from .asset_index import display_name
from .tools_menu import _open_gallery_scope, _open_projects_scope
from .types import Operator
from .layouts.menus import menu_action, menu_operator, menu_separator, menu_submenu, register_menu
from .training_confirm import _project_has_path, confirm_discard_work_then
from .project_thumbnail import active_project_path, has_renderable_project_viewport

class _ImportRejected(RuntimeError):

    def __init__(self, reason: str, message_key: str):
        ...

def _warn_import_failure(path: str, reason: str) -> None:
    ...

def _show_import_failure(path: str, reason: str, message_key: str) -> None:
    ...

def _file_menu_publish_action(primary, link):
    ...

def _run_import(path: str, callback) -> bool:
    ...

def _resolve_slam_capture(path: str) -> str:
    ...

def _open_dataset_import_checked(path: str) -> None:
    ...

def _open_checkpoint_import_checked(path: str) -> None:
    ...

def _offer_remove_missing_recent(path: str) -> None:
    ...

def _open_project(path: str, discard_changes: bool, stop_training: bool=False, keep_asset_manager_open: bool=False):
    ...

def open_project_with_confirmation(path: str, *, keep_asset_manager_open: bool=False, then: Callable[[], None] | None=None) -> None:
    ...

def _new_project(discard_changes: bool, stop_training: bool=False):
    ...

def _open_recent_checked(path: str, stop_training: bool=False, keep_asset_manager_open: bool=False) -> None:
    ...

def open_recent_project_with_confirmation(path: str, *, keep_asset_manager_open: bool=False) -> None:
    ...

def _open_recent_project(path: str) -> None:
    ...

def format_recent_project_entry(path: str, tr) -> tuple[str, str]:
    ...

def new_project_with_confirmation() -> None:
    ...

class NewProjectOperator(Operator):
    label = 'menu.file.new_project'
    description = 'Start a blank, unsaved project'

    def execute(self, context) -> set:
        ...

class OpenProjectOperator(Operator):
    label = 'menu.file.open_project'
    description = 'Open a LichtFeld project'

    def execute(self, context) -> set:
        ...

class SaveProjectOperator(Operator):
    label = 'menu.file.save_project'
    description = 'Save the active LichtFeld project'

    def execute(self, context) -> set:
        ...

class SaveProjectAsOperator(Operator):
    label = 'menu.file.save_project_as'
    description = 'Save the active project to a new path'

    def execute(self, context) -> set:
        ...

class CleanProjectOperator(Operator):
    label = 'project_cleanup.title'
    description = 'Remove older saves and checkpoints while keeping the current project'

    def execute(self, context) -> set:
        ...

class CompactProjectOperator(Operator):
    label = 'menu.file.compact_project'
    description = 'Reclaim dead bytes in the active LichtFeld project'

    def execute(self, context) -> set:
        ...

class EmbedDatasetOperator(Operator):
    label = 'menu.file.embed_dataset'
    description = 'Copy the external dataset into the project'

    @classmethod
    def poll(cls, context) -> bool:
        ...

    def execute(self, context) -> set:
        ...

class ImportDatasetOperator(Operator):
    label = 'menu.file.import_dataset'
    description = 'Import a dataset or capture folder'

    def execute(self, context) -> set:
        ...

class ImportSlamCaptureOperator(Operator):
    label = 'menu.file.video_or_mcap'
    description = 'Import video(s) (.mp4, .insv, .osv) or an .mcap capture into Capture'

    def execute(self, context) -> set:
        ...

class ImportPlyOperator(Operator):
    label = 'menu.file.import_ply'
    description = 'Import a splat file'

    def execute(self, context) -> set:
        ...

class ImportSsogOperator(Operator):
    label = 'menu.file.import_ssog'
    description = 'Import a SSOG folder containing lod-meta.json'

    def execute(self, context) -> set:
        ...

class ImportMeshOperator(Operator):
    label = 'menu.file.import_mesh'
    description = 'Import a 3D mesh file'

    def execute(self, context) -> set:
        ...

class ImportCheckpointOperator(Operator):
    label = 'menu.file.import_checkpoint'
    description = 'Import a checkpoint file'

    def execute(self, context) -> set:
        ...

class ImportConfigOperator(Operator):
    label = 'menu.file.import_config'
    description = 'Import a configuration file'

    def execute(self, context) -> set:
        ...

class CollisionOperator(Operator):
    label = 'collision.title'

    def execute(self, context) -> set:
        ...

class ExportOperator(Operator):
    label = 'menu.file.export'
    description = 'Export the scene'

    def execute(self, context) -> set:
        ...

class ExportConfigOperator(Operator):
    label = 'menu.file.export_config'
    description = 'Export the current configuration'

    def execute(self, context) -> set:
        ...

class Mesh2SplatOperator(Operator):
    label = 'menu.file.mesh_to_splat'
    description = 'Convert a mesh to Gaussian splats'

    def execute(self, context) -> set:
        ...

class ExtractVideoFramesOperator(Operator):
    label = 'menu.file.extract_video_frames'
    description = 'Extract frames from a video or capture in Capture'

    def execute(self, context) -> set:
        ...

class CameraTrackingOperator(Operator):
    label = 'menu.file.camera_tracking'
    description = 'Track a calibrated capture with a live camera and map preview'

    def execute(self, context) -> set:
        ...

class ExitOperator(Operator):
    label = 'menu.file.exit'
    description = 'Exit the application'

    def execute(self, context) -> set:
        ...

def _show_exit_confirmation(training_in_progress: bool=False) -> None:
    ...

def _show_project_switch_confirmation(new_project: bool, path: str, keep_asset_manager_open: bool=False, create_path: str='', overwrite: bool=False, stop_training: bool=False) -> None:
    ...

def _show_stop_training_confirmation(new_project: bool, path: str, discard_changes: bool=False, keep_asset_manager_open: bool=False, create_path: str='', overwrite: bool=False) -> None:
    ...

def _show_load_file_confirmation(paths, is_dataset: bool, replace: bool, user_batch: bool=False, continue_load=None) -> None:
    ...

def _on_show_new_project_dialog(path: str):
    ...

def _on_show_resume_checkpoint_popup(path: str):
    ...

def _can_compact_project() -> bool:
    ...

def _can_publish_scene() -> bool:
    ...

def _export_video() -> None:
    ...

def _can_export_collision() -> bool:
    ...

def _visible_splats() -> list:
    ...

def _splat_publication(nodes) -> dict:
    ...

def _open_unlinked_gallery_review() -> None:
    ...

def _save_then_publish() -> None:
    ...

def _can_update_thumbnail_from_view() -> bool:
    ...

def _update_thumbnail_from_view() -> None:
    ...

def _publish_current_project_to_gallery(*, refresh_once: bool=True) -> None:
    ...

def _open_gallery_transfers():
    ...

@register_menu
class FileMenu:
    label = 'menu.file'
    location = 'MENU_BAR'
    order = 10

    def menu_items(self):
        ...

def register():
    ...

def unregister():
    ...
